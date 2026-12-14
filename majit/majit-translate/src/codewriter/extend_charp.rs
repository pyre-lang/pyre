//! CCHARP window extend onto a raw CHAR `Vec` on a graph the rtyper never lifted.
//!
//! The front spells `v.extend_from_slice(window)` as
//! [`OpKind::ExtendWithCharp`] (`front/mir/desugar/std_call.rs`
//! `emit_ll_extend_with_charp`). A lifted graph meets
//! `rtype_extend_with_charp` (`rlist.py`), which `gendirectcall`s
//! `ll_extend_with_charp`. A graph that stays on the rich-`OpKind` spine
//! never meets the rtyper, so the high-level op survived to the
//! codewriter — a jitcode opname the blackhole does not dispatch, and
//! the wall between a builtin gateway body and its trace whenever the
//! body appends UTF-8 bytes onto a `Vec<u8>`.
//!
//! Upstream's helper is loopy (`ll_extend_with_str_slice_startonly`:
//! `_ll_list_resize_ge` then per-byte `ll_setitem_fast`) and residual
//! because it contains a loop. This spine cannot residualize a minted
//! `ll_extend_with_charp` either: there is no `getfunctionptr`. The
//! loop-free shape is the same answer `codewriter::getslice` gives
//! `getslice`: mint a candidate graph whose residuals are already-wired
//! natives (`vec_buf_realloc`, `ll_slice_arraycopy_u8`).
//!
//! Capacity is kept when `cap >= newlength` (a diamond, not a loop).
//! Growth overallocates the way `_ll_list_resize` does
//! (`newlength + (newlength >> 3) + 6`) so a string-builder of one-byte
//! extends is not quadratic.

use crate::codewriter::call::CallControl;
use crate::codewriter::type_state::ConcreteType;
use crate::flowspace::model::Variable;
use crate::model::{CallTarget, FunctionGraph, OpKind, ValueType};
use crate::parse::CallPath;
use majit_ir::rvec::{
    SLICE_ARRAYCOPY_U8, VEC_CAP_WORD, VEC_LEN_WORD, VEC_PTR_WORD, vec_word_offset,
};

/// `rlist.py` `ll_extend_with_charp`.
pub const LL_EXTEND_WITH_CHARP: &str = "ll_extend_with_charp";

/// Native residual that moves a CHAR buffer (`dont_look_inside_cannot_raise`).
const VEC_BUF_REALLOC: &str = "majit_rlib::lltypesystem::rvec::vec_buf_realloc";

/// The helper path, minting and registering the graph on first use.
pub fn extend_with_charp_path(cc: &mut CallControl) -> CallPath {
    let path = CallPath::from_segments([LL_EXTEND_WITH_CHARP]);
    if !cc.has_function_graph(&path) {
        let graph = build_ll_extend_with_charp_graph(LL_EXTEND_WITH_CHARP);
        cc.register_function_graph(path.clone(), graph);
        cc.add_candidate_graph(path.clone());
    }
    path
}

/// `rlist.py` `ll_extend_with_charp` in the rich model: header
/// `raw_load` / `raw_store`, a keep-vs-grow diamond, residual
/// `vec_buf_realloc` and `ll_slice_arraycopy_u8`. Loop-free, so
/// `look_inside_graph` admits it.
pub fn build_ll_extend_with_charp_graph(name: &str) -> FunctionGraph {
    let word = crate::layout::target_word_size();
    let mut graph = FunctionGraph::new(name);
    let start = graph.startblock;

    let lst = int_var(&mut graph);
    let cp = int_var(&mut graph);
    let count = int_var(&mut graph);
    for (var, param) in [(&lst, "lst"), (&cp, "cp"), (&count, "count")] {
        graph.push_inputarg_var(start, var.clone());
        graph.push_op_with_result_var(
            start,
            OpKind::Input {
                name: param.to_string(),
                ty: ValueType::Int,
                class_root: None,
                param: None,
            },
            var.clone(),
        );
    }

    let len1 = header_load(&mut graph, start, &lst, VEC_LEN_WORD, word);
    let cap = header_load(&mut graph, start, &lst, VEC_CAP_WORD, word);
    let ptr = header_load(&mut graph, start, &lst, VEC_PTR_WORD, word);
    let newlength = push_int(
        &mut graph,
        start,
        OpKind::BinOp {
            op: "add".into(),
            lhs: len1.clone(),
            rhs: count.clone(),
            result_ty: ValueType::Int,
        },
    );
    let enough = push_int(
        &mut graph,
        start,
        OpKind::BinOp {
            op: "ge".into(),
            lhs: cap.clone(),
            rhs: newlength.clone(),
            result_ty: ValueType::Bool,
        },
    );

    let (grow, grow_args) = int_block(&mut graph, 7);
    let (copy, copy_args) = int_block(&mut graph, 7);
    let keep_vals = vec![
        lst.clone(),
        cp.clone(),
        count.clone(),
        len1.clone(),
        ptr.clone(),
        cap.clone(),
        newlength.clone(),
    ];
    graph.set_branch(start, enough, copy, keep_vals.clone(), grow, keep_vals);

    let [g_lst, g_cp, g_count, g_len1, g_ptr, g_cap, g_newlength] = grow_args.as_slice() else {
        unreachable!("grow block was created with seven inputargs")
    };
    let three = push_int(&mut graph, grow, OpKind::ConstInt(3));
    let six = push_int(&mut graph, grow, OpKind::ConstInt(6));
    let eighth = push_int(
        &mut graph,
        grow,
        OpKind::BinOp {
            op: "rshift".into(),
            lhs: g_newlength.clone(),
            rhs: three,
            result_ty: ValueType::Int,
        },
    );
    let extra = push_int(
        &mut graph,
        grow,
        OpKind::BinOp {
            op: "add".into(),
            lhs: eighth,
            rhs: six,
            result_ty: ValueType::Int,
        },
    );
    let newcap = push_int(
        &mut graph,
        grow,
        OpKind::BinOp {
            op: "add".into(),
            lhs: g_newlength.clone(),
            rhs: extra,
            result_ty: ValueType::Int,
        },
    );
    let one = push_int(&mut graph, grow, OpKind::ConstInt(1));
    let newptr = push_int(
        &mut graph,
        grow,
        OpKind::Call {
            target: rvec_target(VEC_BUF_REALLOC),
            args: crate::model::call_args(vec![
                g_ptr.clone(),
                g_cap.clone(),
                newcap.clone(),
                one.clone(),
                one,
            ]),
            result_ty: ValueType::Int,
        },
    );
    graph.set_goto(
        grow,
        copy,
        vec![
            g_lst.clone(),
            g_cp.clone(),
            g_count.clone(),
            g_len1.clone(),
            newptr,
            newcap,
            g_newlength.clone(),
        ],
    );

    let [c_lst, c_cp, c_count, c_len1, c_ptr, c_cap, c_newlength] = copy_args.as_slice() else {
        unreachable!("copy block was created with seven inputargs")
    };
    let zero = push_int(&mut graph, copy, OpKind::ConstInt(0));
    graph.push_op_var(
        copy,
        OpKind::Call {
            target: rvec_target(SLICE_ARRAYCOPY_U8),
            args: crate::model::call_args(vec![
                c_cp.clone(),
                c_ptr.clone(),
                zero,
                c_len1.clone(),
                c_count.clone(),
            ]),
            result_ty: ValueType::Void,
        },
        false,
    );
    header_store(&mut graph, copy, c_lst, VEC_PTR_WORD, word, c_ptr.clone());
    header_store(
        &mut graph,
        copy,
        c_lst,
        VEC_LEN_WORD,
        word,
        c_newlength.clone(),
    );
    header_store(&mut graph, copy, c_lst, VEC_CAP_WORD, word, c_cap.clone());
    graph.set_return(copy, None);
    graph
}

fn rvec_target(path: &str) -> CallTarget {
    CallTarget::function_path(path.split("::"))
}

fn int_var(graph: &mut FunctionGraph) -> Variable {
    graph.alloc_value_var_with_type(ConcreteType::Signed)
}

fn stamp_int(var: &Variable) {
    FunctionGraph::set_concretetype_of_inline(var, ConcreteType::Signed);
}

fn int_block(graph: &mut FunctionGraph, n: usize) -> (crate::model::BlockId, Vec<Variable>) {
    let (id, args) = graph.create_block_with_arg_vars(n);
    for var in &args {
        stamp_int(var);
    }
    (id, args)
}

fn push_int(graph: &mut FunctionGraph, block: crate::model::BlockId, kind: OpKind) -> Variable {
    let var = int_var(graph);
    graph.push_op_with_result_var(block, kind, var.clone());
    var
}

fn header_load(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    header: &Variable,
    index: usize,
    word: usize,
) -> Variable {
    let offset = push_int(
        graph,
        block,
        OpKind::ConstInt(vec_word_offset(index, word) as i64),
    );
    push_int(
        graph,
        block,
        OpKind::RawLoad {
            base: header.clone(),
            offset,
            item_ty: ValueType::Int,
            itemsize: word,
            is_item_signed: false,
        },
    )
}

fn header_store(
    graph: &mut FunctionGraph,
    block: crate::model::BlockId,
    header: &Variable,
    index: usize,
    word: usize,
    value: Variable,
) {
    let offset = push_int(
        graph,
        block,
        OpKind::ConstInt(vec_word_offset(index, word) as i64),
    );
    graph.push_op_var(
        block,
        OpKind::RawStore {
            base: header.clone(),
            offset,
            value,
            item_ty: ValueType::Int,
            itemsize: word,
            is_item_signed: false,
        },
        false,
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::call::{CallControl, CallKind};
    use crate::model::{CallTarget, SpaceOperation};
    use std::collections::HashSet;

    fn cfg_has_back_edge(graph: &FunctionGraph) -> bool {
        fn visit(
            graph: &FunctionGraph,
            id: crate::model::BlockId,
            stack: &mut HashSet<crate::model::BlockId>,
            seen: &mut HashSet<crate::model::BlockId>,
        ) -> bool {
            if stack.contains(&id) {
                return true;
            }
            if !seen.insert(id) {
                return false;
            }
            stack.insert(id);
            for link in &graph.block(id).exits {
                if visit(graph, link.target, stack, seen) {
                    return true;
                }
            }
            stack.remove(&id);
            false
        }
        visit(
            graph,
            graph.startblock,
            &mut HashSet::new(),
            &mut HashSet::new(),
        )
    }

    fn call_leaf(op: &SpaceOperation) -> Option<&str> {
        match &op.kind {
            OpKind::Call {
                target: CallTarget::FunctionPath { segments, .. },
                ..
            } => segments.last().map(String::as_str),
            _ => None,
        }
    }

    #[test]
    fn helper_is_loop_free_candidate_with_wired_residuals() {
        let mut cc = CallControl::new();
        let path = extend_with_charp_path(&mut cc);
        assert!(
            cc.is_candidate(&path),
            "minted ll_extend_with_charp must be a candidate (`call.py` is_candidate)"
        );
        let graph = cc
            .function_graphs()
            .get(&path)
            .expect("minted helper graph")
            .clone();
        assert!(
            !cfg_has_back_edge(&graph),
            "helper must stay loop-free so look_inside_graph admits it"
        );
        let ops: Vec<&SpaceOperation> = graph
            .blocks
            .iter()
            .flat_map(|block| &block.operations)
            .collect();
        assert!(
            ops.iter()
                .any(|op| matches!(&op.kind, OpKind::RawLoad { .. })),
            "header length/cap/ptr are raw_load"
        );
        assert!(
            ops.iter()
                .any(|op| matches!(&op.kind, OpKind::RawStore { .. })),
            "header length/cap/ptr are raw_store"
        );
        assert!(
            ops.iter()
                .any(|op| call_leaf(op) == Some("vec_buf_realloc")),
            "grow arm residual is vec_buf_realloc; ops={ops:?}"
        );
        assert!(
            ops.iter()
                .any(|op| call_leaf(op) == Some("ll_slice_arraycopy_u8")),
            "copy residual is ll_slice_arraycopy_u8; ops={ops:?}"
        );
        assert!(
            !ops.iter()
                .any(|op| matches!(&op.kind, OpKind::ExtendWithCharp { .. })),
            "minted helper must not contain the high-level op"
        );

        let mut site = FunctionGraph::new("extend_site");
        let start = site.startblock;
        let lst = int_var(&mut site);
        let cp = int_var(&mut site);
        let count = int_var(&mut site);
        for (var, name) in [(&lst, "lst"), (&cp, "cp"), (&count, "count")] {
            site.push_inputarg_var(start, var.clone());
            site.push_op_with_result_var(
                start,
                OpKind::Input {
                    name: (*name).to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                var.clone(),
            );
        }
        site.push_op_var(
            start,
            OpKind::Call {
                target: CallTarget::from_call_path(&path),
                args: crate::model::call_args(vec![lst, cp, count]),
                result_ty: ValueType::Void,
            },
            false,
        );
        site.set_return(start, None);
        let site_path = CallPath::from_segments(["extend_site"]);
        cc.register_function_graph(site_path.clone(), site);
        cc.mark_portal(site_path.clone());
        let mut policy = crate::policy::DefaultJitPolicy::new();
        cc.find_all_graphs(&mut policy);

        let site_graph = cc
            .function_graphs()
            .get(&site_path)
            .expect("site graph")
            .clone();
        let op = site_graph
            .block(site_graph.startblock)
            .operations
            .iter()
            .find(|op| matches!(&op.kind, OpKind::Call { .. }))
            .expect("helper DirectCall");
        assert_eq!(
            cc.guess_call_kind(op),
            CallKind::Regular,
            "DirectCall of the minted helper must be regular, not residual"
        );
        assert_eq!(cc.graphs_from(op), Some(vec![path]));
        assert!(
            !matches!(&op.kind, OpKind::Call { target, .. } if target.is_closure_body()),
            "helper DirectCall must not be a closure-body FunDecl"
        );
    }

    /// Leftover `OpKind::ExtendWithCharp` on the rich spine must not
    /// survive jtransform as that high-level op, and must not residualize
    /// a closure-body FunDecl.
    #[test]
    fn leftover_extend_with_charp_is_not_a_closure_body_residual() {
        use crate::codewriter::jtransform::{GraphTransformConfig, Transformer};

        let mut cc = CallControl::new();
        cc.register_function_fnaddr(
            CallPath::from_segments(["majit_rlib", "lltypesystem", "rvec", "vec_buf_realloc"]),
            0x1000,
        );
        cc.register_function_fnaddr(
            CallPath::from_segments([
                "majit_rlib",
                "lltypesystem",
                "rvec",
                "ll_slice_arraycopy_u8",
            ]),
            0x2000,
        );
        let mut graph = FunctionGraph::new("extend_site");
        let start = graph.startblock;
        let lst = int_var(&mut graph);
        let cp = int_var(&mut graph);
        let count = int_var(&mut graph);
        for (var, name) in [(&lst, "lst"), (&cp, "cp"), (&count, "count")] {
            graph.push_inputarg_var(start, var.clone());
            graph.push_op_with_result_var(
                start,
                OpKind::Input {
                    name: (*name).to_string(),
                    ty: ValueType::Int,
                    class_root: None,
                    param: None,
                },
                var.clone(),
            );
        }
        graph.push_op_var(start, OpKind::ExtendWithCharp { lst, cp, count }, false);
        graph.set_return(start, None);

        let transformed = Transformer::new(&GraphTransformConfig::default())
            .with_callcontrol(&mut cc)
            .transform(&graph);
        let mut leftover = false;
        let mut residual_names_closure_body = false;
        for block in &transformed.graph.blocks {
            for op in &block.operations {
                match &op.kind {
                    OpKind::ExtendWithCharp { .. } => leftover = true,
                    OpKind::Call { target, .. } if target.is_closure_body() => {
                        residual_names_closure_body = true;
                    }
                    OpKind::CallResidual {
                        funcptr: crate::model::CallFuncPtr::Target(target),
                        ..
                    } if target.is_closure_body() => {
                        residual_names_closure_body = true;
                    }
                    _ => {}
                }
            }
        }
        assert!(!leftover, "ExtendWithCharp must not survive jtransform");
        assert!(
            !residual_names_closure_body,
            "no residual call may name a closure-body FunDecl"
        );
    }
}
