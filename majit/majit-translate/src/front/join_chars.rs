//! `rstr.py` `LLHelpers.ll_join_chars`: copy a list of chars into a `STR`.
//!
//! ## Positioning
//!
//! A shared `&[u8]` is rstr `STR`. A `Vec<u8>` / `&mut [u8]` stays a list of
//! unsigned. Coercing that list into a shared byte slice is therefore a copy
//! (`bytearrayobject.py` `bytes_w` / `_join_chars`), not an identity view.
//!
//! Upstream:
//!
//! ```python
//! @jit.look_inside_iff(lambda length, chars, RES:
//!     jit.isconstant(length) and jit.isvirtual(chars))
//! def ll_join_chars(length, chars, RES):
//!     result = mallocstr(length)   # or mallocunicode
//!     for i in range(length):
//!         result.chars[i] = cast_primitive(Char, chars[i])
//!     return result
//! ```
//!
//! The front intercepts `Vec<u8>` deref / `as_slice` / `&vec[..]` when the
//! destination is a shared `&[u8]` and plants a call to this helper. The
//! helper is a translator-built rich-model graph registered on
//! `CallControl` before `find_all_graphs`, the same construction
//! [`crate::front::slice_ascii::register_first_non_ascii_char_helpers`]
//! uses. Annotator-known ops only: `__len`, `ArrayRead` → `getitem`,
//! `__majit_chr` → `builtin_chr` / `SomeChar`, and the
//! `__majit_stringbuilder_{new,append,build}` markers. The input is a
//! `Ref` so the caller's `SomeList` flows in; the result is `SomeString`.

use crate::codewriter::call::CallControl;
use crate::flowspace::model::Variable;
use crate::model::{CallTarget, FunctionGraph, OpKind, SpaceOperation, ValueType};
use crate::parse::CallPath;
use crate::runtime_names::shims::{
    CHR, STRINGBUILDER_APPEND, STRINGBUILDER_BUILD, STRINGBUILDER_NEW,
};

/// `rstr.py` `LLHelpers.ll_join_chars` specialized to `Ptr(STR)`.
pub(crate) const LL_JOIN_CHARS: &str = "ll_join_chars";

/// Inverse of [`LL_JOIN_CHARS`]: copy a `STR` into a list of unsigned
/// (`Vec<u8>`). `list(str)` yields `Char`; a `Vec<u8>` item is `r_uint`.
pub(crate) const LL_STR2UINTLIST: &str = "ll_str2uintlist";

/// `rffi.py` `charpsize2str`: CCHARP + length → `STR`.
///
/// Upstream is `mallocfn(size)` (`rstr.py` `mallocstr`) then
/// `copy_raw_to_string(cp, ll_str, 0, size)` then `hlstrtype(ll_str)`.
/// The front's mallocstr analogue is the same StringBuilder markers
/// [`LL_JOIN_CHARS`] uses; the copy is a raw-load of each `CHAR` into
/// that builder. The interned `majit_rlib::rffi::buffer::charpsize2str`
/// graph returns `Result<Vec<u8>, MemoryError>` and must not be the
/// Call target of a dest-Str site.
pub(crate) const LL_CHARPSIZE2STR: &str = "ll_charpsize2str";

/// CCHARP + length → list of unsigned (`Vec<u8>`).
///
/// Upstream is `rlist.py` `ll_newlist(LIST, size)` then
/// `ll_setitem_fast(l, i, cp[i])`. The interned
/// `majit_rlib::rffi::buffer::charpsize2str` graph returns
/// `Result<Vec<u8>, MemoryError>` and must not be the Call target of a
/// dest-list site.
pub(crate) const LL_CHARPSIZE2UINTLIST: &str = "ll_charpsize2uintlist";

/// Append CCHARP items onto an existing list of unsigned (`Vec<u8>`).
///
/// `rlist.py` `ll_extend_with_str` / `ll_extend_with_str_slice_startonly`:
/// `_ll_resize_ge(len1+len2)` then `ll_setitem_fast` of each source char.
/// The mint uses `vec::Vec::push` for `ll_setitem_fast` the same way
/// [`build_ll_charpsize2uintlist_graph`] does; push grows the dest
/// (`_ll_resize_ge`). The per-index load is `RawLoad` of CCHARP.
pub(crate) const LL_EXTEND_WITH_CHARP: &str = "ll_extend_with_charp";

/// Mint and register the look-inside `ll_join_chars` helper.
pub(crate) fn register_ll_join_chars_helper(cc: &mut CallControl) {
    let path = CallPath::from_segments([LL_JOIN_CHARS]);
    if cc.has_function_graph(&path) {
        return;
    }
    let mut graph = build_ll_join_chars_graph()
        .with_return_type(crate::translator::rtyper::cutover::STR_RETURN_TYPE);
    graph.return_is_str = true;
    cc.register_function_graph(path, graph);
}

/// Mint and register the look-inside inverse of [`LL_JOIN_CHARS`].
pub(crate) fn register_ll_str2uintlist_helper(cc: &mut CallControl) {
    let path = CallPath::from_segments([LL_STR2UINTLIST]);
    if cc.has_function_graph(&path) {
        return;
    }
    let mut graph = build_ll_str2uintlist_graph().with_return_type("ref");
    graph.return_is_str = false;
    graph.return_container_root = Some("Vec<u8>".to_string());
    cc.register_function_graph(path, graph);
}

/// Mint and register the look-inside [`LL_CHARPSIZE2STR`] helper.
pub(crate) fn register_ll_charpsize2str_helper(cc: &mut CallControl) {
    let path = CallPath::from_segments([LL_CHARPSIZE2STR]);
    if cc.has_function_graph(&path) {
        return;
    }
    let mut graph = build_ll_charpsize2str_graph()
        .with_return_type(crate::translator::rtyper::cutover::STR_RETURN_TYPE);
    graph.return_is_str = true;
    cc.register_function_graph(path, graph);
}

/// Mint and register the look-inside [`LL_CHARPSIZE2UINTLIST`] helper.
pub(crate) fn register_ll_charpsize2uintlist_helper(cc: &mut CallControl) {
    let path = CallPath::from_segments([LL_CHARPSIZE2UINTLIST]);
    if cc.has_function_graph(&path) {
        return;
    }
    let mut graph = build_ll_charpsize2uintlist_graph().with_return_type("ref");
    graph.return_is_str = false;
    graph.return_container_root = Some("Vec<u8>".to_string());
    cc.register_function_graph(path, graph);
}

/// Mint and register the look-inside [`LL_EXTEND_WITH_CHARP`] helper.
pub(crate) fn register_ll_extend_with_charp_helper(cc: &mut CallControl) {
    let path = CallPath::from_segments([LL_EXTEND_WITH_CHARP]);
    if cc.has_function_graph(&path) {
        return;
    }
    let graph = build_ll_extend_with_charp_graph();
    cc.register_function_graph(path, graph);
}

/// `ll_str2uintlist(s)`: `lst = []; for i in range(len(s)): lst.append(ord(s[i]))`.
pub(crate) fn build_ll_str2uintlist_graph() -> FunctionGraph {
    let mut graph = FunctionGraph::new(LL_STR2UINTLIST);
    let start = graph.startblock;

    let s = graph.alloc_value_var();
    graph.push_inputarg_var(start, s.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "s".to_string(),
            ty: ValueType::Str,
            class_root: None,
            param: None,
        },
        s.clone(),
    );

    let n = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(n.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path(["__strlen"]),
            args: crate::model::call_args(vec![s.clone()]),
            result_ty: ValueType::Int,
        },
    });
    let lst = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(lst.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path(["vec", "Vec", "new"]),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(None),
        },
    });
    let i = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(i.clone()),
        kind: OpKind::ConstInt(0),
    });

    let (loop_bb, loop_args) = graph.create_block_with_arg_vars(4);
    let (body_bb, body_args) = graph.create_block_with_arg_vars(4);
    let (done_bb, done_args) = graph.create_block_with_arg_vars(1);

    graph.set_goto(start, loop_bb, vec![s, n, i, lst]);

    let s_loop = loop_args[0].clone();
    let n_loop = loop_args[1].clone();
    let i_loop = loop_args[2].clone();
    let lst_loop = loop_args[3].clone();
    let lt = graph.alloc_value_var();
    graph.block_mut(loop_bb).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: i_loop.clone(),
            rhs: n_loop.clone(),
            result_ty: ValueType::Int,
        },
    });
    graph.set_branch(
        loop_bb,
        lt,
        body_bb,
        vec![
            s_loop.clone(),
            n_loop.clone(),
            i_loop.clone(),
            lst_loop.clone(),
        ],
        done_bb,
        vec![lst_loop.clone()],
    );

    let s_body = body_args[0].clone();
    let n_body = body_args[1].clone();
    let i_body = body_args[2].clone();
    let lst_body = body_args[3].clone();
    let byte = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(byte.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path(["__string_byte_getitem"]),
            args: crate::model::call_args(vec![s_body.clone(), i_body.clone()]),
            result_ty: ValueType::Unsigned,
        },
    });
    let void = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(void),
        kind: OpKind::Call {
            target: CallTarget::function_path(["vec", "Vec", "push"]),
            args: crate::model::call_args(vec![lst_body.clone(), byte]),
            result_ty: ValueType::Void,
        },
    });
    let one = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: i_body,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    graph.set_goto(body_bb, loop_bb, vec![s_body, n_body, i_next, lst_body]);

    let lst_done = done_args[0].clone();
    graph.set_return(done_bb, Some(lst_done));

    graph
}

/// `ll_join_chars(chars)`: `s = mallocstr(len(chars)); s.chars[i] = chr(chars[i])`.
pub(crate) fn build_ll_join_chars_graph() -> FunctionGraph {
    let mut graph = FunctionGraph::new(LL_JOIN_CHARS);
    let start = graph.startblock;

    let chars = graph.alloc_value_var();
    graph.push_inputarg_var(start, chars.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "chars".to_string(),
            ty: ValueType::Ref(None),
            // `[u8]` is the list-of-unsigned spelling (`is_list_container_spelling`);
            // a shared `&[u8]` would seed `SomeString`.
            class_root: Some("[u8]".to_string()),
            param: None,
        },
        chars.clone(),
    );

    let n = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(n.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path(["__len"]),
            args: crate::model::call_args(vec![chars.clone()]),
            result_ty: ValueType::Int,
        },
    });
    let builder = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(builder.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_NEW]),
            args: crate::model::call_args(vec![n.clone()]),
            result_ty: ValueType::StringBuilder,
        },
    });
    let i = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(i.clone()),
        kind: OpKind::ConstInt(0),
    });

    let (loop_bb, loop_args) = graph.create_block_with_arg_vars(4);
    let (body_bb, body_args) = graph.create_block_with_arg_vars(4);
    let (done_bb, done_args) = graph.create_block_with_arg_vars(1);

    graph.set_goto(start, loop_bb, vec![chars, n, i, builder]);

    let chars_loop = loop_args[0].clone();
    let n_loop = loop_args[1].clone();
    let i_loop = loop_args[2].clone();
    let builder_loop = loop_args[3].clone();
    let lt = graph.alloc_value_var();
    graph.block_mut(loop_bb).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: i_loop.clone(),
            rhs: n_loop.clone(),
            result_ty: ValueType::Int,
        },
    });
    graph.set_branch(
        loop_bb,
        lt,
        body_bb,
        vec![
            chars_loop.clone(),
            n_loop.clone(),
            i_loop.clone(),
            builder_loop.clone(),
        ],
        done_bb,
        vec![builder_loop.clone()],
    );

    let chars_body = body_args[0].clone();
    let n_body = body_args[1].clone();
    let i_body = body_args[2].clone();
    let builder_body = body_args[3].clone();
    let byte = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(byte.clone()),
        kind: OpKind::ArrayRead {
            base: chars_body.clone(),
            item_ty: ValueType::Unsigned,
            index: i_body.clone(),
            array_type_id: Some("[u8]".to_string()),
            array: Some(crate::codewriter::call::gcarray_char()),
            nolength: crate::front::typestr::nolength_from_array_type_id(Some("[u8]")),
            gckind: crate::front::typestr::gckind_from_array_type_id(Some("[u8]")),
            pure: false,
        },
    });
    let ch = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(ch.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([CHR]),
            args: crate::model::call_args(vec![byte]),
            result_ty: ValueType::Int,
        },
    });
    let void = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(void),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_APPEND]),
            args: crate::model::call_args(vec![builder_body.clone(), ch]),
            result_ty: ValueType::Void,
        },
    });
    let one = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: i_body,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    graph.set_goto(
        body_bb,
        loop_bb,
        vec![chars_body, n_body, i_next, builder_body],
    );

    let builder_done = done_args[0].clone();
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
    stamp_result_as_rstr_str(&result);
    graph.block_mut(done_bb).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_BUILD]),
            args: crate::model::call_args(vec![builder_done]),
            result_ty: ValueType::Str,
        },
    });
    graph.set_return(done_bb, Some(result));

    graph
}

/// `rffi.py` `charpsize2str(cp, size)`: `s = mallocstr(size)` then copy
/// `size` bytes from `cp` into `s`.
pub(crate) fn build_ll_charpsize2str_graph() -> FunctionGraph {
    let mut graph = FunctionGraph::new(LL_CHARPSIZE2STR);
    let start = graph.startblock;

    let cp = graph.alloc_value_var();
    graph.push_inputarg_var(start, cp.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "cp".to_string(),
            ty: ValueType::Int,
            // `rffi.py` `charpsize2str._annenforceargs_`: first arg is
            // CCHARP. `derive_subject_inputcells` seeds `SomePtr(CCHARP)`
            // only when this spelling is on the Input; `class_root: None`
            // would seed `SomeInteger` against the stamped CCHARP lltype.
            class_root: Some("CCHARP".to_string()),
            param: None,
        },
        cp.clone(),
    );
    stamp_input_as_ccharp(&cp);

    let n = graph.alloc_value_var();
    graph.push_inputarg_var(start, n.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "size".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
        n.clone(),
    );

    let builder = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(builder.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_NEW]),
            args: crate::model::call_args(vec![n.clone()]),
            result_ty: ValueType::StringBuilder,
        },
    });
    let i = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(i.clone()),
        kind: OpKind::ConstInt(0),
    });

    let (loop_bb, loop_args) = graph.create_block_with_arg_vars(4);
    let (body_bb, body_args) = graph.create_block_with_arg_vars(4);
    let (done_bb, done_args) = graph.create_block_with_arg_vars(1);

    graph.set_goto(start, loop_bb, vec![cp, n, i, builder]);

    let cp_loop = loop_args[0].clone();
    let n_loop = loop_args[1].clone();
    let i_loop = loop_args[2].clone();
    let builder_loop = loop_args[3].clone();
    let lt = graph.alloc_value_var();
    graph.block_mut(loop_bb).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: i_loop.clone(),
            rhs: n_loop.clone(),
            result_ty: ValueType::Int,
        },
    });
    graph.set_branch(
        loop_bb,
        lt,
        body_bb,
        vec![
            cp_loop.clone(),
            n_loop.clone(),
            i_loop.clone(),
            builder_loop.clone(),
        ],
        done_bb,
        vec![builder_loop.clone()],
    );

    let cp_body = body_args[0].clone();
    let n_body = body_args[1].clone();
    let i_body = body_args[2].clone();
    let builder_body = body_args[3].clone();
    let byte = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(byte.clone()),
        kind: OpKind::RawLoad {
            base: cp_body.clone(),
            offset: i_body.clone(),
            item_ty: ValueType::Unsigned,
            itemsize: 1,
            is_item_signed: false,
        },
    });
    let ch = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(ch.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([CHR]),
            args: crate::model::call_args(vec![byte]),
            result_ty: ValueType::Int,
        },
    });
    let void = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(void),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_APPEND]),
            args: crate::model::call_args(vec![builder_body.clone(), ch]),
            result_ty: ValueType::Void,
        },
    });
    let one = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: i_body,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    graph.set_goto(
        body_bb,
        loop_bb,
        vec![cp_body, n_body, i_next, builder_body],
    );

    let builder_done = done_args[0].clone();
    let result = graph.alloc_value_var_with_type(crate::model::ConcreteType::GcRef);
    stamp_result_as_rstr_str(&result);
    graph.block_mut(done_bb).operations.push(SpaceOperation {
        result: Some(result.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path([STRINGBUILDER_BUILD]),
            args: crate::model::call_args(vec![builder_done]),
            result_ty: ValueType::Str,
        },
    });
    graph.set_return(done_bb, Some(result));

    graph
}

/// `rlist.py` `ll_newlist` + `ll_setitem_fast` of `size` raw chars from
/// `cp` (`rffi.py` `charpsize2str` load). The list construction is the
/// `vec::Vec::new` / `vec::Vec::push` shape [`build_ll_str2uintlist_graph`]
/// already uses; the per-index load is the `RawLoad` of
/// [`build_ll_charpsize2str_graph`].
pub(crate) fn build_ll_charpsize2uintlist_graph() -> FunctionGraph {
    let mut graph = FunctionGraph::new(LL_CHARPSIZE2UINTLIST);
    let start = graph.startblock;

    let cp = graph.alloc_value_var();
    graph.push_inputarg_var(start, cp.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "cp".to_string(),
            ty: ValueType::Int,
            // `rffi.py` `charpsize2str._annenforceargs_`: first arg is
            // CCHARP. `derive_subject_inputcells` seeds `SomePtr(CCHARP)`
            // only when this spelling is on the Input; `class_root: None`
            // would seed `SomeInteger` against the stamped CCHARP lltype.
            class_root: Some("CCHARP".to_string()),
            param: None,
        },
        cp.clone(),
    );
    stamp_input_as_ccharp(&cp);

    let n = graph.alloc_value_var();
    graph.push_inputarg_var(start, n.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "size".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
        n.clone(),
    );

    let lst = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(lst.clone()),
        kind: OpKind::Call {
            target: CallTarget::function_path(["vec", "Vec", "new"]),
            args: crate::model::call_args(vec![]),
            result_ty: ValueType::Ref(None),
        },
    });
    let i = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(i.clone()),
        kind: OpKind::ConstInt(0),
    });

    let (loop_bb, loop_args) = graph.create_block_with_arg_vars(4);
    let (body_bb, body_args) = graph.create_block_with_arg_vars(4);
    let (done_bb, done_args) = graph.create_block_with_arg_vars(1);

    graph.set_goto(start, loop_bb, vec![cp, n, i, lst]);

    let cp_loop = loop_args[0].clone();
    let n_loop = loop_args[1].clone();
    let i_loop = loop_args[2].clone();
    let lst_loop = loop_args[3].clone();
    let lt = graph.alloc_value_var();
    graph.block_mut(loop_bb).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: i_loop.clone(),
            rhs: n_loop.clone(),
            result_ty: ValueType::Int,
        },
    });
    graph.set_branch(
        loop_bb,
        lt,
        body_bb,
        vec![
            cp_loop.clone(),
            n_loop.clone(),
            i_loop.clone(),
            lst_loop.clone(),
        ],
        done_bb,
        vec![lst_loop.clone()],
    );

    let cp_body = body_args[0].clone();
    let n_body = body_args[1].clone();
    let i_body = body_args[2].clone();
    let lst_body = body_args[3].clone();
    let byte = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(byte.clone()),
        kind: OpKind::RawLoad {
            base: cp_body.clone(),
            offset: i_body.clone(),
            item_ty: ValueType::Unsigned,
            itemsize: 1,
            is_item_signed: false,
        },
    });
    let void = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(void),
        kind: OpKind::Call {
            target: CallTarget::function_path(["vec", "Vec", "push"]),
            args: crate::model::call_args(vec![lst_body.clone(), byte]),
            result_ty: ValueType::Void,
        },
    });
    let one = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: i_body,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    graph.set_goto(body_bb, loop_bb, vec![cp_body, n_body, i_next, lst_body]);

    let lst_done = done_args[0].clone();
    graph.set_return(done_bb, Some(lst_done));

    graph
}

/// `rlist.py` `ll_extend_with_str_slice_startonly`: grow `lst` then
/// `ll_setitem_fast` of `size` raw chars from `cp`. `vec::Vec::push`
/// is the `ll_setitem_fast` mint [`build_ll_charpsize2uintlist_graph`]
/// already uses; push grows the dest (`_ll_resize_ge`).
pub(crate) fn build_ll_extend_with_charp_graph() -> FunctionGraph {
    let mut graph = FunctionGraph::new(LL_EXTEND_WITH_CHARP);
    let start = graph.startblock;

    let lst = graph.alloc_value_var();
    graph.push_inputarg_var(start, lst.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "lst".to_string(),
            ty: ValueType::Ref(None),
            class_root: None,
            param: None,
        },
        lst.clone(),
    );

    let cp = graph.alloc_value_var();
    graph.push_inputarg_var(start, cp.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "cp".to_string(),
            ty: ValueType::Int,
            class_root: Some("CCHARP".to_string()),
            param: None,
        },
        cp.clone(),
    );
    stamp_input_as_ccharp(&cp);

    let n = graph.alloc_value_var();
    graph.push_inputarg_var(start, n.clone());
    graph.push_op_with_result_var(
        start,
        OpKind::Input {
            name: "size".to_string(),
            ty: ValueType::Int,
            class_root: None,
            param: None,
        },
        n.clone(),
    );

    let i = graph.alloc_value_var();
    graph.block_mut(start).operations.push(SpaceOperation {
        result: Some(i.clone()),
        kind: OpKind::ConstInt(0),
    });

    let (loop_bb, loop_args) = graph.create_block_with_arg_vars(4);
    let (body_bb, body_args) = graph.create_block_with_arg_vars(4);
    let (done_bb, _) = graph.create_block_with_arg_vars(0);

    graph.set_goto(start, loop_bb, vec![lst, cp, n, i]);

    let lst_loop = loop_args[0].clone();
    let cp_loop = loop_args[1].clone();
    let n_loop = loop_args[2].clone();
    let i_loop = loop_args[3].clone();
    let lt = graph.alloc_value_var();
    graph.block_mut(loop_bb).operations.push(SpaceOperation {
        result: Some(lt.clone()),
        kind: OpKind::BinOp {
            op: "lt".to_string(),
            lhs: i_loop.clone(),
            rhs: n_loop.clone(),
            result_ty: ValueType::Int,
        },
    });
    graph.set_branch(
        loop_bb,
        lt,
        body_bb,
        vec![
            lst_loop.clone(),
            cp_loop.clone(),
            n_loop.clone(),
            i_loop.clone(),
        ],
        done_bb,
        vec![],
    );

    let lst_body = body_args[0].clone();
    let cp_body = body_args[1].clone();
    let n_body = body_args[2].clone();
    let i_body = body_args[3].clone();
    let byte = graph.alloc_value_var_with_type(crate::model::ConcreteType::Signed);
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(byte.clone()),
        kind: OpKind::RawLoad {
            base: cp_body.clone(),
            offset: i_body.clone(),
            item_ty: ValueType::Unsigned,
            itemsize: 1,
            is_item_signed: false,
        },
    });
    let void = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(void),
        kind: OpKind::Call {
            target: CallTarget::function_path(["vec", "Vec", "push"]),
            args: crate::model::call_args(vec![lst_body.clone(), byte]),
            result_ty: ValueType::Void,
        },
    });
    let one = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(one.clone()),
        kind: OpKind::ConstInt(1),
    });
    let i_next = graph.alloc_value_var();
    graph.block_mut(body_bb).operations.push(SpaceOperation {
        result: Some(i_next.clone()),
        kind: OpKind::BinOp {
            op: "add".to_string(),
            lhs: i_body,
            rhs: one,
            result_ty: ValueType::Int,
        },
    });
    graph.set_goto(body_bb, loop_bb, vec![lst_body, cp_body, n_body, i_next]);

    graph.set_return(done_bb, None);

    graph
}

fn stamp_result_as_rstr_str(var: &Variable) {
    use crate::translator::rtyper::lltypesystem::rstr::STRPTR;
    FunctionGraph::set_concretetype_of_inline(var, crate::model::ConcreteType::GcRef);
    var.set_concretetype(Some(STRPTR.clone()));
}

fn stamp_input_as_ccharp(var: &Variable) {
    use crate::translator::rtyper::lltypesystem::rffi::CCHARP;
    var.set_concretetype(Some((*CCHARP).clone()));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codewriter::call::CallControl;
    use crate::model::CallTarget;

    fn has_path(g: &FunctionGraph, leaf: &str) -> bool {
        g.blocks.iter().any(|block| {
            block.operations.iter().any(|op| {
                matches!(
                    &op.kind,
                    OpKind::Call { target: CallTarget::FunctionPath { segments, .. }, .. }
                        if segments.last().map(String::as_str) == Some(leaf)
                )
            })
        })
    }

    fn has_loop_back_edge(g: &FunctionGraph) -> bool {
        g.blocks.iter().any(|block| {
            block.exits.iter().any(|exit| {
                g.blocks[exit.target.0]
                    .exits
                    .iter()
                    .any(|back| back.target == block.id)
            })
        })
    }

    #[test]
    fn helper_graph_copies_list_chars_into_a_str() {
        let g = build_ll_join_chars_graph();
        assert!(has_path(&g, "__len"), "list length is __len");
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::ArrayRead {
                            array_type_id: Some(id),
                            array: _,
                            ..
                        } if id == "[u8]"
                    )
                })
            }),
            "list byte is ArrayRead"
        );
        assert!(has_path(&g, CHR), "byte to char is builtin chr");
        assert!(
            has_path(&g, STRINGBUILDER_NEW),
            "mallocstr analogue is StringBuilder::new(n)"
        );
        assert!(has_path(&g, STRINGBUILDER_APPEND));
        assert!(has_path(&g, STRINGBUILDER_BUILD));
        assert!(has_loop_back_edge(&g), "the copy loops over chars");
        assert!(!has_path(&g, "__strlen"));
        assert!(!has_path(&g, "__string_byte_getitem"));
    }

    #[test]
    fn helper_is_registered_on_call_control() {
        let mut cc = CallControl::new();
        register_ll_join_chars_helper(&mut cc);
        let path = CallPath::from_segments([LL_JOIN_CHARS]);
        assert!(cc.has_function_graph(&path));
        register_ll_join_chars_helper(&mut cc);
        assert!(cc.has_function_graph(&path));
    }

    fn cp_input(g: &FunctionGraph) -> Option<&OpKind> {
        g.blocks.iter().find_map(|block| {
            block.operations.iter().find_map(|op| match &op.kind {
                OpKind::Input { name, .. } if name == "cp" => Some(&op.kind),
                _ => None,
            })
        })
    }

    #[test]
    fn charpsize2str_helper_copies_window_bytes_into_a_str() {
        let g = build_ll_charpsize2str_graph();
        match cp_input(&g) {
            Some(OpKind::Input {
                ty: ValueType::Int,
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("cp Input is Int + class_root CCHARP, got {other:?}"),
        }
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::RawLoad {
                            itemsize: 1,
                            item_ty: ValueType::Unsigned,
                            ..
                        }
                    )
                })
            }),
            "window byte is RawLoad of CHAR"
        );
        assert!(has_path(&g, CHR), "byte to char is builtin chr");
        assert!(
            has_path(&g, STRINGBUILDER_NEW),
            "mallocstr analogue is StringBuilder::new(n)"
        );
        assert!(has_path(&g, STRINGBUILDER_APPEND));
        assert!(has_path(&g, STRINGBUILDER_BUILD));
        assert!(has_loop_back_edge(&g), "the copy loops over bytes");
        assert!(!has_path(&g, "charpsize2str"));
        assert!(!has_path(&g, "__len"));
    }

    #[test]
    fn charpsize2str_helper_is_registered_on_call_control() {
        let mut cc = CallControl::new();
        register_ll_charpsize2str_helper(&mut cc);
        let path = CallPath::from_segments([LL_CHARPSIZE2STR]);
        assert!(cc.has_function_graph(&path));
        register_ll_charpsize2str_helper(&mut cc);
        assert!(cc.has_function_graph(&path));
        let g = cc
            .function_graphs()
            .get_built(&path)
            .expect("registered helper graph");
        assert!(g.return_is_str);
        assert_eq!(
            g.return_type.as_deref(),
            Some(crate::translator::rtyper::cutover::STR_RETURN_TYPE)
        );
        match cp_input(&g) {
            Some(OpKind::Input {
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("registered helper cp Input class_root is CCHARP, got {other:?}"),
        }
    }

    #[test]
    fn charpsize2uintlist_helper_copies_window_bytes_into_a_uint_list() {
        let g = build_ll_charpsize2uintlist_graph();
        match cp_input(&g) {
            Some(OpKind::Input {
                ty: ValueType::Int,
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("cp Input is Int + class_root CCHARP, got {other:?}"),
        }
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::RawLoad {
                            itemsize: 1,
                            item_ty: ValueType::Unsigned,
                            ..
                        }
                    )
                })
            }),
            "window byte is RawLoad of CHAR"
        );
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_ctor_path(segments)
                    )
                })
            }),
            "fresh list is vec::Vec::new (`rlist.py` ll_newlist)"
        );
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_push_path(segments)
                    )
                })
            }),
            "store is vec::Vec::push (`rlist.py` ll_setitem_fast)"
        );
        assert!(has_loop_back_edge(&g), "the copy loops over bytes");
        assert!(!has_path(&g, "charpsize2str"));
        assert!(!has_path(&g, LL_CHARPSIZE2STR));
        assert!(!has_path(&g, LL_STR2UINTLIST));
        assert!(!has_path(&g, STRINGBUILDER_NEW));
        assert!(!has_path(&g, CHR));
        assert!(!g.return_is_str);
    }

    #[test]
    fn charpsize2uintlist_helper_is_registered_on_call_control() {
        let mut cc = CallControl::new();
        register_ll_charpsize2uintlist_helper(&mut cc);
        let path = CallPath::from_segments([LL_CHARPSIZE2UINTLIST]);
        assert!(cc.has_function_graph(&path));
        register_ll_charpsize2uintlist_helper(&mut cc);
        assert!(cc.has_function_graph(&path));
        let g = cc
            .function_graphs()
            .get_built(&path)
            .expect("registered helper graph");
        assert!(!g.return_is_str);
        assert_eq!(g.return_type.as_deref(), Some("ref"));
        assert_eq!(g.return_container_root.as_deref(), Some("Vec<u8>"));
        match cp_input(&g) {
            Some(OpKind::Input {
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("registered helper cp Input class_root is CCHARP, got {other:?}"),
        }
    }

    #[test]
    fn extend_with_charp_helper_appends_window_bytes_onto_a_uint_list() {
        let g = build_ll_extend_with_charp_graph();
        match cp_input(&g) {
            Some(OpKind::Input {
                ty: ValueType::Int,
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("cp Input is Int + class_root CCHARP, got {other:?}"),
        }
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Input {
                            name,
                            ty: ValueType::Ref(_),
                            ..
                        } if name == "lst"
                    )
                })
            }),
            "dest list is the lst Input"
        );
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::RawLoad {
                            itemsize: 1,
                            item_ty: ValueType::Unsigned,
                            ..
                        }
                    )
                })
            }),
            "window byte is RawLoad of CHAR"
        );
        assert!(
            !g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_ctor_path(segments)
                    )
                })
            }),
            "extend does not allocate a fresh list (`rlist.py` ll_extend_with_str)"
        );
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_push_path(segments)
                    )
                })
            }),
            "store is vec::Vec::push (`rlist.py` ll_setitem_fast)"
        );
        assert!(has_loop_back_edge(&g), "the copy loops over bytes");
        assert!(!has_path(&g, LL_CHARPSIZE2UINTLIST));
        assert!(!has_path(&g, LL_CHARPSIZE2STR));
        assert!(!has_path(&g, LL_STR2UINTLIST));
        assert!(!has_path(&g, STRINGBUILDER_NEW));
        assert!(!g.return_is_str);
    }

    #[test]
    fn extend_with_charp_helper_is_registered_on_call_control() {
        let mut cc = CallControl::new();
        register_ll_extend_with_charp_helper(&mut cc);
        let path = CallPath::from_segments([LL_EXTEND_WITH_CHARP]);
        assert!(cc.has_function_graph(&path));
        register_ll_extend_with_charp_helper(&mut cc);
        assert!(cc.has_function_graph(&path));
        let g = cc
            .function_graphs()
            .get_built(&path)
            .expect("registered helper graph");
        assert!(!g.return_is_str);
        match cp_input(&g) {
            Some(OpKind::Input {
                class_root: Some(root),
                ..
            }) if root == "CCHARP" => {}
            other => panic!("registered helper cp Input class_root is CCHARP, got {other:?}"),
        }
    }

    #[test]
    fn inverse_helper_graph_copies_str_chars_into_a_uint_list() {
        let g = build_ll_str2uintlist_graph();
        assert!(has_path(&g, "__strlen"), "string length is __strlen");
        assert!(has_path(&g, "__string_byte_getitem"), "byte is ord(s[i])");
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_ctor_path(segments)
                    )
                })
            }),
            "empty list is vec::Vec::new"
        );
        assert!(
            g.blocks.iter().any(|block| {
                block.operations.iter().any(|op| {
                    matches!(
                        &op.kind,
                        OpKind::Call {
                            target: CallTarget::FunctionPath { segments, .. },
                            ..
                        } if is_vec_push_path(segments)
                    )
                })
            }),
            "append is vec::Vec::push"
        );
        assert!(has_loop_back_edge(&g), "the copy loops over chars");
        assert!(!has_path(&g, "__len"));
        assert!(!g.return_is_str);
    }

    #[test]
    fn inverse_helper_is_registered_on_call_control() {
        let mut cc = CallControl::new();
        register_ll_str2uintlist_helper(&mut cc);
        let path = CallPath::from_segments([LL_STR2UINTLIST]);
        assert!(cc.has_function_graph(&path));
        register_ll_str2uintlist_helper(&mut cc);
        assert!(cc.has_function_graph(&path));
        let g = build_ll_str2uintlist_graph();
        assert!(!g.return_is_str);
    }

    fn is_vec_ctor_path(segments: &[String]) -> bool {
        segments == ["vec", "Vec", "new"]
    }

    fn is_vec_push_path(segments: &[String]) -> bool {
        segments == ["vec", "Vec", "push"]
    }
}
