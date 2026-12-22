use indexmap::IndexMap;
use majit_ir::operand::Operand;
use majit_ir::{InputArgRc, OpCode, OpRc, OpRef, Type};

/// `x86/assembler.py genop_finish` requires `op.getdescr`. Backend-only
/// traces that skip the metainterp stamp a plain `SimpleFailDescr::finish`.
pub fn ensure_finish_descrs(operations: &[OpRc]) {
    for op in operations {
        if op.opcode == OpCode::Finish && op.getdescr().is_none() {
            let mut types = op.get_fail_arg_types_copy();
            if types.is_empty() {
                types = op
                    .args_slice()
                    .iter()
                    .map(|a| a.type_())
                    .filter(|t| *t != Type::Void)
                    .collect();
            }
            op.setdescr(majit_ir::descr::make_finish_descr(0, types));
        }
    }
}

/// Rebind every arg/failarg box to this trace's own `InputArgRc`/`OpRc`
/// producers (`runner_test.py` builds args from the producer box object).
pub fn rebind_trace_arg_boxes(inputargs: &[InputArgRc], operations: &[OpRc]) {
    ensure_finish_descrs(operations);
    let mut map = IndexMap::<OpRef, Operand>::new();
    for ia in inputargs {
        map.insert(ia.opref(), Operand::from_bound_inputarg(ia));
    }
    for op in operations {
        if op.opcode.result_type() != Type::Void {
            map.insert(op.pos().get(), Operand::from_bound_op(op));
        }
    }
    for op in operations {
        for slot in op.args_slice_mut() {
            if slot.is_constant() || slot.is_none() {
                continue;
            }
            if let Some(mapped) = map.get(&slot.to_opref()) {
                *slot = mapped.clone();
            }
        }
        op.map_failargs_in_place(|slot| {
            if slot.is_constant() || slot.is_none() {
                return;
            }
            if let Some(mapped) = map.get(&slot.to_opref()) {
                *slot = mapped.clone();
            }
        });
    }
}
