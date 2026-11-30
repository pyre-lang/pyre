//! `semantic_fallthrough_pc` — the tracer's auto-advance PC rule.
//!
//! The trait meta-interpreter (`PyreMetaInterp`, RPython MetaInterp
//! pyjitpl.py) is retired; the FBW walker
//! (`jitcode_dispatch`) is the sole tracer.  Only the shared fallthrough-PC
//! rule the codewriter and runtime both key off survives in this module.

use pyre_interpreter::CodeObject;
use pyre_interpreter::bytecode::Instruction;

/// The PC the tracer auto-advances to after `pc` (skipping
/// `ExtendedArg` / `Resume` / `Nop` / `Cache` / `NotTaken`), i.e. the
/// value the tracer stores in `MIFrame::fallthrough_pc`.  `pub` so the
/// codewriter's splice resume-coverage gate can compute a can-raise op's
/// `after_residual_call` resume PC the same way the runtime does
/// (trace_opcode.rs `resume_pc = self.fallthrough_pc`); the sparse
/// resume resolver reuses it so the can-raise fallthrough resume marker
/// keys off the SAME pc the runtime records in the guard's resume data.
pub fn semantic_fallthrough_pc(code: &CodeObject, pc: usize) -> usize {
    let mut next_pc = pc.saturating_add(1);
    loop {
        match pyre_interpreter::decode_instruction_at(code, next_pc) {
            Some((
                Instruction::ExtendedArg
                | Instruction::Resume { .. }
                | Instruction::Nop
                | Instruction::Cache
                | Instruction::NotTaken,
                _,
            )) => next_pc += 1,
            _ => return next_pc,
        }
    }
}

/// Interpreter lasti after a completed jitcode call.
///
/// `blackhole.py` `_copy_data_from_miframe` and `resume.py`
/// `blackhole_from_resumedata` resume at the jitcode pc past the call.
/// Mapping that word onto the Python opcode that emitted the call would
/// re-run an already-executed LOAD_ATTR / BINARY_OP / CALL against a
/// consumed stack. Trivia inside a CALL still skips forward; every other
/// real opcode fallthroughs the same way a CALL does.
pub fn resume_py_pc_after_python_call(code: &CodeObject, containing_py: usize) -> usize {
    match pyre_interpreter::decode_instruction_at(code, containing_py) {
        Some((
            Instruction::ExtendedArg
            | Instruction::Resume { .. }
            | Instruction::Nop
            | Instruction::Cache
            | Instruction::NotTaken,
            _,
        )) => crate::jitcode_dispatch::skip_python_trivia_forward(code, containing_py),
        Some(_) => semantic_fallthrough_pc(code, containing_py),
        None => containing_py,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyre_interpreter::bytecode::Instruction;

    fn first_pc(code: &CodeObject, pred: impl Fn(&Instruction) -> bool) -> usize {
        for pc in 0..code.instructions.len() {
            if let Some((ins, _)) = pyre_interpreter::decode_instruction_at(code, pc) {
                if pred(&ins) {
                    return pc;
                }
            }
        }
        panic!("opcode not found");
    }

    /// A completed LOAD_ATTR / BINARY_OP helper must hand the interpreter
    /// the successor (`blackhole.py` `_copy_data_from_miframe` /
    /// `resume.py` `blackhole_from_resumedata`). Staying on the opcode
    /// re-runs it against a consumed stack.
    #[test]
    fn resume_py_pc_after_python_call_fallthroughs_completed_non_call() {
        pyre_interpreter::module::thread::ensure_runtime_thread();

        let code = pyre_interpreter::compile_exec("x.a").expect("x.a should compile");
        let load_attr = first_pc(&code, |i| matches!(i, Instruction::LoadAttr { .. }));
        let want = semantic_fallthrough_pc(&code, load_attr);
        assert_ne!(
            want, load_attr,
            "LOAD_ATTR at {load_attr} must have a distinct fallthrough"
        );
        assert_eq!(resume_py_pc_after_python_call(&code, load_attr), want);

        let code = pyre_interpreter::compile_exec("a + b").expect("a + b should compile");
        let binop = first_pc(&code, |i| matches!(i, Instruction::BinaryOp { .. }));
        let want = semantic_fallthrough_pc(&code, binop);
        assert_ne!(
            want, binop,
            "BINARY_OP at {binop} must have a distinct fallthrough"
        );
        assert_eq!(resume_py_pc_after_python_call(&code, binop), want);
    }
}
