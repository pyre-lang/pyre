//! `rpython/jit/backend/llsupport/assembler.py` `BaseAssembler` debug counters.
//!
//! Per-loop/bridge execution counts (`jit-backend-counts`). The per-compile
//! `Asm` is not the long-lived assembler; this state lives on the CPU
//! (`DynasmBackend`) the way `BaseAssembler.loop_run_counters` lives on the
//! one assembler PyPy keeps per CPU.

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use majit_ir::debug::{debug_print, debug_start, debug_stop, have_debug_prints_for};
use majit_ir::{CompileArena, DescrRef, Op, OpCode, OpRc, Value, descr_identity};

/// `llsupport/assembler.py` `DEBUG_COUNTER`.
///
/// `i` is the first field, at offset 0: x86 `INC` / aarch64 `ldr`+`add`+`str`
/// of the struct address increment this word.
#[repr(C)]
pub struct DebugCounter {
    pub i: AtomicI64,
    /// `'b'`ridge, `'l'`abel, or `'e'`ntry point.
    pub type_: u8,
    pub number: i64,
}

/// `BaseAssembler._debug` + `loop_run_counters`.
pub struct AssemblerDebug {
    _debug: AtomicBool,
    loop_run_counters: parking_lot::Mutex<Vec<Box<DebugCounter>>>,
}

impl AssemblerDebug {
    pub fn new() -> Self {
        Self {
            _debug: AtomicBool::new(false),
            loop_run_counters: parking_lot::Mutex::new(Vec::new()),
        }
    }

    #[inline]
    pub fn debug(&self) -> bool {
        self._debug.load(Ordering::Relaxed)
    }

    /// `BaseAssembler.set_debug`. Returns the previous setting.
    pub fn set_debug(&self, v: bool) -> bool {
        self._debug.swap(v, Ordering::Relaxed)
    }

    /// `BaseAssembler.setup_once`: if `_debug` is already set, leave it
    /// (`set_debug` was called by hand before assembler init); otherwise
    /// `set_debug(have_debug_prints_for('jit-backend-counts'))`.
    pub fn setup_once(&self) {
        if !self.debug() {
            self.set_debug(have_debug_prints_for("jit-backend-counts"));
        }
    }

    /// `BaseAssembler.get_loop_run_counters` — `(type, number, i)` for each
    /// registered counter, in registration order.
    pub fn get_loop_run_counters(&self) -> Vec<(u8, i64, i64)> {
        self.loop_run_counters
            .lock()
            .iter()
            .map(|ll_s| (ll_s.type_, ll_s.number, ll_s.i.load(Ordering::Relaxed)))
            .collect()
    }

    /// `model.py` `AbstractCPU.get_all_loop_runs` — `(number, counter)`.
    pub fn get_all_loop_runs(&self) -> Vec<(u64, u64)> {
        self.loop_run_counters
            .lock()
            .iter()
            .map(|ll_s| (ll_s.number as u64, ll_s.i.load(Ordering::Relaxed) as u64))
            .collect()
    }

    /// `BaseAssembler._inject_debugging_code`.
    pub fn inject_debugging_code(
        &self,
        operations: &[OpRc],
        tp: u8,
        number: i64,
        arena: &CompileArena,
    ) -> Vec<OpRc> {
        if !self.debug() {
            return operations.to_vec();
        }
        let mut newoperations = Vec::with_capacity(operations.len() + 8);
        self.append_debugging_code(&mut newoperations, tp, number, None, arena);
        for op in operations {
            newoperations.push(OpRc::clone(op));
            if op.opcode == OpCode::Label {
                self.append_debugging_code(
                    &mut newoperations,
                    b'l',
                    number,
                    op.getdescr().as_ref(),
                    arena,
                );
            }
        }
        newoperations
    }

    /// `BaseAssembler._append_debugging_code`.
    fn append_debugging_code(
        &self,
        operations: &mut Vec<OpRc>,
        tp: u8,
        number: i64,
        token: Option<&DescrRef>,
        arena: &CompileArena,
    ) {
        let counter = self.register_counter(tp, number, token);
        let c_adr = arena.mint_const(Value::Int(counter as i64));
        operations.push(OpRc::new(Op::new(OpCode::IncrementDebugCounter, &[c_adr])));
    }

    /// `BaseAssembler._register_counter`.
    fn register_counter(
        &self,
        tp: u8,
        number: i64,
        token: Option<&DescrRef>,
    ) -> *const DebugCounter {
        let struct_ = Box::new(DebugCounter {
            i: AtomicI64::new(0),
            type_: tp,
            number: if tp == b'b' || tp == b'e' {
                number
            } else {
                let token = token.expect("LABEL descr for type 'l'");
                descr_identity(token) as i64
            },
        });
        let ptr = &*struct_ as *const DebugCounter;
        self.loop_run_counters.lock().push(struct_);
        ptr
    }

    /// `BaseAssembler.finish_once`.
    pub fn finish_once(&self) {
        if self.debug() {
            debug_start("jit-backend-counts");
            {
                let counters = self.loop_run_counters.lock();
                for struct_ in counters.iter() {
                    let prefix = if struct_.type_ == b'l' {
                        format!("TargetToken({})", struct_.number)
                    } else {
                        let num = if struct_.number == -1 {
                            "-1".to_string()
                        } else {
                            format!("{}", struct_.number as u64)
                        };
                        if struct_.type_ == b'b' {
                            format!("bridge {num}")
                        } else {
                            format!("entry {num}")
                        }
                    };
                    debug_print(&format!("{}:{}", prefix, struct_.i.load(Ordering::Relaxed)));
                }
            }
            debug_stop("jit-backend-counts");
        }
        self.flush_trace_counters();
    }

    /// `BaseAssembler.flush_trace_counters`.
    ///
    /// `jl._log_jit_counter` lives in `rlib/rjitlog`; this crate has no
    /// jitlog writer. Counters stay live for `get_all_loop_runs` / the
    /// text `jit-backend-counts` dump.
    fn flush_trace_counters(&self) {}
}

impl Default for AssemblerDebug {
    fn default() -> Self {
        Self::new()
    }
}
