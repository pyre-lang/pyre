//! `rpython/jit/backend/llsupport/assembler.py` `BaseAssembler` debug counters.
//!
//! Per-loop/bridge execution counts (`jit-backend-counts`). The per-compile
//! `Asm` is not the long-lived assembler; this state lives on the CPU
//! (`DynasmBackend`) the way `BaseAssembler.loop_run_counters` lives on the
//! one assembler PyPy keeps per CPU.

use std::sync::atomic::{AtomicBool, AtomicI64, Ordering};

use majit_backend::LoopRun;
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
    loop_run_counters: parking_lot::Mutex<Vec<&'static DebugCounter>>,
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

    /// `BaseAssembler.get_loop_run_counters(self, index)`.
    pub fn get_loop_run_counters(&self, index: usize) -> &'static DebugCounter {
        self.loop_run_counters.lock()[index]
    }

    pub fn loop_run_counters_len(&self) -> usize {
        self.loop_run_counters.lock().len()
    }

    /// `x86/runner.py get_all_loop_runs` / `jit_hooks.py LOOP_RUN_CONTAINER`.
    pub fn get_all_loop_runs(&self) -> Vec<LoopRun> {
        self.loop_run_counters
            .lock()
            .iter()
            .map(|ll_s| LoopRun {
                type_: ll_s.type_,
                number: ll_s.number,
                counter: ll_s.i.load(Ordering::Relaxed),
            })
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
        if !(self.debug() || majit_rlib::rjitlog::jitlog_enabled()) {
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
        // YYY very minor leak -- we need the counters to stay alive
        // forever, just because we want to report them at the end
        // of the process
        let struct_: &'static DebugCounter = Box::leak(struct_);
        self.loop_run_counters.lock().push(struct_);
        struct_ as *const DebugCounter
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
    fn flush_trace_counters(&self) {
        // this is always called, the jitlog knows if it is enabled
        let counters = self.loop_run_counters.lock();
        for struct_ in counters.iter() {
            let i = struct_.i.load(Ordering::Relaxed);
            // only log if it has been executed
            if i > 0 {
                majit_rlib::rjitlog::log_jit_counter(struct_.type_, struct_.number, i);
            }
            // reset the counter, flush in a later point in time will
            // add up the counters!
            struct_.i.store(0, Ordering::Relaxed);
        }
        // here would be the point to free some counters
        // see YYY comment above! but first we should run this every once in a while
        // not just when jitlog_disable is called
    }
}

impl Default for AssemblerDebug {
    fn default() -> Self {
        Self::new()
    }
}
