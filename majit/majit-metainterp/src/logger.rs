//! RPython parity module for `rpython/jit/metainterp/logger.py`.
//!
//! The implementation lives in `majit_trace` with the trace recorder, but the
//! upstream import path is `metainterp.logger`.

// This module is an import-path parity surface; callers may use the upstream
// path even when this crate itself does not.
#[allow(unused_imports)]
pub use majit_trace::logger::{
    JitTimer, LogOperations, Logger, TraceRecord, int_could_be_an_address, stats_enabled,
};

/// logger.py `Logger.log_loop_from_trace`: the `jit-log-noopt` section, headed
/// by the traced op count.
pub fn log_loop_from_trace<
    T: AsRef<majit_ir::Op>,
    V: std::fmt::Debug,
    C: majit_ir::resoperation::ConstLookup<V>,
>(
    ops: &[T],
    constants: &C,
) {
    let _s = crate::debug::scope("jit-log-noopt");
    if !crate::debug::have_debug_prints() {
        return;
    }
    crate::debug::debug_print(&format!("# Traced loop or bridge with {} ops", ops.len()));
    for line in majit_ir::format_trace(ops, constants).lines() {
        crate::debug::debug_print(line);
    }
}

/// Extract a `GreenKey` from the trailing arguments (`args[3..]`) of a
/// `DebugMergePoint` op. Preserves empty green keys for zero-green-argument
/// drivers (`pypy/module/pypyjit/interp_resop.py` `wrap_oplist`).
pub(crate) fn green_key_from_dmp_args(args: &[majit_ir::operand::Operand]) -> majit_ir::GreenKey {
    let mut gk = majit_ir::GreenKey::default();
    for arg in args.iter().skip(3) {
        match arg.const_value() {
            Some(majit_ir::Value::Int(v)) => {
                gk.values.push(v);
                gk.types.push(majit_ir::GreenType::Int);
            }
            Some(majit_ir::Value::Ref(r)) => {
                gk.values.push(r.0 as i64);
                gk.types.push(majit_ir::GreenType::Ref);
            }
            Some(majit_ir::Value::Float(f)) => {
                gk.values.push(f.to_bits() as i64);
                gk.types.push(majit_ir::GreenType::Float);
            }
            Some(majit_ir::Value::Void) | None => {}
        }
    }
    gk
}

/// Port of `rpython/jit/metainterp/logger.py` `LogOperations` formatter for
/// `ResOperation` repr strings exposed through `JitHookInterface` / `pypyjit`.
pub(crate) struct LogOperationsFormatter<'a> {
    guard_number: bool,
    memo: crate::FxIndexMap<u64, usize>,
    location_lookup: &'a dyn Fn(usize, u64) -> String,
}

impl<'a> LogOperationsFormatter<'a> {
    pub(crate) fn new(
        guard_number: bool,
        location_lookup: &'a dyn Fn(usize, u64) -> String,
    ) -> Self {
        Self {
            guard_number,
            memo: crate::FxIndexMap::default(),
            location_lookup,
        }
    }

    fn memo_num(&mut self, key: u64) -> usize {
        let next = self.memo.len();
        *self.memo.entry(key).or_insert(next)
    }

    /// `logger.py` `LogOperations.repr_of_arg`.
    pub(crate) fn repr_of_arg(&mut self, arg: &majit_ir::operand::Operand) -> String {
        let mv = self.memo_num(arg.identity_key());
        if arg.is_none() {
            return "None".to_string();
        }
        if let Some(val) = arg.const_value() {
            return match val {
                majit_ir::Value::Int(v) => v.to_string(),
                majit_ir::Value::Ref(r) => {
                    if r.0 != 0 {
                        format!("ConstPtr(ptr{mv})")
                    } else {
                        "ConstPtr(null)".to_string()
                    }
                }
                majit_ir::Value::Float(f) => format!("{f:?}"),
                majit_ir::Value::Void => "?".to_string(),
            };
        }
        if arg.is_vector() {
            return format!("v{mv}");
        }
        match arg.type_() {
            majit_ir::Type::Int => format!("i{mv}"),
            majit_ir::Type::Ref => format!("p{mv}"),
            majit_ir::Type::Float => format!("f{mv}"),
            majit_ir::Type::Void => "?".to_string(),
        }
    }

    fn repr_of_op_result(&mut self, op: &majit_ir::Op) -> String {
        // `OP_OP == 0` in `majit-ir/src/operand.rs`, so the raw `*const Op`
        // matches `Operand::from_bound_op(&op_rc).identity_key()`.
        let key = op as *const majit_ir::Op as u64;
        let mv = self.memo_num(key);
        if op.is_vector() {
            return format!("v{mv}");
        }
        let tp = op.pos().get().ty().unwrap_or(op.type_);
        match tp {
            majit_ir::Type::Int => format!("i{mv}"),
            majit_ir::Type::Ref => format!("p{mv}"),
            majit_ir::Type::Float => format!("f{mv}"),
            majit_ir::Type::Void => "?".to_string(),
        }
    }

    /// `logger.py` `LogOperations.repr_of_resop`.
    pub(crate) fn repr_of_resop(&mut self, op: &majit_ir::Op, ops_offset: Option<i64>) -> String {
        use majit_ir::{OpCode, Type, Value};

        if op.opcode == OpCode::DebugMergePoint {
            let args = op.getarglist();
            let jd_idx = args
                .first()
                .and_then(|a| match a.const_value() {
                    Some(Value::Int(v)) if v >= 0 => Some(v as usize),
                    _ => None,
                })
                .unwrap_or(0);
            let call_depth = args
                .get(1)
                .and_then(|a| match a.const_value() {
                    Some(Value::Int(v)) => Some(v),
                    _ => None,
                })
                .unwrap_or(0);
            let call_id = args
                .get(2)
                .and_then(|a| match a.const_value() {
                    Some(Value::Int(v)) => Some(v),
                    _ => None,
                })
                .unwrap_or(0);
            let gk = green_key_from_dmp_args(&args);
            let s = (self.location_lookup)(jd_idx, gk.get_uhash()).replace(',', ".");
            return format!("debug_merge_point({call_depth}, {call_id}, '{s}')");
        }
        if op.opcode == OpCode::JitDebug {
            let args = op.getarglist();
            let s = args
                .first()
                .map(|a| self.repr_of_arg(a).replace(',', "."))
                .unwrap_or_default();
            let mut s2 = String::new();
            for box_arg in args.iter().skip(1) {
                match box_arg.const_value() {
                    Some(Value::Int(v)) => {
                        s2.push_str(&format!(", {v}"));
                    }
                    _ => {
                        s2.push_str(", box");
                    }
                }
            }
            return format!("jit_debug('{s}'{s2})");
        }

        let s_offset = match ops_offset.unwrap_or(-1) {
            -1 => String::new(),
            ofs => format!("+{ofs}: "),
        };
        // `logger.py` `LogOperations.repr_of_resop` formats arguments before
        // the result box so arguments receive lower memo numbers.
        let mut args = op
            .getarglist()
            .iter()
            .map(|a| self.repr_of_arg(a))
            .collect::<Vec<_>>()
            .join(", ");
        let res = if !op.opcode.is_guard() && op.type_ != Type::Void {
            format!("{} = ", self.repr_of_op_result(op))
        } else {
            String::new()
        };
        let is_guard = op.opcode.is_guard();
        if let Some(descr) = op.getdescr() {
            let r = if is_guard && self.guard_number {
                format!("<Guard0x{:x}>", majit_ir::descr_identity(&descr))
            } else {
                let raw = descr.repr();
                if raw.starts_with('<') {
                    raw
                } else {
                    format!("<{raw}>")
                }
            };
            if !args.is_empty() {
                args.push_str(", descr=");
                args.push_str(&r);
            } else {
                args = format!("descr={r}");
            }
        }
        let fail_args = if is_guard && let Some(fa) = op.guard_fail_args() {
            let inner = fa
                .iter()
                .map(|a| self.repr_of_arg(a))
                .collect::<Vec<_>>()
                .join(", ");
            format!(" [{inner}]")
        } else {
            String::new()
        };
        let opname = crate::pyjitpl::opcode_snake_name(op.opcode.name());
        format!("{s_offset}{res}{opname}({args}){fail_args}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_ir::operand::Operand;
    use majit_ir::{GcRef, Op, OpCode, OpRc, Type, Value};

    #[test]
    fn log_operations_formatter_matches_upstream_shape() {
        let arena = majit_ir::CompileArena::new();
        let a = arena.mint_const(Value::Int(10));
        let b = arena.mint_const(Value::Ref(GcRef::NULL));
        let c = arena.mint_const(Value::Ref(GcRef(0x1234)));
        let add_op = OpRc::new(Op::new(OpCode::IntAdd, &[a, b]));
        let add_opnd = Operand::from_bound_op(&add_op);
        assert_eq!(
            add_opnd.identity_key(),
            (&*add_op as *const Op as u64),
            "OP_OP tag must remain 0 so result and arg share memo key"
        );
        let sub_op = OpRc::new(Op::new(OpCode::IntSub, &[add_opnd, c]));
        let guard = Op::with_descr(
            OpCode::GuardTrue,
            &[add_opnd],
            std::sync::Arc::new(majit_ir::SimpleFailDescr::new(0, vec![Type::Int])),
        );
        guard.store_final_boxes([add_opnd]);
        let guard_op = OpRc::new(guard);
        let dmp_op = OpRc::new(Op::new(
            OpCode::DebugMergePoint,
            &[
                arena.mint_const(Value::Int(0)),
                arena.mint_const(Value::Int(1)),
                arena.mint_const(Value::Int(2)),
            ],
        ));
        let jd_op = OpRc::new(Op::new(
            OpCode::JitDebug,
            &[
                arena.mint_const(Value::Ref(GcRef(0x2000))),
                arena.mint_const(Value::Int(42)),
                add_opnd,
            ],
        ));

        let loc = |_jd: usize, _hash: u64| "foo,bar".to_string();
        let mut fmt = LogOperationsFormatter::new(true, &loc);
        // Arguments are memoized before result: 10->0, null->1, add_op->2.
        let r_add = fmt.repr_of_resop(&add_op, Some(16));
        assert_eq!(r_add, "+16: i2 = int_add(10, ConstPtr(null))");
        let r_sub = fmt.repr_of_resop(&sub_op, None);
        assert!(
            r_sub.starts_with("i") && r_sub.contains("= int_sub(i2, ConstPtr(ptr"),
            "{r_sub}"
        );
        let r_guard = fmt.repr_of_resop(&guard_op, Some(24));
        assert!(
            r_guard.starts_with("+24: guard_true(i2, descr=<Guard0x"),
            "{r_guard}"
        );
        assert!(r_guard.ends_with(") [i2]"), "{r_guard}");
        assert_eq!(
            fmt.repr_of_resop(&dmp_op, None),
            "debug_merge_point(1, 2, 'foo.bar')"
        );
        let r_jd = fmt.repr_of_resop(&jd_op, None);
        assert!(
            r_jd.starts_with("jit_debug('ConstPtr(ptr") && r_jd.ends_with("', 42, box)"),
            "{r_jd}"
        );

        // Verify void op omits assignment prefix.
        let void_op = OpRc::new(Op::new(OpCode::Jump, &[]));
        assert_eq!(fmt.repr_of_resop(&void_op, None), "jump()");
    }

    #[test]
    fn log_operations_formatter_uses_vector_prefix() {
        let arena = majit_ir::CompileArena::new();
        let vadd = OpRc::new(Op::new(OpCode::VecIntAdd, &[]));
        let vadd_opnd = Operand::from_bound_op(&vadd);
        let vsub = OpRc::new(Op::new(OpCode::VecIntSub, &[vadd_opnd, vadd_opnd]));
        let unpack_1 = OpRc::new(Op::new(
            OpCode::VecUnpackI,
            &[
                vadd_opnd,
                arena.mint_const(Value::Int(0)),
                arena.mint_const(Value::Int(1)),
            ],
        ));
        let unpack_2 = OpRc::new(Op::new(
            OpCode::VecUnpackI,
            &[
                vadd_opnd,
                arena.mint_const(Value::Int(0)),
                arena.mint_const(Value::Int(2)),
            ],
        ));
        let vguard = OpRc::new(Op::new(OpCode::VecGuardTrue, &[vadd_opnd]));

        let loc = |_jd: usize, _hash: u64| String::new();
        let mut fmt = LogOperationsFormatter::new(true, &loc);
        assert_eq!(fmt.repr_of_resop(&vadd, None), "v0 = vec_int_add()");
        assert_eq!(fmt.repr_of_resop(&vsub, None), "v1 = vec_int_sub(v0, v0)");
        let r_u1 = fmt.repr_of_resop(&unpack_1, None);
        assert!(
            r_u1.starts_with("i") && r_u1.contains("= vec_unpack_i(v0, 0, 1)"),
            "{r_u1}"
        );
        let r_u2 = fmt.repr_of_resop(&unpack_2, None);
        assert!(
            r_u2.starts_with("v") && r_u2.contains("= vec_unpack_i(v0, 0, 2)"),
            "{r_u2}"
        );
        assert_eq!(fmt.repr_of_resop(&vguard, None), "vec_guard_true(v0)");
    }
}
