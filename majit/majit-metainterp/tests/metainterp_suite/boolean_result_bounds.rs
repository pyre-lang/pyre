//! Regression coverage for pure.py callbacks and RecentPureOps lookup.
use majit_ir::operand::Operand;
use majit_ir::{CompileArena, ConstMap, InputArg, Op, OpCode, OpRc, OpRef, Type, Value};
use majit_metainterp::optimizeopt::optimizer::Optimizer;
use majit_metainterp::optimizeopt::{OptContext, Optimization, OptimizationResult, pure::OptPure};

fn const_int(value: i64, arena: &CompileArena) -> Operand {
    Operand::const_from_value_in(Value::Int(value), arena)
}

/// An emitted int box standing in for the op whose result the pure cache
/// records.
fn emit_result_box(ctx: &mut OptContext) -> Operand {
    let op = OpRc::new(Op::new(OpCode::SameAsI, &[const_int(0, &ctx.arena)]));
    ctx.emit_rc(op.clone());
    Operand::from_bound_op(&op).get_box_replacement(false)
}

#[test]
fn postponed_boolean_result_is_not_retested_for_truth() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    for opcode in [OpCode::IntIsZero, OpCode::IntIsTrue] {
        let input = InputArg::from_type_rc(Type::Int, 0);
        let comparison = OpRc::new(Op::new(opcode, &[Operand::from_bound_inputarg(&input)]));
        comparison.pos().set(OpRef::int_op(1));
        let truth = OpRc::new(Op::new(
            OpCode::IntIsTrue,
            &[Operand::from_bound_op(&comparison)],
        ));
        truth.pos().set(OpRef::int_op(2));
        let finish = OpRc::new(Op::new(OpCode::Finish, &[Operand::from_bound_op(&truth)]));
        finish.pos().set(OpRef::op_typed(3, Type::Void));
        let mut optimizer = Optimizer::default_pipeline();
        optimizer.trace_inputargs = vec![Operand::from_bound_inputarg(&input)];
        let mut constants = ConstMap::<Value>::default();
        let optimized = optimizer
            .optimize_with_constants_and_inputs_oprc(
                &[comparison, truth, finish],
                &mut constants,
                1,
            )
            .unwrap();
        assert_eq!(
            optimized.iter().map(|op| op.opcode).collect::<Vec<_>>(),
            [opcode, OpCode::Finish]
        );
        assert_eq!(optimized[1].arg(0).to_opref(), optimized[0].pos().get());
    }
}

#[test]
fn pure_lookup_keeps_forwarding_and_commutative_matching() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    let mut ctx = OptContext::new(8);
    let mut pure = OptPure::new();
    let x_op = OpRc::new(Op::new(
        OpCode::SameAsI,
        &[Operand::const_from_value_in(Value::Int(9), &ctx.arena)],
    ));
    ctx.emit_rc(x_op.clone());
    let x = Operand::from_bound_op(&x_op).get_box_replacement(false);
    let alias_op = OpRc::new(Op::new(OpCode::SameAsI, std::slice::from_ref(&x)));
    ctx.emit_rc(alias_op.clone());
    let alias = Operand::from_bound_op(&alias_op).get_box_replacement(false);
    ctx.make_equal_to(&alias, &x);
    let result = emit_result_box(&mut ctx);
    pure.pure_from_args2(
        OpCode::IntAdd,
        &x,
        &const_int(5, &ctx.arena),
        &result,
        &mut ctx,
    );
    let query = Op::new(
        OpCode::IntAdd,
        &[
            Operand::const_from_value_in(Value::Int(5), &ctx.arena),
            alias,
        ],
    );
    assert_eq!(
        pure.get_pure_result(&query, &mut ctx).map(|r| r.to_opref()),
        Some(result.to_opref())
    );
    let different = Op::new(
        OpCode::IntAdd,
        &[Operand::const_from_value_in(Value::Int(6), &ctx.arena), x],
    );
    assert_eq!(pure.get_pure_result(&different, &mut ctx), None);
}

#[test]
fn unchecked_arithmetic_reuses_checked_arithmetic() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    for (plain, checked) in [
        (OpCode::IntAdd, OpCode::IntAddOvf),
        (OpCode::IntSub, OpCode::IntSubOvf),
        (OpCode::IntMul, OpCode::IntMulOvf),
    ] {
        let mut ctx = OptContext::new(8);
        let mut pure = OptPure::new();
        let x_op = OpRc::new(Op::new(
            OpCode::SameAsI,
            &[Operand::const_from_value_in(Value::Int(9), &ctx.arena)],
        ));
        ctx.emit_rc(x_op.clone());
        let x = Operand::from_bound_op(&x_op).get_box_replacement(false);
        let result = emit_result_box(&mut ctx);
        pure.pure_from_args2(checked, &x, &const_int(5, &ctx.arena), &result, &mut ctx);
        let query = Op::new(plain, &[x, const_int(5, &ctx.arena)]);
        assert_eq!(
            pure.get_pure_result(&query, &mut ctx).map(|r| r.to_opref()),
            Some(result.to_opref())
        );
    }
}

#[test]
fn checked_arithmetic_does_not_reuse_unchecked_arithmetic() {
    let _gil = (!majit_gc::rgil::am_i_holding_the_gil()).then(majit_gc::rgil::GilGuard::acquire);
    for (plain, checked) in [
        (OpCode::IntAdd, OpCode::IntAddOvf),
        (OpCode::IntSub, OpCode::IntSubOvf),
        (OpCode::IntMul, OpCode::IntMulOvf),
    ] {
        let mut ctx = OptContext::new(8);
        let mut pure = OptPure::new();
        let x_op = OpRc::new(Op::new(
            OpCode::SameAsI,
            &[Operand::const_from_value_in(Value::Int(9), &ctx.arena)],
        ));
        ctx.emit_rc(x_op.clone());
        let x = Operand::from_bound_op(&x_op).get_box_replacement(false);
        let result = emit_result_box(&mut ctx);
        pure.pure_from_args2(plain, &x, &const_int(5, &ctx.arena), &result, &mut ctx);
        let ovf = OpRc::new(Op::new(
            checked,
            &[x, Operand::const_from_value_in(Value::Int(5), &ctx.arena)],
        ));
        ovf.pos().set(OpRef::int_op(3));
        assert!(matches!(
            pure.propagate_forward(&ovf, &ovf, &mut None, &mut ctx),
            OptimizationResult::Remove
        ));
        let guard = OpRc::new(Op::new(OpCode::GuardNoOverflow, &[]));
        guard.pos().set(OpRef::op_typed(4, Type::Void));
        guard.set_rd_resume_position(0);
        ctx.snapshot_boxes = vec![Some(majit_metainterp::optimizeopt::SnapshotBoxList::new())];
        // `DefaultOptimizationResult`: the postponed ovf is the result op
        // and the guard is `emit_extra`'d from `_callback`, so OptPure
        // itself does not pass the current op on.
        assert!(matches!(
            pure.propagate_forward(&guard, &guard, &mut None, &mut ctx),
            OptimizationResult::Remove
        ));
        assert!(
            ctx.new_operations.iter().any(|op| op.opcode == checked),
            "checked arithmetic must not CSE against the unchecked cache entry"
        );
        assert!(
            ctx.new_operations
                .iter()
                .any(|op| op.opcode == OpCode::GuardNoOverflow),
            "callback emit_extra(nextop) re-sends the overflow guard"
        );
    }
}
