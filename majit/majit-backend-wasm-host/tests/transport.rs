use majit_backend_wasm_host::*;
use wasmtime::{Caller, Engine, Func, Linker, Module, Ref, Store};

fn with_caller(test: fn(&mut Caller<'_, TraceState>)) {
    let engine = Engine::default();
    let mut store = Store::new(&engine, TraceState::default());
    let mut linker = Linker::new(&engine);
    linker
        .func_wrap("test", "run", move |mut caller: Caller<'_, TraceState>| {
            test(&mut caller)
        })
        .unwrap();
    let guest = Module::new(
        &engine,
        r#"(module
        (import "test" "run" (func $run))
        (memory (export "memory") 1)
        (table (export "__indirect_function_table") 2 funcref)
        (func (export "main") call $run))"#,
    )
    .unwrap();
    let instance = linker.instantiate(&mut store, &guest).unwrap();
    store.data_mut().memory = instance.get_memory(&mut store, "memory");
    store.data_mut().table = instance.get_table(&mut store, "__indirect_function_table");
    store.data_mut().trace_base = 2;
    instance
        .get_typed_func::<(), ()>(&mut store, "main")
        .unwrap()
        .call(&mut store, ())
        .unwrap();
}

#[test]
fn trace_pairs_publish_replace_and_free() {
    with_caller(|caller| {
        let module = Module::new(
            caller.engine(),
            r#"(module
            (func (export "trace") (param i32) (result i32) i32.const 7)
            (func (export "trace_wide") (param i32) (result i32) i32.const 8))"#,
        )
        .unwrap();
        let (trace, wide, _) = instantiate(caller, &module, |_, _, _| Ok(())).unwrap();
        let slot = publish(caller, trace, wide).unwrap();
        assert_eq!(slot, 2);
        assert_eq!(table(caller).unwrap().size(&*caller), 4);
        assert_eq!(execute(caller, slot, 0).unwrap(), 7);
        assert!(replace(caller, slot, trace, None).is_err());
        assert_eq!(execute(caller, slot, 0).unwrap(), 7);
        assert!(replace(caller, 0, trace, wide).is_err());
        assert!(execute(caller, 0, 0).is_err());
        free(caller, slot).unwrap();
        assert!(execute(caller, slot, 0).is_err());
        assert!(matches!(
            table(caller).unwrap().get(&mut *caller, slot as u64 + 1),
            Some(Ref::Func(None))
        ));
    });
}

#[test]
fn publish_reuses_a_freed_pair_before_growing() {
    with_caller(|caller| {
        let module = Module::new(
            caller.engine(),
            r#"(module
            (func (export "trace") (param i32) (result i32) i32.const 7))"#,
        )
        .unwrap();
        let (trace, wide, _) = instantiate(caller, &module, |_, _, _| Ok(())).unwrap();
        let first = publish(caller, trace, wide).unwrap();
        free(caller, first).unwrap();
        let (trace, wide, _) = instantiate(caller, &module, |_, _, _| Ok(())).unwrap();
        let second = publish(caller, trace, wide).unwrap();
        assert_eq!(second, first);
        assert_eq!(table(caller).unwrap().size(&*caller), 4);
    });
}

#[test]
fn replace_and_free_reject_a_wide_slot_without_touching_the_next_pair() {
    with_caller(|caller| {
        let module = Module::new(
            caller.engine(),
            r#"(module
            (func (export "trace") (param i32) (result i32) i32.const 7)
            (func (export "trace_wide") (param i32) (result i32) i32.const 8))"#,
        )
        .unwrap();
        let (trace, wide, _) = instantiate(caller, &module, |_, _, _| Ok(())).unwrap();
        let first = publish(caller, trace, wide).unwrap();
        let second = publish(caller, trace, wide).unwrap();
        assert_eq!(first, 2);
        assert_eq!(second, 4);
        assert!(replace(caller, first + 1, trace, wide).is_err());
        assert_eq!(execute(caller, first, 0).unwrap(), 7);
        assert_eq!(execute(caller, second, 0).unwrap(), 7);
        assert!(free(caller, first + 1).is_err());
        assert_eq!(execute(caller, first, 0).unwrap(), 7);
        assert_eq!(execute(caller, second, 0).unwrap(), 7);
    });
}

#[test]
fn reflective_call_uses_declared_width_and_zero_extends_result() {
    with_caller(|caller| {
        let target = Func::wrap(&mut *caller, |value: i32, wide: i64| -> i32 {
            assert_eq!(value, -1);
            assert_eq!(wide, 1_i64 << 40);
            -2
        });
        table(caller)
            .unwrap()
            .set(&mut *caller, 1, Ref::Func(Some(target)))
            .unwrap();
        let mem = memory(caller).unwrap();
        let area = CALL_RESULT_OFS as usize;
        mem.write(&mut *caller, CALL_FUNC_OFS as usize, &1_u32.to_le_bytes())
            .unwrap();
        mem.write(
            &mut *caller,
            CALL_ARGS_OFS as usize,
            &(-1_i64).to_le_bytes(),
        )
        .unwrap();
        mem.write(
            &mut *caller,
            CALL_ARGS_OFS as usize + 8,
            &(1_i64 << 40).to_le_bytes(),
        )
        .unwrap();
        residual_call(caller, 0, area as u32, |slot, live| {
            assert_eq!(slot, 1);
            assert!(live);
        })
        .unwrap();
        let mut result = [0; 8];
        mem.read(&*caller, area, &mut result).unwrap();
        assert_eq!(i64::from_le_bytes(result), 0xffff_fffe);
        mem.write(&mut *caller, CALL_FUNC_OFS as usize, &0_u32.to_le_bytes())
            .unwrap();
        residual_call(caller, 0, area as u32, |_, live| assert!(!live)).unwrap();
        mem.read(&*caller, area, &mut result).unwrap();
        assert_eq!(result, [0; 8]);
    });
}

#[test]
fn func_sig_codec_golden() {
    let known = 1_i64 << 63;
    assert_eq!(encode_func_sig(&[], None), known);
    assert_eq!(
        encode_func_sig(&[FuncSigVal::I64, FuncSigVal::I64], Some(FuncSigVal::I64)),
        known | 2 | (2 << 5) | (1 << 8) | (1 << 10)
    );
    assert_eq!(
        encode_func_sig(&[FuncSigVal::I32, FuncSigVal::I32], Some(FuncSigVal::I32)),
        known | 2 | (1 << 5)
    );
    assert_eq!(decode_func_sig(0), None);
    assert_eq!(
        decode_func_sig(known | 1 | (2 << 5) | (1 << 8)),
        Some(WasmSig {
            params: vec![FuncSigVal::I64],
            result: Some(FuncSigVal::I64),
        })
    );
}

#[test]
fn repeated_traces_keep_their_own_constants_and_table_slots() {
    with_caller(|caller| {
        let mut compiler = TraceCompiler::default();
        let trace = |a: i32, b: i64, op: &str| {
            wat::parse_str(format!(
                r#"(module
                (import "env" "memory" (memory 1))
                (func (export "trace") (param i32) (result i32)
                    i32.const {a} i64.const {b} i32.wrap_i64 {op}))"#
            ))
            .unwrap()
        };
        let mut slots = vec![];
        for (a, b, count) in [(11, 1000, 0), (22, 2000, 2), (-33, 3000, 2)] {
            let bytes = trace(a, b, "i32.add");
            let (module, values) = compiler.compile(caller.engine(), &bytes).unwrap();
            assert_eq!(values.len(), count);
            let (func, wide, _) =
                instantiate_with_constants(caller, &module, values, |_, _, _| Ok(())).unwrap();
            slots.push(publish(caller, func, wide).unwrap());
        }
        for (slot, expected) in slots.into_iter().zip([1011, 2022, 2967]) {
            assert_eq!(execute(caller, slot, 0).unwrap(), expected);
        }
        // Truncate a two-byte signed LEB. The leftover byte must not be
        // silently consumed as part of the template's constant.
        let mut invalid = trace(22, 2000, "i32.add");
        let pos = invalid
            .windows(3)
            .position(|w| w == [0x42, 0xd0, 0x0f])
            .unwrap();
        invalid[pos + 1] = 0;
        invalid[pos + 2] = 0xff;
        assert!(compiler.compile(caller.engine(), &invalid).is_err());
        let (_, values) = compiler
            .compile(caller.engine(), &trace(22, 2000, "i32.sub"))
            .unwrap();
        assert!(values.is_empty());
    });
}

#[test]
fn interleaved_traces_reuse_only_the_matching_template() {
    with_caller(|caller| {
        let mut compiler = TraceCompiler::default();
        let mut templates = [None, None];
        let mut slots = vec![];
        for value in [11, 22, 33] {
            for (index, body) in ["", "i32.const 1 i32.add"].iter().enumerate() {
                let bytes = wat::parse_str(format!(
                    r#"(module
                        (import "env" "memory" (memory 1))
                        (func (export "trace") (param i32) (result i32)
                            i32.const {value} {body}))"#
                ))
                .unwrap();
                let (module, constants) = compiler.compile(caller.engine(), &bytes).unwrap();
                assert_eq!(constants.len(), usize::from(value != 11));
                if let Some(template) = &templates[index] {
                    assert!(Module::same(template, &module));
                } else if value == 22 {
                    templates[index] = Some(module.clone());
                }
                let (func, wide, _) =
                    instantiate_with_constants(caller, &module, constants, |_, _, _| Ok(()))
                        .unwrap();
                slots.push((publish(caller, func, wide).unwrap(), value + index as u32));
            }
        }
        for (slot, expected) in slots {
            assert_eq!(execute(caller, slot, 0).unwrap(), expected);
        }
    });
}
