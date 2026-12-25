//! Runtime half of the `rclass.OBJECT` strategy fixture.

#[path = "../../../majit/majit-translate/tests/fixtures/headered_strategy.rs"]
mod fixture;

use fixture::{EmptyStrategy, StatefulStrategy, Strategy};
use majit_backend::Backend;
use majit_gc::{GcAllocator, GcType, collector::MiniMarkGC, trace::TypeInfo};
use majit_jitcode::jitcode::BhCallDescr;
use majit_metainterp::blackhole::BlackholeInterpBuilder;

#[test]
fn headered_strategy_blackhole_targets_survive_gc_moves() {
    let _test_gil = crate::TestGilGuard::acquire();
    const CHILD: &str = "MAJIT_HEADERED_STRATEGY_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "headered_strategy_tests::headered_strategy_blackhole_targets_survive_gc_moves",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let mut gc = MiniMarkGC::new();
    let base_id = gc.register_type(TypeInfo::object(Strategy::SIZE));
    assert_eq!(Strategy::type_id(), u32::MAX);
    let empty_id = gc.register_type(TypeInfo::object_subclass(EmptyStrategy::SIZE, base_id));
    let stateful_id = gc.register_type(TypeInfo::object_subclass(StatefulStrategy::SIZE, base_id));
    assert_ne!(empty_id, stateful_id);
    assert_eq!(empty_id, EmptyStrategy::type_id());
    assert_eq!(stateful_id, StatefulStrategy::type_id());
    let empty_class = &fixture::EMPTY_VTABLE as *const _ as usize;
    let stateful_class = &fixture::STATEFUL_VTABLE as *const _ as usize;
    gc.register_vtable_for_type(empty_class, empty_id);
    gc.register_vtable_for_type(stateful_class, stateful_id);
    let immortal = majit_gc::header::alloc_with_gc_header_immortal(
        EmptyStrategy {
            base: Strategy {
                typeptr: &fixture::EMPTY_VTABLE,
            },
        },
        empty_id,
    );
    assert!(majit_gc::header::is_immortal_header_payload(
        immortal as usize
    ));
    assert_eq!(
        unsafe { (*majit_gc::header::header_of(immortal as usize)).type_id() },
        empty_id
    );
    let mut empty = gc.alloc_with_type(empty_id, EmptyStrategy::SIZE);
    let mut stateful = gc.alloc_with_type(stateful_id, StatefulStrategy::SIZE);
    unsafe {
        (empty.0 as *mut EmptyStrategy).write(EmptyStrategy {
            base: Strategy {
                typeptr: &fixture::EMPTY_VTABLE,
            },
        });
        (stateful.0 as *mut StatefulStrategy).write(StatefulStrategy {
            base: Strategy {
                typeptr: &fixture::STATEFUL_VTABLE,
            },
            value: 73,
        });
        gc.roots.add(&mut empty);
        gc.roots.add(&mut stateful);
    }
    let cpu = majit_backend_dynasm::runner::DynasmBackend::new();
    let mut builder = BlackholeInterpBuilder::new();
    builder.set_cpu(&cpu);
    let bh = builder.acquire_interp();
    let descr = BhCallDescr::from_signature(
        "r".into(),
        majit_ir::value::Type::Int,
        majit_ir::descr::EffectInfo::MOST_GENERAL,
    );
    let before = (empty.0, stateful.0);
    for moved in [false, true] {
        if moved {
            gc.do_collect_nursery();
            assert_ne!(empty.0, before.0);
            assert_ne!(stateful.0, before.1);
        }
        for (instance, class, expected) in [(empty, empty_class, 0), (stateful, stateful_class, 73)]
        {
            assert_eq!(cpu.bh_classof(instance.0 as i64), class as i64);
            let strategy = instance.0 as *const Strategy;
            let method = unsafe { (*(*strategy).typeptr).method_value };
            assert_eq!(
                bh.bhimpl_residual_call_r_i(method as usize as i64, &[instance.0 as i64], &descr),
                expected
            );
            assert_eq!(unsafe { fixture::dispatch(strategy) }, expected);
        }
        assert_eq!(unsafe { fixture::dispatch(immortal.cast()) }, 0);
    }
    gc.roots.clear();
}
