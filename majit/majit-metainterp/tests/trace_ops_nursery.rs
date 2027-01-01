//! `opencoder.py` `Trace._ops` is one nursery `GcArray(Char)`.
//! Growth allocates a new array (`Trace._double_ops`). A minor collection
//! between appends must leave every byte readable through `TraceIterator`.

use std::sync::Arc;

use majit_gc::GcAllocator;
use majit_gc::collector::{GcConfig, MiniMarkGC};
use majit_gc::gc_sync;
use majit_gc::shadow_stack::OwnerRootGuard;
use majit_ir::{GcRef, OpCode, Type, Value};
use majit_metainterp::MetaInterpStaticData;
use majit_metainterp::opencoder::{INIT_SIZE, Trace, register_trace_ops_gc_type};
use majit_metainterp::{TraceCtx, VableArrayStore};

#[test]
fn trace_ops_survive_double_and_minor_collection() {
    gc_sync::store_singleton(Box::new(MiniMarkGC::with_config(GcConfig {
        nursery_size: 32 * 1024,
        ..GcConfig::default()
    })));
    gc_sync::register_thread();
    majit_gc::shadow_stack::register_mutator();
    gc_sync::gc_op(|gc| {
        majit_backend::jitframe::register_jitframe_gc_types(gc);
        register_trace_ops_gc_type(gc);
    });
    majit_metainterp::install_active_backend_gc_standalone();

    let mut trace = Trace::new(0, Arc::new(MetaInterpStaticData::new()));
    let total = INIT_SIZE + 64;
    for i in 0..total {
        if i == INIT_SIZE / 2 || i == INIT_SIZE + 8 {
            gc_sync::gc_op(|gc| gc.do_collect_nursery());
        }
        trace.append_byte((i & 0xff) as u8);
    }
    let expected: Vec<u8> = (0..total).map(|i| (i & 0xff) as u8).collect();
    assert!(trace.ops_bytes().len() > INIT_SIZE);
    assert_eq!(trace.bytes_read_by_iterator(), expected);
    let (minors, _) = gc_sync::gc_op(|gc| gc.collection_counts());
    assert!(minors >= 2, "minors={minors}");

    // Same collector. A second test would race on the process-global GC.
    let obj_tid = gc_sync::gc_op(|gc| gc.register_type(majit_gc::trace::TypeInfo::simple(8)));
    {
        let mut pools = Trace::new(0, Arc::new(MetaInterpStaticData::new()));
        pools.fill_pools_past_reserve_for_test(obj_tid);
    }

    vable_nonstandard_setarrayitem_survives_ops_double(obj_tid);
}

/// `bh_*` memory accessors stay on the trait default so the store hits the live array.
struct HeapCpu;

impl majit_backend::Backend for HeapCpu {
    fn compile_loop(
        &self,
        _inputargs: &[majit_ir::InputArgRc],
        _ops: &[majit_ir::OpRc],
        _token: &majit_backend::JitCellToken,
    ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
        unimplemented!("HeapCpu::compile_loop")
    }
    fn compile_bridge(
        &self,
        _fail_descr: &dyn majit_ir::FailDescr,
        _inputargs: &[majit_ir::InputArgRc],
        _ops: &[majit_ir::OpRc],
        _original_token: &majit_backend::JitCellToken,
    ) -> Result<majit_backend::AsmInfo, majit_backend::BackendError> {
        unimplemented!("HeapCpu::compile_bridge")
    }
    fn execute_token(
        &self,
        _token: &majit_backend::JitCellToken,
        _args: &[majit_ir::Value],
    ) -> majit_backend::DeadFrame {
        unimplemented!("HeapCpu::execute_token")
    }
    fn get_latest_descr<'a>(
        &self,
        _frame: &'a majit_backend::DeadFrame,
    ) -> &'a dyn majit_ir::FailDescr {
        unimplemented!("HeapCpu::get_latest_descr")
    }
    fn get_latest_descr_arc(
        &self,
        _frame: &majit_backend::DeadFrame,
    ) -> std::sync::Arc<dyn majit_ir::descr::Descr> {
        unimplemented!("HeapCpu::get_latest_descr_arc")
    }
    fn get_int_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> i64 {
        unimplemented!("HeapCpu::get_int_value")
    }
    fn get_value_direct(&self, frame: &majit_backend::DeadFrame, slot: usize) -> i64 {
        self.get_int_value(frame, slot)
    }
    fn get_float_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> f64 {
        unimplemented!("HeapCpu::get_float_value")
    }
    fn get_ref_value(&self, _frame: &majit_backend::DeadFrame, _index: usize) -> majit_ir::GcRef {
        unimplemented!("HeapCpu::get_ref_value")
    }
    fn invalidate_loop(&self, _token: &majit_backend::JitCellToken) {
        unimplemented!("HeapCpu::invalidate_loop")
    }
}

/// GETFIELD_GC_R in the nonstandard arm can double `_ops` and move the stored ref.
fn vable_nonstandard_setarrayitem_survives_ops_double(obj_tid: u32) {
    let frame_tid =
        gc_sync::gc_op(|gc| gc.register_type(majit_gc::trace::TypeInfo::with_gc_ptrs(8, vec![0])));
    let array_tid = gc_sync::gc_op(|gc| {
        gc.register_type(majit_gc::trace::TypeInfo::varsize(
            8,
            8,
            0,
            true,
            Vec::new(),
        ))
    });
    let cpu = HeapCpu;
    let field_descr = majit_ir::make_field_descr_full(1, 0, 8, Type::Ref, false);
    let array_descr = majit_ir::make_array_descr(8, 8, Type::Ref);
    let doubled = INIT_SIZE * 2;
    let mut pads_that_collected = 0usize;
    for pad in 0..(INIT_SIZE / 4) {
        let mut ctx = TraceCtx::for_test_types(&[Type::Ref]);
        ctx.set_cpu(Some(&cpu));
        let vable = majit_ir::OpRef::input_arg_ref(0);

        let array = gc_sync::gc_op(|gc| {
            let array = gc.alloc_varsize_typed(array_tid, 8, 8, 4);
            // Nursery bump does not clear payload; length is at 0, items at 8.
            if !array.is_null() {
                unsafe {
                    std::ptr::write_bytes((array.0 + 8) as *mut u8, 0, 32);
                }
            }
            array
        });
        let array_root = OwnerRootGuard::new(array);
        let frame = gc_sync::gc_op(|gc| gc.alloc_with_type(frame_tid, 8));
        let frame_root = OwnerRootGuard::new(frame);
        majit_gc::gc_write_barrier(frame_root.get());
        unsafe {
            *(frame_root.get().0 as *mut usize) = array_root.get().0;
        }
        gc_sync::gc_op(|gc| gc.do_collect_full());
        ctx.set_opref_concrete(vable, Value::Ref(frame_root.get()));

        let one = ctx.const_int(1);
        let index0 = ctx.const_int(0);
        for _ in 0..pad {
            ctx.record_op(OpCode::IntAdd, &[one, one]);
        }

        let young = gc_sync::gc_op(|gc| gc.alloc_with_type(obj_tid, 8));
        let marker = 0x5EED_0000u64 + pad as u64;
        unsafe {
            *(young.0 as *mut u64) = marker;
        }
        let value_box = ctx.const_ref(young.0 as i64);
        let young = GcRef(majit_gc::gc_current_object_address(young.0));

        loop {
            let remaining = gc_sync::gc_op(|gc| {
                (gc.nursery_top() as usize).saturating_sub(gc.nursery_free() as usize)
            });
            if remaining < doubled {
                break;
            }
            let filler = gc_sync::gc_op(|gc| gc.try_alloc_nursery_bump_typed(obj_tid, 8));
            if filler.is_null() {
                break;
            }
        }

        let minors_before = gc_sync::gc_op(|gc| gc.collection_counts().0);
        let stored = ctx.vable_setarrayitem_checked(
            true,
            0,
            vable,
            index0,
            0,
            field_descr.clone(),
            array_descr.clone(),
            value_box,
            Value::Ref(young),
            false,
        );
        assert!(matches!(stored, VableArrayStore::Stored(None)), "pad={pad}");
        let minors_after = gc_sync::gc_op(|gc| gc.collection_counts().0);
        if minors_after > minors_before {
            pads_that_collected += 1;
        }

        let item = unsafe { *((array_root.get().0 + 8) as *const usize) };
        assert!(
            majit_gc::gc_owns_object(item),
            "pad={pad} item={item:#x} not owned"
        );
        assert!(
            gc_sync::gc_op(|gc| gc.is_managed_heap_object(item)),
            "pad={pad} item={item:#x} not managed"
        );
        let got = unsafe { *(item as *const u64) };
        assert_eq!(got, marker, "pad={pad} item={item:#x}");
    }
    assert!(
        pads_that_collected >= 1,
        "pads_that_collected={pads_that_collected}"
    );
}
