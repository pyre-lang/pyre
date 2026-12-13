//! Error-path contracts independent of any concrete backend or runtime.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use majit_backend::eager::CompiledIr;
use majit_backend::{AsmInfo, Backend, BackendError, DeadFrame, JitCellToken};
use majit_ir::{DescrRef, FailDescr, GcRef, InputArgRc, Op, OpCode, OpRc, Value};

#[derive(Default)]
struct RejectingBackend {
    compilations: AtomicUsize,
}

impl Backend for RejectingBackend {
    fn backend_name(&self) -> &'static str {
        "rejecting-test-backend"
    }
    fn setup_once(&self) {
        panic!("eager compilation must not redo runtime setup");
    }
    fn finish_once(&self) {
        panic!("eager compilation must not tear down the runtime");
    }
    fn set_done_with_this_frame_descr_void(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn set_done_with_this_frame_descr_int(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn set_done_with_this_frame_descr_ref(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn set_done_with_this_frame_descr_float(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn set_exit_frame_with_exception_descr_ref(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn set_propagate_exception_descr(&self, _: DescrRef) {
        panic!("eager compilation must preserve CPU descriptors");
    }
    fn compile_loop(
        &self,
        _: &[InputArgRc],
        _: &[OpRc],
        _: &JitCellToken,
    ) -> Result<AsmInfo, BackendError> {
        self.compilations.fetch_add(1, Ordering::Relaxed);
        Err(BackendError::Unsupported(
            "deliberate compile decline".into(),
        ))
    }
    fn compile_bridge(
        &self,
        _: &dyn FailDescr,
        _: &[InputArgRc],
        _: &[OpRc],
        _: &JitCellToken,
    ) -> Result<AsmInfo, BackendError> {
        unreachable!()
    }
    fn execute_token(&self, _: &JitCellToken, _: &[Value]) -> DeadFrame {
        panic!("compile failure must not run code or a fallback");
    }
    fn get_latest_descr<'a>(&self, _: &'a DeadFrame) -> &'a dyn FailDescr {
        unreachable!()
    }
    fn get_latest_descr_arc(&self, _: &DeadFrame) -> DescrRef {
        unreachable!()
    }
    fn get_int_value(&self, _: &DeadFrame, _: usize) -> i64 {
        unreachable!()
    }
    fn get_value_direct(&self, _: &DeadFrame, _: usize) -> i64 {
        unreachable!()
    }
    fn get_float_value(&self, _: &DeadFrame, _: usize) -> f64 {
        unreachable!()
    }
    fn get_ref_value(&self, _: &DeadFrame, _: usize) -> GcRef {
        unreachable!()
    }
    fn invalidate_loop(&self, _: &JitCellToken) {
        unreachable!()
    }
}

#[test]
fn backend_decline_propagates() {
    let mut backend = RejectingBackend::default();
    let finish = OpRc::new(Op::with_descr(
        OpCode::Finish,
        &[],
        majit_ir::descr::make_finish_descr(0, vec![]),
    ));
    let result = unsafe {
        CompiledIr::compile(&mut backend, Arc::new(JitCellToken::new(1)), &[], &[finish])
    };
    assert!(
        matches!(result, Err(BackendError::Unsupported(ref message)) if message == "deliberate compile decline")
    );
    drop(result);
    assert_eq!(backend.compilations.load(Ordering::Relaxed), 1);
}
