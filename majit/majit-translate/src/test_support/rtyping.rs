//! The annotator, rtyper and operation setup that rtyper tests share.

use std::cell::RefCell;
use std::rc::Rc;

use crate::annotator::annrpython::RPythonAnnotator;
use crate::flowspace::model::{Hlvalue, SpaceOperation, Variable};
use crate::translator::rtyper::lltypesystem::lltype::LowLevelType;
use crate::translator::rtyper::lltypesystem::rstr::funcobj_from_funcptr_constant;
use crate::translator::rtyper::rtyper::{HighLevelOp, LowLevelOpList, RPythonTyper};

/// An rtyper whose exception data is initialized. It refers to the annotator
/// weakly, so the caller keeps both.
pub(crate) fn initialized_rtyper() -> (Rc<RPythonAnnotator>, Rc<RPythonTyper>) {
    let ann = RPythonAnnotator::new(None, None, None, false);
    let rtyper = Rc::new(RPythonTyper::new(&ann));
    rtyper
        .initialize_exceptiondata()
        .expect("initialize_exceptiondata in test setup");
    (ann, rtyper)
}

pub(crate) fn empty_llops(rtyper: &Rc<RPythonTyper>) -> Rc<RefCell<LowLevelOpList>> {
    Rc::new(RefCell::new(LowLevelOpList::new(rtyper.clone(), None)))
}

pub(crate) fn typed_var(concretetype: LowLevelType) -> Variable {
    let var = Variable::new();
    var.set_concretetype(Some(concretetype));
    var
}

/// The `opname` operation without exception links, its `args_v` filled in.
pub(crate) fn operation(
    rtyper: &Rc<RPythonTyper>,
    llops: &Rc<RefCell<LowLevelOpList>>,
    opname: &str,
    args: Vec<Hlvalue>,
    result: Hlvalue,
) -> HighLevelOp {
    let hop = HighLevelOp::new(
        rtyper.clone(),
        SpaceOperation::new(opname.to_string(), args.clone(), result),
        Vec::new(),
        llops.clone(),
    );
    hop.args_v.borrow_mut().extend(args);
    hop
}

/// The name of the function that a `direct_call` calls.
pub(crate) fn called_function(op: &SpaceOperation) -> String {
    funcobj_from_funcptr_constant(&op.args[0])
        .unwrap_or_else(|| panic!("expected a constant function in {op:?}"))
        ._name
}

/// The name of the function called by the only operation, a `direct_call`.
pub(crate) fn only_call(llops: &RefCell<LowLevelOpList>) -> String {
    let llops = llops.borrow();
    let [op] = llops.ops.as_slice() else {
        panic!("expected one operation, got {:?}", llops.ops);
    };
    assert_eq!(op.opname, "direct_call");
    called_function(op)
}
