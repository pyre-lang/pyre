//! RPython `rpython/rlib/objectmodel.py`: the flow space special case of
//! `we_are_translated`.

use crate::flowspace::flowcontext::{FlowContext, FlowContextError, FlowingError};
use crate::flowspace::model::{ConstValue, Constant, Hlvalue};

/// RPython `@register_flow_sc(we_are_translated) def
/// sc_we_are_translated(ctx)`. `flowspace/specialcase.rs` holds the
/// registration.
pub fn sc_we_are_translated(
    _ctx: &mut FlowContext,
    args_w: &[Hlvalue],
) -> Result<Hlvalue, FlowContextError> {
    if !args_w.is_empty() {
        return Err(FlowContextError::Flowing(FlowingError::new(
            "we_are_translated() takes no arguments",
        )));
    }
    Ok(Hlvalue::Constant(Constant::new(ConstValue::Bool(true))))
}
