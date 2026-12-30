use crate::PyError;

type OpcodeResult<T> = Result<T, PyError>;

pub trait SharedOpcodeHandler {
    type Value: Copy;

    /// Keeps the handler reachable across a call that may allocate.
    ///
    /// A handler stored in a moving heap block is relocated by a minor
    /// collection, which leaves the `&mut Self` these helpers hold aimed at
    /// the abandoned copy. Every opcode that allocates and then pushes takes
    /// one of these first and pushes through it, so the result lands on the
    /// relocated handler rather than on dead memory.
    type Anchor;

    /// Take an anchor for the current handler. Called *before* the allocating
    /// step, while `self` is still known good.
    fn anchor(&mut self) -> Self::Anchor;

    /// Push onto the anchored handler. Deliberately takes no `self`: after the
    /// allocating step the caller's `&mut Self` may name the abandoned copy,
    /// so the anchor is the only sound way back to the live one.
    fn push_anchored(anchor: &Self::Anchor, value: Self::Value) -> OpcodeResult<()>;

    /// The forwarded handler after a collecting call.
    ///
    /// `shadowstack.py pop_roots` rewrites every live GCREF local, including
    /// the frame `self`. Deliberately takes no `self`: the caller's `&mut Self`
    /// may name the abandoned copy.
    fn live_handler(anchor: &Self::Anchor) -> *mut Self;

    fn push_value(&mut self, value: Self::Value) -> OpcodeResult<()>;
    fn pop_value(&mut self) -> OpcodeResult<Self::Value>;
    /// `pyframe.py popvalues`.
    fn popvalues(&mut self, n: usize) -> OpcodeResult<*mut pyre_object::FixedObjectArray>;
    fn peek_at(&mut self, depth: usize) -> OpcodeResult<Self::Value>;
    fn guard_nonnull_value(&mut self, value: Self::Value) -> OpcodeResult<()> {
        let _ = value;
        Ok(())
    }

    fn make_function(&mut self, code_obj: Self::Value) -> OpcodeResult<Self::Value>;
    fn set_function_typeparams(
        &mut self,
        function: Self::Value,
        typeparams: Self::Value,
    ) -> OpcodeResult<()> {
        self.store_attr(function, "__type_params__", typeparams)
    }
    fn call_callable(
        &mut self,
        callable: Self::Value,
        args: &[Self::Value],
    ) -> OpcodeResult<Self::Value>;
    /// Zero-arg CALL as one word value so portal jitcode never records a
    /// `&[]` slice operand. A default that writes `&[]` is the ARRAYLEN_GC
    /// path on a non-GC empty array constant.
    fn call_callable_zero(&mut self, callable: Self::Value) -> OpcodeResult<Self::Value>;
    /// One-arg CALL as two word values so portal interpret never rebuilds
    /// a `&[T]` residual and dereferences a symbolic pointer.
    ///
    /// No default: a default that writes `&[arg]` is what the translator
    /// monomorphises for `opcode_call`, and that slice is the SIGBUS path.
    fn call_callable_one(
        &mut self,
        callable: Self::Value,
        arg: Self::Value,
    ) -> OpcodeResult<Self::Value>;
    /// [`Self::call_callable`] with the operands [`Self::popvalues`] took.
    fn call_callable_array(
        &mut self,
        callable: Self::Value,
        args_w: *mut pyre_object::FixedObjectArray,
    ) -> OpcodeResult<Self::Value>;
    fn build_list(
        &mut self,
        items: *mut pyre_object::FixedObjectArray,
    ) -> OpcodeResult<Self::Value>;
    fn build_tuple(
        &mut self,
        items: *mut pyre_object::FixedObjectArray,
    ) -> OpcodeResult<Self::Value>;
    fn build_map(&mut self, items: *mut pyre_object::FixedObjectArray)
    -> OpcodeResult<Self::Value>;
    fn store_subscr(
        &mut self,
        obj: Self::Value,
        key: Self::Value,
        value: Self::Value,
    ) -> OpcodeResult<()>;
    fn list_append(&mut self, list: Self::Value, value: Self::Value) -> OpcodeResult<()>;
    fn unpack_sequence(
        &mut self,
        seq: Self::Value,
        count: usize,
    ) -> OpcodeResult<*mut pyre_object::ItemsBlock>;
    fn unpacked_item(items: *mut pyre_object::ItemsBlock, index: usize) -> Self::Value;
    fn load_attr(&mut self, obj: Self::Value, name: &str) -> OpcodeResult<Self::Value>;
    fn load_special_attr(&mut self, obj: Self::Value, name: &str) -> OpcodeResult<Self::Value>;
    fn store_attr(&mut self, obj: Self::Value, name: &str, value: Self::Value) -> OpcodeResult<()>;
}

pub fn opcode_make_function<H: SharedOpcodeHandler + ?Sized>(handler: &mut H) -> OpcodeResult<()> {
    let code_obj = handler.pop_value()?;
    let anchor = handler.anchor();
    let func = handler.make_function(code_obj)?;
    H::push_anchored(&anchor, func)
}

pub fn opcode_call<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    nargs: usize,
) -> OpcodeResult<()> {
    // Specialize common arities to avoid Vec heap allocation per call.
    // null_or_self is always discarded here — self-binding for instance
    // method calls is handled in the interpreter's OpcodeStepExecutor::call
    // override, NOT in this shared path, to avoid trace/concrete divergence.
    match nargs {
        0 => {
            let _null_or_self = handler.pop_value()?;
            let callable = handler.pop_value()?;
            let anchor = handler.anchor();
            let result = handler.call_callable_zero(callable)?;
            H::push_anchored(&anchor, result)
        }
        1 => {
            let a0 = handler.pop_value()?;
            let _null_or_self = handler.pop_value()?;
            let callable = handler.pop_value()?;
            let anchor = handler.anchor();
            let result = handler.call_callable_one(callable, a0)?;
            H::push_anchored(&anchor, result)
        }
        2 => {
            let a1 = handler.pop_value()?;
            let a0 = handler.pop_value()?;
            let _null_or_self = handler.pop_value()?;
            let callable = handler.pop_value()?;
            let anchor = handler.anchor();
            let result = handler.call_callable(callable, &[a0, a1])?;
            H::push_anchored(&anchor, result)
        }
        3 => {
            let a2 = handler.pop_value()?;
            let a1 = handler.pop_value()?;
            let a0 = handler.pop_value()?;
            let _null_or_self = handler.pop_value()?;
            let callable = handler.pop_value()?;
            let anchor = handler.anchor();
            let result = handler.call_callable(callable, &[a0, a1, a2])?;
            H::push_anchored(&anchor, result)
        }
        _ => {
            let anchor = handler.anchor();
            let handler = unsafe { &mut *H::live_handler(&anchor) };
            let args_w = handler.popvalues(nargs)?;
            let _null_or_self = handler.pop_value()?;
            let callable = handler.pop_value()?;
            let result = handler.call_callable_array(callable, args_w)?;
            H::push_anchored(&anchor, result)
        }
    }
}

pub fn opcode_build_list<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    size: usize,
) -> OpcodeResult<()> {
    let anchor = handler.anchor();
    let items = unsafe { &mut *H::live_handler(&anchor) }.popvalues(size)?;
    let list = unsafe { &mut *H::live_handler(&anchor) }.build_list(items)?;
    H::push_anchored(&anchor, list)
}

pub fn opcode_build_tuple<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    size: usize,
) -> OpcodeResult<()> {
    let anchor = handler.anchor();
    let items = unsafe { &mut *H::live_handler(&anchor) }.popvalues(size)?;
    let tuple = unsafe { &mut *H::live_handler(&anchor) }.build_tuple(items)?;
    H::push_anchored(&anchor, tuple)
}

pub fn opcode_build_map<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    size: usize,
) -> OpcodeResult<()> {
    let anchor = handler.anchor();
    let items = unsafe { &mut *H::live_handler(&anchor) }.popvalues(size * 2)?;
    let dict = unsafe { &mut *H::live_handler(&anchor) }.build_map(items)?;
    H::push_anchored(&anchor, dict)
}

pub fn opcode_store_subscr<H: SharedOpcodeHandler + ?Sized>(handler: &mut H) -> OpcodeResult<()> {
    let key = handler.pop_value()?;
    let obj = handler.pop_value()?;
    let value = handler.pop_value()?;
    handler.store_subscr(obj, key, value)
}

pub fn opcode_list_append<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    depth: usize,
) -> OpcodeResult<()> {
    if depth == 0 {
        return Err(stack_underflow_error("list append"));
    }
    let value = handler.pop_value()?;
    let list = handler.peek_at(depth - 1)?;
    handler.list_append(list, value)
}

/// pyopcode.py `UNPACK_SEQUENCE`: `space.fixedview_unroll` then
/// `pyframe.py pushrevvalues`, which is `@jit.unroll_safe`; the count is
/// the opcode argument.
#[majit_macros::unroll_safe]
pub fn opcode_unpack_sequence<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    count: usize,
) -> OpcodeResult<()> {
    let seq = handler.pop_value()?;
    let anchor = handler.anchor();
    let items = handler.unpack_sequence(seq, count)?;
    // `pushrevvalues(itemcount, items)`: the last item goes first.
    let mut i = count;
    while i > 0 {
        i -= 1;
        H::push_anchored(&anchor, H::unpacked_item(items, i))?;
    }
    Ok(())
}

pub fn opcode_load_attr<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    name: &str,
) -> OpcodeResult<()> {
    let obj = handler.pop_value()?;
    let anchor = handler.anchor();
    let attr = handler.load_attr(obj, name)?;
    H::push_anchored(&anchor, attr)
}

pub fn opcode_store_attr<H: SharedOpcodeHandler + ?Sized>(
    handler: &mut H,
    name: &str,
) -> OpcodeResult<()> {
    let obj = handler.pop_value()?;
    let value = handler.pop_value()?;
    handler.store_attr(obj, name, value)
}

pub fn stack_underflow_error(context: &str) -> PyError {
    PyError::type_error(format!("stack underflow during {context}"))
}

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(
        env!("MAJIT_FNADDR_PUBLICATION_DIR"),
        "/pyre_interpreter__shared_opcode.rs"
    ));
}
