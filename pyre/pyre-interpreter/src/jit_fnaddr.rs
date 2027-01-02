//! Build-time fnaddr registry for pyre's traced helper surface.
//!
//! `pyre-jit-trace/build.rs` runs the source-only codewriter. Unlike the
//! proc-macro path, it cannot call `#[jit_module]::__majit_helper_trace_fnaddrs()`
//! on the analyzed sources, so pyre publishes the same shape explicitly here.

/// A type that occupies exactly one residual-call argument slot.
///
/// A residual call gives every argument one machine word, classified `'i'` /
/// `'r'` / `'f'` by `type_to_argclass` (`majit-translate` `codewriter::call`).
/// There is no two-register argument and no `sret`, so a parameter wider than
/// a word cannot be described. `T: Sized` is implicit on the reference impls
/// below, and that single fact is what rejects `&str`, `&[u8]`, `&Wtf8` and
/// `&dyn Trait`: a fat pointer is two words and the callee would read the
/// second one out of whatever the caller happened to leave there.
pub trait ResidualSlot {}

/// A type that fits the single residual-call result word.
///
/// `()` is result class `'v'` (`result_size == 0`). Everything else is one
/// word. An `Option<*mut T>` is *not* one word — a raw pointer has no niche,
/// so the option is 16 bytes and is returned in two registers with the
/// discriminant in the first. A caller that reads one result register from
/// such a function receives `1` for `Some(p)` and `0` for `None`, never `p`.
/// That is a silent wrong value rather than a crash, which is why this trait
/// is deliberately narrow.
/// This is only a size/bank check: a narrow integer result still needs a
/// typed widening bridge before a word-returning dispatcher may call it.
pub trait ResidualRet {}

/// `()` is a ZST parameter: the residual ABI classifies it `Type::Void` and
/// skips it (`resolve_non_void_arg_types_from_vars`); the Rust ABI does not
/// pass it. Both sides agree it is absent, so it is describable.
impl ResidualSlot for () {}
impl ResidualRet for () {}

macro_rules! residual_scalar {
    ($($t:ty),* $(,)?) => { $(
        impl ResidualSlot for $t {}
        impl ResidualRet for $t {}
    )* };
}

// `f32` is deliberately absent: `return_type_string_to_value_type` maps it to
// the integer class while the machine ABI returns it in the float bank.
residual_scalar!(
    i8, i16, i32, i64, isize, u8, u16, u32, u64, usize, bool, char, f64
);

/// `OpArg` is `#[repr(transparent)] struct OpArg(u32)` — one word.
impl ResidualSlot for rustpython_compiler_core::bytecode::OpArg {}

/// `LoadAttr` is `#[repr(transparent)] struct LoadAttr(u32)` — one word.
impl ResidualSlot for rustpython_compiler_core::bytecode::oparg::LoadAttr {}

/// `Arg<T>` is the zero-sized oparg marker (`struct Arg<T>(PhantomData<T>)`).
/// It consumes no slot at all rather than one: a zero-sized parameter is not
/// passed in the Rust ABI, and the codewriter classifies it `Type::Void`,
/// which `resolve_non_void_arg_types_from_vars` skips. Both sides agree that
/// it is absent, so it is describable — this trait means "the residual ABI can
/// describe this parameter", not "this parameter is exactly one word".
impl<T: rustpython_compiler_core::bytecode::OpArgType> ResidualSlot
    for rustpython_compiler_core::bytecode::Arg<T>
{
}

/// The dunder-pair and builtin-base discriminants the override gates in
/// `descroperation` take.  Each is a fieldless enum, which the front models
/// as its discriminant integer (`tyref_is_fieldless_enum_free`), so it fills
/// exactly one argument slot — the reason those gates carry a discriminant
/// rather than the `&str` names themselves.
impl ResidualSlot for crate::objspace::descroperation::BinopDunder {}
impl ResidualSlot for crate::objspace::descroperation::UnaryDunder {}
impl ResidualSlot for crate::objspace::descroperation::SeqBase {}
impl ResidualSlot for crate::objspace::descroperation::RepeatDunder {}
/// `ContextSource` is a fieldless enum (`tyref_is_fieldless_enum_free`), so
/// it fills one integer argument slot.
impl ResidualSlot for crate::eval::ContextSource {}

impl<T> ResidualSlot for &T {}
impl<T> ResidualSlot for &mut T {}
impl<T> ResidualSlot for *const T {}
impl<T> ResidualSlot for *mut T {}
impl<T> ResidualRet for *const T {}
impl<T> ResidualRet for *mut T {}

/// One-word `repr(transparent)` dict keys. `IdentitySetKey` is a one-word
/// `repr(transparent)` key. `ObjectKey` is the object pointer
/// (`rordereddict.py get_ll_dict` DICTKEY = OBJECTPTR); the digest lives
/// in `Entry.f_hash` (`ll_hash_from_cache`).
impl ResidualSlot for pyre_object::identitydict::IdentityKey {}
impl ResidualSlot for pyre_object::setobject::IdentitySetKey {}
impl ResidualSlot for pyre_object::dictmultiobject::ObjectKey {}
impl ResidualSlot for pyre_object::dictmultiobject::BytesKey {}
impl ResidualSlot for pyre_object::dictmultiobject::UnicodeKey {}
impl ResidualSlot for pyre_object::celldict::StrKey {}
/// `PyError` is `#[repr(transparent)]` over `NonNull<PyObject>` — one `'r'` word.
impl ResidualSlot for crate::PyError {}
// The transparent NonNull carrier supplies the null niche. This is a
// returned value (`rclass.InstanceRepr.convert_const`), not an exception exit.
impl ResidualRet for Option<crate::PyError> {}
const _: () =
    assert!(std::mem::size_of::<Option<crate::PyError>>() == std::mem::size_of::<usize>());

/// `RootScope` is one `usize` (`gc_roots.rs` `root_scope_payload_is_one_word`).
/// The CALL_KW `_match_signature` walk residual-calls `push_roots`; without a
/// runtime fnaddr the patcher disarms the build address to 0.
impl ResidualSlot for pyre_object::gc_roots::RootScope {}
impl ResidualRet for pyre_object::gc_roots::RootScope {}
/// `RecursionDepthGuard` is `#[repr(transparent)]` over one `usize` token.
impl ResidualSlot for crate::call::RecursionDepthGuard {}
impl ResidualRet for crate::call::RecursionDepthGuard {}

/// Word-ABI bridges for `majit_gc::shadow_stack::{push,get,try_pop_to,pop_to}`.
/// `majit_ir::GcRef` is `#[repr(transparent)]` over one `usize`, so each of
/// the raw functions is `(usize) -> usize`, `(usize) -> usize` and
/// `(usize) -> ()` — and `usize` is 32-bit on wasm32.  A residual call whose
/// descr types are all words lowers to an in-module `(i64xn) -> i64` (or
/// `(i64xn) -> ()`) `call_indirect`, which type-checks its callee on every
/// call, so the raw functions are a different table type there.
/// `FrameAnchor` ops are identities at the MIR front (`front::frame_anchor`)
/// and must not bind a host push here.
extern "C" fn shadow_stack_push_word(gcref: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::shadow_stack_push_word");
    majit_gc::shadow_stack::push(majit_ir::GcRef(gcref as usize)) as i64
}

extern "C" fn shadow_stack_get_word(index: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::shadow_stack_get_word");
    majit_gc::shadow_stack::get(index as usize).as_usize() as i64
}

extern "C" fn shadow_stack_try_pop_to_word(depth: i64) {
    majit_ir::icf_identity!("jit_fnaddr::shadow_stack_try_pop_to_word");
    majit_gc::shadow_stack::try_pop_to(depth as usize);
}

extern "C" fn shadow_stack_pop_to_word(depth: i64) {
    majit_ir::icf_identity!("jit_fnaddr::shadow_stack_pop_to_word");
    majit_gc::shadow_stack::pop_to(depth as usize);
}

/// Word-ABI for `cache_root_stack_slot` (`gc_enter_roots_frame`). The
/// portal prologue residualizes it (`RUNTIME_RESIDUAL_EXTERNALS`); an
/// `ENTRY=start` walk of `eval_loop_jit` meets it after `set_gc_interp`.
extern "C" fn cache_root_stack_slot_word(cached: i64) {
    majit_ir::icf_identity!("jit_fnaddr::cache_root_stack_slot_word");
    if cached == 0 {
        return;
    }
    majit_gc::shadow_stack::cache_root_stack_slot(unsafe {
        &*(cached as *const core::cell::Cell<usize>)
    });
}

/// `ShadowStackSlot` is a one-word `*const ShadowStack` handle.
fn shadow_stack_slot_as_raw(slot: majit_gc::shadow_stack::ShadowStackSlot) -> i64 {
    slot.as_raw() as i64
}

/// Word ABI for `majit_gc::shadow_stack::slot_from_cached`. The residual
/// descr is one unsigned word in and an Address word out; wasm32's
/// in-module `call_indirect` types that as `(i64) -> i64`.
extern "C" fn slot_from_cached_word(raw: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::slot_from_cached_word");
    // SAFETY: residual `raw` is 0 or a word `cache_root_stack_slot` stored
    // for this thread (`slot_from_cached`).
    shadow_stack_slot_as_raw(unsafe { majit_gc::shadow_stack::slot_from_cached(raw as usize) })
}

extern "C" fn shadow_stack_slot_word() -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::shadow_stack_slot_word");
    shadow_stack_slot_as_raw(majit_gc::shadow_stack::shadow_stack_slot())
}

/// One-word C-ABI entry for `warn::warn_deprecation`.
///
/// `space_index` records `inline_call_r_v` of that graph. The source is
/// `fn(&str) -> Result<(), PyError>`: `&str` is one rstr Ref word
/// (`is_shared_rstr_ref` / `rstr_payload`) and `Result` is void plus
/// `last_exc`. `get_jitcode` / `patch_constants_i_fnaddrs` store this
/// address on `JitCode.fnaddr` so `bhimpl_inline_call_r_v` can
/// `cpu.bh_call_v` it (`getfunctionptr(graph)`).
extern "C" fn warn_deprecation_jit_abi(msg: i64) {
    majit_ir::icf_identity!("jit_fnaddr::warn_deprecation_jit_abi");
    let payload = unsafe { majit_ir::helper_fnaddr::rstr_payload(msg) };
    let s = unsafe { core::str::from_utf8_unchecked(payload) };
    match crate::warn::warn_deprecation(s) {
        Ok(()) => {}
        Err(err) => {
            crate::runtime_ops::jit_publish_residual_error(err);
        }
    }
}

/// Residual ABI for the `__majit_stringbuilder_build` marker when rtyper did
/// not lower it to `ll_build`. One receiver: the builder word `ll_new` returned.
extern "C" fn majit_stringbuilder_build_jit_abi(builder: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::majit_stringbuilder_build_jit_abi");
    pyre_object::rbuilder::rbuilder_runtime::ll_build(
        builder,
        pyre_object::rbuilder::rbuilder_runtime::STR_ITEM_SIZE,
    )
}

/// Residual ABI for the `__majit_stringbuilder_getlength` marker when rtyper
/// did not lower it to `ll_getlength`. One receiver, the builder word.
extern "C" fn majit_stringbuilder_getlength_jit_abi(builder: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::majit_stringbuilder_getlength_jit_abi");
    pyre_object::rbuilder::rbuilder_runtime::ll_getlength(builder)
}

/// Residual ABI for the `__majit_stringbuilder_append` marker when rtyper did
/// not lower it to `getattr` + `append`. Receiver and piece are builder/str
/// words (`flowspace_adapter` `__majit_stringbuilder_append`).
extern "C" fn majit_stringbuilder_append_jit_abi(builder: i64, ll_str: i64) {
    majit_ir::icf_identity!("jit_fnaddr::majit_stringbuilder_append_jit_abi");
    pyre_object::rbuilder::rbuilder_runtime::ll_append(builder, ll_str);
}

/// Residual ABI for `core::ptr::write_bytes`. HELPER_FNADDRS skips the
/// generic item; residual CALL is three words (dest, fill, count).
extern "C" fn write_bytes_word_jit_abi(ptr: i64, val: i64, n: i64) {
    majit_ir::icf_identity!("jit_fnaddr::write_bytes_word_jit_abi");
    unsafe {
        std::ptr::write_bytes(ptr as *mut u8, val as u8, n as usize);
    }
}

/// Residual ABI for `alloc::alloc::handle_alloc_error`. After the Layout
/// ctor rewrite the argument is a pointer to `{size, align}` words.
extern "C" fn handle_alloc_error_word_jit_abi(layout: i64) {
    majit_ir::icf_identity!("jit_fnaddr::handle_alloc_error_word_jit_abi");
    let size = unsafe { *(layout as *const usize) };
    let align = unsafe { *((layout as *const usize).add(1)) };
    let layout = std::alloc::Layout::from_size_align(size, align)
        .unwrap_or_else(|_| std::alloc::Layout::from_size_align(1, 1).expect("1-byte layout"));
    std::alloc::handle_alloc_error(layout);
}

/// Residual ABI of `wtf8_key_is_utf8`: the name is rstr `Ptr(STR)` (one
/// word), not a fat `&Wtf8`. Unique look-inside of `space.getattr`
/// (`pyopcode.py LOAD_ATTR` `space.getattr`) executes this live; the fat
/// pointer would read a second word the residual slot never wrote and
/// send identifier names down a second residual that rebuilds a fat `&Wtf8`.
unsafe fn wtf8_key_is_utf8_str(
    name: *const pyre_object::unicodeobject::UnicodeValueStorage,
) -> bool {
    std::str::from_utf8(unsafe { pyre_object::unicodeobject::utf8_payload_bytes(name) }).is_ok()
}

/// Residual ABI of `module_dict_entries_get` (`celldict.py`
/// `_getdictvalue_no_unwrapping_pure` `unerase(w_dict.dstorage).get(key)`).
/// The native item takes fat `&Wtf8`; unique look-inside leftover
/// `residual_call_r_r` passes rstr `Ptr(STR)` (`llmodel.py bh_call_r`).
/// `look_inside_iff` declined (`rordereddict.py ll_dict_lookup`) residualizes
/// the orig at this name (`mint_look_inside_iff`); this trampoline is that orig.
unsafe fn module_dict_entries_get_str(
    entries: *const pyre_object::celldict::ModuleDictEntries,
    key: *const pyre_object::unicodeobject::UnicodeValueStorage,
) -> pyre_object::PyObjectRef {
    if entries.is_null() {
        return pyre_object::PY_NULL;
    }
    pyre_object::celldict::module_dict_entries_get(unsafe { &*entries }, unsafe {
        pyre_object::unicodeobject::utf8_payload_wtf8(key)
    })
    .unwrap_or(pyre_object::PY_NULL)
}

/// Residual ABI of leftover `opcode_build_tuple` (`pyopcode.py BUILD_TUPLE`).
/// The helper is generic over `SharedOpcodeHandler`; only `PyFrame`
/// implements it. Unique look-inside of the portal leftover `residual_call`
/// with arg classes `ri` (frame, itemcount) executes this live. `Result<(),
/// PyError>` projects to void; Err is `BH_LAST_EXC_VALUE`.
fn opcode_build_tuple_pyframe(frame: &mut crate::pyframe::PyFrame, size: usize) {
    if let Err(error) = crate::shared_opcode::opcode_build_tuple(frame, size) {
        let _ = crate::runtime_ops::jit_publish_residual_error(error);
    }
}

/// Residual `look_inside_iff` trampoline (`rlib/jit.py`, `rlist.py
/// _ll_alloc_and_set_nonnull`) returns the raw three-word Vec header
/// (`Ptr(Struct(raw) {ptr, len, cap})`, `history.getkind` int). Native
/// `ll_vec_alloc_and_set_nonnull_*` returns `Vec<T>` by value; leftover
/// unique look-inside residual is `ir>i` / `ii>i` / `if>i`.
fn rust_vec_into_raw_header<T>(mut v: Vec<T>) -> i64 {
    let header = majit_rlib::lltypesystem::rffi::raw_malloc_varsize_char(
        majit_ir::rvec::VEC_HEADER_WORDS * std::mem::size_of::<usize>(),
    );
    if header == 0 {
        return 0;
    }
    unsafe {
        let p = header as *mut usize;
        *p.add(majit_ir::rvec::VEC_CAP_WORD) = v.capacity();
        *p.add(majit_ir::rvec::VEC_PTR_WORD) = v.as_mut_ptr() as usize;
        *p.add(majit_ir::rvec::VEC_LEN_WORD) = v.len();
    }
    std::mem::forget(v);
    header as i64
}

fn residual_repeat_count(count: i64) -> usize {
    if count < 0 { 0 } else { count as usize }
}

extern "C" fn ll_vec_alloc_and_set_nonnull_r_word(count: i64, item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::ll_vec_alloc_and_set_nonnull_r_word");
    let v = majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r(
        residual_repeat_count(count),
        item as usize as majit_gc::GCREF,
    );
    rust_vec_into_raw_header(v)
}

extern "C" fn ll_vec_alloc_and_set_nonnull_i_word(count: i64, item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::ll_vec_alloc_and_set_nonnull_i_word");
    let v = majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_i(
        residual_repeat_count(count),
        item as usize,
    );
    rust_vec_into_raw_header(v)
}

extern "C" fn ll_vec_alloc_and_set_nonnull_f_word(count: i64, item: f64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::ll_vec_alloc_and_set_nonnull_f_word");
    let v = majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_f(
        residual_repeat_count(count),
        item,
    );
    rust_vec_into_raw_header(v)
}

/// Word ABI for `majit_gc::bh_probe_note_gc_store(GCREF, usize, u32)`; the
/// interpreter's traced frame-enter paths call it beside the write barrier.
extern "C" fn bh_probe_note_gc_store_word(obj: i64, offset: i64, site: i64) {
    majit_gc::bh_probe_note_gc_store(
        obj as usize as majit_gc::GCREF,
        offset as usize,
        site as u32,
    );
}

/// One-word residual ABI for `w_list_pop_end`. Empty is NULL; the generated
/// `descr_pop` graph still owns the IndexError. `Option<PyObjectRef>` is two
/// words with no pointer niche, so publishing the Rust function would return
/// the `Some` discriminant instead of the popped object. Parameters are the
/// descr word (`i64`): a raw `PyObjectRef` is `i32` on wasm32, and native
/// SysV/AAPCS pass a pointer in the same 64-bit register as `i64`.
extern "C" fn w_list_pop_end_word(obj: i64) -> i64 {
    let obj = obj as usize as pyre_object::PyObjectRef;
    unsafe { pyre_object::listobject::w_list_pop_end(obj) }.unwrap_or(pyre_object::PY_NULL) as usize
        as i64
}

/// One-word residual ABI for the descended `w_list_pop_end_inner` body.
extern "C" fn w_list_pop_end_inner_word(obj: i64) -> i64 {
    let obj = obj as usize as pyre_object::PyObjectRef;
    unsafe { pyre_object::listobject::w_list_pop_end_inner(obj) }.unwrap_or(pyre_object::PY_NULL)
        as usize as i64
}

/// Word-ABI adapters for transparent list helpers whose jitcode shells
/// `bhimpl_inline_call_*` native-calls (`call.py getfunctionptr`). A raw
/// `usize`/`bool`/`PyObjectRef` item is i32 on wasm32; residual descrs
/// are i64 words (`prepare_list_ref_store` `call_indirect` note).
extern "C" fn w_list_live_len_word(list: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::w_list_live_len_word");
    unsafe { (*(list as usize as *const pyre_object::W_ListObject)).live_len() as i64 }
}

extern "C" fn is_plain_int1_word(item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::is_plain_int1_word");
    unsafe {
        pyre_object::listobject::is_plain_int1(item as usize as pyre_object::PyObjectRef) as i64
    }
}

/// C-ABI residual bridge for `is_reusable_ll_exc_instance`: the exception
/// word rides in through the integer arg slot and the boolean rides back
/// widened to a word (`descr.py CallDescr.create_call_stub`).
extern "C" fn is_reusable_ll_exc_instance_word(word: i64) -> i64 {
    crate::error::is_reusable_ll_exc_instance(word as usize as pyre_object::PyObjectRef) as i64
}

extern "C" fn is_exact_type_word(obj: i64, tp: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::is_exact_type_word");
    unsafe {
        pyre_object::pyobject::is_exact_type(
            obj as usize as pyre_object::PyObjectRef,
            &*(tp as usize as *const pyre_object::PyType),
        ) as i64
    }
}

extern "C" fn switch_to_correct_strategy_word(list: i64, w_item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::switch_to_correct_strategy_word");
    unsafe {
        pyre_object::listobject::switch_to_correct_strategy(
            &mut *(list as usize as *mut pyre_object::W_ListObject),
            w_item as usize as pyre_object::PyObjectRef,
        ) as usize as i64
    }
}

extern "C" fn ll_list_int_resize_ge_word(obj: i64, newsize: i64) {
    majit_ir::icf_identity!("jit_fnaddr::ll_list_int_resize_ge_word");
    unsafe {
        pyre_object::listobject::ll_list_int_resize_ge(
            obj as usize as pyre_object::PyObjectRef,
            newsize as usize,
        )
    }
}

extern "C" fn ll_list_float_resize_ge_word(obj: i64, newsize: i64) {
    majit_ir::icf_identity!("jit_fnaddr::ll_list_float_resize_ge_word");
    unsafe {
        pyre_object::listobject::ll_list_float_resize_ge(
            obj as usize as pyre_object::PyObjectRef,
            newsize as usize,
        )
    }
}

extern "C" fn ll_list_ascii_resize_ge_word(obj: i64, newsize: i64) {
    majit_ir::icf_identity!("jit_fnaddr::ll_list_ascii_resize_ge_word");
    unsafe {
        pyre_object::listobject::ll_list_ascii_resize_ge(
            obj as usize as pyre_object::PyObjectRef,
            newsize as usize,
        )
    }
}

extern "C" fn ll_list_obj_resize_ge_word(obj: i64, newsize: i64) {
    majit_ir::icf_identity!("jit_fnaddr::ll_list_obj_resize_ge_word");
    unsafe {
        pyre_object::listobject::ll_list_obj_resize_ge(
            obj as usize as pyre_object::PyObjectRef,
            newsize as usize,
        )
    }
}

/// `descr.py CallDescr.create_call_stub`: call with the actual RESULT type,
/// then cast to Signed. A raw `-> bool` target defines only the low byte of
/// the result on x86, while our residual dispatcher reads a whole word.
/// `w_list_append_inner` inlines these strategy gates
/// (`is_float_strategy_item` / `is_bytes_strategy_item` /
/// `is_ascii_strategy_item`); their jitcodes stay symbolic until the
/// widened address is published.
extern "C" fn is_float_strategy_item_word(item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::is_float_strategy_item_word");
    unsafe {
        pyre_object::listobject::is_float_strategy_item(item as usize as pyre_object::PyObjectRef)
            as i64
    }
}

extern "C" fn is_bytes_strategy_item_word(item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::is_bytes_strategy_item_word");
    pyre_object::listobject::is_bytes_strategy_item(item as usize as pyre_object::PyObjectRef)
        as i64
}

extern "C" fn is_ascii_strategy_item_word(item: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::is_ascii_strategy_item_word");
    pyre_object::listobject::is_ascii_strategy_item(item as usize as pyre_object::PyObjectRef)
        as i64
}

/// One-word residual ABI for `w_list_pop`. Empty is NULL; `Option<PyObjectRef>`
/// has no pointer niche, so the raw item would return the `Some` discriminant.
extern "C" fn w_list_pop_word(obj: i64, index: i64, empty_clears: i64) -> i64 {
    let obj = obj as usize as pyre_object::PyObjectRef;
    unsafe { pyre_object::listobject::w_list_pop(obj, index, empty_clears != 0) }
        .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for the descended `w_list_pop_inner` body.
extern "C" fn w_list_pop_inner_word(obj: i64, index: i64, empty_clears: i64) -> i64 {
    let obj = obj as usize as pyre_object::PyObjectRef;
    unsafe { pyre_object::listobject::w_list_pop_inner(obj, index, empty_clears != 0) }
        .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for `w_dict_lookup_int_strategy`. A miss is NULL.
/// `Option<PyObjectRef>` is two words with no pointer niche, so the Rust
/// item would return the `Some` discriminant; `llmodel.py bh_call_r` reads
/// one word. Parameters are the descr word (`i64`): a raw `PyObjectRef` is
/// `i32` on wasm32, as for `w_list_pop_end_word`.
extern "C" fn w_dict_lookup_int_strategy_word(obj: i64, key: i64) -> i64 {
    unsafe {
        pyre_object::dictmultiobject::w_dict_lookup_int_strategy(
            obj as usize as pyre_object::PyObjectRef,
            key as usize as pyre_object::PyObjectRef,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for [`pyre_object::rordereddict::ll_dict_lookup_trampoline`]
/// (`ll_call_lookup_function(d, key, hash, flag)`).
///
/// # Safety
/// Same as [`pyre_object::rordereddict::ll_dict_lookup_orig`].
unsafe fn ll_dict_lookup_trampoline_word<K, V, S>(
    d: *mut pyre_object::rordereddict::RDict<K, V, S>,
    key: K,
    hash: u64,
    flag: i64,
) -> isize
where
    K: std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets,
    V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
    S: pyre_object::rordereddict::RDictKeyHash<K>,
    (K, V): pyre_object::rordereddict::GcEntriesType,
    K: pyre_object::rordereddict::Equivalent<K>,
{
    unsafe {
        pyre_object::rordereddict::ll_dict_lookup_trampoline::<K, V, S, K>(d, &key, hash, flag)
    }
}

/// One-word residual ABI for [`pyre_object::rordereddict::ll_dict_lookup_store_trampoline`]
/// (`ll_dict_lookup` with `FLAG_STORE`).
///
/// # Safety
/// Same as [`pyre_object::rordereddict::ll_dict_lookup_store_orig`].
unsafe fn ll_dict_lookup_store_trampoline_word<K, V, S>(
    d: *mut pyre_object::rordereddict::RDict<K, V, S>,
    key: K,
    hash: u64,
    flag: i64,
) -> isize
where
    K: std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets,
    V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
    S: std::hash::BuildHasher,
    (K, V): pyre_object::rordereddict::GcEntriesType,
    K: pyre_object::rordereddict::Equivalent<K>,
{
    unsafe {
        pyre_object::rordereddict::ll_dict_lookup_store_trampoline::<K, V, S, K>(
            d, &key, hash, flag,
        )
    }
}

/// One-word residual ABI for [`pyre_object::rordereddict::ll_dict_contains_trampoline`].
fn ll_dict_contains_trampoline_word<K, V, S>(
    d: &pyre_object::rordereddict::RDict<K, V, S>,
    hash: u64,
    key: K,
) -> bool
where
    K: std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets,
    V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
    S: pyre_object::rordereddict::RDictKeyHash<K>,
    (K, V): pyre_object::rordereddict::GcEntriesType,
    K: pyre_object::rordereddict::Equivalent<K>,
{
    pyre_object::rordereddict::ll_dict_contains_trampoline::<K, V, S, K>(d, hash, &key)
}

/// One-word residual ABI for `w_dict_lookup_identity_strategy`.
extern "C" fn w_dict_lookup_identity_strategy_word(obj: i64, key: i64) -> i64 {
    unsafe {
        pyre_object::identitydict::w_dict_lookup_identity_strategy(
            obj as usize as pyre_object::PyObjectRef,
            key as usize as pyre_object::PyObjectRef,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for `w_module_dict_lookup_object_entries`.
extern "C" fn w_module_dict_lookup_object_entries_word(obj: i64, key: i64) -> i64 {
    unsafe {
        pyre_object::dictmultiobject::w_module_dict_lookup_object_entries(
            obj as usize as pyre_object::PyObjectRef,
            key as usize as pyre_object::PyObjectRef,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for `w_dict_lookup_bytes_strategy`.
extern "C" fn w_dict_lookup_bytes_strategy_word(obj: i64, key: i64) -> i64 {
    unsafe {
        pyre_object::dictmultiobject::w_dict_lookup_bytes_strategy(
            obj as usize as pyre_object::PyObjectRef,
            key as usize as pyre_object::PyObjectRef,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for `w_dict_lookup_unicode_strategy`.
extern "C" fn w_dict_lookup_unicode_strategy_word(obj: i64, key: i64) -> i64 {
    unsafe {
        pyre_object::dictmultiobject::w_dict_lookup_unicode_strategy(
            obj as usize as pyre_object::PyObjectRef,
            key as usize as pyre_object::PyObjectRef,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// One-word residual ABI for `dict_entries_probe_object`.
fn dict_entries_probe_object_word(
    entries: &pyre_object::ObjectDictStorage,
    key: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    unsafe { pyre_object::dictmultiobject::dict_entries_probe_object(entries, key) }
        .unwrap_or(pyre_object::PY_NULL)
}

/// One-word residual ABI for `dict_entries_probe_hashed`.
fn dict_entries_probe_hashed_word(
    entries: &pyre_object::ObjectDictStorage,
    hash: i64,
    obj: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    unsafe { pyre_object::dictmultiobject::dict_entries_probe_hashed(entries, hash, obj) }
        .unwrap_or(pyre_object::PY_NULL)
}

/// Rebuild the rstr `STR` word `llmodel.py bh_call_r` passes for `&str`.
unsafe fn str_from_rstr_word(word: i64) -> &'static str {
    unsafe { core::str::from_utf8_unchecked(majit_ir::helper_fnaddr::rstr_payload(word)) }
}

/// Word-ABI residual for `w_dict_getitem_str_object_strategy_hashed`.
/// `llmodel.py bh_call_r` passes the rstr STR pointer as one word.
#[inline(never)]
pub(crate) extern "C" fn w_dict_getitem_str_object_strategy_hashed_word(
    obj: i64,
    key: i64,
    hash: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::w_dict_getitem_str_object_strategy_hashed_word");
    let obj = obj as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    unsafe {
        pyre_object::dictmultiobject::w_dict_getitem_str_object_strategy_hashed(obj, key, hash)
            .unwrap_or(pyre_object::PY_NULL) as usize as i64
    }
}

/// Word-ABI residual for `UnicodeDictStrategy.getitem_str`. Trait impl
/// methods cannot emit a module-level trampoline from inside the impl.
#[inline(never)]
pub(crate) extern "C" fn unicode_dict_getitem_str_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::unicode_dict_getitem_str_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::dictmultiobject::UnicodeDictStrategy::cached().getitem_str(w_dict, key)
            as usize as i64
    }
}

/// Word-ABI residual for `UnicodeDictStrategy.getitem_str_hashed`.
#[inline(never)]
pub(crate) extern "C" fn unicode_dict_getitem_str_hashed_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
    hash: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::unicode_dict_getitem_str_hashed_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::dictmultiobject::UnicodeDictStrategy::cached()
            .getitem_str_hashed(w_dict, key, hash) as usize as i64
    }
}

/// Word-ABI residual for `ObjectDictStrategy.getitem_str`.
#[inline(never)]
pub(crate) extern "C" fn object_dict_getitem_str_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::object_dict_getitem_str_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::dictmultiobject::ObjectDictStrategy::cached().getitem_str(w_dict, key) as usize
            as i64
    }
}

/// Word-ABI residual for `ObjectDictStrategy.getitem_str_hashed`.
#[inline(never)]
pub(crate) extern "C" fn object_dict_getitem_str_hashed_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
    hash: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::object_dict_getitem_str_hashed_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::dictmultiobject::ObjectDictStrategy::cached()
            .getitem_str_hashed(w_dict, key, hash) as usize as i64
    }
}

/// Word-ABI residual for `KwargsDictStrategy.getitem_str`.
#[inline(never)]
pub(crate) extern "C" fn kwargs_dict_getitem_str_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::kwargs_dict_getitem_str_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::kwargsdict::KwargsDictStrategy::cached().getitem_str(w_dict, key) as usize
            as i64
    }
}

/// Word-ABI residual for `KwargsDictStrategy.getitem_str_hashed`.
#[inline(never)]
pub(crate) extern "C" fn kwargs_dict_getitem_str_hashed_word(
    _strategy: i64,
    w_dict: i64,
    key: i64,
    hash: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::kwargs_dict_getitem_str_hashed_word");
    let w_dict = w_dict as usize as pyre_object::PyObjectRef;
    let key = key as usize as *mut pyre_object::unicodeobject::Utf8Str;
    use pyre_object::dictmultiobject::DictStrategyMethods;
    unsafe {
        pyre_object::kwargsdict::KwargsDictStrategy::cached().getitem_str_hashed(w_dict, key, hash)
            as usize as i64
    }
}

/// One-word residual ABI for `PyFrame.load_global_value`
/// (`pyopcode.py _load_global`); `llmodel.py bh_call_r` passes the `&str`
/// as one rstr STR word.
#[inline(never)]
pub(crate) extern "C" fn pyframe_load_global_value_word(
    frame: i64,
    name: i64,
    nameindex: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::pyframe_load_global_value_word");
    let frame = unsafe { &mut *(frame as usize as *mut crate::pyframe::PyFrame) };
    let name = unsafe { str_from_rstr_word(name) };
    match <crate::pyframe::PyFrame as crate::pyopcode::NamespaceOpcodeHandler>::load_global_value(
        frame,
        name,
        nameindex as usize,
    ) {
        Ok(v) => v as usize as i64,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// One-word ABI for `PyFrame.get_w_globals` (`pyframe.py get_w_globals`),
/// the `inline_call_r_r` target of IMPORT_NAME / MAKE_FUNCTION's globals
/// (`flatten.rs inline_call_targets::GET_W_GLOBALS`). This is the address
/// blackhole `bh_call_r` calls.
#[inline(never)]
pub(crate) extern "C" fn pyframe_get_w_globals_word(frame: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::pyframe_get_w_globals_word");
    let frame = unsafe { &*(frame as usize as *const crate::pyframe::PyFrame) };
    frame.get_w_globals() as usize as i64
}

/// The exception edge's `inline_call_r_r` target, the graph
/// `eval::handle_bytecode_except_operation_error`. Its Rust `Result` is a
/// different ABI, so this bridge is the one-word address blackhole calls: `Ok`
/// returns the exception-cell word, `Err` publishes the error as the residual
/// exception.
pub(crate) extern "C" fn eval_handle_bytecode_except_operation_error_word(
    frame: i64,
    value: i64,
    ec: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::eval_handle_bytecode_except_operation_error_word");
    let frame = unsafe { &mut *(frame as usize as *mut crate::pyframe::PyFrame) };
    let value = value as usize as pyre_object::PyObjectRef;
    let ec = ec as usize as *const crate::PyExecutionContext;
    match crate::eval::handle_bytecode_except_operation_error(frame, value, ec) {
        Ok(cell) => cell as usize as i64,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// `inline_call` target of `eval::handle_bytecode_except_operation_error`,
/// the graph `eval::handle_operation_error_attach_tb`. Same one-word bridge
/// as [`eval_handle_bytecode_except_operation_error_word`].
pub(crate) extern "C" fn eval_handle_operation_error_attach_tb_word(frame: i64, err: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::eval_handle_operation_error_attach_tb_word");
    let frame = unsafe { &mut *(frame as usize as *mut crate::pyframe::PyFrame) };
    let cell = err as usize as pyre_object::PyObjectRef;
    match crate::eval::handle_operation_error_attach_tb(frame, cell) {
        Ok(cell) => cell as usize as i64,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// One-word residual ABI for `PyFrame.load_name_value`
/// (`pyopcode.py LOAD_NAME`); `llmodel.py bh_call_r` passes the `&str`
/// as one rstr STR word.
#[inline(never)]
pub(crate) extern "C" fn pyframe_load_name_value_word(
    frame: i64,
    name: i64,
    nameindex: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::pyframe_load_name_value_word");
    let frame = unsafe { &mut *(frame as usize as *mut crate::pyframe::PyFrame) };
    let name = unsafe { str_from_rstr_word(name) };
    match <crate::pyframe::PyFrame as crate::pyopcode::NamespaceOpcodeHandler>::load_name_value(
        frame,
        name,
        nameindex as usize,
    ) {
        Ok(v) => v as usize as i64,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// Word-ABI residual for `mapdict.py MapdictDictSupport.getdictvalue`.
///
/// JIT code holds `&Wtf8` as one rstr `STR` word (`helper_fnaddr.rs`
/// `rstr_payload`). The Result is a nullable object plus `ResidualError`
/// (`descr.py` `CallDescr.create_call_stub`, `llmodel.py` `bh_call_r`).
#[inline(never)]
pub(crate) extern "C" fn instance_node_getdictvalue_checked_word(obj: i64, name: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::instance_node_getdictvalue_checked_word");
    let name = unsafe {
        rustpython_wtf8::Wtf8::from_bytes_unchecked(majit_ir::helper_fnaddr::rstr_payload(name))
    };
    match unsafe {
        crate::objspace::std::mapdict::instance_node_getdictvalue_checked(
            obj as usize as pyre_object::PyObjectRef,
            name,
        )
    } {
        Ok(Some(v)) => v as usize as i64,
        Ok(None) => 0,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// Word-ABI residual for `wtf8_surrogate_key_str_object`.
///
/// JIT code holds `&Wtf8` as one rstr `STR` word (`helper_fnaddr.rs`
/// `rstr_payload`). The result is an object pointer (`descr.py`
/// `CallDescr.create_call_stub`, `llmodel.py` `bh_call_r`).
#[inline(never)]
pub(crate) extern "C" fn wtf8_surrogate_key_str_object_word(key: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::wtf8_surrogate_key_str_object_word");
    let key = unsafe {
        rustpython_wtf8::Wtf8::from_bytes_unchecked(majit_ir::helper_fnaddr::rstr_payload(key))
    };
    unsafe { pyre_object::dictmultiobject::wtf8_surrogate_key_str_object(key) as usize as i64 }
}

/// Word-ABI residual for `W_Root.getdictvalue`'s non-mapdict arm.
///
/// Exception instances take this path (`exception_peek_dict_backing`).
/// The residual name is one rstr `STR` word (`llmodel.py` `bh_call_r`);
/// `Result<Option<PyObjectRef>, PyError>` is a nullable object plus
/// `ResidualError`.
#[inline(never)]
pub(crate) extern "C" fn getdictvalue_via_dict_word(obj: i64, name: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::getdictvalue_via_dict_word");
    let name = unsafe {
        rustpython_wtf8::Wtf8::from_bytes_unchecked(majit_ir::helper_fnaddr::rstr_payload(name))
    };
    match crate::baseobjspace::getdictvalue_via_dict(obj as usize as pyre_object::PyObjectRef, name)
    {
        Ok(Some(v)) => v as usize as i64,
        Ok(None) => 0,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// Word-ABI residual for `getdictvalue_native`: rstr name in, nullable
/// object out. The miss-or-error swallow is the native spelling.
#[inline(never)]
pub(crate) extern "C" fn getdictvalue_native_word(obj: i64, name: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::getdictvalue_native_word");
    let name = unsafe { str_from_rstr_word(name) };
    crate::baseobjspace::getdictvalue_native(obj as usize as pyre_object::PyObjectRef, name)
        .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// Word-ABI residual for `finditem_str_named`;
/// `llmodel.py bh_call_r` passes the `&str` as one rstr STR word.
#[inline(never)]
pub(crate) extern "C" fn finditem_str_named_word(
    obj: i64,
    key: i64,
    pycode: i64,
    nameindex: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::finditem_str_named_word");
    let key = unsafe {
        rustpython_wtf8::Wtf8::from_bytes_unchecked(majit_ir::helper_fnaddr::rstr_payload(key))
    };
    match crate::baseobjspace::finditem_str_named(
        obj as usize as pyre_object::PyObjectRef,
        key,
        pycode as usize as pyre_object::PyObjectRef,
        nameindex as usize,
    ) {
        Ok(Some(v)) => v as usize as i64,
        Ok(None) => 0,
        Err(err) => crate::runtime_ops::jit_publish_residual_error_ref(err) as usize as i64,
    }
}

/// `celldict.py ModuleDictStrategy._getdictvalue_no_unwrapping_pure` has
/// an elidable native call boundary. Adapt its `&Wtf8` and Option result
/// to `llmodel.py bh_call_r` words; keep the actual dictionary lookup in
/// the original method. Method decorators cannot emit a free fnaddr entry
/// without their enclosing Self type, so this bridge names that type.
/// `&Wtf8` is one rstr `Ref` word (`is_shared_rstr_ref`), same as `&str`.
#[inline(never)]
pub(crate) extern "C" fn module_dict_getdictvalue_no_unwrapping_pure_word(
    strategy: i64,
    version: i64,
    dict: i64,
    key: i64,
) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::module_dict_getdictvalue_no_unwrapping_pure_word");
    let strategy = strategy as usize as *const pyre_object::celldict::ModuleDictStrategy;
    let dict = dict as usize as pyre_object::PyObjectRef;
    let key = unsafe {
        rustpython_wtf8::Wtf8::from_bytes_unchecked(majit_ir::helper_fnaddr::rstr_payload(key))
    };
    unsafe {
        (*strategy)._getdictvalue_no_unwrapping_pure(
            version as usize as *mut pyre_object::celldict::VersionTag,
            dict,
            key,
        )
    }
    .unwrap_or(pyre_object::PY_NULL) as usize as i64
}

/// Word-ABI residual for `w_bytes_from_bytes`. Rebuilds the `&[u8]` from the
/// pointer and length words a residual call passes, then calls the slice entry.
#[inline(never)]
pub(crate) extern "C" fn w_bytes_from_bytes_word(ptr: i64, len: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::w_bytes_from_bytes_word");
    let bytes = unsafe { core::slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    pyre_object::bytesobject::w_bytes_from_bytes(bytes) as usize as i64
}

/// Word-ABI residual for `w_bytes_from_raw_collecting`. Rebuilds the `&[u8]`
/// from the pointer and length words a residual call passes, then calls the
/// slice entry.
#[inline(never)]
pub(crate) extern "C" fn w_bytes_from_raw_collecting_word(ptr: i64, len: i64) -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::w_bytes_from_raw_collecting_word");
    let bytes = unsafe { core::slice::from_raw_parts(ptr as usize as *const u8, len as usize) };
    unsafe { pyre_object::bytesobject::w_bytes_from_raw_collecting(bytes) as usize as i64 }
}

/// One-word residual ABI for `dict_entries_key_obj_at`.
fn dict_entries_key_obj_at_word(
    entries: &pyre_object::ObjectDictStorage,
    index: usize,
) -> pyre_object::PyObjectRef {
    unsafe { pyre_object::dictmultiobject::dict_entries_key_obj_at(entries, index) }
        .unwrap_or(pyre_object::PY_NULL)
}

/// `extern "C"` bridge for the scalar bytecode read used by translated
/// residual calls: the raw Rust function takes `&CodeObject` and returns
/// `u16`, which this widens to a word. The code pointer is a word too:
/// `descr.py` `CallDescr.create_call_stub` calls one FUNC.
extern "C" fn bh_code_unit_at(code: i64, index: i64) -> i64 {
    let code = unsafe { &*(code as usize as *const crate::CodeObject) };
    i64::from(crate::pyopcode::code_unit_at(code, index as usize))
}

/// Residual ABI for `ll_math.py ll_math_sqrt` / `support.py`
/// `_ll_1_ll_math_ll_math_sqrt`. The graph is the `Result` body; this
/// trampoline returns the Ok `f64` and publishes Err through
/// `ResidualError`.
extern "C" fn _ll_1_ll_math_ll_math_sqrt_word(x: f64) -> f64 {
    majit_ir::icf_identity!("jit_fnaddr::_ll_1_ll_math_ll_math_sqrt_word");
    match crate::objspace::descroperation::ll_math_sqrt(x) {
        Ok(y) => y,
        Err(err) => {
            majit_ir::helper_fnaddr::ResidualError::publish_residual(err);
            0.0
        }
    }
}

/// `extern "C"` bridge for the loop-header predicate, widening its `bool`
/// result to a word.
extern "C" fn code_pc_is_loop_header_word(code: i64, pc: i64) -> i64 {
    crate::loop_headers::code_pc_is_loop_header(
        code as usize as pyre_object::PyObjectRef,
        pc as usize,
    ) as i64
}

/// `descr.py CallDescr.create_call_stub`: call with the actual RESULT type,
/// then cast to Signed. A raw `-> bool` target defines only the low byte of
/// the result on x86, while our residual dispatcher reads a whole word.
/// The policy macro cannot emit this bridge from the opaque `PyObjectRef`
/// alias spelling, so supply it at the source-only registry boundary.
extern "C" fn bh_w_type_issubtype(w_type: i64, cls: i64) -> i64 {
    unsafe {
        pyre_object::w_type_issubtype(
            w_type as usize as pyre_object::PyObjectRef,
            cls as usize as pyre_object::PyObjectRef,
        ) as i64
    }
}

/// `w_type_is_cpython_immutabletype` returns `bool`. Same widening as
/// [`bh_w_type_issubtype`]: the residual dispatcher reads a whole word.
extern "C" fn bh_w_type_is_cpython_immutabletype(w_type: i64) -> i64 {
    unsafe {
        pyre_object::w_type_is_cpython_immutabletype(w_type as usize as pyre_object::PyObjectRef)
            as i64
    }
}

/// Widen the mutable instantiation flag just like the other type predicates.
extern "C" fn bh_w_type_disallows_instantiation(w_type: i64) -> i64 {
    let result = unsafe {
        pyre_object::w_type_disallows_instantiation(w_type as usize as pyre_object::PyObjectRef)
    };
    result as i64
}

/// `w_type_get_flag_map_or_seq` returns `u8`. Residual calls read a whole word, so
/// zero-extend it (`descr.py CallDescr.create_call_stub`).
extern "C" fn bh_w_type_get_flag_map_or_seq(w_type: i64) -> i64 {
    i64::from(unsafe {
        pyre_object::w_type_get_flag_map_or_seq(w_type as usize as pyre_object::PyObjectRef)
    })
}

/// `try_gc_owns_object` returns `bool`. Same widening as
/// [`bh_w_type_issubtype`]: `descr.py CallDescr.create_call_stub` calls
/// with the actual RESULT type then casts to Signed, and a raw `-> bool`
/// target defines only `al` on SysV x86_64.
extern "C" fn bh_try_gc_owns_object(addr: pyre_object::gc_hook::GCREF) -> i64 {
    pyre_object::gc_hook::try_gc_owns_object(addr) as i64
}

/// One-word ABI for `majit_gc::gc_owns_object_hook_installed`, the address
/// blackhole `bh_call_*` calls. Same `bool` widening as `bh_try_gc_owns_object`.
extern "C" fn bh_gc_owns_object_hook_installed() -> i64 {
    majit_ir::icf_identity!("jit_fnaddr::bh_gc_owns_object_hook_installed");
    i64::from(majit_gc::gc_owns_object_hook_installed())
}

/// `LoadAttr::name_idx` returns `u32`. Residual calls read an `i64` result.
extern "C" fn bh_load_attr_name_idx(oparg: i64) -> i64 {
    i64::from(
        rustpython_compiler_core::bytecode::oparg::LoadAttr::name_idx(
            rustpython_compiler_core::bytecode::oparg::LoadAttr::from_u32(oparg as u32),
        )
        .as_u32(),
    )
}

fn load_attr_is_method_word(attr: rustpython_compiler_core::bytecode::oparg::LoadAttr) -> i64 {
    i64::from(attr.is_method())
}

// `descr.py CallDescr.create_call_stub` constructs FuncType(ARGS, RESULT),
// calls that typed function and only then casts its result to Signed. These
// source-registry entries need the same stub: the override probes return bool,
// whose upper return-register bits are unspecified on x86. All parameters are
// words as well, so the stub has the declared call_indirect type on wasm32.
// The macro attribute cannot generate these stubs from syntax alone because
// their fieldless enum parameters are defined outside the function signature.
macro_rules! override_enum_arg {
    ($name:ident, $ty:ty, $($variant:ident),+ $(,)?) => {
        fn $name(word: i64) -> $ty {
            match word {
                $(value if value == <$ty>::$variant as i64 => <$ty>::$variant,)+
                _ => panic!("invalid {} residual argument: {word}", stringify!($ty)),
            }
        }
    };
}

override_enum_arg!(
    binop_dunder_arg,
    crate::objspace::descroperation::BinopDunder,
    Add,
    Sub,
    Mul,
    FloorDiv,
    Mod,
    TrueDiv,
    Pow,
    DivMod,
    LShift,
    RShift,
    And,
    Or,
    Xor
);
override_enum_arg!(
    unary_dunder_arg,
    crate::objspace::descroperation::UnaryDunder,
    Pos,
    Neg,
    Invert
);
override_enum_arg!(
    seq_base_arg,
    crate::objspace::descroperation::SeqBase,
    Str,
    List,
    Tuple
);
override_enum_arg!(
    repeat_dunder_arg,
    crate::objspace::descroperation::RepeatDunder,
    MulPair,
    IMul
);
#[cfg(target_arch = "wasm32")]
override_enum_arg!(
    context_source_arg,
    crate::eval::ContextSource,
    GeneratorChain,
    ResumedFrameOnly
);

macro_rules! override_call_stub {
    ($stub:ident, $helper:ident, $($arg:ident => $value:expr),+ $(,)?) => {
        extern "C" fn $stub($($arg: i64),+) -> i64 {
            unsafe { crate::objspace::descroperation::$helper($($value),+) as i64 }
        }
    };
}

override_call_stub!(needs_numeric_binop_dispatch_call_stub, needs_numeric_binop_dispatch,
    a => a as pyre_object::PyObjectRef, b => b as pyre_object::PyObjectRef,
    op => binop_dunder_arg(op));
override_call_stub!(needs_bytes_binop_dispatch_call_stub, needs_bytes_binop_dispatch,
    a => a as pyre_object::PyObjectRef, b => b as pyre_object::PyObjectRef,
    op => binop_dunder_arg(op));
override_call_stub!(needs_seq_binop_dispatch_call_stub, needs_seq_binop_dispatch,
    a => a as pyre_object::PyObjectRef, b => b as pyre_object::PyObjectRef,
    base => seq_base_arg(base), op => binop_dunder_arg(op));
override_call_stub!(needs_set_binop_dispatch_call_stub, needs_set_binop_dispatch,
    a => a as pyre_object::PyObjectRef, b => b as pyre_object::PyObjectRef);
override_call_stub!(needs_numeric_unaryop_dispatch_call_stub, needs_numeric_unaryop_dispatch,
    a => a as pyre_object::PyObjectRef, op => unary_dunder_arg(op));
override_call_stub!(sequence_numeric_slot_is_null_call_stub, sequence_numeric_slot_is_null,
    a => a as pyre_object::PyObjectRef, op => binop_dunder_arg(op));
override_call_stub!(seq_repeat_override_call_stub, seq_repeat_override,
    a => a as pyre_object::PyObjectRef, op => repeat_dunder_arg(op));

/// wasm32 publication shim. `descr.py` `CallDescr.create_call_stub`
/// rebuilds `lltype.FuncType` from the calldescr and calls that pointer.
/// pyre's descr word is `i64` for `'i'`/`'r'` and `f64` for `'f'`. A raw
/// Rust or `extern "C"` fn still passes `usize` / pointers / `bool` as
/// `i32` here, so the address published for those targets is this shim.
/// Native targets keep the raw address: SysV and AAPCS already pass the
/// same values in 64-bit registers.
#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
#[doc(hidden)]
pub mod word_publish {
    use std::mem::{size_of, zeroed};

    pub trait WordAbi {
        type Reg: Copy;
        const IS_WORD: bool;
        /// Rebuild `Self` from a residual register.
        ///
        /// # Safety
        /// `reg` must be a valid residual value of `Self`. For `&T` / `&mut T`,
        /// `reg` must be a valid, aligned pointer to `T` for `'a`; `&mut`
        /// additionally requires exclusive access.
        unsafe fn from_reg(reg: Self::Reg) -> Self;
        fn into_reg(self) -> Self::Reg;
    }

    macro_rules! word_narrow {
        ($($t:ty),* $(,)?) => {$(
            impl WordAbi for $t {
                type Reg = i64;
                const IS_WORD: bool = false;
                /// # Safety
                /// Any `i64` bit pattern truncates to this integer type.
                unsafe fn from_reg(reg: i64) -> Self { reg as $t }
                fn into_reg(self) -> i64 { self as i64 }
            }
        )*};
    }
    word_narrow!(i8, i16, i32, u8, u16, u32, usize, isize);

    impl WordAbi for i64 {
        type Reg = i64;
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            reg
        }
        fn into_reg(self) -> i64 {
            self
        }
    }
    impl WordAbi for u64 {
        type Reg = i64;
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            reg as u64
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for bool {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            reg != 0
        }
        fn into_reg(self) -> i64 {
            i64::from(self)
        }
    }
    impl WordAbi for char {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            // A residual `char` word that is not a Unicode scalar can only
            // come from a miscompiled call: `lltype.cast_primitive` uses
            // `unichr` (`_to_primitive[UniChar]`) and `rint.rtype_unichr`
            // checks the range via `ll_check_unichr` at the boundary.
            match u32::try_from(reg).ok().and_then(char::from_u32) {
                Some(c) => c,
                None => panic!("invalid char residual argument: {reg}"),
            }
        }
        fn into_reg(self) -> i64 {
            u32::from(self) as i64
        }
    }
    impl WordAbi for f64 {
        type Reg = f64;
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: f64) -> Self {
            reg
        }
        fn into_reg(self) -> f64 {
            self
        }
    }
    impl WordAbi for f32 {
        type Reg = f32;
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: f32) -> Self {
            reg
        }
        fn into_reg(self) -> f32 {
            self
        }
    }
    impl WordAbi for () {
        type Reg = ();
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(_: ()) {}
        fn into_reg(self) {}
    }
    impl<T> WordAbi for *const T {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            reg as usize as *const T
        }
        fn into_reg(self) -> i64 {
            self as usize as i64
        }
    }
    impl<T> WordAbi for *mut T {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            reg as usize as *mut T
        }
        fn into_reg(self) -> i64 {
            self as usize as i64
        }
    }
    impl<'a, T> WordAbi for &'a T {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// `reg` must be a valid, aligned pointer to `T` for `'a`.
        unsafe fn from_reg(reg: i64) -> Self {
            unsafe { &*(reg as usize as *const T) }
        }
        fn into_reg(self) -> i64 {
            self as *const T as usize as i64
        }
    }
    impl<'a, T> WordAbi for &'a mut T {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// `reg` must be a valid, aligned pointer to `T` for `'a`, and the
        /// caller must hold exclusive access for `'a`.
        unsafe fn from_reg(reg: i64) -> Self {
            unsafe { &mut *(reg as usize as *mut T) }
        }
        fn into_reg(self) -> i64 {
            self as *const T as usize as i64
        }
    }
    impl WordAbi for rustpython_compiler_core::bytecode::OpArg {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            crate::pyopcode::oparg_from_u32(reg as u32)
        }
        fn into_reg(self) -> i64 {
            unsafe { std::mem::transmute::<Self, u32>(self) as i64 }
        }
    }
    impl WordAbi for rustpython_compiler_core::bytecode::oparg::LoadAttr {
        type Reg = i64;
        const IS_WORD: bool = false;
        unsafe fn from_reg(reg: i64) -> Self {
            Self::from_u32(reg as u32)
        }
        fn into_reg(self) -> i64 {
            self.as_u32() as i64
        }
    }
    impl<T: rustpython_compiler_core::bytecode::OpArgType> WordAbi
        for rustpython_compiler_core::bytecode::Arg<T>
    {
        type Reg = ();
        const IS_WORD: bool = true;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(_: ()) -> Self {
            unsafe { zeroed() }
        }
        fn into_reg(self) {}
    }
    impl WordAbi for crate::objspace::descroperation::BinopDunder {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            super::binop_dunder_arg(reg)
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for crate::objspace::descroperation::UnaryDunder {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            super::unary_dunder_arg(reg)
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for crate::objspace::descroperation::SeqBase {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            super::seq_base_arg(reg)
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for crate::objspace::descroperation::RepeatDunder {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            super::repeat_dunder_arg(reg)
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for pyre_object::dictmultiobject::ObjectKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as pyre_object::PyObjectRef)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for pyre_object::identitydict::IdentityKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as pyre_object::PyObjectRef)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for pyre_object::setobject::IdentitySetKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as pyre_object::PyObjectRef)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for pyre_object::dictmultiobject::UnicodeKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as pyre_object::PyObjectRef)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for pyre_object::dictmultiobject::BytesKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as *mut pyre_object::bytesobject::BytesBlock)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for pyre_object::celldict::StrKey {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            Self(reg as usize as *mut pyre_object::unicodeobject::Utf8Str)
        }
        fn into_reg(self) -> i64 {
            self.0 as usize as i64
        }
    }
    impl WordAbi for crate::PyError {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            crate::PyError::from_raw(reg as usize as pyre_object::PyObjectRef)
        }
        fn into_reg(self) -> i64 {
            self.as_raw() as usize as i64
        }
    }
    impl WordAbi for crate::eval::ContextSource {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            super::context_source_arg(reg)
        }
        fn into_reg(self) -> i64 {
            self as i64
        }
    }
    impl WordAbi for crate::call::RecursionDepthGuard {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            crate::call::RecursionDepthGuard::from_residual_word(reg as usize)
        }
        fn into_reg(self) -> i64 {
            let word = self.residual_word() as i64;
            // The token names a live TLS restore record; dropping here would
            // pop it before the unique-look-inside dest holds the guard.
            std::mem::forget(self);
            word
        }
    }

    impl WordAbi for Option<crate::PyError> {
        type Reg = i64;
        const IS_WORD: bool = false;
        unsafe fn from_reg(reg: i64) -> Self {
            (reg != 0).then(|| crate::PyError::from_raw(reg as usize as _))
        }
        fn into_reg(self) -> i64 {
            crate::jit_word_adapter::JitWordRet::into_reg(self)
        }
    }

    /// One `usize` (`gc_roots.rs` `root_scope_payload_is_one_word`). Transmute
    /// so `into_reg` does not run `Drop`, which would rewind the shadow stack.
    impl WordAbi for pyre_object::gc_roots::RootScope {
        type Reg = i64;
        const IS_WORD: bool = false;
        /// # Safety
        /// See [`WordAbi::from_reg`].
        unsafe fn from_reg(reg: i64) -> Self {
            unsafe { std::mem::transmute::<usize, Self>(reg as usize) }
        }
        fn into_reg(self) -> i64 {
            unsafe { std::mem::transmute::<Self, usize>(self) as i64 }
        }
    }

    /// One shim plus the three address pickers for one arity. `$A` is the
    /// type parameter, `$a` the corresponding register argument.
    macro_rules! word_addrs {
        ($shim:ident, $rust:ident, $ext:ident, $uns:ident $(, $A:ident / $a:ident)*) => {
            extern "C" fn $shim<F, $($A,)* R>($($a: $A::Reg,)*) -> R::Reg
            where
                F: Fn($($A),*) -> R + Copy,
                $($A: WordAbi,)*
                R: WordAbi,
            {
                debug_assert_eq!(size_of::<F>(), 0);
                let f: F = unsafe { zeroed() };
                R::into_reg(f($(unsafe { $A::from_reg($a) }),*))
            }

            pub fn $rust<F, $($A,)* R>(item: F, proof: fn($($A),*) -> R) -> *const ()
            where
                F: Fn($($A),*) -> R + Copy,
                $($A: WordAbi,)*
                R: WordAbi,
            {
                let _ = item;
                const {
                    assert!(size_of::<F>() == 0 || ($($A::IS_WORD &&)* R::IS_WORD));
                }
                if $($A::IS_WORD &&)* R::IS_WORD {
                    proof as *const ()
                } else {
                    $shim::<F, $($A,)* R> as *const ()
                }
            }

            pub fn $ext<F, $($A,)* R>(item: F, proof: extern "C" fn($($A),*) -> R) -> *const ()
            where
                F: Fn($($A),*) -> R + Copy,
                $($A: WordAbi,)*
                R: WordAbi,
            {
                let _ = item;
                const {
                    assert!(size_of::<F>() == 0 || ($($A::IS_WORD &&)* R::IS_WORD));
                }
                if $($A::IS_WORD &&)* R::IS_WORD {
                    proof as *const ()
                } else {
                    $shim::<F, $($A,)* R> as *const ()
                }
            }

            pub fn $uns<F, $($A,)* R>(item: F, proof: unsafe fn($($A),*) -> R) -> *const ()
            where
                F: Fn($($A),*) -> R + Copy,
                $($A: WordAbi,)*
                R: WordAbi,
            {
                let _ = item;
                const {
                    assert!(size_of::<F>() == 0 || ($($A::IS_WORD &&)* R::IS_WORD));
                }
                if $($A::IS_WORD &&)* R::IS_WORD {
                    proof as *const ()
                } else {
                    $shim::<F, $($A,)* R> as *const ()
                }
            }
        };
    }

    word_addrs!(shim0, rust_addr0, extern_addr0, unsafe_addr0);
    word_addrs!(shim1, rust_addr1, extern_addr1, unsafe_addr1, A0 / a0);
    word_addrs!(
        shim2,
        rust_addr2,
        extern_addr2,
        unsafe_addr2,
        A0 / a0,
        A1 / a1
    );
    word_addrs!(
        shim3,
        rust_addr3,
        extern_addr3,
        unsafe_addr3,
        A0 / a0,
        A1 / a1,
        A2 / a2
    );
    word_addrs!(
        shim4,
        rust_addr4,
        extern_addr4,
        unsafe_addr4,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3
    );
    word_addrs!(
        shim5,
        rust_addr5,
        extern_addr5,
        unsafe_addr5,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4
    );
    word_addrs!(
        shim6,
        rust_addr6,
        extern_addr6,
        unsafe_addr6,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5
    );
    word_addrs!(
        shim7,
        rust_addr7,
        extern_addr7,
        unsafe_addr7,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6
    );
    word_addrs!(
        shim8,
        rust_addr8,
        extern_addr8,
        unsafe_addr8,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7
    );
    word_addrs!(
        shim9,
        rust_addr9,
        extern_addr9,
        unsafe_addr9,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8
    );
    word_addrs!(
        shim10,
        rust_addr10,
        extern_addr10,
        unsafe_addr10,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9
    );
    word_addrs!(
        shim11,
        rust_addr11,
        extern_addr11,
        unsafe_addr11,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10
    );
    word_addrs!(
        shim12,
        rust_addr12,
        extern_addr12,
        unsafe_addr12,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10,
        A11 / a11
    );
    word_addrs!(
        shim13,
        rust_addr13,
        extern_addr13,
        unsafe_addr13,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10,
        A11 / a11,
        A12 / a12
    );
    word_addrs!(
        shim14,
        rust_addr14,
        extern_addr14,
        unsafe_addr14,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10,
        A11 / a11,
        A12 / a12,
        A13 / a13
    );
    word_addrs!(
        shim15,
        rust_addr15,
        extern_addr15,
        unsafe_addr15,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10,
        A11 / a11,
        A12 / a12,
        A13 / a13,
        A14 / a14
    );
    word_addrs!(
        shim16,
        rust_addr16,
        extern_addr16,
        unsafe_addr16,
        A0 / a0,
        A1 / a1,
        A2 / a2,
        A3 / a3,
        A4 / a4,
        A5 / a5,
        A6 / a6,
        A7 / a7,
        A8 / a8,
        A9 / a9,
        A10 / a10,
        A11 / a11,
        A12 / a12,
        A13 / a13,
        A14 / a14,
        A15 / a15
    );
}

/// Publish `$f` at the calldescr word ABI. `$arity` is the machine-argument
/// count; `$f` is the function path (a fn item). Same shape as `cpu_word!`
/// / `word_fn_addr!`: the wasm32 closure calls the item, so `F` is
/// zero-sized (`word_publish` `zeroed()`). Native keeps the raw address.
///
/// Rust-ABI items: `fn $arity`. `unsafe extern "C"` items: `unsafe $arity`.
#[macro_export]
macro_rules! residual_word_addr {
    (0, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr0, $f,)
    };
    (1, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr1, $f, a0)
    };
    (2, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr2, $f, a0, a1)
    };
    (3, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr3, $f, a0, a1, a2)
    };
    (4, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr4, $f, a0, a1, a2, a3)
    };
    (5, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr5, $f, a0, a1, a2, a3, a4)
    };
    (6, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply extern_addr6, $f, a0, a1, a2, a3, a4, a5)
    };
    (fn 0, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply rust_addr0, $f,)
    };
    (fn 1, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply rust_addr1, $f, a0)
    };
    (fn 2, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply rust_addr2, $f, a0, a1)
    };
    (fn 3, $f:path $(,)?) => {
        $crate::residual_word_addr!(@apply rust_addr3, $f, a0, a1, a2)
    };
    (unsafe 1, $f:path $(,)?) => {
        $crate::residual_word_addr!(@unsafe_extern extern_addr1, $f, a0)
    };
    (@apply $addr:ident, $f:path, $($a:ident),*) => {{
        #[cfg(not(target_arch = "wasm32"))]
        {
            $f as *const ()
        }
        #[cfg(target_arch = "wasm32")]
        {
            $crate::jit_fnaddr::word_publish::$addr(|$($a),*| $f($($a),*), $f)
        }
    }};
    (@unsafe_extern $addr:ident, $f:path, $($a:ident),*) => {{
        #[cfg(not(target_arch = "wasm32"))]
        {
            $f as *const ()
        }
        #[cfg(target_arch = "wasm32")]
        {
            // Fn items are ZST; transmute of the item to a fn pointer is
            // rejected. The address is a pointer-sized `as *const ()`.
            let proof = $f as *const ();
            #[allow(clippy::missing_transmute_annotations)]
            $crate::jit_fnaddr::word_publish::$addr(
                |$($a),*| unsafe { $f($($a),*) },
                unsafe { ::core::mem::transmute(proof) },
            )
        }
    }};
}

/// Extra bound on wasm32 so `word_publish` can convert each slot to a descr
/// word. Native implements this for every type: SysV/AAPCS already pass the
/// same values in 64-bit registers, so the raw address is published.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) trait WasmWord {}
#[cfg(not(target_arch = "wasm32"))]
impl<T> WasmWord for T {}
#[cfg(target_arch = "wasm32")]
pub(crate) trait WasmWord: word_publish::WordAbi {}
#[cfg(target_arch = "wasm32")]
impl<T: word_publish::WordAbi> WasmWord for T {}

/// Publication helpers that check the signature instead of erasing it.
///
/// Taking `*const ()` means every caller casts, and a cast accepts any
/// function whatsoever. These take the function itself, so the parameter and
/// result types have to satisfy [`ResidualSlot`] / [`ResidualRet`] before the
/// address can be taken. The bounds sit on the helper's *parameter* rather
/// than on a trait's self type on purpose: a bound of the form
/// `impl<A: ResidualSlot, R> Trait for fn(A) -> R` does not match a signature
/// carrying a lifetime, such as `fn(&PyFrame) -> i64`, and fails with
/// "implementation is not general enough". In parameter position the fn item
/// coerces and the lifetime is inferred.
///
/// The digit is the arity. `p*` publishes a single path, `pa*` publishes the
/// module-qualified path and the crate-root alias. `up*` is `unsafe fn`,
/// `cp*` is `extern "C" fn`. wasm32 publishes a word shim whose wasm type is
/// the descr FUNC; native publishes the raw address.
macro_rules! publish_helpers {
    (
        $p:ident $pa:ident $up:ident $upa:ident $cp:ident $cpa:ident
        $rust_addr:ident $unsafe_addr:ident $extern_addr:ident
        $(, $A:ident)*
    ) => {
        // Every arity gets all six publishers; each call site uses one.
        // `allow`, not `expect`: each expansion is linted on its own, and
        // the arities whose publisher is called would leave an `expect`
        // unfulfilled.
        #[inline]
        #[allow(dead_code)]
        fn $p<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            full_path: &'static str,
            item: F,
            proof: fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, full_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            push_raw_fnaddr(entries, full_path, word_publish::$rust_addr(item, proof));
        }

        #[inline]
        #[allow(dead_code)]
        fn $pa<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            module_path: &'static str,
            root_path: &'static str,
            item: F,
            proof: fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, module_path, proof as *const ());
                push_raw_fnaddr(entries, root_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            {
                let addr = word_publish::$rust_addr(item, proof);
                push_raw_fnaddr(entries, module_path, addr);
                push_raw_fnaddr(entries, root_path, addr);
            }
        }

        #[inline]
        #[allow(dead_code)]
        fn $up<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            full_path: &'static str,
            item: F,
            proof: unsafe fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, full_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            push_raw_fnaddr(entries, full_path, word_publish::$unsafe_addr(item, proof));
        }

        #[inline]
        #[allow(dead_code)]
        fn $upa<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            module_path: &'static str,
            root_path: &'static str,
            item: F,
            proof: unsafe fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, module_path, proof as *const ());
                push_raw_fnaddr(entries, root_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            {
                let addr = word_publish::$unsafe_addr(item, proof);
                push_raw_fnaddr(entries, module_path, addr);
                push_raw_fnaddr(entries, root_path, addr);
            }
        }

        #[inline]
        #[allow(dead_code)]
        fn $cp<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            full_path: &'static str,
            item: F,
            proof: extern "C" fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, full_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            push_raw_fnaddr(entries, full_path, word_publish::$extern_addr(item, proof));
        }

        #[inline]
        #[allow(dead_code)]
        fn $cpa<F, $($A: ResidualSlot + WasmWord,)* R: ResidualRet + WasmWord>(
            entries: &mut Vec<(&'static str, i64)>,
            module_path: &'static str,
            root_path: &'static str,
            item: F,
            proof: extern "C" fn($($A),*) -> R,
        ) where
            F: Fn($($A),*) -> R + Copy,
        {
            #[cfg(not(target_arch = "wasm32"))]
            {
                let _ = item;
                push_raw_fnaddr(entries, module_path, proof as *const ());
                push_raw_fnaddr(entries, root_path, proof as *const ());
            }
            #[cfg(target_arch = "wasm32")]
            {
                let addr = word_publish::$extern_addr(item, proof);
                push_raw_fnaddr(entries, module_path, addr);
                push_raw_fnaddr(entries, root_path, addr);
            }
        }
    };
}

publish_helpers!(publish_p0 publish_pa0 publish_up0 publish_upa0 publish_cp0 publish_cpa0 rust_addr0 unsafe_addr0 extern_addr0);
publish_helpers!(publish_p1 publish_pa1 publish_up1 publish_upa1 publish_cp1 publish_cpa1 rust_addr1 unsafe_addr1 extern_addr1, A1);
publish_helpers!(publish_p2 publish_pa2 publish_up2 publish_upa2 publish_cp2 publish_cpa2 rust_addr2 unsafe_addr2 extern_addr2, A1, A2);
publish_helpers!(publish_p3 publish_pa3 publish_up3 publish_upa3 publish_cp3 publish_cpa3 rust_addr3 unsafe_addr3 extern_addr3, A1, A2, A3);
publish_helpers!(publish_p4 publish_pa4 publish_up4 publish_upa4 publish_cp4 publish_cpa4 rust_addr4 unsafe_addr4 extern_addr4, A1, A2, A3, A4);
publish_helpers!(publish_p5 publish_pa5 publish_up5 publish_upa5 publish_cp5 publish_cpa5 rust_addr5 unsafe_addr5 extern_addr5, A1, A2, A3, A4, A5);
publish_helpers!(publish_p6 publish_pa6 publish_up6 publish_upa6 publish_cp6 publish_cpa6 rust_addr6 unsafe_addr6 extern_addr6, A1, A2, A3, A4, A5, A6);
publish_helpers!(publish_p7 publish_pa7 publish_up7 publish_upa7 publish_cp7 publish_cpa7 rust_addr7 unsafe_addr7 extern_addr7, A1, A2, A3, A4, A5, A6, A7);
publish_helpers!(publish_p8 publish_pa8 publish_up8 publish_upa8 publish_cp8 publish_cpa8 rust_addr8 unsafe_addr8 extern_addr8, A1, A2, A3, A4, A5, A6, A7, A8);

macro_rules! p0 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_p0($e, $p, $f, $f);
    };
}
macro_rules! pa0 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_pa0($e, $m, $r, $f, $f);
    };
}
macro_rules! cp0 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_cp0($e, $p, || $f(), $f);
    };
}
macro_rules! cpa0 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa0($e, $m, $r, || $f(), $f);
    };
}
macro_rules! p1 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_p1($e, $p, $f, $f);
    };
    ($e:expr, $p:expr, $f:expr $(,)?) => {
        publish_p1($e, $p, |a0| $f(a0), $f);
    };
}
macro_rules! pa1 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_pa1($e, $m, $r, $f, $f);
    };
}
macro_rules! upa1 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_upa1($e, $m, $r, |a0| unsafe { $f(a0) }, $f);
    };
}
macro_rules! up1 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_up1($e, $p, |a0| unsafe { $f(a0) }, $f);
    };
}
macro_rules! cp1 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_cp1($e, $p, |a0| $f(a0), $f);
    };
}
macro_rules! cpa1 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa1($e, $m, $r, |a0| $f(a0), $f);
    };
}
macro_rules! p2 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_p2($e, $p, $f, $f);
    };
    ($e:expr, $p:expr, $f:expr $(,)?) => {
        publish_p2($e, $p, |a0, a1| $f(a0, a1), $f);
    };
}
macro_rules! pa2 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_pa2($e, $m, $r, $f, $f);
    };
}
macro_rules! up2 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_up2($e, $p, |a0, a1| unsafe { $f(a0, a1) }, $f);
    };
}
macro_rules! upa2 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_upa2($e, $m, $r, |a0, a1| unsafe { $f(a0, a1) }, $f);
    };
}
macro_rules! cp2 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_cp2($e, $p, |a0, a1| $f(a0, a1), $f);
    };
}
macro_rules! cpa2 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa2($e, $m, $r, |a0, a1| $f(a0, a1), $f);
    };
}
macro_rules! p3 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_p3($e, $p, $f, $f);
    };
    ($e:expr, $p:expr, $f:expr $(,)?) => {
        publish_p3($e, $p, |a0, a1, a2| $f(a0, a1, a2), $f);
    };
}
macro_rules! pa3 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_pa3($e, $m, $r, $f, $f);
    };
}
macro_rules! up3 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_up3($e, $p, |a0, a1, a2| unsafe { $f(a0, a1, a2) }, $f);
    };
}
macro_rules! upa3 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_upa3($e, $m, $r, |a0, a1, a2| unsafe { $f(a0, a1, a2) }, $f);
    };
}
macro_rules! cp3 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_cp3($e, $p, |a0, a1, a2| $f(a0, a1, a2), $f);
    };
}
macro_rules! cpa3 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa3($e, $m, $r, |a0, a1, a2| $f(a0, a1, a2), $f);
    };
}
macro_rules! pa4 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_pa4($e, $m, $r, $f, $f);
    };
}
macro_rules! upa4 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_upa4(
            $e,
            $m,
            $r,
            |a0, a1, a2, a3| unsafe { $f(a0, a1, a2, a3) },
            $f,
        );
    };
}
macro_rules! cp4 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_cp4($e, $p, |a0, a1, a2, a3| $f(a0, a1, a2, a3), $f);
    };
}
macro_rules! cpa4 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa4($e, $m, $r, |a0, a1, a2, a3| $f(a0, a1, a2, a3), $f);
    };
}
macro_rules! p5 {
    ($e:expr, $p:expr, $f:path $(,)?) => {
        publish_p5($e, $p, $f, $f);
    };
    ($e:expr, $p:expr, $f:expr $(,)?) => {
        publish_p5($e, $p, |a0, a1, a2, a3, a4| $f(a0, a1, a2, a3, a4), $f);
    };
}
macro_rules! cpa5 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa5($e, $m, $r, |a0, a1, a2, a3, a4| $f(a0, a1, a2, a3, a4), $f);
    };
}
macro_rules! cpa7 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa7(
            $e,
            $m,
            $r,
            |a0, a1, a2, a3, a4, a5, a6| $f(a0, a1, a2, a3, a4, a5, a6),
            $f,
        );
    };
}
macro_rules! cpa8 {
    ($e:expr, $m:expr, $r:expr, $f:path $(,)?) => {
        publish_cpa8(
            $e,
            $m,
            $r,
            |a0, a1, a2, a3, a4, a5, a6, a7| $f(a0, a1, a2, a3, a4, a5, a6, a7),
            $f,
        );
    };
}

fn interned_residual_inst_path(template: &str, type_names: &[&str]) -> &'static str {
    intern_fnaddr_path(format!(
        "{template}{}",
        majit_ir::helper_fnaddr::residual_inst_suffix(type_names)
    ))
}

/// Generic-monomorph publishers. The fn item is ZST, so wasm32 `publish_pN`
/// can build the descr-word shim from it; a `fn(...)` pointer parameter
/// would be pointer-sized and fail `word_publish`'s ZST assert.
macro_rules! p1_inst {
    ($e:expr, $template:expr, $f:path, $types:expr $(,)?) => {
        p1!($e, interned_residual_inst_path($template, $types), $f);
    };
}
macro_rules! p2_inst {
    ($e:expr, $template:expr, $f:path, $types:expr $(,)?) => {
        p2!($e, interned_residual_inst_path($template, $types), $f);
    };
}
macro_rules! p3_inst {
    ($e:expr, $template:expr, $f:path, $types:expr $(,)?) => {
        p3!($e, interned_residual_inst_path($template, $types), $f);
    };
}
macro_rules! up4_inst {
    ($e:expr, $template:expr, $f:path, $types:expr $(,)?) => {
        publish_up4(
            $e,
            interned_residual_inst_path($template, $types),
            |a0, a1, a2, a3| unsafe { $f(a0, a1, a2, a3) },
            $f,
        );
    };
}
macro_rules! p5_inst {
    ($e:expr, $template:expr, $f:path, $types:expr $(,)?) => {
        p5!($e, interned_residual_inst_path($template, $types), $f);
    };
}
macro_rules! cpa3_inst {
    ($e:expr, $template:expr, $alias:expr, $f:path, $types:expr $(,)?) => {
        cpa3!(
            $e,
            interned_residual_inst_path($template, $types),
            interned_residual_inst_path($alias, $types),
            $f,
        );
    };
}

/// Publish an address whose signature the residual-call ABI **cannot**
/// express.
///
/// Every caller is a known defect kept only because unpublishing changes what
/// the codewriter emits and that needs its own measurement. Each site states
/// which part of the signature is unrepresentable. Do not add callers: use the
/// checked publishers above, and if a helper does not fit, change the helper.
///
/// What "cannot express" costs differs by which half of the signature is
/// unrepresentable. An unrepresentable result that still fits in two
/// registers (16 bytes, e.g. `Option<*mut T>`) reads one register: the
/// function answers `1` for `Some(p)` and `0` for `None` — never `p`, a
/// wrong pointer that passes a null check rather than a crash. A result
/// larger than 16 bytes returns through `sret`: the callee writes through a
/// hidden pointer the residual stub never passed, so the store lands on
/// whatever is in `x8` / `rdi`. An unrepresentable parameter is worse. The
/// executor writes one word per `arg_types()` entry, so the second half of a
/// fat pointer is whatever the caller happened to leave in that register,
/// and a callee that reads it as a length dereferences an address nothing
/// chose. Publish those through [`push_abi_unsound_argument_fnaddr`] instead,
/// which names them for [`is_abi_unsound_argument_residual`].
///
/// The address is collected as it is published, so
/// [`is_abi_unsound_result_residual`] answers from the same site that states
/// the reason. A second list keyed by name would be a copy of this
/// classification that nothing keeps in step with it.
fn push_abi_unsound_fnaddr(
    entries: &mut Vec<(&'static str, i64)>,
    abi_unsound_results: &mut Vec<i64>,
    full_path: &'static str,
    fnptr: *const (),
) {
    abi_unsound_results.push(fnptr as i64);
    push_raw_fnaddr(entries, full_path, fnptr);
}

/// Alias-pair form of [`push_abi_unsound_fnaddr`].
fn push_abi_unsound_alias_pair(
    entries: &mut Vec<(&'static str, i64)>,
    abi_unsound_results: &mut Vec<i64>,
    module_path: &'static str,
    root_path: &'static str,
    fnptr: *const (),
) {
    abi_unsound_results.push(fnptr as i64);
    push_raw_fnaddr(entries, module_path, fnptr);
    push_raw_fnaddr(entries, root_path, fnptr);
}

/// Argument half of [`push_abi_unsound_fnaddr`]: the part of the signature the
/// residual ABI cannot express is a parameter rather than the result.
///
/// The address is collected as it is published, so
/// [`is_abi_unsound_argument_residual`] answers from the same site that states
/// the reason. A second list keyed by name would be a copy of this
/// classification that nothing keeps in step with it.
fn push_abi_unsound_argument_fnaddr(
    entries: &mut Vec<(&'static str, i64)>,
    abi_unsound_arguments: &mut Vec<i64>,
    full_path: &'static str,
    fnptr: *const (),
) {
    abi_unsound_arguments.push(fnptr as i64);
    push_raw_fnaddr(entries, full_path, fnptr);
}

/// Alias-pair form of [`push_abi_unsound_argument_fnaddr`].
fn push_abi_unsound_argument_alias_pair(
    entries: &mut Vec<(&'static str, i64)>,
    abi_unsound_arguments: &mut Vec<i64>,
    module_path: &'static str,
    root_path: &'static str,
    fnptr: *const (),
) {
    abi_unsound_arguments.push(fnptr as i64);
    push_raw_fnaddr(entries, module_path, fnptr);
    push_raw_fnaddr(entries, root_path, fnptr);
}

/// Append one `(path, address)` row, dropping a null address.
///
/// Every published address reaches this function through one of three kinds
/// of caller, and that list is the invariant worth keeping: the checked
/// publishers above (`p*` / `pa*` / `cp*` / `cpa*` / `up*` / `upa*`), which
/// read the signature; [`push_word_accessor_alias_pair`], whose address was
/// checked by `runtime_ops`'s `word_fn_addr!` before the arity lookup erased
/// it; and the `push_abi_unsound_*` hatches, which name the part of the
/// signature the residual ABI cannot express. A new caller belongs in the
/// first group — a raw call here publishes an address nothing checked, and a
/// mismatch surfaces as a wrong register count at trace-time call, not as a
/// build error.
fn push_raw_fnaddr(
    entries: &mut Vec<(&'static str, i64)>,
    full_path: &'static str,
    fnptr: *const (),
) {
    let fnaddr = fnptr as usize as i64;
    if fnaddr != 0 {
        entries.push((full_path, fnaddr));
    }
}

/// Publish a `MapdictMixinAccess` slot function at its own address.
///
/// `CallControl.get_jitcode` stamps `JitCode.fnaddr` from this word
/// (`getfunctionptr`). The walker `bytecode_for_address` looks up the
/// Const funcbox, which is the vtable slot. A residual-ABI trampoline
/// would be a different address and miss.
fn push_fnptr_field_fnaddr(
    entries: &mut Vec<(&'static str, i64)>,
    path: &'static str,
    addr: usize,
) {
    push_raw_fnaddr(entries, path, addr as *const ());
}

/// Alias-pair form for an address a `runtime_ops` arity-to-address accessor
/// already checked.
///
/// The accessor selects the helper by a runtime count, so it must erase the
/// signature before returning, and by the time the address arrives here there
/// is nothing left for [`ResidualSlot`] / [`ResidualRet`] to read. The check
/// is not skipped, only moved: each accessor takes its address through
/// `runtime_ops`'s `word_fn_addr!`, which passes the fn item through an
/// `extern "C" fn(A1, ..) -> R` bounded by the same two traits first. Publishing through this helper
/// asserts that the address came from such an accessor; anything else uses
/// the checked publishers above.
fn push_word_accessor_alias_pair(
    entries: &mut Vec<(&'static str, i64)>,
    module_path: &'static str,
    root_path: &'static str,
    fnptr: *const (),
) {
    push_raw_fnaddr(entries, module_path, fnptr);
    push_raw_fnaddr(entries, root_path, fnptr);
}

const CALLABLE_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_0",
        "pyre_interpreter::jit_call_callable_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_1",
        "pyre_interpreter::jit_call_callable_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_2",
        "pyre_interpreter::jit_call_callable_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_3",
        "pyre_interpreter::jit_call_callable_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_4",
        "pyre_interpreter::jit_call_callable_4",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_5",
        "pyre_interpreter::jit_call_callable_5",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_6",
        "pyre_interpreter::jit_call_callable_6",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_7",
        "pyre_interpreter::jit_call_callable_7",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_callable_8",
        "pyre_interpreter::jit_call_callable_8",
    ),
];

const KNOWN_BUILTIN_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_0",
        "pyre_interpreter::jit_call_known_builtin_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_1",
        "pyre_interpreter::jit_call_known_builtin_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_2",
        "pyre_interpreter::jit_call_known_builtin_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_3",
        "pyre_interpreter::jit_call_known_builtin_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_4",
        "pyre_interpreter::jit_call_known_builtin_4",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_5",
        "pyre_interpreter::jit_call_known_builtin_5",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_6",
        "pyre_interpreter::jit_call_known_builtin_6",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_7",
        "pyre_interpreter::jit_call_known_builtin_7",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_builtin_8",
        "pyre_interpreter::jit_call_known_builtin_8",
    ),
];

const KNOWN_FUNCTION_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_0",
        "pyre_interpreter::jit_call_known_function_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_1",
        "pyre_interpreter::jit_call_known_function_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_2",
        "pyre_interpreter::jit_call_known_function_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_3",
        "pyre_interpreter::jit_call_known_function_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_4",
        "pyre_interpreter::jit_call_known_function_4",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_5",
        "pyre_interpreter::jit_call_known_function_5",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_6",
        "pyre_interpreter::jit_call_known_function_6",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_7",
        "pyre_interpreter::jit_call_known_function_7",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_call_known_function_8",
        "pyre_interpreter::jit_call_known_function_8",
    ),
];

const LIST_BUILD_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_build_list_0",
        "pyre_interpreter::jit_build_list_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_1",
        "pyre_interpreter::jit_build_list_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_2",
        "pyre_interpreter::jit_build_list_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_3",
        "pyre_interpreter::jit_build_list_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_4",
        "pyre_interpreter::jit_build_list_4",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_5",
        "pyre_interpreter::jit_build_list_5",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_6",
        "pyre_interpreter::jit_build_list_6",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_7",
        "pyre_interpreter::jit_build_list_7",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_list_8",
        "pyre_interpreter::jit_build_list_8",
    ),
];

const TUPLE_BUILD_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_0",
        "pyre_interpreter::jit_build_tuple_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_1",
        "pyre_interpreter::jit_build_tuple_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_2",
        "pyre_interpreter::jit_build_tuple_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_3",
        "pyre_interpreter::jit_build_tuple_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_4",
        "pyre_interpreter::jit_build_tuple_4",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_5",
        "pyre_interpreter::jit_build_tuple_5",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_6",
        "pyre_interpreter::jit_build_tuple_6",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_7",
        "pyre_interpreter::jit_build_tuple_7",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_tuple_8",
        "pyre_interpreter::jit_build_tuple_8",
    ),
];

const MAP_BUILD_HELPER_PATHS: &[(&str, &str)] = &[
    (
        "pyre_interpreter::runtime_ops::jit_build_map_0",
        "pyre_interpreter::jit_build_map_0",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_map_1",
        "pyre_interpreter::jit_build_map_1",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_map_2",
        "pyre_interpreter::jit_build_map_2",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_map_3",
        "pyre_interpreter::jit_build_map_3",
    ),
    (
        "pyre_interpreter::runtime_ops::jit_build_map_4",
        "pyre_interpreter::jit_build_map_4",
    ),
];

/// Returns `true` when `addr` is the runtime address of a `PyFrame`
/// operand-stack accessor (`pop` / `push` / `peek` / `peek_at`).
///
/// The full-body-walk tracer concretely executes plain residual calls during
/// tracing to fold their results, but a residual targeting one of these
/// accessors reads or mutates the live frame's operand stack — which during a
/// walk is empty, because the walk tracks operand values symbolically in its
/// register banks rather than on the real frame.  Executing one underflows
/// (`pop` asserts `valuestackdepth > stack_base()`).  The walker uses this
/// predicate to leave such a residual symbolic so it runs at runtime against a
/// frame whose operand stack is populated.
///
/// The accessors are `#[inline]`, so a fresh `PyFrame::pop as *const ()` is
/// not address-stable across call sites — it can resolve to a distinct
/// out-of-line copy than the one the codewriter baked into the JitCode
/// constant pool.  Match instead against the exact funcptrs the codewriter
/// bakes: the values [`jit_trace_fnaddrs`] records for the accessor paths,
/// computed through the very same coercion site (cached once, addresses are
/// process-stable).
///
/// Today only `PyFrame::pop` is registered in [`jit_trace_fnaddrs`] (the only
/// accessor a residual call currently reaches — `pop_value`'s sub-jitcode).
/// The `push` / `peek` / `peek_at` arms below are dormant defensive guards:
/// their paths never appear in the registry, so they never match.  They
/// activate (still as a SAFE leave-symbolic decline) only if those accessors
/// are later registered; an unregistered helper is already declined upstream
/// by the funcptr-hash gate, so registering them is unnecessary for soundness.
pub fn is_pyframe_operand_stack_accessor(addr: usize) -> bool {
    use std::sync::OnceLock;
    static ACCESSOR_ADDRS: OnceLock<Vec<i64>> = OnceLock::new();
    let addrs = ACCESSOR_ADDRS.get_or_init(|| {
        jit_trace_fnaddr_rows()
            .iter()
            .filter(|(path, _)| {
                path.ends_with("::PyFrame::pop")
                    || path.ends_with("::PyFrame::push")
                    || path.ends_with("::PyFrame::peek")
                    || path.ends_with("::PyFrame::peek_at")
            })
            .map(|(_, fnaddr)| *fnaddr)
            .collect()
    });
    addrs.contains(&(addr as i64))
}

/// True when `addr` is the list write barrier's residual fnaddr, in either the
/// bare [`pyre_object::list_write_barrier`] spelling or the
/// `prepare_list_ref_store` wrapper the Object-strategy store goes through
/// (the wrapper only adds the `push_roots` bracket that keeps the stored value
/// addressable across the barrier's safepoint — the same bookkeeping, so the
/// same exemption).
///
/// The #171 object-append fold descends `w_list_append`; its Object-strategy
/// arm stores a GC ref and runs `list_write_barrier(obj)`
/// (`pyre_object::listobject:::869`/`:872`), which residualizes (registered in
/// [`jit_trace_fnaddrs`]) because it is `#[dont_look_inside]`. The barrier is
/// pure GC bookkeeping — `try_gc_write_barrier` adds `obj` to the remembered
/// set — and is idempotent: re-running it on a body replay only re-adds `obj`,
/// never doubling any user-visible state. It is therefore not a "body effect"
/// in the FBW replay sense, and the full-body walker uses this predicate to
/// keep it out of the in-flight-FOR_ITER body-effect accounting.
///
/// This matches RPython, where the write barrier is not a metatracing
/// operation at all: `COND_CALL_GC_WB` is in the "never executed by pyjitpl"
/// set (`rpython/jit/metainterp/executor.py:446`), is neither can-raise nor a
/// call (`resoperation.py:1124-1125`, outside those ranges), and is inserted
/// only by the backend GC rewrite pass after optimization
/// (`backend/llsupport/rewrite.py`). pyre has no separate backend rewrite
/// pass, so the barrier surfaces as a residual during the walk; exempting it
/// from the FBW body-effect gate restores the parity RPython gets for free.
///
/// Matches the registered fnaddr (not `list_write_barrier as *const ()`) for
/// the same address-stability reason as [`is_pyframe_operand_stack_accessor`]:
/// the codewriter bakes the [`jit_trace_fnaddrs`] value into the JitCode
/// constant pool.
pub fn is_list_write_barrier(addr: usize) -> bool {
    use std::sync::OnceLock;
    static BARRIER_ADDRS: OnceLock<Vec<i64>> = OnceLock::new();
    let addrs = BARRIER_ADDRS.get_or_init(|| {
        jit_trace_fnaddr_rows()
            .iter()
            .filter(|(path, _)| {
                path.ends_with("::listobject::list_write_barrier")
                    || *path == "pyre_object::list_write_barrier"
                    || path.ends_with("::listobject::prepare_list_ref_store")
                    || *path == "pyre_object::prepare_list_ref_store"
                    || path.ends_with("::listobject::current_gc_ref")
                    || *path == "pyre_object::current_gc_ref"
                    || path.ends_with("::gc_hook::try_gc_write_barrier")
                    || path.ends_with("::gc_hook::try_gc_write_barrier_managed")
            })
            .map(|(_, fnaddr)| *fnaddr)
            .collect()
    });
    addrs.contains(&(addr as i64))
}

/// Void-returning bookkeeping residuals whose re-execution reaches the same
/// state, the [`is_list_write_barrier`] category for helpers that are not GC
/// barriers.
///
/// The FBW effect accounting proxies "writes live heap" by a `Void` result
/// type, because a void residual has no value for the walk to carry and is
/// therefore usually a store. For `stack_check`, the proxy is wrong:
///
/// `stack_check` only READS — the recursion depth counter and the stack
/// bounds — and raises on overflow; the counter is bumped around calls, not
/// here. Its slow path revises a cached stack bound, which recomputes to
/// the same answer.
///
/// It leaves nothing for a replay to double, so counting it keeps a
/// walk that met only this helper from taking any of the no-replay walk-end roads —
/// the abort then falls back to the legacy entry replay, which re-applies
/// whatever the walk really did commit.
///
/// This is deliberately NOT an `#[elidable]` annotation: elidability licenses
/// the optimizer to FOLD the call away, and `stack_check` must actually run to
/// raise `RecursionError`.  Re-runnability and foldability are different
/// questions, and only the former is asked here.
///
/// `may_ignore_finalizer` sets a hint on the object's finalizer
/// (`rgc.may_ignore_finalizer`); setting it again changes nothing.
///
/// Matches the registered fnaddr for the same address-stability reason as
/// [`is_list_write_barrier`].
pub fn is_rerunnable_bookkeeping_residual(addr: usize) -> bool {
    use std::sync::OnceLock;
    static RERUNNABLE_ADDRS: OnceLock<Vec<i64>> = OnceLock::new();
    let addrs = RERUNNABLE_ADDRS.get_or_init(|| {
        jit_trace_fnaddr_rows()
            .iter()
            .filter(|(path, _)| {
                path.ends_with("::stack_check::stack_check")
                    || path.ends_with("::executioncontext::may_ignore_finalizer")
            })
            .map(|(_, fnaddr)| *fnaddr)
            .collect()
    });
    addrs.contains(&(addr as i64))
}

/// True when `addr` is an object-lock acquire ([`pyre_object::objlock`]).
///
/// It returns with the lock held, and only the code that follows it in the
/// caller releases the lock. That includes the helpers around the acquire that
/// hand its word or guard on: one of them is a residual call of its own when
/// the policy does not look inside it (`instance_lock` has a loop). Matches the
/// registered fnaddr for the same address-stability reason as
/// [`is_list_write_barrier`].
pub fn is_object_lock_acquire_residual(addr: usize) -> bool {
    use std::sync::OnceLock;
    /// Named otherwise than `*_lock_acquire`, and return with the lock held.
    const OBJECT_LOCK_HOLDERS: &[&str] = &[
        "class_stripe_acquire",
        "lock_class_stripe",
        "instance_lock",
        "code_cache_lock",
        "function_attr_lock",
        "action_flag_lock",
        "bytesio_lock",
        "w_list_lock",
        "w_set_lock",
        "w_cell_lock",
        "w_descr_dict_lock",
        "w_exception_dict_lock",
        "w_identity_dict_lock",
    ];
    static ACQUIRE_ADDRS: OnceLock<Vec<i64>> = OnceLock::new();
    let addrs = ACQUIRE_ADDRS.get_or_init(|| {
        jit_trace_fnaddr_rows()
            .iter()
            .filter(|(path, _)| {
                path.ends_with("_lock_acquire")
                    || path
                        .rsplit("::")
                        .next()
                        .is_some_and(|name| OBJECT_LOCK_HOLDERS.contains(&name))
            })
            .map(|(_, fnaddr)| *fnaddr)
            .collect()
    });
    addrs.contains(&(addr as i64))
}

/// True when `addr` names a root-bracket helper a rewound descent may re-run.
///
/// The bracket reads the shadow stack and pushes to it; neither is a value any
/// later reader can disagree about, because slot indices are absolute and a
/// re-executed body re-pins from the top it finds.  What a rewind leaves behind
/// is slots above the save point, which is retention and not a wrong answer.
///
/// This is [`is_rerunnable_bookkeeping_residual`]'s question for the
/// root bracket: `dont_look_inside` (`rlib/jit.py dont_look_inside`)
/// residualises the call without making it `elidable`.  The walk's
/// `provably_side_effect_free` and the descent scan both ask it.
pub fn is_rewindable_root_bracket_residual(addr: usize) -> bool {
    use std::sync::OnceLock;
    static ADDRS: OnceLock<Vec<i64>> = OnceLock::new();
    let addrs = ADDRS.get_or_init(|| {
        jit_trace_fnaddr_rows()
            .iter()
            .filter(|(path, _)| {
                path.ends_with("::RootScope::pin_root")
                    || path.ends_with("::RootScope::pin_roots")
                    || path.ends_with("::RootScope::publish")
                    || path.ends_with("::RootScope::normalize")
                    || path.ends_with("::RootScope::set")
                    || path.ends_with("::RootScope::get")
                    || path.ends_with("::RootScope::base")
                    || path.ends_with("::root_scope_pin_root_jit_abi")
                    || path.ends_with("::root_scope_pin_roots_jit_abi")
                    || path.ends_with("::root_scope_publish_jit_abi")
                    || path.ends_with("::root_scope_normalize_jit_abi")
                    || path.ends_with("::root_scope_normalize_moved_jit_abi")
                    || path.ends_with("::root_scope_set_jit_abi")
                    || path.ends_with("::root_scope_get_jit_abi")
                    || path.ends_with("::gc_roots::shadow_stack_cell")
                    || *path == "pyre_object::shadow_stack_cell"
                    || path.ends_with("::gc_roots::shadow_stack_cell_len")
                    || *path == "pyre_object::shadow_stack_cell_len"
                    || path.ends_with("::gc_roots::shadow_stack_cell_truncate")
                    || *path == "pyre_object::shadow_stack_cell_truncate"
                    || path.ends_with("::gc_roots::root_scope_close_word")
                    || *path == "pyre_object::root_scope_close_word"
                    || path.ends_with("::gc_roots::shadow_stack_len")
                    || *path == "pyre_object::shadow_stack_len"
                    || path.ends_with("::gc_roots::shadow_stack_get")
                    || *path == "pyre_object::shadow_stack_get"
                    || path.ends_with("::gc_roots::shadow_stack_set")
                    || *path == "pyre_object::shadow_stack_set"
                    || path.ends_with("::gc_roots::normalize_roots")
                    || *path == "pyre_object::normalize_roots"
                    || path.ends_with("::gc_roots::pin_root")
                    || *path == "pyre_object::pin_root"
                    || path.ends_with("::gc_roots::pin_roots")
                    || *path == "pyre_object::pin_roots"
                    || path.ends_with("::gc_roots::publish_roots")
                    || *path == "pyre_object::publish_roots"
                    || path.ends_with("::gc_roots::push_roots")
                    || *path == "pyre_object::push_roots"
            })
            .map(|(_, fnaddr)| *fnaddr)
            .collect()
    });
    addrs.contains(&(addr as i64))
}

/// [`is_rewindable_root_bracket_residual`] over the `i64` a funcbox constant
/// carries, which is how the descent scan holds an address.
pub fn is_rewindable_root_bracket_residual_i64(fnaddr: i64) -> bool {
    is_rewindable_root_bracket_residual(fnaddr as usize)
}

/// One rustc vtable of a trait impl that can be an ICT candidate.
///
/// `CallControl.graphs_from` / `CodeWriter.setup_indirectcalltargets`
/// already listed every dyn-call target graph. This table supplies the
/// vtable pointer of each known impl so the runtime ICT map can key the
/// slot the tracer loads (`jtransform.handle_getfield_typeptr` analog).
/// Methods are not listed: every `method_*` FieldDescr on the matching
/// `{vtable}` is bound.
pub struct DynImplVtable {
    pub impl_key: &'static str,
    pub trait_leaf: &'static str,
    pub vtable: *const (),
}

// Vtable addresses are process-lifetime rustc constants.
unsafe impl Sync for DynImplVtable {}
unsafe impl Send for DynImplVtable {}

/// Impl-only fat/vtable pointers. Not a method set.
///
/// Derived from [`pyre_object::lltype::PYRE_DYN_IMPL_VTABLES`], registered
/// at every `impl DictStrategy` / `impl SetStrategy`.
pub fn dyn_impl_vtables() -> &'static [DynImplVtable] {
    static TABLES: std::sync::OnceLock<Vec<DynImplVtable>> = std::sync::OnceLock::new();
    TABLES.get_or_init(|| {
        let mut tables = Vec::new();
        pyre_object::lltype::for_each_dyn_impl_vtable(|desc| {
            tables.push(DynImplVtable {
                impl_key: desc.impl_key,
                trait_leaf: desc.trait_leaf,
                vtable: (desc.vtable_fn)(),
            });
        });
        tables
    })
}

/// Whether `impl_path` names the same impl as `impl_key`.
///
/// Used by the ICT binder in `jitcode_runtime` when a residual path's
/// owner segment and the registered `impl_key` (`module_path!()::Ty`)
/// differ by a crate or module prefix. Vtable constants match by exact
/// `(impl_key, trait_leaf)` equality instead.
pub fn dyn_impl_key_matches(impl_path: &str, impl_key: &str) -> bool {
    let ends_with = |path: &str, leaf| path.strip_suffix(leaf).is_some_and(|p| p.ends_with("::"));
    impl_path == impl_key || ends_with(impl_path, impl_key) || ends_with(impl_key, impl_path)
}

/// Registered rustc vtable for `(impl_key, trait_leaf)`, if present.
/// `CallControl.getfunctionptr` / `bytecode_for_address` key on this pointer.
pub fn dyn_impl_vtable_for(impl_key: &str, trait_leaf: &str) -> Option<*const ()> {
    dyn_impl_vtables().iter().find_map(|entry| {
        (entry.trait_leaf == trait_leaf && dyn_impl_key_matches(impl_key, entry.impl_key))
            .then_some(entry.vtable)
    })
}

/// `Transformer.handle_residual_call` calls the native graph. Slice arguments
/// arrive as a GcArray word; the owned result is a native Vec header address.
extern "C" fn copy_object_slice_word(array: i64) -> i64 {
    use crate::jit_word_adapter::JitWordRet;
    let items = unsafe { crate::jit_word_adapter::gcarray_copy_items(array) };
    crate::argument::copy_object_slice(&items).into_reg()
}

/// Build-time equivalent of `#[jit_module]::__majit_helper_trace_fnaddrs()`.
///
/// The registry includes both the module-qualified path produced by the
/// source analyzer (`runtime_ops::foo`) and the crate-root re-export path
/// (`foo`) that pyre's runtime helper code often calls directly.
pub fn jit_trace_fnaddrs() -> Vec<(&'static str, i64)> {
    jit_trace_fnaddr_rows().to_vec()
}

/// Borrowed view of [`jit_trace_fnaddrs`]: the same rows, no clone.
pub fn jit_trace_fnaddr_rows() -> &'static [(&'static str, i64)] {
    jit_trace_fnaddr_tables().rows.as_slice()
}

/// Address published for `path`, last row when the table repeats a path
/// (`HashMap` collect last-wins).
pub fn jit_trace_fnaddr_by_path(path: &str) -> Option<i64> {
    jit_trace_fnaddr_tables().by_path.get(path).copied()
}

/// True for an address published through [`push_abi_unsound_argument_fnaddr`]:
/// a helper at least one of whose parameters is wider than the single machine
/// word a residual argument slot carries.
///
/// An inline sub-walk consults this before executing such a residual. The
/// walk's recorded trace is committed and compiled, and the executor supplies
/// one word per `arg_types()` entry, so running the helper reads a register
/// the model never wrote; declining the descent leaves the call to the
/// interpreter, which passes the argument whole.
pub fn is_abi_unsound_argument_residual(addr: usize) -> bool {
    jit_trace_fnaddr_tables()
        .abi_unsound_arguments
        .contains(&(addr as i64))
}

/// Rows a later crate generates from the translator's symbolic targets
/// (`getfunctionptr(graph)` for a graph whose function had no published
/// address). Installed once, before the first `jit_trace_fnaddrs` call.
/// `OnceLock` mirrors `OPTIONAL_MODULE_HOOKS` (`importing.rs`).
/// Each row is `(path, word-ABI entry, function)`.
static GENERATED_FNADDR_ROWS: std::sync::OnceLock<fn() -> Vec<(&'static str, i64, i64)>> =
    std::sync::OnceLock::new();

/// True for an address published through [`push_abi_unsound_fnaddr`]: a helper
/// whose result is wider than the single machine word a residual result slot
/// carries (`Option<*mut T>`, `Result<*mut T, E>`, a one-byte enum classified
/// as `Type::Ref`).
///
/// An inline sub-walk consults this before executing such a residual. The
/// executor reads one result register, so running the helper returns the
/// discriminant (`1` for `Some(p)`) rather than `p`; declining the descent
/// leaves the call to the interpreter, which receives the result whole.
pub fn is_abi_unsound_result_residual(addr: usize) -> bool {
    jit_trace_fnaddr_tables()
        .abi_unsound_results
        .contains(&(addr as i64))
}

/// [`build_jit_trace_fnaddrs`], built once per process.  Every input is fixed
/// before `main` runs: function addresses, the macro registry (linked, or
/// filled from constructors on wasm32), the optional-module hooks, which
/// `pyre-module` installs from its own constructor, and the generated
/// fnaddr rows, which `pyre-jit-trace` installs from its own constructor.
struct JitTraceFnaddrTables {
    rows: Vec<(&'static str, i64)>,
    abi_unsound_arguments: Vec<i64>,
    abi_unsound_results: Vec<i64>,
    /// Path → address, last row wins (`HashMap` collect last-wins).
    by_path: FnaddrPathIndex,
}

type FnaddrPathIndex = std::collections::HashMap<&'static str, i64, rustc_hash::FxBuildHasher>;

static JIT_TRACE_FNADDR_TABLES: std::sync::OnceLock<JitTraceFnaddrTables> =
    std::sync::OnceLock::new();

pub fn set_generated_fnaddr_rows(rows: fn() -> Vec<(&'static str, i64, i64)>) {
    assert!(
        JIT_TRACE_FNADDR_TABLES.get().is_none(),
        "set_generated_fnaddr_rows: jit_trace_fnaddrs already built; a late install would leave every predicate blind to the rows",
    );
    let _ = GENERATED_FNADDR_ROWS.set(rows);
}

fn jit_trace_fnaddr_tables() -> &'static JitTraceFnaddrTables {
    JIT_TRACE_FNADDR_TABLES.get_or_init(build_jit_trace_fnaddrs)
}

/// Runtime word of `lltype.cast_ptr_to_int`: the residual carries a GCREF.
fn residual_cast_ptr_to_int(ptr: *const u8) -> i64 {
    ptr as i64
}

/// Runtime word of `lltype.cast_int_to_ptr`: the residual returns a GCREF.
fn residual_cast_int_to_ptr(value: i64) -> *const u8 {
    value as *const u8
}

/// Word-ABI wrapper for `classify_callable`: Result lowering already
/// advertises `(r) -> i`, so the residual/inline call must return the
/// `CallableKind` discriminant and publish `PyError` on `BH_LAST_EXC_VALUE`.
fn jit_classify_callable(callable: pyre_object::PyObjectRef) -> i64 {
    match crate::runtime_ops::classify_callable(callable) {
        Ok(crate::runtime_ops::CallableKind::Builtin) => 0,
        Ok(crate::runtime_ops::CallableKind::User) => 1,
        Err(error) => crate::runtime_ops::jit_publish_residual_error(error),
    }
}

/// `pyopcode.py _load_global_failed` raises. The residual ABI cannot return
/// `PyError` by value; publish the exception object and answer the void-word.
fn jit_load_global_failed(w_varname: pyre_object::PyObjectRef) -> i64 {
    crate::runtime_ops::jit_publish_residual_error(crate::eval::load_global_failed(w_varname))
}

/// `getitem_list` is `(r, r) -> r` once `PyResult` is erased.
unsafe fn jit_getitem_list(
    obj: pyre_object::PyObjectRef,
    index: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    match crate::baseobjspace::getitem_list(obj, index) {
        Ok(value) => value,
        Err(error) => {
            crate::runtime_ops::jit_publish_residual_error(error);
            pyre_object::PY_NULL
        }
    }
}

/// `setitem_list` is `(r, r, r) -> r` once `PyResult` is erased. The
/// list fast path returns `w_none`; an error is `BH_LAST_EXC_VALUE`.
unsafe fn jit_setitem_list(
    obj: pyre_object::PyObjectRef,
    index: pyre_object::PyObjectRef,
    value: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    match crate::baseobjspace::setitem_list(obj, index, value) {
        Ok(value) => value,
        Err(error) => {
            crate::runtime_ops::jit_publish_residual_error(error);
            pyre_object::PY_NULL
        }
    }
}

/// The `_base_setslice` copies return nothing, as their calldescr says: wasm
/// calls the table entry directly only when both signatures agree. An error is
/// `BH_LAST_EXC_VALUE`.
macro_rules! jit_base_setslice {
    ($name:ident, $target:path) => {
        fn $name(
            obj: pyre_object::PyObjectRef,
            start: i64,
            step: i64,
            slicelength: i64,
            w_other: pyre_object::PyObjectRef,
        ) {
            if let Err(error) = $target(obj, start, step, slicelength, w_other) {
                crate::runtime_ops::jit_publish_residual_error(error);
            }
        }
    };
}

jit_base_setslice!(
    jit_integer_base_setslice,
    crate::baseobjspace::integer_base_setslice
);
jit_base_setslice!(
    jit_float_base_setslice,
    crate::baseobjspace::float_base_setslice
);
jit_base_setslice!(
    jit_int_or_float_base_setslice,
    crate::baseobjspace::int_or_float_base_setslice
);
jit_base_setslice!(
    jit_bytes_base_setslice,
    crate::baseobjspace::bytes_base_setslice
);
jit_base_setslice!(
    jit_ascii_base_setslice,
    crate::baseobjspace::ascii_base_setslice
);
jit_base_setslice!(
    jit_object_base_setslice,
    crate::baseobjspace::object_base_setslice
);

/// `getitem_tuple` is the same `(r, r) -> r` erasure as `getitem_list`.
unsafe fn jit_getitem_tuple(
    obj: pyre_object::PyObjectRef,
    index: pyre_object::PyObjectRef,
) -> pyre_object::PyObjectRef {
    match crate::baseobjspace::getitem_tuple(obj, index) {
        Ok(value) => value,
        Err(error) => {
            crate::runtime_ops::jit_publish_residual_error(error);
            pyre_object::PY_NULL
        }
    }
}

/// Residual of the `__majit_stringbuilder_new` marker, `rbuilder.py`
/// `ll_new(init_size)`, STR item size 1; the caller passes `INIT_SIZE`
/// when the source gives no size.
fn jit_stringbuilder_new(init_size: i64) -> i64 {
    pyre_object::rbuilder::rbuilder_runtime::ll_new(init_size, 1)
}

/// Residual of the front `__majit_stringbuilder_append` marker
/// (`AbstractStringBuilderRepr.rtype_method_append`). Two GCREF words:
/// the builder and the STR piece. `ll_append_res0` is the bound leaf
/// `jtransform` retargets the marker onto; this name covers jitcode that
/// still spells the marker.
fn jit_stringbuilder_append(
    builder: pyre_object::PyObjectRef,
    piece: *mut pyre_object::unicodeobject::Utf8Str,
) {
    pyre_object::rbuilder::rbuilder_runtime::jit_ll_append_res0(builder, piece);
}

fn fnaddr_path_index(rows: &[(&'static str, i64)]) -> FnaddrPathIndex {
    let mut by_path = FnaddrPathIndex::with_capacity_and_hasher(rows.len(), Default::default());
    for &(path, addr) in rows {
        by_path.insert(path, addr);
    }
    by_path
}

/// [`jit_trace_fnaddrs`] and the [`is_abi_unsound_argument_residual`] /
/// [`is_abi_unsound_result_residual`] sets, which the publication sites fill
/// in one pass.
fn build_jit_trace_fnaddrs() -> JitTraceFnaddrTables {
    let mut entries = Vec::new();
    let mut abi_unsound_arguments = Vec::new();
    let mut abi_unsound_results = Vec::new();

    // `is_method` is the other `LoadAttr` bit. A raw `-> bool` leaves the
    // upper result bits unspecified; widen like `bh_w_type_issubtype`.
    p1!(
        &mut entries,
        "bytecode::oparg::LoadAttr::is_method",
        load_attr_is_method_word,
    );
    p1!(
        &mut entries,
        "pyre_interpreter::runtime_ops::classify_callable",
        jit_classify_callable,
    );
    p1!(
        &mut entries,
        "pyre_interpreter::eval::load_global_failed",
        jit_load_global_failed,
    );
    up2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getitem_list",
        jit_getitem_list,
    );
    extern "C" fn getslice_locked_word(obj: i64, start: i64, stop: i64, step: i64) -> i64 {
        majit_ir::icf_identity!("jit_fnaddr::getslice_locked_word");
        unsafe {
            crate::baseobjspace::getslice_locked(obj as pyre_object::PyObjectRef, start, stop, step)
                as i64
        }
    }
    cp4!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getslice_locked",
        getslice_locked_word,
    );
    up2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getitem_tuple",
        jit_getitem_tuple,
    );
    up3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::setitem_list",
        jit_setitem_list,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::integer_base_setslice",
        jit_integer_base_setslice,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::float_base_setslice",
        jit_float_base_setslice,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::int_or_float_base_setslice",
        jit_int_or_float_base_setslice,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::bytes_base_setslice",
        jit_bytes_base_setslice,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::ascii_base_setslice",
        jit_ascii_base_setslice,
    );
    p5!(
        &mut entries,
        "pyre_interpreter::baseobjspace::object_base_setslice",
        jit_object_base_setslice,
    );
    p1!(
        &mut entries,
        "__majit_stringbuilder_new",
        jit_stringbuilder_new,
    );
    p2!(
        &mut entries,
        "__majit_stringbuilder_append",
        jit_stringbuilder_append,
    );
    pa1!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_current_object_address",
        "pyre_object::try_gc_current_object_address",
        pyre_object::gc_hook::try_gc_current_object_address,
    );

    // `code_pc_is_loop_header` is interpreter bytecode analysis, outside the
    // LLBC module set. `majit-translate` declares it through its annotator-only
    // `register_external` carrier; publish an address so a residual call never
    // falls back to a symbolic hash. The address is the word-ABI bridge above,
    // not the raw function, for the reason its doc gives.
    cpa2!(
        &mut entries,
        "pyre_interpreter::loop_headers::code_pc_is_loop_header",
        "pyre_interpreter::code_pc_is_loop_header",
        code_pc_is_loop_header_word,
    );
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::push",
        shadow_stack_push_word,
    );
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::get",
        shadow_stack_get_word,
    );
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::try_pop_to",
        shadow_stack_try_pop_to_word,
    );
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::pop_to",
        shadow_stack_pop_to_word,
    );
    // Portal prologue (`eval_loop_jit` / `gc_enter_roots_frame`).
    // `RUNTIME_RESIDUAL_EXTERNALS` residualizes these; `set_gc_interp` is
    // the first `ENTRY=start` residual, then `cache_root_stack_slot`.
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::cache_root_stack_slot",
        cache_root_stack_slot_word,
    );
    cp1!(
        &mut entries,
        "majit_gc::shadow_stack::slot_from_cached",
        slot_from_cached_word,
    );
    cp0!(
        &mut entries,
        "majit_gc::shadow_stack::shadow_stack_slot",
        shadow_stack_slot_word,
    );
    cp3!(
        &mut entries,
        "majit_gc::bh_probe_note_gc_store",
        bh_probe_note_gc_store_word,
    );
    // Residual `malloc_varsize` / `init_gc_object_immortal` leaves the
    // translator emits as `functionptr_with_external_name`. Publish the
    // word-compatible signatures so a jitcode that reaches one binds.
    pa2!(
        &mut entries,
        "majit_gc::header::alloc_varsize_with_gc_header",
        "alloc_varsize_with_gc_header",
        majit_gc::header::alloc_varsize_with_gc_header,
    );
    pa2!(
        &mut entries,
        "majit_gc::header::alloc_varsize_with_gc_header_zeroed",
        "alloc_varsize_with_gc_header_zeroed",
        majit_gc::header::alloc_varsize_with_gc_header_zeroed,
    );
    pa2!(
        &mut entries,
        "majit_gc::header::alloc_varsize_with_gc_header_immortal",
        "alloc_varsize_with_gc_header_immortal",
        majit_gc::header::alloc_varsize_with_gc_header_immortal,
    );
    pa2!(
        &mut entries,
        "majit_gc::header::alloc_varsize_with_gc_header_immortal_zeroed",
        "alloc_varsize_with_gc_header_immortal_zeroed",
        majit_gc::header::alloc_varsize_with_gc_header_immortal_zeroed,
    );
    upa2!(
        &mut entries,
        "majit_gc::header::dealloc_varsize_with_gc_header",
        "dealloc_varsize_with_gc_header",
        majit_gc::header::dealloc_varsize_with_gc_header,
    );

    // RPython annotator PBC parity for `BuiltinCode.func`: every generated
    // interp2app wrapper is a possible value of the indirect function-pointer
    // field.  `#[pyre_methods]` contributes these process-global descriptors
    // through the same link-time census used for pyre class descriptors.
    // The address is used for the jitcode lookup only — the gateway body is
    // descended, never residual-called. `Result<*mut PyObject, PyError>`
    // does not fit one residual slot.
    crate::gateway::for_each_builtin_wrapper_descriptor(|wrapper| {
        push_abi_unsound_fnaddr(
            &mut entries,
            &mut abi_unsound_results,
            wrapper.path,
            wrapper.func as *const (),
        );
    });
    crate::gateway::for_each_builtin_fastfunc_2_descriptor(|descr| {
        push_abi_unsound_fnaddr(
            &mut entries,
            &mut abi_unsound_results,
            descr.path,
            descr.func as *const (),
        );
    });

    // RPython `MetaInterpStaticData.bytecode_for_address` keys
    // `jitcode.fnaddr` = `getfunctionptr(graph)`. The heap
    // `BuiltinActivation.run` word is the raw `__run_*` FunDecl, so the
    // published address for that graph must be the same raw pointer —
    // otherwise the walker residual-calls a Result-returning fn. Harvest
    // / `CallPath::display_name` is crate-stripped; first-wins over
    // generated adapters needs that spelling as well as the wrap-style
    // `concat!(module_path!(), "::", stringify!(name))` full path.
    crate::gateway::for_each_builtin_activation_descriptor(|activation| {
        push_abi_unsound_fnaddr(
            &mut entries,
            &mut abi_unsound_results,
            activation.path,
            activation.run as *const (),
        );
        if let Some((_crate_seg, rest)) = activation.path.split_once("::") {
            push_raw_fnaddr(&mut entries, rest, activation.run as *const ());
        }
    });
    crate::typedef::for_each_getset_accessor_descriptor(|descr| {
        let addr = descr.accessor.as_ptr();
        push_abi_unsound_fnaddr(&mut entries, &mut abi_unsound_results, descr.path, addr);
        if let Some((_crate_seg, rest)) = descr.path.split_once("::") {
            push_raw_fnaddr(&mut entries, rest, addr);
        }
    });

    // `type_object()` accessors are `dont_look_inside` (`majit-translate`
    // `front::llbc_hints` stamps them: the JIT residualizes the `OnceLock` body
    // rather than lifting its unliftable `CELL` read), so each residual call
    // needs the accessor's runtime address.  Every accessor registers its
    // `(path, fn)` through `register_type_object_fnaddr!`; iterate that
    // registry instead of hand-listing ~46 module-qualified paths (which
    // mis-resolve inline-mod spellings and miss per-module `cfg` gates).  The
    // registry covers every target, because the stamp does: an accessor the
    // front residualizes but this loop never publishes leaves the residual
    // holding a symbolic fnaddr.  Register the crate-stripped alias too, so
    // either spelling of the residual `FunctionPath` resolves.  The descriptor
    // carries the accessor as a `fn() -> PyObjectRef` rather than an address,
    // so `p0` checks it the same way it checks a hand-written publication.
    #[cfg(not(target_arch = "wasm32"))]
    pyre_object::lltype::for_each_type_object_fnaddr(|path, func| {
        p0!(&mut entries, path, func);
        if let Some((_crate_seg, rest)) = path.split_once("::") {
            p0!(&mut entries, rest, func);
        }
    });
    // wasm32 registry stores `extern "C" fn() -> i64`
    // (`register_type_object_fnaddr!`). That pointer is already the descr word.
    #[cfg(target_arch = "wasm32")]
    pyre_object::lltype::for_each_type_object_fnaddr(|path, func| {
        cp0!(&mut entries, path, func);
        if let Some((_crate_seg, rest)) = path.split_once("::") {
            cp0!(&mut entries, rest, func);
        }
    });

    // `MapdictMixinAccess` slot functions (`mapdict_mixin_access!`) plus
    // the shared `base_user_class_mapdict_getclass` FunDecl. `CallControl.get_jitcode`
    // stamps `JitCode.fnaddr` as `getfunctionptr(graph)` would;
    // `runtime_fnaddr_by_path` / `runtime_fnaddr_patch` rewrite the shell
    // onto the vtable word so `bytecode_for_address` hits. Nested slot
    // addresses are the field itself, captured in pyre-object. The shared
    // getclass is published once under its FunDecl path. Crate-stripped
    // aliases match the translator member path
    // `discover_fnptr_field_families` registers.
    pyre_object::mapdict::for_each_mapdict_access_fnaddr(|path, addr| {
        push_fnptr_field_fnaddr(&mut entries, path, addr);
        if let Some((_crate_seg, rest)) = path.split_once("::") {
            push_fnptr_field_fnaddr(&mut entries, rest, addr);
        }
    });

    // A class table's method keeps its own address for the jitcode lookup, and
    // the body is descended. One whose signature is not one word per argument
    // and result must not be called as a residual, like the interp2app
    // wrappers above.
    let mut publish_method =
        |path: &'static str, function: pyre_object::lltype::FnPtrFieldFunction| {
            let addr = function.addr;
            if !function.word_arguments {
                abi_unsound_arguments.push(addr as i64);
            }
            if !function.word_result {
                abi_unsound_results.push(addr as i64);
            }
            push_fnptr_field_fnaddr(&mut entries, path, addr);
            if let Some((_crate_seg, rest)) = path.split_once("::") {
                push_fnptr_field_fnaddr(&mut entries, rest, addr);
            }
        };
    pyre_object::lltype::for_each_fnptr_field_function(&mut publish_method);
    crate::typedef::for_each_shortcut_function(&mut publish_method);

    // Direct object-key callback items (`dict_callbacks` deferred/unicode
    // pair plus interpreter trampolines from `object_callback_fnaddr!`).
    // `CallControl.get_jitcode` stamps `JitCode.fnaddr` as
    // `getfunctionptr(graph)` would; `runtime_fnaddr_by_path` rewrites the
    // symbolic shell so `bytecode_for_address` hits (`pyjitpl.py`
    // `MIFrame._do_residual_or_indirect_call`). Crate-stripped aliases match
    // the translator member path. Direct items are published before
    // `GENERATED_FNADDR_ROWS` so they win over word-ABI adapters.
    pyre_object::dict_callbacks::for_each_object_callback_fnaddr(|path, addr| {
        push_raw_fnaddr(&mut entries, path, addr as *const ());
        if let Some((_crate_seg, rest)) = path.split_once("::") {
            push_raw_fnaddr(&mut entries, rest, addr as *const ());
        }
    });

    cpa2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::jit_make_function_from_globals",
        "pyre_interpreter::jit_make_function_from_globals",
        crate::runtime_ops::jit_make_function_from_globals,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::runtime_ops::jit_load_name_from_namespace",
        "pyre_interpreter::jit_load_name_from_namespace",
        crate::runtime_ops::jit_load_name_from_namespace,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::runtime_ops::jit_store_name_to_namespace",
        "pyre_interpreter::jit_store_name_to_namespace",
        crate::runtime_ops::jit_store_name_to_namespace,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::jit_sequence_getitem",
        "pyre_interpreter::jit_sequence_getitem",
        crate::runtime_ops::jit_sequence_getitem,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::runtime_ops::jit_next",
        "pyre_interpreter::jit_next",
        crate::runtime_ops::jit_next,
    );

    // `unpackiterable_driver` (jd1) portal callees.  Its extracted body
    // (`_unpackiterable_unknown_length`) residual-calls `next(w_iterator)` and
    // `drain_list_append(items, w_item)` directly in source, so the codewriter
    // records the bare source paths; without a runtime binding the funcptr
    // constants fall back to a `symbolic_fnaddr_for_path` hash the residual
    // handler cannot resolve.  `next` returns `Result<PyObjectRef, PyError>`
    // and rides the Ref-returning `bh_next` bridge (publishes StopIteration,
    // unlike the FOR_ITER `jit_next`); `drain_list_append` is a `-> ()`
    // `dont_look_inside` seam over `w_list_append` that collapses append's
    // strategy/grow helper subtree to one registered residual (the global
    // `list.append` stays traced). The registered target is its uniform i64
    // carrier adapter: the raw pointer arguments are wasm i32 values, while
    // residual Int/Ref operands use i64 carriers.
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::next",
        "pyre_interpreter::next",
        crate::runtime_ops::bh_next,
    );
    cp1!(&mut entries, "next", crate::runtime_ops::bh_next);
    // The `next_w` bodies the `shortcut___next__` methods call are residual calls
    // in their JitCodes; each binds to its `bh_*_next_w` bridge.
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::count_next_w",
        crate::runtime_ops::bh_count_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::repeat_next_w",
        crate::runtime_ops::bh_repeat_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::takewhile_next_w",
        crate::runtime_ops::bh_takewhile_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::dropwhile_next_w",
        crate::runtime_ops::bh_dropwhile_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::filterfalse_next_w",
        crate::runtime_ops::bh_filterfalse_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::islice_next_w",
        crate::runtime_ops::bh_islice_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::batched_next_w",
        crate::runtime_ops::bh_batched_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::product_next_w",
        crate::runtime_ops::bh_product_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::groupby_next_w",
        crate::runtime_ops::bh_groupby_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::groupby_iterator_next_w",
        crate::runtime_ops::bh_groupby_iterator_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::tee_iterable_next_w",
        crate::runtime_ops::bh_tee_iterable_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::compress_next_w",
        crate::runtime_ops::bh_compress_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::starmap_next_w",
        crate::runtime_ops::bh_starmap_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::accumulate_next_w",
        crate::runtime_ops::bh_accumulate_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::zip_longest_next_w",
        crate::runtime_ops::bh_zip_longest_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::filter_next_w",
        crate::runtime_ops::bh_filter_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::map_next_w",
        crate::runtime_ops::bh_map_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::zip_next_w",
        crate::runtime_ops::bh_zip_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::pairwise_next_w",
        crate::runtime_ops::bh_pairwise_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::cycle_next_w",
        crate::runtime_ops::bh_cycle_next_w,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::chain_next_w",
        crate::runtime_ops::bh_chain_next_w,
    );
    // The `shortcut___next__` methods residualize the combinations family as `*_descr_next`
    // (`interp_itertools.py` `W_Combinations.descr_next`), not `*_next_w`.
    // Same word ABI as the `bh_*_next_w` row: `PyResult` is sret.
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::combinations_descr_next",
        "baseobjspace::combinations_descr_next",
        crate::runtime_ops::bh_combinations_descr_next,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::combinations_with_replacement_descr_next",
        "baseobjspace::combinations_with_replacement_descr_next",
        crate::runtime_ops::bh_combinations_with_replacement_descr_next,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::permutations_descr_next",
        "baseobjspace::permutations_descr_next",
        crate::runtime_ops::bh_permutations_descr_next,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::drain_list_append",
        "pyre_object::drain_list_append",
        pyre_object::listobject::jit_drain_list_append,
    );
    cp2!(
        &mut entries,
        "drain_list_append",
        pyre_object::listobject::jit_drain_list_append,
    );

    // The drain's prologue (`w_list_new_object_with_sizehint`) wraps opaque
    // host plumbing and has a one-word return, so publish it as a
    // residual-call target. Keep `w_list_new_empty` registered for its other
    // residual sites. `w_list_new_object`'s by-value `Vec` is one header word
    // (`RustVecRepr`); `helper_arg_from_i64` publishes that trampoline, so
    // the raw `fn(Vec) -> PyObjectRef` is not registered.
    pa0!(
        &mut entries,
        "pyre_object::listobject::w_list_new_empty",
        "pyre_object::w_list_new_empty",
        pyre_object::listobject::w_list_new_empty,
    );
    p0!(
        &mut entries,
        "w_list_new_empty",
        pyre_object::listobject::w_list_new_empty
    );
    // `rpyexc_fetch_exception` is a `dont_look_inside` residual.
    p0!(
        &mut entries,
        "pyre_interpreter::runtime_ops::rpyexc_fetch_exception",
        crate::runtime_ops::rpyexc_fetch_exception,
    );
    p0!(
        &mut entries,
        "runtime_ops::rpyexc_fetch_exception",
        crate::runtime_ops::rpyexc_fetch_exception,
    );
    pa1!(
        &mut entries,
        "pyre_object::listobject::w_list_allocate_instance",
        "pyre_object::w_list_allocate_instance",
        pyre_object::listobject::w_list_allocate_instance,
    );
    p1!(
        &mut entries,
        "w_list_allocate_instance",
        pyre_object::listobject::w_list_allocate_instance,
    );
    pa1!(
        &mut entries,
        "pyre_object::listobject::w_list_new_object_with_sizehint",
        "pyre_object::w_list_new_object_with_sizehint",
        pyre_object::listobject::w_list_new_object_with_sizehint,
    );
    p1!(
        &mut entries,
        "w_list_new_object_with_sizehint",
        pyre_object::listobject::w_list_new_object_with_sizehint,
    );
    pa0!(
        &mut entries,
        "pyre_object::noneobject::w_none",
        "pyre_object::w_none",
        pyre_object::noneobject::w_none,
    );
    // `drain_collect_items` deliberately remains unpublished: its multiword
    // `Vec<PyObjectRef>` return has no one-word residual-call ABI.

    cpa1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_truth_value",
        "pyre_interpreter::jit_truth_value",
        crate::opcode_ops::jit_truth_value,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_bool_value_from_truth",
        "pyre_interpreter::jit_bool_value_from_truth",
        crate::opcode_ops::jit_bool_value_from_truth,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_unary_negative_value",
        "pyre_interpreter::jit_unary_negative_value",
        crate::opcode_ops::jit_unary_negative_value,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_unary_invert_value",
        "pyre_interpreter::jit_unary_invert_value",
        crate::opcode_ops::jit_unary_invert_value,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_unary_positive_value",
        "pyre_interpreter::jit_unary_positive_value",
        crate::opcode_ops::jit_unary_positive_value,
    );
    // Codewriter `inline_call_r_r` targets the object-space graph names, not
    // the opcode residual wrappers.  Bind each graph to its dedicated
    // one-word C-ABI entry point so both recording-time descent and
    // guard-failure blackholing execute the same interpreter operation.
    cp1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::neg",
        crate::opcode_ops::jit_descroperation_neg,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::invert",
        crate::opcode_ops::jit_descroperation_invert,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::pos",
        crate::opcode_ops::jit_descroperation_pos,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::sub",
        crate::opcode_ops::jit_descroperation_sub,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::sub_impl",
        crate::opcode_ops::jit_descroperation_sub_impl,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::add",
        crate::opcode_ops::jit_descroperation_add,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::add_impl",
        crate::opcode_ops::jit_descroperation_add_impl,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::floordiv",
        crate::opcode_ops::jit_descroperation_floordiv,
    );
    // `binary_value_from_tag_inner` tags 2-12 call these graphs, not the
    // `*_impl` bodies. `PyResult` is sret (`call.py getfunctionptr`);
    // bind each to the one-word C-ABI wrapper `add` / `sub` already use.
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::mul",
        "pyre_interpreter::mul",
        crate::opcode_ops::jit_descroperation_mul,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::mod_",
        "pyre_interpreter::mod_",
        crate::opcode_ops::jit_descroperation_mod,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::truediv",
        "pyre_interpreter::truediv",
        crate::opcode_ops::jit_descroperation_truediv,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::lshift",
        "pyre_interpreter::lshift",
        crate::opcode_ops::jit_descroperation_lshift,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::rshift",
        "pyre_interpreter::rshift",
        crate::opcode_ops::jit_descroperation_rshift,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::and_",
        "pyre_interpreter::and_",
        crate::opcode_ops::jit_descroperation_and,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::or_",
        "pyre_interpreter::or_",
        crate::opcode_ops::jit_descroperation_or,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::xor",
        "pyre_interpreter::xor",
        crate::opcode_ops::jit_descroperation_xor,
    );
    // Remaining-body of `binary_value` / `try_inplace_special` after a
    // `CALL_MAY_FORCE` (`pyjitpl.py` `capture_resumedata`; blackhole
    // `bhimpl_inline_call_*`). Native `&str` / `&[T]` / `PyResult` sret
    // cannot be `getfunctionptr`; bind each graph to its one-word C-ABI
    // wrapper. The wrapper's own `jit_*` path is not registered: two leaf
    // names on one address make `patch_constants_i_fnaddrs` ambiguous.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::iadd_impl",
        crate::opcode_ops::jit_descroperation_iadd_impl,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::isub_impl",
        crate::opcode_ops::jit_descroperation_isub_impl,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::pow",
        "pyre_interpreter::pow",
        crate::opcode_ops::jit_descroperation_pow,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::inplace_pow",
        crate::opcode_ops::jit_descroperation_inplace_pow,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::mul_impl",
        crate::opcode_ops::jit_descroperation_mul_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::floordiv_impl",
        crate::opcode_ops::jit_descroperation_floordiv_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::mod_impl",
        crate::opcode_ops::jit_descroperation_mod_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::truediv_impl",
        crate::opcode_ops::jit_descroperation_truediv_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::lshift_impl",
        crate::opcode_ops::jit_descroperation_lshift_impl,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::setattr_str",
        "pyre_interpreter::setattr_str",
        crate::opcode_ops::jit_baseobjspace_setattr_str,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::baseobjspace::object_setattr",
        "pyre_interpreter::object_setattr",
        crate::opcode_ops::jit_baseobjspace_object_setattr,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::rshift_impl",
        crate::opcode_ops::jit_descroperation_rshift_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::and_impl",
        crate::opcode_ops::jit_descroperation_and_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::or_impl",
        crate::opcode_ops::jit_descroperation_or_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::xor_impl",
        crate::opcode_ops::jit_descroperation_xor_impl,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::matmul_impl",
        crate::opcode_ops::jit_descroperation_matmul_impl,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::opcode_ops::operator_symbol",
        crate::opcode_ops::jit_operator_symbol,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::try_call_special",
        crate::opcode_ops::jit_try_call_special,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::lookup_type_special",
        crate::opcode_ops::jit_lookup_type_special,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getitem",
        "pyre_interpreter::getitem",
        crate::opcode_ops::jit_descroperation_getitem,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::not_",
        crate::opcode_ops::jit_baseobjspace_not_,
    );
    // Same binding for the BINARY/COMPARE codewriter `inline_call_ir_r`
    // graphs: the walker descends `binary_value_from_tag` /
    // `compare_value_from_tag`, and guard-failure blackholing calls the
    // matching one-word C-ABI wrapper.  The wrapper's own `jit_*` path is
    // not registered: two leaf names on one address make
    // `patch_constants_i_fnaddrs` ambiguous.
    cp3!(
        &mut entries,
        "pyre_interpreter::opcode_ops::binary_value_from_tag",
        crate::opcode_ops::jit_binary_value_from_tag,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::opcode_ops::compare_value_from_tag",
        crate::opcode_ops::jit_compare_value_from_tag,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::runtime_ops::is_op",
        crate::opcode_ops::jit_runtime_ops_is_op,
    );
    // Same binding as BINARY/COMPARE: the walker descends
    // `binary_slice_values`, and guard-failure blackholing calls the
    // matching one-word C-ABI wrapper. The wrapper's own `jit_*` path is
    // not registered: two leaf names on one address make
    // `patch_constants_i_fnaddrs` ambiguous.
    cp3!(
        &mut entries,
        "pyre_interpreter::runtime_ops::binary_slice_values",
        crate::opcode_ops::jit_runtime_ops_binary_slice_values,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::len",
        crate::opcode_ops::jit_baseobjspace_len,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::delitem",
        crate::opcode_ops::jit_baseobjspace_delitem,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::delitem_slot",
        crate::opcode_ops::jit_baseobjspace_delitem_slot,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::filterfalse_next_w",
        crate::opcode_ops::jit_baseobjspace_filterfalse_next_w,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::opcode_ops::list_extend_value",
        crate::opcode_ops::jit_opcode_ops_list_extend_value,
    );
    // `list_extend_items` inlines `extend_from_tuple`. The look_inside_iff
    // wrapper residual-calls `<name>_trampoline` when the predicate is
    // false; a symbolic trampoline poisons `fully_bound_callee_body` of
    // `list_extend_value` and LIST_EXTEND stays a MayForce residual.
    // Bind the word-ABI adapter (`getfunctionptr` of the trampoline),
    // same as `ll_list_*_resize_hint_really_trampoline`.
    cpa2!(
        &mut entries,
        "pyre_interpreter::type_methods::extend_from_tuple_trampoline",
        "pyre_interpreter::extend_from_tuple_trampoline",
        crate::type_methods::__majit_call_target_extend_from_tuple_trampoline,
    );
    // SET_ADD flatten target is `call_method_add`; this bridge is the
    // fold / `set_add_value` residual address.

    cp2!(
        &mut entries,
        "pyre_interpreter::opcode_ops::set_add_value",
        crate::opcode_ops::jit_opcode_ops_set_add_value,
    );
    // `__majit_wrap_list_descr_init`'s void `inline_call_r_v`. The graph is
    // `list_extend_items`; this bridge is the one-word address blackhole calls.
    cp2!(
        &mut entries,
        "pyre_interpreter::type_methods::list_extend_items",
        crate::opcode_ops::jit_type_methods_list_extend_items,
    );
    // IMPORT_NAME / MAKE_FUNCTION globals' `inline_call_r_r`
    // (`flatten.rs inline_call_targets`). The graph is `PyFrame.get_w_globals`;
    // this bridge is the one-word address blackhole `bh_call_r` calls.
    cp1!(
        &mut entries,
        "pyframe::PyFrame::get_w_globals",
        pyframe_get_w_globals_word,
    );
    // The exception edge's `inline_call_r_r` of
    // `handle_bytecode_except_operation_error`. The graph is that function;
    // this bridge is the one-word address blackhole calls. Argument order is
    // the graph's (frame, value, ec).
    cp3!(
        &mut entries,
        "pyre_interpreter::eval::handle_bytecode_except_operation_error",
        eval_handle_bytecode_except_operation_error_word,
    );
    // The nested `inline_call` of `handle_operation_error_attach_tb`.
    // Argument order is the graph's (frame, cell).
    cp2!(
        &mut entries,
        "pyre_interpreter::eval::handle_operation_error_attach_tb",
        eval_handle_operation_error_attach_tb_word,
    );
    // LOAD_GLOBAL's `inline_call_ir_r` (`flatten.rs inline_call_targets`).
    // The graph is `PyFrame.load_global_value`; this bridge is the one-word
    // address blackhole `bh_call_r` calls. Argument order is the graph's
    // (self, name, nameindex); the jitcode calldescr is i=[nameindex],
    // r=[frame, name].
    cp3!(
        &mut entries,
        "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value",
        pyframe_load_global_value_word,
    );
    // LOAD_NAME's `inline_call_ir_r` (`flatten.rs inline_call_targets`).
    // The graph is `PyFrame.load_name_value`; this bridge is the one-word
    // address blackhole `bh_call_r` calls. Argument order is the graph's
    // (self, name, nameindex); the jitcode calldescr is i=[nameindex],
    // r=[frame, name].
    cp3!(
        &mut entries,
        "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_name_value",
        pyframe_load_name_value_word,
    );
    // `space_index`'s void `inline_call_r_v` of `warn_deprecation`. The
    // graph is `&str -> Result<(), PyError>`; this bridge is the one-word
    // rstr / void / last_exc address blackhole calls.
    cp1!(
        &mut entries,
        "pyre_interpreter::warn::warn_deprecation",
        warn_deprecation_jit_abi,
    );
    // SET_ADD's void `inline_call_r_v` (`flatten.rs inline_call_targets`).
    // The graph is `call_method_add`; this bridge is the one-word address
    // blackhole calls.
    cp2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::call_method_add",
        crate::opcode_ops::jit_baseobjspace_call_method_add,
    );
    // `SetStrategy::{remove,has_key}` lower to these `dont_look_inside`
    // residual trampolines (`desugar/call.rs`). `rlib/jit.py dont_look_inside`
    // leaves a residual CALL of the real `getfunctionptr`; bind the word-ABI
    // adapters so the residual calls of `w_set_discard_key_checked` and
    // `w_set_contains_key_checked` have an address, same as
    // `extend_from_tuple_trampoline`.
    cpa3!(
        &mut entries,
        "pyre_object::setobject::set_strategy_remove_key_ptr",
        "setobject::set_strategy_remove_key_ptr",
        pyre_object::setobject::set_strategy_remove_key_ptr,
    );
    cpa3!(
        &mut entries,
        "pyre_object::setobject::set_strategy_has_key_ptr",
        "setobject::set_strategy_has_key_ptr",
        pyre_object::setobject::set_strategy_has_key_ptr,
    );
    // `try_hash_value` is a residual in every jitcode that calls it
    // (`set_add_value`'s non-int arm among them); this is its one-word bridge.
    cp1!(
        &mut entries,
        "pyre_interpreter::builtins::try_hash_value",
        crate::opcode_ops::jit_builtins_try_hash_value,
    );
    // BUILD_MAP's void `inline_call_r_v` (`flatten.rs inline_call_targets`).
    // The graph is `dict_display_setitem`; this bridge is the one-word address
    // blackhole calls.
    cp3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::dict_display_setitem",
        crate::opcode_ops::jit_baseobjspace_dict_display_setitem,
    );
    // STORE_NAME / STORE_GLOBAL void `inline_call_r_v`
    // (`flatten.rs inline_call_targets`). The graphs are
    // `store_name_value_w` / `store_global_value_w`; these bridges are the
    // one-word addresses blackhole calls.
    cp3!(
        &mut entries,
        "pyre_interpreter::eval::store_name_value_w",
        crate::opcode_ops::jit_eval_store_name_value_w,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::eval::store_global_value_w",
        crate::opcode_ops::jit_eval_store_global_value_w,
    );
    // BUILD_LIST 0's `inline_call_r_r` (`flatten.rs inline_call_targets`).
    cp1!(
        &mut entries,
        "pyre_interpreter::runtime_ops::build_list_from_arg",
        crate::opcode_ops::jit_runtime_ops_build_list_from_arg,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::type_methods::format_simple_w",
        crate::opcode_ops::jit_type_methods_format_simple_w,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::convert_value",
        crate::opcode_ops::jit_runtime_ops_convert_value,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::runtime_ops::set_function_attribute",
        crate::runtime_ops::jit_set_function_attribute,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::runtime_ops::load_deref_value",
        crate::runtime_ops::jit_load_deref_value,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::store_deref_value",
        crate::runtime_ops::jit_store_deref_value,
    );
    // `pyopcode.py raise_exc_unbound`, the unbound arm of `load_deref_value`.
    cp2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::raise_exc_unbound",
        crate::runtime_ops::__majit_call_target_raise_exc_unbound,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_getitem",
        "pyre_interpreter::jit_getitem",
        crate::opcode_ops::jit_getitem,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_setitem",
        "pyre_interpreter::jit_setitem",
        crate::opcode_ops::jit_setitem,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_getattr",
        "pyre_interpreter::jit_getattr",
        crate::opcode_ops::jit_getattr,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::opcode_ops::jit_setattr",
        "pyre_interpreter::jit_setattr",
        crate::opcode_ops::jit_setattr,
    );

    // Production walker's `Instruction::StoreSubscr` arm emits a
    // `residual_call_r_r` whose funcptr resolves at codewriter time
    // through the bare path `["execute_store_subscr"]` (`pyopcode.rs`'s
    // `execute_store_subscr`).  Without a runtime fnaddr
    // entry the codewriter mints a `symbolic_fnaddr_for_path` hash
    // that the `runtime_fnaddr_patch` cannot rewrite; the walker rejects
    // the unresolved address and skips the heap mutation, leaving the next
    // read to observe stale container state.  `bh_execute_store_subscr`
    // is the C-ABI bridge over the generic
    // `execute_store_subscr::<PyFrame>` whose `Result<StepResult<_>,
    // PyError>` cannot ride the residual_call's single-register Ref
    // result slot.  Registering the bare path here lets the codewriter
    // bake the wrapper address directly into `JitCode.constants_i`,
    // mirroring PyPy's `cpu.bh_call_*` -> linker-resolved C symbol
    // contract (`pyjitpl.py:1346 _opimpl_residual_call*`).
    cp1!(
        &mut entries,
        "execute_store_subscr",
        crate::opcode_ops::bh_execute_store_subscr,
    );

    // `cpu.store_subscr_fn` binding (`pyre-jit/src/jit/cpu.rs`)
    // bound via `pyre_interpreter::opcode_ops::bh_store_subscr_fn`.
    // Registered here so a consumer can recover the runtime address via
    // `jit_trace_fnaddrs()` lookup without a cross-crate dependency edge.
    cpa3!(
        &mut entries,
        "pyre_interpreter::opcode_ops::bh_store_subscr_fn",
        "pyre_interpreter::bh_store_subscr_fn",
        crate::opcode_ops::bh_store_subscr_fn,
    );

    // `dont_look_inside` runtime-state accessors residualised at trace
    // time (TLS / per-type atomic the tracer cannot model).  Their
    // residual call resolves its address here by qualified path; a
    // missing entry would fall back to a symbolic hash that SEGVs at
    // trace time.  `shadow_stack_len` carries a JIT-representable
    // `-> int` signature and binds its Rust `fn` directly (the
    // `get_current_exception` precedent);
    // `w_type_set_uses_object_setattr` rides a C-ABI bridge that
    // normalises its `bool` argument.
    // `shadowstack.py push_roots` opens the bracket whose remaining
    // operations are published below. `RootScope` carries its saved top in
    // one word, so blackhole `bhimpl_residual_call_i` can resume a helper
    // through this call just as through the matching close operation.
    pa0!(
        &mut entries,
        "pyre_object::gc_roots::push_roots",
        "pyre_object::push_roots",
        pyre_object::gc_roots::push_roots,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_len",
        "pyre_object::shadow_stack_len",
        pyre_object::gc_roots::shadow_stack_len,
    );
    // `push_roots` stays unpublished. A jitcode that still contains the
    // bracket keeps `direct_funcptr_value`'s symbolic hash, and the walk
    // declines that helper before any effect. The bracket is erased when
    // `shadow_stack_erase` can prove it; publishing the word ABI walks
    // past the opener into later effects.
    pa1!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_get",
        "pyre_object::shadow_stack_get",
        pyre_object::gc_roots::shadow_stack_get,
    );
    pa2!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_set",
        "pyre_object::shadow_stack_set",
        pyre_object::gc_roots::shadow_stack_set,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_cell",
        "pyre_object::shadow_stack_cell",
        pyre_object::gc_roots::shadow_stack_cell,
    );
    // `push_roots` is `rlib/jit.py` `@dont_look_inside`: the CALL_KW
    // `_match_signature` walk residual-calls it (`RootScope` is one word).
    // The close of the bracket is `root_scope_close_word` below.
    pa0!(
        &mut entries,
        "pyre_object::gc_roots::push_roots",
        "pyre_object::push_roots",
        pyre_object::gc_roots::push_roots,
    );
    // The other two thirds of the `push_roots` bracket.  Both take the cell
    // pointer `shadow_stack_cell` returns, so a descent that gets past the
    // resolution lands on these next; all three are one-word scalars in and
    // out, with no fat pointer, `Option`, or sret.
    pa1!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_cell_len",
        "pyre_object::shadow_stack_cell_len",
        pyre_object::gc_roots::shadow_stack_cell_len,
    );
    pa2!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_cell_truncate",
        "pyre_object::shadow_stack_cell_truncate",
        pyre_object::gc_roots::shadow_stack_cell_truncate,
    );
    // The bracket's close, which a lowered `Drop` of the guard calls with the
    // guard's one word: `save_point` in, nothing out, and the truncate above
    // behind it.  A crate that carries no declaration of the guard's fields
    // cannot spell the close as those two reads, so it names this instead.
    pa1!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_close_word",
        "pyre_object::root_scope_close_word",
        pyre_object::gc_roots::root_scope_close_word,
    );
    cpa0!(
        &mut entries,
        "pyre_object::gc_roots::push_roots",
        "pyre_object::push_roots",
        pyre_object::gc_roots::push_roots_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::typeobject::w_type_set_uses_object_setattr",
        "pyre_object::w_type_set_uses_object_setattr",
        crate::opcode_ops::bh_w_type_set_uses_object_setattr,
    );
    cpa2!(
        &mut entries,
        "pyre_object::typeobject::w_type_set_uses_object_getattribute",
        "pyre_object::w_type_set_uses_object_getattribute",
        crate::opcode_ops::bh_w_type_set_uses_object_getattribute,
    );
    // `w_type_issubtype` is the MRO membership scan (`_issubtype`,
    // typeobject.py), run under the JIT inside `_pure_issubtype`
    // (`@elidable_promote`). `CallDescr.create_call_stub` calls a boolean
    // RESULT before widening to Signed: bind the word-ABI bridge, never the
    // raw Rust function whose upper result-register bits are undefined.
    cpa2!(
        &mut entries,
        "pyre_object::typeobject::w_type_issubtype",
        "pyre_object::w_type_issubtype",
        bh_w_type_issubtype,
    );
    // Same boolean widening. The raw function's result is one byte.
    cpa1!(
        &mut entries,
        "pyre_object::typeobject::w_type_is_cpython_immutabletype",
        "pyre_object::w_type_is_cpython_immutabletype",
        bh_w_type_is_cpython_immutabletype,
    );
    // Mutable per-type instantiation flag; widen the boolean result.
    cpa1!(
        &mut entries,
        "pyre_object::typeobject::w_type_disallows_instantiation",
        "pyre_object::w_type_disallows_instantiation",
        bh_w_type_disallows_instantiation,
    );
    // `flag_map_or_seq` read for `is_iterable` / mapping checks; one-byte result widened.
    cpa1!(
        &mut entries,
        "pyre_object::typeobject::w_type_get_flag_map_or_seq",
        "pyre_object::w_type_get_flag_map_or_seq",
        bh_w_type_get_flag_map_or_seq,
    );
    // `lookup_exc_class_for_kind` reads the process-global `EXC_CLASS_BY_KIND`
    // registry the tracer cannot model; its residual call rides a C-ABI
    // bridge that reconstructs the `ExcKind` from the integer arg slot.
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::lookup_exc_class_for_kind",
        "pyre_object::lookup_exc_class_for_kind",
        crate::opcode_ops::bh_lookup_exc_class_for_kind,
    );
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::w_exception_new_empty",
        "pyre_object::w_exception_new_empty",
        crate::opcode_ops::bh_exception_new_empty,
    );
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::w_exception_args_new",
        "pyre_object::w_exception_args_new",
        crate::opcode_ops::bh_exception_args_new,
    );
    // `exc_kind_discriminant` reads the caught exception object's `kind`
    // discriminant; its residual call rides a C-ABI bridge that returns the
    // `ExcKind` discriminant in the integer result slot a residual result
    // register wants.  Emitted by the `try_fuse_drain_match` recognizer
    // (`front::result_exc`) for the drain loop's exception-edge kind test.
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::exc_kind_discriminant",
        "pyre_object::exc_kind_discriminant",
        crate::opcode_ops::bh_w_exception_get_kind,
    );
    // `is_reusable_ll_exc_instance` residualises over process-global
    // `OnceLock` prebuilt instances. Bind the word-ABI bridge: a raw
    // `-> bool` defines only the low byte of the result.
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::is_reusable_ll_exc_instance",
        "pyre_interpreter::is_reusable_ll_exc_instance",
        is_reusable_ll_exc_instance_word,
    );
    // `pin_root` pushes onto the TLS `SHADOW_STACK` (the `shadow_stack_len`
    // twin), `dereference` reads the weakref `w_obj_weak` slot
    // (`@jit.dont_look_inside` upstream, the `proxy_type` twin), and
    // `_obj_setdict` writes the `"dict"` SPECIAL slot
    // (`@objectmodel.dont_inline`, mapdict.py) —
    // all through closures the tracer cannot model.  Their `#[dont_look_inside]`
    // calls bind the Rust `fn` directly by qualified path (pointer / `-> ()`
    // / `-> Result<(), PyError>` signatures are JIT-representable).
    pa1!(
        &mut entries,
        "pyre_object::gc_roots::pin_root",
        "pyre_object::pin_root",
        pyre_object::gc_roots::pin_root,
    );
    pa2!(
        &mut entries,
        "pyre_object::gc_roots::normalize_roots",
        "pyre_object::normalize_roots",
        pyre_object::gc_roots::normalize_roots,
    );
    // `reload_top_root` re-reads the top entry of the `majit_gc` shadow stack
    // (a different structure from `pin_root`'s root stack) after a call that
    // may have moved what was published there.  A trace that kept the pre-move
    // word instead has no other forwarding for it, so the call stays a
    // residual — and a `Ref` result makes it a direct `call_indirect`, hence
    // the word-ABI bridge rather than the raw `fn` its neighbours bind.
    cpa1!(
        &mut entries,
        "pyre_object::gc_roots::reload_top_root",
        "pyre_object::reload_top_root",
        pyre_object::gc_roots::reload_top_root_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::reload_top_root_at",
        "pyre_object::reload_top_root_at",
        pyre_object::gc_roots::reload_top_root_at_jit_abi,
    );
    // `&[PyObjectRef]` arrives as one length-prefixed array word.
    cpa1!(
        &mut entries,
        "pyre_object::gc_roots::publish_roots",
        "pyre_object::publish_roots",
        pyre_object::gc_roots::publish_roots_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_object::gc_roots::pin_roots",
        "pyre_object::pin_roots",
        pyre_object::gc_roots::pin_roots_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::roots_moved",
        "pyre_object::roots_moved",
        pyre_object::gc_roots::roots_moved_jit_abi,
    );
    // `Vec<PyObjectRef>::deref` / `as_slice` produce `&[PyObjectRef]`. The
    // vec word is its header address; the slice word is one object array.
    cpa1!(
        &mut entries,
        "pyre_object::gc_roots::gcarray_from_pyobject_vec",
        "pyre_object::gcarray_from_pyobject_vec",
        pyre_object::gc_roots::gcarray_from_pyobject_vec_jit_abi,
    );
    // Erased `shadow_stack_copy_range(base + k, &mut vec)` of an incoming
    // `&[PyObjectRef]` pin (`RootBracketPlan`; `cdataobj.py W_CData.call`
    // passes `args_w` through). The src word is the length-prefixed array.
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::copy_object_slice_range_into_vec",
        "pyre_object::copy_object_slice_range_into_vec",
        pyre_object::gc_roots::copy_object_slice_range_into_vec_jit_abi,
    );
    // `pop_roots` into a `Vec` header: `(usize, &mut Vec<PyObjectRef>) -> ()`.
    // `ResidualSlot` `impl<T> for &mut T` and `WordAbi` `impl<'a, T> for &'a mut T`
    // already cover `&mut Vec`; no wrapper. `gc_roots` is not `#[jit_module]`,
    // so this is not in `__majit_helper_trace_fnaddrs`.
    pa2!(
        &mut entries,
        "pyre_object::gc_roots::shadow_stack_copy_range_into_vec",
        "pyre_object::shadow_stack_copy_range_into_vec",
        pyre_object::gc_roots::shadow_stack_copy_range_into_vec,
    );
    // `box_str_constant(&Wtf8)` is two words; the MethodCache key is the
    // interned str the word-ABI intern returns.
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::box_str_constant_jit_abi",
        "pyre_object::box_str_constant_jit_abi",
        pyre_object::unicodeobject::box_str_constant_jit_abi,
    );
    // Word bridges for the scope-local pair a bracket body spells as
    // `roots.pin_root(w)` / `roots.get(slot)`.  The methods keep main's
    // `dont_look_inside_cannot_raise`, so each method path is the pointer-
    // receiver trampoline; jitcode that passes the save_point word names
    // these bridges under the bridges' own paths.
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_pin_root_jit_abi",
        "pyre_object::root_scope_pin_root_jit_abi",
        pyre_object::gc_roots::root_scope_pin_root_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_get_jit_abi",
        "pyre_object::root_scope_get_jit_abi",
        pyre_object::gc_roots::root_scope_get_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_object::gc_roots::RootScope::base",
        "gc_roots::RootScope::base",
        pyre_object::gc_roots::root_scope_base_jit_abi,
    );
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_set_jit_abi",
        "pyre_object::root_scope_set_jit_abi",
        pyre_object::gc_roots::root_scope_set_jit_abi,
    );
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_normalize_jit_abi",
        "pyre_object::root_scope_normalize_jit_abi",
        pyre_object::gc_roots::root_scope_normalize_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_normalize_moved_jit_abi",
        "pyre_object::root_scope_normalize_moved_jit_abi",
        pyre_object::gc_roots::root_scope_normalize_moved_jit_abi,
    );
    // The slice-taking `publish` / `pin_roots` bridges are the
    // `(save_point, ptr, len)` pair. Same own-path routing as the pin/get
    // bridges above.
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_publish_jit_abi",
        "pyre_object::root_scope_publish_jit_abi",
        pyre_object::gc_roots::root_scope_publish_jit_abi,
    );
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::root_scope_pin_roots_jit_abi",
        "pyre_object::root_scope_pin_roots_jit_abi",
        pyre_object::gc_roots::root_scope_pin_roots_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::publish_one_at",
        "pyre_object::publish_one_at",
        pyre_object::gc_roots::__majit_call_target_publish_one_at,
    );
    cpa1!(
        &mut entries,
        "gc_roots::RootScope::drop_in_place",
        "pyre_object::gc_roots::RootScope::drop_in_place",
        pyre_object::gc_roots::root_scope_drop_in_place_jit_abi,
    );
    // The list lock bracket (`rthread.py` `Lock.acquire` / `release`): the
    // `ListGuard` is its lock word, which the jitcode's drop of the guard
    // hands to `w_list_lock_release`.
    upa1!(
        &mut entries,
        "pyre_object::listobject::w_list_lock_release",
        "pyre_object::w_list_lock_release",
        pyre_object::listobject::w_list_lock_release,
    );
    // Word-ABI residuals of the `&str` hashed helpers. The functions stay
    // `dont_look_inside` so interpret does not walk the `DictStrategy` trait
    // object; bind the descr-word trampoline, the
    // `w_dict_unicode_lookup_index` routing.
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_setitem_str_hashed_w",
        "pyre_object::w_dict_setitem_str_hashed_w",
        pyre_object::dictmultiobject::__majit_call_target_w_dict_setitem_str_hashed_w,
    );
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_getitem_str_hashed_w",
        "pyre_object::w_dict_getitem_str_hashed_w",
        pyre_object::dictmultiobject::__majit_call_target_w_dict_getitem_str_hashed_w,
    );
    cpa2!(
        &mut entries,
        "pyre_object::gc_roots::get_at",
        "pyre_object::get_at",
        pyre_object::gc_roots::__majit_call_target_get_at,
    );
    cpa3!(
        &mut entries,
        "pyre_object::gc_roots::normalize_at",
        "pyre_object::normalize_at",
        pyre_object::gc_roots::__majit_call_target_normalize_at,
    );
    // `mark_prebuilt_roots_dirty` sets the static `PREBUILT_ROOTS_DIRTY` bit,
    // and `try_gc_add_root` dispatches the TLS `GC_ADD_ROOT_HOOK` — both through
    // state the tracer cannot model (the `pin_root` / `try_gc_write_barrier`
    // twins). Their `#[dont_look_inside]` calls bind the Rust `fn` directly by
    // qualified path (`-> ()` / `-> bool` signatures are JIT-representable).
    pa0!(
        &mut entries,
        "pyre_object::gc_roots::mark_prebuilt_roots_dirty",
        "pyre_object::mark_prebuilt_roots_dirty",
        pyre_object::gc_roots::mark_prebuilt_roots_dirty,
    );
    pa1!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_from_codepoint",
        "pyre_object::w_str_from_codepoint",
        pyre_object::unicodeobject::w_str_from_codepoint,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::build_tuple_from_refs",
        "pyre_interpreter::build_tuple_from_refs",
        crate::runtime_ops::build_tuple_from_refs_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::runtime_ops::build_list_from_refs",
        "pyre_interpreter::build_list_from_refs",
        crate::runtime_ops::build_list_from_refs_jit_abi,
    );
    pa1!(
        &mut entries,
        "pyre_object::bytesobject::jit_w_bytes_from_u8",
        "pyre_object::jit_w_bytes_from_u8",
        pyre_object::bytesobject::jit_w_bytes_from_u8,
    );
    pa4!(
        &mut entries,
        "pyre_object::bytesobject::jit_w_bytes_from_u8x4",
        "pyre_object::jit_w_bytes_from_u8x4",
        pyre_object::bytesobject::jit_w_bytes_from_u8x4,
    );
    // slice entry; residual calls pass the pointer/length words.
    cpa2!(
        &mut entries,
        "pyre_object::bytesobject::w_bytes_from_bytes",
        "pyre_object::w_bytes_from_bytes",
        w_bytes_from_bytes_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::bytesobject::w_bytes_from_raw_collecting",
        "pyre_object::w_bytes_from_raw_collecting",
        w_bytes_from_raw_collecting_word,
    );
    pa1!(
        &mut entries,
        "pyre_object::tupleobject::jit_w_tuple1",
        "pyre_object::jit_w_tuple1",
        pyre_object::tupleobject::jit_w_tuple1,
    );
    upa4!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_slice_codepoints",
        "pyre_object::w_str_slice_codepoints",
        pyre_object::unicodeobject::w_str_slice_codepoints,
    );
    upa2!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_concat",
        "pyre_object::w_str_concat",
        pyre_object::unicodeobject::w_str_concat,
    );
    // One-word residual of `conditional_call_elidable` (`rlib/jit.py`).
    // `W_UnicodeObject._get_index_storage` records this as the miss
    // callee of `COND_CALL_VALUE_R`; without a row, the codewriter
    // bakes `SYMBOLIC_FNADDR_BASE | hash` and `patch_constants_i_fnaddrs`
    // cannot rebind it.
    upa1!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_compute_index_storage",
        "pyre_object::w_str_compute_index_storage",
        pyre_object::unicodeobject::w_str_compute_index_storage,
    );
    // One-word residual of `conditional_call_elidable` (`rlib/jit.py`).
    // `w_str_hash_memoized` (`rstr.py LLHelpers.ll_strhash`) records this
    // as the miss callee of `COND_CALL_VALUE_I`; without a row, the
    // codewriter bakes `SYMBOLIC_FNADDR_BASE | hash` and
    // `patch_constants_i_fnaddrs` cannot rebind it.
    upa1!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_compute_hash",
        "pyre_object::w_str_compute_hash",
        pyre_object::unicodeobject::w_str_compute_hash,
    );
    upa1!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_first_surrogate",
        "pyre_object::w_str_first_surrogate",
        pyre_object::unicodeobject::w_str_first_surrogate,
    );
    // Residual of translated long boxing (`long_box_residual_path`): the
    // two-word `w_long_new` / `w_long_new_fresh_rbigint_handle` leaves
    // retarget here. `*mut BigInt` is one ResidualSlot word.
    pa1!(
        &mut entries,
        "pyre_object::longobject::w_long_from_raw",
        "pyre_object::w_long_from_raw",
        pyre_object::longobject::w_long_from_raw,
    );
    upa1!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_add_root",
        "pyre_object::try_gc_add_root",
        pyre_object::gc_hook::try_gc_add_root,
    );
    pa1!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_remove_root",
        "pyre_object::try_gc_remove_root",
        pyre_object::gc_hook::try_gc_remove_root,
    );
    // `FrameLocalsRoot::new` is look-inside; these word-ABI helpers keep
    // `addr_of_mut!(locals_cells_stack_w)` out of compiled GCREF slots.
    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::unregister_frame_locals_slot",
        "pyframe::unregister_frame_locals_slot",
        crate::pyframe::unregister_frame_locals_slot,
    );
    // #346: direct allocation roots residualised via `#[dont_look_inside]`;
    // each binds both the qualified module path and the glob-re-exported root
    // alias. `function_new_impl` lives in this crate so it binds through
    // `crate::`. The bytearray constructors allocate a GC-managed storage box
    // (off-GC storage) that is not phaseA-liftable, so they
    // residualise like the `malloc_typed` (`NewWithVtable`) roots below.
    pa1!(
        &mut entries,
        "pyre_object::bytearrayobject::w_bytearray_new",
        "pyre_object::w_bytearray_new",
        pyre_object::bytearrayobject::w_bytearray_new,
    );
    // ABI-UNSOUND: `&[u8]` does not fit one residual slot.
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_object::bytearrayobject::w_bytearray_from_bytes",
        "pyre_object::w_bytearray_from_bytes",
        pyre_object::bytearrayobject::w_bytearray_from_bytes as *const (),
    );
    // ABI-UNSOUND: `W_DictObject` does not fit one residual slot.
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_object::dictmultiobject::alloc_dict_object",
        "pyre_object::alloc_dict_object",
        pyre_object::dictmultiobject::alloc_dict_object as *const (),
    );
    // `w_dict_new` is `#[dont_look_inside]` (residualised over the host
    // `IndexMap::new` storage box); bind its zero-arg `fn() -> PyObjectRef`
    // so the residual call resolves, mirroring `w_list_new_empty`.
    pa0!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_new",
        "pyre_object::w_dict_new",
        pyre_object::dictmultiobject::w_dict_new,
    );
    p0!(
        &mut entries,
        "w_dict_new",
        pyre_object::dictmultiobject::w_dict_new
    );
    // `w_dict_new_instance` is `#[dont_look_inside]` (it dispatches through the
    // `MAKE_INSTANCE_DICT_HOOK` fn-pointer cell); bind its zero-arg
    // `fn() -> PyObjectRef` so the residual call resolves, mirroring `w_dict_new`.
    pa0!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_new_instance",
        "pyre_object::w_dict_new_instance",
        pyre_object::dictmultiobject::w_dict_new_instance,
    );
    p0!(
        &mut entries,
        "w_dict_new_instance",
        pyre_object::dictmultiobject::w_dict_new_instance
    );
    // `bool_invert_deprecation_text` is `#[dont_look_inside]` (it hides a
    // `static` prebuilt cell the front-end cannot lift); bind its zero-arg
    // `fn() -> PyObjectRef` so `invert`'s residual call to it resolves.
    pa0!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::bool_invert_deprecation_text",
        "pyre_interpreter::bool_invert_deprecation_text",
        crate::objspace::descroperation::bool_invert_deprecation_text,
    );
    p0!(
        &mut entries,
        "bool_invert_deprecation_text",
        crate::objspace::descroperation::bool_invert_deprecation_text,
    );
    // `emit_stdout` is `#[dont_look_inside]` (host stdio handle); bind it so
    // the residual call resolves.
    let emit_stdout: fn(&[u8]) = crate::host_seam::emit_stdout;
    // ABI-UNSOUND: `&[u8]` is a fat pointer (ptr+len); a residual argument slot is one word.
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_interpreter::host_seam::emit_stdout",
        "pyre_interpreter::emit_stdout",
        emit_stdout as *const (),
    );
    // ABI-UNSOUND: `&[u8]` is a fat pointer (ptr+len); a residual argument slot is one word.
    push_abi_unsound_argument_fnaddr(
        &mut entries,
        &mut abi_unsound_arguments,
        "emit_stdout",
        emit_stdout as *const (),
    );
    // BUILD_SET inlines the `w_set_new` body (`flatten.rs
    // inline_call_targets::SET_DISPLAY_NEW`), which needs the host address;
    // `w_frozenset_new` is `#[dont_look_inside]`. Bind their zero-arg
    // `fn() -> PyObjectRef` so the calls resolve.
    pa0!(
        &mut entries,
        "pyre_object::setobject::w_set_new",
        "pyre_object::w_set_new",
        pyre_object::setobject::w_set_new,
    );
    p0!(&mut entries, "w_set_new", pyre_object::setobject::w_set_new);
    pa0!(
        &mut entries,
        "pyre_object::setobject::w_frozenset_new",
        "pyre_object::w_frozenset_new",
        pyre_object::setobject::w_frozenset_new,
    );
    p0!(
        &mut entries,
        "w_frozenset_new",
        pyre_object::setobject::w_frozenset_new
    );
    // `w_set_copy_storage_from` is `#[dont_look_inside]` (its body clones the
    // host `SetItemsStorage` `IndexMap` and boxes it into `d.items`); bind its
    // `unsafe fn(PyObjectRef, PyObjectRef)` so the residual call resolves. The
    // void 2-arg fn registers exactly like the void `w_type_set_abstract`
    // sibling below.
    upa2!(
        &mut entries,
        "pyre_object::setobject::w_set_copy_storage_from",
        "pyre_object::w_set_copy_storage_from",
        pyre_object::setobject::w_set_copy_storage_from,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_len",
        "pyre_object::w_dict_len",
        pyre_object::dictmultiobject::w_dict_len,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_length_object_strategy",
        "pyre_object::w_dict_length_object_strategy",
        pyre_object::dictmultiobject::w_dict_length_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_length_int_strategy",
        "pyre_object::w_dict_length_int_strategy",
        pyre_object::dictmultiobject::w_dict_length_int_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_length_bytes_strategy",
        "pyre_object::w_dict_length_bytes_strategy",
        pyre_object::dictmultiobject::w_dict_length_bytes_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_length_unicode_strategy",
        "pyre_object::w_dict_length_unicode_strategy",
        pyre_object::dictmultiobject::w_dict_length_unicode_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::identitydict::w_dict_length_identity_strategy",
        "pyre_object::w_dict_length_identity_strategy",
        pyre_object::identitydict::w_dict_length_identity_strategy,
    );
    // The wtf8-keyed dict adapters residualise their fallible `Wtf8::as_str`
    // dispatch: `wtf8_key_is_utf8` is the `bool` validity probe, and
    // `wtf8_surrogate_key_str_object` wraps the cold lone-surrogate
    // `to_wtf8_buf` + `w_str_from_wtf8` into one objectptr call. The
    // residual name is rstr `Ptr(STR)`; unique look-inside executes the
    // STR trampoline (`wtf8_key_is_utf8_str`).
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::wtf8_key_is_utf8",
        "pyre_object::wtf8_key_is_utf8",
        wtf8_key_is_utf8_str,
    );
    // Publish the word stub `create_call_stub` would emit: rstr key in,
    // objectptr out. The raw fat-pointer target must not be the residual
    // address (`llmodel.py` `bh_call_r`).
    cpa1!(
        &mut entries,
        "pyre_object::dictmultiobject::wtf8_surrogate_key_str_object",
        "pyre_object::wtf8_surrogate_key_str_object",
        wtf8_surrogate_key_str_object_word,
    );
    // The typed int/bytes dict-storage leaves residualise their
    // `IndexMap::{insert,get}` (an external-crate heap store/lookup the tracer
    // cannot model): the stores return a status word, the lookups
    // `Option<PyObjectRef>`.
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_store_int_strategy",
        "pyre_object::w_dict_store_int_strategy",
        pyre_object::dictmultiobject::w_dict_store_int_strategy,
    );
    // Residual calls read one pointer word (`llmodel.py bh_call_r`).
    // The bridge maps None to NULL; the Option body stays for a traced call.
    cpa2!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_lookup_int_strategy",
        "pyre_object::w_dict_lookup_int_strategy",
        w_dict_lookup_int_strategy_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::identitydict::w_dict_lookup_identity_strategy",
        "pyre_object::w_dict_lookup_identity_strategy",
        w_dict_lookup_identity_strategy_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::dictmultiobject::w_module_dict_lookup_object_entries",
        "pyre_object::w_module_dict_lookup_object_entries",
        w_module_dict_lookup_object_entries_word,
    );
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_store_bytes_strategy",
        "pyre_object::w_dict_store_bytes_strategy",
        pyre_object::dictmultiobject::w_dict_store_bytes_strategy,
    );
    cpa2!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_lookup_bytes_strategy",
        "pyre_object::w_dict_lookup_bytes_strategy",
        w_dict_lookup_bytes_strategy_word,
    );
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_store_unicode_strategy",
        "pyre_object::w_dict_store_unicode_strategy",
        pyre_object::dictmultiobject::w_dict_store_unicode_strategy,
    );
    cpa2!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_lookup_unicode_strategy",
        "pyre_object::w_dict_lookup_unicode_strategy",
        w_dict_lookup_unicode_strategy_word,
    );
    pa0!(
        &mut entries,
        "pyre_object::dictmultiobject::w_module_dict_new",
        "pyre_object::w_module_dict_new",
        pyre_object::dictmultiobject::w_module_dict_new,
    );
    pa2!(
        &mut entries,
        "pyre_object::module::w_module_new_aliasing_dict",
        "pyre_object::w_module_new_aliasing_dict",
        pyre_object::module::w_module_new_aliasing_dict,
    );
    // Six one-word arguments (`&'static PyType`, `*const ()`, `*mut Utf8Str`,
    // two `PyObjectRef`, `bool`). There is no `pa6!` / `cpa6!` wrapper.
    publish_pa6(
        &mut entries,
        "pyre_interpreter::function::function_new_impl",
        "pyre_interpreter::function_new_impl",
        crate::function::function_new_impl,
        crate::function::function_new_impl,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_pure_version_tag",
        "pyre_interpreter::_pure_version_tag",
        crate::baseobjspace::__majit_call_target__orig__pure_version_tag_unlikely_name,
    );
    // typeobject.py `self._version_tag` — the Acquire reader inside
    // `_pure_version_tag`'s `@elidable_promote` original.  Unregistered it
    // is a symbolic hash and interpret aborts before the MethodCache.
    upa1!(
        &mut entries,
        "pyre_object::typeobject::w_type_get_version_tag",
        "pyre_object::w_type_get_version_tag",
        pyre_object::typeobject::w_type_get_version_tag,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_pure_issubtype",
        "pyre_interpreter::_pure_issubtype",
        crate::baseobjspace::__majit_call_target__orig__pure_issubtype_unlikely_name,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_pure_lookup_where_with_method_cache",
        "pyre_interpreter::_pure_lookup_where_with_method_cache",
        crate::baseobjspace::__majit_call_target__pure_lookup_where_with_method_cache,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_pure_lookup_class_with_method_cache",
        "pyre_interpreter::_pure_lookup_class_with_method_cache",
        crate::baseobjspace::__majit_call_target__pure_lookup_class_with_method_cache,
    );
    // `compute_hash(name)` inside the method-cache probe: the jitcode passes
    // the `&Wtf8` as the str object it came from.
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::name_content_hash",
        "pyre_interpreter::name_content_hash",
        crate::baseobjspace::name_content_hash_jit_abi,
    );
    // `celldict.py _getdictvalue_no_unwrapping_pure` over the interned key:
    // the elidable module-dict probe LOAD_GLOBAL / LOAD_NAME reach through
    // `getitem_str_w`.
    cpa3!(
        &mut entries,
        "pyre_object::celldict::_getdictvalue_no_unwrapping_pure_w",
        "pyre_object::_getdictvalue_no_unwrapping_pure_w",
        pyre_object::celldict::__majit_call_target__getdictvalue_no_unwrapping_pure_w,
    );
    // `W_Super.getattribute` walks the MRO itself and reads each class's own
    // namespace, so it needs the single-type elidable rather than the
    // method-cache pair above.
    cpa3!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_pure_getdictvalue_no_unwrapping",
        "pyre_interpreter::_pure_getdictvalue_no_unwrapping",
        crate::baseobjspace::__majit_call_target__pure_getdictvalue_no_unwrapping,
    );
    cpa4!(
        &mut entries,
        "pyre_object::celldict::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
        "celldict::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
        module_dict_getdictvalue_no_unwrapping_pure_word,
    );
    // Unique look-inside of `_getdictvalue_no_unwrapping_pure` promotes
    // then leftover-calls the look_inside_iff-declined probe
    // (`rordereddict.py ll_dict_lookup`). Native `&str` is fat; residual
    // key is rstr `Ptr(STR)`. `look_inside_iff` keeps the orig at this
    // name (`mint_look_inside_iff`); the sibling impl-method orig spelling
    // is `_orig_<name>_unlikely_name` and is not used here. Crate-stripped
    // `celldict::…` is the `register_macro_helper_trace_fnaddr` alias, not
    // a hand-listed `{module}::{leaf}` next to `{crate}::{leaf}`.
    upa2!(
        &mut entries,
        "pyre_object::celldict::module_dict_entries_get",
        "pyre_object::module_dict_entries_get",
        module_dict_entries_get_str,
    );
    // The uncached arm's thin-pointer twins (`lookup_where_pair` under the
    // JIT): a boxed name in, a raw pointer (null for `None`) out.
    up2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_lookup_in_type_uncached",
        crate::baseobjspace::_lookup_in_type_uncached,
    );
    up2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::_lookup_where_class_uncached",
        crate::baseobjspace::_lookup_where_class_uncached,
    );
    // #346: null-collapsing stable-alloc primitive residualised via
    // `#[dont_look_inside]`, keeping the thread-local GC hook dispatch out of
    // the trace.
    pa2!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_alloc_stable_raw",
        "pyre_object::try_gc_alloc_stable_raw",
        pyre_object::gc_hook::try_gc_alloc_stable_raw,
    );
    // Its nursery twin, same signature and the same reason.  The stable arm has
    // had an entry since #346 and the nursery arm never did, so a body that
    // allocates through it resolves to no address and keeps a symbolic
    // residual, which `descent_decline` counts as an un-lowered helper.  No
    // body reaches it on a walked path today — this is the entry every
    // constructor moved onto the nursery would otherwise need, paid before it
    // is owed rather than after.
    pa2!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_alloc_nursery_raw",
        "pyre_object::try_gc_alloc_nursery_raw",
        pyre_object::gc_hook::try_gc_alloc_nursery_raw,
    );
    // Young non-moving no-collect twin of the stable arm. `pa2!` publishes
    // only the funcptr; there is no can_collect knob. Effect info is the
    // graph walk `try_gc_alloc_stable_raw` already gets (`dont_look_inside`
    // body, no `mark_canmallocgc`). An unpublished `dont_look_inside` mints
    // a symbolic `0x7ADD…` hash (RB77 F1).
    pa2!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_alloc_young_nonmoving_no_collect_raw",
        "pyre_object::try_gc_alloc_young_nonmoving_no_collect_raw",
        pyre_object::gc_hook::try_gc_alloc_young_nonmoving_no_collect_raw,
    );
    p2!(
        &mut entries,
        "pyre_object::gc_storage::malloc_zeroed_unless_gc_failed_bytes",
        pyre_object::gc_storage::malloc_zeroed_unless_gc_failed_bytes,
    );
    pa2!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_alloc_collecting_raw",
        "pyre_object::try_gc_alloc_collecting_raw",
        pyre_object::gc_hook::try_gc_alloc_collecting_raw,
    );
    // `w_type_set_abstract` stores the runtime-mutable `flag_abstract` atomic — a
    // side effect on per-type state, not a build-time constant, so it carries
    // `#[dont_look_inside]` and binds its `()`-returning `fn` directly by
    // qualified path (sibling of `gc_interp::enabled`).
    upa2!(
        &mut entries,
        "pyre_object::typeobject::w_type_set_abstract",
        "pyre_object::w_type_set_abstract",
        pyre_object::w_type_set_abstract,
    );
    p1!(
        &mut entries,
        "pyre_interpreter::module::_weakref::interp__weakref::dereference",
        crate::module::_weakref::interp__weakref::dereference,
    );
    // ABI-UNSOUND: `Result<(), error::PyError>` does not fit one residual slot.
    push_abi_unsound_fnaddr(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::objspace::std::mapdict::_obj_setdict",
        crate::objspace::std::mapdict::_obj_setdict as *const (),
    );
    p1!(
        &mut entries,
        "pyre_interpreter::objspace::std::mapdict::_obj_getdict",
        crate::objspace::std::mapdict::_obj_getdict,
    );
    // `compute_mro` deliberately remains unpublished: its multiword
    // `Vec<PyObjectRef>` return has no one-word residual-call ABI.
    // `compute_default_mro` deliberately remains unpublished for the same
    // multiword `Vec<PyObjectRef>` return ABI.
    // `memoryview_gather_bytes` deliberately remains unpublished: its
    // multiword `Vec<u8>` return has no one-word residual-call ABI.
    // #346: the `not hasmro` subtype fallback for a partially-initialised type
    // (`_issubtype_slow_and_wrong`, typeobject.py).  Its cold best-base
    // walk bottoms out in an opaque `Vec` iteration and returns a single-word
    // `bool`, so it is `#[dont_look_inside]` — keeping the hot cached-MRO
    // branch of `issubtype_w` a pure typed-slice iteration.  Bind its `fn` by
    // qualified path.
    upa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::issubtype_slow_and_wrong",
        "pyre_interpreter::issubtype_slow_and_wrong",
        crate::baseobjspace::issubtype_slow_and_wrong,
    );
    // Two helpers a descent reaches on an executed path and cannot get past:
    // neither is given a jitcode, so the codewriter residualizes the call, and
    // an unpublished residual carries a symbolic funcbox the walker refuses
    // (`OrthodoxSubWalkTraceUnsupported`).
    //
    // Both bind a word-ABI bridge rather than the Rust `fn`. One machine word
    // per argument is not the contract the direct residual call emits: it is
    // uniformly `(i64xn) -> i64` (`majit-backend-wasm/src/codegen.rs`
    // `residual_call_i64_arity`), and on wasm32 a `PyObjectRef` argument is
    // `i32` and a `bool` result is `i32`, so the raw functions are `(i32) ->
    // i32` and `(i32, i32, i32) -> i64` — a table-entry type the
    // `call_indirect` rejects. The mismatch is invisible on 64-bit targets,
    // where every word agrees. This is the rule `jit_force_vref`
    // (`pyre-jit-trace/src/helpers.rs`) and `enabled` below already follow.
    cpa1!(
        &mut entries,
        "pyre_interpreter::builtins::abs_uses_builtin",
        "pyre_interpreter::abs_uses_builtin",
        crate::builtins::bh_abs_uses_builtin,
    );
    cpa3!(
        &mut entries,
        "pyre_object::bytearrayobject::w_bytearray_find",
        "pyre_object::w_bytearray_find",
        pyre_object::bytearrayobject::bh_w_bytearray_find,
    );
    // `gc_interp::enabled` reads (and lazily inits) the `STATE` atomic, and
    // `longobject::bigint_gc_type_id` /
    // `dictmultiobject::dict_view_iterator_gc_type_id` read the
    // init-assigned `BIGINT_GC_TYPE_ID` / `W_DICT_VIEW_ITERATOR_GC_TYPE_ID`
    // cells — none is a build-time constant, so all three carry
    // `#[dont_look_inside]` and bind their `-> bool` / `-> u32` Rust `fn`
    // directly by qualified path.  A `#[pyre_class]` TypeIdCell *does* get a
    // `jit_static_ref_addrs` row (`pyre_class_typeidcell_addrs`): that row is
    // the cell's address, so a Global place is the prebuilt
    // (`flowcontext.py` `FlowContext.find_global`, `bookkeeper.py`
    // `immutablevalue`) and `get()` stays a field load.  Folding `get()` as
    // `int_values` would bake `TypeIdCell::UNASSIGNED`; the refs row is not
    // that fold.  These two readers are not `#[pyre_class]` cells, so they
    // keep the residual binding.
    //
    // `enabled` binds the trampoline instead: it gates the GC allocation route
    // of every boxing constructor, so a descended body reaches it, and a raw
    // `-> bool` is `() -> i32` on wasm32 against the descr-derived
    // `() -> i64`.  The two type-id readers keep the direct binding — no
    // descended body reaches them yet — but they are the same latent shape.
    cpa0!(
        &mut entries,
        "pyre_object::gc_interp::enabled",
        "pyre_object::enabled",
        pyre_object::gc_interp::__majit_call_target_enabled,
    );
    pa0!(
        &mut entries,
        "pyre_object::longobject::bigint_gc_type_id",
        "pyre_object::bigint_gc_type_id",
        pyre_object::longobject::bigint_gc_type_id,
    );
    pa0!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_view_iterator_gc_type_id",
        "pyre_object::dict_view_iterator_gc_type_id",
        pyre_object::dictmultiobject::dict_view_iterator_gc_type_id,
    );
    // The same shape over the object space's remaining runtime-mutable
    // globals: `sys_modules_dict` reads the `SYS_MODULES_DICT` pointer
    // `set_sys_modules_dict` stamps, `sys_modules_registry_get` the
    // `SYS_MODULES` name→module registry those stamps mirror,
    // `set_in_flight_exception` writes the
    // `IN_FLIGHT_EXCEPTION` thread-local, `mmap_type` the lazily-installed
    // `mmap` type object, and the two `note_eval_activation_*` twins move the
    // `EVAL_NESTING` thread-local `at_outermost_activation` already reads.
    // None is a build-time constant, so each carries `#[dont_look_inside]`
    // and binds its Rust `fn` directly by qualified path rather than taking a
    // `jit_static_*_addrs` address row.
    pa0!(
        &mut entries,
        "pyre_interpreter::importing::sys_modules_dict",
        "pyre_interpreter::sys_modules_dict",
        crate::importing::sys_modules_dict,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::sys_modules_registry_get",
        "pyre_interpreter::sys_modules_registry_get",
        crate::importing::sys_modules_registry_get,
    );
    // `__import__` look-inside miss / unwrap_spec arms.  Each is
    // `#[dont_look_inside]` so the descent scan must not enter the body;
    // without a published address the call stays a symbolic hash and the
    // scan declines the whole wrapper after `sys_modules_dict`.
    cpa7!(
        &mut entries,
        "pyre_interpreter::importing::dunder_import_slow",
        "pyre_interpreter::dunder_import_slow",
        crate::importing::dunder_import_slow_jit_abi,
    );
    cpa5!(
        &mut entries,
        "pyre_interpreter::importing::dunder_import_name_obj",
        "pyre_interpreter::dunder_import_name_obj",
        crate::importing::dunder_import_name_obj_jit_abi,
    );
    cpa5!(
        &mut entries,
        "pyre_interpreter::lazyimport::eval_lazy_import_name",
        "pyre_interpreter::eval_lazy_import_name",
        crate::lazyimport::eval_lazy_import_name_jit_abi,
    );
    // The codewriter leaves `call_builtin_code_positional` residual. Its
    // `&[PyObjectRef]` reaches the call as one array word, so the address
    // published for that graph is the one-word ABI.
    cpa2!(
        &mut entries,
        "pyre_interpreter::call::call_builtin_code_positional",
        "pyre_interpreter::call_builtin_code_positional",
        crate::call::call_builtin_code_positional_jit_abi,
    );
    // Bind-path `funcrun_obj` sibling: two GCREFs, `PyResult` as one word.
    cpa2!(
        &mut entries,
        "pyre_interpreter::gateway::builtin_code_call_scope",
        "pyre_interpreter::builtin_code_call_scope",
        crate::gateway::builtin_code_call_scope_jit_abi,
    );
    // Generator arm of `PyCode.funcrun`: the frame and the function.
    cpa2!(
        &mut entries,
        "call::frame_into_generator_for_function",
        "pyre_interpreter::call::frame_into_generator_for_function",
        crate::call::frame_into_generator_for_function_jit_abi,
    );
    // `dont_look_inside` type/descriptor dispatcher. Slice + `PyResult`
    // are the same word shape as `call_builtin_code_positional_jit_abi`.
    cpa4!(
        &mut entries,
        "pyre_interpreter::call::call_non_function_callable_with_mode",
        "pyre_interpreter::call_non_function_callable_with_mode",
        crate::call::call_non_function_callable_with_mode_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::importing::handle_fromlist_fast",
        "pyre_interpreter::handle_fromlist_fast",
        crate::importing::handle_fromlist_fast_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::importing::wait_initializing_module",
        "pyre_interpreter::wait_initializing_module",
        crate::importing::wait_initializing_module_jit_abi,
    );
    // ABI-UNSOUND: the result is one residual word (`_jit_abi`), but
    // `args: &[PyObjectRef]` is one MIR slot and two machine words. Record
    // the address so `is_abi_unsound_argument_residual` refuses the call.
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_interpreter::builtins::builtin_dunder_import_keyword",
        "pyre_interpreter::builtin_dunder_import_keyword",
        crate::builtins::builtin_dunder_import_keyword_jit_abi as *const (),
    );
    cpa0!(
        &mut entries,
        "pyre_interpreter::builtins::module_name_must_be_string",
        "pyre_interpreter::module_name_must_be_string",
        crate::builtins::module_name_must_be_string_jit_abi,
    );
    cpa5!(
        &mut entries,
        "pyre_interpreter::builtins::import_bound_objects_index_level",
        "pyre_interpreter::import_bound_objects_index_level",
        crate::builtins::import_bound_objects_index_level_jit_abi,
    );
    cpa5!(
        &mut entries,
        "pyre_interpreter::importing::dunder_import_absolute_head",
        "pyre_interpreter::dunder_import_absolute_head",
        crate::importing::dunder_import_absolute_head_jit_abi,
    );
    cpa8!(
        &mut entries,
        "pyre_interpreter::importing::dunder_import_package_fromlist",
        "pyre_interpreter::dunder_import_package_fromlist",
        crate::importing::dunder_import_package_fromlist_jit_abi,
    );
    cpa4!(
        &mut entries,
        "pyre_interpreter::importing::handle_fromlist",
        "pyre_interpreter::handle_fromlist",
        crate::importing::handle_fromlist_jit_abi,
    );
    // Nested `inline_call` of the `finditem_str_named` jitcode
    // (`fully_bound_callee_body` / `pathed_runtime_jitcode_cached`).
    // The graph is `baseobjspace::finditem_str_named`; this bridge is the
    // one-word address blackhole `bh_call_r` calls. Argument order is the
    // graph's (obj, key, pycode, nameindex). The `dont_look_inside` miss /
    // error arms below stay ABI-unsound: their `&str` is still two words.
    cp4!(
        &mut entries,
        "pyre_interpreter::baseobjspace::finditem_str_named",
        finditem_str_named_word,
    );
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_interpreter::baseobjspace::finditem_str_shortcut_interp",
        "pyre_interpreter::finditem_str_shortcut_interp",
        crate::baseobjspace::finditem_str_shortcut_interp as *const (),
    );
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_interpreter::baseobjspace::finditem_str_generic",
        "pyre_interpreter::finditem_str_generic",
        crate::baseobjspace::finditem_str_generic as *const (),
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::bool_must_return_bool",
        "pyre_interpreter::bool_must_return_bool",
        crate::baseobjspace::bool_must_return_bool_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::is_true_lookup",
        "pyre_interpreter::is_true_lookup",
        crate::baseobjspace::is_true_lookup_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::dict_missing_or_key_error",
        "pyre_interpreter::dict_missing_or_key_error",
        crate::baseobjspace::dict_missing_or_key_error_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getdictvalue_via_dict",
        "pyre_interpreter::getdictvalue_via_dict",
        getdictvalue_via_dict_word,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::getdictvalue_native",
        "pyre_interpreter::getdictvalue_native",
        getdictvalue_native_word,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::is_true_after_modules",
        "pyre_interpreter::is_true_after_modules",
        crate::importing::is_true_after_modules,
    );
    cpa0!(
        &mut entries,
        "pyre_interpreter::importing::take_published_residual_error",
        "pyre_interpreter::take_published_residual_error",
        crate::importing::take_published_residual_error_jit_abi,
    );
    pa2!(
        &mut entries,
        "pyre_interpreter::importing::sys_modules_finditem_str",
        "pyre_interpreter::sys_modules_finditem_str",
        crate::importing::sys_modules_finditem_str,
    );
    // Object-keyed probe: two `PyObjectRef` arguments and a nullable
    // object result.  The look-inside `__import__` walk executes this
    // residual; the `&str` twin above is only the `&str`-keyed readers.
    pa0!(
        &mut entries,
        "pyre_interpreter::importing::import_lookup_err_ptr",
        "pyre_interpreter::import_lookup_err_ptr",
        crate::importing::import_lookup_err_ptr,
    );
    pa2!(
        &mut entries,
        "pyre_interpreter::importing::sys_modules_finditem_w",
        "pyre_interpreter::sys_modules_finditem_w",
        crate::importing::sys_modules_finditem_w,
    );
    pa2!(
        &mut entries,
        "pyre_interpreter::importing::sys_modules_finditem_str_exact",
        "pyre_interpreter::sys_modules_finditem_str_exact",
        crate::importing::sys_modules_finditem_str_exact,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::module_spec_get_initializing",
        "pyre_interpreter::module_spec_get_initializing",
        crate::importing::module_spec_get_initializing,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::module_dict_cell_get_spec",
        "pyre_interpreter::module_dict_cell_get_spec",
        crate::importing::module_dict_cell_get_spec,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::module_dict_finditem_spec",
        "pyre_interpreter::module_dict_finditem_spec",
        crate::importing::module_dict_finditem_spec,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::module_dict_cell_get_path",
        "pyre_interpreter::module_dict_cell_get_path",
        crate::importing::module_dict_cell_get_path,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::importing::module_dict_finditem_path",
        "pyre_interpreter::module_dict_finditem_path",
        crate::importing::module_dict_finditem_path,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::importing::bootstrap_handle_fromlist",
        "pyre_interpreter::bootstrap_handle_fromlist",
        crate::importing::bootstrap_handle_fromlist,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::importing::default_importlib_import_word",
        "pyre_interpreter::default_importlib_import_word",
        crate::importing::default_importlib_import_word,
    );
    cpa5!(
        &mut entries,
        "pyre_interpreter::importing::jit_portal_call_3",
        "pyre_interpreter::jit_portal_call_3",
        crate::importing::jit_portal_call_3,
    );
    // `support.py` `build_ll_0_alloc_with_del` for `PlainAttribute`.
    pa0!(
        &mut entries,
        "pyre_interpreter::objspace::std::mapdict::plain_attribute_alloc_with_del",
        "pyre_interpreter::plain_attribute_alloc_with_del",
        crate::objspace::std::mapdict::plain_attribute_alloc_with_del,
    );
    // `mapdict.py getdictvalue` is `dont_look_inside`. Publish the word
    // stub `create_call_stub` would emit: rstr name in, nullable object
    // out. The raw `Result<Option<PyObjectRef>, PyError>` target is sret
    // and must not be the residual address (`llmodel.py` `bh_call_r`).
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::std::mapdict::instance_node_getdictvalue_checked",
        "pyre_interpreter::instance_node_getdictvalue_checked",
        instance_node_getdictvalue_checked_word,
    );
    // Unique look-inside leftover of `BUILD_TUPLE` (`pyopcode.py BUILD_TUPLE`)
    // is the generic `opcode_build_tuple`; only `PyFrame` implements
    // `SharedOpcodeHandler`.
    pa2!(
        &mut entries,
        "pyre_interpreter::shared_opcode::opcode_build_tuple",
        "pyre_interpreter::opcode_build_tuple",
        opcode_build_tuple_pyframe,
    );
    // Unique look-inside leftover of `look_inside_iff` (`rlib/jit.py`)
    // declined `ll_vec_alloc_and_set_nonnull_*` (`rlist.py
    // _ll_alloc_and_set_nonnull`) residualizes the minted trampoline.
    // Native returns `Vec<T>` by value; leftover is `ir>i` / `ii>i` /
    // `if>i` (`bh_call_i_by_classes`).
    cpa2!(
        &mut entries,
        "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r_trampoline",
        "lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r_trampoline",
        ll_vec_alloc_and_set_nonnull_r_word,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_i_trampoline",
        "lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_i_trampoline",
        ll_vec_alloc_and_set_nonnull_i_word,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_f_trampoline",
        "lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_f_trampoline",
        ll_vec_alloc_and_set_nonnull_f_word,
    );
    // The same shape over four more runtime-mutable cells:
    // `_io::unsupported_operation_type` reads the `UNSUPPORTED_OPERATION_TYPE`
    // `OnceLock` the `_io` module init stamps with its module-local
    // `UnsupportedOperation` class, `eval::current_frame` /
    // `eval::swap_current_frame` the `CURRENT_FRAME` thread-local
    // `install_current_frame` moves, `display::repr_enter` /
    // `display::repr_remove` the execution-context `py_repr` identity dict
    // (`objspace.py get_objects_in_repr`), `display::c_repr_enter` /
    // `display::c_repr_remove` / `display::in_cpyext_recursive_repr` the
    // private `cpyext_recursive_repr` identity dict (`cpyext/object.py
    // Py_ReprEnter`), and `autoflusher_add`
    // the process-global `AUTOFLUSHER` handle table owned by the object space.
    pa0!(
        &mut entries,
        "pyre_interpreter::module::_io::unsupported_operation_type",
        "pyre_interpreter::unsupported_operation_type",
        crate::module::_io::unsupported_operation_type,
    );
    // Abstract `_io` type accessors (`io_base_type` and the sibling
    // `*_iobase_type` / `fileio_type` cells) are the same OnceLock shape
    // and carry `dont_look_inside` for the same reason.
    pa0!(
        &mut entries,
        "module::_io::io_base_type",
        "pyre_interpreter::module::_io::io_base_type",
        crate::module::_io::io_base_type,
    );
    pa0!(
        &mut entries,
        "module::_io::raw_iobase_type",
        "pyre_interpreter::module::_io::raw_iobase_type",
        crate::module::_io::raw_iobase_type,
    );
    pa0!(
        &mut entries,
        "module::_io::fileio_type",
        "pyre_interpreter::module::_io::fileio_type",
        crate::module::_io::fileio_type,
    );
    pa0!(
        &mut entries,
        "module::_io::buffered_iobase_type",
        "pyre_interpreter::module::_io::buffered_iobase_type",
        crate::module::_io::buffered_iobase_type,
    );
    pa0!(
        &mut entries,
        "module::_io::text_iobase_type",
        "pyre_interpreter::module::_io::text_iobase_type",
        crate::module::_io::text_iobase_type,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::eval::current_frame",
        "pyre_interpreter::current_frame",
        crate::eval::current_frame,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::eval::swap_current_frame",
        "pyre_interpreter::swap_current_frame",
        crate::eval::swap_current_frame,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::display::repr_enter",
        "pyre_interpreter::repr_enter",
        crate::display::repr_enter_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::display::in_cpyext_recursive_repr",
        "pyre_interpreter::in_cpyext_recursive_repr",
        crate::display::in_cpyext_recursive_repr_jit_abi,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::display::repr_remove",
        "pyre_interpreter::repr_remove",
        crate::display::repr_remove,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::display::c_repr_enter",
        "pyre_interpreter::c_repr_enter",
        crate::display::c_repr_enter_jit_abi,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::display::c_repr_remove",
        "pyre_interpreter::c_repr_remove",
        crate::display::c_repr_remove,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::display::repr_delete",
        "pyre_interpreter::repr_delete",
        crate::display::repr_delete_jit_abi,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::module::_io::autoflusher_add",
        "pyre_interpreter::autoflusher_add",
        crate::module::_io::autoflusher_add,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::module::_io::allocate_buffered_lock",
        "pyre_interpreter::allocate_buffered_lock",
        crate::module::_io::allocate_buffered_lock,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::module::_io::release_buffered_lock",
        "pyre_interpreter::release_buffered_lock",
        crate::module::_io::release_buffered_lock,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::module::_warnings::state_ns",
        "pyre_interpreter::state_ns",
        crate::module::_warnings::state_ns,
    );
    // The host-boundary seams beside them: the stdout fd writer and the
    // thread-identity read.
    let emit_stdout: fn(&[u8]) = crate::host_seam::emit_stdout;
    // ABI-UNSOUND: `&[u8]` is a fat pointer (ptr+len); a residual argument slot is one word.
    push_abi_unsound_argument_alias_pair(
        &mut entries,
        &mut abi_unsound_arguments,
        "pyre_interpreter::host_seam::emit_stdout",
        "pyre_interpreter::emit_stdout",
        emit_stdout as *const (),
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::module::thread::current_ident",
        "pyre_interpreter::current_ident",
        crate::module::thread::current_ident,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::eval::finalize_failed_attr_receiver_now",
        "pyre_interpreter::finalize_failed_attr_receiver_now",
        crate::eval::finalize_failed_attr_receiver_now,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::eval::set_in_flight_exception",
        "pyre_interpreter::set_in_flight_exception",
        crate::eval::set_in_flight_exception,
    );
    // `mmap_type` / `cdata_bytes_object` residuals live on the optional-module
    // hook after those modules moved.
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::note_eval_activation_enter",
        "pyre_object::note_eval_activation_enter",
        pyre_object::gc_interp::note_eval_activation_enter,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::note_eval_activation_exit",
        "pyre_object::note_eval_activation_exit",
        pyre_object::gc_interp::note_eval_activation_exit,
    );
    // The dispatch-loop safepoint's five toucher residuals plus the frame-entry
    // odometer bump: each reads a runtime-mutable global (`COLLECT_STATE`
    // atomic, `EVAL_NESTING` / `POLL_TICK` TLS, the two GC hook fn-pointer
    // cells, `FRAME_ENTRY_COUNT` TLS) — none a build-time constant — so all
    // carry `#[dont_look_inside]` and bind their `-> bool` / `()` Rust `fn`
    // directly by qualified path (siblings of `gc_interp::enabled`).
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::collect_enabled",
        "pyre_object::collect_enabled",
        pyre_object::gc_interp::collect_enabled,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::poll_due",
        "pyre_object::poll_due",
        pyre_object::gc_interp::poll_due,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::at_outermost_activation",
        "pyre_object::at_outermost_activation",
        pyre_object::gc_interp::at_outermost_activation,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_major_threshold_reached",
        "pyre_object::try_gc_major_threshold_reached",
        pyre_object::gc_hook::try_gc_major_threshold_reached,
    );
    pa0!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_collect_oldgen",
        "pyre_object::try_gc_collect_oldgen",
        pyre_object::gc_hook::try_gc_collect_oldgen,
    );
    // `rgc.may_ignore_finalizer` is itself `@jit.dont_look_inside`; publish
    // the matching interpreter helper so its opaque graph becomes a real
    // residual call rather than a symbolic placeholder.
    pa1!(
        &mut entries,
        "pyre_interpreter::executioncontext::may_ignore_finalizer",
        "pyre_interpreter::may_ignore_finalizer",
        crate::executioncontext::may_ignore_finalizer,
    );
    // `vref_referent` is `dont_look_inside_cannot_raise` so the tracer does
    // not walk `ptr_is_virtual_ref` (unbound `majit-metainterp` path). Bind
    // the word-ABI bridge under every spelling the codewriter hashes.
    cpa1!(
        &mut entries,
        "pyre_interpreter::executioncontext::vref_referent",
        "pyre_interpreter::vref_referent",
        crate::executioncontext::vref_referent_jit_abi,
    );
    cp1!(
        &mut entries,
        "executioncontext::vref_referent",
        crate::executioncontext::vref_referent_jit_abi,
    );
    // `rgc.FinalizerQueue.register_finalizer` is `@jit.dont_look_inside`
    // too; the same publication makes its residual call real.
    pa1!(
        &mut entries,
        "pyre_interpreter::executioncontext::register_finalizer",
        "pyre_interpreter::register_finalizer",
        crate::executioncontext::register_finalizer,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::call::bump_frame_entry_count",
        crate::call::bump_frame_entry_count,
    );
    // Generator completion residualizes `PyFrame::clear_references`. The
    // symbolic path the codewriter records is the impl-method key; the
    // `pyre_interpreter::` spellings are registered via `pa1!` below.
    p1!(
        &mut entries,
        "pyframe::PyFrame::clear_references",
        crate::pyframe::PyFrame::clear_references,
    );
    p1!(
        &mut entries,
        "pyre_interpreter::display::jit_format_float_repr_rstr",
        crate::display::jit_format_float_repr_rstr,
    );
    p1!(
        &mut entries,
        "pyre_interpreter::typedef::jit_format_complex_component_repr_rstr",
        crate::typedef::jit_format_complex_component_repr_rstr,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::call::py_recursion_depth",
        crate::call::py_recursion_depth,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::module::sys::state::recursion_limit",
        crate::module::sys::state::recursion_limit,
    );
    // The dispatch-loop safepoint entry itself: `EB_GC` collects, the
    // periodic slot does not poll `threshold_reached(0)`.
    pa0!(
        &mut entries,
        "pyre_object::gc_interp::safepoint",
        "pyre_object::safepoint",
        pyre_object::gc_interp::safepoint,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::jit_compiler_bigint_to_rbigint",
        crate::jit_compiler_bigint_to_rbigint,
    );
    // `pyopcode.py getconstant_w` is look-inside. The address remains so a
    // declined look-inside still has a real fnaddr instead of a symbolic hash.
    up2!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_const",
        crate::pycode::w_code_const,
    );
    // `pyopcode.py getname_w` is look-inside. Same residual-address reason
    // as `w_code_const`.
    up2!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_getname_w",
        crate::pycode::w_code_getname_w,
    );
    // `pycode.py lookup_exceptiontable` is `@jit.elidable`. The wrapper
    // returns a packed i64 so the residual ABI is one word.
    cpa2!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_lookup_exceptiontable",
        "pyre_interpreter::w_code_lookup_exceptiontable",
        crate::pycode::w_code_lookup_exceptiontable_jit_abi,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_owning_instruction",
        "pyre_interpreter::w_code_owning_instruction",
        crate::pycode::w_code_owning_instruction_jit_abi,
    );
    // `get_w_globals` is a quasi-immutable field read upstream. The body here
    // is an atomic load the translator declines, so the residual keeps the
    // real function. One pointer in, one pointer out.
    up1!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_get_w_globals",
        crate::pycode::w_code_get_w_globals,
    );
    // `name_idx` is `u32 -> u32`. The word bridge is what the residual reads.
    cp1!(
        &mut entries,
        "bytecode::oparg::LoadAttr::name_idx",
        bh_load_attr_name_idx,
    );
    // `rtype_cast_ptr_to_int` / `rtype_cast_int_to_ptr` emit the
    // `cast_ptr_to_int` / `cast_int_to_ptr` opcodes when the typer sees
    // them. A residual call still names the RPython helper path; without
    // these rows interpret panics on the symbolic hash.
    p1!(
        &mut entries,
        "rpython::rtyper::lltypesystem::lltype::cast_ptr_to_int",
        residual_cast_ptr_to_int,
    );
    p1!(
        &mut entries,
        "rpython::rtyper::lltypesystem::lltype::cast_int_to_ptr",
        residual_cast_int_to_ptr,
    );
    p1!(
        &mut entries,
        "rtyper::lltypesystem::lltype::cast_ptr_to_int",
        residual_cast_ptr_to_int,
    );
    p1!(
        &mut entries,
        "rtyper::lltypesystem::lltype::cast_int_to_ptr",
        residual_cast_int_to_ptr,
    );
    // `compare` residualizes its `compare_slot` tail: the slot body reads two
    // `&[u8]` through `core::slice::cmp`, which has no LLBC, so the source lift
    // fails and the whole callee becomes a residual. What was missing is only
    // the address — the callee keeps its graph, and with it a real EffectInfo,
    // so it must NOT be given `dont_look_inside` (a graphless callee gets an
    // empty rather than a top EffectInfo, and the heap optimizer would then
    // keep cached fields across a comparison that can run user `__eq__`).
    // The published address is the word-ABI bridge, not `compare_slot` itself;
    // see `compare_slot_jit_abi` for why the raw signature cannot be a row.
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::compare_slot",
        crate::objspace::descroperation::compare_slot_jit_abi,
    );
    // `compare` residualizes `compare_slot_rest` for non-int/float/long/str
    // pairs (`look_inside_graph`). Bind the word-ABI twin the same way as
    // `compare_slot`: an unbound hash aborts the walk after `space.next`
    // has already run (`do_residual_call` before `SwitchToBlackhole`).
    cpa3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::compare_slot_rest",
        "objspace::descroperation::compare_slot_rest",
        crate::objspace::descroperation::compare_slot_rest_jit_abi,
    );
    // `binop_impl`'s builtin-fast-path override gates.  Each is
    // `dont_look_inside` so the type-static and typeobject-registry loads stay
    // out of the traced arithmetic graph, which makes every one of them a
    // residual call the walk has to bind.
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::needs_numeric_binop_dispatch",
        needs_numeric_binop_dispatch_call_stub,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::needs_bytes_binop_dispatch",
        needs_bytes_binop_dispatch_call_stub,
    );
    cp4!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::needs_seq_binop_dispatch",
        needs_seq_binop_dispatch_call_stub,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::needs_set_binop_dispatch",
        needs_set_binop_dispatch_call_stub,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::needs_numeric_unaryop_dispatch",
        needs_numeric_unaryop_dispatch_call_stub,
    );
    // The two gates `binop_impl`'s sequence branches reach past the ones
    // above.  Each also carried its dunder names as text and so had no row
    // until it took a discriminant.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::sequence_numeric_slot_is_null",
        sequence_numeric_slot_is_null_call_stub,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::seq_repeat_override",
        seq_repeat_override_call_stub,
    );
    // Truncated `_divrem` projections used by Rust operator shims.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_div",
        crate::objspace::descroperation::jit_bigint_div,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_rem",
        crate::objspace::descroperation::jit_bigint_rem,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_divrem_returns_lhs_remainder",
        "majit_rlib::jit_bigint_divrem_returns_lhs_remainder",
        majit_rlib::rbigint::jit_bigint_divrem_returns_lhs_remainder,
    );
    // Machine-int-divisor legs of the same seams (`_int_floordiv` / `_int_mod`).
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_int_div_floor",
        crate::objspace::descroperation::jit_bigint_int_div_floor,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_int_mod_int_result",
        crate::objspace::descroperation::jit_bigint_int_mod_int_result,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_int_divmod",
        crate::objspace::descroperation::jit_bigint_int_divmod,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_divmod",
        crate::objspace::descroperation::jit_bigint_divmod,
    );
    // `jit_bigint_{and,or,xor,sub,mul}` residualize the Rust RBigInt binary
    // operators (`<BigInt as BitAnd>::bitand`, …) the `front::mir` retarget
    // (`front::bigint_binop`) redirects when both operands are the opaque
    // `BigInt` ADT.  Operands are `*const BigInt`; each returns
    // `JitBigIntResult`, bound by path.
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_and",
        "majit_rlib::jit_bigint_and",
        majit_rlib::rbigint::jit_bigint_and,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_or",
        "majit_rlib::jit_bigint_or",
        majit_rlib::rbigint::jit_bigint_or,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_xor",
        "majit_rlib::jit_bigint_xor",
        majit_rlib::rbigint::jit_bigint_xor,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_sub",
        "majit_rlib::jit_bigint_sub",
        majit_rlib::rbigint::jit_bigint_sub,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_mul",
        "majit_rlib::jit_bigint_mul",
        majit_rlib::rbigint::jit_bigint_mul,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_add",
        "majit_rlib::jit_bigint_add",
        majit_rlib::rbigint::jit_bigint_add,
    );
    // Mixed W_LongObject/W_IntObject descriptors call the dedicated
    // rbigint.int_* operations, preserving PyPy's no-temporary-bigint path.
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_add",
        "majit_rlib::jit_bigint_int_add",
        majit_rlib::rbigint::jit_bigint_int_add,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_sub",
        "majit_rlib::jit_bigint_int_sub",
        majit_rlib::rbigint::jit_bigint_int_sub,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_mul",
        "majit_rlib::jit_bigint_int_mul",
        majit_rlib::rbigint::jit_bigint_int_mul,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_and",
        "majit_rlib::jit_bigint_int_and",
        majit_rlib::rbigint::jit_bigint_int_and,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_or",
        "majit_rlib::jit_bigint_int_or",
        majit_rlib::rbigint::jit_bigint_int_or,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_xor",
        "majit_rlib::jit_bigint_int_xor",
        majit_rlib::rbigint::jit_bigint_int_xor,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_eq",
        "majit_rlib::jit_bigint_int_eq",
        majit_rlib::rbigint::jit_bigint_int_eq,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_ne",
        "majit_rlib::jit_bigint_int_ne",
        majit_rlib::rbigint::jit_bigint_int_ne,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_lt",
        "majit_rlib::jit_bigint_int_lt",
        majit_rlib::rbigint::jit_bigint_int_lt,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_le",
        "majit_rlib::jit_bigint_int_le",
        majit_rlib::rbigint::jit_bigint_int_le,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_gt",
        "majit_rlib::jit_bigint_int_gt",
        majit_rlib::rbigint::jit_bigint_int_gt,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_int_ge",
        "majit_rlib::jit_bigint_int_ge",
        majit_rlib::rbigint::jit_bigint_int_ge,
    );
    // `bigint_pow_nomod(...)?` is source-level `Result` syntax for
    // RPython's implicit MemoryError edge. The MIR front removes that shell
    // and binds the elidable pointer-ABI payload call here.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_pow_nomod",
        crate::objspace::descroperation::jit_bigint_pow_nomod,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_int_pow_nomod",
        crate::objspace::descroperation::jit_bigint_int_pow_nomod,
    );
    // `bigint_lshift_count(...)?` carries the same implicit MemoryError shape
    // for RPython's lshift allocation.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_lshift_count",
        crate::objspace::descroperation::jit_bigint_lshift_count,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_lshift_int_int_result",
        crate::objspace::descroperation::jit_bigint_lshift_int_int_result,
    );
    // `_make_ovf2long`: the overflowed add, subtract, and multiply recover
    // their exact result from the two machine words directly.
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_add_int_int",
        "majit_rlib::jit_bigint_add_int_int",
        majit_rlib::rbigint::jit_bigint_add_int_int,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_sub_int_int",
        "majit_rlib::jit_bigint_sub_int_int",
        majit_rlib::rbigint::jit_bigint_sub_int_int,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_mul_int_int",
        "majit_rlib::jit_bigint_mul_int_int",
        majit_rlib::rbigint::jit_bigint_mul_int_int,
    );
    // Unary rbigint operations each take one payload pointer.
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_neg",
        "majit_rlib::jit_bigint_neg",
        majit_rlib::rbigint::jit_bigint_neg,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_invert",
        "majit_rlib::jit_bigint_invert",
        majit_rlib::rbigint::jit_bigint_invert,
    );
    // `jit_bigint_{shl,shr}` residualize the BigInt shift-by-`usize` operators
    // (`<BigInt as Shl<usize>>::shl`, …); `b` is the machine shift count.
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_shl",
        crate::objspace::descroperation::jit_bigint_shl,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_bigint_shr",
        crate::objspace::descroperation::jit_bigint_shr,
    );

    for (nargs, (module_path, root_path)) in CALLABLE_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::callable_call_helper(nargs) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }
    for (nargs, (module_path, root_path)) in KNOWN_BUILTIN_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::known_builtin_call_helper(nargs) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }
    for (nargs, (module_path, root_path)) in KNOWN_FUNCTION_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::known_function_call_helper(nargs) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }
    for (count, (module_path, root_path)) in LIST_BUILD_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::list_build_helper(count) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }
    for (count, (module_path, root_path)) in TUPLE_BUILD_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::tuple_build_helper(count) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }
    for (count, (module_path, root_path)) in MAP_BUILD_HELPER_PATHS.iter().enumerate() {
        if let Some(fnptr) = crate::runtime_ops::map_build_helper(count) {
            push_word_accessor_alias_pair(&mut entries, module_path, root_path, fnptr);
        }
    }

    cpa1!(
        &mut entries,
        "pyre_object::intobject::jit_w_int_new",
        "pyre_object::jit_w_int_new",
        pyre_object::jit_w_int_new,
    );
    cpa1!(
        &mut entries,
        "pyre_object::intobject::w_small_int_const",
        "pyre_object::w_small_int_const",
        pyre_object::intobject::jit_w_small_int_const,
    );
    upa1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::obj_has_binop_shortcut",
        "pyre_interpreter::obj_has_binop_shortcut",
        crate::objspace::descroperation::obj_has_binop_shortcut,
    );
    cpa1!(
        &mut entries,
        "pyre_object::floatobject::jit_w_float_new",
        "pyre_object::jit_w_float_new",
        pyre_object::jit_w_float_new,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::jit_list_append",
        "pyre_object::jit_list_append",
        pyre_object::jit_list_append,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::jit_list_getitem",
        "pyre_object::jit_list_getitem",
        pyre_object::jit_list_getitem,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::jit_list_setitem",
        "pyre_object::jit_list_setitem",
        pyre_object::jit_list_setitem,
    );
    cpa1!(
        &mut entries,
        "pyre_object::listobject::jit_list_reverse",
        "pyre_object::jit_list_reverse",
        pyre_object::jit_list_reverse,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_i64_fits",
        "majit_rlib::jit_bigint_to_i64_fits",
        majit_rlib::rbigint::jit_bigint_to_i64_fits,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_from_i64",
        "majit_rlib::jit_bigint_from_i64",
        majit_rlib::rbigint::jit_bigint_from_i64,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_from_u64",
        "majit_rlib::jit_bigint_from_u64",
        majit_rlib::rbigint::jit_bigint_from_u64,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_fromfloat_finite",
        "majit_rlib::jit_bigint_fromfloat_finite",
        majit_rlib::rbigint::jit_bigint_fromfloat_finite,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_clone",
        "majit_rlib::jit_bigint_clone",
        majit_rlib::rbigint::jit_bigint_clone,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_eq",
        "majit_rlib::jit_bigint_eq",
        majit_rlib::rbigint::jit_bigint_eq,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_ne",
        "majit_rlib::jit_bigint_ne",
        majit_rlib::rbigint::jit_bigint_ne,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_lt",
        "majit_rlib::jit_bigint_lt",
        majit_rlib::rbigint::jit_bigint_lt,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_le",
        "majit_rlib::jit_bigint_le",
        majit_rlib::rbigint::jit_bigint_le,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_gt",
        "majit_rlib::jit_bigint_gt",
        majit_rlib::rbigint::jit_bigint_gt,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_ge",
        "majit_rlib::jit_bigint_ge",
        majit_rlib::rbigint::jit_bigint_ge,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_bits",
        "majit_rlib::jit_bigint_bits",
        majit_rlib::rbigint::jit_bigint_bits,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_is_zero",
        "majit_rlib::jit_bigint_is_zero",
        majit_rlib::rbigint::jit_bigint_is_zero,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_is_one",
        "majit_rlib::jit_bigint_is_one",
        majit_rlib::rbigint::jit_bigint_is_one,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_tobool",
        "majit_rlib::jit_bigint_tobool",
        majit_rlib::rbigint::jit_bigint_tobool,
    );
    cpa1!(
        &mut entries,
        "pyre_object::longobject::jit_bigint_toint",
        "pyre_object::jit_bigint_toint",
        pyre_object::jit_bigint_toint,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_hash",
        "majit_rlib::jit_bigint_hash",
        majit_rlib::rbigint::jit_bigint_hash,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_i64_value",
        "majit_rlib::jit_bigint_to_i64_value",
        majit_rlib::rbigint::jit_bigint_to_i64_value,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_u64_fits",
        "majit_rlib::jit_bigint_to_u64_fits",
        majit_rlib::rbigint::jit_bigint_to_u64_fits,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_u64_value",
        "majit_rlib::jit_bigint_to_u64_value",
        majit_rlib::rbigint::jit_bigint_to_u64_value,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_sign_i64",
        "majit_rlib::jit_bigint_sign_i64",
        majit_rlib::rbigint::jit_bigint_sign_i64,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_f64_or_inf",
        "majit_rlib::jit_bigint_to_f64_or_inf",
        majit_rlib::rbigint::jit_bigint_to_f64_or_inf,
    );
    pa1!(
        &mut entries,
        "majit_rlib::rbigint::jit_bigint_to_f64_or_nan",
        "majit_rlib::jit_bigint_to_f64_or_nan",
        majit_rlib::rbigint::jit_bigint_to_f64_or_nan,
    );
    // The #171 object-append fold descends `w_list_append` and folds the
    // store leaves to native ops, leaving `list_write_barrier(l)` as a
    // residual call. Register it so the codewriter resolves the residual to a
    // runtime-patchable address instead of a `symbolic_fnaddr_for_path` hash
    // the inline sub-walk must decline. The residual barrier remembers the
    // enclosing `W_ListObject`, whose trace reaches every item slot, and is
    // the only thing keeping an appended `old -> young` element reachable
    // across a minor collection.
    cpa1!(
        &mut entries,
        "pyre_object::listobject::list_write_barrier",
        "pyre_object::list_write_barrier",
        pyre_object::list_write_barrier,
    );
    // The Object arm reaches the barrier through `prepare_list_ref_store`,
    // which brackets it in `push_roots` so the value survives the safepoint
    // inside the barrier's ownership query. That bracket's zero-arg
    // root-stack resolve has no registered address, so leaving it inside the
    // descended body made every object-strategy append decline the fold. The
    // wrapper is `dont_look_inside`; register it for the same reason as the
    // barrier itself.
    //
    // Register the macro-emitted `extern "C" fn(i64, i64) -> i64` call
    // trampoline, not the raw fn — the shape
    // `#[jit_module]::__majit_helper_trace_fnaddrs()` publishes for a
    // policy-bearing free fn (`majit-macros` `impl_addr_expr` routes it through
    // `__majit_call_policy_*`'s trace-target slot; the raw fn is only its
    // null-target fallback).  The wasm backend lowers an `Int`/`Ref`-result
    // residual to a direct `call_indirect` whose static type is `(i64 x n) ->
    // i64` derived from the descr alone, so a raw
    // `(*mut PyObject, *mut PyObject) -> *mut PyObject` — `(i32, i32) -> i32` on
    // wasm32 — traps `indirect call type mismatch`.  The registered paths are
    // unchanged, so `is_list_write_barrier` and the path-keyed build->runtime
    // re-pairing are unaffected.
    cpa2!(
        &mut entries,
        "pyre_object::listobject::prepare_list_ref_store",
        "pyre_object::prepare_list_ref_store",
        pyre_object::listobject::__majit_call_target_prepare_list_ref_store,
    );
    // `prepare_list_ref_store` returns the relocated value. The following
    // owner reload is the other half of RPython's post-safepoint pop_roots;
    // keep it residual while leaving the append's set_len/setitem leaves in
    // the descended body.
    cpa1!(
        &mut entries,
        "pyre_object::listobject::current_gc_ref",
        "pyre_object::current_gc_ref",
        pyre_object::listobject::__majit_call_target_current_gc_ref,
    );
    // The #171 fold descends `w_list_append` as a sub-jitcode walk, so a guard
    // exit inside it is numbered against `w_list_append`'s own jitcode and is
    // resumed there in the blackhole (`resume.py:1339 jitcodes[jitcode_pos]`).
    // The resumed body then reaches the per-strategy store its arm selected —
    // `W_ListObject::object_push` for the Object strategy — a `residual_call`, and
    // `blackhole.py:1230 bhimpl_residual_call_*` takes the funcptr straight to
    // an indirect branch.  Upstream never has to bind these: `call.py:181-183
    // getfunctionptr(graph)` resolves every callee in the same translation.
    // pyre's codewriter runs in `build.rs`, so an unregistered callee keeps a
    // `symbolic_fnaddr_for_path` hash, the blackhole aborts the frame, and the
    // jd1 drain silently loses the in-flight `next()` item the resume was
    // supposed to append.  `fnaddr_for_target`'s `CallTarget::Method` fallback
    // looks the address up as `CallPath::for_impl_method(receiver, name)`, i.e.
    // the 2-segment `[receiver, method]` key `register_macro_helper_trace_fnaddr`
    // derives by stripping the leading crate segment — hence the
    // `pyre_object::<Type>::<method>` spelling here.
    // `rlist.py _ll_list_resize_ge` records `conditional_call` of
    // `_ll_list_resize_hint_really`. The look_inside_iff public name is
    // residual when capacity is not constant. Bind the word-ABI
    // `__majit_call_target_*` adapter (`dont_look_inside` / `getfunctionptr`
    // residual entry), not the raw Rust `unsafe fn` — residual CondCall
    // passes one i64 per slot.
    cpa3!(
        &mut entries,
        "pyre_object::listobject::ll_list_obj_resize_hint_really",
        "pyre_object::ll_list_obj_resize_hint_really",
        pyre_object::listobject::__majit_call_target_ll_list_obj_resize_hint_really,
    );
    cp3!(
        &mut entries,
        "pyre_object::rlist::ll_list_resize_hint_really",
        pyre_object::rlist::__majit_call_target_ll_list_resize_hint_really,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::ll_list_int_resize_hint_really",
        "pyre_object::ll_list_int_resize_hint_really",
        pyre_object::listobject::__majit_call_target_ll_list_int_resize_hint_really,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::ll_list_float_resize_hint_really",
        "pyre_object::ll_list_float_resize_hint_really",
        pyre_object::listobject::__majit_call_target_ll_list_float_resize_hint_really,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::ll_list_ascii_resize_hint_really",
        "pyre_object::ll_list_ascii_resize_hint_really",
        pyre_object::listobject::__majit_call_target_ll_list_ascii_resize_hint_really,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::ll_list_bytes_resize_hint_really",
        "pyre_object::ll_list_bytes_resize_hint_really",
        pyre_object::listobject::__majit_call_target_ll_list_bytes_resize_hint_really,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::w_list_reserve_for_extend",
        "pyre_object::w_list_reserve_for_extend",
        pyre_object::listobject::__majit_call_target_w_list_reserve_for_extend,
    );
    up2!(
        &mut entries,
        "pyre_object::W_ListObject::object_push",
        pyre_object::W_ListObject::object_push,
    );
    // Charon method graphs keep the defining module
    // (`listobject::W_ListObject::object_push`). The 2-segment key above is
    // `fnaddr_for_target`'s `CallTarget::Method` fallback; the 3-segment key
    // is what `get_jitcode` resolves for that graph.
    up2!(
        &mut entries,
        "pyre_object::listobject::W_ListObject::object_push",
        pyre_object::W_ListObject::object_push,
    );
    // The same resume needs the jitcode *shells* it inline-calls to carry a
    // real address: `blackhole.py bhimpl_inline_call_ir_v bhimpl_inline_call_*` calls
    // `cpu.bh_call_*(adr2int(jitcode.fnaddr), ...)`, so a shell minted with
    // `symbolic_fnaddr_for_path` is uncallable the same way.  `w_list_append`
    // is the fold's descended body and `w_list_len` its length probe.
    upa2!(
        &mut entries,
        "pyre_object::listobject::w_list_append",
        "pyre_object::w_list_append",
        pyre_object::listobject::w_list_append,
    );
    // Transparent list helpers the fold inline-calls. `call.py
    // getfunctionptr(graph)` is `JitCode.fnaddr`; an unpublished shell
    // keeps `symbolic_fnaddr_for_path` and `bhimpl_inline_call_*` joins
    // the callee's whole-body abort. Bind a word-ABI adapter whenever
    // the Rust item is not i64 (`prepare_list_ref_store` `call_indirect`
    // note): `usize`/`bool`/`&mut`/`&PyType` are i32 or a reference on
    // wasm32, while residual descrs are i64 words.
    upa2!(
        &mut entries,
        "pyre_object::listobject::w_list_append_inner",
        "pyre_object::w_list_append_inner",
        pyre_object::listobject::w_list_append_inner,
    );
    upa2!(
        &mut entries,
        "pyre_object::listobject::w_list_append_preallocated",
        "pyre_object::w_list_append_preallocated",
        pyre_object::listobject::w_list_append_preallocated,
    );
    p0!(
        &mut entries,
        "pyre_object::gil_ready::gil_ready_word",
        pyre_object::gil_ready::gil_ready_word,
    );
    p0!(
        &mut entries,
        "pyre_object::gil_ready::gil_disabled_word",
        pyre_object::gil_ready::gil_disabled_word,
    );
    cpa1!(
        &mut entries,
        "listobject::W_ListObject::live_len",
        "pyre_object::listobject::W_ListObject::live_len",
        w_list_live_len_word,
    );
    cpa1!(
        &mut entries,
        "pyre_object::listobject::is_plain_int1",
        "pyre_object::is_plain_int1",
        is_plain_int1_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::pyobject::is_exact_type",
        "pyre_object::is_exact_type",
        is_exact_type_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::switch_to_correct_strategy",
        "pyre_object::switch_to_correct_strategy",
        switch_to_correct_strategy_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::ll_list_int_resize_ge",
        "pyre_object::ll_list_int_resize_ge",
        ll_list_int_resize_ge_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::ll_list_float_resize_ge",
        "pyre_object::ll_list_float_resize_ge",
        ll_list_float_resize_ge_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::ll_list_ascii_resize_ge",
        "pyre_object::ll_list_ascii_resize_ge",
        ll_list_ascii_resize_ge_word,
    );
    cpa2!(
        &mut entries,
        "pyre_object::listobject::ll_list_obj_resize_ge",
        "pyre_object::ll_list_obj_resize_ge",
        ll_list_obj_resize_ge_word,
    );
    // Guard-failure resume walks `w_list_append` from pc 15 and inlines
    // `w_list_append_inner`. `blackhole.py bhimpl_inline_call_*` then needs
    // a callable `jitcode.fnaddr` (`call.py getfunctionptr(graph)`); a
    // `symbolic_fnaddr_for_path` hash aborts the bridge. The inner body's
    // remaining callees after `switch/id` are the same residual surface.
    upa1!(
        &mut entries,
        "pyre_object::listobject::w_list_lock_release",
        "pyre_object::w_list_lock_release",
        pyre_object::listobject::w_list_lock_release,
    );
    upa1!(
        &mut entries,
        "pyre_object::listobject::plain_int_w",
        "pyre_object::plain_int_w",
        pyre_object::listobject::plain_int_w,
    );
    upa1!(
        &mut entries,
        "pyre_object::floatobject::w_float_get_value",
        "pyre_object::w_float_get_value",
        pyre_object::floatobject::w_float_get_value,
    );
    upa1!(
        &mut entries,
        "pyre_object::bytesobject::w_bytes_block",
        "pyre_object::w_bytes_block",
        pyre_object::bytesobject::w_bytes_block,
    );
    upa1!(
        &mut entries,
        "pyre_object::unicodeobject::w_str_storage",
        "pyre_object::w_str_storage",
        pyre_object::unicodeobject::w_str_storage,
    );
    // Bool strategy gates: `descr.py CallDescr.create_call_stub` widens
    // RESULT to Signed. A raw `-> bool` target defines only `al` on SysV
    // x86_64 (`bh_try_gc_owns_object`).
    cpa1!(
        &mut entries,
        "pyre_object::listobject::is_float_strategy_item",
        "pyre_object::is_float_strategy_item",
        is_float_strategy_item_word,
    );
    cpa1!(
        &mut entries,
        "pyre_object::listobject::is_bytes_strategy_item",
        "pyre_object::is_bytes_strategy_item",
        is_bytes_strategy_item_word,
    );
    cpa1!(
        &mut entries,
        "pyre_object::listobject::is_ascii_strategy_item",
        "pyre_object::is_ascii_strategy_item",
        is_ascii_strategy_item_word,
    );
    // `int_or_float_encode_item` / `int_or_float_encode_int` return
    // `Option<i64>`. The jitcode boxes that as a GcRef (`new` +
    // discriminant `setfield_gc_i` + `ref_return`); the native item is
    // two registers with no pointer niche (`ResidualRet`). Publishing
    // either the raw fn or a one-word adapter would return the Some
    // discriminant, not a boxed option. `option::Option::is_some` on that
    // GcRef is the same graph. Leave them symbolic; residualize of the
    // now-callable inner shell does not interpret those bodies.

    // The fold descends the Option-returning Rust body. Residual/blackhole
    // calls use the one-word bridges: `Option<PyObjectRef>` has no pointer
    // niche, so the raw function would return the Some discriminant.
    cpa1!(
        &mut entries,
        "pyre_object::listobject::w_list_pop_end_inner",
        "pyre_object::w_list_pop_end_inner",
        w_list_pop_end_inner_word,
    );
    cpa1!(
        &mut entries,
        "pyre_object::listobject::w_list_pop_end",
        "pyre_object::w_list_pop_end",
        w_list_pop_end_word,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::w_list_pop_inner",
        "pyre_object::w_list_pop_inner",
        w_list_pop_inner_word,
    );
    cpa3!(
        &mut entries,
        "pyre_object::listobject::w_list_pop",
        "pyre_object::w_list_pop",
        w_list_pop_word,
    );
    upa1!(
        &mut entries,
        "pyre_object::listobject::w_list_len",
        "pyre_object::w_list_len",
        pyre_object::listobject::w_list_len,
    );
    upa1!(
        &mut entries,
        "pyre_object::setobject::w_set_len",
        "pyre_object::w_set_len",
        pyre_object::setobject::w_set_len,
    );
    // The cold list strategy dehomogenization `switch_to_object_strategy` bulk
    // re-boxes typed int/float storage into an Object items block via
    // Vec/collect allocation the tracer cannot model. Register it so the hot
    // append/setitem paths that call it resolve the residual to a
    // runtime-patchable address instead of tracing into the transition.
    upa1!(
        &mut entries,
        "pyre_object::listobject::switch_to_object_strategy",
        "pyre_object::switch_to_object_strategy",
        pyre_object::switch_to_object_strategy,
    );
    // What `CPyListStrategy` calls of the C API layer.
    pa1!(
        &mut entries,
        "pyre_object::listobject::cpy_from_ref",
        "pyre_object::cpy_from_ref",
        pyre_object::listobject::cpy_from_ref,
    );
    pa1!(
        &mut entries,
        "pyre_object::listobject::cpy_make_ref",
        "pyre_object::cpy_make_ref",
        pyre_object::listobject::cpy_make_ref,
    );
    pa1!(
        &mut entries,
        "pyre_object::listobject::cpy_decref",
        "pyre_object::cpy_decref",
        pyre_object::listobject::cpy_decref,
    );
    upa1!(
        &mut entries,
        "pyre_object::listobject::cpy_list_clone",
        "pyre_object::cpy_list_clone",
        pyre_object::listobject::cpy_list_clone,
    );
    cpa2!(
        &mut entries,
        "pyre_object::tupleobject::jit_tuple_getitem",
        "pyre_object::jit_tuple_getitem",
        pyre_object::jit_tuple_getitem,
    );
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_concat",
        "pyre_object::jit_str_concat",
        pyre_object::jit_str_concat,
    );
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_repeat",
        "pyre_object::jit_str_repeat",
        pyre_object::jit_str_repeat,
    );
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_contains",
        "pyre_object::jit_str_contains",
        pyre_object::unicodeobject::jit_str_contains,
    );
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_startswith",
        "pyre_object::jit_str_startswith",
        pyre_object::unicodeobject::jit_str_startswith,
    );
    cpa2!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_endswith",
        "pyre_object::jit_str_endswith",
        pyre_object::unicodeobject::jit_str_endswith,
    );
    // `ll_find` / `ll_rfind` / `ll_count`: elidable residuals the
    // `descr_find` / `descr_rfind` / `descr_count` wrappers record.
    // Bounds are already machine ints; the strings stay GC refs. These bind
    // the `__majit_call_target_*` trampoline: the raw fn is
    // `(i32, i32, i64, i64) -> i64` on wasm32, while the residual
    // `call_indirect` is typed `(i64 x 4) -> i64` from the descr.
    cpa4!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_find_bounds",
        "pyre_object::jit_str_find_bounds",
        pyre_object::unicodeobject::__majit_call_target_jit_str_find_bounds,
    );
    cpa4!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_rfind_bounds",
        "pyre_object::jit_str_rfind_bounds",
        pyre_object::unicodeobject::__majit_call_target_jit_str_rfind_bounds,
    );
    cpa4!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_count_bounds",
        "pyre_object::jit_str_count_bounds",
        pyre_object::unicodeobject::__majit_call_target_jit_str_count_bounds,
    );
    cpa2!(
        &mut entries,
        "pyre_object::bytesobject::jit_bytes_contains",
        "pyre_object::jit_bytes_contains",
        pyre_object::bytesobject::jit_bytes_contains,
    );
    cpa2!(
        &mut entries,
        "pyre_object::bytesobject::jit_bytes_contains_byte",
        "pyre_object::jit_bytes_contains_byte",
        pyre_object::bytesobject::jit_bytes_contains_byte,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::listobject::jit_list_contains_int",
        "pyre_interpreter::jit_list_contains_int",
        crate::listobject::jit_list_contains_int,
    );
    cpa2!(
        &mut entries,
        "pyre_object::setobject::jit_int_set_has_key",
        "pyre_object::jit_int_set_has_key",
        pyre_object::setobject::jit_int_set_has_key,
    );
    cpa1!(
        &mut entries,
        "pyre_object::unicodeobject::jit_str_is_true",
        "pyre_object::jit_str_is_true",
        pyre_object::jit_str_is_true,
    );
    cpa1!(
        &mut entries,
        "pyre_object::unicodeobject::jit_int_str",
        "pyre_object::jit_int_str",
        pyre_object::jit_int_str,
    );
    // `jtransform` `int_str_helper` residual of `UnaryOp { op: "str" }` over
    // an Int (`rint.py IntegerRepr.ll_str` → `ll_str.py ll_int2dec`).  The
    // crate-root alias is the `CallTarget::function_path(["jit_ll_int2dec"])`
    // spelling the rewrite emits.
    cpa1!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_int2dec",
        "pyre_object::jit_ll_int2dec",
        pyre_object::lowlevel_string::jit_ll_int2dec,
    );
    // `jtransform` `int_hex_helper` residual of `BinOp { op: "mod" }` of
    // `__str_const("%x")` over a uint (`rstr.py do_stringformat` `'x'` →
    // `ll_str.py ll_int2hex(i, False)`).
    cpa1!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_int2hex",
        "pyre_object::jit_ll_int2hex",
        pyre_object::lowlevel_string::jit_ll_int2hex,
    );
    cpa1!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_str_from_rust_string",
        "pyre_object::jit_ll_str_from_rust_string",
        pyre_object::lowlevel_string::jit_ll_str_from_rust_string,
    );
    cpa1!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_str_from_owned_rust_string",
        "pyre_object::jit_ll_str_from_owned_rust_string",
        pyre_object::lowlevel_string::jit_ll_str_from_owned_rust_string,
    );
    // `rgc.ll_shrink_array` residual target for the StringBuilder `build` tree
    // (`_handle_rgc_call` rewrites the oopspec residual to `["jit_ll_shrink_array"]`).
    // The non-virtual shrink reallocs a raw low-level string down to its final
    // length; the virtual path is folded by `opt_call_shrink_array` and never
    // calls this.
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_strconcat",
        "pyre_object::jit_ll_strconcat",
        pyre_object::lowlevel_string::jit_ll_strconcat,
    );
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_streq",
        "pyre_object::jit_ll_streq",
        pyre_object::lowlevel_string::jit_ll_streq,
    );
    // Residual of `rutf8.first_non_ascii_char` over an rstr `STR` and over a
    // `(ptr, len)` byte window (`ll_first_non_ascii_char__u8_window`).
    cp1!(
        &mut entries,
        "ll_first_non_ascii_char",
        pyre_object::lowlevel_string::jit_ll_first_non_ascii_char,
    );
    cp2!(
        &mut entries,
        "ll_first_non_ascii_char__u8_window",
        pyre_object::lowlevel_string::jit_ll_first_non_ascii_char_window,
    );
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_strcmp",
        "pyre_object::jit_ll_strcmp",
        pyre_object::lowlevel_string::jit_ll_strcmp,
    );
    // `jtransform.py _handle_stroruni_call` registers these beside
    // `stroruni.equal` through `_register_extra_helper` →
    // `support.builtin_func_for_spec`. The host publishes
    // `specialized_helper_leaf` labels so STR and UNICODE share the
    // same `str.eq_*` oopspec names with distinct bodies.
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_checknull__rpy_stringPtr_Signed_Signed_rpy_stringPtr",
        pyre_object::lowlevel_string::jit_ll_str_eq_slice_checknull,
    );
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_checknull__rpy_unicodePtr_Signed_Signed_rpy_unicodePtr",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_slice_checknull,
    );
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_nonnull__rpy_stringPtr_Signed_Signed_rpy_stringPtr",
        pyre_object::lowlevel_string::jit_ll_str_eq_slice_nonnull,
    );
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_nonnull__rpy_unicodePtr_Signed_Signed_rpy_unicodePtr",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_slice_nonnull,
    );
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_char__rpy_stringPtr_Signed_Signed_Char",
        pyre_object::lowlevel_string::jit_ll_str_eq_slice_char,
    );
    cp4!(
        &mut entries,
        "_ll_4_str_eq_slice_char__rpy_unicodePtr_Signed_Signed_UniChar",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_slice_char,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_nonnull__rpy_stringPtr_rpy_stringPtr",
        pyre_object::lowlevel_string::jit_ll_str_eq_nonnull,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_nonnull__rpy_unicodePtr_rpy_unicodePtr",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_nonnull,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_nonnull_char__rpy_stringPtr_Char",
        pyre_object::lowlevel_string::jit_ll_str_eq_nonnull_char,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_nonnull_char__rpy_unicodePtr_UniChar",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_nonnull_char,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_checknull_char__rpy_stringPtr_Char",
        pyre_object::lowlevel_string::jit_ll_str_eq_checknull_char,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_checknull_char__rpy_unicodePtr_UniChar",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_checknull_char,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_lengthok__rpy_stringPtr_rpy_stringPtr",
        pyre_object::lowlevel_string::jit_ll_str_eq_lengthok,
    );
    cp2!(
        &mut entries,
        "_ll_2_str_eq_lengthok__rpy_unicodePtr_rpy_unicodePtr",
        pyre_object::lowlevel_string::jit_ll_unicode_eq_lengthok,
    );
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_str_mul",
        "pyre_object::jit_ll_str_mul",
        pyre_object::lowlevel_string::jit_ll_str_mul,
    );
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_char_mul",
        "pyre_object::jit_ll_char_mul",
        pyre_object::lowlevel_string::jit_ll_char_mul,
    );
    pa3!(
        &mut entries,
        "pyre_object::lowlevel_string::_ll_stringslice",
        "pyre_object::_ll_stringslice",
        pyre_object::lowlevel_string::_ll_stringslice,
    );
    pa2!(
        &mut entries,
        "pyre_object::unicodeobject::next_codepoint_pos_dont_look_inside",
        "pyre_object::next_codepoint_pos_dont_look_inside",
        pyre_object::unicodeobject::next_codepoint_pos_dont_look_inside,
    );
    cpa2!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_ll_shrink_array",
        "pyre_object::jit_ll_shrink_array",
        pyre_object::lowlevel_string::jit_ll_shrink_array,
    );
    // Word-only Acquire readers of the runtime-assigned GC type ids.
    // Each body is `AtomicU32::load(Acquire)` of a process-global cell
    // and a return of that `u32`; the id is published at run time by
    // `pyre-jit::eval` `build_gc`, so the residual must call the
    // function rather than bake a translation-time constant.  `u32` is
    // in `residual_scalar!`.
    pa0!(
        &mut entries,
        "pyre_object::lowlevel_string::lowlevel_str_gc_type_id",
        "pyre_object::lowlevel_str_gc_type_id",
        pyre_object::lowlevel_string::lowlevel_str_gc_type_id,
    );
    pa0!(
        &mut entries,
        "pyre_object::lowlevel_string::lowlevel_unicode_gc_type_id",
        "pyre_object::lowlevel_unicode_gc_type_id",
        pyre_object::lowlevel_string::lowlevel_unicode_gc_type_id,
    );
    pa0!(
        &mut entries,
        "pyre_object::rbuilder::stringbuilder_gc_type_id",
        "pyre_object::stringbuilder_gc_type_id",
        pyre_object::rbuilder::stringbuilder_gc_type_id,
    );
    pa0!(
        &mut entries,
        "pyre_object::rbuilder::stringpiece_gc_type_id",
        "pyre_object::stringpiece_gc_type_id",
        pyre_object::rbuilder::stringpiece_gc_type_id,
    );
    // `rgc.ll_arraymove` / `list.ll_arraymove` keeps PyPy's four-argument
    // residual ABI. The target recovers the registered array token from the
    // GC TYPE_INFO row, runs the before-move barrier for reference items, and
    // performs overlap-safe raw memmove.
    cpa4!(
        &mut entries,
        "pyre_object::object_array::jit_ll_arraymove",
        "pyre_object::jit_ll_arraymove",
        pyre_object::object_array::jit_ll_arraymove,
    );
    // `rgc.ll_arraycopy` / `list.ll_arraycopy` keeps PyPy's five-argument
    // residual ABI. `_handle_list_call` retargets the oopspec residual to
    // `["jit_ll_arraycopy"]`. An erased (`PyObjectRef`) ARRAY residual
    // `direct_call`s this same name (`functionptr_with_external_name`).
    cpa5!(
        &mut entries,
        "pyre_object::object_array::jit_ll_arraycopy",
        "pyre_object::jit_ll_arraycopy",
        pyre_object::object_array::jit_ll_arraycopy,
    );
    // `llmemory.raw_memcopy` is not a jitcode op (`misc.py
    // _raw_memcopy_opaque`). Skip-spine `copy_nonoverlapping` of a
    // non-one-word item residual-calls this helper.
    cpa3!(
        &mut entries,
        "pyre_object::lowlevel_string::jit_raw_memcopy",
        "pyre_object::jit_raw_memcopy",
        pyre_object::lowlevel_string::jit_raw_memcopy,
    );
    // BINARY_SLICE / getitem_list list arm: locked wrappers, lock-free
    // inners, per-ARRAY `ll_listslice_startstop` bodies, and the stepped
    // `getslice` bodies and their `_fill_in_with_sliced_items` residuals. Word ABI so a declined helper
    // walk residualizes through `jitcode.fnaddr`. The raw helpers take
    // `PyObjectRef`/`usize`/`i64`, which are i32 on wasm32; `call_indirect`
    // is typed from the descr as i64 words.
    {
        macro_rules! listslice_word {
            ($name:ident, $target:path) => {
                extern "C" fn $name(obj: i64, start: i64, n: i64) -> i64 {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe {
                        $target(obj as pyre_object::PyObjectRef, start as usize, n as usize) as i64
                    }
                }
            };
        }
        macro_rules! getslice_step_word {
            ($name:ident, $target:path) => {
                extern "C" fn $name(obj: i64, start: i64, step: i64, length: i64) -> i64 {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe { $target(obj as pyre_object::PyObjectRef, start, step, length) as i64 }
                }
            };
        }
        macro_rules! listfill_word {
            ($name:ident, $target:path, $block:ty) => {
                extern "C" fn $name(dest: i64, src: i64, start: i64, step: i64, length: i64) {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe { $target(dest as *mut $block, src as *mut $block, start, step, length) }
                }
            };
        }
        extern "C" fn w_list_getslice_inner_word(
            obj: i64,
            start: i64,
            stop: i64,
            step: i64,
            length: i64,
        ) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::w_list_getslice_inner_word");
            unsafe {
                pyre_object::listobject::w_list_getslice_inner(
                    obj as pyre_object::PyObjectRef,
                    start,
                    stop,
                    step,
                    length,
                ) as i64
            }
        }
        listslice_word!(ll_listslice_word, pyre_object::listobject::ll_listslice);
        listslice_word!(
            ll_listslice_inner_word,
            pyre_object::listobject::ll_listslice_inner
        );
        listslice_word!(
            ll_listslice_int_word,
            pyre_object::listobject::ll_listslice_int
        );
        listslice_word!(
            ll_listslice_float_word,
            pyre_object::listobject::ll_listslice_float
        );
        listslice_word!(
            ll_listslice_items_word,
            pyre_object::listobject::ll_listslice_items
        );
        getslice_step_word!(
            getslice_step_int_word,
            pyre_object::listobject::getslice_step_int
        );
        listfill_word!(
            fill_in_with_sliced_int_items_word,
            pyre_object::listobject::fill_in_with_sliced_int_items,
            pyre_object::object_array::TypedItemsBlock
        );
        getslice_step_word!(
            getslice_step_float_word,
            pyre_object::listobject::getslice_step_float
        );
        listfill_word!(
            fill_in_with_sliced_float_items_word,
            pyre_object::listobject::fill_in_with_sliced_float_items,
            pyre_object::object_array::FloatItemsBlock
        );
        getslice_step_word!(
            getslice_step_items_word,
            pyre_object::listobject::getslice_step_items
        );
        listfill_word!(
            fill_in_with_sliced_items_word,
            pyre_object::listobject::fill_in_with_sliced_items,
            pyre_object::object_array::ItemsBlock
        );
        extern "C" fn switch_range_to_integer_strategy_word(obj: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::switch_range_to_integer_strategy_word");
            unsafe {
                pyre_object::listobject::switch_range_to_integer_strategy(
                    &mut *(obj as pyre_object::PyObjectRef as *mut pyre_object::W_ListObject),
                ) as i64
            }
        }
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_listslice",
            "pyre_object::ll_listslice",
            ll_listslice_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_listslice_inner",
            "pyre_object::ll_listslice_inner",
            ll_listslice_inner_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_listslice_int",
            "pyre_object::ll_listslice_int",
            ll_listslice_int_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_listslice_float",
            "pyre_object::ll_listslice_float",
            ll_listslice_float_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_listslice_items",
            "pyre_object::ll_listslice_items",
            ll_listslice_items_word,
        );
        cpa4!(
            &mut entries,
            "pyre_object::listobject::getslice_step_int",
            "pyre_object::getslice_step_int",
            getslice_step_int_word,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::fill_in_with_sliced_int_items",
            "pyre_object::fill_in_with_sliced_int_items",
            fill_in_with_sliced_int_items_word,
        );
        cpa4!(
            &mut entries,
            "pyre_object::listobject::getslice_step_float",
            "pyre_object::getslice_step_float",
            getslice_step_float_word,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::fill_in_with_sliced_float_items",
            "pyre_object::fill_in_with_sliced_float_items",
            fill_in_with_sliced_float_items_word,
        );
        cpa4!(
            &mut entries,
            "pyre_object::listobject::getslice_step_items",
            "pyre_object::getslice_step_items",
            getslice_step_items_word,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::fill_in_with_sliced_items",
            "pyre_object::fill_in_with_sliced_items",
            fill_in_with_sliced_items_word,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::w_list_getslice_inner",
            "pyre_object::w_list_getslice_inner",
            w_list_getslice_inner_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::switch_range_to_integer_strategy",
            "pyre_object::switch_range_to_integer_strategy",
            switch_range_to_integer_strategy_word,
        );
    }
    // `W_ListObject.clone` / `.mul` wrappers, inners, and per-ARRAY
    // `ll_copy` / `ll_mul` bodies. Word ABI so a declined helper walk
    // residualizes through `jitcode.fnaddr`, matching `listslice_word`.
    {
        macro_rules! list_word1 {
            ($name:ident, $target:path) => {
                extern "C" fn $name(obj: i64) -> i64 {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe { $target(obj as pyre_object::PyObjectRef) as i64 }
                }
            };
        }
        macro_rules! list_word2 {
            ($name:ident, $target:path) => {
                extern "C" fn $name(obj: i64, factor: i64) -> i64 {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe { $target(obj as pyre_object::PyObjectRef, factor) as i64 }
                }
            };
        }
        list_word1!(w_list_clone_word, pyre_object::listobject::w_list_clone);
        list_word1!(
            w_list_clone_inner_word,
            pyre_object::listobject::w_list_clone_inner
        );
        list_word1!(
            w_list_share_lstorage_word,
            pyre_object::listobject::w_list_share_lstorage
        );
        list_word1!(ll_copy_float_word, pyre_object::listobject::ll_copy_float);
        list_word2!(w_list_mul_word, pyre_object::listobject::w_list_mul);
        list_word2!(
            w_list_mul_inner_word,
            pyre_object::listobject::w_list_mul_inner
        );
        list_word2!(ll_mul_float_word, pyre_object::listobject::ll_mul_float);
        list_word1!(ll_copy_int_word, pyre_object::listobject::ll_copy_int);
        list_word1!(ll_copy_items_word, pyre_object::listobject::ll_copy_items);
        list_word2!(ll_mul_int_word, pyre_object::listobject::ll_mul_int);
        list_word2!(ll_mul_items_word, pyre_object::listobject::ll_mul_items);
        list_word2!(
            w_list_clone_hint_inner_word,
            pyre_object::listobject::w_list_clone_hint_inner
        );
        extern "C" fn w_list_add_word(a: i64, b: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::w_list_add_word");
            unsafe {
                pyre_object::listobject::w_list_add(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                ) as i64
            }
        }
        extern "C" fn w_list_add_inner_word(a: i64, b: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::w_list_add_inner_word");
            unsafe {
                pyre_object::listobject::w_list_add_inner(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                ) as i64
            }
        }
        extern "C" fn w_list_extend_from_list_word(a: i64, b: i64) {
            majit_ir::icf_identity!("jit_fnaddr::w_list_extend_from_list_word");
            unsafe {
                pyre_object::listobject::w_list_extend_from_list(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                )
            }
        }
        extern "C" fn w_list_extend_from_list_inner_word(a: i64, b: i64) {
            majit_ir::icf_identity!("jit_fnaddr::w_list_extend_from_list_inner_word");
            unsafe {
                pyre_object::listobject::w_list_extend_from_list_inner(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                )
            }
        }
        extern "C" fn ll_extend_int_word(a: i64, b: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_int_word");
            unsafe {
                pyre_object::listobject::ll_extend_int(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                )
            }
        }
        extern "C" fn ll_extend_int_items_word(list: i64, items: i64, n: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_int_items_word");
            unsafe {
                pyre_object::listobject::ll_extend_int_items(
                    list as pyre_object::PyObjectRef,
                    items as *mut pyre_object::object_array::TypedItemsBlock,
                    n,
                )
            }
        }
        extern "C" fn ll_extend_float_items_word(list: i64, items: i64, n: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_float_items_word");
            unsafe {
                pyre_object::listobject::ll_extend_float_items(
                    list as pyre_object::PyObjectRef,
                    items as *mut _,
                    n,
                )
            }
        }
        extern "C" fn ll_extend_ref_items_word(list: i64, items: i64, n: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_ref_items_word");
            unsafe {
                pyre_object::listobject::ll_extend_ref_items(
                    list as pyre_object::PyObjectRef,
                    items as *mut _,
                    n,
                )
            }
        }
        extern "C" fn getitems_range_int_word(obj: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::getitems_range_int_word");
            unsafe {
                pyre_object::listobject::getitems_range_int(obj as pyre_object::PyObjectRef) as i64
            }
        }
        extern "C" fn int_2_float_or_int_word(obj: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::int_2_float_or_int_word");
            unsafe {
                pyre_object::listobject::int_2_float_or_int(obj as pyre_object::PyObjectRef) as i64
            }
        }
        extern "C" fn float_2_float_or_int_word(obj: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::float_2_float_or_int_word");
            unsafe {
                pyre_object::listobject::float_2_float_or_int(obj as pyre_object::PyObjectRef)
                    as i64
            }
        }
        extern "C" fn ll_inplace_mul_int_word(list: i64, factor: i64, overallocate: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_inplace_mul_int_word");
            unsafe {
                pyre_object::listobject::ll_inplace_mul_int(
                    list as pyre_object::PyObjectRef,
                    factor,
                    overallocate != 0,
                )
            }
        }
        extern "C" fn ll_inplace_mul_float_word(list: i64, factor: i64, overallocate: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_inplace_mul_float_word");
            unsafe {
                pyre_object::listobject::ll_inplace_mul_float(
                    list as pyre_object::PyObjectRef,
                    factor,
                    overallocate != 0,
                )
            }
        }
        extern "C" fn ll_inplace_mul_items_word(list: i64, factor: i64, overallocate: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_inplace_mul_items_word");
            unsafe {
                pyre_object::listobject::ll_inplace_mul_items(
                    list as pyre_object::PyObjectRef,
                    factor,
                    overallocate != 0,
                )
            }
        }
        extern "C" fn w_list_inplace_mul_word(list: i64, factor: i64) {
            majit_ir::icf_identity!("jit_fnaddr::w_list_inplace_mul_word");
            unsafe {
                pyre_object::listobject::w_list_inplace_mul(
                    list as pyre_object::PyObjectRef,
                    factor,
                )
            }
        }
        extern "C" fn w_list_inplace_mul_inner_word(list: i64, factor: i64) {
            majit_ir::icf_identity!("jit_fnaddr::w_list_inplace_mul_inner_word");
            unsafe {
                pyre_object::listobject::w_list_inplace_mul_inner(
                    list as pyre_object::PyObjectRef,
                    factor,
                )
            }
        }
        extern "C" fn w_list_temporarily_as_objects_word(obj: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::w_list_temporarily_as_objects_word");
            unsafe {
                pyre_object::listobject::w_list_temporarily_as_objects(
                    obj as pyre_object::PyObjectRef,
                ) as i64
            }
        }
        macro_rules! list_block_word {
            ($name:ident, $target:path) => {
                extern "C" fn $name(list_w: i64) -> i64 {
                    majit_ir::icf_identity!(concat!("jit_fnaddr::", stringify!($name)));
                    unsafe { $target(list_w as *mut pyre_object::object_array::ItemsBlock) as i64 }
                }
            };
        }
        list_block_word!(
            w_list_from_list_w_word,
            pyre_object::listobject::w_list_from_list_w
        );
        list_block_word!(
            get_strategy_from_list_object_int_word,
            pyre_object::listobject::_get_strategy_from_list_object_int
        );
        list_block_word!(
            get_strategy_from_list_object_float_word,
            pyre_object::listobject::_get_strategy_from_list_object_float
        );
        list_block_word!(
            get_strategy_from_list_object_bytes_word,
            pyre_object::listobject::_get_strategy_from_list_object_bytes
        );
        list_block_word!(
            get_strategy_from_list_object_unicode_word,
            pyre_object::listobject::_get_strategy_from_list_object_unicode
        );
        list_block_word!(
            get_strategy_from_list_object_int_or_float_word,
            pyre_object::listobject::_get_strategy_from_list_object_int_or_float
        );
        list_block_word!(
            get_strategy_from_list_object_int_trampoline_word,
            pyre_object::listobject::_get_strategy_from_list_object_int_trampoline
        );
        list_block_word!(
            get_strategy_from_list_object_float_trampoline_word,
            pyre_object::listobject::_get_strategy_from_list_object_float_trampoline
        );
        list_block_word!(
            get_strategy_from_list_object_bytes_trampoline_word,
            pyre_object::listobject::_get_strategy_from_list_object_bytes_trampoline
        );
        list_block_word!(
            get_strategy_from_list_object_unicode_trampoline_word,
            pyre_object::listobject::_get_strategy_from_list_object_unicode_trampoline
        );
        list_block_word!(
            get_strategy_from_list_object_int_or_float_trampoline_word,
            pyre_object::listobject::_get_strategy_from_list_object_int_or_float_trampoline
        );
        list_block_word!(wraptuple_word, pyre_object::tupleobject::wraptuple);
        extern "C" fn ll_extend_float_word(a: i64, b: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_float_word");
            unsafe {
                pyre_object::listobject::ll_extend_float(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                )
            }
        }
        extern "C" fn ll_extend_items_word(a: i64, b: i64) {
            majit_ir::icf_identity!("jit_fnaddr::ll_extend_items_word");
            unsafe {
                pyre_object::listobject::ll_extend_items(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                )
            }
        }
        extern "C" fn copy_into_word(a: i64, b: i64, c: i64) {
            majit_ir::icf_identity!("jit_fnaddr::copy_into_word");
            unsafe {
                pyre_object::listobject::copy_into(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                    c as usize,
                )
            }
        }
        extern "C" fn copy_into_int_word(a: i64, b: i64, c: i64) {
            majit_ir::icf_identity!("jit_fnaddr::copy_into_int_word");
            unsafe {
                pyre_object::listobject::copy_into_int(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                    c as usize,
                )
            }
        }
        extern "C" fn copy_into_float_word(a: i64, b: i64, c: i64) {
            majit_ir::icf_identity!("jit_fnaddr::copy_into_float_word");
            unsafe {
                pyre_object::listobject::copy_into_float(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                    c as usize,
                )
            }
        }
        extern "C" fn copy_into_items_word(a: i64, b: i64, c: i64) {
            majit_ir::icf_identity!("jit_fnaddr::copy_into_items_word");
            unsafe {
                pyre_object::listobject::copy_into_items(
                    a as pyre_object::PyObjectRef,
                    b as pyre_object::PyObjectRef,
                    c as usize,
                )
            }
        }
        extern "C" fn list_resize_target_word(a: i64, b: i64, c: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::list_resize_target_word");
            pyre_object::listobject::list_resize_target(a as usize, b as usize, c as usize) as i64
        }
        extern "C" fn ll_alloc_and_set_int_word(count: i64, item: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::ll_alloc_and_set_int_word");
            unsafe { pyre_object::listobject::ll_alloc_and_set_int(count, item) as i64 }
        }
        // An `'f'` argument arrives in a float register.
        extern "C" fn ll_alloc_and_set_float_word(count: i64, item: f64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::ll_alloc_and_set_float_word");
            unsafe { pyre_object::listobject::ll_alloc_and_set_float(count, item) as i64 }
        }
        extern "C" fn ll_alloc_and_set_nonnull_float_word(count: i64, item: f64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::ll_alloc_and_set_nonnull_float_word");
            unsafe { pyre_object::listobject::ll_alloc_and_set_nonnull_float(count, item) as i64 }
        }
        extern "C" fn ll_alloc_and_set_items_word(count: i64, item: i64) -> i64 {
            majit_ir::icf_identity!("jit_fnaddr::ll_alloc_and_set_items_word");
            unsafe {
                pyre_object::listobject::ll_alloc_and_set_items(
                    count,
                    item as pyre_object::PyObjectRef,
                ) as i64
            }
        }
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_clone",
            "pyre_object::w_list_clone",
            w_list_clone_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_clone_inner",
            "pyre_object::w_list_clone_inner",
            w_list_clone_inner_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_share_lstorage",
            "pyre_object::w_list_share_lstorage",
            w_list_share_lstorage_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::ll_copy_float",
            "pyre_object::ll_copy_float",
            ll_copy_float_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_mul",
            "pyre_object::w_list_mul",
            w_list_mul_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_mul_inner",
            "pyre_object::w_list_mul_inner",
            w_list_mul_inner_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_mul_float",
            "pyre_object::ll_mul_float",
            ll_mul_float_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::ll_copy_int",
            "pyre_object::ll_copy_int",
            ll_copy_int_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::ll_copy_items",
            "pyre_object::ll_copy_items",
            ll_copy_items_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_mul_int",
            "pyre_object::ll_mul_int",
            ll_mul_int_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_mul_items",
            "pyre_object::ll_mul_items",
            ll_mul_items_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_clone_hint_inner",
            "pyre_object::w_list_clone_hint_inner",
            w_list_clone_hint_inner_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_add",
            "pyre_object::w_list_add",
            w_list_add_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_add_inner",
            "pyre_object::w_list_add_inner",
            w_list_add_inner_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_extend_from_list",
            "pyre_object::w_list_extend_from_list",
            w_list_extend_from_list_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_extend_from_list_inner",
            "pyre_object::w_list_extend_from_list_inner",
            w_list_extend_from_list_inner_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_extend_int",
            "pyre_object::ll_extend_int",
            ll_extend_int_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_extend_int_items",
            "pyre_object::ll_extend_int_items",
            ll_extend_int_items_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_extend_float_items",
            "pyre_object::ll_extend_float_items",
            ll_extend_float_items_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_extend_ref_items",
            "pyre_object::ll_extend_ref_items",
            ll_extend_ref_items_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::getitems_range_int",
            "pyre_object::getitems_range_int",
            getitems_range_int_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::int_2_float_or_int",
            "pyre_object::int_2_float_or_int",
            int_2_float_or_int_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::float_2_float_or_int",
            "pyre_object::float_2_float_or_int",
            float_2_float_or_int_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_inplace_mul_int",
            "pyre_object::ll_inplace_mul_int",
            ll_inplace_mul_int_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_inplace_mul_float",
            "pyre_object::ll_inplace_mul_float",
            ll_inplace_mul_float_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::ll_inplace_mul_items",
            "pyre_object::ll_inplace_mul_items",
            ll_inplace_mul_items_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_inplace_mul",
            "pyre_object::w_list_inplace_mul",
            w_list_inplace_mul_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::w_list_inplace_mul_inner",
            "pyre_object::w_list_inplace_mul_inner",
            w_list_inplace_mul_inner_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_getitems",
            "pyre_object::w_list_getitems",
            pyre_object::listobject::__majit_call_target_w_list_getitems,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_from_list_w",
            "pyre_object::w_list_from_list_w",
            w_list_from_list_w_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::tupleobject::wraptuple",
            "pyre_object::wraptuple",
            wraptuple_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_int",
            "pyre_object::_get_strategy_from_list_object_int",
            get_strategy_from_list_object_int_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_int_trampoline",
            "pyre_object::_get_strategy_from_list_object_int_trampoline",
            get_strategy_from_list_object_int_trampoline_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_float",
            "pyre_object::_get_strategy_from_list_object_float",
            get_strategy_from_list_object_float_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_float_trampoline",
            "pyre_object::_get_strategy_from_list_object_float_trampoline",
            get_strategy_from_list_object_float_trampoline_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_bytes",
            "pyre_object::_get_strategy_from_list_object_bytes",
            get_strategy_from_list_object_bytes_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_bytes_trampoline",
            "pyre_object::_get_strategy_from_list_object_bytes_trampoline",
            get_strategy_from_list_object_bytes_trampoline_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_unicode",
            "pyre_object::_get_strategy_from_list_object_unicode",
            get_strategy_from_list_object_unicode_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_unicode_trampoline",
            "pyre_object::_get_strategy_from_list_object_unicode_trampoline",
            get_strategy_from_list_object_unicode_trampoline_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_int_or_float",
            "pyre_object::_get_strategy_from_list_object_int_or_float",
            get_strategy_from_list_object_int_or_float_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_get_strategy_from_list_object_int_or_float_trampoline",
            "pyre_object::_get_strategy_from_list_object_int_or_float_trampoline",
            get_strategy_from_list_object_int_or_float_trampoline_word,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_init_from_list_w_int",
            "pyre_object::_init_from_list_w_int",
            pyre_object::listobject::__majit_call_target__init_from_list_w_int,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_init_from_list_w_int_or_float",
            "pyre_object::_init_from_list_w_int_or_float",
            pyre_object::listobject::__majit_call_target__init_from_list_w_int_or_float,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_init_from_list_w_float",
            "pyre_object::_init_from_list_w_float",
            pyre_object::listobject::__majit_call_target__init_from_list_w_float,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_init_from_list_w_bytes",
            "pyre_object::_init_from_list_w_bytes",
            pyre_object::listobject::__majit_call_target__init_from_list_w_bytes,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::_init_from_list_w_ascii",
            "pyre_object::_init_from_list_w_ascii",
            pyre_object::listobject::__majit_call_target__init_from_list_w_ascii,
        );
        cpa1!(
            &mut entries,
            "pyre_object::listobject::w_list_temporarily_as_objects",
            "pyre_object::w_list_temporarily_as_objects",
            w_list_temporarily_as_objects_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_extend_float",
            "pyre_object::ll_extend_float",
            ll_extend_float_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_extend_items",
            "pyre_object::ll_extend_items",
            ll_extend_items_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::copy_into",
            "pyre_object::copy_into",
            copy_into_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::copy_into_int",
            "pyre_object::copy_into_int",
            copy_into_int_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::copy_into_float",
            "pyre_object::copy_into_float",
            copy_into_float_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::copy_into_items",
            "pyre_object::copy_into_items",
            copy_into_items_word,
        );
        cpa3!(
            &mut entries,
            "pyre_object::listobject::list_resize_target",
            "pyre_object::list_resize_target",
            list_resize_target_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_int",
            "pyre_object::ll_alloc_and_set_int",
            ll_alloc_and_set_int_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_float",
            "pyre_object::ll_alloc_and_set_float",
            ll_alloc_and_set_float_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_items",
            "pyre_object::ll_alloc_and_set_items",
            ll_alloc_and_set_items_word,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::ll_mul_loop_int",
            "pyre_object::ll_mul_loop_int",
            pyre_object::listobject::__majit_call_target_ll_mul_loop_int,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::ll_mul_loop_float",
            "pyre_object::ll_mul_loop_float",
            pyre_object::listobject::__majit_call_target_ll_mul_loop_float,
        );
        cpa5!(
            &mut entries,
            "pyre_object::listobject::ll_mul_loop_items",
            "pyre_object::ll_mul_loop_items",
            pyre_object::listobject::__majit_call_target_ll_mul_loop_items,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_nonnull_int",
            "pyre_object::ll_alloc_and_set_nonnull_int",
            pyre_object::listobject::__majit_call_target_ll_alloc_and_set_nonnull_int,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_nonnull_float",
            "pyre_object::ll_alloc_and_set_nonnull_float",
            ll_alloc_and_set_nonnull_float_word,
        );
        cpa2!(
            &mut entries,
            "pyre_object::listobject::ll_alloc_and_set_nonnull_items",
            "pyre_object::ll_alloc_and_set_nonnull_items",
            pyre_object::listobject::__majit_call_target_ll_alloc_and_set_nonnull_items,
        );
    }
    // `ll_math.py` C llexternals, under the `ll_math::math_*` / crate-root
    // alias paths the front retargets the Opaque `f64` methods to. Float
    // `**` and `%` reach them without the `math` module.
    {
        use majit_rlib::lltypesystem::module::ll_math as m;
        let unary: [(&'static str, &'static str, extern "C" fn(f64) -> f64); 22] = [
            ("ll_math::math_floor", "math_floor", m::math_floor),
            ("ll_math::math_ceil", "math_ceil", m::math_ceil),
            ("ll_math::math_log", "math_log", m::math_log),
            ("ll_math::math_log10", "math_log10", m::math_log10),
            ("ll_math::math_log1p", "math_log1p", m::math_log1p),
            ("ll_math::math_exp", "math_exp", m::math_exp),
            ("ll_math::math_exp2", "math_exp2", m::math_exp2),
            ("ll_math::math_expm1", "math_expm1", m::math_expm1),
            ("ll_math::math_sqrt", "math_sqrt", m::math_sqrt),
            ("ll_math::math_cbrt", "math_cbrt", m::math_cbrt),
            ("ll_math::math_sin", "math_sin", m::math_sin),
            ("ll_math::math_cos", "math_cos", m::math_cos),
            ("ll_math::math_tan", "math_tan", m::math_tan),
            ("ll_math::math_asin", "math_asin", m::math_asin),
            ("ll_math::math_acos", "math_acos", m::math_acos),
            ("ll_math::math_atan", "math_atan", m::math_atan),
            ("ll_math::math_sinh", "math_sinh", m::math_sinh),
            ("ll_math::math_cosh", "math_cosh", m::math_cosh),
            ("ll_math::math_tanh", "math_tanh", m::math_tanh),
            ("ll_math::math_asinh", "math_asinh", m::math_asinh),
            ("ll_math::math_acosh", "math_acosh", m::math_acosh),
            ("ll_math::math_atanh", "math_atanh", m::math_atanh),
        ];
        for (module_path, root_path, f) in unary {
            cpa1!(&mut entries, module_path, root_path, f);
        }
        let binary: [(&'static str, &'static str, extern "C" fn(f64, f64) -> f64); 5] = [
            ("ll_math::math_hypot", "math_hypot", m::math_hypot),
            ("ll_math::math_atan2", "math_atan2", m::math_atan2),
            ("ll_math::math_copysign", "math_copysign", m::math_copysign),
            ("ll_math::math_pow", "math_pow", m::math_pow),
            ("ll_math::math_fmod", "math_fmod", m::math_fmod),
        ];
        for (module_path, root_path, f) in binary {
            cpa2!(&mut entries, module_path, root_path, f);
        }
    }
    // Fixed-size `lltype.malloc(STRUCT, flavor='raw')` / `lltype.free`.
    // `jtransform.py _rewrite_raw_malloc` residualizes the malloc as a direct
    // call of `ll_raw_malloc_fixedsize` (the `_zero` helper when `zero=True`).
    // `jtransform.py rewrite_op_free` residualizes `ll_raw_free` as `raw_free`.
    // The helpers are word-ABI `extern "C"` (`i64` in, `i64` or void out).
    // `usize` is i32 on wasm32, and `call_indirect` requires this signature.
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize",
        "majit_rlib::ll_raw_malloc_fixedsize",
        majit_rlib::rffi::ll_raw_malloc_fixedsize,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_zero",
        "majit_rlib::ll_raw_malloc_fixedsize_zero",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_zero,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_add_memory_pressure",
        "majit_rlib::ll_raw_malloc_fixedsize_add_memory_pressure",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_add_memory_pressure,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_add_memory_pressure",
        "majit_rlib::ll_raw_malloc_fixedsize_zero_add_memory_pressure",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_add_memory_pressure,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_no_track_allocation",
        "majit_rlib::ll_raw_malloc_fixedsize_no_track_allocation",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_no_track_allocation,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_no_track_allocation",
        "majit_rlib::ll_raw_malloc_fixedsize_zero_no_track_allocation",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_no_track_allocation,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_add_memory_pressure_no_track_allocation",
        "majit_rlib::ll_raw_malloc_fixedsize_add_memory_pressure_no_track_allocation",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_add_memory_pressure_no_track_allocation,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_add_memory_pressure_no_track_allocation",
        "majit_rlib::ll_raw_malloc_fixedsize_zero_add_memory_pressure_no_track_allocation",
        majit_rlib::rffi::ll_raw_malloc_fixedsize_zero_add_memory_pressure_no_track_allocation,
    );
    // `std::alloc::alloc` / `alloc_zeroed`. Size and align are the Layout
    // words. flavor='raw' keeps the `ll_raw_malloc_fixedsize*` rows above.
    cpa2!(
        &mut entries,
        "majit_rlib::rffi::ll_std_alloc",
        "majit_rlib::ll_std_alloc",
        majit_rlib::rffi::ll_std_alloc,
    );
    cpa2!(
        &mut entries,
        "majit_rlib::rffi::ll_std_alloc_zeroed",
        "majit_rlib::ll_std_alloc_zeroed",
        majit_rlib::rffi::ll_std_alloc_zeroed,
    );
    // `std::alloc::dealloc`: the block, then the Layout words.
    cpa3!(
        &mut entries,
        "majit_rlib::rffi::ll_std_dealloc",
        "majit_rlib::ll_std_dealloc",
        majit_rlib::rffi::ll_std_dealloc,
    );
    cpa3!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_varsize",
        "majit_rlib::ll_raw_malloc_varsize",
        majit_rlib::rffi::ll_raw_malloc_varsize,
    );
    cpa3!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_malloc_varsize_zero",
        "majit_rlib::ll_raw_malloc_varsize_zero",
        majit_rlib::rffi::ll_raw_malloc_varsize_zero,
    );
    cpa1!(
        &mut entries,
        "majit_rlib::rffi::ll_raw_free",
        "majit_rlib::ll_raw_free",
        majit_rlib::rffi::ll_raw_free,
    );
    // `alloc_entries` GC success path residualizes `core::ptr::write_bytes`.
    // The trampoline is `write_bytes::<u8>` only; bind the instance path
    // (`getfunctionptr` / `residual_inst_suffix`) so other T cannot share it.
    cpa3_inst!(
        &mut entries,
        "core::ptr::write_bytes",
        "ptr::write_bytes",
        write_bytes_word_jit_abi,
        &["u8"],
    );
    // Fallback `alloc_zeroed` OOM path. After the Layout ctor rewrite the
    // argument is a pointer to `{size, align}` words.
    cpa1!(
        &mut entries,
        "alloc::alloc::handle_alloc_error",
        "handle_alloc_error",
        handle_alloc_error_word_jit_abi,
    );

    if let Some(hooks) = crate::importing::optional_module_hooks() {
        (hooks.publish_fnaddrs)(&mut entries);
    }
    let mut generated_entries: Vec<(i64, i64)> = Vec::new();
    if let Some(rows) = GENERATED_FNADDR_ROWS.get() {
        // A generated row fills a path the hand-written publication left open;
        // the first row for a path wins. Sorted lookups keep this linear in the
        // row count instead of rescanning `entries` per row.
        // Reloc key already holding the real wrapper (`push_abi_unsound_fnaddr`)
        // is replaced with the word-ABI adapter (`getfunctionptr`); the real
        // address stays in the unsound-residual set.
        let rows = rows();
        generated_entries.extend(rows.iter().map(|&(_, entry, function)| (function, entry)));
        let mut published: Vec<(&'static str, usize)> = entries
            .iter()
            .enumerate()
            .map(|(i, &(path, _))| (path, i))
            .collect();
        published.sort_unstable_by_key(|&(path, _)| path);
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&i| rows[i].0);
        let mut keep = vec![false; rows.len()];
        let mut previous: Option<&'static str> = None;
        for i in order {
            let path = rows[i].0;
            if previous == Some(path) {
                continue;
            }
            previous = Some(path);
            match published.binary_search_by_key(&path, |&(p, _)| p) {
                Ok(pub_i) => {
                    let existing_addr = entries[published[pub_i].1].1;
                    if abi_unsound_results.contains(&existing_addr)
                        || abi_unsound_arguments.contains(&existing_addr)
                    {
                        entries[published[pub_i].1].1 = rows[i].1;
                    }
                }
                Err(_) => {
                    keep[i] = true;
                }
            }
        }
        entries.extend(
            rows.into_iter()
                .zip(keep)
                .filter_map(|(row, kept)| kept.then_some((row.0, row.1))),
        );
    }
    // `dont_look_inside` residual append targets for the StringBuilder value:
    // `guess_call_kind` residualizes a call whose leaf is `ll_append_res0` /
    // `ll_append_res_slice` once its native fnaddr is bound. Unlike shrink, these
    // are not retargeted by `jtransform`, so the graph target path is the bare
    // leaf — the crate-root alias leaf must stay un-prefixed (strips to
    // `["ll_append_res0"]`) to satisfy both the leaf-name gate and the
    // `function_fnaddrs.contains_key` lookup; the real symbols carry `jit_`.
    // `jit_ll_build` is the 1-arg residual of `__majit_stringbuilder_build`
    // (`jtransform` retargets the marker onto `["jit_ll_build"]`, matching
    // this crate-root alias). The runtime `ll_build` FunDecl stays `(i64, usize)`.
    cpa1!(
        &mut entries,
        "pyre_object::rbuilder::jit_ll_build",
        "pyre_object::jit_ll_build",
        pyre_object::rbuilder::rbuilder_runtime::jit_ll_build,
    );
    cpa1!(
        &mut entries,
        "pyre_object::rbuilder::jit_ll_getlength",
        "pyre_object::jit_ll_getlength",
        pyre_object::rbuilder::rbuilder_runtime::jit_ll_getlength,
    );
    cpa2!(
        &mut entries,
        "pyre_object::rbuilder::ll_append_res0",
        "pyre_object::ll_append_res0",
        pyre_object::rbuilder::rbuilder_runtime::jit_ll_append_res0,
    );
    // Front markers the rtyper lowers to `newstringbuilder` / `ll_new` /
    // `ll_append` / `ll_getlength` / `ll_build`. A residual that still names
    // a marker needs this address.
    cp2!(
        &mut entries,
        "__majit_stringbuilder_append",
        majit_stringbuilder_append_jit_abi,
    );
    cp1!(
        &mut entries,
        "__majit_stringbuilder_getlength",
        majit_stringbuilder_getlength_jit_abi,
    );
    cp1!(
        &mut entries,
        "__majit_stringbuilder_build",
        majit_stringbuilder_build_jit_abi,
    );
    cpa4!(
        &mut entries,
        "pyre_object::rbuilder::ll_append_res_slice",
        "pyre_object::ll_append_res_slice",
        pyre_object::rbuilder::rbuilder_runtime::jit_ll_append_res_slice,
    );
    cpa3!(
        &mut entries,
        "pyre_object::functional::jit_range_iter_new",
        "pyre_object::jit_range_iter_new",
        pyre_object::jit_range_iter_new,
    );
    // The lowered raise path's exception materialisation, opaque so that its
    // body stays out of every JitCode that can raise.
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_to_exc_object",
        "pyre_interpreter::pyerror_to_exc_object",
        crate::error::__majit_call_target_pyerror_to_exc_object,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::operation_error_normalize_exception",
        "pyre_interpreter::operation_error_normalize_exception",
        crate::error::__majit_call_target_operation_error_normalize_exception,
    );
    cpa2!(
        &mut entries,
        "error::operation_error_record_context",
        "pyre_interpreter::error::operation_error_record_context",
        crate::error::__majit_call_target_operation_error_record_context,
    );
    cpa1!(
        &mut entries,
        "error::sys_exc_info_from_generator_chain",
        "pyre_interpreter::error::sys_exc_info_from_generator_chain",
        crate::error::__majit_call_target_sys_exc_info_from_generator_chain,
    );
    // `error_carrier_edges` `land_from_exc_object` / `PyError::from_exc_object`.
    // The blackhole's `bhimpl_inline_call_*` calls `cpu.bh_call_*(jitcode.fnaddr)`
    // (`blackhole.py`); without this binding the jitcode stays a symbolic
    // hash and interpreting it residual-calls unbound `make_pyerror`.
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_from_exc_object",
        "pyre_interpreter::pyerror_from_exc_object",
        crate::error::__majit_call_target_pyerror_from_exc_object,
    );
    // `pyopcode.py _load_fast_failed`. `bhimpl_inline_call_*` calls
    // `cpu.bh_call_*(jitcode.fnaddr)`; without this binding the jitcode
    // stays a symbolic hash.
    cpa2!(
        &mut entries,
        "pyframe::PyFrame::_load_fast_failed",
        "pyre_interpreter::pyframe::PyFrame::_load_fast_failed",
        crate::pyframe::__majit_call_target__load_fast_failed,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_from_rpyexc_value_cell",
        "pyre_interpreter::pyerror_from_rpyexc_value_cell",
        crate::error::__majit_call_target_pyerror_from_rpyexc_value_cell,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::PyError::from_exc_object",
        "pyre_interpreter::PyError::from_exc_object",
        crate::error::from_exc_object_method_jit_abi,
    );
    // `W_Zip.next_w` except-arm (`error.py OperationError.match` MRO).
    // `bhimpl_inline_call_*` calls `cpu.bh_call_*(jitcode.fnaddr)`; a
    // symbolic hash makes the catch of a later `space.next` a remaining-
    // body blocker (`zip_two_tuple_first_stopped`).
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::operation_error_match_stop_iteration_mro",
        "pyre_interpreter::operation_error_match_stop_iteration_mro",
        crate::baseobjspace::operation_error_match_stop_iteration_mro_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::operation_error_match_stop_async_iteration_mro",
        "pyre_interpreter::operation_error_match_stop_async_iteration_mro",
        crate::baseobjspace::operation_error_match_stop_async_iteration_mro_jit_abi,
    );
    // `W_Zip.next_w` first/second StopIteration arms. Remaining-body of
    // `zip_two_tuple_next` still `inline_call`s these after the kind
    // `goto_if_not_int_eq`; a symbolic hash interprets the whole body
    // and hits `zip_strict_{longer,shorter}` (`@dont_look_inside`).
    cpa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::zip_two_tuple_first_stopped",
        "pyre_interpreter::zip_two_tuple_first_stopped",
        crate::baseobjspace::zip_two_tuple_first_stopped_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::zip_two_tuple_second_stopped",
        "pyre_interpreter::zip_two_tuple_second_stopped",
        crate::baseobjspace::zip_two_tuple_second_stopped_jit_abi,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::PyError::key_error_with_key",
        "pyre_interpreter::PyError::key_error_with_key",
        crate::error::key_error_with_key_jit_abi,
    );
    // `pyopcode.py handle_operation_error`: handler landings look through the
    // OperationError cell before pushing its application-level exception.
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::exc_cell_w_value",
        "pyre_interpreter::exc_cell_w_value",
        crate::error::exc_cell_w_value_jit_abi,
    );
    // The same materialisation with the `type_error` constructor folded in, so
    // the raise site carries neither body. The typed local spells the
    // trampoline's signature at the call site; `cpa1` checks the same thing
    // through [`ResidualSlot`] / [`ResidualRet`].
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_type_error_to_exc_object",
        "pyre_interpreter::pyerror_type_error_to_exc_object",
        crate::error::__majit_call_target_pyerror_type_error_to_exc_object,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_zero_division_to_exc_object",
        "pyre_interpreter::pyerror_zero_division_to_exc_object",
        crate::error::__majit_call_target_pyerror_zero_division_to_exc_object,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_value_error_to_exc_object",
        "pyre_interpreter::pyerror_value_error_to_exc_object",
        crate::error::__majit_call_target_pyerror_value_error_to_exc_object,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::error::pyerror_index_error_to_exc_object",
        "pyre_interpreter::pyerror_index_error_to_exc_object",
        crate::error::__majit_call_target_pyerror_index_error_to_exc_object,
    );
    // `elidable_cannot_raise` subclass-range check; the trampoline widens its
    // one-word bool return by zero-extension.
    cpa2!(
        &mut entries,
        "pyre_object::pyobject::ll_issubclass",
        "pyre_object::ll_issubclass",
        pyre_object::pyobject::__majit_call_target_ll_issubclass,
    );
    cpa1!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_write_barrier",
        "pyre_object::try_gc_write_barrier",
        pyre_object::gc_hook::try_gc_write_barrier,
    );
    // `dont_look_inside` residual of the GC-ownership predicate
    // (`dealloc_items_block`). Bind the word-ABI bridge, never the raw
    // `-> bool` function: `goto_if_not` requires a 0/1 word and SysV x86_64
    // leaves the bits above `al` undefined.
    cpa1!(
        &mut entries,
        "pyre_object::gc_hook::try_gc_owns_object",
        "pyre_object::try_gc_owns_object",
        bh_try_gc_owns_object,
    );
    cp0!(
        &mut entries,
        "majit_gc::gc_owns_object_hook_installed",
        bh_gc_owns_object_hook_installed,
    );
    cpa1!(
        &mut entries,
        "pyre_object::gc_hook::maybe_register_finalizer",
        "pyre_object::maybe_register_finalizer",
        pyre_object::gc_hook::maybe_register_finalizer,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::has_hash_str_hook",
        "pyre_object::has_hash_str_hook",
        pyre_object::dict_eq_hook::has_hash_str_hook,
    );
    cpa2!(
        &mut entries,
        "pyre_object::dict_eq_hook::hash_str_hooked",
        "pyre_object::hash_str_hooked",
        pyre_object::dict_eq_hook::hash_str_hooked,
    );
    // `rordereddict.py ll_call_lookup_function` keeps a nonvirtual table
    // lookup residual. The look_inside_iff trampoline accepts STR as one
    // word and returns the nullable value as one word (`llmodel.py bh_call_r`).
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_probe_str_trampoline",
        "pyre_object::dict_entries_probe_str_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_probe_str_trampoline,
    );
    // `UnicodeDictStrategy.setitem_str` index probe: same word-ABI as
    // `dict_entries_probe_unicode_str_trampoline` (`TypeDictLookupKey`,
    // one-word miss as `-1`).
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_index_of_unicode_str_hashed_trampoline",
        "pyre_object::dict_entries_index_of_unicode_str_hashed_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_index_of_unicode_str_hashed_trampoline,
    );
    // `getitem_str` / hashed probe: residual `bh_call_r` passes one rstr STR
    // pointer. Bind the word-ABI trampoline under
    // the reloc path the codewriter records (`llmodel.py bh_call_r`).
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_getitem_str_object_strategy_hashed",
        "pyre_object::w_dict_getitem_str_object_strategy_hashed",
        w_dict_getitem_str_object_strategy_hashed_word,
    );
    cp3!(
        &mut entries,
        "dictmultiobject::UnicodeDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::UnicodeDictStrategy>>::getitem_str",
        unicode_dict_getitem_str_word,
    );
    cp4!(
        &mut entries,
        "dictmultiobject::UnicodeDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::UnicodeDictStrategy>>::getitem_str_hashed",
        unicode_dict_getitem_str_hashed_word,
    );
    cp3!(
        &mut entries,
        "dictmultiobject::ObjectDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::ObjectDictStrategy>>::getitem_str",
        object_dict_getitem_str_word,
    );
    cp4!(
        &mut entries,
        "dictmultiobject::ObjectDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::ObjectDictStrategy>>::getitem_str_hashed",
        object_dict_getitem_str_hashed_word,
    );
    cpa1!(
        &mut entries,
        "pyre_object::dict_eq_hook::hash_str_hooked_str",
        "pyre_object::hash_str_hooked_str",
        pyre_object::dict_eq_hook::hash_str_hooked_str,
    );
    cp3!(
        &mut entries,
        "kwargsdict::KwargsDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::kwargsdict::KwargsDictStrategy>>::getitem_str",
        kwargs_dict_getitem_str_word,
    );
    cp4!(
        &mut entries,
        "kwargsdict::KwargsDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::kwargsdict::KwargsDictStrategy>>::getitem_str_hashed",
        kwargs_dict_getitem_str_hashed_word,
    );
    // Residual calls read one pointer word (`llmodel.py bh_call_r`).
    // The bridge maps None to NULL; the Option body stays for a traced call.
    pa2!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_probe_object",
        "pyre_object::dict_entries_probe_object",
        dict_entries_probe_object_word,
    );
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_probe_str",
        "pyre_object::dict_entries_probe_str",
        pyre_object::dictmultiobject::dict_entries_probe_str,
    );
    upa2!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_remove_object",
        "pyre_object::dict_entries_remove_object",
        pyre_object::dictmultiobject::dict_entries_remove_object,
    );
    // The checked probe / store pair, keyed on an already-hashed key.
    pa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_probe_hashed",
        "pyre_object::dict_entries_probe_hashed",
        dict_entries_probe_hashed_word,
    );
    // getfunctionptr of the trampoline graph; the dispatch wrapper residual-calls this.
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_probe_hashed_trampoline",
        "pyre_object::dict_entries_probe_hashed_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_probe_hashed_trampoline,
    );
    // getfunctionptr of the trampoline graph; the dispatch wrapper residual-calls this.
    cpa3!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_lookup_or_null_object_strategy_with_hash_trampoline",
        "pyre_object::w_dict_lookup_or_null_object_strategy_with_hash_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_w_dict_lookup_or_null_object_strategy_with_hash_trampoline,
    );
    // getfunctionptr of the trampoline graph; the dispatch wrapper residual-calls this.
    cpa4!(
        &mut entries,
        "pyre_object::setobject::w_set_insert_key_into_status_trampoline",
        "pyre_object::w_set_insert_key_into_status_trampoline",
        pyre_object::setobject::__majit_call_target_w_set_insert_key_into_status_trampoline,
    );
    // FLAG_LOOKUP miss is `-1` (`ll_dict_lookup`); a raising `keyeq` parks
    // the exception and returns that miss (`getfunctionptr` of the scan).
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::scan_dict_key_reentrant",
        "pyre_object::scan_dict_key_reentrant",
        pyre_object::dictmultiobject::scan_dict_key_reentrant,
    );
    upa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_insert_hashed",
        "pyre_object::dict_entries_insert_hashed",
        pyre_object::dictmultiobject::dict_entries_insert_hashed,
    );
    // `rordereddict.py ll_dict_setitem` callback-free / reentrant probes
    // (`@jit.dont_look_inside`, `rlib/jit.py`).
    upa4!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_object_setitem_callback_free",
        "pyre_object::w_dict_object_setitem_callback_free",
        pyre_object::dictmultiobject::w_dict_object_setitem_callback_free,
    );
    upa4!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_object_setitem_reentrant",
        "pyre_object::w_dict_object_setitem_reentrant",
        pyre_object::dictmultiobject::w_dict_object_setitem_reentrant,
    );
    // `instance_write_barrier` analog: GC header-flag test stays residual
    // (`rlib/jit.py dont_look_inside`).
    pa1!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_write_barrier",
        "pyre_object::dict_write_barrier",
        pyre_object::dictmultiobject::dict_write_barrier,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_pop_last",
        "pyre_object::dict_entries_pop_last",
        pyre_object::dictmultiobject::dict_entries_pop_last,
    );
    // The positional slot reads the post-scan lookup arms and the reentrant
    // key scan perform: an index the caller already settled on, so no
    // comparison runs behind these boundaries.
    upa2!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_value_at",
        "pyre_object::dict_entries_value_at",
        pyre_object::dictmultiobject::dict_entries_value_at,
    );
    pa2!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_key_obj_at",
        "pyre_object::dict_entries_key_obj_at",
        dict_entries_key_obj_at_word,
    );
    upa2!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_key_hash_at",
        "pyre_object::dict_entries_key_hash_at",
        pyre_object::dictmultiobject::dict_entries_key_hash_at,
    );
    upa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_key_is_at",
        "pyre_object::dict_entries_key_is_at",
        pyre_object::dictmultiobject::dict_entries_key_is_at,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_generation",
        "pyre_object::dict_entries_generation",
        pyre_object::dictmultiobject::dict_entries_generation,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_slot_count",
        "pyre_object::dict_entries_slot_count",
        pyre_object::dictmultiobject::dict_entries_slot_count,
    );
    // Native `&str` is two words; residual `bh_call_r` passes one rstr STR.
    // Bind the word-ABI adapters, matching `dict_entries_probe_str_trampoline`.
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_setitem_lookup_done",
        "pyre_object::dict_entries_setitem_lookup_done",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_setitem_lookup_done,
    );
    // getfunctionptr of the trampoline graph; the dispatch wrapper residual-calls this.
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_setitem_lookup_done_trampoline",
        "pyre_object::dict_entries_setitem_lookup_done_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_setitem_lookup_done_trampoline,
    );
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_unicode_setitem_lookup_done",
        "pyre_object::dict_entries_unicode_setitem_lookup_done",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_unicode_setitem_lookup_done,
    );
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_unicode_setitem_lookup_done_trampoline",
        "pyre_object::dict_entries_unicode_setitem_lookup_done_trampoline",
        pyre_object::dictmultiobject::__majit_call_target_dict_entries_unicode_setitem_lookup_done_trampoline,
    );
    upa3!(
        &mut entries,
        "pyre_object::dictmultiobject::dict_entries_insert_object",
        "pyre_object::dict_entries_insert_object",
        pyre_object::dictmultiobject::dict_entries_insert_object,
    );
    // The index-returning twin of the object-key probe.
    // ABI-UNSOUND: `Option<usize>` does not fit one residual slot.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_object::dictmultiobject::dict_entries_index_of_object",
        "pyre_object::dict_entries_index_of_object",
        pyre_object::dictmultiobject::dict_entries_index_of_object as *const (),
    );
    // The `dict.lookup` producer's two residuals bind the macro-emitted
    // `__majit_call_target_*` trampoline, not the raw fn. The wasm backend
    // lowers a Ref/Int-result residual to a `call_indirect` whose static type
    // comes from the descr alone — `(i64 x n) -> i64` — so a raw
    // `(*mut PyObject, *mut PyObject, i64, i64) -> i64`, which is
    // `(i32, i32, i64, i64) -> i64` on wasm32, traps
    // `indirect call type mismatch`. The trampoline takes and returns the
    // uniform machine word on every target. The raw fn stays reachable as
    // `__majit_call_policy_*`'s null-target fallback.
    cpa4!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_unicode_lookup_index",
        "pyre_object::w_dict_unicode_lookup_index",
        pyre_object::dictmultiobject::__majit_call_target_w_dict_unicode_lookup_index,
    );
    cpa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_unicode_key_hash",
        "pyre_object::w_dict_unicode_key_hash",
        pyre_object::dictmultiobject::__majit_call_target_w_dict_unicode_key_hash,
    );
    // `quasiimmut.py _invalidate_now`, shared by both `?` fields.
    upa1!(
        &mut entries,
        "pyre_object::quasiimmut::sweep_quasi_immut_field",
        "pyre_object::sweep_quasi_immut_field",
        pyre_object::quasiimmut::sweep_quasi_immut_field,
    );
    // The typed-storage promotions: `IndexMap` construction and refill
    // end to end, so the residual boundary is the whole migration.
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_switch_int_to_object_strategy",
        "pyre_object::w_dict_switch_int_to_object_strategy",
        pyre_object::dictmultiobject::w_dict_switch_int_to_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_switch_bytes_to_object_strategy",
        "pyre_object::w_dict_switch_bytes_to_object_strategy",
        pyre_object::dictmultiobject::w_dict_switch_bytes_to_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_dict_switch_unicode_to_object_strategy",
        "pyre_object::w_dict_switch_unicode_to_object_strategy",
        pyre_object::dictmultiobject::w_dict_switch_unicode_to_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::dictmultiobject::w_module_dict_switch_to_object_strategy",
        "pyre_object::w_module_dict_switch_to_object_strategy",
        pyre_object::dictmultiobject::w_module_dict_switch_to_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::kwargsdict::w_dict_switch_kwargs_to_object_strategy",
        "pyre_object::w_dict_switch_kwargs_to_object_strategy",
        pyre_object::kwargsdict::w_dict_switch_kwargs_to_object_strategy,
    );
    upa1!(
        &mut entries,
        "pyre_object::identitydict::w_dict_switch_identity_to_object_strategy",
        "pyre_object::w_dict_switch_identity_to_object_strategy",
        pyre_object::identitydict::w_dict_switch_identity_to_object_strategy,
    );
    upa2!(
        &mut entries,
        "pyre_object::identitydict::w_dict_delete_identity_strategy",
        "pyre_object::w_dict_delete_identity_strategy",
        pyre_object::identitydict::w_dict_delete_identity_strategy,
    );
    upa3!(
        &mut entries,
        "pyre_object::identitydict::w_dict_store_identity_strategy",
        "pyre_object::w_dict_store_identity_strategy",
        pyre_object::identitydict::w_dict_store_identity_strategy,
    );
    // getfunctionptr of the trampoline graph; the dispatch wrapper residual-calls this.
    cpa3!(
        &mut entries,
        "pyre_object::identitydict::w_dict_store_identity_strategy_trampoline",
        "pyre_object::w_dict_store_identity_strategy_trampoline",
        pyre_object::identitydict::__majit_call_target_w_dict_store_identity_strategy_trampoline,
    );
    // `kwargsdict.py _getitem_correct_indirection` look_inside_iff trampoline.
    // Orig adapter is auto-published; the trampoline is not
    // (`emit_helper_call_target_fn` `register_fnaddr=false`).
    cpa2!(
        &mut entries,
        "pyre_object::kwargsdict::kwargs_getitem_correct_indirection_trampoline",
        "pyre_object::kwargs_getitem_correct_indirection_trampoline",
        pyre_object::kwargsdict::__majit_call_target_kwargs_getitem_correct_indirection_trampoline,
    );
    // `KwargsDictStrategy.getitem_str` look_inside_iff trampoline. Orig
    // adapter is auto-published; the trampoline is not
    // (`emit_helper_call_target_fn` `register_fnaddr=false`).
    cpa2!(
        &mut entries,
        "pyre_object::kwargsdict::kwargs_getitem_str_trampoline",
        "pyre_object::kwargs_getitem_str_trampoline",
        pyre_object::kwargsdict::__majit_call_target_kwargs_getitem_str_trampoline,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::jit_float_abs",
        "pyre_interpreter::jit_float_abs",
        crate::objspace::descroperation::jit_float_abs,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::executioncontext::arm_async_eval_breaker",
        "pyre_interpreter::arm_async_eval_breaker",
        crate::executioncontext::arm_async_eval_breaker,
    );
    cpa8!(
        &mut entries,
        "pyre_interpreter::module::_warnings::show_warning",
        "pyre_interpreter::show_warning",
        crate::module::_warnings::show_warning_jit_abi,
    );
    pa0!(
        &mut entries,
        "pyre_interpreter::executioncontext::disarm_async_eval_breaker",
        "pyre_interpreter::disarm_async_eval_breaker",
        crate::executioncontext::disarm_async_eval_breaker,
    );

    // Eval-breaker poll residuals: the dispatch-loop poll reads the breaker
    // word, drains a pending memory-error bit, and services stop-the-world /
    // finalization requests through these cross-crate helpers.
    //
    // The value-returning ones ride a word-ABI bridge. A residual whose
    // result is Int/Ref is emitted from the call descr as `(i64 x n) -> i64`,
    // and a Rust `-> usize` / `-> bool` / `&T` argument is narrower than a
    // word on wasm32, where `call_indirect` type-checks its callee. The two
    // `-> ()` polls keep their plain rows because they take no arguments:
    // `() -> ()` is the type the void residual family declares. A void
    // residual that takes arguments needs a bridge like any other.
    cp0!(
        &mut entries,
        "majit_ir::eval_breaker_word::load",
        majit_ir::eval_breaker_word::load_jit_abi,
    );
    cp0!(
        &mut entries,
        "majit_ir::eval_breaker_word::take_memory_error",
        majit_ir::eval_breaker_word::take_memory_error_jit_abi,
    );
    cp0!(
        &mut entries,
        "majit_gc::rgil::gil_disabled",
        majit_gc::rgil::gil_disabled_jit_abi,
    );
    // `raise MemoryError` of an `ovfcheck` that failed (`rlist.py ll_extend`,
    // `ll_mul`).
    p0!(
        &mut entries,
        "majit_gc::raise_memory_error",
        majit_gc::raise_memory_error,
    );
    // The portal's prologue arms this bit before the dispatch loop, so it is
    // the first residual an `ENTRY=start` walk of `eval_loop_jit` meets.
    p0!(
        &mut entries,
        "majit_ir::eval_breaker_word::set_gc_interp",
        majit_ir::eval_breaker_word::set_gc_interp,
    );
    p0!(
        &mut entries,
        "majit_gc::gc_sync::safepoint_poll",
        majit_gc::gc_sync::safepoint_poll,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::module::thread::park_if_finalizing",
        crate::module::thread::park_if_finalizing,
    );
    cp1!(
        &mut entries,
        "pyre_interpreter::module::thread::all_thread_hooks_current",
        crate::module::thread::all_thread_hooks_current_jit_abi,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::executioncontext::space_decrement_ticker",
        crate::executioncontext::space_decrement_ticker_jit_abi,
    );
    cp0!(
        &mut entries,
        "majit_rlib::rsignal::pypysig_getaddr_occurred",
        majit_rlib::rsignal::pypysig_getaddr_occurred_jit_abi,
    );
    // `call.py CallControl.get_jitcode` stores `getfunctionptr(graph)` as
    // `JitCode.fnaddr`. These three look-inside graphs are Rust `Result`
    // methods; blackhole `bhimpl_inline_call_*` calls the word ABI.
    // Bind the origin reloc keys the shells already carry, plus the
    // crate-qualified aliases `runtime_fnaddr_by_path` exact-matches.
    cpa2!(
        &mut entries,
        "executioncontext::ExecutionContext::bytecode_only_trace",
        "pyre_interpreter::executioncontext::ExecutionContext::bytecode_only_trace",
        crate::executioncontext::bytecode_only_trace_jit_abi,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::ExecutionContext::bytecode_only_trace",
        crate::executioncontext::bytecode_only_trace_jit_abi,
    );
    cpa2!(
        &mut entries,
        "executioncontext::ExecutionContext::call_trace",
        "pyre_interpreter::executioncontext::ExecutionContext::call_trace",
        crate::executioncontext::call_trace_jit_abi,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::ExecutionContext::call_trace",
        crate::executioncontext::call_trace_jit_abi,
    );
    cpa2!(
        &mut entries,
        "executioncontext::ExecutionContext::run_trace_func",
        "pyre_interpreter::executioncontext::ExecutionContext::run_trace_func",
        crate::executioncontext::run_trace_func_jit_abi,
    );
    cp2!(
        &mut entries,
        "pyre_interpreter::ExecutionContext::run_trace_func",
        crate::executioncontext::run_trace_func_jit_abi,
    );
    cpa4!(
        &mut entries,
        "executioncontext::ExecutionContext::leave",
        "pyre_interpreter::executioncontext::ExecutionContext::leave",
        crate::executioncontext::leave_jit_abi,
    );
    cp4!(
        &mut entries,
        "pyre_interpreter::ExecutionContext::leave",
        crate::executioncontext::leave_jit_abi,
    );
    cpa3!(
        &mut entries,
        "executioncontext::ExecutionContext::leaveframe_trace",
        "pyre_interpreter::executioncontext::ExecutionContext::leaveframe_trace",
        crate::executioncontext::leaveframe_trace_jit_abi,
    );
    cp3!(
        &mut entries,
        "pyre_interpreter::ExecutionContext::leaveframe_trace",
        crate::executioncontext::leaveframe_trace_jit_abi,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::executioncontext::execution_context_cache_root_stack_slot",
        "pyre_interpreter::execution_context_cache_root_stack_slot",
        crate::executioncontext::execution_context_cache_root_stack_slot,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::has_compares_by_identity_hook",
        "pyre_object::has_compares_by_identity_hook",
        pyre_object::dict_eq_hook::has_compares_by_identity_hook,
    );
    cpa1!(
        &mut entries,
        "pyre_object::dict_eq_hook::compares_by_identity_hooked",
        "pyre_object::compares_by_identity_hooked",
        pyre_object::dict_eq_hook::compares_by_identity_hooked,
    );
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::rpyexc_raise",
        "pyre_object::rpyexc_raise",
        pyre_object::interp_exceptions::rpyexc_raise,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::runtime_ops::rpyexc_restore_exception",
        "pyre_interpreter::rpyexc_restore_exception",
        crate::runtime_ops::rpyexc_restore_exception,
    );
    cpa0!(
        &mut entries,
        "pyre_object::interp_exceptions::rpyexc_occurred",
        "pyre_object::rpyexc_occurred",
        pyre_object::interp_exceptions::rpyexc_occurred,
    );
    cpa1!(
        &mut entries,
        "pyre_object::interp_exceptions::rpyexc_value",
        "pyre_object::rpyexc_value",
        pyre_object::interp_exceptions::rpyexc_value,
    );
    cpa0!(
        &mut entries,
        "pyre_object::interp_exceptions::rpyexc_fetch",
        "pyre_object::rpyexc_fetch",
        pyre_object::interp_exceptions::rpyexc_fetch,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::begin_callback_free_probe",
        "pyre_object::begin_callback_free_probe",
        pyre_object::dict_eq_hook::begin_callback_free_probe,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::end_callback_free_probe",
        "pyre_object::end_callback_free_probe",
        pyre_object::dict_eq_hook::end_callback_free_probe,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::callback_free_probe_active",
        "pyre_object::callback_free_probe_active",
        pyre_object::dict_eq_hook::callback_free_probe_active,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::callback_free_probe_broken",
        "pyre_object::callback_free_probe_broken",
        pyre_object::dict_eq_hook::callback_free_probe_broken,
    );
    cpa0!(
        &mut entries,
        "pyre_object::dict_eq_hook::break_callback_free_probe",
        "pyre_object::break_callback_free_probe",
        pyre_object::dict_eq_hook::break_callback_free_probe,
    );
    cpa0!(
        &mut entries,
        "pyre_interpreter::stack_check::stack_almost_full",
        "pyre_interpreter::stack_almost_full",
        crate::stack_check::stack_almost_full,
    );

    // `PyFrame::pop` — invoked by `<PyFrame as SharedOpcodeHandler>::pop_value`
    // at its `Ok(self.pop())` tail (`eval.rs`).  Two CallPath shapes need binding:
    //
    // 1. The qualified `PyFrame::pop(self)` spelling resolves to the
    //    2-segment CallPath `["PyFrame", "pop"]` via `for_impl_method`.
    // 2. The bare `self.pop()` spelling goes through `target_to_path`'s
    //    suffix-match fallback (call.rs), which returns the
    //    3-segment module-qualified key `["pyframe", "PyFrame", "pop"]`
    //    that `function_graphs` actually stores inherent impl methods
    //    under (per `parse::extract_inherent_impl_methods`).
    //
    // `register_macro_helper_trace_fnaddr` strips the leading segment,
    // so we register both spellings as an alias pair: the 3-segment
    // input `pyre_interpreter::PyFrame::pop` produces the 2-segment
    // canonical, and the 4-segment input `pyre_interpreter::pyframe::PyFrame::pop`
    // produces the 3-segment module-qualified form.  Without the second
    // binding, `fnaddr_for_target` for `self.pop()` falls back to the
    // symbolic hash from [`symbolic_fnaddr_for_path`], which SEGVs at
    // trace-time call.
    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::PyFrame::pop",
        "pyre_interpreter::PyFrame::pop",
        crate::pyframe::PyFrame::pop,
    );

    // `PyFrame::clear_references` is the loop in `PyFrame.descr_clear`.
    // `look_inside_graph` leaves that loop residual. PyPy's `getfunctionptr`
    // publishes a real address for the same residual; both CallPath
    // spellings are required, as for `PyFrame::pop` above. It is not an
    // operand-stack accessor: the walk may execute it against the live frame.
    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::PyFrame::clear_references",
        "pyre_interpreter::PyFrame::clear_references",
        crate::pyframe::PyFrame::clear_references,
    );

    // `signature.py` `find_w_argname` is `@jit.elidable`. `call.py`
    // `getfunctionptr` publishes the real address so the tracer calls it
    // and constant-folds the keyword index. Both CallPath spellings, as
    // for `PyFrame::pop`: `gateway::Signature::find_w_argname` is the
    // path `_match_signature` records, and `Signature::find_w_argname`
    // is the 2-segment `CallPath::for_impl_method` form. A missing entry
    // leaves `symbolic_fnaddr_for_path`.
    pa2!(
        &mut entries,
        "pyre_interpreter::gateway::Signature::find_w_argname",
        "pyre_interpreter::Signature::find_w_argname",
        crate::gateway::Signature::find_w_argname,
    );
    // `signature.py` `_immutable_fields_ = ["argnames[*]"]`: the one-word
    // rstr of `argnames[i]`. Same CallPath spellings as `find_w_argname`.
    pa2!(
        &mut entries,
        "pyre_interpreter::gateway::Signature::argname_at",
        "pyre_interpreter::Signature::argname_at",
        crate::gateway::Signature::argname_at,
    );

    pa1!(
        &mut entries,
        "pyre_interpreter::argument::arguments_keyword_count",
        "argument::arguments_keyword_count",
        crate::argument::arguments_keyword_count,
    );
    // Binder leaves `_match_signature` residual-calls. Hint-less
    // `mapping_contains` and `dont_look_inside` error/setitem helpers have
    // no jitcode; publish the word-ABI address so the CALL_KW descent
    // records `do_residual_call` instead of a `symbolic_fnaddr` hash.
    pa3!(
        &mut entries,
        "pyre_interpreter::argument::mapping_contains",
        "argument::mapping_contains",
        crate::argument::mapping_contains,
    );
    pa3!(
        &mut entries,
        "pyre_interpreter::argument::setitem_kwargs_dict",
        "argument::setitem_kwargs_dict",
        crate::argument::setitem_kwargs_dict,
    );
    // `kwargsdict.py _setitem_correct_indirection` look_inside_iff trampoline.
    // Orig adapter is auto-published; the trampoline is not
    // (`emit_helper_call_target_fn` `register_fnaddr=false`).
    cpa3!(
        &mut entries,
        "pyre_interpreter::argument::setitem_kwargs_dict_trampoline",
        "argument::setitem_kwargs_dict_trampoline",
        crate::argument::__majit_call_target_setitem_kwargs_dict_trampoline,
    );
    pa3!(
        &mut entries,
        "pyre_interpreter::argument::setitem_kwargs_dict_general",
        "argument::setitem_kwargs_dict_general",
        crate::argument::setitem_kwargs_dict_general_jit_abi,
    );
    pa3!(
        &mut entries,
        "pyre_interpreter::argument::kwdefaults_finditem_str_at",
        "argument::kwdefaults_finditem_str_at",
        crate::argument::kwdefaults_finditem_str_at_jit_abi,
    );
    pa3!(
        &mut entries,
        "pyre_interpreter::argument::kwdefaults_storage_lookup_str_at",
        "argument::kwdefaults_storage_lookup_str_at",
        crate::argument::kwdefaults_storage_lookup_str_at_jit_abi,
    );
    upa4!(
        &mut entries,
        "pyre_interpreter::baseobjspace::tuple_copy_boxed_items",
        "pyre_interpreter::tuple_copy_boxed_items",
        crate::baseobjspace::tuple_copy_boxed_items,
    );
    // `stack_underflow_error` deliberately remains unpublished: its `&str`
    // argument is a two-word aggregate with no one-word residual-call ABI.

    // `get_current_exception` / `set_current_exception` — the named TLS
    // accessors `PyFrame::push_exc_info` / `pop_except` (`eval.rs`) call
    // for the per-thread `CURRENT_EXCEPTION` slot.  Both carry
    // `#[dont_look_inside]` (the `LocalKey::with` closure inside has no
    // extractable graph), so the codewriter classifies the calls
    // `Residual` and needs these bindings to bake real funcptrs instead
    // of `symbolic_fnaddr_for_path` hashes.  These are the
    // interpreter-side twins of the trace-side
    // `get_current_exception_fn` / `set_current_exception_fn` cpu
    // helpers — same TLS slot, same flat read/write semantics.
    pa0!(
        &mut entries,
        "pyre_interpreter::eval::get_current_exception",
        "pyre_interpreter::get_current_exception",
        crate::eval::get_current_exception,
    );
    // `get_sys_exception` is the PyPy `ExecutionContext.sys_exc_info` leaf:
    // it may walk the running-generator chain, but that execution-context
    // state is runtime data and must not be folded into a trace.
    pa0!(
        &mut entries,
        "pyre_interpreter::eval::get_sys_exception",
        "pyre_interpreter::get_sys_exception",
        crate::eval::get_sys_exception,
    );
    // `sys_exc_info_code` is `function.py` `space._code_of_sys_exc_info`:
    // `funccall_valuestack` residual-calls this leaf to compare the callee's
    // BuiltinCode against the process-global `sys.exc_info` code object.
    pa0!(
        &mut entries,
        "pyre_interpreter::function::sys_exc_info_code",
        "pyre_interpreter::sys_exc_info_code",
        crate::function::sys_exc_info_code,
    );
    // `funccall_valuestack` calls `exc_info_direct` for that code object.
    pa1!(
        &mut entries,
        "pyre_interpreter::module::sys::vm::exc_info_direct",
        "module::sys::vm::exc_info_direct",
        crate::module::sys::vm::exc_info_direct,
    );
    // `ExecutionContext._get_topmost_exception` is the loop-bearing cold arm
    // of `ExecutionContext.sys_exc_info` (`pypy/interpreter/executioncontext.py`).
    // PyPy's JitPolicy leaves that graph out of an inline trace because it
    // contains a loop, but `getfunctionptr(graph)` still gives the residual
    // call a real address. Publish the same method target here: without it the
    // codewriter leaves a symbolic hash in `get_sys_exception`'s JitCode, and
    // the builtin descent gate must reject even the ordinary handled-exception
    // arm which never calls this helper.
    pa1!(
        &mut entries,
        "pyre_interpreter::executioncontext::ExecutionContext::_get_topmost_exception",
        "pyre_interpreter::ExecutionContext::_get_topmost_exception",
        crate::executioncontext::ExecutionContext::_get_topmost_exception,
    );
    pa1!(
        &mut entries,
        "pyre_interpreter::eval::set_current_exception",
        "pyre_interpreter::set_current_exception",
        crate::eval::set_current_exception,
    );

    // `w_type` / `w_object` — the `type` / `object` typeobject accessors.
    // Callers spell them `crate::typedef::w_type()`, the sole path form, with
    // no crate-root re-export.
    p0!(
        &mut entries,
        "pyre_interpreter::typedef::w_type",
        crate::typedef::w_type
    );
    p0!(
        &mut entries,
        "pyre_interpreter::typedef::w_object",
        crate::typedef::w_object,
    );
    // `_ast` keeps CPython 3.14's process-wide `Load_singleton` in a rooted
    // `OnceLock` slot.  Its accessor is `#[dont_look_inside]` and remains a residual runtime read.
    p0!(
        &mut entries,
        "pyre_interpreter::module::_ast::moduledef::load_singleton",
        crate::module::_ast::moduledef::load_singleton,
    );

    // Thread-local / `OnceLock` accessors that carry `#[dont_look_inside]`
    // (the `.with` closure read has no extractable graph): the codewriter
    // classifies the calls `Residual` and needs real funcptrs instead of
    // `symbolic_fnaddr_for_path` hashes.  Error-slot twins of
    // `get_current_exception` / `set_current_exception`, plus the weakref
    // proxy type singletons (twins of `w_type` / `w_object`).
    p1!(
        &mut entries,
        "pyre_interpreter::call::set_call_error",
        crate::call::set_call_error,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::argument::copy_object_slice",
        "argument::copy_object_slice",
        copy_object_slice_word,
    );
    // `SomeInstance.can_be_None`: return the nullable error carrier as a
    // value. The generic word adapter does not publish an exception for it.
    p0!(
        &mut entries,
        "pyre_interpreter::call::take_call_error",
        crate::call::take_call_error,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::call::clear_call_error",
        crate::call::clear_call_error,
    );
    // `#[loop_invariant]` execution-context thread-local read
    // (`threadlocals.py` `ThreadLocalReference(..., loop_invariant=True)`;
    // `jtransform.py rewrite_op_threadlocalref_get` → `EF_LOOPINVARIANT`).
    // front::mir const-folds the `ThreadLocal` global to None, so its body
    // has no extractable graph and the call stays a residual read via the
    // registered fnaddr.
    p0!(
        &mut entries,
        "pyre_interpreter::call::take_last_exec_ctx",
        crate::call::take_last_exec_ctx,
    );
    // `enter_recursive_frame` / `enter_native_dispatch` /
    // `release_recursive_frame` stay residual (`rstack.py stack_check` /
    // RAII guard). The four field helpers of the `ExecutionContext` are
    // seen by the tracer; their addresses stay published for a caller that
    // declines to look inside. Native `frame as usize` stays out of
    // `enter_recursive_frame` so `blackhole.py bhimpl_cast_ptr_to_int`
    // never sees a heap GCREF. `detached_recursion_depth` /
    // `detached_accounted_activation` / `detached_recursion_state_set`
    // are the pre-context fallback and stay residual.
    pa1!(
        &mut entries,
        "call::enter_recursive_frame",
        "pyre_interpreter::call::enter_recursive_frame",
        crate::call::enter_recursive_frame,
    );
    pa0!(
        &mut entries,
        "call::enter_native_dispatch",
        "pyre_interpreter::call::enter_native_dispatch",
        crate::call::enter_native_dispatch,
    );
    pa1!(
        &mut entries,
        "call::release_recursive_frame",
        "pyre_interpreter::call::release_recursive_frame",
        crate::call::release_recursive_frame,
    );
    pa0!(
        &mut entries,
        "call::recursion_saved_depth",
        "pyre_interpreter::call::recursion_saved_depth",
        crate::call::recursion_saved_depth,
    );
    pa0!(
        &mut entries,
        "call::recursion_accounted_activation",
        "pyre_interpreter::call::recursion_accounted_activation",
        crate::call::recursion_accounted_activation,
    );
    pa3!(
        &mut entries,
        "call::charge_recursive_frame",
        "pyre_interpreter::call::charge_recursive_frame",
        crate::call::charge_recursive_frame,
    );
    pa2!(
        &mut entries,
        "call::restore_recursive_frame",
        "pyre_interpreter::call::restore_recursive_frame",
        crate::call::restore_recursive_frame,
    );
    pa0!(
        &mut entries,
        "call::detached_recursion_depth",
        "pyre_interpreter::call::detached_recursion_depth",
        crate::call::detached_recursion_depth,
    );
    pa0!(
        &mut entries,
        "call::detached_accounted_activation",
        "pyre_interpreter::call::detached_accounted_activation",
        crate::call::detached_accounted_activation,
    );
    pa2!(
        &mut entries,
        "call::detached_recursion_state_set",
        "pyre_interpreter::call::detached_recursion_state_set",
        crate::call::detached_recursion_state_set,
    );
    // `take_pending_hash_error` deliberately remains unpublished: it returns
    // an error as a value, so routing it through `BH_LAST_EXC_VALUE` would
    // convert the returned value into a raise.
    p0!(
        &mut entries,
        "pyre_interpreter::module::_weakref::interp__weakref::proxy_type",
        crate::module::_weakref::interp__weakref::proxy_type,
    );
    p0!(
        &mut entries,
        "pyre_interpreter::module::_weakref::interp__weakref::callable_proxy_type",
        crate::module::_weakref::interp__weakref::callable_proxy_type,
    );

    // Stack-overflow bookkeeping accessors, all `#[dont_look_inside]`
    // (PYRE_STACKTOOBIG static reads with no extractable graph).  The
    // slowpath is already a C-ABI residual the backend calls directly;
    // the wrappers become residual Calls.
    cp1!(
        &mut entries,
        "pyre_interpreter::stack_check::pyre_stack_too_big_slowpath",
        crate::stack_check::pyre_stack_too_big_slowpath,
    );
    cp0!(
        &mut entries,
        "pyre_interpreter::stack_check::stack_check",
        crate::stack_check::stack_check_jit_abi,
    );
    // `ncells` / `npure_cellvars` take a `CodeObject` and carry
    // `#[elidable_cannot_raise]`.  `call.rs:has_cannot_raise_assertion`
    // only honours the assertion when `function_fnaddrs.contains_key(p)`,
    // so without a registration the descr falls back to
    // `EF_ELIDABLE_CAN_RAISE`. Frame-taking `pyframe_get_pycode` /
    // `PyFrame::nlocals` / `PyFrame::ncells` are look-inside through
    // `getcode()` / `self.pycode`, so they are no longer residual
    // elidable targets.
    //
    // These free functions are also called unqualified inside `pyframe.rs`
    // itself (`ncells(code)` / `npure_cellvars(code)`).
    // `target_to_path` for a `FunctionPath` returns the segments verbatim,
    // so an in-module bare call resolves to a 1-segment CallPath
    // `["<name>"]` while a cross-module qualified call resolves to
    // `["pyframe", "<name>"]`.  Register both shapes as an alias pair, via
    // the strip-one-segment rule in
    // `register_macro_helper_trace_fnaddr`.
    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::report_stack_underflow",
        "pyre_interpreter::report_stack_underflow",
        crate::pyframe::report_stack_underflow,
    );

    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::ncells",
        "pyre_interpreter::ncells",
        crate::pyframe::ncells,
    );

    pa1!(
        &mut entries,
        "pyre_interpreter::pyframe::npure_cellvars",
        "pyre_interpreter::npure_cellvars",
        crate::pyframe::npure_cellvars,
    );

    pa2!(
        &mut entries,
        "pyre_interpreter::pyframe::nth_pure_cellvar_index",
        "pyre_interpreter::nth_pure_cellvar_index",
        crate::pyframe::nth_pure_cellvar_index,
    );

    // LoadFast/LoadFastBorrow/LoadFastCheck arm folding helpers.  Both
    // carry `#[elidable_cannot_raise]` so `has_cannot_raise_assertion`
    // requires the fnaddr registration to fire (`call.rs`
    // gates the assertion on `function_fnaddrs.contains_key(p)`).
    // Without these the chained `Arg::get` / `VarNum::as_usize` /
    // `Vec::len` third-party helpers reach the walker as unfolded
    // `residual_call` ops and the walker's `goto_if_not` bounds-check
    // aborts with `GotoIfNotValueNotConcrete`.
    //
    // The alias pair (vs a single module-qualified path) is required because
    // the in-module call site `load_fast_var_num_to_index(var_num, op_arg)`
    // inside `pyopcode.rs` resolves to a bare-segment `CallPath`
    // (`["load_fast_var_num_to_index"]`) that the assertion-aware hint
    // walker DOES populate but the module-qualified-only fnaddr
    // registration would miss.  Register the bare alias alongside the
    // canonical `pyopcode::name` form so the assertion gate fires.
    pa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::load_fast_var_num_to_index",
        "pyre_interpreter::load_fast_var_num_to_index",
        crate::pyopcode::load_fast_var_num_to_index,
    );

    pa1!(
        &mut entries,
        "pyre_interpreter::pyopcode::code_varnames_len",
        "pyre_interpreter::code_varnames_len",
        crate::pyopcode::code_varnames_len,
    );

    pa1!(
        &mut entries,
        "pyre_interpreter::pyopcode::code_instructions_len",
        "pyre_interpreter::code_instructions_len",
        crate::pyopcode::code_instructions_len,
    );
    // Elidable `w_code_get_ptr` is a residual CALL, not an inlined getfield.
    // Bind it so interpret can execute the call during the walk.
    upa1!(
        &mut entries,
        "pyre_interpreter::pycode::w_code_get_ptr",
        "pyre_interpreter::w_code_get_ptr",
        crate::pycode::w_code_get_ptr,
    );
    // Residual of the portal's `except` matching; it has no extracted jitcode.
    pa1!(
        &mut entries,
        "pyre_interpreter::eval::is_valid_check_exc_match_class",
        "pyre_interpreter::is_valid_check_exc_match_class",
        crate::eval::is_valid_check_exc_match_class,
    );
    pa2!(
        &mut entries,
        "pyre_interpreter::eval::check_exc_match_against",
        "pyre_interpreter::check_exc_match_against",
        crate::eval::check_exc_match_against,
    );
    pa2!(
        &mut entries,
        "pyre_interpreter::baseobjspace::exception_match",
        "pyre_interpreter::exception_match",
        crate::baseobjspace::exception_match,
    );
    upa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::exception_is_valid_class_w",
        "pyre_interpreter::exception_is_valid_class_w",
        crate::baseobjspace::exception_is_valid_class_w,
    );
    upa1!(
        &mut entries,
        "pyre_interpreter::baseobjspace::exception_is_valid_obj_as_class_w",
        "pyre_interpreter::exception_is_valid_obj_as_class_w",
        crate::baseobjspace::exception_is_valid_obj_as_class_w,
    );
    pa3!(
        &mut entries,
        "pyre_interpreter::call::call_type_one_arg",
        "pyre_interpreter::call_type_one_arg",
        crate::call::call_type_one_arg,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::call::call_zero_arg_in_frame",
        "pyre_interpreter::call_zero_arg_in_frame",
        crate::call::call_zero_arg_in_frame,
    );
    cpa3!(
        &mut entries,
        "pyre_interpreter::call::call_one_arg_in_frame",
        "pyre_interpreter::call_one_arg_in_frame",
        crate::call::call_one_arg_in_frame,
    );
    cpa1!(
        &mut entries,
        "pyre_interpreter::eval::raise_prepared_exc",
        "pyre_interpreter::raise_prepared_exc",
        crate::eval::raise_prepared_exc,
    );

    cpa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::code_unit_at",
        "pyre_interpreter::code_unit_at",
        bh_code_unit_at,
    );

    // Paired-local index decode helpers for the LoadFastLoadFast /
    // StoreFastLoadFast / StoreFastStoreFast /
    // LoadFastBorrowLoadFastBorrow arms — same alias-pair rationale as
    // `load_fast_var_num_to_index` above.
    pa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::var_nums_to_first_index",
        "pyre_interpreter::var_nums_to_first_index",
        crate::pyopcode::var_nums_to_first_index,
    );

    pa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::var_nums_to_second_index",
        "pyre_interpreter::var_nums_to_second_index",
        crate::pyopcode::var_nums_to_second_index,
    );

    // Opcode oparg decode helpers for two-phase lifting. These wrap
    // RustPython's generic `Arg::get` and `CodeUnits::deref` surfaces
    // behind first-party residual calls whose return values are the
    // scalar/enum values consumed by the opcode handlers.
    pa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::label_arg_to_usize",
        "pyre_interpreter::label_arg_to_usize",
        crate::pyopcode::label_arg_to_usize,
    );

    pa4!(
        &mut entries,
        "pyre_interpreter::pyopcode::jump_target_forward_decoded",
        "pyre_interpreter::jump_target_forward_decoded",
        crate::pyopcode::jump_target_forward_decoded,
    );

    pa3!(
        &mut entries,
        "pyre_interpreter::pyopcode::jump_target_forward_from_oparg",
        "pyre_interpreter::jump_target_forward_from_oparg",
        crate::pyopcode::jump_target_forward_from_oparg,
    );

    pa4!(
        &mut entries,
        "pyre_interpreter::pyopcode::jump_target_backward_decoded",
        "pyre_interpreter::jump_target_backward_decoded",
        crate::pyopcode::jump_target_backward_decoded,
    );

    let binary_op_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::BinaryOperator>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::BinaryOperator = crate::pyopcode::binary_op_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::binary_op_arg",
        "pyre_interpreter::binary_op_arg",
        binary_op_arg as *const (),
    );

    let comparison_op_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::ComparisonOperator>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::ComparisonOperator = crate::pyopcode::comparison_op_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::comparison_op_arg",
        "pyre_interpreter::comparison_op_arg",
        comparison_op_arg as *const (),
    );

    let invert_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::Invert>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::Invert = crate::pyopcode::invert_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::invert_arg",
        "pyre_interpreter::invert_arg",
        invert_arg as *const (),
    );

    let build_slice_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::BuildSliceArgCount>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::BuildSliceArgCount = crate::pyopcode::build_slice_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::build_slice_arg",
        "pyre_interpreter::build_slice_arg",
        build_slice_arg as *const (),
    );

    let common_constant_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::CommonConstant>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::CommonConstant = crate::pyopcode::common_constant_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::common_constant_arg",
        "pyre_interpreter::common_constant_arg",
        common_constant_arg as *const (),
    );

    let convert_value_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::ConvertValueOparg>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::ConvertValueOparg = crate::pyopcode::convert_value_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::convert_value_arg",
        "pyre_interpreter::convert_value_arg",
        convert_value_arg as *const (),
    );

    let special_method_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::SpecialMethod>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::SpecialMethod = crate::pyopcode::special_method_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::special_method_arg",
        "pyre_interpreter::special_method_arg",
        special_method_arg as *const (),
    );

    let make_function_flag_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::MakeFunctionFlag>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::MakeFunctionFlag = crate::pyopcode::make_function_flag_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::make_function_flag_arg",
        "pyre_interpreter::make_function_flag_arg",
        make_function_flag_arg as *const (),
    );

    let intrinsic_function_1_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::IntrinsicFunction1>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::IntrinsicFunction1 = crate::pyopcode::intrinsic_function_1_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::intrinsic_function_1_arg",
        "pyre_interpreter::intrinsic_function_1_arg",
        intrinsic_function_1_arg as *const (),
    );

    let intrinsic_function_2_arg: fn(
        crate::bytecode::Arg<crate::bytecode::oparg::IntrinsicFunction2>,
        crate::bytecode::OpArg,
    ) -> crate::bytecode::IntrinsicFunction2 = crate::pyopcode::intrinsic_function_2_arg;
    // ABI-UNSOUND: the result is an ADT. `return_type_string_to_value_type`
    // classifies every type name it does not know as `Type::Ref`, so this
    // one-byte enum is read back as a reference.
    push_abi_unsound_alias_pair(
        &mut entries,
        &mut abi_unsound_results,
        "pyre_interpreter::pyopcode::intrinsic_function_2_arg",
        "pyre_interpreter::intrinsic_function_2_arg",
        intrinsic_function_2_arg as *const (),
    );

    pa2!(
        &mut entries,
        "pyre_interpreter::pyopcode::raise_kind_arg_as_usize",
        "pyre_interpreter::raise_kind_arg_as_usize",
        crate::pyopcode::raise_kind_arg_as_usize,
    );

    // `PyError::type_error` deliberately remains unpublished: its by-value
    // `String` argument is a three-word aggregate with no one-word
    // residual-call ABI.

    // RPython convention (cross-reference `support.py:255-271` for
    // the C-trunc helpers, `rint.py:398/495` for the Python-floor
    // ones) is to keep the two semantic flavours under DISTINCT
    // canonical names:
    //
    //   - bare `int_mod` / `int_floordiv` — the lltype-level
    //     truncating primitive (canonical names of the
    //     `_ll_2_int_mod` / `_ll_2_int_floordiv` no-branch reverse).
    //     C-truncating output.
    //   - `int.py_mod` / `int.py_div` — the Python-semantic
    //     `@jit.oopspec("int.py_mod")` / `@jit.oopspec("int.py_div")`
    //     names that decorate `ll_int_py_mod` / `ll_int_py_div`.
    //     Python-floor output.
    //
    // Pyre's `jtransform.rs` BinOp{mod,floordiv,Int} arm emits a
    // `CallTarget::function_path(["_ll_2_int_mod"])` /
    // `CallTarget::function_path(["_ll_2_int_floordiv"])` per
    // `jtransform.py:576-577 rewrite_op_int_floordiv =
    // _do_builtin_call` (which resolves the helper through
    // `support.py` `_ll_2_int_mod` / `_ll_2_int_floordiv`).
    // A Rust `/` / `%` in a descended body is that route-(a) call.
    // When the helper graph is a candidate it is an `inline_call`;
    // otherwise it stays the residual whose address is registered
    // below.  The Python-floor `ll_int_py_*` pair registered after it
    // is route (b): `int_floordiv` / `int_mod` call the interpreter's
    // `#[oopspec("int.py_div")]` twins, so the generated `//` / `%`
    // descent records the same elidable `int.py_div` / `int.py_mod`
    // call the hand fold did.
    //
    // `register_macro_helper_trace_fnaddr` strips the leading segment
    // from `full_path`; for a single-segment path (no `::`) the entire
    // string survives as the canonical CallPath, matching the segment
    // shape jtransform produces.
    //
    // The Rust-source graphs are `objspace::descroperation`'s
    // `_ll_1_int_abs` / `_ll_2_int_floordiv` / `_ll_2_int_mod`
    // (`support.py` bodies) and `ll_math_sqrt` (`ll_math.py
    // ll_math_sqrt`). The last is seeded as `_ll_1_ll_math_ll_math_sqrt`
    // (`support.py` alias of that function object; `builtin_graphs`
    // shares the graph). `find_all_graphs_bfs` seeds those canonical
    // names, and a route-(a) call whose graph is a candidate is an
    // `inline_call`. The fnaddrs below are the residual/blackhole
    // address for a call that stays residual.
    cpa1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::_ll_1_int_abs",
        "_ll_1_int_abs",
        crate::objspace::descroperation::_ll_1_int_abs,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::_ll_2_int_floordiv",
        "_ll_2_int_floordiv",
        crate::objspace::descroperation::_ll_2_int_floordiv,
    );
    cpa2!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::_ll_2_int_mod",
        "_ll_2_int_mod",
        crate::objspace::descroperation::_ll_2_int_mod,
    );
    // `support.py` `_ll_1_gc_identityhash` / `_ll_1_gc_id`: residual
    // targets of `jtransform.py rewrite_op_gc_identityhash` /
    // `rewrite_op_gc_id` (`_do_builtin_call`). Body is
    // `gc_hook::gc_identityhash` / `gc_hook::gc_id` (`lltype.identityhash` / `llop.gc_id`).
    // Without these the codewriter falls back to `symbolic_fnaddr_for_path`.
    cpa1!(
        &mut entries,
        "pyre_object::gc_hook::_ll_1_gc_identityhash",
        "_ll_1_gc_identityhash",
        pyre_object::gc_hook::_ll_1_gc_identityhash,
    );
    cpa1!(
        &mut entries,
        "pyre_object::gc_hook::_ll_1_gc_id",
        "_ll_1_gc_id",
        pyre_object::gc_hook::_ll_1_gc_id,
    );
    // `ll_math.py ll_math_sqrt` raises; the residual ABI is the Ok `f64`
    // with `PyError` published out of band (`ResidualError`). One function
    // object (`support.py` `_ll_1_ll_math_ll_math_sqrt = ll_math.ll_math_sqrt`);
    // the host publishes the source path and `pin_builtin_graphs` aliases
    // the canonical seed name onto the same GraphKey.
    cpa1!(
        &mut entries,
        "pyre_interpreter::objspace::descroperation::ll_math_sqrt",
        "ll_math_sqrt",
        _ll_1_ll_math_ll_math_sqrt_word,
    );
    p2!(
        &mut entries,
        "pyre_object::rint::ll_int_py_div",
        pyre_object::rint::ll_int_py_div,
    );
    p2!(
        &mut entries,
        "pyre_object::rint::ll_int_py_mod",
        pyre_object::rint::ll_int_py_mod,
    );
    // `ll_dict_resize.oopspec = 'odict.resize(d)'` residual. Oopspec is
    // not `dont_look_inside`, so the residual path stays the template.
    p1!(
        &mut entries,
        "pyre_object::rordereddict::ll_dict_resize",
        pyre_object::rordereddict::ll_dict_resize
            as fn(&mut pyre_object::dictmultiobject::IntDictStorage),
    );
    // Generic `dont_look_inside` helpers skip HELPER_FNADDRS
    // (`HelperFnAddrSkip::Generic`). Each concrete instantiation is its
    // own funcptr (`annlowlevel.specialize` / `getfunctionptr`); bind
    // every RDict monomorph under `residual_inst_suffix`.
    register_rdict_dont_look_inside_inst::<
        i64,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::IntKeyHash,
    >(&mut entries);
    // `rordereddict.py` `ll_dict_lookup` / `d.keyhash(key)` take the
    // lltype value. Every key type here is one word (i64, and GCREF
    // wrappers interned as Ptr(STR) / OBJECTPTR) and publishes the
    // `_word` trampolines.
    register_rdict_key_word_inst::<
        i64,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::IntKeyHash,
    >(&mut entries);
    register_rdict_setitem_inst::<
        i64,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::IntKeyHash,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::dictmultiobject::ObjectKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::ObjectKeyBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::dictmultiobject::ObjectKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::ObjectKeyBuildHasher,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::dictmultiobject::BytesKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::dictmultiobject::BytesKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::dictmultiobject::BytesKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::dictmultiobject::UnicodeKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::UnicodeKeyHash,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::dictmultiobject::UnicodeKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::UnicodeKeyHash,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::dictmultiobject::UnicodeKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::UnicodeKeyHash,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::celldict::StrKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::celldict::StrKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::celldict::StrKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::dictmultiobject::ObjectKey,
        (),
        pyre_object::dictmultiobject::ObjectKeyBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::dictmultiobject::ObjectKey,
        (),
        pyre_object::dictmultiobject::ObjectKeyBuildHasher,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::dictmultiobject::ObjectKey,
        (),
        pyre_object::dictmultiobject::ObjectKeyBuildHasher,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<i64, (), pyre_object::dictmultiobject::IntKeyHash>(
        &mut entries,
    );
    register_set_storage_inst::<i64, pyre_object::dictmultiobject::IntKeyHash>(&mut entries);
    register_rdict_key_word_inst::<i64, (), pyre_object::dictmultiobject::IntKeyHash>(&mut entries);
    register_rdict_setitem_inst::<i64, (), pyre_object::dictmultiobject::IntKeyHash>(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::dictmultiobject::BytesKey,
        (),
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_set_storage_inst::<
        pyre_object::dictmultiobject::BytesKey,
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::dictmultiobject::BytesKey,
        (),
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::dictmultiobject::BytesKey,
        (),
        pyre_object::dictmultiobject::BytesKeyHash,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::celldict::StrKey,
        (),
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_set_storage_inst::<
        pyre_object::celldict::StrKey,
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::celldict::StrKey,
        (),
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::celldict::StrKey,
        (),
        pyre_object::dictmultiobject::StrKeyBuildHasher,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::setobject::IdentitySetKey,
        (),
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_set_storage_inst::<
        pyre_object::setobject::IdentitySetKey,
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::setobject::IdentitySetKey,
        (),
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::setobject::IdentitySetKey,
        (),
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_rdict_dont_look_inside_inst::<
        pyre_object::identitydict::IdentityKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_rdict_key_word_inst::<
        pyre_object::identitydict::IdentityKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);
    register_rdict_setitem_inst::<
        pyre_object::identitydict::IdentityKey,
        pyre_object::PyObjectRef,
        pyre_object::dictmultiobject::CachedObjectDigestBuildHasher,
    >(&mut entries);

    // `support.py _ll_1_cast_uint_to_float` / `_ll_1_cast_float_to_uint`
    // residual-call targets emitted by
    // `codewriter/jtransform.rs:cast_*_to_*` (mirroring
    // `jtransform.py _do_builtin_call`).  Without these the
    // codewriter falls back to `symbolic_fnaddr_for_path`, which
    // produces a deterministic but unbound hash — fine for source
    // analysis but unreachable at runtime.  The 1-segment root_path
    // alias is what `CallTarget::function_path(["cast_uint_to_float"])`
    // resolves against after `register_macro_helper_trace_fnaddr`
    // strips the crate segment.
    pa1!(
        &mut entries,
        "majit_metainterp::blackhole::cast_uint_to_float",
        "majit_metainterp::cast_uint_to_float",
        majit_metainterp::blackhole::cast_uint_to_float,
    );
    pa1!(
        &mut entries,
        "majit_metainterp::blackhole::cast_float_to_uint",
        "majit_metainterp::cast_float_to_uint",
        majit_metainterp::blackhole::cast_float_to_uint,
    );
    // `support.py` helpers of `rewrite_op_cast_int_to_longlong` and its
    // siblings, called where `Signed` is 32 bits wide.
    cpa1!(
        &mut entries,
        "majit_metainterp::jitcode::support::_ll_1_llong_from_int",
        "_ll_1_llong_from_int",
        majit_metainterp::jitcode::support::_ll_1_llong_from_int,
    );
    cpa1!(
        &mut entries,
        "majit_metainterp::jitcode::support::_ll_1_ullong_from_int",
        "_ll_1_ullong_from_int",
        majit_metainterp::jitcode::support::_ll_1_ullong_from_int,
    );
    cpa1!(
        &mut entries,
        "majit_metainterp::jitcode::support::_ll_1_llong_from_uint",
        "_ll_1_llong_from_uint",
        majit_metainterp::jitcode::support::_ll_1_llong_from_uint,
    );
    cpa1!(
        &mut entries,
        "majit_metainterp::jitcode::support::_ll_1_ullong_from_uint",
        "_ll_1_ullong_from_uint",
        majit_metainterp::jitcode::support::_ll_1_ullong_from_uint,
    );
    cpa1!(
        &mut entries,
        "majit_metainterp::jitcode::support::_ll_1_llong_to_int",
        "_ll_1_llong_to_int",
        majit_metainterp::jitcode::support::_ll_1_llong_to_int,
    );
    // `support.py _ll_1_threadlocalref_get` residual-call target
    // emitted by `rewrite_op_threadlocalref_get`.
    pa1!(
        &mut entries,
        "majit_metainterp::blackhole::threadlocalref_get",
        "majit_metainterp::threadlocalref_get",
        majit_metainterp::blackhole::threadlocalref_get,
    );
    pa2!(
        &mut entries,
        "majit_metainterp::blackhole::threadlocalref_store",
        "majit_metainterp::threadlocalref_store",
        majit_metainterp::blackhole::threadlocalref_store,
    );

    merge_macro_helper_fnaddrs(&mut entries, &abi_unsound_arguments);

    let by_path = fnaddr_path_index(&entries);
    majit_ir::helper_fnaddr::set_native_entries(majit_ir::helper_fnaddr::native_entry_pairs(
        &entries,
        |path| by_path.get(path).copied(),
        generated_entries,
    ));
    JitTraceFnaddrTables {
        rows: entries,
        abi_unsound_arguments,
        abi_unsound_results,
        by_path,
    }
}

fn register_set_storage_inst<K, H>(entries: &mut Vec<(&'static str, i64)>)
where
    K: 'static,
    H: Default + 'static,
{
    let types = [std::any::type_name::<K>(), std::any::type_name::<H>()];
    p1_inst!(
        entries,
        "pyre_object::setobject::alloc_empty_set_storage",
        pyre_object::setobject::alloc_empty_set_storage::<K, H>,
        &types,
    );
}

fn register_rdict_dont_look_inside_inst<K, V, S>(entries: &mut Vec<(&'static str, i64)>)
where
    K: ResidualSlot
        + WasmWord
        + std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets
        + pyre_object::rordereddict::DirectCompare,
    V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
    S: pyre_object::rordereddict::RDictKeyHash<K>,
    (K, V): pyre_object::rordereddict::GcEntriesType,
{
    let kvs = [
        std::any::type_name::<K>(),
        std::any::type_name::<V>(),
        std::any::type_name::<S>(),
    ];
    p1_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_grow_trampoline",
        pyre_object::rordereddict::ll_dict_grow_trampoline::<K, V, S>,
        &kvs,
    );
    p1_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_create_initial_index_trampoline",
        pyre_object::rordereddict::ll_dict_create_initial_index_trampoline::<K, V, S>,
        &kvs,
    );
    p1_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_remove_deleted_items",
        pyre_object::rordereddict::ll_dict_remove_deleted_items::<K, V, S>,
        &kvs,
    );
    p2_inst!(
        entries,
        "pyre_object::rordereddict::ll_dictnext_trampoline",
        pyre_object::rordereddict::ll_dictnext_trampoline::<K, V, S>,
        &kvs,
    );
    p3_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_del_trampoline",
        pyre_object::rordereddict::ll_dict_del_trampoline::<K, V, S>,
        &kvs,
    );
}

fn register_rdict_key_word_inst<K, V, S>(entries: &mut Vec<(&'static str, i64)>)
where
    K: ResidualSlot
        + WasmWord
        + std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets
        + pyre_object::rordereddict::Equivalent<K>,
    V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
    S: pyre_object::rordereddict::RDictKeyHash<K>,
    (K, V): pyre_object::rordereddict::GcEntriesType,
{
    const {
        assert!(std::mem::size_of::<K>() <= std::mem::size_of::<i64>());
    };
    let kvsk = [
        std::any::type_name::<K>(),
        std::any::type_name::<V>(),
        std::any::type_name::<S>(),
        std::any::type_name::<K>(),
    ];
    up4_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_lookup_trampoline",
        ll_dict_lookup_trampoline_word::<K, V, S>,
        &kvsk,
    );
    up4_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_lookup_store_trampoline",
        ll_dict_lookup_store_trampoline_word::<K, V, S>,
        &kvsk,
    );
    p3_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_contains_trampoline",
        ll_dict_contains_trampoline_word::<K, V, S>,
        &kvsk,
    );
    p2_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_hash_of",
        pyre_object::rordereddict::ll_dict_hash_of::<K, V, S, K>,
        &kvsk,
    );
}

fn register_rdict_setitem_inst<K, V, S>(entries: &mut Vec<(&'static str, i64)>)
where
    K: ResidualSlot
        + WasmWord
        + std::hash::Hash
        + Eq
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets,
    V: ResidualSlot
        + WasmWord
        + Copy
        + pyre_object::rordereddict::EntryDummy
        + pyre_object::rordereddict::GcRefOffsets,
    S: pyre_object::rordereddict::RDictKeyHash<K>,
    (K, V): pyre_object::rordereddict::GcEntriesType,
{
    let kvs = [
        std::any::type_name::<K>(),
        std::any::type_name::<V>(),
        std::any::type_name::<S>(),
    ];
    p5_inst!(
        entries,
        "pyre_object::rordereddict::ll_dict_setitem_lookup_done_trampoline",
        pyre_object::rordereddict::ll_dict_setitem_lookup_done_trampoline::<K, V, S>,
        &kvs,
    );
}

fn intern_fnaddr_path(s: String) -> &'static str {
    use rustc_hash::FxHashMap;
    use std::sync::{Mutex, OnceLock};
    static INTERN: OnceLock<Mutex<FxHashMap<String, &'static str>>> = OnceLock::new();
    let mut map = INTERN
        .get_or_init(|| Mutex::new(FxHashMap::default()))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if let Some(&path) = map.get(&s) {
        return path;
    }
    let leaked: &'static str = Box::leak(s.clone().into_boxed_str());
    map.insert(s, leaked);
    leaked
}

/// Fold the macro-published trampoline slice into the hand-listed table.
///
/// Hand-listed `(path, i64)` rows carry no macro ABI; the translator stores
/// an empty `abi` for them and skips the trampoline-vs-calldescr check.
///
/// An occupied slot takes the trampoline from `emit_helper_call_target_fn`,
/// unless the hand-listed address is in `abi_unsound_arguments`. That
/// trampoline is the descr-word entry (`descr.py` `CallDescr.create_call_stub`):
/// a Bool `FUNC.RESULT` is widened to a full `Signed` word before `bh_call_i`
/// reads it. A raw `extern "C" fn() -> bool` is not that ABI. Duplicate
/// registry rows for the same path must agree on arity. Each row is
/// published as the full `module_path!()::name` and, when the function is
/// nested and `{crate}::{leaf}` is unique among full paths, that short alias.
/// `register_macro_helper_trace_fnaddr` then adds the crate-stripped and
/// `crate::` spellings from those keys. Inherent `&self` trampolines keep
/// the free-function spelling on [`HelperFnAddr::path`]; this merge
/// publishes their `module::Type::method` keys from
/// [`HelperFnAddr::impl_method_fnaddr_paths`] so a residual reloc uses
/// the address captured in the defining crate. Those keys are not fed
/// through the `{crate}::{leaf}` unique-short-alias rule: inventing
/// `crate::leaf` next to `crate::Type::leaf` shares the trampoline with
/// a spelling the uniqueness census cannot pair.
fn merge_macro_helper_fnaddrs(
    entries: &mut Vec<(&'static str, i64)>,
    abi_unsound_arguments: &[i64],
) {
    use rustc_hash::{FxHashMap, FxHashSet};

    fn claim<'a, K: Eq + std::hash::Hash>(
        map: &mut FxHashMap<K, Option<&'a str>>,
        key: K,
        path: &'a str,
    ) {
        match map.entry(key) {
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(Some(path));
            }
            std::collections::hash_map::Entry::Occupied(mut existing) => {
                if existing.get() != &Some(path) {
                    existing.insert(None);
                }
            }
        }
    }

    fn publish(
        entries: &mut Vec<(&'static str, i64)>,
        entry_pos: &mut FxHashMap<&'static str, usize>,
        abi_unsound: &FxHashSet<i64>,
        path: &'static str,
        addr: i64,
    ) {
        match entry_pos.entry(path) {
            std::collections::hash_map::Entry::Occupied(existing) => {
                let idx = *existing.get();
                let slot = &mut entries[idx];
                if !abi_unsound.contains(&slot.1) {
                    slot.1 = addr;
                }
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(entries.len());
                entries.push((path, addr));
            }
        }
    }

    #[cfg(debug_assertions)]
    fn check_arity<'a>(arities: &mut FxHashMap<&'a str, u8>, path: &'a str, arity: u8) {
        match arities.entry(path) {
            std::collections::hash_map::Entry::Occupied(existing) => {
                debug_assert_eq!(
                    *existing.get(),
                    arity,
                    "duplicate helper fnaddr arity mismatch for {path}"
                );
            }
            std::collections::hash_map::Entry::Vacant(slot) => {
                slot.insert(arity);
            }
        }
    }

    let mut entry_pos: FxHashMap<&'static str, usize> =
        FxHashMap::with_capacity_and_hasher(entries.len(), Default::default());
    for (i, (path, _)) in entries.iter().enumerate() {
        entry_pos.entry(*path).or_insert(i);
    }
    let abi_unsound: FxHashSet<i64> = abi_unsound_arguments.iter().copied().collect();
    #[cfg(debug_assertions)]
    let mut arities: FxHashMap<&str, u8> = FxHashMap::default();

    let mut rows: Vec<(&'static str, i64, u8)> = Vec::new();
    majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
        let addr = desc.get() as i64;
        if addr == 0 || desc.is_impl_method() {
            return;
        }
        rows.push((desc.path, addr, desc.arity));
    });

    // `Some(path)` while one full path owns the key, `None` once a second
    // distinct path claims it.
    let mut short_alias_owner: FxHashMap<(&str, &str), Option<&str>> = FxHashMap::default();
    let mut remainder_owner: FxHashMap<&str, Option<&str>> = FxHashMap::default();
    let mut addr_row_counts: FxHashMap<i64, usize> = FxHashMap::default();
    for &(path, addr, _) in &rows {
        *addr_row_counts.entry(addr).or_insert(0) += 1;
        if let Some((crate_seg, rest)) = path.split_once("::") {
            let leaf = rest.rsplit("::").next().unwrap_or(rest);
            if rest != leaf {
                claim(&mut short_alias_owner, (crate_seg, leaf), path);
                claim(&mut remainder_owner, rest, path);
            }
        }
    }
    // Manual `entries` for generic `__inst_*` monomorphs share the
    // `{crate}::{leaf}` namespace: a macro helper must not squat on
    // `{crate}::{leaf}` when manual entries publish another module's helper
    // under the same template leaf (e.g. `rweakkeydict` vs `rordereddict`
    // `ll_dict_lookup_trampoline`). Limit to `__inst_` rows because
    // non-generic `entries` already come from `rows` under another re-export.
    for &(path, _) in entries.iter() {
        if let Some((crate_seg, rest)) = path.split_once("::") {
            let leaf = rest.rsplit("::").next().unwrap_or(rest);
            if rest != leaf
                && let Some((base_leaf, _)) = leaf.split_once("__inst_")
            {
                let owner = path.split("__inst_").next().unwrap_or(path);
                claim(&mut short_alias_owner, (crate_seg, base_leaf), owner);
            }
        }
    }

    for &(full_path, addr, arity) in &rows {
        #[cfg(not(debug_assertions))]
        let _ = arity;
        #[cfg(debug_assertions)]
        check_arity(&mut arities, full_path, arity);
        publish(&mut *entries, &mut entry_pos, &abi_unsound, full_path, addr);
        if let Some((crate_seg, rest)) = full_path.split_once("::") {
            let leaf = rest.rsplit("::").next().unwrap_or(rest);
            if rest != leaf {
                if matches!(short_alias_owner.get(&(crate_seg, leaf)), Some(Some(_))) {
                    let path = intern_fnaddr_path(format!("{crate_seg}::{leaf}"));
                    #[cfg(debug_assertions)]
                    check_arity(&mut arities, path, arity);
                    publish(&mut *entries, &mut entry_pos, &abi_unsound, path, addr);
                }
                // Crate-stripped `module::name` is the FunctionPath a residual
                // in another crate records (`eval::leaf`). Unique short
                // `{crate}::{leaf}` does not replace that spelling.
                if matches!(remainder_owner.get(rest), Some(Some(_))) && addr_row_counts[&addr] == 1
                {
                    #[cfg(debug_assertions)]
                    check_arity(&mut arities, rest, arity);
                    publish(&mut *entries, &mut entry_pos, &abi_unsound, rest, addr);
                }
            }
        }
    }

    // Type-qualified reloc keys for inherent `&self` trampolines. An occupied
    // slot takes the defining-crate trampoline, matching the free-function
    // pass, unless the hand-listed address is in `abi_unsound_arguments`.
    // A `{crate}::{leaf}` short alias is not derived.
    majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
        let addr = desc.get() as i64;
        if addr == 0 || !desc.is_impl_method() {
            return;
        }
        for path in desc.impl_method_fnaddr_paths() {
            let path = intern_fnaddr_path(path);
            #[cfg(debug_assertions)]
            check_arity(&mut arities, path, desc.arity);
            publish(&mut *entries, &mut entry_pos, &abi_unsound, path, addr);
        }
    });
}

/// Paths [`merge_macro_helper_fnaddrs`] binds to a macro descr-word adapter,
/// including unique `{crate}::{leaf}` short aliases and impl-method keys.
fn helper_adapter_by_path() -> &'static std::collections::HashMap<String, i64> {
    use std::collections::{HashMap, HashSet};
    use std::sync::OnceLock;
    static MAP: OnceLock<HashMap<String, i64>> = OnceLock::new();
    MAP.get_or_init(|| {
        let mut map = HashMap::new();
        let mut free_rows: Vec<(&str, i64)> = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || desc.is_impl_method() {
                return;
            }
            free_rows.push((desc.path, addr));
        });
        let mut short_alias_owners: HashMap<String, HashSet<&str>> = HashMap::new();
        for (path, _) in &free_rows {
            if let Some((crate_seg, rest)) = path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    short_alias_owners
                        .entry(format!("{crate_seg}::{leaf}"))
                        .or_default()
                        .insert(*path);
                }
            }
        }
        let unique_short_aliases: HashSet<String> = short_alias_owners
            .into_iter()
            .filter(|(_, owners)| owners.len() == 1)
            .map(|(alias, _)| alias)
            .collect();
        let mut remainder_owners: HashMap<&str, HashSet<&str>> = HashMap::new();
        let mut addr_row_counts: HashMap<i64, usize> = HashMap::new();
        for (path, addr) in &free_rows {
            *addr_row_counts.entry(*addr).or_insert(0) += 1;
            if let Some((_, rest)) = path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    remainder_owners.entry(rest).or_default().insert(*path);
                }
            }
        }
        let unique_remainders: HashSet<&str> = remainder_owners
            .into_iter()
            .filter(|(_, owners)| owners.len() == 1)
            .map(|(rest, _)| rest)
            .collect();
        for (full_path, addr) in &free_rows {
            map.insert((*full_path).to_string(), *addr);
            if let Some((crate_seg, rest)) = full_path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    let short = format!("{crate_seg}::{leaf}");
                    if unique_short_aliases.contains(&short) {
                        map.insert(short, *addr);
                    }
                    if unique_remainders.contains(rest) && addr_row_counts.get(addr) == Some(&1) {
                        map.insert(rest.to_string(), *addr);
                    }
                }
            }
        }
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || !desc.is_impl_method() {
                return;
            }
            for path in desc.impl_method_fnaddr_paths() {
                map.insert(path, addr);
            }
        });
        map
    })
}

/// Occupied-slot address after merge: the descr-word adapter, unless the
/// hand-listed address is an unsound-argument residual.
pub fn occupied_published_addr(path: &str, fallback: i64) -> i64 {
    if is_abi_unsound_argument_residual(fallback as usize) {
        return fallback;
    }
    helper_adapter_by_path()
        .get(path)
        .copied()
        .unwrap_or(fallback)
}

/// Build-time addresses of the prebuilt static `PyType` singletons that
/// pyre source carries through the flowgraph as opaque `LOAD_GLOBAL`
/// constants (`flowcontext.py` pushes the per-module-globals entry
/// as `Constant(value)`).  The codewriter bakes each into
/// `JitCode.constants_i` as a build-time `ConstValue::Int(addr)`.
///
/// The translator (`majit-translate`) sits in `rpython/` layer terms
/// below the object space and must not import `pyre-object`; the driver
/// supplies these prebuilt-instance addresses across the translation
/// boundary the same way `rpython/jit` receives `Constant(GCREF)` from
/// the host rather than importing `pypy/objspace`.  Resolved here in the
/// same build-script process that runs the translator, so the captured
/// addresses are identical to a direct `&pyre_object::X` read at the
/// codewriter call site.
///
/// Keys name the static's path.  The front-end reaches them through
/// `HostStaticAddrs::pytypes` and matches with `front::mir`'s
/// `static_key_matches`, which accepts the full path, the crate-stripped
/// path, or either with the key as a `::`-boundary suffix — so both the
/// `module::NAME` spelling the rows below use and the fully-qualified
/// spelling [`pyre_class_pytype_addrs`] carries resolve the same static.
pub fn jit_static_pytype_addrs() -> Vec<(&'static str, i64)> {
    macro_rules! pytype_addr {
        ($key:literal, $($path:tt)::+) => {
            ($key, &pyre_object::$($path)::+ as *const _ as i64)
        };
    }
    let mut rows = vec![
        pytype_addr!(
            "bytearrayobject::BYTEARRAY_TYPE",
            bytearrayobject::BYTEARRAY_TYPE
        ),
        pytype_addr!("bytesobject::BYTES_TYPE", bytesobject::BYTES_TYPE),
        pytype_addr!("bytesobject::BYTES_USER_TYPE", bytesobject::BYTES_USER_TYPE),
        pytype_addr!(
            "bytearrayobject::BYTEARRAY_USER_TYPE",
            bytearrayobject::BYTEARRAY_USER_TYPE
        ),
        pytype_addr!("interp_array::ARRAY_TYPE", interp_array::ARRAY_TYPE),
        pytype_addr!(
            "interp_array::ARRAY_USER_TYPE",
            interp_array::ARRAY_USER_TYPE
        ),
        pytype_addr!("weakref::WEAKREF_LAYOUT_TYPE", weakref::WEAKREF_LAYOUT_TYPE),
        pytype_addr!(
            "weakref::WEAKREF_LAYOUT_USER_TYPE",
            weakref::WEAKREF_LAYOUT_USER_TYPE
        ),
        pytype_addr!("mapdict::MAPDICT_OBJECT_TYPE", mapdict::MAPDICT_OBJECT_TYPE),
        pytype_addr!(
            "mapdict::ABSTRACT_ATTRIBUTE_CLASS",
            mapdict::ABSTRACT_ATTRIBUTE_CLASS
        ),
        pytype_addr!("mapdict::TERMINATOR_CLASS", mapdict::TERMINATOR_CLASS),
        pytype_addr!(
            "mapdict::DICT_TERMINATOR_CLASS",
            mapdict::DICT_TERMINATOR_CLASS
        ),
        pytype_addr!(
            "mapdict::NO_DICT_TERMINATOR_CLASS",
            mapdict::NO_DICT_TERMINATOR_CLASS
        ),
        pytype_addr!(
            "mapdict::DEVOLVED_DICT_TERMINATOR_CLASS",
            mapdict::DEVOLVED_DICT_TERMINATOR_CLASS
        ),
        pytype_addr!(
            "mapdict::PLAIN_ATTRIBUTE_CLASS",
            mapdict::PLAIN_ATTRIBUTE_CLASS
        ),
        pytype_addr!(
            "mapdict::UNBOXED_PLAIN_ATTRIBUTE_CLASS",
            mapdict::UNBOXED_PLAIN_ATTRIBUTE_CLASS
        ),
        pytype_addr!(
            "celldict::OBJECT_MUTABLE_CELL_TYPE",
            celldict::OBJECT_MUTABLE_CELL_TYPE
        ),
        pytype_addr!(
            "listobject::KEY_CONTAINER_TYPE",
            listobject::KEY_CONTAINER_TYPE
        ),
        pytype_addr!(
            "celldict::INT_MUTABLE_CELL_TYPE",
            celldict::INT_MUTABLE_CELL_TYPE
        ),
        pytype_addr!("celldict::VERSION_TAG_TYPE", celldict::VERSION_TAG_TYPE),
        pytype_addr!("typeobject::LAYOUT_TYPE", typeobject::LAYOUT_TYPE),
        pytype_addr!(
            "dictmultiobject::MODULE_DICT_TYPE",
            dictmultiobject::MODULE_DICT_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_KEYS_TYPE",
            dictmultiobject::DICT_KEYS_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_VALUES_TYPE",
            dictmultiobject::DICT_VALUES_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_ITEMS_TYPE",
            dictmultiobject::DICT_ITEMS_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_KEYITERATOR_TYPE",
            dictmultiobject::DICT_KEYITERATOR_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_VALUEITERATOR_TYPE",
            dictmultiobject::DICT_VALUEITERATOR_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_ITEMITERATOR_TYPE",
            dictmultiobject::DICT_ITEMITERATOR_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_REVERSEKEYITERATOR_TYPE",
            dictmultiobject::DICT_REVERSEKEYITERATOR_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_REVERSEVALUEITERATOR_TYPE",
            dictmultiobject::DICT_REVERSEVALUEITERATOR_TYPE
        ),
        pytype_addr!(
            "dictmultiobject::DICT_REVERSEITEMITERATOR_TYPE",
            dictmultiobject::DICT_REVERSEITEMITERATOR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXCEPTION_TYPE",
            interp_exceptions::EXCEPTION_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::BASE_EXCEPTION_USER_TYPE",
            interp_exceptions::BASE_EXCEPTION_USER_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE",
            interp_exceptions::EXCEPTION_EXTENDED_USER_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_EXCEPTION_TYPE",
            interp_exceptions::EXC_EXCEPTION_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_ARITHMETIC_ERROR_TYPE",
            interp_exceptions::EXC_ARITHMETIC_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_OVERFLOW_ERROR_TYPE",
            interp_exceptions::EXC_OVERFLOW_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_ZERO_DIVISION_ERROR_TYPE",
            interp_exceptions::EXC_ZERO_DIVISION_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_TYPE_ERROR_TYPE",
            interp_exceptions::EXC_TYPE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_VALUE_ERROR_TYPE",
            interp_exceptions::EXC_VALUE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_NAME_ERROR_TYPE",
            interp_exceptions::EXC_NAME_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_UNBOUND_LOCAL_ERROR_TYPE",
            interp_exceptions::EXC_UNBOUND_LOCAL_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_INDEX_ERROR_TYPE",
            interp_exceptions::EXC_INDEX_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_KEY_ERROR_TYPE",
            interp_exceptions::EXC_KEY_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_ATTRIBUTE_ERROR_TYPE",
            interp_exceptions::EXC_ATTRIBUTE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_RUNTIME_ERROR_TYPE",
            interp_exceptions::EXC_RUNTIME_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_STOP_ITERATION_TYPE",
            interp_exceptions::EXC_STOP_ITERATION_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_IMPORT_ERROR_TYPE",
            interp_exceptions::EXC_IMPORT_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_NOT_IMPLEMENTED_ERROR_TYPE",
            interp_exceptions::EXC_NOT_IMPLEMENTED_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_ASSERTION_ERROR_TYPE",
            interp_exceptions::EXC_ASSERTION_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_REFERENCE_ERROR_TYPE",
            interp_exceptions::EXC_REFERENCE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_GENERATOR_EXIT_TYPE",
            interp_exceptions::EXC_GENERATOR_EXIT_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_RECURSION_ERROR_TYPE",
            interp_exceptions::EXC_RECURSION_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_OS_ERROR_TYPE",
            interp_exceptions::EXC_OS_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_FILE_NOT_FOUND_ERROR_TYPE",
            interp_exceptions::EXC_FILE_NOT_FOUND_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_UNICODE_DECODE_ERROR_TYPE",
            interp_exceptions::EXC_UNICODE_DECODE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_UNICODE_ENCODE_ERROR_TYPE",
            interp_exceptions::EXC_UNICODE_ENCODE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_UNICODE_TRANSLATE_ERROR_TYPE",
            interp_exceptions::EXC_UNICODE_TRANSLATE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_SYSTEM_EXIT_TYPE",
            interp_exceptions::EXC_SYSTEM_EXIT_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_MEMORY_ERROR_TYPE",
            interp_exceptions::EXC_MEMORY_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_SYSTEM_ERROR_TYPE",
            interp_exceptions::EXC_SYSTEM_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_BUFFER_ERROR_TYPE",
            interp_exceptions::EXC_BUFFER_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_LOOKUP_ERROR_TYPE",
            interp_exceptions::EXC_LOOKUP_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_UNICODE_ERROR_TYPE",
            interp_exceptions::EXC_UNICODE_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_MODULE_NOT_FOUND_ERROR_TYPE",
            interp_exceptions::EXC_MODULE_NOT_FOUND_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_SYNTAX_ERROR_TYPE",
            interp_exceptions::EXC_SYNTAX_ERROR_TYPE
        ),
        pytype_addr!(
            "interp_exceptions::EXC_STOP_ASYNC_ITERATION_TYPE",
            interp_exceptions::EXC_STOP_ASYNC_ITERATION_TYPE
        ),
        pytype_addr!("generator::GENERATOR_TYPE", generator::GENERATOR_TYPE),
        pytype_addr!("generator::COROUTINE_TYPE", generator::COROUTINE_TYPE),
        pytype_addr!(
            "generator::ASYNC_GENERATOR_TYPE",
            generator::ASYNC_GENERATOR_TYPE
        ),
        pytype_addr!(
            "generator::COROUTINE_WRAPPER_TYPE",
            generator::COROUTINE_WRAPPER_TYPE
        ),
        pytype_addr!(
            "generator::ASYNC_GEN_VALUE_WRAPPER_TYPE",
            generator::ASYNC_GEN_VALUE_WRAPPER_TYPE
        ),
        pytype_addr!(
            "generator::ASYNC_GEN_ASEND_TYPE",
            generator::ASYNC_GEN_ASEND_TYPE
        ),
        pytype_addr!(
            "generator::ASYNC_GEN_ATHROW_TYPE",
            generator::ASYNC_GEN_ATHROW_TYPE
        ),
        pytype_addr!("pyobject::INT_TYPE", pyobject::INT_TYPE),
        pytype_addr!("pyobject::INT_USER_TYPE", pyobject::INT_USER_TYPE),
        pytype_addr!("pyobject::FLOAT_USER_TYPE", pyobject::FLOAT_USER_TYPE),
        pytype_addr!("pyobject::COMPLEX_USER_TYPE", pyobject::COMPLEX_USER_TYPE),
        pytype_addr!("pyobject::STR_USER_TYPE", pyobject::STR_USER_TYPE),
        pytype_addr!("pyobject::TUPLE_USER_TYPE", pyobject::TUPLE_USER_TYPE),
        pytype_addr!("pyobject::BOOL_TYPE", pyobject::BOOL_TYPE),
        pytype_addr!("pyobject::FLOAT_TYPE", pyobject::FLOAT_TYPE),
        pytype_addr!("pyobject::COMPLEX_TYPE", pyobject::COMPLEX_TYPE),
        pytype_addr!("pyobject::STR_TYPE", pyobject::STR_TYPE),
        pytype_addr!("pyobject::LIST_TYPE", pyobject::LIST_TYPE),
        pytype_addr!("pyobject::LIST_USER_TYPE", pyobject::LIST_USER_TYPE),
        pytype_addr!("pyobject::TUPLE_TYPE", pyobject::TUPLE_TYPE),
        pytype_addr!("pyobject::DICT_TYPE", pyobject::DICT_TYPE),
        pytype_addr!("pyobject::FROZENDICT_TYPE", pyobject::FROZENDICT_TYPE),
        pytype_addr!("pyobject::LONG_TYPE", pyobject::LONG_TYPE),
        pytype_addr!("pyobject::LONG_USER_TYPE", pyobject::LONG_USER_TYPE),
        pytype_addr!("pyobject::NONE_TYPE", pyobject::NONE_TYPE),
        pytype_addr!(
            "pyobject::NOTIMPLEMENTED_TYPE",
            pyobject::NOTIMPLEMENTED_TYPE
        ),
        pytype_addr!("pyobject::ELLIPSIS_TYPE", pyobject::ELLIPSIS_TYPE),
        pytype_addr!("pyobject::MODULE_TYPE", pyobject::MODULE_TYPE),
        pytype_addr!("pyobject::MODULE_USER_TYPE", pyobject::MODULE_USER_TYPE),
        pytype_addr!("pyobject::MAPPING_PROXY_TYPE", pyobject::MAPPING_PROXY_TYPE),
        pytype_addr!("pyobject::TYPE_TYPE", pyobject::TYPE_TYPE),
        pytype_addr!("pyobject::W_ROOT_TYPE", pyobject::W_ROOT_TYPE),
        pytype_addr!("pyobject::INSTANCE_TYPE", pyobject::INSTANCE_TYPE),
        pytype_addr!("pyobject::INSTANCE_USER_TYPE", pyobject::INSTANCE_USER_TYPE),
        pytype_addr!("setobject::SET_TYPE", setobject::SET_TYPE),
        pytype_addr!("setobject::SET_USER_TYPE", setobject::SET_USER_TYPE),
        pytype_addr!("setobject::FROZENSET_TYPE", setobject::FROZENSET_TYPE),
        pytype_addr!(
            "setobject::FROZENSET_USER_TYPE",
            setobject::FROZENSET_USER_TYPE
        ),
        pytype_addr!(
            "specialisedtupleobject::SPECIALISED_TUPLE_II_TYPE",
            specialisedtupleobject::SPECIALISED_TUPLE_II_TYPE
        ),
        pytype_addr!(
            "specialisedtupleobject::SPECIALISED_TUPLE_FF_TYPE",
            specialisedtupleobject::SPECIALISED_TUPLE_FF_TYPE
        ),
        pytype_addr!(
            "specialisedtupleobject::SPECIALISED_TUPLE_OO_TYPE",
            specialisedtupleobject::SPECIALISED_TUPLE_OO_TYPE
        ),
        pytype_addr!("weakref::GC_WEAKREF_BOX_TYPE", weakref::GC_WEAKREF_BOX_TYPE),
        pytype_addr!("nestedscope::CELL_TYPE", nestedscope::CELL_TYPE),
        pytype_addr!("sliceobject::SLICE_TYPE", sliceobject::SLICE_TYPE),
        pytype_addr!("functional::RANGE_TYPE", functional::RANGE_TYPE),
        pytype_addr!("functional::RANGE_ITER_TYPE", functional::RANGE_ITER_TYPE),
        pytype_addr!("memoryview::MEMORYVIEW_TYPE", memoryview::MEMORYVIEW_TYPE),
        pytype_addr!("iterobject::SEQ_ITER_TYPE", iterobject::SEQ_ITER_TYPE),
        pytype_addr!(
            "iterobject::STR_ASCII_ITER_TYPE",
            iterobject::STR_ASCII_ITER_TYPE
        ),
        pytype_addr!("iterobject::STR_ITER_TYPE", iterobject::STR_ITER_TYPE),
        pytype_addr!("iterobject::MEMORY_ITER_TYPE", iterobject::MEMORY_ITER_TYPE),
        pytype_addr!("iterobject::ARRAY_ITER_TYPE", iterobject::ARRAY_ITER_TYPE),
        pytype_addr!("iterobject::LIST_ITER_TYPE", iterobject::LIST_ITER_TYPE),
        pytype_addr!(
            "iterobject::LIST_REVERSE_ITER_TYPE",
            iterobject::LIST_REVERSE_ITER_TYPE
        ),
        pytype_addr!("iterobject::TUPLE_ITER_TYPE", iterobject::TUPLE_ITER_TYPE),
        pytype_addr!("setobject::SET_ITERATOR_TYPE", setobject::SET_ITERATOR_TYPE),
        pytype_addr!("function::METHOD_TYPE", function::METHOD_TYPE),
        pytype_addr!("typedef::MEMBER_TYPE", MEMBER_TYPE),
        pytype_addr!("descriptor::PROPERTY_TYPE", descriptor::PROPERTY_TYPE),
        pytype_addr!("function::STATICMETHOD_TYPE", function::STATICMETHOD_TYPE),
        pytype_addr!(
            "function::STATICMETHOD_USER_TYPE",
            function::STATICMETHOD_USER_TYPE
        ),
        pytype_addr!(
            "instancemethod::INSTANCEMETHOD_TYPE",
            instancemethod::INSTANCEMETHOD_TYPE
        ),
        pytype_addr!("function::CLASSMETHOD_TYPE", function::CLASSMETHOD_TYPE),
        pytype_addr!(
            "function::CLASSMETHOD_USER_TYPE",
            function::CLASSMETHOD_USER_TYPE
        ),
        (
            "typedef::GETSET_DESCRIPTOR_TYPE",
            &crate::typedef::GETSET_DESCRIPTOR_TYPE as *const _ as i64,
        ),
        pytype_addr!("functional::ENUMERATE_TYPE", functional::ENUMERATE_TYPE),
        pytype_addr!("functional::REVERSED_TYPE", functional::REVERSED_TYPE),
        pytype_addr!("functional::FILTER_TYPE", functional::FILTER_TYPE),
        pytype_addr!("functional::MAP_TYPE", functional::MAP_TYPE),
        pytype_addr!("functional::ZIP_TYPE", functional::ZIP_TYPE),
        pytype_addr!(
            "operation::CALLABLE_ITERATOR_TYPE",
            operation::CALLABLE_ITERATOR_TYPE
        ),
        pytype_addr!("interp_itertools::COUNT_TYPE", interp_itertools::COUNT_TYPE),
        pytype_addr!(
            "interp_itertools::REPEAT_TYPE",
            interp_itertools::REPEAT_TYPE
        ),
        pytype_addr!(
            "interp_itertools::TAKEWHILE_TYPE",
            interp_itertools::TAKEWHILE_TYPE
        ),
        pytype_addr!(
            "interp_itertools::DROPWHILE_TYPE",
            interp_itertools::DROPWHILE_TYPE
        ),
        pytype_addr!(
            "interp_itertools::FILTERFALSE_TYPE",
            interp_itertools::FILTERFALSE_TYPE
        ),
        pytype_addr!(
            "interp_itertools::COMPRESS_TYPE",
            interp_itertools::COMPRESS_TYPE
        ),
        pytype_addr!(
            "interp_itertools::STARMAP_TYPE",
            interp_itertools::STARMAP_TYPE
        ),
        pytype_addr!(
            "interp_itertools::ACCUMULATE_TYPE",
            interp_itertools::ACCUMULATE_TYPE
        ),
        pytype_addr!(
            "interp_itertools::ZIP_LONGEST_TYPE",
            interp_itertools::ZIP_LONGEST_TYPE
        ),
        pytype_addr!(
            "interp_itertools::PAIRWISE_TYPE",
            interp_itertools::PAIRWISE_TYPE
        ),
        pytype_addr!("interp_itertools::CYCLE_TYPE", interp_itertools::CYCLE_TYPE),
        pytype_addr!("interp_itertools::CHAIN_TYPE", interp_itertools::CHAIN_TYPE),
        pytype_addr!("interp_sre::SRE_SCANNER_TYPE", interp_sre::SRE_SCANNER_TYPE),
        pytype_addr!(
            "interp_sre::SRE_TEMPLATE_TYPE",
            interp_sre::SRE_TEMPLATE_TYPE
        ),
        pytype_addr!(
            "functional::LONG_RANGE_ITER_TYPE",
            functional::LONG_RANGE_ITER_TYPE
        ),
        pytype_addr!("interp_sre::SRE_MATCH_TYPE", interp_sre::SRE_MATCH_TYPE),
        pytype_addr!("interp_sre::SRE_PATTERN_TYPE", interp_sre::SRE_PATTERN_TYPE),
        pytype_addr!(
            "_pypy_generic_alias::GENERIC_ALIAS_TYPE",
            _pypy_generic_alias::GENERIC_ALIAS_TYPE
        ),
        pytype_addr!("descriptor::SUPER_TYPE", descriptor::SUPER_TYPE),
        pytype_addr!(
            "_pypy_generic_alias::UNION_TYPE",
            _pypy_generic_alias::UNION_TYPE
        ),
        // `pyre_interpreter`-local `PyType` singletons.  The `pytype_addr!`
        // macro emits `&pyre_object::$path` and cannot reach these
        // crate-local statics, so capture their addresses directly.  The
        // keys match the front-end `["pyre_interpreter", module, NAME]`
        // global-read segments via the `static_key_matches` `::`-suffix
        // rule, so the `module::NAME` form suffices.  Each is a
        // compile-time `static … : PyType = new_pytype(…)` so the captured
        // address is the stable runtime identity.
        (
            "function::FUNCTION_TYPE",
            &crate::function::FUNCTION_TYPE as *const _ as i64,
        ),
        (
            "function::BUILTIN_FUNCTION_TYPE",
            &crate::function::BUILTIN_FUNCTION_TYPE as *const _ as i64,
        ),
        (
            "function::METHOD_DESCRIPTOR_TYPE",
            &crate::function::METHOD_DESCRIPTOR_TYPE as *const _ as i64,
        ),
        (
            "function::SLOT_WRAPPER_TYPE",
            &crate::function::SLOT_WRAPPER_TYPE as *const _ as i64,
        ),
        (
            "function::METHOD_WRAPPER_TYPE",
            &crate::function::METHOD_WRAPPER_TYPE as *const _ as i64,
        ),
        (
            "function::CLASSMETHOD_DESCRIPTOR_TYPE",
            &crate::function::CLASSMETHOD_DESCRIPTOR_TYPE as *const _ as i64,
        ),
        (
            "function::METHOD_DESCRIPTOR_TYPE",
            &crate::function::METHOD_DESCRIPTOR_TYPE as *const _ as i64,
        ),
        (
            "gateway::BUILTIN_CODE_TYPE",
            &crate::gateway::BUILTIN_CODE_TYPE as *const _ as i64,
        ),
        (
            "pycode::CODE_TYPE",
            &crate::pycode::CODE_TYPE as *const _ as i64,
        ),
        (
            "iterobject::BYTES_ITER_TYPE",
            &crate::objspace::std::iterobject::BYTES_ITER_TYPE as *const _ as i64,
        ),
        (
            "iterobject::BYTEARRAY_ITER_TYPE",
            &crate::objspace::std::iterobject::BYTEARRAY_ITER_TYPE as *const _ as i64,
        ),
        (
            "pytraceback::PYTRACEBACK_TYPE",
            &crate::pytraceback::PYTRACEBACK_TYPE as *const _ as i64,
        ),
        (
            "pyframe::FRAME_TYPE",
            &crate::pyframe::FRAME_TYPE as *const _ as i64,
        ),
        (
            "interp_buffer::PICKLEBUFFER_TYPE",
            &crate::module::__pypy__::interp_buffer::PICKLEBUFFER_TYPE as *const _ as i64,
        ),
        (
            "function::METHOD_DESCRIPTOR_TYPE",
            &crate::function::METHOD_DESCRIPTOR_TYPE as *const _ as i64,
        ),
        (
            "error::PYERROR_TYPE",
            &crate::error::PYERROR_TYPE as *const _ as i64,
        ),
        (
            "pyopcode::S_APPLICATION_EXCEPTION_TYPE",
            &crate::pyopcode::S_APPLICATION_EXCEPTION_TYPE as *const _ as i64,
        ),
    ];
    // Fold in the `#[pyre_class]` registry.  A row above names one static
    // by hand, so a `#[pyre_class]` that lands without someone adding its
    // row leaves that type's address unbound and every graph reaching it
    // walled off at translation — a drift the rows cannot prevent because
    // the macro derives the static's identifier from the struct name and
    // no source search finds it.  Deduplicated on the address, not the
    // key: the two spellings differ (`module::NAME` above, fully-qualified
    // below) and both satisfy the front-end's `static_key_matches`, so the
    // hand-written row wins for the types that already have one.
    let hand_written: std::collections::HashSet<i64> = rows.iter().map(|&(_, addr)| addr).collect();
    rows.extend(
        pyre_class_pytype_addrs()
            .into_iter()
            .filter(|(_, addr)| !hand_written.contains(addr)),
    );
    // Fold in `#[prebuilt_static]` class singletons. The macro publishes the
    // fully-qualified static path. Dedup is on the address, same rule as the
    // `#[pyre_class]` fold-in, so a hand-written or `#[pyre_class]` row for
    // the same singleton wins.
    let present: std::collections::HashSet<i64> = rows.iter().map(|&(_, addr)| addr).collect();
    majit_ir::helper_fnaddr::for_each_prebuilt_class_static(|desc| {
        let addr = desc.get() as i64;
        if !present.contains(&addr) {
            rows.push((desc.path, addr));
        }
    });
    rows
}

/// Every `#[pyre_class]` type's `PyType` address, keyed by the RUST PATH
/// OF THE TYPE rather than of the static holding it.
///
/// `#[pyre_class]` emits one address under two names: the static
/// [`pyre_class_pytype_addrs`] keys on, and the associated const
/// `impl PyreClassPyTypeOf for T { const PYTYPE = &<static> }`. A flow
/// graph reading the second carries no static path — Charon renders that
/// read `<module>::<Impl>::PYTYPE`, one spelling for every trait impl in
/// the module — so the translator resolves it through the impl's `Self`
/// type and joins on the type's own path, which is what this table
/// supplies.
///
/// A type path is injective where the rendered one is not, and that is
/// the property this key has to have: it is also the linkage symbol
/// `runtime_fnaddr_patch::patch_static_addr_constants` re-pairs across
/// the build/run boundary, where two entries sharing a name would pair
/// the wrong address rather than merely fail to lower.
pub fn pyre_class_pytype_by_struct_addrs() -> Vec<(&'static str, i64)> {
    let mut rows = Vec::new();
    pyre_object::lltype::for_each_class_descriptor(|d| {
        rows.push((d.struct_path, d.pytype_ptr as usize as i64));
    });
    rows
}

/// The `PyType` static of every `#[pyre_class]` type, keyed by the
/// fully-qualified Rust path the flowgraph names the global read with
/// (`PyreClassDescriptor::pytype_path`).
///
/// Populated on every target.  Its membership still follows the module set,
/// which a cross-target build cannot see: the list is read once in the build
/// script, compiled for the host, and once at run time, compiled for the
/// target, so a module declared behind `target_arch`, `unix` or `windows`
/// appears in the first and not the second.  A name bound at build time and
/// missing at run time keeps the build-process address baked in the constant
/// pool, because `runtime_fnaddr_patch::patch_static_addr_constants` re-pairs
/// only names present in both; `disarm_unpaired_build_addrs` writes zero over
/// such an address, which is the "no address" value every call site already
/// declines.
pub fn pyre_class_pytype_addrs() -> Vec<(&'static str, i64)> {
    let mut rows = Vec::new();
    pyre_object::lltype::for_each_class_descriptor(|d| {
        rows.push((d.pytype_path, d.pytype_ptr as usize as i64));
    });
    rows
}

/// The `TypeIdCell` static of every `#[pyre_class]` type, keyed by the
/// fully-qualified Rust path the flowgraph names the global read with
/// (`PyreClassDescriptor::gc_type_id_path`).
///
/// Concatenated into [`jit_static_ref_addrs`]: the cell is a prebuilt
/// instance (`flowcontext.py` `FlowContext.find_global` → `const(value)`,
/// `bookkeeper.py` `immutablevalue`), and the row is its address so a
/// subsequent `TypeIdCell::get` is a field load, not a baked
/// `TypeIdCell::UNASSIGNED`.
pub fn pyre_class_typeidcell_addrs() -> Vec<(&'static str, i64)> {
    let mut rows = Vec::new();
    pyre_object::lltype::for_each_class_descriptor(|d| {
        rows.push((d.gc_type_id_path, d.gc_type_id as *const _ as i64));
    });
    rows
}

/// Build-time addresses of the prebuilt dict-strategy singletons pyre
/// source references as opaque ref constants.  Same translation-boundary
/// contract as [`jit_static_pytype_addrs`]; the front-end records these
/// under `ValueType::Ref(None)`.  Also concatenates every `#[pyre_class]`
/// TypeIdCell address ([`pyre_class_typeidcell_addrs`]) so a Global place
/// of the cell is `ConstRefAddr` of the prebuilt.
pub fn jit_static_ref_addrs() -> Vec<(&'static str, i64)> {
    // A zero-sized set-strategy static (`EMPTY_SET_STRATEGY`, ...) is the
    // Rust spelling of `space.fromcache(StrategyCls)`, the receiver of every
    // method called on it. That object is the prebuilt GC instance its
    // `*_REF` holder names, so the row is the holder's address. The ZST's
    // own address has no GC header and only byte alignment; as a Ref
    // constant it would reach `IncrementalMiniMarkGC.visit`.
    macro_rules! fromcache_addr {
        ($key:literal, $module:ident :: $holder:ident) => {
            ($key, pyre_object::$module::$holder() as *const _ as i64)
        };
    }
    let mut v = vec![
        // `space.fromcache(StrategyCls)`: the class instance a
        // `W_DictObject.dstrategy` stores and `StrategyCls::cached()` reads.
        // The registered address is the GC object, not the `OnceLock` that
        // holds it (`define_prebuilt_dict_strategy!`). ClassDictStrategy's
        // row is the PREBUILT space's fromcache holder
        // (`typeobject.py W_TypeObject.getdict`, `classdict.py
        // ClassDictStrategy`); `Cache.getorbuild` specialize:memo folds
        // `space.fromcache(X)` for that space to this constant.
        (
            "dictmultiobject::OBJECT_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::object_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "dictmultiobject::EMPTY_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::empty_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "dictmultiobject::EMPTY_KWARGS_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::empty_kwargs_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "dictmultiobject::BYTES_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::bytes_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "dictmultiobject::UNICODE_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::unicode_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "dictmultiobject::INT_DICT_STRATEGY_REF",
            pyre_object::dictmultiobject::int_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "identitydict::IDENTITY_DICT_STRATEGY_REF",
            pyre_object::identitydict::identity_dict_strategy_ref() as *const _ as i64,
        ),
        (
            "kwargsdict::KWARGS_DICT_STRATEGY_REF",
            pyre_object::kwargsdict::kwargs_dict_strategy_ref() as *const _ as i64,
        ),
        // ZST strategy implementations (`space.fromcache(StrategyCls)`).
        // `W_SetObject.strategy` stores the holder below; methods are
        // called on these unit-struct statics
        // (`EmptySetStrategy.get_empty_storage` / `switch_empty_to`).
        fromcache_addr!(
            "setobject::OBJECT_SET_STRATEGY",
            setobject::object_set_strategy_ref
        ),
        fromcache_addr!(
            "setobject::EMPTY_SET_STRATEGY",
            setobject::empty_set_strategy_ref
        ),
        fromcache_addr!(
            "setobject::INTEGER_SET_STRATEGY",
            setobject::integer_set_strategy_ref
        ),
        fromcache_addr!(
            "setobject::BYTES_SET_STRATEGY",
            setobject::bytes_set_strategy_ref
        ),
        fromcache_addr!(
            "setobject::ASCII_SET_STRATEGY",
            setobject::ascii_set_strategy_ref
        ),
        fromcache_addr!(
            "setobject::IDENTITY_SET_STRATEGY",
            setobject::identity_set_strategy_ref
        ),
        // `W_SetObject.strategy` holds the holder the same way; `w_set_new`
        // stores `EmptySetStrategy`'s.
        (
            "setobject::OBJECT_SET_STRATEGY_REF",
            pyre_object::setobject::object_set_strategy_ref() as *const _ as i64,
        ),
        (
            "setobject::EMPTY_SET_STRATEGY_REF",
            pyre_object::setobject::empty_set_strategy_ref() as *const _ as i64,
        ),
        (
            "setobject::INTEGER_SET_STRATEGY_REF",
            pyre_object::setobject::integer_set_strategy_ref() as *const _ as i64,
        ),
        (
            "setobject::BYTES_SET_STRATEGY_REF",
            pyre_object::setobject::bytes_set_strategy_ref() as *const _ as i64,
        ),
        (
            "setobject::ASCII_SET_STRATEGY_REF",
            pyre_object::setobject::ascii_set_strategy_ref() as *const _ as i64,
        ),
        (
            "setobject::IDENTITY_SET_STRATEGY_REF",
            pyre_object::setobject::identity_set_strategy_ref() as *const _ as i64,
        ),
        (
            "objspace::std::mapdict::MAP_DICT_STRATEGY_REF",
            crate::objspace::std::mapdict::map_dict_strategy_ref() as *const _ as i64,
        ),
        // `mapdict.py` shared `DictTerminator` (`cache.py Cache.getorbuild`).
        // The Global is a `OnceLock`; the refs row is the initialized
        // `TerminatorForDicts` payload / `get_or_init` return
        // (`bookkeeper.py immutablevalue` of that object).
        (
            "objspace::std::mapdict::TERMINATOR_FOR_DICTS",
            crate::objspace::std::mapdict::terminator_for_dicts_payload_addr(),
        ),
        // `nestedscope.py` `DUMMY_FAMILY` (`cache.py Cache.getorbuild`).
        // The Global is a `OnceLock<usize>`; the refs row is the
        // initialized `CellFamily` payload address / `get_or_init`
        // return (`bookkeeper.py immutablevalue` of that object).
        (
            "nestedscope::dummy_family::DUMMY_FAMILY",
            pyre_object::nestedscope::dummy_family_payload_addr(),
        ),
        (
            "objspace::std::classdict::CLASS_DICT_STRATEGY_REF",
            crate::objspace::std::classdict::class_dict_strategy_ref() as *const _ as i64,
        ),
        // Prebuilt object singletons (`None` / `NotImplemented` /
        // `Ellipsis` / `True` / `False`).  The accessors `w_none`,
        // `w_ellipsis`, `w_not_implemented`, `w_bool_from` read these
        // statics as a bare same-file `LOAD_GLOBAL` and return their
        // address; supplying the captured address lets the front-end
        // `Expr::Path` same-file fold emit `ConstRefAddr` with the real
        // runtime identity instead of a cross-block body-`Input`.  The
        // statics are private (callers route through the accessors), so
        // the address is captured through the accessor rather than the
        // `&pyre_object::X` path form.
        (
            "noneobject::NONE_SINGLETON",
            pyre_object::w_none() as usize as i64,
        ),
        (
            "special::NOT_IMPLEMENTED_SINGLETON",
            pyre_object::w_not_implemented() as usize as i64,
        ),
        (
            "special::ELLIPSIS_SINGLETON",
            pyre_object::w_ellipsis() as usize as i64,
        ),
        (
            "boolobject::TRUE_SINGLETON",
            pyre_object::w_bool_from(true) as usize as i64,
        ),
        (
            "boolobject::FALSE_SINGLETON",
            pyre_object::w_bool_from(false) as usize as i64,
        ),
        // `W_UnicodeObject.EMPTY`.
        (
            "unicodeobject::EMPTY_SINGLETON",
            pyre_object::unicodeobject::w_str_empty() as usize as i64,
        ),
        // `rlist.py _ll_prebuilt_empty_array`: the empty `items` block, read
        // through `ll_prebuilt_empty_items_block` the way the singletons
        // above are read through their accessors.
        (
            "object_array::PREBUILT_EMPTY_ITEMS_BLOCK",
            pyre_object::object_array::ll_prebuilt_empty_items_block() as usize as i64,
        ),
        (
            "object_array::PREBUILT_EMPTY_INT_ITEMS_BLOCK",
            pyre_object::object_array::ll_prebuilt_empty_int_items_block() as usize as i64,
        ),
        (
            "object_array::PREBUILT_EMPTY_FLOAT_ITEMS_BLOCK",
            pyre_object::object_array::ll_prebuilt_empty_float_items_block() as usize as i64,
        ),
        (
            "object_array::PREBUILT_EMPTY_OBJECT_ARRAY",
            pyre_object::object_array::prebuilt_empty_object_array() as usize as i64,
        ),
        (
            "type_methods::DICT_INIT_DEFAULTS",
            crate::type_methods::dict_init_defaults() as usize as i64,
        ),
        (
            "typedef::SET_INIT_DEFAULTS",
            crate::typedef::set_init_defaults() as usize as i64,
        ),
        (
            "typedef::COUNT_INIT_DEFAULTS",
            crate::typedef::count_init_defaults() as usize as i64,
        ),
        (
            "typedef::REPEAT_INIT_DEFAULTS",
            crate::typedef::repeat_init_defaults() as usize as i64,
        ),
        (
            "typedef::PERMUTATIONS_INIT_DEFAULTS",
            crate::typedef::permutations_init_defaults() as usize as i64,
        ),
        (
            "typedef::GROUPBY_INIT_DEFAULTS",
            crate::typedef::groupby_init_defaults() as usize as i64,
        ),
        // `rstr.py emptystrfun`, read through its accessor the same way.
        (
            "lowlevel_string::PREBUILT_EMPTY_STR",
            pyre_object::lowlevel_string::emptystrfun() as usize as i64,
        ),
        // Process-wide StdObjSpace prebuilt (`baseobjspace.py` space).
        (
            "baseobjspace::OBJECT_SPACE",
            &crate::baseobjspace::OBJECT_SPACE as *const _ as i64,
        ),
        // Process-wide layout owner for header quasi-immuts
        // (`notify_w_class_mutated_then` / `rclass.py` space-owned
        // watcher set). The Global is the prebuilt; a translated field
        // load must not fold the initializer.
        (
            "pyobject::OBJECT_LAYOUT",
            pyre_object::object_layout_static_addr() as i64,
        ),
        // Address of the process-wide stack-check cache.  The Atomic
        // fields are written after startup; this row is the static's
        // identity so a translated field load is a memory access
        // through a constant pointer, not a baked initial value.
        (
            "stack_check::PYRE_STACKTOOBIG",
            &crate::stack_check::PYRE_STACKTOOBIG as *const _ as i64,
        ),
        // Process-global `FnPtrCell` alloc hooks. `try_gc_alloc_stable`
        // reads `GC_ALLOC_STABLE_HOOK.get()`; without this row the Global
        // place becomes a nullary Call on the static's path and the
        // caller's lift dies as `not registered in CallRegistry`.
        (
            "gc_hook::GC_ALLOC_HOOK",
            pyre_object::gc_hook::gc_alloc_hook_static_addr() as i64,
        ),
        (
            "gc_hook::GC_ALLOC_STABLE_HOOK",
            pyre_object::gc_hook::gc_alloc_stable_hook_static_addr() as i64,
        ),
        // `gil.py` `GILThreadLocals.gil_ready` and `gil_disabled`. `static mut`, so the
        // address is the live cell: a translated field load must not
        // fold the initializer. `&raw const` — a shared reference to
        // `static mut` is rejected.
        (
            "gil_ready::GIL_READY_STATE",
            &raw const pyre_object::gil_ready::GIL_READY_STATE as *const _ as i64,
        ),
        // `rsiphash.py seed`: a prebuilt 16-byte secret. The Global is a
        // `OnceLock`; the refs row is the initialized `[u8; 16]`
        // `hash_secret` / `get_or_init` return (`bookkeeper.py
        // immutablevalue` of that object). Payload kind.
        (
            "builtins::HASH_SECRET",
            crate::builtins::hash_secret() as *const [u8; 16] as i64,
        ),
        // MemoTable receiver: the cell's own address (Identity kind).
        (
            "builtins::DEFAULT_ENCODING",
            &crate::builtins::DEFAULT_ENCODING as *const _ as i64,
        ),
        // `rbigint.py` `class LimitHolder` / `HOLDER = LimitHolder()`.
        // Module global is a prebuilt constant (`flowcontext.py`
        // `find_global`, `bookkeeper.py` `immutablevalue`). Without this
        // row the Global place becomes a nullary Call on the static's
        // path and `parse_digit_string` dies as not registered in
        // CallRegistry.
        (
            "rbigint::HOLDER",
            &majit_rlib::rbigint::HOLDER as *const _ as i64,
        ),
        // `rbigint.py` `NULLRBIGINT` / `ONERBIGINT` /
        // `ONENEGATIVERBIGINT` / `FIVERBIGINT` (`Bookkeeper.immutablevalue`).
        // Each Global is a `OnceLock<usize>`; the refs row is the immortal
        // GC payload address / `get_or_init` return, matching
        // `OBJECT_DICT_STRATEGY_REF`.
        (
            "rbigint::NULLRBIGINT",
            majit_rlib::rbigint::nullrbigint_payload() as i64,
        ),
        (
            "rbigint::ONERBIGINT",
            majit_rlib::rbigint::onerbigint_payload() as i64,
        ),
        (
            "rbigint::ONENEGATIVERBIGINT",
            majit_rlib::rbigint::onenegativerbigint_payload() as i64,
        ),
        (
            "rbigint::FIVERBIGINT",
            majit_rlib::rbigint::fiverbigint_payload() as i64,
        ),
    ];
    // PREBUILT `space.fromcache(K)` instances (`cache.py Cache.getorbuild`
    // `specialize:memo`, `bookkeeper.py Bookkeeper.immutablevalue`).
    // Names are the crate-stripped key type paths; holder rows stay.
    let space = crate::baseobjspace::object_space();
    // FrozenDesc getattr may make an interior prebuilt field a constant.
    // RPython retains the prebuilt graph in one process; our serialized
    // JitCodes must relocate each such address, including SpaceAttr slots.
    v.push((
        "baseobjspace::OBJECT_SPACE::fromcache",
        space.fromcache_cache_addr(),
    ));
    v.extend(space.immortal_ptr_fields());
    for cls in crate::baseobjspace::SpaceCacheClass::ALL {
        let inst = space.fromcache(cls);
        v.push((cls.jit_ref_name(), inst.live_addr()));
        v.extend(inst.immortal_ptr_fields());
    }
    v.extend(jit_static_fnptrcell_addrs());
    pyre_object::lltype::for_each_fnptr_field_constant(|path, addr| {
        v.push((path, addr as i64));
        if let Some((_crate_seg, rest)) = path.split_once("::") {
            v.push((rest, addr as i64));
        }
    });
    // rpython/rlib/special_value.py build_table: these module globals
    // are immutable. Relocate the raw array bases in the target process.
    macro_rules! special_tables {
        ($($name:ident),+ $(,)?) => {
            $(v.push((concat!("special_value::", stringify!($name)),
                std::ptr::addr_of!(majit_rlib::special_value::$name) as i64));)+
        };
    }
    special_tables!(
        acos_special_values,
        acosh_special_values,
        asinh_special_values,
        atanh_special_values,
        log_special_values,
        sqrt_special_values,
        exp_special_values,
        cosh_special_values,
        sinh_special_values,
        tanh_special_values,
        rect_special_values,
    );
    v.extend(pyre_class_typeidcell_addrs());
    v.extend(crate::module::_weakref::interp__weakref::type_cell_addrs());
    if let Some(hooks) = crate::importing::optional_module_hooks() {
        (hooks.publish_static_ref_addrs)(&mut v);
    }
    v
}

/// One constant argument of a `specialize:memo` MemoTable row
/// (`specialize.py` `MemoTable(funcdesc, args, value)`). Encoder
/// spellings are injective across kinds: `s<len>:<str>`, `i<decimal>`,
/// `b0`/`b1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemoArg {
    Str(&'static str),
    Int(i128),
    Bool(bool),
}

/// Refs keys whose row value is the object's own address (Identity).
/// Every other `jit_static_ref_addrs` row is Payload.
pub fn jit_static_identity_ref_keys() -> &'static [&'static str] {
    &[
        "builtins::DEFAULT_ENCODING",
        "module::_weakref::interp__weakref::WEAKREF_TYPE",
        "module::_weakref::interp__weakref::PROXY_TYPE",
        "module::_weakref::interp__weakref::CALLABLE_PROXY_TYPE",
        "module::zlib::COMPRESS_RUNTIME_TYPE",
        "module::zlib::DECOMPRESS_RUNTIME_TYPE",
        "module::zlib::ZDECOMPRESS_RUNTIME_TYPE",
    ]
}

/// Harvested `specialize:memo` hint key of [`crate::warn::PrebuiltText::get`].
pub const PREBUILT_TEXT_GET_CALLEE: &str = "warn::PrebuiltText::get";

/// Pairing/intern name of a MemoTable row:
/// `c<len>:<callee>|{receiver}({args})`. Callee is length-prefixed so a
/// path that contains `|` cannot collide. Each `MemoArg::Str(s)` is
/// `s<byte length>:<s>`; `Int(n)` is `i{n}`; `Bool` is `b0`/`b1`. An
/// empty args tuple is `c<len>:<callee>|{receiver}()`.
pub fn encode_memo_row_name(callee: &str, key: &str, args: &[MemoArg]) -> String {
    let mut out = String::with_capacity(callee.len() + key.len() + 16);
    out.push('c');
    out.push_str(&callee.len().to_string());
    out.push(':');
    out.push_str(callee);
    out.push('|');
    out.push_str(key);
    out.push('(');
    for (i, arg) in args.iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        match arg {
            MemoArg::Str(s) => {
                out.push('s');
                out.push_str(&s.len().to_string());
                out.push(':');
                out.push_str(s);
            }
            MemoArg::Int(n) => {
                out.push('i');
                out.push_str(&n.to_string());
            }
            MemoArg::Bool(true) => out.push_str("b1"),
            MemoArg::Bool(false) => out.push_str("b0"),
        }
    }
    out.push(')');
    out
}

fn memo_static_addr(
    callee: &'static str,
    key: &'static str,
    args: Vec<MemoArg>,
    result: i64,
) -> (&'static str, &'static str, Vec<MemoArg>, i64, String) {
    let name = encode_memo_row_name(callee, key, &args);
    (callee, key, args, result, name)
}

/// Precomputed `MemoTable` rows: `(callee hint key, receiver static
/// key, constant key arguments, result address, encoded pairing name)`.
/// The translator keys the `specialize:memo` fold on
/// `(callee, receiver, args)` (`specialize.py` `memo` / `all_values`).
/// The encoded name is the build→runtime pairing key.
pub fn jit_static_memo_addrs() -> Vec<(&'static str, &'static str, Vec<MemoArg>, i64, String)> {
    vec![memo_static_addr(
        PREBUILT_TEXT_GET_CALLEE,
        "builtins::DEFAULT_ENCODING",
        vec![MemoArg::Str(crate::builtins::DEFAULT_ENCODING_TEXT)],
        crate::builtins::DEFAULT_ENCODING.get(crate::builtins::DEFAULT_ENCODING_TEXT) as i64,
    )]
}

/// Addresses of every `global_hook!` [`majit_gc::hook_cell::FnPtrCell`]
/// static and every `oncelock_fn_static!` `OnceLock<fn>` static, captured
/// in the defining crate. The front keys the emit by the GlobalDecl's
/// type, not by a name list.
pub fn jit_static_fnptrcell_addrs() -> Vec<(&'static str, i64)> {
    let mut v = Vec::new();
    majit_ir::helper_fnaddr::for_each_fnptrcell_static(|desc| {
        v.push((desc.path, desc.get() as i64));
    });
    v
}

/// Build-time *values* of the immutable size constants pyre source reads
/// through the flowgraph as opaque `LOAD_GLOBAL` constants.  Unlike the
/// `refs`/`pytypes` siblings (which carry a static's *address*), these are
/// compile-time `const`s whose initializer is a `size_of::<T>()` the
/// front-end cannot evaluate (Charon leaves the target-dependent layout
/// symbolic).  The value is identical at the codewriter call site, so the
/// front-end bakes it directly as a `ConstInt` instead of minting an
/// accessor call no registry can resolve.
///
/// Resolved in the same build-script process the translator runs in, so
/// the captured size matches a direct `size_of::<T>()` at the call site
/// (the JIT is native — host target == runtime target).  Keys are the
/// crate-stripped `module::NAME` spelling `front::mir::static_int_value_op`
/// matches against the `FunctionPath` segments.
pub fn jit_static_int_values() -> Vec<(&'static str, i64)> {
    vec![
        (
            "function::FUNCTION_OBJECT_SIZE",
            crate::function::FUNCTION_OBJECT_SIZE as i64,
        ),
        (
            "pyframe::GC_HEADER_SIZE",
            crate::pyframe::GC_HEADER_SIZE as i64,
        ),
        (
            "dictmultiobject::W_DICT_OBJECT_SIZE",
            pyre_object::dictmultiobject::W_DICT_OBJECT_SIZE as i64,
        ),
        (
            "dictmultiobject::OBJECT_DICT_STORAGE_SIZE",
            pyre_object::dictmultiobject::OBJECT_DICT_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::INT_DICT_STORAGE_SIZE",
            pyre_object::dictmultiobject::INT_DICT_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::BYTES_DICT_STORAGE_SIZE",
            pyre_object::dictmultiobject::BYTES_DICT_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::UNICODE_DICT_STORAGE_SIZE",
            pyre_object::dictmultiobject::UNICODE_DICT_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::IDENTITY_MEMO_STORAGE_SIZE",
            pyre_object::dictmultiobject::IDENTITY_MEMO_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::UNICODE_MEMO_STORAGE_SIZE",
            pyre_object::dictmultiobject::UNICODE_MEMO_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::BYTES_MEMO_STORAGE_SIZE",
            pyre_object::dictmultiobject::BYTES_MEMO_STORAGE_SIZE as i64,
        ),
        (
            "identitydict::IDENTITY_DICT_STORAGE_SIZE",
            pyre_object::identitydict::IDENTITY_DICT_STORAGE_SIZE as i64,
        ),
        (
            "celldict::MODULE_DICT_STORAGE_SIZE",
            pyre_object::celldict::MODULE_DICT_STORAGE_SIZE as i64,
        ),
        (
            "dictmultiobject::OBJECT_DICT_STORAGE_ALIGN",
            pyre_object::dictmultiobject::OBJECT_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::INT_DICT_STORAGE_ALIGN",
            pyre_object::dictmultiobject::INT_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::BYTES_DICT_STORAGE_ALIGN",
            pyre_object::dictmultiobject::BYTES_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::UNICODE_DICT_STORAGE_ALIGN",
            pyre_object::dictmultiobject::UNICODE_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::IDENTITY_MEMO_STORAGE_ALIGN",
            pyre_object::dictmultiobject::IDENTITY_MEMO_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::UNICODE_MEMO_STORAGE_ALIGN",
            pyre_object::dictmultiobject::UNICODE_MEMO_STORAGE_ALIGN as i64,
        ),
        (
            "dictmultiobject::BYTES_MEMO_STORAGE_ALIGN",
            pyre_object::dictmultiobject::BYTES_MEMO_STORAGE_ALIGN as i64,
        ),
        (
            "identitydict::IDENTITY_DICT_STORAGE_ALIGN",
            pyre_object::identitydict::IDENTITY_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "celldict::MODULE_DICT_STORAGE_ALIGN",
            pyre_object::celldict::MODULE_DICT_STORAGE_ALIGN as i64,
        ),
        (
            "specialisedtupleobject::SPECIALISED_TUPLE_II_OBJECT_SIZE",
            pyre_object::specialisedtupleobject::SPECIALISED_TUPLE_II_OBJECT_SIZE as i64,
        ),
        (
            "specialisedtupleobject::SPECIALISED_TUPLE_FF_OBJECT_SIZE",
            pyre_object::specialisedtupleobject::SPECIALISED_TUPLE_FF_OBJECT_SIZE as i64,
        ),
        (
            "specialisedtupleobject::SPECIALISED_TUPLE_OO_OBJECT_SIZE",
            pyre_object::specialisedtupleobject::SPECIALISED_TUPLE_OO_OBJECT_SIZE as i64,
        ),
        (
            "objectobject::W_OBJECT_OBJECT_SIZE",
            pyre_object::objectobject::W_OBJECT_OBJECT_SIZE as i64,
        ),
        // `pub const CAN_BE_TAGGED: bool` (tagged-int enablement, currently
        // `true`); Charon emits the read as an opaque global rather than
        // folding it, so bake the build-time value (`true as i64` == 1).
        (
            "tagged_int::CAN_BE_TAGGED",
            pyre_object::tagged_int::CAN_BE_TAGGED as i64,
        ),
        // `i64::MAX` reached as `core::num::<Impl>::MAX` in `getindex_w`'s
        // overflow clamp. Charon leaves the associated const as a global
        // accessor path, so bake the native signed max value.
        ("core::num::<Impl>::MAX", i64::MAX),
        // `compares_by_identity_status` tri-state markers, read as opaque
        // global accessor paths in `mutated` / the `__eq__`/`__hash__`
        // fast paths. Bake the build-time `u8` values.
        (
            "typeobject::COMPARES_BY_IDENTITY_UNKNOWN",
            pyre_object::typeobject::COMPARES_BY_IDENTITY_UNKNOWN as i64,
        ),
        (
            "typeobject::COMPARES_BY_IDENTITY_YES",
            pyre_object::typeobject::COMPARES_BY_IDENTITY_YES as i64,
        ),
        (
            "typeobject::COMPARES_BY_IDENTITY_NO",
            pyre_object::typeobject::COMPARES_BY_IDENTITY_NO as i64,
        ),
        // Eval-breaker word bit masks read by the dispatch-loop poll in
        // `executioncontext.rs`. Cross-crate `pub const usize` reads reach
        // the front-end as opaque `Foreign` globals, so bake the build-time
        // bit values.
        (
            "eval_breaker_word::EB_ASYNC",
            majit_ir::eval_breaker_word::EB_ASYNC as i64,
        ),
        (
            "eval_breaker_word::EB_STW",
            majit_ir::eval_breaker_word::EB_STW as i64,
        ),
        (
            "eval_breaker_word::EB_FINALIZING",
            majit_ir::eval_breaker_word::EB_FINALIZING as i64,
        ),
        (
            "eval_breaker_word::EB_GC_INTERP",
            majit_ir::eval_breaker_word::EB_GC_INTERP as i64,
        ),
        (
            "eval_breaker_word::EB_GC",
            majit_ir::eval_breaker_word::EB_GC as i64,
        ),
        (
            "eval_breaker_word::EB_MEMORY_ERROR",
            majit_ir::eval_breaker_word::EB_MEMORY_ERROR as i64,
        ),
        (
            "eval_breaker_word::JIT_BREAKER_MASK",
            majit_ir::eval_breaker_word::JIT_BREAKER_MASK as i64,
        ),
        // Tick-counter decrement step read on the same poll path.
        (
            "executioncontext::TICK_COUNTER_STEP",
            crate::executioncontext::TICK_COUNTER_STEP as i64,
        ),
    ]
}

/// Which published paths share an address without naming one item.
///
/// Only the linked wasm32 module and the tests ask, so a native build and the
/// host LLBC do not carry it.
#[cfg(any(test, target_arch = "wasm32"))]
mod fnaddr_alias {
    /// `(crate, libc symbol)` for an `llexternal` funcptr path.
    ///
    /// The registered leaf is `__rffi_fp_<binding>` or `ccall_<binding>`.
    /// A binding is either the libc symbol (`dup`) or `c_` plus that
    /// symbol (`c_dup`). `__rffi_fp_*` is the funcptr spelling; `ccall_*`
    /// is the descr-word adapter (`CallDescr.create_call_stub`) for the
    /// same `extern "C"` symbol. `rposix`, `rmmap`, and `_rsocket_rffi`
    /// therefore publish one address for `dup`.
    fn rffi_extern_symbol(path: &str) -> Option<(&str, &str)> {
        let (crate_seg, rest) = path.split_once("::")?;
        let leaf = rest.rsplit_once("::").map(|(_, leaf)| leaf).unwrap_or(rest);
        let mut name = leaf
            .strip_prefix("__rffi_fp_")
            .or_else(|| leaf.strip_prefix("ccall_"))?;
        if let Some(stripped) = name.strip_prefix("c_") {
            name = stripped;
        }
        if name.is_empty() {
            return None;
        }
        Some((crate_seg, name))
    }

    /// `elidable_promote` renames the body to `_orig_<name>_unlikely_name`
    /// and publishes that spelling on the same trampoline as `<name>`
    /// (`rlib/jit.py` `_orig_func_unlikely_name`).
    fn elidable_body_spelling(path: &str) -> std::borrow::Cow<'_, str> {
        let Some((parent, leaf)) = path.rsplit_once("::") else {
            return std::borrow::Cow::Borrowed(path);
        };
        let Some(rest) = leaf.strip_prefix("_orig_") else {
            return std::borrow::Cow::Borrowed(path);
        };
        let Some(name) = rest.strip_suffix("_unlikely_name") else {
            return std::borrow::Cow::Borrowed(path);
        };
        if name.is_empty() {
            return std::borrow::Cow::Borrowed(path);
        }
        std::borrow::Cow::Owned(format!("{parent}::{name}"))
    }

    /// `look_inside_iff` publishes both `<name>` and `<name>_trampoline`
    /// on the residual wrapper (`rlib/jit.py` `trampoline.__name__ =
    /// func.__name__ + "_trampoline"`). Same parent, same item.
    fn look_inside_iff_trampoline_spelling(path: &str) -> std::borrow::Cow<'_, str> {
        let Some((parent, leaf)) = path.rsplit_once("::") else {
            return std::borrow::Cow::Borrowed(path);
        };
        let Some(name) = leaf.strip_suffix("_trampoline") else {
            return std::borrow::Cow::Borrowed(path);
        };
        if name.is_empty() {
            return std::borrow::Cow::Borrowed(path);
        }
        std::borrow::Cow::Owned(format!("{parent}::{name}"))
    }

    /// Crate-root glob re-exports in `lib.rs`: a top-level `pub use <module>::*;`
    /// after trimming whitespace and dropping comments. `gateway::{...}` and
    /// `majit_rlib::…` are not globs of a first-level module.
    pub(super) fn crate_root_glob_reexport_modules() -> Vec<&'static str> {
        const LIB: &str = include_str!("lib.rs");
        let mut modules = Vec::new();
        let mut block_depth = 0usize;
        for line in LIB.lines() {
            let mut code = String::new();
            let bytes = line.as_bytes();
            let mut i = 0;
            while i < bytes.len() {
                if block_depth > 0 {
                    if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                        block_depth += 1;
                        i += 2;
                    } else if i + 1 < bytes.len() && bytes[i] == b'*' && bytes[i + 1] == b'/' {
                        block_depth -= 1;
                        i += 2;
                    } else {
                        i += 1;
                    }
                    continue;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'/' {
                    break;
                }
                if i + 1 < bytes.len() && bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    block_depth += 1;
                    i += 2;
                    continue;
                }
                code.push(bytes[i] as char);
                i += 1;
            }
            let code = code.trim();
            let Some(name) = code.strip_prefix("pub use ") else {
                continue;
            };
            let Some(name) = name.strip_suffix("::*;") else {
                continue;
            };
            if name.is_empty()
                || name.contains("::")
                || !name.starts_with(|c: char| c == '_' || c.is_ascii_alphabetic())
                || !name.chars().all(|c| c == '_' || c.is_ascii_alphanumeric())
            {
                continue;
            }
            let Some(pos) = line.find(name) else {
                continue;
            };
            modules.push(&line[pos..pos + name.len()]);
        }
        modules
    }

    fn pyre_interpreter_crate_root_glob_reexport(module: &str) -> bool {
        crate_root_glob_reexport_modules().contains(&module)
    }

    /// Whether two registered paths are two spellings of one item, which is
    /// the only legitimate reason for them to share an address.
    pub(super) fn are_alias_spellings(a: &str, b: &str) -> bool {
        let a_elidable = elidable_body_spelling(a);
        let b_elidable = elidable_body_spelling(b);
        let a_norm = look_inside_iff_trampoline_spelling(a_elidable.as_ref());
        let b_norm = look_inside_iff_trampoline_spelling(b_elidable.as_ref());
        let a = a_norm.as_ref();
        let b = b_norm.as_ref();
        if let (Some((crate_a, sym_a)), Some((crate_b, sym_b))) =
            (rffi_extern_symbol(a), rffi_extern_symbol(b))
        {
            if crate_a == crate_b && sym_a == sym_b {
                return true;
            }
        }
        /// One path is the other with more leading segments, on a `::`
        /// boundary — the shape a registry entry recorded with its crate
        /// segment has against the same entry recorded without one.
        fn extends(a: &str, b: &str) -> bool {
            let (short, long) = if a.len() > b.len() { (b, a) } else { (a, b) };
            long == short
                || long
                    .strip_suffix(short)
                    .is_some_and(|prefix| prefix.ends_with("::"))
        }
        /// One path is the other with a single interior segment removed —
        /// the shape an inner module's own path has against the re-export
        /// from the module that publishes it.  A one-segment deletion cannot
        /// relate two paths of equal length, so a substitution like
        /// `module::a::f` against `module::b::f` stays two functions.
        fn drops_one_segment(a: &str, b: &str) -> bool {
            // A path with a segment removed is strictly shorter in bytes, so
            // byte length orders the pair the same way segment count does.
            let (short, long) = if a.len() > b.len() { (b, a) } else { (a, b) };
            let short: Vec<&str> = short.split("::").collect();
            let long: Vec<&str> = long.split("::").collect();
            if long.len() != short.len() + 1 {
                return false;
            }
            (0..long.len()).any(|i| {
                let mut without = long.clone();
                without.remove(i);
                without == short
            })
        }
        fn split_head(path: &str) -> Option<(&str, &str)> {
            path.split_once("::")
        }
        /// The word-ABI wrapper published next to the source path it
        /// residualizes — `…::jit_bigint_div` and `…::bigint_div` share
        /// one address because the registry binds both to the wrapper.
        fn jit_wrapper_leaf(a: &str, b: &str) -> bool {
            let Some((parent_a, leaf_a)) = a.rsplit_once("::") else {
                return false;
            };
            let Some((parent_b, leaf_b)) = b.rsplit_once("::") else {
                return false;
            };
            parent_a == parent_b
                && (leaf_a
                    .strip_prefix("jit_")
                    .is_some_and(|rest| rest == leaf_b)
                    || leaf_b
                        .strip_prefix("jit_")
                        .is_some_and(|rest| rest == leaf_a))
        }
        /// Two instantiations of one generic item (`<path>__inst_<type args>`).
        /// Instantiations whose bodies do not depend on the differing type
        /// argument compile to identical code, and the compiler's function
        /// merging gives them one address — `ll_dict_hash_of` never reads `V`.
        fn instantiations_of_one_generic(a: &str, b: &str) -> bool {
            match (a.split_once("__inst_"), b.split_once("__inst_")) {
                (Some((generic_a, _)), Some((generic_b, _))) => generic_a == generic_b,
                _ => false,
            }
        }
        // A crate-root re-export (`pyre_interpreter::PyFrame::clear_references`)
        // beside the crate-stripped defining module (`pyframe::PyFrame::
        // clear_references`) shares a tail after different first segments.
        // `getfunctionptr` ties a pointer to one graph, so the pair is an
        // alias only when that crate-root path is a re-export of the same
        // item: `lib.rs` glob-`pub use`s the defining module. An unrelated
        // `{head}::{tail}` next to `pyre_interpreter::{tail}` is a second
        // function; a deny-list of other crate names would still accept
        // `other::x::f`.
        fn crate_root_and_defining_module(a: &str, b: &str) -> bool {
            let Some((head_a, rest_a)) = split_head(a) else {
                return false;
            };
            let Some((head_b, rest_b)) = split_head(b) else {
                return false;
            };
            if rest_a != rest_b {
                return false;
            }
            let module_head = if head_a == "pyre_interpreter" {
                head_b
            } else if head_b == "pyre_interpreter" {
                head_a
            } else {
                return false;
            };
            module_head != "pyre_interpreter"
                && pyre_interpreter_crate_root_glob_reexport(module_head)
        }
        /// A builtin module lives in one of the two crates that together mirror
        /// `pypy/module/` (`module/pypyjit/policy.rs` `PYPY_MODULE_ROOTS`), so a
        /// path below both roots names one item: the spelling a module that
        /// moved to `pyre-module` is still published under beside its own.
        fn one_builtin_module_under_both_roots(a: &str, b: &str) -> bool {
            fn below_root(path: &str) -> Option<&str> {
                path.strip_prefix("pyre_interpreter::module::")
                    .or_else(|| path.strip_prefix("pyre_module::module::"))
            }
            matches!((below_root(a), below_root(b)), (Some(a), Some(b)) if a == b)
        }
        if extends(a, b)
            || one_builtin_module_under_both_roots(a, b)
            || drops_one_segment(a, b)
            || jit_wrapper_leaf(a, b)
            || crate_root_and_defining_module(a, b)
            || instantiations_of_one_generic(a, b)
        {
            return true;
        }
        match (split_head(a), split_head(b)) {
            (Some((head_a, rest_a)), Some((head_b, rest_b))) => {
                head_a == head_b && extends(rest_a, rest_b)
            }
            _ => false,
        }
    }

    /// True when `a` and `b` are the `{crate}::{leaf}` short alias and the
    /// crate-stripped `{rest}` emitted for one `HELPER_FNADDR` row
    /// `full_path = "{crate}::{rest}"` by `merge_macro_helper_fnaddrs`.
    pub(super) fn are_macro_helper_short_and_remainder_of(
        a: &str,
        b: &str,
        full_path: &str,
    ) -> bool {
        let Some((crate_seg, rest)) = full_path.split_once("::") else {
            return false;
        };
        let leaf = rest.rsplit("::").next().unwrap_or(rest);
        if rest == leaf {
            return false;
        }
        let matches_pair = |short: &str, rem: &str| {
            short
                .strip_prefix(crate_seg)
                .and_then(|s| s.strip_prefix("::"))
                == Some(leaf)
                && rem == rest
        };
        matches_pair(a, b) || matches_pair(b, a)
    }

    /// Pairs of `rows` that name two functions and share one address, as
    /// `(address, path, path)`, sorted.
    ///
    /// Two registered functions must never share an address.
    ///
    /// `pyre-jit-trace`'s `patch_constants_i_fnaddrs` rewrites residual-call
    /// constants through a build-address → runtime-address map, so an address
    /// standing for two functions sends one callee's call to the other.  Its
    /// runtime assertion only fires once the patch path executes; this covers
    /// the registry itself.
    ///
    /// Several path spellings for one function are deliberate — the module
    /// path and the crate-root re-export both appear — and those agree on the
    /// leaf name.  Two distinct leaf names on one address means the toolchain
    /// folded unrelated functions together, which is the collision that
    /// matters.  That is not hypothetical: MSVC links with `/OPT:ICF` by
    /// default, and once `drain_list_append` lost `#[inline(never)]` its body
    /// became byte-identical to `w_list_append` and the two folded.
    ///
    /// An answer covers only the image the rows were read in.  The Windows fold
    /// happened in the build-script binary while the test binary kept the two
    /// apart, so a registry that passes in one image can still feed
    /// `runtime_fnaddr_patch` an ambiguous build address — that direction is
    /// what its own assertion catches.
    ///
    /// On wasm32 the linked guest is the only image that can answer for itself:
    /// its build may turn the function merge off and empty the ICF token
    /// (`majit_ir::icf`), which no host test sees.  `pyre-wasm` therefore exports
    /// this answer for the rows its own [`super::jit_trace_fnaddr_rows`] holds, the
    /// generated adapter rows included.
    ///
    /// Every colliding address is collected before the caller fails, so one run
    /// names all of them.
    pub fn fnaddr_collisions(
        rows: &[(&'static str, i64)],
    ) -> Vec<(i64, &'static str, &'static str)> {
        let mut by_addr: Vec<(i64, &'static str)> =
            rows.iter().map(|&(path, addr)| (addr, path)).collect();
        by_addr.sort_unstable();
        by_addr.dedup();
        // `are_alias_spellings` is pairwise. A chain can connect two paths
        // that the predicate itself rejects: `crate::a::f` drops one segment
        // to `crate::a::b::f`, and that drops another to `crate::b::f`, while
        // the endpoints are two functions. A union of accepted pairs would
        // hide that. Every pair on one address has to be a spelling of the
        // same item.
        //
        // `merge_macro_helper_fnaddrs` publishes both `{crate}::{leaf}` and
        // crate-stripped `{rest}` for a unique-address free `HELPER_FNADDR`
        // row `{crate}::{rest}`. That exception is anchored on the row's full
        // path instead of relaxing `are_alias_spellings`.
        let mut macro_rows: Vec<(i64, &'static str)> = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr != 0 && !desc.is_impl_method() {
                macro_rows.push((addr, desc.path));
            }
        });
        macro_rows.sort_unstable();
        let unique_macro_full_path = |addr: i64| {
            let start = macro_rows.partition_point(|row| row.0 < addr);
            match &macro_rows[start..] {
                [row, next, ..] if row.0 == addr && next.0 != addr => Some(row.1),
                [row] if row.0 == addr => Some(row.1),
                _ => None,
            }
        };
        let mut collisions = Vec::new();
        for group in by_addr.chunk_by(|a, b| a.0 == b.0) {
            let macro_full_path = unique_macro_full_path(group[0].0);
            for (i, &(addr, a)) in group.iter().enumerate() {
                for &(_, b) in &group[i + 1..] {
                    let is_macro_pair = macro_full_path
                        .is_some_and(|full| are_macro_helper_short_and_remainder_of(a, b, full));
                    if !is_macro_pair && !are_alias_spellings(a, b) {
                        collisions.push((addr, a, b));
                    }
                }
            }
        }
        collisions
    }
}

#[cfg(any(test, target_arch = "wasm32"))]
pub use fnaddr_alias::fnaddr_collisions;

#[cfg(test)]
mod tests {
    #[test]
    fn native_slice_copy_residual_returns_an_owned_vec_header() {
        #[repr(C)]
        struct Array {
            len: usize,
            items: [pyre_object::PyObjectRef; 2],
        }
        let array = Array {
            len: 2,
            items: [
                std::ptr::null_mut(),
                0x1000usize as pyre_object::PyObjectRef,
            ],
        };
        let word = super::copy_object_slice_word(&array as *const Array as usize as i64);
        let result = unsafe { Box::from_raw(word as usize as *mut Vec<pyre_object::PyObjectRef>) };
        assert_eq!(&**result, &array.items);
        assert_ne!(result.as_ptr(), array.items.as_ptr());
        let bindings = super::jit_trace_fnaddrs();
        assert!(bindings.iter().any(|(path, addr)| *path
            == "pyre_interpreter::argument::copy_object_slice"
            && *addr == super::copy_object_slice_word as *const () as usize as i64));
    }

    use super::fnaddr_alias::{
        are_alias_spellings, are_macro_helper_short_and_remainder_of,
        crate_root_glob_reexport_modules,
    };
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn jit_trace_fnaddr_by_path_matches_table_last_wins() {
        let rows = jit_trace_fnaddr_rows();
        let owned = jit_trace_fnaddrs();
        assert_eq!(rows, owned.as_slice());
        let map: HashMap<&str, i64> = owned.into_iter().collect();
        for (path, addr) in &map {
            assert_eq!(jit_trace_fnaddr_by_path(path), Some(*addr));
        }
        assert_eq!(jit_trace_fnaddr_by_path("no::such::fnaddr::path"), None);
    }

    fn assert_occupied_binding(bindings: &HashMap<&'static str, i64>, path: &str, fallback: i64) {
        assert_eq!(
            bindings.get(path).copied(),
            Some(occupied_published_addr(path, fallback)),
            "missing {path}"
        );
    }

    #[test]
    fn is_object_lock_acquire_residual_matches_the_registered_acquires() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for path in [
            "pyre_object::listobject::w_list_lock",
            "pyre_object::listobject::w_list_lock_acquire",
            "pyre_object::setobject::w_set_lock",
            "pyre_object::setobject::w_set_lock_acquire",
            "pyre_object::nestedscope::w_cell_lock_acquire",
            "pyre_object::function::w_descr_dict_lock_acquire",
            "pyre_object::interp_exceptions::w_exception_dict_lock_acquire",
            "pyre_object::interp_itertools::w_count_lock_acquire",
            "pyre_object::typeobject::w_type_subclasses_lock_acquire",
            "pyre_interpreter::executioncontext::action_flag_lock_acquire",
            "pyre_interpreter::function::function_attr_lock_acquire",
            "pyre_interpreter::module::__pypy__::interp_identitydict::w_identity_dict_lock_acquire",
            "pyre_interpreter::module::_collections::w_deque_lock_acquire",
            "pyre_interpreter::module::_io::interp_bytesio::bytesio_lock_acquire",
            "pyre_interpreter::objspace::std::mapdict::class_stripe_acquire",
        ] {
            assert!(
                is_object_lock_acquire_residual(bindings[path] as usize),
                "{path} is registered but not matched"
            );
        }
        assert!(!is_object_lock_acquire_residual(
            bindings["pyre_object::listobject::w_list_lock_release"] as usize
        ));
        assert!(!is_object_lock_acquire_residual(0));
    }

    /// The exemption is keyed on the registered path, so a rename or a typo in
    /// the pattern silently drops the helper out of the set and the
    /// walk that met only it stops taking the no-replay roads. Pin the
    /// pattern, and pin a sibling in the same module that must NOT be exempt:
    /// `pyre_stack_too_big_slowpath` shares `::stack_check::` with the one
    /// match, so a pattern loosened to the module would take it too.
    #[test]
    fn is_rerunnable_bookkeeping_residual_matches_the_registered_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for path in [
            "pyre_interpreter::stack_check::stack_check",
            "pyre_interpreter::executioncontext::may_ignore_finalizer",
        ] {
            assert!(
                is_rerunnable_bookkeeping_residual(bindings[path] as usize),
                "{path} is registered but not exempt"
            );
        }
        // rclass.py ll_isinstance has no lazy initialization call. The
        // object-only seeding helper belongs to standalone unit tests, not
        // the production residual registry or replay bookkeeping.
        for path in [
            "pyre_object::pyobject::ensure_object_subclass_ranges_initialized",
            "pyre_object::ensure_object_subclass_ranges_initialized",
        ] {
            assert!(
                !bindings.contains_key(path),
                "test-only initialization must not be registered: {path}"
            );
        }
        assert!(!is_rerunnable_bookkeeping_residual(
            bindings["pyre_interpreter::stack_check::pyre_stack_too_big_slowpath"] as usize
        ));
        assert!(!is_rerunnable_bookkeeping_residual(0));
    }

    /// The set is filled by the publication sites, so the way to lose a helper
    /// out of it is not a typo in a name but a site moved back to the
    /// result-half publisher: the address then reads as sound and a sub-walk
    /// executes a helper whose second argument word nothing wrote. Pin one
    /// entry from each publisher form, and pin a checked publisher's address
    /// in the same module that must NOT be in the set.
    #[test]
    fn is_abi_unsound_argument_residual_matches_the_published_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for path in ["pyre_interpreter::host_seam::emit_stdout", "emit_stdout"] {
            assert!(
                is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is published with an argument wider than a residual slot"
            );
        }
        for (path, stub) in [
            (
                "pyre_object::dictmultiobject::wtf8_surrogate_key_str_object",
                wtf8_surrogate_key_str_object_word as *const () as usize as i64,
            ),
            (
                "pyre_object::wtf8_surrogate_key_str_object",
                wtf8_surrogate_key_str_object_word as *const () as usize as i64,
            ),
        ] {
            assert!(
                !is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is the word stub, not the fat &Wtf8 target"
            );
            assert_occupied_binding(&bindings, path, stub);
        }
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_object::dictmultiobject::wtf8_key_is_utf8"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_object::wtf8_key_is_utf8"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::objspace::std::mapdict::instance_node_getdictvalue_checked"]
                as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::instance_node_getdictvalue_checked"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::baseobjspace::getdictvalue_via_dict"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::getdictvalue_via_dict"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::shared_opcode::opcode_build_tuple"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::opcode_build_tuple"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_object::celldict::module_dict_entries_get"] as usize
        ));
        let r_word = super::ll_vec_alloc_and_set_nonnull_r_word as *const () as usize as i64;
        let i_word = super::ll_vec_alloc_and_set_nonnull_i_word as *const () as usize as i64;
        let f_word = super::ll_vec_alloc_and_set_nonnull_f_word as *const () as usize as i64;
        assert_occupied_binding(
            &bindings,
            "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r_trampoline",
            r_word,
        );
        assert_occupied_binding(
            &bindings,
            "lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_r_trampoline",
            r_word,
        );
        assert_occupied_binding(
            &bindings,
            "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_i_trampoline",
            i_word,
        );
        assert_occupied_binding(
            &bindings,
            "majit_rlib::lltypesystem::rvec::ll_vec_alloc_and_set_nonnull_f_trampoline",
            f_word,
        );
        assert!(!is_abi_unsound_argument_residual(r_word as usize));
        assert!(!is_abi_unsound_argument_residual(i_word as usize));
        assert!(!is_abi_unsound_argument_residual(f_word as usize));
        let call_non_fn =
            crate::call::call_non_function_callable_with_mode_jit_abi as *const () as usize as i64;
        assert_occupied_binding(
            &bindings,
            "pyre_interpreter::call::call_non_function_callable_with_mode",
            call_non_fn,
        );
        assert_occupied_binding(
            &bindings,
            "pyre_interpreter::call_non_function_callable_with_mode",
            call_non_fn,
        );
        assert!(!is_abi_unsound_argument_residual(call_non_fn as usize));
        let entries_get_trampoline =
            super::module_dict_entries_get_str as *const () as usize as i64;
        let entries_get_raw =
            pyre_object::celldict::module_dict_entries_get as *const () as usize as i64;
        assert_occupied_binding(
            &bindings,
            "pyre_object::celldict::module_dict_entries_get",
            entries_get_trampoline,
        );
        assert_ne!(
            entries_get_trampoline, entries_get_raw,
            "must not publish the fat-&str item"
        );
        let build_tuple_trampoline = super::opcode_build_tuple_pyframe as *const () as usize as i64;
        assert_occupied_binding(
            &bindings,
            "pyre_interpreter::shared_opcode::opcode_build_tuple",
            build_tuple_trampoline,
        );
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_object::dictmultiobject::w_dict_len"] as usize
        ));
        assert!(!is_abi_unsound_argument_residual(
            bindings["pyre_interpreter::call::set_call_error"] as usize
        ));
        for path in [
            "pyre_interpreter::objspace::std::mapdict::instance_node_getdictvalue_checked",
            "pyre_interpreter::instance_node_getdictvalue_checked",
        ] {
            assert!(
                !is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is the word stub, not the sret Result target"
            );
            assert_ne!(
                bindings[path],
                crate::objspace::std::mapdict::instance_node_getdictvalue_checked as *const ()
                    as usize as i64,
                "{path} must not bind the raw sret function"
            );
            assert_occupied_binding(
                &bindings,
                path,
                instance_node_getdictvalue_checked_word as *const () as usize as i64,
            );
        }
        for (path, stub) in [
            (
                "pyre_interpreter::baseobjspace::getdictvalue_via_dict",
                getdictvalue_via_dict_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::getdictvalue_via_dict",
                getdictvalue_via_dict_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::getdictvalue_native",
                getdictvalue_native_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::getdictvalue_native",
                getdictvalue_native_word as *const () as usize as i64,
            ),
        ] {
            assert!(
                !is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is the word stub, not the fat &str target"
            );
            assert_occupied_binding(&bindings, path, stub);
        }
        for path in [
            "pyre_interpreter::call::call_non_function_callable_with_mode",
            "pyre_interpreter::call_non_function_callable_with_mode",
        ] {
            assert!(
                !is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is the array-word stub, not the fat-slice target"
            );
            assert_occupied_binding(
                &bindings,
                path,
                crate::call::call_non_function_callable_with_mode_jit_abi as *const () as usize
                    as i64,
            );
        }
        for path in [
            "pyre_interpreter::importing::sys_modules_registry_get",
            "pyre_interpreter::sys_modules_registry_get",
            "pyre_interpreter::importing::sys_modules_finditem_str",
            "pyre_interpreter::sys_modules_finditem_str",
            "pyre_interpreter::importing::wait_initializing_module",
            "pyre_interpreter::wait_initializing_module",
            "pyre_interpreter::importing::dunder_import_absolute_head",
            "pyre_interpreter::dunder_import_absolute_head",
            "pyre_interpreter::importing::dunder_import_package_fromlist",
            "pyre_interpreter::dunder_import_package_fromlist",
            "pyre_interpreter::importing::dunder_import_slow",
            "pyre_interpreter::dunder_import_slow",
            "pyre_object::module::w_module_new_aliasing_dict",
            "pyre_object::w_module_new_aliasing_dict",
            "pyre_interpreter::function::function_new_impl",
            "pyre_interpreter::function_new_impl",
            "pyre_interpreter::objspace::std::mapdict::plain_attribute_alloc_with_del",
            "pyre_interpreter::plain_attribute_alloc_with_del",
            "pyre_object::longobject::w_long_from_raw",
            "pyre_object::w_long_from_raw",
        ] {
            assert!(
                !is_abi_unsound_argument_residual(bindings[path] as usize),
                "{path} is published through a checked one-word publisher"
            );
        }
        for path in [
            "pyre_object::longobject::w_long_new",
            "pyre_object::w_long_new",
            "pyre_object::longobject::w_long_new_fresh_rbigint_handle",
            "pyre_object::w_long_new_fresh_rbigint_handle",
        ] {
            assert!(
                !bindings.contains_key(path),
                "two-word long box is unpublished; residual target is w_long_from_raw: {path}"
            );
        }
        assert!(!is_abi_unsound_argument_residual(0));
    }

    /// Residual trampoline of `look_inside_iff` declined
    /// `ll_vec_alloc_and_set_nonnull_r` (`rlist.py _ll_alloc_and_set_nonnull`)
    /// returns a raw header at `majit_ir::rvec` word indices, not a rustc
    /// `Vec` by value.
    #[test]
    fn ll_vec_alloc_and_set_nonnull_r_word_returns_raw_header() {
        let item = 0x11usize as majit_gc::GCREF;
        let header = super::ll_vec_alloc_and_set_nonnull_r_word(3, item as usize as i64);
        assert_ne!(header, 0);
        let header = header as usize;
        unsafe {
            let p = header as *const usize;
            assert_eq!(*p.add(majit_ir::rvec::VEC_LEN_WORD), 3);
            assert!(*p.add(majit_ir::rvec::VEC_CAP_WORD) >= 3);
            let items = *p.add(majit_ir::rvec::VEC_PTR_WORD) as *const usize;
            assert_eq!(*items, 0x11);
            assert_eq!(*items.add(1), 0x11);
            assert_eq!(*items.add(2), 0x11);
            let cap = *p.add(majit_ir::rvec::VEC_CAP_WORD);
            let len = *p.add(majit_ir::rvec::VEC_LEN_WORD);
            let _ = Vec::from_raw_parts(items as *mut majit_gc::GCREF, len, cap);
            majit_rlib::lltypesystem::rffi::raw_free(header);
        }
    }

    /// Look-inside (`descroperation.py get_and_call_function` /
    /// `baseobjspace.py call_function`): no JIT hint, `*args_w` specialized
    /// per arity. Same unpublished residual as `funccall_result`: a
    /// `__majit_call_target_*` trampoline is not the published fnaddr.

    #[test]
    fn jit_trace_fnaddrs_looks_inside_call_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            assert!(
                !desc.path.ends_with("::get_and_call_function"),
                "get_and_call_function must not publish a getfunctionptr trampoline: {}",
                desc.path
            );
            assert!(
                !desc.path.ends_with("::call_function_impl_result"),
                "call_function_impl_result must not publish a getfunctionptr trampoline: {}",
                desc.path
            );
        });
        let raw_get = crate::baseobjspace::get_and_call_function as *const () as usize as i64;
        if let Some(&addr) = bindings.get("pyre_interpreter::baseobjspace::get_and_call_function") {
            assert_eq!(
                addr, raw_get,
                "look-inside get_and_call_function must not publish a distinct trampoline"
            );
        }
        let raw_call = crate::call::call_function_impl_result as *const () as usize as i64;
        if let Some(&addr) = bindings.get("pyre_interpreter::call::call_function_impl_result") {
            assert_eq!(
                addr, raw_call,
                "look-inside call_function_impl_result must not publish a distinct trampoline"
            );
        }

        assert!(
            bindings.contains_key("pyre_interpreter::type_methods::set_has_key_checked"),
            "missing pyre_interpreter::type_methods::set_has_key_checked"
        );
        assert!(
            bindings.contains_key("pyre_interpreter::type_methods::set_remove_checked"),
            "missing pyre_interpreter::type_methods::set_remove_checked"
        );
        assert!(
            bindings.contains_key("pyre_interpreter::type_methods::set_contains_checked"),
            "missing pyre_interpreter::type_methods::set_contains_checked"
        );
        assert!(
            bindings.contains_key("pyre_interpreter::typedef::set_type_error_matched"),
            "missing pyre_interpreter::typedef::set_type_error_matched"
        );

        let index_strict: extern "C" fn(i64) -> i64 =
            crate::baseobjspace::__majit_call_target_index_result_strict_int_subclass;
        let index_strict = index_strict as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::index_result_strict_int_subclass"],
            index_strict
        );
        let raw_index_strict =
            crate::baseobjspace::index_result_strict_int_subclass as *const () as usize as i64;
        assert_ne!(
            index_strict, raw_index_strict,
            "must not publish the raw Result item"
        );

        let take_pending: extern "C" fn(i64, i64) -> i64 =
            crate::baseobjspace::__majit_call_target_take_pending_mapping_key_error;
        let take_pending = take_pending as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::take_pending_mapping_key_error"],
            take_pending
        );
        let raw_take_pending =
            crate::baseobjspace::take_pending_mapping_key_error as *const () as usize as i64;
        assert_ne!(
            take_pending, raw_take_pending,
            "must not publish the raw PyError item"
        );

        let fetch_memory: extern "C" fn() -> i64 =
            crate::runtime_ops::__majit_call_target_fetch_memory_error;
        let fetch_memory = fetch_memory as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::runtime_ops::fetch_memory_error"],
            fetch_memory
        );
        let raw_fetch_memory = crate::runtime_ops::fetch_memory_error as *const () as usize as i64;
        assert_ne!(
            fetch_memory, raw_fetch_memory,
            "must not publish the raw PyError item"
        );

        let obj_or_memory: extern "C" fn(i64) -> i64 =
            crate::runtime_ops::__majit_call_target_obj_or_memory_error;
        let obj_or_memory = obj_or_memory as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::runtime_ops::obj_or_memory_error"],
            obj_or_memory
        );
        let raw_obj_or_memory =
            crate::runtime_ops::obj_or_memory_error as *const () as usize as i64;
        assert_ne!(
            obj_or_memory, raw_obj_or_memory,
            "must not publish the raw Result item"
        );

        let object_setattr =
            crate::opcode_ops::jit_baseobjspace_object_setattr as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::object_setattr"],
            object_setattr
        );
        let raw_object_setattr = crate::baseobjspace::object_setattr as *const () as usize as i64;
        assert_ne!(
            object_setattr, raw_object_setattr,
            "must not publish the raw object_setattr address"
        );
    }

    #[test]
    fn dict_strategy_methods_are_classified_by_their_signature() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let mut classes = 0usize;
        pyre_object::lltype::for_each_fnptr_field_function(|path, function| {
            let (class, method) = path.rsplit_once("::").expect("a method path");
            let wide_argument = matches!(method, "pop" | "walk_gc_refs");
            let wide_result = matches!(
                method,
                "w_keys"
                    | "values"
                    | "items"
                    | "pop"
                    | "popitem"
                    | "getiterreversed"
                    | "listview_bytes"
                    | "listview_ascii"
                    | "listview_int"
            );
            assert_eq!(bindings[path], function.addr as i64, "{path}");
            assert_eq!(
                is_abi_unsound_argument_residual(function.addr),
                wide_argument,
                "{path} argument"
            );
            assert_eq!(
                is_abi_unsound_result_residual(function.addr),
                wide_result,
                "{path} result"
            );
            classes += usize::from(method == "getitem" && !class.is_empty());
        });
        assert!(classes >= 10, "found {classes} dict strategy class tables");
        let trampoline =
            "pyre_object::dictmultiobject::w_dict_view_as_kwargs_unicode_strategy_trampoline";
        assert!(
            !is_abi_unsound_result_residual(bindings[trampoline] as usize),
            "{trampoline}"
        );
        let native_path = concat!(
            "pyre_object::dictmultiobject::w_dict_view_as_kwargs_unicode_strategy_trampoline",
            "$native"
        );
        let native = bindings[native_path];
        assert!(
            !is_abi_unsound_result_residual(native as usize),
            "{native_path}"
        );
        assert_eq!(
            majit_ir::helper_fnaddr::word_entry(native),
            bindings[trampoline]
        );
        let unicode_word = "pyre_object::dictmultiobject::unicode_dict_class::view_as_kwargs";
        let unicode_native = concat!(
            "pyre_object::dictmultiobject::unicode_dict_class::view_as_kwargs",
            "$native"
        );
        assert_eq!(
            majit_ir::helper_fnaddr::word_entry(bindings[unicode_native]),
            bindings[unicode_word]
        );
    }

    /// The set is filled by the publication sites, so the way to lose a helper
    /// out of it is a site moved to a checked publisher: the address then
    /// reads as sound and a sub-walk executes a helper whose result the
    /// residual ABI cannot describe (`Option<*mut T>` / `Result<*mut T, E>`).
    /// Pin one entry from each publisher form, pin a checked publisher that
    /// must NOT be in the set, and pin that `w_dict_len` and the kwargs
    /// getitem trampoline stay executable (one-word results).
    #[test]
    fn is_abi_unsound_result_residual_matches_the_published_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        // `_obj_setdict` is hand-listed ABI-unsound, but its
        // `dont_look_inside` descr-word adapter occupies the slot, which
        // returns one word.
        let setdict = "pyre_interpreter::objspace::std::mapdict::_obj_setdict";
        let setdict_raw = crate::objspace::std::mapdict::_obj_setdict as *const () as usize as i64;
        assert_eq!(
            bindings[setdict],
            occupied_published_addr(setdict, setdict_raw),
            "{setdict} must bind its descr-word adapter"
        );
        assert!(!is_abi_unsound_result_residual(bindings[setdict] as usize));
        for path in [
            "pyre_object::dictmultiobject::dict_entries_index_of_object",
            "pyre_interpreter::pyopcode::binary_op_arg",
        ] {
            assert!(
                is_abi_unsound_result_residual(bindings[path] as usize),
                "{path} is published with a result wider than a residual slot"
            );
        }
        let mut wrapper_count = 0usize;
        crate::gateway::for_each_builtin_wrapper_descriptor(|wrapper| {
            wrapper_count += 1;
            assert!(
                is_abi_unsound_result_residual(wrapper.func as *const () as usize),
                "{} is a builtin wrapper with a Result<*mut T, E> return",
                wrapper.path
            );
        });
        assert!(wrapper_count > 0, "expected builtin wrappers in the census");
        assert!(!is_abi_unsound_result_residual(
            bindings["pyre_object::dictmultiobject::w_dict_len"] as usize
        ));
        assert!(!is_abi_unsound_result_residual(0));
        assert!(!is_abi_unsound_result_residual(
            bindings["pyre_object::kwargsdict::kwargs_getitem_correct_indirection"] as usize
        ));
        assert!(!is_abi_unsound_result_residual(
            bindings["pyre_object::kwargsdict::kwargs_getitem_correct_indirection_trampoline"]
                as usize
        ));
        assert!(!is_abi_unsound_result_residual(
            bindings["pyre_object::kwargsdict::kwargs_getitem_str_trampoline"] as usize
        ));
    }

    /// The `ll_math.py` C llexternals are core: float `**` and `%` call
    /// `math_pow` / `math_fmod` with no `math` module linked, and a missing
    /// address leaves the float `**` descent unable to record its call.
    #[test]
    fn jit_trace_fnaddrs_covers_ll_math_llexternals_without_optional_modules() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for leaf in [
            "math_pow",
            "math_fmod",
            "math_hypot",
            "math_asin",
            "math_acosh",
            "math_expm1",
            "math_log1p",
        ] {
            let module_path = format!("ll_math::{leaf}");
            assert!(
                bindings.contains_key(module_path.as_str()),
                "{module_path} must publish from the core table"
            );
            assert_eq!(
                bindings.get(leaf),
                bindings.get(module_path.as_str()),
                "the crate-root {leaf} alias must resolve to the same address"
            );
        }
    }

    #[test]
    fn jit_trace_fnaddrs_contains_root_and_module_aliases() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let make_fn = occupied_published_addr(
            "pyre_interpreter::runtime_ops::jit_make_function_from_globals",
            crate::runtime_ops::jit_make_function_from_globals as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::runtime_ops::jit_make_function_from_globals"],
            make_fn
        );
        assert_eq!(
            bindings["pyre_interpreter::jit_make_function_from_globals"],
            make_fn
        );

        let list_append = occupied_published_addr(
            "pyre_object::listobject::jit_list_append",
            pyre_object::jit_list_append as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::listobject::jit_list_append"],
            list_append
        );
        assert_eq!(bindings["pyre_object::jit_list_append"], list_append);

        let compute_index: unsafe fn(
            pyre_object::PyObjectRef,
        ) -> *mut pyre_object::rutf8::Utf8IndexStorage =
            pyre_object::unicodeobject::w_str_compute_index_storage;
        let compute_index_addr = occupied_published_addr(
            "pyre_object::unicodeobject::w_str_compute_index_storage",
            compute_index as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::unicodeobject::w_str_compute_index_storage"],
            compute_index_addr
        );
        assert_eq!(
            bindings["pyre_object::w_str_compute_index_storage"],
            compute_index_addr
        );

        let compute_hash: unsafe fn(pyre_object::PyObjectRef) -> i64 =
            pyre_object::unicodeobject::w_str_compute_hash;
        let compute_hash_addr = occupied_published_addr(
            "pyre_object::unicodeobject::w_str_compute_hash",
            compute_hash as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::unicodeobject::w_str_compute_hash"],
            compute_hash_addr
        );
        assert_eq!(
            bindings["pyre_object::w_str_compute_hash"],
            compute_hash_addr
        );

        let obj_hint = pyre_object::listobject::__majit_call_target_ll_list_obj_resize_hint_really
            as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::listobject::ll_list_obj_resize_hint_really"],
            obj_hint
        );
        assert_eq!(
            bindings["pyre_object::ll_list_obj_resize_hint_really"],
            obj_hint
        );
        let raw_hint: unsafe fn(pyre_object::PyObjectRef, i64, bool) =
            pyre_object::listobject::ll_list_obj_resize_hint_really;
        assert_ne!(
            obj_hint, raw_hint as *const () as usize as i64,
            "CondCall must bind the word-ABI adapter, not the Rust fn"
        );

        let ascii_hint =
            pyre_object::listobject::__majit_call_target_ll_list_ascii_resize_hint_really
                as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::listobject::ll_list_ascii_resize_hint_really"],
            ascii_hint
        );
        assert_eq!(
            bindings["pyre_object::ll_list_ascii_resize_hint_really"],
            ascii_hint
        );
        let raw_ascii: unsafe fn(pyre_object::PyObjectRef, i64, bool) =
            pyre_object::listobject::ll_list_ascii_resize_hint_really;
        assert_ne!(
            ascii_hint, raw_ascii as *const () as usize as i64,
            "CondCall must bind the word-ABI adapter, not the Rust fn"
        );

        let bytes_hint =
            pyre_object::listobject::__majit_call_target_ll_list_bytes_resize_hint_really
                as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::listobject::ll_list_bytes_resize_hint_really"],
            bytes_hint
        );
        assert_eq!(
            bindings["pyre_object::ll_list_bytes_resize_hint_really"],
            bytes_hint
        );
        let raw_bytes: unsafe fn(pyre_object::PyObjectRef, i64, bool) =
            pyre_object::listobject::ll_list_bytes_resize_hint_really;
        assert_ne!(
            bytes_hint, raw_bytes as *const () as usize as i64,
            "CondCall must bind the word-ABI adapter, not the Rust fn"
        );
        let bytes_tramp =
            pyre_object::listobject::__majit_call_target_ll_list_bytes_resize_hint_really_trampoline
                as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::listobject::ll_list_bytes_resize_hint_really_trampoline"],
            bytes_tramp
        );
    }

    #[test]
    fn jit_trace_fnaddrs_publishes_list_lock_at_the_calldescr_word_abi() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "pyre_object::listobject::w_list_lock",
                pyre_object::listobject::w_list_lock_jit_abi as *const () as usize as i64,
            ),
            (
                "pyre_object::setobject::w_set_lock",
                pyre_object::setobject::w_set_lock_jit_abi as *const () as usize as i64,
            ),
        ] {
            assert_eq!(
                bindings.get(path),
                Some(&expected),
                "{path} must publish the descr-word entry (`extern \"C\" fn(i64) -> i64`)"
            );
        }
    }

    #[test]
    fn jit_trace_fnaddrs_publishes_module_dict_getdictvalue_from_impl_row() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let mut expected = None;
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            if desc.impl_fnaddr_binding()
                == Some((
                    "pyre_object::celldict",
                    "ModuleDictStrategy",
                    "_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
                ))
            {
                expected = Some(desc.get() as i64);
            }
        });
        let expected = expected.expect("defining-crate impl-method trampoline");
        for path in [
            "pyre_object::celldict::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            "pyre_object::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            "pyre_object::celldict::ModuleDictStrategy::_getdictvalue_no_unwrapping_pure",
            "pyre_object::ModuleDictStrategy::_getdictvalue_no_unwrapping_pure",
        ] {
            assert_eq!(
                bindings.get(path),
                Some(&expected),
                "{path} must publish the defining-crate trampoline"
            );
        }
        assert!(
            !bindings
                .contains_key("pyre_object::_orig__getdictvalue_no_unwrapping_pure_unlikely_name"),
            "impl-method merge must not invent a {{crate}}::{{leaf}} short alias"
        );
        assert!(
            !bindings.contains_key("pyre_object::_getdictvalue_no_unwrapping_pure"),
            "impl-method merge must not invent a {{crate}}::{{leaf}} short alias"
        );
    }

    #[test]
    fn merge_macro_helper_fnaddrs_binds_occupied_slots_to_the_descr_word_adapter() {
        use std::collections::HashSet;

        let bindings: HashMap<&str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let mut free_rows: Vec<(&str, i64)> = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || desc.is_impl_method() {
                return;
            }
            free_rows.push((desc.path, addr));
        });

        let mut short_alias_owners: HashMap<String, HashSet<&str>> = HashMap::new();
        for (path, _) in &free_rows {
            if let Some((crate_seg, rest)) = path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    short_alias_owners
                        .entry(format!("{crate_seg}::{leaf}"))
                        .or_default()
                        .insert(*path);
                }
            }
        }
        let unique_short_aliases: HashSet<String> = short_alias_owners
            .into_iter()
            .filter(|(_, owners)| owners.len() == 1)
            .map(|(alias, _)| alias)
            .collect();

        let mut mismatches: Vec<String> = Vec::new();
        for (full_path, addr) in &free_rows {
            let mut paths: Vec<String> = vec![(*full_path).to_string()];
            if let Some((crate_seg, rest)) = full_path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    let short = format!("{crate_seg}::{leaf}");
                    if unique_short_aliases.contains(&short) {
                        paths.push(short);
                    }
                }
            }
            for path in paths {
                let Some(&published) = bindings.get(path.as_str()) else {
                    continue;
                };
                if is_abi_unsound_argument_residual(published as usize) {
                    continue;
                }
                if published != *addr {
                    mismatches.push(path);
                }
            }
        }

        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || !desc.is_impl_method() {
                return;
            }
            for path in desc.impl_method_fnaddr_paths() {
                let Some(&published) = bindings.get(path.as_str()) else {
                    continue;
                };
                if is_abi_unsound_argument_residual(published as usize) {
                    continue;
                }
                if published != addr {
                    mismatches.push(path);
                }
            }
        });

        assert!(
            mismatches.is_empty(),
            "occupied macro helper rows must publish the descr-word adapter: {mismatches:?}"
        );
    }

    #[test]
    fn merge_macro_helper_fnaddrs_publishes_unique_crate_stripped_remainder() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let mut remainder_owners: HashMap<&str, usize> = HashMap::new();
        let mut addr_row_counts: HashMap<i64, usize> = HashMap::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || desc.is_impl_method() {
                return;
            }
            *addr_row_counts.entry(addr).or_insert(0) += 1;
            if let Some((_, rest)) = desc.path.split_once("::") {
                let leaf = rest.rsplit("::").next().unwrap_or(rest);
                if rest != leaf {
                    *remainder_owners.entry(rest).or_insert(0) += 1;
                }
            }
        });
        let mut missing = Vec::new();
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|desc| {
            let addr = desc.get() as i64;
            if addr == 0 || desc.is_impl_method() {
                return;
            }
            if addr_row_counts.get(&addr) != Some(&1) {
                return;
            }
            let Some((_, rest)) = desc.path.split_once("::") else {
                return;
            };
            let leaf = rest.rsplit("::").next().unwrap_or(rest);
            if rest == leaf || remainder_owners.get(rest) != Some(&1) {
                return;
            }
            if bindings.get(rest) != Some(&addr) {
                missing.push(rest);
            }
        });
        assert!(
            missing.is_empty(),
            "unique nested HELPER_FNADDRS remainder must be published: {missing:?}"
        );
    }

    #[test]
    fn merge_macro_helper_fnaddrs_omits_ambiguous_crate_leaf_alias() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        // `rmmap::ccall_c_dup` and `rposix::ccall_c_dup` share the leaf
        // (`rffi_expand` `ccall_c_dup`); `{crate}::{leaf}` is omitted.
        // `rmmap` is built on unix only, so the leaf is shared there only.
        #[cfg(unix)]
        {
            assert!(
                bindings.contains_key("majit_rlib::rmmap::ccall_c_dup"),
                "rmmap::ccall_c_dup must be registered"
            );
            assert!(
                bindings.contains_key("majit_rlib::rposix::ccall_c_dup"),
                "rposix::ccall_c_dup must be registered"
            );
            assert!(
                !bindings.contains_key("majit_rlib::ccall_c_dup"),
                "short alias shared by two full paths must not be emitted"
            );
        }
        assert!(
            bindings.contains_key("pyre_interpreter::pyframe::register_frame_locals_slot"),
            "pyframe::register_frame_locals_slot must be registered"
        );
        assert!(
            !bindings.contains_key("pyre_interpreter::call::register_frame_locals_slot"),
            "call::register_frame_locals_slot was folded into pyframe::FrameLocalsRoot"
        );
        assert!(
            bindings.contains_key("pyre_object::rweakkeydict::ll_dict_lookup_trampoline"),
            "rweakkeydict::ll_dict_lookup_trampoline must be registered under its full module path"
        );
        assert!(
            !bindings.contains_key("pyre_object::ll_dict_lookup_trampoline"),
            "rweakkeydict must not squat on pyre_object::ll_dict_lookup_trampoline across rordereddict __inst_ entries"
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_word_only_atomic_gc_type_id_readers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let rows: &[(&str, &str, fn() -> u32)] = &[
            (
                "pyre_object::lowlevel_string::lowlevel_str_gc_type_id",
                "pyre_object::lowlevel_str_gc_type_id",
                pyre_object::lowlevel_string::lowlevel_str_gc_type_id,
            ),
            (
                "pyre_object::lowlevel_string::lowlevel_unicode_gc_type_id",
                "pyre_object::lowlevel_unicode_gc_type_id",
                pyre_object::lowlevel_string::lowlevel_unicode_gc_type_id,
            ),
            (
                "pyre_object::rbuilder::stringbuilder_gc_type_id",
                "pyre_object::stringbuilder_gc_type_id",
                pyre_object::rbuilder::stringbuilder_gc_type_id,
            ),
            (
                "pyre_object::rbuilder::stringpiece_gc_type_id",
                "pyre_object::stringpiece_gc_type_id",
                pyre_object::rbuilder::stringpiece_gc_type_id,
            ),
        ];
        for (module_path, root_path, func) in rows {
            let fallback = *func as *const () as usize as i64;
            let expected = occupied_published_addr(module_path, fallback);
            assert_eq!(
                bindings.get(module_path).copied(),
                Some(expected),
                "missing {module_path}"
            );
            assert_eq!(
                bindings.get(root_path).copied(),
                Some(occupied_published_addr(root_path, fallback)),
                "missing {root_path}"
            );
        }
    }

    #[test]
    fn jit_trace_fnaddrs_covers_frame_anchor_shadow_stack_externals() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "majit_gc::shadow_stack::push",
                shadow_stack_push_word as *const () as usize as i64,
            ),
            (
                "majit_gc::shadow_stack::get",
                shadow_stack_get_word as *const () as usize as i64,
            ),
            (
                "majit_gc::shadow_stack::try_pop_to",
                shadow_stack_try_pop_to_word as *const () as usize as i64,
            ),
            (
                "majit_gc::shadow_stack::pop_to",
                shadow_stack_pop_to_word as *const () as usize as i64,
            ),
            (
                "majit_gc::shadow_stack::slot_from_cached",
                slot_from_cached_word as *const () as usize as i64,
            ),
        ] {
            assert_occupied_binding(&bindings, path, expected);
        }
    }

    /// The published addresses answer through the word ABI a residual
    /// call reaches them with, and the round trip preserves the reference.
    ///
    /// Calling each through its registry address, transmuted to the signature
    /// the lowering emits, is what an in-module `call_indirect` does; a raw
    /// `(usize) -> usize` published here would be a different wasm32 table
    /// type and trap there while still passing an address comparison.
    #[test]
    fn the_shadow_stack_externals_answer_through_the_word_abi() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let addr = |path: &str| *bindings.get(path).expect("registered") as usize;
        let push: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(addr("majit_gc::shadow_stack::push")) };
        let get: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(addr("majit_gc::shadow_stack::get")) };
        let try_pop_to: extern "C" fn(i64) =
            unsafe { std::mem::transmute(addr("majit_gc::shadow_stack::try_pop_to")) };
        let slot_from_cached: extern "C" fn(i64) -> i64 =
            unsafe { std::mem::transmute(addr("majit_gc::shadow_stack::slot_from_cached")) };

        // A word that is not a live object: these three only move it between
        // the stack and the caller.
        let marker = 0x2468_i64;
        let depth = push(marker);
        assert_eq!(get(depth), marker);
        try_pop_to(depth);
        assert_eq!(push(marker), depth, "try_pop_to left the depth unrestored");
        try_pop_to(depth);

        // Zero falls back to the TLS cell; a cached word is that same pointer.
        let resolved = slot_from_cached(0);
        assert_ne!(resolved, 0, "zero raw falls back to the live slot");
        assert_eq!(slot_from_cached(resolved), resolved);
    }

    #[test]
    fn list_pop_fnaddrs_are_the_one_word_bridges() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "pyre_object::listobject::w_list_pop_end",
                w_list_pop_end_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_list_pop_end",
                w_list_pop_end_word as *const () as usize as i64,
            ),
            (
                "pyre_object::listobject::w_list_pop_end_inner",
                w_list_pop_end_inner_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_list_pop_end_inner",
                w_list_pop_end_inner_word as *const () as usize as i64,
            ),
        ] {
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
        }
        let raw_inner = pyre_object::listobject::w_list_pop_end_inner as *const () as usize as i64;
        let raw_end = pyre_object::listobject::w_list_pop_end as *const () as usize as i64;
        assert_ne!(
            bindings["pyre_object::listobject::w_list_pop_end_inner"], raw_inner,
            "must not publish the Option-returning Rust item"
        );
        assert_ne!(
            bindings["pyre_object::listobject::w_list_pop_end"], raw_end,
            "must not publish the Option-returning Rust item"
        );
    }

    #[test]
    fn transparent_list_helper_fnaddrs_are_word_abi() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let live_len = w_list_live_len_word as *const () as usize as i64;
        let plain_int = is_plain_int1_word as *const () as usize as i64;
        let exact_type = is_exact_type_word as *const () as usize as i64;
        let switch = switch_to_correct_strategy_word as *const () as usize as i64;
        let int_resize = ll_list_int_resize_ge_word as *const () as usize as i64;
        let float_resize = ll_list_float_resize_ge_word as *const () as usize as i64;
        let ascii_resize = ll_list_ascii_resize_ge_word as *const () as usize as i64;
        let obj_resize = ll_list_obj_resize_ge_word as *const () as usize as i64;
        let gil = pyre_object::gil_ready::gil_ready_word as *const () as usize as i64;
        let gil_disabled = pyre_object::gil_ready::gil_disabled_word as *const () as usize as i64;
        let append_inner =
            pyre_object::listobject::w_list_append_inner as *const () as usize as i64;
        let append_pre =
            pyre_object::listobject::w_list_append_preallocated as *const () as usize as i64;
        for (path, expected) in [
            ("listobject::W_ListObject::live_len", live_len),
            ("pyre_object::listobject::W_ListObject::live_len", live_len),
            ("pyre_object::listobject::is_plain_int1", plain_int),
            ("pyre_object::is_plain_int1", plain_int),
            ("pyre_object::pyobject::is_exact_type", exact_type),
            ("pyre_object::is_exact_type", exact_type),
            (
                "pyre_object::listobject::switch_to_correct_strategy",
                switch,
            ),
            ("pyre_object::switch_to_correct_strategy", switch),
            ("pyre_object::listobject::ll_list_int_resize_ge", int_resize),
            ("pyre_object::ll_list_int_resize_ge", int_resize),
            (
                "pyre_object::listobject::ll_list_float_resize_ge",
                float_resize,
            ),
            ("pyre_object::ll_list_float_resize_ge", float_resize),
            (
                "pyre_object::listobject::ll_list_ascii_resize_ge",
                ascii_resize,
            ),
            ("pyre_object::ll_list_ascii_resize_ge", ascii_resize),
            ("pyre_object::listobject::ll_list_obj_resize_ge", obj_resize),
            ("pyre_object::ll_list_obj_resize_ge", obj_resize),
            ("pyre_object::gil_ready::gil_ready_word", gil),
            ("pyre_object::gil_ready::gil_disabled_word", gil_disabled),
            ("pyre_object::listobject::w_list_append_inner", append_inner),
            ("pyre_object::w_list_append_inner", append_inner),
            (
                "pyre_object::listobject::w_list_append_preallocated",
                append_pre,
            ),
            ("pyre_object::w_list_append_preallocated", append_pre),
        ] {
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
        }
        assert_ne!(
            bindings["listobject::W_ListObject::live_len"],
            pyre_object::W_ListObject::live_len as *const () as usize as i64,
            "must not publish the usize-returning method"
        );
        assert_ne!(
            bindings["pyre_object::listobject::is_plain_int1"],
            pyre_object::listobject::is_plain_int1 as *const () as usize as i64,
            "must not publish the bool-returning item"
        );
    }

    #[test]
    fn list_append_inner_fnaddrs_are_callable() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let inner = pyre_object::listobject::w_list_append_inner as *const () as usize as i64;
        for path in [
            "pyre_object::listobject::w_list_append_inner",
            "pyre_object::w_list_append_inner",
        ] {
            assert_eq!(bindings.get(path), Some(&inner), "missing {path}");
        }
        let object_push = pyre_object::W_ListObject::object_push as *const () as usize as i64;
        assert_eq!(
            bindings.get("pyre_object::listobject::W_ListObject::object_push"),
            Some(&object_push),
            "Charon 3-segment object_push"
        );
        for (path, expected) in [
            (
                "pyre_object::listobject::is_float_strategy_item",
                is_float_strategy_item_word as *const () as usize as i64,
            ),
            (
                "pyre_object::listobject::is_bytes_strategy_item",
                is_bytes_strategy_item_word as *const () as usize as i64,
            ),
            (
                "pyre_object::listobject::is_ascii_strategy_item",
                is_ascii_strategy_item_word as *const () as usize as i64,
            ),
        ] {
            assert_eq!(
                bindings.get(path).copied(),
                Some(occupied_published_addr(path, expected)),
                "{path} must widen the bool before the residual reads a word"
            );
        }
    }

    #[test]
    fn str_dict_probe_and_hash_residuals_use_their_word_abi() {
        crate::typedef::init_typeobjects();
        // This low-level test does not create a JitDriver, which normally
        // registers the frontend's STR layout before residual calls run.
        majit_ir::helper_fnaddr::set_rstr_payload_reader(
            pyre_object::unicodeobject::rstr_payload_word,
        );
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let probe: extern "C" fn(i64, i64, i64) -> i64 = unsafe {
            std::mem::transmute(
                bindings["pyre_object::dictmultiobject::dict_entries_probe_str_trampoline"]
                    as usize,
            )
        };
        let roots = pyre_object::gc_roots::push_roots();
        let base = roots.base();
        let _ = roots.pin_root(pyre_object::w_dict_new());
        let _ = roots.pin_root(pyre_object::w_str_new("issue2506_probe"));
        let _ = roots.pin_root(pyre_object::w_str_new("issue2506_missing"));
        // `dict_entries_probe_str` and `w_dict_getitem_str_object_strategy_hashed`
        // read an `ObjectDictStrategy` table; `getitem_str` below reads the
        // `UnicodeDictStrategy` one.
        let object_slot = base + 3;
        let _ = roots.pin_root(pyre_object::w_dict_new());
        for slot in [base, object_slot] {
            unsafe {
                pyre_object::dictmultiobject::w_dict_setitem_str_no_proxy(
                    roots.get(slot),
                    "issue2506_probe",
                    pyre_object::w_none(),
                );
            }
        }
        unsafe {
            pyre_object::dictmultiobject::w_dict_switch_unicode_to_object_strategy(
                roots.get(object_slot),
            );
        }
        let entries =
            unsafe { pyre_object::dictmultiobject::w_dict_object_storage(roots.get(object_slot)) };
        for (slot, key, expected) in [
            (base + 1, "issue2506_probe", pyre_object::w_none()),
            (base + 2, "issue2506_missing", pyre_object::PY_NULL),
        ] {
            let payload = unsafe { pyre_object::unicodeobject::w_str_storage(roots.get(slot)) };
            let digest = pyre_object::dict_eq_hook::hash_str_hooked_str(payload);
            assert_eq!(digest, crate::builtins::hash_str_bytes(key.as_bytes()));
            assert_eq!(
                probe(entries as *const _ as i64, digest, payload as i64),
                expected as i64
            );
        }
        let module_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = roots.pin_root(pyre_object::dictmultiobject::w_module_dict_new());
        unsafe {
            pyre_object::dictmultiobject::w_dict_setitem_str_no_proxy(
                roots.get(module_slot),
                "issue2506_probe",
                pyre_object::w_none(),
            );
        }
        let pure: extern "C" fn(i64, i64, i64, i64) -> i64 =
            module_dict_getdictvalue_no_unwrapping_pure_word;
        assert_eq!(
            bindings["celldict::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name"],
            module_dict_getdictvalue_no_unwrapping_pure_word as *const () as usize as i64,
        );
        let strategy = unsafe {
            pyre_object::dictmultiobject::w_module_dict_strategy_or_null(roots.get(module_slot))
        };
        assert!(!strategy.is_null());
        let version = unsafe { (*strategy).version as i64 };
        let name = unsafe { pyre_object::unicodeobject::w_str_storage(roots.get(base + 1)) };
        assert_eq!(
            pure(
                strategy as i64,
                version,
                roots.get(module_slot) as i64,
                name as i64
            ),
            pyre_object::w_none() as i64,
        );
        let unicode_getitem: extern "C" fn(i64, i64, i64) -> i64 = unicode_dict_getitem_str_word;
        assert_eq!(
            bindings["dictmultiobject::UnicodeDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::UnicodeDictStrategy>>::getitem_str"],
            unicode_dict_getitem_str_word as *const () as usize as i64,
        );
        let hashed_probe: extern "C" fn(i64, i64, i64) -> i64 =
            w_dict_getitem_str_object_strategy_hashed_word;
        assert_eq!(
            bindings["pyre_object::dictmultiobject::w_dict_getitem_str_object_strategy_hashed"],
            w_dict_getitem_str_object_strategy_hashed_word as *const () as usize as i64,
        );
        let digest = pyre_object::dict_eq_hook::hash_str_hooked_str(name);
        let unicode =
            pyre_object::dictmultiobject::UnicodeDictStrategy::cached() as *const _ as i64;
        assert_eq!(
            unicode_getitem(unicode, roots.get(base) as i64, name as i64),
            pyre_object::w_none() as i64,
        );
        assert_eq!(
            hashed_probe(roots.get(object_slot) as i64, name as i64, digest),
            pyre_object::w_none() as i64,
        );
        let raw_hashed = pyre_object::dictmultiobject::w_dict_getitem_str_object_strategy_hashed
            as *const () as usize as i64;
        assert_ne!(
            bindings["pyre_object::dictmultiobject::w_dict_getitem_str_object_strategy_hashed"],
            raw_hashed,
            "must not publish the Option-returning Rust item"
        );
        for (path, expected) in [
            (
                "dictmultiobject::UnicodeDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::UnicodeDictStrategy>>::getitem_str_hashed",
                unicode_dict_getitem_str_hashed_word as *const () as usize as i64,
            ),
            (
                "dictmultiobject::ObjectDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::ObjectDictStrategy>>::getitem_str",
                object_dict_getitem_str_word as *const () as usize as i64,
            ),
            (
                "dictmultiobject::ObjectDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::dictmultiobject::ObjectDictStrategy>>::getitem_str_hashed",
                object_dict_getitem_str_hashed_word as *const () as usize as i64,
            ),
            (
                "kwargsdict::KwargsDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::kwargsdict::KwargsDictStrategy>>::getitem_str",
                kwargs_dict_getitem_str_word as *const () as usize as i64,
            ),
            (
                "kwargsdict::KwargsDictStrategy::<impl pyre_object::dictmultiobject::DictStrategyMethods<pyre_object::kwargsdict::KwargsDictStrategy>>::getitem_str_hashed",
                kwargs_dict_getitem_str_hashed_word as *const () as usize as i64,
            ),
        ] {
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
        }
    }

    #[test]
    fn dict_lookup_fnaddrs_are_the_one_word_bridges() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "pyre_object::dictmultiobject::w_dict_lookup_int_strategy",
                w_dict_lookup_int_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_dict_lookup_int_strategy",
                w_dict_lookup_int_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::identitydict::w_dict_lookup_identity_strategy",
                w_dict_lookup_identity_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_dict_lookup_identity_strategy",
                w_dict_lookup_identity_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::w_module_dict_lookup_object_entries",
                w_module_dict_lookup_object_entries_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_module_dict_lookup_object_entries",
                w_module_dict_lookup_object_entries_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::w_dict_lookup_bytes_strategy",
                w_dict_lookup_bytes_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_dict_lookup_bytes_strategy",
                w_dict_lookup_bytes_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::w_dict_lookup_unicode_strategy",
                w_dict_lookup_unicode_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::w_dict_lookup_unicode_strategy",
                w_dict_lookup_unicode_strategy_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::dict_entries_probe_object",
                dict_entries_probe_object_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dict_entries_probe_object",
                dict_entries_probe_object_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::dict_entries_probe_str",
                pyre_object::dictmultiobject::dict_entries_probe_str as *const () as usize as i64,
            ),
            (
                "pyre_object::dict_entries_probe_str",
                pyre_object::dictmultiobject::dict_entries_probe_str as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::dict_entries_probe_hashed",
                dict_entries_probe_hashed_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dict_entries_probe_hashed",
                dict_entries_probe_hashed_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dictmultiobject::dict_entries_insert_hashed",
                pyre_object::dictmultiobject::dict_entries_insert_hashed as *const () as usize
                    as i64,
            ),
            (
                "pyre_object::dict_entries_insert_hashed",
                pyre_object::dictmultiobject::dict_entries_insert_hashed as *const () as usize
                    as i64,
            ),
            (
                "pyre_object::dictmultiobject::dict_entries_key_obj_at",
                dict_entries_key_obj_at_word as *const () as usize as i64,
            ),
            (
                "pyre_object::dict_entries_key_obj_at",
                dict_entries_key_obj_at_word as *const () as usize as i64,
            ),
        ] {
            assert_eq!(
                bindings.get(path).copied(),
                Some(occupied_published_addr(path, expected)),
                "missing {path}"
            );
        }
        let raw_lookup =
            pyre_object::dictmultiobject::w_dict_lookup_int_strategy as *const () as usize as i64;
        assert_ne!(
            bindings["pyre_object::dictmultiobject::w_dict_lookup_int_strategy"], raw_lookup,
            "must not publish the Option-returning Rust item"
        );
    }

    #[test]
    fn hash_str_hooked_str_is_registered() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected = pyre_object::dict_eq_hook::hash_str_hooked_str as *const () as usize as i64;
        let published =
            occupied_published_addr("pyre_object::dict_eq_hook::hash_str_hooked_str", expected);
        assert_eq!(
            bindings["pyre_object::dict_eq_hook::hash_str_hooked_str"],
            published
        );
        assert_eq!(bindings["pyre_object::hash_str_hooked_str"], published);

        crate::test_hooks::install_hash_hook();
        let addr = bindings["pyre_object::dict_eq_hook::hash_str_hooked_str"] as usize;
        let hooked_str: extern "C" fn(*mut pyre_object::unicodeobject::Utf8Str) -> i64 =
            unsafe { std::mem::transmute(addr) };
        let key = pyre_object::unicodeobject::prebuilt_str_storage("abc");
        assert_eq!(
            hooked_str(key),
            pyre_object::dict_eq_hook::hash_str_hooked(b"abc".as_ptr(), 3)
        );
    }

    fn assert_rdict_key_word_rows<K, V, S>(bindings: &HashMap<&'static str, i64>)
    where
        K: Copy
            + Eq
            + std::hash::Hash
            + pyre_object::rordereddict::EntryDummy
            + pyre_object::rordereddict::GcRefOffsets
            + pyre_object::rordereddict::Equivalent<K>,
        V: Copy + pyre_object::rordereddict::EntryDummy + pyre_object::rordereddict::GcRefOffsets,
        S: pyre_object::rordereddict::RDictKeyHash<K>,
        (K, V): pyre_object::rordereddict::GcEntriesType,
    {
        let kvsk = [
            std::any::type_name::<K>(),
            std::any::type_name::<V>(),
            std::any::type_name::<S>(),
            std::any::type_name::<K>(),
        ];
        for (template, expected) in [
            (
                "pyre_object::rordereddict::ll_dict_hash_of",
                pyre_object::rordereddict::ll_dict_hash_of::<K, V, S, K> as *const (),
            ),
            (
                "pyre_object::rordereddict::ll_dict_lookup_trampoline",
                super::ll_dict_lookup_trampoline_word::<K, V, S> as *const (),
            ),
            (
                "pyre_object::rordereddict::ll_dict_lookup_store_trampoline",
                super::ll_dict_lookup_store_trampoline_word::<K, V, S> as *const (),
            ),
            (
                "pyre_object::rordereddict::ll_dict_contains_trampoline",
                super::ll_dict_contains_trampoline_word::<K, V, S> as *const (),
            ),
        ] {
            let path = super::interned_residual_inst_path(template, &kvsk);
            assert_eq!(
                bindings.get(path).copied(),
                Some(expected as usize as i64),
                "{path}"
            );
        }
    }

    #[test]
    fn rdict_int_key_residuals_take_the_key_word() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        type K = i64;
        type V = pyre_object::PyObjectRef;
        type S = pyre_object::dictmultiobject::IntKeyHash;
        assert_rdict_key_word_rows::<K, V, S>(&bindings);

        let mut d = pyre_object::dictmultiobject::IntDictStorage::new();
        d.insert(7, 1 as usize as pyre_object::PyObjectRef);
        let hash = pyre_object::rordereddict::ll_dict_hash_of(&d, 7);
        let slot = unsafe {
            super::ll_dict_lookup_trampoline_word(
                &mut d,
                7,
                hash,
                pyre_object::rordereddict::FLAG_LOOKUP,
            )
        };
        assert_eq!(slot, 0);
        assert!(!super::ll_dict_contains_trampoline_word(
            &d,
            pyre_object::rordereddict::ll_dict_hash_of(&d, 8),
            8
        ));
    }

    #[test]
    fn rdict_bytes_key_residuals_take_the_key_word() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        type K = pyre_object::dictmultiobject::BytesKey;
        type V = pyre_object::PyObjectRef;
        type S = pyre_object::dictmultiobject::BytesKeyHash;
        assert_rdict_key_word_rows::<K, V, S>(&bindings);

        let mut d = pyre_object::dictmultiobject::BytesDictStorage::new();
        let present = pyre_object::dictmultiobject::BytesKey(
            pyre_object::bytesobject::alloc_bytes_block(b"A"),
        );
        let missing = pyre_object::dictmultiobject::BytesKey(
            pyre_object::bytesobject::alloc_bytes_block(b"B"),
        );
        d.insert(present, 1 as usize as pyre_object::PyObjectRef);
        let hash = pyre_object::rordereddict::ll_dict_hash_of(&d, present);
        let slot = unsafe {
            super::ll_dict_lookup_trampoline_word(
                &mut d,
                present,
                hash,
                pyre_object::rordereddict::FLAG_LOOKUP,
            )
        };
        assert_eq!(slot, 0);
        assert!(!super::ll_dict_contains_trampoline_word(
            &d,
            pyre_object::rordereddict::ll_dict_hash_of(&d, missing),
            missing
        ));
    }

    #[test]
    fn rdict_identity_set_key_residuals_take_the_key_word() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        type K = pyre_object::setobject::IdentitySetKey;
        type V = ();
        type S = pyre_object::dictmultiobject::CachedObjectDigestBuildHasher;
        assert_rdict_key_word_rows::<K, V, S>(&bindings);

        let kvsk = [
            std::any::type_name::<K>(),
            std::any::type_name::<V>(),
            std::any::type_name::<S>(),
            std::any::type_name::<K>(),
        ];
        type Lookup = unsafe extern "Rust" fn(
            *mut pyre_object::rordereddict::RDict<K, V, S>,
            K,
            u64,
            i64,
        ) -> isize;
        let lookup_store: Lookup = unsafe {
            std::mem::transmute(
                bindings[&super::interned_residual_inst_path(
                    "pyre_object::rordereddict::ll_dict_lookup_store_trampoline",
                    &kvsk,
                )] as usize,
            )
        };
        let lookup: Lookup = unsafe {
            std::mem::transmute(
                bindings[&super::interned_residual_inst_path(
                    "pyre_object::rordereddict::ll_dict_lookup_trampoline",
                    &kvsk,
                )] as usize,
            )
        };

        let present =
            pyre_object::setobject::IdentitySetKey(0x1234_0008usize as pyre_object::PyObjectRef);
        let missing =
            pyre_object::setobject::IdentitySetKey(0x1234_0010usize as pyre_object::PyObjectRef);
        let mut d = pyre_object::setobject::IdentitySetStorage::new();
        d.insert(present, ());
        let present_hash = pyre_object::rordereddict::ll_dict_hash_of(&d, present);
        let missing_hash = pyre_object::rordereddict::ll_dict_hash_of(&d, missing);
        let stored = unsafe {
            lookup_store(
                &mut d,
                present,
                present_hash,
                pyre_object::rordereddict::FLAG_STORE,
            )
        };
        assert_eq!(stored, 0);
        let found = unsafe {
            lookup(
                &mut d,
                present,
                present_hash,
                pyre_object::rordereddict::FLAG_LOOKUP,
            )
        };
        assert_eq!(found, 0);
        let absent = unsafe {
            lookup(
                &mut d,
                missing,
                missing_hash,
                pyre_object::rordereddict::FLAG_LOOKUP,
            )
        };
        assert!(absent < 0);
    }

    #[test]
    fn rdict_identity_key_residuals_take_the_key_word() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        type K = pyre_object::identitydict::IdentityKey;
        type V = pyre_object::PyObjectRef;
        type S = pyre_object::dictmultiobject::CachedObjectDigestBuildHasher;
        assert_rdict_key_word_rows::<K, V, S>(&bindings);
    }

    #[test]
    fn subtype_residual_registers_the_word_abi() {
        // descr.py CallDescr.create_call_stub calls the actual RESULT type
        // before casting to Signed. The trampoline implements that
        // conversion for the word-returning residual ABI; a raw Rust bool
        // function leaves the upper return-register bits undefined on x86.
        let target: extern "C" fn(i64, i64) -> i64 = super::bh_w_type_issubtype;
        let entries = jit_trace_fnaddrs();
        for path in [
            "pyre_object::typeobject::w_type_issubtype",
            "pyre_object::w_type_issubtype",
        ] {
            assert_eq!(
                entries
                    .iter()
                    .find(|(name, _)| *name == path)
                    .map(|(_, addr)| *addr),
                Some(occupied_published_addr(
                    path,
                    target as *const () as usize as i64
                )),
                "{path} must widen the bool before the residual reads a word",
            );
        }
        let flag: extern "C" fn(i64) -> i64 = super::bh_w_type_get_flag_map_or_seq;
        for path in [
            "pyre_object::typeobject::w_type_get_flag_map_or_seq",
            "pyre_object::w_type_get_flag_map_or_seq",
        ] {
            assert_eq!(
                entries
                    .iter()
                    .find(|(name, _)| *name == path)
                    .map(|(_, addr)| *addr),
                Some(occupied_published_addr(
                    path,
                    flag as *const () as usize as i64
                )),
                "{path} must widen the u8 before the residual reads a word",
            );
        }
    }

    #[test]
    fn gc_owns_object_residual_registers_the_word_abi() {
        let target: extern "C" fn(pyre_object::gc_hook::GCREF) -> i64 =
            super::bh_try_gc_owns_object;
        let raw = pyre_object::gc_hook::try_gc_owns_object as *const () as usize as i64;
        let entries = jit_trace_fnaddrs();
        for path in [
            "pyre_object::gc_hook::try_gc_owns_object",
            "pyre_object::try_gc_owns_object",
        ] {
            let bound = entries
                .iter()
                .find(|(name, _)| *name == path)
                .map(|(_, addr)| *addr);
            assert_eq!(
                bound,
                Some(occupied_published_addr(
                    path,
                    target as *const () as usize as i64
                )),
                "{path} must widen the bool before the residual reads a word",
            );
            assert_ne!(
                bound,
                Some(raw),
                "{path} must not publish the raw -> bool target"
            );
        }
    }

    #[test]
    fn jit_trace_fnaddrs_covers_match_signature_binder_leaves() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "pyre_interpreter::argument::mapping_contains",
                crate::argument::mapping_contains as *const () as usize as i64,
            ),
            (
                "argument::mapping_contains",
                crate::argument::mapping_contains as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::argument::setitem_kwargs_dict",
                crate::argument::setitem_kwargs_dict as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::argument::setitem_kwargs_dict_trampoline",
                crate::argument::__majit_call_target_setitem_kwargs_dict_trampoline as *const ()
                    as usize as i64,
            ),
            (
                "pyre_interpreter::argument::setitem_kwargs_dict_general",
                crate::argument::setitem_kwargs_dict_general_jit_abi as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::gateway::Signature::argname_at",
                crate::gateway::Signature::argname_at as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::argument::kwdefaults_finditem_str_at",
                crate::argument::kwdefaults_finditem_str_at_jit_abi as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::argument::kwdefaults_storage_lookup_str_at",
                crate::argument::kwdefaults_storage_lookup_str_at_jit_abi as *const () as usize
                    as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::tuple_copy_boxed_items",
                crate::baseobjspace::tuple_copy_boxed_items as *const () as usize as i64,
            ),
        ] {
            let expected = occupied_published_addr(path, expected);
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
            assert!(
                !is_abi_unsound_argument_residual(expected as usize),
                "{path} must be a checked one-word publisher"
            );
            assert!(
                !is_abi_unsound_result_residual(expected as usize),
                "{path} must be a checked one-word result"
            );
        }
        // The `ArgErr` builders return the error, so the macro's word
        // adapter publishes them.
        for leaf in [
            "match_keywords_posonly_err",
            "match_keywords_multiple_values_err",
            "unknown_kwds_err",
            "unknown_kwds_err_vec",
            "too_many_args_err",
            "match_signature_missing_err",
        ] {
            let path = format!("pyre_interpreter::argument::{leaf}");
            assert!(bindings.contains_key(path.as_str()), "missing {path}");
        }
        let path = "pyre_interpreter::call::funcrun_binding_error";
        assert!(bindings.contains_key(path), "missing {path}");
    }

    #[test]
    fn jit_trace_fnaddrs_covers_codewriter_inline_call_graphs_with_word_abi_bridges() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for (path, expected) in [
            (
                "pyre_interpreter::objspace::descroperation::neg",
                crate::opcode_ops::jit_descroperation_neg as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::invert",
                crate::opcode_ops::jit_descroperation_invert as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::pos",
                crate::opcode_ops::jit_descroperation_pos as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::sub",
                crate::opcode_ops::jit_descroperation_sub as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::sub_impl",
                crate::opcode_ops::jit_descroperation_sub_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::add",
                crate::opcode_ops::jit_descroperation_add as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::add_impl",
                crate::opcode_ops::jit_descroperation_add_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::floordiv",
                crate::opcode_ops::jit_descroperation_floordiv as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::mul",
                crate::opcode_ops::jit_descroperation_mul as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::mul",
                crate::opcode_ops::jit_descroperation_mul as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::mod_",
                crate::opcode_ops::jit_descroperation_mod as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::mod_",
                crate::opcode_ops::jit_descroperation_mod as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::truediv",
                crate::opcode_ops::jit_descroperation_truediv as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::truediv",
                crate::opcode_ops::jit_descroperation_truediv as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::lshift",
                crate::opcode_ops::jit_descroperation_lshift as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::lshift",
                crate::opcode_ops::jit_descroperation_lshift as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::rshift",
                crate::opcode_ops::jit_descroperation_rshift as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::rshift",
                crate::opcode_ops::jit_descroperation_rshift as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::and_",
                crate::opcode_ops::jit_descroperation_and as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::and_",
                crate::opcode_ops::jit_descroperation_and as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::or_",
                crate::opcode_ops::jit_descroperation_or as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::or_",
                crate::opcode_ops::jit_descroperation_or as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::xor",
                crate::opcode_ops::jit_descroperation_xor as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::xor",
                crate::opcode_ops::jit_descroperation_xor as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::iadd_impl",
                crate::opcode_ops::jit_descroperation_iadd_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::isub_impl",
                crate::opcode_ops::jit_descroperation_isub_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::pow",
                crate::opcode_ops::jit_descroperation_pow as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::pow",
                crate::opcode_ops::jit_descroperation_pow as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::inplace_pow",
                crate::opcode_ops::jit_descroperation_inplace_pow as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::mul_impl",
                crate::opcode_ops::jit_descroperation_mul_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::floordiv_impl",
                crate::opcode_ops::jit_descroperation_floordiv_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::mod_impl",
                crate::opcode_ops::jit_descroperation_mod_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::truediv_impl",
                crate::opcode_ops::jit_descroperation_truediv_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::lshift_impl",
                crate::opcode_ops::jit_descroperation_lshift_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::rshift_impl",
                crate::opcode_ops::jit_descroperation_rshift_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::and_impl",
                crate::opcode_ops::jit_descroperation_and_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::or_impl",
                crate::opcode_ops::jit_descroperation_or_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::xor_impl",
                crate::opcode_ops::jit_descroperation_xor_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::matmul_impl",
                crate::opcode_ops::jit_descroperation_matmul_impl as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::opcode_ops::operator_symbol",
                crate::opcode_ops::jit_operator_symbol as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::try_call_special",
                crate::opcode_ops::jit_try_call_special as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::objspace::descroperation::lookup_type_special",
                crate::opcode_ops::jit_lookup_type_special as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::getitem",
                crate::opcode_ops::jit_descroperation_getitem as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::getitem",
                crate::opcode_ops::jit_descroperation_getitem as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::not_",
                crate::opcode_ops::jit_baseobjspace_not_ as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::opcode_ops::binary_value_from_tag",
                crate::opcode_ops::jit_binary_value_from_tag as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::opcode_ops::compare_value_from_tag",
                crate::opcode_ops::jit_compare_value_from_tag as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::is_op",
                crate::opcode_ops::jit_runtime_ops_is_op as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::binary_slice_values",
                crate::opcode_ops::jit_runtime_ops_binary_slice_values as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::build_list_from_arg",
                crate::opcode_ops::jit_runtime_ops_build_list_from_arg as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::type_methods::format_simple_w",
                crate::opcode_ops::jit_type_methods_format_simple_w as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::convert_value",
                crate::opcode_ops::jit_runtime_ops_convert_value as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::set_function_attribute",
                crate::runtime_ops::jit_set_function_attribute as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::load_deref_value",
                crate::runtime_ops::jit_load_deref_value as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::store_deref_value",
                crate::runtime_ops::jit_store_deref_value as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::runtime_ops::raise_exc_unbound",
                crate::runtime_ops::__majit_call_target_raise_exc_unbound as *const () as usize
                    as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::dict_display_setitem",
                crate::opcode_ops::jit_baseobjspace_dict_display_setitem as *const () as usize
                    as i64,
            ),
            (
                "pyre_interpreter::eval::handle_bytecode_except_operation_error",
                eval_handle_bytecode_except_operation_error_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::eval::handle_operation_error_attach_tb",
                eval_handle_operation_error_attach_tb_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::eval::store_name_value_w",
                crate::opcode_ops::jit_eval_store_name_value_w as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::eval::store_global_value_w",
                crate::opcode_ops::jit_eval_store_global_value_w as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::opcode_ops::set_add_value",
                crate::opcode_ops::jit_opcode_ops_set_add_value as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::type_methods::list_extend_items",
                crate::opcode_ops::jit_type_methods_list_extend_items as *const () as usize as i64,
            ),
            (
                "pyframe::PyFrame::get_w_globals",
                pyframe_get_w_globals_word as *const () as usize as i64,
            ),
            (
                "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_global_value",
                pyframe_load_global_value_word as *const () as usize as i64,
            ),
            (
                "pyframe::PyFrame::<impl pyre_interpreter::pyopcode::NamespaceOpcodeHandler<pyre_interpreter::pyframe::PyFrame>>::load_name_value",
                pyframe_load_name_value_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::finditem_str_named",
                finditem_str_named_word as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::baseobjspace::call_method_add",
                crate::opcode_ops::jit_baseobjspace_call_method_add as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::builtins::try_hash_value",
                crate::opcode_ops::jit_builtins_try_hash_value as *const () as usize as i64,
            ),
            (
                "pyre_interpreter::error::exc_cell_w_value",
                crate::error::exc_cell_w_value_jit_abi as *const () as usize as i64,
            ),
        ] {
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
        }

        let bytecode_only_trace_shim =
            crate::executioncontext::bytecode_only_trace_jit_abi as *const () as usize as i64;
        let call_trace_shim =
            crate::executioncontext::call_trace_jit_abi as *const () as usize as i64;
        let run_trace_func_shim =
            crate::executioncontext::run_trace_func_jit_abi as *const () as usize as i64;
        let leave_shim = crate::executioncontext::leave_jit_abi as *const () as usize as i64;
        let leaveframe_trace_shim =
            crate::executioncontext::leaveframe_trace_jit_abi as *const () as usize as i64;
        let bytecode_only_trace_raw: fn(
            &mut crate::executioncontext::ExecutionContext,
            *mut crate::PyFrame,
        ) -> Result<*mut crate::PyFrame, crate::PyError> =
            crate::executioncontext::ExecutionContext::bytecode_only_trace;
        let call_trace_raw: fn(
            &mut crate::executioncontext::ExecutionContext,
            *mut crate::PyFrame,
        ) -> Result<(), crate::PyError> = crate::executioncontext::ExecutionContext::call_trace;
        let run_trace_func_raw: fn(
            &mut crate::executioncontext::ExecutionContext,
            *mut crate::PyFrame,
        ) -> Result<(), crate::PyError> = crate::executioncontext::ExecutionContext::run_trace_func;
        let leave_raw: fn(
            &mut crate::executioncontext::ExecutionContext,
            *mut crate::PyFrame,
            pyre_object::PyObjectRef,
            bool,
        ) -> Result<pyre_object::PyObjectRef, crate::PyError> =
            crate::executioncontext::ExecutionContext::leave;
        let leaveframe_trace_raw: fn(
            &mut crate::executioncontext::ExecutionContext,
            *mut crate::PyFrame,
            pyre_object::PyObjectRef,
        ) -> Result<pyre_object::PyObjectRef, crate::PyError> =
            crate::executioncontext::ExecutionContext::leaveframe_trace;
        let bytecode_only_trace_raw = bytecode_only_trace_raw as *const () as usize as i64;
        let call_trace_raw = call_trace_raw as *const () as usize as i64;
        let run_trace_func_raw = run_trace_func_raw as *const () as usize as i64;
        let leave_raw = leave_raw as *const () as usize as i64;
        let leaveframe_trace_raw = leaveframe_trace_raw as *const () as usize as i64;
        for (path, expected, raw) in [
            (
                "executioncontext::ExecutionContext::bytecode_only_trace",
                bytecode_only_trace_shim,
                bytecode_only_trace_raw,
            ),
            (
                "pyre_interpreter::executioncontext::ExecutionContext::bytecode_only_trace",
                bytecode_only_trace_shim,
                bytecode_only_trace_raw,
            ),
            (
                "pyre_interpreter::ExecutionContext::bytecode_only_trace",
                bytecode_only_trace_shim,
                bytecode_only_trace_raw,
            ),
            (
                "executioncontext::ExecutionContext::call_trace",
                call_trace_shim,
                call_trace_raw,
            ),
            (
                "pyre_interpreter::executioncontext::ExecutionContext::call_trace",
                call_trace_shim,
                call_trace_raw,
            ),
            (
                "pyre_interpreter::ExecutionContext::call_trace",
                call_trace_shim,
                call_trace_raw,
            ),
            (
                "executioncontext::ExecutionContext::run_trace_func",
                run_trace_func_shim,
                run_trace_func_raw,
            ),
            (
                "pyre_interpreter::executioncontext::ExecutionContext::run_trace_func",
                run_trace_func_shim,
                run_trace_func_raw,
            ),
            (
                "pyre_interpreter::ExecutionContext::run_trace_func",
                run_trace_func_shim,
                run_trace_func_raw,
            ),
            (
                "executioncontext::ExecutionContext::leave",
                leave_shim,
                leave_raw,
            ),
            (
                "pyre_interpreter::executioncontext::ExecutionContext::leave",
                leave_shim,
                leave_raw,
            ),
            (
                "pyre_interpreter::ExecutionContext::leave",
                leave_shim,
                leave_raw,
            ),
            (
                "executioncontext::ExecutionContext::leaveframe_trace",
                leaveframe_trace_shim,
                leaveframe_trace_raw,
            ),
            (
                "pyre_interpreter::executioncontext::ExecutionContext::leaveframe_trace",
                leaveframe_trace_shim,
                leaveframe_trace_raw,
            ),
            (
                "pyre_interpreter::ExecutionContext::leaveframe_trace",
                leaveframe_trace_shim,
                leaveframe_trace_raw,
            ),
        ] {
            assert_eq!(bindings.get(path), Some(&expected), "missing {path}");
            assert_ne!(
                bindings.get(path).copied(),
                Some(raw),
                "{path} must not publish the raw Result method"
            );
        }
    }

    /// Each published callee binds the native function under its
    /// crate-relative and its full path. The four field helpers stay
    /// published for a caller that declines to look inside. The three
    /// detached helpers are the pre-context fallback and stay residual.
    #[test]
    fn frame_residuals_bind_the_native_function() {
        use crate::call::{
            charge_recursive_frame, detached_accounted_activation, detached_recursion_depth,
            detached_recursion_state_set, enter_native_dispatch, enter_recursive_frame,
            recursion_accounted_activation, recursion_saved_depth, release_recursive_frame,
            restore_recursive_frame,
        };

        let bindings: std::collections::HashMap<&'static str, i64> =
            jit_trace_fnaddrs().into_iter().collect();
        for (path, target) in [
            (
                "call::enter_recursive_frame",
                enter_recursive_frame as *const (),
            ),
            (
                "call::enter_native_dispatch",
                enter_native_dispatch as *const (),
            ),
            (
                "call::release_recursive_frame",
                release_recursive_frame as *const (),
            ),
            (
                "call::recursion_saved_depth",
                recursion_saved_depth as *const (),
            ),
            (
                "call::recursion_accounted_activation",
                recursion_accounted_activation as *const (),
            ),
            (
                "call::charge_recursive_frame",
                charge_recursive_frame as *const (),
            ),
            (
                "call::restore_recursive_frame",
                restore_recursive_frame as *const (),
            ),
            (
                "call::detached_recursion_depth",
                detached_recursion_depth as *const (),
            ),
            (
                "call::detached_accounted_activation",
                detached_accounted_activation as *const (),
            ),
            (
                "call::detached_recursion_state_set",
                detached_recursion_state_set as *const (),
            ),
        ] {
            let target = target as usize as i64;
            assert_occupied_binding(&bindings, path, target);
            assert_occupied_binding(&bindings, &format!("pyre_interpreter::{path}"), target);
        }
    }

    #[test]
    fn two_distinct_items_sharing_an_address_are_not_alias_spellings() {
        // The pair the leaf-name grouping used to accept.
        assert!(!are_alias_spellings(
            "pyre_interpreter::module::a::type_object",
            "pyre_interpreter::module::b::type_object",
        ));
        // Dropping one segment is not transitive. Each hop is an alias of the
        // middle path, and the endpoints are two functions.
        assert!(are_alias_spellings("crate::a::f", "crate::a::b::f"));
        assert!(are_alias_spellings("crate::a::b::f", "crate::b::f"));
        assert!(!are_alias_spellings("crate::a::f", "crate::b::f"));
        assert!(are_alias_spellings(
            "pyframe::PyFrame::clear_references",
            "pyre_interpreter::PyFrame::clear_references",
        ));
        // Both shapes the registry actually produces.
        assert!(are_alias_spellings(
            "pyre_interpreter::acquire_buffered_lock",
            "pyre_interpreter::module::_io::acquire_buffered_lock",
        ));
        assert!(are_alias_spellings(
            "module::_io::interp_stringio::type_object",
            "pyre_interpreter::module::_io::interp_stringio::type_object",
        ));
        // An inner module's own path beside the re-export the enclosing
        // module publishes: `jit_libffi` defines its cfg-selected bodies in
        // `imp` and re-exports them, and the LLBC carries both spellings.
        assert!(are_alias_spellings(
            "majit_rlib::jit_libffi::imp::exchange_size",
            "majit_rlib::jit_libffi::exchange_size",
        ));
        // Word-ABI wrapper beside the MIR-front residual path it serves.
        assert!(are_alias_spellings(
            "pyre_interpreter::objspace::descroperation::jit_bigint_div",
            "pyre_interpreter::objspace::descroperation::bigint_div",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::objspace::descroperation::jit_bigint_div",
            "pyre_interpreter::objspace::descroperation::bigint_add",
        ));
        // The promoting wrapper and the renamed elidable body share one
        // trampoline, including across the crate-root re-export.
        assert!(are_alias_spellings(
            "pyre_interpreter::baseobjspace::_pure_version_tag",
            "pyre_interpreter::baseobjspace::_orig__pure_version_tag_unlikely_name",
        ));
        assert!(are_alias_spellings(
            "pyre_interpreter::_pure_version_tag",
            "pyre_interpreter::baseobjspace::_orig__pure_version_tag_unlikely_name",
        ));
        // `look_inside_iff` publishes `<name>` and `<name>_trampoline` on
        // the residual wrapper (`rlib/jit.py` `trampoline.__name__`).
        assert!(are_alias_spellings(
            "pyre_interpreter::_pow_mod",
            "pyre_interpreter::_pow_mod_trampoline",
        ));
        assert!(are_alias_spellings(
            "pyre_interpreter::_pow_mod",
            "pyre_interpreter::objspace::descroperation::_pow_mod_trampoline",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::_pow_mod_trampoline",
            "pyre_interpreter::_pow_nomod_trampoline",
        ));
        assert!(are_alias_spellings(
            "pyre_interpreter::baseobjspace::_pure_issubtype",
            "pyre_interpreter::baseobjspace::_orig__pure_issubtype_unlikely_name",
        ));
        assert!(are_alias_spellings(
            "pyre_interpreter::_pure_issubtype",
            "pyre_interpreter::baseobjspace::_orig__pure_issubtype_unlikely_name",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::baseobjspace::_orig_should_not_inline_unlikely_name",
            "pyre_interpreter::baseobjspace::_pure_version_tag",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::baseobjspace::_orig_only",
            "pyre_interpreter::baseobjspace::only",
        ));
        // Two crates cannot re-export one another's item, so identical module
        // paths under different crates are two functions, not two spellings.
        assert!(!are_alias_spellings(
            "pyre_object::module::x::type_object",
            "pyre_interpreter::module::x::type_object",
        ));
        // `pyre_interpreter::module` and `pyre_module::module` are the two
        // halves of one tree, and a builtin module is in one of them.
        assert!(are_alias_spellings(
            "pyre_interpreter::module::_random::Random::genrand32",
            "pyre_module::module::_random::Random::genrand32",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::module::_random::Random::genrand32",
            "pyre_module::module::_random::Random::random",
        ));
        assert!(!are_alias_spellings(
            "pyre_interpreter::x::f",
            "pyre_module::x::f",
        ));
        // A shared tail is not identity. `other::x::f` is not a crate-root
        // glob re-export of `pyre_interpreter`, so an ICF collision with
        // `pyre_interpreter::x::f` must not hide behind this rule.
        assert!(!are_alias_spellings(
            "other::x::f",
            "pyre_interpreter::x::f",
        ));
        // `argument` is a first-level module of this crate but is not in
        // the crate-root glob `pub use` list, so the crate-root spelling
        // is not a re-export of that module's item.
        assert!(!are_alias_spellings(
            "argument::x::f",
            "pyre_interpreter::x::f",
        ));
        let glob = crate_root_glob_reexport_modules();
        assert!(glob.contains(&"pyframe"));
        assert!(!glob.contains(&"argument"));
    }

    #[test]
    fn macro_helper_short_and_remainder_requires_anchoring_full_path() {
        assert!(are_macro_helper_short_and_remainder_of(
            "pyre_interpreter::w_type",
            "typedef::w_type",
            "pyre_interpreter::typedef::w_type",
        ));
        assert!(are_macro_helper_short_and_remainder_of(
            "lltypesystem::rvec::vec_buf_free",
            "majit_rlib::vec_buf_free",
            "majit_rlib::lltypesystem::rvec::vec_buf_free",
        ));
        assert!(!are_macro_helper_short_and_remainder_of(
            "other::w_type",
            "typedef::w_type",
            "pyre_interpreter::typedef::w_type",
        ));
        assert!(!are_macro_helper_short_and_remainder_of(
            "pyre_interpreter::other",
            "typedef::w_type",
            "pyre_interpreter::typedef::w_type",
        ));
        assert!(!are_macro_helper_short_and_remainder_of(
            "pyre_interpreter::w_type",
            "other::w_type",
            "pyre_interpreter::typedef::w_type",
        ));
    }

    #[test]
    fn registered_paths_sharing_an_address_are_alias_spellings() {
        let rows = jit_trace_fnaddrs();
        assert!(!rows.is_empty());
        let collisions: Vec<String> = fnaddr_collisions(&rows)
            .iter()
            .map(|(addr, a, b)| format!("{addr:#x} {a} {b}"))
            .collect();
        assert!(
            collisions.is_empty(),
            "{} pair(s) of unrelated functions on one fnaddr:\n  {}",
            collisions.len(),
            collisions.join("\n  "),
        );
    }

    #[test]
    fn rffi_extern_funcptrs_of_one_libc_symbol_are_alias_spellings() {
        let dup_paths = [
            "majit_rlib::__rffi_fp_dup",
            "majit_rlib::rmmap::__rffi_fp_c_dup",
            "majit_rlib::_rsocket_rffi::posix::__rffi_fp_dup",
            "majit_rlib::rposix::__rffi_fp_c_dup",
        ];
        for (i, a) in dup_paths.iter().enumerate() {
            for b in &dup_paths[i + 1..] {
                assert!(are_alias_spellings(a, b), "{a} and {b} are both libc dup");
            }
        }
        assert!(!are_alias_spellings(
            "majit_rlib::rposix::__rffi_fp_c_dup",
            "majit_rlib::rposix::__rffi_fp_c_dup2",
        ));
        assert!(!are_alias_spellings(
            "majit_rlib::rposix::__rffi_fp_c_dup",
            "other_crate::rposix::__rffi_fp_c_dup",
        ));
        assert!(!are_alias_spellings(
            "majit_rlib::rposix::__rffi_fp_c_close",
            "majit_rlib::_rsocket_rffi::posix::__rffi_fp_socketclose_no_errno",
        ));
        // Occupied merge publishes the descr-word `ccall_*` adapter on the
        // same address as `__rffi_fp_*` of one libc symbol.
        assert!(are_alias_spellings(
            "majit_rlib::__rffi_fp_c_tzset",
            "majit_rlib::ccall_c_tzset",
        ));
        assert!(are_alias_spellings(
            "majit_rlib::rtime::__rffi_fp_c_tzset",
            "majit_rlib::rtime::ccall_c_tzset",
        ));
        assert!(are_alias_spellings(
            "majit_rlib::__rffi_fp_c_tzset",
            "majit_rlib::rtime::ccall_c_tzset",
        ));
        assert!(!are_alias_spellings(
            "majit_rlib::__rffi_fp_c_tzset",
            "majit_rlib::ccall_c_gmtime",
        ));
        assert!(!are_alias_spellings(
            "majit_rlib::rposix::ccall_c_dup",
            "majit_rlib::rposix::__rffi_fp_c_dup2",
        ));
    }

    #[test]
    fn jit_static_pytype_addrs_covers_interpreter_function_types() {
        let bindings: HashMap<&'static str, i64> = jit_static_pytype_addrs().into_iter().collect();

        assert_eq!(
            bindings["function::METHOD_DESCRIPTOR_TYPE"],
            &crate::function::METHOD_DESCRIPTOR_TYPE as *const _ as i64
        );
        assert_eq!(
            bindings["function::METHOD_WRAPPER_TYPE"],
            &crate::function::METHOD_WRAPPER_TYPE as *const _ as i64
        );
        assert_eq!(
            bindings["function::CLASSMETHOD_DESCRIPTOR_TYPE"],
            &crate::function::CLASSMETHOD_DESCRIPTOR_TYPE as *const _ as i64
        );
    }

    #[test]
    fn jit_static_pytype_addrs_covers_frame_type() {
        let expected = &crate::pyframe::FRAME_TYPE as *const _ as i64;
        assert!(
            jit_static_pytype_addrs()
                .into_iter()
                .any(|(_, addr)| addr == expected),
            "FRAME_TYPE must be published as a prebuilt class singleton"
        );
    }

    /// Fieldless enums, `&str` names, and `PyResult` residuals each
    /// publish a trampoline at the signature arity.
    #[test]
    fn helper_fnaddrs_cover_registered_residuals() {
        let cases: &[(&str, &str, u8, &str)] = &[
            (
                "fieldless-compare",
                "pyre_interpreter::objspace::descroperation::compare_slot_rest",
                3,
                "compare_slot_rest must be registered at arity 3",
            ),
            (
                "fieldless-call",
                "pyre_interpreter::call::call_non_function_callable_with_mode",
                4,
                "call_non_function_callable_with_mode must be registered at arity 4",
            ),
            // getattr_miss takes a name (arity 2); builtin_code_call is words only.
            (
                "pyresult-getattr",
                "pyre_interpreter::baseobjspace::object_getattr_miss",
                2,
                "object_getattr_miss must be registered at arity 2",
            ),
            (
                "pyresult-getattr-miss-error",
                "pyre_interpreter::baseobjspace::getattr_miss_error",
                3,
                "getattr_miss_error must be registered at arity 3",
            ),
            (
                "pyresult-getattr-special",
                "pyre_interpreter::baseobjspace::object_getattr_special",
                2,
                "object_getattr_special must be registered at arity 2",
            ),
            (
                "pyresult-local-getdict",
                "pyre_interpreter::module::thread::local_getdict",
                1,
                "local_getdict must be registered at arity 1",
            ),
            (
                "pyresult-builtin",
                "pyre_interpreter::gateway::builtin_code_call",
                2,
                "builtin_code_call must be registered at arity 2",
            ),
        ];
        for &(name, path, arity, msg) in cases {
            let mut hit = false;
            majit_ir::helper_fnaddr::for_each_helper_fnaddr(|row| {
                if row.path == path && row.arity == arity {
                    hit = true;
                }
            });
            assert!(hit, "{name}: {msg}");
        }
    }

    /// The mapdict getter, setter, and `_obj_getdict` are looked inside
    /// (`mapdict.py` `MapdictDictSupport.getdictvalue` / `setdictvalue` and
    /// `_obj_getdict` as `@objectmodel.dont_inline`), so they declare no
    /// residual row; the build publishes their addresses with the other
    /// traced graphs.
    #[test]
    fn helper_fnaddrs_leave_out_the_mapdict_accessors() {
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|row| {
            for path in [
                "pyre_interpreter::objspace::std::mapdict::instance_node_setdictvalue",
                "pyre_interpreter::objspace::std::mapdict::instance_node_getdictvalue",
                "pyre_interpreter::objspace::std::mapdict::_obj_getdict",
            ] {
                assert_ne!(row.path, path);
            }
        });
    }

    #[test]
    fn helper_fnaddrs_cover_sys_exc_info_code() {
        let mut found = false;
        majit_ir::helper_fnaddr::for_each_helper_fnaddr(|row| {
            if row.path == "pyre_interpreter::function::SYS_EXC_INFO_CODE" && row.arity == 0 {
                found = true;
            }
        });
        assert!(
            found,
            "SYS_EXC_INFO_CODE getter must be registered at arity 0"
        );
    }

    /// The driver tracer enters `getattr_impl`, `object_setattr`,
    /// `object_delattr`, `funccall_valuestack` and the code name getters only
    /// while each cold call in them has an address.
    #[test]
    fn cold_callees_of_entered_bodies_are_published() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for path in [
            "pyre_interpreter::baseobjspace::getattr_miss_error",
            "pyre_interpreter::baseobjspace::object_getattribute_miss_error",
            "pyre_interpreter::baseobjspace::raiseattrerror",
            "pyre_interpreter::module::sys::vm::exc_info_direct",
            "pyre_interpreter::pycode::newtext_code_name",
            "pyre_interpreter::pycode::newtext_code_qualname",
        ] {
            let addr = helper_adapter_by_path()
                .get(path)
                .or_else(|| bindings.get(path));
            assert!(addr.is_some_and(|&addr| addr != 0), "{path} has no address");
        }
    }

    /// The struct-keyed table names each class exactly once, and names
    /// the same address its static-keyed sibling does.
    ///
    /// Injectivity is the whole point of this key rather than a nicety.
    /// It is what the rendered `<module>::<Impl>::PYTYPE` spelling lacks —
    /// every trait impl in a module flattens onto it — and it is also what
    /// `patch_static_addr_constants` needs to re-pair the right address
    /// across the build/run boundary, where a shared key pairs the wrong
    /// one instead of merely failing to lower. `rpython`'s own object ->
    /// name layer holds itself to this: `translator/gensupp.py`'s
    /// `NameManager.uniquename` numbers a colliding basename rather than
    /// letting two objects share it.
    #[test]
    fn the_struct_keyed_pytype_table_names_each_class_exactly_once() {
        let rows = pyre_class_pytype_by_struct_addrs();
        let by_path: HashMap<&'static str, i64> = pyre_class_pytype_addrs().into_iter().collect();

        assert!(
            !rows.is_empty(),
            "no `#[pyre_class]` descriptor was registered at all, so this \
             table cannot be read as empty-because-correct"
        );

        let mut seen: HashMap<&'static str, i64> = HashMap::new();
        for (struct_path, addr) in &rows {
            if let Some(first) = seen.insert(struct_path, *addr) {
                panic!(
                    "{struct_path} appears twice (addresses {first:#x} and \
                     {addr:#x}); the key must name one type, or the \
                     build/run re-pairing binds whichever row it meets last"
                );
            }
            assert_ne!(*addr, 0, "{struct_path} has no address");
        }
        assert_eq!(
            seen.len(),
            by_path.len(),
            "the struct-keyed and static-keyed tables describe the same \
             classes, so they must have the same length"
        );

        // Every address here is one the static-keyed table also carries:
        // the two are two keys on one set of singletons, not two sets.
        let addrs_by_static: std::collections::HashSet<i64> = by_path.values().copied().collect();
        for (struct_path, addr) in &rows {
            assert!(
                addrs_by_static.contains(addr),
                "{struct_path} binds {addr:#x}, which no `pytype_path` row \
                 names; the two tables have drifted apart"
            );
        }
    }

    /// A struct path is not its `PyType` static's path, and the pair is
    /// what lets a reader join on either.
    ///
    /// Pinned because the macro derives both from `module_path!()` and a
    /// `stringify!`, so a refactor that made them coincide would leave the
    /// join silently reading the wrong column.
    #[test]
    fn the_struct_path_and_the_pytype_path_name_different_items() {
        let mut checked = 0usize;
        pyre_object::lltype::for_each_class_descriptor(|d| {
            assert_ne!(
                d.struct_path, d.pytype_path,
                "{} names the type and the static identically",
                d.pyname
            );
            let (struct_mod, _) = d.struct_path.rsplit_once("::").expect("a qualified path");
            let (pytype_mod, _) = d.pytype_path.rsplit_once("::").expect("a qualified path");
            assert_eq!(
                struct_mod, pytype_mod,
                "{}'s type and static disagree about their module; the \
                 translator resolves the static through the type, so they \
                 have to be co-located",
                d.pyname
            );
            checked += 1;
        });
        assert!(checked > 0, "no descriptor was visited");
    }

    /// Every `#[pyre_class]` TypeIdCell is in `jit_static_ref_addrs` under
    /// the path Charon puts on the Global place, at the cell's address.
    /// A missing row leaves `Place::Global` as a nullary Call on the
    /// static's path (`flowcontext.py` `FlowContext.find_global`).
    #[test]
    fn jit_static_ref_addrs_covers_every_pyre_class_typeidcell() {
        let harvest = pyre_class_typeidcell_addrs();
        let bindings: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();

        assert!(
            !harvest.is_empty(),
            "no `#[pyre_class]` TypeIdCell was harvested at all, so this \
             table cannot be read as empty-because-correct"
        );

        let mut seen: HashMap<&'static str, i64> = HashMap::new();
        for (path, addr) in &harvest {
            if let Some(first) = seen.insert(*path, *addr) {
                panic!(
                    "{path} appears twice (addresses {first:#x} and \
                     {addr:#x}); the key must name one cell, or the \
                     Global place binds whichever row it meets last"
                );
            }
            assert_ne!(*addr, 0, "{path} has no address");
            assert_eq!(
                bindings.get(path).copied(),
                Some(*addr),
                "{path} is harvested at {addr:#x} but `jit_static_ref_addrs` \
                 does not bind that address"
            );
        }

        let mut checked = 0usize;
        pyre_object::lltype::for_each_class_descriptor(|d| {
            let addr = d.gc_type_id as *const _ as i64;
            assert_eq!(
                seen.get(d.gc_type_id_path).copied(),
                Some(addr),
                "{} ({}) is not in `pyre_class_typeidcell_addrs` at the \
                 cell's address",
                d.pyname,
                d.gc_type_id_path
            );
            checked += 1;
        });
        assert_eq!(
            checked,
            harvest.len(),
            "every descriptor must yield exactly one TypeIdCell row"
        );
    }

    #[test]
    fn jit_static_memo_addrs_default_encoding_utf8() {
        let row = jit_static_memo_addrs()
            .into_iter()
            .find(|(_, key, _, _, _)| *key == "builtins::DEFAULT_ENCODING")
            .expect("builtins::DEFAULT_ENCODING memo row");
        assert_eq!(row.0, PREBUILT_TEXT_GET_CALLEE);
        assert_eq!(row.2, vec![MemoArg::Str("utf-8")]);
        assert_eq!(
            row.3,
            crate::builtins::DEFAULT_ENCODING.get(crate::builtins::DEFAULT_ENCODING_TEXT) as i64
        );
        assert_eq!(
            row.4,
            encode_memo_row_name(
                PREBUILT_TEXT_GET_CALLEE,
                "builtins::DEFAULT_ENCODING",
                &[MemoArg::Str("utf-8")]
            )
        );
        let refs: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();
        assert_eq!(
            refs["builtins::DEFAULT_ENCODING"],
            &crate::builtins::DEFAULT_ENCODING as *const _ as i64
        );
        assert!(jit_static_identity_ref_keys().contains(&"builtins::DEFAULT_ENCODING"));
    }

    #[test]
    fn jit_static_memo_row_name_production_utf8() {
        assert_eq!(
            encode_memo_row_name(
                PREBUILT_TEXT_GET_CALLEE,
                "builtins::DEFAULT_ENCODING",
                &[MemoArg::Str("utf-8")]
            ),
            format!(
                "c{}:{PREBUILT_TEXT_GET_CALLEE}|builtins::DEFAULT_ENCODING(s5:utf-8)",
                PREBUILT_TEXT_GET_CALLEE.len()
            )
        );
    }

    #[test]
    fn jit_static_memo_row_name_empty_args() {
        assert_eq!(
            encode_memo_row_name("callee", "key", &[]),
            "c6:callee|key()"
        );
    }

    #[test]
    fn jit_static_memo_row_name_is_injective_in_the_arg_tuple() {
        let combined = encode_memo_row_name("callee", "key", &[MemoArg::Str("a,\"b)")]);
        let split =
            encode_memo_row_name("callee", "key", &[MemoArg::Str("a"), MemoArg::Str("\"b)")]);
        assert_eq!(combined, "c6:callee|key(s5:a,\"b))");
        assert_eq!(split, "c6:callee|key(s1:a,s3:\"b))");
        assert_ne!(combined, split);
        let comma_paren = encode_memo_row_name("callee", "key", &[MemoArg::Str("a,b)")]);
        let split_paren =
            encode_memo_row_name("callee", "key", &[MemoArg::Str("a"), MemoArg::Str("b)")]);
        assert_eq!(comma_paren, "c6:callee|key(s4:a,b))");
        assert_eq!(split_paren, "c6:callee|key(s1:a,s2:b))");
        assert_ne!(comma_paren, split_paren);
    }

    #[test]
    fn jit_static_memo_row_name_is_injective_across_arg_kinds_and_callee() {
        let str_one = encode_memo_row_name("callee", "key", &[MemoArg::Str("1")]);
        let int_one = encode_memo_row_name("callee", "key", &[MemoArg::Int(1)]);
        let bool_true = encode_memo_row_name("callee", "key", &[MemoArg::Bool(true)]);
        assert_eq!(str_one, "c6:callee|key(s1:1)");
        assert_eq!(int_one, "c6:callee|key(i1)");
        assert_eq!(bool_true, "c6:callee|key(b1)");
        assert_ne!(str_one, int_one);
        assert_ne!(str_one, bool_true);
        assert_ne!(int_one, bool_true);
        let other = encode_memo_row_name("other", "key", &[MemoArg::Str("1")]);
        assert_eq!(other, "c5:other|key(s1:1)");
        assert_ne!(str_one, other);
        let umax = encode_memo_row_name("callee", "key", &[MemoArg::Int(u64::MAX as i128)]);
        let minus_one = encode_memo_row_name("callee", "key", &[MemoArg::Int(-1)]);
        assert_eq!(umax, "c6:callee|key(i18446744073709551615)");
        assert_eq!(minus_one, "c6:callee|key(i-1)");
        assert_ne!(umax, minus_one);
    }

    #[test]
    fn jit_static_ref_addrs_covers_live_dict_strategy_holders() {
        let bindings: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();

        assert_eq!(
            bindings["dictmultiobject::OBJECT_DICT_STRATEGY_REF"],
            pyre_object::dictmultiobject::object_dict_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["identitydict::IDENTITY_DICT_STRATEGY_REF"],
            pyre_object::identitydict::identity_dict_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["kwargsdict::KWARGS_DICT_STRATEGY_REF"],
            pyre_object::kwargsdict::kwargs_dict_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["objspace::std::mapdict::MAP_DICT_STRATEGY_REF"],
            crate::objspace::std::mapdict::map_dict_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["objspace::std::mapdict::TERMINATOR_FOR_DICTS"],
            crate::objspace::std::mapdict::terminator_for_dicts_payload_addr()
        );
        assert_eq!(
            bindings["nestedscope::dummy_family::DUMMY_FAMILY"],
            pyre_object::nestedscope::dummy_family_payload_addr()
        );
        assert_eq!(
            bindings["object_array::PREBUILT_EMPTY_OBJECT_ARRAY"],
            pyre_object::object_array::prebuilt_empty_object_array() as i64
        );
        assert_eq!(
            bindings["type_methods::DICT_INIT_DEFAULTS"],
            crate::type_methods::dict_init_defaults() as i64
        );
        assert_eq!(
            bindings["typedef::SET_INIT_DEFAULTS"],
            crate::typedef::set_init_defaults() as i64
        );
        assert_eq!(
            bindings["typedef::COUNT_INIT_DEFAULTS"],
            crate::typedef::count_init_defaults() as i64
        );
        assert_eq!(
            bindings["typedef::REPEAT_INIT_DEFAULTS"],
            crate::typedef::repeat_init_defaults() as i64
        );
        assert_eq!(
            bindings["typedef::PERMUTATIONS_INIT_DEFAULTS"],
            crate::typedef::permutations_init_defaults() as i64
        );
        assert_eq!(
            bindings["typedef::GROUPBY_INIT_DEFAULTS"],
            crate::typedef::groupby_init_defaults() as i64
        );
        assert_eq!(
            bindings["lowlevel_string::PREBUILT_EMPTY_STR"],
            pyre_object::lowlevel_string::emptystrfun() as i64
        );
        assert_eq!(
            bindings["unicodeobject::EMPTY_SINGLETON"],
            pyre_object::unicodeobject::w_str_empty() as i64
        );
        assert_eq!(
            bindings["objspace::std::classdict::CLASS_DICT_STRATEGY_REF"],
            crate::objspace::std::classdict::class_dict_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::OBJECT_SET_STRATEGY_REF"],
            pyre_object::setobject::object_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::EMPTY_SET_STRATEGY_REF"],
            pyre_object::setobject::empty_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::INTEGER_SET_STRATEGY_REF"],
            pyre_object::setobject::integer_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::BYTES_SET_STRATEGY_REF"],
            pyre_object::setobject::bytes_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::ASCII_SET_STRATEGY_REF"],
            pyre_object::setobject::ascii_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::IDENTITY_SET_STRATEGY_REF"],
            pyre_object::setobject::identity_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::EMPTY_SET_STRATEGY"],
            pyre_object::setobject::empty_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::OBJECT_SET_STRATEGY"],
            pyre_object::setobject::object_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::INTEGER_SET_STRATEGY"],
            pyre_object::setobject::integer_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::BYTES_SET_STRATEGY"],
            pyre_object::setobject::bytes_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::ASCII_SET_STRATEGY"],
            pyre_object::setobject::ascii_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["setobject::IDENTITY_SET_STRATEGY"],
            pyre_object::setobject::identity_set_strategy_ref() as *const _ as i64
        );
        assert_eq!(
            bindings["stack_check::PYRE_STACKTOOBIG"],
            &crate::stack_check::PYRE_STACKTOOBIG as *const _ as i64
        );
        assert_eq!(
            bindings["pyobject::OBJECT_LAYOUT"],
            pyre_object::object_layout_static_addr() as i64
        );
    }

    /// A zero-sized strategy static's row is its `*_REF` holder, the
    /// prebuilt `space.fromcache(StrategyCls)` GC object. A receiver
    /// constant baked from the ZST's own address has no GC header, and
    /// major marking reads one.
    #[test]
    fn jit_static_ref_addrs_zst_strategy_rows_name_their_holder() {
        let bindings: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();
        let zst_rows = [
            "setobject::OBJECT_SET_STRATEGY",
            "setobject::EMPTY_SET_STRATEGY",
            "setobject::INTEGER_SET_STRATEGY",
            "setobject::BYTES_SET_STRATEGY",
            "setobject::ASCII_SET_STRATEGY",
            "setobject::IDENTITY_SET_STRATEGY",
        ];
        for name in zst_rows {
            let holder = format!("{name}_REF");
            assert_eq!(
                bindings.get(name),
                bindings.get(holder.as_str()),
                "{name} must bind the address of its holder {holder}"
            );
            assert_eq!(
                bindings[name] as usize % std::mem::align_of::<usize>(),
                0,
                "{name} is not word-aligned"
            );
        }
    }

    #[test]
    fn jit_static_ref_addrs_covers_rbigint_holder() {
        let bindings: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();
        assert_eq!(
            bindings["rbigint::HOLDER"],
            &majit_rlib::rbigint::HOLDER as *const _ as i64
        );
        assert_eq!(
            bindings["rbigint::NULLRBIGINT"],
            majit_rlib::rbigint::nullrbigint_payload() as i64
        );
        assert_eq!(
            bindings["rbigint::ONERBIGINT"],
            majit_rlib::rbigint::onerbigint_payload() as i64
        );
        assert_eq!(
            bindings["rbigint::ONENEGATIVERBIGINT"],
            majit_rlib::rbigint::onenegativerbigint_payload() as i64
        );
        assert_eq!(
            bindings["rbigint::FIVERBIGINT"],
            majit_rlib::rbigint::fiverbigint_payload() as i64
        );
    }

    #[test]
    fn jit_static_ref_addrs_covers_fromcache_instances() {
        let bindings: HashMap<&'static str, i64> = jit_static_ref_addrs().into_iter().collect();
        for (name, addr) in crate::baseobjspace::object_space().immortal_ptr_fields() {
            assert_eq!(bindings.get(name).copied(), Some(addr), "{name}");
        }
        for cls in crate::baseobjspace::SpaceCacheClass::ALL {
            let inst = crate::baseobjspace::object_space().fromcache(cls);
            assert_eq!(
                bindings.get(cls.jit_ref_name()).copied(),
                Some(inst.live_addr()),
                "{}",
                cls.jit_ref_name()
            );
            for (name, addr) in inst.immortal_ptr_fields() {
                assert_eq!(bindings.get(name).copied(), Some(addr), "{name}");
            }
        }
        assert_eq!(
            bindings["objspace::std::classdict::CLASS_DICT_STRATEGY_REF"],
            crate::objspace::std::classdict::class_dict_strategy_ref() as *const _ as i64
        );
    }

    #[test]
    fn dyn_impl_key_matches_whole_path_segments_only() {
        assert!(dyn_impl_key_matches("a::b::Ty", "a::b::Ty"));
        assert!(dyn_impl_key_matches("b::Ty", "a::b::Ty"));
        assert!(dyn_impl_key_matches("a::b::Ty", "b::Ty"));
        assert!(!dyn_impl_key_matches("a::b::MyTy", "Ty"));
        assert!(!dyn_impl_key_matches("Ty", "a::b::MyTy"));
        assert!(!dyn_impl_key_matches("", "a::b::Ty"));
        assert!(!dyn_impl_key_matches("a::c::Ty", "b::Ty"));
    }

    #[test]
    fn dyn_impl_vtables_are_nonnull_and_named_by_impl() {
        let tables = dyn_impl_vtables();
        assert!(
            !tables.is_empty(),
            "distributed_slice of DictStrategyMethods/SetStrategy impls is empty"
        );
        let mut seen = std::collections::BTreeSet::new();
        for entry in tables {
            assert!(!entry.vtable.is_null(), "{}", entry.impl_key);
            assert!(entry.trait_leaf == "SetStrategy", "{}", entry.trait_leaf);
            assert!(
                seen.insert(entry.impl_key),
                "duplicate impl_key {}",
                entry.impl_key
            );
        }
        for leaf in ["IntegerSetStrategy"] {
            assert!(
                tables.iter().any(|e| e.impl_key.ends_with(leaf)),
                "{leaf} not registered"
            );
        }
    }

    #[test]
    fn live_strategy_holder_vtable_matches_registered() {
        let set_cases: &[(&str, *const ())] = &[
            (
                "ObjectSetStrategy",
                pyre_object::lltype::fat_vtable_word(
                    pyre_object::setobject::object_set_strategy_ref().imp,
                ),
            ),
            (
                "IntegerSetStrategy",
                pyre_object::lltype::fat_vtable_word(
                    pyre_object::setobject::integer_set_strategy_ref().imp,
                ),
            ),
        ];
        for (leaf, live) in set_cases {
            let registered = dyn_impl_vtable_for(leaf, "SetStrategy")
                .unwrap_or_else(|| panic!("{leaf} not registered"));
            assert_eq!(*live, registered, "{leaf}");
        }
    }

    /// Every `#[pyre_methods]` `type_object()` accessor publishes its residual
    /// address.  Both the crate-qualified path (the residual `FunctionPath`)
    /// and the crate-stripped alias resolve to the accessor.
    #[test]
    fn jit_trace_fnaddrs_covers_deque_iter_type_object_residual() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected =
            crate::module::_collections::deque_iter::type_object as *const () as usize as i64;

        assert_eq!(
            bindings["pyre_interpreter::module::_collections::deque_iter::type_object"],
            expected
        );
        assert_eq!(
            bindings["module::_collections::deque_iter::type_object"],
            expected
        );
    }

    /// `mapdict_mixin_access!` publishes each slot at the FunDecl path
    /// `discover_fnptr_field_families` registers, and the address is the
    /// vtable word (`getfunctionptr` / `CallControl.get_jitcode` /
    /// `bytecode_for_address`).
    #[test]
    fn jit_trace_fnaddrs_publishes_mapdict_access_slot_words() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let qualified = "pyre_object::objectobject::W_OBJECT_OBJECT_MAPDICT_ACCESS::getclass";
        let stripped = "objectobject::W_OBJECT_OBJECT_MAPDICT_ACCESS::getclass";
        let mut registry_addr = None;
        pyre_object::mapdict::for_each_mapdict_access_fnaddr(|path, addr| {
            if path == qualified {
                registry_addr = Some(addr as i64);
            }
        });
        let slot = registry_addr.expect(qualified);
        assert_eq!(
            bindings[qualified], slot,
            "{qualified} must be the getclass slot word"
        );
        assert_eq!(
            bindings[stripped], slot,
            "{stripped} must equal the translator member path"
        );
        let field_word =
            pyre_object::objectobject::W_OBJECT_OBJECT_MAPDICT_ACCESS.getclass as usize as i64;
        assert_eq!(
            slot, field_word,
            "registry capture must equal the static field"
        );
        for field in ["get_map", "set_map", "get_storage", "set_storage"] {
            let path =
                format!("pyre_object::objectobject::W_OBJECT_OBJECT_MAPDICT_ACCESS::{field}");
            assert!(
                bindings.contains_key(path.as_str()),
                "{path} must publish from the same carrier"
            );
        }
        let shared = "pyre_object::mapdict::base_user_class_mapdict_getclass";
        let shared_stripped = "mapdict::base_user_class_mapdict_getclass";
        let shared_addr =
            pyre_object::mapdict::base_user_class_mapdict_getclass as *const () as usize as i64;
        assert_eq!(
            bindings[shared], shared_addr,
            "{shared} must be the shared getclass FunDecl"
        );
        assert_eq!(
            bindings[shared_stripped], shared_addr,
            "{shared_stripped} must equal the translator member path"
        );
        assert!(
            !bindings
                .contains_key("pyre_object::bytesobject::W_BYTES_USER_MAPDICT_ACCESS::getclass"),
            "default-arm carriers must not publish a per-carrier getclass path"
        );
    }

    /// Direct object-key callback items (`space_*`)
    /// bind at the FunDecl path and the crate-stripped alias, as the table
    /// field (`getfunctionptr` / `bytecode_for_address`).
    #[test]
    fn jit_trace_fnaddrs_publishes_object_callback_direct_items() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let items = [
            (
                "pyre_object::dict_callbacks::space_eq_w",
                "dict_callbacks::space_eq_w",
                pyre_object::dict_callbacks::space_eq_w as *const () as usize as i64,
            ),
            (
                "pyre_object::dict_callbacks::space_hash_w",
                "dict_callbacks::space_hash_w",
                pyre_object::dict_callbacks::space_hash_w as *const () as usize as i64,
            ),
        ];
        for (qualified, stripped, direct) in items {
            assert_eq!(
                bindings[qualified], direct,
                "{qualified} must be the direct fn item"
            );
            assert_eq!(
                bindings[stripped], direct,
                "{stripped} must equal the crate-stripped alias"
            );
        }
    }

    /// Every `BUILTIN_WRAPPER_DESCRIPTORS` member must carry the
    /// `__majit_wrap_` leaf.  That prefix is how
    /// `CallControl::compute_builtin_wrapper_indirect_graphs` populates the
    /// `BuiltinCode.func` PBC family, and the family is what seeds the
    /// codewriter BFS and materialises a jitcode per member.  A descriptor
    /// spelled any other way still publishes an address and still binds at
    /// runtime, so nothing fails — it simply joins no family, gets no
    /// jitcode, and leaves every indirect site that would dispatch to it
    /// residual.
    ///
    /// `descr_typecheck_fget_getdictscope` was spelled that way, and the
    /// `f_locals` getset was what it cost: the walker reached the gateway as
    /// a residual `CallMayForce` and escaped, so the
    /// `jit_force_virtualizable` the gateway carries was never deleted from a
    /// looked-inside copy.
    ///
    /// `__majit_fastfunc_2_` is the same leaf for the `BuiltinCode.fastfunc_2`
    /// family (`compute_builtin_fastfunc_2_indirect_graphs`).
    #[test]
    fn every_builtin_wrapper_descriptor_carries_the_family_prefix() {
        let mut paths: Vec<(&str, &str)> = Vec::new();
        crate::gateway::for_each_builtin_wrapper_descriptor(|wrapper| {
            paths.push(("__majit_wrap_", wrapper.path));
        });
        crate::gateway::for_each_builtin_fastfunc_2_descriptor(|descr| {
            paths.push(("__majit_fastfunc_2_", descr.path));
        });
        paths.retain(|(prefix, path)| {
            !path
                .rsplit("::")
                .next()
                .is_some_and(|leaf| leaf.starts_with(prefix))
        });
        assert!(
            paths.is_empty(),
            "these descriptors cannot join their BuiltinCode PBC family, so \
             they get no jitcode; (family prefix, path): {paths:?}",
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_w_code_get_w_globals() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected = pyre_object::dictmultiobject::__majit_call_target_w_dict_setitem_str_hashed_w
            as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::dictmultiobject::w_dict_setitem_str_hashed_w"],
            expected,
        );
        let drop_expected =
            pyre_object::gc_roots::root_scope_drop_in_place_jit_abi as *const () as usize as i64;
        assert_eq!(
            bindings["gc_roots::RootScope::drop_in_place"],
            drop_expected,
        );
        // Word bridges sit on the adapters' own paths. Methods that keep
        // main's `dont_look_inside*` leave that path to the trampoline.
        // Adapters that carry the attribute publish the descr-word
        // trampoline on the occupied slot (`occupied_published_addr`).
        let word_bridges: [(&str, *const ()); 5] = [
            (
                "pyre_object::gc_roots::push_roots",
                pyre_object::gc_roots::push_roots_jit_abi as *const (),
            ),
            (
                "pyre_object::gc_roots::root_scope_close_word",
                pyre_object::gc_roots::root_scope_close_word as *const (),
            ),
            (
                "pyre_object::gc_roots::root_scope_pin_root_jit_abi",
                pyre_object::gc_roots::root_scope_pin_root_jit_abi as *const (),
            ),
            (
                "pyre_object::gc_roots::root_scope_get_jit_abi",
                pyre_object::gc_roots::root_scope_get_jit_abi as *const (),
            ),
            (
                "gc_roots::RootScope::base",
                pyre_object::gc_roots::root_scope_base_jit_abi as *const (),
            ),
        ];
        for (path, bridge) in word_bridges {
            assert_occupied_binding(&bindings, path, bridge as usize as i64);
        }
        assert_occupied_binding(
            &bindings,
            "pyre_interpreter::pycode::w_code_get_w_globals",
            crate::pycode::w_code_get_w_globals as *const () as usize as i64,
        );
        assert_occupied_binding(
            &bindings,
            "pyre_object::typeobject::w_type_is_cpython_immutabletype",
            super::bh_w_type_is_cpython_immutabletype as *const () as usize as i64,
        );
        assert_occupied_binding(
            &bindings,
            "pyre_object::typeobject::w_type_get_flag_map_or_seq",
            super::bh_w_type_get_flag_map_or_seq as *const () as usize as i64,
        );
        assert_occupied_binding(
            &bindings,
            "pyre_object::w_type_get_flag_map_or_seq",
            super::bh_w_type_get_flag_map_or_seq as *const () as usize as i64,
        );
        assert_occupied_binding(
            &bindings,
            "bytecode::oparg::LoadAttr::name_idx",
            super::bh_load_attr_name_idx as *const () as usize as i64,
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_dict_getitem_str_hashed_w() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected = pyre_object::dictmultiobject::__majit_call_target_w_dict_getitem_str_hashed_w
            as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::dictmultiobject::w_dict_getitem_str_hashed_w"],
            expected,
        );
        assert_eq!(
            bindings["pyre_object::w_dict_getitem_str_hashed_w"],
            expected
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_root_scope_publish_one() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected =
            pyre_object::gc_roots::__majit_call_target_publish_one_at as *const () as usize as i64;
        assert_eq!(bindings["pyre_object::gc_roots::publish_one_at"], expected);
        assert_eq!(bindings["pyre_object::publish_one_at"], expected);
        let normalize =
            pyre_object::gc_roots::__majit_call_target_normalize_at as *const () as usize as i64;
        assert_eq!(bindings["pyre_object::gc_roots::normalize_at"], normalize);
    }

    #[test]
    fn jit_trace_fnaddrs_covers_w_code_getname_w() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected = crate::pycode::w_code_getname_w as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::pycode::w_code_getname_w"],
            expected,
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_int_bit_length_gateway_wrapper() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected =
            crate::typedef::__majit_wrap_int_descr_bit_length as *const () as usize as i64;

        assert_eq!(
            bindings["pyre_interpreter::typedef::__majit_wrap_int_descr_bit_length"],
            expected,
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_raw_run_activation() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let mut found: Option<(&'static str, i64)> = None;
        crate::gateway::for_each_builtin_activation_descriptor(|activation| {
            if activation.path.ends_with("::__run_readbuffer_encode") {
                found = Some((activation.path, activation.run as *const () as usize as i64));
            }
        });
        let (full_path, expected) = found.expect("readbuffer_encode activation is in the census");
        assert_eq!(bindings[full_path], expected);
        assert_eq!(
            bindings["module::_codecs::__run_readbuffer_encode"],
            expected,
        );
        assert!(
            is_abi_unsound_result_residual(expected as usize),
            "{full_path} is a raw __run_* with a Result<*mut T, E> return"
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_str_and_bytes_contains_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let str_contains = occupied_published_addr(
            "pyre_object::unicodeobject::jit_str_contains",
            pyre_object::unicodeobject::jit_str_contains as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::unicodeobject::jit_str_contains"],
            str_contains
        );
        assert_eq!(bindings["pyre_object::jit_str_contains"], str_contains);
        let startswith = occupied_published_addr(
            "pyre_object::unicodeobject::jit_str_startswith",
            pyre_object::unicodeobject::jit_str_startswith as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::unicodeobject::jit_str_startswith"],
            startswith
        );
        assert_eq!(bindings["pyre_object::jit_str_startswith"], startswith);
        let endswith = occupied_published_addr(
            "pyre_object::unicodeobject::jit_str_endswith",
            pyre_object::unicodeobject::jit_str_endswith as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::unicodeobject::jit_str_endswith"],
            endswith
        );
        assert_eq!(bindings["pyre_object::jit_str_endswith"], endswith);
        let bytes_contains = occupied_published_addr(
            "pyre_object::bytesobject::jit_bytes_contains",
            pyre_object::bytesobject::jit_bytes_contains as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::bytesobject::jit_bytes_contains"],
            bytes_contains
        );
        assert_eq!(bindings["pyre_object::jit_bytes_contains"], bytes_contains);
        let bytes_byte = occupied_published_addr(
            "pyre_object::bytesobject::jit_bytes_contains_byte",
            pyre_object::bytesobject::jit_bytes_contains_byte as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::bytesobject::jit_bytes_contains_byte"],
            bytes_byte
        );
        assert_eq!(bindings["pyre_object::jit_bytes_contains_byte"], bytes_byte);
        let list_int = occupied_published_addr(
            "pyre_interpreter::listobject::jit_list_contains_int",
            crate::listobject::jit_list_contains_int as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::listobject::jit_list_contains_int"],
            list_int
        );
        assert_eq!(
            bindings["pyre_interpreter::jit_list_contains_int"],
            list_int
        );
        let set_int = occupied_published_addr(
            "pyre_object::setobject::jit_int_set_has_key",
            pyre_object::setobject::jit_int_set_has_key as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::setobject::jit_int_set_has_key"],
            set_int
        );
        assert_eq!(bindings["pyre_object::jit_int_set_has_key"], set_int);
    }

    #[test]
    fn jit_trace_fnaddrs_covers_generated_runtime_helper_families() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let callable3 =
            crate::runtime_ops::callable_call_helper(3).expect("callable helper") as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::runtime_ops::jit_call_callable_3"],
            callable3
        );
        assert_eq!(bindings["pyre_interpreter::jit_call_callable_3"], callable3);

        let tuple2 =
            crate::runtime_ops::tuple_build_helper(2).expect("tuple build helper") as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::runtime_ops::jit_build_tuple_2"],
            tuple2
        );
        assert_eq!(bindings["pyre_interpreter::jit_build_tuple_2"], tuple2);
    }

    /// `front::rbigint_call::lshift_count_residual_path` retargets both the
    /// long-count and Signed×Signed-overflow forms.  Keep both exact paths
    /// resolvable: otherwise the latter silently falls back to a symbolic
    /// fnaddr when an overflowing machine-int left shift promotes to rbigint.
    #[test]
    fn jit_trace_fnaddrs_covers_both_rbigint_lshift_residuals() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let count =
            crate::objspace::descroperation::jit_bigint_lshift_count as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::objspace::descroperation::jit_bigint_lshift_count"],
            count
        );

        let int_int = crate::objspace::descroperation::jit_bigint_lshift_int_int_result as *const ()
            as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::objspace::descroperation::jit_bigint_lshift_int_int_result"],
            int_int
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_store_subscr_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let execute_store_subscr =
            crate::opcode_ops::bh_execute_store_subscr as *const () as usize as i64;
        assert_eq!(bindings["execute_store_subscr"], execute_store_subscr);

        let store_subscr_fn = crate::opcode_ops::bh_store_subscr_fn as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::opcode_ops::bh_store_subscr_fn"],
            store_subscr_fn
        );
        assert_eq!(
            bindings["pyre_interpreter::bh_store_subscr_fn"],
            store_subscr_fn
        );
    }

    /// `rgc.py ll_arrayclear` / `ll_arrayfill` kind trampolines
    /// (`listobject::{ll_arrayclear,ll_arrayfill}_{i1,i2,i4,i8,f,s,r}`)
    /// must occupy a real `HELPER_FNADDRS` slot so identity graphs
    /// `ll_arrayclear__<id>` / `ll_arrayfill__<id>` can alias them
    /// (`call.py getcalldescr` / `getfunctionptr`).
    #[test]
    fn jit_trace_fnaddrs_covers_rgc_array_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for leaf in [
            "ll_arrayclear_i1",
            "ll_arrayclear_i2",
            "ll_arrayclear_i4",
            "ll_arrayclear_i8",
            "ll_arrayclear_f",
            "ll_arrayclear_s",
            "ll_arrayclear_r",
            "ll_arrayfill_i1",
            "ll_arrayfill_i2",
            "ll_arrayfill_i4",
            "ll_arrayfill_i8",
            "ll_arrayfill_f",
            "ll_arrayfill_s",
            "ll_arrayfill_r",
        ] {
            let path = format!("pyre_object::listobject::{leaf}");
            let addr = *bindings
                .get(path.as_str())
                .unwrap_or_else(|| panic!("{path}"));
            assert_ne!(addr, 0, "{path}");
        }
    }

    /// These path spellings are what keep the `pop_value` / paired-local
    /// / exception-TLS residual calls off the `symbolic_fnaddr_for_path`
    /// fallback (which SEGVs at trace time); a typo in either the
    /// module-qualified or root alias would silently regress to a
    /// symbolic hash, so pin both spellings against the live fnaddr.
    /// The lowered raise path spells both of these as string literals in
    /// another crate (`front::result_exc`, which takes the fused leaf from its
    /// `FUSED_KIND_CTORS` table), and nothing links the two spellings at build
    /// time: a typo on either side degrades the residual call to a
    /// `symbolic_fnaddr_for_path` hash instead of failing to compile.  Pinning
    /// the registration against the live trampoline catches a drift on this
    /// side; a drift in the consumer's literal still shows up only as a
    /// declined descent.
    #[test]
    fn jit_trace_fnaddrs_covers_raise_path_exception_materialisation() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let materialise: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_to_exc_object;
        let materialise = materialise as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_to_exc_object"],
            materialise
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_to_exc_object"],
            materialise
        );

        let from_exc: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_from_exc_object;
        let from_exc = from_exc as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_from_exc_object"],
            from_exc
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_from_exc_object"],
            from_exc
        );
        let load_fast_failed: extern "C" fn(i64, i64) -> i64 =
            crate::pyframe::__majit_call_target__load_fast_failed;
        let load_fast_failed = load_fast_failed as *const () as usize as i64;
        assert_eq!(
            bindings["pyframe::PyFrame::_load_fast_failed"],
            load_fast_failed
        );
        assert_eq!(
            bindings["pyre_interpreter::pyframe::PyFrame::_load_fast_failed"],
            load_fast_failed
        );
        let from_rpyexc: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_from_rpyexc_value_cell;
        let from_rpyexc = from_rpyexc as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_from_rpyexc_value_cell"],
            from_rpyexc
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_from_rpyexc_value_cell"],
            from_rpyexc
        );
        let from_exc_method: extern "C" fn(i64) -> i64 =
            crate::error::from_exc_object_method_jit_abi;
        let from_exc_method = from_exc_method as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::PyError::from_exc_object"],
            from_exc_method
        );
        let match_mro: extern "C" fn(i64) -> i64 =
            crate::baseobjspace::operation_error_match_stop_iteration_mro_jit_abi;
        let match_mro = match_mro as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::operation_error_match_stop_iteration_mro"],
            match_mro
        );
        assert_eq!(
            bindings["pyre_interpreter::operation_error_match_stop_iteration_mro"],
            match_mro
        );
        let match_async_mro: extern "C" fn(i64) -> i64 =
            crate::baseobjspace::operation_error_match_stop_async_iteration_mro_jit_abi;
        let match_async_mro = match_async_mro as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::operation_error_match_stop_async_iteration_mro"],
            match_async_mro
        );
        assert_eq!(
            bindings["pyre_interpreter::operation_error_match_stop_async_iteration_mro"],
            match_async_mro
        );
        let first_stopped: extern "C" fn(i64, i64) -> i64 =
            crate::baseobjspace::zip_two_tuple_first_stopped_jit_abi;
        let first_stopped = first_stopped as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::zip_two_tuple_first_stopped"],
            first_stopped
        );
        assert_eq!(
            bindings["pyre_interpreter::zip_two_tuple_first_stopped"],
            first_stopped
        );
        let second_stopped: extern "C" fn(i64) -> i64 =
            crate::baseobjspace::zip_two_tuple_second_stopped_jit_abi;
        let second_stopped = second_stopped as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::zip_two_tuple_second_stopped"],
            second_stopped
        );
        assert_eq!(
            bindings["pyre_interpreter::zip_two_tuple_second_stopped"],
            second_stopped
        );
        assert_eq!(
            bindings["pyre_interpreter::PyError::from_exc_object"],
            from_exc_method
        );
        let key_error: extern "C" fn(i64) -> i64 = crate::error::key_error_with_key_jit_abi;
        let key_error = key_error as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::PyError::key_error_with_key"],
            key_error
        );
        assert_eq!(
            bindings["pyre_interpreter::PyError::key_error_with_key"],
            key_error
        );

        let fused: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_type_error_to_exc_object;
        let fused = fused as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_type_error_to_exc_object"],
            fused
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_type_error_to_exc_object"],
            fused
        );

        let zd: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_zero_division_to_exc_object;
        let zd = zd as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_zero_division_to_exc_object"],
            zd
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_zero_division_to_exc_object"],
            zd
        );

        let ve: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_value_error_to_exc_object;
        let ve = ve as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_value_error_to_exc_object"],
            ve
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_value_error_to_exc_object"],
            ve
        );

        let ie: extern "C" fn(i64) -> i64 =
            crate::error::__majit_call_target_pyerror_index_error_to_exc_object;
        let ie = ie as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::error::pyerror_index_error_to_exc_object"],
            ie
        );
        assert_eq!(
            bindings["pyre_interpreter::pyerror_index_error_to_exc_object"],
            ie
        );
    }

    #[test]
    fn jit_trace_fnaddrs_covers_pop_value_and_exception_tls_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let clear_references: fn(&mut crate::pyframe::PyFrame) -> bool =
            crate::pyframe::PyFrame::clear_references;
        let clear_references = occupied_published_addr(
            "pyre_interpreter::pyframe::PyFrame::clear_references",
            clear_references as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::pyframe::PyFrame::clear_references"],
            clear_references
        );
        assert_eq!(
            bindings["pyre_interpreter::PyFrame::clear_references"],
            clear_references
        );

        let get_exc: fn() -> pyre_object::PyObjectRef = crate::eval::get_current_exception;
        let get_exc = occupied_published_addr(
            "pyre_interpreter::eval::get_current_exception",
            get_exc as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::eval::get_current_exception"],
            get_exc
        );
        assert_eq!(bindings["pyre_interpreter::get_current_exception"], get_exc);

        let get_sys_exc: fn() -> pyre_object::PyObjectRef = crate::eval::get_sys_exception;
        let get_sys_exc = occupied_published_addr(
            "pyre_interpreter::eval::get_sys_exception",
            get_sys_exc as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::eval::get_sys_exception"],
            get_sys_exc
        );
        assert_eq!(bindings["pyre_interpreter::get_sys_exception"], get_sys_exc);

        let sys_exc_info_code: fn() -> pyre_object::PyObjectRef =
            crate::function::sys_exc_info_code;
        let sys_exc_info_code = occupied_published_addr(
            "pyre_interpreter::function::sys_exc_info_code",
            sys_exc_info_code as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::function::sys_exc_info_code"],
            sys_exc_info_code
        );
        assert_eq!(
            bindings["pyre_interpreter::sys_exc_info_code"],
            sys_exc_info_code
        );

        let push_roots = occupied_published_addr(
            "pyre_object::gc_roots::push_roots",
            pyre_object::gc_roots::push_roots_jit_abi as *const () as usize as i64,
        );
        assert_eq!(bindings["pyre_object::gc_roots::push_roots"], push_roots);
        assert_eq!(bindings["pyre_object::push_roots"], push_roots);

        let get_topmost_exception: fn(
            &crate::executioncontext::ExecutionContext,
        ) -> pyre_object::PyObjectRef =
            crate::executioncontext::ExecutionContext::_get_topmost_exception;
        let get_topmost_exception = occupied_published_addr(
            "pyre_interpreter::executioncontext::ExecutionContext::_get_topmost_exception",
            get_topmost_exception as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::executioncontext::ExecutionContext::_get_topmost_exception"],
            get_topmost_exception,
        );
        assert_eq!(
            bindings["pyre_interpreter::ExecutionContext::_get_topmost_exception"],
            get_topmost_exception,
        );

        let set_exc: fn(pyre_object::PyObjectRef) = crate::eval::set_current_exception;
        let set_exc = occupied_published_addr(
            "pyre_interpreter::eval::set_current_exception",
            set_exc as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::eval::set_current_exception"],
            set_exc
        );
        assert_eq!(bindings["pyre_interpreter::set_current_exception"], set_exc);

        let first: fn(
            crate::bytecode::Arg<crate::bytecode::oparg::VarNums>,
            crate::bytecode::OpArg,
        ) -> usize = crate::pyopcode::var_nums_to_first_index;
        let first = occupied_published_addr(
            "pyre_interpreter::pyopcode::var_nums_to_first_index",
            first as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::pyopcode::var_nums_to_first_index"],
            first
        );
        assert_eq!(bindings["pyre_interpreter::var_nums_to_first_index"], first);

        let second: fn(
            crate::bytecode::Arg<crate::bytecode::oparg::VarNums>,
            crate::bytecode::OpArg,
        ) -> usize = crate::pyopcode::var_nums_to_second_index;
        let second = occupied_published_addr(
            "pyre_interpreter::pyopcode::var_nums_to_second_index",
            second as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::pyopcode::var_nums_to_second_index"],
            second
        );
        assert_eq!(
            bindings["pyre_interpreter::var_nums_to_second_index"],
            second
        );
    }

    /// The dispatch-loop safepoint's global-state readers residualize by
    /// qualified path; a typo in either the module-qualified or root alias
    /// silently regresses the `#[dont_look_inside]` call to a symbolic hash,
    /// so pin both spellings against the live fnaddr (siblings of the
    /// `gc_interp::enabled` registration).
    #[test]
    fn jit_trace_fnaddrs_covers_interp_gc_safepoint_readers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let collect_enabled = occupied_published_addr(
            "pyre_object::gc_interp::collect_enabled",
            pyre_object::gc_interp::collect_enabled as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::gc_interp::collect_enabled"],
            collect_enabled
        );
        assert_eq!(bindings["pyre_object::collect_enabled"], collect_enabled);

        let at_outermost = occupied_published_addr(
            "pyre_object::gc_interp::at_outermost_activation",
            pyre_object::gc_interp::at_outermost_activation as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::gc_interp::at_outermost_activation"],
            at_outermost
        );
        assert_eq!(
            bindings["pyre_object::at_outermost_activation"],
            at_outermost
        );

        let collect_oldgen = occupied_published_addr(
            "pyre_object::gc_hook::try_gc_collect_oldgen",
            pyre_object::gc_hook::try_gc_collect_oldgen as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_object::gc_hook::try_gc_collect_oldgen"],
            collect_oldgen
        );
        assert_eq!(
            bindings["pyre_object::try_gc_collect_oldgen"],
            collect_oldgen
        );

        let bump = occupied_published_addr(
            "pyre_interpreter::call::bump_frame_entry_count",
            crate::call::bump_frame_entry_count as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::call::bump_frame_entry_count"],
            bump
        );

        let py_recursion_depth = occupied_published_addr(
            "pyre_interpreter::call::py_recursion_depth",
            crate::call::py_recursion_depth as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::call::py_recursion_depth"],
            py_recursion_depth
        );

        let recursion_limit = occupied_published_addr(
            "pyre_interpreter::module::sys::state::recursion_limit",
            crate::module::sys::state::recursion_limit as *const () as usize as i64,
        );
        assert_eq!(
            bindings["pyre_interpreter::module::sys::state::recursion_limit"],
            recursion_limit
        );

        let safepoint = occupied_published_addr(
            "pyre_object::gc_interp::safepoint",
            pyre_object::gc_interp::safepoint as *const () as usize as i64,
        );
        assert_eq!(bindings["pyre_object::gc_interp::safepoint"], safepoint);
        assert_eq!(bindings["pyre_object::safepoint"], safepoint);
    }

    /// `rgc.py` `@jit.dont_look_inside` keeps `may_ignore_finalizer` and
    /// `FinalizerQueue.register_finalizer` opaque. `space.newbytes` is the
    /// 1-byte `jit_w_bytes_from_u8` residual. Both resolver spellings bind.
    #[test]
    fn jit_trace_fnaddrs_cover_opaque_and_bytes_residuals() {
        for (name, long_path, short_path, addr) in [
            (
                "may_ignore_finalizer",
                "pyre_interpreter::executioncontext::may_ignore_finalizer",
                "pyre_interpreter::may_ignore_finalizer",
                crate::executioncontext::may_ignore_finalizer as *const () as usize as i64,
            ),
            (
                "jit_w_bytes_from_u8",
                "pyre_object::bytesobject::jit_w_bytes_from_u8",
                "pyre_object::jit_w_bytes_from_u8",
                pyre_object::bytesobject::jit_w_bytes_from_u8 as *const () as usize as i64,
            ),
            (
                "register_finalizer",
                "pyre_interpreter::executioncontext::register_finalizer",
                "pyre_interpreter::register_finalizer",
                crate::executioncontext::register_finalizer as *const () as usize as i64,
            ),
        ] {
            let bindings: HashMap<&str, i64> = jit_trace_fnaddrs().into_iter().collect();
            let expected = occupied_published_addr(long_path, addr);
            assert_eq!(bindings[long_path], expected, "{name}");
            assert_eq!(bindings[short_path], expected, "{name}");
        }
    }

    /// `setup_extra_builtin` refuses a longlong cast whose helper has no
    /// binding under its canonical name.
    #[test]
    fn jit_trace_fnaddrs_covers_longlong_cast_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        for name in [
            "_ll_1_llong_from_int",
            "_ll_1_ullong_from_int",
            "_ll_1_llong_from_uint",
            "_ll_1_ullong_from_uint",
            "_ll_1_llong_to_int",
        ] {
            assert!(bindings.get(name).is_some_and(|addr| *addr != 0), "{name}");
        }
    }

    /// `jtransform.py rewrite_op_gc_identityhash` / `rewrite_op_gc_id`
    /// residualise to `_ll_1_gc_identityhash` / `_ll_1_gc_id`. A typo in
    /// either the module path or the canonical seed name silently
    /// residualizes to a symbolic hash.
    #[test]
    fn jit_trace_fnaddrs_covers_gc_identity_llop_helpers() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let identityhash = occupied_published_addr(
            "pyre_object::gc_hook::_ll_1_gc_identityhash",
            pyre_object::gc_hook::_ll_1_gc_identityhash as *const () as usize as i64,
        );
        assert_ne!(identityhash, 0, "_ll_1_gc_identityhash");
        assert_eq!(
            bindings["pyre_object::gc_hook::_ll_1_gc_identityhash"],
            identityhash
        );
        assert_eq!(bindings["_ll_1_gc_identityhash"], identityhash);

        let gc_id = occupied_published_addr(
            "pyre_object::gc_hook::_ll_1_gc_id",
            pyre_object::gc_hook::_ll_1_gc_id as *const () as usize as i64,
        );
        assert_ne!(gc_id, 0, "_ll_1_gc_id");
        assert_eq!(bindings["pyre_object::gc_hook::_ll_1_gc_id"], gc_id);
        assert_eq!(bindings["_ll_1_gc_id"], gc_id);
        assert_ne!(
            identityhash, gc_id,
            "support.py keeps _ll_1_gc_identityhash and _ll_1_gc_id distinct"
        );
    }

    /// Residual CALL targets the walker recorded as `symbolic_fnaddr` hashes
    /// until these word-ABI bridges were published.
    #[test]
    fn jit_trace_fnaddrs_covers_residual_call_word_bridges() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let filter =
            crate::opcode_ops::jit_baseobjspace_filterfalse_next_w as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::filterfalse_next_w"],
            filter
        );
        let delitem_slot =
            crate::opcode_ops::jit_baseobjspace_delitem_slot as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_interpreter::baseobjspace::delitem_slot"],
            delitem_slot
        );
        let sb_new = jit_stringbuilder_new as *const () as usize as i64;
        assert_eq!(bindings["__majit_stringbuilder_new"], sb_new);
        let sb_build = majit_stringbuilder_build_jit_abi as *const () as usize as i64;
        assert_eq!(bindings["__majit_stringbuilder_build"], sb_build);
        let sb_getlength = majit_stringbuilder_getlength_jit_abi as *const () as usize as i64;
        assert_eq!(bindings["__majit_stringbuilder_getlength"], sb_getlength);
        let sb_append = majit_stringbuilder_append_jit_abi as *const () as usize as i64;
        assert_eq!(bindings["__majit_stringbuilder_append"], sb_append);
        let first_non_ascii =
            pyre_object::lowlevel_string::jit_ll_first_non_ascii_char as *const () as usize as i64;
        assert_eq!(bindings["ll_first_non_ascii_char"], first_non_ascii);
        let first_non_ascii_window =
            pyre_object::lowlevel_string::jit_ll_first_non_ascii_char_window as *const () as usize
                as i64;
        assert_eq!(
            bindings["ll_first_non_ascii_char__u8_window"],
            first_non_ascii_window
        );
        let write_bytes = write_bytes_word_jit_abi as *const () as usize as i64;
        let write_bytes_u8 = interned_residual_inst_path("core::ptr::write_bytes", &["u8"]);
        let write_bytes_u8_alias = interned_residual_inst_path("ptr::write_bytes", &["u8"]);
        assert_eq!(write_bytes_u8, "core::ptr::write_bytes__inst_u8");
        assert_eq!(write_bytes_u8_alias, "ptr::write_bytes__inst_u8");
        assert_eq!(bindings[write_bytes_u8], write_bytes);
        assert_eq!(bindings[write_bytes_u8_alias], write_bytes);
        assert!(!bindings.contains_key("core::ptr::write_bytes"));
        assert!(!bindings.contains_key("ptr::write_bytes"));
        let handle_alloc = handle_alloc_error_word_jit_abi as *const () as usize as i64;
        assert_eq!(bindings["alloc::alloc::handle_alloc_error"], handle_alloc);
        assert_eq!(bindings["handle_alloc_error"], handle_alloc);
        let std_alloc = occupied_published_addr(
            "majit_rlib::rffi::ll_std_alloc",
            majit_rlib::rffi::ll_std_alloc as *const () as usize as i64,
        );
        assert_eq!(bindings["majit_rlib::rffi::ll_std_alloc"], std_alloc);
        assert_eq!(bindings["majit_rlib::ll_std_alloc"], std_alloc);
        let std_alloc_zeroed = occupied_published_addr(
            "majit_rlib::rffi::ll_std_alloc_zeroed",
            majit_rlib::rffi::ll_std_alloc_zeroed as *const () as usize as i64,
        );
        assert_eq!(
            bindings["majit_rlib::rffi::ll_std_alloc_zeroed"],
            std_alloc_zeroed
        );
        assert_eq!(
            bindings["majit_rlib::ll_std_alloc_zeroed"],
            std_alloc_zeroed
        );
        // The macro row is under `rffi::buffer`, so only the short alias takes
        // its adapter.
        for path in [
            "majit_rlib::rffi::ll_std_dealloc",
            "majit_rlib::ll_std_dealloc",
        ] {
            let raw = majit_rlib::rffi::ll_std_dealloc as *const () as usize as i64;
            assert_eq!(bindings[path], occupied_published_addr(path, raw), "{path}");
        }
    }

    /// `#[pyre_class]` `allocate` / `allocate_stable` emit a word-ABI
    /// trampoline into HELPER_FNADDRS. The reloc in `w_range_iter_new` is
    /// the crate-stripped spelling.
    #[test]
    fn jit_trace_fnaddrs_covers_range_iterator_allocate() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let allocate_full = "pyre_object::functional::W_IntRangeIterator::allocate";
        let allocate_short = "functional::W_IntRangeIterator::allocate";
        let stable_full = "pyre_object::functional::W_LongRangeIterator::allocate_stable";
        let stable_short = "functional::W_LongRangeIterator::allocate_stable";
        for path in [allocate_full, allocate_short, stable_full, stable_short] {
            let addr = *bindings
                .get(path)
                .unwrap_or_else(|| panic!("missing {path}"));
            assert_ne!(addr, 0, "{path} must be a real fnaddr");
        }
        assert_eq!(bindings[allocate_full], bindings[allocate_short]);
        assert_eq!(bindings[stable_full], bindings[stable_short]);
        assert_ne!(
            bindings[allocate_full], bindings[stable_full],
            "distinct icf_identity strings must keep the two constructors from folding"
        );
    }

    /// `#[pyre_class(..., user_layout)]` `allocate_instance` emits a word-ABI
    /// trampoline into HELPER_FNADDRS, distinct from the same class's
    /// `allocate`.
    #[test]
    fn jit_trace_fnaddrs_covers_allocate_instance() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let instance_full = "pyre_object::functional::W_Enumerate::allocate_instance";
        let instance_short = "functional::W_Enumerate::allocate_instance";
        let allocate_full = "pyre_object::functional::W_Enumerate::allocate";
        for path in [instance_full, instance_short, allocate_full] {
            let addr = *bindings
                .get(path)
                .unwrap_or_else(|| panic!("missing {path}"));
            assert_ne!(addr, 0, "{path} must be a real fnaddr");
        }
        assert_eq!(bindings[instance_full], bindings[instance_short]);
        assert_ne!(
            bindings[instance_full], bindings[allocate_full],
            "allocate_instance must keep a distinct address from allocate"
        );
    }

    /// `w_bytes_from_bytes` is a slice entry; residual calls pass the
    /// pointer/length words.
    #[test]
    fn jit_trace_fnaddrs_covers_w_bytes_from_bytes_word() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected = w_bytes_from_bytes_word as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::bytesobject::w_bytes_from_bytes"],
            expected
        );
        assert_eq!(bindings["pyre_object::w_bytes_from_bytes"], expected);
        let obj = w_bytes_from_bytes_word(1, 0) as usize as pyre_object::PyObjectRef;
        unsafe {
            assert_eq!(pyre_object::bytesobject::w_bytes_len(obj), 0);
        }
        let expected = w_bytes_from_raw_collecting_word as *const () as usize as i64;
        assert_eq!(
            bindings["pyre_object::bytesobject::w_bytes_from_raw_collecting"],
            expected
        );
        assert_eq!(
            bindings["pyre_object::w_bytes_from_raw_collecting"],
            expected
        );
        let obj = w_bytes_from_raw_collecting_word(1, 0) as usize as pyre_object::PyObjectRef;
        unsafe {
            assert_eq!(pyre_object::bytesobject::w_bytes_len(obj), 0);
        }
    }

    /// `is_pyframe_operand_stack_accessor` must recognise the funcptr the
    /// codewriter bakes for `PyFrame::pop` — the `pop_value` sub-jitcode
    /// residual the full-body walk must not concretely execute against the
    /// paused outer frame — and must NOT flag `PyFrame::clear_references`, a
    /// registered `PyFrame` method that is not an operand-stack accessor.
    #[test]
    fn is_pyframe_operand_stack_accessor_matches_registered_pop() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let pop = bindings["pyre_interpreter::pyframe::PyFrame::pop"];
        assert!(is_pyframe_operand_stack_accessor(pop as usize));
        let clear_references = bindings["pyre_interpreter::pyframe::PyFrame::clear_references"];
        assert!(!is_pyframe_operand_stack_accessor(
            clear_references as usize
        ));
        assert!(!is_pyframe_operand_stack_accessor(0));
    }

    #[test]
    fn is_list_write_barrier_matches_registered_barrier() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let barrier = bindings["pyre_object::listobject::list_write_barrier"];
        assert!(is_list_write_barrier(barrier as usize));
        let clear_references = bindings["pyre_interpreter::pyframe::PyFrame::clear_references"];
        assert!(!is_list_write_barrier(clear_references as usize));
        assert!(!is_list_write_barrier(0));
    }

    /// `jtransform.py _handle_stroruni_call` resolves the fourteen
    /// `stroruni.equal` extra helpers by their `specialized_helper_leaf`
    /// labels; each STR/UNICODE pair names a distinct body.
    #[test]
    fn jit_trace_fnaddrs_publishes_the_str_eq_extra_helpers() {
        use pyre_object::lowlevel_string as ll;
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let expected: [(&str, usize); 14] = [
            (
                "_ll_4_str_eq_slice_checknull__rpy_stringPtr_Signed_Signed_rpy_stringPtr",
                ll::jit_ll_str_eq_slice_checknull as *const () as usize,
            ),
            (
                "_ll_4_str_eq_slice_checknull__rpy_unicodePtr_Signed_Signed_rpy_unicodePtr",
                ll::jit_ll_unicode_eq_slice_checknull as *const () as usize,
            ),
            (
                "_ll_4_str_eq_slice_nonnull__rpy_stringPtr_Signed_Signed_rpy_stringPtr",
                ll::jit_ll_str_eq_slice_nonnull as *const () as usize,
            ),
            (
                "_ll_4_str_eq_slice_nonnull__rpy_unicodePtr_Signed_Signed_rpy_unicodePtr",
                ll::jit_ll_unicode_eq_slice_nonnull as *const () as usize,
            ),
            (
                "_ll_4_str_eq_slice_char__rpy_stringPtr_Signed_Signed_Char",
                ll::jit_ll_str_eq_slice_char as *const () as usize,
            ),
            (
                "_ll_4_str_eq_slice_char__rpy_unicodePtr_Signed_Signed_UniChar",
                ll::jit_ll_unicode_eq_slice_char as *const () as usize,
            ),
            (
                "_ll_2_str_eq_nonnull__rpy_stringPtr_rpy_stringPtr",
                ll::jit_ll_str_eq_nonnull as *const () as usize,
            ),
            (
                "_ll_2_str_eq_nonnull__rpy_unicodePtr_rpy_unicodePtr",
                ll::jit_ll_unicode_eq_nonnull as *const () as usize,
            ),
            (
                "_ll_2_str_eq_nonnull_char__rpy_stringPtr_Char",
                ll::jit_ll_str_eq_nonnull_char as *const () as usize,
            ),
            (
                "_ll_2_str_eq_nonnull_char__rpy_unicodePtr_UniChar",
                ll::jit_ll_unicode_eq_nonnull_char as *const () as usize,
            ),
            (
                "_ll_2_str_eq_checknull_char__rpy_stringPtr_Char",
                ll::jit_ll_str_eq_checknull_char as *const () as usize,
            ),
            (
                "_ll_2_str_eq_checknull_char__rpy_unicodePtr_UniChar",
                ll::jit_ll_unicode_eq_checknull_char as *const () as usize,
            ),
            (
                "_ll_2_str_eq_lengthok__rpy_stringPtr_rpy_stringPtr",
                ll::jit_ll_str_eq_lengthok as *const () as usize,
            ),
            (
                "_ll_2_str_eq_lengthok__rpy_unicodePtr_rpy_unicodePtr",
                ll::jit_ll_unicode_eq_lengthok as *const () as usize,
            ),
        ];
        for (name, addr) in expected {
            assert_eq!(
                bindings.get(name).copied(),
                Some(addr as i64),
                "{name} must publish its lowlevel_string body"
            );
        }
        for pair in expected.chunks_exact(2) {
            assert_ne!(
                pair[0].1, pair[1].1,
                "{} and {} must have distinct addresses",
                pair[0].0, pair[1].0
            );
        }
    }

    #[test]
    fn macro_registered_float_abi_trampolines_are_callable_through_published_address() {
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();

        let copysign = bindings
            .get("pyre_interpreter::objspace::descroperation::float_copysign")
            .copied()
            .expect("float_copysign should be auto-registered");
        let copysign: extern "C" fn(f64, f64) -> f64 =
            unsafe { std::mem::transmute(copysign as usize) };
        assert_eq!(copysign(-1.5, 1.0), 1.5);
        assert_eq!(copysign(1.5, -1.0), -1.5);

        let fmod = bindings
            .get("pyre_interpreter::objspace::descroperation::jit_float_fmod")
            .copied()
            .expect("jit_float_fmod should be auto-registered");
        let fmod: extern "C" fn(f64, f64) -> f64 = unsafe { std::mem::transmute(fmod as usize) };
        assert_eq!(fmod(5.0, 2.0), 1.0);

        assert!(
            bindings
                .contains_key("pyre_interpreter::objspace::descroperation::jit_w_long_truediv_raw"),
            "(i64, i64) -> f64 trampoline should be auto-registered"
        );
    }

    #[majit_macros::dont_look_inside]
    fn probe_result_word(flag: i64) -> Result<i64, crate::PyError> {
        if flag == 0 {
            Err(crate::PyError::type_error("probe"))
        } else {
            Ok(flag + 1)
        }
    }

    #[test]
    fn registered_result_trampoline_publishes_error_out_of_band() {
        crate::typedef::init_typeobjects();
        let bindings: HashMap<&'static str, i64> = jit_trace_fnaddrs().into_iter().collect();
        let addr = bindings
            .get("pyre_interpreter::jit_fnaddr::tests::probe_result_word")
            .copied()
            .expect("Result<i64, PyError> trampoline should be auto-registered");
        let f: extern "C" fn(i64) -> i64 = unsafe { std::mem::transmute(addr as usize) };

        majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.set(0));
        assert_eq!(f(4), 5);
        assert_eq!(
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get()),
            0,
            "Ok path must not publish an exception"
        );

        let err = f(0);
        assert_eq!(err, 0);
        assert_ne!(
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get()),
            0,
            "Err path must publish through BH_LAST_EXC_VALUE"
        );
    }

    /// Generated adapters rebuild `&str` from one rstr `STR` word and a
    /// slice from a length-prefixed GcArray or `(ptr, len)` pair. The
    /// recipe is the same helpers the emitter spells.
    #[test]
    fn generated_str_and_slice_adapters_decode_real_words() {
        crate::typedef::init_typeobjects();
        majit_ir::helper_fnaddr::set_rstr_payload_reader(
            pyre_object::unicodeobject::rstr_payload_word,
        );
        let str_word = pyre_object::unicodeobject::prebuilt_str_storage("fnaddr_c5") as i64;
        let payload = unsafe { majit_ir::helper_fnaddr::rstr_payload(str_word) };
        assert_eq!(payload, b"fnaddr_c5");

        let items = [pyre_object::w_none(), pyre_object::w_none()];
        let block = unsafe { pyre_object::object_array::alloc_tuple_items_block_immortal(&items) };
        let slice = unsafe {
            majit_ir::helper_fnaddr::object_gcarray_slice::<pyre_object::PyObjectRef>(block as i64)
        };
        assert_eq!(slice, items.as_slice());
    }

    /// The published adapters, called through their addresses.  A row that is
    /// not published here is a publication failure or a renamed target.
    #[cfg(majit_fnaddr_fragments)]
    mod published {
        use super::*;
        use pyre_object::PyObjectRef;

        fn rows() -> Vec<(&'static str, i64, i64)> {
            let mut rows = crate::generated_fnaddr_rows();
            rows.extend(pyre_object::generated_fnaddr_rows());
            rows
        }

        fn published(target: &str) -> usize {
            rows()
                .into_iter()
                .find(|(path, _, _)| *path == target)
                .unwrap_or_else(|| panic!("{target} is not published"))
                .1 as usize
        }

        /// Runs `call` with no pending exception and requires that it leaves
        /// none.
        fn call_ok(call: impl FnOnce() -> i64) -> i64 {
            majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.set(0));
            let word = call();
            let pending = majit_metainterp::blackhole::BH_LAST_EXC_VALUE.with(|cell| cell.get());
            assert_eq!(pending, 0);
            word
        }

        /// `getattr_impl` enters this body; a frame that cannot enter it
        /// calls it by its generated address.
        #[test]
        fn instance_getattr_hook_has_a_generated_address() {
            assert_ne!(published("baseobjspace::invoke_instance_getattr_hook"), 0);
        }

        #[test]
        fn str_argument_is_rebuilt_from_its_word() {
            crate::typedef::init_typeobjects();
            majit_ir::helper_fnaddr::set_rstr_payload_reader(
                pyre_object::unicodeobject::rstr_payload_word,
            );
            let f: extern "C" fn(i64, i64) -> i64 =
                unsafe { std::mem::transmute(published("baseobjspace::getattr_str")) };
            let obj = pyre_object::w_str_new("x");
            let name = pyre_object::unicodeobject::prebuilt_str_storage("__class__") as i64;
            let class = call_ok(|| f(obj as i64, name)) as usize as PyObjectRef;
            let direct = crate::baseobjspace::getattr_str(obj, "__class__").expect("__class__");
            assert!(std::ptr::eq(class, direct));
        }

        /// `OptionScalar`: a `None` string is the null STR
        /// (`tyref_is_option_of_string_value`).
        #[test]
        fn optional_string_result_is_a_str_or_null() {
            crate::typedef::init_typeobjects();
            let f: extern "C" fn(i64) -> i64 =
                unsafe { std::mem::transmute(published("display::exception_kind_str_wtf8")) };
            let type_obj = crate::PyError::type_error("fnaddr_c7").to_exc_object();
            let direct = unsafe { crate::display::exception_kind_str_wtf8(type_obj) };
            assert!(direct.expect("type_error kind_str").is_none());
            assert_eq!(call_ok(|| f(type_obj as i64)), 0);

            let key = pyre_object::w_str_new("k");
            let key_obj = crate::PyError::key_error_with_key(key).to_exc_object();
            let direct = unsafe { crate::display::exception_kind_str_wtf8(key_obj) }
                .expect("key_error kind_str")
                .expect("KeyError one-arg is Some");
            let some = call_ok(|| f(key_obj as i64));
            assert_ne!(some, 0);
            let got = unsafe { pyre_object::unicodeobject::rstr_payload_word(some) };
            assert_eq!(got, direct.as_bytes());
        }

        /// Concrete generic instances publish one adapter per
        /// `identity.instance_args` (`FunctionDesc.cachedgraph`). Which
        /// templates still have residual instances depends on what
        /// `prejit_optimizations` inlines, so every one of them is read.
        #[test]
        fn generic_instances_have_distinct_adapters() {
            use std::collections::{BTreeMap, BTreeSet};
            let mut templates: BTreeMap<&str, BTreeMap<&str, i64>> = BTreeMap::new();
            for (path, entry, _) in rows() {
                if let Some((template, instance)) = path.split_once("__spec_") {
                    templates
                        .entry(template)
                        .or_default()
                        .insert(instance, entry);
                }
            }
            templates.retain(|_, instances| instances.len() > 1);
            assert!(!templates.is_empty());
            for (template, instances) in &templates {
                let addresses: BTreeSet<i64> = instances.values().copied().collect();
                assert_eq!(addresses.len(), instances.len(), "{template} {instances:?}");
            }
        }

        /// Fat slice return: the adapter stores the length through
        /// `ret_len_slot` (`ll_slice_len_slot_store`) and returns the item
        /// pointer.
        #[test]
        fn slice_result_stores_its_length_through_the_slot() {
            crate::typedef::init_typeobjects();
            for (target, obj) in [
                (
                    "bytesobject::bytes_like_data",
                    pyre_object::w_bytes_from_bytes(b"fnaddr_arity"),
                ),
                (
                    "bytearrayobject::w_bytearray_data",
                    pyre_object::w_bytearray_from_bytes(b"fnaddr_arity"),
                ),
            ] {
                let f: extern "C" fn(i64, i64) -> i64 =
                    unsafe { std::mem::transmute(published(target)) };
                let slot = majit_rlib::lltypesystem::rvec::ll_slice_len_slot_new();
                let ptr = f(obj as i64, slot as i64);
                let len = majit_rlib::lltypesystem::rvec::ll_slice_len_slot_take(slot);
                let got = unsafe { std::slice::from_raw_parts(ptr as usize as *const u8, len) };
                assert_eq!(got, b"fnaddr_arity", "{target}");
            }
        }

        /// A fieldless Copy enum lowered as `'i'` is rebuilt by
        /// `rtyped_enum_from_int`.
        #[test]
        fn enum_argument_is_rebuilt_from_its_discriminant() {
            use crate::objspace::descroperation::CompareOp;
            crate::typedef::init_typeobjects();
            let f: extern "C" fn(i64, i64, i64) -> i64 =
                unsafe { std::mem::transmute(published("objspace::descroperation::compare")) };
            let one = pyre_object::w_int_new(1) as i64;
            let two = pyre_object::w_int_new(2) as i64;
            for (op, expected) in [
                (CompareOp::Eq, false),
                (CompareOp::Ne, true),
                (CompareOp::Lt, true),
                (CompareOp::Ge, false),
            ] {
                let got = call_ok(|| f(one, two, op as i64)) as usize as PyObjectRef;
                assert!(
                    std::ptr::eq(got, pyre_object::w_bool_from(expected)),
                    "{op:?}"
                );
            }
        }

        /// `VecHeader`: the result word of an owned `Vec` is the address of its
        /// raw three-word header, which `ll_vec_free_r` releases.
        #[test]
        fn owned_vec_result_is_a_raw_header() {
            crate::typedef::init_typeobjects();
            let f: extern "C" fn(i64) -> i64 =
                unsafe { std::mem::transmute(published("tupleobject::w_tuple_items_copy_as_vec")) };
            let none = pyre_object::w_none();
            let text = pyre_object::w_str_new("fnaddr_c6");
            let tup = pyre_object::w_tuple_new(vec![none, text]);
            let direct = unsafe { pyre_object::w_tuple_items_copy_as_vec(tup) };
            let header = call_ok(|| f(tup as i64)) as usize as *mut Vec<majit_gc::GCREF>;
            assert!(!header.is_null());
            let items = unsafe { &mut *header };
            let got: Vec<usize> = items.iter().map(|&item| item as usize).collect();
            let expected: Vec<usize> = direct.iter().map(|&item| item as usize).collect();
            assert_eq!(got, expected);
            majit_rlib::lltypesystem::rvec::ll_vec_free_r(items);
        }

        /// Two shapes stay unpublished: a record result with a destructor
        /// (`rtyped-drop-unowned`), because a residual caller does not run the
        /// destructor on the GC shell (`emit_place_drop`), and a non-Copy
        /// argument (`arg-enum-by-value` / `arg-record-by-value`).
        #[test]
        fn shapes_without_a_word_are_not_published() {
            let rows = rows();
            assert!(!rows.is_empty());
            for target in [
                "gc_interp::EvalActivationGuard::enter",
                "gc_roots::RootedItems::new",
                "pycode::publish_code_slot_store_rooting",
                "int_array::IntArray::from_vec",
                "baseobjspace::map_set_update_error",
                "builtins::_retry_to_w_long",
            ] {
                assert!(
                    rows.iter()
                        .all(|(path, _, _)| *path != target && !path.ends_with(target)),
                    "{target}"
                );
            }
        }
    }
}
