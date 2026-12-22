//! `llexternal!` forwards `link_name` onto the extern funcptr and still marks
//! `ccall_<name>` with `call_aroundstate_target` when `macro` is absent.
#![deny(unused_attributes)]

use majit_macros::llexternal;

llexternal! {
    #[link_name = "strlen"]
    c_my_strlen = "my_strlen",
    [*const core::ffi::c_char],
    usize,
    sandboxsafe = true,
    releasegil = true,
}

llexternal! {
    #[cfg_attr(any(), link_name = "does_not_exist")]
    c_plain_strlen = "strlen",
    [*const core::ffi::c_char],
    usize,
    sandboxsafe = true,
    releasegil = true,
}

llexternal! {
    #[cfg_attr(all(), link_name = "strlen")]
    c_cfg_strlen = "does_not_exist",
    [*const core::ffi::c_char],
    usize,
    sandboxsafe = true,
    releasegil = true,
}

fn strlen_of_hi(len: usize) {
    assert_eq!(len, 2);
}

#[test]
fn unconditional_link_name_calls_strlen() {
    let text = c"hi";
    strlen_of_hi(unsafe { c_my_strlen(text.as_ptr()) });
}

#[test]
fn inactive_cfg_attr_link_name_keeps_the_plain_symbol() {
    let text = c"hi";
    strlen_of_hi(unsafe { c_plain_strlen(text.as_ptr()) });
}

#[test]
fn active_cfg_attr_link_name_calls_strlen() {
    let text = c"hi";
    strlen_of_hi(unsafe { c_cfg_strlen(text.as_ptr()) });
}

fn same_funcptr(
    marker: unsafe extern "C" fn(*const core::ffi::c_char) -> usize,
    func: unsafe extern "C" fn(*const core::ffi::c_char) -> usize,
) {
    assert_eq!(marker as *const (), func as *const ());
}

#[test]
fn link_name_keeps_call_aroundstate_target() {
    // rffi.py `llexternal`: explicit `releasegil=true` sets
    // `random_effects_on_gcobjs` on the C functionptr.
    assert!(std::hint::black_box(_RANDOM_EFFECTS_ON_GCOBJS_c_my_strlen));
    let (funcptr, save_err) = _call_aroundstate_target_ccall_c_my_strlen;
    assert_eq!(save_err, majit_rlib::rffi::RFFI_ERR_NONE);
    same_funcptr(funcptr, __rffi_fp_c_my_strlen);

    let (cfg_funcptr, cfg_save_err) = _call_aroundstate_target_ccall_c_cfg_strlen;
    assert_eq!(cfg_save_err, majit_rlib::rffi::RFFI_ERR_NONE);
    same_funcptr(cfg_funcptr, __rffi_fp_c_cfg_strlen);

    let (plain_funcptr, plain_save_err) = _call_aroundstate_target_ccall_c_plain_strlen;
    assert_eq!(plain_save_err, majit_rlib::rffi::RFFI_ERR_NONE);
    same_funcptr(plain_funcptr, __rffi_fp_c_plain_strlen);
}

// `calling_conv = "win"` declares the funcptr `extern "system"`, and the
// `call_aroundstate_target` marker carries the same ABI.
#[cfg(windows)]
llexternal! {
    c_win_getpid = "GetCurrentProcessId",
    [],
    u32,
    sandboxsafe = true,
    releasegil = true,
    calling_conv = "win",
}

#[cfg(windows)]
llexternal! {
    c_win_getpid_nowrapper = "GetCurrentProcessId",
    [],
    u32,
    sandboxsafe = true,
    _nowrapper = true,
    calling_conv = "win",
}

#[cfg(windows)]
#[test]
fn win_calling_conv_is_extern_system() {
    let marker: (unsafe extern "system" fn() -> u32, i64) =
        _call_aroundstate_target_ccall_c_win_getpid;
    let funcptr: unsafe extern "system" fn() -> u32 = __rffi_fp_c_win_getpid;
    assert_eq!(marker.0 as *const (), funcptr as *const ());
    let nowrapper: unsafe extern "system" fn() -> u32 = c_win_getpid_nowrapper;
    assert_eq!(unsafe { c_win_getpid() }, std::process::id());
    assert_eq!(unsafe { nowrapper() }, std::process::id());
}

mod register_external_fixture {
    pub fn sample_pred(c: char) -> bool {
        c == '0'
    }

    pub fn sample_plain(c: char) -> bool {
        c == '1'
    }
}

majit_macros::register_external!(
    register_external_fixture::sample_pred,
    elidable,
    canraise = false
);

majit_macros::register_external!(register_external_fixture::sample_plain);

#[test]
fn register_external_marks_an_existing_function() {
    assert_eq!(
        _register_external_function_register_external_fixture__sample_pred,
        register_external_fixture::sample_pred as *const ()
    );
    assert_eq!(
        _callable_elidable_function_register_external_fixture__sample_pred,
        register_external_fixture::sample_pred as *const ()
    );
    assert_eq!(
        _funcptr_canraise_false_register_external_fixture__sample_pred,
        register_external_fixture::sample_pred as *const ()
    );
}

#[test]
fn register_external_bare_emits_only_the_registration_const() {
    assert_eq!(
        _register_external_function_register_external_fixture__sample_plain,
        register_external_fixture::sample_plain as *const ()
    );
}
