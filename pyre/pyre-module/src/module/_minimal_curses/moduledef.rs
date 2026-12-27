//! `pypy/module/_minimal_curses/moduledef.py` — `class Module(MixedModule)`.
//!
//! `setupterm`, `tigetstr` and `tparm` are the `interp_curses` function
//! pointers `interpleveldefs` names. `error` is `app_curses.py`
//! `class error(Exception)`.

use super::{fficurses, interp_curses};

pyre_interpreter::py_module! {
    "_minimal_curses",
    exceptions: {
        // app_curses.py `class error(Exception)`.
        "error" => pyre_interpreter::builtins::lookup_exc_class("Exception")
            .expect("Exception installed"),
    },
    interp2app: {
        "setupterm" => interp_curses::setupterm,
        "tigetstr"  => interp_curses::tigetstr,
    },
    extra_init: |ns| {
        let mut ns = ns;
        let count = unsafe { fficurses::rpy_curses_int_count() };
        for index in 0..count {
            let name_cstr = unsafe { std::ffi::CStr::from_ptr(fficurses::rpy_curses_int_name(index)) };
            let name = name_cstr.to_str().expect("curses constant name");
            let value = unsafe { fficurses::rpy_curses_int_value(index) } as i64;
            let mut stored = pyre_object::with_roots!(ns => pyre_object::w_int_new(value));
            pyre_interpreter::__pyre_store!(ns, name, stored);
        }
        let mut tparm = pyre_object::with_roots!(ns => pyre_interpreter::gateway::with_module(
            "_minimal_curses",
            pyre_interpreter::make_module_builtin_function_with_arity_and_maybe_sig(
                "tparm",
                interp_curses::tparm,
                pyre_interpreter::HOPELESS,
                Some(interp_curses::tparm_sig()),
            ),
        ));
        pyre_interpreter::__pyre_store!(ns, "tparm", tparm);
        let _ = ns;
    },
}
