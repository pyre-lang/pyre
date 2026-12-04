//! sys module — PyPy: pypy/module/sys/

pub mod state;

crate::pyre_module_init!(vm);

/// `moduledef.py Module.flush_std_files`.
pub fn flush_std_files(_space: &crate::baseobjspace::ObjSpace) -> i32 {
    let Some(w_sys) = crate::importing::get_interpreter_sys_module() else {
        return 0;
    };
    let _roots = pyre_object::gc_roots::push_roots();
    let sys_slot = pyre_object::gc_roots::shadow_stack_len();
    let _ = pyre_object::gc_roots::pin_root(w_sys);
    let mut ret = 0;
    for name in ["stdout", "stderr"] {
        let w_file = match crate::baseobjspace::getdictvalue(
            pyre_object::gc_roots::shadow_stack_get(sys_slot),
            name,
        ) {
            Ok(Some(w_file)) => w_file,
            _ => continue,
        };
        if w_file.is_null() || unsafe { pyre_object::is_none(w_file) } {
            continue;
        }
        let file_slot = pyre_object::gc_roots::shadow_stack_len();
        let _ = pyre_object::gc_roots::pin_root(w_file);
        if file_is_closed(pyre_object::gc_roots::shadow_stack_get(file_slot)) {
            continue;
        }
        if let Err(mut e) = crate::baseobjspace::call_method_result(
            pyre_object::gc_roots::shadow_stack_get(file_slot),
            "flush",
            &[],
        ) {
            if name == "stdout" {
                e.write_unraisable(
                    pyre_object::w_none(),
                    rustpython_wtf8::Wtf8::new(""),
                    pyre_object::gc_roots::shadow_stack_get(file_slot),
                );
            }
            ret = -1;
        }
    }
    ret
}

/// `moduledef.py Module._file_is_closed`.
fn file_is_closed(w_file: pyre_object::PyObjectRef) -> bool {
    match crate::baseobjspace::getattr_str(w_file, "closed") {
        Ok(w_closed) => crate::baseobjspace::is_true(w_closed).unwrap_or(false),
        Err(_) => false,
    }
}
