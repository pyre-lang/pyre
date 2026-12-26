//! `majit_eci::build::compile_crate_ecis` compiles each ECI's C sources
//! (`cbuild.py` `compile_shared_lib`), including `cpyext` `api.py build_eci`.
//! The `_MSC_VER` probe stays here: `sys.version` names the C compiler the
//! build used.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

#[path = "../../scripts/fnaddr_publication_build.rs"]
mod fnaddr_publication_build;

use std::path::Path;

fn main() {
    fnaddr_publication_build::emit("pyre-interpreter");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_pipe2)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_fadvise)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_fallocate)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_d_type)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_chflags)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_lchflags)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_fexecve)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_sched_getparam)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_memfd_create)");
    println!("cargo:rustc-check-cfg=cfg(rposix_have_unshare)");
    println!("cargo:rustc-check-cfg=cfg(rtime_have_clock_nanosleep)");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_PIPE2");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_FADVISE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_FALLOCATE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_D_TYPE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_CHFLAGS");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_LCHFLAGS");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_FEXECVE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_SCHED_GETPARAM");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_MEMFD_CREATE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_UNSHARE");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_CLOCK_NANOSLEEP");
    if std::env::var("DEP_MAJIT_RLIB_HAVE_CLOCK_NANOSLEEP").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rtime_have_clock_nanosleep");
    }
    // These mirror `moduledef.py`'s `rposix.HAVE_PIPE2` / `hasattr(rposix, 'posix_fadvise')`.
    if std::env::var("DEP_MAJIT_RLIB_HAVE_PIPE2").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_pipe2");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_FADVISE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_fadvise");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_FALLOCATE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_fallocate");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_D_TYPE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_d_type");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_CHFLAGS").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_chflags");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_LCHFLAGS").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_lchflags");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_FEXECVE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_fexecve");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_SCHED_GETPARAM").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_sched_getparam");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_MEMFD_CREATE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_memfd_create");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_UNSHARE").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rposix_have_unshare");
    }
    majit_eci::build::compile_crate_ecis(&majit_eci::ExternalCompilationInfo::default());
    let target = std::env::var("TARGET").unwrap_or_default();

    // `sys.version` names the C compiler the build used, and on an MSVC target
    // that name is the `MSC v.<_MSC_VER>` token
    // (`rpython/rlib/compilerinfo.py:22`).  `ctypes.util._get_build_version`
    // reads the number back out to decide which C runtime `find_library("c")`
    // may hand out; with no token at all it assumes MSVC 6 and answers
    // `msvcrt.dll`, a runtime this build does not share an `errno` with.  The
    // number comes from the preprocessor rather than a parsed banner: `/EP`
    // writes the expansion to stdout and nothing else.
    if target.ends_with("-pc-windows-msvc") {
        if let Some(msc_ver) = msc_ver() {
            println!("cargo:rustc-env=PYRE_MSC_VER={msc_ver}");
        }
    }
}

/// What the compiler makes of a preprocessor probe: `/EP` writes the
/// expansion to stdout and nothing else.  `None` when the probe cannot be
/// compiled at all.
fn expand(stem: &str, source: &str) -> Option<String> {
    let out_dir = std::env::var("OUT_DIR").ok()?;
    let probe = Path::new(&out_dir).join(format!("{stem}.c"));
    std::fs::write(&probe, source).ok()?;
    let output = cc::Build::new()
        .get_compiler()
        .to_command()
        .arg("/nologo")
        .arg("/EP")
        .arg(&probe)
        .output()
        .ok()?;
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// `_MSC_VER`, as the compiler itself expands it.  `None` when the probe
/// cannot be compiled, which leaves `sys.version` naming Rust alone.
fn msc_ver() -> Option<String> {
    let expanded = expand("pyre_msc_ver", "_MSC_VER\n")?;
    let digits: String = expanded.chars().filter(char::is_ascii_digit).collect();
    (!digits.is_empty()).then_some(digits)
}
