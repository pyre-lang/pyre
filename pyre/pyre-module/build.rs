//! Compile crate ECIs (`seh.c`, `longdouble.c`) and, when the host can
//! link it, the `_minimal_curses` wrappers.
//!
//! `fficurses.py guess_eci` keeps the first ECI with `setupterm` and
//! raises `ImportError` when none has it, which leaves `_minimal_curses`
//! out (no cfg). Once a candidate is chosen, a later failure is a build
//! error. `term.h` is included only in that translation unit.
#![allow(clippy::disallowed_methods, clippy::disallowed_types)]

use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Uppercase `int` names `pypy/module/_minimal_curses` exposes. A header
/// that does not define one contributes nothing; the value is never
/// written here.
const CURSES_NAMES: &[&str] = &[
    "ALL_MOUSE_EVENTS",
    "A_ALTCHARSET",
    "A_ATTRIBUTES",
    "A_BLINK",
    "A_BOLD",
    "A_CHARTEXT",
    "A_COLOR",
    "A_DIM",
    "A_HORIZONTAL",
    "A_INVIS",
    "A_LEFT",
    "A_LOW",
    "A_NORMAL",
    "A_PROTECT",
    "A_REVERSE",
    "A_RIGHT",
    "A_STANDOUT",
    "A_TOP",
    "A_UNDERLINE",
    "A_VERTICAL",
    "BUTTON1_CLICKED",
    "BUTTON1_DOUBLE_CLICKED",
    "BUTTON1_PRESSED",
    "BUTTON1_RELEASED",
    "BUTTON1_TRIPLE_CLICKED",
    "BUTTON2_CLICKED",
    "BUTTON2_DOUBLE_CLICKED",
    "BUTTON2_PRESSED",
    "BUTTON2_RELEASED",
    "BUTTON2_TRIPLE_CLICKED",
    "BUTTON3_CLICKED",
    "BUTTON3_DOUBLE_CLICKED",
    "BUTTON3_PRESSED",
    "BUTTON3_RELEASED",
    "BUTTON3_TRIPLE_CLICKED",
    "BUTTON4_CLICKED",
    "BUTTON4_DOUBLE_CLICKED",
    "BUTTON4_PRESSED",
    "BUTTON4_RELEASED",
    "BUTTON4_TRIPLE_CLICKED",
    "BUTTON_ALT",
    "BUTTON_CTRL",
    "BUTTON_SHIFT",
    "COLOR_BLACK",
    "COLOR_BLUE",
    "COLOR_CYAN",
    "COLOR_GREEN",
    "COLOR_MAGENTA",
    "COLOR_RED",
    "COLOR_WHITE",
    "COLOR_YELLOW",
    "ERR",
    "KEY_A1",
    "KEY_A3",
    "KEY_B2",
    "KEY_BACKSPACE",
    "KEY_BEG",
    "KEY_BREAK",
    "KEY_BTAB",
    "KEY_C1",
    "KEY_C3",
    "KEY_CANCEL",
    "KEY_CATAB",
    "KEY_CLEAR",
    "KEY_CLOSE",
    "KEY_COMMAND",
    "KEY_COPY",
    "KEY_CREATE",
    "KEY_CTAB",
    "KEY_DC",
    "KEY_DL",
    "KEY_DOWN",
    "KEY_EIC",
    "KEY_END",
    "KEY_ENTER",
    "KEY_EOL",
    "KEY_EOS",
    "KEY_EXIT",
    "KEY_F0",
    "KEY_F1",
    "KEY_F10",
    "KEY_F11",
    "KEY_F12",
    "KEY_F13",
    "KEY_F14",
    "KEY_F15",
    "KEY_F16",
    "KEY_F17",
    "KEY_F18",
    "KEY_F19",
    "KEY_F2",
    "KEY_F20",
    "KEY_F21",
    "KEY_F22",
    "KEY_F23",
    "KEY_F24",
    "KEY_F25",
    "KEY_F26",
    "KEY_F27",
    "KEY_F28",
    "KEY_F29",
    "KEY_F3",
    "KEY_F30",
    "KEY_F31",
    "KEY_F32",
    "KEY_F33",
    "KEY_F34",
    "KEY_F35",
    "KEY_F36",
    "KEY_F37",
    "KEY_F38",
    "KEY_F39",
    "KEY_F4",
    "KEY_F40",
    "KEY_F41",
    "KEY_F42",
    "KEY_F43",
    "KEY_F44",
    "KEY_F45",
    "KEY_F46",
    "KEY_F47",
    "KEY_F48",
    "KEY_F49",
    "KEY_F5",
    "KEY_F50",
    "KEY_F51",
    "KEY_F52",
    "KEY_F53",
    "KEY_F54",
    "KEY_F55",
    "KEY_F56",
    "KEY_F57",
    "KEY_F58",
    "KEY_F59",
    "KEY_F6",
    "KEY_F60",
    "KEY_F61",
    "KEY_F62",
    "KEY_F63",
    "KEY_F7",
    "KEY_F8",
    "KEY_F9",
    "KEY_FIND",
    "KEY_HELP",
    "KEY_HOME",
    "KEY_IC",
    "KEY_IL",
    "KEY_LEFT",
    "KEY_LL",
    "KEY_MARK",
    "KEY_MAX",
    "KEY_MESSAGE",
    "KEY_MIN",
    "KEY_MOUSE",
    "KEY_MOVE",
    "KEY_NEXT",
    "KEY_NPAGE",
    "KEY_OPEN",
    "KEY_OPTIONS",
    "KEY_PPAGE",
    "KEY_PREVIOUS",
    "KEY_PRINT",
    "KEY_REDO",
    "KEY_REFERENCE",
    "KEY_REFRESH",
    "KEY_REPLACE",
    "KEY_RESET",
    "KEY_RESIZE",
    "KEY_RESTART",
    "KEY_RESUME",
    "KEY_RIGHT",
    "KEY_SAVE",
    "KEY_SBEG",
    "KEY_SCANCEL",
    "KEY_SCOMMAND",
    "KEY_SCOPY",
    "KEY_SCREATE",
    "KEY_SDC",
    "KEY_SDL",
    "KEY_SELECT",
    "KEY_SEND",
    "KEY_SEOL",
    "KEY_SEXIT",
    "KEY_SF",
    "KEY_SFIND",
    "KEY_SHELP",
    "KEY_SHOME",
    "KEY_SIC",
    "KEY_SLEFT",
    "KEY_SMESSAGE",
    "KEY_SMOVE",
    "KEY_SNEXT",
    "KEY_SOPTIONS",
    "KEY_SPREVIOUS",
    "KEY_SPRINT",
    "KEY_SR",
    "KEY_SREDO",
    "KEY_SREPLACE",
    "KEY_SRESET",
    "KEY_SRIGHT",
    "KEY_SRSUME",
    "KEY_SSAVE",
    "KEY_SSUSPEND",
    "KEY_STAB",
    "KEY_SUNDO",
    "KEY_SUSPEND",
    "KEY_UNDO",
    "KEY_UP",
    "OK",
    "REPORT_MOUSE_POSITION",
];

#[path = "../../scripts/fnaddr_publication_build.rs"]
mod fnaddr_publication_build;

fn main() {
    fnaddr_publication_build::emit("pyre-module");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rustc-check-cfg=cfg(pyre_minimal_curses)");
    println!("cargo:rustc-check-cfg=cfg(rsocket_have_sockaddr_qrtr)");
    println!("cargo:rustc-check-cfg=cfg(rsocket_have_sockaddr_alg)");
    println!("cargo:rustc-check-cfg=cfg(rpoll_have_ppoll)");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_PPOLL");
    if std::env::var("DEP_MAJIT_RLIB_HAVE_PPOLL").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rpoll_have_ppoll");
    }
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_SOCKADDR_QRTR");
    println!("cargo:rerun-if-env-changed=DEP_MAJIT_RLIB_HAVE_SOCKADDR_ALG");
    if std::env::var("DEP_MAJIT_RLIB_HAVE_SOCKADDR_QRTR").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rsocket_have_sockaddr_qrtr");
    }
    if std::env::var("DEP_MAJIT_RLIB_HAVE_SOCKADDR_ALG").as_deref() == Ok("1") {
        println!("cargo:rustc-cfg=rsocket_have_sockaddr_alg");
    }
    majit_eci::build::compile_crate_ecis(&majit_eci::ExternalCompilationInfo::default());
    if curses_probe_enabled() {
        configure_minimal_curses();
    }
    if std::env::var_os("CARGO_CFG_WINDOWS").is_some() {
        configure_crt_assembly_version();
    }
}

/// `msvcrtmodule.c` builds `CRT_ASSEMBLY_VERSION` from crtversion.h's
/// `_VC_CRT_{MAJOR,MINOR,BUILD,RBUILD}_VERSION`, and leaves the name out when
/// any of them is undefined. The probe runs only where the build compiles for
/// the host it runs on; elsewhere the name is left out the same way.
fn configure_crt_assembly_version() {
    const PARTS: [&str; 4] = [
        "_VC_CRT_MAJOR_VERSION",
        "_VC_CRT_MINOR_VERSION",
        "_VC_CRT_BUILD_VERSION",
        "_VC_CRT_RBUILD_VERSION",
    ];
    let host = std::env::var("HOST").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    let version = if host == target && target.ends_with("-msvc") {
        let cconfig = majit_eci::rffi_platform::CConfig {
            compilation_info: majit_eci::ExternalCompilationInfo {
                includes: vec!["crtversion.h".into()],
                ..Default::default()
            },
            entries: PARTS
                .iter()
                .map(|name| {
                    (
                        (*name).to_string(),
                        majit_eci::rffi_platform::CConfigEntry::DefinedConstantInteger(
                            (*name).to_string(),
                        ),
                    )
                })
                .collect(),
            single_entries: vec![],
        };
        majit_eci::rffi_platform::configure(&cconfig, false)
            .ok()
            .and_then(|results| {
                let parts: Option<Vec<String>> = PARTS
                    .iter()
                    .map(|name| match results.iter().find(|(n, _)| n == name) {
                        Some((_, majit_eci::rffi_platform::ConfigValue::Int(v))) => {
                            Some(v.to_string())
                        }
                        _ => None,
                    })
                    .collect();
                parts.map(|parts| parts.join("."))
            })
    } else {
        None
    };
    fs::write(
        out_dir().join("msvcrt_crt_assembly_version.rs"),
        format!("{version:?}"),
    )
    .expect("write msvcrt_crt_assembly_version.rs");
}

/// `fficurses.py guess_eci` runs on the host that will execute the
/// module. A cross compile (wasm included) leaves the module out, the
/// same as a failed probe.
fn curses_probe_enabled() -> bool {
    if std::env::var_os("CARGO_CFG_UNIX").is_none() {
        return false;
    }
    if std::env::var_os("CARGO_FEATURE_HOST_ENV").is_none() {
        return false;
    }
    if std::env::var_os("CARGO_FEATURE_SANDBOX").is_some() {
        return false;
    }
    let target = std::env::var("TARGET").unwrap_or_default();
    if target.contains("wasm32") {
        return false;
    }
    let host = std::env::var("HOST").unwrap_or_default();
    host == target
}

fn out_dir() -> PathBuf {
    PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"))
}

fn record_failure(eci: &majit_eci::ExternalCompilationInfo, detail: &[u8]) {
    let mut buf = format!(
        "libs={:?} dirs={:?} includes={:?} compile={:?} link_extra={:?}\n",
        eci.libraries, eci.library_dirs, eci.includes, eci.compile_extra, eci.link_extra
    )
    .into_bytes();
    buf.extend_from_slice(detail);
    let _ = fs::write(out_dir().join("curses_probe_last_stderr.txt"), buf);
}

/// `fficurses.py` prefix includes: `ncurses/curses.h`/`ncurses/term.h` or
/// `curses.h`/`term.h`.
fn apply_ncurses_prefix(ncurses_prefix: bool) -> Vec<String> {
    if ncurses_prefix {
        vec!["ncurses/curses.h".into(), "ncurses/term.h".into()]
    } else {
        vec!["curses.h".into(), "term.h".into()]
    }
}

/// `fficurses.py guess_eci`: keep the first ECI with `setupterm`. No
/// candidate leaves `_minimal_curses` out; a later failure panics.
fn configure_minimal_curses() {
    if let Some(eci) = guess_eci() {
        accept(&eci);
    }
}

/// `fficurses.py guess_eci` keeps the first ECI with `setupterm`.
fn guess_eci() -> Option<majit_eci::ExternalCompilationInfo> {
    if let Some(eci) = config_tool("ncursesw6-config").and_then(keep_setupterm) {
        return Some(eci);
    }
    if let Some(eci) = config_tool("ncurses5-config").and_then(keep_setupterm) {
        return Some(eci);
    }
    // `try_tools` asks pkg-config for ncursesw twice.
    if let Some(eci) = pkg_config_ncursesw().and_then(keep_setupterm) {
        return Some(eci);
    }
    if let Some(eci) = pkg_config_ncursesw().and_then(keep_setupterm) {
        return Some(eci);
    }
    cflags_ldflags_grid().into_iter().find_map(keep_setupterm)
}

fn keep_setupterm(
    eci: majit_eci::ExternalCompilationInfo,
) -> Option<majit_eci::ExternalCompilationInfo> {
    if has_setupterm(&eci) {
        Some(eci)
    } else {
        record_failure(&eci, b"rffi_platform.Has(\"setupterm\") failed\n");
        None
    }
}

fn has_setupterm(eci: &majit_eci::ExternalCompilationInfo) -> bool {
    let cconfig = majit_eci::rffi_platform::CConfig {
        compilation_info: eci.clone(),
        entries: vec![],
        single_entries: vec![(
            "HAS".into(),
            majit_eci::rffi_platform::CConfigSingleEntry::Has("setupterm".into()),
        )],
    };
    match majit_eci::rffi_platform::configure(&cconfig, false) {
        Ok(results) => matches!(
            results.iter().find(|(n, _)| n == "HAS"),
            Some((_, majit_eci::rffi_platform::ConfigValue::Bool(true)))
        ),
        Err(_) => false,
    }
}

fn config_tool(name: &str) -> Option<majit_eci::ExternalCompilationInfo> {
    let cflags = command_stdout(name, &["--cflags"])?;
    let libs = command_stdout(name, &["--libs"])?;
    candidate_from_flags(&cflags, &libs, false)
}

fn pkg_config_ncursesw() -> Option<majit_eci::ExternalCompilationInfo> {
    let exists = Command::new("pkg-config")
        .args(["ncursesw", "--exists"])
        .status()
        .ok()?;
    if !exists.success() {
        return None;
    }
    let cflags = command_stdout("pkg-config", &["ncursesw", "--cflags"])?;
    let libs = command_stdout("pkg-config", &["ncursesw", "--libs"])?;
    candidate_from_flags(&cflags, &libs, false)
}

fn command_stdout(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
}

/// `from_compiler_flags` / `from_linker_flags`. A flag in the wrong
/// group drops the candidate, as those parsers raise `ValueError`.
fn candidate_from_flags(
    cflags: &str,
    libs: &str,
    ncurses_prefix: bool,
) -> Option<majit_eci::ExternalCompilationInfo> {
    let compile = majit_eci::ExternalCompilationInfo::from_compiler_flags(cflags).ok()?;
    let link = majit_eci::ExternalCompilationInfo::from_linker_flags(libs).ok()?;
    let includes = majit_eci::ExternalCompilationInfo {
        includes: apply_ncurses_prefix(ncurses_prefix),
        ..majit_eci::ExternalCompilationInfo::default()
    };
    Some(compile.merge(&[&link, &includes]))
}

fn cflags_ldflags_grid() -> Vec<majit_eci::ExternalCompilationInfo> {
    let cflags: [(Vec<String>, bool); 4] = [
        (Vec::new(), false),
        (vec!["/usr/include/ncurses".to_string()], false),
        (vec!["/usr/include/ncursesw".to_string()], false),
        (Vec::new(), true),
    ];
    let ldflags: [(Vec<String>, Vec<String>); 6] = [
        (vec!["curses".to_string(), "tinfo".to_string()], Vec::new()),
        (vec!["curses".to_string()], Vec::new()),
        (vec!["ncurses".to_string(), "tinfo".to_string()], Vec::new()),
        (vec!["ncurses".to_string()], Vec::new()),
        (vec!["ncurses".to_string()], vec!["/usr/lib64".to_string()]),
        (vec!["ncursesw".to_string()], vec!["/usr/lib64".to_string()]),
    ];
    let mut out = Vec::new();
    for (include_dirs, ncurses_prefix) in cflags {
        for (libraries, library_dirs) in &ldflags {
            let includes = apply_ncurses_prefix(ncurses_prefix);
            out.push(majit_eci::ExternalCompilationInfo {
                include_dirs: include_dirs.clone(),
                library_dirs: library_dirs.clone(),
                libraries: libraries.clone(),
                includes,
                ..majit_eci::ExternalCompilationInfo::default()
            });
        }
    }
    out
}

/// Constants probe (`moduledef.py` copying host `_curses` constants), then
/// the wrapper compile, `link_eci` and the cfg. After `guess_eci` chose
/// this ECI, a failure is a build error.
fn accept(eci: &majit_eci::ExternalCompilationInfo) {
    let stdout = match run_probe(eci) {
        Ok(stdout) => stdout,
        Err(detail) => {
            panic!(
                "fficurses.py: constants probe failed after guess_eci: {}",
                String::from_utf8_lossy(&detail)
            );
        }
    };
    let Some(body) = constants_body(&stdout) else {
        panic!("fficurses.py: constants_body failed after guess_eci: {stdout}");
    };
    let path = out_dir().join("curses_ints.c");
    if let Err(err) = fs::write(&path, body) {
        panic!("{}: {err}", path.display());
    }
    if !compile_wrapper(eci) {
        panic!("fficurses wrapper failed to compile");
    }
    majit_eci::build::link_eci(eci);
    // `_link_args_from_eci` appends `link_extra` to the final link line.
    // Numbered metadata is what a dependent binary passes to its own link.
    for (index, extra) in eci.link_extra.iter().enumerate() {
        // `cargo::metadata=KEY=VALUE` is `DEP_PYRE_MINIMAL_CURSES_KEY`.
        println!("cargo::metadata=LINK_ARG_{index}={extra}");
    }
    println!("cargo:rustc-cfg=pyre_minimal_curses");
    let _ = fs::remove_file(out_dir().join("curses_probe_last_stderr.txt"));
}

fn run_probe(eci: &majit_eci::ExternalCompilationInfo) -> Result<String, Vec<u8>> {
    let dir = out_dir();
    let src = dir.join("curses_const_probe.c");
    let bin = dir.join("curses_const_probe");
    fs::write(&src, probe_source(eci)).map_err(|err| err.to_string().into_bytes())?;
    let mut cmd = cc::Build::new().get_compiler().to_command();
    cmd.arg("-o").arg(&bin);
    for dir in &eci.include_dirs {
        cmd.arg(format!("-I{dir}"));
    }
    for extra in &eci.compile_extra {
        cmd.arg(extra);
    }
    cmd.arg(&src);
    for library_dir in &eci.library_dirs {
        cmd.arg(format!("-L{library_dir}"));
    }
    for extra in &eci.link_extra {
        cmd.arg(extra);
    }
    for lib in &eci.libraries {
        cmd.arg(format!("-l{lib}"));
    }
    let compiled = cmd
        .output()
        .map_err(|err| format!("spawn compiler: {err}").into_bytes())?;
    if !compiled.status.success() {
        let mut detail = compiled.stderr;
        detail.extend_from_slice(&compiled.stdout);
        return Err(detail);
    }
    let ran = Command::new(&bin)
        .output()
        .map_err(|err| format!("spawn probe: {err}").into_bytes())?;
    if !ran.status.success() {
        return Err(ran.stderr);
    }
    Ok(String::from_utf8_lossy(&ran.stdout).into_owned())
}

fn probe_source(eci: &majit_eci::ExternalCompilationInfo) -> String {
    let mut src = String::new();
    eci.write_c_header(&mut src);
    src.push_str("#include <stdio.h>\n");
    src.push_str(
        "int main(void) {\n\
             void *volatile kept = 0;\n\
             kept = (void *)setupterm;\n\
             kept = (void *)tigetstr;\n\
             kept = (void *)tparm;\n\
             if (kept == 0) return 1;\n",
    );
    for name in CURSES_NAMES {
        // `_curses._setup` skips `keyname(KEY_MIN..KEY_MAX)` and `A_INVIS`
        // when `_m_NetBSD` (`__NetBSD__` in `_curses_build.py`). `KEY_MIN`
        // and `KEY_MAX` are in the unconditional copy list.
        if suppressed_on_netbsd(name) {
            src.push_str("#ifndef __NetBSD__\n");
        }
        // `curses.h` spells function keys as `#define KEY_F(n) (KEY_F0+(n))`.
        // `KEY_F1`..`KEY_F63` are not object-like macros, so `#ifdef KEY_F1`
        // is false wherever the header only provides `KEY_F`.
        if let Some(n) = key_f_index(name) {
            src.push_str("#if defined(");
            src.push_str(name);
            src.push_str(")\n");
            push_const_printf(&mut src, name, name);
            src.push_str("#elif defined(KEY_F)\n");
            push_const_printf(&mut src, name, &format!("KEY_F({n})"));
            src.push_str("#endif\n");
        } else {
            src.push_str("#ifdef ");
            src.push_str(name);
            src.push('\n');
            push_const_printf(&mut src, name, name);
            src.push_str("#endif\n");
        }
        if suppressed_on_netbsd(name) {
            src.push_str("#endif\n");
        }
    }
    src.push_str("    return 0;\n}\n");
    src
}

/// `KEY_*` from `keyname()`, plus `A_INVIS`. `KEY_MIN` and `KEY_MAX` stay.
fn suppressed_on_netbsd(name: &str) -> bool {
    if name == "A_INVIS" {
        return true;
    }
    name.starts_with("KEY_") && name != "KEY_MIN" && name != "KEY_MAX"
}

/// `KEY_F1`..`KEY_F63`. `KEY_F0` stays an object-like macro.
fn key_f_index(name: &str) -> Option<&str> {
    let rest = name.strip_prefix("KEY_F")?;
    if rest.is_empty() || rest.starts_with('0') || !rest.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let n: u32 = rest.parse().ok()?;
    if (1..=63).contains(&n) {
        Some(rest)
    } else {
        None
    }
}

fn push_const_printf(src: &mut String, name: &str, expr: &str) {
    src.push_str("    printf(\"(\\\"");
    src.push_str(name);
    src.push_str("\\\", %lld),\\n\", (long long)(");
    src.push_str(expr);
    src.push_str("));\n");
}

/// Keep a line only when it is `("NAME", <integer>),` and `NAME` is one
/// of [`CURSES_NAMES`]. Anything else rejects the candidate.
fn constants_body(stdout: &str) -> Option<String> {
    let mut elements = String::new();
    let mut seen = std::collections::BTreeSet::new();
    for line in stdout.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let (name, value) = parse_const_line(line)?;
        if !CURSES_NAMES.contains(&name.as_str()) || !seen.insert(name.clone()) {
            return None;
        }
        elements.push_str(&format!("    {{\"{name}\", {value}}},\n"));
    }
    if elements.is_empty() {
        None
    } else {
        Some(format!(
            "struct rpy_curses_int_entry {{\n    const char *name;\n    long long value;\n}};\n\
             static const struct rpy_curses_int_entry RPY_CURSES_INTS[] = {{\n{elements}}};\n\
             int rpy_curses_int_count(void) {{\n\
                 return (int)(sizeof RPY_CURSES_INTS / sizeof RPY_CURSES_INTS[0]);\n\
             }}\n\
             const char *rpy_curses_int_name(int index) {{\n\
                 return RPY_CURSES_INTS[index].name;\n\
             }}\n\
             long long rpy_curses_int_value(int index) {{\n\
                 return RPY_CURSES_INTS[index].value;\n\
             }}\n"
        ))
    }
}

fn parse_const_line(line: &str) -> Option<(String, String)> {
    let rest = line.strip_prefix("(\"")?.strip_suffix("),")?;
    let (name, value) = rest.split_once("\", ")?;
    if name.is_empty()
        || !name
            .chars()
            .all(|ch| ch.is_ascii_uppercase() || ch.is_ascii_digit() || ch == '_')
    {
        return None;
    }
    let digits = value.strip_prefix('-').unwrap_or(value);
    if digits.is_empty() || !digits.chars().all(|ch| ch.is_ascii_digit()) {
        return None;
    }
    if digits.len() > 1 && digits.starts_with('0') {
        return None;
    }
    Some((name.to_string(), value.to_string()))
}

/// `fficurses.py` `post_include_bits` prototypes, without `RPY_EXTERN`.
const FFICURSES_DECLS: &str = "\
int rpy_curses_setupterm(char *, int, int *);
char *rpy_curses_tigetstr(char *);
char *rpy_curses_tparm(char *, int, int, int, int, int, int, int, int, int);";

/// `fficurses.py` `separate_module_sources` wrapper bodies, without `RPY_EXTERN`.
const FFICURSES_WRAPPERS: &str = "\
int rpy_curses_setupterm(char *t, int fd, int *errret) {
    return setupterm(t, fd, errret);
}

char *rpy_curses_tigetstr(char *capname) {
    char *res = tigetstr(capname);
    if (res == (char *)-1)
        res = NULL;
    return res;
}

char *rpy_curses_tparm(char *str, int x0, int x1, int x2, int x3,
                       int x4, int x5, int x6, int x7, int x8) {
    return tparm(str, x0, x1, x2, x3, x4, x5, x6, x7, x8);
}
";

fn compile_wrapper(eci: &majit_eci::ExternalCompilationInfo) -> bool {
    let include_lines = eci
        .includes
        .iter()
        .map(|incl| format!("#include <{incl}>"))
        .collect::<Vec<_>>()
        .join("\n");
    // `fficurses.py`'s `eci.copy_without('includes')`: `term.h` defines
    // lower-case macros such as `lines`, so its includes stay in this one
    // source.
    let eci = eci.copy_without(&["includes"]);
    let ints = out_dir().join("curses_ints.c");
    let Some(ints) = ints.to_str() else {
        return false;
    };
    let extra = majit_eci::ExternalCompilationInfo {
        post_include_bits: vec![FFICURSES_DECLS.into()],
        separate_module_sources: vec![format!("\n{include_lines}\n{FFICURSES_WRAPPERS}")],
        separate_module_files: vec![ints.to_string()],
        ..majit_eci::ExternalCompilationInfo::default()
    };
    let eci = eci.merge(&[&extra]);
    majit_eci::build::compile_eci(&eci, "pyre_minimal_curses").is_ok()
}
