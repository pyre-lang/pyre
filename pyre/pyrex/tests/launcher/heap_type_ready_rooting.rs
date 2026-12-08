//! A chain of heap subclasses must still appear in the parent's
//! `__subclasses__()` after `w_type_set_mro` allocates the young MRO block.
//! That malloc collects; `type_create_new_type` has to reread the nascent type
//! before `w_type_ready` walks `bases` (`W_TypeObject.add_subclass`).
//!
//! `PYPY_GC_NURSERY=65536` makes a minor collection land inside that window
//! on a host whose default nursery would otherwise hold the whole run.

use std::path::PathBuf;
use std::process::Command;

const PYRE: &str = env!("CARGO_BIN_EXE_pyre-dynasm");

const PROGRAM: &str = "\
B = object
n = 0
while n < 200:
    class C(B):
        x = n
    if C.__base__ is not B:
        raise SystemExit('base')
    if C.__mro__[1] is not B:
        raise SystemExit('mro')
    if C not in B.__subclasses__():
        raise SystemExit('sub')
    if C.x != n:
        raise SystemExit('x')
    B = C
    n += 1
print(B.x)
";

fn run(label: &str, env: &[(&str, &str)]) -> String {
    let mut path = PathBuf::from(env!("CARGO_TARGET_TMPDIR"));
    path.push(format!("heap_type_ready_rooting_{label}.py"));
    std::fs::write(&path, PROGRAM).expect("write the program under test");

    let mut cmd = Command::new(PYRE);
    cmd.arg(&path);
    for (k, v) in env {
        cmd.env(k, v);
    }
    let out = cmd.output().expect("run the program under test");
    assert!(
        out.status.success(),
        "{label}: {}\n{}",
        out.status,
        String::from_utf8_lossy(&out.stderr),
    );
    String::from_utf8_lossy(&out.stdout).trim().to_string()
}

#[test]
fn default_nursery_heap_type_ready() {
    assert_eq!(run("default", &[]), "199");
}

#[test]
fn small_nursery_heap_type_ready() {
    assert_eq!(run("64k", &[("PYPY_GC_NURSERY", "65536")]), "199");
}
