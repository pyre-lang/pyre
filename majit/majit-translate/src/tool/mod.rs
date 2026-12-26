//! `tool` — Rust port of `rpython/tool/`.
//!
//! Upstream `tool/` collects small, reusable helpers used across
//! `rpython/annotator/`, `rpython/rtyper/`, and `rpython/translator/`.
//! Only the subset required by the downstream ports lands; new
//! submodules appear as their dependencies are pulled in.
//!
//! | majit                 | rpython/tool/                 |
//! |-----------------------|-------------------------------|
//! | `algo::unionfind`     | `algo/unionfind.py`           |
//! | `ansi_print`          | `ansi_print.py`               |
//! | `error`               | `error.py`                    |
//! | `flattenrec`          | `flattenrec.py`               |
//! | `gcc_cache`           | `gcc_cache.py`                |
//! | `leakfinder`          | `leakfinder.py`               |
//! | `pairtype`            | `pairtype.py`                 |
//! | `sourcetools`         | `sourcetools.py`              |
//! | `udir`                | `udir.py`                     |

pub mod algo;
pub use majit_eci::{ansi_print, gcc_cache, udir};
pub mod error;
pub mod flattenrec;
pub mod leakfinder;
pub mod pairtype;
pub mod sourcetools;
