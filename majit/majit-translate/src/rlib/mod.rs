//! `rlib` — Rust port of `rpython/rlib/` helpers.
//!
//! Only the subset required by downstream annotator / rtyper ports
//! lands; new submodules appear as their dependencies are pulled in.
//!
//! | majit                 | rpython/rlib/                 |
//! |-----------------------|-------------------------------|
//! | `entrypoint`          | `entrypoint.py`               |
//! | `jit`                 | `jit.py` (marker/extregistry half; the user hint API lives at `majit_metainterp::jit`) |
//! | `objectmodel`         | `objectmodel.py` (`we_are_translated` special case) |
//! | `rarithmetic`         | `rarithmetic.py`              |
//! | `rawrefcount`         | `rawrefcount.py` (`ExtRegistryEntry` half) |
//! | `rstring`             | `rstring.py`                  |
//! | `runicode`            | `runicode.py`                 |
//! | `rutf8`               | `rutf8.py`                    |

pub mod entrypoint;
pub mod jit;
pub mod objectmodel;
pub mod rarithmetic;
pub mod rawrefcount;
pub mod rstring;
pub mod runicode;
pub mod rutf8;
