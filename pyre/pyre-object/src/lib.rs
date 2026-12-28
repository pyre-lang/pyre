// `extern crate self as pyre_object;` lets `#[pyre_class]`'s emitted
// `::pyre_object::lltype::*` / `::pyre_object::PyObject` paths resolve
// to *this* crate when the macro is consumed from inside pyre-object
// itself (e.g. `descriptor.rs`, `function.rs`, …) instead of
// erroring with `unresolved module pyre_object`.
extern crate self as pyre_object;

/// Typed-payload binding macro: see `pyre/pyre-macros/src/lib.rs`.
pub use pyre_macros::pyre_class;

pub mod _pypy_generic_alias;
pub mod boolobject;
pub mod buffer;
pub mod bufferview;
pub mod bytearrayobject;
pub mod bytes_array;
pub mod bytesobject;
pub mod celldict;
pub mod complexobject;
pub mod cpybuffer;
pub mod descriptor;
pub mod dict_callbacks;
pub mod dict_eq_hook;
pub mod dictmultiobject;
pub mod dictproxyobject;
pub mod dictstrategy;
pub mod float_array;
pub mod floatobject;
pub mod function;
pub mod functional;
pub mod gateway;
pub mod gc_hook;
pub mod gc_interp;
pub mod gc_roots;
pub mod gc_storage;
pub mod generator;
pub mod gil_ready;
pub mod identitydict;
pub mod instancemethod;
pub mod int_array;
pub mod interp_array;
pub mod interp_exceptions;
pub mod interp_itertools;
pub mod interp_sre;
pub mod intobject;
pub mod iterobject;
pub mod kwargsdict;
pub mod lazyimport;
pub mod listobject;
pub mod lltype;
pub mod longobject;
pub mod lowlevel_string;
pub use lowlevel_string::jit_raw_memcopy;
pub mod mapdict;
pub mod memoryview;
pub mod module;
pub mod nestedscope;
pub mod noneobject;
pub mod object_array;
pub mod objectobject;
pub mod objlock;
pub mod operation;
pub mod pyobject;
pub mod quasiimmut;
pub mod rbuilder;
pub mod rdict;
pub mod rint;
pub mod rlist;
pub mod rordereddict;
pub mod rordereddict_entries;
pub mod rshrinklist;
pub mod rstring;
pub mod rutf8;
pub mod rweakkeydict;
pub mod rweakvaldict;
pub mod sentinel;
pub mod setobject;
pub mod sliceobject;
pub mod slots;
pub mod special;
pub mod specialisedtupleobject;
pub mod tagged_int;
pub mod tupleobject;
pub mod typedef;
pub mod typeobject;
pub mod unicode_array;
pub mod unicodeobject;
pub mod weakref;

pub use _pypy_generic_alias::*;
pub use boolobject::*;
pub use bytearrayobject::*;
pub use bytesobject::*;
pub use complexobject::*;
pub use descriptor::*;
pub use dictmultiobject::*;
pub use dictproxyobject::*;
pub use float_array::*;
pub use floatobject::*;
pub use function::*;
pub use functional::*;
pub use gc_hook::*;
pub use generator::*;
pub use int_array::*;
pub use interp_exceptions::*;
pub use interp_itertools::*;
pub use intobject::*;
pub use iterobject::*;
pub use lazyimport::*;
pub use listobject::*;
pub use longobject::*;
pub use module::*;
pub use nestedscope::*;
pub use noneobject::*;
pub use object_array::*;
pub use objectobject::*;
pub use pyobject::*;
pub use sentinel::*;
pub use setobject::*;
pub use sliceobject::*;
pub use special::*;
pub use specialisedtupleobject::*;
pub use tupleobject::*;
pub use typedef::*;
pub use typeobject::*;
pub use unicodeobject::*;

#[cfg(majit_fnaddr_fragments)]
pub(crate) mod __majit_fnaddr {
    include!(concat!(env!("MAJIT_FNADDR_PUBLICATION_DIR"), "/__index.rs"));
}

#[cfg(majit_fnaddr_fragments)]
pub use __majit_fnaddr::generated_fnaddr_rows;

#[cfg(not(majit_fnaddr_fragments))]
pub fn generated_fnaddr_rows() -> Vec<(&'static str, i64, i64)> {
    Vec::new()
}
