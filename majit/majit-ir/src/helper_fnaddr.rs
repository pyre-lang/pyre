//! Process-wide registry of macro-emitted residual-call trampolines.
//!
//! `#[dont_look_inside]` / `#[elidable]` (and the rest of that family) emit
//! an `extern "C"` trampoline next to the annotated function. This slice
//! publishes `(path, address, arity, abi)` for each trampoline whose ABI
//! matches what the codewriter records, so a residual callee has a real
//! address without a hand-maintained list.
//!
//! The address is captured in the defining crate (`fn as *const ()` in that
//! crate's static or constructor). Taking `fn as usize` in another crate can
//! produce a second wasm32 table slot; reading the stored pointer bits does
//! not.
//!
//! `distributed_slice` is not implemented for wasm32; that target fills
//! [`WASM_HELPER_FNADDRS`] from a constructor instead.
//!
//! `#[prebuilt_static]` on a `PyType` static publishes that class singleton
//! through [`PREBUILT_CLASS_STATICS`]. An `Atomic*` static publishes a
//! nullary getter through [`HELPER_FNADDRS`] instead.

/// Suffix of the symbol naming a function's own entry point.
///
/// `lltype.py getfunctionptr(graph)` is one address, used both as the target
/// of a call and as a value stored in a field. A Rust function that returns a
/// `Result` or takes a multiword parameter has two: the word-ABI adapter a
/// residual call runs, published under the graph's path, and the function
/// itself, which is what compiled Rust code calls through a stored pointer.
/// A function constant used as a value names the second one.
pub const NATIVE_ENTRY_SUFFIX: &str = "$native";

/// The graph path of a [`NATIVE_ENTRY_SUFFIX`] symbol, `None` for any other.
pub fn native_entry_base(path: &str) -> Option<&str> {
    path.strip_suffix(NATIVE_ENTRY_SUFFIX)
}

/// `(function entry, word-ABI entry)`, sorted by the first.
static NATIVE_ENTRIES: std::sync::OnceLock<Vec<(i64, i64)>> = std::sync::OnceLock::new();

/// Pair every published [`NATIVE_ENTRY_SUFFIX`] row with the row of its base
/// path. A row whose base is unpublished has no word-ABI entry.
/// `generated` holds `(function, entry)` of the generated adapters: interpreter
/// data stores a function whose constant no graph names.
/// A two-GC-pointer tuple helper publishes its native pair under `$native`
/// and the TupleRepr GCREF adapter under the graph path; this table is the
/// only native→word map [`word_entry`] consults.
pub fn native_entry_pairs(
    rows: &[(&'static str, i64)],
    by_path: impl Fn(&str) -> Option<i64>,
    generated: Vec<(i64, i64)>,
) -> Vec<(i64, i64)> {
    let mut pairs: Vec<(i64, i64)> = rows
        .iter()
        .filter_map(|&(path, native)| {
            let word = by_path(native_entry_base(path)?)?;
            (word != native).then_some((native, word))
        })
        .collect();
    pairs.extend(
        generated
            .into_iter()
            .filter(|&(native, word)| word != native),
    );
    pairs.sort_unstable();
    // Two functions the linker folded onto one address behave alike, so
    // either adapter serves both.
    pairs.dedup_by_key(|pair| pair.0);
    pairs
}

/// Install the pairs [`word_entry`] answers from. The first install wins.
pub fn set_native_entries(pairs: Vec<(i64, i64)>) {
    let _ = NATIVE_ENTRIES.set(pairs);
}

/// The word-ABI entry of the function whose own entry is `addr`.
pub fn word_entry_of_native(addr: i64) -> Option<i64> {
    let pairs = NATIVE_ENTRIES.get()?;
    pairs
        .binary_search_by_key(&addr, |pair| pair.0)
        .ok()
        .map(|index| pairs[index].1)
}

/// Address a residual call of `addr` runs: a function pointer loaded from a
/// field is the function's own entry. Elidable: the pairs never change once
/// installed, so a trace may record it as a pure call.
pub extern "C" fn word_entry(addr: i64) -> i64 {
    word_entry_of_native(addr).unwrap_or(addr)
}

/// A fieldless enum a residual call passes as its discriminant word.
/// # Safety: `from_discriminant` must return a valid value for every
/// discriminant of `Self`; implement it only through the derive.
pub unsafe trait FieldlessEnumArg: Copy {
    fn from_discriminant(d: i64) -> Self;
}

/// Residual pair of GC pointers packed as one TupleRepr GCREF word.
///
/// `rtuple.py` `TupleRepr.lowleveltype` is one GCREF. The native Rust pair is
/// two words. The element type owns the pack so a proc-macro expansion names
/// no runtime crate.
pub trait GcPointerPairItem {
    fn pair_to_word(item0: *mut Self, item1: *mut Self) -> i64;
}

/// One residual-call trampoline the macros published.
#[derive(Clone, Copy)]
pub struct HelperFnAddr {
    /// `concat!(module_path!(), "::", stringify!(name))` of the annotated
    /// function — the `FunctionPath` a residual call names. Inherent `&self`
    /// trampolines keep this free-function spelling and carry the impl type
    /// in [`Self::impl_fnaddr_binding`].
    pub path: &'static str,
    /// Trampoline pointer captured in the defining crate.
    addr: *const (),
    /// Argument count in source order, matching the trampoline.
    pub arity: u8,
    /// Word-class string of the trampoline the macros emitted.
    ///
    /// One char per argument word (`f` for an `f64`/`f32` parameter, `w`
    /// otherwise; a pair-slice that becomes two words is `ww`), then `>`,
    /// then the result (`v` / `w` / `f`). Empty for a hand-listed row that
    /// carries no macro ABI.
    pub abi: &'static str,
    /// `Some(type_name::<Self>())` for an inherent `&self` trampoline, the
    /// string itself captured in the defining impl. Free functions leave
    /// this `None`. `#[jit_module]` records the same triple as
    /// `(module_path!(), impl_type_as_written, method)`.
    impl_type_name: Option<&'static str>,
}

// Safety: `path` is `'static` and `addr` is a process-global function
// pointer; sharing across threads is sound.
unsafe impl Sync for HelperFnAddr {}
unsafe impl Send for HelperFnAddr {}

impl HelperFnAddr {
    /// Build a registry row. Called from a `const` static initializer in the
    /// defining crate, where `fn as *const ()` is a valid initializer.
    pub const fn new(path: &'static str, addr: *const (), arity: u8, abi: &'static str) -> Self {
        Self {
            path,
            addr,
            arity,
            abi,
            impl_type_name: None,
        }
    }

    /// Registry row for an inherent `&self` trampoline.
    ///
    /// `impl_type_name` is `type_name::<Self>()` captured in the impl so
    /// [`Self::impl_fnaddr_binding`] can feed
    /// `CallControl::register_macro_impl_helper_trace_fnaddr`. The ctor
    /// evaluates the string in the defining crate; merge must not call a
    /// `fn() -> &'static str` table slot to recover it.
    pub const fn new_impl_method(
        path: &'static str,
        addr: *const (),
        arity: u8,
        abi: &'static str,
        impl_type_name: &'static str,
    ) -> Self {
        Self {
            path,
            addr,
            arity,
            abi,
            impl_type_name: Some(impl_type_name),
        }
    }

    /// Address captured in the defining crate, as a `usize`.
    pub fn get(&self) -> usize {
        self.addr as usize
    }

    /// Inherent `&self` trampoline, keyed as `module::Type::method`.
    pub fn is_impl_method(&self) -> bool {
        self.impl_type_name.is_some()
    }

    /// `(module_path_with_crate, impl_type_as_written, method)` for
    /// `CallControl::register_macro_impl_helper_trace_fnaddr`.
    ///
    /// `impl_type_as_written` is the suffix of `type_name::<Self>()` after
    /// `module_path!()`, or after the crate segment when the impl type lives
    /// in another module — the same bare / qualified spelling `#[jit_module]`
    /// takes from the `impl` header.
    pub fn impl_fnaddr_binding(&self) -> Option<(&'static str, &'static str, &'static str)> {
        let type_name = self.impl_type_name?;
        let (module, method) = self.path.rsplit_once("::")?;
        let impl_type = type_name
            .strip_prefix(module)
            .and_then(|rest| rest.strip_prefix("::"))
            .filter(|rest| !rest.is_empty())
            .or_else(|| {
                let crate_name = module.split_once("::").map(|(crate_name, _)| crate_name)?;
                type_name
                    .strip_prefix(crate_name)
                    .and_then(|rest| rest.strip_prefix("::"))
                    .filter(|rest| !rest.is_empty())
            })
            .unwrap_or(type_name);
        Some((module, impl_type, method))
    }

    /// Type-qualified `jit_trace_fnaddrs` keys for an inherent `&self`
    /// trampoline.
    ///
    /// [`Self::path`] is the free-function spelling (`module::method`).
    /// Residual reloc keys use `module::Type::method` and `crate::Type::method`.
    /// Wasm32 table slots are not stable across `fn as *const ()` cast sites,
    /// so merge publishes these keys with the address captured in the
    /// defining impl.
    pub fn impl_method_fnaddr_paths(&self) -> Vec<String> {
        let Some((module, impl_type, method)) = self.impl_fnaddr_binding() else {
            return Vec::new();
        };
        let mut paths = vec![format!("{module}::{impl_type}::{method}")];
        if !impl_type.contains("::")
            && let Some((crate_name, _)) = module.split_once("::")
        {
            let crate_type = format!("{crate_name}::{impl_type}::{method}");
            if crate_type != paths[0] {
                paths.push(crate_type);
            }
        }
        paths
    }
}

/// Link-time registry of every macro-published residual trampoline.
///
/// `distributed_slice` rejects wasm32, which carries the same set in
/// [`WASM_HELPER_FNADDRS`]; read both through [`for_each_helper_fnaddr`].
#[cfg(not(target_arch = "wasm32"))]
#[::linkme::distributed_slice]
pub static HELPER_FNADDRS: [HelperFnAddr] = [..];

/// The same registry on wasm32, populated at constructor time.
#[cfg(target_arch = "wasm32")]
pub static WASM_HELPER_FNADDRS: std::sync::Mutex<Vec<HelperFnAddr>> =
    std::sync::Mutex::new(Vec::new());

/// Append one trampoline to [`WASM_HELPER_FNADDRS`].
///
/// Called only from the constructor the macros emit. An entry appended after
/// the address table has been read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register(path: &'static str, addr: *const (), arity: u8, abi: &'static str) {
    WASM_HELPER_FNADDRS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(HelperFnAddr::new(path, addr, arity, abi));
}

/// Native constructor-populated rows for inherent `&self` trampolines.
///
/// `HELPER_FNADDRS` is a `distributed_slice` of function-local statics.
/// Those initializers cannot name `Self` (`E0401`), and associated statics
/// are not allowed, so the macros construct the row in an associated
/// function and call [`register_impl_method`] from a constructor.
#[cfg(not(target_arch = "wasm32"))]
pub static IMPL_HELPER_FNADDRS: std::sync::Mutex<Vec<HelperFnAddr>> =
    std::sync::Mutex::new(Vec::new());

/// Append an inherent `&self` trampoline.
///
/// Called only from the constructor the macros emit. An entry appended after
/// the address table has been read is not published.
pub fn register_impl_method(
    path: &'static str,
    addr: *const (),
    arity: u8,
    abi: &'static str,
    impl_type_name: &'static str,
) {
    let row = HelperFnAddr::new_impl_method(path, addr, arity, abi, impl_type_name);
    #[cfg(target_arch = "wasm32")]
    WASM_HELPER_FNADDRS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(row);
    #[cfg(not(target_arch = "wasm32"))]
    IMPL_HELPER_FNADDRS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(row);
}

/// A one-word GC handle whose residual register is the instance word.
///
/// `call.py getcalldescr` takes `self` as FUNC.ARGS[0]. `getfunctionptr(graph)`
/// rebuilds the handle from that word and borrows the local. The helper
/// trampoline's `&*((word) as *const T)` is a pointer to a handle slot.
/// Shared `&self` trampolines of these types stay off the address table so
/// the generated adapter is the residual.
pub trait ResidualHandleWord: Sized {}

/// Autoref probe for [`PublishSharedImplHelper`]. The `.publish()` call must
/// sit at the impl-method crate so method resolution sees that crate's
/// [`ResidualHandleWord`] impl; a generic helper in this crate would resolve
/// once against an unbound `T` and always take the `&` arm.
pub struct SharedImplHelperDispatch<T>(pub core::marker::PhantomData<T>);

pub trait PublishSharedImplHelper {
    fn publish(self) -> bool;
}

impl<T: ResidualHandleWord> PublishSharedImplHelper for SharedImplHelperDispatch<T> {
    fn publish(self) -> bool {
        false
    }
}

impl<T> PublishSharedImplHelper for &SharedImplHelperDispatch<T> {
    fn publish(self) -> bool {
        true
    }
}

/// Error a residual trampoline can report out of band.
///
/// RPython residual calls return the value and store the exception in
/// `exc_data`; the codewriter then records `GUARD_NO_EXCEPTION`. A trampoline
/// for `Result<T, E>` therefore returns `T` (or the zero of that kind) and
/// calls this on `Err`. The defining crate implements it for its exception
/// carrier — `majit` does not name that type.
pub trait ResidualError {
    fn publish_residual(self);
}

/// One-word GC reference a residual trampoline returns by value.
///
/// A helper that returns its exception carrier (not `Result<_, E>`) hands
/// the caller an instance pointer; the result kind is 'r'. The defining
/// crate implements this for the carrier — `majit` does not name that type.
pub trait ResidualRefResult {
    fn into_residual_ref(self) -> i64;
}

/// The `&self` of a residual method, rebuilt from its one ABI word.
///
/// The word is the instance GCREF. For a type that *is* that reference
/// ([`ResidualRefResult`]), `&T` points at the word; for any other type the
/// word is the address of the object. A method trampoline sees only `Self`,
/// so the two are told apart by method lookup on `&ResidualReceiver<T>`: the
/// implementation on `ResidualReceiver<T>` is found first, and the one on
/// `&ResidualReceiver<T>` when its bound does not hold.
pub struct ResidualReceiver<T>(pub core::marker::PhantomData<T>);

pub trait BorrowResidualReceiver<T> {
    /// # Safety
    /// `word` holds the residual-call ABI bits of a live `T` receiver.
    unsafe fn borrow_receiver<'a>(&self, word: &'a i64) -> &'a T;
}

impl<T: ResidualRefResult> BorrowResidualReceiver<T> for ResidualReceiver<T> {
    unsafe fn borrow_receiver<'a>(&self, word: &'a i64) -> &'a T {
        const {
            assert!(core::mem::size_of::<T>() <= core::mem::size_of::<i64>());
            assert!(core::mem::align_of::<T>() <= core::mem::align_of::<i64>());
        }
        unsafe { &*(word as *const i64).cast::<T>() }
    }
}

impl<T> BorrowResidualReceiver<T> for &ResidualReceiver<T> {
    unsafe fn borrow_receiver<'a>(&self, word: &'a i64) -> &'a T {
        unsafe { &*(*word as usize as *const T) }
    }
}

/// Rebuild a residual-call argument from one ABI int/ref word.
///
/// Macro trampolines and generated genc-analogue shims both call this so
/// the word → Rust conversion lives in one place. `# Safety`: `word` is
/// the bits the residual-call ABI passed for `Self`.
pub trait ResidualFromI64: Sized {
    unsafe fn from_residual_i64(word: i64) -> Self;
}

/// Whether `T` occupies one residual ABI register rather than a `GcStruct`.
///
/// Pointer-width values pack in the `'r'` / Address word. An i64-aligned
/// scalar packs in the Signed INT register (`CallDescr.create_call_stub`
/// `rffi.cast(lltype.Signed, res)`). An 8-byte pair whose alignment is a
/// pointer is a TupleRepr GCREF (`rtuple.py` `newtuple`): packing it into
/// i64 and truncating with `as usize` keeps only the low half.
fn residual_pack_in_register<T>() -> bool {
    let size = core::mem::size_of::<T>();
    let align = core::mem::align_of::<T>();
    if size == 0 {
        return true;
    }
    if size <= core::mem::size_of::<usize>() && align <= core::mem::align_of::<usize>() {
        return true;
    }
    size <= core::mem::size_of::<i64>() && align >= core::mem::align_of::<i64>()
}

/// Rebuild any residual-call argument from one ABI word.
///
/// A value that [`residual_pack_in_register`] accepts is the word's bits — a
/// pointer newtype, a fieldless enum, a Signed `i64`. A larger value sits
/// behind the pointer the `'r'` word carries, the representation genc uses
/// for a `GcStruct` argument (`getfunctionptr` / `handle_residual_call`).
///
/// `# Safety`: `word` is the residual-call ABI bits for `T`.
#[inline]
pub unsafe fn residual_word_to_value<T>(word: i64) -> T {
    let size = core::mem::size_of::<T>();
    if size == 0 {
        return unsafe { core::mem::zeroed() };
    }
    if residual_pack_in_register::<T>() {
        let mut tmp = core::mem::MaybeUninit::<T>::uninit();
        unsafe {
            core::ptr::copy_nonoverlapping(
                &word as *const i64 as *const u8,
                tmp.as_mut_ptr() as *mut u8,
                size,
            );
            tmp.assume_init()
        }
    } else {
        unsafe { core::ptr::read(word as usize as *const T) }
    }
}

/// Pack a residual-call result into one ABI int/ref word.
///
/// The inverse of [`residual_word_to_value`]. A value that does not
/// [`residual_pack_in_register`] is returned as a pointer to a leaked box —
/// the `'r'` result of a `GcStruct`. Primitive integer and `bool` results
/// use [`ResidualIntoI64`] (`self as i64`) instead: a zeroed word plus a
/// byte copy zero-extends a narrow signed integer (`-1i32` becomes
/// `4294967295`).
#[inline]
pub fn residual_value_to_word<T>(value: T) -> i64 {
    let size = core::mem::size_of::<T>();
    if size == 0 {
        return 0;
    }
    if residual_pack_in_register::<T>() {
        let mut word = 0i64;
        unsafe {
            core::ptr::copy_nonoverlapping(
                &value as *const T as *const u8,
                &mut word as *mut i64 as *mut u8,
                size,
            );
        }
        core::mem::forget(value);
        word
    } else {
        Box::into_raw(Box::new(value)) as usize as i64
    }
}

/// Rebuild a residual-call argument from one ABI float word.
pub trait ResidualFromF64: Sized {
    fn from_residual_f64(word: f64) -> Self;
}

/// Pack a residual-call result into one ABI int/ref word.
pub trait ResidualIntoI64 {
    fn into_residual_i64(self) -> i64;
}

/// Pack a residual-call result into one ABI float word.
pub trait ResidualIntoF64 {
    fn into_residual_f64(self) -> f64;
}

macro_rules! residual_int {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl ResidualFromI64 for $ty {
                #[inline]
                unsafe fn from_residual_i64(word: i64) -> Self {
                    word as $ty
                }
            }
            impl ResidualIntoI64 for $ty {
                #[inline]
                fn into_residual_i64(self) -> i64 {
                    self as i64
                }
            }
        )+
    };
}

residual_int!(i8, i16, i32, i64, isize, u8, u16, u32, u64, usize);

impl ResidualFromI64 for bool {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        word != 0
    }
}

impl ResidualIntoI64 for bool {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self as i64
    }
}

impl ResidualFromI64 for f64 {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        f64::from_bits(word as u64)
    }
}

impl ResidualIntoI64 for f64 {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        f64::to_bits(self) as i64
    }
}

impl ResidualFromF64 for f64 {
    #[inline]
    fn from_residual_f64(word: f64) -> Self {
        word
    }
}

impl ResidualIntoF64 for f64 {
    #[inline]
    fn into_residual_f64(self) -> f64 {
        self
    }
}

impl ResidualIntoI64 for () {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        0
    }
}

impl ResidualFromI64 for crate::value::GcRef {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        crate::value::GcRef(word as usize)
    }
}

impl ResidualIntoI64 for crate::value::GcRef {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self.0 as i64
    }
}

impl<T> ResidualFromI64 for *mut T {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        word as usize as *mut T
    }
}

impl<T> ResidualIntoI64 for *mut T {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self as usize as i64
    }
}

impl<T> ResidualFromI64 for *const T {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        word as usize as *const T
    }
}

impl<T> ResidualIntoI64 for *const T {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self as usize as i64
    }
}

impl<'a, T: 'a> ResidualFromI64 for &'a T {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        unsafe { &*(word as usize as *const T) }
    }
}

impl<T> ResidualIntoI64 for &T {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self as *const T as usize as i64
    }
}

impl<'a, T: 'a> ResidualFromI64 for &'a mut T {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        unsafe { &mut *(word as usize as *mut T) }
    }
}

impl<T> ResidualIntoI64 for &mut T {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        self as *mut T as usize as i64
    }
}

impl<T> ResidualIntoI64 for Option<*mut T> {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        match self {
            Some(ptr) => ptr as usize as i64,
            None => 0,
        }
    }
}

impl<T> ResidualFromI64 for Option<*mut T> {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        if word == 0 {
            None
        } else {
            Some(word as usize as *mut T)
        }
    }
}

impl<T> ResidualIntoI64 for Option<*const T> {
    #[inline]
    fn into_residual_i64(self) -> i64 {
        match self {
            Some(ptr) => ptr as usize as i64,
            None => 0,
        }
    }
}

impl<T> ResidualFromI64 for Option<*const T> {
    #[inline]
    unsafe fn from_residual_i64(word: i64) -> Self {
        if word == 0 {
            None
        } else {
            Some(word as usize as *const T)
        }
    }
}

/// `Result<T, E>` residual: publish `Err` through [`ResidualError`] and
/// return the zero of the int/ref ABI word.
#[inline]
pub fn residual_result_i64<T, E>(result: Result<T, E>) -> i64
where
    E: ResidualError,
{
    match result {
        Ok(value) => residual_value_to_word(value),
        Err(err) => {
            ResidualError::publish_residual(err);
            0
        }
    }
}

/// `Result<T, E>` residual whose Ok payload is a float ABI word.
#[inline]
pub fn residual_result_f64<T, E>(result: Result<T, E>) -> f64
where
    T: ResidualIntoF64,
    E: ResidualError,
{
    match result {
        Ok(value) => value.into_residual_f64(),
        Err(err) => {
            ResidualError::publish_residual(err);
            0.0
        }
    }
}

/// `Result<(), E>` residual: publish `Err` and return.
#[inline]
pub fn residual_result_void<T, E>(result: Result<T, E>)
where
    E: ResidualError,
{
    if let Err(err) = result {
        ResidualError::publish_residual(err);
    }
}

/// Visit every registered trampoline, whichever population the target carries.
pub fn for_each_helper_fnaddr(mut visit: impl FnMut(&HelperFnAddr)) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        for desc in HELPER_FNADDRS {
            visit(desc);
        }
        let guard = IMPL_HELPER_FNADDRS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for desc in guard.iter() {
            visit(desc);
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let guard = WASM_HELPER_FNADDRS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for desc in guard.iter() {
            visit(desc);
        }
    }
}

/// One prebuilt class-singleton static the macros published.
#[derive(Clone, Copy)]
pub struct PrebuiltStaticAddr {
    /// `concat!(module_path!(), "::", stringify!(name))` of the annotated
    /// static — the path a class-singleton address table names.
    pub path: &'static str,
    /// Address of the static, captured in the defining crate.
    addr: *const (),
}

// Safety: `path` is `'static` and `addr` is a process-global static;
// sharing across threads is sound.
unsafe impl Sync for PrebuiltStaticAddr {}
unsafe impl Send for PrebuiltStaticAddr {}

impl PrebuiltStaticAddr {
    /// Build a registry row. Called from a `const` static initializer in the
    /// defining crate, where `&STATIC as *const ()` is a valid initializer.
    pub const fn new(path: &'static str, addr: *const ()) -> Self {
        Self { path, addr }
    }

    /// Address captured in the defining crate, as a `usize`.
    pub fn get(&self) -> usize {
        self.addr as usize
    }
}

/// Link-time registry of every macro-published prebuilt class singleton.
///
/// `distributed_slice` rejects wasm32, which carries the same set in
/// [`WASM_PREBUILT_CLASS_STATICS`]; read both through
/// [`for_each_prebuilt_class_static`].
#[cfg(not(target_arch = "wasm32"))]
#[::linkme::distributed_slice]
pub static PREBUILT_CLASS_STATICS: [PrebuiltStaticAddr] = [..];

/// The same registry on wasm32, populated at constructor time.
#[cfg(target_arch = "wasm32")]
pub static WASM_PREBUILT_CLASS_STATICS: std::sync::Mutex<Vec<PrebuiltStaticAddr>> =
    std::sync::Mutex::new(Vec::new());

/// Append one class singleton to [`WASM_PREBUILT_CLASS_STATICS`].
///
/// Called only from the constructor the macros emit. An entry appended after
/// the address table has been read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register_prebuilt_class_static(path: &'static str, addr: *const ()) {
    WASM_PREBUILT_CLASS_STATICS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(PrebuiltStaticAddr::new(path, addr));
}

/// Reads the byte payload of one rstr `STR` word.
///
/// JIT code holds `&str` / `&Wtf8` as a single `Ref` word (a pointer to an
/// rstr `STR`). The defining frontend owns that layout, so it registers the
/// reader; `majit` does not name it.
pub type RstrPayloadFn = unsafe fn(i64) -> &'static [u8];

static RSTR_PAYLOAD: std::sync::OnceLock<RstrPayloadFn> = std::sync::OnceLock::new();

/// Frontend-registered rstr `STR` payload reader. First call wins; subsequent
/// calls are silently ignored to mirror `OnceLock::set`'s init-once contract.
/// Frontends register at JitDriver startup before any residual trampoline
/// rebuilds a `&str` or `&Wtf8` argument.
pub fn set_rstr_payload_reader(f: RstrPayloadFn) {
    let _ = RSTR_PAYLOAD.set(f);
}

/// Rebuild a shared object-pointer slice from one residual `Ref` word.
///
/// The word is the address of a length-prefixed `GcArray` (`lltype.py
/// GcArray`): a `usize` length header at offset 0, then the items. That is
/// the same shape as `majit_rlib` `TypedItemsBlock` and pyre-object
/// `ItemsBlock`. A zero word is the empty slice.
///
/// # Safety
/// `word` is 0, or a pointer to that layout whose items of type `T` are live
/// for `'a`.
pub unsafe fn object_gcarray_slice<'a, T>(word: i64) -> &'a [T] {
    if word == 0 {
        return &[];
    }
    let header = word as usize as *const usize;
    let len = unsafe { *header };
    let items = (word as usize + std::mem::size_of::<usize>()) as *const T;
    unsafe { std::slice::from_raw_parts(items, len) }
}

/// Address of the items of the fixed-size list behind one residual `Ref` word.
///
/// A `[T; N]` local is a fixed-size list (`rlist.py` `FixedSizeListRepr`), so
/// the word is the address of a length-prefixed `GcArray`, not of item 0. The
/// items start at the first offset past the length header that is aligned for
/// `T`.
///
/// # Panics
/// Panics if the header is not `N`: the word is then not such a list, and the
/// callee would read or write outside the items.
///
/// # Safety
/// `word` is a pointer to that layout.
unsafe fn fixed_list_items<T, const N: usize>(word: i64) -> *mut [T; N] {
    let len = unsafe { *(word as usize as *const usize) };
    assert_eq!(
        len, N,
        "residual argument is not a fixed-size list of {N} items"
    );
    let base = std::mem::size_of::<usize>().next_multiple_of(std::mem::align_of::<T>());
    (word as usize + base) as *mut [T; N]
}

/// Rebuild a `&[T; N]` argument from one residual `Ref` word
/// ([`fixed_list_items`]).
///
/// # Safety
/// `word` is a pointer to a fixed-size list whose items of type `T` are live
/// for `'a`.
pub unsafe fn fixed_list_ref<'a, T, const N: usize>(word: i64) -> &'a [T; N] {
    unsafe { &*fixed_list_items(word) }
}

/// Rebuild a `&mut [T; N]` argument from one residual `Ref` word
/// ([`fixed_list_items`]).
///
/// # Safety
/// As [`fixed_list_ref`], and nothing else accesses the items during `'a`.
pub unsafe fn fixed_list_mut<'a, T, const N: usize>(word: i64) -> &'a mut [T; N] {
    unsafe { &mut *fixed_list_items(word) }
}

/// Bytes of the rstr `STR` word `word`, via the reader installed by
/// [`set_rstr_payload_reader`].
///
/// # Safety
/// `word` must be a pointer the registered reader accepts. A null word means
/// whatever that reader defines (pyre: the empty payload).
///
/// # Panics
/// Panics if no reader was registered.
pub unsafe fn rstr_payload(word: i64) -> &'static [u8] {
    match RSTR_PAYLOAD.get() {
        Some(reader) => unsafe { reader(word) },
        None => panic!(
            "rstr_payload: no STR payload reader registered — frontend must call \
             `set_rstr_payload_reader` at startup before a residual trampoline \
             rebuilds a `&str` or `&Wtf8` argument"
        ),
    }
}

/// Suffix that distinguishes one residual monomorph of a generic helper.
///
/// `annlowlevel.specialize` / `FunctionDesc.cachedgraph` names each
/// specialized graph; `getfunctionptr(graph)` is then a distinct funcptr
/// (`rpython/jit/codewriter/call.py` `get_jitcode_calldescr`). Charon
/// extracts with `monomorphize: false`, so a generic `dont_look_inside`
/// helper is one FunDecl. The residual CallPath appends this suffix,
/// built from the call site's type arguments, so two instantiations
/// cannot share an address.
pub fn residual_inst_suffix(type_names: &[&str]) -> String {
    if type_names.is_empty() {
        return String::new();
    }
    let mut out = String::from("__inst");
    for name in type_names {
        out.push('_');
        out.push_str(&residual_inst_type_token(name));
    }
    out
}

/// One path-segment token for a rustc `type_name` or Charon `spec_type_name`.
///
/// The input is reduced to a canonical spelling (full module paths, refs,
/// arrays, tuples and generics kept; whitespace dropped except one space
/// after `mut` / `const` / `dyn`) and then escaped injectively so two
/// distinct types cannot share a suffix.
pub fn residual_inst_type_token(name: &str) -> String {
    encode_canonical_type(&canonical_type_spelling(name))
}

/// rustc `type_name` spelling with whitespace collapsed so both renderers
/// agree: drop whitespace, then keep exactly one space after the keywords
/// `mut`, `const`, and `dyn`.
fn canonical_type_spelling(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    let mut rest = name.trim();
    while !rest.is_empty() {
        let first = rest.chars().next().unwrap();
        if first.is_whitespace() {
            rest = rest.trim_start();
            continue;
        }
        if let Some((kw, after)) = match_type_keyword(rest, &out) {
            out.push_str(kw);
            rest = after.trim_start();
            if !rest.is_empty() {
                out.push(' ');
            }
            continue;
        }
        out.push(first);
        rest = &rest[first.len_utf8()..];
    }
    out
}

fn match_type_keyword<'a>(rest: &'a str, out: &str) -> Option<(&'static str, &'a str)> {
    let prev_ok = match out.chars().last() {
        None => true,
        Some(c) => !is_ident_char(c),
    };
    if !prev_ok {
        return None;
    }
    for kw in ["const", "mut", "dyn"] {
        if let Some(after) = rest.strip_prefix(kw) {
            let next_ok = match after.chars().next() {
                None => true,
                Some(c) => !is_ident_char(c),
            };
            if next_ok {
                return Some((kw, after));
            }
        }
    }
    None
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

fn encode_canonical_type(name: &str) -> String {
    let mut out = String::with_capacity(name.len().saturating_mul(2));
    let mut chars = name.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_alphanumeric() {
            out.push(c);
            continue;
        }
        if c == '_' {
            out.push_str("__");
            continue;
        }
        if c == ':' && chars.peek() == Some(&':') {
            chars.next();
            out.push_str("_C");
            continue;
        }
        match c {
            '<' => out.push_str("_L"),
            '>' => out.push_str("_G"),
            ',' => out.push_str("_M"),
            '&' => out.push_str("_R"),
            '*' => out.push_str("_P"),
            ' ' => out.push_str("_S"),
            '[' => out.push_str("_B"),
            ']' => out.push_str("_E"),
            ';' => out.push_str("_Y"),
            '(' => out.push_str("_O"),
            ')' => out.push_str("_Q"),
            other => out.push_str(&format!("_x{:x}_", other as u32)),
        }
    }
    out
}

/// Visit every registered class singleton, whichever population the target carries.
pub fn for_each_prebuilt_class_static(mut visit: impl FnMut(&PrebuiltStaticAddr)) {
    #[cfg(not(target_arch = "wasm32"))]
    for desc in PREBUILT_CLASS_STATICS {
        visit(desc);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let guard = WASM_PREBUILT_CLASS_STATICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for desc in guard.iter() {
            visit(desc);
        }
    }
}

/// Link-time registry of every `global_hook!` `FnPtrCell` static.
///
/// `distributed_slice` rejects wasm32, which carries the same set in
/// [`WASM_FNPTRCELL_STATICS`]; read both through [`for_each_fnptrcell_static`].
#[cfg(not(target_arch = "wasm32"))]
#[::linkme::distributed_slice]
pub static FNPTRCELL_STATICS: [PrebuiltStaticAddr] = [..];

/// The same registry on wasm32, populated at constructor time.
#[cfg(target_arch = "wasm32")]
pub static WASM_FNPTRCELL_STATICS: std::sync::Mutex<Vec<PrebuiltStaticAddr>> =
    std::sync::Mutex::new(Vec::new());

/// Append one `FnPtrCell` static to [`WASM_FNPTRCELL_STATICS`].
///
/// Called only from the constructor `global_hook!` emits. An entry appended
/// after the address table has been read is not published.
#[cfg(target_arch = "wasm32")]
pub fn register_fnptrcell_static(path: &'static str, addr: *const ()) {
    WASM_FNPTRCELL_STATICS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .push(PrebuiltStaticAddr::new(path, addr));
}

/// Visit every registered `FnPtrCell` static, whichever population the target
/// carries.
pub fn for_each_fnptrcell_static(mut visit: impl FnMut(&PrebuiltStaticAddr)) {
    #[cfg(not(target_arch = "wasm32"))]
    for desc in FNPTRCELL_STATICS {
        visit(desc);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let guard = WASM_FNPTRCELL_STATICS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for desc in guard.iter() {
            visit(desc);
        }
    }
}

#[cfg(test)]
mod object_gcarray_slice_tests {
    use super::object_gcarray_slice;

    #[test]
    fn reads_length_prefixed_block_and_zero_word() {
        let a = 0xAAusize;
        let b = 0xBBusize;
        let c = 0xCCusize;
        let block: [usize; 4] = [3, a, b, c];
        let slice = unsafe { object_gcarray_slice::<usize>(block.as_ptr() as i64) };
        assert_eq!(slice, &[a, b, c]);
        let empty = unsafe { object_gcarray_slice::<usize>(0) };
        assert!(empty.is_empty());
    }
}

#[cfg(test)]
mod residual_inst_suffix_tests {
    use super::{residual_inst_suffix, residual_inst_type_token};

    #[test]
    fn tokens_encode_full_canonical_spelling() {
        assert_eq!(residual_inst_type_token("i64"), "i64");
        assert_eq!(residual_inst_type_token("&i64"), "_Ri64");
        assert_eq!(residual_inst_type_token("&mut i64"), "_Rmut_Si64");
        assert_eq!(residual_inst_type_token("*mut i64"), "_Pmut_Si64");
        assert_eq!(residual_inst_type_token("*const i64"), "_Pconst_Si64");
        assert_eq!(residual_inst_type_token("a::Key"), "a_CKey");
        assert_eq!(residual_inst_type_token("b::Key"), "b_CKey");
        assert_eq!(residual_inst_type_token("()"), "_O_Q");
        assert_eq!(
            residual_inst_type_token("pyre_object::identitydict::IdentityKey"),
            "pyre__object_Cidentitydict_CIdentityKey"
        );
        assert_eq!(
            residual_inst_type_token("&pyre_object::dictmultiobject::IntDictStorage"),
            "_Rpyre__object_Cdictmultiobject_CIntDictStorage"
        );
        assert_eq!(
            residual_inst_type_token("*mut pyre_object::pyobject::PyObject"),
            "_Pmut_Spyre__object_Cpyobject_CPyObject"
        );
        assert_eq!(
            residual_inst_type_token(
                "core::hash::BuildHasherDefault<pyre_object::dictmultiobject::IntKeyHasher>"
            ),
            "core_Chash_CBuildHasherDefault_Lpyre__object_Cdictmultiobject_CIntKeyHasher_G"
        );
        assert_eq!(
            residual_inst_type_token("Foo<A, B>"),
            residual_inst_type_token("Foo<A,B>")
        );
        assert_eq!(
            residual_inst_type_token("[T; N]"),
            residual_inst_type_token("[T;N]")
        );
        assert_eq!(
            residual_inst_type_token("&mut  T"),
            residual_inst_type_token("&mut T")
        );
    }

    #[test]
    fn tokens_are_injective_for_boundary_cases() {
        assert_ne!(
            residual_inst_type_token("i64"),
            residual_inst_type_token("&i64")
        );
        assert_ne!(
            residual_inst_type_token("&T"),
            residual_inst_type_token("&mut T")
        );
        assert_ne!(
            residual_inst_type_token("*mut T"),
            residual_inst_type_token("*const T")
        );
        assert_ne!(
            residual_inst_type_token("a::Key"),
            residual_inst_type_token("b::Key")
        );
        assert_ne!(
            residual_inst_type_token("Foo<A, B>"),
            residual_inst_type_token("Foo<A<B>>")
        );
        assert_ne!(
            residual_inst_type_token("hash_map"),
            residual_inst_type_token("hash::map")
        );
    }

    #[test]
    fn suffix_distinguishes_instantiations() {
        let int = residual_inst_suffix(&[
            "i64",
            "pyre_object::pyobject::PyObjectRef",
            "pyre_object::dictmultiobject::IntKeyHash",
        ]);
        let identity = residual_inst_suffix(&[
            "pyre_object::identitydict::IdentityKey",
            "pyre_object::pyobject::PyObjectRef",
            "std::collections::hash_map::RandomState",
        ]);
        assert_ne!(int, identity);
        assert!(int.starts_with("__inst_"), "{int}");
        assert!(!int.contains("::"), "{int}");
        assert!(identity.contains("IdentityKey"), "{identity}");
        assert!(identity.contains("RandomState"), "{identity}");
        assert!(int.contains("i64"), "{int}");
        assert!(!int.contains("IdentityKey"), "{int}");
    }
}

#[cfg(test)]
mod impl_fnaddr_binding_tests {
    use super::{HelperFnAddr, ResidualHandleWord};

    #[test]
    fn impl_binding_strips_module_path_from_type_name() {
        let desc = HelperFnAddr::new_impl_method(
            "host_object::celldict::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            std::ptr::null(),
            4,
            "",
            "host_object::celldict::ModuleDictStrategy",
        );
        assert!(desc.is_impl_method());
        assert_eq!(
            desc.impl_fnaddr_binding(),
            Some((
                "host_object::celldict",
                "ModuleDictStrategy",
                "_orig__getdictvalue_no_unwrapping_pure_unlikely_name"
            ))
        );
    }

    #[test]
    fn free_function_row_has_no_impl_binding() {
        let desc = HelperFnAddr::new(
            "host_object::celldict::next_version_tag_serial",
            std::ptr::null(),
            0,
            "",
        );
        assert!(!desc.is_impl_method());
        assert_eq!(desc.impl_fnaddr_binding(), None);
        assert_eq!(desc.abi, "");
    }

    #[test]
    fn new_stores_trampoline_abi() {
        let desc = HelperFnAddr::new("host::leaf", std::ptr::null(), 2, "wf>w");
        assert_eq!(desc.abi, "wf>w");
        assert_eq!(desc.arity, 2);
    }

    #[test]
    fn impl_binding_keeps_qualified_type_when_not_under_module_path() {
        let desc = HelperFnAddr::new_impl_method(
            "host_object::other::bar",
            std::ptr::null(),
            1,
            "",
            "host_object::a::Foo",
        );
        assert_eq!(
            desc.impl_fnaddr_binding(),
            Some(("host_object::other", "a::Foo", "bar"))
        );
    }

    #[test]
    fn impl_method_fnaddr_paths_include_type_qualified_spellings() {
        let desc = HelperFnAddr::new_impl_method(
            "host_object::celldict::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            std::ptr::null(),
            4,
            "",
            "host_object::celldict::ModuleDictStrategy",
        );
        let paths = desc.impl_method_fnaddr_paths();
        assert_eq!(
            paths,
            vec![
                "host_object::celldict::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
                "host_object::ModuleDictStrategy::_orig__getdictvalue_no_unwrapping_pure_unlikely_name",
            ]
        );
    }

    #[test]
    fn impl_method_fnaddr_paths_keep_qualified_type() {
        let desc = HelperFnAddr::new_impl_method(
            "host_object::other::bar",
            std::ptr::null(),
            1,
            "",
            "host_object::a::Foo",
        );
        assert_eq!(
            desc.impl_method_fnaddr_paths(),
            vec!["host_object::other::a::Foo::bar"]
        );
    }

    struct HandleWord;
    impl ResidualHandleWord for HandleWord {}
    struct PointerWord;

    #[test]
    fn publish_shared_impl_helper_skips_handle_words() {
        use super::{PublishSharedImplHelper, SharedImplHelperDispatch};
        assert!(!SharedImplHelperDispatch::<HandleWord>(core::marker::PhantomData).publish());
        assert!(SharedImplHelperDispatch::<PointerWord>(core::marker::PhantomData).publish());
    }
}

#[cfg(test)]
mod residual_into_i64_tests {
    use super::ResidualIntoI64;

    #[test]
    fn i32_minus_one_sign_extends_to_i64_minus_one() {
        assert_eq!(<i32 as ResidualIntoI64>::into_residual_i64(-1), -1);
    }
}

#[cfg(test)]
mod residual_word_pack_tests {
    use super::{residual_value_to_word, residual_word_to_value};

    /// `(u32, usize)` is 8 B on 32-bit (fits in i64, not in a machine word)
    /// and 16 B on 64-bit. Either way it is a GCREF tuple image, not an
    /// in-register pair: packing then `as usize` would keep only `flag`.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct KeepPair {
        flag: u32,
        ptr: usize,
    }

    #[test]
    fn pair_larger_than_machine_word_roundtrips_as_boxed_gcref() {
        let pair = KeepPair {
            flag: 1,
            ptr: 0x027b_d058,
        };
        let size = core::mem::size_of::<KeepPair>();
        let word = residual_value_to_word(pair);
        if size > core::mem::size_of::<usize>() {
            assert_ne!(
                word as usize, 1,
                "packed KeepPair truncated to the flag word"
            );
        }
        let got = unsafe { residual_word_to_value::<KeepPair>(word) };
        assert_eq!(got, pair);
    }

    #[test]
    fn machine_word_pointer_packs_in_register() {
        let ptr = 0x027b_d058usize;
        let word = residual_value_to_word(ptr);
        assert_eq!(word as usize, ptr);
        let got = unsafe { residual_word_to_value::<usize>(word) };
        assert_eq!(got, ptr);
    }

    #[test]
    fn signed_i64_minus_one_packs_in_int_register() {
        let word = residual_value_to_word(-1i64);
        assert_eq!(
            word, -1,
            "Signed residual is the i64 word, not a boxed pointer"
        );
        let got = unsafe { residual_word_to_value::<i64>(word) };
        assert_eq!(got, -1);
    }
}

#[cfg(test)]
mod fixed_list_tests {
    use super::{fixed_list_mut, fixed_list_ref};

    #[test]
    fn a_fixed_list_argument_starts_after_the_length_header() {
        let mut block = [3i64, 10, 11, 12];
        let word = block.as_mut_ptr() as i64;
        assert_eq!(unsafe { fixed_list_ref::<i64, 3>(word) }, &[10, 11, 12]);
        let items = unsafe { fixed_list_mut::<i64, 3>(word) };
        items[0] = 7;
        assert_eq!(block, [3, 7, 11, 12]);
    }

    #[test]
    #[should_panic(expected = "not a fixed-size list of 2 items")]
    fn a_fixed_list_argument_with_another_length_is_refused() {
        let mut block = [3i64, 10, 11, 12];
        unsafe { fixed_list_ref::<i64, 2>(block.as_mut_ptr() as i64) };
    }
}

#[cfg(test)]
mod native_entry_tests {
    use super::native_entry_pairs;

    #[test]
    fn a_native_row_pairs_with_the_row_of_its_base_path() {
        let rows = [
            ("m::f$native", 30),
            ("m::f", 3),
            ("m::unpublished_word$native", 40),
            ("m::plain", 5),
            ("m::g$native", 20),
            ("m::g", 2),
        ];
        let by_path = |path: &str| {
            rows.iter()
                .find(|(name, _)| *name == path)
                .map(|(_, addr)| *addr)
        };
        assert_eq!(
            native_entry_pairs(&rows, by_path, Vec::new()),
            [(20, 2), (30, 3)]
        );
    }

    #[test]
    fn generated_pairs_join_the_published_ones() {
        let rows = [
            ("m::f$native", 30),
            ("m::f", 3),
            ("m::unpublished_word$native", 40),
            ("m::plain", 5),
            ("m::g$native", 20),
            ("m::g", 2),
        ];
        let by_path = |path: &str| {
            rows.iter()
                .find(|(name, _)| *name == path)
                .map(|(_, addr)| *addr)
        };
        assert_eq!(
            native_entry_pairs(&rows, by_path, vec![(40, 4), (50, 50)]),
            [(20, 2), (30, 3), (40, 4)]
        );
    }
}
