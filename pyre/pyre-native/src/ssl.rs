//! rustls backend for Python's `_ssl` module.
//!
//! This crate is deliberately outside the Charon/LLBC extraction.  The
//! interpreter owns each backend value through an opaque pointer and reaches
//! it only through these non-generic, non-inlined functions, exactly as it
//! reaches the native hash and zlib engines.  No Python object lives here.

use parking_lot::Mutex;
use std::io::Cursor;
#[cfg(not(feature = "host_env"))]
use std::io::Write;
use std::sync::Arc;
use std::sync::Once;
use std::sync::atomic::{AtomicI32, AtomicUsize, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use rustls::client::ClientSessionStore;
use rustls::pki_types::{
    CertificateDer, CertificateRevocationListDer, PrivateKeyDer, PrivatePkcs8KeyDer,
};
use rustls::sign::CertifiedKey;
use sha1::{Digest, Sha1};
use x509_parser::prelude::FromDer;

use rustpython_host_env::ssl as host_ssl;
use rustpython_host_env::ssl::session::{ClientSessionKind, SESSION_CACHE_SIZE};
#[cfg(feature = "host_env")]
use rustpython_host_env::ssl::{cipher, keylog, msg, providers::CryptoExt};

static INSTALL_PROVIDER: Once = Once::new();

/// Install the process-wide rustls provider before constructing TLS state.
///
/// Rustls requires one provider for a process.  AWS-LC is selected by the
/// workspace feature because it is RustPython's tested rustls provider and its
/// name is already admitted by CPython's `test_ssl` backend-version check.
#[inline(never)]
pub fn ensure_provider() {
    // `set_provider` fails for the second caller even while the first one has
    // not stored the `CryptoExt` yet, so the others wait for it here.
    INSTALL_PROVIDER.call_once(|| {
        #[cfg(feature = "host_env")]
        {
            use rustls::crypto::aws_lc_rs;
            let ext = CryptoExt {
                all_cipher_suites: Some(CIPHER_SUITES),
                default_cipher_suites: Some(CIPHER_SUITES),
                all_kx_groups: Some(aws_lc_rs::ALL_KX_GROUPS),
                any_supported_key: Some(aws_lc_rs::sign::any_supported_type),
                ticketer: aws_lc_rs::Ticketer::new,
            };
            let _ = CryptoExt::set_provider(aws_lc_rs::default_provider(), ext);
        }
        #[cfg(not(feature = "host_env"))]
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    });
}

/// In-memory encrypted transport used by `SSLObject`.
///
/// host_env owns the buffer/`start` compaction; the pointer wrappers below
/// keep the interpreter off that type graph.
pub type MemoryBio = host_ssl::MemoryBio;

#[inline(never)]
pub fn memory_bio_new() -> *mut MemoryBio {
    Box::into_raw(Box::new(MemoryBio::new()))
}

/// # Safety
/// `bio` must be null or a pointer returned by [`memory_bio_new`] that has not
/// already been freed.
#[inline(never)]
pub unsafe fn memory_bio_free(bio: *mut MemoryBio) {
    if !bio.is_null() {
        unsafe { drop(Box::from_raw(bio)) };
    }
}

/// # Safety
/// `bio` must point to a live [`MemoryBio`].
#[inline(never)]
pub unsafe fn memory_bio_read(bio: *mut MemoryBio, size: usize) -> Vec<u8> {
    unsafe { (*bio).read(size) }
}

/// `BIO_write`: a non-negative count, or a negative value after `write_eof`.
///
/// # Safety
/// `bio` must point to a live [`MemoryBio`]. `data` must name `len` live
/// bytes, or `len` must be 0.
#[inline(never)]
pub unsafe fn memory_bio_write(bio: *mut MemoryBio, data: *const u8, len: usize) -> isize {
    let slice = unsafe { std::slice::from_raw_parts(data, len) };
    match unsafe { (*bio).write(slice) } {
        Ok(n) => n as isize,
        Err(_) => -1,
    }
}

/// # Safety
/// `bio` must point to a live [`MemoryBio`].
#[inline(never)]
pub unsafe fn memory_bio_write_eof(bio: *mut MemoryBio) {
    unsafe { (*bio).write_eof() };
}

/// # Safety
/// `bio` must point to a live [`MemoryBio`].
#[inline(never)]
pub unsafe fn memory_bio_pending(bio: *const MemoryBio) -> usize {
    unsafe { (*bio).pending() }
}

/// # Safety
/// `bio` must point to a live [`MemoryBio`].
#[inline(never)]
pub unsafe fn memory_bio_eof(bio: *const MemoryBio) -> bool {
    unsafe { (*bio).eof() }
}

/// Mutable Python-visible SSL context settings plus rustls trust material.
/// Connection configs are built from this state when `_wrap_socket` or
/// `_wrap_bio` is called; rustls configs themselves are intentionally not
/// mutated after publication.
pub struct Context {
    /// Process-wide monotonic identity.  A freed context's address can be
    /// reused by the allocator, so an `SSLSession` must not be matched to its
    /// originating context by pointer value.
    identity: usize,
    policy_identity: parking_lot::RwLock<Arc<()>>,
    protocol: i32,
    check_hostname: bool,
    host_flags: u32,
    verify_mode: i32,
    verify_flags: i32,
    options: u64,
    minimum_version: i32,
    maximum_version: i32,
    alpn_protocols: Vec<Vec<u8>>,
    roots: rustls::RootCertStore,
    root_der: Vec<Vec<u8>>,
    // OpenSSL's hashed CA directories are lookup sources, not eagerly loaded
    // stores.  Keep the directories themselves and materialize candidates in
    // each immutable rustls ClientConfig; the certificate actually selected
    // for a successful chain is published to `root_der` after the handshake.
    capaths: Vec<std::path::PathBuf>,
    // Materializing a hashed directory costs one read plus one PEM parse per
    // entry, and a system store holds hundreds.  Cache the result against the
    // directory list and their modification times so a connection pays only
    // one stat per directory once the contents are stable.
    capath_cache: Mutex<Option<(Vec<CapathStamp>, Arc<Vec<Vec<u8>>>)>>,
    crls: Vec<CertificateRevocationListDer<'static>>,
    /// `SSL_CTX.cipher_list`, the TLS 1.2 suites in the order of preference.
    cipher_suites: Vec<rustls::SupportedCipherSuite>,
    /// `SSL_CTX.tls13_ciphersuites`, in the order of preference.  Independent of
    /// `cipher_suites` so `SSL_CTX_set_cipher_list` cannot drop TLS 1.3 and
    /// `SSL_CTX_set_ciphersuites` cannot drop TLS 1.2.
    tls13_cipher_suites: Vec<rustls::SupportedCipherSuite>,
    kx_groups: Option<Vec<&'static dyn rustls::crypto::SupportedKxGroup>>,
    /// Schemes from `SSLContext.set_server_sigalgs` (`SSL_CTX_set1_sigalgs_list`).
    server_sigalgs: Option<Vec<rustls::SignatureScheme>>,
    /// Schemes from `SSLContext.set_client_sigalgs` (`SSL_CTX_set1_client_sigalgs_list`).
    client_sigalgs: Option<Vec<rustls::SignatureScheme>>,
    certified_keys: Vec<Arc<CertifiedKey>>,
    num_tickets: Option<usize>,
    server_session_store: Arc<dyn rustls::server::StoresServerSessions>,
    server_ticketer: Arc<dyn rustls::server::ProducesTickets>,
    /// PyPy `_SSLContext.keylog_bio`: one context-owned destination shared by
    /// every connection created from the context.  The file itself is behind
    /// a lock because rustls can report secrets from concurrent handshakes.
    key_log_file: Arc<ContextKeyLog>,
    accept_count: AtomicUsize,
    session_hits: AtomicUsize,
}

/// One `capath` directory together with the modification time observed when
/// its certificates were parsed.
type CapathStamp = (std::path::PathBuf, Option<SystemTime>);

static NEXT_CONTEXT_IDENTITY: AtomicUsize = AtomicUsize::new(1);

pub use host_ssl::{
    ALERT_DESCRIPTION_ACCESS_DENIED, ALERT_DESCRIPTION_BAD_CERTIFICATE,
    ALERT_DESCRIPTION_BAD_CERTIFICATE_HASH_VALUE,
    ALERT_DESCRIPTION_BAD_CERTIFICATE_STATUS_RESPONSE, ALERT_DESCRIPTION_BAD_RECORD_MAC,
    ALERT_DESCRIPTION_CERTIFICATE_EXPIRED, ALERT_DESCRIPTION_CERTIFICATE_REQUIRED,
    ALERT_DESCRIPTION_CERTIFICATE_REVOKED, ALERT_DESCRIPTION_CERTIFICATE_UNKNOWN,
    ALERT_DESCRIPTION_CERTIFICATE_UNOBTAINABLE, ALERT_DESCRIPTION_CLOSE_NOTIFY,
    ALERT_DESCRIPTION_DECODE_ERROR, ALERT_DESCRIPTION_DECOMPRESSION_FAILURE,
    ALERT_DESCRIPTION_DECRYPT_ERROR, ALERT_DESCRIPTION_DECRYPTION_FAILED,
    ALERT_DESCRIPTION_EXPORT_RESTRICTION, ALERT_DESCRIPTION_HANDSHAKE_FAILURE,
    ALERT_DESCRIPTION_ILLEGAL_PARAMETER, ALERT_DESCRIPTION_INAPPROPRIATE_FALLBACK,
    ALERT_DESCRIPTION_INSUFFICIENT_SECURITY, ALERT_DESCRIPTION_INTERNAL_ERROR,
    ALERT_DESCRIPTION_MISSING_EXTENSION, ALERT_DESCRIPTION_NO_APPLICATION_PROTOCOL,
    ALERT_DESCRIPTION_NO_CERTIFICATE, ALERT_DESCRIPTION_NO_RENEGOTIATION,
    ALERT_DESCRIPTION_PROTOCOL_VERSION, ALERT_DESCRIPTION_RECORD_OVERFLOW,
    ALERT_DESCRIPTION_UNEXPECTED_MESSAGE, ALERT_DESCRIPTION_UNKNOWN_CA,
    ALERT_DESCRIPTION_UNKNOWN_PSK_IDENTITY, ALERT_DESCRIPTION_UNRECOGNIZED_NAME,
    ALERT_DESCRIPTION_UNSUPPORTED_CERTIFICATE, ALERT_DESCRIPTION_UNSUPPORTED_EXTENSION,
    ALERT_DESCRIPTION_USER_CANCELLED, CERT_NONE, CERT_OPTIONAL, CERT_REQUIRED, ENCODING_DER,
    ENCODING_PEM, ENCODING_PEM_AUX, HOSTFLAG_NEVER_CHECK_SUBJECT, OP_ALL,
    OP_CIPHER_SERVER_PREFERENCE, OP_ENABLE_MIDDLEBOX_COMPAT, OP_IGNORE_UNEXPECTED_EOF,
    OP_LEGACY_SERVER_CONNECT, OP_NO_COMPRESSION, OP_NO_RENEGOTIATION, OP_NO_SSLv2, OP_NO_SSLv3,
    OP_NO_TICKET, OP_NO_TLSV1, OP_NO_TLSV1_1, OP_NO_TLSV1_2, OP_NO_TLSV1_3, OP_SINGLE_DH_USE,
    OP_SINGLE_ECDH_USE, PROTO_MAXIMUM_SUPPORTED, PROTO_MINIMUM_SUPPORTED, PROTO_SSL3, PROTO_TLSV1,
    PROTO_TLSV1_1, PROTO_TLSV1_2, PROTO_TLSV1_3, PROTOCOL_TLS, PROTOCOL_TLS_CLIENT,
    PROTOCOL_TLS_SERVER, PROTOCOL_TLSV1, PROTOCOL_TLSV1_1, PROTOCOL_TLSV1_2, PROTOCOL_TLSV1_3,
    SSL_ERROR_EOF, SSL_ERROR_INVALID_ERROR_CODE, SSL_ERROR_NONE, SSL_ERROR_SSL, SSL_ERROR_SYSCALL,
    SSL_ERROR_WANT_CONNECT, SSL_ERROR_WANT_READ, SSL_ERROR_WANT_WRITE, SSL_ERROR_WANT_X509_LOOKUP,
    SSL_ERROR_ZERO_RETURN, SSL3_MT_CHANGE_CIPHER_SPEC, SSL3_RT_ALERT, SSL3_RT_APPLICATION_DATA,
    SSL3_RT_CHANGE_CIPHER_SPEC, SSL3_RT_HANDSHAKE, SSL3_RT_HEADER, TLS_ERROR_CERT_VERIFY_BASE,
    TLS_ERROR_EOF, TLS_ERROR_NO_MEMORY, TLS_ERROR_SSL, TLS_ERROR_WANT_READ, TLS_ERROR_WANT_WRITE,
    TLS_ERROR_ZERO_RETURN,
};

bitflags::bitflags! {
    /// `SSL_OP_*` bits the `_ssl` module publishes.  Both `SslOp::DEFAULT` and
    /// [`enabled_versions`] decode this space, so the two must not name the same
    /// bit differently.
    #[repr(transparent)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct SslOp: u64 {
        const ALL = host_ssl::OP_ALL as u64;
        const NO_SSLV3 = host_ssl::OP_NO_SSLv3 as u64;
        const NO_TLSV1 = host_ssl::OP_NO_TLSV1 as u64;
        const NO_TLSV1_1 = host_ssl::OP_NO_TLSV1_1 as u64;
        const NO_TLSV1_2 = host_ssl::OP_NO_TLSV1_2 as u64;
        const NO_TLSV1_3 = host_ssl::OP_NO_TLSV1_3 as u64;
        const NO_COMPRESSION = host_ssl::OP_NO_COMPRESSION as u64;
        const CIPHER_SERVER_PREFERENCE = host_ssl::OP_CIPHER_SERVER_PREFERENCE as u64;
        const ENABLE_MIDDLEBOX_COMPAT = host_ssl::OP_ENABLE_MIDDLEBOX_COMPAT as u64;
        const NO_TICKET = host_ssl::OP_NO_TICKET as u64;
        const LEGACY_SERVER_CONNECT = host_ssl::OP_LEGACY_SERVER_CONNECT as u64;
        const NO_RENEGOTIATION = host_ssl::OP_NO_RENEGOTIATION as u64;
        const IGNORE_UNEXPECTED_EOF = host_ssl::OP_IGNORE_UNEXPECTED_EOF as u64;
        const DEFAULT = Self::ALL.bits()
            | Self::NO_SSLV3.bits()
            | Self::NO_COMPRESSION.bits()
            | Self::CIPHER_SERVER_PREFERENCE.bits()
            | Self::ENABLE_MIDDLEBOX_COMPAT.bits();
    }
}

bitflags::bitflags! {
    /// `X509_V_FLAG_*` bits carried by `SSLContext.verify_flags`.
    #[repr(transparent)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct VerifyFlags: i32 {
        const DEFAULT = host_ssl::VERIFY_DEFAULT;
        const CRL_CHECK_LEAF = host_ssl::VERIFY_CRL_CHECK_LEAF;
        const CRL_CHECK_CHAIN = host_ssl::VERIFY_CRL_CHECK_CHAIN;
        const X509_STRICT = host_ssl::VERIFY_X509_STRICT;
        const ALLOW_PROXY_CERTS = host_ssl::VERIFY_ALLOW_PROXY_CERTS;
        const X509_TRUSTED_FIRST = host_ssl::VERIFY_X509_TRUSTED_FIRST;
        const X509_PARTIAL_CHAIN = host_ssl::VERIFY_X509_PARTIAL_CHAIN;
    }
}

/// Revocation scope requested by `verify_flags`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CrlScope {
    Disabled,
    EndEntityOnly,
    FullChain,
}

fn crl_scope(verify_flags: i32) -> CrlScope {
    if verify_flags & VerifyFlags::CRL_CHECK_LEAF.bits() == 0 {
        CrlScope::Disabled
    } else if verify_flags & VerifyFlags::CRL_CHECK_CHAIN.bits()
        == VerifyFlags::CRL_CHECK_CHAIN.bits()
    {
        CrlScope::FullChain
    } else {
        CrlScope::EndEntityOnly
    }
}

impl Context {
    // RustPython PySSLContext.invalidate_policy: an old session's saved
    // ClientConfig must never override a later context policy. There is no
    // server-config cache to clear here; configs are built per connection.
    fn invalidate_policy(&self) {
        *self.policy_identity.write() = Arc::new(());
    }

    fn new(protocol: i32) -> Result<Self, &'static str> {
        ensure_provider();
        if !matches!(
            protocol,
            PROTOCOL_TLS
                | PROTOCOL_TLS_CLIENT
                | PROTOCOL_TLS_SERVER
                | PROTOCOL_TLSV1_2
                | PROTOCOL_TLSV1_3
        ) {
            return Err("invalid or unsupported protocol version");
        }
        let client = protocol == PROTOCOL_TLS_CLIENT;
        let server_ticketer = rustls::crypto::aws_lc_rs::Ticketer::new()
            .map_err(|_| "failed to initialize TLS session ticket encryption")?;
        Ok(Self {
            identity: NEXT_CONTEXT_IDENTITY.fetch_add(1, Ordering::Relaxed),
            policy_identity: parking_lot::RwLock::new(Arc::new(())),
            protocol,
            check_hostname: client,
            host_flags: X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS,
            verify_mode: if client { CERT_REQUIRED } else { CERT_NONE },
            verify_flags: 32768,
            options: SslOp::DEFAULT.bits(),
            minimum_version: match protocol {
                PROTOCOL_TLSV1_2 => 0x303,
                PROTOCOL_TLSV1_3 => 0x304,
                _ => -2,
            },
            maximum_version: match protocol {
                PROTOCOL_TLSV1_2 => 0x303,
                PROTOCOL_TLSV1_3 => 0x304,
                _ => -1,
            },
            alpn_protocols: Vec::new(),
            roots: rustls::RootCertStore::empty(),
            root_der: Vec::new(),
            capaths: Vec::new(),
            capath_cache: Mutex::new(None),
            crls: Vec::new(),
            cipher_suites: parse_cipher_string(DEFAULT_CIPHER_STRING)
                .expect("the default cipher string selects ciphers"),
            tls13_cipher_suites: parse_ciphersuites(DEFAULT_CIPHERSUITES)
                .expect("the default ciphersuites are known"),
            kx_groups: None,
            server_sigalgs: None,
            client_sigalgs: None,
            certified_keys: Vec::new(),
            num_tickets: None,
            server_session_store: rustls::server::ServerSessionMemoryCache::new(256),
            server_ticketer,
            key_log_file: Arc::new(ContextKeyLog::default()),
            accept_count: AtomicUsize::new(0),
            session_hits: AtomicUsize::new(0),
        })
    }
}

/// Stable identity for `SSLSession` ownership checks.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_identity(context: *const Context) -> usize {
    unsafe { (*context).identity }
}

/// Bound the TLS 1.3 session tickets a server issues.  `None` keeps rustls'
/// default; `Some(0)` disables resumption tickets entirely.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_num_tickets(context: *mut Context, tickets: usize) {
    unsafe { (*context).num_tickets = Some(tickets) };
}

/// PyPy `_SSLContext.keylog_filename` replaces the context's BIO before
/// installing the keylog callback.  Rustls takes a `KeyLog` object on each
/// immutable connection config, so the context owns a shared file sink and
/// existing hooks observe setter changes through it.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_keylog_filename(
    context: *mut Context,
    path: Option<&std::path::Path>,
) -> NativeResult<()> {
    unsafe { &*context }
        .key_log_file
        .set_path(path)
        .map_err(io_error)
}

#[inline(never)]
pub unsafe fn context_session_stats(context: *const Context) -> (usize, usize) {
    let context = unsafe { &*context };
    (
        context.accept_count.load(Ordering::Relaxed),
        context.session_hits.load(Ordering::Relaxed),
    )
}

#[inline(never)]
pub fn context_new(protocol: i32) -> Result<*mut Context, &'static str> {
    Context::new(protocol).map(|context| Box::into_raw(Box::new(context)))
}

/// # Safety
/// `context` must be null or a pointer returned by [`context_new`] that has not
/// already been freed.
#[inline(never)]
pub unsafe fn context_free(context: *mut Context) {
    if !context.is_null() {
        unsafe { drop(Box::from_raw(context)) };
    }
}

macro_rules! context_scalar {
    ($get:ident, $set:ident, $field:ident, $ty:ty) => {
        #[inline(never)]
        pub unsafe fn $get(context: *const Context) -> $ty {
            unsafe { (*context).$field }
        }

        #[inline(never)]
        pub unsafe fn $set(context: *mut Context, value: $ty) {
            unsafe { (*context).$field = value };
            unsafe { (&*context).invalidate_policy() };
        }
    };
}

context_scalar!(context_protocol, context_set_protocol, protocol, i32);
context_scalar!(
    context_check_hostname,
    context_set_check_hostname,
    check_hostname,
    bool
);
context_scalar!(context_host_flags, context_set_host_flags, host_flags, u32);
context_scalar!(
    context_verify_mode,
    context_set_verify_mode,
    verify_mode,
    i32
);
context_scalar!(
    context_verify_flags,
    context_set_verify_flags,
    verify_flags,
    i32
);
context_scalar!(context_options, context_set_options, options, u64);
context_scalar!(
    context_minimum_version,
    context_set_minimum_version,
    minimum_version,
    i32
);
context_scalar!(
    context_maximum_version,
    context_set_maximum_version,
    maximum_version,
    i32
);

/// Parse `[len][proto]...` the way `ssl.py` hands it to `_set_alpn_protocols`.
#[inline(never)]
pub fn parse_length_prefixed_alpn(data: &[u8]) -> Result<Vec<Vec<u8>>, &'static str> {
    host_ssl::parse_length_prefixed_alpn(data).map_err(|_| "invalid ALPN protocol list")
}

/// Store the wire-format ALPN list after the interpreter has validated it.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_alpn(context: *mut Context, protocols: Vec<Vec<u8>>) {
    unsafe { (*context).alpn_protocols = protocols };
    unsafe { (&*context).invalidate_policy() };
}

/// Add DER trust anchors, returning `(accepted, rejected)`.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_add_roots(
    context: *mut Context,
    certs: Vec<CertificateDer<'static>>,
) -> (usize, usize) {
    let context = unsafe { &mut *context };
    let mut accepted = 0;
    let mut rejected = 0;
    for cert in certs {
        match context.add_root(cert.as_ref().to_vec()) {
            Ok(true) => accepted += 1,
            Ok(false) => {}
            Err(_) => rejected += 1,
        }
    }
    (accepted, rejected)
}

pub type NativeResult<T> = Result<T, (i32, String)>;

fn io_error(error: std::io::Error) -> (i32, String) {
    // PyPy `_SSLContext.keylog_filename` raises the errno returned by
    // `BIO_new_file`, and CPython `_Py_GetErrorHandler` likewise exposes a C
    // errno to the OSError subclass machinery.  Rust's `raw_os_error()` is a
    // Win32 status on Windows, so normalise the kinds used by SSL file I/O to
    // their POSIX errno before crossing the native/interpreter boundary.
    #[cfg(windows)]
    let errno = match error.kind() {
        std::io::ErrorKind::NotFound => libc::ENOENT,
        std::io::ErrorKind::AlreadyExists => libc::EEXIST,
        std::io::ErrorKind::PermissionDenied => libc::EACCES,
        std::io::ErrorKind::Interrupted => libc::EINTR,
        std::io::ErrorKind::InvalidInput => libc::EINVAL,
        _ => error.raw_os_error().unwrap_or(libc::EIO),
    };
    #[cfg(not(windows))]
    let errno = error.raw_os_error().unwrap_or(-1);

    (errno, error.to_string())
}

fn pem_error(message: impl std::fmt::Display) -> (i32, String) {
    (0, format!("[SSL] PEM routines: {message}"))
}

impl Context {
    /// Add one trust anchor while retaining its full DER exactly once.  The
    /// full certificate is needed for `get_ca_certs`; rustls intentionally
    /// stores only the parsed trust-anchor projection.
    fn add_root(&mut self, der: Vec<u8>) -> NativeResult<bool> {
        if self.root_der.iter().any(|known| known == &der) {
            return Ok(false);
        }
        self.roots
            .add(CertificateDer::from(der.clone()))
            .map_err(pem_error)?;
        self.root_der.push(der);
        self.invalidate_policy();
        Ok(true)
    }
}

fn read_pem_certificates(data: &[u8]) -> NativeResult<Vec<CertificateDer<'static>>> {
    #[cfg(feature = "host_env")]
    {
        let certs = host_ssl::cert::read_certificates(data).map_err(pem_error)?;
        if certs.is_empty() {
            return Err(pem_error("no start line"));
        }
        Ok(certs.into_iter().map(CertificateDer::from).collect())
    }
    #[cfg(not(feature = "host_env"))]
    {
        let mut cursor = Cursor::new(data);
        let certs = rustls_pemfile::certs(&mut cursor)
            .collect::<Result<Vec<_>, _>>()
            .map_err(pem_error)?;
        if certs.is_empty() {
            return Err(pem_error("no start line"));
        }
        Ok(certs)
    }
}

/// An encrypted private key, in whichever container the file uses.
enum EncryptedKey {
    /// PKCS#8 `EncryptedPrivateKeyInfo`, either DER or its PEM armouring.
    Pkcs8(Vec<u8>),
    /// RFC 1421 `Proc-Type: 4,ENCRYPTED`.  The password callback still has to
    /// run so the eventual failure names the container rather than reporting a
    /// missing key.
    Legacy,
}

/// True for an RFC 1421 header line marking the following key as encrypted.
/// The space after the colon is conventional, not required.
fn has_legacy_encryption_header(data: &[u8]) -> bool {
    String::from_utf8_lossy(data).lines().any(|line| {
        line.strip_prefix("Proc-Type:")
            .is_some_and(|value| value.split_whitespace().collect::<String>() == "4,ENCRYPTED")
    })
}

/// Recognize an encrypted private key from the parsed container rather than
/// from a scan for header text, so DER `EncryptedPrivateKeyInfo` files are
/// classified the same way as their PEM form.
fn encrypted_private_key(data: &[u8]) -> NativeResult<Option<EncryptedKey>> {
    use der::SecretDocument;
    use pkcs8::EncryptedPrivateKeyInfoRef;

    let pem = String::from_utf8_lossy(data);
    if let Some(start) = pem.find("-----BEGIN ENCRYPTED PRIVATE KEY-----") {
        let tail = &pem[start..];
        let end_marker = "-----END ENCRYPTED PRIVATE KEY-----";
        let end = tail
            .find(end_marker)
            .ok_or_else(|| pem_error("unterminated encrypted private key"))?
            + end_marker.len();
        let (_, document) = SecretDocument::from_pem(&tail[..end])
            .map_err(|error| pem_error(format!("bad encrypted private key: {error}")))?;
        return Ok(Some(EncryptedKey::Pkcs8(document.as_bytes().to_vec())));
    }
    if has_legacy_encryption_header(data) {
        return Ok(Some(EncryptedKey::Legacy));
    }
    if EncryptedPrivateKeyInfoRef::try_from(data).is_ok() {
        return Ok(Some(EncryptedKey::Pkcs8(data.to_vec())));
    }
    Ok(None)
}

/// Either the parsed key, or the fact that one cannot be produced without a
/// password.
enum PrivateKey {
    Key(PrivateKeyDer<'static>),
    PasswordRequired,
}

fn read_private_key(data: &[u8], password: Option<&[u8]>) -> NativeResult<PrivateKey> {
    if let Some(encrypted) = encrypted_private_key(data)? {
        let Some(password) = password else {
            return Ok(PrivateKey::PasswordRequired);
        };
        let EncryptedKey::Pkcs8(der) = encrypted else {
            return Err(pem_error("unsupported encrypted private key format"));
        };
        let encrypted = pkcs8::EncryptedPrivateKeyInfoRef::try_from(der.as_slice())
            .map_err(|error| pem_error(format!("bad encrypted private key: {error}")))?;
        let decrypted = encrypted
            .decrypt(password)
            .map_err(|error| pem_error(format!("bad decrypt: {error}")))?;
        return Ok(PrivateKey::Key(PrivateKeyDer::Pkcs8(
            PrivatePkcs8KeyDer::from(decrypted.as_bytes().to_vec()),
        )));
    }

    rustls_pemfile::private_key(&mut Cursor::new(data))
        .map_err(pem_error)?
        .ok_or_else(|| pem_error("no private key found"))
        .map(PrivateKey::Key)
}

/// Load and validate the context's certificate/private-key pair.
///
/// The replacement is committed only after parsing, provider key loading, and
/// public/private key matching all succeed, so concurrent connection creation
/// never observes a half-updated pair.
///
/// Returns `false` when the key turned out to be encrypted and no password was
/// supplied; the caller obtains one and calls again.  Discovering that from the
/// parse keeps an irrelevant password callback from running for an unencrypted
/// key without pre-scanning the file for header text.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_load_cert_chain(
    context: *mut Context,
    cert_path: &std::path::Path,
    key_path: &std::path::Path,
    password: Option<&[u8]>,
) -> NativeResult<bool> {
    ensure_provider();
    let cert_data = std::fs::read(cert_path).map_err(io_error)?;
    let certs = read_pem_certificates(&cert_data)?;
    let key_data = std::fs::read(key_path).map_err(io_error)?;
    let key = match read_private_key(&key_data, password)? {
        PrivateKey::Key(key) => key,
        PrivateKey::PasswordRequired => return Ok(false),
    };
    let signing_key = rustls::crypto::aws_lc_rs::sign::any_supported_type(&key)
        .map_err(|error| pem_error(format!("unsupported private key: {error}")))?;
    let certified = CertifiedKey::new(certs, signing_key);
    // `CertifiedKey::keys_match` reads the certificate with WebPKI, which refuses
    // some that OpenSSL loads.
    let (_, certificate) = x509_parser::parse_x509_certificate(&certified.cert[0])
        .map_err(|error| pem_error(format!("not enough data: {error}")))?;
    if certified.key.public_key().as_deref() != Some(certificate.public_key().raw) {
        return Err((
            0,
            "[SSL: KEY_VALUES_MISMATCH] key values mismatch".to_string(),
        ));
    }
    let context = unsafe { &mut *context };
    let algorithm = certified.key.algorithm();
    let certified = Arc::new(certified);
    if let Some(existing) = context
        .certified_keys
        .iter_mut()
        .find(|known| known.key.algorithm() == algorithm)
    {
        *existing = certified;
    } else {
        context.certified_keys.push(certified);
    }
    context.invalidate_policy();
    Ok(true)
}

fn parse_concatenated_der(mut data: &[u8]) -> NativeResult<Vec<Vec<u8>>> {
    let mut certs = Vec::new();
    while !data.is_empty() {
        let before = data.len();
        let (remaining, _) = x509_parser::parse_x509_certificate(data)
            .map_err(|error| pem_error(format!("not enough data: {error}")))?;
        let consumed = before - remaining.len();
        if consumed == 0 {
            return Err(pem_error("not enough data"));
        }
        certs.push(data[..consumed].to_vec());
        data = remaining;
    }
    Ok(certs)
}

/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_load_verify_file(
    context: *mut Context,
    path: &std::path::Path,
) -> NativeResult<usize> {
    let data = std::fs::read(path).map_err(io_error)?;
    let items = rustls_pemfile::read_all(&mut Cursor::new(data))
        .collect::<Result<Vec<_>, _>>()
        .map_err(pem_error)?;
    let mut certificates = Vec::new();
    let mut crls = Vec::new();
    for item in items {
        match item {
            rustls_pemfile::Item::X509Certificate(cert) => {
                certificates.push(cert.as_ref().to_vec())
            }
            rustls_pemfile::Item::Crl(crl) => crls.push(crl),
            _ => {}
        }
    }
    if certificates.is_empty() && crls.is_empty() {
        return Err(pem_error("no start line"));
    }
    let added = unsafe { context_add_verify_der(context, certificates.into_iter())? };
    let context = unsafe { &mut *context };
    for crl in crls {
        if !context
            .crls
            .iter()
            .any(|known| known.as_ref() == crl.as_ref())
        {
            context.crls.push(crl);
            context.invalidate_policy();
        }
    }
    Ok(added)
}

/// Register an OpenSSL-style hashed certificate directory for lazy lookup.
/// The directory has already been validated by the interpreter boundary.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_add_verify_dir(context: *mut Context, path: &std::path::Path) {
    let context = unsafe { &mut *context };
    let path = path.to_path_buf();
    if !context.capaths.iter().any(|known| known == &path) {
        context.capaths.push(path);
        *context.capath_cache.lock() = None;
        context.invalidate_policy();
    }
}

/// Publish the trust anchor selected from a lazy `capath` lookup.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_add_verified_root(context: *mut Context, der: Vec<u8>) -> NativeResult<bool> {
    unsafe { (&mut *context).add_root(der) }
}

/// Load PEM text or one/more concatenated DER certificates.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_load_verify_data(
    context: *mut Context,
    data: &[u8],
    pem: bool,
) -> NativeResult<usize> {
    let certs: Vec<Vec<u8>> = if pem {
        read_pem_certificates(data)?
            .into_iter()
            .map(|cert| cert.as_ref().to_vec())
            .collect()
    } else {
        parse_concatenated_der(data)?
    };
    unsafe { context_add_verify_der(context, certs.into_iter()) }
}

unsafe fn context_add_verify_der(
    context: *mut Context,
    certs: impl Iterator<Item = Vec<u8>>,
) -> NativeResult<usize> {
    let context = unsafe { &mut *context };
    let mut added = 0;
    for der in certs {
        added += usize::from(context.add_root(der)?);
    }
    Ok(added)
}

/// The trust file and directory this platform actually carries, for
/// `_ssl.get_default_verify_paths()`.  Reporting the historical
/// `/etc/ssl/cert.pem` pair everywhere names a store most Linux distributions
/// do not have.  The environment variables that shadow these values are
/// applied by `ssl.py`, so the compiled-in defaults are returned unshadowed.
#[cfg(feature = "host_env")]
#[inline(never)]
pub fn default_verify_paths() -> (String, String) {
    rustpython_host_env::native_certs::default_verify_paths()
}

/// The host-less build has no filesystem seam through which to discover a
/// platform store, so retain OpenSSL's conventional compiled-in pair.
#[cfg(not(feature = "host_env"))]
#[inline(never)]
pub fn default_verify_paths() -> (String, String) {
    (
        "/etc/ssl/cert.pem".to_string(),
        "/etc/ssl/certs".to_string(),
    )
}

/// Load trust anchors from the platform provider (Keychain on macOS, native
/// certificate stores on Windows, discovered bundle/directories on Unix).
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_load_native_roots(context: *mut Context) -> NativeResult<usize> {
    #[cfg(feature = "host_env")]
    let result = rustpython_host_env::native_certs::load();
    #[cfg(not(feature = "host_env"))]
    let result = rustls_native_certs::load_native_certs();

    #[cfg(feature = "host_env")]
    let certs = result.certs.into_iter();
    #[cfg(not(feature = "host_env"))]
    let certs = result.certs.into_iter().map(|cert| cert.as_ref().to_vec());
    let added = unsafe { context_add_verify_der(context, certs)? };
    if added == 0 && !result.errors.is_empty() {
        return Err(pem_error(&result.errors[0]));
    }
    Ok(added)
}

fn certificate_is_ca(der: &[u8]) -> bool {
    #[cfg(feature = "host_env")]
    {
        host_ssl::is_ca_certificate(der)
    }
    #[cfg(not(feature = "host_env"))]
    {
        x509_parser::certificate::X509Certificate::from_der(der)
            .ok()
            .map(|(_, cert)| {
                cert.basic_constraints()
                    .ok()
                    .flatten()
                    .is_some_and(|constraints| constraints.value.ca)
                    // OpenSSL's X509_check_ca retains its legacy rule for a
                    // self-issued X.509v1 trust anchor without BasicConstraints.
                    || (cert.version().0 == 0 && cert.subject() == cert.issuer())
            })
            .unwrap_or(false)
    }
}

/// Return `(all_x509, ca_x509)`.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_cert_store_stats(context: *const Context) -> (usize, usize) {
    let context = unsafe { &*context };
    (
        context.root_der.len(),
        context
            .root_der
            .iter()
            .filter(|der| certificate_is_ca(der))
            .count(),
    )
}

/// Full DER for CA certificates only.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_ca_certs(context: *const Context) -> Vec<Vec<u8>> {
    unsafe { &*context }
        .root_der
        .iter()
        .filter(|der| certificate_is_ca(der))
        .cloned()
        .collect()
}

#[cfg(feature = "host_env")]
type DistinguishedName = host_ssl::cert::DistinguishedName;
#[cfg(not(feature = "host_env"))]
type DistinguishedName = Vec<Vec<(String, String)>>;

#[cfg(feature = "host_env")]
use host_ssl::cert::SubjectAlternativeName;
#[cfg(not(feature = "host_env"))]
struct SubjectAlternativeName {
    kind: &'static str,
    value: String,
    directory_name: DistinguishedName,
}

/// Owned projection of the X.509 fields exposed by `_test_decode_cert()`
/// and by `SSLContext.get_ca_certs()`. Keeping this projection native
/// prevents x509-parser's borrowed type graph from entering the translated
/// interpreter.
#[cfg(feature = "host_env")]
pub type DecodedCertificate = host_ssl::DecodedCertificate;

/// Owned projection of the X.509 fields exposed by `_test_decode_cert()`
/// and by `SSLContext.get_ca_certs()`. Keeping this projection native
/// prevents x509-parser's borrowed type graph from entering the translated
/// interpreter.
#[cfg(not(feature = "host_env"))]
pub struct DecodedCertificate {
    issuer: DistinguishedName,
    subject: DistinguishedName,
    not_after: String,
    not_before: String,
    serial_number: String,
    version: i32,
    ocsp: Vec<String>,
    ca_issuers: Vec<String>,
    crl_distribution_points: Vec<String>,
    subject_alt_names: Vec<SubjectAlternativeName>,
}

#[cfg(not(feature = "host_env"))]
fn oid_attribute_name(oid: &str) -> String {
    match oid {
        "2.5.4.3" => "commonName".to_string(),
        "2.5.4.6" => "countryName".to_string(),
        "2.5.4.7" => "localityName".to_string(),
        "2.5.4.8" => "stateOrProvinceName".to_string(),
        "2.5.4.10" => "organizationName".to_string(),
        "2.5.4.11" => "organizationalUnitName".to_string(),
        "1.2.840.113549.1.9.1" => "emailAddress".to_string(),
        _ => oid.to_string(),
    }
}

#[cfg(not(feature = "host_env"))]
fn decode_name(name: &x509_parser::x509::X509Name<'_>) -> DistinguishedName {
    name.iter()
        .map(|rdn| {
            rdn.iter()
                .map(|attribute| {
                    let oid = attribute.attr_type().to_id_string();
                    let value = attribute
                        .attr_value()
                        .as_str()
                        .map(str::to_string)
                        .unwrap_or_else(|_| {
                            String::from_utf8_lossy(attribute.attr_value().data).into_owned()
                        });
                    (oid_attribute_name(&oid), value)
                })
                .collect()
        })
        .collect()
}

#[cfg(not(feature = "host_env"))]
fn format_certificate_time(value: &x509_parser::time::ASN1Time) -> String {
    let date = value.to_datetime();
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    format!(
        "{} {:>2} {:02}:{:02}:{:02} {:04} GMT",
        MONTHS[date.month() as usize - 1],
        date.day(),
        date.hour(),
        date.minute(),
        date.second(),
        date.year(),
    )
}

#[cfg(not(feature = "host_env"))]
fn format_ip_address(ip: &[u8]) -> String {
    match ip.len() {
        4 => format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3]),
        16 => ip
            .as_chunks::<2>()
            .0
            .iter()
            .map(|part| format!("{:X}", u16::from_be_bytes(*part)))
            .collect::<Vec<_>>()
            .join(":"),
        _ => "<invalid>".to_string(),
    }
}

#[cfg(feature = "host_env")]
fn decode_certificate(der: &[u8]) -> NativeResult<DecodedCertificate> {
    host_ssl::decode_certificate(der).map_err(pem_error)
}

#[cfg(not(feature = "host_env"))]
fn decode_certificate(der: &[u8]) -> NativeResult<DecodedCertificate> {
    use x509_parser::extensions::{DistributionPointName, GeneralName, ParsedExtension};
    use x509_parser::oid_registry::{
        OID_PKIX_AUTHORITY_INFO_ACCESS, OID_X509_EXT_CRL_DISTRIBUTION_POINTS,
    };

    let (_, cert) = x509_parser::parse_x509_certificate(der)
        .map_err(|error| pem_error(format!("failed to parse certificate: {error}")))?;
    let mut decoded = DecodedCertificate {
        issuer: decode_name(cert.issuer()),
        subject: decode_name(cert.subject()),
        not_after: format_certificate_time(&cert.validity().not_after),
        not_before: format_certificate_time(&cert.validity().not_before),
        serial_number: {
            let mut serial = cert.serial.to_str_radix(16).to_uppercase();
            if serial.len() % 2 != 0 {
                serial.insert(0, '0');
            }
            serial
        },
        version: cert.version().0 as i32 + 1,
        ocsp: Vec::new(),
        ca_issuers: Vec::new(),
        crl_distribution_points: Vec::new(),
        subject_alt_names: Vec::new(),
    };

    if let Ok(extensions) = cert.tbs_certificate.extensions_map() {
        if let Some(extension) = extensions.get(&OID_PKIX_AUTHORITY_INFO_ACCESS)
            && let ParsedExtension::AuthorityInfoAccess(access) = extension.parsed_extension()
        {
            for description in &access.accessdescs {
                if let GeneralName::URI(uri) = &description.access_location {
                    match description.access_method.to_id_string().as_str() {
                        "1.3.6.1.5.5.7.48.1" => decoded.ocsp.push((*uri).to_string()),
                        "1.3.6.1.5.5.7.48.2" => decoded.ca_issuers.push((*uri).to_string()),
                        _ => {}
                    }
                }
            }
        }
        if let Some(extension) = extensions.get(&OID_X509_EXT_CRL_DISTRIBUTION_POINTS)
            && let ParsedExtension::CRLDistributionPoints(points) = extension.parsed_extension()
        {
            for point in &points.points {
                if let Some(DistributionPointName::FullName(names)) = &point.distribution_point {
                    for name in names {
                        if let GeneralName::URI(uri) = name {
                            decoded.crl_distribution_points.push((*uri).to_string());
                        }
                    }
                }
            }
        }
    }

    if let Ok(Some(extension)) = cert.subject_alternative_name() {
        for name in &extension.value.general_names {
            let entry = match name {
                GeneralName::DNSName(value) => SubjectAlternativeName {
                    kind: "DNS",
                    value: (*value).to_string(),
                    directory_name: Vec::new(),
                },
                GeneralName::IPAddress(value) => SubjectAlternativeName {
                    kind: "IP Address",
                    value: format_ip_address(value),
                    directory_name: Vec::new(),
                },
                GeneralName::RFC822Name(value) => SubjectAlternativeName {
                    kind: "email",
                    value: (*value).to_string(),
                    directory_name: Vec::new(),
                },
                GeneralName::URI(value) => SubjectAlternativeName {
                    kind: "URI",
                    value: (*value).to_string(),
                    directory_name: Vec::new(),
                },
                GeneralName::OtherName(_, _) => SubjectAlternativeName {
                    kind: "othername",
                    value: "<unsupported>".to_string(),
                    directory_name: Vec::new(),
                },
                GeneralName::DirectoryName(value) => SubjectAlternativeName {
                    kind: "DirName",
                    value: String::new(),
                    directory_name: decode_name(value),
                },
                GeneralName::RegisteredID(value) => SubjectAlternativeName {
                    kind: "Registered ID",
                    value: value.to_id_string(),
                    directory_name: Vec::new(),
                },
                _ => continue,
            };
            decoded.subject_alt_names.push(entry);
        }
    }
    Ok(decoded)
}

#[inline(never)]
pub fn certificate_decode_der(der: &[u8]) -> NativeResult<*mut DecodedCertificate> {
    decode_certificate(der).map(|cert| Box::into_raw(Box::new(cert)))
}

#[inline(never)]
pub fn certificate_decode_file(path: &std::path::Path) -> NativeResult<*mut DecodedCertificate> {
    let data = std::fs::read(path).map_err(io_error)?;
    let certs = read_pem_certificates(&data)?;
    certificate_decode_der(certs[0].as_ref())
}

fn push_rfc2253_value(output: &mut String, value: &[u8]) {
    for (index, byte) in value.iter().copied().enumerate() {
        let must_hex_escape = !(0x20..=0x7e).contains(&byte) || byte == 0;
        if must_hex_escape {
            use std::fmt::Write;
            let _ = write!(output, "\\{byte:02X}");
            continue;
        }
        let leading = index == 0 && (byte == b' ' || byte == b'#');
        let trailing = index + 1 == value.len() && byte == b' ';
        if leading || trailing || matches!(byte, b',' | b'+' | b'"' | b'\\' | b'<' | b'>' | b';') {
            output.push('\\');
        }
        output.push(byte as char);
    }
}

/// RFC 2253 subject rendering used by PyPy's `Certificate.__repr__`.
#[inline(never)]
pub fn certificate_subject_rfc2253(der: &[u8]) -> NativeResult<String> {
    let (_, certificate) = x509_parser::parse_x509_certificate(der)
        .map_err(|error| pem_error(format!("unable to decode certificate: {error}")))?;
    let mut output = String::new();
    let rdns: Vec<_> = certificate.subject().iter_rdn().collect();
    for (rdn_index, rdn) in rdns.into_iter().rev().enumerate() {
        if rdn_index != 0 {
            output.push(',');
        }
        for (attribute_index, attribute) in rdn.iter().enumerate() {
            if attribute_index != 0 {
                output.push('+');
            }
            let name = x509_parser::objects::oid2abbrev(
                attribute.attr_type(),
                x509_parser::objects::oid_registry(),
            )
            .map(str::to_owned)
            .unwrap_or_else(|_| attribute.attr_type().to_id_string());
            output.push_str(&name);
            output.push('=');
            push_rfc2253_value(&mut output, attribute.as_slice());
        }
    }
    Ok(output)
}

/// OpenSSL's `X509_subject_name_hash`: the low 32 bits of SHA-1 over the
/// canonical subject Name encoding, interpreted in little-endian order.
fn der_length(output: &mut Vec<u8>, length: usize) {
    if length < 128 {
        output.push(length as u8);
        return;
    }
    let bytes = length.to_be_bytes();
    let first = bytes
        .iter()
        .position(|byte| *byte != 0)
        .unwrap_or(bytes.len() - 1);
    output.push(0x80 | (bytes.len() - first) as u8);
    output.extend_from_slice(&bytes[first..]);
}

fn der_value(tag: u8, contents: &[u8]) -> Vec<u8> {
    let mut output = Vec::with_capacity(contents.len() + 6);
    output.push(tag);
    der_length(&mut output, contents.len());
    output.extend_from_slice(contents);
    output
}

fn canonical_string_value(
    attribute: &x509_parser::x509::AttributeTypeAndValue<'_>,
) -> (u8, Vec<u8>) {
    let tag = attribute.attr_value().tag().0;
    let input = attribute.as_slice();
    let decoded = match tag {
        // UTF8String plus the single-byte ASN.1 character string types in
        // OpenSSL's ASN1_MASK_CANON.
        12 | 18 | 19 | 20 | 22 | 26 => {
            if tag == 20 {
                input
                    .iter()
                    .flat_map(|byte| char::from(*byte).to_string().into_bytes())
                    .collect()
            } else {
                input.to_vec()
            }
        }
        // UniversalString and BMPString.
        28 => input
            .as_chunks::<4>()
            .0
            .iter()
            .filter_map(|bytes| {
                char::from_u32(u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
            })
            .flat_map(|value| value.to_string().into_bytes())
            .collect(),
        30 => char::decode_utf16(
            input
                .as_chunks::<2>()
                .0
                .iter()
                .map(|bytes| u16::from_be_bytes([bytes[0], bytes[1]])),
        )
        .map(|value| value.unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect::<String>()
        .into_bytes(),
        // Types outside ASN1_MASK_CANON are copied without conversion.
        _ => return (tag as u8, input.to_vec()),
    };
    let is_space = |byte: &u8| matches!(*byte, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let mut output = Vec::with_capacity(decoded.len());
    for word in decoded.split(is_space).filter(|part| !part.is_empty()) {
        if !output.is_empty() {
            output.push(b' ');
        }
        output.extend(word.iter().map(u8::to_ascii_lowercase));
    }
    (12, output)
}

fn canonical_name_der(name: &x509_parser::x509::X509Name<'_>) -> Vec<u8> {
    let mut output = Vec::new();
    for rdn in name.iter_rdn() {
        let mut entries = Vec::new();
        for attribute in rdn.iter() {
            let mut entry = der_value(6, attribute.attr_type().as_bytes());
            let (tag, value) = canonical_string_value(attribute);
            entry.extend_from_slice(&der_value(tag, &value));
            entries.push(der_value(0x30, &entry));
        }
        // ASN.1 SET OF canonical ordering is lexicographic over each complete
        // DER element. OpenSSL's X509_NAME_ENTRIES encoder applies this sort.
        entries.sort();
        let contents: Vec<u8> = entries.into_iter().flatten().collect();
        output.extend_from_slice(&der_value(0x31, &contents));
    }
    output
}

#[inline(never)]
pub fn certificate_subject_hash(der: &[u8]) -> NativeResult<i64> {
    let (_, certificate) = x509_parser::parse_x509_certificate(der)
        .map_err(|error| pem_error(format!("unable to decode certificate: {error}")))?;
    let digest = Sha1::digest(canonical_name_der(certificate.subject()));
    Ok(u32::from_le_bytes([digest[0], digest[1], digest[2], digest[3]]) as i64)
}

/// # Safety
/// `cert` must be null or a live pointer returned by a certificate decoder.
#[inline(never)]
pub unsafe fn certificate_free(cert: *mut DecodedCertificate) {
    if !cert.is_null() {
        unsafe { drop(Box::from_raw(cert)) };
    }
}

macro_rules! certificate_string {
    ($name:ident, $field:ident) => {
        #[inline(never)]
        pub unsafe fn $name(cert: *const DecodedCertificate) -> String {
            unsafe { (*cert).$field.clone() }
        }
    };
}

certificate_string!(certificate_not_after, not_after);
certificate_string!(certificate_not_before, not_before);
certificate_string!(certificate_serial_number, serial_number);

#[inline(never)]
pub unsafe fn certificate_version(cert: *const DecodedCertificate) -> i32 {
    unsafe { (*cert).version }
}

fn decoded_name(cert: &DecodedCertificate, subject: bool) -> &DistinguishedName {
    if subject { &cert.subject } else { &cert.issuer }
}

#[inline(never)]
pub unsafe fn certificate_name_rdn_count(cert: *const DecodedCertificate, subject: bool) -> usize {
    decoded_name(unsafe { &*cert }, subject).len()
}

#[inline(never)]
pub unsafe fn certificate_name_attribute_count(
    cert: *const DecodedCertificate,
    subject: bool,
    rdn: usize,
) -> usize {
    decoded_name(unsafe { &*cert }, subject)[rdn].len()
}

#[inline(never)]
pub unsafe fn certificate_name_attribute_key(
    cert: *const DecodedCertificate,
    subject: bool,
    rdn: usize,
    attribute: usize,
) -> String {
    decoded_name(unsafe { &*cert }, subject)[rdn][attribute]
        .0
        .clone()
}

#[inline(never)]
pub unsafe fn certificate_name_attribute_value(
    cert: *const DecodedCertificate,
    subject: bool,
    rdn: usize,
    attribute: usize,
) -> String {
    decoded_name(unsafe { &*cert }, subject)[rdn][attribute]
        .1
        .clone()
}

fn certificate_urls(cert: &DecodedCertificate, kind: i32) -> &Vec<String> {
    match kind {
        0 => &cert.ocsp,
        1 => &cert.ca_issuers,
        _ => &cert.crl_distribution_points,
    }
}

#[inline(never)]
pub unsafe fn certificate_url_count(cert: *const DecodedCertificate, kind: i32) -> usize {
    certificate_urls(unsafe { &*cert }, kind).len()
}

#[inline(never)]
pub unsafe fn certificate_url(cert: *const DecodedCertificate, kind: i32, index: usize) -> String {
    certificate_urls(unsafe { &*cert }, kind)[index].clone()
}

#[inline(never)]
pub unsafe fn certificate_san_count(cert: *const DecodedCertificate) -> usize {
    unsafe { (*cert).subject_alt_names.len() }
}

fn decoded_san(cert: &DecodedCertificate, index: usize) -> &SubjectAlternativeName {
    &cert.subject_alt_names[index]
}

#[inline(never)]
pub unsafe fn certificate_san_kind(cert: *const DecodedCertificate, index: usize) -> &'static str {
    decoded_san(unsafe { &*cert }, index).kind
}

#[inline(never)]
pub unsafe fn certificate_san_value(cert: *const DecodedCertificate, index: usize) -> String {
    decoded_san(unsafe { &*cert }, index).value.clone()
}

#[inline(never)]
pub unsafe fn certificate_san_directory_rdn_count(
    cert: *const DecodedCertificate,
    index: usize,
) -> usize {
    decoded_san(unsafe { &*cert }, index).directory_name.len()
}

#[inline(never)]
pub unsafe fn certificate_san_directory_attribute_count(
    cert: *const DecodedCertificate,
    index: usize,
    rdn: usize,
) -> usize {
    decoded_san(unsafe { &*cert }, index).directory_name[rdn].len()
}

#[inline(never)]
pub unsafe fn certificate_san_directory_attribute_key(
    cert: *const DecodedCertificate,
    index: usize,
    rdn: usize,
    attribute: usize,
) -> String {
    decoded_san(unsafe { &*cert }, index).directory_name[rdn][attribute]
        .0
        .clone()
}

#[inline(never)]
pub unsafe fn certificate_san_directory_attribute_value(
    cert: *const DecodedCertificate,
    index: usize,
    rdn: usize,
    attribute: usize,
) -> String {
    decoded_san(unsafe { &*cert }, index).directory_name[rdn][attribute]
        .1
        .clone()
}

/// One OpenSSL object, as `_ssl.txt2obj` / `nid2obj` report it.
#[derive(Clone, Copy, Debug)]
pub struct OidInfo {
    pub nid: i32,
    pub short_name: &'static str,
    pub long_name: &'static str,
    pub oid: Option<&'static str>,
}

fn oid_info(entry: &'static host_ssl::oid::OidEntry) -> OidInfo {
    OidInfo {
        nid: entry.nid,
        short_name: entry.short_name,
        long_name: entry.long_name,
        oid: entry.oid_string(),
    }
}

#[inline(never)]
pub fn oid_by_nid(nid: i32) -> Option<OidInfo> {
    host_ssl::oid::find_by_nid(nid).map(oid_info)
}

#[inline(never)]
pub fn oid_by_oid_string(oid: &str) -> Option<OidInfo> {
    host_ssl::oid::find_by_oid_string(oid).map(oid_info)
}

#[inline(never)]
pub fn oid_by_name(name: &str) -> Option<OidInfo> {
    host_ssl::oid::find_by_name(name).map(oid_info)
}

/// `PY_SSL_DEFAULT_CIPHER_STRING`, which every new context applies.
const DEFAULT_CIPHER_STRING: &str = "@SECLEVEL=2:ECDH+AESGCM:ECDH+CHACHA20:ECDH+AES:DHE+AES:\
                                     !aNULL:!eNULL:!aDSS:!SHA1:!AESCCM";
/// `TLS_DEFAULT_CIPHERSUITES`.
const DEFAULT_CIPHERSUITES: &str =
    "TLS_AES_256_GCM_SHA384:TLS_CHACHA20_POLY1305_SHA256:TLS_AES_128_GCM_SHA256";

/// The suites of the provider in the order of `ssl_create_cipher_list`, which
/// is the order of the ciphers that one word of a cipher string selects.
static CIPHER_SUITES: &[rustls::SupportedCipherSuite] = {
    use rustls::crypto::aws_lc_rs::cipher_suite::*;
    &[
        TLS13_AES_256_GCM_SHA384,
        TLS13_CHACHA20_POLY1305_SHA256,
        TLS13_AES_128_GCM_SHA256,
        TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384,
        TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384,
        TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256,
        TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256,
        TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256,
        TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256,
    ]
};

#[derive(Clone, Copy)]
struct CipherInfo {
    name: &'static str,
    protocol: &'static str,
    bits: i32,
    aead: bool,
    symmetric: &'static str,
    kea: &'static str,
    auth: &'static str,
}

/// What `cipher_to_dict` reports of each entry of [`CIPHER_SUITES`].
const CIPHERS: &[CipherInfo] = &[
    CipherInfo {
        name: "TLS_AES_256_GCM_SHA384",
        protocol: "TLSv1.3",
        bits: 256,
        aead: true,
        symmetric: "aes-256-gcm",
        kea: "kx-any",
        auth: "auth-any",
    },
    CipherInfo {
        name: "TLS_CHACHA20_POLY1305_SHA256",
        protocol: "TLSv1.3",
        bits: 256,
        aead: true,
        symmetric: "chacha20-poly1305",
        kea: "kx-any",
        auth: "auth-any",
    },
    CipherInfo {
        name: "TLS_AES_128_GCM_SHA256",
        protocol: "TLSv1.3",
        bits: 128,
        aead: true,
        symmetric: "aes-128-gcm",
        kea: "kx-any",
        auth: "auth-any",
    },
    CipherInfo {
        name: "ECDHE-ECDSA-AES256-GCM-SHA384",
        protocol: "TLSv1.2",
        bits: 256,
        aead: true,
        symmetric: "aes-256-gcm",
        kea: "kx-ecdhe",
        auth: "auth-ecdsa",
    },
    CipherInfo {
        name: "ECDHE-RSA-AES256-GCM-SHA384",
        protocol: "TLSv1.2",
        bits: 256,
        aead: true,
        symmetric: "aes-256-gcm",
        kea: "kx-ecdhe",
        auth: "auth-rsa",
    },
    CipherInfo {
        name: "ECDHE-ECDSA-CHACHA20-POLY1305",
        protocol: "TLSv1.2",
        bits: 256,
        aead: true,
        symmetric: "chacha20-poly1305",
        kea: "kx-ecdhe",
        auth: "auth-ecdsa",
    },
    CipherInfo {
        name: "ECDHE-RSA-CHACHA20-POLY1305",
        protocol: "TLSv1.2",
        bits: 256,
        aead: true,
        symmetric: "chacha20-poly1305",
        kea: "kx-ecdhe",
        auth: "auth-rsa",
    },
    CipherInfo {
        name: "ECDHE-ECDSA-AES128-GCM-SHA256",
        protocol: "TLSv1.2",
        bits: 128,
        aead: true,
        symmetric: "aes-128-gcm",
        kea: "kx-ecdhe",
        auth: "auth-ecdsa",
    },
    CipherInfo {
        name: "ECDHE-RSA-AES128-GCM-SHA256",
        protocol: "TLSv1.2",
        bits: 128,
        aead: true,
        symmetric: "aes-128-gcm",
        kea: "kx-ecdhe",
        auth: "auth-rsa",
    },
];

#[inline(never)]
pub fn cipher_name(index: usize) -> &'static str {
    CIPHERS[index].name
}
#[inline(never)]
pub fn cipher_id(index: usize) -> i64 {
    0x0300_0000 | i64::from(u16::from(CIPHER_SUITES[index].suite()))
}
#[inline(never)]
pub fn cipher_description(index: usize) -> String {
    #[cfg(feature = "host_env")]
    {
        ensure_provider();
        cipher::describe(&CIPHER_SUITES[index]).description
    }
    #[cfg(not(feature = "host_env"))]
    {
        CIPHERS[index].name.to_string()
    }
}
#[inline(never)]
pub fn cipher_protocol(index: usize) -> &'static str {
    CIPHERS[index].protocol
}
#[inline(never)]
pub fn cipher_bits(index: usize) -> i32 {
    CIPHERS[index].bits
}
#[inline(never)]
pub fn cipher_aead(index: usize) -> bool {
    CIPHERS[index].aead
}
#[inline(never)]
pub fn cipher_symmetric(index: usize) -> &'static str {
    CIPHERS[index].symmetric
}
#[inline(never)]
pub fn cipher_kea(index: usize) -> &'static str {
    CIPHERS[index].kea
}
#[inline(never)]
pub fn cipher_auth(index: usize) -> &'static str {
    CIPHERS[index].auth
}

#[inline(never)]
pub fn validate_cipher_string(pattern: &str) -> Result<(), &'static str> {
    parse_cipher_string(pattern).map(|_| ())
}

#[inline(never)]
pub fn default_cipher_string() -> &'static str {
    DEFAULT_CIPHER_STRING
}

/// OpenSSL's name for each cipher suite rustls can negotiate.
///
/// `rustls::CipherSuite` renders through `Debug`, which carries no stability
/// guarantee, and its TLS 1.2 spelling differs from OpenSSL's anyway.  Both
/// `set_ciphers()` selection and `SSLSocket.cipher()` read this table so a
/// rustls upgrade cannot silently change either.
///
/// A suite absent from this table is neither selectable nor reportable, so a
/// provider gaining one has to be named here as well as in [`CIPHER_SUITES`]
/// and [`CIPHERS`].
fn openssl_cipher_name(suite: rustls::SupportedCipherSuite) -> Option<&'static str> {
    #[cfg(feature = "host_env")]
    {
        Some(cipher::describe(&suite).name)
    }
    #[cfg(not(feature = "host_env"))]
    {
        use rustls::CipherSuite;
        Some(match suite.suite() {
            CipherSuite::TLS13_AES_128_GCM_SHA256 => "TLS_AES_128_GCM_SHA256",
            CipherSuite::TLS13_AES_256_GCM_SHA384 => "TLS_AES_256_GCM_SHA384",
            CipherSuite::TLS13_CHACHA20_POLY1305_SHA256 => "TLS_CHACHA20_POLY1305_SHA256",
            CipherSuite::TLS_ECDHE_ECDSA_WITH_AES_128_GCM_SHA256 => "ECDHE-ECDSA-AES128-GCM-SHA256",
            CipherSuite::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384 => "ECDHE-ECDSA-AES256-GCM-SHA384",
            CipherSuite::TLS_ECDHE_ECDSA_WITH_CHACHA20_POLY1305_SHA256 => {
                "ECDHE-ECDSA-CHACHA20-POLY1305"
            }
            CipherSuite::TLS_ECDHE_RSA_WITH_AES_128_GCM_SHA256 => "ECDHE-RSA-AES128-GCM-SHA256",
            CipherSuite::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384 => "ECDHE-RSA-AES256-GCM-SHA384",
            CipherSuite::TLS_ECDHE_RSA_WITH_CHACHA20_POLY1305_SHA256 => {
                "ECDHE-RSA-CHACHA20-POLY1305"
            }
            _ => return None,
        })
    }
}

#[cfg(not(feature = "host_env"))]
fn cipher_pattern_matches(suite: rustls::SupportedCipherSuite, pattern: &str) -> bool {
    if suite.tls13().is_some() {
        return false;
    }
    let Some(name) = openssl_cipher_name(suite) else {
        return false;
    };
    match pattern {
        "ALL" | "DEFAULT" | "HIGH" => true,
        "AES128" => name.contains("AES128"),
        "AES256" => name.contains("AES256"),
        "AESGCM" => name.contains("AES") && name.contains("GCM"),
        "CHACHA20" => name.contains("CHACHA20"),
        "ECDH" | "ECDHE" | "KECDHE" => name.contains("ECDHE"),
        "ECDSA" | "AECDSA" => name.contains("ECDSA"),
        "RSA" | "ARSA" | "KRSA" => name.contains("RSA"),
        "NULL" | "ANULL" | "ENULL" => false,
        _ => {
            let compact_name = name.replace('_', "").replace('-', "");
            let compact_pattern = pattern.replace('_', "").replace('-', "");
            compact_name.contains(&compact_pattern)
        }
    }
}

/// `SSL_CTX_get_ciphers`: the table indexes of the ciphers of this context, in
/// the order of preference and with the suites of TLS 1.3 first.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_ciphers(context: *const Context) -> Vec<usize> {
    let context = unsafe { &*context };
    let suites = context.tls13_cipher_suites.iter();
    suites
        .chain(&context.cipher_suites)
        .filter_map(|suite| {
            CIPHER_SUITES
                .iter()
                .position(|known| known.suite() == suite.suite())
        })
        .collect()
}

/// The TLS 1.2 suites that an OpenSSL cipher string selects, in its order.
fn parse_cipher_string(pattern: &str) -> Result<Vec<rustls::SupportedCipherSuite>, &'static str> {
    ensure_provider();
    #[cfg(feature = "host_env")]
    {
        let (mut selected, _) = cipher::CipherList::parse_to_rustls(pattern)
            .map_err(|_| "No cipher can be selected.")?;
        selected.retain(|suite| suite.tls13().is_none());
        if selected.is_empty() {
            Err("No cipher can be selected.")
        } else {
            Ok(selected)
        }
    }
    #[cfg(not(feature = "host_env"))]
    {
        let mut selected = Vec::new();
        let mut exclusions = Vec::new();
        for raw in pattern.split(':') {
            let token = raw.trim().to_ascii_uppercase();
            if token.is_empty() || token.starts_with('@') || token.starts_with('+') {
                continue;
            }
            if let Some(excluded) = token.strip_prefix('!') {
                exclusions.push(excluded.to_string());
                continue;
            }
            let parts: Vec<&str> = token.split('+').collect();
            for suite in CIPHER_SUITES {
                if parts
                    .iter()
                    .all(|part| cipher_pattern_matches(*suite, part))
                    && !selected
                        .iter()
                        .any(|known: &rustls::SupportedCipherSuite| known.suite() == suite.suite())
                {
                    selected.push(*suite);
                }
            }
        }
        selected.retain(|suite| {
            !exclusions
                .iter()
                .any(|pattern| cipher_pattern_matches(*suite, pattern))
        });
        if selected.is_empty() {
            Err("No cipher can be selected.")
        } else {
            Ok(selected)
        }
    }
}

/// Apply OpenSSL's TLS <= 1.2 cipher-list selection. The TLS 1.3 suites stay
/// as they are, matching `SSL_CTX_set_cipher_list` semantics.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_cipher_list(
    context: *mut Context,
    pattern: &str,
) -> Result<(), &'static str> {
    unsafe { (*context).cipher_suites = parse_cipher_string(pattern)? };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

/// Restrict key exchange to the curve selected by SSLContext.set_ecdh_curve.
/// OpenSSL stores this choice directly on SSL_CTX; keep the equivalent state
/// on our native Context and apply it to each immutable rustls provider built
/// from that context.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_ecdh_curve(
    context: *mut Context,
    curve: &str,
) -> Result<(), &'static str> {
    #[cfg(feature = "host_env")]
    let _ = cipher::kx_group_by_openssl_name(curve).ok_or("unknown elliptic curve")?;
    let group = kx_group_from_openssl_list_name(curve).ok_or("unknown elliptic curve name")?;
    unsafe { (*context).kx_groups = Some(vec![group]) };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

fn parse_ciphersuites(pattern: &str) -> Result<Vec<rustls::SupportedCipherSuite>, &'static str> {
    ensure_provider();
    let mut selected = Vec::new();
    let mut saw_token = false;
    for raw in pattern.split(':') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        saw_token = true;
        let Some(suite) = CIPHER_SUITES
            .iter()
            .copied()
            .find(|suite| suite.tls13().is_some() && openssl_cipher_name(*suite) == Some(name))
        else {
            continue;
        };
        if !selected
            .iter()
            .any(|known: &rustls::SupportedCipherSuite| known.suite() == suite.suite())
        {
            selected.push(suite);
        }
    }
    if selected.is_empty() && (saw_token || !pattern.is_empty()) {
        return Err("No cipher suite can be selected.");
    }
    Ok(selected)
}

/// `_ssl__SSLContext_set_ciphersuites_impl`: TLS 1.3 suites only.  Unknown
/// names are skipped when at least one name is valid; an empty string clears
/// the TLS 1.3 list.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_ciphersuites(
    context: *mut Context,
    pattern: &str,
) -> Result<(), &'static str> {
    unsafe { (*context).tls13_cipher_suites = parse_ciphersuites(pattern)? };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

fn kx_group_from_openssl_list_name(
    name: &str,
) -> Option<&'static dyn rustls::crypto::SupportedKxGroup> {
    let mapped = match name {
        "P-256" => "prime256v1",
        "P-384" => "secp384r1",
        "P-521" => "secp521r1",
        other => other,
    };
    #[cfg(feature = "host_env")]
    {
        cipher::kx_group_by_openssl_name(mapped).or_else(|| cipher::kx_group_by_openssl_name(name))
    }
    #[cfg(not(feature = "host_env"))]
    {
        Some(match mapped {
            "prime256v1" | "secp256r1" => rustls::crypto::aws_lc_rs::kx_group::SECP256R1,
            "secp384r1" | "prime384v1" => rustls::crypto::aws_lc_rs::kx_group::SECP384R1,
            "X25519" | "x25519" => rustls::crypto::aws_lc_rs::kx_group::X25519,
            _ => return None,
        })
    }
}

fn parse_groups(
    list: &str,
) -> Result<Option<Vec<&'static dyn rustls::crypto::SupportedKxGroup>>, &'static str> {
    if list.is_empty() {
        return Ok(None);
    }
    let mut selected = Vec::new();
    let mut saw_token = false;
    for raw in list.split(':') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        saw_token = true;
        let group = kx_group_from_openssl_list_name(name).ok_or("unrecognized group")?;
        if !selected
            .iter()
            .any(|known: &&'static dyn rustls::crypto::SupportedKxGroup| {
                known.name() == group.name()
            })
        {
            selected.push(group);
        }
    }
    if !saw_token {
        return Err("unrecognized group");
    }
    Ok(Some(selected))
}

/// `_ssl__SSLContext_set_groups_impl`: colon-separated OpenSSL group names.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_groups(context: *mut Context, list: &str) -> Result<(), &'static str> {
    unsafe { (*context).kx_groups = parse_groups(list)? };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

fn signature_scheme_from_openssl_name(name: &str) -> Option<rustls::SignatureScheme> {
    use rustls::SignatureScheme::*;
    Some(match name {
        "rsa_pss_rsae_sha256" => RSA_PSS_SHA256,
        "rsa_pss_rsae_sha384" => RSA_PSS_SHA384,
        "rsa_pss_rsae_sha512" => RSA_PSS_SHA512,
        "rsa_pkcs1_sha256" => RSA_PKCS1_SHA256,
        "rsa_pkcs1_sha384" => RSA_PKCS1_SHA384,
        "rsa_pkcs1_sha512" => RSA_PKCS1_SHA512,
        "ecdsa_secp256r1_sha256" => ECDSA_NISTP256_SHA256,
        "ecdsa_secp384r1_sha384" => ECDSA_NISTP384_SHA384,
        "ecdsa_secp521r1_sha512" => ECDSA_NISTP521_SHA512,
        "ed25519" => ED25519,
        "ed448" => ED448,
        "rsa_pkcs1_sha1" => RSA_PKCS1_SHA1,
        "ecdsa_sha1" => ECDSA_SHA1_Legacy,
        _ => return None,
    })
}

fn parse_sigalgs(list: &str) -> Result<Vec<rustls::SignatureScheme>, &'static str> {
    let mut selected = Vec::new();
    let mut saw_token = false;
    for raw in list.split(':') {
        let name = raw.trim();
        if name.is_empty() {
            continue;
        }
        saw_token = true;
        let scheme =
            signature_scheme_from_openssl_name(name).ok_or("unrecognized signature algorithm")?;
        if !selected.contains(&scheme) {
            selected.push(scheme);
        }
    }
    if !saw_token {
        return Err("unrecognized signature algorithm");
    }
    Ok(selected)
}

/// `_ssl__SSLContext_set_server_sigalgs_impl`: `SSL_CTX_set1_sigalgs_list`.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_server_sigalgs(
    context: *mut Context,
    list: &str,
) -> Result<(), &'static str> {
    unsafe { (*context).server_sigalgs = Some(parse_sigalgs(list)?) };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

/// `_ssl__SSLContext_set_client_sigalgs_impl`: `SSL_CTX_set1_client_sigalgs_list`.
///
/// # Safety
/// `context` must point to a live [`Context`].
#[inline(never)]
pub unsafe fn context_set_client_sigalgs(
    context: *mut Context,
    list: &str,
) -> Result<(), &'static str> {
    unsafe { (*context).client_sigalgs = Some(parse_sigalgs(list)?) };
    unsafe { (&*context).invalidate_policy() };
    Ok(())
}

#[derive(Debug)]
struct NoCertificateVerification;

impl rustls::client::danger::ServerCertVerifier for NoCertificateVerification {
    fn verify_server_cert(
        &self,
        _end_entity: &CertificateDer<'_>,
        _intermediates: &[CertificateDer<'_>],
        _server_name: &rustls::pki_types::ServerName<'_>,
        _ocsp_response: &[u8],
        _now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        let provider =
            rustls::crypto::CryptoProvider::get_default().expect("the _ssl provider is installed");
        verify_tls12_signature(
            message,
            cert,
            signature,
            &provider.signature_verification_algorithms,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        let provider =
            rustls::crypto::CryptoProvider::get_default().expect("the _ssl provider is installed");
        verify_tls13_signature(
            message,
            cert,
            signature,
            &provider.signature_verification_algorithms,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        rustls::crypto::CryptoProvider::get_default()
            .expect("the _ssl provider is installed")
            .signature_verification_algorithms
            .supported_schemes()
    }
}

/// `X509_verify_cert` for the certificate of either peer.
///
/// WebPKI checks the purpose, the validity period and the signatures. Decided
/// here are whether the chain ends in a trusted certificate, its extensions,
/// the name of the server and the revocation, and which error is reported when
/// several apply.
#[derive(Debug)]
struct ChainVerifier {
    webpki: WebPkiVerifier,
    chain_builder: Arc<VerifiedChainBuilder>,
    /// `SSLContext.check_hostname`.
    check_hostname: bool,
    host_flags: u32,
    /// `SSL_VERIFY_FAIL_IF_NO_PEER_CERT`.
    client_auth_mandatory: bool,
}

#[derive(Debug)]
enum WebPkiVerifier {
    /// WebPKI has no verifier for an empty trust store.
    NoTrustAnchors,
    Server(Arc<dyn rustls::client::danger::ServerCertVerifier>),
    Client(Arc<dyn rustls::server::danger::ClientCertVerifier>),
}

/// The signature of a handshake with the key of `certificate`. The functions of
/// rustls with these names read the certificate with WebPKI, which refuses one
/// of version 1 and critical extensions that OpenSSL knows.
fn verify_tls12_signature(
    message: &[u8],
    certificate: &CertificateDer<'_>,
    signature: &rustls::DigitallySignedStruct,
    supported: &rustls::crypto::WebPkiSupportedAlgorithms,
) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
    let bad_encoding = || rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding);
    let (_, certificate) =
        x509_parser::parse_x509_certificate(certificate).map_err(|_| bad_encoding())?;
    let algorithms = supported
        .mapping
        .iter()
        .find(|(scheme, _)| *scheme == signature.scheme)
        .map_or(&[][..], |(_, algorithms)| *algorithms);
    if has_valid_signature(
        algorithms,
        None,
        certificate.public_key(),
        message,
        signature.signature(),
    ) {
        Ok(rustls::client::danger::HandshakeSignatureValid::assertion())
    } else {
        Err(rustls::Error::InvalidCertificate(
            rustls::CertificateError::BadSignature,
        ))
    }
}

fn verify_tls13_signature(
    message: &[u8],
    certificate: &CertificateDer<'_>,
    signature: &rustls::DigitallySignedStruct,
    supported: &rustls::crypto::WebPkiSupportedAlgorithms,
) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
    let (_, certificate) = x509_parser::parse_x509_certificate(certificate)
        .map_err(|_| rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding))?;
    rustls::crypto::verify_tls13_signature_with_raw_key(
        message,
        &rustls::pki_types::SubjectPublicKeyInfoDer::from(certificate.public_key().raw),
        signature,
        supported,
    )
}

/// The contents of the first DER value in `data`, and what is behind it.
fn der_contents(data: &[u8]) -> Option<(&[u8], &[u8])> {
    let (rest, any) = x509_parser::asn1_rs::Any::from_der(data).ok()?;
    Some((any.data, rest))
}

/// Whether one of `algorithms` verifies `signature` over `message` with `key`.
/// `signature_algorithm` are the contents of the `AlgorithmIdentifier` that
/// names the algorithm, unless the caller has selected it already.
fn has_valid_signature(
    algorithms: &[&dyn rustls::pki_types::SignatureVerificationAlgorithm],
    signature_algorithm: Option<&[u8]>,
    key: &x509_parser::x509::SubjectPublicKeyInfo<'_>,
    message: &[u8],
    signature: &[u8],
) -> bool {
    let Some((key_algorithm, _)) =
        der_contents(key.raw).and_then(|(contents, _)| der_contents(contents))
    else {
        return false;
    };
    algorithms.iter().any(|algorithm| {
        algorithm.public_key_alg_id().as_ref() == key_algorithm
            && signature_algorithm
                .is_none_or(|expected| algorithm.signature_alg_id().as_ref() == expected)
            && algorithm
                .verify_signature(&key.subject_public_key.data, message, signature)
                .is_ok()
    })
}

const X509_CHECK_FLAG_ALWAYS_CHECK_SUBJECT: u32 = 0x1;
const X509_CHECK_FLAG_NO_WILDCARDS: u32 = 0x2;
const X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS: u32 = 0x4;
const X509_CHECK_FLAG_MULTI_LABEL_WILDCARDS: u32 = 0x8;
const X509_CHECK_FLAG_NEVER_CHECK_SUBJECT: u32 = 0x20;

/// Compare while ASCII ignoring case. The pattern must not contain NUL.
fn equal_nocase(pattern: &[u8], subject: &[u8]) -> bool {
    !pattern.contains(&0) && pattern.eq_ignore_ascii_case(subject)
}

fn has_idna_prefix(label: &[u8]) -> bool {
    label
        .get(..4)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"xn--"))
}

/// Compare the prefix and suffix with the subject, and check that the
/// characters in-between are valid.
fn wildcard_match(prefix: &[u8], suffix: &[u8], subject: &[u8], flags: u32) -> bool {
    if subject.len() < prefix.len() + suffix.len() {
        return false;
    }
    let (start, rest) = subject.split_at(prefix.len());
    let (matched, end) = rest.split_at(rest.len() - suffix.len());
    if !equal_nocase(prefix, start) || !equal_nocase(end, suffix) {
        return false;
    }
    // If the wildcard makes up the entire first label, it must match at
    // least one character.
    let whole_label = prefix.is_empty() && suffix.first() == Some(&b'.');
    if whole_label && matched.is_empty() {
        return false;
    }
    let allow_multi = whole_label && flags & X509_CHECK_FLAG_MULTI_LABEL_WILDCARDS != 0;
    // IDNA labels cannot match partial wildcards.
    if !whole_label && has_idna_prefix(subject) {
        return false;
    }
    // The wildcard may match a literal '*'.
    matched == b"*"
        || matched
            .iter()
            .all(|&c| c.is_ascii_alphanumeric() || c == b'-' || (allow_multi && c == b'.'))
}

/// The position of the first and only legal wildcard, either at the start or
/// end of a non-IDNA first and not final label.
fn valid_star(pattern: &[u8], flags: u32) -> Option<usize> {
    let mut star = None;
    let mut label_start = true;
    let mut label_hyphen = false;
    let mut label_idna = false;
    let mut dots = 0;
    for (i, &c) in pattern.iter().enumerate() {
        match c {
            b'*' => {
                let at_end = matches!(pattern.get(i + 1), None | Some(b'.'));
                if star.is_some() || label_idna || dots != 0 {
                    return None;
                }
                // Only full-label '*.example.com' wildcards?
                if flags & X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS != 0 && !(label_start && at_end) {
                    return None;
                }
                // No 'foo*bar' wildcards.
                if !label_start && !at_end {
                    return None;
                }
                star = Some(i);
                label_start = false;
            }
            b'.' => {
                if label_hyphen || label_start {
                    return None;
                }
                label_start = true;
                label_idna = false;
                dots += 1;
            }
            b'-' => {
                // No domain or subdomain starts with '-'.
                if label_start {
                    return None;
                }
                label_hyphen = true;
            }
            _ if c.is_ascii_alphanumeric() => {
                label_idna |= label_start && has_idna_prefix(&pattern[i..]);
                label_hyphen = false;
                label_start = false;
            }
            _ => return None,
        }
    }
    // The final label must not end in a hyphen or ".", and there must be at
    // least two dots after the star.
    if label_start || label_hyphen || dots < 2 {
        return None;
    }
    star
}

/// `equal_nocase` or `equal_wildcard`, as `do_x509_check` selects. A subject
/// with a leading dot never comes here: `server_hostname` rejects it.
fn host_matches(pattern: &[u8], subject: &[u8], flags: u32) -> bool {
    let star = if flags & X509_CHECK_FLAG_NO_WILDCARDS == 0 {
        valid_star(pattern, flags)
    } else {
        None
    };
    match star {
        Some(star) => wildcard_match(&pattern[..star], &pattern[star + 1..], subject, flags),
        None => !pattern.is_empty() && equal_nocase(pattern, subject),
    }
}

/// `ASN1_STRING_to_UTF8`, or `None` for a type or an encoding it rejects.
fn asn1_string_to_utf8(value: &x509_parser::der_parser::asn1_rs::Any<'_>) -> Option<String> {
    use x509_parser::der_parser::asn1_rs::Tag;
    match value.tag() {
        Tag::Utf8String => String::from_utf8(value.data.to_vec()).ok(),
        Tag::NumericString
        | Tag::PrintableString
        | Tag::T61String
        | Tag::Ia5String
        | Tag::VisibleString => Some(value.data.iter().map(|&byte| char::from(byte)).collect()),
        Tag::BmpString => {
            let (units, []) = value.data.as_chunks::<2>() else {
                return None;
            };
            String::from_utf16(
                &units
                    .iter()
                    .map(|unit| u16::from_be_bytes(*unit))
                    .collect::<Vec<_>>(),
            )
            .ok()
        }
        Tag::UniversalString => {
            let (units, []) = value.data.as_chunks::<4>() else {
                return None;
            };
            units
                .iter()
                .map(|unit| char::from_u32(u32::from_be_bytes(*unit)))
                .collect()
        }
        _ => None,
    }
}

fn is_dns_san(name: &x509_parser::extensions::GeneralName<'_>) -> bool {
    matches!(name, x509_parser::extensions::GeneralName::DNSName(_))
}

/// `X509_check_host`. A subjectAltName that does not parse matches nothing.
fn check_host(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    host: &str,
    flags: u32,
) -> bool {
    let Ok(san) = certificate.subject_alternative_name() else {
        return false;
    };
    let mut san_present = false;
    for name in san.iter().flat_map(|san| &san.value.general_names) {
        if let x509_parser::extensions::GeneralName::DNSName(name) = name {
            san_present = true;
            if host_matches(name.as_bytes(), host.as_bytes(), flags) {
                return true;
            }
        }
    }
    if san_present && flags & X509_CHECK_FLAG_ALWAYS_CHECK_SUBJECT == 0 {
        return false;
    }
    if flags & X509_CHECK_FLAG_NEVER_CHECK_SUBJECT != 0 {
        return false;
    }
    for attribute in certificate.subject().iter_common_name() {
        // A name that cannot be converted ends the search.
        let Some(name) = asn1_string_to_utf8(attribute.attr_value()) else {
            return false;
        };
        if host_matches(name.as_bytes(), host.as_bytes(), flags) {
            return true;
        }
    }
    false
}

/// `X509_check_ip`: the common name is not an address.
fn check_ip(certificate: &x509_parser::certificate::X509Certificate<'_>, address: &[u8]) -> bool {
    certificate
        .subject_alternative_name()
        .ok()
        .flatten()
        .is_some_and(|san| {
            san.value.general_names.iter().any(|name| {
                matches!(name, x509_parser::extensions::GeneralName::IPAddress(value) if *value == address)
            })
        })
}

/// A verification error that rustls has no name for.
#[derive(Debug)]
struct VerifyCodeError {
    verify_code: i32,
}

impl std::fmt::Display for VerifyCodeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(certificate_verify_message(self.verify_code))
    }
}

impl std::error::Error for VerifyCodeError {}

fn verify_code_error(verify_code: i32) -> rustls::Error {
    rustls::Error::InvalidCertificate(rustls::CertificateError::Other(rustls::OtherError(
        Arc::new(VerifyCodeError { verify_code }),
    )))
}

const X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT: i32 = 2;
const X509_V_ERR_UNABLE_TO_GET_CRL: i32 = 3;
const X509_V_ERR_CERT_SIGNATURE_FAILURE: i32 = 7;
const X509_V_ERR_CRL_SIGNATURE_FAILURE: i32 = 8;
const X509_V_ERR_CERT_NOT_YET_VALID: i32 = 9;
const X509_V_ERR_CERT_HAS_EXPIRED: i32 = 10;
const X509_V_ERR_CRL_NOT_YET_VALID: i32 = 11;
const X509_V_ERR_CRL_HAS_EXPIRED: i32 = 12;
const X509_V_ERR_DEPTH_ZERO_SELF_SIGNED_CERT: i32 = 18;
const X509_V_ERR_SELF_SIGNED_CERT_IN_CHAIN: i32 = 19;
const X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY: i32 = 20;
const X509_V_ERR_CERT_REVOKED: i32 = 23;
const X509_V_ERR_PATH_LENGTH_EXCEEDED: i32 = 25;
const X509_V_ERR_INVALID_PURPOSE: i32 = 26;
const X509_V_ERR_UNHANDLED_CRITICAL_EXTENSION: i32 = 34;
const X509_V_ERR_KEYUSAGE_NO_CRL_SIGN: i32 = 35;
const X509_V_ERR_UNHANDLED_CRITICAL_CRL_EXTENSION: i32 = 36;
const X509_V_ERR_DIFFERENT_CRL_SCOPE: i32 = 44;
const X509_V_ERR_PERMITTED_VIOLATION: i32 = 47;
const X509_V_ERR_EXCLUDED_VIOLATION: i32 = 48;
const X509_V_ERR_UNSUPPORTED_NAME_SYNTAX: i32 = 53;
const X509_V_ERR_INVALID_CA: i32 = 79;
const X509_V_ERR_MISSING_AUTHORITY_KEY_IDENTIFIER: i32 = 85;

/// `cn2dnsid`: whether a common name looks like a host name, for which DNS name
/// constraints hold. A name with a single label does not.
fn is_dns_id(name: &[u8]) -> bool {
    let mut is_dns_name = false;
    for (i, &c) in name.iter().enumerate() {
        if c.is_ascii_alphanumeric() || c == b'_' {
            continue;
        }
        if i == 0 || i + 1 == name.len() {
            return false;
        }
        match c {
            b'-' => {}
            b'.' if name[i + 1] != b'.' && name[i - 1] != b'-' && name[i + 1] != b'-' => {
                is_dns_name = true;
            }
            _ => return false,
        }
    }
    is_dns_name
}

/// `nc_dns`: zero or more labels can be added on the left of the base.
fn nc_dns(name: &[u8], base: &[u8]) -> bool {
    if base.is_empty() {
        return true;
    }
    let Some(start) = name.len().checked_sub(base.len()) else {
        return false;
    };
    (start == 0 || base[0] == b'.' || name[start - 1] == b'.')
        && name[start..].eq_ignore_ascii_case(base)
}

/// `NAME_CONSTRAINTS_check_CN` for every issuer in `path`, which starts with
/// the end entity. WebPKI applies the constraints to the subjectAltName alone.
fn check_common_name_constraints(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    path: &[x509_parser::certificate::X509Certificate<'_>],
) -> Result<(), rustls::Error> {
    use x509_parser::extensions::GeneralName;
    let bad_encoding = || rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding);
    for issuer in path.iter().skip(1) {
        let Some(constraints) = issuer.name_constraints().map_err(|_| bad_encoding())? else {
            continue;
        };
        for attribute in certificate.subject().iter_common_name() {
            let name = asn1_string_to_utf8(attribute.attr_value()).ok_or_else(bad_encoding)?;
            let name = name.trim_end_matches('\0');
            if name.contains('\0') {
                return Err(verify_code_error(X509_V_ERR_UNSUPPORTED_NAME_SYNTAX));
            }
            if !is_dns_id(name.as_bytes()) {
                continue;
            }
            let mut bases = constraints
                .value
                .permitted_subtrees
                .iter()
                .flatten()
                .filter_map(|subtree| match subtree.base {
                    GeneralName::DNSName(base) => Some(base),
                    _ => None,
                })
                .peekable();
            if bases.peek().is_some() && !bases.any(|base| nc_dns(name.as_bytes(), base.as_bytes()))
            {
                return Err(verify_code_error(X509_V_ERR_PERMITTED_VIOLATION));
            }
            if constraints
                .value
                .excluded_subtrees
                .iter()
                .flatten()
                .any(|subtree| {
                    matches!(subtree.base, GeneralName::DNSName(base) if nc_dns(name.as_bytes(), base.as_bytes()))
                })
            {
                return Err(verify_code_error(X509_V_ERR_EXCLUDED_VIOLATION));
            }
        }
    }
    Ok(())
}

impl ChainVerifier {
    fn verify(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: Option<&rustls::pki_types::ServerName<'_>>,
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<(), rustls::Error> {
        use rustls::CertificateError;
        use rustls::pki_types::ServerName;
        let bad_encoding = || rustls::Error::InvalidCertificate(CertificateError::BadEncoding);
        // `verify_chain`: the chain is built first. Its extensions, the name,
        // the revocation, and then the signatures and the validity period are
        // checked in this order.
        let path = self
            .chain_builder
            .trusted_path(end_entity, intermediates, now)?;
        self.chain_builder.check_extensions(&path)?;
        // WebPKI searches a path of its own. It gets the certificates of this one
        // alone, so that it cannot accept another.
        let intermediates: Vec<_> = path[1..]
            .iter()
            .map(|certificate| certificate.as_raw())
            .filter(|der| !self.chain_builder.is_trusted(der))
            .map(CertificateDer::from)
            .collect();
        // It rejects some end entity certificates that are trusted themselves.
        let verified = if path.len() == 1 {
            Ok(())
        } else {
            self.verify_webpki(end_entity, &intermediates, ocsp_response, now)
        };
        if !matches!(
            &verified,
            Ok(_)
                | Err(rustls::Error::InvalidCertificate(
                    CertificateError::Expired
                        | CertificateError::ExpiredContext { .. }
                        | CertificateError::NotValidYet
                        | CertificateError::NotValidYetContext { .. }
                        | CertificateError::BadSignature
                ))
        ) {
            return verified;
        }
        let (_, certificate) =
            x509_parser::parse_x509_certificate(end_entity.as_ref()).map_err(|_| bad_encoding())?;
        if self.check_hostname
            && let Some(server_name) = server_name
        {
            let valid = match server_name {
                ServerName::DnsName(name) => {
                    check_host(&certificate, name.as_ref(), self.host_flags)
                }
                ServerName::IpAddress(address) => match std::net::IpAddr::from(*address) {
                    std::net::IpAddr::V4(address) => check_ip(&certificate, &address.octets()),
                    std::net::IpAddr::V6(address) => check_ip(&certificate, &address.octets()),
                },
                _ => false,
            };
            if !valid {
                return Err(rustls::Error::InvalidCertificate(
                    CertificateError::NotValidForNameContext {
                        expected: server_name.to_owned(),
                        presented: Vec::new(),
                    },
                ));
            }
        }
        self.chain_builder.check_revocation(&path, now)?;
        self.chain_builder.internal_verify(&path, now)?;
        verified?;
        // `check_name_constraints` is the last check.
        let has_dns_san = certificate
            .subject_alternative_name()
            .map_err(|_| bad_encoding())?
            .is_some_and(|san| san.value.general_names.iter().any(is_dns_san));
        if self.host_flags & X509_CHECK_FLAG_NEVER_CHECK_SUBJECT == 0
            && (self.host_flags & X509_CHECK_FLAG_ALWAYS_CHECK_SUBJECT != 0 || !has_dns_san)
            && certificate.subject().iter_common_name().next().is_some()
        {
            check_common_name_constraints(&certificate, &path)?;
        }
        *self.chain_builder.verified_path.lock() = path
            .iter()
            .map(|certificate| certificate.as_raw().to_vec())
            .collect();
        Ok(())
    }

    fn verify_webpki(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<(), rustls::Error> {
        use rustls::CertificateError;
        match &self.webpki {
            WebPkiVerifier::NoTrustAnchors => Err(rustls::Error::InvalidCertificate(
                CertificateError::UnknownIssuer,
            )),
            WebPkiVerifier::Client(verifier) => verifier
                .verify_client_cert(end_entity, intermediates, now)
                .map(drop),
            WebPkiVerifier::Server(verifier) => {
                // The final check of WebPKI is for the name of the server. It
                // looks at the subjectAltName alone and has no host flags, so
                // it gets an unrelated name and its answer is not used.
                let unrelated_name = rustls::pki_types::ServerName::try_from("pyre.invalid")
                    .expect("the fixed chain verifier name is valid");
                match verifier.verify_server_cert(
                    end_entity,
                    intermediates,
                    &unrelated_name,
                    ocsp_response,
                    now,
                ) {
                    Err(rustls::Error::InvalidCertificate(
                        CertificateError::NotValidForName
                        | CertificateError::NotValidForNameContext { .. },
                    )) => Ok(()),
                    verified => verified.map(drop),
                }
            }
        }
    }
}

impl rustls::client::danger::ServerCertVerifier for ChainVerifier {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &rustls::pki_types::ServerName<'_>,
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        self.verify(
            end_entity,
            intermediates,
            Some(server_name),
            ocsp_response,
            now,
        )?;
        Ok(rustls::client::danger::ServerCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        verify_tls12_signature(message, cert, signature, &self.chain_builder.supported)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        verify_tls13_signature(message, cert, signature, &self.chain_builder.supported)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        self.chain_builder.supported.supported_schemes()
    }
}

impl rustls::server::danger::ClientCertVerifier for ChainVerifier {
    fn client_auth_mandatory(&self) -> bool {
        self.client_auth_mandatory
    }

    /// Only `SSL_CTX_set_client_CA_list` names authorities to the client, and
    /// nothing here calls it.
    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        &[]
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        self.verify(end_entity, intermediates, None, &[], now)?;
        Ok(rustls::server::danger::ClientCertVerified::assertion())
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::client::danger::ServerCertVerifier::verify_tls12_signature(
            self, message, cert, signature,
        )
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        rustls::client::danger::ServerCertVerifier::verify_tls13_signature(
            self, message, cert, signature,
        )
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        rustls::client::danger::ServerCertVerifier::supported_verify_schemes(self)
    }
}

fn is_capath_hash_name(name: &std::ffi::OsStr) -> bool {
    let Some(name) = name.to_str() else {
        return false;
    };
    let Some((hash, suffix)) = name.split_once('.') else {
        return false;
    };
    hash.len() == 8
        && hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        && !suffix.is_empty()
        && suffix.bytes().all(|byte| byte.is_ascii_digit())
}

fn capath_stamps(context: &Context) -> Vec<CapathStamp> {
    context
        .capaths
        .iter()
        .map(|directory| {
            let modified = std::fs::metadata(directory)
                .and_then(|metadata| metadata.modified())
                .ok();
            (directory.clone(), modified)
        })
        .collect()
}

fn read_capath_certificates(context: &Context) -> Vec<Vec<u8>> {
    let mut paths = Vec::new();
    for directory in &context.capaths {
        let Ok(entries) = std::fs::read_dir(directory) else {
            continue;
        };
        for entry in entries.flatten() {
            if is_capath_hash_name(&entry.file_name()) {
                paths.push(entry.path());
            }
        }
    }
    paths.sort();

    let mut result: Vec<Vec<u8>> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for path in paths {
        let Ok(data) = std::fs::read(path) else {
            continue;
        };
        let Ok(certificates) = read_pem_certificates(&data) else {
            continue;
        };
        for certificate in certificates {
            let der = certificate.as_ref().to_vec();
            if seen.insert(der.clone()) {
                result.push(der);
            }
        }
    }
    result
}

/// Materialize every certificate reachable through the context's hashed CA
/// directories, reusing the previous scan while the directories are unchanged.
fn capath_certificates(context: &Context) -> Arc<Vec<Vec<u8>>> {
    if context.capaths.is_empty() {
        return Arc::new(Vec::new());
    }
    let stamps = capath_stamps(context);
    let mut cache = context.capath_cache.lock();
    if let Some((cached_stamps, certificates)) = cache.as_ref()
        && cached_stamps == &stamps
    {
        return certificates.clone();
    }
    let certificates = Arc::new(read_capath_certificates(context));
    *cache = Some((stamps, certificates.clone()));
    certificates
}

/// The provider restricted to the ciphers and groups of the context. A suite of
/// a version that is not enabled is not offered, as `ssl_cipher_disabled` has it.
fn provider_for_context(
    context: &Context,
    versions: &[&'static rustls::SupportedProtocolVersion],
) -> Arc<rustls::crypto::CryptoProvider> {
    let mut provider = rustls::crypto::CryptoProvider::get_default()
        .expect("the _ssl provider is installed")
        .as_ref()
        .clone();
    let suites = context.tls13_cipher_suites.iter();
    provider.cipher_suites = suites
        .chain(&context.cipher_suites)
        .filter(|suite| versions.contains(&suite.version()))
        .copied()
        .collect();
    if let Some(groups) = &context.kx_groups {
        provider.kx_groups = groups.clone();
    }
    Arc::new(provider)
}

#[derive(Debug)]
struct RestrictedSigningKey {
    inner: Arc<dyn rustls::sign::SigningKey>,
    schemes: Vec<rustls::SignatureScheme>,
}

impl rustls::sign::SigningKey for RestrictedSigningKey {
    fn choose_scheme(
        &self,
        offered: &[rustls::SignatureScheme],
    ) -> Option<Box<dyn rustls::sign::Signer>> {
        let filtered: Vec<_> = offered
            .iter()
            .copied()
            .filter(|scheme| self.schemes.contains(scheme))
            .collect();
        self.inner.choose_scheme(&filtered)
    }

    fn public_key(&self) -> Option<rustls::pki_types::SubjectPublicKeyInfoDer<'_>> {
        self.inner.public_key()
    }

    fn algorithm(&self) -> rustls::SignatureAlgorithm {
        self.inner.algorithm()
    }
}

fn scheme_allowed(
    schemes: &[rustls::SignatureScheme],
    signature: &rustls::DigitallySignedStruct,
) -> bool {
    schemes.contains(&signature.scheme)
}

/// The configured schemes the verifier supports, in the configured order.
fn restrict_verify_schemes(
    schemes: &[rustls::SignatureScheme],
    supported: Vec<rustls::SignatureScheme>,
) -> Vec<rustls::SignatureScheme> {
    schemes
        .iter()
        .copied()
        .filter(|scheme| supported.contains(scheme))
        .collect()
}

#[derive(Debug)]
struct RestrictedVerifySchemes {
    inner: Arc<dyn rustls::client::danger::ServerCertVerifier>,
    schemes: Vec<rustls::SignatureScheme>,
}

impl rustls::client::danger::ServerCertVerifier for RestrictedVerifySchemes {
    fn verify_server_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        server_name: &rustls::pki_types::ServerName<'_>,
        ocsp_response: &[u8],
        now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::client::danger::ServerCertVerified, rustls::Error> {
        self.inner
            .verify_server_cert(end_entity, intermediates, server_name, ocsp_response, now)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        if !scheme_allowed(&self.schemes, signature) {
            return Err(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme.into());
        }
        self.inner.verify_tls12_signature(message, cert, signature)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        if !scheme_allowed(&self.schemes, signature) {
            return Err(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme.into());
        }
        self.inner.verify_tls13_signature(message, cert, signature)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        restrict_verify_schemes(&self.schemes, self.inner.supported_verify_schemes())
    }

    fn requires_raw_public_keys(&self) -> bool {
        self.inner.requires_raw_public_keys()
    }

    fn root_hint_subjects(&self) -> Option<&[rustls::DistinguishedName]> {
        self.inner.root_hint_subjects()
    }
}

fn restrict_server_verifier(
    verifier: Arc<dyn rustls::client::danger::ServerCertVerifier>,
    schemes: Option<&[rustls::SignatureScheme]>,
) -> Arc<dyn rustls::client::danger::ServerCertVerifier> {
    match schemes {
        Some(schemes) => Arc::new(RestrictedVerifySchemes {
            inner: verifier,
            schemes: schemes.to_vec(),
        }),
        None => verifier,
    }
}

#[derive(Debug)]
struct RestrictedClientVerifySchemes {
    inner: Arc<dyn rustls::server::danger::ClientCertVerifier>,
    schemes: Vec<rustls::SignatureScheme>,
}

impl rustls::server::danger::ClientCertVerifier for RestrictedClientVerifySchemes {
    fn offer_client_auth(&self) -> bool {
        self.inner.offer_client_auth()
    }

    fn client_auth_mandatory(&self) -> bool {
        self.inner.client_auth_mandatory()
    }

    fn root_hint_subjects(&self) -> &[rustls::DistinguishedName] {
        self.inner.root_hint_subjects()
    }

    fn verify_client_cert(
        &self,
        end_entity: &CertificateDer<'_>,
        intermediates: &[CertificateDer<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Result<rustls::server::danger::ClientCertVerified, rustls::Error> {
        self.inner
            .verify_client_cert(end_entity, intermediates, now)
    }

    fn verify_tls12_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        if !scheme_allowed(&self.schemes, signature) {
            return Err(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme.into());
        }
        self.inner.verify_tls12_signature(message, cert, signature)
    }

    fn verify_tls13_signature(
        &self,
        message: &[u8],
        cert: &CertificateDer<'_>,
        signature: &rustls::DigitallySignedStruct,
    ) -> Result<rustls::client::danger::HandshakeSignatureValid, rustls::Error> {
        if !scheme_allowed(&self.schemes, signature) {
            return Err(rustls::PeerMisbehaved::SignedHandshakeWithUnadvertisedSigScheme.into());
        }
        self.inner.verify_tls13_signature(message, cert, signature)
    }

    fn supported_verify_schemes(&self) -> Vec<rustls::SignatureScheme> {
        restrict_verify_schemes(&self.schemes, self.inner.supported_verify_schemes())
    }

    fn requires_raw_public_keys(&self) -> bool {
        self.inner.requires_raw_public_keys()
    }
}

fn restrict_client_verifier(
    verifier: Arc<dyn rustls::server::danger::ClientCertVerifier>,
    schemes: Option<&[rustls::SignatureScheme]>,
) -> Arc<dyn rustls::server::danger::ClientCertVerifier> {
    match schemes {
        Some(schemes) => Arc::new(RestrictedClientVerifySchemes {
            inner: verifier,
            schemes: schemes.to_vec(),
        }),
        None => verifier,
    }
}

fn restrict_certified_keys(
    keys: Vec<Arc<CertifiedKey>>,
    schemes: Option<&[rustls::SignatureScheme]>,
) -> Vec<Arc<CertifiedKey>> {
    let Some(schemes) = schemes else {
        return keys;
    };
    keys.into_iter()
        .map(|key| {
            let mut wrapped = CertifiedKey::new(
                key.cert.clone(),
                Arc::new(RestrictedSigningKey {
                    inner: key.key.clone(),
                    schemes: schemes.to_vec(),
                }),
            );
            wrapped.ocsp = key.ocsp.clone();
            Arc::new(wrapped)
        })
        .collect()
}

#[derive(Debug)]
struct MultiCertResolver {
    keys: Vec<Arc<CertifiedKey>>,
}

impl MultiCertResolver {
    fn choose(&self, schemes: &[rustls::SignatureScheme]) -> Option<Arc<CertifiedKey>> {
        self.keys
            .iter()
            .find(|key| key.key.choose_scheme(schemes).is_some())
            .cloned()
    }
}

impl rustls::server::ResolvesServerCert for MultiCertResolver {
    fn resolve(&self, client_hello: rustls::server::ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        self.choose(client_hello.signature_schemes())
    }
}

impl rustls::client::ResolvesClientCert for MultiCertResolver {
    fn resolve(
        &self,
        _root_hint_subjects: &[&[u8]],
        signature_schemes: &[rustls::SignatureScheme],
    ) -> Option<Arc<CertifiedKey>> {
        self.choose(signature_schemes)
    }

    fn has_certs(&self) -> bool {
        !self.keys.is_empty()
    }
}

/// Per-connection rustls store. CPython only resumes a client connection when
/// an SSLSession is supplied explicitly, so unlike rustls' default config this
/// cache is not shared implicitly by every connection from one context.
#[derive(Debug)]
struct CapturingClientSessionStore {
    inner: rustls::client::ClientSessionMemoryCache,
    public_id: Mutex<Option<Vec<u8>>>,
    creation_time: Mutex<Option<u64>>,
    server_name: rustls::pki_types::ServerName<'static>,
}

impl CapturingClientSessionStore {
    fn new(server_name: rustls::pki_types::ServerName<'static>) -> Self {
        Self {
            // RustPython CapturingClientSessionStore.new uses this size.
            // rustls 0.23's LimitedCache.get_or_insert_default_and_edit
            // reserves an insertion slot: new(8) rounds down to one server
            // and immediately evicts its sole entry, including its tickets.
            inner: rustls::client::ClientSessionMemoryCache::new(SESSION_CACHE_SIZE),
            public_id: Mutex::new(None),
            creation_time: Mutex::new(None),
            server_name,
        }
    }

    // RustPython host_env ssl/session.rs CapturingClientSessionStore.transfer_session:
    // TLS 1.2 values can be cloned, but a TLS 1.3 ticket must be taken from
    // the real backend cache and moved, never duplicated into another cache.
    fn transfer_session(
        &self,
        target: &Self,
        server_name: &rustls::pki_types::ServerName<'static>,
        kind: ClientSessionKind,
    ) {
        if let Some(group) = self.kx_hint(server_name) {
            target.set_kx_hint(server_name.clone(), group);
        }
        match kind {
            ClientSessionKind::Tls12 => {
                if let Some(value) = self.tls12_session(server_name) {
                    target.set_tls12_session(server_name.clone(), value);
                }
            }
            ClientSessionKind::Tls13 => {
                if let Some(ticket) = self.take_tls13_ticket(server_name) {
                    target.insert_tls13_ticket(server_name.clone(), ticket);
                }
            }
        }
    }

    fn ensure_metadata(&self) {
        let mut id = self.public_id.lock();
        if id.is_none() {
            let mut bytes = vec![0u8; 32];
            let provider = rustls::crypto::CryptoProvider::get_default()
                .expect("the _ssl provider is installed");
            if provider.secure_random.fill(&mut bytes).is_ok() {
                *id = Some(bytes);
            }
        }
        drop(id);
        let mut created = self.creation_time.lock();
        if created.is_none() {
            *created = Some(
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_secs(),
            );
        }
    }

    fn snapshot(
        self: &Arc<Self>,
        context_identity: usize,
        policy_identity: Arc<()>,
        config: Arc<rustls::ClientConfig>,
        verified_chain_builder: Arc<VerifiedChainBuilder>,
        kind: ClientSessionKind,
    ) -> Option<NativeSession> {
        if kind == ClientSessionKind::Tls12 {
            self.tls12_session(&self.server_name)?;
            self.ensure_metadata();
        }
        // PyPy _stdssl.SSLSession.__new__ returns SSL_get1_session even for
        // TLS 1.3 before NewSessionTicket. RustPython's
        // create_session_after_handshake likewise owns the config and store
        // independently of whether a resumption value has arrived yet.
        // No-ticket snapshots have an empty id and no ticket lifetime hint.
        let id = match kind {
            ClientSessionKind::Tls12 => self.public_id.lock().clone()?,
            ClientSessionKind::Tls13 => self.public_id.lock().clone().unwrap_or_default(),
        };
        let creation_time = *self.creation_time.lock().get_or_insert_with(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs()
        });
        Some(NativeSession {
            context_identity,
            policy_identity,
            config,
            verified_chain_builder,
            server_name: self.server_name.clone(),
            session_store: self.clone(),
            kind,
            has_ticket: !id.is_empty(),
            id,
            creation_time,
            // rustls does not publish ticket bytes/epoch/lifetime. Keep the
            // existing TLS 1.2 metadata convention and use RustPython's
            // SessionData lifetime for TLS 1.3. These are public metadata,
            // never substitute cryptographic resumption values.
            timeout: if kind == ClientSessionKind::Tls12 {
                43_200
            } else {
                7200
            },
        })
    }
}

impl rustls::client::ClientSessionStore for CapturingClientSessionStore {
    fn set_kx_hint(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        group: rustls::NamedGroup,
    ) {
        self.inner.set_kx_hint(server_name, group);
    }

    fn kx_hint(
        &self,
        server_name: &rustls::pki_types::ServerName<'_>,
    ) -> Option<rustls::NamedGroup> {
        self.inner.kx_hint(server_name)
    }

    fn set_tls12_session(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        value: rustls::client::Tls12ClientSessionValue,
    ) {
        self.inner.set_tls12_session(server_name, value);
        self.ensure_metadata();
    }

    fn tls12_session(
        &self,
        server_name: &rustls::pki_types::ServerName<'_>,
    ) -> Option<rustls::client::Tls12ClientSessionValue> {
        self.inner.tls12_session(server_name)
    }

    fn remove_tls12_session(&self, server_name: &rustls::pki_types::ServerName<'static>) {
        self.inner.remove_tls12_session(server_name);
    }

    fn insert_tls13_ticket(
        &self,
        server_name: rustls::pki_types::ServerName<'static>,
        value: rustls::client::Tls13ClientSessionValue,
    ) {
        self.inner.insert_tls13_ticket(server_name, value);
        self.ensure_metadata();
    }

    fn take_tls13_ticket(
        &self,
        server_name: &rustls::pki_types::ServerName<'static>,
    ) -> Option<rustls::client::Tls13ClientSessionValue> {
        self.inner.take_tls13_ticket(server_name)
    }
}

#[derive(Clone)]
pub struct NativeSession {
    context_identity: usize,
    policy_identity: Arc<()>,
    config: Arc<rustls::ClientConfig>,
    verified_chain_builder: Arc<VerifiedChainBuilder>,
    server_name: rustls::pki_types::ServerName<'static>,
    session_store: Arc<CapturingClientSessionStore>,
    kind: ClientSessionKind,
    has_ticket: bool,
    id: Vec<u8>,
    creation_time: u64,
    timeout: u64,
}

#[inline(never)]
pub unsafe fn session_clone(session: *const NativeSession) -> *mut NativeSession {
    if session.is_null() {
        return std::ptr::null_mut();
    }
    let session = unsafe { &*session };
    Box::into_raw(Box::new(session.clone()))
}

#[inline(never)]
pub unsafe fn session_free(session: *mut NativeSession) {
    if !session.is_null() {
        unsafe { drop(Box::from_raw(session)) };
    }
}

#[inline(never)]
pub unsafe fn session_context_identity(session: *const NativeSession) -> usize {
    unsafe { (&*session).context_identity }
}

#[inline(never)]
pub unsafe fn session_id(session: *const NativeSession) -> Vec<u8> {
    unsafe { (&*session).id.clone() }
}

#[inline(never)]
pub unsafe fn session_creation_time(session: *const NativeSession) -> u64 {
    unsafe { (&*session).creation_time }
}

#[inline(never)]
pub unsafe fn session_timeout(session: *const NativeSession) -> u64 {
    unsafe { (&*session).timeout }
}

#[inline(never)]
pub unsafe fn session_has_ticket(session: *const NativeSession) -> bool {
    unsafe { (&*session).has_ticket }
}

#[inline(never)]
pub unsafe fn session_ticket_lifetime_hint(session: *const NativeSession) -> u64 {
    let session = unsafe { &*session };
    if session.has_ticket {
        session.timeout
    } else {
        0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CertificatePurpose {
    Unverified,
    ServerAuth,
    ClientAuth,
}

/// Immutable verification inputs owned by one TLS connection.
///
/// PyPy obtains the chain from the live `SSL` object with
/// `SSL_get0_verified_chain`. rustls does not retain it, so after a successful
/// full handshake [`Self::verified_chain`] searches it again with the same
/// roots and peer certificates.
#[derive(Debug)]
struct VerifiedChainBuilder {
    purpose: CertificatePurpose,
    roots: Arc<rustls::RootCertStore>,
    root_der: Vec<Vec<u8>>,
    deferred_roots: Vec<Vec<u8>>,
    crls: Vec<CertificateRevocationListDer<'static>>,
    crl_scope: CrlScope,
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
    verify_flags: i32,
    /// Held while a connection processes records that this verifier may have to
    /// judge. rustls resumes a session only with the verifier it was made with,
    /// so the connections of that session share one.
    verification: Mutex<()>,
    /// `X509_STORE_CTX.error` of the certificate that the holder of
    /// `verification` rejected, or 0. rustls has one error for several codes
    /// and derives the alert from it.
    verify_result: AtomicI32,
    /// `X509_STORE_CTX.chain` of the certificate that the holder of
    /// `verification` accepted.
    verified_path: Mutex<Vec<Vec<u8>>>,
}

/// The name without its `SEQUENCE` header, as a trust anchor keeps it.
fn name_value<'a>(name: &x509_parser::x509::X509Name<'a>) -> &'a [u8] {
    x509_parser::asn1_rs::Any::from_der(name.as_raw()).map_or(&[], |(_, any)| any.data)
}

fn authority_key_identifier<'a>(
    extensions: &'a [x509_parser::extensions::X509Extension<'_>],
) -> Option<&'a x509_parser::extensions::AuthorityKeyIdentifier<'a>> {
    extensions
        .iter()
        .find_map(|extension| match extension.parsed_extension() {
            x509_parser::extensions::ParsedExtension::AuthorityKeyIdentifier(identifier) => {
                Some(identifier)
            }
            _ => None,
        })
}

/// `X509_check_issued`, without the key usage.
fn is_issued_by(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    issuer: &x509_parser::certificate::X509Certificate<'_>,
) -> bool {
    certificate.issuer().as_raw() == issuer.subject().as_raw()
        && has_authority_key(certificate.extensions(), issuer)
}

/// `X509_check_akid`: whether the authority key identifier in `extensions`, if
/// there is one, is about `issuer`.
fn has_authority_key(
    extensions: &[x509_parser::extensions::X509Extension<'_>],
    issuer: &x509_parser::certificate::X509Certificate<'_>,
) -> bool {
    let Some(identifier) = authority_key_identifier(extensions) else {
        return true;
    };
    let issuer_key =
        issuer
            .extensions()
            .iter()
            .find_map(|extension| match extension.parsed_extension() {
                x509_parser::extensions::ParsedExtension::SubjectKeyIdentifier(key) => Some(key),
                _ => None,
            });
    if let (Some(key), Some(issuer_key)) = (&identifier.key_identifier, issuer_key)
        && key.0 != issuer_key.0
    {
        return false;
    }
    if identifier
        .authority_cert_serial
        .is_some_and(|serial| serial != issuer.raw_serial())
    {
        return false;
    }
    let name = identifier
        .authority_cert_issuer
        .iter()
        .flatten()
        .find_map(|name| match name {
            x509_parser::extensions::GeneralName::DirectoryName(name) => Some(name),
            _ => None,
        });
    name.is_none_or(|name| name.as_raw() == issuer.issuer().as_raw())
}

/// The arcs of the extensions that `X509_supported_extension` knows.
const SUPPORTED_EXTENSIONS: [&[u64]; 15] = [
    &[2, 16, 840, 1, 113730, 1, 1],
    &[2, 5, 29, 15],
    &[2, 5, 29, 17],
    &[2, 5, 29, 19],
    &[2, 5, 29, 32],
    &[2, 5, 29, 31],
    &[2, 5, 29, 37],
    &[1, 3, 6, 1, 5, 5, 7, 1, 7],
    &[1, 3, 6, 1, 5, 5, 7, 1, 8],
    &[1, 3, 6, 1, 5, 5, 7, 48, 1, 5],
    &[2, 5, 29, 36],
    &[1, 3, 6, 1, 5, 5, 7, 1, 14],
    &[2, 5, 29, 30],
    &[2, 5, 29, 33],
    &[2, 5, 29, 54],
];

/// Whether `extensions` has a critical one that `known` does not name.
fn has_other_critical_extension(
    extensions: &[x509_parser::extensions::X509Extension<'_>],
    known: &[&[u64]],
) -> bool {
    extensions.iter().any(|extension| {
        extension.critical
            && !known.iter().any(|arcs| {
                extension
                    .oid
                    .iter()
                    .is_some_and(|oid| oid.eq(arcs.iter().copied()))
            })
    })
}

/// `EXFLAG_CRITICAL` of a certificate.
fn has_unhandled_critical_extension(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
) -> bool {
    has_other_critical_extension(certificate.extensions(), &SUPPORTED_EXTENSIONS)
}

fn key_usage<'a>(
    certificate: &'a x509_parser::certificate::X509Certificate<'_>,
) -> Option<&'a x509_parser::extensions::KeyUsage> {
    certificate
        .extensions()
        .iter()
        .find_map(|extension| match extension.parsed_extension() {
            x509_parser::extensions::ParsedExtension::KeyUsage(usage) => Some(usage),
            _ => None,
        })
}

/// `check_ca`: 0 for a certificate that is not the one of a CA, 1 when the basic
/// constraints say that it is.
fn check_ca(certificate: &x509_parser::certificate::X509Certificate<'_>) -> i32 {
    let usage = key_usage(certificate);
    if usage.is_some_and(|usage| !usage.key_cert_sign()) {
        return 0;
    }
    match certificate.basic_constraints() {
        Ok(Some(constraints)) => return i32::from(constraints.value.ca),
        Ok(None) => {}
        Err(_) => return 0,
    }
    if certificate.version() == x509_parser::x509::X509Version::V1 && is_self_signed(certificate) {
        3
    } else if usage.is_some() {
        4
    } else if netscape_type(certificate)
        .is_some_and(|kind| kind.ssl_ca() || kind.smime_ca() || kind.object_signing_ca())
    {
        5
    } else {
        0
    }
}

fn netscape_type<'a>(
    certificate: &'a x509_parser::certificate::X509Certificate<'_>,
) -> Option<&'a x509_parser::extensions::NSCertType> {
    certificate
        .extensions()
        .iter()
        .find_map(|extension| match extension.parsed_extension() {
            x509_parser::extensions::ParsedExtension::NSCertType(kind) => Some(kind),
            _ => None,
        })
}

/// `check_purpose_ssl_client` and `check_purpose_ssl_server`.
fn has_purpose(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    purpose: CertificatePurpose,
    require_ca: bool,
) -> bool {
    let server = match purpose {
        CertificatePurpose::ServerAuth => true,
        CertificatePurpose::ClientAuth => false,
        CertificatePurpose::Unverified => return true,
    };
    let Ok(extended) = certificate.extended_key_usage() else {
        return false;
    };
    if extended.is_some_and(|usage| {
        !if server {
            usage.value.server_auth
        } else {
            usage.value.client_auth
        }
    }) {
        return false;
    }
    let netscape = netscape_type(certificate);
    if require_ca {
        return match check_ca(certificate) {
            0 => false,
            5 => netscape.is_some_and(|kind| kind.ssl_ca()),
            _ => true,
        };
    }
    key_usage(certificate).is_none_or(|usage| {
        usage.digital_signature() || usage.key_agreement() || server && usage.key_encipherment()
    }) && netscape.is_none_or(|kind| {
        if server {
            kind.ssl_server()
        } else {
            kind.ssl_client()
        }
    })
}

/// `check_crl_time`.
fn crl_time(
    crl: &x509_parser::revocation_list::CertificateRevocationList<'_>,
    now: i64,
) -> Result<(), i32> {
    if crl.last_update().timestamp() > now {
        return Err(X509_V_ERR_CRL_NOT_YET_VALID);
    }
    if crl
        .next_update()
        .is_some_and(|time| time.timestamp() <= now)
    {
        return Err(X509_V_ERR_CRL_HAS_EXPIRED);
    }
    Ok(())
}

const CRL_SCORE_NOCRITICAL: u32 = 0x100;
const CRL_SCORE_SCOPE: u32 = 0x080;
const CRL_SCORE_TIME: u32 = 0x040;
const CRL_SCORE_ISSUER_NAME: u32 = 0x020;
const CRL_SCORE_ISSUER_CERT: u32 = 0x018;
const CRL_SCORE_SAME_PATH: u32 = 0x008;
const CRL_SCORE_AKID: u32 = 0x004;

/// How well a CRL suits a certificate.
struct CrlScore {
    score: u32,
    /// The place in the path of the certificate that issued the CRL.
    issuer: usize,
    /// `CRLDP_ALL_REASONS`.
    all_reasons: bool,
}

impl CrlScore {
    /// `get_crl_score`, without `X509_V_FLAG_EXTENDED_CRL_SUPPORT`. `None` for a
    /// CRL that is not about the certificate at `index` of `path`.
    fn new(
        crl: &x509_parser::revocation_list::CertificateRevocationList<'_>,
        path: &[x509_parser::certificate::X509Certificate<'_>],
        index: usize,
        now: i64,
    ) -> Option<Self> {
        use x509_parser::extensions::{DistributionPointName, GeneralName, ParsedExtension};
        /// `issuingDistributionPoint`, `authorityKeyIdentifier` and
        /// `deltaCRLIndicator`.
        const HANDLED: [&[u64]; 3] = [&[2, 5, 29, 28], &[2, 5, 29, 35], &[2, 5, 29, 27]];
        /// `certificateIssuer`.
        const HANDLED_IN_ENTRY: [&[u64]; 1] = [&[2, 5, 29, 29]];
        let certificate = &path[index];
        let distribution = match crl
            .extensions()
            .iter()
            .find(|extension| {
                extension
                    .oid
                    .iter()
                    .is_some_and(|oid| oid.eq(HANDLED[0].iter().copied()))
            })
            .map(|extension| extension.parsed_extension())
        {
            None => None,
            Some(ParsedExtension::IssuingDistributionPoint(point)) => Some(point),
            Some(_) => return None,
        };
        if distribution.is_some_and(|point| {
            let restrictions = [
                point.only_contains_user_certs,
                point.only_contains_ca_certs,
                point.only_contains_attribute_certs,
            ];
            point.indirect_crl
                || point.only_some_reasons.is_some()
                || restrictions.into_iter().filter(|only| *only).count() > 1
        }) || crl.issuer().as_raw() != certificate.issuer().as_raw()
        {
            return None;
        }
        let mut score = CRL_SCORE_ISSUER_NAME;
        if !has_other_critical_extension(crl.extensions(), &HANDLED)
            && !crl
                .iter_revoked_certificates()
                .any(|entry| has_other_critical_extension(entry.extensions(), &HANDLED_IN_ENTRY))
        {
            score |= CRL_SCORE_NOCRITICAL;
        }
        if crl_time(crl, now).is_ok() {
            score |= CRL_SCORE_TIME;
        }
        // `crl_akid_check`.
        let next = (index + 1).min(path.len() - 1);
        let issuer = if has_authority_key(crl.extensions(), &path[next]) {
            score |= CRL_SCORE_AKID | CRL_SCORE_ISSUER_CERT;
            next
        } else {
            score |= CRL_SCORE_AKID | CRL_SCORE_SAME_PATH;
            (next + 1..path.len()).find(|&place| {
                path[place].subject().as_raw() == crl.issuer().as_raw()
                    && has_authority_key(crl.extensions(), &path[place])
            })?
        };
        // `crl_crldp_check`.
        let mut all_reasons = true;
        let only_other_certificates = distribution.is_some_and(|point| {
            point.only_contains_attribute_certs
                || if certificate.is_ca() {
                    point.only_contains_user_certs
                } else {
                    point.only_contains_ca_certs
                }
        });
        if !only_other_certificates {
            let crl_name = distribution.and_then(|point| point.distribution_point.as_ref());
            let point = certificate
                .extensions()
                .iter()
                .find_map(|extension| match extension.parsed_extension() {
                    ParsedExtension::CRLDistributionPoints(points) => Some(points),
                    _ => None,
                })
                .into_iter()
                .flat_map(|points| points.iter())
                .find(|point| {
                    point.crl_issuer.as_ref().is_none_or(|names| {
                        names.iter().any(|name| {
                            matches!(name, GeneralName::DirectoryName(name)
                                if name.as_raw() == crl.issuer().as_raw())
                        })
                    }) && match (&point.distribution_point, crl_name) {
                        // `idp_check_dp`.
                        (None, _) | (_, None) => true,
                        (
                            Some(DistributionPointName::FullName(names)),
                            Some(DistributionPointName::FullName(crl_names)),
                        ) => names.iter().any(|name| crl_names.contains(name)),
                        (Some(name), Some(crl_name)) => name == crl_name,
                    }
                });
            if let Some(point) = point {
                all_reasons = point.reasons.is_none();
                score |= CRL_SCORE_SCOPE;
            } else if crl_name.is_none() {
                score |= CRL_SCORE_SCOPE;
            }
        }
        Some(Self {
            score,
            issuer,
            all_reasons,
        })
    }
}

/// `x509_check_cert_time`.
fn certificate_time(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    now: i64,
) -> Result<(), i32> {
    let validity = certificate.validity();
    if validity.not_before.timestamp() > now {
        return Err(X509_V_ERR_CERT_NOT_YET_VALID);
    }
    if validity.not_after.timestamp() < now {
        return Err(X509_V_ERR_CERT_HAS_EXPIRED);
    }
    Ok(())
}

/// `get0_best_issuer_sk`: the first issuer of `certificate` that is valid now,
/// or else the one that expires last.
fn best_issuer<'b, 'a: 'b>(
    certificate: &x509_parser::certificate::X509Certificate<'_>,
    candidates: impl Iterator<Item = (usize, &'b x509_parser::certificate::X509Certificate<'a>)>,
    now: i64,
) -> Option<usize> {
    let mut best = None;
    for (index, candidate) in candidates {
        if !is_issued_by(certificate, candidate) {
            continue;
        }
        if certificate_time(candidate, now).is_ok() {
            return Some(index);
        }
        let end = candidate.validity().not_after.timestamp();
        if best.is_none_or(|(_, latest)| end > latest) {
            best = Some((index, end));
        }
    }
    best.map(|(index, _)| index)
}

/// What the issuer of a certificate or CRL signed, and the contents of the
/// `AlgorithmIdentifier` behind it.
fn signed_contents(der: &[u8]) -> Option<(&[u8], &[u8])> {
    let (contents, _) = der_contents(der)?;
    let (_, behind) = der_contents(contents)?;
    let (algorithm, _) = der_contents(behind)?;
    Some((&contents[..contents.len() - behind.len()], algorithm))
}

/// `EXFLAG_SS`.
fn is_self_signed(certificate: &x509_parser::certificate::X509Certificate<'_>) -> bool {
    is_issued_by(certificate, certificate)
}

impl VerifiedChainBuilder {
    fn is_trusted(&self, certificate: &[u8]) -> bool {
        self.root_der.iter().any(|root| root == certificate)
    }

    /// `build_chain`: the certificates from the end entity to a trusted one.
    fn trusted_path<'a>(
        &'a self,
        end_entity: &'a CertificateDer<'_>,
        intermediates: &'a [CertificateDer<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Result<Vec<x509_parser::certificate::X509Certificate<'a>>, rustls::Error> {
        let now = i64::try_from(now.as_secs()).unwrap_or(i64::MAX);
        let (_, certificate) = x509_parser::parse_x509_certificate(end_entity).map_err(|_| {
            rustls::Error::InvalidCertificate(rustls::CertificateError::BadEncoding)
        })?;
        let mut path = vec![certificate];
        let mut untried: Vec<_> = intermediates
            .iter()
            .filter_map(|der| x509_parser::parse_x509_certificate(der).ok())
            .map(|(_, certificate)| Some(certificate))
            .collect();
        let mut tried_roots = vec![false; self.root_der.len()];
        let mut code = None;
        if self.extend_path(&mut path, 0, &mut untried, &mut tried_roots, now, &mut code) {
            return Ok(path);
        }
        Err(self.rejected(code.unwrap_or(X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY)))
    }

    /// The error of a certificate that is rejected with `code`: the one that
    /// rustls answers with the alert of `ssl_x509err2alert`.
    fn rejected(&self, code: i32) -> rustls::Error {
        use rustls::CertificateError;
        self.verify_result.store(code, Ordering::Relaxed);
        rustls::Error::InvalidCertificate(match code {
            X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT
            | X509_V_ERR_UNABLE_TO_GET_CRL
            | X509_V_ERR_DEPTH_ZERO_SELF_SIGNED_CERT
            | X509_V_ERR_SELF_SIGNED_CERT_IN_CHAIN
            | X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY
            | X509_V_ERR_PATH_LENGTH_EXCEEDED
            | X509_V_ERR_INVALID_CA => CertificateError::UnknownIssuer,
            X509_V_ERR_INVALID_PURPOSE => CertificateError::InvalidPurpose,
            X509_V_ERR_CERT_SIGNATURE_FAILURE | X509_V_ERR_CRL_SIGNATURE_FAILURE => {
                CertificateError::BadSignature
            }
            X509_V_ERR_CERT_NOT_YET_VALID | X509_V_ERR_CRL_NOT_YET_VALID => {
                CertificateError::BadEncoding
            }
            X509_V_ERR_CERT_HAS_EXPIRED | X509_V_ERR_CRL_HAS_EXPIRED => CertificateError::Expired,
            X509_V_ERR_CERT_REVOKED => CertificateError::Revoked,
            _ => return verify_code_error(code),
        })
    }

    /// `check_extensions`.
    fn check_extensions(
        &self,
        path: &[x509_parser::certificate::X509Certificate<'_>],
    ) -> Result<(), rustls::Error> {
        let strict = self.verify_flags & VerifyFlags::X509_STRICT.bits() != 0;
        let mut length = 0;
        for (index, certificate) in path.iter().enumerate() {
            if has_unhandled_critical_extension(certificate) {
                return Err(self.rejected(X509_V_ERR_UNHANDLED_CRITICAL_EXTENSION));
            }
            let must_be_ca = index > 0;
            let ca = check_ca(certificate);
            let invalid = if must_be_ca {
                ca == 0 || (index + 1 < path.len() || strict) && ca != 1
            } else {
                strict && ca > 1
            };
            if invalid {
                return Err(self.rejected(X509_V_ERR_INVALID_CA));
            }
            if strict
                && !is_self_signed(certificate)
                && authority_key_identifier(certificate.extensions()).is_none()
            {
                return Err(self.rejected(X509_V_ERR_MISSING_AUTHORITY_KEY_IDENTIFIER));
            }
            if !has_purpose(certificate, self.purpose, must_be_ca) {
                return Err(self.rejected(X509_V_ERR_INVALID_PURPOSE));
            }
            let limit = certificate
                .basic_constraints()
                .ok()
                .flatten()
                .and_then(|constraints| constraints.value.path_len_constraint);
            if index > 1 && limit.is_some_and(|limit| length > limit) {
                return Err(self.rejected(X509_V_ERR_PATH_LENGTH_EXCEEDED));
            }
            if must_be_ca && certificate.subject().as_raw() != certificate.issuer().as_raw() {
                length += 1;
            }
        }
        Ok(())
    }

    /// `internal_verify`: the signatures and the validity periods of `path`, from
    /// the trusted certificate on.
    fn internal_verify(
        &self,
        path: &[x509_parser::certificate::X509Certificate<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Result<(), rustls::Error> {
        let now = i64::try_from(now.as_secs()).unwrap_or(i64::MAX);
        for (index, certificate) in path.iter().enumerate().rev() {
            if let Some(issuer) = path.get(index + 1)
                && !signed_contents(certificate.as_raw()).is_some_and(|(contents, algorithm)| {
                    has_valid_signature(
                        self.supported.all,
                        Some(algorithm),
                        issuer.public_key(),
                        contents,
                        &certificate.signature_value.data,
                    )
                })
            {
                return Err(self.rejected(X509_V_ERR_CERT_SIGNATURE_FAILURE));
            }
            certificate_time(certificate, now).map_err(|code| self.rejected(code))?;
        }
        Ok(())
    }

    /// `check_revocation`.
    fn check_revocation(
        &self,
        path: &[x509_parser::certificate::X509Certificate<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Result<(), rustls::Error> {
        let depth = match self.crl_scope {
            CrlScope::Disabled => return Ok(()),
            CrlScope::EndEntityOnly => 1,
            CrlScope::FullChain => path.len(),
        };
        let now = i64::try_from(now.as_secs()).unwrap_or(i64::MAX);
        let crls: Vec<_> = self
            .crls
            .iter()
            .filter_map(|der| {
                let (_, crl) = x509_parser::parse_x509_crl(der).ok()?;
                Some((der.as_ref(), crl))
            })
            .collect();
        (0..depth)
            .try_for_each(|index| self.check_certificate_revocation(path, index, &crls, now))
            .map_err(|code| self.rejected(code))
    }

    /// `check_cert`: look the certificate at `index` of `path` up in the CRL
    /// that suits it best.
    fn check_certificate_revocation(
        &self,
        path: &[x509_parser::certificate::X509Certificate<'_>],
        index: usize,
        crls: &[(
            &[u8],
            x509_parser::revocation_list::CertificateRevocationList<'_>,
        )],
        now: i64,
    ) -> Result<(), i32> {
        // `get_crl_sk`: the later one of two that suit equally well.
        let mut best: Option<(
            CrlScore,
            &[u8],
            &x509_parser::revocation_list::CertificateRevocationList<'_>,
        )> = None;
        for (der, crl) in crls {
            let Some(score) = CrlScore::new(crl, path, index, now) else {
                continue;
            };
            if best.as_ref().is_none_or(|(known, _, chosen)| {
                score.score > known.score
                    || score.score == known.score && crl.last_update() > chosen.last_update()
            }) {
                best = Some((score, der, crl));
            }
        }
        let (score, der, crl) = best.ok_or(X509_V_ERR_UNABLE_TO_GET_CRL)?;
        // `check_crl`.
        let issuer = &path[score.issuer];
        if key_usage(issuer).is_some_and(|usage| !usage.crl_sign()) {
            return Err(X509_V_ERR_KEYUSAGE_NO_CRL_SIGN);
        }
        if score.score & CRL_SCORE_SCOPE == 0 {
            return Err(X509_V_ERR_DIFFERENT_CRL_SCOPE);
        }
        crl_time(crl, now)?;
        if !signed_contents(der).is_some_and(|(list, algorithm)| {
            has_valid_signature(
                self.supported.all,
                Some(algorithm),
                issuer.public_key(),
                list,
                &crl.signature_value.data,
            )
        }) {
            return Err(X509_V_ERR_CRL_SIGNATURE_FAILURE);
        }
        // `cert_crl`.
        if score.score & CRL_SCORE_NOCRITICAL == 0 {
            return Err(X509_V_ERR_UNHANDLED_CRITICAL_CRL_EXTENSION);
        }
        let entry = crl
            .iter_revoked_certificates()
            .find(|entry| entry.raw_serial() == path[index].raw_serial());
        match entry {
            Some(entry)
                if entry.reason_code().is_some_and(|(_, reason)| {
                    reason == x509_parser::x509::ReasonCode::RemoveFromCRL
                }) =>
            {
                Ok(())
            }
            Some(_) => Err(X509_V_ERR_CERT_REVOKED),
            // The CRL does not speak for the other reasons.
            None if !score.all_reasons => Err(X509_V_ERR_UNABLE_TO_GET_CRL),
            None => Ok(()),
        }
    }

    /// Add issuers to `path` until its last certificate ends it. `from_store`
    /// of its certificates come from the trust store, and after the first of
    /// these only the store is searched. `code` becomes the error of the first
    /// path that leads nowhere.
    fn extend_path<'a>(
        &'a self,
        path: &mut Vec<x509_parser::certificate::X509Certificate<'a>>,
        from_store: usize,
        untried: &mut [Option<x509_parser::certificate::X509Certificate<'a>>],
        tried_roots: &mut [bool],
        now: i64,
        code: &mut Option<i32>,
    ) -> bool {
        let last = path[path.len() - 1].clone();
        let self_signed = is_self_signed(&last);
        if (self_signed || self.verify_flags & VerifyFlags::X509_PARTIAL_CHAIN.bits() != 0)
            && (from_store != 0 || self.is_trusted(last.as_raw()))
        {
            return true;
        }
        if self_signed {
            code.get_or_insert(if path.len() == 1 {
                X509_V_ERR_DEPTH_ZERO_SELF_SIGNED_CERT
            } else {
                X509_V_ERR_SELF_SIGNED_CERT_IN_CHAIN
            });
            return false;
        }
        let issuer_name = name_value(last.issuer());
        let roots: Vec<_> = self
            .roots
            .roots
            .iter()
            .enumerate()
            .filter(|(_, root)| root.subject.as_ref() == issuer_name)
            .filter_map(|(index, _)| {
                let (_, root) = x509_parser::parse_x509_certificate(&self.root_der[index]).ok()?;
                Some((index, root))
            })
            .collect();
        while let Some(index) = best_issuer(
            &last,
            roots
                .iter()
                .filter(|(index, _)| !tried_roots[*index])
                .map(|(index, root)| (*index, root)),
            now,
        ) {
            tried_roots[index] = true;
            path.extend(
                roots
                    .iter()
                    .find(|(place, _)| *place == index)
                    .map(|(_, root)| root.clone()),
            );
            if self.extend_path(path, from_store + 1, untried, tried_roots, now, code) {
                return true;
            }
            path.pop();
        }
        if from_store == 0 {
            while let Some(index) = best_issuer(
                &last,
                untried
                    .iter()
                    .enumerate()
                    .filter_map(|(index, issuer)| Some((index, issuer.as_ref()?))),
                now,
            ) {
                path.extend(untried[index].take());
                if self.extend_path(path, from_store, untried, tried_roots, now, code) {
                    return true;
                }
                path.pop();
            }
        }
        code.get_or_insert(if from_store == 0 {
            X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY
        } else {
            X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT
        });
        false
    }

    fn unverified(supported: rustls::crypto::WebPkiSupportedAlgorithms) -> Self {
        Self {
            purpose: CertificatePurpose::Unverified,
            roots: Arc::new(rustls::RootCertStore::empty()),
            root_der: Vec::new(),
            deferred_roots: Vec::new(),
            crls: Vec::new(),
            crl_scope: CrlScope::Disabled,
            supported,
            verify_flags: 0,
            verification: Mutex::new(()),
            verify_result: AtomicI32::new(0),
            verified_path: Mutex::new(Vec::new()),
        }
    }

    fn build(
        &self,
        peer_chain: &[CertificateDer<'_>],
        now: rustls::pki_types::UnixTime,
    ) -> Option<Vec<Vec<u8>>> {
        let (end_entity, intermediates) = peer_chain.split_first()?;
        if self.purpose == CertificatePurpose::Unverified {
            return Some(
                peer_chain
                    .iter()
                    .map(|certificate| certificate.as_ref().to_vec())
                    .collect(),
            );
        }

        let certificate = webpki::EndEntityCert::try_from(end_entity).ok()?;
        let usage = match self.purpose {
            CertificatePurpose::ServerAuth => webpki::KeyUsage::server_auth(),
            CertificatePurpose::ClientAuth => webpki::KeyUsage::client_auth(),
            CertificatePurpose::Unverified => unreachable!(),
        };
        let path = certificate.verify_for_usage(
            self.supported.all,
            &self.roots.roots,
            intermediates,
            now,
            usage,
            None,
            None,
        );
        let Ok(path) = path else {
            // The path of an end entity that is trusted itself contains nothing
            // else.
            if self.is_trusted(end_entity)
                && x509_parser::parse_x509_certificate(end_entity.as_ref())
                    .ok()
                    .is_some_and(|(_, certificate)| {
                        certificate.subject() == certificate.issuer()
                            || self.verify_flags & VerifyFlags::X509_PARTIAL_CHAIN.bits() != 0
                    })
            {
                return Some(vec![end_entity.as_ref().to_vec()]);
            }
            return None;
        };

        let anchor_index = self
            .roots
            .roots
            .iter()
            .position(|anchor| std::ptr::eq(anchor, path.anchor()))?;
        let anchor_der = self.root_der.get(anchor_index)?;
        let mut chain = Vec::with_capacity(path.intermediate_certificates().count() + 2);
        chain.push(end_entity.as_ref().to_vec());
        chain.extend(
            path.intermediate_certificates()
                .map(|certificate| certificate.der().as_ref().to_vec()),
        );
        if chain
            .last()
            .is_none_or(|certificate| certificate != anchor_der)
        {
            chain.push(anchor_der.clone());
        }
        Some(chain)
    }
}

/// Clone the eager roots and append only usable hashed-directory anchors,
/// retaining a DER vector in exactly the same order as `RootCertStore.roots`.
fn verification_roots(
    context: &Context,
) -> (Arc<rustls::RootCertStore>, Vec<Vec<u8>>, Vec<Vec<u8>>) {
    let mut roots = context.roots.clone();
    let mut root_der = context.root_der.clone();
    let mut deferred_roots = Vec::new();
    for der in capath_certificates(context).iter() {
        if root_der.iter().any(|known| known == der) {
            continue;
        }
        if roots.add(CertificateDer::from(der.clone())).is_ok() {
            root_der.push(der.clone());
            deferred_roots.push(der.clone());
        }
    }
    (Arc::new(roots), root_der, deferred_roots)
}

fn verified_chain_builder(
    context: &Context,
    purpose: CertificatePurpose,
    roots: Arc<rustls::RootCertStore>,
    root_der: Vec<Vec<u8>>,
    deferred_roots: Vec<Vec<u8>>,
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
) -> Arc<VerifiedChainBuilder> {
    Arc::new(VerifiedChainBuilder {
        purpose,
        roots,
        root_der,
        deferred_roots,
        crls: context.crls.clone(),
        crl_scope: crl_scope(context.verify_flags),
        supported,
        verify_flags: context.verify_flags,
        verification: Mutex::new(()),
        verify_result: AtomicI32::new(0),
        verified_path: Mutex::new(Vec::new()),
    })
}

/// OpenSSL builds the chain sent for a configured leaf from the context's
/// certificate store at handshake time. Complete each immutable rustls
/// `CertifiedKey` through WebPKI as its `ClientConfig`/`ServerConfig` is built,
/// preserving the originally loaded chain when no valid completion exists.
fn completed_certified_keys(
    context: &Context,
    purpose: CertificatePurpose,
    roots: Arc<rustls::RootCertStore>,
    root_der: Vec<Vec<u8>>,
    supported: rustls::crypto::WebPkiSupportedAlgorithms,
) -> Vec<Arc<CertifiedKey>> {
    let builder = VerifiedChainBuilder {
        purpose,
        roots,
        root_der,
        deferred_roots: Vec::new(),
        crls: Vec::new(),
        crl_scope: CrlScope::Disabled,
        supported,
        verify_flags: context.verify_flags,
        verification: Mutex::new(()),
        verify_result: AtomicI32::new(0),
        verified_path: Mutex::new(Vec::new()),
    };
    context
        .certified_keys
        .iter()
        .map(|key| {
            let Some(chain) = builder.build(&key.cert, rustls::pki_types::UnixTime::now()) else {
                return key.clone();
            };
            let mut completed = CertifiedKey::new(
                chain.into_iter().map(CertificateDer::from).collect(),
                key.key.clone(),
            );
            completed.ocsp = key.ocsp.clone();
            Arc::new(completed)
        })
        .collect()
}

fn client_config(
    context: &Context,
) -> NativeResult<(rustls::ClientConfig, Arc<VerifiedChainBuilder>)> {
    let versions = enabled_versions(context)?;
    let provider = provider_for_context(context, versions);
    let supported = provider.signature_verification_algorithms;
    let builder = rustls::ClientConfig::builder_with_provider(provider)
        .with_protocol_versions(versions)
        .map_err(|error| (0, format!("[SSL] invalid TLS configuration: {error}")))?;
    let (roots, root_der, deferred_roots) = verification_roots(context);
    let chain_builder = if context.verify_mode == CERT_NONE {
        Arc::new(VerifiedChainBuilder::unverified(supported))
    } else {
        verified_chain_builder(
            context,
            CertificatePurpose::ServerAuth,
            roots.clone(),
            root_der.clone(),
            deferred_roots,
            supported,
        )
    };
    let certified_keys = restrict_certified_keys(
        completed_certified_keys(
            context,
            CertificatePurpose::ClientAuth,
            roots.clone(),
            root_der.clone(),
            supported,
        ),
        context.client_sigalgs.as_deref(),
    );
    let wants_client_cert = if context.verify_mode == CERT_NONE {
        let verifier: Arc<dyn rustls::client::danger::ServerCertVerifier> =
            Arc::new(NoCertificateVerification);
        builder
            .dangerous()
            .with_custom_certificate_verifier(restrict_server_verifier(
                verifier,
                context.server_sigalgs.as_deref(),
            ))
    } else {
        let webpki = if roots.is_empty() {
            WebPkiVerifier::NoTrustAnchors
        } else {
            let verifier = rustls::client::WebPkiServerVerifier::builder(roots);
            WebPkiVerifier::Server(verifier.build().map_err(|error| {
                (
                    0,
                    format!("[SSL] cannot build certificate verifier: {error}"),
                )
            })?)
        };
        builder
            .dangerous()
            .with_custom_certificate_verifier(restrict_server_verifier(
                Arc::new(ChainVerifier {
                    webpki,
                    chain_builder: chain_builder.clone(),
                    check_hostname: context.check_hostname,
                    host_flags: context.host_flags,
                    client_auth_mandatory: false,
                }),
                context.server_sigalgs.as_deref(),
            ))
    };
    let mut config = if !certified_keys.is_empty() {
        wants_client_cert.with_client_cert_resolver(Arc::new(MultiCertResolver {
            keys: certified_keys,
        }))
    } else {
        wants_client_cert.with_no_client_auth()
    };
    config.alpn_protocols = context.alpn_protocols.clone();
    Ok((config, chain_builder))
}

fn server_config(
    context: &Context,
) -> NativeResult<(rustls::ServerConfig, Option<Arc<VerifiedChainBuilder>>)> {
    let mut versions = enabled_versions(context)?;
    // `is_tls13_capable`: TLS 1.3 is not negotiated without a certificate.
    if context.certified_keys.is_empty() && versions.contains(&&rustls::version::TLS12) {
        versions = TLS12_ONLY;
    }
    let provider = provider_for_context(context, versions);
    let supported = provider.signature_verification_algorithms;
    let builder = rustls::ServerConfig::builder_with_provider(provider)
        .with_protocol_versions(versions)
        .map_err(|error| (0, format!("[SSL] invalid TLS configuration: {error}")))?;
    let (roots, root_der, deferred_roots) = verification_roots(context);
    let certified_keys = restrict_certified_keys(
        completed_certified_keys(
            context,
            CertificatePurpose::ServerAuth,
            roots.clone(),
            root_der.clone(),
            supported,
        ),
        context.server_sigalgs.as_deref(),
    );
    let (wants_server_cert, chain_builder) = if context.verify_mode == CERT_NONE {
        (builder.with_no_client_auth(), None)
    } else {
        // A hashed directory is as much a trust source for client certificates
        // as an eagerly loaded file. Without any trusted certificate the
        // client is still asked for one.
        let chain_builder = verified_chain_builder(
            context,
            CertificatePurpose::ClientAuth,
            roots.clone(),
            root_der,
            deferred_roots,
            supported,
        );
        let webpki = if roots.is_empty() {
            WebPkiVerifier::NoTrustAnchors
        } else {
            let verifier = rustls::server::WebPkiClientVerifier::builder(roots);
            WebPkiVerifier::Client(
                verifier
                    .build()
                    .map_err(|error| (0, format!("[SSL] cannot build client verifier: {error}")))?,
            )
        };
        (
            builder.with_client_cert_verifier(restrict_client_verifier(
                Arc::new(ChainVerifier {
                    webpki,
                    chain_builder: chain_builder.clone(),
                    check_hostname: false,
                    host_flags: context.host_flags,
                    client_auth_mandatory: context.verify_mode != CERT_OPTIONAL,
                }),
                context.client_sigalgs.as_deref(),
            )),
            Some(chain_builder),
        )
    };
    let mut config = wants_server_cert.with_cert_resolver(Arc::new(MultiCertResolver {
        keys: certified_keys,
    }));
    config.ignore_client_order = context.options & SslOp::CIPHER_SERVER_PREFERENCE.bits() != 0;
    config.alpn_protocols = context.alpn_protocols.clone();
    config.session_storage = context.server_session_store.clone();
    config.ticketer = context.server_ticketer.clone();
    if let Some(tickets) = context.num_tickets {
        config.send_tls13_tickets = tickets;
    }
    Ok((config, chain_builder))
}

/// Why a server with this configuration has no certificate or no group for a
/// ClientHello, and the alert that answers it. rustls does not tell the reasons
/// apart, and answers a missing certificate with access_denied.
struct HelloRefusal {
    certificate: (&'static str, u8),
    group: &'static str,
}

impl HelloRefusal {
    fn new(
        context: &Context,
        config: &rustls::ServerConfig,
        hello: &rustls::server::ClientHello<'_>,
    ) -> Self {
        const HANDSHAKE_FAILURE: u8 = 40;
        const PROTOCOL_VERSION: u8 = 70;
        let suites = config.crypto_provider().cipher_suites.iter();
        let common: Vec<_> = suites
            .filter(|suite| hello.cipher_suites().contains(&suite.suite()))
            .collect();
        // A suite of TLS 1.3 is offered only with that version.
        if common.iter().any(|suite| suite.tls13().is_some()) {
            let certificate = if context.certified_keys.is_empty() {
                ("UNSUPPORTED_PROTOCOL", PROTOCOL_VERSION)
            } else {
                ("NO_SUITABLE_SIGNATURE_ALGORITHM", HANDSHAKE_FAILURE)
            };
            return Self {
                certificate,
                group: "NO_SUITABLE_KEY_SHARE",
            };
        }
        // `ssl_set_masks`: a cipher is shared only when the client accepts a
        // signature of a certificate that the cipher authenticates with. The
        // signature algorithms of the server are looked at after that.
        let shares_cipher = context.certified_keys.iter().any(|key| {
            let algorithm = key.key.algorithm();
            key.key.choose_scheme(hello.signature_schemes()).is_some()
                && common
                    .iter()
                    .any(|suite| suite.usable_for_signature_algorithm(algorithm))
        });
        let certificate = if shares_cipher {
            "NO_SUITABLE_SIGNATURE_ALGORITHM"
        } else {
            "NO_SHARED_CIPHER"
        };
        Self {
            certificate: (certificate, HANDSHAKE_FAILURE),
            group: "NO_SHARED_CIPHER",
        }
    }
}

static TLS12_ONLY: &[&rustls::SupportedProtocolVersion] = &[&rustls::version::TLS12];

fn enabled_versions(
    context: &Context,
) -> NativeResult<&'static [&'static rustls::SupportedProtocolVersion]> {
    let minimum = context.minimum_version;
    let maximum = context.maximum_version;
    let tls12 = (minimum < 0 || minimum <= 0x303)
        && !(0..0x303).contains(&maximum)
        && context.options & SslOp::NO_TLSV1_2.bits() == 0;
    let tls13 = (minimum < 0 || minimum <= 0x304)
        && !(0..0x304).contains(&maximum)
        && context.options & SslOp::NO_TLSV1_3.bits() == 0;
    if !tls12 && !tls13 {
        return Err((0, "[SSL] no protocols available".to_string()));
    }
    #[cfg(feature = "host_env")]
    {
        let options = (context.options & (SslOp::NO_TLSV1_2 | SslOp::NO_TLSV1_3).bits()) as i32;
        Ok(host_ssl::rustls_versions(minimum, maximum, options))
    }
    #[cfg(not(feature = "host_env"))]
    {
        static TLS13_ONLY: &[&rustls::SupportedProtocolVersion] = &[&rustls::version::TLS13];
        match (tls12, tls13) {
            (true, true) => Ok(rustls::DEFAULT_VERSIONS),
            (true, false) => Ok(TLS12_ONLY),
            (false, true) => Ok(TLS13_ONLY),
            (false, false) => unreachable!("empty protocol set rejected above"),
        }
    }
}

pub type TlsResult<T> = Result<T, (i32, String)>;

/// One protocol-level event for CPython's private `_msg_callback` hook.
/// Record framing stays in the TLS engine; the interpreter only turns these
/// inert values into Python callback arguments.
pub struct TlsMessageEvent {
    pub write: bool,
    pub version: u16,
    pub content_type: u16,
    pub message_type: u16,
    pub data: Vec<u8>,
}

#[cfg(not(feature = "host_env"))]
#[derive(Default)]
struct TlsRecordObserver {
    records: Vec<u8>,
    handshakes: Vec<u8>,
    encrypted: bool,
}

#[cfg(not(feature = "host_env"))]
impl TlsRecordObserver {
    fn observe(
        &mut self,
        bytes: &[u8],
        write: bool,
        events: &mut Vec<TlsMessageEvent>,
        handshake_transcript: &mut Vec<u8>,
    ) {
        self.records.extend_from_slice(bytes);
        loop {
            if self.records.len() < 5 {
                return;
            }
            let content_type = self.records[0];
            let version = u16::from_be_bytes([self.records[1], self.records[2]]);
            let payload_len = u16::from_be_bytes([self.records[3], self.records[4]]) as usize;
            if self.records.len() < 5 + payload_len {
                return;
            }
            let record: Vec<u8> = self.records.drain(..5 + payload_len).collect();
            events.push(TlsMessageEvent {
                write,
                version,
                content_type: 0x100,
                message_type: content_type as u16,
                data: record[..5].to_vec(),
            });
            let payload = &record[5..];
            match content_type {
                20 => {
                    events.push(TlsMessageEvent {
                        write,
                        version,
                        content_type: 20,
                        message_type: 0x101,
                        data: payload.to_vec(),
                    });
                    // In TLS 1.2, protocol messages following CCS are
                    // encrypted. TLS 1.3 uses application-data records for
                    // encrypted handshake traffic and never enters here.
                    self.encrypted = true;
                    self.handshakes.clear();
                }
                21 if payload.len() >= 2 => events.push(TlsMessageEvent {
                    write,
                    version,
                    content_type: 21,
                    message_type: payload[1] as u16,
                    data: payload.to_vec(),
                }),
                22 if !self.encrypted => {
                    self.handshakes.extend_from_slice(payload);
                    loop {
                        if self.handshakes.len() < 4 {
                            break;
                        }
                        let message_len = ((self.handshakes[1] as usize) << 16)
                            | ((self.handshakes[2] as usize) << 8)
                            | self.handshakes[3] as usize;
                        if self.handshakes.len() < 4 + message_len {
                            break;
                        }
                        let message: Vec<u8> = self.handshakes.drain(..4 + message_len).collect();
                        handshake_transcript.extend_from_slice(&message);
                        events.push(TlsMessageEvent {
                            write,
                            version,
                            content_type: 22,
                            message_type: message[0] as u16,
                            data: message,
                        });
                    }
                }
                _ => {}
            }
        }
    }
}

/// PyPy `_SSLContext.keylog_bio`: an append-only destination owned by one
/// context.  OpenSSL serializes its BIO callback with
/// `keylog_callback_lock`; a per-context mutex supplies the same guarantee
/// without widening unrelated contexts onto one process-global lock.
#[derive(Debug, Default)]
struct ContextKeyLog {
    #[cfg(feature = "host_env")]
    file: keylog::KeyLog,
    #[cfg(not(feature = "host_env"))]
    file: Mutex<Option<std::fs::File>>,
}

impl ContextKeyLog {
    #[cfg(feature = "host_env")]
    fn set_path(&self, path: Option<&std::path::Path>) -> std::io::Result<()> {
        self.file.0.set_path(path, keylog::HEADER)
    }

    #[cfg(not(feature = "host_env"))]
    fn set_path(&self, path: Option<&std::path::Path>) -> std::io::Result<()> {
        let mut slot = self.file.lock();
        // `_SSLContext.keylog_filename` removes the old callback and closes
        // its BIO before it handles either None or the replacement path.
        *slot = None;
        let Some(path) = path else {
            return Ok(());
        };
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)?;
        let metadata = file.metadata()?;
        // `BIO_tell(...) == 0` writes the header only for an empty seekable
        // file; pipes and other non-files are deliberately excluded.
        if metadata.file_type().is_file() && metadata.len() == 0 {
            file.write_all(b"# TLS secrets log file, generated by OpenSSL / Python\n")?;
            file.flush()?;
        }
        *slot = Some(file);
        Ok(())
    }

    #[cfg(feature = "host_env")]
    fn enabled(&self) -> bool {
        self.file.0.enabled()
    }

    #[cfg(not(feature = "host_env"))]
    fn enabled(&self) -> bool {
        self.file.lock().is_some()
    }

    fn log(&self, label: &str, client_random: &[u8], secret: &[u8]) {
        // Like PyPy's OpenSSL callback, the asynchronous logger cannot
        // propagate write errors into the handshake; setter errors are eager.
        #[cfg(feature = "host_env")]
        rustls::KeyLog::log(&self.file, label, client_random, secret);
        #[cfg(not(feature = "host_env"))]
        {
            const HEX: &[u8; 16] = b"0123456789abcdef";
            let mut line =
                Vec::with_capacity(label.len() + 2 * (client_random.len() + secret.len()) + 3);
            line.extend_from_slice(label.as_bytes());
            line.push(b' ');
            for byte in client_random {
                line.push(HEX[(byte >> 4) as usize]);
                line.push(HEX[(byte & 0x0f) as usize]);
            }
            line.push(b' ');
            for byte in secret {
                line.push(HEX[(byte >> 4) as usize]);
                line.push(HEX[(byte & 0x0f) as usize]);
            }
            line.push(b'\n');
            let mut slot = self.file.lock();
            if let Some(file) = slot.as_mut() {
                // Rustls' callback has no error return, just like the OpenSSL
                // callback boundary.  A setter/open error is reported eagerly;
                // later asynchronous write errors cannot change the handshake.
                let _ = file.write_all(&line);
                let _ = file.flush();
            }
        }
    }
}

/// Per-connection capture of the TLS 1.2 master secret. rustls deliberately
/// exposes this only through its `KeyLog` hook; retaining it on the connection
/// lets us implement RFC 5929 `tls-unique` while the context-owned sink above
/// implements PyPy's public keylog callback.
#[derive(Debug)]
struct CapturingKeyLog {
    tls12_master_secret: Mutex<Option<Vec<u8>>>,
    sink: Mutex<Arc<ContextKeyLog>>,
}

impl CapturingKeyLog {
    fn new(sink: Arc<ContextKeyLog>) -> Self {
        Self {
            tls12_master_secret: Mutex::new(None),
            sink: Mutex::new(sink),
        }
    }

    fn set_sink(&self, sink: Arc<ContextKeyLog>) {
        *self.sink.lock() = sink;
    }
}

impl rustls::KeyLog for CapturingKeyLog {
    fn log(&self, label: &str, client_random: &[u8], secret: &[u8]) {
        if label == "CLIENT_RANDOM" {
            *self.tls12_master_secret.lock() = Some(secret.to_vec());
        }
        let sink = self.sink.lock().clone();
        sink.log(label, client_random, secret);
    }

    fn will_log(&self, label: &str) -> bool {
        label == "CLIENT_RANDOM" || self.sink.lock().enabled()
    }
}

#[cfg(not(feature = "host_env"))]
macro_rules! hmac_digest {
    ($name:ident, $digest:ty, $block_size:expr) => {
        fn $name(key: &[u8], data: &[u8]) -> Vec<u8> {
            let mut key_block = vec![0u8; $block_size];
            if key.len() > $block_size {
                let digest = <$digest>::digest(key);
                key_block[..digest.len()].copy_from_slice(&digest);
            } else {
                key_block[..key.len()].copy_from_slice(key);
            }
            let mut inner_pad = key_block.clone();
            let mut outer_pad = key_block;
            for byte in &mut inner_pad {
                *byte ^= 0x36;
            }
            for byte in &mut outer_pad {
                *byte ^= 0x5c;
            }
            let mut inner = <$digest>::new();
            inner.update(&inner_pad);
            inner.update(data);
            let inner = inner.finalize();
            let mut outer = <$digest>::new();
            outer.update(&outer_pad);
            outer.update(inner);
            outer.finalize().to_vec()
        }
    };
}

#[cfg(not(feature = "host_env"))]
hmac_digest!(hmac_sha256, sha2::Sha256, 64);
#[cfg(not(feature = "host_env"))]
hmac_digest!(hmac_sha384, sha2::Sha384, 128);

#[cfg(not(feature = "host_env"))]
fn tls12_p_hash(
    secret: &[u8],
    seed: &[u8],
    hmac: fn(&[u8], &[u8]) -> Vec<u8>,
    length: usize,
) -> Vec<u8> {
    let mut a = hmac(secret, seed);
    let mut output = Vec::with_capacity(length);
    while output.len() < length {
        let mut input = Vec::with_capacity(a.len() + seed.len());
        input.extend_from_slice(&a);
        input.extend_from_slice(seed);
        output.extend_from_slice(&hmac(secret, &input));
        a = hmac(secret, &a);
    }
    output.truncate(length);
    output
}

#[cfg(not(feature = "host_env"))]
fn tls12_finished(secret: &[u8], transcript: &[u8], label: &[u8], sha384: bool) -> Vec<u8> {
    let transcript_hash = if sha384 {
        sha2::Sha384::digest(transcript).to_vec()
    } else {
        sha2::Sha256::digest(transcript).to_vec()
    };
    let mut seed = Vec::with_capacity(label.len() + transcript_hash.len());
    seed.extend_from_slice(label);
    seed.extend_from_slice(&transcript_hash);
    tls12_p_hash(
        secret,
        &seed,
        if sha384 { hmac_sha384 } else { hmac_sha256 },
        12,
    )
}

fn rustls_error(error: impl std::fmt::Display) -> (i32, String) {
    (TLS_ERROR_SSL, format!("[SSL] {error}"))
}

/// Map a rustls verification failure onto its OpenSSL X509 verification code.
/// The accompanying text comes from [`certificate_verify_message`], except that
/// a name mismatch tells the name. The exception text ends with it, and
/// [`certificate_error_verify_message`] reads it from there.
#[allow(deprecated)] // rustls can still return the compatibility variant.
fn certificate_error_details(error: &rustls::CertificateError) -> (i32, String) {
    #[cfg(feature = "host_env")]
    use host_ssl::x509::{
        X509_V_ERR_CERT_HAS_EXPIRED, X509_V_ERR_CERT_NOT_YET_VALID, X509_V_ERR_HOSTNAME_MISMATCH,
        X509_V_ERR_INVALID_PURPOSE, X509_V_ERR_UNSPECIFIED,
    };
    use rustls::CertificateError;
    #[cfg(not(feature = "host_env"))]
    const X509_V_ERR_UNSPECIFIED: i32 = 1;
    #[cfg(not(feature = "host_env"))]
    #[cfg(not(feature = "host_env"))]
    #[cfg(not(feature = "host_env"))]
    #[cfg(not(feature = "host_env"))]
    const X509_V_ERR_HOSTNAME_MISMATCH: i32 = 62;
    let code = match error {
        CertificateError::Expired | CertificateError::ExpiredContext { .. } => {
            X509_V_ERR_CERT_HAS_EXPIRED
        }
        CertificateError::NotValidYet | CertificateError::NotValidYetContext { .. } => {
            X509_V_ERR_CERT_NOT_YET_VALID
        }
        CertificateError::UnknownIssuer => X509_V_ERR_UNABLE_TO_GET_ISSUER_CERT_LOCALLY,
        CertificateError::BadSignature => 7,
        CertificateError::NotValidForNameContext { expected, .. } => {
            let (code, kind) = match expected {
                rustls::pki_types::ServerName::IpAddress(_) => (64, "IP address"),
                _ => (X509_V_ERR_HOSTNAME_MISMATCH, "Hostname"),
            };
            let message = format!(
                "{kind} mismatch, certificate is not valid for '{}'.",
                expected.to_str()
            );
            return (code, message);
        }
        CertificateError::NotValidForName => X509_V_ERR_HOSTNAME_MISMATCH,
        CertificateError::InvalidPurpose | CertificateError::InvalidPurposeContext { .. } => {
            X509_V_ERR_INVALID_PURPOSE
        }
        CertificateError::BadEncoding => 5,
        CertificateError::UnhandledCriticalExtension => X509_V_ERR_UNHANDLED_CRITICAL_EXTENSION,
        CertificateError::UnsupportedSignatureAlgorithm
        | CertificateError::UnsupportedSignatureAlgorithmContext { .. }
        | CertificateError::UnsupportedSignatureAlgorithmForPublicKeyContext { .. } => 7,
        CertificateError::InvalidOcspResponse => 50,
        CertificateError::Other(error) => error
            .0
            .downcast_ref::<VerifyCodeError>()
            .map_or(X509_V_ERR_UNSPECIFIED, |error| error.verify_code),
        _ => X509_V_ERR_UNSPECIFIED,
    };
    (code, certificate_verify_message(code).to_string())
}

/// `ERR_LIB_SSL`, in the library bits of an OpenSSL error code.
const ERR_LIB_SSL: u32 = 20;
/// A received fatal alert is the reason `SSL_AD_REASON_OFFSET + alert`.
const SSL_AD_REASON_OFFSET: u32 = 1000;

/// The name of the reason that a received fatal alert is reported as.
fn alert_reason(description: u8) -> Option<&'static str> {
    Some(match description {
        10 => "SSLV3_ALERT_UNEXPECTED_MESSAGE",
        20 => "SSLV3_ALERT_BAD_RECORD_MAC",
        21 => "TLSV1_ALERT_DECRYPTION_FAILED",
        22 => "TLSV1_ALERT_RECORD_OVERFLOW",
        30 => "SSLV3_ALERT_DECOMPRESSION_FAILURE",
        40 => "SSLV3_ALERT_HANDSHAKE_FAILURE",
        41 => "SSLV3_ALERT_NO_CERTIFICATE",
        42 => "SSLV3_ALERT_BAD_CERTIFICATE",
        43 => "SSLV3_ALERT_UNSUPPORTED_CERTIFICATE",
        44 => "SSLV3_ALERT_CERTIFICATE_REVOKED",
        45 => "SSLV3_ALERT_CERTIFICATE_EXPIRED",
        46 => "SSLV3_ALERT_CERTIFICATE_UNKNOWN",
        47 => "SSLV3_ALERT_ILLEGAL_PARAMETER",
        48 => "TLSV1_ALERT_UNKNOWN_CA",
        49 => "TLSV1_ALERT_ACCESS_DENIED",
        50 => "TLSV1_ALERT_DECODE_ERROR",
        51 => "TLSV1_ALERT_DECRYPT_ERROR",
        60 => "TLSV1_ALERT_EXPORT_RESTRICTION",
        70 => "TLSV1_ALERT_PROTOCOL_VERSION",
        71 => "TLSV1_ALERT_INSUFFICIENT_SECURITY",
        80 => "TLSV1_ALERT_INTERNAL_ERROR",
        86 => "TLSV1_ALERT_INAPPROPRIATE_FALLBACK",
        90 => "TLSV1_ALERT_USER_CANCELLED",
        100 => "TLSV1_ALERT_NO_RENEGOTIATION",
        109 => "TLSV13_ALERT_MISSING_EXTENSION",
        110 => "TLSV1_UNSUPPORTED_EXTENSION",
        111 => "TLSV1_CERTIFICATE_UNOBTAINABLE",
        112 => "TLSV1_UNRECOGNIZED_NAME",
        113 => "TLSV1_BAD_CERTIFICATE_STATUS_RESPONSE",
        114 => "TLSV1_BAD_CERTIFICATE_HASH_VALUE",
        115 => "TLSV1_ALERT_UNKNOWN_PSK_IDENTITY",
        116 => "TLSV13_ALERT_CERTIFICATE_REQUIRED",
        120 => "TLSV1_ALERT_NO_APPLICATION_PROTOCOL",
        _ => return None,
    })
}

/// The text of the first error after a peer ended the transport without a
/// close_notify.
pub const UNEXPECTED_EOF_WHILE_READING: &str =
    "[SSL: UNEXPECTED_EOF_WHILE_READING] EOF occurred in violation of protocol";

/// What the text of a certificate verification error starts with. The rest is
/// its `verify_message`.
const CERTIFICATE_VERIFY_FAILED: &str =
    "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: ";

/// The `verify_message` of a certificate verification error with this text.
#[inline(never)]
pub fn certificate_error_verify_message(message: &str) -> &str {
    message
        .strip_prefix(CERTIFICATE_VERIFY_FAILED)
        .unwrap_or(message)
}

fn certificate_verify_error(verify_code: i32, verify_message: String) -> (i32, String) {
    (
        TLS_ERROR_CERT_VERIFY_BASE + verify_code,
        format!("{CERTIFICATE_VERIFY_FAILED}{verify_message}"),
    )
}

fn rustls_protocol_error(error: rustls::Error) -> (i32, String) {
    if let rustls::Error::InvalidCertificate(certificate_error) = &error {
        let (verify_code, verify_message) = certificate_error_details(certificate_error);
        return certificate_verify_error(verify_code, verify_message);
    }
    if let rustls::Error::AlertReceived(alert) = &error {
        let description = u8::from(*alert);
        let message = match alert_reason(description) {
            Some(reason) => {
                // `SSL_str_reasons`: the text of every one of these follows
                // from its name.
                let text = reason.to_ascii_lowercase().replace('_', " ");
                let text = match text.strip_prefix("sslv3 ") {
                    Some(rest) => format!("ssl/tls {rest}"),
                    None => text,
                };
                format!("[SSL: {reason}] {text}")
            }
            None => format!(
                "[SSL] unknown error ({:#x})",
                (ERR_LIB_SSL << 23) | (SSL_AD_REASON_OFFSET + u32::from(description))
            ),
        };
        return (TLS_ERROR_SSL, message);
    }
    if let rustls::Error::PeerIncompatible(incompatible) = &error {
        use rustls::PeerIncompatible::*;
        match incompatible {
            NoCipherSuitesInCommon => return reason_error("NO_SHARED_CIPHER"),
            Tls12NotOffered | Tls12NotOfferedOrEnabled | SupportedVersionsExtensionRequired => {
                return reason_error("UNSUPPORTED_PROTOCOL");
            }
            _ => {}
        }
    }
    if matches!(error, rustls::Error::NoCertificatesPresented) {
        return (
            TLS_ERROR_SSL,
            "[SSL: PEER_DID_NOT_RETURN_A_CERTIFICATE] peer did not return a certificate"
                .to_string(),
        );
    }
    rustls_error(error)
}

/// The reason that `ssl3_read_bytes` and the record methods raise for a record
/// that is not acceptable, or `None` when the error is not about the record.
/// `record` starts with the header of the refused record; `version` is `None`
/// until a peer's hello was processed.
fn record_reason(
    error: &rustls::Error,
    record: &[u8],
    version: Option<rustls::ProtocolVersion>,
    handshaking: bool,
) -> Option<&'static str> {
    use rustls::{ContentType, Error, InvalidMessage};
    let foreign_version = record.get(1).is_some_and(|major| *major != 3);
    let protected = version == Some(rustls::ProtocolVersion::TLSv1_3) || !handshaking;
    Some(match error {
        Error::InvalidMessage(
            InvalidMessage::InvalidContentType | InvalidMessage::UnknownProtocolVersion,
        ) => match version {
            // `tls_any_validate_record_header`.
            None if foreign_version => {
                if [&b"GET "[..], b"POST ", b"HEAD ", b"PUT "]
                    .iter()
                    .any(|method| record.starts_with(method))
                {
                    "HTTP_REQUEST"
                } else if record.starts_with(b"CONNE") {
                    "HTTPS_PROXY_REQUEST"
                } else {
                    "WRONG_VERSION_NUMBER"
                }
            }
            None => "UNEXPECTED_MESSAGE",
            Some(_) if protected || foreign_version => "RECORD_LAYER_FAILURE",
            Some(_) => "UNEXPECTED_RECORD",
        },
        Error::InvalidMessage(
            InvalidMessage::MessageTooLarge | InvalidMessage::InvalidEmptyPayload,
        )
        | Error::DecryptError
        | Error::PeerSentOversizedRecord => "RECORD_LAYER_FAILURE",
        Error::InappropriateMessage {
            got_type: ContentType::ApplicationData,
            ..
        } if version.is_some() && !protected => "UNEXPECTED_RECORD",
        Error::InappropriateMessage { .. } | Error::InappropriateHandshakeMessage { .. } => {
            "UNEXPECTED_MESSAGE"
        }
        _ => return None,
    })
}

/// `SSL_AD_NO_ALERT`: a peer that does not speak TLS is not sent an alert.
fn is_answered_with_alert(reason: Option<&str>) -> bool {
    !matches!(
        reason,
        Some("HTTP_REQUEST" | "HTTPS_PROXY_REQUEST" | "WRONG_VERSION_NUMBER")
    )
}

/// The record of a fatal alert that is not protected.
fn fatal_alert(description: u8) -> [u8; 7] {
    [21, 3, 3, 0, 2, 2, description]
}

/// `[SSL: REASON] text`, with the text that `SSL_str_reasons` has for most
/// reasons: the name in lower case.
fn reason_error(reason: &str) -> (i32, String) {
    let text = reason.to_ascii_lowercase().replace('_', " ");
    (TLS_ERROR_SSL, format!("[SSL: {reason}] {text}"))
}

fn certificate_verify_message(code: i32) -> &'static str {
    match code {
        10 => "certificate has expired",
        9 => "certificate is not yet valid",
        23 => "certificate revoked",
        2 => "unable to get issuer certificate",
        18 => "self-signed certificate",
        19 => "self-signed certificate in certificate chain",
        20 => "unable to get local issuer certificate",
        85 => "Missing Authority Key Identifier",
        7 => "certificate signature failure",
        62 => "hostname mismatch",
        25 => "path length constraint exceeded",
        26 => "unsuitable certificate purpose",
        5 => "unable to decode certificate",
        34 => "unhandled critical extension",
        3 => "unable to get certificate CRL",
        8 => "CRL signature failure",
        11 => "CRL is not yet valid",
        12 => "CRL has expired",
        35 => "key usage does not include CRL signing",
        36 => "unhandled critical CRL extension",
        44 => "different CRL scope",
        47 => "permitted subtree violation",
        48 => "excluded subtree violation",
        53 => "unsupported or invalid name syntax",
        50 => "application verification failure",
        79 => "invalid CA certificate",
        _ => "certificate verify failed",
    }
}

pub struct TlsConnection {
    inner: Option<rustls::Connection>,
    acceptor: Option<rustls::server::Acceptor>,
    accepted: Option<rustls::server::Accepted>,
    /// `SSL.peer_ciphers`: the cipher suites of the client's hello.
    peer_ciphers: Option<Vec<u16>>,
    pending_tls: Vec<u8>,
    pending_tls_start: usize,
    verified_chain_builder: Option<Arc<VerifiedChainBuilder>>,
    verified_chain: Option<Vec<Vec<u8>>>,
    verified_chain_computed: bool,
    verified_root_taken: bool,
    #[cfg(feature = "host_env")]
    msg_state: msg::MsgState,
    #[cfg(not(feature = "host_env"))]
    incoming_observer: TlsRecordObserver,
    #[cfg(not(feature = "host_env"))]
    outgoing_observer: TlsRecordObserver,
    message_events: Vec<TlsMessageEvent>,
    #[cfg(not(feature = "host_env"))]
    tls12_handshake_transcript: Vec<u8>,
    key_log: Arc<CapturingKeyLog>,
    tls_unique: Option<Vec<u8>>,
    pending_received_tls: Vec<u8>,
    pending_received_tls_start: usize,
    client_config: Option<Arc<rustls::ClientConfig>>,
    policy_identity: Arc<()>,
    client_session_store: Option<Arc<CapturingClientSessionStore>>,
    previous_session: Option<NativeSession>,
    context_identity: usize,
    server_context: *const Context,
    server_hit_counted: bool,
    /// `SSL_RECEIVED_SHUTDOWN`: a fatal alert from the peer ends the
    /// session, and every later operation answers from that state rather
    /// than from the wire.  rustls latches the same fact inside
    /// `process_new_packets`, but only a call that consumed fresh
    /// ciphertext reaches it, so the latch is kept here too.
    peer_sent_fatal_alert: bool,
    /// `ossl_statem_set_error`: the handshake or a record failed. The
    /// connection does not recover, and no later operation may wait for the
    /// peer.
    failed: bool,
    /// OpenSSL's `SSL_RECEIVED_SHUTDOWN` is sticky for the lifetime of the
    /// connection.  rustls reports `peer_has_closed()` on the `IoState`
    /// returned while the close_notify record is processed; a later
    /// `process_new_packets()` call need not report that historical event.
    /// Keep the state on the connection, where OpenSSL/PyPy keep it.
    peer_sent_close_notify: bool,
    /// OpenSSL `RECORD_LAYER.wnum`: how much of the current write is on the
    /// transport. A write that raised is repeated by the caller with the same
    /// data, and goes on from here.
    write_sent: usize,
    /// OpenSSL `RECORD_LAYER.wpend_tot`: the plaintext length of the record
    /// that is made but not known to be on the transport.
    write_pending: usize,
}

impl TlsConnection {
    fn observe_records(&mut self, write: bool, bytes: &[u8]) {
        #[cfg(feature = "host_env")]
        {
            for event in self.msg_state.observe(write, bytes) {
                self.message_events.push(TlsMessageEvent {
                    write,
                    version: event.version as u16,
                    content_type: event.content_type as u16,
                    message_type: event.msg_type as u16,
                    data: event.data,
                });
            }
        }
        #[cfg(not(feature = "host_env"))]
        {
            let observer = if write {
                &mut self.outgoing_observer
            } else {
                &mut self.incoming_observer
            };
            observer.observe(
                bytes,
                write,
                &mut self.message_events,
                &mut self.tls12_handshake_transcript,
            );
        }
    }

    /// What `SSL_get_error` tells about an operation on a connection that
    /// failed before.
    fn reject_if_failed(&self) -> TlsResult<()> {
        if self.peer_sent_fatal_alert {
            return Err((
                TLS_ERROR_ZERO_RETURN,
                "TLS/SSL connection has been closed (EOF)".to_string(),
            ));
        }
        if self.failed {
            return Err((
                TLS_ERROR_EOF,
                "EOF occurred in violation of protocol".to_string(),
            ));
        }
        Ok(())
    }

    fn active_mut(&mut self) -> TlsResult<&mut rustls::Connection> {
        self.inner.as_mut().ok_or_else(|| {
            (
                TLS_ERROR_WANT_READ,
                "TLS server handshake is waiting for ClientHello configuration".to_string(),
            )
        })
    }

    fn fill_pending_tls(&mut self) -> TlsResult<()> {
        if self.pending_tls_start == self.pending_tls.len() {
            self.pending_tls.clear();
            self.pending_tls_start = 0;
        }
        if self.inner.is_none() {
            return Ok(());
        }
        self.write_pending_tls()?;
        self.capture_tls_unique();
        Ok(())
    }

    /// Move every record rustls has queued for the peer into `pending_tls`.
    fn write_pending_tls(&mut self) -> TlsResult<()> {
        loop {
            let before = self.pending_tls.len();
            {
                let Some(inner) = self.inner.as_mut() else {
                    return Ok(());
                };
                if !inner.wants_write() {
                    break;
                }
                inner
                    .write_tls(&mut self.pending_tls)
                    .map_err(rustls_error)?;
                if self.pending_tls.len() == before {
                    break;
                }
            }
            let chunk = self.pending_tls[before..].to_vec();
            self.observe_records(true, &chunk);
        }
        Ok(())
    }

    fn compact_received_tls(&mut self) {
        if self.pending_received_tls_start == self.pending_received_tls.len() {
            self.pending_received_tls.clear();
            self.pending_received_tls_start = 0;
        } else if self.pending_received_tls_start >= 16 * 1024 {
            self.pending_received_tls
                .drain(..self.pending_received_tls_start);
            self.pending_received_tls_start = 0;
        }
    }

    /// Feed as much queued ciphertext as rustls can currently accept.  Its
    /// plaintext queue intentionally applies backpressure at 16 KiB, so an
    /// unread tail remains owned by this connection until Python drains data.
    fn process_received_tls(&mut self) -> TlsResult<()> {
        loop {
            if self.pending_received_tls_start == self.pending_received_tls.len() {
                self.compact_received_tls();
                return Ok(());
            }
            // `wants_read` covers two refusals: plaintext backpressure, and an
            // outgoing flight still queued before application data may flow,
            // which is the state a client is in between its ChangeCipherSpec
            // and its Finished.  The corresponding `read_tls` failure carries
            // only an unstable message string.  Moving the flight out lifts the
            // second refusal, so records that arrived together are processed
            // together, and an error in them is the error of this receive.
            if self.inner.as_ref().is_some_and(|inner| !inner.wants_read()) {
                self.write_pending_tls()?;
            }
            let Some(inner) = self.inner.as_mut() else {
                return Ok(());
            };
            // The untouched tail waits for `connection_read_plain` to drain the
            // plaintext.
            if !inner.wants_read() {
                return Ok(());
            }
            let mut cursor =
                Cursor::new(&self.pending_received_tls[self.pending_received_tls_start..]);
            let read = match inner.read_tls(&mut cursor) {
                Ok(0) => return Ok(()),
                Ok(read) => read,
                Err(error) => return Err(rustls_error(error)),
            };
            let record = self.pending_received_tls_start;
            self.pending_received_tls_start += read;
            let processed = {
                let verifier = self
                    .verified_chain_builder
                    .as_ref()
                    .filter(|_| inner.is_handshaking());
                let _verification = verifier.map(|verifier| verifier.verification.lock());
                let processed = inner.process_new_packets();
                let code = verifier.map_or(0, |verifier| {
                    verifier.verify_result.swap(0, Ordering::Relaxed)
                });
                if let Some(verifier) = verifier {
                    let path = std::mem::take(&mut *verifier.verified_path.lock());
                    if !path.is_empty() {
                        self.verified_chain = Some(path);
                    }
                }
                processed.map_err(|error| (error, code))
            };
            match processed {
                Ok(state) => self.peer_sent_close_notify |= state.peer_has_closed(),
                Err((error, verify_result)) => {
                    self.failed = true;
                    self.peer_sent_fatal_alert |= matches!(error, rustls::Error::AlertReceived(_));
                    let reason = record_reason(
                        &error,
                        &self.pending_received_tls[record..],
                        inner.protocol_version(),
                        inner.is_handshaking(),
                    );
                    if !is_answered_with_alert(reason) {
                        // rustls reads during a handshake only when it has
                        // nothing to send, so this is its alert alone.
                        inner
                            .write_tls(&mut std::io::sink())
                            .map_err(rustls_error)?;
                    }
                    // Nothing is read after an error.
                    self.pending_received_tls.clear();
                    self.pending_received_tls_start = 0;
                    return Err(match reason {
                        _ if verify_result != 0 => certificate_verify_error(
                            verify_result,
                            certificate_verify_message(verify_result).to_string(),
                        ),
                        Some(reason) => reason_error(reason),
                        None => rustls_protocol_error(error),
                    });
                }
            }
            self.note_server_resumption();
            self.compact_received_tls();
        }
    }

    fn note_server_resumption(&mut self) {
        if self.server_hit_counted || self.server_context.is_null() {
            return;
        }
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        if inner.is_handshaking() {
            return;
        }
        if inner.handshake_kind() == Some(rustls::HandshakeKind::Resumed) {
            unsafe { &*self.server_context }
                .session_hits
                .fetch_add(1, Ordering::Relaxed);
        }
        self.server_hit_counted = true;
    }

    fn capture_verified_chain(&mut self) {
        if self.verified_chain_computed {
            return;
        }
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        if inner.is_handshaking() {
            return;
        }
        self.verified_chain_computed = true;
        // PyPy/OpenSSL's SSL_get0_verified_chain returns NULL for a resumed
        // TLS 1.2 connection even though SSL_get_peer_cert_chain retains the
        // peer certificate list from the session.
        if inner.handshake_kind() == Some(rustls::HandshakeKind::Resumed) {
            return;
        }
        let (Some(builder), Some(peer_chain)) = (
            self.verified_chain_builder.as_ref(),
            inner.peer_certificates(),
        ) else {
            return;
        };
        // A chain that nobody verified is the one that the peer sent.
        if builder.purpose == CertificatePurpose::Unverified {
            self.verified_chain = Some(peer_chain.iter().map(|der| der.to_vec()).collect());
        }
    }

    fn capture_tls_unique(&mut self) {
        if self.tls_unique.is_some() {
            return;
        }
        #[cfg(not(feature = "host_env"))]
        if !(self.incoming_observer.encrypted || self.outgoing_observer.encrypted) {
            return;
        }
        let Some(inner) = self.inner.as_ref() else {
            return;
        };
        // rustls can report `handshake_kind() == Full` as soon as the
        // ServerHello flight is processed, while `is_handshaking()` is still
        // true and ClientKeyExchange has not been written. Capturing then
        // freezes a client transcript that is missing CKE, so the two peers
        // derive different RFC 5929 bindings.
        if inner.is_handshaking() {
            return;
        }
        if inner.protocol_version() != Some(rustls::ProtocolVersion::TLSv1_2) {
            return;
        }
        let Some(handshake_kind) = inner.handshake_kind() else {
            return;
        };
        let Some(suite) = inner.negotiated_cipher_suite() else {
            return;
        };
        let secret = self.key_log.tls12_master_secret.lock().clone();
        let Some(secret) = secret else {
            return;
        };
        #[cfg(feature = "host_env")]
        {
            let server_side = matches!(inner, rustls::Connection::Server(_));
            self.tls_unique = msg::tls12_unique(
                suite,
                &secret,
                self.msg_state.transcript(),
                server_side,
                handshake_kind == rustls::HandshakeKind::Resumed,
            );
        }
        #[cfg(not(feature = "host_env"))]
        {
            let sha384 = matches!(
                suite.suite(),
                rustls::CipherSuite::TLS_ECDHE_ECDSA_WITH_AES_256_GCM_SHA384
                    | rustls::CipherSuite::TLS_ECDHE_RSA_WITH_AES_256_GCM_SHA384
            );
            let label = if handshake_kind == rustls::HandshakeKind::Resumed {
                b"server finished".as_slice()
            } else {
                b"client finished".as_slice()
            };
            self.tls_unique = Some(tls12_finished(
                &secret,
                &self.tls12_handshake_transcript,
                label,
                sha384,
            ));
            self.tls12_handshake_transcript.clear();
        }
        // Do not retain key material or the handshake transcript once the
        // RFC 5929 binding has been derived.
        self.key_log.tls12_master_secret.lock().take();
    }

    fn process_acceptor_tls(&mut self) -> TlsResult<()> {
        loop {
            if self.pending_received_tls_start == self.pending_received_tls.len() {
                self.compact_received_tls();
                return Ok(());
            }
            let acceptor = self.acceptor.as_mut().ok_or_else(|| {
                (
                    TLS_ERROR_SSL,
                    "[SSL] server acceptor is no longer available".to_string(),
                )
            })?;
            let mut cursor =
                Cursor::new(&self.pending_received_tls[self.pending_received_tls_start..]);
            let read = acceptor.read_tls(&mut cursor).map_err(rustls_error)?;
            if read == 0 {
                return Ok(());
            }
            let record = self.pending_received_tls_start;
            self.pending_received_tls_start += read;
            match acceptor.accept() {
                Ok(Some(accepted)) => {
                    let hello = accepted.client_hello();
                    let ciphers = hello.cipher_suites().iter();
                    self.peer_ciphers = Some(ciphers.map(|suite| u16::from(*suite)).collect());
                    self.accepted = Some(accepted);
                    self.acceptor = None;
                    self.compact_received_tls();
                    return Ok(());
                }
                Ok(None) => self.compact_received_tls(),
                Err((error, mut alert)) => {
                    let reason =
                        record_reason(&error, &self.pending_received_tls[record..], None, true);
                    let mut chunk = Vec::new();
                    if reason == Some("UNEXPECTED_MESSAGE") {
                        // rustls leaves this alert to its caller.
                        chunk.extend_from_slice(&fatal_alert(10));
                    } else if is_answered_with_alert(reason) {
                        alert.write_all(&mut chunk).map_err(rustls_error)?;
                    }
                    self.pending_tls.extend_from_slice(&chunk);
                    self.observe_records(true, &chunk);
                    self.acceptor = None;
                    self.failed = true;
                    return Err(reason.map_or_else(|| rustls_protocol_error(error), reason_error));
                }
            }
        }
    }
}

/// Create one rustls state machine. It has no knowledge of Python sockets or
/// BIO objects; the interpreter owns transport policy and explicitly moves TLS
/// records through the primitive functions below.
#[inline(never)]
pub unsafe fn connection_new(
    context: *const Context,
    server_side: bool,
    server_hostname: Option<&str>,
    session: *const NativeSession,
) -> NativeResult<*mut TlsConnection> {
    ensure_provider();
    let context = unsafe { &*context };
    let policy_identity = context.policy_identity.read().clone();
    if server_side && context.protocol == PROTOCOL_TLS_CLIENT {
        return Err((
            0,
            "Cannot create a server socket with a PROTOCOL_TLS_CLIENT context".to_string(),
        ));
    }
    if !server_side && context.protocol == PROTOCOL_TLS_SERVER {
        return Err((
            0,
            "Cannot create a client socket with a PROTOCOL_TLS_SERVER context".to_string(),
        ));
    }
    let mut retained_client_config = None;
    let mut retained_client_store = None;
    let key_log = Arc::new(CapturingKeyLog::new(context.key_log_file.clone()));
    let (connection, acceptor, verified_chain_builder) = if server_side {
        (None, Some(rustls::server::Acceptor::default()), None)
    } else {
        let name = match server_hostname {
            Some(hostname) => rustls::pki_types::ServerName::try_from(hostname.to_string())
                .map_err(|error| (0, format!("invalid server hostname: {error}")))?,
            None => rustls::pki_types::ServerName::IpAddress(
                std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST).into(),
            ),
        };
        let store = Arc::new(CapturingClientSessionStore::new(name.clone()));
        let (mut config, verified_chain_builder) = if session.is_null() {
            let (config, builder) = client_config(context)?;
            (config, builder)
        } else {
            let session = unsafe { &*session };
            if session.context_identity != context.identity {
                return Err((0, "Session refers to a different SSLContext.".to_string()));
            }
            // RustPython's reusable_session filter: reuse the saved verifier
            // and credentials only for the same policy and hostname. capath
            // trust can change on disk independently of the context identity.
            if context.capaths.is_empty()
                && Arc::ptr_eq(&session.policy_identity, &policy_identity)
                && session.server_name == name
                && session.has_ticket
            {
                session
                    .session_store
                    .transfer_session(&store, &name, session.kind);
                (
                    (*session.config).clone(),
                    session.verified_chain_builder.clone(),
                )
            } else {
                client_config(context)?
            }
        };
        config.resumption = rustls::client::Resumption::store(store.clone());
        config.key_log = key_log.clone();
        let config = Arc::new(config);
        retained_client_config = Some(config.clone());
        retained_client_store = Some(store);
        (
            Some(rustls::Connection::Client(
                rustls::ClientConnection::new(config, name).map_err(rustls_error)?,
            )),
            None,
            Some(verified_chain_builder),
        )
    };
    Ok(Box::into_raw(Box::new(TlsConnection {
        inner: connection,
        acceptor,
        accepted: None,
        peer_ciphers: None,
        pending_tls: Vec::new(),
        pending_tls_start: 0,
        verified_chain_builder,
        verified_chain: None,
        verified_chain_computed: false,
        verified_root_taken: false,
        #[cfg(feature = "host_env")]
        msg_state: msg::MsgState::default(),
        #[cfg(not(feature = "host_env"))]
        incoming_observer: TlsRecordObserver::default(),
        #[cfg(not(feature = "host_env"))]
        outgoing_observer: TlsRecordObserver::default(),
        message_events: Vec::new(),
        #[cfg(not(feature = "host_env"))]
        tls12_handshake_transcript: Vec::new(),
        key_log,
        tls_unique: None,
        pending_received_tls: Vec::new(),
        pending_received_tls_start: 0,
        client_config: retained_client_config,
        policy_identity,
        client_session_store: retained_client_store,
        previous_session: unsafe { session.as_ref() }.cloned(),
        context_identity: context.identity,
        server_context: std::ptr::null(),
        server_hit_counted: false,
        peer_sent_fatal_alert: false,
        failed: false,
        peer_sent_close_notify: false,
        write_sent: 0,
        write_pending: 0,
    })))
}

/// # Safety
/// `connection` must be null or a live pointer returned by `connection_new`.
#[inline(never)]
pub unsafe fn connection_free(connection: *mut TlsConnection) {
    if !connection.is_null() {
        unsafe { drop(Box::from_raw(connection)) };
    }
}

/// Feed encrypted TLS records into rustls and process every complete packet.
/// Returns the number of bytes accepted from `data`.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_receive_tls(
    connection: *mut TlsConnection,
    data: &[u8],
) -> TlsResult<usize> {
    let connection = unsafe { &mut *connection };
    connection.observe_records(false, data);
    connection.pending_received_tls.extend_from_slice(data);
    if connection.inner.is_none() {
        if connection.accepted.is_some() {
            return Ok(data.len());
        }
        connection.process_acceptor_tls()?;
        return Ok(data.len());
    }

    connection.process_received_tls()?;
    connection.capture_verified_chain();
    connection.capture_tls_unique();
    Ok(data.len())
}

/// Whether a server-side connection has parsed ClientHello and is waiting for
/// the interpreter to run the Python SNI callback and choose a context.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_waiting_for_server_config(connection: *const TlsConnection) -> bool {
    unsafe { (&*connection).accepted.is_some() }
}

/// The SNI DNS name from the accepted ClientHello.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_server_name(connection: *const TlsConnection) -> Option<String> {
    unsafe { (&*connection).accepted.as_ref() }
        .and_then(|accepted| accepted.client_hello().server_name().map(ToOwned::to_owned))
}

/// Resume an accepted server ClientHello with the context selected by the
/// Python SNI callback.
///
/// # Safety
/// Both pointers must refer to live native values.
#[inline(never)]
pub unsafe fn connection_accept_server(
    connection: *mut TlsConnection,
    context: *const Context,
) -> TlsResult<()> {
    let connection = unsafe { &mut *connection };
    let accepted = connection.accepted.take().ok_or_else(|| {
        (
            TLS_ERROR_SSL,
            "[SSL] no accepted ClientHello is waiting for configuration".to_string(),
        )
    })?;
    connection
        .key_log
        .set_sink(unsafe { &*context }.key_log_file.clone());
    let (mut config, verified_chain_builder) = server_config(unsafe { &*context })?;
    config.key_log = connection.key_log.clone();
    if !config.alpn_protocols.is_empty()
        && let Some(offered) = accepted.client_hello().alpn()
        && !offered
            .into_iter()
            .any(|protocol| config.alpn_protocols.iter().any(|known| known == protocol))
    {
        // OpenSSL completes a handshake without ALPN when both peers offered
        // ALPN but their lists are disjoint. rustls defaults to a fatal
        // no_application_protocol alert, so clear only this connection's
        // immutable config in the disjoint case.
        config.alpn_protocols.clear();
    }
    let refusal = HelloRefusal::new(unsafe { &*context }, &config, &accepted.client_hello());
    let config = Arc::new(config);
    match accepted.into_connection(config) {
        Ok(server) => {
            connection.inner = Some(rustls::Connection::Server(server));
            connection.verified_chain_builder = verified_chain_builder;
            connection.verified_chain = None;
            connection.verified_chain_computed = false;
            connection.verified_root_taken = false;
            connection.tls_unique = None;
            connection.server_context = context;
            unsafe { &*context }
                .accept_count
                .fetch_add(1, Ordering::Relaxed);
            connection.process_received_tls()?;
            connection.capture_verified_chain();
            connection.capture_tls_unique();
            Ok(())
        }
        Err((error, mut alert)) => {
            connection.failed = true;
            let (error, alert) = match error {
                // The certificate resolver had no key.
                rustls::Error::General(_) => {
                    let (reason, description) = refusal.certificate;
                    (reason_error(reason), fatal_alert(description).to_vec())
                }
                error => {
                    let mut records = Vec::new();
                    alert
                        .write_all(&mut records)
                        .map_err(|error| (0, format!("[SSL] cannot write TLS records: {error}")))?;
                    let error = match error {
                        rustls::Error::PeerIncompatible(
                            rustls::PeerIncompatible::NoKxGroupsInCommon,
                        ) => reason_error(refusal.group),
                        error => rustls_protocol_error(error),
                    };
                    (error, records)
                }
            };
            connection.pending_tls.extend_from_slice(&alert);
            connection.observe_records(true, &alert);
            Err(error)
        }
    }
}

/// Reject an accepted ClientHello with a caller-selected fatal TLS alert.
/// Alerts at this stage are plaintext TLS records by protocol definition.
///
/// # Safety
/// `connection` must point to a live connection waiting for server config.
#[inline(never)]
pub unsafe fn connection_reject_server(
    connection: *mut TlsConnection,
    alert_description: u8,
) -> TlsResult<()> {
    let connection = unsafe { &mut *connection };
    if connection.accepted.take().is_none() {
        return Err((
            TLS_ERROR_SSL,
            "[SSL] no accepted ClientHello is waiting for rejection".to_string(),
        ));
    }
    let alert = fatal_alert(alert_description);
    connection.failed = true;
    connection.pending_tls.extend_from_slice(&alert);
    connection.observe_records(true, &alert);
    Ok(())
}

/// Drain protocol events observed since the previous call.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_take_message_events(
    connection: *mut TlsConnection,
) -> Vec<TlsMessageEvent> {
    std::mem::take(unsafe { &mut (&mut *connection).message_events })
}

/// Return RFC 5929 `tls-unique` for a completed TLS 1.2 handshake.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_tls_unique(connection: *mut TlsConnection) -> Option<Vec<u8>> {
    let connection = unsafe { &mut *connection };
    connection.capture_tls_unique();
    connection.tls_unique.clone()
}

/// Return, once, the trust anchor selected from an OpenSSL-style lazy CA
/// directory after a successful client handshake.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_take_verified_root(connection: *mut TlsConnection) -> Option<Vec<u8>> {
    let connection = unsafe { &mut *connection };
    connection.capture_verified_chain();
    if connection.verified_root_taken {
        return None;
    }
    let root = connection.verified_chain.as_ref()?.last()?;
    let builder = connection.verified_chain_builder.as_ref()?;
    let root = builder
        .deferred_roots
        .iter()
        .find(|candidate| *candidate == root)?
        .clone();
    connection.verified_root_taken = true;
    Some(root)
}

/// Drain all currently generated encrypted TLS records.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_take_tls(connection: *mut TlsConnection) -> TlsResult<Vec<u8>> {
    let connection = unsafe { &mut *connection };
    connection.fill_pending_tls()?;
    let output = connection.pending_tls[connection.pending_tls_start..].to_vec();
    connection.pending_tls.clear();
    connection.pending_tls_start = 0;
    Ok(output)
}

/// Copy, but do not consume, generated TLS records. Socket transports use
/// this together with `connection_consume_tls` so partial non-blocking sends
/// cannot lose bytes already drained from rustls.
#[inline(never)]
pub unsafe fn connection_peek_tls(connection: *mut TlsConnection) -> TlsResult<Vec<u8>> {
    let connection = unsafe { &mut *connection };
    connection.fill_pending_tls()?;
    Ok(connection.pending_tls[connection.pending_tls_start..].to_vec())
}

#[inline(never)]
pub unsafe fn connection_consume_tls(connection: *mut TlsConnection, count: usize) {
    let connection = unsafe { &mut *connection };
    connection.pending_tls_start =
        (connection.pending_tls_start + count).min(connection.pending_tls.len());
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_is_handshaking(connection: *const TlsConnection) -> bool {
    unsafe { (&*connection).inner.as_ref() }.is_none_or(|inner| inner.is_handshaking())
}

/// Whether the handshake or a record failed, on either side.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_has_failed(connection: *const TlsConnection) -> bool {
    unsafe { (*connection).failed }
}

/// The error of a handshake on a connection that failed before.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_reject_if_failed(connection: *const TlsConnection) -> TlsResult<()> {
    unsafe { &*connection }.reject_if_failed()
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_wants_read(connection: *const TlsConnection) -> bool {
    let connection = unsafe { &*connection };
    connection
        .inner
        .as_ref()
        .map_or(connection.acceptor.is_some(), |inner| inner.wants_read())
}

/// `SSL3_RT_MAX_PLAIN_LENGTH`.
const MAX_PLAIN_LENGTH: usize = 16384;

/// Make the next record of a write of `data`, unless the previous one is
/// still pending. The caller puts the record on the transport and then calls
/// [`connection_record_written`].
///
/// `data` may be longer than in the call that raised, not shorter than what
/// was taken from it (`ssl3_write_bytes`).
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_write_record(
    connection: *mut TlsConnection,
    data: &[u8],
) -> TlsResult<()> {
    use std::io::Write;
    let connection = unsafe { &mut *connection };
    connection.reject_if_failed()?;
    let rest = data
        .get(connection.write_sent..)
        .filter(|rest| rest.len() >= connection.write_pending)
        .ok_or_else(|| (TLS_ERROR_SSL, "[SSL: BAD_LENGTH] bad length".to_string()))?;
    if connection.write_pending != 0 || rest.is_empty() {
        return Ok(());
    }
    let record = &rest[..rest.len().min(MAX_PLAIN_LENGTH)];
    let written = connection
        .active_mut()?
        .writer()
        .write(record)
        .map_err(rustls_error)?;
    if written == 0 {
        return Err((
            TLS_ERROR_WANT_WRITE,
            "The operation did not complete (write)".to_string(),
        ));
    }
    connection.write_pending = written;
    Ok(())
}

/// Whether the record of a write that could not finish waits for the transport.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_record_is_pending(connection: *const TlsConnection) -> bool {
    unsafe { (*connection).write_pending != 0 }
}

/// Account for a record that is on the transport. True when that was the last
/// one of a write of `length` bytes.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_record_written(connection: *mut TlsConnection, length: usize) -> bool {
    let connection = unsafe { &mut *connection };
    connection.write_sent += std::mem::take(&mut connection.write_pending);
    let done = connection.write_sent >= length;
    if done {
        connection.write_sent = 0;
    }
    done
}

/// The destination of a read of up to `size` bytes. A size that no allocator
/// can satisfy raises rather than aborting, and `connection_read_plain` does
/// not grow the buffer. Reserving does not write to the memory.
#[inline(never)]
pub fn read_buffer(size: usize) -> TlsResult<Vec<u8>> {
    let mut output = Vec::new();
    if output.try_reserve_exact(size).is_err() {
        return Err((TLS_ERROR_NO_MEMORY, String::new()));
    }
    Ok(output)
}

/// Move up to `size` bytes of plaintext into `output`, a buffer that
/// [`read_buffer`] made for that size.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_read_plain(
    connection: *mut TlsConnection,
    size: usize,
    output: &mut Vec<u8>,
) -> TlsResult<()> {
    use std::io::Read;
    let connection = unsafe { &mut *connection };
    if !connection.failed {
        connection.process_received_tls()?;
    } else if connection.inner.is_none() {
        connection.reject_if_failed()?;
    }
    let active = connection.active_mut()?;
    // `SSL_read` writes the plaintext it has and leaves the rest of the
    // destination alone, so only that much is initialized: the caller asks
    // again after every record, and `size` may be a whole download.  The one
    // byte lets the reader tell an open connection from a closed one.
    let buffered = match active.process_new_packets() {
        Ok(state) => state.plaintext_bytes_to_read().max(1),
        Err(_) => size,
    };
    output.clear();
    output.resize(size.min(buffered), 0);
    let result = active.reader().read(output);
    output.truncate(*result.as_ref().unwrap_or(&0));
    match result {
        // A clean close_notify is EOF at the Python stream layer. CPython's
        // SSL_read wrapper returns b"" here; SSLZeroReturnError is reserved
        // for lower-level error reporting paths, not ordinary recv().
        Ok(0) => {
            // `Read::read` answers `Ok(0)` for an empty buffer whatever the
            // connection holds, so a zero-length request is not that
            // observation and must not record a close the peer never sent.
            if size != 0 {
                connection.peer_sent_close_notify = true;
            }
            Ok(())
        }
        Ok(_) => Ok(()),
        // A session the peer ended with a fatal alert has no more plaintext
        // coming, and `SSL_read` answers `SSL_ERROR_ZERO_RETURN` from
        // `SSL_RECEIVED_SHUTDOWN` rather than asking the transport again.
        // rustls' reader reports `WouldBlock` for both, so without the latch
        // the caller goes back to the socket and reports whatever it finds
        // there instead of the alert.
        Err(error)
            if error.kind() == std::io::ErrorKind::WouldBlock
                && connection.peer_sent_fatal_alert =>
        {
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock && connection.failed => {
            connection.reject_if_failed()
        }
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => Err((
            TLS_ERROR_WANT_READ,
            "The operation did not complete (read)".to_string(),
        )),
        Err(error) if error.kind() == std::io::ErrorKind::UnexpectedEof => {
            Err((TLS_ERROR_EOF, UNEXPECTED_EOF_WHILE_READING.to_string()))
        }
        Err(error) => Err(rustls_error(error)),
    }
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_send_close_notify(connection: *mut TlsConnection) {
    if let Some(inner) = unsafe { (&mut *connection).inner.as_mut() } {
        inner.send_close_notify();
    }
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_pending_plaintext(connection: *mut TlsConnection) -> usize {
    unsafe { (&mut *connection).inner.as_mut() }
        .and_then(|inner| inner.process_new_packets().ok())
        .map(|state| state.plaintext_bytes_to_read())
        .unwrap_or(0)
}

/// Whether the peer has answered a close_notify of ours. Plaintext that nobody
/// read ends the connection: `ssl3_read_bytes` refuses application data once
/// `SSL_shutdown` reads for the answer.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_shutdown_answered(connection: *mut TlsConnection) -> TlsResult<bool> {
    let unread = unsafe { connection_pending_plaintext(connection) };
    if unread != 0 {
        use std::io::Read;
        let connection = unsafe { &mut *connection };
        connection.failed = true;
        let active = connection.active_mut()?;
        active
            .reader()
            .read_exact(&mut vec![0; unread])
            .map_err(rustls_error)?;
        return Err(reason_error("APPLICATION_DATA_AFTER_CLOSE_NOTIFY"));
    }
    Ok(unsafe { connection_peer_closed(connection) })
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
unsafe fn connection_peer_closed(connection: *mut TlsConnection) -> bool {
    let connection = unsafe { &mut *connection };
    if connection.peer_sent_close_notify {
        return true;
    }
    let closed = connection
        .inner
        .as_mut()
        .and_then(|inner| inner.process_new_packets().ok())
        .is_some_and(|state| state.peer_has_closed());
    connection.peer_sent_close_notify |= closed;
    connection.peer_sent_close_notify
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_alpn(connection: *const TlsConnection) -> Option<Vec<u8>> {
    unsafe { (&*connection).inner.as_ref() }
        .and_then(|inner| inner.alpn_protocol())
        .map(ToOwned::to_owned)
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_version(connection: *const TlsConnection) -> Option<&'static str> {
    // `SSL_is_init_finished` is false after an error too.
    let connection = unsafe { &*connection };
    let inner = connection.inner.as_ref()?;
    if inner.is_handshaking() || connection.failed {
        return None;
    }
    protocol_version_name(inner)
}

fn protocol_version_name(connection: &rustls::Connection) -> Option<&'static str> {
    match connection.protocol_version()? {
        rustls::ProtocolVersion::TLSv1_2 => Some("TLSv1.2"),
        rustls::ProtocolVersion::TLSv1_3 => Some("TLSv1.3"),
        _ => None,
    }
}

/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_peer_certificate(connection: *const TlsConnection) -> Option<Vec<u8>> {
    unsafe { (&*connection).inner.as_ref() }
        .and_then(|inner| inner.peer_certificates())
        .and_then(|certs| certs.first())
        .map(|cert| cert.as_ref().to_vec())
}

/// Return the certificate list exactly as transmitted by the peer.  This is
/// OpenSSL's `SSL_get_peer_cert_chain` / PyPy's `get_unverified_chain`, not a
/// chain reconstructed from issuer names.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_peer_certificates(connection: *const TlsConnection) -> Vec<Vec<u8>> {
    unsafe { (&*connection).inner.as_ref() }
        .and_then(|inner| inner.peer_certificates())
        .map(|certs| certs.iter().map(|cert| cert.as_ref().to_vec()).collect())
        .unwrap_or_default()
}

/// Return the path selected by certificate verification for this connection.
/// With verification disabled this is the peer's transmitted chain, matching
/// PyPy's `SSL_get0_verified_chain` behavior. A resumed TLS 1.2 session has no
/// new verified path and therefore returns an empty vector.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_verified_certificates(connection: *mut TlsConnection) -> Vec<Vec<u8>> {
    let connection = unsafe { &mut *connection };
    connection.capture_verified_chain();
    connection.verified_chain.clone().unwrap_or_default()
}

#[inline(never)]
pub unsafe fn connection_session_reused(connection: *const TlsConnection) -> Option<bool> {
    let inner = unsafe { (&*connection).inner.as_ref() }?;
    if inner.is_handshaking() {
        return None;
    }
    Some(inner.handshake_kind() == Some(rustls::HandshakeKind::Resumed))
}

/// _stdssl.SSLSession.__new__: snapshot the session after handshake. As in
/// RustPython's PySSLSession, retain the config and the real backend store so
/// rustls' verifier/credential identity checks and single-use tickets survive
/// destruction of the original connection.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_session(connection: *const TlsConnection) -> *mut NativeSession {
    let connection = unsafe { &*connection };
    let Some(inner) = connection.inner.as_ref() else {
        return std::ptr::null_mut();
    };
    if inner.is_handshaking() {
        return std::ptr::null_mut();
    }
    let kind = match inner.protocol_version() {
        Some(rustls::ProtocolVersion::TLSv1_2) => ClientSessionKind::Tls12,
        Some(rustls::ProtocolVersion::TLSv1_3) => ClientSessionKind::Tls13,
        _ => return std::ptr::null_mut(),
    };
    let (Some(store), Some(config), Some(verified_chain_builder)) = (
        connection.client_session_store.as_ref(),
        connection.client_config.as_ref(),
        connection.verified_chain_builder.as_ref(),
    ) else {
        return std::ptr::null_mut();
    };
    let Some(mut session) = store.snapshot(
        connection.context_identity,
        connection.policy_identity.clone(),
        config.clone(),
        verified_chain_builder.clone(),
        kind,
    ) else {
        return std::ptr::null_mut();
    };
    // RustPython create_session_after_handshake preserves the old public
    // metadata only if the server actually resumed, not merely because the
    // caller offered a session (it may be expired, consumed, or rejected).
    if inner.handshake_kind() == Some(rustls::HandshakeKind::Resumed)
        && let Some(previous) = &connection.previous_session
    {
        session.id = previous.id.clone();
        session.creation_time = previous.creation_time;
        session.timeout = previous.timeout;
    }
    Box::into_raw(Box::new(session))
}

/// Negotiated OpenSSL-style cipher name, its protocol version and its effective
/// key size. The session of TLS 1.2 has no cipher before the handshake is done.
///
/// # Safety
/// `connection` must point to a live connection.
#[inline(never)]
pub unsafe fn connection_cipher(
    connection: *const TlsConnection,
) -> Option<(String, &'static str, i32)> {
    let inner = unsafe { (&*connection).inner.as_ref() }?;
    let suite = inner.negotiated_cipher_suite()?;
    if suite.tls13().is_none() && inner.is_handshaking() {
        return None;
    }
    let version = protocol_version_name(inner)?;
    #[cfg(feature = "host_env")]
    {
        let desc = cipher::describe(&suite);
        Some((desc.name.to_string(), version, i32::from(desc.bits)))
    }
    #[cfg(not(feature = "host_env"))]
    {
        let name = openssl_cipher_name(suite)?;
        let bits = if name.contains("AES128") { 128 } else { 256 };
        Some((name.to_string(), version, bits))
    }
}

/// The table indexes of the ciphers of the server that the client offers too, in
/// the order of the server. `None` before the client's hello was accepted.
///
/// # Safety
/// `connection` must point to a live connection and `context` to the live
/// context of that server.
#[inline(never)]
pub unsafe fn connection_shared_ciphers(
    connection: *const TlsConnection,
    context: *const Context,
) -> Option<Vec<usize>> {
    let peer_ciphers = unsafe { &*connection }.peer_ciphers.as_ref()?;
    Some(
        unsafe { context_ciphers(context) }
            .into_iter()
            .filter(|&index| peer_ciphers.contains(&u16::from(CIPHER_SUITES[index].suite())))
            .collect(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keylog_appends_header_once_and_disables_on_failed_replacement() {
        let directory = std::env::temp_dir().join(format!(
            "pyre-keylog-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
        ));
        std::fs::create_dir(&directory).unwrap();
        let path = directory.join("keys.log");
        let sink = ContextKeyLog::default();
        assert!(!sink.enabled());
        sink.set_path(Some(&path)).unwrap();
        assert!(sink.enabled());
        sink.log("CLIENT_RANDOM", &[0xab, 0x00], &[0x01, 0xff]);
        sink.set_path(Some(&path)).unwrap();
        sink.log("CLIENT_RANDOM", &[0x02], &[0x03]);
        let expected = b"# TLS secrets log file, generated by OpenSSL / Python\n\
                         CLIENT_RANDOM ab00 01ff\nCLIENT_RANDOM 02 03\n";
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        assert!(
            sink.set_path(Some(&directory.join("missing/keys.log")))
                .is_err()
        );
        assert!(!sink.enabled());
        sink.log("CLIENT_RANDOM", &[0x04], &[0x05]);
        assert_eq!(std::fs::read(&path).unwrap(), expected);
        sink.set_path(Some(&path)).unwrap();
        sink.set_path(None).unwrap();
        assert!(!sink.enabled());
        std::fs::remove_file(&path).unwrap();
        std::fs::remove_dir(&directory).unwrap();
    }

    const SERVER_CERTIFICATE: &[u8] =
        include_bytes!("../../../lib-python/3/test/certdata/keycert3.pem");

    fn server_der() -> Vec<u8> {
        read_pem_certificates(SERVER_CERTIFICATE).unwrap()[0]
            .as_ref()
            .to_vec()
    }

    #[test]
    fn a_host_name_matches_as_in_x509_check_host() {
        const PARTIAL: u32 = 0;
        const DEFAULT: u32 = X509_CHECK_FLAG_NO_PARTIAL_WILDCARDS;
        const NO_WILDCARDS: u32 = X509_CHECK_FLAG_NO_WILDCARDS;
        const MULTI_LABEL: u32 = DEFAULT | X509_CHECK_FLAG_MULTI_LABEL_WILDCARDS;
        for (pattern, host, flags, expected) in [
            ("host.example.org", "HOST.example.ORG", DEFAULT, true),
            ("host.example.org", "a.host.example.org", DEFAULT, false),
            ("", "host.example.org", DEFAULT, false),
            ("*.example.org", "host.example.org", DEFAULT, true),
            ("*.example.org", "xn--host.example.org", DEFAULT, true),
            ("*.example.org", "a.host.example.org", DEFAULT, false),
            ("*.example.org", "a.host.example.org", MULTI_LABEL, true),
            ("*.example.org", ".example.org", DEFAULT, false),
            ("*.example.org", "host.example.org", NO_WILDCARDS, false),
            ("*.org", "example.org", DEFAULT, false),
            ("host.*.org", "host.example.org", PARTIAL, false),
            ("ho*.example.org", "host.example.org", DEFAULT, false),
            ("ho*.example.org", "host.example.org", PARTIAL, true),
            ("*st.example.org", "host.example.org", PARTIAL, true),
            ("h*t.example.org", "host.example.org", PARTIAL, false),
            ("*t.example.org", "xn--host.example.org", PARTIAL, false),
            ("xn--*.example.org", "xn--host.example.org", PARTIAL, false),
            ("host.example.org\0", "host.example.org\0", DEFAULT, false),
        ] {
            assert_eq!(
                host_matches(pattern.as_bytes(), host.as_bytes(), flags),
                expected,
                "{pattern:?} {host:?} {flags:#x}"
            );
        }
    }

    #[test]
    fn a_common_name_is_subject_to_dns_name_constraints() {
        for (name, expected) in [
            ("host.example.org", true),
            ("my_host.example.org", true),
            ("localhost", false),
            ("*.example.org", false),
            ("Example Org.", false),
            ("a..example", false),
            ("a-.example", false),
            ("a.-example", false),
            (".example.org", false),
        ] {
            assert_eq!(is_dns_id(name.as_bytes()), expected, "{name:?}");
        }
        for (name, base, expected) in [
            ("host.example.org", "", true),
            ("host.example.org", "EXAMPLE.org", true),
            ("host.example.org", ".example.org", true),
            ("example.org", "example.org", true),
            ("example.org", ".example.org", false),
            ("badexample.org", "example.org", false),
            ("org", "example.org", false),
        ] {
            assert_eq!(
                nc_dns(name.as_bytes(), base.as_bytes()),
                expected,
                "{name:?} {base:?}"
            );
        }
    }

    #[test]
    fn certificate_subject_matches_openssl_rfc2253() {
        assert_eq!(
            certificate_subject_rfc2253(&server_der()).unwrap(),
            "CN=localhost,O=Python Software Foundation,L=Castle Anthrax,C=XY"
        );
    }

    #[test]
    fn certificate_subject_hash_matches_openssl_canonical_name() {
        assert_eq!(
            certificate_subject_hash(&server_der()).unwrap(),
            0x2aff_206c
        );
    }

    #[test]
    fn a_received_alert_is_reported_as_openssl_reports_it() {
        for (description, expected) in [
            (0, "[SSL] unknown error (0xa0003e8)"),
            (
                42,
                "[SSL: SSLV3_ALERT_BAD_CERTIFICATE] ssl/tls alert bad certificate",
            ),
            (48, "[SSL: TLSV1_ALERT_UNKNOWN_CA] tlsv1 alert unknown ca"),
            (
                112,
                "[SSL: TLSV1_UNRECOGNIZED_NAME] tlsv1 unrecognized name",
            ),
            (255, "[SSL] unknown error (0xa0004e7)"),
        ] {
            let error = rustls::Error::AlertReceived(description.into());
            assert_eq!(
                rustls_protocol_error(error),
                (TLS_ERROR_SSL, expected.to_string())
            );
        }
    }

    #[cfg(feature = "host_env")]
    #[test]
    fn tls_unique_matches_across_client_and_server() {
        let cert_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../lib-python/3/test/certdata/keycert3.pem");
        let client_ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
        let server_ctx = context_new(PROTOCOL_TLS_SERVER).unwrap();
        unsafe {
            context_set_verify_mode(client_ctx, CERT_NONE);
            context_set_check_hostname(client_ctx, false);
            context_set_maximum_version(client_ctx, 0x303);
            context_set_maximum_version(server_ctx, 0x303);
            context_load_cert_chain(server_ctx, &cert_path, &cert_path, None).unwrap();
            let client =
                connection_new(client_ctx, false, Some("localhost"), std::ptr::null()).unwrap();
            let server = connection_new(server_ctx, true, None, std::ptr::null()).unwrap();
            for _ in 0..16 {
                let c2s = connection_take_tls(client).unwrap();
                if !c2s.is_empty() {
                    connection_receive_tls(server, &c2s).unwrap();
                }
                if connection_waiting_for_server_config(server) {
                    connection_accept_server(server, server_ctx).unwrap();
                }
                let s2c = connection_take_tls(server).unwrap();
                if !s2c.is_empty() {
                    connection_receive_tls(client, &s2c).unwrap();
                }
                if !connection_is_handshaking(client) && !connection_is_handshaking(server) {
                    break;
                }
                assert!(!c2s.is_empty() || !s2c.is_empty(), "handshake stalled");
            }
            let client_unique = connection_tls_unique(client);
            let server_unique = connection_tls_unique(server);
            connection_free(client);
            connection_free(server);
            context_free(client_ctx);
            context_free(server_ctx);
            assert_eq!(client_unique, server_unique);
            assert_eq!(client_unique.as_ref().map(Vec::len), Some(12));
        }
    }

    #[cfg(feature = "host_env")]
    unsafe fn handshake_pair(
        client: *mut TlsConnection,
        server: *mut TlsConnection,
        server_ctx: *mut Context,
    ) -> Result<(), String> {
        unsafe {
            for _ in 0..32 {
                let c2s = connection_take_tls(client).map_err(|error| format!("{error:?}"))?;
                if !c2s.is_empty() {
                    connection_receive_tls(server, &c2s).map_err(|error| format!("{error:?}"))?;
                }
                if connection_waiting_for_server_config(server) {
                    connection_accept_server(server, server_ctx)
                        .map_err(|error| format!("{error:?}"))?;
                }
                let s2c = connection_take_tls(server).map_err(|error| format!("{error:?}"))?;
                if !s2c.is_empty() {
                    connection_receive_tls(client, &s2c).map_err(|error| format!("{error:?}"))?;
                }
                if !connection_is_handshaking(client) && !connection_is_handshaking(server) {
                    return Ok(());
                }
                if c2s.is_empty() && s2c.is_empty() {
                    return Err("handshake stalled".into());
                }
            }
            Err("handshake did not finish".into())
        }
    }

    #[cfg(feature = "host_env")]
    unsafe fn tls13_pair(
        configure: impl Fn(*mut Context, *mut Context),
    ) -> (
        *mut Context,
        *mut Context,
        *mut TlsConnection,
        *mut TlsConnection,
    ) {
        unsafe {
            let cert_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../lib-python/3/test/certdata/keycert3.pem");
            let client_ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
            let server_ctx = context_new(PROTOCOL_TLS_SERVER).unwrap();
            context_set_verify_mode(client_ctx, CERT_NONE);
            context_set_check_hostname(client_ctx, false);
            context_load_cert_chain(server_ctx, &cert_path, &cert_path, None).unwrap();
            configure(client_ctx, server_ctx);
            let client =
                connection_new(client_ctx, false, Some("localhost"), std::ptr::null()).unwrap();
            let server = connection_new(server_ctx, true, None, std::ptr::null()).unwrap();
            (client_ctx, server_ctx, client, server)
        }
    }

    #[cfg(feature = "host_env")]
    unsafe fn free_pair(
        client_ctx: *mut Context,
        server_ctx: *mut Context,
        client: *mut TlsConnection,
        server: *mut TlsConnection,
    ) {
        unsafe {
            connection_free(client);
            connection_free(server);
            context_free(client_ctx);
            context_free(server_ctx);
        }
    }

    #[test]
    #[cfg(feature = "host_env")]
    fn tls13_session_exists_before_ticket_and_keeps_snapshot_metadata() {
        unsafe {
            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                context_set_minimum_version(client, 0x304);
                context_set_num_tickets(server, 1);
            });
            assert!(connection_session(client).is_null());
            // Stop after the server receives Finished, before its tickets
            // reach the client. This is connected_bio_pair's observable
            // pre-ticket session, not a fabricated resumption payload.
            for _ in 0..32 {
                let c2s = connection_take_tls(client).unwrap();
                if !c2s.is_empty() {
                    connection_receive_tls(server, &c2s).unwrap();
                }
                if connection_waiting_for_server_config(server) {
                    connection_accept_server(server, server_ctx).unwrap();
                }
                if !connection_is_handshaking(client) && !connection_is_handshaking(server) {
                    break;
                }
                let s2c = connection_take_tls(server).unwrap();
                if !s2c.is_empty() {
                    connection_receive_tls(client, &s2c).unwrap();
                }
            }
            assert!(!connection_is_handshaking(client));
            assert!(!connection_is_handshaking(server));
            assert_eq!(connection_version(client), Some("TLSv1.3"));
            let before_ticket = connection_session(client);
            assert!(!before_ticket.is_null());
            assert!(session_id(before_ticket).is_empty());
            assert!(!session_has_ticket(before_ticket));
            assert_eq!(session_ticket_lifetime_hint(before_ticket), 0);
            assert!(session_creation_time(before_ticket) > 0);
            assert_eq!(session_timeout(before_ticket), 7200);

            let tickets = connection_take_tls(server).unwrap();
            assert!(!tickets.is_empty());
            connection_receive_tls(client, &tickets).unwrap();
            let after_ticket = connection_session(client);
            assert!(!after_ticket.is_null());
            assert!(session_has_ticket(after_ticket));
            assert!(!session_id(after_ticket).is_empty());
            assert!(session_ticket_lifetime_hint(after_ticket) > 0);
            assert!(session_id(before_ticket).is_empty());
            assert!(!session_has_ticket(before_ticket));

            // A snapshot made before a ticket arrived must not acquire the
            // later ticket just because the native store outlives the socket.
            let next_client =
                connection_new(client_ctx, false, Some("localhost"), before_ticket).unwrap();
            let next_server = connection_new(server_ctx, true, None, std::ptr::null()).unwrap();
            handshake_pair(next_client, next_server, server_ctx).unwrap();
            assert_eq!(connection_session_reused(next_client), Some(false));
            connection_free(next_client);
            connection_free(next_server);
            session_free(after_ticket);
            session_free(before_ticket);
            free_pair(client_ctx, server_ctx, client, server);
        }
    }

    #[test]
    #[cfg(feature = "host_env")]
    fn explicit_sessions_resume_after_original_connection_is_freed() {
        unsafe {
            for version in [0x303, 0x304] {
                let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                    context_set_minimum_version(client, version);
                    context_set_maximum_version(client, version);
                    context_set_num_tickets(server, 1);
                });
                handshake_pair(client, server, server_ctx).unwrap();
                let session = connection_session(client);
                assert!(!session.is_null());
                assert!(session_has_ticket(session));
                let id = session_id(session);
                let created = session_creation_time(session);
                let cloned = session_clone(session);
                session_free(session);
                connection_free(client);
                connection_free(server);

                for attempt in 0..2 {
                    let client =
                        connection_new(client_ctx, false, Some("localhost"), cloned).unwrap();
                    let server = connection_new(server_ctx, true, None, std::ptr::null()).unwrap();
                    handshake_pair(client, server, server_ctx).unwrap();
                    let resumed = version == 0x303 || attempt == 0;
                    assert_eq!(
                        connection_session_reused(client),
                        Some(resumed),
                        "version={version:#x}, attempt={attempt}"
                    );
                    let next = connection_session(client);
                    assert!(!next.is_null());
                    if resumed {
                        assert_eq!(session_id(next), id);
                        assert_eq!(session_creation_time(next), created);
                    } else {
                        // The TLS 1.3 ticket was moved into the first attempt.
                        // A clone of the wrapper must not duplicate the ticket.
                        assert_ne!(session_id(next), id);
                    }
                    session_free(next);
                    connection_free(client);
                    connection_free(server);
                }
                session_free(cloned);
                context_free(client_ctx);
                context_free(server_ctx);
            }
        }
    }

    #[test]
    #[cfg(feature = "host_env")]
    fn explicit_session_does_not_restore_superseded_context_policy() {
        unsafe {
            for (original, updated, expected) in
                [(0x303, 0x304, "TLSv1.3"), (0x304, 0x303, "TLSv1.2")]
            {
                let (client_ctx, server_ctx, client, server) = tls13_pair(|client, _| {
                    context_set_minimum_version(client, original);
                    context_set_maximum_version(client, original);
                });
                handshake_pair(client, server, server_ctx).unwrap();
                context_set_minimum_version(client_ctx, updated);
                context_set_maximum_version(client_ctx, updated);
                // Snapshot after the mutation: the session still belongs to
                // the policy used for the original handshake, not the live
                // context's new policy.
                let session = connection_session(client);
                assert!(!session.is_null());
                let next = connection_new(client_ctx, false, Some("localhost"), session).unwrap();
                let peer = connection_new(server_ctx, true, None, std::ptr::null()).unwrap();
                handshake_pair(next, peer, server_ctx).unwrap();
                assert_eq!(connection_version(next), Some(expected));
                assert_eq!(connection_session_reused(next), Some(false));
                session_free(session);
                connection_free(next);
                connection_free(peer);
                free_pair(client_ctx, server_ctx, client, server);
            }
        }
    }

    unsafe fn cipher_names(context: *const Context) -> Vec<&'static str> {
        let ciphers = unsafe { context_ciphers(context) };
        ciphers.into_iter().map(cipher_name).collect()
    }

    #[test]
    fn ciphers_keep_the_order_of_the_cipher_string() {
        ensure_provider();
        for (index, suite) in CIPHER_SUITES.iter().enumerate() {
            assert_eq!(openssl_cipher_name(*suite), Some(cipher_name(index)));
        }
        let ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
        unsafe {
            assert_eq!(
                cipher_names(ctx),
                [
                    "TLS_AES_256_GCM_SHA384",
                    "TLS_CHACHA20_POLY1305_SHA256",
                    "TLS_AES_128_GCM_SHA256",
                    "ECDHE-ECDSA-AES256-GCM-SHA384",
                    "ECDHE-RSA-AES256-GCM-SHA384",
                    "ECDHE-ECDSA-AES128-GCM-SHA256",
                    "ECDHE-RSA-AES128-GCM-SHA256",
                    "ECDHE-ECDSA-CHACHA20-POLY1305",
                    "ECDHE-RSA-CHACHA20-POLY1305",
                ]
            );
            context_set_ciphersuites(ctx, "").unwrap();
            for (list, names) in [
                (
                    "ECDHE-RSA-AES128-GCM-SHA256:ECDHE-RSA-AES256-GCM-SHA384",
                    ["ECDHE-RSA-AES128-GCM-SHA256", "ECDHE-RSA-AES256-GCM-SHA384"],
                ),
                (
                    "ECDHE-RSA-AES256-GCM-SHA384:ECDHE-RSA-AES128-GCM-SHA256",
                    ["ECDHE-RSA-AES256-GCM-SHA384", "ECDHE-RSA-AES128-GCM-SHA256"],
                ),
                (
                    "ECDHE+CHACHA20",
                    [
                        "ECDHE-ECDSA-CHACHA20-POLY1305",
                        "ECDHE-RSA-CHACHA20-POLY1305",
                    ],
                ),
            ] {
                context_set_cipher_list(ctx, list).unwrap();
                assert_eq!(cipher_names(ctx), names, "{list}");
            }
            context_free(ctx);
        }
    }

    #[cfg(feature = "host_env")]
    #[test]
    fn a_tls12_server_picks_the_cipher_by_its_preference() {
        const AES128: &str = "ECDHE-RSA-AES128-GCM-SHA256";
        const AES256: &str = "ECDHE-RSA-AES256-GCM-SHA384";
        for (preference, expected) in [(true, AES256), (false, AES128)] {
            unsafe {
                let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                    context_set_maximum_version(client, 0x303);
                    context_set_cipher_list(client, &format!("{AES128}:{AES256}")).unwrap();
                    context_set_cipher_list(server, &format!("{AES256}:{AES128}")).unwrap();
                    if !preference {
                        let options = SslOp::DEFAULT - SslOp::CIPHER_SERVER_PREFERENCE;
                        context_set_options(server, options.bits());
                    }
                });
                handshake_pair(client, server, server_ctx).unwrap();
                for connection in [client, server] {
                    assert_eq!(connection_cipher(connection).unwrap().0, expected);
                }
                let shared = connection_shared_ciphers(server, server_ctx).unwrap();
                let shared: Vec<_> = shared.into_iter().map(cipher_name).collect();
                assert_eq!(shared, [AES256, AES128]);
                free_pair(client_ctx, server_ctx, client, server);
            }
        }
    }

    #[test]
    fn set_ciphersuites_rejects_unknown_only_lists() {
        let ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
        unsafe {
            assert_eq!(
                context_set_ciphersuites(ctx, "XXX").unwrap_err(),
                "No cipher suite can be selected."
            );
            assert_eq!(
                context_set_ciphersuites(ctx, ":").unwrap_err(),
                "No cipher suite can be selected."
            );
            assert!(context_set_ciphersuites(ctx, "").is_ok());
            assert!(context_set_ciphersuites(ctx, "TLS_AES_128_GCM_SHA256:XXX").is_ok());
            assert_eq!(
                cipher_names(ctx)[..2],
                ["TLS_AES_128_GCM_SHA256", "ECDHE-ECDSA-AES256-GCM-SHA384"]
            );
            context_free(ctx);
        }
    }

    #[test]
    fn set_groups_parses_openssl_names() {
        let ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
        unsafe {
            assert!(context_set_groups(ctx, "P-256:P-384").is_ok());
            assert!(context_set_groups(ctx, "secp384r1").is_ok());
            assert!(context_set_groups(ctx, "prime256v1").is_ok());
            assert!(context_set_groups(ctx, "").is_ok());
            assert_eq!(
                context_set_groups(ctx, "P-256:foo").unwrap_err(),
                "unrecognized group"
            );
            assert_eq!(
                context_set_groups(ctx, ":").unwrap_err(),
                "unrecognized group"
            );
            context_free(ctx);
        }
    }

    #[test]
    fn set_server_sigalgs_parses_openssl_names() {
        let ctx = context_new(PROTOCOL_TLS_CLIENT).unwrap();
        unsafe {
            assert!(context_set_server_sigalgs(ctx, "rsa_pss_rsae_sha256").is_ok());
            assert!(context_set_server_sigalgs(ctx, "rsa_pss_rsae_sha384").is_ok());
            assert_eq!(
                context_set_server_sigalgs(ctx, "rsa_pss_rsae_sha256:foo").unwrap_err(),
                "unrecognized signature algorithm"
            );
            assert_eq!(
                context_set_server_sigalgs(ctx, "").unwrap_err(),
                "unrecognized signature algorithm"
            );
            context_free(ctx);
        }
    }

    #[cfg(feature = "host_env")]
    #[cfg(feature = "host_env")]
    #[test]
    fn a_server_tells_why_it_refuses_a_hello() {
        const RSA: &str = "ECDHE-RSA-AES128-GCM-SHA256";
        const ECDSA: &str = "ECDHE-ECDSA-AES128-GCM-SHA256";
        type Setup = unsafe fn(*mut Context, *mut Context);
        let cases: [(&str, u8, Setup); 7] = [
            ("NO_SHARED_CIPHER", 40, |client, server| unsafe {
                context_set_maximum_version(client, 0x303);
                context_set_cipher_list(client, RSA).unwrap();
                context_set_cipher_list(server, "ECDHE-RSA-AES256-GCM-SHA384").unwrap();
            }),
            ("NO_SHARED_CIPHER", 40, |client, _| unsafe {
                context_set_maximum_version(client, 0x303);
                context_set_cipher_list(client, ECDSA).unwrap();
            }),
            ("NO_SHARED_CIPHER", 40, |client, server| unsafe {
                context_set_maximum_version(client, 0x303);
                context_set_groups(client, "prime256v1").unwrap();
                context_set_groups(server, "secp384r1").unwrap();
            }),
            (
                "NO_SUITABLE_SIGNATURE_ALGORITHM",
                40,
                |client, server| unsafe {
                    context_set_maximum_version(client, 0x303);
                    context_set_server_sigalgs(server, "ecdsa_secp256r1_sha256").unwrap();
                },
            ),
            ("NO_SUITABLE_SIGNATURE_ALGORITHM", 40, |_, server| unsafe {
                context_set_server_sigalgs(server, "ecdsa_secp256r1_sha256").unwrap();
            }),
            ("NO_SUITABLE_KEY_SHARE", 40, |client, server| unsafe {
                context_set_groups(client, "prime256v1").unwrap();
                context_set_groups(server, "secp384r1").unwrap();
            }),
            ("UNSUPPORTED_PROTOCOL", 70, |client, server| unsafe {
                context_set_maximum_version(client, 0x303);
                context_set_minimum_version(server, 0x304);
            }),
        ];
        for (index, (reason, alert, setup)) in cases.into_iter().enumerate() {
            unsafe {
                let (client_ctx, server_ctx, client, server) =
                    tls13_pair(|client, server| setup(client, server));
                let hello = connection_take_tls(client).unwrap();
                connection_receive_tls(server, &hello).unwrap();
                let error = connection_accept_server(server, server_ctx).unwrap_err();
                assert_eq!(error, reason_error(reason), "{index}");
                let answer = connection_take_tls(server).unwrap();
                assert_eq!(answer, fatal_alert(alert), "{index}");
                free_pair(client_ctx, server_ctx, client, server);
            }
        }
    }

    #[test]
    fn ciphersuites_constrain_tls13_handshake() {
        unsafe {
            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                context_set_ciphersuites(client, "TLS_AES_128_GCM_SHA256").unwrap();
                context_set_ciphersuites(server, "TLS_AES_128_GCM_SHA256").unwrap();
            });
            handshake_pair(client, server, server_ctx).unwrap();
            let (name, ..) = connection_cipher(client).expect("negotiated cipher");
            assert_eq!(name, "TLS_AES_128_GCM_SHA256");
            free_pair(client_ctx, server_ctx, client, server);

            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                context_set_ciphersuites(client, "TLS_AES_128_GCM_SHA256").unwrap();
                context_set_ciphersuites(server, "TLS_AES_256_GCM_SHA384").unwrap();
            });
            assert!(handshake_pair(client, server, server_ctx).is_err());
            free_pair(client_ctx, server_ctx, client, server);
        }
    }

    #[cfg(feature = "host_env")]
    #[test]
    fn groups_constrain_tls13_handshake() {
        unsafe {
            let (client_ctx, server_ctx, client, server) = tls13_pair(|_client, server| {
                context_set_groups(server, "secp384r1").unwrap();
            });
            handshake_pair(client, server, server_ctx).unwrap();
            free_pair(client_ctx, server_ctx, client, server);

            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                context_set_groups(client, "prime256v1").unwrap();
                context_set_groups(server, "secp384r1").unwrap();
            });
            assert!(handshake_pair(client, server, server_ctx).is_err());
            free_pair(client_ctx, server_ctx, client, server);
        }
    }

    #[cfg(feature = "host_env")]
    #[test]
    fn server_sigalgs_constrain_tls13_handshake() {
        unsafe {
            let (client_ctx, server_ctx, client, server) = tls13_pair(|_client, server| {
                context_set_server_sigalgs(server, "rsa_pss_rsae_sha384").unwrap();
            });
            handshake_pair(client, server, server_ctx).unwrap();
            free_pair(client_ctx, server_ctx, client, server);

            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                context_set_server_sigalgs(client, "rsa_pss_rsae_sha256").unwrap();
                context_set_server_sigalgs(server, "rsa_pss_rsae_sha384").unwrap();
            });
            assert!(handshake_pair(client, server, server_ctx).is_err());
            free_pair(client_ctx, server_ctx, client, server);
        }
    }

    #[cfg(feature = "host_env")]
    unsafe fn enable_mutual_auth(client: *mut Context, server: *mut Context) {
        unsafe {
            let certdata = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../lib-python/3/test/certdata");
            let cert_path = certdata.join("keycert3.pem");
            let ca_path = certdata.join("capath/ceff1710.0");
            context_load_cert_chain(client, &cert_path, &cert_path, None).unwrap();
            context_load_verify_file(server, &ca_path).unwrap();
            context_set_verify_mode(server, CERT_REQUIRED);
        }
    }

    #[cfg(feature = "host_env")]
    #[test]
    fn client_sigalgs_constrain_client_auth() {
        unsafe {
            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                enable_mutual_auth(client, server);
                context_set_client_sigalgs(client, "rsa_pss_rsae_sha384").unwrap();
            });
            handshake_pair(client, server, server_ctx).unwrap();
            free_pair(client_ctx, server_ctx, client, server);

            let (client_ctx, server_ctx, client, server) = tls13_pair(|client, server| {
                enable_mutual_auth(client, server);
                context_set_client_sigalgs(client, "rsa_pss_rsae_sha256").unwrap();
                context_set_client_sigalgs(server, "rsa_pss_rsae_sha384").unwrap();
            });
            assert!(handshake_pair(client, server, server_ctx).is_err());
            free_pair(client_ctx, server_ctx, client, server);
        }
    }

    #[test]
    fn oid_lookup_uses_openssl_object_database() {
        let cn = oid_by_nid(13).unwrap();
        assert_eq!(cn.short_name, "CN");
        assert_eq!(cn.long_name, "commonName");
        assert_eq!(cn.oid, Some("2.5.4.3"));
        assert_eq!(oid_by_name("serverAuth").unwrap().nid, 129);
        assert!(oid_by_name("serverauth").is_none());
        assert_eq!(oid_by_oid_string("2.5.4.3").unwrap().nid, 13);
        assert_eq!(oid_by_nid(130).unwrap().short_name, "clientAuth");
        #[cfg(feature = "host_env")]
        {
            assert_eq!(oid_by_oid_string("2.005.004.003.").unwrap().nid, 13);
            assert_eq!(oid_by_nid(181).unwrap().oid, None);
        }
    }
}
