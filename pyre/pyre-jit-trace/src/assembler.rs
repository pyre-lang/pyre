//! Pyre's lazy-codewriter analog of RPython's
//! `rpython.jit.codewriter.assembler.Assembler`.
//!
//! Upstream's `Assembler` owns the writer-side codewriter state while
//! `MetaInterpStaticData` is the reader-side snapshot. The split matters:
//! the dedup dict `all_liveness_positions`, the running `all_liveness`
//! buffer, and the `insns` name→opcode table all live on the assembler
//! because they mutate during codewriter passes; staticdata consumes
//! a frozen snapshot via `finish_setup`.
//!
//! pyre has no AOT codewriter pass — JitCodes are compiled lazily from
//! CPython bytecode the first time a code object runs under the JIT. This
//! module keeps the writer-side liveness state separate from staticdata, but
//! the opcode table is still majit's fixed adapter table rather than
//! RPython's dense `Assembler.write_insn()`-grown dict.
//!
//! Reference: `rpython/jit/codewriter/assembler.py`,
//! `rpython/jit/codewriter/assembler.py` (`_encode_liveness`),
//! `rpython/jit/metainterp/pyjitpl.py`
//! (`self.liveness_info = "".join(asm.all_liveness)`).

use indexmap::IndexMap;

/// RPython `assembler.py:19-32` `Assembler.__init__`.
///
/// Only the fields pyre actually consumes are carried here:
/// - `insns`           — opcode name ("live/", "catch_exception/L", …)
///   mapped to opcode number; source for `MetaInterpStaticData.setup_insns`.
/// - `all_liveness`    — running byte buffer appended by `_encode_liveness`.
/// - `all_liveness_length` — explicit length counter mirroring upstream.
/// - `all_liveness_positions` — dedup dict from bitset key to offset. `None`
///   until a reader-side intern asks for it; see [`liveness_positions_of`].
/// - `num_liveness_ops` — running count of liveness writes (diagnostic).
#[cfg_attr(test, derive(Clone))]
pub struct AssemblerState {
    pub insns: IndexMap<String, u8>,
    pub all_liveness: Vec<u8>,
    pub all_liveness_length: usize,
    pub all_liveness_positions: Option<IndexMap<(Vec<u8>, Vec<u8>, Vec<u8>), u16>>,
    pub num_liveness_ops: usize,
    /// The writer whose `insns` / `all_liveness` this mirror holds verbatim,
    /// with their lengths at that publish. `None` once anything but that
    /// writer's publish has touched the mirror. See [`publish_state_from`].
    pub(crate) synced_with: Option<SyncedWriter>,
}

/// A [`publish_state_from`] writer token and the buffer lengths it published.
#[derive(Clone, Copy)]
pub(crate) struct SyncedWriter {
    token: u64,
    insns_len: usize,
    all_liveness_len: usize,
}

impl AssemblerState {
    fn new() -> Self {
        // `assembler.py` gives one `Assembler` one `all_liveness`
        // buffer, and `codewriter.py make_jitcodes` drains *every*
        // pending graph through it, so upstream has exactly one offset space
        // for the whole program. pyre splits the drain across two processes —
        // `build.rs` assembles the extracted interpreter graphs, the runtime
        // codewriter assembles Python-bytecode graphs — but the offsets baked
        // into the build-time jitcodes are positions in that same buffer.
        // Resuming from the build-time bytes is what makes it one buffer
        // again: the baked offsets stay valid and the runtime's own
        // `_encode_liveness` allocates strictly above them.
        //
        // `pyre_jit::Assembler::resuming_build_time_liveness` seeds the
        // writer side the same way, so a `publish_state` wholesale replace
        // never rewinds past this prefix.
        //
        // `assembler.py Assembler.__init__ self.insns = {}` continues the same way. The
        // build-time jitcodes' `-live-` markers carry the canonical opcode
        // byte, and `blackhole.py` recovers it as `asm.insns['live/']`;
        // starting empty leaves `MetaInterpStaticData.op_live` at its unset
        // sentinel, and `can_decode_live_vars` then hunts for that sentinel as
        // a marker byte and declines every build-time resume.
        let all_liveness = crate::jitcode_runtime::all_liveness().to_vec();
        let all_liveness_length = all_liveness.len();
        let insns = crate::jitcode_runtime::insns_opname_to_byte().clone();
        Self {
            insns,
            all_liveness_positions: None,
            all_liveness,
            all_liveness_length,
            num_liveness_ops: 0,
            synced_with: None,
        }
    }
}

/// `assembler.py:31 self.all_liveness_positions` for a buffer that was handed
/// over rather than built here.
///
/// Both entries into this state receive the bytes wholesale — `new` resumes the
/// build-time drain's prefix, `publish_state` mirrors the writer's buffer — and
/// the dict has to describe the same records those bytes hold, or the next
/// `intern_liveness` re-appends a triple already present and spends part of the
/// 2-byte `-live-` operand's 64 KiB budget on a duplicate.
///
/// Derived on demand rather than at either entry: `publish_state` runs once per
/// writer-side `-live-` intern, and this walks the whole buffer and rehashes
/// every record it holds, so deriving eagerly there costs
/// `interns × buffer_len`. `state::intern_liveness` is the only consumer, so it
/// derives on its own first use and every later intern reuses the dict it left
/// behind.
pub(crate) fn liveness_positions_of(
    all_liveness: &[u8],
) -> IndexMap<(Vec<u8>, Vec<u8>, Vec<u8>), u16> {
    majit_jitcode::liveness::decode_liveness_records(all_liveness)
        .into_iter()
        .filter_map(|(live_i, live_r, live_f, offset)| {
            Some(((live_i, live_r, live_f), u16::try_from(offset).ok()?))
        })
        .collect()
}

/// Pyre-local analog of the one `Assembler` held by RPython's `CodeWriter`.
///
/// Its lock is taken before the one of `METAINTERP_SD`. A holder must not
/// allocate in the GC, run Python or release the GIL.
pub(crate) static ASSEMBLER_STATE: std::sync::LazyLock<parking_lot::RwLock<AssemblerState>> =
    std::sync::LazyLock::new(|| parking_lot::RwLock::new(AssemblerState::new()));

/// Counts the writes to [`ASSEMBLER_STATE`]. `state::ensure_finish_setup`
/// compares it with the version `METAINTERP_SD` was built from.
pub(crate) static ASSEMBLER_VERSION: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(1);

/// Announce a write. Takes the locked state so that the version changes
/// together with it.
pub(crate) fn bump_assembler_version(_locked: &mut AssemblerState) {
    ASSEMBLER_VERSION.fetch_add(1, std::sync::atomic::Ordering::Release);
}

/// Save the assembler before a test can publish a synthetic opcode table.
#[cfg(test)]
pub(crate) fn test_snapshot() -> AssemblerState {
    ASSEMBLER_STATE.read().clone()
}

/// Ordinary append-only interns survive tests, including cached continuation
/// levels. A fixture that replaces the table must give the original back.
#[cfg(test)]
pub(crate) fn test_restore_if_replaced(previous: AssemblerState) {
    {
        let mut current = ASSEMBLER_STATE.write();
        let extends = current.insns.len() >= previous.insns.len()
            && current
                .insns
                .iter()
                .take(previous.insns.len())
                .eq(previous.insns.iter())
            && current.all_liveness.starts_with(&previous.all_liveness);
        if extends {
            return;
        }
        *current = previous;
        bump_assembler_version(&mut current);
    }
    crate::state::test_refresh_finish_setup();
}

/// Snapshot the process-global `AssemblerState.all_liveness`.
///
/// `rpython/jit/codewriter/assembler.py:29` exposes `all_liveness` as
/// a public attribute on the `Assembler` so `pyjitpl.py:2264` can
/// publish it via `self.liveness_info = "".join(asm.all_liveness)`.
/// Returns a copy so the lock is not held by the caller.
pub fn all_liveness_snapshot() -> Vec<u8> {
    ASSEMBLER_STATE.read().all_liveness.clone()
}

/// Snapshot the process-global `AssemblerState.all_liveness_length`.
/// Mirrors `rpython/jit/codewriter/assembler.py:30`.
pub fn all_liveness_length() -> usize {
    ASSEMBLER_STATE.read().all_liveness_length
}

/// Snapshot the process-global `AssemblerState.num_liveness_ops`.
/// Mirrors `rpython/jit/codewriter/assembler.py:32` — incremented
/// once per `-live-` insn during assembly.
pub fn num_liveness_ops() -> usize {
    ASSEMBLER_STATE.read().num_liveness_ops
}

/// Publish the writer-side `Assembler`'s latest snapshot to the
/// process-global blackhole reader. `pyre_jit::Assembler` owns the
/// canonical per-instance state (line-by-line with
/// `rpython/jit/codewriter/assembler.py`); this is only the
/// pyre-layering bridge so the blackhole in this lower crate can read
/// without a circular dep on `pyre_jit`. Not a second source of truth
/// — every publish replaces the mirror entirely.
pub fn publish_state(
    insns: &IndexMap<String, u8>,
    all_liveness: &[u8],
    all_liveness_length: usize,
    num_liveness_ops: usize,
) {
    publish_state_from(
        0,
        insns,
        all_liveness,
        all_liveness_length,
        num_liveness_ops,
    );
}

/// [`publish_state`] for a writer identified by `token` (non-zero, unique
/// per writer `Assembler`).
///
/// The writer publishes after every `-live-` intern, and its `insns` and
/// `all_liveness` start from the whole build-time tables, so replacing the
/// mirror each time costs `interns × table size`. Both writer buffers are
/// append-only (`assembler.py` `Assembler`: `insns` only gains keys, `all_liveness`
/// only grows), so while the mirror still holds exactly what the same writer
/// published last, the new snapshot is that plus a tail and only the tail is
/// copied. The result is the same mirror a wholesale replace would leave.
/// Token `0` always replaces.
pub fn publish_state_from(
    token: u64,
    insns: &IndexMap<String, u8>,
    all_liveness: &[u8],
    all_liveness_length: usize,
    num_liveness_ops: usize,
) {
    {
        let mut asm = ASSEMBLER_STATE.write();
        let extends = token != 0
            && asm.synced_with.is_some_and(|synced| {
                synced.token == token
                    && synced.insns_len <= insns.len()
                    && synced.all_liveness_len <= all_liveness.len()
            });
        let liveness_changed = if extends {
            debug_assert!(asm.insns.iter().eq(insns.iter().take(asm.insns.len())));
            debug_assert!(all_liveness.starts_with(&asm.all_liveness));
            let known_insns = asm.insns.len();
            for (key, &byte) in insns.iter().skip(known_insns) {
                asm.insns.insert(key.clone(), byte);
            }
            let known_liveness = asm.all_liveness.len();
            asm.all_liveness
                .extend_from_slice(&all_liveness[known_liveness..]);
            all_liveness.len() != known_liveness
        } else {
            asm.insns = insns.clone();
            asm.all_liveness.clear();
            asm.all_liveness.extend_from_slice(all_liveness);
            true
        };
        asm.all_liveness_length = all_liveness_length;
        asm.num_liveness_ops = num_liveness_ops;
        // The dedup table describes the *previous* buffer, so drop it and let
        // the next reader-side intern derive one from the bytes just installed.
        // Clearing it to an empty dict instead would leave the mirror unable to
        // see any record in the fresh bytes, and that intern would append a
        // duplicate of one already there. Unchanged bytes keep a table that
        // still describes them.
        if liveness_changed {
            asm.all_liveness_positions = None;
        }
        asm.synced_with = (token != 0).then_some(SyncedWriter {
            token,
            insns_len: insns.len(),
            all_liveness_len: all_liveness.len(),
        });
        // Unchanged bytes are already what `liveness_info` holds: this writer's
        // previous publish installed them, and `intern_liveness`, the only other
        // producer, clears `synced_with`.
        if liveness_changed {
            crate::state::publish_liveness_info(all_liveness.to_vec());
        }
        bump_assembler_version(&mut asm);
    }
}

#[cfg(test)]
mod tests {
    /// `assembler.py` — one `Assembler`, one `all_liveness` offset
    /// space. The build-time drain's bytes are the prefix of that buffer, so
    /// every offset baked into a build-time jitcode's `-live-` operand
    /// addresses the same byte in `metainterp_sd.liveness_info` that
    /// `resume.py:1022` reads. Losing the prefix would not fail loudly — a
    /// baked offset would land inside an unrelated runtime triple and hand
    /// back a mistyped value count — so pin it.
    #[test]
    fn assembler_state_resumes_the_build_time_liveness_prefix() {
        let _test_gil = crate::TestGilGuard::acquire();
        let build_time = crate::jitcode_runtime::all_liveness();
        assert!(
            !build_time.is_empty(),
            "the build-time drain produced no liveness bytes; \
             `liveness.bin` is empty or failed to deserialize"
        );
        let asm = super::ASSEMBLER_STATE.read();
        assert_eq!(
            asm.all_liveness_length,
            asm.all_liveness.len(),
            "`assembler.py:30 all_liveness_length` must track the buffer"
        );
        assert!(
            asm.all_liveness.starts_with(build_time),
            "AssemblerState::new must resume the build-time buffer \
             (len {} vs build-time len {})",
            asm.all_liveness.len(),
            build_time.len(),
        );
    }

    /// `assembler.py` writes `len(live_i)` where `live_i` is the set
    /// `get_liveness_info` built (`assembler.py`), so the count byte and
    /// the bitset always agree. `intern_liveness` takes plain slices instead
    /// of a set, so a repeated register index is the one input that can drive
    /// the two apart — and the count is what `LivenessIterator` trusts, so an
    /// inflated one reads past its own record into the next one's bytes.
    #[test]
    fn interned_liveness_counts_the_deduped_set_not_the_raw_slice() {
        let _test_gil = crate::TestGilGuard::acquire();
        use indexmap::IndexMap;
        use majit_jitcode::liveness::decode_liveness_records;

        let mut insns = IndexMap::new();
        insns.insert("live/".to_string(), 0u8);
        super::publish_state(&insns, &[], 0, 0);

        let dup = crate::state::intern_liveness(&[1, 1, 2], &[], &[])
            .expect("first record must fit in the shared buffer");
        let next = crate::state::intern_liveness(&[], &[4], &[])
            .expect("second record must fit in the shared buffer");
        assert_eq!(dup, 0, "the first record starts the buffer");

        let buffer = super::all_liveness_snapshot();
        let records = decode_liveness_records(&buffer);
        assert_eq!(
            records,
            vec![
                (vec![1, 2], Vec::new(), Vec::new(), 0),
                (Vec::new(), vec![4], Vec::new(), usize::from(next)),
            ],
            "buffer {buffer:?} did not decode back to the two interned sets"
        );
    }
}
