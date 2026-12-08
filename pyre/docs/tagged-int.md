# Tagged-int representation — design invariants & enablement gate

**Status (2026-12-07):** structural primitives & int-identity parity are
**landed** (`pyre/pyre-object/src/tagged_int.rs`, `CAN_BE_TAGGED = false`;
`pyre_object::pyobject::is_w` value identity; `immutable_unique_id`
`IDTAG_INT`/`IDTAG_FLOAT`/empty-tuple). Runtime enablement stays **OFF by
default**, matching PyPy (`translationoption.py taggedpointers=False`;
`W_IntObject` is a plain heap box). Pursue runtime enablement only as an
optional optimization, not as a parity requirement.

## Load-bearing invariants (do not break)

1. **Bit layout** mirrors `majit-translate/.../lltypesystem/rtagged.rs`
   (`rpython/rtyper/lltypesystem/rtagged.py`): odd immediate `(v << 1) | 1`,
   arithmetic untag `p >> 1`, tag test `(p & 1) == 1`. Heap pointers and static
   singletons (`None`/`True`/`False`) are 8-byte aligned (even) and never
   collide. Only exact `int` is ever tagged (`w_int_new_unique` never tags).
2. **The four cast boundaries stay identity reinterpret-casts forever**
   (`blackhole.py bhimpl_cast_ptr_to_int`/`bhimpl_cast_int_to_ptr`):
   `executor.rs`, `blackhole.rs`, `jitcode_dispatch`, and backend
   `genop_cast_*` (`_genop_same_as`) must **never** perform `<< 1 | 1` / `>> 1`.
   Tagging arithmetic lives only at box/erase sites; `optimizeopt/rewrite.rs`
   registers `CastPtrToInt`/`CastIntToPtr` as mutual pure inverses relying on
   identity semantics.
3. **Static `can_be_tagged` gating** (`rtagged.py gettype_from_unboxed`): do
   not sprinkle unconditional `& 1` checks onto every object dispatch path.

## Hard prerequisites before flipping `CAN_BE_TAGGED = true`

1. **GC collector consumer skip (`majit-gc/src/collector.rs`) — partly
   landed.** `is_tagged_immediate` (`taggedpointers && addr & 1 == 1`, config
   off) is consulted by `grey_child` and `can_move`. Before the flip, audit
   that every remaining trace / mark / copy / weakref-target consumer goes
   through it ahead of its address-range/header check: a 63-bit tagged int can
   alias a live heap range and SIGSEGV on `header_of(addr)`.
2. **Deopt slot typing (`majit-metainterp/src/resume.rs`):** `slot_types` must
   distinguish a `Type::Ref` slot that may carry a tagged immediate so the
   blackhole does not dereference it as a heap pointer.
3. **Cast assertions:** add `(i & 1) == 1` assertions to `bhimpl_cast_*`
   (keeping identity semantics).

## False-start traps (unrelated to runtime tagged ints)

- `blackhole.rs` `/id>X` / `/iXd` handlers are regalloc bank selectors for
  even-aligned base pointers, not tagged-int value encoding.
- `resume.rs` `tag(value, tagbits) = (value << 2) | tagbits`
  (`TAGCONST`/`TAGINT`/`TAGBOX`/`TAGVIRTUAL`) is a 2-bit resume-stream
  serialization tag; do not reuse it for runtime representation.
