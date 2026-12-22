/// aarch64/codebuilder.py parity: low-level AArch64 instruction builders.
///
/// The Python backend keeps raw machine-code helpers in `codebuilder.py` and
/// the trace/op lowering in `assembler.py`.  The dynasm backend still stores
/// the dynasm assembler inside `AssemblerARM64`, but the codebuilder-shaped
/// helpers live here so PyPy backend patches have the same file boundary.
use super::assembler::Assembler;
use dynasmrt::{DynasmApi, dynasm};

use super::assembler::AssemblerARM64;

/// `codebuilder.py gen_load_int` for standalone per-CPU helper builders.
///
/// PyPy builds malloc/propagate slow paths outside the current trace's
/// `AssemblerARM64.mc`, but they use the same immediate materializer.  Keep
/// that spelling here instead of duplicating a subtly different MOVZ/MOVK
/// sequence in each helper builder.
pub(super) fn emit_mov_imm64_to(mc: &mut Assembler, reg: u32, val: i64) {
    let r = reg as u8;
    if val < 0 {
        if val >= -65536 {
            let inv = ((!val) as u64 & 0xFFFF) as u32;
            dynasm!(mc ; .arch aarch64 ; movn X(r), inv);
            return;
        }
        let inv = ((!val) as u64 & 0xFFFF) as u32;
        dynasm!(mc ; .arch aarch64 ; movn X(r), inv);
        let mut value = val >> 16;
        let mut shift = 16;
        while shift < 64 {
            let hw = (value & 0xFFFF) as u32;
            if hw != 0xFFFF {
                match shift {
                    16 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 16),
                    32 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 32),
                    48 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 48),
                    _ => unreachable!(),
                }
            }
            shift += 16;
            value >>= 16;
        }
        return;
    }
    let mut value = val as u64;
    dynasm!(mc ; .arch aarch64 ; movz X(r), (value & 0xFFFF) as u32);
    value >>= 16;
    let mut shift = 16;
    while value != 0 {
        let hw = (value & 0xFFFF) as u32;
        match shift {
            16 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 16),
            32 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 32),
            48 => dynasm!(mc ; .arch aarch64 ; movk X(r), hw, lsl 48),
            _ => unreachable!(),
        }
        shift += 16;
        value >>= 16;
    }
}

impl<'a> AssemblerARM64<'a> {
    /// codebuilder.py `gen_load_int`.
    ///
    /// Materialise a 64-bit immediate into `reg`. This is variable length:
    /// callers whose emitted block is rewritten in place afterwards (the
    /// `frame_depth_to_patch` sites, patched by `patch_frame_depth` which
    /// always writes 4 words) MUST use [`emit_mov_imm64_fixed4`] instead,
    /// which always emits exactly four words.
    pub(crate) fn emit_mov_imm64(&mut self, reg: u32, val: i64) {
        emit_mov_imm64_to(&mut self.mc, reg, val);
    }

    /// Materialise a 64-bit immediate as a fixed four-word
    /// `movz`/`movk lsl 16`/`movk lsl 32`/`movk lsl 48` block, byte-identical
    /// to [`encode_mov_imm64_words`].  Used only at the `frame_depth_to_patch`
    /// sites, whose block is rewritten in place by `patch_frame_depth` (always
    /// 16 bytes); the variable-length [`emit_mov_imm64`] would let the patch
    /// overrun into the following instructions.
    pub(super) fn emit_mov_imm64_fixed4(&mut self, reg: u32, val: i64) {
        let v = val as u64;
        let r = reg as u8;
        dynasm!(self.mc ; .arch aarch64
            ; movz X(r), (v & 0xFFFF) as u32
            ; movk X(r), ((v >> 16) & 0xFFFF) as u32, lsl 16
            ; movk X(r), ((v >> 32) & 0xFFFF) as u32, lsl 32
            ; movk X(r), ((v >> 48) & 0xFFFF) as u32, lsl 48
        );
    }

    /// Hand-encode the four ARM64 words `emit_mov_imm64_fixed4` produces for
    /// `(rd, val)`: `MOVZ`/`MOVK lsl 16`/`MOVK lsl 32`/`MOVK lsl 48` (64-bit
    /// variants).  Kept byte-identical to the dynasm output by
    /// `frame_depth_patch_words_match_emit_mov_imm64`.
    pub(super) fn encode_mov_imm64_words(rd: u32, val: i64) -> [u32; 4] {
        let v = val as u64;
        let rd = rd & 0x1F;
        let imm16 = |shift: u32| (((v >> shift) & 0xFFFF) as u32) << 5;
        [
            0xD280_0000 | imm16(0) | rd,              // movz Xrd, #imm, lsl 0
            0xF280_0000 | (1 << 21) | imm16(16) | rd, // movk Xrd, #imm, lsl 16
            0xF280_0000 | (2 << 21) | imm16(32) | rd, // movk Xrd, #imm, lsl 32
            0xF280_0000 | (3 << 21) | imm16(48) | rd, // movk Xrd, #imm, lsl 48
        ]
    }

    /// `codebuilder.py ADD_rr_shifted` — `add Xd, Xn, Xm, LSL #imm` (64-bit).
    ///
    /// Upstream aarch64 keeps factor 1 (`aarch64/regalloc.py`
    /// `_prepare_op_gc_load_indexed`); this backend accepts the x86 factor
    /// set (`x86/runner.py` `load_supported_factors`) so `rewrite.py`
    /// `emit_gc_load_or_indexed` can pass 2/4/8 through as a shifted ADD.
    pub(crate) fn emit_add_rr_shifted(&mut self, rd: u8, rn: u8, rm: u8, lsl: u32) {
        let word = encode_add_rr_shifted(rd, rn, rm, lsl);
        dynasm!(self.mc ; .arch aarch64 ; .u32 word);
    }

    /// Scaled register-offset LDR/STR: `<t>, [Xn, Xm, LSL #log2(size)]`
    /// (option=LSL/UXTX, S=1). Used when `factor == abs(size)` so the shift
    /// sits in the addressing mode instead of an `ADD_rr_shifted` on the
    /// index chain.
    pub(crate) fn emit_ldst_rr_scaled(
        &mut self,
        rt: u8,
        rn: u8,
        rm: u8,
        size: usize,
        signed: bool,
        is_float: bool,
        store: bool,
    ) {
        let word = encode_ldst_rr_scaled(rt, rn, rm, size, signed, is_float, store);
        dynasm!(self.mc ; .arch aarch64 ; .u32 word);
    }
}

/// `codebuilder.py ADD_rr_shifted`: sf=1, op=0, S=0, shift=LSL.
fn encode_add_rr_shifted(rd: u8, rn: u8, rm: u8, lsl: u32) -> u32 {
    assert!(
        lsl < 64,
        "ADD_rr_shifted LSL amount must be in 0..63 (got {lsl})"
    );
    let base = 0b10001011000u32;
    (base << 21) | ((rm as u32) << 16) | (lsl << 10) | ((rn as u32) << 5) | (rd as u32)
}

/// Load/store register (register offset), option=LSL/UXTX, S=1.
fn encode_ldst_rr_scaled_word(size: u32, vector: bool, opc: u32, rt: u8, rn: u8, rm: u8) -> u32 {
    debug_assert!(size <= 3 && opc <= 3);
    (size << 30)
        | (0b111 << 27)
        | ((vector as u32) << 26)
        | (opc << 22)
        | (1 << 21)
        | ((rm as u32) << 16)
        | (0b011 << 13)
        | (1 << 12)
        | (0b10 << 10)
        | ((rn as u32) << 5)
        | (rt as u32)
}

/// Map the `emit_load_sized` / `emit_store_sized` size/sign/float branches
/// onto scaled register-offset LDR/STR (S=1).
fn encode_ldst_rr_scaled(
    rt: u8,
    rn: u8,
    rm: u8,
    size: usize,
    signed: bool,
    is_float: bool,
    store: bool,
) -> u32 {
    let (sz, vector, opc) = if is_float {
        debug_assert_eq!(size, 8, "float-kind access is 8 bytes");
        (0b11u32, true, if store { 0b00 } else { 0b01 })
    } else if store {
        let sz = match size {
            1 => 0b00,
            2 => 0b01,
            4 => 0b10,
            _ => 0b11,
        };
        (sz, false, 0b00)
    } else {
        match (size, signed) {
            (1, false) => (0b00, false, 0b01),
            (1, true) => (0b00, false, 0b10),
            (2, false) => (0b01, false, 0b01),
            (2, true) => (0b01, false, 0b10),
            (4, false) => (0b10, false, 0b01),
            (4, true) => (0b10, false, 0b10),
            _ => (0b11, false, 0b01),
        }
    };
    encode_ldst_rr_scaled_word(sz, vector, opc, rt, rn, rm)
}

#[cfg(test)]
mod tests {
    use super::super::assembler::Assembler;
    use dynasmrt::{DynasmApi, dynasm};

    use super::*;

    /// `patch_frame_depth` rewrites the depth placeholder by hand-encoding
    /// four `movz/movk` words.  They must be byte-identical to the fixed
    /// four-word block `emit_mov_imm64_fixed4` (dynasm) emits at the patch
    /// sites, otherwise the patched bridge would load a corrupt depth into
    /// the realloc slowpath.  (The inline sequence below is exactly that
    /// block; the general `emit_mov_imm64` is variable length and is not
    /// used at patch sites.)
    #[test]
    fn frame_depth_patch_words_match_emit_mov_imm64() {
        // (rd, val): the CMP site targets x17, the ARG1 site x1; cover the
        // full 64-bit range so every `movk` hw position is exercised.
        let cases: &[(u32, i64)] = &[
            (17, 0),
            (1, 0xffffff),
            (17, 56),
            (1, 0x1234_5678),
            (17, -1),
            (1, 0x7fff_ffff_ffff_ffff),
            (17, 0x0001_0000_0001_0000),
        ];
        for &(rd, val) in cases {
            let mut mc = Assembler::new(0);
            let r = rd as u8;
            let v = val as u64;
            dynasm!(mc ; .arch aarch64
                ; movz X(r), (v & 0xFFFF) as u32
                ; movk X(r), ((v >> 16) & 0xFFFF) as u32, lsl 16
                ; movk X(r), ((v >> 32) & 0xFFFF) as u32, lsl 32
                ; movk X(r), ((v >> 48) & 0xFFFF) as u32, lsl 48
            );
            let buf = mc.finalize().unwrap();
            let mut expected = [0u32; 4];
            for (i, w) in expected.iter_mut().enumerate() {
                let b = i * 4;
                *w = u32::from_le_bytes([buf[b], buf[b + 1], buf[b + 2], buf[b + 3]]);
            }
            let got = AssemblerARM64::encode_mov_imm64_words(rd, val);
            assert_eq!(got, expected, "rd={rd} val={val:#x}");
        }
    }

    /// `add x16, x1, x2, lsl #3` = 0x8B020C30 (`codebuilder.py ADD_rr_shifted`).
    #[test]
    fn add_rr_shifted_encoding_add_x16_x1_x2_lsl3() {
        let mut mc = Assembler::new(0);
        let word = encode_add_rr_shifted(16, 1, 2, 3);
        dynasm!(mc ; .arch aarch64 ; .u32 word);
        let buf = mc.finalize().unwrap();
        let got = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
        assert_eq!(got, 0x8B02_0C30);
    }

    fn emit_word(word: u32) -> u32 {
        let mut mc = Assembler::new(0);
        dynasm!(mc ; .arch aarch64 ; .u32 word);
        let buf = mc.finalize().unwrap();
        u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])
    }

    /// `ldr x0, [x1, x2, lsl #3]` = 0xF8627820.
    #[test]
    fn ldst_rr_scaled_ldr_x0_x1_x2_lsl3() {
        let word = encode_ldst_rr_scaled(0, 1, 2, 8, false, false, false);
        assert_eq!(emit_word(word), 0xF862_7820);
    }

    /// `str x0, [x1, x2, lsl #3]` = 0xF8227820.
    #[test]
    fn ldst_rr_scaled_str_x0_x1_x2_lsl3() {
        let word = encode_ldst_rr_scaled(0, 1, 2, 8, false, false, true);
        assert_eq!(emit_word(word), 0xF822_7820);
    }

    #[test]
    fn ldst_rr_scaled_known_encodings() {
        let cases: &[(u8, u8, u8, usize, bool, bool, bool, u32)] = &[
            (0, 1, 2, 8, false, false, false, 0xF862_7820), // ldr x0, [x1, x2, lsl #3]
            (0, 1, 2, 8, false, false, true, 0xF822_7820),  // str x0, [x1, x2, lsl #3]
            (0, 1, 2, 4, false, false, false, 0xB862_7820), // ldr w0, [x1, x2, lsl #2]
            (0, 1, 2, 4, false, false, true, 0xB822_7820),  // str w0, [x1, x2, lsl #2]
            (0, 1, 2, 2, false, false, false, 0x7862_7820), // ldrh w0, [x1, x2, lsl #1]
            (0, 1, 2, 2, false, false, true, 0x7822_7820),  // strh w0, [x1, x2, lsl #1]
            (0, 1, 2, 4, true, false, false, 0xB8A2_7820),  // ldrsw x0, [x1, x2, lsl #2]
            (0, 1, 2, 2, true, false, false, 0x78A2_7820),  // ldrsh x0, [x1, x2, lsl #1]
            (0, 1, 2, 1, false, false, false, 0x3862_7820), // ldrb w0, [x1, x2]
            (0, 1, 2, 1, true, false, false, 0x38A2_7820),  // ldrsb x0, [x1, x2]
            (0, 1, 2, 1, false, false, true, 0x3822_7820),  // strb w0, [x1, x2]
            (0, 1, 2, 8, false, true, false, 0xFC62_7820),  // ldr d0, [x1, x2, lsl #3]
            (0, 1, 2, 8, false, true, true, 0xFC22_7820),   // str d0, [x1, x2, lsl #3]
        ];
        for &(rt, rn, rm, size, signed, is_float, store, expected) in cases {
            assert_eq!(
                encode_ldst_rr_scaled(rt, rn, rm, size, signed, is_float, store),
                expected,
                "size={size} signed={signed} float={is_float} store={store}"
            );
        }
    }
}
