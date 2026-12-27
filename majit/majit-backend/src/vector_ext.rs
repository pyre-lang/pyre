//! Backend vector extension descriptor and operation restrictions.
//!
//! Mirrors `rpython/jit/backend/llsupport/vector_ext.py`: `TypeRestrict`,
//! `OpRestrict` (and its `GuardRestrict`, `LoadRestrict`, `StoreRestrict`,
//! `OpMatchSizeTypeFirst` specializations), and `VectorExt`.

pub use majit_gc::rewrite::{SimplifiedScale, cpu_simplify_scale};
use majit_ir::{Op, OpCode, OpRef, VectorizationInfo};

/// `rpython/jit/backend/llsupport/vector_ext.py` `TypeRestrict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeRestrict {
    pub datatype: char,
    pub bytesize: i32,
    pub count: i32,
    pub sign: i32,
}

impl TypeRestrict {
    pub const ANY_TYPE: char = '\0';
    pub const ANY_SIZE: i32 = -1;
    pub const ANY_SIGN: i32 = -1;
    pub const ANY_COUNT: i32 = -1;
    pub const SIGNED: i32 = 1;
    pub const UNSIGNED: i32 = 0;

    /// `TypeRestrict.__init__`.
    pub const fn new(datatype: char, bytesize: i32, count: i32, sign: i32) -> Self {
        Self {
            datatype,
            bytesize,
            count,
            sign,
        }
    }

    /// `TypeRestrict.any_size`.
    #[inline]
    pub const fn any_size(&self) -> bool {
        self.bytesize == Self::ANY_SIZE
    }

    /// `TypeRestrict.any_count`.
    #[inline]
    pub const fn any_count(&self) -> bool {
        self.count == Self::ANY_COUNT
    }

    /// `TypeRestrict.max_input_count`.
    pub const fn max_input_count(&self, count: usize) -> usize {
        if self.count != Self::ANY_COUNT {
            self.count as usize
        } else {
            count
        }
    }

    /// `TypeRestrict.check`.
    pub fn check(&self, vecinfo: &VectorizationInfo) -> Result<(), String> {
        assert!(vecinfo.datatype != '\0');
        if self.datatype != Self::ANY_TYPE && self.datatype != vecinfo.datatype {
            return Err(format!(
                "type mismatch {} != {}",
                self.datatype, vecinfo.datatype
            ));
        }
        assert!(vecinfo.bytesize > 0);
        if !self.any_size() && self.bytesize != vecinfo.bytesize as i32 {
            return Err(format!(
                "bytesize mismatch {} != {}",
                self.bytesize, vecinfo.bytesize
            ));
        }
        assert!(vecinfo.count > 0);
        if self.count != Self::ANY_COUNT && (vecinfo.count as i32) < self.count {
            return Err(format!("count mismatch {} < {}", self.count, vecinfo.count));
        }
        // Upstream `vector_ext.py` `TypeRestrict.check` has a dormant typo
        // (`bool(self.sign) == vecinfo.sign`, where `VectorizationInfo._attrs_`
        // declares `signed` and all `TR_*` constants pass `ANY_SIGN`). Check
        // the semantically intended mismatch against `vecinfo.signed`.
        if self.sign != Self::ANY_SIGN && vecinfo.signed != (self.sign != 0) {
            return Err(format!("sign mismatch {} != {}", self.sign, vecinfo.signed));
        }
        Ok(())
    }
}

/// `vector_ext.py` `TR_ANY`.
pub const TR_ANY: TypeRestrict = TypeRestrict::new(
    TypeRestrict::ANY_TYPE,
    TypeRestrict::ANY_SIZE,
    TypeRestrict::ANY_COUNT,
    TypeRestrict::ANY_SIGN,
);
/// `vector_ext.py` `TR_ANY_FLOAT`.
pub const TR_ANY_FLOAT: TypeRestrict = TypeRestrict::new(
    'f',
    TypeRestrict::ANY_SIZE,
    TypeRestrict::ANY_COUNT,
    TypeRestrict::ANY_SIGN,
);
/// `vector_ext.py` `TR_ANY_INTEGER`.
pub const TR_ANY_INTEGER: TypeRestrict = TypeRestrict::new(
    'i',
    TypeRestrict::ANY_SIZE,
    TypeRestrict::ANY_COUNT,
    TypeRestrict::ANY_SIGN,
);
/// `vector_ext.py` `TR_FLOAT_2`.
pub const TR_FLOAT_2: TypeRestrict = TypeRestrict::new('f', 4, 2, TypeRestrict::ANY_SIGN);
/// `vector_ext.py` `TR_DOUBLE_2`.
pub const TR_DOUBLE_2: TypeRestrict = TypeRestrict::new('f', 8, 2, TypeRestrict::ANY_SIGN);
/// `vector_ext.py` `TR_INT32_2`.
pub const TR_INT32_2: TypeRestrict = TypeRestrict::new('i', 4, 2, TypeRestrict::ANY_SIGN);
/// `vector_ext.py` `TR_INT64_2`.
pub const TR_INT64_2: TypeRestrict = TypeRestrict::new('i', 8, 2, TypeRestrict::ANY_SIGN);

/// Return `(from_bytesize, to_bytesize, input_bytesize)` for a typecast op.
///
/// Mirrors `resoperation.py` `SignExtOp.{cast_to_bytesize, cast_input_bytesize}`
/// and static typecast properties.
pub fn typecast_bytesizes<F>(op: &Op, vec_reg_size: i32, mut get_vecinfo: F) -> (i32, i32, i32)
where
    F: FnMut(OpRef) -> VectorizationInfo,
{
    if matches!(op.opcode, OpCode::IntSignext | OpCode::VecIntSignext) {
        let from_bytesize = get_vecinfo(op.arg(0).to_opref()).getbytesize() as i32;
        assert!(
            op.num_args() > 1,
            "INT_SIGNEXT/VEC_INT_SIGNEXT requires arg 1 (resoperation.py SignExtOp.cast_to_bytesize)"
        );
        let to_bytesize = op.arg(1).const_int().expect(
            "INT_SIGNEXT/VEC_INT_SIGNEXT arg 1 must be ConstInt (resoperation.py SignExtOp.cast_to_bytesize)",
        ) as i32;
        (from_bytesize, to_bytesize, vec_reg_size)
    } else {
        let from_bytesize = op.opcode.cast_from_bytesize_static().unwrap_or(8);
        let to_bytesize = op.opcode.cast_to_bytesize_static().unwrap_or(8);
        let input_bytesize = from_bytesize * op.opcode.cast_count_static();
        (from_bytesize, to_bytesize, input_bytesize)
    }
}

/// Dispatch tag for `OpRestrict` subclasses in `vector_ext.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OpRestrictKind {
    /// `OpRestrict`.
    Default,
    /// `GuardRestrict`.
    Guard,
    /// `LoadRestrict`.
    Load,
    /// `StoreRestrict`.
    Store,
    /// `OpMatchSizeTypeFirst`.
    MatchSizeTypeFirst,
}

/// `rpython/jit/backend/llsupport/vector_ext.py` `OpRestrict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct OpRestrict {
    pub kind: OpRestrictKind,
    pub argument_restrictions: &'static [Option<TypeRestrict>],
}

/// `vector_ext.py` `OR_MSTF_I`.
pub const OR_MSTF_I: OpRestrict = OpRestrict {
    kind: OpRestrictKind::MatchSizeTypeFirst,
    argument_restrictions: &[Some(TR_ANY_INTEGER), Some(TR_ANY_INTEGER)],
};
/// `vector_ext.py` `OR_MSTF_F`.
pub const OR_MSTF_F: OpRestrict = OpRestrict {
    kind: OpRestrictKind::MatchSizeTypeFirst,
    argument_restrictions: &[Some(TR_ANY_FLOAT), Some(TR_ANY_FLOAT)],
};
/// `vector_ext.py` `STORE_RESTRICT`.
pub const STORE_RESTRICT: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Store,
    argument_restrictions: &[None, None, Some(TR_ANY)],
};
/// `vector_ext.py` `LOAD_RESTRICT`.
pub const LOAD_RESTRICT: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Load,
    argument_restrictions: &[],
};
/// `vector_ext.py` `GUARD_RESTRICT`.
pub const GUARD_RESTRICT: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Guard,
    argument_restrictions: &[Some(TR_ANY_INTEGER)],
};

const OR_FLOAT_1: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_ANY_FLOAT)],
};
const OR_FLOAT_2: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_ANY_FLOAT), Some(TR_ANY_FLOAT)],
};
const OR_INT_1: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_ANY_INTEGER)],
};
const OR_INT_2: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_ANY_INTEGER), Some(TR_ANY_INTEGER)],
};
const OR_DOUBLE_2: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_DOUBLE_2)],
};
const OR_INT32_2: OpRestrict = OpRestrict {
    kind: OpRestrictKind::Default,
    argument_restrictions: &[Some(TR_INT32_2)],
};

impl OpRestrict {
    /// Return the per-argument restriction slice.
    #[inline]
    pub const fn argument_restrictions(&self) -> &'static [Option<TypeRestrict>] {
        self.argument_restrictions
    }

    /// `OpRestrict.crop_to_size` / `StoreRestrict.crop_to_size`.
    pub fn crop_to_size(&self, op: &Op, index: usize) -> i32 {
        match self.kind {
            OpRestrictKind::Store => {
                let descr = op
                    .getdescr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                let arr = descr
                    .as_array_descr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                arr.item_size() as i32
            }
            _ => {
                self.argument_restrictions[index]
                    .expect("crop_to_size requires a TypeRestrict for this argument")
                    .bytesize
            }
        }
    }

    /// `OpRestrict.must_crop_vector` / `StoreRestrict.must_crop_vector`.
    pub fn must_crop_vector(&self, op: &Op, index: usize, arg_vecinfo: &VectorizationInfo) -> bool {
        let size = arg_vecinfo.bytesize as i32;
        match self.kind {
            OpRestrictKind::Store => self.crop_to_size(op, index) != size,
            _ => {
                let restrict = self.argument_restrictions[index]
                    .expect("must_crop_vector requires a TypeRestrict for this argument");
                let newsize = self.crop_to_size(op, index);
                !restrict.any_size() && newsize != size
            }
        }
    }

    /// `OpRestrict.opcount_filling_vector_register` and subclass overrides.
    pub fn opcount_filling_vector_register<F>(
        &self,
        op: &Op,
        vec_reg_size: i32,
        mut get_vecinfo: F,
    ) -> usize
    where
        F: FnMut(OpRef) -> VectorizationInfo,
    {
        match self.kind {
            OpRestrictKind::Load => {
                assert!(op.opcode.is_primitive_load());
                let descr = op
                    .getdescr()
                    .expect("LoadRestrict requires ArrayDescr (vector_ext.py LoadRestrict)");
                let arr = descr
                    .as_array_descr()
                    .expect("LoadRestrict requires ArrayDescr (vector_ext.py LoadRestrict)");
                let bytesize = arr.item_size() as i32;
                assert!(bytesize > 0, "array item size must be positive");
                (vec_reg_size / bytesize) as usize
            }
            OpRestrictKind::Store => {
                assert!(op.opcode.is_primitive_store());
                let descr = op
                    .getdescr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                let arr = descr
                    .as_array_descr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                let bytesize = arr.item_size() as i32;
                assert!(bytesize > 0, "array item size must be positive");
                (vec_reg_size / bytesize) as usize
            }
            OpRestrictKind::Guard => {
                let bytesize = get_vecinfo(op.arg(0).to_opref()).getbytesize() as i32;
                assert!(bytesize > 0, "guard arg bytesize must be positive");
                (vec_reg_size / bytesize) as usize
            }
            OpRestrictKind::Default | OpRestrictKind::MatchSizeTypeFirst => {
                if op.opcode.is_typecast() {
                    let (from_bytesize, to_bytesize, input_bytesize) =
                        typecast_bytesizes(op, vec_reg_size, get_vecinfo);
                    if to_bytesize <= from_bytesize {
                        assert!(from_bytesize > 0, "cast_from_bytesize must be positive");
                        return (input_bytesize / from_bytesize) as usize;
                    }
                    assert!(to_bytesize > 0, "cast_to_bytesize must be positive");
                    return (vec_reg_size / to_bytesize) as usize;
                }
                let bytesize = get_vecinfo(op.pos().get()).getbytesize() as i32;
                assert!(bytesize > 0, "vecinfo bytesize must be positive");
                (vec_reg_size / bytesize) as usize
            }
        }
    }

    /// `OpRestrict.check_operation` and subclass overrides (`LoadRestrict`,
    /// `StoreRestrict`, `OpMatchSizeTypeFirst`).
    pub fn check_operation<F, E>(
        &self,
        op: &Op,
        load_supported_factors: &[i64],
        mut get_vecinfo: F,
        mut emit_prescale: E,
    ) -> Result<Option<Vec<OpRef>>, String>
    where
        F: FnMut(OpRef) -> VectorizationInfo,
        E: FnMut(OpCode, OpRef, i64) -> OpRef,
    {
        match self.kind {
            OpRestrictKind::Load => {
                let descr = op
                    .getdescr()
                    .expect("LoadRestrict requires ArrayDescr (vector_ext.py LoadRestrict)");
                let arr = descr
                    .as_array_descr()
                    .expect("LoadRestrict requires ArrayDescr (vector_ext.py LoadRestrict)");
                let itemsize = arr.item_size() as i64;
                let ofs = arr.base_size() as i64;
                let mut args = vec![
                    op.arg(0).to_opref(),
                    op.arg(1).to_opref(),
                    OpRef::const_int(1),
                    OpRef::const_int(ofs),
                ];
                if op.opcode.is_getarrayitem()
                    || matches!(
                        op.opcode,
                        OpCode::GetarrayitemRawI | OpCode::GetarrayitemRawF
                    )
                {
                    let index_box = op.arg(1);
                    let (scale, offset, simplified) = cpu_simplify_scale(
                        load_supported_factors,
                        &index_box,
                        index_box.const_int(),
                        itemsize,
                        ofs,
                    );
                    args[2] = OpRef::const_int(scale);
                    args[3] = OpRef::const_int(offset);
                    if let SimplifiedScale::PreScale {
                        opcode,
                        lhs,
                        rhs_const,
                    } = simplified
                    {
                        args[1] = emit_prescale(opcode, lhs, rhs_const);
                    }
                }
                Ok(Some(args))
            }
            OpRestrictKind::Store => {
                let descr = op
                    .getdescr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                let arr = descr
                    .as_array_descr()
                    .expect("StoreRestrict requires ArrayDescr (vector_ext.py StoreRestrict)");
                let itemsize = arr.item_size() as i64;
                let ofs = arr.base_size() as i64;
                let mut args = vec![
                    op.arg(0).to_opref(),
                    op.arg(1).to_opref(),
                    op.arg(2).to_opref(),
                    OpRef::const_int(1),
                    OpRef::const_int(ofs),
                ];
                if op.opcode.is_setarrayitem() {
                    let index_box = op.arg(1);
                    let (scale, offset, simplified) = cpu_simplify_scale(
                        load_supported_factors,
                        &index_box,
                        index_box.const_int(),
                        itemsize,
                        ofs,
                    );
                    args[3] = OpRef::const_int(scale);
                    args[4] = OpRef::const_int(offset);
                    if let SimplifiedScale::PreScale {
                        opcode,
                        lhs,
                        rhs_const,
                    } = simplified
                    {
                        args[1] = emit_prescale(opcode, lhs, rhs_const);
                    }
                }
                Ok(Some(args))
            }
            OpRestrictKind::MatchSizeTypeFirst => {
                let mut first = None;
                for i in 0..op.num_args() {
                    let arg = op.arg(i);
                    if !arg.is_constant() {
                        first = Some(arg.to_opref());
                        break;
                    }
                }
                let arg0 = first.expect(
                    "OpMatchSizeTypeFirst requires at least one non-constant argument \
                     (vector_ext.py OpMatchSizeTypeFirst.check_operation)",
                );
                let vecinfo = get_vecinfo(arg0);
                let bytesize = vecinfo.bytesize;
                let datatype = vecinfo.datatype;
                for i in 0..op.num_args() {
                    let arg = op.arg(i);
                    if arg.is_constant() {
                        continue;
                    }
                    let cur = get_vecinfo(arg.to_opref());
                    if cur.bytesize != bytesize {
                        return Err(String::from("op match size first type failed"));
                    }
                    if cur.datatype != datatype {
                        return Err(String::from("op match size first type failed (datatype)"));
                    }
                }
                Ok(None)
            }
            OpRestrictKind::Default | OpRestrictKind::Guard => Ok(None),
        }
    }
}

/// `rpython/jit/backend/llsupport/vector_ext.py` `VectorExt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VectorExt {
    enabled: bool,
    pub register_size: usize,
    accum: bool,
    setup: bool,
    pub should_align_unroll: bool,
}

impl Default for VectorExt {
    fn default() -> Self {
        Self::new()
    }
}

impl VectorExt {
    /// `VectorExt.__init__`.
    pub const fn new() -> Self {
        Self {
            enabled: false,
            register_size: 0,
            accum: false,
            setup: false,
            should_align_unroll: true,
        }
    }

    /// Construct an enabled `VectorExt` for a backend with the given register size.
    pub const fn with_size(vec_size: usize, accum: bool) -> Self {
        Self {
            enabled: vec_size != 0,
            register_size: vec_size,
            accum,
            setup: true,
            should_align_unroll: true,
        }
    }

    /// `VectorExt.is_setup`.
    pub const fn is_setup(&self) -> bool {
        self.setup
    }

    /// `VectorExt.enable`.
    pub fn enable(&mut self, vec_size: usize, accum: bool) {
        self.enabled = vec_size != 0;
        self.register_size = vec_size;
        self.accum = accum;
    }

    /// `VectorExt.is_enabled`.
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// `VectorExt.vec_size`.
    pub const fn vec_size(&self) -> usize {
        self.register_size
    }

    /// `VectorExt.supports_accumulation`.
    pub const fn supports_accumulation(&self) -> bool {
        self.accum
    }

    /// `VectorExt.get_operation_restriction` / `TR_MAPPING`.
    pub fn get_operation_restriction(&self, op: &Op) -> Result<OpRestrict, String> {
        match op.opcode.to_vector() {
            Some(
                OpCode::VecIntAdd
                | OpCode::VecIntSub
                | OpCode::VecIntMul
                | OpCode::VecIntAnd
                | OpCode::VecIntOr
                | OpCode::VecIntXor
                | OpCode::VecIntEq
                | OpCode::VecIntNe,
            ) => Ok(OR_MSTF_I),
            Some(
                OpCode::VecFloatAdd
                | OpCode::VecFloatSub
                | OpCode::VecFloatMul
                | OpCode::VecFloatTrueDiv,
            ) => Ok(OR_MSTF_F),
            Some(OpCode::VecFloatAbs | OpCode::VecFloatNeg) => Ok(OR_FLOAT_1),
            Some(OpCode::VecStore) => Ok(STORE_RESTRICT),
            Some(OpCode::VecLoadI | OpCode::VecLoadF) => Ok(LOAD_RESTRICT),
            Some(OpCode::VecGuardTrue | OpCode::VecGuardFalse) => Ok(GUARD_RESTRICT),
            Some(OpCode::VecIntSignext) => Ok(OR_INT_1),
            Some(OpCode::VecCastFloatToSinglefloat | OpCode::VecCastFloatToInt) => Ok(OR_DOUBLE_2),
            Some(OpCode::VecCastSinglefloatToFloat | OpCode::VecCastIntToFloat) => Ok(OR_INT32_2),
            Some(OpCode::VecFloatEq | OpCode::VecFloatNe) => Ok(OR_FLOAT_2),
            Some(OpCode::VecIntIsTrue) => Ok(OR_INT_2),
            _ => Err(format!("could not get OpRestrict for {:?}", op.opcode)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use majit_ir::descr::{ArrayDescr, Descr};
    use majit_ir::operand::Operand;
    use majit_ir::{CompileArena, InputArg, Type, Value};
    use std::sync::Arc;

    #[derive(Debug)]
    struct CustomArrayDescr {
        base: usize,
        item: usize,
        ty: Type,
    }

    impl Descr for CustomArrayDescr {
        fn index(&self) -> u32 {
            u32::MAX
        }
        fn as_array_descr(&self) -> Option<&dyn ArrayDescr> {
            Some(self)
        }
    }

    impl ArrayDescr for CustomArrayDescr {
        fn base_size(&self) -> usize {
            self.base
        }
        fn item_size(&self) -> usize {
            self.item
        }
        fn type_id(&self) -> u32 {
            0
        }
        fn item_type(&self) -> Type {
            self.ty
        }
    }

    fn make_vecinfo(datatype: char, bytesize: i8, signed: bool, count: i16) -> VectorizationInfo {
        let mut vi = VectorizationInfo::new();
        vi.setinfo(datatype, bytesize, signed);
        vi.count = count;
        vi
    }

    #[test]
    fn type_restrict_checks_type_size_count_and_sign() {
        let ok = make_vecinfo('i', 4, true, 2);
        assert!(TR_INT32_2.check(&ok).is_ok());

        let bad_type = make_vecinfo('f', 4, false, 2);
        assert!(TR_INT32_2.check(&bad_type).is_err());

        let bad_size = make_vecinfo('i', 8, true, 2);
        assert!(TR_INT32_2.check(&bad_size).is_err());

        let bad_count = make_vecinfo('i', 4, true, 1);
        assert!(TR_INT32_2.check(&bad_count).is_err());

        let unsigned_only = TypeRestrict::new('i', 4, 2, TypeRestrict::UNSIGNED);
        assert!(unsigned_only.check(&ok).is_err());
        let unsigned_val = make_vecinfo('i', 4, false, 2);
        assert!(unsigned_only.check(&unsigned_val).is_ok());
    }

    #[test]
    fn op_match_size_type_first_rejects_mismatched_args() {
        let i0 = InputArg::from_type_rc(Type::Int, 0);
        let i1 = InputArg::from_type_rc(Type::Int, 1);
        let op = Op::new(
            OpCode::IntAdd,
            &[
                Operand::from_bound_inputarg(&i0),
                Operand::from_bound_inputarg(&i1),
            ],
        );
        let vext = VectorExt::with_size(16, false);
        let restrict = vext.get_operation_restriction(&op).unwrap();

        let err_size = restrict.check_operation(
            &op,
            &[1],
            |r| {
                if r == i0.opref() {
                    make_vecinfo('i', 4, true, 2)
                } else {
                    make_vecinfo('i', 8, true, 2)
                }
            },
            |_, _, _| OpRef::NONE,
        );
        assert!(err_size.is_err());

        let err_type = restrict.check_operation(
            &op,
            &[1],
            |r| {
                if r == i0.opref() {
                    make_vecinfo('i', 8, true, 2)
                } else {
                    make_vecinfo('f', 8, false, 2)
                }
            },
            |_, _, _| OpRef::NONE,
        );
        assert!(err_type.is_err());

        let ok = restrict.check_operation(
            &op,
            &[1],
            |_| make_vecinfo('i', 8, true, 2),
            |_, _, _| OpRef::NONE,
        );
        assert_eq!(ok, Ok(None));
    }

    #[test]
    fn load_and_store_restrict_accept_custom_array_descr_and_simplify_scale() {
        let arena = CompileArena::new();
        let arr = InputArg::from_type_rc(Type::Ref, 0);
        let idx = InputArg::from_type_rc(Type::Int, 1);
        let val = InputArg::from_type_rc(Type::Int, 2);
        let c3 = arena.mint_const(Value::Int(3));

        let descr_8 = Arc::new(CustomArrayDescr {
            base: 16,
            item: 8,
            ty: Type::Int,
        });
        let descr_3 = Arc::new(CustomArrayDescr {
            base: 16,
            item: 3,
            ty: Type::Int,
        });
        let vext = VectorExt::with_size(16, false);

        // Power-of-two factor not in supported list -> IntLshift.
        let load_pow2 = Op::with_descr(
            OpCode::GetarrayitemGcI,
            &[
                Operand::from_bound_inputarg(&arr),
                Operand::from_bound_inputarg(&idx),
            ],
            descr_8.clone(),
        );
        let load_restrict = vext.get_operation_restriction(&load_pow2).unwrap();
        let mut emitted = Vec::new();
        let args = load_restrict
            .check_operation(
                &load_pow2,
                &[1],
                |_| make_vecinfo('i', 8, true, 1),
                |opcode, lhs, rhs| {
                    let pos = OpRef::int_op(99);
                    emitted.push((opcode, lhs, rhs, pos));
                    pos
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            emitted,
            vec![(OpCode::IntLshift, idx.opref(), 3, OpRef::int_op(99))]
        );
        assert_eq!(
            args,
            vec![
                arr.opref(),
                OpRef::int_op(99),
                OpRef::const_int(1),
                OpRef::const_int(16),
            ]
        );
        assert_eq!(
            load_restrict.opcount_filling_vector_register(&load_pow2, 16, |_| {
                make_vecinfo('i', 8, true, 1)
            }),
            2
        );

        // Non-power-of-two factor -> IntMul.
        let load_non_pow2 = Op::with_descr(
            OpCode::GetarrayitemGcI,
            &[
                Operand::from_bound_inputarg(&arr),
                Operand::from_bound_inputarg(&idx),
            ],
            descr_3,
        );
        let mut emitted_mul = Vec::new();
        let args = load_restrict
            .check_operation(
                &load_non_pow2,
                &[1],
                |_| make_vecinfo('i', 8, true, 1),
                |opcode, lhs, rhs| {
                    let pos = OpRef::int_op(100);
                    emitted_mul.push((opcode, lhs, rhs, pos));
                    pos
                },
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            emitted_mul,
            vec![(OpCode::IntMul, idx.opref(), 3, OpRef::int_op(100))]
        );
        assert_eq!(args[1], OpRef::int_op(100));
        assert_eq!(args[2], OpRef::const_int(1));
        assert_eq!(args[3], OpRef::const_int(16));

        // Supported factor pass-through.
        let mut emitted_pass = false;
        let args = load_restrict
            .check_operation(
                &load_pow2,
                &[1, 2, 4, 8],
                |_| make_vecinfo('i', 8, true, 1),
                |_, _, _| {
                    emitted_pass = true;
                    OpRef::NONE
                },
            )
            .unwrap()
            .unwrap();
        assert!(!emitted_pass);
        assert_eq!(
            args,
            vec![
                arr.opref(),
                idx.opref(),
                OpRef::const_int(8),
                OpRef::const_int(16),
            ]
        );

        // Const index fold on SetarrayitemGc.
        let store_const = Op::with_descr(
            OpCode::SetarrayitemGc,
            &[
                Operand::from_bound_inputarg(&arr),
                c3,
                Operand::from_bound_inputarg(&val),
            ],
            descr_8,
        );
        let store_restrict = vext.get_operation_restriction(&store_const).unwrap();
        let args = store_restrict
            .check_operation(
                &store_const,
                &[1],
                |_| make_vecinfo('i', 8, true, 1),
                |_, _, _| panic!("const index must fold without emitting"),
            )
            .unwrap()
            .unwrap();
        assert_eq!(
            args,
            vec![
                arr.opref(),
                c3.to_opref(),
                val.opref(),
                OpRef::const_int(1),
                OpRef::const_int(16 + 3 * 8),
            ]
        );
        assert_eq!(
            store_restrict.opcount_filling_vector_register(&store_const, 16, |_| {
                make_vecinfo('i', 8, true, 1)
            }),
            2
        );
    }

    #[test]
    fn vector_ext_rejects_unsupported_op() {
        let vext = VectorExt::with_size(16, false);
        let call = Op::new(OpCode::CallI, &[]);
        let jump = Op::new(OpCode::Jump, &[]);
        assert!(vext.get_operation_restriction(&call).is_err());
        assert!(vext.get_operation_restriction(&jump).is_err());
    }

    #[test]
    #[should_panic(expected = "OpMatchSizeTypeFirst requires at least one non-constant argument")]
    fn op_match_size_type_first_rejects_all_constant_op() {
        let arena = CompileArena::new();
        let c1 = arena.mint_const(Value::Int(1));
        let c2 = arena.mint_const(Value::Int(2));
        let op = Op::new(OpCode::IntAdd, &[c1, c2]);
        let vext = VectorExt::with_size(16, false);
        let restrict = vext.get_operation_restriction(&op).unwrap();
        let _ = restrict.check_operation(
            &op,
            &[1],
            |_| make_vecinfo('i', 8, true, 2),
            |_, _, _| OpRef::NONE,
        );
    }
}
