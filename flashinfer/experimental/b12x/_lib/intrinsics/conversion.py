# Copyright (c) 2025 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Low-precision numeric conversion intrinsics."""

from cutlass import Float32
from cutlass.cutlass_dsl import T
from typing import Tuple
from cutlass import Uint16
from cutlass import Uint32
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm


# =============================================================================
# FP8 E4M3 Intrinsics
# =============================================================================


@dsl_user_op
def cvt_f32_to_e4m3(a: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert float32 to E4M3 using native cvt.rn.satfinite.e4m3x2.f32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 fp8_pair;
                .reg .f32 zero;
                mov.f32 zero, 0f00000000;
                cvt.rn.satfinite.e4m3x2.f32 fp8_pair, zero, $1;
                cvt.u32.u16 $0, fp8_pair;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def cvt_f32x4_to_e4m3x4(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Convert 4 float32 values to 4 packed E4M3 bytes (v0 in the low byte)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 lo, hi;
                cvt.rn.satfinite.e4m3x2.f32 lo, $2, $1;
                cvt.rn.satfinite.e4m3x2.f32 hi, $4, $3;
                mov.b32 $0, {lo, hi};
            }
            """,
            "=r,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nvfp4_scale_from_amax(
    block_amax: Float32, global_scale: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute block_amax * reciprocal_global_scale / 6 with CUDA tensor-scalar semantics."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(block_amax).ir_value(loc=loc, ip=ip),
                Float32(global_scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f64 amax_d, gs_d, q_d, six_d;
                cvt.f64.f32 amax_d, $1;
                cvt.f64.f32 gs_d, $2;
                mov.f64 six_d, 0d4018000000000000;
                mul.rn.f64 q_d, amax_d, gs_d;
                div.rn.f64 q_d, q_d, six_d;
                cvt.rn.f32.f64 $0, q_d;
            }
            """,
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fp8_e4m3_to_f32(fp8_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Decode the low E4M3 byte, including subnormals and signed zero."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(fp8_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 source, low, high;
                .reg .b32 pair;
                cvt.u16.u32 source, $1;
                cvt.rn.f16x2.e4m3x2 pair, source;
                mov.b32 {low, high}, pair;
                cvt.f32.f16 $0, low;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fp8_e4m3_to_f32_and_rcp(fp8_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Return the decoded E4M3 reciprocal, or zero for either signed zero."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(fp8_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred zero;
                .reg .b16 source, low, high;
                .reg .b32 pair;
                .reg .f32 value, reciprocal;
                cvt.u16.u32 source, $1;
                cvt.rn.f16x2.e4m3x2 pair, source;
                mov.b32 {low, high}, pair;
                cvt.f32.f16 value, low;
                setp.eq.f32 zero, value, 0f00000000;
                rcp.approx.ftz.f32 reciprocal, value;
                selp.f32 $0, 0f00000000, reciprocal, zero;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# E4M3 -> F16/F32 Native Conversion Intrinsics
# =============================================================================


@dsl_user_op
def cvt_e4m3x2_to_f16x2_pair(
    packed_u32: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Decode 4 e4m3 bytes (packed u32) into 2 x f16x2 pairs."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 b16_01, b16_23;
            .reg .b32 hi32;
            cvt.u16.u32 b16_01, $2;
            shr.b32 hi32, $2, 16;
            cvt.u16.u32 b16_23, hi32;
            cvt.rn.f16x2.e4m3x2 $0, b16_01;
            cvt.rn.f16x2.e4m3x2 $1, b16_23;
        }
        """,
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f16x2_to_f32x2(packed_h2: Uint32, *, loc=None, ip=None) -> Tuple[Float32, Float32]:
    """Unpack f16x2 (u32) to two f32 values."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(f32, f32)>"),
        [Uint32(packed_h2).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 $0, lo;
            cvt.f32.f16 $1, hi;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@cute.jit
def cvt_e4m3x4_to_f32x4(
    packed_u32: Uint32,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Decode 4 e4m3 bytes (packed u32) to 4 x f32 via hw-native e4m3->f16->f32."""
    h01, h23 = cvt_e4m3x2_to_f16x2_pair(packed_u32)
    f0, f1 = f16x2_to_f32x2(h01)
    f2, f3 = f16x2_to_f32x2(h23)
    return f0, f1, f2, f3


@dsl_user_op
def cvt_e4m3_to_f32_via_f16(fp8_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert single E4M3 byte to f32 via hw-native cvt.rn.f16x2.e4m3x2."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(fp8_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 fp8_pair;
                .reg .b32 h2;
                .reg .b16 lo, hi;
                cvt.u16.u32 fp8_pair, $1;
                cvt.rn.f16x2.e4m3x2 h2, fp8_pair;
                mov.b32 {lo, hi}, h2;
                cvt.f32.f16 $0, lo;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_w4a16_packed_e4m3_scale_to_f32(
    packed_byte: Uint32, *, loc=None, ip=None
) -> Float32:
    """Scalar mirror of packed_dequant_e4m3x4_to_bfloat2x2 for W4A16 scales."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(packed_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 bits, tmp;
                .reg .b16 bf;
                and.b32 bits, $1, 0x80;
                shl.b32 bits, bits, 7;
                and.b32 tmp, $1, 0x7f;
                shl.b32 tmp, tmp, 4;
                or.b32 bits, bits, tmp;
                cvt.u16.u32 bf, bits;
                cvt.f32.bf16 $0, bf;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def dequant_kv_e4m3_pair_to_bf16x2(
    p0: Uint16, p1: Uint16, scale_f: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """FP8 -> BF16 K dequant for the BF16-QK m16n8k16 B operand.

    Byte-for-byte mirror of FlashInfer's sparse_mla prefill BF16-QK inline
    sequence (prefill_kernel.cuh:240-251): two ``cvt.rn.f16x2.e4m3x2`` decode
    the two e4m3 byte-pairs ``p0``/``p1`` (each a u16 holding two consecutive
    e4m3 K-dims), multiply the four resulting f16 lanes by the per-(token,blk)
    UE8M0 ``scale_f`` in f32, then two ``cvt.rn.bf16x2.f32`` pack them back to
    the bf16x2 ``b0``/``b1`` MMA operands. NON-saturating cvt (matches the
    reference; the K magnitudes are bounded by the e4m3 range so satfinite is a
    no-op, and the ref emits plain ``cvt.rn.bf16x2.f32``)."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint16(p0).ir_value(loc=loc, ip=ip),
            Uint16(p1).ir_value(loc=loc, ip=ip),
            Float32(scale_f).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 h2_0, h2_1;
            .reg .b16 l0, h0, l1, h1;
            .reg .f32 fk0, fk1, fk2, fk3;
            cvt.rn.f16x2.e4m3x2 h2_0, $2;
            cvt.rn.f16x2.e4m3x2 h2_1, $3;
            mov.b32 {l0, h0}, h2_0;
            mov.b32 {l1, h1}, h2_1;
            cvt.f32.f16 fk0, l0;
            cvt.f32.f16 fk1, h0;
            cvt.f32.f16 fk2, l1;
            cvt.f32.f16 fk3, h1;
            mul.f32 fk0, fk0, $4;
            mul.f32 fk1, fk1, $4;
            mul.f32 fk2, fk2, $4;
            mul.f32 fk3, fk3, $4;
            cvt.rn.bf16x2.f32 $0, fk1, fk0;
            cvt.rn.bf16x2.f32 $1, fk3, fk2;
        }
        """,
        "=r,=r,h,h,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def cvt_e8m0_to_f32(e8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert a single E8M0 scale byte to its true f32 value 2**(byte-127).

    Byte 0 maps to 0.0. Unlike packed_dequant_e8m0x4_* (which fold a 2**7 bias
    into the MMA input), this returns the unbiased scale so callers can apply it
    directly in an f32 accumulator.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(e8m0_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p0;
                .reg .u32 b0;
                .reg .s32 e0;
                .reg .f32 ef0;
                and.b32 b0, $1, 0x000000ff;
                setp.eq.u32 p0, b0, 0;
                cvt.s32.u32 e0, b0;
                sub.s32 e0, e0, 127;
                cvt.rn.f32.s32 ef0, e0;
                ex2.approx.f32 $0, ef0;
                selp.f32 $0, 0f00000000, $0, p0;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_e8m0x4_to_f32x4(
    packed: Uint32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32]:
    """Decode 4 E8M0 scale bytes (packed u32) to 4 x true f32 (2**(byte-127))."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p0, p1, p2, p3;
            .reg .u32 b0, b1, b2, b3;
            .reg .s32 e0, e1, e2, e3;
            .reg .f32 ef0, ef1, ef2, ef3;
            and.b32 b0, $4, 0x000000ff;
            shr.u32 b1, $4, 8;
            and.b32 b1, b1, 0x000000ff;
            shr.u32 b2, $4, 16;
            and.b32 b2, b2, 0x000000ff;
            shr.u32 b3, $4, 24;
            setp.eq.u32 p0, b0, 0;
            setp.eq.u32 p1, b1, 0;
            setp.eq.u32 p2, b2, 0;
            setp.eq.u32 p3, b3, 0;
            cvt.s32.u32 e0, b0;
            cvt.s32.u32 e1, b1;
            cvt.s32.u32 e2, b2;
            cvt.s32.u32 e3, b3;
            sub.s32 e0, e0, 127;
            sub.s32 e1, e1, 127;
            sub.s32 e2, e2, 127;
            sub.s32 e3, e3, 127;
            cvt.rn.f32.s32 ef0, e0;
            cvt.rn.f32.s32 ef1, e1;
            cvt.rn.f32.s32 ef2, e2;
            cvt.rn.f32.s32 ef3, e3;
            ex2.approx.f32 $0, ef0;
            ex2.approx.f32 $1, ef1;
            ex2.approx.f32 $2, ef2;
            ex2.approx.f32 $3, ef3;
            selp.f32 $0, 0f00000000, $0, p0;
            selp.f32 $1, 0f00000000, $1, p1;
            selp.f32 $2, 0f00000000, $2, p2;
            selp.f32 $3, 0f00000000, $3, p3;
        }
        """,
        "=f,=f,=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), result, [3], loc=loc, ip=ip)),
    )


# =============================================================================
# FP4 (E2M1) Decode Intrinsics
# =============================================================================


@dsl_user_op
def fp4_decode_4bytes(
    packed_u32: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode 4 FP4 bytes (packed u32) into 4 x f16x2 pairs."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>"),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b8 byte0, byte1, byte2, byte3;
            mov.b32 {byte0, byte1, byte2, byte3}, $4;
            cvt.rn.f16x2.e2m1x2 $0, byte0;
            cvt.rn.f16x2.e2m1x2 $1, byte1;
            cvt.rn.f16x2.e2m1x2 $2, byte2;
            cvt.rn.f16x2.e2m1x2 $3, byte3;
        }
        """,
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def fp4_decode_2(byte_val: Uint32, *, loc=None, ip=None) -> Uint32:
    """Decode 1 FP4 byte into 1 f16x2 pair."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(byte_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b8 b0;
                cvt.u8.u32 b0, $1;
                cvt.rn.f16x2.e2m1x2 $0, b0;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e2m1x8_to_e4m3x8(packed_u32: Uint32, *, loc=None, ip=None) -> Tuple[Uint32, Uint32]:
    """Expand 8 packed E2M1 nibbles into 8 E4M3 bytes, losslessly.

    Every E2M1 value is exactly representable in E4M3, so this is a pure
    relabeling done with two prmt magnitude-LUT lookups plus a sign pass.
    Nibble i of the input becomes byte i of the (lo, hi) output pair.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Uint32(packed_u32).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 clo, chi, cslo, cshi, mlo, mhi, slo, shi;
            .reg .b32 tbl_a, tbl_b, tbl_s, zero;
            // E4M3 encodings of {0, .5, 1, 1.5, 2, 3, 4, 6}.
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            // Magnitude codes (low 3 bits of each nibble) as prmt selectors.
            and.b32 clo, $2, 0x00007777;
            shr.u32 chi, $2, 16;
            and.b32 chi, chi, 0x00007777;
            prmt.b32 mlo, tbl_a, tbl_b, clo;
            prmt.b32 mhi, tbl_a, tbl_b, chi;
            // Sign bit (nibble bit 3) -> byte bit 7 via a 2-entry LUT.
            shr.u32 cslo, $2, 3;
            and.b32 cslo, cslo, 0x00001111;
            shr.u32 cshi, $2, 19;
            and.b32 cshi, cshi, 0x00001111;
            prmt.b32 slo, tbl_s, zero, cslo;
            prmt.b32 shi, tbl_s, zero, cshi;
            or.b32 $0, mlo, slo;
            or.b32 $1, mhi, shi;
        }
        """,
        "=r,=r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    hi = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(lo), Uint32(hi)


@dsl_user_op
def e2m1x8_mul_residual_to_e4m3x8(
    packed_u32: Uint32, residual_h2: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Expand 8 E2M1 nibbles to E4M3 bytes with a residual multiplier.

    Decodes to f16 pairs, multiplies by ``residual_h2`` (the same residual
    broadcast to both f16 lanes), and rounds to E4M3.  Used by the w4a8
    NVFP4 path where the per-K/16 e4m3 scale is decomposed into a shared
    UE8M0 hardware exponent and this in-register residual.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed_u32).ir_value(loc=loc, ip=ip),
            Uint32(residual_h2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b8 b0, b1, b2, b3;
            .reg .b32 h0, h1, h2, h3;
            .reg .b16 e0, e1, e2, e3;
            mov.b32 {b0, b1, b2, b3}, $2;
            cvt.rn.f16x2.e2m1x2 h0, b0;
            cvt.rn.f16x2.e2m1x2 h1, b1;
            cvt.rn.f16x2.e2m1x2 h2, b2;
            cvt.rn.f16x2.e2m1x2 h3, b3;
            mul.f16x2 h0, h0, $3;
            mul.f16x2 h1, h1, $3;
            mul.f16x2 h2, h2, $3;
            mul.f16x2 h3, h3, $3;
            cvt.rn.satfinite.e4m3x2.f16x2 e0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 e1, h1;
            cvt.rn.satfinite.e4m3x2.f16x2 e2, h2;
            cvt.rn.satfinite.e4m3x2.f16x2 e3, h3;
            mov.b32 $0, {e0, e1};
            mov.b32 $1, {e2, e3};
        }
        """,
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    lo = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    hi = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(lo), Uint32(hi)


@dsl_user_op
def cvt_fp32x2_to_e2m1x2(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert 2 x f32 to 1 x FP4 (E2M1) byte."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b8 b;
                cvt.rn.satfinite.e2m1x2.f32 b, $2, $1;
                cvt.u32.u8 $0, b;
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def quotient_fixup_f32(
    v: Float32, d: Float32, inv_d: Float32, *, loc=None, ip=None
) -> Float32:
    """Compute v / d from the reciprocal product plus one FMA residual correction.

    ``v * inv_d`` alone can miss an exact quotient (such as an E2M1 midpoint
    like 5.0) by one ULP. For finite products ``q = v * inv_d``, the residual
    ``v - q * d`` is exact in one FMA, so ``q + r * inv_d`` lands on exact
    quotients before round-to-nearest-even. Non-finite products (e.g. ``+-inf``
    or overflowing ``v * inv_d``) keep ``q`` directly instead of forming NaN
    from ``+-inf + (-+inf)``.
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(v).ir_value(loc=loc, ip=ip),
                Float32(d).ir_value(loc=loc, ip=ip),
                Float32(inv_d).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .f32 q, nq, r, fixed;
                .reg .pred is_fin;
                mul.rn.f32 q, $1, $3;
                neg.f32 nq, q;
                fma.rn.f32 r, nq, $2, $1;
                fma.rn.f32 fixed, r, $3, q;
                testp.finite.f32 is_fin, q;
                selp.f32 $0, fixed, q, is_fin;
            }
            """,
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def quant_dequant_2(
    v0: Float32, v1: Float32, sf_f32: Float32, eff_scale: Float32
) -> Tuple[Float32, Float32]:
    """Quantize-dequantize pair roundtrip through FP4 with exact midpoint ties."""
    inv_scale = Float32(1.0) / eff_scale
    fp4_byte = cvt_fp32x2_to_e2m1x2(
        quotient_fixup_f32(v0, eff_scale, inv_scale),
        quotient_fixup_f32(v1, eff_scale, inv_scale),
    )
    h2 = fp4_decode_2(fp4_byte)
    f0, f1 = f16x2_to_f32x2(h2)
    return f0 * sf_f32, f1 * sf_f32


# =============================================================================
# Pack Intrinsics
# =============================================================================


@dsl_user_op
def round_satfinite_bf16_f32(value: Float32, *, loc=None, ip=None) -> Float32:
    """Round a weighted contribution exactly as the BF16 scatter does."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 p; .reg .b16 lo, hi; "
            "cvt.rn.satfinite.bf16x2.f32 p, $1, $1; "
            "mov.b32 {lo, hi}, p; cvt.f32.bf16 $0, lo; }",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f32x2_to_f16x2(a: Float32, b: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two f32 values into one f16x2 u32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 lo, hi;
                cvt.rn.f16.f32 lo, $1;
                cvt.rn.f16.f32 hi, $2;
                mov.b32 $0, {lo, hi};
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f32x2_to_bf16x2(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    """Pack two f32 values into one bf16x2 u32 without saturation."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b16 blo, bhi;
                cvt.rn.bf16.f32 blo, $1;
                cvt.rn.bf16.f32 bhi, $2;
                mov.b32 $0, {blo, bhi};
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


# =============================================================================
# UE8M0 Intrinsics (for MXFP4)
# =============================================================================


@dsl_user_op
def pow2_ceil_ue8m0(
    scale: Float32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Uint32]:
    """Round a positive FP32 ``scale`` UP to a power of two, bit-exactly.

    Returns ``(rounded_fp32, ue8m0_byte)`` where:
      * ``rounded_fp32`` == ``__uint_as_float(power_of_2_round(__float_as_uint(scale)))``
      * ``ue8m0_byte``   == ``(__float_as_uint(rounded_fp32) >> 23) & 0xFF``

    Bit-exact replica of FlashInfer's fp8_quant.cuh rounding +
    scale_convert.cuh fp32_to_ue8m0. Integer ops only (no lg2.approx), so unlike
    ``cvt_f32_to_ue8m0`` it matches the FlashInfer reference bit-for-bit.
    """
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.i32()]),
        [Float32(scale).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred  p_mant;
            .reg .b32   bits, mant;

            // bits = __float_as_uint(scale)
            mov.b32 bits, $2;
            // mant = bits & 0x007FFFFF  (mantissa field)
            and.b32 mant, bits, 8388607;
            setp.ne.u32 p_mant, mant, 0;
            // if (mant) bits = (bits + 0x00800000) & 0x7F800000
            @p_mant add.u32 bits, bits, 8388608;
            @p_mant and.b32 bits, bits, 2139095040;
            // rounded fp32 scale = __uint_as_float(bits)
            mov.b32 $0, bits;
            // ue8m0 = (bits >> 23) & 0xFF
            bfe.u32 $1, bits, 23, 8;
        }
        """,
        "=f,=r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    rounded = llvm.extractvalue(T.f32(), result, [0], loc=loc, ip=ip)
    ue8m0 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    return Float32(rounded), Uint32(ue8m0)


@dsl_user_op
def cvt_f32_to_ue8m0(max_val: Float32, *, loc=None, ip=None) -> Uint32:
    """
    Convert float32 max value to UE8M0 scale factor.

    UE8M0 is unsigned 8-bit exponent-only format:
    - value = 2^(ue8m0 - 127)
    - ue8m0 = ceil(log2(max_val)) + 127

    Uses lg2.approx.f32 for fast log2 approximation.
    Uses cvt.rpi (round towards positive infinity, i.e., ceiling).
    Returns value clamped to [0, 255].
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(max_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero, p_neg, p_ovf;
                .reg .f32 log2_val;
                .reg .s32 exp_int, result;

                // Check for zero/negative
                setp.le.f32 p_zero, $1, 0f00000000;

                // Compute ceil(log2(max_val)) using cvt.rpi (round towards +inf)
                lg2.approx.f32 log2_val, $1;
                cvt.rpi.s32.f32 exp_int, log2_val;

                // Add bias and clamp to [0, 255]
                add.s32 result, exp_int, 127;
                setp.lt.s32 p_neg, result, 0;
                setp.gt.s32 p_ovf, result, 255;
                selp.s32 result, 0, result, p_neg;
                selp.s32 result, 255, result, p_ovf;
                selp.s32 $0, 0, result, p_zero;
            }
            """,
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


@dsl_user_op
def ue8m0_to_output_scale(ue8m0_val: Uint32, *, loc=None, ip=None) -> Float32:
    """
    Convert UE8M0 to output_scale for MXFP4 quantization.

    UE8M0 value = 2^(ue8m0 - 127)
    Returns 1 / 2^(ue8m0 - 127) = 2^(127 - ue8m0)
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(ue8m0_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero;
                .reg .s32 neg_exp;
                .reg .f32 neg_exp_f, result;

                // Check for zero
                setp.eq.u32 p_zero, $1, 0;

                // Compute 2^(127 - ue8m0) = 1 / 2^(ue8m0 - 127)
                sub.s32 neg_exp, 127, $1;
                cvt.rn.f32.s32 neg_exp_f, neg_exp;
                ex2.approx.f32 result, neg_exp_f;
                selp.f32 $0, 0f00000000, result, p_zero;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


# =============================================================================
# E2M1 Conversion
# =============================================================================


@dsl_user_op
def cvt_e2m1x8_f32(
    v0: Float32,
    v1: Float32,
    v2: Float32,
    v3: Float32,
    v4: Float32,
    v5: Float32,
    v6: Float32,
    v7: Float32,
    *,
    loc=None,
    ip=None,
) -> Uint32:
    """Convert eight float32 values to eight E2M1 (4-bit) values packed into uint32."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
                Float32(v2).ir_value(loc=loc, ip=ip),
                Float32(v3).ir_value(loc=loc, ip=ip),
                Float32(v4).ir_value(loc=loc, ip=ip),
                Float32(v5).ir_value(loc=loc, ip=ip),
                Float32(v6).ir_value(loc=loc, ip=ip),
                Float32(v7).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .b8 byte0, byte1, byte2, byte3;
                cvt.rn.satfinite.e2m1x2.f32 byte0, $2, $1;
                cvt.rn.satfinite.e2m1x2.f32 byte1, $4, $3;
                cvt.rn.satfinite.e2m1x2.f32 byte2, $6, $5;
                cvt.rn.satfinite.e2m1x2.f32 byte3, $8, $7;
                mov.b32 $0, {byte0, byte1, byte2, byte3};
            }
            """,
            "=r,f,f,f,f,f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
        )
    )


# =============================================================================
# SM89 (Ada) FP8 / UE8M0 / E2M1 Conversion Helpers
# =============================================================================


@dsl_user_op
def ue8m0x2_to_bf16x2_sm89(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    """Broadcast a single UE8M0 exponent byte (low 8 bits) to a packed BF16x2 scale.

    Bit-exact match to SM120 ``cvt.rn.bf16x2.ue8m0x2`` for all 256 byte values:
      * ``s == 0``     -> ``0x00400040`` (BF16 subnormal ``2^-127``)
      * ``1 <= s <= 254`` -> ``(s << 7) | (s << 23)`` (BF16 normal ``2^(s-127)``)
      * ``s == 255``   -> ``0x7FC07FC0`` (BF16 canonical qNaN)
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero, p_nan;
                .reg .b32 s, lo, hi, packed;
                and.b32 s, $1, 0xff;
                setp.eq.u32 p_zero, s, 0;
                setp.eq.u32 p_nan, s, 255;
                shl.b32 lo, s, 7;
                shl.b32 hi, s, 23;
                or.b32 packed, lo, hi;
                selp.b32 packed, 0x00400040, packed, p_zero;
                selp.b32 $0, 0x7FC07FC0, packed, p_nan;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ue8m0_to_sm89_bias(scale_byte: Uint32, *, loc=None, ip=None) -> Uint32:
    """Precompute the packed BF16 exponent bias ``((s - 15) << 7)`` for SM89 dequant.

    Hoisted once per 16-weight group (1 scale byte shared across 4 packed u32s):
      * For normal scales ``s in [15..246]``, the result is in ``[0x0000..0x7380]``
        (unsigned ``<= 0x7380``) and feeds ``mad.lo.u32`` directly.
      * For extreme scales ``s < 15`` or ``s > 246`` (including ``s == 0`` and
        ``s == 255``), the unsigned result is ``> 0x7380`` and triggers the exact
        FP32 fallback, which recovers ``s = (bias_s32 >> 7) + 15`` losslessly.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 s, d;
                and.b32 s, $1, 0xff;
                sub.u32 d, s, 15;
                shl.b32 $0, d, 7;
            }
            """,
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e4m3x4_scaled_to_bf16x2x2_sm89(
    packed4: Uint32, factors_bf16x2: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Decode 4 packed E4M3 bytes and multiply by a broadcast BF16x2 power-of-2 scale.

    0-ULP bit-exact across all 65,536 ``(e4m3, ue8m0)`` pairs (and arbitrary BF16
    scales). Every nonzero finite E4M3 becomes a normal FP16 with zero low 7 bits
    after ``cvt.rn.f16x2.e4m3x2`` (``E_fp16 in [6..23]``), so for normal power-of-2
    scales ``s in [15..246]`` scaling to BF16 is pure packed integer + ``min.f16x2``
    bit arithmetic with zero FP32 widening or ``cvt.rn.bf16x2.f32``. Extreme scales,
    non-power-of-2 scales, and E4M3 NaN fall back to exact FP32 arithmetic.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(packed4).ir_value(loc=loc, ip=ip),
            Uint32(factors_bf16x2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_slow;
            .reg .b16 e01, e23, h0, h1, h2, h3;
            .reg .b32 lo, bias, m_chk, nan_chk, c_one;
            .reg .b32 h01, h23, abs01, abs23, m01, m23, nz01, nz23, r01, r23, sc_bits;
            .reg .f32 f0, f1, f2, f3, sc;

            mov.b32 {e01, e23}, $2;
            cvt.rn.f16x2.e4m3x2 h01, e01;
            cvt.rn.f16x2.e4m3x2 h23, e23;

            and.b32 lo, $3, 0xFFFF;
            sub.u32 bias, lo, 0x0780;
            setp.gt.u32 p_slow, bias, 0x7380;
            and.b32 m_chk, lo, 0x7F;
            setp.ne.or.u32 p_slow, m_chk, 0, p_slow;
            and.b32 nan_chk, $2, 0x7F7F7F7F;
            add.u32 nan_chk, nan_chk, 0x01010101;
            and.b32 nan_chk, nan_chk, 0x80808080;
            setp.ne.or.u32 p_slow, nan_chk, 0, p_slow;
            @p_slow bra E4M3X4_SLOW;

            mov.b32 c_one, 0x00010001;
            and.b32 abs01, h01, 0x7FFF7FFF;
            and.b32 abs23, h23, 0x7FFF7FFF;
            shr.u32 m01, abs01, 3;
            shr.u32 m23, abs23, 3;
            min.f16x2 nz01, abs01, c_one;
            min.f16x2 nz23, abs23, c_one;
            mad.lo.u32 r01, nz01, bias, m01;
            mad.lo.u32 r23, nz23, bias, m23;
            lop3.b32 $0, r01, h01, 0x80008000, 0xF8;
            lop3.b32 $1, r23, h23, 0x80008000, 0xF8;
            bra E4M3X4_DONE;

        E4M3X4_SLOW:
            mov.b32 {h0, h1}, h01;
            mov.b32 {h2, h3}, h23;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            shl.b32 sc_bits, $3, 16;
            mov.b32 sc, sc_bits;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            mul.f32 f2, f2, sc;
            mul.f32 f3, f3, sc;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        E4M3X4_DONE:
        }
        """,
        "=r,=r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def e4m3x8_scaled_to_bf16x2x4_sm89(
    p0: Uint32, p1: Uint32, scale_bias: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode 8 packed E4M3 bytes (2 u32s) with one precomputed ``ue8m0_to_sm89_bias``.

    Batches 4 packed ``f16x2 -> bf16x2`` conversions per range check (4-wide ILP,
    4x fewer slow convert instructions than FP32 widening), while preserving
    0-ULP bit-exactness across all 65,536 ``(e4m3, ue8m0)`` pairs via the cold
    FP32 fallback.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(scale_bias).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_slow, p_z, p_nan;
            .reg .b16 e01, e23, e45, e67, h0, h1, h2, h3;
            .reg .s32 s_rec;
            .reg .b32 n0, n1, c_one, sc_bits;
            .reg .b32 h01, h23, h45, h67;
            .reg .b32 abs01, abs23, abs45, abs67;
            .reg .b32 m01, m23, m45, m67;
            .reg .b32 nz01, nz23, nz45, nz67;
            .reg .b32 r01, r23, r45, r67;
            .reg .f32 f0, f1, f2, f3, f4, f5, f6, f7, sc;

            mov.b32 {e01, e23}, $4;
            mov.b32 {e45, e67}, $5;
            cvt.rn.f16x2.e4m3x2 h01, e01;
            cvt.rn.f16x2.e4m3x2 h23, e23;
            cvt.rn.f16x2.e4m3x2 h45, e45;
            cvt.rn.f16x2.e4m3x2 h67, e67;

            setp.gt.u32 p_slow, $6, 0x7380;
            and.b32 n0, $4, 0x7F7F7F7F;
            add.u32 n0, n0, 0x01010101;
            and.b32 n1, $5, 0x7F7F7F7F;
            add.u32 n1, n1, 0x01010101;
            lop3.b32 n0, n0, n1, 0x80808080, 0xA8;
            setp.ne.or.u32 p_slow, n0, 0, p_slow;
            @p_slow bra E4M3X8_SLOW;

            mov.b32 c_one, 0x00010001;
            and.b32 abs01, h01, 0x7FFF7FFF;
            and.b32 abs23, h23, 0x7FFF7FFF;
            and.b32 abs45, h45, 0x7FFF7FFF;
            and.b32 abs67, h67, 0x7FFF7FFF;
            shr.u32 m01, abs01, 3;
            shr.u32 m23, abs23, 3;
            shr.u32 m45, abs45, 3;
            shr.u32 m67, abs67, 3;
            min.f16x2 nz01, abs01, c_one;
            min.f16x2 nz23, abs23, c_one;
            min.f16x2 nz45, abs45, c_one;
            min.f16x2 nz67, abs67, c_one;
            mad.lo.u32 r01, nz01, $6, m01;
            mad.lo.u32 r23, nz23, $6, m23;
            mad.lo.u32 r45, nz45, $6, m45;
            mad.lo.u32 r67, nz67, $6, m67;
            lop3.b32 $0, r01, h01, 0x80008000, 0xF8;
            lop3.b32 $1, r23, h23, 0x80008000, 0xF8;
            lop3.b32 $2, r45, h45, 0x80008000, 0xF8;
            lop3.b32 $3, r67, h67, 0x80008000, 0xF8;
            bra E4M3X8_DONE;

        E4M3X8_SLOW:
            shr.s32 s_rec, $6, 7;
            add.s32 s_rec, s_rec, 15;
            setp.eq.s32 p_z, s_rec, 0;
            setp.eq.s32 p_nan, s_rec, 255;
            shl.b32 sc_bits, s_rec, 23;
            selp.b32 sc_bits, 0x00400000, sc_bits, p_z;
            selp.b32 sc_bits, 0x7FC00000, sc_bits, p_nan;
            mov.b32 sc, sc_bits;

            mov.b32 {h0, h1}, h01;
            mov.b32 {h2, h3}, h23;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            mul.f32 f0, f0, sc;
            mul.f32 f1, f1, sc;
            mul.f32 f2, f2, sc;
            mul.f32 f3, f3, sc;

            mov.b32 {h0, h1}, h45;
            mov.b32 {h2, h3}, h67;
            cvt.f32.f16 f4, h0;
            cvt.f32.f16 f5, h1;
            cvt.f32.f16 f6, h2;
            cvt.f32.f16 f7, h3;
            mul.f32 f4, f4, sc;
            mul.f32 f5, f5, sc;
            mul.f32 f6, f6, sc;
            mul.f32 f7, f7, sc;

            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
            cvt.rn.bf16x2.f32 $2, f5, f4;
            cvt.rn.bf16x2.f32 $3, f7, f6;
        E4M3X8_DONE:
        }
        """,
        "=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def ue8m0_to_f32_sm89(scale_byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert low-byte UE8M0 scale (0..255) to exact FP32 power of 2 on SM89.

    Matches SM120 ``cvt.rn.bf16x2.ue8m0x2`` edge encodings bit-for-bit:
      * ``s == 0``       -> ``0x00400000`` (``2^-127`` FP32 subnormal)
      * ``1 <= s <= 254`` -> ``s << 23`` (``2^(s - 127)``)
      * ``s == 255``     -> ``0x7FC00000`` (canonical FP32 qNaN)
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(scale_byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_zero, p_nan;
                .reg .b32 s, bits;
                and.b32 s, $1, 0xff;
                setp.eq.u32 p_zero, s, 0;
                setp.eq.u32 p_nan, s, 255;
                shl.b32 bits, s, 23;
                selp.b32 bits, 0x00400000, bits, p_zero;
                selp.b32 bits, 0x7FC00000, bits, p_nan;
                mov.b32 $0, bits;
            }
            """,
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def e4m3x8_scaled_to_bf16x2x4_sm89_f32(
    p0: Uint32, p1: Uint32, scale_f32: Float32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Branchless, zero-vote, low-register SM89 E4M3x8 * UE8M0 -> BF16x2x4 (0-ULP exact).

    Uses SM89 native ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16`` + non-FTZ
    ``mul.rn.f32`` + ``cvt.rn.bf16x2.f32`` with only 4 temporary FP32 registers
    and zero branches or warp votes. Because every finite E4M3 value has <=4
    significant bits and UE8M0(0..254) is an exact power of 2, intermediate FP32
    multiplication introduces zero double rounding down to 12 bits below BF16's
    smallest subnormal (``2^-133``), yielding 0-ULP bit-exact parity with SM120
    across all 65,536 ``(e4m3, ue8m0)`` pairs including subnormals, signed zero,
    overflow to +/-Inf, and NaN.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Float32(scale_f32).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 e01, e23, h0, h1;
            .reg .b32 hp0, hp1;
            .reg .f32 f0, f1, f2, f3;

            mov.b32 {e01, e23}, $4;
            cvt.rn.f16x2.e4m3x2 hp0, e01;
            cvt.rn.f16x2.e4m3x2 hp1, e23;
            mov.b32 {h0, h1}, hp0;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, $6;
            mul.rn.f32 f1, f1, $6;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            mov.b32 {h0, h1}, hp1;
            cvt.f32.f16 f2, h0;
            cvt.f32.f16 f3, h1;
            mul.rn.f32 f2, f2, $6;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $1, f3, f2;

            mov.b32 {e01, e23}, $5;
            cvt.rn.f16x2.e4m3x2 hp0, e01;
            cvt.rn.f16x2.e4m3x2 hp1, e23;
            mov.b32 {h0, h1}, hp0;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, $6;
            mul.rn.f32 f1, f1, $6;
            cvt.rn.bf16x2.f32 $2, f1, f0;
            mov.b32 {h0, h1}, hp1;
            cvt.f32.f16 f2, h0;
            cvt.f32.f16 f3, h1;
            mul.rn.f32 f2, f2, $6;
            mul.rn.f32 f3, f3, $6;
            cvt.rn.bf16x2.f32 $3, f3, f2;
        }
        """,
        "=&r,=&r,=&r,=&r,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def e4m3x8_scaled_to_f32x8_sm89(
    p0: Uint32, p1: Uint32, scale_f32: Float32, *, loc=None, ip=None
) -> Tuple[Float32, Float32, Float32, Float32, Float32, Float32, Float32, Float32]:
    """Branchless SM89 E4M3x8 * UE8M0 -> 8x FP32 for SIMT GEMV (skips BF16 repack)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal(
            [T.f32(), T.f32(), T.f32(), T.f32(), T.f32(), T.f32(), T.f32(), T.f32()]
        ),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Float32(scale_f32).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b16 e01, e23, h0, h1;
            .reg .b32 hp0, hp1;

            mov.b32 {e01, e23}, $8;
            cvt.rn.f16x2.e4m3x2 hp0, e01;
            cvt.rn.f16x2.e4m3x2 hp1, e23;
            mov.b32 {h0, h1}, hp0;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
            mul.rn.f32 $0, $0, $10;
            mul.rn.f32 $1, $1, $10;
            mov.b32 {h0, h1}, hp1;
            cvt.f32.f16 $2, h0;
            cvt.f32.f16 $3, h1;
            mul.rn.f32 $2, $2, $10;
            mul.rn.f32 $3, $3, $10;

            mov.b32 {e01, e23}, $9;
            cvt.rn.f16x2.e4m3x2 hp0, e01;
            cvt.rn.f16x2.e4m3x2 hp1, e23;
            mov.b32 {h0, h1}, hp0;
            cvt.f32.f16 $4, h0;
            cvt.f32.f16 $5, h1;
            mul.rn.f32 $4, $4, $10;
            mul.rn.f32 $5, $5, $10;
            mov.b32 {h0, h1}, hp1;
            cvt.f32.f16 $6, h0;
            cvt.f32.f16 $7, h1;
            mul.rn.f32 $6, $6, $10;
            mul.rn.f32 $7, $7, $10;
        }
        """,
        "=&f,=&f,=&f,=&f,=&f,=&f,=&f,=&f,r,r,f",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [4], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [5], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [6], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [7], loc=loc, ip=ip)),
    )


@dsl_user_op
def e4m3x8_scaled_to_bf16x2x4_sm89_lowreg(
    p0: Uint32, p1: Uint32, scale_bias: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32]:
    """Zero-vote SM89 E4M3x8 * UE8M0 -> BF16x2x4 bit-hack with low-register FP32 fallback.

    Avoids warp-wide ``vote.sync`` and reuses just two FP32 registers in the
    cold fallback path while preserving 0-ULP exactness across all 65,536 pairs.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(scale_bias).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_slow, p_z, p_nan;
            .reg .b16 e01, e23, e45, e67, h0, h1;
            .reg .s32 s_rec;
            .reg .b32 n0, n1, c_one, sc_bits;
            .reg .b32 h01, h23, h45, h67;
            .reg .b32 abs01, abs23, abs45, abs67;
            .reg .b32 m01, m23, m45, m67;
            .reg .b32 nz01, nz23, nz45, nz67;
            .reg .b32 r01, r23, r45, r67;
            .reg .f32 f0, f1, sc;

            mov.b32 {e01, e23}, $4;
            mov.b32 {e45, e67}, $5;
            cvt.rn.f16x2.e4m3x2 h01, e01;
            cvt.rn.f16x2.e4m3x2 h23, e23;
            cvt.rn.f16x2.e4m3x2 h45, e45;
            cvt.rn.f16x2.e4m3x2 h67, e67;

            setp.gt.u32 p_slow, $6, 0x7380;
            and.b32 n0, $4, 0x7F7F7F7F;
            add.u32 n0, n0, 0x01010101;
            and.b32 n1, $5, 0x7F7F7F7F;
            add.u32 n1, n1, 0x01010101;
            lop3.b32 n0, n0, n1, 0x80808080, 0xA8;
            setp.ne.or.u32 p_slow, n0, 0, p_slow;
            @p_slow bra E4M3X8_LR_SLOW;

            mov.b32 c_one, 0x00010001;
            and.b32 abs01, h01, 0x7FFF7FFF;
            and.b32 abs23, h23, 0x7FFF7FFF;
            and.b32 abs45, h45, 0x7FFF7FFF;
            and.b32 abs67, h67, 0x7FFF7FFF;
            shr.u32 m01, abs01, 3;
            shr.u32 m23, abs23, 3;
            shr.u32 m45, abs45, 3;
            shr.u32 m67, abs67, 3;
            min.f16x2 nz01, abs01, c_one;
            min.f16x2 nz23, abs23, c_one;
            min.f16x2 nz45, abs45, c_one;
            min.f16x2 nz67, abs67, c_one;
            mad.lo.u32 r01, nz01, $6, m01;
            mad.lo.u32 r23, nz23, $6, m23;
            mad.lo.u32 r45, nz45, $6, m45;
            mad.lo.u32 r67, nz67, $6, m67;
            lop3.b32 $0, r01, h01, 0x80008000, 0xF8;
            lop3.b32 $1, r23, h23, 0x80008000, 0xF8;
            lop3.b32 $2, r45, h45, 0x80008000, 0xF8;
            lop3.b32 $3, r67, h67, 0x80008000, 0xF8;
            bra E4M3X8_LR_DONE;

        E4M3X8_LR_SLOW:
            shr.s32 s_rec, $6, 7;
            add.s32 s_rec, s_rec, 15;
            setp.eq.s32 p_z, s_rec, 0;
            setp.eq.s32 p_nan, s_rec, 255;
            shl.b32 sc_bits, s_rec, 23;
            selp.b32 sc_bits, 0x00400000, sc_bits, p_z;
            selp.b32 sc_bits, 0x7FC00000, sc_bits, p_nan;
            mov.b32 sc, sc_bits;

            mov.b32 {h0, h1}, h01;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, sc;
            mul.rn.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $0, f1, f0;

            mov.b32 {h0, h1}, h23;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, sc;
            mul.rn.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $1, f1, f0;

            mov.b32 {h0, h1}, h45;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, sc;
            mul.rn.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $2, f1, f0;

            mov.b32 {h0, h1}, h67;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            mul.rn.f32 f0, f0, sc;
            mul.rn.f32 f1, f1, sc;
            cvt.rn.bf16x2.f32 $3, f1, f0;
        E4M3X8_LR_DONE:
        }
        """,
        "=&r,=&r,=&r,=&r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def e2m1x8_to_e4m3x8_sm89(
    packed_u32: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32]:
    """Expand 8 packed E2M1 nibbles into 8 E4M3 bytes via SM80+ ``prmt`` LUTs."""
    return e2m1x8_to_e4m3x8(packed_u32, loc=loc, ip=ip)


@dsl_user_op
def fp32x2_to_e2m1x2_sm89(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Uint32:
    """Branchless FP32x2 -> packed E2M1x2 (low byte of Uint32, v0 in [3:0], v1 in [7:4]).

    Implements IEEE round-to-nearest-even with saturation to +/-6.0 matching
    ``cvt.rn.satfinite.e2m1x2.f32`` using SM50+ PTX.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(v0).ir_value(loc=loc, ip=ip),
                Float32(v1).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p0, p1, p2, p3, p4, p5, p6;
                .reg .f32 ax;
                .reg .b32 bits, s, m, inc, n0, n1;

                // Element 0 -> low nibble [3:0]
                mov.b32 bits, $1;
                and.b32 s, bits, 0x80000000;
                shr.u32 s, s, 28;
                abs.f32 ax, $1;
                setp.gt.f32 p0, ax, 0f3e800000;   // > 0.25 (tie to 0.0)
                setp.ge.f32 p1, ax, 0f3f400000;   // >= 0.75 (tie to 1.0)
                setp.gt.f32 p2, ax, 0f3fa00000;   // > 1.25 (tie to 1.0)
                setp.ge.f32 p3, ax, 0f3fe00000;   // >= 1.75 (tie to 2.0)
                setp.gt.f32 p4, ax, 0f40200000;   // > 2.5  (tie to 2.0)
                setp.ge.f32 p5, ax, 0f40600000;   // >= 3.5 (tie to 4.0)
                setp.gt.f32 p6, ax, 0f40a00000;   // > 5.0  (tie to 4.0)
                selp.u32 m, 1, 0, p0;
                selp.u32 inc, 1, 0, p1; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p2; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p3; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p4; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p5; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p6; add.u32 m, m, inc;
                or.b32 n0, m, s;

                // Element 1 -> high nibble [7:4]
                mov.b32 bits, $2;
                and.b32 s, bits, 0x80000000;
                shr.u32 s, s, 28;
                abs.f32 ax, $2;
                setp.gt.f32 p0, ax, 0f3e800000;
                setp.ge.f32 p1, ax, 0f3f400000;
                setp.gt.f32 p2, ax, 0f3fa00000;
                setp.ge.f32 p3, ax, 0f3fe00000;
                setp.gt.f32 p4, ax, 0f40200000;
                setp.ge.f32 p5, ax, 0f40600000;
                setp.gt.f32 p6, ax, 0f40a00000;
                selp.u32 m, 1, 0, p0;
                selp.u32 inc, 1, 0, p1; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p2; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p3; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p4; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p5; add.u32 m, m, inc;
                selp.u32 inc, 1, 0, p6; add.u32 m, m, inc;
                or.b32 n1, m, s;

                shl.b32 n1, n1, 4;
                or.b32 $0, n0, n1;
            }
            """,
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )
