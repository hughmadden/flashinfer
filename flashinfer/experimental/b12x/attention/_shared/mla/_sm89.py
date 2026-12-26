"""Self-contained SM80/SM89 (Ada) PTX & pipeline helpers for sparse MLA.

Provides compile-time arch-dispatched replacements for SM90+/SM120-only
operations so SM120/SM121 PTX remains byte-identical while SM89 builds emit
zero Hopper/Blackwell-only instructions:

  * Raw SM80+ mbarrier init / arrive / test_wait.parity and
    ``cp.async.mbarrier.arrive.noinc`` (wrapping ``b12x._lib.sm80_pipeline``).
  * Coalesced 8-threads-per-row 16-byte ``cp.async.cg.shared.global`` gathers
    (128B L2 cache-line transactions per sub-warp).
  * Exact 0-ULP SM89 FP4/FP8 -> BF16 dequantization (``prmt`` LUT +
    ``cvt.rn.f16x2.e4m3x2`` + ``mul.rn.f16x2`` / UE8M0 FP32 scaling +
    ``cvt.rn.bf16x2.f32``).
  * Exact branchless SM89 FP32 -> E2M1 bit-packing matching
    ``cvt.rn.satfinite.e2m1x2.f32`` (round-to-nearest-even + saturation at +-6).
  * Plain ``cvt.rn.bf16x2.f32`` (SM80+) packers and stores (avoiding
    ``.satfinite`` on ``bf16x2.f32``).
"""

from __future__ import annotations

import os

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Float32, Int32, Int64, Uint16, Uint32, Uint64
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.intrinsics.atomics import st_shared_u32
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x4_to_f32x4,
    pack_f32x2_to_f16x2,
    pow2_ceil_ue8m0,
)
from b12x._lib.intrinsics.math import div_rn_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.sm80_pipeline import (
    _cp_async_mbar_arrive_noinc,
    _mbar_wait_parity,
    target_is_pre_hopper,
)


def sm89_mla_w13d_enabled(override: bool | None = None) -> bool:
    """Active Wave 13D SM89 MLA prefill/decode toggle from ``B12X_SM89_W13D_MLA`` (default True)."""
    if override is not None:
        return bool(override)
    raw = os.environ.get("B12X_SM89_W13D_MLA", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_SM89_W13D_MLA must be a boolean (0/1/true/false), got {raw!r}"
    )


# =============================================================================
# SM80+ mbarrier / fence / cooperative cp.async helpers
# =============================================================================


@dsl_user_op
def _mbar_init_u32(mbar_addr: Int32, count: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(mbar_addr).ir_value(loc=loc, ip=ip),
            Int32(count).ir_value(loc=loc, ip=ip),
        ],
        "mbarrier.init.shared.b64 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbar_arrive_u32(mbar_addr: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int32(mbar_addr).ir_value(loc=loc, ip=ip)],
        "{ .reg .b64 st; mbarrier.arrive.shared.b64 st, [$0]; }",
        "r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fence_acq_rel_cta_ptx(*, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [],
        "fence.acq_rel.cta;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def mbar_init_ptr(mbar_ptr, count: Int32) -> None:
    if cutlass.const_expr(target_is_pre_hopper()):
        _mbar_init_u32(shared_ptr_to_u32(mbar_ptr), count)
    else:
        cute.arch.mbarrier_init(mbar_ptr, count)
        cute.arch.mbarrier_init_fence()


@cute.jit
def mbar_arrive_ptr(mbar_ptr) -> None:
    if cutlass.const_expr(target_is_pre_hopper()):
        _mbar_arrive_u32(shared_ptr_to_u32(mbar_ptr))
    else:
        cute.arch.mbarrier_arrive(mbar_ptr)


@cute.jit
def mbar_wait_ptr(mbar_ptr, phase: Int32) -> None:
    if cutlass.const_expr(target_is_pre_hopper()):
        _mbar_wait_parity(shared_ptr_to_u32(mbar_ptr), phase)
    else:
        cute.arch.mbarrier_wait(mbar_ptr, phase=phase)


@cute.jit
def cp_async_mbar_arrive_noinc_ptr(mbar_ptr) -> None:
    _cp_async_mbar_arrive_noinc(shared_ptr_to_u32(mbar_ptr))


@cute.jit
def fence_acq_rel_cta() -> None:
    if cutlass.const_expr(target_is_pre_hopper()):
        _fence_acq_rel_cta_ptx()
    else:
        cute.arch.fence_acq_rel_cta()


@cute.jit
def io_group_sync(*, io_threads: cutlass.Constexpr, barrier_id: cutlass.Constexpr = 4):
    """Synchronize only the IO threads (without disturbing math warps)."""
    if cutlass.const_expr(io_threads == 32):
        cute.arch.sync_warp()
    else:
        cute.arch.barrier(barrier_id=barrier_id, number_of_threads=io_threads)


@cute.jit
def cp_async_copy_row_bytes_sm89(
    dst_row_addr: Int32,
    src_row_i64: Int64,
    sub: Int32,
    *,
    copy_bytes: cutlass.Constexpr,
    threads_per_row: cutlass.Constexpr = 8,
) -> None:
    """Copy one 16-byte-multiple row using ``threads_per_row`` coalesced lanes.

    With ``threads_per_row == 8``, each 8-lane sub-warp issues contiguous 128B
    L2 cache-line transactions (8 x 16B ``cp.async.cg.shared.global``).
    """
    n_chunks = copy_bytes // 16
    full_iters = n_chunks // threads_per_row
    tail_chunks = n_chunks % threads_per_row
    for it in cutlass.range_constexpr(full_iters):
        byte_off = (Int32(it * threads_per_row) + sub) * Int32(16)
        cp_async4_shared_global(
            dst_row_addr + byte_off,
            src_row_i64 + byte_off.to(Int64),
        )
    if cutlass.const_expr(tail_chunks > 0):
        if sub < Int32(tail_chunks):
            byte_off = (Int32(full_iters * threads_per_row) + sub) * Int32(16)
            cp_async4_shared_global(
                dst_row_addr + byte_off,
                src_row_i64 + byte_off.to(Int64),
            )


# =============================================================================
# SM80+ plain RN BF16x2 packers and global stores (no .satfinite)
# =============================================================================


@dsl_user_op
def pack_f32x2_to_bfloat2_sm89(
    x0: Float32, x1: Float32, *, loc=None, ip=None
) -> Uint32:
    """Pack two FP32 values into bf16x2 using SM80+ ``cvt.rn.bf16x2.f32``."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(x0).ir_value(loc=loc, ip=ip),
                Float32(x1).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def store_bf16x2_sm89(
    addr: Int64, val0_f32: Float32, val1_f32: Float32, *, loc=None, ip=None
) -> None:
    """Non-atomic BF16x2 global store using SM80+ ``cvt.rn.bf16x2.f32``."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(val0_f32).ir_value(loc=loc, ip=ip),
            Float32(val1_f32).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 packed; cvt.rn.bf16x2.f32 packed, $2, $1; st.global.b32 [$0], packed; }",
        "l,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def store_v4_bf16x2_sm89(
    addr: Int64, v0, v1, v2, v3, v4, v5, v6, v7, *, loc=None, ip=None
) -> None:
    """Vectorized 16B BF16 global store using SM80+ ``cvt.rn.bf16x2.f32``."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
            Float32(v2).ir_value(loc=loc, ip=ip),
            Float32(v3).ir_value(loc=loc, ip=ip),
            Float32(v4).ir_value(loc=loc, ip=ip),
            Float32(v5).ir_value(loc=loc, ip=ip),
            Float32(v6).ir_value(loc=loc, ip=ip),
            Float32(v7).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 p0, p1, p2, p3;"
        " cvt.rn.bf16x2.f32 p0, $2, $1;"
        " cvt.rn.bf16x2.f32 p1, $4, $3;"
        " cvt.rn.bf16x2.f32 p2, $6, $5;"
        " cvt.rn.bf16x2.f32 p3, $8, $7;"
        " st.global.v4.b32 [$0], {p0, p1, p2, p3}; }",
        "l,f,f,f,f,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


# =============================================================================
# Exact SM89 FP4 (E2M1) & FP8 (E4M3) -> F16 / BF16 dequantization (0-ULP exact)
# =============================================================================


@dsl_user_op
def fp4_decode_2_sm89(byte_val: Uint32, *, loc=None, ip=None) -> Uint32:
    """Decode 1 packed E2M1 byte (2 nibbles) into packed F16x2 (0-ULP exact).

    Relabels each E2M1 nibble to its exact E4M3 byte via ``prmt.b32`` LUTs,
    then widens both bytes with SM89 native ``cvt.rn.f16x2.e4m3x2``.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(byte_val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 tbl_a, tbl_b, tbl_s, zero;
                .reg .b32 cm, cs, m, s, q32;
                .reg .b16 q16;
                mov.b32 tbl_a, 0x3C383000;
                mov.b32 tbl_b, 0x4C484440;
                mov.b32 tbl_s, 0x00008000;
                mov.b32 zero, 0;
                and.b32 cm, $1, 0x00000077;
                prmt.b32 m, tbl_a, tbl_b, cm;
                shr.u32 cs, $1, 3;
                and.b32 cs, cs, 0x00000011;
                prmt.b32 s, tbl_s, zero, cs;
                or.b32 q32, m, s;
                cvt.u16.u32 q16, q32;
                cvt.rn.f16x2.e4m3x2 $0, q16;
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
def mxfp8_pair_to_bf16x2_sm89(
    packed: Uint32, scale: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Decode 2 E4M3 bytes * UE8M0 byte -> BF16x2 on SM89 (0-ULP exact).

    Matches SM120 ``cvt.rn.bf16x2.ue8m0x2`` edge encodings:
    ``scale == 0 -> 2^-127`` (FP32 ``0x00400000``), ``1..254 -> 2^(scale-127)``,
    ``255 -> NaN`` (FP32 ``0x7FC00000``).

    Fast path (``scale in [15..246]`` and non-NaN E4M3): every nonzero finite
    E4M3 becomes a normal FP16 with zero low 7 bits after
    ``cvt.rn.f16x2.e4m3x2``, so scaling to BF16x2 is pure packed integer +
    ``min.f16x2`` bit arithmetic with zero FP32 widening. Extreme scales and
    NaNs fall back to exact FP32 arithmetic.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Uint32(scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p_slow, p_zero, p_nan;
                .reg .b16 q16, h0, h1;
                .reg .b32 h2, s_u8, bias, nan_chk, c_one, abs_h, m_h, nz, r_h, s_bits;
                .reg .f32 f0, f1, sf;
                cvt.u16.u32 q16, $1;
                cvt.rn.f16x2.e4m3x2 h2, q16;

                and.b32 s_u8, $2, 0xFF;
                sub.u32 bias, s_u8, 15;
                shl.b32 bias, bias, 7;
                setp.gt.u32 p_slow, bias, 0x7380;
                and.b32 nan_chk, $1, 0x00007F7F;
                add.u32 nan_chk, nan_chk, 0x00000101;
                and.b32 nan_chk, nan_chk, 0x00008080;
                setp.ne.or.u32 p_slow, nan_chk, 0, p_slow;
                @p_slow bra MLA_MXFP8_SLOW;

                mov.b32 c_one, 0x00010001;
                and.b32 abs_h, h2, 0x7FFF7FFF;
                shr.u32 m_h, abs_h, 3;
                min.f16x2 nz, abs_h, c_one;
                mad.lo.u32 r_h, nz, bias, m_h;
                lop3.b32 $0, r_h, h2, 0x80008000, 0xF8;
                bra MLA_MXFP8_DONE;

            MLA_MXFP8_SLOW:
                mov.b32 {h0, h1}, h2;
                cvt.f32.f16 f0, h0;
                cvt.f32.f16 f1, h1;
                shl.b32 s_bits, s_u8, 23;
                setp.eq.u32 p_zero, s_u8, 0;
                selp.b32 s_bits, 0x00400000, s_bits, p_zero;
                setp.eq.u32 p_nan, s_u8, 255;
                selp.b32 s_bits, 0x7FC00000, s_bits, p_nan;
                mov.b32 sf, s_bits;
                mul.rn.f32 f0, f0, sf;
                mul.rn.f32 f1, f1, sf;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            MLA_MXFP8_DONE:
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def nvfp4_pair_to_bf16x2_sm89(
    packed: Uint32, scale: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Decode 2 E2M1 nibbles * E4M3 scale byte -> BF16x2 on SM89 (0-ULP exact).

    Every finite E2M1 * E4M3 product fits strictly inside normal FP16 range
    ([2^-10, 2688] vs [2^-14, 65504]) with <=6 significand bits (low 3 FP16
    mantissa bits are always zero), so ``mul.rn.f16x2`` followed by packed
    ``f16x2 -> bf16x2`` exponent rebiasing (and branchless qNaN select for
    E4M3 NaN scales) is 0-ULP bit-exact for all 256 x 256 byte inputs with
    zero FP32 widening.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(packed).ir_value(loc=loc, ip=ip),
                Uint32(scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p_nan;
                .reg .b32 tbl_a, tbl_b, tbl_s, zero, c_one;
                .reg .b32 cm, cs, m, s, q32, sf_pair, vh2, sh2, ph2;
                .reg .b32 abs_h, m_h, nz, r_h, out_bf, sc_mag;
                .reg .b16 q16, sf16;
                mov.b32 tbl_a, 0x3C383000;
                mov.b32 tbl_b, 0x4C484440;
                mov.b32 tbl_s, 0x00008000;
                mov.b32 zero, 0;
                and.b32 cm, $1, 0x00000077;
                prmt.b32 m, tbl_a, tbl_b, cm;
                shr.u32 cs, $1, 3;
                and.b32 cs, cs, 0x00000011;
                prmt.b32 s, tbl_s, zero, cs;
                or.b32 q32, m, s;
                cvt.u16.u32 q16, q32;
                cvt.rn.f16x2.e4m3x2 vh2, q16;
                shl.b32 sf_pair, $2, 8;
                or.b32 sf_pair, $2, sf_pair;
                cvt.u16.u32 sf16, sf_pair;
                cvt.rn.f16x2.e4m3x2 sh2, sf16;
                mul.rn.f16x2 ph2, vh2, sh2;
                mov.b32 c_one, 0x00010001;
                and.b32 abs_h, ph2, 0x7FFF7FFF;
                shr.u32 m_h, abs_h, 3;
                min.f16x2 nz, abs_h, c_one;
                mad.lo.u32 r_h, nz, 0x3800, m_h;
                lop3.b32 out_bf, r_h, ph2, 0x80008000, 0xF8;
                and.b32 sc_mag, $2, 0x7F;
                setp.eq.u32 p_nan, sc_mag, 0x7F;
                selp.b32 $0, 0x7FC07FC0, out_bf, p_nan;
            }
            """,
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mixed_pairs_to_bf16x2_sm89(
    packed0: Uint32,
    packed1: Uint32,
    scale: Uint32,
    *,
    swa: bool,
    loc=None,
    ip=None,
):
    """Decode two pairs sharing one native scale on SM89 (0-ULP exact)."""
    if swa:
        ptx = """
        {
            .reg .pred p_slow, p_zero, p_nan;
            .reg .b16 q0, q1, h0, h1, h2, h3;
            .reg .b32 v0, v1, s_u8, bias, n0, n1, c_one, s_bits;
            .reg .b32 abs0, abs1, m0, m1, nz0, nz1, r0, r1;
            .reg .f32 f0, f1, f2, f3, sf;
            cvt.u16.u32 q0, $2;
            cvt.u16.u32 q1, $3;
            cvt.rn.f16x2.e4m3x2 v0, q0;
            cvt.rn.f16x2.e4m3x2 v1, q1;

            and.b32 s_u8, $4, 0xFF;
            sub.u32 bias, s_u8, 15;
            shl.b32 bias, bias, 7;
            setp.gt.u32 p_slow, bias, 0x7380;
            and.b32 n0, $2, 0x00007F7F;
            add.u32 n0, n0, 0x00000101;
            and.b32 n1, $3, 0x00007F7F;
            add.u32 n1, n1, 0x00000101;
            lop3.b32 n0, n0, n1, 0x00008080, 0xA8;
            setp.ne.or.u32 p_slow, n0, 0, p_slow;
            @p_slow bra MLA_MIXED_SWA_SLOW;

            mov.b32 c_one, 0x00010001;
            and.b32 abs0, v0, 0x7FFF7FFF;
            and.b32 abs1, v1, 0x7FFF7FFF;
            shr.u32 m0, abs0, 3;
            shr.u32 m1, abs1, 3;
            min.f16x2 nz0, abs0, c_one;
            min.f16x2 nz1, abs1, c_one;
            mad.lo.u32 r0, nz0, bias, m0;
            mad.lo.u32 r1, nz1, bias, m1;
            lop3.b32 $0, r0, v0, 0x80008000, 0xF8;
            lop3.b32 $1, r1, v1, 0x80008000, 0xF8;
            bra MLA_MIXED_SWA_DONE;

        MLA_MIXED_SWA_SLOW:
            shl.b32 s_bits, s_u8, 23;
            setp.eq.u32 p_zero, s_u8, 0;
            selp.b32 s_bits, 0x00400000, s_bits, p_zero;
            setp.eq.u32 p_nan, s_u8, 255;
            selp.b32 s_bits, 0x7FC00000, s_bits, p_nan;
            mov.b32 sf, s_bits;
            mov.b32 {h0, h1}, v0;
            mov.b32 {h2, h3}, v1;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            mul.rn.f32 f0, f0, sf;
            mul.rn.f32 f1, f1, sf;
            mul.rn.f32 f2, f2, sf;
            mul.rn.f32 f3, f3, sf;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        MLA_MIXED_SWA_DONE:
        }
        """
    else:
        ptx = """
        {
            .reg .pred p_nan;
            .reg .b32 tbl_a, tbl_b, tbl_s, zero, c_one;
            .reg .b32 cm0, cs0, m0, s0, q0_32;
            .reg .b32 cm1, cs1, m1, s1, q1_32;
            .reg .b32 sf_pair, vh0, vh1, sh2, ph0, ph1;
            .reg .b32 abs0, abs1, mh0, mh1, nz0, nz1, r0, r1, out0, out1, sc_mag;
            .reg .b16 q0, q1, sf16;
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            and.b32 cm0, $2, 0x00000077;
            prmt.b32 m0, tbl_a, tbl_b, cm0;
            shr.u32 cs0, $2, 3;
            and.b32 cs0, cs0, 0x00000011;
            prmt.b32 s0, tbl_s, zero, cs0;
            or.b32 q0_32, m0, s0;
            cvt.u16.u32 q0, q0_32;
            and.b32 cm1, $3, 0x00000077;
            prmt.b32 m1, tbl_a, tbl_b, cm1;
            shr.u32 cs1, $3, 3;
            and.b32 cs1, cs1, 0x00000011;
            prmt.b32 s1, tbl_s, zero, cs1;
            or.b32 q1_32, m1, s1;
            cvt.u16.u32 q1, q1_32;
            cvt.rn.f16x2.e4m3x2 vh0, q0;
            cvt.rn.f16x2.e4m3x2 vh1, q1;
            shl.b32 sf_pair, $4, 8;
            or.b32 sf_pair, $4, sf_pair;
            cvt.u16.u32 sf16, sf_pair;
            cvt.rn.f16x2.e4m3x2 sh2, sf16;
            mul.rn.f16x2 ph0, vh0, sh2;
            mul.rn.f16x2 ph1, vh1, sh2;
            mov.b32 c_one, 0x00010001;
            and.b32 abs0, ph0, 0x7FFF7FFF;
            and.b32 abs1, ph1, 0x7FFF7FFF;
            shr.u32 mh0, abs0, 3;
            shr.u32 mh1, abs1, 3;
            min.f16x2 nz0, abs0, c_one;
            min.f16x2 nz1, abs1, c_one;
            mad.lo.u32 r0, nz0, 0x3800, mh0;
            mad.lo.u32 r1, nz1, 0x3800, mh1;
            lop3.b32 out0, r0, ph0, 0x80008000, 0xF8;
            lop3.b32 out1, r1, ph1, 0x80008000, 0xF8;
            and.b32 sc_mag, $4, 0x7F;
            setp.eq.u32 p_nan, sc_mag, 0x7F;
            selp.b32 $0, 0x7FC07FC0, out0, p_nan;
            selp.b32 $1, 0x7FC07FC0, out1, p_nan;
        }
        """
    result = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(packed0).ir_value(loc=loc, ip=ip),
            Uint32(packed1).ir_value(loc=loc, ip=ip),
            Uint32(scale).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)),
    )


# =============================================================================
# Exact branchless SM89 FP32 -> E2M1 bit-packing (matches cvt.rn.satfinite)
# =============================================================================


@dsl_user_op
def cvt_fp32x2_to_e2m1x2_sm89(v0: Float32, v1: Float32, *, loc=None, ip=None) -> Uint32:
    """Convert two FP32 values to 1 packed E2M1 byte (v0 low nibble, v1 high).

    Exact branchless binary search over the 7 IEEE-754 RN tie boundaries
    {0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0}: bit-identical to
    ``cvt.rn.satfinite.e2m1x2.f32`` across all finite, subnormal, signed-zero,
    and infinite FP32 inputs.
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
                .reg .pred p2, p1, p0;
                .reg .b32 b, u, s, t1, t0l, t0h, t0, r0, r1;

                mov.b32 b, $1;
                and.b32 u, b, 0x7FFFFFFF;
                shr.u32 s, b, 28;
                and.b32 s, s, 8;
                setp.ge.u32 p2, u, 0x3FE00000;
                selp.u32 t1, 0x40600000, 0x3F400000, p2;
                setp.ge.u32 p1, u, t1;
                selp.u32 t0l, 0x3FA00000, 0x3E800000, p1;
                selp.u32 t0h, 0x40A00000, 0x40200000, p1;
                selp.u32 t0, t0h, t0l, p2;
                setp.gt.u32 p0, u, t0;
                selp.u32 r0, 4, 0, p2;
                @p1 add.u32 r0, r0, 2;
                @p0 add.u32 r0, r0, 1;
                or.b32 r0, r0, s;

                mov.b32 b, $2;
                and.b32 u, b, 0x7FFFFFFF;
                shr.u32 s, b, 28;
                and.b32 s, s, 8;
                setp.ge.u32 p2, u, 0x3FE00000;
                selp.u32 t1, 0x40600000, 0x3F400000, p2;
                setp.ge.u32 p1, u, t1;
                selp.u32 t0l, 0x3FA00000, 0x3E800000, p1;
                selp.u32 t0h, 0x40A00000, 0x40200000, p1;
                selp.u32 t0, t0h, t0l, p2;
                setp.gt.u32 p0, u, t0;
                selp.u32 r1, 4, 0, p2;
                @p1 add.u32 r1, r1, 2;
                @p0 add.u32 r1, r1, 1;
                or.b32 r1, r1, s;

                shl.b32 r1, r1, 4;
                or.b32 $0, r0, r1;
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


@cute.jit
def cvt_e2m1x8_f32_sm89(
    f0: Float32,
    f1: Float32,
    f2: Float32,
    f3: Float32,
    f4: Float32,
    f5: Float32,
    f6: Float32,
    f7: Float32,
) -> Uint32:
    """Pack 8 FP32 values into 1 uint32 of 8 E2M1 nibbles (f0 in bits 0..3)."""
    b0 = cvt_fp32x2_to_e2m1x2_sm89(f0, f1)
    b1 = cvt_fp32x2_to_e2m1x2_sm89(f2, f3)
    b2 = cvt_fp32x2_to_e2m1x2_sm89(f4, f5)
    b3 = cvt_fp32x2_to_e2m1x2_sm89(f6, f7)
    return b0 | (b1 << Uint32(8)) | (b2 << Uint32(16)) | (b3 << Uint32(24))


@cute.jit
def quantize_and_pack_16_fast_sm89(y_f32: cute.Tensor, inv_scale: Float32) -> Uint64:
    """SM89 counterpart of ``quantize_and_pack_16_fast``."""
    q = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(16):
        q[i] = y_f32[i] * inv_scale
    packed_lo = cvt_e2m1x8_f32_sm89(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7])
    packed_hi = cvt_e2m1x8_f32_sm89(
        q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]
    )
    return (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)


@cute.jit
def quantize_and_pack_16_div_rn_sm89(y_f32: cute.Tensor, scale: Float32) -> Uint64:
    """SM89 counterpart of ``quantize_and_pack_16_div_rn`` (DSV4.1 exact)."""
    q = cute.make_rmem_tensor((16,), Float32)
    for i in cutlass.range_constexpr(16):
        q[i] = div_rn_f32(y_f32[i], scale)
    packed_lo = cvt_e2m1x8_f32_sm89(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7])
    packed_hi = cvt_e2m1x8_f32_sm89(
        q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]
    )
    return (Uint64(packed_hi) << Uint64(32)) | Uint64(packed_lo)


@dsl_user_op
def ue8m0_byte_to_f32_sm89(byte: Uint32, *, loc=None, ip=None) -> Float32:
    """Convert low-byte UE8M0 scale (0..255) to exact FP32 power of 2 on SM89.

    Matches SM120 ``mxf8f6f4`` UE8M0 semantics across all 256 encodings:
      - ``0`` -> ``2^-127`` (``0x00400000`` subnormal)
      - ``1..254`` -> ``2^(e - 127)`` (``e << 23``)
      - ``255`` -> qNaN (``0x7FC00000``)
    """
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(byte).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p0, p255;
                .reg .b32 e, bits;
                and.b32 e, $1, 0xFF;
                setp.eq.u32 p0, e, 0;
                setp.eq.u32 p255, e, 255;
                shl.b32 bits, e, 23;
                selp.b32 bits, 0x00400000, bits, p0;
                selp.b32 bits, 0x7FC00000, bits, p255;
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
def ue8m0_word_byte_to_f32_sm89(
    word: Uint32, byte_idx: int, *, loc=None, ip=None
) -> Float32:
    """Extract UE8M0 byte ``byte_idx`` (0..3) from ``word`` as exact FP32 power of 2."""
    bit_pos = 8 * int(byte_idx)
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            f"""
            {{
                .reg .pred p0, p255;
                .reg .b32 e, bits;
                bfe.u32 e, $1, {bit_pos}, 8;
                setp.eq.u32 p0, e, 0;
                setp.eq.u32 p255, e, 255;
                shl.b32 bits, e, 23;
                selp.b32 bits, 0x00400000, bits, p0;
                selp.b32 bits, 0x7FC00000, bits, p255;
                mov.b32 $0, bits;
            }}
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
def mul_rn_f32_sm89(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    """Exact non-FTZ FP32 multiply (preserves ``2^-127`` UE8M0 subnormal scales)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "mul.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def fma_rn_f32_sm89(
    a: Float32, b: Float32, c: Float32, *, loc=None, ip=None
) -> Float32:
    """Exact non-FTZ FP32 FMA (``a * b + c``)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_shared_bf16x2_from_f32(
    addr: Int32, v0: Float32, v1: Float32, *, loc=None, ip=None
) -> None:
    """Convert two float32 values to BF16x2 (SM80+ plain RN) and store 32b to smem."""
    llvm.inline_asm(
        None,
        [
            Int32(addr).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 tmp; cvt.rn.bf16x2.f32 tmp, $2, $1; st.shared.b32 [$0], tmp; }",
        "r,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ld_global_cs_v4_u32(
    base_ptr: Int64, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Load 128 bits (4 x uint32) from global memory with streaming (.cs) L2 hint."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    v0 = llvm.extractvalue(T.i32(), result, [0], loc=loc, ip=ip)
    v1 = llvm.extractvalue(T.i32(), result, [1], loc=loc, ip=ip)
    v2 = llvm.extractvalue(T.i32(), result, [2], loc=loc, ip=ip)
    v3 = llvm.extractvalue(T.i32(), result, [3], loc=loc, ip=ip)
    return Uint32(v0), Uint32(v1), Uint32(v2), Uint32(v3)


@dsl_user_op
def st_global_cs_v4_u32(
    base_ptr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Store 128 bits (4 x uint32) to global memory with streaming (.cs) L2 hint."""
    llvm.inline_asm(
        None,
        [
            Int64(base_ptr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def e4m3x4_f32scale_to_bf16x2x2_sm89(
    p0: Uint16, p1: Uint16, scale_f: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Decode 4 E4M3 bytes (2 x u16) * exact FP32 UE8M0 scale -> 2 x BF16x2.

    Branchless 0-ULP exact SM89 path (uses non-FTZ ``mul.rn.f32`` so UE8M0
    subnormal ``2^-127`` and NaN scales match SM120 identically with zero
    branches and zero u16<->u32 widening).
    """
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
            .reg .f32 f0, f1, f2, f3;
            cvt.rn.f16x2.e4m3x2 h2_0, $2;
            cvt.rn.f16x2.e4m3x2 h2_1, $3;
            mov.b32 {l0, h0}, h2_0;
            mov.b32 {l1, h1}, h2_1;
            cvt.f32.f16 f0, l0;
            cvt.f32.f16 f1, h0;
            cvt.f32.f16 f2, l1;
            cvt.f32.f16 f3, h1;
            mul.rn.f32 f0, f0, $4;
            mul.rn.f32 f1, f1, $4;
            mul.rn.f32 f2, f2, $4;
            mul.rn.f32 f3, f3, $4;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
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
def mxfp8_pair_to_bf16x2_f32_sm89(
    p: Uint16, scale: Uint32, *, loc=None, ip=None
) -> Uint32:
    """Branchless 0-ULP exact 2xE4M3 * UE8M0 -> BF16x2 on SM89 (13 insns)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint16(p).ir_value(loc=loc, ip=ip),
                Uint32(scale).ir_value(loc=loc, ip=ip),
            ],
            """
            {
                .reg .pred p0, p255;
                .reg .b32 h2, e, s_bits;
                .reg .b16 l0, h0;
                .reg .f32 f0, f1, sf;
                cvt.rn.f16x2.e4m3x2 h2, $1;
                mov.b32 {l0, h0}, h2;
                cvt.f32.f16 f0, l0;
                cvt.f32.f16 f1, h0;
                and.b32 e, $2, 0xFF;
                setp.eq.u32 p0, e, 0;
                setp.eq.u32 p255, e, 255;
                shl.b32 s_bits, e, 23;
                selp.b32 s_bits, 0x00400000, s_bits, p0;
                selp.b32 s_bits, 0x7FC00000, s_bits, p255;
                mov.b32 sf, s_bits;
                mul.rn.f32 f0, f0, sf;
                mul.rn.f32 f1, f1, sf;
                cvt.rn.bf16x2.f32 $0, f1, f0;
            }
            """,
            "=r,h,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cvt_e4m3x4_to_f16x2x4_broadcast_sm89(
    sc_word: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Decode 4 packed E4M3 scale bytes into 4 broadcast FP16x2 scale pairs."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Uint32(sc_word).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo16, hi16;
            .reg .b32 h01, h23, zero;
            mov.b32 {lo16, hi16}, $4;
            mov.b32 zero, 0;
            cvt.rn.f16x2.e4m3x2 h01, lo16;
            cvt.rn.f16x2.e4m3x2 h23, hi16;
            prmt.b32 $0, h01, zero, 0x1010;
            prmt.b32 $1, h01, zero, 0x3232;
            prmt.b32 $2, h23, zero, 0x1010;
            prmt.b32 $3, h23, zero, 0x3232;
        }
        """,
        "=&r,=&r,=&r,=&r,r",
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
def nvfp4x4_f16scale_to_bf16x2x2_sm89(
    p0: Uint32, p1: Uint32, sh2: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Decode 4 E2M1 nibbles (2 bytes) * broadcast FP16x2 E4M3 scale -> 2 x BF16x2.

    0-ULP bit-exact across all 256 x 256 x 256 inputs (every finite E2M1 * E4M3
    product fits in normal FP16 with <=6 significand bits, and FP16 multiply
    propagates E4M3 NaN scales identically).
    """
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(sh2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero;
            .reg .b32 p_both, cm, cs, m, s, q32, vh0, vh1, ph0, ph1;
            .reg .b16 q16_0, q16_1, l0, h0, l1, h1;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 p_both, $2, $3, 0x0040;
            and.b32 cm, p_both, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, p_both, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_1}, q32;
            cvt.rn.f16x2.e4m3x2 vh0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh1, q16_1;
            mul.rn.f16x2 ph0, vh0, $4;
            mul.rn.f16x2 ph1, vh1, $4;
            mov.b32 {l0, h0}, ph0;
            mov.b32 {l1, h1}, ph1;
            cvt.f32.f16 f0, l0;
            cvt.f32.f16 f1, h0;
            cvt.f32.f16 f2, l1;
            cvt.f32.f16 f3, h1;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=&r,=&r,r,r,r",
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
def nvfp4x4_f16scale_to_bf16x2x2_sm89_w13d(
    p0: Uint32, p1: Uint32, sh2: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Wave 13D direct E2M1->FP16x2 LUT decode (0 half-rate E4M3 converts, 0-ULP exact).

    All 8 E2M1 magnitudes have low FP16 byte 0x00 and high bytes
    ``{0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46}``, so two single-cycle
    ``prmt.b32`` unpacks replace both ``cvt.rn.f16x2.e4m3x2`` XU instructions
    bit-identically across all 16 E2M1 nibbles (including ``-0.0``) and all
    256 E4M3 scales (including NaN).
    """
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(p1).ir_value(loc=loc, ip=ip),
            Uint32(sh2).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero;
            .reg .b32 p_both, cm, cs, m, s, q32, vh0, vh1, ph0, ph1;
            .reg .b16 l0, h0, l1, h1;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 tbl_a, 0x3E3C3800;
            mov.b32 tbl_b, 0x46444240;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 p_both, $2, $3, 0x0040;
            and.b32 cm, p_both, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, p_both, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh0, q32, zero, 0x1404;
            prmt.b32 vh1, q32, zero, 0x3424;
            mul.rn.f16x2 ph0, vh0, $4;
            mul.rn.f16x2 ph1, vh1, $4;
            mov.b32 {l0, h0}, ph0;
            mov.b32 {l1, h1}, ph1;
            cvt.f32.f16 f0, l0;
            cvt.f32.f16 f1, h0;
            cvt.f32.f16 f2, l1;
            cvt.f32.f16 f3, h1;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=&r,=&r,r,r,r",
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
def nvfp4_two_pairs_to_bf16x2x2_sm89_w13d(
    p0: Uint32, sc0: Uint32, p8: Uint32, sc8: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Wave 13D direct E2M1->FP16x2 LUT two-pair decode (0 E4M3 data converts, 0-ULP exact)."""
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(sc0).ir_value(loc=loc, ip=ip),
            Uint32(p8).ir_value(loc=loc, ip=ip),
            Uint32(sc8).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero;
            .reg .b32 p_both, cm, cs, m, s, q32, sc_both, sc_h2, sc0_h2, sc8_h2;
            .reg .b32 vh2_0, vh2_8, ph2_0, ph2_8;
            .reg .b16 sc16, h0, h1, h2, h3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 tbl_a, 0x3E3C3800;
            mov.b32 tbl_b, 0x46444240;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 p_both, $2, $4, 0x0040;
            and.b32 cm, p_both, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, p_both, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh2_0, q32, zero, 0x1404;
            prmt.b32 vh2_8, q32, zero, 0x3424;
            prmt.b32 sc_both, $3, $5, 0x0040;
            cvt.u16.u32 sc16, sc_both;
            cvt.rn.f16x2.e4m3x2 sc_h2, sc16;
            prmt.b32 sc0_h2, sc_h2, zero, 0x1010;
            prmt.b32 sc8_h2, sc_h2, zero, 0x3232;
            mul.rn.f16x2 ph2_0, vh2_0, sc0_h2;
            mul.rn.f16x2 ph2_8, vh2_8, sc8_h2;
            mov.b32 {h0, h1}, ph2_0;
            mov.b32 {h2, h3}, ph2_8;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=&r,=&r,r,r,r,r",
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
def e2m1x16_scale_f16_to_e4m3x16_sm89_w13d(
    w0: Uint32, w1: Uint32, ratio_u16: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Wave 13D direct E2M1->FP16x2 LUT 16-wide normalizer (eliminates 8 E4M3->F16 converts)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(ratio_u16).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero, rh2;
            .reg .b32 chunk, cm, cs, m, s, q32, vh0, vh1;
            .reg .b16 o0, o1;
            mov.b32 tbl_a, 0x3E3C3800;
            mov.b32 tbl_b, 0x46444240;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 rh2, $6, zero, 0x1010;

            and.b32 cm, $4, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, $4, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh0, q32, zero, 0x1404;
            prmt.b32 vh1, q32, zero, 0x3424;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $0, {o0, o1};

            shr.u32 chunk, $4, 16;
            and.b32 cm, chunk, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, chunk, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh0, q32, zero, 0x1404;
            prmt.b32 vh1, q32, zero, 0x3424;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $1, {o0, o1};

            and.b32 cm, $5, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, $5, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh0, q32, zero, 0x1404;
            prmt.b32 vh1, q32, zero, 0x3424;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $2, {o0, o1};

            shr.u32 chunk, $5, 16;
            and.b32 cm, chunk, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, chunk, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            prmt.b32 vh0, q32, zero, 0x1404;
            prmt.b32 vh1, q32, zero, 0x3424;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $3, {o0, o1};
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
def nvfp4_two_pairs_to_bf16x2x2_sm89(
    p0: Uint32, sc0: Uint32, p8: Uint32, sc8: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Decode two independent (E2M1 byte, E4M3 scale byte) pairs -> 2 x BF16x2.

    Shares the 4-nibble ``prmt`` decode and converts both E4M3 scales in one
    ``cvt.rn.f16x2.e4m3x2``. Branchless and 0-ULP bit-exact.
    """
    res = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [
            Uint32(p0).ir_value(loc=loc, ip=ip),
            Uint32(sc0).ir_value(loc=loc, ip=ip),
            Uint32(p8).ir_value(loc=loc, ip=ip),
            Uint32(sc8).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero;
            .reg .b32 p_both, cm, cs, m, s, q32, sc_both, sc_h2, sc0_h2, sc8_h2;
            .reg .b32 vh2_0, vh2_8, ph2_0, ph2_8;
            .reg .b16 q16_0, q16_8, sc16, h0, h1, h2, h3;
            .reg .f32 f0, f1, f2, f3;
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 p_both, $2, $4, 0x0040;
            and.b32 cm, p_both, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, p_both, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_8}, q32;
            cvt.rn.f16x2.e4m3x2 vh2_0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh2_8, q16_8;
            prmt.b32 sc_both, $3, $5, 0x0040;
            cvt.u16.u32 sc16, sc_both;
            cvt.rn.f16x2.e4m3x2 sc_h2, sc16;
            prmt.b32 sc0_h2, sc_h2, zero, 0x1010;
            prmt.b32 sc8_h2, sc_h2, zero, 0x3232;
            mul.rn.f16x2 ph2_0, vh2_0, sc0_h2;
            mul.rn.f16x2 ph2_8, vh2_8, sc8_h2;
            mov.b32 {h0, h1}, ph2_0;
            mov.b32 {h2, h3}, ph2_8;
            cvt.f32.f16 f0, h0;
            cvt.f32.f16 f1, h1;
            cvt.f32.f16 f2, h2;
            cvt.f32.f16 f3, h3;
            cvt.rn.bf16x2.f32 $0, f1, f0;
            cvt.rn.bf16x2.f32 $1, f3, f2;
        }
        """,
        "=&r,=&r,r,r,r,r",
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
def e2m1x16_scale_f16_to_e4m3x16_sm89(
    w0: Uint32, w1: Uint32, ratio_u16: Uint32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Expand 16 packed E2M1 nibbles (8B) * FP16 ratio -> 16 E4M3 bytes (16B).

    0-ULP bit-identical to running ``fp4_decode_2_sm89 -> half2_mul ->
    cvt.rn.satfinite.e4m3x2.f16x2`` on each byte, batched 16-wide with shared
    LUT constants.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(ratio_u16).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 tbl_a, tbl_b, tbl_s, zero, rh2;
            .reg .b32 chunk, cm, cs, m, s, q32, vh0, vh1;
            .reg .b16 q16_0, q16_1, o0, o1;
            mov.b32 tbl_a, 0x3C383000;
            mov.b32 tbl_b, 0x4C484440;
            mov.b32 tbl_s, 0x00008000;
            mov.b32 zero, 0;
            prmt.b32 rh2, $6, zero, 0x1010;

            and.b32 cm, $4, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, $4, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_1}, q32;
            cvt.rn.f16x2.e4m3x2 vh0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh1, q16_1;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $0, {o0, o1};

            shr.u32 chunk, $4, 16;
            and.b32 cm, chunk, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, chunk, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_1}, q32;
            cvt.rn.f16x2.e4m3x2 vh0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh1, q16_1;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $1, {o0, o1};

            and.b32 cm, $5, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, $5, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_1}, q32;
            cvt.rn.f16x2.e4m3x2 vh0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh1, q16_1;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $2, {o0, o1};

            shr.u32 chunk, $5, 16;
            and.b32 cm, chunk, 0x00007777;
            prmt.b32 m, tbl_a, tbl_b, cm;
            shr.u32 cs, chunk, 3;
            and.b32 cs, cs, 0x00001111;
            prmt.b32 s, tbl_s, zero, cs;
            or.b32 q32, m, s;
            mov.b32 {q16_0, q16_1}, q32;
            cvt.rn.f16x2.e4m3x2 vh0, q16_0;
            cvt.rn.f16x2.e4m3x2 vh1, q16_1;
            mul.f16x2 vh0, vh0, rh2;
            mul.f16x2 vh1, vh1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 o0, vh0;
            cvt.rn.satfinite.e4m3x2.f16x2 o1, vh1;
            mov.b32 $3, {o0, o1};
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
def e4m3x16_scale_f16_to_e4m3x16_sm89(
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    ratio_u16: Uint32,
    *,
    loc=None,
    ip=None,
) -> tuple[Uint32, Uint32, Uint32, Uint32]:
    """Rescale 16 packed E4M3 bytes (16B) by one FP16 ratio -> 16 E4M3 bytes."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
            Uint32(ratio_u16).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .b32 zero, rh2, h0, h1;
            .reg .b16 q0, q1;
            mov.b32 zero, 0;
            prmt.b32 rh2, $8, zero, 0x1010;

            mov.b32 {q0, q1}, $4;
            cvt.rn.f16x2.e4m3x2 h0, q0;
            cvt.rn.f16x2.e4m3x2 h1, q1;
            mul.f16x2 h0, h0, rh2;
            mul.f16x2 h1, h1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 q0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 q1, h1;
            mov.b32 $0, {q0, q1};

            mov.b32 {q0, q1}, $5;
            cvt.rn.f16x2.e4m3x2 h0, q0;
            cvt.rn.f16x2.e4m3x2 h1, q1;
            mul.f16x2 h0, h0, rh2;
            mul.f16x2 h1, h1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 q0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 q1, h1;
            mov.b32 $1, {q0, q1};

            mov.b32 {q0, q1}, $6;
            cvt.rn.f16x2.e4m3x2 h0, q0;
            cvt.rn.f16x2.e4m3x2 h1, q1;
            mul.f16x2 h0, h0, rh2;
            mul.f16x2 h1, h1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 q0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 q1, h1;
            mov.b32 $2, {q0, q1};

            mov.b32 {q0, q1}, $7;
            cvt.rn.f16x2.e4m3x2 h0, q0;
            cvt.rn.f16x2.e4m3x2 h1, q1;
            mul.f16x2 h0, h0, rh2;
            mul.f16x2 h1, h1, rh2;
            cvt.rn.satfinite.e4m3x2.f16x2 q0, h0;
            cvt.rn.satfinite.e4m3x2.f16x2 q1, h1;
            mov.b32 $3, {q0, q1};
        }
        """,
        "=&r,=&r,=&r,=&r,r,r,r,r,r",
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
def ue8m0_normal_word_byte_to_f32_sm89(
    word: Uint32, byte_idx: int, *, loc=None, ip=None
) -> Float32:
    """Extract a guaranteed-normal UE8M0 byte (1..254) from ``word`` as FP32."""
    bit_pos = 8 * int(byte_idx)
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            f"""
            {{
                .reg .b32 e;
                bfe.u32 e, $1, {bit_pos}, 8;
                shl.b32 e, e, 23;
                mov.b32 $0, e;
            }}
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
def ue8m0_inv_normal_to_f32_sm89(canonical: Uint32, *, loc=None, ip=None) -> Float32:
    """Exact ``2^(127 - canonical)`` as FP32 for ``canonical in [1..253]``."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(canonical).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b32 e;
                sub.u32 e, 254, $1;
                shl.b32 e, e, 23;
                mov.b32 $0, e;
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
def _ue8m0_diff_to_f16_pair_sm89(diff: Uint32, *, loc=None, ip=None) -> Uint32:
    """Exact duplicated FP16x2 representation of ``2^-diff`` for ``diff >= 0``.

    Matches ``io.py:stage_dsv41_fp8_scales`` bit-for-bit across all 65,536
    UE8M0 pairs (``diff <= 14`` normal, ``15..18`` subnormal, ``> 18`` zero)
    with zero SFU ``ex2.approx.f32`` instructions.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(diff).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_norm, p_sub;
                .reg .b32 e, sh, h_norm, h_sub, h16;
                setp.le.u32 p_norm, $1, 14;
                setp.le.u32 p_sub, $1, 18;
                sub.u32 e, 15, $1;
                shl.b32 h_norm, e, 10;
                sub.u32 sh, 24, $1;
                shl.b32 h_sub, 1, sh;
                selp.b32 h16, h_sub, 0, p_sub;
                selp.b32 h16, h_norm, h16, p_norm;
                shl.b32 e, h16, 16;
                or.b32 $0, h16, e;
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
def quantize_scaled_store_shared_perm_e4m3_sm89(
    smem_addr: Int32,
    scaled_value0: Float32,
    scaled_value1: Float32,
    inv_scale: Float32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Scale, quantize in one ``cvt.rn.satfinite.e4m3x2.f32``, and store at
    permuted W columns ``[smem_addr]`` (``wcol_e0``) and ``[smem_addr+4]``
    (``wcol_e1 == wcol_e0 + 4`` for every even candidate ``cand_e0``).
    """
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(scaled_value0).ir_value(loc=loc, ip=ip),
            Float32(scaled_value1).ir_value(loc=loc, ip=ip),
            Float32(inv_scale).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .f32 s0, s1;
            .reg .b16 fp8_pair;
            .reg .b32 b0, b1;
            mul.f32 s0, $1, $3;
            mul.f32 s1, $2, $3;
            cvt.rn.satfinite.e4m3x2.f32 fp8_pair, s1, s0;
            cvt.u32.u16 b0, fp8_pair;
            shr.u32 b1, b0, 8;
            st.shared.u8 [$0], b0;
            st.shared.u8 [$0+4], b1;
        }
        """,
        "r,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def stage_dsv41_fp8_scales_sm89(
    source: cute.Tensor,
    record_offset: Int64,
    ratio_addr: Int32,
    scales_addr: Int32,
    valid: Boolean,
    *,
    swa: cutlass.Constexpr,
) -> None:
    """SM89 fast DSV4.1 canonical FP8 scale/ratio staging (0-ULP exact).

    Replaces 16-32 SFU ``ex2.approx.f32`` calls and 16 scalar shared stores
    per row with branchless integer FP16 ratio construction (SWA), batched
    ``cvt_e4m3x4_to_f32x4`` + integer reciprocal shift (Indexed), and four
    128-bit ``st.shared.v4.u32`` stores.
    """
    if valid:
        if cutlass.const_expr(swa):
            m0, m1, m2, m3 = ld_global_nc_v4_u32(
                get_ptr_as_int64(source, record_offset + Int64(512))
            )
            metadata = [m0, m1, m2, m3]
            scale_word_lo = Uint32(0)
            scale_word_hi = Uint32(0)
            for pair_idx in cutlass.range_constexpr(4):
                packed = metadata[pair_idx]
                lo0 = packed & Uint32(0xFF)
                hi0 = (packed >> Uint32(8)) & Uint32(0xFF)
                can0 = cutlass.max(cutlass.max(lo0, hi0), Uint32(1))
                r0 = _ue8m0_diff_to_f16_pair_sm89(can0 - lo0)
                r1 = _ue8m0_diff_to_f16_pair_sm89(can0 - hi0)

                lo1 = (packed >> Uint32(16)) & Uint32(0xFF)
                hi1 = packed >> Uint32(24)
                can1 = cutlass.max(cutlass.max(lo1, hi1), Uint32(1))
                r2 = _ue8m0_diff_to_f16_pair_sm89(can1 - lo1)
                r3 = _ue8m0_diff_to_f16_pair_sm89(can1 - hi1)

                st_shared_v4_u32(ratio_addr + Int32(pair_idx * 16), r0, r1, r2, r3)
                g0 = pair_idx * 2
                if cutlass.const_expr(g0 < 4):
                    scale_word_lo |= can0 << Uint32(g0 * 8)
                    scale_word_lo |= can1 << Uint32((g0 + 1) * 8)
                else:
                    scale_word_hi |= can0 << Uint32((g0 - 4) * 8)
                    scale_word_hi |= can1 << Uint32((g0 - 3) * 8)
            st_shared_u32(scales_addr, scale_word_lo)
            st_shared_u32(scales_addr + Int32(4), scale_word_hi)
        else:
            m0, m1, m2, m3 = ld_global_nc_v4_u32(
                get_ptr_as_int64(source, record_offset + Int64(256))
            )
            m4, m5, m6, m7 = ld_global_nc_v4_u32(
                get_ptr_as_int64(source, record_offset + Int64(272))
            )
            metadata = [m0, m1, m2, m3, m4, m5, m6, m7]
            scale_word_lo = Uint32(0)
            scale_word_hi = Uint32(0)
            for pair_idx in cutlass.range_constexpr(4):
                g0 = pair_idx * 2
                s0, s1, s2, s3 = cvt_e4m3x4_to_f32x4(metadata[g0])
                s0 = fmax_f32(s0, Float32(0.0))
                s1 = fmax_f32(s1, Float32(0.0))
                s2 = fmax_f32(s2, Float32(0.0))
                s3 = fmax_f32(s3, Float32(0.0))
                largest0 = fmax_f32(fmax_f32(s0, s1), fmax_f32(s2, s3))
                _, can0 = pow2_ceil_ue8m0(
                    fmax_f32(largest0 * Float32(6.0 / 448.0), Float32(2.0**-126))
                )
                inv0 = ue8m0_inv_normal_to_f32_sm89(can0)
                r0 = pack_f32x2_to_f16x2(s0 * inv0, s1 * inv0)
                r1 = pack_f32x2_to_f16x2(s2 * inv0, s3 * inv0)

                s4, s5, s6, s7 = cvt_e4m3x4_to_f32x4(metadata[g0 + 1])
                s4 = fmax_f32(s4, Float32(0.0))
                s5 = fmax_f32(s5, Float32(0.0))
                s6 = fmax_f32(s6, Float32(0.0))
                s7 = fmax_f32(s7, Float32(0.0))
                largest1 = fmax_f32(fmax_f32(s4, s5), fmax_f32(s6, s7))
                _, can1 = pow2_ceil_ue8m0(
                    fmax_f32(largest1 * Float32(6.0 / 448.0), Float32(2.0**-126))
                )
                inv1 = ue8m0_inv_normal_to_f32_sm89(can1)
                r2 = pack_f32x2_to_f16x2(s4 * inv1, s5 * inv1)
                r3 = pack_f32x2_to_f16x2(s6 * inv1, s7 * inv1)

                st_shared_v4_u32(ratio_addr + Int32(pair_idx * 16), r0, r1, r2, r3)
                if cutlass.const_expr(g0 < 4):
                    scale_word_lo |= can0 << Uint32(g0 * 8)
                    scale_word_lo |= can1 << Uint32((g0 + 1) * 8)
                else:
                    scale_word_hi |= can0 << Uint32((g0 - 4) * 8)
                    scale_word_hi |= can1 << Uint32((g0 - 3) * 8)
            st_shared_u32(scales_addr, scale_word_lo)
            st_shared_u32(scales_addr + Int32(4), scale_word_hi)
    else:
        for pair_idx in cutlass.range_constexpr(4):
            st_shared_v4_u32(
                ratio_addr + Int32(pair_idx * 16),
                Uint32(0),
                Uint32(0),
                Uint32(0),
                Uint32(0),
            )
        st_shared_u32(scales_addr, Uint32(0x7F7F7F7F))
        st_shared_u32(scales_addr + Int32(4), Uint32(0x7F7F7F7F))


__all__ = [
    "cp_async_copy_row_bytes_sm89",
    "cp_async_mbar_arrive_noinc_ptr",
    "cvt_e2m1x8_f32_sm89",
    "cvt_e4m3x4_to_f16x2x4_broadcast_sm89",
    "cvt_fp32x2_to_e2m1x2_sm89",
    "e2m1x16_scale_f16_to_e4m3x16_sm89",
    "e2m1x16_scale_f16_to_e4m3x16_sm89_w13d",
    "e4m3x16_scale_f16_to_e4m3x16_sm89",
    "e4m3x4_f32scale_to_bf16x2x2_sm89",
    "fence_acq_rel_cta",
    "fma_rn_f32_sm89",
    "fp4_decode_2_sm89",
    "io_group_sync",
    "ld_global_cs_v4_u32",
    "mbar_arrive_ptr",
    "mbar_init_ptr",
    "mbar_wait_ptr",
    "mixed_pairs_to_bf16x2_sm89",
    "mul_rn_f32_sm89",
    "mxfp8_pair_to_bf16x2_f32_sm89",
    "mxfp8_pair_to_bf16x2_sm89",
    "nvfp4_pair_to_bf16x2_sm89",
    "nvfp4_two_pairs_to_bf16x2x2_sm89",
    "nvfp4_two_pairs_to_bf16x2x2_sm89_w13d",
    "nvfp4x4_f16scale_to_bf16x2x2_sm89",
    "nvfp4x4_f16scale_to_bf16x2x2_sm89_w13d",
    "pack_f32x2_to_bfloat2_sm89",
    "quantize_and_pack_16_div_rn_sm89",
    "quantize_and_pack_16_fast_sm89",
    "quantize_scaled_store_shared_perm_e4m3_sm89",
    "sm89_mla_w13d_enabled",
    "st_global_cs_v4_u32",
    "st_shared_bf16x2_from_f32",
    "stage_dsv41_fp8_scales_sm89",
    "store_bf16x2_sm89",
    "store_v4_bf16x2_sm89",
    "target_is_pre_hopper",
    "ue8m0_byte_to_f32_sm89",
    "ue8m0_inv_normal_to_f32_sm89",
    "ue8m0_normal_word_byte_to_f32_sm89",
    "ue8m0_word_byte_to_f32_sm89",
]
