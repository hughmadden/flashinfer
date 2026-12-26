"""Row-tile mHC projection with full-range BF16 operands.

The row-tile, split-K scheduling follows DeepSeek TileKernels' mHC projection;
SM120 uses compensated mma.sync TF32 with the lagged four-stream contract.
"""

import os
from functools import cache

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import torch
from cutlass import Float32, Int32, Int64, Uint32, const_expr
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass._mlir.dialects import llvm

from b12x._lib.compile_plan import (
    compile_only_launches,
    compile_only_launches_enabled,
    load_programs,
)
from b12x._lib.compiler import DimKey, KernelCompileSpec, run_compiled, tensor_key
from b12x._lib.program_cache import register_program_cache
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_f32,
    ld_global_v4_f32,
    ld_global_v4_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v2_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32, tf32_mma_m16n8k8_f32
from b12x._lib.intrinsics.packed import f32_to_raw_bits, f32_to_tf32_bits
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from ._kernels import (
    _bf16x2_to_f32x2,
    _compile_mhc_entry,
    _contract_four,
    _ld_global_evict_first_v4_u32,
    _load_mhc_pack as _ld_global_v4_u32_safe,
    _mhc_pdl_enabled,
    _mhc_sm89_w10c_enabled,
    _store_mhc_pack as _st_global_v4_u32_safe,
    _tf32_residual_bits,
    _warp_allreduce_sum,
    _warp_quad_allreduce_max,
    _warp_quad_allreduce_sum,
    _warp_column4_allreduce_sum,
)


from ._tuning import _MHC_L2_SIZE_BYTES, mhc_l2_size_bytes


def _fused_pdl_enabled(device) -> bool:
    """Return True when SM120+ consumer/producer PDL is enabled for fused TF32 mHC."""
    return sm120_consumer_pdl_enabled(
        device,
        env_var="B12X_MHC_FUSED_PDL",
        default=True,
    )


def mhc_fused_fast_mma_enabled() -> bool:
    """Return True when prefill _FusedPartial uses pre-split TF32 B + ldmatrix A/B."""
    return True


def mhc_finalize_mxfp8_enabled() -> bool:
    """Return True when prefill _FusedFinalize may fuse MXFP8 quantization epilogue."""
    return True


def mhc_cs_store_enabled() -> bool:
    """Return True when prefill _FusedPartial may use streaming .cs residual stores."""
    return True


def mhc_default_res_cs_store(
    residual_bytes: int,
    *,
    is_decode: bool,
    device: object | None = None,
) -> bool:
    """Resolve default streaming ``.cs`` residual store policy for ``_FusedPartial``.

    Decode always uses ``.cs`` stores; prefill enables ``.cs`` stores once
    ``residual_bytes > mhc_l2_size_bytes(device)`` (24 MiB on SM121, 96 MiB on
    SM120, SM103, and unspecified devices).
    """
    if is_decode:
        return True
    if not mhc_cs_store_enabled():
        return False
    return int(residual_bytes) > mhc_l2_size_bytes(device)


@dsl_user_op
def _tf32_mma_m16n8k8_hi_lo_f32(
    hi0: Float32,
    hi1: Float32,
    hi2: Float32,
    hi3: Float32,
    lo0: Float32,
    lo1: Float32,
    lo2: Float32,
    lo3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    h0: Uint32,
    h1: Uint32,
    l0: Uint32,
    l1: Uint32,
    *,
    loc=None,
    ip=None,
):
    """Fused hi+lo TF32 m16n8k8 MMA pair sharing (a0..a3), in-place and ordered.

    ``has_side_effects=True`` prevents ptxas from hoisting all 24 ``LDSM``
    loads across ``kk=0..15`` ahead of the HMMAs (keeping ``LOCAL=0, STACK=0``),
    and tied accumulator constraints ``0..7`` eliminate R->R accumulator MOVs.
    """
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [
            Uint32(a0).ir_value(loc=loc, ip=ip),
            Uint32(a1).ir_value(loc=loc, ip=ip),
            Uint32(a2).ir_value(loc=loc, ip=ip),
            Uint32(a3).ir_value(loc=loc, ip=ip),
            Uint32(h0).ir_value(loc=loc, ip=ip),
            Uint32(h1).ir_value(loc=loc, ip=ip),
            Uint32(l0).ir_value(loc=loc, ip=ip),
            Uint32(l1).ir_value(loc=loc, ip=ip),
            Float32(hi0).ir_value(loc=loc, ip=ip),
            Float32(hi1).ir_value(loc=loc, ip=ip),
            Float32(hi2).ir_value(loc=loc, ip=ip),
            Float32(hi3).ir_value(loc=loc, ip=ip),
            Float32(lo0).ir_value(loc=loc, ip=ip),
            Float32(lo1).ir_value(loc=loc, ip=ip),
            Float32(lo2).ir_value(loc=loc, ip=ip),
            Float32(lo3).ir_value(loc=loc, ip=ip),
        ],
        """
        mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {$0, $1, $2, $3},
        {$8, $9, $10, $11},
        {$12, $13},
        {$0, $1, $2, $3};
        mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32
        {$4, $5, $6, $7},
        {$8, $9, $10, $11},
        {$14, $15},
        {$4, $5, $6, $7};
        """,
        "=f,=f,=f,=f,=f,=f,=f,=f,r,r,r,r,r,r,r,r,0,1,2,3,4,5,6,7",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Streaming (.cs / evict-first) 128-bit global load with 4B/2B fallbacks."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 h0, h1;
            and.b64 rem, $4, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];
            @p16 bra ld_done;
            and.b64 rem, $4, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra ld_b16;
            ld.global.cs.u32 $0, [$4];
            ld.global.cs.u32 $1, [$4+4];
            ld.global.cs.u32 $2, [$4+8];
            ld.global.cs.u32 $3, [$4+12];
            bra ld_done;
        ld_b16:
            ld.global.cs.u16 h0, [$4];
            ld.global.cs.u16 h1, [$4+2];
            bfi.b32 $0, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+4];
            ld.global.cs.u16 h1, [$4+6];
            bfi.b32 $1, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+8];
            ld.global.cs.u16 h1, [$4+10];
            bfi.b32 $2, h1, h0, 16, 16;
            ld.global.cs.u16 h0, [$4+12];
            ld.global.cs.u16 h1, [$4+14];
            bfi.b32 $3, h1, h0, 16, 16;
        ld_done:
        }
        """,
        "=&r,=&r,=&r,=&r,l",
        has_side_effects=True,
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
def _ld_global_cs_v4_b32_aligned_eb(addr: Int64, *, loc=None, ip=None):
    """Earlyclobber 16-byte-aligned streaming (.cs) 128-bit load with memory fence."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=&r,=&r,=&r,=&r,l,~{memory}",
        has_side_effects=True,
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
def _st_global_wb_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Write-back (.wb) 128-bit global store with 4B/2B fallbacks."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 hi;
            and.b64 rem, $0, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};
            @p16 bra st_done;
            and.b64 rem, $0, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra st_b16;
            st.global.wb.u32 [$0], $1;
            st.global.wb.u32 [$0+4], $2;
            st.global.wb.u32 [$0+8], $3;
            st.global.wb.u32 [$0+12], $4;
            bra st_done;
        st_b16:
            st.global.wb.u16 [$0], $1;
            shr.u32 hi, $1, 16;
            st.global.wb.u16 [$0+2], hi;
            st.global.wb.u16 [$0+4], $2;
            shr.u32 hi, $2, 16;
            st.global.wb.u16 [$0+6], hi;
            st.global.wb.u16 [$0+8], $3;
            shr.u32 hi, $3, 16;
            st.global.wb.u16 [$0+10], hi;
            st.global.wb.u16 [$0+12], $4;
            shr.u32 hi, $4, 16;
            st.global.wb.u16 [$0+14], hi;
        st_done:
        }
        """,
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Streaming (.cs / evict-first) 128-bit global store with 4B/2B fallbacks."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p16, p4;
            .reg .u64 rem;
            .reg .u32 hi;
            and.b64 rem, $0, 15;
            setp.eq.u64 p16, rem, 0;
            @p16 st.global.cs.v4.u32 [$0], {$1, $2, $3, $4};
            @p16 bra st_done;
            and.b64 rem, $0, 3;
            setp.eq.u64 p4, rem, 0;
            @!p4 bra st_b16;
            st.global.cs.u32 [$0], $1;
            st.global.cs.u32 [$0+4], $2;
            st.global.cs.u32 [$0+8], $3;
            st.global.cs.u32 [$0+12], $4;
            bra st_done;
        st_b16:
            st.global.cs.u16 [$0], $1;
            shr.u32 hi, $1, 16;
            st.global.cs.u16 [$0+2], hi;
            st.global.cs.u16 [$0+4], $2;
            shr.u32 hi, $2, 16;
            st.global.cs.u16 [$0+6], hi;
            st.global.cs.u16 [$0+8], $3;
            shr.u32 hi, $3, 16;
            st.global.cs.u16 [$0+10], hi;
            st.global.cs.u16 [$0+12], $4;
            shr.u32 hi, $4, 16;
            st.global.cs.u16 [$0+14], hi;
        st_done:
        }
        """,
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _pack_bf16_pair(lo: Float32, hi: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [lo.ir_value(loc=loc, ip=ip), hi.ir_value(loc=loc, ip=ip)],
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
def _st_global_v4_u32_aligned(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single-instruction 16-byte-aligned 128-bit global store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_cs_v4_u32_aligned(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single-instruction 16-byte-aligned streaming (.cs) 128-bit global store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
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
def _st_global_wb_v4_u32_aligned(
    addr: Int64,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    """Single-instruction 16-byte-aligned write-back (.wb) 128-bit global store."""
    llvm.inline_asm(
        None,
        [
            Int64(addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.wb.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _warp_oct_allreduce_sum(value: Float32) -> Float32:
    value = _warp_quad_allreduce_sum(value)
    value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=4))
    return value


@cute.jit
def _warp_half_allreduce_sum(value: Float32) -> Float32:
    value = _warp_quad_allreduce_sum(value)
    value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=4))
    value = Float32(value + cute.arch.shuffle_sync_bfly(value, offset=8))
    return value


class _FusedPartial:
    def __init__(
        self,
        hidden,
        pre_only,
        tile_m,
        fuse_norm,
        k_splits=None,
        lagged=True,
        g_steps=None,
        fast_mma=None,
        res_cs_store=None,
        dbuf_b=None,
        safe_aligned_cs=None,
        use_pdl=True,
    ):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.lagged = bool(lagged)
        self.fuse_norm = bool(fuse_norm) and self.lagged
        self.use_pdl = bool(use_pdl)
        total_steps = self.hidden // 32
        self.total_steps = total_steps
        self.splits = total_steps if k_splits is None else int(k_splits)
        if self.tile_m not in (16, 32, 64):
            raise ValueError(
                f"fused TF32 partial supports tile_m in (16, 32, 64), got {self.tile_m}"
            )
        if self.splits <= 0 or self.splits > total_steps:
            raise ValueError(
                f"fused TF32 k_splits={self.splits} must be in [1, {total_steps}]"
            )
        self.non_uniform_splits = (total_steps % self.splits) != 0
        self.steps_per_split = total_steps // self.splits
        self.is_decode = self.splits == total_steps
        eff_fast_mma = (
            mhc_fused_fast_mma_enabled() if fast_mma is None else bool(fast_mma)
        )
        # Prefill-only & tile_m >= 64: decode (is_decode / steps_per_split == 1)
        # stays 100% untouched.
        self.fast_mma = bool(
            eff_fast_mma and (not self.is_decode) and self.tile_m >= 64
        )
        # Decode (steps_per_split == 1) always uses streaming .cs store; prefill
        # enables .cs store via res_cs_store when mhc_default_res_cs_store triggers.
        self.res_cs_store = (
            self.is_decode if res_cs_store is None else bool(res_cs_store)
        )
        # Prefill-only: hoisted aligned .cs loads (earlyclobber + sync_warp fence -> STACK=0)
        # and hoisted aligned y stores.
        eff_safe_aligned_cs = True if safe_aligned_cs is None else bool(safe_aligned_cs)
        self.safe_aligned_cs = bool(eff_safe_aligned_cs and (not self.is_decode))
        if g_steps is not None:
            self.g_steps = int(g_steps)
            if self.g_steps not in (1, 2, 4):
                raise ValueError(
                    f"fused TF32 g_steps must be in (1, 2, 4), got {self.g_steps}"
                )
            if self.g_steps > 1:
                if self.tile_m not in (32, 64):
                    raise ValueError(
                        f"fused TF32 g_steps={self.g_steps} requires tile_m in (32, 64)"
                    )
                if self.non_uniform_splits:
                    if (
                        total_steps % self.g_steps != 0
                        or (total_steps // self.g_steps) < self.splits
                    ):
                        raise ValueError(
                            f"fused TF32 non-uniform k_splits={self.splits} with g_steps={self.g_steps} "
                            f"requires total_steps ({total_steps}) divisible by g_steps and >= splits * g_steps"
                        )
                elif self.steps_per_split % self.g_steps != 0:
                    raise ValueError(
                        f"fused TF32 g_steps={self.g_steps} requires steps_per_split "
                        f"({self.steps_per_split}) divisible by g_steps"
                    )
        elif not self.non_uniform_splits:
            if self.tile_m == 64 and self.steps_per_split % 4 == 0:
                self.g_steps = 4
            elif self.tile_m in (32, 64) and self.steps_per_split % 2 == 0:
                self.g_steps = 2
            else:
                self.g_steps = 1
        else:
            # Non-uniform k_splits (e.g. H=5120 total_steps=160: k_splits=15 -> 10*12 + 5*8
            # with g_steps=4).
            if (
                self.tile_m == 64
                and total_steps % 4 == 0
                and (total_steps // 4) >= self.splits
            ):
                self.g_steps = 4
            elif (
                self.tile_m in (32, 64)
                and total_steps % 2 == 0
                and (total_steps // 2) >= self.splits
            ):
                self.g_steps = 2
            else:
                self.g_steps = 1
        total_units = total_steps // self.g_steps
        self.units_per_split_base = total_units // self.splits
        self.units_per_split_rem = total_units % self.splits
        eff_dbuf_b = True if dbuf_b is None else bool(dbuf_b)
        # Double-buffered pre-split B SMEM: tile_m=64 only (keeps tile_m=32
        # at 40 KiB <= 44 KiB for 2 CTAs/SM).
        # - g_steps=4: 96 KiB unified SMEM (B0[0..24K], A[24K..88K] with A0 at [72K..88K],
        #   B1[72K..96K] aliasing dead A0 after MMA0) -> <= 99 KiB SM120 limit.
        # - g_steps=2: 80 KiB SMEM (B0[0..24K], B1[24K..48K], A[48K..80K]).
        self.dbuf_b = bool(
            eff_dbuf_b
            and self.fast_mma
            and self.tile_m == 64
            and self.g_steps in (2, 4)
        )
        self.num_stages = 2 if not self.is_decode else 1
        self.a_stages = self.g_steps if self.g_steps > 1 else self.num_stages
        self.num_warps = 12 if self.tile_m == 64 else 8
        self.num_threads = self.num_warps * 32
        self.load_warps = self.tile_m // 8
        if (24 * 128) % (self.num_threads * 4) != 0:
            raise ValueError("num_threads * 4 must divide 24 * 128")
        self.b_iters = (24 * 128) // (self.num_threads * 4)
        self.b_k8_iters = (384 + self.num_threads - 1) // self.num_threads
        self.b_stage_stride = 0
        self.a_smem_offset = 0
        if self.dbuf_b:
            self.a_smem_bytes = self.a_stages * self.tile_m * 256
            if self.g_steps == 4:
                self.b_smem_bytes = 2 * 24 * 128 * 4
                self.a_smem_offset = 24576
                self.b_stage_stride = 73728
                self.shared_bytes = 98304  # 96 KiB <= 99 KiB SM120 limit
            else:
                self.b_smem_bytes = 2 * (2 * 24 * 128 * 4)
                self.a_smem_offset = 49152
                self.b_stage_stride = 24576
                self.shared_bytes = self.a_smem_bytes + self.b_smem_bytes  # 80 KiB
        elif self.fast_mma:
            # Zero-pad 8-way XOR-swizzled BF16 A (256 B/row, 128B aligned) +
            # single-stage two-plane pre-split TF32 (hi, lo) B (24,576 B, 128B aligned).
            self.a_smem_bytes = self.a_stages * self.tile_m * 256
            self.b_smem_bytes = 2 * 24 * 128 * 4
            self.shared_bytes = self.a_smem_bytes + self.b_smem_bytes
        else:
            self.a_smem_bytes = self.a_stages * self.tile_m * 136 * 2
            self.b_smem_bytes = self.num_stages * 24 * 132 * 4
            self.shared_bytes = self.a_smem_bytes + self.b_smem_bytes

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x, residual, post, comb, fn, incoming, out, y, partials, tokens
        ).launch(
            grid=((tokens + self.tile_m - 1) // self.tile_m, self.splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def load_b(
        self,
        fn_base: Int64,
        fn_aligned: cutlass.Boolean,
        bbase: Uint32,
        hbase: Int32,
        stage: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        stage_off = Uint32(stage) * Uint32(24 * 132 * 4)
        for i in cutlass.range_constexpr(self.b_iters):
            linear = i * (self.num_threads * 4) + tid * 4
            n, k = linear // 128, linear % 128
            src = (
                Int64(n) * Int64(4 * self.hidden)
                + Int64(k // 32) * Int64(self.hidden)
                + Int64(hbase + k % 32)
            )
            dst = bbase + stage_off + Uint32((n * 132 + k) * 4)
            address = fn_base + src * Int64(4)
            if fn_aligned:
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def issue_load_b_fast(
        self,
        fn_base: Int64,
        fn_aligned: cutlass.Boolean,
        b_pref: cute.Tensor,
        hbase: Int32,
    ):
        """Prefetch 24x128 FP32 fn weights into registers (8 contiguous floats/group)."""
        tid, _, _ = cute.arch.thread_idx()
        for i in cutlass.range_constexpr(self.b_k8_iters):
            g8 = Int32(i * self.num_threads) + tid
            if const_expr((i + 1) * self.num_threads <= 384):
                n = g8 >> Int32(4)
                kk = g8 & Int32(15)
                stream = kk >> Int32(2)
                h_off = (kk & Int32(3)) << Int32(3)
                src = (
                    Int64(n) * Int64(4 * self.hidden)
                    + Int64(stream) * Int64(self.hidden)
                    + Int64(hbase + h_off)
                )
                addr = fn_base + src * Int64(4)
                if fn_aligned:
                    f0, f1, f2, f3 = ld_global_v4_f32(addr)
                    f4, f5, f6, f7 = ld_global_v4_f32(addr + Int64(16))
                    b_pref[i, 0] = f0
                    b_pref[i, 1] = f1
                    b_pref[i, 2] = f2
                    b_pref[i, 3] = f3
                    b_pref[i, 4] = f4
                    b_pref[i, 5] = f5
                    b_pref[i, 6] = f6
                    b_pref[i, 7] = f7
                else:
                    for part in cutlass.range_constexpr(8):
                        b_pref[i, part] = ld_global_f32(addr + Int64(part * 4))
            elif g8 < Int32(384):
                n = g8 >> Int32(4)
                kk = g8 & Int32(15)
                stream = kk >> Int32(2)
                h_off = (kk & Int32(3)) << Int32(3)
                src = (
                    Int64(n) * Int64(4 * self.hidden)
                    + Int64(stream) * Int64(self.hidden)
                    + Int64(hbase + h_off)
                )
                addr = fn_base + src * Int64(4)
                if fn_aligned:
                    f0, f1, f2, f3 = ld_global_v4_f32(addr)
                    f4, f5, f6, f7 = ld_global_v4_f32(addr + Int64(16))
                    b_pref[i, 0] = f0
                    b_pref[i, 1] = f1
                    b_pref[i, 2] = f2
                    b_pref[i, 3] = f3
                    b_pref[i, 4] = f4
                    b_pref[i, 5] = f5
                    b_pref[i, 6] = f6
                    b_pref[i, 7] = f7
                else:
                    for part in cutlass.range_constexpr(8):
                        b_pref[i, part] = ld_global_f32(addr + Int64(part * 4))

    @cute.jit
    def split_store_b_fast(
        self,
        b_pref: cute.Tensor,
        bbase: Uint32,
    ):
        """Split prefetched FP32 fn into (hi, lo) TF32 once per CTA into swizzled SMEM.

        Stores even k=(0,2,4,6) at k4=(2*kk)^(n&7) and odd k=(1,3,5,7) at
        k4=(2*kk+1)^(n&7) in two 12,288 B planes (hi at +0, lo at +12288) so
        each MMA step reads (h0, h1, l0, l1) via a single conflict-free LDSM.x4
        matching the even/odd BF16 unpack of A without any warp shuffles.
        """
        tid, _, _ = cute.arch.thread_idx()
        for i in cutlass.range_constexpr(self.b_k8_iters):
            g8 = Int32(i * self.num_threads) + tid
            if const_expr((i + 1) * self.num_threads <= 384):
                f0 = b_pref[i, 0]
                f1 = b_pref[i, 1]
                f2 = b_pref[i, 2]
                f3 = b_pref[i, 3]
                f4 = b_pref[i, 4]
                f5 = b_pref[i, 5]
                f6 = b_pref[i, 6]
                f7 = b_pref[i, 7]
                h0 = f32_to_tf32_bits(f0)
                h1 = f32_to_tf32_bits(f1)
                h2 = f32_to_tf32_bits(f2)
                h3 = f32_to_tf32_bits(f3)
                h4 = f32_to_tf32_bits(f4)
                h5 = f32_to_tf32_bits(f5)
                h6 = f32_to_tf32_bits(f6)
                h7 = f32_to_tf32_bits(f7)
                l0 = _tf32_residual_bits(f0, h0)
                l1 = _tf32_residual_bits(f1, h1)
                l2 = _tf32_residual_bits(f2, h2)
                l3 = _tf32_residual_bits(f3, h3)
                l4 = _tf32_residual_bits(f4, h4)
                l5 = _tf32_residual_bits(f5, h5)
                l6 = _tf32_residual_bits(f6, h6)
                l7 = _tf32_residual_bits(f7, h7)
                n = g8 >> Int32(4)
                kk = g8 & Int32(15)
                n_xor = n & Int32(7)
                k4_even = (kk << Int32(1)) ^ n_xor
                k4_odd = k4_even ^ Int32(1)
                row_off = Uint32(n << Int32(9))
                off_even = bbase + row_off + Uint32(k4_even << Int32(4))
                off_odd = bbase + row_off + Uint32(k4_odd << Int32(4))
                st_shared_v4_u32(off_even, h0, h2, h4, h6)
                st_shared_v4_u32(off_odd, h1, h3, h5, h7)
                st_shared_v4_u32(off_even + Uint32(12288), l0, l2, l4, l6)
                st_shared_v4_u32(off_odd + Uint32(12288), l1, l3, l5, l7)
            elif g8 < Int32(384):
                f0 = b_pref[i, 0]
                f1 = b_pref[i, 1]
                f2 = b_pref[i, 2]
                f3 = b_pref[i, 3]
                f4 = b_pref[i, 4]
                f5 = b_pref[i, 5]
                f6 = b_pref[i, 6]
                f7 = b_pref[i, 7]
                h0 = f32_to_tf32_bits(f0)
                h1 = f32_to_tf32_bits(f1)
                h2 = f32_to_tf32_bits(f2)
                h3 = f32_to_tf32_bits(f3)
                h4 = f32_to_tf32_bits(f4)
                h5 = f32_to_tf32_bits(f5)
                h6 = f32_to_tf32_bits(f6)
                h7 = f32_to_tf32_bits(f7)
                l0 = _tf32_residual_bits(f0, h0)
                l1 = _tf32_residual_bits(f1, h1)
                l2 = _tf32_residual_bits(f2, h2)
                l3 = _tf32_residual_bits(f3, h3)
                l4 = _tf32_residual_bits(f4, h4)
                l5 = _tf32_residual_bits(f5, h5)
                l6 = _tf32_residual_bits(f6, h6)
                l7 = _tf32_residual_bits(f7, h7)
                n = g8 >> Int32(4)
                kk = g8 & Int32(15)
                n_xor = n & Int32(7)
                k4_even = (kk << Int32(1)) ^ n_xor
                k4_odd = k4_even ^ Int32(1)
                row_off = Uint32(n << Int32(9))
                off_even = bbase + row_off + Uint32(k4_even << Int32(4))
                off_odd = bbase + row_off + Uint32(k4_odd << Int32(4))
                st_shared_v4_u32(off_even, h0, h2, h4, h6)
                st_shared_v4_u32(off_odd, h1, h3, h5, h7)
                st_shared_v4_u32(off_even + Uint32(12288), l0, l2, l4, l6)
                st_shared_v4_u32(off_odd + Uint32(12288), l1, l3, l5, l7)

    @cute.jit
    def load_a_and_stats(
        self,
        x_base: Int64,
        res_base: Int64,
        out_base: Int64,
        y_base: Int64,
        res_aligned: cutlass.Boolean,
        x_aligned: cutlass.Boolean,
        out_aligned: cutlass.Boolean,
        y_aligned: cutlass.Boolean,
        abase: Uint32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c_vals: cute.Tensor,
        stats: cute.Tensor,
        tile: Int32,
        hbase: Int32,
        stage: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        if warp < self.load_warps:
            qrow, qcol = lane // 4, lane % 4
            localrow = warp * 8 + qrow
            row = tile * self.tile_m + localrow
            in_bounds = row < tokens
            h_bytes = Int64(self.hidden * 2)
            h8_bytes = Int64(hbase + qcol * 8) * Int64(2)
            row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
            row_y_off = Int64(row) * h_bytes + h8_bytes
            r0w = cute.make_rmem_tensor((4,), Uint32)
            r1w = cute.make_rmem_tensor((4,), Uint32)
            r2w = cute.make_rmem_tensor((4,), Uint32)
            r3w = cute.make_rmem_tensor((4,), Uint32)
            xw = cute.make_rmem_tensor((4,), Uint32)
            o0w = cute.make_rmem_tensor((4,), Uint32)
            o1w = cute.make_rmem_tensor((4,), Uint32)
            o2w = cute.make_rmem_tensor((4,), Uint32)
            o3w = cute.make_rmem_tensor((4,), Uint32)
            yw = cute.make_rmem_tensor((4,), Uint32)
            local_sq_r = Float32(0)
            local_sq_y = Float32(0)
            sq_r_e = cute.make_rmem_tensor((8,), Float32)
            sq_y_e = cute.make_rmem_tensor((8,), Float32)
            if const_expr(self.lagged):
                sq_r_e.fill(0.0)
                sq_y_e.fill(0.0)
            if in_bounds:
                if const_expr(self.safe_aligned_cs):
                    if res_aligned:
                        v0 = _ld_global_cs_v4_b32_aligned_eb(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + h_bytes
                        )
                        v2 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                    else:
                        v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                        v2 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                else:
                    v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                    v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                    v2 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(2) * h_bytes
                    )
                    v3 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(3) * h_bytes
                    )
                    for wd in cutlass.range_constexpr(4):
                        r0w[wd] = v0[wd]
                        r1w[wd] = v1[wd]
                        r2w[wd] = v2[wd]
                        r3w[wd] = v3[wd]
                if const_expr(not self.pre_only):
                    if const_expr(self.safe_aligned_cs):
                        if x_aligned:
                            vx = _ld_global_cs_v4_b32_aligned_eb(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                        else:
                            vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                    else:
                        vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = vx[wd]
                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        o0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo
                            + c_vals[0] * r0_lo
                            + c_vals[4] * r1_lo
                            + c_vals[8] * r2_lo
                            + c_vals[12] * r3_lo,
                            p0 * xv_hi
                            + c_vals[0] * r0_hi
                            + c_vals[4] * r1_hi
                            + c_vals[8] * r2_hi
                            + c_vals[12] * r3_hi,
                        )
                        o1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo
                            + c_vals[1] * r0_lo
                            + c_vals[5] * r1_lo
                            + c_vals[9] * r2_lo
                            + c_vals[13] * r3_lo,
                            p1 * xv_hi
                            + c_vals[1] * r0_hi
                            + c_vals[5] * r1_hi
                            + c_vals[9] * r2_hi
                            + c_vals[13] * r3_hi,
                        )
                        o2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo
                            + c_vals[2] * r0_lo
                            + c_vals[6] * r1_lo
                            + c_vals[10] * r2_lo
                            + c_vals[14] * r3_lo,
                            p2 * xv_hi
                            + c_vals[2] * r0_hi
                            + c_vals[6] * r1_hi
                            + c_vals[10] * r2_hi
                            + c_vals[14] * r3_hi,
                        )
                        o3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo
                            + c_vals[3] * r0_lo
                            + c_vals[7] * r1_lo
                            + c_vals[11] * r2_lo
                            + c_vals[15] * r3_lo,
                            p3 * xv_hi
                            + c_vals[3] * r0_hi
                            + c_vals[7] * r1_hi
                            + c_vals[11] * r2_hi
                            + c_vals[15] * r3_hi,
                        )
                else:
                    for wd in cutlass.range_constexpr(4):
                        o0w[wd] = r0w[wd]
                        o1w[wd] = r1w[wd]
                        o2w[wd] = r2w[wd]
                        o3w[wd] = r3w[wd]
                if const_expr(not self.lagged):
                    _st_global_wb_v4_u32(
                        out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + h_bytes, o1w[0], o1w[1], o1w[2], o1w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(2) * h_bytes,
                        o2w[0],
                        o2w[1],
                        o2w[2],
                        o2w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(3) * h_bytes,
                        o3w[0],
                        o3w[1],
                        o3w[2],
                        o3w[3],
                    )
                else:
                    if const_expr(not self.is_decode):
                        write_out = (not self.pre_only) or (res_base != out_base)
                        if write_out:
                            if const_expr(self.res_cs_store):
                                if out_aligned:
                                    _st_global_cs_v4_u32_aligned(
                                        out_base + row_res_off,
                                        o0w[0],
                                        o0w[1],
                                        o0w[2],
                                        o0w[3],
                                    )
                                    _st_global_cs_v4_u32_aligned(
                                        out_base + row_res_off + h_bytes,
                                        o1w[0],
                                        o1w[1],
                                        o1w[2],
                                        o1w[3],
                                    )
                                    _st_global_cs_v4_u32_aligned(
                                        out_base + row_res_off + Int64(2) * h_bytes,
                                        o2w[0],
                                        o2w[1],
                                        o2w[2],
                                        o2w[3],
                                    )
                                    _st_global_cs_v4_u32_aligned(
                                        out_base + row_res_off + Int64(3) * h_bytes,
                                        o3w[0],
                                        o3w[1],
                                        o3w[2],
                                        o3w[3],
                                    )
                                else:
                                    _st_global_cs_v4_u32(
                                        out_base + row_res_off,
                                        o0w[0],
                                        o0w[1],
                                        o0w[2],
                                        o0w[3],
                                    )
                                    _st_global_cs_v4_u32(
                                        out_base + row_res_off + h_bytes,
                                        o1w[0],
                                        o1w[1],
                                        o1w[2],
                                        o1w[3],
                                    )
                                    _st_global_cs_v4_u32(
                                        out_base + row_res_off + Int64(2) * h_bytes,
                                        o2w[0],
                                        o2w[1],
                                        o2w[2],
                                        o2w[3],
                                    )
                                    _st_global_cs_v4_u32(
                                        out_base + row_res_off + Int64(3) * h_bytes,
                                        o3w[0],
                                        o3w[1],
                                        o3w[2],
                                        o3w[3],
                                    )
                            else:
                                if out_aligned:
                                    _st_global_wb_v4_u32_aligned(
                                        out_base + row_res_off,
                                        o0w[0],
                                        o0w[1],
                                        o0w[2],
                                        o0w[3],
                                    )
                                    _st_global_wb_v4_u32_aligned(
                                        out_base + row_res_off + h_bytes,
                                        o1w[0],
                                        o1w[1],
                                        o1w[2],
                                        o1w[3],
                                    )
                                    _st_global_wb_v4_u32_aligned(
                                        out_base + row_res_off + Int64(2) * h_bytes,
                                        o2w[0],
                                        o2w[1],
                                        o2w[2],
                                        o2w[3],
                                    )
                                    _st_global_wb_v4_u32_aligned(
                                        out_base + row_res_off + Int64(3) * h_bytes,
                                        o3w[0],
                                        o3w[1],
                                        o3w[2],
                                        o3w[3],
                                    )
                                else:
                                    _st_global_wb_v4_u32(
                                        out_base + row_res_off,
                                        o0w[0],
                                        o0w[1],
                                        o0w[2],
                                        o0w[3],
                                    )
                                    _st_global_wb_v4_u32(
                                        out_base + row_res_off + h_bytes,
                                        o1w[0],
                                        o1w[1],
                                        o1w[2],
                                        o1w[3],
                                    )
                                    _st_global_wb_v4_u32(
                                        out_base + row_res_off + Int64(2) * h_bytes,
                                        o2w[0],
                                        o2w[1],
                                        o2w[2],
                                        o2w[3],
                                    )
                                    _st_global_wb_v4_u32(
                                        out_base + row_res_off + Int64(3) * h_bytes,
                                        o3w[0],
                                        o3w[1],
                                        o3w[2],
                                        o3w[3],
                                    )
                    else:
                        _st_global_cs_v4_u32(
                            out_base + row_res_off, o0w[0], o0w[1], o0w[2], o0w[3]
                        )
                        _st_global_cs_v4_u32(
                            out_base + row_res_off + h_bytes,
                            o1w[0],
                            o1w[1],
                            o1w[2],
                            o1w[3],
                        )
                        _st_global_cs_v4_u32(
                            out_base + row_res_off + Int64(2) * h_bytes,
                            o2w[0],
                            o2w[1],
                            o2w[2],
                            o2w[3],
                        )
                        _st_global_cs_v4_u32(
                            out_base + row_res_off + Int64(3) * h_bytes,
                            o3w[0],
                            o3w[1],
                            o3w[2],
                            o3w[3],
                        )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(o0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(o0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(o1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(o1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(o2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(o2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(o3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(o3w[wd] & Uint32(0xFFFF0000))
                    e_lo = r0_lo * r0_lo + r1_lo * r1_lo + r2_lo * r2_lo + r3_lo * r3_lo
                    e_hi = r0_hi * r0_hi + r1_hi * r1_hi + r2_hi * r2_hi + r3_hi * r3_hi
                    if const_expr(self.lagged):
                        sq_r_e[wd * 2] = e_lo
                        sq_r_e[wd * 2 + 1] = e_hi
                        yw[wd] = _pack_bf16_pair(
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_lo, r1_lo, r2_lo, r3_lo
                            ),
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_hi, r1_hi, r2_hi, r3_hi
                            ),
                        )
                        if const_expr(self.fuse_norm):
                            y_lo = u32_as_f32(yw[wd] << Uint32(16))
                            y_hi = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                            sq_y_e[wd * 2] = y_lo * y_lo
                            sq_y_e[wd * 2 + 1] = y_hi * y_hi
                    else:
                        local_sq_r += e_lo + e_hi
                if const_expr(self.lagged):
                    if const_expr(self.safe_aligned_cs):
                        if y_aligned:
                            _st_global_v4_u32_aligned(
                                y_base + row_y_off, yw[0], yw[1], yw[2], yw[3]
                            )
                        else:
                            _st_global_v4_u32_safe(
                                y_base + row_y_off, yw[0], yw[1], yw[2], yw[3]
                            )
                    else:
                        _st_global_v4_u32_safe(
                            y_base + row_y_off, yw[0], yw[1], yw[2], yw[3]
                        )
            else:
                for wd in cutlass.range_constexpr(4):
                    o0w[wd] = Uint32(0)
                    o1w[wd] = Uint32(0)
                    o2w[wd] = Uint32(0)
                    o3w[wd] = Uint32(0)
            if const_expr(self.fast_mma):
                a_row_base = abase + Uint32(
                    stage * Int32(self.tile_m * 256) + localrow * Int32(256)
                )
                off0 = Uint32((qcol ^ (localrow & Int32(7))) << Int32(4))
                off1 = off0 ^ Uint32(64)
                st_shared_v4_u32(a_row_base + off0, o0w[0], o0w[1], o0w[2], o0w[3])
                st_shared_v4_u32(a_row_base + off1, o1w[0], o1w[1], o1w[2], o1w[3])
                st_shared_v4_u32(
                    a_row_base + off0 + Uint32(128), o2w[0], o2w[1], o2w[2], o2w[3]
                )
                st_shared_v4_u32(
                    a_row_base + off1 + Uint32(128), o3w[0], o3w[1], o3w[2], o3w[3]
                )
            else:
                a_row_ptr = abase + Uint32(
                    (
                        stage * Int32(self.tile_m * 136)
                        + localrow * Int32(136)
                        + qcol * Int32(8)
                    )
                    * Int32(2)
                )
                st_shared_v4_u32(a_row_ptr, o0w[0], o0w[1], o0w[2], o0w[3])
                st_shared_v4_u32(a_row_ptr + Uint32(64), o1w[0], o1w[1], o1w[2], o1w[3])
                st_shared_v4_u32(
                    a_row_ptr + Uint32(128), o2w[0], o2w[1], o2w[2], o2w[3]
                )
                st_shared_v4_u32(
                    a_row_ptr + Uint32(192), o3w[0], o3w[1], o3w[2], o3w[3]
                )
            if const_expr(self.lagged):
                # Match 32-lane _warp_allreduce_sum butterfly order (1 -> 2 -> 4 -> 8 -> 16)
                # for 0-ULP parity with ReadOnlyFnPartial in split-lagged mode.
                r03 = (sq_r_e[0] + sq_r_e[1]) + (sq_r_e[2] + sq_r_e[3])
                r47 = (sq_r_e[4] + sq_r_e[5]) + (sq_r_e[6] + sq_r_e[7])
                stats[0] += _warp_quad_allreduce_sum(r03 + r47)
                if const_expr(self.fuse_norm):
                    y03 = (sq_y_e[0] + sq_y_e[1]) + (sq_y_e[2] + sq_y_e[3])
                    y47 = (sq_y_e[4] + sq_y_e[5]) + (sq_y_e[6] + sq_y_e[7])
                    stats[1] += _warp_quad_allreduce_sum(y03 + y47)
            else:
                stats[0] += _warp_quad_allreduce_sum(local_sq_r)
                if const_expr(self.fuse_norm):
                    stats[1] += _warp_quad_allreduce_sum(local_sq_y)

    @cute.jit
    def issue_pass_g4(
        self,
        p: int,
        x_base: Int64,
        res_base: Int64,
        res_aligned: cutlass.Boolean,
        x_aligned: cutlass.Boolean,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        row_pair = Int32(p * self.num_warps) + warp
        if row_pair < Int32(self.tile_m // 2):
            qrow, qcol = lane // 16, lane % 16
            localrow = row_pair * Int32(2) + qrow
            row = tile * Int32(self.tile_m) + localrow
            if row < tokens:
                h_bytes = Int64(self.hidden * 2)
                h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                if const_expr(self.safe_aligned_cs):
                    if res_aligned:
                        v0 = _ld_global_cs_v4_b32_aligned_eb(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + h_bytes
                        )
                        v2 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                    else:
                        v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                        v2 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                else:
                    v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                    v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                    v2 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(2) * h_bytes
                    )
                    v3 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(3) * h_bytes
                    )
                    for wd in cutlass.range_constexpr(4):
                        r0w[wd] = v0[wd]
                        r1w[wd] = v1[wd]
                        r2w[wd] = v2[wd]
                        r3w[wd] = v3[wd]
                if const_expr(not self.pre_only):
                    row_y_off = Int64(row) * h_bytes + h8_bytes
                    if const_expr(self.safe_aligned_cs):
                        if x_aligned:
                            vx = _ld_global_cs_v4_b32_aligned_eb(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                        else:
                            vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                    else:
                        vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = vx[wd]

    @cute.jit
    def finish_pass_g4(
        self,
        p: int,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        res_base: Int64,
        out_base: Int64,
        y_base: Int64,
        out_aligned: cutlass.Boolean,
        y_aligned: cutlass.Boolean,
        abase: Uint32,
        post: cute.Tensor,
        comb: cute.Tensor,
        incoming: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        row_pair = Int32(p * self.num_warps) + warp
        sg_add = Float32(0)
        sy_add = Float32(0)
        if row_pair < Int32(self.tile_m // 2):
            qrow, qcol = lane // 16, lane % 16
            hbase_lane = qrow * Int32(16)
            sub_s = qcol >> Int32(2)
            sub_q = qcol & Int32(3)
            localrow = row_pair * Int32(2) + qrow
            row = tile * Int32(self.tile_m) + localrow
            in_bounds = row < tokens
            h_bytes = Int64(self.hidden * 2)
            h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
            yw0, yw1, yw2, yw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_sq_r = Float32(0)
            local_sq_y = Float32(0)
            if in_bounds:
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                row_y_off = Int64(row) * h_bytes + h8_bytes
                half_mask = Uint32(0xFFFF) << Uint32(hbase_lane)
                if const_expr(not self.pre_only):
                    # All 16 lanes in each half-warp share the same row and in_bounds,
                    # so a half-warp mask keeps shfl.sync convergent on odd token counts
                    # without extending p/c register lifetimes past the branch.
                    p_lane = Float32(post[row, qcol]) if qcol < Int32(4) else Float32(0)
                    c_lane = Float32(comb[row, qcol >> Int32(2), qcol & Int32(3)])
                    p0 = Float32(
                        cute.arch.shuffle_sync(p_lane, hbase_lane, mask=half_mask)
                    )
                    p1 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, hbase_lane + Int32(1), mask=half_mask
                        )
                    )
                    p2 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, hbase_lane + Int32(2), mask=half_mask
                        )
                    )
                    p3 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, hbase_lane + Int32(3), mask=half_mask
                        )
                    )
                    c0 = Float32(
                        cute.arch.shuffle_sync(c_lane, hbase_lane, mask=half_mask)
                    )
                    c1 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(1), mask=half_mask
                        )
                    )
                    c2 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(2), mask=half_mask
                        )
                    )
                    c3 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(3), mask=half_mask
                        )
                    )
                    c4 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(4), mask=half_mask
                        )
                    )
                    c5 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(5), mask=half_mask
                        )
                    )
                    c6 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(6), mask=half_mask
                        )
                    )
                    c7 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(7), mask=half_mask
                        )
                    )
                    c8 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(8), mask=half_mask
                        )
                    )
                    c9 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(9), mask=half_mask
                        )
                    )
                    c10 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(10), mask=half_mask
                        )
                    )
                    c11 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(11), mask=half_mask
                        )
                    )
                    c12 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(12), mask=half_mask
                        )
                    )
                    c13 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(13), mask=half_mask
                        )
                    )
                    c14 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(14), mask=half_mask
                        )
                    )
                    c15 = Float32(
                        cute.arch.shuffle_sync(
                            c_lane, hbase_lane + Int32(15), mask=half_mask
                        )
                    )
                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        r0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo
                            + c0 * r0_lo
                            + c4 * r1_lo
                            + c8 * r2_lo
                            + c12 * r3_lo,
                            p0 * xv_hi
                            + c0 * r0_hi
                            + c4 * r1_hi
                            + c8 * r2_hi
                            + c12 * r3_hi,
                        )
                        r1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo
                            + c1 * r0_lo
                            + c5 * r1_lo
                            + c9 * r2_lo
                            + c13 * r3_lo,
                            p1 * xv_hi
                            + c1 * r0_hi
                            + c5 * r1_hi
                            + c9 * r2_hi
                            + c13 * r3_hi,
                        )
                        r2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo
                            + c2 * r0_lo
                            + c6 * r1_lo
                            + c10 * r2_lo
                            + c14 * r3_lo,
                            p2 * xv_hi
                            + c2 * r0_hi
                            + c6 * r1_hi
                            + c10 * r2_hi
                            + c14 * r3_hi,
                        )
                        r3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo
                            + c3 * r0_lo
                            + c7 * r1_lo
                            + c11 * r2_lo
                            + c15 * r3_lo,
                            p3 * xv_hi
                            + c3 * r0_hi
                            + c7 * r1_hi
                            + c11 * r2_hi
                            + c15 * r3_hi,
                        )
                if const_expr(not self.lagged):
                    _st_global_wb_v4_u32(
                        out_base + row_res_off, r0w[0], r0w[1], r0w[2], r0w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + h_bytes,
                        r1w[0],
                        r1w[1],
                        r1w[2],
                        r1w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(2) * h_bytes,
                        r2w[0],
                        r2w[1],
                        r2w[2],
                        r2w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(3) * h_bytes,
                        r3w[0],
                        r3w[1],
                        r3w[2],
                        r3w[3],
                    )
                else:
                    write_out = (not self.pre_only) or (res_base != out_base)
                    if write_out:
                        if const_expr(self.res_cs_store):
                            if out_aligned:
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                            else:
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                        else:
                            if out_aligned:
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                            else:
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                inc0, inc1, inc2, inc3 = Float32(0), Float32(0), Float32(0), Float32(0)
                if const_expr(self.lagged):
                    inc_lane = (
                        Float32(incoming[row, qcol]) if qcol < Int32(4) else Float32(0)
                    )
                    inc0 = Float32(
                        cute.arch.shuffle_sync(inc_lane, hbase_lane, mask=half_mask)
                    )
                    inc1 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, hbase_lane + Int32(1), mask=half_mask
                        )
                    )
                    inc2 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, hbase_lane + Int32(2), mask=half_mask
                        )
                    )
                    inc3 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, hbase_lane + Int32(3), mask=half_mask
                        )
                    )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                    e_lo = r0_lo * r0_lo + r1_lo * r1_lo + r2_lo * r2_lo + r3_lo * r3_lo
                    e_hi = r0_hi * r0_hi + r1_hi * r1_hi + r2_hi * r2_hi + r3_hi * r3_hi
                    local_sq_r += e_lo + e_hi
                    if const_expr(self.lagged):
                        y_word = _pack_bf16_pair(
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_lo, r1_lo, r2_lo, r3_lo
                            ),
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_hi, r1_hi, r2_hi, r3_hi
                            ),
                        )
                        if const_expr(wd == 0):
                            yw0 = y_word
                        elif const_expr(wd == 1):
                            yw1 = y_word
                        elif const_expr(wd == 2):
                            yw2 = y_word
                        else:
                            yw3 = y_word
                        if const_expr(self.fuse_norm):
                            y_lo = u32_as_f32(y_word << Uint32(16))
                            y_hi = u32_as_f32(y_word & Uint32(0xFFFF0000))
                            local_sq_y += y_lo * y_lo + y_hi * y_hi
                if const_expr(self.lagged):
                    if const_expr(self.safe_aligned_cs):
                        if y_aligned:
                            _st_global_v4_u32_aligned(
                                y_base + row_y_off, yw0, yw1, yw2, yw3
                            )
                        else:
                            _st_global_v4_u32_safe(
                                y_base + row_y_off, yw0, yw1, yw2, yw3
                            )
                    else:
                        _st_global_v4_u32_safe(y_base + row_y_off, yw0, yw1, yw2, yw3)
            else:
                for wd in cutlass.range_constexpr(4):
                    r0w[wd] = Uint32(0)
                    r1w[wd] = Uint32(0)
                    r2w[wd] = Uint32(0)
                    r3w[wd] = Uint32(0)
            if const_expr(self.fast_mma):
                phys_s = (
                    (sub_s + Int32(3)) & Int32(3)
                    if const_expr(self.dbuf_b and self.g_steps == 4)
                    else sub_s
                )
                a_row_base = abase + Uint32(
                    phys_s * Int32(self.tile_m * 256) + localrow * Int32(256)
                )
                off0 = Uint32((sub_q ^ (localrow & Int32(7))) << Int32(4))
                off1 = off0 ^ Uint32(64)
                st_shared_v4_u32(a_row_base + off0, r0w[0], r0w[1], r0w[2], r0w[3])
                st_shared_v4_u32(a_row_base + off1, r1w[0], r1w[1], r1w[2], r1w[3])
                st_shared_v4_u32(
                    a_row_base + off0 + Uint32(128), r2w[0], r2w[1], r2w[2], r2w[3]
                )
                st_shared_v4_u32(
                    a_row_base + off1 + Uint32(128), r3w[0], r3w[1], r3w[2], r3w[3]
                )
            else:
                a_row_ptr = abase + Uint32(
                    (
                        sub_s * Int32(self.tile_m * 136)
                        + localrow * Int32(136)
                        + sub_q * Int32(8)
                    )
                    * Int32(2)
                )
                st_shared_v4_u32(a_row_ptr, r0w[0], r0w[1], r0w[2], r0w[3])
                st_shared_v4_u32(a_row_ptr + Uint32(64), r1w[0], r1w[1], r1w[2], r1w[3])
                st_shared_v4_u32(
                    a_row_ptr + Uint32(128), r2w[0], r2w[1], r2w[2], r2w[3]
                )
                st_shared_v4_u32(
                    a_row_ptr + Uint32(192), r3w[0], r3w[1], r3w[2], r3w[3]
                )
            sg_add = _warp_half_allreduce_sum(local_sq_r)
            if const_expr(self.lagged and self.fuse_norm):
                sy_add = _warp_half_allreduce_sum(local_sq_y)
        return sg_add, sy_add

    @cute.jit
    def issue_pass_g2(
        self,
        p: int,
        x_base: Int64,
        res_base: Int64,
        res_aligned: cutlass.Boolean,
        x_aligned: cutlass.Boolean,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        qrow, qcol = lane // 8, lane % 8
        localrow = Int32(p * self.num_warps * 4) + warp * Int32(4) + qrow
        if localrow < Int32(self.tile_m):
            row = tile * Int32(self.tile_m) + localrow
            if row < tokens:
                h_bytes = Int64(self.hidden * 2)
                h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                if const_expr(self.safe_aligned_cs):
                    if res_aligned:
                        v0 = _ld_global_cs_v4_b32_aligned_eb(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + h_bytes
                        )
                        v2 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_b32_aligned_eb(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                    else:
                        v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                        v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                        v2 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(2) * h_bytes
                        )
                        v3 = _ld_global_cs_v4_u32(
                            res_base + row_res_off + Int64(3) * h_bytes
                        )
                        for wd in cutlass.range_constexpr(4):
                            r0w[wd] = v0[wd]
                            r1w[wd] = v1[wd]
                            r2w[wd] = v2[wd]
                            r3w[wd] = v3[wd]
                else:
                    v0 = _ld_global_cs_v4_u32(res_base + row_res_off)
                    v1 = _ld_global_cs_v4_u32(res_base + row_res_off + h_bytes)
                    v2 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(2) * h_bytes
                    )
                    v3 = _ld_global_cs_v4_u32(
                        res_base + row_res_off + Int64(3) * h_bytes
                    )
                    for wd in cutlass.range_constexpr(4):
                        r0w[wd] = v0[wd]
                        r1w[wd] = v1[wd]
                        r2w[wd] = v2[wd]
                        r3w[wd] = v3[wd]
                if const_expr(not self.pre_only):
                    row_y_off = Int64(row) * h_bytes + h8_bytes
                    if const_expr(self.safe_aligned_cs):
                        if x_aligned:
                            vx = _ld_global_cs_v4_b32_aligned_eb(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                        else:
                            vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                            for wd in cutlass.range_constexpr(4):
                                xw[wd] = vx[wd]
                    else:
                        vx = _ld_global_cs_v4_u32(x_base + row_y_off)
                        for wd in cutlass.range_constexpr(4):
                            xw[wd] = vx[wd]

    @cute.jit
    def finish_pass_g2(
        self,
        p: int,
        r0w: cute.Tensor,
        r1w: cute.Tensor,
        r2w: cute.Tensor,
        r3w: cute.Tensor,
        xw: cute.Tensor,
        res_base: Int64,
        out_base: Int64,
        y_base: Int64,
        out_aligned: cutlass.Boolean,
        y_aligned: cutlass.Boolean,
        abase: Uint32,
        post: cute.Tensor,
        comb: cute.Tensor,
        incoming: cute.Tensor,
        tile: Int32,
        ms_hbase: Int32,
        tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        qrow, qcol = lane // 8, lane % 8
        localrow = Int32(p * self.num_warps * 4) + warp * Int32(4) + qrow
        sg_add = Float32(0)
        sy_add = Float32(0)
        if localrow < Int32(self.tile_m):
            obase_lane = qrow * Int32(8)
            sub_s = qcol >> Int32(2)
            sub_q = qcol & Int32(3)
            row = tile * Int32(self.tile_m) + localrow
            in_bounds = row < tokens
            h_bytes = Int64(self.hidden * 2)
            h8_bytes = Int64(ms_hbase + qcol * Int32(8)) * Int64(2)
            yw0, yw1, yw2, yw3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
            local_sq_r = Float32(0)
            local_sq_y = Float32(0)
            if in_bounds:
                row_res_off = Int64(row) * Int64(4) * h_bytes + h8_bytes
                row_y_off = Int64(row) * h_bytes + h8_bytes
                oct_mask = Uint32(0xFF) << Uint32(obase_lane)
                if const_expr(not self.pre_only):
                    # All 8 lanes in each octant share the same row and in_bounds,
                    # so an 8-lane mask keeps shfl.sync convergent on odd token counts.
                    p_lane = Float32(post[row, qcol]) if qcol < Int32(4) else Float32(0)
                    c_lo_lane = Float32(comb[row, qcol >> Int32(2), qcol & Int32(3)])
                    c_hi_lane = Float32(
                        comb[row, (qcol >> Int32(2)) + Int32(2), qcol & Int32(3)]
                    )
                    p0 = Float32(
                        cute.arch.shuffle_sync(p_lane, obase_lane, mask=oct_mask)
                    )
                    p1 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, obase_lane + Int32(1), mask=oct_mask
                        )
                    )
                    p2 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, obase_lane + Int32(2), mask=oct_mask
                        )
                    )
                    p3 = Float32(
                        cute.arch.shuffle_sync(
                            p_lane, obase_lane + Int32(3), mask=oct_mask
                        )
                    )
                    c0 = Float32(
                        cute.arch.shuffle_sync(c_lo_lane, obase_lane, mask=oct_mask)
                    )
                    c1 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(1), mask=oct_mask
                        )
                    )
                    c2 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(2), mask=oct_mask
                        )
                    )
                    c3 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(3), mask=oct_mask
                        )
                    )
                    c4 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(4), mask=oct_mask
                        )
                    )
                    c5 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(5), mask=oct_mask
                        )
                    )
                    c6 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(6), mask=oct_mask
                        )
                    )
                    c7 = Float32(
                        cute.arch.shuffle_sync(
                            c_lo_lane, obase_lane + Int32(7), mask=oct_mask
                        )
                    )
                    c8 = Float32(
                        cute.arch.shuffle_sync(c_hi_lane, obase_lane, mask=oct_mask)
                    )
                    c9 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(1), mask=oct_mask
                        )
                    )
                    c10 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(2), mask=oct_mask
                        )
                    )
                    c11 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(3), mask=oct_mask
                        )
                    )
                    c12 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(4), mask=oct_mask
                        )
                    )
                    c13 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(5), mask=oct_mask
                        )
                    )
                    c14 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(6), mask=oct_mask
                        )
                    )
                    c15 = Float32(
                        cute.arch.shuffle_sync(
                            c_hi_lane, obase_lane + Int32(7), mask=oct_mask
                        )
                    )
                    for wd in cutlass.range_constexpr(4):
                        xv_lo = u32_as_f32(xw[wd] << Uint32(16))
                        xv_hi = u32_as_f32(xw[wd] & Uint32(0xFFFF0000))
                        r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                        r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                        r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                        r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                        r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                        r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                        r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                        r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                        r0w[wd] = _pack_bf16_pair(
                            p0 * xv_lo
                            + c0 * r0_lo
                            + c4 * r1_lo
                            + c8 * r2_lo
                            + c12 * r3_lo,
                            p0 * xv_hi
                            + c0 * r0_hi
                            + c4 * r1_hi
                            + c8 * r2_hi
                            + c12 * r3_hi,
                        )
                        r1w[wd] = _pack_bf16_pair(
                            p1 * xv_lo
                            + c1 * r0_lo
                            + c5 * r1_lo
                            + c9 * r2_lo
                            + c13 * r3_lo,
                            p1 * xv_hi
                            + c1 * r0_hi
                            + c5 * r1_hi
                            + c9 * r2_hi
                            + c13 * r3_hi,
                        )
                        r2w[wd] = _pack_bf16_pair(
                            p2 * xv_lo
                            + c2 * r0_lo
                            + c6 * r1_lo
                            + c10 * r2_lo
                            + c14 * r3_lo,
                            p2 * xv_hi
                            + c2 * r0_hi
                            + c6 * r1_hi
                            + c10 * r2_hi
                            + c14 * r3_hi,
                        )
                        r3w[wd] = _pack_bf16_pair(
                            p3 * xv_lo
                            + c3 * r0_lo
                            + c7 * r1_lo
                            + c11 * r2_lo
                            + c15 * r3_lo,
                            p3 * xv_hi
                            + c3 * r0_hi
                            + c7 * r1_hi
                            + c11 * r2_hi
                            + c15 * r3_hi,
                        )
                if const_expr(not self.lagged):
                    _st_global_wb_v4_u32(
                        out_base + row_res_off, r0w[0], r0w[1], r0w[2], r0w[3]
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + h_bytes,
                        r1w[0],
                        r1w[1],
                        r1w[2],
                        r1w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(2) * h_bytes,
                        r2w[0],
                        r2w[1],
                        r2w[2],
                        r2w[3],
                    )
                    _st_global_wb_v4_u32(
                        out_base + row_res_off + Int64(3) * h_bytes,
                        r3w[0],
                        r3w[1],
                        r3w[2],
                        r3w[3],
                    )
                else:
                    write_out = (not self.pre_only) or (res_base != out_base)
                    if write_out:
                        if const_expr(self.res_cs_store):
                            if out_aligned:
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_cs_v4_u32_aligned(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                            else:
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_cs_v4_u32(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                        else:
                            if out_aligned:
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_wb_v4_u32_aligned(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                            else:
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off,
                                    r0w[0],
                                    r0w[1],
                                    r0w[2],
                                    r0w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + h_bytes,
                                    r1w[0],
                                    r1w[1],
                                    r1w[2],
                                    r1w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + Int64(2) * h_bytes,
                                    r2w[0],
                                    r2w[1],
                                    r2w[2],
                                    r2w[3],
                                )
                                _st_global_wb_v4_u32(
                                    out_base + row_res_off + Int64(3) * h_bytes,
                                    r3w[0],
                                    r3w[1],
                                    r3w[2],
                                    r3w[3],
                                )
                inc0, inc1, inc2, inc3 = Float32(0), Float32(0), Float32(0), Float32(0)
                if const_expr(self.lagged):
                    inc_lane = (
                        Float32(incoming[row, qcol]) if qcol < Int32(4) else Float32(0)
                    )
                    inc0 = Float32(
                        cute.arch.shuffle_sync(inc_lane, obase_lane, mask=oct_mask)
                    )
                    inc1 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, obase_lane + Int32(1), mask=oct_mask
                        )
                    )
                    inc2 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, obase_lane + Int32(2), mask=oct_mask
                        )
                    )
                    inc3 = Float32(
                        cute.arch.shuffle_sync(
                            inc_lane, obase_lane + Int32(3), mask=oct_mask
                        )
                    )
                for wd in cutlass.range_constexpr(4):
                    r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                    r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                    r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                    r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                    r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                    r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                    r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                    r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                    e_lo = r0_lo * r0_lo + r1_lo * r1_lo + r2_lo * r2_lo + r3_lo * r3_lo
                    e_hi = r0_hi * r0_hi + r1_hi * r1_hi + r2_hi * r2_hi + r3_hi * r3_hi
                    local_sq_r += e_lo + e_hi
                    if const_expr(self.lagged):
                        y_word = _pack_bf16_pair(
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_lo, r1_lo, r2_lo, r3_lo
                            ),
                            _contract_four(
                                inc0, inc1, inc2, inc3, r0_hi, r1_hi, r2_hi, r3_hi
                            ),
                        )
                        if const_expr(wd == 0):
                            yw0 = y_word
                        elif const_expr(wd == 1):
                            yw1 = y_word
                        elif const_expr(wd == 2):
                            yw2 = y_word
                        else:
                            yw3 = y_word
                        if const_expr(self.fuse_norm):
                            y_lo = u32_as_f32(y_word << Uint32(16))
                            y_hi = u32_as_f32(y_word & Uint32(0xFFFF0000))
                            local_sq_y += y_lo * y_lo + y_hi * y_hi
                if const_expr(self.lagged):
                    if const_expr(self.safe_aligned_cs):
                        if y_aligned:
                            _st_global_v4_u32_aligned(
                                y_base + row_y_off, yw0, yw1, yw2, yw3
                            )
                        else:
                            _st_global_v4_u32_safe(
                                y_base + row_y_off, yw0, yw1, yw2, yw3
                            )
                    else:
                        _st_global_v4_u32_safe(y_base + row_y_off, yw0, yw1, yw2, yw3)
            else:
                for wd in cutlass.range_constexpr(4):
                    r0w[wd] = Uint32(0)
                    r1w[wd] = Uint32(0)
                    r2w[wd] = Uint32(0)
                    r3w[wd] = Uint32(0)
            if const_expr(self.fast_mma):
                phys_s = (
                    (sub_s + Int32(3)) & Int32(3)
                    if const_expr(self.dbuf_b and self.g_steps == 4)
                    else sub_s
                )
                a_row_base = abase + Uint32(
                    phys_s * Int32(self.tile_m * 256) + localrow * Int32(256)
                )
                off0 = Uint32((sub_q ^ (localrow & Int32(7))) << Int32(4))
                off1 = off0 ^ Uint32(64)
                st_shared_v4_u32(a_row_base + off0, r0w[0], r0w[1], r0w[2], r0w[3])
                st_shared_v4_u32(a_row_base + off1, r1w[0], r1w[1], r1w[2], r1w[3])
                st_shared_v4_u32(
                    a_row_base + off0 + Uint32(128), r2w[0], r2w[1], r2w[2], r2w[3]
                )
                st_shared_v4_u32(
                    a_row_base + off1 + Uint32(128), r3w[0], r3w[1], r3w[2], r3w[3]
                )
            else:
                a_row_ptr = abase + Uint32(
                    (
                        sub_s * Int32(self.tile_m * 136)
                        + localrow * Int32(136)
                        + sub_q * Int32(8)
                    )
                    * Int32(2)
                )
                st_shared_v4_u32(a_row_ptr, r0w[0], r0w[1], r0w[2], r0w[3])
                st_shared_v4_u32(a_row_ptr + Uint32(64), r1w[0], r1w[1], r1w[2], r1w[3])
                st_shared_v4_u32(
                    a_row_ptr + Uint32(128), r2w[0], r2w[1], r2w[2], r2w[3]
                )
                st_shared_v4_u32(
                    a_row_ptr + Uint32(192), r3w[0], r3w[1], r3w[2], r3w[3]
                )
            sg_add = _warp_oct_allreduce_sum(local_sq_r)
            if const_expr(self.lagged and self.fuse_norm):
                sy_add = _warp_oct_allreduce_sum(local_sq_y)
        return sg_add, sy_add

    @cute.jit
    def run_mma(
        self,
        a: cute.Tensor,
        b: cute.Tensor,
        total: cute.Tensor,
        hi: cute.Tensor,
        lo: cute.Tensor,
        a_stage: Int32,
        b_stage: Int32,
        warp: Int32,
        sub: Int32,
        row0: Int32,
        row1: Int32,
        mix: Int32,
    ):
        if warp < self.tile_m // 16 * 3:
            for kk in cutlass.range_constexpr(16):
                k0, k1 = kk * 8 + sub, kk * 8 + sub + 4
                a0, a1 = (
                    f32_to_raw_bits(Float32(a[a_stage, row0, k0])),
                    f32_to_raw_bits(Float32(a[a_stage, row1, k0])),
                )
                a2, a3 = (
                    f32_to_raw_bits(Float32(a[a_stage, row0, k1])),
                    f32_to_raw_bits(Float32(a[a_stage, row1, k1])),
                )
                b0, b1 = (
                    Float32(b[b_stage, mix, k0]),
                    Float32(b[b_stage, mix, k1]),
                )
                h0, h1 = f32_to_tf32_bits(b0), f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0), Float32(0)

    @cute.jit
    def run_mma_fast(
        self,
        total: cute.Tensor,
        hi: cute.Tensor,
        lo: cute.Tensor,
        a_stage: Int32,
        warp: Int32,
        a_off_0: Int32,
        a_off_1: Int32,
        a_off_2: Int32,
        a_off_3: Int32,
        b_addr_0: Int32,
        b_addr_1: Int32,
        b_addr_2: Int32,
        b_addr_3: Int32,
        b_stage_off: int = 0,
    ):
        """Fast compensated TF32 inner loop: 8 A LDSM + 16 B LDSM + 16 fused hi/lo HMMAs."""
        if warp < self.tile_m // 16 * 3:
            a_stage_off = a_stage * Int32(self.tile_m * 256)
            for k2 in cutlass.range_constexpr(8):
                a_base = (
                    a_off_0
                    if const_expr((k2 & 3) == 0)
                    else (
                        a_off_1
                        if const_expr((k2 & 3) == 1)
                        else (a_off_2 if const_expr((k2 & 3) == 2) else a_off_3)
                    )
                )
                p0, p1, p2, p3 = ldmatrix_m8n8x4_b16(
                    a_base + a_stage_off + Int32((k2 >> 2) * 128)
                )

                # Even kk = 2 * k2
                kk0 = k2 * 2
                b_base_0 = (
                    b_addr_0
                    if const_expr((kk0 & 3) == 0)
                    else (
                        b_addr_1
                        if const_expr((kk0 & 3) == 1)
                        else (b_addr_2 if const_expr((kk0 & 3) == 2) else b_addr_3)
                    )
                )
                h0, h1, l0, l1 = ldmatrix_m8n8x4_b16(
                    b_base_0 + Int32((kk0 >> 2) * 128 + b_stage_off)
                )
                a0 = p0 << Uint32(16)
                a1 = p1 << Uint32(16)
                a2 = p0 & Uint32(0xFFFF0000)
                a3 = p1 & Uint32(0xFFFF0000)
                (
                    d0,
                    d1,
                    d2,
                    d3,
                    r0,
                    r1,
                    r2,
                    r3,
                ) = _tf32_mma_m16n8k8_hi_lo_f32(
                    hi[0],
                    hi[1],
                    hi[2],
                    hi[3],
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    h0,
                    h1,
                    l0,
                    l1,
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = r0, r1, r2, r3

                # Odd kk = 2 * k2 + 1
                kk1 = kk0 + 1
                b_base_1 = (
                    b_addr_0
                    if const_expr((kk1 & 3) == 0)
                    else (
                        b_addr_1
                        if const_expr((kk1 & 3) == 1)
                        else (b_addr_2 if const_expr((kk1 & 3) == 2) else b_addr_3)
                    )
                )
                h0, h1, l0, l1 = ldmatrix_m8n8x4_b16(
                    b_base_1 + Int32((kk1 >> 2) * 128 + b_stage_off)
                )
                a0 = p2 << Uint32(16)
                a1 = p3 << Uint32(16)
                a2 = p2 & Uint32(0xFFFF0000)
                a3 = p3 & Uint32(0xFFFF0000)
                (
                    d0,
                    d1,
                    d2,
                    d3,
                    r0,
                    r1,
                    r2,
                    r3,
                ) = _tf32_mma_m16n8k8_hi_lo_f32(
                    hi[0],
                    hi[1],
                    hi[2],
                    hi[3],
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    h0,
                    h1,
                    l0,
                    l1,
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = r0, r1, r2, r3

                if const_expr(k2 % 2 == 1):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0), Float32(0)

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane, warp = tid % 32, tid // 32
        smem = utils.SmemAllocator()
        if const_expr(self.dbuf_b):
            smem_buf = smem.allocate_tensor(
                cutlass.Uint8,
                cute.make_layout((self.shared_bytes,), stride=(1,)),
                128,
            )
            bbase = shared_ptr_to_u32(smem_buf.iterator)
            abase = bbase + Uint32(self.a_smem_offset)
            a = smem_buf
            b = smem_buf
        elif const_expr(self.fast_mma):
            a = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout(
                    (self.a_stages, self.tile_m, 128),
                    stride=(self.tile_m * 128, 128, 1),
                ),
                128,
            )
            b = smem.allocate_tensor(
                Uint32,
                cute.make_layout(
                    (2, 24, 128),
                    stride=(24 * 128, 128, 1),
                ),
                128,
            )
            abase = shared_ptr_to_u32(a.iterator)
            bbase = shared_ptr_to_u32(b.iterator)
        else:
            a = smem.allocate_tensor(
                cutlass.BFloat16,
                cute.make_layout(
                    (self.a_stages, self.tile_m, 128),
                    stride=(self.tile_m * 136, 136, 1),
                ),
                16,
            )
            b = smem.allocate_tensor(
                Float32,
                cute.make_layout(
                    (self.num_stages, 24, 128),
                    stride=(24 * 132, 132, 1),
                ),
                16,
            )
            abase = shared_ptr_to_u32(a.iterator)
            bbase = shared_ptr_to_u32(b.iterator)
        fn_base = get_ptr_as_int64(fn, Int64(0))
        fn_aligned = (fn_base & Int64(15)) == Int64(0)
        x_base = get_ptr_as_int64(x, Int64(0))
        res_base = get_ptr_as_int64(residual, Int64(0))
        out_base = get_ptr_as_int64(out, Int64(0))
        y_base = get_ptr_as_int64(y, Int64(0))
        res_aligned = (res_base & Int64(15)) == Int64(0)
        x_aligned = (x_base & Int64(15)) == Int64(0)
        out_aligned = (out_base & Int64(15)) == Int64(0)
        y_aligned = (y_base & Int64(15)) == Int64(0)

        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        group, sub = lane // 4, lane % 4
        row0, row1 = (warp // 3) * 16 + group, (warp // 3) * 16 + group + 8
        mix = (warp % 3) * 8 + group
        if const_expr(self.non_uniform_splits):
            is_extra = split < Int32(self.units_per_split_rem)
            num_units = Int32(self.units_per_split_base) + (
                Int32(1) if is_extra else Int32(0)
            )
            start_unit = (
                split * Int32(self.units_per_split_base + 1)
                if is_extra
                else split * Int32(self.units_per_split_base)
                + Int32(self.units_per_split_rem)
            )
            split_hbase = start_unit * Int32(self.g_steps * 32)
        else:
            num_units = Int32(self.steps_per_split // self.g_steps)
            split_hbase = split * Int32(self.steps_per_split * 32)
        a_off_0 = Int32(0)
        a_off_1 = Int32(0)
        a_off_2 = Int32(0)
        a_off_3 = Int32(0)
        b_addr_0 = Int32(0)
        b_addr_1 = Int32(0)
        b_addr_2 = Int32(0)
        b_addr_3 = Int32(0)
        b_pref = None
        if const_expr(self.fast_mma):
            am = lane >> Int32(3)
            ar = lane & Int32(7)
            a_row = (warp // Int32(3)) * Int32(16) + ((am & Int32(1)) << Int32(3)) + ar
            a_row_base = Int32(abase) + (a_row << Int32(8))
            am_hi = am >> Int32(1)
            a_off_0 = a_row_base + (((Int32(0) + am_hi) ^ ar) << Int32(4))
            a_off_1 = a_row_base + (((Int32(2) + am_hi) ^ ar) << Int32(4))
            a_off_2 = a_row_base + (((Int32(4) + am_hi) ^ ar) << Int32(4))
            a_off_3 = a_row_base + (((Int32(6) + am_hi) ^ ar) << Int32(4))
            b_plane = am >> Int32(1)
            b_parity = am & Int32(1)
            b_n = (warp % Int32(3)) * Int32(8) + ar
            b_row_base = Int32(bbase) + b_plane * Int32(12288) + (b_n << Int32(9))
            b_addr_0 = b_row_base + (((Int32(0) + b_parity) ^ ar) << Int32(4))
            b_addr_1 = b_row_base + (((Int32(2) + b_parity) ^ ar) << Int32(4))
            b_addr_2 = b_row_base + (((Int32(4) + b_parity) ^ ar) << Int32(4))
            b_addr_3 = b_row_base + (((Int32(6) + b_parity) ^ ar) << Int32(4))
            b_pref = cute.make_rmem_tensor((self.b_k8_iters, 8), Float32)

        if const_expr(self.g_steps == 4):
            g4_passes = (self.tile_m // 2 + self.num_warps - 1) // self.num_warps
            sg0, sg1, sg2 = Float32(0.0), Float32(0.0), Float32(0.0)
            sy0, sy1, sy2 = Float32(0.0), Float32(0.0), Float32(0.0)
            r0a = cute.make_rmem_tensor((4,), Uint32)
            r1a = cute.make_rmem_tensor((4,), Uint32)
            r2a = cute.make_rmem_tensor((4,), Uint32)
            r3a = cute.make_rmem_tensor((4,), Uint32)
            xa = cute.make_rmem_tensor((4,), Uint32)
            num_macro = num_units
            # Prologue: pre-issue b[0] and pass 0 for macro 0.
            if const_expr(self.fast_mma):
                self.issue_load_b_fast(fn_base, fn_aligned, b_pref, split_hbase)
                if const_expr(self.dbuf_b):
                    self.split_store_b_fast(b_pref, bbase)
            else:
                self.load_b(fn_base, fn_aligned, bbase, split_hbase, Int32(0))
            self.issue_pass_g4(
                0,
                x_base,
                res_base,
                res_aligned,
                x_aligned,
                r0a,
                r1a,
                r2a,
                r3a,
                xa,
                tile,
                split_hbase,
                tokens,
            )
            for macro in cutlass.range(num_macro):
                ms_hbase = split_hbase + macro * Int32(128)
                r0b = cute.make_rmem_tensor((4,), Uint32)
                r1b = cute.make_rmem_tensor((4,), Uint32)
                r2b = cute.make_rmem_tensor((4,), Uint32)
                r3b = cute.make_rmem_tensor((4,), Uint32)
                xb = cute.make_rmem_tensor((4,), Uint32)
                self.issue_pass_g4(
                    1,
                    x_base,
                    res_base,
                    res_aligned,
                    x_aligned,
                    r0b,
                    r1b,
                    r2b,
                    r3b,
                    xb,
                    tile,
                    ms_hbase,
                    tokens,
                )
                if const_expr(self.safe_aligned_cs):
                    cute.arch.sync_warp()
                sg_a, sy_a = self.finish_pass_g4(
                    0,
                    r0a,
                    r1a,
                    r2a,
                    r3a,
                    xa,
                    res_base,
                    out_base,
                    y_base,
                    out_aligned,
                    y_aligned,
                    abase,
                    post,
                    comb,
                    incoming,
                    tile,
                    ms_hbase,
                    tokens,
                )
                sg0 += sg_a
                sy0 += sy_a
                if const_expr(g4_passes == 3):
                    if const_expr(self.safe_aligned_cs):
                        cute.arch.sync_warp()
                    self.issue_pass_g4(
                        2,
                        x_base,
                        res_base,
                        res_aligned,
                        x_aligned,
                        r0a,
                        r1a,
                        r2a,
                        r3a,
                        xa,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                if const_expr(self.safe_aligned_cs):
                    cute.arch.sync_warp()
                sg_b, sy_b = self.finish_pass_g4(
                    1,
                    r0b,
                    r1b,
                    r2b,
                    r3b,
                    xb,
                    res_base,
                    out_base,
                    y_base,
                    out_aligned,
                    y_aligned,
                    abase,
                    post,
                    comb,
                    incoming,
                    tile,
                    ms_hbase,
                    tokens,
                )
                sg1 += sg_b
                sy1 += sy_b
                if const_expr(g4_passes == 3):
                    if const_expr(self.safe_aligned_cs):
                        cute.arch.sync_warp()
                    sg_c, sy_c = self.finish_pass_g4(
                        2,
                        r0a,
                        r1a,
                        r2a,
                        r3a,
                        xa,
                        res_base,
                        out_base,
                        y_base,
                        out_aligned,
                        y_aligned,
                        abase,
                        post,
                        comb,
                        incoming,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                    sg2 += sg_c
                    sy2 += sy_c
                if const_expr(self.dbuf_b):
                    # 96 KiB A0-aliased double-buffered B schedule:
                    # B_buf0=[0..24K], phys A[0..3]=[24K..88K] (A0 at phys=3=[72K..88K]),
                    # B_buf1=[72K..96K] aliases dead A0 after MMA0. Cuts 8 -> 6 barriers/macro
                    # and frees b_pref (8 regs) across finish_pass_g4.
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(32)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(3),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=0,
                    )
                    cute.arch.sync_threads()
                    self.split_store_b_fast(b_pref, bbase + Uint32(self.b_stage_stride))
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(64)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(0),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=self.b_stage_stride,
                    )
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(96)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(1),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=0,
                    )
                    self.split_store_b_fast(b_pref, bbase + Uint32(self.b_stage_stride))
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(128)
                        self.issue_load_b_fast(
                            fn_base, fn_aligned, b_pref, next_ms_hbase
                        )
                        self.issue_pass_g4(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(2),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=self.b_stage_stride,
                    )
                    if has_next_macro:
                        self.split_store_b_fast(b_pref, bbase)
                        cute.arch.sync_threads()
                elif const_expr(self.fast_mma):
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(32)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(0),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    cute.arch.sync_threads()
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(64)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(1),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    cute.arch.sync_threads()
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(96)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(2),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    cute.arch.sync_threads()
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(128)
                        self.issue_load_b_fast(
                            fn_base, fn_aligned, b_pref, next_ms_hbase
                        )
                        self.issue_pass_g4(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(3),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    if has_next_macro:
                        cute.arch.sync_threads()
                else:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    self.load_b(
                        fn_base, fn_aligned, bbase, ms_hbase + Int32(32), Int32(1)
                    )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(0),
                        Int32(0),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    self.load_b(
                        fn_base, fn_aligned, bbase, ms_hbase + Int32(64), Int32(0)
                    )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(1),
                        Int32(1),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    self.load_b(
                        fn_base, fn_aligned, bbase, ms_hbase + Int32(96), Int32(1)
                    )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(2),
                        Int32(0),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(128)
                        self.load_b(fn_base, fn_aligned, bbase, next_ms_hbase, Int32(0))
                        self.issue_pass_g4(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(3),
                        Int32(1),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    if has_next_macro:
                        cute.arch.sync_threads()

            qrow, qcol = lane // 16, lane % 16
            if qcol == Int32(0):
                for p in cutlass.range_constexpr(g4_passes):
                    row_pair = Int32(p * self.num_warps) + warp
                    if row_pair < Int32(self.tile_m // 2):
                        row = tile * Int32(self.tile_m) + row_pair * Int32(2) + qrow
                        if row < tokens:
                            sg_val = (
                                sg0
                                if const_expr(p == 0)
                                else (sg1 if const_expr(p == 1) else sg2)
                            )
                            partials[row, split, 0] = sg_val
                            if const_expr(self.lagged and self.fuse_norm):
                                sy_val = (
                                    sy0
                                    if const_expr(p == 0)
                                    else (sy1 if const_expr(p == 1) else sy2)
                                )
                                partials[row, split, 25] = sy_val
        elif const_expr(self.g_steps == 2):
            g2_passes = (self.tile_m + self.num_warps * 4 - 1) // (self.num_warps * 4)
            sg0, sg1 = Float32(0.0), Float32(0.0)
            sy0, sy1 = Float32(0.0), Float32(0.0)
            r0a = cute.make_rmem_tensor((4,), Uint32)
            r1a = cute.make_rmem_tensor((4,), Uint32)
            r2a = cute.make_rmem_tensor((4,), Uint32)
            r3a = cute.make_rmem_tensor((4,), Uint32)
            xa = cute.make_rmem_tensor((4,), Uint32)
            num_macro = num_units
            # Prologue: pre-issue b[0] and pass 0 for macro 0.
            if const_expr(self.fast_mma):
                self.issue_load_b_fast(fn_base, fn_aligned, b_pref, split_hbase)
                if const_expr(self.dbuf_b):
                    self.split_store_b_fast(b_pref, bbase)
            else:
                self.load_b(fn_base, fn_aligned, bbase, split_hbase, Int32(0))
            self.issue_pass_g2(
                0,
                x_base,
                res_base,
                res_aligned,
                x_aligned,
                r0a,
                r1a,
                r2a,
                r3a,
                xa,
                tile,
                split_hbase,
                tokens,
            )
            for macro in cutlass.range(num_macro):
                ms_hbase = split_hbase + macro * Int32(64)
                if const_expr(g2_passes == 2):
                    r0b = cute.make_rmem_tensor((4,), Uint32)
                    r1b = cute.make_rmem_tensor((4,), Uint32)
                    r2b = cute.make_rmem_tensor((4,), Uint32)
                    r3b = cute.make_rmem_tensor((4,), Uint32)
                    xb = cute.make_rmem_tensor((4,), Uint32)
                    self.issue_pass_g2(
                        1,
                        x_base,
                        res_base,
                        res_aligned,
                        x_aligned,
                        r0b,
                        r1b,
                        r2b,
                        r3b,
                        xb,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                    if const_expr(self.safe_aligned_cs):
                        cute.arch.sync_warp()
                    sg_a, sy_a = self.finish_pass_g2(
                        0,
                        r0a,
                        r1a,
                        r2a,
                        r3a,
                        xa,
                        res_base,
                        out_base,
                        y_base,
                        out_aligned,
                        y_aligned,
                        abase,
                        post,
                        comb,
                        incoming,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                    sg0 += sg_a
                    sy0 += sy_a
                    if const_expr(self.safe_aligned_cs):
                        cute.arch.sync_warp()
                    sg_b, sy_b = self.finish_pass_g2(
                        1,
                        r0b,
                        r1b,
                        r2b,
                        r3b,
                        xb,
                        res_base,
                        out_base,
                        y_base,
                        out_aligned,
                        y_aligned,
                        abase,
                        post,
                        comb,
                        incoming,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                    sg1 += sg_b
                    sy1 += sy_b
                else:
                    sg_a, sy_a = self.finish_pass_g2(
                        0,
                        r0a,
                        r1a,
                        r2a,
                        r3a,
                        xa,
                        res_base,
                        out_base,
                        y_base,
                        out_aligned,
                        y_aligned,
                        abase,
                        post,
                        comb,
                        incoming,
                        tile,
                        ms_hbase,
                        tokens,
                    )
                    sg0 += sg_a
                    sy0 += sy_a
                if const_expr(self.dbuf_b):
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(32)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(0),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=0,
                    )
                    self.split_store_b_fast(b_pref, bbase + Uint32(self.b_stage_stride))
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(64)
                        self.issue_load_b_fast(
                            fn_base, fn_aligned, b_pref, next_ms_hbase
                        )
                        self.issue_pass_g2(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(1),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                        b_stage_off=self.b_stage_stride,
                    )
                    if has_next_macro:
                        self.split_store_b_fast(b_pref, bbase)
                        cute.arch.sync_threads()
                elif const_expr(self.fast_mma):
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    self.issue_load_b_fast(
                        fn_base, fn_aligned, b_pref, ms_hbase + Int32(32)
                    )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(0),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    cute.arch.sync_threads()
                    self.split_store_b_fast(b_pref, bbase)
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(64)
                        self.issue_load_b_fast(
                            fn_base, fn_aligned, b_pref, next_ms_hbase
                        )
                        self.issue_pass_g2(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        Int32(1),
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    if has_next_macro:
                        cute.arch.sync_threads()
                else:
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    self.load_b(
                        fn_base, fn_aligned, bbase, ms_hbase + Int32(32), Int32(1)
                    )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(0),
                        Int32(0),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()

                    has_next_macro = macro + Int32(1) < num_macro
                    if has_next_macro:
                        next_ms_hbase = ms_hbase + Int32(64)
                        self.load_b(fn_base, fn_aligned, bbase, next_ms_hbase, Int32(0))
                        self.issue_pass_g2(
                            0,
                            x_base,
                            res_base,
                            res_aligned,
                            x_aligned,
                            r0a,
                            r1a,
                            r2a,
                            r3a,
                            xa,
                            tile,
                            next_ms_hbase,
                            tokens,
                        )
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(1),
                        Int32(1),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                    if has_next_macro:
                        cute.arch.sync_threads()

            qrow, qcol = lane // 8, lane % 8
            if qcol == Int32(0):
                for p in cutlass.range_constexpr(g2_passes):
                    localrow = Int32(p * self.num_warps * 4) + warp * Int32(4) + qrow
                    if localrow < Int32(self.tile_m):
                        row = tile * Int32(self.tile_m) + localrow
                        if row < tokens:
                            sg_val = sg0 if const_expr(p == 0) else sg1
                            partials[row, split, 0] = sg_val
                            if const_expr(self.lagged and self.fuse_norm):
                                sy_val = sy0 if const_expr(p == 0) else sy1
                                partials[row, split, 25] = sy_val
        else:
            # Pre-load incoming / post / comb once per row in the 4-lane quad before the K-loop.
            inc0, inc1, inc2, inc3 = Float32(0), Float32(0), Float32(0), Float32(0)
            p0, p1, p2, p3 = Float32(0), Float32(0), Float32(0), Float32(0)
            c_vals = cute.make_rmem_tensor(cute.make_layout((16,)), Float32)
            c_vals.fill(0.0)
            if warp < self.load_warps:
                qrow, qcol = lane // 4, lane % 4
                row = tile * self.tile_m + warp * 8 + qrow
                in_bounds = row < tokens
                qbase = qrow * Int32(4)
                if const_expr(self.lagged):
                    inc_lane = Float32(incoming[row, qcol]) if in_bounds else Float32(0)
                    inc0 = Float32(cute.arch.shuffle_sync(inc_lane, qbase))
                    inc1 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(1)))
                    inc2 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(2)))
                    inc3 = Float32(cute.arch.shuffle_sync(inc_lane, qbase + Int32(3)))
                if const_expr(not self.pre_only):
                    p_lane = Float32(post[row, qcol]) if in_bounds else Float32(0)
                    p0 = Float32(cute.arch.shuffle_sync(p_lane, qbase))
                    p1 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(1)))
                    p2 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(2)))
                    p3 = Float32(cute.arch.shuffle_sync(p_lane, qbase + Int32(3)))
                    for sr in cutlass.range_constexpr(4):
                        c_lane = (
                            Float32(comb[row, sr, qcol]) if in_bounds else Float32(0)
                        )
                        for dc in cutlass.range_constexpr(4):
                            c_vals[sr * 4 + dc] = Float32(
                                cute.arch.shuffle_sync(c_lane, qbase + Int32(dc))
                            )
            stats = cute.make_rmem_tensor(cute.make_layout((2,)), Float32)
            stats.fill(0.0)
            num_steps = num_units

            # Prologue: stage 0 (step 0).
            if const_expr(self.fast_mma):
                self.issue_load_b_fast(fn_base, fn_aligned, b_pref, split_hbase)
                self.load_a_and_stats(
                    x_base,
                    res_base,
                    out_base,
                    y_base,
                    res_aligned,
                    x_aligned,
                    out_aligned,
                    y_aligned,
                    abase,
                    inc0,
                    inc1,
                    inc2,
                    inc3,
                    p0,
                    p1,
                    p2,
                    p3,
                    c_vals,
                    stats,
                    tile,
                    split_hbase,
                    Int32(0),
                    tokens,
                )
                self.split_store_b_fast(b_pref, bbase)
                cute.arch.sync_threads()

                for step in cutlass.range(num_steps):
                    cur = step & Int32(1)
                    nxt = cur ^ Int32(1)
                    has_next = step + Int32(1) < num_steps
                    if has_next:
                        next_hbase = split_hbase + (step + Int32(1)) * Int32(32)
                        self.issue_load_b_fast(fn_base, fn_aligned, b_pref, next_hbase)
                        self.load_a_and_stats(
                            x_base,
                            res_base,
                            out_base,
                            y_base,
                            res_aligned,
                            x_aligned,
                            out_aligned,
                            y_aligned,
                            abase,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            p0,
                            p1,
                            p2,
                            p3,
                            c_vals,
                            stats,
                            tile,
                            next_hbase,
                            nxt,
                            tokens,
                        )
                    self.run_mma_fast(
                        total,
                        hi,
                        lo,
                        cur,
                        warp,
                        a_off_0,
                        a_off_1,
                        a_off_2,
                        a_off_3,
                        b_addr_0,
                        b_addr_1,
                        b_addr_2,
                        b_addr_3,
                    )
                    if has_next:
                        cute.arch.sync_threads()
                        self.split_store_b_fast(b_pref, bbase)
                        cute.arch.sync_threads()
            else:
                self.load_b(fn_base, fn_aligned, bbase, split_hbase, Int32(0))
                self.load_a_and_stats(
                    x_base,
                    res_base,
                    out_base,
                    y_base,
                    res_aligned,
                    x_aligned,
                    out_aligned,
                    y_aligned,
                    abase,
                    inc0,
                    inc1,
                    inc2,
                    inc3,
                    p0,
                    p1,
                    p2,
                    p3,
                    c_vals,
                    stats,
                    tile,
                    split_hbase,
                    Int32(0),
                    tokens,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if const_expr(self.is_decode):
                    self.run_mma(
                        a,
                        b,
                        total,
                        hi,
                        lo,
                        Int32(0),
                        Int32(0),
                        warp,
                        sub,
                        row0,
                        row1,
                        mix,
                    )
                else:
                    for step in cutlass.range(num_steps):
                        cur = step & Int32(1)
                        nxt = cur ^ Int32(1)
                        if step + Int32(1) < num_steps:
                            next_hbase = split_hbase + (step + Int32(1)) * Int32(32)
                            self.load_b(fn_base, fn_aligned, bbase, next_hbase, nxt)
                            self.load_a_and_stats(
                                x_base,
                                res_base,
                                out_base,
                                y_base,
                                res_aligned,
                                x_aligned,
                                out_aligned,
                                y_aligned,
                                abase,
                                inc0,
                                inc1,
                                inc2,
                                inc3,
                                p0,
                                p1,
                                p2,
                                p3,
                                c_vals,
                                stats,
                                tile,
                                next_hbase,
                                nxt,
                                tokens,
                            )
                        self.run_mma(
                            a, b, total, hi, lo, cur, cur, warp, sub, row0, row1, mix
                        )
                        if step + Int32(1) < num_steps:
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()

            if warp < self.load_warps and (lane % 4) == 0:
                row = tile * self.tile_m + warp * 8 + (lane // 4)
                if row < tokens:
                    partials[row, split, 0] = stats[0]
                    if const_expr(self.fuse_norm):
                        partials[row, split, 25] = stats[1]

        if warp < self.tile_m // 16 * 3:
            n0 = (warp % 3) * 8 + sub * 2
            if tile * self.tile_m + row0 < tokens:
                partials[tile * self.tile_m + row0, split, n0 + 1] = total[0]
                partials[tile * self.tile_m + row0, split, n0 + 2] = total[1]
            if tile * self.tile_m + row1 < tokens:
                partials[tile * self.tile_m + row1, split, n0 + 1] = total[2]
                partials[tile * self.tile_m + row1, split, n0 + 2] = total[3]
        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _FusedFinalize:
    def __init__(
        self,
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        k_splits=None,
        lagged=True,
        num_warps=None,
        use_pdl=True,
    ):
        self.hidden, self.rms_eps, self.hc_eps = hidden, rms_eps, hc_eps
        self.norm_eps, self.sinkhorn_iters = norm_eps, sinkhorn_iters
        self.fuse_norm = bool(fuse_norm)
        self.lagged = bool(lagged)
        self.use_pdl = bool(use_pdl)
        total_steps = hidden // 32
        self.total_steps = total_steps
        self.splits = total_steps if k_splits is None else int(k_splits)
        if self.splits <= 0 or self.splits > total_steps:
            raise ValueError(
                f"fused TF32 finalize k_splits={self.splits} must be in [1, {total_steps}]"
            )
        # Prefill-only (splits < total_steps; decode uses k_splits == total_steps
        # and stays 100% locked at 16 warps): when lagged + fuse_norm and
        # hidden % 1280 == 0 (e.g. 5120 -> 640 packs), 6 warps (192 threads) gives
        # 5 norm warps = 160 threads (4 exact full chunks, 0 idle lanes) and 8
        # CTAs/SM = 48 warps/SM (100% occupancy), eliminating tail waves at
        # M=768/1408 while cutting warp 0's partial reduction from 16 to 6 rows.
        if num_warps is not None:
            self.num_warps = int(num_warps)
        elif (
            self.lagged
            and self.fuse_norm
            and self.splits < total_steps
            and self.hidden % 1280 == 0
        ):
            self.num_warps = 6
        else:
            self.num_warps = 16 if self.lagged else 4
        self.active_warps = min(self.num_warps, self.splits)

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(residual, partials, scale, bias, norm, y, pre, post, comb).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )
        pre_smem = smem.allocate_tensor(
            Float32, cute.make_layout((4,), stride=(1,)), 16
        )

        # Phase 1: warps cooperatively reduce splits.
        # In lagged mode when splits divides num_warps evenly, accumulate
        # contiguous blocks [warp * splits_per_warp .. (warp + 1) * splits_per_warp)
        # so the FP32 reduction tree matches split-lagged _SplitFinalize to 0 ULP.
        cols = 26 if const_expr(self.lagged and self.fuse_norm) else 25
        if lane < cols:
            acc = Float32(0)
            if const_expr(self.lagged and self.splits % self.num_warps == 0):
                splits_per_warp = self.splits // self.num_warps
                start = warp * Int32(splits_per_warp)
                for step in cutlass.range_constexpr(splits_per_warp):
                    acc += Float32(partials[row, start + step, lane])
            else:
                s = warp
                while s < Int32(self.splits):
                    acc += Float32(partials[row, s, lane])
                    s += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        # Phase 2: warp 0 finishes Sinkhorn + pre/post/comb.
        # In lagged mode, warps 1..15 normalize y concurrently; in non-lagged
        # mode, warps 1..N-1 preload chunk 0 of residual into registers while
        # warp 0 executes Sinkhorn, hiding memory latency behind Sinkhorn.
        pre_r0 = cute.make_rmem_tensor((4,), Uint32)
        pre_r1 = cute.make_rmem_tensor((4,), Uint32)
        pre_r2 = cute.make_rmem_tensor((4,), Uint32)
        pre_r3 = cute.make_rmem_tensor((4,), Uint32)
        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.active_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + 9))
            if lane < 4:
                pre_val = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                if const_expr(self.lagged):
                    pre[row, lane] = pre_val
                else:
                    pre_smem[lane] = pre_val
                post[row, lane] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if lane < 16:
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < 16:
                comb[row, lane // 4, lane % 4] = cvalue
        elif const_expr(not self.lagged):
            if tid < self.hidden // 8:
                h_bytes_pre = Int64(self.hidden * 2)
                raddr_pre = (
                    get_ptr_as_int64(residual, Int64(0))
                    + Int64(row) * Int64(4) * h_bytes_pre
                    + Int64(tid) * Int64(16)
                )
                v0 = _ld_global_cs_v4_u32(raddr_pre)
                v1 = _ld_global_cs_v4_u32(raddr_pre + h_bytes_pre)
                v2 = _ld_global_cs_v4_u32(raddr_pre + Int64(2) * h_bytes_pre)
                v3 = _ld_global_cs_v4_u32(raddr_pre + Int64(3) * h_bytes_pre)
                for wd in cutlass.range_constexpr(4):
                    pre_r0[wd] = v0[wd]
                    pre_r1[wd] = v1[wd]
                    pre_r2[wd] = v2[wd]
                    pre_r3[wd] = v3[wd]
        elif const_expr(self.lagged and self.fuse_norm):
            sq = warp_partials[lane, 25] if lane < self.active_warps else Float32(0)
            square = _warp_allreduce_sum(sq)
            inv = cute.math.rsqrt(
                square / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - 32
            nthreads = (self.num_warps - 1) * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            norm_aligned = (norm_base & Int64(15)) == Int64(0)
            if const_expr(self.splits < self.total_steps):
                # Prefill-only aligned fast path: hoist y & norm alignment outside
                # the chunk loop to emit single-instruction ld/st.global.v4.u32.
                y_aligned = (y_row_base & Int64(15)) == Int64(0)
                if y_aligned and norm_aligned:
                    for chunk in cutlass.range_constexpr(pack_iters):
                        pack = chunk * nthreads + ntid
                        if pack < total_packs:
                            byte_off = Int64(pack) * Int64(16)
                            yaddr = y_row_base + byte_off
                            yw = ld_global_v4_u32(yaddr)
                            outw = cute.make_rmem_tensor((4,), Uint32)
                            if const_expr(norm.element_type == cutlass.BFloat16):
                                ww = ld_global_v4_u32(norm_base + byte_off)
                                for wd in cutlass.range_constexpr(4):
                                    v0 = u32_as_f32(yw[wd] << Uint32(16))
                                    v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                    w0 = u32_as_f32(ww[wd] << Uint32(16))
                                    w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv * w0,
                                        v1 * inv * w1,
                                    )
                            else:
                                wlo = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32)
                                )
                                whi = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                                )
                                ws = (
                                    u32_as_f32(wlo[0]),
                                    u32_as_f32(wlo[1]),
                                    u32_as_f32(wlo[2]),
                                    u32_as_f32(wlo[3]),
                                    u32_as_f32(whi[0]),
                                    u32_as_f32(whi[1]),
                                    u32_as_f32(whi[2]),
                                    u32_as_f32(whi[3]),
                                )
                                for wd in cutlass.range_constexpr(4):
                                    v0 = u32_as_f32(yw[wd] << Uint32(16))
                                    v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv * ws[wd * 2],
                                        v1 * inv * ws[wd * 2 + 1],
                                    )
                            _st_global_v4_u32_aligned(
                                yaddr, outw[0], outw[1], outw[2], outw[3]
                            )
                else:
                    for chunk in cutlass.range_constexpr(pack_iters):
                        pack = chunk * nthreads + ntid
                        if pack < total_packs:
                            byte_off = Int64(pack) * Int64(16)
                            yaddr = y_row_base + byte_off
                            yw = _ld_global_v4_u32_safe(yaddr)
                            outw = cute.make_rmem_tensor((4,), Uint32)
                            col_base = pack * 8
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                w0 = Float32(norm[col_base + wd * 2])
                                w1 = Float32(norm[col_base + wd * 2 + 1])
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * w0,
                                    v1 * inv * w1,
                                )
                            _st_global_v4_u32_safe(
                                yaddr, outw[0], outw[1], outw[2], outw[3]
                            )
            else:
                for chunk in cutlass.range_constexpr(pack_iters):
                    pack = chunk * nthreads + ntid
                    if pack < total_packs:
                        byte_off = Int64(pack) * Int64(16)
                        yaddr = y_row_base + byte_off
                        yw = _ld_global_v4_u32_safe(yaddr)
                        outw = cute.make_rmem_tensor((4,), Uint32)
                        if norm_aligned:
                            if const_expr(norm.element_type == cutlass.BFloat16):
                                ww = ld_global_v4_u32(norm_base + byte_off)
                                for wd in cutlass.range_constexpr(4):
                                    v0 = u32_as_f32(yw[wd] << Uint32(16))
                                    v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                    w0 = u32_as_f32(ww[wd] << Uint32(16))
                                    w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv * w0,
                                        v1 * inv * w1,
                                    )
                            else:
                                wlo = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32)
                                )
                                whi = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                                )
                                ws = (
                                    u32_as_f32(wlo[0]),
                                    u32_as_f32(wlo[1]),
                                    u32_as_f32(wlo[2]),
                                    u32_as_f32(wlo[3]),
                                    u32_as_f32(whi[0]),
                                    u32_as_f32(whi[1]),
                                    u32_as_f32(whi[2]),
                                    u32_as_f32(whi[3]),
                                )
                                for wd in cutlass.range_constexpr(4):
                                    v0 = u32_as_f32(yw[wd] << Uint32(16))
                                    v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv * ws[wd * 2],
                                        v1 * inv * ws[wd * 2 + 1],
                                    )
                        else:
                            col_base = pack * 8
                            for wd in cutlass.range_constexpr(4):
                                v0 = u32_as_f32(yw[wd] << Uint32(16))
                                v1 = u32_as_f32(yw[wd] & Uint32(0xFFFF0000))
                                w0 = Float32(norm[col_base + wd * 2])
                                w1 = Float32(norm[col_base + wd * 2 + 1])
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv * w0,
                                    v1 * inv * w1,
                                )
                        _st_global_v4_u32_safe(
                            yaddr, outw[0], outw[1], outw[2], outw[3]
                        )

        if const_expr(not self.lagged):
            cute.arch.sync_threads()
            p0 = Float32(pre_smem[0])
            p1 = Float32(pre_smem[1])
            p2 = Float32(pre_smem[2])
            p3 = Float32(pre_smem[3])
            nthreads = self.num_warps * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            h_bytes = Int64(self.hidden * 2)
            res_row_base = (
                get_ptr_as_int64(residual, Int64(0)) + Int64(row) * Int64(4) * h_bytes
            )
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * h_bytes
            yw_buf = cute.make_rmem_tensor((pack_iters, 4), Uint32)
            local_sq_y = Float32(0)
            for chunk in cutlass.range_constexpr(pack_iters):
                pack = chunk * nthreads + tid
                if pack < total_packs:
                    byte_off = Int64(pack) * Int64(16)
                    raddr = res_row_base + byte_off
                    if const_expr(chunk == 0):
                        if warp == 0:
                            v0 = _ld_global_cs_v4_u32(raddr)
                            v1 = _ld_global_cs_v4_u32(raddr + h_bytes)
                            v2 = _ld_global_cs_v4_u32(raddr + Int64(2) * h_bytes)
                            v3 = _ld_global_cs_v4_u32(raddr + Int64(3) * h_bytes)
                            for wd in cutlass.range_constexpr(4):
                                pre_r0[wd] = v0[wd]
                                pre_r1[wd] = v1[wd]
                                pre_r2[wd] = v2[wd]
                                pre_r3[wd] = v3[wd]
                        for wd in cutlass.range_constexpr(4):
                            r0_lo = u32_as_f32(pre_r0[wd] << Uint32(16))
                            r0_hi = u32_as_f32(pre_r0[wd] & Uint32(0xFFFF0000))
                            r1_lo = u32_as_f32(pre_r1[wd] << Uint32(16))
                            r1_hi = u32_as_f32(pre_r1[wd] & Uint32(0xFFFF0000))
                            r2_lo = u32_as_f32(pre_r2[wd] << Uint32(16))
                            r2_hi = u32_as_f32(pre_r2[wd] & Uint32(0xFFFF0000))
                            r3_lo = u32_as_f32(pre_r3[wd] << Uint32(16))
                            r3_hi = u32_as_f32(pre_r3[wd] & Uint32(0xFFFF0000))
                            y_lo = _contract_four(
                                p0, p1, p2, p3, r0_lo, r1_lo, r2_lo, r3_lo
                            )
                            y_hi = _contract_four(
                                p0, p1, p2, p3, r0_hi, r1_hi, r2_hi, r3_hi
                            )
                            packed = _pack_bf16_pair(y_lo, y_hi)
                            yw_buf[chunk, wd] = packed
                            if const_expr(self.fuse_norm):
                                yb_lo = u32_as_f32(packed << Uint32(16))
                                yb_hi = u32_as_f32(packed & Uint32(0xFFFF0000))
                                local_sq_y += yb_lo * yb_lo + yb_hi * yb_hi
                    else:
                        r0w = _ld_global_cs_v4_u32(raddr)
                        r1w = _ld_global_cs_v4_u32(raddr + h_bytes)
                        r2w = _ld_global_cs_v4_u32(raddr + Int64(2) * h_bytes)
                        r3w = _ld_global_cs_v4_u32(raddr + Int64(3) * h_bytes)
                        for wd in cutlass.range_constexpr(4):
                            r0_lo = u32_as_f32(r0w[wd] << Uint32(16))
                            r0_hi = u32_as_f32(r0w[wd] & Uint32(0xFFFF0000))
                            r1_lo = u32_as_f32(r1w[wd] << Uint32(16))
                            r1_hi = u32_as_f32(r1w[wd] & Uint32(0xFFFF0000))
                            r2_lo = u32_as_f32(r2w[wd] << Uint32(16))
                            r2_hi = u32_as_f32(r2w[wd] & Uint32(0xFFFF0000))
                            r3_lo = u32_as_f32(r3w[wd] << Uint32(16))
                            r3_hi = u32_as_f32(r3w[wd] & Uint32(0xFFFF0000))
                            y_lo = _contract_four(
                                p0, p1, p2, p3, r0_lo, r1_lo, r2_lo, r3_lo
                            )
                            y_hi = _contract_four(
                                p0, p1, p2, p3, r0_hi, r1_hi, r2_hi, r3_hi
                            )
                            packed = _pack_bf16_pair(y_lo, y_hi)
                            yw_buf[chunk, wd] = packed
                            if const_expr(self.fuse_norm):
                                yb_lo = u32_as_f32(packed << Uint32(16))
                                yb_hi = u32_as_f32(packed & Uint32(0xFFFF0000))
                                local_sq_y += yb_lo * yb_lo + yb_hi * yb_hi
                    if const_expr(not self.fuse_norm):
                        _st_global_cs_v4_u32(
                            y_row_base + byte_off,
                            yw_buf[chunk, 0],
                            yw_buf[chunk, 1],
                            yw_buf[chunk, 2],
                            yw_buf[chunk, 3],
                        )
            if const_expr(self.fuse_norm):
                w_sq = _warp_allreduce_sum(local_sq_y)
                if lane == 0:
                    warp_partials[warp, 0] = w_sq
                cute.arch.sync_threads()
                if warp == 0:
                    sq = warp_partials[lane, 0] if lane < self.num_warps else Float32(0)
                    total_sq = _warp_allreduce_sum(sq)
                    if lane == 0:
                        warp_partials[0, 0] = cute.math.rsqrt(
                            total_sq / Float32(self.hidden) + Float32(self.norm_eps),
                            fastmath=True,
                        )
                cute.arch.sync_threads()
                inv_y = Float32(warp_partials[0, 0])
                norm_base = get_ptr_as_int64(norm, Int64(0))
                norm_aligned = (norm_base & Int64(15)) == Int64(0)
                for chunk in cutlass.range_constexpr(pack_iters):
                    pack = chunk * nthreads + tid
                    if pack < total_packs:
                        byte_off = Int64(pack) * Int64(16)
                        outw = cute.make_rmem_tensor((4,), Uint32)
                        if norm_aligned:
                            if const_expr(norm.element_type == cutlass.BFloat16):
                                ww = ld_global_v4_u32(norm_base + byte_off)
                                for wd in cutlass.range_constexpr(4):
                                    yw_word = yw_buf[chunk, wd]
                                    v0 = u32_as_f32(yw_word << Uint32(16))
                                    v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                    w0 = u32_as_f32(ww[wd] << Uint32(16))
                                    w1 = u32_as_f32(ww[wd] & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv_y * w0,
                                        v1 * inv_y * w1,
                                    )
                            else:
                                wlo = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32)
                                )
                                whi = ld_global_v4_u32(
                                    norm_base + Int64(pack) * Int64(32) + Int64(16)
                                )
                                ws = (
                                    u32_as_f32(wlo[0]),
                                    u32_as_f32(wlo[1]),
                                    u32_as_f32(wlo[2]),
                                    u32_as_f32(wlo[3]),
                                    u32_as_f32(whi[0]),
                                    u32_as_f32(whi[1]),
                                    u32_as_f32(whi[2]),
                                    u32_as_f32(whi[3]),
                                )
                                for wd in cutlass.range_constexpr(4):
                                    yw_word = yw_buf[chunk, wd]
                                    v0 = u32_as_f32(yw_word << Uint32(16))
                                    v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                    outw[wd] = _pack_bf16_pair(
                                        v0 * inv_y * ws[wd * 2],
                                        v1 * inv_y * ws[wd * 2 + 1],
                                    )
                        else:
                            col_base = pack * 8
                            for wd in cutlass.range_constexpr(4):
                                yw_word = yw_buf[chunk, wd]
                                v0 = u32_as_f32(yw_word << Uint32(16))
                                v1 = u32_as_f32(yw_word & Uint32(0xFFFF0000))
                                w0 = Float32(norm[col_base + wd * 2])
                                w1 = Float32(norm[col_base + wd * 2 + 1])
                                outw[wd] = _pack_bf16_pair(
                                    v0 * inv_y * w0,
                                    v1 * inv_y * w1,
                                )
                        _st_global_cs_v4_u32(
                            y_row_base + byte_off, outw[0], outw[1], outw[2], outw[3]
                        )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _FusedFinalizeMxfp8:
    """Prefill-only fused mHC finalize + RMSNorm + MXFP8 E4M3/UE8M0 quantizer.

    Matches ``_FusedFinalize`` followed by ``MXFP8RowsQuantLaunch`` bit-for-bit:
    rounds ``y * inv * norm`` through BF16 (optionally eliding the global BF16
    store when ``write_bf16=False`` to halve L2 writes on non-compressor layers)
    and directly writes E4M3 ``fp8_values [M, H]`` + F8_128x4 UE8M0
    ``fp8_scale_mma`` in a single pass.
    """

    def __init__(
        self,
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        k_splits,
        *,
        write_bf16=False,
        min_amax=0.0,
        num_warps=None,
        packed_row_stride=0,
        use_pdl=True,
    ):
        self.hidden = int(hidden)
        self.rms_eps = float(rms_eps)
        self.hc_eps = float(hc_eps)
        self.norm_eps = float(norm_eps)
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.write_bf16 = bool(write_bf16)
        self.min_amax = float(min_amax)
        self.packed_row_stride = int(packed_row_stride)
        self.use_pdl = bool(use_pdl)
        if self.min_amax not in (0.0, 1e-4):
            raise ValueError(
                f"fused finalize MXFP8 min_amax must be 0.0 or 1e-4, got {min_amax!r}"
            )
        if self.hidden <= 0 or self.hidden % 128 != 0:
            raise ValueError(
                f"fused finalize MXFP8 requires hidden divisible by 128, got {self.hidden}"
            )
        if self.packed_row_stride != 0:
            min_stride = self.hidden + self.hidden // 32
            if self.packed_row_stride < min_stride or self.packed_row_stride % 8 != 0:
                raise ValueError(
                    f"fused finalize MXFP8 packed_row_stride={self.packed_row_stride} "
                    f"must be >= {min_stride} and divisible by 8"
                )
        total_steps = self.hidden // 32
        self.total_steps = total_steps
        self.splits = total_steps if k_splits is None else int(k_splits)
        if self.splits <= 0 or self.splits > total_steps:
            raise ValueError(
                f"fused TF32 finalize MXFP8 k_splits={self.splits} must be in "
                f"[1, {total_steps}]"
            )
        if num_warps is not None:
            self.num_warps = int(num_warps)
        elif self.splits < total_steps and self.hidden % 1280 == 0:
            self.num_warps = 6
        else:
            self.num_warps = 16
        if self.num_warps < 2:
            raise ValueError(
                f"fused finalize MXFP8 requires at least 2 warps, got {self.num_warps}"
            )
        self.active_warps = min(self.num_warps, self.splits)
        self.k_tiles = self.hidden // 128

    @cute.jit
    def _quantize_and_store_mxfp8(
        self,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        pack: Int32,
        lane: Int32,
        fp8_row_base: Int64,
        scale_mma_row_base: Int64,
    ):
        total_packs = Int32(self.hidden // 8)
        in_bounds = pack < total_packs
        qv0 = u32_as_f32(p0 << Uint32(16))
        qv1 = u32_as_f32(p0 & Uint32(0xFFFF0000))
        qv2 = u32_as_f32(p1 << Uint32(16))
        qv3 = u32_as_f32(p1 & Uint32(0xFFFF0000))
        qv4 = u32_as_f32(p2 << Uint32(16))
        qv5 = u32_as_f32(p2 & Uint32(0xFFFF0000))
        qv6 = u32_as_f32(p3 << Uint32(16))
        qv7 = u32_as_f32(p3 & Uint32(0xFFFF0000))

        # Keep all warp shuffles outside `if in_bounds:` so partial tail chunks
        # stay warp-uniform under full-mask shfl.sync.
        max_abs = fabs_f32(qv0)
        max_abs = fmax_f32(max_abs, fabs_f32(qv1))
        max_abs = fmax_f32(max_abs, fabs_f32(qv2))
        max_abs = fmax_f32(max_abs, fabs_f32(qv3))
        max_abs = fmax_f32(max_abs, fabs_f32(qv4))
        max_abs = fmax_f32(max_abs, fabs_f32(qv5))
        max_abs = fmax_f32(max_abs, fabs_f32(qv6))
        max_abs = fmax_f32(max_abs, fabs_f32(qv7))
        for shift in cutlass.range_constexpr(2):
            max_abs = fmax_f32(
                max_abs,
                cute.arch.shuffle_sync_bfly(max_abs, offset=1 << shift),
            )
        if const_expr(self.min_amax > 0.0):
            max_abs = fmax_f32(max_abs, Float32(self.min_amax))
        if pack >= total_packs:
            max_abs = Float32(0.0)
        _, scale_byte = pow2_ceil_ue8m0(max_abs * Float32(1.0 / FLOAT8_E4M3_MAX))
        if max_abs == Float32(0.0):
            scale_byte = Uint32(127)
        if in_bounds:
            inv_scale = ue8m0_to_output_scale(scale_byte)
            q0 = cvt_f32x4_to_e4m3x4(
                qv0 * inv_scale,
                qv1 * inv_scale,
                qv2 * inv_scale,
                qv3 * inv_scale,
            )
            q1 = cvt_f32x4_to_e4m3x4(
                qv4 * inv_scale,
                qv5 * inv_scale,
                qv6 * inv_scale,
                qv7 * inv_scale,
            )
            st_global_v2_u32(
                fp8_row_base + Int64(pack) * Int64(8),
                q0,
                q1,
            )
        half_lane0 = (lane >> Int32(4)) << Int32(4)
        sb0 = scale_byte & Uint32(0xFF)
        sb1 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(4))
        sb2 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(8))
        sb3 = cute.arch.shuffle_sync(sb0, half_lane0 + Int32(12))
        packed_sf = sb0 | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
        if in_bounds and (lane & Int32(15)) == Int32(0):
            if const_expr(self.packed_row_stride > 0):
                st_global_u32(
                    scale_mma_row_base + Int64(pack >> Int32(2)),
                    packed_sf,
                )
            else:
                st_global_u32(
                    scale_mma_row_base + Int64(pack >> Int32(4)) * Int64(512),
                    packed_sf,
                )

    @cute.jit
    def __call__(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fp8_values: cute.Tensor,
        fp8_scale_mma: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            residual,
            partials,
            scale,
            bias,
            norm,
            y,
            pre,
            post,
            comb,
            fp8_values,
            fp8_scale_mma,
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        residual: cute.Tensor,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fp8_values: cute.Tensor,
        fp8_scale_mma: cute.Tensor,
    ):
        if const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid, _, _ = cute.arch.thread_idx()
        lane = tid % 32
        warp = tid // 32

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        # Phase 1: identical split reduction tree to _FusedFinalize (0 ULP match).
        if lane < 26:
            acc = Float32(0)
            if const_expr(self.splits % self.num_warps == 0):
                splits_per_warp = self.splits // self.num_warps
                start = warp * Int32(splits_per_warp)
                for step in cutlass.range_constexpr(splits_per_warp):
                    acc += Float32(partials[row, start + step, lane])
            else:
                s = warp
                while s < Int32(self.splits):
                    acc += Float32(partials[row, s, lane])
                    s += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        # Phase 2: warp 0 finishes Sinkhorn + pre/post/comb while warps 1..N-1
        # fuse RMSNorm + MXFP8 E4M3/UE8M0 quantization concurrently.
        if warp == 0:
            value = Float32(0)
            if lane < 25:
                for w in cutlass.range_constexpr(self.active_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + 1))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + 5))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + 9))
            if lane < 4:
                pre[row, lane] = Float32(1) / (
                    Float32(1)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[row, lane] = Float32(2) / (
                    Float32(1)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + 4])
                        ),
                        fastmath=True,
                    )
                )
            if lane < 16:
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(bias[lane + 8])
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < 16:
                comb[row, lane // 4, lane % 4] = cvalue
        else:
            sq = warp_partials[lane, 25] if lane < self.active_warps else Float32(0)
            square = _warp_allreduce_sum(sq)
            inv = cute.math.rsqrt(
                square / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - Int32(32)
            nthreads = (self.num_warps - 1) * 32
            total_packs = self.hidden // 8
            pack_iters = (total_packs + nthreads - 1) // nthreads
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            if const_expr(self.packed_row_stride > 0):
                fp8_row_base = get_ptr_as_int64(fp8_values, Int64(0)) + Int64(
                    row
                ) * Int64(self.packed_row_stride)
                scale_mma_row_base = fp8_row_base + Int64(self.hidden)
            else:
                fp8_row_base = get_ptr_as_int64(fp8_values, Int64(0)) + Int64(
                    row
                ) * Int64(self.hidden)
                row32 = row & Int32(31)
                row4 = (row >> Int32(5)) & Int32(3)
                tile_m = row >> Int32(7)
                mma_row_base = (
                    row32 * Int32(16)
                    + row4 * Int32(4)
                    + tile_m * Int32(self.k_tiles * 512)
                )
                scale_mma_row_base = get_ptr_as_int64(fp8_scale_mma, Int64(0)) + Int64(
                    mma_row_base
                )
            y_aligned = (y_row_base & Int64(15)) == Int64(0)
            norm_aligned = (norm_base & Int64(15)) == Int64(0)

            if y_aligned and norm_aligned:
                for chunk in cutlass.range_constexpr(pack_iters):
                    pack = Int32(chunk * nthreads) + ntid
                    in_bounds = pack < Int32(total_packs)
                    p0 = Uint32(0)
                    p1 = Uint32(0)
                    p2 = Uint32(0)
                    p3 = Uint32(0)
                    if in_bounds:
                        byte_off = Int64(pack) * Int64(16)
                        yaddr = y_row_base + byte_off
                        yw = ld_global_v4_u32(yaddr)
                        if const_expr(norm.element_type == cutlass.BFloat16):
                            ww = ld_global_v4_u32(norm_base + byte_off)
                            p0 = _pack_bf16_pair(
                                u32_as_f32(yw[0] << Uint32(16))
                                * inv
                                * u32_as_f32(ww[0] << Uint32(16)),
                                u32_as_f32(yw[0] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(ww[0] & Uint32(0xFFFF0000)),
                            )
                            p1 = _pack_bf16_pair(
                                u32_as_f32(yw[1] << Uint32(16))
                                * inv
                                * u32_as_f32(ww[1] << Uint32(16)),
                                u32_as_f32(yw[1] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(ww[1] & Uint32(0xFFFF0000)),
                            )
                            p2 = _pack_bf16_pair(
                                u32_as_f32(yw[2] << Uint32(16))
                                * inv
                                * u32_as_f32(ww[2] << Uint32(16)),
                                u32_as_f32(yw[2] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(ww[2] & Uint32(0xFFFF0000)),
                            )
                            p3 = _pack_bf16_pair(
                                u32_as_f32(yw[3] << Uint32(16))
                                * inv
                                * u32_as_f32(ww[3] << Uint32(16)),
                                u32_as_f32(yw[3] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(ww[3] & Uint32(0xFFFF0000)),
                            )
                        else:
                            wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                            whi = ld_global_v4_u32(
                                norm_base + Int64(pack) * Int64(32) + Int64(16)
                            )
                            p0 = _pack_bf16_pair(
                                u32_as_f32(yw[0] << Uint32(16))
                                * inv
                                * u32_as_f32(wlo[0]),
                                u32_as_f32(yw[0] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(wlo[1]),
                            )
                            p1 = _pack_bf16_pair(
                                u32_as_f32(yw[1] << Uint32(16))
                                * inv
                                * u32_as_f32(wlo[2]),
                                u32_as_f32(yw[1] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(wlo[3]),
                            )
                            p2 = _pack_bf16_pair(
                                u32_as_f32(yw[2] << Uint32(16))
                                * inv
                                * u32_as_f32(whi[0]),
                                u32_as_f32(yw[2] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(whi[1]),
                            )
                            p3 = _pack_bf16_pair(
                                u32_as_f32(yw[3] << Uint32(16))
                                * inv
                                * u32_as_f32(whi[2]),
                                u32_as_f32(yw[3] & Uint32(0xFFFF0000))
                                * inv
                                * u32_as_f32(whi[3]),
                            )
                        if const_expr(self.write_bf16):
                            _st_global_v4_u32_aligned(yaddr, p0, p1, p2, p3)
                    self._quantize_and_store_mxfp8(
                        p0,
                        p1,
                        p2,
                        p3,
                        pack,
                        lane,
                        fp8_row_base,
                        scale_mma_row_base,
                    )
            else:
                for chunk in cutlass.range_constexpr(pack_iters):
                    pack = Int32(chunk * nthreads) + ntid
                    in_bounds = pack < Int32(total_packs)
                    p0 = Uint32(0)
                    p1 = Uint32(0)
                    p2 = Uint32(0)
                    p3 = Uint32(0)
                    if in_bounds:
                        byte_off = Int64(pack) * Int64(16)
                        yaddr = y_row_base + byte_off
                        yw = _ld_global_v4_u32_safe(yaddr)
                        col_base = pack * Int32(8)
                        p0 = _pack_bf16_pair(
                            u32_as_f32(yw[0] << Uint32(16))
                            * inv
                            * Float32(norm[col_base]),
                            u32_as_f32(yw[0] & Uint32(0xFFFF0000))
                            * inv
                            * Float32(norm[col_base + Int32(1)]),
                        )
                        p1 = _pack_bf16_pair(
                            u32_as_f32(yw[1] << Uint32(16))
                            * inv
                            * Float32(norm[col_base + Int32(2)]),
                            u32_as_f32(yw[1] & Uint32(0xFFFF0000))
                            * inv
                            * Float32(norm[col_base + Int32(3)]),
                        )
                        p2 = _pack_bf16_pair(
                            u32_as_f32(yw[2] << Uint32(16))
                            * inv
                            * Float32(norm[col_base + Int32(4)]),
                            u32_as_f32(yw[2] & Uint32(0xFFFF0000))
                            * inv
                            * Float32(norm[col_base + Int32(5)]),
                        )
                        p3 = _pack_bf16_pair(
                            u32_as_f32(yw[3] << Uint32(16))
                            * inv
                            * Float32(norm[col_base + Int32(6)]),
                            u32_as_f32(yw[3] & Uint32(0xFFFF0000))
                            * inv
                            * Float32(norm[col_base + Int32(7)]),
                        )
                        if const_expr(self.write_bf16):
                            _st_global_v4_u32_safe(yaddr, p0, p1, p2, p3)
                    self._quantize_and_store_mxfp8(
                        p0,
                        p1,
                        p2,
                        p3,
                        pack,
                        lane,
                        fp8_row_base,
                        scale_mma_row_base,
                    )

        if const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


@cache
def _partial(
    hidden,
    pre_only,
    tile_m,
    fuse_norm,
    k_splits,
    lagged,
    g_steps=None,
    fast_mma=None,
    res_cs_store=None,
    dbuf_b=None,
    safe_aligned_cs=None,
    use_pdl=True,
):
    return _FusedPartial(
        hidden,
        pre_only,
        tile_m,
        fuse_norm,
        k_splits=k_splits,
        lagged=lagged,
        g_steps=g_steps,
        fast_mma=fast_mma,
        res_cs_store=res_cs_store,
        dbuf_b=dbuf_b,
        safe_aligned_cs=safe_aligned_cs,
        use_pdl=use_pdl,
    )


@cache
def _finalize(
    hidden,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    fuse_norm,
    k_splits,
    lagged,
    num_warps=None,
    use_pdl=True,
):
    return _FusedFinalize(
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        k_splits=k_splits,
        lagged=lagged,
        num_warps=num_warps,
        use_pdl=use_pdl,
    )


@cache
def _finalize_mxfp8(
    hidden,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    k_splits,
    write_bf16,
    min_amax,
    num_warps=None,
    packed_row_stride=0,
    use_pdl=True,
):
    return _FusedFinalizeMxfp8(
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        k_splits=k_splits,
        write_bf16=write_bf16,
        min_amax=min_amax,
        num_warps=num_warps,
        packed_row_stride=packed_row_stride,
        use_pdl=use_pdl,
    )


def _compact_tensor(value):
    if value.element_size() == 1:
        dtype = cutlass.Uint8
        src = value.view(torch.uint8) if value.dtype != torch.uint8 else value
    elif value.element_size() == 2:
        dtype = cutlass.BFloat16
        src = value
    else:
        dtype = cutlass.Float32
        src = value
    if compile_only_launches_enabled() and hasattr(value, "fake_mode"):
        from cutlass.cute.runtime import make_fake_tensor

        return make_fake_tensor(
            dtype,
            (cute.sym_int(32), *src.shape[1:]),
            tuple(src.stride()),
            assumed_align=4,
        )
    from cutlass.cute.runtime import from_dlpack

    tensor = from_dlpack(src.detach(), assumed_align=4)
    tensor = tensor.mark_compact_shape_dynamic(
        mode=0, stride_order=tuple(range(src.ndim))
    )
    tensor.element_type = dtype
    return tensor


def _launch(kernel, family, operands, *, _prepared, constants):
    args = tuple(_compact_tensor(value) for value in operands.values())
    args += (Int32(next(iter(operands.values())).shape[0]), current_cuda_stream())
    if _prepared is not None:
        return run_compiled(_prepared, args)
    key = tuple(
        tensor_key(
            name,
            value,
            dims=(DimKey.dynamic(),) + tuple(DimKey.exact(d) for d in value.shape[1:]),
        )
        for name, value in operands.items()
    ) + tuple(constants)
    return _compile_mhc_entry(
        kernel,
        compile_spec=KernelCompileSpec.from_key(family, 22, key),
        compile_args=args,
        runtime_args=args,
    )


def partial(
    *,
    residual,
    fn,
    partials,
    out,
    pre_mix=None,
    y=None,
    pre_only=False,
    tile_m=16,
    k_splits=None,
    fuse_norm=True,
    lagged=True,
    x=None,
    prev_post=None,
    prev_comb=None,
    fn_bf16=None,
    norm_weight=None,
    g_steps=None,
    fast_mma=None,
    res_cs_store=None,
    dbuf_b=None,
    safe_aligned_cs=None,
    sm89_w12b=None,
    use_pdl=None,
    _prepared=None,
):
    total_steps = residual.shape[-1] // 32
    resolved_splits = total_steps if k_splits is None else int(k_splits)
    is_decode = resolved_splits == total_steps
    eff_fast_mma = mhc_fused_fast_mma_enabled() if fast_mma is None else bool(fast_mma)
    residual_bytes = int(residual.numel()) * int(residual.element_size())
    if res_cs_store is None:
        eff_res_cs_store = mhc_default_res_cs_store(
            residual_bytes,
            is_decode=is_decode,
            device=residual.device,
        )
    else:
        eff_res_cs_store = bool(res_cs_store)
    eff_dbuf_b = True if dbuf_b is None else bool(dbuf_b)
    eff_safe_aligned_cs = True if safe_aligned_cs is None else bool(safe_aligned_cs)
    resolved_pdl = (
        False
        if (_prepared is not None and use_pdl is None)
        else (_fused_pdl_enabled(residual.device) if use_pdl is None else bool(use_pdl))
    )
    # Unused tensors in pre_only or non-lagged modes are bound to valid
    # same-dtype placeholders and guarded by const_expr so they are never read.
    dummy_mix = (
        pre_mix if pre_mix is not None else (partials if pre_only else prev_post)
    )
    dummy_y = y if y is not None else out
    operands = dict(
        x=residual if pre_only else x,
        residual=residual,
        post=dummy_mix if pre_only else prev_post,
        comb=dummy_mix if pre_only else prev_comb,
        fn=fn,
        incoming=dummy_mix,
        out=out,
        y=dummy_y,
        partials=partials,
    )
    if target_is_pre_hopper():
        if (
            not lagged
            or tile_m not in (16, 32)
            or resolved_splits != residual.shape[-1] // 32
        ):
            raise ValueError(
                "SM89 fused mHC requires lagged 16/32-row tiles and full split-K"
            )
        use_w12b = _mhc_sm89_w12b_enabled(sm89_w12b)
        kernel_cls = _Sm89W12bFusedPartial if use_w12b else _Sm89FusedPartial
        kernel = kernel_cls(residual.shape[-1], pre_only, tile_m, fuse_norm)
        return _launch(
            kernel,
            "norm.mhc.sm89.fused_tf32_partial",
            operands,
            _prepared=_prepared,
            constants=(
                ("pre_only", pre_only),
                ("tile_m", tile_m),
                ("fuse_norm", fuse_norm),
                ("sm89_w12b", use_w12b),
            ),
        )
    constants = (
        ("pre_only", pre_only),
        ("tile_m", tile_m),
        ("k_splits", resolved_splits),
        ("fuse_norm", fuse_norm),
        ("lagged", lagged),
        ("lagged_bfly32_v3", int(bool(lagged))),
        ("pdl", int(resolved_pdl)),
    )
    kernel = _partial(
        residual.shape[-1],
        pre_only,
        tile_m,
        fuse_norm,
        resolved_splits,
        lagged,
        g_steps=g_steps,
        fast_mma=eff_fast_mma,
        res_cs_store=eff_res_cs_store,
        dbuf_b=eff_dbuf_b,
        safe_aligned_cs=eff_safe_aligned_cs,
        use_pdl=resolved_pdl,
    )
    legacy_g_steps = (
        4
        if (
            tile_m == 64
            and total_steps % resolved_splits == 0
            and (total_steps // resolved_splits) % 4 == 0
        )
        else 1
    )
    if g_steps is not None or kernel.g_steps != legacy_g_steps:
        constants = constants + (("g_steps", int(kernel.g_steps)),)
    if kernel.fast_mma:
        constants = constants + (("fast_mma", 1),)
    if kernel.res_cs_store and not kernel.is_decode:
        constants = constants + (("res_cs_store", 1),)
    if kernel.dbuf_b:
        constants = constants + (("dbuf_b", 1),)
    if kernel.safe_aligned_cs:
        constants = constants + (("safe_aligned_cs", 1),)
    return _launch(
        kernel,
        "norm.mhc.fused_tf32_partial",
        operands,
        _prepared=_prepared,
        constants=constants,
    )


def finalize(
    *,
    residual,
    partials,
    scale,
    bias,
    y,
    post,
    comb,
    norm_weight,
    pre_mix=None,
    pre_out=None,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    k_splits=None,
    fuse_norm=True,
    lagged=True,
    num_warps=None,
    tile_m=16,
    sm89_w12b=None,
    use_pdl=None,
    _prepared=None,
):
    resolved_splits = residual.shape[-1] // 32 if k_splits is None else int(k_splits)
    resolved_pdl = (
        False
        if (_prepared is not None and use_pdl is None)
        else (_fused_pdl_enabled(residual.device) if use_pdl is None else bool(use_pdl))
    )
    operands = dict(
        residual=residual,
        partials=partials,
        scale=scale,
        bias=bias,
        norm=norm_weight if fuse_norm else bias,
        y=y,
        pre=pre_out if pre_out is not None else post,
        post=post,
        comb=comb,
    )
    if target_is_pre_hopper():
        if (
            not lagged
            or tile_m not in (16, 32)
            or resolved_splits != residual.shape[-1] // 32
        ):
            raise ValueError(
                "SM89 fused mHC requires lagged 16/32-row tiles and full split-K"
            )
        use_w12b = _mhc_sm89_w12b_enabled(sm89_w12b)
        operands.pop("residual")
        kernel = _Sm89FusedFinalize(
            residual.shape[-1],
            rms_eps,
            hc_eps,
            norm_eps,
            sinkhorn_iters,
            fuse_norm,
            tile_m,
            w12b=use_w12b,
        )
        return _launch(
            kernel,
            "norm.mhc.sm89.fused_tf32_finalize",
            operands,
            _prepared=_prepared,
            constants=(
                ("rms_eps", rms_eps),
                ("hc_eps", hc_eps),
                ("norm_eps", norm_eps),
                ("sinkhorn_iters", sinkhorn_iters),
                ("tile_m", tile_m),
                ("fuse_norm", fuse_norm),
                ("sm89_w12b", use_w12b),
            ),
        )
    constants = (
        ("rms_eps", rms_eps),
        ("hc_eps", hc_eps),
        ("norm_eps", norm_eps),
        ("sinkhorn_iters", sinkhorn_iters),
        ("k_splits", resolved_splits),
        ("fuse_norm", fuse_norm),
        ("lagged", lagged),
        ("lagged_bfly32_v3", int(bool(lagged))),
        ("pdl", int(resolved_pdl)),
    )
    kernel = _finalize(
        residual.shape[-1],
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        resolved_splits,
        lagged,
        num_warps=num_warps,
        use_pdl=resolved_pdl,
    )
    if num_warps is not None or kernel.num_warps != 16:
        constants = constants + (("num_warps", int(kernel.num_warps)),)
    return _launch(
        kernel,
        "norm.mhc.fused_tf32_finalize",
        operands,
        _prepared=_prepared,
        constants=constants,
    )


_PREPARED_FINALIZE_MXFP8: dict = {}
register_program_cache(_PREPARED_FINALIZE_MXFP8)


def _finalize_mxfp8_registry_key(
    *,
    ordinal: int,
    hidden: int,
    norm_dtype: torch.dtype,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    k_splits: int,
    write_bf16: bool,
    min_amax: float,
    num_warps: int | None = None,
    packed_row_stride: int = 0,
    use_pdl: bool | None = None,
):
    resolved_splits = int(k_splits)
    total_steps = int(hidden) // 32
    resolved_warps = (
        int(num_warps)
        if num_warps is not None
        else (6 if (resolved_splits < total_steps and int(hidden) % 1280 == 0) else 16)
    )
    resolved_pdl = (
        _fused_pdl_enabled(torch.device("cuda", int(ordinal)))
        if use_pdl is None
        else bool(use_pdl)
    )
    base = (
        int(ordinal),
        int(hidden),
        norm_dtype,
        float(rms_eps),
        float(hc_eps),
        float(norm_eps),
        int(sinkhorn_iters),
        resolved_splits,
        bool(write_bf16),
        float(min_amax),
        int(resolved_warps),
        int(resolved_pdl),
    )
    stride_i = int(packed_row_stride)
    return base if stride_i == 0 else base + (stride_i,)


def lookup_prepared_finalize_mxfp8(
    *,
    ordinal: int,
    hidden: int,
    norm_dtype: torch.dtype,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    k_splits: int,
    write_bf16: bool,
    min_amax: float,
    num_warps: int | None = None,
    packed_row_stride: int = 0,
    use_pdl: bool | None = None,
):
    key = _finalize_mxfp8_registry_key(
        ordinal=ordinal,
        hidden=hidden,
        norm_dtype=norm_dtype,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        k_splits=k_splits,
        write_bf16=write_bf16,
        min_amax=min_amax,
        num_warps=num_warps,
        packed_row_stride=packed_row_stride,
        use_pdl=use_pdl,
    )
    return _PREPARED_FINALIZE_MXFP8.get(key)


def prepare_finalize_mxfp8(
    *,
    ordinal: int,
    hidden: int,
    norm_dtype: torch.dtype,
    rms_eps: float,
    hc_eps: float,
    norm_eps: float,
    sinkhorn_iters: int,
    k_splits: int,
    write_bf16: bool,
    min_amax: float = 0.0,
    num_warps: int | None = None,
    packed_row_stride: int = 0,
    use_pdl: bool | None = None,
):
    """Pre-compile and load ``_FusedFinalizeMxfp8`` freeze-safely via FakeTensors."""
    stride_i = int(packed_row_stride)
    resolved_pdl = (
        _fused_pdl_enabled(torch.device("cuda", int(ordinal)))
        if use_pdl is None
        else bool(use_pdl)
    )
    key = _finalize_mxfp8_registry_key(
        ordinal=ordinal,
        hidden=hidden,
        norm_dtype=norm_dtype,
        rms_eps=rms_eps,
        hc_eps=hc_eps,
        norm_eps=norm_eps,
        sinkhorn_iters=sinkhorn_iters,
        k_splits=k_splits,
        write_bf16=write_bf16,
        min_amax=min_amax,
        num_warps=num_warps,
        packed_row_stride=stride_i,
        use_pdl=resolved_pdl,
    )
    cached = _PREPARED_FINALIZE_MXFP8.get(key)
    if cached is not None:
        return cached
    from torch._subclasses.fake_tensor import FakeTensorMode

    device = torch.device("cuda", int(ordinal))
    h = int(hidden)
    m = 128
    splits = int(k_splits)
    scale_mma_bytes = (h // 128) * 512
    mode = FakeTensorMode()
    with mode, compile_only_launches():
        residual = torch.empty((m, 4, h), dtype=torch.bfloat16, device=device)
        partials = torch.empty((m, splits, 26), dtype=torch.float32, device=device)
        scale = torch.empty((3,), dtype=torch.float32, device=device)
        bias = torch.empty((24,), dtype=torch.float32, device=device)
        norm_weight = torch.empty((h,), dtype=norm_dtype, device=device)
        y = torch.empty((m, h), dtype=torch.bfloat16, device=device)
        pre_out = torch.empty((m, 4), dtype=torch.float32, device=device)
        post = torch.empty((m, 4), dtype=torch.float32, device=device)
        comb = torch.empty((m, 4, 4), dtype=torch.float32, device=device)
        if stride_i > 0:
            packed_out = torch.empty((m, stride_i), dtype=torch.uint8, device=device)
            fp8_values = None
            fp8_scale_mma = None
        else:
            packed_out = None
            fp8_values = torch.empty((m, h), dtype=torch.float8_e4m3fn, device=device)
            fp8_scale_mma = torch.empty(
                (scale_mma_bytes,), dtype=torch.uint8, device=device
            )
        compiled = finalize_mxfp8(
            residual=residual,
            partials=partials,
            scale=scale,
            bias=bias,
            y=y,
            post=post,
            comb=comb,
            norm_weight=norm_weight,
            pre_out=pre_out,
            fp8_values=fp8_values,
            fp8_scale_mma=fp8_scale_mma,
            packed_out=packed_out,
            rms_eps=rms_eps,
            hc_eps=hc_eps,
            norm_eps=norm_eps,
            sinkhorn_iters=sinkhorn_iters,
            k_splits=splits,
            write_bf16=write_bf16,
            min_amax=min_amax,
            num_warps=num_warps,
            use_pdl=resolved_pdl,
        )
    load_programs(compiled)
    _PREPARED_FINALIZE_MXFP8[key] = compiled
    return compiled


def finalize_mxfp8(
    *,
    residual,
    partials,
    scale,
    bias,
    y,
    post,
    comb,
    norm_weight,
    fp8_values=None,
    fp8_scale_mma=None,
    packed_out=None,
    pre_out=None,
    rms_eps,
    hc_eps,
    norm_eps,
    sinkhorn_iters,
    k_splits=None,
    write_bf16=False,
    min_amax=0.0,
    num_warps=None,
    use_pdl=None,
    _prepared=None,
):
    hidden = int(residual.shape[-1])
    resolved_splits = hidden // 32 if k_splits is None else int(k_splits)
    resolved_pdl = (
        False
        if (_prepared is not None and use_pdl is None)
        else (_fused_pdl_enabled(residual.device) if use_pdl is None else bool(use_pdl))
    )
    if packed_out is not None:
        if (
            packed_out.ndim != 2
            or packed_out.dtype != torch.uint8
            or not packed_out.is_contiguous()
            or int(packed_out.shape[0]) != int(y.shape[0])
        ):
            raise ValueError(
                f"packed_out must be contiguous uint8 [{int(y.shape[0])}, stride], "
                f"got {tuple(packed_out.shape)} {packed_out.dtype}"
            )
        packed_row_stride = int(packed_out.shape[1])
        min_stride = hidden + hidden // 32
        if packed_row_stride < min_stride or packed_row_stride % 8 != 0:
            raise ValueError(
                f"packed_out row stride {packed_row_stride} must be >= {min_stride} "
                f"and divisible by 8"
            )
        if not hasattr(packed_out, "fake_mode") and packed_out.data_ptr() % 8 != 0:
            raise ValueError("packed_out must be 8-byte aligned")
        values_op = packed_out
        scale_mma_flat = packed_out.reshape(-1)[:4]
    else:
        if fp8_values is None or fp8_scale_mma is None:
            raise ValueError(
                "finalize_mxfp8 requires either packed_out or both fp8_values and fp8_scale_mma"
            )
        packed_row_stride = 0
        values_op = fp8_values
        scale_mma_flat = (
            fp8_scale_mma.reshape(-1) if fp8_scale_mma.ndim != 1 else fp8_scale_mma
        )
    operands = dict(
        residual=residual,
        partials=partials,
        scale=scale,
        bias=bias,
        norm=norm_weight,
        y=y,
        pre=pre_out if pre_out is not None else post,
        post=post,
        comb=comb,
        fp8_values=values_op,
        fp8_scale_mma=scale_mma_flat,
    )
    kernel = _finalize_mxfp8(
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        resolved_splits,
        bool(write_bf16),
        float(min_amax),
        num_warps=num_warps,
        packed_row_stride=packed_row_stride,
        use_pdl=resolved_pdl,
    )
    constants = (
        ("rms_eps", float(rms_eps)),
        ("hc_eps", float(hc_eps)),
        ("norm_eps", float(norm_eps)),
        ("sinkhorn_iters", int(sinkhorn_iters)),
        ("k_splits", resolved_splits),
        ("write_bf16", int(bool(write_bf16))),
        ("min_amax", float(min_amax)),
        ("num_warps", int(kernel.num_warps)),
        ("pdl", int(resolved_pdl)),
    )
    if packed_row_stride > 0:
        constants = constants + (("packed_row_stride", packed_row_stride),)
    return _launch(
        kernel,
        "norm.mhc.fused_tf32_finalize_mxfp8",
        operands,
        _prepared=_prepared,
        constants=constants,
    )


@dsl_user_op
def _shfl_xor_f32_mhc(value: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 31, -1;",
            "=f,f",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_shared_f32_mhc(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_shared_f32_mhc(smem_addr: Int32, value: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Float32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32x2_to_bf16x2_split(
    v0: Float32, v1: Float32, *, loc=None, ip=None
) -> tuple[Uint32, Uint32]:
    """Split two FP32 weights into compensated (hi_bf16x2, lo_bf16x2) pairs."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Float32(v0).ir_value(loc=loc, ip=ip), Float32(v1).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .u32 hi_lo_u, hi_hi_u;
            .reg .f32 hi0, hi1, res0, res1;
            cvt.rn.bf16x2.f32 $0, $3, $2;
            shl.b32 hi_lo_u, $0, 16;
            and.b32 hi_hi_u, $0, 0xffff0000;
            mov.b32 hi0, hi_lo_u;
            mov.b32 hi1, hi_hi_u;
            sub.f32 res0, $2, hi0;
            sub.f32 res1, $3, hi1;
            cvt.rn.bf16x2.f32 $1, res1, res0;
        }
        """,
        "=r,=r,f,f",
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


def _mhc_sm89_w12b_enabled(explicit: bool | None = None) -> bool:
    """Resolve SM89 Wave 12B BF16-TC fused prefill mHC (default ON on SM89)."""
    if not _mhc_sm89_w10c_enabled():
        return False
    if explicit is not None:
        return bool(explicit)
    return os.getenv("B12X_MHC_SM89_W12B", "1") != "0"


@cute.jit
def _sm89_fused_active_splits(tokens: Int32, tile_m: int, hidden: int) -> Int32:
    """Adaptive coarse K-split count dividing hidden // 32 (128, 160, or 224).

    All supported hidden sizes (4096, 5120, 7168) have (hidden // 32) % 32 == 0,
    so splits in {4, 8, 16, 32, hidden // 32} divide evenly and keep >= 128 CTAs
    on 114-SM AD102 while shrinking partials up to 40x at M >= 1024.
    """
    grid_m = (tokens + Int32(tile_m - 1)) // Int32(tile_m)
    max_splits = Int32(hidden // 32)
    splits = max_splits
    if grid_m >= Int32(32):
        splits = Int32(4)
    elif grid_m >= Int32(16):
        splits = Int32(8)
    elif grid_m >= Int32(8):
        splits = Int32(16)
    elif grid_m >= Int32(4):
        splits = Int32(32)
    return splits


@cute.jit
def _sm89_w12b_active_splits(tokens: Int32, tile_m: int, hidden: int) -> Int32:
    """Adaptive H_CHUNK=64 split count keeping 224..320 CTAs (1 resident wave on 114-SM AD102).

    Divides hidden // 64 (64, 80, or 112) evenly for all supported hidden sizes
    (4096, 5120, 7168) using divisors {2, 4, 8, 16, hidden//128, hidden//64}.
    """
    grid_m = (tokens + Int32(tile_m - 1)) // Int32(tile_m)
    max_splits = Int32(hidden // 64)
    splits = max_splits
    if grid_m >= Int32(96):
        splits = Int32(2)
    elif grid_m >= Int32(48):
        splits = Int32(4)
    elif grid_m >= Int32(24):
        splits = Int32(8)
    elif grid_m >= Int32(12):
        splits = Int32(16)
    elif grid_m >= Int32(6):
        splits = Int32(hidden // 128)
    return splits


@dsl_user_op
def _st_shared_u32_mhc(smem_addr: Uint32, value: Uint32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(value).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class _Sm89FusedPartial:
    """SM89 adaptive coarse-split vectorized pipelined fused mHC partial kernel.

    Single-pass 10x M*H DRAM floor (eliminates both 4x M*H re-reads of out):
    - 16B v4 L2::evict_first reads of x and residual, 16B v4 streaming (cs)
      writes of out (keeps y and fn L2-hot), 16B v4 WB writes of y.
    - 2-inst BF16 unpack (4x less ALU than bfloat2_to_float2_scaled).
    - 2-stage XOR-swizzled cp.async double-buffering of fn (32.5 KiB SMEM ->
      3 CTAs/SM on AD102 100 KiB) overlapped with 100%-active-warp compensated
      2x TF32 MMA (hi + lo).
    - Adaptive active_splits in {4, 8, 16, 32, hidden//32} computed from live
      tokens (100% CUDA-graph & multi-live safe; shrinks partials 10x-40x).
    """

    def __init__(self, hidden: int, pre_only: bool, tile_m: int, fuse_norm: bool):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.fuse_norm = bool(fuse_norm)
        self.total_h_chunks = self.hidden // 32
        self.num_m_warps = self.tile_m // 16
        self.num_warps = self.num_m_warps * 3
        self.num_threads = self.num_warps * 32
        self.io_threads = self.tile_m * 4
        self.fn_chunks_per_thread = (24 * 32) // self.num_threads
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = _sm89_fused_active_splits(tokens, self.tile_m, self.hidden)
        grid_m = (tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            partials,
            tokens,
            active_splits,
        ).launch(
            grid=(grid_m, active_splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _load_fn_stage(
        self,
        fn: cute.Tensor,
        sB_base: Uint32,
        stage: Int32,
        hbase: Int32,
        tid: Int32,
    ):
        stage_base = sB_base + (stage * Int32(12288)).to(Uint32)
        for i in cutlass.range_constexpr(self.fn_chunks_per_thread):
            chunk_idx = Int32(i * self.num_threads) + tid
            mix = chunk_idx >> Int32(5)
            k_chunk = chunk_idx & Int32(31)
            src = (
                Int64(mix) * Int64(4 * self.hidden)
                + Int64(k_chunk >> Int32(3)) * Int64(self.hidden)
                + Int64(hbase + ((k_chunk & Int32(7)) << Int32(2)))
            )
            swz_chunk = k_chunk ^ (mix & Int32(7))
            dst = stage_base + (mix * Int32(512) + (swz_chunk << Int32(4))).to(Uint32)
            address = get_ptr_as_int64(fn, src)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Uint32(part * 4), address + Int64(part * 4)
                    )

    @cute.jit
    def _io_chunk_aligned16(
        self,
        x_row_addr: Int64,
        res_row_addr: Int64,
        out_row_addr: Int64,
        y_row_addr: Int64,
        row_bytes: Int64,
        boff: Int64,
        sA_pack_base: Uint32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        policy: cutlass.Uint64,
    ):
        rw0 = _ld_global_evict_first_v4_u32(res_row_addr + boff, policy)
        rw1 = _ld_global_evict_first_v4_u32(res_row_addr + row_bytes + boff, policy)
        rw2 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(2) * row_bytes + boff, policy
        )
        rw3 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(3) * row_bytes + boff, policy
        )
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        y_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        if const_expr(self.pre_only):
            for wd in cutlass.range_constexpr(4):
                o0_pair = rw0[wd]
                o1_pair = rw1[wd]
                o2_pair = rw2[wd]
                o3_pair = rw3[wd]
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), o0_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(64 + wd * 4), o1_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(128 + wd * 4), o2_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(192 + wd * 4), o3_pair)
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        else:
            xw = _ld_global_evict_first_v4_u32(x_row_addr + boff, policy)
            for wd in cutlass.range_constexpr(4):
                x0, x1 = _bf16x2_to_f32x2(xw[wd])
                rin00, rin01 = _bf16x2_to_f32x2(rw0[wd])
                rin10, rin11 = _bf16x2_to_f32x2(rw1[wd])
                rin20, rin21 = _bf16x2_to_f32x2(rw2[wd])
                rin30, rin31 = _bf16x2_to_f32x2(rw3[wd])
                o0_pair = _pack_bf16_pair(
                    p0 * x0 + c00 * rin00 + c10 * rin10 + c20 * rin20 + c30 * rin30,
                    p0 * x1 + c00 * rin01 + c10 * rin11 + c20 * rin21 + c30 * rin31,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * x0 + c01 * rin00 + c11 * rin10 + c21 * rin20 + c31 * rin30,
                    p1 * x1 + c01 * rin01 + c11 * rin11 + c21 * rin21 + c31 * rin31,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * x0 + c02 * rin00 + c12 * rin10 + c22 * rin20 + c32 * rin30,
                    p2 * x1 + c02 * rin01 + c12 * rin11 + c22 * rin21 + c32 * rin31,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * x0 + c03 * rin00 + c13 * rin10 + c23 * rin20 + c33 * rin30,
                    p3 * x1 + c03 * rin01 + c13 * rin11 + c23 * rin21 + c33 * rin31,
                )
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), o0_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(64 + wd * 4), o1_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(128 + wd * 4), o2_pair)
                _st_shared_u32_mhc(sA_pack_base + Uint32(192 + wd * 4), o3_pair)
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        _st_global_cs_v4_u32(out_row_addr + boff, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        _st_global_cs_v4_u32(
            out_row_addr + row_bytes + boff, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(2) * row_bytes + boff,
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(3) * row_bytes + boff,
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        st_global_v4_u32(y_row_addr + boff, y_v[0], y_v[1], y_v[2], y_v[3])
        return sq_o, sq_y

    @cute.jit
    def _io_chunk_unaligned(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        a: cute.Tensor,
        row: Int32,
        localrow: Int32,
        h0: Int32,
        pack: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
    ):
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        for idx in cutlass.range_constexpr(8):
            h = h0 + Int32(idx)
            r0 = Float32(residual[row, 0, h])
            r1 = Float32(residual[row, 1, h])
            r2 = Float32(residual[row, 2, h])
            r3 = Float32(residual[row, 3, h])
            if const_expr(not self.pre_only):
                xv = Float32(x[row, h])
                b0 = (p0 * xv + c00 * r0 + c10 * r1 + c20 * r2 + c30 * r3).to(
                    cutlass.BFloat16
                )
                b1 = (p1 * xv + c01 * r0 + c11 * r1 + c21 * r2 + c31 * r3).to(
                    cutlass.BFloat16
                )
                b2 = (p2 * xv + c02 * r0 + c12 * r1 + c22 * r2 + c32 * r3).to(
                    cutlass.BFloat16
                )
                b3 = (p3 * xv + c03 * r0 + c13 * r1 + c23 * r2 + c33 * r3).to(
                    cutlass.BFloat16
                )
                r0, r1, r2, r3 = Float32(b0), Float32(b1), Float32(b2), Float32(b3)
            out[row, 0, h] = r0.to(cutlass.BFloat16)
            out[row, 1, h] = r1.to(cutlass.BFloat16)
            out[row, 2, h] = r2.to(cutlass.BFloat16)
            out[row, 3, h] = r3.to(cutlass.BFloat16)
            col = pack * Int32(8) + Int32(idx)
            a[localrow, col] = r0.to(cutlass.BFloat16)
            a[localrow, Int32(32) + col] = r1.to(cutlass.BFloat16)
            a[localrow, Int32(64) + col] = r2.to(cutlass.BFloat16)
            a[localrow, Int32(96) + col] = r3.to(cutlass.BFloat16)
            sq_o += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3
            yb = _contract_four(inc0, inc1, inc2, inc3, r0, r1, r2, r3).to(
                cutlass.BFloat16
            )
            y[row, h] = yb
            if const_expr(self.fuse_norm):
                yv = Float32(yb)
                sq_y += yv * yv
        return sq_o, sq_y

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        chunks_per_split = Int32(self.total_h_chunks) // active_splits
        h_chunk_start = split * chunks_per_split

        smem = utils.SmemAllocator()
        a = smem.allocate_tensor(
            cutlass.BFloat16,
            cute.make_layout((self.tile_m, 128), stride=(132, 1)),
            16,
        )
        b_raw = smem.allocate_tensor(Float32, cute.make_layout((2 * 24 * 128,)), 16)
        sA_base = shared_ptr_to_u32(a.iterator)
        sB_base = shared_ptr_to_u32(b_raw.iterator)

        localrow = tid >> Int32(2)
        pack = tid & Int32(3)
        io_row = tile * Int32(self.tile_m) + localrow
        sA_pack_base = sA_base + (localrow * Int32(264) + pack * Int32(16)).to(Uint32)

        inc0 = Float32(0.0)
        inc1 = Float32(0.0)
        inc2 = Float32(0.0)
        inc3 = Float32(0.0)
        p0 = Float32(0.0)
        p1 = Float32(0.0)
        p2 = Float32(0.0)
        p3 = Float32(0.0)
        c00 = Float32(0.0)
        c10 = Float32(0.0)
        c20 = Float32(0.0)
        c30 = Float32(0.0)
        c01 = Float32(0.0)
        c11 = Float32(0.0)
        c21 = Float32(0.0)
        c31 = Float32(0.0)
        c02 = Float32(0.0)
        c12 = Float32(0.0)
        c22 = Float32(0.0)
        c32 = Float32(0.0)
        c03 = Float32(0.0)
        c13 = Float32(0.0)
        c23 = Float32(0.0)
        c33 = Float32(0.0)
        if tid < Int32(self.io_threads) and io_row < tokens:
            inc0 = Float32(incoming[io_row, 0])
            inc1 = Float32(incoming[io_row, 1])
            inc2 = Float32(incoming[io_row, 2])
            inc3 = Float32(incoming[io_row, 3])
            if const_expr(not self.pre_only):
                p0 = Float32(post[io_row, 0])
                p1 = Float32(post[io_row, 1])
                p2 = Float32(post[io_row, 2])
                p3 = Float32(post[io_row, 3])
                c00 = Float32(comb[io_row, 0, 0])
                c10 = Float32(comb[io_row, 1, 0])
                c20 = Float32(comb[io_row, 2, 0])
                c30 = Float32(comb[io_row, 3, 0])
                c01 = Float32(comb[io_row, 0, 1])
                c11 = Float32(comb[io_row, 1, 1])
                c21 = Float32(comb[io_row, 2, 1])
                c31 = Float32(comb[io_row, 3, 1])
                c02 = Float32(comb[io_row, 0, 2])
                c12 = Float32(comb[io_row, 1, 2])
                c22 = Float32(comb[io_row, 2, 2])
                c32 = Float32(comb[io_row, 3, 2])
                c03 = Float32(comb[io_row, 0, 3])
                c13 = Float32(comb[io_row, 1, 3])
                c23 = Float32(comb[io_row, 2, 3])
                c33 = Float32(comb[io_row, 3, 3])

        row_bytes = Int64(self.hidden * 2)
        x_row_addr = get_ptr_as_int64(x, Int64(io_row) * Int64(self.hidden))
        res_row_addr = get_ptr_as_int64(
            residual, Int64(io_row) * Int64(4 * self.hidden)
        )
        out_row_addr = get_ptr_as_int64(out, Int64(io_row) * Int64(4 * self.hidden))
        y_row_addr = get_ptr_as_int64(y, Int64(io_row) * Int64(self.hidden))
        aligned16 = (
            (
                get_ptr_as_int64(x, Int64(0))
                | get_ptr_as_int64(residual, Int64(0))
                | get_ptr_as_int64(out, Int64(0))
                | get_ptr_as_int64(y, Int64(0))
            )
            & Int64(15)
        ) == Int64(0)
        policy = create_l2_evict_first_policy()

        total = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((4,)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)
        row_sq_out = Float32(0.0)
        row_sq_y = Float32(0.0)

        group = lane >> Int32(2)
        sub = lane & Int32(3)
        row0 = (warp // Int32(3)) * Int32(16) + group
        row1 = row0 + Int32(8)
        mix = (warp % Int32(3)) * Int32(8) + group
        mix_swz = mix & Int32(7)

        # Prologue: prefetch chunk 0 of fn into stage 0 while threads prepare chunk 0 I/O.
        self._load_fn_stage(fn, sB_base, Int32(0), h_chunk_start * Int32(32), tid)
        cute.arch.cp_async_commit_group()

        for c_iter in range(chunks_per_split):
            cur_stage = c_iter & Int32(1)
            nxt_stage = cur_stage ^ Int32(1)
            hbase = (h_chunk_start + c_iter) * Int32(32)
            if tid < Int32(self.io_threads):
                sq_o = Float32(0.0)
                sq_y = Float32(0.0)
                if io_row < tokens:
                    if aligned16:
                        boff = Int64(hbase + pack * Int32(8)) * Int64(2)
                        sq_o, sq_y = self._io_chunk_aligned16(
                            x_row_addr,
                            res_row_addr,
                            out_row_addr,
                            y_row_addr,
                            row_bytes,
                            boff,
                            sA_pack_base,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            policy,
                        )
                    else:
                        sq_o, sq_y = self._io_chunk_unaligned(
                            x,
                            residual,
                            out,
                            y,
                            a,
                            io_row,
                            localrow,
                            hbase + pack * Int32(8),
                            pack,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                        )
                    row_sq_out += sq_o
                    row_sq_y += sq_y
                else:
                    for wd in cutlass.range_constexpr(4):
                        _st_shared_u32_mhc(sA_pack_base + Uint32(wd * 4), Uint32(0))
                        _st_shared_u32_mhc(
                            sA_pack_base + Uint32(64 + wd * 4), Uint32(0)
                        )
                        _st_shared_u32_mhc(
                            sA_pack_base + Uint32(128 + wd * 4), Uint32(0)
                        )
                        _st_shared_u32_mhc(
                            sA_pack_base + Uint32(192 + wd * 4), Uint32(0)
                        )

            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if c_iter + Int32(1) < chunks_per_split:
                self._load_fn_stage(
                    fn,
                    sB_base,
                    nxt_stage,
                    (h_chunk_start + c_iter + Int32(1)) * Int32(32),
                    tid,
                )
                cute.arch.cp_async_commit_group()

            b_row_base = sB_base.to(Int32) + cur_stage * Int32(12288) + mix * Int32(512)
            sub_bytes = sub << Int32(2)
            for kk in cutlass.range_constexpr(16):
                k0 = Int32(kk * 8) + sub
                k1 = k0 + Int32(4)
                a0 = f32_to_raw_bits(Float32(a[row0, k0]))
                a1 = f32_to_raw_bits(Float32(a[row1, k0]))
                a2 = f32_to_raw_bits(Float32(a[row0, k1]))
                a3 = f32_to_raw_bits(Float32(a[row1, k1]))
                swz0 = Int32(kk * 2) ^ mix_swz
                swz1 = Int32(kk * 2 + 1) ^ mix_swz
                b0 = _ld_shared_f32_mhc(b_row_base + (swz0 << Int32(4)) + sub_bytes)
                b1 = _ld_shared_f32_mhc(b_row_base + (swz1 << Int32(4)) + sub_bytes)
                h0 = f32_to_tf32_bits(b0)
                h1 = f32_to_tf32_bits(b1)
                d0, d1, d2, d3 = tf32_mma_m16n8k8_f32(
                    hi[0], hi[1], hi[2], hi[3], a0, a1, a2, a3, h0, h1
                )
                l0, l1, l2, l3 = tf32_mma_m16n8k8_f32(
                    lo[0],
                    lo[1],
                    lo[2],
                    lo[3],
                    a0,
                    a1,
                    a2,
                    a3,
                    _tf32_residual_bits(b0, h0),
                    _tf32_residual_bits(b1, h1),
                )
                hi[0], hi[1], hi[2], hi[3] = d0, d1, d2, d3
                lo[0], lo[1], lo[2], lo[3] = l0, l1, l2, l3
                if const_expr(kk % 4 == 3):
                    for j in cutlass.range_constexpr(4):
                        total[j] += hi[j] + lo[j]
                        hi[j], lo[j] = Float32(0.0), Float32(0.0)
            cute.arch.sync_threads()

        n0 = (warp % Int32(3)) * Int32(8) + sub * Int32(2)
        if tile * Int32(self.tile_m) + row0 < tokens:
            partials[tile * Int32(self.tile_m) + row0, split, n0 + Int32(1)] = total[0]
            partials[tile * Int32(self.tile_m) + row0, split, n0 + Int32(2)] = total[1]
        if tile * Int32(self.tile_m) + row1 < tokens:
            partials[tile * Int32(self.tile_m) + row1, split, n0 + Int32(1)] = total[2]
            partials[tile * Int32(self.tile_m) + row1, split, n0 + Int32(2)] = total[3]

        if tid < Int32(self.io_threads):
            row_sq_out += _shfl_xor_f32_mhc(row_sq_out, 1)
            row_sq_out += _shfl_xor_f32_mhc(row_sq_out, 2)
            if const_expr(self.fuse_norm):
                row_sq_y += _shfl_xor_f32_mhc(row_sq_y, 1)
                row_sq_y += _shfl_xor_f32_mhc(row_sq_y, 2)
            if pack == Int32(0) and io_row < tokens:
                partials[io_row, split, 0] = row_sq_out
                if const_expr(self.fuse_norm):
                    partials[io_row, split, 25] = row_sq_y

        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _Sm89W12bFusedPartial:
    """Wave 12B SM89 BF16-TC full-cache-line fused mHC partial kernel.

    Fixes all four bottlenecks observed in Wave 11 (_Sm89FusedPartial):
    1. H_CHUNK = 64 BF16 (128 B = exact full cache line per row per stream),
       eliminating the 2x DRAM over-read caused by H_CHUNK=32 L2::128B+evict_first.
    2. 4 warps (128 threads) with 100% active threads in both I/O and MMA phases
       (2 M-warps x 2 K-warps for tile_m=32; 1 M-warp x 4 K-warps for tile_m=16).
    3. 2x compensated BF16 MMA (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32,
       165 TF peak / 82.5 TF compensated = 2x over 2x TF32) fed by conflict-free
       XOR-swizzled ldmatrix.m8n8.x4.b16 (sA) + ld.shared.v2.u32 (sB).
    4. Compact 31 KiB SMEM (16 KiB sA + 12 KiB 2-stage per-stream sB + 3 KiB sCoeff)
       -> 3 CTAs/SM (342 resident CTAs on 114-SM AD102) with adaptive splits
       targeting 224..320 CTAs (1 single resident wave) across M=128..4096.
    """

    def __init__(self, hidden: int, pre_only: bool, tile_m: int, fuse_norm: bool):
        self.hidden = int(hidden)
        self.pre_only = bool(pre_only)
        self.tile_m = int(tile_m)
        self.fuse_norm = bool(fuse_norm)
        self.total_h_chunks = self.hidden // 64
        self.num_warps = 4
        self.num_threads = 128
        self.rows_per_thread = self.tile_m // 16  # 2 for tile_m=32, 1 for tile_m=16
        self.k_iters_per_stream = 2 if self.tile_m == 32 else 1
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = _sm89_w12b_active_splits(tokens, self.tile_m, self.hidden)
        grid_m = (tokens + Int32(self.tile_m - 1)) // Int32(self.tile_m)
        self.kernel(
            x,
            residual,
            post,
            comb,
            fn,
            incoming,
            out,
            y,
            partials,
            tokens,
            active_splits,
        ).launch(
            grid=(grid_m, active_splits, 1),
            block=(self.num_threads, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _load_fn_stream(
        self,
        fn: cute.Tensor,
        sB_base: Int32,
        stage: Int32,
        hbase: Int32,
        s_idx: Int32,
        tid: Int32,
    ):
        # 24 mixes x 16 16B chunks = 384 chunks across 128 threads = 3 chunks/thread.
        stage_base = sB_base + stage * Int32(6144)
        stream_off = Int64(s_idx) * Int64(self.hidden)
        for i in cutlass.range_constexpr(3):
            chunk_idx = Int32(i * 128) + tid
            mix = chunk_idx >> Int32(4)
            k_chunk = chunk_idx & Int32(15)
            src = (
                Int64(mix) * Int64(4 * self.hidden)
                + stream_off
                + Int64(hbase + (k_chunk << Int32(2)))
            )
            swz_chunk = k_chunk ^ ((mix & Int32(3)) << Int32(1))
            dst = stage_base + mix * Int32(256) + (swz_chunk << Int32(4))
            address = get_ptr_as_int64(fn, src)
            if (address & Int64(15)) == Int64(0):
                cp_async4_shared_global(dst, address)
            else:
                for part in cutlass.range_constexpr(4):
                    cp_async_u32_shared_global(
                        dst + Int32(part * 4), address + Int64(part * 4)
                    )

    @cute.jit
    def _io_row_aligned16(
        self,
        x_row_addr: Int64,
        res_row_addr: Int64,
        out_row_addr: Int64,
        y_row_addr: Int64,
        row_bytes: Int64,
        boff: Int64,
        sA_row_pack_addr: Int32,
        sA_stream_bytes: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
        policy: cutlass.Uint64,
    ):
        rw0 = _ld_global_evict_first_v4_u32(res_row_addr + boff, policy)
        rw1 = _ld_global_evict_first_v4_u32(res_row_addr + row_bytes + boff, policy)
        rw2 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(2) * row_bytes + boff, policy
        )
        rw3 = _ld_global_evict_first_v4_u32(
            res_row_addr + Int64(3) * row_bytes + boff, policy
        )
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        y_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        if const_expr(self.pre_only):
            for wd in cutlass.range_constexpr(4):
                o0_pair = rw0[wd]
                o1_pair = rw1[wd]
                o2_pair = rw2[wd]
                o3_pair = rw3[wd]
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        else:
            xw = _ld_global_evict_first_v4_u32(x_row_addr + boff, policy)
            for wd in cutlass.range_constexpr(4):
                x0, x1 = _bf16x2_to_f32x2(xw[wd])
                rin00, rin01 = _bf16x2_to_f32x2(rw0[wd])
                rin10, rin11 = _bf16x2_to_f32x2(rw1[wd])
                rin20, rin21 = _bf16x2_to_f32x2(rw2[wd])
                rin30, rin31 = _bf16x2_to_f32x2(rw3[wd])
                o0_pair = _pack_bf16_pair(
                    p0 * x0 + c00 * rin00 + c10 * rin10 + c20 * rin20 + c30 * rin30,
                    p0 * x1 + c00 * rin01 + c10 * rin11 + c20 * rin21 + c30 * rin31,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * x0 + c01 * rin00 + c11 * rin10 + c21 * rin20 + c31 * rin30,
                    p1 * x1 + c01 * rin01 + c11 * rin11 + c21 * rin21 + c31 * rin31,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * x0 + c02 * rin00 + c12 * rin10 + c22 * rin20 + c32 * rin30,
                    p2 * x1 + c02 * rin01 + c12 * rin11 + c22 * rin21 + c32 * rin31,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * x0 + c03 * rin00 + c13 * rin10 + c23 * rin20 + c33 * rin30,
                    p3 * x1 + c03 * rin01 + c13 * rin11 + c23 * rin21 + c33 * rin31,
                )
                o0_v[wd] = o0_pair
                o1_v[wd] = o1_pair
                o2_v[wd] = o2_pair
                o3_v[wd] = o3_pair
                r00, r01 = _bf16x2_to_f32x2(o0_pair)
                r10, r11 = _bf16x2_to_f32x2(o1_pair)
                r20, r21 = _bf16x2_to_f32x2(o2_pair)
                r30, r31 = _bf16x2_to_f32x2(o3_pair)
                sq_o += (
                    r00 * r00
                    + r01 * r01
                    + r10 * r10
                    + r11 * r11
                    + r20 * r20
                    + r21 * r21
                    + r30 * r30
                    + r31 * r31
                )
                yp = _pack_bf16_pair(
                    _contract_four(inc0, inc1, inc2, inc3, r00, r10, r20, r30),
                    _contract_four(inc0, inc1, inc2, inc3, r01, r11, r21, r31),
                )
                y_v[wd] = yp
                if const_expr(self.fuse_norm):
                    yl, yh = _bf16x2_to_f32x2(yp)
                    sq_y += yl * yl + yh * yh
        st_shared_v4_u32(sA_row_pack_addr, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(2),
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(3),
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        _st_global_cs_v4_u32(out_row_addr + boff, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        _st_global_cs_v4_u32(
            out_row_addr + row_bytes + boff, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(2) * row_bytes + boff,
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        _st_global_cs_v4_u32(
            out_row_addr + Int64(3) * row_bytes + boff,
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        st_global_v4_u32(y_row_addr + boff, y_v[0], y_v[1], y_v[2], y_v[3])
        return sq_o, sq_y

    @cute.jit
    def _io_row_unaligned(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        row: Int32,
        h0: Int32,
        sA_row_pack_addr: Int32,
        sA_stream_bytes: Int32,
        p0: Float32,
        p1: Float32,
        p2: Float32,
        p3: Float32,
        c00: Float32,
        c10: Float32,
        c20: Float32,
        c30: Float32,
        c01: Float32,
        c11: Float32,
        c21: Float32,
        c31: Float32,
        c02: Float32,
        c12: Float32,
        c22: Float32,
        c32: Float32,
        c03: Float32,
        c13: Float32,
        c23: Float32,
        c33: Float32,
        inc0: Float32,
        inc1: Float32,
        inc2: Float32,
        inc3: Float32,
    ):
        o0_v = cute.make_rmem_tensor((4,), Uint32)
        o1_v = cute.make_rmem_tensor((4,), Uint32)
        o2_v = cute.make_rmem_tensor((4,), Uint32)
        o3_v = cute.make_rmem_tensor((4,), Uint32)
        sq_o = Float32(0.0)
        sq_y = Float32(0.0)
        for wd in cutlass.range_constexpr(4):
            ha = h0 + Int32(wd * 2)
            hb = ha + Int32(1)
            r0a = Float32(residual[row, 0, ha])
            r1a = Float32(residual[row, 1, ha])
            r2a = Float32(residual[row, 2, ha])
            r3a = Float32(residual[row, 3, ha])
            r0b = Float32(residual[row, 0, hb])
            r1b = Float32(residual[row, 1, hb])
            r2b = Float32(residual[row, 2, hb])
            r3b = Float32(residual[row, 3, hb])
            if const_expr(not self.pre_only):
                xa = Float32(x[row, ha])
                xb = Float32(x[row, hb])
                o0_pair = _pack_bf16_pair(
                    p0 * xa + c00 * r0a + c10 * r1a + c20 * r2a + c30 * r3a,
                    p0 * xb + c00 * r0b + c10 * r1b + c20 * r2b + c30 * r3b,
                )
                o1_pair = _pack_bf16_pair(
                    p1 * xa + c01 * r0a + c11 * r1a + c21 * r2a + c31 * r3a,
                    p1 * xb + c01 * r0b + c11 * r1b + c21 * r2b + c31 * r3b,
                )
                o2_pair = _pack_bf16_pair(
                    p2 * xa + c02 * r0a + c12 * r1a + c22 * r2a + c32 * r3a,
                    p2 * xb + c02 * r0b + c12 * r1b + c22 * r2b + c32 * r3b,
                )
                o3_pair = _pack_bf16_pair(
                    p3 * xa + c03 * r0a + c13 * r1a + c23 * r2a + c33 * r3a,
                    p3 * xb + c03 * r0b + c13 * r1b + c23 * r2b + c33 * r3b,
                )
            else:
                o0_pair = _pack_bf16_pair(r0a, r0b)
                o1_pair = _pack_bf16_pair(r1a, r1b)
                o2_pair = _pack_bf16_pair(r2a, r2b)
                o3_pair = _pack_bf16_pair(r3a, r3b)
            o0_v[wd] = o0_pair
            o1_v[wd] = o1_pair
            o2_v[wd] = o2_pair
            o3_v[wd] = o3_pair
            r0a, r0b = _bf16x2_to_f32x2(o0_pair)
            r1a, r1b = _bf16x2_to_f32x2(o1_pair)
            r2a, r2b = _bf16x2_to_f32x2(o2_pair)
            r3a, r3b = _bf16x2_to_f32x2(o3_pair)
            out[row, 0, ha] = r0a.to(cutlass.BFloat16)
            out[row, 0, hb] = r0b.to(cutlass.BFloat16)
            out[row, 1, ha] = r1a.to(cutlass.BFloat16)
            out[row, 1, hb] = r1b.to(cutlass.BFloat16)
            out[row, 2, ha] = r2a.to(cutlass.BFloat16)
            out[row, 2, hb] = r2b.to(cutlass.BFloat16)
            out[row, 3, ha] = r3a.to(cutlass.BFloat16)
            out[row, 3, hb] = r3b.to(cutlass.BFloat16)
            sq_o += (
                r0a * r0a
                + r0b * r0b
                + r1a * r1a
                + r1b * r1b
                + r2a * r2a
                + r2b * r2b
                + r3a * r3a
                + r3b * r3b
            )
            ya = _contract_four(inc0, inc1, inc2, inc3, r0a, r1a, r2a, r3a).to(
                cutlass.BFloat16
            )
            yb = _contract_four(inc0, inc1, inc2, inc3, r0b, r1b, r2b, r3b).to(
                cutlass.BFloat16
            )
            y[row, ha] = ya
            y[row, hb] = yb
            if const_expr(self.fuse_norm):
                yaf = Float32(ya)
                ybf = Float32(yb)
                sq_y += yaf * yaf + ybf * ybf
        st_shared_v4_u32(sA_row_pack_addr, o0_v[0], o0_v[1], o0_v[2], o0_v[3])
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes, o1_v[0], o1_v[1], o1_v[2], o1_v[3]
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(2),
            o2_v[0],
            o2_v[1],
            o2_v[2],
            o2_v[3],
        )
        st_shared_v4_u32(
            sA_row_pack_addr + sA_stream_bytes * Int32(3),
            o3_v[0],
            o3_v[1],
            o3_v[2],
            o3_v[3],
        )
        return sq_o, sq_y

    @cute.jit
    def _mma_stream(
        self,
        sA_base: Int32,
        sB_stage_base: Int32,
        s_idx: Int32,
        m_base: Int32,
        k_tile_start: Int32,
        lane: Int32,
        group: Int32,
        sub: Int32,
        hi: cute.Tensor,
        lo: cute.Tensor,
    ):
        sA_stream_off = s_idx * Int32(self.tile_m * 128)
        ldm_row = m_base + (lane & Int32(15))
        ldm_row_off = sA_stream_off + ldm_row * Int32(128)
        ldm_row_swz = ldm_row & Int32(7)
        ldm_lane_hi = lane >> Int32(4)
        b_mix_swz = (group & Int32(3)) << Int32(1)
        b_sub_chunk = sub >> Int32(1)
        b_half_off = (sub & Int32(1)) << Int32(3)
        for ki in cutlass.range_constexpr(self.k_iters_per_stream):
            k_tile = k_tile_start + Int32(ki)
            ldm_pack = (k_tile << Int32(1)) + ldm_lane_hi
            ldm_swz = ldm_pack ^ ldm_row_swz
            a0, a1, a2, a3 = ldmatrix_m8n8x4_b16(
                sA_base + ldm_row_off + (ldm_swz << Int32(4))
            )
            kc0 = (k_tile << Int32(2)) + b_sub_chunk
            kc1 = kc0 + Int32(2)
            swz0 = kc0 ^ b_mix_swz
            swz1 = kc1 ^ b_mix_swz
            off0 = (swz0 << Int32(4)) + b_half_off
            off1 = (swz1 << Int32(4)) + b_half_off
            for nt in cutlass.range_constexpr(3):
                mix_base = sB_stage_base + (Int32(nt * 8) + group) * Int32(256)
                u00, u01 = ld_shared_v2_u32(mix_base + off0)
                u10, u11 = ld_shared_v2_u32(mix_base + off1)
                b0_hi, b0_lo = _f32x2_to_bf16x2_split(u32_as_f32(u00), u32_as_f32(u01))
                b1_hi, b1_lo = _f32x2_to_bf16x2_split(u32_as_f32(u10), u32_as_f32(u11))
                h0, h1, h2, h3 = bf16_mma_m16n8k16_f32(
                    hi[nt, 0],
                    hi[nt, 1],
                    hi[nt, 2],
                    hi[nt, 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_hi,
                    b1_hi,
                )
                l0, l1, l2, l3 = bf16_mma_m16n8k16_f32(
                    lo[nt, 0],
                    lo[nt, 1],
                    lo[nt, 2],
                    lo[nt, 3],
                    a0,
                    a1,
                    a2,
                    a3,
                    b0_lo,
                    b1_lo,
                )
                hi[nt, 0], hi[nt, 1], hi[nt, 2], hi[nt, 3] = h0, h1, h2, h3
                lo[nt, 0], lo[nt, 1], lo[nt, 2], lo[nt, 3] = l0, l1, l2, l3

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        residual: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        fn: cute.Tensor,
        incoming: cute.Tensor,
        out: cute.Tensor,
        y: cute.Tensor,
        partials: cute.Tensor,
        tokens: Int32,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        tile, split, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)
        chunks_per_split = Int32(self.total_h_chunks) // active_splits
        h_chunk_start = split * chunks_per_split

        # Compact SMEM: sA (16 or 8 KiB) + sB (12 KiB) + sCoeff (3 or 1.5 KiB) <= 31 KiB -> 3 CTAs/SM.
        smem = utils.SmemAllocator()
        sA_raw = smem.allocate_tensor(
            cutlass.BFloat16, cute.make_layout((4 * self.tile_m * 64,)), 16
        )
        sB_raw = smem.allocate_tensor(Float32, cute.make_layout((2 * 24 * 64,)), 16)
        sCoeff = smem.allocate_tensor(
            Float32, cute.make_layout((self.tile_m, 24), stride=(24, 1)), 16
        )
        sA_base = shared_ptr_to_u32(sA_raw.iterator)
        sB_base = shared_ptr_to_u32(sB_raw.iterator)
        sA_stream_bytes = Int32(self.tile_m * 128)

        # Load per-row mHC coefficients once into sCoeff (zero spills across 2 rows/thread).
        coeff_row_local = tid >> Int32(2)
        coeff_col = tid & Int32(3)
        if coeff_row_local < Int32(self.tile_m):
            g_row = tile * Int32(self.tile_m) + coeff_row_local
            if g_row < tokens:
                sCoeff[coeff_row_local, coeff_col] = Float32(incoming[g_row, coeff_col])
                if const_expr(not self.pre_only):
                    sCoeff[coeff_row_local, Int32(4) + coeff_col] = Float32(
                        post[g_row, coeff_col]
                    )
                    sCoeff[coeff_row_local, Int32(8) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 0]
                    )
                    sCoeff[coeff_row_local, Int32(12) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 1]
                    )
                    sCoeff[coeff_row_local, Int32(16) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 2]
                    )
                    sCoeff[coeff_row_local, Int32(20) + coeff_col] = Float32(
                        comb[g_row, coeff_col, 3]
                    )
                else:
                    sCoeff[coeff_row_local, Int32(4) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(8) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(12) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(16) + coeff_col] = Float32(0.0)
                    sCoeff[coeff_row_local, Int32(20) + coeff_col] = Float32(0.0)
            else:
                for blk in cutlass.range_constexpr(6):
                    sCoeff[coeff_row_local, Int32(blk * 4) + coeff_col] = Float32(0.0)

        # Prologue: prefetch (chunk 0, stream 0) into sB stage 0 before barrier.
        self._load_fn_stream(
            fn, sB_base, Int32(0), h_chunk_start * Int32(64), Int32(0), tid
        )
        cute.arch.cp_async_commit_group()
        cute.arch.sync_threads()

        row_in_half = tid >> Int32(3)  # 0..15
        pack = tid & Int32(7)  # 0..7
        row_bytes = Int64(self.hidden * 2)
        aligned16 = (
            (
                get_ptr_as_int64(x, Int64(0))
                | get_ptr_as_int64(residual, Int64(0))
                | get_ptr_as_int64(out, Int64(0))
                | get_ptr_as_int64(y, Int64(0))
            )
            & Int64(15)
        ) == Int64(0)
        policy = create_l2_evict_first_policy()

        total = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        hi = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        lo = cute.make_rmem_tensor(cute.make_layout((3, 4), stride=(4, 1)), Float32)
        total.fill(0.0)
        hi.fill(0.0)
        lo.fill(0.0)

        row_sq_out = cute.make_rmem_tensor(
            cute.make_layout((self.rows_per_thread,)), Float32
        )
        row_sq_y = cute.make_rmem_tensor(
            cute.make_layout((self.rows_per_thread,)), Float32
        )
        row_sq_out.fill(0.0)
        row_sq_y.fill(0.0)

        group = lane >> Int32(2)
        sub = lane & Int32(3)
        if const_expr(self.tile_m == 32):
            m_warp = warp >> Int32(1)
            k_warp = warp & Int32(1)
            m_base = m_warp * Int32(16)
            k_tile_start = k_warp * Int32(2)
        else:
            m_warp = Int32(0)
            k_warp = warp
            m_base = Int32(0)
            k_tile_start = k_warp

        for c_iter in range(chunks_per_split):
            hbase = (h_chunk_start + c_iter) * Int32(64)
            boff = Int64(hbase + pack * Int32(8)) * Int64(2)
            # Full-cache-line I/O phase (overlaps sB[0] cp.async for (c_iter, s=0)).
            for rh in cutlass.range_constexpr(self.rows_per_thread):
                lrow = row_in_half + Int32(rh * 16)
                g_row = tile * Int32(self.tile_m) + lrow
                swz_pack = pack ^ (lrow & Int32(7))
                sA_rp = sA_base + lrow * Int32(128) + (swz_pack << Int32(4))
                if g_row < tokens:
                    inc0 = sCoeff[lrow, 0]
                    inc1 = sCoeff[lrow, 1]
                    inc2 = sCoeff[lrow, 2]
                    inc3 = sCoeff[lrow, 3]
                    p0 = sCoeff[lrow, 4]
                    p1 = sCoeff[lrow, 5]
                    p2 = sCoeff[lrow, 6]
                    p3 = sCoeff[lrow, 7]
                    c00 = sCoeff[lrow, 8]
                    c10 = sCoeff[lrow, 9]
                    c20 = sCoeff[lrow, 10]
                    c30 = sCoeff[lrow, 11]
                    c01 = sCoeff[lrow, 12]
                    c11 = sCoeff[lrow, 13]
                    c21 = sCoeff[lrow, 14]
                    c31 = sCoeff[lrow, 15]
                    c02 = sCoeff[lrow, 16]
                    c12 = sCoeff[lrow, 17]
                    c22 = sCoeff[lrow, 18]
                    c32 = sCoeff[lrow, 19]
                    c03 = sCoeff[lrow, 20]
                    c13 = sCoeff[lrow, 21]
                    c23 = sCoeff[lrow, 22]
                    c33 = sCoeff[lrow, 23]
                    sq_o = Float32(0.0)
                    sq_y = Float32(0.0)
                    if aligned16:
                        x_r = get_ptr_as_int64(x, Int64(g_row) * Int64(self.hidden))
                        res_r = get_ptr_as_int64(
                            residual, Int64(g_row) * Int64(4 * self.hidden)
                        )
                        out_r = get_ptr_as_int64(
                            out, Int64(g_row) * Int64(4 * self.hidden)
                        )
                        y_r = get_ptr_as_int64(y, Int64(g_row) * Int64(self.hidden))
                        sq_o, sq_y = self._io_row_aligned16(
                            x_r,
                            res_r,
                            out_r,
                            y_r,
                            row_bytes,
                            boff,
                            sA_rp,
                            sA_stream_bytes,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                            policy,
                        )
                    else:
                        sq_o, sq_y = self._io_row_unaligned(
                            x,
                            residual,
                            out,
                            y,
                            g_row,
                            hbase + pack * Int32(8),
                            sA_rp,
                            sA_stream_bytes,
                            p0,
                            p1,
                            p2,
                            p3,
                            c00,
                            c10,
                            c20,
                            c30,
                            c01,
                            c11,
                            c21,
                            c31,
                            c02,
                            c12,
                            c22,
                            c32,
                            c03,
                            c13,
                            c23,
                            c33,
                            inc0,
                            inc1,
                            inc2,
                            inc3,
                        )
                    row_sq_out[rh] = row_sq_out[rh] + sq_o
                    row_sq_y[rh] = row_sq_y[rh] + sq_y
                else:
                    z = Uint32(0)
                    st_shared_v4_u32(sA_rp, z, z, z, z)
                    st_shared_v4_u32(sA_rp + sA_stream_bytes, z, z, z, z)
                    st_shared_v4_u32(sA_rp + sA_stream_bytes * Int32(2), z, z, z, z)
                    st_shared_v4_u32(sA_rp + sA_stream_bytes * Int32(3), z, z, z, z)

            # Prefetch stream 1 into sB[1]; wait for stream 0 in sB[0].
            self._load_fn_stream(fn, sB_base, Int32(1), hbase, Int32(1), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 0 MMA (sB[0], sA[0]).
            self._mma_stream(
                sA_base,
                sB_base,
                Int32(0),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            cute.arch.sync_threads()

            # Prefetch stream 2 into sB[0]; wait for stream 1 in sB[1].
            self._load_fn_stream(fn, sB_base, Int32(0), hbase, Int32(2), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 1 MMA (sB[1], sA[1]).
            self._mma_stream(
                sA_base,
                sB_base + Int32(6144),
                Int32(1),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            cute.arch.sync_threads()

            # Prefetch stream 3 into sB[1]; wait for stream 2 in sB[0].
            self._load_fn_stream(fn, sB_base, Int32(1), hbase, Int32(3), tid)
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(1)
            cute.arch.sync_threads()

            # Stream 2 MMA (sB[0], sA[2]).
            self._mma_stream(
                sA_base,
                sB_base,
                Int32(2),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            cute.arch.sync_threads()

            # Prefetch (c_iter + 1, stream 0) into sB[0] if another chunk follows.
            if c_iter + Int32(1) < chunks_per_split:
                self._load_fn_stream(
                    fn,
                    sB_base,
                    Int32(0),
                    (h_chunk_start + c_iter + Int32(1)) * Int32(64),
                    Int32(0),
                    tid,
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
            else:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            # Stream 3 MMA (sB[1], sA[3]).
            self._mma_stream(
                sA_base,
                sB_base + Int32(6144),
                Int32(3),
                m_base,
                k_tile_start,
                lane,
                group,
                sub,
                hi,
                lo,
            )
            for nt in cutlass.range_constexpr(3):
                for j in cutlass.range_constexpr(4):
                    total[nt, j] = total[nt, j] + hi[nt, j] + lo[nt, j]
                    hi[nt, j] = Float32(0.0)
                    lo[nt, j] = Float32(0.0)
            cute.arch.sync_threads()

        # K-warp reduction reusing dead sA (0 extra SMEM bytes).
        row0 = m_base + group
        row1 = row0 + Int32(8)
        g_row0 = tile * Int32(self.tile_m) + row0
        g_row1 = tile * Int32(self.tile_m) + row1
        if const_expr(self.tile_m == 32):
            # 2 K-warps per M-warp: k_warp==1 writes to sA[m_warp], k_warp==0 sums & stores.
            if k_warp == Int32(1):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    _st_shared_f32_mhc(sA_base + off0, total[nt, 0])
                    _st_shared_f32_mhc(sA_base + off0 + Int32(4), total[nt, 1])
                    _st_shared_f32_mhc(sA_base + off1, total[nt, 2])
                    _st_shared_f32_mhc(sA_base + off1 + Int32(4), total[nt, 3])
            cute.arch.sync_threads()
            if k_warp == Int32(0):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    v0 = total[nt, 0] + _ld_shared_f32_mhc(sA_base + off0)
                    v1 = total[nt, 1] + _ld_shared_f32_mhc(sA_base + off0 + Int32(4))
                    v2 = total[nt, 2] + _ld_shared_f32_mhc(sA_base + off1)
                    v3 = total[nt, 3] + _ld_shared_f32_mhc(sA_base + off1 + Int32(4))
                    if g_row0 < tokens:
                        partials[g_row0, split, n0 + Int32(1)] = v0
                        partials[g_row0, split, n0 + Int32(2)] = v1
                    if g_row1 < tokens:
                        partials[g_row1, split, n0 + Int32(1)] = v2
                        partials[g_row1, split, n0 + Int32(2)] = v3
        else:
            # 4 K-warps for tile_m=16: k_warp in {1,2,3} write to sA[(k_warp-1)*16*24], k_warp==0 sums.
            if k_warp > Int32(0):
                kw_base = sA_base + (k_warp - Int32(1)) * Int32(16 * 24 * 4)
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    _st_shared_f32_mhc(kw_base + off0, total[nt, 0])
                    _st_shared_f32_mhc(kw_base + off0 + Int32(4), total[nt, 1])
                    _st_shared_f32_mhc(kw_base + off1, total[nt, 2])
                    _st_shared_f32_mhc(kw_base + off1 + Int32(4), total[nt, 3])
            cute.arch.sync_threads()
            if k_warp == Int32(0):
                for nt in cutlass.range_constexpr(3):
                    n0 = Int32(nt * 8) + sub * Int32(2)
                    off0 = (row0 * Int32(24) + n0) * Int32(4)
                    off1 = (row1 * Int32(24) + n0) * Int32(4)
                    v0 = total[nt, 0]
                    v1 = total[nt, 1]
                    v2 = total[nt, 2]
                    v3 = total[nt, 3]
                    for kw in cutlass.range_constexpr(3):
                        kw_base = sA_base + Int32(kw * 16 * 24 * 4)
                        v0 += _ld_shared_f32_mhc(kw_base + off0)
                        v1 += _ld_shared_f32_mhc(kw_base + off0 + Int32(4))
                        v2 += _ld_shared_f32_mhc(kw_base + off1)
                        v3 += _ld_shared_f32_mhc(kw_base + off1 + Int32(4))
                    if g_row0 < tokens:
                        partials[g_row0, split, n0 + Int32(1)] = v0
                        partials[g_row0, split, n0 + Int32(2)] = v1
                    if g_row1 < tokens:
                        partials[g_row1, split, n0 + Int32(1)] = v2
                        partials[g_row1, split, n0 + Int32(2)] = v3

        # Reduce row_sq_out / row_sq_y across the 8 packs (lanes 0..7 per row) via warp shuffles.
        for rh in cutlass.range_constexpr(self.rows_per_thread):
            sq_o = row_sq_out[rh]
            sq_o += _shfl_xor_f32_mhc(sq_o, 1)
            sq_o += _shfl_xor_f32_mhc(sq_o, 2)
            sq_o += _shfl_xor_f32_mhc(sq_o, 4)
            sq_y = row_sq_y[rh]
            if const_expr(self.fuse_norm):
                sq_y += _shfl_xor_f32_mhc(sq_y, 1)
                sq_y += _shfl_xor_f32_mhc(sq_y, 2)
                sq_y += _shfl_xor_f32_mhc(sq_y, 4)
            g_row = tile * Int32(self.tile_m) + row_in_half + Int32(rh * 16)
            if pack == Int32(0) and g_row < tokens:
                partials[g_row, split, 0] = sq_o
                if const_expr(self.fuse_norm):
                    partials[g_row, split, 25] = sq_y

        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class _Sm89FusedFinalize:
    """SM89 adaptive-split finalize: 5 warps (warp 0 Sinkhorn || warps 1..4 128-thread v4 norm)."""

    def __init__(
        self,
        hidden,
        rms_eps,
        hc_eps,
        norm_eps,
        sinkhorn_iters,
        fuse_norm,
        tile_m,
        w12b=False,
    ):
        self.hidden = int(hidden)
        self.rms_eps = rms_eps
        self.hc_eps = hc_eps
        self.norm_eps = norm_eps
        self.sinkhorn_iters = sinkhorn_iters
        self.fuse_norm = bool(fuse_norm)
        self.tile_m = int(tile_m)
        self.w12b = bool(w12b)
        self.num_warps = 5 if self.fuse_norm else 4
        self._use_pdl = _mhc_pdl_enabled()

    @cute.jit
    def __call__(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        tokens: Int32,
        stream: cuda.CUstream,
    ):
        active_splits = (
            _sm89_w12b_active_splits(tokens, self.tile_m, self.hidden)
            if const_expr(self.w12b)
            else _sm89_fused_active_splits(tokens, self.tile_m, self.hidden)
        )
        self.kernel(
            partials, scale, bias, norm, y, pre, post, comb, active_splits
        ).launch(
            grid=(tokens, 1, 1),
            block=(self.num_warps * 32, 1, 1),
            stream=stream,
            use_pdl=self._use_pdl,
        )

    @cute.jit
    def _norm_y_aligned16(
        self,
        y_row_base: Int64,
        norm_base: Int64,
        norm: cute.Tensor,
        norm_inv: Float32,
        ntid: Int32,
        nthreads: cutlass.Constexpr,
    ):
        total_packs = self.hidden // 8
        pack_iters = total_packs // nthreads
        outw = cute.make_rmem_tensor((4,), Uint32)
        for chunk in cutlass.range_constexpr(pack_iters):
            pack = Int32(chunk * nthreads) + ntid
            byte_off = Int64(pack) * Int64(16)
            yaddr = y_row_base + byte_off
            yw = ld_global_v4_u32(yaddr)
            if const_expr(norm.element_type == cutlass.BFloat16):
                ww = ld_global_v4_u32(norm_base + byte_off)
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(yw[wd])
                    w0, w1 = _bf16x2_to_f32x2(ww[wd])
                    outw[wd] = _pack_bf16_pair(v0 * norm_inv * w0, v1 * norm_inv * w1)
            else:
                wlo = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32))
                whi = ld_global_v4_u32(norm_base + Int64(pack) * Int64(32) + Int64(16))
                ws = (
                    u32_as_f32(wlo[0]),
                    u32_as_f32(wlo[1]),
                    u32_as_f32(wlo[2]),
                    u32_as_f32(wlo[3]),
                    u32_as_f32(whi[0]),
                    u32_as_f32(whi[1]),
                    u32_as_f32(whi[2]),
                    u32_as_f32(whi[3]),
                )
                for wd in cutlass.range_constexpr(4):
                    v0, v1 = _bf16x2_to_f32x2(yw[wd])
                    outw[wd] = _pack_bf16_pair(
                        v0 * norm_inv * ws[wd * 2], v1 * norm_inv * ws[wd * 2 + 1]
                    )
            st_global_v4_u32(yaddr, outw[0], outw[1], outw[2], outw[3])

    @cute.jit
    def _norm_y_unaligned(
        self,
        y: cute.Tensor,
        norm: cute.Tensor,
        row: Int32,
        norm_inv: Float32,
        ntid: Int32,
        nthreads: cutlass.Constexpr,
    ):
        for chunk in cutlass.range_constexpr(self.hidden // nthreads):
            col = Int32(chunk * nthreads) + ntid
            val = Float32(y[row, col]) * norm_inv * Float32(norm[col])
            y[row, col] = val.to(cutlass.BFloat16)

    @cute.kernel
    def kernel(
        self,
        partials: cute.Tensor,
        scale: cute.Tensor,
        bias: cute.Tensor,
        norm: cute.Tensor,
        y: cute.Tensor,
        pre: cute.Tensor,
        post: cute.Tensor,
        comb: cute.Tensor,
        active_splits: Int32,
    ):
        if const_expr(self._use_pdl):
            cute.arch.griddepcontrol_wait()
        row, _, _ = cute.arch.block_idx()
        tid = Int32(cute.arch.thread_idx()[0])
        lane = tid & Int32(31)
        warp = tid >> Int32(5)

        smem = utils.SmemAllocator()
        warp_partials = smem.allocate_tensor(
            Float32, cute.make_layout((self.num_warps, 32), stride=(32, 1)), 16
        )

        cols = 26 if const_expr(self.fuse_norm) else 25
        if lane < Int32(cols):
            acc = Float32(0.0)
            s = warp
            while s < active_splits:
                acc += Float32(partials[row, s, lane])
                s += Int32(self.num_warps)
            warp_partials[warp, lane] = acc
        cute.arch.sync_threads()

        if warp == Int32(0):
            value = Float32(0.0)
            if lane < Int32(25):
                for w in cutlass.range_constexpr(self.num_warps):
                    value += warp_partials[w, lane]
            square = Float32(cute.arch.shuffle_sync(value, Int32(0)))
            inv = cute.math.rsqrt(
                square / Float32(4 * self.hidden) + Float32(self.rms_eps), fastmath=True
            )
            prevalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(1)))
            postvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(5)))
            cvalue = Float32(cute.arch.shuffle_sync(value, lane + Int32(9)))
            if lane < Int32(4):
                pre[row, lane] = Float32(1.0) / (
                    Float32(1.0)
                    + cute.math.exp(
                        -(prevalue * inv * Float32(scale[0]) + Float32(bias[lane])),
                        fastmath=True,
                    )
                ) + Float32(self.hc_eps)
                post[row, lane] = Float32(2.0) / (
                    Float32(1.0)
                    + cute.math.exp(
                        -(
                            postvalue * inv * Float32(scale[1])
                            + Float32(bias[lane + Int32(4)])
                        ),
                        fastmath=True,
                    )
                )
            if lane < Int32(16):
                cvalue = cvalue * inv * Float32(scale[2]) + Float32(
                    bias[lane + Int32(8)]
                )
            rowmax = _warp_quad_allreduce_max(cvalue)
            cvalue = cute.math.exp(cvalue - rowmax, fastmath=True)
            rowsum = _warp_quad_allreduce_sum(cvalue)
            cvalue = cvalue * cute.arch.rcp_approx(rowsum) + Float32(self.hc_eps)
            colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
            cvalue *= cute.arch.rcp_approx(colsum)
            for _ in cutlass.range_constexpr(self.sinkhorn_iters - 1):
                rowsum = _warp_quad_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(rowsum)
                colsum = _warp_column4_allreduce_sum(cvalue) + Float32(self.hc_eps)
                cvalue *= cute.arch.rcp_approx(colsum)
            if lane < Int32(16):
                comb[row, lane // Int32(4), lane % Int32(4)] = cvalue
        elif const_expr(self.fuse_norm):
            sq = (
                warp_partials[lane, 25]
                if lane < Int32(self.num_warps)
                else Float32(0.0)
            )
            norm_sq = _warp_allreduce_sum(sq)
            norm_inv = cute.math.rsqrt(
                norm_sq / Float32(self.hidden) + Float32(self.norm_eps),
                fastmath=True,
            )
            ntid = tid - Int32(32)
            nthreads = (
                self.num_warps - 1
            ) * 32  # 128 threads -> 0% tail waste on 4096/5120/7168
            y_row_base = get_ptr_as_int64(y, Int64(0)) + Int64(row) * Int64(
                self.hidden * 2
            )
            norm_base = get_ptr_as_int64(norm, Int64(0))
            both_aligned16 = ((y_row_base | norm_base) & Int64(15)) == Int64(0)
            if both_aligned16:
                self._norm_y_aligned16(
                    y_row_base, norm_base, norm, norm_inv, ntid, nthreads
                )
            else:
                self._norm_y_unaligned(y, norm, Int32(row), norm_inv, ntid, nthreads)
        if const_expr(self._use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()
