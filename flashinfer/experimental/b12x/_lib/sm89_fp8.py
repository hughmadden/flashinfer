"""SM89 (Ada Lovelace) K32 block-scaled FP8 dense GEMM and GEMV kernels.

Ported from the proven RTX 4090 D SM89 CuTe-DSL kernels and adapted to index
b12x's native ``F8_128x4`` swizzled UE8M0 scale tensors (``scale_mma``)
directly for both activations and per-row weights, with zero changes required
to ``MXFP8LinearWeight`` or callers.

Every K32 step runs either:
- SM89 native ``mma.m16n8k32`` E4M3 MMA (``B12X_SM89_DENSE_MMA=fp8``, default;
  ~384 TFLOPS on RTX 4090 D), OR
- exact FP16-widened ``cvt.rn.f16x2.e4m3x2`` + 2x ``mma.m16n8k16.f32.f16``
  (``B12X_SM89_DENSE_MMA=f16``) for exact FP32 accumulation without Ada's
  13-bit FP8 tensor-core truncation.

Each K32 MMA partial is scaled in FP32 by ``2^(ea + eb - 254)`` per output
element (supporting arbitrary per-row ``[N, K/32]`` weight scales as well as
replicated 32x32 block scales) and accumulated in FP32.
"""

from __future__ import annotations

import os
from typing import Callable, Optional, Type

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as cutlass_utils
import torch
from cutlass import Float32, Int32, Int64, Uint8, Uint32, Uint64, const_expr
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.dense_gemm.layout import (
    _require_dense_value,
    validate_quantized_c,
    validate_sm89_operands,
    validate_sm89_split,
)
from b12x._lib.intrinsics.constants import FLOAT8_E4M3_MAX
from b12x._lib.intrinsics.conversion import (
    cvt_e4m3x2_to_f16x2_pair,
    cvt_f32x4_to_e4m3x4,
    pow2_ceil_ue8m0,
    ue8m0_to_output_scale,
)
from b12x._lib.intrinsics.math import fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32_pred,
    ld_global_v4_u32,
    ld_shared_u32,
    ld_shared_v2_u32,
    ldmatrix_m8n8x4_b16,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_u64,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled
from b12x._lib.intrinsics.mma import (
    f16_mma_m16n8k16_f32,
    mma_m16n8k32_f32_e4m3,
)
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
)
from b12x._lib.utils.dtypes import cutlass_to_torch_dtype
from b12x._lib.utils.pointers import make_ptr


def sm89_dense_mma_mode() -> str:
    """Active SM89 dense MMA mode from ``B12X_SM89_DENSE_MMA`` (``fp8`` or ``f16``)."""
    mode = os.getenv("B12X_SM89_DENSE_MMA", "fp8").strip().lower()
    if mode not in ("fp8", "f16"):
        raise ValueError(f"B12X_SM89_DENSE_MMA must be 'fp8' or 'f16', got {mode!r}")
    return mode


def sm89_dense_w11c_enabled(w11c: Optional[bool] = None) -> bool:
    """Active Wave 11C SM89 dense GEMM toggle from ``B12X_SM89_DENSE_W11C`` (default True)."""
    if w11c is not None:
        return bool(w11c)
    raw = os.getenv("B12X_SM89_DENSE_W11C", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_SM89_DENSE_W11C must be a boolean (0/1/true/false), got {raw!r}"
    )


def sm89_dense_w13d_enabled(w13d: Optional[bool] = None) -> bool:
    """Active Wave 13D SM89 dense GEMM/GEMV toggle from ``B12X_SM89_W13D_DENSE`` (default True)."""
    if w13d is not None:
        return bool(w13d)
    raw = os.getenv("B12X_SM89_W13D_DENSE", "1").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_SM89_W13D_DENSE must be a boolean (0/1/true/false), got {raw!r}"
    )


def sm89_dense_w13d_splitk_mode() -> str:
    """Internal SM89 split-K mode from ``B12X_SM89_W13D_SPLITK`` (``auto``, ``0``, ``2``, ``4``)."""
    raw = os.getenv("B12X_SM89_W13D_SPLITK", "auto").strip().lower()
    if raw in ("", "auto", "1", "true", "on", "yes"):
        return "auto"
    if raw in ("0", "off", "false", "no", "none"):
        return "0"
    if raw in ("2", "4"):
        return raw
    raise ValueError(
        f"B12X_SM89_W13D_SPLITK must be 'auto', '0', '2', or '4', got {raw!r}"
    )


def select_sm89_w13d_tile(
    m: int, n: int, k: int, groups: int = 1, sm_count: int = 114
) -> tuple[int, int]:
    """Pick a wave-balanced, spill-free SM89 MXFP8 tile for ``(M, N, K, L)``."""
    m = max(int(m), 1)
    n = max(int(n), 1)
    k = max(int(k), 1)
    groups = max(int(groups), 1)
    sms = max(int(sm_count), 1)
    # Measured on RTX 4090 D: (16, 64) beats (32, 64)
    # on all 7 DS41 M=32 shapes (1.08x-1.50x) via gemv(<=16) + 16x64 GEMM(>16).
    if m <= 32:
        return (16, 64)
    # Ultra-wide N (e.g. q_b_full N=32768, engram N=25600): bm=128 minimizes B re-reads.
    if n >= 16384 and m >= 128:
        return (128, 64)
    # Large M >= 512: (64, 128) hits near-roofline (~329 TF) when K > 2048 and
    # spanning >= 4 waves; narrow-N shapes that under-occupy SMs at (64, 64)
    # (e.g. M=512, N=512 -> 64 < 114 CTAs) narrow to (32, 64) (>= 128 CTAs).
    if m >= 512:
        if (
            k > 2048
            and n >= 1024
            and ((m + 63) // 64) * ((n + 127) // 128) * groups >= 4 * sms
        ):
            return (64, 128)
        if ((m + 63) // 64) * ((n + 63) // 64) * groups < sms:
            return (32, 64)
        return (64, 64)
    ctas_64_64 = ((m + 63) // 64) * ((n + 63) // 64) * groups
    ctas_32_64 = ((m + 31) // 32) * ((n + 63) // 64) * groups
    ctas_16_64 = ((m + 15) // 16) * ((n + 63) // 64) * groups
    if m <= 64:
        if ctas_32_64 < sms:
            return (16, 64)
        if ctas_32_64 < int(1.6 * sms) and ctas_16_64 <= 4 * sms:
            return (16, 64)
        return (32, 64)
    if m <= 160:
        if ctas_64_64 < sms:
            if ctas_32_64 < sms:
                return (16, 64)
            return (32, 64)
        if ctas_64_64 < int(1.6 * sms) and ctas_32_64 <= 4 * sms:
            return (32, 64)
        return (64, 64)
    # M=161..511 narrow-N/long-K (e.g. M=224/256, N=1024/1792/2112, K=5120):
    # (64, 64) + internal Split-K2/4 beats (32, 64) by 1.34x-1.39x (34.8-45.1 us).
    if groups == 1 and m <= 256 and k >= 2048 and n <= 2560 and ctas_64_64 >= 32:
        return (64, 64)
    if ctas_64_64 < sms:
        if ctas_32_64 < sms:
            return (16, 64)
        return (32, 64)
    return (64, 64)


@dsl_user_op
def _ld_weight_v2_pred(address, pred, *, loc=None, ip=None):
    """8-byte weight load (no L1 allocate, 128B L2 fetch); zeros when ``pred`` is false."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.u32 $0, 0; mov.u32 $1, 0; "
        "@p ld.global.nc.L1::no_allocate.L2::128B.v2.u32 {$0, $1}, [$2]; }",
        "=r,=r,l,r",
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


@dsl_user_op
def _ld_act_v2_pred(address, pred, *, loc=None, ip=None):
    """8-byte activation load through L1; zeros when ``pred`` is false."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Int32(pred).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; setp.ne.b32 p, $3, 0; mov.u32 $0, 0; mov.u32 $1, 0; "
        "@p ld.global.nc.v2.u32 {$0, $1}, [$2]; }",
        "=r,=r,l,r",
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


@dsl_user_op
def _cp_async16_zfill(smem_addr, gmem_addr, live, *, loc=None, ip=None):
    """16-byte ``cp.async.cg`` that zero-fills (touching no gmem) when ``live`` is false."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(live).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .u32 n; setp.ne.b32 p, $2, 0; selp.u32 n, 16, 0, p; "
        "cp.async.cg.shared.global [$0], [$1], 16, n; }",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async16_uncond(smem_addr, gmem_addr, *, loc=None, ip=None):
    """Unconditional 16-byte ``cp.async.cg`` when dimensions are tile-aligned."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async4_zfill(smem_addr, gmem_addr, live, *, loc=None, ip=None):
    """4-byte ``cp.async.ca`` that zero-fills (touching no gmem) when ``live`` is false."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(live).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred p; .reg .u32 n; setp.ne.b32 p, $2, 0; selp.u32 n, 4, 0, p; "
        "cp.async.ca.shared.global [$0], [$1], 4, n; }",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _warp_sync(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "bar.warp.sync -1;",
        "~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_shared_u32(smem_addr, val, *, loc=None, ip=None) -> None:
    """4-byte shared-memory store (used for bank-conflict-free epilogue staging)."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.u32 [$0], $1;",
        "r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(smem_addr, *, loc=None, ip=None):
    """16-byte shared-memory vector load (memory-ordered across barriers)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r,~{memory}",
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
def _ld_global_nc_u16_pred(address, pred, *, loc=None, ip=None) -> Uint32:
    """Predicated 2-byte global load zero-extended to u32 (for 2B-aligned K%128==64 scales)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int64(address).ir_value(loc=loc, ip=ip),
                Int32(pred).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; .reg .u16 v; setp.ne.b32 p, $2, 0; mov.u16 v, 0; "
            "@p ld.global.nc.u16 v, [$1]; cvt.u32.u16 $0, v; }",
            "=r,l,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_u32(address, *, loc=None, ip=None) -> Uint32:
    """Coherent 4-byte global load (memory-ordered for in-place residual add)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.u32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_f32(address, *, loc=None, ip=None) -> Float32:
    """4-byte read-only FP32 global load (for Q-RoPE cos/sin epilogue)."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_nc_v4_f32(address, *, loc=None, ip=None):
    """16-byte global FP32 vector load (for Q-RoPE cos/sin epilogue)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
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
    )


@dsl_user_op
def _st_global_u8(gmem_addr, val, *, loc=None, ip=None) -> None:
    """1-byte global store (for MXFP8 UE8M0 scale outputs)."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .u16 v; cvt.u16.u32 v, $1; st.global.u8 [$0], v; }",
        "l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _add_bf16x2_f32(a_u32: Uint32, b_u32: Uint32) -> Uint32:
    """Add two packed BF16 pairs in FP32 and round back to BF16 (0-ULP)."""
    a0, a1 = bfloat2_to_float2_scaled(a_u32, Float32(1.0))
    b0, b1 = bfloat2_to_float2_scaled(b_u32, Float32(1.0))
    return _pack_bf16x2(a0 + b0, a1 + b1)


@cute.jit
def _rot_bf16x2_f32(w_u32: Uint32, cos_v: Float32, sin_v: Float32) -> Uint32:
    """Rotate one BF16 (even, odd) pair in FP32 and round back to BF16 (0-ULP)."""
    a_f, b_f = bfloat2_to_float2_scaled(w_u32, Float32(1.0))
    return _pack_bf16x2(a_f * cos_v - b_f * sin_v, a_f * sin_v + b_f * cos_v)


@dsl_user_op
def _st_global_v4_u32(gmem_addr, v0, v1, v2, v3, *, loc=None, ip=None) -> None:
    """16-byte coalesced global store for BF16/FP16 epilogue writeback."""
    llvm.inline_asm(
        None,
        [
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_u32(address, v0, v1, *, loc=None, ip=None) -> None:
    """8-byte vectorized global store (2 x uint32)."""
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.u32 [$0], {$1, $2};",
        "l,r,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_v2_f32(address, v0, v1, *, loc=None, ip=None) -> None:
    """8-byte vectorized global store (2 x float32)."""
    llvm.inline_asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Float32(v0).ir_value(loc=loc, ip=ip),
            Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v4_f32(address, *, loc=None, ip=None):
    """16-byte vectorized global load (4 x float32)."""
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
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


@dsl_user_op
def _pack_bf16x2(lo, hi, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values to one bf16x2 word (``lo`` in the low half)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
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
def _pack_f16x2(lo, hi, *, loc=None, ip=None) -> Uint32:
    """Two FP32 values to one f16x2 word (``lo`` in the low half)."""
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(lo).ir_value(loc=loc, ip=ip),
                Float32(hi).ir_value(loc=loc, ip=ip),
            ],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _pow2_product_f32(ea: Int32, eb: Int32, *, loc=None, ip=None) -> Float32:
    """Exact ``2^(ea - 127) * 2^(eb - 127)`` in FP32, clamped finite on underflow/overflow."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int32(ea).ir_value(loc=loc, ip=ip),
                Int32(eb).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p_lo, p_hi; .reg .s32 e; .reg .b32 bits; "
            "add.s32 e, $1, $2; "
            "sub.s32 e, e, 127; "
            "setp.le.s32 p_lo, e, 0; "
            "setp.ge.s32 p_hi, e, 255; "
            "selp.s32 e, 254, e, p_hi; "
            "shl.b32 bits, e, 23; "
            "selp.b32 bits, 0, bits, p_lo; "
            "mov.b32 $0, bits; }",
            "=f,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_byte_to_f32(word: Uint32, step: int, *, loc=None, ip=None) -> Float32:
    """Extract UE8M0 byte ``step`` (0..3) from ``word`` as exact FP32 power of 2.

    Maps ``e == 0`` to ``2^-127`` (``0x00400000``), ``1 <= e <= 254`` to
    ``2^(e - 127)`` (``e << 23``), and ``e == 255`` to NaN (``0x7FC00000``).
    Hoisting this once per ``mt``/``nt`` per K32
    substep lets the inner MMA loop compute exact power-of-2 products with a
    single FP32 ``mul.rn.f32`` instead of 7 INT32 instructions per output element.
    """
    bit_pos = 8 * int(step)
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p0, pnan; .reg .b32 e, bits; "
            f"bfe.u32 e, $1, {bit_pos}, 8; "
            "setp.eq.u32 p0, e, 0; "
            "setp.eq.u32 pnan, e, 255; "
            "shl.b32 bits, e, 23; "
            "selp.b32 bits, 0x00400000, bits, p0; "
            "selp.b32 bits, 0x7FC00000, bits, pnan; "
            "mov.b32 $0, bits; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ue8m0_byte_to_f32_fast(word: Uint32, step: int, *, loc=None, ip=None) -> Float32:
    """Bit-exact UE8M0 byte decode (``0 -> 2^-127``, ``255 -> NaN``).

    For any 8-bit unsigned exponent ``e`` shifted to IEEE-754 exponent bits
    ``23..30`` (masked with ``0x7f800000``), ``e == 0`` yields ``0`` while all
    ``e >= 1`` yield ``>= 0x00800000 > 0x00400000``, so ``max.u32(bits,
    0x00400000)`` handles byte 0 bit-identically to ``setp/selp``. Byte 255
    (``0x7f800000``) is mapped to qNaN (``0x7fc00000``) to match DSA/DMA.
    """
    st = int(step)
    if st == 0:
        shift_op = "shl.b32 bits, $1, 23;"
    elif st == 1:
        shift_op = "shl.b32 bits, $1, 15;"
    elif st == 2:
        shift_op = "shl.b32 bits, $1, 7;"
    else:
        shift_op = "shr.u32 bits, $1, 1;"
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Uint32(word).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 bits; .reg .pred p_ff; "
            f"{shift_op} "
            "and.b32 bits, bits, 0x7f800000; "
            "max.u32 bits, bits, 0x00400000; "
            "setp.eq.u32 p_ff, bits, 0x7f800000; "
            "selp.b32 bits, 0x7fc00000, bits, p_ff; "
            "mov.b32 $0, bits; }",
            "=f,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _mul_rn_f32(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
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
def _fma_rn_f32(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    """Exact single-instruction non-FTZ FP32 FMA (``a * b + c``)."""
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


@cute.jit
def _scale_byte(word: Uint32, step: int) -> Int32:
    return Int32((word >> Uint32(8 * step)) & Uint32(0xFF))


@cute.jit
def _f8_128x4_word_base_offset(
    grp: Int64,
    row: Int32,
    r_tiles: Int32,
    k_blocks4: cutlass.Constexpr[int],
) -> Int64:
    """Byte offset of the ``kb=0`` 4-byte UE8M0 scale word in ``F8_128x4`` layout.

    ``F8_128x4`` stores ``(32, 4, r_tiles, 4, k_blocks4, L)`` with byte strides
    ``(16, 4, k_blocks4 * 512, 1, 512, r_tiles * k_blocks4 * 512)``. For a fixed
    ``(grp, row)``, advancing ``kb`` by 1 always adds ``+512`` bytes.
    """
    tile_r = row >> Int32(7)
    r_in = row & Int32(127)
    return (grp * Int64(r_tiles) + Int64(tile_r)) * Int64(k_blocks4) * Int64(
        512
    ) + Int64((r_in & Int32(31)) * Int32(16) + (r_in >> Int32(5)) * Int32(4))


@cute.jit
def _mma_m16n8k32_e4m3_dispatch(
    d0: Float32,
    d1: Float32,
    d2: Float32,
    d3: Float32,
    a0: Uint32,
    a1: Uint32,
    a2: Uint32,
    a3: Uint32,
    b0: Uint32,
    b1: Uint32,
    use_f16_mma: cutlass.Constexpr[bool],
):
    """Run one 16x8x32 E4M3 MMA via native SM89 FP8 MMA or exact widened FP16 MMA."""
    if const_expr(not use_f16_mma):
        return mma_m16n8k32_f32_e4m3(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1)
    a0_lo, a0_hi = cvt_e4m3x2_to_f16x2_pair(a0)
    a1_lo, a1_hi = cvt_e4m3x2_to_f16x2_pair(a1)
    b0_lo, b0_hi = cvt_e4m3x2_to_f16x2_pair(b0)
    d0, d1, d2, d3 = f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a0_lo, a1_lo, a0_hi, a1_hi, b0_lo, b0_hi
    )
    a2_lo, a2_hi = cvt_e4m3x2_to_f16x2_pair(a2)
    a3_lo, a3_hi = cvt_e4m3x2_to_f16x2_pair(a3)
    b1_lo, b1_hi = cvt_e4m3x2_to_f16x2_pair(b1)
    return f16_mma_m16n8k16_f32(
        d0, d1, d2, d3, a2_lo, a3_lo, a2_hi, a3_hi, b1_lo, b1_hi
    )


class Sm89Block32Gemv:
    """SM89 K32 block-scaled W8A8 GEMV/small-batch projection over ``F8_128x4`` scales.

    Supports arbitrary ``N % 8 == 0``, ``K % 64 == 0``, per-row ``F8_128x4``
    weight scales, optional scalar ``alpha``, ``BFloat16``/``Float16``/``Float32``
    output, split-K slices in ``{1, 2, 4}``, optional fused BF16 residual /
    tail-64 Q-RoPE / MXFP8 ``quantize_c`` epilogues, and ``B12X_SM89_DENSE_MMA=fp8|f16``.
    """

    def __init__(
        self,
        n: int,
        k: int,
        *,
        groups: int = 1,
        max_rows: int = 16,
        warps: int = 8,
        col_groups: int = 1,
        slices: int = 1,
        c_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        alpha_is_one: bool = True,
        promote: bool = True,
        use_f16_mma: bool = False,
        quantize_c: bool = False,
        quantize_c_write_scale_rows: bool = True,
        has_residual: bool = False,
        rope_head_dim: int = 0,
        rope_dim: int = 0,
        rope_split: bool = False,
        rope_inverse: bool = False,
        w13d: Optional[bool] = None,
    ):
        self.n, self.k, self.groups = int(n), int(k), int(groups)
        self.slices = int(slices)
        self.c_dtype = c_dtype
        self.alpha_is_one = bool(alpha_is_one)
        self.promote = bool(promote)
        self.use_f16_mma = bool(use_f16_mma)
        self.quantize_c = bool(quantize_c)
        self.quantize_c_write_scale_rows = bool(quantize_c_write_scale_rows)
        self.has_residual = bool(has_residual)
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        self.rope_split = bool(rope_split)
        self.rope_inverse = bool(rope_inverse)
        self.w13d = sm89_dense_w13d_enabled(w13d)
        if self.slices not in (1, 2, 4) or (self.slices > 1 and self.groups != 1):
            raise ValueError("SM89 block-32 GEMV splits K 2 or 4 ways, ungrouped only")
        if self.n <= 0 or self.k <= 0 or self.groups <= 0:
            raise ValueError(
                f"SM89 block-32 GEMV requires positive N, K, and groups, "
                f"got N={self.n}, K={self.k}, groups={self.groups}"
            )
        if self.rope_dim < 0 or self.rope_head_dim < 0:
            raise ValueError(
                f"SM89 block-32 GEMV requires non-negative RoPE dimensions, "
                f"got rope_dim={self.rope_dim}, rope_head_dim={self.rope_head_dim}"
            )
        self.m_tiles = (int(max_rows) + 15) // 16
        self.col_groups = int(col_groups)
        self.cols = 8 * self.col_groups
        self.warps = int(warps)
        if self.warps <= 0 or self.col_groups <= 0:
            raise ValueError(
                f"SM89 block-32 GEMV requires positive warps and col_groups, "
                f"got warps={self.warps}, col_groups={self.col_groups}"
            )
        if self.quantize_c:
            if self.slices != 1 or self.c_dtype != cutlass.BFloat16:
                raise ValueError(
                    "SM89 GEMV quantize_c requires single-slice BF16 output"
                )
            if self.has_residual or self.rope_dim > 0:
                raise ValueError(
                    "SM89 GEMV quantize_c cannot combine with residual or RoPE"
                )
            if self.cols != 32 or self.n % 32 != 0 or (self.n * self.groups) % 128 != 0:
                raise ValueError(
                    "SM89 GEMV quantize_c requires cols=32, N%32==0, (N*L)%128==0"
                )
        if self.has_residual and (self.slices != 1 or self.c_dtype != cutlass.BFloat16):
            raise ValueError(
                "SM89 GEMV residual addend requires single-slice BF16 output"
            )
        if self.rope_dim > 0:
            if (
                self.slices != 1
                or self.c_dtype != cutlass.BFloat16
                or self.rope_dim != 64
                or self.rope_head_dim < 64
                or self.rope_head_dim % 64 != 0
                or self.n % self.rope_head_dim != 0
            ):
                raise ValueError(
                    "SM89 GEMV Q-RoPE epilogue requires single-slice BF16 output, "
                    "rope_dim=64, and rope_head_dim dividing N"
                )
        if self.n % 8 or self.k % 64:
            raise ValueError(
                f"SM89 block-32 GEMV needs N % 8 == 0 and K % 64 == 0, got N={self.n}, K={self.k}"
            )
        if not 1 <= self.m_tiles <= 6:
            raise ValueError("SM89 block-32 GEMV covers 1..96 rows")
        self.k_odd_64 = (self.k % 128) != 0
        self.n_ctas = (self.n + self.cols - 1) // self.cols
        self.n_tiles_128 = (self.n + 127) // 128
        self.blocks = (self.k + 127) // 128
        if self.blocks < self.slices:
            raise ValueError("SM89 block-32 GEMV needs at least one K block per slice")
        slice_blocks = -(-self.blocks // self.slices)
        self.trips = (slice_blocks + self.warps - 1) // self.warps
        self.tile_frags = self.col_groups * 4
        self.prefetch_all = self.m_tiles <= 2
        self.smem_slots = 2
        self.ring_bytes = 0
        if not self.prefetch_all:
            self.ring_bytes = self.warps * self.smem_slots * self.m_tiles * 1024

    def key(self) -> tuple:
        base = (
            "sm89_block32_gemv_f8_128x4",
            self.n,
            self.k,
            self.groups,
            self.m_tiles,
            self.col_groups,
            self.warps,
            self.slices,
            self.c_dtype.__name__,
            self.alpha_is_one,
            self.promote,
            self.use_f16_mma,
        )
        if self.quantize_c or self.has_residual or self.rope_dim > 0:
            base = base + (
                "epilogue_ext",
                self.quantize_c,
                self.quantize_c_write_scale_rows,
                self.has_residual,
                self.rope_head_dim,
                self.rope_dim,
                self.rope_split,
                self.rope_inverse,
            )
        if self.w13d:
            base = base + ("w13d", True)
        return base

    def _storage(self):
        class Storage:
            pass

        floats = max(self.warps * self.tile_frags * 32, self.ring_bytes // 4)
        ann = {
            "partial": cute.struct.Align[cute.struct.MemRange[Float32, floats], 128],
        }
        if self.quantize_c:
            ann["qbuf"] = cute.struct.Align[cute.struct.MemRange[Uint32, 256], 128]
        Storage.__annotations__ = ann
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        rope_cos_sin_ptr: cute.Pointer,
        m: Int32,
        sfa_linear: Int32,
        sfb_linear: Int32,
        current_stream: cuda.CUstream,
    ):
        self.kernel(
            a_ptr,
            b_ptr,
            sfa_ptr,
            sfb_ptr,
            c_ptr,
            quant_c_values_ptr,
            quant_c_scale_rows_ptr,
            quant_c_scale_mma_ptr,
            alpha_ptr,
            residual_ptr,
            rope_cos_sin_ptr,
            m,
            sfa_linear,
            sfb_linear,
        ).launch(
            grid=(self.n_ctas, self.groups, self.slices),
            block=(32 * self.warps, 1, 1),
            stream=current_stream,
        )

    @cute.jit
    def _ld_sf_word(self, addr: Int64, is_linear: Int32, block: Int32, live) -> Uint32:
        if const_expr(not self.k_odd_64):
            return ld_global_nc_u32_pred(addr, live)
        result = Uint32(0)
        if is_linear == Int32(0):
            w = ld_global_nc_u32_pred(addr, live)
            if block == Int32(self.blocks - 1):
                w = (w & Uint32(0xFFFF)) | Uint32(0x7F7F0000)
            result = w
        else:
            lo16 = _ld_global_nc_u16_pred(addr, live)
            hi16 = Uint32(0x7F7F)
            if block < Int32(self.blocks - 1):
                hi16 = _ld_global_nc_u16_pred(addr + Int64(2), live)
            result = (hi16 << Uint32(16)) | lo16
        return result

    @cute.jit
    def _load_weights(
        self, dest: cute.Tensor, w_rows: cute.Tensor, w_live: cute.Tensor, block: Int32
    ):
        k_byte = Int64(block) * Int64(128)
        for gi in cutlass.range_constexpr(self.col_groups):
            for s in cutlass.range_constexpr(4):
                live_s = (
                    w_live[gi] & ((block * Int32(128) + Int32(32 * s)) < Int32(self.k))
                    if const_expr(self.k_odd_64)
                    else w_live[gi]
                )
                lo, hi = _ld_weight_v2_pred(w_rows[gi] + k_byte + Int64(32 * s), live_s)
                dest[(gi * 4 + s) * 2] = lo
                dest[(gi * 4 + s) * 2 + 1] = hi

    @cute.jit
    def _load_words(
        self,
        s_dst: cute.Tensor,
        sa_rows: cute.Tensor,
        sb_c0_rows: cute.Tensor,
        sb_c1_rows: cute.Tensor,
        sa_kb_stride: Int64,
        sb_kb_stride: Int64,
        sfa_linear: Int32,
        sfb_linear: Int32,
        col_live: cute.Tensor,
        rows_live: cute.Tensor,
        block: Int32,
        tiles: int,
    ):
        if const_expr(not self.promote):
            return
        kb_off_a = Int64(block) * sa_kb_stride
        kb_off_b = Int64(block) * sb_kb_stride
        for gi in cutlass.range_constexpr(self.col_groups):
            s_dst[2 * gi] = self._ld_sf_word(
                sb_c0_rows[gi] + kb_off_b, sfb_linear, block, col_live[gi]
            )
            s_dst[2 * gi + 1] = self._ld_sf_word(
                sb_c1_rows[gi] + kb_off_b, sfb_linear, block, col_live[gi]
            )
        sa_base_idx = 2 * self.col_groups
        for mt in cutlass.range_constexpr(tiles):
            for half in cutlass.range_constexpr(2):
                idx = 2 * mt + half
                s_dst[sa_base_idx + idx] = self._ld_sf_word(
                    sa_rows[idx] + kb_off_a, sfa_linear, block, rows_live[idx]
                )

    @cute.jit
    def _load_words_tail(
        self,
        s_dst: cute.Tensor,
        sa_rows: cute.Tensor,
        sb_c0_rows: cute.Tensor,
        sb_c1_rows: cute.Tensor,
        sa_kb_stride: Int64,
        sb_kb_stride: Int64,
        sfa_linear: Int32,
        sfb_linear: Int32,
        col_live: cute.Tensor,
        tail: cute.Tensor,
        any_rows,
        block: Int32,
        tiles: int,
    ):
        if const_expr(not self.promote):
            return
        kb_off_a = Int64(block) * sa_kb_stride
        kb_off_b = Int64(block) * sb_kb_stride
        for gi in cutlass.range_constexpr(self.col_groups):
            live_c = col_live[gi] & any_rows
            s_dst[2 * gi] = self._ld_sf_word(
                sb_c0_rows[gi] + kb_off_b, sfb_linear, block, live_c
            )
            s_dst[2 * gi + 1] = self._ld_sf_word(
                sb_c1_rows[gi] + kb_off_b, sfb_linear, block, live_c
            )
        sa_base_idx = 2 * self.col_groups
        for mt in cutlass.range_constexpr(tiles):
            for half in cutlass.range_constexpr(2):
                idx = 2 * mt + half
                pred = any_rows
                if const_expr(mt == tiles - 1):
                    pred = tail[half]
                s_dst[sa_base_idx + idx] = self._ld_sf_word(
                    sa_rows[idx] + kb_off_a, sfa_linear, block, pred
                )

    @cute.jit
    def _load_act_step(
        self,
        a_dst: cute.Tensor,
        a_off: int,
        a_base: Int64,
        rows_live: cute.Tensor,
        g: Int32,
        block: Int32,
        st: int,
        tiles: int,
    ):
        k_byte = Int64(block) * Int64(128) + Int64(32 * st)
        k_live = (
            (block * Int32(128) + Int32(32 * st)) < Int32(self.k)
            if const_expr(self.k_odd_64)
            else cutlass.Boolean(1)
        )
        for mt in cutlass.range_constexpr(tiles):
            at = a_base + Int64(g + Int32(16 * mt)) * Int64(self.k) + k_byte
            f = a_off + mt * 4
            p0 = (
                rows_live[2 * mt] & k_live
                if const_expr(self.k_odd_64)
                else rows_live[2 * mt]
            )
            p1 = (
                rows_live[2 * mt + 1] & k_live
                if const_expr(self.k_odd_64)
                else rows_live[2 * mt + 1]
            )
            a_dst[f], a_dst[f + 2] = _ld_act_v2_pred(at, p0)
            a_dst[f + 1], a_dst[f + 3] = _ld_act_v2_pred(at + Int64(8 * self.k), p1)

    @cute.jit
    def _load_operands(
        self,
        w_dst: cute.Tensor,
        a_dst: cute.Tensor,
        s_dst: cute.Tensor,
        w_rows: cute.Tensor,
        w_live: cute.Tensor,
        a_base: Int64,
        sa_rows: cute.Tensor,
        sb_c0_rows: cute.Tensor,
        sb_c1_rows: cute.Tensor,
        sa_kb_stride: Int64,
        sb_kb_stride: Int64,
        sfa_linear: Int32,
        sfb_linear: Int32,
        col_live: cute.Tensor,
        rows_live: cute.Tensor,
        g: Int32,
        block: Int32,
        tiles: int,
    ):
        self._load_weights(w_dst, w_rows, w_live, block)
        self._load_words(
            s_dst,
            sa_rows,
            sb_c0_rows,
            sb_c1_rows,
            sa_kb_stride,
            sb_kb_stride,
            sfa_linear,
            sfb_linear,
            col_live,
            rows_live,
            block,
            tiles,
        )
        for st in cutlass.range_constexpr(4):
            self._load_act_step(
                a_dst, st * tiles * 4, a_base, rows_live, g, block, st, tiles
            )

    @cute.jit
    def _compute_tile(
        self,
        acc: cute.Tensor,
        w: cute.Tensor,
        act: cute.Tensor,
        words: cute.Tensor,
        st: int,
        mt: int,
        f: int = 0,
    ):
        sa_base_idx = 2 * self.col_groups
        fa_lo = Float32(1.0)
        fa_hi = Float32(1.0)
        if const_expr(self.promote):
            fa_lo = _ue8m0_byte_to_f32(words[sa_base_idx + 2 * mt], st)
            fa_hi = _ue8m0_byte_to_f32(words[sa_base_idx + 2 * mt + 1], st)
        for gi in cutlass.range_constexpr(self.col_groups):
            o = (mt * self.col_groups + gi) * 4
            if const_expr(self.promote):
                fb0 = _ue8m0_byte_to_f32(words[2 * gi], st)
                fb1 = _ue8m0_byte_to_f32(words[2 * gi + 1], st)
                s_lo0 = _mul_rn_f32(fa_lo, fb0)
                s_lo1 = _mul_rn_f32(fa_lo, fb1)
                s_hi0 = _mul_rn_f32(fa_hi, fb0)
                s_hi1 = _mul_rn_f32(fa_hi, fb1)
                zero = Float32(0.0)
                d0, d1, d2, d3 = _mma_m16n8k32_e4m3_dispatch(
                    zero,
                    zero,
                    zero,
                    zero,
                    act[f],
                    act[f + 1],
                    act[f + 2],
                    act[f + 3],
                    w[(gi * 4 + st) * 2],
                    w[(gi * 4 + st) * 2 + 1],
                    self.use_f16_mma,
                )
                acc[o] = _fma_rn_f32(d0, s_lo0, acc[o])
                acc[o + 1] = _fma_rn_f32(d1, s_lo1, acc[o + 1])
                acc[o + 2] = _fma_rn_f32(d2, s_hi0, acc[o + 2])
                acc[o + 3] = _fma_rn_f32(d3, s_hi1, acc[o + 3])
            else:
                acc[o], acc[o + 1], acc[o + 2], acc[o + 3] = (
                    _mma_m16n8k32_e4m3_dispatch(
                        acc[o],
                        acc[o + 1],
                        acc[o + 2],
                        acc[o + 3],
                        act[f],
                        act[f + 1],
                        act[f + 2],
                        act[f + 3],
                        w[(gi * 4 + st) * 2],
                        w[(gi * 4 + st) * 2 + 1],
                        self.use_f16_mma,
                    )
                )

    @cute.jit
    def _compute_step(
        self,
        acc: cute.Tensor,
        w: cute.Tensor,
        act: cute.Tensor,
        a_off: int,
        words: cute.Tensor,
        st: int,
        tiles: int,
    ):
        if const_expr(self.w13d and self.promote):
            # Wave 13D: hoist predicate-free 3-op UE8M0 weight-scale decode
            # outside the mt loop (halves decode work at M=17..32) and issue
            # MMA before scale FMULs to overlap FMUL latency under MMA.
            fb0 = cute.make_rmem_tensor(
                cute.make_layout((self.col_groups,), stride=(1,)), Float32
            )
            fb1 = cute.make_rmem_tensor(
                cute.make_layout((self.col_groups,), stride=(1,)), Float32
            )
            for gi in cutlass.range_constexpr(self.col_groups):
                fb0[gi] = _ue8m0_byte_to_f32_fast(words[2 * gi], st)
                fb1[gi] = _ue8m0_byte_to_f32_fast(words[2 * gi + 1], st)
            sa_base_idx = 2 * self.col_groups
            for mt in cutlass.range_constexpr(tiles):
                f = a_off + mt * 4
                fa_lo = _ue8m0_byte_to_f32_fast(words[sa_base_idx + 2 * mt], st)
                fa_hi = _ue8m0_byte_to_f32_fast(words[sa_base_idx + 2 * mt + 1], st)
                for gi in cutlass.range_constexpr(self.col_groups):
                    o = (mt * self.col_groups + gi) * 4
                    zero = Float32(0.0)
                    d0, d1, d2, d3 = _mma_m16n8k32_e4m3_dispatch(
                        zero,
                        zero,
                        zero,
                        zero,
                        act[f],
                        act[f + 1],
                        act[f + 2],
                        act[f + 3],
                        w[(gi * 4 + st) * 2],
                        w[(gi * 4 + st) * 2 + 1],
                        self.use_f16_mma,
                    )
                    s_lo0 = _mul_rn_f32(fa_lo, fb0[gi])
                    s_lo1 = _mul_rn_f32(fa_lo, fb1[gi])
                    s_hi0 = _mul_rn_f32(fa_hi, fb0[gi])
                    s_hi1 = _mul_rn_f32(fa_hi, fb1[gi])
                    acc[o] = _fma_rn_f32(d0, s_lo0, acc[o])
                    acc[o + 1] = _fma_rn_f32(d1, s_lo1, acc[o + 1])
                    acc[o + 2] = _fma_rn_f32(d2, s_hi0, acc[o + 2])
                    acc[o + 3] = _fma_rn_f32(d3, s_hi1, acc[o + 3])
        else:
            for mt in cutlass.range_constexpr(tiles):
                self._compute_tile(acc, w, act, words, st, mt, a_off + mt * 4)

    @cute.jit
    def _block_loop(
        self,
        acc: cute.Tensor,
        cur: cute.Tensor,
        nxt: cute.Tensor,
        w_rows: cute.Tensor,
        w_live: cute.Tensor,
        a_base: Int64,
        sa_rows: cute.Tensor,
        sb_c0_rows: cute.Tensor,
        sb_c1_rows: cute.Tensor,
        sa_kb_stride: Int64,
        sb_kb_stride: Int64,
        sfa_linear: Int32,
        sfb_linear: Int32,
        col_live: cute.Tensor,
        rows_live: cute.Tensor,
        g: Int32,
        warp_id: Int32,
        block_begin: Int32,
        block_end: Int32,
        tiles: int,
    ):
        per_block = self.col_groups * 8
        act_words = tiles * 16
        nwords = 2 * self.col_groups + 2 * tiles
        a_cur = cute.make_rmem_tensor(
            cute.make_layout((act_words,), stride=(1,)), Uint32
        )
        a_nxt = cute.make_rmem_tensor(
            cute.make_layout((act_words,), stride=(1,)), Uint32
        )
        s_cur = cute.make_rmem_tensor(cute.make_layout((nwords,), stride=(1,)), Uint32)
        s_nxt = cute.make_rmem_tensor(cute.make_layout((nwords,), stride=(1,)), Uint32)
        for i in cutlass.range_constexpr(act_words):
            a_cur[i] = Uint32(0)
            a_nxt[i] = Uint32(0)
        for i in cutlass.range_constexpr(nwords):
            s_cur[i] = Uint32(0)
            s_nxt[i] = Uint32(0)
        if block_begin + warp_id < block_end:
            self._load_operands(
                cur,
                a_cur,
                s_cur,
                w_rows,
                w_live,
                a_base,
                sa_rows,
                sb_c0_rows,
                sb_c1_rows,
                sa_kb_stride,
                sb_kb_stride,
                sfa_linear,
                sfb_linear,
                col_live,
                rows_live,
                g,
                block_begin + warp_id,
                tiles,
            )
        for trip in cutlass.range(self.trips, unroll=1):
            block = block_begin + warp_id + Int32(trip * self.warps)
            if block < block_end:
                if block + Int32(self.warps) < block_end:
                    self._load_operands(
                        nxt,
                        a_nxt,
                        s_nxt,
                        w_rows,
                        w_live,
                        a_base,
                        sa_rows,
                        sb_c0_rows,
                        sb_c1_rows,
                        sa_kb_stride,
                        sb_kb_stride,
                        sfa_linear,
                        sfb_linear,
                        col_live,
                        rows_live,
                        g,
                        block + Int32(self.warps),
                        tiles,
                    )
                for st in cutlass.range_constexpr(4):
                    self._compute_step(
                        acc, cur, a_cur, st * tiles * 4, s_cur, st, tiles
                    )
                for i in cutlass.range_constexpr(per_block):
                    cur[i] = nxt[i]
                for i in cutlass.range_constexpr(act_words):
                    a_cur[i] = a_nxt[i]
                for i in cutlass.range_constexpr(nwords):
                    s_cur[i] = s_nxt[i]

    @cute.jit
    def _issue_half(
        self,
        a_rows: Int64,
        smem: Int32,
        block: Int32,
        half: int,
        valid,
        tail: cute.Tensor,
        tiles: int,
    ):
        src = a_rows + Int64(block) * Int64(128) + Int64(64 * half)
        valid_h = (
            valid & ((block * Int32(128) + Int32(64 * half)) < Int32(self.k))
            if const_expr(self.k_odd_64)
            else valid
        )
        for rg in cutlass.range_constexpr(2 * tiles):
            live = valid_h
            if const_expr(rg >= 2 * tiles - 2):
                live = valid_h & tail[rg - (2 * tiles - 2)]
            _cp_async16_zfill(
                smem + Int32(rg * 8 * 64), src + Int64(rg * 8 * self.k), live
            )

    @cute.jit
    def _smem_loop(
        self,
        acc: cute.Tensor,
        w_rows: cute.Tensor,
        w_live: cute.Tensor,
        a_rows: Int64,
        sa_rows: cute.Tensor,
        sb_c0_rows: cute.Tensor,
        sb_c1_rows: cute.Tensor,
        sa_kb_stride: Int64,
        sb_kb_stride: Int64,
        sfa_linear: Int32,
        sfb_linear: Int32,
        col_live: cute.Tensor,
        ring_base: Int32,
        m: Int32,
        g: Int32,
        j: Int32,
        warp_id: Int32,
        block_begin: Int32,
        block_end: Int32,
        tiles: int,
        slots: int,
    ):
        cg = self.col_groups
        nwords = 2 * cg + 2 * tiles
        slot_bytes = tiles * 16 * 64
        ring_base = ring_base + warp_id * Int32(slots * slot_bytes)
        words_at = 3 if const_expr(tiles >= 5) else 2
        w_ring = cute.make_rmem_tensor(
            cute.make_layout((4 * cg * 2,), stride=(1,)), Uint32
        )
        s_cur = cute.make_rmem_tensor(cute.make_layout((nwords,), stride=(1,)), Uint32)
        s_nxt = cute.make_rmem_tensor(cute.make_layout((nwords,), stride=(1,)), Uint32)
        tail = cute.make_rmem_tensor(
            cute.make_layout((2,), stride=(1,)), cutlass.Boolean
        )
        tail_next = cute.make_rmem_tensor(
            cute.make_layout((2,), stride=(1,)), cutlass.Boolean
        )
        frag = cute.make_rmem_tensor(cute.make_layout((4,), stride=(1,)), Uint32)
        for half in cutlass.range_constexpr(2):
            tail[half] = g + Int32(16 * (tiles - 1) + 8 * half) < m
        for i in cutlass.range_constexpr(4 * cg * 2):
            w_ring[i] = Uint32(0)
        for i in cutlass.range_constexpr(nwords):
            s_cur[i] = Uint32(0)
            s_nxt[i] = Uint32(0)
        swz = (g >> Int32(1)) & Int32(1)
        copy_off = (
            g * Int32(64)
            + (((j >> Int32(1)) ^ swz) * Int32(32))
            + (j & Int32(1)) * Int32(16)
        )
        read_off0 = g * Int32(64) + swz * Int32(32) + j * Int32(8)
        read_off1 = g * Int32(64) + (swz ^ Int32(1)) * Int32(32) + j * Int32(8)
        first = block_begin + warp_id
        nhalves = Int32(2) * (
            (block_end - first + Int32(self.warps - 1)) // Int32(self.warps)
        )
        for q in cutlass.range_constexpr(slots - 1):
            self._issue_half(
                a_rows,
                ring_base + Int32(q * slot_bytes) + copy_off,
                cutlass.min(
                    first + Int32(self.warps * (q // 2)), Int32(self.blocks - 1)
                ),
                q % 2,
                Int32(q) < nhalves,
                tail,
                tiles,
            )
            cute.arch.cp_async_commit_group()
        if first < block_end:
            self._load_weights(w_ring, w_rows, w_live, first)
            self._load_words_tail(
                s_cur,
                sa_rows,
                sb_c0_rows,
                sb_c1_rows,
                sa_kb_stride,
                sb_kb_stride,
                sfa_linear,
                sfb_linear,
                col_live,
                tail,
                True,
                first,
                tiles,
            )
        for trip in cutlass.range(self.trips, unroll=1):
            block = first + Int32(trip * self.warps)
            if block < block_end:
                after = block + Int32(self.warps)
                more = after < block_end
                nb = cutlass.min(after, Int32(self.blocks - 1))
                for half in cutlass.range_constexpr(2):
                    tail_next[half] = tail[half] & more
                k_next = Int64(nb) * Int64(128)
                for half in cutlass.range_constexpr(2):
                    q = Int32(2) * Int32(trip) + Int32(half)
                    ahead_q = q + Int32(slots - 1)
                    ahead_block = cutlass.min(
                        first + (ahead_q >> Int32(1)) * Int32(self.warps),
                        Int32(self.blocks - 1),
                    )
                    _warp_sync()
                    self._issue_half(
                        a_rows,
                        ring_base
                        + (ahead_q & Int32(slots - 1)) * Int32(slot_bytes)
                        + copy_off,
                        ahead_block,
                        (half + slots - 1) % 2,
                        ahead_q < nhalves,
                        tail,
                        tiles,
                    )
                    cute.arch.cp_async_commit_group()
                    cute.arch.cp_async_wait_group(slots - 1)
                    _warp_sync()
                    slot_base = ring_base + (q & Int32(slots - 1)) * Int32(slot_bytes)
                    for sub in cutlass.range_constexpr(2):
                        st = 2 * half + sub
                        read_off = read_off0 if const_expr(sub == 0) else read_off1
                        if const_expr(st == words_at):
                            self._load_words_tail(
                                s_nxt,
                                sa_rows,
                                sb_c0_rows,
                                sb_c1_rows,
                                sa_kb_stride,
                                sb_kb_stride,
                                sfa_linear,
                                sfb_linear,
                                col_live,
                                tail_next,
                                more,
                                nb,
                                tiles,
                            )
                        for mt in cutlass.range_constexpr(tiles):
                            row_lo = slot_base + read_off + Int32(16 * mt * 64)
                            frag[0], frag[2] = ld_shared_v2_u32(row_lo)
                            frag[1], frag[3] = ld_shared_v2_u32(row_lo + Int32(8 * 64))
                            self._compute_tile(acc, w_ring, frag, s_cur, st, mt)
                        for gi in cutlass.range_constexpr(cg):
                            w_pred = (
                                more
                                & w_live[gi]
                                & ((nb * Int32(128) + Int32(32 * st)) < Int32(self.k))
                                if const_expr(self.k_odd_64)
                                else (more & w_live[gi])
                            )
                            lo, hi = _ld_weight_v2_pred(
                                w_rows[gi] + k_next + Int64(32 * st),
                                w_pred,
                            )
                            w_ring[(gi * 4 + st) * 2] = lo
                            w_ring[(gi * 4 + st) * 2 + 1] = hi
                for i in cutlass.range_constexpr(nwords):
                    s_cur[i] = s_nxt[i]
        cute.arch.cp_async_wait_group(0)

    @cute.kernel
    def kernel(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        rope_cos_sin_ptr: cute.Pointer,
        m: Int32,
        sfa_linear: Int32,
        sfb_linear: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp_id = tidx // Int32(32)
        lane = tidx % Int32(32)
        g = lane // Int32(4)
        j = lane % Int32(4)
        cta_n, group, part = cute.arch.block_idx()
        n0 = Int32(cta_n) * Int32(self.cols)
        block_begin = Int32(part) * Int32(self.blocks) // Int32(self.slices)
        block_end = (Int32(part) + Int32(1)) * Int32(self.blocks) // Int32(self.slices)
        grp = Int64(group)
        live = Int64(m)
        m_tiles_128 = (m + Int32(127)) >> Int32(7)
        sa_kb_stride = Int64(4) if sfa_linear != Int32(0) else Int64(512)
        sb_kb_stride = Int64(4) if sfb_linear != Int32(0) else Int64(512)
        sf_k = Int64(self.k // 32)

        a_base = Int64(a_ptr.toint()) + grp * live * Int64(self.k) + Int64(8) * Int64(j)
        sfa_base = Int64(sfa_ptr.toint())
        sfb_base = Int64(sfb_ptr.toint())

        w_rows = cute.make_rmem_tensor(
            cute.make_layout((self.col_groups,), stride=(1,)), Int64
        )
        w_live = cute.make_rmem_tensor(
            cute.make_layout((self.col_groups,), stride=(1,)), cutlass.Boolean
        )
        sb_c0_rows = cute.make_rmem_tensor(
            cute.make_layout((self.col_groups,), stride=(1,)), Int64
        )
        sb_c1_rows = cute.make_rmem_tensor(
            cute.make_layout((self.col_groups,), stride=(1,)), Int64
        )
        col_live = cute.make_rmem_tensor(
            cute.make_layout((self.col_groups,), stride=(1,)), cutlass.Boolean
        )
        for gi in cutlass.range_constexpr(self.col_groups):
            w_row = n0 + Int32(8 * gi) + g
            w_live[gi] = w_row < Int32(self.n)
            w_rows[gi] = (
                Int64(b_ptr.toint())
                + grp * Int64(self.n * self.k)
                + Int64(w_row) * Int64(self.k)
                + Int64(8) * Int64(j)
            )
            c0 = n0 + Int32(8 * gi) + Int32(2) * j
            col_live[gi] = c0 < Int32(self.n)
            c0_safe = cutlass.min(c0, Int32(self.n - 1))
            c1_safe = cutlass.min(c0 + Int32(1), Int32(self.n - 1))
            c0_lin = (grp * Int64(self.n) + Int64(c0_safe)) * sf_k
            c1_lin = (grp * Int64(self.n) + Int64(c1_safe)) * sf_k
            c0_swz = _f8_128x4_word_base_offset(
                grp, c0_safe, Int32(self.n_tiles_128), self.blocks
            )
            c1_swz = _f8_128x4_word_base_offset(
                grp, c1_safe, Int32(self.n_tiles_128), self.blocks
            )
            sb_c0_rows[gi] = sfb_base + (c0_lin if sfb_linear != Int32(0) else c0_swz)
            sb_c1_rows[gi] = sfb_base + (c1_lin if sfb_linear != Int32(0) else c1_swz)

        sa_rows = cute.make_rmem_tensor(
            cute.make_layout((2 * self.m_tiles,), stride=(1,)), Int64
        )
        for mt in cutlass.range_constexpr(self.m_tiles):
            for half in cutlass.range_constexpr(2):
                r_idx = g + Int32(16 * mt + 8 * half)
                r_safe = cutlass.min(r_idx, cutlass.max(m - Int32(1), Int32(0)))
                r_lin = (grp * live + Int64(r_safe)) * sf_k
                r_swz = _f8_128x4_word_base_offset(
                    grp, r_safe, m_tiles_128, self.blocks
                )
                sa_rows[2 * mt + half] = sfa_base + (
                    r_lin if sfa_linear != Int32(0) else r_swz
                )

        live_tiles = (m + Int32(15)) // Int32(16)
        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        acc = cute.make_rmem_tensor(
            cute.make_layout((self.m_tiles * self.tile_frags,), stride=(1,)), Float32
        )
        for i in cutlass.range_constexpr(self.m_tiles * self.tile_frags):
            acc[i] = Float32(0.0)
        if const_expr(self.prefetch_all):
            rows_live = cute.make_rmem_tensor(
                cute.make_layout((2 * self.m_tiles,), stride=(1,)), cutlass.Boolean
            )
            for mt in cutlass.range_constexpr(self.m_tiles):
                for half in cutlass.range_constexpr(2):
                    rows_live[2 * mt + half] = g + Int32(16 * mt + 8 * half) < m
            per_block = self.col_groups * 8
            cur = cute.make_rmem_tensor(
                cute.make_layout((per_block,), stride=(1,)), Uint32
            )
            nxt = cute.make_rmem_tensor(
                cute.make_layout((per_block,), stride=(1,)), Uint32
            )
            for i in cutlass.range_constexpr(per_block):
                cur[i] = Uint32(0)
                nxt[i] = Uint32(0)
            self._block_loop(
                acc,
                cur,
                nxt,
                w_rows,
                w_live,
                a_base,
                sa_rows,
                sb_c0_rows,
                sb_c1_rows,
                sa_kb_stride,
                sb_kb_stride,
                sfa_linear,
                sfb_linear,
                col_live,
                rows_live,
                g,
                warp_id,
                block_begin,
                block_end,
                self.m_tiles,
            )
        else:
            a_rows = (
                Int64(a_ptr.toint())
                + grp * live * Int64(self.k)
                + Int64(g) * Int64(self.k)
                + Int64(16) * Int64(j)
            )
            ring0 = shared_ptr_to_u32(
                storage.partial.get_tensor(cute.make_layout((4,))).iterator
            )
            for t in cutlass.range_constexpr(1, self.m_tiles + 1):
                if live_tiles == Int32(t):
                    self._smem_loop(
                        acc,
                        w_rows,
                        w_live,
                        a_rows,
                        sa_rows,
                        sb_c0_rows,
                        sb_c1_rows,
                        sa_kb_stride,
                        sb_kb_stride,
                        sfa_linear,
                        sfb_linear,
                        col_live,
                        ring0,
                        m,
                        g,
                        j,
                        warp_id,
                        block_begin,
                        block_end,
                        t,
                        self.smem_slots,
                    )
            cute.arch.sync_threads()

        alpha_val = Float32(1.0)
        if const_expr(not self.alpha_is_one):
            alpha_t = cute.make_tensor(alpha_ptr, cute.make_layout((1,)))
            alpha_val = Float32(alpha_t[0])

        partial = storage.partial.get_tensor(
            cute.make_layout((self.warps * self.tile_frags * 32,))
        )
        c_bytes = 4 if const_expr(self.c_dtype == cutlass.Float32) else 2
        c_base = Int64(c_ptr.toint()) + (grp + Int64(part)) * live * Int64(
            self.n
        ) * Int64(c_bytes)
        if const_expr(self.quantize_c):
            qbuf = shared_ptr_to_u32(
                storage.qbuf.get_tensor(cute.make_layout((4,))).iterator
            )
            qc_width = self.n * self.groups
            qc_chunks_total = qc_width // 32
            qc_k_tiles = (qc_width + 127) // 128
            qc_val_base = Int64(quant_c_values_ptr.toint())
            qc_srows_base = Int64(quant_c_scale_rows_ptr.toint())
            qc_smma_base = Int64(quant_c_scale_mma_ptr.toint())
            q_global_chunk = Int32(grp) * Int32(self.n // 32) + (n0 >> Int32(5))
            qlane = tidx & Int32(3)
            erow = tidx >> Int32(2)
            row = Int32(0)
            qscale_byte = Uint32(127)
            qmax = Float32(0.0)
            for mt in cutlass.range_constexpr(self.m_tiles):
                if Int32(mt) < live_tiles:
                    if const_expr(mt > 0):
                        cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(self.tile_frags):
                        partial[
                            (warp_id * Int32(self.tile_frags) + Int32(i)) * Int32(32)
                            + lane
                        ] = acc[mt * self.tile_frags + i]
                    cute.arch.sync_threads()
                    for p in cutlass.range_constexpr(self.tile_frags // 2):
                        if Int32(p % self.warps) == warp_id:
                            i0 = 2 * p
                            i1 = i0 + 1
                            total0 = Float32(0.0)
                            total1 = Float32(0.0)
                            for src in cutlass.range_constexpr(self.warps):
                                total0 = (
                                    total0
                                    + partial[
                                        Int32((src * self.tile_frags + i0) * 32) + lane
                                    ]
                                )
                                total1 = (
                                    total1
                                    + partial[
                                        Int32((src * self.tile_frags + i1) * 32) + lane
                                    ]
                                )
                            if const_expr(not self.alpha_is_one):
                                total0 = total0 * alpha_val
                                total1 = total1 * alpha_val
                            gi = i0 // 4
                            lrow = g + Int32(8 * ((i0 % 4) // 2))
                            lcol = Int32(8 * gi) + Int32(2) * j
                            _st_shared_u32(
                                qbuf + lrow * Int32(64) + lcol * Int32(2),
                                _pack_bf16x2(total0, total1),
                            )
                    cute.arch.sync_threads()
                    if tidx < Int32(64):
                        row = Int32(16 * mt) + erow
                        w0, w1, w2, w3 = _ld_shared_v4_u32(
                            qbuf + erow * Int32(64) + qlane * Int32(16)
                        )
                        v0, v1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
                        v2, v3 = bfloat2_to_float2_scaled(w1, Float32(1.0))
                        v4, v5 = bfloat2_to_float2_scaled(w2, Float32(1.0))
                        v6, v7 = bfloat2_to_float2_scaled(w3, Float32(1.0))
                        qmax = fmax_f32(
                            fmax_f32(
                                fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                                fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                            ),
                            fmax_f32(
                                fmax_f32(fabs_f32(v4), fabs_f32(v5)),
                                fmax_f32(fabs_f32(v6), fabs_f32(v7)),
                            ),
                        )
                        for q_shift in cutlass.range_constexpr(2):
                            qmax = fmax_f32(
                                qmax,
                                cute.arch.shuffle_sync_bfly(qmax, offset=1 << q_shift),
                            )
                        _, qscale_byte = pow2_ceil_ue8m0(
                            qmax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if qmax == Float32(0.0):
                            qscale_byte = Uint32(127)
                        qinv = ue8m0_to_output_scale(qscale_byte)
                        plo = cvt_f32x4_to_e4m3x4(
                            v0 * qinv, v1 * qinv, v2 * qinv, v3 * qinv
                        )
                        phi = cvt_f32x4_to_e4m3x4(
                            v4 * qinv, v5 * qinv, v6 * qinv, v7 * qinv
                        )
                        payload = (Uint64(phi) << Uint64(32)) | Uint64(plo)
                        if row < m and n0 < Int32(self.n):
                            q_global_col = q_global_chunk * Int32(32) + qlane * Int32(8)
                            st_global_u64(
                                qc_val_base
                                + Int64(row) * Int64(qc_width)
                                + Int64(q_global_col),
                                payload,
                            )
                            if qlane == Int32(0):
                                if const_expr(self.quantize_c_write_scale_rows):
                                    _st_global_u8(
                                        qc_srows_base
                                        + Int64(row) * Int64(qc_chunks_total)
                                        + Int64(q_global_chunk),
                                        qscale_byte,
                                    )
                                mma_off = (
                                    Int64(row % Int32(32)) * Int64(16)
                                    + Int64((row // Int32(32)) % Int32(4)) * Int64(4)
                                    + Int64(row // Int32(128)) * Int64(qc_k_tiles * 512)
                                    + Int64(q_global_chunk % Int32(4))
                                    + Int64(q_global_chunk // Int32(4)) * Int64(512)
                                )
                                _st_global_u8(qc_smma_base + mma_off, qscale_byte)
        elif const_expr(self.has_residual or self.rope_dim > 0):
            res_base = (
                Int64(residual_ptr.toint()) + grp * live * Int64(self.n) * Int64(2)
                if const_expr(self.has_residual)
                else Int64(0)
            )
            rope_base = (
                Int64(rope_cos_sin_ptr.toint())
                if const_expr(self.rope_dim > 0)
                else Int64(0)
            )
            for mt in cutlass.range_constexpr(self.m_tiles):
                if Int32(mt) < live_tiles:
                    if const_expr(mt > 0):
                        cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(self.tile_frags):
                        partial[
                            (warp_id * Int32(self.tile_frags) + Int32(i)) * Int32(32)
                            + lane
                        ] = acc[mt * self.tile_frags + i]
                    cute.arch.sync_threads()
                    for p in cutlass.range_constexpr(self.tile_frags // 2):
                        if Int32(p % self.warps) == warp_id:
                            i0 = 2 * p
                            i1 = i0 + 1
                            total0 = Float32(0.0)
                            total1 = Float32(0.0)
                            for src in cutlass.range_constexpr(self.warps):
                                total0 = (
                                    total0
                                    + partial[
                                        Int32((src * self.tile_frags + i0) * 32) + lane
                                    ]
                                )
                                total1 = (
                                    total1
                                    + partial[
                                        Int32((src * self.tile_frags + i1) * 32) + lane
                                    ]
                                )
                            if const_expr(not self.alpha_is_one):
                                total0 = total0 * alpha_val
                                total1 = total1 * alpha_val
                            gi = i0 // 4
                            row = g + Int32(16 * mt + 8 * ((i0 % 4) // 2))
                            col = Int64(n0) + Int64(8 * gi) + Int64(2) * Int64(j)
                            packed = Uint32(0)
                            if const_expr(self.rope_dim > 0):
                                c_v = Float32(1.0)
                                s_v = Float32(0.0)
                            if row < m and col < Int64(self.n):
                                packed = _pack_bf16x2(total0, total1)
                                elem_byte_off = (
                                    Int64(row) * Int64(self.n) + col
                                ) * Int64(2)
                                if const_expr(self.has_residual):
                                    rw = _ld_global_u32(res_base + elem_byte_off)
                                    packed = _add_bf16x2_f32(packed, rw)
                                if const_expr(self.rope_dim > 0):
                                    head_off = Int32(col) % Int32(self.rope_head_dim)
                                    rope_start = Int32(self.rope_head_dim - 64)
                                    if head_off >= rope_start:
                                        pair = (head_off - rope_start) >> Int32(1)
                                        cs_row = rope_base + Int64(row) * Int64(64 * 4)
                                        if const_expr(self.rope_split):
                                            c_v = _ld_global_nc_f32(
                                                cs_row + Int64(pair) * Int64(4)
                                            )
                                            s_v = _ld_global_nc_f32(
                                                cs_row + Int64(32 + pair) * Int64(4)
                                            )
                                        else:
                                            c_v = _ld_global_nc_f32(
                                                cs_row
                                                + Int64(pair * Int32(2)) * Int64(4)
                                            )
                                            s_v = _ld_global_nc_f32(
                                                cs_row
                                                + Int64(pair * Int32(2) + Int32(1))
                                                * Int64(4)
                                            )
                                        if const_expr(self.rope_inverse):
                                            s_v = -s_v
                                        packed = _rot_bf16x2_f32(packed, c_v, s_v)
                                st_global_u32(c_base + elem_byte_off, packed)
        elif const_expr(self.w13d):
            # Wave 13D vectorized GEMV epilogue: pair-reduce adjacent columns
            # (col, col+1; guaranteed in-bounds by N%8==0 and even col) into
            # 4-byte packed BF16x2/FP16x2 or 8-byte Float32x2 global stores.
            for mt in cutlass.range_constexpr(self.m_tiles):
                if Int32(mt) < live_tiles:
                    if const_expr(mt > 0):
                        cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(self.tile_frags):
                        partial[
                            (warp_id * Int32(self.tile_frags) + Int32(i)) * Int32(32)
                            + lane
                        ] = acc[mt * self.tile_frags + i]
                    cute.arch.sync_threads()
                    for p in cutlass.range_constexpr(self.tile_frags // 2):
                        if Int32(p % self.warps) == warp_id:
                            i0 = 2 * p
                            i1 = i0 + 1
                            total0 = Float32(0.0)
                            total1 = Float32(0.0)
                            for src in cutlass.range_constexpr(self.warps):
                                total0 = (
                                    total0
                                    + partial[
                                        Int32((src * self.tile_frags + i0) * 32) + lane
                                    ]
                                )
                                total1 = (
                                    total1
                                    + partial[
                                        Int32((src * self.tile_frags + i1) * 32) + lane
                                    ]
                                )
                            if const_expr(not self.alpha_is_one):
                                total0 = total0 * alpha_val
                                total1 = total1 * alpha_val
                            gi = i0 // 4
                            row = g + Int32(16 * mt + 8 * ((i0 % 4) // 2))
                            col = Int64(n0) + Int64(8 * gi) + Int64(2) * Int64(j)
                            if row < m and col < Int64(self.n):
                                address = c_base + (
                                    Int64(row) * Int64(self.n) + col
                                ) * Int64(c_bytes)
                                if const_expr(self.c_dtype == cutlass.Float32):
                                    _st_global_v2_f32(address, total0, total1)
                                elif const_expr(self.c_dtype == cutlass.Float16):
                                    st_global_u32(address, _pack_f16x2(total0, total1))
                                else:
                                    st_global_u32(address, _pack_bf16x2(total0, total1))
        else:
            for mt in cutlass.range_constexpr(self.m_tiles):
                if Int32(mt) < live_tiles:
                    if const_expr(mt > 0):
                        cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(self.tile_frags):
                        partial[
                            (warp_id * Int32(self.tile_frags) + Int32(i)) * Int32(32)
                            + lane
                        ] = acc[mt * self.tile_frags + i]
                    cute.arch.sync_threads()
                    for i in cutlass.range_constexpr(self.tile_frags):
                        if Int32(i % self.warps) == warp_id:
                            total = Float32(0.0)
                            for src in cutlass.range_constexpr(self.warps):
                                total = (
                                    total
                                    + partial[
                                        Int32((src * self.tile_frags + i) * 32) + lane
                                    ]
                                )
                            if const_expr(not self.alpha_is_one):
                                total = total * alpha_val
                            gi = i // 4
                            row = g + Int32(16 * mt + 8 * ((i % 4) // 2))
                            col = (
                                Int64(n0)
                                + Int64(8 * gi)
                                + Int64(2) * Int64(j)
                                + Int64(i % 2)
                            )
                            if row < m and col < Int64(self.n):
                                address = c_base + (
                                    Int64(row) * Int64(self.n) + col
                                ) * Int64(c_bytes)
                                if const_expr(self.c_dtype == cutlass.Float32):
                                    target = cute.make_ptr(
                                        Float32,
                                        address,
                                        cute.AddressSpace.gmem,
                                        assumed_align=4,
                                    )
                                    target[0] = total
                                elif const_expr(self.c_dtype == cutlass.Float16):
                                    target = cute.make_ptr(
                                        cutlass.Float16,
                                        address,
                                        cute.AddressSpace.gmem,
                                        assumed_align=2,
                                    )
                                    target[0] = total.to(cutlass.Float16)
                                else:
                                    target = cute.make_ptr(
                                        cutlass.BFloat16,
                                        address,
                                        cute.AddressSpace.gmem,
                                        assumed_align=2,
                                    )
                                    target[0] = total.to(cutlass.BFloat16)


class Sm89Block32Gemm:
    """Prefill SM89 K32 block-scaled dense GEMM (3-stage ``cp.async`` + ``ldmatrix``).

    Every warp both loads and computes (8 warps = 256 threads, up to 255
    registers/thread on SM89). Activation scale words ``sa`` (``bm * 4`` bytes)
    are staged in shared memory per stage (``3 * 33,280 = 99,840 B <= 101,376 B``
    for 128x128x128); per-row weight scale words ``sb`` are loaded from L1 via
    ``ld.global.nc.u32`` directly from ``F8_128x4`` layout.
    """

    def __init__(
        self,
        n: int,
        k: int,
        *,
        groups: int = 1,
        tile_mn=(128, 128),
        stages: int = 3,
        warp_layout=(2, 4),
        slices: int = 1,
        c_dtype: Type[cutlass.Numeric] = cutlass.BFloat16,
        alpha_is_one: bool = True,
        promote: bool = True,
        use_f16_mma: bool = False,
        quantize_c: bool = False,
        quantize_c_write_scale_rows: bool = True,
        has_residual: bool = False,
        rope_head_dim: int = 0,
        rope_dim: int = 0,
        rope_split: bool = False,
        rope_inverse: bool = False,
        w11c: Optional[bool] = None,
        w13d: Optional[bool] = None,
    ):
        self.n, self.k, self.groups = int(n), int(k), int(groups)
        self.slices = int(slices)
        self.c_dtype = c_dtype
        self.alpha_is_one = bool(alpha_is_one)
        self.promote = bool(promote)
        self.use_f16_mma = bool(use_f16_mma)
        self.quantize_c = bool(quantize_c)
        self.quantize_c_write_scale_rows = bool(quantize_c_write_scale_rows)
        self.has_residual = bool(has_residual)
        self.rope_head_dim = int(rope_head_dim)
        self.rope_dim = int(rope_dim)
        self.rope_split = bool(rope_split)
        self.rope_inverse = bool(rope_inverse)
        self.w11c = sm89_dense_w11c_enabled(w11c)
        self.w13d = sm89_dense_w13d_enabled(w13d)
        if self.slices not in (1, 2, 4) or (self.slices > 1 and self.groups != 1):
            raise ValueError("SM89 block-32 GEMM splits K 2 or 4 ways, ungrouped only")
        if self.n <= 0 or self.k <= 0 or self.groups <= 0:
            raise ValueError(
                f"SM89 block-32 GEMM requires positive N, K, and groups, "
                f"got N={self.n}, K={self.k}, groups={self.groups}"
            )
        if self.rope_dim < 0 or self.rope_head_dim < 0:
            raise ValueError(
                f"SM89 block-32 GEMM requires non-negative RoPE dimensions, "
                f"got rope_dim={self.rope_dim}, rope_head_dim={self.rope_head_dim}"
            )
        if self.quantize_c:
            if self.slices != 1 or self.c_dtype != cutlass.BFloat16:
                raise ValueError("SM89 quantize_c requires single-slice BF16 output")
            if self.has_residual or self.rope_dim > 0:
                raise ValueError("SM89 quantize_c cannot combine with residual or RoPE")
            if self.n % 32 != 0 or (self.n * self.groups) % 128 != 0:
                raise ValueError("SM89 quantize_c requires N%32==0 and (N*L)%128==0")
        if self.has_residual and (self.slices != 1 or self.c_dtype != cutlass.BFloat16):
            raise ValueError("SM89 residual addend requires single-slice BF16 output")
        if self.rope_dim > 0:
            if (
                self.slices != 1
                or self.c_dtype != cutlass.BFloat16
                or self.rope_dim != 64
                or self.rope_head_dim < 64
                or self.rope_head_dim % 64 != 0
                or self.n % self.rope_head_dim != 0
            ):
                raise ValueError(
                    "SM89 Q-RoPE epilogue requires single-slice BF16 output, "
                    "rope_dim=64, and rope_head_dim dividing N"
                )
        self.bm, self.bn = (int(v) for v in tile_mn)
        self.stages = int(stages)
        self.wm, self.wn = (int(v) for v in warp_layout)
        if self.bm <= 0 or self.bn <= 0 or self.wm <= 0 or self.wn <= 0:
            raise ValueError(
                f"SM89 block-32 GEMM requires positive tile_mn and warp_layout, "
                f"got tile_mn={(self.bm, self.bn)}, warp_layout={(self.wm, self.wn)}"
            )
        if self.stages < 2:
            raise ValueError(
                f"SM89 block-32 GEMM requires at least 2 pipeline stages, got {self.stages}"
            )
        self.warps = self.wm * self.wn
        self.threads = 32 * self.warps
        self.warp_rows = self.bm // self.wm
        self.warp_cols = self.bn // self.wn
        self.mt = self.warp_rows // 16
        self.nt = self.warp_cols // 8
        if (
            self.n % 8
            or self.k % 64
            or self.warp_rows % 16
            or self.warp_cols % 16
            or self.bm % self.wm
            or self.bn % self.wn
        ):
            raise ValueError(
                "SM89 block-32 GEMM tile does not match problem constraints"
            )
        self.k_odd_64 = (self.k % 128) != 0
        self.n_tiles = (self.n + self.bn - 1) // self.bn
        self.n_tiles_128 = (self.n + 127) // 128
        self.k_blocks = (self.k + 127) // 128
        if self.k_blocks < self.slices:
            raise ValueError("SM89 block-32 GEMM needs at least one K block per slice")
        # Wave 11C: load activation scales directly from L1 via collapsed
        # warp_rows<=32 F8_128x4/linear addressing (same as collapsed_sb),
        # freeing bm*4 B/stage of SMEM so 64x64 stages=2 fits 32,768 B <=
        # 33,024 B (3 CTAs/SM = 342 CTAs/wave) and 32x64 fits 4 CTAs/SM.
        self.direct_sa = bool(self.w11c and self.promote and self.warp_rows <= 32)
        self.a_off = 0
        self.b_off = self.bm * 128
        self.sa_off = self.b_off + self.bn * 128
        sa_stage_bytes = 0 if (self.direct_sa or not self.promote) else self.bm * 4
        self.stage_bytes = -(-(self.sa_off + sa_stage_bytes) // 128) * 128
        if self.stages * self.stage_bytes > 101376:
            self.stages = 2
        if self.stages * self.stage_bytes > 101376:
            raise ValueError(
                f"SM89 block-32 GEMM shared memory ({self.stages * self.stage_bytes} B) "
                "exceeds SM89 shared memory limit"
            )
        if self.w11c and not self.use_f16_mma:
            user_smem = self.stages * self.stage_bytes
            smem_max = 102400 // (user_smem + 1024)
            thr_max = 1536 // self.threads
            target_cap = 2 if self.threads >= 256 else (4 if self.bm <= 32 else 3)
            self.min_blocks_per_mp = max(1, min(target_cap, smem_max, thr_max))
        else:
            self.min_blocks_per_mp = 1
        self.a_chunks = self.bm * 8 // self.threads
        self.b_chunks = self.bn * 8 // self.threads
        self.row_step = self.threads // 8
        self.collapsed_ab = self.threads % 64 == 0
        self.collapsed_sb = self.warp_cols <= 32
        self.b_aligned_n = self.n % self.bn == 0
        self.epi_row_bytes = self.bn * 2 + 16
        self.epi_n_vecs = self.bn // 8
        self.epi_total_vecs = self.bm * self.epi_n_vecs
        self.vec_epilogue = (
            self.c_dtype != cutlass.Float32
            and self.n % 8 == 0
            and self.bm * self.epi_row_bytes <= self.stages * self.stage_bytes
            and self.epi_total_vecs % self.threads == 0
        )
        if (self.quantize_c or self.has_residual or self.rope_dim > 0) and not (
            self.vec_epilogue and self.bn % 32 == 0
        ):
            raise ValueError(
                "SM89 dense epilogue extensions require vec_epilogue with bn % 32 == 0"
            )
        if not self.direct_sa and self.bm > self.threads:
            raise ValueError(
                "SM89 block-32 GEMM copies one activation scale word per thread"
            )
        if (
            self.a_chunks * self.threads != self.bm * 8
            or self.b_chunks * self.threads != self.bn * 8
        ):
            raise ValueError("SM89 block-32 GEMM tile rows must fill the CTA's copies")

    def key(self) -> tuple:
        base = (
            "sm89_block32_gemm_f8_128x4",
            self.n,
            self.k,
            self.groups,
            self.bm,
            self.bn,
            self.stages,
            self.wm,
            self.wn,
            self.slices,
            self.c_dtype.__name__,
            self.alpha_is_one,
            self.promote,
            self.use_f16_mma,
        )
        if self.quantize_c or self.has_residual or self.rope_dim > 0:
            base = base + (
                "epilogue_ext",
                self.quantize_c,
                self.quantize_c_write_scale_rows,
                self.has_residual,
                self.rope_head_dim,
                self.rope_dim,
                self.rope_split,
                self.rope_inverse,
            )
        if self.w11c:
            base = base + ("w11c", self.direct_sa, self.min_blocks_per_mp)
        if self.w13d:
            base = base + ("w13d", True)
        return base

    def _storage(self):
        class Storage:
            pass

        Storage.__annotations__ = {
            "ring": cute.struct.Align[
                cute.struct.MemRange[Float32, self.stages * self.stage_bytes // 4], 128
            ],
        }
        return cute.struct(Storage)

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        rope_cos_sin_ptr: cute.Pointer,
        m: Int32,
        sfa_linear: Int32,
        sfb_linear: Int32,
        current_stream: cuda.CUstream,
    ):
        m_tiles = cutlass.max((m + Int32(self.bm - 1)) // Int32(self.bm), Int32(1))
        grid_z = self.slices if const_expr(self.slices > 1) else self.groups
        klaunch = self.kernel(
            a_ptr,
            b_ptr,
            sfa_ptr,
            sfb_ptr,
            c_ptr,
            quant_c_values_ptr,
            quant_c_scale_rows_ptr,
            quant_c_scale_mma_ptr,
            alpha_ptr,
            residual_ptr,
            rope_cos_sin_ptr,
            m,
            sfa_linear,
            sfb_linear,
        )
        if const_expr(self.min_blocks_per_mp > 1):
            klaunch.launch(
                grid=(m_tiles, self.n_tiles, grid_z),
                block=(self.threads, 1, 1),
                min_blocks_per_mp=self.min_blocks_per_mp,
                stream=current_stream,
            )
        else:
            klaunch.launch(
                grid=(m_tiles, self.n_tiles, grid_z),
                block=(self.threads, 1, 1),
                stream=current_stream,
            )

    @cute.jit
    def _ld_sb_word(self, addr: Int64, sfb_linear: Int32, kb: Int32, live) -> Uint32:
        if const_expr(not self.k_odd_64):
            return ld_global_nc_u32_pred(addr, live)
        result = Uint32(0)
        if sfb_linear == Int32(0):
            w = ld_global_nc_u32_pred(addr, live)
            if kb == Int32(self.k_blocks - 1):
                w = (w & Uint32(0xFFFF)) | Uint32(0x7F7F0000)
            result = w
        else:
            lo16 = _ld_global_nc_u16_pred(addr, live)
            hi16 = Uint32(0x7F7F)
            if kb < Int32(self.k_blocks - 1):
                hi16 = _ld_global_nc_u16_pred(addr + Int64(2), live)
            result = (hi16 << Uint32(16)) | lo16
        return result

    @cute.jit
    def _issue_collapsed(
        self,
        smem: Int32,
        a_src0: Int64,
        b_src0: Int64,
        ab_dst0: Int32,
        m_rem: Int32,
        n_rem: Int32,
        sa_src: Int64,
        sa_live,
        sa_kb_stride: Int64,
        sfa_linear: Int32,
        tidx: Int32,
        ch0: Int32,
        kb: Int32,
    ):
        k_byte = Int64(kb) * Int64(128)
        kb_sf = Int64(kb) * sa_kb_stride
        k_live = (
            (kb * Int32(128) + ch0 * Int32(16)) < Int32(self.k)
            if const_expr(self.k_odd_64)
            else cutlass.Boolean(1)
        )
        for i in cutlass.range_constexpr(self.a_chunks):
            row_off = i * self.row_step
            a_ok = (
                (Int32(row_off) < m_rem) & k_live
                if const_expr(self.k_odd_64)
                else (Int32(row_off) < m_rem)
            )
            _cp_async16_zfill(
                smem + Int32(self.a_off + row_off * 128) + ab_dst0,
                a_src0 + k_byte + Int64(row_off * self.k),
                a_ok,
            )
        for i in cutlass.range_constexpr(self.b_chunks):
            row_off = i * self.row_step
            if const_expr(self.b_aligned_n and not self.k_odd_64):
                _cp_async16_uncond(
                    smem + Int32(self.b_off + row_off * 128) + ab_dst0,
                    b_src0 + k_byte + Int64(row_off * self.k),
                )
            elif const_expr(self.b_aligned_n):
                _cp_async16_zfill(
                    smem + Int32(self.b_off + row_off * 128) + ab_dst0,
                    b_src0 + k_byte + Int64(row_off * self.k),
                    k_live,
                )
            else:
                b_ok = (
                    (Int32(row_off) < n_rem) & k_live
                    if const_expr(self.k_odd_64)
                    else (Int32(row_off) < n_rem)
                )
                _cp_async16_zfill(
                    smem + Int32(self.b_off + row_off * 128) + ab_dst0,
                    b_src0 + k_byte + Int64(row_off * self.k),
                    b_ok,
                )
        if const_expr(self.promote and not self.direct_sa):
            if tidx < Int32(self.bm):
                if const_expr(self.k_odd_64):
                    if sfa_linear == Int32(0):
                        _cp_async4_zfill(
                            smem + Int32(self.sa_off) + tidx * Int32(4),
                            sa_src + kb_sf,
                            sa_live,
                        )
                    else:
                        lo16 = _ld_global_nc_u16_pred(sa_src + kb_sf, sa_live)
                        hi16 = Uint32(0x7F7F)
                        if kb < Int32(self.k_blocks - 1):
                            hi16 = _ld_global_nc_u16_pred(
                                sa_src + kb_sf + Int64(2), sa_live
                            )
                        _st_shared_u32(
                            smem + Int32(self.sa_off) + tidx * Int32(4),
                            (hi16 << Uint32(16)) | lo16,
                        )
                else:
                    _cp_async4_zfill(
                        smem + Int32(self.sa_off) + tidx * Int32(4),
                        sa_src + kb_sf,
                        sa_live,
                    )

    @cute.jit
    def _issue(
        self,
        smem: Int32,
        a_src,
        a_dst,
        a_live,
        b_src,
        b_dst,
        b_live,
        sa_src,
        sa_live,
        sa_kb_stride: Int64,
        sfa_linear: Int32,
        tidx: Int32,
        kb: Int32,
    ):
        k_byte = Int64(kb) * Int64(128)
        kb_sf = Int64(kb) * sa_kb_stride
        for i in cutlass.range_constexpr(self.a_chunks):
            ch_i = (tidx + Int32(self.threads * i)) & Int32(7)
            a_ok = (
                a_live[i] & ((kb * Int32(128) + ch_i * Int32(16)) < Int32(self.k))
                if const_expr(self.k_odd_64)
                else a_live[i]
            )
            _cp_async16_zfill(
                smem + Int32(self.a_off) + a_dst[i], a_src[i] + k_byte, a_ok
            )
        for i in cutlass.range_constexpr(self.b_chunks):
            ch_i = (tidx + Int32(self.threads * i)) & Int32(7)
            b_ok = (
                b_live[i] & ((kb * Int32(128) + ch_i * Int32(16)) < Int32(self.k))
                if const_expr(self.k_odd_64)
                else b_live[i]
            )
            _cp_async16_zfill(
                smem + Int32(self.b_off) + b_dst[i], b_src[i] + k_byte, b_ok
            )
        if const_expr(self.promote and not self.direct_sa):
            if tidx < Int32(self.bm):
                if const_expr(self.k_odd_64):
                    if sfa_linear == Int32(0):
                        _cp_async4_zfill(
                            smem + Int32(self.sa_off) + tidx * Int32(4),
                            sa_src + kb_sf,
                            sa_live,
                        )
                    else:
                        lo16 = _ld_global_nc_u16_pred(sa_src + kb_sf, sa_live)
                        hi16 = Uint32(0x7F7F)
                        if kb < Int32(self.k_blocks - 1):
                            hi16 = _ld_global_nc_u16_pred(
                                sa_src + kb_sf + Int64(2), sa_live
                            )
                        _st_shared_u32(
                            smem + Int32(self.sa_off) + tidx * Int32(4),
                            (hi16 << Uint32(16)) | lo16,
                        )
                else:
                    _cp_async4_zfill(
                        smem + Int32(self.sa_off) + tidx * Int32(4),
                        sa_src + kb_sf,
                        sa_live,
                    )

    @cute.jit
    def _load_frags(
        self,
        afr: cute.Tensor,
        bfr: cute.Tensor,
        buf: int,
        stage: Int32,
        a_row: Int32,
        a_half: Int32,
        b_row: Int32,
        b_half: Int32,
        st: int,
    ):
        for mt in cutlass.range_constexpr(self.mt):
            row = a_row + Int32(16 * mt)
            ch = Int32(2 * st) + a_half
            addr = (
                stage
                + Int32(self.a_off)
                + row * Int32(128)
                + ((ch ^ (row & Int32(7))) << Int32(4))
            )
            f = (buf * self.mt + mt) * 4
            afr[f], afr[f + 1], afr[f + 2], afr[f + 3] = ldmatrix_m8n8x4_b16(addr)
        for np in cutlass.range_constexpr(self.nt // 2):
            row = b_row + Int32(16 * np)
            ch = Int32(2 * st) + b_half
            addr = (
                stage
                + Int32(self.b_off)
                + row * Int32(128)
                + ((ch ^ (row & Int32(7))) << Int32(4))
            )
            f = (buf * self.nt + 2 * np) * 2
            bfr[f], bfr[f + 1], bfr[f + 2], bfr[f + 3] = ldmatrix_m8n8x4_b16(addr)

    @cute.kernel
    def kernel(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        rope_cos_sin_ptr: cute.Pointer,
        m: Int32,
        sfa_linear: Int32,
        sfb_linear: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        warp = tidx // Int32(32)
        lane = tidx % Int32(32)
        g = lane // Int32(4)
        j = lane % Int32(4)
        raw_m, raw_n, bid_z = cute.arch.block_idx()
        # 2D L2 CTA swizzle (GROUP_M=8) so each wave of 128 CTAs covers an ~8x16
        # tile square instead of streaming all M-tiles against 2 N-tiles.
        m_tiles_grid = Int32(cute.arch.grid_dim()[0])
        lin = Int32(raw_n) * m_tiles_grid + Int32(raw_m)
        group_size = Int32(8) * Int32(self.n_tiles)
        group_id = lin // group_size
        first_m = group_id * Int32(8)
        cur_group_m = cutlass.min(m_tiles_grid - first_m, Int32(8))
        in_group = lin - group_id * group_size
        tile_m = first_m + (in_group % cur_group_m)
        tile_n = in_group // cur_group_m
        m0 = tile_m * Int32(self.bm)
        n0 = tile_n * Int32(self.bn)
        if const_expr(self.slices > 1):
            grp = Int64(0)
            part = Int32(bid_z)
            block_begin = part * Int32(self.k_blocks) // Int32(self.slices)
            block_end = (part + Int32(1)) * Int32(self.k_blocks) // Int32(self.slices)
        else:
            grp = Int64(bid_z)
            part = Int32(0)
            block_begin = Int32(0)
            block_end = Int32(self.k_blocks)

        live = Int64(m)
        m_tiles_128 = (m + Int32(127)) >> Int32(7)
        sa_kb_stride = Int64(4) if sfa_linear != Int32(0) else Int64(512)
        sb_kb_stride = Int64(4) if sfb_linear != Int32(0) else Int64(512)
        sa_kb_stride_i32 = Int32(4) if sfa_linear != Int32(0) else Int32(512)
        sb_kb_stride_i32 = Int32(4) if sfb_linear != Int32(0) else Int32(512)
        sf_k_i32 = Int32(self.k // 32)
        sf_k = Int64(self.k // 32)
        a_base = Int64(a_ptr.toint()) + grp * live * Int64(self.k)
        b_base = Int64(b_ptr.toint()) + grp * Int64(self.n) * Int64(self.k)
        sfa_base = Int64(sfa_ptr.toint())
        sfb_base = Int64(sfb_ptr.toint())
        c_bytes = 4 if const_expr(self.c_dtype == cutlass.Float32) else 2
        c_base = Int64(c_ptr.toint()) + (grp + Int64(part)) * live * Int64(
            self.n
        ) * Int64(c_bytes)

        smem = cutlass_utils.SmemAllocator()
        storage = smem.allocate(self._storage())
        ring = shared_ptr_to_u32(
            storage.ring.get_tensor(cute.make_layout((4,))).iterator
        )

        row0 = tidx >> Int32(3)
        ch0 = tidx & Int32(7)
        ab_dst0 = row0 * Int32(128) + ((ch0 ^ (row0 & Int32(7))) << Int32(4))
        a_src0 = a_base + Int64(m0 + row0) * Int64(self.k) + Int64(ch0) * Int64(16)
        b_src0 = b_base + Int64(n0 + row0) * Int64(self.k) + Int64(ch0) * Int64(16)
        m_rem = m - (m0 + row0)
        n_rem = Int32(self.n) - (n0 + row0)

        a_src = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.a_chunks,), stride=(1,)),
            Int64,
        )
        a_dst = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.a_chunks,), stride=(1,)),
            Int32,
        )
        a_live = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.a_chunks,), stride=(1,)),
            cutlass.Boolean,
        )
        b_src = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.b_chunks,), stride=(1,)),
            Int64,
        )
        b_dst = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.b_chunks,), stride=(1,)),
            Int32,
        )
        b_live = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_ab else self.b_chunks,), stride=(1,)),
            cutlass.Boolean,
        )
        if const_expr(not self.collapsed_ab):
            for i in cutlass.range_constexpr(self.a_chunks):
                c = tidx + Int32(self.threads * i)
                row = c >> Int32(3)
                ch = c & Int32(7)
                a_src[i] = (
                    a_base + Int64(m0 + row) * Int64(self.k) + Int64(ch) * Int64(16)
                )
                a_dst[i] = row * Int32(128) + ((ch ^ (row & Int32(7))) << Int32(4))
                a_live[i] = m0 + row < m
            for i in cutlass.range_constexpr(self.b_chunks):
                c = tidx + Int32(self.threads * i)
                row = c >> Int32(3)
                ch = c & Int32(7)
                b_src[i] = (
                    b_base + Int64(n0 + row) * Int64(self.k) + Int64(ch) * Int64(16)
                )
                b_dst[i] = row * Int32(128) + ((ch ^ (row & Int32(7))) << Int32(4))
                b_live[i] = n0 + row < Int32(self.n)

        sa_row = m0 + tidx
        sa_live = sa_row < m
        sa_row_safe = cutlass.min(sa_row, cutlass.max(m - Int32(1), Int32(0)))
        sa_lin = (grp * live + Int64(sa_row_safe)) * sf_k
        sa_swz = _f8_128x4_word_base_offset(
            grp, sa_row_safe, m_tiles_128, self.k_blocks
        )
        sa_src = sfa_base + (sa_lin if sfa_linear != Int32(0) else sa_swz)

        wm_i = warp // Int32(self.wn)
        wn_i = warp % Int32(self.wn)
        q = lane >> Int32(3)
        r8 = lane & Int32(7)
        a_row = wm_i * Int32(self.warp_rows) + r8 + ((q & Int32(1)) << Int32(3))
        a_half = q >> Int32(1)
        b_row = wn_i * Int32(self.warp_cols) + r8 + ((q >> Int32(1)) << Int32(3))
        b_half = q & Int32(1)

        # Wave 11C direct L1 activation-scale addressing: when warp_rows <= 32,
        # all 2*mt rows for lane group g lie inside one 32-row F8_128x4 subtile
        # (stride 16 B/row) or contiguous linear rows (stride sf_k B/row).
        r0_base = m0 + wm_i * Int32(self.warp_rows) + g
        r0_base_safe = cutlass.min(r0_base, cutlass.max(m - Int32(1), Int32(0)))
        r0_base_lin = (grp * live + Int64(r0_base_safe)) * sf_k
        r0_base_swz = _f8_128x4_word_base_offset(
            grp, r0_base_safe, m_tiles_128, self.k_blocks
        )
        sa_warp_base = sfa_base + (
            r0_base_lin if sfa_linear != Int32(0) else r0_base_swz
        )
        sa_row_delta_i32 = sf_k_i32 if sfa_linear != Int32(0) else Int32(16)
        sa_m_rem = m - r0_base

        # When warp_cols <= 32, all nt column pairs share one 32-row F8_128x4 subtile
        # (and linear stride sf_k), collapsing 2*nt Int64 pointers into 1 base + 1 delta
        # (sb_nt_stride == 8 * sb_c1_delta for both linear and F8_128x4).
        c0_base = n0 + wn_i * Int32(self.warp_cols) + Int32(2) * j
        c0_base_safe = cutlass.min(c0_base, Int32(self.n - 1))
        c0_base_lin = (grp * Int64(self.n) + Int64(c0_base_safe)) * sf_k
        c0_base_swz = _f8_128x4_word_base_offset(
            grp, c0_base_safe, Int32(self.n_tiles_128), self.k_blocks
        )
        sb_base = sfb_base + (c0_base_lin if sfb_linear != Int32(0) else c0_base_swz)
        sb_c1_delta = sf_k if sfb_linear != Int32(0) else Int64(16)
        sb_c1_delta_i32 = sf_k_i32 if sfb_linear != Int32(0) else Int32(16)
        sb_n_rem = Int32(self.n) - c0_base

        sb_c0_src = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_sb else self.nt,), stride=(1,)),
            Int64,
        )
        sb_c1_src = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_sb else self.nt,), stride=(1,)),
            Int64,
        )
        sb_live = cute.make_rmem_tensor(
            cute.make_layout((1 if self.collapsed_sb else self.nt,), stride=(1,)),
            cutlass.Boolean,
        )
        if const_expr(not self.collapsed_sb):
            for nt in cutlass.range_constexpr(self.nt):
                c0 = c0_base + Int32(8 * nt)
                sb_live[nt] = c0 < Int32(self.n)
                c0_safe = cutlass.min(c0, Int32(self.n - 1))
                c1_safe = cutlass.min(c0 + Int32(1), Int32(self.n - 1))
                c0_lin = (grp * Int64(self.n) + Int64(c0_safe)) * sf_k
                c1_lin = (grp * Int64(self.n) + Int64(c1_safe)) * sf_k
                c0_swz = _f8_128x4_word_base_offset(
                    grp, c0_safe, Int32(self.n_tiles_128), self.k_blocks
                )
                c1_swz = _f8_128x4_word_base_offset(
                    grp, c1_safe, Int32(self.n_tiles_128), self.k_blocks
                )
                sb_c0_src[nt] = sfb_base + (
                    c0_lin if sfb_linear != Int32(0) else c0_swz
                )
                sb_c1_src[nt] = sfb_base + (
                    c1_lin if sfb_linear != Int32(0) else c1_swz
                )

        acc = cute.make_rmem_tensor(
            cute.make_layout((self.mt * self.nt * 4,), stride=(1,)), Float32
        )
        for i in cutlass.range_constexpr(self.mt * self.nt * 4):
            acc[i] = Float32(0.0)
        afr = cute.make_rmem_tensor(
            cute.make_layout((2 * self.mt * 4,), stride=(1,)), Uint32
        )
        bfr = cute.make_rmem_tensor(
            cute.make_layout((2 * self.nt * 2,), stride=(1,)), Uint32
        )
        sa_w = cute.make_rmem_tensor(
            cute.make_layout((2 * self.mt,), stride=(1,)), Uint32
        )
        sb_c0_w = cute.make_rmem_tensor(
            cute.make_layout((self.nt,), stride=(1,)), Uint32
        )
        sb_c1_w = cute.make_rmem_tensor(
            cute.make_layout((self.nt,), stride=(1,)), Uint32
        )
        fa_lo = cute.make_rmem_tensor(
            cute.make_layout((1 if self.w11c else self.mt,), stride=(1,)), Float32
        )
        fa_hi = cute.make_rmem_tensor(
            cute.make_layout((1 if self.w11c else self.mt,), stride=(1,)), Float32
        )
        fb0 = cute.make_rmem_tensor(cute.make_layout((self.nt,), stride=(1,)), Float32)
        fb1 = cute.make_rmem_tensor(cute.make_layout((self.nt,), stride=(1,)), Float32)

        for s in cutlass.range_constexpr(self.stages - 1):
            kb_p = block_begin + Int32(s)
            if kb_p < block_end:
                if const_expr(self.collapsed_ab):
                    self._issue_collapsed(
                        ring + Int32(s * self.stage_bytes),
                        a_src0,
                        b_src0,
                        ab_dst0,
                        m_rem,
                        n_rem,
                        sa_src,
                        sa_live,
                        sa_kb_stride,
                        sfa_linear,
                        tidx,
                        ch0,
                        kb_p,
                    )
                else:
                    self._issue(
                        ring + Int32(s * self.stage_bytes),
                        a_src,
                        a_dst,
                        a_live,
                        b_src,
                        b_dst,
                        b_live,
                        sa_src,
                        sa_live,
                        sa_kb_stride,
                        sfa_linear,
                        tidx,
                        kb_p,
                    )
            cute.arch.cp_async_commit_group()

        if const_expr(self.promote):
            has_first_kb = block_begin < block_end
            if const_expr(self.direct_sa):
                kb0_sa_sf = Int64(block_begin * sa_kb_stride_i32)
                for mt in cutlass.range_constexpr(self.mt):
                    for h in cutlass.range_constexpr(2):
                        row_off = Int32(16 * mt + 8 * h)
                        addr_sa = (
                            sa_warp_base + Int64(row_off * sa_row_delta_i32) + kb0_sa_sf
                        )
                        live_sa = has_first_kb & (row_off < sa_m_rem)
                        sa_w[2 * mt + h] = self._ld_sb_word(
                            addr_sa, sfa_linear, block_begin, live_sa
                        )
            kb0_sf = (
                Int64(block_begin * sb_kb_stride_i32)
                if const_expr(self.w11c)
                else Int64(block_begin) * sb_kb_stride
            )
            if const_expr(self.collapsed_sb):
                for nt in cutlass.range_constexpr(self.nt):
                    if const_expr(self.w11c):
                        addr0 = (
                            sb_base + Int64(Int32(8 * nt) * sb_c1_delta_i32) + kb0_sf
                        )
                        addr1 = addr0 + Int64(sb_c1_delta_i32)
                    else:
                        addr0 = sb_base + Int64(8 * nt) * sb_c1_delta + kb0_sf
                        addr1 = addr0 + sb_c1_delta
                    live_nt = (
                        has_first_kb
                        if const_expr(self.b_aligned_n)
                        else (has_first_kb & (Int32(8 * nt) < sb_n_rem))
                    )
                    sb_c0_w[nt] = self._ld_sb_word(
                        addr0, sfb_linear, block_begin, live_nt
                    )
                    sb_c1_w[nt] = self._ld_sb_word(
                        addr1, sfb_linear, block_begin, live_nt
                    )
            else:
                for nt in cutlass.range_constexpr(self.nt):
                    sb_c0_w[nt] = self._ld_sb_word(
                        sb_c0_src[nt] + kb0_sf,
                        sfb_linear,
                        block_begin,
                        sb_live[nt] & has_first_kb,
                    )
                    sb_c1_w[nt] = self._ld_sb_word(
                        sb_c1_src[nt] + kb0_sf,
                        sfb_linear,
                        block_begin,
                        sb_live[nt] & has_first_kb,
                    )

        ring_end = ring + Int32(self.stages * self.stage_bytes)
        ring_ptrs = cute.make_rmem_tensor(cute.make_layout((2,), stride=(1,)), Int32)
        ring_ptrs[0] = ring
        ring_ptrs[1] = ring + Int32(
            ((self.stages - 1) % self.stages) * self.stage_bytes
        )
        loop_iters = (
            self.k_blocks if const_expr(self.slices == 1) else (block_end - block_begin)
        )
        for step_idx in cutlass.range(loop_iters, unroll=1):
            kb = block_begin + Int32(step_idx)
            stage_ptr = ring_ptrs[0]
            issue_ptr = ring_ptrs[1]
            cute.arch.cp_async_wait_group(self.stages - 2)
            cute.arch.sync_threads()
            nxt_kb = kb + Int32(self.stages - 1)
            if nxt_kb < block_end:
                if const_expr(self.collapsed_ab):
                    self._issue_collapsed(
                        issue_ptr,
                        a_src0,
                        b_src0,
                        ab_dst0,
                        m_rem,
                        n_rem,
                        sa_src,
                        sa_live,
                        sa_kb_stride,
                        sfa_linear,
                        tidx,
                        ch0,
                        nxt_kb,
                    )
                else:
                    self._issue(
                        issue_ptr,
                        a_src,
                        a_dst,
                        a_live,
                        b_src,
                        b_dst,
                        b_live,
                        sa_src,
                        sa_live,
                        sa_kb_stride,
                        sfa_linear,
                        tidx,
                        nxt_kb,
                    )
            cute.arch.cp_async_commit_group()
            if const_expr(self.promote and not self.direct_sa):
                for mt in cutlass.range_constexpr(self.mt):
                    for h in cutlass.range_constexpr(2):
                        w_sa = ld_shared_u32(
                            stage_ptr
                            + Int32(self.sa_off)
                            + (
                                wm_i * Int32(self.warp_rows)
                                + Int32(16 * mt + 8 * h)
                                + g
                            )
                            * Int32(4)
                        )
                        if const_expr(self.k_odd_64):
                            if kb == Int32(self.k_blocks - 1):
                                w_sa = (w_sa & Uint32(0xFFFF)) | Uint32(0x7F7F0000)
                        sa_w[2 * mt + h] = w_sa
            self._load_frags(afr, bfr, 0, stage_ptr, a_row, a_half, b_row, b_half, 0)
            for st in cutlass.range_constexpr(4):
                buf = st % 2
                if const_expr(st < 3):
                    self._load_frags(
                        afr,
                        bfr,
                        1 - buf,
                        stage_ptr,
                        a_row,
                        a_half,
                        b_row,
                        b_half,
                        st + 1,
                    )
                if const_expr(self.promote):
                    if const_expr(not self.w11c):
                        for mt in cutlass.range_constexpr(self.mt):
                            fa_lo[mt] = _ue8m0_byte_to_f32(sa_w[2 * mt], st)
                            fa_hi[mt] = _ue8m0_byte_to_f32(sa_w[2 * mt + 1], st)
                        for nt in cutlass.range_constexpr(self.nt):
                            fb0[nt] = _ue8m0_byte_to_f32(sb_c0_w[nt], st)
                            fb1[nt] = _ue8m0_byte_to_f32(sb_c1_w[nt], st)
                    else:
                        for nt in cutlass.range_constexpr(self.nt):
                            fb0[nt] = _ue8m0_byte_to_f32_fast(sb_c0_w[nt], st)
                            fb1[nt] = _ue8m0_byte_to_f32_fast(sb_c1_w[nt], st)
                    if const_expr(st == 3):
                        # sb_c0_w/sb_c1_w are dead once st==3 extracts fb0/fb1;
                        # reload next K-block directly in place (saves 2*nt regs)
                        # and overlap latency across st==3 MMAs + barrier + ldmatrix.
                        nxt_sb_kb = kb + Int32(1)
                        has_next_kb = nxt_sb_kb < block_end
                        nxt_sb_sf = (
                            Int64(nxt_sb_kb * sb_kb_stride_i32)
                            if const_expr(self.w11c)
                            else Int64(nxt_sb_kb) * sb_kb_stride
                        )
                        if const_expr(self.collapsed_sb):
                            for nt in cutlass.range_constexpr(self.nt):
                                if const_expr(self.w11c):
                                    addr0 = (
                                        sb_base
                                        + Int64(Int32(8 * nt) * sb_c1_delta_i32)
                                        + nxt_sb_sf
                                    )
                                    addr1 = addr0 + Int64(sb_c1_delta_i32)
                                else:
                                    addr0 = (
                                        sb_base
                                        + Int64(8 * nt) * sb_c1_delta
                                        + nxt_sb_sf
                                    )
                                    addr1 = addr0 + sb_c1_delta
                                live_nt = (
                                    has_next_kb
                                    if const_expr(self.b_aligned_n)
                                    else (has_next_kb & (Int32(8 * nt) < sb_n_rem))
                                )
                                sb_c0_w[nt] = self._ld_sb_word(
                                    addr0, sfb_linear, nxt_sb_kb, live_nt
                                )
                                sb_c1_w[nt] = self._ld_sb_word(
                                    addr1, sfb_linear, nxt_sb_kb, live_nt
                                )
                        else:
                            for nt in cutlass.range_constexpr(self.nt):
                                sb_c0_w[nt] = self._ld_sb_word(
                                    sb_c0_src[nt] + nxt_sb_sf,
                                    sfb_linear,
                                    nxt_sb_kb,
                                    sb_live[nt] & has_next_kb,
                                )
                                sb_c1_w[nt] = self._ld_sb_word(
                                    sb_c1_src[nt] + nxt_sb_sf,
                                    sfb_linear,
                                    nxt_sb_kb,
                                    sb_live[nt] & has_next_kb,
                                )
                for mt in cutlass.range_constexpr(self.mt):
                    fa = (buf * self.mt + mt) * 4
                    fa_lo_m = Float32(1.0)
                    fa_hi_m = Float32(1.0)
                    if const_expr(self.promote and self.w11c):
                        fa_lo_m = _ue8m0_byte_to_f32_fast(sa_w[2 * mt], st)
                        fa_hi_m = _ue8m0_byte_to_f32_fast(sa_w[2 * mt + 1], st)
                        if const_expr(self.direct_sa and st == 3):
                            # sa_w[2*mt..2*mt+1] are dead for kb once decoded;
                            # prefetch kb+1 in place before this mt's MMA loop.
                            nxt_sa_kb = kb + Int32(1)
                            has_nxt_sa = nxt_sa_kb < block_end
                            nxt_sa_sf = Int64(nxt_sa_kb * sa_kb_stride_i32)
                            for h in cutlass.range_constexpr(2):
                                row_off = Int32(16 * mt + 8 * h)
                                addr_sa = (
                                    sa_warp_base
                                    + Int64(row_off * sa_row_delta_i32)
                                    + nxt_sa_sf
                                )
                                live_sa = has_nxt_sa & (row_off < sa_m_rem)
                                sa_w[2 * mt + h] = self._ld_sb_word(
                                    addr_sa, sfa_linear, nxt_sa_kb, live_sa
                                )
                    for nt in cutlass.range_constexpr(self.nt):
                        fb = (buf * self.nt + nt) * 2
                        o = (mt * self.nt + nt) * 4
                        if const_expr(self.promote):
                            if const_expr(self.w11c):
                                # Wave 11C MMA-first order: issue Tensor Core MMA
                                # before scale FMULs to hide FMUL latency under
                                # the 32-cycle MMA and keep scale products short-lived.
                                zero = Float32(0.0)
                                d0, d1, d2, d3 = _mma_m16n8k32_e4m3_dispatch(
                                    zero,
                                    zero,
                                    zero,
                                    zero,
                                    afr[fa],
                                    afr[fa + 1],
                                    afr[fa + 2],
                                    afr[fa + 3],
                                    bfr[fb],
                                    bfr[fb + 1],
                                    self.use_f16_mma,
                                )
                                s_lo0 = _mul_rn_f32(fa_lo_m, fb0[nt])
                                s_lo1 = _mul_rn_f32(fa_lo_m, fb1[nt])
                                s_hi0 = _mul_rn_f32(fa_hi_m, fb0[nt])
                                s_hi1 = _mul_rn_f32(fa_hi_m, fb1[nt])
                                acc[o] = _fma_rn_f32(d0, s_lo0, acc[o])
                                acc[o + 1] = _fma_rn_f32(d1, s_lo1, acc[o + 1])
                                acc[o + 2] = _fma_rn_f32(d2, s_hi0, acc[o + 2])
                                acc[o + 3] = _fma_rn_f32(d3, s_hi1, acc[o + 3])
                            else:
                                s_lo0 = _mul_rn_f32(fa_lo[mt], fb0[nt])
                                s_lo1 = _mul_rn_f32(fa_lo[mt], fb1[nt])
                                s_hi0 = _mul_rn_f32(fa_hi[mt], fb0[nt])
                                s_hi1 = _mul_rn_f32(fa_hi[mt], fb1[nt])
                                zero = Float32(0.0)
                                d0, d1, d2, d3 = _mma_m16n8k32_e4m3_dispatch(
                                    zero,
                                    zero,
                                    zero,
                                    zero,
                                    afr[fa],
                                    afr[fa + 1],
                                    afr[fa + 2],
                                    afr[fa + 3],
                                    bfr[fb],
                                    bfr[fb + 1],
                                    self.use_f16_mma,
                                )
                                acc[o] = _fma_rn_f32(d0, s_lo0, acc[o])
                                acc[o + 1] = _fma_rn_f32(d1, s_lo1, acc[o + 1])
                                acc[o + 2] = _fma_rn_f32(d2, s_hi0, acc[o + 2])
                                acc[o + 3] = _fma_rn_f32(d3, s_hi1, acc[o + 3])
                        else:
                            acc[o], acc[o + 1], acc[o + 2], acc[o + 3] = (
                                _mma_m16n8k32_e4m3_dispatch(
                                    acc[o],
                                    acc[o + 1],
                                    acc[o + 2],
                                    acc[o + 3],
                                    afr[fa],
                                    afr[fa + 1],
                                    afr[fa + 2],
                                    afr[fa + 3],
                                    bfr[fb],
                                    bfr[fb + 1],
                                    self.use_f16_mma,
                                )
                            )
            next_stage = stage_ptr + Int32(self.stage_bytes)
            ring_ptrs[0] = ring if next_stage >= ring_end else next_stage
            next_issue = issue_ptr + Int32(self.stage_bytes)
            ring_ptrs[1] = ring if next_issue >= ring_end else next_issue
        cute.arch.cp_async_wait_group(0)

        alpha_val = Float32(1.0)
        if const_expr(not self.alpha_is_one):
            alpha_t = cute.make_tensor(alpha_ptr, cute.make_layout((1,)))
            alpha_val = Float32(alpha_t[0])

        if const_expr(self.vec_epilogue):
            # Reuse the idle SMEM ring with +16B/row padding (zero bank conflicts on
            # both warp st.shared.u32 write-in and CTA ld.shared.v4.u32 read-out) to
            # emit 100% full-sector coalesced 16-byte global stores (4x fewer stores
            # and 2x less L2 write-allocate traffic than uncoalesced 4B st.global.u32).
            cute.arch.sync_threads()
            for mt in cutlass.range_constexpr(self.mt):
                for h in cutlass.range_constexpr(2):
                    lrow = wm_i * Int32(self.warp_rows) + Int32(16 * mt + 8 * h) + g
                    for nt in cutlass.range_constexpr(self.nt):
                        lcol = (
                            wn_i * Int32(self.warp_cols) + Int32(8 * nt) + Int32(2) * j
                        )
                        o = (mt * self.nt + nt) * 4 + 2 * h
                        v0 = acc[o]
                        v1 = acc[o + 1]
                        if const_expr(not self.alpha_is_one):
                            v0 = v0 * alpha_val
                            v1 = v1 * alpha_val
                        packed = (
                            _pack_f16x2(v0, v1)
                            if const_expr(self.c_dtype == cutlass.Float16)
                            else _pack_bf16x2(v0, v1)
                        )
                        _st_shared_u32(
                            ring + lrow * Int32(self.epi_row_bytes) + lcol * Int32(2),
                            packed,
                        )
            cute.arch.sync_threads()
            if const_expr(self.quantize_c):
                # Quantize BF16-rounded SMEM tile directly into MXFP8 E4M3 + UE8M0
                # (scale_rows & F8_128x4 scale_mma) at 0-ULP parity with standalone
                # wo_a -> quantize_b, skipping the BF16 HBM staging store.
                chunks_per_row = self.bn // 32
                q_total_tasks = self.bm * chunks_per_row
                q_subgroups = self.threads // 4
                q_iters = (q_total_tasks + q_subgroups - 1) // q_subgroups
                quant_lane = tidx & Int32(3)
                quant_subgroup = tidx >> Int32(2)
                qc_width = self.n * self.groups
                qc_chunks_total = qc_width // 32
                qc_k_tiles = (qc_width + 127) // 128
                qc_val_base = Int64(quant_c_values_ptr.toint())
                qc_srows_base = Int64(quant_c_scale_rows_ptr.toint())
                qc_smma_base = Int64(quant_c_scale_mma_ptr.toint())
                erow = Int32(0)
                qchunk = Int32(0)
                row = Int32(0)
                local_n = Int32(0)
                qmax = Float32(0.0)
                qscale_byte = Uint32(127)
                for q_iter in cutlass.range_constexpr(q_iters):
                    q_task = quant_subgroup + Int32(q_iter * q_subgroups)
                    if const_expr(q_iters * q_subgroups == q_total_tasks) or (
                        q_task < Int32(q_total_tasks)
                    ):
                        erow = q_task // Int32(chunks_per_row)
                        qchunk = q_task - erow * Int32(chunks_per_row)
                        row = m0 + erow
                        local_n = n0 + qchunk * Int32(32)
                        w0, w1, w2, w3 = _ld_shared_v4_u32(
                            ring
                            + erow * Int32(self.epi_row_bytes)
                            + (qchunk * Int32(4) + quant_lane) * Int32(16)
                        )
                        v0, v1 = bfloat2_to_float2_scaled(w0, Float32(1.0))
                        v2, v3 = bfloat2_to_float2_scaled(w1, Float32(1.0))
                        v4, v5 = bfloat2_to_float2_scaled(w2, Float32(1.0))
                        v6, v7 = bfloat2_to_float2_scaled(w3, Float32(1.0))
                        qmax = fmax_f32(
                            fmax_f32(
                                fmax_f32(fabs_f32(v0), fabs_f32(v1)),
                                fmax_f32(fabs_f32(v2), fabs_f32(v3)),
                            ),
                            fmax_f32(
                                fmax_f32(fabs_f32(v4), fabs_f32(v5)),
                                fmax_f32(fabs_f32(v6), fabs_f32(v7)),
                            ),
                        )
                        for q_shift in cutlass.range_constexpr(2):
                            qmax = fmax_f32(
                                qmax,
                                cute.arch.shuffle_sync_bfly(qmax, offset=1 << q_shift),
                            )
                        _, qscale_byte = pow2_ceil_ue8m0(
                            qmax * Float32(1.0 / FLOAT8_E4M3_MAX)
                        )
                        if qmax == Float32(0.0):
                            qscale_byte = Uint32(127)
                        qinv = ue8m0_to_output_scale(qscale_byte)
                        plo = cvt_f32x4_to_e4m3x4(
                            v0 * qinv, v1 * qinv, v2 * qinv, v3 * qinv
                        )
                        phi = cvt_f32x4_to_e4m3x4(
                            v4 * qinv, v5 * qinv, v6 * qinv, v7 * qinv
                        )
                        payload = (Uint64(phi) << Uint64(32)) | Uint64(plo)
                        if row < m and local_n < Int32(self.n):
                            q_global_chunk = Int32(grp) * Int32(self.n // 32) + (
                                local_n >> Int32(5)
                            )
                            q_global_col = q_global_chunk * Int32(
                                32
                            ) + quant_lane * Int32(8)
                            st_global_u64(
                                qc_val_base
                                + Int64(row) * Int64(qc_width)
                                + Int64(q_global_col),
                                payload,
                            )
                            if quant_lane == Int32(0):
                                if const_expr(self.quantize_c_write_scale_rows):
                                    _st_global_u8(
                                        qc_srows_base
                                        + Int64(row) * Int64(qc_chunks_total)
                                        + Int64(q_global_chunk),
                                        qscale_byte,
                                    )
                                mma_off = (
                                    Int64(row % Int32(32)) * Int64(16)
                                    + Int64((row // Int32(32)) % Int32(4)) * Int64(4)
                                    + Int64(row // Int32(128)) * Int64(qc_k_tiles * 512)
                                    + Int64(q_global_chunk % Int32(4))
                                    + Int64(q_global_chunk // Int32(4)) * Int64(512)
                                )
                                _st_global_u8(qc_smma_base + mma_off, qscale_byte)
            else:
                res_base = (
                    Int64(residual_ptr.toint()) + grp * live * Int64(self.n) * Int64(2)
                    if const_expr(self.has_residual)
                    else Int64(0)
                )
                rope_base = (
                    Int64(rope_cos_sin_ptr.toint())
                    if const_expr(self.rope_dim > 0)
                    else Int64(0)
                )
                for step in cutlass.range_constexpr(
                    self.epi_total_vecs // self.threads
                ):
                    v = tidx + Int32(step * self.threads)
                    erow = v // Int32(self.epi_n_vecs)
                    ecol_vec = v % Int32(self.epi_n_vecs)
                    row = m0 + erow
                    col = n0 + ecol_vec * Int32(8)
                    in_bounds = (
                        row < m
                        if const_expr(self.b_aligned_n)
                        else (row < m and col < Int32(self.n))
                    )
                    w0 = Uint32(0)
                    w1 = Uint32(0)
                    w2 = Uint32(0)
                    w3 = Uint32(0)
                    if const_expr(self.rope_dim > 0):
                        c0 = Float32(1.0)
                        c1 = Float32(1.0)
                        c2 = Float32(1.0)
                        c3 = Float32(1.0)
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                    if in_bounds:
                        w0, w1, w2, w3 = _ld_shared_v4_u32(
                            ring
                            + erow * Int32(self.epi_row_bytes)
                            + ecol_vec * Int32(16)
                        )
                        elem_byte_off = (
                            Int64(row) * Int64(self.n) + Int64(col)
                        ) * Int64(2)
                        if const_expr(self.has_residual):
                            rw0, rw1, rw2, rw3 = ld_global_v4_u32(
                                res_base + elem_byte_off
                            )
                            w0 = _add_bf16x2_f32(w0, rw0)
                            w1 = _add_bf16x2_f32(w1, rw1)
                            w2 = _add_bf16x2_f32(w2, rw2)
                            w3 = _add_bf16x2_f32(w3, rw3)
                        if const_expr(self.rope_dim > 0):
                            head_off = col % Int32(self.rope_head_dim)
                            rope_start = Int32(self.rope_head_dim - 64)
                            if head_off >= rope_start:
                                pair0 = (head_off - rope_start) >> Int32(1)
                                cs_row_base = rope_base + Int64(row) * Int64(64 * 4)
                                if const_expr(self.rope_split):
                                    c0, c1, c2, c3 = _ld_global_nc_v4_f32(
                                        cs_row_base + Int64(pair0) * Int64(4)
                                    )
                                    s0, s1, s2, s3 = _ld_global_nc_v4_f32(
                                        cs_row_base + Int64(32 + pair0) * Int64(4)
                                    )
                                else:
                                    c0, s0, c1, s1 = _ld_global_nc_v4_f32(
                                        cs_row_base + Int64(pair0 * Int32(2)) * Int64(4)
                                    )
                                    c2, s2, c3, s3 = _ld_global_nc_v4_f32(
                                        cs_row_base
                                        + Int64(pair0 * Int32(2) + Int32(4)) * Int64(4)
                                    )
                                if const_expr(self.rope_inverse):
                                    s0 = -s0
                                    s1 = -s1
                                    s2 = -s2
                                    s3 = -s3
                                w0 = _rot_bf16x2_f32(w0, c0, s0)
                                w1 = _rot_bf16x2_f32(w1, c1, s1)
                                w2 = _rot_bf16x2_f32(w2, c2, s2)
                                w3 = _rot_bf16x2_f32(w3, c3, s3)
                        _st_global_v4_u32(
                            c_base + elem_byte_off,
                            w0,
                            w1,
                            w2,
                            w3,
                        )
        else:
            for mt in cutlass.range_constexpr(self.mt):
                for h in cutlass.range_constexpr(2):
                    row = m0 + wm_i * Int32(self.warp_rows) + Int32(16 * mt + 8 * h) + g
                    if row < m:
                        for nt in cutlass.range_constexpr(self.nt):
                            col = (
                                n0
                                + wn_i * Int32(self.warp_cols)
                                + Int32(8 * nt)
                                + Int32(2) * j
                            )
                            if col < Int32(self.n):
                                o = (mt * self.nt + nt) * 4 + 2 * h
                                v0 = acc[o]
                                v1 = acc[o + 1]
                                if const_expr(not self.alpha_is_one):
                                    v0 = v0 * alpha_val
                                    v1 = v1 * alpha_val
                                addr = c_base + (
                                    Int64(row) * Int64(self.n) + Int64(col)
                                ) * Int64(c_bytes)
                                if const_expr(self.c_dtype == cutlass.Float32):
                                    if const_expr(self.w13d):
                                        _st_global_v2_f32(addr, v0, v1)
                                    else:
                                        target = cute.make_ptr(
                                            Float32,
                                            addr,
                                            cute.AddressSpace.gmem,
                                            assumed_align=4,
                                        )
                                        target[0] = v0
                                        target[1] = v1
                                elif const_expr(self.c_dtype == cutlass.Float16):
                                    st_global_u32(addr, _pack_f16x2(v0, v1))
                                else:
                                    st_global_u32(addr, _pack_bf16x2(v0, v1))


class Sm89RowSplitLaunch:
    """One pointer-ABI entry over 1..3 SM89 kernels picked by runtime live ``m``."""

    def __init__(self, parts):
        self.parts = list(parts)
        if not 1 <= len(self.parts) <= 3:
            raise ValueError("SM89 row split takes one to three kernels")

    def key(self) -> tuple:
        return ("sm89_rows",) + tuple(
            (rows, launch.key()) for rows, launch in self.parts
        )

    @cute.jit
    def __call__(
        self,
        a_ptr: cute.Pointer,
        b_ptr: cute.Pointer,
        sfa_ptr: cute.Pointer,
        sfb_ptr: cute.Pointer,
        c_ptr: cute.Pointer,
        quant_c_values_ptr: cute.Pointer,
        quant_c_scale_rows_ptr: cute.Pointer,
        quant_c_scale_mma_ptr: cute.Pointer,
        alpha_ptr: cute.Pointer,
        residual_ptr: cute.Pointer,
        rope_cos_sin_ptr: cute.Pointer,
        m: Int32,
        sfa_linear: Int32,
        sfb_linear: Int32,
        current_stream: cuda.CUstream,
    ):
        args = (
            a_ptr,
            b_ptr,
            sfa_ptr,
            sfb_ptr,
            c_ptr,
            quant_c_values_ptr,
            quant_c_scale_rows_ptr,
            quant_c_scale_mma_ptr,
            alpha_ptr,
            residual_ptr,
            rope_cos_sin_ptr,
            m,
            sfa_linear,
            sfb_linear,
            current_stream,
        )
        if const_expr(len(self.parts) == 1):
            self.parts[0][1](*args)
        elif const_expr(len(self.parts) == 2):
            if m <= Int32(self.parts[0][0]):
                self.parts[0][1](*args)
            else:
                self.parts[1][1](*args)
        else:
            if m <= Int32(self.parts[0][0]):
                self.parts[0][1](*args)
            elif m <= Int32(self.parts[1][0]):
                self.parts[1][1](*args)
            else:
                self.parts[2][1](*args)


class _Sm89SplitKReduceKernel:
    """Vectorized 1D CuTe reduction for Wave 13D internal split-K FP32 -> BF16/FP16."""

    def __init__(self, slices: int, c_dtype: Type[cutlass.Numeric]):
        self.slices = int(slices)
        self.c_dtype = c_dtype
        if self.slices not in (2, 4):
            raise ValueError(
                f"SM89 split-K reduce requires slices in (2, 4), got {slices}"
            )
        if self.c_dtype not in (cutlass.BFloat16, cutlass.Float16):
            raise ValueError(
                f"SM89 split-K reduce requires BF16 or FP16 output, got {c_dtype}"
            )
        self.threads = 256

    def key(self) -> tuple:
        return ("sm89_splitk_reduce", self.slices, self.c_dtype.__name__)

    @cute.jit
    def __call__(
        self,
        partial_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        total_elems: Int32,
        current_stream: cuda.CUstream,
    ):
        total_vecs = (total_elems + Int32(3)) >> Int32(2)
        grid_x = cutlass.max(
            (total_vecs + Int32(self.threads - 1)) // Int32(self.threads), Int32(1)
        )
        self.kernel(partial_ptr, out_ptr, total_elems).launch(
            grid=(grid_x, 1, 1),
            block=(self.threads, 1, 1),
            stream=current_stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_ptr: cute.Pointer,
        out_ptr: cute.Pointer,
        total_elems: Int32,
    ):
        tidx = Int32(cute.arch.thread_idx()[0])
        bidx = Int32(cute.arch.block_idx()[0])
        elem = (bidx * Int32(self.threads) + tidx) << Int32(2)
        if elem < total_elems:
            p_base = Int64(partial_ptr.toint())
            o_base = Int64(out_ptr.toint())
            stride_bytes = Int64(total_elems) * Int64(4)
            elem_f32_off = Int64(elem) * Int64(4)
            v0, v1, v2, v3 = _ld_global_v4_f32(p_base + elem_f32_off)
            for s in cutlass.range_constexpr(1, self.slices):
                t0, t1, t2, t3 = _ld_global_v4_f32(
                    p_base + Int64(s) * stride_bytes + elem_f32_off
                )
                v0 = v0 + t0
                v1 = v1 + t1
                v2 = v2 + t2
                v3 = v3 + t3
            if const_expr(self.c_dtype == cutlass.Float16):
                p0 = _pack_f16x2(v0, v1)
                p1 = _pack_f16x2(v2, v3)
            else:
                p0 = _pack_bf16x2(v0, v1)
                p1 = _pack_bf16x2(v2, v3)
            _st_global_v2_u32(o_base + Int64(elem) * Int64(2), p0, p1)


_SM89_SPLITK_SCRATCH_FLOATS = 2_097_152  # Cap per-call ephemeral FP32 scratch at 8 MiB


def _alloc_sm89_splitk_scratch(
    device: torch.device,
    stream_int: Optional[int],
    num_floats: int,
    c_tensor_gpu: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Allocate an ephemeral right-sized FP32 scratch buffer on the launch stream.

    Matches ``b12x._lib.dense_gemm.execution._dense_split_storage``: releases on
    return (zero pinned blocks in ``CoreStorage.transient()``), allocates inside
    the active capture mempool during CUDA Graph capture (100% relocatable in
    exported cores), and keeps concurrent forked streams disjoint.
    """
    if device.type != "cuda" or getattr(c_tensor_gpu, "fake_mode", None) is not None:
        return None
    cur_stream_int = int(torch.cuda.current_stream(device).cuda_stream)
    if stream_int is not None and int(stream_int) != cur_stream_int:
        stream_obj = (
            torch.cuda.default_stream(device)
            if int(stream_int) == 0
            else torch.cuda.ExternalStream(int(stream_int), device=device)
        )
        with torch.cuda.stream(stream_obj):
            return torch.empty((num_floats,), dtype=torch.float32, device=device)
    return torch.empty((num_floats,), dtype=torch.float32, device=device)


def _select_sm89_launch(
    *,
    n: int,
    k: int,
    l: int,
    c_dtype: Type[cutlass.Numeric],
    mma_tiler_mn: tuple[int, int],
    split_k_slices: int,
    sm_count: int,
    alpha_is_one: bool,
    plain_fp8: bool,
    use_f16_mma: bool,
    quantize_c: bool = False,
    quantize_c_write_scale_rows: bool = True,
    has_residual: bool = False,
    rope_head_dim: int = 0,
    rope_dim: int = 0,
    rope_split: bool = False,
    rope_inverse: bool = False,
    w13d: Optional[bool] = None,
):
    """Select an SM89 kernel (or row-split launcher) matching ``mma_tiler_mn``."""
    promote = not plain_fp8
    tile_m, tile_n = int(mma_tiler_mn[0]), int(mma_tiler_mn[1])
    if n <= 0 or k <= 0 or l <= 0:
        raise ValueError(
            f"SM89 dense launch requires positive N, K, and L, got N={n}, K={k}, L={l}"
        )
    if sm_count <= 0:
        raise ValueError(
            f"SM89 dense launch requires positive sm_count, got {sm_count}"
        )
    if tile_m <= 0 or tile_n <= 0:
        raise ValueError(
            f"SM89 dense launch requires positive mma_tiler_mn, got {(tile_m, tile_n)}"
        )
    if rope_dim < 0 or rope_head_dim < 0:
        raise ValueError(
            f"SM89 dense launch requires non-negative RoPE dimensions, "
            f"got rope_dim={rope_dim}, rope_head_dim={rope_head_dim}"
        )
    k_blocks = (k + 127) // 128
    validate_sm89_split(
        split_k_slices, k, l, epilogue=quantize_c or has_residual or rope_dim > 0
    )
    if split_k_slices > 1 and c_dtype != cutlass.Float32:
        raise ValueError("SM89 split-K requires FP32 partial outputs")
    slices = split_k_slices

    # Choose spill-free SM89 GEMM tile and warp layout for prefill / fallback.
    # Never emit 128x128 on SM89 (254..255 regs -> +26 MiB local memory spill).
    # Respect explicit (16,64), (32,64), (32,128), (64,64), (64,128), (128,64)
    # so autotune can race all fast tiles cleanly; map (128,128) (and
    # unautotuned grouped wo_a) to the measured SM89 shape winner.
    stages_env = os.getenv("B12X_SM89_DENSE_STAGES", "").strip()
    w11c = sm89_dense_w11c_enabled()
    w13d_on = sm89_dense_w13d_enabled(w13d)

    def _make_gemm(tm: int, tn: int):
        if tm >= 128 and tn >= 128:
            # Keep narrow-N shapes (N < 1024, e.g. TP8 N=512..640) on (64, 64)
            # (3 CTAs/SM, 2x more N-tiles; +23.8% measured at M=4096 N=640),
            # while keeping N=1024..2048 at M>=4096 on (64, 128) (+10.2% measured).
            if k <= 2048 or n >= 4096 or n < 1024:
                bm, bn, wl = 64, 64, (2, 2)
            else:
                bm, bn, wl = 64, 128, (2, 4)

        elif tm >= 128:
            if l > 1 and n <= 1024:
                bm, bn, wl = 64, 64, (2, 2)
            else:
                bm, bn, wl = 128, 64, (4, 2)
        elif w13d_on and tm <= 16:
            bm, bn, wl = 16, 64, (1, 2)
        elif tm <= 32 and tn >= 128 and n >= 128:
            bm, bn, wl = 32, 128, (2, 4)
        elif tm <= 32:
            bm, bn, wl = 32, 64, (2, 2)
        elif tn >= 128 and n >= 128:
            bm, bn, wl = 64, 128, (2, 4)
        else:
            bm, bn, wl = 64, 64, (2, 2)
        # On SM89 (100 KiB SMEM carveout, 1 KiB/CTA reserved):
        # - Wave 11C (direct L1 sa): stages=2 shrinks 64x64 to 32,768 B <= 33,024 B
        #   (3 CTAs/SM = 342 CTAs/wave -> eliminates 2-wave spill on 252/288-CTA
        #   prefill grids), 32x64 to 24,576 B (4 CTAs/SM), 16x64 to 20,480 B
        #   (4 CTAs/SM), and 64x128/128x64 to 49,152 B <= 50,176 B (2 CTAs/SM).
        # - Legacy (W11C=0): keep Wave 10's stages=3 for 32x64/64x64 and stages=2
        #   for 64x128/128x64/32x128.
        if stages_env in ("2", "3"):
            gemm_stages = int(stages_env)
        elif w11c:
            gemm_stages = 2
        else:
            gemm_stages = 3 if (bm, bn) in ((16, 64), (32, 64), (64, 64)) else 2
        return Sm89Block32Gemm(
            n,
            k,
            groups=l,
            tile_mn=(bm, bn),
            stages=gemm_stages,
            warp_layout=wl,
            slices=slices,
            c_dtype=c_dtype,
            alpha_is_one=alpha_is_one,
            promote=promote,
            use_f16_mma=use_f16_mma,
            quantize_c=quantize_c,
            quantize_c_write_scale_rows=quantize_c_write_scale_rows,
            has_residual=has_residual,
            rope_head_dim=rope_head_dim,
            rope_dim=rope_dim,
            rope_split=rope_split,
            rope_inverse=rope_inverse,
            w11c=w11c,
            w13d=w13d_on,
        )

    if tile_m <= 32 and (not quantize_c or n % 32 == 0):
        col_groups = 1
        if k_blocks > 12:
            floor = sm_count if w13d_on else (64 if n >= 1024 else 32)
            col_groups = next(
                (c for c in (4, 2) if (n // (8 * c)) * l >= floor and n % (8 * c) == 0),
                1,
            )
        warps = 8
        if tile_m <= 16 and col_groups == 1 and (n // 8) * l < sm_count and slices == 1:
            warps = 16
        if quantize_c:
            col_groups = 4
        gemv = Sm89Block32Gemv(
            n,
            k,
            groups=l,
            max_rows=16 if tile_m <= 16 else 32,
            warps=warps,
            col_groups=col_groups,
            slices=slices,
            c_dtype=c_dtype,
            alpha_is_one=alpha_is_one,
            promote=promote,
            use_f16_mma=use_f16_mma,
            quantize_c=quantize_c,
            quantize_c_write_scale_rows=quantize_c_write_scale_rows,
            has_residual=has_residual,
            rope_head_dim=rope_head_dim,
            rope_dim=rope_dim,
            rope_split=rope_split,
            rope_inverse=rope_inverse,
            w13d=w13d_on,
        )
        fb_tm = (
            tile_m if (w13d_on and tile_m in (16, 32)) else (32 if tile_m == 32 else 64)
        )
        fallback = _make_gemm(fb_tm, tile_n)
        return Sm89RowSplitLaunch([(16 if tile_m <= 16 else 32, gemv), (0, fallback)])
    return _make_gemm(tile_m, tile_n)


def _sm89_splitk_cta_thresh(splitk_mode: str, sm_count: int) -> int:
    """Return the CTA count below which internal Split-K activates on SM89."""
    return (1 << 30) if splitk_mode in ("2", "4") else int(sm_count)


def compile_sm89_mxfp8_dense(
    *,
    n: int,
    k: int,
    l: int,
    c_l: int,
    ab_dtype: Type[cutlass.Numeric],
    sf_dtype: Type[cutlass.Numeric],
    c_dtype: Type[cutlass.Numeric],
    alpha_dtype: Type[cutlass.Numeric],
    mma_tiler_mn: tuple[int, int],
    split_k_slices: int,
    sm_count: int,
    alpha_is_one: bool,
    plain_fp8: bool,
    cached_alpha_one_fn: Callable[[torch.device], torch.Tensor],
    quantize_c: bool = False,
    quantize_c_write_scale_rows: bool = True,
    has_residual: bool = False,
    rope_head_dim: int = 0,
    rope_dim: int = 0,
    rope_split: bool = False,
    rope_inverse: bool = False,
) -> Callable:
    """Compile an SM89 MXFP8 / plain-FP8 dense GEMM with ``_get_compiled_dense_gemm`` ABI."""
    mma_mode = sm89_dense_mma_mode()
    use_f16_mma = mma_mode == "f16"
    w13d = sm89_dense_w13d_enabled()
    splitk_mode = sm89_dense_w13d_splitk_mode() if w13d else "0"
    if c_l != (split_k_slices if split_k_slices > 1 else l):
        raise ValueError("SM89 split-K output plane count differs from the launch")
    launch = _select_sm89_launch(
        n=n,
        k=k,
        l=l,
        c_dtype=c_dtype,
        mma_tiler_mn=mma_tiler_mn,
        split_k_slices=split_k_slices,
        sm_count=sm_count,
        alpha_is_one=alpha_is_one,
        plain_fp8=plain_fp8,
        use_f16_mma=use_f16_mma,
        quantize_c=quantize_c,
        quantize_c_write_scale_rows=quantize_c_write_scale_rows,
        has_residual=has_residual,
        rope_head_dim=rope_head_dim,
        rope_dim=rope_dim,
        rope_split=rope_split,
        rope_inverse=rope_inverse,
        w13d=w13d,
    )
    compile_key = (
        "sm89_mxfp8_dense",
        launch.key(),
        ("c_l", int(c_l)),
        ("mma_mode", mma_mode),
        ("w13d", bool(w13d)),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile", target=launch, cache_key=compile_key
    )

    def _make_runtime_pointers(
        input_tensors: Optional[list[torch.Tensor]],
        quant_c_tensors: Optional[list[torch.Tensor]] = None,
        residual_tensor: Optional[torch.Tensor] = None,
        rope_cos_sin_tensor: Optional[torch.Tensor] = None,
        c_dtype_override: Optional[Type[cutlass.Numeric]] = None,
    ):
        if input_tensors is None:
            a_p = b_p = sfa_p = sfb_p = c_p = alpha_p = 16
        else:
            a_t, b_t, sfa_t, sfb_t, c_t, alpha_t = input_tensors
            a_p = a_t.data_ptr()
            b_p = b_t.data_ptr()
            sfa_p = sfa_t.data_ptr()
            sfb_p = sfb_t.data_ptr()
            c_p = c_t.data_ptr() if c_t is not None else 16
            alpha_p = alpha_t.data_ptr()
        if quant_c_tensors is None:
            qc_val_p = qc_srows_p = qc_smma_p = 16
        else:
            qc_val_t, qc_srows_t, qc_smma_t = quant_c_tensors
            qc_val_p = qc_val_t.data_ptr()
            qc_srows_p = qc_srows_t.data_ptr() if qc_srows_t is not None else 16
            qc_smma_p = qc_smma_t.data_ptr()
        res_p = residual_tensor.data_ptr() if residual_tensor is not None else 16
        rope_p = (
            rope_cos_sin_tensor.data_ptr() if rope_cos_sin_tensor is not None else 16
        )
        gmem = cute.AddressSpace.gmem
        eff_c_dtype = c_dtype if c_dtype_override is None else c_dtype_override
        return [
            make_ptr(ab_dtype, a_p, gmem, assumed_align=16),
            make_ptr(ab_dtype, b_p, gmem, assumed_align=16),
            make_ptr(sf_dtype, sfa_p, gmem, assumed_align=16),
            make_ptr(sf_dtype, sfb_p, gmem, assumed_align=16),
            make_ptr(eff_c_dtype, c_p, gmem, assumed_align=16),
            make_ptr(cutlass.Float8E4M3FN, qc_val_p, gmem, assumed_align=16),
            make_ptr(cutlass.Float8E8M0FNU, qc_srows_p, gmem, assumed_align=16),
            make_ptr(cutlass.Float8E8M0FNU, qc_smma_p, gmem, assumed_align=16),
            make_ptr(alpha_dtype, alpha_p, gmem, assumed_align=16),
            make_ptr(c_dtype, res_p, gmem, assumed_align=16),
            make_ptr(cutlass.Float32, rope_p, gmem, assumed_align=16),
        ]

    compiled_kernel = b12x_compile(
        launch,
        *_make_runtime_pointers(None),
        1,
        Int32(0),
        Int32(0),
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "gemm.dense.sm89_mxfp8", 9, compile_key
        ),
    )

    # Wave 13D self-contained internal Split-K for under-occupied M <= 256,
    # N <= 5120, K >= 2048 shapes (no epilogue extensions, ungrouped BF16/FP16).
    # Keeps _lib/dense_gemm/preparation.py ABI completely unchanged while lifting
    # 32..96-CTA grids (e.g. M=64..256, N=576..1792, K=5120) to 128..288 CTAs.
    compiled_split_gemm = None
    compiled_reduce = None
    splitk_slices = 1
    splitk_min_m = 0
    splitk_max_m = 0
    splitk_bm = 64
    splitk_n_tiles = 1
    splitk_cta_thresh = 0
    has_epilogue_ext = bool(quantize_c) or bool(has_residual) or int(rope_dim) > 0
    k_blocks = (int(k) + 127) // 128
    base_gemm = (
        launch.parts[-1][1] if isinstance(launch, Sm89RowSplitLaunch) else launch
    )
    if (
        w13d
        and splitk_mode != "0"
        and int(l) == 1
        and int(split_k_slices) == 1
        and not has_epilogue_ext
        and c_dtype in (cutlass.BFloat16, cutlass.Float16)
        and isinstance(base_gemm, Sm89Block32Gemm)
        and int(n) % 4 == 0
        and int(n) <= 5120
        and int(k) >= 2048
        and k_blocks >= 16
        and int(base_gemm.bm) <= 64
    ):
        if splitk_mode in ("2", "4"):
            internal_sl = int(splitk_mode)
        elif int(n) <= 1024 and int(base_gemm.n_tiles) * 4 < int(sm_count):
            # E.g. N=576 (n_tiles=9), N=1024 (n_tiles=16): M=224/256 with bm=64
            # has 36..64 CTAs -> 4-way split lifts to 144..256 CTAs (1.35-1.39x).
            internal_sl = 4
        else:
            internal_sl = 2
        if internal_sl <= k_blocks:
            # Allow under-occupied M <= 1024 narrow-N shapes (e.g. M=512, N=512
            # -> 64 < 114 CTAs) into Split-K while staying bounded by the 8 MiB
            # scratch ceiling and strict live ctas < sm_count gating.
            cap_m = min(1024, _SM89_SPLITK_SCRATCH_FLOATS // (internal_sl * int(n)))

            min_m = (
                int(launch.parts[0][0]) if isinstance(launch, Sm89RowSplitLaunch) else 0
            )
            # Activate when live M in (min_m, cap_m] strictly under-occupies the
            # GPU (ctas < sm_count), or when forced via env. Tightening to
            # int(sm_count) unconditionally avoids the 0.94x regression at
            # M=256, N=2112 where 132 CTAs < int(1.25 * 114) = 142 fired Split-K2.
            cta_thresh = _sm89_splitk_cta_thresh(splitk_mode, sm_count)

            min_live_m = min_m + 1
            min_live_ctas = (
                (min_live_m + int(base_gemm.bm) - 1) // int(base_gemm.bm)
            ) * int(base_gemm.n_tiles)
            if cap_m > min_m and min_live_ctas < cta_thresh:
                split_gemm = Sm89Block32Gemm(
                    n,
                    k,
                    groups=1,
                    tile_mn=(base_gemm.bm, base_gemm.bn),
                    stages=base_gemm.stages,
                    warp_layout=(base_gemm.wm, base_gemm.wn),
                    slices=internal_sl,
                    c_dtype=cutlass.Float32,
                    alpha_is_one=alpha_is_one,
                    promote=not plain_fp8,
                    use_f16_mma=use_f16_mma,
                    w11c=base_gemm.w11c,
                    w13d=True,
                )
                reduce_kernel = _Sm89SplitKReduceKernel(internal_sl, c_dtype)
                split_key = (
                    "sm89_mxfp8_dense_isk",
                    split_gemm.key(),
                    ("mma_mode", mma_mode),
                )
                reduce_key = ("sm89_mxfp8_dense_isk_red", reduce_kernel.key())
                raise_if_kernel_resolution_frozen(
                    "cute.compile", target=split_gemm, cache_key=split_key
                )
                raise_if_kernel_resolution_frozen(
                    "cute.compile", target=reduce_kernel, cache_key=reduce_key
                )
                compiled_split_gemm = b12x_compile(
                    split_gemm,
                    *_make_runtime_pointers(None, c_dtype_override=cutlass.Float32),
                    1,
                    Int32(0),
                    Int32(0),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "gemm.dense.sm89_mxfp8", 9, split_key
                    ),
                )
                compiled_reduce = b12x_compile(
                    reduce_kernel,
                    make_ptr(
                        cutlass.Float32, 16, cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(c_dtype, 16, cute.AddressSpace.gmem, assumed_align=16),
                    Int32(0),
                    current_cuda_stream(),
                    compile_spec=KernelCompileSpec.from_key(
                        "gemm.dense.sm89_mxfp8_reduce", 1, reduce_key
                    ),
                )
                splitk_slices = internal_sl
                splitk_min_m = min_m
                splitk_max_m = cap_m
                splitk_bm = int(base_gemm.bm)
                splitk_n_tiles = int(base_gemm.n_tiles)
                splitk_cta_thresh = cta_thresh

    def tensor_api(
        a_tensor_gpu: torch.Tensor,
        b_tensor_gpu: torch.Tensor,
        sfa_tensor_gpu: torch.Tensor,
        sfb_tensor_gpu: torch.Tensor,
        c_tensor_gpu: Optional[torch.Tensor] = None,
        alpha_tensor_gpu: Optional[torch.Tensor] = None,
        stream_int: Optional[int] = None,
        quant_c_values_gpu: Optional[torch.Tensor] = None,
        quant_c_scale_rows_gpu: Optional[torch.Tensor] = None,
        quant_c_scale_mma_gpu: Optional[torch.Tensor] = None,
        residual_gpu: Optional[torch.Tensor] = None,
        rope_cos_sin_gpu: Optional[torch.Tensor] = None,
        streamk_workspace_gpu: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if streamk_workspace_gpu is not None:
            raise ValueError("SM89 dense GEMM does not implement Stream-K")
        if a_tensor_gpu.ndim != 3:
            raise ValueError("A differs from prepared dense shape, dtype, or device")
        m = int(a_tensor_gpu.shape[0])
        device = a_tensor_gpu.device
        validate_sm89_operands(
            a_tensor_gpu,
            b_tensor_gpu,
            sfa_tensor_gpu,
            sfb_tensor_gpu,
            m,
            n,
            k,
            l,
            plain_fp8=plain_fp8,
        )
        quant_c_tensors = None
        if quantize_c:
            validate_quantized_c(
                quant_c_values_gpu,
                quant_c_scale_rows_gpu,
                quant_c_scale_mma_gpu,
                m,
                n * l,
                device,
                write_rows=quantize_c_write_scale_rows,
            )
            # The compiled epilogue omits BF16 C and optionally the linear
            # scale store. Unused pointer arguments need no backing allocation.
            quant_c_tensors = [
                quant_c_values_gpu,
                quant_c_scale_rows_gpu if quantize_c_write_scale_rows else None,
                quant_c_scale_mma_gpu,
            ]
        elif c_tensor_gpu is None:
            c_tensor_gpu = torch.empty(
                (c_l, m, n), dtype=cutlass_to_torch_dtype(c_dtype), device=device
            ).permute(1, 2, 0)
        if c_tensor_gpu is not None:
            _require_dense_value(
                c_tensor_gpu, (m, n, c_l), cutlass_to_torch_dtype(c_dtype), device, "C"
            )
        if alpha_tensor_gpu is None:
            alpha_tensor_gpu = cached_alpha_one_fn(device)
        if not alpha_is_one and (
            alpha_tensor_gpu.numel() != 1
            or alpha_tensor_gpu.dtype != cutlass_to_torch_dtype(alpha_dtype)
            or alpha_tensor_gpu.device != device
            or alpha_tensor_gpu.data_ptr() % 16
        ):
            raise ValueError(
                "SM89 alpha must be an aligned scalar on the operand device"
            )
        if has_residual:
            if residual_gpu is None:
                raise ValueError("residual tensor is required when has_residual=True")
            _require_dense_value(
                residual_gpu, (m, n, l), torch.bfloat16, device, "residual"
            )
        if rope_dim > 0 and (
            rope_cos_sin_gpu is None
            or rope_cos_sin_gpu.shape not in ((m, rope_dim), (m, rope_dim // 2, 2))
            or rope_cos_sin_gpu.device != device
            or rope_cos_sin_gpu.dtype != torch.float32
            or not rope_cos_sin_gpu.is_contiguous()
            or rope_cos_sin_gpu.data_ptr() % 16
        ):
            raise ValueError("SM89 rope_cos_sin must be aligned contiguous FP32 angles")
        cu_stream = cuda_stream_from_int_or_current(stream_int)
        sfa_lin = Int32(1 if sfa_tensor_gpu.ndim == 3 else 0)
        sfb_lin = Int32(1 if sfb_tensor_gpu.ndim == 3 else 0)
        if (
            compiled_split_gemm is not None
            and splitk_min_m < m <= splitk_max_m
            and ((m + splitk_bm - 1) // splitk_bm) * splitk_n_tiles
            < splitk_cta_thresh
            and ((m * n) & 3) == 0
            and (c_tensor_gpu.data_ptr() & 15) == 0
            and (m == 1 or c_tensor_gpu.stride(0) == n)
            and c_tensor_gpu.stride(1) == 1
        ):
            scratch = _alloc_sm89_splitk_scratch(
                device, stream_int, splitk_slices * m * n, c_tensor_gpu
            )
            if scratch is not None:
                compiled_split_gemm(
                    *_make_runtime_pointers(
                        [
                            a_tensor_gpu,
                            b_tensor_gpu,
                            sfa_tensor_gpu,
                            sfb_tensor_gpu,
                            scratch,
                            alpha_tensor_gpu,
                        ],
                        c_dtype_override=cutlass.Float32,
                    ),
                    m,
                    sfa_lin,
                    sfb_lin,
                    cu_stream,
                )
                compiled_reduce(
                    make_ptr(
                        cutlass.Float32,
                        scratch.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    make_ptr(
                        c_dtype,
                        c_tensor_gpu.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    Int32(m * n),
                    cu_stream,
                )
                return c_tensor_gpu
        compiled_kernel(
            *_make_runtime_pointers(
                [
                    a_tensor_gpu,
                    b_tensor_gpu,
                    sfa_tensor_gpu,
                    sfb_tensor_gpu,
                    c_tensor_gpu,
                    alpha_tensor_gpu,
                ],
                quant_c_tensors=quant_c_tensors,
                residual_tensor=residual_gpu,
                rope_cos_sin_tensor=rope_cos_sin_gpu,
            ),
            m,
            sfa_lin,
            sfb_lin,
            cu_stream,
        )
        return c_tensor_gpu

    if compiled_split_gemm is not None and compiled_reduce is not None:
        return attach_programs(
            tensor_api, compiled_kernel, compiled_split_gemm, compiled_reduce
        )
    return attach_programs(tensor_api, compiled_kernel)


__all__ = [
    "Sm89Block32Gemm",
    "Sm89Block32Gemv",
    "Sm89RowSplitLaunch",
    "compile_sm89_mxfp8_dense",
    "select_sm89_w13d_tile",
    "sm89_dense_mma_mode",
    "sm89_dense_w11c_enabled",
    "sm89_dense_w13d_enabled",
    "sm89_dense_w13d_splitk_mode",
]
