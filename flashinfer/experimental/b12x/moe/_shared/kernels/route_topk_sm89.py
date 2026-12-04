"""SM89 (Ada) native CuTe-DSL top-k router kernel (`moe.sm89_route_topk`).

Replaces the multi-barrier Triton `_route_topk_kernel` (10..19 `__syncthreads()`
and 4 KiB SMEM `tl.gather` staging at `num_warps=4`) with a single-barrier
vectorized warp-shuffle CuTe-DSL kernel:
- Small decode batches (`num_tokens <= 256`): 1..4 warps (`32..128` threads)
  with 100% coalesced `v2`/`v4` loads across warps, per-warp register top-K
  extraction (0 barriers inside the `TOP_K` loop), ONE `__syncthreads()`, and
  warp-0 final selection + 3-shuffle renormalization (`<= 512 B` SMEM, 0 `gather`).
- Large prefill batches (`num_tokens > 256`, `E <= 512`): 1 warp (`32` threads),
  0 `__syncthreads()`, 0 SMEM, pure register top-K + warp renorm.

Matches `b12x.moe._shared.routing._route_topk_kernel` semantics exactly:
- Score functions: `"softmax"`, `"sqrtsoftplus"`, `"sigmoid"`.
- Tie-breaking: canonicalized IEEE FP32 order (`+0.0`), larger expert ID wins.
- `correction_bias`, `image_correction_bias` + `image_mask`, `num_valid_tokens`,
  `renormalize`, `routed_scaling_factor`, and arbitrary positive row strides.
"""

from __future__ import annotations

from dataclasses import dataclass
import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr


SM89_ROUTE_TOPK_MAX_EXPERTS = 1024
SM89_ROUTE_TOPK_MAX_TOPK = 8
SM89_W13C_ROUTE_TOPK_ENV = "B12X_SM89_W13C_ROUTE_TOPK"


def sm89_route_topk_w12c_enabled() -> bool:
    """Return whether Wave 12C native SM89 route_topk is enabled (default ON)."""
    raw = os.environ.get("B12X_MOE_SM89_W12C", "1").strip().lower()
    if raw in ("", "auto", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"B12X_MOE_SM89_W12C must be boolean or 'auto', got {raw!r}"
    )


def sm89_route_topk_w13c_enabled() -> bool:
    """Return whether Wave 13C 1-warp coalesced + redux.sync SM89 route_topk is enabled.

    Default ON (follows ``B12X_MOE_SM89_W12C`` when unset/auto). Set
    ``B12X_SM89_W13C_ROUTE_TOPK=0`` to restore Wave 12C behavior (``M >= 1024`` gate,
    multi-warp decode, blocked layout, and butterfly argmax) for clean A/B.
    """
    raw = os.environ.get(SM89_W13C_ROUTE_TOPK_ENV, "auto").strip().lower()
    if raw in ("", "auto"):
        return sm89_route_topk_w12c_enabled()
    if raw in ("1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(
        f"{SM89_W13C_ROUTE_TOPK_ENV} must be boolean or 'auto', got {raw!r}"
    )


def sm89_route_topk_min_tokens() -> int:
    """Minimum token count for native SM89 route_topk (default 1024).

    Measured on RTX 4090 D: Triton beats CuTe-DSL on
    small decode M=1..128 (2.23-2.61 us vs 3.61-3.89 us), whereas Wave 13C
    1-warp coalesced + redux.sync.max.u32 beats both Triton and Wave 12C by
    12-19% on prefill M=1792/2048/4096 (5.63/6.25/9.32 us vs 6.66/7.17/11.57 us).
    """
    raw = os.environ.get("B12X_SM89_W13C_ROUTE_TOPK_MIN_M", "").strip()
    if not raw or raw.lower() == "auto":
        return 1024
    return max(1, int(raw))


def sm89_route_topk_supported(
    *,
    num_experts: int,
    top_k: int,
    logits_dtype: str,
    score_func: str,
    num_tokens: int | None = None,
) -> bool:
    min_m = sm89_route_topk_min_tokens()
    return (
        1 <= int(num_experts) <= SM89_ROUTE_TOPK_MAX_EXPERTS
        and 1 <= int(top_k) <= SM89_ROUTE_TOPK_MAX_TOPK
        and int(top_k) <= int(num_experts)
        and str(logits_dtype) in ("bfloat16", "float16", "float32")
        and str(score_func) in ("softmax", "sqrtsoftplus", "sigmoid")
        and (num_tokens is None or int(num_tokens) >= min_m)
    )


def _e_bucket_and_warps(
    num_experts: int,
    num_tokens: int,
    *,
    w13c: bool | None = None,
) -> tuple[int, int]:
    e = int(num_experts)
    if e <= 128:
        bucket = 128
    elif e <= 256:
        bucket = 256
    elif e <= 384:
        bucket = 384
    elif e <= 512:
        bucket = 512
    else:
        bucket = 1024

    if w13c is None:
        w13c = sm89_route_topk_w13c_enabled()

    raw_nw = os.environ.get("B12X_ROUTE_TOPK_NUM_WARPS", "").strip().lower()
    if raw_nw not in ("", "auto"):
        nw = int(raw_nw)
        if nw in (1, 2, 3, 4) and bucket % (nw * 32) == 0 and (bucket // (nw * 32)) % 4 == 0:
            return bucket, nw

    if w13c:
        # Wave 13C: 1 warp (0 SMEM, 0 __syncthreads(), 100% coalesced striped
        # loads, hardware redux.sync.max.u32) for ALL M >= 1 when E <= 512.
        return bucket, (1 if bucket <= 512 else 2)

    if int(num_tokens) > 256:
        # Prefill: grid already fills 114 SMs -> 1 warp (0 barriers, 0 SMEM) for E<=512.
        return bucket, (1 if bucket <= 512 else 2)

    # Decode (M <= 256): exact 4-elems/thread warp count to launch all cold cache
    # lines simultaneously while keeping num_warps * top_k <= 32 for 1-warp merge.
    if bucket == 128:
        return bucket, 1
    if bucket == 256:
        return bucket, 2
    if bucket == 384:
        return bucket, 3
    return bucket, 4


# ---------------------------------------------------------------------------
# Self-contained SM89 PTX helpers
# ---------------------------------------------------------------------------


def _asm(result, operands, text, constraints, *, side_effects, loc=None, ip=None):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _f32_as_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        _asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _u32_as_f32(val: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Uint32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fadd_rn(a: Float32, b: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip), Float32(b).ir_value(loc=loc, ip=ip)],
            "add.rn.f32 $0, $1, $2;",
            "=f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ffma(a: Float32, b: Float32, c: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [
                Float32(a).ir_value(loc=loc, ip=ip),
                Float32(b).ir_value(loc=loc, ip=ip),
                Float32(c).ir_value(loc=loc, ip=ip),
            ],
            "fma.rn.f32 $0, $1, $2, $3;",
            "=f,f,f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _sqrt_rn_f32(a: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(a).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_v2_u32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_nc_v4_f32(addr: Int64, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32()] * 4),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _ld_nc_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_u16_to_f32_bf16(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 h;
                .reg .b32 bits;
                ld.global.nc.b16 h, [$1];
                cvt.u32.u16 bits, h;
                shl.b32 bits, bits, 16;
                mov.b32 $0, bits;
            }
            """,
            "=f,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_nc_u16_to_f32_fp16(addr: Int64, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .b16 h;
                ld.global.nc.b16 h, [$1];
                cvt.f32.f16 $0, h;
            }
            """,
            "=f,l",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b32 lo, hi;
            shl.b32 lo, $2, 16;
            and.b32 hi, $2, 0xffff0000;
            mov.b32 $0, lo;
            mov.b32 $1, hi;
        }
        """,
        "=f,=f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _fp16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 lo, hi;
            mov.b32 {lo, hi}, $2;
            cvt.f32.f16 $0, lo;
            cvt.f32.f16 $1, hi;
        }
        """,
        "=f,=f,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_u32(
    smem_addr: Int32,
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Uint32(v0).ir_value(loc=loc, ip=ip),
            Uint32(v1).ir_value(loc=loc, ip=ip),
            Uint32(v2).ir_value(loc=loc, ip=ip),
            Uint32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.u32 [$0], {$1, $2, $3, $4};",
        "r,r,r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_v4_u32(smem_addr: Int32, *, loc=None, ip=None):
    res = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def _st_shared_f32(smem_addr: Int32, val: Float32, *, loc=None, ip=None) -> None:
    _asm(
        None,
        [Int32(smem_addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.shared.f32 [$0], $1;",
        "r,f",
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_shared_f32(smem_addr: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Int32(smem_addr).ir_value(loc=loc, ip=ip)],
            "ld.shared.f32 $0, [$1];",
            "=f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_idx_f32(val: Float32, src_lane: Int32, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip), Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _shfl_bfly_f32(val: Float32, mask: int, *, loc=None, ip=None) -> Float32:
    return Float32(
        _asm(
            T.f32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(mask)}, 31, 0xffffffff;",
            "=f,f",
            side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _warp_argmax_u32_pair(key: Uint32, id_lane: Uint32, *, loc=None, ip=None):
    """Warp-wide argmax over `(key_u32, (expert_id << 5) | lane)`.

    Breaks ties by larger `expert_id` (and preserves the winning `lane` in bits 0..4).
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(key).ir_value(loc=loc, ip=ip),
            Uint32(id_lane).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_gt, p_eq, p_tie, p_take;
            .reg .u32 ck, ci, pk, pi;
            mov.u32 ck, $2;
            mov.u32 ci, $3;

            shfl.sync.bfly.b32 pk, ck, 16, 31, 0xffffffff;
            shfl.sync.bfly.b32 pi, ci, 16, 31, 0xffffffff;
            setp.gt.u32 p_gt, pk, ck;
            setp.eq.u32 p_eq, pk, ck;
            setp.gt.and.u32 p_tie, pi, ci, p_eq;
            or.pred p_take, p_gt, p_tie;
            selp.u32 ck, pk, ck, p_take;
            selp.u32 ci, pi, ci, p_take;

            shfl.sync.bfly.b32 pk, ck, 8, 31, 0xffffffff;
            shfl.sync.bfly.b32 pi, ci, 8, 31, 0xffffffff;
            setp.gt.u32 p_gt, pk, ck;
            setp.eq.u32 p_eq, pk, ck;
            setp.gt.and.u32 p_tie, pi, ci, p_eq;
            or.pred p_take, p_gt, p_tie;
            selp.u32 ck, pk, ck, p_take;
            selp.u32 ci, pi, ci, p_take;

            shfl.sync.bfly.b32 pk, ck, 4, 31, 0xffffffff;
            shfl.sync.bfly.b32 pi, ci, 4, 31, 0xffffffff;
            setp.gt.u32 p_gt, pk, ck;
            setp.eq.u32 p_eq, pk, ck;
            setp.gt.and.u32 p_tie, pi, ci, p_eq;
            or.pred p_take, p_gt, p_tie;
            selp.u32 ck, pk, ck, p_take;
            selp.u32 ci, pi, ci, p_take;

            shfl.sync.bfly.b32 pk, ck, 2, 31, 0xffffffff;
            shfl.sync.bfly.b32 pi, ci, 2, 31, 0xffffffff;
            setp.gt.u32 p_gt, pk, ck;
            setp.eq.u32 p_eq, pk, ck;
            setp.gt.and.u32 p_tie, pi, ci, p_eq;
            or.pred p_take, p_gt, p_tie;
            selp.u32 ck, pk, ck, p_take;
            selp.u32 ci, pi, ci, p_take;

            shfl.sync.bfly.b32 pk, ck, 1, 31, 0xffffffff;
            shfl.sync.bfly.b32 pi, ci, 1, 31, 0xffffffff;
            setp.gt.u32 p_gt, pk, ck;
            setp.eq.u32 p_eq, pk, ck;
            setp.gt.and.u32 p_tie, pi, ci, p_eq;
            or.pred p_take, p_gt, p_tie;
            selp.u32 $0, pk, ck, p_take;
            selp.u32 $1, pi, ci, p_take;
        }
        """,
        "=&r,=&r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _warp_argmax_redux_u32_pair(key: Uint32, id_lane_plus1: Uint32, *, loc=None, ip=None):
    """SM89 hardware `redux.sync.max.u32` warp-wide argmax (4 PTX instructions vs 42).

    `id_lane_plus1` encodes `((expert_id + 1) << 5) | lane` (>= 32 for every valid
    expert_id >= 0) so non-matching lanes contribute `0` and exact key ties break
    strictly in favor of the larger `expert_id`.
    """
    res = _asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(key).ir_value(loc=loc, ip=ip),
            Uint32(id_lane_plus1).ir_value(loc=loc, ip=ip),
        ],
        """
        {
            .reg .pred p_eq;
            .reg .u32 cand;
            redux.sync.max.u32 $0, $2, 0xffffffff;
            setp.eq.u32 p_eq, $2, $0;
            selp.u32 cand, $3, 0, p_eq;
            redux.sync.max.u32 $1, cand, 0xffffffff;
        }
        """,
        "=&r,=&r,r,r",
        side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _f32_order_key(val: Float32, *, loc=None, ip=None) -> Uint32:
    """Order-preserving uint32 key of canonicalized FP32 (`val + 0.0`)."""
    return Uint32(
        _asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            """
            {
                .reg .pred p_neg;
                .reg .f32 c;
                .reg .b32 bits, neg_b, pos_b;
                add.rn.f32 c, $1, 0f00000000;
                mov.b32 bits, c;
                setp.lt.s32 p_neg, bits, 0;
                not.b32 neg_b, bits;
                or.b32 pos_b, bits, 0x80000000;
                selp.b32 $0, neg_b, pos_b, p_neg;
            }
            """,
            "=r,f",
            side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


def _log1p_unit_f32(t: Float32) -> Float32:
    """Accurate `log1p(t)` for `0 <= t <= 1` (<= 2 ULP, zero SFU stalls)."""
    z = div_rn_f32(t, _fadd_rn(Float32(2.0), t))
    z2 = z * z
    p = Float32(1.0 / 13.0)
    p = _ffma(p, z2, Float32(1.0 / 11.0))
    p = _ffma(p, z2, Float32(1.0 / 9.0))
    p = _ffma(p, z2, Float32(1.0 / 7.0))
    p = _ffma(p, z2, Float32(1.0 / 5.0))
    p = _ffma(p, z2, Float32(1.0 / 3.0))
    p = _ffma(p, z2, Float32(1.0))
    return (Float32(2.0) * z) * p


# ---------------------------------------------------------------------------
# Native SM89 Top-K Routing Kernel
# ---------------------------------------------------------------------------


class _Sm89RouteTopkKernel:
    """Single-barrier vectorized warp-shuffle top-K router for SM89."""

    def __init__(
        self,
        *,
        e_bucket: int,
        num_warps: int,
        top_k: int,
        logits_dtype: str,
        score_func: str,
        renormalize: bool,
        has_correction_bias: bool,
        has_image_bias: bool,
        has_valid_tokens: bool,
        w13c: bool = False,
    ) -> None:
        self.e_bucket = int(e_bucket)
        self.num_warps = int(num_warps)
        self.threads = 32 * self.num_warps
        self.elems_per_thread = self.e_bucket // self.threads
        self.n_vec4 = self.elems_per_thread // 4
        self.top_k = int(top_k)
        self.logits_dtype = str(logits_dtype)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.w13c = bool(w13c)
        # Wave 13C striped coalesced vec4 layout: e(v, tid, j) = tid*4 + v*(threads*4) + j.
        # Wave 12C legacy blocked layout: e(v, tid, j) = tid*elems_per_thread + v*4 + j.
        self.v_stride = (self.threads * 4) if self.w13c else 4
        self.needs_full_softmax = (self.score_func == "softmax") and (
            self.has_correction_bias or self.has_image_bias
        )
        self.elem_bytes = 4 if self.logits_dtype == "float32" else 2
        self.n_cands = self.num_warps * self.top_k
        assert self.elems_per_thread % 4 == 0
        assert self.n_cands <= 32

    @cute.jit
    def __call__(
        self,
        logits_ptr: cute.Pointer,
        topk_logits_ptr: cute.Pointer,
        topk_ids_ptr: cute.Pointer,
        topk_weights_ptr: cute.Pointer,
        correction_bias_ptr: cute.Pointer,
        image_correction_bias_ptr: cute.Pointer,
        image_mask_ptr: cute.Pointer,
        num_valid_tokens_ptr: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        correction_bias_stride: Int64,
        image_correction_bias_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_experts: Int32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ) -> None:
        out_logits = cute.make_tensor(
            topk_logits_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        out_ids = cute.make_tensor(
            topk_ids_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        out_weights = cute.make_tensor(
            topk_weights_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        img_mask = cute.make_tensor(
            image_mask_ptr, cute.make_layout((Int64(1) << Int64(30),))
        )
        valid_toks = cute.make_tensor(
            num_valid_tokens_ptr, cute.make_layout((1,))
        )
        self.kernel(
            Int64(logits_ptr.toint()),
            out_logits,
            out_ids,
            out_weights,
            Int64(correction_bias_ptr.toint()),
            Int64(image_correction_bias_ptr.toint()),
            img_mask,
            valid_toks,
            logits_row_stride,
            topk_row_stride,
            ids_row_stride,
            weights_row_stride,
            correction_bias_stride,
            image_correction_bias_stride,
            image_mask_stride,
            routed_scaling_factor,
            num_experts,
        ).launch(
            grid=(num_tokens, Int32(1), Int32(1)),
            block=(self.threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        logits_base: Int64,
        out_logits: cute.Tensor,
        out_ids: cute.Tensor,
        out_weights: cute.Tensor,
        cb_base: Int64,
        icb_base: Int64,
        img_mask: cute.Tensor,
        valid_toks: cute.Tensor,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        cb_stride: Int64,
        icb_stride: Int64,
        img_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_experts: Int32,
    ) -> None:
        pid = Int64(cute.arch.block_idx()[0])
        tid = Int32(cute.arch.thread_idx()[0])
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem_cand = Int32(0)
        smem_red = Int32(0)
        if cutlass.const_expr(self.num_warps > 1):
            smem = cutlass.utils.SmemAllocator()
            # 16 bytes per candidate: (key_u32, expert_id, logit_f32, score_f32)
            cand_buf = smem.allocate_tensor(
                Uint32, cute.make_layout((self.n_cands * 4,)), byte_alignment=16
            )
            smem_cand = cand_buf.iterator.toint().to(Int32)
            if cutlass.const_expr(self.needs_full_softmax):
                red_buf = smem.allocate_tensor(
                    Float32, cute.make_layout((self.num_warps,)), byte_alignment=16
                )
                smem_red = red_buf.iterator.toint().to(Int32)

        skip_row = cutlass.Boolean(False)
        if cutlass.const_expr(self.has_valid_tokens):
            if pid >= Int64(valid_toks[0]):
                skip_row = cutlass.Boolean(True)
                if warp == Int32(0) and lane < Int32(self.top_k):
                    out_logits[pid * topk_row_stride + Int64(lane)] = Float32(0.0)
                    out_ids[pid * ids_row_stride + Int64(lane)] = Int32(-1)
                    out_weights[pid * weights_row_stride + Int64(lane)] = Float32(0.0)

        if not skip_row:
            e_anchor = (
                tid * Int32(4)
                if cutlass.const_expr(self.w13c)
                else tid * Int32(self.elems_per_thread)
            )
            row_addr = logits_base + pid * logits_row_stride * Int64(self.elem_bytes)
            align_mask = Int64(15 if self.logits_dtype == "float32" else 7)
            row_aligned = (row_addr & align_mask) == Int64(0)

            logits = cute.make_rmem_tensor((self.elems_per_thread,), Float32)
            scores = cute.make_rmem_tensor((self.elems_per_thread,), Float32)
            keys = cute.make_rmem_tensor((self.elems_per_thread,), Uint32)

            neg_inf = Float32(-float("inf"))

            # 1. Coalesced vectorized load of logits.
            for v in cutlass.range_constexpr(self.n_vec4):
                e0 = e_anchor + Int32(v * self.v_stride)
                if row_aligned and (e0 + Int32(4)) <= num_experts:
                    v_addr = row_addr + Int64(e0) * Int64(self.elem_bytes)
                    if cutlass.const_expr(self.logits_dtype == "bfloat16"):
                        p0, p1 = _ld_nc_v2_u32(v_addr)
                        f0, f1 = _bf16x2_to_f32x2(p0)
                        f2, f3 = _bf16x2_to_f32x2(p1)
                        logits[v * 4 + 0] = f0
                        logits[v * 4 + 1] = f1
                        logits[v * 4 + 2] = f2
                        logits[v * 4 + 3] = f3
                    elif cutlass.const_expr(self.logits_dtype == "float16"):
                        p0, p1 = _ld_nc_v2_u32(v_addr)
                        f0, f1 = _fp16x2_to_f32x2(p0)
                        f2, f3 = _fp16x2_to_f32x2(p1)
                        logits[v * 4 + 0] = f0
                        logits[v * 4 + 1] = f1
                        logits[v * 4 + 2] = f2
                        logits[v * 4 + 3] = f3
                    else:
                        f0, f1, f2, f3 = _ld_nc_v4_f32(v_addr)
                        logits[v * 4 + 0] = f0
                        logits[v * 4 + 1] = f1
                        logits[v * 4 + 2] = f2
                        logits[v * 4 + 3] = f3
                else:
                    for j in cutlass.range_constexpr(4):
                        ej = e0 + Int32(j)
                        if ej < num_experts:
                            ej_addr = row_addr + Int64(ej) * Int64(self.elem_bytes)
                            if cutlass.const_expr(self.logits_dtype == "bfloat16"):
                                logits[v * 4 + j] = _ld_nc_u16_to_f32_bf16(ej_addr)
                            elif cutlass.const_expr(self.logits_dtype == "float16"):
                                logits[v * 4 + j] = _ld_nc_u16_to_f32_fp16(ej_addr)
                            else:
                                logits[v * 4 + j] = _ld_nc_f32(ej_addr)
                        else:
                            logits[v * 4 + j] = neg_inf

            # 2. Compute per-expert scores.
            if cutlass.const_expr(self.score_func == "sqrtsoftplus"):
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    ei = e_anchor + Int32((i // 4) * self.v_stride + (i % 4))
                    if ei < num_experts:
                        x = logits[i]
                        t = cute.math.exp(-fabs_f32(x), fastmath=False)
                        lp = _log1p_unit_f32(t)
                        scores[i] = _sqrt_rn_f32(_fadd_rn(fmax_f32(x, Float32(0.0)), lp))
                    else:
                        scores[i] = neg_inf
            elif cutlass.const_expr(self.score_func == "sigmoid"):
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    ei = e_anchor + Int32((i // 4) * self.v_stride + (i % 4))
                    if ei < num_experts:
                        x = logits[i]
                        scores[i] = div_rn_f32(
                            Float32(1.0),
                            _fadd_rn(Float32(1.0), cute.math.exp(-x, fastmath=False)),
                        )
                    else:
                        scores[i] = neg_inf
            elif cutlass.const_expr(self.needs_full_softmax):
                t_max = neg_inf
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    if e_anchor + Int32((i // 4) * self.v_stride + (i % 4)) < num_experts:
                        t_max = fmax_f32(t_max, logits[i])
                for mask in (16, 8, 4, 2, 1):
                    t_max = fmax_f32(t_max, _shfl_bfly_f32(t_max, mask))
                if cutlass.const_expr(self.num_warps > 1):
                    if lane == Int32(0):
                        _st_shared_f32(smem_red + warp * Int32(4), t_max)
                    cute.arch.sync_threads()
                    row_max = _ld_shared_f32(smem_red)
                    for w_i in cutlass.range_constexpr(1, self.num_warps):
                        row_max = fmax_f32(
                            row_max, _ld_shared_f32(smem_red + Int32(w_i * 4))
                        )
                    cute.arch.sync_threads()
                else:
                    row_max = t_max
                t_sum = Float32(0.0)
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    if e_anchor + Int32((i // 4) * self.v_stride + (i % 4)) < num_experts:
                        ev = cute.math.exp(logits[i] - row_max, fastmath=False)
                        scores[i] = ev
                        t_sum = _fadd_rn(t_sum, ev)
                    else:
                        scores[i] = Float32(0.0)
                for mask in (16, 8, 4, 2, 1):
                    t_sum = _fadd_rn(t_sum, _shfl_bfly_f32(t_sum, mask))
                if cutlass.const_expr(self.num_warps > 1):
                    if lane == Int32(0):
                        _st_shared_f32(smem_red + warp * Int32(4), t_sum)
                    cute.arch.sync_threads()
                    row_sum = _ld_shared_f32(smem_red)
                    for w_i in cutlass.range_constexpr(1, self.num_warps):
                        row_sum = _fadd_rn(
                            row_sum, _ld_shared_f32(smem_red + Int32(w_i * 4))
                        )
                else:
                    row_sum = t_sum
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    if e_anchor + Int32((i // 4) * self.v_stride + (i % 4)) < num_experts:
                        scores[i] = div_rn_f32(scores[i], row_sum)
                    else:
                        scores[i] = neg_inf
            else:
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    scores[i] = logits[i]

            # 3. Apply optional correction_bias / image_correction_bias and pack order key.
            is_img = cutlass.Boolean(False)
            if cutlass.const_expr(self.has_image_bias):
                is_img = img_mask[pid * img_mask_stride] != Uint8(0)
            cb_contig_aligned = (cb_stride == Int64(1)) and ((cb_base & Int64(15)) == Int64(0))
            icb_contig_aligned = (icb_stride == Int64(1)) and ((icb_base & Int64(15)) == Int64(0))

            for v in cutlass.range_constexpr(self.n_vec4):
                e0 = e_anchor + Int32(v * self.v_stride)
                b0 = Float32(0.0)
                b1 = Float32(0.0)
                b2 = Float32(0.0)
                b3 = Float32(0.0)
                if cutlass.const_expr(self.has_image_bias):
                    if is_img:
                        if icb_contig_aligned and (e0 + Int32(4)) <= num_experts:
                            b0, b1, b2, b3 = _ld_nc_v4_f32(icb_base + Int64(e0) * Int64(4))
                        else:
                            if e0 + Int32(0) < num_experts:
                                b0 = _ld_nc_f32(icb_base + Int64(e0 + Int32(0)) * icb_stride * Int64(4))
                            if e0 + Int32(1) < num_experts:
                                b1 = _ld_nc_f32(icb_base + Int64(e0 + Int32(1)) * icb_stride * Int64(4))
                            if e0 + Int32(2) < num_experts:
                                b2 = _ld_nc_f32(icb_base + Int64(e0 + Int32(2)) * icb_stride * Int64(4))
                            if e0 + Int32(3) < num_experts:
                                b3 = _ld_nc_f32(icb_base + Int64(e0 + Int32(3)) * icb_stride * Int64(4))
                    elif cutlass.const_expr(self.has_correction_bias):
                        if cb_contig_aligned and (e0 + Int32(4)) <= num_experts:
                            b0, b1, b2, b3 = _ld_nc_v4_f32(cb_base + Int64(e0) * Int64(4))
                        else:
                            if e0 + Int32(0) < num_experts:
                                b0 = _ld_nc_f32(cb_base + Int64(e0 + Int32(0)) * cb_stride * Int64(4))
                            if e0 + Int32(1) < num_experts:
                                b1 = _ld_nc_f32(cb_base + Int64(e0 + Int32(1)) * cb_stride * Int64(4))
                            if e0 + Int32(2) < num_experts:
                                b2 = _ld_nc_f32(cb_base + Int64(e0 + Int32(2)) * cb_stride * Int64(4))
                            if e0 + Int32(3) < num_experts:
                                b3 = _ld_nc_f32(cb_base + Int64(e0 + Int32(3)) * cb_stride * Int64(4))
                elif cutlass.const_expr(self.has_correction_bias):
                    if cb_contig_aligned and (e0 + Int32(4)) <= num_experts:
                        b0, b1, b2, b3 = _ld_nc_v4_f32(cb_base + Int64(e0) * Int64(4))
                    else:
                        if e0 + Int32(0) < num_experts:
                            b0 = _ld_nc_f32(cb_base + Int64(e0 + Int32(0)) * cb_stride * Int64(4))
                        if e0 + Int32(1) < num_experts:
                            b1 = _ld_nc_f32(cb_base + Int64(e0 + Int32(1)) * cb_stride * Int64(4))
                        if e0 + Int32(2) < num_experts:
                            b2 = _ld_nc_f32(cb_base + Int64(e0 + Int32(2)) * cb_stride * Int64(4))
                        if e0 + Int32(3) < num_experts:
                            b3 = _ld_nc_f32(cb_base + Int64(e0 + Int32(3)) * cb_stride * Int64(4))

                biases = (b0, b1, b2, b3)
                for j in cutlass.range_constexpr(4):
                    idx = v * 4 + j
                    ej = e0 + Int32(j)
                    if ej < num_experts:
                        sel = _fadd_rn(scores[idx], biases[j])
                        keys[idx] = _f32_order_key(sel)
                    else:
                        keys[idx] = Uint32(0)

            # 4. Per-warp top-K extraction (0 CTA barriers inside loop).
            sel_id = Int32(0)
            sel_logit = Float32(0.0)
            sel_score = Float32(0.0)
            win_l = Float32(0.0)
            win_s = Float32(0.0)

            for slot in cutlass.range_constexpr(self.top_k):
                best_k = Uint32(0)
                best_id = Int32(0)
                best_l = Float32(0.0)
                best_s = Float32(0.0)
                for i in cutlass.range_constexpr(self.elems_per_thread):
                    ki = keys[i]
                    ei = e_anchor + Int32((i // 4) * self.v_stride + (i % 4))
                    # Ascending ei: >= prefers larger expert ID on exact ties.
                    if ki != Uint32(0) and ki >= best_k:
                        best_k = ki
                        best_id = ei
                        best_l = logits[i]
                        best_s = scores[i]
                if cutlass.const_expr(self.w13c):
                    id_lane_in = (
                        ((best_id + Int32(1)).to(Uint32) << Uint32(5))
                        | lane.to(Uint32)
                    )
                    w_key, w_id_lane = _warp_argmax_redux_u32_pair(best_k, id_lane_in)
                    win_id = (w_id_lane >> Uint32(5)).to(Int32) - Int32(1)
                    win_lane = (w_id_lane & Uint32(31)).to(Int32)
                else:
                    id_lane_in = (best_id.to(Uint32) << Uint32(5)) | lane.to(Uint32)
                    w_key, w_id_lane = _warp_argmax_u32_pair(best_k, id_lane_in)
                    win_id = (w_id_lane >> Uint32(5)).to(Int32)
                    win_lane = (w_id_lane & Uint32(31)).to(Int32)

                if cutlass.const_expr(self.num_warps == 1):
                    win_l = _shfl_idx_f32(best_l, win_lane)
                    win_s = _shfl_idx_f32(best_s, win_lane)
                    if lane == Int32(slot):
                        sel_id = win_id
                        sel_logit = win_l
                        sel_score = win_s
                else:
                    if lane == win_lane:
                        c_off = (warp * Int32(self.top_k) + Int32(slot)) * Int32(16)
                        _st_shared_v4_u32(
                            smem_cand + c_off,
                            w_key,
                            win_id.to(Uint32),
                            _f32_as_u32(best_l),
                            _f32_as_u32(best_s),
                        )

                if cutlass.const_expr(not self.w13c or (slot + 1 < self.top_k)):
                    if lane == win_lane:
                        for i in cutlass.range_constexpr(self.elems_per_thread):
                            if e_anchor + Int32((i // 4) * self.v_stride + (i % 4)) == win_id:
                                keys[i] = Uint32(0)

            # 5. Single-barrier warp-0 merge (when num_warps > 1).
            if cutlass.const_expr(self.num_warps > 1):
                cute.arch.sync_threads()
                if warp == Int32(0):
                    ck = Uint32(0)
                    cid = Uint32(0)
                    cl = Float32(0.0)
                    cs = Float32(0.0)
                    if lane < Int32(self.n_cands):
                        v0, v1, v2, v3 = _ld_shared_v4_u32(
                            smem_cand + lane * Int32(16)
                        )
                        ck = v0
                        cid = v1
                        cl = _u32_as_f32(v2)
                        cs = _u32_as_f32(v3)
                    for slot in cutlass.range_constexpr(self.top_k):
                        if cutlass.const_expr(self.w13c):
                            id_lane_in = (
                                ((cid + Uint32(1)) << Uint32(5)) | lane.to(Uint32)
                            )
                            _, w_id_lane = _warp_argmax_redux_u32_pair(ck, id_lane_in)
                            win_id = (w_id_lane >> Uint32(5)).to(Int32) - Int32(1)
                            win_lane = (w_id_lane & Uint32(31)).to(Int32)
                        else:
                            id_lane_in = (cid << Uint32(5)) | lane.to(Uint32)
                            _, w_id_lane = _warp_argmax_u32_pair(ck, id_lane_in)
                            win_id = (w_id_lane >> Uint32(5)).to(Int32)
                            win_lane = (w_id_lane & Uint32(31)).to(Int32)
                        win_l = _shfl_idx_f32(cl, win_lane)
                        win_s = _shfl_idx_f32(cs, win_lane)
                        if lane == Int32(slot):
                            sel_id = win_id
                            sel_logit = win_l
                            sel_score = win_s
                        if cutlass.const_expr(not self.w13c or (slot + 1 < self.top_k)):
                            if lane == win_lane:
                                ck = Uint32(0)

            # 6. Warp-0 renormalization & coalesced store.
            if warp == Int32(0):
                in_k = lane < Int32(self.top_k)
                w_val = Float32(0.0)
                if cutlass.const_expr(
                    self.score_func == "sqrtsoftplus" or self.score_func == "sigmoid"
                ):
                    w_val = sel_score if in_k else Float32(0.0)
                    if cutlass.const_expr(
                        self.renormalize
                        and (self.top_k > 1 or self.score_func == "sigmoid")
                    ):
                        w_sum = w_val
                        if cutlass.const_expr(self.top_k > 1):
                            w_sum = _fadd_rn(w_sum, _shfl_bfly_f32(w_sum, 1))
                        if cutlass.const_expr(self.top_k > 2):
                            w_sum = _fadd_rn(w_sum, _shfl_bfly_f32(w_sum, 2))
                        if cutlass.const_expr(self.top_k > 4):
                            w_sum = _fadd_rn(w_sum, _shfl_bfly_f32(w_sum, 4))
                        w_val = div_rn_f32(w_val, _fadd_rn(w_sum, Float32(1e-20)))
                elif cutlass.const_expr(self.renormalize):
                    ml = sel_logit if in_k else neg_inf
                    l_max = ml
                    if cutlass.const_expr(self.top_k > 1):
                        l_max = fmax_f32(l_max, _shfl_bfly_f32(l_max, 1))
                    if cutlass.const_expr(self.top_k > 2):
                        l_max = fmax_f32(l_max, _shfl_bfly_f32(l_max, 2))
                    if cutlass.const_expr(self.top_k > 4):
                        l_max = fmax_f32(l_max, _shfl_bfly_f32(l_max, 4))
                    el = (
                        cute.math.exp(sel_logit - l_max, fastmath=False)
                        if in_k
                        else Float32(0.0)
                    )
                    e_sum = el
                    if cutlass.const_expr(self.top_k > 1):
                        e_sum = _fadd_rn(e_sum, _shfl_bfly_f32(e_sum, 1))
                    if cutlass.const_expr(self.top_k > 2):
                        e_sum = _fadd_rn(e_sum, _shfl_bfly_f32(e_sum, 2))
                    if cutlass.const_expr(self.top_k > 4):
                        e_sum = _fadd_rn(e_sum, _shfl_bfly_f32(e_sum, 4))
                    w_val = div_rn_f32(el, e_sum)
                else:
                    w_val = sel_logit

                w_val = w_val * routed_scaling_factor
                if in_k:
                    out_logits[pid * topk_row_stride + Int64(lane)] = sel_logit
                    out_ids[pid * ids_row_stride + Int64(lane)] = sel_id
                    out_weights[pid * weights_row_stride + Int64(lane)] = w_val


@dataclass(frozen=True)
class Sm89RouteTopkLauncher:
    """Prepared CuTe-DSL launch carrier for `moe.sm89_route_topk`."""

    program: object
    logits_dtype: str
    has_correction_bias: bool
    has_image_bias: bool
    has_valid_tokens: bool


def _cute_logits_type(logits_dtype: str):
    if logits_dtype == "bfloat16":
        return BFloat16
    if logits_dtype == "float16":
        return Float16
    if logits_dtype == "float32":
        return Float32
    raise ValueError(f"unsupported router logits dtype: {logits_dtype!r}")


@program_cache
def _compile_sm89_route_topk_program(
    ordinal: int,
    e_bucket: int,
    num_warps: int,
    top_k: int,
    logits_dtype: str,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
    w13c: bool,
):
    kernel = _Sm89RouteTopkKernel(
        e_bucket=e_bucket,
        num_warps=num_warps,
        top_k=top_k,
        logits_dtype=logits_dtype,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
        w13c=w13c,
    )
    key = (
        int(e_bucket),
        int(num_warps),
        int(top_k),
        str(logits_dtype),
        str(score_func),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
        bool(w13c),
    )
    raise_if_kernel_resolution_frozen("cute.compile", target=kernel, cache_key=key)
    l_type = _cute_logits_type(logits_dtype)
    l_align = 4 if logits_dtype == "float32" else 2
    with torch.cuda.device(ordinal):
        return b12x_compile(
            kernel,
            make_ptr(l_type, 16, cute.AddressSpace.gmem, assumed_align=l_align),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=4),
            make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=1),
            make_ptr(Int32, 16, cute.AddressSpace.gmem, assumed_align=4),
            Int64(e_bucket),
            Int64(top_k),
            Int64(top_k),
            Int64(top_k),
            Int64(1),
            Int64(1),
            Int64(1),
            Float32(1.0),
            Int32(e_bucket),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.sm89_route_topk", 2, key),
        )


def compile_sm89_route_topk(
    *,
    ordinal: int,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    logits_dtype: str,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
) -> Sm89RouteTopkLauncher:
    w13c = sm89_route_topk_w13c_enabled()
    e_bucket, num_warps = _e_bucket_and_warps(num_experts, num_tokens, w13c=w13c)
    prog = _compile_sm89_route_topk_program(
        int(ordinal),
        e_bucket,
        num_warps,
        int(top_k),
        str(logits_dtype),
        str(score_func),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
        bool(w13c),
    )
    carrier = Sm89RouteTopkLauncher(
        program=prog,
        logits_dtype=str(logits_dtype),
        has_correction_bias=bool(has_correction_bias),
        has_image_bias=bool(has_image_bias),
        has_valid_tokens=bool(has_valid_tokens),
    )
    return attach_programs(carrier, prog)


def launch_sm89_route_topk(
    launcher: Sm89RouteTopkLauncher,
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> None:
    num_tokens, num_experts = router_logits.shape
    l_type = _cute_logits_type(launcher.logits_dtype)
    l_align = 4 if launcher.logits_dtype == "float32" else 2
    dummy_ptr = topk_ids.data_ptr()
    cb_ptr = correction_bias.data_ptr() if correction_bias is not None else dummy_ptr
    icb_ptr = (
        image_correction_bias.data_ptr()
        if image_correction_bias is not None
        else dummy_ptr
    )
    im_ptr = image_mask.data_ptr() if image_mask is not None else dummy_ptr
    nvt_ptr = num_valid_tokens.data_ptr() if num_valid_tokens is not None else dummy_ptr
    launcher.program(
        make_ptr(l_type, router_logits.data_ptr(), cute.AddressSpace.gmem, assumed_align=l_align),
        make_ptr(Float32, topk_logits.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Int32, topk_ids.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, topk_weights.data_ptr(), cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, cb_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Float32, icb_ptr, cute.AddressSpace.gmem, assumed_align=4),
        make_ptr(Uint8, im_ptr, cute.AddressSpace.gmem, assumed_align=1),
        make_ptr(Int32, nvt_ptr, cute.AddressSpace.gmem, assumed_align=4),
        Int64(router_logits.stride(0)),
        Int64(topk_logits.stride(0)),
        Int64(topk_ids.stride(0)),
        Int64(topk_weights.stride(0)),
        Int64(correction_bias.stride(0) if correction_bias is not None else 0),
        Int64(
            image_correction_bias.stride(0) if image_correction_bias is not None else 0
        ),
        Int64(image_mask.stride(0) if image_mask is not None else 0),
        Float32(float(routed_scaling_factor)),
        Int32(num_experts),
        Int32(num_tokens),
        current_cuda_stream(),
    )


__all__ = [
    "SM89_ROUTE_TOPK_MAX_EXPERTS",
    "SM89_ROUTE_TOPK_MAX_TOPK",
    "SM89_W13C_ROUTE_TOPK_ENV",
    "Sm89RouteTopkLauncher",
    "compile_sm89_route_topk",
    "launch_sm89_route_topk",
    "sm89_route_topk_supported",
    "sm89_route_topk_w12c_enabled",
    "sm89_route_topk_w13c_enabled",
]
