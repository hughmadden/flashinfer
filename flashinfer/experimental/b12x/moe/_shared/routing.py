from __future__ import annotations

from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import triton
import triton.language as tl
import triton.language.extra.cuda.libdevice as libdevice
import torch

from b12x._lib.compile_plan import attach_programs, planning
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.arch import get_sm_version
from b12x._lib.intrinsics.math import div_rn_f32, fabs_f32, fmax_f32
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    ld_global_u32,
    ld_global_v2_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import register_program_cache
from b12x._lib.runtime_control import kernel_resolution_frozen
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

_CUTE_ROUTE_EXPERTS = 384
_CUTE_ROUTE_TOP_K = 6
_CUTE_ROUTE_MIN_TOKENS = (
    256  # M<256 stays on Triton+PDL; M>=256 gets 1.82-1.91x CuTeDSL win
)
_CUTE_ROUTE_HIST_MAX_TOKENS = (
    1024  # Gate fused hist off for M>=1024 (128-CTA cap + serial SMEM atomics regress)
)
_CUTE_ROUTE_WARPS_PER_CTA = 4
_CUTE_ROUTE_HIST_WARPS_PER_CTA = 8
_CUTE_ROUTE_HIST_MAX_GRID = 128
_CUTE_ROUTE_TOPK_CACHE: dict[tuple, object] = {}
register_program_cache(_CUTE_ROUTE_TOPK_CACHE)
_CUTE_ROUTE_TOPK_HIST_CACHE: dict[tuple, object] = {}
register_program_cache(_CUTE_ROUTE_TOPK_HIST_CACHE)


def fused_router_hist_grid_x(num_tokens: int) -> int:
    """Return the token-chunked CTA grid size for the fused router+histogram kernel."""
    return max(
        1,
        min(
            _CUTE_ROUTE_HIST_MAX_GRID,
            (int(num_tokens) + _CUTE_ROUTE_HIST_WARPS_PER_CTA - 1)
            // _CUTE_ROUTE_HIST_WARPS_PER_CTA,
        ),
    )


@dsl_user_op
def _red_shared_add_u32(smem_addr: Uint32, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [
            Uint32(smem_addr).ir_value(loc=loc, ip=ip),
            Int32(val).ir_value(loc=loc, ip=ip),
        ],
        "red.shared.add.u32 [$0], $1;",
        "r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_u8_u32(addr: Int64, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.u8 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_i32(addr: Int64, val: Int32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Int32(val).ir_value(loc=loc, ip=ip)],
        "st.global.s32 [$0], $1;",
        "l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _selection_key_u32(val: Float32, zero_f32: Float32, *, loc=None, ip=None) -> Uint32:
    """Map IEEE-754 f32 to an order-preserving u32 key matching Triton routing.

    Canonicalizes -0.0 to +0.0 via ``add.rn.f32`` with +0.0, maps NaN to 0
    (unselectable sentinel), and maps all selectable floats including -inf
    (0x007FFFFF) through +inf (0xFF800000) strictly monotonically to > 0.
    """
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Float32(zero_f32).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .f32 c;\n"
            "  .reg .b32 b, absb, negk, posk, rawk;\n"
            "  .reg .pred p_neg, p_sel;\n"
            "  add.rn.f32 c, $1, $2;\n"
            "  mov.b32 b, c;\n"
            "  and.b32 absb, b, 0x7fffffff;\n"
            "  setp.le.u32 p_sel, absb, 0x7f800000;\n"
            "  setp.lt.s32 p_neg, b, 0;\n"
            "  not.b32 negk, b;\n"
            "  or.b32 posk, b, 0x80000000;\n"
            "  selp.b32 rawk, negk, posk, p_neg;\n"
            "  selp.b32 $0, rawk, 0, p_sel;\n"
            "}",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _argmax_local_ge(
    cur_key: Uint32,
    cur_id: Int32,
    cand_key: Uint32,
    cand_id: Int32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Int32]:
    """Branchless local argmax for strictly increasing expert IDs (ties -> cand)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(cur_key).ir_value(loc=loc, ip=ip),
            Int32(cur_id).ir_value(loc=loc, ip=ip),
            Uint32(cand_key).ir_value(loc=loc, ip=ip),
            Int32(cand_id).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p;\n"
        "  setp.ge.u32 p, $4, $2;\n"
        "  selp.u32 $0, $4, $2, p;\n"
        "  selp.s32 $1, $5, $3, p;\n"
        "}",
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    k = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    i = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(k), Int32(i)


@dsl_user_op
def _argmax_warp_pair(
    cur_key: Uint32,
    cur_id: Int32,
    other_key: Uint32,
    other_id: Int32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Uint32, Int32]:
    """Branchless warp argmax breaking ties by strictly larger expert ID."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [
            Uint32(cur_key).ir_value(loc=loc, ip=ip),
            Int32(cur_id).ir_value(loc=loc, ip=ip),
            Uint32(other_key).ir_value(loc=loc, ip=ip),
            Int32(other_id).ir_value(loc=loc, ip=ip),
        ],
        "{\n"
        "  .reg .pred p_gt, p_eq, p_id, p_take;\n"
        "  setp.gt.u32 p_gt, $4, $2;\n"
        "  setp.eq.u32 p_eq, $4, $2;\n"
        "  setp.gt.s32 p_id, $5, $3;\n"
        "  and.pred p_id, p_eq, p_id;\n"
        "  or.pred p_take, p_gt, p_id;\n"
        "  selp.u32 $0, $4, $2, p_take;\n"
        "  selp.s32 $1, $5, $3, p_take;\n"
        "}",
        "=r,=r,r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    k = llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)
    i = llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)
    return Uint32(k), Int32(i)


@dsl_user_op
def _selp_f32_eq_i32(
    a: Int32, b: Int32, t_val: Float32, f_val: Float32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int32(a).ir_value(loc=loc, ip=ip),
                Int32(b).ir_value(loc=loc, ip=ip),
                Float32(t_val).ir_value(loc=loc, ip=ip),
                Float32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.f32 $0, $3, $4, p; }",
            "=f,r,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_u32_eq_i32(
    a: Int32, b: Int32, t_val: Uint32, f_val: Uint32, *, loc=None, ip=None
) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(a).ir_value(loc=loc, ip=ip),
                Int32(b).ir_value(loc=loc, ip=ip),
                Uint32(t_val).ir_value(loc=loc, ip=ip),
                Uint32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.u32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_i32_eq_i32(
    a: Int32, b: Int32, t_val: Int32, f_val: Int32, *, loc=None, ip=None
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(a).ir_value(loc=loc, ip=ip),
                Int32(b).ir_value(loc=loc, ip=ip),
                Int32(t_val).ir_value(loc=loc, ip=ip),
                Int32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.eq.s32 p, $1, $2; selp.s32 $0, $3, $4, p; }",
            "=r,r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_i32_ne0_u32(
    cond: Uint32, t_val: Int32, f_val: Int32, *, loc=None, ip=None
) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Uint32(cond).ir_value(loc=loc, ip=ip),
                Int32(t_val).ir_value(loc=loc, ip=ip),
                Int32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; selp.s32 $0, $2, $3, p; }",
            "=r,r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_f32_ne0_u32(
    cond: Uint32, t_val: Float32, f_val: Float32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Uint32(cond).ir_value(loc=loc, ip=ip),
                Float32(t_val).ir_value(loc=loc, ip=ip),
                Float32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; selp.f32 $0, $2, $3, p; }",
            "=f,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_f32_lt0_i32(
    cond: Int32, t_val: Float32, f_val: Float32, *, loc=None, ip=None
) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [
                Int32(cond).ir_value(loc=loc, ip=ip),
                Float32(t_val).ir_value(loc=loc, ip=ip),
                Float32(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.lt.s32 p, $1, 0; selp.f32 $0, $2, $3, p; }",
            "=f,r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _selp_i64_ne0_u32(
    cond: Uint32, t_val: Int64, f_val: Int64, *, loc=None, ip=None
) -> Int64:
    return Int64(
        llvm.inline_asm(
            T.i64(),
            [
                Uint32(cond).ir_value(loc=loc, ip=ip),
                Int64(t_val).ir_value(loc=loc, ip=ip),
                Int64(f_val).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.ne.u32 p, $1, 0; selp.s64 $0, $2, $3, p; }",
            "=l,r,l,l",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _is_filled_slot_u32(lane: Int32, chosen_id: Int32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(lane).ir_value(loc=loc, ip=ip),
                Int32(chosen_id).ir_value(loc=loc, ip=ip),
            ],
            "{\n"
            "  .reg .pred p0, p1, p;\n"
            "  setp.lt.s32 p0, $1, 6;\n"
            "  setp.ge.s32 p1, $2, 0;\n"
            "  and.pred p, p0, p1;\n"
            "  selp.u32 $0, 1, 0, p;\n"
            "}",
            "=r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _is_finite_f32_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(val).ir_value(loc=loc, ip=ip)],
            "{\n"
            "  .reg .b32 b, absb;\n"
            "  .reg .pred p;\n"
            "  mov.b32 b, $1;\n"
            "  and.b32 absb, b, 0x7fffffff;\n"
            "  setp.lt.u32 p, absb, 0x7f800000;\n"
            "  selp.u32 $0, 1, 0, p;\n"
            "}",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _is_gt0_f32_u32(val: Float32, zero_f32: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [
                Float32(val).ir_value(loc=loc, ip=ip),
                Float32(zero_f32).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .pred p; setp.gt.f32 p, $1, $2; selp.u32 $0, 1, 0, p; }",
            "=r,f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _sum_f32(a: Float32, b: Float32) -> Float32:
    return a + b


@cute.jit
def _sqrtsoftplus_f32(x: Float32) -> Float32:
    pos = fmax_f32(x, Float32(0.0))
    sp = pos + cute.math.log1p(
        cute.math.exp(-fabs_f32(x), fastmath=False),
        fastmath=False,
    )
    return cute.math.sqrt(sp, fastmath=False)


@cute.jit
def _sigmoid_f32(x: Float32) -> Float32:
    return div_rn_f32(
        Float32(1.0),
        Float32(1.0) + cute.math.exp(-x, fastmath=False),
    )


class _WarpRouteTopK384K6Kernel:
    """Warp-per-token CuTeDSL router for E=384, top_k=6 (0 SMEM, 0 BAR.SYNC).

    Maps 384 experts across 32 warp lanes x 12 experts/lane in 3 coalesced
    4-element chunks (eid = chunk * 128 + lane * 4 + j), performs warp-only
    SHFL.BFLY top-6 argmax with exact NaN handling and descending-ID tie
    breaking, and reproduces FP32 sqrtsoftplus / sigmoid / softmax weights.
    """

    def __init__(
        self,
        *,
        is_bf16: bool,
        score_func: str,
        renormalize: bool,
        has_correction_bias: bool,
        has_image_bias: bool,
        has_valid_tokens: bool,
        warps_per_cta: int = _CUTE_ROUTE_WARPS_PER_CTA,
    ):
        self.is_bf16 = bool(is_bf16)
        self.score_func = str(score_func)
        self.renormalize = bool(renormalize)
        self.has_correction_bias = bool(has_correction_bias)
        self.has_image_bias = bool(has_image_bias)
        self.has_valid_tokens = bool(has_valid_tokens)
        self.warps_per_cta = int(warps_per_cta)

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        topk_logits: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        correction_bias: cute.Pointer,
        image_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
        stream: cuda.CUstream,
    ):
        grid_x = (num_tokens + Int32(self.warps_per_cta - 1)) // Int32(
            self.warps_per_cta
        )
        self.kernel(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            correction_bias,
            image_correction_bias,
            image_mask,
            num_valid_tokens,
            logits_row_stride,
            topk_row_stride,
            ids_row_stride,
            weights_row_stride,
            image_mask_stride,
            routed_scaling_factor,
            num_tokens,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self.warps_per_cta * 32, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _route_valid_token(
        self,
        logits: cute.Pointer,
        topk_logits_base: Int64,
        topk_ids_base: Int64,
        topk_weights_base: Int64,
        correction_bias: cute.Pointer,
        image_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        tok: Int64,
        lane: Int32,
    ):
        logits_base = Int64(logits.toint())
        lane4 = Int64(lane) << Int64(2)

        # Load 3 chunks x 4 contiguous experts/lane (32 lanes x 12 = 384).
        raw = []
        if cutlass.const_expr(self.is_bf16):
            row_addr = logits_base + (tok * logits_row_stride + lane4) * Int64(2)
            for chunk in cutlass.range_constexpr(3):
                w0, w1 = ld_global_v2_u32(row_addr + Int64(chunk * 128 * 2))
                raw.append(u32_as_f32(w0 << Uint32(16)))
                raw.append(u32_as_f32(w0 & Uint32(0xFFFF0000)))
                raw.append(u32_as_f32(w1 << Uint32(16)))
                raw.append(u32_as_f32(w1 & Uint32(0xFFFF0000)))
        else:
            row_addr = logits_base + (tok * logits_row_stride + lane4) * Int64(4)
            for chunk in cutlass.range_constexpr(3):
                w0, w1, w2, w3 = ld_global_v4_u32(row_addr + Int64(chunk * 128 * 4))
                raw.append(u32_as_f32(w0))
                raw.append(u32_as_f32(w1))
                raw.append(u32_as_f32(w2))
                raw.append(u32_as_f32(w3))

        # Compute FP32 scores matching Triton routing.
        if cutlass.const_expr(self.score_func == "sqrtsoftplus"):
            sc = [_sqrtsoftplus_f32(raw[g]) for g in range(12)]
        elif cutlass.const_expr(self.score_func == "sigmoid"):
            sc = [_sigmoid_f32(raw[g]) for g in range(12)]
        elif cutlass.const_expr(self.has_correction_bias or self.has_image_bias):
            local_max = raw[0]
            for g in cutlass.range_constexpr(1, 12):
                local_max = fmax_f32(local_max, raw[g])
            warp_max = warp_reduce(local_max, fmax_f32)
            exp_vals = [
                cute.math.exp(raw[g] - warp_max, fastmath=False) for g in range(12)
            ]
            local_sum = exp_vals[0]
            for g in cutlass.range_constexpr(1, 12):
                local_sum = local_sum + exp_vals[g]
            warp_sum = warp_reduce(local_sum, _sum_f32)
            sc = [div_rn_f32(exp_vals[g], warp_sum) for g in range(12)]
        else:
            sc = [raw[g] for g in range(12)]

        # Apply optional correction / modality image bias.
        if cutlass.const_expr(self.has_correction_bias and self.has_image_bias):
            is_img = _ld_global_u8_u32(
                Int64(image_mask.toint()) + tok * image_mask_stride
            )
            bias_base = _selp_i64_ne0_u32(
                is_img,
                Int64(image_correction_bias.toint()),
                Int64(correction_bias.toint()),
            ) + lane4 * Int64(4)
            sel = []
            for chunk in cutlass.range_constexpr(3):
                b0, b1, b2, b3 = ld_global_nc_v4_u32(bias_base + Int64(chunk * 128 * 4))
                base_g = chunk * 4
                sel.append(sc[base_g + 0] + u32_as_f32(b0))
                sel.append(sc[base_g + 1] + u32_as_f32(b1))
                sel.append(sc[base_g + 2] + u32_as_f32(b2))
                sel.append(sc[base_g + 3] + u32_as_f32(b3))
        elif cutlass.const_expr(self.has_correction_bias):
            bias_base = Int64(correction_bias.toint()) + lane4 * Int64(4)
            sel = []
            for chunk in cutlass.range_constexpr(3):
                b0, b1, b2, b3 = ld_global_nc_v4_u32(bias_base + Int64(chunk * 128 * 4))
                base_g = chunk * 4
                sel.append(sc[base_g + 0] + u32_as_f32(b0))
                sel.append(sc[base_g + 1] + u32_as_f32(b1))
                sel.append(sc[base_g + 2] + u32_as_f32(b2))
                sel.append(sc[base_g + 3] + u32_as_f32(b3))
        elif cutlass.const_expr(self.has_image_bias):
            is_img = _ld_global_u8_u32(
                Int64(image_mask.toint()) + tok * image_mask_stride
            )
            bias_base = Int64(image_correction_bias.toint()) + lane4 * Int64(4)
            sel = []
            for chunk in cutlass.range_constexpr(3):
                b0, b1, b2, b3 = ld_global_nc_v4_u32(bias_base + Int64(chunk * 128 * 4))
                base_g = chunk * 4
                sel.append(
                    _selp_f32_ne0_u32(
                        is_img, sc[base_g + 0] + u32_as_f32(b0), sc[base_g + 0]
                    )
                )
                sel.append(
                    _selp_f32_ne0_u32(
                        is_img, sc[base_g + 1] + u32_as_f32(b1), sc[base_g + 1]
                    )
                )
                sel.append(
                    _selp_f32_ne0_u32(
                        is_img, sc[base_g + 2] + u32_as_f32(b2), sc[base_g + 2]
                    )
                )
                sel.append(
                    _selp_f32_ne0_u32(
                        is_img, sc[base_g + 3] + u32_as_f32(b3), sc[base_g + 3]
                    )
                )
        else:
            sel = sc

        zero_f32 = Float32(0.0)
        nan_f32 = u32_as_f32(Uint32(0x7FC00000))
        keys = [_selection_key_u32(sel[g], zero_f32) for g in range(12)]

        chosen_id = Int32(-1)
        chosen_logit = Float32(0.0)
        chosen_score = Float32(0.0)
        lane_base_id = lane << Int32(2)

        # Warp-only SHFL.BFLY top-6 selection (0 SMEM, 0 BAR.SYNC).
        for slot in cutlass.range_constexpr(_CUTE_ROUTE_TOP_K):
            best_key = keys[0]
            best_id = lane_base_id
            for g in cutlass.range_constexpr(1, 12):
                eid = Int32((g // 4) * 128 + (g % 4)) + lane_base_id
                best_key, best_id = _argmax_local_ge(best_key, best_id, keys[g], eid)

            for stage in cutlass.range_constexpr(5):
                off = 16 >> stage
                other_key = cute.arch.shuffle_sync_bfly(best_key, offset=off)
                other_id = cute.arch.shuffle_sync_bfly(best_id, offset=off)
                best_key, best_id = _argmax_warp_pair(
                    best_key, best_id, other_key, other_id
                )

            warp_key = best_key
            win_id = _selp_i32_ne0_u32(warp_key, best_id, Int32(-1))
            owner_lane = _selp_i32_ne0_u32(
                warp_key, (best_id >> Int32(2)) & Int32(31), Int32(0)
            )

            local_l = Float32(0.0)
            local_s = Float32(0.0)
            for g in cutlass.range_constexpr(12):
                eid = Int32((g // 4) * 128 + (g % 4)) + lane_base_id
                local_l = _selp_f32_eq_i32(eid, win_id, raw[g], local_l)
                local_s = _selp_f32_eq_i32(eid, win_id, sc[g], local_s)
                keys[g] = _selp_u32_eq_i32(eid, win_id, Uint32(0), keys[g])

            win_l = cute.arch.shuffle_sync(local_l, owner_lane)
            win_s = cute.arch.shuffle_sync(local_s, owner_lane)
            win_l = _selp_f32_ne0_u32(warp_key, win_l, nan_f32)
            win_s = _selp_f32_ne0_u32(warp_key, win_s, Float32(0.0))

            chosen_id = _selp_i32_eq_i32(lane, Int32(slot), win_id, chosen_id)
            chosen_logit = _selp_f32_eq_i32(lane, Int32(slot), win_l, chosen_logit)
            chosen_score = _selp_f32_eq_i32(lane, Int32(slot), win_s, chosen_score)

        # Compute final weights matching Triton routing.
        if cutlass.const_expr(
            self.score_func == "sqrtsoftplus" or self.score_func == "sigmoid"
        ):
            if cutlass.const_expr(self.renormalize):
                # Binary-tree SHFL.BFLY over lanes 0..7 matches Triton TOPK_BLOCK=8.
                sum_w = chosen_score
                for stage in cutlass.range_constexpr(3):
                    sum_w = sum_w + cute.arch.shuffle_sync_bfly(
                        sum_w, offset=1 << stage
                    )
                denom = sum_w + Float32(1e-20)
                chosen_weight = div_rn_f32(chosen_score, denom)
            else:
                chosen_weight = chosen_score
        elif cutlass.const_expr(self.renormalize):
            filled_u32 = _is_filled_slot_u32(lane, chosen_id)
            neg_inf = u32_as_f32(Uint32(0xFF800000))
            masked_logit = _selp_f32_ne0_u32(filled_u32, chosen_logit, neg_inf)
            max_val = masked_logit
            for stage in cutlass.range_constexpr(3):
                max_val = fmax_f32(
                    max_val,
                    cute.arch.shuffle_sync_bfly(max_val, offset=1 << stage),
                )
            finite_u32 = _is_finite_f32_u32(max_val)
            safe_max = _selp_f32_ne0_u32(finite_u32, max_val, Float32(0.0))
            shifted = masked_logit - safe_max
            active_u32 = filled_u32 & finite_u32
            exp_logit = _selp_f32_ne0_u32(
                active_u32,
                cute.math.exp(shifted, fastmath=False),
                Float32(0.0),
            )
            denom = exp_logit
            for stage in cutlass.range_constexpr(3):
                denom = denom + cute.arch.shuffle_sync_bfly(denom, offset=1 << stage)
            pos_denom_u32 = _is_gt0_f32_u32(denom, zero_f32)
            safe_denom = _selp_f32_ne0_u32(pos_denom_u32, denom, Float32(1.0))
            chosen_weight = _selp_f32_ne0_u32(
                pos_denom_u32,
                div_rn_f32(exp_logit, safe_denom),
                Float32(0.0),
            )
        else:
            chosen_weight = chosen_logit

        chosen_weight = _selp_f32_lt0_i32(chosen_id, Float32(0.0), chosen_weight)
        chosen_weight = chosen_weight * routed_scaling_factor

        if lane < Int32(_CUTE_ROUTE_TOP_K):
            _st_global_f32(
                topk_logits_base + (tok * topk_row_stride + Int64(lane)) * Int64(4),
                chosen_logit,
            )
            _st_global_i32(
                topk_ids_base + (tok * ids_row_stride + Int64(lane)) * Int64(4),
                chosen_id,
            )
            _st_global_f32(
                topk_weights_base + (tok * weights_row_stride + Int64(lane)) * Int64(4),
                chosen_weight,
            )
        return chosen_id

    @cute.kernel
    def kernel(
        self,
        logits: cute.Pointer,
        topk_logits: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        correction_bias: cute.Pointer,
        image_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, _, _ = cute.arch.block_idx()
        warp = Int32(tid) >> Int32(5)
        lane = Int32(tid) & Int32(31)
        tok = Int64(bid) * Int64(self.warps_per_cta) + Int64(warp)

        if tok < Int64(num_tokens):
            topk_logits_base = Int64(topk_logits.toint())
            topk_ids_base = Int64(topk_ids.toint())
            topk_weights_base = Int64(topk_weights.toint())

            if cutlass.const_expr(self.has_valid_tokens):
                valid_count = Int32(ld_global_u32(Int64(num_valid_tokens.toint())))
                if tok >= Int64(valid_count):
                    if lane < Int32(_CUTE_ROUTE_TOP_K):
                        _st_global_f32(
                            topk_logits_base
                            + (tok * topk_row_stride + Int64(lane)) * Int64(4),
                            Float32(0.0),
                        )
                        _st_global_i32(
                            topk_ids_base
                            + (tok * ids_row_stride + Int64(lane)) * Int64(4),
                            Int32(-1),
                        )
                        _st_global_f32(
                            topk_weights_base
                            + (tok * weights_row_stride + Int64(lane)) * Int64(4),
                            Float32(0.0),
                        )
                else:
                    self._route_valid_token(
                        logits,
                        topk_logits_base,
                        topk_ids_base,
                        topk_weights_base,
                        correction_bias,
                        image_correction_bias,
                        image_mask,
                        logits_row_stride,
                        topk_row_stride,
                        ids_row_stride,
                        weights_row_stride,
                        image_mask_stride,
                        routed_scaling_factor,
                        tok,
                        lane,
                    )
            else:
                self._route_valid_token(
                    logits,
                    topk_logits_base,
                    topk_ids_base,
                    topk_weights_base,
                    correction_bias,
                    image_correction_bias,
                    image_mask,
                    logits_row_stride,
                    topk_row_stride,
                    ids_row_stride,
                    weights_row_stride,
                    image_mask_stride,
                    routed_scaling_factor,
                    tok,
                    lane,
                )


class _WarpRouteTopK384K6HistKernel(_WarpRouteTopK384K6Kernel):
    """Fused warp-per-token top-6 router + per-CTA SMEM expert histogram.

    Partitions tokens into ``hist_grid_x`` contiguous token-aligned chunks so
    CTA ``cta`` owns tokens ``[cta * tok_chunk, min((cta + 1) * tok_chunk, M))``.
    Each warp loops over its strided tokens inside the CTA's chunk, computes
    bit-exact top-6 routing identical to ``_WarpRouteTopK384K6Kernel``, and
    tallies valid selected expert IDs into a 1,536 B SMEM histogram via
    ``red.shared.add.u32``, writing ``cta_counts[cta, 0..383]`` at exit.
    Eliminates the separate histogram kernel launch with zero extra VRAM when
    ``cta_counts`` aliases ``materialized_intermediate``.
    """

    def __init__(
        self,
        *,
        is_bf16: bool,
        score_func: str,
        renormalize: bool,
        has_correction_bias: bool,
        has_image_bias: bool,
        has_valid_tokens: bool,
        warps_per_cta: int = _CUTE_ROUTE_HIST_WARPS_PER_CTA,
    ):
        super().__init__(
            is_bf16=is_bf16,
            score_func=score_func,
            renormalize=renormalize,
            has_correction_bias=has_correction_bias,
            has_image_bias=has_image_bias,
            has_valid_tokens=has_valid_tokens,
            warps_per_cta=warps_per_cta,
        )
        self.block_threads = self.warps_per_cta * 32
        self.e_iters = (
            _CUTE_ROUTE_EXPERTS + self.block_threads - 1
        ) // self.block_threads

    @cute.jit
    def __call__(
        self,
        logits: cute.Pointer,
        topk_logits: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        correction_bias: cute.Pointer,
        image_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        cta_counts: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
        hist_grid_x: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            logits,
            topk_logits,
            topk_ids,
            topk_weights,
            correction_bias,
            image_correction_bias,
            image_mask,
            num_valid_tokens,
            cta_counts,
            logits_row_stride,
            topk_row_stride,
            ids_row_stride,
            weights_row_stride,
            image_mask_stride,
            routed_scaling_factor,
            num_tokens,
            hist_grid_x,
        ).launch(
            grid=(hist_grid_x, 1, 1),
            block=(self.block_threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        logits: cute.Pointer,
        topk_logits: cute.Pointer,
        topk_ids: cute.Pointer,
        topk_weights: cute.Pointer,
        correction_bias: cute.Pointer,
        image_correction_bias: cute.Pointer,
        image_mask: cute.Pointer,
        num_valid_tokens: cute.Pointer,
        cta_counts: cute.Pointer,
        logits_row_stride: Int64,
        topk_row_stride: Int64,
        ids_row_stride: Int64,
        weights_row_stride: Int64,
        image_mask_stride: Int64,
        routed_scaling_factor: Float32,
        num_tokens: Int32,
        hist_grid_x: Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        tid = Int32(tidx)
        cta = Int32(bidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        smem = cutlass.utils.SmemAllocator()
        smem_hist = smem.allocate_tensor(
            Int32, cute.make_layout((_CUTE_ROUTE_EXPERTS,), stride=(1,)), 16
        )
        smem_hist_base = shared_ptr_to_u32(smem_hist.iterator)

        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * self.block_threads) + tid
            if e < Int32(_CUTE_ROUTE_EXPERTS):
                smem_hist[e] = Int32(0)
        cute.arch.sync_threads()

        tok_chunk = (num_tokens + hist_grid_x - Int32(1)) // hist_grid_x
        tok_start = cta * tok_chunk
        tok_end = tok_start + tok_chunk
        if tok_end > num_tokens:
            tok_end = num_tokens

        topk_logits_base = Int64(topk_logits.toint())
        topk_ids_base = Int64(topk_ids.toint())
        topk_weights_base = Int64(topk_weights.toint())
        valid_count = num_tokens
        if cutlass.const_expr(self.has_valid_tokens):
            valid_count = Int32(ld_global_u32(Int64(num_valid_tokens.toint())))

        tok = tok_start + warp
        while tok < tok_end:
            tok64 = Int64(tok)
            if cutlass.const_expr(self.has_valid_tokens):
                if tok >= valid_count:
                    if lane < Int32(_CUTE_ROUTE_TOP_K):
                        _st_global_f32(
                            topk_logits_base
                            + (tok64 * topk_row_stride + Int64(lane)) * Int64(4),
                            Float32(0.0),
                        )
                        _st_global_i32(
                            topk_ids_base
                            + (tok64 * ids_row_stride + Int64(lane)) * Int64(4),
                            Int32(-1),
                        )
                        _st_global_f32(
                            topk_weights_base
                            + (tok64 * weights_row_stride + Int64(lane)) * Int64(4),
                            Float32(0.0),
                        )
                else:
                    chosen_id = self._route_valid_token(
                        logits,
                        topk_logits_base,
                        topk_ids_base,
                        topk_weights_base,
                        correction_bias,
                        image_correction_bias,
                        image_mask,
                        logits_row_stride,
                        topk_row_stride,
                        ids_row_stride,
                        weights_row_stride,
                        image_mask_stride,
                        routed_scaling_factor,
                        tok64,
                        lane,
                    )
                    if (
                        lane < Int32(_CUTE_ROUTE_TOP_K)
                        and chosen_id >= Int32(0)
                        and chosen_id < Int32(_CUTE_ROUTE_EXPERTS)
                    ):
                        _red_shared_add_u32(
                            smem_hist_base + Uint32(chosen_id << Int32(2)),
                            Int32(1),
                        )
            else:
                chosen_id = self._route_valid_token(
                    logits,
                    topk_logits_base,
                    topk_ids_base,
                    topk_weights_base,
                    correction_bias,
                    image_correction_bias,
                    image_mask,
                    logits_row_stride,
                    topk_row_stride,
                    ids_row_stride,
                    weights_row_stride,
                    image_mask_stride,
                    routed_scaling_factor,
                    tok64,
                    lane,
                )
                if (
                    lane < Int32(_CUTE_ROUTE_TOP_K)
                    and chosen_id >= Int32(0)
                    and chosen_id < Int32(_CUTE_ROUTE_EXPERTS)
                ):
                    _red_shared_add_u32(
                        smem_hist_base + Uint32(chosen_id << Int32(2)),
                        Int32(1),
                    )
            tok = tok + Int32(self.warps_per_cta)
        cute.arch.sync_threads()

        out_row = cta * Int32(_CUTE_ROUTE_EXPERTS)
        for it in cutlass.range_constexpr(self.e_iters):
            e = Int32(it * self.block_threads) + tid
            if e < Int32(_CUTE_ROUTE_EXPERTS):
                cta_counts[out_row + e] = smem_hist[e]


def _cute_route_compile_key(
    *,
    is_bf16: bool,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
) -> tuple:
    return (
        _CUTE_ROUTE_EXPERTS,
        _CUTE_ROUTE_TOP_K,
        _CUTE_ROUTE_WARPS_PER_CTA,
        bool(is_bf16),
        str(score_func),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
    )


def _cute_route_hist_compile_key(
    *,
    is_bf16: bool,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
) -> tuple:
    return (
        "hist",
        _CUTE_ROUTE_EXPERTS,
        _CUTE_ROUTE_TOP_K,
        _CUTE_ROUTE_HIST_WARPS_PER_CTA,
        bool(is_bf16),
        str(score_func),
        bool(renormalize),
        bool(has_correction_bias),
        bool(has_image_bias),
        bool(has_valid_tokens),
    )


def _compile_cute_route_topk_hist(
    ordinal: int,
    *,
    is_bf16: bool,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
):
    key = _cute_route_hist_compile_key(
        is_bf16=is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
    )
    cache_key = (int(ordinal), key)
    cached = _CUTE_ROUTE_TOPK_HIST_CACHE.get(cache_key)
    if cached is not None and not planning():
        return cached
    kernel = _WarpRouteTopK384K6HistKernel(
        is_bf16=is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
    )
    logits_type = BFloat16 if is_bf16 else Float32
    logits_align = 8 if is_bf16 else 16

    def _dummy_ptr(dtype, align):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            _dummy_ptr(logits_type, logits_align),
            _dummy_ptr(Float32, 4),
            _dummy_ptr(Int32, 4),
            _dummy_ptr(Float32, 4),
            _dummy_ptr(Float32, 16),
            _dummy_ptr(Float32, 16),
            _dummy_ptr(Uint8, 1),
            _dummy_ptr(Int32, 4),
            _dummy_ptr(Int32, 16),
            Int64(384),
            Int64(6),
            Int64(6),
            Int64(6),
            Int64(1),
            Float32(1.0),
            Int32(_CUTE_ROUTE_MIN_TOKENS),
            Int32(1),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.cute_route_topk_hist", 1, key),
        )
    if not planning():
        _CUTE_ROUTE_TOPK_HIST_CACHE[cache_key] = compiled
    return compiled


def _compile_cute_route_topk(
    ordinal: int,
    *,
    is_bf16: bool,
    score_func: str,
    renormalize: bool,
    has_correction_bias: bool,
    has_image_bias: bool,
    has_valid_tokens: bool,
):
    key = _cute_route_compile_key(
        is_bf16=is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
    )
    cache_key = (int(ordinal), key)
    cached = _CUTE_ROUTE_TOPK_CACHE.get(cache_key)
    if cached is not None and not planning():
        return cached
    kernel = _WarpRouteTopK384K6Kernel(
        is_bf16=is_bf16,
        score_func=score_func,
        renormalize=renormalize,
        has_correction_bias=has_correction_bias,
        has_image_bias=has_image_bias,
        has_valid_tokens=has_valid_tokens,
    )
    logits_type = BFloat16 if is_bf16 else Float32
    logits_align = 8 if is_bf16 else 16

    def _dummy_ptr(dtype, align):
        return make_ptr(dtype, 16, cute.AddressSpace.gmem, assumed_align=align)

    with torch.cuda.device(ordinal):
        compiled = b12x_compile(
            kernel,
            _dummy_ptr(logits_type, logits_align),
            _dummy_ptr(Float32, 4),
            _dummy_ptr(Int32, 4),
            _dummy_ptr(Float32, 4),
            _dummy_ptr(Float32, 16),
            _dummy_ptr(Float32, 16),
            _dummy_ptr(Uint8, 1),
            _dummy_ptr(Int32, 4),
            Int64(384),
            Int64(6),
            Int64(6),
            Int64(6),
            Int64(1),
            Float32(1.0),
            Int32(_CUTE_ROUTE_MIN_TOKENS),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key("moe.cute_route_topk", 1, key),
        )
    if not planning():
        _CUTE_ROUTE_TOPK_CACHE[cache_key] = compiled
    return compiled


def _cute_route_runtime_args(
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    routed_scaling_factor: float,
) -> tuple:
    is_bf16 = router_logits.dtype == torch.bfloat16
    logits_type = BFloat16 if is_bf16 else Float32
    logits_align = 8 if is_bf16 else 16

    def _ptr(tensor: torch.Tensor | None, dtype, align: int):
        addr = tensor.data_ptr() if tensor is not None else 16
        return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)

    has_image = image_correction_bias is not None and image_mask is not None
    return (
        _ptr(router_logits, logits_type, logits_align),
        _ptr(topk_logits, Float32, 4),
        _ptr(topk_ids, Int32, 4),
        _ptr(topk_weights, Float32, 4),
        _ptr(correction_bias, Float32, 16),
        _ptr(image_correction_bias if has_image else None, Float32, 16),
        _ptr(image_mask if has_image else None, Uint8, 1),
        _ptr(num_valid_tokens, Int32, 4),
        Int64(router_logits.stride(0)),
        Int64(topk_logits.stride(0)),
        Int64(topk_ids.stride(0)),
        Int64(topk_weights.stride(0)),
        Int64(image_mask.stride(0)) if has_image else Int64(0),
        Float32(routed_scaling_factor),
        Int32(router_logits.shape[0]),
        current_cuda_stream(),
    )


def _cute_route_hist_runtime_args(
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    cta_counts: torch.Tensor,
    hist_grid_x: int,
    *,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    num_valid_tokens: torch.Tensor | None,
    routed_scaling_factor: float,
) -> tuple:
    is_bf16 = router_logits.dtype == torch.bfloat16
    logits_type = BFloat16 if is_bf16 else Float32
    logits_align = 8 if is_bf16 else 16

    def _ptr(tensor: torch.Tensor | None, dtype, align: int):
        addr = tensor.data_ptr() if tensor is not None else 16
        return make_ptr(dtype, addr, cute.AddressSpace.gmem, assumed_align=align)

    has_image = image_correction_bias is not None and image_mask is not None
    return (
        _ptr(router_logits, logits_type, logits_align),
        _ptr(topk_logits, Float32, 4),
        _ptr(topk_ids, Int32, 4),
        _ptr(topk_weights, Float32, 4),
        _ptr(correction_bias, Float32, 16),
        _ptr(image_correction_bias if has_image else None, Float32, 16),
        _ptr(image_mask if has_image else None, Uint8, 1),
        _ptr(num_valid_tokens, Int32, 4),
        _ptr(cta_counts, Int32, 16),
        Int64(router_logits.stride(0)),
        Int64(topk_logits.stride(0)),
        Int64(topk_ids.stride(0)),
        Int64(topk_weights.stride(0)),
        Int64(image_mask.stride(0)) if has_image else Int64(0),
        Float32(routed_scaling_factor),
        Int32(router_logits.shape[0]),
        Int32(int(hist_grid_x)),
        current_cuda_stream(),
    )


def _can_use_cute_route_topk(
    router_logits: torch.Tensor,
    *,
    num_tokens: int,
    num_experts: int,
    top_k: int,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
    check_min_tokens: bool = True,
) -> bool:
    if not isinstance(router_logits, torch.Tensor):
        return False
    if (
        num_experts != _CUTE_ROUTE_EXPERTS
        or top_k != _CUTE_ROUTE_TOP_K
        or (check_min_tokens and num_tokens < _CUTE_ROUTE_MIN_TOKENS)
    ):
        return False
    if router_logits.dtype not in (torch.bfloat16, torch.float32):
        return False
    if router_logits.stride(0) % 4 != 0:
        return False
    logits_align = 8 if router_logits.dtype == torch.bfloat16 else 16
    if router_logits.data_ptr() % logits_align != 0:
        return False
    if correction_bias is not None and (
        correction_bias.stride(0) != 1 or correction_bias.data_ptr() % 16 != 0
    ):
        return False
    if (
        image_correction_bias is not None
        and image_mask is not None
        and (
            image_correction_bias.stride(0) != 1
            or image_correction_bias.data_ptr() % 16 != 0
        )
    ):
        return False
    return True


class _CuteRouteTopKLauncher:
    """Prepared launcher wrapper for the prefill CuTeDSL warp-per-token router."""

    def __init__(self, compiled, *, is_bf16: bool, compiled_hist=None):
        self.compiled = compiled
        self.is_bf16 = bool(is_bf16)
        self.compiled_hist = compiled_hist


class _RouteTopKKernelDispatch:
    """Wrapper around Triton _route_topk_triton_kernel enabling prefill CuTeDSL preparation."""

    def __init__(self, triton_kernel):
        self._triton_kernel = triton_kernel

    def __getitem__(self, grid):
        return self._triton_kernel[grid]

    def __getattr__(self, name):
        return getattr(self._triton_kernel, name)

    def warmup(self, *args, **kwargs):
        grid = kwargs.get("grid")
        num_tokens = int(grid[0]) if isinstance(grid, (tuple, list)) and grid else 0
        if (
            len(args) >= 16
            and num_tokens >= _CUTE_ROUTE_MIN_TOKENS
            and int(args[15]) == _CUTE_ROUTE_EXPERTS
            and int(kwargs.get("TOP_K", 0)) == _CUTE_ROUTE_TOP_K
            and args[0] in (torch.bfloat16, torch.float32)
            and int(args[7]) % 4 == 0
            and (
                not bool(kwargs.get("HAS_CORRECTION_BIAS", False)) or int(args[11]) == 1
            )
            and (not bool(kwargs.get("HAS_IMAGE_BIAS", False)) or int(args[12]) == 1)
            # Keep SM89 on its native launcher or its Triton fallback, as in eager.
            and get_sm_version(torch.cuda.current_device()) >= 120
        ):
            is_bf16 = args[0] == torch.bfloat16
            ordinal = torch.cuda.current_device()
            compiled = _compile_cute_route_topk(
                ordinal,
                is_bf16=is_bf16,
                score_func=str(kwargs["SCORE_FUNC"]),
                renormalize=bool(kwargs["RENORMALIZE"]),
                has_correction_bias=bool(kwargs["HAS_CORRECTION_BIAS"]),
                has_image_bias=bool(kwargs["HAS_IMAGE_BIAS"]),
                has_valid_tokens=bool(kwargs["HAS_VALID_TOKENS"]),
            )
            compiled_hist = _compile_cute_route_topk_hist(
                ordinal,
                is_bf16=is_bf16,
                score_func=str(kwargs["SCORE_FUNC"]),
                renormalize=bool(kwargs["RENORMALIZE"]),
                has_correction_bias=bool(kwargs["HAS_CORRECTION_BIAS"]),
                has_image_bias=bool(kwargs["HAS_IMAGE_BIAS"]),
                has_valid_tokens=bool(kwargs["HAS_VALID_TOKENS"]),
            )
            launcher = _CuteRouteTopKLauncher(
                compiled, is_bf16=is_bf16, compiled_hist=compiled_hist
            )
            return attach_programs(launcher, compiled, compiled_hist)
        return self._triton_kernel.warmup(*args, **kwargs)


@triton.jit
def _route_topk_values(
    logits_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    pid,
    logits_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
):
    expert_offsets = tl.arange(0, BLOCK_E)
    expert_offsets_i32 = expert_offsets.to(tl.int32)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K
    neg_inf = float("-inf")
    row_ptr = logits_ptr + pid * logits_row_stride
    logits = tl.load(
        row_ptr + expert_offsets, mask=expert_offsets < num_experts, other=neg_inf
    )
    logits = logits.to(tl.float32)
    if SCORE_FUNC == "sqrtsoftplus":
        scores = tl.sqrt(
            tl.maximum(logits, 0.0) + libdevice.log1p(tl.exp(-tl.abs(logits)))
        )
    elif SCORE_FUNC == "sigmoid":
        scores = tl.sigmoid(logits)
    elif HAS_CORRECTION_BIAS or HAS_IMAGE_BIAS:
        exp_logits = tl.exp(logits - tl.max(logits, axis=0))
        scores = exp_logits / tl.sum(exp_logits, axis=0)
    else:
        scores = logits
    selection_scores = scores
    if HAS_CORRECTION_BIAS:
        selection_scores += tl.load(
            correction_bias_ptr + expert_offsets * correction_bias_stride,
            mask=expert_offsets < num_experts,
            other=0.0,
        ).to(tl.float32)
    if HAS_IMAGE_BIAS:
        is_image = tl.load(image_mask_ptr + pid * image_mask_stride)
        if is_image:
            image_bias = tl.load(
                image_correction_bias_ptr
                + expert_offsets * image_correction_bias_stride,
                mask=expert_offsets < num_experts,
                other=0.0,
            ).to(tl.float32)
            selection_scores = scores + image_bias
    eligible = expert_offsets < num_experts
    remaining = tl.where(eligible, selection_scores, neg_inf)

    # Pack (order-preserving uint32(score), expert_id) into a single uint64 so
    # each top-k step performs one reduction and breaks ties by larger expert ID.
    # NaN scores have exponent all-ones with non-zero mantissa; excluding them
    # keeps unfilled slots at packed == 0 so they resolve to ID -1.
    clean = remaining + 0.0
    bits = clean.to(tl.uint32, bitcast=True)
    selectable = eligible & ((bits & 0x7FFFFFFF) <= 0x7F800000)
    key_u32 = tl.where((bits & 0x80000000) != 0, ~bits, bits | 0x80000000)
    packed = tl.where(
        selectable,
        (key_u32.to(tl.uint64) << 16) | expert_offsets.to(tl.uint64),
        tl.full((BLOCK_E,), 0, dtype=tl.uint64),
    )

    if TOP_K >= 8:
        sorted_packed = tl.sort(packed, descending=True)
        top_packed = tl.gather(sorted_packed, topk_offsets, axis=0)
        has_best = topk_mask & (top_packed != 0)
        topk_ids = tl.where(has_best, (top_packed & 0xFFFF).to(tl.int32), -1)
    else:
        topk_ids = tl.full((TOPK_BLOCK,), -1, dtype=tl.int32)
        for slot in range(TOP_K):
            best_packed = tl.max(packed, axis=0)
            has_best = best_packed != 0
            best_ids = tl.where(has_best, (best_packed & 0xFFFF).to(tl.int32), -1)
            topk_ids = tl.where(topk_offsets == slot, best_ids, topk_ids)
            packed = tl.where(has_best & (expert_offsets_i32 == best_ids), 0, packed)

    # A slot is unfilled (ID -1) when every remaining selection score is NaN.
    # Gather at a clamped index so the lookup stays in bounds; the slot then
    # reports a NaN logit and a zero weight.
    unfilled = topk_ids < 0
    safe_ids = tl.maximum(topk_ids, 0)
    topk_logits = tl.where(unfilled, float("nan"), tl.gather(logits, safe_ids, axis=0))
    if SCORE_FUNC == "sqrtsoftplus" or SCORE_FUNC == "sigmoid":
        topk_weights = tl.where(
            topk_mask & ~unfilled, tl.gather(scores, safe_ids, axis=0), 0.0
        )
        if RENORMALIZE and (TOP_K > 1 or SCORE_FUNC == "sigmoid"):
            topk_weights /= tl.sum(topk_weights, axis=0) + 1e-20
    elif RENORMALIZE:
        # Unfilled slots carry a NaN logit; leave them out of the softmax so
        # they cannot poison the filled slots' weights. Guard non-finite
        # max_val (e.g. all -inf or all unfilled) so (-inf) - (-inf) and 0/0
        # cannot produce NaN weights.
        filled = topk_mask & ~unfilled
        masked_logits = tl.where(filled, topk_logits, neg_inf)
        max_val = tl.max(masked_logits, axis=0)
        finite_max = (max_val - max_val) == 0.0
        safe_max = tl.where(finite_max, max_val, 0.0)
        shifted = masked_logits - safe_max
        exp_logits = tl.where(filled & finite_max, tl.exp(shifted), 0.0)
        denom = tl.sum(exp_logits, axis=0)
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        topk_weights = tl.where(denom > 0.0, exp_logits / safe_denom, 0.0)
    else:
        topk_weights = topk_logits
    topk_weights = tl.where(unfilled, 0.0, topk_weights)
    topk_weights *= routed_scaling_factor

    return topk_logits, topk_ids, topk_weights


@triton.jit(do_not_specialize=["num_experts"])
def _route_topk_triton_kernel(
    logits_ptr,
    topk_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    logits_row_stride,
    topk_row_stride,
    ids_row_stride,
    weights_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_experts,
    num_valid_tokens_ptr,
    BLOCK_E: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K

    if HAS_VALID_TOKENS:
        if pid >= tl.load(num_valid_tokens_ptr):
            tl.store(
                topk_logits_ptr + pid * topk_row_stride + topk_offsets, 0.0, topk_mask
            )
            tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, -1, topk_mask)
            tl.store(
                topk_weights_ptr + pid * weights_row_stride + topk_offsets,
                0.0,
                topk_mask,
            )
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    topk_logits, topk_ids, topk_weights = _route_topk_values(
        logits_ptr,
        correction_bias_ptr,
        image_correction_bias_ptr,
        image_mask_ptr,
        pid,
        logits_row_stride,
        correction_bias_stride,
        image_correction_bias_stride,
        image_mask_stride,
        routed_scaling_factor,
        num_experts,
        BLOCK_E,
        TOP_K,
        TOPK_BLOCK,
        RENORMALIZE,
        SCORE_FUNC,
        HAS_CORRECTION_BIAS,
        HAS_IMAGE_BIAS,
    )

    out_base = pid * topk_row_stride + topk_offsets
    tl.store(topk_logits_ptr + out_base, topk_logits, mask=topk_mask)
    tl.store(
        topk_ids_ptr + pid * ids_row_stride + topk_offsets, topk_ids, mask=topk_mask
    )
    tl.store(
        topk_weights_ptr + pid * weights_row_stride + topk_offsets,
        topk_weights,
        mask=topk_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


_route_topk_kernel = _RouteTopKKernelDispatch(_route_topk_triton_kernel)


@triton.jit
def _route_grouped_topk_values(
    logits_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    pid,
    logits_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_G_SIZE: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
):
    g_offs = tl.arange(0, BLOCK_G)
    e_in_g = tl.arange(0, BLOCK_G_SIZE)
    valid_g = g_offs < NUM_GROUPS
    valid_in_g = e_in_g < GROUP_SIZE
    valid_2d = valid_g[:, None] & valid_in_g[None, :]
    eid_2d = g_offs[:, None] * GROUP_SIZE + e_in_g[None, :]

    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K
    neg_inf = float("-inf")
    row_ptr = logits_ptr + pid * logits_row_stride
    logits_2d = tl.load(row_ptr + eid_2d, mask=valid_2d, other=neg_inf).to(tl.float32)

    if SCORE_FUNC == "sqrtsoftplus":
        scores_2d = tl.sqrt(
            tl.maximum(logits_2d, 0.0) + libdevice.log1p(tl.exp(-tl.abs(logits_2d)))
        )
    elif SCORE_FUNC == "sigmoid":
        scores_2d = tl.sigmoid(logits_2d)
    elif HAS_CORRECTION_BIAS or HAS_IMAGE_BIAS:
        row_max = tl.max(tl.where(valid_2d, logits_2d, neg_inf))
        exp_logits = tl.where(valid_2d, tl.exp(logits_2d - row_max), 0.0)
        scores_2d = exp_logits / tl.sum(exp_logits)
    else:
        scores_2d = logits_2d

    sel_2d = scores_2d
    if HAS_CORRECTION_BIAS:
        sel_2d += tl.load(
            correction_bias_ptr + eid_2d * correction_bias_stride,
            mask=valid_2d,
            other=0.0,
        ).to(tl.float32)
    if HAS_IMAGE_BIAS:
        is_image = tl.load(image_mask_ptr + pid * image_mask_stride)
        if is_image:
            image_bias = tl.load(
                image_correction_bias_ptr + eid_2d * image_correction_bias_stride,
                mask=valid_2d,
                other=0.0,
            ).to(tl.float32)
            sel_2d = scores_2d + image_bias

    clean_2d = tl.where(valid_2d, sel_2d, neg_inf) + 0.0
    bits_2d = clean_2d.to(tl.uint32, bitcast=True)
    selectable_2d = valid_2d & ((bits_2d & 0x7FFFFFFF) <= 0x7F800000)
    key_u32_2d = tl.where(
        (bits_2d & 0x80000000) != 0, ~bits_2d, bits_2d | 0x80000000
    )

    # Group score: sum of top-2 selection scores within each group (noaux_tc).
    packed_in_g = tl.where(
        selectable_2d,
        (key_u32_2d.to(tl.uint64) << 16) | e_in_g[None, :].to(tl.uint64),
        tl.full((BLOCK_G, BLOCK_G_SIZE), 0, dtype=tl.uint64),
    )
    max1_p = tl.max(packed_in_g, axis=1)
    has1 = valid_g & (max1_p != 0)
    idx1 = (max1_p & 0xFFFF).to(tl.int32)
    val1 = tl.sum(
        tl.where(has1[:, None] & valid_2d & (e_in_g[None, :] == idx1[:, None]), sel_2d, 0.0),
        axis=1,
    )
    if GROUP_SIZE >= 2:
        packed2_in_g = tl.where(e_in_g[None, :] == idx1[:, None], 0, packed_in_g)
        max2_p = tl.max(packed2_in_g, axis=1)
        has2 = valid_g & (max2_p != 0)
        idx2 = (max2_p & 0xFFFF).to(tl.int32)
        val2 = tl.sum(
            tl.where(
                has2[:, None] & valid_2d & (e_in_g[None, :] == idx2[:, None]),
                sel_2d,
                0.0,
            ),
            axis=1,
        )
        group_scores = tl.where(has1 & has2, val1 + val2, tl.where(has1, val1, neg_inf))
    else:
        group_scores = tl.where(has1, val1, neg_inf)

    g_clean = tl.where(has1, group_scores, neg_inf) + 0.0
    g_bits = g_clean.to(tl.uint32, bitcast=True)
    g_sel = has1 & ((g_bits & 0x7FFFFFFF) <= 0x7F800000)
    g_key = tl.where((g_bits & 0x80000000) != 0, ~g_bits, g_bits | 0x80000000)
    g_packed = tl.where(
        g_sel,
        (g_key.to(tl.uint64) << 16) | g_offs.to(tl.uint64),
        tl.full((BLOCK_G,), 0, dtype=tl.uint64),
    )

    group_keep = tl.zeros((BLOCK_G,), dtype=tl.int1)
    for _ in tl.static_range(TOPK_GROUP):
        best_gp = tl.max(g_packed, axis=0)
        has_g = best_gp != 0
        best_g = (best_gp & 0xFFFF).to(tl.int32)
        group_keep = group_keep | (has_g & (g_offs == best_g))
        g_packed = tl.where(has_g & (g_offs == best_g), 0, g_packed)

    BLOCK_FLAT: tl.constexpr = BLOCK_G * BLOCK_G_SIZE
    keep_2d = selectable_2d & group_keep[:, None]
    packed_global_2d = tl.where(
        keep_2d,
        (key_u32_2d.to(tl.uint64) << 16) | eid_2d.to(tl.uint64),
        tl.full((BLOCK_G, BLOCK_G_SIZE), 0, dtype=tl.uint64),
    )
    packed_flat = tl.reshape(packed_global_2d, (BLOCK_FLAT,))
    logits_flat = tl.reshape(logits_2d, (BLOCK_FLAT,))
    scores_flat = tl.reshape(scores_2d, (BLOCK_FLAT,))
    eid_flat = tl.reshape(eid_2d, (BLOCK_FLAT,)).to(tl.int32)

    if TOP_K >= 8:
        sorted_packed = tl.sort(packed_flat, descending=True)
        top_packed = tl.gather(sorted_packed, topk_offsets, axis=0)
        has_best = topk_mask & (top_packed != 0)
        topk_ids = tl.where(has_best, (top_packed & 0xFFFF).to(tl.int32), -1)
    else:
        topk_ids = tl.full((TOPK_BLOCK,), -1, dtype=tl.int32)
        for slot in range(TOP_K):
            best_packed = tl.max(packed_flat, axis=0)
            has_best = best_packed != 0
            best_ids = tl.where(has_best, (best_packed & 0xFFFF).to(tl.int32), -1)
            topk_ids = tl.where(topk_offsets == slot, best_ids, topk_ids)
            packed_flat = tl.where(has_best & (eid_flat == best_ids), 0, packed_flat)

    unfilled = topk_ids < 0
    safe_ids = tl.maximum(topk_ids, 0)
    safe_flat_ids = (safe_ids // GROUP_SIZE) * BLOCK_G_SIZE + (safe_ids % GROUP_SIZE)
    topk_logits = tl.where(
        unfilled, float("nan"), tl.gather(logits_flat, safe_flat_ids, axis=0)
    )
    if SCORE_FUNC == "sqrtsoftplus" or SCORE_FUNC == "sigmoid":
        topk_weights = tl.where(
            topk_mask & ~unfilled, tl.gather(scores_flat, safe_flat_ids, axis=0), 0.0
        )
        if RENORMALIZE and (TOP_K > 1 or SCORE_FUNC == "sigmoid"):
            topk_weights /= tl.sum(topk_weights, axis=0) + 1e-20
    elif RENORMALIZE:
        filled = topk_mask & ~unfilled
        masked_logits = tl.where(filled, topk_logits, neg_inf)
        max_val = tl.max(masked_logits, axis=0)
        finite_max = (max_val - max_val) == 0.0
        safe_max = tl.where(finite_max, max_val, 0.0)
        shifted = masked_logits - safe_max
        exp_logits = tl.where(filled & finite_max, tl.exp(shifted), 0.0)
        denom = tl.sum(exp_logits, axis=0)
        safe_denom = tl.where(denom > 0.0, denom, 1.0)
        topk_weights = tl.where(denom > 0.0, exp_logits / safe_denom, 0.0)
    else:
        topk_weights = topk_logits
    topk_weights = tl.where(unfilled, 0.0, topk_weights)
    topk_weights *= routed_scaling_factor
    return topk_logits, topk_ids, topk_weights


@triton.jit
def _route_grouped_topk_triton_kernel(
    logits_ptr,
    topk_logits_ptr,
    topk_ids_ptr,
    topk_weights_ptr,
    correction_bias_ptr,
    image_correction_bias_ptr,
    image_mask_ptr,
    logits_row_stride,
    topk_row_stride,
    ids_row_stride,
    weights_row_stride,
    correction_bias_stride,
    image_correction_bias_stride,
    image_mask_stride,
    routed_scaling_factor,
    num_valid_tokens_ptr,
    NUM_GROUPS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_G_SIZE: tl.constexpr,
    TOPK_GROUP: tl.constexpr,
    TOP_K: tl.constexpr,
    TOPK_BLOCK: tl.constexpr,
    RENORMALIZE: tl.constexpr,
    SCORE_FUNC: tl.constexpr,
    HAS_CORRECTION_BIAS: tl.constexpr,
    HAS_IMAGE_BIAS: tl.constexpr,
    HAS_VALID_TOKENS: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    topk_offsets = tl.arange(0, TOPK_BLOCK)
    topk_mask = topk_offsets < TOP_K

    if HAS_VALID_TOKENS:
        if pid >= tl.load(num_valid_tokens_ptr):
            tl.store(
                topk_logits_ptr + pid * topk_row_stride + topk_offsets, 0.0, topk_mask
            )
            tl.store(topk_ids_ptr + pid * ids_row_stride + topk_offsets, -1, topk_mask)
            tl.store(
                topk_weights_ptr + pid * weights_row_stride + topk_offsets,
                0.0,
                topk_mask,
            )
            if USE_PDL:
                tl.extra.cuda.gdc_launch_dependents()
            return

    topk_logits, topk_ids, topk_weights = _route_grouped_topk_values(
        logits_ptr,
        correction_bias_ptr,
        image_correction_bias_ptr,
        image_mask_ptr,
        pid,
        logits_row_stride,
        correction_bias_stride,
        image_correction_bias_stride,
        image_mask_stride,
        routed_scaling_factor,
        NUM_GROUPS,
        GROUP_SIZE,
        BLOCK_G,
        BLOCK_G_SIZE,
        TOPK_GROUP,
        TOP_K,
        TOPK_BLOCK,
        RENORMALIZE,
        SCORE_FUNC,
        HAS_CORRECTION_BIAS,
        HAS_IMAGE_BIAS,
    )

    tl.store(
        topk_logits_ptr + pid * topk_row_stride + topk_offsets,
        topk_logits,
        mask=topk_mask,
    )
    tl.store(
        topk_ids_ptr + pid * ids_row_stride + topk_offsets, topk_ids, mask=topk_mask
    )
    tl.store(
        topk_weights_ptr + pid * weights_row_stride + topk_offsets,
        topk_weights,
        mask=topk_mask,
    )
    if USE_PDL:
        tl.extra.cuda.gdc_launch_dependents()


def _validate_group_options(
    *, num_experts: int, top_k: int, num_groups: int, topk_group: int
) -> None:
    if isinstance(num_groups, bool) or not isinstance(num_groups, int) or num_groups <= 0:
        raise ValueError(f"num_groups must be a positive integer, got {num_groups!r}")
    if isinstance(topk_group, bool) or not isinstance(topk_group, int) or topk_group <= 0:
        raise ValueError(f"topk_group must be a positive integer, got {topk_group!r}")
    if topk_group > num_groups:
        raise ValueError(
            f"topk_group={topk_group} exceeds num_groups={num_groups}"
        )
    if num_groups > 1:
        if num_experts % num_groups != 0:
            raise ValueError(
                f"num_experts={num_experts} must be divisible by num_groups={num_groups}"
            )
        group_size = num_experts // num_groups
        if topk_group * group_size < top_k:
            raise ValueError(
                f"topk_group * (num_experts // num_groups) = {topk_group * group_size} "
                f"must be >= top_k ({top_k})"
            )


def route_grouped_topk_reference(
    router_logits: torch.Tensor,
    *,
    top_k: int,
    num_groups: int = 1,
    topk_group: int = 1,
    renormalize: bool = True,
    score_func: str = "sigmoid",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact CPU/CUDA PyTorch reference for group-limited top-k routing
    (matching ``BailingMoeV3Gate.group_limited_topk`` + ``forward``)."""
    if router_logits.ndim != 2:
        raise ValueError(
            f"expected router_logits with rank 2, got shape {tuple(router_logits.shape)}"
        )
    num_tokens, num_experts = router_logits.shape
    if top_k <= 0 or top_k > num_experts:
        raise ValueError(f"top_k={top_k} must be in [1, {num_experts}]")
    _validate_score_options(
        router_logits,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
    )
    _validate_group_options(
        num_experts=num_experts,
        top_k=top_k,
        num_groups=num_groups,
        topk_group=topk_group,
    )
    logits = router_logits.to(torch.float32)
    if score_func == "sigmoid":
        scores = torch.sigmoid(logits)
    elif score_func == "sqrtsoftplus":
        scores = torch.sqrt(torch.nn.functional.softplus(logits))
    elif correction_bias is not None or (
        image_correction_bias is not None and image_mask is not None
    ):
        scores = torch.softmax(logits, dim=-1)
    else:
        scores = logits

    sel = scores
    if correction_bias is not None:
        sel = sel + correction_bias.to(torch.float32).unsqueeze(0)
    if image_correction_bias is not None and image_mask is not None:
        img_sel = scores + image_correction_bias.to(torch.float32).unsqueeze(0)
        sel = torch.where(image_mask.unsqueeze(1), img_sel, sel)

    if num_groups > 1 and topk_group < num_groups:
        group_size = num_experts // num_groups
        grouped = sel.view(num_tokens, num_groups, group_size)
        k_g = min(2, group_size)
        group_scores = grouped.topk(k_g, dim=-1).values.sum(dim=-1)
        group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
        group_mask = torch.zeros_like(group_scores, dtype=torch.bool)
        group_mask.scatter_(1, group_idx, True)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(num_tokens, num_groups, group_size)
            .reshape(num_tokens, num_experts)
        )
        masked_sel = sel.masked_fill(~score_mask, float("-inf"))
    else:
        masked_sel = sel

    topk_ids = torch.topk(masked_sel, k=top_k, dim=-1).indices.to(torch.int32)
    idx64 = topk_ids.to(torch.long)
    topk_logits = torch.gather(logits, dim=1, index=idx64)
    if score_func in ("sigmoid", "sqrtsoftplus"):
        topk_weights = torch.gather(scores, dim=1, index=idx64)
        if renormalize and (top_k > 1 or score_func == "sigmoid"):
            topk_weights = topk_weights / (topk_weights.sum(dim=-1, keepdim=True) + 1e-20)
    elif renormalize:
        topk_weights = torch.softmax(topk_logits, dim=-1)
    else:
        topk_weights = topk_logits
    topk_weights = topk_weights * float(routed_scaling_factor)

    if num_valid_tokens is not None:
        valid_count = int(num_valid_tokens.item())
        if valid_count < num_tokens:
            pad_start = max(valid_count, 0)
            topk_logits[pad_start:] = 0.0
            topk_ids[pad_start:] = -1
            topk_weights[pad_start:] = 0.0

    return topk_logits, topk_ids, topk_weights


def route_topk(
    router_logits: torch.Tensor,
    topk_logits: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    renormalize: bool,
    score_func: str = "softmax",
    correction_bias: torch.Tensor | None = None,
    image_correction_bias: torch.Tensor | None = None,
    image_mask: torch.Tensor | None = None,
    num_valid_tokens: torch.Tensor | None = None,
    routed_scaling_factor: float = 1.0,
    num_groups: int = 1,
    topk_group: int = 1,
    out_cta_counts: torch.Tensor | None = None,
    _launcher=None,
) -> None:
    """Select experts into caller-owned buffers, breaking ties by larger expert ID.

    Correction tensors steer selection but do not alter selected logits. The
    Selected softmax, sigmoid, or sqrt-softplus weights receive the scale last.
    Rows at or beyond the device-side valid-token count receive ID -1 and zero
    logits and weights without reading their input logits. A slot with no
    selectable expert, because every remaining selection score is NaN, receives
    ID -1, a NaN logit and zero weight.
    """
    if router_logits.ndim != 2:
        raise ValueError(
            f"expected router_logits with rank 2, got shape {tuple(router_logits.shape)}"
        )
    if topk_logits.ndim != 2 or topk_ids.ndim != 2 or topk_weights.ndim != 2:
        raise ValueError("top-k outputs must all have rank 2")
    if topk_logits.shape != topk_ids.shape or topk_logits.shape != topk_weights.shape:
        raise ValueError(
            "top-k outputs must share a shape, got "
            f"{tuple(topk_logits.shape)}, {tuple(topk_ids.shape)}, {tuple(topk_weights.shape)}"
        )
    if router_logits.shape[0] != topk_logits.shape[0]:
        raise ValueError(
            f"router_logits batch mismatch: expected {router_logits.shape[0]}, got {topk_logits.shape[0]}"
        )
    if topk_ids.dtype != torch.int32:
        raise ValueError(f"expected topk_ids dtype int32, got {topk_ids.dtype}")
    if topk_logits.dtype != torch.float32:
        raise ValueError(f"expected topk_logits dtype float32, got {topk_logits.dtype}")
    if topk_weights.dtype != torch.float32:
        raise ValueError(
            f"expected topk_weights dtype float32, got {topk_weights.dtype}"
        )
    if not router_logits.is_cuda:
        raise ValueError("route_topk requires CUDA tensors")
    if num_valid_tokens is not None and (
        num_valid_tokens.shape != (1,)
        or num_valid_tokens.dtype != torch.int32
        or num_valid_tokens.device != router_logits.device
    ):
        raise ValueError("num_valid_tokens must be int32 [1] on the logits device")
    for tensor in (topk_logits, topk_ids, topk_weights):
        if tensor.device != router_logits.device:
            raise ValueError("top-k outputs must be on the router_logits device")
    _validate_score_options(
        router_logits,
        score_func=score_func,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
    )
    if router_logits.shape[1] > 1024:
        raise ValueError(
            f"route_topk currently supports up to 1024 experts, got {router_logits.shape[1]}"
        )
    if router_logits.stride(-1) != 1:
        raise ValueError("router_logits must be contiguous in the expert dimension")
    if (
        topk_logits.stride(-1) != 1
        or topk_ids.stride(-1) != 1
        or topk_weights.stride(-1) != 1
    ):
        raise ValueError("top-k outputs must be contiguous in the top-k dimension")
    num_tokens, num_experts = router_logits.shape
    top_k = topk_logits.shape[1]
    if top_k <= 0:
        raise ValueError("top_k must be positive")
    if top_k > num_experts:
        raise ValueError(f"top_k={top_k} exceeds num_experts={num_experts}")
    _validate_group_options(
        num_experts=num_experts,
        top_k=top_k,
        num_groups=num_groups,
        topk_group=topk_group,
    )
    if num_tokens == 0:
        return
    use_grouped = num_groups > 1 and topk_group < num_groups
    block_e = triton.next_power_of_2(num_experts)
    topk_block = triton.next_power_of_2(top_k)
    sm_version = get_sm_version(router_logits.device)
    use_pdl = sm_version >= 120
    if use_grouped:
        if out_cta_counts is not None:
            raise ValueError(
                "out_cta_counts is not supported with group-limited routing"
            )
        group_size = num_experts // num_groups
        block_g = triton.next_power_of_2(num_groups)
        block_g_size = triton.next_power_of_2(group_size)
        grouped_args = (
            router_logits,
            topk_logits,
            topk_ids,
            topk_weights,
            correction_bias,
            image_correction_bias,
            image_mask,
            router_logits.stride(0),
            topk_logits.stride(0),
            topk_ids.stride(0),
            topk_weights.stride(0),
            correction_bias.stride(0) if correction_bias is not None else 0,
            image_correction_bias.stride(0) if image_correction_bias is not None else 0,
            image_mask.stride(0) if image_mask is not None else 0,
            float(routed_scaling_factor),
            num_valid_tokens,
        )
        if _launcher is not None:
            _launcher[(num_tokens, 1, 1)](
                *grouped_args,
                num_groups,
                group_size,
                block_g,
                block_g_size,
                topk_group,
                top_k,
                topk_block,
                renormalize,
                score_func,
                correction_bias is not None,
                image_correction_bias is not None and image_mask is not None,
                num_valid_tokens is not None,
                use_pdl,
            )
            return
        _route_grouped_topk_triton_kernel[(num_tokens,)](
            *grouped_args,
            NUM_GROUPS=num_groups,
            GROUP_SIZE=group_size,
            BLOCK_G=block_g,
            BLOCK_G_SIZE=block_g_size,
            TOPK_GROUP=topk_group,
            TOP_K=top_k,
            TOPK_BLOCK=topk_block,
            RENORMALIZE=renormalize,
            SCORE_FUNC=score_func,
            HAS_CORRECTION_BIAS=correction_bias is not None,
            HAS_IMAGE_BIAS=(
                image_correction_bias is not None and image_mask is not None
            ),
            HAS_VALID_TOKENS=num_valid_tokens is not None,
            USE_PDL=use_pdl,
            num_warps=route_topk_num_warps(
                block_g * block_g_size, num_tokens, sm_version=sm_version
            ),
        )
        return
    args = (
        router_logits,
        topk_logits,
        topk_ids,
        topk_weights,
        correction_bias,
        image_correction_bias,
        image_mask,
        router_logits.stride(0),
        topk_logits.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        correction_bias.stride(0) if correction_bias is not None else 0,
        image_correction_bias.stride(0) if image_correction_bias is not None else 0,
        image_mask.stride(0) if image_mask is not None else 0,
        float(routed_scaling_factor),
        num_experts,
        num_valid_tokens,
    )
    if out_cta_counts is not None:
        if (
            out_cta_counts.ndim != 2
            or out_cta_counts.dtype != torch.int32
            or not out_cta_counts.is_contiguous()
            or out_cta_counts.shape[1] != num_experts
            or out_cta_counts.shape[0] <= 0
            or out_cta_counts.device != router_logits.device
            or int(out_cta_counts.data_ptr()) % 16 != 0
        ):
            raise ValueError(
                "out_cta_counts must be 16B-aligned contiguous int32 "
                "[hist_grid_x, num_experts] on the logits device"
            )
        if not _can_use_cute_route_topk(
            router_logits,
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            check_min_tokens=False,
        ):
            raise ValueError(
                "out_cta_counts requires CuTeDSL warp-per-token route_topk eligibility "
                "(E=384, top_k=6, aligned bf16/fp32 logits)"
            )
        ordinal = router_logits.device.index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        compiled_hist = (
            _launcher.compiled_hist
            if isinstance(_launcher, _CuteRouteTopKLauncher)
            and (router_logits.dtype == torch.bfloat16) == _launcher.is_bf16
            else None
        )
        if compiled_hist is None:
            is_bf16 = router_logits.dtype == torch.bfloat16
            has_corr = correction_bias is not None
            has_img = image_correction_bias is not None and image_mask is not None
            has_valid = num_valid_tokens is not None
            compiled_hist = _compile_cute_route_topk_hist(
                ordinal,
                is_bf16=is_bf16,
                score_func=score_func,
                renormalize=bool(renormalize),
                has_correction_bias=has_corr,
                has_image_bias=has_img,
                has_valid_tokens=has_valid,
            )
        runtime_args = _cute_route_hist_runtime_args(
            router_logits,
            topk_logits,
            topk_ids,
            topk_weights,
            out_cta_counts,
            int(out_cta_counts.shape[0]),
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            num_valid_tokens=num_valid_tokens,
            routed_scaling_factor=float(routed_scaling_factor),
        )
        with torch.cuda.device(ordinal):
            run_compiled(compiled_hist, runtime_args)
        return
    if isinstance(_launcher, _CuteRouteTopKLauncher):
        if (
            router_logits.dtype == torch.bfloat16
        ) == _launcher.is_bf16 and _can_use_cute_route_topk(
            router_logits,
            num_tokens=num_tokens,
            num_experts=num_experts,
            top_k=top_k,
            correction_bias=correction_bias,
            image_correction_bias=image_correction_bias,
            image_mask=image_mask,
            check_min_tokens=False,
        ):
            ordinal = router_logits.device.index
            if ordinal is None:
                ordinal = torch.cuda.current_device()
            runtime_args = _cute_route_runtime_args(
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=float(routed_scaling_factor),
            )
            with torch.cuda.device(ordinal):
                run_compiled(_launcher.compiled, runtime_args)
            return
        _launcher = None
    if _launcher is not None:
        from b12x.moe._shared.kernels.route_topk_sm89 import (
            Sm89RouteTopkLauncher,
            launch_sm89_route_topk,
        )

        if isinstance(_launcher, Sm89RouteTopkLauncher):
            launch_sm89_route_topk(
                _launcher,
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=routed_scaling_factor,
            )
            return
        # Compiled Triton launchers take the full positional source signature.
        _launcher[(num_tokens, 1, 1)](
            *args,
            block_e,
            top_k,
            topk_block,
            renormalize,
            score_func,
            correction_bias is not None,
            image_correction_bias is not None and image_mask is not None,
            num_valid_tokens is not None,
            use_pdl,
        )
        return
    if sm_version == 89:
        from b12x.moe._shared.kernels.route_topk_sm89 import (
            compile_sm89_route_topk,
            launch_sm89_route_topk,
            sm89_route_topk_supported,
            sm89_route_topk_w12c_enabled,
        )

        logits_dtype_name = str(router_logits.dtype).removeprefix("torch.")
        if sm89_route_topk_w12c_enabled() and sm89_route_topk_supported(
            num_experts=num_experts,
            top_k=top_k,
            logits_dtype=logits_dtype_name,
            score_func=score_func,
            num_tokens=num_tokens,
        ):
            ordinal = (
                router_logits.device.index
                if router_logits.device.index is not None
                else torch.cuda.current_device()
            )
            sm89_launcher = compile_sm89_route_topk(
                ordinal=ordinal,
                num_tokens=num_tokens,
                num_experts=num_experts,
                top_k=top_k,
                logits_dtype=logits_dtype_name,
                score_func=score_func,
                renormalize=renormalize,
                has_correction_bias=correction_bias is not None,
                has_image_bias=(
                    image_correction_bias is not None and image_mask is not None
                ),
                has_valid_tokens=num_valid_tokens is not None,
            )
            launch_sm89_route_topk(
                sm89_launcher,
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=routed_scaling_factor,
            )
            return
    elif sm_version >= 120 and _can_use_cute_route_topk(
        router_logits,
        num_tokens=num_tokens,
        num_experts=num_experts,
        top_k=top_k,
        correction_bias=correction_bias,
        image_correction_bias=image_correction_bias,
        image_mask=image_mask,
    ):
        ordinal = router_logits.device.index
        if ordinal is None:
            ordinal = torch.cuda.current_device()
        is_bf16 = router_logits.dtype == torch.bfloat16
        has_corr = correction_bias is not None
        has_img = image_correction_bias is not None and image_mask is not None
        has_valid = num_valid_tokens is not None
        key = _cute_route_compile_key(
            is_bf16=is_bf16,
            score_func=score_func,
            renormalize=bool(renormalize),
            has_correction_bias=has_corr,
            has_image_bias=has_img,
            has_valid_tokens=has_valid,
        )
        cache_key = (int(ordinal), key)
        if cache_key in _CUTE_ROUTE_TOPK_CACHE or not kernel_resolution_frozen():
            compiled = _compile_cute_route_topk(
                ordinal,
                is_bf16=is_bf16,
                score_func=score_func,
                renormalize=bool(renormalize),
                has_correction_bias=has_corr,
                has_image_bias=has_img,
                has_valid_tokens=has_valid,
            )
            runtime_args = _cute_route_runtime_args(
                router_logits,
                topk_logits,
                topk_ids,
                topk_weights,
                correction_bias=correction_bias,
                image_correction_bias=image_correction_bias,
                image_mask=image_mask,
                num_valid_tokens=num_valid_tokens,
                routed_scaling_factor=float(routed_scaling_factor),
            )
            with torch.cuda.device(ordinal):
                run_compiled(compiled, runtime_args)
            return
    _route_topk_kernel[(num_tokens,)](
        *args,
        BLOCK_E=block_e,
        TOP_K=top_k,
        TOPK_BLOCK=topk_block,
        RENORMALIZE=renormalize,
        SCORE_FUNC=score_func,
        HAS_CORRECTION_BIAS=correction_bias is not None,
        HAS_IMAGE_BIAS=image_correction_bias is not None and image_mask is not None,
        HAS_VALID_TOKENS=num_valid_tokens is not None,
        USE_PDL=use_pdl,
        num_warps=route_topk_num_warps(block_e, num_tokens, sm_version=sm_version),
    )


def route_topk_num_warps(
    block_e: int, num_tokens: int, *, sm_version: int | None = None
) -> int:
    """Choose Triton `num_warps` for `_route_topk_kernel`.

    Uses 4 warps when `block_e <= 512` (8 warps above 512), except on SM89
    batches with `num_tokens > 256` and `block_e <= 512`, where 1 warp avoids
    shared-memory synchronization barriers across the top-k loop.
    Env ``B12X_ROUTE_TOPK_NUM_WARPS`` accepts ``auto`` or an explicit
    integer in ``{1, 2, 4, 8}`` for A/B benchmarking.
    """
    import os

    raw = os.environ.get("B12X_ROUTE_TOPK_NUM_WARPS", "").strip().lower()
    if raw in ("", "auto"):
        if block_e > 512:
            return 8
        if sm_version == 89 and num_tokens > 256:
            return 1
        return 4
    val = int(raw)
    if val not in (1, 2, 4, 8):
        raise ValueError(
            f"B12X_ROUTE_TOPK_NUM_WARPS must be 'auto' or in (1, 2, 4, 8), got {raw!r}"
        )
    return val


def _validate_score_options(
    router_logits: torch.Tensor,
    *,
    score_func: str,
    correction_bias: torch.Tensor | None,
    image_correction_bias: torch.Tensor | None,
    image_mask: torch.Tensor | None,
) -> None:
    if score_func not in ("softmax", "sqrtsoftplus", "sigmoid"):
        raise ValueError(f"unsupported router score_func: {score_func!r}")
    for name, bias in (
        ("correction_bias", correction_bias),
        ("image_correction_bias", image_correction_bias),
    ):
        if bias is not None:
            if bias.ndim != 1 or bias.shape[0] != router_logits.shape[1]:
                raise ValueError(f"{name} must have shape (num_experts,)")
            if bias.dtype != torch.float32 or bias.device != router_logits.device:
                raise ValueError(f"{name} must be FP32 on the router_logits device")
    if image_mask is not None:
        if image_mask.ndim != 1 or image_mask.shape[0] != router_logits.shape[0]:
            raise ValueError("image_mask must have shape (num_tokens,)")
        if image_mask.dtype != torch.bool or image_mask.device != router_logits.device:
            raise ValueError("image_mask must be bool on the router_logits device")
