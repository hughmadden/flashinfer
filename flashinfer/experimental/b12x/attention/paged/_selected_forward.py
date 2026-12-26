"""Selected-position specialization of the CuTe paged-forward engine.

The engine supports direct BF16 output for large QSA prefills and FP32 split
partials for latency-sensitive small launches. Cache strides specialize the
compiled callable so both entries consume zero-copy per-layer views from an
interleaved BLHNC allocation without carrying layout arithmetic as runtime
state. Every page-scaled cache offset is widened to Int64 before multiplication.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from threading import RLock

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.utils import LayoutEnum

from b12x.attention._shared.contiguous import layout_utils
from b12x.attention._shared.contiguous.forward import (
    warp_mma_gemm,
)
from b12x.attention._shared.contiguous.softmax import Softmax
from b12x.attention._shared.cute import ops as cute_ops
from b12x.attention._shared.cute.ops import fmax
from b12x.attention._shared.nvfp4 import (
    _cvt_e2m1x2_to_bf16x2_sm120,
    _extract_e4m3_broadcast,
)
from b12x._lib.compiler import KernelCompileSpec
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.compiler import run_compiled
from b12x._lib.compile_plan import (
    compile_only_launches_enabled,
    program_keys,
    record_program,
)
from b12x._lib.intrinsics.packed import (
    bfloat2_mul,
    broadcast_f32_to_bfloat2,
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
)
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u8,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)
from b12x._lib.intrinsics.math import rcp_approx_ftz
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.program_cache import register_program_cache
from b12x._lib.sm80_pipeline import target_arch_major_minor, target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pointers import make_ptr

from b12x._lib.intrinsics.atomics import st_shared_u32 as _fp8_st_shared_u32
from b12x._lib.intrinsics.conversion import (
    cvt_f32x4_to_e4m3x4 as _fp8_cvt_f32x4_to_e4m3x4,
)
from b12x._lib.intrinsics.memory import (
    ldmatrix_m8n8x2_b16 as _fp8_ldmatrix_x2,
    ldmatrix_m8n8x4_b16 as _fp8_ldmatrix_x4,
)
from b12x._lib.intrinsics.mma import (
    mma_m16n8k32_f32_e4m3 as _fp8_mma_m16n8k32,
    mxfp8_mma_m16n8k32_f32_e4m3 as _mxfp8_mma_m16n8k32,
)
from b12x._lib.intrinsics.packed import bfloat2_to_float2_scaled as _fp8_bf2_to_f2
from b12x._lib.intrinsics.fp8 import load_b_fp8_perm
from b12x._lib.intrinsics.conversion import cvt_f32_to_e4m3
from b12x._lib.intrinsics.memory import st_shared_u8

from ._controls import FP8_DIRECT_KV_WARPS, use_selected_forward_fp8
from ._selected_forward_config import (
    HEAD_DIM as _HEAD_DIM,
    MAX_SPLITS as _NUM_SPLITS,
    MIN_SELECTION_WIDTH as _MIN_SELECTION_WIDTH,
    SELECTION_WIDTH as _SELECTION_WIDTH,
    is_page_token_head_layout as _is_page_token_head_layout,
)


_THREADS = 128
_WARPS = _THREADS // 32
_LOG2_E = 1.4426950408889634
_LOCK = RLock()
_KERNEL_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
_MERGE_CACHE: dict[tuple[object, ...], Callable[..., None]] = {}
_MERGE_WARMED: dict[tuple[object, ...], Callable[..., None]] = {}
register_program_cache(_KERNEL_CACHE, mirrors=(_WARMED,), lock=_LOCK)
register_program_cache(_MERGE_CACHE, mirrors=(_MERGE_WARMED,), lock=_LOCK)


def _add(left: Float32, right: Float32) -> Float32:
    return left + right


@dsl_user_op
def _exp2_approx(value: Float32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _output_gate_stride(gate: torch.Tensor | None, output: torch.Tensor) -> int:
    if gate is None:
        return -1
    if (
        gate.ndim != 2
        or gate.shape[0] < output.shape[0]
        or gate.shape[1] != output.shape[1]
        or gate.dtype != torch.bfloat16
        or gate.device != output.device
        or gate.stride(1) != 1
        or gate.stride(0) < gate.shape[1]
    ):
        raise ValueError(
            "output_gate must be BF16 [rows, q_heads] with unit head stride on the output device"
        )
    return int(gate.stride(0))


@cute.jit
def _gated_output(
    value: Float32,
    gate: cute.Pointer,
    row: Int64,
    head: Int64,
    gate_stride: cutlass.Constexpr[int],
) -> BFloat16:
    # Preserve BF16 attention and sigmoid rounding before the gated product.
    rounded = BFloat16(value)
    if const_expr(gate_stride >= 0):
        logit = Float32(gate[row * Int64(gate_stride) + head])
        scale = BFloat16(
            Float32(1.0) / (Float32(1.0) + cute.math.exp(-logit, fastmath=True))
        )
        rounded = BFloat16(Float32(rounded) * Float32(scale))
    return rounded


@dsl_user_op
def _pointer_as_int64(pointer, offset, *, loc=None, ip=None) -> Int64:
    element_pointer = pointer + offset
    return Int64(llvm.ptrtoint(T.i64(), element_pointer.llvm_ptr, loc=loc, ip=ip))


@dsl_user_op
def _ld_global_nc_f32(base_ptr: Int64, *, loc=None, ip=None) -> Float32:
    """Load one float32 via read-only cache with side effects to prevent speculative hoisting."""
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(base_ptr).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _cp_async_load_128b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global.L2::128B [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_load_4b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """4-byte cp.async using PTX src-size (0 or 4) instead of the predicate form in _lib/intrinsics/memory.py."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_load_8b_zfill(
    smem_addr: Int32,
    gmem_addr: Int64,
    src_bytes: Int32,
    *,
    loc=None,
    ip=None,
) -> None:
    """8-byte cp.async using PTX src-size (0 or 8) for paired block-128 scale loads with zero-fill."""
    llvm.inline_asm(
        None,
        [
            Int32(smem_addr).ir_value(loc=loc, ip=ip),
            Int64(gmem_addr).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 8, $2;",
        "r,l,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


_FP8_KV_STRIDE = 272
_FP8_K_STRIDE = 256
_FP8_Q_STRIDE = 256


@dsl_user_op
def _fp8_f32_to_u32(val: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.bitcast(T.i32(), Float32(val).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


@dsl_user_op
def _fp8_u32_to_f32(val: Uint32, *, loc=None, ip=None) -> Float32:
    return Float32(
        llvm.bitcast(T.f32(), Uint32(val).ir_value(loc=loc, ip=ip), loc=loc, ip=ip)
    )


class _FP8SelectedPositionPagedForwardKernel:
    """Full-FP8/MXFP8 Tensor Core (m16n8k32.e4m3 + 2-stage K cp.async + perm V) direct QSA prefill kernel."""

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        page_size: int,
        key_strides: tuple[int, int, int],
        value_strides: tuple[int, int, int],
        selection_width: int = _SELECTION_WIDTH,
        head_dim: int = _HEAD_DIM,
        gate_stride: int = -1,
        return_lse: bool = False,
        kv_is_fp8_block128: bool = False,
        key_scale_strides: tuple[int, int, int] | None = None,
        value_scale_strides: tuple[int, int, int] | None = None,
    ) -> None:
        self.q_heads = int(q_heads)
        self.kv_heads = int(kv_heads)
        self.heads_per_kv = self.q_heads // self.kv_heads
        self.head_dim = int(head_dim)
        self.page_size = int(page_size)
        self.key_page_stride, self.key_token_stride, self.key_head_stride = map(
            int, key_strides
        )
        self.value_page_stride, self.value_token_stride, self.value_head_stride = map(
            int, value_strides
        )
        self.shared_cache_strides = tuple(map(int, key_strides)) == tuple(
            map(int, value_strides)
        )
        if page_size <= 0 or selection_width <= 0:
            raise ValueError(
                "FP8 selected forward requires positive page size and selection width"
            )
        self.kv_is_fp8_block128 = bool(kv_is_fp8_block128)
        if self.kv_is_fp8_block128:
            if self.head_dim != 256:
                raise ValueError(
                    "FP8 block-128 selected forward requires head_dim == 256"
                )
            if key_scale_strides is None or value_scale_strides is None:
                raise ValueError(
                    "FP8 block-128 selected forward requires key_scale_strides and value_scale_strides"
                )
            (
                self.key_scale_page_stride,
                self.key_scale_token_stride,
                self.key_scale_head_stride,
            ) = map(int, key_scale_strides)
            (
                self.value_scale_page_stride,
                self.value_scale_token_stride,
                self.value_scale_head_stride,
            ) = map(int, value_scale_strides)
            self.shared_scale_strides = tuple(map(int, key_scale_strides)) == tuple(
                map(int, value_scale_strides)
            )
            self.key_scale_from_key_base = (
                self.key_page_stride == self.key_scale_page_stride * 128
                and self.key_token_stride == self.key_scale_token_stride * 128
                and self.key_head_stride == self.key_scale_head_stride * 128
            )
            self.value_scale_from_value_base = (
                self.value_page_stride == self.value_scale_page_stride * 128
                and self.value_token_stride == self.value_scale_token_stride * 128
                and self.value_head_stride == self.value_scale_head_stride * 128
            )
            self.key_scale_vec2 = (
                (self.key_scale_page_stride % 2 == 0)
                and (self.key_scale_token_stride % 2 == 0)
                and (self.key_scale_head_stride % 2 == 0)
            )
            self.value_scale_vec2 = (
                (self.value_scale_page_stride % 2 == 0)
                and (self.value_scale_token_stride % 2 == 0)
                and (self.value_scale_head_stride % 2 == 0)
            )
        else:
            self.key_scale_page_stride = 0
            self.key_scale_token_stride = 0
            self.key_scale_head_stride = 0
            self.value_scale_page_stride = 0
            self.value_scale_token_stride = 0
            self.value_scale_head_stride = 0
            self.shared_scale_strides = True
            self.key_scale_from_key_base = True
            self.value_scale_from_value_base = True
            self.key_scale_vec2 = True
            self.value_scale_vec2 = True
        self.return_lse = bool(return_lse)
        self.selection_width = int(selection_width)
        self.gate_stride = int(gate_stride)

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_scales_or_descale: cute.Pointer,
        v_scales_or_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        continuation: tuple,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            query,
            key_cache,
            value_cache,
            k_scales_or_descale,
            v_scales_or_descale,
            block_table,
            request_ids,
            selected_positions,
            query_positions,
            partial_lse,
            output,
            output_gate,
            num_cache_pages,
            table_batch,
            table_width,
            softmax_scale,
        ).launch(grid=(rows, self.kv_heads, 1), block=(128, 1, 1), stream=stream)

    @cute.jit
    def _resolve_bases(
        self,
        tile: Int32,
        stage: Int32,
        row: Int32,
        kv_head: Int32,
        request_id: Int64,
        request_valid,
        query_position: Int64,
        block_table: cute.Pointer,
        selected_positions: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
        value_scale_bases: cute.Tensor,
        num_cache_pages: Int64,
        table_width: Int64,
        thread: Int32,
    ) -> None:
        if thread < Int32(32):
            sel_col = tile * Int32(32) + thread
            valid = request_valid & (sel_col < Int32(self.selection_width))
            logical_pos = Int64(-1)
            if valid:
                logical_pos = selected_positions[
                    row.to(Int64) * Int64(self.selection_width) + sel_col.to(Int64)
                ].to(Int64)
                valid = (logical_pos >= Int64(0)) & (logical_pos <= query_position)
            phys_page = Int64(-1)
            page_off = Int64(0)
            if valid:
                log_page = logical_pos // Int64(self.page_size)
                valid = log_page < table_width
                if valid:
                    phys_page = block_table[request_id * table_width + log_page].to(
                        Int64
                    )
                    valid = (phys_page >= Int64(0)) & (phys_page < num_cache_pages)
                    page_off = logical_pos % Int64(self.page_size)
            kb = Int64(-1)
            vb = Int64(-1)
            ksb = Int64(-1)
            vsb = Int64(-1)
            if valid:
                kb = (
                    phys_page * Int64(self.key_page_stride)
                    + page_off * Int64(self.key_token_stride)
                    + kv_head.to(Int64) * Int64(self.key_head_stride)
                )
                if const_expr(self.shared_cache_strides):
                    vb = kb
                else:
                    vb = (
                        phys_page * Int64(self.value_page_stride)
                        + page_off * Int64(self.value_token_stride)
                        + kv_head.to(Int64) * Int64(self.value_head_stride)
                    )
                if const_expr(
                    self.kv_is_fp8_block128 and not self.key_scale_from_key_base
                ):
                    ksb = (
                        phys_page * Int64(self.key_scale_page_stride)
                        + page_off * Int64(self.key_scale_token_stride)
                        + kv_head.to(Int64) * Int64(self.key_scale_head_stride)
                    )
                if const_expr(
                    self.kv_is_fp8_block128
                    and not self.shared_scale_strides
                    and not self.value_scale_from_value_base
                ):
                    vsb = (
                        phys_page * Int64(self.value_scale_page_stride)
                        + page_off * Int64(self.value_scale_token_stride)
                        + kv_head.to(Int64) * Int64(self.value_scale_head_stride)
                    )
            key_bases[stage * Int32(32) + thread] = kb
            if const_expr(not self.shared_cache_strides):
                value_bases[stage * Int32(32) + thread] = vb
            if const_expr(self.kv_is_fp8_block128 and not self.key_scale_from_key_base):
                key_scale_bases[stage * Int32(32) + thread] = ksb
            if const_expr(
                self.kv_is_fp8_block128
                and not self.shared_scale_strides
                and not self.value_scale_from_value_base
            ):
                value_scale_bases[stage * Int32(32) + thread] = vsb

    @cute.jit
    def _resolve_key_scale_base(
        self,
        stage: Int32,
        tok: Int32,
        key_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
    ):
        if const_expr(self.key_scale_from_key_base):
            kb = Int64(key_bases[stage * Int32(32) + tok])
            s_ok = kb >= Int64(0)
            ksb = kb >> Int64(7)
        else:
            ksb = Int64(key_scale_bases[stage * Int32(32) + tok])
            s_ok = ksb >= Int64(0)
        return s_ok, ksb

    @cute.jit
    def _resolve_value_scale_base(
        self,
        stage: Int32,
        tok: Int32,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
        value_scale_bases: cute.Tensor,
    ):
        if const_expr(self.shared_scale_strides):
            s_ok, vsb = self._resolve_key_scale_base(
                stage, tok, key_bases, key_scale_bases
            )
        elif const_expr(self.value_scale_from_value_base):
            vb = (
                Int64(key_bases[stage * Int32(32) + tok])
                if const_expr(self.shared_cache_strides)
                else Int64(value_bases[stage * Int32(32) + tok])
            )
            s_ok = vb >= Int64(0)
            vsb = vb >> Int64(7)
        else:
            vsb = Int64(value_scale_bases[stage * Int32(32) + tok])
            s_ok = vsb >= Int64(0)
        return s_ok, vsb

    @cute.jit
    def _issue_k(
        self,
        stage: Int32,
        key_cache: cute.Pointer,
        key_scales: cute.Pointer,
        value_scales: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
        value_scale_bases: cute.Tensor,
        k_smem_base: Int32,
        s_k_scales: cute.Tensor,
        s_v_scales: cute.Tensor,
        thread: Int32,
    ) -> None:
        k_stage_off = stage * Int32(32 * _FP8_K_STRIDE)
        for vi in cutlass.range_constexpr(4):
            lin = thread + Int32(vi * 128)
            tok = lin >> Int32(4)
            dim_byte = (lin & Int32(15)) << Int32(4)
            swz_byte = dim_byte ^ ((tok & Int32(7)) << Int32(4))
            kb = Int64(key_bases[stage * Int32(32) + tok])
            ok = kb >= Int64(0)
            safe_kb = Int64(cutlass.select_(ok, kb, Int64(0)))
            _cp_async_load_128b_zfill(
                k_smem_base + k_stage_off + tok * Int32(_FP8_K_STRIDE) + swz_byte,
                _pointer_as_int64(key_cache, safe_kb + dim_byte.to(Int64)),
                cutlass.select_(ok, Int32(16), Int32(0)),
            )
        if const_expr(self.kv_is_fp8_block128):
            # Single-buffered scales: safe without double buffering because the previous tile's
            # scale reads finish before the barrier preceding _issue_k(nxt_stage).
            if const_expr(self.key_scale_vec2 and self.value_scale_vec2):
                # Warp 0 stages 32 x 8B key scale pairs; warp 1 stages 32 x 8B value scale pairs.
                # Fall back to two 4B copies if a sliced view is only 4B-aligned.
                if thread < Int32(32):
                    s_ok, ksb = self._resolve_key_scale_base(
                        stage, thread, key_bases, key_scale_bases
                    )
                    safe_ksb = Int64(cutlass.select_(s_ok, ksb, Int64(0)))
                    g_k = _pointer_as_int64(key_scales, safe_ksb)
                    s_k = shared_ptr_to_u32(s_k_scales.iterator) + thread * Int32(8)
                    if (_pointer_as_int64(key_scales, Int64(0)) & Int64(7)) == Int64(0):
                        _cp_async_load_8b_zfill(
                            s_k, g_k, cutlass.select_(s_ok, Int32(8), Int32(0))
                        )
                    else:
                        n4 = cutlass.select_(s_ok, Int32(4), Int32(0))
                        _cp_async_load_4b_zfill(s_k, g_k, n4)
                        _cp_async_load_4b_zfill(s_k + Int32(4), g_k + Int64(4), n4)
                elif thread < Int32(64):
                    s_tok = thread - Int32(32)
                    s_ok, vsb = self._resolve_value_scale_base(
                        stage,
                        s_tok,
                        key_bases,
                        value_bases,
                        key_scale_bases,
                        value_scale_bases,
                    )
                    safe_vsb = Int64(cutlass.select_(s_ok, vsb, Int64(0)))
                    g_v = _pointer_as_int64(value_scales, safe_vsb)
                    s_v = shared_ptr_to_u32(s_v_scales.iterator) + s_tok * Int32(8)
                    if (_pointer_as_int64(value_scales, Int64(0)) & Int64(7)) == Int64(
                        0
                    ):
                        _cp_async_load_8b_zfill(
                            s_v, g_v, cutlass.select_(s_ok, Int32(8), Int32(0))
                        )
                    else:
                        n4 = cutlass.select_(s_ok, Int32(4), Int32(0))
                        _cp_async_load_4b_zfill(s_v, g_v, n4)
                        _cp_async_load_4b_zfill(s_v + Int32(4), g_v + Int64(4), n4)
            else:
                if thread < Int32(64):
                    s_tok = thread >> Int32(1)
                    s_blk = thread & Int32(1)
                    s_ok, ksb = self._resolve_key_scale_base(
                        stage, s_tok, key_bases, key_scale_bases
                    )
                    safe_ksb = Int64(cutlass.select_(s_ok, ksb, Int64(0)))
                    _cp_async_load_4b_zfill(
                        shared_ptr_to_u32(s_k_scales.iterator) + thread * Int32(4),
                        _pointer_as_int64(key_scales, safe_ksb + s_blk.to(Int64)),
                        cutlass.select_(s_ok, Int32(4), Int32(0)),
                    )
                else:
                    v_lin = thread - Int32(64)
                    s_tok = v_lin >> Int32(1)
                    s_blk = v_lin & Int32(1)
                    s_ok, vsb = self._resolve_value_scale_base(
                        stage,
                        s_tok,
                        key_bases,
                        value_bases,
                        key_scale_bases,
                        value_scale_bases,
                    )
                    safe_vsb = Int64(cutlass.select_(s_ok, vsb, Int64(0)))
                    _cp_async_load_4b_zfill(
                        shared_ptr_to_u32(s_v_scales.iterator) + v_lin * Int32(4),
                        _pointer_as_int64(value_scales, safe_vsb + s_blk.to(Int64)),
                        cutlass.select_(s_ok, Int32(4), Int32(0)),
                    )

    @cute.jit
    def _issue_v(
        self,
        stage: Int32,
        value_cache: cute.Pointer,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        v_smem_base: Int32,
        thread: Int32,
    ) -> None:
        for vi in cutlass.range_constexpr(4):
            lin = thread + Int32(vi * 128)
            tok = lin >> Int32(4)
            dim_byte = (lin & Int32(15)) << Int32(4)
            vb = (
                Int64(key_bases[stage * Int32(32) + tok])
                if const_expr(self.shared_cache_strides)
                else Int64(value_bases[stage * Int32(32) + tok])
            )
            ok = vb >= Int64(0)
            safe_vb = Int64(cutlass.select_(ok, vb, Int64(0)))
            _cp_async_load_128b_zfill(
                v_smem_base + tok * Int32(_FP8_KV_STRIDE) + dim_byte,
                _pointer_as_int64(value_cache, safe_vb + dim_byte.to(Int64)),
                cutlass.select_(ok, Int32(16), Int32(0)),
            )

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_scales_or_descale: cute.Pointer,
        v_scales_or_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
    ) -> None:
        row, kv_head, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        warp = thread >> Int32(5)
        lane = thread & Int32(31)
        gid = lane >> Int32(2)
        tid = lane & Int32(3)

        allocator = cutlass.utils.SmemAllocator()
        q_fp8 = allocator.allocate_tensor(
            Uint8, cute.make_layout((16 * _FP8_Q_STRIDE,)), byte_alignment=128
        )
        q_scale = allocator.allocate_tensor(
            Uint8, cute.make_layout((16 * 8,)), byte_alignment=16
        )
        k_fp8 = allocator.allocate_tensor(
            Uint8, cute.make_layout((2 * 32 * _FP8_K_STRIDE,)), byte_alignment=128
        )
        v_fp8 = allocator.allocate_tensor(
            Uint8, cute.make_layout((32 * _FP8_KV_STRIDE,)), byte_alignment=128
        )
        p_fp8 = allocator.allocate_tensor(
            Uint8,
            cute.make_layout(((2 if self.kv_is_fp8_block128 else 1) * 16 * 32,)),
            byte_alignment=128,
        )
        key_bases = allocator.allocate_tensor(
            Int64, cute.make_layout((2 * 32,)), byte_alignment=16
        )
        value_bases = allocator.allocate_tensor(
            Int64,
            cute.make_layout((1 if self.shared_cache_strides else 2 * 32,)),
            byte_alignment=16,
        )
        key_scale_bases = allocator.allocate_tensor(
            Int64,
            cute.make_layout(
                (
                    2 * 32
                    if (self.kv_is_fp8_block128 and not self.key_scale_from_key_base)
                    else 1,
                )
            ),
            byte_alignment=16,
        )
        value_scale_bases = allocator.allocate_tensor(
            Int64,
            cute.make_layout(
                (
                    2 * 32
                    if (
                        self.kv_is_fp8_block128
                        and not self.shared_scale_strides
                        and not self.value_scale_from_value_base
                    )
                    else 1,
                )
            ),
            byte_alignment=16,
        )
        s_k_scales = allocator.allocate_tensor(
            Float32,
            cute.make_layout((32 * 2 if self.kv_is_fp8_block128 else 1,)),
            byte_alignment=16,
        )
        s_v_scales = allocator.allocate_tensor(
            Float32,
            cute.make_layout((32 * 2 if self.kv_is_fp8_block128 else 1,)),
            byte_alignment=16,
        )
        s_row_max = allocator.allocate_tensor(
            Float32, cute.make_layout((4 * 16,)), byte_alignment=16
        )
        s_v_max = allocator.allocate_tensor(
            Float32,
            cute.make_layout((2 if self.kv_is_fp8_block128 else 1,)),
            byte_alignment=16,
        )
        s_any_valid = allocator.allocate_tensor(
            Int32, cute.make_layout((2,)), byte_alignment=16
        )

        q_smem_base = shared_ptr_to_u32(q_fp8.iterator)
        k_smem_base = shared_ptr_to_u32(k_fp8.iterator)
        v_smem_base = shared_ptr_to_u32(v_fp8.iterator)
        p_smem_base = shared_ptr_to_u32(p_fp8.iterator)

        request_id = request_ids[row.to(Int64)].to(Int64)
        request_valid = (request_id >= Int64(0)) & (request_id < table_batch)
        query_position = Int64(0)
        if request_valid:
            query_position = query_positions[row.to(Int64)].to(Int64)

        qh = thread >> Int32(3)
        qblk = thread & Int32(7)
        q_vals = cute.make_rmem_tensor((32,), Float32)
        amax = Float32(0.0)
        if request_valid & (qh < Int32(self.heads_per_kv)):
            q_head_abs = kv_head * Int32(self.heads_per_kv) + qh
            q_elem_base = (
                row.to(Int64) * Int64(self.q_heads) + q_head_abs.to(Int64)
            ) * Int64(self.head_dim) + (qblk * Int32(32)).to(Int64)
            q_gaddr = _pointer_as_int64(query, q_elem_base)
            if (q_gaddr & Int64(15)) == Int64(0):
                for v in cutlass.range_constexpr(4):
                    w0, w1, w2, w3 = ld_global_nc_v4_u32(q_gaddr + Int64(v * 16))
                    f0, f1 = _fp8_bf2_to_f2(w0, Float32(1.0))
                    f2, f3 = _fp8_bf2_to_f2(w1, Float32(1.0))
                    f4, f5 = _fp8_bf2_to_f2(w2, Float32(1.0))
                    f6, f7 = _fp8_bf2_to_f2(w3, Float32(1.0))
                    q_vals[v * 8 + 0] = f0
                    q_vals[v * 8 + 1] = f1
                    q_vals[v * 8 + 2] = f2
                    q_vals[v * 8 + 3] = f3
                    q_vals[v * 8 + 4] = f4
                    q_vals[v * 8 + 5] = f5
                    q_vals[v * 8 + 6] = f6
                    q_vals[v * 8 + 7] = f7
                    for kk in cutlass.range_constexpr(8):
                        val = q_vals[v * 8 + kk]
                        av = cutlass.select_(val >= Float32(0.0), val, -val)
                        amax = cutlass.select_(av > amax, av, amax)
            else:
                for kk in cutlass.range_constexpr(32):
                    val = Float32(query[q_elem_base + Int64(kk)])
                    q_vals[kk] = val
                    av = cutlass.select_(val >= Float32(0.0), val, -val)
                    amax = cutlass.select_(av > amax, av, amax)
        else:
            for kk in cutlass.range_constexpr(32):
                q_vals[kk] = Float32(0.0)

        raw_scale = amax * Float32(1.0 / 448.0)
        sfa_byte = Uint32(127)
        inv_sfa = Float32(1.0)
        if raw_scale > Float32(1e-30):
            bits = _fp8_f32_to_u32(raw_scale)
            exp_u = (bits >> Uint32(23)) & Uint32(0xFF)
            mant = bits & Uint32(0x7FFFFF)
            sb = Uint32(
                exp_u + Uint32(cutlass.select_(mant != Uint32(0), Uint32(1), Uint32(0)))
            )
            sb = Uint32(cutlass.select_(sb > Uint32(254), Uint32(254), sb))
            sb = Uint32(cutlass.select_(sb < Uint32(1), Uint32(1), sb))
            sfa_byte = sb
            inv_sfa = _fp8_u32_to_f32((Uint32(254) - sb) << Uint32(23))
        q_scale[qh * Int32(8) + qblk] = Uint8(sfa_byte)
        q_row_base = q_smem_base + qh * Int32(_FP8_Q_STRIDE)
        q_swz = (qh & Int32(7)) << Int32(4)
        q_dst0 = q_row_base + ((qblk * Int32(32)) ^ q_swz)
        q_dst1 = q_row_base + ((qblk * Int32(32) + Int32(16)) ^ q_swz)
        for p in cutlass.range_constexpr(4):
            packed4 = _fp8_cvt_f32x4_to_e4m3x4(
                q_vals[p * 4 + 0] * inv_sfa,
                q_vals[p * 4 + 1] * inv_sfa,
                q_vals[p * 4 + 2] * inv_sfa,
                q_vals[p * 4 + 3] * inv_sfa,
            )
            _fp8_st_shared_u32(q_dst0 + Int32(p * 4), packed4)
        for p in cutlass.range_constexpr(4):
            packed4 = _fp8_cvt_f32x4_to_e4m3x4(
                q_vals[(p + 4) * 4 + 0] * inv_sfa,
                q_vals[(p + 4) * 4 + 1] * inv_sfa,
                q_vals[(p + 4) * 4 + 2] * inv_sfa,
                q_vals[(p + 4) * 4 + 3] * inv_sfa,
            )
            _fp8_st_shared_u32(q_dst1 + Int32(p * 4), packed4)

        v_scale_val = Float32(1.0)
        if const_expr(self.kv_is_fp8_block128):
            scale_log2 = softmax_scale * Float32(_LOG2_E)
        else:
            k_scale_val = Float32(k_scales_or_descale[0])
            v_scale_val = Float32(v_scales_or_descale[0])
            scale_log2 = softmax_scale * k_scale_val * Float32(_LOG2_E)
        neg_inf = Float32(-float("inf"))

        out_acc = cute.make_rmem_tensor((8, 4), Float32)
        out_acc.fill(0.0)
        row_m0 = neg_inf
        row_m1 = neg_inf
        row_l0 = Float32(0.0)
        row_l1 = Float32(0.0)

        a_row = (lane & Int32(7)) + ((lane >> Int32(3)) & Int32(1)) * Int32(8)
        a_col = (lane >> Int32(4)) * Int32(16)
        a_swz = (lane & Int32(7)) << Int32(4)
        b_row = lane & Int32(7)
        b_col = ((lane >> Int32(3)) & Int32(1)) * Int32(16)
        b_swz = b_row << Int32(4)
        sfa_head = gid + (lane & Int32(1)) * Int32(8)
        h0_ok = gid < Int32(self.heads_per_kv)
        h1_ok = (gid + Int32(8)) < Int32(self.heads_per_kv)

        total_tiles = (self.selection_width + 31) // 32
        col0 = warp * Int32(8) + tid * Int32(2)
        col1 = col0 + Int32(1)
        c0_lo = col0 & Int32(15)
        c0_hi = col0 & Int32(16)
        pcol0_perm = c0_hi + ((c0_lo & Int32(3)) << Int32(2)) + (c0_lo >> Int32(2))
        c1_lo = col1 & Int32(15)
        c1_hi = col1 & Int32(16)
        pcol1_perm = c1_hi + ((c1_lo & Int32(3)) << Int32(2)) + (c1_lo >> Int32(2))

        self._resolve_bases(
            Int32(0),
            Int32(0),
            row,
            kv_head,
            request_id,
            request_valid,
            query_position,
            block_table,
            selected_positions,
            key_bases,
            value_bases,
            key_scale_bases,
            value_scale_bases,
            num_cache_pages,
            table_width,
            thread,
        )
        if thread < Int32(32):
            m_any = cute.arch.vote_ballot_sync(Int64(key_bases[thread]) >= Int64(0))
            if thread == Int32(0):
                s_any_valid[0] = cutlass.select_(m_any != Uint32(0), Int32(1), Int32(0))
        cute.arch.sync_threads()
        if Int32(s_any_valid[0]) != Int32(0):
            self._issue_k(
                Int32(0),
                key_cache,
                k_scales_or_descale,
                v_scales_or_descale,
                key_bases,
                value_bases,
                key_scale_bases,
                value_scale_bases,
                k_smem_base,
                s_k_scales,
                s_v_scales,
                thread,
            )
        cute.arch.cp_async_commit_group()

        for tile in cutlass.range(total_tiles):
            cur_stage = tile & Int32(1)
            if Int32(s_any_valid[cur_stage]) != Int32(0):
                self._issue_v(
                    cur_stage, value_cache, key_bases, value_bases, v_smem_base, thread
                )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(1)
                cute.arch.sync_threads()

                k_stage_addr = k_smem_base + cur_stage * Int32(32 * _FP8_K_STRIDE)
                kb_off = cur_stage * Int32(32)
                qk0 = Float32(0.0)
                qk1 = Float32(0.0)
                qk2 = Float32(0.0)
                qk3 = Float32(0.0)
                cand_base = warp * Int32(8)
                if const_expr(self.kv_is_fp8_block128):
                    for blk in cutlass.range_constexpr(4):
                        ko = Int32(blk * 32)
                        a0, a1, a2, a3 = _fp8_ldmatrix_x4(
                            q_smem_base
                            + a_row * Int32(_FP8_Q_STRIDE)
                            + ((ko + a_col) ^ a_swz)
                        )
                        sfa = Uint32(q_scale[sfa_head * Int32(8) + Int32(blk)])
                        b0, b1 = _fp8_ldmatrix_x2(
                            k_stage_addr
                            + (cand_base + b_row) * Int32(_FP8_K_STRIDE)
                            + ((ko + b_col) ^ b_swz)
                        )
                        qk0, qk1, qk2, qk3 = _mxfp8_mma_m16n8k32(
                            qk0,
                            qk1,
                            qk2,
                            qk3,
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            sfa,
                            Uint32(0x7F),
                        )
                    ks0_0 = Float32(s_k_scales[col0 * Int32(2) + Int32(0)])
                    ks1_0 = Float32(s_k_scales[col1 * Int32(2) + Int32(0)])
                    qk0 = qk0 * ks0_0
                    qk1 = qk1 * ks1_0
                    qk2 = qk2 * ks0_0
                    qk3 = qk3 * ks1_0
                    qk0_hi = Float32(0.0)
                    qk1_hi = Float32(0.0)
                    qk2_hi = Float32(0.0)
                    qk3_hi = Float32(0.0)
                    for blk in cutlass.range_constexpr(4, 8):
                        ko = Int32(blk * 32)
                        a0, a1, a2, a3 = _fp8_ldmatrix_x4(
                            q_smem_base
                            + a_row * Int32(_FP8_Q_STRIDE)
                            + ((ko + a_col) ^ a_swz)
                        )
                        sfa = Uint32(q_scale[sfa_head * Int32(8) + Int32(blk)])
                        b0, b1 = _fp8_ldmatrix_x2(
                            k_stage_addr
                            + (cand_base + b_row) * Int32(_FP8_K_STRIDE)
                            + ((ko + b_col) ^ b_swz)
                        )
                        qk0_hi, qk1_hi, qk2_hi, qk3_hi = _mxfp8_mma_m16n8k32(
                            qk0_hi,
                            qk1_hi,
                            qk2_hi,
                            qk3_hi,
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            sfa,
                            Uint32(0x7F),
                        )
                    ks0_1 = Float32(s_k_scales[col0 * Int32(2) + Int32(1)])
                    ks1_1 = Float32(s_k_scales[col1 * Int32(2) + Int32(1)])
                    qk0 = qk0 + qk0_hi * ks0_1
                    qk1 = qk1 + qk1_hi * ks1_1
                    qk2 = qk2 + qk2_hi * ks0_1
                    qk3 = qk3 + qk3_hi * ks1_1
                else:
                    for blk in cutlass.range_constexpr(8):
                        ko = Int32(blk * 32)
                        a0, a1, a2, a3 = _fp8_ldmatrix_x4(
                            q_smem_base
                            + a_row * Int32(_FP8_Q_STRIDE)
                            + ((ko + a_col) ^ a_swz)
                        )
                        sfa = Uint32(q_scale[sfa_head * Int32(8) + Int32(blk)])
                        b0, b1 = _fp8_ldmatrix_x2(
                            k_stage_addr
                            + (cand_base + b_row) * Int32(_FP8_K_STRIDE)
                            + ((ko + b_col) ^ b_swz)
                        )
                        qk0, qk1, qk2, qk3 = _mxfp8_mma_m16n8k32(
                            qk0,
                            qk1,
                            qk2,
                            qk3,
                            a0,
                            a1,
                            a2,
                            a3,
                            b0,
                            b1,
                            sfa,
                            Uint32(0x7F),
                        )

                v0 = Int64(key_bases[kb_off + col0]) >= Int64(0)
                v1 = Int64(key_bases[kb_off + col1]) >= Int64(0)
                s0 = cutlass.select_(h0_ok & v0, qk0, neg_inf)
                s1 = cutlass.select_(h0_ok & v1, qk1, neg_inf)
                s2 = cutlass.select_(h1_ok & v0, qk2, neg_inf)
                s3 = cutlass.select_(h1_ok & v1, qk3, neg_inf)

                lm0 = cutlass.max(s0, s1)
                lm1 = cutlass.max(s2, s3)
                lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=2))
                lm0 = cutlass.max(lm0, cute.arch.shuffle_sync_bfly(lm0, offset=1))
                lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=2))
                lm1 = cutlass.max(lm1, cute.arch.shuffle_sync_bfly(lm1, offset=1))
                if tid == Int32(0):
                    s_row_max[warp * Int32(16) + gid] = lm0
                    s_row_max[warp * Int32(16) + gid + Int32(8)] = lm1
                if const_expr(self.kv_is_fp8_block128):
                    # Warps 0 and 1 compute per-half tile max |v_scale| across the 32 tokens in
                    # parallel and pre-scale s_v_scales into [-448, 448], sharing the s_row_max barrier.
                    if warp < Int32(2):
                        vs_val = Float32(s_v_scales[lane * Int32(2) + warp])
                        vm = cutlass.select_(vs_val >= Float32(0.0), vs_val, -vs_val)
                        vm = cutlass.max(vm, cute.arch.shuffle_sync_bfly(vm, offset=16))
                        vm = cutlass.max(vm, cute.arch.shuffle_sync_bfly(vm, offset=8))
                        vm = cutlass.max(vm, cute.arch.shuffle_sync_bfly(vm, offset=4))
                        vm = cutlass.max(vm, cute.arch.shuffle_sync_bfly(vm, offset=2))
                        vm = cutlass.max(vm, cute.arch.shuffle_sync_bfly(vm, offset=1))
                        vm_ok = vm > Float32(1e-35)
                        # Approximate reciprocal may overshoot 448.0 by ~1 ULP on the max-scale
                        # token and relies on cvt.rn.satfinite.e4m3x2.f32 to clamp; sharing one
                        # s_v_max across 32 tokens quantizes |v_scale| << vm toward E4M3 subnormals.
                        iv = cutlass.select_(
                            vm_ok,
                            Float32(448.0)
                            * rcp_approx_ftz(cutlass.select_(vm_ok, vm, Float32(1.0))),
                            Float32(0.0),
                        )
                        s_v_scales[lane * Int32(2) + warp] = vs_val * iv
                        if lane == Int32(0):
                            s_v_max[warp] = vm * Float32(1.0 / 448.0)
                cute.arch.sync_threads()

                tm0 = cutlass.max(
                    cutlass.max(
                        Float32(s_row_max[gid]), Float32(s_row_max[Int32(16) + gid])
                    ),
                    cutlass.max(
                        Float32(s_row_max[Int32(32) + gid]),
                        Float32(s_row_max[Int32(48) + gid]),
                    ),
                )
                tm1 = cutlass.max(
                    cutlass.max(
                        Float32(s_row_max[Int32(8) + gid]),
                        Float32(s_row_max[Int32(24) + gid]),
                    ),
                    cutlass.max(
                        Float32(s_row_max[Int32(40) + gid]),
                        Float32(s_row_max[Int32(56) + gid]),
                    ),
                )
                mnew0 = cutlass.max(row_m0, tm0)
                mnew1 = cutlass.max(row_m1, tm1)
                os0 = cutlass.select_(
                    mnew0 == neg_inf,
                    Float32(1.0),
                    cutlass.select_(
                        row_m0 == neg_inf,
                        Float32(0.0),
                        _exp2_approx((row_m0 - mnew0) * scale_log2),
                    ),
                )
                os1 = cutlass.select_(
                    mnew1 == neg_inf,
                    Float32(1.0),
                    cutlass.select_(
                        row_m1 == neg_inf,
                        Float32(0.0),
                        _exp2_approx((row_m1 - mnew1) * scale_log2),
                    ),
                )
                p_peak0 = cutlass.select_(
                    tm0 == neg_inf,
                    Float32(0.0),
                    _exp2_approx((tm0 - mnew0) * scale_log2),
                )
                p_peak1 = cutlass.select_(
                    tm1 == neg_inf,
                    Float32(0.0),
                    _exp2_approx((tm1 - mnew1) * scale_log2),
                )
                row_m0 = mnew0
                row_m1 = mnew1

                e0 = cutlass.select_(
                    s0 == neg_inf, Float32(0.0), _exp2_approx((s0 - tm0) * scale_log2)
                )
                e1 = cutlass.select_(
                    s1 == neg_inf, Float32(0.0), _exp2_approx((s1 - tm0) * scale_log2)
                )
                e2 = cutlass.select_(
                    s2 == neg_inf, Float32(0.0), _exp2_approx((s2 - tm1) * scale_log2)
                )
                e3 = cutlass.select_(
                    s3 == neg_inf, Float32(0.0), _exp2_approx((s3 - tm1) * scale_log2)
                )
                row_l0 = row_l0 * os0 + (e0 + e1) * p_peak0
                row_l1 = row_l1 * os1 + (e2 + e3) * p_peak1

                if const_expr(self.kv_is_fp8_block128):
                    # Multiply softmax weights by pre-normalized per-token value scales (in [-448, 448]).
                    v_half = warp >> Int32(1)
                    v_unscale = Float32(s_v_max[v_half])
                    p_unscale0 = p_peak0 * v_unscale
                    p_unscale1 = p_peak1 * v_unscale

                    ns0 = Float32(s_v_scales[col0 * Int32(2) + Int32(0)])
                    ns1 = Float32(s_v_scales[col1 * Int32(2) + Int32(0)])
                    st_shared_u8(
                        p_smem_base + gid * Int32(32) + pcol0_perm,
                        Uint8(cvt_f32_to_e4m3(e0 * ns0)),
                    )
                    st_shared_u8(
                        p_smem_base + gid * Int32(32) + pcol1_perm,
                        Uint8(cvt_f32_to_e4m3(e1 * ns1)),
                    )
                    # Rows 8..15 of p_fp8 stay unused when heads_per_kv <= 8; PV MMA rows are
                    # independent and h1_ok guards all row 8..15 output stores.
                    if const_expr(self.heads_per_kv > 8):
                        st_shared_u8(
                            p_smem_base + (gid + Int32(8)) * Int32(32) + pcol0_perm,
                            Uint8(cvt_f32_to_e4m3(e2 * ns0)),
                        )
                        st_shared_u8(
                            p_smem_base + (gid + Int32(8)) * Int32(32) + pcol1_perm,
                            Uint8(cvt_f32_to_e4m3(e3 * ns1)),
                        )

                    ns0 = Float32(s_v_scales[col0 * Int32(2) + Int32(1)])
                    ns1 = Float32(s_v_scales[col1 * Int32(2) + Int32(1)])
                    p_smem_b1 = p_smem_base + Int32(16 * 32)
                    st_shared_u8(
                        p_smem_b1 + gid * Int32(32) + pcol0_perm,
                        Uint8(cvt_f32_to_e4m3(e0 * ns0)),
                    )
                    st_shared_u8(
                        p_smem_b1 + gid * Int32(32) + pcol1_perm,
                        Uint8(cvt_f32_to_e4m3(e1 * ns1)),
                    )
                    if const_expr(self.heads_per_kv > 8):
                        st_shared_u8(
                            p_smem_b1 + (gid + Int32(8)) * Int32(32) + pcol0_perm,
                            Uint8(cvt_f32_to_e4m3(e2 * ns0)),
                        )
                        st_shared_u8(
                            p_smem_b1 + (gid + Int32(8)) * Int32(32) + pcol1_perm,
                            Uint8(cvt_f32_to_e4m3(e3 * ns1)),
                        )
                else:
                    p_unscale0 = p_peak0 * Float32(1.0 / 448.0)
                    p_unscale1 = p_peak1 * Float32(1.0 / 448.0)
                    st_shared_u8(
                        p_smem_base + gid * Int32(32) + pcol0_perm,
                        Uint8(cvt_f32_to_e4m3(e0 * Float32(448.0))),
                    )
                    st_shared_u8(
                        p_smem_base + gid * Int32(32) + pcol1_perm,
                        Uint8(cvt_f32_to_e4m3(e1 * Float32(448.0))),
                    )
                    st_shared_u8(
                        p_smem_base + (gid + Int32(8)) * Int32(32) + pcol0_perm,
                        Uint8(cvt_f32_to_e4m3(e2 * Float32(448.0))),
                    )
                    st_shared_u8(
                        p_smem_base + (gid + Int32(8)) * Int32(32) + pcol1_perm,
                        Uint8(cvt_f32_to_e4m3(e3 * Float32(448.0))),
                    )

                cute.arch.cp_async_wait_group(0)
                if tile + Int32(1) < Int32(total_tiles):
                    nxt_stage = cur_stage ^ Int32(1)
                    self._resolve_bases(
                        tile + Int32(1),
                        nxt_stage,
                        row,
                        kv_head,
                        request_id,
                        request_valid,
                        query_position,
                        block_table,
                        selected_positions,
                        key_bases,
                        value_bases,
                        key_scale_bases,
                        value_scale_bases,
                        num_cache_pages,
                        table_width,
                        thread,
                    )
                    if thread < Int32(32):
                        m_any = cute.arch.vote_ballot_sync(
                            Int64(key_bases[nxt_stage * Int32(32) + thread]) >= Int64(0)
                        )
                        if thread == Int32(0):
                            s_any_valid[nxt_stage] = cutlass.select_(
                                m_any != Uint32(0), Int32(1), Int32(0)
                            )
                cute.arch.sync_threads()

                if tile + Int32(1) < Int32(total_tiles):
                    nxt_stage = cur_stage ^ Int32(1)
                    if Int32(s_any_valid[nxt_stage]) != Int32(0):
                        self._issue_k(
                            nxt_stage,
                            key_cache,
                            k_scales_or_descale,
                            v_scales_or_descale,
                            key_bases,
                            value_bases,
                            key_scale_bases,
                            value_scale_bases,
                            k_smem_base,
                            s_k_scales,
                            s_v_scales,
                            thread,
                        )
                    cute.arch.cp_async_commit_group()

                if const_expr(self.kv_is_fp8_block128):
                    # Warps 0-1 accumulate dims 0..127 (half 0); warps 2-3 accumulate dims 128..255 (half 1).
                    pa0, pa1, pa2, pa3 = _fp8_ldmatrix_x4(
                        p_smem_base
                        + (warp >> Int32(1)) * Int32(16 * 32)
                        + a_row * Int32(32)
                        + a_col
                    )
                else:
                    pa0, pa1, pa2, pa3 = _fp8_ldmatrix_x4(
                        p_smem_base + a_row * Int32(32) + a_col
                    )
                for nt in cutlass.range_constexpr(8):
                    dim_base = warp * Int32(64) + Int32(nt * 8)
                    vb0, vb1 = load_b_fp8_perm(
                        v_smem_base,
                        Int32(0),
                        dim_base,
                        lane,
                        kv_smem_stride=_FP8_KV_STRIDE,
                    )
                    d0, d1, d2, d3 = _fp8_mma_m16n8k32(
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        Float32(0.0),
                        pa0,
                        pa1,
                        pa2,
                        pa3,
                        vb0,
                        vb1,
                    )
                    out_acc[nt, 0] = out_acc[nt, 0] * os0 + d0 * p_unscale0
                    out_acc[nt, 1] = out_acc[nt, 1] * os0 + d1 * p_unscale0
                    out_acc[nt, 2] = out_acc[nt, 2] * os1 + d2 * p_unscale1
                    out_acc[nt, 3] = out_acc[nt, 3] * os1 + d3 * p_unscale1
                cute.arch.sync_threads()
            else:
                cute.arch.cp_async_wait_group(0)
                if tile + Int32(1) < Int32(total_tiles):
                    nxt_stage = cur_stage ^ Int32(1)
                    self._resolve_bases(
                        tile + Int32(1),
                        nxt_stage,
                        row,
                        kv_head,
                        request_id,
                        request_valid,
                        query_position,
                        block_table,
                        selected_positions,
                        key_bases,
                        value_bases,
                        key_scale_bases,
                        value_scale_bases,
                        num_cache_pages,
                        table_width,
                        thread,
                    )
                    if thread < Int32(32):
                        m_any = cute.arch.vote_ballot_sync(
                            Int64(key_bases[nxt_stage * Int32(32) + thread]) >= Int64(0)
                        )
                        if thread == Int32(0):
                            s_any_valid[nxt_stage] = cutlass.select_(
                                m_any != Uint32(0), Int32(1), Int32(0)
                            )
                    cute.arch.sync_threads()
                    if Int32(s_any_valid[nxt_stage]) != Int32(0):
                        self._issue_k(
                            nxt_stage,
                            key_cache,
                            k_scales_or_descale,
                            v_scales_or_descale,
                            key_bases,
                            value_bases,
                            key_scale_bases,
                            value_scale_bases,
                            k_smem_base,
                            s_k_scales,
                            s_v_scales,
                            thread,
                        )
                    cute.arch.cp_async_commit_group()

        row_l0 = row_l0 + cute.arch.shuffle_sync_bfly(row_l0, offset=2)
        row_l0 = row_l0 + cute.arch.shuffle_sync_bfly(row_l0, offset=1)
        row_l1 = row_l1 + cute.arch.shuffle_sync_bfly(row_l1, offset=2)
        row_l1 = row_l1 + cute.arch.shuffle_sync_bfly(row_l1, offset=1)
        # Reuse s_row_max for final denominator reduction after the tile loop completes.
        cute.arch.sync_threads()
        if tid == Int32(0):
            s_row_max[warp * Int32(16) + gid] = row_l0
            s_row_max[warp * Int32(16) + gid + Int32(8)] = row_l1
        cute.arch.sync_threads()

        tot_l0 = (
            Float32(s_row_max[gid])
            + Float32(s_row_max[Int32(16) + gid])
            + Float32(s_row_max[Int32(32) + gid])
            + Float32(s_row_max[Int32(48) + gid])
        )
        tot_l1 = (
            Float32(s_row_max[gid + Int32(8)])
            + Float32(s_row_max[Int32(24) + gid])
            + Float32(s_row_max[Int32(40) + gid])
            + Float32(s_row_max[Int32(56) + gid])
        )
        inv_l0 = cutlass.select_(
            tot_l0 > Float32(0.0), v_scale_val / tot_l0, Float32(0.0)
        )
        inv_l1 = cutlass.select_(
            tot_l1 > Float32(0.0), v_scale_val / tot_l1, Float32(0.0)
        )

        h0_abs = kv_head * Int32(self.heads_per_kv) + gid
        h1_abs = kv_head * Int32(self.heads_per_kv) + gid + Int32(8)
        row64 = row.to(Int64)
        if const_expr(self.return_lse) and warp == Int32(0) and tid == Int32(0):
            if h0_ok:
                zero0 = (
                    (tot_l0 == Float32(0.0)) | (tot_l0 != tot_l0) | (row_m0 == neg_inf)
                )
                safe0 = Float32(cutlass.select_(zero0, Float32(1.0), tot_l0))
                lse0 = (
                    row_m0 * scale_log2 + cute.math.log2(safe0, fastmath=True)
                ) * Float32(0.6931471805599453)
                partial_lse[row64 * Int64(self.q_heads) + h0_abs.to(Int64)] = Float32(
                    cutlass.select_(zero0, neg_inf, lse0)
                )
            if h1_ok:
                zero1 = (
                    (tot_l1 == Float32(0.0)) | (tot_l1 != tot_l1) | (row_m1 == neg_inf)
                )
                safe1 = Float32(cutlass.select_(zero1, Float32(1.0), tot_l1))
                lse1 = (
                    row_m1 * scale_log2 + cute.math.log2(safe1, fastmath=True)
                ) * Float32(0.6931471805599453)
                partial_lse[row64 * Int64(self.q_heads) + h1_abs.to(Int64)] = Float32(
                    cutlass.select_(zero1, neg_inf, lse1)
                )
        for nt in cutlass.range_constexpr(8):
            c0 = warp * Int32(64) + Int32(nt * 8) + tid * Int32(2)
            c1 = c0 + Int32(1)
            if h0_ok:
                base0 = (row64 * Int64(self.q_heads) + h0_abs.to(Int64)) * Int64(
                    self.head_dim
                )
                output[base0 + c0.to(Int64)] = _gated_output(
                    out_acc[nt, 0] * inv_l0,
                    output_gate,
                    row64,
                    h0_abs.to(Int64),
                    self.gate_stride,
                )
                output[base0 + c1.to(Int64)] = _gated_output(
                    out_acc[nt, 1] * inv_l0,
                    output_gate,
                    row64,
                    h0_abs.to(Int64),
                    self.gate_stride,
                )
            if h1_ok:
                base1 = (row64 * Int64(self.q_heads) + h1_abs.to(Int64)) * Int64(
                    self.head_dim
                )
                output[base1 + c0.to(Int64)] = _gated_output(
                    out_acc[nt, 2] * inv_l1,
                    output_gate,
                    row64,
                    h1_abs.to(Int64),
                    self.gate_stride,
                )
                output[base1 + c1.to(Int64)] = _gated_output(
                    out_acc[nt, 3] * inv_l1,
                    output_gate,
                    row64,
                    h1_abs.to(Int64),
                    self.gate_stride,
                )


class _SelectedPositionPagedForwardKernel:
    """Paged-forward entry over caller-selected logical K/V positions."""

    def __init__(
        self,
        *,
        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        direct_output: bool,
        return_lse: bool,
        kv_warps: int,
        page_size: int,
        key_strides: tuple[int, int, int],
        value_strides: tuple[int, int, int],
        selection_width: int = _SELECTION_WIDTH,
        head_dim: int = _HEAD_DIM,
        selection_groups: int = 1,
        first_position: int = -1,
        gate_stride: int = -1,
        kv_is_nvfp4: bool = False,
        kv_is_fp8_block128: bool = False,
        key_scale_strides: tuple[int, int, int] | None = None,
        value_scale_strides: tuple[int, int, int] | None = None,
    ) -> None:
        self.q_heads = int(q_heads)
        self.head_dim = int(head_dim)
        self.gate_stride = int(gate_stride)
        if self.head_dim not in (192, 256):
            raise ValueError("selected-position attention requires head_dim 192 or 256")
        self.selection_groups = int(selection_groups)
        if self.selection_groups not in (1, int(kv_heads)):
            raise ValueError("selection groups must be one or the number of KV heads")
        self.first_position = int(first_position)
        self.circular = self.first_position >= 0
        self.selection_width = int(selection_width)
        if self.selection_width < _MIN_SELECTION_WIDTH and not self.circular:
            raise ValueError("selected-position capacity must cover the QSA selection")
        self.kv_heads = int(kv_heads)
        self.heads_per_kv = self.q_heads // self.kv_heads
        self.kv_is_fp8 = bool(kv_is_fp8)
        self.kv_is_nvfp4 = bool(kv_is_nvfp4)
        self.kv_is_fp8_block128 = bool(kv_is_fp8_block128)
        self.kv_has_block_scales = self.kv_is_nvfp4 or self.kv_is_fp8_block128
        if self.kv_is_fp8 and self.kv_is_nvfp4:
            raise ValueError("kv_is_fp8 and kv_is_nvfp4 are mutually exclusive")
        if self.kv_is_fp8_block128 and not self.kv_is_fp8:
            raise ValueError("kv_is_fp8_block128 requires kv_is_fp8")
        if self.kv_is_fp8_block128 and self.head_dim % 128 != 0:
            raise ValueError("kv_is_fp8_block128 requires head_dim divisible by 128")
        if self.kv_has_block_scales and self.circular:
            raise ValueError(
                "circular window attention does not support block-scaled KV caches"
            )
        if self.kv_has_block_scales:
            if key_scale_strides is None or value_scale_strides is None:
                raise ValueError(
                    "block-scaled selected-position forward requires key_scale_strides and value_scale_strides"
                )
            (
                self.key_scale_page_stride,
                self.key_scale_token_stride,
                self.key_scale_head_stride,
            ) = map(int, key_scale_strides)
            (
                self.value_scale_page_stride,
                self.value_scale_token_stride,
                self.value_scale_head_stride,
            ) = map(int, value_scale_strides)
            self.shared_scale_strides = tuple(map(int, key_scale_strides)) == tuple(
                map(int, value_scale_strides)
            )
        else:
            self.key_scale_page_stride = 0
            self.key_scale_token_stride = 0
            self.key_scale_head_stride = 0
            self.value_scale_page_stride = 0
            self.value_scale_token_stride = 0
            self.value_scale_head_stride = 0
            self.shared_scale_strides = True
        self.direct_output = bool(direct_output)
        self.return_lse = bool(return_lse)
        self.kv_warps = int(kv_warps)
        if self.kv_warps not in (1, 2, 4):
            raise ValueError(
                "selected-position paged forward requires 1, 2, or 4 KV warps"
            )
        self.tile_n = 16 * self.kv_warps
        self.page_size = int(page_size)
        if self.page_size <= 0:
            raise ValueError(
                "selected-position paged forward page_size must be positive"
            )
        self.key_page_stride, self.key_token_stride, self.key_head_stride = map(
            int, key_strides
        )
        (
            self.value_page_stride,
            self.value_token_stride,
            self.value_head_stride,
        ) = map(int, value_strides)
        self.shared_cache_strides = not self.circular and tuple(
            map(int, key_strides)
        ) == tuple(map(int, value_strides))
        self.qk_warps = 1 if self.heads_per_kv <= 16 else 2
        # Parallelize QK^T across all 4 N-warps for FP8/NVFP4 KV at kv_warps >= 2
        # and for BF16 KV at kv_warps == 4 (where aliased K/V SMEM drops tile_n=64
        # below 48 KiB for 2 CTAs/SM). Keep BF16 kv_warps <= 2 on 1 N-warp.
        self.qk_n_warps = (
            4
            if (
                self.kv_warps == 4
                or (self.kv_warps == 2 and (self.kv_is_fp8 or self.kv_is_nvfp4))
            )
            else 1
        )
        # The 4-warp online softmax maps `n_warp = score_coordinates[0, 0][1] // 8`
        # and `is_group_leader = (col % 8) == 0`, relying on the m16n8k16 atom
        # N-stride of 8 across 4 N-warps covering tile_n in {32, 64}.
        if self.qk_n_warps == 4 and self.tile_n not in (32, 64):
            raise ValueError(
                f"4-warp QK^T requires tile_n in (32, 64), got {self.tile_n}"
            )
        self.pv_warps = self.qk_warps * 4
        self.tile_m = self.qk_warps * 16
        self.threads = self.pv_warps * 32
        # Alias K/V SMEM when 4-warp QK^T is active and either tile_n == 64
        # (kv_warps == 4, dropping SMEM below 48 KiB for 2 CTAs/SM across all
        # KV dtypes) or FP8 KV (where batched V loads overlap with softmax).
        # Keep NVFP4 kv_warps == 2 on separate K/V SMEM (already 2 CTAs/SM).
        self.share_kv_smem = self.qk_n_warps > 1 and (
            self.kv_warps == 4 or self.kv_is_fp8
        )

    def _tiled_mma_qk(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, self.qk_n_warps, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )

    def _tiled_mma_pv(self) -> cute.TiledMma:
        return cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (self.qk_warps, 4, 1),
            permutation_mnk=(self.tile_m, _HEAD_DIM, 16),
        )

    @cute.jit
    def _load_fp8_vector_to_bf16_shared(
        self,
        source: cute.Pointer,
        source_base: Int64,
        destination: cute.Tensor,
        token: Int32,
        dimension_base: Int32,
    ) -> None:
        x0 = Uint32(0)
        x1 = Uint32(0)
        x2 = Uint32(0)
        x3 = Uint32(0)
        if source_base >= Int64(0):
            if const_expr(self.circular):
                address = source_base + dimension_base.to(Int64)
            else:
                address = _pointer_as_int64(
                    source, source_base + dimension_base.to(Int64)
                )
            x0, x1, x2, x3 = ld_global_nc_v4_u32(address)
        y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
        y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
        y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
        y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
        destination0 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx((token, dimension_base), destination.layout)
        )
        destination1 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx(
                (token, dimension_base + Int32(8)),
                destination.layout,
            )
        )
        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _issue_fp8_tile_loads(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        scales: cute.Pointer,
        scale_bases: cute.Tensor,
        thread: Int32,
    ):
        vectors_per_row = _HEAD_DIM // 16
        iters = self.tile_n * vectors_per_row // self.threads
        loaded = []
        coords = []
        for vector_iter in cutlass.range_constexpr(iters):
            linear_vector = thread + Int32(vector_iter * self.threads)
            token = linear_vector // Int32(vectors_per_row)
            dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
            src_base = Int64(bases[token])
            if dimension_base >= Int32(self.head_dim):
                src_base = Int64(-1)
            x0 = Uint32(0)
            x1 = Uint32(0)
            x2 = Uint32(0)
            x3 = Uint32(0)
            sf = Float32(0.0)
            if src_base >= Int64(0):
                address = _pointer_as_int64(source, src_base + dimension_base.to(Int64))
                x0, x1, x2, x3 = ld_global_nc_v4_u32(address)
                if const_expr(self.kv_is_fp8_block128):
                    scale_base = Int64(scale_bases[token])
                    scale_address = _pointer_as_int64(
                        scales, scale_base + (dimension_base >> Int32(7)).to(Int64)
                    )
                    sf = _ld_global_nc_f32(scale_address)
            if const_expr(self.kv_is_fp8_block128):
                loaded.append((x0, x1, x2, x3, sf))
            else:
                loaded.append((x0, x1, x2, x3))
            coords.append((token, dimension_base))
        return loaded, coords

    @cute.jit
    def _store_fp8_tile_to_bf16_shared(
        self,
        loaded,
        coords,
        destination: cute.Tensor,
    ) -> None:
        for vector_iter in cutlass.range_constexpr(len(loaded)):
            if const_expr(self.kv_is_fp8_block128):
                x0, x1, x2, x3, sf = loaded[vector_iter]
            else:
                x0, x1, x2, x3 = loaded[vector_iter]
            token, dimension_base = coords[vector_iter]
            y00, y01 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x0)
            y10, y11 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x1)
            y20, y21 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x2)
            y30, y31 = fp8x4_e4m3_to_bfloat2x2_native_sm120(x3)
            if const_expr(self.kv_is_fp8_block128):
                sf_bf2 = broadcast_f32_to_bfloat2(sf)
                y00 = bfloat2_mul(y00, sf_bf2)
                y01 = bfloat2_mul(y01, sf_bf2)
                y10 = bfloat2_mul(y10, sf_bf2)
                y11 = bfloat2_mul(y11, sf_bf2)
                y20 = bfloat2_mul(y20, sf_bf2)
                y21 = bfloat2_mul(y21, sf_bf2)
                y30 = bfloat2_mul(y30, sf_bf2)
                y31 = bfloat2_mul(y31, sf_bf2)
            destination0 = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx((token, dimension_base), destination.layout)
            )
            destination1 = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx(
                    (token, dimension_base + Int32(8)),
                    destination.layout,
                )
            )
            st_shared_v4_u32(destination0, y00, y01, y10, y11)
            st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _load_fp8_tile_to_bf16_shared(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        scales: cute.Pointer,
        scale_bases: cute.Tensor,
        destination: cute.Tensor,
        thread: Int32,
        tile: Int32,
        request_id: Int64,
        query_position: Int64,
        continuation: tuple[object, ...],
    ) -> None:
        if const_expr(not self.circular):
            loaded, coords = self._issue_fp8_tile_loads(
                source, bases, scales, scale_bases, thread
            )
            self._store_fp8_tile_to_bf16_shared(loaded, coords, destination)
        else:
            vectors_per_row = _HEAD_DIM // 16
            iters = self.tile_n * vectors_per_row // self.threads
            for vector_iter in cutlass.range_constexpr(iters):
                linear_vector = thread + Int32(vector_iter * self.threads)
                token = linear_vector // Int32(vectors_per_row)
                dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
                src_base = Int64(bases[token])
                if dimension_base >= Int32(self.head_dim):
                    src_base = Int64(-1)
                candidate = False
                if src_base >= Int64(0):
                    position = (
                        query_position
                        - Int64(self.selection_width - 1)
                        + tile.to(Int64) * Int64(self.tile_n)
                        + token.to(Int64)
                    )
                    candidate = position >= continuation[2][request_id].to(Int64)
                if candidate:
                    for half in cutlass.range_constexpr(2):
                        dimension = dimension_base + Int32(half * 8)
                        address = src_base + dimension.to(Int64) * Int64(2)
                        words = ld_global_nc_v4_u32(address)
                        dest = shared_ptr_to_u32(
                            destination.iterator
                            + cute.crd2idx((token, dimension), destination.layout)
                        )
                        st_shared_v4_u32(dest, *words)
                else:
                    self._load_fp8_vector_to_bf16_shared(
                        source,
                        src_base,
                        destination,
                        token,
                        dimension_base,
                    )

    @cute.jit
    def _issue_bf16_tile_cp_async(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        destination: cute.Tensor,
        thread: Int32,
    ) -> None:
        vectors_per_row = _HEAD_DIM // 8
        for vector_iter in cutlass.range_constexpr(
            self.tile_n * vectors_per_row // self.threads
        ):
            linear_vector = thread + Int32(vector_iter * self.threads)
            token = linear_vector // Int32(vectors_per_row)
            vector = linear_vector % Int32(vectors_per_row)
            dimension_base = vector * Int32(8)
            src_base = Int64(bases[token])
            valid = (src_base >= Int64(0)) & (dimension_base < Int32(self.head_dim))
            safe_base = Int64(cutlass.select_(valid, src_base, Int64(0)))
            dest = shared_ptr_to_u32(
                destination.iterator
                + cute.crd2idx((token, dimension_base), destination.layout)
            )
            if const_expr(self.circular):
                address = safe_base + dimension_base.to(Int64) * Int64(2)
            else:
                address = _pointer_as_int64(
                    source, safe_base + dimension_base.to(Int64)
                )
            _cp_async_load_128b_zfill(
                dest,
                address,
                cutlass.select_(valid, Int32(16), Int32(0)),
            )
        cute.arch.cp_async_commit_group()

    @cute.jit
    def _load_nvfp4_tile_to_bf16_shared(
        self,
        source: cute.Pointer,
        bases: cute.Tensor,
        scales: cute.Pointer,
        scale_bases: cute.Tensor,
        destination: cute.Tensor,
        thread: Int32,
    ) -> None:
        vectors_per_row = _HEAD_DIM // 16
        for vector_iter in cutlass.range_constexpr(
            self.tile_n * vectors_per_row // self.threads
        ):
            linear_vector = thread + Int32(vector_iter * self.threads)
            token = linear_vector // Int32(vectors_per_row)
            dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(16)
            src_base = Int64(bases[token])
            src_scale_base = Int64(scale_bases[token])
            if dimension_base >= Int32(self.head_dim):
                src_base = Int64(-1)
            self._load_nvfp4_vector_to_bf16_shared(
                source,
                src_base,
                scales,
                src_scale_base,
                destination,
                token,
                dimension_base,
            )

    @cute.jit
    def _load_nvfp4_vector_to_bf16_shared(
        self,
        source: cute.Pointer,
        source_base: Int64,
        scale_source: cute.Pointer,
        scale_base: Int64,
        destination: cute.Tensor,
        token: Int32,
        dimension_base: Int32,
    ) -> None:
        w0 = Uint32(0)
        w1 = Uint32(0)
        sf_u32 = Uint32(0)
        if source_base >= Int64(0):
            data_address = _pointer_as_int64(
                source, source_base + (dimension_base // Int32(2)).to(Int64)
            )
            scale_address = _pointer_as_int64(
                scale_source, scale_base + (dimension_base // Int32(16)).to(Int64)
            )
            w0, w1 = ld_global_nc_v2_u32(data_address)
            sf_u32 = ld_global_nc_u8(scale_address).to(Uint32)
        sf_bf16x2 = _extract_e4m3_broadcast(sf_u32, 0, "bf16x2")
        y00 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w0), sf_bf16x2)
        y01 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w0 >> Uint32(8)), sf_bf16x2)
        y10 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w0 >> Uint32(16)), sf_bf16x2)
        y11 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w0 >> Uint32(24)), sf_bf16x2)
        y20 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w1), sf_bf16x2)
        y21 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w1 >> Uint32(8)), sf_bf16x2)
        y30 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w1 >> Uint32(16)), sf_bf16x2)
        y31 = bfloat2_mul(_cvt_e2m1x2_to_bf16x2_sm120(w1 >> Uint32(24)), sf_bf16x2)
        destination0 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx((token, dimension_base), destination.layout)
        )
        destination1 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx(
                (token, dimension_base + Int32(8)),
                destination.layout,
            )
        )
        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    def _shared_layouts(
        self,
    ) -> tuple[
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
        cute.ComposedLayout,
    ]:
        head_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                _HEAD_DIM,
            ),
            BFloat16,
        )
        probability_layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_n,
            ),
            BFloat16,
        )
        query_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_m, _HEAD_DIM),
            order=(0, 1),
        )
        key_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, _HEAD_DIM),
            order=(0, 1),
        )
        value_layout = cute.tile_to_shape(
            head_layout_atom,
            (self.tile_n, _HEAD_DIM),
            order=(0, 1),
        )
        probability_layout = cute.tile_to_shape(
            probability_layout_atom,
            (self.tile_m, self.tile_n),
            order=(0, 1),
        )
        return query_layout, key_layout, value_layout, probability_layout

    @cute.jit
    def __call__(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        continuation: tuple,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        query_layout, key_layout, value_layout, probability_layout = (
            self._shared_layouts()
        )
        tiled_mma_qk = self._tiled_mma_qk()
        tiled_mma_pv = self._tiled_mma_pv()
        launch = self.kernel(
            query,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            block_table,
            request_ids,
            selected_positions,
            query_positions,
            partial_output,
            partial_lse,
            output,
            output_gate,
            continuation,
            num_cache_pages,
            table_batch,
            table_width,
            softmax_scale,
            splits,
            query_layout,
            key_layout,
            value_layout,
            probability_layout,
            tiled_mma_qk,
            tiled_mma_pv,
        )
        if const_expr(target_is_pre_hopper()):
            launch.launch(
                grid=(rows, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                stream=stream,
            )
        else:
            launch.launch(
                grid=(rows, self.kv_heads, splits),
                block=(self.threads, 1, 1),
                cluster=(1, 1, 1),
                stream=stream,
            )

    @cute.jit
    def _mma_selected_tile(
        self,
        tile: Int32,
        row: Int32,
        kv_head: Int32,
        request_id: Int64,
        request_valid,
        query_position: Int64,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        key_scales: cute.Pointer,
        value_scales: cute.Pointer,
        block_table: cute.Pointer,
        selected_positions: cute.Pointer,
        continuation: tuple,
        key_bases: cute.Tensor,
        value_bases: cute.Tensor,
        key_scale_bases: cute.Tensor,
        value_scale_bases: cute.Tensor,
        shared_query: cute.Tensor,
        shared_key: cute.Tensor,
        shared_value: cute.Tensor,
        shared_probability: cute.Tensor,
        shared_row_scale: cute.Tensor,
        shared_qk_scratch: cute.Tensor,
        score_scale: Float32,
        num_cache_pages: Int64,
        table_width: Int64,
        thread: Int32,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
        register_query: cute.Tensor,
        register_key: cute.Tensor,
        register_probability: cute.Tensor,
        register_value: cute.Tensor,
        copy_query: cute.TiledCopy,
        copy_key: cute.TiledCopy,
        copy_probability: cute.TiledCopy,
        copy_value: cute.TiledCopy,
        copy_source_query: cute.Tensor,
        copy_source_key: cute.Tensor,
        copy_source_probability: cute.Tensor,
        copy_source_value: cute.Tensor,
        accumulator_output: cute.Tensor,
        softmax: Softmax,
        is_first: cutlass.Constexpr,
    ) -> None:
        column = thread
        if column < Int32(self.tile_n):
            selected_column = tile * Int32(self.tile_n) + column
            valid = request_valid & (selected_column < Int32(self.selection_width))
            key_base = Int64(-1)
            value_base = Int64(-1)
            if const_expr(self.circular):
                candidate_key, candidate_value, starts, begins, states = continuation
                if valid:
                    logical_position = (
                        query_position
                        - Int64(self.selection_width - 1)
                        + selected_column.to(Int64)
                    )
                    valid = (logical_position >= Int64(self.first_position)) & (
                        query_position >= Int64(self.first_position)
                    )
                    start = starts[request_id].to(Int64)
                    state = states[request_id].to(Int64)
                    valid = valid & (state > Int64(0)) & (state < num_cache_pages)
                    if valid:
                        if logical_position < start:
                            offset = (
                                state * Int64(self.key_page_stride)
                                + (logical_position % Int64(self.page_size))
                                * Int64(self.key_token_stride)
                                + kv_head.to(Int64) * Int64(self.key_head_stride)
                            )
                            key_base = _pointer_as_int64(key_cache, offset)
                            offset = (
                                state * Int64(self.value_page_stride)
                                + (logical_position % Int64(self.page_size))
                                * Int64(self.value_token_stride)
                                + kv_head.to(Int64) * Int64(self.value_head_stride)
                            )
                            value_base = _pointer_as_int64(value_cache, offset)
                        else:
                            token = (
                                begins[request_id].to(Int64) + logical_position - start
                            )
                            offset = (
                                token * Int64(self.kv_heads) + kv_head.to(Int64)
                            ) * Int64(self.head_dim)
                            key_base = _pointer_as_int64(candidate_key, offset)
                            value_base = _pointer_as_int64(candidate_value, offset)
            else:
                logical_position = Int64(-1)
                if valid:
                    selection_row = row.to(Int64) * Int64(self.selection_groups)
                    if const_expr(self.selection_groups > 1):
                        selection_row += kv_head.to(Int64)
                    selected_offset = selection_row * Int64(
                        self.selection_width
                    ) + selected_column.to(Int64)
                    logical_position = selected_positions[selected_offset].to(Int64)
                    valid = (logical_position >= Int64(0)) & (
                        logical_position <= query_position
                    )

                physical_page = Int64(-1)
                page_offset = Int64(0)
                if valid:
                    logical_page = logical_position // Int64(self.page_size)
                    valid = logical_page < table_width
                    if valid:
                        table_offset = request_id * table_width + logical_page
                        physical_page = block_table[table_offset].to(Int64)
                        valid = (physical_page >= Int64(0)) & (
                            physical_page < num_cache_pages
                        )
                        page_offset = logical_position % Int64(self.page_size)

                key_base = Int64(-1)
                value_base = Int64(-1)
                key_scale_base = Int64(-1)
                value_scale_base = Int64(-1)
                if valid:
                    key_base = (
                        physical_page * Int64(self.key_page_stride)
                        + page_offset * Int64(self.key_token_stride)
                        + kv_head.to(Int64) * Int64(self.key_head_stride)
                    )
                    if const_expr(self.shared_cache_strides):
                        value_base = key_base
                    else:
                        value_base = (
                            physical_page * Int64(self.value_page_stride)
                            + page_offset * Int64(self.value_token_stride)
                            + kv_head.to(Int64) * Int64(self.value_head_stride)
                        )
                    if const_expr(self.kv_has_block_scales):
                        key_scale_base = (
                            physical_page * Int64(self.key_scale_page_stride)
                            + page_offset * Int64(self.key_scale_token_stride)
                            + kv_head.to(Int64) * Int64(self.key_scale_head_stride)
                        )
                        if const_expr(self.shared_scale_strides):
                            value_scale_base = key_scale_base
                        else:
                            value_scale_base = (
                                physical_page * Int64(self.value_scale_page_stride)
                                + page_offset * Int64(self.value_scale_token_stride)
                                + kv_head.to(Int64)
                                * Int64(self.value_scale_head_stride)
                            )
                if const_expr(self.kv_has_block_scales):
                    key_scale_bases[column] = key_scale_base
                    if const_expr(not self.shared_scale_strides):
                        value_scale_bases[column] = value_scale_base
            key_bases[column] = key_base
            if const_expr(not self.shared_cache_strides):
                value_bases[column] = value_base
        cute.arch.sync_threads()

        if const_expr(self.kv_is_nvfp4):
            if const_expr(self.share_kv_smem):
                self._load_nvfp4_tile_to_bf16_shared(
                    key_cache,
                    key_bases,
                    key_scales,
                    key_scale_bases,
                    shared_key,
                    thread,
                )
            else:
                vectors_per_row = _HEAD_DIM // 16
                for vector_iter in cutlass.range_constexpr(
                    self.tile_n * vectors_per_row // self.threads
                ):
                    linear_vector = thread + Int32(vector_iter * self.threads)
                    token = linear_vector // Int32(vectors_per_row)
                    dimension_base = (linear_vector % Int32(vectors_per_row)) * Int32(
                        16
                    )
                    key_base = Int64(key_bases[token])
                    value_base = key_base
                    if const_expr(not self.shared_cache_strides):
                        value_base = Int64(value_bases[token])
                    key_scale_base = Int64(key_scale_bases[token])
                    value_scale_base = key_scale_base
                    if const_expr(not self.shared_scale_strides):
                        value_scale_base = Int64(value_scale_bases[token])
                    if dimension_base >= Int32(self.head_dim):
                        key_base = value_base = Int64(-1)
                    self._load_nvfp4_vector_to_bf16_shared(
                        key_cache,
                        key_base,
                        key_scales,
                        key_scale_base,
                        shared_key,
                        token,
                        dimension_base,
                    )
                    self._load_nvfp4_vector_to_bf16_shared(
                        value_cache,
                        value_base,
                        value_scales,
                        value_scale_base,
                        shared_value,
                        token,
                        dimension_base,
                    )
        elif const_expr(not self.kv_is_fp8):
            if const_expr(self.share_kv_smem):
                self._issue_bf16_tile_cp_async(key_cache, key_bases, shared_key, thread)
                cute.arch.cp_async_wait_group(0)
            else:
                vectors_per_row = _HEAD_DIM // 8
                for vector_iter in cutlass.range_constexpr(
                    self.tile_n * vectors_per_row // self.threads
                ):
                    linear_vector = thread + Int32(vector_iter * self.threads)
                    token = linear_vector // Int32(vectors_per_row)
                    vector = linear_vector % Int32(vectors_per_row)
                    dimension_base = vector * Int32(8)
                    key_base = Int64(key_bases[token])
                    value_base = key_base
                    if const_expr(not self.shared_cache_strides):
                        value_base = Int64(value_bases[token])
                    key_valid = (key_base >= Int64(0)) & (
                        dimension_base < Int32(self.head_dim)
                    )
                    value_valid = (value_base >= Int64(0)) & (
                        dimension_base < Int32(self.head_dim)
                    )
                    safe_key_base = Int64(
                        cutlass.select_(key_valid, key_base, Int64(0))
                    )
                    safe_value_base = Int64(
                        cutlass.select_(value_valid, value_base, Int64(0))
                    )
                    key_destination = shared_ptr_to_u32(
                        shared_key.iterator
                        + cute.crd2idx(
                            (token, dimension_base),
                            shared_key.layout,
                        )
                    )
                    value_destination = shared_ptr_to_u32(
                        shared_value.iterator
                        + cute.crd2idx(
                            (token, dimension_base),
                            shared_value.layout,
                        )
                    )
                    key_address = Int64(0)
                    value_address = Int64(0)
                    if const_expr(self.circular):
                        key_address = safe_key_base + dimension_base.to(Int64) * Int64(
                            2
                        )
                        value_address = safe_value_base + dimension_base.to(
                            Int64
                        ) * Int64(2)
                    else:
                        key_address = _pointer_as_int64(
                            key_cache, safe_key_base + dimension_base.to(Int64)
                        )
                        value_address = _pointer_as_int64(
                            value_cache, safe_value_base + dimension_base.to(Int64)
                        )
                    _cp_async_load_128b_zfill(
                        key_destination,
                        key_address,
                        cutlass.select_(key_valid, Int32(16), Int32(0)),
                    )
                    _cp_async_load_128b_zfill(
                        value_destination,
                        value_address,
                        cutlass.select_(value_valid, Int32(16), Int32(0)),
                    )
                cute.arch.cp_async_commit_group()
                cute.arch.cp_async_wait_group(0)
        else:
            self._load_fp8_tile_to_bf16_shared(
                key_cache,
                key_bases,
                key_scales,
                key_scale_bases,
                shared_key,
                thread,
                tile,
                request_id,
                query_position,
                continuation,
            )
            if const_expr(not self.share_kv_smem):
                self._load_fp8_tile_to_bf16_shared(
                    value_cache,
                    key_bases if const_expr(self.shared_cache_strides) else value_bases,
                    value_scales,
                    key_scale_bases
                    if const_expr(self.shared_scale_strides)
                    else value_scale_bases,
                    shared_value,
                    thread,
                    tile,
                    request_id,
                    query_position,
                    continuation,
                )
        cute.arch.sync_threads()

        if const_expr(self.qk_n_warps == 1):
            if thread < Int32(self.qk_warps * 32):
                accumulator_score = cute.make_rmem_tensor(
                    tiled_mma_qk.get_slice(thread).partition_shape_C(
                        (self.tile_m, self.tile_n)
                    ),
                    Float32,
                )
                accumulator_score.fill(0.0)
                warp_mma_gemm(
                    tiled_mma_qk,
                    accumulator_score,
                    register_query,
                    register_key,
                    copy_source_query,
                    copy_source_key,
                    copy_query,
                    copy_key,
                    A_in_regs=not is_first,
                )
                score_mn = layout_utils.reshape_acc_to_mn(accumulator_score)
                score_coordinates = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(thread).partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_n))
                    )
                )
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                        coordinate = score_coordinates[m, n]
                        if (coordinate[0] >= Int32(self.heads_per_kv)) | (
                            Int64(key_bases[coordinate[1]]) < Int64(0)
                        ):
                            score_mn[m, n] = -Float32.inf

                row_scale = softmax.online_softmax(
                    accumulator_score,
                    is_first=is_first,
                    check_inf=True,
                )
                for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                    for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                        coordinate = score_coordinates[m, n]
                        shared_probability[coordinate[0], coordinate[1]] = BFloat16(
                            score_mn[m, n]
                        )
                    if score_coordinates[m, 0][1] == Int32(0):
                        shared_row_scale[score_coordinates[m, 0][0]] = row_scale[m]
        else:
            accumulator_score = cute.make_rmem_tensor(
                tiled_mma_qk.get_slice(thread).partition_shape_C(
                    (self.tile_m, self.tile_n)
                ),
                Float32,
            )
            accumulator_score.fill(0.0)
            warp_mma_gemm(
                tiled_mma_qk,
                accumulator_score,
                register_query,
                register_key,
                copy_source_query,
                copy_source_key,
                copy_query,
                copy_key,
                A_in_regs=not is_first,
            )
            score_mn = layout_utils.reshape_acc_to_mn(accumulator_score)
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                    coordinate = score_coordinates[m, n]
                    if (coordinate[0] >= Int32(self.heads_per_kv)) | (
                        Int64(key_bases[coordinate[1]]) < Int64(0)
                    ):
                        score_mn[m, n] = -Float32.inf

            n_warp = score_coordinates[0, 0][1] // Int32(8)
            is_group_leader = (score_coordinates[0, 0][1] % Int32(8)) == Int32(0)
            arch_major, arch_minor = target_arch_major_minor()
            target_arch = arch_major * 10 + arch_minor
            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                if const_expr(cute.size(score_mn.shape[1]) == 2):
                    if const_expr(is_first):
                        warp_max = fmax(
                            Float32(score_mn[m, 0]), Float32(score_mn[m, 1])
                        )
                    else:
                        if const_expr(target_arch < 100):
                            # SM89 libNVVM lacks the 3-arg nvvm.fmax intrinsic.
                            warp_max = fmax(
                                Float32(softmax.row_max[m]),
                                fmax(
                                    Float32(score_mn[m, 0]),
                                    Float32(score_mn[m, 1]),
                                ),
                            )
                        else:
                            warp_max = fmax(
                                Float32(softmax.row_max[m]),
                                Float32(score_mn[m, 0]),
                                Float32(score_mn[m, 1]),
                            )
                else:
                    acc_row = score_mn[m, None].load()
                    warp_max = cute_ops.fmax_reduce(
                        acc_row,
                        init_val=(
                            softmax.row_max[m] if const_expr(not is_first) else None
                        ),
                        arch=target_arch,
                    )
                warp_max = cute.arch.warp_reduction_max(warp_max, threads_in_group=4)
                if is_group_leader:
                    shared_qk_scratch[n_warp, score_coordinates[m, 0][0]] = warp_max
            cute.arch.sync_threads()

            v_bases_eff = (
                key_bases if const_expr(self.shared_cache_strides) else value_bases
            )
            if const_expr(
                self.share_kv_smem and not self.kv_is_fp8 and not self.kv_is_nvfp4
            ):
                self._issue_bf16_tile_cp_async(
                    value_cache, v_bases_eff, shared_value, thread
                )
            v_fp8_loaded = None
            v_fp8_coords = None
            if const_expr(self.share_kv_smem and self.kv_is_fp8 and not self.circular):
                v_fp8_loaded, v_fp8_coords = self._issue_fp8_tile_loads(
                    value_cache,
                    v_bases_eff,
                    value_scales,
                    key_scale_bases
                    if const_expr(self.shared_scale_strides)
                    else value_scale_bases,
                    thread,
                )

            for m in cutlass.range_constexpr(cute.size(score_mn.shape[0])):
                row_id = score_coordinates[m, 0][0]
                m01 = fmax(
                    Float32(shared_qk_scratch[0, row_id]),
                    Float32(shared_qk_scratch[1, row_id]),
                )
                m23 = fmax(
                    Float32(shared_qk_scratch[2, row_id]),
                    Float32(shared_qk_scratch[3, row_id]),
                )
                row_max_cur = fmax(m01, m23)
                row_max_prev = softmax.row_max[m]
                softmax.row_max[m] = row_max_cur
                row_max_safe = Float32(
                    cutlass.select_(
                        row_max_cur == -Float32.inf, Float32(0.0), row_max_cur
                    )
                )
                row_max_scaled = row_max_safe * score_scale
                acc_row = score_mn[m, None].load()
                acc_row_exp = cute.math.exp2(
                    acc_row * score_scale - row_max_scaled,
                    fastmath=True,
                )
                scale_m = Float32(1.0)
                if const_expr(is_first):
                    softmax.row_sum[m] = cute_ops.fadd_reduce(
                        acc_row_exp, init_val=None, arch=target_arch
                    )
                else:
                    scale_m = cute.math.exp2(
                        (row_max_prev - row_max_safe) * score_scale,
                        fastmath=True,
                    )
                    softmax.row_sum[m] = cute_ops.fadd_reduce(
                        acc_row_exp,
                        init_val=softmax.row_sum[m] * scale_m,
                        arch=target_arch,
                    )
                score_mn[m, None].store(acc_row_exp)
                for n in cutlass.range_constexpr(cute.size(score_mn.shape[1])):
                    coordinate = score_coordinates[m, n]
                    shared_probability[coordinate[0], coordinate[1]] = BFloat16(
                        score_mn[m, n]
                    )
                if score_coordinates[m, 0][1] == Int32(0):
                    shared_row_scale[row_id] = scale_m
            if const_expr(self.share_kv_smem):
                if const_expr(self.kv_is_nvfp4):
                    self._load_nvfp4_tile_to_bf16_shared(
                        value_cache,
                        v_bases_eff,
                        value_scales,
                        key_scale_bases
                        if const_expr(self.shared_scale_strides)
                        else value_scale_bases,
                        shared_value,
                        thread,
                    )
                elif const_expr(self.kv_is_fp8):
                    if const_expr(not self.circular):
                        self._store_fp8_tile_to_bf16_shared(
                            v_fp8_loaded, v_fp8_coords, shared_value
                        )
                    else:
                        self._load_fp8_tile_to_bf16_shared(
                            value_cache,
                            v_bases_eff,
                            value_scales,
                            key_scale_bases
                            if const_expr(self.shared_scale_strides)
                            else value_scale_bases,
                            shared_value,
                            thread,
                            tile,
                            request_id,
                            query_position,
                            continuation,
                        )

        if const_expr(
            self.share_kv_smem and not self.kv_is_fp8 and not self.kv_is_nvfp4
        ):
            cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, _HEAD_DIM))
            )
        )
        if const_expr(not is_first):
            for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
                scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
                output_mn[m, None].store(output_mn[m, None].load() * scale)
        warp_mma_gemm(
            tiled_mma_pv,
            accumulator_output,
            register_probability,
            register_value,
            copy_source_probability,
            copy_source_value,
            copy_probability,
            copy_value,
        )
        cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        query: cute.Pointer,
        key_cache: cute.Pointer,
        value_cache: cute.Pointer,
        k_descale: cute.Pointer,
        v_descale: cute.Pointer,
        block_table: cute.Pointer,
        request_ids: cute.Pointer,
        selected_positions: cute.Pointer,
        query_positions: cute.Pointer,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_gate: cute.Pointer,
        continuation: tuple,
        num_cache_pages: Int64,
        table_batch: Int64,
        table_width: Int64,
        softmax_scale: Float32,
        splits: Int32,
        query_layout: cute.ComposedLayout,
        key_layout: cute.ComposedLayout,
        value_layout: cute.ComposedLayout,
        probability_layout: cute.ComposedLayout,
        tiled_mma_qk: cute.TiledMma,
        tiled_mma_pv: cute.TiledMma,
    ) -> None:
        row_idx, kv_head_idx, split_idx = cute.arch.block_idx()
        thread_idx, _, _ = cute.arch.thread_idx()
        thread = Int32(thread_idx)
        split = Int32(split_idx)
        kv_head = Int32(kv_head_idx)
        row = Int32(row_idx)
        request_id = request_ids[row].to(Int64)
        query_position = query_positions[row].to(Int64)
        request_valid = (request_id >= Int64(0)) & (request_id < table_batch)

        k_scale = Float32(1.0)
        v_scale = Float32(1.0)
        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
            k_scale = Float32(k_descale[0])
            v_scale = Float32(v_descale[0])

        allocator = cutlass.utils.SmemAllocator()
        shared_query = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=query_layout,
            byte_alignment=1024,
        )
        shared_key = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=key_layout,
            byte_alignment=1024,
        )
        shared_value = (
            shared_key
            if const_expr(self.share_kv_smem)
            else allocator.allocate_tensor(
                element_type=BFloat16,
                layout=value_layout,
                byte_alignment=1024,
            )
        )
        shared_probability = allocator.allocate_tensor(
            element_type=BFloat16,
            layout=probability_layout,
            byte_alignment=1024,
        )
        shared_row_scale = allocator.allocate_tensor(
            element_type=Float32,
            layout=cute.make_layout((self.tile_m,), stride=(1,)),
            byte_alignment=16,
        )
        shared_qk_scratch = (
            allocator.allocate_tensor(
                element_type=Float32,
                layout=cute.make_layout(
                    (self.qk_n_warps, self.tile_m), stride=(self.tile_m, 1)
                ),
                byte_alignment=16,
            )
            if const_expr(self.qk_n_warps > 1)
            else shared_row_scale
        )
        key_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.tile_n,), stride=(1,)),
            byte_alignment=16,
        )
        value_bases = allocator.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self.tile_n,), stride=(1,)),
            byte_alignment=16,
        )
        key_scale_bases = (
            allocator.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((self.tile_n,), stride=(1,)),
                byte_alignment=16,
            )
            if const_expr(self.kv_has_block_scales)
            else key_bases
        )
        value_scale_bases = (
            allocator.allocate_tensor(
                element_type=Int64,
                layout=cute.make_layout((self.tile_n,), stride=(1,)),
                byte_alignment=16,
            )
            if const_expr(self.kv_has_block_scales and not self.shared_scale_strides)
            else key_scale_bases
        )

        first_query_head = kv_head * Int32(self.heads_per_kv)
        if (_pointer_as_int64(query, Int64(0)) & Int64(15)) == Int64(0):
            for vector_iter in cutlass.range_constexpr(
                self.tile_m * _HEAD_DIM // (8 * self.threads)
            ):
                vector = thread + Int32(vector_iter * self.threads)
                local_head = vector // Int32(_HEAD_DIM // 8)
                dimension = (vector % Int32(_HEAD_DIM // 8)) * Int32(8)
                valid = (local_head < Int32(self.heads_per_kv)) & (
                    dimension < Int32(self.head_dim)
                )
                query_offset = (
                    row.to(Int64) * Int64(self.q_heads)
                    + (first_query_head + local_head).to(Int64)
                ) * Int64(self.head_dim) + dimension.to(Int64)
                query_offset = cutlass.select_(valid, query_offset, Int64(0))
                destination = shared_ptr_to_u32(
                    shared_query.iterator
                    + cute.crd2idx((local_head, dimension), shared_query.layout)
                )
                _cp_async_load_128b_zfill(
                    destination,
                    _pointer_as_int64(query, query_offset),
                    cutlass.select_(valid, Int32(16), Int32(0)),
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
        else:
            query_element = thread
            while query_element < Int32(self.tile_m * _HEAD_DIM):
                local_head = query_element // Int32(_HEAD_DIM)
                dimension = query_element - local_head * Int32(_HEAD_DIM)
                query_value = Float32(0.0)
                if (local_head < Int32(self.heads_per_kv)) & (
                    dimension < Int32(self.head_dim)
                ):
                    query_head = first_query_head + local_head
                    query_offset = (
                        row.to(Int64) * Int64(self.q_heads) + query_head.to(Int64)
                    ) * Int64(self.head_dim) + dimension.to(Int64)
                    query_value = Float32(query[query_offset])
                shared_query[local_head, dimension] = BFloat16(query_value)
                query_element += Int32(self.threads)
        cute.arch.sync_threads()

        qk_thread = (
            thread
            if const_expr(self.qk_n_warps > 1)
            else thread % Int32(self.qk_warps * 32)
        )
        thread_mma_qk = tiled_mma_qk.get_slice(qk_thread)
        thread_mma_pv = tiled_mma_pv.get_slice(thread)
        register_query = thread_mma_qk.make_fragment_A(
            thread_mma_qk.partition_A(shared_query)
        )
        register_key = thread_mma_qk.make_fragment_B(
            thread_mma_qk.partition_B(shared_key)
        )
        shared_value_transposed = layout_utils.transpose_view(shared_value)
        register_probability = thread_mma_pv.make_fragment_A(
            thread_mma_pv.partition_A(shared_probability)
        )
        register_value = thread_mma_pv.make_fragment_B(
            thread_mma_pv.partition_B(shared_value_transposed)
        )
        copy_atom_query_key = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            BFloat16,
        )
        key_num_matrices = 2 if (self.tile_n // self.qk_n_warps) == 8 else 4
        copy_atom_key = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=key_num_matrices),
            BFloat16,
        )
        copy_atom_value = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=True, num_matrices=4),
            BFloat16,
        )
        copy_query = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_qk
        ).get_slice(qk_thread)
        copy_key = cute.make_tiled_copy_B(copy_atom_key, tiled_mma_qk).get_slice(
            qk_thread
        )
        copy_probability = cute.make_tiled_copy_A(
            copy_atom_query_key, tiled_mma_pv
        ).get_slice(thread)
        copy_value = cute.make_tiled_copy_B(copy_atom_value, tiled_mma_pv).get_slice(
            thread
        )
        copy_source_query = copy_query.partition_S(shared_query)
        copy_source_key = copy_key.partition_S(shared_key)
        copy_source_probability = copy_probability.partition_S(shared_probability)
        copy_source_value = copy_value.partition_S(shared_value_transposed)
        accumulator_output = cute.make_rmem_tensor(
            thread_mma_pv.partition_shape_C((self.tile_m, _HEAD_DIM)),
            Float32,
        )
        accumulator_output.fill(0.0)
        score_layout = thread_mma_qk.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        ).layout
        score_mn_layout = layout_utils.convert_layout_acc_mn(score_layout)
        score_scale = Float32(softmax_scale * Float32(_LOG2_E))
        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
            score_scale *= k_scale
        arch_major, arch_minor = target_arch_major_minor()
        softmax = Softmax.create(
            score_scale,
            cute.size(score_mn_layout.shape[0]),
            arch=arch_major * 10 + arch_minor,
        )
        softmax.reset()

        tile_count = Int32((self.selection_width + self.tile_n - 1) // self.tile_n)
        tiles_per_split = (tile_count - split + splits - Int32(1)) // splits
        self._mma_selected_tile(
            split,
            row,
            kv_head,
            request_id,
            request_valid,
            query_position,
            key_cache,
            value_cache,
            k_descale,
            v_descale,
            block_table,
            selected_positions,
            continuation,
            key_bases,
            value_bases,
            key_scale_bases,
            value_scale_bases,
            shared_query,
            shared_key,
            shared_value,
            shared_probability,
            shared_row_scale,
            shared_qk_scratch,
            score_scale,
            num_cache_pages,
            table_width,
            thread,
            tiled_mma_qk,
            tiled_mma_pv,
            register_query,
            register_key,
            register_probability,
            register_value,
            copy_query,
            copy_key,
            copy_probability,
            copy_value,
            copy_source_query,
            copy_source_key,
            copy_source_probability,
            copy_source_value,
            accumulator_output,
            softmax,
            is_first=True,
        )
        for local_tile in cutlass.range(tiles_per_split - Int32(1), unroll=1):
            tile = split + (Int32(local_tile) + Int32(1)) * splits
            self._mma_selected_tile(
                tile,
                row,
                kv_head,
                request_id,
                request_valid,
                query_position,
                key_cache,
                value_cache,
                k_descale,
                v_descale,
                block_table,
                selected_positions,
                continuation,
                key_bases,
                value_bases,
                key_scale_bases,
                value_scale_bases,
                shared_query,
                shared_key,
                shared_value,
                shared_probability,
                shared_row_scale,
                shared_qk_scratch,
                score_scale,
                num_cache_pages,
                table_width,
                thread,
                tiled_mma_qk,
                tiled_mma_pv,
                register_query,
                register_key,
                register_probability,
                register_value,
                copy_query,
                copy_key,
                copy_probability,
                copy_value,
                copy_source_query,
                copy_source_key,
                copy_source_probability,
                copy_source_value,
                accumulator_output,
                softmax,
                is_first=False,
            )

        if const_expr(self.qk_n_warps == 1):
            if thread < Int32(self.qk_warps * 32):
                output_scale = softmax.finalize()
                score_coordinates = layout_utils.reshape_acc_to_mn(
                    tiled_mma_qk.get_slice(qk_thread).partition_C(
                        cute.make_identity_tensor((self.tile_m, self.tile_n))
                    )
                )
                if score_coordinates[0, 0][1] == Int32(0):
                    for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                        local_head = score_coordinates[m, 0][0]
                        scale = output_scale[m]
                        if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
                            scale *= v_scale
                        shared_row_scale[local_head] = scale
                        if const_expr(
                            not self.direct_output or self.return_lse
                        ) and local_head < Int32(self.heads_per_kv):
                            query_head = first_query_head + local_head
                            lse_offset = (
                                row.to(Int64) * splits.to(Int64) + split.to(Int64)
                            ) * Int64(self.q_heads) + query_head.to(Int64)
                            partial_lse[lse_offset] = Float32(softmax.row_sum[m])
        else:
            score_coordinates = layout_utils.reshape_acc_to_mn(
                tiled_mma_qk.get_slice(qk_thread).partition_C(
                    cute.make_identity_tensor((self.tile_m, self.tile_n))
                )
            )
            n_warp = score_coordinates[0, 0][1] // Int32(8)
            is_group_leader = (score_coordinates[0, 0][1] % Int32(8)) == Int32(0)
            softmax.row_sum.store(
                cute_ops.warp_reduce(softmax.row_sum.load(), operator.add, width=4)
            )
            if is_group_leader:
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    shared_qk_scratch[n_warp, score_coordinates[m, 0][0]] = Float32(
                        softmax.row_sum[m]
                    )
            cute.arch.sync_threads()
            if score_coordinates[0, 0][1] == Int32(0):
                for m in cutlass.range_constexpr(cute.size(softmax.row_sum)):
                    local_head = score_coordinates[m, 0][0]
                    s01 = Float32(shared_qk_scratch[0, local_head]) + Float32(
                        shared_qk_scratch[1, local_head]
                    )
                    s23 = Float32(shared_qk_scratch[2, local_head]) + Float32(
                        shared_qk_scratch[3, local_head]
                    )
                    row_sum_cur = s01 + s23
                    row_sum_is_zero_or_nan = (row_sum_cur == Float32(0.0)) | (
                        row_sum_cur != row_sum_cur
                    )
                    safe_row_sum = Float32(
                        cutlass.select_(
                            row_sum_is_zero_or_nan, Float32(1.0), row_sum_cur
                        )
                    )
                    scale = cute.arch.rcp_approx(safe_row_sum)
                    if const_expr(self.kv_is_fp8 and not self.kv_is_fp8_block128):
                        scale *= v_scale
                    shared_row_scale[local_head] = scale
                    if const_expr(
                        not self.direct_output or self.return_lse
                    ) and local_head < Int32(self.heads_per_kv):
                        row_lse = (
                            softmax.row_max[m] * score_scale
                            + cute.math.log2(safe_row_sum, fastmath=True)
                        ) * Float32(0.6931471805599453)
                        final_lse = Float32(
                            cutlass.select_(
                                row_sum_is_zero_or_nan, -Float32.inf, row_lse
                            )
                        )
                        query_head = first_query_head + local_head
                        lse_offset = (
                            row.to(Int64) * splits.to(Int64) + split.to(Int64)
                        ) * Int64(self.q_heads) + query_head.to(Int64)
                        partial_lse[lse_offset] = final_lse
        cute.arch.sync_threads()

        output_mn = layout_utils.reshape_acc_to_mn(accumulator_output)
        output_coordinates = layout_utils.reshape_acc_to_mn(
            tiled_mma_pv.get_slice(thread).partition_C(
                cute.make_identity_tensor((self.tile_m, _HEAD_DIM))
            )
        )
        output_base = (
            row.to(Int64) * Int64(self.q_heads)
            if const_expr(self.direct_output)
            else (row.to(Int64) * splits.to(Int64) + split.to(Int64))
            * Int64(self.q_heads)
        ) * Int64(self.head_dim)
        for m in cutlass.range_constexpr(cute.size(output_mn.shape[0])):
            scale = Float32(shared_row_scale[output_coordinates[m, 0][0]])
            output_mn[m, None].store(output_mn[m, None].load() * scale)
            for n in cutlass.range_constexpr(cute.size(output_mn.shape[1])):
                coordinate = output_coordinates[m, n]
                if (coordinate[0] < Int32(self.heads_per_kv)) & (
                    coordinate[1] < Int32(self.head_dim)
                ):
                    query_head = first_query_head + coordinate[0]
                    offset = (
                        output_base
                        + query_head.to(Int64) * Int64(self.head_dim)
                        + coordinate[1].to(Int64)
                    )
                    if const_expr(self.direct_output):
                        output[offset] = _gated_output(
                            output_mn[m, n],
                            output_gate,
                            row.to(Int64),
                            query_head.to(Int64),
                            self.gate_stride,
                        )
                    else:
                        partial_output[offset] = Float32(output_mn[m, n])


class _SparseGqaMergeKernel:
    """Merge FP32 split-softmax partials into caller-owned BF16 output."""

    def __init__(
        self,
        *,
        q_heads: int,
        return_lse: bool,
        head_dim: int = _HEAD_DIM,
        gate_stride: int = -1,
    ) -> None:
        self.q_heads = int(q_heads)
        self.return_lse = bool(return_lse)
        self.head_dim = int(head_dim)
        self.gate_stride = int(gate_stride)

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            partial_output, partial_lse, output, output_lse, output_gate, splits
        ).launch(
            grid=(self.q_heads, rows, 1),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        splits: Int32,
    ) -> None:
        query_head, row, _ = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        thread_i = Int32(thread)
        row_i = Int64(row)
        head_i = Int64(query_head)
        lane = thread_i % Int32(32)
        warp_id = thread_i // Int32(32)
        weights = cute.make_rmem_tensor((_NUM_SPLITS // 32,), Float32)
        local_maximum = Float32(-Float32.inf)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            split = lane + Int32(slot * 32)
            weight = Float32(-Float32.inf)
            if split < splits:
                offset = (row_i * splits.to(Int64) + split.to(Int64)) * Int64(
                    self.q_heads
                ) + head_i
                weight = Float32(partial_lse[offset])
            weights[slot] = weight
            local_maximum = fmax(local_maximum, weight)
        maximum = warp_reduce(local_maximum, fmax)

        local_denominator = Float32(0.0)
        for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
            weight = Float32(0.0)
            if weights[slot] > Float32(-Float32.inf):
                weight = _exp2_approx(
                    (Float32(weights[slot]) - maximum) * Float32(_LOG2_E)
                )
            weights[slot] = weight
            local_denominator += weight
        denominator = warp_reduce(local_denominator, _add)
        inverse = Float32(0.0)
        if denominator > Float32(0.0):
            inverse = Float32(1.0) / denominator
        if const_expr(self.return_lse) and thread_i == Int32(0):
            merged_lse = Float32(-Float32.inf)
            if denominator > Float32(0.0):
                merged_lse = maximum + cute.math.log2(
                    denominator, fastmath=True
                ) * Float32(0.6931471805599453)
            output_lse[row_i * Int64(self.q_heads) + head_i] = merged_lse

        allocator = cutlass.utils.SmemAllocator()
        shared_weights = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((_NUM_SPLITS,), stride=(1,)),
            byte_alignment=16,
        )
        if warp_id == Int32(0):
            for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                shared_weights[lane + Int32(slot * 32)] = weights[slot]
        cute.arch.sync_threads()

        # Adjacent lanes load adjacent head dimensions. Preserve the original
        # split-pair accumulation and ascending butterfly reduction order.
        for tile in cutlass.range_constexpr((self.head_dim + _THREADS - 1) // _THREADS):
            dimension = thread_i + Int32(tile * _THREADS)
            partials = cute.make_rmem_tensor((32,), Float32)
            for split_lane in cutlass.range_constexpr(32):
                total = Float32(0.0)
                for slot in cutlass.range_constexpr(_NUM_SPLITS // 32):
                    split = Int32(split_lane + slot * 32)
                    if (split < splits) & (dimension < Int32(self.head_dim)):
                        offset = (
                            (row_i * splits.to(Int64) + split.to(Int64))
                            * Int64(self.q_heads)
                            + head_i
                        ) * Int64(self.head_dim) + dimension.to(Int64)
                        total += Float32(partial_output[offset]) * Float32(
                            shared_weights[split]
                        )
                partials[split_lane] = total
            for stage in cutlass.range_constexpr(5):
                for group in cutlass.range_constexpr(32 // (2 << stage)):
                    left = group * (2 << stage)
                    right = left + (1 << stage)
                    partials[left] = Float32(partials[left]) + Float32(partials[right])
            output_offset = (row_i * Int64(self.q_heads) + head_i) * Int64(
                self.head_dim
            ) + dimension.to(Int64)
            if dimension < Int32(self.head_dim):
                output[output_offset] = _gated_output(
                    Float32(partials[0]) * inverse,
                    output_gate,
                    row_i,
                    head_i,
                    self.gate_stride,
                )


class _CooperativeSparseGqaMergeKernel(_SparseGqaMergeKernel):
    """Distribute each ordered split reduction across four warps and dimension tiles."""

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            partial_output, partial_lse, output, output_lse, output_gate, splits
        ).launch(
            grid=(self.q_heads, rows, self.head_dim // 32),
            block=(_THREADS, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        splits: Int32,
    ) -> None:
        query_head, row, tile = cute.arch.block_idx()
        thread, _, _ = cute.arch.thread_idx()
        lane = Int32(thread) % Int32(32)
        warp = Int32(thread) // Int32(32)
        row_i, head_i = Int64(row), Int64(query_head)
        weights = cute.make_rmem_tensor((2,), Float32)
        maximum = Float32(-Float32.inf)
        for slot in cutlass.range_constexpr(2):
            split = lane + Int32(slot * 32)
            weight = Float32(-Float32.inf)
            if split < splits:
                offset = (row_i * splits.to(Int64) + split.to(Int64)) * Int64(
                    self.q_heads
                ) + head_i
                weight = Float32(partial_lse[offset])
            weights[slot] = weight
            maximum = fmax(maximum, weight)
        maximum = warp_reduce(maximum, fmax)
        denominator = Float32(0.0)
        for slot in cutlass.range_constexpr(2):
            weight = Float32(0.0)
            if weights[slot] > Float32(-Float32.inf):
                weight = _exp2_approx(
                    (Float32(weights[slot]) - maximum) * Float32(_LOG2_E)
                )
            weights[slot] = weight
            denominator += weight
        denominator = warp_reduce(denominator, _add)
        inverse = Float32(0.0)
        if denominator > Float32(0.0):
            inverse = Float32(1.0) / denominator
        if const_expr(self.return_lse) and (warp == Int32(0)) & (lane == Int32(0)):
            merged_lse = Float32(-Float32.inf)
            if denominator > Float32(0.0):
                merged_lse = maximum + cute.math.log2(
                    denominator, fastmath=True
                ) * Float32(0.6931471805599453)
            output_lse[row_i * Int64(self.q_heads) + head_i] = merged_lse

        allocator = cutlass.utils.SmemAllocator()
        shared_weights = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((64,), stride=(1,)),
            byte_alignment=16,
        )
        shared_partials = allocator.allocate_tensor(
            Float32,
            layout=cute.make_layout((4, 32), stride=(32, 1)),
            byte_alignment=16,
        )
        if warp == Int32(0):
            for slot in cutlass.range_constexpr(2):
                shared_weights[lane + Int32(slot * 32)] = weights[slot]
        cute.arch.sync_threads()

        dimension = Int64(tile) * Int64(32) + lane.to(Int64)
        partials = cute.make_rmem_tensor((8,), Float32)
        for local in cutlass.range_constexpr(8):
            total = Float32(0.0)
            for slot in cutlass.range_constexpr(2):
                split = warp * Int32(8) + Int32(local + slot * 32)
                if split < splits:
                    offset = (
                        (row_i * splits.to(Int64) + split.to(Int64))
                        * Int64(self.q_heads)
                        + head_i
                    ) * Int64(self.head_dim) + dimension
                    total += Float32(partial_output[offset]) * Float32(
                        shared_weights[split]
                    )
            partials[local] = total
        # Pair s with s+32; ascending butterfly stages 0..2 stay warp-local.
        for stage in cutlass.range_constexpr(3):
            for group in cutlass.range_constexpr(8 // (2 << stage)):
                left = group * (2 << stage)
                partials[left] = Float32(partials[left]) + Float32(
                    partials[left + (1 << stage)]
                )
        shared_partials[warp, lane] = partials[0]
        cute.arch.sync_threads()
        if warp == Int32(0):
            # Stages 3 and 4 join the four warp-owned contiguous groups.
            column = lane
            low = Float32(shared_partials[0, column]) + Float32(
                shared_partials[1, column]
            )
            high = Float32(shared_partials[2, column]) + Float32(
                shared_partials[3, column]
            )
            dimension = Int64(tile) * Int64(32) + column.to(Int64)
            offset = (row_i * Int64(self.q_heads) + head_i) * Int64(
                self.head_dim
            ) + dimension
            output[offset] = _gated_output(
                (low + high) * inverse, output_gate, row_i, head_i, self.gate_stride
            )


class _ShapeAdaptiveSparseGqaMergeKernel:
    """Trade split parallelism for independent query rows in one compiled callable."""

    def __init__(
        self,
        *,
        q_heads: int,
        return_lse: bool,
        head_dim: int = _HEAD_DIM,
        gate_stride: int = -1,
    ) -> None:
        self.q_heads = q_heads
        self.return_lse = bool(return_lse)
        self.head_dim = int(head_dim)
        self.gate_stride = int(gate_stride)
        self.serial = _SparseGqaMergeKernel(
            q_heads=q_heads,
            return_lse=return_lse,
            head_dim=head_dim,
            gate_stride=gate_stride,
        )
        self.cooperative = _CooperativeSparseGqaMergeKernel(
            q_heads=q_heads,
            return_lse=return_lse,
            head_dim=head_dim,
            gate_stride=gate_stride,
        )

    @cute.jit
    def __call__(
        self,
        partial_output: cute.Pointer,
        partial_lse: cute.Pointer,
        output: cute.Pointer,
        output_lse: cute.Pointer,
        output_gate: cute.Pointer,
        rows: Int32,
        splits: Int32,
        stream: cuda.CUstream,
    ) -> None:
        # Independent query rows supply parallelism without multiplying CTAs
        # across head dimensions. Both branches preserve the same reduction tree.
        if rows > splits:
            self.serial.kernel(
                partial_output, partial_lse, output, output_lse, output_gate, splits
            ).launch(
                grid=(self.q_heads, rows, 1),
                block=(_THREADS, 1, 1),
                stream=stream,
            )
        else:
            self.cooperative.kernel(
                partial_output, partial_lse, output, output_lse, output_gate, splits
            ).launch(
                grid=(self.q_heads, rows, self.head_dim // 32),
                block=(_THREADS, 1, 1),
                stream=stream,
            )


_MERGE_KERNEL = _ShapeAdaptiveSparseGqaMergeKernel


def _resolve_block_scale_mode(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    key_scales: torch.Tensor | None,
    value_scales: torch.Tensor | None,
    k_descale: torch.Tensor | None = None,
    v_descale: torch.Tensor | None = None,
    check_device: bool = False,
) -> str | None:
    if (key_scales is None) != (value_scales is None):
        raise ValueError(
            "block-scaled selected-position forward requires both key_scales and value_scales"
        )
    if key_scales is None:
        if key_cache.dtype == torch.uint8:
            raise ValueError(
                "NVFP4 selected-position forward requires both key_scales and value_scales"
            )
        return None
    assert value_scales is not None
    if k_descale is not None or v_descale is not None:
        raise ValueError(
            "block key_scales/value_scales are mutually exclusive with per-tensor k_descale/v_descale"
        )
    head_dim = int(query.shape[-1])
    pages, page_size, kv_heads = map(int, key_cache.shape[:3])
    if key_cache.dtype == torch.uint8:
        if value_cache.dtype != torch.uint8:
            raise TypeError("NVFP4 value_cache must be torch.uint8")
        expected_shape = (pages, page_size, kv_heads, head_dim // 16)
        allowed_dtypes = (torch.uint8, torch.float8_e4m3fn)
        mode = "nvfp4"
    elif key_cache.dtype == torch.float8_e4m3fn:
        if value_cache.dtype != torch.float8_e4m3fn:
            raise TypeError("FP8 value_cache must be torch.float8_e4m3fn")
        if head_dim % 128 != 0:
            raise ValueError(
                f"per-128 FP8 block scales require head_dim divisible by 128, got {head_dim}"
            )
        expected_shape = (pages, page_size, kv_heads, head_dim // 128)
        allowed_dtypes = (torch.float32,)
        mode = "fp8_block128"
    else:
        raise ValueError(
            "block key_scales/value_scales require NVFP4 uint8 or FP8 float8_e4m3fn caches"
        )
    for scales, name in ((key_scales, "key_scales"), (value_scales, "value_scales")):
        if check_device and scales.device != query.device:
            raise ValueError(f"{name} must be on the query device")
        if scales.dtype not in allowed_dtypes:
            raise TypeError(
                f"{name} for {mode} must have dtype in {allowed_dtypes}, got {scales.dtype}"
            )
        if tuple(scales.shape) != expected_shape:
            raise ValueError(
                f"{name} must have shape {expected_shape}, got {tuple(scales.shape)}"
            )
        if not _is_page_token_head_layout(scales):
            raise ValueError(
                f"{name} must have unit inner stride and non-overlapping rows"
            )
    return mode


_UNSET_BLOCK_SCALE_MODE = object()


def _cache_key(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    *,
    direct_output: bool,
    return_lse: bool,
    kv_warps: int,
    selected_forward_fp8: bool | None = None,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
    first_position: int = -1,
    gate_stride: int = -1,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    block_scale_mode: str | None | object = _UNSET_BLOCK_SCALE_MODE,
) -> tuple[object, ...]:
    if block_scale_mode is _UNSET_BLOCK_SCALE_MODE:
        block_scale_mode = _resolve_block_scale_mode(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            key_scales=key_scales,
            value_scales=value_scales,
        )
    device_index = query.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    eff_return_lse = bool(return_lse) if direct_output else True
    use_fp8_tc = (
        (block_scale_mode is None or block_scale_mode == "fp8_block128")
        and direct_output
        and selection_groups == 1
        and first_position < 0
        and use_selected_forward_fp8(
            fp8_kv=key_cache.dtype == torch.float8_e4m3fn,
            head_dim=int(query.shape[-1]),
            q_heads=int(query.shape[1]),
            kv_heads=int(key_cache.shape[2]),
            enabled=selected_forward_fp8,
        )
    )
    base_key: tuple[object, ...] = (
        int(device_index),
        int(query.shape[1]),
        int(key_cache.shape[2]),
        int(request_ids.element_size() * 8),
        block_scale_mode if block_scale_mode is not None else key_cache.dtype,
        int(key_cache.shape[1]),
        tuple(map(int, key_cache.stride()[:3])),
        tuple(map(int, value_cache.stride()[:3])),
        bool(direct_output),
        eff_return_lse,
        # The FP8 kernel always processes 32 positions per tile.
        FP8_DIRECT_KV_WARPS if use_fp8_tc else int(kv_warps),
        int(selection_width),
        int(query.shape[-1]),
        int(selection_groups),
        int(first_position),
        int(gate_stride) if direct_output else -1,
        use_fp8_tc,
    )
    if block_scale_mode is not None:
        assert key_scales is not None and value_scales is not None
        return (
            *base_key,
            tuple(map(int, key_scales.stride()[:3])),
            tuple(map(int, value_scales.stride()[:3])),
        )
    return base_key


def _pointer(
    tensor: torch.Tensor,
    dtype: type[cutlass.Numeric],
) -> cute.Pointer:
    return make_ptr(
        dtype,
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _fake_pointer(dtype: type[cutlass.Numeric]) -> cute.Pointer:
    return make_ptr(
        dtype,
        16,
        cute.AddressSpace.gmem,
        assumed_align=max(1, dtype.width // 8),
    )


def _compile(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    direct_output: bool,
    return_lse: bool,
    kv_warps: int,
    selected_forward_fp8: bool | None = None,
    selection_width: int = _SELECTION_WIDTH,
    selection_groups: int = 1,
    first_position: int = -1,
    output_gate: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    block_scale_mode: str | None | object = _UNSET_BLOCK_SCALE_MODE,
) -> tuple[tuple[object, ...], Callable[..., None]]:
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=direct_output,
        return_lse=return_lse,
        kv_warps=kv_warps,
        selected_forward_fp8=selected_forward_fp8,
        selection_width=selection_width,
        selection_groups=selection_groups,
        first_position=first_position,
        gate_stride=_output_gate_stride(output_gate, query),
        key_scales=key_scales,
        value_scales=value_scales,
        block_scale_mode=block_scale_mode,
    )
    with _LOCK:
        cached = _KERNEL_CACHE.get(key)
        if cached is not None:
            return key, cached
        (
            _,
            q_heads,
            kv_heads,
            request_id_bits,
            kv_dtype,
            page_size,
            key_strides,
            value_strides,
            direct_output,
            return_lse,
            kv_warps,
            selection_width,
            head_dim,
            selection_groups,
            first_position,
            gate_stride,
            use_fp8_tc,
        ) = key[:17]
        kv_is_nvfp4 = kv_dtype == "nvfp4"
        kv_is_fp8_block128 = kv_dtype == "fp8_block128"
        kv_has_block_scales = kv_is_nvfp4 or kv_is_fp8_block128
        key_scale_strides = key[17] if kv_has_block_scales else None
        value_scale_strides = key[18] if kv_has_block_scales else None
        request_id_type = Int32 if request_id_bits == 32 else Int64
        if kv_is_nvfp4:
            kv_type = Uint8
            scale_ptr_type = Uint8
        elif kv_is_fp8_block128:
            kv_type = Float8E4M3FN
            scale_ptr_type = Float32
        else:
            kv_type = Float8E4M3FN if kv_dtype == torch.float8_e4m3fn else BFloat16
            scale_ptr_type = Float32
        if use_fp8_tc:
            kernel = _FP8SelectedPositionPagedForwardKernel(
                q_heads=q_heads,
                kv_heads=kv_heads,
                page_size=page_size,
                key_strides=key_strides,
                value_strides=value_strides,
                selection_width=selection_width,
                head_dim=head_dim,
                gate_stride=gate_stride,
                return_lse=return_lse,
                kv_is_fp8_block128=kv_is_fp8_block128,
                key_scale_strides=key_scale_strides,
                value_scale_strides=value_scale_strides,
            )
        else:
            kernel = _SelectedPositionPagedForwardKernel(
                q_heads=q_heads,
                kv_heads=kv_heads,
                kv_is_fp8=kv_dtype == torch.float8_e4m3fn or kv_is_fp8_block128,
                kv_is_nvfp4=kv_is_nvfp4,
                kv_is_fp8_block128=kv_is_fp8_block128,
                key_scale_strides=key_scale_strides,
                value_scale_strides=value_scale_strides,
                direct_output=direct_output,
                return_lse=return_lse,
                kv_warps=kv_warps,
                page_size=page_size,
                key_strides=key_strides,
                value_strides=value_strides,
                selection_width=selection_width,
                head_dim=head_dim,
                selection_groups=selection_groups,
                first_position=first_position,
                gate_stride=gate_stride,
            )
        base_spec_values = (
            q_heads,
            kv_heads,
            request_id_bits,
            str(kv_dtype),
            page_size,
            key_strides,
            value_strides,
            direct_output,
            return_lse,
            kv_warps,
            selection_width,
            head_dim,
            selection_groups,
            first_position,
            gate_stride,
        )
        base_spec_labels = (
            "q_heads",
            "kv_heads",
            "request_id_bits",
            "kv_dtype",
            "page_size",
            "key_strides",
            "value_strides",
            "direct_output",
            "return_lse",
            "kv_warps",
            "selection_width",
            "head_dim",
            "selection_groups",
            "first_position",
            "gate_stride",
        )
        if kv_has_block_scales:
            compile_spec = KernelCompileSpec.from_key(
                "attention.paged.selected_forward_fp8"
                if use_fp8_tc
                else "attention.paged.selected_forward",
                3 if use_fp8_tc else 10,
                (*base_spec_values, key_scale_strides, value_scale_strides),
                labels=(*base_spec_labels, "key_scale_strides", "value_scale_strides"),
            )
        else:
            compile_spec = KernelCompileSpec.from_key(
                "attention.paged.selected_forward_fp8"
                if use_fp8_tc
                else "attention.paged.selected_forward",
                3 if use_fp8_tc else 9,
                base_spec_values,
                labels=base_spec_labels,
            )
        with torch.cuda.device(key[0]):
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=kernel,
                cache_key=key,
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(BFloat16),
                _fake_pointer(kv_type),
                _fake_pointer(kv_type),
                _fake_pointer(scale_ptr_type),
                _fake_pointer(scale_ptr_type),
                _fake_pointer(Int32),
                _fake_pointer(request_id_type),
                _fake_pointer(Int32),
                _fake_pointer(Int64),
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                tuple(
                    _fake_pointer(t) for t in (BFloat16, BFloat16, Int64, Int32, Int64)
                )
                if first_position >= 0
                else (),
                Int64(1),
                Int64(1),
                Int64(1),
                Float32(1.0),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=compile_spec,
            )
        _KERNEL_CACHE[key] = raw
        return key, raw


def precompile_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    request_ids: torch.Tensor,
    selection_width: int = _SELECTION_WIDTH,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
) -> None:
    """Compile the caller's planned selection capacity without storage writes."""
    with torch.cuda.device(query.device):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "CuTe sparse GQA compilation is forbidden during capture"
            )
        _compile(
            query=query,
            key_cache=key_cache,
            value_cache=value_cache,
            request_ids=request_ids,
            direct_output=False,
            return_lse=True,
            kv_warps=2,
            selection_width=selection_width,
            key_scales=key_scales,
            value_scales=value_scales,
        )


def launch_sparse_gqa_split(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    softmax_scale: float,
    splits: int,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
) -> None:
    """Launch the specialized split core without allocation or fallback."""
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
        k_descale=k_descale,
        v_descale=v_descale,
        check_device=True,
    )
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=False,
        return_lse=True,
        kv_warps=2,
        selection_width=int(selected_positions.shape[-1]),
        selection_groups=int(selected_positions.shape[1])
        if selected_positions.ndim == 3
        else 1,
        key_scales=key_scales,
        value_scales=value_scales,
        block_scale_mode=block_scale_mode,
    )
    with torch.cuda.device(query.device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _KERNEL_CACHE.get(key)
            warmed = raw is not None and _WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "CuTe sparse GQA must be compiled and warm-run before CUDA graph "
                "capture"
            )
        if raw is None:
            key, raw = _compile(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=False,
                return_lse=True,
                kv_warps=2,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=int(selected_positions.shape[1])
                if selected_positions.ndim == 3
                else 1,
                key_scales=key_scales,
                value_scales=value_scales,
                block_scale_mode=block_scale_mode,
            )
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if block_scale_mode == "nvfp4":
            assert key_scales is not None and value_scales is not None
            kv_type = Uint8
            k_scale_ptr = _pointer(key_scales, Uint8)
            v_scale_ptr = _pointer(value_scales, Uint8)
        elif block_scale_mode == "fp8_block128":
            assert key_scales is not None and value_scales is not None
            kv_type = Float8E4M3FN
            k_scale_ptr = _pointer(key_scales, Float32)
            v_scale_ptr = _pointer(value_scales, Float32)
        else:
            kv_type = (
                Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
            )
            k_scale_ptr = (
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32)
            )
            v_scale_ptr = (
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32)
            )
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                k_scale_ptr,
                v_scale_ptr,
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(BFloat16),
                (),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                int(splits),
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _KERNEL_CACHE.get(key) is raw:
                _WARMED[key] = raw


def launch_selected_paged_gqa_direct(
    *,
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    k_descale: torch.Tensor | None,
    v_descale: torch.Tensor | None,
    block_table: torch.Tensor,
    request_ids: torch.Tensor,
    selected_positions: torch.Tensor,
    query_positions: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    softmax_scale: float,
    kv_warps: int,
    output_gate: torch.Tensor | None = None,
    key_scales: torch.Tensor | None = None,
    value_scales: torch.Tensor | None = None,
    selected_forward_fp8: bool | None = None,
) -> None:
    """Launch direct attention, optionally gated by BF16 per-head sigmoid logits."""
    if selected_forward_fp8 is not None and not isinstance(selected_forward_fp8, bool):
        raise ValueError("selected_forward_fp8 must be a bool or None")
    block_scale_mode = _resolve_block_scale_mode(
        query=query,
        key_cache=key_cache,
        value_cache=value_cache,
        key_scales=key_scales,
        value_scales=value_scales,
        k_descale=k_descale,
        v_descale=v_descale,
        check_device=True,
    )
    kv_warps = int(kv_warps)
    gate_stride = _output_gate_stride(output_gate, query)
    key = _cache_key(
        query,
        key_cache,
        value_cache,
        request_ids,
        direct_output=True,
        return_lse=output_lse is not None,
        kv_warps=kv_warps,
        selected_forward_fp8=selected_forward_fp8,
        gate_stride=gate_stride,
        selection_width=int(selected_positions.shape[-1]),
        selection_groups=int(selected_positions.shape[1])
        if selected_positions.ndim == 3
        else 1,
        key_scales=key_scales,
        value_scales=value_scales,
        block_scale_mode=block_scale_mode,
    )
    with torch.cuda.device(query.device):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _KERNEL_CACHE.get(key)
            warmed = raw is not None and _WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "selected-position paged attention must be compiled and warm-run "
                "before CUDA graph capture"
            )
        if raw is None:
            key, raw = _compile(
                query=query,
                key_cache=key_cache,
                value_cache=value_cache,
                request_ids=request_ids,
                direct_output=True,
                return_lse=output_lse is not None,
                kv_warps=kv_warps,
                selected_forward_fp8=selected_forward_fp8,
                output_gate=output_gate,
                selection_width=int(selected_positions.shape[-1]),
                selection_groups=int(selected_positions.shape[1])
                if selected_positions.ndim == 3
                else 1,
                key_scales=key_scales,
                value_scales=value_scales,
                block_scale_mode=block_scale_mode,
            )
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if block_scale_mode == "nvfp4":
            assert key_scales is not None and value_scales is not None
            kv_type = Uint8
            k_scale_ptr = _pointer(key_scales, Uint8)
            v_scale_ptr = _pointer(value_scales, Uint8)
        elif block_scale_mode == "fp8_block128":
            assert key_scales is not None and value_scales is not None
            kv_type = Float8E4M3FN
            k_scale_ptr = _pointer(key_scales, Float32)
            v_scale_ptr = _pointer(value_scales, Float32)
        else:
            kv_type = (
                Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
            )
            k_scale_ptr = (
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32)
            )
            v_scale_ptr = (
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32)
            )
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                k_scale_ptr,
                v_scale_ptr,
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32),
                _pointer(output_lse, Float32)
                if output_lse is not None
                else _fake_pointer(Float32),
                _pointer(output, BFloat16),
                _pointer(output_gate, BFloat16)
                if output_gate is not None
                else _fake_pointer(BFloat16),
                (),
                int(key_cache.shape[0]),
                int(block_table.shape[0]),
                int(block_table.shape[1]),
                float(softmax_scale),
                int(query.shape[0]),
                1,
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _KERNEL_CACHE.get(key) is raw:
                _WARMED[key] = raw


def launch_sparse_gqa_merge(
    *,
    partial_output: torch.Tensor,
    partial_lse: torch.Tensor,
    output: torch.Tensor,
    output_lse: torch.Tensor | None,
    rows: int,
    splits: int,
    output_gate: torch.Tensor | None = None,
) -> None:
    """Merge split attention, optionally gated by BF16 per-head sigmoid logits."""
    gate_stride = _output_gate_stride(output_gate, output[:rows])
    device_index = partial_output.device.index
    if device_index is None:
        device_index = torch.cuda.current_device()
    q_heads = int(partial_output.shape[2])
    return_lse = output_lse is not None
    key = (
        int(device_index),
        q_heads,
        int(output.shape[-1]),
        _MERGE_KERNEL.__name__,
        return_lse,
        gate_stride,
    )
    with torch.cuda.device(device_index):
        capturing = torch.cuda.is_current_stream_capturing()
        with _LOCK:
            raw = _MERGE_CACHE.get(key)
            warmed = raw is not None and _MERGE_WARMED.get(key) is raw
        if capturing and (raw is None or not warmed):
            raise RuntimeError(
                "CuTe sparse GQA merge must be compiled and warm-run before "
                "CUDA graph capture"
            )
        if raw is None:
            kernel = _MERGE_KERNEL(
                q_heads=q_heads,
                return_lse=return_lse,
                head_dim=int(output.shape[-1]),
                gate_stride=gate_stride,
            )
            raise_if_kernel_resolution_frozen(
                "cute.compile",
                target=kernel,
                cache_key=key,
            )
            raw = b12x_compile(
                kernel,
                _fake_pointer(Float32),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                _fake_pointer(Float32),
                _fake_pointer(BFloat16),
                Int32(1),
                Int32(1),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "attention.qsa.sparse_gqa_merge",
                    13,
                    key[1:],
                ),
            )
            with _LOCK:
                _MERGE_CACHE[key] = raw
        if compile_only_launches_enabled():
            for program in program_keys(raw):
                record_program(program)
            return raw
        run_compiled(
            raw,
            (
                _pointer(partial_output, Float32),
                _pointer(partial_lse, Float32),
                _pointer(output, BFloat16),
                _pointer(output_lse, Float32)
                if output_lse is not None
                else _fake_pointer(Float32),
                _pointer(output_gate, BFloat16)
                if output_gate is not None
                else _fake_pointer(BFloat16),
                int(rows),
                int(splits),
                current_cuda_stream(),
            ),
        )
    if not capturing:
        with _LOCK:
            if _MERGE_CACHE.get(key) is raw:
                _MERGE_WARMED[key] = raw


def clear_caches() -> None:
    """Clear process-local compiled and warm-launch state for focused tests."""
    with _LOCK:
        _KERNEL_CACHE.clear()
        _WARMED.clear()
        _MERGE_CACHE.clear()
        _MERGE_WARMED.clear()


__all__ = [
    "clear_caches",
    "launch_selected_paged_gqa_direct",
    "launch_sparse_gqa_split",
    "launch_sparse_gqa_merge",
    "precompile_sparse_gqa_split",
]
