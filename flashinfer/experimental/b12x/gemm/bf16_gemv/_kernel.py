"""Native unquantized projections with runtime row counts.

BF16 operands use a tiled tensor-core GEMM for broad multi-row projections,
or the original vectorized GEMV for small-row/skinny shapes. FP32 operands
retain their full precision in the strided SIMT reduction. Geometry and
types specialize both implementations; live rows and strides never do.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils.hopper_helpers as sm90_utils_basic
import torch
from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_bf16,
    ld_global_evict_v4_u32,
    ld_global_evict_v8_u32,
    ld_global_f32,
    ld_global_nc_bf16,
    ld_global_nc_evict_v4_u32,
    ld_global_nc_evict_v8_u32,
    ld_global_nc_f32,
    ld_global_nc_noalloc_evict_first_v8_b32,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    ld_global_nc_v4_u32_pure,
    ld_global_v2_u32,
    ld_global_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
    u32_as_f32,
)
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream, zero_u32_async
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass.cute.nvgpu import warp, warpgroup
from cutlass.utils import LayoutEnum

from ._tensor_core import (
    _atomic_add_gpu_u32,
    _ld_act_nc_v4_u32,
    _ld_global_cg_f32,
    _ld_tc_weight_v4_u32,
    _st_global_release_u32,
    _st_global_wb_f32,
    sm89_w11a_gemv_enabled,
)

_THREADS = 128
SMALL_M_MAX = 8  # Rows sharing a weight load, not a live-row support limit.
_DTYPES = {torch.bfloat16: BFloat16, torch.float32: Float32}
_NAMES = {torch.bfloat16: "bf16", torch.float32: "fp32"}


def _fadd(a, b):
    return a + b


@cute.jit
def _flat(pointer: cute.Pointer):
    return cute.make_tensor(pointer, cute.make_layout((Int64(1) << Int64(50),)))


@dsl_user_op
def _ld_global_v8_b32(ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_v8_b32(ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@dsl_user_op
def _ld_global_nc_noalloc_evict_first_v8_f32(ptr: Int64, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32()] * 8),
        [Int64(ptr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::evict_first.v8.f32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip)) for i in range(8)
    )


@cute.jit
def _unpack_bf16x8_to_f32x8(
    v0: Uint32,
    v1: Uint32,
    v2: Uint32,
    v3: Uint32,
):
    """Unpack 4 packed BF16x2 words into 8 FP32 scalars once for multi-row/col reuse."""
    return (
        u32_as_f32(v0 << Uint32(16)),
        u32_as_f32(v0 & Uint32(0xFFFF0000)),
        u32_as_f32(v1 << Uint32(16)),
        u32_as_f32(v1 & Uint32(0xFFFF0000)),
        u32_as_f32(v2 << Uint32(16)),
        u32_as_f32(v2 & Uint32(0xFFFF0000)),
        u32_as_f32(v3 << Uint32(16)),
        u32_as_f32(v3 & Uint32(0xFFFF0000)),
    )


@cute.jit
def _dot_f32x8_f32x8(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
    b0: Float32,
    b1: Float32,
    b2: Float32,
    b3: Float32,
    b4: Float32,
    b5: Float32,
    b6: Float32,
    b7: Float32,
    accumulator: Float32,
) -> Float32:
    result = accumulator
    result = result + a0 * b0
    result = result + a1 * b1
    result = result + a2 * b2
    result = result + a3 * b3
    result = result + a4 * b4
    result = result + a5 * b5
    result = result + a6 * b6
    result = result + a7 * b7
    return result


@cute.jit
def _dot_f32x8_pair(
    a0: Float32,
    a1: Float32,
    a2: Float32,
    a3: Float32,
    a4: Float32,
    a5: Float32,
    a6: Float32,
    a7: Float32,
    b0: Float32,
    b1: Float32,
    b2: Float32,
    b3: Float32,
    b4: Float32,
    b5: Float32,
    b6: Float32,
    b7: Float32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    c4: Float32,
    c5: Float32,
    c6: Float32,
    c7: Float32,
    acc0: Float32,
    acc1: Float32,
):
    """Interleaved 2-way dot product hiding Ada's 4-cycle FFMA latency."""
    r0 = acc0 + a0 * b0
    r1 = acc1 + a0 * c0
    r0 = r0 + a1 * b1
    r1 = r1 + a1 * c1
    r0 = r0 + a2 * b2
    r1 = r1 + a2 * c2
    r0 = r0 + a3 * b3
    r1 = r1 + a3 * c3
    r0 = r0 + a4 * b4
    r1 = r1 + a4 * c4
    r0 = r0 + a5 * b5
    r1 = r1 + a5 * c5
    r0 = r0 + a6 * b6
    r1 = r1 + a6 * c6
    r0 = r0 + a7 * b7
    r1 = r1 + a7 * c7
    return r0, r1


@cute.jit
def _dot_bf16x8(
    source: cute.Tensor,
    offset: Int64,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    accumulator: Float32,
    *,
    coherent_source: cutlass.Constexpr = False,
):
    src_addr = get_ptr_as_int64(source, offset)
    if cutlass.const_expr(coherent_source):
        x0, x1, x2, x3 = ld_global_v4_u32(src_addr)
    else:
        x0, x1, x2, x3 = ld_global_nc_v4_u32(src_addr)
    result = accumulator
    for wv, xv in ((w0, x0), (w1, x1), (w2, x2), (w3, x3)):
        result += u32_as_f32(wv << Uint32(16)) * u32_as_f32(xv << Uint32(16))
        result += u32_as_f32(wv & Uint32(0xFFFF0000)) * u32_as_f32(
            xv & Uint32(0xFFFF0000)
        )
    return result


class SmallNGemvKernel:
    """One CTA per output column and fixed tile of up to eight live rows."""

    def __init__(
        self,
        n: int,
        k: int,
        has_bias: bool,
        rows_per_tile: int = SMALL_M_MAX,
        block_threads: int = _THREADS,
        has_alpha: bool = False,
        use_pdl: bool = False,
    ):
        self.n, self.k = int(n), int(k)
        self.has_bias = bool(has_bias)
        self.has_alpha = bool(has_alpha)
        self.use_pdl = bool(use_pdl) and not target_is_pre_hopper()
        if rows_per_tile not in (1, 2, 4, 8):
            raise ValueError("SIMT projection supports 1, 2, 4, or 8 rows per tile")
        self.rows_per_tile = int(rows_per_tile)
        if block_threads not in (128, 256):
            raise ValueError("SIMT projection supports 128 or 256 threads per block")
        self.block_threads = int(block_threads)
        self._is_sm89 = target_is_pre_hopper()

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        row_tiles = (Int64(rows) + Int64(self.rows_per_tile - 1)) // Int64(
            self.rows_per_tile
        )
        grid_z = (row_tiles + Int64(65534)) // Int64(65535)
        grid_y = (row_tiles + grid_z - Int64(1)) // grid_z
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
            x_column_stride,
            weight_column_stride,
            vector_loads,
            alpha,
        ).launch(
            grid=(
                self.n,
                Int32(grid_y),
                Int32(grid_z),
            ),
            block=(self.block_threads, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def _bf16_v8_step(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        offset: Int64,
        *,
        full_tile: cutlass.Constexpr,
        evict_weights: cutlass.Constexpr,
    ):
        w_addr = get_ptr_as_int64(weight, w_base + offset)
        if cutlass.const_expr(self.use_pdl):
            wv = (
                ld_global_evict_v8_u32(w_addr)
                if cutlass.const_expr(evict_weights)
                else _ld_global_v8_b32(w_addr)
            )
        elif cutlass.const_expr(evict_weights):
            wv = ld_global_nc_noalloc_evict_first_v8_b32(w_addr)
        else:
            wv = _ld_global_nc_v8_b32(w_addr)
        for r in cutlass.range_constexpr(self.rows_per_tile):
            row = first_row + Int64(r)
            if cutlass.const_expr(full_tile) or row < Int64(rows):
                x_addr = get_ptr_as_int64(source, row * x_stride + offset)
                if cutlass.const_expr(self.use_pdl):
                    xv = _ld_global_v8_b32(x_addr)
                else:
                    xv = _ld_global_nc_v8_b32(x_addr)
                a = acc[r]
                for i in cutlass.range_constexpr(8):
                    a += u32_as_f32(wv[i] << Uint32(16)) * u32_as_f32(
                        xv[i] << Uint32(16)
                    )
                    a += u32_as_f32(wv[i] & Uint32(0xFFFF0000)) * u32_as_f32(
                        xv[i] & Uint32(0xFFFF0000)
                    )
                acc[r] = a

    @cute.jit
    def _bf16_v8_loop(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        tid: Int32,
        *,
        evict_weights: cutlass.Constexpr,
    ):
        if first_row + Int64(self.rows_per_tile) <= Int64(rows):
            if cutlass.const_expr(
                self.k % (self.block_threads * 16) == 0
                and self.k // (self.block_threads * 16) <= 4
            ):
                for it in cutlass.range_constexpr(self.k // (self.block_threads * 16)):
                    offset = Int64((Int32(it * self.block_threads) + tid) * Int32(16))
                    self._bf16_v8_step(
                        source,
                        weight,
                        acc,
                        first_row,
                        w_base,
                        rows,
                        x_stride,
                        offset,
                        full_tile=True,
                        evict_weights=evict_weights,
                    )
            else:
                index = tid
                while index < Int32(self.k // 16):
                    offset = Int64(index) * Int64(16)
                    self._bf16_v8_step(
                        source,
                        weight,
                        acc,
                        first_row,
                        w_base,
                        rows,
                        x_stride,
                        offset,
                        full_tile=True,
                        evict_weights=evict_weights,
                    )
                    index += Int32(self.block_threads)
        else:
            index = tid
            while index < Int32(self.k // 16):
                offset = Int64(index) * Int64(16)
                self._bf16_v8_step(
                    source,
                    weight,
                    acc,
                    first_row,
                    w_base,
                    rows,
                    x_stride,
                    offset,
                    full_tile=False,
                    evict_weights=evict_weights,
                )
                index += Int32(self.block_threads)

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
        alpha: Float32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        column, row_tile, row_plane = cute.arch.block_idx()
        _, tiles_per_plane, _ = cute.arch.grid_dim()
        tid = Int32(thread)
        first_row = (
            Int64(row_plane) * Int64(tiles_per_plane) + Int64(row_tile)
        ) * Int64(self.rows_per_tile)
        w_base = Int64(column) * weight_stride
        acc = cute.make_rmem_tensor((self.rows_per_tile,), Float32)
        for r in cutlass.range_constexpr(self.rows_per_tile):
            acc[r] = Float32(0.0)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        if cutlass.const_expr(
            source.element_type == BFloat16
            and weight.element_type == BFloat16
            and self.k % 8 == 0
        ):
            if (
                cutlass.const_expr(
                    not self._is_sm89
                    and self.rows_per_tile == 1
                    and self.k % (self.block_threads * 16) == 0
                    and self.k // (self.block_threads * 16) <= 2
                )
                and vector_loads == Int32(2)
            ):
                row = first_row
                if row < Int64(rows):
                    wb_ptr = get_ptr_as_int64(weight, w_base)
                    xb_ptr = get_ptr_as_int64(source, row * x_stride)
                    a = acc[0]
                    for it in cutlass.range_constexpr(
                        self.k // (self.block_threads * 16)
                    ):
                        off_bytes = Int64(
                            (Int32(it * self.block_threads) + tid) * Int32(32)
                        )
                        if cutlass.const_expr(self.use_pdl):
                            wv = ld_global_evict_v8_u32(wb_ptr + off_bytes)
                            xv = _ld_global_v8_b32(xb_ptr + off_bytes)
                        else:
                            wv = ld_global_nc_noalloc_evict_first_v8_b32(
                                wb_ptr + off_bytes
                            )
                            xv = _ld_global_nc_v8_b32(xb_ptr + off_bytes)
                        for i in cutlass.range_constexpr(8):
                            a += u32_as_f32(wv[i] << Uint32(16)) * u32_as_f32(
                                xv[i] << Uint32(16)
                            )
                            a += u32_as_f32(wv[i] & Uint32(0xFFFF0000)) * u32_as_f32(
                                xv[i] & Uint32(0xFFFF0000)
                            )
                    acc[0] = a
            elif (
                cutlass.const_expr(
                    not self._is_sm89 and self.rows_per_tile == 1 and self.k % 16 == 0
                )
                and vector_loads == Int32(2)
            ):
                row = first_row
                if row < Int64(rows):
                    wb_ptr = get_ptr_as_int64(weight, w_base)
                    xb_ptr = get_ptr_as_int64(source, row * x_stride)
                    index = tid
                    a = acc[0]
                    while index < Int32(self.k // 16):
                        off_bytes = Int64(index) * Int64(32)
                        if cutlass.const_expr(self.use_pdl):
                            wv = ld_global_evict_v8_u32(wb_ptr + off_bytes)
                            xv = _ld_global_v8_b32(xb_ptr + off_bytes)
                        else:
                            wv = ld_global_nc_noalloc_evict_first_v8_b32(
                                wb_ptr + off_bytes
                            )
                            xv = _ld_global_nc_v8_b32(xb_ptr + off_bytes)
                        for i in cutlass.range_constexpr(8):
                            a += u32_as_f32(wv[i] << Uint32(16)) * u32_as_f32(
                                xv[i] << Uint32(16)
                            )
                            a += u32_as_f32(wv[i] & Uint32(0xFFFF0000)) * u32_as_f32(
                                xv[i] & Uint32(0xFFFF0000)
                            )
                        index += Int32(self.block_threads)
                    acc[0] = a
            elif (
                cutlass.const_expr(not self._is_sm89 and self.k % 16 == 0)
                and vector_loads == Int32(2)
            ):
                if rows <= Int32(self.rows_per_tile):
                    self._bf16_v8_loop(
                        source,
                        weight,
                        acc,
                        first_row,
                        w_base,
                        rows,
                        x_stride,
                        tid,
                        evict_weights=True,
                    )
                else:
                    self._bf16_v8_loop(
                        source,
                        weight,
                        acc,
                        first_row,
                        w_base,
                        rows,
                        x_stride,
                        tid,
                        evict_weights=False,
                    )
            elif vector_loads != Int32(0):
                if cutlass.const_expr(self._is_sm89):
                    index = tid
                    while index < Int32(self.k // 8):
                        offset = Int64(index) * Int64(8)
                        w_addr = get_ptr_as_int64(weight, w_base + offset)
                        if cutlass.const_expr(self.use_pdl):
                            w0, w1, w2, w3 = (
                                ld_global_evict_v4_u32(w_addr)
                                if rows <= Int32(self.rows_per_tile)
                                else ld_global_v4_u32(w_addr)
                            )
                        else:
                            w0, w1, w2, w3 = (
                                ld_global_nc_evict_v4_u32(w_addr)
                                if rows <= Int32(self.rows_per_tile)
                                else ld_global_nc_v4_u32(w_addr)
                            )
                        for r in cutlass.range_constexpr(self.rows_per_tile):
                            row = first_row + Int64(r)
                            if row < Int64(rows):
                                acc[r] = _dot_bf16x8(
                                    source,
                                    row * x_stride + offset,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    acc[r],
                                    coherent_source=self.use_pdl,
                                )
                        index += Int32(self.block_threads)
                else:
                    w_col_addr = get_ptr_as_int64(weight, w_base)
                    if (w_col_addr & Int64(31)) == Int64(0):
                        index = tid
                        while index < Int32(self.k // 16):
                            offset = Int64(index) * Int64(16)
                            w_addr = get_ptr_as_int64(weight, w_base + offset)
                            if cutlass.const_expr(self.use_pdl):
                                w0, w1, w2, w3, w4, w5, w6, w7 = ld_global_evict_v8_u32(
                                    w_addr
                                )
                            else:
                                w0, w1, w2, w3, w4, w5, w6, w7 = (
                                    ld_global_nc_evict_v8_u32(w_addr)
                                )
                            for r in cutlass.range_constexpr(self.rows_per_tile):
                                row = first_row + Int64(r)
                                if row < Int64(rows):
                                    row_base = row * x_stride + offset
                                    acc[r] = _dot_bf16x8(
                                        source,
                                        row_base,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        acc[r],
                                        coherent_source=self.use_pdl,
                                    )
                                    acc[r] = _dot_bf16x8(
                                        source,
                                        row_base + Int64(8),
                                        w4,
                                        w5,
                                        w6,
                                        w7,
                                        acc[r],
                                        coherent_source=self.use_pdl,
                                    )
                            index += Int32(self.block_threads)
                        if cutlass.const_expr((self.k // 8) % 2 != 0):
                            if tid == Int32(0):
                                tail_offset = Int64((self.k // 16) * 16)
                                tail_addr = get_ptr_as_int64(
                                    weight, w_base + tail_offset
                                )
                                if cutlass.const_expr(self.use_pdl):
                                    w0, w1, w2, w3 = ld_global_evict_v4_u32(tail_addr)
                                else:
                                    w0, w1, w2, w3 = ld_global_nc_evict_v4_u32(
                                        tail_addr
                                    )
                                for r in cutlass.range_constexpr(self.rows_per_tile):
                                    row = first_row + Int64(r)
                                    if row < Int64(rows):
                                        acc[r] = _dot_bf16x8(
                                            source,
                                            row * x_stride + tail_offset,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            acc[r],
                                            coherent_source=self.use_pdl,
                                        )
                    else:
                        index = tid
                        while index < Int32(self.k // 8):
                            offset = Int64(index) * Int64(8)
                            w_addr = get_ptr_as_int64(weight, w_base + offset)
                            if cutlass.const_expr(self.use_pdl):
                                w0, w1, w2, w3 = (
                                    ld_global_evict_v4_u32(w_addr)
                                    if rows <= Int32(self.rows_per_tile)
                                    else ld_global_v4_u32(w_addr)
                                )
                            else:
                                w0, w1, w2, w3 = (
                                    ld_global_nc_evict_v4_u32(w_addr)
                                    if rows <= Int32(self.rows_per_tile)
                                    else ld_global_nc_v4_u32(w_addr)
                                )
                            for r in cutlass.range_constexpr(self.rows_per_tile):
                                row = first_row + Int64(r)
                                if row < Int64(rows):
                                    acc[r] = _dot_bf16x8(
                                        source,
                                        row * x_stride + offset,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        acc[r],
                                        coherent_source=self.use_pdl,
                                    )
                            index += Int32(self.block_threads)
            else:
                self.scalar_dot(
                    source,
                    weight,
                    acc,
                    first_row,
                    w_base,
                    rows,
                    x_stride,
                    x_column_stride,
                    weight_column_stride,
                    tid,
                    vector_loads,
                )
        else:
            self.scalar_dot(
                source,
                weight,
                acc,
                first_row,
                w_base,
                rows,
                x_stride,
                x_column_stride,
                weight_column_stride,
                tid,
                vector_loads,
            )
        allocator = cutlass.utils.SmemAllocator()
        warps = self.block_threads // 32
        reduction = allocator.allocate_tensor(
            Float32, cute.make_layout((self.rows_per_tile, warps)), byte_alignment=16
        )
        lane = cute.arch.lane_idx()
        warp = cute.arch.warp_idx()
        for r in cutlass.range_constexpr(self.rows_per_tile):
            total = warp_reduce(acc[r], _fadd)
            if lane == 0:
                reduction[r, warp] = total
        cute.arch.barrier()
        if tid < Int32(self.rows_per_tile):
            row = first_row + Int64(tid)
            if row < Int64(rows):
                total = Float32(0.0)
                for w_i in cutlass.range_constexpr(warps):
                    total += reduction[tid, w_i]
                if cutlass.const_expr(self.has_alpha):
                    total = total * alpha
                if cutlass.const_expr(self.has_bias):
                    total += Float32(bias[Int32(column)])
                output[row * output_stride + Int64(column)] = total.to(
                    output.element_type
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()

    @cute.jit
    def scalar_dot(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        tid: Int32,
        vector_loads: Int32,
    ):
        index = tid
        while index < Int32(self.k):
            w_addr = get_ptr_as_int64(
                weight, w_base + Int64(index) * weight_column_stride
            )
            if cutlass.const_expr(weight.element_type == BFloat16):
                value = Float32(
                    ld_global_bf16(w_addr)
                    if cutlass.const_expr(self.use_pdl)
                    else ld_global_nc_bf16(w_addr)
                )
            else:
                value = (
                    ld_global_f32(w_addr)
                    if cutlass.const_expr(self.use_pdl)
                    else ld_global_nc_f32(w_addr)
                )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                row = first_row + Int64(r)
                if row < Int64(rows):
                    s_off = row * x_stride + Int64(index) * x_column_stride
                    if cutlass.const_expr(self.use_pdl):
                        s_val = Float32(source[s_off])
                    else:
                        s_addr = get_ptr_as_int64(source, s_off)
                        if cutlass.const_expr(source.element_type == BFloat16):
                            s_val = Float32(ld_global_nc_bf16(s_addr))
                        else:
                            s_val = ld_global_nc_f32(s_addr)
                    acc[r] += s_val * value
            index += Int32(self.block_threads)


class MixedVectorGemvKernel(SmallNGemvKernel):
    """Load packed BF16 source and full-bit FP32 weights before scalar FMAs."""

    @cute.jit
    def _mixed_v8_step(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        offset: Int64,
        *,
        full_tile: cutlass.Constexpr,
        evict_weights: cutlass.Constexpr = True,
    ):
        w_addr = get_ptr_as_int64(weight, w_base + offset)
        if cutlass.const_expr(self.use_pdl):
            wu = (
                ld_global_evict_v8_u32(w_addr)
                if cutlass.const_expr(evict_weights)
                else _ld_global_v8_b32(w_addr)
            )
            w0, w1, w2, w3 = (
                u32_as_f32(wu[0]),
                u32_as_f32(wu[1]),
                u32_as_f32(wu[2]),
                u32_as_f32(wu[3]),
            )
            w4, w5, w6, w7 = (
                u32_as_f32(wu[4]),
                u32_as_f32(wu[5]),
                u32_as_f32(wu[6]),
                u32_as_f32(wu[7]),
            )
        elif cutlass.const_expr(evict_weights):
            w0, w1, w2, w3, w4, w5, w6, w7 = _ld_global_nc_noalloc_evict_first_v8_f32(
                w_addr
            )
        else:
            wu = _ld_global_nc_v8_b32(w_addr)
            w0, w1, w2, w3 = (
                u32_as_f32(wu[0]),
                u32_as_f32(wu[1]),
                u32_as_f32(wu[2]),
                u32_as_f32(wu[3]),
            )
            w4, w5, w6, w7 = (
                u32_as_f32(wu[4]),
                u32_as_f32(wu[5]),
                u32_as_f32(wu[6]),
                u32_as_f32(wu[7]),
            )
        for r in cutlass.range_constexpr(self.rows_per_tile):
            row = first_row + Int64(r)
            if cutlass.const_expr(full_tile) or row < Int64(rows):
                src_addr = get_ptr_as_int64(source, row * x_stride + offset)
                if cutlass.const_expr(self.use_pdl):
                    x0, x1, x2, x3 = ld_global_v4_u32(src_addr)
                else:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32_pure(src_addr)
                a = acc[r]
                a += u32_as_f32(x0 << Uint32(16)) * w0
                a += u32_as_f32(x0 & Uint32(0xFFFF0000)) * w1
                a += u32_as_f32(x1 << Uint32(16)) * w2
                a += u32_as_f32(x1 & Uint32(0xFFFF0000)) * w3
                a += u32_as_f32(x2 << Uint32(16)) * w4
                a += u32_as_f32(x2 & Uint32(0xFFFF0000)) * w5
                a += u32_as_f32(x3 << Uint32(16)) * w6
                a += u32_as_f32(x3 & Uint32(0xFFFF0000)) * w7
                acc[r] = a

    @cute.jit
    def scalar_dot(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        tid: Int32,
        vector_loads: Int32,
    ):
        if cutlass.const_expr(self.k % 8 == 0):
            if vector_loads != Int32(0):
                w_col_addr = get_ptr_as_int64(weight, w_base)
                if cutlass.const_expr(not self._is_sm89) and (
                    w_col_addr & Int64(31)
                ) == Int64(0):
                    if rows <= Int32(self.rows_per_tile):
                        if first_row + Int64(self.rows_per_tile) <= Int64(rows):
                            if cutlass.const_expr(
                                self.k % (self.block_threads * 8) == 0
                                and self.k // (self.block_threads * 8) <= 4
                            ):
                                for it in cutlass.range_constexpr(
                                    self.k // (self.block_threads * 8)
                                ):
                                    offset = Int64(
                                        (Int32(it * self.block_threads) + tid)
                                        * Int32(8)
                                    )
                                    self._mixed_v8_step(
                                        source,
                                        weight,
                                        acc,
                                        first_row,
                                        w_base,
                                        rows,
                                        x_stride,
                                        offset,
                                        full_tile=True,
                                        evict_weights=True,
                                    )
                            else:
                                index = tid
                                while index < Int32(self.k // 8):
                                    offset = Int64(index) * Int64(8)
                                    self._mixed_v8_step(
                                        source,
                                        weight,
                                        acc,
                                        first_row,
                                        w_base,
                                        rows,
                                        x_stride,
                                        offset,
                                        full_tile=True,
                                        evict_weights=True,
                                    )
                                    index += Int32(self.block_threads)
                        else:
                            if cutlass.const_expr(
                                self.k % (self.block_threads * 8) == 0
                                and self.k // (self.block_threads * 8) <= 4
                            ):
                                for it in cutlass.range_constexpr(
                                    self.k // (self.block_threads * 8)
                                ):
                                    offset = Int64(
                                        (Int32(it * self.block_threads) + tid)
                                        * Int32(8)
                                    )
                                    self._mixed_v8_step(
                                        source,
                                        weight,
                                        acc,
                                        first_row,
                                        w_base,
                                        rows,
                                        x_stride,
                                        offset,
                                        full_tile=False,
                                        evict_weights=True,
                                    )
                            else:
                                index = tid
                                while index < Int32(self.k // 8):
                                    offset = Int64(index) * Int64(8)
                                    self._mixed_v8_step(
                                        source,
                                        weight,
                                        acc,
                                        first_row,
                                        w_base,
                                        rows,
                                        x_stride,
                                        offset,
                                        full_tile=False,
                                        evict_weights=True,
                                    )
                                    index += Int32(self.block_threads)
                    elif first_row + Int64(self.rows_per_tile) <= Int64(rows):
                        if cutlass.const_expr(
                            self.k % (self.block_threads * 8) == 0
                            and self.k // (self.block_threads * 8) <= 4
                        ):
                            for it in cutlass.range_constexpr(
                                self.k // (self.block_threads * 8)
                            ):
                                offset = Int64(
                                    (Int32(it * self.block_threads) + tid) * Int32(8)
                                )
                                self._mixed_v8_step(
                                    source,
                                    weight,
                                    acc,
                                    first_row,
                                    w_base,
                                    rows,
                                    x_stride,
                                    offset,
                                    full_tile=True,
                                    evict_weights=False,
                                )
                        else:
                            index = tid
                            while index < Int32(self.k // 8):
                                offset = Int64(index) * Int64(8)
                                self._mixed_v8_step(
                                    source,
                                    weight,
                                    acc,
                                    first_row,
                                    w_base,
                                    rows,
                                    x_stride,
                                    offset,
                                    full_tile=True,
                                    evict_weights=False,
                                )
                                index += Int32(self.block_threads)
                    else:
                        if cutlass.const_expr(
                            self.k % (self.block_threads * 8) == 0
                            and self.k // (self.block_threads * 8) <= 4
                        ):
                            for it in cutlass.range_constexpr(
                                self.k // (self.block_threads * 8)
                            ):
                                offset = Int64(
                                    (Int32(it * self.block_threads) + tid) * Int32(8)
                                )
                                self._mixed_v8_step(
                                    source,
                                    weight,
                                    acc,
                                    first_row,
                                    w_base,
                                    rows,
                                    x_stride,
                                    offset,
                                    full_tile=False,
                                    evict_weights=False,
                                )
                        else:
                            index = tid
                            while index < Int32(self.k // 8):
                                offset = Int64(index) * Int64(8)
                                self._mixed_v8_step(
                                    source,
                                    weight,
                                    acc,
                                    first_row,
                                    w_base,
                                    rows,
                                    x_stride,
                                    offset,
                                    full_tile=False,
                                    evict_weights=False,
                                )
                                index += Int32(self.block_threads)
                else:
                    index = tid
                    while index < Int32(self.k // 4):
                        offset = Int64(index) * Int64(4)
                        w_addr = get_ptr_as_int64(weight, w_base + offset)
                        if cutlass.const_expr(self.use_pdl):
                            w0, w1, w2, w3 = (
                                ld_global_evict_v4_u32(w_addr)
                                if rows <= Int32(self.rows_per_tile)
                                else ld_global_v4_u32(w_addr)
                            )
                        else:
                            w0, w1, w2, w3 = (
                                ld_global_nc_evict_v4_u32(w_addr)
                                if rows <= Int32(self.rows_per_tile)
                                else ld_global_nc_v4_u32(w_addr)
                            )
                        for r in cutlass.range_constexpr(self.rows_per_tile):
                            row = first_row + Int64(r)
                            if row < Int64(rows):
                                src_addr = get_ptr_as_int64(
                                    source, row * x_stride + offset
                                )
                                if cutlass.const_expr(self.use_pdl):
                                    x0, x1 = ld_global_v2_u32(src_addr)
                                else:
                                    x0, x1 = ld_global_nc_v2_u32(src_addr)
                                acc[r] += u32_as_f32(x0 << Uint32(16)) * u32_as_f32(w0)
                                acc[r] += u32_as_f32(
                                    x0 & Uint32(0xFFFF0000)
                                ) * u32_as_f32(w1)
                                acc[r] += u32_as_f32(x1 << Uint32(16)) * u32_as_f32(w2)
                                acc[r] += u32_as_f32(
                                    x1 & Uint32(0xFFFF0000)
                                ) * u32_as_f32(w3)
                        index += Int32(self.block_threads)
            else:
                self._mixed_scalar_fallback(
                    source,
                    weight,
                    acc,
                    first_row,
                    w_base,
                    rows,
                    x_stride,
                    x_column_stride,
                    weight_column_stride,
                    tid,
                )
        else:
            self._mixed_scalar_fallback(
                source,
                weight,
                acc,
                first_row,
                w_base,
                rows,
                x_stride,
                x_column_stride,
                weight_column_stride,
                tid,
            )

    @cute.jit
    def _mixed_scalar_fallback(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        w_base: Int64,
        rows: Int32,
        x_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        tid: Int32,
    ):
        index = tid
        while index < Int32(self.k):
            w_addr = get_ptr_as_int64(
                weight, w_base + Int64(index) * weight_column_stride
            )
            value = (
                ld_global_f32(w_addr)
                if cutlass.const_expr(self.use_pdl)
                else ld_global_nc_f32(w_addr)
            )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                row = first_row + Int64(r)
                if row < Int64(rows):
                    s_off = row * x_stride + Int64(index) * x_column_stride
                    s_val = (
                        Float32(source[s_off])
                        if cutlass.const_expr(self.use_pdl)
                        else Float32(ld_global_nc_bf16(get_ptr_as_int64(source, s_off)))
                    )
                    acc[r] += s_val * value
            index += Int32(self.block_threads)


class Bf16GemmKernel:
    """Cooperatively staged BF16 warp-MMA, with runtime strides and M tails."""

    def __init__(
        self,
        n: int,
        k: int,
        has_bias: bool,
        has_alpha: bool = False,
        use_pdl: bool = False,
    ):
        self.n, self.k = int(n), int(k)
        self.has_bias = bool(has_bias)
        self.has_alpha = bool(has_alpha)
        self.use_pdl = bool(use_pdl) and not target_is_pre_hopper()
        self.tile_m, self.tile_n, self.tile_k = 32, 64, 64
        n_tiles = (self.n + self.tile_n - 1) // self.tile_n
        if n_tiles > 65535:
            raise ValueError(
                f"BF16 MMA GEMM n_tiles={n_tiles} (n={self.n}, tile_n={self.tile_n}) "
                "exceeds CUDA grid.y limit 65535"
            )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
        alpha: Float32,
        stream: cuda.CUstream,
    ):
        tiled_mma = cute.make_tiled_mma(
            warp.MmaF16BF16Op(BFloat16, Float32, (16, 8, 16)),
            (2, 2, 1),
            permutation_mnk=(self.tile_m, self.tile_n, 16),
        )
        layout_atom = warpgroup.make_smem_layout_atom(
            sm90_utils_basic.get_smem_layout_atom(
                LayoutEnum.ROW_MAJOR,
                BFloat16,
                self.tile_k,
            ),
            BFloat16,
        )
        layout_a = cute.tile_to_shape(
            layout_atom, (self.tile_m, self.tile_k), order=(0, 1)
        )
        layout_b = cute.tile_to_shape(
            layout_atom, (self.tile_n, self.tile_k), order=(0, 1)
        )
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
            x_column_stride,
            weight_column_stride,
            vector_loads,
            alpha,
            tiled_mma,
            layout_a,
            layout_b,
        ).launch(
            grid=(
                (rows + Int32(self.tile_m - 1)) // Int32(self.tile_m),
                (self.n + self.tile_n - 1) // self.tile_n,
                1,
            ),
            block=(_THREADS, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.jit
    def load_tile(
        self,
        source: cute.Tensor,
        shared: cute.Tensor,
        first_row: Int32,
        row_count: Int32,
        k_base: Int32,
        row_stride: Int64,
        column_stride: Int64,
        tid: Int32,
        vector_loads: Int32,
        tile_rows: cutlass.Constexpr,
    ):
        if vector_loads != Int32(0):
            for step in cutlass.range_constexpr(
                tile_rows * self.tile_k // (8 * _THREADS)
            ):
                index = (tid + Int32(step * _THREADS)) * Int32(8)
                row = index // Int32(self.tile_k)
                column = index % Int32(self.tile_k)
                v0, v1, v2, v3 = Uint32(0), Uint32(0), Uint32(0), Uint32(0)
                if first_row + row < row_count and k_base + column < Int32(self.k):
                    offset = Int64(first_row + row) * row_stride + Int64(
                        k_base + column
                    )
                    v0, v1, v2, v3 = ld_global_v4_u32(get_ptr_as_int64(source, offset))
                destination = shared_ptr_to_u32(
                    shared.iterator + cute.crd2idx((row, column), shared.layout)
                )
                st_shared_v4_u32(destination, v0, v1, v2, v3)
        else:
            for step in cutlass.range_constexpr(tile_rows * self.tile_k // _THREADS):
                index = tid + Int32(step * _THREADS)
                row = index // Int32(self.tile_k)
                column = index % Int32(self.tile_k)
                value = BFloat16(0.0)
                if first_row + row < row_count and k_base + column < Int32(self.k):
                    value = source[
                        Int64(first_row + row) * row_stride
                        + Int64(k_base + column) * column_stride
                    ]
                shared[row, column] = value

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
        alpha: Float32,
        tiled_mma: cute.TiledMma,
        layout_a: cute.ComposedLayout,
        layout_b: cute.ComposedLayout,
    ):
        thread, _, _ = cute.arch.thread_idx()
        m_tile, n_tile, _ = cute.arch.block_idx()
        allocator = cutlass.utils.SmemAllocator()
        shared_a = allocator.allocate_tensor(BFloat16, layout_a, byte_alignment=1024)
        shared_b = allocator.allocate_tensor(BFloat16, layout_b, byte_alignment=1024)
        thread_mma = tiled_mma.get_slice(thread)
        register_a = thread_mma.make_fragment_A(thread_mma.partition_A(shared_a))
        register_b = thread_mma.make_fragment_B(thread_mma.partition_B(shared_b))
        accumulator = cute.make_rmem_tensor(
            thread_mma.partition_shape_C((self.tile_m, self.tile_n)),
            Float32,
        )
        accumulator.fill(0.0)
        accumulated = cute.make_rmem_tensor(
            thread_mma.partition_shape_C((self.tile_m, self.tile_n)),
            Float32,
        )
        accumulated.fill(0.0)
        copy_atom = cute.make_copy_atom(
            warp.LdMatrix8x8x16bOp(transpose=False, num_matrices=4),
            BFloat16,
        )
        copy_a = cute.make_tiled_copy_A(copy_atom, tiled_mma).get_slice(thread)
        copy_b = cute.make_tiled_copy_B(copy_atom, tiled_mma).get_slice(thread)
        source_a, source_b = copy_a.partition_S(shared_a), copy_b.partition_S(shared_b)
        target_a, target_b = copy_a.retile(register_a), copy_b.retile(register_b)
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()
        for k_tile in cutlass.range((self.k + self.tile_k - 1) // self.tile_k):
            k_base = Int32(k_tile * self.tile_k)
            self.load_tile(
                source,
                shared_a,
                Int32(m_tile * self.tile_m),
                rows,
                k_base,
                x_stride,
                x_column_stride,
                Int32(thread),
                vector_loads,
                self.tile_m,
            )
            self.load_tile(
                weight,
                shared_b,
                Int32(n_tile * self.tile_n),
                Int32(self.n),
                k_base,
                weight_stride,
                weight_column_stride,
                Int32(thread),
                vector_loads,
                self.tile_n,
            )
            cute.arch.barrier()
            cute.copy(copy_a, source_a[None, None, 0], target_a[None, None, 0])
            cute.copy(copy_b, source_b[None, None, 0], target_b[None, None, 0])
            for k_step in cutlass.range_constexpr(self.tile_k // 16):
                if cutlass.const_expr(k_step + 1 < self.tile_k // 16):
                    cute.copy(
                        copy_a,
                        source_a[None, None, k_step + 1],
                        target_a[None, None, k_step + 1],
                    )
                    cute.copy(
                        copy_b,
                        source_b[None, None, k_step + 1],
                        target_b[None, None, k_step + 1],
                    )
                cute.gemm(
                    tiled_mma,
                    accumulator,
                    register_a[None, None, k_step],
                    register_b[None, None, k_step],
                    accumulator,
                )
            if cutlass.const_expr(self.k > 4096):
                # Limit long-K accumulation depth before combining FP32
                # partials; this preserves small cancellation residuals.
                if (k_tile + 1) % 16 == 0 or k_tile + 1 == (
                    self.k + self.tile_k - 1
                ) // self.tile_k:
                    for index in cutlass.range_constexpr(cute.size(accumulator)):
                        accumulated[index] += accumulator[index]
                        accumulator[index] = Float32(0.0)
            cute.arch.barrier()
        coordinates = thread_mma.partition_C(
            cute.make_identity_tensor((self.tile_m, self.tile_n))
        )
        for index in cutlass.range_constexpr(cute.size(accumulator)):
            coordinate = coordinates[index]
            row = Int32(m_tile * self.tile_m) + coordinate[0]
            column = Int32(n_tile * self.tile_n) + coordinate[1]
            if row < rows and column < Int32(self.n):
                if cutlass.const_expr(self.k > 4096):
                    value = accumulated[index]
                else:
                    value = accumulator[index]
                if cutlass.const_expr(self.has_alpha):
                    value = value * alpha
                if cutlass.const_expr(self.has_bias):
                    value += Float32(bias[column])
                output[Int64(row) * output_stride + Int64(column)] = value.to(
                    output.element_type
                )
        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


class SM89SmallNGemvKernel:
    """Zero-split-K CTA-per-(1|2|4 output columns) GEMV for up to 16 live rows per tile."""

    def __init__(
        self,
        n: int,
        k: int,
        bf16_operands: bool,
        has_bias: bool,
        rows_per_tile: int = SMALL_M_MAX,
        block_threads: int = _THREADS,
        cols_per_cta: int = 1,
        cache_hint: str = "stream",
        w11a: bool = True,
    ):
        self.n, self.k = int(n), int(k)
        self.bf16_operands = bool(bf16_operands)
        self.has_bias = bool(has_bias)
        if rows_per_tile not in (1, 2, 4, 8, 16):
            raise ValueError(
                "SIMT projection supports 1, 2, 4, 8, or 16 rows per tile"
            )
        self.rows_per_tile = int(rows_per_tile)
        if block_threads not in (32, 64, 128, 160, 256, 320):
            raise ValueError(
                "SIMT projection supports 32, 64, 128, 160, 256, or 320 threads per block"
            )
        self.block_threads = int(block_threads)
        if cols_per_cta not in (1, 2, 4):
            raise ValueError("SIMT projection supports 1, 2, or 4 columns per CTA")
        self.cols_per_cta = int(cols_per_cta)
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.cache_hint = str(cache_hint)
        self._is_sm89 = target_is_pre_hopper()
        self._w11a = bool(w11a) and self._is_sm89

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
        stream: cuda.CUstream,
    ):
        row_tiles = (Int64(rows) + Int64(self.rows_per_tile - 1)) // Int64(
            self.rows_per_tile
        )
        grid_z = (row_tiles + Int64(65534)) // Int64(65535)
        grid_y = (row_tiles + grid_z - Int64(1)) // grid_z
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            rows,
            x_stride,
            weight_stride,
            output_stride,
            x_column_stride,
            weight_column_stride,
            vector_loads,
        ).launch(
            grid=(
                (self.n + self.cols_per_cta - 1) // self.cols_per_cta,
                Int32(grid_y),
                Int32(grid_z),
            ),
            block=(self.block_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _sm89_dot_step_c1(
        self,
        acc: cute.Tensor,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        x_tile_base: Int64,
        x_row_bytes: Int64,
        byte_off: Int64,
        rem_rows: Int32,
    ):
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = _unpack_bf16x8_to_f32x8(
            w0, w1, w2, w3
        )
        cur_x = x_tile_base + byte_off
        for r in cutlass.range_constexpr(self.rows_per_tile):
            if Int32(r) < rem_rows:
                x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r] = _dot_f32x8_f32x8(
                    wf0,
                    wf1,
                    wf2,
                    wf3,
                    wf4,
                    wf5,
                    wf6,
                    wf7,
                    xf0,
                    xf1,
                    xf2,
                    xf3,
                    xf4,
                    xf5,
                    xf6,
                    xf7,
                    acc[0, r],
                )
            cur_x = cur_x + x_row_bytes

    @cute.jit
    def _sm89_dot_step_multi(
        self,
        acc: cute.Tensor,
        w_buf: cute.Tensor,
        x_tile_base: Int64,
        x_row_bytes: Int64,
        byte_off: Int64,
        rem_rows: Int32,
    ):
        if cutlass.const_expr(self.cols_per_cta == 2):
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = _unpack_bf16x8_to_f32x8(
                w_buf[0, 0], w_buf[0, 1], w_buf[0, 2], w_buf[0, 3]
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = _unpack_bf16x8_to_f32x8(
                w_buf[1, 0], w_buf[1, 1], w_buf[1, 2], w_buf[1, 3]
            )
            cur_x = x_tile_base + byte_off
            for r in cutlass.range_constexpr(self.rows_per_tile):
                if Int32(r) < rem_rows:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    acc[0, r] = _dot_f32x8_f32x8(
                        w0f0,
                        w0f1,
                        w0f2,
                        w0f3,
                        w0f4,
                        w0f5,
                        w0f6,
                        w0f7,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        xf4,
                        xf5,
                        xf6,
                        xf7,
                        acc[0, r],
                    )
                    acc[1, r] = _dot_f32x8_f32x8(
                        w1f0,
                        w1f1,
                        w1f2,
                        w1f3,
                        w1f4,
                        w1f5,
                        w1f6,
                        w1f7,
                        xf0,
                        xf1,
                        xf2,
                        xf3,
                        xf4,
                        xf5,
                        xf6,
                        xf7,
                        acc[1, r],
                    )
                cur_x = cur_x + x_row_bytes
        else:
            cur_x = x_tile_base + byte_off
            for r in cutlass.range_constexpr(self.rows_per_tile):
                if Int32(r) < rem_rows:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = (
                            _unpack_bf16x8_to_f32x8(
                                w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3]
                            )
                        )
                        acc[c, r] = _dot_f32x8_f32x8(
                            wf0,
                            wf1,
                            wf2,
                            wf3,
                            wf4,
                            wf5,
                            wf6,
                            wf7,
                            xf0,
                            xf1,
                            xf2,
                            xf3,
                            xf4,
                            xf5,
                            xf6,
                            xf7,
                            acc[c, r],
                        )
                cur_x = cur_x + x_row_bytes

    @cute.jit
    def _sm89_w11a_dot_step_c1(
        self,
        acc: cute.Tensor,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        x_ptrs: cute.Tensor,
        byte_off: Int64,
    ):
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = _unpack_bf16x8_to_f32x8(
            w0, w1, w2, w3
        )
        if cutlass.const_expr(self.rows_per_tile == 1):
            x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[0] + byte_off)
            xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                x0, x1, x2, x3
            )
            acc[0, 0] = _dot_f32x8_f32x8(
                wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7,
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                acc[0, 0],
            )
        else:
            for rp in cutlass.range_constexpr(self.rows_per_tile // 2):
                r0 = rp * 2
                r1 = r0 + 1
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r0] + byte_off)
                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r1] + byte_off)
                xaf0, xaf1, xaf2, xaf3, xaf4, xaf5, xaf6, xaf7 = (
                    _unpack_bf16x8_to_f32x8(xa0, xa1, xa2, xa3)
                )
                xbf0, xbf1, xbf2, xbf3, xbf4, xbf5, xbf6, xbf7 = (
                    _unpack_bf16x8_to_f32x8(xb0, xb1, xb2, xb3)
                )
                acc[0, r0], acc[0, r1] = _dot_f32x8_pair(
                    wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7,
                    xaf0, xaf1, xaf2, xaf3, xaf4, xaf5, xaf6, xaf7,
                    xbf0, xbf1, xbf2, xbf3, xbf4, xbf5, xbf6, xbf7,
                    acc[0, r0],
                    acc[0, r1],
                )

    @cute.jit
    def _sm89_w11a_dot_step_multi(
        self,
        acc: cute.Tensor,
        w_buf: cute.Tensor,
        x_ptrs: cute.Tensor,
        byte_off: Int64,
    ):
        if cutlass.const_expr(self.cols_per_cta == 2):
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = _unpack_bf16x8_to_f32x8(
                w_buf[0, 0], w_buf[0, 1], w_buf[0, 2], w_buf[0, 3]
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = _unpack_bf16x8_to_f32x8(
                w_buf[1, 0], w_buf[1, 1], w_buf[1, 2], w_buf[1, 3]
            )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r], acc[1, r] = _dot_f32x8_pair(
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                    w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                    w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                    acc[0, r],
                    acc[1, r],
                )
        elif cutlass.const_expr(self.rows_per_tile <= 8):
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = _unpack_bf16x8_to_f32x8(
                w_buf[0, 0], w_buf[0, 1], w_buf[0, 2], w_buf[0, 3]
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = _unpack_bf16x8_to_f32x8(
                w_buf[1, 0], w_buf[1, 1], w_buf[1, 2], w_buf[1, 3]
            )
            w2f0, w2f1, w2f2, w2f3, w2f4, w2f5, w2f6, w2f7 = _unpack_bf16x8_to_f32x8(
                w_buf[2, 0], w_buf[2, 1], w_buf[2, 2], w_buf[2, 3]
            )
            w3f0, w3f1, w3f2, w3f3, w3f4, w3f5, w3f6, w3f7 = _unpack_bf16x8_to_f32x8(
                w_buf[3, 0], w_buf[3, 1], w_buf[3, 2], w_buf[3, 3]
            )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r], acc[1, r] = _dot_f32x8_pair(
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                    w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                    w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                    acc[0, r],
                    acc[1, r],
                )
                acc[2, r], acc[3, r] = _dot_f32x8_pair(
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                    w2f0, w2f1, w2f2, w2f3, w2f4, w2f5, w2f6, w2f7,
                    w3f0, w3f1, w3f2, w3f3, w3f4, w3f5, w3f6, w3f7,
                    acc[2, r],
                    acc[3, r],
                )
        else:
            for half_c in cutlass.range_constexpr(2):
                c0 = half_c * 2
                c1 = c0 + 1
                w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = (
                    _unpack_bf16x8_to_f32x8(
                        w_buf[c0, 0], w_buf[c0, 1], w_buf[c0, 2], w_buf[c0, 3]
                    )
                )
                w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = (
                    _unpack_bf16x8_to_f32x8(
                        w_buf[c1, 0], w_buf[c1, 1], w_buf[c1, 2], w_buf[c1, 3]
                    )
                )
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    acc[c0, r], acc[c1, r] = _dot_f32x8_pair(
                        xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                        w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                        w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                        acc[c0, r],
                        acc[c1, r],
                    )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        vector_loads: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        column, row_tile, row_plane = cute.arch.block_idx()
        _, tiles_per_plane, _ = cute.arch.grid_dim()
        tid = Int32(thread)
        col_base = Int32(column) * Int32(self.cols_per_cta)
        first_row = (
            Int64(row_plane) * Int64(tiles_per_plane) + Int64(row_tile)
        ) * Int64(self.rows_per_tile)
        acc = cute.make_rmem_tensor((self.cols_per_cta, self.rows_per_tile), Float32)
        for c in cutlass.range_constexpr(self.cols_per_cta):
            for r in cutlass.range_constexpr(self.rows_per_tile):
                acc[c, r] = Float32(0.0)
        if cutlass.const_expr(self.bf16_operands and self.k % 8 == 0):
            if vector_loads != Int32(0):
                if cutlass.const_expr(self._w11a):
                    num_vecs_py = self.k // 8
                    num_vecs = Int32(num_vecs_py)
                    exact_div = num_vecs_py % self.block_threads == 0
                    steps = num_vecs_py // self.block_threads
                    x_base = get_ptr_as_int64(source, Int64(0))
                    x_row_bytes = x_stride * Int64(2)
                    x_ptrs = cute.make_rmem_tensor((self.rows_per_tile,), Int64)
                    for r in cutlass.range_constexpr(self.rows_per_tile):
                        row_r = cutlass.min(
                            first_row + Int64(r), Int64(rows - Int32(1))
                        )
                        x_ptrs[r] = x_base + row_r * x_row_bytes
                    step_bytes = Int64(self.block_threads * 16)
                    if cutlass.const_expr(self.cols_per_cta == 1):
                        w_ptr = get_ptr_as_int64(
                            weight, Int64(col_base) * weight_stride
                        )
                        if cutlass.const_expr(exact_div and steps == 1):
                            byte_off = Int64(tid) * Int64(16)
                            w0, w1, w2, w3 = _ld_tc_weight_v4_u32(
                                w_ptr + byte_off, True, self.cache_hint
                            )
                            self._sm89_w11a_dot_step_c1(
                                acc, w0, w1, w2, w3, x_ptrs, byte_off
                            )
                        elif cutlass.const_expr(exact_div and steps == 2):
                            off0 = Int64(tid) * Int64(16)
                            off1 = off0 + step_bytes
                            a0, a1, a2, a3 = _ld_tc_weight_v4_u32(
                                w_ptr + off0, True, self.cache_hint
                            )
                            b0, b1, b2, b3 = _ld_tc_weight_v4_u32(
                                w_ptr + off1, True, self.cache_hint
                            )
                            self._sm89_w11a_dot_step_c1(
                                acc, a0, a1, a2, a3, x_ptrs, off0
                            )
                            self._sm89_w11a_dot_step_c1(
                                acc, b0, b1, b2, b3, x_ptrs, off1
                            )
                        elif cutlass.const_expr(exact_div and steps <= 8):
                            base_off = Int64(tid) * Int64(16)
                            c0, c1, c2, c3 = _ld_tc_weight_v4_u32(
                                w_ptr + base_off, True, self.cache_hint
                            )
                            n0, n1, n2, n3 = _ld_tc_weight_v4_u32(
                                w_ptr + base_off + step_bytes, True, self.cache_hint
                            )
                            for s in cutlass.range_constexpr(steps):
                                off_s = base_off + Int64(s * self.block_threads * 16)
                                if cutlass.const_expr(s + 2 < steps):
                                    f0, f1, f2, f3 = _ld_tc_weight_v4_u32(
                                        w_ptr
                                        + base_off
                                        + Int64((s + 2) * self.block_threads * 16),
                                        True,
                                        self.cache_hint,
                                    )
                                self._sm89_w11a_dot_step_c1(
                                    acc, c0, c1, c2, c3, x_ptrs, off_s
                                )
                                if cutlass.const_expr(s + 2 < steps):
                                    c0, c1, c2, c3 = n0, n1, n2, n3
                                    n0, n1, n2, n3 = f0, f1, f2, f3
                                elif cutlass.const_expr(s + 1 < steps):
                                    c0, c1, c2, c3 = n0, n1, n2, n3
                        elif cutlass.const_expr(exact_div):
                            base_off = Int64(tid) * Int64(16)
                            w_cur = cute.make_rmem_tensor((4,), Uint32)
                            w0, w1, w2, w3 = _ld_tc_weight_v4_u32(
                                w_ptr + base_off, True, self.cache_hint
                            )
                            w_cur[0], w_cur[1], w_cur[2], w_cur[3] = w0, w1, w2, w3
                            for s in cutlass.range(steps - 1, unroll=1):
                                off_s = base_off + Int64(s) * step_bytes
                                nw0, nw1, nw2, nw3 = _ld_tc_weight_v4_u32(
                                    w_ptr + off_s + step_bytes, True, self.cache_hint
                                )
                                self._sm89_w11a_dot_step_c1(
                                    acc,
                                    w_cur[0],
                                    w_cur[1],
                                    w_cur[2],
                                    w_cur[3],
                                    x_ptrs,
                                    off_s,
                                )
                                w_cur[0], w_cur[1], w_cur[2], w_cur[3] = (
                                    nw0,
                                    nw1,
                                    nw2,
                                    nw3,
                                )
                            last_off = base_off + Int64((steps - 1) * self.block_threads * 16)
                            self._sm89_w11a_dot_step_c1(
                                acc,
                                w_cur[0],
                                w_cur[1],
                                w_cur[2],
                                w_cur[3],
                                x_ptrs,
                                last_off,
                            )
                        else:
                            if tid < num_vecs:
                                byte_off = Int64(tid) * Int64(16)
                                w0, w1, w2, w3 = _ld_tc_weight_v4_u32(
                                    w_ptr + byte_off, True, self.cache_hint
                                )
                                nxt = tid + Int32(self.block_threads)
                                while nxt < num_vecs:
                                    nxt_byte_off = byte_off + step_bytes
                                    nw0, nw1, nw2, nw3 = _ld_tc_weight_v4_u32(
                                        w_ptr + nxt_byte_off, True, self.cache_hint
                                    )
                                    self._sm89_w11a_dot_step_c1(
                                        acc, w0, w1, w2, w3, x_ptrs, byte_off
                                    )
                                    w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                                    byte_off = nxt_byte_off
                                    nxt = nxt + Int32(self.block_threads)
                                self._sm89_w11a_dot_step_c1(
                                    acc, w0, w1, w2, w3, x_ptrs, byte_off
                                )
                    else:
                        w_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                            w_ptrs[c] = get_ptr_as_int64(
                                weight, Int64(col_c) * weight_stride
                            )
                        w_buf = cute.make_rmem_tensor((self.cols_per_cta, 4), Uint32)
                        nw_buf = cute.make_rmem_tensor((self.cols_per_cta, 4), Uint32)
                        if cutlass.const_expr(exact_div and steps == 1):
                            byte_off = Int64(tid) * Int64(16)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                v0, v1, v2, v3 = _ld_tc_weight_v4_u32(
                                    w_ptrs[c] + byte_off, True, self.cache_hint
                                )
                                w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                                    v0, v1, v2, v3,
                                )
                            self._sm89_w11a_dot_step_multi(acc, w_buf, x_ptrs, byte_off)
                        elif cutlass.const_expr(exact_div and steps <= 8):
                            base_off = Int64(tid) * Int64(16)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                v0, v1, v2, v3 = _ld_tc_weight_v4_u32(
                                    w_ptrs[c] + base_off, True, self.cache_hint
                                )
                                w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                                    v0, v1, v2, v3,
                                )
                            for s in cutlass.range_constexpr(steps):
                                off_s = base_off + Int64(s * self.block_threads * 16)
                                if cutlass.const_expr(s + 1 < steps):
                                    nxt_off = base_off + Int64(
                                        (s + 1) * self.block_threads * 16
                                    )
                                    for c in cutlass.range_constexpr(self.cols_per_cta):
                                        nv0, nv1, nv2, nv3 = _ld_tc_weight_v4_u32(
                                            w_ptrs[c] + nxt_off, True, self.cache_hint
                                        )
                                        (
                                            nw_buf[c, 0],
                                            nw_buf[c, 1],
                                            nw_buf[c, 2],
                                            nw_buf[c, 3],
                                        ) = (nv0, nv1, nv2, nv3)
                                self._sm89_w11a_dot_step_multi(
                                    acc, w_buf, x_ptrs, off_s
                                )
                                if cutlass.const_expr(s + 1 < steps):
                                    for c in cutlass.range_constexpr(self.cols_per_cta):
                                        (
                                            w_buf[c, 0],
                                            w_buf[c, 1],
                                            w_buf[c, 2],
                                            w_buf[c, 3],
                                        ) = (
                                            nw_buf[c, 0],
                                            nw_buf[c, 1],
                                            nw_buf[c, 2],
                                            nw_buf[c, 3],
                                        )
                        else:
                            if tid < num_vecs:
                                byte_off = Int64(tid) * Int64(16)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    v0, v1, v2, v3 = _ld_tc_weight_v4_u32(
                                        w_ptrs[c] + byte_off, True, self.cache_hint
                                    )
                                    (
                                        w_buf[c, 0],
                                        w_buf[c, 1],
                                        w_buf[c, 2],
                                        w_buf[c, 3],
                                    ) = (v0, v1, v2, v3)
                                nxt = tid + Int32(self.block_threads)
                                while nxt < num_vecs:
                                    nxt_byte_off = byte_off + step_bytes
                                    for c in cutlass.range_constexpr(self.cols_per_cta):
                                        nv0, nv1, nv2, nv3 = _ld_tc_weight_v4_u32(
                                            w_ptrs[c] + nxt_byte_off,
                                            True,
                                            self.cache_hint,
                                        )
                                        (
                                            nw_buf[c, 0],
                                            nw_buf[c, 1],
                                            nw_buf[c, 2],
                                            nw_buf[c, 3],
                                        ) = (nv0, nv1, nv2, nv3)
                                    self._sm89_w11a_dot_step_multi(
                                        acc, w_buf, x_ptrs, byte_off
                                    )
                                    for c in cutlass.range_constexpr(self.cols_per_cta):
                                        (
                                            w_buf[c, 0],
                                            w_buf[c, 1],
                                            w_buf[c, 2],
                                            w_buf[c, 3],
                                        ) = (
                                            nw_buf[c, 0],
                                            nw_buf[c, 1],
                                            nw_buf[c, 2],
                                            nw_buf[c, 3],
                                        )
                                    byte_off = nxt_byte_off
                                    nxt = nxt + Int32(self.block_threads)
                                self._sm89_w11a_dot_step_multi(
                                    acc, w_buf, x_ptrs, byte_off
                                )
                elif cutlass.const_expr(self._is_sm89):
                    # 2-stage software-pipelined streaming weight loop on SM89:
                    # hoists BF16->FP32 weight unpack once per 16B load and uses
                    # running byte pointers to eliminate per-row 64-bit multiplies.
                    num_vecs = Int32(self.k // 8)
                    x_base = get_ptr_as_int64(source, Int64(0))
                    x_row_bytes = x_stride * Int64(2)
                    x_tile_base = x_base + first_row * x_row_bytes
                    rem_rows = Int32(rows) - Int32(first_row)
                    step_bytes = Int64(self.block_threads * 16)
                    if cutlass.const_expr(self.cols_per_cta == 1):
                        w_ptr = get_ptr_as_int64(
                            weight, Int64(col_base) * weight_stride
                        )
                        if tid < num_vecs:
                            byte_off = Int64(tid) * Int64(16)
                            w0, w1, w2, w3 = _ld_tc_weight_v4_u32(
                                w_ptr + byte_off, True, self.cache_hint
                            )
                            nxt = tid + Int32(self.block_threads)
                            while nxt < num_vecs:
                                nxt_byte_off = byte_off + step_bytes
                                nw0, nw1, nw2, nw3 = _ld_tc_weight_v4_u32(
                                    w_ptr + nxt_byte_off, True, self.cache_hint
                                )
                                self._sm89_dot_step_c1(
                                    acc,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    x_tile_base,
                                    x_row_bytes,
                                    byte_off,
                                    rem_rows,
                                )
                                w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                                byte_off = nxt_byte_off
                                nxt = nxt + Int32(self.block_threads)
                            self._sm89_dot_step_c1(
                                acc,
                                w0,
                                w1,
                                w2,
                                w3,
                                x_tile_base,
                                x_row_bytes,
                                byte_off,
                                rem_rows,
                            )
                    else:
                        w_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                            w_ptrs[c] = get_ptr_as_int64(
                                weight, Int64(col_c) * weight_stride
                            )
                        w_buf = cute.make_rmem_tensor((self.cols_per_cta, 4), Uint32)
                        nw_buf = cute.make_rmem_tensor((self.cols_per_cta, 4), Uint32)
                        if tid < num_vecs:
                            byte_off = Int64(tid) * Int64(16)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                v0, v1, v2, v3 = _ld_tc_weight_v4_u32(
                                    w_ptrs[c] + byte_off, True, self.cache_hint
                                )
                                w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                                    v0,
                                    v1,
                                    v2,
                                    v3,
                                )
                            nxt = tid + Int32(self.block_threads)
                            while nxt < num_vecs:
                                nxt_byte_off = byte_off + step_bytes
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    nv0, nv1, nv2, nv3 = _ld_tc_weight_v4_u32(
                                        w_ptrs[c] + nxt_byte_off, True, self.cache_hint
                                    )
                                    (
                                        nw_buf[c, 0],
                                        nw_buf[c, 1],
                                        nw_buf[c, 2],
                                        nw_buf[c, 3],
                                    ) = (nv0, nv1, nv2, nv3)
                                self._sm89_dot_step_multi(
                                    acc,
                                    w_buf,
                                    x_tile_base,
                                    x_row_bytes,
                                    byte_off,
                                    rem_rows,
                                )
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    (
                                        w_buf[c, 0],
                                        w_buf[c, 1],
                                        w_buf[c, 2],
                                        w_buf[c, 3],
                                    ) = (
                                        nw_buf[c, 0],
                                        nw_buf[c, 1],
                                        nw_buf[c, 2],
                                        nw_buf[c, 3],
                                    )
                                byte_off = nxt_byte_off
                                nxt = nxt + Int32(self.block_threads)
                            self._sm89_dot_step_multi(
                                acc,
                                w_buf,
                                x_tile_base,
                                x_row_bytes,
                                byte_off,
                                rem_rows,
                            )
                else:
                    index = tid
                    while index < Int32(self.k // 8):
                        offset = Int64(index) * Int64(8)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                            w_base = Int64(col_c) * weight_stride
                            w0, w1, w2, w3 = ld_global_v4_u32(
                                get_ptr_as_int64(weight, w_base + offset)
                            )
                            for r in cutlass.range_constexpr(self.rows_per_tile):
                                row = first_row + Int64(r)
                                if row < Int64(rows):
                                    acc[c, r] = _dot_bf16x8(
                                        source,
                                        row * x_stride + offset,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        acc[c, r],
                                    )
                        index += Int32(self.block_threads)
            else:
                self.scalar_dot(
                    source,
                    weight,
                    acc,
                    first_row,
                    col_base,
                    weight_stride,
                    rows,
                    x_stride,
                    x_column_stride,
                    weight_column_stride,
                    tid,
                    vector_loads,
                )
        else:
            self.scalar_dot(
                source,
                weight,
                acc,
                first_row,
                col_base,
                weight_stride,
                rows,
                x_stride,
                x_column_stride,
                weight_column_stride,
                tid,
                vector_loads,
            )
        warps = self.block_threads // 32
        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self._w11a and warps == 1):
            for c in cutlass.range_constexpr(self.cols_per_cta):
                out_col = col_base + Int32(c)
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    total = warp_reduce(acc[c, r], _fadd)
                    if lane == 0 and out_col < Int32(self.n):
                        out_row = first_row + Int64(r)
                        if out_row < Int64(rows):
                            if cutlass.const_expr(self.has_bias):
                                total = total + Float32(bias[out_col])
                            output[out_row * output_stride + Int64(out_col)] = total.to(
                                output.element_type
                            )
        else:
            allocator = cutlass.utils.SmemAllocator()
            total_outs = self.cols_per_cta * self.rows_per_tile
            reduction = allocator.allocate_tensor(
                Float32, cute.make_layout((total_outs, warps)), byte_alignment=16
            )
            warp = cute.arch.warp_idx()
            for c in cutlass.range_constexpr(self.cols_per_cta):
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    total = warp_reduce(acc[c, r], _fadd)
                    if lane == 0:
                        reduction[c * self.rows_per_tile + r, warp] = total
            cute.arch.barrier()
            if cutlass.const_expr(self._is_sm89):
                if tid < Int32(total_outs):
                    c_idx = tid // Int32(self.rows_per_tile)
                    r_idx = tid % Int32(self.rows_per_tile)
                    out_col = col_base + c_idx
                    out_row = first_row + Int64(r_idx)
                    if out_col < Int32(self.n) and out_row < Int64(rows):
                        total = Float32(0.0)
                        for w_i in cutlass.range_constexpr(warps):
                            total = total + reduction[tid, w_i]
                        if cutlass.const_expr(self.has_bias):
                            total = total + Float32(bias[out_col])
                        output[out_row * output_stride + Int64(out_col)] = total.to(
                            output.element_type
                        )
            else:
                if warp == 0:
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        out_col = col_base + Int32(c)
                        if out_col < Int32(self.n):
                            for r in cutlass.range_constexpr(self.rows_per_tile):
                                row = first_row + Int64(r)
                                if row < Int64(rows):
                                    partial = Float32(0.0)
                                    if lane < warps:
                                        partial = reduction[
                                            c * self.rows_per_tile + r, lane
                                        ]
                                    total = warp_reduce(partial, _fadd)
                                    if lane == 0:
                                        if cutlass.const_expr(self.has_bias):
                                            total += Float32(bias[out_col])
                                        output[
                                            row * output_stride + Int64(out_col)
                                        ] = total.to(output.element_type)

    @cute.jit
    def scalar_dot(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        acc: cute.Tensor,
        first_row: Int64,
        col_base: Int32,
        weight_stride: Int64,
        rows: Int32,
        x_stride: Int64,
        x_column_stride: Int64,
        weight_column_stride: Int64,
        tid: Int32,
        vector_loads: Int32,
    ):
        index = tid
        while index < Int32(self.k):
            for c in cutlass.range_constexpr(self.cols_per_cta):
                col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                w_base = Int64(col_c) * weight_stride
                value = Float32(weight[w_base + Int64(index) * weight_column_stride])
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    row = first_row + Int64(r)
                    if row < Int64(rows):
                        acc[c, r] += (
                            Float32(
                                source[row * x_stride + Int64(index) * x_column_stride]
                            )
                            * value
                        )
            index += Int32(self.block_threads)



def _pointer(tensor: torch.Tensor):
    return make_ptr(
        _DTYPES[tensor.dtype],
        tensor.data_ptr(),
        cute.AddressSpace.gmem,
        assumed_align=tensor.element_size(),
    )


def _validate(x, weight, out, bias):
    if x.ndim != 2 or weight.ndim != 2 or x.shape[1] != weight.shape[1]:
        raise ValueError("projection requires x[M,K] and weight[N,K]")
    if not x.is_cuda or weight.device != x.device or out.device != x.device:
        raise ValueError("native unquantized projection requires one CUDA device")
    if (
        x.dtype not in _DTYPES
        or weight.dtype not in _DTYPES
        or out.dtype not in _DTYPES
    ):
        raise TypeError("native unquantized projection supports BF16 and FP32")
    if weight.shape[0] <= 0 or weight.shape[1] <= 0 or x.shape[0] > 2**31 - 1:
        raise ValueError("projection geometry must be positive and live rows fit int32")
    if tuple(out.shape) != (x.shape[0], weight.shape[0]):
        raise ValueError("out must have shape [M,N]")
    if out.stride(1) != 1 or out.stride(0) < out.shape[1]:
        raise ValueError("out needs unit column stride and disjoint rows")
    if any(stride < 0 for tensor in (x, weight) for stride in tensor.stride()):
        raise ValueError("projection input strides must be nonnegative")
    if bias is not None and (
        bias.device != x.device
        or bias.dtype not in _DTYPES
        or tuple(bias.shape) != (weight.shape[0],)
        or not bias.is_contiguous()
    ):
        raise ValueError("bias must be contiguous BF16/FP32 [N] on the input device")
    if not out.numel():
        return
    output_start = out.data_ptr()
    output_end = (
        output_start
        + ((out.shape[0] - 1) * out.stride(0) + out.shape[1]) * out.element_size()
    )
    for tensor in (x, weight) if bias is None else (x, weight, bias):
        span = 1 + sum(
            (size - 1) * stride
            for size, stride in zip(tensor.shape, tensor.stride(), strict=True)
        )
        start, end = tensor.data_ptr(), tensor.data_ptr() + span * tensor.element_size()
        if output_start < end and start < output_end:
            raise ValueError("projection output must not overlap its inputs")


@program_cache
def _compile_projection_cached(
    ordinal: int,
    backend: str,
    rows_per_tile: int,
    n: int,
    k: int,
    source_dtype: str,
    weight_dtype: str,
    output_dtype: str,
    bias_dtype: str | None,
    block_threads: int,
    has_alpha: bool,
    use_pdl: bool,
    cols_per_cta: int = 1,
    cache_hint: str = "stream",
    w11a: bool = False,
):
    """Compile one selected concrete kernel from immutable operand metadata."""
    x_type, w_type, y_type = (
        getattr(torch, name)
        for name in (
            source_dtype,
            weight_dtype,
            output_dtype,
        )
    )
    has_alpha = bool(has_alpha)
    is_sm89 = target_is_pre_hopper()
    use_pdl = bool(use_pdl) and not is_sm89
    cols_per_cta = int(cols_per_cta)
    cache_hint = str(cache_hint)
    w11a_flag = bool(w11a) and is_sm89
    if backend not in ("simt", "mixed_vector", "mma", "tc"):
        raise ValueError(f"unsupported native projection algorithm {backend!r}")
    use_sm89_simt = (
        backend == "simt"
        and not has_alpha
        and (
            cols_per_cta > 1
            or rows_per_tile == 16
            or block_threads not in (128, 256)
            or (is_sm89 and x_type == w_type == torch.bfloat16)
        )
    )
    if use_sm89_simt:
        kernel = SM89SmallNGemvKernel(
            n,
            k,
            x_type == w_type == torch.bfloat16,
            bias_dtype is not None,
            rows_per_tile,
            block_threads,
            cols_per_cta=cols_per_cta,
            cache_hint=cache_hint,
            w11a=w11a_flag,
        )
    elif backend in ("simt", "mixed_vector"):
        kernel_type = (
            MixedVectorGemvKernel if backend == "mixed_vector" else SmallNGemvKernel
        )
        kernel = kernel_type(
            n,
            k,
            bias_dtype is not None,
            rows_per_tile,
            block_threads,
            has_alpha=has_alpha,
            use_pdl=use_pdl,
        )
    elif backend == "tc":
        from ._tensor_core import compile_tc_projection

        return compile_tc_projection(
            ordinal,
            8,
            1,
            n,
            k,
            output_dtype,
            bias_dtype,
            has_alpha=has_alpha,
            use_pdl=use_pdl,
            cache_hint=cache_hint,
            w11a=w11a_flag,
        )
    else:
        kernel = Bf16GemmKernel(
            n, k, bias_dtype is not None, has_alpha=has_alpha, use_pdl=use_pdl
        )
    types = (
        x_type,
        w_type,
        x_type if bias_dtype is None else getattr(torch, bias_dtype),
        y_type,
    )
    key = (
        backend,
        rows_per_tile if backend in ("simt", "mixed_vector") else None,
        block_threads if backend in ("simt", "mixed_vector") else None,
        cols_per_cta if use_sm89_simt else None,
        cache_hint if use_sm89_simt else None,
        w11a_flag if use_sm89_simt else None,
        n,
        k,
        source_dtype,
        weight_dtype,
        output_dtype,
        bias_dtype,
        has_alpha,
        use_pdl,
        is_sm89,
    )
    fake = tuple(
        make_ptr(
            _DTYPES[dtype], 16, cute.AddressSpace.gmem, assumed_align=dtype.itemsize
        )
        for dtype in types
    )
    with torch.cuda.device(ordinal):
        if use_sm89_simt:
            raw = b12x_compile(
                kernel,
                *fake,
                Int32(1),
                Int64(k),
                Int64(k),
                Int64(n),
                Int64(1),
                Int64(1),
                Int32(0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.bf16_projection.selected", 13, key
                ),
            )
        else:
            raw = b12x_compile(
                kernel,
                *fake,
                Int32(1),
                Int64(k),
                Int64(k),
                Int64(n),
                Int64(1),
                Int64(1),
                Int32(0),
                Float32(1.0),
                current_cuda_stream(),
                compile_spec=KernelCompileSpec.from_key(
                    "gemm.bf16_projection.selected", 13, key
                ),
            )

    def run(x, weight, out, bias=None, *, alpha=1.0):
        vec16 = (
            x.data_ptr() % 16 == 0
            and weight.data_ptr() % 16 == 0
            and x.stride(0) % 8 == 0
            and weight.stride(0) % 8 == 0
            and x.stride(1) == 1
            and weight.stride(1) == 1
            and k % 8 == 0
        )
        vec32 = (
            vec16
            and x.data_ptr() % 32 == 0
            and weight.data_ptr() % 32 == 0
            and x.stride(0) % 16 == 0
            and weight.stride(0) % 16 == 0
            and k % 16 == 0
        )
        vector_loads = 2 if vec32 else (1 if vec16 else 0)
        with torch.cuda.device(ordinal):
            if use_sm89_simt:
                run_compiled(
                    raw,
                    (
                        _pointer(x),
                        _pointer(weight),
                        _pointer(x if bias is None else bias),
                        _pointer(out),
                        Int32(x.shape[0]),
                        Int64(x.stride(0)),
                        Int64(weight.stride(0)),
                        Int64(out.stride(0)),
                        Int64(x.stride(1)),
                        Int64(weight.stride(1)),
                        Int32(vector_loads),
                        current_cuda_stream(),
                    ),
                )
            else:
                run_compiled(
                    raw,
                    (
                        _pointer(x),
                        _pointer(weight),
                        _pointer(x if bias is None else bias),
                        _pointer(out),
                        Int32(x.shape[0]),
                        Int64(x.stride(0)),
                        Int64(weight.stride(0)),
                        Int64(out.stride(0)),
                        Int64(x.stride(1)),
                        Int64(weight.stride(1)),
                        Int32(vector_loads),
                        Float32(float(alpha)),
                        current_cuda_stream(),
                    ),
                )

    return attach_programs(run, raw)


def compile_projection(
    ordinal: int,
    backend: str,
    rows_per_tile: int,
    n: int,
    k: int,
    source_dtype: str,
    weight_dtype: str,
    output_dtype: str,
    bias_dtype: str | None,
    block_threads: int,
    *,
    has_alpha: bool = False,
    use_pdl: bool | None = None,
    cols_per_cta: int = 1,
    cache_hint: str = "stream",
    w11a: bool | None = None,
):
    is_sm89 = target_is_pre_hopper()
    resolved_pdl = (
        False
        if is_sm89
        else (
            sm120_consumer_pdl_enabled(ordinal, env_var="B12X_BF16_GEMV_PDL")
            if use_pdl is None
            else bool(use_pdl)
        )
    )
    w11a_flag = (
        (sm89_w11a_gemv_enabled() and is_sm89)
        if w11a is None
        else (bool(w11a) and is_sm89)
    )
    return _compile_projection_cached(
        ordinal,
        backend,
        rows_per_tile,
        n,
        k,
        source_dtype,
        weight_dtype,
        output_dtype,
        bias_dtype,
        block_threads,
        bool(has_alpha),
        resolved_pdl,
        cols_per_cta=cols_per_cta,
        cache_hint=cache_hint,
        w11a=w11a_flag,
    )


compile_projection.cache_clear = _compile_projection_cached.cache_clear
compile_projection.cache_info = _compile_projection_cached.cache_info


def _bf16_simt_streamk_geometry(
    n: int, k: int, num_ctas: int, cols_per_tile: int = 2
) -> tuple[int, int, int, int, int, int]:
    """Return ``(n_tiles, total_chunks, eff_ctas, q, r, max_contrib)`` for SIMT Stream-K.

    Each work chunk is 1 warp of 32 lanes x 8 BF16 (256 elements = 512 B) across
    ``cols_per_tile`` output columns.
    """
    cols_per_tile = int(cols_per_tile)
    n_tiles = (int(n) + cols_per_tile - 1) // cols_per_tile
    total_chunks = int(k) // 256
    total_work = n_tiles * total_chunks
    eff_ctas = max(1, min(int(num_ctas), total_work))
    q, r = divmod(total_work, eff_ctas)
    r_end = r * (q + 1)

    def _owner(x: int) -> int:
        if x < r_end:
            return x // (q + 1)
        return r + (x - r_end) // q

    max_contrib = 1
    for t in range(n_tiles):
        c0 = _owner(t * total_chunks)
        c1 = _owner((t + 1) * total_chunks - 1)
        span = c1 - c0 + 1
        if span > max_contrib:
            max_contrib = span
    return n_tiles, total_chunks, eff_ctas, q, r, max_contrib


def bf16_simt_streamk_scratch_bytes(
    rows_per_tile: int, n: int, k: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    n_tiles, _, _, _, _, max_contrib = _bf16_simt_streamk_geometry(
        n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    if max_contrib <= 1:
        return 0
    tile_elems = int(cols_per_tile) * int(rows_per_tile)
    return n_tiles * max_contrib * tile_elems * 4


def bf16_simt_streamk_flags_bytes(
    n: int, k: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    n_tiles, _, _, _, _, max_contrib = _bf16_simt_streamk_geometry(
        n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    if max_contrib <= 1:
        return 0
    return n_tiles * 4



def bf16_simt_streamk_partials_bytes(
    rows_per_tile: int, n: int, k: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    raw = bf16_simt_streamk_scratch_bytes(
        rows_per_tile, n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    if not raw:
        return 0
    return align_up(raw, SCRATCH_ALIGN_BYTES)


def bf16_simt_streamk_workspace_bytes(
    rows_per_tile: int, n: int, k: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    partials = bf16_simt_streamk_partials_bytes(
        rows_per_tile, n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    flags = bf16_simt_streamk_flags_bytes(
        n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    if not partials or not flags:
        return 0
    return partials + align_up(flags, SCRATCH_ALIGN_BYTES)


class SmallNBf16StreamKGemvKernel:
    """Wave-exact SM89 SIMT Stream-K BF16 GEMV for small-N decode (M <= 16, K % 256 == 0).

    Eliminates SM wave-tail quantization on 114-SM AD102 (e.g. ``router 384x5120``
    which previously launched 384 CTAs = 3.37 waves) by launching ``114`` or ``228``
    CTAs and distributing 256-element warp-chunks evenly across CTAs.  Tiles owned
    by a single CTA bypass global scratch and atomics entirely; boundary tiles use
    compact L2-coherent scalar scratch and self-resetting arrival flags (CUDA-graph safe).
    """

    def __init__(
        self,
        n: int,
        k: int,
        has_bias: bool,
        *,
        rows_per_tile: int = 8,
        cols_per_tile: int = 2,
        block_threads: int = 128,
        num_ctas: int = 114,
        cache_hint: str = "stream",
    ):
        if int(k) % 256 != 0:
            raise ValueError(
                f"SmallNBf16StreamKGemvKernel requires K % 256 == 0, got K={k}"
            )
        if int(rows_per_tile) not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"SmallNBf16StreamKGemvKernel supports rows_per_tile in (1,2,4,8,16), got {rows_per_tile}"
            )
        if int(cols_per_tile) not in (1, 2, 4):
            raise ValueError(
                f"SmallNBf16StreamKGemvKernel supports cols_per_tile in (1,2,4), got {cols_per_tile}"
            )
        if int(block_threads) not in (64, 128, 256):
            raise ValueError(
                f"SmallNBf16StreamKGemvKernel supports block_threads in (64,128,256), got {block_threads}"
            )
        self.n, self.k = int(n), int(k)
        self.has_bias = bool(has_bias)
        self.rows_per_tile = int(rows_per_tile)
        self.cols_per_tile = int(cols_per_tile)
        self.block_threads = int(block_threads)
        self.warps = self.block_threads // 32
        self.tile_elems = self.cols_per_tile * self.rows_per_tile
        self.cache_hint = str(cache_hint)
        self._is_sm89 = target_is_pre_hopper()
        (
            self.n_tiles,
            self.total_chunks,
            self.eff_ctas,
            self.q,
            self.r,
            self.max_contrib,
        ) = _bf16_simt_streamk_geometry(
            self.n, self.k, int(num_ctas), cols_per_tile=self.cols_per_tile
        )
        self.r_end = self.r * (self.q + 1)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[Float32, self.tile_elems * self.warps],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 1], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        bias: cute.Pointer,
        output: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(bias),
            _flat(output),
            scratch,
            flags,
            rows,
            x_stride,
            weight_stride,
            output_stride,
        ).launch(
            grid=(self.eff_ctas, 1, 1),
            block=(self.block_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _owner_cta(self, work_idx: Int32) -> Int32:
        if cutlass.const_expr(self.r == 0):
            return work_idx // Int32(self.q)
        hi_cta = work_idx // Int32(self.q + 1)
        lo_cta = Int32(self.r) + (work_idx - Int32(self.r_end)) // Int32(self.q)
        return hi_cta if work_idx < Int32(self.r_end) else lo_cta

    @cute.jit
    def _dot_step_c1(
        self,
        acc: cute.Tensor,
        w0: Uint32,
        w1: Uint32,
        w2: Uint32,
        w3: Uint32,
        x_ptrs: cute.Tensor,
        byte_off: Int64,
    ):
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = _unpack_bf16x8_to_f32x8(w0, w1, w2, w3)
        if cutlass.const_expr(self.rows_per_tile % 2 == 0):
            for r in cutlass.range_constexpr(0, self.rows_per_tile, 2):
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r + 1] + byte_off)
                xaf0, xaf1, xaf2, xaf3, xaf4, xaf5, xaf6, xaf7 = (
                    _unpack_bf16x8_to_f32x8(xa0, xa1, xa2, xa3)
                )
                xbf0, xbf1, xbf2, xbf3, xbf4, xbf5, xbf6, xbf7 = (
                    _unpack_bf16x8_to_f32x8(xb0, xb1, xb2, xb3)
                )
                acc[0, r], acc[0, r + 1] = _dot_f32x8_pair(
                    wf0,
                    wf1,
                    wf2,
                    wf3,
                    wf4,
                    wf5,
                    wf6,
                    wf7,
                    xaf0,
                    xaf1,
                    xaf2,
                    xaf3,
                    xaf4,
                    xaf5,
                    xaf6,
                    xaf7,
                    xbf0,
                    xbf1,
                    xbf2,
                    xbf3,
                    xbf4,
                    xbf5,
                    xbf6,
                    xbf7,
                    acc[0, r],
                    acc[0, r + 1],
                )
        else:
            for r in cutlass.range_constexpr(self.rows_per_tile):
                x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r] = _dot_f32x8_f32x8(
                    wf0,
                    wf1,
                    wf2,
                    wf3,
                    wf4,
                    wf5,
                    wf6,
                    wf7,
                    xf0,
                    xf1,
                    xf2,
                    xf3,
                    xf4,
                    xf5,
                    xf6,
                    xf7,
                    acc[0, r],
                )

    @cute.jit
    def _dot_step_multi(
        self,
        acc: cute.Tensor,
        w_buf: cute.Tensor,
        x_ptrs: cute.Tensor,
        byte_off: Int64,
    ):
        wf = cute.make_rmem_tensor((self.cols_per_tile, 8), Float32)
        for c in cutlass.range_constexpr(self.cols_per_tile):
            f0, f1, f2, f3, f4, f5, f6, f7 = _unpack_bf16x8_to_f32x8(
                w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3]
            )
            wf[c, 0], wf[c, 1], wf[c, 2], wf[c, 3] = f0, f1, f2, f3
            wf[c, 4], wf[c, 5], wf[c, 6], wf[c, 7] = f4, f5, f6, f7
        for r in cutlass.range_constexpr(self.rows_per_tile):
            x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + byte_off)
            xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                x0, x1, x2, x3
            )
            for c in cutlass.range_constexpr(0, self.cols_per_tile, 2):
                acc[c, r], acc[c + 1, r] = _dot_f32x8_pair(
                    xf0,
                    xf1,
                    xf2,
                    xf3,
                    xf4,
                    xf5,
                    xf6,
                    xf7,
                    wf[c, 0],
                    wf[c, 1],
                    wf[c, 2],
                    wf[c, 3],
                    wf[c, 4],
                    wf[c, 5],
                    wf[c, 6],
                    wf[c, 7],
                    wf[c + 1, 0],
                    wf[c + 1, 1],
                    wf[c + 1, 2],
                    wf[c + 1, 3],
                    wf[c + 1, 4],
                    wf[c + 1, 5],
                    wf[c + 1, 6],
                    wf[c + 1, 7],
                    acc[c, r],
                    acc[c + 1, r],
                )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        weight: cute.Tensor,
        bias: cute.Tensor,
        output: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        weight_stride: Int64,
        output_stride: Int64,
    ):
        result_dtype = output.element_type
        thread, _, _ = cute.arch.thread_idx()
        cid_raw, _, _ = cute.arch.block_idx()
        tid = Int32(thread)
        cid = Int32(cid_raw)
        warp = tid // Int32(32)
        lane = tid & Int32(31)

        x_base = get_ptr_as_int64(source, Int64(0))
        w_base = get_ptr_as_int64(weight, Int64(0))
        x_row_bytes = x_stride * Int64(2)
        w_row_bytes = weight_stride * Int64(2)

        x_ptrs = cute.make_rmem_tensor((self.rows_per_tile,), Int64)
        for r in cutlass.range_constexpr(self.rows_per_tile):
            tok = cutlass.min(Int32(r), rows - Int32(1))
            x_ptrs[r] = x_base + Int64(tok) * x_row_bytes

        acc = cute.make_rmem_tensor((self.cols_per_tile, self.rows_per_tile), Float32)
        w_ptrs = cute.make_rmem_tensor((self.cols_per_tile,), Int64)
        w_buf = cute.make_rmem_tensor((self.cols_per_tile, 4), Uint32)
        nw_buf = cute.make_rmem_tensor((self.cols_per_tile, 4), Uint32)

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.tile_elems * self.warps,))
        )
        last_flag = storage.last.get_tensor(cute.make_layout((1,)))

        if cutlass.const_expr(self.r == 0):
            start_idx = cid * Int32(self.q)
            end_idx = start_idx + Int32(self.q)
        else:
            start_idx = (
                cid * Int32(self.q + 1)
                if cid < Int32(self.r)
                else Int32(self.r_end) + (cid - Int32(self.r)) * Int32(self.q)
            )
            end_idx = start_idx + (
                Int32(self.q + 1) if cid < Int32(self.r) else Int32(self.q)
            )

        scratch_base = Int64(scratch.toint())
        flags_base = Int64(flags.toint())
        lane_bytes = Int64(lane * 16)

        cur_idx = start_idx
        while cur_idx < end_idx:
            tile = cur_idx // Int32(self.total_chunks)
            tile_base = tile * Int32(self.total_chunks)
            tile_end = tile_base + Int32(self.total_chunks)
            seg_end = cutlass.min(end_idx, tile_end)
            c_start = cur_idx - tile_base
            c_end = seg_end - tile_base

            col_base = tile * Int32(self.cols_per_tile)
            for c in cutlass.range_constexpr(self.cols_per_tile):
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    acc[c, r] = Float32(0.0)

            chunk = c_start + warp
            if cutlass.const_expr(self.cols_per_tile == 1):
                col_c = cutlass.min(col_base, Int32(self.n - 1))
                w_ptr = w_base + Int64(col_c) * w_row_bytes
                if chunk < c_end:
                    off = Int64(chunk) * Int64(512) + lane_bytes
                    w0, w1, w2, w3 = _ld_tc_weight_v4_u32(
                        w_ptr + off, self._is_sm89, self.cache_hint
                    )
                    nxt_ch = chunk + Int32(self.warps)
                    while nxt_ch < c_end:
                        nxt_off = Int64(nxt_ch) * Int64(512) + lane_bytes
                        nw0, nw1, nw2, nw3 = _ld_tc_weight_v4_u32(
                            w_ptr + nxt_off, self._is_sm89, self.cache_hint
                        )
                        self._dot_step_c1(acc, w0, w1, w2, w3, x_ptrs, off)
                        w0, w1, w2, w3 = nw0, nw1, nw2, nw3
                        off = nxt_off
                        nxt_ch = nxt_ch + Int32(self.warps)
                    self._dot_step_c1(acc, w0, w1, w2, w3, x_ptrs, off)
            else:
                for c in cutlass.range_constexpr(self.cols_per_tile):
                    col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                    w_ptrs[c] = w_base + Int64(col_c) * w_row_bytes
                if chunk < c_end:
                    off = Int64(chunk) * Int64(512) + lane_bytes
                    for c in cutlass.range_constexpr(self.cols_per_tile):
                        v0, v1, v2, v3 = _ld_tc_weight_v4_u32(
                            w_ptrs[c] + off, self._is_sm89, self.cache_hint
                        )
                        w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                            v0,
                            v1,
                            v2,
                            v3,
                        )
                    nxt_ch = chunk + Int32(self.warps)
                    while nxt_ch < c_end:
                        nxt_off = Int64(nxt_ch) * Int64(512) + lane_bytes
                        for c in cutlass.range_constexpr(self.cols_per_tile):
                            nv0, nv1, nv2, nv3 = _ld_tc_weight_v4_u32(
                                w_ptrs[c] + nxt_off, self._is_sm89, self.cache_hint
                            )
                            nw_buf[c, 0], nw_buf[c, 1], nw_buf[c, 2], nw_buf[c, 3] = (
                                nv0,
                                nv1,
                                nv2,
                                nv3,
                            )
                        self._dot_step_multi(acc, w_buf, x_ptrs, off)
                        for c in cutlass.range_constexpr(self.cols_per_tile):
                            w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                                nw_buf[c, 0],
                                nw_buf[c, 1],
                                nw_buf[c, 2],
                                nw_buf[c, 3],
                            )
                        off = nxt_off
                        nxt_ch = nxt_ch + Int32(self.warps)
                    self._dot_step_multi(acc, w_buf, x_ptrs, off)

            # In-CTA warp reduction -> SMEM -> parallel tile_elems reduction.
            for c in cutlass.range_constexpr(self.cols_per_tile):
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    wsum = warp_reduce(acc[c, r], _fadd)
                    if lane == Int32(0):
                        partials[(c * self.rows_per_tile + r) * self.warps + warp] = wsum
            cute.arch.sync_threads()

            first_cta = self._owner_cta(tile_base)
            last_cta = self._owner_cta(tile_end - Int32(1))
            contrib = last_cta - first_cta + Int32(1)

            if cutlass.const_expr(self.max_contrib == 1):
                if tid < Int32(self.tile_elems):
                    total = Float32(0.0)
                    pbase = tid * Int32(self.warps)
                    for w in cutlass.range_constexpr(self.warps):
                        total = total + partials[pbase + Int32(w)]
                    c_idx = tid // Int32(self.rows_per_tile)
                    r_idx = tid % Int32(self.rows_per_tile)
                    col_out = col_base + c_idx
                    if col_out < Int32(self.n) and r_idx < rows:
                        if cutlass.const_expr(self.has_bias):
                            total = total + Float32(bias[col_out])
                        output[Int64(r_idx) * output_stride + Int64(col_out)] = (
                            total.to(result_dtype)
                        )
            else:
                if contrib == Int32(1):
                    if tid < Int32(self.tile_elems):
                        total = Float32(0.0)
                        pbase = tid * Int32(self.warps)
                        for w in cutlass.range_constexpr(self.warps):
                            total = total + partials[pbase + Int32(w)]
                        c_idx = tid // Int32(self.rows_per_tile)
                        r_idx = tid % Int32(self.rows_per_tile)
                        col_out = col_base + c_idx
                        if col_out < Int32(self.n) and r_idx < rows:
                            if cutlass.const_expr(self.has_bias):
                                total = total + Float32(bias[col_out])
                            output[Int64(r_idx) * output_stride + Int64(col_out)] = (
                                total.to(result_dtype)
                            )
                else:
                    slot = cid - first_cta
                    sbase = (
                        Int64(tile) * Int64(self.max_contrib) + Int64(slot)
                    ) * Int64(self.tile_elems)
                    if tid < Int32(self.tile_elems):
                        total = Float32(0.0)
                        pbase = tid * Int32(self.warps)
                        for w in cutlass.range_constexpr(self.warps):
                            total = total + partials[pbase + Int32(w)]
                        _st_global_wb_f32(
                            scratch_base + (sbase + Int64(tid)) * Int64(4),
                            total,
                        )
                    cute.arch.sync_threads()
                    flag_addr = flags_base + Int64(tile) * Int64(4)
                    if tid == Int32(0):
                        old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                        last_flag[Int32(0)] = (
                            Uint32(1)
                            if old == Uint32(contrib - Int32(1))
                            else Uint32(0)
                        )
                    cute.arch.sync_threads()
                    if last_flag[Int32(0)] == Uint32(1):
                        if tid < Int32(self.tile_elems):
                            tbase = (
                                Int64(tile)
                                * Int64(self.max_contrib)
                                * Int64(self.tile_elems)
                            )
                            total = Float32(0.0)
                            sp = Int32(0)
                            while sp < contrib:
                                raddr = (
                                    scratch_base
                                    + (
                                        tbase
                                        + Int64(sp) * Int64(self.tile_elems)
                                        + Int64(tid)
                                    )
                                    * Int64(4)
                                )
                                total = total + _ld_global_cg_f32(raddr)
                                sp = sp + Int32(1)
                            c_idx = tid // Int32(self.rows_per_tile)
                            r_idx = tid % Int32(self.rows_per_tile)
                            col_out = col_base + c_idx
                            if col_out < Int32(self.n) and r_idx < rows:
                                if cutlass.const_expr(self.has_bias):
                                    total = total + Float32(bias[col_out])
                                output[
                                    Int64(r_idx) * output_stride + Int64(col_out)
                                ] = total.to(result_dtype)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            _st_global_release_u32(flag_addr, Uint32(0))

            if seg_end < end_idx:
                cute.arch.sync_threads()
            cur_idx = seg_end



@program_cache
def compile_simt_streamk_projection(
    ordinal: int,
    rows_per_tile: int,
    cols_per_tile: int,
    block_threads: int,
    num_ctas: int,
    n: int,
    k: int,
    output_dtype: str,
    bias_dtype: str | None = None,
    cache_hint: str = "stream",
):
    """Compile one wave-exact SM89 SmallNBf16StreamKGemvKernel."""
    y_type = getattr(torch, output_dtype)
    ct_y = Float32 if y_type == torch.float32 else BFloat16
    b_type = torch.bfloat16 if bias_dtype is None else getattr(torch, bias_dtype)
    ct_b = _DTYPES[b_type]
    rows_per_tile = int(rows_per_tile)
    cols_per_tile = int(cols_per_tile)
    block_threads = int(block_threads)
    num_ctas = int(num_ctas)
    cache_hint = str(cache_hint)
    kernel = SmallNBf16StreamKGemvKernel(
        n,
        k,
        bias_dtype is not None,
        rows_per_tile=rows_per_tile,
        cols_per_tile=cols_per_tile,
        block_threads=block_threads,
        num_ctas=num_ctas,
        cache_hint=cache_hint,
    )
    needs_bufs = kernel.max_contrib > 1
    partials_bytes = bf16_simt_streamk_partials_bytes(
        rows_per_tile, n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    flags_bytes = bf16_simt_streamk_flags_bytes(
        n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    workspace_bytes = bf16_simt_streamk_workspace_bytes(
        rows_per_tile, n, k, num_ctas, cols_per_tile=cols_per_tile
    )
    key = (
        rows_per_tile,
        cols_per_tile,
        block_threads,
        num_ctas,
        int(n),
        int(k),
        output_dtype,
        bias_dtype,
        cache_hint,
        target_is_pre_hopper(),
    )
    fake_x = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_w = make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_b = make_ptr(ct_b, 16, cute.AddressSpace.gmem, assumed_align=b_type.itemsize)
    fake_y = make_ptr(ct_y, 16, cute.AddressSpace.gmem, assumed_align=y_type.itemsize)
    fake_sc = make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16)
    fake_fl = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            fake_x,
            fake_w,
            fake_b,
            fake_y,
            fake_sc,
            fake_fl,
            Int32(1),
            Int64(k),
            Int64(k),
            Int64(n),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.bf16_projection.simt_streamk", 2, key
            ),
        )

    def run(x, weight, out, bias=None, *, scratch=None, flags=None, alpha=1.0):
        del alpha
        with torch.cuda.device(ordinal):
            stream = current_cuda_stream()
            if needs_bufs:
                if scratch is None:
                    scratch = torch.empty(
                        workspace_bytes, dtype=torch.uint8, device=x.device
                    )
                if flags is None:
                    scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                    flags = scratch_u8[
                        partials_bytes : partials_bytes + flags_bytes
                    ].view(torch.uint32)
                    zero_u32_async(flags, stream)
                sc_ptr = make_ptr(
                    Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                )
                fl_ptr = make_ptr(
                    Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            else:
                sc_ptr = make_ptr(
                    Float32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
                fl_ptr = make_ptr(
                    Uint32, out.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
                )
            run_compiled(
                raw,
                (
                    make_ptr(
                        BFloat16, x.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                    ),
                    make_ptr(
                        BFloat16,
                        weight.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=16,
                    ),
                    _pointer(x if bias is None else bias),
                    make_ptr(
                        ct_y,
                        out.data_ptr(),
                        cute.AddressSpace.gmem,
                        assumed_align=y_type.itemsize,
                    ),
                    sc_ptr,
                    fl_ptr,
                    Int32(x.shape[0]),
                    Int64(x.stride(0)),
                    Int64(weight.stride(0)),
                    Int64(out.stride(0)),
                    stream,
                ),
            )

    run.use_dsmem = False
    return attach_programs(run, raw)
