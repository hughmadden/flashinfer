"""Zero-split-K SM89 MXFP8 A16 Multi-Row SIMT GEMV for decode (M <= 16).

Streams packed E4M3 weights + UE8M0 block scales (swizzled ``F8_128x4`` or
linear 3D ``scale_rows``) directly from global memory using 2-stage
software-pipelined 16-byte (or 8-byte for short K) loads, dequantizes directly
to FP32 via SM89 native ``cvt.rn.f16x2.e4m3x2`` + ``cvt.f32.f16`` + non-FTZ
``mul.rn.f32`` (zero ``vote.sync``, zero branches, skipping BF16 repack), and
reuses every loaded weight vector across up to 16 live BF16 activation rows.

Because each CTA owns 1, 2, or 4 output rows with ``split_k = 1``, narrow-N
shapes like ``shared_gu (576x5120)`` launch 576 / 288 / 144 CTAs across 114
SMs with ZERO global scratch, ZERO atomic arrival barriers, and ZERO flags.
Single-warp CTAs (``block_threads = 32``) additionally eliminate shared memory
and ``__syncthreads()`` completely.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass import BFloat16, Float32, Int32, Int64, Uint8, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile, run_compiled
from b12x._lib.intrinsics.conversion import (
    e4m3x8_scaled_to_f32x8_sm89,
    ue8m0_to_f32_sm89,
)
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import (
    cuda_stream_from_int_or_current,
    current_cuda_stream,
    zero_u32_async,
)
from b12x._lib.utils.pointers import make_ptr

from ..bf16_gemv._tensor_core import (
    _atomic_add_gpu_u32,
    _ld_act_nc_v4_u32,
    _ld_global_cg_f32,
    _st_global_release_u32,
    _st_global_wb_f32,
    sm89_w11a_gemv_enabled,
)
from ._mxfp8_tc_gemv import (
    _f8_128x4_row_base,
    _ld_global_nc_u8,
    _ld_weight_v4_u32,
)

MXFP8_SIMT_GEMV_MAX_ROWS = 16


def mxfp8_simt_gemv_persistent_flags_enabled() -> bool:
    """Return True when MXFP8 SIMT Stream-K supports per-call self-resetting zero flags.

    The kernel self-resets ``flags[tile] = 0`` via ``st.global.release.gpu.u32``
    before exit, so binding a dedicated per-call pre-zeroed flags buffer eliminates
    per-launch ``zero_u32_async`` (``cudaMemsetAsync``) graph nodes without aliasing
    across concurrent calls sharing a ``Plan(shared=True)``.
    """
    return True


def _fadd(a, b):
    return a + b


@dsl_user_op
def _ld_global_nc_stream_v2_u32(addr: Int64, *, loc=None, ip=None):
    """8-byte streaming weight load (no L1 allocate, 128B L2 fetch)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::no_allocate.L2::128B.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def _ld_global_cs_v2_u32(addr: Int64, *, loc=None, ip=None):
    """8-byte cache-streaming weight load (``ld.global.cs.v2.u32``)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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
def _ld_global_nc_evict_v2_u32(addr: Int64, *, loc=None, ip=None):
    """8-byte evict-first weight load (``L1::evict_first.L2::128B``)."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.nc.L1::evict_first.L2::128B.v2.u32 {$0, $1}, [$2];",
        "=r,=r,l",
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


@cute.jit
def _ld_weight_v2_u32(addr: Int64, cache_hint: cutlass.Constexpr[str] = "stream"):
    if cutlass.const_expr(cache_hint == "nc"):
        v0, v1 = ld_global_nc_v2_u32(addr)
    elif cutlass.const_expr(cache_hint == "cs"):
        v0, v1 = _ld_global_cs_v2_u32(addr)
    elif cutlass.const_expr(cache_hint == "evict"):
        v0, v1 = _ld_global_nc_evict_v2_u32(addr)
    else:
        v0, v1 = _ld_global_nc_stream_v2_u32(addr)
    return v0, v1


@cute.jit
def _unpack_bf16x8_to_f32x8(v0: Uint32, v1: Uint32, v2: Uint32, v3: Uint32):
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
def _dot8(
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
    acc: Float32,
) -> Float32:
    res = acc
    res = res + a0 * b0
    res = res + a1 * b1
    res = res + a2 * b2
    res = res + a3 * b3
    res = res + a4 * b4
    res = res + a5 * b5
    res = res + a6 * b6
    res = res + a7 * b7
    return res


@cute.jit
def _dot8_pair(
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
def _scale_off(idx: Int32, shift: cutlass.Constexpr[int], s_kb_stride: Int64) -> Int64:
    g = idx >> Int32(shift)
    return Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))


class SmallNMxfp8GemvKernel:
    """Zero-split-K SM89 MXFP8 A16 multi-row SIMT GEMV (1/2/4 cols/CTA, M <= 16)."""

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        rows_per_tile: int = 8,
        cols_per_cta: int = 1,
        block_threads: int = 64,
        cache_hint: str = "stream",
        w11a: bool = True,
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        if self.in_features <= 0 or self.in_features % 16 != 0 or self.in_features > self.k:
            raise ValueError(
                "MXFP8 SIMT GEMV requires positive 16-aligned in_features <= padded_k"
            )
        if self.k % 32 != 0:
            raise ValueError("MXFP8 SIMT GEMV requires padded_k divisible by 32")
        if rows_per_tile not in (1, 2, 4, 8, 16):
            raise ValueError(
                f"MXFP8 SIMT GEMV supports rows_per_tile in (1, 2, 4, 8, 16), got {rows_per_tile}"
            )
        if cols_per_cta not in (1, 2, 4):
            raise ValueError(
                f"MXFP8 SIMT GEMV supports cols_per_cta in (1, 2, 4), got {cols_per_cta}"
            )
        if block_threads not in (32, 64, 128, 160, 256, 320):
            raise ValueError(
                f"MXFP8 SIMT GEMV supports block_threads in (32, 64, 128, 160, 256, 320), got {block_threads}"
            )
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.rows_per_tile = int(rows_per_tile)
        self.cols_per_cta = int(cols_per_cta)
        self.block_threads = int(block_threads)
        self.warps = self.block_threads // 32
        self.cache_hint = str(cache_hint)
        self._w11a = bool(w11a) and target_is_pre_hopper()
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        # For short K (e.g. shared_down K=288 -> 18 x 16B vectors < 32 lanes,
        # or engram_wkv K=768 with blk=32 -> 48 % 32 != 0 while 96 % 32 == 0),
        # 8-byte loads eliminate idle tail lanes on the final iteration.
        self.use_v2 = (self.in_features // 16) < self.block_threads or (
            self._w11a
            and self.in_features <= 1024
            and (self.in_features // 16) % self.block_threads != 0
            and (self.in_features // 8) % self.block_threads == 0
        )
        self.num_vecs = (
            self.in_features // 8 if self.use_v2 else self.in_features // 16
        )

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        row_tiles = (Int64(rows) + Int64(self.rows_per_tile - 1)) // Int64(
            self.rows_per_tile
        )
        self.kernel(
            x,
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            rows,
            x_stride_elems,
            s_is_linear,
        ).launch(
            grid=(
                (self.n + self.cols_per_cta - 1) // self.cols_per_cta,
                Int32(row_tiles),
                1,
            ),
            block=(self.block_threads, 1, 1),
            stream=stream,
        )

    @cute.jit
    def _compute_8w_c1(
        self,
        acc: cute.Tensor,
        p0: Uint32,
        p1: Uint32,
        sc: Float32,
        x_tile_base: Int64,
        x_row_bytes: Int64,
        x_byte_off: Int64,
        rem_rows: Int32,
    ):
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = e4m3x8_scaled_to_f32x8_sm89(
            p0, p1, sc
        )
        cur_x = x_tile_base + x_byte_off
        for r in cutlass.range_constexpr(self.rows_per_tile):
            if Int32(r) < rem_rows:
                x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r] = _dot8(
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
    def _compute_8w_multi(
        self,
        acc: cute.Tensor,
        p_buf: cute.Tensor,
        sc_buf: cute.Tensor,
        half: cutlass.Constexpr[int],
        x_tile_base: Int64,
        x_row_bytes: Int64,
        x_byte_off: Int64,
        rem_rows: Int32,
    ):
        lo_i = 0 if cutlass.const_expr(half == 0) else 2
        hi_i = 1 if cutlass.const_expr(half == 0) else 3
        if cutlass.const_expr(self.cols_per_cta == 2):
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[0, lo_i], p_buf[0, hi_i], sc_buf[0]
                )
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[1, lo_i], p_buf[1, hi_i], sc_buf[1]
                )
            )
            cur_x = x_tile_base + x_byte_off
            for r in cutlass.range_constexpr(self.rows_per_tile):
                if Int32(r) < rem_rows:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    acc[0, r] = _dot8(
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
                    acc[1, r] = _dot8(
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
            cur_x = x_tile_base + x_byte_off
            for r in cutlass.range_constexpr(self.rows_per_tile):
                if Int32(r) < rem_rows:
                    x0, x1, x2, x3 = ld_global_nc_v4_u32(cur_x)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = (
                            e4m3x8_scaled_to_f32x8_sm89(
                                p_buf[c, lo_i], p_buf[c, hi_i], sc_buf[c]
                            )
                        )
                        acc[c, r] = _dot8(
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
    def _compute_8w_c1_w11a(
        self,
        acc: cute.Tensor,
        p0: Uint32,
        p1: Uint32,
        sc: Float32,
        x_ptrs: cute.Tensor,
        x_byte_off: Int64,
    ):
        wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7 = e4m3x8_scaled_to_f32x8_sm89(
            p0, p1, sc
        )
        if cutlass.const_expr(self.rows_per_tile == 1):
            x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[0] + x_byte_off)
            xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                x0, x1, x2, x3
            )
            acc[0, 0] = _dot8(
                wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7,
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                acc[0, 0],
            )
        else:
            for rp in cutlass.range_constexpr(self.rows_per_tile // 2):
                r0 = rp * 2
                r1 = r0 + 1
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r0] + x_byte_off)
                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r1] + x_byte_off)
                xaf0, xaf1, xaf2, xaf3, xaf4, xaf5, xaf6, xaf7 = (
                    _unpack_bf16x8_to_f32x8(xa0, xa1, xa2, xa3)
                )
                xbf0, xbf1, xbf2, xbf3, xbf4, xbf5, xbf6, xbf7 = (
                    _unpack_bf16x8_to_f32x8(xb0, xb1, xb2, xb3)
                )
                acc[0, r0], acc[0, r1] = _dot8_pair(
                    wf0, wf1, wf2, wf3, wf4, wf5, wf6, wf7,
                    xaf0, xaf1, xaf2, xaf3, xaf4, xaf5, xaf6, xaf7,
                    xbf0, xbf1, xbf2, xbf3, xbf4, xbf5, xbf6, xbf7,
                    acc[0, r0],
                    acc[0, r1],
                )

    @cute.jit
    def _compute_8w_multi_w11a(
        self,
        acc: cute.Tensor,
        p_buf: cute.Tensor,
        sc_buf: cute.Tensor,
        half: cutlass.Constexpr[int],
        x_ptrs: cute.Tensor,
        x_byte_off: Int64,
    ):
        lo_i = 0 if cutlass.const_expr(half == 0) else 2
        hi_i = 1 if cutlass.const_expr(half == 0) else 3
        if cutlass.const_expr(self.cols_per_cta == 2):
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[0, lo_i], p_buf[0, hi_i], sc_buf[0]
                )
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[1, lo_i], p_buf[1, hi_i], sc_buf[1]
                )
            )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_byte_off)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r], acc[1, r] = _dot8_pair(
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                    w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                    w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                    acc[0, r],
                    acc[1, r],
                )
        elif cutlass.const_expr(self.rows_per_tile <= 8):
            # Hoist all 4 column dequants outside the M-row loop (eliminates
            # 8x redundant E4M3->FP32 conversions at M=8 while reusing each
            # unpacked activation vector across all 4 columns).
            w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[0, lo_i], p_buf[0, hi_i], sc_buf[0]
                )
            )
            w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[1, lo_i], p_buf[1, hi_i], sc_buf[1]
                )
            )
            w2f0, w2f1, w2f2, w2f3, w2f4, w2f5, w2f6, w2f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[2, lo_i], p_buf[2, hi_i], sc_buf[2]
                )
            )
            w3f0, w3f1, w3f2, w3f3, w3f4, w3f5, w3f6, w3f7 = (
                e4m3x8_scaled_to_f32x8_sm89(
                    p_buf[3, lo_i], p_buf[3, hi_i], sc_buf[3]
                )
            )
            for r in cutlass.range_constexpr(self.rows_per_tile):
                x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_byte_off)
                xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                    x0, x1, x2, x3
                )
                acc[0, r], acc[1, r] = _dot8_pair(
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                    w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                    w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                    acc[0, r],
                    acc[1, r],
                )
                acc[2, r], acc[3, r] = _dot8_pair(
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
                    e4m3x8_scaled_to_f32x8_sm89(
                        p_buf[c0, lo_i], p_buf[c0, hi_i], sc_buf[c0]
                    )
                )
                w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7 = (
                    e4m3x8_scaled_to_f32x8_sm89(
                        p_buf[c1, lo_i], p_buf[c1, hi_i], sc_buf[c1]
                    )
                )
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    x0, x1, x2, x3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_byte_off)
                    xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7 = _unpack_bf16x8_to_f32x8(
                        x0, x1, x2, x3
                    )
                    acc[c0, r], acc[c1, r] = _dot8_pair(
                        xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                        w0f0, w0f1, w0f2, w0f3, w0f4, w0f5, w0f6, w0f7,
                        w1f0, w1f1, w1f2, w1f3, w1f4, w1f5, w1f6, w1f7,
                        acc[c0, r],
                        acc[c1, r],
                    )

    @cute.kernel
    def kernel(
        self,
        x: cute.Pointer,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Tensor,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        col_tile, row_tile, _ = cute.arch.block_idx()
        tid = Int32(thread)
        col_base = Int32(col_tile) * Int32(self.cols_per_cta)
        first_row = Int64(row_tile) * Int64(self.rows_per_tile)
        rem_rows = Int32(rows) - Int32(first_row)

        x_base = Int64(x.toint())
        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_row_bytes = x_stride_elems * Int64(2)
        x_tile_base = x_base + first_row * x_row_bytes

        s_kb_stride = Int64(512)
        if s_is_linear != Int32(0):
            s_kb_stride = Int64(4)

        acc = cute.make_rmem_tensor((self.cols_per_cta, self.rows_per_tile), Float32)
        for c in cutlass.range_constexpr(self.cols_per_cta):
            for r in cutlass.range_constexpr(self.rows_per_tile):
                acc[c, r] = Float32(0.0)

        num_vecs = Int32(self.num_vecs)
        if cutlass.const_expr(self._w11a):
            x_ptrs = cute.make_rmem_tensor((self.rows_per_tile,), Int64)
            for r in cutlass.range_constexpr(self.rows_per_tile):
                row_r = cutlass.min(first_row + Int64(r), Int64(rows - Int32(1)))
                x_ptrs[r] = x_base + row_r * x_row_bytes
            exact_div = self.num_vecs % self.block_threads == 0
            steps = self.num_vecs // self.block_threads
            if cutlass.const_expr(self.cols_per_cta == 1):
                w_row_ptr = w_base + Int64(col_base) * Int64(self.k)
                s_row_ptr = s_base + _f8_128x4_row_base(col_base, self.k_blocks4)
                if s_is_linear != Int32(0):
                    s_row_ptr = s_base + Int64(col_base) * Int64(self.sf_k)
                if cutlass.const_expr(self.use_v2):
                    if cutlass.const_expr(exact_div and steps == 1):
                        p0, p1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(tid) * Int64(8), self.cache_hint
                        )
                        sb = _ld_global_nc_u8(
                            s_row_ptr + _scale_off(tid, 2, s_kb_stride)
                        )
                        sc = ue8m0_to_f32_sm89(sb)
                        self._compute_8w_c1_w11a(
                            acc, p0, p1, sc, x_ptrs, Int64(tid) * Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps == 2):
                        idx0 = tid
                        idx1 = tid + Int32(self.block_threads)
                        a0, a1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(idx0) * Int64(8), self.cache_hint
                        )
                        sa = _ld_global_nc_u8(
                            s_row_ptr + _scale_off(idx0, 2, s_kb_stride)
                        )
                        b0, b1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(idx1) * Int64(8), self.cache_hint
                        )
                        sb = _ld_global_nc_u8(
                            s_row_ptr + _scale_off(idx1, 2, s_kb_stride)
                        )
                        self._compute_8w_c1_w11a(
                            acc, a0, a1, ue8m0_to_f32_sm89(sa), x_ptrs, Int64(idx0) * Int64(16)
                        )
                        self._compute_8w_c1_w11a(
                            acc, b0, b1, ue8m0_to_f32_sm89(sb), x_ptrs, Int64(idx1) * Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps <= 6):
                        i0 = tid
                        i1 = tid + Int32(self.block_threads)
                        c0, c1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(i0) * Int64(8), self.cache_hint
                        )
                        cs = _ld_global_nc_u8(s_row_ptr + _scale_off(i0, 2, s_kb_stride))
                        n0, n1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(i1) * Int64(8), self.cache_hint
                        )
                        ns = _ld_global_nc_u8(s_row_ptr + _scale_off(i1, 2, s_kb_stride))
                        for s in cutlass.range_constexpr(steps):
                            idx_s = tid + Int32(s * self.block_threads)
                            if cutlass.const_expr(s + 2 < steps):
                                idx_f = tid + Int32((s + 2) * self.block_threads)
                                f0, f1 = _ld_weight_v2_u32(
                                    w_row_ptr + Int64(idx_f) * Int64(8), self.cache_hint
                                )
                                fs = _ld_global_nc_u8(
                                    s_row_ptr + _scale_off(idx_f, 2, s_kb_stride)
                                )
                            self._compute_8w_c1_w11a(
                                acc,
                                c0,
                                c1,
                                ue8m0_to_f32_sm89(cs),
                                x_ptrs,
                                Int64(idx_s) * Int64(16),
                            )
                            if cutlass.const_expr(s + 2 < steps):
                                c0, c1, cs = n0, n1, ns
                                n0, n1, ns = f0, f1, fs
                            elif cutlass.const_expr(s + 1 < steps):
                                c0, c1, cs = n0, n1, ns
                    else:
                        if tid < num_vecs:
                            idx = tid
                            p0, p1 = _ld_weight_v2_u32(
                                w_row_ptr + Int64(idx) * Int64(8), self.cache_hint
                            )
                            sb = _ld_global_nc_u8(
                                s_row_ptr + _scale_off(idx, 2, s_kb_stride)
                            )
                            nxt = idx + Int32(self.block_threads)
                            while nxt < num_vecs:
                                np0, np1 = _ld_weight_v2_u32(
                                    w_row_ptr + Int64(nxt) * Int64(8), self.cache_hint
                                )
                                nsb = _ld_global_nc_u8(
                                    s_row_ptr + _scale_off(nxt, 2, s_kb_stride)
                                )
                                self._compute_8w_c1_w11a(
                                    acc,
                                    p0,
                                    p1,
                                    ue8m0_to_f32_sm89(sb),
                                    x_ptrs,
                                    Int64(idx) * Int64(16),
                                )
                                p0, p1, sb = np0, np1, nsb
                                idx = nxt
                                nxt = nxt + Int32(self.block_threads)
                            self._compute_8w_c1_w11a(
                                acc,
                                p0,
                                p1,
                                ue8m0_to_f32_sm89(sb),
                                x_ptrs,
                                Int64(idx) * Int64(16),
                            )
                else:
                    if cutlass.const_expr(exact_div and steps == 1):
                        p0, p1, p2, p3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(tid) * Int64(16), True, self.cache_hint
                        )
                        sb = _ld_global_nc_u8(
                            s_row_ptr + _scale_off(tid, 1, s_kb_stride)
                        )
                        sc = ue8m0_to_f32_sm89(sb)
                        x_off0 = Int64(tid) * Int64(32)
                        self._compute_8w_c1_w11a(acc, p0, p1, sc, x_ptrs, x_off0)
                        self._compute_8w_c1_w11a(
                            acc, p2, p3, sc, x_ptrs, x_off0 + Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps == 2):
                        i0 = tid
                        i1 = tid + Int32(self.block_threads)
                        a0, a1, a2, a3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(i0) * Int64(16), True, self.cache_hint
                        )
                        sa = _ld_global_nc_u8(s_row_ptr + _scale_off(i0, 1, s_kb_stride))
                        b0, b1, b2, b3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(i1) * Int64(16), True, self.cache_hint
                        )
                        sb = _ld_global_nc_u8(s_row_ptr + _scale_off(i1, 1, s_kb_stride))
                        sca = ue8m0_to_f32_sm89(sa)
                        xo0 = Int64(i0) * Int64(32)
                        self._compute_8w_c1_w11a(acc, a0, a1, sca, x_ptrs, xo0)
                        self._compute_8w_c1_w11a(acc, a2, a3, sca, x_ptrs, xo0 + Int64(16))
                        scb = ue8m0_to_f32_sm89(sb)
                        xo1 = Int64(i1) * Int64(32)
                        self._compute_8w_c1_w11a(acc, b0, b1, scb, x_ptrs, xo1)
                        self._compute_8w_c1_w11a(acc, b2, b3, scb, x_ptrs, xo1 + Int64(16))
                    elif cutlass.const_expr(exact_div and steps <= 6):
                        i0 = tid
                        i1 = tid + Int32(self.block_threads)
                        c0, c1, c2, c3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(i0) * Int64(16), True, self.cache_hint
                        )
                        cs = _ld_global_nc_u8(s_row_ptr + _scale_off(i0, 1, s_kb_stride))
                        n0, n1, n2, n3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(i1) * Int64(16), True, self.cache_hint
                        )
                        ns = _ld_global_nc_u8(s_row_ptr + _scale_off(i1, 1, s_kb_stride))
                        for s in cutlass.range_constexpr(steps):
                            idx_s = tid + Int32(s * self.block_threads)
                            if cutlass.const_expr(s + 2 < steps):
                                idx_f = tid + Int32((s + 2) * self.block_threads)
                                f0, f1, f2, f3 = _ld_weight_v4_u32(
                                    w_row_ptr + Int64(idx_f) * Int64(16),
                                    True,
                                    self.cache_hint,
                                )
                                fs = _ld_global_nc_u8(
                                    s_row_ptr + _scale_off(idx_f, 1, s_kb_stride)
                                )
                            sc = ue8m0_to_f32_sm89(cs)
                            xo = Int64(idx_s) * Int64(32)
                            self._compute_8w_c1_w11a(acc, c0, c1, sc, x_ptrs, xo)
                            self._compute_8w_c1_w11a(
                                acc, c2, c3, sc, x_ptrs, xo + Int64(16)
                            )
                            if cutlass.const_expr(s + 2 < steps):
                                c0, c1, c2, c3, cs = n0, n1, n2, n3, ns
                                n0, n1, n2, n3, ns = f0, f1, f2, f3, fs
                            elif cutlass.const_expr(s + 1 < steps):
                                c0, c1, c2, c3, cs = n0, n1, n2, n3, ns
                    else:
                        if tid < num_vecs:
                            idx = tid
                            p0, p1, p2, p3 = _ld_weight_v4_u32(
                                w_row_ptr + Int64(idx) * Int64(16),
                                True,
                                self.cache_hint,
                            )
                            sb = _ld_global_nc_u8(
                                s_row_ptr + _scale_off(idx, 1, s_kb_stride)
                            )
                            nxt = idx + Int32(self.block_threads)
                            while nxt < num_vecs:
                                np0, np1, np2, np3 = _ld_weight_v4_u32(
                                    w_row_ptr + Int64(nxt) * Int64(16),
                                    True,
                                    self.cache_hint,
                                )
                                nsb = _ld_global_nc_u8(
                                    s_row_ptr + _scale_off(nxt, 1, s_kb_stride)
                                )
                                sc = ue8m0_to_f32_sm89(sb)
                                x_off0 = Int64(idx) * Int64(32)
                                self._compute_8w_c1_w11a(
                                    acc, p0, p1, sc, x_ptrs, x_off0
                                )
                                self._compute_8w_c1_w11a(
                                    acc, p2, p3, sc, x_ptrs, x_off0 + Int64(16)
                                )
                                p0, p1, p2, p3, sb = np0, np1, np2, np3, nsb
                                idx = nxt
                                nxt = nxt + Int32(self.block_threads)
                            sc = ue8m0_to_f32_sm89(sb)
                            x_off0 = Int64(idx) * Int64(32)
                            self._compute_8w_c1_w11a(acc, p0, p1, sc, x_ptrs, x_off0)
                            self._compute_8w_c1_w11a(
                                acc, p2, p3, sc, x_ptrs, x_off0 + Int64(16)
                            )
            else:
                w_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
                s_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
                for c in cutlass.range_constexpr(self.cols_per_cta):
                    col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                    w_ptrs[c] = w_base + Int64(col_c) * Int64(self.k)
                    sr = s_base + _f8_128x4_row_base(col_c, self.k_blocks4)
                    if s_is_linear != Int32(0):
                        sr = s_base + Int64(col_c) * Int64(self.sf_k)
                    s_ptrs[c] = sr
                p_words = 2 if self.use_v2 else 4
                p_buf = cute.make_rmem_tensor((self.cols_per_cta, p_words), Uint32)
                np_buf = cute.make_rmem_tensor((self.cols_per_cta, p_words), Uint32)
                sb_buf = cute.make_rmem_tensor((self.cols_per_cta,), Uint32)
                nsb_buf = cute.make_rmem_tensor((self.cols_per_cta,), Uint32)
                sc_buf = cute.make_rmem_tensor((self.cols_per_cta,), Float32)
                if cutlass.const_expr(self.use_v2):
                    if cutlass.const_expr(exact_div and steps == 1):
                        s_off = _scale_off(tid, 2, s_kb_stride)
                        w_off = Int64(tid) * Int64(8)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1 = _ld_weight_v2_u32(
                                w_ptrs[c] + w_off, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1] = p0, p1
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        self._compute_8w_multi_w11a(
                            acc, p_buf, sc_buf, 0, x_ptrs, Int64(tid) * Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps == 2):
                        i0 = tid
                        i1 = tid + Int32(self.block_threads)
                        s0_off = _scale_off(i0, 2, s_kb_stride)
                        s1_off = _scale_off(i1, 2, s_kb_stride)
                        w0_off = Int64(i0) * Int64(8)
                        w1_off = Int64(i1) * Int64(8)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1 = _ld_weight_v2_u32(
                                w_ptrs[c] + w0_off, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1] = p0, p1
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s0_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            np0, np1 = _ld_weight_v2_u32(
                                w_ptrs[c] + w1_off, self.cache_hint
                            )
                            np_buf[c, 0], np_buf[c, 1] = np0, np1
                            nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s1_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        self._compute_8w_multi_w11a(
                            acc, p_buf, sc_buf, 0, x_ptrs, Int64(i0) * Int64(16)
                        )
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(nsb_buf[c])
                        self._compute_8w_multi_w11a(
                            acc, np_buf, sc_buf, 0, x_ptrs, Int64(i1) * Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps <= 6):
                        s0_off = _scale_off(tid, 2, s_kb_stride)
                        w0_off = Int64(tid) * Int64(8)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1 = _ld_weight_v2_u32(
                                w_ptrs[c] + w0_off, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1] = p0, p1
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s0_off)
                        for s in cutlass.range_constexpr(steps):
                            idx_s = tid + Int32(s * self.block_threads)
                            if cutlass.const_expr(s + 1 < steps):
                                idx_n = tid + Int32((s + 1) * self.block_threads)
                                ns_off = _scale_off(idx_n, 2, s_kb_stride)
                                nw_off = Int64(idx_n) * Int64(8)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    np0, np1 = _ld_weight_v2_u32(
                                        w_ptrs[c] + nw_off, self.cache_hint
                                    )
                                    np_buf[c, 0], np_buf[c, 1] = np0, np1
                                    nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 0, x_ptrs, Int64(idx_s) * Int64(16)
                            )
                            if cutlass.const_expr(s + 1 < steps):
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    p_buf[c, 0], p_buf[c, 1] = (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                    )
                                    sb_buf[c] = nsb_buf[c]
                    else:
                        if tid < num_vecs:
                            idx = tid
                            s_off = _scale_off(idx, 2, s_kb_stride)
                            w_off = Int64(idx) * Int64(8)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                p0, p1 = _ld_weight_v2_u32(
                                    w_ptrs[c] + w_off, self.cache_hint
                                )
                                p_buf[c, 0], p_buf[c, 1] = p0, p1
                                sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                            nxt = idx + Int32(self.block_threads)
                            while nxt < num_vecs:
                                ns_off = _scale_off(nxt, 2, s_kb_stride)
                                nw_off = Int64(nxt) * Int64(8)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    np0, np1 = _ld_weight_v2_u32(
                                        w_ptrs[c] + nw_off, self.cache_hint
                                    )
                                    np_buf[c, 0], np_buf[c, 1] = np0, np1
                                    nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                                self._compute_8w_multi_w11a(
                                    acc,
                                    p_buf,
                                    sc_buf,
                                    0,
                                    x_ptrs,
                                    Int64(idx) * Int64(16),
                                )
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    p_buf[c, 0], p_buf[c, 1] = (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                    )
                                    sb_buf[c] = nsb_buf[c]
                                idx = nxt
                                nxt = nxt + Int32(self.block_threads)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 0, x_ptrs, Int64(idx) * Int64(16)
                            )
                else:
                    if cutlass.const_expr(exact_div and steps == 1):
                        s_off = _scale_off(tid, 1, s_kb_stride)
                        w_off = Int64(tid) * Int64(16)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1, p2, p3 = _ld_weight_v4_u32(
                                w_ptrs[c] + w_off, True, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                                p0, p1, p2, p3,
                            )
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        xo = Int64(tid) * Int64(32)
                        self._compute_8w_multi_w11a(acc, p_buf, sc_buf, 0, x_ptrs, xo)
                        self._compute_8w_multi_w11a(
                            acc, p_buf, sc_buf, 1, x_ptrs, xo + Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps == 2):
                        i0 = tid
                        i1 = tid + Int32(self.block_threads)
                        s0_off = _scale_off(i0, 1, s_kb_stride)
                        s1_off = _scale_off(i1, 1, s_kb_stride)
                        w0_off = Int64(i0) * Int64(16)
                        w1_off = Int64(i1) * Int64(16)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1, p2, p3 = _ld_weight_v4_u32(
                                w_ptrs[c] + w0_off, True, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                                p0, p1, p2, p3,
                            )
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s0_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            np0, np1, np2, np3 = _ld_weight_v4_u32(
                                w_ptrs[c] + w1_off, True, self.cache_hint
                            )
                            np_buf[c, 0], np_buf[c, 1], np_buf[c, 2], np_buf[c, 3] = (
                                np0, np1, np2, np3,
                            )
                            nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s1_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        xo0 = Int64(i0) * Int64(32)
                        self._compute_8w_multi_w11a(acc, p_buf, sc_buf, 0, x_ptrs, xo0)
                        self._compute_8w_multi_w11a(
                            acc, p_buf, sc_buf, 1, x_ptrs, xo0 + Int64(16)
                        )
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(nsb_buf[c])
                        xo1 = Int64(i1) * Int64(32)
                        self._compute_8w_multi_w11a(acc, np_buf, sc_buf, 0, x_ptrs, xo1)
                        self._compute_8w_multi_w11a(
                            acc, np_buf, sc_buf, 1, x_ptrs, xo1 + Int64(16)
                        )
                    elif cutlass.const_expr(exact_div and steps <= 6):
                        s0_off = _scale_off(tid, 1, s_kb_stride)
                        w0_off = Int64(tid) * Int64(16)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p0, p1, p2, p3 = _ld_weight_v4_u32(
                                w_ptrs[c] + w0_off, True, self.cache_hint
                            )
                            p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                                p0, p1, p2, p3,
                            )
                            sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s0_off)
                        for s in cutlass.range_constexpr(steps):
                            idx_s = tid + Int32(s * self.block_threads)
                            if cutlass.const_expr(s + 1 < steps):
                                idx_n = tid + Int32((s + 1) * self.block_threads)
                                ns_off = _scale_off(idx_n, 1, s_kb_stride)
                                nw_off = Int64(idx_n) * Int64(16)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    np0, np1, np2, np3 = _ld_weight_v4_u32(
                                        w_ptrs[c] + nw_off, True, self.cache_hint
                                    )
                                    (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                        np_buf[c, 2],
                                        np_buf[c, 3],
                                    ) = (np0, np1, np2, np3)
                                    nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                            xo = Int64(idx_s) * Int64(32)
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 0, x_ptrs, xo
                            )
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 1, x_ptrs, xo + Int64(16)
                            )
                            if cutlass.const_expr(s + 1 < steps):
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    (
                                        p_buf[c, 0],
                                        p_buf[c, 1],
                                        p_buf[c, 2],
                                        p_buf[c, 3],
                                    ) = (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                        np_buf[c, 2],
                                        np_buf[c, 3],
                                    )
                                    sb_buf[c] = nsb_buf[c]
                    else:
                        if tid < num_vecs:
                            idx = tid
                            s_off = _scale_off(idx, 1, s_kb_stride)
                            w_off = Int64(idx) * Int64(16)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                p0, p1, p2, p3 = _ld_weight_v4_u32(
                                    w_ptrs[c] + w_off, True, self.cache_hint
                                )
                                p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                                    p0, p1, p2, p3,
                                )
                                sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                            nxt = idx + Int32(self.block_threads)
                            while nxt < num_vecs:
                                ns_off = _scale_off(nxt, 1, s_kb_stride)
                                nw_off = Int64(nxt) * Int64(16)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    np0, np1, np2, np3 = _ld_weight_v4_u32(
                                        w_ptrs[c] + nw_off, True, self.cache_hint
                                    )
                                    (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                        np_buf[c, 2],
                                        np_buf[c, 3],
                                    ) = (np0, np1, np2, np3)
                                    nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                                x_off0 = Int64(idx) * Int64(32)
                                self._compute_8w_multi_w11a(
                                    acc, p_buf, sc_buf, 0, x_ptrs, x_off0
                                )
                                self._compute_8w_multi_w11a(
                                    acc, p_buf, sc_buf, 1, x_ptrs, x_off0 + Int64(16)
                                )
                                for c in cutlass.range_constexpr(self.cols_per_cta):
                                    (
                                        p_buf[c, 0],
                                        p_buf[c, 1],
                                        p_buf[c, 2],
                                        p_buf[c, 3],
                                    ) = (
                                        np_buf[c, 0],
                                        np_buf[c, 1],
                                        np_buf[c, 2],
                                        np_buf[c, 3],
                                    )
                                    sb_buf[c] = nsb_buf[c]
                                idx = nxt
                                nxt = nxt + Int32(self.block_threads)
                            for c in cutlass.range_constexpr(self.cols_per_cta):
                                sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                            x_off0 = Int64(idx) * Int64(32)
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 0, x_ptrs, x_off0
                            )
                            self._compute_8w_multi_w11a(
                                acc, p_buf, sc_buf, 1, x_ptrs, x_off0 + Int64(16)
                            )
        elif cutlass.const_expr(self.cols_per_cta == 1):
            w_row_ptr = w_base + Int64(col_base) * Int64(self.k)
            s_row_ptr = s_base + _f8_128x4_row_base(col_base, self.k_blocks4)
            if s_is_linear != Int32(0):
                s_row_ptr = s_base + Int64(col_base) * Int64(self.sf_k)
            if tid < num_vecs:
                if cutlass.const_expr(self.use_v2):
                    idx = tid
                    g = idx >> Int32(2)
                    s_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    p0, p1 = _ld_weight_v2_u32(
                        w_row_ptr + Int64(idx) * Int64(8), self.cache_hint
                    )
                    sb = _ld_global_nc_u8(s_row_ptr + s_off)
                    nxt = idx + Int32(self.block_threads)
                    while nxt < num_vecs:
                        ng = nxt >> Int32(2)
                        ns_off = Int64(ng >> Int32(2)) * s_kb_stride + Int64(
                            ng & Int32(3)
                        )
                        np0, np1 = _ld_weight_v2_u32(
                            w_row_ptr + Int64(nxt) * Int64(8), self.cache_hint
                        )
                        nsb = _ld_global_nc_u8(s_row_ptr + ns_off)
                        sc = ue8m0_to_f32_sm89(sb)
                        self._compute_8w_c1(
                            acc,
                            p0,
                            p1,
                            sc,
                            x_tile_base,
                            x_row_bytes,
                            Int64(idx) * Int64(16),
                            rem_rows,
                        )
                        p0, p1, sb = np0, np1, nsb
                        idx = nxt
                        nxt = nxt + Int32(self.block_threads)
                    sc = ue8m0_to_f32_sm89(sb)
                    self._compute_8w_c1(
                        acc,
                        p0,
                        p1,
                        sc,
                        x_tile_base,
                        x_row_bytes,
                        Int64(idx) * Int64(16),
                        rem_rows,
                    )
                else:
                    idx = tid
                    g = idx >> Int32(1)
                    s_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    p0, p1, p2, p3 = _ld_weight_v4_u32(
                        w_row_ptr + Int64(idx) * Int64(16), True, self.cache_hint
                    )
                    sb = _ld_global_nc_u8(s_row_ptr + s_off)
                    nxt = idx + Int32(self.block_threads)
                    while nxt < num_vecs:
                        ng = nxt >> Int32(1)
                        ns_off = Int64(ng >> Int32(2)) * s_kb_stride + Int64(
                            ng & Int32(3)
                        )
                        np0, np1, np2, np3 = _ld_weight_v4_u32(
                            w_row_ptr + Int64(nxt) * Int64(16), True, self.cache_hint
                        )
                        nsb = _ld_global_nc_u8(s_row_ptr + ns_off)
                        sc = ue8m0_to_f32_sm89(sb)
                        x_off0 = Int64(idx) * Int64(32)
                        self._compute_8w_c1(
                            acc,
                            p0,
                            p1,
                            sc,
                            x_tile_base,
                            x_row_bytes,
                            x_off0,
                            rem_rows,
                        )
                        self._compute_8w_c1(
                            acc,
                            p2,
                            p3,
                            sc,
                            x_tile_base,
                            x_row_bytes,
                            x_off0 + Int64(16),
                            rem_rows,
                        )
                        p0, p1, p2, p3, sb = np0, np1, np2, np3, nsb
                        idx = nxt
                        nxt = nxt + Int32(self.block_threads)
                    sc = ue8m0_to_f32_sm89(sb)
                    x_off0 = Int64(idx) * Int64(32)
                    self._compute_8w_c1(
                        acc,
                        p0,
                        p1,
                        sc,
                        x_tile_base,
                        x_row_bytes,
                        x_off0,
                        rem_rows,
                    )
                    self._compute_8w_c1(
                        acc,
                        p2,
                        p3,
                        sc,
                        x_tile_base,
                        x_row_bytes,
                        x_off0 + Int64(16),
                        rem_rows,
                    )
        else:
            w_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
            s_ptrs = cute.make_rmem_tensor((self.cols_per_cta,), Int64)
            for c in cutlass.range_constexpr(self.cols_per_cta):
                col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                w_ptrs[c] = w_base + Int64(col_c) * Int64(self.k)
                sr = s_base + _f8_128x4_row_base(col_c, self.k_blocks4)
                if s_is_linear != Int32(0):
                    sr = s_base + Int64(col_c) * Int64(self.sf_k)
                s_ptrs[c] = sr
            p_words = 2 if self.use_v2 else 4
            p_buf = cute.make_rmem_tensor((self.cols_per_cta, p_words), Uint32)
            np_buf = cute.make_rmem_tensor((self.cols_per_cta, p_words), Uint32)
            sb_buf = cute.make_rmem_tensor((self.cols_per_cta,), Uint32)
            nsb_buf = cute.make_rmem_tensor((self.cols_per_cta,), Uint32)
            sc_buf = cute.make_rmem_tensor((self.cols_per_cta,), Float32)
            if tid < num_vecs:
                if cutlass.const_expr(self.use_v2):
                    idx = tid
                    g = idx >> Int32(2)
                    s_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    w_off = Int64(idx) * Int64(8)
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        p0, p1 = _ld_weight_v2_u32(w_ptrs[c] + w_off, self.cache_hint)
                        p_buf[c, 0], p_buf[c, 1] = p0, p1
                        sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                    nxt = idx + Int32(self.block_threads)
                    while nxt < num_vecs:
                        ng = nxt >> Int32(2)
                        ns_off = Int64(ng >> Int32(2)) * s_kb_stride + Int64(
                            ng & Int32(3)
                        )
                        nw_off = Int64(nxt) * Int64(8)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            np0, np1 = _ld_weight_v2_u32(
                                w_ptrs[c] + nw_off, self.cache_hint
                            )
                            np_buf[c, 0], np_buf[c, 1] = np0, np1
                            nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        self._compute_8w_multi(
                            acc,
                            p_buf,
                            sc_buf,
                            0,
                            x_tile_base,
                            x_row_bytes,
                            Int64(idx) * Int64(16),
                            rem_rows,
                        )
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p_buf[c, 0], p_buf[c, 1] = np_buf[c, 0], np_buf[c, 1]
                            sb_buf[c] = nsb_buf[c]
                        idx = nxt
                        nxt = nxt + Int32(self.block_threads)
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                    self._compute_8w_multi(
                        acc,
                        p_buf,
                        sc_buf,
                        0,
                        x_tile_base,
                        x_row_bytes,
                        Int64(idx) * Int64(16),
                        rem_rows,
                    )
                else:
                    idx = tid
                    g = idx >> Int32(1)
                    s_off = Int64(g >> Int32(2)) * s_kb_stride + Int64(g & Int32(3))
                    w_off = Int64(idx) * Int64(16)
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        p0, p1, p2, p3 = _ld_weight_v4_u32(
                            w_ptrs[c] + w_off, True, self.cache_hint
                        )
                        p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                            p0,
                            p1,
                            p2,
                            p3,
                        )
                        sb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                    nxt = idx + Int32(self.block_threads)
                    while nxt < num_vecs:
                        ng = nxt >> Int32(1)
                        ns_off = Int64(ng >> Int32(2)) * s_kb_stride + Int64(
                            ng & Int32(3)
                        )
                        nw_off = Int64(nxt) * Int64(16)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            np0, np1, np2, np3 = _ld_weight_v4_u32(
                                w_ptrs[c] + nw_off, True, self.cache_hint
                            )
                            np_buf[c, 0], np_buf[c, 1], np_buf[c, 2], np_buf[c, 3] = (
                                np0,
                                np1,
                                np2,
                                np3,
                            )
                            nsb_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                        x_off0 = Int64(idx) * Int64(32)
                        self._compute_8w_multi(
                            acc,
                            p_buf,
                            sc_buf,
                            0,
                            x_tile_base,
                            x_row_bytes,
                            x_off0,
                            rem_rows,
                        )
                        self._compute_8w_multi(
                            acc,
                            p_buf,
                            sc_buf,
                            1,
                            x_tile_base,
                            x_row_bytes,
                            x_off0 + Int64(16),
                            rem_rows,
                        )
                        for c in cutlass.range_constexpr(self.cols_per_cta):
                            p_buf[c, 0], p_buf[c, 1], p_buf[c, 2], p_buf[c, 3] = (
                                np_buf[c, 0],
                                np_buf[c, 1],
                                np_buf[c, 2],
                                np_buf[c, 3],
                            )
                            sb_buf[c] = nsb_buf[c]
                        idx = nxt
                        nxt = nxt + Int32(self.block_threads)
                    for c in cutlass.range_constexpr(self.cols_per_cta):
                        sc_buf[c] = ue8m0_to_f32_sm89(sb_buf[c])
                    x_off0 = Int64(idx) * Int64(32)
                    self._compute_8w_multi(
                        acc,
                        p_buf,
                        sc_buf,
                        0,
                        x_tile_base,
                        x_row_bytes,
                        x_off0,
                        rem_rows,
                    )
                    self._compute_8w_multi(
                        acc,
                        p_buf,
                        sc_buf,
                        1,
                        x_tile_base,
                        x_row_bytes,
                        x_off0 + Int64(16),
                        rem_rows,
                    )

        lane = cute.arch.lane_idx()
        if cutlass.const_expr(self.warps == 1):
            # Single-warp CTA: pure warp-shuffle reduction, zero SMEM & zero barrier.
            for c in cutlass.range_constexpr(self.cols_per_cta):
                out_col = col_base + Int32(c)
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    total = warp_reduce(acc[c, r], _fadd)
                    if lane == 0 and out_col < Int32(self.n):
                        out_row = first_row + Int64(r)
                        if out_row < Int64(rows):
                            out[out_row * Int64(self.n) + Int64(out_col)] = total.to(
                                BFloat16
                            )
        else:
            allocator = cutlass.utils.SmemAllocator()
            total_outs = self.cols_per_cta * self.rows_per_tile
            reduction = allocator.allocate_tensor(
                Float32, cute.make_layout((total_outs, self.warps)), byte_alignment=16
            )
            warp = cute.arch.warp_idx()
            for c in cutlass.range_constexpr(self.cols_per_cta):
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    total = warp_reduce(acc[c, r], _fadd)
                    if lane == 0:
                        reduction[c * self.rows_per_tile + r, warp] = total
            cute.arch.barrier()
            if tid < Int32(total_outs):
                c_idx = tid // Int32(self.rows_per_tile)
                r_idx = tid % Int32(self.rows_per_tile)
                out_col = col_base + c_idx
                out_row = first_row + Int64(r_idx)
                if out_col < Int32(self.n) and out_row < Int64(rows):
                    total = Float32(0.0)
                    for w_i in cutlass.range_constexpr(self.warps):
                        total = total + reduction[tid, w_i]
                    out[out_row * Int64(self.n) + Int64(out_col)] = total.to(BFloat16)


@program_cache
def _compile_mxfp8_simt_gemv_cached(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    rows_per_tile: int = 8,
    cols_per_cta: int = 1,
    block_threads: int = 64,
    cache_hint: str = "stream",
    w11a: bool = False,
):
    """Compile one zero-split-K SM89 SmallNMxfp8GemvKernel."""
    rows_per_tile = int(rows_per_tile)
    cols_per_cta = int(cols_per_cta)
    block_threads = int(block_threads)
    cache_hint = str(cache_hint)
    w11a_flag = bool(w11a)
    kernel = SmallNMxfp8GemvKernel(
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        rows_per_tile=rows_per_tile,
        cols_per_cta=cols_per_cta,
        block_threads=block_threads,
        cache_hint=cache_hint,
        w11a=w11a_flag,
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        rows_per_tile,
        cols_per_cta,
        block_threads,
        cache_hint,
        w11a_flag,
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_simt_gemv", 3, key
            ),
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        stream=None,
        *,
        linear_scales=None,
    ):
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cuda_stream_from_int_or_current(stream),
            ),
        )

    return attach_programs(run, raw)


def compile_mxfp8_simt_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    rows_per_tile: int = 8,
    cols_per_cta: int = 1,
    block_threads: int = 64,
    cache_hint: str = "stream",
    w11a: bool | None = None,
):
    """Compile one zero-split-K SM89 SmallNMxfp8GemvKernel with W11A toggle."""
    is_sm89 = target_is_pre_hopper()
    w11a_flag = (
        (sm89_w11a_gemv_enabled() and is_sm89)
        if w11a is None
        else (bool(w11a) and is_sm89)
    )
    return _compile_mxfp8_simt_gemv_cached(
        ordinal,
        n,
        in_features,
        padded_k,
        rows_per_tile=rows_per_tile,
        cols_per_cta=cols_per_cta,
        block_threads=block_threads,
        cache_hint=cache_hint,
        w11a=w11a_flag,
    )


compile_mxfp8_simt_gemv.cache_clear = _compile_mxfp8_simt_gemv_cached.cache_clear
compile_mxfp8_simt_gemv.cache_info = _compile_mxfp8_simt_gemv_cached.cache_info


def _mxfp8_simt_streamk_geometry(
    n: int, in_features: int, num_ctas: int, cols_per_tile: int = 2
) -> tuple[int, int, int, int, int, int]:
    """Return ``(n_tiles, total_chunks, eff_ctas, q, r, max_contrib)`` for MXFP8 SIMT Stream-K.

    Each work chunk is 1 warp of 32 lanes x 16 E4M3 weights (512 K elements = 512 B)
    across ``cols_per_tile`` output features.
    """
    cols_per_tile = int(cols_per_tile)
    n_tiles = (int(n) + cols_per_tile - 1) // cols_per_tile
    total_chunks = int(in_features) // 512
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


def mxfp8_simt_streamk_scratch_bytes(
    rows_per_tile: int,
    n: int,
    in_features: int,
    num_ctas: int,
    cols_per_tile: int = 2,
) -> int:
    n_tiles, _, _, _, _, max_contrib = _mxfp8_simt_streamk_geometry(
        n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    if max_contrib <= 1:
        return 0
    tile_elems = int(cols_per_tile) * int(rows_per_tile)
    return ((n_tiles * max_contrib * tile_elems * 4 + 255) // 256) * 256


def mxfp8_simt_streamk_flags_bytes(
    n: int, in_features: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    n_tiles, _, _, _, _, max_contrib = _mxfp8_simt_streamk_geometry(
        n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    if max_contrib <= 1:
        return 0
    return n_tiles * 4


def mxfp8_simt_streamk_partials_bytes(
    rows_per_tile: int, n: int, in_features: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    raw = mxfp8_simt_streamk_scratch_bytes(
        rows_per_tile, n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    if not raw:
        return 0
    return align_up(raw, SCRATCH_ALIGN_BYTES)


def mxfp8_simt_streamk_workspace_bytes(
    rows_per_tile: int, n: int, in_features: int, num_ctas: int, cols_per_tile: int = 2
) -> int:
    partials = mxfp8_simt_streamk_partials_bytes(
        rows_per_tile, n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    flags = mxfp8_simt_streamk_flags_bytes(
        n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    if not partials or not flags:
        return 0
    return partials + align_up(flags, SCRATCH_ALIGN_BYTES)


class SmallNMxfp8StreamKGemvKernel:
    """Wave-exact SM89 MXFP8 A16 SIMT Stream-K GEMV for narrow-N decode (M <= 16).

    Eliminates SM wave quantization on 114-SM AD102 (e.g. ``shared_gu 576x5120``
    which previously ran 288 CTAs = 2.53 waves) by launching ``114`` or ``228``
    CTAs and distributing 512-element warp-chunks evenly across CTAs.
    Tiles owned by one CTA skip scratch and atomics entirely; boundary tiles use
    compact L2-coherent scalar partials and self-resetting GPU-scope flags
    (CUDA-graph safe).
    """

    def __init__(
        self,
        n: int,
        in_features: int,
        padded_k: int,
        *,
        rows_per_tile: int = 8,
        cols_per_tile: int = 2,
        block_threads: int = 128,
        num_ctas: int = 114,
        cache_hint: str = "stream",
    ):
        self.n = int(n)
        self.in_features = int(in_features)
        self.k = int(padded_k)
        if (
            self.in_features <= 0
            or self.in_features % 512 != 0
            or self.in_features > self.k
        ):
            raise ValueError(
                "SmallNMxfp8StreamKGemvKernel requires 512-aligned in_features <= padded_k"
            )
        if self.k % 32 != 0:
            raise ValueError("SmallNMxfp8StreamKGemvKernel requires padded_k % 32 == 0")
        if int(rows_per_tile) not in (1, 2, 4, 8, 16):
            raise ValueError(
                "SmallNMxfp8StreamKGemvKernel supports rows_per_tile in (1, 2, 4, 8, 16)"
            )
        if int(cols_per_tile) not in (1, 2, 4):
            raise ValueError(
                "SmallNMxfp8StreamKGemvKernel supports cols_per_tile in (1, 2, 4)"
            )
        if int(block_threads) not in (64, 128, 256):
            raise ValueError(
                "SmallNMxfp8StreamKGemvKernel supports block_threads in (64, 128, 256)"
            )
        if cache_hint not in ("stream", "nc", "cs", "evict"):
            raise ValueError(f"unsupported cache_hint {cache_hint!r}")
        self.rows_per_tile = int(rows_per_tile)
        self.cols_per_tile = int(cols_per_tile)
        self.block_threads = int(block_threads)
        self.warps = self.block_threads // 32
        self.tile_elems = self.cols_per_tile * self.rows_per_tile
        self.cache_hint = str(cache_hint)
        self.sf_k = self.k // 32
        self.k_blocks4 = (self.sf_k + 3) // 4
        (
            self.n_tiles,
            self.total_chunks,
            self.eff_ctas,
            self.q,
            self.r,
            self.max_contrib,
        ) = _mxfp8_simt_streamk_geometry(
            self.n, self.in_features, int(num_ctas), cols_per_tile=self.cols_per_tile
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
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        out: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            cute.make_tensor(x, cute.make_layout((Int64(1) << Int64(50),))),
            w_u8,
            s_u8,
            cute.make_tensor(out, cute.make_layout((Int64(1) << Int64(50),))),
            scratch,
            flags,
            rows,
            x_stride_elems,
            s_is_linear,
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
    def _dot16_c1(
        self,
        acc: cute.Tensor,
        p0: Uint32,
        p1: Uint32,
        p2: Uint32,
        p3: Uint32,
        s_byte: Uint32,
        x_ptrs: cute.Tensor,
        x_off: Int64,
    ):
        sf = ue8m0_to_f32_sm89(s_byte)
        w0, w1, w2, w3, w4, w5, w6, w7 = e4m3x8_scaled_to_f32x8_sm89(p0, p1, sf)
        w8, w9, wa, wb, wc, wd, we, wf = e4m3x8_scaled_to_f32x8_sm89(p2, p3, sf)
        if cutlass.const_expr(self.rows_per_tile % 2 == 0):
            for r in cutlass.range_constexpr(0, self.rows_per_tile, 2):
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off)
                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r + 1] + x_off)
                a0, a1, a2, a3, a4, a5, a6, a7 = _unpack_bf16x8_to_f32x8(
                    xa0, xa1, xa2, xa3
                )
                b0, b1, b2, b3, b4, b5, b6, b7 = _unpack_bf16x8_to_f32x8(
                    xb0, xb1, xb2, xb3
                )
                acc[0, r], acc[0, r + 1] = _dot8_pair(
                    w0, w1, w2, w3, w4, w5, w6, w7,
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    b0, b1, b2, b3, b4, b5, b6, b7,
                    acc[0, r], acc[0, r + 1],
                )
                xc0, xc1, xc2, xc3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off + Int64(16))
                xd0, xd1, xd2, xd3 = _ld_act_nc_v4_u32(
                    x_ptrs[r + 1] + x_off + Int64(16)
                )
                c0, c1, c2, c3, c4, c5, c6, c7 = _unpack_bf16x8_to_f32x8(
                    xc0, xc1, xc2, xc3
                )
                d0, d1, d2, d3, d4, d5, d6, d7 = _unpack_bf16x8_to_f32x8(
                    xd0, xd1, xd2, xd3
                )
                acc[0, r], acc[0, r + 1] = _dot8_pair(
                    w8, w9, wa, wb, wc, wd, we, wf,
                    c0, c1, c2, c3, c4, c5, c6, c7,
                    d0, d1, d2, d3, d4, d5, d6, d7,
                    acc[0, r], acc[0, r + 1],
                )
        else:
            for r in cutlass.range_constexpr(self.rows_per_tile):
                xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off)
                a0, a1, a2, a3, a4, a5, a6, a7 = _unpack_bf16x8_to_f32x8(
                    xa0, xa1, xa2, xa3
                )
                acc[0, r] = _dot8(
                    w0, w1, w2, w3, w4, w5, w6, w7,
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    acc[0, r],
                )
                xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off + Int64(16))
                b0, b1, b2, b3, b4, b5, b6, b7 = _unpack_bf16x8_to_f32x8(
                    xb0, xb1, xb2, xb3
                )
                acc[0, r] = _dot8(
                    w8, w9, wa, wb, wc, wd, we, wf,
                    b0, b1, b2, b3, b4, b5, b6, b7,
                    acc[0, r],
                )

    @cute.jit
    def _dot16_multi(
        self,
        acc: cute.Tensor,
        w_buf: cute.Tensor,
        s_buf: cute.Tensor,
        x_ptrs: cute.Tensor,
        x_off: Int64,
    ):
        wf_lo = cute.make_rmem_tensor((self.cols_per_tile, 8), Float32)
        wf_hi = cute.make_rmem_tensor((self.cols_per_tile, 8), Float32)
        for c in cutlass.range_constexpr(self.cols_per_tile):
            sf = ue8m0_to_f32_sm89(s_buf[c])
            l0, l1, l2, l3, l4, l5, l6, l7 = e4m3x8_scaled_to_f32x8_sm89(
                w_buf[c, 0], w_buf[c, 1], sf
            )
            h0, h1, h2, h3, h4, h5, h6, h7 = e4m3x8_scaled_to_f32x8_sm89(
                w_buf[c, 2], w_buf[c, 3], sf
            )
            wf_lo[c, 0], wf_lo[c, 1], wf_lo[c, 2], wf_lo[c, 3] = l0, l1, l2, l3
            wf_lo[c, 4], wf_lo[c, 5], wf_lo[c, 6], wf_lo[c, 7] = l4, l5, l6, l7
            wf_hi[c, 0], wf_hi[c, 1], wf_hi[c, 2], wf_hi[c, 3] = h0, h1, h2, h3
            wf_hi[c, 4], wf_hi[c, 5], wf_hi[c, 6], wf_hi[c, 7] = h4, h5, h6, h7
        for r in cutlass.range_constexpr(self.rows_per_tile):
            xa0, xa1, xa2, xa3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off)
            a0, a1, a2, a3, a4, a5, a6, a7 = _unpack_bf16x8_to_f32x8(
                xa0, xa1, xa2, xa3
            )
            for c in cutlass.range_constexpr(0, self.cols_per_tile, 2):
                acc[c, r], acc[c + 1, r] = _dot8_pair(
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    wf_lo[c, 0], wf_lo[c, 1], wf_lo[c, 2], wf_lo[c, 3],
                    wf_lo[c, 4], wf_lo[c, 5], wf_lo[c, 6], wf_lo[c, 7],
                    wf_lo[c + 1, 0], wf_lo[c + 1, 1], wf_lo[c + 1, 2], wf_lo[c + 1, 3],
                    wf_lo[c + 1, 4], wf_lo[c + 1, 5], wf_lo[c + 1, 6], wf_lo[c + 1, 7],
                    acc[c, r], acc[c + 1, r],
                )
            xb0, xb1, xb2, xb3 = _ld_act_nc_v4_u32(x_ptrs[r] + x_off + Int64(16))
            b0, b1, b2, b3, b4, b5, b6, b7 = _unpack_bf16x8_to_f32x8(
                xb0, xb1, xb2, xb3
            )
            for c in cutlass.range_constexpr(0, self.cols_per_tile, 2):
                acc[c, r], acc[c + 1, r] = _dot8_pair(
                    b0, b1, b2, b3, b4, b5, b6, b7,
                    wf_hi[c, 0], wf_hi[c, 1], wf_hi[c, 2], wf_hi[c, 3],
                    wf_hi[c, 4], wf_hi[c, 5], wf_hi[c, 6], wf_hi[c, 7],
                    wf_hi[c + 1, 0], wf_hi[c + 1, 1], wf_hi[c + 1, 2], wf_hi[c + 1, 3],
                    wf_hi[c + 1, 4], wf_hi[c + 1, 5], wf_hi[c + 1, 6], wf_hi[c + 1, 7],
                    acc[c, r], acc[c + 1, r],
                )

    @cute.kernel
    def kernel(
        self,
        source: cute.Tensor,
        w_u8: cute.Pointer,
        s_u8: cute.Pointer,
        output: cute.Tensor,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        rows: Int32,
        x_stride_elems: Int64,
        s_is_linear: Int32,
    ):
        thread, _, _ = cute.arch.thread_idx()
        cid_raw, _, _ = cute.arch.block_idx()
        tid = Int32(thread)
        cid = Int32(cid_raw)
        warp = tid // Int32(32)
        lane = tid & Int32(31)

        w_base = Int64(w_u8.toint())
        s_base = Int64(s_u8.toint())
        x_base = get_ptr_as_int64(source, Int64(0))
        x_row_bytes = x_stride_elems * Int64(2)

        x_ptrs = cute.make_rmem_tensor((self.rows_per_tile,), Int64)
        for r in cutlass.range_constexpr(self.rows_per_tile):
            tok = cutlass.min(Int32(r), rows - Int32(1))
            x_ptrs[r] = x_base + Int64(tok) * x_row_bytes

        s_kb_stride = Int64(512)
        if s_is_linear != Int32(0):
            s_kb_stride = Int64(4)

        acc = cute.make_rmem_tensor((self.cols_per_tile, self.rows_per_tile), Float32)
        w_ptrs = cute.make_rmem_tensor((self.cols_per_tile,), Int64)
        s_ptrs = cute.make_rmem_tensor((self.cols_per_tile,), Int64)
        w_buf = cute.make_rmem_tensor((self.cols_per_tile, 4), Uint32)
        nw_buf = cute.make_rmem_tensor((self.cols_per_tile, 4), Uint32)
        s_buf = cute.make_rmem_tensor((self.cols_per_tile,), Uint32)
        ns_buf = cute.make_rmem_tensor((self.cols_per_tile,), Uint32)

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
        lane_w_off = Int64(lane * 16)
        lane_g_half = lane >> Int32(1)
        lane_s_g_lo = lane_g_half & Int32(3)
        lane_s_kb_off = Int64(lane_g_half >> Int32(2)) * s_kb_stride + Int64(
            lane_s_g_lo
        )
        s_chunk_stride = Int64(4) * s_kb_stride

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
                w_ptr = w_base + Int64(col_c) * Int64(self.k)
                s_ptr = s_base + _f8_128x4_row_base(col_c, self.k_blocks4)
                if s_is_linear != Int32(0):
                    s_ptr = s_base + Int64(col_c) * Int64(self.sf_k)
                if chunk < c_end:
                    w_off = Int64(chunk) * Int64(512) + lane_w_off
                    s_off = Int64(chunk) * s_chunk_stride + lane_s_kb_off
                    p0, p1, p2, p3 = _ld_weight_v4_u32(
                        w_ptr + w_off, True, self.cache_hint
                    )
                    sb = _ld_global_nc_u8(s_ptr + s_off)
                    nxt_ch = chunk + Int32(self.warps)
                    while nxt_ch < c_end:
                        nw_off = Int64(nxt_ch) * Int64(512) + lane_w_off
                        ns_off = Int64(nxt_ch) * s_chunk_stride + lane_s_kb_off
                        np0, np1, np2, np3 = _ld_weight_v4_u32(
                            w_ptr + nw_off, True, self.cache_hint
                        )
                        nsb = _ld_global_nc_u8(s_ptr + ns_off)
                        self._dot16_c1(
                            acc, p0, p1, p2, p3, sb, x_ptrs, w_off * Int64(2)
                        )
                        p0, p1, p2, p3, sb = np0, np1, np2, np3, nsb
                        w_off = nw_off
                        nxt_ch = nxt_ch + Int32(self.warps)
                    self._dot16_c1(
                        acc, p0, p1, p2, p3, sb, x_ptrs, w_off * Int64(2)
                    )
            else:
                for c in cutlass.range_constexpr(self.cols_per_tile):
                    col_c = cutlass.min(col_base + Int32(c), Int32(self.n - 1))
                    w_ptrs[c] = w_base + Int64(col_c) * Int64(self.k)
                    sp_c = s_base + _f8_128x4_row_base(col_c, self.k_blocks4)
                    if s_is_linear != Int32(0):
                        sp_c = s_base + Int64(col_c) * Int64(self.sf_k)
                    s_ptrs[c] = sp_c
                if chunk < c_end:
                    w_off = Int64(chunk) * Int64(512) + lane_w_off
                    s_off = Int64(chunk) * s_chunk_stride + lane_s_kb_off
                    for c in cutlass.range_constexpr(self.cols_per_tile):
                        p0, p1, p2, p3 = _ld_weight_v4_u32(
                            w_ptrs[c] + w_off, True, self.cache_hint
                        )
                        w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                            p0,
                            p1,
                            p2,
                            p3,
                        )
                        s_buf[c] = _ld_global_nc_u8(s_ptrs[c] + s_off)
                    nxt_ch = chunk + Int32(self.warps)
                    while nxt_ch < c_end:
                        nw_off = Int64(nxt_ch) * Int64(512) + lane_w_off
                        ns_off = Int64(nxt_ch) * s_chunk_stride + lane_s_kb_off
                        for c in cutlass.range_constexpr(self.cols_per_tile):
                            np0, np1, np2, np3 = _ld_weight_v4_u32(
                                w_ptrs[c] + nw_off, True, self.cache_hint
                            )
                            nw_buf[c, 0], nw_buf[c, 1], nw_buf[c, 2], nw_buf[c, 3] = (
                                np0,
                                np1,
                                np2,
                                np3,
                            )
                            ns_buf[c] = _ld_global_nc_u8(s_ptrs[c] + ns_off)
                        self._dot16_multi(acc, w_buf, s_buf, x_ptrs, w_off * Int64(2))
                        for c in cutlass.range_constexpr(self.cols_per_tile):
                            w_buf[c, 0], w_buf[c, 1], w_buf[c, 2], w_buf[c, 3] = (
                                nw_buf[c, 0],
                                nw_buf[c, 1],
                                nw_buf[c, 2],
                                nw_buf[c, 3],
                            )
                            s_buf[c] = ns_buf[c]
                        w_off = nw_off
                        nxt_ch = nxt_ch + Int32(self.warps)
                    self._dot16_multi(acc, w_buf, s_buf, x_ptrs, w_off * Int64(2))

            for c in cutlass.range_constexpr(self.cols_per_tile):
                for r in cutlass.range_constexpr(self.rows_per_tile):
                    wsum = warp_reduce(acc[c, r], _fadd)
                    if lane == Int32(0):
                        partials[(c * self.rows_per_tile + r) * self.warps + warp] = (
                            wsum
                        )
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
                        output[Int64(r_idx) * Int64(self.n) + Int64(col_out)] = (
                            total.to(BFloat16)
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
                            output[Int64(r_idx) * Int64(self.n) + Int64(col_out)] = (
                                total.to(BFloat16)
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
                                output[
                                    Int64(r_idx) * Int64(self.n) + Int64(col_out)
                                ] = total.to(BFloat16)
                        cute.arch.sync_threads()
                        if tid == Int32(0):
                            _st_global_release_u32(flag_addr, Uint32(0))

            if seg_end < end_idx:
                cute.arch.sync_threads()
            cur_idx = seg_end


@program_cache
def compile_mxfp8_simt_streamk_gemv(
    ordinal: int,
    n: int,
    in_features: int,
    padded_k: int,
    rows_per_tile: int = 8,
    cols_per_tile: int = 2,
    block_threads: int = 128,
    num_ctas: int = 114,
    cache_hint: str = "stream",
):
    """Compile one wave-exact SM89 SmallNMxfp8StreamKGemvKernel."""
    rows_per_tile = int(rows_per_tile)
    cols_per_tile = int(cols_per_tile)
    block_threads = int(block_threads)
    num_ctas = int(num_ctas)
    cache_hint = str(cache_hint)
    kernel = SmallNMxfp8StreamKGemvKernel(
        n=n,
        in_features=in_features,
        padded_k=padded_k,
        rows_per_tile=rows_per_tile,
        cols_per_tile=cols_per_tile,
        block_threads=block_threads,
        num_ctas=num_ctas,
        cache_hint=cache_hint,
    )
    needs_bufs = kernel.max_contrib > 1
    partials_bytes = mxfp8_simt_streamk_partials_bytes(
        rows_per_tile, n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    flags_bytes = mxfp8_simt_streamk_flags_bytes(
        n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    workspace_bytes = mxfp8_simt_streamk_workspace_bytes(
        rows_per_tile, n, in_features, num_ctas, cols_per_tile=cols_per_tile
    )
    key = (
        int(n),
        int(in_features),
        int(padded_k),
        rows_per_tile,
        cols_per_tile,
        block_threads,
        num_ctas,
        cache_hint,
        target_is_pre_hopper(),
    )
    fake = (
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(BFloat16, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Float32, 16, cute.AddressSpace.gmem, assumed_align=16),
        make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4),
    )
    with torch.cuda.device(ordinal):
        raw = b12x_compile(
            kernel,
            *fake,
            Int32(1),
            Int64(in_features),
            Int32(0),
            current_cuda_stream(),
            compile_spec=KernelCompileSpec.from_key(
                "gemm.blockscaled.mxfp8_simt_streamk_gemv", 2, key
            ),
        )

    def run(
        source,
        values,
        scale_bytes,
        output,
        scratch=None,
        flags=None,
        stream=None,
        *,
        linear_scales=None,
    ):
        cu_stream = cuda_stream_from_int_or_current(stream)
        if needs_bufs:
            if scratch is None:
                scratch = torch.empty(
                    workspace_bytes, dtype=torch.uint8, device=source.device
                )
            if flags is None:
                scratch_u8 = scratch.view(torch.uint8).reshape(-1)
                if scratch_u8.numel() < workspace_bytes:
                    raise ValueError(
                        f"MXFP8 SIMT Stream-K workspace requires {workspace_bytes} bytes, got {scratch_u8.numel()}"
                    )
                flags = scratch_u8[
                    partials_bytes : partials_bytes + flags_bytes
                ].view(torch.uint32)
                zero_u32_async(flags, cu_stream)
            sc_ptr = make_ptr(
                Float32, scratch.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
            )
            fl_ptr = make_ptr(
                Uint32, flags.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        else:
            sc_ptr = make_ptr(
                Float32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
            fl_ptr = make_ptr(
                Uint32, output.data_ptr(), cute.AddressSpace.gmem, assumed_align=4
            )
        is_linear = (
            (scale_bytes.ndim == 3) if linear_scales is None else bool(linear_scales)
        )
        run_compiled(
            raw,
            (
                make_ptr(
                    BFloat16,
                    source.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    Uint8, values.data_ptr(), cute.AddressSpace.gmem, assumed_align=16
                ),
                make_ptr(
                    Uint8,
                    scale_bytes.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                make_ptr(
                    BFloat16,
                    output.data_ptr(),
                    cute.AddressSpace.gmem,
                    assumed_align=16,
                ),
                sc_ptr,
                fl_ptr,
                Int32(source.shape[0]),
                Int64(source.stride(0)),
                Int32(1 if is_linear else 0),
                cu_stream,
            ),
        )

    run.use_dsmem = False
    return attach_programs(run, raw)
