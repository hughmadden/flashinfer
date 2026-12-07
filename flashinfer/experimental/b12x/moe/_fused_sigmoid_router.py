"""Single-launch Tensor-Core BF16 router projection + FP32 sigmoid top-k kernel.

Extends b12x's split-K BF16 Tensor-Core GEMV (``m16n8k16`` MMA with streaming
evict-first weight loads and PDL) with an in-kernel FP32 sigmoid top-k routing
epilogue. Each 16-expert output tile reduces its ``split_k`` partials to exact
FP32 logits in L2 (``st.global.wb.f32``), resets its split-K arrival flag, and
contributes one arrival to a shared routing counter. The final arriving N-tile
CTA reads logits coherently from L2 (``ld.global.cg.f32``), computes exact FP32
sigmoid scores with optional FP32 correction bias, selects top-k experts with
descending-ID tie breaking via SM80+ ``redux.sync.max``, optionally
renormalizes and scales weights, resets the routing counter for CUDA-graph
replay, and signals PDL dependents.
"""

from __future__ import annotations

import os

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import BFloat16, Float32, Int32, Int64, Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op
import torch

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, run_compiled
from b12x._lib.compiler import compile as compile_kernel
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_nc_v4_u32,
    ld_global_v4_u32,
)
from b12x._lib.intrinsics.mma import bf16_mma_m16n8k16_f32
from b12x._lib.intrinsics.reduction import warp_reduce
from b12x._lib.utils.device import current_cuda_stream
from b12x._lib.utils.pdl import sm120_consumer_pdl_enabled
from b12x._lib.utils.pointers import make_ptr
from b12x.gemm.bf16_gemv._tensor_core import (
    TC_K_MULTIPLE,
    TC_MAX_ROWS,
    TC_MAX_WARPS,
    _atomic_add_gpu_u32,
    _flat,
    _ld_global_cg_v4_f32,
    _st_global_release_u32,
    _st_global_wb_v4_f32,
    tc_chunk_k,
)

_ROUTER_PDL = os.environ.get("B12X_TC_GEMV_PDL", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)
_LANES = 32


@dsl_user_op
def _ld_global_cs_v4_u32(addr: Int64, *, loc=None, ip=None):
    """Streaming (evict-first) 128-bit global load for decode weight streaming."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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
def _ld_global_cs_v4_u32_coherent(addr: Int64, *, loc=None, ip=None):
    """Side-effecting streaming 128-bit global load that cannot hoist above PDL wait."""
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()]),
        [Int64(addr).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.u32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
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
def _st_global_wb_f32(addr: Int64, val: Float32, *, loc=None, ip=None) -> None:
    llvm.inline_asm(
        None,
        [Int64(addr).ir_value(loc=loc, ip=ip), Float32(val).ir_value(loc=loc, ip=ip)],
        "st.global.wb.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_cg_f32(addr: Int64, *, loc=None, ip=None) -> Float32:
    # Side-effecting L2-coherent load so cross-CTA logit reads cannot hoist
    # above the arrival counter + sync_threads barrier.
    return Float32(
        llvm.inline_asm(
            T.f32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.f32 $0, [$1];",
            "=f,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_cg_s32(addr: Int64, *, loc=None, ip=None) -> Int32:
    # Side-effecting L2-coherent load so dynamic valid-token reads cannot hoist
    # above PDL griddepcontrol_wait.
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int64(addr).ir_value(loc=loc, ip=ip)],
            "ld.global.cg.s32 $0, [$1];",
            "=r,l",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_to_u32(value: Float32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Float32(value).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_max_u32(value: Uint32, *, loc=None, ip=None) -> Uint32:
    return Uint32(
        llvm.inline_asm(
            T.i32(),
            [Uint32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.u32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _redux_max_s32(value: Int32, *, loc=None, ip=None) -> Int32:
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(value).ir_value(loc=loc, ip=ip)],
            "redux.sync.max.s32 $0, $1, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


def _sum(a, b):
    return a + b


@cute.jit
def _order_key_f32(value: Float32) -> Uint32:
    # Map IEEE-754 float32 bits (with -0.0 canonicalized to +0.0) to a
    # strictly order-preserving unsigned 32-bit integer key.
    clean = value + Float32(0.0)
    bits = _f32_to_u32(clean)
    key = bits | Uint32(0x80000000)
    if (bits & Uint32(0x80000000)) != Uint32(0):
        key = bits ^ Uint32(0xFFFFFFFF)
    return key


@cute.jit
def _sigmoid_f32(x: Float32) -> Float32:
    return Float32(1.0) / (Float32(1.0) + cute.math.exp(-x, fastmath=True))


class FusedTensorCoreSigmoidRouterKernel:
    """Single-launch split-K Tensor-Core BF16 projection + FP32 sigmoid top-k router."""

    def __init__(
        self,
        hidden: int,
        experts: int,
        top_k: int,
        max_rows: int = 8,
        split_k: int = 8,
        has_correction_bias: bool = True,
        renormalize: bool = True,
        routed_scaling_factor: float = 2.5,
        use_pdl: bool = False,
    ):
        if hidden <= 0 or hidden % TC_K_MULTIPLE:
            raise ValueError(
                f"tensor-core router requires hidden divisible by {TC_K_MULTIPLE}"
            )
        if not 1 <= max_rows <= TC_MAX_ROWS:
            raise ValueError(f"tensor-core router supports 1..{TC_MAX_ROWS} rows")
        if experts <= 0 or experts % 32 != 0 or experts > 1024:
            raise ValueError("tensor-core router requires experts divisible by 32 (<= 1024)")
        if not 1 <= top_k <= min(32, experts):
            raise ValueError("tensor-core router requires 1 <= top_k <= min(32, experts)")

        self.chunk_k = tc_chunk_k(hidden)
        chunks = int(hidden) // self.chunk_k
        if split_k <= 0 or int(split_k) > 65535 or chunks % int(split_k):
            raise ValueError(
                f"split_k={split_k} must be in 1..65535 and divide hidden/{self.chunk_k}={chunks}"
            )

        self.n = int(experts)
        self.k = int(hidden)
        self.top_k = int(top_k)
        self.n_blocks = self.n // 16
        self.max_m_tiles = (int(max_rows) + 7) // 8
        self.max_rows = self.max_m_tiles * 8
        self.split_k = int(split_k)
        self.chunks_per_split = chunks // self.split_k
        self.warps = min(TC_MAX_WARPS, self.chunks_per_split)
        while self.chunks_per_split % self.warps:
            self.warps -= 1
        self.chunks_per_warp = self.chunks_per_split // self.warps
        self.has_correction_bias = bool(has_correction_bias)
        self.renormalize = bool(renormalize)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.use_pdl = bool(use_pdl)

    def _shared_storage_cls(self):
        class SharedStorage:
            pass

        SharedStorage.__annotations__ = {
            "partials": cute.struct.Align[
                cute.struct.MemRange[
                    Float32, self.warps * _LANES * 4 * self.max_m_tiles
                ],
                16,
            ],
            "last": cute.struct.Align[cute.struct.MemRange[Uint32, 2], 4],
        }
        return cute.struct(SharedStorage)

    @cute.jit
    def __call__(
        self,
        x: cute.Pointer,
        weight: cute.Pointer,
        correction_bias: cute.Pointer,
        logits: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        selected: cute.Pointer,
        ids: cute.Pointer,
        weights: cute.Pointer,
        rows: Int32,
        x_stride: Int64,
        num_valid_tokens: cute.Pointer,
        has_valid_tokens: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            _flat(x),
            _flat(weight),
            _flat(correction_bias),
            logits,
            scratch,
            flags,
            _flat(selected),
            _flat(ids),
            _flat(weights),
            rows,
            x_stride,
            num_valid_tokens,
            has_valid_tokens,
        ).launch(
            grid=(self.n_blocks, self.split_k, 1),
            block=(self.warps * _LANES, 1, 1),
            stream=stream,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        x: cute.Tensor,
        weight: cute.Tensor,
        correction_bias: cute.Tensor,
        logits: cute.Pointer,
        scratch: cute.Pointer,
        flags: cute.Pointer,
        selected: cute.Tensor,
        ids: cute.Tensor,
        weights: cute.Tensor,
        rows: Int32,
        x_stride: Int64,
        num_valid_tokens: cute.Pointer,
        has_valid_tokens: Int32,
    ):
        if cutlass.const_expr(self.use_pdl):
            cute.arch.griddepcontrol_wait()

        valid_rows = rows
        if has_valid_tokens != Int32(0):
            vt = _ld_global_cg_s32(Int64(num_valid_tokens.toint()))
            if vt < Int32(0):
                vt = Int32(0)
            if vt < valid_rows:
                valid_rows = vt

        thread, _, _ = cute.arch.thread_idx()
        n_tile, k_split, _ = cute.arch.block_idx()
        warp = Int32(thread) // _LANES
        lane = Int32(thread) % _LANES
        group = lane // 4
        quad = lane % 4
        first = Int32(n_tile) * 16
        row_a = first + group
        row_b = first + group + 8
        weight_base = get_ptr_as_int64(weight, Int64(0))
        x_base = get_ptr_as_int64(x, Int64(0))
        logits_base = Int64(logits.toint())
        weight_stride = Int64(self.k)
        logits_stride = Int64(self.n)

        acc = cute.make_rmem_tensor((self.max_m_tiles, 4), Float32)
        for mt in cutlass.range_constexpr(self.max_m_tiles):
            for e in cutlass.range_constexpr(4):
                acc[mt, e] = Float32(0.0)

        split_chunk_base = Int32(k_split) * self.chunks_per_split
        if valid_rows > Int32(0):
            for step in cutlass.range_constexpr(self.chunks_per_warp):
                chunk = split_chunk_base + warp * self.chunks_per_warp + step
                if cutlass.const_expr(self.chunk_k == 64):
                    offset = Int64(chunk * 128 + quad * 32)
                    pa = weight_base + Int64(row_a) * weight_stride * 2 + offset
                    pb = weight_base + Int64(row_b) * weight_stride * 2 + offset
                    if cutlass.const_expr(self.use_pdl):
                        wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32_coherent(pa)
                        wa4, wa5, wa6, wa7 = _ld_global_cs_v4_u32_coherent(pa + Int64(16))
                        wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32_coherent(pb)
                        wb4, wb5, wb6, wb7 = _ld_global_cs_v4_u32_coherent(pb + Int64(16))
                    else:
                        wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32(pa)
                        wa4, wa5, wa6, wa7 = _ld_global_cs_v4_u32(pa + Int64(16))
                        wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32(pb)
                        wb4, wb5, wb6, wb7 = _ld_global_cs_v4_u32(pb + Int64(16))
                    wa = (wa0, wa1, wa2, wa3, wa4, wa5, wa6, wa7)
                    wb = (wb0, wb1, wb2, wb3, wb4, wb5, wb6, wb7)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if Int32(mt * 8) < valid_rows:
                            row_idx = Int32(mt * 8) + group
                            x0 = Uint32(0)
                            x1 = Uint32(0)
                            x2 = Uint32(0)
                            x3 = Uint32(0)
                            x4 = Uint32(0)
                            x5 = Uint32(0)
                            x6 = Uint32(0)
                            x7 = Uint32(0)
                            if row_idx < valid_rows:
                                px = x_base + Int64(row_idx) * x_stride * 2 + offset
                                if cutlass.const_expr(self.use_pdl):
                                    x0, x1, x2, x3 = ld_global_v4_u32(px)
                                    x4, x5, x6, x7 = ld_global_v4_u32(px + Int64(16))
                                else:
                                    x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                                    x4, x5, x6, x7 = ld_global_nc_v4_u32(px + Int64(16))
                            xs = (x0, x1, x2, x3, x4, x5, x6, x7)
                            a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                            for s in cutlass.range_constexpr(4):
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    wa[2 * s],
                                    wb[2 * s],
                                    wa[2 * s + 1],
                                    wb[2 * s + 1],
                                    xs[2 * s],
                                    xs[2 * s + 1],
                                )
                            acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3
                else:
                    offset = Int64(chunk * 64 + quad * 16)
                    pa = weight_base + Int64(row_a) * weight_stride * 2 + offset
                    pb = weight_base + Int64(row_b) * weight_stride * 2 + offset
                    if cutlass.const_expr(self.use_pdl):
                        wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32_coherent(pa)
                        wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32_coherent(pb)
                    else:
                        wa0, wa1, wa2, wa3 = _ld_global_cs_v4_u32(pa)
                        wb0, wb1, wb2, wb3 = _ld_global_cs_v4_u32(pb)
                    wa = (wa0, wa1, wa2, wa3)
                    wb = (wb0, wb1, wb2, wb3)
                    for mt in cutlass.range_constexpr(self.max_m_tiles):
                        if Int32(mt * 8) < valid_rows:
                            row_idx = Int32(mt * 8) + group
                            x0 = Uint32(0)
                            x1 = Uint32(0)
                            x2 = Uint32(0)
                            x3 = Uint32(0)
                            if row_idx < valid_rows:
                                px = x_base + Int64(row_idx) * x_stride * 2 + offset
                                if cutlass.const_expr(self.use_pdl):
                                    x0, x1, x2, x3 = ld_global_v4_u32(px)
                                else:
                                    x0, x1, x2, x3 = ld_global_nc_v4_u32(px)
                            xs = (x0, x1, x2, x3)
                            a0, a1, a2, a3 = acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3]
                            for s in cutlass.range_constexpr(2):
                                a0, a1, a2, a3 = bf16_mma_m16n8k16_f32(
                                    a0,
                                    a1,
                                    a2,
                                    a3,
                                    wa[2 * s],
                                    wb[2 * s],
                                    wa[2 * s + 1],
                                    wb[2 * s + 1],
                                    xs[2 * s],
                                    xs[2 * s + 1],
                                )
                            acc[mt, 0], acc[mt, 1], acc[mt, 2], acc[mt, 3] = a0, a1, a2, a3

        storage = cutlass.utils.SmemAllocator().allocate(self._shared_storage_cls())
        partials = storage.partials.get_tensor(
            cute.make_layout((self.warps * _LANES * 4 * self.max_m_tiles,))
        )
        last_flag = storage.last.get_tensor(cute.make_layout((2,)))
        if Int32(thread) == 0:
            last_flag[Int32(0)] = Uint32(0)
            last_flag[Int32(1)] = Uint32(0)

        if cutlass.const_expr(self.warps > 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                base = ((mt * self.warps + warp) * _LANES + lane) * 4
                for e in cutlass.range_constexpr(4):
                    partials[base + e] = acc[mt, e]
            cute.arch.sync_threads()

        flags_base = Int64(flags.toint())
        route_flag_addr = flags_base + Int64(self.n_blocks) * Int64(4)

        if cutlass.const_expr(self.split_k == 1):
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    for e in cutlass.range_constexpr(4):
                        total = (
                            acc[mt, e]
                            if cutlass.const_expr(self.warps == 1)
                            else Float32(0.0)
                        )
                        if cutlass.const_expr(self.warps > 1):
                            for w in cutlass.range_constexpr(self.warps):
                                total = (
                                    total
                                    + partials[
                                        ((mt * self.warps + w) * _LANES + lane) * 4 + e
                                    ]
                                )
                        feature = first + group + (8 if e >= 2 else 0)
                        row = Int32(mt * 8) + quad * 2 + (e % 2)
                        if row < rows:
                            addr = (
                                logits_base
                                + (Int64(row) * logits_stride + Int64(feature)) * Int64(4)
                            )
                            _st_global_wb_f32(addr, total)
            cute.arch.sync_threads()
            if Int32(thread) == 0:
                old_r = _atomic_add_gpu_u32(route_flag_addr, Uint32(1))
                last_flag[Int32(1)] = (
                    Uint32(1) if old_r == Uint32(self.n_blocks - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
        else:
            tile_elems = self.max_m_tiles * 128
            scratch_base = Int64(scratch.toint())
            sbase = (Int64(n_tile) * self.split_k + Int64(k_split)) * tile_elems
            for mt in cutlass.range_constexpr(self.max_m_tiles):
                if warp == Int32(mt % self.warps):
                    t0 = acc[mt, 0] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                    t1 = acc[mt, 1] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                    t2 = acc[mt, 2] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                    t3 = acc[mt, 3] if cutlass.const_expr(self.warps == 1) else Float32(0.0)
                    if cutlass.const_expr(self.warps > 1):
                        for w in cutlass.range_constexpr(self.warps):
                            pbase = ((mt * self.warps + w) * _LANES + lane) * 4
                            t0 = t0 + partials[pbase + 0]
                            t1 = t1 + partials[pbase + 1]
                            t2 = t2 + partials[pbase + 2]
                            t3 = t3 + partials[pbase + 3]
                    vaddr = scratch_base + (sbase + Int64((mt * _LANES + lane) * 4)) * Int64(4)
                    _st_global_wb_v4_f32(vaddr, t0, t1, t2, t3)
            cute.arch.sync_threads()
            flag_addr = flags_base + Int64(n_tile) * Int64(4)
            if Int32(thread) == 0:
                old = _atomic_add_gpu_u32(flag_addr, Uint32(1))
                last_flag[Int32(0)] = (
                    Uint32(1) if old == Uint32(self.split_k - 1) else Uint32(0)
                )
            cute.arch.sync_threads()
            if last_flag[Int32(0)] == Uint32(1):
                tbase = Int64(n_tile) * self.split_k * tile_elems
                for mt in cutlass.range_constexpr(self.max_m_tiles):
                    if warp == Int32(mt % self.warps):
                        s0 = Float32(0.0)
                        s1 = Float32(0.0)
                        s2 = Float32(0.0)
                        s3 = Float32(0.0)
                        lane_off = Int64((mt * _LANES + lane) * 4)
                        for sp in cutlass.range_constexpr(self.split_k):
                            raddr = (
                                scratch_base
                                + (tbase + Int64(sp) * tile_elems + lane_off) * Int64(4)
                            )
                            v0, v1, v2, v3 = _ld_global_cg_v4_f32(raddr)
                            s0 = s0 + v0
                            s1 = s1 + v1
                            s2 = s2 + v2
                            s3 = s3 + v3
                        f_lo = first + group
                        f_hi = first + group + 8
                        r0 = Int32(mt * 8) + quad * 2
                        r1 = r0 + 1
                        if r0 < rows:
                            _st_global_wb_f32(
                                logits_base + (Int64(r0) * logits_stride + Int64(f_lo)) * Int64(4),
                                s0,
                            )
                            _st_global_wb_f32(
                                logits_base + (Int64(r0) * logits_stride + Int64(f_hi)) * Int64(4),
                                s2,
                            )
                        if r1 < rows:
                            _st_global_wb_f32(
                                logits_base + (Int64(r1) * logits_stride + Int64(f_lo)) * Int64(4),
                                s1,
                            )
                            _st_global_wb_f32(
                                logits_base + (Int64(r1) * logits_stride + Int64(f_hi)) * Int64(4),
                                s3,
                            )
                cute.arch.sync_threads()
                if Int32(thread) == 0:
                    _st_global_release_u32(flag_addr, Uint32(0))
                    old_r = _atomic_add_gpu_u32(route_flag_addr, Uint32(1))
                    last_flag[Int32(1)] = (
                        Uint32(1) if old_r == Uint32(self.n_blocks - 1) else Uint32(0)
                    )
                cute.arch.sync_threads()

        # Exactly one CTA across the entire grid enters the L2-resident top-k epilogue.
        if last_flag[Int32(1)] == Uint32(1):
            groups = self.n // 32
            row_iters = (self.max_rows + self.warps - 1) // self.warps
            if cutlass.const_expr(self.has_correction_bias):
                biases = [
                    correction_bias[Int32(g * 32) + lane] for g in range(groups)
                ]
            for rg in cutlass.range_constexpr(row_iters):
                row = Int32(rg * self.warps) + warp
                if row < valid_rows:
                    row_base = logits_base + Int64(row) * logits_stride * Int64(4)
                    raw = [
                        _ld_global_cg_f32(
                            row_base + Int64(g * 32 + lane) * Int64(4)
                        )
                        for g in range(groups)
                    ]
                    sc = [_sigmoid_f32(raw[g]) for g in range(groups)]
                    if cutlass.const_expr(self.has_correction_bias):
                        keys = [
                            _order_key_f32(sc[g] + biases[g]) for g in range(groups)
                        ]
                    else:
                        keys = [_order_key_f32(sc[g]) for g in range(groups)]

                    chosen_id = Int32(0)
                    chosen_logit = Float32(0.0)
                    chosen_score = Float32(0.0)

                    for slot in cutlass.range_constexpr(self.top_k):
                        best_key = keys[0]
                        best_id = lane
                        for g in cutlass.range_constexpr(1, groups):
                            k_val = keys[g]
                            eid = Int32(g * 32) + lane
                            if k_val >= best_key:
                                best_key = k_val
                                best_id = eid

                        warp_key = _redux_max_u32(best_key)
                        tie_id = best_id if best_key == warp_key else Int32(-1)
                        win_id = _redux_max_s32(tie_id)

                        owner_lane = win_id & Int32(31)
                        owner_g = win_id >> Int32(5)
                        local_l = Float32(0.0)
                        local_s = Float32(0.0)
                        for g in cutlass.range_constexpr(groups):
                            if lane == owner_lane and Int32(g) == owner_g:
                                local_l = raw[g]
                                local_s = sc[g]
                                keys[g] = Uint32(0)

                        win_l = cute.arch.shuffle_sync(local_l, owner_lane)
                        win_s = cute.arch.shuffle_sync(local_s, owner_lane)

                        if lane == Int32(slot):
                            chosen_id = win_id
                            chosen_logit = win_l
                            chosen_score = win_s

                    if cutlass.const_expr(self.renormalize):
                        contrib = (
                            chosen_score if lane < Int32(self.top_k) else Float32(0.0)
                        )
                        denom = warp_reduce(contrib, _sum) + Float32(1e-20)
                        chosen_weight = (chosen_score / denom) * Float32(
                            self.routed_scaling_factor
                        )
                    else:
                        chosen_weight = chosen_score * Float32(
                            self.routed_scaling_factor
                        )

                    if lane < Int32(self.top_k):
                        out_idx = Int64(row) * Int64(self.top_k) + Int64(lane)
                        selected[out_idx] = chosen_logit
                        ids[out_idx] = chosen_id
                        weights[out_idx] = chosen_weight
                elif row < rows:
                    if lane < Int32(self.top_k):
                        out_idx = Int64(row) * Int64(self.top_k) + Int64(lane)
                        selected[out_idx] = Float32(0.0)
                        ids[out_idx] = Int32(-1)
                        weights[out_idx] = Float32(0.0)

            cute.arch.sync_threads()
            if Int32(thread) == 0:
                _st_global_release_u32(route_flag_addr, Uint32(0))

        if cutlass.const_expr(self.use_pdl):
            cute.arch.sync_threads()
            cute.arch.griddepcontrol_launch_dependents()


def fused_router_scratch_shape(
    max_rows: int, experts: int, split_k: int
) -> tuple[int, int]:
    """Return ``(scratch_f32_elems, flags_u32_elems)`` for a fused router config."""
    n_blocks = int(experts) // 16
    max_m_tiles = (int(max_rows) + 7) // 8
    scratch_elems = n_blocks * int(split_k) * max_m_tiles * 128 if split_k > 1 else 4
    flags_elems = n_blocks + 1
    return scratch_elems, flags_elems


def compile_fused_sigmoid_router(
    *,
    device,
    hidden: int = 4096,
    experts: int = 288,
    top_k: int = 8,
    max_rows: int = 8,
    split_k: int = 8,
    has_correction_bias: bool = True,
    renormalize: bool = True,
    routed_scaling_factor: float = 2.5,
    use_pdl: bool | None = None,
):
    """Compile a single-launch Tensor-Core BF16 projection + FP32 sigmoid top-k router.

    Status:
        Experimental SM120/SM121 (`b12x`) kernel. Callers opt in explicitly by
        invoking `compile_fused_sigmoid_router(...)` and passing caller-owned
        workspace buffers (`logits`, `scratch`, `flags`) allocated with
        `fused_router_scratch_shape`.

    Preconditions and Workspace Lifecycle:
        - `flags` counters must be zero-initialized before first use.
        - `scratch` and `flags` must remain exclusive to a single in-flight
          invocation; concurrent launches on separate streams must use distinct
          workspace buffers.
        - The kernel resets its own completion counters before exit, so ordered
          replays (including repeated CUDA graph replays on the same stream)
          may reuse the same `scratch` and `flags` buffers without host-side
          re-zeroing.

    Limitations:
        - Supports SM12x CUDA devices only, BF16 `source`/`weight`, FP32
          `logits`/`scratch`/`correction_bias`/`selected`/`weights`, and
          `uint32` `flags`.
        - Requires `1 <= max_rows <= 32`, `hidden` divisible by 32, `experts`
          a multiple of 32 up to 1024, `1 <= top_k <= min(32, experts)`, and
          `1 <= split_k <= 65535` dividing `hidden // tc_chunk_k(hidden)`.
    """
    if any(
        type(v) is not int for v in (hidden, experts, top_k, max_rows, split_k)
    ):
        raise ValueError("router dimensions and tile sizes must be integers")
    if torch.device(device).type != "cuda":
        raise ValueError("fused sigmoid router requires a CUDA device")

    ordinal = torch.device(device).index
    if ordinal is None:
        ordinal = torch.cuda.current_device()
    expected_device = torch.device("cuda", ordinal)
    max_m_tiles = (max_rows + 7) // 8
    rounded_max_rows = max_m_tiles * 8
    min_scratch_elems, min_flags_elems = fused_router_scratch_shape(
        rounded_max_rows, experts, split_k
    )

    resolved_pdl = (
        (
            _ROUTER_PDL
            and sm120_consumer_pdl_enabled(
                ordinal, env_var="B12X_FUSED_ROUTER_PDL", default=True
            )
        )
        if use_pdl is None
        else bool(use_pdl)
    )
    kernel = FusedTensorCoreSigmoidRouterKernel(
        hidden=hidden,
        experts=experts,
        top_k=top_k,
        max_rows=rounded_max_rows,
        split_k=split_k,
        has_correction_bias=bool(has_correction_bias),
        renormalize=bool(renormalize),
        routed_scaling_factor=float(routed_scaling_factor),
        use_pdl=resolved_pdl,
    )

    spec = KernelCompileSpec.from_key(
        "moe.fused_tc_sigmoid_router",
        5,
        (
            hidden,
            experts,
            top_k,
            max_m_tiles,
            split_k,
            bool(has_correction_bias),
            bool(renormalize),
            float(routed_scaling_factor),
            ("pdl", int(resolved_pdl)),
        ),
    )

    def ptr(dtype, address, align):
        return make_ptr(dtype, address, cute.AddressSpace.gmem, assumed_align=align)

    with torch.cuda.device(ordinal):
        raw = compile_kernel(
            kernel,
            ptr(BFloat16, 16, 16),
            ptr(BFloat16, 16, 16),
            ptr(Float32, 16, 4),
            ptr(Float32, 16, 16),
            ptr(Float32, 16, 16),
            ptr(Uint32, 16, 4),
            ptr(Float32, 16, 4),
            ptr(Int32, 16, 4),
            ptr(Float32, 16, 4),
            Int32(1),
            Int64(hidden),
            ptr(Int32, 16, 4),
            Int32(0),
            current_cuda_stream(),
            compile_spec=spec,
        )

    dummy_bias_ptr = ptr(Float32, 16, 4)
    dummy_valid_ptr = ptr(Int32, 16, 4)

    def run(
        source: torch.Tensor,
        weight: torch.Tensor,
        correction_bias: torch.Tensor | None,
        logits: torch.Tensor,
        scratch: torch.Tensor,
        flags: torch.Tensor,
        selected: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        num_valid_tokens: torch.Tensor | None = None,
    ) -> None:
        if source.ndim != 2:
            raise ValueError(
                f"source must be a 2D tensor [rows, {hidden}], got ndim={source.ndim}"
            )
        rows = source.shape[0]
        if rows == 0:
            return
        if rows > rounded_max_rows:
            raise ValueError(
                f"rows={rows} exceeds prepared max_rows={rounded_max_rows}"
            )
        if (
            source.shape[1] != hidden
            or source.stride(1) != 1
            or source.stride(0) % 8 != 0
            or source.dtype != torch.bfloat16
            or source.device != expected_device
            or weight.shape != (experts, hidden)
            or not weight.is_contiguous()
            or weight.dtype != torch.bfloat16
            or weight.device != expected_device
            or logits.shape != (rows, experts)
            or not logits.is_contiguous()
            or logits.dtype != torch.float32
            or logits.device != expected_device
            or scratch.dtype != torch.float32
            or not scratch.is_contiguous()
            or scratch.numel() < min_scratch_elems
            or scratch.device != expected_device
            or flags.dtype != torch.uint32
            or not flags.is_contiguous()
            or flags.numel() < min_flags_elems
            or flags.device != expected_device
            or selected.shape != (rows, top_k)
            or not selected.is_contiguous()
            or selected.dtype != torch.float32
            or selected.device != expected_device
            or ids.shape != (rows, top_k)
            or not ids.is_contiguous()
            or ids.dtype != torch.int32
            or ids.device != expected_device
            or weights.shape != (rows, top_k)
            or not weights.is_contiguous()
            or weights.dtype != torch.float32
            or weights.device != expected_device
        ):
            raise ValueError(
                "fused sigmoid router operands must match prepared shapes, dtypes, and device"
            )
        if has_correction_bias:
            if (
                correction_bias is None
                or correction_bias.shape != (experts,)
                or not correction_bias.is_contiguous()
                or correction_bias.dtype != torch.float32
                or correction_bias.device != expected_device
            ):
                raise ValueError(
                    "correction_bias must be contiguous FP32 [experts] on the router device"
                )
            bias_ptr = ptr(Float32, correction_bias.data_ptr(), 4)
        else:
            bias_ptr = dummy_bias_ptr
        if num_valid_tokens is not None:
            if (
                num_valid_tokens.dtype != torch.int32
                or num_valid_tokens.ndim > 1
                or num_valid_tokens.numel() != 1
                or not num_valid_tokens.is_contiguous()
                or num_valid_tokens.device != expected_device
            ):
                raise ValueError(
                    "num_valid_tokens must be a contiguous int32 1-element tensor on the router device"
                )
            valid_ptr = ptr(Int32, num_valid_tokens.data_ptr(), 4)
            has_valid_flag = Int32(1)
        else:
            valid_ptr = dummy_valid_ptr
            has_valid_flag = Int32(0)
        if (
            source.data_ptr() % 16
            or weight.data_ptr() % 16
            or logits.data_ptr() % 16
            or scratch.data_ptr() % 16
        ):
            raise ValueError("source, weight, logits, and scratch must be 16-byte aligned")

        with torch.cuda.device(ordinal):
            run_compiled(
                raw,
                (
                    ptr(BFloat16, source.data_ptr(), 16),
                    ptr(BFloat16, weight.data_ptr(), 16),
                    bias_ptr,
                    ptr(Float32, logits.data_ptr(), 16),
                    ptr(Float32, scratch.data_ptr(), 16),
                    ptr(Uint32, flags.data_ptr(), 4),
                    ptr(Float32, selected.data_ptr(), 4),
                    ptr(Int32, ids.data_ptr(), 4),
                    ptr(Float32, weights.data_ptr(), 4),
                    Int32(rows),
                    Int64(source.stride(0)),
                    valid_ptr,
                    has_valid_flag,
                    current_cuda_stream(),
                ),
            )

    return attach_programs(run, raw)
