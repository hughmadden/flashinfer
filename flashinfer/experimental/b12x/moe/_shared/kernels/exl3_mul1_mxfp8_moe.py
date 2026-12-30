"""16-warp (8N x 2K) Zero-LUT, Zero-B-SMEM W2.5A8-MXFP8 MoE kernels for EXL3 MUL1.

Designed for full-rotation half-bit EXL3 MUL1 MoE layers (e.g. ``2.5 bpw``,
per-expert distinct ``gate_suh`` / ``up_suh`` / ``gate_svh`` / ``up_svh`` /
``down_suh`` / ``down_svh``, ``intermediate_hadamard=False``, optional
``swiglu_limit``). Shares the canonical ``trellis_t256_proj`` weight tensors
directly with ``W4A16`` decode — zero duplicate weight buffers in VRAM.

Architecture (SM120/SM121):
  - Procedural ``MUL1`` decode via ``packed_decode_trellis_mul1_e4m3_to_e4m3x8``:
    eliminates the 64 KiB LUT in SMEM.
  - ``Exl3Mul1InputBoundaryKernel``: k128-parallel packed-row boundary applying
    per-expert ``gate_suh`` / ``up_suh``, warp-register ``H128``, register-only
    K32 permutation, and UE8M0 MXFP8 quantization (ZERO SMEM, ZERO barriers).
  - ``Exl3Mul1MxFC1Kernel16W``: ``block_size=96`` (eliminates spillover weight
    re-reads at T=4096, E=384, K=6), sequential ``gate``-then-``up`` K-loops
    (cuts accumulator regs and A-stage SMEM in half, contiguous DRAM reads over
    ``w1`` then ``w3``), fusing ``H128``, ``gate_svh`` / ``up_svh``,
    ``swiglu_limit``, ``SiLU``, ``down_suh``, ``H128``, and MXFP8 K32 quant.
  - ``Exl3Mul1MxFC2Kernel16W``: ``block_size=96``, ``tile_n=128`` (1 H128 block
    per CTA, 48 acc regs max), ``n_group`` L2-hot column strips, fusing
    ``H128``, per-expert ``down_svh``, router weights, and atomic scatter-add
    (``bf16x2`` or ``v2.f32``) with zero separate output boundary or top-k sum.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import Float32, Int32, Int64, Uint32, Uint64

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v4_f32,
    scatter_add_bf16x2,
    st_shared_f32,
    st_shared_i32,
)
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
    ld_global_nc_u32,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x._lib.intrinsics.trellis import packed_decode_trellis_mul1_e4m3_to_e4m3x8
from b12x.moe._shared.kernels.exl3_mxfp8_moe import (
    _ld_global_nc_noalloc_l2_hint_u32,
    _ld_shared_v2_f32,
    _red_add_global_v2_f32,
    _st_shared_v2_f32,
    _warp_sum_i32,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_half_lane_geom_pair
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


@cute.jit
def _quant_k32_perm_warp(
    o0: Float32,
    o1: Float32,
    o2: Float32,
    o3: Float32,
    lane: Int32,
):
    """Quantize one K32 block per 8 lanes in registers with trellis K32 perm."""
    bmax = fmax_f32(
        fmax_f32(fabs_f32(o0), fabs_f32(o1)),
        fmax_f32(fabs_f32(o2), fabs_f32(o3)),
    )
    bmax = fmax_f32(bmax, cute.arch.shuffle_sync_bfly(bmax, offset=1))
    bmax = fmax_f32(bmax, cute.arch.shuffle_sync_bfly(bmax, offset=2))
    bmax = fmax_f32(bmax, cute.arch.shuffle_sync_bfly(bmax, offset=4))
    _, scale_byte = pow2_ceil_ue8m0(bmax * Float32(1.0 / FLOAT8_E4M3_MAX))
    inv_scale = ue8m0_to_output_scale(scale_byte)
    s0 = o0 * inv_scale
    s1 = o1 * inv_scale
    s2 = o2 * inv_scale
    s3 = o3 * inv_scale

    k32_local = lane >> Int32(3)
    sub_lane = lane & Int32(7)
    lane_base = k32_local << Int32(3)
    p_base = ((sub_lane >> Int32(2)) << Int32(4)) + (
        (((sub_lane & Int32(1)) << Int32(2)) | (sub_lane & Int32(2)))
        ^ (sub_lane & Int32(4))
    )
    src0 = lane_base + (p_base >> Int32(2))
    src1 = src0 + Int32(2)
    hi_pair = (p_base & Int32(2)) != Int32(0)

    a0 = cute.arch.shuffle_sync(s0, src0)
    a1 = cute.arch.shuffle_sync(s1, src0)
    a2 = cute.arch.shuffle_sync(s2, src0)
    a3 = cute.arch.shuffle_sync(s3, src0)
    b0 = cute.arch.shuffle_sync(s0, src1)
    b1 = cute.arch.shuffle_sync(s1, src1)
    b2 = cute.arch.shuffle_sync(s2, src1)
    b3 = cute.arch.shuffle_sync(s3, src1)

    q0 = a2 if hi_pair else a0
    q1 = a3 if hi_pair else a1
    q2 = b2 if hi_pair else b0
    q3 = b3 if hi_pair else b1
    return cvt_f32x4_to_e4m3x4(q0, q1, q2, q3), scale_byte & Uint32(0xFF)


@cute.jit
def _load_trellis25_k32_raw_u32(
    w_u32: cute.Tensor,
    base0_gmem: Int64,
    k16_stride_u32: Int64,
    lane: Int32,
    l2_policy: Uint64 | None = None,
):
    """Load the two 20-word 2.5 bpw trellis_t256 tiles of one K32 slice."""
    r0 = Uint32(0)
    r1 = Uint32(0)
    if lane < Int32(20):
        idx0 = base0_gmem + Int64(lane)
        ptr0 = get_ptr_as_int64(w_u32, idx0)
        ptr1 = get_ptr_as_int64(w_u32, idx0 + k16_stride_u32)
        if cutlass.const_expr(l2_policy is not None):
            r0 = _ld_global_nc_noalloc_l2_hint_u32(ptr0, l2_policy)
            r1 = _ld_global_nc_noalloc_l2_hint_u32(ptr1, l2_policy)
        else:
            r0 = ld_global_nc_u32(ptr0)
            r1 = ld_global_nc_u32(ptr1)
    return r0, r1


@cute.jit
def _decode_reg_k32_pair_both_25(
    raw_k0: Uint32,
    raw_k1: Uint32,
    lane: Int32,
    ia: Int32,
    ib: Int32,
    s_late: Int32,
):
    """Decode one K32xN16 pair of 2.5 bpw MUL1 trellis tiles into MMA B regs."""
    early_shift = Uint64(s_late + Int32(10))
    late_shift = Uint64(s_late)

    a0 = Uint32(cute.arch.shuffle_sync(raw_k0, ia))
    b0 = Uint32(cute.arch.shuffle_sync(raw_k0, ib))
    m0 = (Uint64(a0) << Uint64(32)) | Uint64(b0)
    wa0 = Uint32(m0 >> late_shift)
    wb0 = Uint32(m0 >> early_shift)
    e0_lo, e0_hi = packed_decode_trellis_mul1_e4m3_to_e4m3x8(wa0, wb0, 2.5)

    a1 = Uint32(cute.arch.shuffle_sync(raw_k1, ia))
    b1 = Uint32(cute.arch.shuffle_sync(raw_k1, ib))
    m1 = (Uint64(a1) << Uint64(32)) | Uint64(b1)
    wa1 = Uint32(m1 >> late_shift)
    wb1 = Uint32(m1 >> early_shift)
    e1_lo, e1_hi = packed_decode_trellis_mul1_e4m3_to_e4m3x8(wa1, wb1, 2.5)

    c = lane & Int32(3)
    own_lo = e0_lo
    own_hi = e0_hi
    send_lo = e1_lo
    send_hi = e1_hi
    if c >= Int32(2):
        own_lo = e1_lo
        own_hi = e1_hi
        send_lo = e0_lo
        send_hi = e0_hi
    peer_lo = Uint32(cute.arch.shuffle_sync_bfly(send_lo, offset=2))
    peer_hi = Uint32(cute.arch.shuffle_sync_bfly(send_hi, offset=2))
    return own_lo, peer_lo, own_hi, peer_hi


class Exl3Mul1InputBoundaryKernel:
    """k128-parallel packed-row ``x * {gate,up}_suh[e] -> H128 -> MXFP8 K32 perm``."""

    num_warps = 4
    threads_per_cta = 128

    def __init__(self, *, top_k: int, tile_m: int = 96):
        if tile_m % 16 != 0:
            raise ValueError(f"tile_m must be a multiple of 16, got {tile_m}")
        self.top_k = int(top_k)
        self.tile_m = int(tile_m)

    @cute.jit
    def __call__(
        self,
        x_in: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        a_gate_u32: cute.Tensor,
        a_gate_scales_u32: cute.Tensor,
        a_up_u32: cute.Tensor,
        a_up_scales_u32: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        live_routes: cutlass.Int32,
        input_k128_tiles: cutlass.Int32,
        grid_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            x_in,
            gate_suh,
            up_suh,
            a_gate_u32,
            a_gate_scales_u32,
            a_up_u32,
            a_up_scales_u32,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            live_routes,
            input_k128_tiles,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        x_in: cute.Tensor,
        gate_suh: cute.Tensor,
        up_suh: cute.Tensor,
        a_gate_u32: cute.Tensor,
        a_gate_scales_u32: cute.Tensor,
        a_up_u32: cute.Tensor,
        a_up_scales_u32: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        live_routes: cutlass.Int32,
        input_k128_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp = tid >> Int32(5)
        lane = tid & Int32(31)

        num_m_tiles = packed_route_count[Int32(0)].to(Int32) // Int32(self.tile_m)
        words_per_row = input_k128_tiles * Int32(32)
        rows_per_cta = Int32(self.num_warps)
        row_groups_per_tile = Int32(self.tile_m // self.num_warps)
        task_tail = num_m_tiles * row_groups_per_tile * input_k128_tiles
        task = Int32(bidx)
        while task < task_tail:
            k128_tile = task % input_k128_tiles
            tmp = task // input_k128_tiles
            row_group = tmp % row_groups_per_tile
            m_tile = tmp // row_groups_per_tile
            expert_idx = block_expert_ids[m_tile].to(Int32)
            row_in_tile = row_group * rows_per_cta + warp
            if expert_idx >= Int32(0):
                r = packed_route_indices[m_tile * Int32(self.tile_m) + row_in_tile].to(Int32)
                if r >= Int32(0) and r < live_routes:
                    tok = r // Int32(self.top_k)
                    col = k128_tile * Int32(128) + lane * Int32(4)

                    x0 = x_in[tok, col + Int32(0)].to(Float32)
                    x1 = x_in[tok, col + Int32(1)].to(Float32)
                    x2 = x_in[tok, col + Int32(2)].to(Float32)
                    x3 = x_in[tok, col + Int32(3)].to(Float32)

                    gs0 = gate_suh[expert_idx, col + Int32(0)].to(Float32)
                    gs1 = gate_suh[expert_idx, col + Int32(1)].to(Float32)
                    gs2 = gate_suh[expert_idx, col + Int32(2)].to(Float32)
                    gs3 = gate_suh[expert_idx, col + Int32(3)].to(Float32)
                    g0, g1, g2, g3 = _w4a8_had128_quad(
                        x0 * gs0, x1 * gs1, x2 * gs2, x3 * gs3, lane
                    )
                    gp, gsb = _quant_k32_perm_warp(g0, g1, g2, g3, lane)

                    us0 = up_suh[expert_idx, col + Int32(0)].to(Float32)
                    us1 = up_suh[expert_idx, col + Int32(1)].to(Float32)
                    us2 = up_suh[expert_idx, col + Int32(2)].to(Float32)
                    us3 = up_suh[expert_idx, col + Int32(3)].to(Float32)
                    u0, u1, u2, u3 = _w4a8_had128_quad(
                        x0 * us0, x1 * us1, x2 * us2, x3 * us3, lane
                    )
                    up_p, usb = _quant_k32_perm_warp(u0, u1, u2, u3, lane)

                    phys_row = Int64(m_tile) * Int64(self.tile_m) + Int64(row_in_tile)
                    dst_word = phys_row * Int64(words_per_row) + Int64(
                        k128_tile * Int32(32) + lane
                    )
                    a_gate_u32[dst_word] = gp
                    a_up_u32[dst_word] = up_p

                    gsb1 = Uint32(cute.arch.shuffle_sync(gsb, Int32(8)))
                    gsb2 = Uint32(cute.arch.shuffle_sync(gsb, Int32(16)))
                    gsb3 = Uint32(cute.arch.shuffle_sync(gsb, Int32(24)))
                    usb1 = Uint32(cute.arch.shuffle_sync(usb, Int32(8)))
                    usb2 = Uint32(cute.arch.shuffle_sync(usb, Int32(16)))
                    usb3 = Uint32(cute.arch.shuffle_sync(usb, Int32(24)))
                    if lane == Int32(0):
                        sf_idx = phys_row * Int64(input_k128_tiles) + Int64(k128_tile)
                        a_gate_scales_u32[sf_idx] = (
                            gsb
                            | (gsb1 << Uint32(8))
                            | (gsb2 << Uint32(16))
                            | (gsb3 << Uint32(24))
                        )
                        a_up_scales_u32[sf_idx] = (
                            usb
                            | (usb1 << Uint32(8))
                            | (usb2 << Uint32(16))
                            | (usb3 << Uint32(24))
                        )
            task += Int32(gdimx)


class Exl3Mul1MxFC1Kernel16W:
    """16-warp (8N x 2K) Zero-LUT, Zero-B-SMEM, sequential gate-then-up FC1.

    Supports ``tile_m=96`` (covering >99.99% of uniform experts at T=4096,
    E=384, K=6 in a single tile with ZERO spillover weight re-reads!).
    Running ``gate`` (``w13[0]``) then ``up`` (``w13[1]``) cuts accumulator
    register count and A-stage SMEM in half while streaming ``w1`` and ``w3``
    contiguously through DRAM.
    """

    tile_n = 128
    tile_k = 128
    num_warps = 16
    threads_per_cta = 512

    def __init__(
        self,
        *,
        top_k: int,
        tile_m: int = 96,
        swiglu_limit: float | None = 10.0,
        stages: int = 2,
        fast_math: bool = True,
        min_blocks_per_mp: int = 1,
        use_l2_evict_first: bool = False,
    ):
        if tile_m not in (64, 96):
            raise ValueError(f"tile_m must be 64 or 96, got {tile_m}")
        if stages not in (2, 3):
            raise ValueError(f"stages must be 2 or 3, got {stages}")
        self.top_k = int(top_k)
        self.tile_m = int(tile_m)
        self.swiglu_limit = None if swiglu_limit is None else float(swiglu_limit)
        self.stages = int(stages)
        self.fast_math = bool(fast_math)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.use_l2_evict_first = bool(use_l2_evict_first)

        # Single A matrix per stage (gate pass then up pass)!
        self.a_payload_bytes = self.tile_m * self.tile_k  # 12,288 B at M=96
        self.sfa_bytes = self.tile_m * 4                  # 384 B at M=96
        self.stage_bytes = self.a_payload_bytes + self.sfa_bytes  # 12,672 B
        self.pipeline_bytes = self.stages * self.stage_bytes  # 25,344 B (stages=2)

        # gate_smem holds all reduced [tile_m, 128] FP32 rows across the up pass.
        # up_smem (32 rows = 16 KiB) reuses pipeline_bytes during the epilogue.
        self.epilogue_chunk_bytes = 32 * self.tile_n * 4  # 16,384 B
        self.work_bytes = max(self.pipeline_bytes, self.epilogue_chunk_bytes)
        self.gate_smem_offset = self.work_bytes
        self.gate_smem_bytes = self.tile_m * self.tile_n * 4  # 49,152 B at M=96
        self.meta_smem_offset = self.gate_smem_offset + self.gate_smem_bytes
        self.total_smem_bytes = self.meta_smem_offset + 16
        if self.total_smem_bytes > 101376:
            raise ValueError(
                f"SMEM footprint {self.total_smem_bytes} exceeds 101,376 B"
            )
        self.shared_words = (self.total_smem_bytes + 3) // 4

    @cute.jit
    def __call__(
        self,
        a_gate_u32: cute.Tensor,
        a_gate_scales_u32: cute.Tensor,
        a_up_u32: cute.Tensor,
        a_up_scales_u32: cute.Tensor,
        w13_u32: cute.Tensor,
        intermediate_u32: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        live_routes: cutlass.Int32,
        rows_capacity: cutlass.Int32,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        grid_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            a_gate_u32,
            a_gate_scales_u32,
            a_up_u32,
            a_up_scales_u32,
            w13_u32,
            intermediate_u32,
            intermediate_rotations,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            live_routes,
            rows_capacity,
            input_k128_tiles,
            intermediate_tiles,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp,
            preferred_smem_carveout=100,
            stream=stream,
        )

    @cute.jit
    def _activated(self, gate: Float32, up: Float32) -> Float32:
        if cutlass.const_expr(self.swiglu_limit is not None):
            lim = Float32(self.swiglu_limit)
            gate = cutlass.select_(gate > lim, lim, gate)
            up = cutlass.select_(up > lim, lim, up)
            up = cutlass.select_(up < -lim, -lim, up)
        sigmoid = cute.arch.rcp_approx(
            Float32(1.0) + cute.math.exp(-gate, fastmath=self.fast_math)
        )
        return gate * sigmoid * up

    @cute.jit
    def _stage_a_slice(
        self,
        a_u32: cute.Tensor,
        a_scales_u32: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        m_tile: Int32,
        k128_slice: Int32,
        input_k128_tiles: Int32,
        compute_m: cutlass.Constexpr[int],
    ):
        stage = k128_slice % Int32(self.stages)
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base
        sfa_base = stage_base + Int32(self.a_payload_bytes)

        words_per_row = input_k128_tiles * Int32(32)
        phys_row_base = m_tile * Int32(self.tile_m)
        total_vecs = int(compute_m) * 8
        for idx_it in cutlass.range_constexpr((total_vecs + 511) // 512):
            vidx = tid + Int32(idx_it * 512)
            if vidx < Int32(total_vecs):
                row = vidx >> Int32(3)
                vec = vidx & Int32(7)
                phys_vec = vec ^ ((row & Int32(3)) << Int32(1))
                src_word = Int64(phys_row_base + row) * Int64(words_per_row) + Int64(
                    k128_slice * Int32(32) + (vec << Int32(2))
                )
                cp_async4_shared_global(
                    a_base + (row << Int32(7)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(a_u32, src_word),
                )
        if tid < Int32(compute_m):
            sf_src = Int64(phys_row_base + tid) * Int64(input_k128_tiles) + Int64(
                k128_slice
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(a_scales_u32, sf_src),
            )

    @cute.jit
    def _gemm_reduce_into_smem(
        self,
        a_u32: cute.Tensor,
        a_scales_u32: cute.Tensor,
        w_u32: cute.Tensor,
        w_base: Int64,
        tr_k16_stride: Int64,
        dst_smem: Int32,
        dst_is_chunked: cutlass.Constexpr[bool],
        smem_base: Int32,
        tid: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
        warp_n: Int32,
        warp_k: Int32,
        tr_ia: Int32,
        tr_ib: Int32,
        tr_s_late: Int32,
        m_tile: Int32,
        input_k128_tiles: Int32,
        l2_policy: Uint64 | None,
        compute_m: cutlass.Constexpr[int],
    ):
        tr_k128_step = Int64(8) * tr_k16_stride
        tr_k32_step = Int64(2) * tr_k16_stride

        for preload in cutlass.range_constexpr(self.stages - 1):
            if Int32(preload) < input_k128_tiles:
                self._stage_a_slice(
                    a_u32, a_scales_u32, smem_base, tid, m_tile,
                    Int32(preload), input_k128_tiles, compute_m,
                )
            cute.arch.cp_async_commit_group()

        slice_base = w_base
        r0_k0, r0_k1 = _load_trellis25_k32_raw_u32(
            w_u32, slice_base, tr_k16_stride, lane, l2_policy
        )
        r1_k0, r1_k1 = _load_trellis25_k32_raw_u32(
            w_u32, slice_base + tr_k32_step, tr_k16_stride, lane, l2_policy
        )

        m_blocks = int(compute_m) // 16
        acc = tuple(
            tuple(cute.make_rmem_tensor((4,), Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(2):
                acc[blk][nt].fill(0.0)

        unit_sfb = Uint32(0x7F7F7F7F)
        warp_k_scale_shift = Uint32(warp_k * Int32(16))
        sf_lane_off = q + ((lane & Int32(1)) << Int32(3))
        q_swiz = (q & Int32(3)) << Int32(1)
        c_sub = (c & Int32(1)) << Int32(3)

        k128_slice = Int32(0)
        while k128_slice < input_k128_tiles:
            stage = k128_slice % Int32(self.stages)
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base
            sfa_base = stage_base + Int32(self.a_payload_bytes)

            next_a_slice = k128_slice + Int32(self.stages - 1)
            if next_a_slice < input_k128_tiles:
                self._stage_a_slice(
                    a_u32, a_scales_u32, smem_base, tid, m_tile,
                    next_a_slice, input_k128_tiles, compute_m,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(self.stages - 1)
            cute.arch.sync_threads()

            n0_k0, n0_k1, n1_k0, n1_k1 = r0_k0, r0_k1, r1_k0, r1_k1
            next_b_base = slice_base + tr_k128_step
            if k128_slice + Int32(1) < input_k128_tiles:
                n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                    w_u32, next_b_base, tr_k16_stride, lane, l2_policy
                )
                n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                    w_u32, next_b_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                )

            for kb_local in cutlass.range_constexpr(2):
                kb = warp_k * Int32(2) + Int32(kb_local)
                u_phys = (kb * Int32(2) + (c >> Int32(1))) ^ q_swiz
                a_row_base = a_base + (q << Int32(7)) + (u_phys << Int32(4)) + c_sub
                if cutlass.const_expr(kb_local == 0):
                    lo0, lo1, hi0, hi1 = _decode_reg_k32_pair_both_25(
                        r0_k0, r0_k1, lane, tr_ia, tr_ib, tr_s_late
                    )
                else:
                    lo0, lo1, hi0, hi1 = _decode_reg_k32_pair_both_25(
                        r1_k0, r1_k1, lane, tr_ia, tr_ib, tr_s_late
                    )

                for blk in cutlass.range_constexpr(m_blocks):
                    asc = (
                        ld_shared_u32(
                            sfa_base + ((Int32(blk * 16) + sf_lane_off) << Int32(2))
                        )
                        >> warp_k_scale_shift
                    )
                    a_lo = a_row_base + Int32(blk * 16 * 128)
                    a0, a2 = ld_shared_v2_u32(a_lo)
                    a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 128))

                    ac0 = acc[blk][0]
                    p0, p1, p2, p3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        ac0[0], ac0[1], ac0[2], ac0[3],
                        a0, a1, a2, a3, lo0, lo1, asc, unit_sfb,
                        bid_a=kb_local, bid_b=0,
                    )
                    ac0[0], ac0[1], ac0[2], ac0[3] = p0, p1, p2, p3

                    ac1 = acc[blk][1]
                    p0, p1, p2, p3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        ac1[0], ac1[1], ac1[2], ac1[3],
                        a0, a1, a2, a3, hi0, hi1, asc, unit_sfb,
                        bid_a=kb_local, bid_b=0,
                    )
                    ac1[0], ac1[1], ac1[2], ac1[3] = p0, p1, p2, p3

            r0_k0, r0_k1, r1_k0, r1_k1 = n0_k0, n0_k1, n1_k0, n1_k1
            if k128_slice + Int32(self.stages) < input_k128_tiles:
                cute.arch.sync_threads()
            k128_slice += Int32(1)
            slice_base = next_b_base

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        # K-reduce straight into dst_smem when not chunked (gate pass).
        if cutlass.const_expr(not dst_is_chunked):
            col_base = warp_n * Int32(16) + (c << Int32(1))
            swiz_q = (q & Int32(3)) << Int32(3)
            if warp_k == Int32(0):
                for blk in cutlass.range_constexpr(m_blocks):
                    row_lo = Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        f = acc[blk][nt]
                        _st_shared_v2_f32(dst_smem + off_lo, f[0], f[1])
                        _st_shared_v2_f32(dst_smem + off_hi, f[2], f[3])
            cute.arch.sync_threads()
            if warp_k == Int32(1):
                for blk in cutlass.range_constexpr(m_blocks):
                    row_lo = Int32(blk * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        f = acc[blk][nt]
                        s0, s1 = _ld_shared_v2_f32(dst_smem + off_lo)
                        _st_shared_v2_f32(dst_smem + off_lo, s0 + f[0], s1 + f[1])
                        s2, s3 = _ld_shared_v2_f32(dst_smem + off_hi)
                        _st_shared_v2_f32(dst_smem + off_hi, s2 + f[2], s3 + f[3])
            cute.arch.sync_threads()
        return acc

    @cute.jit
    def _run_task(
        self,
        a_gate_u32: cute.Tensor,
        a_gate_scales_u32: cute.Tensor,
        a_up_u32: cute.Tensor,
        a_up_scales_u32: cute.Tensor,
        w13_u32: cute.Tensor,
        intermediate_u32: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        m_tile: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        input_k128_tiles: Int32,
        intermediate_tiles: Int32,
        l2_policy: Uint64 | None,
        compute_m: cutlass.Constexpr[int],
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        warp_n = warp_idx & Int32(7)
        warp_k = warp_idx >> Int32(3)

        tr_ia, tr_ib, tr_s_late = trellis256_half_lane_geom_pair(lane, 5)
        tr_n16_cnt = intermediate_tiles * Int32(8)
        tr_k16_stride = Int64(tr_n16_cnt * Int32(20))
        tr_eu = Int64(input_k128_tiles * Int32(8)) * tr_k16_stride
        tr_w13_half = Int64(w13_u32.shape[0]) >> Int64(1)
        tr_warp_col_base = (
            Int64(expert_idx) * tr_eu
            + Int64(output_tile * Int32(8) + warp_n) * Int64(20)
            + Int64(warp_k * Int32(4)) * tr_k16_stride
        )

        gate_smem = smem_base + Int32(self.gate_smem_offset)
        up_smem = smem_base

        # Pass 1: gate (w13[0]) -> reduced [compute_m, 128] FP32 into gate_smem.
        self._gemm_reduce_into_smem(
            a_gate_u32, a_gate_scales_u32, w13_u32, tr_warp_col_base,
            tr_k16_stride, gate_smem, False, smem_base, tid, lane, q, c,
            warp_n, warp_k, tr_ia, tr_ib, tr_s_late, m_tile,
            input_k128_tiles, l2_policy, compute_m,
        )

        # Pass 2: up (w13[1]) -> keep accumulators in registers (32..48 regs!).
        up_acc = self._gemm_reduce_into_smem(
            a_up_u32, a_up_scales_u32, w13_u32, tr_warp_col_base + tr_w13_half,
            tr_k16_stride, up_smem, True, smem_base, tid, lane, q, c,
            warp_n, warp_k, tr_ia, tr_ib, tr_s_late, m_tile,
            input_k128_tiles, l2_policy, compute_m,
        )

        # Epilogue: K-reduce up in chunks of 32 rows into up_smem, combine with gate_smem.
        inter_size = intermediate_tiles * Int32(128)
        col = output_tile * Int32(128) + lane * Int32(4)
        col_base = warp_n * Int32(16) + (c << Int32(1))
        swiz_q = (q & Int32(3)) << Int32(3)
        physical_row_base = Int64(m_tile) * Int64(self.tile_m)
        words_per_row = intermediate_tiles * Int32(32)
        sf_base = Int64(rows_capacity) * Int64(words_per_row)

        num_chunks = (int(compute_m) + 31) // 32
        blks_per_chunk = 1 if int(compute_m) == 16 else 2
        rows_per_warp = 1 if int(compute_m) == 16 else 2

        for ch in cutlass.range_constexpr(num_chunks):
            row_start = Int32(ch * 32)
            if warp_k == Int32(0):
                for hb in cutlass.range_constexpr(blks_per_chunk):
                    blk = ch * 2 + hb
                    row_lo = Int32(hb * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        uf = up_acc[blk][nt]
                        _st_shared_v2_f32(up_smem + off_lo, uf[0], uf[1])
                        _st_shared_v2_f32(up_smem + off_hi, uf[2], uf[3])
            cute.arch.sync_threads()
            if warp_k == Int32(1):
                for hb in cutlass.range_constexpr(blks_per_chunk):
                    blk = ch * 2 + hb
                    row_lo = Int32(hb * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        uf = up_acc[blk][nt]
                        u0, u1 = _ld_shared_v2_f32(up_smem + off_lo)
                        _st_shared_v2_f32(up_smem + off_lo, u0 + uf[0], u1 + uf[1])
                        u2, u3 = _ld_shared_v2_f32(up_smem + off_hi)
                        _st_shared_v2_f32(up_smem + off_hi, u2 + uf[2], u3 + uf[3])
            cute.arch.sync_threads()

            for r_it in cutlass.range_constexpr(rows_per_warp):
                local_row = warp_idx + Int32(r_it * 16)
                abs_row = row_start + local_row
                if abs_row < valid_rows:
                    up_row_off = local_row * Int32(128 * 4)
                    gate_row_off = abs_row * Int32(128 * 4)
                    row_swiz = (local_row & Int32(3)) << Int32(3)
                    ci = (lane * Int32(4)) ^ row_swiz
                    g0, g1, g2, g3 = ld_shared_v4_f32(
                        gate_smem + gate_row_off + (ci << Int32(2))
                    )
                    u0, u1, u2, u3 = ld_shared_v4_f32(
                        up_smem + up_row_off + (ci << Int32(2))
                    )

                    g0, g1, g2, g3 = _w4a8_had128_quad(g0, g1, g2, g3, lane)
                    u0, u1, u2, u3 = _w4a8_had128_quad(u0, u1, u2, u3, lane)

                    c_g = col
                    c_u = inter_size + col
                    c_d = Int32(2) * inter_size + col
                    g0 = g0 * intermediate_rotations[expert_idx, c_g + Int32(0)].to(Float32)
                    g1 = g1 * intermediate_rotations[expert_idx, c_g + Int32(1)].to(Float32)
                    g2 = g2 * intermediate_rotations[expert_idx, c_g + Int32(2)].to(Float32)
                    g3 = g3 * intermediate_rotations[expert_idx, c_g + Int32(3)].to(Float32)
                    u0 = u0 * intermediate_rotations[expert_idx, c_u + Int32(0)].to(Float32)
                    u1 = u1 * intermediate_rotations[expert_idx, c_u + Int32(1)].to(Float32)
                    u2 = u2 * intermediate_rotations[expert_idx, c_u + Int32(2)].to(Float32)
                    u3 = u3 * intermediate_rotations[expert_idx, c_u + Int32(3)].to(Float32)

                    o0 = self._activated(g0, u0) * intermediate_rotations[expert_idx, c_d + Int32(0)].to(Float32)
                    o1 = self._activated(g1, u1) * intermediate_rotations[expert_idx, c_d + Int32(1)].to(Float32)
                    o2 = self._activated(g2, u2) * intermediate_rotations[expert_idx, c_d + Int32(2)].to(Float32)
                    o3 = self._activated(g3, u3) * intermediate_rotations[expert_idx, c_d + Int32(3)].to(Float32)

                    o0, o1, o2, o3 = _w4a8_had128_quad(o0, o1, o2, o3, lane)
                    packed, sb = _quant_k32_perm_warp(o0, o1, o2, o3, lane)

                    phys_row = physical_row_base + Int64(abs_row)
                    dst_word = phys_row * Int64(words_per_row) + Int64(
                        output_tile * Int32(32) + lane
                    )
                    intermediate_u32[dst_word] = packed

                    sb1 = Uint32(cute.arch.shuffle_sync(sb, Int32(8)))
                    sb2 = Uint32(cute.arch.shuffle_sync(sb, Int32(16)))
                    sb3 = Uint32(cute.arch.shuffle_sync(sb, Int32(24)))
                    if lane == Int32(0):
                        intermediate_u32[
                            sf_base
                            + Int64(output_tile) * Int64(rows_capacity)
                            + phys_row
                        ] = (
                            sb
                            | (sb1 << Uint32(8))
                            | (sb2 << Uint32(16))
                            | (sb3 << Uint32(24))
                        )
            cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        a_gate_u32: cute.Tensor,
        a_gate_scales_u32: cute.Tensor,
        a_up_u32: cute.Tensor,
        a_up_scales_u32: cute.Tensor,
        w13_u32: cute.Tensor,
        intermediate_u32: cute.Tensor,
        intermediate_rotations: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        live_routes: cutlass.Int32,
        rows_capacity: cutlass.Int32,
        input_k128_tiles: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(tid >> Int32(5))

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        l2_policy = create_l2_evict_first_policy() if self.use_l2_evict_first else None
        meta_smem = smem_base + Int32(self.meta_smem_offset)

        num_m_tiles = packed_route_count[Int32(0)].to(Int32) // Int32(self.tile_m)
        task_tail = num_m_tiles * intermediate_tiles
        task_slot = Int32(bidx)
        while task_slot < task_tail:
            output_tile = task_slot % intermediate_tiles
            m_tile = task_slot // intermediate_tiles
            expert_idx = block_expert_ids[m_tile].to(Int32)
            if expert_idx >= Int32(0):
                if tid < Int32(self.tile_m):
                    r = packed_route_indices[m_tile * Int32(self.tile_m) + tid].to(Int32)
                    is_v = Int32(1) if (r >= Int32(0) and r < live_routes) else Int32(0)
                    wsum = _warp_sum_i32(is_v)
                    if (tid & Int32(31)) == Int32(0):
                        st_shared_i32(meta_smem + ((tid >> Int32(5)) << Int32(2)), wsum)
                cute.arch.sync_threads()
                valid_rows = (
                    ld_shared_i32_relaxed(meta_smem)
                    + ld_shared_i32_relaxed(meta_smem + Int32(4))
                    + (
                        ld_shared_i32_relaxed(meta_smem + Int32(8))
                        if cutlass.const_expr(self.tile_m == 96)
                        else Int32(0)
                    )
                )
                if valid_rows > Int32(0):
                    if valid_rows <= Int32(16):
                        self._run_task(
                            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
                            w13_u32, intermediate_u32, intermediate_rotations,
                            smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                            valid_rows, rows_capacity, input_k128_tiles, intermediate_tiles,
                            l2_policy, 16,
                        )
                    elif valid_rows <= Int32(32):
                        self._run_task(
                            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
                            w13_u32, intermediate_u32, intermediate_rotations,
                            smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                            valid_rows, rows_capacity, input_k128_tiles, intermediate_tiles,
                            l2_policy, 32,
                        )
                    elif valid_rows <= Int32(64) or cutlass.const_expr(self.tile_m == 64):
                        self._run_task(
                            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
                            w13_u32, intermediate_u32, intermediate_rotations,
                            smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                            valid_rows, rows_capacity, input_k128_tiles, intermediate_tiles,
                            l2_policy, 64,
                        )
                    else:
                        self._run_task(
                            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
                            w13_u32, intermediate_u32, intermediate_rotations,
                            smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                            valid_rows, rows_capacity, input_k128_tiles, intermediate_tiles,
                            l2_policy, 96,
                        )
            task_slot += Int32(gdimx)


class Exl3Mul1MxFC2Kernel16W:
    """16-warp (8N x 2K) Zero-LUT, Zero-B-SMEM, N128 2.5 bpw MUL1 FC2.

    Supports ``tile_m=96`` (zero spillover re-reads at T=4096) with ``tile_n=128``
    so each CTA holds at most 48 accumulator regs and owns exactly one H128 block.
    """

    tile_n = 128
    tile_k = 128
    num_warps = 16
    threads_per_cta = 512

    def __init__(
        self,
        *,
        top_k: int,
        tile_m: int = 96,
        stages: int = 3,
        min_blocks_per_mp: int = 1,
        use_l2_evict_first: bool = False,
        out_dtype: str = "bf16",
        n_group: int = 8,
    ):
        if tile_m not in (64, 96):
            raise ValueError(f"tile_m must be 64 or 96, got {tile_m}")
        if stages not in (2, 3):
            raise ValueError(f"stages must be 2 or 3, got {stages}")
        if out_dtype not in ("f32", "bf16"):
            raise ValueError(f"out_dtype must be 'f32' or 'bf16', got {out_dtype!r}")
        if n_group < 1:
            raise ValueError(f"n_group must be >= 1, got {n_group}")
        self.top_k = int(top_k)
        self.tile_m = int(tile_m)
        self.stages = int(stages)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.use_l2_evict_first = bool(use_l2_evict_first)
        self.out_dtype = out_dtype
        self.n_group = int(n_group)

        self.a_payload_bytes = self.tile_m * self.tile_k  # 12,288 B at M=96
        self.sfa_bytes = self.tile_m * 4                  # 384 B at M=96
        self.stage_bytes = self.a_payload_bytes + self.sfa_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes
        self.epilogue_bytes = 32 * self.tile_n * 4  # 16,384 B
        self.work_bytes = max(self.pipeline_bytes, self.epilogue_bytes)

        self.tok_smem_offset = self.work_bytes
        self.wt_smem_offset = self.tok_smem_offset + self.tile_m * 4
        self.meta_smem_offset = self.wt_smem_offset + self.tile_m * 4
        self.total_smem_bytes = self.meta_smem_offset + 16
        if self.total_smem_bytes > 101376:
            raise ValueError(
                f"SMEM footprint {self.total_smem_bytes} exceeds 101,376 B"
            )
        self.shared_words = (self.total_smem_bytes + 3) // 4

    @cute.jit
    def __call__(
        self,
        intermediate_u32: cute.Tensor,
        w2_u32: cute.Tensor,
        down_svh: cute.Tensor,
        scatter_output: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        live_routes: cutlass.Int32,
        rows_capacity: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
        grid_ctas: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            intermediate_u32,
            w2_u32,
            down_svh,
            scatter_output,
            packed_route_indices,
            block_expert_ids,
            packed_route_count,
            topk_weights_flat,
            live_routes,
            rows_capacity,
            intermediate_tiles,
            output_n128_tiles,
        ).launch(
            grid=(grid_ctas, 1, 1),
            block=(self.threads_per_cta, 1, 1),
            min_blocks_per_mp=self.min_blocks_per_mp,
            preferred_smem_carveout=100,
            stream=stream,
        )

    @cute.jit
    def _stage_a_slice(
        self,
        intermediate_u32: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        m_tile: Int32,
        k128_slice: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        compute_m: cutlass.Constexpr[int],
    ):
        stage = k128_slice % Int32(self.stages)
        stage_base = smem_base + stage * Int32(self.stage_bytes)
        a_base = stage_base
        sfa_base = stage_base + Int32(self.a_payload_bytes)

        words_per_row = intermediate_tiles * Int32(32)
        physical_row_base = m_tile * Int32(self.tile_m)
        total_vecs = int(compute_m) * 8
        for idx_it in cutlass.range_constexpr((total_vecs + 511) // 512):
            vidx = tid + Int32(idx_it * 512)
            if vidx < Int32(total_vecs):
                row = vidx >> Int32(3)
                vec = vidx & Int32(7)
                phys_vec = vec ^ ((row & Int32(3)) << Int32(1))
                src_word = Int64(physical_row_base + row) * Int64(words_per_row) + Int64(
                    k128_slice * Int32(32) + (vec << Int32(2))
                )
                cp_async4_shared_global(
                    a_base + (row << Int32(7)) + (phys_vec << Int32(4)),
                    get_ptr_as_int64(intermediate_u32, src_word),
                )
        if tid < Int32(compute_m):
            sf_src = (
                Int64(rows_capacity) * Int64(words_per_row)
                + Int64(k128_slice) * Int64(rows_capacity)
                + Int64(physical_row_base + tid)
            )
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)),
                get_ptr_as_int64(intermediate_u32, sf_src),
            )

    @cute.jit
    def _run_task(
        self,
        intermediate_u32: cute.Tensor,
        w2_u32: cute.Tensor,
        down_svh: cute.Tensor,
        scatter_output: cute.Tensor,
        smem_base: Int32,
        tid: Int32,
        warp_idx: Int32,
        m_tile: Int32,
        expert_idx: Int32,
        output_tile: Int32,
        valid_rows: Int32,
        rows_capacity: Int32,
        intermediate_tiles: Int32,
        output_n128_tiles: Int32,
        l2_policy: Uint64 | None,
        compute_m: cutlass.Constexpr[int],
    ):
        lane = tid & Int32(31)
        q = lane >> Int32(2)
        c = lane & Int32(3)
        warp_n = warp_idx & Int32(7)
        warp_k = warp_idx >> Int32(3)

        tr_ia, tr_ib, tr_s_late = trellis256_half_lane_geom_pair(lane, 5)
        tr_n16_cnt = output_n128_tiles * Int32(8)
        tr_k16_stride = Int64(tr_n16_cnt * Int32(20))
        tr_eu = Int64(intermediate_tiles * Int32(8)) * tr_k16_stride
        tr_warp_base = (
            Int64(expert_idx) * tr_eu
            + Int64(output_tile * Int32(8) + warp_n) * Int64(20)
            + Int64(warp_k * Int32(4)) * tr_k16_stride
        )
        tr_k128_step = Int64(8) * tr_k16_stride
        tr_k32_step = Int64(2) * tr_k16_stride

        for s in cutlass.range_constexpr(self.stages - 1):
            if Int32(s) < intermediate_tiles:
                self._stage_a_slice(
                    intermediate_u32, smem_base, tid, m_tile, Int32(s),
                    rows_capacity, intermediate_tiles, compute_m,
                )
            cute.arch.cp_async_commit_group()

        w_slice_base = tr_warp_base
        r0_k0, r0_k1 = _load_trellis25_k32_raw_u32(
            w2_u32, w_slice_base, tr_k16_stride, lane, l2_policy
        )
        r1_k0, r1_k1 = _load_trellis25_k32_raw_u32(
            w2_u32, w_slice_base + tr_k32_step, tr_k16_stride, lane, l2_policy
        )

        m_blocks = int(compute_m) // 16
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(2):
                facc[blk][nt].fill(0.0)

        unit_sfb = Uint32(0x7F7F7F7F)
        warp_k_shift = Uint32(warp_k * Int32(16))
        sf_lane_off = q + ((lane & Int32(1)) << Int32(3))
        q_swiz = (q & Int32(3)) << Int32(1)
        c_sub = (c & Int32(1)) << Int32(3)

        k128_slice = Int32(0)
        while k128_slice < intermediate_tiles:
            stage = k128_slice % Int32(self.stages)
            stage_base = smem_base + stage * Int32(self.stage_bytes)
            a_base = stage_base
            sfa_base = stage_base + Int32(self.a_payload_bytes)

            next_a_slice = k128_slice + Int32(self.stages - 1)
            if next_a_slice < intermediate_tiles:
                self._stage_a_slice(
                    intermediate_u32, smem_base, tid, m_tile, next_a_slice,
                    rows_capacity, intermediate_tiles, compute_m,
                )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(self.stages - 1)
            cute.arch.sync_threads()

            n0_k0, n0_k1, n1_k0, n1_k1 = r0_k0, r0_k1, r1_k0, r1_k1
            next_b_base = w_slice_base + tr_k128_step
            if k128_slice + Int32(1) < intermediate_tiles:
                n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                    w2_u32, next_b_base, tr_k16_stride, lane, l2_policy
                )
                n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                    w2_u32, next_b_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                )

            for kb_local in cutlass.range_constexpr(2):
                kb = warp_k * Int32(2) + Int32(kb_local)
                u_phys = (kb * Int32(2) + (c >> Int32(1))) ^ q_swiz
                a_row_base = a_base + (q << Int32(7)) + (u_phys << Int32(4)) + c_sub
                if cutlass.const_expr(kb_local == 0):
                    d0, d1, d2, d3 = _decode_reg_k32_pair_both_25(
                        r0_k0, r0_k1, lane, tr_ia, tr_ib, tr_s_late
                    )
                else:
                    d0, d1, d2, d3 = _decode_reg_k32_pair_both_25(
                        r1_k0, r1_k1, lane, tr_ia, tr_ib, tr_s_late
                    )
                for blk in cutlass.range_constexpr(m_blocks):
                    asc_v = (
                        ld_shared_u32(
                            sfa_base + ((Int32(blk * 16) + sf_lane_off) << Int32(2))
                        )
                        >> warp_k_shift
                    )
                    a_lo = a_row_base + Int32(blk * 16 * 128)
                    a0, a2 = ld_shared_v2_u32(a_lo)
                    a1, a3 = ld_shared_v2_u32(a_lo + Int32(8 * 128))

                    f0 = facc[blk][0]
                    r0, r1, r2, r3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        f0[0], f0[1], f0[2], f0[3],
                        a0, a1, a2, a3, d0, d1, asc_v, unit_sfb,
                        bid_a=kb_local, bid_b=0,
                    )
                    f0[0], f0[1], f0[2], f0[3] = r0, r1, r2, r3

                    f1 = facc[blk][1]
                    r0, r1, r2, r3 = mxfp8_mma_m16n8k32_f32_e4m3(
                        f1[0], f1[1], f1[2], f1[3],
                        a0, a1, a2, a3, d2, d3, asc_v, unit_sfb,
                        bid_a=kb_local, bid_b=0,
                    )
                    f1[0], f1[1], f1[2], f1[3] = r0, r1, r2, r3

            r0_k0, r0_k1, r1_k0, r1_k1 = n0_k0, n0_k1, n1_k0, n1_k1
            if k128_slice + Int32(self.stages) < intermediate_tiles:
                cute.arch.sync_threads()
            k128_slice += Int32(1)
            w_slice_base = next_b_base

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        tok_smem = smem_base + Int32(self.tok_smem_offset)
        wt_smem = smem_base + Int32(self.wt_smem_offset)
        col_base_local = warp_n * Int32(16) + (c << Int32(1))
        swiz_q = (q & Int32(3)) << Int32(3)
        num_chunks = (int(compute_m) + 31) // 32
        blks_per_chunk = 1 if int(compute_m) == 16 else 2
        rows_per_warp = 1 if int(compute_m) == 16 else 2

        for ch in cutlass.range_constexpr(num_chunks):
            row_start = Int32(ch * 32)
            if warp_k == Int32(0):
                for hb in cutlass.range_constexpr(blks_per_chunk):
                    blk = ch * 2 + hb
                    row_lo = Int32(hb * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base_local + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        f = facc[blk][nt]
                        _st_shared_v2_f32(smem_base + off_lo, f[0], f[1])
                        _st_shared_v2_f32(smem_base + off_hi, f[2], f[3])
            cute.arch.sync_threads()
            if warp_k == Int32(1):
                for hb in cutlass.range_constexpr(blks_per_chunk):
                    blk = ch * 2 + hb
                    row_lo = Int32(hb * 16) + q
                    row_hi = row_lo + Int32(8)
                    for nt in cutlass.range_constexpr(2):
                        swiz_col = (col_base_local + Int32(nt * 8)) ^ swiz_q
                        off_lo = (row_lo * Int32(128) + swiz_col) << Int32(2)
                        off_hi = (row_hi * Int32(128) + swiz_col) << Int32(2)
                        f = facc[blk][nt]
                        s0, s1 = _ld_shared_v2_f32(smem_base + off_lo)
                        _st_shared_v2_f32(smem_base + off_lo, s0 + f[0], s1 + f[1])
                        s2, s3 = _ld_shared_v2_f32(smem_base + off_hi)
                        _st_shared_v2_f32(smem_base + off_hi, s2 + f[2], s3 + f[3])
            cute.arch.sync_threads()

            for r_it in cutlass.range_constexpr(rows_per_warp):
                local_row = warp_idx + Int32(r_it * 16)
                abs_row = row_start + local_row
                if abs_row < valid_rows:
                    tok = ld_shared_i32_relaxed(tok_smem + (abs_row << Int32(2)))
                    wt = ld_shared_f32(wt_smem + (abs_row << Int32(2)))
                    row_smem_off = local_row * Int32(128 * 4)
                    row_swiz = (local_row & Int32(3)) << Int32(3)
                    col_local = lane * Int32(4)
                    ci = col_local ^ row_swiz
                    y0, y1, y2, y3 = ld_shared_v4_f32(
                        smem_base + row_smem_off + (ci << Int32(2))
                    )
                    h0, h1, h2, h3 = _w4a8_had128_quad(y0, y1, y2, y3, lane)
                    col_g = output_tile * Int32(128) + col_local
                    sv0 = down_svh[expert_idx, col_g + Int32(0)].to(Float32) * wt
                    sv1 = down_svh[expert_idx, col_g + Int32(1)].to(Float32) * wt
                    sv2 = down_svh[expert_idx, col_g + Int32(2)].to(Float32) * wt
                    sv3 = down_svh[expert_idx, col_g + Int32(3)].to(Float32) * wt
                    ptr0 = get_ptr_as_int64(
                        scatter_output, Int64(tok) * Int64(scatter_n) + Int64(col_g)
                    )
                    if cutlass.const_expr(self.out_dtype == "bf16"):
                        scatter_add_bf16x2(ptr0, h0 * sv0, h1 * sv1)
                        scatter_add_bf16x2(ptr0 + Int64(4), h2 * sv2, h3 * sv3)
                    else:
                        _red_add_global_v2_f32(ptr0, h0 * sv0, h1 * sv1)
                        _red_add_global_v2_f32(ptr0 + Int64(8), h2 * sv2, h3 * sv3)
            cute.arch.sync_threads()

    @cute.kernel
    def kernel(
        self,
        intermediate_u32: cute.Tensor,
        w2_u32: cute.Tensor,
        down_svh: cute.Tensor,
        scatter_output: cute.Tensor,
        packed_route_indices: cute.Tensor,
        block_expert_ids: cute.Tensor,
        packed_route_count: cute.Tensor,
        topk_weights_flat: cute.Tensor,
        live_routes: cutlass.Int32,
        rows_capacity: cutlass.Int32,
        intermediate_tiles: cutlass.Int32,
        output_n128_tiles: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        gdimx, _, _ = cute.arch.grid_dim()
        tid = Int32(tidx)
        warp_idx = cute.arch.make_warp_uniform(tid >> Int32(5))

        smem = cutlass.utils.SmemAllocator()

        @cute.struct
        class Storage:
            words: cute.struct.Align[
                cute.struct.MemRange[Uint32, self.shared_words],
                1024,
            ]

        storage = smem.allocate(Storage)
        smem_base = shared_ptr_to_u32(storage.words.data_ptr())
        l2_policy = create_l2_evict_first_policy() if self.use_l2_evict_first else None
        tok_smem = smem_base + Int32(self.tok_smem_offset)
        wt_smem = smem_base + Int32(self.wt_smem_offset)
        meta_smem = smem_base + Int32(self.meta_smem_offset)

        num_m_tiles = packed_route_count[Int32(0)].to(Int32) // Int32(self.tile_m)
        ng = Int32(self.n_group)
        num_groups = (output_n128_tiles + ng - Int32(1)) // ng
        task_tail = num_groups * num_m_tiles * ng
        task_slot = Int32(bidx)
        while task_slot < task_tail:
            g_idx = task_slot // (num_m_tiles * ng)
            rem = task_slot - g_idx * (num_m_tiles * ng)
            in_group = rem % ng
            m_tile = rem // ng
            output_tile = g_idx * ng + in_group
            if output_tile < output_n128_tiles:
                expert_idx = block_expert_ids[m_tile].to(Int32)
                if expert_idx >= Int32(0):
                    if tid < Int32(self.tile_m):
                        r = packed_route_indices[m_tile * Int32(self.tile_m) + tid].to(Int32)
                        is_v = Int32(0)
                        tok = Int32(0)
                        wt = Float32(0.0)
                        if r >= Int32(0) and r < live_routes:
                            is_v = Int32(1)
                            tok = r // Int32(self.top_k)
                            wt = topk_weights_flat[r].to(Float32)
                        st_shared_i32(tok_smem + (tid << Int32(2)), tok)
                        st_shared_f32(wt_smem + (tid << Int32(2)), wt)
                        wsum = _warp_sum_i32(is_v)
                        if (tid & Int32(31)) == Int32(0):
                            st_shared_i32(meta_smem + ((tid >> Int32(5)) << Int32(2)), wsum)
                    cute.arch.sync_threads()
                    valid_rows = (
                        ld_shared_i32_relaxed(meta_smem)
                        + ld_shared_i32_relaxed(meta_smem + Int32(4))
                        + (
                            ld_shared_i32_relaxed(meta_smem + Int32(8))
                            if cutlass.const_expr(self.tile_m == 96)
                            else Int32(0)
                        )
                    )
                    if valid_rows > Int32(0):
                        if valid_rows <= Int32(16):
                            self._run_task(
                                intermediate_u32, w2_u32, down_svh, scatter_output,
                                smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                                valid_rows, rows_capacity, intermediate_tiles, output_n128_tiles,
                                l2_policy, 16,
                            )
                        elif valid_rows <= Int32(32):
                            self._run_task(
                                intermediate_u32, w2_u32, down_svh, scatter_output,
                                smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                                valid_rows, rows_capacity, intermediate_tiles, output_n128_tiles,
                                l2_policy, 32,
                            )
                        elif valid_rows <= Int32(64) or cutlass.const_expr(self.tile_m == 64):
                            self._run_task(
                                intermediate_u32, w2_u32, down_svh, scatter_output,
                                smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                                valid_rows, rows_capacity, intermediate_tiles, output_n128_tiles,
                                l2_policy, 64,
                            )
                        else:
                            self._run_task(
                                intermediate_u32, w2_u32, down_svh, scatter_output,
                                smem_base, tid, warp_idx, m_tile, expert_idx, output_tile,
                                valid_rows, rows_capacity, intermediate_tiles, output_n128_tiles,
                                l2_policy, 96,
                            )
            task_slot += Int32(gdimx)


__all__ = [
    "Exl3Mul1InputBoundaryKernel",
    "Exl3Mul1MxFC1Kernel16W",
    "Exl3Mul1MxFC2Kernel16W",
]
