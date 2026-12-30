"""8-warp (8N x 1K, occ=2, 128 regs/thread) Zero-LUT, Zero-B-SMEM, Zero-K-Reduce W2.5A8-MXFP8 MoE.

By switching from 16 warps (8N x 2K, occ=1) to 8 warps (8N x 1K, occ=2):
  - Same 512 threads/SM, still 128 regs/thread (zero register spilling!).
  - Two INDEPENDENT CTAs per SM hide LPDDR5X DRAM latency and barrier stalls.
  - ZERO K-reduction SMEM / barriers in FC1 gate, FC1 up, and FC2.
  - ``gate_smem`` stored in FP16 (24 KiB at tile_m=96) + stages=2 (24.75 KiB)
    fits 2 CTAs/SM inside GB10/SM12x's 101,376 B SMEM (2 * 48.8 KiB = 97.6 KiB).
  - ``Exl3Mul1InputBoundaryVecKernel`` replaces 12 scalar 16-bit loads with
    3 coalesced 64-bit ``ld.global.nc.v2.u32`` loads per lane.
"""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import Float32, Int32, Int64, T, Uint32, Uint64, dsl_user_op

from b12x._lib.intrinsics.atomics import (
    ld_shared_f32,
    ld_shared_i32_relaxed,
    ld_shared_u32,
    ld_shared_v4_f32,
    scatter_add_bf16x2,
    st_shared_f32,
    st_shared_i32,
    st_shared_u32,
)
from b12x._lib.intrinsics.conversion import pack_f32x2_to_f16x2
from b12x._lib.intrinsics.memory import (
    cp_async4_shared_global,
    cp_async_u32_shared_global,
    create_l2_evict_first_policy,
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_shared_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.mma import mxfp8_mma_m16n8k32_f32_e4m3
from b12x.moe._shared.kernels.exl3_mul1_mxfp8_moe import (
    _decode_reg_k32_pair_both_25,
    _load_trellis25_k32_raw_u32,
    _quant_k32_perm_warp,
)
from b12x.moe._shared.kernels.exl3_mxfp8_moe import (
    _ld_shared_v2_f32,
    _red_add_global_v2_f32,
    _st_shared_v2_f32,
    _warp_sum_i32,
)
from b12x.moe._shared.kernels.trellis_ring import trellis256_half_lane_geom_pair
from b12x.moe._shared.kernels.w4a8_trellis_decode import _w4a8_had128_quad


@dsl_user_op
def _unpack_bf16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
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
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _unpack_f16x2_to_f32x2(packed: Uint32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32()]),
        [Uint32(packed).ir_value(loc=loc, ip=ip)],
        """
        {
            .reg .b16 h0, h1;
            mov.b32 {h0, h1}, $2;
            cvt.f32.f16 $0, h0;
            cvt.f32.f16 $1, h1;
        }
        """,
        "=f,=f,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_v2_u32_any(addr: Int32, *, loc=None, ip=None):
    res = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32(), T.i32()]),
        [Int32(addr).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.u32 {$0, $1}, [$2];",
        "=r,=r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Uint32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        Uint32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


class Exl3Mul1InputBoundaryVecKernel:
    """Vectorized 64-bit-load k128-parallel ``x * {gate,up}_suh[e] -> H128 -> MXFP8``."""

    num_warps = 4
    threads_per_cta = 128

    def __init__(self, *, top_k: int, tile_m: int = 96):
        self.top_k = int(top_k)
        self.tile_m = int(tile_m)

    @cute.jit
    def __call__(
        self,
        x_u32: cute.Tensor,              # flat u32 view of [M, H] bf16 (stride H//2)
        gate_suh_u32: cute.Tensor,       # flat u32 view of [E, H] fp16 (stride H//2)
        up_suh_u32: cute.Tensor,         # flat u32 view of [E, H] fp16 (stride H//2)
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
            x_u32, gate_suh_u32, up_suh_u32,
            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
            packed_route_indices, block_expert_ids, packed_route_count,
            live_routes, input_k128_tiles,
        ).launch(grid=(grid_ctas, 1, 1), block=(self.threads_per_cta, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        x_u32: cute.Tensor,
        gate_suh_u32: cute.Tensor,
        up_suh_u32: cute.Tensor,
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
        h_u32_stride = input_k128_tiles * Int32(64)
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
                    col_u32 = k128_tile * Int32(64) + lane * Int32(2)

                    x_lo, x_hi = ld_global_nc_v2_u32(
                        get_ptr_as_int64(x_u32, Int64(tok) * Int64(h_u32_stride) + Int64(col_u32))
                    )
                    x0, x1 = _unpack_bf16x2_to_f32x2(x_lo)
                    x2, x3 = _unpack_bf16x2_to_f32x2(x_hi)

                    e_off = Int64(expert_idx) * Int64(h_u32_stride) + Int64(col_u32)
                    gl, gh = ld_global_nc_v2_u32(get_ptr_as_int64(gate_suh_u32, e_off))
                    gs0, gs1 = _unpack_f16x2_to_f32x2(gl)
                    gs2, gs3 = _unpack_f16x2_to_f32x2(gh)
                    g0, g1, g2, g3 = _w4a8_had128_quad(x0 * gs0, x1 * gs1, x2 * gs2, x3 * gs3, lane)
                    gp, gsb = _quant_k32_perm_warp(g0, g1, g2, g3, lane)

                    ul, uh = ld_global_nc_v2_u32(get_ptr_as_int64(up_suh_u32, e_off))
                    us0, us1 = _unpack_f16x2_to_f32x2(ul)
                    us2, us3 = _unpack_f16x2_to_f32x2(uh)
                    u0, u1, u2, u3 = _w4a8_had128_quad(x0 * us0, x1 * us1, x2 * us2, x3 * us3, lane)
                    up_p, usb = _quant_k32_perm_warp(u0, u1, u2, u3, lane)

                    phys_row = Int64(m_tile) * Int64(self.tile_m) + Int64(row_in_tile)
                    dst_word = phys_row * Int64(words_per_row) + Int64(k128_tile * Int32(32) + lane)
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
                        a_gate_scales_u32[sf_idx] = gsb | (gsb1 << Uint32(8)) | (gsb2 << Uint32(16)) | (gsb3 << Uint32(24))
                        a_up_scales_u32[sf_idx] = usb | (usb1 << Uint32(8)) | (usb2 << Uint32(16)) | (usb3 << Uint32(24))
            task += Int32(gdimx)


class Exl3Mul1MxFC1Kernel8W:
    """8-warp (8N x 1K, occ=2, 128 regs/thread) Zero-K-Reduce gate-then-up FC1."""

    tile_n = 128
    tile_k = 128
    num_warps = 8
    threads_per_cta = 256

    def __init__(
        self,
        *,
        top_k: int,
        tile_m: int = 96,
        swiglu_limit: float | None = 10.0,
        stages: int = 2,
        fast_math: bool = True,
        min_blocks_per_mp: int = 2,
        use_l2_evict_first: bool = True,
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

        self.a_payload_bytes = self.tile_m * self.tile_k  # 12,288 B at M=96
        self.sfa_bytes = self.tile_m * 4                  # 384 B
        self.stage_bytes = self.a_payload_bytes + self.sfa_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes  # 25,344 B (stages=2)

        # gate_smem in FP16: 96 * 128 * 2 = 24,576 B -> total 49,936 B (2 CTAs/SM = 99,872 B <= 101,376 B!)
        self.epilogue_chunk_bytes = 16 * self.tile_n * 4  # 8,192 B (fits inside pipeline_bytes!)
        self.work_bytes = max(self.pipeline_bytes, self.epilogue_chunk_bytes)
        self.gate_smem_offset = self.work_bytes
        self.gate_smem_bytes = self.tile_m * self.tile_n * 2
        self.meta_smem_offset = self.gate_smem_offset + self.gate_smem_bytes
        self.total_smem_bytes = self.meta_smem_offset + 16
        if self.total_smem_bytes > 101376:
            raise ValueError(f"SMEM footprint {self.total_smem_bytes} exceeds 101,376 B")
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
            a_gate_u32, a_gate_scales_u32, a_up_u32, a_up_scales_u32,
            w13_u32, intermediate_u32, intermediate_rotations,
            packed_route_indices, block_expert_ids, packed_route_count,
            live_routes, rows_capacity, input_k128_tiles, intermediate_tiles,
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
        for idx_it in cutlass.range_constexpr((total_vecs + 255) // 256):
            vidx = tid + Int32(idx_it * 256)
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
            sf_src = Int64(phys_row_base + tid) * Int64(input_k128_tiles) + Int64(k128_slice)
            cp_async_u32_shared_global(
                sfa_base + (tid << Int32(2)), get_ptr_as_int64(a_scales_u32, sf_src)
            )

    @cute.jit
    def _gemm_1k(
        self,
        a_u32: cute.Tensor,
        a_scales_u32: cute.Tensor,
        w_u32: cute.Tensor,
        w_base: Int64,
        tr_k16_stride: Int64,
        smem_base: Int32,
        tid: Int32,
        lane: Int32,
        q: Int32,
        c: Int32,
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

        m_blocks = int(compute_m) // 16
        acc = tuple(
            tuple(cute.make_rmem_tensor((4,), Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(2):
                acc[blk][nt].fill(0.0)

        unit_sfb = Uint32(0x7F7F7F7F)
        sf_lane_off = q + ((lane & Int32(1)) << Int32(3))
        q_swiz = (q & Int32(3)) << Int32(1)
        c_sub = (c & Int32(1)) << Int32(3)

        slice_base = w_base
        r0_k0, r0_k1 = _load_trellis25_k32_raw_u32(
            w_u32, slice_base, tr_k16_stride, lane, l2_policy
        )
        r1_k0, r1_k1 = _load_trellis25_k32_raw_u32(
            w_u32, slice_base + tr_k32_step, tr_k16_stride, lane, l2_policy
        )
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

            for kh in cutlass.range_constexpr(2):
                n0_k0, n0_k1, n1_k0, n1_k1 = r0_k0, r0_k1, r1_k0, r1_k1
                if cutlass.const_expr(kh == 0):
                    b_off_base = slice_base + Int64(4) * tr_k16_stride
                    n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                        w_u32, b_off_base, tr_k16_stride, lane, l2_policy
                    )
                    n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                        w_u32, b_off_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                    )
                else:
                    if k128_slice + Int32(1) < input_k128_tiles:
                        b_off_base = slice_base + tr_k128_step
                        n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                            w_u32, b_off_base, tr_k16_stride, lane, l2_policy
                        )
                        n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                            w_u32, b_off_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                        )
                for kb_local in cutlass.range_constexpr(2):
                    kb = Int32(kh * 2 + kb_local)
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
                    sf_shift = Uint32(kh * 16)
                    for blk in cutlass.range_constexpr(m_blocks):
                        asc = (
                            ld_shared_u32(
                                sfa_base + ((Int32(blk * 16) + sf_lane_off) << Int32(2))
                            )
                            >> sf_shift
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
            slice_base = slice_base + tr_k128_step

        cute.arch.cp_async_wait_group(0)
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
        warp_n = warp_idx

        tr_ia, tr_ib, tr_s_late = trellis256_half_lane_geom_pair(lane, 5)
        tr_n16_cnt = intermediate_tiles * Int32(8)
        tr_k16_stride = Int64(tr_n16_cnt * Int32(20))
        tr_eu = Int64(input_k128_tiles * Int32(8)) * tr_k16_stride
        tr_w13_half = Int64(w13_u32.shape[0]) >> Int64(1)
        tr_warp_col_base = (
            Int64(expert_idx) * tr_eu
            + Int64(output_tile * Int32(8) + warp_n) * Int64(20)
        )

        # Pass 1: gate -> store FP16 directly to gate_smem (NO K-reduce!).
        gate_acc = self._gemm_1k(
            a_gate_u32, a_gate_scales_u32, w13_u32, tr_warp_col_base,
            tr_k16_stride, smem_base, tid, lane, q, c, tr_ia, tr_ib,
            tr_s_late, m_tile, input_k128_tiles, l2_policy, compute_m,
        )
        gate_smem = smem_base + Int32(self.gate_smem_offset)
        m_blocks = int(compute_m) // 16
        col_base = warp_n * Int32(16) + (c << Int32(1))
        swiz_q = (q & Int32(3)) << Int32(3)
        for blk in cutlass.range_constexpr(m_blocks):
            row_lo = Int32(blk * 16) + q
            row_hi = row_lo + Int32(8)
            for nt in cutlass.range_constexpr(2):
                swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                f = gate_acc[blk][nt]
                st_shared_u32(
                    gate_smem + ((row_lo * Int32(128) + swiz_col) << Int32(1)),
                    pack_f32x2_to_f16x2(f[0], f[1]),
                )
                st_shared_u32(
                    gate_smem + ((row_hi * Int32(128) + swiz_col) << Int32(1)),
                    pack_f32x2_to_f16x2(f[2], f[3]),
                )
        cute.arch.sync_threads()

        # Pass 2: up -> store 16-row chunks to up_smem (NO K-reduce!).
        up_acc = self._gemm_1k(
            a_up_u32, a_up_scales_u32, w13_u32, tr_warp_col_base + tr_w13_half,
            tr_k16_stride, smem_base, tid, lane, q, c, tr_ia, tr_ib,
            tr_s_late, m_tile, input_k128_tiles, l2_policy, compute_m,
        )
        up_smem = smem_base
        inter_size = intermediate_tiles * Int32(128)
        col = output_tile * Int32(128) + lane * Int32(4)
        physical_row_base = Int64(m_tile) * Int64(self.tile_m)
        words_per_row = intermediate_tiles * Int32(32)
        sf_base = Int64(rows_capacity) * Int64(words_per_row)

        for blk in cutlass.range_constexpr(m_blocks):
            row_start = Int32(blk * 16)
            row_lo = q
            row_hi = q + Int32(8)
            for nt in cutlass.range_constexpr(2):
                swiz_col = (col_base + Int32(nt * 8)) ^ swiz_q
                f = up_acc[blk][nt]
                _st_shared_v2_f32(
                    up_smem + ((row_lo * Int32(128) + swiz_col) << Int32(2)),
                    f[0], f[1],
                )
                _st_shared_v2_f32(
                    up_smem + ((row_hi * Int32(128) + swiz_col) << Int32(2)),
                    f[2], f[3],
                )
            cute.arch.sync_threads()

            # 8 warps handle 16 rows -> 2 rows per warp.
            for r_it in cutlass.range_constexpr(2):
                local_row = warp_idx + Int32(r_it * 8)
                abs_row = row_start + local_row
                if abs_row < valid_rows:
                    row_swiz = (local_row & Int32(3)) << Int32(3)
                    ci = (lane * Int32(4)) ^ row_swiz
                    g_lo, g_hi = _ld_shared_v2_u32_any(
                        gate_smem + ((abs_row * Int32(128) + ci) << Int32(1))
                    )
                    g0, g1 = _unpack_f16x2_to_f32x2(g_lo)
                    g2, g3 = _unpack_f16x2_to_f32x2(g_hi)
                    u0, u1, u2, u3 = ld_shared_v4_f32(
                        up_smem + ((local_row * Int32(128) + ci) << Int32(2))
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
                    intermediate_u32[
                        phys_row * Int64(words_per_row) + Int64(output_tile * Int32(32) + lane)
                    ] = packed
                    sb1 = Uint32(cute.arch.shuffle_sync(sb, Int32(8)))
                    sb2 = Uint32(cute.arch.shuffle_sync(sb, Int32(16)))
                    sb3 = Uint32(cute.arch.shuffle_sync(sb, Int32(24)))
                    if lane == Int32(0):
                        intermediate_u32[
                            sf_base + Int64(output_tile) * Int64(rows_capacity) + phys_row
                        ] = sb | (sb1 << Uint32(8)) | (sb2 << Uint32(16)) | (sb3 << Uint32(24))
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
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.shared_words], 1024]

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
                    + (ld_shared_i32_relaxed(meta_smem + Int32(8)) if cutlass.const_expr(self.tile_m == 96) else Int32(0))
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


class Exl3Mul1MxFC2Kernel8W:
    """8-warp (8N x 1K, occ=2, 128 regs/thread) Zero-K-Reduce N128 FC2."""

    tile_n = 128
    tile_k = 128
    num_warps = 8
    threads_per_cta = 256

    def __init__(
        self,
        *,
        top_k: int,
        tile_m: int = 96,
        stages: int = 3,
        min_blocks_per_mp: int = 2,
        use_l2_evict_first: bool = True,
        out_dtype: str = "bf16",
        n_group: int = 10,
    ):
        self.top_k = int(top_k)
        self.tile_m = int(tile_m)
        self.stages = int(stages)
        self.min_blocks_per_mp = int(min_blocks_per_mp)
        self.use_l2_evict_first = bool(use_l2_evict_first)
        self.out_dtype = out_dtype
        self.n_group = int(n_group)

        self.a_payload_bytes = self.tile_m * self.tile_k
        self.sfa_bytes = self.tile_m * 4
        self.stage_bytes = self.a_payload_bytes + self.sfa_bytes
        self.pipeline_bytes = self.stages * self.stage_bytes  # 38,016 B (stages=3)
        self.epilogue_bytes = 16 * self.tile_n * 4  # 8,192 B
        self.work_bytes = max(self.pipeline_bytes, self.epilogue_bytes)
        self.tok_smem_offset = self.work_bytes
        self.wt_smem_offset = self.tok_smem_offset + self.tile_m * 4
        self.meta_smem_offset = self.wt_smem_offset + self.tile_m * 4
        self.total_smem_bytes = self.meta_smem_offset + 16
        if self.total_smem_bytes > 101376:
            raise ValueError(f"SMEM footprint {self.total_smem_bytes} exceeds 101,376 B")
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
            intermediate_u32, w2_u32, down_svh, scatter_output,
            packed_route_indices, block_expert_ids, packed_route_count,
            topk_weights_flat, live_routes, rows_capacity,
            intermediate_tiles, output_n128_tiles,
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
        for idx_it in cutlass.range_constexpr((total_vecs + 255) // 256):
            vidx = tid + Int32(idx_it * 256)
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
        warp_n = warp_idx

        tr_ia, tr_ib, tr_s_late = trellis256_half_lane_geom_pair(lane, 5)
        tr_n16_cnt = output_n128_tiles * Int32(8)
        tr_k16_stride = Int64(tr_n16_cnt * Int32(20))
        tr_eu = Int64(intermediate_tiles * Int32(8)) * tr_k16_stride
        tr_warp_base = (
            Int64(expert_idx) * tr_eu
            + Int64(output_tile * Int32(8) + warp_n) * Int64(20)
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

        m_blocks = int(compute_m) // 16
        facc = tuple(
            tuple(cute.make_rmem_tensor((4,), Float32) for _nt in range(2))
            for _blk in range(m_blocks)
        )
        for blk in cutlass.range_constexpr(m_blocks):
            for nt in cutlass.range_constexpr(2):
                facc[blk][nt].fill(0.0)

        unit_sfb = Uint32(0x7F7F7F7F)
        sf_lane_off = q + ((lane & Int32(1)) << Int32(3))
        q_swiz = (q & Int32(3)) << Int32(1)
        c_sub = (c & Int32(1)) << Int32(3)

        slice_base = tr_warp_base
        r0_k0, r0_k1 = _load_trellis25_k32_raw_u32(
            w2_u32, slice_base, tr_k16_stride, lane, l2_policy
        )
        r1_k0, r1_k1 = _load_trellis25_k32_raw_u32(
            w2_u32, slice_base + tr_k32_step, tr_k16_stride, lane, l2_policy
        )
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

            for kh in cutlass.range_constexpr(2):
                n0_k0, n0_k1, n1_k0, n1_k1 = r0_k0, r0_k1, r1_k0, r1_k1
                if cutlass.const_expr(kh == 0):
                    b_off_base = slice_base + Int64(4) * tr_k16_stride
                    n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                        w2_u32, b_off_base, tr_k16_stride, lane, l2_policy
                    )
                    n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                        w2_u32, b_off_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                    )
                else:
                    if k128_slice + Int32(1) < intermediate_tiles:
                        b_off_base = slice_base + tr_k128_step
                        n0_k0, n0_k1 = _load_trellis25_k32_raw_u32(
                            w2_u32, b_off_base, tr_k16_stride, lane, l2_policy
                        )
                        n1_k0, n1_k1 = _load_trellis25_k32_raw_u32(
                            w2_u32, b_off_base + tr_k32_step, tr_k16_stride, lane, l2_policy
                        )
                for kb_local in cutlass.range_constexpr(2):
                    kb = Int32(kh * 2 + kb_local)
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
                    sf_shift = Uint32(kh * 16)
                    for blk in cutlass.range_constexpr(m_blocks):
                        asc_v = (
                            ld_shared_u32(
                                sfa_base + ((Int32(blk * 16) + sf_lane_off) << Int32(2))
                            )
                            >> sf_shift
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
            slice_base = slice_base + tr_k128_step

        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        scatter_n = Int32(scatter_output.shape[1])
        tok_smem = smem_base + Int32(self.tok_smem_offset)
        wt_smem = smem_base + Int32(self.wt_smem_offset)
        col_base_local = warp_n * Int32(16) + (c << Int32(1))
        swiz_q = (q & Int32(3)) << Int32(3)

        for blk in cutlass.range_constexpr(m_blocks):
            row_start = Int32(blk * 16)
            for nt in cutlass.range_constexpr(2):
                swiz_col = (col_base_local + Int32(nt * 8)) ^ swiz_q
                f = facc[blk][nt]
                _st_shared_v2_f32(
                    smem_base + ((q * Int32(128) + swiz_col) << Int32(2)),
                    f[0], f[1],
                )
                _st_shared_v2_f32(
                    smem_base + (((q + Int32(8)) * Int32(128) + swiz_col) << Int32(2)),
                    f[2], f[3],
                )
            cute.arch.sync_threads()

            for r_it in cutlass.range_constexpr(2):
                local_row = warp_idx + Int32(r_it * 8)
                abs_row = row_start + local_row
                if abs_row < valid_rows:
                    tok = ld_shared_i32_relaxed(tok_smem + (abs_row << Int32(2)))
                    wt = ld_shared_f32(wt_smem + (abs_row << Int32(2)))
                    row_swiz = (local_row & Int32(3)) << Int32(3)
                    col_local = lane * Int32(4)
                    ci = col_local ^ row_swiz
                    y0, y1, y2, y3 = ld_shared_v4_f32(
                        smem_base + ((local_row * Int32(128) + ci) << Int32(2))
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
            words: cute.struct.Align[cute.struct.MemRange[Uint32, self.shared_words], 1024]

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
                        + (ld_shared_i32_relaxed(meta_smem + Int32(8)) if cutlass.const_expr(self.tile_m == 96) else Int32(0))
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
    "Exl3Mul1InputBoundaryVecKernel",
    "Exl3Mul1MxFC1Kernel8W",
    "Exl3Mul1MxFC2Kernel8W",
]
