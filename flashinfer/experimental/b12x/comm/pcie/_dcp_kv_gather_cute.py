"""CuTe DSL Contiguous Per-Rank Packed Sender-Push kernel for DCP selected-KV NVFP4 gather.

Each rank reads ONLY its locally-owned NVFP4 records (288 B = 18 x uint4) from
rank-local ``Memory::Device`` KV pages (``KV_PAGES`` are NEVER peer-mapped),
packs them into deterministic rank-contiguous slices inside every rank's active
13.5 MiB ping-pong ``Memory::Peer`` scratch buffer, pushes full-warp 32/32-lane
128 B-coalesced posted PCIe stores (``st.global.v4.u32``) staged through shared
memory, synchronizes with ``block_pair_barrier``, and writes remapped
``scratch_indices[row, k] = row * topk + rank_base[owner(g)] + ord_in_p`` (or
``-1`` for invalid entries) so downstream MLA processes keys in the exact
original ``k = 0..topk-1`` order (bit-exact, 0 ULP diff).

For small batches (e.g. ``C=1``, ``rows <= 16``), multiple CTAs share each row
with zero cross-CTA atomics: every CTA computes the identical per-row prefix
sum in SMEM and owns a disjoint, 4-record (1,152 B = 9 x 128 B) aligned
contiguous range of ``[0, n_self)``.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass import Int32, Int64, Uint8, Uint32

from b12x._lib.compile_plan import attach_programs
from b12x._lib.compiler import KernelCompileSpec, compile as b12x_compile
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u32,
    ld_global_nc_v4_u32,
    ld_shared_v4_u32,
    shared_ptr_to_u32,
    st_global_u32,
    st_global_v4_u32,
    st_shared_v4_u32,
)
from b12x._lib.program_cache import program_cache
from b12x._lib.runtime_control import raise_if_kernel_resolution_frozen
from b12x._lib.sm80_pipeline import target_is_pre_hopper
from b12x._lib.utils.device import current_cuda_stream, require_min_compute_sms
from b12x._lib.utils.pointers import make_ptr

from ._dcp_cute_common import block_pair_barrier, pad_ptrs


_MAX_BLOCKS = 192
_MAX_PEERS = 16
_MAX_STATIC_SMEM_BYTES = 48 * 1024


@cute.jit
def _store_tile_to_dst(
    dst_base: Int64,
    s_tile_addr: Int32,
    tile_vec16: Int32,
    tidx: Int32,
    *,
    threads: int,
) -> None:
    """Burst contiguous 128-bit stores from SMEM tile into one destination base."""
    vec_idx = tidx
    while vec_idx < tile_vec16:
        v0, v1, v2, v3 = ld_shared_v4_u32(s_tile_addr + (vec_idx << Int32(4)))
        st_global_v4_u32(
            dst_base + (Int64(vec_idx) << Int64(4)),
            v0,
            v1,
            v2,
            v3,
        )
        vec_idx += Int32(threads)


@cute.jit
def _flush_tile_all_peers(
    dsts: Sequence[cute.Pointer],
    tile_dst_base: Int64,
    s_tile_addr: Int32,
    tile_vec16: Int32,
    tidx: Int32,
    *,
    threads: int,
    rank: int,
    world_size: int,
) -> None:
    """Burst contiguous 32/32-lane 128-bit posted PCIe stores per peer, then local rank."""
    if cutlass.const_expr(world_size <= 4):
        for step in cutlass.range_constexpr(1, world_size):
            peer = (rank + step) % world_size
            _store_tile_to_dst(
                Int64(dsts[peer].toint()) + tile_dst_base,
                s_tile_addr,
                tile_vec16,
                tidx,
                threads=threads,
            )
    else:
        step_rt = Int32(1)
        while step_rt < Int32(world_size):
            peer_rt = (Int32(rank) + step_rt) % Int32(world_size)
            peer_base = Int64(dsts[0].toint())
            for p in cutlass.range_constexpr(1, world_size):
                if peer_rt == Int32(p):
                    peer_base = Int64(dsts[p].toint())
            _store_tile_to_dst(
                peer_base + tile_dst_base,
                s_tile_addr,
                tile_vec16,
                tidx,
                threads=threads,
            )
            step_rt += Int32(1)
    _store_tile_to_dst(
        Int64(dsts[rank].toint()) + tile_dst_base,
        s_tile_addr,
        tile_vec16,
        tidx,
        threads=threads,
    )


class _DCPKVGatherLaunch:
    """CuTe DSL Contiguous Per-Rank Packed Sender-Push NVFP4 KV gather kernel."""

    def __init__(
        self,
        world_size: int,
        rank: int,
        topk: int,
        record_bytes: int = 288,
        threads: int = 256,
        has_request_ids: bool = False,
        write_scratch_indices: bool = True,
    ) -> None:
        if world_size < 2 or world_size > _MAX_PEERS:
            raise ValueError(
                f"world_size must be in [2, {_MAX_PEERS}], got {world_size}"
            )
        if not 0 <= rank < world_size:
            raise ValueError(f"invalid rank {rank} for world_size {world_size}")
        if topk <= 0 or topk % 32 != 0:
            raise ValueError(f"topk must be a positive multiple of 32, got {topk}")
        if record_bytes <= 0 or record_bytes % 16 != 0:
            raise ValueError(
                f"record_bytes must be a positive multiple of 16, got {record_bytes}"
            )
        if threads < 32 or threads > 512 or threads % 32 != 0:
            raise ValueError(
                f"threads must be a multiple of 32 in [32, 512], got {threads}"
            )
        self._world_size = int(world_size)
        self._rank = int(rank)
        self._topk = int(topk)
        self._record_bytes = int(record_bytes)
        self._vec16_per_record = self._record_bytes // 16
        self._n_chunks = self._topk // 32
        self._threads = int(threads)
        self._warps = self._threads // 32
        # Stage 16 records (4,608 B = 288 uint4s = 9 full 32-lane warps = 36 x 128 B)
        # for <=128-thread CTAs, or 32 records (9,216 B = 576 uint4s = 18 full warps =
        # 72 x 128 B) for >=256-thread CTAs; always <= 32 so tile page-table lookup
        # completes in a single warp.
        target_tile_bytes = 9216 if self._threads >= 256 else 4608
        max_tile_recs = 32 if self._threads >= 256 else 16
        self._tile_recs = max(
            1, min(max_tile_recs, target_tile_bytes // self._record_bytes)
        )
        # Guard against exceeding the default 48 KiB static shared-memory limit.
        smem_bytes = (
            self._world_size * self._n_chunks * 4
            + self._world_size * 4
            + self._world_size * 4
            + self._topk * 4
            + self._tile_recs * 8
            + self._tile_recs * 4
            + self._tile_recs * self._record_bytes
            + 7 * 16  # conservative 16 B alignment padding across 7 allocations
        )
        if smem_bytes > _MAX_STATIC_SMEM_BYTES:
            raise ValueError(
                f"DCP KV gather SMEM requirement ({smem_bytes} B) exceeds "
                f"default static SMEM limit ({_MAX_STATIC_SMEM_BYTES} B) for "
                f"world_size={self._world_size}, topk={self._topk}, "
                f"record_bytes={self._record_bytes}"
            )
        self._has_request_ids = bool(has_request_ids)
        self._write_scratch_indices = bool(write_scratch_indices)

    @cute.jit
    def __call__(
        self,
        global_indices: cute.Pointer,
        latent_cache: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        scratch_indices: cute.Pointer,
        dst0: cute.Pointer,
        dst1: cute.Pointer,
        dst2: cute.Pointer,
        dst3: cute.Pointer,
        dst4: cute.Pointer,
        dst5: cute.Pointer,
        dst6: cute.Pointer,
        dst7: cute.Pointer,
        dst8: cute.Pointer,
        dst9: cute.Pointer,
        dst10: cute.Pointer,
        dst11: cute.Pointer,
        dst12: cute.Pointer,
        dst13: cute.Pointer,
        dst14: cute.Pointer,
        dst15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        local_page_records: Int32,
        page_rows: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        grid_x: Int32,
        wait_for_prior_consumer: Int32,
        stream: cuda.CUstream,
    ) -> None:
        self.kernel(
            global_indices,
            latent_cache,
            page_table,
            request_ids,
            scratch_indices,
            dst0,
            dst1,
            dst2,
            dst3,
            dst4,
            dst5,
            dst6,
            dst7,
            dst8,
            dst9,
            dst10,
            dst11,
            dst12,
            dst13,
            dst14,
            dst15,
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
            rows,
            group_records,
            local_page_records,
            page_rows,
            page_width,
            page_row_stride,
            page_stride_bytes,
            num_pages,
            wait_for_prior_consumer,
        ).launch(
            grid=(grid_x, 1, 1),
            block=(self._threads, 1, 1),
            cluster=None if target_is_pre_hopper() else (1, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        global_indices: cute.Pointer,
        latent_cache: cute.Pointer,
        page_table: cute.Pointer,
        request_ids: cute.Pointer,
        scratch_indices: cute.Pointer,
        dst0: cute.Pointer,
        dst1: cute.Pointer,
        dst2: cute.Pointer,
        dst3: cute.Pointer,
        dst4: cute.Pointer,
        dst5: cute.Pointer,
        dst6: cute.Pointer,
        dst7: cute.Pointer,
        dst8: cute.Pointer,
        dst9: cute.Pointer,
        dst10: cute.Pointer,
        dst11: cute.Pointer,
        dst12: cute.Pointer,
        dst13: cute.Pointer,
        dst14: cute.Pointer,
        dst15: cute.Pointer,
        signal0: cute.Pointer,
        signal1: cute.Pointer,
        signal2: cute.Pointer,
        signal3: cute.Pointer,
        signal4: cute.Pointer,
        signal5: cute.Pointer,
        signal6: cute.Pointer,
        signal7: cute.Pointer,
        signal8: cute.Pointer,
        signal9: cute.Pointer,
        signal10: cute.Pointer,
        signal11: cute.Pointer,
        signal12: cute.Pointer,
        signal13: cute.Pointer,
        signal14: cute.Pointer,
        signal15: cute.Pointer,
        rows: Int32,
        group_records: Int32,
        local_page_records: Int32,
        page_rows: Int32,
        page_width: Int32,
        page_row_stride: Int64,
        page_stride_bytes: Int64,
        num_pages: Int64,
        wait_for_prior_consumer: Int32,
    ) -> None:
        dsts = (
            dst0,
            dst1,
            dst2,
            dst3,
            dst4,
            dst5,
            dst6,
            dst7,
            dst8,
            dst9,
            dst10,
            dst11,
            dst12,
            dst13,
            dst14,
            dst15,
        )
        signals = (
            signal0,
            signal1,
            signal2,
            signal3,
            signal4,
            signal5,
            signal6,
            signal7,
            signal8,
            signal9,
            signal10,
            signal11,
            signal12,
            signal13,
            signal14,
            signal15,
        )

        smem = cutlass.utils.SmemAllocator()
        s_chunk_counts = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size * self._n_chunks,)),
            byte_alignment=16,
        )
        s_rank_base = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size,)),
            byte_alignment=16,
        )
        s_rank_count = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._world_size,)),
            byte_alignment=16,
        )
        s_owned_g = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._topk,)),
            byte_alignment=16,
        )
        s_tile_src = smem.allocate_tensor(
            element_type=Int64,
            layout=cute.make_layout((self._tile_recs,)),
            byte_alignment=16,
        )
        s_tile_valid = smem.allocate_tensor(
            element_type=Int32,
            layout=cute.make_layout((self._tile_recs,)),
            byte_alignment=16,
        )
        s_tile = smem.allocate_tensor(
            element_type=Uint32,
            layout=cute.make_layout((self._tile_recs * self._vec16_per_record * 4,)),
            byte_alignment=16,
        )
        s_tile_addr = shared_ptr_to_u32(s_tile.iterator)

        tidx_u, _, _ = cute.arch.thread_idx()
        bidx_u, _, _ = cute.arch.block_idx()
        gdim_u, _, _ = cute.arch.grid_dim()
        tidx = Int32(tidx_u)
        bidx = Int64(bidx_u)
        gdim = Int64(gdim_u)
        warp_id = tidx >> Int32(5)
        lane = tidx & Int32(31)
        lane_lt_mask = (Uint32(1) << Uint32(lane)) - Uint32(1)

        if wait_for_prior_consumer != Int32(0):
            block_pair_barrier(
                signals,
                self_signal=signals[self._rank],
                rank=self._rank,
                world_size=self._world_size,
                max_blocks=_MAX_BLOCKS,
            )

        cache_base = Int64(latent_cache.toint())
        global_indices_base = Int64(global_indices.toint())
        page_table_base = Int64(page_table.toint())
        request_ids_base = Int64(request_ids.toint())
        scratch_indices_base = Int64(scratch_indices.toint())

        # CTA-uniform row partition:
        # - gdim <= rows: each CTA handles whole rows strided by gdim (cpr_for_row=1).
        # - gdim > rows: exact disjoint multi-CTA split per row (zero idle CTAs).
        rows_i64 = Int64(rows)
        row_cur = Int64(0)
        row_step = Int64(1)
        row_end = Int64(0)
        sub_cta = Int32(0)
        cpr_for_row = Int32(1)
        if rows_i64 > Int64(0):
            if gdim <= rows_i64:
                row_cur = bidx
                row_step = gdim
                row_end = rows_i64
                sub_cta = Int32(0)
                cpr_for_row = Int32(1)
            else:
                base_cpr = gdim // rows_i64
                rem = gdim - base_cpr * rows_i64
                big_ctas = rem * (base_cpr + Int64(1))
                if bidx < big_ctas:
                    cpr_i64 = base_cpr + Int64(1)
                    row_cur = bidx // cpr_i64
                    sub_cta = Int32(bidx - row_cur * cpr_i64)
                    cpr_for_row = Int32(cpr_i64)
                else:
                    adj = bidx - big_ctas
                    row_cur = rem + adj // base_cpr
                    sub_cta = Int32(adj - (row_cur - rem) * base_cpr)
                    cpr_for_row = Int32(base_cpr)
                row_step = Int64(1)
                row_end = row_cur + Int64(1)

        do_write_si = cutlass.Boolean(False)
        if cutlass.const_expr(self._write_scratch_indices):
            do_write_si = sub_cta == Int32(0)

        while row_cur < row_end:
            row_slot_base = row_cur * Int64(self._topk)
            row_gi_base = global_indices_base + row_slot_base * Int64(4)
            row_si_base = scratch_indices_base + row_slot_base * Int64(4)

            # Phase 0a: count valid entries per (rank, 32-entry chunk) via warp ballot.
            c = warp_id
            while c < Int32(self._n_chunks):
                k = c * Int32(32) + lane
                g = Int32(ld_global_nc_u32(row_gi_base + Int64(k) * Int64(4)))
                owner = Int32(-1)
                if g >= Int32(0):
                    owner = (g // group_records) % Int32(self._world_size)
                if cutlass.const_expr(self._world_size <= 4):
                    for p in cutlass.range_constexpr(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == Int32(p)))
                        if lane == Int32(0):
                            s_chunk_counts[Int32(p * self._n_chunks) + c] = Int32(
                                cute.arch.popc(mask_p)
                            )
                else:
                    p_rt = Int32(0)
                    while p_rt < Int32(self._world_size):
                        mask_p = Uint32(cute.arch.vote_ballot_sync(owner == p_rt))
                        if lane == Int32(0):
                            s_chunk_counts[p_rt * Int32(self._n_chunks) + c] = Int32(
                                cute.arch.popc(mask_p)
                            )
                        p_rt += Int32(1)
                c += Int32(self._warps)
            cute.arch.sync_threads()

            # Phase 0b: per-rank exclusive chunk prefix sums + cross-rank base offsets.
            if tidx < Int32(self._world_size):
                p_base = tidx * Int32(self._n_chunks)
                running = Int32(0)
                c_idx = Int32(0)
                while c_idx < Int32(self._n_chunks):
                    cnt = s_chunk_counts[p_base + c_idx]
                    s_chunk_counts[p_base + c_idx] = running
                    running += cnt
                    c_idx += Int32(1)
                s_rank_count[tidx] = running
            cute.arch.sync_threads()

            if tidx == Int32(0):
                r_base = Int32(0)
                p_idx = Int32(0)
                while p_idx < Int32(self._world_size):
                    s_rank_base[p_idx] = r_base
                    r_base += s_rank_count[p_idx]
                    p_idx += Int32(1)
            cute.arch.sync_threads()

            # Phase 0c: compact self-owned global IDs into s_owned_g[0..n_self-1]
            # and (on sub_cta == 0) emit packed scratch_indices[row, 0..topk-1].
            c = warp_id
            while c < Int32(self._n_chunks):
                k = c * Int32(32) + lane
                g = Int32(ld_global_nc_u32(row_gi_base + Int64(k) * Int64(4)))
                owner = Int32(-1)
                if g >= Int32(0):
                    owner = (g // group_records) % Int32(self._world_size)

                if do_write_si:
                    out_slot = Int32(-1)
                    if cutlass.const_expr(self._world_size <= 4):
                        for p in cutlass.range_constexpr(self._world_size):
                            mask_p = Uint32(
                                cute.arch.vote_ballot_sync(owner == Int32(p))
                            )
                            if owner == Int32(p):
                                in_c = Int32(cute.arch.popc(mask_p & lane_lt_mask))
                                ord_p = (
                                    s_chunk_counts[Int32(p * self._n_chunks) + c] + in_c
                                )
                                out_slot = (
                                    Int32(row_slot_base) + s_rank_base[Int32(p)] + ord_p
                                )
                                if cutlass.const_expr(p == self._rank):
                                    s_owned_g[ord_p] = g
                    else:
                        p_rt = Int32(0)
                        while p_rt < Int32(self._world_size):
                            mask_p = Uint32(cute.arch.vote_ballot_sync(owner == p_rt))
                            if owner == p_rt:
                                in_c = Int32(cute.arch.popc(mask_p & lane_lt_mask))
                                ord_p = (
                                    s_chunk_counts[p_rt * Int32(self._n_chunks) + c]
                                    + in_c
                                )
                                out_slot = (
                                    Int32(row_slot_base) + s_rank_base[p_rt] + ord_p
                                )
                                if p_rt == Int32(self._rank):
                                    s_owned_g[ord_p] = g
                            p_rt += Int32(1)
                    st_global_u32(row_si_base + Int64(k) * Int64(4), Uint32(out_slot))
                else:
                    mask_self = Uint32(
                        cute.arch.vote_ballot_sync(owner == Int32(self._rank))
                    )
                    if owner == Int32(self._rank):
                        in_c = Int32(cute.arch.popc(mask_self & lane_lt_mask))
                        ord_self = (
                            s_chunk_counts[Int32(self._rank * self._n_chunks) + c]
                            + in_c
                        )
                        s_owned_g[ord_self] = g
                c += Int32(self._warps)
            cute.arch.sync_threads()

            # Phase 1: partition [0, n_self) into disjoint 4-record (1,152 B = 9 x 128 B)
            # aligned contiguous ranges across sub_cta in [0, cpr_for_row).
            n_self = s_rank_count[Int32(self._rank)]
            self_base = s_rank_base[Int32(self._rank)]

            ord_start = Int32(0)
            ord_end = n_self
            if cpr_for_row > Int32(1):
                per_cta_raw = (n_self + cpr_for_row - Int32(1)) // cpr_for_row
                per_cta = ((per_cta_raw + Int32(3)) // Int32(4)) * Int32(4)
                ord_start = sub_cta * per_cta
                ord_end = ord_start + per_cta
                if ord_start > n_self:
                    ord_start = n_self
                if ord_end > n_self:
                    ord_end = n_self

            pt_row = Int64(0)
            if cutlass.const_expr(self._has_request_ids):
                pt_row = Int64(
                    Int32(ld_global_nc_u32(request_ids_base + row_cur * Int64(4)))
                )
            else:
                if page_row_stride != Int64(0):
                    pt_row = row_cur
            pt_row_base = page_table_base + pt_row * page_row_stride * Int64(4)

            tile_base = ord_start
            while tile_base < ord_end:
                rem_recs = ord_end - tile_base
                tile_recs = (
                    Int32(self._tile_recs)
                    if rem_recs > Int32(self._tile_recs)
                    else rem_recs
                )
                tile_vec16 = tile_recs * Int32(self._vec16_per_record)

                # Resolve all tile_recs page-table entries in parallel in Warp 0.
                if tidx < tile_recs:
                    src_addr = Int64(0)
                    is_valid = Int32(0)
                    if (pt_row >= Int64(0)) & (pt_row < Int64(page_rows)):
                        g_rec = s_owned_g[tile_base + tidx]
                        gg = g_rec // group_records
                        local_rec = (gg // Int32(self._world_size)) * group_records + (
                            g_rec - gg * group_records
                        )
                        local_page = local_rec // local_page_records
                        off_in_page = local_rec - local_page * local_page_records
                        if (local_page >= Int32(0)) & (local_page < page_width):
                            phys_i32 = Int32(
                                ld_global_nc_u32(
                                    pt_row_base + Int64(local_page) * Int64(4)
                                )
                            )
                            phys_i64 = Int64(phys_i32)
                            if (phys_i64 >= Int64(0)) & (phys_i64 < num_pages):
                                src_addr = (
                                    cache_base
                                    + phys_i64 * page_stride_bytes
                                    + Int64(off_in_page) * Int64(self._record_bytes)
                                )
                                is_valid = Int32(1)
                    s_tile_src[tidx] = src_addr
                    s_tile_valid[tidx] = is_valid
                cute.arch.sync_threads()

                # Stage A: full-warp 32/32 load from rank-local cache into SMEM tile.
                vec_idx = tidx
                while vec_idx < tile_vec16:
                    rec_in_tile = vec_idx // Int32(self._vec16_per_record)
                    v_in_rec = vec_idx - rec_in_tile * Int32(self._vec16_per_record)
                    v0 = Uint32(0)
                    v1 = Uint32(0)
                    v2 = Uint32(0)
                    v3 = Uint32(0)
                    if s_tile_valid[rec_in_tile] != Int32(0):
                        v0, v1, v2, v3 = ld_global_nc_v4_u32(
                            s_tile_src[rec_in_tile] + (Int64(v_in_rec) << Int64(4))
                        )
                    st_shared_v4_u32(
                        s_tile_addr + (vec_idx << Int32(4)),
                        v0,
                        v1,
                        v2,
                        v3,
                    )
                    vec_idx += Int32(self._threads)
                cute.arch.sync_threads()

                # Stage B: full-warp 32/32 128 B-coalesced P2P burst per peer.
                tile_dst_base = (row_slot_base + Int64(self_base + tile_base)) * Int64(
                    self._record_bytes
                )
                _flush_tile_all_peers(
                    dsts,
                    tile_dst_base,
                    s_tile_addr,
                    tile_vec16,
                    tidx,
                    threads=self._threads,
                    rank=self._rank,
                    world_size=self._world_size,
                )
                cute.arch.sync_threads()

                tile_base += tile_recs

            row_cur += row_step

        block_pair_barrier(
            signals,
            self_signal=signals[self._rank],
            rank=self._rank,
            world_size=self._world_size,
            max_blocks=_MAX_BLOCKS,
        )


@program_cache
def _get_compiled_kv_gather(
    world_size: int,
    rank: int,
    topk: int,
    record_bytes: int = 288,
    threads: int = 256,
    has_request_ids: bool = False,
    write_scratch_indices: bool = True,
    device_index: int = 0,
) -> Callable:
    """Compile and retain one Contiguous Per-Rank Packed DCP NVFP4 KV gather launcher."""
    del device_index  # keep device-local program handles distinct in @program_cache
    launch = _DCPKVGatherLaunch(
        world_size=world_size,
        rank=rank,
        topk=topk,
        record_bytes=record_bytes,
        threads=threads,
        has_request_ids=has_request_ids,
        write_scratch_indices=write_scratch_indices,
    )
    key = (
        int(world_size),
        int(rank),
        int(topk),
        int(record_bytes),
        int(threads),
        bool(has_request_ids),
        bool(write_scratch_indices),
    )
    raise_if_kernel_resolution_frozen(
        "cute.compile",
        target=launch,
        cache_key=key,
    )
    u32_ptr = make_ptr(Uint32, 16, cute.AddressSpace.gmem, assumed_align=4)
    u8_ptr = make_ptr(Uint8, 16, cute.AddressSpace.gmem, assumed_align=16)
    raw = b12x_compile(
        launch,
        u32_ptr,
        u8_ptr,
        u32_ptr,
        u32_ptr,
        u32_ptr,
        *(u8_ptr for _ in range(_MAX_PEERS)),
        *(u32_ptr for _ in range(_MAX_PEERS)),
        1,
        16,
        128,
        1,
        1,
        1,
        128 * record_bytes,
        1,
        1,
        0,
        current_cuda_stream(),
        compile_spec=KernelCompileSpec.from_key(
            "comm.pcie.dcp_kv_gather.sender_push",
            4,
            key,
            labels=(
                "world_size",
                "rank",
                "topk",
                "record_bytes",
                "threads",
                "has_request_ids",
                "write_scratch_indices",
            ),
        ),
    )

    def run(
        global_indices_ptr: int,
        latent_cache_ptr: int,
        page_table_ptr: int,
        request_ids_ptr: int | None,
        scratch_indices_ptr: int | None,
        dst_ptrs: Sequence[int],
        signal_ptrs: Sequence[int],
        *,
        rows: int,
        group_records: int,
        local_page_records: int,
        page_rows: int,
        page_width: int,
        page_row_stride: int,
        page_stride_bytes: int,
        num_pages: int,
        blocks: int,
        wait_for_prior_consumer: bool,
    ) -> None:
        if has_request_ids != (request_ids_ptr is not None):
            raise ValueError(
                "request_ids presence differs from compiled KV gather mode"
            )
        if write_scratch_indices != (scratch_indices_ptr is not None):
            raise ValueError(
                "scratch_indices presence differs from compiled KV gather mode"
            )
        dsts = pad_ptrs(dst_ptrs, world_size, max_peers=_MAX_PEERS)
        signals = pad_ptrs(signal_ptrs, world_size, max_peers=_MAX_PEERS)
        launch_stream = current_cuda_stream()
        require_min_compute_sms(
            int(blocks),
            stream=launch_stream,
            owner="PCIe dcp_kv_gather.sender_push",
        )
        raw(
            make_ptr(
                Uint32, int(global_indices_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint8, int(latent_cache_ptr), cute.AddressSpace.gmem, assumed_align=16
            ),
            make_ptr(
                Uint32, int(page_table_ptr), cute.AddressSpace.gmem, assumed_align=4
            ),
            make_ptr(
                Uint32,
                16 if request_ids_ptr is None else int(request_ids_ptr),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            make_ptr(
                Uint32,
                16 if scratch_indices_ptr is None else int(scratch_indices_ptr),
                cute.AddressSpace.gmem,
                assumed_align=4,
            ),
            *(
                make_ptr(Uint8, ptr, cute.AddressSpace.gmem, assumed_align=16)
                for ptr in dsts
            ),
            *(
                make_ptr(Uint32, ptr, cute.AddressSpace.gmem, assumed_align=4)
                for ptr in signals
            ),
            int(rows),
            int(group_records),
            int(local_page_records),
            int(page_rows),
            int(page_width),
            int(page_row_stride),
            int(page_stride_bytes),
            int(num_pages),
            int(blocks),
            int(bool(wait_for_prior_consumer)),
            launch_stream,
        )

    return attach_programs(run, raw)


__all__ = [
    "_DCPKVGatherLaunch",
    "_MAX_BLOCKS",
    "_MAX_PEERS",
    "_MAX_STATIC_SMEM_BYTES",
    "_flush_tile_all_peers",
    "_get_compiled_kv_gather",
    "_store_tile_to_dst",
]
