"""DSV4 MG prefill IO helper.

FlashInfer DSV4 prefill bulk-stages only the 448-byte NoPE FP8 payload into
shared memory. The 64-dim RoPE component is consumed from global/L2 by the math
warps, while the 8-byte UE8M0 footer is scalar-gathered into a contiguous smem
scale buffer.
"""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass import Boolean, Int32, Int64, Uint32

from b12x._lib.intrinsics.memory import (
    cp_async_bulk_g2s_mbar,
    get_ptr_as_int64,
    ld_global_nc_v2_u32,
    ld_global_v2_u32,
    shared_ptr_to_u32,
)
from b12x._lib.intrinsics.atomics import st_shared_u32
from .io import stage_dsv41_fp8_scales

_DSV4_IO_STRIDE = 576
_DSV4_NOPE_BYTES = 448
_DSV4_FOOTER_BYTES = 8
_IO_THREADS = 128

# GLM (ARBITRARY_FP32) KV gmem layout: per-token 656B contiguous record
# (512 e4m3 nope + 16 inline fp32 scales + 128 bf16 rope). NO grouped footer --
# the inline fp32 scales travel WITH the nope (bulk #1, 528B -> kv_fp8 row). The
# MG path reads rope from global/L2 (no smem staging), so only the 528B bulk is
# issued here.
_GLM_IO_STRIDE = 656
_GLM_NOPE_SCALE_BYTES = 528
_GLM_NEXT_IO_STRIDE = 528
# NVFP4 MLA latent record: 256B E2M1 NoPE + 32B E4M3 group-16 scales + 16B pad
# + 128B BF16 RoPE. The 288B NoPE+scales+pad region bulk-copies into the kv_fp8
# row; RoPE is read from global/L2 by the math exactly like GLM.
_NVFP4_IO_STRIDE = 432
_GLM_NEXT_NVFP4_IO_STRIDE = 304
_NVFP4_NOPE_SCALE_BYTES = 288
_NVFP4_FP8_ROPE_IO_STRIDE = 368


def _validate_prefill_io_geometry(bi: int, io_threads: int) -> tuple[int, int, int]:
    """Validate 32-aligned producer-warp geometry and return (active_lanes, active_warps, entries_per_warp)."""
    bi_i = int(bi)
    io_threads_i = int(io_threads)
    active_lanes = min(bi_i, io_threads_i)
    if (
        bi_i % 32 != 0
        or io_threads_i % 32 != 0
        or active_lanes == 0
        or bi_i % active_lanes != 0
    ):
        raise ValueError(
            f"prefill IO gather requires 32-aligned bi={bi_i} divisible by "
            f"min(bi, io_threads={io_threads_i})"
        )
    active_warps = active_lanes // 32
    entries_per_warp = bi_i // active_warps
    return active_lanes, active_warps, entries_per_warp


def prefill_full_mbar_arrive_count(
    bi: int, io_threads: int, *, dsv41_bf16: bool
) -> int:
    """Return the expected arrival count on a prefill full mbarrier."""
    del dsv41_bf16
    _, active_warps, _ = _validate_prefill_io_geometry(bi, io_threads)
    return active_warps


@cute.jit
def io_issue_gather_dsv4_nope(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    kv_sc_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    io_threads: cutlass.Constexpr = _IO_THREADS,
    dsv41_swa: cutlass.Constexpr = True,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one BI=64 DSV4 prefill tile into MG smem.

    This is the DSV4-only equivalent of FlashInfer
    ``io_gather_scales`` + ``io_bulk_gather_tile`` with
    ``KV_SMEM_COPY_BYTES == D_NOPE``.
    """
    if cutlass.const_expr(kv_smem_stride == 544):
        io_issue_gather_glm_mg(
            kv_cache_u8,
            topk_indices,
            kv_fp8_dst_addr,
            full_mbar_ptr,
            g_start,
            g_end,
            page_block_size,
            stride_kv_block,
            io_lane,
            bi=bi,
            kv_smem_stride=kv_smem_stride,
            io_threads=io_threads,
            scale_format=2,
            has_rope=False,
            dsv41=True,
            dsv41_swa=dsv41_swa,
            coherent_loads=coherent_loads,
        )
        return
    _ios = Int64(_DSV4_IO_STRIDE)
    _nope = Int32(_DSV4_NOPE_BYTES)
    _foot = Int32(_DSV4_FOOTER_BYTES)
    active_lanes, active_warps, entries_per_warp = _validate_prefill_io_geometry(
        int(bi), int(io_threads)
    )

    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])

            f0 = Uint32(0)
            f1 = Uint32(0)
            if idx_raw >= Int32(0):
                block_idx = idx_raw // page_block_size
                local_idx = idx_raw - block_idx * page_block_size
                scale_base_off = (
                    Int64(block_idx) * stride_kv_block
                    + Int64(page_block_size) * _ios
                    + Int64(local_idx) * Int64(_foot)
                )
                if cutlass.const_expr(coherent_loads):
                    f0, f1 = ld_global_v2_u32(
                        get_ptr_as_int64(kv_cache_u8, scale_base_off)
                    )
                else:
                    f0, f1 = ld_global_nc_v2_u32(
                        get_ptr_as_int64(kv_cache_u8, scale_base_off)
                    )
            s_byte = entry * _foot
            st_shared_u32(kv_sc_dst_addr + s_byte, f0)
            st_shared_u32(kv_sc_dst_addr + s_byte + Int32(4), f1)
        eo += Int32(io_threads)

    cute.arch.fence_acq_rel_cta()

    # Each active producer warp (32 lanes) syncs its own SMEM footer stores,
    # registers its own transaction-byte share + arrival on full_mbar_ptr, and
    # syncs again before issuing cp.async.bulk so no lane outruns expect_tx.
    if io_lane < Int32(active_lanes):
        cute.arch.sync_warp()
        if (io_lane & Int32(31)) == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar_ptr, Int32(entries_per_warp * _DSV4_NOPE_BYTES)
            )
        cute.arch.sync_warp()

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)


@cute.jit
def io_issue_gather_glm_mg(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    bi: cutlass.Constexpr,
    kv_smem_stride: cutlass.Constexpr,
    io_threads: cutlass.Constexpr = _IO_THREADS,
    scale_format: cutlass.Constexpr = 1,
    has_rope: cutlass.Constexpr = True,
    fp8_rope: cutlass.Constexpr = False,
    per_token_latent_scale: cutlass.Constexpr = False,
    kv_sc_dst_addr: Int32 = Int32(0),
    dsv41: cutlass.Constexpr = False,
    dsv41_swa: cutlass.Constexpr = True,
    dsv41_fp8: cutlass.Constexpr = False,
    ratio_dst_addr: Int32 = Int32(0),
    ratio_stride: cutlass.Constexpr = 0,
    coherent_loads: cutlass.Constexpr = False,
    valid_mask_dst_addr: Int32 | None = None,
    use_u64_valid_mask: cutlass.Constexpr = False,
):
    """Gather one BI=64 GLM / NVFP4 / DSV4.1 prefill tile into MG smem."""
    if cutlass.const_expr(
        dsv41
        and not dsv41_fp8
        and use_u64_valid_mask
        and not dsv41_swa
        and bi == 64
        and io_threads >= 64
        and ((bi + io_threads - 1) // io_threads) == 1
        and valid_mask_dst_addr is None
    ):
        raise ValueError(
            "valid_mask_dst_addr must be provided when use_u64_valid_mask=True"
        )
    if cutlass.const_expr(dsv41 and not dsv41_fp8):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        arrive_lanes = min(int(bi), int(io_threads))
        arrive_warps = (arrive_lanes + 31) // 32
        if io_lane < Int32(arrive_warps * 32):
            io_iters = (bi + io_threads - 1) // io_threads
            cached_idx = cute.make_rmem_tensor((io_iters,), Int32)
            warp_valid = Int32(0)
            warp_ballot = Uint32(0)
            for it in cutlass.range_constexpr(io_iters):
                entry = Int32(it * io_threads) + io_lane
                idx_raw = Int32(-1)
                if entry < Int32(bi) and g_start + entry < g_end:
                    idx_raw = Int32(topk_indices[g_start + entry])
                cached_idx[it] = idx_raw
                is_valid = (entry < Int32(bi)) & (idx_raw >= Int32(0))
                warp_ballot = cute.arch.vote_ballot_sync(Boolean(is_valid))
                warp_valid += Int32(cute.arch.popc(warp_ballot))
            # Register exact valid TMA bytes and launch bulk copies BEFORE
            # tag/mask SMEM writes so DRAM latency overlaps staging.
            if (io_lane & Int32(31)) == Int32(0) and warp_valid > Int32(0):
                cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * _nope)
            cute.arch.sync_warp()
            full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
            for it in cutlass.range_constexpr(io_iters):
                entry = Int32(it * io_threads) + io_lane
                idx_raw = cached_idx[it]
                if entry < Int32(bi) and idx_raw >= Int32(0):
                    block_idx = idx_raw // page_block_size
                    local_idx = idx_raw - block_idx * page_block_size
                    data_base_off = (
                        Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
                    )
                    cp_async_bulk_g2s_mbar(
                        kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                        get_ptr_as_int64(kv_cache_u8, data_base_off),
                        _nope,
                        full_mbar_u32,
                    )
            if cutlass.const_expr(
                use_u64_valid_mask
                and not dsv41_swa
                and bi == 64
                and io_threads >= 64
                and io_iters == 1
            ):
                # Store the two 32-bit warp validity ballots directly into unused
                # w_head_sc (8 B/slot * 3 slots = 24 B), replacing 64 per-row
                # source_tag STS.32 writes with 2 STS.32.
                if io_lane < Int32(64) and (io_lane & Int32(31)) == Int32(0):
                    st_shared_u32(
                        valid_mask_dst_addr + (io_lane >> Int32(5)) * Int32(4),
                        warp_ballot,
                    )
            else:
                for it in cutlass.range_constexpr(io_iters):
                    entry = Int32(it * io_threads) + io_lane
                    if entry < Int32(bi):
                        source_tag = Uint32(2)
                        if cached_idx[it] >= Int32(0):
                            source_tag = Uint32(1 if dsv41_swa else 0)
                        st_shared_u32(
                            kv_fp8_dst_addr + entry * Int32(kv_smem_stride) + _tag_off,
                            source_tag,
                        )
            cute.arch.fence_acq_rel_cta()
            cute.arch.sync_warp()
            if (io_lane & Int32(31)) == Int32(0):
                cute.arch.mbarrier_arrive(full_mbar_ptr)
        return

    active_lanes, active_warps, entries_per_warp = _validate_prefill_io_geometry(
        int(bi), int(io_threads)
    )
    if cutlass.const_expr(dsv41):
        _ios = Int64(528 if dsv41_swa else 288)
        _nope = Int32(528 if dsv41_swa else 288)
        _tag_off = Int32(528 if (dsv41_swa or kv_smem_stride >= 544) else 288)
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                idx_raw = Int32(-1)
                if g_start + entry < g_end:
                    idx_raw = Int32(topk_indices[g_start + entry])
                source_tag = Uint32(2)
                if idx_raw >= Int32(0):
                    source_tag = Uint32(1 if dsv41_swa else 0)
                st_shared_u32(
                    kv_fp8_dst_addr + entry * Int32(kv_smem_stride) + _tag_off,
                    source_tag,
                )
                if cutlass.const_expr(dsv41_fp8):
                    metadata_idx = idx_raw
                    if metadata_idx < Int32(0):
                        metadata_idx = Int32(0)
                    metadata_block = metadata_idx // page_block_size
                    metadata_local = metadata_idx - metadata_block * page_block_size
                    stage_dsv41_fp8_scales(
                        kv_cache_u8,
                        Int64(metadata_block) * stride_kv_block
                        + Int64(metadata_local) * _ios,
                        ratio_dst_addr + entry * Int32(ratio_stride),
                        kv_sc_dst_addr + entry * Int32(8),
                        idx_raw >= Int32(0),
                        swa=dsv41_swa,
                        coherent_loads=coherent_loads,
                    )
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
    elif cutlass.const_expr(scale_format == 2):
        if cutlass.const_expr(fp8_rope):
            _ios = Int64(_NVFP4_FP8_ROPE_IO_STRIDE)
        elif cutlass.const_expr(has_rope):
            _ios = Int64(_NVFP4_IO_STRIDE)
        else:
            _ios = Int64(_GLM_NEXT_NVFP4_IO_STRIDE)
        _nope = Int32(_NVFP4_NOPE_SCALE_BYTES)
    else:
        _ios = Int64(_GLM_IO_STRIDE if has_rope else _GLM_NEXT_IO_STRIDE)
        _nope = Int32(_GLM_NOPE_SCALE_BYTES)

    if cutlass.const_expr(scale_format == 2 and per_token_latent_scale):
        eo = Int32(0)
        for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
            entry = eo + io_lane
            if entry < Int32(bi):
                cand_pos = g_start + entry
                idx_raw = Int32(-1)
                if cand_pos < g_end:
                    idx_raw = Int32(topk_indices[cand_pos])
                f1 = Uint32(0)
                if idx_raw >= Int32(0):
                    block_idx = idx_raw // page_block_size
                    local_idx = idx_raw - block_idx * page_block_size
                    scale_base_off = (
                        Int64(block_idx) * stride_kv_block
                        + Int64(local_idx) * _ios
                        + Int64(288)
                    )
                    if cutlass.const_expr(coherent_loads):
                        _, f1 = ld_global_v2_u32(
                            get_ptr_as_int64(kv_cache_u8, scale_base_off)
                        )
                    else:
                        _, f1 = ld_global_nc_v2_u32(
                            get_ptr_as_int64(kv_cache_u8, scale_base_off)
                        )
                st_shared_u32(kv_sc_dst_addr + entry * Int32(4), f1)
            eo += Int32(io_threads)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()

    if io_lane < Int32(active_lanes):
        if (io_lane & Int32(31)) == Int32(0):
            cute.arch.mbarrier_arrive_and_expect_tx(
                full_mbar_ptr, Int32(entries_per_warp) * _nope
            )
        cute.arch.sync_warp()

    full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
    eo = Int32(0)
    for _ in cutlass.range_constexpr((bi + io_threads - 1) // io_threads):
        entry = eo + io_lane
        if entry < Int32(bi):
            cand_pos = g_start + entry
            idx_raw = Int32(-1)
            if cand_pos < g_end:
                idx_raw = Int32(topk_indices[cand_pos])
            idx = idx_raw
            if idx < Int32(0):
                idx = Int32(0)
            block_idx = idx // page_block_size
            local_idx = idx - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(local_idx) * _ios
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + entry * Int32(kv_smem_stride),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                _nope,
                full_mbar_u32,
            )
        eo += Int32(io_threads)


@cute.jit
def io_issue_gather_dsv41_swa32(
    kv_cache_u8: cute.Tensor,
    topk_indices: cute.Tensor,
    kv_fp8_dst_addr: Int32,
    valid_mask_dst_addr: Int32,
    full_mbar_ptr,
    g_start: Int32,
    g_end: Int32,
    page_block_size: Int32,
    stride_kv_block: Int64,
    io_lane: Int32,
    *,
    coherent_loads: cutlass.Constexpr = False,
):
    """Gather one 32-row DSV4.1 SWA MXFP8 sub-tile at conflict-free 528B stride.

    Uses a single IO warp (``io_lane < 32``):
    - Computes the exact 32-bit candidate validity mask via one ``vote_ballot_sync``.
    - Registers exact valid TMA bytes (``popc(valid_mask) * 528``) via
      ``mbarrier_expect_tx`` and launches 528B ``cp.async.bulk`` transfers before
      storing the 4-byte ``valid_mask`` to shared memory.
    - Emits ``fence_acq_rel_cta()`` + ``sync_warp()`` and a single warp-leader
      ``mbarrier_arrive(full_mbar_ptr)`` (so ``full_mbar_ptr`` must be initialized
      with arrive count 1).
    """
    if io_lane < Int32(32):
        idx_raw = Int32(-1)
        if g_start + io_lane < g_end:
            idx_raw = Int32(topk_indices[g_start + io_lane])
        is_valid = idx_raw >= Int32(0)
        valid_mask = cute.arch.vote_ballot_sync(Boolean(is_valid))
        warp_valid = Int32(cute.arch.popc(valid_mask))
        if io_lane == Int32(0) and warp_valid > Int32(0):
            cute.arch.mbarrier_expect_tx(full_mbar_ptr, warp_valid * Int32(528))
        cute.arch.sync_warp()
        full_mbar_u32 = shared_ptr_to_u32(full_mbar_ptr)
        if is_valid:
            block_idx = idx_raw // page_block_size
            local_idx = idx_raw - block_idx * page_block_size
            data_base_off = Int64(block_idx) * stride_kv_block + Int64(
                local_idx
            ) * Int64(528)
            cp_async_bulk_g2s_mbar(
                kv_fp8_dst_addr + io_lane * Int32(528),
                get_ptr_as_int64(kv_cache_u8, data_base_off),
                Int32(528),
                full_mbar_u32,
            )
        if io_lane == Int32(0):
            st_shared_u32(valid_mask_dst_addr, valid_mask)
        cute.arch.fence_acq_rel_cta()
        cute.arch.sync_warp()
        if io_lane == Int32(0):
            cute.arch.mbarrier_arrive(full_mbar_ptr)
