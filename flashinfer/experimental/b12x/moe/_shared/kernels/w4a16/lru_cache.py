"""CUDA-Graph-safe GPU-resident dynamic LRU expert cache for W4A16 MoE.

Keeps up to ``E_max`` hot experts in VRAM (``vram_w13``, ``vram_w2``) with a
runtime-elastic active capacity ``active_slots[0] in [E_min, E_max]`` backed by
all ``E_global`` canonical experts in NUMA-local 2 MiB THP / HugeTLB
``MappedHost`` memory (``host_w13``, ``host_w2``). Every kernel has fixed
grid/block dimensions and zero host synchronization, making it directly
capturable inside CUDA Graphs (with zero graph recapture across elastic
``active_slots`` transitions) and traceable by ``torch.compile`` / ``ignition``
via ``torch.library.custom_op``.

Three execution regimes:
  1. Pure 1-pass decode (``allow_overflow=False``, ``M * top_k <= E_min``):
     ``lru_admit_kernel`` + ``lru_gather_kernel`` admit misses into the oldest
     non-active VRAM slots in ``[0, active_slots[0])`` (empty ``-1`` slots sort
     first for cold-boot and post-grow self-warming) while guaranteeing
     active-set eviction protection.
  2. Hybrid overflow-safe decode (``allow_overflow=True``, ``M * top_k > E_min``):
     admits up to ``active_slots[0] - n_hits`` misses into VRAM and spills any
     remaining active misses (``<= E_global - E_min``) into the shared bounce
     buffer.
  3. Zero-thrash 2-pass prefill (``lru_prefill_split_kernel`` + ``lru_gather_kernel``):
     exits immediately when all ``E_global`` experts are resident; otherwise
     fills only empty ``-1`` active slots without evicting any populated hot
     decode slot, and maps overflow active misses to the shared bounce buffer
     for Pass 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import launch_triton

DEFAULT_GATHER_CTAS = 128
_ADMIT_WARPS = 8
_GATHER_WARPS = 8
_INT64_MAX = 0x7FFFFFFFFFFFFFFF


def _next_power_of_2(value: int) -> int:
    value = int(value)
    if value <= 1:
        return 1
    return 1 << (value - 1).bit_length()


def _choose_gather_block_words(w13_words: int, w2_words: int) -> tuple[int, bool]:
    """Select 128-bit coalesced gather tile width in int32 words.

    Step-5 W4A16 geometry (``w13=196,608``, ``w2=98,304`` int32 words/expert)
    divides evenly by ``1024`` words (4 KiB = 256 uint4 = 1 uint4/thread at 8
    warps), yielding ``288`` exact 4 KiB chunks/expert (``192`` w13 + ``96`` w2).
    """
    for candidate in (1024, 512, 256, 128, 64):
        if w13_words % candidate == 0 and w2_words % candidate == 0:
            return candidate, True
    return 1024, False


@triton.jit(do_not_specialize=["num_routes"])
def lru_admit_kernel(
    topk_ids_ptr,
    expert_to_slot_ptr,
    slot_to_expert_ptr,
    slot_last_used_ptr,
    step_counter_ptr,
    active_slots_ptr,
    all_w13_gscale_ptr,
    all_w2_gscale_ptr,
    vram_w13_gscale_ptr,
    vram_w2_gscale_ptr,
    miss_expert_ids_ptr,
    miss_slot_ids_ptr,
    miss_count_ptr,
    miss_is_bounce_ptr,
    bounce_expert_map_ptr,
    bounce_slot_to_expert_ptr,
    bounce_w13_gscale_ptr,
    bounce_w2_gscale_ptr,
    bounce_has_work_ptr,
    num_routes,
    E_GLOBAL: tl.constexpr,
    E_MAX: tl.constexpr,
    B_SLOTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
    SLOT_SHIFT: tl.constexpr,
    SLOT_MASK: tl.constexpr,
    ALLOW_OVERFLOW: tl.constexpr,
):
    """Single-CTA (256-thread) in-graph elastic LRU hit tracker, victim selector & admitter."""
    ts = tl.load(step_counter_ptr).to(tl.int64) + 1
    tl.store(step_counter_ptr, ts)

    e_active = tl.load(active_slots_ptr).to(tl.int32)
    e_active = tl.minimum(tl.maximum(e_active, 0), E_MAX)

    e_idx = tl.arange(0, BLOCK_E)
    e_valid = e_idx < E_GLOBAL

    # Step 1: Build active expert presence vector from topk_ids[0..num_routes-1].
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for r0 in range(0, num_routes, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < num_routes
        gid64 = tl.load(topk_ids_ptr + r_offs, mask=r_mask, other=-1).to(tl.int64)
        is_valid = r_mask & (gid64 >= 0) & (gid64 < E_GLOBAL)
        safe_gid = tl.where(is_valid, gid64, 0).to(tl.int32)
        counts += tl.histogram(safe_gid, BLOCK_E, mask=is_valid)

    active = e_valid & (counts > 0)
    active_i32 = active.to(tl.int32)

    # Step 2: Check resident hits, protect ALL active resident slots from eviction,
    # and identify active missing experts. Only slots [0, e_active) are live.
    cur_slot = tl.load(expert_to_slot_ptr + e_idx, mask=e_valid, other=-1).to(tl.int32)
    is_miss = active & (cur_slot < 0)

    s_idx = tl.arange(0, BLOCK_E)
    s_valid = s_idx < e_active
    slot_owner = tl.load(slot_to_expert_ptr + s_idx, mask=s_valid, other=-1).to(
        tl.int32
    )
    slot_lu = tl.load(slot_last_used_ptr + s_idx, mask=s_valid, other=0).to(tl.int64)

    has_owner = s_valid & (slot_owner >= 0) & (slot_owner < E_GLOBAL)
    safe_owner = tl.where(has_owner, slot_owner, 0)
    slot_is_active_hit = has_owner & (tl.gather(active_i32, safe_owner, axis=0) != 0)

    # Coalesced timestamp update on all resident active hits (zero RAW hazard with Step 3).
    ts_vec = tl.zeros((BLOCK_E,), dtype=tl.int64) + ts
    tl.store(slot_last_used_ptr + s_idx, ts_vec, mask=slot_is_active_hit)

    n_miss = tl.sum(is_miss.to(tl.int32), axis=0)
    if n_miss == 0:
        tl.store(miss_count_ptr, n_miss)
        if ALLOW_OVERFLOW:
            prev_b = tl.load(bounce_has_work_ptr).to(tl.int32)
            if prev_b != 0:
                tl.store(
                    bounce_expert_map_ptr + e_idx,
                    tl.full((BLOCK_E,), -1, dtype=tl.int32),
                    mask=e_valid,
                )
                b_idx = tl.arange(0, BLOCK_B)
                tl.store(
                    bounce_slot_to_expert_ptr + b_idx,
                    tl.full((BLOCK_B,), -1, dtype=tl.int32),
                    mask=b_idx < B_SLOTS,
                )
                tl.store(bounce_has_work_ptr, tl.full((), 0, dtype=tl.int32))
        return

    # Step 3 & 4: Branchless BLOCK_E-element bitonic sort over eviction candidates.
    # Empty slots (slot_owner < 0) get effective timestamp 0 and ALWAYS sort first.
    # Active hits and s >= e_active are keyed to INT64_MAX and are NEVER evicted.
    eligible = s_valid & (~slot_is_active_hit)
    zero_i64 = tl.zeros((BLOCK_E,), dtype=tl.int64)
    eff_lu = tl.where(has_owner, slot_lu, zero_i64)
    sentinel = tl.full((BLOCK_E,), 0x7FFFFFFFFFFFFFFF, dtype=tl.int64)
    evict_keys = tl.where(
        eligible,
        (eff_lu << SLOT_SHIFT) | s_idx.to(tl.int64),
        sentinel,
    )
    sorted_evict_keys = tl.sort(evict_keys, descending=False)
    sorted_slots = (sorted_evict_keys & SLOT_MASK).to(tl.int32)

    # Step 5: Assign the N_miss oldest non-active VRAM slots to missing experts.
    # Every evicted old_e had expert_to_slot[old_e] >= 0 while every admitted e
    # had expert_to_slot[e] == -1, so {old_e} and {e} are strictly disjoint.
    n_eligible = tl.sum(eligible.to(tl.int32), axis=0)
    miss_rank = tl.cumsum(is_miss.to(tl.int32), axis=0) - 1
    safe_rank = tl.where(is_miss, miss_rank, 0)

    is_vram_admit = is_miss & (miss_rank < n_eligible)
    safe_vram_rank = tl.where(is_vram_admit, miss_rank, 0)
    dst_s = tl.gather(sorted_slots, safe_vram_rank, axis=0)
    safe_dst_s = tl.where(is_vram_admit, dst_s, 0)

    old_e = tl.gather(slot_owner, safe_dst_s, axis=0)
    has_old = is_vram_admit & (old_e >= 0) & (old_e < E_GLOBAL)
    safe_old_e = tl.where(has_old, old_e, 0)
    tl.store(
        expert_to_slot_ptr + safe_old_e,
        tl.full((BLOCK_E,), -1, dtype=tl.int32),
        mask=has_old,
    )

    g13 = tl.load(all_w13_gscale_ptr + e_idx, mask=is_miss, other=0.0)
    g2 = tl.load(all_w2_gscale_ptr + e_idx, mask=is_miss, other=0.0)

    tl.store(expert_to_slot_ptr + e_idx, dst_s, mask=is_vram_admit)
    tl.store(slot_to_expert_ptr + safe_dst_s, e_idx.to(tl.int32), mask=is_vram_admit)
    tl.store(slot_last_used_ptr + safe_dst_s, ts_vec, mask=is_vram_admit)
    tl.store(vram_w13_gscale_ptr + safe_dst_s, g13, mask=is_vram_admit)
    tl.store(vram_w2_gscale_ptr + safe_dst_s, g2, mask=is_vram_admit)

    if ALLOW_OVERFLOW:
        is_bounce = is_miss & (miss_rank >= n_eligible)
        dst_b = miss_rank - n_eligible
        safe_dst_b = tl.where(is_bounce, dst_b, 0)
        n_bounce = tl.maximum(n_miss - n_eligible, 0)

        if n_bounce > 0:
            b_map_val = tl.where(is_bounce, dst_b, -1).to(tl.int32)
            tl.store(bounce_expert_map_ptr + e_idx, b_map_val, mask=e_valid)

            tl.store(
                bounce_slot_to_expert_ptr + safe_dst_b,
                e_idx.to(tl.int32),
                mask=is_bounce,
            )
            b_idx = tl.arange(0, BLOCK_B)
            b_clear_mask = (b_idx >= n_bounce) & (b_idx < B_SLOTS)
            tl.store(
                bounce_slot_to_expert_ptr + b_idx,
                tl.full((BLOCK_B,), -1, dtype=tl.int32),
                mask=b_clear_mask,
            )

            tl.store(bounce_w13_gscale_ptr + safe_dst_b, g13, mask=is_bounce)
            tl.store(bounce_w2_gscale_ptr + safe_dst_b, g2, mask=is_bounce)
            tl.store(bounce_has_work_ptr, tl.full((), 1, dtype=tl.int32))
        else:
            prev_b = tl.load(bounce_has_work_ptr).to(tl.int32)
            if prev_b != 0:
                tl.store(
                    bounce_expert_map_ptr + e_idx,
                    tl.full((BLOCK_E,), -1, dtype=tl.int32),
                    mask=e_valid,
                )
                b_idx = tl.arange(0, BLOCK_B)
                tl.store(
                    bounce_slot_to_expert_ptr + b_idx,
                    tl.full((BLOCK_B,), -1, dtype=tl.int32),
                    mask=b_idx < B_SLOTS,
                )
                tl.store(bounce_has_work_ptr, tl.full((), 0, dtype=tl.int32))

        out_slot = tl.where(is_bounce, dst_b, dst_s).to(tl.int32)
        out_is_bnc = tl.where(is_bounce, 1, 0).to(tl.uint8)
        tl.store(miss_expert_ids_ptr + safe_rank, e_idx.to(tl.int32), mask=is_miss)
        tl.store(miss_slot_ids_ptr + safe_rank, out_slot, mask=is_miss)
        tl.store(miss_is_bounce_ptr + safe_rank, out_is_bnc, mask=is_miss)
        tl.store(miss_count_ptr, n_miss)
    else:
        n_admit = tl.minimum(n_miss, n_eligible)
        tl.store(
            miss_expert_ids_ptr + safe_vram_rank,
            e_idx.to(tl.int32),
            mask=is_vram_admit,
        )
        tl.store(miss_slot_ids_ptr + safe_vram_rank, dst_s, mask=is_vram_admit)
        tl.store(miss_count_ptr, n_admit)


@triton.jit(do_not_specialize=["num_routes"])
def lru_prefill_split_kernel(
    topk_ids_ptr,
    expert_to_slot_ptr,
    slot_to_expert_ptr,
    slot_last_used_ptr,
    step_counter_ptr,
    active_slots_ptr,
    all_w13_gscale_ptr,
    all_w2_gscale_ptr,
    vram_w13_gscale_ptr,
    vram_w2_gscale_ptr,
    miss_expert_ids_ptr,
    miss_slot_ids_ptr,
    miss_count_ptr,
    miss_is_bounce_ptr,
    bounce_expert_map_ptr,
    bounce_slot_to_expert_ptr,
    bounce_w13_gscale_ptr,
    bounce_w2_gscale_ptr,
    bounce_has_work_ptr,
    num_routes,
    E_GLOBAL: tl.constexpr,
    E_MAX: tl.constexpr,
    B_SLOTS: tl.constexpr,
    BLOCK_E: tl.constexpr,
    BLOCK_B: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Zero-thrash elastic 2-pass prefill splitter.

    Fast-exits immediately (~2 us) when all ``E_GLOBAL`` experts are already
    resident in VRAM. Otherwise populates empty ``-1`` active VRAM slots
    (``[0, active_slots[0])``) on cold boot or after grow without evicting or
    touching any populated hot decode slot, and routes all remaining active
    misses (``<= E_GLOBAL - active_slots[0] <= B_SLOTS``) into the shared
    bounce buffer.
    """
    e_idx = tl.arange(0, BLOCK_E)
    e_valid = e_idx < E_GLOBAL
    b_idx = tl.arange(0, BLOCK_B)
    b_valid = b_idx < B_SLOTS

    # Full-residency fast path: prefill split never updates LRU timestamps, so if
    # every global expert is already mapped in VRAM (e.g. active_slots == E_GLOBAL
    # after boot seed or full warm-up), n_miss is guaranteed to be 0 without
    # scanning topk_ids.
    cur_slot = tl.load(expert_to_slot_ptr + e_idx, mask=e_valid, other=-1).to(tl.int32)
    n_unmapped = tl.sum((e_valid & (cur_slot < 0)).to(tl.int32), axis=0)
    if n_unmapped == 0:
        tl.store(miss_count_ptr, tl.full((), 0, dtype=tl.int32))
        prev_b = tl.load(bounce_has_work_ptr).to(tl.int32)
        if prev_b != 0:
            tl.store(
                bounce_expert_map_ptr + e_idx,
                tl.full((BLOCK_E,), -1, dtype=tl.int32),
                mask=e_valid,
            )
            tl.store(
                bounce_slot_to_expert_ptr + b_idx,
                tl.full((BLOCK_B,), -1, dtype=tl.int32),
                mask=b_valid,
            )
            tl.store(bounce_has_work_ptr, tl.full((), 0, dtype=tl.int32))
        return

    e_active = tl.load(active_slots_ptr).to(tl.int32)
    e_active = tl.minimum(tl.maximum(e_active, 0), E_MAX)

    # Step 1: Build active expert presence vector from topk_ids[0..num_routes-1].
    counts = tl.zeros((BLOCK_E,), dtype=tl.int32)
    for r0 in range(0, num_routes, BLOCK_R):
        r_offs = r0 + tl.arange(0, BLOCK_R)
        r_mask = r_offs < num_routes
        gid64 = tl.load(topk_ids_ptr + r_offs, mask=r_mask, other=-1).to(tl.int64)
        is_valid = r_mask & (gid64 >= 0) & (gid64 < E_GLOBAL)
        safe_gid = tl.where(is_valid, gid64, 0).to(tl.int32)
        counts += tl.histogram(safe_gid, BLOCK_E, mask=is_valid)

    active = e_valid & (counts > 0)

    # Step 2: Identify active missing experts not currently resident in VRAM.
    is_miss = active & (cur_slot < 0)
    n_miss = tl.sum(is_miss.to(tl.int32), axis=0)
    tl.store(miss_count_ptr, n_miss)

    if n_miss == 0:
        prev_b = tl.load(bounce_has_work_ptr).to(tl.int32)
        if prev_b != 0:
            tl.store(
                bounce_expert_map_ptr + e_idx,
                tl.full((BLOCK_E,), -1, dtype=tl.int32),
                mask=e_valid,
            )
            tl.store(
                bounce_slot_to_expert_ptr + b_idx,
                tl.full((BLOCK_B,), -1, dtype=tl.int32),
                mask=b_valid,
            )
            tl.store(bounce_has_work_ptr, tl.full((), 0, dtype=tl.int32))
        return

    miss_rank = tl.cumsum(is_miss.to(tl.int32), axis=0) - 1
    safe_rank = tl.where(is_miss, miss_rank, 0)
    g13 = tl.load(all_w13_gscale_ptr + e_idx, mask=is_miss, other=0.0)
    g2 = tl.load(all_w2_gscale_ptr + e_idx, mask=is_miss, other=0.0)

    # Step 3: Check for empty (-1) active VRAM slots (present on cold boot or post-grow).
    s_idx = tl.arange(0, BLOCK_E)
    s_valid = s_idx < e_active
    slot_owner = tl.load(slot_to_expert_ptr + s_idx, mask=s_valid, other=0).to(tl.int32)
    is_empty = s_valid & (slot_owner < 0)
    n_empty = tl.sum(is_empty.to(tl.int32), axis=0)

    if n_empty == 0:
        # Steady-state fast path: 100% read-only on the LRU cache!
        # Every miss maps densely to bounce slot b = miss_rank < B_SLOTS.
        b_map_val = tl.where(is_miss, miss_rank, -1).to(tl.int32)
        tl.store(bounce_expert_map_ptr + e_idx, b_map_val, mask=e_valid)

        tl.store(
            bounce_slot_to_expert_ptr + safe_rank,
            e_idx.to(tl.int32),
            mask=is_miss,
        )
        tl.store(
            bounce_slot_to_expert_ptr + b_idx,
            tl.full((BLOCK_B,), -1, dtype=tl.int32),
            mask=b_valid & (b_idx >= n_miss),
        )
        tl.store(bounce_w13_gscale_ptr + safe_rank, g13, mask=is_miss)
        tl.store(bounce_w2_gscale_ptr + safe_rank, g2, mask=is_miss)
        tl.store(bounce_has_work_ptr, tl.full((), 1, dtype=tl.int32))

        tl.store(miss_expert_ids_ptr + safe_rank, e_idx.to(tl.int32), mask=is_miss)
        tl.store(miss_slot_ids_ptr + safe_rank, miss_rank, mask=is_miss)
        tl.store(
            miss_is_bounce_ptr + safe_rank,
            tl.full((BLOCK_E,), 1, dtype=tl.uint8),
            mask=is_miss,
        )
        return

    # Cold-boot / post-grow path: fill empty (-1) active VRAM slots first (never
    # evict occupied slots), then route remaining misses (<= E_GLOBAL - e_active
    # <= B_SLOTS) to bounce.
    e_active_vec = tl.zeros((BLOCK_E,), dtype=tl.int32) + e_active
    empty_keys = tl.where(is_empty, s_idx.to(tl.int32), e_active_vec)
    sorted_empty_slots = tl.sort(empty_keys, descending=False)

    is_fill = is_miss & (miss_rank < n_empty)
    is_bounce = is_miss & (miss_rank >= n_empty)
    n_bounce = tl.maximum(n_miss - n_empty, 0)

    safe_fill_rank = tl.where(is_fill, miss_rank, 0)
    dst_s = tl.gather(sorted_empty_slots, safe_fill_rank, axis=0)
    safe_dst_s = tl.where(is_fill, dst_s, 0)

    dst_b = miss_rank - n_empty
    safe_dst_b = tl.where(is_bounce, dst_b, 0)

    # Keep step_counter >= 1 so cold-boot timestamp 1 never exceeds step_counter.
    cur_step = tl.load(step_counter_ptr).to(tl.int64)
    one_i64_scalar = tl.full((), 1, dtype=tl.int64)
    tl.store(step_counter_ptr, tl.where(cur_step < 1, one_i64_scalar, cur_step))

    # Populate empty VRAM slots (slot_owner == -1 -> zero evictions).
    tl.store(expert_to_slot_ptr + e_idx, dst_s, mask=is_fill)
    tl.store(slot_to_expert_ptr + safe_dst_s, e_idx.to(tl.int32), mask=is_fill)
    tl.store(
        slot_last_used_ptr + safe_dst_s,
        tl.full((BLOCK_E,), 1, dtype=tl.int64),
        mask=is_fill,
    )
    tl.store(vram_w13_gscale_ptr + safe_dst_s, g13, mask=is_fill)
    tl.store(vram_w2_gscale_ptr + safe_dst_s, g2, mask=is_fill)

    # Populate bounce buffer mappings for overflow misses, or clear stale bounce maps.
    if n_bounce > 0:
        b_map_val = tl.where(is_bounce, dst_b, -1).to(tl.int32)
        tl.store(bounce_expert_map_ptr + e_idx, b_map_val, mask=e_valid)

        tl.store(
            bounce_slot_to_expert_ptr + safe_dst_b,
            e_idx.to(tl.int32),
            mask=is_bounce,
        )
        tl.store(
            bounce_slot_to_expert_ptr + b_idx,
            tl.full((BLOCK_B,), -1, dtype=tl.int32),
            mask=b_valid & (b_idx >= n_bounce),
        )
        tl.store(bounce_w13_gscale_ptr + safe_dst_b, g13, mask=is_bounce)
        tl.store(bounce_w2_gscale_ptr + safe_dst_b, g2, mask=is_bounce)
        tl.store(bounce_has_work_ptr, tl.full((), 1, dtype=tl.int32))
    else:
        prev_b = tl.load(bounce_has_work_ptr).to(tl.int32)
        if prev_b != 0:
            tl.store(
                bounce_expert_map_ptr + e_idx,
                tl.full((BLOCK_E,), -1, dtype=tl.int32),
                mask=e_valid,
            )
            tl.store(
                bounce_slot_to_expert_ptr + b_idx,
                tl.full((BLOCK_B,), -1, dtype=tl.int32),
                mask=b_valid,
            )
            tl.store(bounce_has_work_ptr, tl.full((), 0, dtype=tl.int32))

    out_slot = tl.where(is_bounce, dst_b, dst_s).to(tl.int32)
    out_is_bnc = tl.where(is_bounce, 1, 0).to(tl.uint8)
    tl.store(miss_expert_ids_ptr + safe_rank, e_idx.to(tl.int32), mask=is_miss)
    tl.store(miss_slot_ids_ptr + safe_rank, out_slot, mask=is_miss)
    tl.store(miss_is_bounce_ptr + safe_rank, out_is_bnc, mask=is_miss)


@triton.jit(do_not_specialize=["new_active_slots"])
def lru_shrink_invalidate_kernel(
    expert_to_slot_ptr,
    slot_to_expert_ptr,
    slot_last_used_ptr,
    active_slots_ptr,
    new_active_slots,
    E_GLOBAL: tl.constexpr,
    E_MAX: tl.constexpr,
    BLOCK_E: tl.constexpr,
):
    """Single-CTA invalidator for shrinking active VRAM slots to ``new_active_slots``.

    Invalidates every slot ``s in [new_active_slots, E_MAX)`` so no entry in
    ``expert_to_slot`` points to ``>= new_active_slots`` and every upper
    ``slot_to_expert[s]`` is ``-1`` (``slot_last_used[s] = 0``), then publishes
    ``active_slots_ptr[0] = new_active_slots``.
    """
    new_active = tl.minimum(
        tl.maximum((tl.zeros((), dtype=tl.int32) + new_active_slots).to(tl.int32), 0),
        E_MAX,
    )
    new_active_vec = tl.zeros((BLOCK_E,), dtype=tl.int32) + new_active
    s_idx = tl.arange(0, BLOCK_E)
    in_evict_band = (s_idx >= new_active_vec) & (s_idx < E_MAX)

    old_e = tl.load(slot_to_expert_ptr + s_idx, mask=in_evict_band, other=-1).to(
        tl.int32
    )
    has_old = in_evict_band & (old_e >= 0) & (old_e < E_GLOBAL)
    safe_old_e = tl.where(has_old, old_e, 0)
    mapped_s = tl.load(expert_to_slot_ptr + safe_old_e, mask=has_old, other=-1).to(
        tl.int32
    )
    clear_e2s = has_old & (mapped_s == s_idx.to(tl.int32))

    tl.store(
        expert_to_slot_ptr + safe_old_e,
        tl.full((BLOCK_E,), -1, dtype=tl.int32),
        mask=clear_e2s,
    )
    tl.store(
        slot_to_expert_ptr + s_idx,
        tl.full((BLOCK_E,), -1, dtype=tl.int32),
        mask=in_evict_band,
    )
    tl.store(
        slot_last_used_ptr + s_idx,
        tl.zeros((BLOCK_E,), dtype=tl.int64),
        mask=in_evict_band,
    )
    tl.store(active_slots_ptr, new_active)


@triton.jit
def lru_gather_kernel(
    miss_expert_ids_ptr,
    miss_slot_ids_ptr,
    miss_count_ptr,
    miss_is_bounce_ptr,
    host_w13_ptr,
    host_w2_ptr,
    vram_w13_ptr,
    vram_w2_ptr,
    bounce_w13_ptr,
    bounce_w2_ptr,
    W13_WORDS: tl.constexpr,
    W2_WORDS: tl.constexpr,
    BLOCK_WORDS: tl.constexpr,
    NUM_CTAS: tl.constexpr,
    ALLOW_BOUNCE: tl.constexpr,
    EXACT_TILES: tl.constexpr,
):
    """Fixed-grid persistent coalesced 128-bit gather from MappedHost -> VRAM.

    Exits immediately (~1.5 us) when ``miss_count[0] == 0``. Uses
    ``eviction_policy="evict_first"`` on streaming PCIe loads from MappedHost so
    host reads do not pollute GPU L1/L2 while writes land warm in VRAM/L2.
    """
    n = tl.load(miss_count_ptr).to(tl.int32)
    if n <= 0:
        return

    W13_TILES: tl.constexpr = (W13_WORDS + BLOCK_WORDS - 1) // BLOCK_WORDS
    W2_TILES: tl.constexpr = (W2_WORDS + BLOCK_WORDS - 1) // BLOCK_WORDS
    TILES_PER_EXPERT: tl.constexpr = W13_TILES + W2_TILES

    total_tiles = n * TILES_PER_EXPERT
    offs = tl.max_contiguous(tl.multiple_of(tl.arange(0, BLOCK_WORDS), 4), BLOCK_WORDS)

    tile = tl.program_id(0)
    while tile < total_tiles:
        idx = tile // TILES_PER_EXPERT
        local_tile = tile - idx * TILES_PER_EXPERT
        src_e = tl.load(miss_expert_ids_ptr + idx).to(tl.int64)
        dst_s = tl.load(miss_slot_ids_ptr + idx).to(tl.int64)

        if local_tile < W13_TILES:
            base = (local_tile * BLOCK_WORDS).to(tl.int64)
            src_ptr = (host_w13_ptr + src_e * W13_WORDS + base) + offs
            if EXACT_TILES:
                vals = tl.load(src_ptr, eviction_policy="evict_first")
                if ALLOW_BOUNCE:
                    to_bounce = tl.load(miss_is_bounce_ptr + idx).to(tl.int32) != 0
                    if to_bounce:
                        tl.store(
                            (bounce_w13_ptr + dst_s * W13_WORDS + base) + offs, vals
                        )
                    else:
                        tl.store((vram_w13_ptr + dst_s * W13_WORDS + base) + offs, vals)
                else:
                    tl.store((vram_w13_ptr + dst_s * W13_WORDS + base) + offs, vals)
            else:
                mask = (base + offs) < W13_WORDS
                vals = tl.load(
                    src_ptr, mask=mask, other=0, eviction_policy="evict_first"
                )
                if ALLOW_BOUNCE:
                    to_bounce = tl.load(miss_is_bounce_ptr + idx).to(tl.int32) != 0
                    if to_bounce:
                        tl.store(
                            (bounce_w13_ptr + dst_s * W13_WORDS + base) + offs,
                            vals,
                            mask=mask,
                        )
                    else:
                        tl.store(
                            (vram_w13_ptr + dst_s * W13_WORDS + base) + offs,
                            vals,
                            mask=mask,
                        )
                else:
                    tl.store(
                        (vram_w13_ptr + dst_s * W13_WORDS + base) + offs,
                        vals,
                        mask=mask,
                    )
        else:
            base = ((local_tile - W13_TILES) * BLOCK_WORDS).to(tl.int64)
            src_ptr = (host_w2_ptr + src_e * W2_WORDS + base) + offs
            if EXACT_TILES:
                vals = tl.load(src_ptr, eviction_policy="evict_first")
                if ALLOW_BOUNCE:
                    to_bounce = tl.load(miss_is_bounce_ptr + idx).to(tl.int32) != 0
                    if to_bounce:
                        tl.store((bounce_w2_ptr + dst_s * W2_WORDS + base) + offs, vals)
                    else:
                        tl.store((vram_w2_ptr + dst_s * W2_WORDS + base) + offs, vals)
                else:
                    tl.store((vram_w2_ptr + dst_s * W2_WORDS + base) + offs, vals)
            else:
                mask = (base + offs) < W2_WORDS
                vals = tl.load(
                    src_ptr, mask=mask, other=0, eviction_policy="evict_first"
                )
                if ALLOW_BOUNCE:
                    to_bounce = tl.load(miss_is_bounce_ptr + idx).to(tl.int32) != 0
                    if to_bounce:
                        tl.store(
                            (bounce_w2_ptr + dst_s * W2_WORDS + base) + offs,
                            vals,
                            mask=mask,
                        )
                    else:
                        tl.store(
                            (vram_w2_ptr + dst_s * W2_WORDS + base) + offs,
                            vals,
                            mask=mask,
                        )
                else:
                    tl.store(
                        (vram_w2_ptr + dst_s * W2_WORDS + base) + offs,
                        vals,
                        mask=mask,
                    )

        tile += NUM_CTAS


_STATIC_ACTIVE_SLOTS_CACHE: dict[tuple[torch.device, int], torch.Tensor] = {}
_LEGACY_BOUNCE_HAS_WORK_CACHE: dict[torch.device, torch.Tensor] = {}


def _as_i64_view(tensor: torch.Tensor, name: str) -> torch.Tensor:
    if tensor.dtype not in (torch.int64, torch.uint64):
        raise TypeError(f"{name} must be int64 or uint64, got {tensor.dtype}")
    if not tensor.is_contiguous():
        raise ValueError(f"{name} must be contiguous")
    return tensor if tensor.dtype == torch.int64 else tensor.view(torch.int64)


def _resolve_active_slots_tensor(
    active_slots: torch.Tensor | None,
    *,
    e_max: int,
    device: torch.device,
) -> torch.Tensor:
    if active_slots is not None:
        if (
            active_slots.dtype != torch.int32
            or active_slots.device != device
            or not active_slots.is_contiguous()
            or active_slots.numel() < 1
        ):
            raise ValueError(
                f"active_slots must be a contiguous int32[1] tensor on {device}, "
                f"got shape={tuple(active_slots.shape)}, dtype={active_slots.dtype}, "
                f"device={active_slots.device}"
            )
        return active_slots
    key = (device, int(e_max))
    cached = _STATIC_ACTIVE_SLOTS_CACHE.get(key)
    if cached is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "active_slots tensor must be explicitly supplied during CUDA graph capture"
            )
        cached = torch.full((1,), int(e_max), dtype=torch.int32, device=device)
        _STATIC_ACTIVE_SLOTS_CACHE[key] = cached
    return cached


def _resolve_bounce_has_work_tensor(
    bounce_has_work: torch.Tensor | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    if bounce_has_work is not None:
        if (
            bounce_has_work.dtype != torch.int32
            or bounce_has_work.device != device
            or not bounce_has_work.is_contiguous()
            or bounce_has_work.numel() < 1
        ):
            raise ValueError(
                f"bounce_has_work must be a contiguous int32[1] tensor on {device}, "
                f"got shape={tuple(bounce_has_work.shape)}, dtype={bounce_has_work.dtype}, "
                f"device={bounce_has_work.device}"
            )
        return bounce_has_work
    cached = _LEGACY_BOUNCE_HAS_WORK_CACHE.get(device)
    if cached is None:
        if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "bounce_has_work tensor must be explicitly supplied during CUDA graph capture"
            )
        cached = torch.ones((1,), dtype=torch.int32, device=device)
        _LEGACY_BOUNCE_HAS_WORK_CACHE[device] = cached
    return cached


def launch_lru_admit(
    topk_ids: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_last_used: torch.Tensor,
    step_counter: torch.Tensor,
    all_w13_gscale: torch.Tensor,
    all_w2_gscale: torch.Tensor,
    vram_w13_gscale: torch.Tensor,
    vram_w2_gscale: torch.Tensor,
    miss_expert_ids: torch.Tensor,
    miss_slot_ids: torch.Tensor,
    miss_count: torch.Tensor,
    *,
    active_slots: torch.Tensor | None = None,
    allow_overflow: bool = False,
    miss_is_bounce: torch.Tensor | None = None,
    bounce_expert_map: torch.Tensor | None = None,
    bounce_slot_to_expert: torch.Tensor | None = None,
    bounce_w13_gscale: torch.Tensor | None = None,
    bounce_w2_gscale: torch.Tensor | None = None,
    bounce_has_work: torch.Tensor | None = None,
) -> None:
    """Launch ``lru_admit_kernel`` with fixed ``grid=(1, 1, 1), block=(256, 1, 1)``."""
    e_global = int(expert_to_slot.numel())
    e_max = int(slot_to_expert.numel())
    if e_max <= 0 or e_max > e_global:
        raise ValueError(
            f"Invalid LRU cache sizing: e_max={e_max}, e_global={e_global}"
        )
    device = slot_to_expert.device
    active_slots_t = _resolve_active_slots_tensor(
        active_slots, e_max=e_max, device=device
    )
    if allow_overflow:
        if (
            miss_is_bounce is None
            or bounce_expert_map is None
            or bounce_slot_to_expert is None
            or bounce_w13_gscale is None
            or bounce_w2_gscale is None
        ):
            raise ValueError("allow_overflow=True requires all bounce buffers")
        b_slots = int(bounce_slot_to_expert.numel())
        if b_slots <= 0 or b_slots < e_global - e_max:
            raise ValueError(
                f"bounce_slot_to_expert ({b_slots}) must be >= max(1, e_global - e_max={e_global - e_max})"
            )
        b_is_bounce = miss_is_bounce
        b_emap = bounce_expert_map
        b_s2e = bounce_slot_to_expert
        b_g13 = bounce_w13_gscale
        b_g2 = bounce_w2_gscale
        b_has_work = _resolve_bounce_has_work_tensor(bounce_has_work, device=device)
    else:
        b_slots = max(e_global - e_max, 1)
        b_is_bounce = miss_count.view(torch.uint8)
        b_emap = miss_count
        b_s2e = miss_count
        b_g13 = vram_w13_gscale
        b_g2 = vram_w2_gscale
        b_has_work = miss_count

    if not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous")
    num_routes = int(topk_ids.numel())
    block_e = _next_power_of_2(max(e_global, 16))
    block_b = _next_power_of_2(max(b_slots, 16))
    block_r = 1024 if num_routes >= 1024 else 256
    slot_shift = block_e.bit_length() - 1
    slot_mask = block_e - 1

    launch_triton(
        lru_admit_kernel,
        (1,),
        topk_ids.view(-1),
        expert_to_slot,
        slot_to_expert,
        _as_i64_view(slot_last_used, "slot_last_used"),
        _as_i64_view(step_counter, "step_counter"),
        active_slots_t,
        all_w13_gscale,
        all_w2_gscale,
        vram_w13_gscale,
        vram_w2_gscale,
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        b_is_bounce,
        b_emap,
        b_s2e,
        b_g13,
        b_g2,
        b_has_work,
        num_routes,
        E_GLOBAL=e_global,
        E_MAX=e_max,
        B_SLOTS=b_slots,
        BLOCK_E=block_e,
        BLOCK_B=block_b,
        BLOCK_R=block_r,
        SLOT_SHIFT=slot_shift,
        SLOT_MASK=slot_mask,
        ALLOW_OVERFLOW=bool(allow_overflow),
        num_warps=_ADMIT_WARPS,
    )


def launch_lru_prefill_split(
    topk_ids: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_last_used: torch.Tensor,
    step_counter: torch.Tensor,
    all_w13_gscale: torch.Tensor,
    all_w2_gscale: torch.Tensor,
    vram_w13_gscale: torch.Tensor,
    vram_w2_gscale: torch.Tensor,
    miss_expert_ids: torch.Tensor,
    miss_slot_ids: torch.Tensor,
    miss_count: torch.Tensor,
    miss_is_bounce: torch.Tensor,
    bounce_expert_map: torch.Tensor,
    bounce_slot_to_expert: torch.Tensor,
    bounce_w13_gscale: torch.Tensor,
    bounce_w2_gscale: torch.Tensor,
    *,
    active_slots: torch.Tensor | None = None,
    bounce_has_work: torch.Tensor | None = None,
) -> None:
    """Launch ``lru_prefill_split_kernel`` with fixed ``grid=(1, 1, 1), block=(256, 1, 1)``."""
    e_global = int(expert_to_slot.numel())
    e_max = int(slot_to_expert.numel())
    b_slots = int(bounce_slot_to_expert.numel())
    if e_max <= 0 or e_max > e_global:
        raise ValueError(
            f"Invalid LRU cache sizing: e_max={e_max}, e_global={e_global}"
        )
    if b_slots <= 0 or b_slots < e_global - e_max:
        raise ValueError(
            f"bounce_slot_to_expert ({b_slots}) must be >= max(1, e_global - e_max={e_global - e_max})"
        )

    if not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous")
    device = slot_to_expert.device
    active_slots_t = _resolve_active_slots_tensor(
        active_slots, e_max=e_max, device=device
    )
    b_has_work = _resolve_bounce_has_work_tensor(bounce_has_work, device=device)

    num_routes = int(topk_ids.numel())
    block_e = _next_power_of_2(max(e_global, 16))
    block_b = _next_power_of_2(max(b_slots, 16))
    block_r = 1024 if num_routes >= 1024 else 256

    launch_triton(
        lru_prefill_split_kernel,
        (1,),
        topk_ids.view(-1),
        expert_to_slot,
        slot_to_expert,
        _as_i64_view(slot_last_used, "slot_last_used"),
        _as_i64_view(step_counter, "step_counter"),
        active_slots_t,
        all_w13_gscale,
        all_w2_gscale,
        vram_w13_gscale,
        vram_w2_gscale,
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        miss_is_bounce,
        bounce_expert_map,
        bounce_slot_to_expert,
        bounce_w13_gscale,
        bounce_w2_gscale,
        b_has_work,
        num_routes,
        E_GLOBAL=e_global,
        E_MAX=e_max,
        B_SLOTS=b_slots,
        BLOCK_E=block_e,
        BLOCK_B=block_b,
        BLOCK_R=block_r,
        num_warps=_ADMIT_WARPS,
    )


def launch_lru_shrink_invalidate(
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_last_used: torch.Tensor,
    active_slots: torch.Tensor,
    new_active_slots: int,
) -> None:
    """Launch 1-CTA ``lru_shrink_invalidate_kernel`` for slots ``[new_active_slots, E_max)``."""
    e_global = int(expert_to_slot.numel())
    e_max = int(slot_to_expert.numel())
    new_active = int(new_active_slots)
    if e_max <= 0 or e_max > e_global:
        raise ValueError(
            f"Invalid LRU cache sizing: e_max={e_max}, e_global={e_global}"
        )
    if new_active < 0 or new_active > e_max:
        raise ValueError(
            f"new_active_slots ({new_active}) must be in [0, e_max={e_max}]"
        )
    device = slot_to_expert.device
    active_slots_t = _resolve_active_slots_tensor(
        active_slots, e_max=e_max, device=device
    )
    block_e = _next_power_of_2(max(e_global, 16))
    launch_triton(
        lru_shrink_invalidate_kernel,
        (1,),
        expert_to_slot,
        slot_to_expert,
        _as_i64_view(slot_last_used, "slot_last_used"),
        active_slots_t,
        new_active,
        E_GLOBAL=e_global,
        E_MAX=e_max,
        BLOCK_E=block_e,
        num_warps=_ADMIT_WARPS,
    )


def launch_lru_gather(
    miss_expert_ids: torch.Tensor,
    miss_slot_ids: torch.Tensor,
    miss_count: torch.Tensor,
    host_w13: torch.Tensor,
    host_w2: torch.Tensor,
    vram_w13: torch.Tensor,
    vram_w2: torch.Tensor,
    *,
    allow_bounce: bool = False,
    miss_is_bounce: torch.Tensor | None = None,
    bounce_w13: torch.Tensor | None = None,
    bounce_w2: torch.Tensor | None = None,
    gather_ctas: int = DEFAULT_GATHER_CTAS,
) -> None:
    """Launch ``lru_gather_kernel`` with fixed ``grid=(gather_ctas, 1, 1), block=(256, 1, 1)``."""
    if host_w13.dtype != torch.int32 or vram_w13.dtype != torch.int32:
        raise TypeError("host_w13 and vram_w13 must be contiguous int32 tensors")
    if host_w2.dtype != torch.int32 or vram_w2.dtype != torch.int32:
        raise TypeError("host_w2 and vram_w2 must be contiguous int32 tensors")
    if tuple(host_w13.shape[1:]) != tuple(vram_w13.shape[1:]):
        raise ValueError("host_w13 and vram_w13 per-expert shapes disagree")
    if tuple(host_w2.shape[1:]) != tuple(vram_w2.shape[1:]):
        raise ValueError("host_w2 and vram_w2 per-expert shapes disagree")

    if allow_bounce:
        if miss_is_bounce is None or bounce_w13 is None or bounce_w2 is None:
            raise ValueError(
                "allow_bounce=True requires miss_is_bounce, bounce_w13, and bounce_w2"
            )
        b_is_bounce = miss_is_bounce
        b_w13 = bounce_w13
        b_w2 = bounce_w2
    else:
        b_is_bounce = miss_count.view(torch.uint8)
        b_w13 = vram_w13
        b_w2 = vram_w2

    w13_words = int(vram_w13[0].numel())
    w2_words = int(vram_w2[0].numel())
    block_words, exact_tiles = _choose_gather_block_words(w13_words, w2_words)

    launch_triton(
        lru_gather_kernel,
        (int(gather_ctas),),
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        b_is_bounce,
        host_w13,
        host_w2,
        vram_w13,
        vram_w2,
        b_w13,
        b_w2,
        W13_WORDS=w13_words,
        W2_WORDS=w2_words,
        BLOCK_WORDS=block_words,
        NUM_CTAS=int(gather_ctas),
        ALLOW_BOUNCE=bool(allow_bounce),
        EXACT_TILES=bool(exact_tiles),
        num_warps=_GATHER_WARPS,
    )


@torch.library.custom_op(
    "b12x::w4a16_lru_admit_and_gather",
    mutates_args=(
        "vram_w13",
        "vram_w2",
        "vram_w13_gscale",
        "vram_w2_gscale",
        "expert_to_slot",
        "slot_to_expert",
        "slot_last_used",
        "step_counter",
        "miss_expert_ids",
        "miss_slot_ids",
        "miss_count",
        "miss_is_bounce",
        "bounce_w13",
        "bounce_w2",
        "bounce_w13_gscale",
        "bounce_w2_gscale",
        "bounce_expert_map",
        "bounce_slot_to_expert",
        "bounce_has_work",
    ),
)
def w4a16_lru_admit_and_gather(
    topk_ids: torch.Tensor,
    host_w13: torch.Tensor,
    host_w2: torch.Tensor,
    all_w13_gscale: torch.Tensor,
    all_w2_gscale: torch.Tensor,
    vram_w13: torch.Tensor,
    vram_w2: torch.Tensor,
    vram_w13_gscale: torch.Tensor,
    vram_w2_gscale: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_last_used: torch.Tensor,
    step_counter: torch.Tensor,
    active_slots: torch.Tensor,
    miss_expert_ids: torch.Tensor,
    miss_slot_ids: torch.Tensor,
    miss_count: torch.Tensor,
    miss_is_bounce: torch.Tensor | None,
    bounce_w13: torch.Tensor | None,
    bounce_w2: torch.Tensor | None,
    bounce_w13_gscale: torch.Tensor | None,
    bounce_w2_gscale: torch.Tensor | None,
    bounce_expert_map: torch.Tensor | None,
    bounce_slot_to_expert: torch.Tensor | None,
    bounce_has_work: torch.Tensor | None,
    allow_overflow: bool,
    gather_ctas: int,
) -> None:
    launch_lru_admit(
        topk_ids,
        expert_to_slot,
        slot_to_expert,
        slot_last_used,
        step_counter,
        all_w13_gscale,
        all_w2_gscale,
        vram_w13_gscale,
        vram_w2_gscale,
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        active_slots=active_slots,
        allow_overflow=allow_overflow,
        miss_is_bounce=miss_is_bounce,
        bounce_expert_map=bounce_expert_map,
        bounce_slot_to_expert=bounce_slot_to_expert,
        bounce_w13_gscale=bounce_w13_gscale,
        bounce_w2_gscale=bounce_w2_gscale,
        bounce_has_work=bounce_has_work,
    )
    launch_lru_gather(
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        host_w13,
        host_w2,
        vram_w13,
        vram_w2,
        allow_bounce=allow_overflow,
        miss_is_bounce=miss_is_bounce,
        bounce_w13=bounce_w13,
        bounce_w2=bounce_w2,
        gather_ctas=gather_ctas,
    )


@w4a16_lru_admit_and_gather.register_fake
def _w4a16_lru_admit_and_gather_fake(
    topk_ids,
    host_w13,
    host_w2,
    all_w13_gscale,
    all_w2_gscale,
    vram_w13,
    vram_w2,
    vram_w13_gscale,
    vram_w2_gscale,
    expert_to_slot,
    slot_to_expert,
    slot_last_used,
    step_counter,
    active_slots,
    miss_expert_ids,
    miss_slot_ids,
    miss_count,
    miss_is_bounce,
    bounce_w13,
    bounce_w2,
    bounce_w13_gscale,
    bounce_w2_gscale,
    bounce_expert_map,
    bounce_slot_to_expert,
    bounce_has_work,
    allow_overflow,
    gather_ctas,
) -> None:
    pass


@torch.library.custom_op(
    "b12x::w4a16_lru_prefill_split_and_gather",
    mutates_args=(
        "vram_w13",
        "vram_w2",
        "vram_w13_gscale",
        "vram_w2_gscale",
        "expert_to_slot",
        "slot_to_expert",
        "slot_last_used",
        "step_counter",
        "miss_expert_ids",
        "miss_slot_ids",
        "miss_count",
        "miss_is_bounce",
        "bounce_w13",
        "bounce_w2",
        "bounce_w13_gscale",
        "bounce_w2_gscale",
        "bounce_expert_map",
        "bounce_slot_to_expert",
        "bounce_has_work",
    ),
)
def w4a16_lru_prefill_split_and_gather(
    topk_ids: torch.Tensor,
    host_w13: torch.Tensor,
    host_w2: torch.Tensor,
    all_w13_gscale: torch.Tensor,
    all_w2_gscale: torch.Tensor,
    vram_w13: torch.Tensor,
    vram_w2: torch.Tensor,
    vram_w13_gscale: torch.Tensor,
    vram_w2_gscale: torch.Tensor,
    expert_to_slot: torch.Tensor,
    slot_to_expert: torch.Tensor,
    slot_last_used: torch.Tensor,
    step_counter: torch.Tensor,
    active_slots: torch.Tensor,
    miss_expert_ids: torch.Tensor,
    miss_slot_ids: torch.Tensor,
    miss_count: torch.Tensor,
    miss_is_bounce: torch.Tensor,
    bounce_w13: torch.Tensor,
    bounce_w2: torch.Tensor,
    bounce_w13_gscale: torch.Tensor,
    bounce_w2_gscale: torch.Tensor,
    bounce_expert_map: torch.Tensor,
    bounce_slot_to_expert: torch.Tensor,
    bounce_has_work: torch.Tensor,
    gather_ctas: int,
) -> None:
    launch_lru_prefill_split(
        topk_ids,
        expert_to_slot,
        slot_to_expert,
        slot_last_used,
        step_counter,
        all_w13_gscale,
        all_w2_gscale,
        vram_w13_gscale,
        vram_w2_gscale,
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        miss_is_bounce,
        bounce_expert_map,
        bounce_slot_to_expert,
        bounce_w13_gscale,
        bounce_w2_gscale,
        active_slots=active_slots,
        bounce_has_work=bounce_has_work,
    )
    launch_lru_gather(
        miss_expert_ids,
        miss_slot_ids,
        miss_count,
        host_w13,
        host_w2,
        vram_w13,
        vram_w2,
        allow_bounce=True,
        miss_is_bounce=miss_is_bounce,
        bounce_w13=bounce_w13,
        bounce_w2=bounce_w2,
        gather_ctas=gather_ctas,
    )


@w4a16_lru_prefill_split_and_gather.register_fake
def _w4a16_lru_prefill_split_and_gather_fake(
    topk_ids,
    host_w13,
    host_w2,
    all_w13_gscale,
    all_w2_gscale,
    vram_w13,
    vram_w2,
    vram_w13_gscale,
    vram_w2_gscale,
    expert_to_slot,
    slot_to_expert,
    slot_last_used,
    step_counter,
    active_slots,
    miss_expert_ids,
    miss_slot_ids,
    miss_count,
    miss_is_bounce,
    bounce_w13,
    bounce_w2,
    bounce_w13_gscale,
    bounce_w2_gscale,
    bounce_expert_map,
    bounce_slot_to_expert,
    bounce_has_work,
    gather_ctas,
) -> None:
    pass


@dataclass
class GpuLruBounceWorkspace:
    """Shared disposable gather descriptors and overflow bounce buffers (1x across layers)."""

    miss_expert_ids: torch.Tensor
    miss_slot_ids: torch.Tensor
    miss_count: torch.Tensor
    miss_is_bounce: torch.Tensor
    bounce_w13: torch.Tensor
    bounce_w2: torch.Tensor
    bounce_w13_gscale: torch.Tensor
    bounce_w2_gscale: torch.Tensor
    bounce_expert_map: torch.Tensor
    bounce_slot_to_expert: torch.Tensor
    bounce_has_work: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.bounce_has_work is None:
            self.bounce_has_work = torch.zeros(
                (1,), dtype=torch.int32, device=self.miss_count.device
            )

    @property
    def num_experts(self) -> int:
        return int(self.bounce_expert_map.numel())

    @property
    def num_bounce_slots(self) -> int:
        return int(self.bounce_slot_to_expert.numel())

    @classmethod
    def allocate(
        cls,
        *,
        num_experts: int,
        num_bounce_slots: int,
        w13_expert_shape: tuple[int, ...],
        w2_expert_shape: tuple[int, ...],
        device: torch.device,
        allocate: Callable[..., torch.Tensor] | None = None,
    ) -> GpuLruBounceWorkspace:
        alloc = torch.empty if allocate is None else allocate
        num_experts = int(num_experts)
        num_bounce_slots = max(int(num_bounce_slots), 1)
        ws = cls(
            miss_expert_ids=alloc((num_experts,), dtype=torch.int32, device=device),
            miss_slot_ids=alloc((num_experts,), dtype=torch.int32, device=device),
            miss_count=alloc((1,), dtype=torch.int32, device=device),
            miss_is_bounce=alloc((num_experts,), dtype=torch.uint8, device=device),
            bounce_w13=alloc(
                (num_bounce_slots, *w13_expert_shape), dtype=torch.int32, device=device
            ),
            bounce_w2=alloc(
                (num_bounce_slots, *w2_expert_shape), dtype=torch.int32, device=device
            ),
            bounce_w13_gscale=alloc(
                (num_bounce_slots,), dtype=torch.float32, device=device
            ),
            bounce_w2_gscale=alloc(
                (num_bounce_slots,), dtype=torch.float32, device=device
            ),
            bounce_expert_map=alloc((num_experts,), dtype=torch.int32, device=device),
            bounce_slot_to_expert=alloc(
                (num_bounce_slots,), dtype=torch.int32, device=device
            ),
            bounce_has_work=alloc((1,), dtype=torch.int32, device=device),
        )
        ws.reset()
        return ws

    def reset(self) -> None:
        self.miss_count.zero_()
        self.bounce_expert_map.fill_(-1)
        self.bounce_slot_to_expert.fill_(-1)
        self.bounce_w13_gscale.zero_()
        self.bounce_w2_gscale.zero_()
        assert self.bounce_has_work is not None
        self.bounce_has_work.zero_()


@dataclass
class GpuLruExpertCacheState:
    """Per-layer persistent GPU-resident elastic LRU expert cache state + optional bounce workspace."""

    host_w13: torch.Tensor
    host_w2: torch.Tensor
    all_w13_gscale: torch.Tensor
    all_w2_gscale: torch.Tensor
    vram_w13: torch.Tensor
    vram_w2: torch.Tensor
    vram_w13_gscale: torch.Tensor
    vram_w2_gscale: torch.Tensor
    expert_to_slot: torch.Tensor
    slot_to_expert: torch.Tensor
    slot_last_used: torch.Tensor
    step_counter: torch.Tensor
    workspace: GpuLruBounceWorkspace | None = None
    active_slots: torch.Tensor | None = None
    min_active_slots: int | None = None

    def __post_init__(self) -> None:
        num_slots = int(self.slot_to_expert.numel())
        if self.active_slots is None:
            self.active_slots = torch.full(
                (1,), num_slots, dtype=torch.int32, device=self.vram_w13.device
            )
        if self.min_active_slots is None:
            self.min_active_slots = num_slots
        else:
            self.min_active_slots = int(self.min_active_slots)

    @property
    def num_experts(self) -> int:
        return int(self.expert_to_slot.numel())

    @property
    def num_slots(self) -> int:
        return int(self.slot_to_expert.numel())

    @property
    def num_bounce_slots(self) -> int:
        return 0 if self.workspace is None else self.workspace.num_bounce_slots

    @property
    def device(self) -> torch.device:
        return self.vram_w13.device

    @classmethod
    def allocate(
        cls,
        *,
        host_w13: torch.Tensor,
        host_w2: torch.Tensor,
        all_w13_gscale: torch.Tensor,
        all_w2_gscale: torch.Tensor,
        num_slots: int,
        min_active_slots: int | None = None,
        vram_w13: torch.Tensor | None = None,
        vram_w2: torch.Tensor | None = None,
        workspace: GpuLruBounceWorkspace | None = None,
        allocate_workspace: bool = True,
        allocate_weights: Callable[..., torch.Tensor] | None = None,
        allocate_meta: Callable[..., torch.Tensor] | None = None,
    ) -> GpuLruExpertCacheState:
        num_experts = int(host_w13.shape[0])
        num_slots = int(num_slots)
        if num_slots <= 0 or num_slots > num_experts:
            raise ValueError(
                f"num_slots ({num_slots}) must be in [1, num_experts={num_experts}]"
            )
        min_slots = num_slots if min_active_slots is None else int(min_active_slots)
        if min_slots <= 0 or min_slots > num_slots:
            raise ValueError(
                f"min_active_slots ({min_slots}) must be in [1, num_slots={num_slots}]"
            )
        device = all_w13_gscale.device
        alloc_w = torch.empty if allocate_weights is None else allocate_weights
        alloc_m = torch.empty if allocate_meta is None else allocate_meta

        w13_exp_shape = tuple(int(d) for d in host_w13.shape[1:])
        w2_exp_shape = tuple(int(d) for d in host_w2.shape[1:])
        expected_w13_shape = (num_slots, *w13_exp_shape)
        expected_w2_shape = (num_slots, *w2_exp_shape)

        if vram_w13 is not None:
            if (
                vram_w13.dtype != torch.int32
                or vram_w13.device != device
                or not vram_w13.is_contiguous()
                or tuple(vram_w13.shape) != expected_w13_shape
            ):
                raise ValueError(
                    f"Supplied vram_w13 must be contiguous int32{expected_w13_shape} on {device}, "
                    f"got {vram_w13.dtype}{tuple(vram_w13.shape)} on {vram_w13.device}"
                )
        else:
            vram_w13 = alloc_w(expected_w13_shape, dtype=torch.int32, device=device)

        if vram_w2 is not None:
            if (
                vram_w2.dtype != torch.int32
                or vram_w2.device != device
                or not vram_w2.is_contiguous()
                or tuple(vram_w2.shape) != expected_w2_shape
            ):
                raise ValueError(
                    f"Supplied vram_w2 must be contiguous int32{expected_w2_shape} on {device}, "
                    f"got {vram_w2.dtype}{tuple(vram_w2.shape)} on {vram_w2.device}"
                )
        else:
            vram_w2 = alloc_w(expected_w2_shape, dtype=torch.int32, device=device)

        if workspace is None and allocate_workspace:
            workspace = GpuLruBounceWorkspace.allocate(
                num_experts=num_experts,
                num_bounce_slots=max(num_experts - min_slots, 1),
                w13_expert_shape=w13_exp_shape,
                w2_expert_shape=w2_exp_shape,
                device=device,
            )

        state = cls(
            host_w13=host_w13,
            host_w2=host_w2,
            all_w13_gscale=all_w13_gscale,
            all_w2_gscale=all_w2_gscale,
            vram_w13=vram_w13,
            vram_w2=vram_w2,
            vram_w13_gscale=alloc_m((num_slots,), dtype=torch.float32, device=device),
            vram_w2_gscale=alloc_m((num_slots,), dtype=torch.float32, device=device),
            expert_to_slot=alloc_m((num_experts,), dtype=torch.int32, device=device),
            slot_to_expert=alloc_m((num_slots,), dtype=torch.int32, device=device),
            slot_last_used=alloc_m((num_slots,), dtype=torch.int64, device=device),
            step_counter=alloc_m((1,), dtype=torch.int64, device=device),
            workspace=workspace,
            active_slots=alloc_m((1,), dtype=torch.int32, device=device),
            min_active_slots=min_slots,
        )
        state.reset()
        state.validate()
        return state

    def reset(
        self,
        *,
        zero_weights: bool = False,
        active_slots: int | None = None,
    ) -> None:
        """Reset LRU metadata to cold-boot self-warming state (all slots empty)."""
        target_slots = self.num_slots if active_slots is None else int(active_slots)
        assert self.min_active_slots is not None
        if target_slots < self.min_active_slots or target_slots > self.num_slots:
            raise ValueError(
                f"active_slots ({target_slots}) must be in "
                f"[{self.min_active_slots}, {self.num_slots}]"
            )
        self.expert_to_slot.fill_(-1)
        self.slot_to_expert.fill_(-1)
        self.slot_last_used.zero_()
        self.step_counter.zero_()
        assert self.active_slots is not None
        self.active_slots.fill_(target_slots)
        self.vram_w13_gscale.zero_()
        self.vram_w2_gscale.zero_()
        if zero_weights:
            self.vram_w13.zero_()
            self.vram_w2.zero_()
        if self.workspace is not None:
            self.workspace.reset()

    def validate(self) -> None:
        e_global = self.num_experts
        e_slots = self.num_slots
        dev = self.device
        if e_slots <= 0 or e_slots > e_global:
            raise ValueError(
                f"Invalid LRU cache dimensions: num_slots={e_slots}, num_experts={e_global}"
            )
        assert self.min_active_slots is not None
        if self.min_active_slots <= 0 or self.min_active_slots > e_slots:
            raise ValueError(
                f"Invalid min_active_slots={self.min_active_slots} for num_slots={e_slots}"
            )
        assert self.active_slots is not None
        for name, tensor, dtype in (
            ("host_w13", self.host_w13, torch.int32),
            ("host_w2", self.host_w2, torch.int32),
            ("vram_w13", self.vram_w13, torch.int32),
            ("vram_w2", self.vram_w2, torch.int32),
            ("all_w13_gscale", self.all_w13_gscale, torch.float32),
            ("all_w2_gscale", self.all_w2_gscale, torch.float32),
            ("vram_w13_gscale", self.vram_w13_gscale, torch.float32),
            ("vram_w2_gscale", self.vram_w2_gscale, torch.float32),
            ("expert_to_slot", self.expert_to_slot, torch.int32),
            ("slot_to_expert", self.slot_to_expert, torch.int32),
            ("active_slots", self.active_slots, torch.int32),
        ):
            if tensor.dtype != dtype or tensor.device != dev or not tensor.is_contiguous():
                raise ValueError(
                    f"{name} must be contiguous {dtype} on {dev}, "
                    f"got {tensor.dtype} on {tensor.device}"
                )
        for name, tensor in (
            ("slot_last_used", self.slot_last_used),
            ("step_counter", self.step_counter),
        ):
            if (
                tensor.dtype not in (torch.int64, torch.uint64)
                or tensor.device != dev
                or not tensor.is_contiguous()
            ):
                raise ValueError(
                    f"{name} must be contiguous int64/uint64 on {dev}"
                )
        if (
            self.host_w13.shape[0] != e_global
            or self.host_w2.shape[0] != e_global
            or self.vram_w13.shape[0] != e_slots
            or self.vram_w2.shape[0] != e_slots
            or tuple(self.host_w13.shape[1:]) != tuple(self.vram_w13.shape[1:])
            or tuple(self.host_w2.shape[1:]) != tuple(self.vram_w2.shape[1:])
            or self.all_w13_gscale.shape != (e_global,)
            or self.all_w2_gscale.shape != (e_global,)
            or self.vram_w13_gscale.shape != (e_slots,)
            or self.vram_w2_gscale.shape != (e_slots,)
            or self.slot_last_used.shape != (e_slots,)
            or self.step_counter.numel() < 1
            or self.active_slots.shape != (1,)
        ):
            raise ValueError("GpuLruExpertCacheState tensor shape mismatch")
        if self.workspace is not None:
            bhw = self.workspace.bounce_has_work
            if (
                bhw is None
                or bhw.dtype != torch.int32
                or bhw.device != dev
                or not bhw.is_contiguous()
                or bhw.shape != (1,)
            ):
                raise ValueError(
                    f"workspace.bounce_has_work must be contiguous int32[1] on {dev}"
                )


GpuLruLayerState = GpuLruExpertCacheState


def _resolve_workspace(
    state: GpuLruExpertCacheState, workspace: GpuLruBounceWorkspace | None
) -> GpuLruBounceWorkspace:
    ws = state.workspace if workspace is None else workspace
    if ws is None:
        raise ValueError(
            "GpuLruBounceWorkspace is required (attach to state.workspace or pass workspace=...)"
        )
    return ws


def run_lru_admit_and_gather(
    state: GpuLruExpertCacheState,
    topk_ids: torch.Tensor,
    *,
    allow_overflow: bool = False,
    gather_ctas: int = DEFAULT_GATHER_CTAS,
    workspace: GpuLruBounceWorkspace | None = None,
) -> None:
    """Run in-graph LRU admission + MappedHost->VRAM gather via ``torch.library.custom_op``."""
    ws = _resolve_workspace(state, workspace)
    assert state.active_slots is not None
    assert state.min_active_slots is not None
    if allow_overflow and ws.num_bounce_slots < state.num_experts - state.min_active_slots:
        raise ValueError(
            f"bounce workspace ({ws.num_bounce_slots} slots) is smaller than "
            f"num_experts - min_active_slots ({state.num_experts - state.min_active_slots})"
        )
    w4a16_lru_admit_and_gather(
        topk_ids,
        state.host_w13,
        state.host_w2,
        state.all_w13_gscale,
        state.all_w2_gscale,
        state.vram_w13,
        state.vram_w2,
        state.vram_w13_gscale,
        state.vram_w2_gscale,
        state.expert_to_slot,
        state.slot_to_expert,
        state.slot_last_used,
        state.step_counter,
        state.active_slots,
        ws.miss_expert_ids,
        ws.miss_slot_ids,
        ws.miss_count,
        ws.miss_is_bounce if allow_overflow else None,
        ws.bounce_w13 if allow_overflow else None,
        ws.bounce_w2 if allow_overflow else None,
        ws.bounce_w13_gscale if allow_overflow else None,
        ws.bounce_w2_gscale if allow_overflow else None,
        ws.bounce_expert_map if allow_overflow else None,
        ws.bounce_slot_to_expert if allow_overflow else None,
        ws.bounce_has_work if allow_overflow else None,
        bool(allow_overflow),
        int(gather_ctas),
    )


def run_lru_prefill_split_and_gather(
    state: GpuLruExpertCacheState,
    topk_ids: torch.Tensor,
    *,
    gather_ctas: int = DEFAULT_GATHER_CTAS,
    workspace: GpuLruBounceWorkspace | None = None,
) -> None:
    """Run zero-thrash 2-pass prefill split + gather via ``torch.library.custom_op``."""
    ws = _resolve_workspace(state, workspace)
    assert state.active_slots is not None
    assert state.min_active_slots is not None
    assert ws.bounce_has_work is not None
    if ws.num_bounce_slots < state.num_experts - state.min_active_slots:
        raise ValueError(
            f"bounce workspace ({ws.num_bounce_slots} slots) is smaller than "
            f"num_experts - min_active_slots ({state.num_experts - state.min_active_slots})"
        )
    w4a16_lru_prefill_split_and_gather(
        topk_ids,
        state.host_w13,
        state.host_w2,
        state.all_w13_gscale,
        state.all_w2_gscale,
        state.vram_w13,
        state.vram_w2,
        state.vram_w13_gscale,
        state.vram_w2_gscale,
        state.expert_to_slot,
        state.slot_to_expert,
        state.slot_last_used,
        state.step_counter,
        state.active_slots,
        ws.miss_expert_ids,
        ws.miss_slot_ids,
        ws.miss_count,
        ws.miss_is_bounce,
        ws.bounce_w13,
        ws.bounce_w2,
        ws.bounce_w13_gscale,
        ws.bounce_w2_gscale,
        ws.bounce_expert_map,
        ws.bounce_slot_to_expert,
        ws.bounce_has_work,
        int(gather_ctas),
    )


def shrink_lru_layer_slots(
    state: GpuLruExpertCacheState,
    new_active_slots: int,
) -> None:
    """Shrink active VRAM slot count to ``new_active_slots`` and invalidate upper slots.

    Runs asynchronously on the current stream (1 CTA on CUDA) with zero host sync.
    After synchronizing the stream, no entry in ``state.expert_to_slot`` points to
    ``>= new_active_slots`` and every entry in ``state.slot_to_expert[new_active_slots:]``
    is ``-1``, so the upper VRAM band is safe to release to VMM-aliased KV cache.
    """
    new_active = int(new_active_slots)
    assert state.min_active_slots is not None
    assert state.active_slots is not None
    if new_active < state.min_active_slots or new_active > state.num_slots:
        raise ValueError(
            f"new_active_slots ({new_active}) must be in "
            f"[{state.min_active_slots}, {state.num_slots}]"
        )
    if state.device.type == "cuda":
        launch_lru_shrink_invalidate(
            state.expert_to_slot,
            state.slot_to_expert,
            state.slot_last_used,
            state.active_slots,
            new_active,
        )
    else:
        e_global = state.num_experts
        for s in range(new_active, state.num_slots):
            old_e = int(state.slot_to_expert[s].item())
            if 0 <= old_e < e_global and int(state.expert_to_slot[old_e].item()) == s:
                state.expert_to_slot[old_e] = -1
        if new_active < state.num_slots:
            state.slot_to_expert[new_active:].fill_(-1)
            state.slot_last_used[new_active:].zero_()
        state.active_slots.fill_(new_active)


def grow_lru_layer_slots(
    state: GpuLruExpertCacheState,
    new_active_slots: int,
) -> None:
    """Grow active VRAM slot count to ``new_active_slots`` after upper KV bands are fenced free.

    Newly exposed slots retain ``slot_to_expert == -1`` / ``slot_last_used == 0``
    and self-warm lazily from canonical ``MappedHost`` storage on subsequent
    admit/prefill steps (or eagerly via ``seed_lru_layer_full``).
    """
    new_active = int(new_active_slots)
    assert state.min_active_slots is not None
    assert state.active_slots is not None
    if new_active < state.min_active_slots or new_active > state.num_slots:
        raise ValueError(
            f"new_active_slots ({new_active}) must be in "
            f"[{state.min_active_slots}, {state.num_slots}]"
        )
    state.active_slots.fill_(new_active)


def seed_lru_layer_full(
    state: GpuLruExpertCacheState,
    *,
    active_slots: int | None = None,
    gather_ctas: int = DEFAULT_GATHER_CTAS,
) -> None:
    """Bulk-seed VRAM slots ``[0, n_seed)`` with canonical experts ``[0, n_seed)`` from MappedHost.

    Intended for cold-boot initialization (outside CUDA graph capture) so the very
    first prefill/decode step starts at 100% VRAM residency (``0`` misses) when
    ``active_slots == num_experts``.
    """
    n_seed = state.num_slots if active_slots is None else int(active_slots)
    assert state.min_active_slots is not None
    assert state.active_slots is not None
    if n_seed < state.min_active_slots or n_seed > state.num_slots:
        raise ValueError(
            f"active_slots ({n_seed}) must be in "
            f"[{state.min_active_slots}, {state.num_slots}]"
        )
    dev = state.device
    arange_n = torch.arange(n_seed, dtype=torch.int32, device=dev)
    if dev.type == "cuda":
        miss_count = torch.tensor([n_seed], dtype=torch.int32, device=dev)
        launch_lru_gather(
            arange_n,
            arange_n,
            miss_count,
            state.host_w13,
            state.host_w2,
            state.vram_w13,
            state.vram_w2,
            allow_bounce=False,
            gather_ctas=gather_ctas,
        )
    else:
        state.vram_w13[:n_seed].copy_(state.host_w13[:n_seed])
        state.vram_w2[:n_seed].copy_(state.host_w2[:n_seed])

    state.vram_w13_gscale.zero_()
    state.vram_w2_gscale.zero_()
    state.vram_w13_gscale[:n_seed].copy_(state.all_w13_gscale[:n_seed])
    state.vram_w2_gscale[:n_seed].copy_(state.all_w2_gscale[:n_seed])
    state.expert_to_slot.fill_(-1)
    state.expert_to_slot[:n_seed].copy_(arange_n)
    state.slot_to_expert.fill_(-1)
    state.slot_to_expert[:n_seed].copy_(arange_n)
    state.slot_last_used.zero_()
    state.slot_last_used[:n_seed].fill_(1)
    state.step_counter.fill_(1)
    state.active_slots.fill_(n_seed)
    if state.workspace is not None:
        state.workspace.reset()


__all__ = [
    "DEFAULT_GATHER_CTAS",
    "GpuLruBounceWorkspace",
    "GpuLruExpertCacheState",
    "GpuLruLayerState",
    "grow_lru_layer_slots",
    "launch_lru_admit",
    "launch_lru_gather",
    "launch_lru_prefill_split",
    "launch_lru_shrink_invalidate",
    "lru_admit_kernel",
    "lru_gather_kernel",
    "lru_prefill_split_kernel",
    "lru_shrink_invalidate_kernel",
    "run_lru_admit_and_gather",
    "run_lru_prefill_split_and_gather",
    "seed_lru_layer_full",
    "shrink_lru_layer_slots",
    "w4a16_lru_admit_and_gather",
    "w4a16_lru_prefill_split_and_gather",
]
