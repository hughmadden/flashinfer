# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""SM89 PCIe posted-write P2P exchange and cross-slice KV record deduplication."""

from __future__ import annotations

from collections.abc import Sequence
import ctypes
from dataclasses import dataclass
from functools import cache
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

import torch

RECORD_BYTES = 576
_MAX_EXCHANGE_WORLD = 16
_MAX_EXCHANGE_TOPK = 2048
_MAX_DEDUP_SLOTS = 1 << 20

# Measured SM89 dual-socket P2P asymmetry:
# 0..3 -> 4..7 and 4..7 <-> socket peers are 21.9-26.4 GB/s except the pairs below (~10 GB/s).
_GPU20_SLOW_LINKS = frozenset({
    (5, 0), (5, 1), (5, 2),
    (6, 0), (6, 1),
    (7, 1), (7, 2), (7, 3),
})
_GPU19_SLOW_LINKS = frozenset({(5, 1)})
_SM89_TWIN_8 = (7, 4, 6, 5, 1, 3, 2, 0)


def _align256(nbytes: int) -> int:
    return (nbytes + 255) & ~255


@dataclass(frozen=True)
class PublishedBufferLayout:
    """Disjoint byte-offset map inside PublishedCandidateStorage.pages."""

    max_rows: int
    topk: int
    world: int
    p1_off0: int
    p1_off1: int
    p1_bank_bytes: int
    p2_off0: int
    p2_off1: int
    p2_bank_bytes: int
    meta_off0: int
    meta_off1: int
    meta_bank_bytes: int
    p2_len_off0: int
    p2_len_off1: int
    p2_len_bank_bytes: int
    signal_offset: int
    signal_bytes: int
    cand_p1_seq_off: int
    cand_p2_seq_off: int
    cand_step_off: int
    cand_arr_p1_off: int
    cand_arr_p2_off: int
    stage_seq_a_off: int
    stage_seq_b_off: int
    stage_can_send_off: int
    stage_step_off: int
    stage_arr_done_off: int
    record_stage_offset: int
    record_stage_bytes: int
    record_stage_chunk_records: int
    total_bytes: int

    def p1_offset(self, bank: int) -> int:
        return self.p1_off1 if (bank & 1) else self.p1_off0

    def p2_offset(self, bank: int) -> int:
        return self.p2_off1 if (bank & 1) else self.p2_off0

    def p1_meta_offset(self, bank: int) -> int:
        return self.meta_off1 if (bank & 1) else self.meta_off0

    def p2_len_offset(self, bank: int) -> int:
        return self.p2_len_off1 if (bank & 1) else self.p2_len_off0


def build_published_layout(
    max_rows: int,
    topk: int,
    world: int,
    *,
    stage_chunk_records: int | None = None,
    record_bytes: int = RECORD_BYTES,
) -> PublishedBufferLayout:
    """Compute non-overlapping 256B-aligned offsets for candidates and record staging."""
    if max_rows <= 0 or topk <= 0 or world <= 0:
        raise ValueError("max_rows, topk, and world must be positive")
    if world > _MAX_EXCHANGE_WORLD:
        raise ValueError(f"world={world} exceeds max {_MAX_EXCHANGE_WORLD}")
    if topk > _MAX_EXCHANGE_TOPK:
        raise ValueError(f"topk={topk} exceeds max {_MAX_EXCHANGE_TOPK}")
    if record_bytes != RECORD_BYTES:
        raise ValueError(f"record_bytes must be {RECORD_BYTES}, got {record_bytes}")
    if stage_chunk_records is None:
        if max_rows >= 128 and topk == 2048:
            stage_chunk_records = 2048 if world <= 8 else 1024
        else:
            stage_chunk_records = 256
    elif stage_chunk_records <= 0:
        raise ValueError("stage_chunk_records must be positive")

    cursor = 0
    padded_slots = max_rows if (max_rows % world == 0) else ((max_rows + world - 1) // world) * world
    p1_bank_bytes = _align256(padded_slots * topk * 8)
    p1_off0 = cursor
    cursor += p1_bank_bytes
    p1_off1 = cursor
    cursor += p1_bank_bytes

    p2_bank_bytes = _align256(max_rows * topk * 4)
    p2_off0 = cursor
    cursor += p2_bank_bytes
    p2_off1 = cursor
    cursor += p2_bank_bytes

    meta_bank_bytes = _align256(padded_slots * 8)
    meta_off0 = cursor
    cursor += meta_bank_bytes
    meta_off1 = cursor
    cursor += meta_bank_bytes

    p2_len_bank_bytes = _align256(max_rows * 4)
    p2_len_off0 = cursor
    cursor += p2_len_bank_bytes
    p2_len_off1 = cursor
    cursor += p2_len_bank_bytes

    signal_offset = cursor
    sig_slot = _align256(max(world * 4, 64))
    cand_p1_seq_off = cursor
    cursor += sig_slot
    cand_p2_seq_off = cursor
    cursor += sig_slot
    cand_step_off = cursor
    cursor += 256
    cand_arr_p1_off = cursor
    cursor += sig_slot
    cand_arr_p2_off = cursor
    cursor += sig_slot
    stage_seq_a_off = cursor
    cursor += sig_slot
    stage_seq_b_off = cursor
    cursor += sig_slot
    stage_can_send_off = cursor
    cursor += sig_slot
    stage_step_off = cursor
    cursor += 256
    stage_arr_done_off = cursor
    cursor += 256
    signal_bytes = cursor - signal_offset

    record_stage_offset = cursor
    record_stage_bytes = _align256(2 * world * stage_chunk_records * record_bytes)
    cursor += record_stage_bytes

    return PublishedBufferLayout(
        max_rows=max_rows,
        topk=topk,
        world=world,
        p1_off0=p1_off0,
        p1_off1=p1_off1,
        p1_bank_bytes=p1_bank_bytes,
        p2_off0=p2_off0,
        p2_off1=p2_off1,
        p2_bank_bytes=p2_bank_bytes,
        meta_off0=meta_off0,
        meta_off1=meta_off1,
        meta_bank_bytes=meta_bank_bytes,
        p2_len_off0=p2_len_off0,
        p2_len_off1=p2_len_off1,
        p2_len_bank_bytes=p2_len_bank_bytes,
        signal_offset=signal_offset,
        signal_bytes=signal_bytes,
        cand_p1_seq_off=cand_p1_seq_off,
        cand_p2_seq_off=cand_p2_seq_off,
        cand_step_off=cand_step_off,
        cand_arr_p1_off=cand_arr_p1_off,
        cand_arr_p2_off=cand_arr_p2_off,
        stage_seq_a_off=stage_seq_a_off,
        stage_seq_b_off=stage_seq_b_off,
        stage_can_send_off=stage_can_send_off,
        stage_step_off=stage_step_off,
        stage_arr_done_off=stage_arr_done_off,
        record_stage_offset=record_stage_offset,
        record_stage_bytes=record_stage_bytes,
        record_stage_chunk_records=stage_chunk_records,
        total_bytes=cursor,
    )


def twin_link_schedule(world: int = 8) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
    """Return `(cross_twin_per_rank, intra_peers_per_rank)` for twin-link 2-hop P2P push."""
    if world != 8:
        raise ValueError("twin_link_schedule is specialized for 8-GPU dual-socket SM89")
    intra = tuple(
        tuple(peer for peer in range((rank & ~3), (rank & ~3) + 4) if peer != rank)
        for rank in range(8)
    )
    return _SM89_TWIN_8, intra


def sm89_slow_links_avoided(twin: tuple[int, ...] | list[int]) -> bool:
    """Verify neither forward nor reverse twin edges use slow gpu19/gpu20 links."""
    slow = _GPU20_SLOW_LINKS | _GPU19_SLOW_LINKS
    for rank, peer in enumerate(twin):
        if (rank, peer) in slow or (peer, rank) in slow:
            return False
    return True


def _ordered_key_uint32(bits: int) -> int:
    return (~bits) & 0xFFFFFFFF if (bits & 0x80000000) else (bits | 0x80000000)


def ordered_topk_reference(
    packed: torch.Tensor,
    active: torch.Tensor,
    *,
    topk: int,
) -> torch.Tensor:
    """Pure-CPU exact oracle matching K2 ordered top-K (preserving input order & special values).

    Args:
        packed: `[world, owner_rows, K, 2]` `float32` tensor whose second slot stores `int32` IDs.
        active: `[owner_rows]` `bool` tensor indicating active rows.
        topk: Number of elements selected per row.
    """
    world, owner_rows, width, two = packed.shape
    if two != 2:
        raise ValueError("packed must end in dimension 2")
    packed_cpu = packed.detach().cpu()
    active_cpu = active.detach().cpu()
    score_u32 = packed_cpu.view(torch.int32)[..., 0].numpy().view("uint32")
    ids_i32 = packed_cpu.view(torch.int32)[..., 1].numpy()

    out = torch.full((owner_rows, topk), -1, dtype=torch.int32)
    for r in range(owner_rows):
        if not bool(active_cpu[r].item()):
            continue
        flat_s = score_u32[:, r, :].reshape(-1)
        flat_i = ids_i32[:, r, :].reshape(-1)

        live_indices = [idx for idx, iid in enumerate(flat_i) if int(iid) >= 0]
        is_ordinary = True
        for idx, (sb, iid) in enumerate(zip(flat_s, flat_i, strict=True)):
            sb_int = int(sb)
            id_int = int(iid)
            live = id_int >= 0
            fin = (sb_int & 0x7F800000) != 0x7F800000
            if id_int < -1 or (id_int == -1 and sb_int != 0xFF800000) or (live and not fin):
                is_ordinary = False
                break

        if is_ordinary:
            candidates = [(idx, _ordered_key_uint32(int(flat_s[idx])), int(flat_i[idx])) for idx in live_indices]
        else:
            candidates = [(idx, _ordered_key_uint32(int(flat_s[idx])), int(flat_i[idx])) for idx in range(world * width)]

        if len(candidates) <= topk:
            for j, (_, _, iid) in enumerate(candidates):
                out[r, j] = max(iid, -1)
            continue

        # Sort by key descending, keeping stable input order among equal keys, then take topk in input order.
        by_key = sorted(candidates, key=lambda item: (-item[1], item[0]))
        chosen = sorted(by_key[:topk], key=lambda item: item[0])
        for j, (_, _, iid) in enumerate(chosen):
            out[r, j] = max(iid, -1)
    return out


class DedupSliceState:
    """CPU reference state mirroring GPU `DedupCtrl + cache_map` across slices/layers."""

    def __init__(self, *, capacity: int, world: int, max_tokens: int):
        self.capacity = int(capacity)
        self.world = int(world)
        self.max_tokens = int(max_tokens)
        self.epoch = 0
        self.cursor = 0
        self.last_mode = 0
        self.staged_prefix_end = 0
        self.cache_epoch = torch.zeros(max_tokens, dtype=torch.int64)
        self.cache_slot = torch.zeros(max_tokens, dtype=torch.int32)


@dataclass(frozen=True)
class DedupSliceResult:
    prefix_mode: bool
    did_reset: bool
    new_base: int
    new_unique_tokens: torch.Tensor
    owner_counts: torch.Tensor
    owner_offsets: torch.Tensor
    remapped_pages: torch.Tensor
    restaged: bool = False


def deduplicate_slice_tokens_reference(
    state: DedupSliceState,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    *,
    end: int,
    first: bool,
) -> DedupSliceResult:
    """CPU reference implementation of deterministic cross-slice dedup + owner bucketing."""
    import numpy as np

    rows, topk = tokens.shape
    tokens_cpu = tokens.detach().cpu()
    counts_cpu = counts.detach().cpu()
    world = state.world

    col_idx = torch.arange(topk, dtype=torch.int32)[None, :]
    valid_mask = (col_idx < counts_cpu[:, None]) & (tokens_cpu >= 0) & (tokens_cpu < end) & (tokens_cpu < state.max_tokens)

    if first:
        state.epoch += 1
        state.cursor = 0

    if end <= state.capacity:
        restaged = bool(first or state.last_mode == 2 or end > state.staged_prefix_end)
        if restaged:
            if not first and state.last_mode == 2:
                state.epoch += 1
                state.cursor = 0
            state.staged_prefix_end = int(end)
            state.last_mode = 1
        else:
            state.last_mode = 0
        remapped = torch.where(valid_mask, tokens_cpu.clamp_min(0), torch.zeros_like(tokens_cpu))
        return DedupSliceResult(
            prefix_mode=True,
            did_reset=False,
            new_base=0,
            new_unique_tokens=torch.empty(0, dtype=torch.int32),
            owner_counts=torch.zeros(world, dtype=torch.int32),
            owner_offsets=torch.zeros(world + 1, dtype=torch.int32),
            remapped_pages=remapped,
            restaged=restaged,
        )

    state.last_mode = 2
    state.staged_prefix_end = 0

    valid_np = tokens_cpu[valid_mask].numpy().astype(np.int64, copy=False)
    if valid_np.size > 0:
        uniq_vals, first_idx = np.unique(valid_np, return_index=True)
        cache_epoch_np = state.cache_epoch.numpy()
        unseen_mask = cache_epoch_np[uniq_vals] != state.epoch
        sel_order = np.argsort(first_idx[unseen_mask], kind="mergesort")
        uniques_np = uniq_vals[unseen_mask][sel_order]
    else:
        uniq_vals = np.empty(0, dtype=np.int64)
        first_idx = np.empty(0, dtype=np.int64)
        uniques_np = np.empty(0, dtype=np.int64)

    did_reset = False
    if state.cursor + int(uniques_np.size) > state.capacity:
        did_reset = True
        state.epoch += 1
        state.cursor = 0
        if valid_np.size > 0:
            uniques_np = uniq_vals[np.argsort(first_idx, kind="mergesort")]
        if int(uniques_np.size) > state.capacity:
            raise ValueError(
                f"Single slice unique tokens ({int(uniques_np.size)}) exceed slab capacity ({state.capacity})"
            )

    owner_counts = torch.zeros(world, dtype=torch.int32)
    owner_offsets = torch.zeros(world + 1, dtype=torch.int32)
    buckets = []
    if uniques_np.size > 0:
        owners_np = uniques_np % world
        acc = 0
        for p in range(world):
            bucket = uniques_np[owners_np == p]
            owner_offsets[p] = acc
            owner_counts[p] = int(bucket.size)
            buckets.append(bucket)
            acc += int(bucket.size)
        owner_offsets[world] = acc
        ordered_np = np.concatenate(buckets).astype(np.int32, copy=False)
        ordered_t = torch.from_numpy(ordered_np)
    else:
        ordered_t = torch.empty(0, dtype=torch.int32)

    new_base = state.cursor
    if ordered_t.numel() > 0:
        idx_long = ordered_t.to(torch.long)
        slots = torch.arange(new_base, new_base + ordered_t.numel(), dtype=torch.int32)
        state.cache_epoch[idx_long] = state.epoch
        state.cache_slot[idx_long] = slots
    state.cursor = new_base + int(ordered_t.numel())

    safe_tokens = torch.where(valid_mask, tokens_cpu, torch.zeros_like(tokens_cpu)).to(torch.long)
    remapped = torch.where(valid_mask, state.cache_slot[safe_tokens], torch.zeros_like(tokens_cpu))

    return DedupSliceResult(
        prefix_mode=False,
        did_reset=did_reset,
        new_base=new_base,
        new_unique_tokens=ordered_t,
        owner_counts=owner_counts,
        owner_offsets=owner_offsets,
        remapped_pages=remapped,
    )


# ---------------------------------------------------------------------------
# CUDA NVCC compilation & Driver launch helpers
# ---------------------------------------------------------------------------

def _cache_dir() -> Path:
    root = os.environ.get("B12X_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME")
    base = Path(root) if root else Path.home() / ".cache"
    return base / "b12x" / "peer_record_gather"


@cache
def _compile_cubin(major: int, minor: int) -> bytes:
    src = Path(__file__).with_name("posted_kernels.cu")
    src_bytes = src.read_bytes()
    arch = f"sm_{major}{minor}"
    digest = hashlib.sha256(src_bytes + arch.encode() + str(torch.version.cuda).encode()).hexdigest()
    cache_file = _cache_dir() / f"posted_{arch}_{digest[:16]}.cubin"
    if cache_file.is_file():
        return cache_file.read_bytes()

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache_file.parent, suffix=".cubin", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        subprocess.run(
            ["nvcc", "-O3", "-std=c++17", f"-arch={arch}", "--cubin", str(src), "-o", str(tmp_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        cubin = tmp_path.read_bytes()
        tmp_path.replace(cache_file)
        return cubin
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


_KERNEL_NAMES = (
    "posted_push_candidates",
    "fused_owner_topk_push_selected",
    "wait_and_unpack_selected",
    "advance_candidate_step",
    "dedup_begin",
    "dedup_claim_and_prefix_pages",
    "dedup_count_blocks",
    "dedup_scan_and_check_overflow",
    "dedup_reclaim_on_reset",
    "dedup_bucket_count_owners",
    "dedup_scan_owner_offsets",
    "dedup_commit_bucketed_tokens",
    "dedup_remap_pages",
    "posted_stage_records",
)

_LOADED_MODULES: dict[int, tuple[object, dict[str, object]]] = {}


def _check_cu(err) -> None:
    if isinstance(err, tuple):
        err = err[0]
    if err != 0:
        raise RuntimeError(f"CUDA driver call failed with error code {int(err)}")


def prepare_posted_kernels(device: torch.device | int) -> dict[str, object]:
    """Compile/load posted-write kernels for the target CUDA device before graph capture."""
    idx = device.index if isinstance(device, torch.device) else int(device)
    if idx is None:
        idx = torch.cuda.current_device()
    cached = _LOADED_MODULES.get(idx)
    if cached is not None:
        return cached[1]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("posted_kernels must be prepared before CUDA graph capture")

    from cuda.bindings import driver as cu

    with torch.cuda.device(idx):
        major, minor = torch.cuda.get_device_capability(idx)
        cubin = _compile_cubin(major, minor)
        err, module = cu.cuModuleLoadData(cubin)
        _check_cu(err)
        funcs: dict[str, object] = {}
        for name in _KERNEL_NAMES:
            err, fn = cu.cuModuleGetFunction(module, name.encode())
            _check_cu(err)
            funcs[name] = fn
        _LOADED_MODULES[idx] = (module, funcs)
        return funcs


def _launch(fn, grid: tuple[int, int, int], block: tuple[int, int, int], stream_ptr: int, args: list[object]) -> None:
    from cuda.bindings import driver as cu

    c_args = []
    ptrs = (ctypes.c_void_p * len(args))()
    for i, val in enumerate(args):
        c_args.append(val)
        ptrs[i] = ctypes.addressof(val)
    err = cu.cuLaunchKernel(
        fn,
        grid[0], grid[1], grid[2],
        block[0], block[1], block[2],
        0,
        stream_ptr,
        ctypes.addressof(ptrs),
        0,
    )
    _check_cu(err)


def _u32(v: int) -> ctypes.c_uint32:
    return ctypes.c_uint32(int(v))


def _u64(v: int) -> ctypes.c_uint64:
    return ctypes.c_uint64(int(v))


def _ptr(t: torch.Tensor) -> ctypes.c_uint64:
    return ctypes.c_uint64(int(t.data_ptr()))


def _is_fake_or_meta(t: torch.Tensor) -> bool:
    from torch._subclasses.fake_tensor import FakeTensor

    return isinstance(t, FakeTensor) or bool(t.is_meta)


def _require_aligned(t: torch.Tensor, name: str, align_bytes: int) -> None:
    if _is_fake_or_meta(t):
        return
    ptr = int(t.data_ptr())
    if ptr % align_bytes != 0:
        raise ValueError(f"{name} data_ptr ({hex(ptr)}) must be {align_bytes}-byte aligned")


def _tensor_byte_span(t: torch.Tensor) -> tuple[int, int] | None:
    if _is_fake_or_meta(t) or t.numel() == 0:
        return None
    base = int(t.data_ptr())
    elem = int(t.element_size())
    min_off = 0
    max_off = 0
    for dim_size, dim_stride in zip(t.shape, t.stride(), strict=True):
        if dim_size <= 1:
            continue
        delta = (int(dim_size) - 1) * int(dim_stride) * elem
        if delta >= 0:
            max_off += delta
        else:
            min_off += delta
    return base + min_off, base + max_off + elem


def _validate_non_overlapping_buffers(
    *,
    mutable: Sequence[tuple[str, torch.Tensor]],
    read_only: Sequence[tuple[str, torch.Tensor]],
) -> None:
    mut_spans = [(name, _tensor_byte_span(t)) for name, t in mutable]
    ro_spans = [(name, _tensor_byte_span(t)) for name, t in read_only]
    for idx, (left_name, left_span) in enumerate(mut_spans):
        if left_span is None:
            continue
        l_lo, l_hi = left_span
        for right_name, right_span in mut_spans[idx + 1 :]:
            if right_span is None:
                continue
            r_lo, r_hi = right_span
            if l_lo < r_hi and r_lo < l_hi:
                raise ValueError(
                    f"mutable buffers {left_name} and {right_name} must not overlap"
                )
        for right_name, right_span in ro_spans:
            if right_span is None:
                continue
            r_lo, r_hi = right_span
            if l_lo < r_hi and r_lo < l_hi:
                raise ValueError(
                    f"mutable buffer {left_name} must not overlap read-only tensor {right_name}"
                )


def _validate_tensor(
    t: torch.Tensor,
    name: str,
    *,
    ndim: int | tuple[int, ...] | None = None,
    dtypes: tuple[torch.dtype, ...] | None = None,
    device: torch.device | None = None,
    contiguous: bool = True,
) -> None:
    if not isinstance(t, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if ndim is not None:
        allowed = (ndim,) if isinstance(ndim, int) else ndim
        if t.ndim not in allowed:
            raise ValueError(f"{name} must have ndim in {allowed}, got {t.ndim}")
    if dtypes is not None and t.dtype not in dtypes:
        raise TypeError(f"{name} must have dtype in {dtypes}, got {t.dtype}")
    if device is not None and t.device != device:
        raise ValueError(f"{name} device {t.device} does not match expected {device}")
    if contiguous and not t.is_contiguous():
        raise ValueError(f"{name} must be contiguous")


def _resolve_rank(
    rank: int | torch.Tensor,
    world: int,
    device: torch.device,
    *,
    expected_rank: int | None = None,
) -> tuple[torch.Tensor | None, int]:
    exp_val: int | None = None
    if expected_rank is not None:
        exp_val = int(expected_rank)
        if exp_val < 0 or exp_val >= world:
            raise ValueError(f"expected_rank={exp_val} must be in [0, {world})")
    if isinstance(rank, torch.Tensor):
        _validate_tensor(rank, "rank", ndim=(0, 1), dtypes=(torch.int64,), device=device)
        if rank.numel() != 1:
            raise ValueError(f"rank tensor must have 1 element, got shape {tuple(rank.shape)}")
        if not _is_fake_or_meta(rank):
            capturing = (
                rank.device.type == "cuda"
                and bool(torch.cuda.is_current_stream_capturing())
            )
            if not capturing:
                rank_val = int(rank.detach().item())
                if rank_val < 0 or rank_val >= world:
                    raise ValueError(f"rank={rank_val} must be in [0, {world})")
                if exp_val is not None and rank_val != exp_val:
                    raise ValueError(
                        f"rank={rank_val} does not match expected_rank={exp_val}"
                    )
            clean_rank = rank.detach() if type(rank) is not torch.Tensor else rank
            return clean_rank, 0
        return rank, 0
    rank_val = int(rank)
    if rank_val < 0 or rank_val >= world:
        raise ValueError(f"rank={rank_val} must be in [0, {world})")
    if exp_val is not None and rank_val != exp_val:
        raise ValueError(f"rank={rank_val} does not match expected_rank={exp_val}")
    return None, rank_val


@torch.library.custom_op("b12x::posted_candidate_exchange", mutates_args=("output", "stage"))
def _posted_candidate_exchange_op(
    packed: torch.Tensor,
    active: torch.Tensor,
    peer_bases: torch.Tensor,
    output: torch.Tensor,
    stage: torch.Tensor,
    dependencies: list[torch.Tensor],
    rank_tensor: torch.Tensor | None,
    rank: int,
    world: int,
    p1_off0: int,
    p1_off1: int,
    p2_off0: int,
    p2_off1: int,
    meta_off0: int,
    meta_off1: int,
    p2_len_off0: int,
    p2_len_off1: int,
    p1_seq_off: int,
    p2_seq_off: int,
    step_off: int,
    arr_p1_off: int,
    arr_p2_off: int,
) -> None:
    rows, topk, _ = packed.shape
    owner_rows = (rows + world - 1) // world
    funcs = prepare_posted_kernels(packed.device)
    stream = int(torch.cuda.current_stream(packed.device).cuda_stream)
    ctas_per_peer = min(4, max(1, owner_rows))
    rank_ptr = _ptr(rank_tensor) if rank_tensor is not None else _u64(0)

    _launch(
        funcs["posted_push_candidates"],
        (world, ctas_per_peer, 1),
        (256, 1, 1),
        stream,
        [
            _ptr(packed), _ptr(active), _ptr(peer_bases),
            rank_ptr, _u32(rank), _u32(world), _u32(rows), _u32(topk),
            _u64(p1_off0), _u64(p1_off1),
            _u64(meta_off0), _u64(meta_off1),
            _u64(p1_seq_off), _u64(step_off), _u64(arr_p1_off),
        ],
    )
    _launch(
        funcs["fused_owner_topk_push_selected"],
        (owner_rows, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(peer_bases),
            rank_ptr, _u32(rank), _u32(world), _u32(rows), _u32(topk),
            _u64(p1_off0), _u64(p1_off1),
            _u64(p2_off0), _u64(p2_off1),
            _u64(meta_off0), _u64(meta_off1),
            _u64(p2_len_off0), _u64(p2_len_off1),
            _u64(p1_seq_off), _u64(p2_seq_off), _u64(step_off), _u64(arr_p2_off),
        ],
    )
    _launch(
        funcs["wait_and_unpack_selected"],
        (rows, 1, 1),
        (256, 1, 1),
        stream,
        [
            _ptr(peer_bases), _ptr(output),
            rank_ptr, _u32(rank), _u32(world), _u32(rows), _u32(topk),
            _u64(p2_off0), _u64(p2_off1),
            _u64(p2_len_off0), _u64(p2_len_off1),
            _u64(p2_seq_off), _u64(step_off),
        ],
    )
    _launch(
        funcs["advance_candidate_step"],
        (1, 1, 1),
        (1, 1, 1),
        stream,
        [
            _ptr(peer_bases), rank_ptr, _u32(rank), _u32(world), _u64(step_off),
        ],
    )


@_posted_candidate_exchange_op.register_fake
def _posted_candidate_exchange_fake(
    packed: torch.Tensor,
    active: torch.Tensor,
    peer_bases: torch.Tensor,
    output: torch.Tensor,
    stage: torch.Tensor,
    dependencies: list[torch.Tensor],
    rank_tensor: torch.Tensor | None,
    *args: int,
) -> None:
    return


def _validate_candidate_exchange(
    packed: torch.Tensor,
    active: torch.Tensor,
    peer_bases: torch.Tensor,
    output: torch.Tensor,
    *,
    rank: int | torch.Tensor,
    layout: PublishedBufferLayout,
    stage: torch.Tensor | None = None,
    expected_rank: int | None = None,
    require_cuda: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    _validate_tensor(packed, "packed", ndim=3, dtypes=(torch.float32,))
    if require_cuda and not packed.is_cuda:
        raise ValueError("packed must be on a CUDA device")
    device = packed.device
    rows, topk, two = packed.shape
    if two != 2 or topk <= 0 or topk > layout.topk or topk > _MAX_EXCHANGE_TOPK:
        raise ValueError(
            f"Unsupported exchange shape ({rows}, {topk}, {two}) for layout.topk={layout.topk}"
        )
    if layout.world <= 0 or layout.world > _MAX_EXCHANGE_WORLD:
        raise ValueError(f"Unsupported world={layout.world}")
    if rows <= 0 or rows > layout.max_rows:
        raise ValueError(f"rows={rows} must be positive and <= max_rows={layout.max_rows}")

    owner_rows = (rows + layout.world - 1) // layout.world
    if layout.world * owner_rows * topk * 8 > layout.p1_bank_bytes:
        raise ValueError("packed extent exceeds layout p1_bank_bytes")
    if rows * topk * 4 > layout.p2_bank_bytes:
        raise ValueError("output extent exceeds layout p2_bank_bytes")
    if layout.world * owner_rows * 8 > layout.meta_bank_bytes:
        raise ValueError("metadata extent exceeds layout meta_bank_bytes")
    if rows * 4 > layout.p2_len_bank_bytes:
        raise ValueError("row length extent exceeds layout p2_len_bank_bytes")

    _validate_tensor(active, "active", ndim=1, dtypes=(torch.bool,), device=device)
    if active.shape[0] < rows:
        raise ValueError(f"active must have at least {rows} entries, got {active.shape[0]}")
    _validate_tensor(peer_bases, "peer_bases", ndim=1, dtypes=(torch.int64, torch.uint64), device=device)
    if peer_bases.shape[0] < layout.world:
        raise ValueError(f"peer_bases must have at least {layout.world} entries, got {peer_bases.shape[0]}")
    _validate_tensor(output, "output", ndim=2, dtypes=(torch.int32,), device=device)
    if tuple(output.shape) != (rows, topk):
        raise ValueError(f"output must have shape {(rows, topk)}, got {tuple(output.shape)}")

    if stage is not None:
        _validate_tensor(stage, "stage", ndim=1, dtypes=(torch.uint8,), device=device)
        if stage.numel() < layout.total_bytes:
            raise ValueError(f"stage must have at least {layout.total_bytes} bytes, got {stage.numel()}")
        stage_arg = stage
    else:
        stage_arg = packed.new_empty(0, dtype=torch.uint8)

    rank_tensor, rank_val = _resolve_rank(
        rank, layout.world, device, expected_rank=expected_rank
    )

    _require_aligned(packed, "packed", 8)
    _require_aligned(peer_bases, "peer_bases", 8)
    _require_aligned(output, "output", 4)
    if stage is not None:
        _require_aligned(stage, "stage", 16)
    if rank_tensor is not None:
        _require_aligned(rank_tensor, "rank", 8)

    mutable_bufs: list[tuple[str, torch.Tensor]] = [("output", output)]
    if stage is not None:
        mutable_bufs.append(("stage", stage))
    read_only_bufs: list[tuple[str, torch.Tensor]] = [
        ("packed", packed),
        ("active", active),
        ("peer_bases", peer_bases),
    ]
    if rank_tensor is not None:
        read_only_bufs.append(("rank", rank_tensor))
    _validate_non_overlapping_buffers(mutable=mutable_bufs, read_only=read_only_bufs)

    return stage_arg, rank_tensor, rank_val


def published_candidate_exchange(
    packed: torch.Tensor,
    active: torch.Tensor,
    peer_bases: torch.Tensor,
    output: torch.Tensor,
    *,
    rank: int | torch.Tensor,
    layout: PublishedBufferLayout,
    stage: torch.Tensor | None = None,
    dependencies: Sequence[torch.Tensor] = (),
    expected_rank: int | None = None,
) -> None:
    """Execute posted-write TP candidate gather, exact ordered top-K, and replication."""
    stage_arg, rank_tensor, rank_val = _validate_candidate_exchange(
        packed,
        active,
        peer_bases,
        output,
        rank=rank,
        layout=layout,
        stage=stage,
        expected_rank=expected_rank,
        require_cuda=True,
    )
    _posted_candidate_exchange_op(
        packed, active, peer_bases, output, stage_arg, list(dependencies),
        rank_tensor, rank_val, layout.world,
        layout.p1_off0, layout.p1_off1,
        layout.p2_off0, layout.p2_off1,
        layout.meta_off0, layout.meta_off1,
        layout.p2_len_off0, layout.p2_len_off1,
        layout.cand_p1_seq_off, layout.cand_p2_seq_off, layout.cand_step_off,
        layout.cand_arr_p1_off, layout.cand_arr_p2_off,
    )


@torch.library.custom_op(
    "b12x::posted_dedup_stage",
    mutates_args=(
        "record_slab",
        "out_pages",
        "dedup_ctrl",
        "cache_map",
        "winner_pos",
        "block_counts",
        "block_owner_counts",
        "new_tokens",
        "stage",
    ),
)
def _posted_dedup_stage_op(
    local_cache: torch.Tensor,
    table: torch.Tensor,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    end_tensor: torch.Tensor,
    record_slab: torch.Tensor,
    out_pages: torch.Tensor,
    peer_bases: torch.Tensor,
    dedup_ctrl: torch.Tensor,
    cache_map: torch.Tensor,
    winner_pos: torch.Tensor,
    block_counts: torch.Tensor,
    block_owner_counts: torch.Tensor,
    new_tokens: torch.Tensor,
    stage: torch.Tensor,
    dependencies: list[torch.Tensor],
    rank_tensor: torch.Tensor | None,
    rank: int,
    world: int,
    page_size: int,
    page_stride_bytes: int,
    capacity: int,
    record_bytes: int,
    chunk_cap: int,
    stage_off: int,
    seq_a_off: int,
    seq_b_off: int,
    can_send_off: int,
    stage_step_off: int,
    stage_arr_off: int,
    first: bool,
) -> None:
    rows, topk = tokens.shape
    total = rows * topk
    num_blocks = (total + 511) // 512
    max_tokens = int(cache_map.numel())
    table_row = table[0] if table.ndim == 2 else table
    table_width = int(table_row.numel())
    num_physical_pages = int(local_cache.shape[0])
    rank_ptr = _ptr(rank_tensor) if rank_tensor is not None else _u64(0)
    funcs = prepare_posted_kernels(tokens.device)
    stream = int(torch.cuda.current_stream(tokens.device).cuda_stream)

    _launch(
        funcs["dedup_begin"],
        (1, 1, 1),
        (32, 1, 1),
        stream,
        [_ptr(dedup_ctrl), _ptr(end_tensor), rank_ptr, _u32(rank), _u32(capacity), _u32(world), _u32(int(first)), _u32(num_blocks)],
    )
    _launch(
        funcs["dedup_claim_and_prefix_pages"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(out_pages), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _u32(rows), _u32(topk), _u64(max_tokens),
        ],
    )
    _launch(
        funcs["dedup_count_blocks"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _ptr(block_counts),
            _u32(rows), _u32(topk), _u64(max_tokens), _u32(0),
        ],
    )
    _launch(
        funcs["dedup_scan_and_check_overflow"],
        (1, 1, 1),
        (32, 1, 1),
        stream,
        [_ptr(dedup_ctrl), _ptr(block_counts), _u32(capacity), _u32(0)],
    )
    # No-op (<0.5 us) unless cumulative slices overflow capacity and reset epoch cleanly on GPU.
    _launch(
        funcs["dedup_reclaim_on_reset"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _u32(rows), _u32(topk), _u64(max_tokens),
        ],
    )
    _launch(
        funcs["dedup_count_blocks"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _ptr(block_counts),
            _u32(rows), _u32(topk), _u64(max_tokens), _u32(1),
        ],
    )
    _launch(
        funcs["dedup_scan_and_check_overflow"],
        (1, 1, 1),
        (32, 1, 1),
        stream,
        [_ptr(dedup_ctrl), _ptr(block_counts), _u32(capacity), _u32(1)],
    )
    _launch(
        funcs["dedup_bucket_count_owners"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _ptr(block_owner_counts),
            _u32(rows), _u32(topk), _u32(world), _u64(max_tokens),
        ],
    )
    _launch(
        funcs["dedup_scan_owner_offsets"],
        (1, 1, 1),
        (32, 1, 1),
        stream,
        [_ptr(dedup_ctrl), _ptr(block_owner_counts), _u32(world)],
    )
    _launch(
        funcs["dedup_commit_bucketed_tokens"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(winner_pos), _ptr(block_owner_counts), _ptr(new_tokens),
            _u32(rows), _u32(topk), _u32(world), _u64(max_tokens),
        ],
    )
    _launch(
        funcs["dedup_remap_pages"],
        (num_blocks, 1, 1),
        (512, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(tokens), _ptr(counts), _ptr(end_tensor),
            _ptr(cache_map), _ptr(out_pages), _u32(rows), _u32(topk), _u64(max_tokens),
        ],
    )
    _launch(
        funcs["posted_stage_records"],
        (world, 1, 1),
        (256, 1, 1),
        stream,
        [
            _ptr(dedup_ctrl), _ptr(local_cache), _ptr(table_row), _ptr(new_tokens),
            _ptr(record_slab), _ptr(peer_bases), _ptr(end_tensor),
            rank_ptr, _u32(rank), _u32(world), _u32(page_size),
            _u32(table_width), _u32(num_physical_pages),
            _u64(page_stride_bytes), _u32(record_bytes), _u32(chunk_cap),
            _u64(stage_off), _u64(seq_a_off), _u64(seq_b_off),
            _u64(can_send_off), _u64(stage_step_off), _u64(stage_arr_off),
        ],
    )


@_posted_dedup_stage_op.register_fake
def _posted_dedup_stage_fake(*args, **kwargs) -> None:
    return


def _validate_dedup_stage(
    local_cache: torch.Tensor,
    table: torch.Tensor,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    end_tensor: torch.Tensor,
    record_slab: torch.Tensor,
    out_pages: torch.Tensor,
    peer_bases: torch.Tensor,
    *,
    dedup_ctrl: torch.Tensor,
    cache_map: torch.Tensor,
    winner_pos: torch.Tensor,
    block_counts: torch.Tensor,
    block_owner_counts: torch.Tensor,
    new_tokens: torch.Tensor,
    rank: int | torch.Tensor,
    layout: PublishedBufferLayout,
    page_size: int,
    capacity: int,
    record_bytes: int = RECORD_BYTES,
    stage: torch.Tensor | None = None,
    expected_rank: int | None = None,
    require_cuda: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, int, int]:
    if record_bytes != RECORD_BYTES:
        raise ValueError(f"record_bytes must be {RECORD_BYTES}, got {record_bytes}")
    if page_size <= 0:
        raise ValueError(f"page_size must be positive, got {page_size}")
    if capacity <= 0 or capacity > _MAX_DEDUP_SLOTS:
        raise ValueError(f"capacity={capacity} must be in [1, {_MAX_DEDUP_SLOTS}]")
    if layout.world <= 0 or layout.world > _MAX_EXCHANGE_WORLD:
        raise ValueError(f"world={layout.world} must be in [1, {_MAX_EXCHANGE_WORLD}]")
    if layout.record_stage_chunk_records <= 0:
        raise ValueError("layout.record_stage_chunk_records must be positive")

    _validate_tensor(tokens, "tokens", ndim=2, dtypes=(torch.int32,))
    if require_cuda and not tokens.is_cuda:
        raise ValueError("tokens must be on a CUDA device")
    device = tokens.device
    rows, topk = tokens.shape
    if rows <= 0 or topk <= 0:
        raise ValueError(f"tokens shape {(rows, topk)} must be positive")
    total = rows * topk
    if total > _MAX_DEDUP_SLOTS:
        raise ValueError(f"rows*topk ({total}) exceeds 20-bit slot bound {_MAX_DEDUP_SLOTS}")
    if total > capacity:
        raise ValueError(f"rows*topk ({total}) exceeds slab capacity ({capacity})")

    _validate_tensor(local_cache, "local_cache", ndim=3, device=device, contiguous=False)
    elem_bytes = local_cache.element_size()
    if (
        local_cache.shape[1] != page_size
        or local_cache.shape[2] * elem_bytes != record_bytes
        or local_cache.stride(-1) != 1
        or local_cache.stride(1) * elem_bytes != record_bytes
        or local_cache.stride(0) * elem_bytes < page_size * record_bytes
    ):
        raise ValueError(
            f"local_cache must have shape [pages, {page_size}, {record_bytes // elem_bytes}] with contiguous {record_bytes}B record rows"
        )
    page_stride_bytes = local_cache.stride(0) * elem_bytes
    if page_stride_bytes % 4 != 0:
        raise ValueError(f"local_cache page_stride_bytes ({page_stride_bytes}) must be 4-byte aligned")

    _validate_tensor(table, "table", ndim=(1, 2), dtypes=(torch.int32,), device=device, contiguous=False)
    if table.ndim == 2 and table.shape[0] < 1:
        raise ValueError("2D table must have at least 1 row")
    table_row = table[0] if table.ndim == 2 else table
    if not table_row.is_contiguous() or table_row.numel() <= 0:
        raise ValueError("table row must be non-empty and contiguous")

    _validate_tensor(counts, "counts", ndim=1, dtypes=(torch.int32,), device=device)
    if counts.shape[0] != rows:
        raise ValueError(f"counts must have length {rows}, got {counts.shape[0]}")
    _validate_tensor(end_tensor, "end_tensor", ndim=(0, 1), dtypes=(torch.int64,), device=device)
    if end_tensor.numel() != 1:
        raise ValueError("end_tensor must contain exactly 1 element")

    _validate_tensor(record_slab, "record_slab", ndim=2, device=device)
    if record_slab.shape[0] < capacity or record_slab.shape[1] * record_slab.element_size() != record_bytes:
        raise ValueError(
            f"record_slab must hold at least {capacity} records of {record_bytes} bytes, got shape {tuple(record_slab.shape)}"
        )
    _validate_tensor(out_pages, "out_pages", ndim=2, dtypes=(torch.int32,), device=device)
    if tuple(out_pages.shape) != (rows, topk):
        raise ValueError(f"out_pages must have shape {(rows, topk)}, got {tuple(out_pages.shape)}")
    _validate_tensor(peer_bases, "peer_bases", ndim=1, dtypes=(torch.int64, torch.uint64), device=device)
    if peer_bases.shape[0] < layout.world:
        raise ValueError(f"peer_bases must have at least {layout.world} entries")

    _validate_tensor(dedup_ctrl, "dedup_ctrl", ndim=1, dtypes=(torch.int32,), device=device)
    if dedup_ctrl.numel() < 64:
        raise ValueError("dedup_ctrl must have at least 64 int32 entries")
    _validate_tensor(cache_map, "cache_map", ndim=1, dtypes=(torch.int64,), device=device)
    _validate_tensor(winner_pos, "winner_pos", ndim=1, dtypes=(torch.int64,), device=device)
    if cache_map.numel() <= 0 or cache_map.shape != winner_pos.shape:
        raise ValueError("cache_map and winner_pos must be non-empty with identical shapes")

    num_blocks = (total + 511) // 512
    _validate_tensor(block_counts, "block_counts", ndim=1, dtypes=(torch.int32,), device=device)
    if block_counts.numel() < num_blocks:
        raise ValueError(f"block_counts must have at least {num_blocks} entries")
    _validate_tensor(block_owner_counts, "block_owner_counts", ndim=1, dtypes=(torch.int32,), device=device)
    if block_owner_counts.numel() < num_blocks * layout.world:
        raise ValueError(f"block_owner_counts must have at least {num_blocks * layout.world} entries")
    _validate_tensor(new_tokens, "new_tokens", ndim=1, dtypes=(torch.int32,), device=device)
    if new_tokens.numel() < total:
        raise ValueError(f"new_tokens must have at least {total} entries")

    if stage is not None:
        _validate_tensor(stage, "stage", ndim=1, dtypes=(torch.uint8,), device=device)
        if stage.numel() < layout.total_bytes:
            raise ValueError(f"stage must have at least {layout.total_bytes} bytes")
        stage_arg = stage
    else:
        stage_arg = tokens.new_empty(0, dtype=torch.uint8)

    rank_tensor, rank_val = _resolve_rank(
        rank, layout.world, device, expected_rank=expected_rank
    )

    _require_aligned(dedup_ctrl, "dedup_ctrl", 8)
    if stage is not None:
        _require_aligned(stage, "stage", 16)
    _require_aligned(peer_bases, "peer_bases", 8)
    _require_aligned(cache_map, "cache_map", 8)
    _require_aligned(winner_pos, "winner_pos", 8)
    _require_aligned(end_tensor, "end_tensor", 8)
    if rank_tensor is not None:
        _require_aligned(rank_tensor, "rank", 8)
    _require_aligned(table_row, "table", 4)
    _require_aligned(counts, "counts", 4)
    _require_aligned(tokens, "tokens", 4)
    _require_aligned(out_pages, "out_pages", 4)
    _require_aligned(new_tokens, "new_tokens", 4)
    _require_aligned(block_counts, "block_counts", 4)
    _require_aligned(block_owner_counts, "block_owner_counts", 4)
    _require_aligned(local_cache, "local_cache", 4)
    _require_aligned(record_slab, "record_slab", 4)

    mutable_bufs: list[tuple[str, torch.Tensor]] = [
        ("record_slab", record_slab),
        ("out_pages", out_pages),
        ("dedup_ctrl", dedup_ctrl),
        ("cache_map", cache_map),
        ("winner_pos", winner_pos),
        ("block_counts", block_counts),
        ("block_owner_counts", block_owner_counts),
        ("new_tokens", new_tokens),
    ]
    if stage is not None:
        mutable_bufs.append(("stage", stage))
    read_only_bufs: list[tuple[str, torch.Tensor]] = [
        ("local_cache", local_cache),
        ("table", table_row),
        ("tokens", tokens),
        ("counts", counts),
        ("end_tensor", end_tensor),
        ("peer_bases", peer_bases),
    ]
    if rank_tensor is not None:
        read_only_bufs.append(("rank", rank_tensor))
    _validate_non_overlapping_buffers(mutable=mutable_bufs, read_only=read_only_bufs)

    return stage_arg, rank_tensor, rank_val, page_stride_bytes


def posted_dedup_stage_records(
    local_cache: torch.Tensor,
    table: torch.Tensor,
    tokens: torch.Tensor,
    counts: torch.Tensor,
    end_tensor: torch.Tensor,
    record_slab: torch.Tensor,
    out_pages: torch.Tensor,
    peer_bases: torch.Tensor,
    *,
    dedup_ctrl: torch.Tensor,
    cache_map: torch.Tensor,
    winner_pos: torch.Tensor,
    block_counts: torch.Tensor,
    block_owner_counts: torch.Tensor,
    new_tokens: torch.Tensor,
    rank: int | torch.Tensor,
    layout: PublishedBufferLayout,
    page_size: int,
    capacity: int,
    first: bool,
    record_bytes: int = RECORD_BYTES,
    stage: torch.Tensor | None = None,
    dependencies: Sequence[torch.Tensor] = (),
    expected_rank: int | None = None,
) -> None:
    """Execute dynamic GPU prefix (<=capacity) or deduplicated (>capacity) posted P2P staging."""
    stage_arg, rank_tensor, rank_val, page_stride_bytes = _validate_dedup_stage(
        local_cache,
        table,
        tokens,
        counts,
        end_tensor,
        record_slab,
        out_pages,
        peer_bases,
        dedup_ctrl=dedup_ctrl,
        cache_map=cache_map,
        winner_pos=winner_pos,
        block_counts=block_counts,
        block_owner_counts=block_owner_counts,
        new_tokens=new_tokens,
        rank=rank,
        layout=layout,
        page_size=page_size,
        capacity=capacity,
        record_bytes=record_bytes,
        stage=stage,
        expected_rank=expected_rank,
        require_cuda=True,
    )
    _posted_dedup_stage_op(
        local_cache, table, tokens, counts, end_tensor,
        record_slab, out_pages, peer_bases,
        dedup_ctrl, cache_map, winner_pos, block_counts, block_owner_counts, new_tokens,
        stage_arg, list(dependencies),
        rank_tensor, rank_val, layout.world, page_size, page_stride_bytes, capacity,
        record_bytes, layout.record_stage_chunk_records,
        layout.record_stage_offset, layout.stage_seq_a_off, layout.stage_seq_b_off,
        layout.stage_can_send_off, layout.stage_step_off, layout.stage_arr_done_off,
        first,
    )


__all__ = [
    "DedupSliceResult",
    "DedupSliceState",
    "PublishedBufferLayout",
    "RECORD_BYTES",
    "build_published_layout",
    "deduplicate_slice_tokens_reference",
    "ordered_topk_reference",
    "posted_dedup_stage_records",
    "prepare_posted_kernels",
    "published_candidate_exchange",
    "sm89_slow_links_avoided",
    "twin_link_schedule",
]
