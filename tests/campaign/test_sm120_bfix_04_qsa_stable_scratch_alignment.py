"""SM120-BFIX-04: QSA stable top-k scratch must place 16-byte buffers first.

Upstream local-inference-lab/flashinfer PR #514.  CPU-only contract test drives
the real ``_qsa_decode_impl`` scratch-view layout up to the first kernel launch
and checks:
1. ``stable_values`` / ``stable_ids`` start on 16-byte boundaries for odd/even
   workspace rows and stable-topk block counts;
2. the materialized ``qsa.scratch`` spec requires 16-byte alignment and rejects
   an unaligned caller-owned slice.
"""

from __future__ import annotations

import math

import pytest
import torch

import b12x.attention.qsa._contract as contract
from b12x._lib.scratch import scratch_tensor
from b12x.attention.qsa._tuning import QsaConfig
from b12x.preparation import FrozenMapping


def _fake_cpu_caps(*, max_q_rows: int, max_seq_len: int) -> contract.Caps:
    # Caps.__post_init__ rejects CPU devices for real plans, but the scratch
    # layout/materialization helpers are pure host arithmetic.  Build a frozen
    # instance bypassing only that CUDA-device check.
    caps = object.__new__(contract.Caps)
    attrs = dict(
        device=torch.device("cpu"),
        max_batch=1,
        max_raw_state_slots=1,
        max_q_rows=max_q_rows,
        max_seq_len=max_seq_len,
        num_main_cache_pages=4,
        num_compressed_cache_pages=4,
        main_page_size=32,
        compressed_page_size=8,
        max_speculative_tokens=0,
        q_heads=6,
        kv_heads=1,
        head_dim=256,
        index_heads=1,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        compress_ratio=4,
        budget=2048,
        position_axes=1,
        mrope_sections=None,
        mrope_interleaved=False,
        rms_norm_eps=1e-6,
        dtype=torch.bfloat16,
        kv_dtype=None,
        kv_format=None,
        dcp_size=1,
        dcp_rank=0,
        cp_kv_cache_interleave_size=1,
        attention_splits=0,
        score_workspace_bytes=None,
    )
    for key, value in attrs.items():
        object.__setattr__(caps, key, value)
    return caps


def _capture_stable_views(monkeypatch, caps: contract.Caps):
    layout, scg, sww, nsc, msrp, wqr = contract._scratch_layout(
        caps, split_cta_cap=0
    )
    rows = int(caps.max_q_rows)
    index_query = torch.empty((rows, 1, 128), dtype=torch.bfloat16)
    raw_index_key = torch.empty((4, 128), dtype=torch.bfloat16)
    request_ids = torch.empty((rows,), dtype=torch.int32)
    query_positions = torch.empty((rows,), dtype=torch.int64)
    rope_positions = torch.empty((rows, 1), dtype=torch.int64)
    sequence_lengths = torch.empty((1,), dtype=torch.int32)
    query_start_loc = torch.empty((2,), dtype=torch.int32)
    num_accepted_tokens = torch.empty((1,), dtype=torch.int32)
    is_prefilling = torch.empty((1,), dtype=torch.bool)
    scratch = torch.empty(layout.total_nbytes, dtype=torch.uint8)
    main_k = torch.empty((4, 32, 1, 256), dtype=torch.bfloat16)
    main_v = torch.empty_like(main_k)
    main_block_table = torch.empty((1, 2), dtype=torch.int32)
    compressed = torch.empty((4, 8, 128), dtype=torch.bfloat16)
    compressed_table = torch.empty((1, 2), dtype=torch.int32)
    raw_k_ring = torch.empty((1, 4, 128), dtype=torch.bfloat16)
    raw_logical = torch.empty((1, 4), dtype=torch.int64)
    raw_rope = torch.empty((1, 4, 1), dtype=torch.int64)
    raw_interval = torch.empty((1, 4), dtype=torch.int64)
    raw_slots = torch.empty((1,), dtype=torch.int32)
    norm_q = torch.empty((128,), dtype=torch.bfloat16)
    norm_k = torch.empty((128,), dtype=torch.bfloat16)
    rope_cos = torch.empty((1, 128), dtype=torch.bfloat16)
    rope_sin = torch.empty((1, 128), dtype=torch.bfloat16)
    output = torch.empty((rows, 6, 256), dtype=torch.float32)
    selected = torch.empty((rows, 3008), dtype=torch.int32)

    calls: list[tuple[int, tuple[int, ...], torch.dtype]] = []
    original_view = contract._scratch_view

    class _StopAfterScratchViews(Exception):
        pass

    def _recording_view(storage, *, offset_bytes, shape, dtype):
        calls.append((int(offset_bytes), tuple(shape), dtype))
        # Stop at the first non-topk partial-output view before any launch.
        if len(shape) == 3 and shape[1] == 6 and dtype is torch.float32:
            raise _StopAfterScratchViews
        return original_view(storage, offset_bytes=offset_bytes, shape=shape, dtype=dtype)

    monkeypatch.setattr(contract, "_scratch_view", _recording_view)
    try:
        contract._qsa_decode_impl(
            query=None,
            index_query=index_query,
            raw_index_key=raw_index_key,
            request_ids=request_ids,
            query_positions=query_positions,
            rope_positions=rope_positions,
            sequence_lengths=sequence_lengths,
            query_start_loc=query_start_loc,
            num_accepted_tokens=num_accepted_tokens,
            is_prefilling=is_prefilling,
            scratch=scratch,
            main_k_cache=main_k,
            main_v_cache=main_v,
            k_descale=None,
            v_descale=None,
            main_block_table=main_block_table,
            compressed_k_cache=compressed,
            compressed_block_table=compressed_table,
            raw_k_ring=raw_k_ring,
            raw_logical_positions=raw_logical,
            raw_rope_positions=raw_rope,
            raw_interval_start_positions=raw_interval,
            raw_state_slot_ids=raw_slots,
            index_q_norm_weight=norm_q,
            index_k_norm_weight=norm_k,
            rope_cos=rope_cos,
            rope_sin=rope_sin,
            output=output,
            selected_positions=selected,
            sparse_gqa_direct_kv_warps=4,
            max_seq_len=int(caps.max_seq_len),
            max_speculative_tokens=0,
            compress_ratio=4,
            budget=2048,
            index_rotary_dim=64,
            mrope_section_0=0,
            mrope_section_1=0,
            mrope_section_2=0,
            mrope_interleaved=False,
            rms_norm_eps=1e-6,
            score_chunk_groups=scg,
            score_workspace_width=sww,
            num_score_chunks=nsc,
            max_split_row_product=msrp,
            workspace_q_rows=wqr,
            prepared_query_offset_bytes=layout.prepared_query_offset_bytes,
            score_offset_bytes=layout.score_offset_bytes,
            eligible_counts_offset_bytes=layout.eligible_counts_offset_bytes,
            merge_lengths_offset_bytes=layout.merge_lengths_offset_bytes,
            topk_values_offset_bytes=layout.topk_values_offset_bytes,
            topk_indices_offset_bytes=layout.topk_indices_offset_bytes,
            topk_values_b_offset_bytes=layout.topk_values_b_offset_bytes,
            topk_indices_b_offset_bytes=layout.topk_indices_b_offset_bytes,
            topk_offset_bytes=layout.topk_offset_bytes,
            partial_output_offset_bytes=layout.partial_output_offset_bytes,
            partial_lse_offset_bytes=layout.partial_lse_offset_bytes,
            output_lse_offset_bytes=layout.output_lse_offset_bytes,
            programs=None,
            cache_only=True,
        )
    except _StopAfterScratchViews:
        pass
    return layout, calls


@pytest.mark.parametrize(
    "rows,max_seq_len,expected_blocks",
    [(1, 64, 1), (2, 64, 1), (3, 64, 1), (1, 4096, 2), (1, 6144, 3)],
)
def test_qsa_stable_topk_scratch_is_16b_aligned(
    monkeypatch, rows: int, max_seq_len: int, expected_blocks: int
) -> None:
    caps = _fake_cpu_caps(max_q_rows=rows, max_seq_len=max_seq_len)
    layout, calls = _capture_stable_views(monkeypatch, caps)
    group_budget = 512
    _, _, sww, _, _, _ = contract._scratch_layout(caps, split_cta_cap=0)
    assert math.ceil(sww / 512) == expected_blocks

    stable_region = [
        (offset, shape, dtype)
        for offset, shape, dtype in calls
        if offset >= layout.topk_offset_bytes
        and shape == (rows, group_budget)
    ]
    float_views = [(off, shape, dt) for off, shape, dt in stable_region if dt is torch.float32]
    int_views = [(off, shape, dt) for off, shape, dt in stable_region if dt is torch.int32]
    assert len(float_views) == 1, calls
    assert len(int_views) == 1, calls
    stable_values_offset = float_views[0][0]
    stable_ids_offset = int_views[0][0]
    assert stable_values_offset % 16 == 0, (
        f"stable_values offset {stable_values_offset} is not 16-byte aligned"
    )
    assert stable_ids_offset % 16 == 0, (
        f"stable_ids offset {stable_ids_offset} is not 16-byte aligned"
    )
    # Both 16-byte buffers are placed first in the top-k carry region.
    assert stable_values_offset == layout.topk_offset_bytes
    assert stable_ids_offset == (
        stable_values_offset + rows * group_budget * torch.float32.itemsize
    )


def test_qsa_scratch_spec_requires_and_rejects_alignment() -> None:
    caps = _fake_cpu_caps(max_q_rows=1, max_seq_len=64)
    state = contract._materialize(
        caps, FrozenMapping(), QsaConfig(backend="cutedsl")
    )
    (spec,) = state.scratch_specs()
    assert spec.alignment == 16
    storage = torch.empty(spec.nbytes + 32, dtype=torch.uint8)
    # Aligned caller-owned slice is accepted.
    scratch_tensor(storage[16:], (spec,), owner="qsa")
    with pytest.raises(ValueError, match="16-byte aligned"):
        scratch_tensor(storage[8:], (spec,), owner="qsa")
