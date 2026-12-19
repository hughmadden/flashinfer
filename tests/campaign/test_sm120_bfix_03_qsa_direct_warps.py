"""SM120-BFIX-03: QSA SM120/SM121 direct sparse-GQA prefill must force 4 KV warps.

Upstream local-inference-lab/flashinfer PR #575.  CPU-only tuning contract.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from b12x.attention.qsa._tuning import QsaConfig, QsaQuery, TUNING
from b12x.preparation import DeviceIdentity


GB10 = DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10")
SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA RTX PRO 6000 Blackwell")
SM120_5090 = DeviceIdentity("nvidia", (12, 0), 170, "NVIDIA GeForce RTX 5090")
NON_BLACKWELL = DeviceIdentity("nvidia", (10, 3), 148, "NVIDIA B300")


def _query(
    *,
    kv_dtype: str = "bfloat16",
    q_heads: int = 24,
    kv_heads: int = 2,
    max_q_rows: int = 65,
    attention_splits: int = 0,
    autotune_effort: str = "default",
) -> QsaQuery:
    kv_is_nvfp4 = kv_dtype in ("nvfp4_4o6k", "nvfp4_4o6kv")
    cache_dtype = "uint8" if kv_is_nvfp4 else kv_dtype
    ranks = {
        "request_ids": ("int32", 1),
        "rope_positions": ("int64", 2),
        "index_query": ("bfloat16", 3),
        "raw_index_key": ("bfloat16", 2),
        "main_k_cache": (cache_dtype, 4),
        "main_v_cache": (cache_dtype, 4),
        "main_block_table": ("int32", 2),
        "compressed_k_cache": ("bfloat16", 3),
        "compressed_block_table": ("int32", 2),
        "raw_k_ring": ("bfloat16", 3),
        "raw_logical_positions": ("int64", 2),
        "raw_rope_positions": ("int64", 3),
        "raw_interval_start_positions": ("int64", 1),
        "raw_state_slot_ids": ("int32", 1),
        "index_q_norm_weight": ("bfloat16", 1),
        "index_k_norm_weight": ("bfloat16", 1),
        "rope_cos": ("bfloat16", 2),
        "rope_sin": ("bfloat16", 2),
    }
    if kv_is_nvfp4:
        ranks["main_k_scales"] = ("uint8", 4)
        ranks["main_v_scales"] = ("uint8", 4)
    return QsaQuery(
        q_dtype="bfloat16",
        kv_dtype=kv_dtype,
        q_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=256,
        index_heads=4,
        index_kv_heads=1,
        index_head_dim=128,
        index_rotary_dim=64,
        main_page_size=3008,
        max_batch=1,
        max_q_rows=max_q_rows,
        max_seq_len=3008,
        max_speculative_tokens=0,
        compress_ratio=4,
        budget=2048,
        position_axes=1,
        mrope_interleaved=False,
        max_raw_state_slots=1,
        num_main_cache_pages=4,
        num_compressed_cache_pages=4,
        compressed_page_size=752,
        mrope_sections=None,
        rms_norm_eps=1e-6,
        attention_splits=attention_splits,
        abi={
            "operands": {
                name: {"dtype": dtype, "strides": (1,) * rank}
                for name, (dtype, rank) in ranks.items()
            }
        },
        autotune_effort=autotune_effort,
    )


@pytest.mark.parametrize("device", [SM120_188, SM120_5090, GB10])
@pytest.mark.parametrize("kv_dtype", ["bfloat16", "float8_e4m3fn"])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
def test_direct_sparse_gqa_prefill_forces_4_kv_warps(
    device: DeviceIdentity, kv_dtype: str, effort: str
) -> None:
    q = _query(kv_dtype=kv_dtype, autotune_effort=effort)
    TUNING.validate_query(q, device)
    default = TUNING.default_config(q, device)
    assert default.sparse_gqa_direct_kv_warps == 4
    expected_cap = 256 if device.compute_capability == (12, 1) else 0
    assert default.sparse_gqa_split_cta_cap == expected_cap
    choices = {cfg for _, cfg in TUNING.choices(q, device)}
    assert default in choices
    assert {cfg.sparse_gqa_direct_kv_warps for cfg in choices} == {4}
    for cfg in choices:
        TUNING.validate_config(q, cfg, device)


@pytest.mark.parametrize("device", [SM120_188, GB10])
@pytest.mark.parametrize("effort", ["off", "default", "audit"])
@pytest.mark.parametrize(
    "query_kwargs,expected_warps",
    [
        (dict(kv_dtype="bfloat16", attention_splits=16), {2}),
        (dict(kv_dtype="nvfp4_4o6kv"), {2}),
        (dict(kv_dtype="nvfp4_4o6k"), {2}),
        (dict(kv_dtype="bfloat16", q_heads=24, kv_heads=1), {2}),
        (dict(kv_dtype="bfloat16", max_q_rows=64), {2}),
    ],
)
def test_non_direct_4warp_configs_keep_legacy_warps(
    device: DeviceIdentity,
    effort: str,
    query_kwargs: dict,
    expected_warps: set[int],
) -> None:
    q = _query(autotune_effort=effort, **query_kwargs)
    default = TUNING.default_config(q, device)
    assert default.sparse_gqa_direct_kv_warps == 2
    choices = {cfg for _, cfg in TUNING.choices(q, device)}
    if effort == "off":
        assert {cfg.sparse_gqa_direct_kv_warps for cfg in choices} == {2}
    else:
        assert {cfg.sparse_gqa_direct_kv_warps for cfg in choices} == {1, 2, 4}


@pytest.mark.parametrize("effort", ["default", "audit"])
def test_split_only_search_remains_unrestricted(effort: str) -> None:
    q = _query(max_q_rows=64, autotune_effort=effort)
    choices = {cfg for _, cfg in TUNING.choices(q, SM120_188)}
    assert {cfg.sparse_gqa_direct_kv_warps for cfg in choices} == {1, 2, 4}


def test_non_blackwell_capability_and_pins_keep_legacy_behavior() -> None:
    q = _query()
    assert TUNING.default_config(q, NON_BLACKWELL).sparse_gqa_direct_kv_warps == 2
    assert {
        cfg.sparse_gqa_direct_kv_warps
        for _, cfg in TUNING.choices(q, NON_BLACKWELL)
    } == {1, 2, 4}
    for warps in (1, 2, 4):
        override = QsaConfig(
            backend="cutedsl",
            sparse_gqa_direct_kv_warps=warps,
            sparse_gqa_split_cta_cap=0,
        )
        assert TUNING.configure(q, device=SM120_188, override=override).pinned == override
    assert TUNING.candidate_contract_version == 8
