"""Unit and tuning-contract tests for EXL3 2.5 bpw MUL1 MXFP8 prefill wiring."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from b12x.moe._shared.kernels.exl3_mul1_mxfp8_launch import (
    exl3_mul1_mxfp8_eligible,
    exl3_mul1_mxfp8_scratch_geometry,
)
from b12x.moe.fused_moe._tuning import (
    MoeDecodeConfig,
    MoeDecodeQuery,
    TUNING,
    _exl3_mul1_mxfp8_tunable,
    validate_moe_decode_config,
)
from b12x.preparation import DeviceIdentity, FrozenMapping


SM121 = DeviceIdentity(
    vendor="nvidia",
    product_name="NVIDIA GB10",
    compute_capability=(12, 1),
    sm_count=48,
)


def _mul1_query(*, num_tokens: int = 4096, **overrides) -> MoeDecodeQuery:
    top_k = overrides.pop("top_k", 6)
    base = dict(
        num_tokens=num_tokens,
        routed_rows=num_tokens * top_k,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        top_k=top_k,
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        io_dtype="bfloat16",
        activation="silu",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        route_num_experts=384,
        route_logits_dtype="float32",
        source_format="b12x_trellis",
        swiglu_limit=10.0,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        w13_layout="w31",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({"w4a16_mul1_mxfp8": True}),
        autotune_effort="default",
        trellis_bits=2.5,
        trellis_tile_config=(64, 128, 64, 128),
        intermediate_hadamard=False,
        trellis_codebook="mul1",
        trellis_rate_granularity="uniform",
        trellis_pair_kinds=None,
    )
    base.update(overrides)
    return MoeDecodeQuery(**base)


def _mxfp8_cfg() -> MoeDecodeConfig:
    return MoeDecodeConfig(
        backend="w4a16",
        route_planner="internal",
        max_active_clusters=None,
        w4a16_route_mode="packed",
        w4a16_tile_config=None,
        w4a16_block_size_m=None,
        w4a16_pipeline_stages=None,
        w4a16_fc1_pipeline_stages=None,
        w4a16_packed_schedule="fused",
        w4a16_small_m_occupancy=1,
        w4a16_mul1_mxfp8=True,
    )


def test_decode_config_mul1_mxfp8_roundtrip_and_backcompat():
    cfg = _mxfp8_cfg()
    encoded = cfg.to_dict()
    assert encoded["w4a16_mul1_mxfp8"] is True
    decoded = MoeDecodeConfig.from_config(FrozenMapping(encoded))
    assert decoded == cfg

    # Older serialized configs omit w4a16_mul1_mxfp8 and default to False.
    legacy = dict(encoded)
    legacy.pop("w4a16_mul1_mxfp8")
    assert MoeDecodeConfig.from_config(FrozenMapping(legacy)).w4a16_mul1_mxfp8 is False

    bad = dict(encoded)
    bad["w4a16_mul1_mxfp8"] = 1
    with pytest.raises(TypeError, match="w4a16_mul1_mxfp8"):
        MoeDecodeConfig.from_config(FrozenMapping(bad))


def test_exl3_mul1_mxfp8_eligibility_and_scratch_geometry():
    kw = dict(
        enabled=True,
        trellis_codebook="mul1",
        trellis_bits=2.5,
        intermediate_hadamard=False,
        activation="silu",
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        dtype=torch.bfloat16,
        hidden_size=5120,
        intermediate_size=1152,
        weight_E=384,
        route_E=384,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        raw_routes=False,
        fast_math=True,
        deterministic_output=False,
        device=None,
    )
    assert exl3_mul1_mxfp8_eligible(**kw) is True
    assert exl3_mul1_mxfp8_eligible(**{**kw, "enabled": False}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "trellis_codebook": "lut_e4m3"}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "trellis_bits": 2}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "trellis_bits": 3.0}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "intermediate_hadamard": True}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "activation": "situ"}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "deterministic_output": True}) is False
    assert exl3_mul1_mxfp8_eligible(**{**kw, "route_E": 192}) is False

    slots, blks, a_w, sf_w, inter_w = exl3_mul1_mxfp8_scratch_geometry(
        capacity_tokens=4096,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
    )
    assert slots % 96 == 0
    assert blks == slots // 96
    assert a_w == slots * (5120 // 4)
    assert sf_w == slots * (5120 // 128)
    assert inter_w == slots * (1152 // 4) + (1152 // 128) * slots


def test_tuning_space_adds_exactly_one_mxfp8_candidate_at_prefill_tokens():
    q_on = _mul1_query(num_tokens=4096)
    q_off = _mul1_query(
        num_tokens=4096,
        controls=FrozenMapping({"w4a16_mul1_mxfp8": False}),
    )
    q_small = _mul1_query(num_tokens=256)

    assert _exl3_mul1_mxfp8_tunable(q_on, SM121) is True
    assert _exl3_mul1_mxfp8_tunable(q_off, SM121) is False
    assert _exl3_mul1_mxfp8_tunable(q_small, SM121) is False

    cands_on = [cfg for _, cfg in TUNING.eligible_plan(q_on, SM121).candidates]
    cands_off = [cfg for _, cfg in TUNING.eligible_plan(q_off, SM121).candidates]
    mx_on = [c for c in cands_on if c.w4a16_mul1_mxfp8]
    mx_off = [c for c in cands_off if c.w4a16_mul1_mxfp8]
    assert len(mx_on) == 1
    assert len(mx_off) == 0
    assert len(cands_on) == len(cands_off) + 1

    # Small tokens never add the MXFP8 candidate.
    cands_small = [cfg for _, cfg in TUNING.eligible_plan(q_small, SM121).candidates]
    assert not any(c.w4a16_mul1_mxfp8 for c in cands_small)

    # Validation accepts the single locked candidate and rejects tile overrides.
    cfg = _mxfp8_cfg()
    validate_moe_decode_config(q_on, cfg, SM121)
    with pytest.raises(ValueError, match="tile/block/stage"):
        validate_moe_decode_config(
            q_on, replace(cfg, w4a16_block_size_m=64), SM121
        )
    with pytest.raises(ValueError, match="eligible"):
        validate_moe_decode_config(q_small, cfg, SM121)
    assert any(k.name == "w4a16_mul1_mxfp8" for k in TUNING.knobs)
