"""CPU contract tests for SM89 W4A8 canonical_presplit fail-closed guards.

Exercises the SM89 W4A8 weight-pack rejection across preparation,
compile_fused_moe, _sm89_launches, _w4a8_prepared_dict and both
b12x_moe_fp4 dispatch branches, plus pack metadata preservation.
"""

from __future__ import annotations

import pytest
import torch


def test_sm89_w4a8_moe_rejects_canonical_presplit_weight_pack(monkeypatch):
    """Defense-in-depth: SM89 W4A8 MoE preparation, compile_fused_moe, _sm89_launches, _w4a8_prepared_dict, and b12x_moe_fp4 fail closed on canonical_presplit."""
    from contextlib import nullcontext
    from types import SimpleNamespace

    from b12x.moe._shared.kernels import w4a8_sm89
    from b12x.moe.fused_moe import _impl, _preparation

    # 1. _w4a8_prepared_dict preserves weight_pack/n64_repack metadata and _w4a8_weight_pack_of resolves both aliases.
    t_u8 = torch.zeros((2, 64, 32), dtype=torch.uint8)
    prepared_obj = _impl._PreparedW4A8Weights(
        w13_rp=t_u8,
        w13_sfb=t_u8,
        w2_rp=t_u8,
        w2_sfb=t_u8,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        params_dtype=torch.bfloat16,
        w13_layout="w31",
        n64_repack=True,
        weight_pack="canonical_presplit",
    )
    prepared_dict = _impl._w4a8_prepared_dict(prepared_obj)
    assert prepared_dict["weight_pack"] == "canonical_presplit"
    assert prepared_dict["n64_repack"] is True
    assert _impl._w4a8_weight_pack_of(prepared_dict) == "canonical_presplit"

    alias_obj = SimpleNamespace(
        w13_rp=t_u8,
        w13_sfb=t_u8,
        w2_rp=t_u8,
        w2_sfb=t_u8,
        w4a8_weight_pack="canonical_presplit",
    )
    alias_dict = _impl._w4a8_prepared_dict(alias_obj)
    assert alias_dict["weight_pack"] == "canonical_presplit"
    assert _impl._w4a8_weight_pack_of(alias_obj) == "canonical_presplit"
    assert _impl._w4a8_weight_pack_of(alias_dict) == "canonical_presplit"

    raw_alias_dict = {
        "w13_rp": t_u8,
        "w13_sfb": t_u8,
        "w2_rp": t_u8,
        "w2_sfb": t_u8,
        "w4a8_weight_pack": "canonical_presplit",
    }
    norm_alias_dict = _impl._w4a8_prepared_dict(raw_alias_dict)
    assert norm_alias_dict["weight_pack"] == "canonical_presplit"
    assert "weight_pack" not in raw_alias_dict  # input dict is not mutated
    assert _impl._w4a8_weight_pack_of(raw_alias_dict) == "canonical_presplit"

    with pytest.raises(ValueError, match="conflicting W4A8 weight_pack metadata"):
        _impl._w4a8_weight_pack_of(
            {"weight_pack": "standard", "w4a8_weight_pack": "canonical_presplit"}
        )

    # 2. _prepare_w4a8_from_e8m0_source fails closed on sm89_unpadded=True + canonical_presplit.
    dummy_u8 = torch.zeros((1, 64, 32), dtype=torch.uint8)
    dummy_f32 = torch.ones((1,), dtype=torch.float32)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE preparation only supports"):
        _impl._prepare_w4a8_from_e8m0_source(
            w1_fp4=dummy_u8,
            w1_blockscale=dummy_u8,
            w1_global_scale=dummy_f32,
            w2_fp4=dummy_u8,
            w2_blockscale=dummy_u8,
            w2_global_scale=dummy_f32,
            activation="silu",
            params_dtype=torch.bfloat16,
            source_format="fp4_e8m0_k32",
            w13_layout="w31",
            weight_pack="canonical_presplit",
            sm89_unpadded=True,
        )

    # 3. _sm89_launches fails closed on SM89 w4a8_mx + canonical_presplit, allows standard, and is None on SM12x.
    fake_plan = SimpleNamespace(
        device=torch.device("cuda", 0),
        activation="silu",
        dtype=torch.bfloat16,
        quant_mode="w4a8_mx",
        k=5120,
        n=288,
        num_topk=6,
        weight_E=384,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        deterministic_output=False,
        decode_config=SimpleNamespace(csf_inline_scales=True),
    )
    fake_caps = SimpleNamespace(
        max_tokens=32,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        split_fc1_scales=False,
        skip_zero_scatter=False,
        w4a16_fast_math=False,
        output_layout="tokens",
        prequantized_input=False,
        weight_plan=SimpleNamespace(source_format="fp4_e8m0_k32", csf_inline_scales=True),
    )

    monkeypatch.setattr(_impl, "_is_sm89_device", lambda _dev: False)
    assert _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="canonical_presplit") is None

    monkeypatch.setattr(_impl, "_is_sm89_device", lambda _dev: True)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="canonical_presplit")

    compiled_calls = []
    monkeypatch.setattr(w4a8_sm89, "compile_sm89_w4a8_moe", lambda **kw: compiled_calls.append(kw) or "sm89-launch")
    assert _preparation._sm89_launches(fake_plan, fake_caps, w4a8_weight_pack="standard") == "sm89-launch"
    assert len(compiled_calls) == 1

    # 4. Behavioral compile_fused_moe test: verifies w4a8_weight_pack forwarding into _sm89_launches.
    fake_scratch = SimpleNamespace(
        launch_plan=SimpleNamespace(
            implementation="micro",
            device=torch.device("cuda", 0),
            activation="silu",
            dtype=torch.bfloat16,
            quant_mode="w4a8_mx",
            k=256,
            n=128,
            num_topk=2,
            weight_E=2,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            deterministic_output=False,
            decode_config=SimpleNamespace(csf_inline_scales=False),
        ),
        full_rotation=False,
        _prewarmed_fused_launches=(),
        _prewarmed_topk_sum_launches=(),
        _mixed_trellis_launches=(),
        _exl3_roofline_launches=(),
        _prewarmed_route_pack_launches=(),
    )
    fake_compile_caps = SimpleNamespace(
        max_tokens=4,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        split_fc1_scales=False,
        skip_zero_scatter=False,
        w4a16_fast_math=False,
        output_layout="token",
        prequantized_input=False,
        weight_plan=SimpleNamespace(source_format="fp4_e8m0_k32", csf_inline_scales=False),
    )
    monkeypatch.setattr(_preparation, "_decode_query", lambda _q: SimpleNamespace(source_format="fp4_e8m0_k32"))
    monkeypatch.setattr(_preparation.MoeDecodeConfig, "from_config", classmethod(lambda cls, _c: SimpleNamespace()))
    monkeypatch.setattr(
        _preparation,
        "plan_b12x_fp4_moe_weights",
        lambda **_kw: SimpleNamespace(source_format="fp4_e8m0_k32"),
    )
    monkeypatch.setattr(_impl, "_m1_fp32_atomic_source", lambda _sf: "unit")
    monkeypatch.setattr(torch.cuda, "device", lambda _ord: nullcontext())
    monkeypatch.setattr(_preparation, "_lower_caps", lambda *_a, **_kw: fake_compile_caps)
    monkeypatch.setattr(_preparation, "plan_tp_moe_scratch", lambda *_a, **_kw: fake_scratch)
    monkeypatch.setattr(_preparation, "_compact_launches", lambda *_a, **_kw: None)
    monkeypatch.setattr(_preparation, "_nvfp4_decode_tc_launches", lambda *_a, **_kw: None)
    monkeypatch.setattr(_preparation, "_program_carriers", lambda *_a, **_kw: ())
    monkeypatch.setattr(_preparation, "attach_programs", lambda obj, *_a: obj)

    compile_fn = getattr(_preparation.compile_fused_moe, "__wrapped__", _preparation.compile_fused_moe)
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        compile_fn(
            query_payload=(),
            config_payload=(),
            weight_payload=(("params_dtype", "bfloat16"), ("w4a8_weight_pack", "canonical_presplit")),
            scale_counts=(1, 1),
            ordinal=0,
            fp32_atomic_source="unit",
        )
    compiled_progs = compile_fn(
        query_payload=(),
        config_payload=(),
        weight_payload=(("params_dtype", "bfloat16"), ("w4a8_weight_pack", "standard")),
        scale_counts=(1, 1),
        ordinal=0,
        fp32_atomic_source="unit",
    )
    assert compiled_progs.sm89 == "sm89-launch"
    assert len(compiled_calls) == 2

    # 5. Behavioral b12x_moe_fp4 runtime dispatch test on BOTH compile (sm89_launches=None) and launch (sm89_launches!=None) branches.
    weight_plan = _impl.plan_b12x_fp4_moe_weights(
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=2,
        hidden_size=256,
        intermediate_size=128,
        w13_layout="w31",
    )

    def _make_binding(weight_pack: str, sm89_launches):
        rep_val = _impl._PreparedW4A8Weights(
            w13_rp=t_u8,
            w13_sfb=t_u8,
            w2_rp=t_u8,
            w2_sfb=t_u8,
            num_experts=2,
            hidden_size=256,
            intermediate_size=128,
            params_dtype=torch.bfloat16,
            w13_layout="w31",
            weight_pack=weight_pack,
        )
        rep = _impl._PreparedWeightRepresentation(
            quant_mode="w4a8_mx",
            layout=_impl.PreparedWeightLayout.QMMA_REPACKED,
            value=rep_val,
        )
        experts = _impl.B12XFP4ExpertWeights(
            plan=weight_plan,
            a1_gscale=torch.ones((1,), dtype=torch.float32),
            w1_fp4=t_u8,
            w1_blockscale=t_u8,
            w1_alphas=torch.ones((2,), dtype=torch.float32),
            a2_gscale=torch.ones((1,), dtype=torch.float32),
            w2_fp4=t_u8,
            w2_blockscale=t_u8,
            w2_alphas=torch.ones((2,), dtype=torch.float32),
            representation=rep,
        )
        t_i32 = torch.zeros((4,), dtype=torch.int32)
        t_f32 = torch.zeros((4,), dtype=torch.float32)
        a = torch.zeros((2, 256), dtype=torch.bfloat16)
        out = torch.zeros((2, 256), dtype=torch.bfloat16)
        exec_plan = SimpleNamespace(
            implementation="micro",
            quant_mode="w4a8_mx",
            state_E=2,
            weight_E=2,
            k=256,
            n=128,
            num_topk=2,
            routed_rows=4,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            activation="silu",
            max_rows=4,
            max_tokens_per_launch=4,
            deterministic_output=False,
            spec=SimpleNamespace(source_format="fp4_e8m0_k32"),
            decode_config=SimpleNamespace(csf_inline_scales=False, nvfp4_decode_tc=False),
        )
        return _impl.TPMoEFP4Binding(
            output_layout="token",
            a=a,
            experts=experts,
            topk_weights=torch.full((2, 2), 0.5, dtype=torch.float32),
            topk_ids=torch.zeros((2, 2), dtype=torch.int32),
            implementation="micro",
            state_E=2,
            weight_E=2,
            max_rows=4,
            k=256,
            n=128,
            num_topk=2,
            device=torch.device("cpu"),
            dtype=torch.bfloat16,
            execution_plan=exec_plan,
            output=out,
            sm89_launches=sm89_launches,
            quant_mode="w4a8_mx",
            row_counts=t_i32,
            token_map=t_i32,
            token_weights=t_f32,
            packed_input=t_u8,
            packed_input_scale=t_u8,
            barrier_count=t_i32,
            barrier_epoch=t_i32,
            routed_rows_capacity=4,
            active_expert_count=t_i32,
            weight_expert_ids=t_i32,
            global_to_local_expert=t_i32,
            compact_topk_ids=t_i32,
            micro_intermediate=torch.zeros((4, 128), dtype=torch.bfloat16),
        )

    monkeypatch.setattr(_impl, "current_cuda_stream", lambda: 0)
    monkeypatch.setattr(_impl, "_sm89_before_launch", lambda *_a, **_kw: None)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    launch_calls = []
    monkeypatch.setattr(
        w4a8_sm89,
        "launch_sm89_w4a8_moe",
        lambda **kw: launch_calls.append(kw) or kw["output"],
    )

    # Compile branch (sm89_launches=None): canonical_presplit fails closed before compile_sm89_w4a8_moe.
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _impl.b12x_moe_fp4(binding=_make_binding("canonical_presplit", None))
    assert len(compiled_calls) == 2
    assert len(launch_calls) == 0

    # Precompiled launch branch (sm89_launches!=None): canonical_presplit fails closed before launch_sm89_w4a8_moe.
    with pytest.raises(ValueError, match="SM89 W4A8 MoE kernels only support"):
        _impl.b12x_moe_fp4(binding=_make_binding("canonical_presplit", "precompiled-sm89"))
    assert len(launch_calls) == 0

    # Standard pack succeeds through both compile+launch and precompiled launch branches.
    res_compile = _impl.b12x_moe_fp4(binding=_make_binding("standard", None))
    assert res_compile.shape == (2, 256)
    assert len(compiled_calls) == 3
    assert len(launch_calls) == 1

    res_precompiled = _impl.b12x_moe_fp4(binding=_make_binding("standard", "precompiled-sm89"))
    assert res_precompiled.shape == (2, 256)
    assert len(launch_calls) == 2
