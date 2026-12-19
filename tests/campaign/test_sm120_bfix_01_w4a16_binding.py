"""SM120-BFIX-01: W4A16 TPMoEFP4Binding must not pass precomputed_cta_counts twice.

Upstream local-inference-lab/flashinfer PR #542/#543.  CPU regression test
binds a W4A16 TPMoEScratchPlan through both plan.bind and _FusedMoeState.bind.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe.fused_moe import _impl, _preparation


@pytest.mark.parametrize("precomputed_cta_counts", [False, True])
def test_w4a16_scratch_plan_bind_preserves_precomputed_cta_counts(
    precomputed_cta_counts: bool,
) -> None:
    experts_count, hidden_size, intermediate_size = 8, 128, 64
    tokens, top_k = 3, 2
    weights_plan = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16
        ),
        geometry=moe.MoEGeometry(
            num_experts=experts_count,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    weight_plan = weights_plan._impl
    decode_config = moe.MoeDecodeConfig(
        "w4a16", "internal", None, w4a16_route_mode="packed"
    )
    caps = _impl.TPMoEScratchCaps(
        device="cpu",
        weight_plan=weight_plan,
        quant_mode="w4a16",
        decode_config=decode_config,
        max_tokens=4,
        core_token_counts=(4,),
        num_topk=top_k,
        route_num_experts=0,
    )
    plan = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
    scratch = tuple(
        torch.empty(shape, dtype=dtype, device=spec.device)
        for spec, (shape, dtype) in zip(
            plan.scratch_specs(), plan.shapes_and_dtypes(), strict=True
        )
    )
    w1_fp4 = torch.empty(
        (experts_count, 2 * intermediate_size, hidden_size // 2), dtype=torch.uint8
    )
    w1_scale = torch.empty((experts_count, 1, 1), dtype=torch.uint8)
    w1_alpha = torch.ones((experts_count,), dtype=torch.float32)
    w2_fp4 = torch.empty(
        (experts_count, hidden_size, intermediate_size // 2), dtype=torch.uint8
    )
    w2_scale = torch.empty((experts_count, 1, 1), dtype=torch.uint8)
    w2_alpha = torch.ones((experts_count,), dtype=torch.float32)
    payload = SimpleNamespace(
        w13=w1_fp4,
        w13_scale=w1_scale,
        w13_global_scale=w1_alpha,
        w2=w2_fp4,
        w2_scale=w2_scale,
        w2_global_scale=w2_alpha,
        weight_layout="packed",
        scale_format="e4m3_k16",
        num_experts=experts_count,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        params_dtype=torch.bfloat16,
        is_gated=True,
    )
    layout = weight_plan.required_weight_layout("w4a16")
    experts = _impl.B12XFP4ExpertWeights(
        plan=weight_plan,
        a1_gscale=torch.ones((experts_count,), dtype=torch.float32),
        w1_fp4=w1_fp4,
        w1_blockscale=w1_scale,
        w1_alphas=w1_alpha,
        a2_gscale=torch.ones((experts_count,), dtype=torch.float32),
        w2_fp4=w2_fp4,
        w2_blockscale=w2_scale,
        w2_alphas=w2_alpha,
        representation=_impl._PreparedWeightRepresentation(
            quant_mode="w4a16",
            layout=layout,
            value=payload,
        ),
    )
    a = torch.empty((tokens, hidden_size), dtype=torch.bfloat16)
    topk_weights = torch.empty((tokens, top_k), dtype=torch.float32)
    topk_ids = torch.empty((tokens, top_k), dtype=torch.int32)

    direct_binding = plan.bind(
        scratch=scratch,
        a=a,
        experts=experts,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        precomputed_cta_counts=precomputed_cta_counts,
    )
    assert isinstance(direct_binding, _impl.TPMoEFP4Binding)
    assert direct_binding.implementation == "w4a16"
    assert direct_binding.precomputed_cta_counts is precomputed_cta_counts

    state = _preparation._FusedMoeState(
        experts=moe.PreparedExperts(plan=weights_plan, _impl=experts),
        scratch=plan,
        config=decode_config,
        route_query=None,
        launchers=None,
        route_launcher=None,
    )
    state_binding = state.bind(
        scratch=scratch,
        a=a,
        topk_weights=topk_weights,
        topk_ids=topk_ids,
        precomputed_cta_counts=precomputed_cta_counts,
    )
    assert isinstance(state_binding, _impl.TPMoEFP4Binding)
    assert state_binding.implementation == "w4a16"
    assert state_binding.precomputed_cta_counts is precomputed_cta_counts
