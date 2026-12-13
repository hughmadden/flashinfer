"""CPU resource contracts for the packed FP4 MoE split-K workspace."""

import pytest
import torch

from b12x.moe import fused_moe as moe
from b12x.moe._shared.kernels.w4a16.host import (
    packed_gemm_scratch_elements,
    route_pack_capacity,
    select_route_block_size_m,
)
from b12x.moe._shared.kernels.w4a16.kernel.config import _determine_blocks_per_sm
from b12x.moe._shared.kernels.w4a16.prefill_a4 import a4_prefill_scratch_bytes
from b12x.moe.fused_moe import _impl


@pytest.mark.parametrize("intermediate,budget_mib", [(512, 138), (320, 120)])
def test_two_plane_prefill_arena(monkeypatch, intermediate, budget_mib):
    # 64 MiB of route outputs, two activation planes, and at most 32 MiB
    # per projection for split-K. N=640 halves the FC1 column budget again.
    monkeypatch.setattr(_impl, "get_num_sm", lambda device: 188)
    weights = moe.plan_weights(
        source=moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=moe.ActivationSpec(
            mode="a16", nonlinearity="silu", io_dtype=torch.bfloat16, a4_prefill=True
        ),
        geometry=moe.MoEGeometry(
            num_experts=128, hidden_size=4096, intermediate_size=intermediate
        ),
    )
    caps = _impl.TPMoEScratchCaps(
        device="cpu",
        weight_plan=weights._impl,
        quant_mode="w4a16",
        decode_config=moe.MoeDecodeConfig(
            "w4a16", "internal", None, w4a16_route_mode="packed"
        ),
        max_tokens=1024,
        core_token_counts=(1024,),
        num_topk=8,
        route_num_experts=0,
        w4a16_a4_prefill_enabled=True,
        w4a16_a4_prefill_terms=2,
        w4a16_prefill_fused_sum=False,
    )
    plan = _impl.plan_tp_moe_scratch(caps, prewarm_launches=False)
    (arena,) = plan.scratch_specs()
    buffers = {s.name: s for s in plan._core_workspace_plan.tensor_specs}
    required = a4_prefill_scratch_bytes(
        tokens=1024,
        topk=8,
        hidden_size=4096,
        intermediate_size=intermediate,
        num_experts=128,
        terms=2,
    )
    assert buffers["intermediate_cache2"].shape[0] * 2 >= required
    assert buffers["intermediate_cache13"].shape[0] >= 1024 * 8 * 4096
    assert arena.nbytes <= budget_mib * 1024**2


@pytest.mark.parametrize(
    "block_m,tile_n,tile_k",
    [
        (8, 512, 32),
        (8, 128, 64),
        (16, 256, 32),
        (32, 256, 32),
        (48, 128, 64),
        (64, 64, 128),
    ],
)
def test_packed_scratch_covers_full_grid(block_m, tile_n, tile_k):
    # Include the wide M8 FC2 tile, the high-residency M16 schedule and
    # K32 fallback. Odd tile counts exercise the exact N divisibility bound.
    sms = 188
    n = 5 * tile_n
    blocks = _determine_blocks_per_sm(
        problem_m=4096,
        problem_n=n,
        top_k=8,
        cta_threads=tile_n * tile_k // 64,
        cta_m_blocks=max(1, block_m // 16),
        tile_n=tile_n,
        tile_k=tile_k,
        uses_m_block_8=block_m == 8,
        sms=sms,
        max_shared_mem=101376,
        pipeline_stages=2,
        small_m_occupancy=2,
    )
    elements = packed_gemm_scratch_elements(
        size_n=n, route_slots=4096 * 8, moe_block_size=block_m, sms=sms
    )
    assert elements >= sms * blocks * max(16, block_m) * tile_n


def test_ep_reservation_keeps_fitting_packed_launch(monkeypatch):
    from b12x.moe.ep_moe import _impl as ep

    # EP sizes with 180 SMs, but run_w4a16_moe checks scratch against the
    # active 188 before the persistent grid subtracts the reservation.
    monkeypatch.setattr(ep, "get_active_sm_count", lambda device: 188)
    caps = ep.EPMoEScratchCaps(
        max_tokens=1024,
        num_topk=8,
        global_num_experts=128,
        device="cpu",
        reserve_sms=8,
        weight_plan=_impl.plan_b12x_fp4_moe_weights(
            quant_modes="w4a16",
            source_format="modelopt_nvfp4",
            params_dtype=torch.bfloat16,
            activation="silu",
            num_experts=32,
            hidden_size=512,
            intermediate_size=320,
        ),
    )
    layout = {s.name: s.elements for s in ep._materialize_layout(caps)._layout}
    m = select_route_block_size_m(1024, 8, 128)
    _, slots, _ = route_pack_capacity(1024 * 8, m, 128, topk=8)
    for name, n in (("fc1_c_tmp", 640), ("fc2_c_tmp", 512)):
        assert layout[name] >= packed_gemm_scratch_elements(
            size_n=n, route_slots=slots, moe_block_size=m, sms=188
        )
