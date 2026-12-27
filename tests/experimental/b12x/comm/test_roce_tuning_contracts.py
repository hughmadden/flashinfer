"""CPU unit tests for tunable RoCE, hub-and-spoke RoCE, and EXL3 tuning contracts."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from b12x.comm.roce._hub_spoke_tuning import (
    COPY_BLOCKS_CANDIDATES,
    COPY_THREADS_CANDIDATES,
    HUB_SPOKE_TUNING,
    POLL_BACKOFF_NS_CANDIDATES,
    RoceHubSpokeConfig,
    RoceHubSpokeQuery,
)
from b12x.comm.roce._tuning import (
    RoceConfig,
    RoceQuery,
    THREADS_CANDIDATES,
    TUNING,
)
from b12x.moe._shared.kernels.exl3_roofline_launch import (
    exl3_roofline_scratch_geometry,
)
from b12x.moe.fused_moe._tuning import (
    MoeDecodeQuery,
    _uniform_trellis_w4a16_tunable,
    _validate_query as _validate_moe_query,
)
from b12x.preparation import AutotuneEffort, DeviceIdentity, FrozenMapping


SM120 = DeviceIdentity("nvidia", (12, 0), 170, "RTX 5090")
SM121 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")


def _roce_query(**overrides) -> RoceQuery:
    base = dict(
        surface="AllReduce.all_reduce",
        world_size=2,
        rank=0,
        topology="roce_rdma",
        peer_hosts=("node-a", "node-b"),
        hca_names=("hca-0", "hca-1"),
        call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 65536, "token_count": 64}),
        setup=FrozenMapping(
            {
                "threads": 512,
                "slots": 2,
                "flag_stride": 16,
                "hca_count": 2,
                "pipe_chunks": 32,
                "link_speed_gbps": 200,
                "traffic_class": 106,
            }
        ),
    )
    base.update(overrides)
    return RoceQuery(**base)


def _hub_spoke_query(**overrides) -> RoceHubSpokeQuery:
    base = dict(
        surface="HubSpokeTransport.dispatch",
        world_size=3,
        rank=0,
        topology="hub_spoke",
        peer_identities=("sm120-coord", "sm121-peer0", "sm121-peer1"),
        hca_count=2,
        link_speed_gbps=200,
        traffic_class=106,
        payload_bytes=163840,
        token_count=16,
        call=FrozenMapping({"dtype": "bfloat16"}),
        setup=FrozenMapping({}),
    )
    base.update(overrides)
    return RoceHubSpokeQuery(**base)


def test_roce_contract_tuning_space_and_effort_modes():
    q = _roce_query()
    default_cfg = TUNING.default_config(q, SM121)
    assert default_cfg == RoceConfig(
        backend="native",
        threads=512,
        rail_mode="dual_stripe",
        algorithm="oneshot",
        poll_backoff_ns=0,
    )
    TUNING.validate_query(q, SM121)
    TUNING.validate_config(q, default_cfg, SM121)

    space = TUNING.parameter_space(q, SM121)
    cfgs = list(space.configurations())
    assert len(cfgs) == len(THREADS_CANDIDATES) * 2 * 2 * len(POLL_BACKOFF_NS_CANDIDATES)

    # Single-HCA query disables dual_stripe; non-allreduce / zero pipe_chunks disables twoshot.
    q_single = _roce_query(
        hca_names=("hca-0",),
        setup=FrozenMapping({"threads": 256, "slots": 2, "flag_stride": 16, "hca_count": 1, "pipe_chunks": 0}),
    )
    single_space = TUNING.parameter_space(q_single, SM121)
    assert all(c["rail_mode"] == "single_rail" for c in single_space.configurations())
    assert all(c["algorithm"] == "oneshot" for c in single_space.configurations())
    with pytest.raises(ValueError, match="rail_mode"):
        TUNING.validate_config(q_single, replace(default_cfg, rail_mode="dual_stripe"), SM121)

    # Off mode skips parameter space; default and audit resolve valid configurations.
    assert TUNING.configure(q, device=SM121, search=False).space is None
    assert TUNING.configure(q, device=SM121, search=True).space is not None


def test_roce_collective_signature_and_bucket_isolation():
    q_a = _roce_query()
    q_b = _roce_query(rank=1)
    assert TUNING.collective_signature(q_a) == TUNING.collective_signature(q_b)

    q_tc = _roce_query(
        setup=FrozenMapping({**q_a.setup.to_dict(), "traffic_class": 42})
    )
    assert TUNING.collective_signature(q_a) != TUNING.collective_signature(q_tc)

    bucket_dec = TUNING.collective_bucket(_roce_query(call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 16384, "token_count": 8})))
    bucket_pre = TUNING.collective_bucket(_roce_query(call=FrozenMapping({"dtypes": ("bfloat16",), "payload_bytes": 4 << 20, "token_count": 2048})))
    assert bucket_dec is not None and bucket_pre is not None
    assert bucket_dec.grid.band != bucket_pre.grid.band
    assert bucket_dec.identity != bucket_pre.identity


def test_hub_spoke_roce_contract_and_isolation():
    q = _hub_spoke_query()
    HUB_SPOKE_TUNING.validate_query(q, SM120)
    default_cfg = HUB_SPOKE_TUNING.default_config(q, SM120)
    assert default_cfg.transfer_path == "sm_copy"
    assert default_cfg.rail_mode == "dual_stripe"
    HUB_SPOKE_TUNING.validate_config(q, default_cfg, SM120)

    space = HUB_SPOKE_TUNING.parameter_space(q, SM120)
    cfgs = list(space.configurations())
    assert len(cfgs) == (
        len(COPY_THREADS_CANDIDATES)
        * len(COPY_BLOCKS_CANDIDATES)
        * 2
        * len(POLL_BACKOFF_NS_CANDIDATES)
    )
    assert all(c["transfer_path"] == "sm_copy" for c in cfgs)

    # Isolates cache signatures across link speed, traffic class, HCA count, and peer identities.
    sig = HUB_SPOKE_TUNING.collective_signature(q)
    assert sig == HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(rank=1))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(link_speed_gbps=100))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(traffic_class=0))
    assert sig != HUB_SPOKE_TUNING.collective_signature(_hub_spoke_query(hca_count=1))
    assert sig != HUB_SPOKE_TUNING.collective_signature(
        _hub_spoke_query(peer_identities=("sm120-coord", "sm121-alt0", "sm121-alt1"))
    )

    # ce_dma is rejected until capture supports H2D/D2H copy nodes.
    with pytest.raises(ValueError, match="transfer_path"):
        HUB_SPOKE_TUNING.validate_config(
            q, replace(default_cfg, transfer_path="ce_dma"), SM120
        )

    # Bucket grid separates decode, verify, short prefill, and bulk prefill.
    bands = [
        HUB_SPOKE_TUNING.collective_bucket(_hub_spoke_query(token_count=t, payload_bytes=t * 10240)).grid.band
        for t in (8, 64, 512, 4096)
    ]
    assert bands == [0, 1, 2, 3]


def test_exl3_roofline_thresholds_are_parameterized():
    g_default = exl3_roofline_scratch_geometry(
        capacity_tokens=1024,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="mxfp8",
    )
    g_wide_dec = exl3_roofline_scratch_geometry(
        capacity_tokens=1024,
        top_k=6,
        hidden_size=5120,
        intermediate_size=1152,
        num_experts=384,
        prefill_mode="mxfp8",
        decode_max_m=64,
        mxfp8_prefill_min_m=256,
    )
    assert len(g_default) == 4 and len(g_wide_dec) == 4
    assert g_wide_dec[0] >= g_default[0]
    with pytest.raises(ValueError, match="mxfp8_prefill_min_m"):
        exl3_roofline_scratch_geometry(
            capacity_tokens=1024,
            top_k=6,
            hidden_size=5120,
            intermediate_size=1152,
            num_experts=384,
            prefill_mode="mxfp8",
            decode_max_m=128,
            mxfp8_prefill_min_m=128,
        )


def test_exl3_half_bit_2p5_mul1_is_tunable_and_rejects_intermediate_hadamard():
    base = MoeDecodeQuery(
        quant_mode="w4a16",
        quant_modes=("w4a16",),
        source_format="exl3",
        activation="situ",
        io_dtype="bfloat16",
        num_experts=384,
        hidden_size=5120,
        intermediate_size=1152,
        top_k=6,
        num_tokens=16,
        routed_rows=96,
        route_num_experts=384,
        route_logits_dtype="float32",
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=None,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="trellis_t256",
        weight_layouts=("trellis_native",),
        w4a16_weight_layout="trellis_t256",
        w4a16_scale_format="e4m3_k32",
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=FrozenMapping({}),
        autotune_effort=AutotuneEffort.DEFAULT.value,
        trellis_bits=2.5,
        trellis_codebook="mul1",
        trellis_rate_granularity="uniform",
        intermediate_hadamard=False,
    )
    _validate_moe_query(base, SM121)
    assert _uniform_trellis_w4a16_tunable(base)

    bad_had = replace(base, intermediate_hadamard=True)
    with pytest.raises(ValueError, match="intermediate_hadamard"):
        _validate_moe_query(bad_had, SM121)


def test_pr1_diff_has_no_private_household_vocabulary():
    repo_root = Path(__file__).resolve().parents[4]
    diff = subprocess.check_output(["git", "-C", str(repo_root), "diff", "HEAD"], text=True)
    added = "\n".join(
        line[1:]
        for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    ).lower()
    for banned in ("turq", "kiosk", "hugh", "khmer", "romeo", "spark1", "spark2", "cartridge", "breath"):
        assert banned not in added, f"banned private token {banned!r} in PR-1 diff"
