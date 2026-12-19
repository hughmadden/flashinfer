"""CPU planning/contract tests for low-SM SM120/SM121 persistent MoE support."""

from __future__ import annotations

import pytest

from b12x.moe import persistent
from b12x.moe._shared.kernels.w4a8_persistent_ffn import (
    W4A8PersistentFFNMegakernel,
)
from b12x.preparation import DeviceIdentity


def _identity(cap, sms: int) -> DeviceIdentity:
    return DeviceIdentity(
        vendor="nvidia",
        compute_capability=cap,
        sm_count=sms,
        product_name="gb10" if cap == (12, 1) else "rtx pro 2000 blackwell",
    )


def test_low_sm_w4a8_ffn_planning_is_admitted_on_gb10_and_rtx2000() -> None:
    from b12x.moe.persistent import _tuning

    q384 = persistent.PersistentQuery(
        kind="w4a8_ffn", num_experts=384, top_k=6, intermediate=576, max_rows=8
    )
    q128 = persistent.PersistentQuery(
        kind="w4a8_ffn", num_experts=128, top_k=3, intermediate=576, max_rows=8
    )
    q_layer = persistent.PersistentQuery(
        kind="w4a8_layer",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        mode="ffn_only",
    )
    q_pre = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
        mode="full_tail",
    )
    q_post = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
    )

    assert _tuning.min_grid_ctas(q384) == 1
    assert _tuning.min_grid_ctas(q128) == 1

    for dev in (_identity((12, 1), 48), _identity((12, 0), 34)):
        for q in (q384, q128, q_post):
            assert persistent.supports(q, device=dev)
        for q in (q384, q128):
            assert _tuning._tuning_parameters(q, dev)["ctas_per_sm"] == (2,)
            _tuning.validate_query(q, dev)
            _tuning.validate_config(
                q,
                persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
                dev,
            )
        assert persistent.supports(q_post, device=dev)
        assert not persistent.supports(q_layer, device=dev)
        assert not persistent.supports(q_pre, device=dev)
        with pytest.raises(ValueError, match="cannot satisfy minimum grid"):
            _tuning.validate_query(q_layer, dev)
        with pytest.raises(ValueError, match="grid_ctas"):
            _tuning.validate_config(
                q_pre,
                persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
                dev,
            )


def test_low_sm_persistent_ffn_constructor_dispatch_and_floors() -> None:
    for sms, expected_rsk in ((48, 2), (34, 2)):
        k384 = W4A8PersistentFFNMegakernel(
            384, 6, ctas_per_sm=2, sm_count=sms
        )
        assert k384.sm_count == sms
        assert k384.grid_ctas == sms * 2
        assert k384.router_split_k == expected_rsk
        assert k384.use_static_router_partition is True
        assert k384.use_cooperative_phase0_router is False
        assert k384.use_low_sm_fc1_split_k is True

        k128 = W4A8PersistentFFNMegakernel(
            128, 3, ctas_per_sm=2, sm_count=sms
        )
        assert k128.router_split_k == 5
        assert k128.use_static_router_partition is True
        assert k128.use_cooperative_phase0_router is False
        assert k128.use_low_sm_fc1_split_k is True

        k96 = W4A8PersistentFFNMegakernel(
            384, 6, max_rows=96, ctas_per_sm=2, sm_count=sms
        )
        assert k96.use_static_router_partition is False
        assert k96.use_cooperative_phase0_router is True
        assert k96.use_low_sm_fc1_split_k is True

    k_tiny = W4A8PersistentFFNMegakernel(384, 6, ctas_per_sm=2, sm_count=12)
    assert k_tiny.router_split_k == 1
    assert k_tiny.use_static_router_partition is False
    assert k_tiny.use_cooperative_phase0_router is True
    assert k_tiny.use_low_sm_fc1_split_k is True

    k_high = W4A8PersistentFFNMegakernel(384, 6, ctas_per_sm=2, sm_count=188)
    assert k_high.router_split_k == 5
    assert k_high.use_static_router_partition is True
    assert k_high.use_cooperative_phase0_router is False
    assert k_high.use_low_sm_fc1_split_k is False


def test_is_supported_low_sm_does_not_apply_global_120_floor(monkeypatch) -> None:
    from b12x.moe.persistent import api as persistent_api

    monkeypatch.setattr(
        persistent_api, "default_is_supported", lambda dev=None, requires=(): True
    )
    monkeypatch.setattr(persistent_api, "get_active_sm_count", lambda dev=None: 48)
    assert persistent.is_supported(device="cpu") is True
    assert persistent.supports(
        persistent.PersistentQuery(kind="w4a8_ffn", num_experts=384, top_k=6),
        device="cpu",
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_layer",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            mode="ffn_only",
        ),
        device="cpu",
    )
