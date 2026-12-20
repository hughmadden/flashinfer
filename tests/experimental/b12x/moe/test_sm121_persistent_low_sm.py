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


def test_persistent_layer_suite_guard_is_capacity_aware(monkeypatch) -> None:
    import torch

    from b12x.moe._shared.kernels.trellismx_persistent_layer import (
        TrellisMXPreFFNMegakernel,
    )
    from b12x.moe._shared.kernels.w4a8_persistent_layer import (
        W4A8PersistentLayerMegakernel,
    )
    from tests.experimental.b12x.moe import test_w4a8_persistent_ffn as ffn_tests

    active_sms = {"value": 48}
    monkeypatch.setattr(
        ffn_tests, "require_b12x", lambda: torch.device("cuda", 0)
    )
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _dev=None: (12, 1)
    )
    monkeypatch.setattr(
        ffn_tests, "get_active_sm_count", lambda _dev: active_sms["value"]
    )

    # Low-SM FFN coverage still runs on a 48-SM GB10.
    assert ffn_tests._require_sm12x() == torch.device("cuda", 0)

    # The separate persistent-layer guard skips when active capacity cannot
    # satisfy the constructor CTA floor (96 CTAs on 48 SMs).  Exercise the
    # no-argument default first so against the pre-fix relaxed alias this fails
    # at the capacity check ("DID NOT RAISE") rather than on a new keyword.
    with pytest.raises(pytest.skip.Exception):
        ffn_tests._require_sm120_188sm()
    for num_experts in (384, 128):
        with pytest.raises(pytest.skip.Exception):
            ffn_tests._require_sm120_188sm(num_experts=num_experts)

    # Both persistent-layer constructors enforce the same 160/120 CTA floor.
    for cls in (W4A8PersistentLayerMegakernel, TrellisMXPreFFNMegakernel):
        with pytest.raises(ValueError, match="grid_ctas=96 must be >= 160"):
            cls(num_experts=384, sm_count=48, ctas_per_sm=2)
        with pytest.raises(ValueError, match="grid_ctas=96 must be >= 120"):
            cls(num_experts=128, sm_count=48, ctas_per_sm=2)

    active_sms["value"] = 60
    # E=128 fits at 60 SMs (120 CTAs); E=384 still requires 80 SMs (160 CTAs).
    assert ffn_tests._require_sm120_188sm(num_experts=128) == torch.device(
        "cuda", 0
    )
    with pytest.raises(pytest.skip.Exception):
        ffn_tests._require_sm120_188sm(num_experts=384)

    active_sms["value"] = 80
    assert ffn_tests._require_sm120_188sm(num_experts=384) == torch.device(
        "cuda", 0
    )


def test_standalone_post_ffn_parity_uses_sm12x_guard_and_low_sm_constructors() -> None:
    import ast
    import inspect

    from b12x.moe._shared.kernels.trellismx_persistent_layer import (
        TrellisMXPostFFNMegakernel,
    )
    from tests.experimental.b12x.moe import test_trellismx_persistent_layer as tmx_tests

    tree = ast.parse(inspect.getsource(tmx_tests))
    functions = {
        node.name: node
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }

    def guard_calls(name: str) -> set[str]:
        return {
            node.func.id
            for node in ast.walk(functions[name])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("_require_sm12x", "_require_sm120_188sm")
        }

    # Standalone Post-FFN has no static-router CTA floor, so its parity test
    # must run on any SM12x capacity.  Pre-FFN and composite layer suites keep
    # the capacity-aware 160/120-CTA guard.
    assert guard_calls("test_trellismx_post_ffn_parity_vs_p8_coupled_topk") == {
        "_require_sm12x"
    }
    assert guard_calls("test_trellismx_pre_ffn_p8_input_prep_bit_exact") == {
        "_require_sm120_188sm"
    }
    assert guard_calls("test_trellismx_3stage_single_gpu_geometries") == {
        "_require_sm120_188sm"
    }
    assert guard_calls(
        "test_real_2gpu_tp2_trellismx_3stage_full_layer_and_cuda_graph"
    ) == {"_require_sm120_188sm"}

    for sms in (46, 48):
        for num_experts, top_k in ((384, 6), (128, 3)):
            kernel = TrellisMXPostFFNMegakernel(
                num_experts=num_experts,
                top_k=top_k,
                sm_count=sms,
            )
            assert kernel.sm_count == sms
            assert kernel.grid_ctas == sms * 2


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
