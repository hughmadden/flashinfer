# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for Carbon High Wave 2A P1-1 unified SM89 MoE stub workspace guard."""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.moe._shared.execution import (
    MoEExecutionPlan,
    MoESpec,
    OutputReduction,
    PreparedWeightLayout,
)
from b12x.moe.fused_moe import _impl as impl
from b12x.moe.fused_moe._tuning import MoeDecodeConfig


def _make_plan(
    *,
    implementation: str = "dynamic",
    quant_mode: str = "w4a8_mx",
    source_format: str = "fp4_e8m0_k32",
    activation: str = "silu",
    dtype: torch.dtype = torch.bfloat16,
    k: int = 5120,
    n: int = 288,
    num_tokens: int = 4,
    num_topk: int = 6,
    weight_E: int = 32,
    deterministic_output: bool = True,
    device: torch.device | None = None,
) -> impl.TPMoEPlan:
    dev = device or torch.device("cpu")
    routed_rows = num_tokens * num_topk
    spec = SimpleNamespace(
        quant_mode=quant_mode,
        source_format=source_format,
        activation=activation,
        io_dtype="bfloat16" if dtype == torch.bfloat16 else "float16",
    )
    execution = SimpleNamespace(
        weight_layout=PreparedWeightLayout.SOURCE_NATIVE,
        reduction=(
            OutputReduction.ROUTE_BUFFER_TOPK_SUM
            if deterministic_output
            else OutputReduction.ATOMIC_SCATTER
        ),
        tile_m=128,
    )
    return impl.TPMoEPlan(
        spec=spec,
        execution=execution,
        implementation=implementation,
        quant_mode=quant_mode,
        activation=activation,
        decode_config=MoeDecodeConfig(
            backend=implementation,
            route_planner="auto",
            max_active_clusters=None,
        ),
        state_E=weight_E,
        weight_E=weight_E,
        routed_rows=routed_rows,
        max_rows=routed_rows,
        k=k,
        n=n,
        num_topk=num_topk,
        device=dev,
        dtype=dtype,
        max_tokens_per_launch=num_tokens,
        dynamic_physical_tiles=4,
        dynamic_task_capacity=16,
    )


def _make_stub_dynamic_workspace(
    plan: impl.TPMoEPlan,
    *,
    scratch_bytes: int,
) -> impl.TPDynamicWorkspace:
    z = torch.empty((1,), dtype=torch.int32, device=plan.device)
    return impl.TPDynamicWorkspace(
        implementation=plan.implementation,
        quant_mode=plan.quant_mode,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        row_counts=z,
        token_map=z,
        token_weights=torch.empty((1,), dtype=torch.float32, device=plan.device),
        # Stub 1-element packed_input / packed_input_scale / route_output matching SM89 native allocation.
        packed_input=torch.empty((1,), dtype=torch.uint8, device=plan.device),
        packed_input_scale=torch.empty((1,), dtype=torch.uint8, device=plan.device),
        barrier_count=z,
        barrier_epoch=z,
        routed_rows_capacity=plan.routed_rows,
        physical_tiles_capacity=plan.dynamic_physical_tiles or 1,
        task_capacity=plan.dynamic_task_capacity or 1,
        route_output=torch.empty((1,), dtype=plan.dtype, device=plan.device),
        materialized_intermediate=torch.empty(
            (scratch_bytes,), dtype=torch.uint8, device=plan.device
        ),
        expert_write_rows=z,
        expert_tile_base=z,
        input_gs=torch.ones((plan.state_E,), dtype=torch.float32, device=plan.device),
        down_input_scale=torch.ones((plan.state_E,), dtype=torch.float32, device=plan.device),
        pair_head=z,
        producers_done_count=z,
        all_work_published=z,
        task_head=z,
        task_tail=z,
        task_ready=z,
        task_expert=z,
        task_m_tile=z,
        task_slice_begin=z,
        task_slice_count=z,
        task_valid_rows=z,
        tile_write_count=z,
    )


def test_uses_sm89_native_dynamic_moe_predicate(monkeypatch):
    monkeypatch.setattr(impl, "_is_sm89_device", lambda dev: True)

    # Native SM89 W4A8 (k % 32 == 0) and W8A8 (k % 128 == 0) are accepted.
    assert impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=288, n=288)
    )
    assert impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w8a8_mx", source_format="mxfp8_e8m0_k32", k=5120, n=288)
    )

    # Non-native combinations must return False (no stub exemption!).
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="nvfp4", source_format="modelopt_nvfp4", k=5120, n=288)
    )
    # w8a8_mx requires k % 128 == 0 (k=288 is NOT 128-aligned).
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w8a8_mx", source_format="mxfp8_e8m0_k32", k=288, n=288)
    )
    # n must be 32-aligned.
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=5120, n=304)
    )
    # Non-dynamic implementation is rejected.
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(implementation="micro", quant_mode="w4a8_mx", source_format="fp4_e8m0_k32")
    )
    # apply_router_weight_on_input / collect_activation_amax must reject native SM89 stub guard (P2-2).
    assert not impl._uses_sm89_native_dynamic_moe(
        replace(
            _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=5120, n=288),
            apply_router_weight_on_input=True,
        )
    )
    assert not impl._uses_sm89_native_dynamic_moe(
        replace(
            _make_plan(quant_mode="w8a8_mx", source_format="mxfp8_e8m0_k32", k=5120, n=288),
            collect_activation_amax=True,
        )
    )
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=5120, n=288),
        apply_router_weight_on_input=True,
    )
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=5120, n=288),
        collect_activation_amax=True,
    )
    # Non-SM89 device is rejected.
    monkeypatch.setattr(impl, "_is_sm89_device", lambda dev: False)
    assert not impl._uses_sm89_native_dynamic_moe(
        _make_plan(quant_mode="w4a8_mx", source_format="fp4_e8m0_k32", k=5120, n=288)
    )


@pytest.mark.parametrize(
    ("quant_mode", "source_format", "k"),
    [
        ("w4a8_mx", "fp4_e8m0_k32", 5120),
        ("w8a8_mx", "mxfp8_e8m0_k32", 5120),
    ],
)
def test_frozen_workspace_pool_reuses_sm89_stub_and_rejects_undersized_scratch(
    monkeypatch, quant_mode, source_format, k
):
    monkeypatch.setattr(impl, "_is_sm89_device", lambda dev: True)
    plan = _make_plan(
        quant_mode=quant_mode, source_format=source_format, k=k, n=288, deterministic_output=True
    )
    req_bytes = impl._sm89_native_dynamic_moe_scratch_nbytes(plan)
    assert req_bytes > 0

    ws = _make_stub_dynamic_workspace(plan, scratch_bytes=req_bytes)
    # _validate_workspace accepts properly sized SM89 stub workspace even with deterministic_output=True.
    impl._validate_workspace(ws, plan=plan)

    # Undersized materialized_intermediate is rejected by _validate_workspace.
    small_ws = _make_stub_dynamic_workspace(plan, scratch_bytes=max(1, req_bytes - 64))
    with pytest.raises(ValueError, match="SM89 scratch capacity mismatch"):
        impl._validate_workspace(small_ws, plan=plan)

    # Frozen TPMoEWorkspacePool reuses the cached SM89 stub workspace without growth/reallocation!
    pool = impl.TPMoEWorkspacePool(frozen=True)
    key = impl._workspace_pool_key(
        plan.implementation,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        quant_mode=plan.quant_mode,
        activation=plan.activation,
        source_format=plan.spec.source_format,
    )
    pool.workspaces[key] = ws
    gscale = torch.ones((plan.state_E,), dtype=torch.float32, device=plan.device)
    reused = impl._resolve_workspace(
        pool,
        plan=plan,
        a1_gscale=gscale,
        a2_gscale=gscale,
        input_scales_static=False,
        apply_router_weight_on_input=False,
        swiglu_limit=None,
        swiglu_clamp_after_silu=False,
        swiglu_alpha=1.0,
        swiglu_beta=0.0,
        weight_layout="packed",
        scale_format="e4m3_k16",
    )
    assert reused is ws

    # Frozen pool MUST refuse undersized SM89 scratch (needs_growth -> frozen error, never silent reuse).
    pool_small = impl.TPMoEWorkspacePool(frozen=True)
    pool_small.workspaces[key] = small_ws
    with pytest.raises(RuntimeError, match="frozen"):
        impl._resolve_workspace(
            pool_small,
            plan=plan,
            a1_gscale=gscale,
            a2_gscale=gscale,
            input_scales_static=False,
            apply_router_weight_on_input=False,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            weight_layout="packed",
            scale_format="e4m3_k16",
        )


@pytest.mark.parametrize(
    ("quant_mode", "source_format", "k"),
    [
        ("nvfp4", "modelopt_nvfp4", 5120),
        ("w8a8_mx", "mxfp8_e8m0_k32", 288),
    ],
)
def test_non_native_sm89_fallback_rejects_stub_workspace(
    monkeypatch, quant_mode, source_format, k
):
    monkeypatch.setattr(impl, "_is_sm89_device", lambda dev: True)
    plan = _make_plan(
        quant_mode=quant_mode, source_format=source_format, k=k, n=288, deterministic_output=False
    )
    assert not impl._uses_sm89_native_dynamic_moe(plan)
    ws = _make_stub_dynamic_workspace(plan, scratch_bytes=1 << 20)

    # Non-native fallback MUST reject the 1-element stub packed_input!
    with pytest.raises(ValueError, match="packed-input capacity mismatch"):
        impl._validate_workspace(ws, plan=plan)

    # Frozen pool MUST also reject reusing the stub workspace for a non-native fallback plan!
    pool = impl.TPMoEWorkspacePool(frozen=True)
    key = impl._workspace_pool_key(
        plan.implementation,
        state_E=plan.state_E,
        weight_E=plan.weight_E,
        max_rows=plan.max_rows,
        k=plan.k,
        n=plan.n,
        num_topk=plan.num_topk,
        device=plan.device,
        dtype=plan.dtype,
        quant_mode=plan.quant_mode,
        activation=plan.activation,
        source_format=plan.spec.source_format,
    )
    pool.workspaces[key] = ws
    with pytest.raises(RuntimeError, match="frozen"):
        impl._resolve_workspace(
            pool,
            plan=plan,
            a1_gscale=None,
            a2_gscale=None,
            input_scales_static=False,
            apply_router_weight_on_input=False,
            swiglu_limit=None,
            swiglu_clamp_after_silu=False,
            swiglu_alpha=1.0,
            swiglu_beta=0.0,
            weight_layout="packed",
            scale_format="e4m3_k16",
        )
