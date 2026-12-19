# Copyright (c) 2026 by the b12x authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""CPU contract and SM120 GPU preparation/parity/graph-replay tests for b12x.moe.persistent."""

from __future__ import annotations

from pathlib import Path
import types

import pytest
import torch

import b12x
from b12x._lib.runtime_control import (
    KernelResolutionFrozenError,
    kernel_resolution_guard,
)
from b12x.moe import fused_moe, persistent
from b12x.preparation import (
    CompileJob,
    DeviceIdentity,
    Plan,
    PreparationSession,
    PreparedCall,
    plan_compile_jobs,
)
from b12x.preparation.types import plan_memory_requirements


def _fake_device(ordinal: int, sm_count: int = 188):
    return types.SimpleNamespace(
        ordinal=ordinal,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(12, 0),
            sm_count=sm_count,
            product_name="rtx pro 6000 blackwell",
        ),
    )


def _require_sm120(query: persistent.PersistentQuery | None = None) -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    dev = torch.device("cuda", torch.cuda.current_device())
    if not persistent.is_supported(dev):
        pytest.skip(f"requires SM120/SM121 persistent MoE support on {dev}")
    probe = (
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
        )
        if query is None
        else query
    )
    if not persistent.supports(probe, device=dev):
        pytest.skip(f"persistent query unsupported on {dev}: {probe}")
    return dev


def test_persistent_op_registered_in_b12x_api():
    meta = b12x.find_op("moe.persistent")
    assert meta is persistent.META
    assert meta.qualname == "moe.persistent"
    assert meta.api_style == "planned"
    assert "plan" in meta.entry_points
    assert "prepared_w4a8_ffn_out" in meta.entry_points
    assert "prepared_trellismx_ffn_out" in meta.entry_points


def test_persistent_custom_op_boundaries_clean():
    from tests.experimental.b12x.preparation.test_op_boundary import (
        op_boundary_violations,
    )

    persistent_dir = (
        Path(__file__).resolve().parents[4]
        / "flashinfer/experimental/b12x/moe/persistent"
    )
    assert op_boundary_violations(persistent_dir) == []


@pytest.mark.parametrize(
    "query",
    [
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            csf_inline=False,
        ),
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=128,
            top_k=3,
            intermediate=768,
            max_rows=16,
            csf_inline=True,
            world_size=3,
        ),
        persistent.PersistentQuery(
            kind="w4a8_layer",
            num_experts=384,
            top_k=6,
            intermediate=768,
            max_rows=96,
            mode="full_tail",
            world_size=3,
        ),
        persistent.PersistentQuery(
            kind="trellismx_pre_ffn",
            num_experts=384,
            top_k=6,
            intermediate=1152,
            max_rows=8,
            mode="ffn_only",
            p8_input_mode="rp2",
            world_size=2,
        ),
        persistent.PersistentQuery(
            kind="trellismx_post_ffn",
            num_experts=384,
            top_k=6,
            intermediate=2304,
            max_rows=96,
            mode="ffn_only",
            fp16_route_output=True,
            has_shared_out=True,
            world_size=1,
        ),
    ],
)
def test_persistent_plan_compile_jobs_are_rank_invariant(query):
    assert persistent.supports(query)
    p = persistent.plan(query)
    assert isinstance(p, Plan)

    cfg = persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2)
    jobs_r0 = plan_compile_jobs(p, cfg, _fake_device(0, sm_count=188))
    jobs_r1 = plan_compile_jobs(p, cfg, _fake_device(1, sm_count=188))
    assert len(jobs_r0) == 1
    assert jobs_r0 == jobs_r1
    assert jobs_r0[0].args[-1] == CompileJob.DEVICE_ORDINAL

    mem = plan_memory_requirements(p, cfg, _fake_device(0, sm_count=188))
    assert len(mem.scratch) == 1
    assert mem.scratch[0].nbytes == persistent.workspace_nbytes_for_query(query)
    assert mem.scratch[0].alignment == 128


def test_persistent_query_validation_rejects_invalid_configs():
    assert not persistent.supports(
        persistent.PersistentQuery(kind="unknown", num_experts=384, top_k=6)
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn", num_experts=256, top_k=6, intermediate=576, max_rows=8
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            mode="full_tail",
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=2304,
            max_rows=8,
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="trellismx_pre_ffn",
            num_experts=384,
            top_k=6,
            intermediate=1152,
            max_rows=8,
            csf_inline=True,
        )
    )
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=16,
            inbox_max_rows=8,
        )
    )


def test_unprepared_persistent_plan_raises_when_frozen():
    p = persistent.plan(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
        )
    )
    with kernel_resolution_guard("test_unprepared"):
        with pytest.raises((KernelResolutionFrozenError, RuntimeError)):
            persistent.bind(p, workspace=torch.zeros(16, dtype=torch.uint8))


def test_persistent_sm_and_cta_min_grid_gating():
    from b12x.moe.persistent import _tuning

    rtx2000 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=34,
        product_name="rtx pro 2000 blackwell",
    )
    rtx5080 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 0),
        sm_count=84,
        product_name="rtx 5080",
    )
    gb10 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="gb10",
    )
    rtx6000 = _fake_device(0, sm_count=188).identity
    h100 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(9, 0),
        sm_count=132,
        product_name="h100",
    )

    q_w4a8_384 = persistent.PersistentQuery(
        kind="w4a8_ffn", num_experts=384, top_k=6, intermediate=576, max_rows=8
    )
    q_w4a8_128 = persistent.PersistentQuery(
        kind="w4a8_ffn", num_experts=128, top_k=3, intermediate=576, max_rows=8
    )
    q_layer_384 = persistent.PersistentQuery(
        kind="w4a8_layer",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        mode="ffn_only",
    )
    q_pre_384 = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
        mode="full_tail",
    )
    q_post_384 = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
    )

    # 84-SM RTX 5080: w4a8_ffn accepts ctas_per_sm in (1, 2) and tunes ctas_per_sm=(2,);
    # w4a8_layer requires grid >= 160 so ctas_per_sm=1 (grid=84) is rejected.
    assert persistent.supports(q_w4a8_384, device=rtx5080)
    assert persistent.supports(q_layer_384, device=rtx5080)
    assert _tuning._tuning_parameters(q_w4a8_384, rtx5080)["ctas_per_sm"] == (2,)
    assert _tuning._tuning_parameters(q_w4a8_384, rtx6000)["ctas_per_sm"] == (1, 2)
    _tuning.validate_config(
        q_w4a8_384,
        persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=1),
        rtx5080,
    )
    _tuning.validate_config(
        q_w4a8_384,
        persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
        rtx5080,
    )
    with pytest.raises(ValueError, match="grid_ctas=84"):
        _tuning.validate_config(
            q_layer_384,
            persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=1),
            rtx5080,
        )

    # Low-SM SM120/SM121 GPUs (48-SM GB10, 34-SM RTX PRO 2000): w4a8_ffn and
    # trellismx_post_ffn are supported via cooperative Phase-0/Router dispatch;
    # w4a8_layer and trellismx_pre_ffn remain gated by their 120/160-CTA floor.
    for low_sm_dev in (gb10, rtx2000):
        assert persistent.supports(q_w4a8_384, device=low_sm_dev)
        assert persistent.supports(q_w4a8_128, device=low_sm_dev)
        assert persistent.supports(q_post_384, device=low_sm_dev)
        assert _tuning._tuning_parameters(q_w4a8_384, low_sm_dev)["ctas_per_sm"] == (2,)
        _tuning.validate_query(q_w4a8_384, low_sm_dev)
        _tuning.validate_config(
            q_w4a8_384,
            persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
            low_sm_dev,
        )
        assert not persistent.supports(q_layer_384, device=low_sm_dev)
        assert not persistent.supports(q_pre_384, device=low_sm_dev)
        with pytest.raises(ValueError, match="cannot satisfy minimum grid"):
            _tuning.validate_query(q_layer_384, low_sm_dev)
    with pytest.raises(ValueError, match="grid_ctas=96"):
        _tuning.validate_config(
            q_pre_384,
            persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
            gb10,
        )
    # Non-SM120/SM121 devices are rejected.
    assert not persistent.supports(q_w4a8_384, device=h100)


def test_persistent_unused_query_fields_validated_and_canonicalized():
    from b12x.moe.persistent import _tuning

    # w4a8_ffn validates oa against supported values and canonicalizes oa & two_shot_w0_min.
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="w4a8_ffn",
            num_experts=384,
            top_k=6,
            intermediate=576,
            max_rows=8,
            oa=999,
        )
    )
    q_ffn_a = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        oa=2048,
        two_shot_w0_min=4,
    )
    q_ffn_b = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        oa=4096,
        two_shot_w0_min=64,
    )
    assert _tuning.TUNING.encode_query(q_ffn_a) == _tuning.TUNING.encode_query(q_ffn_b)

    # trellismx_post_ffn validates score_func and canonicalizes score_func & two_shot_*.
    assert not persistent.supports(
        persistent.PersistentQuery(
            kind="trellismx_post_ffn",
            num_experts=384,
            top_k=6,
            intermediate=1152,
            max_rows=8,
            score_func="bogus",
        )
    )
    q_post_a = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
        score_func="sigmoid",
        two_shot_w0_min=8,
        two_shot_w1_min=32,
    )
    q_post_b = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
        score_func="sqrtsoftplus",
    )
    assert _tuning.TUNING.encode_query(q_post_a) == _tuning.TUNING.encode_query(
        q_post_b
    )

    # trellismx_pre_ffn canonicalizes unused two_shot_w1_min.
    q_pre_a = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
        two_shot_w1_min=16,
    )
    q_pre_b = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        max_rows=8,
    )
    assert _tuning.TUNING.encode_query(q_pre_a) == _tuning.TUNING.encode_query(q_pre_b)


def test_persistent_tuning_constants_match_kernel_modules():
    from b12x.moe._shared.kernels.persistent_layer import _layout, _push_v2
    from b12x.moe._shared.kernels import trellismx_persistent_layer
    from b12x.moe.persistent import _tuning

    assert _tuning._LAYER_HIDDEN == _layout.LAYER_HIDDEN
    assert _tuning._SUPPORTED_MAX_ROWS == _layout.LAYER_SUPPORTED_MAX_ROWS
    assert _tuning._SUPPORTED_MODES == _layout.LAYER_SUPPORTED_MODES
    assert _tuning._SUPPORTED_WORLD_SIZES == _push_v2.PUSH_V2_SUPPORTED_WORLD_SIZES
    assert _tuning._W4A8_SUPPORTED_INTERS == _layout.LAYER_SUPPORTED_INTERS
    assert (
        _tuning._TRELLISMX_SUPPORTED_INTERS
        == trellismx_persistent_layer.TRELLISMX_SUPPORTED_INTERS
    )
    assert _tuning._SUPPORTED_OA == _layout.LAYER_SUPPORTED_OA
    assert _tuning._DEFAULT_TWO_SHOT_W0_MIN == _push_v2.PUSH_V2_TWO_SHOT_W0_MIN_M
    assert _tuning._DEFAULT_TWO_SHOT_W1_MIN == _push_v2.PUSH_V2_TWO_SHOT_W1_MIN_M
    for inter in _layout.LAYER_SUPPORTED_INTERS:
        assert _tuning._default_oa(
            "w4a8_layer", inter
        ) == _layout.default_oa_for_intermediate(inter)
    for inter in trellismx_persistent_layer.TRELLISMX_SUPPORTED_INTERS:
        assert _tuning._default_oa(
            "trellismx_pre_ffn", inter
        ) == trellismx_persistent_layer.default_trellismx_oa_for_intermediate(inter)

    # min_grid_ctas matches each kernel constructor's grid_ctas floor.
    assert (
        _tuning.min_grid_ctas(
            persistent.PersistentQuery(kind="w4a8_ffn", num_experts=384, top_k=6)
        )
        == 1
    )
    assert (
        _tuning.min_grid_ctas(
            persistent.PersistentQuery(kind="w4a8_ffn", num_experts=128, top_k=3)
        )
        == 1
    )
    assert (
        _tuning.min_grid_ctas(
            persistent.PersistentQuery(
                kind="w4a8_layer", num_experts=384, top_k=6, intermediate=768, oa=3072
            )
        )
        == 160
    )
    assert (
        _tuning.min_grid_ctas(
            persistent.PersistentQuery(
                kind="trellismx_pre_ffn",
                num_experts=384,
                top_k=6,
                intermediate=1152,
                oa=4096,
            )
        )
        == 160
    )
    assert (
        _tuning.min_grid_ctas(
            persistent.PersistentQuery(
                kind="trellismx_post_ffn",
                num_experts=384,
                top_k=6,
                intermediate=1152,
                oa=4096,
            )
        )
        == 0
    )


def test_is_supported_vs_supports_on_low_sm(monkeypatch):
    from b12x.moe.persistent import api as persistent_api

    monkeypatch.setattr(
        persistent_api, "default_is_supported", lambda dev=None, requires=(): True
    )

    # 64 SMs * 2 CTAs/SM = 128 CTAs: supports all w4a8_ffn shapes and w4a8_layer (128, 3),
    # while rejecting w4a8_layer (384, 6) which requires 160 CTAs.
    monkeypatch.setattr(persistent_api, "get_active_sm_count", lambda dev=None: 64)
    assert persistent.is_supported(device="cpu") is True
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_ffn", num_experts=384, top_k=6),
            device="cpu",
        )
        is True
    )
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_layer", num_experts=128, top_k=3),
            device="cpu",
        )
        is True
    )
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_layer", num_experts=384, top_k=6),
            device="cpu",
        )
        is False
    )

    # 48 SMs * 2 CTAs/SM = 96 CTAs (GB10): supports w4a8_ffn for both target and draft,
    # while rejecting w4a8_layer and trellismx_pre_ffn.
    monkeypatch.setattr(persistent_api, "get_active_sm_count", lambda dev=None: 48)
    assert persistent.is_supported(device="cpu") is True
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_ffn", num_experts=384, top_k=6),
            device="cpu",
        )
        is True
    )
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_ffn", num_experts=128, top_k=3),
            device="cpu",
        )
        is True
    )
    assert (
        persistent.supports(
            persistent.PersistentQuery(kind="w4a8_layer", num_experts=128, top_k=3),
            device="cpu",
        )
        is False
    )
    assert (
        persistent.supports(
            persistent.PersistentQuery(
                kind="trellismx_pre_ffn",
                num_experts=384,
                top_k=6,
                intermediate=1152,
                oa=4096,
            ),
            device="cpu",
        )
        is False
    )


def test_resolve_workspace_checks_contiguity_and_alignment():
    from b12x.moe.persistent._preparation import _PersistentState

    q = persistent.PersistentQuery(
        kind="w4a8_ffn", num_experts=384, top_k=6, intermediate=576, max_rows=8
    )
    state = _PersistentState(
        query=q,
        config=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
        sm_count=188,
        device=torch.device("cpu"),
        compiled=object(),
        workspace_nbytes=256,
    )
    buf = torch.zeros(1024, dtype=torch.uint8)
    align_off = (-buf.data_ptr()) % 128
    aligned = buf[align_off : align_off + 256]
    assert state._resolve_workspace(aligned) is aligned

    unaligned = buf[align_off + 1 : align_off + 257]
    with pytest.raises(ValueError, match="128-byte aligned"):
        state._resolve_workspace(unaligned)

    non_contig = buf[align_off : align_off + 512 : 2]
    with pytest.raises(ValueError, match="contiguous"):
        state._resolve_workspace(non_contig)


def test_resolve_p8_state_unwraps_composite_capacity_state_and_validates_tokens(
    monkeypatch,
):
    from types import MappingProxyType
    from b12x.moe.fused_moe.trellismx_p8 import _TrellisMxP8CapacityState
    from b12x.moe.persistent import _ops

    checked: list[int] = []
    runtime = object()
    attachment = types.SimpleNamespace(
        runtime=runtime,
        check_runtime=lambda: checked.append(1),
    )
    state_8 = types.SimpleNamespace(max_tokens=8, attachment=attachment, config="cfg8")
    state_32 = types.SimpleNamespace(
        max_tokens=32, attachment=attachment, config="cfg32"
    )
    composite = _TrellisMxP8CapacityState(MappingProxyType({8: state_8, 32: state_32}))

    monkeypatch.setattr(_ops, "plan_from_handle", lambda handle: "fake_plan")
    monkeypatch.setattr(_ops, "require_prepared", lambda plan, comp, dev: composite)

    st, rt = _ops._resolve_p8_state(1, torch.device("cpu"), 8)
    assert st is state_8 and rt is runtime
    st2, rt2 = _ops._resolve_p8_state(1, torch.device("cpu"), 24)
    assert st2 is state_32 and rt2 is runtime
    assert len(checked) == 2

    with pytest.raises(ValueError, match="exceeds prepared MoE capacity"):
        _ops._resolve_p8_state(1, torch.device("cpu"), 33)

    # Single-bucket state also rejects m_tokens > max_tokens and m_tokens <= 0.
    monkeypatch.setattr(_ops, "require_prepared", lambda plan, comp, dev: state_8)
    with pytest.raises(ValueError, match="outside prepared P8 capacity"):
        _ops._resolve_p8_state(1, torch.device("cpu"), 9)
    with pytest.raises(ValueError, match="outside prepared P8 capacity"):
        _ops._resolve_p8_state(1, torch.device("cpu"), 0)


def test_describe_p8_persistent_contract_accepts_prepared_p8_plan(monkeypatch):
    from types import MappingProxyType
    from b12x.moe._shared.p8.launch import P8LaunchConfig
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.plan import P8ProgramSpec
    from b12x.moe.fused_moe.trellismx_p8 import _TrellisMxP8CapacityState
    from b12x.moe.persistent import _preparation

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    spec = P8ProgramSpec.from_options(
        opts,
        rate_set=("k2", "k3", "k4"),
        alphabet="e4m3",
        experts=384,
        hidden=5120,
        intermediate=1152,
        topk=6,
        swiglu_limit=7.0,
        full_coupled=True,
    )
    attachment = types.SimpleNamespace(program_spec=lambda: spec)
    cfg_rp2 = P8LaunchConfig.serving()
    cfg_m32 = P8LaunchConfig(direct_tile_m=32, rp2_stride=cfg_rp2.rp2_stride)
    state_4 = types.SimpleNamespace(
        max_tokens=4, attachment=attachment, config=cfg_m32, experts=None
    )
    state_24 = types.SimpleNamespace(
        max_tokens=24, attachment=attachment, config=cfg_rp2, experts=None
    )
    composite = _TrellisMxP8CapacityState(MappingProxyType({4: state_4, 24: state_24}))

    monkeypatch.setattr(_preparation, "require_prepared", lambda plan, comp: composite)

    c_m4 = persistent.describe_p8_persistent_contract(None, 4, p8_plan="fake_plan")
    assert c_m4 is not None
    # direct_tile_m=32 disables RP2 prepack at small_m=True.
    assert c_m4["p8_input_mode"] == "1plane"
    assert c_m4["supports_prepacked_input"] is False
    assert c_m4["rp2_stride"] == 0

    c_m24 = persistent.describe_p8_persistent_contract(None, 24, p8_plan="fake_plan")
    assert c_m24 is not None
    assert c_m24["p8_input_mode"] == "1plane"
    assert c_m24["supports_prepacked_input"] is True
    assert c_m24["fp16_route_output"] is True


def test_materialize_default_executor_unwraps_resolved_deferred_kernel(monkeypatch):
    from contextlib import contextmanager
    from b12x._lib.compile_plan import DeferredCuTeKernel, ProgramKey
    from b12x.moe._shared.kernels.persistent_layer._layout import (
        materialize_default_executor,
    )
    from b12x.moe.persistent import _preparation

    class _FakeExecutable:
        def __init__(self):
            self._default_executor = None
            self.to_calls = 0

        def to(self, target):
            self.to_calls += 1
            return ("executor", target)

    fake_exec = _FakeExecutable()
    fake_resolved = types.SimpleNamespace(
        _executable=fake_exec,
        to=fake_exec.to,
    )
    deferred = DeferredCuTeKernel(
        ProgramKey(
            dialect="cutedsl",
            key="fake_key_world2",
            name="fake_persistent",
        ),
        memory_key=("fake",),
    )
    deferred._resolved = fake_resolved
    deferred._b12x_persistent_compile_meta = {"kind": "w4a8_ffn"}

    materialize_default_executor(deferred)
    assert fake_exec.to_calls == 1
    assert fake_exec._default_executor == ("executor", None)

    # Also verify make_plan._materialize runs inside torch.cuda.device(ordinal)
    # and keeps the DeferredCuTeKernel wrapper (with metadata) on _PersistentState.compiled.
    device_entered: list[int] = []

    @contextmanager
    def _fake_cuda_device(idx: int):
        device_entered.append(idx)
        yield

    q = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        world_size=2,
    )
    p = persistent.plan(q)
    fake_exec._default_executor = None
    fake_exec.to_calls = 0
    monkeypatch.setattr(
        _preparation, "compile_persistent", lambda *a, **kw: {"kernel": deferred}
    )
    monkeypatch.setattr(_preparation, "load_programs", lambda progs: progs)
    monkeypatch.setattr(_preparation.torch.cuda, "device", _fake_cuda_device)

    selection = types.SimpleNamespace(
        config=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2)
    )
    state = p._materialize(selection, _fake_device(2, sm_count=188))
    assert device_entered == [2]
    assert fake_exec.to_calls == 1
    assert state.compiled is deferred


def test_custom_ops_reject_fuse_post_mhc_and_mismatched_pre_post_plans(monkeypatch):
    from b12x.moe.persistent import _ops

    dummy = torch.zeros((4, 5120), dtype=torch.bfloat16)
    ws = torch.zeros(256, dtype=torch.uint8)

    # prepared_w4a8_ffn_out rejects fuse_post_mhc=True.
    q_mhc = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=576,
        max_rows=8,
        fuse_post_mhc=True,
    )
    monkeypatch.setattr(_ops, "plan_from_handle", lambda h: h)
    monkeypatch.setattr(
        _ops,
        "require_prepared",
        lambda plan, comp, dev: types.SimpleNamespace(query=q_mhc),
    )
    with pytest.raises(ValueError, match="fuse_post_mhc=True"):
        _ops.prepared_w4a8_ffn_out(
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            ws,
            dummy,
            1,
            1.0,
            7.0,
        )

    # prepared_trellismx_ffn_out rejects post_state mode='full_tail', fuse_post_mhc=True, and mismatched queries.
    q_pre = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        mode="ffn_only",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        oa=4096,
        max_rows=8,
    )
    bad_posts = [
        (
            persistent.PersistentQuery(
                kind="trellismx_post_ffn",
                mode="full_tail",
                num_experts=384,
                top_k=6,
                intermediate=1152,
                oa=4096,
                max_rows=8,
            ),
            "mode='ffn_only'",
        ),
        (
            persistent.PersistentQuery(
                kind="trellismx_post_ffn",
                mode="ffn_only",
                num_experts=384,
                top_k=6,
                intermediate=1152,
                oa=4096,
                max_rows=8,
                fuse_post_mhc=True,
            ),
            "fuse_post_mhc=True",
        ),
        (
            persistent.PersistentQuery(
                kind="trellismx_post_ffn",
                mode="ffn_only",
                num_experts=384,
                top_k=6,
                intermediate=768,
                oa=3072,
                max_rows=8,
            ),
            "incompatible persistent queries",
        ),
    ]
    for bad_post, match in bad_posts:
        states = {
            1: types.SimpleNamespace(query=q_pre),
            2: types.SimpleNamespace(query=bad_post),
        }
        monkeypatch.setattr(_ops, "require_prepared", lambda h, comp, dev: states[h])
        with pytest.raises(ValueError, match=match):
            _ops.prepared_trellismx_ffn_out(
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                dummy,
                ws,
                ws,
                dummy,
                dummy,
                dummy,
                dummy,
                1,
                99,
                2,
                1.0,
                7.0,
            )


def test_prepared_trellismx_ffn_out_rejects_p8_geometry_and_buffer_mismatches(
    monkeypatch,
):
    from b12x.moe.persistent import _ops

    q_pre = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        mode="ffn_only",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        oa=4096,
        max_rows=8,
    )
    q_post = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        mode="ffn_only",
        num_experts=384,
        top_k=6,
        intermediate=1152,
        oa=4096,
        max_rows=8,
    )
    states = {
        1: types.SimpleNamespace(query=q_pre),
        2: types.SimpleNamespace(query=q_post),
    }
    monkeypatch.setattr(_ops, "plan_from_handle", lambda h: h)
    monkeypatch.setattr(_ops, "require_prepared", lambda h, comp, dev: states[h])

    m_tokens = 4
    y_norm = torch.zeros((m_tokens, 5120), dtype=torch.bfloat16)
    dummy = torch.zeros((m_tokens, 4), dtype=torch.bfloat16)
    ws = torch.zeros(256, dtype=torch.uint8)
    valid_ids = torch.zeros((m_tokens, 6), dtype=torch.int32)
    valid_weights = torch.zeros((m_tokens, 6), dtype=torch.float32)
    valid_out = torch.zeros((m_tokens, 5120), dtype=torch.bfloat16)

    def _call(
        *,
        y=y_norm,
        ids=valid_ids,
        weights=valid_weights,
        out=valid_out,
        p8_rt=None,
    ):
        rt = p8_rt or types.SimpleNamespace(experts=384, topk=6, hidden=5120)
        monkeypatch.setattr(
            _ops,
            "_resolve_p8_state",
            lambda h, dev, m: (types.SimpleNamespace(config=None), rt),
        )
        _ops.prepared_trellismx_ffn_out(
            y,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            dummy,
            ws,
            ws,
            ids,
            weights,
            dummy,
            out,
            1,
            99,
            2,
            1.0,
            7.0,
        )

    with pytest.raises(ValueError, match="y_norm must have shape"):
        _call(y=torch.zeros((m_tokens, 4096), dtype=torch.bfloat16))

    for bad_rt in [
        types.SimpleNamespace(experts=128, topk=6, hidden=5120),
        types.SimpleNamespace(experts=384, topk=8, hidden=5120),
        types.SimpleNamespace(experts=384, topk=6, hidden=4096),
    ]:
        with pytest.raises(ValueError, match="p8_plan_handle geometry"):
            _call(p8_rt=bad_rt)

    with pytest.raises(ValueError, match="topk_ids_out must be contiguous int32"):
        _call(ids=torch.zeros((m_tokens, 8), dtype=torch.int32))
    with pytest.raises(ValueError, match="topk_ids_out must be contiguous int32"):
        _call(ids=torch.zeros((m_tokens, 6), dtype=torch.int64))
    with pytest.raises(ValueError, match="topk_ids_out must be contiguous int32"):
        _call(ids=torch.zeros((6, m_tokens), dtype=torch.int32).t())

    with pytest.raises(ValueError, match="topk_weights_out must be contiguous float32"):
        _call(weights=torch.zeros((m_tokens, 8), dtype=torch.float32))
    with pytest.raises(ValueError, match="topk_weights_out must be contiguous float32"):
        _call(weights=torch.zeros((m_tokens, 6), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="topk_weights_out must be contiguous float32"):
        _call(weights=torch.zeros((6, m_tokens), dtype=torch.float32).t())

    with pytest.raises(ValueError, match="out must be contiguous bfloat16"):
        _call(out=torch.zeros((m_tokens, 4096), dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="out must be contiguous bfloat16"):
        _call(out=torch.zeros((m_tokens, 5120), dtype=torch.float32))
    with pytest.raises(ValueError, match="out must be contiguous bfloat16"):
        _call(out=torch.zeros((5120, m_tokens), dtype=torch.bfloat16).t())


@pytest.mark.parametrize("csf_inline", [False, True])
@pytest.mark.parametrize("intermediate,m_tokens", [(576, 4), (768, 8)])
def test_w4a8_ffn_plan_prepare_parity_and_graph_replay_sm120(
    csf_inline: bool, intermediate: int, m_tokens: int
):
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        E2M1_LUT,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
        _ref_ffn,
    )

    device = _require_sm120()
    layer = _make_layer(384, device, intermediate=intermediate, sh_dn_k_align=64)
    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    query = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=384,
        top_k=6,
        intermediate=intermediate,
        max_rows=max_rows,
        csf_inline=csf_inline,
    )
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )

    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    out = torch.empty_like(y_norm)
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    w13_rp = layer["rep"].w13_rp
    w2_rp = layer["rep"].w2_rp
    w13_sfb = layer["csf_w13_sfb"] if csf_inline else layer["rep"].w13_sfb
    w2_sfb = layer["csf_w2_sfb"] if csf_inline else layer["rep"].w2_sfb
    sh_gu_vals = layer["sh_gu_w"].weight.values
    sh_gu_scale_mma = layer["sh_gu_w"].weight.scale_mma
    sh_dn_vals = layer["sh_dn_w"].weight.values
    sh_dn_scale_mma = layer["sh_dn_w"].weight.scale_mma

    with PreparationSession(device=device) as session:
        session.prepare(
            (
                plan.request(
                    name="persistent_w4a8_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(
                            state.bind(
                                plan=plan,
                                workspace=ws,
                                y_norm=y_norm,
                                w_router=layer["w_router"],
                                correction_bias=layer["cb"],
                                w13_rp=w13_rp,
                                w13_sfb=w13_sfb,
                                w2_rp=w2_rp,
                                w2_sfb=w2_sfb,
                                sh_gu_vals=sh_gu_vals,
                                sh_gu_scale_mma=sh_gu_scale_mma,
                                sh_dn_vals=sh_dn_vals,
                                sh_dn_scale_mma=sh_dn_scale_mma,
                                out=out,
                                routed_scaling_factor=ROUTED_SCALE,
                                swiglu_limit=SWIGLU_LIMIT,
                            )
                        ),
                        owners=(ws, y_norm, out),
                    ),
                ),
            )
        )

        with kernel_resolution_guard("test_w4a8_ffn"):
            out.zero_()
            persistent.prepared_w4a8_ffn_out(
                y_norm,
                layer["w_router"],
                layer["cb"],
                w13_rp,
                w13_sfb,
                w2_rp,
                w2_sfb,
                sh_gu_vals,
                sh_gu_scale_mma,
                sh_dn_vals,
                sh_dn_scale_mma,
                ws,
                out,
                plan.handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            torch.cuda.synchronize(device)
            eager_out = out.clone()

            # CUDA-graph capture and replay under frozen kernel resolution.
            graph = torch.cuda.CUDAGraph()
            out.zero_()
            with torch.cuda.graph(graph):
                persistent.prepared_w4a8_ffn_out(
                    y_norm,
                    layer["w_router"],
                    layer["cb"],
                    w13_rp,
                    w13_sfb,
                    w2_rp,
                    w2_sfb,
                    sh_gu_vals,
                    sh_gu_scale_mma,
                    sh_dn_vals,
                    sh_dn_scale_mma,
                    ws,
                    out,
                    plan.handle,
                    ROUTED_SCALE,
                    SWIGLU_LIMIT,
                )
            out.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(out, eager_out)

        ref = _ref_ffn(
            top_k=6,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        cos = torch.nn.functional.cosine_similarity(
            eager_out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"cosine similarity too low: {cos}"


@pytest.mark.parametrize("m_tokens", [4, 24])
def test_trellismx_persistent_plans_prepare_parity_and_graph_replay_sm120(
    m_tokens: int,
):
    from b12x.moe.fused_moe import trellismx, trellismx_p8
    from b12x.moe.fused_moe.trellismx_p8_runtime import in_tree_p8_backend
    from b12x.moe._shared.p8.options import P8RuntimeOptions
    from b12x.moe._shared.p8.p8_coupled_scales import tensor_sha256
    from b12x.moe._shared.p8.p8_native_kernel import P8NativeTPMoE, P8TensorSource
    from tests.experimental.b12x.moe.test_trellismx_p8_dsv41_csf_e2m1 import (
        _synthetic_per_expert_v2_dense_sidecar,
    )
    from tests.experimental.b12x.moe.test_trellismx_persistent_layer import (
        _make_non_p8_layer_weights,
        _ref_router,
        _ref_shared_expert,
    )
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
    )

    experts, inter, topk = 384, 1152, 6
    oa = persistent.default_trellismx_oa_for_intermediate(inter)
    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    device = _require_sm120(
        persistent.PersistentQuery(
            kind="trellismx_pre_ffn",
            mode="ffn_only",
            num_experts=experts,
            top_k=topk,
            intermediate=inter,
            oa=oa,
            max_rows=max_rows,
            world_size=1,
        )
    )

    tensors, metadata = _synthetic_per_expert_v2_dense_sidecar(
        experts=experts, hidden=5120, intermediate=inter, world_size=2, rank=0
    )
    gen = torch.Generator(device="cpu").manual_seed(77 + m_tokens)
    suh = (
        (torch.randint(0, 2, (5120,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((5120,), generator=gen))
    ).to(torch.float16)
    svh = (
        (torch.randint(0, 2, (5120,), generator=gen, dtype=torch.int32) * 2 - 1).float()
        * (0.75 + 0.5 * torch.rand((5120,), generator=gen))
    ).to(torch.float16)
    tensors["gate_up_suh_fp16"] = suh
    tensors["down_svh_fp16"] = svh
    metadata["sha256_gate_up_suh_fp16"] = tensor_sha256(suh)
    metadata["sha256_down_svh_fp16"] = tensor_sha256(svh)

    opts = P8RuntimeOptions(
        compact_scale_storage=True,
        compact_input_storage=True,
        rp2_direct_max_tokens=16,
    )
    rt = P8NativeTPMoE(
        P8TensorSource(tensors, metadata),
        device=device,
        tp_rank=0,
        world_size=2,
        layer=0,
        topk=topk,
        hidden=5120,
        intermediate=inter,
        options=opts,
    )
    dev_payload = {k: v.to(device=device) for k, v in tensors.items()}
    base_prepared = trellismx.prepare_trellismx_experts(
        dev_payload,
        metadata,
        num_experts=experts,
        hidden_size=5120,
        intermediate_size=inter,
        top_k=topk,
        device=device,
        global_intermediate_size=inter * 2,
        verify_sha256=False,
    )
    prepared_experts = trellismx_p8.attach_trellismx_p8_runtime(
        base_prepared, rt, backend=in_tree_p8_backend()
    )

    contract = persistent.describe_p8_persistent_contract(prepared_experts, m_tokens)
    assert contract is not None
    assert contract["supports_prepacked_input"] is True

    max_rows = persistent.resolve_layer_max_rows(m_tokens)
    pre_query = persistent.PersistentQuery(
        kind="trellismx_pre_ffn",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        p8_input_mode=str(contract["p8_input_mode"]),
        world_size=1,
    )
    post_query = persistent.PersistentQuery(
        kind="trellismx_post_ffn",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        oa=oa,
        max_rows=max_rows,
        fp16_route_output=bool(contract["fp16_route_output"]),
        has_shared_out=True,
        world_size=1,
    )
    pre_plan = persistent.plan(
        pre_query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    post_plan = persistent.plan(
        post_query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    p8_plan = fused_moe.plan_execution(
        experts=prepared_experts,
        capacity=fused_moe.ExecutionCapacity(max_tokens=m_tokens, top_k=topk),
    )

    w = _make_non_p8_layer_weights(
        num_experts=experts,
        intermediate=inter,
        oa=oa,
        device=device,
        seed=300 + m_tokens,
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(pre_query),
        dtype=torch.uint8,
        device=device,
    )
    topk_ids = torch.zeros((m_tokens, topk), dtype=torch.int32, device=device)
    topk_w = torch.full(
        (m_tokens, topk), 1.0 / topk, dtype=torch.float32, device=device
    )
    shared_out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)
    out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                p8_plan.request(
                    name="p8_routed",
                    prepare_call=lambda state: (
                        lambda scratch: PreparedCall(
                            run=lambda: state.run(
                                state.bind(
                                    a=y_norm,
                                    topk_ids=topk_ids,
                                    topk_weights=topk_w,
                                    output=out,
                                    scratch=scratch,
                                )
                            ),
                            owners=(scratch, y_norm, topk_ids, topk_w, out),
                        )
                    )(
                        torch.zeros(
                            state.scratch.scratch_specs()[0].nbytes,
                            dtype=torch.uint8,
                            device=device,
                        )
                    ),
                ),
                pre_plan.request(
                    name="trellismx_pre_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None,
                        owners=(ws,),
                    ),
                ),
                post_plan.request(
                    name="trellismx_post_ffn",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None,
                        owners=(ws,),
                    ),
                ),
            )
        )

        p8_scratch = torch.zeros(
            p8_plan.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
        )
        with kernel_resolution_guard("test_trellismx_persistent"):
            out.zero_()
            persistent.prepared_trellismx_ffn_out(
                y_norm,
                w["w_router"],
                w["cb"],
                w["sh_gu_vals"],
                w["sh_gu_scale_mma"],
                w["sh_dn_vals"],
                w["sh_dn_scale_mma"],
                ws,
                p8_scratch,
                topk_ids,
                topk_w,
                shared_out,
                out,
                pre_plan.handle,
                p8_plan.handle,
                post_plan.handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            torch.cuda.synchronize(device)
            eager_out = out.clone()
            eager_shared = shared_out.clone()
            eager_topk_ids = topk_ids.clone()

            # CUDA-graph capture & replay under frozen kernel resolution.
            graph = torch.cuda.CUDAGraph()
            out.zero_()
            with torch.cuda.graph(graph):
                persistent.prepared_trellismx_ffn_out(
                    y_norm,
                    w["w_router"],
                    w["cb"],
                    w["sh_gu_vals"],
                    w["sh_gu_scale_mma"],
                    w["sh_dn_vals"],
                    w["sh_dn_scale_mma"],
                    ws,
                    p8_scratch,
                    topk_ids,
                    topk_w,
                    shared_out,
                    out,
                    pre_plan.handle,
                    p8_plan.handle,
                    post_plan.handle,
                    ROUTED_SCALE,
                    SWIGLU_LIMIT,
                )
            out.zero_()
            shared_out.zero_()
            topk_ids.zero_()
            graph.replay()
            torch.cuda.synchronize(device)
            assert torch.equal(shared_out, eager_shared)
            assert torch.equal(topk_ids, eager_topk_ids)
            graph_cos = torch.nn.functional.cosine_similarity(
                out.float().reshape(-1), eager_out.float().reshape(-1), dim=0
            ).item()
            assert graph_cos > 0.99999, f"TrellisMX graph replay drift: {graph_cos}"
            torch.testing.assert_close(
                out.float(), eager_out.float(), rtol=2e-2, atol=2e-2
            )

            # Mutate input in place and verify graph replay computes fresh outputs.
            y_norm_alt = (
                torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device)
                * 0.25
            ).contiguous()
            y_norm.copy_(y_norm_alt)
            graph.replay()
            torch.cuda.synchronize(device)
            assert not torch.equal(out, eager_out)

        # Compare against unfused P8 + reference shared expert on the same routing.
        ref_ids, ref_w = _ref_router(y_norm, w["w_router"], w["cb"], top_k=topk)
        assert torch.equal(topk_ids, ref_ids)
        ref_routed = torch.empty_like(out)
        p8_ref_scratch = torch.zeros_like(p8_scratch)
        rt(y_norm, topk_w, topk_ids, out=ref_routed, scratch=p8_ref_scratch)
        ref_sh = _ref_shared_expert(
            y_norm,
            w["sh_gu_q"],
            w["sh_gu_s"],
            w["sh_dn_q"],
            w["sh_dn_s"],
            intermediate=inter,
        )
        ref_combined = (ref_routed.float() + ref_sh.float()).to(torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref_combined.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.999, f"TrellisMX persistent cosine similarity too low: {cos}"


def test_w4a8_persistent_custom_op_torch_compile_fullgraph_sm120():
    from b12x.quantization import mxfp8
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
    )

    device = _require_sm120()
    inter, m_tokens, experts, topk = 576, 4, 384, 6
    layer = _make_layer(experts, device, intermediate=inter, sh_dn_k_align=64)
    query = persistent.PersistentQuery(
        kind="w4a8_ffn",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        max_rows=persistent.resolve_layer_max_rows(m_tokens),
        world_size=1,
        csf_inline=False,
    )
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    sh_gu_scale = mxfp8.dense_scale_storage(layer["sh_gu_w"].weight.scale_mma)
    sh_dn_scale = mxfp8.dense_scale_storage(layer["sh_dn_w"].weight.scale_mma)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="w4a8_compile",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None, owners=(ws,)
                    ),
                ),
            )
        )
        handle = plan.handle

        def _fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            persistent.prepared_w4a8_ffn_out(
                x,
                layer["w_router"],
                layer["cb"],
                layer["rep"].w13_rp,
                layer["rep"].w13_sfb,
                layer["rep"].w2_rp,
                layer["rep"].w2_sfb,
                layer["sh_gu_w"].weight.values,
                sh_gu_scale,
                layer["sh_dn_w"].weight.values,
                sh_dn_scale,
                ws,
                out,
                handle,
                ROUTED_SCALE,
                SWIGLU_LIMIT,
            )
            return out

        compiled = torch.compile(_fn, fullgraph=True)
        with kernel_resolution_guard("test_w4a8_torch_compile"):
            eager_out = _fn(y_norm)
            compiled_out = compiled(y_norm)
            torch.cuda.synchronize(device)
            assert torch.equal(compiled_out, eager_out)


def test_w4a8_layer_plan_ffn_only_sm120():
    from tests.experimental.b12x.moe.test_w4a8_persistent_ffn import (
        E2M1_LUT,
        ROUTED_SCALE,
        SWIGLU_LIMIT,
        _make_layer,
        _ref_ffn,
    )

    inter, m_tokens, experts, topk = 576, 4, 384, 6
    query = persistent.PersistentQuery(
        kind="w4a8_layer",
        mode="ffn_only",
        num_experts=experts,
        top_k=topk,
        intermediate=inter,
        max_rows=persistent.resolve_layer_max_rows(m_tokens),
        world_size=1,
        csf_inline=False,
    )
    device = _require_sm120(query)
    layer = _make_layer(experts, device, intermediate=inter, sh_dn_k_align=64)
    plan = persistent.plan(
        query,
        device=device,
        override=persistent.PersistentConfig(backend="cutedsl", ctas_per_sm=2),
    )
    y_norm = (
        torch.randn((m_tokens, 5120), dtype=torch.bfloat16, device=device) * 0.25
    ).contiguous()
    ws = torch.zeros(
        persistent.workspace_nbytes_for_query(query), dtype=torch.uint8, device=device
    )
    out = torch.empty((m_tokens, 5120), dtype=torch.bfloat16, device=device)

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare(
            (
                plan.request(
                    name="w4a8_layer_ffn_only",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: None, owners=(ws,)
                    ),
                ),
            )
        )
        with kernel_resolution_guard("test_w4a8_layer_ffn_only"):
            binding = persistent.bind(
                plan,
                workspace=ws,
                y_norm=y_norm,
                w_router=layer["w_router"],
                correction_bias=layer["cb"],
                w13_rp=layer["rep"].w13_rp,
                w13_sfb=layer["rep"].w13_sfb,
                w2_rp=layer["rep"].w2_rp,
                w2_sfb=layer["rep"].w2_sfb,
                sh_gu_vals=layer["sh_gu_w"].weight.values,
                sh_gu_scale_mma=layer["sh_gu_w"].weight.scale_mma,
                sh_dn_vals=layer["sh_dn_w"].weight.values,
                sh_dn_scale_mma=layer["sh_dn_w"].weight.scale_mma,
                combined_out=out,
                routed_scaling_factor=ROUTED_SCALE,
                swiglu_limit=SWIGLU_LIMIT,
            )
            persistent.run(binding)
            torch.cuda.synchronize(device)

        ref = _ref_ffn(
            top_k=topk,
            score_func="sqrtsoftplus",
            y_norm=y_norm,
            w_router=layer["w_router"],
            cb=layer["cb"],
            vcb=None,
            image_mask=None,
            num_valid_tokens=None,
            w13_raw=layer["w13_raw"],
            w13_sf=layer["w13_sf"],
            w2_raw=layer["w2_raw"],
            w2_sf=layer["w2_sf"],
            sh_gu_q=layer["sh_gu_q"],
            sh_gu_s=layer["sh_gu_s"],
            sh_dn_q=layer["sh_dn_q"],
            sh_dn_s=layer["sh_dn_s"],
            lut=E2M1_LUT.to(device),
        )
        cos = torch.nn.functional.cosine_similarity(
            out.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos > 0.998, f"w4a8_layer ffn_only cosine similarity too low: {cos}"
