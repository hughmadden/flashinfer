"""Regression tests for b12x MoE CSF autotune undeclared-program checks.

Covers GB10 (SM121) multi-rank prefill shapes with compressed scale factors
(CSF), ensuring PreparationSession autotuning never leaks untuned weight-load
CSF carriers from ``_FusedMoeState.experts`` into ``used - expected`` and that
prequantized W4A8 route-plan payloads match runtime ``full_route_plan``.
"""

from __future__ import annotations

from contextlib import nullcontext
import hashlib
from dataclasses import dataclass, replace
from types import MappingProxyType, SimpleNamespace

import pytest
import torch

from b12x._lib import compile_plan
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    ProgramKey,
    attach_programs,
    load_materialized_programs,
    observe_programs,
    retain_compiled_programs,
)
from b12x._lib.quant import csf_blocks_tuning, nvfp4_csf
from b12x._lib.quant.csf_blocks import CsfBlockPayload, Nvfp4CompactBlockPlane
from b12x._lib.quant.nvfp4_csf import Nvfp4CsfDecoder
from b12x.moe import fused_moe
from b12x.moe.fused_moe import ExecutionCapacity, _impl, _preparation as moe_prep
from b12x.moe.fused_moe._impl import (
    B12XFP4ExpertWeights,
    _PreparedWeightRepresentation,
    _w4a8_dynamic_materialized_enabled,
    plan_b12x_fp4_moe_weights,
    plan_tp_moe_scratch,
)
from b12x.moe.fused_moe._preparation import (
    _FusedMoeCapacityState,
    _FusedMoePrograms,
    _FusedMoeState,
    _W4A16PrimaryLaunches,
    _control_snapshot,
    _dynamic_program_arguments,
    _dynamic_route_plan_payloads,
    _lower_caps,
)
from b12x.moe.fused_moe._tuning import MoeDecodeConfig, MoeDecodeQuery
from b12x.moe.fused_moe.planning import (
    ActivationMode,
    ActivationSpec,
    MoEGeometry,
    plan_weights,
)
from b12x.moe.fused_moe.source import (
    PackedSource,
    PackedSourceFormat,
    W13Layout,
)
from b12x.moe.fused_moe.weights import PreparedExperts
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    PreparationSession,
    PreparedCall,
)
from b12x.preparation._cache import SelectionCache
from b12x.preparation import session as session_module

GB10_IDENTITY = DeviceIdentity(
    vendor="nvidia",
    compute_capability=(12, 1),
    sm_count=48,
    product_name="NVIDIA GB10",
)
GB202_IDENTITY = DeviceIdentity("nvidia", (12, 0), 188, "NVIDIA GB202")
AD102_IDENTITY = DeviceIdentity("nvidia", (8, 9), 128, "NVIDIA AD102")


def _program_key(name: str, seed: object, *, dialect: str = "cute") -> ProgramKey:
    digest = hashlib.sha256(repr((dialect, name, seed)).encode()).hexdigest()
    return ProgramKey(dialect, digest, name)


def _program(name: str, seed: object, *, dialect: str = "cute") -> CompiledCuTeProgram:
    return CompiledCuTeProgram(lambda: None, _program_key(name, seed, dialect=dialect))


@dataclass(frozen=True)
class _CpuCsfBlockPayload(CsfBlockPayload):
    """CPU-hostable CsfBlockPayload for host-only PreparationSession tests."""

    def validate(self):
        return None


@dataclass(frozen=True)
class _CpuCsfPlane(Nvfp4CompactBlockPlane):
    """Nvfp4CompactBlockPlane exposing cuda:0 metadata without CUDA allocation."""

    @property
    def fixed(self):
        return SimpleNamespace(device=torch.device("cuda", 0))


def _fake_csf_plane(
    *,
    num_experts: int,
    rows: int,
    columns: int,
    quantization: str,
    destination: int,
    groups_per_task: int = 8,
    shared_exceptions: bool = True,
) -> Nvfp4CompactBlockPlane:
    """Build a CPU-only Nvfp4CompactBlockPlane with valid geometry metadata."""
    scales = _CpuCsfBlockPayload(
        storage=torch.empty(1, dtype=torch.uint8),
        rows=rows,
        columns=columns,
        num_experts=num_experts,
        quantization=quantization,
        native_codes=True,
        group_record_bytes=3,
        destination=destination,
        sections=1,
    )
    return _CpuCsfPlane(
        scales=scales,
        layout=int(destination == 1),
        groups_per_task=groups_per_task,
        shared_exceptions=shared_exceptions,
    )


def _fake_prepared_experts(
    *,
    num_experts: int,
    hidden_size: int,
    intermediate_size: int,
    source_format: str,
    quant_mode: str,
    w13_layout: str,
    bits: int,
    destination: int,
    a4_prefill: bool | None = None,
) -> tuple[PreparedExperts, set[ProgramKey]]:
    """Create PreparedExperts carrying an untuned weight-load Nvfp4CsfDecoder."""
    group = 16 if source_format == "modelopt_nvfp4" else 32
    quantization = "nvfp4" if source_format == "modelopt_nvfp4" else "mxfp4"
    first = _fake_csf_plane(
        num_experts=num_experts,
        rows=2 * intermediate_size,
        columns=hidden_size // group,
        quantization=quantization,
        destination=destination,
    )
    second = _fake_csf_plane(
        num_experts=num_experts,
        rows=hidden_size,
        columns=intermediate_size // group,
        quantization=quantization,
        destination=destination,
    )
    # Weight-load Nvfp4CsfDecoder.prepare() always compiles with bitmap_routes=True
    # (num_experts != 0) and untuned default (groups_per_task=8, shared_exceptions=True).
    untuned_programs = (
        _program(
            "quant.nvfp4_csf_pair", ("untuned", first.geometry, second.geometry, False)
        ),
        _program(
            "quant.nvfp4_csf_pair", ("untuned", first.geometry, second.geometry, True)
        ),
    )
    untuned_routing = (
        _program("quant.csf_active_experts", ("untuned", False, num_experts, False)),
        _program("quant.csf_active_experts", ("untuned", True, num_experts, False)),
    )
    untuned_mapped = (
        _program(
            "quant.nvfp4_csf_pair",
            ("untuned_mapped", first.geometry, second.geometry, False),
        ),
        _program(
            "quant.nvfp4_csf_pair",
            ("untuned_mapped", first.geometry, second.geometry, True),
        ),
    )
    untuned_mapped_routing = (
        _program("quant.csf_active_experts", ("untuned", False, num_experts, True)),
        _program("quant.csf_active_experts", ("untuned", True, num_experts, True)),
    )
    untuned_decoder = Nvfp4CsfDecoder(
        first=first,
        second=second,
        programs=untuned_programs,
        routing_programs=untuned_routing,
        active=torch.empty(num_experts, dtype=torch.int32),
        bitmap_routes=True,
        direct_routes=False,
        mapped_programs=untuned_mapped,
        mapped_routing_programs=untuned_mapped_routing,
    )
    untuned_keys = {
        carrier.__b12x_programs__[0]
        for group_carriers in (
            untuned_programs,
            untuned_routing,
            untuned_mapped,
            untuned_mapped_routing,
        )
        for carrier in group_carriers
    }

    activation_mode = ActivationMode.A16 if quant_mode == "w4a16" else ActivationMode.A8
    base_plan = plan_weights(
        source=PackedSource(
            format=PackedSourceFormat(source_format),
            w13_layout=W13Layout(w13_layout),
        ),
        activation=ActivationSpec(
            mode=activation_mode,
            nonlinearity="silu",
            io_dtype=torch.bfloat16,
            a4_prefill=a4_prefill,
        ),
        geometry=MoEGeometry(
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
        ),
    )
    impl_weight_plan = replace(base_plan._impl, csf_inline_scales=True)
    public_weight_plan = replace(
        base_plan, scale_compression="csf", _impl=impl_weight_plan
    )
    empty_u8 = torch.empty(1, dtype=torch.uint8)
    ones_f32 = torch.ones(num_experts, dtype=torch.float32)
    required_layout = impl_weight_plan.required_weight_layout(quant_mode)
    representation = (
        None
        if required_layout is None
        else _PreparedWeightRepresentation(
            quant_mode=quant_mode,
            layout=required_layout,
            value=SimpleNamespace(
                w13=empty_u8,
                w2=empty_u8,
                w13_scale=empty_u8,
                w2_scale=empty_u8,
            ),
        )
    )
    impl_weights = B12XFP4ExpertWeights(
        plan=impl_weight_plan,
        w1_fp4=empty_u8,
        w1_blockscale=empty_u8,
        w2_fp4=empty_u8,
        w2_blockscale=empty_u8,
        w1_alphas=ones_f32,
        w2_alphas=ones_f32,
        a1_gscale=ones_f32,
        a2_gscale=ones_f32,
        representation=representation,
        nvfp4_csf=untuned_decoder,
        a4_prefill_scales=bool(a4_prefill),
    )
    experts = PreparedExperts(plan=public_weight_plan, _impl=impl_weights)
    return experts, untuned_keys


def _pair_key(first, second, ids64, *, mapped=False, fuse_tasks=False, plane_select=0):
    seed = (first, second, ids64, mapped, fuse_tasks, plane_select)
    return _program_key("quant.nvfp4_csf_pair", seed)


def _patch_cpu_moe_session(monkeypatch, tmp_path, *, identity=GB10_IDENTITY):
    """Patch compile factories and GPU timing so PreparationSession runs on CPU."""
    compiled_store: dict[ProgramKey, CompiledCuTeProgram] = {}

    def register(carrier: CompiledCuTeProgram) -> CompiledCuTeProgram:
        key = carrier.__b12x_programs__[0]
        compile_plan.record_program(key)
        if not compile_plan.planning():
            compiled_store[key] = carrier
        return carrier

    # Keep the real expansion and split factories: their geometry, ID widths,
    # plane selection and mapping must agree between discovery and materialization.
    def fake_pair(*args, **kwargs):
        return register(CompiledCuTeProgram(lambda: None, _pair_key(*args, **kwargs)))

    def fake_routing(ids64, bitmap_experts, *, mapped=False):
        seed = (ids64, bitmap_experts, mapped)
        return register(_program("quant.csf_active_experts", seed))

    def fake_dynamic(*args, **kwargs):
        seed = (args, tuple(sorted(kwargs.items())))
        name = f"moe.split.{kwargs['split_phase_launch']}.{kwargs['topk_ids_dtype']}"
        return register(_program(name, seed)), None

    def fake_compile_fused_moe(
        query_payload,
        config_payload,
        weight_payload,
        scale_counts,
        ordinal,
        fp32_atomic_source=None,
    ):
        compile_config = dict(config_payload)
        del compile_config["max_active_clusters"]  # Runtime-only tuning knob.
        carrier = register(
            _program(
                "moe.fused",
                (query_payload, compile_config, weight_payload, scale_counts, ordinal),
            )
        )
        return attach_programs(
            _FusedMoePrograms(
                fused_launches=(),
                topk_sum_launches=(),
                mixed_trellis_launches=(),
                exl3_roofline_launches=None,
                route_pack_launches=None,
                w4a16=None,
                compact=None,
                nvfp4_decode_tc=None,
                launchers=(carrier,),
                trellismx=(),
                sm89=carrier if identity == AD102_IDENTITY else None,
            ),
            carrier,
        )

    def fake_compile_route_topk(query_payload, ordinal):
        return register(
            _program(
                "moe.route_topk", tuple(sorted(query_payload.items())), dialect="triton"
            )
        )

    def fake_compile_dynamic_route_plan(payload, ordinal):
        return (
            register(
                _program(
                    "moe.dynamic_route_plan",
                    tuple(sorted(payload.items())),
                    dialect="triton",
                )
            ),
        )

    monkeypatch.setattr(torch.cuda, "device", nullcontext)
    monkeypatch.setattr(csf_blocks_tuning, "compile_nvfp4_csf_pair", fake_pair)
    monkeypatch.setattr(csf_blocks_tuning, "compile_csf_active_experts", fake_routing)
    monkeypatch.setattr(nvfp4_csf, "compile_nvfp4_csf_pair", fake_pair)
    monkeypatch.setattr(_impl, "_get_dynamic_kernel", fake_dynamic)
    monkeypatch.setattr(moe_prep, "compile_fused_moe", fake_compile_fused_moe)
    monkeypatch.setattr(moe_prep, "compile_route_topk", fake_compile_route_topk)
    monkeypatch.setattr(
        moe_prep, "compile_dynamic_route_plan", fake_compile_dynamic_route_plan
    )
    monkeypatch.setattr(
        moe_prep,
        "_scratch_memory",
        lambda caps: fused_moe._preparation.MemoryRequirements(),
    )
    monkeypatch.setattr(
        csf_blocks_tuning,
        "scratch_tensor",
        lambda scratch, specs, owner="": scratch,
    )

    # Exercise CompileJob.invoke and the real metadata/compile checks rather
    # than maintaining a separate, incomplete dispatch table here.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        compile_plan,
        "compiled_program_available",
        lambda key: key in compiled_store,
    )
    monkeypatch.setattr(
        session_module,
        "compiled_program_available",
        lambda key: key in compiled_store,
    )

    from b12x._lib import program_cache as program_cache_module
    from b12x.preparation._measurement import RaceMeasurements

    monkeypatch.setattr(PreparationSession, "_gpu_scope", lambda self: nullcontext())
    monkeypatch.setattr(PreparationSession, "_synchronize", lambda self: None)
    monkeypatch.setattr(program_cache_module, "stack_limit_bytes", lambda: 1024)

    def capability(device=None):
        return identity.compute_capability

    props = SimpleNamespace(
        name=identity.product_name,
        major=identity.compute_capability[0],
        minor=identity.compute_capability[1],
        multi_processor_count=identity.sm_count,
        shared_memory_per_block_optin=101376,
    )
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device=None: props)
    monkeypatch.setattr(torch.cuda, "get_device_capability", capability)
    monkeypatch.setattr(_impl, "_device_compute_capability", capability)

    def fake_measure(self, trials, **kwargs):
        del self, kwargs
        yield "gpu"
        # Pick the last candidate so CSF expansion selects a non-default
        # (groups_per_task, shared_exceptions) configuration during tuning.
        return RaceMeasurements(
            latencies_us=tuple(float(len(trials) - idx) for idx in range(len(trials))),
            overlapped_samples=0,
        )

    monkeypatch.setattr(session_module.PreparationJob, "_measure", fake_measure)

    device = DetectedDevice(ordinal=0, identity=identity)
    engine = PreparationSession(
        device=device,
        autotune=True,
        compile_workers=0,
        prime=False,
        reclaim_programs=False,
    )
    engine._cache = SelectionCache(
        tmp_path, {"schema_version": 23, "tuning_cache_version": 1}
    )
    return engine


@pytest.mark.parametrize("tokens", [8192, 16384])
@pytest.mark.parametrize("prequantized", [True, False])
def test_gb10_tp4_deepseek_v41_csf_prefill_autotune_has_no_undeclared_programs(
    tmp_path, monkeypatch, tokens, prequantized
):
    """GB10 TP4 DeepSeek-V4.1 8K/16K prefill with CSF must not leak untuned decoder carriers."""
    with _patch_cpu_moe_session(monkeypatch, tmp_path) as engine:
        _prepare_deepseek_csf(engine, tokens, prequantized)


def _prepare_deepseek_csf(
    engine, tokens, prequantized, *, override=None, skip_zero_scatter=False
):
    experts, untuned_keys = _fake_prepared_experts(
        num_experts=384,
        hidden_size=5120,
        intermediate_size=576,
        source_format="fp4_e8m0_k32",
        quant_mode="w4a8_mx",
        w13_layout="w31",
        bits=1,
        destination=3,
    )
    scale_plan = fused_moe.plan_scale_expansion(
        experts, routes=tokens * 6, ids_dtype=torch.int32
    )
    moe_plan = replace(
        fused_moe.plan_execution(
            experts=experts,
            capacity=ExecutionCapacity(
                max_tokens=tokens,
                top_k=6,
                input_format="mxfp8" if prequantized else "bf16",
                skip_zero_scatter=skip_zero_scatter,
            ),
            override=override,
            scale_expansion=scale_plan,
        ),
        _device=torch.device("cuda", 0),
    )

    scale_name = f"prefill{tokens}.layer0.experts/scales"
    moe_name = f"prefill{tokens}.layer0.experts"

    def call(state):
        return PreparedCall(run=lambda: None, produce=lambda: None, owners=(state,))

    scale_req = scale_plan.request(
        name=scale_name,
        prepare_call=call,
        benchmark_call=call,
    )
    moe_req = moe_plan.request(
        name=moe_name,
        prepare_call=call,
        benchmark_call=call,
        dependencies=(scale_name,),
    )

    engine.prepare((scale_req, moe_req))
    state = moe_plan.prepared.state
    assert isinstance(state, _FusedMoeState)
    with retain_compiled_programs(), observe_programs() as observed:
        load_materialized_programs(state)
    assert observed and observed.isdisjoint(untuned_keys)
    declared = moe_plan.prepared.programs
    assert declared.isdisjoint(untuned_keys)
    # The scale dependency also declares task-fused programs not used by MoE.
    tasks = set(compile_plan.program_keys(scale_plan.prepared.state.task_programs))
    assert observed == declared - tasks
    assert len(tasks) == 2 and tasks <= declared
    return state, scale_plan.prepared, observed


@pytest.mark.parametrize(
    "arch, inline, asymmetric, skip_zero, nplanes, nphases",
    [
        pytest.param(GB10_IDENTITY, False, False, False, 8, 4, id="shared-sfb"),
        pytest.param(GB10_IDENTITY, False, True, False, 8, 0, id="inline-fc2"),
        pytest.param(GB10_IDENTITY, True, False, False, 0, 0, id="inline-both"),
        pytest.param(GB202_IDENTITY, True, False, True, 0, 4, id="sm120-skip-zero"),
        pytest.param(AD102_IDENTITY, False, False, False, 0, 0, id="sm89-expanded"),
    ],
)
def test_csf_split_program_trace(
    tmp_path, monkeypatch, arch, inline, asymmetric, skip_zero, nplanes, nphases
):
    """Pin each trace: a fully inline autotune winner can hide broken split jobs."""
    config = MoeDecodeConfig(
        backend="dynamic",
        route_planner="internal",
        max_active_clusters=None,
        dynamic_tile_m=128,
        dynamic_route_mode="grouped",
        csf_inline_scales=inline,
        csf_inline_phase2=asymmetric,
    )
    with _patch_cpu_moe_session(monkeypatch, tmp_path, identity=arch) as engine:
        state, expansion, observed = _prepare_deepseek_csf(
            engine,
            8192,
            prequantized=True,
            override=config,
            skip_zero_scatter=skip_zero,
        )
        assert state.config == config
        expected_sm89 = state.launchers[0] if arch == AD102_IDENTITY else None
        assert state.sm89_launches is expected_sm89
        decoder = state.execution_experts.nvfp4_csf
        geometry = (expansion.state.first.geometry, expansion.state.second.geometry)
        assert (decoder.first.geometry, decoder.second.geometry) == geometry
        assert geometry[0] != state.experts._impl.nvfp4_csf.first.geometry
        expected = set()
        for mapped, plane, programs in (
            (False, 1, decoder.plane1_programs),
            (False, 2, decoder.plane2_programs),
            (True, 1, decoder.mapped_plane1_programs),
            (True, 2, decoder.mapped_plane2_programs),
        ):
            if not nplanes:
                assert programs is None
                continue
            keys = tuple(
                _pair_key(*geometry, ids64, mapped=mapped, plane_select=plane)
                for ids64 in (False, True)
            )
            assert compile_plan.program_keys(programs) == keys
            expected.update(keys)
        assert len(expected) == nplanes
        assert {
            k for k in observed - expansion.programs if k.name == "quant.nvfp4_csf_pair"
        } == expected
        split = [k.name for k in observed if k.name.startswith("moe.split.")]
        assert len(split) == nphases
        assert sorted(split) == [
            f"moe.split.{phase}.{dtype}"
            for phase in ((1, 2) if nphases else ())
            for dtype in (torch.int32, torch.int64)
        ]


def test_gb10_tp2_qwen4_35b_csf_a16_prefill_autotune_has_no_undeclared_programs(
    tmp_path, monkeypatch
):
    """GB10 TP2 Qwen4-35B-A3B 4K prefill with CSF + forced A16 (a4_prefill) must not leak untuned CSF carriers."""
    experts, untuned_keys = _fake_prepared_experts(
        num_experts=256,
        hidden_size=2048,
        intermediate_size=256,
        source_format="modelopt_nvfp4",
        quant_mode="w4a16",
        w13_layout="w13",
        bits=4,
        destination=1,
        a4_prefill=True,
    )
    scale_plan = fused_moe.plan_scale_expansion(
        experts, routes=4096 * 8, ids_dtype=torch.int32
    )
    moe_plan = replace(
        fused_moe.plan_execution(
            experts=experts,
            capacity=ExecutionCapacity(max_tokens=4096, top_k=8),
            scale_expansion=scale_plan,
            invocation=FrozenMapping({"a4_prefill": True}),
        ),
        _device=torch.device("cuda", 0),
    )

    scale_name = "prefill4096.layer0.moe.experts/scales"
    moe_name = "prefill4096.layer0.moe.experts"

    scale_req = scale_plan.request(
        name=scale_name,
        prepare_call=lambda state: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=(state,)
        ),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=(state,)
        ),
    )
    moe_req = moe_plan.request(
        name=moe_name,
        prepare_call=lambda state: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=(state,)
        ),
        benchmark_call=lambda state: PreparedCall(
            run=lambda: None, produce=lambda: None, owners=(state,)
        ),
        dependencies=(scale_name,),
    )

    with _patch_cpu_moe_session(monkeypatch, tmp_path) as engine:
        engine.prepare((scale_req, moe_req))
        state = moe_plan.prepared.state
        assert isinstance(state, _FusedMoeState)
        with retain_compiled_programs(), observe_programs() as observed:
            load_materialized_programs(state)
        assert observed.isdisjoint(untuned_keys)
        assert moe_plan.prepared.programs


def test_fused_moe_state_and_capacity_dependencies_exclude_untuned_experts():
    """_FusedMoeState and _FusedMoeCapacityState expose active carriers without walking experts."""
    untuned = _program("quant.nvfp4_csf_pair", "untuned")
    active = _program("moe.dynamic", "active")
    route = _program("moe.route_topk", "route", dialect="triton")
    w4a16_packed = _program("moe.w4a16", "packed")
    trellis_prog = _program("moe.trellismx", "boundary")
    sm89_prog = _program("moe.sm89", "fc1")

    @dataclass(frozen=True)
    class _StubExperts:
        carrier: object

    w4a16_launches = _W4A16PrimaryLaunches(
        tokens=16,
        route_mode="packed",
        packed=w4a16_packed,
        packed_mapped=None,
        direct=None,
        direct_mapped=None,
        topk_sum=None,
        mapped_topk_sum=None,
        route_pack=None,
    )
    state = _FusedMoeState(
        experts=_StubExperts(carrier=untuned),
        scratch=SimpleNamespace(),
        config=MoeDecodeConfig(
            backend="dynamic",
            route_planner="internal",
            max_active_clusters=None,
            dynamic_tile_m=64,
            dynamic_route_mode="grouped",
        ),
        route_query=SimpleNamespace(),
        launchers=(active,),
        route_launcher=route,
        w4a16_launches=w4a16_launches,
        execution_experts=_StubExperts(carrier=untuned),
        trellismx_programs=(trellis_prog,),
        sm89_launches=sm89_prog,
    )
    capacity_state = _FusedMoeCapacityState(
        variants=MappingProxyType({16: state}), a16_max_tokens=0
    )

    expected = {
        active.__b12x_programs__[0],
        route.__b12x_programs__[0],
        w4a16_packed.__b12x_programs__[0],
        trellis_prog.__b12x_programs__[0],
        sm89_prog.__b12x_programs__[0],
    }
    for target in (state, capacity_state):
        with retain_compiled_programs(), observe_programs() as observed:
            load_materialized_programs(target)
        assert observed == expected
        assert untuned.__b12x_programs__[0] not in observed


@pytest.mark.parametrize(
    ("output_layout", "intermediate_size", "expected_full"),
    [
        ("token", 512, True),
        ("routes", 512, False),
        ("token", 576, True),
        ("routes", 576, True),
    ],
)
def test_prequantized_dynamic_route_plan_payload_matches_runtime_full_route_plan(
    output_layout, intermediate_size, expected_full
):
    """_dynamic_route_plan_payloads must match runtime materialize_intermediate / full_route_plan."""
    controls = _control_snapshot(a4_prefill=None)
    wp = plan_b12x_fp4_moe_weights(
        quant_modes=("w4a8_mx",),
        csf_inline_scales=True,
        source_format="fp4_e8m0_k32",
        activation="silu",
        params_dtype=torch.bfloat16,
        num_experts=256,
        hidden_size=4096,
        intermediate_size=intermediate_size,
        w13_layout="w31",
    )
    query = MoeDecodeQuery(
        quant_mode="w4a8_mx",
        quant_modes=("w4a8_mx",),
        source_format="fp4_e8m0_k32",
        activation="silu",
        io_dtype="bfloat16",
        num_experts=256,
        hidden_size=4096,
        intermediate_size=intermediate_size,
        top_k=8,
        num_tokens=512,
        routed_rows=512 * 8,
        route_num_experts=None,
        route_logits_dtype=None,
        apply_router_weight_on_input=False,
        collect_activation_amax=False,
        deterministic_output=False,
        output_layout=output_layout,
        swiglu_limit=None,
        swiglu_alpha=None,
        swiglu_beta=None,
        w13_layout="w31",
        weight_layouts=("w4a8_rp",),
        w4a16_weight_layout=None,
        w4a16_scale_format=None,
        w4a16_block_size_m=None,
        fast_math=True,
        numerical_recipe=None,
        controls=controls,
        csf_inline_scales=True,
        prequantized_input=True,
    )
    config = MoeDecodeConfig(
        backend="dynamic",
        route_planner="triton",
        max_active_clusters=None,
        dynamic_tile_m=64,
        dynamic_route_mode="grouped",
    )
    caps = _lower_caps(query, config, wp, torch.device("cuda", 0))
    scratch = plan_tp_moe_scratch(caps, prewarm_launches=False)
    payloads = _dynamic_route_plan_payloads(scratch.launch_plan, caps)
    assert len(payloads) == 2
    dynamic = _dynamic_program_arguments(scratch.launch_plan, caps)
    runtime_materialize = (
        not dynamic["raw_routes"]
        and _w4a8_dynamic_materialized_enabled(
            quant_mode="w4a8_mx",
            activation="silu",
            num_tokens=512,
            routed_rows=512 * 8,
            num_experts=256,
            k=4096,
            n=dynamic["n"],
            w4a8_repacked=dynamic["w4a8_repacked"],
            share_input_across_experts=dynamic["share_input_across_experts"],
            deterministic_output=False,
            planned_tile_m=64,
        )
    ) or dynamic["w4a8_n64_repacked"]
    runtime_full = bool(
        runtime_materialize and 64 in {16, 64, 128} and not dynamic["direct_routing"]
    )
    assert runtime_full is expected_full
    for payload in payloads:
        assert payload["full_route_plan"] is runtime_full
