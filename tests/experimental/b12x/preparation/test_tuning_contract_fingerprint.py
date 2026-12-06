"""Deterministic AST/source fingerprinting on TuningContract and rank-symmetric MoE queries."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x._lib.source_dependencies import SourceDependencies
from b12x.moe import fused_moe
from b12x.moe.fused_moe import _preparation as moe_prep
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    FrozenMapping,
    Knob,
    MemoryRequirements,
    Plan,
    PreparationSession,
    TuningContract,
)
from b12x.preparation.catalog import TUNING_COMPONENTS
from b12x.preparation.session import PreparationJob, _declaration_key


DEVICE = DetectedDevice(0, DeviceIdentity("nvidia", (12, 1), 48, "NVIDIA GB10"))


def test_bumped_candidate_contract_versions():
    from b12x.gemm.bf16_gemv import _tuning as bf16_gemv_tuning
    from b12x.moe.fused_moe import _tuning as moe_tuning
    from b12x.norm.mhc import _tuning as mhc_tuning

    assert moe_tuning.TUNING.candidate_contract_version == 78
    assert bf16_gemv_tuning.TUNING.candidate_contract_version == 22
    assert mhc_tuning.TUNING.candidate_contract_version == 34


def test_every_registered_contract_has_deterministic_source_fingerprint():
    for reg in TUNING_COMPONENTS:
        contract = reg.load()
        first = contract.source_fingerprint
        assert isinstance(first, str) and len(first) == 64
        assert int(first, 16) >= 0
        # Cached and reproducible on a fresh copy via replace().
        assert replace(contract).source_fingerprint == first


def test_pcie_collective_tuning_contract_source_fingerprint_covers_providers():
    import b12x
    from b12x.comm.pcie import _collective_tuning, _preparation

    contract = _collective_tuning.TUNING
    first = contract.source_fingerprint
    assert isinstance(first, str) and len(first) == 64
    assert int(first, 16) >= 0
    assert replace(contract).source_fingerprint == first

    root = Path(b12x.__file__).resolve().parent
    deps = SourceDependencies(root)
    closure = dict(
        deps.closure(
            "b12x.comm.pcie._preparation",
            Path(_preparation.__file__).resolve(),
        )
    )
    for provider in (
        "b12x.comm.pcie._oneshot_preparation",
        "b12x.comm.pcie._dma_preparation",
        "b12x.comm.pcie._twoshot_preparation",
        "b12x.comm.pcie._dcp_preparation",
        "b12x.comm.pcie._owner_preparation",
    ):
        assert provider in closure


def test_source_dependencies_ast_fingerprint_ignores_comments_and_catches_code(
    tmp_path,
):
    pkg = tmp_path / "b12x"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    mod = pkg / "sample.py"
    mod.write_text("VALUE = 1\n")

    deps1 = SourceDependencies(pkg)
    fp_initial = deps1.ast_fingerprint((("b12x.sample", mod),))

    # Comment and blank-line changes preserve the AST fingerprint.
    mod.write_text("# comment added\n\nVALUE = 1  # trailing comment\n")
    deps2 = SourceDependencies(pkg)
    assert deps2.ast_fingerprint((("b12x.sample", mod),)) == fp_initial

    # Any semantic/code change invalidates the AST fingerprint.
    mod.write_text("VALUE = 2\n")
    deps3 = SourceDependencies(pkg)
    assert deps3.ast_fingerprint((("b12x.sample", mod),)) != fp_initial


def test_tuning_contract_fingerprint_invalidates_choice_key_without_version_bump():
    def params_a(query, device):
        return {"width": (1, 2)}

    def params_b(query, device):
        return {"width": (1, 2, 4)}

    def make_contract(params_fn):
        return TuningContract(
            component_id="test.fingerprint",
            query_schema_version=1,
            config_schema_version=1,
            candidate_contract_version=1,
            query_fields=frozenset({"size"}),
            config_fields=frozenset({"width"}),
            encode_query=lambda q: {"size": q},
            encode_config=lambda c: {"width": c},
            decode_config=lambda d: d["width"],
            validate_query=lambda q, d: None,
            validate_config=lambda q, c, d: None,
            default_config=lambda q, d: 1,
            knobs=(Knob(name="width", values=None),),
            parameters=params_fn,
        )

    contract_a = make_contract(params_a)
    contract_b = make_contract(params_b)
    assert (
        contract_a.candidate_contract_version == contract_b.candidate_contract_version
    )
    assert contract_a.source_fingerprint != contract_b.source_fingerprint

    plan_a = Plan(
        contract=contract_a,
        query=32,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    plan_b = Plan(
        contract=contract_b,
        query=32,
        _compile_jobs=lambda c, d: (),
        _memory_requirements=lambda c, d: MemoryRequirements(),
        _materialize=lambda s, d: s.config,
    )
    assert _declaration_key(plan_a) != _declaration_key(plan_b)

    session = object.__new__(PreparationSession)
    session.rounds = 3
    session.samples = 5
    job = object.__new__(PreparationJob)
    job.session = session

    def choice_key(plan):
        req = plan.request(name="op", prepare_call=lambda s: None)
        cfg = plan.contract.configure(plan.query, device=DEVICE.identity)
        obligation = SimpleNamespace(
            request=req,
            configuration=cfg,
            candidate_program_identity="a" * 64,
        )
        return job._choice_key(obligation, {})

    assert choice_key(plan_a) != choice_key(plan_b)


def test_moe_query_gates_split_and_shared_scale_flags_by_active_quant_mode():
    plan_multi = fused_moe.plan_weights(
        source=fused_moe.PackedSource(format="modelopt_nvfp4", w13_layout="w13"),
        activation=fused_moe.ActivationSpec(
            mode="a4", nonlinearity="silu", io_dtype=torch.bfloat16, a16_max_tokens=16
        ),
        geometry=fused_moe.MoEGeometry(
            num_experts=4, hidden_size=128, intermediate_size=128
        ),
    )

    def fake_experts(*, split_alphas: bool, can_share: bool):
        impl = SimpleNamespace(
            w1_alphas=torch.ones(4, 2) if split_alphas else torch.ones(4),
            can_share_input=lambda *, input_scales_static: can_share,
        )
        return SimpleNamespace(
            plan=plan_multi,
            _impl=impl,
            num_experts=4,
            hidden_size=128,
            intermediate_size=128,
            device=torch.device("cpu"),
        )

    capacity = fused_moe.ExecutionCapacity(max_tokens=64, top_k=2)
    routing = fused_moe.RoutingSpec(deterministic_output=False)
    controls = FrozenMapping({})
    invocation = FrozenMapping({})

    # For w4a16 decode (tokens <= a16_max_tokens), neither split_fc1_scales nor
    # shared_input_scales may leak rank-local expert scale differences.
    q_a16_true = moe_prep._query(
        fake_experts(split_alphas=True, can_share=True),
        capacity,
        1,
        routing,
        controls,
        invocation,
    )
    q_a16_false = moe_prep._query(
        fake_experts(split_alphas=False, can_share=False),
        capacity,
        1,
        routing,
        controls,
        invocation,
    )
    assert q_a16_true.quant_modes == ("w4a16",)
    assert q_a16_true.split_fc1_scales is False
    assert q_a16_true.shared_input_scales is False
    assert q_a16_true == q_a16_false

    # For nvfp4 prefill (tokens > a16_max_tokens), both contracts remain active.
    q_a4_true = moe_prep._query(
        fake_experts(split_alphas=True, can_share=True),
        capacity,
        32,
        routing,
        controls,
        invocation,
    )
    q_a4_false = moe_prep._query(
        fake_experts(split_alphas=False, can_share=False),
        capacity,
        32,
        routing,
        controls,
        invocation,
    )
    assert q_a4_true.quant_modes == ("nvfp4",)
    assert q_a4_true.split_fc1_scales is True
    assert q_a4_true.shared_input_scales is True
    assert q_a4_false.split_fc1_scales is False
    assert q_a4_false.shared_input_scales is False
