# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for w4a16 workspace constant routing and _FusedMoeState dependencies."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from b12x._lib import device_constants
from b12x._lib.compile_plan import (
    CompiledCuTeProgram,
    ProgramKey,
    attach_programs,
    load_materialized_programs,
    observe_programs,
    retain_compiled_programs,
    unloaded_retained_programs,
)
from b12x.moe._shared.kernels.trellismx_smallm import TrellisMxSmallMPlan
from b12x.moe._shared.kernels.w4a16 import prepare as w4a16_prepare
from b12x.moe.fused_moe._preparation import (
    _CompactLaunches,
    _FusedMoeState,
    _Nvfp4DecodeTcLaunches,
    _W4A16PrimaryLaunches,
)


def _fake_cute_program(tag: str) -> CompiledCuTeProgram:
    key = ProgramKey("cute", tag.ljust(64, "0")[:64], tag)
    return CompiledCuTeProgram(lambda *args, **kwargs: None, key)


def test_w4a16_make_workspace_routes_via_allocate_constant(monkeypatch):
    recorded = []

    def fake_allocate_constant(shape, dtype, device):
        recorded.append((tuple(shape), dtype, device))
        return torch.full(shape, 7, dtype=dtype)

    monkeypatch.setattr(device_constants, "allocate_constant", fake_allocate_constant)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(multi_processor_count=48),
    )

    out = w4a16_prepare._make_workspace(
        torch.device("cpu"), max_blocks_per_sm=4, min_elements=10
    )
    assert recorded == [((194,), torch.int32, torch.device("cpu"))]
    assert out.shape == (194,)
    assert out.dtype == torch.int32
    assert torch.all(out == 0)


def test_fused_moe_state_load_materialized_programs_walks_real_carriers_and_skips_experts():
    p_launcher = _fake_cute_program("a_launcher")
    p_route = _fake_cute_program("b_route")
    p_w4a16 = _fake_cute_program("c_w4a16")
    p_compact = _fake_cute_program("d_compact")
    p_tc = _fake_cute_program("e_decode_tc")
    p_smallm = _fake_cute_program("f_smallm")
    p_untuned_expert = _fake_cute_program("z_untuned_expert")

    w4a16_launches = _W4A16PrimaryLaunches(
        tokens=16,
        route_mode="packed",
        packed=p_w4a16,
        packed_mapped=None,
        direct=None,
        direct_mapped=None,
        topk_sum=None,
        mapped_topk_sum=None,
        route_pack=None,
    )
    compact_launches = attach_programs(
        _CompactLaunches(kernels=None, quantize=None),
        p_compact,
    )
    tc_launches = attach_programs(
        _Nvfp4DecodeTcLaunches(kernels=None),
        p_tc,
    )
    smallm_plan = object.__new__(TrellisMxSmallMPlan)
    smallm_plan = attach_programs(smallm_plan, p_smallm)

    experts = SimpleNamespace(untuned_csf=p_untuned_expert)
    state = _FusedMoeState(
        experts=experts,
        scratch=object(),
        config=object(),
        route_query=object(),
        launchers=(p_launcher,),
        route_launcher=p_route,
        w4a16_launches=w4a16_launches,
        compact_launches=compact_launches,
        nvfp4_decode_tc_launches=tc_launches,
        trellismx_smallm_plan=smallm_plan,
    )

    with retain_compiled_programs() as retained, observe_programs() as used:
        load_materialized_programs(state)

    expected_keys = {
        p_launcher.__b12x_programs__[0],
        p_route.__b12x_programs__[0],
        p_w4a16.__b12x_programs__[0],
        p_compact.__b12x_programs__[0],
        p_tc.__b12x_programs__[0],
        p_smallm.__b12x_programs__[0],
    }
    assert unloaded_retained_programs(
        retained, programs=expected_keys, require_resident=False
    ) == ()
    assert expected_keys <= set(used)
    assert id(p_untuned_expert) not in retained.owners
    assert p_untuned_expert.__b12x_programs__[0] not in used


def test_trellismx_smallm_plan_attaches_programs_and_loads_via_fused_moe_state(
    monkeypatch,
):
    from dataclasses import dataclass

    from b12x.moe._shared.kernels import (
        trellismx_boundary_fused,
        trellismx_smallm,
    )
    from b12x.moe._shared.kernels.w4a16.kernel import config as w4a16_config

    p_fused = _fake_cute_program("g_smallm_fused")
    p_topk = _fake_cute_program("h_smallm_topk")
    p_route_pack = _fake_cute_program("i_smallm_rpack")
    p_boundary = _fake_cute_program("j_smallm_bnd")

    fused_obj = SimpleNamespace(
        trellis_direct_lut=True,
        fc1_tile_k=64,
        fc1_tile_n=64,
        fc2_tile_k=64,
        fc2_tile_n=64,
        __b12x_dependencies__=(p_fused,),
    )
    programs = attach_programs(
        trellismx_smallm.SmallMPrograms(
            block_size_m=16,
            fused={4: fused_obj},
            topk_sum=p_topk,
            route_pack=SimpleNamespace(carriers=lambda: (p_route_pack,)),
            boundary={1: p_boundary, 4: p_boundary},
        ),
        p_fused,
        p_topk,
        p_route_pack,
        p_boundary,
    )

    @dataclass
    class _FakeTrellis:
        intermediate_hadamard: bool = False
        intermediate_rotations: object = None

    @dataclass
    class _FakePrepared:
        trellis: _FakeTrellis
        weight_layout: str = trellismx_smallm._ARM_WEIGHT_LAYOUT
        is_gated: bool = True
        intermediate_rotations: object = None

    monkeypatch.setattr(
        trellismx_smallm,
        "_boundary_vectors",
        lambda *a, **kw: (
            torch.ones(64, dtype=torch.float32),
            torch.ones(64, dtype=torch.float32),
            torch.ones((2, 3 * 32), dtype=torch.float32),
        ),
    )
    monkeypatch.setattr(
        trellismx_smallm,
        "compile_smallm_programs",
        lambda **kw: programs,
    )
    monkeypatch.setattr(
        w4a16_config,
        "_trellis256_execution_lut",
        lambda *a, **kw: None,
    )
    monkeypatch.setattr(
        w4a16_prepare,
        "prepare_trellis256_moe_weights",
        lambda **kw: _FakePrepared(trellis=_FakeTrellis()),
    )
    monkeypatch.setattr(
        trellismx_smallm,
        "smallm_scratch_layout",
        lambda **kw: SimpleNamespace(nbytes=4096),
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda dev: SimpleNamespace(multi_processor_count=48),
    )
    monkeypatch.setattr(
        trellismx_boundary_fused,
        "TrellisMxFusedBoundary",
        lambda hidden, mode="fp16": SimpleNamespace(hidden=hidden, mode=mode),
    )

    fake_experts = SimpleNamespace(
        _impl=SimpleNamespace(
            source_format="trellismx",
            representation=None,
            hidden_size=64,
            intermediate_size=32,
            num_experts=2,
            plan=SimpleNamespace(trellis_bits=4),
            w1_fp4=SimpleNamespace(device=torch.device("cuda", 0)),
            w2_fp4=None,
            w1_blockscale=None,
            w2_blockscale=None,
        )
    )
    plan = trellismx_smallm.TrellisMxSmallM.plan(
        fake_experts, max_tokens=4, top_k=2
    )
    assert getattr(plan, "__b12x_dependencies__", None) == (programs,)

    state = _FusedMoeState(
        experts=fake_experts,
        scratch=object(),
        config=object(),
        route_query=object(),
        launchers=(),
        route_launcher=None,
        trellismx_smallm_plan=plan,
    )
    with retain_compiled_programs() as retained, observe_programs() as used:
        load_materialized_programs(state)

    expected = {
        p_fused.__b12x_programs__[0],
        p_topk.__b12x_programs__[0],
        p_route_pack.__b12x_programs__[0],
        p_boundary.__b12x_programs__[0],
    }
    assert unloaded_retained_programs(
        retained, programs=expected, require_resident=False
    ) == ()
    assert expected <= set(used)
