"""CPU unit tests for negative Stream-K split_k != 1 and dynamic persistent flags."""

from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch

from b12x.gemm.blockscaled import _epilogues as bs_epilogues
from b12x.gemm.blockscaled import _mxfp8_simt_gemv as simt_gemv
from b12x.gemm.blockscaled import _mxfp8_tc_gemv as tc_gemv
from b12x.gemm.blockscaled import _preparation as bs_prep
from b12x.gemm.blockscaled._tuning import BlockscaledConfig, BlockscaledQuery
from b12x.gemm.wo_projection import _preparation as wo_prep


def test_wo_projection_uses_split_k_not_equal_one_for_streamk() -> None:
    """All 4 WO-A A16 dispatch paths check a16_split_k != 1 so negative Stream-K gets scratch/flags."""
    for method_name in ("run", "run_inv_rope", "run_wo_a", "run_inv_rope_wo_a"):
        src = inspect.getsource(getattr(wo_prep._PreparedWO, method_name))
        assert "self.a16_split_k > 1" not in src, f"stale > 1 check in {method_name}"
        assert "self.a16_split_k != 1" in src, f"missing != 1 check in {method_name}"


def test_blockscaled_execution_forwards_streamk_and_prq_flags() -> None:
    """_PackedExecutionState forwards explicit flags for simt_gemv, tc_gemv, and PRQ dense codecs."""
    src = inspect.getsource(bs_prep._PackedExecutionState.run)
    assert "simt_flags = flags if flags is not None else self.tc_flags" in src
    assert "if config.split_k != 1 and not uses_dsmem:" in src
    assert "None if uses_dsmem else call_flags" in src
    assert "config.split_k > 1" not in src


def test_blockscaled_plan_bf16_sizes_dynamic_streamk_flags_for_tc_and_simt() -> None:
    """_plan_bf16 computes dynamic Stream-K flag sizes for both tc_gemv and simt_gemv."""
    tc_bytes = tc_gemv.mxfp8_tc_gemv_flags_bytes(
        512, -2, 16, active_k=5120, sm_count=114
    )
    simt_bytes = simt_gemv.mxfp8_simt_streamk_flags_bytes(
        512, 5120, 2 * 114, cols_per_tile=8
    )
    assert tc_bytes > 0
    assert simt_bytes > 0

    src = inspect.getsource(bs_prep._plan_bf16)
    assert 'config.a16_backend in ("tc_gemv", "simt_gemv")' in src
    assert "config.split_k != 1" in src
    assert "mxfp8_simt_streamk_flags_bytes(" in src
    assert "active_k=query.in_features" in src
    assert "sm_count=int(device.identity.sm_count)" in src


def test_prepare_and_run_tc_gemv_rope_streamk_flags_validation(monkeypatch) -> None:
    """prepare_tc_gemv_rope sizes negative Stream-K flags and run_tc_gemv_rope validates them."""
    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=5120,
        padded_in_features=5120,
        out_features=512,
        activation_mode="bf16",
        source_activation="none",
        swiglu_limit=None,
        round_silu=False,
        allow_bf16_atomic_reduction=True,
        activation_scale_available=False,
        global_scale_kind="none",
        source_contiguous=True,
        source_aligned=True,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=65536,
    )
    config = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=-2,
        mma_warps=8,
        a16_backend="tc_gemv",
    )
    launched: list[tuple] = []

    def fake_runner(*args, **kwargs):
        launched.append((args, kwargs))

    fake_runner.use_dsmem = False
    state = SimpleNamespace(
        query=query,
        config=config,
        device=torch.device("cpu"),
        required_workspace=0,
    )

    plan = SimpleNamespace(prepared=state)

    monkeypatch.setattr(bs_epilogues, "get_active_sm_count", lambda _dev: 114)
    monkeypatch.setattr(bs_epilogues, "load_programs", lambda _fn: None)
    monkeypatch.setattr(
        bs_epilogues, "compile_mxfp8_tc_gemv_rope", lambda *_a, **_kw: fake_runner
    )
    monkeypatch.setattr(
        tc_gemv, "mxfp8_tc_gemv_persistent_flags_enabled", lambda: True
    )

    tc_runner = bs_epilogues.prepare_tc_gemv_rope(plan, head_dim=128, rope_dim=64)
    assert tc_runner.tc_flags_bytes >= 128

    src = torch.empty((4, 5120), dtype=torch.bfloat16)
    vals = torch.empty((512, 5120), dtype=torch.float8_e4m3fn)
    scales = torch.empty((512, 5120 // 32), dtype=torch.uint8).view(1, 512, 5120 // 32)
    out = torch.empty((4, 512), dtype=torch.bfloat16)
    angles = torch.empty((4, 64), dtype=torch.float32)

    monkeypatch.setattr(
        bs_epilogues, "mxfp8_scale_view", lambda s, *_a, **_kw: s
    )
    monkeypatch.setattr(bs_epilogues, "_stream_to_int", lambda _s: 0)

    # Wrong dtype rejected.
    with pytest.raises(ValueError, match="contiguous uint32 tensor"):
        bs_epilogues.run_tc_gemv_rope(
            tc_runner,
            src,
            vals,
            scales,
            out,
            angles,
            None,
            flags=torch.zeros(tc_runner.tc_flags_bytes, dtype=torch.uint8),
        )

    # Undersized uint32 tensor rejected.
    with pytest.raises(ValueError, match="require at least"):
        bs_epilogues.run_tc_gemv_rope(
            tc_runner,
            src,
            vals,
            scales,
            out,
            angles,
            None,
            flags=torch.zeros(1, dtype=torch.uint32),
        )

    # Adequately sized uint32 tensor accepted and forwarded.
    good_flags = torch.zeros(tc_runner.tc_flags_bytes // 4, dtype=torch.uint32)
    bs_epilogues.run_tc_gemv_rope(
        tc_runner, src, vals, scales, out, angles, None, flags=good_flags
    )
    assert len(launched) == 1
    assert launched[0][0][6] is good_flags


def test_streamk_tc_gemv_and_rope_honor_planned_sm_count_over_live_probe(
    monkeypatch,
) -> None:
    """W2A-P1-02: planned sm_count=108 overrides mocked live SM count 114 for TC-GEMV, RoPE, and flags."""
    from b12x._lib import compile_plan, program_cache
    from b12x.preparation import DeviceIdentity

    query = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=128,
        padded_in_features=128,
        out_features=864,
        activation_mode="bf16",
        source_activation="identity",
        swiglu_limit=None,
        round_silu=False,
        allow_bf16_atomic_reduction=True,
        activation_scale_available=False,
        global_scale_kind="none",
        source_contiguous=True,
        source_aligned=True,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=65536,
    )
    config = BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=16,
        tile_k=64,
        split_k=-1,
        mma_warps=4,
        a16_backend="tc_gemv",
    )

    # Mock live device SM count to 114 while planning for 108 SMs:
    # For N=864 (108 BN=8 blocks), K=128 (2 chunks):
    # - 108 CTAs => 216 / 108 = 2 chunks/CTA => max_contrib == 1 => flags == 0
    # - 114 CTAs => split blocks => max_contrib == 2 => flags > 0
    monkeypatch.setattr(tc_gemv, "_mxfp8_device_sm_count", lambda _ord=None: 114)
    monkeypatch.setattr(bs_epilogues, "get_active_sm_count", lambda _dev: 114)
    monkeypatch.setattr(bs_epilogues, "load_programs", lambda _fn: None)
    monkeypatch.setattr(
        tc_gemv, "mxfp8_tc_gemv_persistent_flags_enabled", lambda: True
    )

    tc_streamk_calls: list[dict] = []

    def fake_streamk_tc(ordinal, n, in_f, padded_k, max_rows, **kwargs):
        key = compile_plan.ProgramKey("cute", f"{len(tc_streamk_calls):064x}", "sk_tc")
        prog = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a, **_kw: None, prog)
        fn.use_dsmem = False
        fn.num_ctas = kwargs["num_ctas"]
        tc_streamk_calls.append(kwargs)
        return fn

    rope_streamk_calls: list[dict] = []

    def fake_streamk_rope(ordinal, n, in_f, padded_k, max_rows, **kwargs):
        key = compile_plan.ProgramKey(
            "cute", f"{100 + len(rope_streamk_calls):064x}", "sk_rope"
        )
        prog = compile_plan.CompiledCuTeProgram(lambda: None, key)
        fn = compile_plan.attach_programs(lambda *_a, **_kw: None, prog)
        fn.use_dsmem = False
        fn.num_ctas = kwargs["num_ctas"]
        rope_streamk_calls.append(kwargs)
        return fn

    from contextlib import nullcontext

    monkeypatch.setattr(tc_gemv, "compile_mxfp8_streamk_tc_gemv", fake_streamk_tc)
    monkeypatch.setattr(
        tc_gemv, "compile_mxfp8_streamk_tc_gemv_rope", fake_streamk_rope
    )
    monkeypatch.setattr(bs_prep.torch.cuda, "device", lambda _ord: nullcontext())

    scope = program_cache.PreparationProgramCache()
    try:
        with scope.activate():
            progs_108 = bs_prep.compile_packed(
                bs_prep._compile_query_payload(query),
                config.to_dict(),
                None,
                None,
                0,
                108,
                (8, 9),
            )
            progs_114 = bs_prep.compile_packed(
                bs_prep._compile_query_payload(query),
                config.to_dict(),
                None,
                None,
                0,
                114,
                (8, 9),
            )
    finally:
        scope.clear()

    assert progs_108["gemm"].num_ctas == 108
    assert progs_114["gemm"].num_ctas == 114
    assert progs_108["gemm"] is not progs_114["gemm"]
    assert tc_streamk_calls[0]["num_ctas"] == 108
    assert tc_streamk_calls[1]["num_ctas"] == 114

    # Flags calculation for planned sm_count=108 matches num_ctas=108 (0 bytes),
    # whereas sm_count=114 requires non-zero flags.
    flags_108 = tc_gemv.mxfp8_tc_gemv_flags_bytes(
        query.out_features, config.split_k, config.tile_n, active_k=query.in_features, sm_count=108
    )
    flags_114 = tc_gemv.mxfp8_tc_gemv_flags_bytes(
        query.out_features, config.split_k, config.tile_n, active_k=query.in_features, sm_count=114
    )
    assert flags_108 == 0
    assert flags_114 > 0

    # prepare_tc_gemv_rope uses state.device_sm_count consistently for both kernel num_ctas and flags.
    state_108 = bs_prep._PackedExecutionState(
        query=query,
        config=config,
        device=torch.device("cpu"),
        programs={"gemm": progs_108["gemm"]},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=0,
        persistent_flags_bytes=flags_108,
        device_capability=(8, 9),
        device_sm_count=108,
    )
    rope_runner_108 = bs_epilogues.prepare_tc_gemv_rope(
        SimpleNamespace(prepared=state_108), head_dim=128, rope_dim=64
    )
    assert rope_runner_108 is not None
    assert rope_runner_108.runner.num_ctas == 108
    assert rope_runner_108.tc_flags_bytes == state_108.persistent_flags_bytes == 0

    from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up

    state_114 = bs_prep._PackedExecutionState(
        query=query,
        config=config,
        device=torch.device("cpu"),
        programs={"gemm": progs_114["gemm"]},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=0,
        persistent_flags_bytes=max(128, align_up(flags_114, SCRATCH_ALIGN_BYTES)),
        device_capability=(8, 9),
        device_sm_count=114,
    )
    rope_runner_114 = bs_epilogues.prepare_tc_gemv_rope(
        SimpleNamespace(prepared=state_114), head_dim=128, rope_dim=64
    )
    assert rope_runner_114 is not None
    assert rope_runner_114.runner.num_ctas == 114
    assert rope_runner_114.tc_flags_bytes == state_114.persistent_flags_bytes > 0
    assert rope_streamk_calls[0]["num_ctas"] == 108
    assert rope_streamk_calls[1]["num_ctas"] == 114

    # Verify _workspace_bytes for simt_gemv handles tile_m=None, tile_n=None cleanly (defaults 8, 2).
    simt_q = BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=4,
        in_features=5120,
        padded_in_features=5120,
        out_features=576,
        activation_mode="bf16",
        source_activation="identity",
        swiglu_limit=None,
        round_silu=False,
        allow_bf16_atomic_reduction=True,
        activation_scale_available=False,
        global_scale_kind="none",
        source_contiguous=True,
        source_aligned=True,
        output_mode="provided",
        workspace_form="provided",
        workspace_nbytes=1 << 20,
    )
    simt_cfg_none = BlockscaledConfig(
        mode="a16",
        tile_m=None,
        tile_n=None,
        tile_k=64,
        split_k=-1,
        mma_warps=4,
        a16_backend="simt_gemv",
    )
    dev_id = DeviceIdentity("nvidia", (8, 9), 114, "test")
    expected_ws = simt_gemv.mxfp8_simt_streamk_workspace_bytes(
        8, 576, 5120, 114, cols_per_tile=2
    )
    assert bs_prep._workspace_bytes(simt_q, simt_cfg_none, dev_id) == expected_ws

    # allocate_persistent_flags checks mxfp8_simt_gemv_persistent_flags_enabled() for simt_gemv
    # independently of mxfp8_tc_gemv_persistent_flags_enabled().
    simt_state = bs_prep._PackedExecutionState(
        query=simt_q,
        config=simt_cfg_none,
        device=torch.device("cpu"),
        programs={},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=expected_ws,
        persistent_flags_bytes=1280,
        device_capability=(8, 9),
        device_sm_count=114,
    )
    monkeypatch.setattr(tc_gemv, "mxfp8_tc_gemv_persistent_flags_enabled", lambda: False)
    monkeypatch.setattr(
        simt_gemv, "mxfp8_simt_gemv_persistent_flags_enabled", lambda: True
    )
    buf = simt_state.allocate_persistent_flags()
    assert buf is not None and buf.numel() == 1280 // 4
    monkeypatch.setattr(
        simt_gemv, "mxfp8_simt_gemv_persistent_flags_enabled", lambda: False
    )
    assert simt_state.allocate_persistent_flags() is None
