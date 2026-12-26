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
