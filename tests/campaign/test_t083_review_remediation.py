"""T083 review remediation: SM89 33..127-row A16 fallback and replay.

Covers the K1 Astra blockers for DSF-B083:
1. M=33/64/127 SM89 MXFP8 A16 configs raised ``A16 requires SM120/SM121``.
2. A large SM89 auto plan prepared only ``dequant`` and fell through to a
   missing ``programs["gemm"]`` when live M dropped below 128.
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch


def _sm89():
    return SimpleNamespace(compute_capability=(8, 9), sm_count=114)


def _query(rows: int, **overrides):
    from b12x.gemm.blockscaled import _tuning as tuning

    base = tuning.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=rows,
        in_features=7168,
        padded_in_features=7168,
        out_features=16160,
        activation_mode="a16",
        workspace_form="provided",
        workspace_nbytes=300_000_000,
    )
    return replace(base, **overrides)


def _canonical_auto():
    from b12x.gemm.blockscaled import _tuning as tuning

    return tuning.BlockscaledConfig(
        mode="a16",
        tile_m=16,
        tile_n=64,
        tile_k=64,
        split_k=1,
        mma_warps=4,
        a16_backend="auto",
    )


def test_t083_sm89_mid_rows_have_valid_configs_without_dequant_expansion():
    from b12x.gemm.blockscaled import _tuning as tuning

    sm89 = _sm89()
    canonical = _canonical_auto()

    for rows in (1, 16, 32, 33, 48, 64, 65, 127):
        q = _query(rows)
        assert tuning.mxfp8_sm89_a16_dequant(q, canonical, sm89) is False
        cfg = tuning.TUNING.default_config(q, sm89)
        tuning.TUNING.validate_config(q, cfg, sm89)
        if rows <= 32:
            assert cfg.a16_backend == "tc_gemv"
        elif rows <= 64:
            assert cfg.a16_backend == "tc_gemv"
        else:
            assert cfg.a16_backend == "simt_gemv"
        # Baseline-valid canonical auto geometry also remains accepted below
        # 128 rows, and requires zero full-weight expansion scratch.
        small_ws = replace(q, workspace_nbytes=0)
        tuning.TUNING.validate_config(small_ws, canonical, sm89)

    for rows in (128, 256):
        q = _query(rows)
        assert tuning.mxfp8_sm89_a16_dequant(q, canonical, sm89) is True
        cfg = tuning.TUNING.default_config(q, sm89)
        assert cfg.a16_backend == "auto"
        tuning.TUNING.validate_config(q, cfg, sm89)
        # >=128 cannot run the expanded-weight lowering without workspace.
        with pytest.raises(ValueError):
            tuning.TUNING.validate_config(replace(q, workspace_nbytes=0), cfg, sm89)


def test_t083_compile_packed_prepares_simt_fallback_for_sm89_auto(monkeypatch):
    from b12x.gemm.blockscaled import _dequant as deq
    from b12x.gemm.blockscaled import _mxfp8_simt_gemv as simt
    from b12x.gemm.blockscaled import _preparation as prep

    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    simt_calls = []
    dequant_calls = []

    def fake_simt(*args, **kwargs):
        simt_calls.append((args, kwargs))
        return ("simt", args, kwargs)

    def fake_dequant(*args, **kwargs):
        dequant_calls.append((args, kwargs))
        return ("dequant", args, kwargs)

    monkeypatch.setattr(simt, "compile_mxfp8_simt_gemv", fake_simt)
    monkeypatch.setattr(deq._dequantize_mxfp8, "warmup", fake_dequant)

    q128 = _query(128)
    cfg128 = _canonical_auto()
    progs128 = prep.compile_packed._function(
        prep._compile_query_payload(q128),
        cfg128.to_dict(),
        None,
        None,
        0,
        114,
        (8, 9),
    )
    assert set(progs128) == {"dequant", "fallback_simt"}
    assert dequant_calls and simt_calls
    assert simt_calls[-1][1]["rows_per_tile"] == 16

    q64 = _query(64)
    progs64 = prep.compile_packed._function(
        prep._compile_query_payload(q64),
        cfg128.to_dict(),
        None,
        None,
        0,
        114,
        (8, 9),
    )
    # Below the gate the plan avoids dequant entirely and never relies on a
    # generic ``gemm`` program.
    assert set(progs64) == {"fallback_simt"}
    assert "gemm" not in progs64


def test_t083_variable_row_replay_uses_simt_fallback_below_128(monkeypatch):
    from b12x.gemm.blockscaled import _a16
    from b12x.gemm.blockscaled import _preparation as prep

    monkeypatch.setattr(torch.cuda, "device", lambda *a, **k: nullcontext())
    monkeypatch.setattr(
        _a16, "_stream_context", lambda stream, device: nullcontext()
    )
    monkeypatch.setattr(prep, "_mxfp8_weight_view", lambda scales, n, k, dev: scales)
    monkeypatch.setattr(
        _a16, "scale_storage", lambda scale, n, k, group: scale.reshape(-1)
    )

    source = torch.zeros((3, 32), dtype=torch.bfloat16)
    values = torch.zeros((8, 32), dtype=torch.float8_e4m3fn)
    scales = torch.zeros((8, 1), dtype=torch.uint8)
    q = _query(
        128,
        in_features=32,
        padded_in_features=32,
        out_features=8,
        source_contiguous=True,
        source_aligned=bool(source.data_ptr() % 16 == 0),
        workspace_nbytes=None,
    )
    cfg = _canonical_auto()

    calls = []

    def fake_simt(src, vals, scale_bytes, out, stream, *, linear_scales=None):
        calls.append(("simt", int(src.shape[0]), tuple(out.shape)))
        out.zero_()

    def fake_dequant_program(*args, **kwargs):
        calls.append(("dequant-kernel",))

    class FakeDequant:
        def __getitem__(self, grid):
            return fake_dequant_program

    monkeypatch.setattr(
        torch,
        "mm",
        lambda a, b, out=None: (calls.append(("torch-mm",)), out.zero_())[-1],
    )

    workspace = torch.empty(8 * 32 * 2, dtype=torch.uint8)
    state = prep._PackedExecutionState(
        query=q,
        config=cfg,
        device=source.device,
        programs={"fallback_simt": fake_simt, "dequant": FakeDequant()},
        dense=None,
        alpha_one=None,
        offsets=None,
        required_workspace=workspace.numel(),
        device_capability=(8, 9),
    )
    out = state.run(
        source,
        values,
        scales,
        None,
        out=None,
        workspace=workspace,
    )
    assert calls == [("simt", 3, (3, 8))]
    assert out.shape == (3, 8)

    # With only the fallback program (a sub-128 auto plan) replay also works.
    calls.clear()
    state_small = replace(state, programs={"fallback_simt": fake_simt}, required_workspace=0)
    out_small = state_small.run(source, values, scales, None, out=None, workspace=None)
    assert calls == [("simt", 3, (3, 8))]
    assert out_small.shape == (3, 8)

    # At live M >= 128 the prepared dequant path still wins.
    calls.clear()
    source128 = torch.zeros((128, 32), dtype=torch.bfloat16)
    q128 = replace(q, num_tokens=128)
    state128 = replace(state, query=q128)
    out128 = state128.run(
        source128,
        values,
        scales,
        None,
        out=None,
        workspace=workspace,
    )
    assert ("dequant-kernel",) in calls
    assert not any(c[0] == "simt" for c in calls)
    assert out128.shape == (128, 8)
