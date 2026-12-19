"""SM120-BFIX-05: declare/wire mHC fallback MXFP8 quantizers and gate lagged_mix.

Upstream local-inference-lab/flashinfer PR #534.  CPU-only preparation and
runtime-contract checks (no GPU launches).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from b12x.norm import mhc
from b12x._lib.quant import mxfp8_rows
from b12x.norm.mhc import _fused_tf32, _impl, _kernels, _preparation
from b12x.norm.mhc._tuning import MhcConfig, _fused_config, _gram_proj_config


def test_compile_mhc_declares_and_wires_fallback_mxfp8_quant(monkeypatch):
    """compile_mhc declares fallback quantizers for non-fused lagged candidates and omits them when fused."""
    _preparation._compile_mhc.cache_clear()
    monkeypatch.setattr("b12x._lib.utils.pdl.get_sm_version", lambda _dev: 120)
    monkeypatch.setattr(
        _preparation.torch.cuda,
        "get_device_properties",
        lambda _dev: SimpleNamespace(shared_memory_per_block_optin=101376),
    )
    monkeypatch.setattr(
        _preparation,
        "_fake_operands",
        lambda _qp, _ord, _ks: SimpleNamespace(
            mode=nullcontext(),
            tensors={
                "x": torch.empty((1024, 5120)),
                "residual": torch.empty((1024, 4, 5120)),
                "out": torch.empty((1024, 5120)),
                "prev_post": torch.empty((1024, 4)),
                "prev_comb": torch.empty((1024, 4, 4)),
                "partials": torch.empty((1024, 64, 26)),
                "fn": torch.empty((24, 5120)),
                "fn_bf16": torch.empty((24, 4 * 5120)),
                "norm": torch.empty((5120,)),
                "scale": torch.empty((3,)),
                "bias": torch.empty((24,)),
                "mix": torch.empty((1024, 4)),
                "y": torch.empty((1024, 5120)),
            },
        ),
    )
    monkeypatch.setattr(
        _fused_tf32, "partial", lambda **kw: ("fused_partial", kw["k_splits"])
    )
    monkeypatch.setattr(
        _fused_tf32, "finalize", lambda **kw: ("fused_finalize", kw["k_splits"])
    )
    monkeypatch.setattr(
        _fused_tf32,
        "finalize_mxfp8",
        lambda **kw: ("fused_finalize_mxfp8", kw["write_bf16"], kw["min_amax"]),
    )
    monkeypatch.setattr(
        _kernels, "_run_mhc_pre_prefill_gram_proj_launch", lambda **kw: ("gram_proj",)
    )
    monkeypatch.setattr(
        _kernels, "_run_mhc_finalize_gram_launch", lambda **kw: ("finalize_gram",)
    )

    quant_calls: list[tuple] = []

    def _fake_quant(
        k, dtype, sg, threads, order, min_amax, *, write_scale_rows, device_ordinal
    ):
        rec = (k, dtype, sg, threads, order, min_amax, write_scale_rows, device_ordinal)
        quant_calls.append(rec)
        return ("fallback_quant", rec)

    monkeypatch.setattr(mxfp8_rows, "_get_compiled_mxfp8_rows_quant", _fake_quant)

    caps = mhc.Caps(device=torch.device("cuda", 0), max_tokens=1024, hidden_size=5120)
    fake_device = SimpleNamespace(identity=None)

    def _compile_case(
        *, lagged_mix: bool, has_norm_weight: bool, cfg: MhcConfig, ordinal: int = 3
    ):
        plan = _preparation.plan_mhc(
            caps,
            invocation=dict(
                operation="pre",
                output_mode="provided",
                expanded_residual=True,
                rms_eps=1e-6,
                hc_eps=1e-6,
                sinkhorn_iters=20,
                norm_eps=1e-6,
                has_norm_weight=has_norm_weight,
                norm_weight_dtype="bfloat16",
                lagged_mix=lagged_mix,
            ),
        )
        native = _preparation._lower_native(plan.query, cfg, fake_device)
        progs = _preparation.compile_mhc(
            _preparation.TUNING.encode_query(plan.query),
            cfg.to_dict(),
            _preparation._native_payload(native),
            ordinal,
        )
        launchers = _preparation._launchers(plan.query, cfg, native, progs)
        return progs, launchers

    # 1. Lagged non-tf32_fused (tf32_gram_proj): declares and wires both fallback quantizers.
    quant_calls.clear()
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=_gram_proj_config(32, 2), ordinal=3
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert launchers["fallback_mxfp8_quant_m0"] == progs["fallback_mxfp8_quant_m0"]
    assert launchers["fallback_mxfp8_quant_m1"] == progs["fallback_mxfp8_quant_m1"]
    assert quant_calls == [
        (5120, torch.bfloat16, 4, 256, "linear", 0.0, False, 3),
        (5120, torch.bfloat16, 4, 256, "linear", 1e-4, False, 3),
    ]

    # 2. Lagged tf32_fused with has_norm_weight=False: declares and wires fallback quantizers.
    quant_calls.clear()
    plan_no_norm = _preparation.plan_mhc(
        caps,
        invocation=dict(
            operation="pre",
            output_mode="provided",
            expanded_residual=True,
            rms_eps=1e-6,
            hc_eps=1e-6,
            sinkhorn_iters=20,
            norm_eps=1e-6,
            has_norm_weight=False,
            norm_weight_dtype="bfloat16",
            lagged_mix=True,
        ),
    )
    fused_cfg = _fused_config(plan_no_norm.query, 64, 10)
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=False, cfg=fused_cfg, ordinal=2
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert (
        "fallback_mxfp8_quant_m0" in launchers
        and "fallback_mxfp8_quant_m1" in launchers
    )
    assert not any(k.startswith("finalize_mxfp8_") for k in progs)

    # 3. Lagged tf32_fused with projection_k_splits >= hidden_size // 32: falls back to quantizers.
    quant_calls.clear()
    high_ks_cfg = replace(fused_cfg, projection_k_splits=5120 // 32)
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=high_ks_cfg, ordinal=1
    )
    assert "fallback_mxfp8_quant_m0" in progs and "fallback_mxfp8_quant_m1" in progs
    assert (
        "fallback_mxfp8_quant_m0" in launchers
        and "fallback_mxfp8_quant_m1" in launchers
    )
    assert not any(k.startswith("finalize_mxfp8_") for k in progs)

    # 4. Fused-eligible lagged tf32_fused: declares finalize_mxfp8_* and omits fallback quantizers.
    quant_calls.clear()
    progs, launchers = _compile_case(
        lagged_mix=True, has_norm_weight=True, cfg=fused_cfg, ordinal=0
    )
    assert "finalize_mxfp8_b1_m1" in progs and "finalize_mxfp8_b1_m1" in launchers
    assert "fallback_mxfp8_quant_m0" not in progs
    assert "fallback_mxfp8_quant_m1" not in progs
    assert quant_calls == []

    # 5. Non-lagged plan: omits fallback quantizers to avoid unused declarations.
    quant_calls.clear()
    progs, _ = _compile_case(
        lagged_mix=False, has_norm_weight=True, cfg=fused_cfg, ordinal=0
    )
    assert "fallback_mxfp8_quant_m0" not in progs
    assert quant_calls == []
    _preparation._compile_mhc.cache_clear()


def test_run_finalize_or_mxfp8_uses_prepared_fallback_and_rejects_non_lagged(
    monkeypatch,
):
    """_run_finalize_or_mxfp8 dispatches directly to prepared fallback quantizers and rejects non-lagged MXFP8."""
    monkeypatch.setattr(
        mxfp8_rows,
        "quantize_mxfp8_rows_cute",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("should not invoke fallback lookup")
        ),
    )

    events: list[tuple] = []
    y = torch.empty((16, 128), dtype=torch.bfloat16)
    fp8_vals = torch.empty((16, 128), dtype=torch.uint8)
    fp8_smma = torch.empty((512,), dtype=torch.uint8)
    dummy = torch.empty((1,))

    for min_amax, expected_key in (
        (0.0, "fallback_mxfp8_quant_m0"),
        (1e-4, "fallback_mxfp8_quant_m1"),
    ):
        events.clear()
        state = SimpleNamespace(
            query=SimpleNamespace(
                lagged_mix=True, has_norm_weight=True, hidden_size=128, max_tokens=16
            ),
            config=SimpleNamespace(backend="tf32_gram_proj", projection_k_splits=2),
            launchers={
                "finalize": lambda **kw: events.append(("finalize", kw["y"] is y)),
                expected_key: lambda src, vals, sr, smma: events.append(
                    (
                        expected_key,
                        src is y,
                        vals is fp8_vals,
                        sr is None,
                        smma is fp8_smma,
                    )
                ),
            },
        )
        _impl._run_finalize_or_mxfp8(
            state,
            residual=dummy,
            partials=dummy,
            scale=dummy,
            bias=dummy,
            y=y,
            post=dummy,
            comb=dummy,
            norm_weight=dummy,
            pre_mix=dummy,
            pre_out=dummy,
            fp8_values=fp8_vals,
            fp8_scale_mma=fp8_smma,
            write_bf16=True,
            min_amax=min_amax,
        )
        assert events == [
            ("finalize", True),
            (expected_key, True, True, True, True),
        ]

    with pytest.raises(ValueError, match="lagged_mix=True"):
        _impl._validate_mxfp8_outputs(
            fp8_vals,
            fp8_smma,
            tokens=16,
            hidden_size=128,
            device=fp8_vals.device,
            min_amax=1e-4,
            forbidden_tensors=(),
            lagged_mix=False,
        )
