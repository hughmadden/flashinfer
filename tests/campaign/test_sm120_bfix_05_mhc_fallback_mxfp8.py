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


def _sliced_view(
    numel: int, dtype: torch.dtype, *, align_mod16: int
) -> torch.Tensor:
    """Return a contiguous storage-offset view whose base has ``align_mod16`` mod 16."""
    elem_size = torch.empty((), dtype=dtype).element_size()
    storage = torch.empty(numel * elem_size + 64, dtype=torch.uint8)
    offset = (align_mod16 - storage.data_ptr()) % 16
    if offset == 0:
        offset = 16
    raw = storage[offset : offset + numel * elem_size]
    view = raw.view(dtype)
    assert view.is_contiguous()
    assert view.data_ptr() % 16 == align_mod16
    return view


def test_fallback_mxfp8_validation_requires_16_byte_sliced_buffers():
    """Fallback MXFP8 validation rejects slices the real 16-byte launcher rejects."""
    tokens, hidden_size = 16, 128
    scale_bytes = _impl._mxfp8_scale_mma_nbytes(tokens, hidden_size)

    y_aligned = _sliced_view(tokens * hidden_size, torch.bfloat16, align_mod16=0).view(
        tokens, hidden_size
    )
    y_misaligned = _sliced_view(
        tokens * hidden_size, torch.bfloat16, align_mod16=2
    ).view(tokens, hidden_size)
    values_aligned = _sliced_view(
        tokens * hidden_size, torch.float8_e4m3fn, align_mod16=0
    ).view(tokens, hidden_size)
    values_misaligned = _sliced_view(
        tokens * hidden_size, torch.float8_e4m3fn, align_mod16=8
    ).view(tokens, hidden_size)
    scales_aligned = _sliced_view(scale_bytes, torch.uint8, align_mod16=0)
    scales_misaligned = _sliced_view(scale_bytes, torch.uint8, align_mod16=4)
    assert values_misaligned.data_ptr() % 16 == 8
    assert scales_misaligned.data_ptr() % 16 == 4

    kwargs = dict(
        tokens=tokens,
        hidden_size=hidden_size,
        device=torch.device("cpu"),
        min_amax=0.0,
        forbidden_tensors=(),
        lagged_mix=True,
    )
    with pytest.raises(ValueError, match="fp8_values must be 16-byte aligned"):
        _impl._validate_mxfp8_outputs(
            values_misaligned, scales_aligned, source=y_aligned, **kwargs
        )
    with pytest.raises(ValueError, match="fp8_scale_mma must be 16-byte aligned"):
        _impl._validate_mxfp8_outputs(
            values_aligned, scales_misaligned, source=y_aligned, **kwargs
        )
    with pytest.raises(ValueError, match="y must be 16-byte aligned"):
        _impl._validate_mxfp8_outputs(
            values_aligned, scales_aligned, source=y_misaligned, **kwargs
        )

    # The fused finalize path only constructs 8-byte value / 4-byte scale pointers.
    assert _impl._validate_mxfp8_outputs(
        values_misaligned,
        scales_misaligned,
        source=y_misaligned,
        fallback=False,
        **kwargs,
    ) == (values_misaligned, scales_misaligned)
    # 16-byte-aligned storage-offset slices remain valid on the fallback path.
    assert _impl._validate_mxfp8_outputs(
        values_aligned, scales_aligned, source=y_aligned, **kwargs
    ) == (values_aligned, scales_aligned)


def test_run_finalize_or_mxfp8_real_fallback_launcher_sliced_buffers(monkeypatch):
    """Exercise the real fallback launcher closure (compile stubbed) with sliced buffers."""
    monkeypatch.setattr(
        mxfp8_rows,
        "quantize_mxfp8_rows_cute",
        lambda *a, **kw: (_ for _ in ()).throw(
            AssertionError("should not invoke fallback lookup")
        ),
    )

    tokens, hidden_size = 16, 128
    scale_bytes = _impl._mxfp8_scale_mma_nbytes(tokens, hidden_size)
    y = _sliced_view(tokens * hidden_size, torch.bfloat16, align_mod16=0).view(
        tokens, hidden_size
    )
    fp8_vals = _sliced_view(
        tokens * hidden_size, torch.float8_e4m3fn, align_mod16=0
    ).view(tokens, hidden_size)
    fp8_smma = _sliced_view(scale_bytes, torch.uint8, align_mod16=0)
    bad_vals = _sliced_view(
        tokens * hidden_size, torch.float8_e4m3fn, align_mod16=8
    ).view(tokens, hidden_size)
    bad_smma = _sliced_view(scale_bytes, torch.uint8, align_mod16=4)

    raw_calls: list[tuple[float, tuple]] = []
    compiled_min_amaxes: list[float] = []

    def _compile(launch, *args, **kwargs):
        specialization_min_amax = float(launch._min_amax)
        compiled_min_amaxes.append(specialization_min_amax)

        def _raw(*call_args):
            raw_calls.append((specialization_min_amax, call_args))

        return _raw

    monkeypatch.setattr(mxfp8_rows, "b12x_compile", _compile)
    monkeypatch.setattr(mxfp8_rows, "current_cuda_stream", lambda: 7)
    monkeypatch.setattr(
        mxfp8_rows.torch.cuda, "device", lambda *_a, **_kw: nullcontext()
    )
    monkeypatch.setattr(
        mxfp8_rows, "raise_if_kernel_resolution_frozen", lambda *a, **kw: None
    )

    mxfp8_rows._get_compiled_mxfp8_rows_quant.cache_clear()
    try:
        subgroup_width, threads = mxfp8_rows.mxfp8_rows_quant_launch_options(
            tokens, "linear"
        )

        def _real_launcher(min_amax: float):
            return mxfp8_rows._get_compiled_mxfp8_rows_quant(
                hidden_size,
                torch.bfloat16,
                subgroup_width,
                threads,
                "linear",
                min_amax,
                write_scale_rows=False,
                device_ordinal=0,
                sm_count=128,
            )

        events: list[tuple] = []
        dummy = torch.empty((1,))
        state = SimpleNamespace(
            query=SimpleNamespace(
                lagged_mix=True,
                has_norm_weight=True,
                hidden_size=hidden_size,
                max_tokens=tokens,
            ),
            config=SimpleNamespace(backend="tf32_gram_proj", projection_k_splits=2),
            launchers={
                "finalize": lambda **kw: events.append(("finalize", kw["y"] is y)),
                "fallback_mxfp8_quant_m0": _real_launcher(0.0),
                "fallback_mxfp8_quant_m1": _real_launcher(1e-4),
            },
        )
        assert sorted(compiled_min_amaxes) == [0.0, 1e-4]
        assert state.launchers["fallback_mxfp8_quant_m0"] is not state.launchers[
            "fallback_mxfp8_quant_m1"
        ]
        common = dict(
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
            write_bf16=True,
        )

        for bad_values, bad_scales, match in (
            (bad_vals, fp8_smma, "fp8_values must be 16-byte aligned"),
            (fp8_vals, bad_smma, "fp8_scale_mma must be 16-byte aligned"),
        ):
            events.clear()
            raw_calls.clear()
            with pytest.raises(ValueError, match=match):
                _impl._run_finalize_or_mxfp8(
                    state,
                    **common,
                    fp8_values=bad_values,
                    fp8_scale_mma=bad_scales,
                    min_amax=0.0,
                )
            assert events == [] and raw_calls == []

        for min_amax in (0.0, 1e-4):
            events.clear()
            raw_calls.clear()
            _impl._run_finalize_or_mxfp8(
                state,
                **common,
                fp8_values=fp8_vals,
                fp8_scale_mma=fp8_smma,
                min_amax=min_amax,
            )
            assert events == [("finalize", True)]
            assert len(raw_calls) == 1
            selected_min_amax, raw = raw_calls[0]
            assert selected_min_amax == min_amax
            assert [int(arg._pointer) for arg in raw[:4]] == [
                y.data_ptr(),
                fp8_vals.data_ptr(),
                fp8_smma.data_ptr(),
                fp8_smma.data_ptr(),
            ]
            assert raw[4:] == (tokens, hidden_size, 2, 7)
    finally:
        mxfp8_rows._get_compiled_mxfp8_rows_quant.cache_clear()

    with pytest.raises(ValueError, match="lagged_mix=True"):
        _impl._validate_mxfp8_outputs(
            fp8_vals,
            fp8_smma,
            tokens=tokens,
            hidden_size=hidden_size,
            device=fp8_vals.device,
            min_amax=1e-4,
            forbidden_tensors=(),
            lagged_mix=False,
        )
