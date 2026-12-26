"""CPU contracts for MXFP8 prefill raster selection and candidate planning."""

from dataclasses import replace

import pytest

from b12x._lib import sm80_pipeline
from b12x.gemm import _tuning as dense, blockscaled
from b12x.gemm.blockscaled import _tuning as packed
from b12x.preparation import (
    DetectedDevice,
    DeviceIdentity,
    PreparationSession,
    autotune_effort,
)


SM89 = DeviceIdentity("nvidia", (8, 9), 114, "SM89")
SM120 = DeviceIdentity("nvidia", (12, 0), 188, "SM120")


def _projection(m, k, n):
    return blockscaled.BlockscaledQuery(
        recipe="mxfp8",
        num_tokens=m,
        in_features=k,
        padded_in_features=k,
        out_features=n,
        allow_bf16_atomic_reduction=False,
        output_mode="provided",
        workspace_form="provided",
        autotune_effort="default",
    )


@pytest.mark.parametrize("target", [(8, 9), (10, 0)], ids=["ada", "offline"])
@pytest.mark.parametrize("k,n", [(768, 25600), (1280, 4096)])
def test_sm89_prefill_candidate_memory_envelope(monkeypatch, target, k, n):
    # Offline planning can see a different DSL target than the device being tuned.
    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: target)
    query = _projection(4096, k, n)
    plan = blockscaled.plan(query)
    request = plan.request(name="projection", prepare_call=lambda state: pytest.fail())
    device = DetectedDevice(ordinal=0, identity=SM89)
    with (
        autotune_effort("default"),
        PreparationSession(
            device=device, compile_workers=0, reclaim_programs=False
        ) as session,
    ):
        envelope = session.candidate_memory_envelope((request,))
    candidates = [c for _, c in plan.contract.choices(query, SM89)]
    assert all(c.mode == "quantized" for c in candidates)
    assert sum(c.mode == "quantized" for c in candidates) > 1
    for config in candidates:
        if config.dense_config is not None:
            assert config.dense_config["preserve_raster"] is False
    a16_plan = blockscaled.plan(replace(query, activation_mode="a16"))
    a16_request = a16_plan.request(
        name="projection_a16", prepare_call=lambda state: pytest.fail()
    )
    with (
        autotune_effort("default"),
        PreparationSession(
            device=device, compile_workers=0, reclaim_programs=False
        ) as session,
    ):
        a16_envelope = session.candidate_memory_envelope((a16_request,))
    assert a16_envelope.scratch_nbytes >= 2 * k * n  # A16 expanded weight


@pytest.mark.parametrize(
    "device,m,k,n,tile_k,unroll,raster",
    [
        (SM89, 256, 768, 25600, 128, False, None),
        (SM89, 512, 768, 25600, 128, False, False),
        (SM89, 4096, 768, 25600, 128, False, False),
        (SM89, 8192, 320, 5120, 64, False, False),
        (SM120, 2048, 6144, 25600, 64, True, False),
        (SM120, 4096, 6144, 25600, 64, True, True),
    ],
)
def test_mxfp8_prefill_raster_default(
    monkeypatch, device, m, k, n, tile_k, unroll, raster
):
    monkeypatch.setattr(
        sm80_pipeline, "target_arch_major_minor", lambda: device.compute_capability
    )
    query = _projection(m, k, n)
    inner = packed.quantized_query(query, expected_m=packed.quantized_expected_m(query))
    config = dense.TUNING.configure(inner, device=device).default
    assert config.tile_k == tile_k
    assert config.large_m_unroll is unroll
    assert config.preserve_raster is raster


def test_sm89_invalid_raster_override_is_rejected(monkeypatch):
    monkeypatch.setattr(sm80_pipeline, "target_arch_major_minor", lambda: (8, 9))
    inner = packed.quantized_query(_projection(4096, 768, 25600), expected_m=4096)
    invalid = replace(dense.default_config(inner, SM89), preserve_raster=True)
    with pytest.raises(ValueError, match="preserve_raster=True"):
        dense.TUNING.configure(inner, device=SM89, override=invalid)
    constrained = replace(inner, overrides={"_preserve_raster_override": True})
    with pytest.raises(ValueError, match="preserve_raster"):
        dense.TUNING.configure(constrained, device=SM89)
