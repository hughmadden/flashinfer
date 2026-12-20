"""Host launch legality and heuristic membership for dense Trellis."""

from dataclasses import replace
from types import SimpleNamespace

import pytest

from b12x.gemm.trellis_linear._tuning import (
    TUNING,
    TrellisConfig,
    TrellisQuery,
    _shared_memory_bytes,
    _sm120_underfill_streamk_default,
)
from b12x.moe._shared.kernels.w4a16.kernel.gemm import W4A16GemmKernel
from b12x.preparation import DeviceIdentity


DEVICE = DeviceIdentity("nvidia", (12, 0), 120, "SM120")


def query(layout="native", **changes):
    paired = layout != "native"
    axis = layout[-1] if paired else None
    return replace(
        TrellisQuery(
            max_rows=128,
            in_features=256 if axis == "k" else 4096,
            out_features=256 if axis == "n" else 4096,
            input_dtype="float16",
            compute_dtype="float16",
            output_dtype="float16",
            codebook="mcg",
            bits=3,
            weight_layout=layout,
            pair_kind=layout[:3].upper() if paired else None,
            rate_axis=axis,
        ),
        **changes,
    )


def kernel(q, config):
    return W4A16GemmKernel(
        size_m=q.max_rows,
        size_n=q.out_features,
        size_k=q.in_features,
        num_experts=1,
        top_k=1,
        mul_topk_weights=False,
        tile_n=config.tile_n,
        tile_k=config.tile_k,
        moe_block_size=config.block_rows,
        max_m_blocks=(q.max_rows + config.block_rows - 1) // config.block_rows,
        element_dtype="fp16",
        weight_layout="trellis_t256",
        scale_format="e4m3_k32",
        w13_layout="packed",
        trellis_bits=q.bits,
        trellis_codebook=q.codebook,
        trellis_pair_kind=q.pair_kind,
        trellis_rate_axis=q.rate_axis,
        dense_route_fast_path=True,
        schedule_whole_tiles=True,
    )


def test_three_bit_large_tile_matches_kernel_allocation():
    q = query(autotune_effort="audit")
    config = TrellisConfig(backend="cutedsl", block_rows=64, tile_k=128, tile_n=128)
    assert _shared_memory_bytes(q, config) == 93_184
    assert kernel(q, config).shared_words * 4 == 93_184
    assert config in {config for _, config in TUNING.choices(q, DEVICE)}


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
def test_search_memory_accounting_matches_kernel(layout):
    for bits in (2, 3, 4, 5, 6) if layout == "native" else (3,):
        q = query(layout, bits=bits)
        for _, config in TUNING.choices(q, DEVICE):
            assert _shared_memory_bytes(q, config) == kernel(q, config).shared_words * 4


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
@pytest.mark.parametrize("rows", (1, 128, 7681, 15361))
def test_defaults_belong_to_every_effort(layout, rows):
    q = query(layout, max_rows=rows)
    default = TUNING.default_config(q, DEVICE)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        configured = TUNING.configure(active, device=DEVICE)
        configured.space.validate(TUNING.config_payload(default))
        choices = {config for _, config in TUNING.choices(active, DEVICE)}
        assert default in choices
        if effort == "off":
            assert choices == {default}
    if layout.endswith("_n"):
        assert default.tile_n == 256


def test_effort_is_captured_at_query_construction(monkeypatch):
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "off")
    q = query()
    monkeypatch.setenv("B12X_AUTOTUNE_EFFORT", "max")
    assert q.autotune_effort == "off"
    assert TUNING.parameter_space(q, DEVICE).autotune_effort == "off"


def test_effort_does_not_change_plan_compile_jobs():
    import torch

    from b12x.gemm.trellis_linear._preparation import plan
    from b12x.moe._shared.kernels.w4a16.prepare import PreparedTrellis256DenseWeight

    low = query(autotune_effort="off")
    maximum = replace(low, autotune_effort="audit")
    empty = torch.empty(0)
    weight = PreparedTrellis256DenseWeight(
        trellis=empty,
        suh=empty,
        svh=empty,
        scale=empty,
        global_scale=empty,
        workspace=empty,
        in_features=low.in_features,
        out_features=low.out_features,
        params_dtype=torch.float16,
        trellis_bits=low.bits,
        trellis_codebook=low.codebook,
    )
    low_plan = plan(low, weight=weight)
    maximum_plan = plan(maximum, weight=weight)
    config = TUNING.default_config(low, DEVICE)
    device = SimpleNamespace(ordinal=0, identity=DEVICE)
    assert TUNING.encode_query(low) != TUNING.encode_query(maximum)
    jobs = low_plan._compile_jobs(config, device)
    assert jobs == maximum_plan._compile_jobs(config, device)
    assert jobs[0].args[0]["autotune_effort"] == "default"


SM121_DEVICE = DeviceIdentity("nvidia", (12, 1), 48, "SM121")
SM120_84_DEVICE = DeviceIdentity("nvidia", (12, 0), 84, "SM120")
SM103_DEVICE = DeviceIdentity("nvidia", (10, 3), 148, "SM103")


@pytest.mark.parametrize(
    ("max_rows", "out_features", "expected"),
    [
        (1, 1024, (8, 128, 64)),
        (8, 3072, (8, 128, 64)),
        (9, 2048, (16, 128, 64)),
        (16, 3072, (16, 128, 64)),
        (17, 2560, (32, 128, 64)),
        (33, 1536, (48, 128, 64)),
        (49, 3072, (64, 128, 64)),
        (64, 3072, (64, 128, 64)),
        (1, 4096, (8, 64, 128)),
        (16, 5120, (16, 64, 128)),
        (64, 6144, (64, 64, 128)),
        (1, 8192, (8, 64, 256)),
        (48, 12288, (48, 64, 256)),
        (64, 12288, (64, 64, 256)),
        (65, 1024, (64, 128, 64)),
        (128, 1536, (64, 128, 64)),
        (128, 2048, (64, 64, 128)),
        (128, 3072, (64, 64, 128)),
        (128, 4096, (64, 64, 256)),
        (128, 6144, (64, 64, 256)),
        # Multi-wave wide projections (N > 48 * 256 = 12288) keep tight row
        # tiles and narrow tile_n only when SM wave utilization strictly improves.
        (1, 12800, (16, 64, 128)),
        (16, 12800, (16, 64, 128)),
        (32, 12800, (32, 128, 64)),
        (48, 12800, (48, 128, 64)),
        (64, 12800, (64, 128, 64)),
        (65, 12800, (48, 64, 128)),
        (96, 12800, (48, 64, 128)),
        (128, 12800, (64, 64, 128)),
        (1, 12928, (16, 64, 128)),
        (32, 12928, (32, 128, 64)),
        (128, 12928, (64, 64, 128)),
        (1, 14336, (16, 64, 128)),
        (32, 14336, (32, 128, 64)),
        (96, 14336, (48, 64, 128)),
        (128, 14336, (64, 64, 128)),
        (1, 15360, (16, 64, 128)),
        (48, 15360, (48, 128, 64)),
        (65, 15360, (48, 64, 128)),
        (128, 15360, (64, 64, 128)),
        (1, 16384, (16, 64, 128)),
        (32, 16384, (32, 64, 128)),
        (64, 16384, (64, 64, 128)),
        (96, 16384, (48, 64, 256)),
        (128, 16384, (64, 64, 256)),
        (1, 18432, (16, 64, 128)),
        (32, 18432, (32, 64, 128)),
        (64, 18432, (64, 64, 128)),
        (96, 18432, (48, 64, 256)),
        (128, 18432, (64, 64, 256)),
        (1, 20480, (16, 64, 256)),
        (32, 20480, (32, 64, 256)),
        (64, 20480, (64, 64, 256)),
        (96, 20480, (48, 64, 128)),
        (128, 20480, (64, 64, 128)),
        (1, 24576, (16, 64, 256)),
        (64, 24576, (64, 64, 256)),
        (96, 24576, (48, 64, 256)),
        (128, 24576, (64, 64, 256)),
        (1, 36864, (16, 64, 256)),
        (128, 36864, (64, 64, 256)),
        # Narrow prefill (max_rows > 128 with M64 tasks < 48) fills one SM121 wave;
        # already-saturated or non-overflowing prefill falls through to generic geometry.
        (129, 1024, (64, 128, 64)),
        (129, 18432, (64, 64, 256)),
        (256, 4096, (48, 64, 128)),
        (512, 4096, (64, 64, 256)),
    ],
)
def test_sm121_wave_filling_defaults(max_rows, out_features, expected):
    q = query(max_rows=max_rows, in_features=4096, out_features=out_features, bits=4)
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)


@pytest.mark.parametrize("layout", ("native", "p24_k", "p33_k", "p24_n", "p33_n"))
@pytest.mark.parametrize("rows", (1, 16, 64, 128, 256))
def test_sm121_defaults_valid_and_in_choices_across_rates(layout, rows):
    for bits in (2, 3, 4, 5, 6) if layout == "native" else (3,):
        q = query(layout, max_rows=rows, bits=bits)
        default = TUNING.default_config(q, SM121_DEVICE)
        TUNING.validate_config(q, default, SM121_DEVICE)
        if layout.endswith("_n"):
            assert default.tile_n == 256
        for effort in ("off", "default", "audit"):
            active = replace(q, autotune_effort=effort)
            choices = {cfg for _, cfg in TUNING.choices(active, SM121_DEVICE)}
            assert default in choices
            if effort == "off":
                assert choices == {default}


@pytest.mark.parametrize(
    "out_features", (12800, 12928, 14336, 15360, 16384, 18432, 20480, 24576)
)
@pytest.mark.parametrize("rows", (1, 16, 32, 48, 64, 65, 96, 128))
def test_sm121_wide_multiwave_defaults_valid_and_in_choices_across_rates(
    out_features, rows
):
    for bits in (2, 3, 4, 5, 6):
        q = query(max_rows=rows, in_features=4096, out_features=out_features, bits=bits)
        default = TUNING.default_config(q, SM121_DEVICE)
        TUNING.validate_config(q, default, SM121_DEVICE)
        for effort in ("off", "default", "audit"):
            active = replace(q, autotune_effort=effort)
            choices = {cfg for _, cfg in TUNING.choices(active, SM121_DEVICE)}
            assert default in choices
            if effort == "off":
                assert choices == {default}


@pytest.mark.parametrize("non_sm120", (SM103_DEVICE,))
@pytest.mark.parametrize("out_features", (1024, 2048, 4096, 6144, 8192, 14336, 18432))
@pytest.mark.parametrize("rows", (1, 16, 64, 128))
def test_non_sm121_defaults_preserved(non_sm120, out_features, rows):
    q = query(max_rows=rows, in_features=4096, out_features=out_features, bits=4)
    default = TUNING.default_config(q, non_sm120)
    assert (default.block_rows, default.tile_k, default.tile_n) == (64, 64, 256)
    assert TUNING.candidate_contract_version == 5


SM89_DEVICE = DeviceIdentity("nvidia", (8, 9), 128, "SM89")


@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "bits", "expected"),
    [
        # Narrow prefill single-wave SM121 fill (base M64 tasks < 48).
        (129, 4096, 128, 4, (16, 128, 64)),
        (192, 5120, 128, 4, (16, 128, 64)),
        (512, 5120, 128, 4, (32, 128, 64)),
        (2048, 4096, 128, 4, (48, 128, 128)),
        (129, 4096, 256, 4, (16, 128, 64)),
        (192, 5120, 256, 4, (16, 128, 64)),
        (256, 5120, 256, 4, (32, 128, 64)),
        (512, 5120, 256, 4, (48, 128, 64)),
        (1024, 5120, 256, 4, (48, 128, 128)),
        (2048, 4096, 256, 4, (48, 64, 256)),
        (129, 4096, 512, 4, (32, 128, 64)),
        (192, 5120, 512, 4, (32, 128, 64)),
        (256, 5120, 512, 4, (48, 128, 64)),
        (512, 5120, 512, 4, (48, 128, 128)),
        (1024, 5120, 512, 4, (48, 64, 256)),
        (256, 5120, 640, 4, (64, 128, 64)),
        (512, 5120, 640, 4, (64, 64, 128)),
        (192, 5120, 1024, 4, (64, 128, 64)),
        (256, 5120, 1024, 4, (48, 128, 128)),
        (512, 5120, 1024, 4, (48, 64, 256)),
        (192, 5120, 1408, 4, (48, 128, 128)),
        (256, 5120, 1408, 4, (64, 64, 128)),
        (160, 5120, 1536, 4, (48, 128, 128)),
        (192, 5120, 1536, 4, (48, 128, 128)),
        (192, 5120, 1536, 6, (48, 64, 128)),
        (256, 5120, 1536, 3, (64, 128, 128)),
        (256, 5120, 1536, 4, (64, 64, 128)),
        (256, 5120, 1536, 6, (64, 64, 128)),
        (384, 5120, 1536, 4, (48, 64, 256)),
        (192, 4096, 2048, 3, (64, 128, 128)),
        (192, 4096, 2048, 4, (64, 64, 128)),
        (192, 4096, 2048, 6, (64, 64, 128)),
        (160, 4096, 2560, 4, (48, 64, 256)),
        (256, 4096, 2560, 4, (64, 64, 256)),
        (160, 4096, 3072, 4, (48, 64, 256)),
        (192, 4096, 3072, 4, (48, 64, 256)),
        (256, 4096, 3072, 4, (64, 64, 256)),
        # Multi-wave mid-batch N <= 12288 (N % 256 == 0).
        (65, 4096, 8448, 4, (48, 64, 128)),
        (96, 4096, 8448, 4, (48, 64, 128)),
        (128, 4096, 8448, 4, (64, 64, 128)),
        (65, 4096, 9216, 4, (48, 64, 128)),
        (96, 4096, 9216, 4, (48, 64, 128)),
        (96, 4096, 9216, 6, (48, 64, 128)),
        (128, 4096, 9216, 4, (64, 64, 128)),
        (128, 4096, 9216, 6, (64, 64, 128)),
        (96, 4096, 9472, 4, (48, 64, 256)),
        (128, 4096, 9472, 4, (64, 64, 256)),
        (96, 5120, 10240, 4, (48, 64, 256)),
        (128, 5120, 10240, 4, (64, 64, 256)),
        (96, 4096, 12288, 4, (48, 64, 256)),
        (128, 4096, 12288, 4, (64, 64, 256)),
        # 2-CTA/SM shared-memory boundary at 97..128 rows, N <= 8192 (bits <= 5 vs bits == 6).
        (128, 7168, 7168, 4, (48, 64, 128)),
        (128, 7168, 7168, 5, (48, 64, 128)),
        (128, 7168, 7168, 6, (64, 64, 128)),
        (128, 4096, 8192, 4, (48, 64, 128)),
        (128, 4096, 8192, 6, (64, 64, 128)),
        # Multi-wave non-256-multiple N (N % 256 == 128, N <= 12288).
        (1, 4096, 6272, 4, (16, 64, 128)),
        (16, 4096, 6272, 4, (16, 64, 128)),
        (32, 4096, 6272, 4, (32, 64, 128)),
        (48, 4096, 6272, 4, (48, 64, 128)),
        (64, 4096, 6272, 4, (64, 128, 64)),
        (96, 4096, 6272, 4, (48, 64, 128)),
        (128, 4096, 6272, 4, (48, 64, 128)),
        (128, 4096, 6272, 6, (64, 64, 128)),
        (16, 4096, 7296, 4, (16, 64, 128)),
        (64, 4096, 7296, 4, (64, 128, 64)),
        (128, 4096, 7296, 4, (48, 64, 128)),
        (16, 4096, 8320, 4, (16, 64, 128)),
        (64, 4096, 8320, 4, (64, 128, 64)),
        (96, 4096, 8320, 4, (48, 64, 128)),
        (128, 4096, 8320, 4, (64, 64, 128)),
        (64, 4096, 9344, 4, (64, 64, 128)),
        (96, 5120, 3200, 4, (48, 64, 128)),
        (128, 5120, 3200, 4, (48, 64, 128)),
        (96, 4096, 3968, 4, (48, 64, 128)),
        (128, 4096, 3968, 4, (48, 64, 128)),
        (128, 4096, 3968, 6, (64, 64, 128)),
        (128, 4096, 5248, 4, (48, 64, 128)),
        (128, 4096, 5248, 6, (64, 64, 128)),
        (96, 4096, 10368, 4, (48, 64, 128)),
        (128, 4096, 10368, 4, (64, 64, 128)),
        # 3-wave spill overflow guard vs preserved 3-wave M48/N256 cases.
        (256, 4096, 6400, 4, (64, 64, 256)),
        (256, 4096, 6912, 4, (64, 64, 256)),
        (256, 7168, 7168, 4, (64, 64, 256)),
        (256, 7168, 7168, 6, (64, 64, 256)),
        (512, 4096, 3584, 4, (64, 64, 256)),
        (192, 4096, 9472, 4, (64, 64, 256)),
        (129, 4096, 9472, 4, (48, 64, 256)),
        (160, 4096, 9216, 4, (48, 64, 256)),
        (192, 4096, 9216, 4, (48, 64, 256)),
        (320, 5120, 5120, 4, (48, 64, 256)),
        (384, 4096, 4608, 4, (48, 64, 256)),
        (448, 4096, 3584, 4, (48, 64, 256)),
    ],
)
def test_sm121_prefill_and_midbatch_defaults(
    max_rows, in_features, out_features, bits, expected
):
    q = query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)
    for effort in ("off", "default", "audit"):
        active = replace(q, autotune_effort=effort)
        plan = TUNING.eligible_plan(active, SM121_DEVICE)
        configs = {cfg for _, cfg in plan.candidates}
        assert default in configs
        if effort == "off":
            assert configs == {default}


@pytest.mark.parametrize(
    ("layout", "max_rows", "in_features", "out_features", "expected"),
    [
        ("p24_n", 160, 3584, 256, (16, 64, 256)),
        ("p24_n", 256, 3584, 256, (16, 64, 256)),
        ("p24_n", 512, 3584, 256, (16, 64, 256)),
        ("p24_n", 1024, 3584, 256, (32, 64, 256)),
        ("p33_n", 256, 3584, 256, (16, 64, 256)),
        ("p24_k", 192, 256, 1536, (48, 128, 128)),
        ("p24_k", 256, 256, 1536, (64, 64, 128)),
        ("p33_k", 192, 256, 1536, (48, 128, 128)),
    ],
)
def test_sm121_paired_layout_prefill_defaults(
    layout, max_rows, in_features, out_features, expected
):
    q = query(
        layout,
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=3,
    )
    default = TUNING.default_config(q, SM121_DEVICE)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_DEVICE)
    if layout.endswith("_n"):
        assert default.tile_n == 256


@pytest.mark.parametrize("bad_sm_count", (None, 0, -1, True))
def test_sm121_defensive_sm_count_guard(bad_sm_count):
    from b12x.gemm.trellis_linear._tuning import _sm121_wave_filling_default

    q = query(max_rows=192, in_features=5120, out_features=1536, bits=4)
    bad_device = SimpleNamespace(compute_capability=(12, 1), sm_count=bad_sm_count)
    assert _sm121_wave_filling_default(q, bad_device) is None


@pytest.mark.parametrize("non_sm120", (SM103_DEVICE, SM89_DEVICE))
@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "bits", "expected"),
    [
        (192, 5120, 256, 4, (64, 64, 256)),
        (192, 5120, 1536, 4, (64, 64, 256)),
        (256, 7168, 7168, 4, (64, 64, 256)),
        (96, 4096, 9216, 4, (64, 64, 256)),
        (128, 4096, 9216, 4, (64, 64, 256)),
        (16, 4096, 6272, 4, (64, 64, 128)),
        (96, 4096, 3968, 4, (64, 64, 128)),
        (128, 4096, 3968, 4, (64, 64, 128)),
    ],
)
def test_non_sm120_prefill_and_midbatch_defaults_unchanged(
    non_sm120, max_rows, in_features, out_features, bits, expected
):
    q = query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    default = TUNING.default_config(q, non_sm120)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected


@pytest.mark.parametrize("sm120", (DEVICE, SM120_84_DEVICE))
@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "bits", "expected_120", "expected_84"),
    [
        (192, 5120, 256, 4, (64, 128, 64), (64, 128, 64)),
        (192, 5120, 1536, 4, (64, 128, 64), (64, 128, 64)),
        (256, 7168, 7168, 4, (64, 64, 256), (64, 64, 256)),
        (96, 4096, 9216, 4, (64, 64, 256), (64, 64, 256)),
        (128, 4096, 9216, 4, (64, 64, 256), (64, 64, 256)),
        (96, 4096, 3968, 4, (64, 128, 64), (64, 64, 128)),
        (128, 4096, 3968, 4, (64, 128, 64), (64, 64, 128)),
    ],
)
def test_sm120_prefill_and_midbatch_defaults(
    sm120,
    max_rows,
    in_features,
    out_features,
    bits,
    expected_120,
    expected_84,
):
    q = query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=bits,
    )
    default = TUNING.default_config(q, sm120)
    expected = expected_120 if sm120 is DEVICE else expected_84
    assert (default.block_rows, default.tile_k, default.tile_n) == expected


def test_sm121_and_non_sm121_fuzz_sweep_validity_and_reachability():
    from b12x.moe._shared.kernels.w4a16.kernel.execution import (
        _trellis256_dense_launch_geometry,
    )

    shapes = [
        (1, 4096, 256),
        (16, 4096, 6272),
        (48, 4096, 7296),
        (64, 4096, 8320),
        (65, 4096, 9216),
        (96, 4096, 3968),
        (96, 4096, 9216),
        (96, 5120, 10240),
        (128, 4096, 3968),
        (128, 4096, 7168),
        (128, 4096, 9216),
        (128, 4096, 12288),
        (128, 7168, 18432),
        (129, 4096, 256),
        (160, 5120, 1536),
        (192, 5120, 1536),
        (192, 4096, 9472),
        (256, 7168, 7168),
        (256, 4096, 3968),
        (512, 5120, 512),
        (512, 4096, 3584),
        (1024, 5120, 256),
        (2048, 5120, 5120),
    ]
    for max_rows, in_features, out_features in shapes:
        for bits, codebook in ((2, "mcg"), (3, "lut_e4m3"), (4, "mcg"), (6, "mcg")):
            for dtype in ("float16", "bfloat16"):
                q = query(
                    max_rows=max_rows,
                    in_features=in_features,
                    out_features=out_features,
                    bits=bits,
                    codebook=codebook,
                    input_dtype=dtype,
                    compute_dtype=dtype,
                    output_dtype=dtype,
                )
                sm121_default = TUNING.default_config(q, SM121_DEVICE)
                TUNING.validate_config(q, sm121_default, SM121_DEVICE)
                off_plan = TUNING.eligible_plan(
                    replace(q, autotune_effort="off"), SM121_DEVICE
                )
                assert {cfg for _, cfg in off_plan.candidates} == {sm121_default}
                default_plan = TUNING.eligible_plan(
                    replace(q, autotune_effort="default"), SM121_DEVICE
                )
                assert sm121_default in {cfg for _, cfg in default_plan.candidates}
                for non_sm120 in (SM103_DEVICE, SM89_DEVICE):
                    br, (tk, tn) = _trellis256_dense_launch_geometry(
                        size_m=max_rows,
                        size_k=in_features,
                        size_n=out_features,
                        sms=non_sm120.sm_count,
                    )
                    assert TUNING.default_config(q, non_sm120) == TrellisConfig(
                        backend="cutedsl", block_rows=br, tile_k=tk, tile_n=tn
                    )
                sm120_default = TUNING.default_config(q, DEVICE)
                TUNING.validate_config(q, sm120_default, DEVICE)
                if max_rows > 64:
                    underfill = _sm120_underfill_streamk_default(q, DEVICE)
                    if underfill is not None:
                        assert sm120_default == underfill
                    else:
                        br, (tk, tn) = _trellis256_dense_launch_geometry(
                            size_m=max_rows,
                            size_k=in_features,
                            size_n=out_features,
                            sms=DEVICE.sm_count,
                        )
                        assert sm120_default == TrellisConfig(
                            backend="cutedsl", block_rows=br, tile_k=tk, tile_n=tn
                        )
                else:
                    expected_rows = next(
                        rows for rows in (16, 32, 48, 64) if max_rows <= rows
                    )
                    assert sm120_default.block_rows == expected_rows
