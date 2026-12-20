"""SM120 dense-Trellis wave-filling and Stream-K correctness tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

from b12x.gemm.trellis_linear._tuning import (
    TUNING,
    TrellisConfig,
    TrellisQuery,
    _c_tmp_elements,
    _sm120_decode_default,
    _sm120_streamk_schedule,
    _sm120_underfill_streamk_default,
    _sm121_wave_filling_default,
)
from b12x.moe._shared.kernels.w4a16.kernel.launch_geometry import (
    _trellis256_dense_launch_geometry,
    trellis256_dense_streamk_grid_x,
    w4a16_workspace_elements,
)
from b12x.preparation import DeviceIdentity


SM120_188 = DeviceIdentity("nvidia", (12, 0), 188, "RTX PRO 6000 Blackwell Max-Q")
SM120_84 = DeviceIdentity("nvidia", (12, 0), 84, "RTX 5080")
SM121_48 = DeviceIdentity("nvidia", (12, 1), 48, "GB10")
SM103_148 = DeviceIdentity("nvidia", (10, 3), 148, "SM103")

_QUOKKA_OUT_FEATURES = (1536, 4352, 5120, 8704, 12288, 17408)
_QUOKKA_IN_FEATURES = (5120, 17408)
_QUOKKA_SHAPE_DIMS = (
    (5120, 12288),
    (5120, 10240),
    (5120, 6144),
    (5120, 17408),
    (17408, 5120),
    (6144, 5120),
    (2560, 12288),
    (5120, 5120),
    (2560, 10240),
    (5120, 3072),
    (2560, 6144),
    (5120, 8704),
    (2560, 17408),
    (17408, 2560),
    (8704, 5120),
    (6144, 2560),
    (3072, 5120),
    (1280, 12288),
    (5120, 2560),
    (1280, 10240),
    (5120, 1536),
    (1280, 6144),
    (5120, 4352),
    (1280, 17408),
    (17408, 1280),
    (4352, 5120),
    (6144, 1280),
    (1536, 5120),
)


def _query(
    *,
    max_rows: int,
    in_features: int = 5120,
    out_features: int,
    bits: int = 4,
    codebook: str = "mcg",
    weight_layout: str = "native",
    pair_kind: str | None = None,
    rate_axis: str | None = None,
    input_dtype: str = "float16",
    compute_dtype: str = "float16",
    output_dtype: str = "float16",
) -> TrellisQuery:
    return TrellisQuery(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        input_dtype=input_dtype,
        compute_dtype=compute_dtype,
        output_dtype=output_dtype,
        codebook=codebook,
        bits=bits,
        weight_layout=weight_layout,
        pair_kind=pair_kind,
        rate_axis=rate_axis,
    )


@pytest.mark.parametrize("codebook", ("mcg", "mul1"))
@pytest.mark.parametrize("bits", (4, 5, 6))
@pytest.mark.parametrize("max_rows", range(1, 17))
@pytest.mark.parametrize("out_features", _QUOKKA_OUT_FEATURES)
def test_sm120_decode_default_is_m16_k128_n64_across_quokka_shapes(
    max_rows, out_features, bits, codebook
):
    q = _query(
        max_rows=max_rows,
        out_features=out_features,
        bits=bits,
        codebook=codebook,
    )
    config = TUNING.default_config(q, SM120_188)
    assert (config.block_rows, config.tile_k, config.tile_n) == (16, 128, 64)
    assert config.block_rows >= 16
    TUNING.validate_config(q, config, SM120_188)
    assert _sm120_streamk_schedule(q, config, (12, 0))
    # SM121 must remain on its original wave-filling selection.
    assert _sm120_decode_default(q, SM121_48) is None
    sm121_default = TUNING.default_config(q, SM121_48)
    assert sm121_default == _sm121_wave_filling_default(q, SM121_48)
    TUNING.validate_config(q, sm121_default, SM121_48)


@pytest.mark.parametrize("in_features", _QUOKKA_IN_FEATURES)
@pytest.mark.parametrize("max_rows", (17, 32, 33, 48, 49, 64))
def test_sm120_tight_block_rows_across_decode_ranges(in_features, max_rows):
    expected_rows = next(rows for rows in (16, 32, 48, 64) if max_rows <= rows)
    for out_features in _QUOKKA_OUT_FEATURES:
        q = _query(
            max_rows=max_rows,
            in_features=in_features,
            out_features=out_features,
            bits=6,
        )
        config = TUNING.default_config(q, SM120_188)
        assert config.block_rows == expected_rows
        assert (config.tile_k, config.tile_n) == (128, 64)
        TUNING.validate_config(q, config, SM120_188)


@pytest.mark.parametrize(
    ("max_rows", "out_features", "bits"),
    [
        (1, 1536, 4),
        (3, 4352, 5),
        (8, 5120, 6),
        (16, 8704, 4),
        (16, 12288, 5),
        (16, 17408, 6),
    ],
)
def test_sm121_decode_defaults_unchanged(max_rows, out_features, bits):
    q = _query(max_rows=max_rows, out_features=out_features, bits=bits)
    assert _sm120_decode_default(q, SM121_48) is None
    default = TUNING.default_config(q, SM121_48)
    assert default == _sm121_wave_filling_default(q, SM121_48)
    # Explicit snapshot of the pre-change SM121 decisions for these shapes.
    if out_features == 1536:
        expected_rows = 8 if max_rows <= 8 else 16
        expected = (expected_rows, 128, 64)
    elif out_features == 17408:
        expected = (16, 64, 128)
    elif out_features in (4352, 5120):
        expected_rows = 8 if max_rows <= 8 else 16
        expected = (expected_rows, 64, 128)
    else:
        expected_rows = 8 if max_rows <= 8 else 16
        expected = (expected_rows, 64, 256)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    TUNING.validate_config(q, default, SM121_48)


@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "expected"),
    [
        (65, 5120, 12288, (64, 64, 256)),
        (128, 5120, 12288, (64, 64, 256)),
        (256, 5120, 17408, (64, 64, 256)),
        (1024, 5120, 12288, (64, 64, 256)),
        (1024, 17408, 5120, (64, 64, 256)),
        (1024, 5120, 17408, (64, 64, 256)),
    ],
)
def test_sm120_prefill_keeps_wide_high_tflops_tiles(
    max_rows, in_features, out_features, expected
):
    q = _query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=4,
    )
    config = TUNING.default_config(q, SM120_188)
    assert (config.block_rows, config.tile_k, config.tile_n) == expected
    TUNING.validate_config(q, config, SM120_188)


@pytest.mark.parametrize(
    ("layout", "pair_kind", "rate_axis", "in_features", "out_features"),
    [
        ("p24_k", "P24", "k", 256, 1536),
        ("p33_k", "P33", "k", 256, 1536),
        ("p24_n", "P24", "n", 5120, 256),
        ("p33_n", "P33", "n", 5120, 256),
    ],
)
def test_sm120_pairs_keep_whole_tile_schedule(
    layout, pair_kind, rate_axis, in_features, out_features
):
    q = _query(
        max_rows=16,
        in_features=in_features,
        out_features=out_features,
        bits=3,
        weight_layout=layout,
        pair_kind=pair_kind,
        rate_axis=rate_axis,
    )
    assert _sm120_decode_default(q, SM120_188) is None
    config = TUNING.default_config(q, SM120_188)
    TUNING.validate_config(q, config, SM120_188)
    assert not _sm120_streamk_schedule(q, config, (12, 0))
    br, (tk, tn) = _trellis256_dense_launch_geometry(
        size_m=16,
        size_k=in_features,
        size_n=out_features,
        sms=SM120_188.sm_count,
    )
    if rate_axis == "n":
        tn = 256
    assert (config.block_rows, config.tile_k, config.tile_n) == (br, tk, tn)


def test_streamk_schedule_guards_pair_m8_sm121_and_prefill():
    q = _query(max_rows=16, out_features=8704)
    config = TUNING.default_config(q, SM120_188)
    assert _sm120_streamk_schedule(q, config, (12, 0))
    assert not _sm120_streamk_schedule(q, config, (12, 1))
    assert not _sm120_streamk_schedule(q, config, (10, 3))
    assert not _sm120_streamk_schedule(
        q,
        TrellisConfig(backend="cutedsl", block_rows=8, tile_k=64, tile_n=256),
        (12, 0),
    )
    assert not _sm120_streamk_schedule(
        _query(max_rows=65, out_features=8704), config, (12, 0)
    )
    pair = _query(
        max_rows=16,
        in_features=5120,
        out_features=256,
        bits=3,
        weight_layout="p24_n",
        pair_kind="P24",
        rate_axis="n",
    )
    assert not _sm120_streamk_schedule(pair, config, (12, 0))


@pytest.mark.parametrize("bits", (4, 5, 6))
@pytest.mark.parametrize("out_features", _QUOKKA_OUT_FEATURES)
@pytest.mark.parametrize("max_rows", (1, 16, 64))
def test_streamk_workspace_and_c_tmp_cover_grid_and_lock_slots(
    max_rows, out_features, bits
):
    q = _query(max_rows=max_rows, out_features=out_features, bits=bits)
    config = TUNING.default_config(q, SM120_188)
    sms = SM120_188.sm_count
    lock_capacity = w4a16_workspace_elements(
        sms, max_blocks_per_sm=4, min_elements=out_features // 16
    )
    c_tmp_elements = _c_tmp_elements(q, config, sms)
    route_blocks = (max_rows + config.block_rows - 1) // config.block_rows
    n_tiles = out_features // config.tile_n
    k_tiles = 5120 // config.tile_k
    global_mn_tiles = route_blocks * n_tiles
    required_c_tmp = global_mn_tiles * config.block_rows * config.tile_n
    assert c_tmp_elements >= required_c_tmp
    # Kernel lock_slot / c_tmp slot is the local tail mn-tile index; the tail
    # is bounded by global_mn_tiles when Stream-K splits a sub-grid tail.
    assert lock_capacity >= sms * 4 + 2
    assert lock_capacity >= global_mn_tiles
    # Resident-CTA grid cap never exceeds sms * 4 for M-block kernels.
    for grid_cap in range(1, sms * 4 + 1):
        grid_x = trellis256_dense_streamk_grid_x(
            route_blocks=route_blocks,
            n_tiles=n_tiles,
            k_tiles=k_tiles,
            grid_cap=grid_cap,
            schedule_whole_tiles=False,
            moe_block_size=config.block_rows,
            tile_n=config.tile_n,
            trellis_pair_kind=None,
            lock_capacity=lock_capacity,
            c_tmp_elements=c_tmp_elements,
        )
        assert 1 <= grid_x <= grid_cap
        assert grid_x <= lock_capacity
        if grid_cap > global_mn_tiles and k_tiles > 1:
            expected = min(grid_cap, lock_capacity, global_mn_tiles * k_tiles)
            assert grid_x == expected
            assert grid_x >= global_mn_tiles
            assert grid_x > global_mn_tiles
            max_lock_slot = global_mn_tiles - 1
            assert max_lock_slot < grid_x
            assert max_lock_slot < lock_capacity
            required_lock_scratch = (
                (max_lock_slot + 1) * config.block_rows * config.tile_n
            )
            assert c_tmp_elements >= required_lock_scratch
        else:
            assert grid_x == min(grid_cap, global_mn_tiles)


def test_streamk_grid_helper_capacity_fallbacks_and_bounds():
    # N=1536, M<=16 -> g=24 mn-tiles, K=5120/128 -> k_tiles=40.
    route_blocks, n_tiles, k_tiles = 1, 24, 40
    grid_cap = 188
    lock_capacity = w4a16_workspace_elements(188)
    c_tmp_elements = 1536 * 16
    kwargs = dict(
        route_blocks=route_blocks,
        n_tiles=n_tiles,
        k_tiles=k_tiles,
        grid_cap=grid_cap,
        schedule_whole_tiles=False,
        moe_block_size=16,
        tile_n=64,
        trellis_pair_kind=None,
        lock_capacity=lock_capacity,
        c_tmp_elements=c_tmp_elements,
    )
    assert trellis256_dense_streamk_grid_x(**kwargs) == 188
    # Insufficient lock capacity or scratch preserves the historical grid.
    base = min(grid_cap, route_blocks * n_tiles)
    assert (
        trellis256_dense_streamk_grid_x(
            **{**kwargs, "lock_capacity": route_blocks * n_tiles - 1}
        )
        == base
    )
    assert (
        trellis256_dense_streamk_grid_x(
            **{
                **kwargs,
                "c_tmp_elements": route_blocks
                * n_tiles
                * 16
                * 64
                - 1,
            }
        )
        == base
    )
    assert (
        trellis256_dense_streamk_grid_x(
            **{**kwargs, "c_tmp_elements": 1}
        )
        == base
    )
    # Pair layouts, whole-tile schedules and M8 never expand.
    for override in (
        {"trellis_pair_kind": "P24"},
        {"schedule_whole_tiles": True},
        {"moe_block_size": 8},
    ):
        assert trellis256_dense_streamk_grid_x(**{**kwargs, **override}) == base
    # Grid is capped by total K work units; excess CTAs are never launched.
    assert (
        trellis256_dense_streamk_grid_x(
            **{**kwargs, "grid_cap": 10000, "lock_capacity": 10000}
        )
        == route_blocks * n_tiles * k_tiles
    )
    # k_tiles == 1 leaves each tile whole on its own CTA (no split-K).
    assert (
        trellis256_dense_streamk_grid_x(**{**kwargs, "k_tiles": 1})
        == min(grid_cap, route_blocks * n_tiles)
    )
    # Route-block > 1 sizing: M=64 with block_rows=16 has 4 route blocks.
    q = _query(max_rows=64, out_features=4352)
    config = TrellisConfig(backend="cutedsl", block_rows=16, tile_k=128, tile_n=64)
    sms = SM120_188.sm_count
    lock_capacity = w4a16_workspace_elements(
        sms, max_blocks_per_sm=4, min_elements=4352 // 16
    )
    c_tmp_elements = _c_tmp_elements(q, config, sms)
    route_blocks = 4
    n_tiles = 4352 // 64
    global_mn_tiles = route_blocks * n_tiles
    assert c_tmp_elements == global_mn_tiles * 16 * 64
    assert lock_capacity >= global_mn_tiles
    grid_x = trellis256_dense_streamk_grid_x(
        route_blocks=route_blocks,
        n_tiles=n_tiles,
        k_tiles=5120 // 128,
        grid_cap=sms * 2,
        schedule_whole_tiles=False,
        moe_block_size=16,
        tile_n=64,
        trellis_pair_kind=None,
        lock_capacity=lock_capacity,
        c_tmp_elements=c_tmp_elements,
    )
    assert grid_x == min(sms * 2, lock_capacity, global_mn_tiles * (5120 // 128))
    assert grid_x > global_mn_tiles


@pytest.mark.parametrize("bits", (4, 5, 6))
def test_sm120_midrow_underfill_candidate_covers_every_m_and_quokka_shape(bits):
    sms = SM120_188.sm_count
    selected_shapes = 0
    for max_rows in range(65, 257):
        route_blocks = (max_rows + 63) // 64
        assert route_blocks in (2, 3, 4)
        for in_features, out_features in _QUOKKA_SHAPE_DIMS:
            q = _query(
                max_rows=max_rows,
                in_features=in_features,
                out_features=out_features,
                bits=bits,
            )
            config = TUNING.default_config(q, SM120_188)
            TUNING.validate_config(q, config, SM120_188)
            geometry = (config.block_rows, config.tile_k, config.tile_n)
            streamk = _sm120_streamk_schedule(q, config, (12, 0), sms)
            assert streamk == _sm120_streamk_schedule(q, config, (12, 0))
            if geometry[0] == 64 and geometry[1] == 128 and geometry[2] in (64, 128):
                selected_shapes += 1
                assert streamk
                tile_n = geometry[2]
                n_tiles = out_features // tile_n
                k_tiles = in_features // 128
                global_mn_tiles = route_blocks * n_tiles
                assert global_mn_tiles < sms
                required_scratch = global_mn_tiles * config.block_rows * tile_n
                c_tmp_elements = _c_tmp_elements(q, config, sms)
                assert c_tmp_elements >= required_scratch
                assert c_tmp_elements == min(
                    out_features * route_blocks * config.block_rows,
                    sms * 4 * config.block_rows * 256,
                )
                lock_capacity = w4a16_workspace_elements(
                    sms,
                    max_blocks_per_sm=4,
                    min_elements=out_features // 16,
                )
                assert lock_capacity >= sms * 4 + 2
                assert lock_capacity > global_mn_tiles
                grid_x = trellis256_dense_streamk_grid_x(
                    route_blocks=route_blocks,
                    n_tiles=n_tiles,
                    k_tiles=k_tiles,
                    grid_cap=sms,
                    schedule_whole_tiles=False,
                    moe_block_size=config.block_rows,
                    tile_n=tile_n,
                    trellis_pair_kind=None,
                    lock_capacity=lock_capacity,
                    c_tmp_elements=c_tmp_elements,
                )
                assert lock_capacity >= grid_x > global_mn_tiles
                assert grid_x == min(
                    sms, lock_capacity, max(global_mn_tiles * k_tiles, 1)
                )
            else:
                assert not streamk
    assert selected_shapes > 0


@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "expected"),
    [
        (65, 5120, 1536, (64, 128, 64)),
        (96, 5120, 1536, (64, 128, 64)),
        (128, 17408, 5120, (64, 128, 64)),
        (128, 5120, 4352, (64, 128, 64)),
        (128, 6144, 1280, (64, 128, 64)),
        (128, 5120, 1536, (64, 128, 64)),
        (192, 5120, 1536, (64, 128, 64)),
        (256, 6144, 1280, (64, 128, 64)),
        (256, 5120, 1536, (64, 128, 64)),
        # Non-underfilled mid-row shapes keep the historical whole-tile config.
        (128, 5120, 17408, (64, 64, 256)),
        (256, 5120, 4352, (64, 64, 256)),
        # M > 256 stays on the generic prefill geometry.
        (257, 5120, 1536, (64, 64, 256)),
        (512, 17408, 5120, (64, 64, 256)),
    ],
)
def test_sm120_midrow_underfill_selection_and_prefill_preservation(
    max_rows, in_features, out_features, expected
):
    q = _query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=4,
    )
    config = TUNING.default_config(q, SM120_188)
    assert (config.block_rows, config.tile_k, config.tile_n) == expected
    TUNING.validate_config(q, config, SM120_188)
    streamk = _sm120_streamk_schedule(q, config, (12, 0))
    if 64 < max_rows <= 256 and expected[1] == 128:
        assert streamk
    else:
        assert not streamk


def test_sm120_midrow_streamk_capacity_fallbacks_and_schedule_guards():
    sms = SM120_188.sm_count
    q = _query(
        max_rows=128,
        in_features=17408,
        out_features=5120,
        bits=4,
    )
    config = TrellisConfig(
        backend="cutedsl", block_rows=64, tile_k=128, tile_n=64
    )
    assert _sm120_underfill_streamk_default(q, SM120_188) == config
    route_blocks = 2
    n_tiles = 5120 // 64
    k_tiles = 17408 // 128
    global_mn_tiles = route_blocks * n_tiles
    lock_capacity = w4a16_workspace_elements(
        sms, max_blocks_per_sm=4, min_elements=5120 // 16
    )
    c_tmp_elements = _c_tmp_elements(q, config, sms)
    kwargs = dict(
        route_blocks=route_blocks,
        n_tiles=n_tiles,
        k_tiles=k_tiles,
        grid_cap=sms,
        schedule_whole_tiles=False,
        moe_block_size=64,
        tile_n=64,
        trellis_pair_kind=None,
        lock_capacity=lock_capacity,
        c_tmp_elements=c_tmp_elements,
    )
    assert trellis256_dense_streamk_grid_x(**kwargs) == sms
    assert (
        trellis256_dense_streamk_grid_x(
            **{**kwargs, "lock_capacity": global_mn_tiles - 1}
        )
        == global_mn_tiles
    )
    assert (
        trellis256_dense_streamk_grid_x(
            **{
                **kwargs,
                "c_tmp_elements": global_mn_tiles * 64 * 64 - 1,
            }
        )
        == global_mn_tiles
    )
    for override in (
        {"trellis_pair_kind": "P24"},
        {"schedule_whole_tiles": True},
        {"moe_block_size": 8},
        {"global_mn_guard": True},
    ):
        if override.pop("global_mn_guard", False):
            # A candidate whose whole-tile grid does not underfill never
            # expands, and its schedule stays whole-tile.
            q_full = _query(
                max_rows=128,
                in_features=5120,
                out_features=17408,
                bits=4,
            )
            assert not _sm120_streamk_schedule(q_full, config, (12, 0), sms)
        else:
            assert (
                trellis256_dense_streamk_grid_x(**{**kwargs, **override})
                == global_mn_tiles
            )
    # M8 and non-SM120 schedules stay whole-tile.
    m8 = TrellisConfig(backend="cutedsl", block_rows=8, tile_k=128, tile_n=64)
    assert not _sm120_streamk_schedule(q, m8, (12, 0), sms)
    assert not _sm120_streamk_schedule(q, config, (12, 1), sms)
    assert not _sm120_streamk_schedule(q, config, (10, 3), sms)
    # Pair layouts and M > 256 never use the mid-row candidate.
    pair = _query(
        max_rows=128,
        in_features=5120,
        out_features=256,
        bits=3,
        weight_layout="p24_n",
        pair_kind="P24",
        rate_axis="n",
    )
    assert _sm120_underfill_streamk_default(pair, SM120_188) is None
    assert _sm120_underfill_streamk_default(pair, SM121_48) is None
    prefill = _query(
        max_rows=257,
        in_features=17408,
        out_features=5120,
        bits=4,
    )
    assert _sm120_underfill_streamk_default(prefill, SM120_188) is None
    assert not _sm120_streamk_schedule(prefill, config, (12, 0), sms)


@pytest.mark.parametrize(
    ("max_rows", "in_features", "out_features", "expected"),
    [
        (65, 17408, 5120, (64, 64, 256)),
        (96, 17408, 5120, (64, 64, 256)),
        (128, 17408, 5120, (64, 64, 256)),
        (192, 17408, 5120, (48, 64, 128)),
        (256, 17408, 5120, (64, 64, 256)),
        (128, 5120, 1536, (64, 128, 64)),
        (128, 5120, 1280, (64, 128, 64)),
        (256, 5120, 1280, (64, 64, 128)),
        (192, 5120, 1536, (48, 128, 128)),
        (65, 5120, 12288, (48, 64, 256)),
        (128, 5120, 12288, (64, 64, 256)),
        (256, 5120, 12288, (64, 64, 256)),
    ],
)
def test_sm121_midrow_snapshots_unchanged(
    max_rows, in_features, out_features, expected
):
    q = _query(
        max_rows=max_rows,
        in_features=in_features,
        out_features=out_features,
        bits=4,
    )
    assert _sm120_underfill_streamk_default(q, SM121_48) is None
    default = TUNING.default_config(q, SM121_48)
    assert (default.block_rows, default.tile_k, default.tile_n) == expected
    sm121_default = _sm121_wave_filling_default(q, SM121_48)
    if sm121_default is not None:
        assert default == sm121_default
    TUNING.validate_config(q, default, SM121_48)


def test_sm120_default_is_not_selected_for_other_architectures_or_bad_sm_count():
    q = _query(max_rows=8, out_features=1536, bits=4)
    devices = [SM121_48, SM103_148]
    devices.extend(
        SimpleNamespace(compute_capability=(12, 0), sm_count=bad)
        for bad in (None, 0, -1, True)
    )
    for device in devices:
        assert _sm120_decode_default(q, device) is None
    assert _sm120_decode_default(q, SimpleNamespace(compute_capability=(12, 0))) is None


def _sm120_cuda_available() -> bool:
    if not torch.cuda.is_available():
        return False
    return torch.cuda.get_device_capability() == (12, 0)


@pytest.mark.skipif(
    not _sm120_cuda_available(), reason="requires an SM120 GPU for Stream-K path"
)
@pytest.mark.parametrize("compute_dtype", (torch.float16, torch.bfloat16))
@pytest.mark.parametrize("bits", (4, 5, 6))
@pytest.mark.parametrize("in_features", (5120, 17408))
@pytest.mark.parametrize("out_features", (256, 1536, 4352))
def test_trellis_sm120_streamk_parity_and_repeated_graph_replay(
    bits, in_features, out_features, compute_dtype
):
    pytest.importorskip("cutlass")
    pytest.importorskip("triton")
    from b12x.gemm import trellis_linear
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda", torch.cuda.current_device())
    torch.manual_seed(0x5120 + bits * 1000 + out_features)
    generator = torch.Generator(device="cpu").manual_seed(0x5120 + bits)
    trellis = torch.randint(
        -32768,
        32767,
        (in_features // 16, out_features // 16, 16 * bits),
        generator=generator,
        dtype=torch.int16,
    ).to(device)
    suh = torch.ones(in_features, dtype=torch.float16, device=device)
    svh = torch.ones(out_features, dtype=torch.float16, device=device)
    weight = trellis_linear.prepare_weight(
        trellis,
        suh,
        svh,
        codebook="mul1",
        params_dtype=compute_dtype,
    )
    workspace = weight.workspace
    assert not torch.any(workspace)
    reference_config = TrellisConfig(
        backend="cutedsl",
        block_rows=64,
        tile_k=64,
        tile_n=256 if out_features % 256 == 0 else 128,
    )

    batch_sizes = (1, 3, 8, 16, 64, 128, 256)
    cases = {}
    requests = []
    for m in batch_sizes:
        x = (torch.randn((m, in_features), device=device) * 0.05).to(compute_dtype)
        ref_m = m if m > 64 else 65
        if ref_m == m:
            x_ref = x
        else:
            x_ref = torch.zeros(
                (ref_m, in_features), dtype=compute_dtype, device=device
            )
            x_ref[:m].copy_(x)
        native_output = torch.empty(
            (m, out_features), dtype=compute_dtype, device=device
        )
        native_gemm = torch.empty(
            (m, out_features), dtype=compute_dtype, device=device
        )
        native_rot = torch.empty(
            (m, in_features), dtype=compute_dtype, device=device
        )
        ref_output = torch.empty(
            (ref_m, out_features), dtype=compute_dtype, device=device
        )
        ref_gemm = torch.empty(
            (ref_m, out_features), dtype=compute_dtype, device=device
        )
        ref_rot = torch.empty(
            (ref_m, in_features), dtype=compute_dtype, device=device
        )

        def make_plan(name, rows, x_in, kwargs, override=None):
            def _prepare_call(state, _x=x_in, _kw=kwargs):
                return PreparedCall(run=lambda: state.run(_x, **_kw))

            query = trellis_linear.query_from_weight(
                weight,
                max_rows=rows,
                input_dtype=compute_dtype,
                output_mode="provided",
                c_tmp_mode="internal",
                gemm_output_provided=True,
                rotated_compute_provided=True,
            )
            declaration = trellis_linear.plan(
                query, weight=weight, hadamard_128=None, override=override
            )
            request = declaration.request(
                name=f"{name}_m{m}_r{rows}",
                prepare_call=_prepare_call,
            )
            return declaration, request, query

        native_kwargs = {
            "output": native_output,
            "gemm_output": native_gemm,
            "rotated_compute": native_rot,
        }
        ref_kwargs = {
            "output": ref_output,
            "gemm_output": ref_gemm,
            "rotated_compute": ref_rot,
        }
        native_plan, native_req, native_query = make_plan(
            "native", m, x, native_kwargs
        )
        ref_plan, ref_req, _ = make_plan(
            "ref",
            ref_m,
            x_ref,
            ref_kwargs,
            override=reference_config,
        )
        requests.extend((native_req, ref_req))
        cases[m] = (
            x,
            x_ref,
            native_plan,
            native_kwargs,
            ref_plan,
            ref_kwargs,
            native_query,
        )

    tolerance = 2e-3 if compute_dtype == torch.float16 else 1e-2
    with PreparationSession(
        device=device, autotune=False, compile_workers=1
    ) as session:
        session.prepare(tuple(requests))
        for m in batch_sizes:
            (
                x,
                x_ref,
                native_plan,
                native_kwargs,
                ref_plan,
                ref_kwargs,
                native_query,
            ) = cases[m]
            state = native_plan.prepared.state
            ref_state = ref_plan.prepared.state
            assert ref_state.launch.kernel.schedule_whole_tiles is True
            selected = native_plan.selection.config
            streamk = not state.launch.kernel.schedule_whole_tiles
            if m <= 64:
                assert streamk
                expected_rows = next(
                    rows for rows in (16, 32, 48, 64) if m <= rows
                )
                assert (
                    selected.block_rows,
                    selected.tile_k,
                    selected.tile_n,
                ) == (expected_rows, 128, 64)
            elif out_features in (256, 1536) or (m <= 192 and out_features == 4352):
                assert streamk
                assert (selected.block_rows, selected.tile_k) == (64, 128)
                assert selected.tile_n in (64, 128)
            else:
                assert not streamk
            if streamk:
                assert int(state.launch.kernel.moe_block_size) >= 16
                route_blocks = (
                    m + selected.block_rows - 1
                ) // selected.block_rows
                n_tiles = out_features // selected.tile_n
                k_tiles = (in_features + selected.tile_k - 1) // selected.tile_k
                global_mn_tiles = route_blocks * n_tiles
                expected_grid = trellis256_dense_streamk_grid_x(
                    route_blocks=route_blocks,
                    n_tiles=n_tiles,
                    k_tiles=k_tiles,
                    grid_cap=state.grid_cap,
                    schedule_whole_tiles=False,
                    moe_block_size=int(state.launch.kernel.moe_block_size),
                    tile_n=int(state.launch.kernel.tile_n),
                    trellis_pair_kind=None,
                    lock_capacity=int(workspace.numel()),
                    c_tmp_elements=int(state.launch.c_tmp.numel()),
                )
                assert expected_grid > global_mn_tiles
                assert int(workspace.numel()) >= expected_grid
                assert int(state.launch.c_tmp.numel()) >= (
                    global_mn_tiles * selected.block_rows * selected.tile_n
                )

            native_out = trellis_linear.run(x, plan=native_plan, **native_kwargs)
            ref_out = trellis_linear.run(x_ref, plan=ref_plan, **ref_kwargs)
            torch.cuda.synchronize(device)
            assert not torch.any(workspace)
            assert torch.isfinite(native_out).all()
            assert torch.isfinite(ref_out[:m]).all()
            rel_l2 = (
                (native_out.float() - ref_out[:m].float()).norm()
                / ref_out[:m].float().norm().clamp_min(1e-12)
            )
            assert float(rel_l2) <= tolerance
            eager = native_out.clone()

            graph = torch.cuda.CUDAGraph()
            try:
                with session.capture(), torch.cuda.graph(graph):
                    trellis_linear.run(x, plan=native_plan, **native_kwargs)
                for _ in range(10):
                    native_kwargs["output"].fill_(float("nan"))
                    workspace.zero_()
                    graph.replay()
                    torch.cuda.synchronize(device)
                    assert torch.isfinite(native_kwargs["output"]).all()
                    assert torch.equal(native_kwargs["output"], eager)
                    assert not torch.any(workspace)
            finally:
                graph.reset()
