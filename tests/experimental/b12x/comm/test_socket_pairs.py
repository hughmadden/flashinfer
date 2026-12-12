"""Geometry and capacity constraints of the staged SM89 two-socket channel."""

import pytest

from b12x.comm.pcie._socket_pairs import (
    FLAT_MIN_PACKS,
    check_call,
    geometry,
    uses_flat,
)


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 32, 64, 128, 192, 256, 512, 1024, 2048])
@pytest.mark.parametrize("width", [3584, 7168])
@pytest.mark.parametrize("padding", [0, 4])
def test_selected_stripes_cover_once(rows, width, padding):
    packs = rows * width // 8 + padding
    blocks, threads = geometry(packs)
    assert 1 <= blocks <= 32
    assert threads in (128, 256, 512, 1024)
    lanes = blocks * threads
    partners = 8 if uses_flat(packs) else 4
    assert partners == (8 if not padding and packs >= FLAT_MIN_PACKS else 4)
    stripe = packs // partners
    whole, remainder = divmod(stripe, lanes)
    assert all(
        len(range(i, stripe, lanes)) == whole + (i < remainder) for i in range(lanes)
    )


@pytest.mark.parametrize(
    ("packs", "expected_flat", "expected_shape"),
    [
        (448, False, (1, 128)),
        (896, False, (1, 256)),
        (1792, False, (2, 128)),
        (3584, False, (4, 256)),
        (7168, False, (4, 256)),
        (FLAT_MIN_PACKS - 8, False, (4, 256)),
        (FLAT_MIN_PACKS - 4, False, (4, 256)),
        (FLAT_MIN_PACKS, True, (4, 256)),
        (FLAT_MIN_PACKS + 4, False, (4, 256)),
        (28672, True, (4, 256)),
        (28676, False, (2, 1024)),
        (57344, True, (4, 256)),
        (65532, False, (2, 1024)),
        (65536, True, (4, 256)),
        (65540, False, (24, 512)),
        (65544, True, (8, 512)),
        (86016, True, (8, 512)),
        (86020, False, (24, 512)),
        (114688, True, (8, 512)),
        (229376, True, (8, 512)),
        (262144, True, (8, 512)),
        (262148, False, (16, 1024)),
        (262152, True, (16, 512)),
        (458752, True, (16, 512)),
        (524288, True, (16, 512)),
        (524296, True, (16, 1024)),
        (917504, True, (16, 1024)),
    ],
)
def test_eligibility_and_geometry_thresholds(packs, expected_flat, expected_shape):
    assert uses_flat(packs) is expected_flat
    assert geometry(packs) == expected_shape


@pytest.mark.parametrize(
    "change",
    [
        {"has_live_rows": True},
        {"stage_input": False},
        {"dtype": "float16"},
        {"size_packs": 5},
        {"size_packs": 12},
    ],
)
def test_dedicated_slab_contract(change):
    call = dict(size_packs=4, stage_input=True, dtype="bfloat16")
    assert check_call(call, 8, 128) == (1, 128)
    for world, cap in ((4, 128), (8, 80), (8, 16), (8, 0)):
        with pytest.raises(ValueError):
            check_call(call, world, cap)
    with pytest.raises(ValueError):
        check_call({**call, **change}, 8, 128)


@pytest.mark.parametrize(
    ("packs", "capacity", "expected_shape"),
    [
        (FLAT_MIN_PACKS, FLAT_MIN_PACKS * 16, (4, 256)),
        (FLAT_MIN_PACKS, (FLAT_MIN_PACKS + 4) * 16, (4, 256)),
        (FLAT_MIN_PACKS + 4, (FLAT_MIN_PACKS + 4) * 16, (4, 256)),
        (86016, 86016 * 16, (8, 512)),
        (458752, 458752 * 16, (16, 512)),
        (917504, 917504 * 16, (16, 1024)),
    ],
)
def test_check_call_accepts_flat_and_paired_payloads(packs, capacity, expected_shape):
    call = dict(size_packs=packs, stage_input=True, dtype="bfloat16")
    assert check_call(call, 8, capacity) == expected_shape
