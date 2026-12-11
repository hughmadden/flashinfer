"""Geometry and capacity constraints of the staged SM89 two-socket channel."""

import pytest

from b12x.comm.pcie._socket_pairs import check_call, geometry


@pytest.mark.parametrize("rows", [1, 2, 8, 16, 32, 64, 128, 256, 512, 1024, 2048])
@pytest.mark.parametrize("width", [3584, 7168])
def test_quarter_stripes_cover_once(rows, width):
    packs = rows * width // 8
    blocks, threads = geometry(packs)
    assert 1 <= blocks <= 32
    assert threads in (128, 256, 512, 1024)
    lanes = blocks * threads
    whole, remainder = divmod(packs // 4, lanes)
    assert (
        sum(
            len(range(i, packs // 4, lanes)) == whole + (i < remainder)
            for i in range(lanes)
        )
        == lanes
    )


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
