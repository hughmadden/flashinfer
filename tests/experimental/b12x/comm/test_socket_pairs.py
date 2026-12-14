"""Geometry and capacity constraints of the staged SM89 two-socket channel."""

import pytest

from b12x.comm.pcie._socket_pairs import (
    FLAT_MAX_PACKS,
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
    assert partners == (
        8 if not padding and FLAT_MIN_PACKS <= packs < FLAT_MAX_PACKS else 4
    )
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
        (FLAT_MIN_PACKS - 8, False, (16, 512)),
        (FLAT_MIN_PACKS - 4, False, (16, 512)),
        (FLAT_MIN_PACKS, True, (4, 256)),
        (FLAT_MIN_PACKS + 4, False, (16, 512)),
        (28672, False, (16, 512)),
        (28676, False, (16, 512)),
        (65532, False, (16, 512)),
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
        (524288, False, (16, 1024)),
        (524296, False, (16, 1024)),
        (917504, False, (16, 1024)),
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
        (FLAT_MIN_PACKS + 4, (FLAT_MIN_PACKS + 4) * 16, (16, 512)),
        (86016, 86016 * 16, (8, 512)),
        (458752, 458752 * 16, (16, 512)),
        (917504, 917504 * 16, (16, 1024)),
    ],
)
def test_check_call_accepts_flat_and_paired_payloads(packs, capacity, expected_shape):
    call = dict(size_packs=packs, stage_input=True, dtype="bfloat16")
    assert check_call(call, 8, capacity) == expected_shape


def test_socket_pairs_uses_fast_cross_socket_bijection_and_bounds_flat():
    from pathlib import Path
    import re
    import b12x.comm.pcie._socket_pairs as sp

    # Verify FLAT_MAX_PACKS threshold & C++ header parity.
    assert sp.FLAT_MAX_PACKS == 524288
    assert sp.uses_flat(sp.FLAT_MIN_PACKS)
    assert sp.uses_flat(458752)
    assert not sp.uses_flat(917504)
    assert not sp.uses_flat(sp.FLAT_MAX_PACKS)

    # Verify the 2-CTA cliff (stripe in (4096, 16384]) is fixed without altering decode geometry.
    assert sp.geometry(448) == (1, 128)
    assert sp.geometry(896) == (1, 256)
    assert sp.geometry(14336) == (4, 256)
    blocks, threads = sp.geometry(48000)
    assert blocks >= 16 and blocks * threads >= 8192

    # Verify C++ constants & fast cross-socket twin permutation in _socket_pairs.cu.
    cu_src = Path(sp.__file__).with_suffix(".cu").read_text()
    min_match = re.search(r"kFlatMinPacks\s*=\s*(\d+)", cu_src)
    max_match = re.search(r"kFlatMaxPacks\s*=\s*(\d+)", cu_src)
    assert min_match is not None and int(min_match.group(1)) == sp.FLAT_MIN_PACKS
    assert max_match is not None and int(max_match.group(1)) == sp.FLAT_MAX_PACKS
    assert sp.SIGNAL_OFFSET_BYTES == 150_528
    assert sp.SIGNAL_WORD_OFFSET == 150_528 // 4
    sig_match = re.search(r"kSignalWordOffset\s*=\s*(\d+)\s*/\s*sizeof\(Word\)", cu_src)
    assert sig_match is not None and int(sig_match.group(1)) == sp.SIGNAL_OFFSET_BYTES
    assert "long long payload_offset" in cu_src
    assert "0x02315647u" in cu_src and "twin_of" in cu_src
    assert "(rank ^ 4)" not in cu_src

    # Verify is_eligible accepts 4-pack-aligned BF16 and cleanly rejects 1x8 (1-pack) signals.
    assert sp.is_eligible({"stage_input": True, "dtype": "bfloat16", "size_packs": 4}, 8, 1024)
    assert not sp.is_eligible({"stage_input": True, "dtype": "bfloat16", "size_packs": 1}, 8, 1024)


def test_paired_bijection_preserves_fp32_tree_and_avoids_slow_links():
    import torch

    twin_of = (7, 4, 6, 5, 1, 3, 2, 0)
    owner_of = tuple(r if r < 4 else twin_of[r] for r in range(8))
    gpu20_slow = {(5, 0), (5, 1), (5, 2), (6, 0), (6, 1), (7, 1), (7, 2), (7, 3)}
    gpu19_slow = {(5, 1)}

    for r in range(8):
        t = twin_of[r]
        assert twin_of[t] == r
        assert (r < 4) != (t < 4)
        assert (r, t) not in gpu20_slow
        assert (r, t) not in gpu19_slow
        assert owner_of[r] == owner_of[t]

    # Exact float32 tree equivalence across all 8 ranks on adversarial BF16 inputs.
    g = torch.Generator().manual_seed(42)
    inputs = [torch.randn(16, dtype=torch.bfloat16, generator=g) for _ in range(8)]
    ref = ((inputs[0].float() + inputs[1].float()) + (inputs[2].float() + inputs[3].float())) + (
        (inputs[4].float() + inputs[5].float()) + (inputs[6].float() + inputs[7].float())
    )
    ref_bf16 = ref.to(torch.bfloat16)

    # Simulate _socket_pairs.cu paired exchange.
    width = 4  # 16 elements = 4 quarters of 4 elements each
    stage0 = [[None] * 3 for _ in range(8)]
    for r in range(8):
        for p in range(3):
            other = r ^ (p + 1)
            q = owner_of[other]
            stage0[other][p] = inputs[r][q * width : (q + 1) * width]

    partial_fp32 = {}
    for r in range(8):
        q = owner_of[r]
        own = inputs[r][q * width : (q + 1) * width].float()
        t0, t1, t2 = (s.float() for s in stage0[r])
        partial_fp32[r] = (own + t0) + (t1 + t2)

    stage1 = [None] * 8
    for r in range(8):
        stage1[twin_of[r]] = partial_fp32[r]

    result_slots = [[None] * 3 for _ in range(8)]
    outputs = [torch.empty(16, dtype=torch.bfloat16) for _ in range(8)]
    for r in range(8):
        val = (partial_fp32[r] + stage1[r]).to(torch.bfloat16)
        outputs[r][owner_of[r] * width : (owner_of[r] + 1) * width] = val
        for p in range(3):
            result_slots[r ^ (p + 1)][p] = val

    for r in range(8):
        for p in range(3):
            q = owner_of[r ^ (p + 1)]
            outputs[r][q * width : (q + 1) * width] = result_slots[r][p]

    for r in range(8):
        assert torch.equal(outputs[r], ref_bf16)


def test_pyproject_packages_both_runtime_cuda_sources():
    import tomllib
    from pathlib import Path

    root = Path(__file__).resolve().parents[4]
    pyproject = tomllib.loads((root / "pyproject.toml").read_text())
    pkg_data = pyproject["tool"]["setuptools"]["package-data"]
    assert pkg_data.get("flashinfer.experimental.b12x.comm.pcie") == ["_socket_pairs.cu"]
    assert pkg_data.get("flashinfer.experimental.b12x.comm.peer_record_gather") == [
        "posted_kernels.cu"
    ]
    assert (root / "flashinfer/experimental/b12x/comm/pcie/_socket_pairs.cu").is_file()
    assert (
        root / "flashinfer/experimental/b12x/comm/peer_record_gather/posted_kernels.cu"
    ).is_file()
