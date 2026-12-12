"""Independent PMUL1X-F16 ring, projection and replay checks on synthetic data."""

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels.exlr8_pmul1x import (
    pmul1x_moe_out,
    pmul1x_workspace,
    prepare_pmul1x,
    unpack_pmul1x_tiles,
)


def _ada():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        pytest.skip("SM89 required")
    return torch.device("cuda:0")


def _tiles(raw, bits):
    """Use a bit stream and unsigned byte sums, independent of the device intrinsics."""
    words = raw.reshape(-1, bits * 4, 4)[:, :, ::-1].copy()
    stream = np.unpackbits(words, axis=2).reshape(-1, bits * 128)
    states = np.zeros((len(stream), 128), dtype=np.uint32)
    for offset in range(20):
        states = (states << 1) + stream[
            :, (np.arange(1, 129) * bits - 20 + offset) % (bits * 128)
        ]
    a = (
        (states * np.uint32(0x13755EC1))
        .view(np.uint8)
        .reshape(-1, 128, 4)
        .astype(np.int32)
    )
    b = (
        (states * np.uint32(0xF8D9B559))
        .view(np.uint8)
        .reshape(-1, 128, 4)
        .astype(np.int32)
    )
    pairs = (
        np.stack(
            (
                a[:, :, :2].sum(2) + b[:, :, 2:].sum(2),
                a[:, :, 2:].sum(2) + b[:, :, :2].sum(2),
            ),
            axis=2,
        )
        - 510
    )
    # [lane group, lane in group, row half, column half, pair member].
    return torch.tensor(
        pairs.reshape(-1, 8, 4, 2, 2, 2)
        .transpose(0, 3, 1, 4, 2, 5)
        .reshape(-1, 16, 16),
        dtype=torch.float32,
    )


def _hadamard():
    mat = torch.ones((1, 1))
    for _ in range(7):
        mat = torch.kron(mat, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    return mat * (128**-0.5)


def _matrices(raw, bits, e, ob, kb):
    tiles = _tiles(raw, bits).reshape(e, ob, kb, 8, 8, 16, 16)
    return tiles.permute(0, 1, 4, 5, 2, 3, 6).reshape(e, ob * 128, kb * 128)


def _reference(x, codes, outer, inner, signs, ids, weights):
    e, b = outer.shape[1:]
    u = inner.shape[2] // 128
    shared = ids is None
    bits = 4 if shared else 3
    h = _hadamard()
    scale = 1774 / 262144

    def wht(t):
        return (t.reshape(-1, 128) @ h).reshape(t.shape)

    def mat(i):
        return _matrices(
            codes[i].numpy(), bits, e, b if i == 2 else u, u if i == 2 else b
        )

    z = wht(x.float() * signs[0])

    def project(i):
        scaled = z[None] * outer[i].float().repeat_interleave(128, dim=1)[:, None]
        result = torch.bmm(scaled.half().float(), mat(i).transpose(1, 2)) * scale
        return wht(result) * inner[i, :, None].float()

    g, y = project(0), project(1)
    a = (
        4
        * (g / 4).tanh()
        * g.sigmoid()
        * 25
        * (y / 25).tanh()
        * inner[2, :, None].float()
    )
    out = wht(torch.bmm(wht(a).half().float(), mat(2).transpose(1, 2)) * scale)
    out *= outer[2].float().repeat_interleave(128, dim=1)[:, None] * signs[1]
    if shared:
        return out[0]
    mask = (ids >= 0) & (ids < e)
    picked = out[ids.clamp(0, e - 1).long(), torch.arange(len(x))[:, None]]
    return (picked * (weights * mask)[:, :, None]).sum(1)


@pytest.mark.parametrize("bits", [3, 4])
def test_ring(bits):
    device = _ada()
    rng = np.random.default_rng(120)
    tiles = rng.integers(0, 256, (1026, 16 * bits), dtype=np.uint8)
    tiles[0] = 0
    tiles[1] = 255
    got = unpack_pmul1x_tiles(torch.from_numpy(tiles).to(device), bits)
    torch.testing.assert_close(got.float().cpu(), _tiles(tiles, bits), atol=0, rtol=0)


@pytest.mark.parametrize(
    "tokens,e,b,u,shared",
    [
        (1, 17, 2, 3, False),
        (8, 23, 1, 1, False),
        (19, 5, 2, 3, False),
        (67, 7, 2, 1, False),
        (1501, 3, 23, 1, False),  # eleven pairs of blocks and a one-block tail
        (1, 1, 4, 3, True),
        (17, 1, 3, 4, True),
        (3, 7, 9, 2, False),
        (5, 3, 11, 1, False),
        (1, 1, 56, 6, True),
        (33, 1, 28, 2, True),
    ],
)
def test_ffn_replay(tokens, e, b, u, shared):
    dev = _ada()
    prepare_pmul1x(dev)
    torch.manual_seed(79)
    torch.set_num_threads(2)
    bits = 4 if shared else 3
    x = torch.randn(tokens, b * 128, dtype=torch.bfloat16)
    codes = torch.randint(256, (3, e, u * b * bits * 1024), dtype=torch.uint8)
    outer = (torch.rand(3, e, b) * 0.05 + 0.025).half()
    inner = (torch.rand(3, e, u * 128) + 0.5).half()
    signs = torch.randint(0, 2, (2, b * 128), dtype=torch.int8) * 2 - 1
    ids = None if shared else torch.randint(-1, e + 1, (tokens, 16), dtype=torch.int32)
    w = None if shared else torch.rand(tokens, 16).softmax(dim=1)
    args = [x, codes, outer, inner, signs, ids, w]
    cuda_args = [a.to(dev) if a is not None else None for a in args]
    out = torch.empty_like(x, device=dev)
    _, _, specs = pmul1x_workspace(tokens, e, b, u, shared=shared)
    scratch = [torch.empty(shape, device=dev, dtype=dtype) for shape, dtype in specs]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        pmul1x_moe_out(*cuda_args, out, scratch)
    for step in range(2):
        if step:
            x.mul_(-0.75)
            cuda_args[0].copy_(x)
            if not shared:
                ids[0].fill_(-1)
                ids[1:].fill_(e - 1)
                cuda_args[5].copy_(ids)
        graph.replay()
        ref = _reference(*args)
        observed = out.cpu().float()
        diff = (observed - ref).norm() / ref.norm().clamp(min=1e-6)
        assert diff < 0.003, diff
        if step and not shared:
            assert observed[0].count_nonzero() == 0
        graph.replay()
        torch.testing.assert_close(observed, out.cpu().float(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows,window",
    [
        (64, 28),
        (128, 16),
        (192, 10),
        (256, 8),
        (512, 4),
        (513, 7),
        (1024, 4),
        (1025, 3),
        (2048, 2),
        (4096, 1),
        (8192, 1),
        (16384, 1),
    ],
)
def test_full_width_projection_bounds_fp32_partials(rows, window):
    _, _, specs = pmul1x_workspace(rows, 896, 28, 3)
    (groups, columns), dtype = specs[-1]
    assert dtype == torch.float32 and columns == 128
    assert groups == rows * 16 * window
    block_bytes = rows * 16 * 128 * 4
    assert groups * columns * 4 <= max(32 << 20, block_bytes)
