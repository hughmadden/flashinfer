"""Independent PMUL1X-F16 ring, projection and replay checks on synthetic data."""

import ast
import math
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch

from b12x.moe._shared.kernels import exlr8_pmul1x
from b12x.moe._shared.kernels.exlr8_pmul1x import (
    plan_pmul1x_launches,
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
        (12, 16, 2, 3, False),       # pairs=192, rows=16
        (256, 17, 7, 3, False),      # rows=32, odd blocks=7 with B_OUT=2
        (2048, 4, 28, 3, False),     # rows=32, window=4, 7 passes of B_OUT=2
        (512, 1, 56, 6, True),       # shared prefill medium
        (2048, 1, 56, 6, True),      # shared K2 full T=2048
        (65, 1, 9, 3, True),         # shared odd blocks=9, partial tail row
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
        (128, 28),
        (192, 21),
        (256, 16),
        (512, 8),
        (513, 15),
        (1024, 8),
        (1025, 7),
        (2048, 4),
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
    assert groups * columns * 4 <= max(64 << 20, block_bytes)


def test_workspace_row_tiles_and_vram_budget():
    # Decode shapes stay on Rows=8 and small scratch (<= 4 MiB routed, <= 6 MiB shared split-K).
    for tokens in (1, 2, 4, 8, 16):
        rows, _, specs = pmul1x_workspace(tokens, 896, 28, 3, shared=False)
        assert rows == 8
        total = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs)
        assert total <= 4 << 20
        s_rows, _, s_specs = pmul1x_workspace(tokens, 1, 56, 6, shared=True)
        assert s_rows == (8 if tokens < 16 else 16)
        assert sum(math.prod(shape) * dtype.itemsize for shape, dtype in s_specs) <= 6 << 20

    # Medium routed batch transitions through Rows=16 to Rows=32 for prefill.
    assert pmul1x_workspace(512, 896, 28, 3, shared=False)[0] == 16
    assert pmul1x_workspace(1024, 896, 28, 3, shared=False)[0] == 32
    rows, ng, specs = pmul1x_workspace(2048, 896, 28, 3, shared=False)
    assert rows == 32
    assert ng == 1919
    total_bytes = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs)
    # 28 MiB prepared + 24 MiB intermediate + 64 MiB partial + 0.15 MiB groups/slots <= 128 MiB.
    assert total_bytes <= 128 << 20
    assert total_bytes <= 144 << 20

    # Routed T=4096 keeps the sum of all five scratch buffers within 144 MiB.
    rows_4k, _, specs_4k = pmul1x_workspace(4096, 896, 28, 3, shared=False)
    assert rows_4k == 32
    total_4k = sum(math.prod(shape) * dtype.itemsize for shape, dtype in specs_4k)
    assert total_4k <= 144 << 20

    # Shared K2 T=2048 switches to larger row tile while keeping slices=1.
    s_rows, s_ng, _ = pmul1x_workspace(2048, 1, 56, 6, shared=True)
    assert s_rows == 32
    assert s_ng == 64


def test_invalid_geometry_rejected():
    with pytest.raises(ValueError, match="invalid PMUL1X geometry"):
        pmul1x_workspace(0, 896, 28, 3)
    with pytest.raises(ValueError, match="invalid PMUL1X geometry"):
        pmul1x_workspace(16385, 896, 28, 3)
    with pytest.raises(ValueError, match="invalid PMUL1X geometry"):
        pmul1x_workspace(16, 1025, 28, 3)
    with pytest.raises(ValueError, match="K2 represents a single shared expert"):
        pmul1x_workspace(16, 2, 56, 6, shared=True)


def test_nvcc_cubin_zero_spills_and_entry_points(tmp_path):
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc required")
    cubin = tmp_path / "pmul1x.cubin"
    proc = subprocess.run(
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-arch=sm_89",
            "--cubin",
            "--ptxas-options=-v",
            str(exlr8_pmul1x._SOURCE),
            "-o",
            str(cubin),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    log = proc.stdout + proc.stderr
    assert cubin.exists() and cubin.stat().st_size > 0
    assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in log
    # Every compiled entry point must have zero stack frame and zero spills.
    for line in log.splitlines():
        if "bytes stack frame" in line:
            assert "0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads" in line
    for name in exlr8_pmul1x._NAMES:
        assert f"Compiling entry function '{name}'" in log
    # Ensure Rows=32 kernels and fused down2 kernels are included.
    for name in (
        "pmul_gate_3_32",
        "pmul_split_3_32",
        "pmul_down_3_32",
        "pmul_down2_3_16",
        "pmul_down2_3_32",
        "pmul_gate_4_32",
        "pmul_down2_4_32",
    ):
        assert name in exlr8_pmul1x._NAMES


def test_launch_plan_geometry_and_b_out_selection():
    # Decode routed T=1,8,16 stays on Rows=8 and BOut=1.
    p1 = plan_pmul1x_launches(1, 896, 28, 3, shared=False)
    assert p1.gate_kernel == "pmul_split_3_8"
    assert p1.slices == 8
    assert p1.window == 28
    assert len(p1.down_passes) == 1
    assert p1.down_passes[0].kernel == "pmul_down_3_8"
    assert p1.down_passes[0].grid_x == 28

    for t in (8, 16):
        pt = plan_pmul1x_launches(t, 896, 28, 3, shared=False)
        assert pt.rows == 8 and pt.slices == 1
        assert pt.gate_kernel == "pmul_gate_3_8"
        assert len(pt.down_passes) == 1
        assert pt.down_passes[0].kernel == "pmul_down_3_8"
        assert pt.down_passes[0].grid_x == 28

    # Small batches (T <= 16) with small expert counts keep rows <= 16 and BOut=1.
    for t, experts in ((8, 16), (16, 16), (16, 1)):
        ps = plan_pmul1x_launches(t, experts, 28, 3, shared=False)
        assert ps.rows <= 16
        assert ps.down_rows <= 16
        assert len(ps.down_passes) == 1
        assert ps.down_passes[0].kernel == f"pmul_down_3_{ps.down_rows}"
        assert ps.down_passes[0].grid_x == 28

    # Routed T=512 uses Rows=16 and fused down2.
    p512 = plan_pmul1x_launches(512, 896, 28, 3, shared=False)
    assert p512.rows == 16 and p512.gate_kernel == "pmul_gate_3_16"
    assert p512.window == 8 and len(p512.down_passes) == 4
    assert [dp.width for dp in p512.down_passes] == [8, 8, 8, 4]
    assert all(dp.kernel == "pmul_down2_3_16" for dp in p512.down_passes)
    assert [dp.grid_x for dp in p512.down_passes] == [4, 4, 4, 2]

    # Routed T=2048 uses Rows=32, 7 equal passes of width=4, fused down2.
    p2048 = plan_pmul1x_launches(2048, 896, 28, 3, shared=False)
    assert p2048.rows == 32 and p2048.ng == 1919 and p2048.slices == 1
    assert p2048.gate_kernel == "pmul_gate_3_32"
    assert p2048.window == 4 and len(p2048.down_passes) == 7
    assert [dp.first for dp in p2048.down_passes] == [0, 4, 8, 12, 16, 20, 24]
    assert all(dp.width == 4 and dp.kernel == "pmul_down2_3_32" and dp.grid_x == 2 for dp in p2048.down_passes)

    # Shared K2: decode T=1,8 unchanged; T=16,64 stay BOut=1; T=512..2048 use down_rows=32 + down2.
    s8 = plan_pmul1x_launches(8, 1, 56, 6, shared=True)
    assert s8.gate_kernel == "pmul_split_4_8" and s8.down_passes[0].kernel == "pmul_down_4_8"
    s16 = plan_pmul1x_launches(16, 1, 56, 6, shared=True)
    assert s16.gate_kernel == "pmul_split_4_16" and s16.down_passes[0].kernel == "pmul_down_4_16"
    s512 = plan_pmul1x_launches(512, 1, 56, 6, shared=True)
    assert s512.rows == 16 and s512.ng == 32 and s512.down_rows == 32 and s512.down_ng == 16
    assert s512.down_passes[0].kernel == "pmul_down2_4_32" and s512.down_passes[0].grid_x == 28
    s2048 = plan_pmul1x_launches(2048, 1, 56, 6, shared=True)
    assert s2048.rows == 32 and s2048.ng == 64 and s2048.slices == 1
    assert s2048.gate_kernel == "pmul_gate_4_32"
    assert s2048.down_rows == 32 and s2048.down_ng == 64
    assert len(s2048.down_passes) == 1
    assert s2048.down_passes[0].kernel == "pmul_down2_4_32"
    assert s2048.down_passes[0].grid_x == 28

    # Odd width and single-block tail handling with BOut=2.
    p_odd = plan_pmul1x_launches(256, 17, 7, 3, shared=False)
    assert p_odd.rows == 32
    assert p_odd.down_passes[0].kernel == "pmul_down2_3_32"
    assert p_odd.down_passes[0].width == 7
    assert p_odd.down_passes[0].grid_x == 4  # ceil(7/2) = 4, last CTA has has_b1=False

    # Single-block width=1 falls back to BOut=1.
    p_single = plan_pmul1x_launches(16384, 896, 28, 3, shared=False)
    assert p_single.window == 1
    assert all(dp.kernel == "pmul_down_3_32" and dp.grid_x == 1 for dp in p_single.down_passes)


def test_kernel_arg_signatures_match_cu():
    cu_src = exlr8_pmul1x._SOURCE.read_text()
    py_src = exlr8_pmul1x._SOURCE.with_suffix(".py").read_text()
    tree = ast.parse(py_src)

    # Extract parameter counts of concrete kernels and instantiated macros in .cu.
    cu_arities = {}
    for m in re.finditer(
        r'extern "C" __global__[^\n]*\s+void\s+(pmul_[a-z0-9_]+)\s*\(([^)]*)\)',
        cu_src,
    ):
        cu_arities[m.group(1)] = len([a for a in m.group(2).split(",") if a.strip()])
    for m in re.finditer(r"INSTANTIATE_GATE\((\d+),\s*(\d+),", cu_src):
        b, r = m.group(1), m.group(2)
        cu_arities[f"pmul_gate_{b}_{r}"] = 11
        cu_arities[f"pmul_split_{b}_{r}"] = 13
    for m in re.finditer(r"INSTANTIATE_DOWN\((\d+),\s*(\d+),", cu_src):
        b, r = m.group(1), m.group(2)
        cu_arities[f"pmul_down_{b}_{r}"] = 14
    for m in re.finditer(r"INSTANTIATE_DOWN2\((\d+),\s*(\d+),", cu_src):
        b, r = m.group(1), m.group(2)
        cu_arities[f"pmul_down2_{b}_{r}"] = 14

    assert set(cu_arities) == set(exlr8_pmul1x._NAMES)

    # Verify every _launch(...) call in exlr8_pmul1x.py passes the exact number of kernel args.
    launch_calls = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "_launch":
            launch_calls += 1
            # _launch(name, grid_x, grid_y, threads, device, *kernel_args)
            name_node = node.args[0]
            k_args = node.args[5:]
            has_star = any(isinstance(a, ast.Starred) for a in k_args)
            if isinstance(name_node, ast.Constant) and isinstance(name_node.value, str):
                assert not has_star
                assert len(k_args) == cu_arities[name_node.value]
            elif isinstance(name_node, ast.JoinedStr):
                # pmul_tile_{bits}: 2 args (codes, dest)
                assert not has_star
                assert len(k_args) == cu_arities["pmul_tile_3"]
            elif has_star:
                # plan.gate_kernel: 11 args + optional 2 (partial, slices) = 11 or 13
                assert len(k_args) == 12
            else:
                # dp.kernel -> 14 args
                assert len(k_args) == 14
    assert launch_calls >= 6
