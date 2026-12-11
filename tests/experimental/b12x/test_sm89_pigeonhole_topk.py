"""Correctness, zero-spill PTXAS, algorithmic oracle, and SM89 CUDA-graph tests for
``b12x.sampling`` (1-pass uint4 pigeonhole sliced top-k).
"""

from __future__ import annotations

import os
import re
import struct
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.sampling import (
    Sm89CubinProgram,
    compile_sm89_pigeonhole_topk_cubin,
    is_sm89_pigeonhole_topk_supported,
    prepare_sm89_pigeonhole_topk_program,
    recommended_num_slices,
    recommended_slice_stride,
    sm89_pigeonhole_topk,
    sm89_pigeonhole_topk_enabled,
    sm89_pigeonhole_topk_mask_logits_inplace,
    sm89_pigeonhole_topk_mask_logits_out,
    sm89_pigeonhole_topk_out,
    sm89_pigeonhole_topk_workspace_bytes,
    source_digest,
)
from b12x.sampling._sm89_pigeonhole_topk import _KERNELS, _SOURCE, _find_nvcc


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM89 pigeonhole top-k GPU tests")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"SM89 GPU required, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


# ---------------------------------------------------------------------------
# 1. Zero-Spill PTXAS Verification, Shuffle Safety & Cubin Program Contract
# ---------------------------------------------------------------------------


def test_zero_register_spills_all_kernels() -> None:
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / "sm89_pigeonhole_topk.cubin"
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "--cubin",
                "-arch=sm_89",
                "--ptxas-options=-v",
                "-o",
                str(out_cubin),
                str(_SOURCE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        log = proc.stdout + "\n" + proc.stderr
        assert out_cubin.read_bytes().startswith(b"\x7fELF")

        compiled = set(re.findall(r"Compiling entry function '([^']+)'", log))
        missing = set(_KERNELS) - compiled
        assert not missing, f"Missing expected entry kernels: {missing}\n{log}"

        props = re.findall(
            r"Function properties for (\S+)\s+(\d+) bytes stack frame,\s+(\d+) bytes spill stores,\s+(\d+) bytes spill loads",
            log,
        )
        assert len(props) >= len(_KERNELS), f"Failed to parse ptxas properties:\n{log}"
        for fn_name, stack_b, spill_st, spill_ld in props:
            assert int(stack_b) == 0, f"{fn_name} has stack frame: {stack_b} B\n{log}"
            assert int(spill_st) == 0, f"{fn_name} has spill stores: {spill_st} B\n{log}"
            assert int(spill_ld) == 0, f"{fn_name} has spill loads: {spill_ld} B\n{log}"


def test_no_divergent_half_warp_shuffles_in_source() -> None:
    src = _SOURCE.read_text()
    # Every __shfl_*_sync call in our kernel must use full 0xFFFFFFFFu mask,
    # and none may sit inside a lane<16 / tid<16 / tid<8 divergent guard.
    shfl_calls = re.findall(r"__shfl_\w*_sync\(([^,]+),", src)
    assert shfl_calls, "expected full-warp shuffle primitives in sm89_pigeonhole_topk.cu"
    for mask_expr in shfl_calls:
        assert mask_expr.strip() == "0xFFFFFFFFu", f"unexpected shuffle mask: {mask_expr}"
    assert not re.search(r"if\s*\(\s*(lane|tid)\s*<\s*(16|8)\b[^}]*__shfl_", src, re.DOTALL)


def test_cubin_compilation_and_program_carrier() -> None:
    cubin = compile_sm89_pigeonhole_topk_cubin((8, 9))
    assert cubin.startswith(b"\x7fELF")
    assert len(cubin) > 4096

    class _FakeSm89:
        compute_capability = (8, 9)

    prog = prepare_sm89_pigeonhole_topk_program(_FakeSm89())
    assert isinstance(prog, Sm89CubinProgram)
    assert prog.arch == "sm_89"
    assert prog.digest == source_digest()
    assert is_sm89_pigeonhole_topk_supported(_FakeSm89())


def test_workspace_and_slice_heuristics() -> None:
    # Qwen4 V=248,320 across decode/verify batch sizes R=1..512
    assert recommended_num_slices(1, 248320) == 31
    assert recommended_num_slices(8, 248320) == 31
    assert recommended_num_slices(16, 248320) == 16
    assert recommended_num_slices(64, 248320) == 8
    assert recommended_num_slices(512, 248320) == 4
    # Small vocab avoids launching empty slices
    assert recommended_num_slices(8, 1003) == 1
    assert recommended_num_slices(8, 10000) == 3

    for v in (32, 1003, 10000, 154880, 248320):
        for r in (1, 8, 32, 64, 512):
            ns = recommended_num_slices(r, v)
            stride = recommended_slice_stride(v, ns)
            assert stride % 16 == 0, f"stride {stride} not 16-elem aligned for R={r}, V={v}"
            assert ns * stride >= v
            ws = sm89_pigeonhole_topk_workspace_bytes(r, v)
            assert ws >= r * ns * 64 * 8 + r * 4


def test_env_toggle_and_capability_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Sm89:
        compute_capability = (8, 9)

    class _Sm120:
        compute_capability = (12, 0)

    monkeypatch.delenv("B12X_SM89_PIGEONHOLE_TOPK", raising=False)
    assert sm89_pigeonhole_topk_enabled() is True
    assert is_sm89_pigeonhole_topk_supported(_Sm89()) is True
    assert is_sm89_pigeonhole_topk_supported(_Sm120()) is False

    for disabled in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("B12X_SM89_PIGEONHOLE_TOPK", disabled)
        assert sm89_pigeonhole_topk_enabled() is False
        assert is_sm89_pigeonhole_topk_supported(_Sm89()) is False


def test_custom_ops_registered_and_fake_tensor_safe() -> None:
    assert hasattr(torch.ops.b12x, "sm89_pigeonhole_topk_mask_logits_inplace")
    assert hasattr(torch.ops.b12x, "sm89_pigeonhole_topk_mask_logits_out")
    assert hasattr(torch.ops.b12x, "sm89_pigeonhole_topk_out")

    with FakeTensorMode():
        logits = torch.empty((8, 248320), dtype=torch.float32, device="meta")
        masked = torch.empty((8, 248320), dtype=torch.float32, device="meta")
        top_k = torch.empty((8,), dtype=torch.int32, device="meta")
        ws = torch.empty(
            (sm89_pigeonhole_topk_workspace_bytes(8, 248320),),
            dtype=torch.uint8,
            device="meta",
        )
        vals = torch.empty((8, 20), dtype=torch.float32, device="meta")
        idxs = torch.empty((8, 20), dtype=torch.int64, device="meta")

        torch.ops.b12x.sm89_pigeonhole_topk_mask_logits_inplace(logits, top_k, ws)
        torch.ops.b12x.sm89_pigeonhole_topk_mask_logits_out(logits, masked, top_k, ws)
        torch.ops.b12x.sm89_pigeonhole_topk_out(logits, vals, idxs, 20, ws)


# ---------------------------------------------------------------------------
# 2. Exact Bit-Level CPU Oracle of the Pigeonhole + Radix-Select Algorithm
# ---------------------------------------------------------------------------


def _float_to_ordered_u32(val: float) -> int:
    (bits,) = struct.unpack("<I", struct.pack("<f", float(val)))
    if (bits & 0x7F800000) == 0x7F800000 and (bits & 0x007FFFFF) != 0:
        return 0xFFFFFFFF
    if bits == 0x80000000:
        bits = 0
    mask = 0xFFFFFFFF if (bits & 0x80000000) else 0x80000000
    return bits ^ mask


def _ordered_u32_to_float(ord_val: int) -> float:
    if ord_val == 0xFFFFFFFF:
        return float("nan")
    mask = 0x80000000 if (ord_val & 0x80000000) else 0xFFFFFFFF
    bits = ord_val ^ mask
    (val,) = struct.unpack("<f", struct.pack("<I", bits))
    return val


def _pack_key(ord_val: int, idx: int) -> int:
    return (ord_val << 32) | (0xFFFFFFFF - idx)


def _cpu_pigeonhole_slice_topk(row_vals: list[float], k: int) -> tuple[list[int], int]:
    """Exact bit-for-bit Python model of stage1+stage2 pigeonhole top-k."""
    v = len(row_vals)
    ns = recommended_num_slices(1, v)
    stride = recommended_slice_stride(v, ns)
    slice_results: list[int] = []
    max_cand_seen = 0

    for s in range(ns):
        s_start = s * stride
        s_end = min(s_start + stride, v)
        if s_start >= s_end:
            continue
        s_top = [0] * k
        for base in range(s_start, s_end, 4096):
            # 256 threads x 4 quads = 16 elems/thread (exact layout as TileLoader<float>)
            t_elems: list[list[tuple[int, int]]] = [[] for _ in range(256)]
            t_max = [0] * 256
            for tid in range(256):
                lm = 0
                for u in range(4):
                    b = base + u * 1024 + tid * 4
                    for lane in range(4):
                        idx = b + lane
                        ord_v = _float_to_ordered_u32(row_vals[idx]) if idx < s_end else 0
                        t_elems[tid].append((ord_v, idx))
                        if ord_v > lm:
                            lm = ord_v
                t_max[tid] = lm
            floor_ord = s_top[k - 1] >> 32
            if max(t_max) <= floor_ord:
                continue
            t_kth = sorted(t_max, reverse=True)[k - 1]
            thresh = max(floor_ord, t_kth, 1)

            cands = []
            for tid in range(256):
                for ord_v, idx in t_elems[tid]:
                    if ord_v > thresh:
                        cands.append(_pack_key(ord_v, idx))
            if len(cands) < k:
                need = k - len(cands)
                eq_found = []
                for u in range(4):
                    for tid in range(256):
                        for lane in range(4):
                            ord_v, idx = t_elems[tid][u * 4 + lane]
                            if ord_v == thresh:
                                eq_found.append(_pack_key(ord_v, idx))
                                if len(eq_found) == need:
                                    break
                        if len(eq_found) == need:
                            break
                    if len(eq_found) == need:
                        break
                cands.extend(eq_found)
            max_cand_seen = max(max_cand_seen, len(cands))
            assert len(cands) <= 1088, f"candidate overflow: {len(cands)}"
            s_top = sorted(s_top + cands, reverse=True)[:k]
        slice_results.extend(s_top)

    merged = sorted(slice_results, reverse=True)[:k]
    return merged, max_cand_seen


def _cpu_radix_select_kth(row_vals: list[float], k: int) -> float:
    ords = [_float_to_ordered_u32(x) for x in row_vals]
    prefix = 0
    mask = 0
    rem_k = k
    for p in range(4):
        shift = 24 - p * 8
        hist = [0] * 256
        for o in ords:
            if (o & mask) == prefix:
                hist[(o >> shift) & 0xFF] += 1
        acc = 0
        chosen = 0
        for b in range(255, -1, -1):
            if acc + hist[b] >= rem_k:
                chosen = b
                rem_k -= acc
                break
            acc += hist[b]
        prefix |= chosen << shift
        mask |= 0xFF << shift
    return _ordered_u32_to_float(prefix)


def test_pigeonhole_algorithm_exact_cpu_oracle() -> None:
    gen = torch.Generator().manual_seed(20261208)

    # 1. Random normal, ties, negative zero, -inf, small vocab, unaligned tail, adversarial cluster
    cases = [
        ("random_v4500_k20", torch.randn(4500, generator=gen), 20),
        ("small_v40_k32_full_edge", torch.randn(40, generator=gen), 32),
        ("small_v40_k40_eq_v", torch.randn(40, generator=gen), 40),
        ("unaligned_v1003_k1", torch.randn(1003, generator=gen), 1),
        ("all_zeros_v8200_k64", torch.zeros(8200), 64),
        ("neg_zero_pos_zero_ties", torch.tensor([-0.0, 0.0, -0.0, 1.0, 0.0, -1.0] * 20), 8),
        ("all_neg_inf_v512_k16", torch.full((512,), float("-inf")), 16),
        ("boundary_ties_flashinfer", torch.tensor([4.0, 3.0, 3.0, 1.0, -5.0, 3.0]), 2),
        # Adversarial: 63 threads hold all 16 elements strictly > T_pigeon (max = 63*16 = 1,008)
        ("adversarial_63_hot_threads_k64",
         torch.tensor([10.0 + (i % 17) * 0.01 if ((i % 1024) // 4) < 63 else -1.0 for i in range(4096)]),
         64),
    ]
    for name, x, k in cases:
        merged, max_cand = _cpu_pigeonhole_slice_topk(x.tolist(), k)
        assert max_cand <= 1088, f"{name}: max_cand={max_cand}"
        got_idx = torch.tensor([0xFFFFFFFF - (key & 0xFFFFFFFF) for key in merged], dtype=torch.int64)
        got_val = x[got_idx]
        ref_val, _ = torch.topk(x, k, largest=True, sorted=True)
        # Canonical deterministic lowest-index tie-break reference via stable descending sort
        # (note: CPU torch.topk uses unstable nth_element on equal ties).
        # Canonicalize -0.0 -> +0.0 before stable sort to match IEEE equality semantics.
        x_canon = torch.where(x == 0.0, torch.zeros_like(x), x)
        _, stable_idx = torch.sort(x_canon, descending=True, stable=True)
        ref_idx = stable_idx[:k]
        assert torch.equal(got_val, ref_val), f"{name}: value mismatch"
        assert torch.equal(got_idx, ref_idx), f"{name}: deterministic lowest-index tie-break mismatch"

        # Verify threshold masking retains ALL boundary ties
        pivot = _ordered_u32_to_float(merged[k - 1] >> 32)
        got_mask = torch.where(x >= pivot, x, torch.tensor(float("-inf")))
        ref_pivot = ref_val[-1].item()
        ref_mask = torch.where(x >= ref_pivot, x, torch.tensor(float("-inf")))
        assert torch.equal(got_mask, ref_mask), f"{name}: mask mismatch"

    # 2. Dynamic k > 64 radix-select fallback oracle
    x_big = torch.randn(5000, generator=gen)
    for k in (65, 100, 257, 4999):
        piv = _cpu_radix_select_kth(x_big.tolist(), k)
        ref_piv = torch.topk(x_big, k, largest=True, sorted=True).values[-1].item()
        assert piv == ref_piv, f"radix pivot mismatch at k={k}: {piv} vs {ref_piv}"


# ---------------------------------------------------------------------------
# 3. SM89 Silicon Correctness & CUDA Graph Replay Tests (Auto-Skip on CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "rows,vocab,k",
    [
        (1, 248320, 1),
        (1, 248320, 20),
        (8, 248320, 20),
        (8, 248320, 64),
        (64, 248320, 20),
        (512, 248320, 16),
        (4, 154880, 20),
        (4, 1003, 17),
        (2, 40, 40),
    ],
)
def test_sm89_gpu_topk_exact_parity_vs_torch_topk(
    dtype: torch.dtype, rows: int, vocab: int, k: int
) -> None:
    device = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(rows * 1000 + vocab + k)
    x = torch.randn((rows, vocab), generator=gen, dtype=torch.float32).to(dtype=dtype, device=device)
    # Inject exact ties on row 0 to stress deterministic lowest-index tie breaking
    if vocab >= 10:
        x[0, 3] = x[0, 7] = x[0, vocab - 2] = x[0].max()

    got_val, got_idx = sm89_pigeonhole_topk(x, k)
    ref_val, _ = torch.topk(x, k, dim=-1, largest=True, sorted=True)
    x_canon = torch.where(x == 0, torch.zeros_like(x), x)
    _, stable_idx = torch.sort(x_canon, dim=-1, descending=True, stable=True)
    ref_idx = stable_idx[:, :k]
    assert torch.equal(got_val, ref_val)
    assert torch.equal(got_idx, ref_idx)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_sm89_gpu_mask_logits_dynamic_k_cudagraph(dtype: torch.dtype) -> None:
    device = _require_sm89()
    rows, vocab = 8, 248320
    logits = torch.zeros((rows, vocab), dtype=dtype, device=device)
    top_k = torch.full((rows,), 20, dtype=torch.int32, device=device)
    ws = torch.empty(
        sm89_pigeonhole_topk_workspace_bytes(rows, vocab), dtype=torch.uint8, device=device
    )

    # Warmup cubin load before capture
    sm89_pigeonhole_topk_mask_logits_inplace(logits, top_k, ws)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sm89_pigeonhole_topk_mask_logits_inplace(logits, top_k, ws)

    gen = torch.Generator(device="cpu").manual_seed(777)
    base = torch.randn((rows, vocab), generator=gen, dtype=torch.float32).to(dtype=dtype, device=device)
    # Row 0: explicit boundary ties ([4, 3, 3, 1, -inf...])
    base[0].fill_(float("-inf"))
    base[0, :4] = torch.tensor([4.0, 3.0, 3.0, 1.0], dtype=dtype, device=device)
    # Row 1: all equal zeros (boundary ties across entire vocab)
    base[1].zero_()

    # Replay with dynamically changing per-row k across ALL regimes (1..64, >64, >=V, 0)
    k_vec = [2, 1, 20, 64, 100, vocab, 0, 16]
    logits.copy_(base)
    top_k.copy_(torch.tensor(k_vec, dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()

    for r, k in enumerate(k_vec):
        src = base[r]
        got = logits[r]
        if k <= 0 or k >= vocab:
            assert torch.equal(got, src), f"row {r} (k={k}) should be unmasked"
        else:
            piv = torch.topk(src.float(), k, largest=True, sorted=True).values[-1]
            ref = torch.where(src.float() >= piv, src, torch.tensor(float("-inf"), dtype=dtype, device=device))
            assert torch.equal(got, ref), f"row {r} (k={k}) mask mismatch"
