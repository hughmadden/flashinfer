# SPDX-FileCopyrightText: Copyright (c) 2026 Turquoise Bay AI / Flare contributors
# SPDX-License-Identifier: Apache-2.0

"""Tests for SM89 unrotated Plain8 (INT8) lm_head, fused top-16 shortlist, and DFlash2 drafter.

Covers BOTH 2-GPU TP2 (N_shard=124,160) and 8-GPU DP2xTP4 (N_shard=62,080) recipes
across all 4 unified Qwen4-35B-A3B models (Vision ALWAYS ON):
  - PTXAS compilation & ZERO PTX register spill verification across all 11 SM89 kernels
  - Pure-PyTorch quantization, repack/unpack roundtrip, workspace sizing & VRAM accounting
  - Fused plain8 lm_head -> exact top-16 parity (monotonic, softcap, non-monotonic, padded)
  - Custom ops (eager + FakeTensorMode), Plain8LinearModule + declare_weights manifest
  - Online DFlash2 Plain8 conversion preserving exact BF16 242.5 MiB codebooks
  - Plain8PreparedMLP, Plain8PreparedDraft zero-local_logits & TP2/TP4 AOT rank-invariance
  - Offline quantizer (`tools/quantize_qwen4_hx6.py`) Plain8 `lm_head` config & verification
  - SM89 CUDA kernel parity & CUDA graph replay (auto-skipped on CPU-only hosts)
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import types
from types import SimpleNamespace

import pytest
import torch


def _ensure_transformers_qwen3_stub_if_missing() -> None:
    """Install a minimal test-only Qwen3RMSNorm/rotate_half shim when bare devbase lacks transformers."""
    if "transformers.models.qwen3.modeling_qwen3" in sys.modules:
        return
    if importlib.util.find_spec("transformers") is not None:
        return

    class Qwen3RMSNorm(torch.nn.Module):
        def __init__(self, hidden_size: int, eps: float = 1e-6):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(hidden_size))
            self.variance_epsilon = eps

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            orig_dtype = hidden_states.dtype
            x = hidden_states.to(torch.float32)
            variance = x.pow(2).mean(-1, keepdim=True)
            x = x * torch.rsqrt(variance + self.variance_epsilon)
            return self.weight * x.to(orig_dtype)

    def rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    t_pkg = types.ModuleType("transformers")
    m_pkg = types.ModuleType("transformers.models")
    q_pkg = types.ModuleType("transformers.models.qwen3")
    mod = types.ModuleType("transformers.models.qwen3.modeling_qwen3")
    mod.Qwen3RMSNorm = Qwen3RMSNorm
    mod.rotate_half = rotate_half
    t_pkg.models = m_pkg
    m_pkg.qwen3 = q_pkg
    q_pkg.modeling_qwen3 = mod
    sys.modules["transformers"] = t_pkg
    sys.modules["transformers.models"] = m_pkg
    sys.modules["transformers.models.qwen3"] = q_pkg
    sys.modules["transformers.models.qwen3.modeling_qwen3"] = mod

from b12x.quantization.hexint._sm89_lmhead_dflash import (
    PLAIN8_LMHEAD_DFLASH_CU_PATH,
    dequantize_plain8_torch,
    hx_plain8_lmhead_topk16_sm89,
    hx_plain8_lmhead_topk16_workspace_bytes,
    normalize_plain8_group_size,
    plain8_linear_out,
    plain8_linear_reference,
    plain8_linear_workspace_bytes,
    plain8_lmhead_topk16_reference,
    prepare_plain8_linear_weight,
    quantize_bf16_to_plain8_weight,
    quantize_plain8_torch,
    repack_plain8_reference,
    unpack_plain8_reference,
)


EXPECTED_SM89_KERNELS = (
    "plain8_repack_sm89",
    "plain8_quantize_repack_bf16_sm89",
    "plain8_prep_f16_sm89",
    "plain8_prep_int8_sm89",
    "plain8_decode_tc_w8a16_sm89",
    "plain8_gemm_w8a8_m32n64_sm89",
    "plain8_gemm_w8a8_m64n64_sm89",
    "plain8_gemm_w8a8_m64n128_sm89",
    "hx_plain8_lmhead_topk16_w8a16_sm89",
    "hx_plain8_lmhead_topk16_w8a8_sm89",
    "hx_plain8_topk16_merge_sm89",
)


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("requires SM89 CUDA GPU")
    if tuple(torch.cuda.get_device_capability(0)) != (8, 9):
        pytest.skip(f"requires SM89 (Ada) GPU, found {torch.cuda.get_device_capability(0)}")
    return torch.device("cuda:0")


def _sqnr_db(ref: torch.Tensor, hat: torch.Tensor) -> float:
    rf = ref.to(torch.float64)
    hf = hat.to(torch.float64)
    sig = float((rf * rf).sum().item())
    err = float(((rf - hf) ** 2).sum().item())
    if err == 0.0:
        return float("inf")
    return 10.0 * math.log10(sig / err)


def _load_quantizer_module():
    for cand in (
        Path("/workspace/hyperflare-recipes/tools"),
        Path(__file__).resolve().parents[4] / "hyperflare-recipes" / "tools",
    ):
        if cand.is_dir():
            tools_dir = cand
            break
    else:
        tools_dir = Path(__file__).resolve().parents[4] / "hyperflare-recipes" / "tools"
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import quantize_qwen4_hx6  # type: ignore

    return quantize_qwen4_hx6


# ---------------------------------------------------------------------------
# 1. PTXAS Compilation & Zero-Spill Gate (CPU-only nvcc)
# ---------------------------------------------------------------------------
def test_sm89_lmhead_dflash_nvcc_zero_spills_and_expected_kernels(tmp_path: Path) -> None:
    nvcc = shutil.which("nvcc")
    if nvcc is None:
        pytest.skip("nvcc not installed in test environment")

    cubin = tmp_path / "hexint_lmhead_dflash_sm89.cubin"
    cmd = [
        nvcc,
        "-O3",
        "--use_fast_math",
        "-std=c++17",
        "--ptxas-options=-v",
        "--cubin",
        "-arch=sm_89",
        str(PLAIN8_LMHEAD_DFLASH_CU_PATH),
        "-o",
        str(cubin),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"nvcc failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    assert cubin.is_file() and cubin.stat().st_size > 0

    output = proc.stdout + "\n" + proc.stderr
    entries: dict[str, dict[str, int]] = {}
    current_name: str | None = None
    for line in output.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            current_name = m_fn.group(1)
            entries[current_name] = {"regs": 0, "smem": 0, "stack": 0, "spill_stores": 0, "spill_loads": 0}
            continue
        if current_name is None:
            continue
        m_spill = re.search(
            r"(\d+)\s+bytes stack frame,\s+(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads",
            line,
        )
        if m_spill:
            entries[current_name]["stack"] = int(m_spill.group(1))
            entries[current_name]["spill_stores"] = int(m_spill.group(2))
            entries[current_name]["spill_loads"] = int(m_spill.group(3))
        m_reg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_reg:
            entries[current_name]["regs"] = int(m_reg.group(1))
        m_smem = re.search(r"(\d+)\s+bytes smem", line)
        if m_smem:
            entries[current_name]["smem"] = int(m_smem.group(1))

    for name in EXPECTED_SM89_KERNELS:
        assert name in entries, f"missing compiled SM89 kernel {name}; found {sorted(entries)}"
        stats = entries[name]
        assert stats["stack"] == 0, f"{name} has stack frame: {stats}"
        assert stats["spill_stores"] == 0, f"{name} has spill stores: {stats}"
        assert stats["spill_loads"] == 0, f"{name} has spill loads: {stats}"
        assert 0 < stats["regs"] <= 128, f"{name} register count out of expected SM89 budget: {stats}"
        assert stats["smem"] <= 48 * 1024, f"{name} static SMEM exceeds 48 KiB default limit: {stats}"


# ---------------------------------------------------------------------------
# 2. Pure-PyTorch Plain8 Quantization, Repack & Reference Parity
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("mse_grid", [False, True])
def test_plain8_quantize_dequantize_g128_and_per_row_sqnr_and_bounds(
    group_size: int, mse_grid: bool
) -> None:
    gen = torch.Generator().manual_seed(20261208 + (1 if group_size == -1 else 0))
    w = (torch.randn((96, 512), generator=gen) * 0.04).to(torch.bfloat16)
    # Include an all-zero row and a tiny-magnitude row to verify zero/subnormal hygiene.
    w[0].zero_()
    w[1].fill_(1e-5)

    w_i8, scale_f16 = quantize_plain8_torch(w, group_size=group_size, mse_grid=mse_grid)
    assert w_i8.dtype == torch.int8 and w_i8.shape == (96, 512)
    expected_sk = 1 if group_size == -1 else 512 // 128
    assert scale_f16.dtype == torch.float16 and scale_f16.shape == (96, expected_sk)
    assert int(w_i8.amin().item()) >= -127 and int(w_i8.amax().item()) <= 127
    assert bool(torch.isfinite(scale_f16).all().item())
    assert float(scale_f16.amin().item()) >= 0.0
    assert torch.equal(w_i8[0], torch.zeros(512, dtype=torch.int8))
    assert torch.equal(scale_f16[0], torch.zeros(expected_sk, dtype=torch.float16))

    deq = dequantize_plain8_torch(w_i8, scale_f16)
    sqnr = _sqnr_db(w.float(), deq)
    min_sqnr = 41.0 if group_size == 128 else 36.0
    assert sqnr > min_sqnr, f"Plain8 SQNR too low ({sqnr:.2f} dB < {min_sqnr} dB)"


@pytest.mark.parametrize(
    "n,k,group_size",
    [
        (64, 256, 128),
        (64, 256, -1),
        (128, 2048, 128),
        (128, 2048, -1),
    ],
)
def test_plain8_repack_unpack_bit_exact_roundtrip(n: int, k: int, group_size: int) -> None:
    gen = torch.Generator().manual_seed(17 + n + k)
    w_i8 = torch.randint(-127, 128, (n, k), generator=gen, dtype=torch.int8)
    sk = 1 if group_size == -1 else k // 128
    s_f16 = (torch.rand((n, sk), generator=gen) * 0.02 + 1e-4).to(torch.float16)

    w_packed, s_packed = repack_plain8_reference(w_i8, s_f16)
    assert w_packed.dtype == torch.uint32 and tuple(w_packed.shape) == (n // 16, k // 128, 4, 4, 32)
    assert s_packed.dtype == torch.float16 and tuple(s_packed.shape) == (n // 16, sk, 16)

    rt_w, rt_s = unpack_plain8_reference(w_packed, s_packed)
    assert torch.equal(rt_w, w_i8)
    assert torch.equal(rt_s, s_f16)


def test_plain8_workspace_sizing_and_vram_budgets_tp2_and_tp4() -> None:
    # Exact Qwen4-35B-A3B lm_head VRAM budgets (248,320 x 2,048):
    #   BF16 total = 1,017,118,720 B (1,017.12 MB)
    #   Plain8 per-row total = 508,559,360 + 496,640 = 509,056,000 B (509.06 MB -> +508.06 MB saved)
    #   Plain8 block-128 total = 508,559,360 + 7,946,240 = 516,505,600 B (516.51 MB -> +500.61 MB saved)
    vocab, hidden = 248_320, 2048
    bf16_bytes = vocab * hidden * 2
    plain8_row_bytes = vocab * hidden + vocab * 1 * 2
    plain8_g128_bytes = vocab * hidden + vocab * (hidden // 128) * 2
    assert bf16_bytes - plain8_row_bytes == 508_062_720
    assert bf16_bytes - plain8_g128_bytes == 500_613_120

    # Check both 2-GPU TP2 (N_shard=124,160) and 8-GPU DP2xTP4 (N_shard=62,080):
    for world_size, n_shard in ((2, 124_160), (4, 62_080)):
        assert n_shard * world_size == vocab
        assert n_shard % 16 == 0 and hidden % 128 == 0

        prev_lin = 0
        prev_topk = 0
        for m in (1, 8, 16, 32, 64, 128, 256, 512):
            ws_lin = plain8_linear_workspace_bytes(m, hidden, n_shard)
            ws_topk = hx_plain8_lmhead_topk16_workspace_bytes(m, hidden, n_shard)
            assert ws_lin > 0 and ws_lin % 256 == 0 and ws_lin >= prev_lin
            assert ws_topk > 0 and ws_topk % 256 == 0 and ws_topk >= prev_topk
            prev_lin, prev_topk = ws_lin, ws_topk

        # At C=16, W=8 (M=128 tokens), fused top-16 workspace is a tiny fraction of [M, N_shard] BF16 logits:
        m_c16 = 128
        bf16_logit_scratch = m_c16 * n_shard * 2
        fused_ws = hx_plain8_lmhead_topk16_workspace_bytes(m_c16, hidden, n_shard)
        assert fused_ws < bf16_logit_scratch // 10, (
            f"TP{world_size}: expected fused top-16 workspace ({fused_ws} B) << BF16 logit buffer ({bf16_logit_scratch} B)"
        )

    assert normalize_plain8_group_size("row") == -1
    assert normalize_plain8_group_size("g128") == 128
    with pytest.raises(ValueError):
        normalize_plain8_group_size(64)
    with pytest.raises(ValueError, match="softcap"):
        plain8_lmhead_topk16_reference(
            torch.zeros((2, 128), dtype=torch.bfloat16),
            torch.zeros((32, 128), dtype=torch.int8),
            torch.ones((32, 1), dtype=torch.float16),
            softcap=-5.0,
        )


@pytest.mark.parametrize(
    "world_size,vocab_size,local_vocab",
    [
        (2, 256, 128),  # TP2 exact
        (2, 250, 128),  # TP2 padded
        (4, 256, 64),   # TP4 exact
        (4, 244, 64),   # TP4 padded
    ],
)
@pytest.mark.parametrize(
    "multiplier,softcap",
    [
        (1.0, None),
        (0.5, 20.0),
        (-0.5, None),
        (-0.5, 5.0),
        (0.0, None),
    ],
)
def test_plain8_lmhead_topk16_reference_and_distributed_merge_tp2_tp4(
    world_size: int,
    vocab_size: int,
    local_vocab: int,
    multiplier: float,
    softcap: float | None,
) -> None:
    m, k = 10, 256
    gen = torch.Generator().manual_seed(409 + world_size * 100 + vocab_size)
    x = (torch.randn((m, k), generator=gen) * 0.5).to(torch.bfloat16)
    # Push real logits negative so padded columns (with large positive weights) would win if unmasked.
    w_full = (torch.randn((local_vocab * world_size, k), generator=gen) * 0.08).to(torch.bfloat16)
    w_full[:vocab_size] -= 0.05
    w_full[vocab_size:] = 0.5

    w_i8, s_f16 = quantize_plain8_torch(w_full, group_size=128)
    full_logits = plain8_linear_reference(x, w_i8[:vocab_size], s_f16[:vocab_size], out_dtype=torch.float32)
    ref_scores = full_logits * multiplier
    if softcap is not None:
        ref_scores = torch.tanh(ref_scores / softcap) * softcap
    ref_vals, _ = ref_scores.topk(16, dim=-1, sorted=True)

    rank_vals = []
    rank_ids = []
    for rank in range(world_size):
        start = rank * local_vocab
        end = start + local_vocab
        lv, li = plain8_lmhead_topk16_reference(
            x,
            w_i8[start:end],
            s_f16[start:end],
            vocab_offset=start,
            vocab_size=vocab_size,
            multiplier=multiplier,
            softcap=softcap,
        )
        assert lv.dtype == torch.float32 and lv.shape == (m, 16)
        assert li.dtype == torch.int32 and li.shape == (m, 16)
        rank_vals.append(lv)
        rank_ids.append(li)

    all_vals = torch.cat(rank_vals, dim=-1)
    all_ids = torch.cat(rank_ids, dim=-1)
    got_vals, order = all_vals.topk(16, dim=-1, sorted=True)
    got_ids = all_ids.gather(-1, order)

    torch.testing.assert_close(got_vals, ref_vals, rtol=0.0, atol=1e-5)
    for row in range(m):
        ids_list = got_ids[row].tolist()
        assert len(set(ids_list)) == 16
        assert min(ids_list) >= 0 and max(ids_list) < vocab_size
        gathered_ref = ref_scores[row, got_ids[row].long()]
        torch.testing.assert_close(got_vals[row], gathered_ref, rtol=0.0, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Custom Ops, FakeTensorMode, vocabulary.py & declare_weights
# ---------------------------------------------------------------------------
def test_plain8_custom_ops_eager_and_fake_tensor_tracing() -> None:
    from torch._subclasses.fake_tensor import FakeTensorMode
    from hyperflare_recipes.components.vocabulary import (
        Plain8Projection,
        Plain8VocabularyShortlist,
        quantize_bf16_linear_as_plain8,
    )

    gen = torch.Generator().manual_seed(9001)
    m, k, n = 8, 256, 64
    x = (torch.randn((m, k), generator=gen) * 0.3).to(torch.bfloat16)
    w_bf16 = (torch.randn((n, k), generator=gen) * 0.05).to(torch.bfloat16)
    p8 = quantize_bf16_linear_as_plain8(w_bf16, group_size=128)

    # Eager CPU linear via Plain8Projection (bound & functional)
    out = torch.empty((m, n), dtype=torch.bfloat16)
    proj = Plain8Projection(x, p8, out, session=None, name="test.proj")
    y_bound = proj(x)
    assert y_bound is out

    proj_fn = Plain8Projection(x, p8, out, session=None, name="test.proj_fn").functional(session=None)
    y_fn = proj_fn(x)
    assert torch.equal(y_bound, y_fn)

    w_i8, s_f16 = unpack_plain8_reference(p8.w_packed, p8.s_packed)
    ref_y = plain8_linear_reference(x, w_i8, s_f16, out_dtype=torch.bfloat16)
    assert torch.equal(y_fn, ref_y)

    # Eager CPU fused top-16 via Plain8VocabularyShortlist
    vocab_offset = torch.tensor(64, dtype=torch.int32)
    shortlist_op = Plain8VocabularyShortlist(
        x,
        p8,
        vocab_offset,
        vocab_size=120,
        multiplier=0.5,
        softcap=15.0,
        session=None,
        name="test.topk16",
    ).functional(session=None)
    got_vals, got_ids = shortlist_op(x)
    ref_vals, ref_ids = plain8_lmhead_topk16_reference(
        x, w_i8, s_f16, vocab_offset=64, vocab_size=120, multiplier=0.5, softcap=15.0
    )
    assert torch.equal(got_vals, ref_vals)
    assert torch.equal(got_ids, ref_ids)

    # FakeTensorMode tracing for both custom ops
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(x)
        fw = mode.from_tensor(p8.w_packed)
        fs = mode.from_tensor(p8.s_packed)
        fout = mode.from_tensor(torch.empty((m, n), dtype=torch.bfloat16))
        fws = mode.from_tensor(torch.empty(plain8_linear_workspace_bytes(m, k, n), dtype=torch.uint8))
        torch.ops.flare.plain8_linear_out(fx, fw, fs, fout, fws)

        foff = mode.from_tensor(vocab_offset)
        fvals = mode.from_tensor(torch.empty((m, 16), dtype=torch.float32))
        fids = mode.from_tensor(torch.empty((m, 16), dtype=torch.int32))
        fws_t = mode.from_tensor(
            torch.empty(hx_plain8_lmhead_topk16_workspace_bytes(m, k, n), dtype=torch.uint8)
        )
        torch.ops.flare.plain8_lmhead_topk16_out(fx, fw, fs, foff, fvals, fids, fws_t, 120, 0.5, 15.0)
        assert tuple(fvals.shape) == (m, 16) and tuple(fids.shape) == (m, 16)


@pytest.mark.parametrize("group_size", [128, -1])
def test_plain8_linear_module_replace_and_declare_weights_manifest(group_size: int) -> None:
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.components.vocabulary import (
        Plain8LinearModule,
        Plain8Weight,
        PreparedVocabularyProjection,
        replace_lm_head_with_plain8,
    )

    gen = torch.Generator().manual_seed(777 + (1 if group_size == -1 else 0))
    n, k = 128, 256
    tree = torch.nn.Module()
    tree.lm_head = torch.nn.Linear(k, n, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
        tree.lm_head.weight.copy_((torch.randn((n, k), generator=gen) * 0.05).to(torch.bfloat16))
    orig_bf16 = tree.lm_head.weight.clone()

    p8 = replace_lm_head_with_plain8(tree, group_size=group_size)
    assert isinstance(tree.lm_head, Plain8LinearModule)
    assert isinstance(tree.lm_head.weight, Plain8Weight)
    assert tree.lm_head.weight is p8
    assert p8.scale_num_kb == (1 if group_size == -1 else k // 128)
    # Idempotency: second call returns exact same weight container.
    assert replace_lm_head_with_plain8(tree, group_size=group_size) is p8

    # Heliopause declare_weights exports w_packed + s_packed under 'head'.
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _FakeModelWeights:
        tree: torch.nn.Module

    declared = declare_weights(
        {"weights": _FakeModelWeights(tree=tree)},
        components={"tree.lm_head": "head"},
    )
    views = list(declared_views(declared))
    names = {name for name, *_ in views}
    assert any(name.endswith("tree.lm_head.w_packed") for name in names), sorted(names)
    assert any(name.endswith("tree.lm_head.s_packed") for name in names), sorted(names)
    assert all(group == "misc" for _, _, _, group, _ in views)

    # PreparedVocabularyProjection handles both pre-converted Plain8Weight and online_plain8=True.
    x = (torch.randn((4, k), generator=gen) * 0.25).to(torch.bfloat16)
    local_out_a = torch.empty((4, n), dtype=torch.bfloat16)
    local_out_b = torch.empty((4, n), dtype=torch.bfloat16)
    vp_pre = PreparedVocabularyProjection(
        x, p8, local_out_a, local_out_a, runtime=None, session=None, coordinator=None, name="vp.pre", gather=False
    )
    vp_online = PreparedVocabularyProjection(
        x,
        orig_bf16,
        local_out_b,
        local_out_b,
        runtime=None,
        session=None,
        coordinator=None,
        name="vp.online",
        gather=False,
        online_plain8=True,
        plain8_group_size=group_size,
    )
    assert torch.equal(vp_pre(x), vp_online(x))


# ---------------------------------------------------------------------------
# 4. DFlash2 Online Plain8 Conversion (Item 3: BF16 Codebooks Preserved)
# ---------------------------------------------------------------------------
def _make_synthetic_draft_weights(*, world_size: int, hidden: int = 256, vocab: int = 128, layers: int = 5):
    from hyperflare_recipes.components.dflash2_weights import DraftLayerWeights, DraftWeights
    from hyperflare_recipes.components.weights import MLPWeights

    gen = torch.Generator().manual_seed(31415 + world_size)

    def bf16(*shape):
        return (torch.randn(shape, generator=gen) * 0.04).to(torch.bfloat16)

    q_out = 512 // world_size  # TP2: 256, TP4: 128 (mirrors Qwen4-35B-A3B 1024/512, K%128==0)
    kv_out = 128 // world_size
    inter = 512 // world_size  # TP2: 256, TP4: 128 (mirrors Qwen4-35B-A3B 3072/1536, K%128==0)
    layer_list = []
    for _ in range(layers):
        layer_list.append(
            DraftLayerWeights(
                qkv=bf16(q_out + 2 * kv_out, hidden),
                output=bf16(hidden, q_out),
                query_norm=torch.ones(64, dtype=torch.bfloat16),
                key_norm=torch.ones(64, dtype=torch.bfloat16),
                input_norm=torch.ones(hidden, dtype=torch.bfloat16),
                post_attention_norm=torch.ones(hidden, dtype=torch.bfloat16),
                mlp=MLPWeights(gate_up=bf16(2 * inter, hidden), down=bf16(hidden, inter)),
                attention_conv={"base": bf16(2, 2, hidden), "projection": bf16(64, hidden)},
                mlp_conv={"base": bf16(2, 2, hidden), "projection": bf16(64, hidden)},
            )
        )
    return DraftWeights(
        projection=bf16(hidden // world_size, hidden * layers),
        hidden_norm=torch.ones(hidden, dtype=torch.bfloat16),
        context_kv=bf16(layers * 2 * kv_out, hidden),
        norm=torch.ones(hidden, dtype=torch.bfloat16),
        layers=tuple(layer_list),
        selector={
            "projection": bf16(32, hidden),
            "predecessor": bf16(vocab, 32),
            "successor": bf16(vocab, 32),
        },
    )


@pytest.mark.parametrize("world_size", [2, 4])
@pytest.mark.parametrize("group_size", [128, -1])
def test_dflash2_weights_plain8_preserves_bf16_codebooks_and_fusions_tp2_tp4(
    world_size: int, group_size: int
) -> None:
    from ignition.preparation.rebuild_manifest import declare_weights, declared_views
    from hyperflare_recipes.components.dflash2_weights import (
        has_plain8_weights,
        quantize_draft_weights_plain8,
        resolve_dflash_quantization,
    )
    from hyperflare_recipes.components.vocabulary import Plain8Weight

    bf16_draft = _make_synthetic_draft_weights(world_size=world_size)
    assert not has_plain8_weights(bf16_draft)

    p8_draft = quantize_draft_weights_plain8(bf16_draft, group_size=group_size)
    assert has_plain8_weights(p8_draft)
    assert isinstance(p8_draft.projection, Plain8Weight)
    assert isinstance(p8_draft.context_kv, Plain8Weight)
    assert p8_draft.hidden_norm is bf16_draft.hidden_norm
    assert p8_draft.norm is bf16_draft.norm

    # Candidate-selector codebooks (242.5 MiB on production Qwen4-35B-A3B) stay exact BF16.
    assert p8_draft.selector["predecessor"] is bf16_draft.selector["predecessor"]
    assert p8_draft.selector["successor"] is bf16_draft.selector["successor"]
    assert p8_draft.selector["projection"] is bf16_draft.selector["projection"]
    assert p8_draft.selector["predecessor"].dtype == torch.bfloat16
    assert p8_draft.selector["successor"].dtype == torch.bfloat16

    for orig_layer, q_layer in zip(bf16_draft.layers, p8_draft.layers, strict=True):
        assert isinstance(q_layer.qkv, Plain8Weight)
        assert isinstance(q_layer.output, Plain8Weight)
        assert isinstance(q_layer.mlp.gate_up, Plain8Weight)
        assert isinstance(q_layer.mlp.down, Plain8Weight)
        assert q_layer.attention_conv is orig_layer.attention_conv
        assert q_layer.mlp_conv is orig_layer.mlp_conv
        assert q_layer.query_norm is orig_layer.query_norm
        assert q_layer.key_norm is orig_layer.key_norm
        assert q_layer.input_norm is orig_layer.input_norm
        assert q_layer.post_attention_norm is orig_layer.post_attention_norm

    # Heliopause declare_weights cleanly handles the mixed Plain8 + BF16 DraftWeights tree.
    declared = declare_weights({"draft": p8_draft}, components={"draft": "draft"})
    views = list(declared_views(declared))
    declared_names = {name for name, *_ in views}
    assert any("draft.projection.w_packed" in n for n in declared_names)
    assert any("draft.context_kv.w_packed" in n for n in declared_names)
    assert any("draft.layers[0].qkv.w_packed" in n for n in declared_names)
    assert any("draft.layers[4].mlp.down.s_packed" in n for n in declared_names)
    assert any("draft.selector['predecessor']" in n for n in declared_names)
    assert any("draft.selector['successor']" in n for n in declared_names)
    assert all(group == "misc" for _, _, _, group, _ in views)

    # Option resolution & conflict checks
    assert resolve_dflash_quantization(dflash_quantization="plain8") == ("plain8", 128)
    assert resolve_dflash_quantization(dflash_quantization="plain8_row") == ("plain8", -1)
    assert resolve_dflash_quantization(dflash_quantization="bf16") == ("bf16", 128)
    assert resolve_dflash_quantization(online_mxfp8=True) == ("mxfp8", 128)
    with pytest.raises(ValueError, match="conflicts"):
        resolve_dflash_quantization(online_mxfp8=True, dflash_quantization="plain8")


# ---------------------------------------------------------------------------
# 5. Plain8PreparedMLP, Fused Shortlist AOT Invariance & ParallelDraftRound
# ---------------------------------------------------------------------------
def test_plain8_prepared_mlp_cpu_eager_and_functional() -> None:
    _ensure_transformers_qwen3_stub_if_missing()
    import torch.nn.functional as F
    from hyperflare_recipes.components.vocabulary import quantize_bf16_linear_as_plain8
    from hyperflare_recipes.components.weights import MLPWeights
    from hyperflare_recipes.recipes.qwen38.dflash import Plain8PreparedMLP

    gen = torch.Generator().manual_seed(5150)
    tokens, hidden, width = 8, 256, 384
    x = (torch.randn((tokens, hidden), generator=gen) * 0.2).to(torch.bfloat16)
    w_gu = (torch.randn((2 * width, hidden), generator=gen) * 0.05).to(torch.bfloat16)
    w_dn = (torch.randn((hidden, width), generator=gen) * 0.05).to(torch.bfloat16)

    p8_mlp = MLPWeights(
        gate_up=quantize_bf16_linear_as_plain8(w_gu, group_size=128),
        down=quantize_bf16_linear_as_plain8(w_dn, group_size=128),
    )
    gu_buf = torch.empty((tokens, 2 * width), dtype=torch.bfloat16)
    inter_buf = torch.empty((tokens, width), dtype=torch.bfloat16)
    out_buf = torch.empty((tokens, hidden), dtype=torch.bfloat16)

    mlp_bound = Plain8PreparedMLP(
        x, p8_mlp, gu_buf, inter_buf, out_buf, session=None, name="mlp.bound", workspace=None
    )
    y_bound = mlp_bound(x)

    mlp_fn = Plain8PreparedMLP(
        x, p8_mlp, gu_buf.clone(), inter_buf.clone(), out_buf.clone(), session=None, name="mlp.fn", workspace=None
    ).functional(session=None)
    y_fn = mlp_fn(x)
    assert torch.equal(y_bound, y_fn)

    # Compare against exact BF16 SwiGLU reference
    ref_gu = F.linear(x, w_gu)
    ref_g, ref_u = ref_gu.chunk(2, dim=-1)
    ref_inter = (F.silu(ref_g.float()).to(torch.bfloat16).float() * ref_u.float()).to(torch.bfloat16)
    ref_out = F.linear(ref_inter, w_dn)
    cos = F.cosine_similarity(y_fn.float().reshape(-1), ref_out.float().reshape(-1), dim=0).item()
    assert cos > 0.9995, f"Plain8PreparedMLP cosine similarity too low: {cos:.6f}"


class _FixedGather:
    def __init__(self, output: torch.Tensor):
        self.output = output

    def __call__(self, packet: torch.Tensor) -> torch.Tensor:
        return self.output


class _FusedShortlistForward:
    def __init__(self, draft, hidden, out_u, out_i):
        self.draft, self.hidden, self.out_u, self.out_i = draft, hidden, out_u, out_i

    def __call__(self):
        lv, li = self.draft.head(self.hidden)
        u, i = self.draft._merge_local_shortlist(lv, li)
        self.out_u.copy_(u)
        self.out_i.copy_(i)


def _execute(fn):
    fn()


@pytest.mark.parametrize(
    "world_size,vocab_size,local_vocab",
    [
        (2, 250, 128),  # TP2 padded
        (4, 244, 64),   # TP4 padded
    ],
)
def test_plain8_draft_fused_shortlist_skips_local_logits_and_aot_guards_match_tp2_tp4(
    world_size: int, vocab_size: int, local_vocab: int
) -> None:
    _ensure_transformers_qwen3_stub_if_missing()
    from torch._dynamo.aot_compile_types import GraphModuleSerializableCallable
    from hyperflare_recipes.components.dflash2 import DraftScratch
    from hyperflare_recipes.components.dflash2_geometry import DraftAttentionGeometry
    from hyperflare_recipes.components.parallel import TensorParallelShard
    from hyperflare_recipes.components.vocabulary import (
        Plain8VocabularyShortlist,
        quantize_bf16_linear_as_plain8,
    )
    from hyperflare_recipes.recipes.qwen38.dflash import (
        Plain8PreparedDraft,
        _plain8_draft_templates,
    )

    batch, block, hidden, top_k = 2, 4, 256, 16
    tokens = batch * block
    draft_cfg = SimpleNamespace(
        block_size=block,
        text=dict(
            hidden_size=hidden,
            intermediate_size=512,
            vocab_size=vocab_size,
            dflash_config=dict(conv_kernel_size=2, conv_group_size=16, selector_top_k=top_k),
        ),
        attention=DraftAttentionGeometry(8, 4, 64, 64, 64, 10000.0, 2048),
    )

    # Verify _plain8_draft_templates(..., allocate_logits=False) allocates ZERO logit buffers!
    shard0 = TensorParallelShard(0, world_size)
    scratch = DraftScratch.allocate(draft_cfg, shard0, tokens, "meta")
    examples_fused: dict = {}
    tpl_fused = _plain8_draft_templates(
        draft_cfg, shard0, scratch, "meta", examples=examples_fused, allocate_logits=False
    )
    assert tpl_fused.local_logits is None and tpl_fused.gathered_logits is None
    assert "dflash.draft.local_logits" not in examples_fused
    assert "dflash.draft.gathered_logits" not in examples_fused

    # Build TP-sharded Plain8 heads and run fused top-16 + distributed merge across all ranks
    gen = torch.Generator().manual_seed(8080 + world_size)
    x = (torch.randn((tokens, hidden), generator=gen) * 0.3).to(torch.bfloat16)
    w_full = (torch.randn((local_vocab * world_size, hidden), generator=gen) * 0.05).to(torch.bfloat16)
    w_full[vocab_size:] = 0.5  # padded columns with large weights must be masked out

    heads = [
        quantize_bf16_linear_as_plain8(w_full[r * local_vocab : (r + 1) * local_vocab], group_size=128)
        for r in range(world_size)
    ]
    words_per_rank = ((top_k * 4 + 63) // 64) * 64 // 2
    assert words_per_rank == 32

    packets = []
    for r in range(world_size):
        vo = torch.tensor(r * local_vocab, dtype=torch.int32)
        op = Plain8VocabularyShortlist(
            x, heads[r], vo, vocab_size=vocab_size, multiplier=0.5, softcap=15.0, session=None, name=f"r{r}"
        ).functional(session=None)
        lv, li = op(x)
        packets.append(torch.cat((lv.view(torch.int32), li), dim=-1).view(torch.bfloat16))
    gathered_packet = torch.cat(packets, dim=-1)

    def build_forward(rank: int):
        draft = object.__new__(Plain8PreparedDraft)
        draft.shortlist_output = True
        draft.fused_plain8_shortlist = True
        draft.top_k = top_k
        draft.world_size = world_size
        draft.block_size = block
        draft.vocabulary_size = vocab_size
        draft.vocab_offset = torch.tensor(rank * local_vocab, dtype=torch.int32)
        draft.shortlist_cols = words_per_rank * 2
        draft.head = Plain8VocabularyShortlist(
            x,
            heads[rank],
            draft.vocab_offset,
            vocab_size=vocab_size,
            multiplier=0.5,
            softcap=15.0,
            session=None,
            name=f"fused.r{rank}",
        ).functional(session=None)
        draft.shortlist_gather = _FixedGather(gathered_packet)
        out_u = torch.empty((batch, block, top_k), dtype=torch.float32)
        out_i = torch.empty((batch, block, top_k), dtype=torch.int64)
        return _FusedShortlistForward(draft, x, out_u, out_i), (out_u, out_i)

    forwards = [build_forward(r) for r in range(world_size)]
    compiled_fn = torch.compile(
        _execute,
        backend=lambda graph, inputs: GraphModuleSerializableCallable(graph),
        fullgraph=True,
        dynamic=False,
    )
    if hasattr(compiled_fn, "aot_compile"):
        compiled = compiled_fn.aot_compile(((forwards[0][0],), {}))
        for rank, (fwd, _) in enumerate(forwards):
            assert compiled.guard_check(fwd), f"AOT guard failed on TP{world_size} rank {rank}"
            compiled(fwd)
    else:
        # On PyTorch builds where torch.compile returns a plain callable without .aot_compile,
        # verify fullgraph=True compiles ONCE and reuses the exact single graph across all ranks.
        from torch._dynamo.testing import CompileCounter

        torch._dynamo.reset()
        counter = CompileCounter()
        compiled = torch.compile(_execute, backend=counter, fullgraph=True, dynamic=False)
        for fwd, _ in forwards:
            compiled(fwd)
        assert counter.frame_count == 1, (
            f"expected 1 rank-invariant compiled graph across TP{world_size}, got {counter.frame_count}"
        )

    u0, i0 = forwards[0][1]
    for rank in range(1, world_size):
        ur, ir = forwards[rank][1]
        assert torch.equal(u0, ur) and torch.equal(i0, ir)

    # Verify exact parity against full-vocab dequantized Plain8 reference
    unpacked_w, unpacked_s = zip(*(unpack_plain8_reference(h.w_packed, h.s_packed) for h in heads))
    full_w_i8 = torch.cat(unpacked_w, dim=0)[:vocab_size]
    full_s_f16 = torch.cat(unpacked_s, dim=0)[:vocab_size]
    ref_logits = plain8_linear_reference(x, full_w_i8, full_s_f16, out_dtype=torch.float32)
    ref_scores = torch.tanh((ref_logits * 0.5) / 15.0) * 15.0
    ref_u, _ = ref_scores.topk(top_k, dim=-1, sorted=True)

    got_u, order = u0.view(tokens, top_k).sort(dim=-1, descending=True)
    got_i = i0.view(tokens, top_k).gather(-1, order)
    torch.testing.assert_close(got_u, ref_u, rtol=0.0, atol=1e-5)
    for row in range(tokens):
        assert len(set(got_i[row].tolist())) == top_k
        assert int(got_i[row].min()) >= 0 and int(got_i[row].max()) < vocab_size


def test_resolve_lm_head_quantization_and_parallel_draft_validation() -> None:
    _ensure_transformers_qwen3_stub_if_missing()
    from hyperflare_recipes.components.parallel_draft import PreparedParallelDraftRound
    from hyperflare_recipes.recipes.qwen38.dflash import resolve_lm_head_quantization

    dummy_rt = object()
    assert resolve_lm_head_quantization(lm_head_quantization="plain8", vocabulary_runtime=dummy_rt) == (
        "plain8_shared",
        128,
    )
    assert resolve_lm_head_quantization(lm_head_quantization="plain8_row", vocabulary_runtime=dummy_rt) == (
        "plain8_shared",
        -1,
    )
    # Without vocabulary_runtime (TP1), shared gracefully downgrades to draft-only so decoder.py stays valid.
    assert resolve_lm_head_quantization(lm_head_quantization="plain8", vocabulary_runtime=None) == (
        "plain8_draft",
        128,
    )
    assert resolve_lm_head_quantization(draft_head_quantization="plain8_row") == ("plain8_draft", -1)
    assert resolve_lm_head_quantization(lm_head_quantization="bf16") == ("bf16", 128)
    with pytest.raises(ValueError):
        resolve_lm_head_quantization(lm_head_quantization="invalid_algo")

    # PreparedParallelDraftRound rejects fused_plain8_shortlist when shortlist_output=False.
    from ignition.components.sampling import DeviceRequestState

    round_obj = object.__new__(PreparedParallelDraftRound)
    round_obj.operations = None
    round_obj.vocabulary_parallel = False
    round_obj.batch, round_obj.width = 1, 2
    round_obj.generate_proposals = True
    round_obj.proposal_only = True
    round_obj.draft = SimpleNamespace(
        shortlist_output=False,
        fused_plain8_shortlist=True,
        logit_shape=(2, 64),
        logit_dtype=torch.float32,
    )
    round_obj.selector = None
    round_obj.shortlisted_selector = None
    round_obj.markov = None
    round_obj.logits = torch.zeros((1, 1, 64), dtype=torch.float32)
    round_obj.drafts = torch.zeros((1, 1), dtype=torch.int64)
    round_obj.seed = torch.zeros(1, dtype=torch.int64)
    round_obj.offset = torch.zeros(1, dtype=torch.int64)
    round_obj.sampled = torch.zeros(1, dtype=torch.int64)
    round_obj.owner = SimpleNamespace(
        requests=DeviceRequestState.allocate("cpu", vocab_size=64, capacity=1),
        inputs=SimpleNamespace(
            row_slot_ids=torch.zeros(1, dtype=torch.int32),
            row_generations=torch.zeros(1, dtype=torch.int64),
            live_rows=torch.ones(1, dtype=torch.int32),
            query_lengths=torch.ones(1, dtype=torch.int32),
        ),
        weights=SimpleNamespace(draft=SimpleNamespace()),
        block_proposal_broadcast=False,
        markov_runtime=None,
    )
    with pytest.raises(ValueError, match="fused Plain8 shortlist"):
        round_obj.prepare()


# ---------------------------------------------------------------------------
# 6. Offline Quantizer (`tools/quantize_qwen4_hx6.py`) Plain8 lm_head Support
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode,expected_gs", [("none", None), ("plain8", 128), ("plain8_row", -1)])
def test_quantize_qwen4_hx6_plain8_lm_head_config_and_tensor(mode: str, expected_gs: int | None) -> None:
    mod = _load_quantizer_module()

    cfg = mod.build_quantization_config(lm_head_quantization=mode)
    ql = cfg["quantized_layers"]
    if mode == "none":
        assert len(ql) == 320 and "lm_head" not in ql
    else:
        assert len(ql) == 321 and "lm_head" in ql
        assert ql["lm_head"] == {
            "quant_algo": "PLAIN8",
            "group_size": expected_gs,
            "rht_block_size": 1,
        }

        gen = torch.Generator().manual_seed(1234 + (1 if expected_gs == -1 else 0))
        w = (torch.randn((64, 512), generator=gen) * 0.04).to(torch.bfloat16)
        q_i8, s_f16, sig, err = mod.quantize_plain8_tensor(
            w, group_size=expected_gs, mse_grid=True, device=torch.device("cpu")
        )
        assert q_i8.dtype == torch.int8 and tuple(q_i8.shape) == (64, 512)
        expected_cols = 1 if expected_gs == -1 else 512 // expected_gs
        assert s_f16.dtype == torch.float16 and tuple(s_f16.shape) == (64, expected_cols)
        assert int(q_i8.amin().item()) >= -127 and int(q_i8.amax().item()) <= 127
        sqnr = 10.0 * math.log10(sig / err)
        assert sqnr > (42.0 if expected_gs == 128 else 38.0)

        # Verify zero Hadamard rotation: direct unrotated dequantization matches reference.
        deq = dequantize_plain8_torch(q_i8, s_f16)
        assert abs(_sqnr_db(w.float(), deq) - sqnr) < 1e-4


# ---------------------------------------------------------------------------
# 7. SM89 CUDA Silicon Parity & Graph Capture (Auto-Skipped Without SM89 GPU)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("group_size", [128, -1])
def test_sm89_cuda_plain8_repack_and_online_quantize_parity(group_size: int) -> None:
    device = _require_sm89()
    gen = torch.Generator().manual_seed(42)
    n, k = 256, 2048
    w_bf16 = (torch.randn((n, k), generator=gen) * 0.04).to(device=device, dtype=torch.bfloat16)

    # Compare GPU repack kernel against pure-PyTorch reference
    w_i8_cpu, s_f16_cpu = quantize_plain8_torch(w_bf16.cpu(), group_size=group_size, mse_grid=False)
    ref_wp, ref_sp = repack_plain8_reference(w_i8_cpu, s_f16_cpu)
    gpu_wp, gpu_sp = prepare_plain8_linear_weight(w_i8_cpu.to(device), s_f16_cpu.to(device))
    assert torch.equal(gpu_wp.cpu(), ref_wp)
    assert torch.equal(gpu_sp.cpu(), ref_sp)

    # Compare fused GPU BF16 -> Plain8 quantize+repack kernel against CPU quantizer
    fused_wp, fused_sp = quantize_bf16_to_plain8_weight(w_bf16, group_size=group_size)
    u_w, u_s = unpack_plain8_reference(fused_wp.cpu(), fused_sp.cpu())
    deq_gpu = dequantize_plain8_torch(u_w, u_s)
    deq_ref = dequantize_plain8_torch(w_i8_cpu, s_f16_cpu)
    torch.testing.assert_close(deq_gpu, deq_ref, rtol=1e-2, atol=2e-3)


@pytest.mark.parametrize("group_size", [128, -1])
@pytest.mark.parametrize("m", [1, 4, 8, 9, 16, 32, 64, 128, 256])
def test_sm89_cuda_plain8_linear_all_regimes_parity(group_size: int, m: int) -> None:
    device = _require_sm89()
    torch.manual_seed(100 + m)
    k, n = 2048, 3072
    x = (torch.randn((m, k), device=device) * 0.25).to(torch.bfloat16)
    w_bf16 = (torch.randn((n, k), device=device) * 0.03).to(torch.bfloat16)

    w_packed, s_packed = quantize_bf16_to_plain8_weight(w_bf16, group_size=group_size)
    out = torch.empty((m, n), device=device, dtype=torch.bfloat16)
    ws = torch.empty(plain8_linear_workspace_bytes(m, k, n), device=device, dtype=torch.uint8)
    plain8_linear_out(x, w_packed, s_packed, out, ws)
    torch.cuda.synchronize()

    w_i8, s_f16 = unpack_plain8_reference(w_packed.cpu(), s_packed.cpu())
    ref = plain8_linear_reference(x.cpu(), w_i8, s_f16, out_dtype=torch.float32)
    # W8A16 (M<=8) is near BF16 exact; W8A8 (M>=9) quantizes activations dynamically to INT8.
    tol = 2e-2 if m <= 8 else 6e-2
    torch.testing.assert_close(out.cpu().float(), ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("n_shard,vocab_offset", [(124_160, 0), (62_080, 62_080)])
@pytest.mark.parametrize("m", [1, 8, 16, 128])
def test_sm89_cuda_fused_lmhead_topk16_tp2_tp4_and_cudagraph(n_shard: int, vocab_offset: int, m: int) -> None:
    device = _require_sm89()
    torch.manual_seed(700 + m)
    k = 2048
    vocab_size = 248_320
    x = (torch.randn((m, k), device=device) * 0.2).to(torch.bfloat16)
    w_bf16 = (torch.randn((n_shard, k), device=device) * 0.03).to(torch.bfloat16)

    w_packed, s_packed = quantize_bf16_to_plain8_weight(w_bf16, group_size=128)
    vo = torch.tensor(vocab_offset, dtype=torch.int32, device=device)
    out_vals = torch.empty((m, 16), device=device, dtype=torch.float32)
    out_ids = torch.empty((m, 16), device=device, dtype=torch.int32)
    ws = torch.empty(hx_plain8_lmhead_topk16_workspace_bytes(m, k, n_shard), device=device, dtype=torch.uint8)

    # Warmup + capture in CUDA graph
    hx_plain8_lmhead_topk16_sm89(
        x, w_packed, s_packed, vo, out_vals, out_ids, ws, vocab_size=vocab_size, multiplier=1.0, softcap=20.0
    )
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hx_plain8_lmhead_topk16_sm89(
            x, w_packed, s_packed, vo, out_vals, out_ids, ws, vocab_size=vocab_size, multiplier=1.0, softcap=20.0
        )
    out_vals.zero_()
    out_ids.fill_(-1)
    before = torch.cuda.memory_stats()["allocation.all.allocated"]
    g.replay()
    torch.cuda.synchronize()
    assert torch.cuda.memory_stats()["allocation.all.allocated"] == before
    g.reset()

    # Check against full plain8_linear_out top-16 on GPU
    full_out = torch.empty((m, n_shard), device=device, dtype=torch.bfloat16)
    ws_lin = torch.empty(plain8_linear_workspace_bytes(m, k, n_shard), device=device, dtype=torch.uint8)
    plain8_linear_out(x, w_packed, s_packed, full_out, ws_lin)
    torch.cuda.synchronize()
    ref_scores = torch.tanh(full_out.float() / 20.0) * 20.0
    ref_vals, ref_pos = ref_scores.topk(16, dim=-1, sorted=True)
    got_vals, order = out_vals.sort(dim=-1, descending=True)
    got_ids = out_ids.gather(-1, order)
    torch.testing.assert_close(got_vals.cpu(), ref_vals.cpu(), rtol=1e-2, atol=2e-2)
    for row in range(m):
        assert len(set(got_ids[row].tolist())) == 16
        assert int(got_ids[row].min()) >= vocab_offset
        assert int(got_ids[row].max()) < vocab_offset + n_shard
