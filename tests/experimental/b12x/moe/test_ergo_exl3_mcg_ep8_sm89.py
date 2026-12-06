"""Real-weight parity, 3-tier Elastic VMM v2, and CUDA Graph tests for SM89 ExLlamaV3 `mcg` EP8 MoE kernels.

Targets Mia-AiLab/Ergo-1.1T-EXL3-4x-DGX-Sparks:
  - codebook = "mcg" (0xCBAC1FED), out_scales = "always"
  - asymmetric up_proj = 2 bpw (8 MiB/expert), down_proj = 3 bpw (12 MiB/expert)
  - unified Elastic VMM v2 slab = 20 MiB/slot (exact 10x 2 MiB CUDA VMM alignment)
  - shared per-layer F16 up_proj.suh (bit-identical across all 256 experts in every layer)
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
    ERGO_RMS_EPS,
    PreparedExlr8Ep8RoutedExperts,
    decode_tiles_gpu,
    pack_exl3_elastic_slab,
    repack_exl3_trellis_down,
    repack_exl3_trellis_up,
    run_exlr8_ep8_moe,
)
from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89.ergo_exlr8_ep8_sm89 import (
    select_default_plan,
)

_MIA_MODEL_DIR_ENV = os.environ.get("ERGO_MIA_EXL3_MODEL_DIR", "").strip()
MIA_MODEL_DIR = Path(_MIA_MODEL_DIR_ENV) if _MIA_MODEL_DIR_ENV else None


def _require_sm89() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"requires SM89 GPU, got SM{cap[0]}{cap[1]}")


def _require_sm89_and_mia_weights() -> None:
    _require_sm89()
    if MIA_MODEL_DIR is None or not (MIA_MODEL_DIR / "model-experts-01.safetensors").is_file():
        pytest.skip("set ERGO_MIA_EXL3_MODEL_DIR to run real-weight Mia-AiLab EXL3 tests")


def _build_mcg_fp16_lut_exact(device: torch.device) -> torch.Tensor:
    """Exact 65536-entry MCG (0xCBAC1FED) FP16 LUT matching PTX (mul + lop3 + add.rn.f16x2)."""
    idx = np.arange(65536, dtype=np.uint64)
    val = ((idx * np.uint64(0xCBAC1FED)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    val = (val & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (val & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = ((val >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    lut_f16 = (lo + hi).astype(np.float16)
    return torch.from_numpy(lut_f16).to(device=device, dtype=torch.float32)


def _build_mul1_e4m3_lut_exact(device: torch.device) -> torch.Tensor:
    states = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
    acc = (bsum + 0x6400).to(torch.int16).view(torch.float16)
    kinv = torch.tensor(0x1EEE, dtype=torch.int16, device=device).view(torch.float16)
    kbias = torch.tensor(0xC931 - 0x10000, dtype=torch.int16, device=device).view(torch.float16)
    reconstructed = (acc.double() * kinv.double() + kbias.double()).to(torch.float16)
    return reconstructed.to(torch.float8_e4m3fn).float()


def _hadamard128(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(128.0)).to(device=device, dtype=torch.float32)


def _decode_tiles_ref(tiles_u32: torch.Tensor, bits: int, lut: torch.Tensor) -> torch.Tensor:
    """Reference tile decoder returning [n_tiles, 16_n, 16_k] float32."""
    dev = tiles_u32.device
    n_tiles = int(tiles_u32.shape[0])
    ring_u32 = 8 * bits
    words = tiles_u32.to(torch.int64) & 0xFFFFFFFF

    fw, lw, sh, ns, ks = [], [], [], [], []
    for lane in range(32):
        g = lane >> 2
        t = lane & 3
        k_list = (2 * t, 2 * t + 1, 2 * t + 8, 2 * t + 9)
        for w in range(8):
            end_bit = (lane * 8 + w + 257) * bits
            start_bit = end_bit - 16
            fw.append((start_bit // 32) % ring_u32)
            lw.append(((end_bit - 1) // 32) % ring_u32)
            sh.append(((end_bit - 1) // 32 + 1) * 32 - end_bit)
            ns.append(g + (8 if w >= 4 else 0))
            ks.append(k_list[w % 4])
    fw_t = torch.tensor(fw, dtype=torch.long, device=dev)
    lw_t = torch.tensor(lw, dtype=torch.long, device=dev)
    sh_t = torch.tensor(sh, dtype=torch.int64, device=dev)
    ns_t = torch.tensor(ns, dtype=torch.long, device=dev)
    ks_t = torch.tensor(ks, dtype=torch.long, device=dev)

    win = (((words[:, fw_t] << 32) | words[:, lw_t]) >> sh_t.unsqueeze(0)) & 0xFFFF
    tiles = torch.empty((n_tiles, 16, 16), dtype=torch.float32, device=dev)
    tiles[:, ns_t, ks_t] = lut[win]
    return tiles


def _load_mia_layer1_ep8(device: torch.device, n_experts: int = 8) -> SimpleNamespace:
    """Load real Mia-AiLab Layer 1 Experts 0..n_experts-1 + real expert_output_norm.scale."""
    from safetensors import safe_open

    assert MIA_MODEL_DIR is not None
    exp_path = MIA_MODEL_DIR / "model-experts-01.safetensors"
    dense_path = MIA_MODEL_DIR / "model-dense-00003-of-00011.safetensors"

    up_bytes = 4096 * 8192 * 2 // 8  # 8 MiB
    dn_bytes = 8192 * 4096 * 3 // 8  # 12 MiB
    w_up_list, w_dn_list, slab_list = [], [], []
    svh_up_list, suh_dn_list, svh_dn_list = [], [], []
    suh_in = None

    with safe_open(str(exp_path), framework="pt") as f:
        for e in range(n_experts):
            up_t = f.get_tensor(f"model.layers.1.mlp.experts.{e}.up_proj.trellis")
            dn_t = f.get_tensor(f"model.layers.1.mlp.experts.{e}.down_proj.trellis")
            u_su = f.get_tensor(f"model.layers.1.mlp.experts.{e}.up_proj.suh")
            if suh_in is None:
                suh_in = u_su.to(device=device, dtype=torch.float16).contiguous()
            else:
                assert torch.equal(suh_in.cpu(), u_su)
            svh_up_list.append(f.get_tensor(f"model.layers.1.mlp.experts.{e}.up_proj.svh"))
            suh_dn_list.append(f.get_tensor(f"model.layers.1.mlp.experts.{e}.down_proj.suh"))
            svh_dn_list.append(f.get_tensor(f"model.layers.1.mlp.experts.{e}.down_proj.svh"))
            up_pk = repack_exl3_trellis_up(up_t)
            dn_pk = repack_exl3_trellis_down(dn_t)
            assert up_pk.numel() == up_bytes and dn_pk.numel() == dn_bytes
            w_up_list.append(up_pk)
            w_dn_list.append(dn_pk)
            slab_list.append(torch.cat((up_pk, dn_pk), dim=0))

    with safe_open(str(dense_path), framework="pt") as f:
        out_norm = f.get_tensor("layers.1.feed_forward.expert_output_norm.scale")[:n_experts].to(
            device=device, dtype=torch.float32
        ).contiguous()

    w_up = torch.stack(w_up_list, dim=0).to(device=device).contiguous()
    w_dn = torch.stack(w_dn_list, dim=0).to(device=device).contiguous()
    w_slab_cpu = torch.stack(slab_list, dim=0).contiguous()
    svh_up = torch.stack(svh_up_list, dim=0).to(device=device, dtype=torch.float16).contiguous()
    suh_dn = torch.stack(suh_dn_list, dim=0).to(device=device, dtype=torch.float16).contiguous()
    svh_dn = torch.stack(svh_dn_list, dim=0).to(device=device, dtype=torch.float16).contiguous()
    global_to_local = torch.full((256,), -1, dtype=torch.int32, device=device)
    global_to_local[:n_experts] = torch.arange(n_experts, dtype=torch.int32, device=device)

    return SimpleNamespace(
        codebook="mcg",
        bits=2,
        bits_up=2,
        bits_dn=3,
        w_up=w_up,
        w_dn=w_dn,
        w_slab_cpu=w_slab_cpu,
        suh_in=suh_in,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
    )


def _dequant_mia_expert_ref(w: SimpleNamespace, e: int, lut: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dev = w.w_up.device
    H128 = _hadamard128(dev)

    up_u32 = w.w_up[e].view(torch.int32).reshape(-1, 8 * 2)
    t_up = _decode_tiles_ref(up_u32, 2, lut).reshape(32, 64, 8, 8, 16, 16)
    t_up = t_up.permute(0, 1, 3, 4, 2, 5).reshape(32, 64, 128, 128)
    w_up = torch.einsum("ij,abjk,kl->abil", H128, t_up, H128)
    w_up = w_up.permute(1, 3, 0, 2).reshape(8192, 4096)
    w_up = w.suh_in.float()[:, None] * w_up * w.svh_up[e].float()[None, :]

    dn_u32 = w.w_dn[e].view(torch.int32).reshape(-1, 8 * 3)
    t_dn = _decode_tiles_ref(dn_u32, 3, lut).reshape(32, 64, 8, 8, 16, 16)
    t_dn = t_dn.permute(0, 1, 3, 4, 2, 5).reshape(32, 64, 128, 128)
    w_dn = torch.einsum("ij,abjk,kl->abil", H128, t_dn, H128)
    w_dn = w_dn.permute(0, 3, 1, 2).reshape(4096, 8192)
    w_dn = w.suh_dn[e].float()[:, None] * w_dn * w.svh_dn[e].float()[None, :]
    return w_up, w_dn


def _reference_mia_ep8_fp32(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w: SimpleNamespace,
    lut: torch.Tensor,
    *,
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]],
    valid_tokens: int | None = None,
    shared_partial: torch.Tensor | None = None,
    eps: float = ERGO_RMS_EPS,
    extra_scale: float = 1.0,
) -> torch.Tensor:
    T, H = hidden.shape
    n_tok = T if valid_tokens is None else min(T, valid_tokens)
    out = torch.zeros((T, H), dtype=torch.float32, device=hidden.device)
    g2l = w.global_to_local.cpu().tolist()
    ids_cpu = topk_ids.cpu().tolist()
    wt_cpu = topk_weights.cpu().tolist()

    by_exp: dict[int, list[tuple[int, float]]] = {}
    for t in range(n_tok):
        for k in range(topk_ids.shape[1]):
            ge = ids_cpu[t][k]
            le = g2l[ge] if ge >= 0 else -1
            if le >= 0:
                by_exp.setdefault(le, []).append((t, wt_cpu[t][k] * extra_scale))

    x_f32 = hidden.float()
    for le, items in by_exp.items():
        if le not in dequant_cache:
            dequant_cache[le] = _dequant_mia_expert_ref(w, le, lut)
        w_up, w_dn = dequant_cache[le]
        tok_idx = torch.tensor([it[0] for it in items], dtype=torch.long, device=hidden.device)
        scales = torch.tensor([it[1] for it in items], dtype=torch.float32, device=hidden.device)
        x_sel = x_f32[tok_idx]
        h_up = x_sel @ w_up
        act = torch.relu(h_up).square().bfloat16().float()
        y = (act @ w_dn).bfloat16().float()
        rstd = torch.rsqrt(y.square().mean(dim=-1, keepdim=True) + eps)
        y_norm = (y * rstd * w.out_norm[le][None, :]).bfloat16().float()
        out.index_add_(0, tok_idx, y_norm * scales[:, None])

    if shared_partial is not None and n_tok > 0:
        out[:n_tok] += shared_partial[:n_tok].float()
    return out.bfloat16().float()


def _metrics(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float, float]:
    a = actual.float()
    r = ref.float()
    cos = float(((a * r).sum() / (a.norm() * r.norm() + 1e-30)).item())
    rel_l2 = float(((a - r).norm() / (r.norm() + 1e-30)).item())
    max_abs = float((a - r).abs().max().item())
    return cos, rel_l2, max_abs


@pytest.mark.parametrize("proj,bits", [("up_proj", 2), ("down_proj", 3)])
def test_mcg_tile_decoder_bit_exact_real_weights(proj: str, bits: int) -> None:
    """Verify exact 0.0 diff on 4,096 real Mia-AiLab MCG tiles (both exact FP16 and E4M3 P16/MMA)."""
    _require_sm89_and_mia_weights()
    from safetensors import safe_open

    assert MIA_MODEL_DIR is not None
    dev = torch.device("cuda:0")
    exp_path = MIA_MODEL_DIR / "model-experts-01.safetensors"
    with safe_open(str(exp_path), framework="pt") as f:
        trellis = f.get_tensor(f"model.layers.1.mlp.experts.0.{proj}.trellis")
    tiles_u32 = trellis.contiguous().view(torch.int32).reshape(-1, 8 * bits)[:4096].to(dev)
    assert tiles_u32.shape == (4096, 8 * bits)

    lut_f16 = _build_mcg_fp16_lut_exact(dev)
    lut_e4m3 = lut_f16.to(torch.float16).to(torch.float8_e4m3fn).float()

    ref_f16 = _decode_tiles_ref(tiles_u32, bits, lut_f16)
    ref_e4m3 = _decode_tiles_ref(tiles_u32, bits, lut_e4m3)

    out_fp16, out_c4, out_mma = decode_tiles_gpu(tiles_u32, bits, codebook="mcg")
    d_fp16 = float((out_fp16 - ref_f16).abs().max().item())
    d_c4 = float((out_c4 - ref_e4m3).abs().max().item())
    d_mma = float((out_mma - ref_e4m3).abs().max().item())
    print(f"\n[MCG Bit-Exact {proj} K={bits}, 4096 real tiles] max_abs: fp16={d_fp16:.6g}, p16_e4m3={d_c4:.6g}, mma_e4m3={d_mma:.6g}")
    assert d_fp16 == 0.0, f"MCG FP16 tile mismatch: {d_fp16}"
    assert d_c4 == 0.0, f"MCG P16 E4M3 tile mismatch: {d_c4}"
    assert d_mma == 0.0, f"MCG MMA E4M3 tile mismatch: {d_mma}"


@pytest.mark.parametrize("bits", [2, 3])
def test_mul1_tile_decoder_regression_zero_diff(bits: int) -> None:
    """Confirm mul1 codebook stays 100% bit-exact (0.0 diff) after MCG/Elastic extension."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability(0) != (8, 9):
        pytest.skip("requires SM89 GPU")
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(42 + bits)
    tiles_u32 = torch.randint(-(1 << 31), (1 << 31) - 1, (1024, 8 * bits), dtype=torch.int32, device=dev, generator=g)
    lut = _build_mul1_e4m3_lut_exact(dev)
    ref = _decode_tiles_ref(tiles_u32, bits, lut)
    out_fp16, out_c4, out_mma = decode_tiles_gpu(tiles_u32, bits, codebook="mul1")
    assert float((out_fp16 - ref).abs().max().item()) == 0.0
    assert float((out_c4 - ref).abs().max().item()) == 0.0
    assert float((out_mma - ref).abs().max().item()) == 0.0


def test_mia_exl3_asymmetric_k2k3_real_weights_all_modes() -> None:
    """Verify real Mia-AiLab Layer 1 asymmetric <K_up=2, K_dn=3> MCG parity across decode & prefill."""
    _require_sm89_and_mia_weights()
    dev = torch.device("cuda:0")
    n_exp = 8
    w = _load_mia_layer1_ep8(dev, n_experts=n_exp)
    lut = _build_mcg_fp16_lut_exact(dev)
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    torch.manual_seed(2026)
    cases = [
        # (T, mode, bm, br, ku, kd, min_cos, max_rl2)
        (1,     "dec_fp16",       16,  1, 1, 1, 0.99990, 0.015),
        (1,     "dec_fp16",       16,  1, 8, 4, 0.99990, 0.015),
        (1,     "dec_fp8",        16,  1, 8, 4, 0.99600, 0.100),
        (4,     "dec_fp16",       16,  1, 4, 2, 0.99990, 0.015),
        (4,     "dec_fp16",       16,  2, 1, 1, 0.99990, 0.015),
        (4,     "dec_fp8",        16,  1, 4, 2, 0.99600, 0.100),
        (8,     "dec_fp16",       16,  1, 8, 4, 0.99990, 0.015),
        (16,    "dec_fp16",       16,  1, 4, 4, 0.99990, 0.015),
        (16,    "dec_fp8",        16,  1, 1, 1, 0.99600, 0.100),
        (32,    "dec_fp16",       16,  2, 1, 1, 0.99990, 0.015),
        (32,    "dec_fp8",        16,  2, 1, 1, 0.99600, 0.100),
        (64,    "dec_fp16",       16,  1, 4, 2, 0.99990, 0.015),
        (64,    "dec_fp8",        16,  1, 4, 2, 0.99600, 0.100),
        (128,   "dec_fp8",        16,  1, 4, 2, 0.99600, 0.100),
        (512,   "dec_fp8",        16,  2, 1, 1, 0.99600, 0.100),
        (512,   "prefill_f32acc", 64,  1, 1, 1, 0.99600, 0.100),
        (512,   "prefill_f16acc", 64,  1, 1, 1, 0.99500, 0.110),
        (512,   "prefill_f32acc", 128, 1, 1, 1, 0.99600, 0.100),
        (512,   "prefill_f16acc", 128, 1, 1, 1, 0.99500, 0.110),
        (4096,  "prefill_f32acc", 256, 1, 1, 1, 0.99600, 0.100),
        (4096,  "prefill_f16acc", 256, 1, 1, 1, 0.99500, 0.110),
        (4096,  "prefill_f32acc", 320, 1, 1, 1, 0.99600, 0.100),
        (4096,  "prefill_f16acc", 320, 1, 1, 1, 0.99500, 0.110),
        (16384, "prefill_f32acc", 320, 1, 1, 1, 0.99600, 0.100),
        (16384, "prefill_f16acc", 320, 1, 1, 1, 0.99500, 0.110),
    ]

    print(f"\n=== Real-Weight Mia-AiLab Layer-1 EP8 Parity (MCG K_up=2/K_dn=3, {n_exp} real experts) ===")
    ref_cache: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for T, mode, bm, br, ku, kd, min_cos, max_rl2 in cases:
        if T not in ref_cache:
            hidden = (torch.randn((T, 8192), device=dev, dtype=torch.float32) * 0.5).bfloat16()
            ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
            ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
            if T >= 4:
                ids[:, 1] = (torch.arange(T, device=dev, dtype=torch.int32) * 3 + 1) % n_exp
                # Avoid duplicate experts on same token
                dup = ids[:, 1] == ids[:, 0]
                ids[dup, 1] = (ids[dup, 0] + 1) % n_exp
            weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
            ref = _reference_mia_ep8_fp32(hidden, ids, weights, w, lut, dequant_cache=dequant_cache)
            ref_cache[T] = (hidden, ids, weights, ref)
        hidden, ids, weights, ref = ref_cache[T]
        out = run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=w.w_up,
            w_dn=w.w_dn,
            suh_in=w.suh_in,
            svh_up=w.svh_up,
            suh_dn=w.suh_dn,
            svh_dn=w.svh_dn,
            out_norm=w.out_norm,
            global_to_local=w.global_to_local,
            bits_up=2,
            bits_dn=3,
            codebook="mcg",
            mode=mode,
            bm=bm,
            br=br,
            ksplit_up=ku,
            ksplit_dn=kd,
        )
        cos, rl2, mabs = _metrics(out, ref)
        print(f"  MCG 2/3 T={T:5d} {mode:14s} bm={bm:3d} br={br} sk={ku}/{kd} | cos={cos:.6f} rel_l2={rl2:.5f} max_abs={mabs:.4f}")
        assert torch.isfinite(out).all(), f"Non-finite output at T={T} {mode}"
        assert cos >= min_cos, f"MCG T={T} {mode}: cos={cos:.6f} < {min_cos}"
        assert rl2 <= max_rl2, f"MCG T={T} {mode}: rel_l2={rl2:.5f} > {max_rl2}"


def test_mia_exl3_elastic_vmm_v2_3tier_and_cuda_graph() -> None:
    """Verify 3-tier Elastic VMM v2 (hot VRAM + VRAM stage slot<=-2 + pinned CPU host slot==-1)
    matches All-VRAM BIT-EXACT (0.0 max_abs), including live active_slots shrink inside CUDA Graph!
    """
    _require_sm89_and_mia_weights()
    dev = torch.device("cuda:0")
    n_exp = 8
    w = _load_mia_layer1_ep8(dev, n_experts=n_exp)
    slab_bytes = 20 * 1024 * 1024
    assert tuple(w.w_slab_cpu.shape) == (n_exp, slab_bytes)

    # Build 3-tier Elastic VMM v2 layout:
    #   - w_slab (VRAM): 5 hot slots holding experts [4, 2, 0, 5, 1] (non-identity slot permutation!)
    #   - w_stage (VRAM): 2 cold-stage slots holding experts [6, 7] (slot = -2, -3)
    #   - w_host (PINNED CPU DRAM zero-copy UVA!): all 8 experts [0..7] (fallback for slot == -1, incl. expert 3!)
    hot_order = [4, 2, 0, 5, 1]
    stage_order = [6, 7]
    w_slab = torch.stack([w.w_slab_cpu[e] for e in hot_order], dim=0).to(device=dev).contiguous()
    w_stage = torch.stack([w.w_slab_cpu[e] for e in stage_order], dim=0).to(device=dev).contiguous()
    w_host = w.w_slab_cpu.pin_memory()

    e2s = torch.full((n_exp,), -1, dtype=torch.int32, device=dev)
    for slot_idx, eid in enumerate(hot_order):
        e2s[eid] = slot_idx
    for st_idx, eid in enumerate(stage_order):
        e2s[eid] = -(st_idx + 2)
    # Expert 3 stays -1 -> read directly via zero-copy PCIe from pinned CPU DRAM w_host[3]!
    assert int(e2s[3].item()) == -1
    active_slots = torch.tensor([len(hot_order)], dtype=torch.int32, device=dev)
    d_counts = torch.zeros((n_exp,), dtype=torch.int32, device=dev)

    torch.manual_seed(999)
    for T, mode, bm in [
        (16, "dec_fp16", 16),
        (16, "dec_fp8", 16),
        (512, "prefill_f32acc", 64),
        (512, "prefill_f16acc", 64),
    ]:
        hidden = (torch.randn((T, 8192), device=dev) * 0.5).bfloat16()
        ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
        # Ensure every local expert 0..7 is hit (hot + staged + pinned-host!)
        ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
        weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)

        out_all_vram = run_exlr8_ep8_moe(
            hidden, ids, weights,
            w_up=w.w_up, w_dn=w.w_dn, suh_in=w.suh_in,
            svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
            out_norm=w.out_norm, global_to_local=w.global_to_local,
            bits_up=2, bits_dn=3, codebook="mcg", mode=mode, bm=bm,
        ).clone()

        out_elastic = run_exlr8_ep8_moe(
            hidden, ids, weights,
            w_slab=w_slab, w_stage=w_stage, w_host=w_host,
            expert_to_slot=e2s, active_slots=active_slots, d_counts=d_counts,
            suh_in=w.suh_in, svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
            out_norm=w.out_norm, global_to_local=w.global_to_local,
            bits_up=2, bits_dn=3, codebook="mcg", mode=mode, bm=bm,
        ).clone()
        torch.cuda.synchronize()
        diff = float((out_elastic.float() - out_all_vram.float()).abs().max().item())
        exp_counts = [T // n_exp] * n_exp
        got_counts = d_counts.cpu().tolist()
        print(f"\n[Elastic 3-Tier {mode:14s} T={T:3d}] max_abs vs All-VRAM={diff:.6g}, d_counts={got_counts}")
        assert diff == 0.0, f"Elastic 3-tier mismatch in {mode}: {diff}"
        assert got_counts == exp_counts, f"d_counts mismatch: {got_counts} vs {exp_counts}"

    # CUDA Graph capture + live active_slots shrink (5 -> 2, forcing slots 2,3,4 -> host DRAM fallback!) + valid_tokens mutation
    T = 16
    hidden = (torch.randn((T, 8192), device=dev) * 0.5).bfloat16()
    ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
    ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
    weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
    vt = torch.tensor([10], dtype=torch.int32, device=dev)
    active_slots.fill_(5)

    ex_elastic = SimpleNamespace(
        codebook="mcg", bits=2, bits_up=2, bits_dn=3,
        w_slab=w_slab, w_stage=w_stage, w_host=w_host,
        expert_to_slot=e2s, active_slots=active_slots,
        suh_in=w.suh_in, svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
    )
    prep = PreparedExlr8Ep8RoutedExperts(hidden, ex_elastic, w.out_norm, ids, mode="dec_fp16", eps=ERGO_RMS_EPS)
    static_out = torch.empty_like(hidden)
    prep(hidden, ids, weights, vt, out_bf16=static_out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prep(hidden, ids, weights, vt, out_bf16=static_out)

    # Replay 1: active_slots=5, vt=10
    g.replay()
    torch.cuda.synchronize()
    ref10 = run_exlr8_ep8_moe(
        hidden, ids, weights, valid_tokens=vt,
        w_up=w.w_up, w_dn=w.w_dn, suh_in=w.suh_in,
        svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
        bits_up=2, bits_dn=3, codebook="mcg", mode="dec_fp16",
    ).clone()
    d1 = float((static_out.float() - ref10.float()).abs().max().item())
    assert d1 == 0.0 and float(static_out[10:].float().abs().max().item()) == 0.0

    # Replay 2: shrink active_slots 5 -> 2 (unmapping slots 2,3,4 dynamically!) and grow vt 10 -> 14
    active_slots.fill_(2)
    vt.fill_(14)
    g.replay()
    torch.cuda.synchronize()
    ref14 = run_exlr8_ep8_moe(
        hidden, ids, weights, valid_tokens=vt,
        w_up=w.w_up, w_dn=w.w_dn, suh_in=w.suh_in,
        svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
        bits_up=2, bits_dn=3, codebook="mcg", mode="dec_fp16",
    ).clone()
    d2 = float((static_out.float() - ref14.float()).abs().max().item())
    assert d2 == 0.0 and float(static_out[14:].float().abs().max().item()) == 0.0
    print(f"[CUDA Graph Elastic Shrink 5->2 + vt 10->14] d1={d1:.6g}, d2={d2:.6g} BIT-EXACT PASS!")


@pytest.mark.parametrize("bits", [2, 3])
def test_mcg_tile_decoder_synthetic_zero_diff(bits: int) -> None:
    """Verify exact 0.0 diff on synthetic MCG (0xCBAC1FED) tiles without external weights."""
    _require_sm89()
    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(1042 + bits)
    tiles_u32 = torch.randint(-(1 << 31), (1 << 31) - 1, (1024, 8 * bits), dtype=torch.int32, device=dev, generator=g)
    lut_f16 = _build_mcg_fp16_lut_exact(dev)
    lut_e4m3 = lut_f16.to(torch.float16).to(torch.float8_e4m3fn).float()

    ref_f16 = _decode_tiles_ref(tiles_u32, bits, lut_f16)
    ref_e4m3 = _decode_tiles_ref(tiles_u32, bits, lut_e4m3)

    out_fp16, out_c4, out_mma = decode_tiles_gpu(tiles_u32, bits, codebook="mcg")
    assert float((out_fp16 - ref_f16).abs().max().item()) == 0.0
    assert float((out_c4 - ref_e4m3).abs().max().item()) == 0.0
    assert float((out_mma - ref_e4m3).abs().max().item()) == 0.0


def test_select_default_plan_mcg_vs_mul1(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify codebook-specific dispatch schedules keep MCG (M-06) and mul1 (v3b) cleanly isolated."""
    monkeypatch.delenv("FLARE_ERGO_EXLR8_DECODE_MODE", raising=False)
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)

    # MCG (asymmetric up=2 / dn=3): T<=9 dec_fp16 (8,4), T<=16 dec_fp16 (4,4),
    # T<=64 dec_fp16 (4,2), 65..128 dec_fp8 (2,2), 129..512 dec_fp8 br=2 (1,1).
    p_mcg_9 = select_default_plan(9, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert (p_mcg_9["mode"], p_mcg_9["ksplit_up"], p_mcg_9["ksplit_dn"]) == ("dec_fp16", 8, 4)
    p_mcg_16 = select_default_plan(16, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert (p_mcg_16["mode"], p_mcg_16["ksplit_up"], p_mcg_16["ksplit_dn"]) == ("dec_fp16", 4, 4)
    p_mcg_64 = select_default_plan(64, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert (p_mcg_64["mode"], p_mcg_64["ksplit_up"], p_mcg_64["ksplit_dn"]) == ("dec_fp16", 4, 2)
    p_mcg_128 = select_default_plan(128, 2, bits_up=2, bits_dn=3, codebook="mcg")
    assert (p_mcg_128["mode"], p_mcg_128["ksplit_up"], p_mcg_128["ksplit_dn"]) == ("dec_fp8", 2, 2)

    # mul1 (K2 and K3): T<=8 dec_fp16 (8,4); T=9..36 K2 dec_fp8 (4,2) / K3 dec_fp16 (8,4); T<=128 dec_fp8 (4,2).
    p_mul1_8 = select_default_plan(8, 2, codebook="mul1")
    assert (p_mul1_8["mode"], p_mul1_8["ksplit_up"], p_mul1_8["ksplit_dn"]) == ("dec_fp16", 8, 4)
    p_mul1_9_k2 = select_default_plan(9, 2, codebook="mul1")
    assert (p_mul1_9_k2["mode"], p_mul1_9_k2["ksplit_up"], p_mul1_9_k2["ksplit_dn"]) == ("dec_fp8", 4, 2)
    p_mul1_9_k3 = select_default_plan(9, 3, codebook="mul1")
    assert (p_mul1_9_k3["mode"], p_mul1_9_k3["ksplit_up"], p_mul1_9_k3["ksplit_dn"]) == ("dec_fp16", 8, 4)
    p_mul1_36_k2 = select_default_plan(36, 2, codebook="mul1")
    assert (p_mul1_36_k2["mode"], p_mul1_36_k2["ksplit_up"], p_mul1_36_k2["ksplit_dn"]) == ("dec_fp8", 4, 2)
    p_mul1_128_k2 = select_default_plan(128, 2, codebook="mul1")
    assert (p_mul1_128_k2["mode"], p_mul1_128_k2["ksplit_up"], p_mul1_128_k2["ksplit_dn"]) == ("dec_fp8", 4, 2)


def test_synthetic_mcg_asymmetric_k2k3_and_3tier_elastic_vmm_cuda_graph() -> None:
    """Synthetic SM89 end-to-end test for asymmetric K2/K3 MCG, 3-tier Elastic VMM v2, and CUDA Graph."""
    _require_sm89()
    dev = torch.device("cuda:0")
    n_exp = 4
    H, I = 8192, 4096
    torch.manual_seed(20261206)

    up_list, dn_list, slab_list = [], [], []
    for _ in range(n_exp):
        up_trellis = torch.randint(-(1 << 15), (1 << 15) - 1, (H // 16, I // 16, 16 * 2), dtype=torch.int16)
        dn_trellis = torch.randint(-(1 << 15), (1 << 15) - 1, (I // 16, H // 16, 16 * 3), dtype=torch.int16)
        up_pk = repack_exl3_trellis_up(up_trellis)
        dn_pk = repack_exl3_trellis_down(dn_trellis)
        slab = pack_exl3_elastic_slab(up_trellis, dn_trellis)
        assert torch.equal(slab, torch.cat((up_pk, dn_pk), dim=0))
        up_list.append(up_pk)
        dn_list.append(dn_pk)
        slab_list.append(slab)

    suh_in = (torch.randint(0, 2, (H,), device=dev).float() * 2.0 - 1.0).to(torch.float16) * 0.5
    svh_up = (torch.randn((n_exp, I), device=dev) * 0.05).to(torch.float16)
    suh_dn = (torch.randint(0, 2, (n_exp, I), device=dev).float() * 2.0 - 1.0).to(torch.float16) * 0.5
    svh_dn = (torch.randn((n_exp, H), device=dev) * 0.05).to(torch.float16)
    out_norm = (torch.ones((n_exp, H), device=dev, dtype=torch.float32) + torch.randn((n_exp, H), device=dev) * 0.05)
    g2l = torch.full((256,), -1, dtype=torch.int32, device=dev)
    g2l[:n_exp] = torch.arange(n_exp, dtype=torch.int32, device=dev)

    w = SimpleNamespace(
        codebook="mcg",
        bits=2,
        bits_up=2,
        bits_dn=3,
        w_up=torch.stack(up_list, dim=0).to(dev).contiguous(),
        w_dn=torch.stack(dn_list, dim=0).to(dev).contiguous(),
        w_slab_cpu=torch.stack(slab_list, dim=0).contiguous(),
        suh_in=suh_in.contiguous(),
        svh_up=svh_up.contiguous(),
        suh_dn=suh_dn.contiguous(),
        svh_dn=svh_dn.contiguous(),
        out_norm=out_norm.contiguous(),
        global_to_local=g2l,
    )

    lut = _build_mcg_fp16_lut_exact(dev)
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for T, mode, bm, ku, kd, min_cos in [
        (8, "dec_fp16", 16, 8, 4, 0.9995),
        (16, "dec_fp8", 16, 2, 2, 0.9940),
        (64, "prefill_f16acc", 64, 1, 1, 0.9930),
        (64, "prefill_f32acc", 64, 1, 1, 0.9940),
    ]:
        hidden = (torch.randn((T, H), device=dev) * 0.5).bfloat16()
        ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
        ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
        weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
        ref = _reference_mia_ep8_fp32(hidden, ids, weights, w, lut, dequant_cache=dequant_cache)
        out = run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=w.w_up,
            w_dn=w.w_dn,
            suh_in=w.suh_in,
            svh_up=w.svh_up,
            suh_dn=w.suh_dn,
            svh_dn=w.svh_dn,
            out_norm=w.out_norm,
            global_to_local=w.global_to_local,
            bits_up=2,
            bits_dn=3,
            codebook="mcg",
            mode=mode,
            bm=bm,
            ksplit_up=ku,
            ksplit_dn=kd,
        )
        cos, _, _ = _metrics(out, ref)
        assert torch.isfinite(out).all()
        assert cos >= min_cos, f"synthetic MCG {mode} T={T}: cos={cos:.6f} < {min_cos}"

    # 3-tier Elastic VMM v2 bit-exactness + CUDA Graph live active_slots shrink (2 -> 1)
    # Hot VRAM slots: [2, 0], cold stage slot (-2): [1], pinned CPU host fallback (-1): [3]
    w_slab = torch.stack([w.w_slab_cpu[2], w.w_slab_cpu[0]], dim=0).to(dev).contiguous()
    w_stage = w.w_slab_cpu[1:2].to(dev).contiguous()
    w_host = w.w_slab_cpu.pin_memory()
    e2s = torch.tensor([1, -2, 0, -1], dtype=torch.int32, device=dev)
    active_slots = torch.tensor([2], dtype=torch.int32, device=dev)

    T = 16
    hidden = (torch.randn((T, H), device=dev) * 0.5).bfloat16()
    ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
    ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
    weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
    vt = torch.tensor([10], dtype=torch.int32, device=dev)

    ex_elastic = SimpleNamespace(
        codebook="mcg", bits=2, bits_up=2, bits_dn=3,
        w_slab=w_slab, w_stage=w_stage, w_host=w_host,
        expert_to_slot=e2s, active_slots=active_slots,
        suh_in=w.suh_in, svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
    )
    prep = PreparedExlr8Ep8RoutedExperts(hidden, ex_elastic, w.out_norm, ids, mode="dec_fp16", eps=ERGO_RMS_EPS)
    static_out = torch.empty_like(hidden)
    prep(hidden, ids, weights, vt, out_bf16=static_out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prep(hidden, ids, weights, vt, out_bf16=static_out)

    g.replay()
    torch.cuda.synchronize()
    ref10 = run_exlr8_ep8_moe(
        hidden, ids, weights, valid_tokens=vt,
        w_up=w.w_up, w_dn=w.w_dn, suh_in=w.suh_in,
        svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
        bits_up=2, bits_dn=3, codebook="mcg", mode="dec_fp16",
    ).clone()
    assert float((static_out.float() - ref10.float()).abs().max().item()) == 0.0
    assert float(static_out[10:].float().abs().max().item()) == 0.0

    active_slots.fill_(1)
    vt.fill_(14)
    g.replay()
    torch.cuda.synchronize()
    ref14 = run_exlr8_ep8_moe(
        hidden, ids, weights, valid_tokens=vt,
        w_up=w.w_up, w_dn=w.w_dn, suh_in=w.suh_in,
        svh_up=w.svh_up, suh_dn=w.suh_dn, svh_dn=w.svh_dn,
        out_norm=w.out_norm, global_to_local=w.global_to_local,
        bits_up=2, bits_dn=3, codebook="mcg", mode="dec_fp16",
    ).clone()
    assert float((static_out.float() - ref14.float()).abs().max().item()) == 0.0
    assert float(static_out[14:].float().abs().max().item()) == 0.0
