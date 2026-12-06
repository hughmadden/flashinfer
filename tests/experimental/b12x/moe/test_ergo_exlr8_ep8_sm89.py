"""Real-weight parity and CUDA Graph tests for SM89 EXLR8-V2 `mul1` EP8 MoE kernels."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
    ERGO_RMS_EPS,
    Exlr8Ep8Workspace,
    PreparedExlr8Ep8RoutedExperts,
    build_shared_static_tasks,
    decode_tiles_gpu,
    run_exlr8_ep8_moe,
    run_exlr8_shared_mlp,
    select_shared_plan,
)

_EXLR8_MODEL_DIR_ENV = os.environ.get("ERGO_EXLR8_MODEL_DIR", "").strip()
MODEL_DIR = Path(_EXLR8_MODEL_DIR_ENV) if _EXLR8_MODEL_DIR_ENV else None


def _require_sm89() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"requires SM89 GPU, got SM{cap[0]}{cap[1]}")


def _require_sm89_and_weights() -> None:
    _require_sm89()
    if MODEL_DIR is None or not (MODEL_DIR / "experts" / "exlr8-layer-001.index.safetensors").is_file():
        pytest.skip("set ERGO_EXLR8_MODEL_DIR to run real-weight EXLR8 tests")


def _build_mul1_e4m3_lut_exact(device: torch.device) -> torch.Tensor:
    """Exact 65536-entry LUT matching mul1 PTX (0x83DCD12D, acc=0x6400, kinv=0x1eee, kbias=0xc931)."""
    states = torch.arange(65536, dtype=torch.int64, device=device)
    prod = (states * 0x83DCD12D) & 0xFFFFFFFF
    bsum = (prod & 0xFF) + ((prod >> 8) & 0xFF) + ((prod >> 16) & 0xFF) + ((prod >> 24) & 0xFF)
    acc = (bsum + 0x6400).to(torch.int16).view(torch.float16)
    kinv = torch.tensor(0x1EEE, dtype=torch.int16, device=device).view(torch.float16)
    kbias = torch.tensor(0xC931 - 0x10000, dtype=torch.int16, device=device).view(torch.float16)
    # PTX fma.rn.f16x2 rounds once from infinite-precision a*b+c to fp16 -> double arithmetic matches!
    reconstructed = (acc.double() * kinv.double() + kbias.double()).to(torch.float16)
    return reconstructed.to(torch.float8_e4m3fn).float()


def _hadamard128(device: torch.device) -> torch.Tensor:
    h = torch.ones((1, 1), dtype=torch.float64)
    while h.shape[0] < 128:
        h = torch.cat((torch.cat((h, h), dim=1), torch.cat((h, -h), dim=1)), dim=0)
    return (h / math.sqrt(128.0)).to(device=device, dtype=torch.float32)


def _decode_tiles_ref(tiles_u32: torch.Tensor, bits: int) -> torch.Tensor:
    """Reference tile decoder returning [n_tiles, 16_n, 16_k] float32."""
    dev = tiles_u32.device
    lut = _build_mul1_e4m3_lut_exact(dev)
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


def _load_real_layer1_ep8_rank0(bits: int, device: torch.device, n_experts: int = 32) -> SimpleNamespace:
    """Load real Layer 1 rank-0 EP8 experts (0..n_experts-1) zero-copy matching EP8 contract."""
    from safetensors import safe_open

    assert MODEL_DIR is not None
    idx_path = MODEL_DIR / "experts" / "exlr8-layer-001.index.safetensors"
    k_path = MODEL_DIR / "experts" / f"exlr8-layer-001.k{bits}.safetensors"
    dense_path = MODEL_DIR / "dense" / "exlr8-dense-001.safetensors"

    with safe_open(str(idx_path), framework="pt") as f:
        signs_in = f.get_tensor("signs.in").to(device=device, dtype=torch.int8).contiguous()
        signs_out = f.get_tensor("signs.out").to(device=device, dtype=torch.int8).contiguous()
        idx = f.get_tensor(f"k{bits}.index")[:n_experts]  # [E, 2, 32, 2]
        up_su_block = f.get_tensor(f"k{bits}.up.su_block")[:n_experts].to(device=device, dtype=torch.float16).contiguous()
        svh_up = f.get_tensor(f"k{bits}.up.svh")[:n_experts].to(device=device, dtype=torch.float16).contiguous()
        suh_dn = f.get_tensor(f"k{bits}.down.suh")[:n_experts].to(device=device, dtype=torch.float16).contiguous()
        down_sv_block = f.get_tensor(f"k{bits}.down.sv_block")[:n_experts].to(device=device, dtype=torch.float16).contiguous()

    with safe_open(str(dense_path), framework="pt") as f:
        out_norm = f.get_tensor("feed_forward.expert_output_norm.scale")[:n_experts].to(device=device, dtype=torch.float32).contiguous()

    half_bytes = (8192 * 128 * bits) // 8
    slot_bytes = 32 * half_bytes
    w_up_cpu = torch.empty((n_experts, slot_bytes), dtype=torch.uint8)
    w_dn_cpu = torch.empty((n_experts, slot_bytes), dtype=torch.uint8)

    with open(k_path, "rb") as fh:
        for e in range(n_experts):
            for h in range(32):
                off, blen = int(idx[e, 0, h, 0]), int(idx[e, 0, h, 1])
                assert blen == half_bytes
                fh.seek(off)
                w_up_cpu[e, h * half_bytes : (h + 1) * half_bytes].copy_(
                    torch.frombuffer(bytearray(fh.read(blen)), dtype=torch.uint8)
                )
                off_d, blen_d = int(idx[e, 1, h, 0]), int(idx[e, 1, h, 1])
                assert blen_d == half_bytes
                fh.seek(off_d)
                w_dn_cpu[e, h * half_bytes : (h + 1) * half_bytes].copy_(
                    torch.frombuffer(bytearray(fh.read(blen_d)), dtype=torch.uint8)
                )

    w_up = w_up_cpu.to(device=device, non_blocking=False)
    w_dn = w_dn_cpu.to(device=device, non_blocking=False)
    suh_up = (signs_in.float()[None, :] * up_su_block.float().repeat_interleave(128, dim=1)).to(torch.float16).contiguous()
    svh_dn = (signs_out.float()[None, :] * down_sv_block.float().repeat_interleave(128, dim=1)).to(torch.float16).contiguous()
    global_to_local = torch.full((256,), -1, dtype=torch.int32, device=device)
    global_to_local[:n_experts] = torch.arange(n_experts, dtype=torch.int32, device=device)

    return SimpleNamespace(
        bits=bits,
        w_up=w_up,
        w_dn=w_dn,
        signs_in=signs_in,
        signs_out=signs_out,
        up_su_block=up_su_block,
        down_sv_block=down_sv_block,
        suh_up=suh_up,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=global_to_local,
    )


def _dequant_expert_ref(w: SimpleNamespace, e: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Dequantize one expert e -> (W_up [8192, 4096], W_dn [4096, 8192]) FP32."""
    dev = w.w_up.device
    bits = w.bits
    H128 = _hadamard128(dev)

    # UP: [32_br, 64_bc, 8_k16, 8_n16, 8*K u32]
    up_u32 = w.w_up[e].view(torch.int32).reshape(-1, 8 * bits)
    t_up = _decode_tiles_ref(up_u32, bits).reshape(32, 64, 8, 8, 16, 16)
    # t_up is [32_br, 64_bc, 8_k16, 8_n16, 16_n, 16_k] -> [32_br, 64_bc, 128_n, 128_k]
    t_up = t_up.permute(0, 1, 3, 4, 2, 5).reshape(32, 64, 128, 128)
    w_up = torch.einsum("ij,abjk,kl->abil", H128, t_up, H128)
    # -> [4096_n, 8192_k] -> transpose to [8192_k, 4096_n]
    w_up = w_up.permute(1, 3, 0, 2).reshape(8192, 4096)
    w_up = w.suh_up[e].float()[:, None] * w_up * w.svh_up[e].float()[None, :]

    # DOWN (item128): [32_bc, 64_br, 8_k16, 8_n16, 8*K u32]
    dn_u32 = w.w_dn[e].view(torch.int32).reshape(-1, 8 * bits)
    t_dn = _decode_tiles_ref(dn_u32, bits).reshape(32, 64, 8, 8, 16, 16)
    # -> [32_bc, 64_br, 128_n, 128_k]
    t_dn = t_dn.permute(0, 1, 3, 4, 2, 5).reshape(32, 64, 128, 128)
    w_dn = torch.einsum("ij,abjk,kl->abil", H128, t_dn, H128)
    # -> [4096_k, 8192_n]
    w_dn = w_dn.permute(0, 3, 1, 2).reshape(4096, 8192)
    w_dn = w.suh_dn[e].float()[:, None] * w_dn * w.svh_dn[e].float()[None, :]
    return w_up, w_dn


def _reference_ep8_moe_fp32(
    hidden: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w: SimpleNamespace,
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

    # Group by local expert to keep reference fast even at T=512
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
            dequant_cache[le] = _dequant_expert_ref(w, le)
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


@pytest.mark.parametrize("bits", [2, 3])
def test_tile_decoder_bit_exact_real_weights(bits: int) -> None:
    """Verify all 3 SM89 mul1 tile decoder adapters match reference with 0.0 max diff."""
    _require_sm89_and_weights()
    from safetensors import safe_open

    assert MODEL_DIR is not None
    dev = torch.device("cuda:0")
    idx_path = MODEL_DIR / "experts" / "exlr8-layer-001.index.safetensors"
    k_path = MODEL_DIR / "experts" / f"exlr8-layer-001.k{bits}.safetensors"
    with safe_open(str(idx_path), framework="pt") as f:
        off, blen = [int(x) for x in f.get_tensor(f"k{bits}.index")[0, 0, 0].tolist()]
    with open(k_path, "rb") as fh:
        fh.seek(off)
        raw = fh.read(blen)
    tiles_u32 = torch.frombuffer(bytearray(raw), dtype=torch.int32).reshape(-1, 8 * bits).to(dev)
    assert tiles_u32.shape[0] == 4096

    ref = _decode_tiles_ref(tiles_u32, bits)
    out_fp16, out_c4, out_mma = decode_tiles_gpu(tiles_u32, bits)

    d_fp16 = float((out_fp16 - ref).abs().max().item())
    d_c4 = float((out_c4 - ref).abs().max().item())
    d_mma = float((out_mma - ref).abs().max().item())
    print(f"\n[Tile Decoder Bit-Exact K={bits}, 4096 real tiles] max_abs: fp16={d_fp16:.6g}, contig4={d_c4:.6g}, mma={d_mma:.6g}")
    assert d_fp16 == 0.0, f"FP16 tile decoder mismatch: {d_fp16}"
    assert d_c4 == 0.0, f"Contig4 tile decoder mismatch: {d_c4}"
    assert d_mma == 0.0, f"MMA tile decoder mismatch: {d_mma}"


@pytest.mark.parametrize("bits", [2, 3])
def test_end_to_end_real_weights_all_modes(bits: int) -> None:
    """Verify real Layer 1 EP8 parity against FP32 reference across decode & prefill modes."""
    _require_sm89_and_weights()
    dev = torch.device("cuda:0")
    # Load 8 real experts into rank-0 EP8 slots for fast exact FP32 reference (full 32 tested in microbench)
    n_exp = 8
    w = _load_real_layer1_ep8_rank0(bits, dev, n_experts=n_exp)
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    torch.manual_seed(1234 + bits)
    cases = [
        # (T, mode, bm, br, ku, kd, min_cos, max_rel_l2)
        (1,   "dec_fp16",       16,  1, 1, 1, 0.9990, 0.050),
        (1,   "dec_fp16",       16,  1, 4, 2, 0.9990, 0.050),
        (1,   "dec_fp8",        16,  1, 1, 1, 0.9940, 0.120),
        (1,   "dec_fp8",        16,  1, 4, 2, 0.9940, 0.120),
        (4,   "dec_fp16",       16,  1, 2, 2, 0.9990, 0.050),
        (4,   "dec_fp16",       16,  2, 1, 1, 0.9990, 0.050),
        (4,   "dec_fp8",        16,  1, 2, 2, 0.9940, 0.120),
        (16,  "dec_fp16",       16,  1, 1, 1, 0.9990, 0.050),
        (16,  "dec_fp16",       16,  2, 1, 1, 0.9990, 0.050),
        (16,  "dec_fp8",        16,  1, 1, 1, 0.9940, 0.120),
        (16,  "dec_fp8",        16,  2, 1, 1, 0.9940, 0.120),
        (32,  "dec_fp16",       16,  2, 1, 1, 0.9990, 0.050),
        (32,  "dec_fp8",        16,  2, 1, 1, 0.9940, 0.120),
        (64,  "prefill_f32acc", 64,  1, 1, 1, 0.9940, 0.120),
        (64,  "prefill_f16acc", 64,  1, 1, 1, 0.9930, 0.130),
        (128, "prefill_f32acc", 128, 1, 1, 1, 0.9940, 0.120),
        (128, "prefill_f16acc", 128, 1, 1, 1, 0.9930, 0.130),
        (256, "prefill_f32acc", 256, 1, 1, 1, 0.9940, 0.120),
        (256, "prefill_f16acc", 256, 1, 1, 1, 0.9930, 0.130),
        (320, "prefill_f32acc", 320, 1, 1, 1, 0.9940, 0.120),
        (320, "prefill_f16acc", 320, 1, 1, 1, 0.9930, 0.130),
        (512, "prefill_f16acc", 256, 1, 1, 1, 0.9930, 0.130),
    ]

    print(f"\n=== Real-Weight Layer-1 EP8 Parity (K={bits}, {n_exp} real experts, real out_norm) ===")
    for T, mode, bm, br, ku, kd, min_cos, max_rl2 in cases:
        hidden = (torch.randn((T, 8192), device=dev, dtype=torch.float32) * 0.5).bfloat16()
        # Realistic EP8 mix: 2 local routes + 6 remote routes per token (ensures every token is non-zero AND remote filtering is exercised!)
        ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
        for t_i in range(T):
            perm = torch.randperm(n_exp, device=dev)[:2].to(torch.int32)
            ids[t_i, 0] = perm[0]
            ids[t_i, 3] = perm[1]
        weights = torch.softmax(torch.randn((T, 8), device=dev, dtype=torch.float32), dim=-1) * 2.8284271247461903

        ref = _reference_ep8_moe_fp32(hidden, ids, weights, w, dequant_cache=dequant_cache)
        out = run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=w.w_up,
            w_dn=w.w_dn,
            signs_in=w.signs_in,
            up_su_block=w.up_su_block,
            svh_up=w.svh_up,
            suh_dn=w.suh_dn,
            svh_dn=w.svh_dn,
            out_norm=w.out_norm,
            global_to_local=w.global_to_local,
            bits=bits,
            mode=mode,
            bm=bm,
            br=br,
            ksplit_up=ku,
            ksplit_dn=kd,
        )
        cos, rl2, mabs = _metrics(out, ref)
        print(f"  K={bits} T={T:3d} {mode:14s} bm={bm:3d} br={br} sk={ku}/{kd} | cos={cos:.6f} rel_l2={rl2:.5f} max_abs={mabs:.4f}")
        assert cos >= min_cos, f"K={bits} T={T} {mode}: cos={cos:.6f} < {min_cos}"
        assert rl2 <= max_rl2, f"K={bits} T={T} {mode}: rel_l2={rl2:.5f} > {max_rl2}"


def test_valid_tokens_shared_partial_and_cuda_graph() -> None:
    """Verify valid_tokens masking, shared_partial fusion, and CUDA Graph capture/replay."""
    _require_sm89_and_weights()
    dev = torch.device("cuda:0")
    w = _load_real_layer1_ep8_rank0(2, dev, n_experts=4)
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    T = 16
    hidden = (torch.randn((T, 8192), device=dev, dtype=torch.float32) * 0.5).bfloat16()
    shared = (torch.randn((T, 8192), device=dev, dtype=torch.float32) * 0.25).bfloat16()
    ids = torch.randint(4, 256, (T, 8), dtype=torch.int32, device=dev)
    ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % 4
    weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
    vt = torch.tensor([5], dtype=torch.int32, device=dev)

    prep = PreparedExlr8Ep8RoutedExperts(hidden, w, w.out_norm, ids, eps=ERGO_RMS_EPS)
    out_eager = prep(hidden, ids, weights, vt, shared_partial=shared).clone()
    ref = _reference_ep8_moe_fp32(hidden, ids, weights, w, dequant_cache=dequant_cache, valid_tokens=5, shared_partial=shared)

    cos_live, rl2_live, _ = _metrics(out_eager[:5], ref[:5])
    pad_max = float(out_eager[5:].float().abs().max().item())
    print(f"\n[valid_tokens + shared_partial] live cos={cos_live:.6f} rel_l2={rl2_live:.5f} pad_max={pad_max:.6g}")
    assert cos_live >= 0.999
    assert pad_max == 0.0

    # CUDA Graph capture + replay with live_tokens mutated from 5 -> 9
    static_h = hidden.clone()
    static_ids = ids.clone()
    static_wt = weights.clone()
    static_vt = torch.tensor([5], dtype=torch.int32, device=dev)
    static_out = torch.empty_like(hidden)

    # Warmup on default stream
    prep(static_h, static_ids, static_wt, static_vt, out_bf16=static_out)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        prep(static_h, static_ids, static_wt, static_vt, out_bf16=static_out)
    g.replay()
    torch.cuda.synchronize()
    ref5 = _reference_ep8_moe_fp32(static_h, static_ids, static_wt, w, dequant_cache=dequant_cache, valid_tokens=5)
    cos5, _, _ = _metrics(static_out[:5], ref5[:5])
    assert cos5 >= 0.999 and float(static_out[5:].float().abs().max().item()) == 0.0

    static_vt.fill_(9)
    g.replay()
    torch.cuda.synchronize()
    ref9 = _reference_ep8_moe_fp32(static_h, static_ids, static_wt, w, dequant_cache=dequant_cache, valid_tokens=9)
    cos9, _, _ = _metrics(static_out[:9], ref9[:9])
    assert cos9 >= 0.999 and float(static_out[9:].float().abs().max().item()) == 0.0
    print(f"[CUDA Graph Capture+Replay] vt=5 cos={cos5:.6f}, vt=9 cos={cos9:.6f} PASS!")


def test_prepared_auto_dispatch_and_sk8() -> None:
    """Verify PreparedExlr8Ep8RoutedExperts mode='auto' across T=1..600 (sk=8/4, dec_fp8, prefill)."""
    _require_sm89_and_weights()
    dev = torch.device("cuda:0")
    w = _load_real_layer1_ep8_rank0(2, dev, n_experts=4)
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    torch.manual_seed(777)

    for T in (1, 4, 16, 32, 128, 256, 600):
        hidden = (torch.randn((T, 8192), device=dev) * 0.5).bfloat16()
        ids = torch.randint(4, 256, (T, 8), dtype=torch.int32, device=dev)
        ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % 4
        weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
        prep = PreparedExlr8Ep8RoutedExperts(hidden, w, w.out_norm, ids, eps=ERGO_RMS_EPS)
        out = prep(hidden, ids, weights).clone()
        ref = _reference_ep8_moe_fp32(hidden, ids, weights, w, dequant_cache=dequant_cache)
        cos, rl2, _ = _metrics(out, ref)
        print(f"  [auto] T={T:3d} fp8_only_ws={prep.workspace.fp8_only} | cos={cos:.6f} rel_l2={rl2:.5f}")
        assert cos >= 0.9990, f"auto T={T} cos={cos}"


@pytest.mark.parametrize("bits", [2, 3])
def test_synthetic_mul1_moe_and_overflow_renorm(bits: int) -> None:
    """Synthetic SM89 mul1 MoE parity (K2/K3) + E-01 r_cap overflow renormalization test."""
    _require_sm89()
    dev = torch.device("cuda:0")
    n_exp = 4
    H, I = 8192, 4096
    torch.manual_seed(20261207 + bits)

    slot_bytes = (H * I * bits) // 8
    w_up = torch.randint(0, 256, (n_exp, slot_bytes), dtype=torch.uint8, device=dev)
    w_dn = torch.randint(0, 256, (n_exp, slot_bytes), dtype=torch.uint8, device=dev)
    signs_in = (torch.randint(0, 2, (H,), device=dev, dtype=torch.int8) * 2 - 1).contiguous()
    signs_out = (torch.randint(0, 2, (H,), device=dev, dtype=torch.int8) * 2 - 1).contiguous()
    up_su_block = (torch.randn((n_exp, H // 128), device=dev) * 0.1 + 0.5).to(torch.float16).contiguous()
    down_sv_block = (torch.randn((n_exp, H // 128), device=dev) * 0.05 + 0.1).to(torch.float16).contiguous()
    svh_up = (torch.randn((n_exp, I), device=dev) * 0.05).to(torch.float16).contiguous()
    suh_dn = (torch.randint(0, 2, (n_exp, I), device=dev).float() * 2.0 - 1.0).to(torch.float16).contiguous() * 0.5
    suh_up = (signs_in.float()[None, :] * up_su_block.float().repeat_interleave(128, dim=1)).to(torch.float16).contiguous()
    svh_dn = (signs_out.float()[None, :] * down_sv_block.float().repeat_interleave(128, dim=1)).to(torch.float16).contiguous()
    out_norm = (torch.ones((n_exp, H), device=dev, dtype=torch.float32) + torch.randn((n_exp, H), device=dev) * 0.05).contiguous()
    g2l = torch.full((256,), -1, dtype=torch.int32, device=dev)
    g2l[:n_exp] = torch.arange(n_exp, dtype=torch.int32, device=dev)

    w = SimpleNamespace(
        bits=bits,
        w_up=w_up,
        w_dn=w_dn,
        signs_in=signs_in,
        up_su_block=up_su_block,
        suh_up=suh_up,
        svh_up=svh_up,
        suh_dn=suh_dn,
        svh_dn=svh_dn,
        out_norm=out_norm,
        global_to_local=g2l,
    )
    dequant_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    for T, mode, bm, ku, kd, min_cos in [
        (8, "dec_fp16", 16, 8, 4, 0.9990),
        (16, "dec_fp8", 16, 4, 2, 0.9940),
        (64, "prefill_f16acc", 64, 1, 1, 0.9930),
    ]:
        hidden = (torch.randn((T, H), device=dev) * 0.5).bfloat16()
        ids = torch.randint(n_exp, 256, (T, 8), dtype=torch.int32, device=dev)
        ids[:, 0] = torch.arange(T, device=dev, dtype=torch.int32) % n_exp
        weights = torch.full((T, 8), 0.35, dtype=torch.float32, device=dev)
        ref = _reference_ep8_moe_fp32(hidden, ids, weights, w, dequant_cache=dequant_cache)
        out = run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=w.w_up,
            w_dn=w.w_dn,
            signs_in=w.signs_in,
            up_su_block=w.up_su_block,
            svh_up=w.svh_up,
            suh_dn=w.suh_dn,
            svh_dn=w.svh_dn,
            out_norm=w.out_norm,
            global_to_local=w.global_to_local,
            bits=bits,
            codebook="mul1",
            mode=mode,
            bm=bm,
            ksplit_up=ku,
            ksplit_dn=kd,
        )
        cos, _, _ = _metrics(out, ref)
        assert torch.isfinite(out).all()
        assert cos >= min_cos, f"synthetic mul1 K={bits} {mode} T={T}: cos={cos:.6f} < {min_cos}"

    # E-01 r_cap overflow + overflow_cnt renormalization safety check (must not OOB or NaN)
    if bits == 2:
        T_ov = 16
        ws_tight = Exlr8Ep8Workspace(
            device=dev,
            max_tokens=T_ov,
            top_k=8,
            hidden=H,
            inter=I,
            e_local=n_exp,
            max_ksplit=4,
            r_cap=12,
        )
        hidden = (torch.randn((T_ov, H), device=dev) * 0.5).bfloat16()
        ids = torch.zeros((T_ov, 8), dtype=torch.int32, device=dev)
        ids[:, 0] = torch.arange(T_ov, device=dev, dtype=torch.int32) % n_exp
        ids[:, 1] = (torch.arange(T_ov, device=dev, dtype=torch.int32) + 1) % n_exp
        ids[:, 2:] = 200  # remote
        weights = torch.full((T_ov, 8), 0.35, dtype=torch.float32, device=dev)
        out_ov = run_exlr8_ep8_moe(
            hidden,
            ids,
            weights,
            w_up=w.w_up,
            w_dn=w.w_dn,
            signs_in=w.signs_in,
            up_su_block=w.up_su_block,
            svh_up=w.svh_up,
            suh_dn=w.suh_dn,
            svh_dn=w.svh_dn,
            out_norm=w.out_norm,
            global_to_local=w.global_to_local,
            bits=bits,
            codebook="mul1",
            workspace=ws_tight,
            mode="dec_fp16",
            ksplit_up=4,
            ksplit_dn=2,
        )
        torch.cuda.synchronize()
        assert int(ws_tight.overflow_cnt.item()) > 0
        assert torch.isfinite(out_ov).all()


def test_synthetic_mul1_native_shared_mlp_e02() -> None:
    """Synthetic SM89 E-02 test for native K3 mul1 shared expert MLP (I=1024, H=8192, E_local=1)."""
    _require_sm89()
    dev = torch.device("cuda:0")
    H, I, bits = 8192, 1024, 3
    torch.manual_seed(20261208)

    # Plan schedule sanity check
    p1 = select_shared_plan(8, bits=3)
    assert (p1["mode"], p1["ksplit_up"], p1["ksplit_dn"]) == ("dec_fp16", 16, 2)
    p64 = select_shared_plan(64, bits=3)
    assert (p64["mode"], p64["ksplit_up"], p64["ksplit_dn"]) == ("dec_fp16", 8, 2)
    p128 = select_shared_plan(128, bits=3)
    assert (p128["mode"], p128["ksplit_up"], p128["ksplit_dn"]) == ("dec_fp8", 4, 1)
    p1024 = select_shared_plan(1024, bits=3)
    assert p1024["bm"] == 64

    n_br_up = I // 128  # 8
    n_bc_h = H // 128   # 64
    slot_bytes = (H * I * bits) // 8
    w_up = torch.randint(0, 256, (1, slot_bytes), dtype=torch.uint8, device=dev)
    w_dn = torch.randint(0, 256, (1, slot_bytes), dtype=torch.uint8, device=dev)
    signs_in = (torch.randint(0, 2, (H,), device=dev, dtype=torch.int8) * 2 - 1).contiguous()
    up_su_block = (torch.randn((1, n_bc_h), device=dev) * 0.1 + 0.5).to(torch.float16).contiguous()
    svh_up = (torch.randn((1, I), device=dev) * 0.05).to(torch.float16).contiguous()
    suh_dn = (torch.randint(0, 2, (1, I), device=dev).float() * 2.0 - 1.0).to(torch.float16).contiguous() * 0.5
    svh_dn = (torch.randn((1, H), device=dev) * 0.05).to(torch.float16).contiguous()

    # Exact FP32 reference dequantization for I=1024, H=8192
    H128 = _hadamard128(dev)
    suh_up = (signs_in.float()[None, :] * up_su_block.float().repeat_interleave(128, dim=1)).to(torch.float16)

    up_u32 = w_up[0].view(torch.int32).reshape(-1, 8 * bits)
    t_up = _decode_tiles_ref(up_u32, bits).reshape(n_br_up, n_bc_h, 8, 8, 16, 16)
    t_up = t_up.permute(0, 1, 3, 4, 2, 5).reshape(n_br_up, n_bc_h, 128, 128)
    w_up_ref = torch.einsum("ij,abjk,kl->abil", H128, t_up, H128).permute(1, 3, 0, 2).reshape(H, I)
    w_up_ref = suh_up[0].float()[:, None] * w_up_ref * svh_up[0].float()[None, :]

    dn_u32 = w_dn[0].view(torch.int32).reshape(-1, 8 * bits)
    t_dn = _decode_tiles_ref(dn_u32, bits).reshape(n_br_up, n_bc_h, 8, 8, 16, 16)
    t_dn = t_dn.permute(0, 1, 3, 4, 2, 5).reshape(n_br_up, n_bc_h, 128, 128)
    w_dn_ref = torch.einsum("ij,abjk,kl->abil", H128, t_dn, H128).permute(0, 3, 1, 2).reshape(I, H)
    w_dn_ref = suh_dn[0].float()[:, None] * w_dn_ref * svh_dn[0].float()[None, :]

    for T, mode, bm, ku, kd, min_cos in [
        (4, "dec_fp16", 16, 16, 2, 0.9995),
        (16, "dec_fp16", 16, 8, 2, 0.9995),
        (16, "dec_fp16", 16, 1, 1, 0.9995),
        (32, "dec_fp8", 16, 4, 1, 0.9940),
        (32, "dec_fp8", 16, 1, 1, 0.9940),
        (64, "prefill_f16acc", 64, 1, 1, 0.9930),
    ]:
        hidden = (torch.randn((T, H), device=dev) * 0.5).bfloat16()
        ref = (torch.relu(hidden.float() @ w_up_ref).square().bfloat16().float() @ w_dn_ref).bfloat16().float()

        sorted_ridx, tasks, num_tasks = build_shared_static_tasks(T, bm, dev)
        rot_dtype = torch.uint16 if mode == "dec_fp16" else torch.uint8
        x_rot_buf = torch.empty((T, H), dtype=rot_dtype, device=dev)
        x_sc = torch.empty((T, n_bc_h), dtype=torch.float32, device=dev)
        act_rot_buf = torch.empty((T, I), dtype=rot_dtype, device=dev)
        act_sc = torch.empty((T, n_br_up), dtype=torch.float32, device=dev)
        max_ks = max(ku, kd)
        sk_buf = torch.empty((T * max_ks, H), dtype=torch.float32, device=dev) if max_ks > 1 else None
        out_bf16 = torch.empty((T, H), dtype=torch.bfloat16, device=dev)

        out = run_exlr8_shared_mlp(
            hidden,
            w_up=w_up,
            w_dn=w_dn,
            signs_in=signs_in,
            up_su_block=up_su_block,
            svh_up=svh_up,
            suh_dn=suh_dn,
            svh_dn=svh_dn,
            sorted_ridx=sorted_ridx,
            tasks=tasks,
            num_tasks=num_tasks,
            x_rot_buf=x_rot_buf,
            x_sc=x_sc,
            act_rot_buf=act_rot_buf,
            act_sc=act_sc,
            sk_buf=sk_buf,
            out_bf16=out_bf16,
            bits=bits,
            mode=mode,
            bm=bm,
            br=1,
            ksplit_up=ku,
            ksplit_dn=kd,
        )
        cos, _, _ = _metrics(out, ref)
        assert torch.isfinite(out).all()
        assert cos >= min_cos, f"shared MLP E-02 {mode} T={T} sk={ku}/{kd}: cos={cos:.6f} < {min_cos}"
