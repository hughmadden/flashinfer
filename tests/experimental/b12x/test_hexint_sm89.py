"""Comprehensive correctness, zero-spill, and CUDA-graph tests for SM89 HX8 & HX6."""

from __future__ import annotations
from b12x.quantization.hexint._sm89_hexint import (
    _cubin_arch_for_capability,
    _hx6_decode_workspace_for_t,
    _hx6_moe_regime,
    _hx6_prefill_workspace_for_t,
    _hx6_verify_w6a8_workspace_for_t,
    _hx8_prefill_bm128_enabled,
    _hx8_prefill_kernel_spec,
    _hx8_use_m32n64,
    _moe_prefill_threshold,
    _moe_w6a8_verify_min_m,
    hx8_linear_prequant_out,
    hx8_prep_rht128_int8_out,
    hx8_swiglu_down_out,
    hx8_swiglu_rht128_int8_out,
)

import os
import re
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch

from b12x.quantization.hexint import (
    Sm89CubinProgram,
    apply_rht128_torch,
    hx6_linear_out,
    hx6_linear_reference,
    hx6_linear_workspace_bytes,
    hx6_moe_out,
    hx6_moe_reference,
    hx6_moe_workspace_bytes,
    hx8_linear_out,
    hx8_linear_reference,
    hx8_linear_workspace_bytes,
    load_sm89_hexint_functions,
    make_rht_signs,
    pack_16x6b_torch,
    pack_rht_signs_u32,
    prepare_hx6_linear_weight,
    prepare_hx6_moe_weights,
    prepare_hx8_linear_weight,
    prepare_sm89_hexint_program,
    repack_hx6_reference,
    repack_hx8_reference,
    unpack_16x6b_torch,
    unpack_rht_signs_u32,
)
from b12x.quantization.hexint._sm89_hexint import _KERNELS, _SOURCE, _find_nvcc


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM89 hexint tests")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"SM89 GPU required, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


def _cosine_and_rel_err(actual: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    a = actual.float().reshape(-1)
    r = ref.float().reshape(-1)
    an = a.norm().item()
    rn = r.norm().item()
    if an < 1e-12 and rn < 1e-12:
        return 1.0, 0.0
    cos = float(torch.dot(a, r).item() / max(an * rn, 1e-30))
    rel = float((a - r).norm().item() / max(rn, 1e-30))
    return cos, rel


def _make_hx8_fixture(n: int, k: int, device: torch.device, seed: int = 1234):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    w_i8 = torch.randint(-127, 128, (n, k), generator=gen, dtype=torch.int8).to(device)
    s_f16 = (
        torch.rand((n, k // 128), generator=gen, dtype=torch.float32) * 0.02 + 0.002
    ).to(torch.float16).to(device)
    sign_bits = pack_rht_signs_u32(seed, k, device=device)
    w_packed, s_packed, sign_bits = prepare_hx8_linear_weight(w_i8, s_f16, sign_bits)
    return w_i8, s_f16, w_packed, s_packed, sign_bits


def _make_hx6_moe_fixture(
    e: int, h: int, i: int, device: torch.device, seed: int = 5678
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q13 = torch.randint(-31, 32, (e, 2 * i, h), generator=gen, dtype=torch.int8)
    w13_u32 = pack_16x6b_torch(q13).to(device)
    s13_f16 = (
        torch.rand((e, 2 * i, h // 128), generator=gen, dtype=torch.float32) * 0.015
        + 0.002
    ).to(torch.float16).to(device)

    q2 = torch.randint(-31, 32, (e, h, i), generator=gen, dtype=torch.int8)
    w2_u32 = pack_16x6b_torch(q2).to(device)
    s2_f16 = (
        torch.rand((e, h, i // 128), generator=gen, dtype=torch.float32) * 0.015
        + 0.002
    ).to(torch.float16).to(device)

    sign_gu = pack_rht_signs_u32(seed + 1, h, device=device)
    sign_dn = pack_rht_signs_u32(seed + 2, i, device=device)
    w13_p, s13_p, w2_p, s2_p, sign_gu, sign_dn = prepare_hx6_moe_weights(
        w13_u32, s13_f16, w2_u32, s2_f16, sign_gu, sign_dn
    )
    return (
        w13_u32,
        s13_f16,
        w2_u32,
        s2_f16,
        w13_p,
        s13_p,
        w2_p,
        s2_p,
        sign_gu,
        sign_dn,
    )


# ---------------------------------------------------------------------------
# 1. Zero-Spill PTXAS Verification & Cubin Program Contract
# ---------------------------------------------------------------------------


def test_zero_register_spills_all_kernels() -> None:
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / "hexint_sm89.cubin"
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "--ptxas-options=-v",
                "--cubin",
                "-arch=sm_89",
                "-o",
                str(out_cubin),
                str(_SOURCE),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert out_cubin.is_file() and out_cubin.read_bytes().startswith(b"\x7fELF")

    log = proc.stderr + "\n" + proc.stdout
    entries = re.findall(
        r"Function properties for (\w+)\s*\n\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
        log,
    )
    found = {name: (int(st), int(ss), int(sl)) for name, st, ss, sl in entries}
    for kname in _KERNELS:
        assert kname in found, f"kernel {kname!r} missing from ptxas report"
        stack, spill_st, spill_ld = found[kname]
        assert stack == 0 and spill_st == 0 and spill_ld == 0, (
            f"kernel {kname} spilled: stack={stack}, stores={spill_st}, loads={spill_ld}"
        )


def test_program_carrier_and_module_load() -> None:
    dev = _require_sm89()
    prog = prepare_sm89_hexint_program(dev)
    assert isinstance(prog, Sm89CubinProgram)
    assert prog.arch == "sm_89"
    assert len(prog.digest) == 24
    fns = load_sm89_hexint_functions(dev)
    assert set(fns.keys()) == set(_KERNELS)


# ---------------------------------------------------------------------------
# 2. Signs, 6-bit Packing, and GPU Weight Repack Bit-Exactness
# ---------------------------------------------------------------------------


def test_rht_signs_and_slicing_exact() -> None:
    s_full = make_rht_signs(42, 2048)
    assert s_full.dtype == torch.int8 and s_full.shape == (2048,)
    assert set(s_full.unique().tolist()) <= {-1, 1}

    # Exact canonical mixed seed reproducibility
    s_full2 = make_rht_signs(42, 2048)
    assert torch.equal(s_full, s_full2)

    # TP2 slice parity
    u_full = pack_rht_signs_u32(42, 2048)
    u_lo = pack_rht_signs_u32(42, 2048, 0, 1024)
    u_hi = pack_rht_signs_u32(42, 2048, 1024, 2048)
    assert torch.equal(torch.cat([u_lo, u_hi]), u_full)
    assert torch.equal(unpack_rht_signs_u32(u_full), s_full.to(torch.float32))

    # Custom allocate hook
    dev = _require_sm89()
    alloc_calls = []

    def custom_alloc(shape, *, dtype, device):
        alloc_calls.append((tuple(shape), dtype, device))
        return torch.empty(shape, dtype=dtype, device=device)

    u_gpu = pack_rht_signs_u32(42, 2048, 256, 1280, device=dev, allocate=custom_alloc)
    assert len(alloc_calls) == 1
    assert u_gpu.device == dev and u_gpu.dtype == torch.uint32
    assert torch.equal(
        unpack_rht_signs_u32(u_gpu).cpu(), s_full[256:1280].to(torch.float32)
    )


def test_pack_unpack_16x6b_roundtrip() -> None:
    gen = torch.Generator().manual_seed(99)
    q = torch.randint(-32, 32, (17, 256), generator=gen, dtype=torch.int8)
    # Include all boundary codes -32..31 explicitly in row 0
    q[0, :64] = torch.arange(-32, 32, dtype=torch.int8)
    packed = pack_16x6b_torch(q)
    assert packed.dtype == torch.uint32 and packed.shape == (17, (256 // 16) * 3)
    unpacked = unpack_16x6b_torch(packed)
    assert torch.equal(unpacked, q)


@pytest.mark.parametrize("shape", [(32, 2048), (512, 2048), (2048, 256), (5120, 2048)])
def test_prepare_hx8_linear_weight_bit_exact(shape: tuple[int, int]) -> None:
    dev = _require_sm89()
    n, k = shape
    gen = torch.Generator().manual_seed(101 + n + k)
    w_i8 = torch.randint(-128, 128, (n, k), generator=gen, dtype=torch.int8).to(dev)
    s_f16 = torch.randn((n, k // 128), generator=gen, dtype=torch.float32).to(torch.float16).to(dev)
    sign_bits = pack_rht_signs_u32(7, k, device=dev)

    alloc_count = 0

    def alloc(sh, *, dtype, device):
        nonlocal alloc_count
        alloc_count += 1
        return torch.empty(sh, dtype=dtype, device=device)

    w_p, s_p, sb_out = prepare_hx8_linear_weight(w_i8, s_f16, sign_bits, allocate=alloc)
    torch.cuda.synchronize()
    assert alloc_count == 2
    assert sb_out is sign_bits
    assert w_p.shape == (n // 16, k // 128, 4, 4, 32) and w_p.dtype == torch.uint32
    assert s_p.shape == (n // 16, k // 128, 16) and s_p.dtype == torch.float16

    w_ref, s_ref = repack_hx8_reference(w_i8.cpu(), s_f16.cpu())
    assert torch.equal(w_p.cpu(), w_ref)
    assert torch.equal(s_p.cpu().view(torch.uint16), s_ref.view(torch.uint16))


@pytest.mark.parametrize("cfg", [(4, 2048, 256), (2, 2048, 512), (8, 512, 128)])
def test_prepare_hx6_moe_weights_bit_exact(cfg: tuple[int, int, int]) -> None:
    dev = _require_sm89()
    e, h, i = cfg
    gen = torch.Generator().manual_seed(202 + e + i)
    q13 = torch.randint(-31, 32, (e, 2 * i, h), generator=gen, dtype=torch.int8)
    w13_u32 = pack_16x6b_torch(q13).to(dev)
    s13_f16 = torch.randn((e, 2 * i, h // 128), generator=gen).to(torch.float16).to(dev)

    q2 = torch.randint(-31, 32, (e, h, i), generator=gen, dtype=torch.int8)
    w2_u32 = pack_16x6b_torch(q2).to(dev)
    s2_f16 = torch.randn((e, h, i // 128), generator=gen).to(torch.float16).to(dev)

    sign_gu = pack_rht_signs_u32(11, h, device=dev)
    sign_dn = pack_rht_signs_u32(13, i, device=dev)

    alloc_count = 0

    def alloc(sh, *, dtype, device):
        nonlocal alloc_count
        alloc_count += 1
        return torch.empty(sh, dtype=dtype, device=device)

    w13_p, s13_p, w2_p, s2_p, sgu_o, sdn_o = prepare_hx6_moe_weights(
        w13_u32, s13_f16, w2_u32, s2_f16, sign_gu, sign_dn, allocate=alloc
    )
    torch.cuda.synchronize()
    assert alloc_count == 4
    assert sgu_o is sign_gu and sdn_o is sign_dn
    assert w13_p.shape == (e, (2 * i) // 16, h // 128, 4, 3, 32)
    assert s13_p.shape == (e, (2 * i) // 16, h // 128, 16)
    assert w2_p.shape == (e, h // 16, i // 128, 4, 3, 32)
    assert s2_p.shape == (e, h // 16, i // 128, 16)

    w13_ref, s13_ref = repack_hx6_reference(w13_u32.cpu(), s13_f16.cpu())
    w2_ref, s2_ref = repack_hx6_reference(w2_u32.cpu(), s2_f16.cpu())
    assert torch.equal(w13_p.cpu(), w13_ref)
    assert torch.equal(s13_p.cpu().view(torch.uint16), s13_ref.view(torch.uint16))
    assert torch.equal(w2_p.cpu(), w2_ref)
    assert torch.equal(s2_p.cpu().view(torch.uint16), s2_ref.view(torch.uint16))


# ---------------------------------------------------------------------------
# 3. Dense HX8 Numerical Parity Across Qwen4 Shapes (incl. N=6176, N=48) & Regimes
# ---------------------------------------------------------------------------

_QWEN4_DENSE_SHAPES = (
    (6176, 2048),  # fused in_proj_qkvzba (6176 % 16 == 0, 6176 % 64 == 32)
    (5120, 2048),
    (32, 2048),
    (48, 2048),
    (2048, 2048),
    (512, 2048),
    (2048, 256),
)


@pytest.mark.parametrize("shape", _QWEN4_DENSE_SHAPES)
def test_hx8_linear_all_shapes_and_regimes(shape: tuple[int, int]) -> None:
    dev = _require_sm89()
    n, k = shape
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=300 + n + k)

    # Single reusable workspace sized for max_tokens=4096 -> must work for all M <= 4096!
    ws_bytes = hx8_linear_workspace_bytes(4096, k, n)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(777 + n)
    for m in (1, 2, 3, 4, 8, 9, 16, 32, 64, 65, 128, 256, 1024, 4096):
        x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx8_linear_out(x, w_p, s_p, sign_bits, out, ws)
        torch.cuda.synchronize()

        assert torch.isfinite(out).all(), f"NaN/Inf in HX8 ({n},{k}) M={m}"
        ref_a16 = hx8_linear_reference(x, w_i8, s_f16, sign_bits, quantize_activations=False)
        cos_a16, rel_a16 = _cosine_and_rel_err(out, ref_a16)
        assert cos_a16 > 0.9999, f"HX8 ({n},{k}) M={m}: cos_a16={cos_a16:.6f}, rel={rel_a16:.5f}"

        if m <= 8 or n <= 64:
            # Exact W8A16 mode (decode M<=8 and dual-side inverse-RHT N<=64) must match FP32 W8A16!
            assert cos_a16 > 0.99998 and rel_a16 < 0.006, (
                f"HX8 W8A16 ({n},{k}) M={m}: cos={cos_a16:.7f}, rel={rel_a16:.6f}"
            )
        else:
            ref_a8 = hx8_linear_reference(x, w_i8, s_f16, sign_bits, quantize_activations=True)
            cos_a8, rel_a8 = _cosine_and_rel_err(out, ref_a8)
            assert cos_a8 > 0.99998 and rel_a8 < 0.006, (
                f"HX8 W8A8 ({n},{k}) M={m}: cos_a8={cos_a8:.7f}, rel_a8={rel_a8:.6f}"
            )


def test_hx8_linear_m0_and_3d_and_zero_input() -> None:
    dev = _require_sm89()
    n, k = 512, 2048
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=404)
    ws = torch.empty((hx8_linear_workspace_bytes(16, k, n),), dtype=torch.uint8, device=dev)

    # M=0 no-op
    x0 = torch.empty((0, k), dtype=torch.bfloat16, device=dev)
    o0 = torch.empty((0, n), dtype=torch.bfloat16, device=dev)
    hx8_linear_out(x0, w_p, s_p, sign_bits, o0, ws)

    # 3D input [B, S, K]
    x3 = torch.randn((2, 4, k), dtype=torch.bfloat16, device=dev) * 0.25
    o3 = torch.empty((2, 4, n), dtype=torch.bfloat16, device=dev)
    hx8_linear_out(x3, w_p, s_p, sign_bits, o3, ws)
    ref3 = hx8_linear_reference(x3, w_i8, s_f16, sign_bits, quantize_activations=False)
    cos, _ = _cosine_and_rel_err(o3, ref3)
    assert cos > 0.99999

    # Exact zero input in both W8A16 (M=4) and W8A8 (M=16)
    for m in (4, 16):
        xz = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
        oz = torch.full((m, n), 1.0, dtype=torch.bfloat16, device=dev)
        hx8_linear_out(xz, w_p, s_p, sign_bits, oz, ws)
        torch.cuda.synchronize()
        assert torch.all(oz == 0)


# ---------------------------------------------------------------------------
# 4. HX6 MoE Numerical Parity, Edge Cases, Padding, Skew & Duplicates
# ---------------------------------------------------------------------------


def test_hx6_moe_qwen4_tp2_all_regimes() -> None:
    """Full Qwen4-35B-A3B TP2 geometry (E=256, top_k=8, H=2048, I=256) across T=1..4096."""
    dev = _require_sm89()
    e, top_k, h, i = 256, 8, 2048, 256
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i, dev, seed=9001
    )

    ws_bytes = hx6_moe_workspace_bytes(4096, h, i, e, top_k)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(9002)
    for t_tok in (1, 2, 8, 16, 32, 64, 128, 256, 1024, 4096):
        x = (torch.randn((t_tok, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
        # Sample distinct top_k experts per token
        logits = torch.randn((t_tok, e), generator=gen)
        vals, ids = torch.topk(logits, top_k, dim=-1)
        weights = torch.softmax(vals, dim=-1).to(torch.float32).to(dev)
        ids = ids.to(torch.int32).to(dev)

        out = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)
        hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, weights, out, ws)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in HX6 MoE T={t_tok}"

        # Verify against exact FP32 reference (spot-check first 64 tokens for huge T to keep test snappy)
        check_t = min(t_tok, 64)
        ref_a16 = hx6_moe_reference(
            x[:check_t], w13_u, s13, w2_u, s2, sgu, sdn, ids[:check_t], weights[:check_t],
            quantize_activations=False,
        )
        cos_a16, rel_a16 = _cosine_and_rel_err(out[:check_t], ref_a16)
        assert cos_a16 > 0.9999, f"HX6 MoE T={t_tok}: cos_a16={cos_a16:.6f}, rel={rel_a16:.5f}"

        regime = _hx6_moe_regime(t_tok, i)
        if regime == "decode":
            assert cos_a16 > 0.99998 and rel_a16 < 0.008, (
                f"HX6 MoE W6A16 T={t_tok}: cos={cos_a16:.7f}, rel={rel_a16:.6f}"
            )
        else:
            ref_a8 = hx6_moe_reference(
                x[:check_t], w13_u, s13, w2_u, s2, sgu, sdn, ids[:check_t], weights[:check_t],
                quantize_activations=True,
            )
            cos_a8, rel_a8 = _cosine_and_rel_err(out[:check_t], ref_a8)
            assert cos_a8 > 0.99997 and rel_a8 < 0.009, (
                f"HX6 MoE {regime} T={t_tok}: cos_a8={cos_a8:.7f}, rel_a8={rel_a8:.6f}"
            )


def test_hx6_moe_tp1_i512_and_bf16_weights_and_i64_ids() -> None:
    """Verify TP1 I=512, int64 router_ids, and bfloat16 router_weights in decode & prefill."""
    dev = _require_sm89()
    e, top_k, h, i = 16, 4, 2048, 512
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i, dev, seed=711
    )
    ws = torch.empty((hx6_moe_workspace_bytes(256, h, i, e, top_k),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(712)

    for t_tok in (1, 16, 192):
        x = (torch.randn((t_tok, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
        ids = torch.randint(0, e, (t_tok, top_k), generator=gen, dtype=torch.int64).to(dev)
        weights = torch.softmax(torch.randn((t_tok, top_k), generator=gen), dim=-1).to(torch.bfloat16).to(dev)
        out = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)
        hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, weights, out, ws)
        torch.cuda.synchronize()
        ref = hx6_moe_reference(
            x, w13_u, s13, w2_u, s2, sgu, sdn, ids, weights,
            quantize_activations=(_hx6_moe_regime(t_tok, i) != "decode"),
        )
        cos, rel = _cosine_and_rel_err(out, ref)
        assert cos > 0.99995, f"TP1 I=512 T={t_tok}: cos={cos:.6f}, rel={rel:.5f}"


@pytest.mark.parametrize("t_tok", [8, 64, 192, 320])
def test_hx6_moe_padding_invalid_routes_skew_and_duplicates(t_tok: int) -> None:
    """Verify num_valid_tokens < T, n_valid == 0, router_ids == -1, duplicate & skewed routing."""
    dev = _require_sm89()
    e, top_k, h, i = 32, 8, 512, 128
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i, dev, seed=808 + t_tok
    )
    ws = torch.empty((hx6_moe_workspace_bytes(t_tok, h, i, e, top_k),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(809 + t_tok)

    x = (torch.randn((t_tok, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    # Heavily skewed + duplicates + -1 invalid routes:
    # - token 0: all routes = expert 3 (8x duplicate!)
    # - token 1: all routes = -1 (no valid routes -> exact 0.0!)
    # - other tokens: mix of expert 3 (heavy skew > GROUP_M) and -1
    ids = torch.full((t_tok, top_k), 3, dtype=torch.int32)
    ids[1, :] = -1
    for t in range(2, t_tok):
        ids[t, 0] = -1
        ids[t, 1] = (t * 5) % e
        ids[t, 2] = 3
        ids[t, 3] = 3  # duplicate
        ids[t, 4] = e + 5  # out-of-range -> treated as invalid
    ids = ids.to(dev)
    weights = (torch.rand((t_tok, top_k), generator=gen) * 0.3 + 0.05).to(torch.float32).to(dev)

    # Case A: num_valid_tokens < T (with int32)
    n_valid = max(2, t_tok // 2)
    nvt = torch.tensor([n_valid], dtype=torch.int32, device=dev)
    out = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, weights, out, ws, num_valid_tokens=nvt)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert torch.all(out[1] == 0), "token with all -1 routes must output exact 0.0"
    assert torch.all(out[n_valid:] == 0), "padded tokens >= num_valid_tokens must output exact 0.0"

    ref = hx6_moe_reference(
        x, w13_u, s13, w2_u, s2, sgu, sdn, ids, weights, num_valid_tokens=nvt,
        quantize_activations=(_hx6_moe_regime(t_tok, i) != "decode"),
    )
    cos, rel = _cosine_and_rel_err(out[:n_valid], ref[:n_valid])
    assert cos > 0.99995, f"skew/pad T={t_tok}: cos={cos:.6f}, rel={rel:.5f}"

    # Case B: num_valid_tokens == 0 (int64) -> active_groups == 0 -> entire output exact 0.0!
    nvt0 = torch.tensor(0, dtype=torch.int64, device=dev)
    out0 = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, weights, out0, ws, num_valid_tokens=nvt0)
    torch.cuda.synchronize()
    assert torch.all(out0 == 0), f"n_valid==0 must zero output for T={t_tok}"


def test_hx6_w6a16_bias_cancellation_adversarial() -> None:
    """Prove 0x4300 BF16 MMA + (-160*sum) cancels exactly even on all-zero weights & DC offset X."""
    dev = _require_sm89()
    e, top_k, h, i = 4, 2, 256, 128
    # All-zero int6 weights (code c = 32 -> 0x4320 = 160.0f) + non-zero scale + huge constant X!
    q13 = torch.zeros((e, 2 * i, h), dtype=torch.int8)
    w13_u = pack_16x6b_torch(q13).to(dev)
    s13 = torch.full((e, 2 * i, h // 128), 0.5, dtype=torch.float16, device=dev)
    q2 = torch.zeros((e, h, i), dtype=torch.int8)
    w2_u = pack_16x6b_torch(q2).to(dev)
    s2 = torch.full((e, h, i // 128), 0.5, dtype=torch.float16, device=dev)
    sgu = pack_rht_signs_u32(1, h, device=dev)
    sdn = pack_rht_signs_u32(2, i, device=dev)
    w13_p, s13_p, w2_p, s2_p, sgu, sdn = prepare_hx6_moe_weights(
        w13_u, s13, w2_u, s2, sgu, sdn
    )
    ws = torch.empty((hx6_moe_workspace_bytes(8, h, i, e, top_k),), dtype=torch.uint8, device=dev)
    x = torch.full((8, h), 10.0, dtype=torch.bfloat16, device=dev)
    ids = torch.zeros((8, top_k), dtype=torch.int32, device=dev)
    wts = torch.ones((8, top_k), dtype=torch.float32, device=dev)
    out = torch.full((8, h), float("nan"), dtype=torch.bfloat16, device=dev)
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, wts, out, ws)
    torch.cuda.synchronize()
    assert out.abs().max().item() < 1e-4, f"bias cancellation drift: {out.abs().max().item()}"


# ---------------------------------------------------------------------------
# 5. Deterministic CUDA Graph Capture + Replay (HX8 & HX6)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("m", [1, 8, 32, 256])
def test_hx8_cuda_graph_capture_and_deterministic_replay(m: int) -> None:
    dev = _require_sm89()
    n, k = 2048, 2048
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=600 + m)
    ws = torch.empty((hx8_linear_workspace_bytes(m, k, n),), dtype=torch.uint8, device=dev)

    x_buf = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.4
    out_buf = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    # Warmup (ensures cubin loaded outside capture)
    hx8_linear_out(x_buf, w_p, s_p, sign_bits, out_buf, ws)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hx8_linear_out(x_buf, w_p, s_p, sign_bits, out_buf, ws)

    # Replay 1 with new input
    x1 = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5
    x_buf.copy_(x1)
    g.replay()
    torch.cuda.synchronize()
    res1 = out_buf.clone()

    # Replay 2 with identical input -> must be BIT-EXACT!
    out_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, res1), f"HX8 CUDA graph replay non-deterministic at M={m}"

    ref1 = hx8_linear_reference(x1, w_i8, s_f16, sign_bits, quantize_activations=(m > 8))
    cos, _ = _cosine_and_rel_err(res1, ref1)
    assert cos > 0.99995


@pytest.mark.parametrize("t_tok", [1, 8, 32, 128, 256, 1536])
def test_hx6_moe_cuda_graph_capture_and_replay_with_dynamic_nvt(t_tok: int) -> None:
    dev = _require_sm89()
    e, top_k, h, i = 64, 8, 1024, 256
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i, dev, seed=700 + t_tok
    )
    ws = torch.empty((hx6_moe_workspace_bytes(t_tok, h, i, e, top_k),), dtype=torch.uint8, device=dev)

    x_buf = torch.randn((t_tok, h), dtype=torch.bfloat16, device=dev) * 0.4
    ids_buf = torch.randint(0, e, (t_tok, top_k), dtype=torch.int32, device=dev)
    wts_buf = torch.softmax(torch.randn((t_tok, top_k), device=dev), dim=-1).to(torch.float32)
    nvt_buf = torch.tensor([t_tok], dtype=torch.int32, device=dev)
    out_buf = torch.empty((t_tok, h), dtype=torch.bfloat16, device=dev)

    hx6_moe_out(x_buf, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids_buf, wts_buf, out_buf, ws, nvt_buf)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hx6_moe_out(x_buf, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids_buf, wts_buf, out_buf, ws, nvt_buf)

    # Replay with updated inputs & reduced num_valid_tokens!
    x_new = torch.randn((t_tok, h), dtype=torch.bfloat16, device=dev) * 0.4
    ids_new = torch.randint(0, e, (t_tok, top_k), dtype=torch.int32, device=dev)
    if t_tok > 1:
        ids_new[0, :3] = -1
    wts_new = torch.softmax(torch.randn((t_tok, top_k), device=dev), dim=-1).to(torch.float32)
    n_live = max(1, t_tok // 2) if t_tok > 1 else 1

    x_buf.copy_(x_new)
    ids_buf.copy_(ids_new)
    wts_buf.copy_(wts_new)
    nvt_buf.fill_(n_live)
    out_buf.fill_(float("nan"))

    g.replay()
    torch.cuda.synchronize()
    res1 = out_buf.clone()
    assert torch.isfinite(res1).all()
    if n_live < t_tok:
        assert torch.all(res1[n_live:] == 0)

    # Second replay with same inputs
    out_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    if _hx6_moe_regime(t_tok, i) == "decode":
        # Decode reduction is strictly ascending-slot bitwise deterministic!
        assert torch.equal(out_buf, res1), f"HX6 decode graph replay non-deterministic at T={t_tok}"
    else:
        cos_rep, _ = _cosine_and_rel_err(out_buf, res1)
        assert cos_rep > 0.999999

    check_n = min(n_live, 32)
    ref = hx6_moe_reference(
        x_new[:check_n], w13_u, s13, w2_u, s2, sgu, sdn, ids_new[:check_n], wts_new[:check_n],
        quantize_activations=(_hx6_moe_regime(t_tok, i) != "decode"),
    )
    cos, _ = _cosine_and_rel_err(res1[:check_n], ref)
    assert cos > 0.99995


def test_hx6_moe_prefill_threshold_override_workspace_parity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """P0-3: B12X_HX6_MOE_PREFILL_THRESHOLD=256 must size decode workspace for T=256 cleanly."""
    dev = _require_sm89()
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "256")
    monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", "off")
    e, top_k, h, i, t_tok = 64, 8, 1024, 256, 256
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i, dev, seed=811
    )
    ws_bytes = hx6_moe_workspace_bytes(t_tok, h, i, e, top_k)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(812)
    x = (torch.randn((t_tok, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    ids = torch.randint(0, e, (t_tok, top_k), generator=gen, dtype=torch.int32).to(dev)
    wts = torch.softmax(torch.randn((t_tok, top_k), generator=gen), dim=-1).float().to(dev)
    out = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)

    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, wts, out, ws)
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    ref = hx6_moe_reference(
        x[:32], w13_u, s13, w2_u, s2, sgu, sdn, ids[:32], wts[:32], quantize_activations=False
    )
    cos, rel = _cosine_and_rel_err(out[:32], ref)
    assert cos > 0.99998 and rel < 0.008, f"threshold=256 decode T=256: cos={cos:.7f}, rel={rel:.6f}"


def test_hx6_moe_rejects_excess_experts() -> None:
    """P2-3: Host guards must reject E <= 0 and E > 1024 consistently."""
    dev = _require_sm89()
    with pytest.raises(ValueError, match="1024"):
        hx6_moe_workspace_bytes(16, 256, 128, 1025, 4)
    with pytest.raises(ValueError, match="1024"):
        hx6_moe_workspace_bytes(16, 256, 128, 0, 4)

    # Verify prepare_hx6_moe_weights and hx6_moe_out also reject E=1025
    e_bad, h, i = 1025, 128, 128
    w13_u = torch.empty((e_bad, 2 * i, (h // 16) * 3), dtype=torch.uint32, device=dev)
    s13 = torch.empty((e_bad, 2 * i, h // 128), dtype=torch.float16, device=dev)
    w2_u = torch.empty((e_bad, h, (i // 16) * 3), dtype=torch.uint32, device=dev)
    s2 = torch.empty((e_bad, h, i // 128), dtype=torch.float16, device=dev)
    sgu = pack_rht_signs_u32(1, h, device=dev)
    sdn = pack_rht_signs_u32(2, i, device=dev)
    with pytest.raises(ValueError, match="1024"):
        prepare_hx6_moe_weights(w13_u, s13, w2_u, s2, sgu, sdn)

    w13_p = torch.empty((e_bad, (2 * i) // 16, h // 128, 4, 3, 32), dtype=torch.uint32, device=dev)
    s13_p = torch.empty((e_bad, (2 * i) // 16, h // 128, 16), dtype=torch.float16, device=dev)
    w2_p = torch.empty((e_bad, h // 16, i // 128, 4, 3, 32), dtype=torch.uint32, device=dev)
    s2_p = torch.empty((e_bad, h // 16, i // 128, 16), dtype=torch.float16, device=dev)
    x = torch.zeros((4, h), dtype=torch.bfloat16, device=dev)
    ids = torch.zeros((4, 2), dtype=torch.int32, device=dev)
    wts = torch.ones((4, 2), dtype=torch.float32, device=dev)
    out = torch.empty((4, h), dtype=torch.bfloat16, device=dev)
    ws = torch.empty((65536,), dtype=torch.uint8, device=dev)
    with pytest.raises(ValueError, match="1024"):
        hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, wts, out, ws)


def test_p0_2_cross_cta_barrier_200_iter_cuda_graph_stress() -> None:
    """P0-2 stress: 200 back-to-back CUDA Graph replays across ALL 6 cross-CTA barrier paths."""
    dev = _require_sm89()

    # 1-3: HX8 split-K barrier paths:
    #   (32, 2048) M=8   -> hx8_decode_tc_w8a16_sm89 (split_k=16)
    #   (32, 2048) M=128 -> hx8_gemm_bf16_n32_sm89 (split_k=16)
    #   (512, 2048) M=64 -> hx8_gemm_w8a8_m32n64_sm89 (split_k=4)
    for (n, k, m) in ((32, 2048, 8), (32, 2048, 128), (512, 2048, 64)):
        _, _, w_p, s_p, sb = _make_hx8_fixture(n, k, dev, seed=910 + n + m)
        ws = torch.empty((hx8_linear_workspace_bytes(m, k, n),), dtype=torch.uint8, device=dev)
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.4
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        hx8_linear_out(x, w_p, s_p, sb, out, ws)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            hx8_linear_out(x, w_p, s_p, sb, out, ws)
        g.replay()
        torch.cuda.synchronize()
        baseline = out.clone()
        assert torch.isfinite(baseline).all()
        for it in range(200):
            out.fill_(float("nan"))
            g.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, baseline), f"P0-2 HX8 ({n},{k}) M={m} mismatch on iter {it}"

    # 4-7: HX6 MoE cross-CTA barrier & multi-CTA prefill paths:
    #   T=1             -> hx6_moe_decode_fc1_ks8 + hx6_moe_decode_fc2_bn64_fr
    #   T=256           -> hx6_moe_prefill_fc2_sm89 (BM=64)
    #   T=1536 (auto)   -> 32-CTA route + hx6_moe_prefill_fc2_n512_nofinal + hx6_accum_to_bf16
    #   T=1536 (BM=128) -> hx6_moe_prefill_fc2_bm128_sm89 (512-thread BM=128 barrier)
    e, top_k, h, i = 64, 8, 1024, 256
    _, _, _, _, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(e, h, i, dev, seed=955)
    ws = torch.empty((hx6_moe_workspace_bytes(1536, h, i, e, top_k),), dtype=torch.uint8, device=dev)
    for t_tok, bm_env in ((1, None), (64, None), (256, None), (1536, None), (1536, "128")):
        prev_bm = os.environ.get("B12X_HX6_MOE_PREFILL_BM")
        if bm_env is not None:
            os.environ["B12X_HX6_MOE_PREFILL_BM"] = bm_env
        else:
            os.environ.pop("B12X_HX6_MOE_PREFILL_BM", None)
        try:
            x = torch.randn((t_tok, h), dtype=torch.bfloat16, device=dev) * 0.4
            ids = torch.randint(0, e, (t_tok, top_k), dtype=torch.int32, device=dev)
            wts = torch.softmax(torch.randn((t_tok, top_k), device=dev), dim=-1).float()
            out = torch.empty((t_tok, h), dtype=torch.bfloat16, device=dev)
            hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, wts, out, ws)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, wts, out, ws)
            g.replay()
            torch.cuda.synchronize()
            baseline = out.clone()
            assert torch.isfinite(baseline).all()
            iters = 200 if t_tok <= 256 else 40
            for it in range(iters):
                out.fill_(float("nan"))
                g.replay()
                torch.cuda.synchronize()
                assert torch.isfinite(out).all(), f"P0-2 HX6 T={t_tok} bm={bm_env} NaN on iter {it}"
                if _hx6_moe_regime(t_tok, i) == "decode":
                    assert torch.equal(out, baseline), f"P0-2 HX6 T={t_tok} mismatch on iter {it}"
                else:
                    cos_rep, rel_rep = _cosine_and_rel_err(out, baseline)
                    assert cos_rep > 0.999999 and rel_rep < 2e-3, (
                        f"P0-2 HX6 W6A8 T={t_tok} bm={bm_env} iter {it}: cos={cos_rep:.7f}, rel={rel_rep:.6f}"
                    )
        finally:
            if prev_bm is None:
                os.environ.pop("B12X_HX6_MOE_PREFILL_BM", None)
            else:
                os.environ["B12X_HX6_MOE_PREFILL_BM"] = prev_bm


@pytest.mark.parametrize("rows_t", [1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 129])
@pytest.mark.parametrize("rw_dtype", [torch.float32, torch.bfloat16])
def test_hx6_moe_prefill_fc2_n512_i128_quarter_boundaries(rows_t, rw_dtype, monkeypatch):
    """TP4 (I=128) multi-N-tile FC2 kernel must match fc2_sm89 across all 4-quarter boundaries."""
    device = _require_sm89()
    H, I, E, top_k = 2048, 128, 32, 8
    torch.manual_seed(2026 + rows_t)
    w13_u32 = torch.randint(0, 2**31 - 1, (E, 2 * I, (H // 16) * 3), dtype=torch.int32, device=device).view(torch.uint32)
    s13 = torch.rand((E, 2 * I, H // 128), dtype=torch.float16, device=device) * 0.02 + 0.005
    w2_u32 = torch.randint(0, 2**31 - 1, (E, H, (I // 16) * 3), dtype=torch.int32, device=device).view(torch.uint32)
    s2 = torch.rand((E, H, I // 128), dtype=torch.float16, device=device) * 0.02 + 0.005
    sign_gu = torch.randint(0, 2**31 - 1, (H // 32,), dtype=torch.int32, device=device).view(torch.uint32)
    sign_dn = torch.randint(0, 2**31 - 1, (I // 32,), dtype=torch.int32, device=device).view(torch.uint32)
    w13_p, s13_p, w2_p, s2_p, sgu, sdn = prepare_hx6_moe_weights(w13_u32, s13, w2_u32, s2, sign_gu, sign_dn)

    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "0")
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_BM", "64")
    ws = torch.empty(hx6_moe_workspace_bytes(rows_t, H, I, E, top_k) + 4096, dtype=torch.uint8, device=device)
    x = torch.randn((rows_t, H), dtype=torch.bfloat16, device=device)
    rids = torch.arange(top_k, dtype=torch.int32, device=device).unsqueeze(0).expand(rows_t, top_k).contiguous()
    rws = torch.softmax(torch.randn((rows_t, top_k), dtype=torch.float32, device=device), dim=-1).to(rw_dtype).contiguous()
    out_ref = torch.empty((rows_t, H), dtype=torch.bfloat16, device=device)
    out_new = torch.empty((rows_t, H), dtype=torch.bfloat16, device=device)

    monkeypatch.setenv("B12X_HX6_MOE_FC2_N512", "0")
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, rids, rws, out_ref, ws)
    monkeypatch.setenv("B12X_HX6_MOE_FC2_N512", "1")
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, rids, rws, out_new, ws)
    torch.cuda.synchronize()
    assert torch.isfinite(out_new).all()
    rel = float((out_ref.float() - out_new.float()).abs().sum() / (out_ref.float().abs().sum() + 1e-8))
    assert rel < 1e-3, f"n512_i128 parity failure at rows={rows_t}: rel={rel}"


def test_hx6_moe_prefill_fc2_n512_i128_zero_valid_and_threshold(monkeypatch):
    """Verify active_groups==0 exact zeroing and geometry-aware auto prefill threshold (256 for I=128, 128 for I=256)."""
    monkeypatch.delenv("B12X_HX6_MOE_PREFILL_THRESHOLD", raising=False)
    assert _moe_prefill_threshold(128) == 256
    assert _moe_prefill_threshold(256) == 128
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "auto")
    assert _moe_prefill_threshold(128) == 256
    assert _moe_prefill_threshold(256) == 128
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "64")
    assert _moe_prefill_threshold(128) == 64

    device = _require_sm89()
    H, I, E, top_k, T = 2048, 128, 32, 8, 256
    w13_u32 = torch.zeros((E, 2 * I, (H // 16) * 3), dtype=torch.int32, device=device).view(torch.uint32)
    s13 = torch.ones((E, 2 * I, H // 128), dtype=torch.float16, device=device)
    w2_u32 = torch.zeros((E, H, (I // 16) * 3), dtype=torch.int32, device=device).view(torch.uint32)
    s2 = torch.ones((E, H, I // 128), dtype=torch.float16, device=device)
    sign_gu = torch.zeros((H // 32,), dtype=torch.int32, device=device).view(torch.uint32)
    sign_dn = torch.zeros((I // 32,), dtype=torch.int32, device=device).view(torch.uint32)
    w13_p, s13_p, w2_p, s2_p, sgu, sdn = prepare_hx6_moe_weights(w13_u32, s13, w2_u32, s2, sign_gu, sign_dn)
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "0")
    monkeypatch.setenv("B12X_HX6_MOE_FC2_N512", "1")
    ws = torch.empty(hx6_moe_workspace_bytes(T, H, I, E, top_k) + 4096, dtype=torch.uint8, device=device)
    x = torch.randn((T, H), dtype=torch.bfloat16, device=device)
    rids = torch.zeros((T, top_k), dtype=torch.int32, device=device)
    rws = torch.ones((T, top_k), dtype=torch.float32, device=device)
    out = torch.full((T, H), 9.0, dtype=torch.bfloat16, device=device)
    nvt0 = torch.zeros((1,), dtype=torch.int32, device=device)
    hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, rids, rws, out, ws, num_valid_tokens=nvt0)
    torch.cuda.synchronize()
    assert float(out.abs().max()) == 0.0


def test_hx8_linear_odd_m_k128_halfwarp_no_deadlock():
    """Regression test: odd M * num_kb (e.g. M=3,5,7 at TP4 K=128) must not deadlock half-warp FWHT/amax shuffles."""
    import torch
    from b12x.quantization.hexint._sm89_hexint import (
        prepare_hx8_linear_weight, hx8_linear_out, hx8_linear_workspace_bytes,
    )
    if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 8 or torch.cuda.get_device_capability()[1] != 9:
        pytest.skip("SM89 CUDA required")
    dev = torch.device("cuda:0")
    N, K = 2048, 128
    w_i8 = torch.randint(-127, 128, (N, K), dtype=torch.int8, device=dev)
    s_f16 = torch.ones((N, K // 128), dtype=torch.float16, device=dev) * 0.01
    sb = torch.zeros((K // 32,), dtype=torch.uint32, device=dev)
    wp, sp, sb = prepare_hx8_linear_weight(w_i8, s_f16, sb)
    ws = torch.empty((hx8_linear_workspace_bytes(16, K, N) + 65536,), dtype=torch.uint8, device=dev)
    for M in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        x = torch.randn((M, K), dtype=torch.bfloat16, device=dev)
        out = torch.empty((M, N), dtype=torch.bfloat16, device=dev)
        hx8_linear_out(x, wp, sp, sb, out, ws)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"Non-finite output at M={M}, K=128"


# ---------------------------------------------------------------------------
# 6. Wave 3 Item 6: Mid-Batch W6A8 Verify (M >= 16) & HX8 Mid-M Audit (TP2 & TP4)
# ---------------------------------------------------------------------------


def test_hexint_sm89_source_preserves_halfwarp_hw_mask() -> None:
    """Static audit: all half-warp FWHT/amax reductions use isolated hw_mask (never 0xFFFFFFFFu)."""
    src = _SOURCE.read_text()
    hw_mask_expr = "(lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u"
    hw_mask_expr_u = "(lane_u < 16u) ? 0x0000FFFFu : 0xFFFF0000u"
    assert src.count(hw_mask_expr) >= 3, "Wave 2 half-warp hw_mask fixes must stay intact"
    assert hw_mask_expr_u in src, "New hx6_moe_verify_fc1_bm16_sm89 must use isolated hw_mask"
    assert "void hx6_moe_verify_fc1_bm16_sm89" in src
    assert "void hx6_moe_verify_fc2_bm16_sm89" in src
    assert "const bool has_ms1 = (bm + 16 < M);" in src


def test_hx6_moe_w6a8_verify_threshold_and_regime_dispatch_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify B12X_HX6_MOE_W6A8_VERIFY_MIN_M parsing, precedence, and TP2/TP4 regime boundaries."""
    monkeypatch.delenv("B12X_HX6_MOE_PREFILL_THRESHOLD", raising=False)
    monkeypatch.delenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", raising=False)

    assert _moe_w6a8_verify_min_m(256) == 64
    assert _moe_w6a8_verify_min_m(128) == 96
    assert _moe_w6a8_verify_min_m(None) == 64

    # Default auto: TP2 (I=256) decode 1..63, verify_w6a8 64..128, prefill >=129
    assert _hx6_moe_regime(1, 256) == "decode"
    assert _hx6_moe_regime(16, 256) == "decode"
    assert _hx6_moe_regime(32, 256) == "decode"
    assert _hx6_moe_regime(63, 256) == "decode"
    assert _hx6_moe_regime(64, 256) == "verify_w6a8"
    assert _hx6_moe_regime(96, 256) == "verify_w6a8"
    assert _hx6_moe_regime(128, 256) == "verify_w6a8"
    assert _hx6_moe_regime(129, 256) == "prefill"
    assert _hx6_moe_regime(512, 256) == "prefill"

    # Default auto: TP4 (I=128) decode 1..95, verify_w6a8 96..256, prefill >=257
    assert _hx6_moe_regime(1, 128) == "decode"
    assert _hx6_moe_regime(32, 128) == "decode"
    assert _hx6_moe_regime(64, 128) == "decode"
    assert _hx6_moe_regime(95, 128) == "decode"
    assert _hx6_moe_regime(96, 128) == "verify_w6a8"
    assert _hx6_moe_regime(128, 128) == "verify_w6a8"
    assert _hx6_moe_regime(256, 128) == "verify_w6a8"
    assert _hx6_moe_regime(257, 128) == "prefill"
    assert _hx6_moe_regime(512, 128) == "prefill"

    # Explicit verify min M=16 (e.g. C=2 W=8 or C=4 W=4)
    monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", "16")
    assert _moe_w6a8_verify_min_m(256) == 16
    assert _hx6_moe_regime(15, 256) == "decode"
    assert _hx6_moe_regime(16, 256) == "verify_w6a8"
    assert _hx6_moe_regime(15, 128) == "decode"
    assert _hx6_moe_regime(16, 128) == "verify_w6a8"

    # I > 512 safely falls back to decode below prefill threshold
    assert _hx6_moe_regime(64, 640) == "decode"
    assert _hx6_moe_regime(256, 640) == "prefill"

    # Prefill threshold takes strict precedence over verify_min_m
    monkeypatch.setenv("B12X_HX6_MOE_PREFILL_THRESHOLD", "0")
    assert _hx6_moe_regime(1, 256) == "prefill"
    assert _hx6_moe_regime(32, 128) == "prefill"
    monkeypatch.delenv("B12X_HX6_MOE_PREFILL_THRESHOLD", raising=False)

    # Off / disabled switches cleanly back to W6A16 decode
    for token in ("off", "none", "disabled", "false", "OFF"):
        monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", token)
        assert _moe_w6a8_verify_min_m(256) is None
        assert _hx6_moe_regime(64, 256) == "decode"
        assert _hx6_moe_regime(128, 128) == "decode"
        assert _hx6_moe_regime(257, 128) == "prefill"

    # Invalid values raise ValueError
    for bad in ("0", "-1"):
        monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", bad)
        with pytest.raises(ValueError, match="B12X_HX6_MOE_W6A8_VERIFY_MIN_M"):
            _moe_w6a8_verify_min_m(256)


@pytest.mark.parametrize("i_size", [256, 128, 512])
@pytest.mark.parametrize("verify_env", ["auto", "16", "64", "off"])
def test_hx6_moe_workspace_monotonic_tp2_and_tp4_all_modes_cpu(
    i_size: int, verify_env: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """hx6_moe_workspace_bytes must be monotonic over M=1..512 and cover every active regime."""
    monkeypatch.delenv("B12X_HX6_MOE_PREFILL_THRESHOLD", raising=False)
    monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", verify_env)

    h, e, top_k = 2048, 256, 8
    ms = (1, 2, 8, 15, 16, 17, 31, 32, 33, 48, 64, 96, 128, 129, 192, 255, 256, 257, 512)
    prev = 0
    for m in ms:
        ws = hx6_moe_workspace_bytes(m, h, i_size, e, top_k)
        assert ws >= prev, f"non-monotonic workspace at I={i_size} env={verify_env} M={m}: {ws} < {prev}"
        assert (ws % 256) == 0
        regime = _hx6_moe_regime(m, i_size)
        if regime == "decode":
            need = _hx6_decode_workspace_for_t(m, h, i_size, e, top_k)
        elif regime == "verify_w6a8":
            need = _hx6_verify_w6a8_workspace_for_t(m, h, i_size, e, top_k)
        else:
            need = _hx6_prefill_workspace_for_t(m, h, i_size, e, top_k)
        assert ws >= need, (
            f"workspace under-allocated for I={i_size} env={verify_env} M={m} ({regime}): {ws} < {need}"
        )
        prev = ws


_QWEN4_TP2_AND_TP4_DENSE_SHAPES = (
    # TP2 (2x RTX 4090 D)
    (6176, 2048),  # GDN in_proj_qkvzba
    (6144, 2048),  # GDN in_proj_qkvz
    (32, 2048),    # GDN in_proj_ba (narrow-N exact W8A16)
    (2048, 2048),  # GDN out_proj / QSA o_proj
    (5120, 2048),  # QSA qkv_proj
    (512, 2048),   # shared_expert gate_up_proj
    (2048, 256),   # shared_expert down_proj
    # TP4 (8x RTX 4090 D DP2xTP4)
    (3088, 2048),  # GDN in_proj_qkvzba
    (3072, 2048),  # GDN in_proj_qkvz
    (16, 2048),    # GDN in_proj_ba (narrow-N exact W8A16)
    (2048, 1024),  # GDN out_proj / QSA o_proj
    (2560, 2048),  # QSA qkv_proj
    (256, 2048),   # shared_expert gate_up_proj
    (2048, 128),   # shared_expert down_proj (K=128 single RHT block!)
)


@pytest.mark.parametrize("shape", _QWEN4_TP2_AND_TP4_DENSE_SHAPES)
def test_hx8_mid_all_tp2_and_tp4_dense_shapes_workspace_and_policy_cpu(
    shape: tuple[int, int],
) -> None:
    """Verify monotonic HX8 workspace and W8A8 mid-M dispatch across all 7 TP2 + 7 TP4 shapes."""
    n, k = shape
    prev = 0
    for m in (1, 3, 8, 9, 15, 16, 17, 31, 32, 33, 48, 64, 65, 128, 192, 256, 512):
        ws = hx8_linear_workspace_bytes(m, k, n)
        assert ws >= prev, f"non-monotonic HX8 workspace ({n},{k}) M={m}: {ws} < {prev}"
        assert (ws % 256) == 0
        prev = ws

    # Audit fix: TP2 shared_expert.gate_up_proj (512, 2048) at M=256 uses m32n64+split_k
    # (4*8 == 32 tiles <= 32) instead of falling through to 32-CTA m64n64.
    if n == 512:
        assert _hx8_use_m32n64(256, 512) is True
    if n == 256:
        assert _hx8_use_m32n64(256, 256) is True
    if n > 64:
        for m in (9, 16, 17, 32, 48, 64):
            assert _hx8_use_m32n64(m, n) is True


@pytest.mark.parametrize("i_size,verify_min", [(256, "auto"), (256, "16"), (128, "auto"), (128, "16")])
def test_hx6_moe_verify_w6a8_bm16_tp2_and_tp4_m1_to_512(
    i_size: int, verify_min: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM89 CUDA parity for mid-batch W6A8 (BM=16) MoE verify across M=1..512 for TP2 (I=256) & TP4 (I=128)."""
    dev = _require_sm89()
    monkeypatch.delenv("B12X_HX6_MOE_PREFILL_THRESHOLD", raising=False)
    monkeypatch.setenv("B12X_HX6_MOE_W6A8_VERIFY_MIN_M", verify_min)

    e, top_k, h = 64, 8, 2048
    w13_u, s13, w2_u, s2, w13_p, s13_p, w2_p, s2_p, sgu, sdn = _make_hx6_moe_fixture(
        e, h, i_size, dev, seed=9400 + i_size + (16 if verify_min == "16" else 32)
    )
    ws = torch.empty((hx6_moe_workspace_bytes(512, h, i_size, e, top_k),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(9500 + i_size)

    for t_tok in (1, 8, 15, 16, 17, 31, 32, 48, 64, 96, 128, 192, 256, 512):
        x = (torch.randn((t_tok, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
        logits = torch.randn((t_tok, e), generator=gen)
        vals, ids = torch.topk(logits, top_k, dim=-1)
        # Force hot-expert skew (>16 routes) on expert 0 to exercise multi-group BM=16 splitting
        if t_tok >= 16:
            ids[:, 0] = 0
        weights = torch.softmax(vals, dim=-1).to(torch.float32).to(dev)
        ids = ids.to(torch.int32).to(dev)

        out = torch.full((t_tok, h), float("nan"), dtype=torch.bfloat16, device=dev)
        hx6_moe_out(x, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids, weights, out, ws)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in HX6 MoE I={i_size} min={verify_min} M={t_tok}"

        regime = _hx6_moe_regime(t_tok, i_size)
        check_t = min(t_tok, 64)
        ref = hx6_moe_reference(
            x[:check_t], w13_u, s13, w2_u, s2, sgu, sdn, ids[:check_t], weights[:check_t],
            quantize_activations=(regime != "decode"),
        )
        cos, rel = _cosine_and_rel_err(out[:check_t], ref)
        assert cos > 0.99997 and rel < 0.009, (
            f"HX6 MoE {regime} I={i_size} min={verify_min} M={t_tok}: cos={cos:.7f}, rel={rel:.6f}"
        )

    # Edge cases inside verify_w6a8: n_valid < T, n_valid == 0, and all -1 routes
    t_edge = (96 if i_size <= 128 else 64) if verify_min == "auto" else 16
    assert _hx6_moe_regime(t_edge, i_size) == "verify_w6a8"
    x_e = (torch.randn((t_edge, h), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    ids_e = torch.randint(0, e, (t_edge, top_k), generator=gen, dtype=torch.int32)
    ids_e[1, :] = -1
    ids_e = ids_e.to(dev)
    wts_e = torch.softmax(torch.randn((t_edge, top_k), generator=gen), dim=-1).to(torch.bfloat16).to(dev)

    nvt_half = torch.tensor([t_edge // 2], dtype=torch.int32, device=dev)
    out_e = torch.full((t_edge, h), float("nan"), dtype=torch.bfloat16, device=dev)
    hx6_moe_out(x_e, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids_e, wts_e, out_e, ws, num_valid_tokens=nvt_half)
    torch.cuda.synchronize()
    assert torch.isfinite(out_e).all()
    assert torch.all(out_e[1] == 0), "all -1 routes must zero output in verify_w6a8"
    assert torch.all(out_e[t_edge // 2 :] == 0), "padded rows must zero output in verify_w6a8"

    nvt0 = torch.tensor([0], dtype=torch.int32, device=dev)
    out_z = torch.full((t_edge, h), 7.0, dtype=torch.bfloat16, device=dev)
    hx6_moe_out(x_e, w13_p, s13_p, w2_p, s2_p, sgu, sdn, ids_e, wts_e, out_z, ws, num_valid_tokens=nvt0)
    torch.cuda.synchronize()
    assert torch.all(out_z == 0), "n_valid==0 must zero output in verify_w6a8"


@pytest.mark.parametrize(
    "shape",
    [(3088, 2048), (3072, 2048), (16, 2048), (2048, 1024), (2560, 2048), (256, 2048), (2048, 128)],
)
def test_hx8_mid_all_tp4_dense_shapes_odd_m_and_m32_tile_skip(shape: tuple[int, int]) -> None:
    """Verify W8A8 m32n64 has_ms1 skip & K=128 odd-M correctness across all 7 TP4 dense shapes."""
    dev = _require_sm89()
    n, k = shape
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=9600 + n + k)
    ws = torch.empty((hx8_linear_workspace_bytes(256, k, n),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(9700 + n)

    for m in (9, 13, 16, 17, 31, 32, 33, 47, 48, 64, 128, 256):
        x = (torch.randn((m, k), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx8_linear_out(x, w_p, s_p, sign_bits, out, ws)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"NaN/Inf in TP4 HX8 ({n},{k}) M={m}"
        ref = hx8_linear_reference(x, w_i8, s_f16, sign_bits, quantize_activations=(n > 64))
        cos, rel = _cosine_and_rel_err(out, ref)
        assert cos > 0.99998 and rel < 0.006, (
            f"TP4 HX8 ({n},{k}) M={m}: cos={cos:.7f}, rel={rel:.6f}"
        )


# ---------------------------------------------------------------------------
# 7. Wave 4 Upgrade P1: BM=128 2-Stage W8A8 HX8 Prefill & SwiGLU+RHT-128 Fusion
# ---------------------------------------------------------------------------


def test_zero_register_spills_all_kernels_sm121a() -> None:
    """Prove 0 stack frame and 0 register spills across all kernels on sm_121a too."""
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / "hexint_sm121a.cubin"
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "--use_fast_math",
                "-std=c++17",
                "--ptxas-options=-v",
                "--cubin",
                "-arch=sm_121a",
                "-o",
                str(out_cubin),
                str(_SOURCE),
            ],
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0 and "Unsupported gpu architecture" in (proc.stderr + proc.stdout):
            pytest.skip("nvcc does not support sm_121a")
        assert proc.returncode == 0, f"sm_121a nvcc failed:\n{proc.stderr}\n{proc.stdout}"
        assert out_cubin.is_file() and out_cubin.read_bytes().startswith(b"\x7fELF")

    log = proc.stderr + "\n" + proc.stdout
    entries = re.findall(
        r"Function properties for (\w+)\s*\n\s*(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads",
        log,
    )
    found = {name: (int(st), int(ss), int(sl)) for name, st, ss, sl in entries}
    for kname in _KERNELS:
        assert kname in found, f"kernel {kname!r} missing from sm_121a ptxas report"
        stack, spill_st, spill_ld = found[kname]
        assert stack == 0 and spill_st == 0 and spill_ld == 0, (
            f"sm_121a kernel {kname} spilled: stack={stack}, stores={spill_st}, loads={spill_ld}"
        )


def test_p1_hx8_prefill_bm128_env_and_dispatch_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wave 4 P1 cubin arch routing, env toggle, and BM=128/BN=128 vs BM=128/BN=64 selection."""
    assert _cubin_arch_for_capability((8, 9)) == "sm_89"
    assert _cubin_arch_for_capability((12, 0)) == "sm_120a"
    assert _cubin_arch_for_capability((12, 1)) == "sm_121a"

    monkeypatch.delenv("B12X_HX8_PREFILL_BM128", raising=False)
    assert _hx8_prefill_bm128_enabled() is False
    for val in ("1", "true", "ON", "yes"):
        monkeypatch.setenv("B12X_HX8_PREFILL_BM128", val)
        assert _hx8_prefill_bm128_enabled() is True
    for val in ("0", "false", "off", "NO"):
        monkeypatch.setenv("B12X_HX8_PREFILL_BM128", val)
        assert _hx8_prefill_bm128_enabled() is False

    monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "1")
    # Wide prefill (M=4096) on RTX 4090 D (114 SMs) -> BM=128, BN=128
    for n in (2048, 2560, 3088, 5120, 6176):
        assert _hx8_prefill_kernel_spec(4096, n, sm_count=114) == (
            "hx8_gemm_w8a8_m128n128_sm89", 128, 128, 512
        )
    # Narrow TP4/TP2 shards -> BM=128, BN=64 (2 CTAs/SM occupancy)
    assert _hx8_prefill_kernel_spec(4096, 256, sm_count=114) == (
        "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
    )
    assert _hx8_prefill_kernel_spec(1024, 512, sm_count=114) == (
        "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
    )
    assert _hx8_prefill_kernel_spec(256, 6176, sm_count=114) == (
        "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
    )
    assert _hx8_prefill_kernel_spec(512, 6176, sm_count=114) == (
        "hx8_gemm_w8a8_m128n128_sm89", 128, 128, 512
    )
    # GB10 Spark (48 SMs) selection
    assert _hx8_prefill_kernel_spec(1024, 2048, sm_count=48) == (
        "hx8_gemm_w8a8_m128n128_sm89", 128, 128, 512
    )
    assert _hx8_prefill_kernel_spec(512, 512, sm_count=48) == (
        "hx8_gemm_w8a8_m128n64_sm89", 128, 64, 256
    )
    # M < 256 stays on BM=64
    assert _hx8_prefill_kernel_spec(128, 6176, sm_count=114)[1] == 64

    # Toggle off cleanly restores BM=64 baseline across all shapes
    monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "0")
    for m in (256, 512, 1024, 4096):
        for n in (256, 512, 2048, 6176):
            kname, bm, _, _ = _hx8_prefill_kernel_spec(m, n, sm_count=114)
            assert bm == 64 and kname in ("hx8_gemm_w8a8_m64n64_sm89", "hx8_gemm_w8a8_m64n128_sm89")


def test_p1_hx8_prequant_and_swiglu_validation_and_source_cpu() -> None:
    """Verify P1 source invariants (attribution + hw_mask) and CPU shape/edge validation."""
    src = _SOURCE.read_text(encoding="utf-8")
    assert "MiaAI-Lab / TensorFold" in src
    assert "void hx8_gemm_w8a8_m128n128_sm89" in src
    assert "void hx8_gemm_w8a8_m128n64_sm89" in src
    assert "void hx8_swiglu_rht128_int8_sm89" in src
    assert src.count("(lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u") >= 4

    # M=0 no-ops succeed without touching CUDA
    sb = torch.zeros((256 // 32,), dtype=torch.uint32)
    w_p = torch.zeros((2048 // 16, 256 // 128, 4, 4, 32), dtype=torch.uint32)
    s_p = torch.ones((2048 // 16, 256 // 128, 16), dtype=torch.float16)
    ws = torch.zeros((4096,), dtype=torch.uint8)
    hx8_prep_rht128_int8_out(
        torch.empty((0, 256), dtype=torch.bfloat16), sb,
        torch.empty((0, 256), dtype=torch.int8), torch.empty((0, 2), dtype=torch.float32),
    )
    hx8_swiglu_rht128_int8_out(
        torch.empty((0, 512), dtype=torch.bfloat16), sb,
        torch.empty((0, 256), dtype=torch.int8), torch.empty((0, 2), dtype=torch.float32),
    )
    hx8_linear_prequant_out(
        torch.empty((0, 256), dtype=torch.int8), torch.empty((0, 2), dtype=torch.float32),
        w_p, s_p, torch.empty((0, 2048), dtype=torch.bfloat16), ws,
    )
    hx8_swiglu_down_out(
        torch.empty((0, 512), dtype=torch.bfloat16), w_p, s_p, sb,
        torch.empty((0, 2048), dtype=torch.bfloat16), ws,
    )

    # Validation checks fail closed with ValueError
    with pytest.raises(ValueError, match="K % 128"):
        hx8_prep_rht128_int8_out(
            torch.empty((4, 192), dtype=torch.bfloat16), sb,
            torch.empty((4, 192), dtype=torch.int8), torch.empty((4, 1), dtype=torch.float32),
        )
    with pytest.raises(ValueError, match="256"):
        hx8_swiglu_rht128_int8_out(
            torch.empty((4, 384), dtype=torch.bfloat16), sb,
            torch.empty((4, 192), dtype=torch.int8), torch.empty((4, 1), dtype=torch.float32),
        )
    w_narrow = torch.zeros((64 // 16, 256 // 128, 4, 4, 32), dtype=torch.uint32)
    s_narrow = torch.ones((64 // 16, 256 // 128, 16), dtype=torch.float16)
    with pytest.raises(ValueError, match="N > 64"):
        hx8_linear_prequant_out(
            torch.empty((4, 256), dtype=torch.int8), torch.empty((4, 2), dtype=torch.float32),
            w_narrow, s_narrow, torch.empty((4, 64), dtype=torch.bfloat16), ws,
        )
    with pytest.raises(ValueError, match="N > 64"):
        hx8_swiglu_down_out(
            torch.empty((4, 512), dtype=torch.bfloat16), w_narrow, s_narrow, sb,
            torch.empty((4, 64), dtype=torch.bfloat16), ws,
        )


@pytest.mark.parametrize("shape", [(6176, 2048), (3088, 2048), (2048, 2048), (512, 2048), (256, 2048), (2048, 256)])
def test_p1_hx8_bm128_prefill_parity_and_toggle_cuda(
    shape: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """SM89 CUDA parity for BM=128 2-stage W8A8 HX8 prefill vs BM=64 baseline and FP32 oracle."""
    dev = _require_sm89()
    n, k = shape
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=9800 + n + k)
    ws = torch.empty((hx8_linear_workspace_bytes(4096, k, n),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(9900 + n)

    for m in (256, 257, 385, 512, 1024, 4096):
        x = (torch.randn((m, k), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
        out_bm128 = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        out_bm64 = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)

        monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "1")
        hx8_linear_out(x, w_p, s_p, sign_bits, out_bm128, ws)
        monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "0")
        hx8_linear_out(x, w_p, s_p, sign_bits, out_bm64, ws)
        torch.cuda.synchronize(dev)

        assert torch.isfinite(out_bm128).all()
        # Identical W8A8 math & INT8 activation quantization -> tight parity vs BM=64 & FP32 W8A8 ref
        cos_toggle, rel_toggle = _cosine_and_rel_err(out_bm128, out_bm64)
        assert cos_toggle > 0.999999 and rel_toggle < 1e-3, (
            f"BM128 vs BM64 drift ({n},{k}) M={m}: cos={cos_toggle:.7f}, rel={rel_toggle:.6f}"
        )
        check_m = min(m, 128)
        ref = hx8_linear_reference(x[:check_m], w_i8, s_f16, sign_bits, quantize_activations=True)
        cos_ref, rel_ref = _cosine_and_rel_err(out_bm128[:check_m], ref)
        assert cos_ref > 0.99998 and rel_ref < 0.006, (
            f"BM128 vs ref ({n},{k}) M={m}: cos={cos_ref:.7f}, rel={rel_ref:.6f}"
        )


@pytest.mark.parametrize("round_silu", [True, False])
def test_p1_hx8_prequant_and_swiglu_down_cuda_and_graph(round_silu: bool) -> None:
    """SM89 CUDA parity & deterministic CUDA graph replay for shared pre-quant and fused SwiGLU->HX8 down."""
    dev = _require_sm89()
    n, k = 2048, 256
    w_i8, s_f16, w_p, s_p, sign_bits = _make_hx8_fixture(n, k, dev, seed=9950 + int(round_silu))
    ws = torch.empty((hx8_linear_workspace_bytes(1024, k, n),), dtype=torch.uint8, device=dev)
    gen = torch.Generator(device="cpu").manual_seed(9960 + int(round_silu))

    for m in (8, 16, 64, 256, 257, 1024):
        gate_up = (torch.randn((m, 2 * k), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
        out_fused = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx8_swiglu_down_out(gate_up, w_p, s_p, sign_bits, out_fused, ws, round_silu=round_silu)

        # Reference: SwiGLU -> BF16 -> prequant -> prequant linear
        g = gate_up[:, :k].float()
        u = gate_up[:, k:].float()
        sg = torch.nn.functional.silu(g)
        if round_silu:
            sg = sg.to(torch.bfloat16).float()
        inter = (sg * u).to(torch.bfloat16).contiguous()

        x_q = torch.empty((m, k), dtype=torch.int8, device=dev)
        x_s = torch.empty((m, k // 128), dtype=torch.float32, device=dev)
        hx8_prep_rht128_int8_out(inter, sign_bits, x_q, x_s)
        out_preq = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx8_linear_prequant_out(x_q, x_s, w_p, s_p, out_preq, ws)

        out_std = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx8_linear_out(inter, w_p, s_p, sign_bits, out_std, ws)
        torch.cuda.synchronize(dev)

        if m >= 64:
            assert torch.equal(out_preq, out_std), f"prequant path mismatch at M={m}"
            cos, rel = _cosine_and_rel_err(out_fused, out_std)
            assert cos > 0.99999 and rel < 2e-3, f"fused SwiGLU->HX8 drift at M={m}: cos={cos:.7f}, rel={rel:.6f}"
        else:
            # For M < 64, hx8_linear_out uses W8A16 decode while prequant/fused use W8A8 m32n64.
            assert torch.isfinite(out_preq).all() and torch.isfinite(out_fused).all()
            cos_p, rel_p = _cosine_and_rel_err(out_preq, out_std)
            assert cos_p > 0.9995 and rel_p < 0.02, f"prequant vs decode drift at M={m}: cos={cos_p:.7f}, rel={rel_p:.6f}"
            cos_f, rel_f = _cosine_and_rel_err(out_fused, out_preq)
            assert cos_f > 0.9999 and rel_f < 0.01, f"fused vs prequant drift at M={m}: cos={cos_f:.7f}, rel={rel_f:.6f}"

    # Deterministic CUDA graph replay for fused SwiGLU->HX8 down
    m_g = 256
    gu_buf = (torch.randn((m_g, 2 * k), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    out_buf = torch.empty((m_g, n), dtype=torch.bfloat16, device=dev)
    hx8_swiglu_down_out(gu_buf, w_p, s_p, sign_bits, out_buf, ws, round_silu=round_silu)
    torch.cuda.synchronize(dev)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        hx8_swiglu_down_out(gu_buf, w_p, s_p, sign_bits, out_buf, ws, round_silu=round_silu)
    out_buf.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)
    snap = out_buf.clone()
    assert torch.isfinite(snap).all()
    out_buf.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize(dev)
    assert torch.equal(out_buf, snap)


# ---------------------------------------------------------------------------
# Dense HexInt6 (HX6) Linear Tests
# ---------------------------------------------------------------------------


_DENSE_HX6_SHAPES = (
    (512, 2048),
    (2048, 2048),
    (5376, 5376),
    (21504, 5376),
    (5376, 21504),
)


def _make_hx6_linear_fixture(n: int, k: int, device: torch.device, seed: int = 2468):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = torch.randint(-31, 32, (n, k), generator=gen, dtype=torch.int8)
    w_u32 = pack_16x6b_torch(q).to(device)
    s_f16 = (
        torch.rand((n, k // 128), generator=gen, dtype=torch.float32) * 0.02 + 0.002
    ).to(torch.float16).to(device)
    sign_bits = pack_rht_signs_u32(seed, k, device=device)
    w_packed, s_packed, sign_bits = prepare_hx6_linear_weight(w_u32, s_f16, sign_bits)
    return w_u32, s_f16, w_packed, s_packed, sign_bits


@pytest.mark.parametrize("shape", [(256, 512), (512, 2048), (2048, 2048)])
def test_prepare_hx6_linear_weight_bit_exact(shape: tuple[int, int]) -> None:
    dev = _require_sm89()
    n, k = shape
    gen = torch.Generator(device="cpu").manual_seed(901 + n + k)
    q = torch.randint(-31, 32, (n, k), generator=gen, dtype=torch.int8)
    w_u32 = pack_16x6b_torch(q).to(dev)
    s_f16 = torch.randn((n, k // 128), generator=gen, dtype=torch.float32).to(torch.float16).to(dev)
    sign_bits = pack_rht_signs_u32(11, k, device=dev)

    alloc_count = 0

    def alloc(sh, *, dtype, device):
        nonlocal alloc_count
        alloc_count += 1
        return torch.empty(sh, dtype=dtype, device=device)

    w_p, s_p, sb_out = prepare_hx6_linear_weight(w_u32, s_f16, sign_bits, allocate=alloc)
    torch.cuda.synchronize()
    assert alloc_count == 2
    assert sb_out is sign_bits
    assert w_p.shape == (n // 16, k // 128, 4, 3, 32) and w_p.dtype == torch.uint32
    assert s_p.shape == (n // 16, k // 128, 16) and s_p.dtype == torch.float16

    w_ref, s_ref = repack_hx6_reference(w_u32.cpu().unsqueeze(0), s_f16.cpu().unsqueeze(0))
    assert torch.equal(w_p.cpu(), w_ref[0])
    assert torch.equal(s_p.cpu().view(torch.uint16), s_ref[0].view(torch.uint16))


@pytest.mark.parametrize("shape", _DENSE_HX6_SHAPES)
def test_hx6_linear_all_shapes_and_regimes(shape: tuple[int, int]) -> None:
    dev = _require_sm89()
    n, k = shape
    w_u32, s_f16, w_p, s_p, sign_bits = _make_hx6_linear_fixture(n, k, dev, seed=1300 + n + k)

    ws_bytes = hx6_linear_workspace_bytes(512, k, n)
    ws = torch.empty((ws_bytes,), dtype=torch.uint8, device=dev)

    gen = torch.Generator(device="cpu").manual_seed(1777 + n)
    for m in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512):
        x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx6_linear_out(x, w_p, s_p, sign_bits, out, ws)
        torch.cuda.synchronize()

        assert torch.isfinite(out).all(), f"NaN/Inf in HX6 ({n},{k}) M={m}"
        ref = hx6_linear_reference(x, w_u32, s_f16, sign_bits, quantize_activations=(m > 8))
        cos, rel = _cosine_and_rel_err(out, ref)
        assert cos > 0.99998 and rel < 0.006, (
            f"HX6 ({n},{k}) M={m}: cos={cos:.7f}, rel={rel:.6f}"
        )


def test_hx6_linear_m0_and_3d_and_zero_input() -> None:
    dev = _require_sm89()
    n, k = 512, 2048
    w_u32, s_f16, w_p, s_p, sign_bits = _make_hx6_linear_fixture(n, k, dev, seed=1404)
    ws = torch.empty((hx6_linear_workspace_bytes(16, k, n),), dtype=torch.uint8, device=dev)

    # M=0 no-op
    x0 = torch.empty((0, k), dtype=torch.bfloat16, device=dev)
    o0 = torch.empty((0, n), dtype=torch.bfloat16, device=dev)
    hx6_linear_out(x0, w_p, s_p, sign_bits, o0, ws)

    # 3D input [B, S, K]
    x3 = torch.randn((2, 4, k), dtype=torch.bfloat16, device=dev) * 0.25
    o3 = torch.empty((2, 4, n), dtype=torch.bfloat16, device=dev)
    hx6_linear_out(x3, w_p, s_p, sign_bits, o3, ws)
    ref3 = hx6_linear_reference(x3, w_u32, s_f16, sign_bits, quantize_activations=False)
    cos, _ = _cosine_and_rel_err(o3, ref3)
    assert cos > 0.99999

    # Exact zero input in both W6A16 (M=4) and W6A8 (M=16)
    for m in (4, 16):
        xz = torch.zeros((m, k), dtype=torch.bfloat16, device=dev)
        oz = torch.full((m, n), 1.0, dtype=torch.bfloat16, device=dev)
        hx6_linear_out(xz, w_p, s_p, sign_bits, oz, ws)
        torch.cuda.synchronize()
        assert torch.all(oz == 0)


@pytest.mark.parametrize("m", [1, 8, 128])
def test_hx6_linear_cuda_graph_capture_and_deterministic_replay(m: int) -> None:
    dev = _require_sm89()
    n, k = 2048, 2048
    w_u32, s_f16, w_p, s_p, sign_bits = _make_hx6_linear_fixture(n, k, dev, seed=1600 + m)
    ws = torch.empty((hx6_linear_workspace_bytes(m, k, n),), dtype=torch.uint8, device=dev)

    x_buf = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.4
    out_buf = torch.empty((m, n), dtype=torch.bfloat16, device=dev)

    hx6_linear_out(x_buf, w_p, s_p, sign_bits, out_buf, ws)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hx6_linear_out(x_buf, w_p, s_p, sign_bits, out_buf, ws)

    x1 = torch.randn((m, k), dtype=torch.bfloat16, device=dev) * 0.5
    x_buf.copy_(x1)
    g.replay()
    torch.cuda.synchronize()
    res1 = out_buf.clone()

    out_buf.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out_buf, res1), f"HX6 CUDA graph replay non-deterministic at M={m}"

    ref1 = hx6_linear_reference(x1, w_u32, s_f16, sign_bits, quantize_activations=(m > 8))
    cos, _ = _cosine_and_rel_err(res1, ref1)
    assert cos > 0.99995


def test_hx6_linear_odd_m_k128_halfwarp_no_deadlock() -> None:
    """Regression test: odd M * num_kb (e.g. M=3,5,7 at K=128) must not deadlock half-warp shuffles."""
    dev = _require_sm89()
    n, k = 2048, 128
    gen = torch.Generator(device="cpu").manual_seed(1808)
    q = torch.randint(-31, 32, (n, k), generator=gen, dtype=torch.int8)
    w_u32 = pack_16x6b_torch(q).to(dev)
    s_f16 = torch.ones((n, k // 128), dtype=torch.float16, device=dev) * 0.01
    sb = torch.zeros((k // 32,), dtype=torch.uint32, device=dev)
    wp, sp, sb = prepare_hx6_linear_weight(w_u32, s_f16, sb)
    ws = torch.empty((hx6_linear_workspace_bytes(16, k, n) + 65536,), dtype=torch.uint8, device=dev)
    for m in (1, 2, 3, 4, 5, 6, 7, 8, 9):
        x = torch.randn((m, k), dtype=torch.bfloat16, device=dev)
        out = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        hx6_linear_out(x, wp, sp, sb, out, ws)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), f"Non-finite HX6 output at M={m}, K=128"


def test_hx6_linear_bm128_double_buffered_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify BM=128 (m128n128 and m128n64) double-buffered HX6 prefill kernels on SM89."""
    dev = _require_sm89()
    monkeypatch.setenv("B12X_HX8_PREFILL_BM128", "1")
    from b12x.quantization.hexint._sm89_hexint import _hx6_prefill_kernel_spec

    for shape, m, expected_kernel in (
        ((5376, 5376), 512, "hx6_gemm_w6a8_m128n128_sm89"),
        ((512, 2048), 2048, "hx6_gemm_w6a8_m128n64_sm89"),
    ):
        n, k = shape
        kname, _, _, _ = _hx6_prefill_kernel_spec(m, n, sm_count=114, allow_bm128=True)
        assert kname == expected_kernel
        w_u32, s_f16, w_p, s_p, sign_bits = _make_hx6_linear_fixture(n, k, dev, seed=2900 + n)
        ws = torch.empty((hx6_linear_workspace_bytes(m, k, n, device=dev),), dtype=torch.uint8, device=dev)
        gen = torch.Generator(device="cpu").manual_seed(2950 + n)
        x = (torch.randn((m, k), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).to(dev)
        out = torch.full((m, n), float("nan"), dtype=torch.bfloat16, device=dev)
        hx6_linear_out(x, w_p, s_p, sign_bits, out, ws)
        torch.cuda.synchronize(dev)
        assert torch.isfinite(out).all()
        ref = hx6_linear_reference(x, w_u32, s_f16, sign_bits, quantize_activations=True)
        cos, rel = _cosine_and_rel_err(out, ref)
        assert cos > 0.99998 and rel < 0.006, f"HX6 BM128 {expected_kernel}: cos={cos:.7f}, rel={rel:.6f}"


def test_dynamic_sm_count_helpers_and_workspace_sizing_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """CPU unit tests for dynamic SM count fallback, Green-Context/SM-cap clamping, and workspace sizing."""
    from types import SimpleNamespace
    import b12x._lib.utils.device as device_utils
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.quantization.hexint._sm89_hexint import (
        _hx6_decode_fc2_config,
        _hx6_prefill_kernel_spec,
        _sm_count_for as hexint_sm_count_for,
    )

    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert hexint_sm_count_for() == 114
    assert hexint_sm_count_for(torch.device("cuda:0")) == 114
    assert hexint_sm_count_for(torch.device("cpu")) == 114
    with limit_active_sm_count(64):
        assert hexint_sm_count_for() == 64

    props_by_idx = {
        0: SimpleNamespace(multi_processor_count=128),
        1: SimpleNamespace(multi_processor_count=114),
    }
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props_by_idx[int(idx)])

    assert hexint_sm_count_for() == 114
    assert hexint_sm_count_for(torch.device("cuda:0")) == 128
    assert hexint_sm_count_for(torch.device("cpu")) == 114
    with limit_active_sm_count(80, device=torch.device("cuda:0")):
        assert hexint_sm_count_for(torch.device("cuda:0")) == 80
        assert hexint_sm_count_for(torch.device("cuda:1")) == 114

    # Active CUDA Green Context partition clamps SM count below physical count.
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", lambda ordinal, **kw: 96 if ordinal == 0 else None)
    assert hexint_sm_count_for(torch.device("cuda:0")) == 96
    assert hexint_sm_count_for(torch.device("cuda:1")) == 114
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", lambda *a, **kw: None)

    # Cross-device workspace sizing must honor explicit device/sm_count rather than ambient current_device().
    ws_hx8_114 = hx8_linear_workspace_bytes(8, 2048, 464, sm_count=114)
    ws_hx8_128 = hx8_linear_workspace_bytes(8, 2048, 464, device=torch.device("cuda:0"))
    assert ws_hx8_128 > ws_hx8_114

    ws_hx6_lin_114 = hx6_linear_workspace_bytes(8, 2048, 464, sm_count=114)
    ws_hx6_lin_128 = hx6_linear_workspace_bytes(8, 2048, 464, device=torch.device("cuda:0"))
    assert ws_hx6_lin_128 > ws_hx6_lin_114

    ws_hx6_moe_114 = hx6_moe_workspace_bytes(62, 2048, 256, 64, 8, sm_count=114)
    ws_hx6_moe_128 = hx6_moe_workspace_bytes(62, 2048, 256, 64, 8, device=torch.device("cuda:0"))
    assert ws_hx6_moe_128 > ws_hx6_moe_114

    assert _hx6_prefill_kernel_spec(256, 2048, sm_count=114, allow_bm128=False)[0] == "hx6_gemm_w6a8_m64n64_sm89"
    assert _hx6_prefill_kernel_spec(256, 2048, sm_count=32, allow_bm128=False)[0] == "hx6_gemm_w6a8_m64n128_sm89"

    # _hx6_decode_fc2_config skips SM lookup when num_tokens > 32.
    def _boom(_idx):
        raise AssertionError("should not query device properties for num_tokens > 32")
    monkeypatch.setattr(torch.cuda, "get_device_properties", _boom)
    assert _hx6_decode_fc2_config(64, 2048, 64, 8) == (128, False)


def test_workspace_sizing_ignores_active_sm_cap_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Workspaces prepared under an active SM cap must still cover uncapped physical-SM execution."""
    from types import SimpleNamespace
    import b12x._lib.utils.device as device_utils
    from b12x._lib.utils.device import limit_active_sm_count
    from b12x.quantization.hexint._sm89_cubin import (
        _physical_sm_count_for,
        _sm_count_for,
    )

    props_by_idx = {0: SimpleNamespace(multi_processor_count=114)}
    monkeypatch.setattr(device_utils, "_active_green_ctx_sm_count", lambda *a, **kw: None)
    monkeypatch.setattr(device_utils, "_num_sm_cache", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda idx: props_by_idx[int(idx)])

    device = torch.device("cuda:0")
    assert _physical_sm_count_for(device) == 114
    assert _sm_count_for(device) == 114

    uncapped_hx8 = hx8_linear_workspace_bytes(8, 2048, 384, device=device)
    uncapped_hx6 = hx6_linear_workspace_bytes(8, 2048, 384, device=device)
    uncapped_moe = hx6_moe_workspace_bytes(4, 512, 512, 64, 8, device=device)

    with limit_active_sm_count(96, device=device):
        assert _sm_count_for(device) == 96
        assert _physical_sm_count_for(device) == 114
        assert hx8_linear_workspace_bytes(8, 2048, 384, device=device) >= uncapped_hx8
        assert hx6_linear_workspace_bytes(8, 2048, 384, device=device) >= uncapped_hx6
        assert hx6_moe_workspace_bytes(4, 512, 512, 64, 8, device=device) >= uncapped_moe
        assert hx8_linear_workspace_bytes(8, 2048, 384, device=device, sm_count=96) < uncapped_hx8
        assert hx6_linear_workspace_bytes(8, 2048, 384, device=device, sm_count=96) < uncapped_hx6
        assert hx6_moe_workspace_bytes(4, 512, 512, 64, 8, device=device, sm_count=96) < uncapped_moe
