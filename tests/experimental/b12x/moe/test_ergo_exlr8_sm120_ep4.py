"""CPU-runnable Wave 1 verification tests for SM120/SM89 EP4/EP8 EXLR8/EXL3 & Fused Sigmoid Router."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flashinfer.experimental.b12x.moe._shared.kernels import exlr8_sm89, exlr8_sm120
from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89.ergo_exlr8_ep8_sm89 import (
    MAX_LOCAL_EXPERTS,
    Exlr8Ep8Workspace,
    _resolve_ep_size,
    cubin_arch_for_capability,
    cubin_cache_dir,
    default_prefill_r_cap,
    get_shared_workspace,
    select_default_plan,
)


def test_exlr8_sm120_reexport_and_aliases() -> None:
    """Verify exlr8_sm120 cleanly re-exports exlr8_sm89 with EP-agnostic aliases."""
    for name in exlr8_sm120.__all__:
        assert hasattr(exlr8_sm120, name)
        assert hasattr(exlr8_sm89, name)
        assert getattr(exlr8_sm120, name) is getattr(exlr8_sm89, name)
    assert exlr8_sm120.Exlr8Workspace is exlr8_sm89.Exlr8Ep8Workspace
    assert exlr8_sm120.PreparedExlr8RoutedExperts is exlr8_sm89.PreparedExlr8Ep8RoutedExperts
    assert exlr8_sm120.run_exlr8_moe is exlr8_sm89.run_exlr8_ep8_moe
    assert exlr8_sm120.compile_exlr8_cubin is exlr8_sm89.compile_exlr8_ep8_cubin
    assert exlr8_sm120.load_exlr8_functions is exlr8_sm89.load_exlr8_ep8_functions


def test_fused_sigmoid_router_imports_and_inlined_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify _fused_sigmoid_router imports cleanly, sets B-04/B-05 invariants, and supports num_valid_tokens."""
    import inspect
    import b12x.moe._fused_sigmoid_router as router_mod
    import b12x._lib.utils.pdl as pdl_mod

    assert hasattr(router_mod, "_ld_global_cs_v4_u32")
    assert hasattr(router_mod, "_ld_global_cs_v4_u32_coherent")
    assert hasattr(router_mod, "_ld_global_cg_s32")
    assert router_mod._ld_global_cs_v4_u32.__module__ == router_mod.__name__
    assert router_mod._ld_global_cs_v4_u32_coherent.__module__ == router_mod.__name__

    # B-04: redux.sync collectives MUST set has_side_effects=True so LLVM cannot hoist/predicate them
    for fn in (router_mod._redux_max_u32, router_mod._redux_max_s32):
        src = inspect.getsource(fn)
        assert "has_side_effects=True" in src, f"{fn.__name__} missing has_side_effects=True"

    # B-04: kernel __call__ / kernel accept num_valid_tokens + has_valid_tokens
    call_params = list(inspect.signature(router_mod.FusedTensorCoreSigmoidRouterKernel.__call__).parameters)
    assert "num_valid_tokens" in call_params and "has_valid_tokens" in call_params

    # B-05: compile_fused_sigmoid_router wires B12X_FUSED_ROUTER_PDL with default=True on SM120
    comp_src = inspect.getsource(router_mod.compile_fused_sigmoid_router)
    assert 'env_var="B12X_FUSED_ROUTER_PDL"' in comp_src
    assert "default=True" in comp_src
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 120)
    monkeypatch.delenv("B12X_FUSED_ROUTER_PDL", raising=False)
    monkeypatch.delenv("B12X_SM120_CONSUMER_PDL", raising=False)
    assert pdl_mod.sm120_consumer_pdl_enabled(0, env_var="B12X_FUSED_ROUTER_PDL", default=True) is True
    monkeypatch.setenv("B12X_FUSED_ROUTER_PDL", "0")
    assert pdl_mod.sm120_consumer_pdl_enabled(0, env_var="B12X_FUSED_ROUTER_PDL", default=True) is False
    monkeypatch.setattr(pdl_mod, "get_sm_version", lambda _dev: 89)
    monkeypatch.delenv("B12X_FUSED_ROUTER_PDL", raising=False)
    assert pdl_mod.sm120_consumer_pdl_enabled(0, env_var="B12X_FUSED_ROUTER_PDL", default=True) is False

    k_pdl = router_mod.FusedTensorCoreSigmoidRouterKernel(
        hidden=8192,
        experts=256,
        top_k=8,
        max_rows=8,
        split_k=8,
        has_correction_bias=True,
        renormalize=True,
        routed_scaling_factor=2.8284271247461903,
        use_pdl=True,
    )
    assert k_pdl.use_pdl is True
    assert k_pdl.n_blocks == 16
    assert k_pdl.warps == 8
    assert router_mod.fused_router_scratch_shape(8, 256, 8) == (16 * 8 * 1 * 128, 17)
    assert router_mod.fused_router_scratch_shape(16, 256, 4) == (16 * 4 * 2 * 128, 17)


def test_cubin_arch_and_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Verify sm_120a / sm_121a for SM120+ and sm_89 below SM120, plus cache env precedence."""
    assert cubin_arch_for_capability((8, 9)) == "sm_89"
    assert cubin_arch_for_capability((9, 0)) == "sm_90"
    assert cubin_arch_for_capability((12, 0)) == "sm_120a"
    assert cubin_arch_for_capability((12, 1)) == "sm_121a"

    monkeypatch.delenv("FLARE_CUBIN_CACHE", raising=False)
    monkeypatch.delenv("B12X_SM89_CUBIN_CACHE", raising=False)
    assert cubin_cache_dir().name == "b12x_sm89_cubins"

    sm89_dir = tmp_path / "sm89_cache"
    flare_dir = tmp_path / "flare_cache"
    monkeypatch.setenv("B12X_SM89_CUBIN_CACHE", str(sm89_dir))
    assert cubin_cache_dir() == sm89_dir

    monkeypatch.setenv("FLARE_CUBIN_CACHE", str(flare_dir))
    assert cubin_cache_dir() == flare_dir


def test_default_prefill_r_cap_ep4_and_ep8(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify default_prefill_r_cap uses 1.0 at EP<=4 (B-03, zero dropped routes) and 0.375 at EP8."""
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", raising=False)

    # T <= 128 always gets full max_tokens * top_k
    assert default_prefill_r_cap(128, 8) == 1024
    assert default_prefill_r_cap(128, 8, ep_size=4) == 1024

    # EP8 (default): 3.0 / 8 = 0.375
    assert default_prefill_r_cap(4096, 8) == int(4096 * 8 * 0.375)
    assert default_prefill_r_cap(4096, 8, ep_size=8) == 12288

    # EP4 (B-03): 1.0 -> full capacity, mathematically 0 dropped routes even on 512-tok SWA chunks
    assert default_prefill_r_cap(4096, 8, ep_size=4) == 4096 * 8
    assert default_prefill_r_cap(4096, 8, ep_size=4) == 32768
    assert default_prefill_r_cap(16384, 8, ep_size=4) == 16384 * 8

    # EP2 / EP1: 1.0 -> full
    assert default_prefill_r_cap(4096, 8, ep_size=2) == 32768
    assert default_prefill_r_cap(4096, 8, ep_size=1) == 32768

    # Env override still takes precedence
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PREFILL_RCAP_FRAC", "0.5")
    assert default_prefill_r_cap(4096, 8, ep_size=4) == 16384
    assert default_prefill_r_cap(4096, 8, ep_size=8) == 16384

    with pytest.raises(ValueError, match="ep_size"):
        default_prefill_r_cap(4096, 8, ep_size=0)


def test_workspace_ep4_e_local_64_and_bounds() -> None:
    """Verify Exlr8Ep8Workspace / get_shared_workspace handle E_local=64/128 and reject >128."""
    ws64 = get_shared_workspace(
        device=torch.device("cpu"),
        max_tokens=2,
        top_k=8,
        hidden=256,
        inter=128,
        e_local=64,
        max_ksplit=16,
    )
    assert ws64.e_local == 64
    assert ws64.sk_buf is not None
    assert ws64.sk_buf.shape == (16 * 16, 256)

    r_cap_ep4 = default_prefill_r_cap(512, 8, ep_size=4)
    assert r_cap_ep4 == 4096
    ws_prefill = Exlr8Ep8Workspace(
        device=torch.device("cpu"),
        max_tokens=512,
        top_k=8,
        hidden=256,
        inter=128,
        e_local=64,
        max_ksplit=1,
        r_cap=r_cap_ep4,
        fp8_only=True,
    )
    assert ws_prefill.r_cap == 4096
    assert ws_prefill.sk_buf is None
    assert ws_prefill.sorted_ridx.shape == (4096,)
    assert ws_prefill.route_to_pos.shape == (512 * 8,)

    # E_local = 128 allowed; 0 and 129 rejected
    ws128 = Exlr8Ep8Workspace(
        device=torch.device("cpu"), max_tokens=4, top_k=8, hidden=256, inter=128, e_local=128
    )
    assert ws128.e_local == MAX_LOCAL_EXPERTS
    with pytest.raises(ValueError, match="e_local"):
        Exlr8Ep8Workspace(
            device=torch.device("cpu"), max_tokens=4, top_k=8, hidden=256, inter=128, e_local=129
        )
    with pytest.raises(ValueError, match="e_local"):
        Exlr8Ep8Workspace(
            device=torch.device("cpu"), max_tokens=4, top_k=8, hidden=256, inter=128, e_local=0
        )

    # _resolve_ep_size inference
    g2l_256 = torch.empty((256,), dtype=torch.int32)
    assert _resolve_ep_size(None, 64, g2l_256) == 4
    assert _resolve_ep_size(None, 64, None) == 4
    assert _resolve_ep_size(None, 32, g2l_256) == 8
    assert _resolve_ep_size(None, 4, g2l_256) == 8
    assert _resolve_ep_size(4, 4, g2l_256) == 4


def test_select_default_plan_sm120_ep4_and_sm89_preservation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SM120/EP4 schedule across all token regimes while preserving SM89 EP8 100%."""
    monkeypatch.delenv("FLARE_ERGO_EXLR8_DECODE_MODE", raising=False)
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)

    expected_sm120_ep4 = [
        (1,     ("dec_fp16",       16,  1, 16, 8)),
        (2,     ("dec_fp16",       16,  1, 16, 8)),
        (3,     ("dec_fp16",       16,  1,  8, 4)),
        (9,     ("dec_fp16",       16,  1,  8, 4)),
        (10,    ("dec_fp16",       16,  1,  4, 2)),
        (16,    ("dec_fp16",       16,  1,  4, 2)),
        (17,    ("dec_fp16",       16,  1,  2, 1)),
        (64,    ("dec_fp16",       16,  1,  2, 1)),
        (65,    ("dec_fp8",        16,  1,  1, 1)),
        (128,   ("dec_fp8",        16,  1,  1, 1)),
        (129,   ("dec_fp8",        16,  2,  1, 1)),
        (512,   ("dec_fp8",        16,  2,  1, 1)),
        (513,   ("prefill_f32acc", 64,  1,  1, 1)),
        (1024,  ("prefill_f32acc", 64,  1,  1, 1)),
        (1025,  ("prefill_f32acc", 128, 1,  1, 1)),
        (4096,  ("prefill_f32acc", 128, 1,  1, 1)),
        (4097,  ("prefill_f32acc", 256, 1,  1, 1)),
        (16384, ("prefill_f32acc", 256, 1,  1, 1)),
    ]
    for kwargs in (
        {"ep_size": 4, "sm_count": 188},
        {"ep_size": 4, "sm_count": None},
        {"ep_size": 8, "sm_count": 188},
    ):
        for cb in ("mcg", "mul1"):
            for T, want in expected_sm120_ep4:
                p = select_default_plan(T, 2, bits_up=2, bits_dn=3, codebook=cb, **kwargs)
                got = (p["mode"], p["bm"], p["br"], p["ksplit_up"], p["ksplit_dn"])
                assert got == want, f"T={T} cb={cb} {kwargs}: got {got} != {want}"

    # Verify env overrides on SM120/EP4
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PREFILL_ACC", "f16acc")
    assert select_default_plan(4096, 2, ep_size=4, sm_count=188)["mode"] == "prefill_f16acc"
    monkeypatch.setenv("FLARE_ERGO_EXLR8_DECODE_MODE", "fp8")
    assert select_default_plan(2, 2, ep_size=4, sm_count=188)["mode"] == "dec_fp8"
    monkeypatch.delenv("FLARE_ERGO_EXLR8_PREFILL_ACC", raising=False)
    monkeypatch.delenv("FLARE_ERGO_EXLR8_DECODE_MODE", raising=False)

    # Verify SM89 EP8 (ep_size=8, sm_count<160 or None) is 100% preserved
    for sm in (None, 114, 128):
        p_mcg_1 = select_default_plan(1, 2, bits_up=2, bits_dn=3, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_mcg_1["mode"], p_mcg_1["ksplit_up"], p_mcg_1["ksplit_dn"]) == ("dec_fp16", 8, 4)
        p_mcg_16 = select_default_plan(16, 2, bits_up=2, bits_dn=3, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_mcg_16["mode"], p_mcg_16["ksplit_up"], p_mcg_16["ksplit_dn"]) == ("dec_fp16", 4, 4)
        p_mcg_64 = select_default_plan(64, 2, bits_up=2, bits_dn=3, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_mcg_64["mode"], p_mcg_64["ksplit_up"], p_mcg_64["ksplit_dn"]) == ("dec_fp16", 4, 2)
        p_mcg_128 = select_default_plan(128, 2, bits_up=2, bits_dn=3, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_mcg_128["mode"], p_mcg_128["ksplit_up"], p_mcg_128["ksplit_dn"]) == ("dec_fp8", 2, 2)
        p_pre_2048 = select_default_plan(2048, 2, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_pre_2048["mode"], p_pre_2048["bm"]) == ("prefill_f16acc", 64)
        p_pre_4096 = select_default_plan(4096, 2, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_pre_4096["mode"], p_pre_4096["bm"]) == ("prefill_f16acc", 256)
        p_pre_8192 = select_default_plan(8192, 2, codebook="mcg", ep_size=8, sm_count=sm)
        assert (p_pre_8192["mode"], p_pre_8192["bm"]) == ("prefill_f16acc", 320)


def _prmt_b32(a: np.ndarray, b: np.ndarray, sel: int) -> np.ndarray:
    """Bit-exact PTX prmt.b32 generic-mode emulation on uint32 arrays."""
    out = np.zeros_like(a, dtype=np.uint32)
    for byte_idx in range(4):
        code = (sel >> (4 * byte_idx)) & 0xF
        src = a if code < 4 else b
        src_byte = (src >> np.uint32(8 * (code & 3))) & np.uint32(0xFF)
        out |= src_byte << np.uint32(8 * byte_idx)
    return out


def _mcg_decode_f16_bits(states_u32: np.ndarray) -> np.ndarray:
    """Bit-exact MCG (0xCBAC1FED) FP16 raw uint16 bits matching PTX mul+lop3+add.rn.f16x2."""
    val = ((states_u32.astype(np.uint64) * np.uint64(0xCBAC1FED)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
    val = (val & np.uint32(0x8FFF8FFF)) ^ np.uint32(0x3B603B60)
    lo = (val & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    hi = ((val >> np.uint32(16)) & np.uint32(0xFFFF)).astype(np.uint16).view(np.float16)
    return (lo + hi).astype(np.float16).view(np.uint16)


def test_k2_single_word_shf_r_wrap_bit_exact_all_lanes() -> None:
    """Prove single-word K2 shf.r.wrap.b32 produces 0-ULP bit-identical FP16 & E4M3 weights for all 32 lanes."""
    rng = np.random.default_rng(20261207)
    edge_tiles = np.array(
        [
            [0x00000000] * 16,
            [0xFFFFFFFF] * 16,
            [0xAAAAAAAA] * 16,
            [0x55555555] * 16,
            [0xDEADBEEF ^ (i * 0x01010101) for i in range(16)],
        ],
        dtype=np.uint32,
    )
    rand_tiles = rng.integers(0, 1 << 32, size=(512, 16), dtype=np.uint64).astype(np.uint32)
    tiles = np.concatenate([edge_tiles, rand_tiles], axis=0)
    zeros = np.zeros((tiles.shape[0],), dtype=np.uint32)

    K = 2
    RING = 8 * K  # 16

    for lane in range(32):
        # exlr8_lane_geom<2>
        b1 = (8 * lane + 257) * K
        b0 = b1 - 16
        b2 = b1 + 7 * K
        i0 = b0 >> 5
        i2 = (b2 - 1) >> 5
        ia = i0 - RING if i0 >= RING else i0
        ib = i2 - RING if i2 >= RING else i2
        s2 = (i2 + 1) * 32 - b2
        assert s2 in (0, 16), f"lane={lane} unexpected s2={s2}"

        a = tiles[:, ia]
        b = tiles[:, ib]

        # 1. Original 2-word extractor (merged >> s2, merged >> (s2 + 8))
        merged = (a.astype(np.uint64) << np.uint64(32)) | b.astype(np.uint64)
        win_a_2w = ((merged >> np.uint64(s2)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        win_b_2w = ((merged >> np.uint64(s2 + 8)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        w_2w = [
            (win_b_2w >> np.uint32(6)) & np.uint32(0xFFFF),
            (win_b_2w >> np.uint32(4)) & np.uint32(0xFFFF),
            (win_b_2w >> np.uint32(2)) & np.uint32(0xFFFF),
            win_b_2w & np.uint32(0xFFFF),
            (win_a_2w >> np.uint32(6)) & np.uint32(0xFFFF),
            (win_a_2w >> np.uint32(4)) & np.uint32(0xFFFF),
            (win_a_2w >> np.uint32(2)) & np.uint32(0xFFFF),
            win_a_2w & np.uint32(0xFFFF),
        ]

        # 2. Single-word shf.r.wrap.b32(lo=b, hi=a, shift=s2) + exact PTX ops
        win_a_1w = (((a.astype(np.uint64) << np.uint64(32)) | b.astype(np.uint64)) >> np.uint64(s2 & 31))
        win_a_1w = (win_a_1w & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        w_1w = [
            (win_a_1w << np.uint32(2)) >> np.uint32(16),           # w0: shl 2; shr.u32 16
            (win_a_1w >> np.uint32(12)) & np.uint32(0xFFFF),       # w1: shr 12; and 0xffff
            (win_a_1w << np.uint32(6)) >> np.uint32(16),           # w2: shl 6; shr.u32 16
            _prmt_b32(win_a_1w, zeros, 0x4421),                    # w3: prmt 0x4421
            (win_a_1w << np.uint32(10)) >> np.uint32(16),          # w4: shl 10; shr.u32 16
            (win_a_1w >> np.uint32(4)) & np.uint32(0xFFFF),        # w5: shr 4; and 0xffff
            (win_a_1w << np.uint32(14)) >> np.uint32(16),          # w6: shl 14; shr.u32 16
            _prmt_b32(win_a_1w, zeros, 0x4410),                    # w7: prmt 0x4410
        ]

        for w_idx in range(8):
            # Bit-exact vs 2-word extractor
            assert np.array_equal(w_1w[w_idx], w_2w[w_idx]), f"2-word mismatch lane={lane} w={w_idx}"

            # Bit-exact vs ground-truth ring law (_decode_tiles_ref)
            end_bit = (lane * 8 + w_idx + 257) * K
            start_bit = end_bit - 16
            fw = (start_bit // 32) % RING
            lw = ((end_bit - 1) // 32) % RING
            sh = ((end_bit - 1) // 32 + 1) * 32 - end_bit
            ref_state = (
                (((tiles[:, fw].astype(np.uint64) << np.uint64(32)) | tiles[:, lw].astype(np.uint64)) >> np.uint64(sh))
                & np.uint64(0xFFFF)
            ).astype(np.uint32)
            assert np.array_equal(w_1w[w_idx], ref_state), f"Ring-law mismatch lane={lane} w={w_idx}"

            # 0-ULP bit-identical MCG FP16 & E4M3 outputs
            f16_1w = _mcg_decode_f16_bits(w_1w[w_idx])
            f16_2w = _mcg_decode_f16_bits(w_2w[w_idx])
            assert np.array_equal(f16_1w, f16_2w)
            e4m3_1w = torch.from_numpy(f16_1w.view(np.float16)).to(torch.float8_e4m3fn).view(torch.uint8)
            e4m3_2w = torch.from_numpy(f16_2w.view(np.float16)).to(torch.float8_e4m3fn).view(torch.uint8)
            assert torch.equal(e4m3_1w, e4m3_2w)


def test_k3_shf_r_wrap_win_a_bit_exact_all_lanes() -> None:
    """Verify K=3 win_a via shf.r.wrap.b32 + win_b via 64-bit shift matches ring law for all 32 lanes."""
    rng = np.random.default_rng(20261208)
    tiles = rng.integers(0, 1 << 32, size=(128, 24), dtype=np.uint64).astype(np.uint32)
    K = 3
    RING = 8 * K  # 24

    for lane in range(32):
        b1 = (8 * lane + 257) * K
        b0 = b1 - 16
        b2 = b1 + 7 * K
        i0 = b0 >> 5
        i2 = (b2 - 1) >> 5
        ia = i0 - RING if i0 >= RING else i0
        ib = i2 - RING if i2 >= RING else i2
        s2 = (i2 + 1) * 32 - b2
        assert 0 <= s2 < 32

        a = tiles[:, ia].astype(np.uint64)
        b = tiles[:, ib].astype(np.uint64)
        merged = (a << np.uint64(32)) | b
        win_a = ((merged >> np.uint64(s2 & 31)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        win_b = ((merged >> np.uint64(s2 + 12)) & np.uint64(0xFFFFFFFF)).astype(np.uint32)
        extracted = [
            (win_b >> np.uint32(9)) & np.uint32(0xFFFF),
            (win_b >> np.uint32(6)) & np.uint32(0xFFFF),
            (win_b >> np.uint32(3)) & np.uint32(0xFFFF),
            win_b & np.uint32(0xFFFF),
            (win_a >> np.uint32(9)) & np.uint32(0xFFFF),
            (win_a >> np.uint32(6)) & np.uint32(0xFFFF),
            (win_a >> np.uint32(3)) & np.uint32(0xFFFF),
            win_a & np.uint32(0xFFFF),
        ]
        for w_idx in range(8):
            end_bit = (lane * 8 + w_idx + 257) * K
            start_bit = end_bit - 16
            fw = (start_bit // 32) % RING
            lw = ((end_bit - 1) // 32) % RING
            sh = ((end_bit - 1) // 32 + 1) * 32 - end_bit
            ref_state = (
                (((tiles[:, fw].astype(np.uint64) << np.uint64(32)) | tiles[:, lw].astype(np.uint64)) >> np.uint64(sh))
                & np.uint64(0xFFFF)
            ).astype(np.uint32)
            assert np.array_equal(extracted[w_idx], ref_state), f"K3 mismatch lane={lane} w={w_idx}"


def test_dec_fp16_nb1_hfma2_overflow_safety_and_accuracy() -> None:
    """Prove nb==1 __hfma2 accumulation cannot overflow FP16 under amax=256.0f and keeps cos > 0.99999."""
    all_states = np.arange(65536, dtype=np.uint32)
    mcg_f16 = _mcg_decode_f16_bits(all_states).view(np.float16).astype(np.float32)
    max_w_mcg = float(np.abs(mcg_f16).max())
    assert max_w_mcg < 4.0
    # 8 k16 steps * 2 fma/lane = 16 terms per half lane, |x| <= 256.0
    assert 16.0 * 256.0 * max_w_mcg < 16384.0 < 65504.0

    # End-to-end H=8192 (64 bc blocks) dot-product accuracy simulation
    torch.manual_seed(42)
    n_bc = 64
    w_states = torch.randint(0, 65536, (n_bc, 128), dtype=torch.int64)
    w_f16 = torch.from_numpy(mcg_f16)[w_states].to(torch.float16)
    x_raw = torch.randn((n_bc, 128), dtype=torch.float32) * 5.0
    sc = x_raw.abs().amax(dim=1, keepdim=True).clamp(min=1e-30) / 256.0
    x_f16 = (x_raw / sc).to(torch.float16)

    # Exact FP32 reference
    ref = (w_f16.float() * x_f16.float()).sum(dim=1).mul(sc.squeeze(1)).sum()

    # Exact nb==1 __hfma2 per-lane accumulation: 4 lanes (t=0..3), each accumulates 2 halves over k16=0..7
    # Elements for lane t in k16 are [2t, 2t+1, 2t+8, 2t+9]
    acc_fp32 = torch.tensor(0.0, dtype=torch.float32)
    for bc in range(n_bc):
        lane_sums = []
        for t in range(4):
            h0 = torch.tensor(0.0, dtype=torch.float16)
            h1 = torch.tensor(0.0, dtype=torch.float16)
            for k16 in range(8):
                base = k16 * 16
                h0 = (h0 + w_f16[bc, base + 2 * t] * x_f16[bc, base + 2 * t]).to(torch.float16)
                h1 = (h1 + w_f16[bc, base + 2 * t + 1] * x_f16[bc, base + 2 * t + 1]).to(torch.float16)
                h0 = (h0 + w_f16[bc, base + 2 * t + 8] * x_f16[bc, base + 2 * t + 8]).to(torch.float16)
                h1 = (h1 + w_f16[bc, base + 2 * t + 9] * x_f16[bc, base + 2 * t + 9]).to(torch.float16)
                assert torch.isfinite(h0) and torch.isfinite(h1)
            lane_sums.append(h0.float() + h1.float())
        acc_fp32 = acc_fp32 + sum(lane_sums) * sc[bc, 0]

    rel_err = float((acc_fp32 - ref).abs() / (ref.abs() + 1e-30))
    assert rel_err < 2e-3, f"hfma2 relative error too high: {rel_err}"

    # B-09: small-magnitude input (amax << FP16 min normal 6.1e-5) stays full-precision
    # when normalized by sc = amax / 256.0 instead of sc = 1.0!
    x_small = torch.randn((1, 128), dtype=torch.float32) * 1e-6
    amax_s = float(x_small.abs().max())
    sc_b09 = amax_s / 256.0 if amax_s > 1e-30 else 1.0
    x_norm_f16 = (x_small / sc_b09).to(torch.float16)
    rec = x_norm_f16.float() * sc_b09
    err_b09 = float((rec - x_small).norm() / x_small.norm())
    err_unnorm = float((x_small.to(torch.float16).float() - x_small).norm() / x_small.norm())
    assert err_b09 < 1e-3 and err_b09 < err_unnorm * 0.05


@pytest.mark.parametrize("e_local", [1, 32, 64, 128])
@pytest.mark.parametrize("bm", [16, 64, 128, 256])
def test_route_group_parallel_prefix_sum_model(e_local: int, bm: int) -> None:
    """Verify the 4-warp (128-expert) parallel prefix-sum model matches serial offsets identically."""
    rng = np.random.default_rng(1000 + e_local * 7 + bm)
    s_cnt = rng.integers(0, bm * 3 + 5, size=(128,), dtype=np.uint32)
    s_cnt[e_local:] = 0

    # Serial reference
    ref_off = np.zeros(e_local, dtype=np.uint32)
    ref_toff = np.zeros(e_local, dtype=np.uint32)
    roff = 0
    toff = 0
    for e in range(e_local):
        c = int(s_cnt[e])
        ref_off[e] = roff
        ref_toff[e] = toff
        roff += c
        if c > 0:
            toff += (c + bm - 1) // bm

    # 4-warp parallel scan (threads 0..127)
    c_val = s_cnt.copy()
    t_val = np.where(c_val > 0, (c_val + bm - 1) // bm, 0).astype(np.uint32)
    c_inc = np.zeros(128, dtype=np.uint32)
    t_inc = np.zeros(128, dtype=np.uint32)
    warp_c = np.zeros(4, dtype=np.uint32)
    warp_t = np.zeros(4, dtype=np.uint32)
    for w in range(4):
        c_inc[w * 32 : (w + 1) * 32] = np.cumsum(c_val[w * 32 : (w + 1) * 32], dtype=np.uint32)
        t_inc[w * 32 : (w + 1) * 32] = np.cumsum(t_val[w * 32 : (w + 1) * 32], dtype=np.uint32)
        warp_c[w] = c_inc[(w + 1) * 32 - 1]
        warp_t[w] = t_inc[(w + 1) * 32 - 1]

    total_r = int(warp_c.sum())
    total_t = int(warp_t.sum())
    assert total_r == roff
    assert total_t == toff

    par_off = np.zeros(e_local, dtype=np.uint32)
    par_toff = np.zeros(e_local, dtype=np.uint32)
    for tid in range(e_local):
        w = tid >> 5
        w_off_c = int(warp_c[:w].sum())
        w_off_t = int(warp_t[:w].sum())
        par_off[tid] = w_off_c + int(c_inc[tid] - c_val[tid])
        par_toff[tid] = w_off_t + int(t_inc[tid] - t_val[tid])

    assert np.array_equal(par_off, ref_off)
    assert np.array_equal(par_toff, ref_toff)
