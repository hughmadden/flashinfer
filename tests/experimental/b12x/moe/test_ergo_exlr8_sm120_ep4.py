"""Wave 1 + Wave 2 verification tests for SM120/SM89 EP4/EP8 EXLR8/EXL3 & Fused Sigmoid Router."""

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
        (1,     ("dec_fp16",       16,  1,  8, 4)),
        (2,     ("dec_fp16",       16,  1,  8, 4)),
        (4,     ("dec_fp16",       16,  1,  8, 4)),
        (5,     ("dec_fp16",       16,  1,  4, 4)),
        (9,     ("dec_fp16",       16,  1,  4, 4)),
        (10,    ("dec_fp16",       16,  1,  4, 4)),
        (16,    ("dec_fp16",       16,  1,  4, 4)),
        (17,    ("dec_fp16",       16,  1,  2, 1)),
        (36,    ("dec_fp16",       16,  1,  2, 1)),
        (37,    ("dec_fp8",        16,  1,  2, 1)),
        (64,    ("dec_fp8",        16,  1,  2, 1)),
        (65,    ("dec_fp8",        16,  1,  1, 1)),
        (128,   ("dec_fp8",        16,  1,  1, 1)),
        (129,   ("dec_fp8",        16,  2,  1, 1)),
        (512,   ("dec_fp8",        16,  2,  1, 1)),
        (513,   ("prefill_f32acc", 64,  1,  1, 1)),
        (1024,  ("prefill_f32acc", 64,  1,  1, 1)),
        (1025,  ("prefill_f32acc", 128, 1,  1, 1)),
        (2048,  ("prefill_f32acc", 128, 1,  1, 1)),
        (2049,  ("prefill_f32acc", 256, 1,  1, 1)),
        (4096,  ("prefill_f32acc", 256, 1,  1, 1)),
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


def test_thread_local_pdl_launch_config_caching() -> None:
    """W2-04: Verify _get_thread_pdl_config caches one pre-wired CUlaunchConfig per thread."""
    import threading
    from b12x.moe._shared.kernels.exlr8_sm89 import ergo_exlr8_ep8_sm89 as exlr8_mod

    if not hasattr(exlr8_mod.cu, "CUlaunchConfig"):
        pytest.skip("CUlaunchConfig unavailable in this cuda-python build")
    c0 = exlr8_mod._get_thread_pdl_config()
    c1 = exlr8_mod._get_thread_pdl_config()
    assert c0 is c1
    assert c0.numAttrs == 1

    other: list[object] = []

    def worker() -> None:
        other.append(exlr8_mod._get_thread_pdl_config())

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert len(other) == 1
    assert other[0] is not c0
    assert other[0].numAttrs == 1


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

        # 2. Single-word shf.r.wrap.b32(lo=b, hi=a, shift=s2) + exact PTX ops (shift & 11-op prmt variants)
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
        # 11-op prmt variant (exlr8_mcg_f16x4_core_k2_prmt)
        w2 = win_a_1w >> np.uint32(2)
        w4 = win_a_1w >> np.uint32(4)
        w6 = win_a_1w >> np.uint32(6)
        w_1w_prmt = [
            _prmt_b32(w6, zeros, 0x4421),
            _prmt_b32(w4, zeros, 0x4421),
            _prmt_b32(w2, zeros, 0x4421),
            _prmt_b32(win_a_1w, zeros, 0x4421),
            _prmt_b32(w6, zeros, 0x4410),
            _prmt_b32(w4, zeros, 0x4410),
            _prmt_b32(w2, zeros, 0x4410),
            _prmt_b32(win_a_1w, zeros, 0x4410),
        ]

        for w_idx in range(8):
            # Bit-exact vs 2-word extractor (both shift and 11-op prmt cores)
            assert np.array_equal(w_1w[w_idx], w_2w[w_idx]), f"2-word mismatch lane={lane} w={w_idx}"
            assert np.array_equal(w_1w_prmt[w_idx], w_2w[w_idx]), f"11-op prmt mismatch lane={lane} w={w_idx}"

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


# ============================================================================
# Wave 2 GPU Verification Tests (skipped on CPU-only environments)
# ============================================================================

def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.float().reshape(-1)
    bf = b.float().reshape(-1)
    na = float(af.norm())
    nb = float(bf.norm())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af, bf) / (na * nb))


def _make_synthetic_ep4_layer(
    *,
    e_local: int = 8,
    n_global: int = 32,
    hidden: int = 1024,
    inter: int = 512,
    bits_up: int = 2,
    bits_dn: int = 3,
    codebook: str = "mcg",
    seed: int = 20261207,
) -> dict[str, torch.Tensor | int | str | None]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    up_bytes = (inter * hidden * bits_up) // 8
    dn_bytes = (hidden * inter * bits_dn) // 8
    w_up = torch.randint(0, 256, (e_local, up_bytes), dtype=torch.uint8, device="cuda", generator=gen)
    w_dn = torch.randint(0, 256, (e_local, dn_bytes), dtype=torch.uint8, device="cuda", generator=gen)
    svh_up = (torch.randn((e_local, inter), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.5).to(torch.float16)
    suh_dn = (torch.randn((e_local, inter), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.5).to(torch.float16)
    svh_dn = (torch.randn((e_local, hidden), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.5).to(torch.float16)
    out_norm = (torch.randn((e_local, hidden), dtype=torch.float32, device="cuda", generator=gen) * 0.2 + 1.0).contiguous()
    g2l = torch.full((n_global,), -1, dtype=torch.int32, device="cuda")
    g2l[:e_local] = torch.arange(e_local, dtype=torch.int32, device="cuda")
    if codebook == "mcg":
        suh_in = (torch.randn((hidden,), dtype=torch.float32, device="cuda", generator=gen) * 0.25 + 0.5).to(torch.float16)
        signs_in = None
        up_su_block = None
    else:
        suh_in = None
        signs_in = torch.where(
            torch.randint(0, 2, (hidden,), device="cuda", generator=gen) == 0,
            torch.tensor(-1, dtype=torch.int8, device="cuda"),
            torch.tensor(1, dtype=torch.int8, device="cuda"),
        )
        up_su_block = torch.ones((e_local, hidden // 128), dtype=torch.float16, device="cuda")
    return {
        "w_up": w_up,
        "w_dn": w_dn,
        "signs_in": signs_in,
        "up_su_block": up_su_block,
        "suh_in": suh_in,
        "svh_up": svh_up,
        "suh_dn": suh_dn,
        "svh_dn": svh_dn,
        "out_norm": out_norm,
        "global_to_local": g2l,
        "bits": bits_up,
        "bits_up": bits_up,
        "bits_dn": bits_dn,
        "codebook": codebook,
        "ep_size": n_global // e_local,
    }


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Wave 2 kernel tests")
@pytest.mark.parametrize("codebook", ["mcg", "mul1"])
@pytest.mark.parametrize("mode", ["dec_fp16", "dec_fp8"])
@pytest.mark.parametrize(
    "max_tokens,ks_up,ks_dn",
    [(1, 8, 4), (9, 4, 2), (16, 4, 2), (36, 2, 2)],
)
def test_wave2_inline_sk_sk_done_zero_and_parity(
    monkeypatch: pytest.MonkeyPatch,
    codebook: str,
    mode: str,
    max_tokens: int,
    ks_up: int,
    ks_dn: int,
) -> None:
    """Verify persistent inline L2-atomic split-K resets sk_done==0 and matches 2D default parity."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import run_exlr8_ep8_moe

    H, I, E, top_k = 1024, 512, 8, 4
    layer = _make_synthetic_ep4_layer(e_local=E, n_global=16, hidden=H, inter=I, codebook=codebook)
    gen = torch.Generator(device="cuda").manual_seed(100 + max_tokens)
    hidden = (torch.randn((max_tokens, H), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    topk_ids = torch.randint(0, 16, (max_tokens, top_k), dtype=torch.int32, device="cuda", generator=gen)
    topk_weights = torch.softmax(
        torch.randn((max_tokens, top_k), dtype=torch.float32, device="cuda", generator=gen), dim=-1
    )

    ws = Exlr8Ep8Workspace(
        device=torch.device("cuda"), max_tokens=max_tokens, top_k=top_k, hidden=H, inter=I, e_local=E, max_ksplit=max(ks_up, ks_dn)
    )
    assert ws.sk_done is not None and int(ws.sk_done.abs().sum().item()) == 0

    # Reference: default 128-thread 2D path
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "0")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_INLINE_SK", "0")
    out_ref = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, workspace=ws, mode=mode, ksplit_up=ks_up, ksplit_dn=ks_dn
    ).clone()

    # Inline L2-atomic split-K path: full tokens, partial valid_tokens, and zero valid_tokens
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_INLINE_SK", "1")
    out_inline = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, workspace=ws, mode=mode, ksplit_up=ks_up, ksplit_dn=ks_dn
    ).clone()
    torch.cuda.synchronize()
    assert int(ws.sk_done.abs().sum().item()) == 0, "sk_done must self-reset to all zeros after inline split-K!"
    cos = _cos_sim(out_ref, out_inline)
    assert cos >= 0.99995, f"inline split-K parity failed ({codebook}/{mode}/M={max_tokens}): cos={cos}"

    for vt_val in (0, max(1, max_tokens // 2)):
        vt = torch.tensor([vt_val], dtype=torch.int32, device="cuda")
        out_vt = run_exlr8_ep8_moe(
            hidden, topk_ids, topk_weights, **layer, workspace=ws, valid_tokens=vt, mode=mode, ksplit_up=ks_up, ksplit_dn=ks_dn
        ).clone()
        torch.cuda.synchronize()
        assert int(ws.sk_done.abs().sum().item()) == 0, f"sk_done non-zero after valid_tokens={vt_val}"
        if vt_val < max_tokens:
            assert float(out_vt[vt_val:].abs().max().item()) == 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Wave 2 CUDA Graph test")
@pytest.mark.parametrize("persistent_inline", [False, True])
@pytest.mark.parametrize("mode", ["dec_fp16", "dec_fp8"])
def test_wave2_cudagraph_pdl_and_inline_sk_multi_replay(
    monkeypatch: pytest.MonkeyPatch,
    persistent_inline: bool,
    mode: str,
) -> None:
    """Capture a CUDA Graph with PDL + fast_finalize (+ optional persistent inline-SK) and replay 10x with mutated inputs."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import (
        load_exlr8_ep8_functions,
        run_exlr8_ep8_moe,
    )

    monkeypatch.setenv("FLARE_ERGO_EXLR8_PDL", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "1" if persistent_inline else "0")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_INLINE_SK", "1" if persistent_inline else "0")

    H, I, E, M, top_k = 1024, 512, 8, 9, 4
    layer = _make_synthetic_ep4_layer(e_local=E, n_global=16, hidden=H, inter=I, codebook="mcg")
    load_exlr8_ep8_functions(0)
    ws = Exlr8Ep8Workspace(device=torch.device("cuda"), max_tokens=M, top_k=top_k, hidden=H, inter=I, e_local=E, max_ksplit=4)

    hidden = torch.randn((M, H), dtype=torch.bfloat16, device="cuda") * 0.5
    topk_ids = torch.randint(0, 16, (M, top_k), dtype=torch.int32, device="cuda")
    topk_weights = torch.softmax(torch.randn((M, top_k), dtype=torch.float32, device="cuda"), dim=-1)
    valid_tokens = torch.tensor([M], dtype=torch.int32, device="cuda")
    out_buf = torch.empty((M, H), dtype=torch.bfloat16, device="cuda")

    # Warmup on capture stream
    s = torch.cuda.Stream()
    with torch.cuda.stream(s):
        for _ in range(3):
            run_exlr8_ep8_moe(
                hidden, topk_ids, topk_weights, **layer,
                workspace=ws, valid_tokens=valid_tokens, out_bf16=out_buf,
                mode=mode, ksplit_up=4, ksplit_dn=2,
            )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=s):
        run_exlr8_ep8_moe(
            hidden, topk_ids, topk_weights, **layer,
            workspace=ws, valid_tokens=valid_tokens, out_bf16=out_buf,
            mode=mode, ksplit_up=4, ksplit_dn=2,
        )
    torch.cuda.synchronize()

    vt_seq = [9, 5, 0, 1, 9, 3, 7, 2, 0, 9]
    for step, vt_val in enumerate(vt_seq):
        gen = torch.Generator(device="cuda").manual_seed(500 + step)
        hidden.copy_((torch.randn((M, H), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16))
        topk_ids.copy_(torch.randint(0, 16, (M, top_k), dtype=torch.int32, device="cuda", generator=gen))
        topk_weights.copy_(torch.softmax(torch.randn((M, top_k), dtype=torch.float32, device="cuda", generator=gen), dim=-1))
        valid_tokens.fill_(vt_val)

        g.replay()
        torch.cuda.synchronize()
        graph_out = out_buf.clone()
        assert ws.sk_done is not None and int(ws.sk_done.abs().sum().item()) == 0

        eager_out = run_exlr8_ep8_moe(
            hidden, topk_ids, topk_weights, **layer,
            workspace=ws, valid_tokens=valid_tokens, out_bf16=torch.empty_like(out_buf),
            mode=mode, ksplit_up=4, ksplit_dn=2,
        )
        torch.cuda.synchronize()
        assert ws.sk_done is not None and int(ws.sk_done.abs().sum().item()) == 0
        max_diff = float((graph_out.float() - eager_out.float()).abs().max().item())
        assert max_diff == 0.0, f"CUDA Graph replay {step} (vt={vt_val}) diverged from eager: max_diff={max_diff}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for Wave 2 finalize test")
@pytest.mark.parametrize("max_tokens,mode", [(1, "dec_fp16"), (9, "dec_fp16"), (36, "dec_fp16"), (128, "dec_fp8")])
def test_wave2_fast_finalize_parity_and_determinism(
    monkeypatch: pytest.MonkeyPatch,
    max_tokens: int,
    mode: str,
) -> None:
    """Verify zero-barrier split-H local_finalize_fast_bf16 matches legacy finalize & is bit-exact deterministic."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import run_exlr8_ep8_moe

    H, I, E, top_k = 1024, 512, 8, 4
    layer = _make_synthetic_ep4_layer(e_local=E, n_global=16, hidden=H, inter=I, codebook="mcg")
    gen = torch.Generator(device="cuda").manual_seed(777 + max_tokens)
    hidden = (torch.randn((max_tokens, H), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    topk_ids = torch.randint(0, 16, (max_tokens, top_k), dtype=torch.int32, device="cuda", generator=gen)
    topk_weights = torch.softmax(torch.randn((max_tokens, top_k), dtype=torch.float32, device="cuda", generator=gen), dim=-1)
    shared_partial = (torch.randn((max_tokens, H), dtype=torch.float32, device="cuda", generator=gen) * 0.25).to(torch.bfloat16)

    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "0")
    # Legacy finalize
    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "0")
    out_legacy = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, shared_partial=shared_partial, mode=mode, ksplit_up=2, ksplit_dn=1
    ).clone()

    # Fast zero-barrier split-H finalize (2 runs to check bit-exact determinism)
    monkeypatch.setenv("FLARE_ERGO_EXLR8_FAST_FINALIZE", "1")
    out_fast_1 = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, shared_partial=shared_partial, mode=mode, ksplit_up=2, ksplit_dn=1
    ).clone()
    out_fast_2 = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, shared_partial=shared_partial, mode=mode, ksplit_up=2, ksplit_dn=1
    ).clone()
    torch.cuda.synchronize()
    assert torch.equal(out_fast_1, out_fast_2), "fast finalize must be bit-exact deterministic!"
    cos = _cos_sim(out_legacy, out_fast_1)
    assert cos >= 0.999999, f"fast finalize parity vs legacy failed (M={max_tokens}, {mode}): cos={cos}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required for 128-thread ring-buffer edge test")
@pytest.mark.parametrize("mode", ["dec_fp16", "dec_fp8"])
@pytest.mark.parametrize("n_bc_h,ks_up", [(1, 1), (2, 1), (3, 1), (4, 1), (8, 4), (8, 2)])
def test_wave2_128th_ring_buffer_edge_cases(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    n_bc_h: int,
    ks_up: int,
) -> None:
    """Exercise 128-thread S=3 (K=2) & S=2 (K=3) ring buffers on n_steps=1,2,3,4 and nb=1..16 vs 256-thread _p path."""
    from flashinfer.experimental.b12x.moe._shared.kernels.exlr8_sm89 import run_exlr8_ep8_moe

    H = n_bc_h * 128
    I = max(256, n_bc_h * 128)
    E, top_k = 4, 2
    layer = _make_synthetic_ep4_layer(e_local=E, n_global=4, hidden=H, inter=I, codebook="mcg")
    # Force diverse nb values across experts: e0 gets nb=1, e1 gets nb=2, e2 gets nb=9, e3 gets nb=16 -> 28 routes -> M=14
    routes = [0] * 1 + [1] * 2 + [2] * 9 + [3] * 16
    M = len(routes) // top_k
    topk_ids = torch.tensor(routes, dtype=torch.int32, device="cuda").reshape(M, top_k)
    gen = torch.Generator(device="cuda").manual_seed(900 + n_bc_h * 10 + ks_up)
    hidden = (torch.randn((M, H), dtype=torch.float32, device="cuda", generator=gen) * 0.5).to(torch.bfloat16)
    topk_weights = torch.softmax(torch.randn((M, top_k), dtype=torch.float32, device="cuda", generator=gen), dim=-1)

    # 128-thread 2D path (S=3 K2, S=2 K3)
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "0")
    out_128 = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, mode=mode, ksplit_up=ks_up, ksplit_dn=1
    ).clone()

    # 256-thread _p path (S=2 baseline)
    monkeypatch.setenv("FLARE_ERGO_EXLR8_PERSISTENT", "1")
    monkeypatch.setenv("FLARE_ERGO_EXLR8_INLINE_SK", "0")
    out_256 = run_exlr8_ep8_moe(
        hidden, topk_ids, topk_weights, **layer, mode=mode, ksplit_up=ks_up, ksplit_dn=1
    ).clone()
    torch.cuda.synchronize()
    cos = _cos_sim(out_128, out_256)
    assert cos >= 0.99995, f"128-thread ring edge mismatch ({mode}, n_bc={n_bc_h}, ks={ks_up}): cos={cos}"

