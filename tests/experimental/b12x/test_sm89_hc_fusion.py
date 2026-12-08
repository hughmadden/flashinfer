"""Zero-spill PTXAS, CPU oracle, FakeTensor, and SM89 CUDA tests for HC fusion kernels."""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from b12x.norm.hyperconnection import reference as hc_ref
from b12x.quantization.hexint._sm89_hc_fusion import (
    _KERNELS,
    _SOURCE,
    Sm89CubinProgram,
    _find_nvcc,
    hc_down_act_kernel_spec,
    hc_down_act_reference,
    hx_hc_down_act_flags_count,
    hx_hc_down_act_sm89,
    hx_hc_down_act_workspace_bytes,
    hx_moe_mix_hc_writeback_norm_sm89,
    hx_moe_topk_f32_mix_hc_writeback_norm_sm89,
    launch_sm89_hc_down_act,
    launch_sm89_moe_mix_hc_writeback_norm,
    load_sm89_hc_fusion_functions,
    moe_mix_hc_writeback_norm_reference,
    moe_topk_f32_mix_hc_writeback_norm_reference,
    prepare_sm89_hc_fusion_program,
)


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM89 HC fusion tests")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"SM89 GPU required, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


# ---------------------------------------------------------------------------
# 1. Zero-Spill PTXAS Verification & Warp-Mask Audit (CPU-only via nvcc)
# ---------------------------------------------------------------------------


def test_zero_register_spills_all_hc_fusion_kernels() -> None:
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / "hexint_hc_fusion_sm89.cubin"
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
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
        assert kname in found, f"kernel {kname!r} missing from ptxas report:\n{log}"
        stack, spill_st, spill_ld = found[kname]
        assert stack == 0 and spill_st == 0 and spill_ld == 0, (
            f"kernel {kname} spilled: stack={stack}, stores={spill_st}, loads={spill_ld}"
        )


def test_no_divergent_half_warp_shfl_xor_in_source() -> None:
    src = _SOURCE.read_text(encoding="utf-8")
    # Ensure no half-warp guard like `if (lane < 16)` wraps a full-mask __shfl_xor_sync.
    assert not re.search(r"if\s*\(\s*lane\s*<\s*(16|8)\s*\)\s*\{[^}]*__shfl_xor_sync\s*\(\s*0xFFFFFFFF", src)


# ---------------------------------------------------------------------------
# 2. Sizing, Occupancy, Reference Oracles & FakeTensor Tracing (CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "k,lowranks",
    [
        (8192, (256, 128, 64)),   # Qwen4-35B TP1/TP2/TP4
        (10240, (320, 160, 80)),  # Qwen3.8 TP1/TP2/TP4
    ],
)
@pytest.mark.parametrize("m", [1, 2, 7, 8, 9, 16, 17, 32, 48, 64])
@pytest.mark.parametrize("has_injection", [True, False])
def test_hc_down_act_kernel_spec_and_workspace_sizing(
    k: int, lowranks: tuple[int, ...], m: int, has_injection: bool
) -> None:
    for lowrank in lowranks:
        kname, bm, n_tiles, m_tiles, sk = hc_down_act_kernel_spec(
            m, k, lowrank, has_injection=has_injection, sm_count=114
        )
        if m <= 8:
            assert kname == "hx_hc_down_act_regtc_m8_sm89" and bm == 8
        elif m <= 16:
            assert kname == "hx_hc_down_act_regtc_m16_sm89" and bm == 16
        else:
            assert kname == "hx_hc_down_act_regtc_m32_sm89" and bm == 32

        n_active = lowrank + (4 if has_injection else 0)
        assert n_tiles == (n_active + 15) // 16
        assert m_tiles == (m + bm - 1) // bm
        assert 1 <= sk <= 32
        # Must saturate SMs cleanly (>= 80 CTAs on RTX 4090 D across TP1/TP2/TP4)
        assert n_tiles * m_tiles * sk >= 80

        ws = hx_hc_down_act_workspace_bytes(m, k, lowrank, has_injection=has_injection)
        assert ws % 256 == 0
        assert (ws == 0) == (sk == 1)
        flags = hx_hc_down_act_flags_count(m, lowrank, has_injection=has_injection)
        assert flags == n_tiles * m_tiles


@pytest.mark.parametrize("h", [2048, 2560])
@pytest.mark.parametrize("m", [1, 8, 32])
@pytest.mark.parametrize("mode", ["block_only", "fused_mlp", "combine_only_mlp"])
def test_moe_mix_hc_writeback_norm_reference_parity_cpu(h: int, m: int, mode: str) -> None:
    gen = torch.Generator().manual_seed(1000 + h + m)
    streams = 4
    state = (torch.randn((m, streams * h), generator=gen) * 0.5).to(torch.bfloat16)
    routed = (torch.randn((m, h), generator=gen) * 0.25).to(torch.bfloat16)
    shared_proj = (torch.randn((m, h), generator=gen) * 0.25).to(torch.bfloat16)
    shared_gate = (torch.randn((m, 1), generator=gen) * 0.5).to(torch.bfloat16)
    inj = (torch.randn((m, streams), generator=gen) * 0.5).to(torch.bfloat16)
    raw_norm_w = (torch.randn((streams * h,), generator=gen) * 0.05).float()
    gain_1p = (1.0 + raw_norm_w).contiguous()

    if mode == "block_only":
        comb, norm = moe_mix_hc_writeback_norm_reference(
            state, routed, inj, gain_1p, eps=1e-6, streams=streams
        )
        ref_comb, ref_norm = hc_ref.combine_norm(
            state, routed, inj, raw_norm_w, streams=streams, eps=1e-6
        )
        assert torch.equal(comb, ref_comb)
        assert torch.equal(norm, ref_norm)
    elif mode == "fused_mlp":
        comb, norm = moe_mix_hc_writeback_norm_reference(
            state, routed, inj, gain_1p, eps=1e-6, streams=streams,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        branch = routed + shared_proj * torch.sigmoid(shared_gate)
        ref_comb, ref_norm = hc_ref.combine_norm(
            state, branch, inj, raw_norm_w, streams=streams, eps=1e-6
        )
        assert torch.equal(comb, ref_comb)
        assert torch.equal(norm, ref_norm)
    else:
        comb = moe_mix_hc_writeback_norm_reference(
            state, routed, inj, None, streams=streams,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        branch = routed + shared_proj * torch.sigmoid(shared_gate)
        ref_comb = hc_ref.combine(state, branch, inj, streams=streams)
        assert torch.equal(comb, ref_comb)


def test_moe_topk_f32_mix_hc_writeback_norm_reference_cpu() -> None:
    gen = torch.Generator().manual_seed(2026)
    m, k_top, h, streams = 8, 8, 2048, 4
    state = (torch.randn((m, streams * h), generator=gen) * 0.5).to(torch.bfloat16)
    ep = torch.randn((m, k_top, h), generator=gen, dtype=torch.float32) * 0.1
    rw = torch.softmax(torch.randn((m, k_top), generator=gen, dtype=torch.float32), dim=-1)
    shared_proj = (torch.randn((m, h), generator=gen) * 0.2).to(torch.bfloat16)
    shared_gate = (torch.randn((m, 1), generator=gen) * 0.5).to(torch.bfloat16)
    inj = (torch.randn((m, streams), generator=gen) * 0.3).to(torch.bfloat16)
    gain = 1.0 + torch.randn((streams * h,), generator=gen, dtype=torch.float32) * 0.05

    comb, norm = moe_topk_f32_mix_hc_writeback_norm_reference(
        state, ep, inj, gain, router_weights=rw, eps=1e-6, streams=streams,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    assert comb.shape == (m, streams * h) and comb.dtype == torch.bfloat16
    assert norm.shape == (m, streams * h) and norm.dtype == torch.bfloat16
    assert torch.isfinite(comb).all() and torch.isfinite(norm).all()


@pytest.mark.parametrize("world_size", [1, 2, 4])
@pytest.mark.parametrize("has_injection", [True, False])
def test_hc_down_act_reference_tp1_tp2_tp4_cpu(world_size: int, has_injection: bool) -> None:
    gen = torch.Generator().manual_seed(3030 + world_size)
    m, k, full_lowrank = 8, 8192, 256
    local_lowrank = full_lowrank // world_size
    x = (torch.randn((m, k), generator=gen) * 0.25).to(torch.bfloat16)
    w_down_full = (torch.randn((full_lowrank, k), generator=gen) * 0.02).to(torch.bfloat16)
    w_inj = (torch.randn((4, k), generator=gen) * 0.02).to(torch.bfloat16)

    if has_injection:
        padded_full = ((full_lowrank + 4 + 15) // 16) * 16
        w_packed_full = torch.zeros((padded_full, k), dtype=torch.bfloat16)
        w_packed_full[:full_lowrank] = w_down_full
        w_packed_full[full_lowrank : full_lowrank + 4] = w_inj
    else:
        w_packed_full = w_down_full

    ref_bn, ref_inj = hc_down_act_reference(
        x, w_packed_full, lowrank=full_lowrank, has_injection=has_injection, streams=4
    )
    # Cross-check against b12x reference.scaled_silu
    proj_full = (x.float() @ w_down_full.float().t()).to(torch.bfloat16)
    assert torch.equal(ref_bn, hc_ref.scaled_silu(proj_full, streams=4))

    # Shard across TP ranks and verify 0-ULP bit-exact equivalence
    sharded_bns = []
    for rank in range(world_size):
        lo, hi = rank * local_lowrank, (rank + 1) * local_lowrank
        if has_injection:
            padded_r = ((local_lowrank + 4 + 15) // 16) * 16
            w_r = torch.zeros((padded_r, k), dtype=torch.bfloat16)
            w_r[:local_lowrank] = w_down_full[lo:hi]
            w_r[local_lowrank : local_lowrank + 4] = w_inj
        else:
            w_r = w_down_full[lo:hi].contiguous()
        bn_r, inj_r = hc_down_act_reference(
            x, w_r, lowrank=local_lowrank, has_injection=has_injection, streams=4
        )
        sharded_bns.append(bn_r)
        if has_injection:
            assert torch.equal(inj_r, ref_inj)
        else:
            assert inj_r is None

    assert torch.equal(torch.cat(sharded_bns, dim=1), ref_bn)


def test_custom_ops_registered_and_fake_tensor_safe() -> None:
    for op_name in (
        "sm89_moe_mix_hc_writeback_norm",
        "sm89_moe_mix_hc_writeback",
        "sm89_hc_down_act",
        "sm89_hc_down_act_inject",
    ):
        assert hasattr(torch.ops.b12x, op_name)

    with FakeTensorMode():
        m, h, s, lowrank = 8, 2048, 4, 128
        state = torch.empty((m, s * h), dtype=torch.bfloat16)
        routed = torch.empty((m, h), dtype=torch.bfloat16)
        shared_proj = torch.empty((m, h), dtype=torch.bfloat16)
        shared_gate = torch.empty((m, 1), dtype=torch.bfloat16)
        inj = torch.empty((m, s), dtype=torch.bfloat16)
        gain = torch.empty((s * h,), dtype=torch.float32)

        comb, norm = launch_sm89_moe_mix_hc_writeback_norm(
            state, routed, inj, gain, eps=1e-6, streams=s,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        assert comb.shape == (m, s * h) and norm.shape == (m, s * h)

        comb_only = launch_sm89_moe_mix_hc_writeback_norm(
            state, routed, inj, None, streams=s,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        assert comb_only.shape == (m, s * h)

        w_packed = torch.empty((144, s * h), dtype=torch.bfloat16)
        flags = torch.empty((16,), dtype=torch.int32)
        bn, inj_out = launch_sm89_hc_down_act(
            norm, w_packed, flags, lowrank=lowrank, has_injection=True, streams=s
        )
        assert bn.shape == (m, lowrank) and inj_out.shape == (m, 4)

        bn_final, inj_none = launch_sm89_hc_down_act(
            norm, w_packed[:lowrank], flags, lowrank=lowrank, has_injection=False, streams=s
        )
        assert bn_final.shape == (m, lowrank) and inj_none is None


# ---------------------------------------------------------------------------
# 3. Live SM89 CUDA Verification (Skipped cleanly on CPU-only hosts)
# ---------------------------------------------------------------------------


def test_sm89_program_carrier_and_module_load() -> None:
    dev = _require_sm89()
    prog = prepare_sm89_hc_fusion_program(dev)
    assert isinstance(prog, Sm89CubinProgram)
    assert prog.arch == "sm_89"
    assert len(prog.digest) == 24
    fns = load_sm89_hc_fusion_functions(dev)
    assert set(fns.keys()) == set(_KERNELS)


@pytest.mark.parametrize("h", [2048, 2560])
@pytest.mark.parametrize("m", [1, 7, 8, 16, 32, 64])
@pytest.mark.parametrize("fused_mlp", [False, True])
@pytest.mark.parametrize("compute_norm", [True, False])
def test_sm89_moe_mix_hc_writeback_norm_cuda(
    h: int, m: int, fused_mlp: bool, compute_norm: bool
) -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(4040 + h + m + int(fused_mlp))
    streams = 4
    state = (torch.randn((m, streams * h), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    routed = (torch.randn((m, h), generator=gen) * 0.25).to(torch.bfloat16).to(dev)
    shared_proj = (torch.randn((m, h), generator=gen) * 0.25).to(torch.bfloat16).to(dev) if fused_mlp else None
    shared_gate = (torch.randn((m, 1), generator=gen) * 0.5).to(torch.bfloat16).to(dev) if fused_mlp else None
    # Non-contiguous strided injection slice (matches projected[:, lowrank:lowrank+4])
    inj_buf = (torch.randn((m, 144), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    inj = inj_buf[:, 128:132]
    gain = (1.0 + torch.randn((streams * h,), generator=gen) * 0.05).float().to(dev) if compute_norm else None

    comb = torch.empty_like(state)
    norm = torch.empty_like(state) if compute_norm else None
    hx_moe_mix_hc_writeback_norm_sm89(
        state, routed, inj, gain, comb, norm, eps=1e-6, streams=streams,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    torch.cuda.synchronize(dev)

    ref = moe_mix_hc_writeback_norm_reference(
        state, routed, inj, gain, eps=1e-6, streams=streams,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    if compute_norm:
        ref_comb, ref_norm = ref
        torch.testing.assert_close(comb, ref_comb, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(norm, ref_norm, rtol=2e-2, atol=2e-2)
    else:
        torch.testing.assert_close(comb, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("m", [1, 8, 32])
@pytest.mark.parametrize("use_weights", [True, False])
def test_sm89_moe_topk_f32_mix_hc_writeback_norm_cuda(m: int, use_weights: bool) -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(5050 + m + int(use_weights))
    k_top, h, streams = 8, 2048, 4
    state = (torch.randn((m, streams * h), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    ep = (torch.randn((m, k_top, h), generator=gen) * 0.1).float().to(dev)
    rw = torch.softmax(torch.randn((m, k_top), generator=gen), dim=-1).float().to(dev) if use_weights else None
    shared_proj = (torch.randn((m, h), generator=gen) * 0.2).to(torch.bfloat16).to(dev)
    shared_gate = (torch.randn((m, 1), generator=gen) * 0.5).to(torch.bfloat16).to(dev)
    inj = (torch.randn((m, streams), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    gain = (1.0 + torch.randn((streams * h,), generator=gen) * 0.05).float().to(dev)

    comb = torch.empty_like(state)
    norm = torch.empty_like(state)
    hx_moe_topk_f32_mix_hc_writeback_norm_sm89(
        state, ep, inj, gain, comb, norm, router_weights=rw, eps=1e-6, streams=streams,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    torch.cuda.synchronize(dev)

    ref_comb, ref_norm = moe_topk_f32_mix_hc_writeback_norm_reference(
        state, ep, inj, gain, router_weights=rw, eps=1e-6, streams=streams,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    torch.testing.assert_close(comb, ref_comb, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(norm, ref_norm, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("lowrank", [64, 128, 256])
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16, 17, 32, 48, 64])
@pytest.mark.parametrize("has_injection", [True, False])
def test_sm89_hc_down_act_cuda(lowrank: int, m: int, has_injection: bool) -> None:
    dev = _require_sm89()
    gen = torch.Generator(device="cpu").manual_seed(6060 + lowrank + m + int(has_injection))
    k = 8192
    n_padded = ((lowrank + (4 if has_injection else 0) + 15) // 16) * 16
    x = (torch.randn((m, k), generator=gen) * 0.1).to(torch.bfloat16).to(dev)
    w = (torch.randn((n_padded, k), generator=gen) * 0.02).to(torch.bfloat16).to(dev)
    if has_injection:
        w[lowrank + 4 :].zero_()

    bn = torch.empty((m, lowrank), dtype=torch.bfloat16, device=dev)
    inj = torch.empty((m, 4), dtype=torch.bfloat16, device=dev) if has_injection else None
    flags = torch.zeros((hx_hc_down_act_flags_count(m, lowrank, has_injection=has_injection),), dtype=torch.int32, device=dev)

    # Test both auto split_k (> 1) and split_k=1, plus repeated launches for self-clearing flags
    for sk in (None, 1, None):
        hx_hc_down_act_sm89(x, w, bn, inj, streams=4, flags=flags, split_k=sk)
        torch.cuda.synchronize(dev)
        assert int(flags.abs().sum().item()) == 0
        ref_bn, ref_inj = hc_down_act_reference(x, w, lowrank=lowrank, has_injection=has_injection, streams=4)
        torch.testing.assert_close(bn, ref_bn, rtol=2e-2, atol=2e-2)
        if has_injection:
            torch.testing.assert_close(inj, ref_inj, rtol=2e-2, atol=2e-2)


def test_sm89_hc_fusion_cuda_graph_replay() -> None:
    dev = _require_sm89()
    prepare_sm89_hc_fusion_program(dev)
    load_sm89_hc_fusion_functions(dev)

    m, h, s, lowrank = 8, 2048, 4, 64  # TP4 DFlash2 W=8
    k = s * h
    gen = torch.Generator(device="cpu").manual_seed(7070)
    state = (torch.randn((m, k), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    routed = (torch.randn((m, h), generator=gen) * 0.2).to(torch.bfloat16).to(dev)
    shared_proj = (torch.randn((m, h), generator=gen) * 0.2).to(torch.bfloat16).to(dev)
    shared_gate = (torch.randn((m, 1), generator=gen) * 0.4).to(torch.bfloat16).to(dev)
    inj_in = (torch.randn((m, s), generator=gen) * 0.3).to(torch.bfloat16).to(dev)
    gain = (1.0 + torch.randn((k,), generator=gen) * 0.05).float().to(dev)
    w_down = (torch.randn((80, k), generator=gen) * 0.02).to(torch.bfloat16).to(dev)
    flags = torch.zeros((256,), dtype=torch.int32, device=dev)

    # Warmup outside graph
    comb_w, norm_w = launch_sm89_moe_mix_hc_writeback_norm(
        state, routed, inj_in, gain, eps=1e-6, streams=s,
        shared_projected=shared_proj, shared_gate=shared_gate,
    )
    bn_w, inj_w = launch_sm89_hc_down_act(
        norm_w, w_down, flags, lowrank=lowrank, has_injection=True, streams=s
    )
    torch.cuda.synchronize(dev)

    graph = torch.cuda.CUDAGraph()
    stream = torch.cuda.Stream(device=dev)
    stream.wait_stream(torch.cuda.current_stream(dev))
    with torch.cuda.graph(graph, stream=stream):
        comb_g, norm_g = launch_sm89_moe_mix_hc_writeback_norm(
            state, routed, inj_in, gain, eps=1e-6, streams=s,
            shared_projected=shared_proj, shared_gate=shared_gate,
        )
        bn_g, inj_g = launch_sm89_hc_down_act(
            norm_g, w_down, flags, lowrank=lowrank, has_injection=True, streams=s
        )
    torch.cuda.current_stream(dev).wait_stream(stream)

    for _ in range(5):
        comb_g.zero_()
        norm_g.zero_()
        bn_g.zero_()
        inj_g.zero_()
        graph.replay()
        torch.cuda.synchronize(dev)
        assert int(flags.abs().sum().item()) == 0
        assert torch.equal(comb_g, comb_w)
        assert torch.equal(norm_g, norm_w)
        assert torch.equal(bn_g, bn_w)
        assert torch.equal(inj_g, inj_w)
