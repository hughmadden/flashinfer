"""Offline CPU math, SM89 compilation, contract, and GPU parity tests for chunked SM89 KDA prefill."""

from __future__ import annotations

import dataclasses
import importlib
import subprocess
import tempfile
from pathlib import Path

import pytest
import torch
import triton
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource

from b12x.sequence._shared.kda_math import KDA_HEAD_DIM, kda_beta
from b12x.sequence.kda_prefill import (
    Caps,
    _impl,
    _tuning,
    bind as kda_bind,
    plan as kda_plan,
    run as kda_run,
)
from b12x.sequence.kda_prefill.reference import prefill_kda

LOG2E = 1.4426950408889634
BT = 64


def _bf16_round(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).float()


def _forward_sub_inv16(l16: torch.Tensor) -> torch.Tensor:
    heads = l16.shape[0]
    inv = torch.eye(16, dtype=torch.float32).unsqueeze(0).expand(heads, -1, -1).clone()
    for row in range(1, 16):
        inv[:, row, :row] = -torch.bmm(l16[:, row : row + 1, :row], inv[:, :row, :row]).squeeze(1)
    return inv


def _solve_tril_bt64_mirror(lower_mat: torch.Tensor) -> torch.Tensor:
    lower_mat = torch.tril(lower_mat, -1)
    inv = torch.zeros_like(lower_mat)
    for sub in range(4):
        s0, s1 = sub * 16, (sub + 1) * 16
        inv[:, s0:s1, s0:s1] = _forward_sub_inv16(lower_mat[:, s0:s1, s0:s1])
    idx = torch.arange(BT, device=lower_mat.device)
    pair_merge = ((idx[:, None] // 16) == (idx[None, :] // 16) + 1) & (
        ((idx[:, None] // 16) % 2) == 1
    )
    l32 = torch.where(pair_merge[None], lower_mat, 0.0)
    inv = inv - (_bf16_round(_bf16_round(inv) @ _bf16_round(l32)) @ _bf16_round(inv))
    l64 = torch.where(((idx[:, None] >= 32) & (idx[None, :] < 32))[None], lower_mat, 0.0)
    inv = inv - (_bf16_round(_bf16_round(inv) @ _bf16_round(l64)) @ _bf16_round(inv))
    return inv


def _chunked_sm89_cpu_mirror(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    raw_g: torch.Tensor,
    raw_beta: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_pool: torch.Tensor,
    cu_seqlens: torch.Tensor,
    initial_state_indices: torch.Tensor,
    final_state_indices: torch.Tensor,
    checkpoint_state_indices: torch.Tensor,
    checkpoint_offsets: torch.Tensor,
    num_seqs: int,
    num_tokens: int,
    *,
    lower_bound: float = -5.0,
    scale: float | None = None,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    null_state_index: int = 0,
    checkpoint_export: bool = False,
) -> torch.Tensor:
    """Pure-PyTorch mirror of the SM89 BT=64 chunked WY kernel math & rounding."""
    scale_v = KDA_HEAD_DIM**-0.5 if scale is None else float(scale)
    out = torch.zeros_like(q)
    heads = q.shape[1]
    exp_a = torch.exp(a_log.float())[:, None, None]
    dt_b = dt_bias.float()[:, None, :]
    lb_l2 = float(lower_bound) * LOG2E

    for seq_idx in range(num_seqs):
        start = min(int(cu_seqlens[seq_idx].item()), num_tokens)
        end = min(int(cu_seqlens[seq_idx + 1].item()), num_tokens)
        length = max(end - start, 0)
        init_slot = int(initial_state_indices[seq_idx].item())
        final_slot = int(final_state_indices[seq_idx].item())
        if init_slot == null_state_index:
            state = torch.zeros((heads, KDA_HEAD_DIM, KDA_HEAD_DIM), dtype=torch.float32)
        else:
            state = state_pool[init_slot].float().clone()

        ckpt_off = int(checkpoint_offsets[seq_idx].item()) if checkpoint_export else 0
        ckpt_slot = int(checkpoint_state_indices[seq_idx].item()) if checkpoint_export else null_state_index

        for local_start in range(0, length, BT):
            local_end = min(local_start + BT, length)
            valid = local_end - local_start
            t0 = start + local_start
            t1 = start + local_end

            def pad_slice(src: torch.Tensor) -> torch.Tensor:
                buf = torch.zeros((heads, BT) + src.shape[2:], dtype=torch.float32)
                buf[:, :valid] = src[t0:t1].transpose(0, 1).float()
                return buf

            qc = pad_slice(q)
            kc = pad_slice(k)
            vc = pad_slice(v)
            gc = pad_slice(raw_g)
            bc = torch.zeros((heads, BT), dtype=torch.float32)
            bc[:, :valid] = kda_beta(raw_beta[t0:t1]).transpose(0, 1)

            if qk_l2norm:
                qc = qc * torch.rsqrt((qc * qc).sum(dim=-1, keepdim=True) + eps)
                kc = kc * torch.rsqrt((kc * kc).sum(dim=-1, keepdim=True) + eps)

            g2 = lb_l2 * torch.sigmoid(exp_a * (gc + dt_b))
            g2[:, valid:, :] = 0.0
            g_cum = torch.cumsum(g2, dim=1)
            g_last = g_cum[:, -1, :]
            lam = torch.exp2(g_cum)
            lam_c = torch.exp2(g_last)

            qt = _bf16_round(qc * lam * scale_v)
            kt_beta = _bf16_round(kc * lam * bc[:, :, None])
            kd = _bf16_round(kc * torch.exp2(g_last[:, None, :] - g_cum))

            lower_mat = torch.zeros((heads, BT, BT), dtype=torch.float32)
            aqk = torch.zeros((heads, BT, BT), dtype=torch.float32)
            for si in range(4):
                i0, i1 = si * 16, (si + 1) * 16
                gi = g_cum[:, i0:i1, :]
                qi_blk = qc[:, i0:i1, :]
                ki_blk = kc[:, i0:i1, :]
                bi_blk = bc[:, i0:i1]
                row_idx = torch.arange(16)
                akk_ii = torch.zeros((heads, 16, 16), dtype=torch.float32)
                aqk_ii = torch.zeros((heads, 16, 16), dtype=torch.float32)
                for jj in range(16):
                    caus_eq = row_idx >= jj
                    caus_gt = row_idx > jj
                    kj_row = ki_blk[:, jj : jj + 1, :]
                    gj_row = gi[:, jj : jj + 1, :]
                    decay = torch.where(
                        caus_eq[None, :, None],
                        torch.exp2((gi - gj_row).clamp_max(0.0)),
                        0.0,
                    )
                    kd_j = kj_row * decay
                    akk_ii[:, :, jj] = torch.where(
                        caus_gt[None, :], (ki_blk * kd_j).sum(dim=-1), 0.0
                    )
                    aqk_ii[:, :, jj] = torch.where(
                        caus_eq[None, :], (qi_blk * kd_j).sum(dim=-1), 0.0
                    )
                lower_mat[:, i0:i1, i0:i1] = akk_ii * bi_blk[:, :, None]
                aqk[:, i0:i1, i0:i1] = _bf16_round(aqk_ii * scale_v)
                if si > 0:
                    gsub = g_cum[:, i0 - 1 : i0, :]
                    kr = _bf16_round(kc[:, i0:i1, :] * torch.exp2(gi - gsub))
                    qr = _bf16_round(qc[:, i0:i1, :] * scale_v * torch.exp2(gi - gsub))
                    for sj in range(si):
                        j0, j1 = sj * 16, (sj + 1) * 16
                        gj = g_cum[:, j0:j1, :]
                        kcol = _bf16_round(kc[:, j0:j1, :] * torch.exp2(gsub - gj))
                        lower_mat[:, i0:i1, j0:j1] = (kr @ kcol.transpose(-1, -2)) * bc[:, i0:i1, None]
                        aqk[:, i0:i1, j0:j1] = _bf16_round(qr @ kcol.transpose(-1, -2))

            inv = _solve_tril_bt64_mirror(lower_mat)
            w_mat = _bf16_round(_bf16_round(inv) @ kt_beta)
            u_mat = _bf16_round(_bf16_round(inv) @ _bf16_round(vc * bc[:, :, None]))

            s_chunk = _bf16_round(state)
            v_new = _bf16_round(u_mat - (w_mat @ s_chunk.transpose(-1, -2)))
            o_chunk = (qt @ s_chunk.transpose(-1, -2)) + (_bf16_round(torch.tril(aqk)) @ v_new)
            out[t0:t1] = o_chunk[:, :valid].transpose(0, 1).to(torch.bfloat16)

            if (
                checkpoint_export
                and ckpt_slot != null_state_index
                and 0 < ckpt_off <= length
                and local_start < ckpt_off <= local_end
            ):
                m = ckpt_off - local_start
                gm_slice = g2[:, :m, :]
                gc_m = torch.cumsum(gm_slice, dim=1)
                g_last_m = gc_m[:, -1, :]
                km_dec = _bf16_round(kc[:, :m, :] * torch.exp2(g_last_m[:, None, :] - gc_m))
                state_pool[ckpt_slot] = s_chunk * torch.exp2(g_last_m)[:, None, :] + (
                    v_new[:, :m, :].transpose(-1, -2) @ km_dec
                )

            state = state * lam_c[:, None, :] + (v_new.transpose(-1, -2) @ kd)

        if final_slot != null_state_index:
            state_pool[final_slot] = state

    return out


def _rrmse(ref: torch.Tensor, actual: torch.Tensor) -> float:
    ref_f = ref.float()
    act_f = actual.float()
    return float(
        ((ref_f - act_f).square().mean().sqrt() / (ref_f.square().mean().sqrt() + 1e-8)).item()
    )


def _make_problem(
    *,
    lengths: list[int],
    heads: int,
    seed: int = 17,
    total_rows: int | None = None,
    qk_l2norm: bool = True,
    gate_profile: str = "normal",
    key_profile: str = "random",
    noncontiguous: bool = False,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)
    live_tokens = cu[-1]
    rows = live_tokens if total_rows is None else total_rows
    base_scale = 0.08 if not qk_l2norm else 0.5

    if noncontiguous:
        qkv = (torch.randn(rows, 3 * heads, KDA_HEAD_DIM, generator=gen) * base_scale).to(torch.bfloat16)
        qkv[:, 2 * heads :] = 3.25
        q = qkv[:, :heads]
        k = qkv[:, heads : 2 * heads]
        v = (torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen) * 0.5).to(torch.bfloat16)
        raw_g_buf = torch.randn(rows, 2 * heads, KDA_HEAD_DIM, generator=gen).to(torch.bfloat16)
        raw_g_buf[:, heads:] = -7.5
        raw_g = raw_g_buf[:, :heads]
        raw_beta_buf = torch.randn(rows, 2 * heads, generator=gen).to(torch.bfloat16)
        raw_beta_buf[:, 1::2] = 9.5
        raw_beta = raw_beta_buf[:, ::2]
    else:
        qkv = None
        raw_g_buf = None
        raw_beta_buf = None
        q = (torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen) * base_scale).to(torch.bfloat16)
        k = (torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen) * base_scale).to(torch.bfloat16)
        v = (torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen) * 0.5).to(torch.bfloat16)
        raw_g = torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen).to(torch.bfloat16)
        raw_beta = torch.randn(rows, heads, generator=gen).to(torch.bfloat16)

    if gate_profile == "saturated":
        raw_g.fill_(10.0)
    elif gate_profile == "long_memory":
        raw_g[:, :, :32] = -12.0
    elif gate_profile == "slow_collinear":
        raw_g.fill_(-12.0)

    if key_profile == "collinear":
        one_key = torch.randn(1, heads, KDA_HEAD_DIM, generator=gen).to(torch.bfloat16)
        k.copy_(one_key.expand_as(k))
        q.copy_(one_key.expand_as(q))
        raw_beta.fill_(8.0)

    a_log = torch.randn(heads, generator=gen, dtype=torch.float32) * 0.2
    dt_bias = torch.randn(heads, KDA_HEAD_DIM, generator=gen, dtype=torch.float32) * 0.2
    return {
        "q": q,
        "k": k,
        "v": v,
        "raw_g": raw_g,
        "raw_beta": raw_beta,
        "A_log": a_log,
        "dt_bias": dt_bias,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32),
        "live_tokens": live_tokens,
        "noncontiguous": noncontiguous,
        "qkv_backing": qkv,
        "raw_g_backing": raw_g_buf,
        "raw_beta_backing": raw_beta_buf,
    }


def _move_problem_to_device(data: dict[str, object], device: torch.device) -> dict[str, object]:
    """Transfer backing storage before slicing so noncontiguous strides survive device moves."""
    if not data.get("noncontiguous"):
        return {
            "q": data["q"].to(device),
            "k": data["k"].to(device),
            "v": data["v"].to(device),
            "raw_g": data["raw_g"].to(device),
            "raw_beta": data["raw_beta"].to(device),
            "A_log": data["A_log"].to(device),
            "dt_bias": data["dt_bias"].to(device),
            "cu_seqlens": data["cu_seqlens"].to(device),
            "qkv_backing": None,
            "raw_g_backing": None,
            "raw_beta_backing": None,
        }
    heads = int(data["q"].shape[1])
    qkv_gpu = data["qkv_backing"].to(device)
    g_buf_gpu = data["raw_g_backing"].to(device)
    beta_buf_gpu = data["raw_beta_backing"].to(device)
    q_gpu = qkv_gpu[:, :heads]
    k_gpu = qkv_gpu[:, heads : 2 * heads]
    g_gpu = g_buf_gpu[:, :heads]
    beta_gpu = beta_buf_gpu[:, ::2]
    assert not q_gpu.is_contiguous() and q_gpu.stride() == (3 * heads * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert not k_gpu.is_contiguous() and k_gpu.stride() == (3 * heads * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert not g_gpu.is_contiguous() and g_gpu.stride() == (2 * heads * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert not beta_gpu.is_contiguous() and beta_gpu.stride() == (2 * heads, 2)
    return {
        "q": q_gpu,
        "k": k_gpu,
        "v": data["v"].to(device),
        "raw_g": g_gpu,
        "raw_beta": beta_gpu,
        "A_log": data["A_log"].to(device),
        "dt_bias": data["dt_bias"].to(device),
        "cu_seqlens": data["cu_seqlens"].to(device),
        "qkv_backing": qkv_gpu,
        "raw_g_backing": g_buf_gpu,
        "raw_beta_backing": beta_buf_gpu,
    }


def _sm89_device_spec(ordinal: int = 0):
    return type("DeviceSpec", (), {"compute_capability": (8, 9), "sm_count": 128, "ordinal": ordinal})()


def _ptxas_stats(ptx: str) -> tuple[int, int, int]:
    with tempfile.NamedTemporaryFile("w", suffix=".ptx", delete=True) as ptx_file:
        ptx_file.write(ptx)
        ptx_file.flush()
        proc = subprocess.run(
            ["ptxas", "-arch=sm_89", "-v", ptx_file.name, "-o", "/dev/null"],
            capture_output=True,
            text=True,
            check=True,
        )
    regs = 0
    stack = 0
    spill = 0
    for line in proc.stderr.splitlines():
        if "Used" in line and "registers" in line:
            parts = line.split()
            for idx, tok in enumerate(parts):
                if tok.startswith("registers"):
                    regs = int(parts[idx - 1])
        if "bytes stack frame" in line:
            for seg in line.split(","):
                seg = seg.strip()
                if "bytes stack frame" in seg:
                    stack = int(seg.split()[0])
                elif "bytes spill" in seg:
                    spill = max(spill, int(seg.split()[0]))
    return regs, stack, spill


# ---------------------------------------------------------------------------
# 1. Pure-CPU Mathematical Equivalence Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lengths", "heads", "qk_l2norm", "gate_profile", "lower_bound", "noncontiguous"),
    [
        ([2048], 12, True, "normal", -5.0, False),
        ([2048], 12, True, "normal", -5.0, True),
        ([0, 17, 32, 65, 513], 12, True, "normal", -5.0, True),
        ([17, 32, 65, 513], 8, False, "normal", -0.5, False),
        ([512], 8, True, "saturated", -5.0, False),
        ([4096], 1, True, "long_memory", -5.0, False),
    ],
)
def test_chunked_sm89_cpu_math_matches_reference(
    lengths: list[int],
    heads: int,
    qk_l2norm: bool,
    gate_profile: str,
    lower_bound: float,
    noncontiguous: bool,
):
    data = _make_problem(
        lengths=lengths,
        heads=heads,
        seed=42,
        total_rows=sum(lengths) + 23,
        qk_l2norm=qk_l2norm,
        gate_profile=gate_profile,
        noncontiguous=noncontiguous,
    )
    num_seqs = len(lengths)
    null_slot = 2
    pool_size = 2 * num_seqs + 4
    init_idx = torch.tensor(
        [null_slot if i == 0 else (3 + i) for i in range(num_seqs)], dtype=torch.int32
    )
    final_idx = torch.tensor(
        [4 + num_seqs + i if i != 1 else null_slot for i in range(num_seqs)], dtype=torch.int32
    )
    gen = torch.Generator(device="cpu").manual_seed(99)
    pool_ref = torch.randn(pool_size, heads, KDA_HEAD_DIM, KDA_HEAD_DIM, generator=gen) * 0.15
    pool_ref[null_slot] = 0.0
    pool_chunk = pool_ref.clone()
    dummy_ckpt = torch.full((num_seqs,), null_slot, dtype=torch.int32)
    dummy_off = torch.zeros((num_seqs,), dtype=torch.int32)

    ref_out = prefill_kda(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_ref,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        dummy_ckpt,
        dummy_off,
        num_seqs,
        data["live_tokens"],
        lower_bound=lower_bound,
        qk_l2norm=qk_l2norm,
        null_state_index=null_slot,
    )
    chunk_out = _chunked_sm89_cpu_mirror(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_chunk,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        dummy_ckpt,
        dummy_off,
        num_seqs,
        data["live_tokens"],
        lower_bound=lower_bound,
        qk_l2norm=qk_l2norm,
        null_state_index=null_slot,
    )

    live = data["live_tokens"]
    assert torch.isfinite(chunk_out[:live]).all()
    assert _rrmse(ref_out[:live], chunk_out[:live]) < 1e-2
    for seq_idx in range(num_seqs):
        slot = int(final_idx[seq_idx].item())
        assert torch.isfinite(pool_chunk[slot]).all()
        if slot == null_slot:
            assert torch.equal(pool_chunk[slot], pool_ref[slot])
        else:
            assert _rrmse(pool_ref[slot], pool_chunk[slot]) < 5e-3


def test_chunked_sm89_cpu_math_checkpoints_arbitrary_offsets():
    lengths = [40, 1, 100, 128]
    heads = 12
    data = _make_problem(lengths=lengths, heads=heads, seed=71)
    init_idx = torch.tensor([1, 0, 2, 3], dtype=torch.int32)
    final_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int32)
    ckpt_idx = torch.tensor([8, 0, 9, 10], dtype=torch.int32)
    ckpt_off = torch.tensor([16, 0, 96, 128], dtype=torch.int32)

    pool_ref = torch.randn(12, heads, KDA_HEAD_DIM, KDA_HEAD_DIM) * 0.2
    pool_ref[0] = 0.0
    pool_chunk = pool_ref.clone()
    pool_nockpt = pool_ref.clone()

    ref_out = prefill_kda(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_ref,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        ckpt_idx,
        ckpt_off,
        len(lengths),
        data["live_tokens"],
        lower_bound=-5.0,
        null_state_index=0,
    )
    out_ckpt = _chunked_sm89_cpu_mirror(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_chunk,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        ckpt_idx,
        ckpt_off,
        len(lengths),
        data["live_tokens"],
        lower_bound=-5.0,
        null_state_index=0,
        checkpoint_export=True,
    )
    out_nockpt = _chunked_sm89_cpu_mirror(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_nockpt,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        ckpt_idx,
        ckpt_off,
        len(lengths),
        data["live_tokens"],
        lower_bound=-5.0,
        null_state_index=0,
        checkpoint_export=False,
    )

    assert torch.equal(out_ckpt, out_nockpt)
    for slot in final_idx.tolist():
        assert torch.equal(pool_chunk[slot], pool_nockpt[slot])
        assert _rrmse(pool_ref[slot], pool_chunk[slot]) < 5e-3
    assert _rrmse(ref_out, out_ckpt) < 1e-2
    for cslot in (8, 9, 10):
        assert torch.isfinite(pool_chunk[cslot]).all()
        assert _rrmse(pool_ref[cslot], pool_chunk[cslot]) < 5e-3


def test_chunked_sm89_cpu_math_near_collinear_stays_finite():
    data = _make_problem(
        lengths=[2048],
        heads=1,
        seed=5,
        gate_profile="slow_collinear",
        key_profile="collinear",
    )
    pool = torch.zeros(2, 1, KDA_HEAD_DIM, KDA_HEAD_DIM, dtype=torch.float32)
    out = _chunked_sm89_cpu_mirror(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool,
        data["cu_seqlens"],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([1], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        1,
        2048,
        lower_bound=-5.0,
        null_state_index=0,
    )
    assert torch.isfinite(out).all()
    assert torch.isfinite(pool[1]).all()
    assert float(out.abs().max().item()) < 5.0


# ---------------------------------------------------------------------------
# 2. SM89 Module, Schedule, Scratch & Contract Tests
# ---------------------------------------------------------------------------


def _load_chunked_module():
    return importlib.import_module("b12x.sequence.kda_prefill._sm89_chunked")


def test_sm89_chunked_module_contract_and_max_chunks_bound():
    mod = _load_chunked_module()
    assert mod.CHUNK_TOKENS == 64
    assert mod.SERIAL_MAX_TOKENS == 64
    for max_tokens in (1, 17, 64, 65, 128, 513, 2048):
        for max_seqs in (1, 2, 7, 16, 64):
            bound = mod.max_chunk_count(max_tokens, max_seqs)
            assert bound >= max_tokens // 64 + min(max_seqs, max_tokens) // 64
            # Check worst-case construction matching the tight combinatorial upper bound:
            active = min(max_seqs, max_tokens)
            if active > 0:
                rem = max_tokens - active
                assert bound == active + rem // 64


def test_sm89_chunked_schedule_fits_native_ws_on_kimi31_and_caps_vram():
    mod = _load_chunked_module()
    dev = torch.device("cuda", 0)
    tdev = _sm89_device_spec()

    for heads, max_tokens, max_seqs, expect_single_window in [
        (12, 2048, 1, True),
        (12, 4096, 1, False),
        (64, 4096, 1, False),
        (12, 2048, 16, False),
    ]:
        caps = Caps(
            device=dev,
            max_tokens=max_tokens,
            max_seqs=max_seqs,
            max_state_slots=32,
            heads=heads,
            head_dim=KDA_HEAD_DIM,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            checkpoint_export=False,
        )
        cfg = _tuning.TUNING.default_config(_impl._query(caps, {}), tdev)
        native_layout = _impl._materialize_layout(caps, cfg)
        ws_avail = native_layout.scratch_specs()[0].nbytes - native_layout.offsets["ws"]
        sched = mod.select_chunked_schedule(caps, ws_avail_bytes=ws_avail)
        assert sched.max_chunks == mod.max_chunk_count(max_tokens, max_seqs)
        assert 1 <= sched.head_window <= heads
        assert sched.ws_required_bytes <= ws_avail
        if expect_single_window:
            assert sched.head_window == heads
        else:
            num_windows = (heads + sched.head_window - 1) // sched.head_window
            assert sched.head_window == (heads + num_windows - 1) // num_windows


def test_sm89_plan_hybrid_dispatch_contract(monkeypatch: pytest.MonkeyPatch):
    mod = _load_chunked_module()
    sm89_triton = importlib.import_module("b12x.sequence.kda_prefill._sm89_triton")

    compile_calls: list[tuple[str, int]] = []

    def fake_serial_compile(query_payload, config_payload, ordinal):
        compile_calls.append(("serial", int(query_payload["max_tokens"])))
        return ()

    def fake_chunked_compile(query_payload, config_payload, ordinal):
        compile_calls.append(("chunked", int(query_payload["max_tokens"])))
        return ()

    monkeypatch.setattr(sm89_triton, "compile_sm89_prefill", fake_serial_compile)
    monkeypatch.setattr(mod, "compile_sm89_chunked", fake_chunked_compile)
    monkeypatch.setattr(sm89_triton, "load_programs", lambda programs: None)

    tdev = _sm89_device_spec()
    for max_tokens, expected_mode in [(16, "serial"), (64, "serial"), (128, "chunked"), (2048, "chunked")]:
        caps = Caps(
            device=torch.device("cuda", 0),
            max_tokens=max_tokens,
            max_seqs=1,
            max_state_slots=16,
            heads=12,
            head_dim=KDA_HEAD_DIM,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            checkpoint_export=False,
        )
        compile_calls.clear()
        plan = sm89_triton.make_sm89_plan(caps, invocation={}, override=None)
        cfg = _tuning.TUNING.default_config(_impl._query(caps, {}), tdev)
        selection = type("Selection", (), {"config": cfg})()
        jobs = plan._compile_jobs(cfg, tdev)
        if expected_mode == "serial":
            assert len(jobs) == 1
            assert "_sm89_triton:compile_sm89_prefill" in jobs[0].factory
        else:
            assert len(jobs) == 2
            assert "_sm89_triton:compile_sm89_prefill" in jobs[0].factory
            assert "_sm89_chunked:compile_sm89_chunked" in jobs[1].factory
        state = plan._materialize(selection, tdev)
        expected_calls = (
            [("serial", max_tokens)]
            if expected_mode == "serial"
            else [("serial", max_tokens), ("chunked", max_tokens)]
        )
        assert compile_calls == expected_calls
        assert dataclasses.is_dataclass(state)


def test_sm89_chunked_plan_short_dispatch_routes_to_serial_without_reading_num_tokens(
    monkeypatch: pytest.MonkeyPatch,
):
    mod = _load_chunked_module()
    sm89_triton = importlib.import_module("b12x.sequence.kda_prefill._sm89_triton")
    tdev = _sm89_device_spec()

    monkeypatch.setattr(
        sm89_triton,
        "compile_sm89_prefill",
        lambda *_a, **_kw: ("serial_prog",),
    )
    monkeypatch.setattr(
        mod,
        "compile_sm89_chunked",
        lambda *_a, **_kw: ("chunked_prog",),
    )
    monkeypatch.setattr(sm89_triton, "load_programs", lambda programs: None)

    dispatches: list[tuple[str, int]] = []
    monkeypatch.setattr(
        sm89_triton,
        "_launch_kda_kernel",
        lambda prog, binding, **_kw: dispatches.append(("serial", int(binding.token_capacity))),
    )
    monkeypatch.setattr(
        mod,
        "launch_sm89_chunked",
        lambda progs, sched, binding, **_kw: dispatches.append(("chunked", int(binding.token_capacity))),
    )

    heads = 12
    caps = Caps(
        device=torch.device("cuda", 0),
        max_tokens=2048,
        max_seqs=2,
        max_state_slots=8,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
    )
    plan = sm89_triton.make_sm89_plan(caps, invocation={}, override=None)
    cfg = _tuning.TUNING.default_config(_impl._query(caps, {}), tdev)
    state = plan._materialize(type("Selection", (), {"config": cfg})(), tdev)

    class _CaptureSafeNumTokens(torch.Tensor):
        pass

    def _forbid_host_read(name: str):
        def _boom(*_a, **_kw):
            raise AssertionError(f"must not read num_tokens via {name} during capture")

        return _boom

    contract_mod = importlib.import_module("b12x.sequence._shared.delta_prefill.contract")
    monkeypatch.setattr(contract_mod, "require_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "require_row_contiguous", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "require_paged_recurrent_state", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "scratch_tensor", lambda s, _specs, **_kw: s)

    def _bind_for(token_cap: int):
        data = _make_problem(lengths=[min(token_cap, 16)], heads=heads, seed=11, total_rows=token_cap)
        scratch = torch.zeros(state.layout.scratch_specs()[0].shape, dtype=torch.uint8)
        num_tokens = torch.tensor([min(token_cap, 16)], dtype=torch.int32).as_subclass(
            _CaptureSafeNumTokens
        )
        # Monkeypatch scalar readback methods on this instance to assert capture safety.
        object.__setattr__(num_tokens, "item", _forbid_host_read("item"))
        object.__setattr__(num_tokens, "cpu", _forbid_host_read("cpu"))
        return state.bind(
            _plan=plan,
            scratch=scratch,
            q=data["q"],
            k=data["k"],
            v=data["v"],
            raw_g=data["raw_g"],
            raw_beta=data["raw_beta"],
            A_log=data["A_log"],
            dt_bias=data["dt_bias"],
            recurrent_state=torch.zeros(8, heads, KDA_HEAD_DIM, KDA_HEAD_DIM),
            cu_seqlens=torch.tensor([0, min(token_cap, 16), min(token_cap, 16)], dtype=torch.int32),
            initial_state_indices=torch.zeros(2, dtype=torch.int32),
            final_state_indices=torch.ones(2, dtype=torch.int32),
            checkpoint_state_indices=torch.zeros(2, dtype=torch.int32),
            checkpoint_offsets=torch.zeros(2, dtype=torch.int32),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=num_tokens,
            output=torch.zeros_like(data["q"]),
        )

    short_binding = _bind_for(16)
    state.run(short_binding, lower_bound=-5.0)
    full_binding = _bind_for(2048)
    state.run(full_binding, lower_bound=-5.0, max_live_tokens=64)
    state.run(full_binding, lower_bound=-5.0, max_live_tokens=65)
    assert dispatches == [("serial", 16), ("serial", 2048), ("chunked", 2048)]


@pytest.mark.parametrize(
    ("heads", "max_tokens", "max_seqs", "ckpt"),
    [
        (12, 2048, 1, False),
        (12, 4096, 4, True),
    ],
)
def test_launch_sm89_chunked_cpu_dry_run_arg_counts_and_windows(
    heads: int,
    max_tokens: int,
    max_seqs: int,
    ckpt: bool,
):
    mod = _load_chunked_module()
    sm89_triton = importlib.import_module("b12x.sequence.kda_prefill._sm89_triton")
    tdev = _sm89_device_spec()
    caps = Caps(
        device=torch.device("cuda", 0),
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=8,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=ckpt,
    )
    cfg = _tuning.TUNING.default_config(_impl._query(caps, {}), tdev)
    native_layout = _impl._materialize_layout(caps, cfg)
    chunked_layout, sched = mod.ensure_chunked_layout(caps, native_layout)
    plan = sm89_triton.make_sm89_plan(caps, invocation={}, override=None)

    specs = mod.build_offline_compile_specs(
        qk_l2norm=True,
        max_seqs_one=(max_seqs == 1),
        checkpoint_export=ckpt,
    )
    launch_log: list[tuple[str, tuple[int, ...], int]] = []

    def _make_fake_kernel(name: str, expected_runtime_args: int):
        class _FakeCompiled:
            def __getitem__(self, grid):
                def _call(*args):
                    assert len(args) == expected_runtime_args, (
                        f"{name} got {len(args)} args, expected {expected_runtime_args}"
                    )
                    launch_log.append((name, tuple(grid), len(args)))

                return _call

        return _FakeCompiled()

    programs = tuple(
        _make_fake_kernel(name, sum(1 for v in sig.values() if v != "constexpr"))
        for name, _fn, sig, _cx, _nw, _ns in specs
    )
    scratch = torch.zeros(chunked_layout.scratch_specs()[0].shape, dtype=torch.uint8)
    data = _make_problem(lengths=[max_tokens // max_seqs] * max_seqs, heads=heads, seed=7)
    # Bind through chunked_layout without any fake plan.caps object.
    ws_view = scratch.narrow(
        0,
        chunked_layout.offsets["ws"],
        chunked_layout.scratch_specs()[0].nbytes - chunked_layout.offsets["ws"],
    )
    fake_binding = type(
        "FakeBinding",
        (),
        {
            "_state": chunked_layout,
            "ws": ws_view,
            "q": data["q"],
            "k": data["k"],
            "v": data["v"],
            "raw_g": data["raw_g"],
            "raw_beta": data["raw_beta"],
            "A_log": data["A_log"],
            "dt_bias": data["dt_bias"],
            "recurrent_state": torch.zeros(8, heads, KDA_HEAD_DIM, KDA_HEAD_DIM),
            "cu_seqlens": data["cu_seqlens"],
            "initial_state_indices": torch.zeros(max_seqs, dtype=torch.int32),
            "final_state_indices": torch.ones(max_seqs, dtype=torch.int32),
            "checkpoint_offsets": torch.full((max_seqs,), 16, dtype=torch.int32),
            "checkpoint_state_indices": torch.full((max_seqs,), 2, dtype=torch.int32),
            "num_seqs": torch.tensor([max_seqs], dtype=torch.int32),
            "num_tokens": torch.tensor([data["live_tokens"]], dtype=torch.int32),
            "output": torch.zeros_like(data["q"]),
            "token_capacity": data["q"].shape[0],
            "seq_capacity": max_seqs,
            "plan": None,
        },
    )()

    entered_devices: list[torch.device] = []
    orig_cuda_device = torch.cuda.device

    class _TrackDevice:
        def __init__(self, dev):
            self._dev = torch.device(dev)

        def __enter__(self):
            entered_devices.append(self._dev)
            return self

        def __exit__(self, *args):
            return False

    orig_patch = mod.torch.cuda.device
    mod.torch.cuda.device = _TrackDevice
    try:
        mod.launch_sm89_chunked(
            programs,
            sched,
            fake_binding,
            lower_bound=-5.0,
            scale=KDA_HEAD_DIM**-0.5,
            eps=1e-6,
            qk_l2norm=True,
            checkpoint_export=ckpt,
            grid_seqs=max_seqs,
        )
    finally:
        mod.torch.cuda.device = orig_cuda_device if orig_patch is _TrackDevice else orig_patch
    num_windows = (heads + sched.head_window - 1) // sched.head_window
    per_win_kernels = 6 if ckpt else 5
    expected_launches = (0 if max_seqs == 1 else 1) + num_windows * per_win_kernels
    assert len(launch_log) == expected_launches
    assert entered_devices == [caps.device]
    del plan


def test_sm89_chunked_real_plan_prepare_bind_run_at_65_tokens_and_public_ws_extent(
    monkeypatch: pytest.MonkeyPatch,
):
    from contextlib import nullcontext
    from b12x._lib import program_cache
    from b12x.preparation import PreparationSession, PreparedCall, _measurement
    from b12x.preparation.device import DetectedDevice
    from b12x.preparation.types import DeviceIdentity, require_prepared as _real_require_prepared

    mod = _load_chunked_module()
    sm89_triton = importlib.import_module("b12x.sequence.kda_prefill._sm89_triton")
    prep_mod = importlib.import_module("b12x.sequence.kda_prefill._preparation")
    ops_mod = importlib.import_module("b12x.sequence.kda_prefill._ops")
    session_mod = importlib.import_module("b12x.preparation.session")

    dev1 = torch.device("cuda", 1)
    tdev1 = DetectedDevice(
        ordinal=1,
        identity=DeviceIdentity(
            vendor="nvidia",
            compute_capability=(8, 9),
            sm_count=128,
            product_name="NVIDIA L40S",
        ),
    )
    monkeypatch.setattr(prep_mod, "get_sm_version", lambda _d=None: 89)
    monkeypatch.setattr(session_mod, "detect_device", lambda _d=None: tdev1)
    monkeypatch.setattr("b12x.preparation.device.detect_device", lambda _d=None: tdev1)
    monkeypatch.setattr(program_cache, "stack_limit_bytes", lambda: 1024)
    monkeypatch.setattr(_measurement, "_l2_flush_fn", lambda device, *, enabled: (lambda: None))
    monkeypatch.setattr(sm89_triton, "load_programs", lambda programs: None)
    monkeypatch.setattr(
        ops_mod, "require_prepared", lambda p, cid, _dev=None: _real_require_prepared(p, cid)
    )

    active_dev: list[torch.device | None] = [torch.device("cuda", 0)]
    launch_seen: list[tuple[str, torch.device | None, int | None]] = []

    class _GuardDevice:
        def __init__(self, dev):
            self._next = torch.device(dev)
            self._prev = None

        def __enter__(self):
            self._prev = active_dev[0]
            active_dev[0] = self._next
            return self

        def __exit__(self, *args):
            active_dev[0] = self._prev
            return False

    monkeypatch.setattr(torch.cuda, "device", _GuardDevice)

    def _recording_specs(*args, **kwargs):
        class _RecKernel:
            __b12x_dependencies__ = ()

            def __init__(self, kname: str):
                self.kname = kname

            def __getitem__(self, grid):
                def _call(*kargs):
                    null_arg = kargs[16] if self.kname == "_k2_state_carry_kernel" else None
                    launch_seen.append((self.kname, active_dev[0], null_arg))

                return _call

        return tuple(_RecKernel(s[0]) for s in mod._kernel_signatures(**kwargs))

    monkeypatch.setattr(
        sm89_triton,
        "compile_sm89_prefill",
        lambda *_a, **_kw: ("serial_unused",),
    )
    monkeypatch.setattr(
        mod,
        "compile_sm89_chunked",
        lambda qp, cp, ordinal: _recording_specs(
            qk_l2norm=bool(qp["qk_l2norm"]),
            max_seqs_one=int(qp["max_seqs"]) == 1,
            checkpoint_export=bool(qp["checkpoint_export"]),
            a_log_dtype=str(qp["a_log_dtype"]),
            dt_bias_dtype=str(qp["dt_bias_dtype"]),
            idx_dtype=str(qp["state_indices_dtype"]),
            has_null_slot=qp["null_state_index"] is not None,
        ),
    )

    # 1) FI-01 + FI-19 + FI-09: Real plan -> prepare -> bind -> run at 65 tokens on non-current cuda:1.
    caps = Caps(
        device=dev1,
        max_tokens=65,
        max_seqs=1,
        max_state_slots=4,
        heads=4,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
        null_state_index=None,
    )
    data = _make_problem(lengths=[65], heads=4, seed=55, total_rows=65)
    plan = kda_plan(caps)
    assert not hasattr(plan, "caps")

    # CPU-only PreparationSession compile step mocks CPU device tensors with cpu device check bypassed.
    contract_mod = importlib.import_module("b12x.sequence._shared.delta_prefill.contract")
    monkeypatch.setattr(contract_mod, "require_tensor", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "require_row_contiguous", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "require_paged_recurrent_state", lambda *a, **kw: None)
    monkeypatch.setattr(contract_mod, "scratch_tensor", lambda s, _specs, **_kw: s)

    with PreparationSession(device=dev1, autotune=False, compile_workers=0) as session:
        monkeypatch.setattr(session, "_synchronize", lambda: None)
        monkeypatch.setattr(session, "_gpu_scope", nullcontext)
        def _prep_call(state):
            scr = torch.empty(state.layout.scratch_specs()[0].shape, dtype=torch.uint8)
            b = state.bind(
                _plan=plan,
                scratch=scr,
                q=data["q"],
                k=data["k"],
                v=data["v"],
                raw_g=data["raw_g"],
                raw_beta=data["raw_beta"],
                A_log=data["A_log"],
                dt_bias=data["dt_bias"],
                recurrent_state=torch.zeros(4, 4, KDA_HEAD_DIM, KDA_HEAD_DIM),
                cu_seqlens=data["cu_seqlens"],
                initial_state_indices=torch.zeros(1, dtype=torch.int32),
                final_state_indices=torch.zeros(1, dtype=torch.int32),
                checkpoint_state_indices=torch.zeros(1, dtype=torch.int32),
                checkpoint_offsets=torch.zeros(1, dtype=torch.int32),
                num_seqs=torch.tensor([1], dtype=torch.int32),
                num_tokens=torch.tensor([65], dtype=torch.int32),
                output=torch.zeros_like(data["q"]),
            )
            return PreparedCall(run=lambda: state.run(b, lower_bound=-5.0), owners=(scr,))

        session.prepare((plan.request(name="kda-65-cpu-dryrun", prepare_call=_prep_call),))
        scratch = torch.empty(plan.memory_requirements().scratch[0].shape, dtype=torch.uint8)
        binding = kda_bind(
            plan,
            scratch=scratch,
            q=data["q"],
            k=data["k"],
            v=data["v"],
            raw_g=data["raw_g"],
            raw_beta=data["raw_beta"],
            A_log=data["A_log"],
            dt_bias=data["dt_bias"],
            recurrent_state=torch.zeros(4, 4, KDA_HEAD_DIM, KDA_HEAD_DIM),
            cu_seqlens=data["cu_seqlens"],
            initial_state_indices=torch.zeros(1, dtype=torch.int32),
            final_state_indices=torch.zeros(1, dtype=torch.int32),
            checkpoint_state_indices=torch.zeros(1, dtype=torch.int32),
            checkpoint_offsets=torch.zeros(1, dtype=torch.int32),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=torch.tensor([65], dtype=torch.int32),
            output=torch.zeros_like(data["q"]),
        )
        launch_seen.clear()
        kda_run(binding, lower_bound=-5.0)
        assert active_dev[0] == torch.device("cuda", 0)
        assert len(launch_seen) >= 5 and len(launch_seen) % 5 == 0
        assert all(dev == dev1 for _n, dev, _null in launch_seen)
        assert all(
            null == -1 for n, _d, null in launch_seen if n == "_k2_state_carry_kernel"
        )

        # 2) FI-10: Public binder exposes full chunked workspace extent when window_tiles=1.
        caps_w1 = Caps(
            device=dev1,
            max_tokens=128,
            max_seqs=1,
            max_state_slots=4,
            heads=1,
            head_dim=KDA_HEAD_DIM,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            checkpoint_export=False,
        )
        cfg_w1 = _tuning.KdaPrefillConfig(
            backend=_tuning.BACKEND,
            v_split=64,
            k_split=1,
            stages=2,
            window_tiles=1,
        )
        plan_w1 = sm89_triton.make_sm89_plan(caps_w1, invocation={}, override=cfg_w1)
        data_w1 = _make_problem(lengths=[128], heads=1, seed=56, total_rows=128)
        session.prepare((plan_w1.request(name="kda-w1", prepare_call=lambda st: PreparedCall(run=lambda: None)),))
        w1_nbytes = plan_w1.memory_requirements().scratch[0].nbytes
        scr_w1 = torch.empty(w1_nbytes, dtype=torch.uint8)
        bnd_w1 = kda_bind(
            plan_w1,
            scratch=scr_w1,
            q=data_w1["q"],
            k=data_w1["k"],
            v=data_w1["v"],
            raw_g=data_w1["raw_g"],
            raw_beta=data_w1["raw_beta"],
            A_log=data_w1["A_log"],
            dt_bias=data_w1["dt_bias"],
            recurrent_state=torch.zeros(4, 1, KDA_HEAD_DIM, KDA_HEAD_DIM),
            cu_seqlens=data_w1["cu_seqlens"],
            initial_state_indices=torch.zeros(1, dtype=torch.int32),
            final_state_indices=torch.zeros(1, dtype=torch.int32),
            checkpoint_state_indices=torch.zeros(1, dtype=torch.int32),
            checkpoint_offsets=torch.zeros(1, dtype=torch.int32),
            num_seqs=torch.tensor([1], dtype=torch.int32),
            num_tokens=torch.tensor([128], dtype=torch.int32),
            output=torch.zeros_like(data_w1["q"]),
        )
        native_w1 = _impl._materialize_layout(caps_w1, cfg_w1)
        native_ws_avail = native_w1.scratch_specs()[0].nbytes - native_w1.offsets["ws"]
        sched_w1 = mod.select_chunked_schedule(caps_w1, ws_avail_bytes=native_ws_avail)
        assert sched_w1.ws_required_bytes > native_ws_avail
        assert bnd_w1.ws.nbytes >= sched_w1.ws_required_bytes
        views_w1 = mod._bind_ws_views(bnd_w1.ws, sched_w1)
        assert views_w1.wu_buf.numel() > 0


# ---------------------------------------------------------------------------
# 3. Offline SM89 Triton Compilation & Zero-Spill Static Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("qk_l2norm", [True, False])
@pytest.mark.parametrize("max_seqs_one", [True, False])
@pytest.mark.parametrize("checkpoint_export", [False, True])
def test_sm89_chunked_triton_kernels_compile_offline_zero_spills(
    qk_l2norm: bool,
    max_seqs_one: bool,
    checkpoint_export: bool,
):
    mod = _load_chunked_module()
    target = GPUTarget("cuda", 89, 32)
    specs = mod.build_offline_compile_specs(
        qk_l2norm=qk_l2norm,
        max_seqs_one=max_seqs_one,
        checkpoint_export=checkpoint_export,
    )
    assert len(specs) >= 5
    for name, fn, signature, constexprs, num_warps, num_stages in specs:
        assert list(signature.keys()) == list(fn.arg_names)
        src = ASTSource(fn=fn, signature=signature, constexprs=constexprs)
        compiled = triton.compile(
            src,
            target=target,
            options={"num_warps": num_warps, "num_stages": num_stages},
        )
        assert compiled.metadata.shared <= 49152, f"{name} SMEM too high: {compiled.metadata.shared}"
        regs, stack_bytes, spill_bytes = _ptxas_stats(compiled.asm["ptx"])
        assert 0 < regs <= 255, f"{name} unexpected register count {regs}"
        assert stack_bytes == 0, f"{name} stack frame spill detected: {stack_bytes} bytes"
        assert spill_bytes == 0, f"{name} local spill detected: {spill_bytes} bytes"


def test_sm89_chunked_offline_mixed_dtypes_null_slot_zero_and_64bit_stride_abi(
    monkeypatch: pytest.MonkeyPatch,
):
    from triton.runtime import driver

    mod = _load_chunked_module()
    sm89_triton = importlib.import_module("b12x.sequence.kda_prefill._sm89_triton")
    target = GPUTarget("cuda", 89, 32)

    assert mod._warmup_arg("i32") == 3
    assert mod._warmup_arg("i64") == (1 << 32)

    for max_seqs_one in (False, True):
        specs = mod.build_offline_compile_specs(
            qk_l2norm=True,
            max_seqs_one=max_seqs_one,
            checkpoint_export=True,
            a_log_dtype="bfloat16",
            dt_bias_dtype="bfloat16",
            idx_dtype="int64",
            has_null_slot=False,
        )
        by_name = {s[0]: s for s in specs}
        for name, _fn, sig, cx, _nw, _ns in specs:
            # FI-08: cu_seqlens_ptr must stay *i32 even when state indices are int64.
            assert sig["cu_seqlens_ptr"] == "*i32", name
        assert by_name["_k2_state_carry_kernel"][2]["init_idx_ptr"] == "*i64"
        assert by_name["_k2_state_carry_kernel"][2]["final_idx_ptr"] == "*i64"
        assert by_name["_k2_ckpt_kernel"][2]["ckpt_idx_ptr"] == "*i64"
        assert by_name["_k2_state_carry_kernel"][3]["HAS_NULL_SLOT"] is False
        assert by_name["_k2_ckpt_kernel"][3]["HAS_NULL_SLOT"] is False

    class _StubDriver:
        def get_current_device(self):
            return 0

        def get_current_target(self):
            return target

        def get_active_torch_device(self):
            return torch.device("cpu")

        def get_current_stream(self, _device):
            return 0

    class _NoopDev:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

    prev_driver = driver._active
    driver.set_active(_StubDriver())
    monkeypatch.setattr(torch.cuda, "device", _NoopDev)
    try:
        query = _tuning.KdaPrefillQuery(
            heads=4,
            head_dim=128,
            max_tokens=128,
            max_seqs=2,
            max_state_slots=4,
            model_dtype="bfloat16",
            state_dtype="float32",
            qk_l2norm=True,
            checkpoint_export=True,
            null_state_index=None,
            a_log_dtype="bfloat16",
            dt_bias_dtype="bfloat16",
            state_indices_dtype="int64",
        ).to_dict()
        chunked_progs = mod.compile_sm89_chunked(query, {}, 0)
        serial_progs = sm89_triton.compile_sm89_prefill(query, {}, 0)
    finally:
        driver._active = prev_driver

    expected_specs = mod._kernel_signatures(
        qk_l2norm=True,
        max_seqs_one=False,
        checkpoint_export=True,
        a_log_dtype="bfloat16",
        dt_bias_dtype="bfloat16",
        idx_dtype="int64",
        has_null_slot=False,
    )
    for (name, _fn, sig, _cx, _nw, _ns), prog in zip(expected_specs, chunked_progs, strict=True):
        compiled_sig = prog.src.signature
        assert compiled_sig["cu_seqlens_ptr"] == "*i32", name
        for arg_name, sig_type in sig.items():
            if sig_type == "i64":
                assert compiled_sig[arg_name] == "i64", f"{name}.{arg_name}"
        _regs, stack_bytes, spill_bytes = _ptxas_stats(prog.asm["ptx"])
        assert stack_bytes == 0 and spill_bytes == 0, name

    serial_sig = serial_progs[0].src.signature
    assert serial_sig["state_stride_slot"] == "i64"
    assert serial_sig["final_idx_stride"] == "i64"
    _regs, s_stack, s_spill = _ptxas_stats(serial_progs[0].asm["ptx"])
    assert s_stack == 0 and s_spill == 0


def test_sm89_chunked_k1_wy_causality_and_null_slot_zero_cpu_interpret():
    import os
    import sys

    script = """
import inspect
import torch
from b12x.sequence.kda_prefill import _sm89_chunked as mod

BT, K, H, chunks = 64, 128, 1, 1
L = torch.zeros((chunks, H, BT, BT), dtype=torch.float32)
L[0, 0, 17, 16] = 1.0  # Future-block entry that previously leaked into row 1 (<16) without same16.
torch.manual_seed(7)
v0 = torch.randn((BT, H, K), dtype=torch.bfloat16)
v1 = v0.clone()
v1[16, 0, :] += 1.0
beta = torch.ones((BT, H), dtype=torch.bfloat16)
ktb = torch.zeros((chunks, H, BT, K), dtype=torch.bfloat16)
cu = torch.tensor([0, BT], dtype=torch.int32)
nt = torch.tensor([BT], dtype=torch.int32)
dummy = torch.zeros((1,), dtype=torch.int32)
wu0 = torch.zeros((2 * chunks, H, BT, K), dtype=torch.bfloat16)
wu1 = torch.zeros((2 * chunks, H, BT, K), dtype=torch.bfloat16)
for v, wu in ((v0, wu0), (v1, wu1)):
    mod._k1_wy_kernel[(chunks * H, 1, 1)](
        v, beta, L, ktb, wu, cu, nt, dummy, dummy, dummy,
        v.stride(0), v.stride(1), beta.stride(0), beta.stride(1), cu.stride(0),
        0, H, H, chunks, BT=BT, K=K, MAX_SEQS_ONE=True,
    )
u0 = wu0[chunks:].reshape(BT, K)
u1 = wu1[chunks:].reshape(BT, K)
assert torch.equal(u0[:16], u1[:16]), "token 16 perturbed earlier tokens 0..15"
assert not torch.equal(u0[16:], u1[16:])

# Verify FI-08 (int32 cu_seqlens + int64 state indices) + FI-09 (HAS_NULL_SLOT=False preserves slot 0).
max_chunks = 2
wu_sc = torch.zeros((2 * max_chunks, 1, BT, K), dtype=torch.bfloat16)
wu_sc[max_chunks, 0, 0, :] = 0.25
wu_sc[max_chunks + 1, 0, 0, :] = 0.25
kd_sc = torch.zeros((2 * max_chunks, 1, BT, K), dtype=torch.bfloat16)
kd_sc[max_chunks, 0, 0, :] = 0.5
kd_sc[max_chunks + 1, 0, 0, :] = 0.5
lamc_sc = torch.ones((max_chunks, 1, K), dtype=torch.float32)
sch_sc = torch.zeros((max_chunks, 1, K, K), dtype=torch.bfloat16)
state_sc = torch.zeros((2, 1, K, K), dtype=torch.float32)
state_sc[0].fill_(0.75)  # Nonzero valid slot 0 must not be zeroed or skipped!
cu_sc = torch.tensor([0, 4, 8], dtype=torch.int32)
init_i64 = torch.tensor([0, 1], dtype=torch.int64)
final_i64 = torch.tensor([0, 1], dtype=torch.int64)
nseq_sc = torch.tensor([2], dtype=torch.int32)
ntok_sc = torch.tensor([8], dtype=torch.int32)
seq_ch_off = torch.tensor([0, 1, 2], dtype=torch.int32)
mod._k2_state_carry_kernel[(4, 2, 1)](
    wu_sc, kd_sc, lamc_sc, sch_sc, state_sc,
    cu_sc, init_i64, final_i64, nseq_sc, ntok_sc, seq_ch_off,
    state_sc.stride(0), state_sc.stride(1), init_i64.stride(0), final_i64.stride(0), cu_sc.stride(0),
    -1, 0, 1, 1, max_chunks, BT=BT, K=K, BV=32, MAX_SEQS_ONE=False, HAS_NULL_SLOT=False,
)
assert float(sch_sc[0, 0].float().mean().item()) == 0.75
assert float(state_sc[0, 0].mean().item()) > 0.75
assert float(state_sc[1, 0].mean().item()) > 0.0

# Verify strict causal FP32 diagonal math in _k1_gram_kernel against independent reference
# across monotone cumulative decay, perturbed future rows (-500.0), saturated decay, and partial tiles.
assert "off16[:, None] == 7" not in inspect.getsource(mod._k1_gram_kernel.fn)
def _indep_causal_diag_ref(q_in, k_in, beta_in, gc_in, valid_len, scale=0.08838835, eps=1e-6):
    l_ref = torch.zeros((16, 16), dtype=torch.float32)
    aqk_ref = torch.zeros((16, 16), dtype=torch.float32)
    qi = q_in[:16, 0].float()
    ki = k_in[:16, 0].float()
    qi = qi * torch.rsqrt((qi * qi).sum(dim=-1, keepdim=True) + eps)
    ki = ki * torch.rsqrt((ki * ki).sum(dim=-1, keepdim=True) + eps)
    bi = torch.sigmoid(beta_in[:16, 0].float())
    gi = gc_in[0, 0, :16]
    for i in range(valid_len):
        for j in range(i + 1):
            decay = torch.exp2(torch.minimum(gi[i] - gi[j], torch.tensor(0.0)))
            if i > j:
                l_ref[i, j] = (ki[i] * ki[j] * decay).sum() * bi[i]
            aqk_ref[i, j] = (qi[i] * ki[j] * decay).sum() * scale
    return l_ref, aqk_ref.to(torch.bfloat16)

q_g = torch.randn((BT, 1, K), dtype=torch.bfloat16)
k_g = torch.randn((BT, 1, K), dtype=torch.bfloat16)
beta_g = torch.randn((BT, 1), dtype=torch.bfloat16)
gc0 = -0.1 * torch.arange(BT, dtype=torch.float32)[None, None, :, None].expand(1, 1, BT, K).contiguous()
gc_mono = gc0.clone()
gc_mono[0, 0, 7:, :] -= 500.0  # monotone cumulative drop at token 7 preserved for all future tokens
gc_nonmono = gc0.clone()
gc_nonmono[0, 0, 7, :] = -500.0  # point drop that clamps gi - gj_row at 0 on later rows

def _run_gram(gc_t, valid_len):
    qkd_t = torch.zeros((2, 1, BT, K), dtype=torch.bfloat16)
    ktb_t = torch.zeros((1, 1, BT, K), dtype=torch.bfloat16)
    aqk_t = torch.zeros((1, 1, BT, BT), dtype=torch.bfloat16)
    l_t = torch.zeros((1, 1, BT, BT), dtype=torch.float32)
    cu_g = torch.tensor([0, valid_len], dtype=torch.int32)
    nt_g = torch.tensor([valid_len], dtype=torch.int32)
    mod._k1_gram_kernel[(1, 1, 1)](
        q_g, k_g, beta_g, gc_t, qkd_t, ktb_t, aqk_t, l_t, cu_g, nt_g, dummy, dummy, dummy,
        q_g.stride(0), q_g.stride(1), k_g.stride(0), k_g.stride(1), beta_g.stride(0), beta_g.stride(1), cu_g.stride(0),
        0, 1, 1, 1, 0.08838835, 1e-6, BT=BT, K=K, QK_L2NORM=True, MAX_SEQS_ONE=True,
    )
    return l_t[0, 0, :16, :16], aqk_t[0, 0, :16, :16]

l0, aqk0 = _run_gram(gc0, 16)
l_mono, aqk_mono = _run_gram(gc_mono, 16)
l_nonmono, aqk_nonmono = _run_gram(gc_nonmono, 16)
l_part, aqk_part = _run_gram(gc0, 11)

for l_act, aqk_act, gc_case, vlen in (
    (l0, aqk0, gc0, 16),
    (l_mono, aqk_mono, gc_mono, 16),
    (l_nonmono, aqk_nonmono, gc_nonmono, 16),
    (l_part, aqk_part, gc0, 11),
):
    assert torch.isfinite(l_act).all() and torch.isfinite(aqk_act).all()
    l_ref, aqk_ref = _indep_causal_diag_ref(q_g, k_g, beta_g, gc_case, vlen)
    assert torch.allclose(l_act, l_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(aqk_act.float(), aqk_ref.float(), atol=5e-3, rtol=1e-2)

# Perturbing future rows 7.. must leave rows 0..6 bit-identical and zero saturated cross-block (7:, :7).
assert torch.equal(l0[:7, :7], l_mono[:7, :7]) and torch.equal(aqk0[:7, :7], aqk_mono[:7, :7])
assert torch.equal(l_mono[7:16, :7], torch.zeros((9, 7), dtype=torch.float32))
assert torch.equal(aqk_mono[7:16, :7], torch.zeros((9, 7), dtype=torch.bfloat16))
assert torch.equal(l0[:7, :7], l_nonmono[:7, :7]) and torch.equal(aqk0[:7, :7], aqk_nonmono[:7, :7])
assert torch.equal(l_part[11:, :], torch.zeros((5, 16), dtype=torch.float32))
assert torch.equal(aqk_part[11:, :], torch.zeros((5, 16), dtype=torch.bfloat16))

# Full gate+gram pipeline on saturated positive raw_g (+500.0) with strong decay lower_bound (-120.0) & partial tile 11.
raw_g_sat = torch.full((BT, 1, K), 500.0, dtype=torch.bfloat16)
a_sat = torch.zeros((1,), dtype=torch.float32)
dt_sat = torch.zeros((1, K), dtype=torch.float32)
gc_sat = torch.zeros((1, 1, BT, K), dtype=torch.float32)
lamc_sat = torch.zeros((1, 1, K), dtype=torch.float32)
cu_p11 = torch.tensor([0, 11], dtype=torch.int32)
nt_p11 = torch.tensor([11], dtype=torch.int32)
mod._k1_gate_kernel[(1, 1, 1)](
    raw_g_sat, a_sat, dt_sat, gc_sat, lamc_sat, cu_p11, nt_p11, dummy, dummy, dummy,
    raw_g_sat.stride(0), raw_g_sat.stride(1), a_sat.stride(0), dt_sat.stride(0), cu_p11.stride(0),
    0, 1, 1, 1, -120.0, BT=BT, K=K, BK=K, MAX_SEQS_ONE=True,
)
l_sat, aqk_sat = _run_gram(gc_sat, 11)
l_sat_ref, aqk_sat_ref = _indep_causal_diag_ref(q_g, k_g, beta_g, gc_sat, 11)
assert torch.allclose(l_sat, l_sat_ref, atol=1e-5, rtol=1e-5)
assert torch.allclose(aqk_sat.float(), aqk_sat_ref.float(), atol=5e-3, rtol=1e-2)
"""
    env = dict(os.environ, TRITON_INTERPRET="1")
    proc = subprocess.run([sys.executable, "-c", script], env=env, check=True, capture_output=True, text=True)
    assert proc.returncode == 0


def test_sm89_chunked_mirror_r11_and_noncontiguous_backing_r13():
    """Offline R11 + R13 checks: mirror uses exact causal FP32 diagonal math and backing transfer keeps strides."""
    # 1) R13: transferring backing buffers preserves non-dense strides and canary padding.
    prob_nc = _make_problem(lengths=[11, 21], heads=4, seed=77, total_rows=40, noncontiguous=True)
    moved = _move_problem_to_device(prob_nc, torch.device("cpu"))
    assert moved["q"].stride() == (3 * 4 * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert moved["k"].stride() == (3 * 4 * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert moved["raw_g"].stride() == (2 * 4 * KDA_HEAD_DIM, KDA_HEAD_DIM, 1)
    assert moved["raw_beta"].stride() == (2 * 4, 2)
    assert torch.equal(moved["qkv_backing"][:, 8:], torch.full_like(moved["qkv_backing"][:, 8:], 3.25))
    assert torch.equal(moved["raw_g_backing"][:, 4:], torch.full_like(moved["raw_g_backing"][:, 4:], -7.5))
    assert torch.equal(moved["raw_beta_backing"][:, 1::2], torch.full_like(moved["raw_beta_backing"][:, 1::2], 9.5))

    # 2) R11: saturated raw_g (+500.0 -> sigmoid=1.0, strong decay -5.0*LOG2E per step)
    # and perturbed future rows leave [:7] bit-identical.
    prob_sat = _make_problem(lengths=[64], heads=2, seed=88, total_rows=64)
    prob_sat["raw_g"].fill_(500.0)
    z = torch.zeros(1, dtype=torch.int32)
    pool0 = torch.randn(2, 2, KDA_HEAD_DIM, KDA_HEAD_DIM) * 0.1
    pool1 = pool0.clone()
    out0 = _chunked_sm89_cpu_mirror(
        prob_sat["q"], prob_sat["k"], prob_sat["v"], prob_sat["raw_g"], prob_sat["raw_beta"],
        prob_sat["A_log"], prob_sat["dt_bias"], pool0, prob_sat["cu_seqlens"],
        z, z, z, z, 1, 64, lower_bound=-5.0, null_state_index=-1,
    )
    g_pert = prob_sat["raw_g"].clone()
    g_pert[7:] = -500.0
    out1 = _chunked_sm89_cpu_mirror(
        prob_sat["q"], prob_sat["k"], prob_sat["v"], g_pert, prob_sat["raw_beta"],
        prob_sat["A_log"], prob_sat["dt_bias"], pool1, prob_sat["cu_seqlens"],
        z, z, z, z, 1, 64, lower_bound=-5.0, null_state_index=-1,
    )
    assert torch.isfinite(out0).all() and torch.isfinite(out1).all()
    assert torch.equal(out0[:7], out1[:7])
    ref_sat = prefill_kda(
        prob_sat["q"], prob_sat["k"], prob_sat["v"], prob_sat["raw_g"], prob_sat["raw_beta"],
        prob_sat["A_log"], prob_sat["dt_bias"], pool0.clone(), prob_sat["cu_seqlens"],
        z, z, z, z, 1, 64, lower_bound=-5.0, null_state_index=-1,
    )
    assert _rrmse(ref_sat, out0) < 1e-2


# ---------------------------------------------------------------------------
# 4. Phase 3A GPU Parity, Replay & CUDA Graph Tests (Skipped without SM89)
# ---------------------------------------------------------------------------

_IS_SM89 = torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


@pytest.mark.skipif(not _IS_SM89, reason="SM89 GPU execution happens in Phase 3A")
@pytest.mark.parametrize(
    ("lengths", "heads", "qk_l2norm", "gate_profile", "key_profile", "noncontiguous"),
    [
        ([2048], 12, True, "normal", "random", False),
        ([2048], 12, True, "normal", "random", True),
        ([4096], 12, True, "normal", "random", False),
        ([4096], 64, True, "normal", "random", False),
        ([0, 17, 32, 65, 513], 12, True, "normal", "random", True),
        ([17, 65, 513], 8, False, "normal", "random", False),
        ([512], 12, True, "saturated", "random", False),
        ([8192], 1, True, "long_memory", "random", False),
        ([4096], 1, True, "slow_collinear", "collinear", False),
    ],
)
def test_sm89_chunked_gpu_parity_and_safety(
    lengths: list[int],
    heads: int,
    qk_l2norm: bool,
    gate_profile: str,
    key_profile: str,
    noncontiguous: bool,
):
    device = torch.device("cuda", 0)
    data = _make_problem(
        lengths=lengths,
        heads=heads,
        seed=101,
        total_rows=sum(lengths) + 17,
        qk_l2norm=qk_l2norm,
        gate_profile=gate_profile,
        key_profile=key_profile,
        noncontiguous=noncontiguous,
    )
    num_seqs = len(lengths)
    null_slot = 2
    pool_size = 2 * num_seqs + 4
    init_idx = torch.tensor(
        [null_slot if i == 0 else 3 + i for i in range(num_seqs)], dtype=torch.int32
    )
    final_idx = torch.tensor(
        [4 + num_seqs + i if i != 1 else null_slot for i in range(num_seqs)], dtype=torch.int32
    )
    pool_cpu = torch.randn(pool_size, heads, KDA_HEAD_DIM, KDA_HEAD_DIM) * 0.15
    pool_cpu[null_slot] = 0.0
    pool_gpu = pool_cpu.to(device)
    dummy_ckpt = torch.full((num_seqs,), null_slot, dtype=torch.int32)
    dummy_off = torch.zeros((num_seqs,), dtype=torch.int32)

    ref_out = prefill_kda(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_cpu,
        data["cu_seqlens"],
        init_idx,
        final_idx,
        dummy_ckpt,
        dummy_off,
        num_seqs,
        data["live_tokens"],
        lower_bound=-5.0,
        qk_l2norm=qk_l2norm,
        null_state_index=null_slot,
    )

    from b12x.preparation import PreparationSession, PreparedCall

    caps = Caps(
        device=device,
        max_tokens=data["q"].shape[0],
        max_seqs=num_seqs,
        max_state_slots=pool_size,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=qk_l2norm,
        checkpoint_export=False,
        null_state_index=null_slot,
    )
    plan = kda_plan(caps)
    gpu_data = _move_problem_to_device(data, device)
    q_gpu = gpu_data["q"]
    k_gpu = gpu_data["k"]
    v_gpu = gpu_data["v"]
    g_gpu = gpu_data["raw_g"]
    beta_gpu = gpu_data["raw_beta"]
    a_log_gpu = gpu_data["A_log"]
    dt_bias_gpu = gpu_data["dt_bias"]
    cu_gpu = gpu_data["cu_seqlens"]
    if noncontiguous:
        qkv_pad_before = gpu_data["qkv_backing"][:, 2 * heads :].clone()
        g_pad_before = gpu_data["raw_g_backing"][:, heads:].clone()
        beta_pad_before = gpu_data["raw_beta_backing"][:, 1::2].clone()
    init_gpu = init_idx.to(device)
    final_gpu = final_idx.to(device)
    ckpt_gpu = dummy_ckpt.to(device)
    off_gpu = dummy_off.to(device)
    out_gpu = torch.full((data["q"].shape[0], heads, KDA_HEAD_DIM), 7.0, dtype=torch.bfloat16, device=device)
    num_seqs_gpu = torch.tensor([num_seqs], dtype=torch.int32, device=device)
    num_toks_gpu = torch.tensor([data["live_tokens"]], dtype=torch.int32, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        def _make_call(state):
            scr = torch.empty(state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device)
            b = state.bind(
                _plan=plan,
                scratch=scr,
                q=q_gpu,
                k=k_gpu,
                v=v_gpu,
                raw_g=g_gpu,
                raw_beta=beta_gpu,
                A_log=a_log_gpu,
                dt_bias=dt_bias_gpu,
                recurrent_state=pool_gpu,
                cu_seqlens=cu_gpu,
                initial_state_indices=init_gpu,
                final_state_indices=final_gpu,
                checkpoint_state_indices=ckpt_gpu,
                checkpoint_offsets=off_gpu,
                num_seqs=num_seqs_gpu,
                num_tokens=num_toks_gpu,
                output=out_gpu,
            )
            return PreparedCall(
                run=lambda: state.run(b, lower_bound=-5.0),
                restore=lambda: pool_gpu.copy_(pool_cpu.to(device)),
                owners=(scr,),
            )

        session.prepare((plan.request(name="kda-parity", prepare_call=_make_call),))
        scratch = torch.empty(
            plan.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        binding = kda_bind(
            plan,
            scratch=scratch,
            q=q_gpu,
            k=k_gpu,
            v=v_gpu,
            raw_g=g_gpu,
            raw_beta=beta_gpu,
            A_log=a_log_gpu,
            dt_bias=dt_bias_gpu,
            recurrent_state=pool_gpu,
            cu_seqlens=cu_gpu,
            initial_state_indices=init_gpu,
            final_state_indices=final_gpu,
            checkpoint_state_indices=ckpt_gpu,
            checkpoint_offsets=off_gpu,
            num_seqs=num_seqs_gpu,
            num_tokens=num_toks_gpu,
            output=out_gpu,
        )
        kda_run(binding, lower_bound=-5.0)
        torch.cuda.synchronize()

    live = data["live_tokens"]
    assert torch.isfinite(out_gpu[:live]).all()
    assert torch.equal(out_gpu[live:], torch.full_like(out_gpu[live:], 7.0))
    if noncontiguous:
        assert torch.equal(gpu_data["qkv_backing"][:, 2 * heads :], qkv_pad_before)
        assert torch.equal(gpu_data["raw_g_backing"][:, heads:], g_pad_before)
        assert torch.equal(gpu_data["raw_beta_backing"][:, 1::2], beta_pad_before)
    if key_profile != "collinear":
        assert _rrmse(ref_out[:live], out_gpu[:live].cpu()) < 1e-2
        for seq_idx in range(num_seqs):
            slot = int(final_idx[seq_idx].item())
            if slot == null_slot:
                assert torch.equal(pool_gpu[slot].cpu(), pool_cpu[slot])
            else:
                assert _rrmse(pool_cpu[slot], pool_gpu[slot].cpu()) < 5e-3
    else:
        assert torch.isfinite(pool_gpu[int(final_idx[0].item())]).all()


@pytest.mark.skipif(not _IS_SM89, reason="SM89 GPU execution happens in Phase 3A")
def test_sm89_chunked_gpu_checkpoints_and_cuda_graph_replay():
    device = torch.device("cuda", 0)
    heads = 12
    lengths = [40, 1, 100, 128]
    data = _make_problem(lengths=lengths, heads=heads, seed=202, total_rows=512)
    num_seqs = len(lengths)
    pool_size = 16
    init_idx = torch.tensor([1, 0, 2, 3], dtype=torch.int32, device=device)
    final_idx = torch.tensor([4, 5, 6, 7], dtype=torch.int32, device=device)
    ckpt_idx = torch.tensor([8, 0, 9, 10], dtype=torch.int32, device=device)
    ckpt_off = torch.tensor([16, 0, 96, 128], dtype=torch.int32, device=device)
    pool_init = torch.randn(pool_size, heads, KDA_HEAD_DIM, KDA_HEAD_DIM, device=device) * 0.2
    pool_init[0] = 0.0

    pool_ckpt = pool_init.clone()
    pool_plain = pool_init.clone()
    pool_ref = pool_init.cpu().clone()

    ref_out = prefill_kda(
        data["q"],
        data["k"],
        data["v"],
        data["raw_g"],
        data["raw_beta"],
        data["A_log"],
        data["dt_bias"],
        pool_ref,
        data["cu_seqlens"],
        init_idx.cpu(),
        final_idx.cpu(),
        ckpt_idx.cpu(),
        ckpt_off.cpu(),
        num_seqs,
        data["live_tokens"],
        lower_bound=-5.0,
    )

    from b12x.preparation import PreparationSession, PreparedCall

    def _run_case(checkpoint_export: bool, pool_target: torch.Tensor) -> torch.Tensor:
        caps = Caps(
            device=device,
            max_tokens=512,
            max_seqs=4,
            max_state_slots=pool_size,
            heads=heads,
            head_dim=KDA_HEAD_DIM,
            model_dtype=torch.bfloat16,
            state_dtype=torch.float32,
            qk_l2norm=True,
            checkpoint_export=checkpoint_export,
        )
        pl = kda_plan(caps)
        q_gpu = data["q"].to(device)
        k_gpu = data["k"].to(device)
        v_gpu = data["v"].to(device)
        g_gpu = data["raw_g"].to(device)
        beta_gpu = data["raw_beta"].to(device)
        a_log_gpu = data["A_log"].to(device)
        dt_bias_gpu = data["dt_bias"].to(device)
        cu_gpu = data["cu_seqlens"].to(device)
        out = torch.zeros((512, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
        nseq = torch.tensor([num_seqs], dtype=torch.int32, device=device)
        ntok = torch.tensor([data["live_tokens"]], dtype=torch.int32, device=device)
        with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
            def _make_call(state):
                scr = torch.empty(
                    state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device
                )
                b = state.bind(
                    _plan=pl,
                    scratch=scr,
                    q=q_gpu,
                    k=k_gpu,
                    v=v_gpu,
                    raw_g=g_gpu,
                    raw_beta=beta_gpu,
                    A_log=a_log_gpu,
                    dt_bias=dt_bias_gpu,
                    recurrent_state=pool_target,
                    cu_seqlens=cu_gpu,
                    initial_state_indices=init_idx,
                    final_state_indices=final_idx,
                    checkpoint_state_indices=ckpt_idx,
                    checkpoint_offsets=ckpt_off,
                    num_seqs=nseq,
                    num_tokens=ntok,
                    output=out,
                )
                return PreparedCall(
                    run=lambda: state.run(b, lower_bound=-5.0),
                    restore=lambda: pool_target.copy_(pool_init),
                    owners=(scr,),
                )

            session.prepare((pl.request(name="kda-ckpt", prepare_call=_make_call),))
            scr = torch.empty(
                pl.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
            )
            bnd = kda_bind(
                pl,
                scratch=scr,
                q=q_gpu,
                k=k_gpu,
                v=v_gpu,
                raw_g=g_gpu,
                raw_beta=beta_gpu,
                A_log=a_log_gpu,
                dt_bias=dt_bias_gpu,
                recurrent_state=pool_target,
                cu_seqlens=cu_gpu,
                initial_state_indices=init_idx,
                final_state_indices=final_idx,
                checkpoint_state_indices=ckpt_idx,
                checkpoint_offsets=ckpt_off,
                num_seqs=nseq,
                num_tokens=ntok,
                output=out,
            )
            # Verify CUDA graph capture + replay cleanly preserves outputs & checkpoints.
            kda_run(bnd, lower_bound=-5.0)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                kda_run(bnd, lower_bound=-5.0)
            pool_target.copy_(pool_init)
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
        return out

    out_ckpt = _run_case(True, pool_ckpt)
    out_plain = _run_case(False, pool_plain)

    live = data["live_tokens"]
    assert torch.equal(out_ckpt[:live], out_plain[:live])
    for slot in final_idx.tolist():
        assert torch.equal(pool_ckpt[slot], pool_plain[slot])
        assert _rrmse(pool_ref[slot], pool_ckpt[slot].cpu()) < 5e-3
    assert _rrmse(ref_out[:live], out_ckpt[:live].cpu()) < 1e-2
    for cslot in (8, 9, 10):
        assert _rrmse(pool_ref[cslot], pool_ckpt[cslot].cpu()) < 5e-3


@pytest.mark.skipif(not _IS_SM89, reason="SM89 GPU execution happens in Phase 3A")
def test_sm89_chunked_gpu_dynamic_replay_int64_bf16_params_and_decode_preserved():
    device = torch.device("cuda", 0)
    heads = 12
    max_tokens = 2048
    max_seqs = 4

    # 1) Decode / short T=16 remains exact serial FP32 with zero chunked workspace overhead.
    dec = _make_problem(lengths=[1, 3, 2], heads=heads, seed=303, total_rows=16)
    dec_pool_ref = torch.randn(8, heads, KDA_HEAD_DIM, KDA_HEAD_DIM) * 0.2
    dec_pool_ref[0] = 0.0
    dec_pool_gpu = dec_pool_ref.to(device)
    dec_init = torch.tensor([1, 0, 2], dtype=torch.int32)
    dec_final = torch.tensor([3, 4, 5], dtype=torch.int32)
    dec_dummy = torch.zeros(3, dtype=torch.int32)
    dec_ref_out = prefill_kda(
        dec["q"],
        dec["k"],
        dec["v"],
        dec["raw_g"],
        dec["raw_beta"],
        dec["A_log"],
        dec["dt_bias"],
        dec_pool_ref,
        dec["cu_seqlens"],
        dec_init,
        dec_final,
        dec_dummy,
        dec_dummy,
        3,
        dec["live_tokens"],
        lower_bound=-5.0,
    )
    dec_caps = Caps(
        device=device,
        max_tokens=16,
        max_seqs=4,
        max_state_slots=8,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    dec_plan = kda_plan(dec_caps)
    dec_q = dec["q"].to(device)
    dec_k = dec["k"].to(device)
    dec_v = dec["v"].to(device)
    dec_g = dec["raw_g"].to(device)
    dec_beta = dec["raw_beta"].to(device)
    dec_alog = dec["A_log"].to(device)
    dec_dt = dec["dt_bias"].to(device)
    dec_cu = torch.tensor([0, 1, 4, 6, 6], dtype=torch.int32, device=device)
    dec_init_gpu = torch.tensor([1, 0, 2, 0], dtype=torch.int32, device=device)
    dec_final_gpu = torch.tensor([3, 4, 5, 0], dtype=torch.int32, device=device)
    dec_ckpt_gpu = torch.zeros(4, dtype=torch.int32, device=device)
    dec_off_gpu = torch.zeros(4, dtype=torch.int32, device=device)
    dec_nseq = torch.tensor([3], dtype=torch.int32, device=device)
    dec_ntok = torch.tensor([dec["live_tokens"]], dtype=torch.int32, device=device)
    dec_out = torch.zeros((16, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        def _dec_call(state):
            scr = torch.empty(state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device)
            b = state.bind(
                _plan=dec_plan,
                scratch=scr,
                q=dec_q,
                k=dec_k,
                v=dec_v,
                raw_g=dec_g,
                raw_beta=dec_beta,
                A_log=dec_alog,
                dt_bias=dec_dt,
                recurrent_state=dec_pool_gpu,
                cu_seqlens=dec_cu,
                initial_state_indices=dec_init_gpu,
                final_state_indices=dec_final_gpu,
                checkpoint_state_indices=dec_ckpt_gpu,
                checkpoint_offsets=dec_off_gpu,
                num_seqs=dec_nseq,
                num_tokens=dec_ntok,
                output=dec_out,
            )
            return PreparedCall(
                run=lambda: state.run(b, lower_bound=-5.0),
                restore=lambda: dec_pool_gpu.copy_(dec_pool_ref.to(device)),
                owners=(scr,),
            )

        session.prepare((dec_plan.request(name="kda-dec", prepare_call=_dec_call),))
        dec_scr = torch.empty(
            dec_plan.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        dec_bnd = kda_bind(
            dec_plan,
            scratch=dec_scr,
            q=dec_q,
            k=dec_k,
            v=dec_v,
            raw_g=dec_g,
            raw_beta=dec_beta,
            A_log=dec_alog,
            dt_bias=dec_dt,
            recurrent_state=dec_pool_gpu,
            cu_seqlens=dec_cu,
            initial_state_indices=dec_init_gpu,
            final_state_indices=dec_final_gpu,
            checkpoint_state_indices=dec_ckpt_gpu,
            checkpoint_offsets=dec_off_gpu,
            num_seqs=dec_nseq,
            num_tokens=dec_ntok,
            output=dec_out,
        )
        kda_run(dec_bnd, lower_bound=-5.0)
        torch.cuda.synchronize()
    assert _rrmse(dec_ref_out[:6], dec_out[:6].cpu()) < 1e-3

    # 2) Dynamic CUDA graph shrink replay + contiguous bfloat16 A_log/dt_bias + int32 cu_seqlens + strided int64 indices.
    a_log_bf16 = (torch.randn(heads, device=device) * 0.2).to(torch.bfloat16)
    dt_bias_bf16 = (torch.randn(heads, KDA_HEAD_DIM, device=device) * 0.2).to(torch.bfloat16)
    pool_size = 16
    pool_base = torch.randn(pool_size, heads, KDA_HEAD_DIM, KDA_HEAD_DIM, device=device) * 0.15
    pool_base[0] = 0.0
    pool_gpu = pool_base.clone()

    q_buf = torch.empty((max_tokens, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
    k_buf = torch.empty_like(q_buf)
    v_buf = torch.empty_like(q_buf)
    g_buf = torch.empty_like(q_buf)
    beta_buf = torch.empty((max_tokens, heads), dtype=torch.bfloat16, device=device)
    out_buf = torch.empty_like(q_buf)
    cu_buf = torch.zeros((max_seqs + 1,), dtype=torch.int32, device=device)
    init_buf = torch.zeros((max_seqs,), dtype=torch.int64, device=device)
    final_storage = torch.zeros((2 * max_seqs,), dtype=torch.int64, device=device)
    final_buf = final_storage[::2]
    ckpt_buf = torch.zeros((max_seqs,), dtype=torch.int64, device=device)
    off_buf = torch.zeros((max_seqs,), dtype=torch.int32, device=device)
    nseq_buf = torch.tensor([2], dtype=torch.int32, device=device)
    ntok_buf = torch.tensor([600], dtype=torch.int32, device=device)

    caps = Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=pool_size,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
    )
    pl = kda_plan(
        caps,
        invocation={
            "a_log_dtype": "bfloat16",
            "dt_bias_dtype": "bfloat16",
            "state_indices_dtype": "int64",
        },
    )
    prob1 = _make_problem(lengths=[200, 400], heads=heads, seed=401, total_rows=max_tokens)
    q_buf.copy_(prob1["q"].to(device))
    k_buf.copy_(prob1["k"].to(device))
    v_buf.copy_(prob1["v"].to(device))
    g_buf.copy_(prob1["raw_g"].to(device))
    beta_buf.copy_(prob1["raw_beta"].to(device))
    cu_buf[:3].copy_(prob1["cu_seqlens"].to(device=device, dtype=torch.int32))
    init_buf[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    final_buf[:2].copy_(torch.tensor([4, 5], dtype=torch.int64, device=device))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        def _dyn_call(state):
            scr = torch.empty(state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device)
            b = state.bind(
                _plan=pl,
                scratch=scr,
                q=q_buf,
                k=k_buf,
                v=v_buf,
                raw_g=g_buf,
                raw_beta=beta_buf,
                A_log=a_log_bf16,
                dt_bias=dt_bias_bf16,
                recurrent_state=pool_gpu,
                cu_seqlens=cu_buf,
                initial_state_indices=init_buf,
                final_state_indices=final_buf,
                checkpoint_state_indices=ckpt_buf,
                checkpoint_offsets=off_buf,
                num_seqs=nseq_buf,
                num_tokens=ntok_buf,
                output=out_buf,
            )
            return PreparedCall(
                run=lambda: state.run(b, lower_bound=-5.0),
                restore=lambda: pool_gpu.copy_(pool_base),
                owners=(scr,),
            )

        session.prepare((pl.request(name="kda-dyn", prepare_call=_dyn_call),))
        scr = torch.empty(
            pl.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        bnd = kda_bind(
            pl,
            scratch=scr,
            q=q_buf,
            k=k_buf,
            v=v_buf,
            raw_g=g_buf,
            raw_beta=beta_buf,
            A_log=a_log_bf16,
            dt_bias=dt_bias_bf16,
            recurrent_state=pool_gpu,
            cu_seqlens=cu_buf,
            initial_state_indices=init_buf,
            final_state_indices=final_buf,
            checkpoint_state_indices=ckpt_buf,
            checkpoint_offsets=off_buf,
            num_seqs=nseq_buf,
            num_tokens=ntok_buf,
            output=out_buf,
        )
        kda_run(bnd, lower_bound=-5.0)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            kda_run(bnd, lower_bound=-5.0)

        # Replay with dynamically shrunk batch (1 sequence, 130 tokens < initial 600).
        prob2 = _make_problem(lengths=[130], heads=heads, seed=402, total_rows=max_tokens)
        q_buf.copy_(prob2["q"].to(device))
        k_buf.copy_(prob2["k"].to(device))
        v_buf.copy_(prob2["v"].to(device))
        g_buf.copy_(prob2["raw_g"].to(device))
        beta_buf.copy_(prob2["raw_beta"].to(device))
        cu_buf.zero_()
        cu_buf[:2].copy_(prob2["cu_seqlens"].to(device=device, dtype=torch.int32))
        init_buf.zero_()
        init_buf[0] = 3
        final_buf.zero_()
        final_buf[0] = 6
        nseq_buf.fill_(1)
        ntok_buf.fill_(130)
        pool_gpu.copy_(pool_base)
        out_buf.fill_(3.0)
        graph.replay()
        torch.cuda.synchronize()

    pool_cpu = pool_base.cpu().clone()
    ref_out = prefill_kda(
        prob2["q"],
        prob2["k"],
        prob2["v"],
        prob2["raw_g"],
        prob2["raw_beta"],
        a_log_bf16.cpu(),
        dt_bias_bf16.cpu(),
        pool_cpu,
        prob2["cu_seqlens"],
        torch.tensor([3], dtype=torch.int64),
        torch.tensor([6], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int64),
        torch.tensor([0], dtype=torch.int32),
        1,
        130,
        lower_bound=-5.0,
    )
    assert _rrmse(ref_out[:130], out_buf[:130].cpu()) < 1e-2
    assert _rrmse(pool_cpu[6], pool_gpu[6].cpu()) < 5e-3
    assert torch.equal(out_buf[130:], torch.full_like(out_buf[130:], 3.0))


@pytest.mark.skipif(not _IS_SM89, reason="SM89 GPU execution happens in Phase 3A")
def test_sm89_chunked_gpu_causality_null_slot_zero_window1_and_short_on_large_plan():
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", 0)
    heads = 12
    # 1) Causality: perturbing token 16 must leave tokens 0..15 bit-identical.
    #    Null slot semantics: null_state_index=None must preserve & write nonzero slot 0.
    prob = _make_problem(lengths=[65], heads=heads, seed=501, total_rows=2048)
    pool_init = torch.randn(4, heads, KDA_HEAD_DIM, KDA_HEAD_DIM, device=device) * 0.2
    pool_a = pool_init.clone()
    pool_b = pool_init.clone()
    caps = Caps(
        device=device,
        max_tokens=2048,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
        null_state_index=None,
    )
    pl = kda_plan(caps)
    q_gpu = prob["q"].to(device)
    k_gpu = prob["k"].to(device)
    v_gpu = prob["v"].to(device)
    g_gpu = prob["raw_g"].to(device)
    b_gpu = prob["raw_beta"].to(device)
    a_gpu = prob["A_log"].to(device)
    dt_gpu = prob["dt_bias"].to(device)
    cu_gpu = prob["cu_seqlens"].to(device)
    zero_i = torch.zeros(1, dtype=torch.int32, device=device)
    nseq = torch.tensor([1], dtype=torch.int32, device=device)
    ntok = torch.tensor([65], dtype=torch.int32, device=device)
    out_a = torch.zeros_like(q_gpu)
    out_b = torch.zeros_like(q_gpu)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        def _prep_large(state):
            scr = torch.empty(state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=device)
            bnd = state.bind(
                _plan=pl,
                scratch=scr,
                q=q_gpu,
                k=k_gpu,
                v=v_gpu,
                raw_g=g_gpu,
                raw_beta=b_gpu,
                A_log=a_gpu,
                dt_bias=dt_gpu,
                recurrent_state=pool_a,
                cu_seqlens=cu_gpu,
                initial_state_indices=zero_i,
                final_state_indices=zero_i,
                checkpoint_state_indices=zero_i,
                checkpoint_offsets=zero_i,
                num_seqs=nseq,
                num_tokens=ntok,
                output=out_a,
            )
            return PreparedCall(
                run=lambda: state.run(bnd, lower_bound=-5.0),
                restore=lambda: pool_a.copy_(pool_init),
                owners=(scr,),
            )

        session.prepare((pl.request(name="kda-causal-slot0", prepare_call=_prep_large),))
        scr = torch.empty(pl.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device)
        bnd_a = kda_bind(
            pl,
            scratch=scr,
            q=q_gpu,
            k=k_gpu,
            v=v_gpu,
            raw_g=g_gpu,
            raw_beta=b_gpu,
            A_log=a_gpu,
            dt_bias=dt_gpu,
            recurrent_state=pool_a,
            cu_seqlens=cu_gpu,
            initial_state_indices=zero_i,
            final_state_indices=zero_i,
            checkpoint_state_indices=zero_i,
            checkpoint_offsets=zero_i,
            num_seqs=nseq,
            num_tokens=ntok,
            output=out_a,
        )
        kda_run(bnd_a, lower_bound=-5.0)
        # Perturb token 16 across all inputs and rerun from pool_init.
        v_gpu[16] += 2.0
        q_gpu[16] -= 1.0
        k_gpu[16] += 1.0
        g_gpu[16] = 1.0
        b_gpu[16] = 2.0
        bnd_b = kda_bind(
            pl,
            scratch=scr,
            q=q_gpu,
            k=k_gpu,
            v=v_gpu,
            raw_g=g_gpu,
            raw_beta=b_gpu,
            A_log=a_gpu,
            dt_bias=dt_gpu,
            recurrent_state=pool_b,
            cu_seqlens=cu_gpu,
            initial_state_indices=zero_i,
            final_state_indices=zero_i,
            checkpoint_state_indices=zero_i,
            checkpoint_offsets=zero_i,
            num_seqs=nseq,
            num_tokens=ntok,
            output=out_b,
        )
        kda_run(bnd_b, lower_bound=-5.0)

        # Short invocation (16 tokens) on the same 2048-token plan uses exact serial fallback.
        short_prob = _make_problem(lengths=[16], heads=heads, seed=502, total_rows=16)
        short_out = torch.zeros((16, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
        short_pool = pool_init.clone()
        short_bnd = kda_bind(
            pl,
            scratch=scr,
            q=short_prob["q"].to(device),
            k=short_prob["k"].to(device),
            v=short_prob["v"].to(device),
            raw_g=short_prob["raw_g"].to(device),
            raw_beta=short_prob["raw_beta"].to(device),
            A_log=short_prob["A_log"].to(device),
            dt_bias=short_prob["dt_bias"].to(device),
            recurrent_state=short_pool,
            cu_seqlens=short_prob["cu_seqlens"].to(device),
            initial_state_indices=zero_i,
            final_state_indices=zero_i,
            checkpoint_state_indices=zero_i,
            checkpoint_offsets=zero_i,
            num_seqs=nseq,
            num_tokens=torch.tensor([16], dtype=torch.int32, device=device),
            output=short_out,
        )
        kda_run(short_bnd, lower_bound=-5.0)
        torch.cuda.synchronize()

    assert torch.equal(out_a[:16], out_b[:16])
    assert not torch.equal(out_a[16:65], out_b[16:65])
    ref_slot0 = pool_init.cpu().clone()
    ref_out = prefill_kda(
        prob["q"][:65],
        prob["k"][:65],
        prob["v"][:65],
        prob["raw_g"][:65],
        prob["raw_beta"][:65],
        prob["A_log"],
        prob["dt_bias"],
        ref_slot0,
        prob["cu_seqlens"],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        1,
        65,
        lower_bound=-5.0,
        null_state_index=None,
    )
    assert _rrmse(ref_out[:65], out_a[:65].cpu()) < 1e-2
    assert _rrmse(ref_slot0[0], pool_a[0].cpu()) < 5e-3
    s_ref_pool = pool_init.cpu().clone()
    s_ref_out = prefill_kda(
        short_prob["q"],
        short_prob["k"],
        short_prob["v"],
        short_prob["raw_g"],
        short_prob["raw_beta"],
        short_prob["A_log"],
        short_prob["dt_bias"],
        s_ref_pool,
        short_prob["cu_seqlens"],
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32),
        1,
        16,
        lower_bound=-5.0,
        null_state_index=None,
    )
    assert _rrmse(s_ref_out[:16], short_out[:16].cpu()) < 1e-3
    assert _rrmse(s_ref_pool[0], short_pool[0].cpu()) < 1e-3

    # Sub-16 causality + extreme saturated decay: +500.0 saturates sigmoid decay (unlike -500.0 which zeros it)
    # under lower_bound=-5.0; perturbing rows 7.. leaves out[0..6] unchanged & matches reference.
    q_sub = prob["q"].to(device)
    k_sub = prob["k"].to(device)
    v_sub = prob["v"].to(device)
    g_orig = prob["raw_g"].to(device)
    b_sub = prob["raw_beta"].to(device)
    out_orig = torch.zeros_like(q_sub)
    out_pert = torch.zeros_like(q_sub)
    p_orig = pool_init.clone()
    p_pert = pool_init.clone()
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session2:
        session2.prepare((pl.request(name="kda-sub16-causal", prepare_call=_prep_large),))
        scr2 = torch.empty(pl.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device)
        b_orig = kda_bind(
            pl, scratch=scr2, q=q_sub, k=k_sub, v=v_sub, raw_g=g_orig, raw_beta=b_sub,
            A_log=a_gpu, dt_bias=dt_gpu, recurrent_state=p_orig, cu_seqlens=cu_gpu,
            initial_state_indices=zero_i, final_state_indices=zero_i,
            checkpoint_state_indices=zero_i, checkpoint_offsets=zero_i,
            num_seqs=nseq, num_tokens=ntok, output=out_orig,
        )
        kda_run(b_orig, lower_bound=-5.0)
        g_pert = g_orig.clone()
        g_pert[7:] = 500.0
        b_pert = kda_bind(
            pl, scratch=scr2, q=q_sub, k=k_sub, v=v_sub, raw_g=g_pert, raw_beta=b_sub,
            A_log=a_gpu, dt_bias=dt_gpu, recurrent_state=p_pert, cu_seqlens=cu_gpu,
            initial_state_indices=zero_i, final_state_indices=zero_i,
            checkpoint_state_indices=zero_i, checkpoint_offsets=zero_i,
            num_seqs=nseq, num_tokens=ntok, output=out_pert,
        )
        kda_run(b_pert, lower_bound=-5.0)
        torch.cuda.synchronize()
    assert torch.isfinite(out_pert[:65]).all()
    assert torch.equal(out_orig[:7], out_pert[:7])
    pert_ref = prefill_kda(
        prob["q"][:65], prob["k"][:65], prob["v"][:65], g_pert[:65].cpu(), prob["raw_beta"][:65],
        prob["A_log"], prob["dt_bias"], pool_init.cpu().clone(), prob["cu_seqlens"],
        torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
        torch.tensor([0], dtype=torch.int32), torch.tensor([0], dtype=torch.int32),
        1, 65, lower_bound=-5.0, null_state_index=None,
    )
    assert _rrmse(pert_ref[:65], out_pert[:65].cpu()) < 1e-2


@pytest.mark.skipif(
    not (_IS_SM89 and torch.cuda.device_count() >= 2),
    reason="requires >=2 SM89 GPUs for non-current device capture verification",
)
def test_sm89_chunked_gpu_non_current_device_capture():
    from b12x.preparation import PreparationSession, PreparedCall

    dev0 = torch.device("cuda", 0)
    dev1 = torch.device("cuda", 1)
    torch.cuda.set_device(dev0)
    heads = 4
    data = _make_problem(lengths=[65], heads=heads, seed=601, total_rows=128)
    caps = Caps(
        device=dev1,
        max_tokens=128,
        max_seqs=1,
        max_state_slots=4,
        heads=heads,
        head_dim=KDA_HEAD_DIM,
        model_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        qk_l2norm=True,
        checkpoint_export=False,
    )
    pl = kda_plan(caps)
    pool = torch.zeros(4, heads, KDA_HEAD_DIM, KDA_HEAD_DIM, device=dev1)
    q1 = data["q"].to(dev1)
    k1 = data["k"].to(dev1)
    v1 = data["v"].to(dev1)
    g1 = data["raw_g"].to(dev1)
    b1 = data["raw_beta"].to(dev1)
    a1 = data["A_log"].to(dev1)
    dt1 = data["dt_bias"].to(dev1)
    cu1 = data["cu_seqlens"].to(dev1)
    out1 = torch.zeros_like(q1)
    zero_i = torch.zeros(1, dtype=torch.int32, device=dev1)
    one_i = torch.ones(1, dtype=torch.int32, device=dev1)
    nseq = torch.tensor([1], dtype=torch.int32, device=dev1)
    ntok = torch.tensor([65], dtype=torch.int32, device=dev1)

    with PreparationSession(device=dev1, autotune=False, compile_workers=1) as session:
        def _prep(state):
            scr = torch.empty(state.layout.scratch_specs()[0].nbytes, dtype=torch.uint8, device=dev1)
            bnd = state.bind(
                _plan=pl,
                scratch=scr,
                q=q1,
                k=k1,
                v=v1,
                raw_g=g1,
                raw_beta=b1,
                A_log=a1,
                dt_bias=dt1,
                recurrent_state=pool,
                cu_seqlens=cu1,
                initial_state_indices=zero_i,
                final_state_indices=one_i,
                checkpoint_state_indices=zero_i,
                checkpoint_offsets=zero_i,
                num_seqs=nseq,
                num_tokens=ntok,
                output=out1,
            )
            return PreparedCall(run=lambda: state.run(bnd, lower_bound=-5.0), owners=(scr,))

        session.prepare((pl.request(name="kda-gpu1", prepare_call=_prep),))
        scr = torch.empty(pl.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=dev1)
        bnd = kda_bind(
            pl,
            scratch=scr,
            q=q1,
            k=k1,
            v=v1,
            raw_g=g1,
            raw_beta=b1,
            A_log=a1,
            dt_bias=dt1,
            recurrent_state=pool,
            cu_seqlens=cu1,
            initial_state_indices=zero_i,
            final_state_indices=one_i,
            checkpoint_state_indices=zero_i,
            checkpoint_offsets=zero_i,
            num_seqs=nseq,
            num_tokens=ntok,
            output=out1,
        )
        # Keep GPU 0 current while capturing and replaying on a non-default stream of GPU 1.
        torch.cuda.set_device(dev0)
        stream1 = torch.cuda.Stream(device=dev1)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.stream(stream1):
            kda_run(bnd, lower_bound=-5.0)
            with torch.cuda.graph(graph, stream=stream1):
                kda_run(bnd, lower_bound=-5.0)
            out1.zero_()
            graph.replay()
        stream1.synchronize()
    assert torch.cuda.current_device() == 0
    assert out1[:65].abs().max().item() > 0.0
