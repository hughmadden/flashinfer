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
                gm = g_cum[:, i0 + 7 : i0 + 8, :]
                ki_inv = _bf16_round(kc[:, i0:i1, :] * torch.exp2(gm - gi))
                lower_mat[:, i0:i1, i0:i1] = (
                    _bf16_round(kc[:, i0:i1, :] * torch.exp2(gi - gm)) @ ki_inv.transpose(-1, -2)
                ) * bc[:, i0:i1, None]
                aqk[:, i0:i1, i0:i1] = _bf16_round(
                    _bf16_round(qc[:, i0:i1, :] * scale_v * torch.exp2(gi - gm)) @ ki_inv.transpose(-1, -2)
                )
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
        q = qkv[:, :heads]
        k = qkv[:, heads : 2 * heads]
        v = (torch.randn(rows, heads, KDA_HEAD_DIM, generator=gen) * 0.5).to(torch.bfloat16)
        raw_g_buf = torch.randn(rows, 2 * heads, KDA_HEAD_DIM, generator=gen).to(torch.bfloat16)
        raw_g = raw_g_buf[:, :heads]
        raw_beta = torch.randn(rows, 2 * heads, generator=gen).to(torch.bfloat16)[:, ::2]
    else:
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
        assert len(jobs) == 1
        if expected_mode == "serial":
            assert "_sm89_triton:compile_sm89_prefill" in jobs[0].factory
        else:
            assert "_sm89_chunked:compile_sm89_chunked" in jobs[0].factory
        state = plan._materialize(selection, tdev)
        assert compile_calls == [(expected_mode, max_tokens)]
        assert dataclasses.is_dataclass(state)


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
    # Use _impl._bind directly via scratch view with matching layout offsets.
    ws_view = scratch.narrow(
        0,
        chunked_layout.offsets["ws"],
        chunked_layout.scratch_specs()[0].nbytes - chunked_layout.offsets["ws"],
    )
    fake_binding = type(
        "FakeBinding",
        (),
        {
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
            "plan": type("FakePlan", (), {"caps": caps})(),
        },
    )()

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
    num_windows = (heads + sched.head_window - 1) // sched.head_window
    per_win_kernels = 6 if ckpt else 5
    expected_launches = (0 if max_seqs == 1 else 1) + num_windows * per_win_kernels
    assert len(launch_log) == expected_launches
    del plan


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
    scratch = torch.empty(plan.scratch_specs()[0].shape, dtype=torch.uint8, device=device)
    out_gpu = torch.full((data["q"].shape[0], heads, KDA_HEAD_DIM), 7.0, dtype=torch.bfloat16, device=device)
    num_seqs_gpu = torch.tensor([num_seqs], dtype=torch.int32, device=device)
    num_toks_gpu = torch.tensor([data["live_tokens"]], dtype=torch.int32, device=device)
    binding = kda_bind(
        plan,
        scratch,
        q=data["q"].to(device),
        k=data["k"].to(device),
        v=data["v"].to(device),
        raw_g=data["raw_g"].to(device),
        raw_beta=data["raw_beta"].to(device),
        A_log=data["A_log"].to(device),
        dt_bias=data["dt_bias"].to(device),
        recurrent_state=pool_gpu,
        cu_seqlens=data["cu_seqlens"].to(device),
        initial_state_indices=init_idx.to(device),
        final_state_indices=final_idx.to(device),
        checkpoint_state_indices=dummy_ckpt.to(device),
        checkpoint_offsets=dummy_off.to(device),
        num_seqs=num_seqs_gpu,
        num_tokens=num_toks_gpu,
        output=out_gpu,
    )
    kda_run(binding, lower_bound=-5.0)
    torch.cuda.synchronize()

    live = data["live_tokens"]
    assert torch.isfinite(out_gpu[:live]).all()
    assert torch.equal(out_gpu[live:], torch.full_like(out_gpu[live:], 7.0))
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
        scr = torch.empty(pl.scratch_specs()[0].shape, dtype=torch.uint8, device=device)
        out = torch.zeros((512, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
        nseq = torch.tensor([num_seqs], dtype=torch.int32, device=device)
        ntok = torch.tensor([data["live_tokens"]], dtype=torch.int32, device=device)
        bnd = kda_bind(
            pl,
            scr,
            q=data["q"].to(device),
            k=data["k"].to(device),
            v=data["v"].to(device),
            raw_g=data["raw_g"].to(device),
            raw_beta=data["raw_beta"].to(device),
            A_log=data["A_log"].to(device),
            dt_bias=data["dt_bias"].to(device),
            recurrent_state=pool_target,
            cu_seqlens=data["cu_seqlens"].to(device),
            initial_state_indices=init_idx,
            final_state_indices=final_idx,
            checkpoint_state_indices=ckpt_idx,
            checkpoint_offsets=ckpt_off,
            num_seqs=nseq,
            num_tokens=ntok,
            output=out,
        )
        # Verify CUDA graph capture + dynamic replay with fewer sequences/tokens.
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
    dec_plan = kda_plan(dec_caps)
    dec_scr = torch.empty(dec_plan.scratch_specs()[0].shape, dtype=torch.uint8, device=device)
    dec_out = torch.zeros((16, heads, KDA_HEAD_DIM), dtype=torch.bfloat16, device=device)
    dec_bnd = kda_bind(
        dec_plan,
        dec_scr,
        q=dec["q"].to(device),
        k=dec["k"].to(device),
        v=dec["v"].to(device),
        raw_g=dec["raw_g"].to(device),
        raw_beta=dec["raw_beta"].to(device),
        A_log=dec["A_log"].to(device),
        dt_bias=dec["dt_bias"].to(device),
        recurrent_state=dec_pool_gpu,
        cu_seqlens=torch.tensor([0, 1, 4, 6, 6], dtype=torch.int32, device=device),
        initial_state_indices=torch.tensor([1, 0, 2, 0], dtype=torch.int32, device=device),
        final_state_indices=torch.tensor([3, 4, 5, 0], dtype=torch.int32, device=device),
        checkpoint_state_indices=torch.zeros(4, dtype=torch.int32, device=device),
        checkpoint_offsets=torch.zeros(4, dtype=torch.int32, device=device),
        num_seqs=torch.tensor([3], dtype=torch.int32, device=device),
        num_tokens=torch.tensor([dec["live_tokens"]], dtype=torch.int32, device=device),
        output=dec_out,
    )
    kda_run(dec_bnd, lower_bound=-5.0)
    torch.cuda.synchronize()
    assert _rrmse(dec_ref_out[:6], dec_out[:6].cpu()) < 1e-3

    # 2) Dynamic CUDA graph shrink replay + bfloat16 A_log/dt_bias + strided int64 indices.
    a_log_raw = (torch.randn(2 * heads, device=device) * 0.2).to(torch.bfloat16)
    dt_raw = (torch.randn(2 * heads, KDA_HEAD_DIM, device=device) * 0.2).to(torch.bfloat16)
    a_log_bf16 = a_log_raw[::2]
    dt_bias_bf16 = dt_raw[::2]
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
    cu_buf = torch.zeros((max_seqs + 1,), dtype=torch.int64, device=device)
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
    scr = torch.empty(pl.scratch_specs()[0].shape, dtype=torch.uint8, device=device)
    bnd = kda_bind(
        pl,
        scr,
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

    prob1 = _make_problem(lengths=[200, 400], heads=heads, seed=401, total_rows=max_tokens)
    q_buf.copy_(prob1["q"].to(device))
    k_buf.copy_(prob1["k"].to(device))
    v_buf.copy_(prob1["v"].to(device))
    g_buf.copy_(prob1["raw_g"].to(device))
    beta_buf.copy_(prob1["raw_beta"].to(device))
    cu_buf[:3].copy_(prob1["cu_seqlens"].to(device=device, dtype=torch.int64))
    init_buf[:2].copy_(torch.tensor([1, 2], dtype=torch.int64, device=device))
    final_buf[:2].copy_(torch.tensor([4, 5], dtype=torch.int64, device=device))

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
    cu_buf[:2].copy_(prob2["cu_seqlens"].to(device=device, dtype=torch.int64))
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
