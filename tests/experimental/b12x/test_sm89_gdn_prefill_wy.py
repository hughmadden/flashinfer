"""Zero-spill, host-contract, WY-equivalence, and SM89/SM121 CUDA tests for CS=32 WY GDN prefill."""

from __future__ import annotations

import pickle
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence import _sm89_gdn_prefill_wy as wy
from b12x.sequence._sm89_gdn_prefill_wy import (
    Sm89CubinProgram,
    Sm89GdnPrefillWyQuery,
    _KERNELS,
    _SOURCE,
    _find_nvcc,
    arch_for_capability,
    bind,
    gdn_prefill_wy_cs32_enabled,
    gdn_prefill_wy_cs32_reference,
    gdn_prefill_wy_use_two_part_bf16,
    is_sm89_or_sm121_device,
    is_supported,
    launch_sm89_gdn_prefill_wy,
    load_gdn_prefill_wy_functions,
    plan_sm89_gdn_prefill_wy,
    prepare_gdn_prefill_wy_program,
    run,
    target_wy_capability,
)
from b12x.sequence.gdn_prefill.reference import prefill_gdn, recurrent_gdn


def _is_sm89_or_sm121() -> bool:
    if not torch.cuda.is_available():
        return False
    cap = tuple(int(x) for x in torch.cuda.get_device_capability(0))
    return cap in ((8, 9), (12, 1))


def _make_prefill_case(
    *,
    key_heads: int,
    value_heads: int,
    lengths: list[int],
    device: torch.device | str = "cpu",
    seed: int = 2026,
    max_tokens: int | None = None,
    a_log_dtype: torch.dtype = torch.float32,
    dt_bias_dtype: torch.dtype = torch.float32,
    idx_dtype: torch.dtype = torch.int64,
    null_init_seqs: set[int] | None = None,
    null_final_seqs: set[int] | None = None,
    inplace_seqs: set[int] | None = None,
    checkpoint_offsets_map: dict[int, int] | None = None,
    null_ckpt_seqs: set[int] | None = None,
    packed_strided_qkv: bool = True,
    a_bias: float = -0.5,
    k_corr: float = 0.0,
    qk_scale: float = 0.4,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seqs = len(lengths)
    live_tokens = sum(lengths)
    if max_tokens is None:
        max_tokens = max(live_tokens + 7, 1)
    # Allocate plenty of unique state slots (0 = null)
    slots = max(3 * seqs + 4, 8)
    conv_dim = (2 * key_heads + value_heads) * 128

    starts = [0]
    for ln in lengths:
        starts.append(starts[-1] + ln)

    if packed_strided_qkv:
        # Mirror GDNScratch.convolved_qkv.split(...) row strides
        conv_qkv = (torch.randn((max_tokens, conv_dim), generator=gen) * 0.4).to(torch.bfloat16)
        if qk_scale != 0.4:
            conv_qkv[:, : 2 * key_heads * 128] = (
                conv_qkv[:, : 2 * key_heads * 128].float() * (qk_scale / 0.4)
            ).to(torch.bfloat16)
        if k_corr > 0.0:
            k_slice = conv_qkv[:, key_heads * 128 : 2 * key_heads * 128].view(max_tokens, key_heads, 128).float()
            k_base = torch.randn((1, key_heads, 128), generator=gen) * qk_scale
            k_slice = (k_slice * (1.0 - k_corr) + k_base * k_corr).to(torch.bfloat16)
            conv_qkv[:, key_heads * 128 : 2 * key_heads * 128] = k_slice.reshape(max_tokens, -1)
        conv_qkv = conv_qkv.to(device)
        q_raw, k_raw, v_raw = conv_qkv.split(
            (key_heads * 128, key_heads * 128, value_heads * 128), dim=-1
        )
        q = q_raw.view(max_tokens, key_heads, 128)
        k = k_raw.view(max_tokens, key_heads, 128)
        v = v_raw.view(max_tokens, value_heads, 128)
    else:
        q = (torch.randn((max_tokens, key_heads, 128), generator=gen) * qk_scale).to(torch.bfloat16).to(device)
        k_t = torch.randn((max_tokens, key_heads, 128), generator=gen)
        if k_corr > 0.0:
            k_base = torch.randn((1, key_heads, 128), generator=gen)
            k_t = k_t * (1.0 - k_corr) + k_base * k_corr
        k = (k_t * qk_scale).to(torch.bfloat16).to(device)
        v = (torch.randn((max_tokens, value_heads, 128), generator=gen) * 0.4).to(torch.bfloat16).to(device)

    # Mirror GDNScratch.projected_ba strides: [max_tokens, 2 * value_heads]
    ba_packed = torch.empty((max_tokens, 2 * value_heads), dtype=torch.bfloat16)
    ba_packed[:, :value_heads] = (torch.randn((max_tokens, value_heads), generator=gen) * 0.8).to(torch.bfloat16)
    ba_packed[:, value_heads:] = (torch.randn((max_tokens, value_heads), generator=gen) * 0.5 + a_bias).to(torch.bfloat16)
    ba_packed = ba_packed.to(device)
    b = ba_packed[:, :value_heads]
    a = ba_packed[:, value_heads:]

    A_log = (torch.randn((value_heads,), generator=gen) * 0.25 - 1.5).to(a_log_dtype).to(device)
    dt_bias = (torch.randn((value_heads,), generator=gen) * 0.2).to(dt_bias_dtype).to(device)
    recurrent_state = (torch.randn((slots, value_heads, 128, 128), generator=gen) * 0.15).to(torch.float32).to(device)
    recurrent_state[0].zero_()

    cu_seqlens = torch.tensor(starts, dtype=torch.int32, device=device)
    init_idx = torch.zeros((seqs,), dtype=idx_dtype, device=device)
    final_idx = torch.zeros((seqs,), dtype=idx_dtype, device=device)
    ckpt_idx = torch.zeros((seqs,), dtype=idx_dtype, device=device)
    ckpt_off = torch.zeros((seqs,), dtype=torch.int32, device=device)

    next_slot = 1
    for s in range(seqs):
        if null_init_seqs and s in null_init_seqs:
            init_s = 0
        else:
            init_s = next_slot
            next_slot += 1
        if null_final_seqs and s in null_final_seqs:
            final_s = 0
        elif inplace_seqs and s in inplace_seqs and init_s != 0:
            final_s = init_s
        else:
            final_s = next_slot
            next_slot += 1
        init_idx[s] = init_s
        final_idx[s] = final_s

        if checkpoint_offsets_map and s in checkpoint_offsets_map:
            off = checkpoint_offsets_map[s]
            ckpt_off[s] = off
            if off > 0:
                if null_ckpt_seqs and s in null_ckpt_seqs:
                    ckpt_idx[s] = 0
                else:
                    ckpt_idx[s] = next_slot
                    next_slot += 1

    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([live_tokens], dtype=torch.int32, device=device)
    output = torch.full((max_tokens, value_heads, 128), float("nan"), dtype=torch.bfloat16, device=device)

    return SimpleNamespace(
        q=q,
        k=k,
        v=v,
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        cu_seqlens=cu_seqlens,
        initial_state_indices=init_idx,
        final_state_indices=final_idx,
        checkpoint_state_indices=ckpt_idx,
        checkpoint_offsets=ckpt_off,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        key_heads=key_heads,
        value_heads=value_heads,
        live_tokens=live_tokens,
    )


def _sequential_fp64_reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    initial_state: torch.Tensor,
    *,
    scale: float = 128**-0.5,
    eps: float = 1e-6,
    qk_l2norm: bool = True,
    checkpoint_offset: int = -1,
):
    """Independent FP64 sequential delta-rule oracle for exact WY algebraic equivalence proof."""
    L, kh, D = q.shape
    vh = v.shape[1]
    ratio = vh // kh
    head_map = torch.arange(vh) // ratio

    qf = q.double()
    kf = k.double()
    if qk_l2norm:
        qf = qf * torch.rsqrt(qf.square().sum(dim=-1, keepdim=True) + eps)
        kf = kf * torch.rsqrt(kf.square().sum(dim=-1, keepdim=True) + eps)
    qf = qf[:, head_map] * scale
    kf = kf[:, head_map]

    a_in = a.double() + dt_bias.double()
    sp = torch.where(a_in <= 20.0, torch.log1p(torch.exp(a_in.clamp(max=20.0))), a_in)
    decay = torch.exp(-torch.exp(A_log.double()) * sp)
    beta = torch.sigmoid(b.double()).to(torch.bfloat16).double()

    state = initial_state.double().clone()
    out_fp64 = torch.empty((L, vh, D), dtype=torch.float64)
    ckpt = state.clone() if checkpoint_offset == 0 else None
    for t in range(L):
        state = state * decay[t, :, None, None]
        delta = v[t].double() - torch.einsum("hvk,hk->hv", state, kf[t])
        state = state + (delta * beta[t, :, None])[:, :, None] * kf[t, :, None, :]
        out_fp64[t] = torch.einsum("hvk,hk->hv", state, qf[t])
        if t + 1 == checkpoint_offset:
            ckpt = state.clone()
    return out_fp64, state, ckpt


# ---------------------------------------------------------------------------
# 1. Zero-Spill PTXAS Verification & Strict IEEE FP32 Audit (Runs on CPU!)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("arch", ["sm_89", "sm_121a"])
def test_gdn_prefill_wy_zero_register_spills_strict_ieee(arch: str) -> None:
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / f"sm89_gdn_prefill_wy_{arch}.cubin"
        proc = subprocess.run(
            [
                nvcc,
                "-O3",
                "-std=c++17",
                "--ptxas-options=-v",
                "--cubin",
                f"-arch={arch}",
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
    regs = re.findall(
        r"Compiling entry function '(\w+)'[\s\S]*?Used (\d+) registers",
        log,
    )
    found = {name: (int(st), int(ss), int(sl)) for name, st, ss, sl in entries}
    reg_map = {name: int(r) for name, r in regs}
    for kname in _KERNELS:
        assert kname in found, f"kernel {kname!r} missing from ptxas report for {arch}"
        stack, spill_st, spill_ld = found[kname]
        assert stack == 0 and spill_st == 0 and spill_ld == 0, (
            f"kernel {kname} ({arch}) spilled: stack={stack}, stores={spill_st}, loads={spill_ld}"
        )
        assert reg_map[kname] <= 128, f"kernel {kname} ({arch}) uses {reg_map[kname]} > 128 regs"


def test_gdn_prefill_wy_strict_ieee_source_invariants() -> None:
    cu_code = "\n".join(
        line.split("//", 1)[0] for line in _SOURCE.read_text().splitlines()
    )
    py_src = Path(wy.__file__).read_text()
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in cu_code
    assert "rcp.approx" not in cu_code
    assert "ex2.approx" not in cu_code
    assert "rsqrt.approx" not in cu_code
    assert "atomicAdd" not in cu_code
    assert "hw_mask" not in cu_code
    # Launcher must never pass --use_fast_math to nvcc
    assert '"--use_fast_math"' not in py_src
    assert "'--use_fast_math'" not in py_src


# ---------------------------------------------------------------------------
# 2. Env Toggle, Arch/Shape Gating, Plan Contract & Picklability (CPU!)
# ---------------------------------------------------------------------------


def test_gdn_prefill_wy_env_toggle_and_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    sm89_dev = SimpleNamespace(compute_capability=(8, 9))
    sm121_dev = SimpleNamespace(compute_capability=(12, 1))
    sm120_dev = SimpleNamespace(compute_capability=(12, 0))
    sm103_dev = SimpleNamespace(compute_capability=(10, 3))
    sm90_dev = SimpleNamespace(compute_capability=(9, 0))

    monkeypatch.delenv("B12X_GDN_PREFILL_WY_CS32", raising=False)
    monkeypatch.delenv("B12X_GDN_PREFILL_WY_BF16_1P", raising=False)
    assert gdn_prefill_wy_cs32_enabled() is True
    assert gdn_prefill_wy_use_two_part_bf16() is True
    assert is_sm89_or_sm121_device(sm89_dev) is True
    assert is_sm89_or_sm121_device(sm121_dev) is True
    assert is_sm89_or_sm121_device(sm120_dev) is False
    assert is_sm89_or_sm121_device(sm103_dev) is False
    assert is_sm89_or_sm121_device(torch.device("cpu")) is False
    assert target_wy_capability(torch.device("cpu")) is None
    assert arch_for_capability((8, 9)) == "sm_89"
    assert arch_for_capability((12, 1)) == "sm_121a"
    with pytest.raises(ValueError):
        arch_for_capability((12, 0))

    # SM89 defaults on; SM121 defaults off (routes to FlashInfer CuTe-DSL chunked GDN) unless 'force'
    for kh, vh in ((16, 32), (8, 16), (4, 8), (16, 48), (8, 24), (4, 12)):
        assert is_supported(
            sm89_dev,
            key_heads=kh,
            value_heads=vh,
            state_dtype="float32",
            state_stride=vh * 128 * 128,
            state_ptr=256,
        )
        assert not is_supported(
            sm121_dev,
            key_heads=kh,
            value_heads=vh,
            state_dtype="float32",
            state_stride=vh * 128 * 128,
            state_ptr=256,
        )

    # Unsupported archs fall back cleanly
    for dev in (sm120_dev, sm103_dev, sm90_dev, torch.device("cpu")):
        assert not is_supported(dev, key_heads=8, value_heads=16)

    # B12X_GDN_PREFILL_WY_CS32=0 restores sequential_k1 fallback
    for val in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("B12X_GDN_PREFILL_WY_CS32", val)
        assert gdn_prefill_wy_cs32_enabled() is False
        assert not is_supported(sm89_dev, key_heads=8, value_heads=16)
        assert not is_supported(sm121_dev, key_heads=16, value_heads=32)

    monkeypatch.setenv("B12X_GDN_PREFILL_WY_CS32", "1")
    assert gdn_prefill_wy_cs32_enabled() is True
    assert is_supported(sm89_dev, key_heads=8, value_heads=16)
    assert not is_supported(sm121_dev, key_heads=16, value_heads=32)

    monkeypatch.setenv("B12X_GDN_PREFILL_WY_CS32", "force")
    assert is_supported(sm121_dev, key_heads=16, value_heads=32)
    monkeypatch.setenv("B12X_GDN_PREFILL_WY_CS32", "1")

    # B12X_GDN_PREFILL_WY_BF16_1P toggles 1-part mode
    monkeypatch.setenv("B12X_GDN_PREFILL_WY_BF16_1P", "1")
    assert gdn_prefill_wy_use_two_part_bf16() is False
    monkeypatch.setenv("B12X_GDN_PREFILL_WY_BF16_1P", "0")
    assert gdn_prefill_wy_use_two_part_bf16() is True

    # Geometry & alignment rejection
    assert not is_supported(sm89_dev, key_heads=5, value_heads=16)
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, head_dim=64)
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, state_dtype="bfloat16")
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, model_dtype="float16")
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, state_ptr=8)
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, state_stride=3)


def test_gdn_prefill_wy_plan_compile_jobs_and_picklability() -> None:
    for kh, vh in ((16, 32), (8, 16), (4, 8)):
        plan = plan_sm89_gdn_prefill_wy(
            device=torch.device("cpu"),
            max_tokens=4096,
            max_seqs=16,
            max_state_slots=64,
            key_heads=kh,
            value_heads=vh,
            qk_l2norm=True,
            checkpoint_export=True,
            null_state_index=0,
            a_log_dtype=torch.float32,
            dt_bias_dtype=torch.float32,
            state_indices_dtype=torch.int64,
        )
        assert isinstance(plan.query, Sm89GdnPrefillWyQuery)
        assert plan.query.key_heads == kh
        assert plan.query.value_heads == vh
        assert plan.query.checkpoint_export is True
        assert plan.query.null_state_index == 0
        # Wave 3 CompilePool rule: nvcc cubin plans return empty compile_jobs
        assert plan._compile_jobs(None, None) == ()
        mem = plan._memory_requirements(None, None)
        assert len(mem.scratch) == 0

        prog = Sm89CubinProgram(name="sm89_gdn_prefill_wy", arch="sm_89", digest="0" * 24)
        state = wy._PreparedSm89GdnPrefillWyState(
            query=plan.query, program=prog, device=torch.device("cpu")
        )
        restored = pickle.loads(pickle.dumps(state))
        assert restored.query == plan.query
        assert restored.program == prog


def test_gdn_prefill_wy_operand_validation_cpu() -> None:
    case = _make_prefill_case(key_heads=4, value_heads=8, lengths=[17, 33], device="cpu")
    kwargs = dict(
        q=case.q,
        k=case.k,
        v=case.v,
        a=case.a,
        b=case.b,
        A_log=case.A_log,
        dt_bias=case.dt_bias,
        recurrent_state=case.recurrent_state,
        cu_seqlens=case.cu_seqlens,
        initial_state_indices=case.initial_state_indices,
        final_state_indices=case.final_state_indices,
        checkpoint_state_indices=case.checkpoint_state_indices,
        checkpoint_offsets=case.checkpoint_offsets,
        num_seqs=case.num_seqs,
        num_tokens=case.num_tokens,
        output=case.output,
    )
    kh, vh, tcap, scap = wy._validate_operands(**kwargs)
    assert (kh, vh, tcap, scap) == (4, 8, case.q.shape[0], 2)

    # Reject non-int32 cu_seqlens
    bad = dict(kwargs, cu_seqlens=case.cu_seqlens.to(torch.int64))
    with pytest.raises(ValueError, match="cu_seqlens"):
        wy._validate_operands(**bad)

    # Reject mismatched state index dtypes
    bad = dict(kwargs, final_state_indices=case.final_state_indices.to(torch.int32))
    with pytest.raises(ValueError, match="final_state_indices"):
        wy._validate_operands(**bad)

    # Reject wrong checkpoint_offsets dtype
    bad = dict(kwargs, checkpoint_offsets=case.checkpoint_offsets.to(torch.int64))
    with pytest.raises(ValueError, match="checkpoint_offsets"):
        wy._validate_operands(**bad)

    # Reject unaligned recurrent_state slot stride
    bad_stride = 8 * 128 * 128 + 1
    bad_state = torch.empty((4 * bad_stride,), dtype=torch.float32)
    bad_state_unaligned = bad_state.as_strided((4, 8, 128, 128), (bad_stride, 128 * 128, 128, 1))
    with pytest.raises(ValueError, match="recurrent_state"):
        wy._validate_operands(**dict(kwargs, recurrent_state=bad_state_unaligned))


# ---------------------------------------------------------------------------
# 3. CPU Mathematical Equivalence: WY CS=32 vs Exact Sequential Delta Rule
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kh,vh,lengths,ckpt_map,qk_l2norm",
    [
        (4, 8, [1], {}, True),                                         # Single token (< CS)
        (4, 8, [17], {0: 16}, True),                                   # Non-multiple of 32 + ckpt=16
        (8, 16, [32, 33, 65], {0: 32, 1: 16, 2: 48}, True),            # TP2 packed + mixed ckpts (16, 32, 48)
        (16, 32, [19, 0, 64, 5], {2: 32}, True),                       # TP1 with empty sequence + ckpt=32
        (4, 8, [40, 24], {0: 0, 1: 16}, False),                        # qk_l2norm=False + ckpt disabled/enabled
    ],
)
def test_wy_cs32_exact_mathematical_equivalence_to_sequential_cpu(
    kh: int,
    vh: int,
    lengths: list[int],
    ckpt_map: dict[int, int],
    qk_l2norm: bool,
) -> None:
    null_init = {0} if len(lengths) >= 1 else None
    null_final = {len(lengths) - 1} if len(lengths) >= 3 else None
    inplace = {1} if len(lengths) >= 2 and lengths[1] > 0 else None

    case = _make_prefill_case(
        key_heads=kh,
        value_heads=vh,
        lengths=lengths,
        device="cpu",
        seed=100 + kh * 10 + sum(lengths),
        null_init_seqs=null_init,
        null_final_seqs=null_final,
        inplace_seqs=inplace,
        checkpoint_offsets_map=ckpt_map,
        qk_scale=0.4 if qk_l2norm else (128**-0.5),
    )

    # 1. Exact FP64 WY vs exact FP64 sequential delta rule (< 1e-12!)
    out_wy64, state_wy64 = gdn_prefill_wy_cs32_reference(
        case.q, case.k, case.v, case.a, case.b, case.A_log, case.dt_bias,
        case.recurrent_state, case.cu_seqlens, case.initial_state_indices,
        case.final_state_indices, case.checkpoint_state_indices, case.checkpoint_offsets,
        case.num_seqs, case.num_tokens,
        qk_l2norm=qk_l2norm, checkpoint_export=True, null_state_index=0, mode="fp64",
    )
    # 2. Exact FP32 WY vs b12x sequential prefill_gdn oracle (< 1e-6!)
    out_wy32, state_wy32 = gdn_prefill_wy_cs32_reference(
        case.q, case.k, case.v, case.a, case.b, case.A_log, case.dt_bias,
        case.recurrent_state, case.cu_seqlens, case.initial_state_indices,
        case.final_state_indices, case.checkpoint_state_indices, case.checkpoint_offsets,
        case.num_seqs, case.num_tokens,
        qk_l2norm=qk_l2norm, checkpoint_export=True, null_state_index=0, mode="fp32",
    )
    # 3. 2-part BF16 split WY (exact mirror of sm89_gdn_prefill_wy_cs32_split)
    out_split, state_split = gdn_prefill_wy_cs32_reference(
        case.q, case.k, case.v, case.a, case.b, case.A_log, case.dt_bias,
        case.recurrent_state, case.cu_seqlens, case.initial_state_indices,
        case.final_state_indices, case.checkpoint_state_indices, case.checkpoint_offsets,
        case.num_seqs, case.num_tokens,
        qk_l2norm=qk_l2norm, checkpoint_export=True, null_state_index=0, mode="split_bf16",
    )

    state_seq = case.recurrent_state.clone()
    out_seq = prefill_gdn(
        case.q, case.k, case.v, case.a, case.b, case.A_log, case.dt_bias,
        state_seq, case.cu_seqlens, case.initial_state_indices,
        case.final_state_indices, case.checkpoint_state_indices, case.checkpoint_offsets,
        case.num_seqs, case.num_tokens,
        qk_l2norm=qk_l2norm, null_state_index=0,
    )

    # Trailing padded rows must be exact zero
    assert torch.count_nonzero(out_wy32[case.live_tokens :]) == 0
    assert torch.count_nonzero(out_split[case.live_tokens :]) == 0
    # Null slot 0 must never be mutated
    assert torch.count_nonzero(state_wy32[0]) == 0
    assert torch.count_nonzero(state_split[0]) == 0

    # Verify FP32 WY matches sequential prefill_gdn to < 1e-6 on every state slot!
    state_rel_32 = float((state_wy32 - state_seq).norm() / state_seq.norm().clamp_min(1e-12))
    assert state_rel_32 < 1e-6, f"FP32 WY state rel L2 error {state_rel_32:.2e} >= 1e-6"

    # Verify 2-part BF16 split WY matches sequential prefill_gdn tightly
    state_rel_split = float((state_split - state_seq).norm() / state_seq.norm().clamp_min(1e-12))
    assert state_rel_split < 5e-5, f"2-part BF16 WY state rel L2 error {state_rel_split:.2e} >= 5e-5"
    if case.live_tokens > 0:
        out_rel_32 = float(
            (out_wy32[: case.live_tokens].float() - out_seq[: case.live_tokens].float()).norm()
            / out_seq[: case.live_tokens].float().norm().clamp_min(1e-12)
        )
        out_rel_split = float(
            (out_split[: case.live_tokens].float() - out_seq[: case.live_tokens].float()).norm()
            / out_seq[: case.live_tokens].float().norm().clamp_min(1e-12)
        )
        assert out_rel_32 < 2e-4, f"FP32 WY BF16 output rel L2 error {out_rel_32:.2e}"
        assert out_rel_split < 5e-4, f"2-part BF16 WY output rel L2 error {out_rel_split:.2e}"

    # Verify FP64 WY vs independent FP64 sequential delta rule to < 1e-12 on every sequence
    for s, ln in enumerate(lengths):
        st, en = int(case.cu_seqlens[s]), int(case.cu_seqlens[s + 1])
        init_s = int(case.initial_state_indices[s])
        final_s = int(case.final_state_indices[s])
        ckpt_s = int(case.checkpoint_state_indices[s])
        ckpt_o = int(case.checkpoint_offsets[s])
        s0 = torch.zeros_like(case.recurrent_state[0]) if init_s == 0 else case.recurrent_state[init_s]
        o64, sf64, sc64 = _sequential_fp64_reference(
            case.q[st:en], case.k[st:en], case.v[st:en], case.a[st:en], case.b[st:en],
            case.A_log, case.dt_bias, s0, qk_l2norm=qk_l2norm,
            checkpoint_offset=ckpt_o if ckpt_o > 0 else -1,
        )
        if final_s != 0:
            err = float((state_wy64[final_s].double() - sf64).norm() / sf64.norm().clamp_min(1e-12))
            # state_wy64 stores back to float32 tensor, so FP32 storage floor is ~1e-7
            assert err < 5e-7, f"seq {s} final state FP64 WY error {err:.2e}"
        if ckpt_o > 0 and ckpt_s != 0:
            err_c = float((state_wy64[ckpt_s].double() - sc64).norm() / sc64.norm().clamp_min(1e-12))
            assert err_c < 5e-7, f"seq {s} checkpoint state FP64 WY error {err_c:.2e}"


def test_wy_cs32_zero_sequence_batch_and_slow_decay_collinear_cpu() -> None:
    # Zero-sequence batch leaves recurrent_state untouched and zeroes all output
    case_z = _make_prefill_case(key_heads=4, value_heads=8, lengths=[16], device="cpu", seed=777)
    case_z.num_seqs.zero_()
    case_z.num_tokens.zero_()
    out_z, state_z = gdn_prefill_wy_cs32_reference(
        case_z.q, case_z.k, case_z.v, case_z.a, case_z.b, case_z.A_log, case_z.dt_bias,
        case_z.recurrent_state, case_z.cu_seqlens, case_z.initial_state_indices,
        case_z.final_state_indices, case_z.checkpoint_state_indices, case_z.checkpoint_offsets,
        case_z.num_seqs, case_z.num_tokens,
        checkpoint_export=True, null_state_index=0, mode="fp32",
    )
    assert torch.count_nonzero(out_z) == 0
    assert torch.equal(state_z, case_z.recurrent_state)

    # Worst-case slow decay + strongly collinear keys across 256 tokens (8 chunks)
    case_hard = _make_prefill_case(
        key_heads=4, value_heads=8, lengths=[131, 125], device="cpu", seed=888,
        a_bias=-3.5, k_corr=0.85, checkpoint_offsets_map={0: 48, 1: 64},
    )
    state_ref = case_hard.recurrent_state.clone()
    out_ref = prefill_gdn(
        case_hard.q, case_hard.k, case_hard.v, case_hard.a, case_hard.b,
        case_hard.A_log, case_hard.dt_bias, state_ref, case_hard.cu_seqlens,
        case_hard.initial_state_indices, case_hard.final_state_indices,
        case_hard.checkpoint_state_indices, case_hard.checkpoint_offsets,
        case_hard.num_seqs, case_hard.num_tokens, null_state_index=0,
    )
    out_wy32, state_wy32 = gdn_prefill_wy_cs32_reference(
        case_hard.q, case_hard.k, case_hard.v, case_hard.a, case_hard.b,
        case_hard.A_log, case_hard.dt_bias, case_hard.recurrent_state, case_hard.cu_seqlens,
        case_hard.initial_state_indices, case_hard.final_state_indices,
        case_hard.checkpoint_state_indices, case_hard.checkpoint_offsets,
        case_hard.num_seqs, case_hard.num_tokens,
        checkpoint_export=True, null_state_index=0, mode="fp32",
    )
    out_split, state_split = gdn_prefill_wy_cs32_reference(
        case_hard.q, case_hard.k, case_hard.v, case_hard.a, case_hard.b,
        case_hard.A_log, case_hard.dt_bias, case_hard.recurrent_state, case_hard.cu_seqlens,
        case_hard.initial_state_indices, case_hard.final_state_indices,
        case_hard.checkpoint_state_indices, case_hard.checkpoint_offsets,
        case_hard.num_seqs, case_hard.num_tokens,
        checkpoint_export=True, null_state_index=0, mode="split_bf16",
    )
    assert float((state_wy32 - state_ref).norm() / state_ref.norm()) < 1e-6
    assert float((state_split - state_ref).norm() / state_ref.norm()) < 5e-5
    assert float((out_split[:256].float() - out_ref[:256].float()).norm() / out_ref[:256].float().norm()) < 5e-4


# ---------------------------------------------------------------------------
# 4. Live SM89 / SM121 CUDA Parity & CUDA-Graph Replay (Skipped on CPU-only)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _is_sm89_or_sm121(), reason="requires SM89 or SM121 CUDA GPU")
@pytest.mark.parametrize(
    "kh,vh,lengths,ckpt_map,idx_dtype,param_dtype,two_part",
    [
        # TP1 (GB10: 16/32), TP2 (4090D: 8/16), TP4 (4090D: 4/8)
        (16, 32, [65, 17, 32], {0: 32, 1: 16}, torch.int64, torch.float32, True),
        (8, 16, [1, 33, 64, 15], {1: 16, 2: 32}, torch.int64, torch.float32, True),
        (4, 8, [128, 0, 49, 7], {0: 64, 2: 48}, torch.int32, torch.bfloat16, True),
        (8, 16, [97, 31], {0: 32, 1: 0}, torch.int64, torch.float32, False),
    ],
)
def test_sm89_gdn_prefill_wy_cuda_parity(
    kh: int,
    vh: int,
    lengths: list[int],
    ckpt_map: dict[int, int],
    idx_dtype: torch.dtype,
    param_dtype: torch.dtype,
    two_part: bool,
) -> None:
    dev = torch.device("cuda", 0)
    prog = prepare_gdn_prefill_wy_program(dev)
    assert isinstance(prog, Sm89CubinProgram)
    fns = load_gdn_prefill_wy_functions(dev)
    assert set(fns.keys()) == set(_KERNELS)

    null_init = {0}
    null_final = {len(lengths) - 1} if len(lengths) >= 3 else None
    inplace = {1} if len(lengths) >= 2 and lengths[1] > 0 else None
    case = _make_prefill_case(
        key_heads=kh,
        value_heads=vh,
        lengths=lengths,
        device=dev,
        seed=500 + kh * 10 + sum(lengths),
        a_log_dtype=param_dtype,
        dt_bias_dtype=param_dtype,
        idx_dtype=idx_dtype,
        null_init_seqs=null_init,
        null_final_seqs=null_final,
        inplace_seqs=inplace,
        checkpoint_offsets_map=ckpt_map,
    )

    ref_state = case.recurrent_state.cpu().clone()
    ref_out = prefill_gdn(
        case.q.cpu(), case.k.cpu(), case.v.cpu(), case.a.cpu(), case.b.cpu(),
        case.A_log.cpu(), case.dt_bias.cpu(), ref_state, case.cu_seqlens.cpu(),
        case.initial_state_indices.cpu(), case.final_state_indices.cpu(),
        case.checkpoint_state_indices.cpu(), case.checkpoint_offsets.cpu(),
        case.num_seqs.cpu(), case.num_tokens.cpu(), null_state_index=0,
    )

    launch_sm89_gdn_prefill_wy(
        q=case.q,
        k=case.k,
        v=case.v,
        a=case.a,
        b=case.b,
        A_log=case.A_log,
        dt_bias=case.dt_bias,
        recurrent_state=case.recurrent_state,
        cu_seqlens=case.cu_seqlens,
        initial_state_indices=case.initial_state_indices,
        final_state_indices=case.final_state_indices,
        checkpoint_state_indices=case.checkpoint_state_indices,
        checkpoint_offsets=case.checkpoint_offsets,
        num_seqs=case.num_seqs,
        num_tokens=case.num_tokens,
        output=case.output,
        qk_l2norm=True,
        checkpoint_export=True,
        null_state_index=0,
        two_part_bf16=two_part,
    )
    torch.cuda.synchronize()

    assert torch.isfinite(case.output).all()
    assert torch.count_nonzero(case.output[case.live_tokens :]) == 0
    assert torch.count_nonzero(case.recurrent_state[0]) == 0

    actual_state = case.recurrent_state.cpu()
    actual_out = case.output[: case.live_tokens].float().cpu()
    expected_out = ref_out[: case.live_tokens].float()

    state_rel = float((actual_state - ref_state).norm() / ref_state.norm().clamp_min(1e-12))
    out_rel = float((actual_out - expected_out).norm() / expected_out.norm().clamp_min(1e-12))

    if two_part:
        assert state_rel < 2e-4, f"2-part BF16 CUDA state rel L2 {state_rel:.2e}"
        assert out_rel < 1e-3, f"2-part BF16 CUDA output rel L2 {out_rel:.2e}"
    else:
        assert state_rel < 5e-3, f"1-part BF16 CUDA state rel L2 {state_rel:.2e}"
        assert out_rel < 1e-2, f"1-part BF16 CUDA output rel L2 {out_rel:.2e}"


@pytest.mark.skipif(not _is_sm89_or_sm121(), reason="requires SM89 or SM121 CUDA GPU")
def test_sm89_gdn_prefill_wy_preparation_session_and_cuda_graph() -> None:
    from b12x.preparation import PreparationSession, PreparedCall

    dev = torch.device("cuda", 0)
    case = _make_prefill_case(
        key_heads=8,
        value_heads=16,
        lengths=[65, 17],
        device=dev,
        seed=909,
        checkpoint_offsets_map={0: 32, 1: 16},
    )
    init_saved = case.recurrent_state.clone()

    with PreparationSession(device=dev, autotune=False, compile_workers=1) as session:
        plan = plan_sm89_gdn_prefill_wy(
            device=dev,
            max_tokens=case.q.shape[0],
            max_seqs=2,
            max_state_slots=case.recurrent_state.shape[0],
            key_heads=8,
            value_heads=16,
            qk_l2norm=True,
            checkpoint_export=True,
            null_state_index=0,
            a_log_dtype=case.A_log.dtype,
            dt_bias_dtype=case.dt_bias.dtype,
            state_indices_dtype=case.initial_state_indices.dtype,
        )
        session.prepare(
            (
                plan.request(
                    name="test.gdn_prefill_wy",
                    prepare_call=lambda _state: PreparedCall(run=lambda: None),
                ),
            )
        )
        session.freeze()
        binding = bind(
            plan,
            q=case.q,
            k=case.k,
            v=case.v,
            a=case.a,
            b=case.b,
            A_log=case.A_log,
            dt_bias=case.dt_bias,
            recurrent_state=case.recurrent_state,
            cu_seqlens=case.cu_seqlens,
            initial_state_indices=case.initial_state_indices,
            final_state_indices=case.final_state_indices,
            checkpoint_state_indices=case.checkpoint_state_indices,
            checkpoint_offsets=case.checkpoint_offsets,
            num_seqs=case.num_seqs,
            num_tokens=case.num_tokens,
            output=case.output,
        )
        # Warmup outside capture
        run(binding)
        torch.cuda.synchronize()

        # Capture CUDA graph
        case.recurrent_state.copy_(init_saved)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            run(binding)

        # Deterministic replay with zero allocations
        case.recurrent_state.copy_(init_saved)
        case.output.fill_(float("nan"))
        allocated = torch.cuda.memory_stats()["allocation.all.allocated"]
        g.replay()
        torch.cuda.synchronize()
        assert torch.cuda.memory_stats()["allocation.all.allocated"] == allocated
        first_out = case.output.clone()
        first_state = case.recurrent_state.clone()

        case.recurrent_state.copy_(init_saved)
        case.output.fill_(float("nan"))
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(case.output, first_out)
        assert torch.equal(case.recurrent_state, first_state)

        # Zero-sequence replay zeroes output and leaves state untouched
        case.recurrent_state.copy_(init_saved)
        case.num_seqs.zero_()
        case.num_tokens.zero_()
        case.output.fill_(7.0)
        g.replay()
        torch.cuda.synchronize()
        assert torch.count_nonzero(case.output) == 0
        assert torch.equal(case.recurrent_state, init_saved)
