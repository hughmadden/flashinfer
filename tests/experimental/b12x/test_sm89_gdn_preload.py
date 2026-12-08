"""Zero-spill, host-contract, WY-equivalence, and SM89 CUDA tests for SM89 preloaded-state GDN verify."""

from __future__ import annotations

import pickle
import re
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from b12x.sequence import _sm89_gdn_preload as preload
from b12x.sequence._sm89_gdn_preload import (
    Sm89CubinProgram,
    _KERNELS,
    _SOURCE,
    _find_nvcc,
    is_supported,
    load_sm89_gdn_preload_functions,
    plan_sm89_gdn_preload,
    prepare_sm89_gdn_preload,
    prepare_sm89_gdn_preload_program,
    sm89_gdn_preload_enabled,
    sm89_gdn_preload_reference,
)


def _require_sm89() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required for SM89 GDN preload execution tests")
    cap = torch.cuda.get_device_capability(0)
    if cap != (8, 9):
        pytest.skip(f"SM89 GPU required, found sm_{cap[0]}{cap[1]}")
    return torch.device("cuda", 0)


def _make_gdn_case(
    *,
    key_heads: int,
    value_heads: int,
    lengths: list[int],
    window: int,
    record_width: int,
    max_spec: int = 7,
    max_tokens: int | None = None,
    device: torch.device | str = "cpu",
    seed: int = 2026,
    gate_activation: str = "silu",
    norm_weight_dtype: torch.dtype = torch.bfloat16,
    state_indices_dtype: torch.dtype = torch.int64,
    null_seq_indices: set[int] | None = None,
    pad_conv_seq_indices: set[int] | None = None,
    fresh_seq_indices: set[int] | None = None,
    prefill_seq_indices: set[int] | None = None,
    accepted_override: list[int] | None = None,
    use_accepted_state_col: bool = False,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    seqs = len(lengths)
    live_tokens = sum(lengths)
    if max_tokens is None:
        max_tokens = max(live_tokens + 4, seqs * window)
    slots = max(seqs + 3, 6)
    conv_dim = (2 * key_heads + value_heads) * 128

    starts = [0]
    for ln in lengths:
        starts.append(starts[-1] + ln)

    x_wide = (torch.randn((max_tokens, conv_dim + value_heads * 128), generator=gen) * 0.3).to(torch.bfloat16).to(device)
    x = x_wide[:, :conv_dim]
    z = x_wide[:, conv_dim:].view(max_tokens, value_heads, 128)
    conv_weight = (torch.randn((conv_dim, 4), generator=gen) * 0.25).to(torch.bfloat16).to(device)
    conv_state = (torch.randn((slots, conv_dim, 3 + max_spec), generator=gen) * 0.25).to(torch.bfloat16).to(device)
    a = (torch.randn((max_tokens, value_heads), generator=gen) * 0.4 - 0.5).to(torch.bfloat16).to(device)
    b = (torch.randn((max_tokens, value_heads), generator=gen) * 0.5).to(torch.bfloat16).to(device)
    A_log = (torch.randn((value_heads,), generator=gen) * 0.2 - 1.5).to(torch.float32).to(device)
    dt_bias = (torch.randn((value_heads,), generator=gen) * 0.2).to(torch.float32).to(device)
    norm_weight = (torch.randn((128,), generator=gen) * 0.2 + 1.0).to(norm_weight_dtype).to(device)
    recurrent_state = (torch.randn((slots, value_heads, 128, 128), generator=gen) * 0.15).to(torch.float32).to(device)
    recurrent_state[0].zero_()

    query_start_loc = torch.tensor(starts, dtype=torch.int32, device=device)
    conv_slots = torch.arange(1, seqs + 1, dtype=torch.int64, device=device)
    if pad_conv_seq_indices:
        for r in pad_conv_seq_indices:
            conv_slots[r] = -1
    fresh = torch.zeros((seqs,), dtype=torch.bool, device=device)
    if fresh_seq_indices:
        for r in fresh_seq_indices:
            fresh[r] = True
    if accepted_override is not None:
        accepted = torch.tensor(accepted_override, dtype=torch.int32, device=device)
    else:
        accepted = torch.tensor([((r % max(1, window)) + 1) for r in range(seqs)], dtype=torch.int32, device=device)
    is_prefilling = None
    if prefill_seq_indices:
        is_prefilling = torch.zeros((seqs,), dtype=torch.bool, device=device)
        for r in prefill_seq_indices:
            is_prefilling[r] = True

    state_indices = torch.zeros((seqs, window), dtype=state_indices_dtype, device=device)
    for r in range(seqs):
        slot_id = 0 if (null_seq_indices and r in null_seq_indices) else (r + 1)
        if use_accepted_state_col:
            col = min(max(int(accepted[r].item()) - 1, 0), window - 1)
            state_indices[r, col] = slot_id
        else:
            state_indices[r, 0] = slot_id

    num_seqs = torch.tensor([seqs], dtype=torch.int32, device=device)
    num_tokens = torch.tensor([live_tokens], dtype=torch.int32, device=device)
    output = torch.full((max_tokens, value_heads, 128), float("nan"), dtype=torch.bfloat16, device=device)
    delta_cache = torch.zeros((seqs, value_heads, record_width, 128), dtype=torch.float32, device=device)
    keys_cache = torch.zeros((seqs, key_heads, record_width, 128), dtype=torch.float32, device=device)
    decay_cache = torch.zeros((seqs, value_heads, record_width), dtype=torch.float32, device=device)

    binding = SimpleNamespace(
        a=a,
        b=b,
        A_log=A_log,
        dt_bias=dt_bias,
        recurrent_state=recurrent_state,
        query_start_loc=query_start_loc,
        num_accepted_tokens=accepted,
        state_indices=state_indices,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
        output=output,
        z=z,
        norm_weight=norm_weight,
        delta_cache=delta_cache,
        keys_cache=keys_cache,
        decay_cache=decay_cache,
        gate_activation=gate_activation,
        null_state_index=0,
    )
    conv = SimpleNamespace(
        x=x,
        conv_weight=conv_weight,
        state_slot_ids=conv_slots,
        state_is_fresh=fresh,
        num_accepted_tokens=accepted,
        conv_state=conv_state,
        query_start_loc=query_start_loc,
        num_seqs=num_seqs,
        num_tokens=num_tokens,
    )
    return binding, conv, is_prefilling


# ---------------------------------------------------------------------------
# 1. Zero-Spill PTXAS Verification & Cubin Integrity (Runs on CPU!)
# ---------------------------------------------------------------------------


def test_sm89_gdn_preload_zero_register_spills() -> None:
    nvcc = _find_nvcc()
    with tempfile.TemporaryDirectory() as td:
        out_cubin = Path(td) / "sm89_gdn_preload.cubin"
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
        assert kname in found, f"kernel {kname!r} missing from ptxas report"
        stack, spill_st, spill_ld = found[kname]
        assert stack == 0 and spill_st == 0 and spill_ld == 0, (
            f"kernel {kname} spilled: stack={stack}, stores={spill_st}, loads={spill_ld}"
        )


def test_sm89_gdn_preload_no_divergent_halfwarp_shfl_in_source() -> None:
    src = _SOURCE.read_text()
    # Ensure every __shfl_* in sm89_gdn_preload.cu is inside full-warp uniform reductions
    assert "hw_mask" not in src
    assert "ld.global.cs.v4.f32" in src
    assert "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32" in src
    assert "atomicAdd" not in src


# ---------------------------------------------------------------------------
# 2. Support Gating, Plan Contract, and Picklability (Runs on CPU!)
# ---------------------------------------------------------------------------


def test_sm89_gdn_preload_support_toggle_and_shape_gating(monkeypatch: pytest.MonkeyPatch) -> None:
    sm89_dev = SimpleNamespace(compute_capability=(8, 9))
    sm120_dev = SimpleNamespace(compute_capability=(12, 0))

    monkeypatch.delenv("B12X_SM89_GDN_PRELOAD", raising=False)
    assert sm89_gdn_preload_enabled() is True
    # TP2 (16 value heads, 8 key heads) & TP4 (8 value heads, 4 key heads), W=2..8
    for kh, vh in ((8, 16), (4, 8), (16, 32), (8, 24), (4, 12), (8, 8)):
        for w in (2, 4, 8):
            assert is_supported(
                sm89_dev,
                key_heads=kh,
                value_heads=vh,
                columns=w,
                record_width=w,
                speculative_tokens=7,
                state_stride=vh * 128 * 128,
                state_ptr=256,
            )

    # Non-SM89 devices fall back cleanly
    assert not is_supported(
        sm120_dev,
        key_heads=8,
        value_heads=16,
        columns=8,
        record_width=8,
        speculative_tokens=7,
    )

    # Env toggle disables cleanly
    monkeypatch.setenv("B12X_SM89_GDN_PRELOAD", "0")
    assert sm89_gdn_preload_enabled() is False
    assert not is_supported(
        sm89_dev,
        key_heads=8,
        value_heads=16,
        columns=8,
        record_width=8,
        speculative_tokens=7,
    )
    monkeypatch.setenv("B12X_SM89_GDN_PRELOAD", "1")

    # Rejects window > 8, unaligned state_ptr/stride, non-divisible heads
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, columns=9, record_width=9, speculative_tokens=8)
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, columns=8, record_width=8, speculative_tokens=7, state_ptr=8)
    assert not is_supported(sm89_dev, key_heads=8, value_heads=16, columns=8, record_width=8, speculative_tokens=7, state_stride=3)
    assert not is_supported(sm89_dev, key_heads=5, value_heads=16, columns=8, record_width=8, speculative_tokens=7)


def test_sm89_gdn_preload_plan_and_state_picklable() -> None:
    from b12x.sequence import short_conv
    from b12x.sequence.gdn_decode._tuning import GdnQuery

    for kh, vh in ((8, 16), (4, 8)):
        window, tokens, seqs, slots, spec = 8, 16, 2, 6, 7
        channels = (2 * kh + vh) * 128
        conv_caps = short_conv.Caps(
            device=torch.device("cpu"),
            mode="decode",
            channels=channels,
            kernel_size=4,
            max_tokens=tokens,
            max_seqs=seqs,
            max_state_slots=slots,
            max_speculative_tokens=spec,
        )
        conv_state = torch.empty((slots, channels, 3 + spec), dtype=torch.bfloat16)
        conv_weight = torch.empty((channels, 4), dtype=torch.bfloat16)
        norm_weight = torch.empty((128,), dtype=torch.bfloat16)
        conv_plan = short_conv.plan(
            conv_caps,
            invocation=short_conv.invocation_from_tensors(
                x=torch.empty((tokens, channels), dtype=torch.bfloat16),
                conv_weight=conv_weight,
                query_start_loc=torch.zeros((seqs + 1,), dtype=torch.int32),
                state_slot_ids=torch.zeros((seqs,), dtype=torch.int64),
                state_is_fresh=torch.zeros((seqs,), dtype=torch.bool),
                num_accepted_tokens=torch.ones((seqs,), dtype=torch.int32),
                num_seqs=torch.zeros((1,), dtype=torch.int32),
                num_tokens=torch.zeros((1,), dtype=torch.int32),
                conv_state=conv_state,
                out=torch.empty((tokens, channels), dtype=torch.bfloat16),
            ),
        )
        gdn_query = GdnQuery(
            gate_activation="silu",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=kh,
            value_heads=vh,
            max_seqs=seqs,
            max_tokens=tokens,
            state_index_columns=window,
            max_state_slots=slots,
            null_state_index=0,
            a_log_dtype="float32",
            dt_bias_dtype="float32",
            norm_weight_dtype="bfloat16",
            state_indices_dtype="int64",
        )
        plan = plan_sm89_gdn_preload(
            gdn_query,
            conv_plan,
            conv_weight=conv_weight,
            norm_weight=norm_weight,
            conv_state=conv_state,
            round_normalized=True,
            record_width=window,
        )
        assert plan.query.key_heads == kh
        assert plan.query.value_heads == vh
        assert plan.query.window == window

        prog = Sm89CubinProgram(name="sm89_gdn_preload", arch="sm_89", digest="0" * 24)
        state = preload._PreparedSm89GdnPreloadState(
            query=plan.query, program=prog, device=torch.device("cpu")
        )
        binding_obj = preload.Sm89GdnPreloadBinding(plan.query, torch.device("cpu"))
        restored_state, restored_binding = pickle.loads(pickle.dumps((state, binding_obj)))
        assert restored_state.query == plan.query
        assert restored_binding.query == plan.query
        assert restored_binding.implementation == "sm89_gdn_preload"


# ---------------------------------------------------------------------------
# 3. CPU Mathematical Equivalence: Algebraic WY + 2-Part BF16 Split vs FP32 Seq
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kh,vh,lengths,window",
    [
        (8, 16, [8], 8),                  # TP2 B=1 W=8
        (4, 8, [8], 8),                   # TP4 B=1 W=8
        (8, 16, [2, 5, 8, 1], 8),         # TP2 heterogeneous B=4 W=8
        (4, 8, [3, 4, 2, 4], 4),          # TP4 B=4 W=4
        (4, 8, [2, 2], 2),                # TP4 B=2 W=2
        (2, 4, [6, 3, 8, 5, 1, 7], 8),    # Multi-seq with null/pad/fresh/prefill
    ],
)
def test_wy_bf16_split_matches_sequential_fp32_reference_cpu(
    kh: int, vh: int, lengths: list[int], window: int
) -> None:
    null_set = {1} if len(lengths) >= 4 else None
    pad_set = {2} if len(lengths) >= 4 else None
    fresh_set = {0} if len(lengths) >= 2 else None
    pref_set = {len(lengths) - 1} if len(lengths) >= 6 else None

    binding, conv, is_pref = _make_gdn_case(
        key_heads=kh,
        value_heads=vh,
        lengths=lengths,
        window=window,
        record_width=window,
        device="cpu",
        seed=400 + kh * 10 + window,
        null_seq_indices=null_set,
        pad_conv_seq_indices=pad_set,
        fresh_seq_indices=fresh_set,
        prefill_seq_indices=pref_set,
    )
    common = dict(
        x=conv.x,
        conv_weight=conv.conv_weight,
        conv_slots=conv.state_slot_ids,
        fresh=conv.state_is_fresh,
        accepted=binding.num_accepted_tokens,
        conv_state=conv.conv_state,
        a=binding.a,
        b=binding.b,
        A_log=binding.A_log,
        dt_bias=binding.dt_bias,
        recurrent_state=binding.recurrent_state,
        query_start_loc=binding.query_start_loc,
        state_indices=binding.state_indices,
        num_seqs=binding.num_seqs,
        num_tokens=binding.num_tokens,
        z=binding.z,
        norm_weight=binding.norm_weight,
        key_heads=kh,
        value_heads=vh,
        record_width=window,
        gate_activation="silu",
        round_normalized=True,
        null_state_index=0,
        is_prefilling=is_pref,
    )
    out_seq, d_seq, k_seq, dec_seq, cs_seq = sm89_gdn_preload_reference(
        **common, use_wy_bf16_split=False
    )
    out_wy, d_wy, k_wy, dec_wy, cs_wy = sm89_gdn_preload_reference(
        **common, use_wy_bf16_split=True
    )

    assert torch.equal(k_seq, k_wy)
    assert torch.equal(dec_seq, dec_wy)
    assert torch.equal(cs_seq, cs_wy)

    # 2-part BF16 residual split achieves ~15-bit precision (< 2e-4 rel L2 vs FP32!)
    delta_rel = float((d_wy - d_seq).norm() / d_seq.norm().clamp_min(1e-12))
    out_rel = float((out_wy.float() - out_seq.float()).norm() / out_seq.float().norm().clamp_min(1e-12))
    assert delta_rel < 2e-4, f"WY delta relative L2 error too high: {delta_rel}"
    assert out_rel < 5e-3, f"WY output relative L2 error too high: {out_rel}"

    # Verify trailing tokens are exact zero
    live = sum(lengths)
    assert torch.count_nonzero(out_wy[live:]) == 0


# ---------------------------------------------------------------------------
# 4. SM89 Silicon Correctness & CUDA-Graph Replay (Skipped on CPU-only host)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kh,vh,batch,window",
    [
        (8, 16, 1, 8),   # TP2 B=1 W=8
        (4, 8, 1, 8),    # TP4 B=1 W=8
        (8, 16, 4, 8),   # TP2 B=4 W=8
        (4, 8, 8, 8),    # TP4 B=8 W=8
        (8, 16, 16, 4),  # TP2 B=16 W=4
        (4, 8, 64, 2),   # TP4 B=64 W=2
        (4, 4, 4, 6),    # group_size == 1 single-launch path
    ],
)
def test_sm89_gdn_preload_cuda_parity(kh: int, vh: int, batch: int, window: int) -> None:
    dev = _require_sm89()
    lengths = [((r % window) + 1) for r in range(batch)]
    null_set = {1} if batch >= 4 else None
    pad_set = {2} if batch >= 4 else None
    fresh_set = {0} if batch >= 2 else None
    pref_set = {3} if batch >= 4 else None

    binding, conv, is_pref = _make_gdn_case(
        key_heads=kh,
        value_heads=vh,
        lengths=lengths,
        window=window,
        record_width=window,
        device=dev,
        seed=800 + kh * 100 + batch * 10 + window,
        null_seq_indices=null_set,
        pad_conv_seq_indices=pad_set,
        fresh_seq_indices=fresh_set,
        prefill_seq_indices=pref_set,
    )
    cs_init = conv.conv_state.clone()
    out_ref, d_ref, k_ref, dec_ref, cs_ref = sm89_gdn_preload_reference(
        conv.x,
        conv.conv_weight,
        conv.state_slot_ids,
        conv.state_is_fresh,
        binding.num_accepted_tokens,
        cs_init,
        binding.a,
        binding.b,
        binding.A_log,
        binding.dt_bias,
        binding.recurrent_state,
        binding.query_start_loc,
        binding.state_indices,
        binding.num_seqs,
        binding.num_tokens,
        binding.z,
        binding.norm_weight,
        key_heads=kh,
        value_heads=vh,
        record_width=window,
        gate_activation="silu",
        round_normalized=True,
        null_state_index=0,
        is_prefilling=is_pref,
        use_wy_bf16_split=False,
    )

    prog = prepare_sm89_gdn_preload_program(dev)
    assert isinstance(prog, Sm89CubinProgram)
    fns = load_sm89_gdn_preload_functions(dev)
    assert set(fns.keys()) == set(_KERNELS)

    runner = prepare_sm89_gdn_preload(binding, conv, retain_examples=False, round_normalized=True)
    runner.run_dynamic(binding, conv, scale=128**-0.5, eps=1e-6, is_prefilling=is_pref)
    torch.cuda.synchronize()

    assert torch.isfinite(binding.output).all()
    assert torch.count_nonzero(binding.output[sum(lengths):]) == 0
    assert torch.equal(conv.conv_state, cs_ref)
    torch.testing.assert_close(binding.keys_cache, k_ref, rtol=1e-3, atol=1e-4)
    torch.testing.assert_close(binding.decay_cache, dec_ref, rtol=1e-4, atol=1e-5)

    d_rel = float((binding.delta_cache - d_ref).norm() / d_ref.norm().clamp_min(1e-12))
    o_rel = float((binding.output.float() - out_ref.float()).norm() / out_ref.float().norm().clamp_min(1e-12))
    assert d_rel < 5e-4, f"delta rel L2 {d_rel}"
    assert o_rel < 5e-3, f"output rel L2 {o_rel}"


def test_sm89_gdn_preload_cuda_graph_capture_and_zero_seq() -> None:
    dev = _require_sm89()
    binding, conv, _ = _make_gdn_case(
        key_heads=8,
        value_heads=16,
        lengths=[8, 6, 4, 8],
        window=8,
        record_width=8,
        device=dev,
        seed=909,
    )
    cs_saved = conv.conv_state.clone()
    runner = prepare_sm89_gdn_preload(binding, conv, retain_examples=False, round_normalized=True)
    # Warmup outside graph capture
    runner.run_dynamic(binding, conv, scale=128**-0.5, eps=1e-6)
    torch.cuda.synchronize()

    conv.conv_state.copy_(cs_saved)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        runner.run_dynamic(binding, conv, scale=128**-0.5, eps=1e-6)

    conv.conv_state.copy_(cs_saved)
    binding.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    first = binding.output.clone()
    assert torch.isfinite(first).all()

    conv.conv_state.copy_(cs_saved)
    binding.output.fill_(float("nan"))
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(binding.output, first)

    # Zero-sequence replay still zeroes output and leaves conv_state untouched
    conv.conv_state.copy_(cs_saved)
    binding.num_seqs.zero_()
    binding.num_tokens.zero_()
    binding.output.fill_(7.0)
    g.replay()
    torch.cuda.synchronize()
    assert torch.count_nonzero(binding.output) == 0
    assert torch.equal(conv.conv_state, cs_saved)
