"""SM89 and b12x verification tests for Kimi K3.1 sequence operators.

Covers chunked KDA prefill (including strided QKV views, checkpoints, null
states, segment-parallel summarize/finalize, and CUDA graph replay), KDA
recurrent decode/verify/commit, and the SM89 cluster-launch gate on fused KDA
verification.
"""

from __future__ import annotations

import gc

import pytest
import torch

from b12x.preparation import PreparationSession, PreparedCall
from b12x.sequence import gdn_decode, kda_prefill, short_conv
from b12x.sequence.kda_prefill.reference import prefill_kda

HEAD_DIM = 128


def _require_sm89_or_b12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    capability = torch.cuda.get_device_capability()
    if capability not in ((8, 9), (12, 0), (12, 1)):
        pytest.skip(f"requires SM89, SM120, or SM121; got {capability}")
    return torch.device("cuda", torch.cuda.current_device())


def _rmse_ratio(reference: torch.Tensor, actual: torch.Tensor) -> float:
    delta = (reference.float() - actual.float()).flatten()
    base = reference.float().flatten()
    return float(delta.square().mean().sqrt() / (base.square().mean().sqrt() + 1e-8))


def _assert_kda_close(
    name: str,
    reference: torch.Tensor,
    actual: torch.Tensor,
    *,
    ratio: float = 2e-2,
    peak_ratio: float = 4e-2,
    exact_atol: float = 1e-6,
) -> None:
    assert torch.isfinite(actual.float()).all(), f"{name}: non-finite values"
    delta = (reference.float() - actual.float()).abs()
    if delta.max().item() <= exact_atol:
        return
    observed = _rmse_ratio(reference, actual)
    assert observed < ratio, f"{name}: rmse ratio {observed:.3e} >= {ratio}"
    rms = reference.float().square().mean().sqrt().item()
    peak = reference.float().abs().max().item()
    assert delta.max().item() <= peak_ratio * rms + 2**-6 * peak, f"{name}: peak error"


def _make_kda_prefill_case(
    *,
    lengths: list[int],
    heads: int,
    token_capacity: int,
    state_slots: int,
    device: torch.device,
    seed: int,
    initial: list[int],
    final: list[int],
    checkpoints: list[tuple[int, int]],
) -> dict[str, torch.Tensor | int | float]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    live_tokens = sum(lengths)
    num_seqs = len(lengths)
    assert live_tokens <= token_capacity

    def bf16(*shape: int, scale: float = 0.25) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    width = heads * HEAD_DIM
    mixed = bf16(token_capacity, 3 * width)
    q, k, v = (part.view(token_capacity, heads, HEAD_DIM) for part in mixed.split(width, dim=-1))
    raw_g = bf16(token_capacity, heads, HEAD_DIM, scale=1.0)
    raw_beta = bf16(token_capacity, heads, scale=1.0)
    A_log = (torch.randn(heads, generator=gen) * 0.1).to(device)
    dt_bias = (torch.randn(heads, HEAD_DIM, generator=gen) * 0.1).to(device)
    pool = (torch.randn(state_slots, heads, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).to(device)
    pool[0].zero_()

    cu = [0]
    for length in lengths:
        cu.append(cu[-1] + length)

    return {
        "mixed": mixed,
        "q": q,
        "k": k,
        "v": v,
        "raw_g": raw_g,
        "raw_beta": raw_beta,
        "A_log": A_log,
        "dt_bias": dt_bias,
        "pool": pool,
        "cu_seqlens": torch.tensor(cu, dtype=torch.int32, device=device),
        "initial": torch.tensor(initial, dtype=torch.int32, device=device),
        "final": torch.tensor(final, dtype=torch.int32, device=device),
        "checkpoint_offsets": torch.tensor([c[0] for c in checkpoints], dtype=torch.int32, device=device),
        "checkpoint_slots": torch.tensor([c[1] for c in checkpoints], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([num_seqs], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([live_tokens], dtype=torch.int32, device=device),
        "live_seqs": num_seqs,
        "live_tokens": live_tokens,
    }


@torch.inference_mode()
def test_kda_prefill_sm89_kimi31_packed_strided_checkpoints_and_cuda_graph() -> None:
    device = _require_sm89_or_b12x()
    assert kda_prefill.is_supported(device)

    heads = 4
    max_tokens = 160
    max_seqs = 4
    state_slots = 16
    first = _make_kda_prefill_case(
        lengths=[0, 17, 32, 65],
        heads=heads,
        token_capacity=max_tokens,
        state_slots=state_slots,
        device=device,
        seed=101,
        initial=[1, 0, 2, 3],
        final=[4, 5, 6, 7],
        checkpoints=[(0, 8), (16, 9), (32, 10), (32, 11)],
    )
    # Exercise non-contiguous Q/K/V views (mixed.split) and strided final_state_indices.
    assert not first["q"].is_contiguous()
    final_storage = torch.zeros((max_seqs, 2), dtype=torch.int32, device=device)
    final_storage[:, 0].copy_(first["final"])
    final_strided = final_storage[:, 0]
    assert not final_strided.is_contiguous()

    pool = first["pool"].clone()
    output = torch.full((max_tokens, heads, HEAD_DIM), float("nan"), dtype=torch.bfloat16, device=device)
    caps = kda_prefill.Caps(
        device=device,
        max_tokens=max_tokens,
        max_seqs=max_seqs,
        max_state_slots=state_slots,
        heads=heads,
        null_state_index=0,
        checkpoint_export=True,
    )
    inv = kda_prefill.invocation_from_tensors(
        A_log=first["A_log"],
        dt_bias=first["dt_bias"],
        initial_state_indices=first["initial"],
    )
    plan = kda_prefill.plan(caps, invocation=inv)

    def make_call(state):
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(
            _plan=plan,
            scratch=scratch,
            q=first["q"],
            k=first["k"],
            v=first["v"],
            raw_g=first["raw_g"],
            raw_beta=first["raw_beta"],
            A_log=first["A_log"],
            dt_bias=first["dt_bias"],
            recurrent_state=pool,
            cu_seqlens=first["cu_seqlens"],
            initial_state_indices=first["initial"],
            final_state_indices=final_strided,
            checkpoint_state_indices=first["checkpoint_slots"],
            checkpoint_offsets=first["checkpoint_offsets"],
            num_seqs=first["num_seqs"],
            num_tokens=first["num_tokens"],
            output=output,
        )
        return PreparedCall(
            run=lambda: state.run(binding, lower_bound=-5.0, scale=None, eps=1e-6),
            restore=lambda: pool.copy_(first["pool"]),
            owners=(scratch,),
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((plan.request(name="kimi31-kda-prefill", prepare_call=make_call),))
        scratch = torch.empty(
            plan.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        binding = kda_prefill.bind(
            plan,
            scratch=scratch,
            q=first["q"],
            k=first["k"],
            v=first["v"],
            raw_g=first["raw_g"],
            raw_beta=first["raw_beta"],
            A_log=first["A_log"],
            dt_bias=first["dt_bias"],
            recurrent_state=pool,
            cu_seqlens=first["cu_seqlens"],
            initial_state_indices=first["initial"],
            final_state_indices=final_strided,
            checkpoint_state_indices=first["checkpoint_slots"],
            checkpoint_offsets=first["checkpoint_offsets"],
            num_seqs=first["num_seqs"],
            num_tokens=first["num_tokens"],
            output=output,
        )

        pool.copy_(first["pool"])
        output.fill_(float("nan"))
        kda_prefill.run(binding, lower_bound=-5.0, eps=1e-6)
        torch.cuda.synchronize(device)

        ref_pool = first["pool"].clone()
        ref_out = prefill_kda(
            first["q"],
            first["k"],
            first["v"],
            first["raw_g"],
            first["raw_beta"],
            first["A_log"],
            first["dt_bias"],
            ref_pool,
            first["cu_seqlens"],
            first["initial"],
            first["final"],
            first["checkpoint_slots"],
            first["checkpoint_offsets"],
            first["live_seqs"],
            first["live_tokens"],
            lower_bound=-5.0,
            null_state_index=0,
        )
        live = int(first["live_tokens"])
        _assert_kda_close("kda_prefill_output", ref_out[:live], output[:live])
        assert torch.isnan(output[live:].float()).all()
        for slot in (4, 5, 6, 7, 9, 10, 11):
            _assert_kda_close(f"kda_prefill_state[{slot}]", ref_pool[slot], pool[slot], ratio=1e-2)
        # Checkpoint offset 0 must not overwrite slot 8; null slot 0 stays zero.
        torch.testing.assert_close(pool[8], first["pool"][8], rtol=0, atol=0)
        torch.testing.assert_close(pool[0], torch.zeros_like(pool[0]), rtol=0, atol=0)

        # Verify custom_op entry point used directly by Kimi K3.1 recipes.
        eager_out = output[:live].clone()
        eager_pool = pool.clone()
        pool.copy_(first["pool"])
        output.fill_(float("nan"))
        kda_prefill.kda_prefill_out(
            [
                first["q"],
                first["k"],
                first["v"],
                first["raw_g"],
                first["raw_beta"],
                first["A_log"],
                first["dt_bias"],
                first["cu_seqlens"],
                first["initial"],
                final_strided,
                first["checkpoint_slots"],
                first["checkpoint_offsets"],
                first["num_seqs"],
                first["num_tokens"],
            ],
            scratch,
            pool,
            output,
            plan.handle,
            -5.0,
            None,
            1e-6,
            None,
            None,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(output[:live], eager_out, rtol=0, atol=0)
        torch.testing.assert_close(pool, eager_pool, rtol=0, atol=0)

        # Capture and replay with refreshed device inputs and zero steady-state allocations.
        gc.collect()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            kda_prefill.run(binding, lower_bound=-5.0, eps=1e-6)
        session.freeze()

        second = _make_kda_prefill_case(
            lengths=[19, 16, 48],
            heads=heads,
            token_capacity=max_tokens,
            state_slots=state_slots,
            device=device,
            seed=202,
            initial=[2, 0, 3],
            final=[4, 5, 6],
            checkpoints=[(16, 9), (0, 10), (32, 11)],
        )
        first["mixed"].copy_(second["mixed"])
        first["raw_g"].copy_(second["raw_g"])
        first["raw_beta"].copy_(second["raw_beta"])
        first["A_log"].copy_(second["A_log"])
        first["dt_bias"].copy_(second["dt_bias"])
        first["cu_seqlens"].zero_()
        first["cu_seqlens"][:4].copy_(second["cu_seqlens"])
        first["initial"][:3].copy_(second["initial"])
        final_storage[:3, 0].copy_(second["final"])
        first["checkpoint_slots"][:3].copy_(second["checkpoint_slots"])
        first["checkpoint_offsets"][:3].copy_(second["checkpoint_offsets"])
        first["num_seqs"].fill_(3)
        first["num_tokens"].fill_(second["live_tokens"])
        pool.copy_(second["pool"])
        output.fill_(float("nan"))

        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before

        ref_pool2 = second["pool"].clone()
        ref_out2 = prefill_kda(
            second["q"],
            second["k"],
            second["v"],
            second["raw_g"],
            second["raw_beta"],
            second["A_log"],
            second["dt_bias"],
            ref_pool2,
            second["cu_seqlens"],
            second["initial"],
            second["final"],
            second["checkpoint_slots"],
            second["checkpoint_offsets"],
            second["live_seqs"],
            second["live_tokens"],
            lower_bound=-5.0,
            null_state_index=0,
        )
        live2 = int(second["live_tokens"])
        _assert_kda_close("kda_prefill_graph_output", ref_out2[:live2], output[:live2])
        for slot in (4, 5, 6, 9, 11):
            _assert_kda_close(f"kda_prefill_graph_state[{slot}]", ref_pool2[slot], pool[slot], ratio=1e-2)
        graph.reset()


@torch.inference_mode()
def test_kda_segment_sm89_summarize_finalize_matches_single_pass() -> None:
    device = _require_sm89_or_b12x()
    heads = 4
    seg_len = 48
    total_len = 2 * seg_len
    gen = torch.Generator(device="cpu").manual_seed(303)

    q = (torch.randn(total_len, heads, HEAD_DIM, generator=gen) * 0.25).to(torch.bfloat16).to(device)
    k = (torch.randn(total_len, heads, HEAD_DIM, generator=gen) * 0.25).to(torch.bfloat16).to(device)
    v = (torch.randn(total_len, heads, HEAD_DIM, generator=gen) * 0.25).to(torch.bfloat16).to(device)
    raw_g = torch.randn(total_len, heads, HEAD_DIM, generator=gen).to(torch.bfloat16).to(device)
    raw_beta = torch.randn(total_len, heads, generator=gen).to(torch.bfloat16).to(device)
    A_log = (torch.randn(heads, generator=gen) * 0.1).to(device)
    dt_bias = (torch.randn(heads, HEAD_DIM, generator=gen) * 0.1).to(device)
    init_state = (torch.randn(heads, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).to(device)

    # Single-pass reference over the full 96-token sequence.
    ref_pool = torch.zeros(3, heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device)
    ref_pool[1].copy_(init_state)
    ref_out = prefill_kda(
        q,
        k,
        v,
        raw_g,
        raw_beta,
        A_log,
        dt_bias,
        ref_pool,
        torch.tensor([0, total_len], dtype=torch.int32, device=device),
        torch.tensor([1], dtype=torch.int32, device=device),
        torch.tensor([2], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        torch.tensor([0], dtype=torch.int32, device=device),
        1,
        total_len,
        lower_bound=-5.0,
        null_state_index=0,
    )

    # Segment-parallel plan for one 48-token rank slice.
    caps = kda_prefill.Caps(
        device=device,
        max_tokens=seg_len,
        max_seqs=1,
        max_state_slots=8,
        heads=heads,
        null_state_index=0,
        checkpoint_export=False,
    )
    inv = kda_prefill.invocation_from_tensors(
        A_log=A_log,
        dt_bias=dt_bias,
        initial_state_indices=torch.tensor([0], dtype=torch.int32, device=device),
    )
    plan = kda_prefill.segment_plan(caps, invocation=inv)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((plan.request(name="kimi31-kda-seg", prepare_call=lambda _s: PreparedCall(run=lambda: None)),))
        scratch_bytes = plan.memory_requirements().scratch[0].nbytes
        scratch0 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
        scratch1 = torch.empty(scratch_bytes, dtype=torch.uint8, device=device)
        pool0 = torch.zeros(8, heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device)
        pool1 = torch.zeros(8, heads, HEAD_DIM, HEAD_DIM, dtype=torch.float32, device=device)
        eye = torch.eye(HEAD_DIM, dtype=torch.float32, device=device).unsqueeze(0).expand(heads, -1, -1)
        pool0[1].copy_(eye)
        pool1[1].copy_(eye)
        out0 = torch.empty(seg_len, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        out1 = torch.empty(seg_len, heads, HEAD_DIM, dtype=torch.bfloat16, device=device)
        cu = torch.tensor([0, seg_len], dtype=torch.int32, device=device)
        zero_ckpt = torch.tensor([0], dtype=torch.int32, device=device)
        num_seqs = torch.tensor([1], dtype=torch.int32, device=device)
        num_tokens = torch.tensor([seg_len], dtype=torch.int32, device=device)

        kda_prefill.segment_summarize(
            plan,
            q=q[:seg_len],
            k=k[:seg_len],
            v=v[:seg_len],
            raw_g=raw_g[:seg_len],
            raw_beta=raw_beta[:seg_len],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            checkpoint_state_indices=zero_ckpt,
            checkpoint_offsets=zero_ckpt,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            scratch=scratch0,
            pool=pool0,
            output=out0,
            lower_bound=-5.0,
            eps=1e-6,
        )
        kda_prefill.segment_summarize(
            plan,
            q=q[seg_len:],
            k=k[seg_len:],
            v=v[seg_len:],
            raw_g=raw_g[seg_len:],
            raw_beta=raw_beta[seg_len:],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            checkpoint_state_indices=zero_ckpt,
            checkpoint_offsets=zero_ckpt,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            scratch=scratch1,
            pool=pool1,
            output=out1,
            lower_bound=-5.0,
            eps=1e-6,
        )
        # Combine summaries across ranks: S_mid = S_in @ A_0 + B_0.
        s_mid = torch.matmul(init_state, pool0[2]) + pool0[3]
        pool0[4].copy_(init_state)
        pool1[4].copy_(s_mid)

        # Finalize with q=None, k=None to verify stashed scratch views.
        kda_prefill.segment_finalize(
            plan,
            v=v[:seg_len],
            raw_g=raw_g[:seg_len],
            raw_beta=raw_beta[:seg_len],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            checkpoint_state_indices=zero_ckpt,
            checkpoint_offsets=zero_ckpt,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            scratch=scratch0,
            pool=pool0,
            output=out0,
        )
        kda_prefill.segment_finalize(
            plan,
            v=v[seg_len:],
            raw_g=raw_g[seg_len:],
            raw_beta=raw_beta[seg_len:],
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu,
            checkpoint_state_indices=zero_ckpt,
            checkpoint_offsets=zero_ckpt,
            num_seqs=num_seqs,
            num_tokens=num_tokens,
            scratch=scratch1,
            pool=pool1,
            output=out1,
        )
        torch.cuda.synchronize(device)

        combined_out = torch.cat([out0, out1], dim=0)
        _assert_kda_close("kda_segment_output", ref_out, combined_out)
        _assert_kda_close("kda_segment_final_state", ref_pool[2], pool1[4], ratio=1e-2)


@torch.inference_mode()
def test_kda_decode_verify_commit_and_fused_verify_gate_on_sm89() -> None:
    device = _require_sm89_or_b12x()
    assert gdn_decode.is_supported(device)
    assert short_conv.is_supported(device)

    heads = 4
    width = heads * HEAD_DIM
    gen = torch.Generator(device="cpu").manual_seed(404)

    def rand_bf16(*shape: int, scale: float = 0.25) -> torch.Tensor:
        return (torch.randn(*shape, generator=gen) * scale).to(torch.bfloat16).to(device)

    # 1. Single-token KDA decode with null slot 0 + CUDA graph replay.
    dec_seqs = 2
    dec_slots = 4
    dec_caps = gdn_decode.Caps(
        device=device,
        max_tokens=dec_seqs,
        max_seqs=dec_seqs,
        max_state_slots=dec_slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=1,
        gate_activation="sigmoid",
        null_state_index=0,
        recover_speculative_state=False,
    )
    dec_tensors = {
        "mixed_qkv": rand_bf16(dec_seqs, 3 * width),
        "raw_g": rand_bf16(dec_seqs, heads, HEAD_DIM, scale=1.0),
        "raw_beta": rand_bf16(dec_seqs, heads, scale=1.0),
        "z": rand_bf16(dec_seqs, heads, HEAD_DIM, scale=0.5),
        "A_log": (torch.randn(heads, generator=gen) * 0.1).to(device),
        "dt_bias": (torch.randn(heads, HEAD_DIM, generator=gen) * 0.1).to(device),
        "norm_weight": (1.0 + torch.randn(HEAD_DIM, generator=gen) * 0.05).to(torch.bfloat16).to(device),
        "recurrent_state": (torch.randn(dec_slots, heads, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).to(device),
        "query_start_loc": torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        "num_accepted_tokens": torch.tensor([1, 1], dtype=torch.int32, device=device),
        "state_indices": torch.tensor([[1], [2]], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([2], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([2], dtype=torch.int32, device=device),
        "output": torch.empty(dec_seqs, heads, HEAD_DIM, dtype=torch.bfloat16, device=device),
    }
    dec_tensors["recurrent_state"][0].zero_()
    dec_plan = gdn_decode.plan(
        dec_caps, invocation=gdn_decode.invocation_from_tensors(dec_caps, **dec_tensors)
    )

    # 2. Multi-token KDA speculative verify + recovery commit.
    ver_seqs = 2
    ver_cols = 4
    ver_tokens = 5
    ver_slots = 12
    ver_caps = gdn_decode.Caps(
        device=device,
        max_tokens=ver_seqs * ver_cols,
        max_seqs=ver_seqs,
        max_state_slots=ver_slots,
        key_heads=heads,
        value_heads=heads,
        state_index_columns=ver_cols,
        gate_activation="sigmoid",
        null_state_index=0,
        recover_speculative_state=True,
    )
    ver_tensors = {
        "mixed_qkv": rand_bf16(ver_seqs * ver_cols, 3 * width),
        "raw_g": rand_bf16(ver_seqs * ver_cols, heads, HEAD_DIM, scale=1.0),
        "raw_beta": rand_bf16(ver_seqs * ver_cols, heads, scale=1.0),
        "z": rand_bf16(ver_seqs * ver_cols, heads, HEAD_DIM, scale=0.5),
        "A_log": dec_tensors["A_log"].clone(),
        "dt_bias": dec_tensors["dt_bias"].clone(),
        "norm_weight": dec_tensors["norm_weight"].clone(),
        "recurrent_state": (torch.randn(ver_slots, heads, HEAD_DIM, HEAD_DIM, generator=gen) * 0.1).to(device),
        "query_start_loc": torch.tensor([0, 3, 5], dtype=torch.int32, device=device),
        "num_accepted_tokens": torch.tensor([1, 1], dtype=torch.int32, device=device),
        "state_indices": torch.tensor([[1], [2]], dtype=torch.int32, device=device),
        "num_seqs": torch.tensor([2], dtype=torch.int32, device=device),
        "num_tokens": torch.tensor([ver_tokens], dtype=torch.int32, device=device),
        "output": torch.empty(ver_seqs * ver_cols, heads, HEAD_DIM, dtype=torch.bfloat16, device=device),
        "correction_cache": torch.zeros(ver_slots, heads, ver_cols, HEAD_DIM, dtype=torch.float32, device=device),
        "kg_cache": torch.zeros(ver_slots, heads, ver_cols, 2 * HEAD_DIM, dtype=torch.bfloat16, device=device),
    }
    ver_tensors["recurrent_state"][0].zero_()
    ver_plan = gdn_decode.plan(
        ver_caps, invocation=gdn_decode.invocation_from_tensors(ver_caps, **ver_tensors)
    )

    # 3. Companion short_conv plan to verify SM89 fused-verify gate.
    conv_state = torch.zeros(ver_slots, 3 * width, 3 + ver_cols, dtype=torch.bfloat16, device=device)
    conv_weight = rand_bf16(3 * width, 4)
    conv_x = rand_bf16(ver_seqs * ver_cols, 3 * width)
    conv_out = torch.empty_like(conv_x)
    conv_caps = short_conv.Caps(
        device=device,
        mode="decode",
        channels=3 * width,
        kernel_size=4,
        max_tokens=ver_seqs * ver_cols,
        max_seqs=ver_seqs,
        max_state_slots=ver_slots,
        max_speculative_tokens=ver_cols,
    )
    conv_args = dict(
        x=conv_x,
        conv_weight=conv_weight,
        query_start_loc=ver_tensors["query_start_loc"],
        state_slot_ids=torch.tensor([1, 2], dtype=torch.int64, device=device),
        state_is_fresh=torch.tensor([False, False], dtype=torch.bool, device=device),
        num_accepted_tokens=ver_tensors["num_accepted_tokens"],
        num_seqs=ver_tensors["num_seqs"],
        num_tokens=ver_tensors["num_tokens"],
        conv_state=conv_state,
        out=conv_out,
    )
    conv_plan = short_conv.plan(
        conv_caps, invocation=short_conv.invocation_from_tensors(**conv_args)
    )

    if torch.cuda.get_device_capability(device) == (8, 9):
        with pytest.raises(ValueError, match="cluster launch"):
            gdn_decode.plan_kda_fused_verify(
                ver_plan,
                conv_plan,
                conv_weight=conv_weight,
                norm_weight=ver_tensors["norm_weight"],
                conv_state=conv_state,
                decay_mode="kda",
            )

    def prep_kda(plan_obj, tensor_map):
        init_state = tensor_map["recurrent_state"].clone()

        def prepare_call(state):
            (spec,) = state.layout.scratch_specs()
            scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
            binding = state.bind_kda(_plan=plan_obj, scratch=scratch, **tensor_map)
            return PreparedCall(
                run=lambda: state.run(binding, lower_bound=-5.0, eps=1e-6),
                restore=lambda: tensor_map["recurrent_state"].copy_(init_state),
                owners=(scratch,),
            )

        return prepare_call

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(
            (
                dec_plan.request(name="kimi31-kda-decode", prepare_call=prep_kda(dec_plan, dec_tensors)),
                ver_plan.request(name="kimi31-kda-verify", prepare_call=prep_kda(ver_plan, ver_tensors)),
            )
        )

        # Decode correctness + CUDA graph replay.
        dec_scratch = torch.empty(
            dec_plan.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        dec_init = dec_tensors["recurrent_state"].clone()
        dec_ref_pool = dec_init.clone()
        dec_ref = gdn_decode.reference.decode_kda(
            dec_tensors["mixed_qkv"],
            dec_tensors["raw_g"],
            dec_tensors["raw_beta"],
            dec_tensors["z"],
            dec_tensors["A_log"],
            dec_tensors["dt_bias"],
            dec_tensors["norm_weight"],
            dec_ref_pool,
            dec_tensors["query_start_loc"],
            dec_tensors["num_accepted_tokens"],
            dec_tensors["state_indices"],
            dec_tensors["num_seqs"],
            dec_tensors["num_tokens"],
            heads=heads,
            lower_bound=-5.0,
            eps=1e-6,
            null_state_index=0,
        )
        dec_binding = gdn_decode.bind_kda(dec_plan, scratch=dec_scratch, **dec_tensors)
        dec_tensors["recurrent_state"].copy_(dec_init)
        gdn_decode.run_kda(dec_binding, lower_bound=-5.0, eps=1e-6)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dec_tensors["output"], dec_ref, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dec_tensors["recurrent_state"], dec_ref_pool, rtol=1e-4, atol=1e-4)

        dec_graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(dec_graph):
            gdn_decode.run_kda(dec_binding, lower_bound=-5.0, eps=1e-6)
        dec_tensors["recurrent_state"].copy_(dec_init)
        dec_tensors["output"].fill_(float("nan"))
        dec_graph.replay()
        torch.cuda.synchronize(device)
        torch.testing.assert_close(dec_tensors["output"], dec_ref, rtol=1e-2, atol=2e-2)
        torch.testing.assert_close(dec_tensors["recurrent_state"], dec_ref_pool, rtol=1e-4, atol=1e-4)
        dec_graph.reset()

        # Verify + commit recovery correctness.
        ver_scratch = torch.empty(
            ver_plan.memory_requirements().scratch[0].nbytes, dtype=torch.uint8, device=device
        )
        ver_init = ver_tensors["recurrent_state"].clone()
        ref_ver_pool = ver_init.clone()
        # Distinct per-token checkpoint slots for reference comparison:
        # seq 0 (len 3): source=1, writes [1, 3, 4]; seq 1 (len 2): source=2, writes [2, 5].
        ref_ver_indices = torch.tensor([[1, 3, 4, 6], [2, 5, 7, 8]], dtype=torch.int32, device=device)
        ver_ref = gdn_decode.reference.decode_kda(
            ver_tensors["mixed_qkv"],
            ver_tensors["raw_g"],
            ver_tensors["raw_beta"],
            ver_tensors["z"],
            ver_tensors["A_log"],
            ver_tensors["dt_bias"],
            ver_tensors["norm_weight"],
            ref_ver_pool,
            ver_tensors["query_start_loc"],
            ver_tensors["num_accepted_tokens"],
            ref_ver_indices,
            ver_tensors["num_seqs"],
            ver_tensors["num_tokens"],
            heads=heads,
            lower_bound=-5.0,
            eps=1e-6,
            null_state_index=0,
        )
        ver_binding = gdn_decode.bind_kda(ver_plan, scratch=ver_scratch, **ver_tensors)
        ver_tensors["recurrent_state"].copy_(ver_init)
        gdn_decode.run_kda(ver_binding, lower_bound=-5.0, eps=1e-6)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(
            ver_tensors["output"][:ver_tokens], ver_ref[:ver_tokens], rtol=1e-2, atol=2e-2
        )

        # Recover accepted lengths (3 for seq 0, 2 for seq 1) + boundary len 1 for seq 0.
        state_pool = ver_tensors["recurrent_state"]
        corr_cache = ver_tensors["correction_cache"]
        kg_cache = ver_tensors["kg_cache"]
        commit_binding = gdn_decode.bind_kda_commit(
            ver_plan,
            scratch=ver_scratch,
            state_base_addrs=torch.tensor([state_pool.data_ptr()], dtype=torch.int64, device=device),
            state_block_strides=torch.tensor([state_pool.stride(0)], dtype=torch.int64, device=device),
            correction_cache_base_addrs=torch.tensor([corr_cache.data_ptr()], dtype=torch.int64, device=device),
            correction_cache_block_strides=torch.tensor([corr_cache.stride(0)], dtype=torch.int64, device=device),
            kg_cache_base_addrs=torch.tensor([kg_cache.data_ptr()], dtype=torch.int64, device=device),
            kg_cache_block_strides=torch.tensor([kg_cache.stride(0)], dtype=torch.int64, device=device),
            A_log=ver_tensors["A_log"].unsqueeze(0),
            dt_bias=ver_tensors["dt_bias"].unsqueeze(0),
            state_indices=ver_tensors["state_indices"][:, 0],
            commit_lens=torch.tensor([3, 2], dtype=torch.int32, device=device),
            final_state_indices=torch.tensor([9, 10], dtype=torch.int32, device=device),
            boundary_state_indices=torch.tensor([11, 0], dtype=torch.int32, device=device),
            boundary_recovery_lens=torch.tensor([1, 0], dtype=torch.int32, device=device),
        )
        gdn_decode.run_kda_commit(commit_binding, lower_bound=-5.0)
        torch.cuda.synchronize(device)
        torch.testing.assert_close(state_pool[9], ref_ver_pool[4], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(state_pool[10], ref_ver_pool[5], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(state_pool[11], ref_ver_pool[1], rtol=2e-3, atol=2e-3)
        torch.testing.assert_close(state_pool[0], torch.zeros_like(state_pool[0]), rtol=0, atol=0)
