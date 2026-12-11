"""SM89 and b12x verification tests for Kimi K3.1 attention operators.

Covers capability gates (including MXFP4 and SM120-only sparse MLA rejection on
SM89), dense MLA (FP8 decode, mixed BF16-Q/FP8-KV prefill, BF16 paged decode,
and CUDA graph replay), FP8 DSA indexer routes (paged_fused, paged_tiled,
packed_contiguous), row_topk, and varlen/batched attention (including Kimi
Vision non-contiguous strided QKV views, GQA, sliding window, sink bias,
eager_bf16, and CUDA graph replay).
"""

from __future__ import annotations

import gc

import pytest
import torch

from b12x.attention import (
    compressed_sparse_mla,
    dense_mla,
    dsa_indexer,
    row_topk,
    sparse_mla,
    varlen,
)
from b12x.attention.dsa_indexer.reference import (
    pack_index_k_cache_reference,
    paged_decode_logits_reference,
)
from b12x.preparation import PreparationSession, PreparedCall

FP8 = torch.float8_e4m3fn
QK_DIM = 576
VALUE_DIM = 512


def _require_sm89_or_b12x() -> torch.device:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")
    capability = torch.cuda.get_device_capability()
    if capability not in ((8, 9), (12, 0), (12, 1)):
        pytest.skip(f"requires SM89, SM120, or SM121; got {capability}")
    return torch.device("cuda", torch.cuda.current_device())


def _assert_dense_mla_matches(
    output: torch.Tensor,
    lse: torch.Tensor,
    ref_output: torch.Tensor,
    ref_lse: torch.Tensor,
) -> None:
    torch.cuda.synchronize()
    assert bool(torch.isfinite(output).all().item())
    assert bool(torch.isfinite(lse).all().item())
    cosine = torch.nn.functional.cosine_similarity(
        output.float().reshape(output.shape[0], -1),
        ref_output.float().reshape(ref_output.shape[0], -1),
        dim=1,
    )
    assert float(cosine.min().item()) > 0.999
    torch.testing.assert_close(output.float(), ref_output.float(), rtol=2e-2, atol=5e-4)
    torch.testing.assert_close(lse, ref_lse, rtol=2e-5, atol=2e-5)


def _reference_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool,
    window_size: tuple[int, int] = (-1, -1),
    attention_sink_bias: torch.Tensor | None = None,
    softmax_scale: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """FP64 reference for one sequence: q [Sq, Hq, D], k [Sk, Hkv, D], v [Sk, Hkv, Dv]."""
    sq, hq, d = q.shape
    sk, hkv, _ = k.shape
    ratio = hq // hkv
    scale = (d**-0.5) if softmax_scale is None else float(softmax_scale)
    k_rep = k.repeat_interleave(ratio, dim=1)
    v_rep = v.repeat_interleave(ratio, dim=1)
    scores = torch.einsum("qhd,khd->hqk", q.double(), k_rep.double()) * scale
    q_pos = torch.arange(sq, device=q.device)[:, None]
    k_pos = torch.arange(sk, device=q.device)[None, :]
    anchor = q_pos + (sk - sq)
    valid = torch.ones((sq, sk), dtype=torch.bool, device=q.device)
    if causal:
        valid = valid & (k_pos <= anchor)
    left, right = window_size
    if left >= 0:
        valid = valid & (k_pos >= anchor - left)
    if right >= 0:
        valid = valid & (k_pos <= anchor + right)
    scores = scores.masked_fill(~valid[None], float("-inf"))
    if attention_sink_bias is not None:
        sink = attention_sink_bias.double().view(hq, 1, 1).expand(hq, sq, 1)
        all_scores = torch.cat([scores, sink], dim=-1)
        lse = torch.logsumexp(all_scores, dim=-1)
        probs = torch.softmax(all_scores, dim=-1)[..., :sk]
    else:
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.softmax(scores, dim=-1)
        probs = torch.where(torch.isfinite(probs), probs, torch.zeros_like(probs))
    out = torch.einsum("hqk,khd->qhd", probs, v_rep.double())
    return out.float(), lse.float()


@torch.inference_mode()
def test_sm89_attention_capability_and_mxfp4_gates() -> None:
    device = _require_sm89_or_b12x()
    assert dense_mla.is_supported(device)
    assert dsa_indexer.is_supported(device)
    assert row_topk.is_supported(device)
    assert varlen.is_supported(device)
    if torch.cuda.get_device_capability(device) == (8, 9):
        assert not sparse_mla.is_supported(device)
        assert not compressed_sparse_mla.is_supported(device)
        with pytest.raises(ValueError, match="SM120\\+"):
            dsa_indexer.Caps(
                device=device,
                num_q_heads=32,
                max_q_rows=4,
                max_page_table_width=8,
                topk=512,
                cache_format="mxfp4",
            )


@torch.inference_mode()
@pytest.mark.parametrize(
    "q_dtype,kv_dtype,page_size,heads,partial_dtype",
    [
        (FP8, FP8, 1, 16, torch.float32),
        (torch.bfloat16, FP8, 1, 8, torch.float32),
        (torch.bfloat16, torch.bfloat16, 16, 8, torch.bfloat16),
    ],
)
def test_dense_mla_sm89_kimi31_fp8_bf16_and_cuda_graph(
    q_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    page_size: int,
    heads: int,
    partial_dtype: torch.dtype,
) -> None:
    device = _require_sm89_or_b12x()
    torch.manual_seed(20261212 + heads + page_size)
    rows = 3
    seqlens = [64, 129, 193]
    max_cache_tokens = 256
    width = (max_cache_tokens + page_size - 1) // page_size
    num_pages = width * rows + 8
    fp8_kv = kv_dtype == FP8

    caps = dense_mla.Caps(
        device=device,
        mode="decode",
        q_dtype=q_dtype,
        kv_dtype=kv_dtype,
        num_q_heads=heads,
        page_size=page_size,
        max_total_q=rows,
        max_batch=rows,
        max_cache_tokens=max_cache_tokens,
        max_page_table_width=width,
        num_cache_pages=num_pages,
        use_cuda_graph=True,
        partial_dtype=partial_dtype,
    )
    if q_dtype == FP8:
        q = (torch.randn(rows, heads, QK_DIM, device=device) * 4.0).to(FP8)
    else:
        q = (torch.randn(rows, heads, QK_DIM, device=device) * 0.2).to(torch.bfloat16)
    if fp8_kv:
        cache = (torch.randn(num_pages, page_size, QK_DIM, device=device) * 4.0).to(FP8)
        kv_scale = torch.tensor(0.05, dtype=torch.float32, device=device)
        q_scale = torch.tensor(0.05, dtype=torch.float32, device=device)
    else:
        cache = (torch.randn(num_pages, page_size, QK_DIM, device=device) * 0.2).to(torch.bfloat16)
        kv_scale = None
        q_scale = None

    page_table = torch.zeros(rows, width, dtype=torch.int32, device=device)
    for row_idx in range(rows):
        page_table[row_idx] = torch.arange(
            row_idx * width + 1, (row_idx + 1) * width + 1, dtype=torch.int32, device=device
        )
    cache_seqlens = torch.tensor(seqlens, dtype=torch.int32, device=device)
    cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32, device=device)
    output = torch.empty(rows, heads, VALUE_DIM, dtype=torch.bfloat16, device=device)

    bind_kwargs = dict(
        q=q,
        kv_cache=cache,
        output=output,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        kv_scale=kv_scale,
        q_scale=q_scale,
    )
    plan = dense_mla.plan(caps, invocation=dense_mla.invocation_from_tensors(caps, **bind_kwargs))

    def make_call(state):
        (spec,) = state.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(scratch=scratch, **bind_kwargs)
        state.prime(binding)
        return PreparedCall(run=lambda: state.run(binding), output=output, owners=(scratch, binding))

    with PreparationSession(device=device, autotune=False) as session:
        session.prepare((plan.request(name="kimi31-dense-mla", prepare_call=make_call),))
        (spec,) = plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = dense_mla.bind(plan, scratch=scratch, **bind_kwargs)

        actual, actual_lse = dense_mla.run(binding=binding)
        expected, expected_lse = dense_mla.reference(
            q,
            cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            kv_scale=kv_scale,
            q_scale=q_scale,
        )
        _assert_dense_mla_matches(actual, actual_lse, expected, expected_lse)

        # Graph capture and replay with refreshed queries and zero steady-state allocations.
        gc.collect()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            g_out, g_lse = dense_mla.run(binding=binding)
        session.freeze()

        if q_dtype == FP8:
            q.copy_((torch.randn(rows, heads, QK_DIM, device=device) * 4.0).to(FP8))
        else:
            q.copy_((torch.randn(rows, heads, QK_DIM, device=device) * 0.2).to(torch.bfloat16))
        output.fill_(float("nan"))
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before

        expected2, expected_lse2 = dense_mla.reference(
            q,
            cache,
            page_table,
            cache_seqlens,
            cu_seqlens_q,
            kv_scale=kv_scale,
            q_scale=q_scale,
        )
        _assert_dense_mla_matches(g_out, g_lse, expected2, expected_lse2)
        graph.reset()


@torch.inference_mode()
@pytest.mark.parametrize(
    "mode,route,q_rows,shared_table",
    [
        ("decode", "paged_fused", 2, False),
        ("decode", "paged_tiled", 4, False),
        ("prefill", "packed_contiguous", 64, True),
    ],
)
def test_dsa_indexer_sm89_kimi31_fp8_routes_and_cuda_graph(
    mode: str,
    route: str,
    q_rows: int,
    shared_table: bool,
) -> None:
    device = _require_sm89_or_b12x()
    assert dsa_indexer.is_supported(device)

    gen = torch.Generator(device="cpu").manual_seed(500 + q_rows)
    num_q_heads = 32
    topk = 2048
    page_size = 64
    width_blocks = 40  # 2560 tokens > topk=2048 so selection genuinely filters.
    total_pages = width_blocks if shared_table else width_blocks * q_rows
    total_tokens = total_pages * page_size

    k_raw = (torch.randn(total_tokens, 128, generator=gen) * 0.3).to(device)
    index_k_cache = pack_index_k_cache_reference(k_raw)
    q_fp8 = (torch.randn(q_rows, num_q_heads, 128, generator=gen) * 0.5).to(FP8).to(device)
    query_weights = (torch.randn(q_rows, num_q_heads, generator=gen) * 0.25 + 0.5).to(
        torch.float32
    ).to(device)

    if shared_table:
        base_table = torch.arange(width_blocks, dtype=torch.int32, device=device).unsqueeze(0)
        page_table = base_table.expand(q_rows, -1)
        cache_lengths = torch.arange(
            2100, 2100 + q_rows, dtype=torch.int32, device=device
        ).clamp_max(width_blocks * page_size)
        ref_table = base_table
        row_to_batch = torch.zeros(q_rows, dtype=torch.int32, device=device)
    else:
        page_table = torch.arange(total_pages, dtype=torch.int32, device=device).view(
            q_rows, width_blocks
        )
        cache_lengths = torch.tensor(
            [2100 + 73 * idx for idx in range(q_rows)], dtype=torch.int32, device=device
        ).clamp_max(width_blocks * page_size)
        ref_table = page_table
        row_to_batch = torch.arange(q_rows, dtype=torch.int32, device=device)

    output_indices = torch.full((q_rows, topk), -1, dtype=torch.int32, device=device)
    output_scores = torch.full((q_rows, topk), float("-inf"), dtype=torch.float32, device=device)

    caps = dsa_indexer.Caps(
        device=device,
        num_q_heads=num_q_heads,
        max_q_rows=q_rows,
        max_page_table_width=width_blocks,
        topk=topk,
        mode=mode,
        route=route,
    )
    tensors = dict(
        q_fp8=q_fp8,
        query_weights=query_weights,
        index_k_cache=index_k_cache,
        page_table=page_table,
        cache_lengths=cache_lengths,
        output_indices=output_indices,
        output_scores=output_scores,
    )
    plan = dsa_indexer.plan(caps, invocation=dsa_indexer.invocation_from_tensors(caps, **tensors))

    def make_call(state):
        layout_caps = state.layout.caps
        (spec,) = state.layout.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        runtime = state.bind(
            scratch=scratch,
            real_page_table=page_table,
            cache_seqlens_int32=cache_lengths,
            active_width=None,
            expected_num_q_heads=layout_caps.num_q_heads,
            shared_page_table=layout_caps.shared_page_table,
            output_physical_slots=layout_caps.output_physical_slots,
        )
        return PreparedCall(
            run=lambda: state.run(
                runtime,
                q_fp8=q_fp8,
                query_weights=query_weights,
                index_k_cache=index_k_cache,
                output_indices=output_indices,
                output_scores=output_scores,
            ),
            owners=(scratch,),
        )

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((plan.request(name=f"kimi31-dsa-{route}", prepare_call=make_call),))
        (spec,) = dsa_indexer.scratch_specs(plan, device=device)
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = dsa_indexer.bind(plan, scratch=scratch, **tensors)

        dsa_indexer.run(binding)
        torch.cuda.synchronize(device)

        ref_logits = paged_decode_logits_reference(
            q_fp8=q_fp8,
            weights=query_weights,
            index_k_cache=index_k_cache,
            real_page_table=ref_table,
            query_row_to_batch=row_to_batch,
            seqlens_per_query=cache_lengths,
        )
        for row in range(q_rows):
            seqlen = int(cache_lengths[row].item())
            expected_k = min(topk, seqlen)
            row_idx = output_indices[row, :expected_k]
            assert (row_idx >= 0).all() and (row_idx < seqlen).all()
            assert int(torch.unique(row_idx).numel()) == expected_k
            ref_top_vals, _ = torch.topk(ref_logits[row, :seqlen], expected_k)
            gathered_ref = ref_logits[row, row_idx.long()]
            # FP8 MMA accumulation matches FP32 reference within tight relative/abs tolerance.
            torch.testing.assert_close(
                gathered_ref.sort(descending=True).values,
                ref_top_vals,
                rtol=1e-4,
                atol=1e-4,
            )
            torch.testing.assert_close(
                output_scores[row, :expected_k], gathered_ref, rtol=1e-4, atol=1e-4
            )

        # Radix compaction does not order the selected entries. Check the
        # entire set of (ID, score) pairs on replay, including padded slots.
        eager_indices, order = output_indices.sort(dim=-1)
        eager_scores = output_scores.gather(-1, order)
        gc.collect()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            dsa_indexer.run(binding)
        session.freeze()

        output_indices.fill_(-1)
        output_scores.fill_(float("-inf"))
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before
        replay_indices, order = output_indices.sort(dim=-1)
        torch.testing.assert_close(replay_indices, eager_indices, rtol=0, atol=0)
        torch.testing.assert_close(output_scores.gather(-1, order), eager_scores, rtol=0, atol=0)
        graph.reset()


@torch.inference_mode()
def test_row_topk_sm89_kimi31_k2048_and_cuda_graph() -> None:
    device = _require_sm89_or_b12x()
    assert row_topk.is_supported(device)

    rows, width, topk = 4, 4096, 2048
    torch.manual_seed(606)
    scores = torch.randn(rows, width, dtype=torch.float32, device=device)
    lengths = torch.tensor([64, 2048, 3001, 4096], dtype=torch.int32, device=device)
    gather_table = (
        torch.arange(rows * width, dtype=torch.int32, device=device).view(rows, width) * 3 - 5
    )
    out_values = torch.empty(rows, topk, dtype=torch.float32, device=device)
    out_indices = torch.empty(rows, topk, dtype=torch.int32, device=device)

    query = row_topk.RowTopKQuery(rows=rows, width=width, topk=topk)
    plan = row_topk.plan(query, device=device)
    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(
            (
                plan.request(
                    name="kimi31-row-topk",
                    prepare_call=lambda state: PreparedCall(
                        run=lambda: state.run(scores, lengths, gather_table, out_values, out_indices)
                    ),
                ),
            )
        )
        binding = row_topk.bind(plan)
        binding.run(scores, lengths, gather_table, out_values, out_indices)
        torch.cuda.synchronize(device)

        for row in range(rows):
            n = int(lengths[row].item())
            k = min(topk, n)
            ref_vals, ref_pos = torch.topk(scores[row, :n], k)
            ref_ids = gather_table[row, ref_pos]
            got_vals, order = out_values[row, :k].sort(descending=True)
            got_ids = out_indices[row, :k][order]
            torch.testing.assert_close(got_vals, ref_vals, rtol=0, atol=0)
            torch.testing.assert_close(got_ids, ref_ids, rtol=0, atol=0)
            if k < topk:
                assert (out_indices[row, k:] == -1).all()
                assert torch.isneginf(out_values[row, k:]).all()

        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            binding.run(scores, lengths, gather_table, out_values, out_indices)
        session.freeze()

        eager_ids, order = out_indices.sort(dim=-1)
        eager_values = out_values.gather(-1, order)
        out_indices.fill_(0)
        out_values.zero_()
        graph.replay()
        torch.cuda.synchronize(device)
        replay_ids, order = out_indices.sort(dim=-1)
        torch.testing.assert_close(replay_ids, eager_ids, rtol=0, atol=0)
        torch.testing.assert_close(out_values.gather(-1, order), eager_values, rtol=0, atol=0)
        graph.reset()


@torch.inference_mode()
def test_varlen_sm89_kimi31_vision_strided_qkv_and_variants() -> None:
    device = _require_sm89_or_b12x()
    assert varlen.is_supported(device)

    # 1. Kimi K3.1 Vision layout: packed (patches, 3, local_heads, 128).unbind(1), causal=False.
    torch.manual_seed(707)
    patch_lengths = [16, 49, 130]
    total_patches = sum(patch_lengths)
    local_heads = 2
    head_dim = 128
    qkv = (torch.randn(total_patches, 3, local_heads, head_dim, device=device) * 0.25).to(
        torch.bfloat16
    )
    q, k, v = qkv.unbind(1)
    assert not q.is_contiguous()
    cu = torch.tensor(
        [0, *torch.tensor(patch_lengths).cumsum(0).tolist()], dtype=torch.int32, device=device
    )
    out = torch.empty((total_patches, local_heads, head_dim), dtype=torch.bfloat16, device=device)

    vision_plan = varlen.plan(
        q,
        k,
        v,
        cu,
        cu,
        max_seqlen_q=max(patch_lengths),
        max_seqlen_k=max(patch_lengths),
        causal=False,
    )

    def prep_vision(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(
            scratch=scratch,
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            out=out,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch,))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((vision_plan.request(name="kimi31-vision-varlen", prepare_call=prep_vision),))
        (spec,) = vision_plan.memory_requirements().scratch
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        varlen.run_out(q, k, v, cu, out=out, scratch=scratch, plan=vision_plan)
        torch.cuda.synchronize(device)

        offset = 0
        for length in patch_lengths:
            ref_out, _ = _reference_attention(
                q[offset : offset + length],
                k[offset : offset + length],
                v[offset : offset + length],
                causal=False,
            )
            torch.testing.assert_close(
                out[offset : offset + length].float(), ref_out, rtol=1e-2, atol=2e-2
            )
            offset += length

        # Capture and replay Kimi Vision varlen with refreshed QKV and zero allocations.
        gc.collect()
        graph = torch.cuda.CUDAGraph()
        with session.capture(), torch.cuda.graph(graph):
            varlen.run_out(q, k, v, cu, out=out, scratch=scratch, plan=vision_plan)
        session.freeze()

        qkv.normal_(0.0, 0.25)
        out.fill_(float("nan"))
        torch.cuda.synchronize(device)
        alloc_before = torch.cuda.memory_allocated(device)
        graph.replay()
        torch.cuda.synchronize(device)
        alloc_after = torch.cuda.memory_allocated(device)
        assert alloc_after == alloc_before

        offset = 0
        for length in patch_lengths:
            ref_out, _ = _reference_attention(
                q[offset : offset + length],
                k[offset : offset + length],
                v[offset : offset + length],
                causal=False,
            )
            torch.testing.assert_close(
                out[offset : offset + length].float(), ref_out, rtol=1e-2, atol=2e-2
            )
            offset += length
        graph.reset()

    # 2. Causal GQA (192/128) + sliding window + BF16 attention_sink_bias.
    q_lens = [37, 91]
    k_lens = [128, 160]
    qg = (torch.randn(sum(q_lens), 4, 192, device=device) * 0.25).to(torch.bfloat16)
    kg = (torch.randn(sum(k_lens), 2, 192, device=device) * 0.25).to(torch.bfloat16)
    vg = (torch.randn(sum(k_lens), 2, 128, device=device) * 0.25).to(torch.bfloat16)
    cu_q = torch.tensor([0, 37, 128], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 128, 288], dtype=torch.int32, device=device)
    sink = torch.tensor([-0.5, 0.25, 0.75, -0.25], dtype=torch.bfloat16, device=device)
    gqa_plan = varlen.plan(
        qg,
        kg,
        vg,
        cu_q,
        cu_k,
        max_seqlen_q=max(q_lens),
        max_seqlen_k=max(k_lens),
        causal=True,
        window_size=(32, 0),
        attention_sink_bias=sink,
    )

    def prep_gqa(state):
        (spec,) = state.scratch_plan.scratch_specs()
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = state.bind(
            scratch=scratch,
            q=qg,
            k=kg,
            v=vg,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            attention_sink_bias=sink,
        )
        return PreparedCall(run=lambda: state.run(binding), owners=(scratch,))

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare((gqa_plan.request(name="sm89-varlen-gqa-sink", prepare_call=prep_gqa),))
        (spec,) = gqa_plan.memory_requirements().scratch
        scratch = torch.empty(spec.shape, dtype=spec.dtype, device=device)
        binding = varlen.bind(
            gqa_plan,
            scratch=scratch,
            q=qg,
            k=kg,
            v=vg,
            cu_seqlens_q=cu_q,
            cu_seqlens_k=cu_k,
            attention_sink_bias=sink,
        )
        out_gqa, lse_gqa = varlen.run(binding)
        torch.cuda.synchronize(device)
        qs = ks = 0
        for ql, kl in zip(q_lens, k_lens, strict=True):
            ref_o, ref_lse = _reference_attention(
                qg[qs : qs + ql],
                kg[ks : ks + kl],
                vg[ks : ks + kl],
                causal=True,
                window_size=(32, 0),
                attention_sink_bias=sink,
            )
            torch.testing.assert_close(out_gqa[qs : qs + ql].float(), ref_o, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(lse_gqa[:, qs : qs + ql], ref_lse, rtol=1e-3, atol=3e-3)
            qs += ql
            ks += kl

    # 3. eager_bf16 two-pass mode + batched 4D causal GQA.
    qe = (torch.randn(80, 2, 128, device=device) * 0.25).to(torch.bfloat16)
    ke = (torch.randn(80, 2, 128, device=device) * 0.25).to(torch.bfloat16)
    ve = (torch.randn(80, 2, 128, device=device) * 0.25).to(torch.bfloat16)
    cu_e = torch.tensor([0, 32, 80], dtype=torch.int32, device=device)
    eager_plan = varlen.plan(
        qe, ke, ve, cu_e, cu_e, max_seqlen_q=48, max_seqlen_k=48, causal=False, math_mode="eager_bf16"
    )
    qb = (torch.randn(2, 65, 4, 128, device=device) * 0.25).to(torch.bfloat16)
    kb = (torch.randn(2, 97, 2, 128, device=device) * 0.25).to(torch.bfloat16)
    vb = (torch.randn(2, 97, 2, 128, device=device) * 0.25).to(torch.bfloat16)
    batched_plan = varlen.plan_batched(qb, kb, vb, causal=True)

    with PreparationSession(device=device, autotune=False, compile_workers=1) as session:
        session.prepare(
            (
                eager_plan.request(
                    name="sm89-varlen-eager-bf16",
                    prepare_call=lambda st: PreparedCall(run=lambda: None),
                ),
                batched_plan.request(
                    name="sm89-batched-gqa",
                    prepare_call=lambda st: PreparedCall(run=lambda: None),
                ),
            )
        )
        (spec_e,) = eager_plan.memory_requirements().scratch
        scratch_e = torch.empty(spec_e.shape, dtype=spec_e.dtype, device=device)
        out_e, lse_e = varlen.run(
            varlen.bind(eager_plan, scratch=scratch_e, q=qe, k=ke, v=ve, cu_seqlens_q=cu_e, cu_seqlens_k=cu_e)
        )
        (spec_b,) = batched_plan.memory_requirements().scratch
        scratch_b = torch.empty(spec_b.shape, dtype=spec_b.dtype, device=device)
        out_b, lse_b = varlen.run_batched(
            varlen.bind_batched(batched_plan, scratch=scratch_b, q=qb, k=kb, v=vb)
        )
        torch.cuda.synchronize(device)

        for start, end in ((0, 32), (32, 80)):
            ref_o, ref_lse = _reference_attention(
                qe[start:end], ke[start:end], ve[start:end], causal=False
            )
            torch.testing.assert_close(out_e[start:end].float(), ref_o, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(lse_e[:, start:end], ref_lse, rtol=1e-3, atol=3e-3)

        for b in range(2):
            ref_o, ref_lse = _reference_attention(qb[b], kb[b], vb[b], causal=True)
            torch.testing.assert_close(out_b[b].float(), ref_o, rtol=1e-2, atol=2e-2)
            torch.testing.assert_close(lse_b[b], ref_lse, rtol=1e-3, atol=3e-3)
