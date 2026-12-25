"""CPU unit tests for Ling-3.3-flash (bailing_moe_v3_vl) b12x ops.

Verifies exact numerical parity against ``modeling_bailing_moe_v3_3.py`` for:
1. Bailing 3D interleaved MRoPE (``b12x.attention.mla_mrope``)
2. Bailing C4 weighted CSA indexer pooling & query quantization
   (``b12x.attention.dsa_indexer.bailing_pool``)
3. Group-limited top-k routing (``n_group=8, topk_group=4, E=512, top_k=8``)
   and ``RouteTopKInvocation`` / ``ROUTE_TUNING`` contracts
4. 512-expert and ``swiglu_clamp_after_silu=True`` audit fixes across ``b12x.moe``
5. Triton kernel import/signature sanity checks
"""

from __future__ import annotations

import inspect

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton


# ---------------------------------------------------------------------------
# Exact reference helpers transcribed from modeling_bailing_moe_v3_3.py
# ---------------------------------------------------------------------------


def _hf_apply_video_rope(
    cos: torch.Tensor, sin: torch.Tensor, mrope_section: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``BailingMoeV3VLRotaryEmbedding.apply_video_rope``."""
    section = list(mrope_section)
    section = [section[0], section[1] + section[2]]
    section = section * 2
    section = section[::-1]

    index = 0
    result_cos = []
    result_sin = []
    for i, sec in enumerate(section):
        if i % 2 == 0:
            for j in range(sec):
                row = 1 if j % 2 == 0 else 2
                result_cos.append(cos[row, ..., index : index + 1])
                result_sin.append(sin[row, ..., index : index + 1])
                index += 1
        else:
            result_cos.append(cos[0, ..., index : index + sec])
            result_sin.append(sin[0, ..., index : index + sec])
            index += sec
    return torch.cat(result_cos, dim=-1), torch.cat(result_sin, dim=-1)


def _hf_rotary_embedding(
    position_ids_3d: torch.Tensor,
    inv_freq: torch.Tensor,
    mrope_section: list[int],
    dtype: torch.dtype,
    attention_scaling: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``BailingMoeV3VLRotaryEmbedding.forward`` for ``[3, B, T]``."""
    inv_freq_expanded = (
        inv_freq[None, None, :, None]
        .float()
        .expand(3, position_ids_3d.shape[1], -1, 1)
    )
    position_ids_expanded = position_ids_3d[:, :, None, :].float()
    freqs = (inv_freq_expanded @ position_ids_expanded).transpose(2, 3)
    emb = torch.cat((freqs, freqs), dim=-1)
    cos = emb.cos() * attention_scaling
    sin = emb.sin() * attention_scaling
    cos, sin = _hf_apply_video_rope(cos, sin, mrope_section)
    return cos.to(dtype=dtype), sin.to(dtype=dtype)


def _hf_apply_rotary_pos_emb_interleave(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``apply_rotary_pos_emb_interleave`` (unsqueeze_dim=1)."""
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)

    def rotate_pairs(x: torch.Tensor) -> torch.Tensor:
        half_dim = x.shape[-1] // 2
        x_pairs = x.reshape(*x.shape[:-1], half_dim, 2)
        x_even, x_odd = x_pairs.unbind(dim=-1)
        pair_cos = cos[..., :half_dim]
        pair_sin = sin[..., :half_dim]
        return torch.stack(
            (
                x_even * pair_cos - x_odd * pair_sin,
                x_odd * pair_cos + x_even * pair_sin,
            ),
            dim=-1,
        ).flatten(-2)

    return rotate_pairs(q), rotate_pairs(k)


def _hf_bailing_csa_indexer_pool_and_scores(
    *,
    q_raw: torch.Tensor,  # [T, 32, 128] bf16
    k_raw: torch.Tensor,  # [T, 128] bf16
    gate_raw: torch.Tensor,  # [T, 128] bf16
    ape: torch.Tensor,  # [4, 128] bf16
    weights_raw: torch.Tensor,  # [T, 32] fp32
    k_norm: nn.LayerNorm,
    positions_3d: torch.Tensor,  # [3, T] int64
    inv_freq: torch.Tensor,  # [32] fp32
    mrope_section: list[int] = (8, 12, 12),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact replica of ``BailingCSAIndexer`` key pooling, query rotation, and scores."""
    T = q_raw.shape[0]
    ratio = 4
    rotary_dim = 64
    cos, sin = _hf_rotary_embedding(
        positions_3d[:, None, :], inv_freq, list(mrope_section), dtype=torch.bfloat16
    )  # [1, T, 64]

    def rotate(x: torch.Tensor, c: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        rot, rest = x[..., :rotary_dim], x[..., rotary_dim:]
        rot, _ = _hf_apply_rotary_pos_emb_interleave(rot, rot, c, s)
        return torch.cat((rot, rest), dim=-1)

    # Rotate queries: [1, 32, T, 128]
    q_bhtd = q_raw.transpose(0, 1).unsqueeze(0)
    q_rot = rotate(q_bhtd, cos, sin)[0].transpose(0, 1)  # [T, 32, 128]

    # Pool complete 4-token blocks
    num_blocks = T // ratio
    stop = num_blocks * ratio
    cos_blk = cos[0, :stop].view(num_blocks, ratio, rotary_dim)[:, 0, :]
    sin_blk = sin[0, :stop].view(num_blocks, ratio, rotary_dim)[:, 0, :]
    raw_blk = k_raw[:stop].view(num_blocks, ratio, 128)
    gate_blk = gate_raw[:stop].view(num_blocks, ratio, 128)
    logits = gate_blk.float() + ape.float()
    pooled = (raw_blk.float() * logits.softmax(dim=1)).sum(dim=1)
    keys = k_norm(pooled.to(raw_blk.dtype))
    keys_rot = rotate(keys[None, None], cos_blk[None], sin_blk[None])[0, 0]  # [B_blk, 128]

    # Exact BailingCSAIndexer scores: (relu(q @ k^T) * weights).sum(heads)
    scores = torch.einsum("qhd,kd->qhk", q_rot.float(), keys_rot.float())
    scores = (scores.relu() * weights_raw.float().unsqueeze(-1)).sum(dim=1)  # [T, B_blk]
    return q_rot, keys_rot, scores


def _hf_bailing_gate_group_limited_topk(
    logits: torch.Tensor,
    expert_bias: torch.Tensor,
    *,
    num_experts: int = 512,
    n_group: int = 8,
    topk_group: int = 4,
    top_k: int = 8,
    routed_scaling_factor: float = 2.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact replica of ``BailingMoeV3Gate.forward`` + ``group_limited_topk``."""
    logits_f = logits.float()
    scores = torch.sigmoid(logits_f)
    scores_for_routing = scores + expert_bias.float()
    num_tokens = scores.shape[0]
    group_scores = (
        scores_for_routing.view(num_tokens, n_group, -1).topk(2, dim=-1)[0].sum(dim=-1)
    )
    group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False)[1]
    group_mask = torch.zeros_like(group_scores)
    group_mask.scatter_(1, group_idx, 1)
    score_mask = (
        group_mask.unsqueeze(-1)
        .expand(num_tokens, n_group, num_experts // n_group)
        .reshape(num_tokens, -1)
    )
    masked_scores = scores_for_routing.masked_fill(~score_mask.bool(), float("-inf"))
    _, topk_idx = torch.topk(masked_scores, k=top_k, dim=-1)
    gathered = torch.gather(scores, dim=1, index=topk_idx)
    topk_weight = gathered / (gathered.sum(dim=-1, keepdim=True) + 1e-20)
    topk_weight = topk_weight * routed_scaling_factor
    return topk_idx.to(torch.int32), topk_weight


def _make_ling33_inv_freq(rope_theta: float = 20_000_000.0, rotary_dim: int = 64) -> torch.Tensor:
    return 1.0 / (
        rope_theta ** (torch.arange(0, rotary_dim, 2, dtype=torch.float32) / rotary_dim)
    )


def _make_multimodal_positions_3d(num_tokens: int) -> torch.Tensor:
    """Build realistic multimodal 3D positions: text -> 2D image grid -> video frames -> text."""
    pos_t = []
    pos_h = []
    pos_w = []
    cursor = 0
    idx = 0
    # 5 text tokens
    while idx < min(5, num_tokens):
        pos_t.append(cursor)
        pos_h.append(cursor)
        pos_w.append(cursor)
        cursor += 1
        idx += 1
    # 4x3 image patch grid (12 tokens) sharing t=cursor, varying (h, w)
    img_t = cursor
    for h in range(4):
        for w in range(3):
            if idx >= num_tokens:
                break
            pos_t.append(img_t)
            pos_h.append(img_t + h)
            pos_w.append(img_t + w)
            idx += 1
    cursor = img_t + 4
    # 2 video frames of 2x3 patches (12 tokens)
    for f in range(2):
        for h in range(2):
            for w in range(3):
                if idx >= num_tokens:
                    break
                pos_t.append(cursor + f * 3)
                pos_h.append(cursor + h)
                pos_w.append(cursor + w)
                idx += 1
    cursor += 10
    # Remaining text tokens
    while idx < num_tokens:
        pos_t.append(cursor)
        pos_h.append(cursor)
        pos_w.append(cursor)
        cursor += 1
        idx += 1
    return torch.tensor([pos_t, pos_h, pos_w], dtype=torch.int64)


# ---------------------------------------------------------------------------
# 1. Bailing 3D Interleaved MRoPE tests
# ---------------------------------------------------------------------------


def test_bailing_mrope_axis_map_matches_apply_video_rope() -> None:
    from b12x.attention.mla_mrope import bailing_mrope_axis_map

    axis_map = bailing_mrope_axis_map((8, 12, 12))
    assert len(axis_map) == 32
    # Pairs 0..23 alternate H(1) and W(2); pairs 24..31 are T(0).
    expected = tuple(1 if p % 2 == 0 else 2 for p in range(24)) + (0,) * 8
    assert axis_map == expected


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("multimodal", [False, True])
def test_apply_bailing_mrope_interleave_matches_hf(
    dtype: torch.dtype, multimodal: bool
) -> None:
    from b12x.attention.mla_mrope import apply_bailing_mrope_interleave

    torch.manual_seed(101 + int(multimodal))
    T, H_q, H_k, D = 37, 64, 1, 64
    inv_freq = _make_ling33_inv_freq()
    if multimodal:
        positions_3d = _make_multimodal_positions_3d(T)
    else:
        pos_1d = torch.arange(T, dtype=torch.int64) + 12345
        positions_3d = pos_1d.unsqueeze(0).expand(3, T).contiguous()

    # Use a non-contiguous slice for q_rot to mirror MLA's [T, 64, 192][..., 128:].
    q_full = torch.randn((T, H_q, 192), dtype=dtype)
    q_rot = q_full[..., 128:]
    k_rot = torch.randn((T, H_k, D), dtype=dtype)

    cos_hf, sin_hf = _hf_rotary_embedding(
        positions_3d[:, None, :], inv_freq, [8, 12, 12], dtype=dtype
    )
    q_hf, k_hf = _hf_apply_rotary_pos_emb_interleave(
        q_rot.transpose(0, 1).unsqueeze(0),
        k_rot.transpose(0, 1).unsqueeze(0),
        cos_hf,
        sin_hf,
    )
    q_hf = q_hf[0].transpose(0, 1)
    k_hf = k_hf[0].transpose(0, 1)

    q_out, k_out = apply_bailing_mrope_interleave(
        q_rot, k_rot, positions_3d, inv_freq, mrope_section=(8, 12, 12)
    )
    assert k_out is not None
    if dtype == torch.bfloat16:
        assert torch.equal(q_out, q_hf)
        assert torch.equal(k_out, k_hf)
    else:
        assert (q_out - q_hf).abs().max().item() < 1e-5
        assert (k_out - k_hf).abs().max().item() < 1e-5

    # Verify inplace=True and k_rot=None modes as well.
    q_ip = q_rot.clone()
    k_ip = k_rot.clone()
    q_ip_ret, k_ip_ret = apply_bailing_mrope_interleave(
        q_ip, k_ip, positions_3d, inv_freq, inplace=True
    )
    assert q_ip_ret is q_ip and k_ip_ret is k_ip
    assert torch.equal(q_ip, q_out) and torch.equal(k_ip, k_out)

    q_only, k_none = apply_bailing_mrope_interleave(q_rot, None, positions_3d, inv_freq)
    assert k_none is None
    assert torch.equal(q_only, q_out)


# ---------------------------------------------------------------------------
# 2. Bailing C4 weighted pool & query quantization tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("multimodal", [False, True])
@pytest.mark.parametrize("num_tokens", [19, 65])
def test_bailing_pool_reference_matches_hf_csa_indexer_and_dsa_scores(
    multimodal: bool, num_tokens: int
) -> None:
    from b12x.attention.dsa_indexer import bailing_pool
    from b12x.attention.dsa_indexer.reference import (
        paged_decode_logits_reference,
        unpack_index_k_cache_reference,
    )

    torch.manual_seed(2026 + num_tokens + int(multimodal))
    heads, dim = 32, 128
    inv_freq = _make_ling33_inv_freq()
    k_norm = nn.LayerNorm(dim, eps=1e-6).to(torch.bfloat16)
    with torch.no_grad():
        k_norm.weight.copy_(torch.randn(dim, dtype=torch.bfloat16) * 0.25 + 1.0)
        k_norm.bias.copy_(torch.randn(dim, dtype=torch.bfloat16) * 0.1)

    q_raw = torch.randn((num_tokens, heads, dim), dtype=torch.bfloat16)
    k_raw = torch.randn((num_tokens, dim), dtype=torch.bfloat16)
    gate_raw = torch.randn((num_tokens, dim), dtype=torch.bfloat16)
    ape = torch.randn((4, dim), dtype=torch.bfloat16) * 0.2
    weights_raw = torch.randn((num_tokens, heads), dtype=torch.float32) * 0.5 + 0.5

    positions_1d = torch.arange(num_tokens, dtype=torch.int64)
    if multimodal:
        positions_3d = _make_multimodal_positions_3d(num_tokens)
    else:
        positions_3d = positions_1d.unsqueeze(0).expand(3, num_tokens).contiguous()

    # Exact HF BailingCSAIndexer outputs.
    hf_q_rot, hf_k_rot, hf_scores = _hf_bailing_csa_indexer_pool_and_scores(
        q_raw=q_raw,
        k_raw=k_raw,
        gate_raw=gate_raw,
        ape=ape,
        weights_raw=weights_raw,
        k_norm=k_norm,
        positions_3d=positions_3d,
        inv_freq=inv_freq,
    )
    num_blocks = num_tokens // 4
    assert hf_k_rot.shape == (num_blocks, dim)

    # bailing_pool_reference: single-shot full sequence.
    num_pages = 2
    cache = torch.zeros((num_pages, 64, 132), dtype=torch.uint8)
    tail = torch.zeros((2, 2, 4, dim), dtype=torch.bfloat16)
    tail_pos = torch.zeros((2, 3, 4), dtype=torch.int64)
    state_slots = torch.tensor([1], dtype=torch.int64)
    starts = torch.tensor([0, num_tokens], dtype=torch.int32)
    # Main-token slots mapped cleanly into page 1 then page 0 to test non-identity page order.
    page_order = torch.tensor([1, 0], dtype=torch.int64)
    slots = page_order[positions_1d // 256] * 256 + (positions_1d % 256)

    out_cache, out_tail, out_tail_pos = bailing_pool.bailing_pool_reference(
        cache,
        tail,
        tail_pos,
        state_slots,
        starts,
        k_raw,
        gate_raw,
        ape,
        k_norm.weight.detach(),
        k_norm.bias.detach(),
        inv_freq,
        slots,
        positions_1d,
        positions_3d,
    )

    # Verify dequantized keys match HF keys to exact FP8 E4M3 quantization of hf_k_rot!
    expected_k_fp8, expected_k_scale = bailing_pool._quantize_fp8_e4m3_reference(
        hf_k_rot, power_of_two_scale=False
    )
    # Page 1 holds blocks 0..min(64, num_blocks), page 0 holds any overflow.
    page1_unpacked = unpack_index_k_cache_reference(
        out_cache[1:2].view(1, 64 * 132), num_tokens=num_blocks, page_size=64
    )
    expected_k_dequant = expected_k_fp8.float() * expected_k_scale.unsqueeze(-1)
    assert torch.equal(page1_unpacked, expected_k_dequant)

    # Verify FP8 quantization parity against unquantized HF keys.
    rel_k_err = (page1_unpacked - hf_k_rot.float()).norm() / hf_k_rot.float().norm()
    assert rel_k_err.item() < 0.03

    # Verify query rotation + FP8 quantization + weight scaling matches HF q_rot & scores!
    q_fp8, q_scales, weights_scaled = bailing_pool.bailing_quantize_queries_reference(
        q_raw, positions_3d, inv_freq, weights_raw
    )
    expected_q_fp8, expected_q_scale = bailing_pool._quantize_fp8_e4m3_reference(
        hf_q_rot, power_of_two_scale=False
    )
    assert torch.equal(q_fp8.view(torch.uint8), expected_q_fp8.view(torch.uint8))
    assert torch.equal(q_scales, expected_q_scale)
    # Crucially NO 1/64 factor: weights_scaled == weights_raw * q_scales!
    torch.testing.assert_close(
        weights_scaled, weights_raw * expected_q_scale, rtol=0.0, atol=0.0
    )

    # End-to-end score parity through dsa_indexer.reference.paged_decode_logits_reference!
    real_page_table = torch.tensor([[1, 0]], dtype=torch.int32)
    q_to_batch = torch.zeros((num_tokens,), dtype=torch.int32)
    seqlens = torch.full((num_tokens,), num_blocks, dtype=torch.int32)
    dsa_logits = paged_decode_logits_reference(
        q_fp8=q_fp8,
        weights=weights_scaled,
        index_k_cache=out_cache.view(num_pages, 64 * 132),
        real_page_table=real_page_table,
        query_row_to_batch=q_to_batch,
        seqlens_per_query=seqlens,
        page_size=64,
    )[:, :num_blocks]

    # Exact parity against FP8-quantized HF scores (zero bias, zero missing scaling factor!).
    q_deq = expected_q_fp8.float() * expected_q_scale.unsqueeze(-1)
    hf_fp8_scores = (
        torch.einsum("qhd,kd->qhk", q_deq, expected_k_dequant).relu()
        * weights_raw.unsqueeze(-1)
    ).sum(dim=1)
    torch.testing.assert_close(dsa_logits, hf_fp8_scores, rtol=1e-4, atol=1e-3)

    # High fidelity against unquantized BF16 HF scores (cosine > 0.999, mean rel err small).
    cos_sim = F.cosine_similarity(
        dsa_logits.reshape(-1), hf_scores.reshape(-1), dim=0
    ).item()
    assert cos_sim > 0.999
    # Verify exact ratio of scales is ~1.0 (would be 1/64 if GLM divisor leaked in!).
    scale_ratio = (dsa_logits.abs().mean() / hf_scores.abs().mean()).item()
    assert 0.98 < scale_ratio < 1.02


def test_bailing_pool_multistep_decode_and_chunked_prefill_bit_exact() -> None:
    """Multi-step 1-token decode and irregular chunked prefill across multimodal block
    boundaries must match single-shot pooling BIT-FOR-BIT."""
    from b12x.attention.dsa_indexer import bailing_pool

    torch.manual_seed(777)
    num_tokens = 39  # 9 full blocks + 3 partial trailing tokens, crossing image/video/text!
    dim = 128
    inv_freq = _make_ling33_inv_freq()
    k_norm_w = torch.randn(dim, dtype=torch.bfloat16) * 0.2 + 1.0
    k_norm_b = torch.randn(dim, dtype=torch.bfloat16) * 0.1
    k_raw = torch.randn((num_tokens, dim), dtype=torch.bfloat16)
    gate_raw = torch.randn((num_tokens, dim), dtype=torch.bfloat16)
    ape = torch.randn((4, dim), dtype=torch.bfloat16)
    positions_1d = torch.arange(num_tokens, dtype=torch.int64)
    positions_3d = _make_multimodal_positions_3d(num_tokens)
    slots = positions_1d.clone()  # page 0

    state_slots = torch.tensor([0], dtype=torch.int64)

    # 1. Single-shot reference.
    full_cache, full_tail, full_tail_pos = bailing_pool.bailing_pool_reference(
        torch.zeros((2, 64, 132), dtype=torch.uint8),
        torch.zeros((2, 2, 4, dim), dtype=torch.bfloat16),
        torch.zeros((2, 3, 4), dtype=torch.int64),
        state_slots,
        torch.tensor([0, num_tokens], dtype=torch.int32),
        k_raw,
        gate_raw,
        ape,
        k_norm_w,
        k_norm_b,
        inv_freq,
        slots,
        positions_1d,
        positions_3d,
    )

    # 2. Step-by-step 1-token decode across every block and multimodal boundary.
    dec_cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    dec_tail = torch.zeros((2, 2, 4, dim), dtype=torch.bfloat16)
    dec_tail_pos = torch.zeros((2, 3, 4), dtype=torch.int64)
    for t in range(num_tokens):
        dec_cache, dec_tail, dec_tail_pos = bailing_pool.bailing_pool_reference(
            dec_cache,
            dec_tail,
            dec_tail_pos,
            state_slots,
            torch.tensor([0, 1], dtype=torch.int32),
            k_raw[t : t + 1],
            gate_raw[t : t + 1],
            ape,
            k_norm_w,
            k_norm_b,
            inv_freq,
            slots[t : t + 1],
            positions_1d[t : t + 1],
            positions_3d[:, t : t + 1],
        )

    assert torch.equal(dec_cache, full_cache)
    assert torch.equal(dec_tail, full_tail)
    assert torch.equal(dec_tail_pos, full_tail_pos)

    # 3. Irregular chunked prefill [1, 2, 3, 5, 7, 1, 2, 18] (sum = 39) with ring=8.
    chunks = [1, 2, 3, 5, 7, 1, 2, 18]
    assert sum(chunks) == num_tokens
    chk_cache = torch.zeros((2, 64, 132), dtype=torch.uint8)
    chk_tail = torch.zeros((2, 2, 8, dim), dtype=torch.bfloat16)
    chk_tail_pos = torch.zeros((2, 3, 8), dtype=torch.int64)
    off = 0
    for c in chunks:
        chk_cache, chk_tail, chk_tail_pos = bailing_pool.bailing_pool_reference(
            chk_cache,
            chk_tail,
            chk_tail_pos,
            state_slots,
            torch.tensor([0, c], dtype=torch.int32),
            k_raw[off : off + c],
            gate_raw[off : off + c],
            ape,
            k_norm_w,
            k_norm_b,
            inv_freq,
            slots[off : off + c],
            positions_1d[off : off + c],
            positions_3d[:, off : off + c],
        )
        off += c
    assert torch.equal(chk_cache, full_cache)

    # 4. Padded request (state_slot = -1) and negative main slot (slots = -1) preserve cache!
    sentinel_cache = torch.full((2, 64, 132), 0x5A, dtype=torch.uint8)
    sentinel_tail = torch.randn((2, 2, 4, dim), dtype=torch.bfloat16)
    sentinel_tp = torch.randint(0, 100, (2, 3, 4), dtype=torch.int64)
    c2, t2, tp2 = bailing_pool.bailing_pool_reference(
        sentinel_cache,
        sentinel_tail,
        sentinel_tp,
        torch.tensor([1, -1], dtype=torch.int64),
        torch.tensor([0, 4, 8], dtype=torch.int32),
        k_raw[:8],
        gate_raw[:8],
        ape,
        k_norm_w,
        k_norm_b,
        inv_freq,
        torch.full((8,), -1, dtype=torch.int64),
        positions_1d[:8],
        positions_3d[:, :8],
    )
    assert torch.equal(c2, sentinel_cache)
    # Request 0 (state_slot=1) still updated its tail & tail_positions for positions 0..3.
    assert torch.equal(t2[1, 0], k_raw[:4])
    assert torch.equal(t2[1, 1], gate_raw[:4])
    assert torch.equal(tp2[1], positions_3d[:, :4])


def test_bailing_pool_query_contract_and_exports() -> None:
    import b12x.attention.dsa_indexer as dsa_indexer
    from b12x.attention.dsa_indexer import bailing_pool

    assert dsa_indexer.bailing_pool is bailing_pool
    assert callable(dsa_indexer.write_bailing_pool.fn)

    q = bailing_pool.PoolQuery(mode="quantize", rows=16, num_heads=32)
    payload = bailing_pool._CONTRACT.encode_query(q)
    assert payload["mode"] == "quantize"
    assert payload["mrope_section"] == (8, 12, 12)
    assert payload["power_of_two_scale"] is False

    with pytest.raises(ValueError, match="mrope_section"):
        bailing_pool.PoolQuery(mode="quantize", rows=16, mrope_section=(8, 8, 8))
    with pytest.raises(TypeError, match="power_of_two_scale"):
        bailing_pool.PoolQuery(mode="quantize", rows=16, power_of_two_scale=1)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 3. Group-limited top-k router tests (E=512, n_group=8, topk_group=4, K=8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("logits_dtype", [torch.float32, torch.bfloat16])
def test_route_grouped_topk_matches_bailing_v3_gate(logits_dtype: torch.dtype) -> None:
    from b12x.moe._shared.routing import route_grouped_topk_reference

    torch.manual_seed(3301)
    num_tokens, num_experts = 24, 512
    logits = torch.randn((num_tokens, num_experts), dtype=logits_dtype)
    expert_bias = torch.randn((num_experts,), dtype=torch.float32) * 0.25

    ref_ids, ref_weights = _hf_bailing_gate_group_limited_topk(
        logits,
        expert_bias,
        num_experts=512,
        n_group=8,
        topk_group=4,
        top_k=8,
        routed_scaling_factor=2.5,
    )
    out_logits, out_ids, out_weights = route_grouped_topk_reference(
        logits,
        top_k=8,
        num_groups=8,
        topk_group=4,
        renormalize=True,
        score_func="sigmoid",
        correction_bias=expert_bias,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(out_ids, ref_ids)
    assert (out_weights - ref_weights).abs().max().item() < 1e-6
    expected_logits = torch.gather(logits.float(), dim=1, index=ref_ids.long())
    torch.testing.assert_close(out_logits, expected_logits, rtol=0.0, atol=0.0)

    # Padded-row masking via num_valid_tokens: rows >= valid get ids=-1, weights=0.0, logits=0.0.
    valid = torch.tensor([15], dtype=torch.int32)
    p_logits, p_ids, p_weights = route_grouped_topk_reference(
        logits,
        top_k=8,
        num_groups=8,
        topk_group=4,
        renormalize=True,
        score_func="sigmoid",
        correction_bias=expert_bias,
        num_valid_tokens=valid,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(p_ids[:15], ref_ids[:15])
    torch.testing.assert_close(p_weights[:15], ref_weights[:15], rtol=1e-6, atol=1e-6)
    assert bool((p_ids[15:] == -1).all().item())
    assert bool((p_weights[15:] == 0.0).all().item())
    assert bool((p_logits[15:] == 0.0).all().item())


def test_route_grouped_topk_non_pow2_group_and_validation() -> None:
    from b12x.moe._shared.routing import route_grouped_topk_reference
    from b12x.moe.fused_moe import RouteTopKInvocation, RoutingSpec
    from b12x.moe.fused_moe._tuning import ROUTE_TUNING

    # Non-power-of-two group size: E=384, n_group=8 -> group_size=48, topk_group=4, top_k=8.
    torch.manual_seed(99)
    logits = torch.randn((7, 384), dtype=torch.float32)
    bias = torch.randn((384,), dtype=torch.float32) * 0.1
    ref_ids, ref_w = _hf_bailing_gate_group_limited_topk(
        logits, bias, num_experts=384, n_group=8, topk_group=4, top_k=8
    )
    _, ids, w = route_grouped_topk_reference(
        logits,
        top_k=8,
        num_groups=8,
        topk_group=4,
        renormalize=True,
        score_func="sigmoid",
        correction_bias=bias,
        routed_scaling_factor=2.5,
    )
    assert torch.equal(ids, ref_ids)
    assert (w - ref_w).abs().max().item() < 1e-6

    # RouteTopKInvocation + MoeRouteQuery + ROUTE_TUNING contract checks.
    inv_default = RouteTopKInvocation(
        num_tokens=16, num_experts=512, top_k=8, logits_dtype="float32"
    )
    assert inv_default.num_groups == 1 and inv_default.topk_group == 1
    ROUTE_TUNING.validate_query(inv_default.query(), None)

    inv_grouped = RouteTopKInvocation(
        num_tokens=16,
        num_experts=512,
        top_k=8,
        logits_dtype="float32",
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        routed_scaling_factor=2.5,
        num_groups=8,
        topk_group=4,
    )
    q = inv_grouped.query()
    assert q.num_groups == 8 and q.topk_group == 4
    ROUTE_TUNING.validate_query(q, None)
    assert ROUTE_TUNING.encode_query(q) != ROUTE_TUNING.encode_query(inv_default.query())

    spec = RoutingSpec(
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        routed_scaling_factor=2.5,
        num_groups=8,
        topk_group=4,
    )
    assert spec.num_groups == 8 and spec.topk_group == 4

    # Invalid group parameters must fail closed.
    for bad in (
        dict(num_experts=512, top_k=8, num_groups=0, topk_group=1),
        dict(num_experts=512, top_k=8, num_groups=8, topk_group=9),
        dict(num_experts=512, top_k=8, num_groups=6, topk_group=2),
        dict(num_experts=16, top_k=8, num_groups=8, topk_group=2),
    ):
        with pytest.raises(ValueError):
            ROUTE_TUNING.validate_query(
                RouteTopKInvocation(
                    num_tokens=4, logits_dtype="float32", **bad
                ).query(),
                None,
            )


# ---------------------------------------------------------------------------
# 4. 512-expert and swiglu_clamp_after_silu=True audit verification tests
# ---------------------------------------------------------------------------


def test_512_expert_and_swiglu_clamp_after_silu_audit_fixes() -> None:
    from b12x.moe import fused_moe
    from b12x.moe._shared.kernels.w4a8_compact_activation import (
        W4A8CompactMicroActivationKernel,
    )
    from b12x.moe._shared.kernels.w4a8_phase1 import W4A8MaterializedPhase1Kernel
    from b12x.moe.fused_router_permute import (
        SUPPORTED_NUM_EXPERTS,
        fused_router_permute_reference,
        validate_router_geometry,
    )

    # 1. fused_router_permute now admits E=512 (n_group=8, topk_group=4, top_k=8).
    assert 512 in SUPPORTED_NUM_EXPERTS
    validate_router_geometry(
        num_experts=512, top_k=8, routing_mode="noaux_tc", n_group=8, topk_group=4
    )
    torch.manual_seed(512)
    logits = torch.randn((10, 512), dtype=torch.float32)
    bias = torch.randn((512,), dtype=torch.float32) * 0.1
    ids, w, cnt, off, perm, unp = fused_router_permute_reference(
        router_logits=logits,
        top_k=8,
        routing_mode="noaux_tc",
        e_score_correction_bias=bias,
        n_group=8,
        topk_group=4,
        renormalize=True,
        routed_scaling_factor=2.5,
    )
    assert ids.shape == (10, 8) and cnt.shape == (512,) and off.shape == (513,)
    assert int(off[-1].item()) == 80
    assert torch.equal(perm[unp.reshape(-1).long()], torch.arange(10, dtype=torch.int32).repeat_interleave(8))

    # 2. W4A8MaterializedPhase1Kernel supports swiglu_clamp_after_silu and isolates cache keys.
    k_pre = W4A8MaterializedPhase1Kernel(
        swiglu_limit=10.0, swiglu_clamp_after_silu=False
    )
    k_post = W4A8MaterializedPhase1Kernel(
        swiglu_limit=10.0, swiglu_clamp_after_silu=True
    )
    assert k_pre.swiglu_clamp_after_silu is False
    assert k_post.swiglu_clamp_after_silu is True
    assert k_pre.__cache_key__ != k_post.__cache_key__

    # 3. W4A8CompactMicroActivationKernel supports swiglu_clamp_after_silu (TP=4 I=320 hits n%128==64).
    act_pre = W4A8CompactMicroActivationKernel(
        320, 512, swiglu_limit=10.0, fast_math=True, swiglu_clamp_after_silu=False
    )
    act_post = W4A8CompactMicroActivationKernel(
        320, 512, swiglu_limit=10.0, fast_math=True, swiglu_clamp_after_silu=True
    )
    assert act_pre.swiglu_clamp_after_silu is False
    assert act_post.swiglu_clamp_after_silu is True

    # 4. w4a8_tiny_decode_direct_pool_supported fails closed on swiglu_clamp_after_silu=True.
    assert (
        fused_moe.w4a8_tiny_decode_direct_pool_supported(
            k=4096,
            inter=320,
            m=1,
            top_k=8,
            num_experts=512,
            activation="silu",
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=True,
        )
        is False
    )

    # 5. ActivationSpec & plan_weights unlock ActivationMode.A8 with swiglu_clamp_after_silu=True
    #    for w4a8_mx & w8a8_mx at E=512, while non-SiLU and TrellisMX still fail closed.
    from b12x.moe.fused_moe import _impl as moe_impl
    from b12x.moe.fused_moe.planning import (
        ActivationMode,
        ActivationSpec,
        MoEGeometry,
        _validate_trellismx_activation,
    )

    spec_a8 = ActivationSpec(
        mode=ActivationMode.A8,
        nonlinearity="silu",
        io_dtype=torch.bfloat16,
        swiglu_limit=10.0,
        swiglu_clamp_after_silu=True,
    )
    assert spec_a8.mode is ActivationMode.A8
    assert spec_a8.swiglu_clamp_after_silu is True

    for fmt, expected_qm in (
        ("fp4_e8m0_k32", "w4a8_mx"),
        ("mxfp8_e8m0_k32", "w8a8_mx"),
    ):
        wp = fused_moe.plan_weights(
            source=fused_moe.PackedSource(format=fmt, w13_layout="w13"),
            activation=spec_a8,
            geometry=MoEGeometry(
                num_experts=512, hidden_size=4096, intermediate_size=320
            ),
        )
        assert wp.quant_modes == (expected_qm,)
        assert wp.activation.swiglu_clamp_after_silu is True

    # Compact micro (n % 128 == 64, e.g. TP4 I=320) honors swiglu_clamp_after_silu=True;
    # tiny_decode (n % 128 != 64, e.g. TP1 I=1280) fails closed cleanly to dynamic.
    assert moe_impl._w4a8_mx_micro_supported(
        num_tokens=1,
        k=4096,
        n=320,
        num_topk=8,
        weight_E=512,
        activation="silu",
        source_format="fp4_e8m0_k32",
        swiglu_clamp_after_silu=True,
    )
    assert not moe_impl._w4a8_mx_micro_supported(
        num_tokens=1,
        k=4096,
        n=1280,
        num_topk=8,
        weight_E=512,
        activation="silu",
        source_format="fp4_e8m0_k32",
        swiglu_clamp_after_silu=True,
    )

    with pytest.raises(ValueError, match="post-SiLU clamping"):
        ActivationSpec(
            mode=ActivationMode.A8,
            nonlinearity="relu2",
            io_dtype=torch.bfloat16,
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=True,
        )
    with pytest.raises(ValueError, match="silu-cap10"):
        _validate_trellismx_activation(spec_a8)


# ---------------------------------------------------------------------------
# 5. Triton kernel import & signature checks
# ---------------------------------------------------------------------------


def test_triton_kernels_importable_and_well_formed() -> None:
    from b12x.attention.dsa_indexer import _bailing_pool_kernels as bpk
    from b12x.attention.mla_mrope import _bailing_mrope_interleave_kernel
    from b12x.moe._shared.routing import (
        _route_grouped_topk_triton_kernel,
        _route_grouped_topk_values,
    )

    kernels = (
        _bailing_mrope_interleave_kernel,
        bpk._bailing_mrope_cos_sin_32,
        bpk._bailing_rotate_bf16_64,
        bpk._bailing_quant_queries_kernel,
        bpk._write_bailing_pool,
        bpk._bailing_decode_update_kernel,
        bpk._bailing_prefill_pool_kernel,
        bpk._bailing_prefill_tail_kernel,
        _route_grouped_topk_values,
        _route_grouped_topk_triton_kernel,
    )
    for k in kernels:
        assert isinstance(k, triton.runtime.JITFunction), f"{k!r} is not a Triton JITFunction"
        sig = inspect.signature(k.fn)
        assert len(sig.parameters) > 0


def test_offline_triton_sm89_and_sm120_compile_all_bailing_kernels_cpu() -> None:
    """Compile every new Triton kernel offline to PTX for both SM89 and SM120."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from b12x.attention.dsa_indexer import _bailing_pool_kernels as bpk
    from b12x.attention.mla_mrope import _bailing_mrope_interleave_kernel
    from b12x.moe._shared.routing import _route_grouped_topk_triton_kernel

    targets = (
        GPUTarget("cuda", 121, 32),
        GPUTarget("cuda", 120, 32),
        GPUTarget("cuda", 89, 32),
    )

    specs = (
        (
            _bailing_mrope_interleave_kernel,
            {
                "q_ptr": "*bf16",
                "q_out_ptr": "*bf16",
                "k_ptr": "*bf16",
                "k_out_ptr": "*bf16",
                "positions_3d_ptr": "*i64",
                "inv_freq_ptr": "*fp32",
                "q_stride_t": "i64",
                "q_stride_h": "i64",
                "q_out_stride_t": "i64",
                "q_out_stride_h": "i64",
                "k_stride_t": "i64",
                "k_stride_h": "i64",
                "k_out_stride_t": "i64",
                "k_out_stride_h": "i64",
                "pos_stride_0": "i64",
                "pos_stride_1": "i64",
                "num_q_heads": "i32",
                "num_k_heads": "i32",
                "attention_scaling": "fp32",
            },
            {
                "ROTARY_DIM": 64,
                "HALF_DIM": 32,
                "BLOCK_HALF": 32,
                "HW_SECTION": 24,
                "BLOCK_H": 8,
                "HAS_K": True,
            },
            2,
        ),
        (
            bpk._bailing_quant_queries_kernel,
            {
                "q_ptr": "*bf16",
                "positions_3d_ptr": "*i64",
                "inv_freq_ptr": "*fp32",
                "q_out_ptr": "*fp8e4nv",
                "scale_out_ptr": "*fp32",
                "weights_ptr": "*fp32",
                "q_stride_t": "i64",
                "q_stride_h": "i64",
                "pos3d_stride_0": "i64",
                "pos3d_stride_1": "i64",
                "num_tokens": "i32",
                "num_heads": "i32",
                "attention_scaling": "fp32",
            },
            {
                "HEAD_DIM": 128,
                "FP8_MAX": 448.0,
                "HW_SECTION": 24,
                "BLOCK_H": 8,
                "POWER_OF_TWO_SCALE": False,
            },
            4,
        ),
        (
            bpk._bailing_decode_update_kernel,
            {
                "cache_fp8": "*fp8e4nv",
                "cache_fp32": "*fp32",
                "tail": "*bf16",
                "tail_positions": "*i64",
                "state_slots": "*i64",
                "query_start_loc": "*i32",
                "key": "*bf16",
                "gate": "*bf16",
                "ape": "*bf16",
                "k_norm_weight": "*bf16",
                "k_norm_bias": "*bf16",
                "inv_freq": "*fp32",
                "slot_mapping": "*i64",
                "positions": "*i64",
                "positions_3d": "*i64",
                "k_norm_eps": "fp32",
                "attention_scaling": "fp32",
                "page_stride_bytes": "i64",
                "model_block_size": "i32",
                "parent_stride_pages": "i32",
                "tail_stride_0": "i64",
                "tail_stride_1": "i64",
                "tail_stride_2": "i64",
                "tail_pos_stride_0": "i64",
                "tail_pos_stride_1": "i64",
                "key_stride_0": "i64",
                "gate_stride_0": "i64",
                "ape_stride_0": "i64",
                "pos3d_stride_0": "i64",
                "pos3d_stride_1": "i64",
            },
            {
                "PAGE_SIZE": 64,
                "HEAD_DIM": 128,
                "POOL_SIZE": 4,
                "TAIL_CAPACITY": 4,
                "FP8_MAX": 448.0,
                "HW_SECTION": 24,
                "POWER_OF_TWO_SCALE": False,
                "PACKED_MAIN_SLOTS": True,
            },
            4,
        ),
        (
            bpk._bailing_prefill_pool_kernel,
            {
                "cache_fp8": "*fp8e4nv",
                "cache_fp32": "*fp32",
                "tail": "*bf16",
                "tail_positions": "*i64",
                "state_slots": "*i64",
                "query_start_loc": "*i32",
                "key": "*bf16",
                "gate": "*bf16",
                "ape": "*bf16",
                "k_norm_weight": "*bf16",
                "k_norm_bias": "*bf16",
                "inv_freq": "*fp32",
                "slot_mapping": "*i64",
                "positions": "*i64",
                "positions_3d": "*i64",
                "request_offset": "i32",
                "k_norm_eps": "fp32",
                "attention_scaling": "fp32",
                "page_stride_bytes": "i64",
                "model_block_size": "i32",
                "parent_stride_pages": "i32",
                "tail_stride_0": "i64",
                "tail_stride_1": "i64",
                "tail_stride_2": "i64",
                "tail_pos_stride_0": "i64",
                "tail_pos_stride_1": "i64",
                "key_stride_0": "i64",
                "gate_stride_0": "i64",
                "ape_stride_0": "i64",
                "pos3d_stride_0": "i64",
                "pos3d_stride_1": "i64",
            },
            {
                "PAGE_SIZE": 64,
                "HEAD_DIM": 128,
                "POOL_SIZE": 4,
                "TAIL_CAPACITY": 4,
                "FP8_MAX": 448.0,
                "HW_SECTION": 24,
                "POWER_OF_TWO_SCALE": False,
            },
            4,
        ),
        (
            bpk._bailing_prefill_tail_kernel,
            {
                "tail": "*bf16",
                "tail_positions": "*i64",
                "state_slots": "*i64",
                "query_start_loc": "*i32",
                "key": "*bf16",
                "gate": "*bf16",
                "positions": "*i64",
                "positions_3d": "*i64",
                "request_offset": "i32",
                "tail_stride_0": "i64",
                "tail_stride_1": "i64",
                "tail_stride_2": "i64",
                "tail_pos_stride_0": "i64",
                "tail_pos_stride_1": "i64",
                "key_stride_0": "i64",
                "gate_stride_0": "i64",
                "pos3d_stride_0": "i64",
                "pos3d_stride_1": "i64",
            },
            {"HEAD_DIM": 128, "TAIL_CAPACITY": 4},
            4,
        ),
        (
            _route_grouped_topk_triton_kernel,
            {
                "logits_ptr": "*fp32",
                "topk_logits_ptr": "*fp32",
                "topk_ids_ptr": "*i32",
                "topk_weights_ptr": "*fp32",
                "correction_bias_ptr": "*fp32",
                "image_correction_bias_ptr": "*fp32",
                "image_mask_ptr": "*fp32",
                "logits_row_stride": "i64",
                "topk_row_stride": "i64",
                "ids_row_stride": "i64",
                "weights_row_stride": "i64",
                "correction_bias_stride": "i64",
                "image_correction_bias_stride": "i64",
                "image_mask_stride": "i64",
                "routed_scaling_factor": "fp32",
                "num_valid_tokens_ptr": "*i32",
            },
            {
                "NUM_GROUPS": 8,
                "GROUP_SIZE": 64,
                "BLOCK_G": 8,
                "BLOCK_G_SIZE": 64,
                "TOPK_GROUP": 4,
                "TOP_K": 8,
                "TOPK_BLOCK": 8,
                "RENORMALIZE": True,
                "SCORE_FUNC": "sigmoid",
                "HAS_CORRECTION_BIAS": True,
                "HAS_IMAGE_BIAS": False,
                "HAS_VALID_TOKENS": True,
                "USE_PDL": False,
            },
            4,
        ),
    )

    for fn, sig, constexprs, num_warps in specs:
        for tgt in targets:
            c_args = dict(constexprs)
            if "USE_PDL" in c_args:
                c_args["USE_PDL"] = tgt.arch >= 120
            compiled = triton.compile(
                ASTSource(fn=fn, signature=sig, constexprs=c_args),
                target=tgt,
                options={"num_warps": num_warps},
            )
            assert len(compiled.asm.get("ptx", "")) > 100


def test_negative_spatial_hw_mrope_and_bailing_pool_cpu() -> None:
    """Verify centered 3D MRoPE with negative spatial H/W coordinates (early large
    images, e.g. h=-5, w=-7 with t>=0) is preserved without clamping in both
    mla_mrope and bailing_pool (including cross-step decode tail_positions)."""
    from b12x.attention.dsa_indexer.bailing_pool import (
        bailing_pool_reference,
        bailing_quantize_queries_reference,
    )
    from b12x.attention.dsa_indexer.reference import paged_decode_logits_reference
    from b12x.attention.mla_mrope import apply_bailing_mrope_interleave

    gen = torch.Generator(device="cpu").manual_seed(20261226)
    inv_freq = _make_ling33_inv_freq()

    # Simulate an early centered 16x16 image starting at t_index=2 -> h, w in [-5, +10].
    # Include 2 text tokens at t=0..1, 14 early image tokens with negative H/W,
    # and 2 trailing padded rows (T=-1, H=-1, W=-1, linear pos=-1, slot=-1).
    active_t = 16
    pad_t = 2
    total_t = active_t + pad_t
    pos_t = torch.tensor(
        [0, 1] + [2] * 14 + [-1, -1], dtype=torch.int64
    )
    pos_h = torch.tensor(
        [0, 1, -5, -5, -5, -4, -4, -3, -2, -1, 0, 1, -5, -4, -3, -2, -1, -1],
        dtype=torch.int64,
    )
    pos_w = torch.tensor(
        [0, 1, -7, -6, -5, -4, -3, -2, -1, 0, -7, -6, -5, -4, -3, -2, -1, -1],
        dtype=torch.int64,
    )
    positions_3d = torch.stack((pos_t, pos_h, pos_w), dim=0)

    # 1. mla_mrope: compare against HF reference & confirm negative H/W != clamped-to-0.
    q_rot = torch.randn((active_t, 8, 64), generator=gen, dtype=torch.bfloat16)
    k_rot = torch.randn((active_t, 1, 64), generator=gen, dtype=torch.bfloat16)
    pos3d_active = positions_3d[:, :active_t]
    q_got, k_got = apply_bailing_mrope_interleave(
        q_rot, k_rot, pos3d_active, inv_freq, mrope_section=(8, 12, 12)
    )
    cos_hf, sin_hf = _hf_rotary_embedding(
        pos3d_active[:, None, :], inv_freq, [8, 12, 12], dtype=torch.bfloat16
    )
    q_ref, k_ref = _hf_apply_rotary_pos_emb_interleave(
        q_rot.unsqueeze(0).transpose(1, 2),
        k_rot.unsqueeze(0).transpose(1, 2),
        cos_hf,
        sin_hf,
    )
    assert torch.equal(q_got, q_ref.transpose(1, 2).squeeze(0))
    assert torch.equal(k_got, k_ref.transpose(1, 2).squeeze(0))

    # Prove negative H/W actually changed outputs vs erroneously clamping H/W to >= 0.
    pos3d_clamped = pos3d_active.clone()
    pos3d_clamped[1:].clamp_(min=0)
    q_clamped, _ = apply_bailing_mrope_interleave(
        q_rot, None, pos3d_clamped, inv_freq, mrope_section=(8, 12, 12)
    )
    assert (q_got[2:].float() - q_clamped[2:].float()).abs().max().item() > 0.1

    # 2. bailing_pool: block 1 starts at token 4 -> (T=2, H=-5, W=-5),
    # block 2 starts at token 8 -> (T=2, H=-2, W=-1), block 3 starts at token 12 -> (T=2, H=-5, W=-5).
    key = torch.randn((total_t, 128), generator=gen, dtype=torch.bfloat16)
    gate = torch.randn((total_t, 128), generator=gen, dtype=torch.bfloat16)
    ape = torch.randn((4, 128), generator=gen, dtype=torch.bfloat16)
    k_norm = nn.LayerNorm(128, eps=1e-6, dtype=torch.bfloat16)
    with torch.no_grad():
        k_norm.weight.copy_(torch.randn((128,), generator=gen, dtype=torch.bfloat16))
        k_norm.bias.copy_(torch.randn((128,), generator=gen, dtype=torch.bfloat16))
    ln_w = k_norm.weight.detach()
    ln_b = k_norm.bias.detach()
    q_idx = torch.randn((active_t, 32, 128), generator=gen, dtype=torch.bfloat16)
    w_idx = torch.randn((active_t, 32), generator=gen, dtype=torch.float32) * 0.25

    positions = torch.tensor(list(range(active_t)) + [-1, -1], dtype=torch.int64)
    slots = torch.tensor(list(range(active_t)) + [-1, -1], dtype=torch.int64)
    state_slots = torch.tensor([0], dtype=torch.int64)
    starts = torch.tensor([0, total_t], dtype=torch.int32)

    cache_pre = torch.zeros((2, 64, 132), dtype=torch.uint8)
    tail_pre = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    tpos_pre = torch.zeros((1, 3, 4), dtype=torch.int64)
    cache_pre, tail_pre, tpos_pre = bailing_pool_reference(
        cache_pre,
        tail_pre,
        tpos_pre,
        state_slots,
        starts,
        key,
        gate,
        ape,
        ln_w,
        ln_b,
        inv_freq,
        slots,
        positions,
        positions_3d,
        k_norm_eps=1e-6,
    )

    # Cross-step 1-token decode over the exact same sequence must be bit-exact
    # and preserve signed negative H/W through tail_positions across block boundaries!
    cache_dec = torch.zeros((2, 64, 132), dtype=torch.uint8)
    tail_dec = torch.zeros((1, 2, 4, 128), dtype=torch.bfloat16)
    tpos_dec = torch.zeros((1, 3, 4), dtype=torch.int64)
    for t in range(total_t):
        cache_dec, tail_dec, tpos_dec = bailing_pool_reference(
            cache_dec,
            tail_dec,
            tpos_dec,
            state_slots,
            torch.tensor([0, 1], dtype=torch.int32),
            key[t : t + 1],
            gate[t : t + 1],
            ape,
            ln_w,
            ln_b,
            inv_freq,
            slots[t : t + 1],
            positions[t : t + 1],
            positions_3d[:, t : t + 1],
            k_norm_eps=1e-6,
        )

    assert torch.equal(cache_dec, cache_pre)
    assert torch.equal(tail_dec, tail_pre)
    assert torch.equal(tpos_dec, tpos_pre)
    # Tail positions must still hold the signed negative H/W of tokens 12..15
    # (and NOT be overwritten by the 2 padded rows with positions=-1).
    assert torch.equal(tpos_dec[0], positions_3d[:, 12:16])

    # Compare FP8-scored logits against HF BailingCSAIndexer with negative H/W.
    q_fp8, _, w_scaled = bailing_quantize_queries_reference(
        q_idx, pos3d_active, inv_freq, w_idx
    )
    _, k_blocks_hf, scores_hf = _hf_bailing_csa_indexer_pool_and_scores(
        q_raw=q_idx,
        k_raw=key[:active_t],
        gate_raw=gate[:active_t],
        ape=ape,
        weights_raw=w_idx,
        k_norm=k_norm,
        positions_3d=pos3d_active,
        inv_freq=inv_freq,
    )
    # Verify dequantized block keys match HF rotated post-LN pooled keys (< 8% FP8 tol).
    flat = cache_pre.view(2, 64 * 132)
    k_q = flat[0, : 64 * 128].view(64, 128).view(torch.float8_e4m3fn)[:4].float()
    k_s = flat[0, 64 * 128 :].view(torch.float32)[:4]
    k_deq = k_q * k_s.unsqueeze(-1)
    max_k_rel = (k_deq - k_blocks_hf.float()).abs().max().item() / (
        k_blocks_hf.float().abs().max().item() + 1e-6
    )
    assert max_k_rel < 0.08
    # And confirm scores correlate closely with HF FP32 scores.
    real_page_table = torch.tensor([[0]], dtype=torch.int32)
    scores_dsa = paged_decode_logits_reference(
        q_fp8=q_fp8[-1:],
        weights=w_scaled[-1:],
        index_k_cache=cache_pre.view(2, 64 * 132),
        real_page_table=real_page_table,
        query_row_to_batch=torch.zeros((1,), dtype=torch.int32),
        seqlens_per_query=torch.tensor([4], dtype=torch.int32),
        page_size=64,
    )[0, :4]
    cos_sim = torch.nn.functional.cosine_similarity(
        scores_dsa.float().unsqueeze(0), scores_hf[-1:].float(), dim=-1
    ).item()
    assert cos_sim > 0.995


def test_sm121_48sm_dispatch_ling33_shapes_cpu(monkeypatch) -> None:
    """Verify SM121 (GB10, (12, 1), 48 SMs) dispatch & tuning contracts for all
    Ling-3.3-flash ops: fused_moe (E=512, swiglu_clamp_after_silu=True),
    grouped router, dsa_indexer (32H, topk=512 FP8), kda_prefill, gdn_decode."""
    from b12x.attention.dsa_indexer import _tuning as dsa_tuning, scratch
    from b12x.attention.dsa_indexer.contiguous_kernel import (
        resolve_contiguous_prefill_block_k,
    )
    from b12x.attention.dsa_indexer.kernel import _resolve_stream_scorer_ctas_for_sms
    from b12x.moe.fused_moe import _tuning as moe_tuning
    from b12x.preparation import DeviceIdentity, FrozenMapping
    from b12x.sequence.gdn_decode import _tuning as gdn_tuning
    from b12x.sequence.kda_prefill import _tuning as kda_tuning

    sm121 = DeviceIdentity(
        vendor="nvidia",
        compute_capability=(12, 1),
        sm_count=48,
        product_name="NVIDIA GB10",
    )

    # 1. fused_moe on SM121 across w4a8_mx, w4a16, nvfp4, w8a8_mx (TP4 I=320 & TP1 I=1280).
    moe_cases = (
        ("w4a8_mx", "fp4_e8m0_k32", "w13", ("qmma_repacked",), None, None, None),
        ("w4a16", "modelopt_nvfp4", "w13", ("fused",), "block_32x16", "e4m3_k16", 8),
        ("nvfp4", "modelopt_nvfp4", "w13", ("fused",), None, None, None),
        ("w8a8_mx", "fp8_e8m0_k32", "w13", ("fused",), None, None, None),
    )
    for qmode, sfmt, w13l, wls, w4wl, w4sf, w4bsm in moe_cases:
        for inter in (320, 1280):
            for num_tokens in (1, 16, 128, 512, 2048):
                q = moe_tuning.MoeDecodeQuery(
                    quant_mode=qmode,
                    quant_modes=(qmode,),
                    source_format=sfmt,
                    activation="silu",
                    io_dtype="bfloat16",
                    num_experts=512,
                    hidden_size=4096,
                    intermediate_size=inter,
                    num_tokens=num_tokens,
                    top_k=8,
                    routed_rows=num_tokens * 8,
                    route_num_experts=512,
                    route_logits_dtype=None,
                    apply_router_weight_on_input=False,
                    collect_activation_amax=False,
                    deterministic_output=False,
                    output_layout="token",
                    split_fc1_scales=False,
                    swiglu_limit=10.0,
                    swiglu_clamp_after_silu=True,
                    swiglu_alpha=None,
                    swiglu_beta=None,
                    w13_layout=w13l,
                    weight_layouts=wls,
                    w4a16_weight_layout=w4wl,
                    w4a16_scale_format=w4sf,
                    w4a16_block_size_m=w4bsm,
                    fast_math=True,
                    numerical_recipe=None,
                    shared_input_scales=(qmode == "nvfp4"),
                    prequantized_input=False,
                    csf_inline_scales=False,
                    controls=FrozenMapping({}),
                )
                moe_tuning.TUNING.validate_query(q, sm121)
                cfg = moe_tuning.TUNING.default_config(q, sm121)
                moe_tuning.TUNING.validate_config(q, cfg, sm121)
                if qmode == "w4a8_mx" and inter == 320 and num_tokens == 1:
                    assert cfg.backend == "micro"
                if qmode == "w4a8_mx" and inter == 320 and num_tokens >= 512:
                    assert cfg.backend == "dynamic" and cfg.dynamic_tile_m == 128

    # 2. Grouped router on SM121 (E=512, G=8, TG=4, K=8).
    for num_tokens in (1, 16, 128, 2048):
        rq = moe_tuning.MoeRouteQuery(
            num_tokens=num_tokens,
            num_experts=512,
            top_k=8,
            logits_dtype="float32",
            score_func="sigmoid",
            renormalize=True,
            has_correction_bias=True,
            has_image_correction_bias=False,
            has_image_mask=False,
            routed_scaling_factor=2.5,
            logits_row_stride=512,
            topk_row_stride=8,
            ids_row_stride=8,
            weights_row_stride=8,
            has_valid_tokens=True,
            num_groups=8,
            topk_group=4,
        )
        moe_tuning.ROUTE_TUNING.validate_query(rq, sm121)
        rcfg = moe_tuning.ROUTE_TUNING.default_config(rq, sm121)
        moe_tuning.ROUTE_TUNING.validate_config(rq, rcfg, sm121)
        assert rcfg.backend == "triton"

    # 3. dsa_indexer on SM121 (32 heads, topk=512 C4 blocks, FP8 cache).
    props = type(
        "_SM121Props",
        (),
        {"major": 12, "minor": 1, "multi_processor_count": 48, "name": "NVIDIA GB10"},
    )()
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _dev: props)
    monkeypatch.setattr(
        scratch,
        "effective_cooperative_sms",
        lambda _dev, reserve_sms=0, *, available_sms=None: max(
            1, (48 if available_sms is None else int(available_sms)) - int(reserve_sms)
        ),
    )
    dev = torch.device("cuda", 0)
    plan_dec_6 = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=32,
            max_q_rows=6,
            max_page_table_width=256,
            topk=512,
            mode="decode",
        )
    )
    assert plan_dec_6.layout.route == "paged_fused"
    plan_dec_8 = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=32,
            max_q_rows=8,
            max_page_table_width=256,
            topk=512,
            mode="decode",
        )
    )
    assert plan_dec_8.layout.route == "paged_tiled"
    assert plan_dec_8.layout.stream_scorer_ctas == _resolve_stream_scorer_ctas_for_sms(
        num_sms=48, q_rows=8, compute_capability=(12, 1)
    )
    assert plan_dec_8.layout.stream_scorer_ctas == 6
    plan_pre_512 = scratch.plan_indexer_scratch(
        scratch.B12XIndexerScratchCaps(
            device=dev,
            source_layout=scratch.INDEXER_SOURCE_LAYOUT_PAGED,
            num_q_heads=32,
            max_q_rows=512,
            max_page_table_width=256,
            topk=512,
            mode="prefill",
            shared_page_table=True,
        )
    )
    assert plan_pre_512.layout.route == "packed_contiguous"
    assert plan_pre_512.layout.prefill_block_k == resolve_contiguous_prefill_block_k(
        valid_q_rows=512, k_rows=8192, num_heads=32, compute_capability=(12, 1)
    )
    assert plan_pre_512.layout.prefill_block_k == 512

    dq = dsa_tuning.DsaIndexerQuery(
        source_layout="paged",
        mode="decode",
        dtype="bfloat16",
        kv_dtype="uint8",
        num_q_heads=32,
        num_idx_heads=1,
        max_q_rows=8,
        max_k_rows=8192,
        top_k=512,
        page_size=64,
        score_mode="relu_weighted",
        shared_page_table=False,
        max_page_table_width=256,
        route="auto",
        output_physical_slots=False,
        supertile_k=512,
        prefill_block_k=256,
        reserve_paged_logits=False,
        paged_logits_k_rows=0,
        operands=FrozenMapping({}),
        cache_format="fp8",
    )
    dsa_tuning.TUNING.validate_query(dq, sm121)
    dcfg = dsa_tuning.TUNING.default_config(dq, sm121)
    dsa_tuning.TUNING.validate_config(dq, dcfg, sm121)

    # 4. kda_prefill & gdn_decode (KDA) on SM121 (heads=16 TP4 & 64 TP1, head_dim=128).
    for heads in (16, 64):
        kq = kda_tuning.KdaPrefillQuery(
            heads=heads,
            head_dim=128,
            model_dtype="bfloat16",
            state_dtype="float32",
            qk_l2norm=True,
            checkpoint_export=True,
            max_tokens=2048,
            max_seqs=1,
        )
        kda_tuning.TUNING.validate_query(kq, sm121)
        kcfg = kda_tuning.TUNING.default_config(kq, sm121)
        kda_tuning.TUNING.validate_config(kq, kcfg, sm121)
        assert kcfg.stages == (2 if heads == 64 else 3)

        gq = gdn_tuning.GdnQuery(
            gate_activation="sigmoid",
            qk_l2norm=True,
            state_dtype="float32",
            key_heads=heads,
            value_heads=heads,
            max_seqs=16,
            max_tokens=32,
            state_index_columns=2,
            decay_mode="kda",
            recover_speculative_state=True,
        )
        gdn_tuning.TUNING.validate_query(gq, sm121)
        gcfg = gdn_tuning.TUNING.default_config(gq, sm121)
        gdn_tuning.TUNING.validate_config(gq, gcfg, sm121)
        assert gcfg.recurrent_block_v == 16


@pytest.mark.parametrize("gpu_arch", ["sm_121a", "sm_120a"])
def test_offline_sm12x_cute_compile_fused_router_permute_512_cpu(gpu_arch: str) -> None:
    """Verify FusedMoERouterPermuteKernel compiles offline for E=512 noaux_tc on SM121a & SM120a."""
    cuda = pytest.importorskip("cuda.bindings.driver")
    cutlass_cute = pytest.importorskip("cutlass.cute")
    from cutlass import Float32, Int32
    from cutlass.cute.runtime import make_fake_tensor

    from b12x.moe.fused_router_permute import (
        FusedMoERouterPermuteKernel,
        fused_router_permute_operands,
    )

    kernel = FusedMoERouterPermuteKernel(
        num_experts=512,
        top_k=8,
        routing_mode="noaux_tc",
        n_group=8,
        topk_group=4,
        renormalize=True,
        has_bias=True,
        logits_bf16=False,
        bias_bf16=False,
        use_pdl=False,
    )
    fake_tensors = tuple(
        make_fake_tensor(
            dtype,
            tuple(cutlass_cute.sym_int(32) for _ in range(rank)),
            tuple(cutlass_cute.sym_int(64) for _ in range(rank - 1)) + (1,),
            assumed_align=align,
        )
        for _, rank, dtype, align in fused_router_permute_operands(
            logits_bf16=False, has_bias=True, bias_bf16=False
        )
    )
    compiled = cutlass_cute.compile(
        kernel,
        *fake_tensors,
        Float32(2.5),
        Int32(16),
        cuda.CUstream(0),
        options=f"--gpu-arch={gpu_arch}",
    )
    assert compiled is not None


def test_apply_bailing_mrope_interleave_wrap_triton_fx_trace_and_strided_out_cpu() -> None:
    """W1-P0-1 regression: apply_bailing_mrope_interleave must trace through
    torch.library.wrap_triton under make_fx(..., tracing_mode='fake') without
    erasure, keep positions_3d/inv_freq live, and support strided q_out views
    (e.g. absorbed[:, :, 512:] with stride(1)==576, stride(2)==1)."""
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.func import functionalize
    from torch.fx.experimental.proxy_tensor import make_fx
    from triton.backends.compiler import GPUTarget

    from b12x.attention.mla_mrope import apply_bailing_mrope_interleave

    # 1. FX fake-tracing on CUDA FakeTensors across out-of-place, inplace, Q-only,
    #    and strided q_out = absorbed[:, :, 512:] (stride(1)=576, stride(2)=1).
    with FakeTensorMode():
        q_full = torch.empty((16, 64, 192), dtype=torch.bfloat16, device="cuda")
        k_full = torch.empty((16, 1, 576), dtype=torch.bfloat16, device="cuda")
        absorbed = torch.empty((16, 64, 576), dtype=torch.bfloat16, device="cuda")
        pos = torch.empty((3, 16), dtype=torch.int64, device="cuda")
        inv = torch.empty((32,), dtype=torch.float32, device="cuda")

        cases = (
            (
                "out_of_place_qk",
                lambda q, k, p, i: apply_bailing_mrope_interleave(
                    q[:, :, 128:], k[:, :, 512:], p, i
                ),
                (q_full, k_full, pos, inv),
                {"p_1", "i_1"},
            ),
            (
                "inplace_qk",
                lambda q, k, p, i: apply_bailing_mrope_interleave(
                    q[:, :, 128:], k[:, :, 512:], p, i, inplace=True
                ),
                (q_full, k_full, pos, inv),
                {"p_1", "i_1"},
            ),
            (
                "q_only_no_k",
                lambda q, p, i: apply_bailing_mrope_interleave(
                    q[:, :, 128:], None, p, i
                )[0],
                (q_full, pos, inv),
                {"p_1", "i_1"},
            ),
            (
                "strided_q_out_576",
                lambda q, k, p, i, a: (
                    apply_bailing_mrope_interleave(
                        q[:, :, 128:], k[:, :, 512:], p, i, q_out=a[:, :, 512:]
                    )[1],
                    a,
                ),
                (q_full, k_full, pos, inv, absorbed),
                {"p_1", "i_1"},
            ),
        )
        for label, fn, args, required_live in cases:
            gm = make_fx(fn, tracing_mode="fake")(*args)
            triton_nodes = [
                n
                for n in gm.graph.nodes
                if n.op == "call_function"
                and "triton_kernel_wrapper_mutation" in str(n.target)
            ]
            assert len(triton_nodes) == 1, f"{label}: missing wrap_triton node in {gm.graph}"
            placeholders = {
                n.name: len(n.users) for n in gm.graph.nodes if n.op == "placeholder"
            }
            for pname in required_live:
                assert placeholders.get(pname, 0) > 0, f"{label}: {pname} became dead"
            if label == "strided_q_out_576":
                kw = triton_nodes[0].kwargs["kwargs"]
                assert kw["q_stride_h"] == 192
                assert kw["q_out_stride_h"] == 576
                assert kw["k_stride_t"] == 576

        # Verify SM121 TTIR mutation analysis marks ONLY q_out_ptr (/ k_out_ptr).
        prev_active = triton.runtime.driver._active
        try:
            class _MockSM121Driver:
                def get_current_target(self):
                    return GPUTarget("cuda", 121, 32)

            triton.runtime.driver.set_active(_MockSM121Driver())
            gm_qk = make_fx(
                functionalize(
                    lambda q, k, p, i, a: (
                        apply_bailing_mrope_interleave(
                            q[:, :, 128:], k[:, :, 512:], p, i, q_out=a[:, :, 512:]
                        )[1],
                        a,
                    )
                ),
                tracing_mode="fake",
            )(q_full, k_full, pos, inv, absorbed)
            func_nodes_qk = [
                n
                for n in gm_qk.graph.nodes
                if "triton_kernel_wrapper_functional" in str(n.target)
            ]
            assert len(func_nodes_qk) == 1
            assert set(func_nodes_qk[0].kwargs["tensors_to_clone"]) == {
                "q_out_ptr",
                "k_out_ptr",
            }

            gm_q = make_fx(
                functionalize(
                    lambda q, p, i: apply_bailing_mrope_interleave(
                        q[:, :, 128:], None, p, i
                    )[0]
                ),
                tracing_mode="fake",
            )(q_full, pos, inv)
            func_nodes_q = [
                n
                for n in gm_q.graph.nodes
                if "triton_kernel_wrapper_functional" in str(n.target)
            ]
            assert len(func_nodes_q) == 1
            assert set(func_nodes_q[0].kwargs["tensors_to_clone"]) == {"q_out_ptr"}
        finally:
            triton.runtime.driver._active = prev_active

    # 2. CPU bit-exact parity for strided q_pe / k_pe / q_out (stride(1)==576, stride(2)==1).
    gen = torch.Generator(device="cpu").manual_seed(20261226)
    T, H = 12, 8
    inv_freq = _make_ling33_inv_freq()
    pos3d = _make_multimodal_positions_3d(T)
    q_full_cpu = torch.randn((T, H, 192), generator=gen, dtype=torch.bfloat16)
    kv_full_cpu = torch.randn((T, 1, 576), generator=gen, dtype=torch.bfloat16)
    absorbed_cpu = torch.randn((T, H, 576), generator=gen, dtype=torch.bfloat16)
    nope_orig = absorbed_cpu[:, :, :512].clone()

    q_pe = q_full_cpu[:, :, 128:]
    k_pe = kv_full_cpu[:, :, 512:]
    q_dst = absorbed_cpu[:, :, 512:]
    assert q_pe.stride() == (H * 192, 192, 1)
    assert q_dst.stride() == (H * 576, 576, 1)

    q_got, k_got = apply_bailing_mrope_interleave(
        q_pe, k_pe, pos3d, inv_freq, q_out=q_dst
    )
    assert q_got.data_ptr() == q_dst.data_ptr()
    assert torch.equal(absorbed_cpu[:, :, :512], nope_orig)

    cos_hf, sin_hf = _hf_rotary_embedding(
        pos3d[:, None, :], inv_freq, [8, 12, 12], dtype=torch.bfloat16
    )
    q_ref, k_ref = _hf_apply_rotary_pos_emb_interleave(
        q_pe.unsqueeze(0).transpose(1, 2),
        k_pe.unsqueeze(0).transpose(1, 2),
        cos_hf,
        sin_hf,
    )
    assert torch.equal(absorbed_cpu[:, :, 512:], q_ref.transpose(1, 2).squeeze(0))
    assert torch.equal(k_got, k_ref.transpose(1, 2).squeeze(0))

    # Reject non-unit inner stride on q_out consistently on CPU.
    bad_q_out = torch.empty((T, 64, H), dtype=torch.bfloat16).transpose(1, 2)
    with pytest.raises(ValueError, match="contiguous in the last dimension"):
        apply_bailing_mrope_interleave(q_pe, None, pos3d, inv_freq, q_out=bad_q_out)


def test_fused_moe_state_run_sparse_grouped_route_check_cpu() -> None:
    """W1-P1-2 regression: _FusedMoeState.run_sparse must forward num_groups and
    topk_group into its synthetic _Route object so _check_route accepts grouped
    bindings (e.g. num_groups=8, topk_group=4) and rejects mismatched ones."""
    from types import SimpleNamespace

    from b12x.moe.fused_moe import _impl as moe_impl
    from b12x.moe.fused_moe._preparation import _FusedMoeState
    from b12x.moe.fused_moe._tuning import MoeRouteQuery

    route_query = MoeRouteQuery(
        num_tokens=4,
        num_experts=512,
        top_k=8,
        logits_dtype="float32",
        score_func="sigmoid",
        renormalize=True,
        has_correction_bias=True,
        has_image_correction_bias=False,
        has_image_mask=False,
        routed_scaling_factor=2.5,
        logits_row_stride=512,
        topk_row_stride=8,
        ids_row_stride=8,
        weights_row_stride=8,
        has_valid_tokens=False,
        num_groups=8,
        topk_group=4,
    )
    caps = SimpleNamespace(
        w4a16_fast_math=True,
        quant_mode="w4a8_mx",
        swiglu_limit=10.0,
        swiglu_clamp_after_silu=True,
        swiglu_alpha=None,
        swiglu_beta=None,
        relu2_clamp_scale=None,
        k=4096,
        num_topk=8,
        apply_router_weight_on_input=False,
    )
    state = object.__new__(_FusedMoeState)
    object.__setattr__(state, "route_query", route_query)
    object.__setattr__(state, "config", object())
    object.__setattr__(state, "experts", SimpleNamespace(_impl=SimpleNamespace(activation="silu")))
    object.__setattr__(state, "scratch", SimpleNamespace(caps=caps))

    hidden = torch.zeros((4, 4096), dtype=torch.bfloat16)
    logits = torch.zeros((4, 512), dtype=torch.float32)
    bias = torch.zeros((512,), dtype=torch.float32)

    # 1. Direct _check_route check for matching vs mismatched group settings.
    matching_route = SimpleNamespace(
        score_func="sigmoid",
        renormalize=True,
        routed_scaling_factor=2.5,
        num_groups=8,
        topk_group=4,
        correction_bias=bias,
        image_correction_bias=None,
        image_mask=None,
        num_valid_tokens=None,
    )
    state._check_route(matching_route)

    for bad_fields in ({"num_groups": 1}, {"topk_group": 2}):
        bad_route = SimpleNamespace(**{**vars(matching_route), **bad_fields})
        with pytest.raises(ValueError, match="route binding differs"):
            state._check_route(bad_route)

    # 2. Full _FusedMoeState.run_sparse path with matching num_groups=8, topk_group=4:
    #    must pass _check_route cleanly and proceed to the scratch-pool type check
    #    (NOT raise ValueError("route binding differs...")).
    good_binding = moe_impl.TPMoESparseFP4Binding(
        hidden_states=hidden,
        experts=state.experts._impl,
        scratch=object(),
        top_k=8,
        router_logits=logits,
        renormalize_topk=True,
        score_func="sigmoid",
        correction_bias=bias,
        routed_scaling_factor=2.5,
        num_groups=8,
        topk_group=4,
        swiglu_limit=10.0,
        swiglu_clamp_after_silu=True,
    )
    with pytest.raises(TypeError, match="TPMoEWorkspacePool"):
        state.run_sparse(good_binding)

    # 3. Mismatched num_groups=1 or topk_group=2 on run_sparse must be rejected by _check_route.
    for bad_ng, bad_tg in ((1, 1), (8, 2)):
        bad_binding = moe_impl.TPMoESparseFP4Binding(
            hidden_states=hidden,
            experts=state.experts._impl,
            scratch=object(),
            top_k=8,
            router_logits=logits,
            renormalize_topk=True,
            score_func="sigmoid",
            correction_bias=bias,
            routed_scaling_factor=2.5,
            num_groups=bad_ng,
            topk_group=bad_tg,
            swiglu_limit=10.0,
            swiglu_clamp_after_silu=True,
        )
        with pytest.raises(ValueError, match="route binding differs"):
            state.run_sparse(bad_binding)
