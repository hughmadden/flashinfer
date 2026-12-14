"""GPU numerical-parity tests for native SM120 H24 MLA prefill/decode, merge, metadata, and compress."""

from __future__ import annotations

import math

import pytest
import torch

_SM_SCALE = 1.0 / math.sqrt(512.0)


def _make_dsv41_caches(device, gen, *, swa_len: int, idx_len: int, page_size: int = 64):
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )

    n_swa = max(((swa_len + page_size - 1) // page_size) * page_size, page_size)
    swa_kv = (torch.randn((n_swa, 512), device=device, generator=gen) * 0.25).bfloat16()
    swa_cache = pack_deepseek_v41_cache_reference(
        swa_kv, page_size=page_size, cache_kind="swa"
    )
    n_idx = max(((idx_len + page_size - 1) // page_size) * page_size, page_size)
    idx_kv = (torch.randn((n_idx, 512), device=device, generator=gen) * 0.25).bfloat16()
    idx_cache = pack_deepseek_v41_cache_reference(
        idx_kv, page_size=page_size, cache_kind="indexed"
    )
    return swa_cache, idx_cache


def _apply_q_rope_ref(q: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    out = q.clone()
    tail = out[..., 448:512].float()
    even = tail[..., 0::2]
    odd = tail[..., 1::2]
    cos = angles[:, :32].unsqueeze(1)
    sin = angles[:, 32:64].unsqueeze(1)
    rot_e = even * cos - odd * sin
    rot_o = odd * cos + even * sin
    rot = torch.empty_like(tail)
    rot[..., 0::2] = rot_e
    rot[..., 1::2] = rot_o
    out[..., 448:512] = rot.bfloat16()
    return out


@pytest.mark.parametrize(
    ("rows", "swa_w", "idx_w", "use_rope", "use_sink"),
    [
        (32, 128, 256, False, True),  # H24PrefillSplitKernel (<= 128 rows)
        (130, 128, 256, False, True),  # H24PrefillKernel V2 single-pass (> 128 rows)
        (140, 128, 256, True, True),  # H24PrefillKernel V2 + fused Q-RoPE
        (64, 128, 0, False, False),  # single-cache SWA only
    ],
)
def test_h24_prefill_native_parity_vs_mg_reference(
    rows: int, swa_w: int, idx_w: int, use_rope: bool, use_sink: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    page_size = 64
    gen = torch.Generator(device=device).manual_seed(
        2400 + rows + idx_w + int(use_rope)
    )
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=max(swa_w, 64), idx_len=max(idx_w, 64), page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = (
        (torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1)
        if use_sink
        else None
    )
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()

    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    swa_lengths[0] = 0
    swa_lengths[1] = min(19, swa_w)

    extra_kwargs = {}
    if idx_w > 0:
        idx_indices = (
            torch.arange(idx_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)
        idx_lengths[0] = 0
        idx_lengths[1] = min(37, idx_w)
        extra_kwargs = dict(
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
        )

    out_h24, lse_h24 = run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        traits_override=traits,
        mg_enabled=True,
        q_angles=angles if use_rope else None,
        use_h24=True,
        **extra_kwargs,
    )
    out_ref, lse_ref = run_unified_prefill(
        q=_apply_q_rope_ref(q, angles) if use_rope else q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        traits_override=traits,
        mg_enabled=True,
        use_h24=False,
        **extra_kwargs,
    )
    torch.cuda.synchronize(device)

    max_o_err = (out_h24.float() - out_ref.float()).abs().max().item()
    assert max_o_err <= 2e-2, f"H24 prefill max O err {max_o_err}"
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse_h24), finite)
    if finite.any():
        max_lse_err = (lse_h24[finite] - lse_ref[finite]).abs().max().item()
        assert max_lse_err <= 5e-3, f"H24 prefill max LSE err {max_lse_err}"


@pytest.mark.parametrize("rows", [32, 130])
def test_h24_prefill_fused_mxfp8_tdg_parity(rows: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
    from b12x.gemm._shared.wo_mxfp8 import (
        empty_mxfp8_rows_for_dense_gemm,
        quantize_wo_a_input_inv_rope_mxfp8,
    )

    device = torch.device("cuda")
    page_size = 64
    gen = torch.Generator(device=device).manual_seed(2490 + rows)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=128, idx_len=256, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(128, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(256, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), 128, device=device, dtype=torch.int32)
    idx_lengths = torch.full((rows,), 256, device=device, dtype=torch.int32)
    swa_lengths[0] = 0
    idx_lengths[0] = 0
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    inv_angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()

    # BF16 H24 output -> reference WO inv-RoPE MXFP8 quant
    out_bf16, lse_bf16 = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        num_splits=1 if rows > 128 else 4,
    )
    groups, hpg = 3, 8
    xq_ref = empty_mxfp8_rows_for_dense_gemm(
        rows, hpg * 512, num_groups=groups, device=device
    )
    positions = torch.arange(rows, device=device, dtype=torch.int64)
    quantize_wo_a_input_inv_rope_mxfp8(
        out_bf16,
        positions,
        inv_angles,
        groups=groups,
        heads_per_group=hpg,
        nope_dim=448,
        rope_dim=64,
        out=xq_ref,
    )

    xq_h24 = empty_mxfp8_rows_for_dense_gemm(
        rows, hpg * 512, num_groups=groups, device=device
    )
    _, _, lse_mxfp8 = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        out_mxfp8_values=xq_h24.values,
        out_mxfp8_scale_mma=xq_h24.scale_mma,
        inv_rope_angles=inv_angles,
        mxfp8_heads_per_group=hpg,
        num_splits=1 if rows > 128 else 4,
    )
    torch.cuda.synchronize(device)

    # Non-empty rows match bit-exact on MXFP8 values and scale_mma!
    assert torch.equal(
        xq_h24.values[1:].view(torch.uint8), xq_ref.values[1:].view(torch.uint8)
    )
    assert torch.equal(
        xq_h24.scale_mma.view(torch.uint8), xq_ref.scale_mma.view(torch.uint8)
    )
    assert (lse_mxfp8 - lse_bf16).abs().max().item() <= 1e-4


def _make_decode_workspace(
    rows: int, heads: int, max_splits: int, device: torch.device
):
    from types import SimpleNamespace

    storage = torch.empty(
        rows * heads * max_splits * 512, dtype=torch.bfloat16, device=device
    )
    tmp_output = storage.as_strided(
        (rows, heads, max_splits, 512),
        (heads * 512, 512, rows * heads * 512, 1),
    )
    return SimpleNamespace(
        max_chunks_per_row=max_splits,
        num_chunks_value=max_splits,
        tmp_output=tmp_output,
        tmp_lse=torch.empty(
            (rows, heads, max_splits), dtype=torch.float32, device=device
        ),
        output_buffer=torch.empty(
            (rows, heads, 512), dtype=torch.bfloat16, device=device
        ),
        final_lse=torch.empty((rows, heads), dtype=torch.float32, device=device),
        num_chunks_ptr=torch.full((1,), max_splits, dtype=torch.int32, device=device),
    )


@pytest.mark.parametrize("rows", [1, 6, 16, 48, 64])
@pytest.mark.parametrize("use_rope", [False, True])
def test_h24_decode_native_parity_vs_16_plus_8_reference(
    rows: int, use_rope: bool
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.kernel import run_unified_decode
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    page_size = 64
    swa_w, idx_w = 512, 1024
    gen = torch.Generator(device=device).manual_seed(3400 + rows * 17 + int(use_rope))
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()

    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)
    if rows > 1:
        swa_lengths[0] = 0
        idx_lengths[0] = 0

    ws_h24 = _make_decode_workspace(rows, 24, 32, device)
    ws_ref = _make_decode_workspace(rows, 24, 32, device)

    out_h24, lse_h24 = run_unified_decode(
        q_all=q,
        swa_k_cache=swa_cache,
        swa_indices=swa_indices,
        swa_topk_lengths=swa_lengths,
        workspace=ws_h24,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=sink,
        return_lse=True,
        v41_compute_mode="bf16",
        traits_override=traits,
        q_angles=angles if use_rope else None,
        use_h24=True,
    )
    out_ref, lse_ref = run_unified_decode(
        q_all=_apply_q_rope_ref(q, angles) if use_rope else q,
        swa_k_cache=swa_cache,
        swa_indices=swa_indices,
        swa_topk_lengths=swa_lengths,
        workspace=ws_ref,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_indices,
        indexed_topk_lengths=idx_lengths,
        indexed_page_size=page_size,
        attn_sink=sink,
        return_lse=True,
        v41_compute_mode="bf16",
        traits_override=traits,
        use_h24=False,
    )
    torch.cuda.synchronize(device)

    max_o_err = (out_h24.float() - out_ref.float()).abs().max().item()
    assert max_o_err <= 2e-2, (
        f"H24 decode (M={rows}, rope={use_rope}) max O err {max_o_err}"
    )
    max_lse_err = (lse_h24 - lse_ref).abs().max().item()
    assert max_lse_err <= 5e-3, f"H24 decode (M={rows}) max LSE err {max_lse_err}"


def test_h24_decode_c1_cw32_and_c16_cw32_direct() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.h24_decode import run_h24_decode
    from b12x.attention._shared.mla.kernel import run_unified_decode
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    page_size = 64
    swa_w, idx_w = 512, 2048
    gen = torch.Generator(device=device).manual_seed(3555)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1

    # Also build an equivalent SPLIT_SWA representation (64 history tokens + 64 tail tokens per block)
    num_blocks = swa_w // 128
    swa_u8_blocks = swa_cache[: swa_w // page_size].view(num_blocks, 2, page_size, 528)
    hist_cache = swa_u8_blocks[:, 0].contiguous().view(num_blocks, page_size * 528)
    tail_cache = swa_u8_blocks[:, 1].contiguous().view(num_blocks, page_size * 528)
    hist_rows = torch.arange(num_blocks, device=device, dtype=torch.int64)

    for rows, num_splits, cw, fused_merge, use_split_swa in [
        (6, 20, 32, False, True),  # C1_CW32 S=20 + SPLIT_SWA
        (64, 4, 32, False, False),  # C16_CW32 S=4 + balanced ranges
        (48, 4, 64, True, False),  # CW64 S=4 + atomic FUSED_MERGE + balanced ranges
        (64, 4, 64, True, True),  # CW64 S=4 + atomic FUSED_MERGE + SPLIT_SWA
    ]:
        q = (
            torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25
        ).bfloat16()
        swa_indices = (
            torch.arange(swa_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        idx_indices = (
            torch.arange(idx_w, device=device, dtype=torch.int32)
            .unsqueeze(0)
            .expand(rows, -1)
            .contiguous()
        )
        swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
        idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)

        out_h24 = run_h24_decode(
            q,
            tail_cache if use_split_swa else swa_cache,
            swa_indices,
            swa_lengths,
            sm_scale=_SM_SCALE,
            swa_page_size=page_size,
            indexed_k_cache=idx_cache,
            indexed_indices=idx_indices,
            indexed_topk_lengths=idx_lengths,
            indexed_page_size=page_size,
            attn_sink=sink,
            return_lse=False,
            swa_history=hist_cache if use_split_swa else None,
            swa_history_rows=hist_rows if use_split_swa else None,
            swa_history_tokens=page_size,
            num_splits=num_splits,
            cand_window=cw,
            fused_merge=fused_merge,
        )
        ws_ref = _make_decode_workspace(rows, 24, 32, device)
        out_ref = run_unified_decode(
            q_all=q,
            swa_k_cache=swa_cache,
            swa_indices=swa_indices,
            swa_topk_lengths=swa_lengths,
            workspace=ws_ref,
            sm_scale=_SM_SCALE,
            swa_page_size=page_size,
            indexed_k_cache=idx_cache,
            indexed_indices=idx_indices,
            indexed_topk_lengths=idx_lengths,
            indexed_page_size=page_size,
            attn_sink=sink,
            return_lse=False,
            v41_compute_mode="bf16",
            traits_override=traits,
            use_h24=False,
        )
        torch.cuda.synchronize(device)
        max_o_err = (out_h24.float() - out_ref.float()).abs().max().item()
        assert max_o_err <= 2e-2, (
            f"M={rows} S={num_splits} cw={cw} fused={fused_merge} split_swa={use_split_swa}: "
            f"max O err {max_o_err}"
        )


@pytest.mark.parametrize("rows,num_splits", [(4, 20), (48, 4), (64, 5), (128, 4)])
def test_mla_merge_split_d_c1_fast_reg_direct_parity(
    rows: int, num_splits: int
) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.merge import run_sparse_mla_split_decode_merge

    device = torch.device("cuda")
    heads, d_v = 24, 512
    gen = torch.Generator(device=device).manual_seed(7700 + rows * 31 + num_splits)
    storage = torch.empty(
        rows * heads * num_splits * d_v, dtype=torch.bfloat16, device=device
    )
    mid_out = storage.as_strided(
        (rows, heads, num_splits, d_v),
        (heads * d_v, d_v, rows * heads * d_v, 1),
    )
    mid_out.copy_(
        (
            torch.randn((rows, heads, num_splits, d_v), device=device, generator=gen)
            * 0.5
        ).bfloat16()
    )
    mid_lse = (
        torch.randn(
            (rows, heads, num_splits), device=device, dtype=torch.float32, generator=gen
        )
        * 2.0
    )
    mid_lse[:, :, -1] = float("-inf")
    attn_sink = (
        torch.randn((heads,), device=device, dtype=torch.float32, generator=gen) * 0.2
    )
    num_chunks_ptr = torch.full((1,), num_splits, dtype=torch.int32, device=device)

    out = torch.empty((rows, heads, d_v), dtype=torch.bfloat16, device=device)
    run_sparse_mla_split_decode_merge(
        tmp_output=mid_out,
        tmp_lse=mid_lse,
        num_chunks_ptr=num_chunks_ptr,
        num_chunks=num_splits,
        attn_sink=attn_sink,
        output=out,
    )
    torch.cuda.synchronize(device)

    # Exact FP32 reference in base-2 log space
    sink_log2 = attn_sink.view(1, heads, 1) * (1.0 / math.log(2.0))
    all_lse = torch.cat([mid_lse, sink_log2.expand(rows, heads, 1)], dim=-1)
    m = all_lse.max(dim=-1, keepdim=True).values
    w = torch.exp2(mid_lse - m)
    w_sink = torch.exp2(sink_log2 - m)
    denom = w.sum(dim=-1, keepdim=True) + w_sink
    ref_out = ((w.unsqueeze(-1) * mid_out.float()).sum(dim=2) / denom).bfloat16()

    assert (out.float() - ref_out.float()).abs().max().item() <= 2e-2


@pytest.mark.parametrize("page_size", [64, 128, 96])
@pytest.mark.parametrize("use_request_ids", [False, True])
def test_fast_map_indexed_pages_parity(page_size: int, use_request_ids: bool) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention.compressed_sparse_mla._metadata import map_indexed_pages

    device = torch.device("cuda")
    rows, topk, n_pages, pool_pages = 37, 2048, 32, 600
    gen = torch.Generator(device=device).manual_seed(
        8100 + page_size + int(use_request_ids)
    )
    num_reqs = 5 if use_request_ids else rows
    page_table = torch.randint(
        0,
        pool_pages,
        (num_reqs, n_pages),
        device=device,
        dtype=torch.int32,
        generator=gen,
    )
    request_ids = (
        torch.randint(
            0, num_reqs, (rows,), device=device, dtype=torch.int32, generator=gen
        )
        if use_request_ids
        else None
    )
    raw = torch.randint(
        -4,
        n_pages * page_size,
        (rows, topk),
        device=device,
        dtype=torch.int32,
        generator=gen,
    )
    lengths = torch.randint(
        0, topk + 1, (rows,), device=device, dtype=torch.int32, generator=gen
    )
    lengths[0] = 0
    storage = torch.empty((rows * topk,), device=device, dtype=torch.int32)

    out = map_indexed_pages(
        raw,
        lengths,
        page_table,
        storage,
        page_size=page_size,
        num_pages=pool_pages,
        request_ids=request_ids,
    )
    torch.cuda.synchronize(device)

    pt_row = page_table[request_ids.long()] if use_request_ids else page_table
    cols = torch.arange(topk, device=device, dtype=torch.int32).unsqueeze(0)
    valid = (cols < lengths.unsqueeze(1)) & (raw >= 0) & (raw < n_pages * page_size)
    safe = raw.clamp(min=0, max=n_pages * page_size - 1)
    pcol = safe // page_size
    off = safe % page_size
    phys_page = pt_row.gather(1, pcol.long())
    ref = torch.where(
        valid & (phys_page >= 0) & (phys_page < pool_pages),
        phys_page * page_size + off,
        torch.full_like(raw, -1),
    )
    assert torch.equal(out, ref)


def test_mla_compress_skip_commit_parity() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention import mla_compress as op
    from b12x.preparation import PreparedCall, PreparationSession

    device = torch.device("cuda")
    caps = op.Caps(device=device, max_tokens=16, max_requests=4, max_states=8, ratio=2)
    gen = torch.Generator(device=device).manual_seed(9201)
    values = torch.randn((16, 512), dtype=torch.float32, device=device, generator=gen)
    gates = torch.randn((16, 512), dtype=torch.float32, device=device, generator=gen)
    weight = torch.randn((512,), dtype=torch.float32, device=device, generator=gen)
    qsl = torch.tensor([0, 4, 7, 11, 16], dtype=torch.int32, device=device)
    positions = torch.tensor([0, 2, 4, 6], dtype=torch.int64, device=device)
    state_ids = torch.tensor([0, 1, 2, 3], dtype=torch.int64, device=device)
    dst_slots = torch.arange(16, dtype=torch.int64, device=device)
    live_counts = torch.tensor([16, 4], dtype=torch.int32, device=device)

    pending_v_a = torch.zeros((8, 512), dtype=torch.float32, device=device)
    pending_g_a = torch.zeros((8, 512), dtype=torch.float32, device=device)
    pending_p_a = torch.full((8,), -1, dtype=torch.int64, device=device)
    out_a = torch.empty((16, 512), dtype=torch.bfloat16, device=device)
    emitted_a = torch.empty((16,), dtype=torch.bool, device=device)
    eslots_a = torch.empty((16,), dtype=torch.int64, device=device)

    pending_v_b = pending_v_a.clone()
    pending_g_b = pending_g_a.clone()
    pending_p_b = pending_p_a.clone()
    out_b = torch.empty_like(out_a)
    emitted_b = torch.empty_like(emitted_a)
    eslots_b = torch.empty_like(eslots_a)

    declaration = op.plan(caps)

    def _prepare_call(state):
        b = state.bind(
            values=values,
            gates=gates,
            weight=weight,
            query_start_loc=qsl,
            positions=positions,
            state_ids=state_ids,
            destination_slots=dst_slots,
            live_counts=live_counts,
            pending_values=pending_v_a,
            pending_gates=pending_g_a,
            pending_position=pending_p_a,
            out=out_a,
            emitted=emitted_a,
            emitted_slots=eslots_a,
        )
        return PreparedCall(run=lambda: state.run(b))

    with PreparationSession(
        device=device, autotune=False, compile_workers=2
    ) as session:
        prepared = session.prepare(
            (declaration.request(name="mla-compress-skip", prepare_call=_prepare_call),)
        )
        plan = prepared.plans["mla-compress-skip"]

        pending_v_a.zero_()
        pending_g_a.zero_()
        pending_p_a.fill_(-1)
        binding_a = op.bind(
            plan,
            values=values,
            gates=gates,
            weight=weight,
            query_start_loc=qsl,
            positions=positions,
            state_ids=state_ids,
            destination_slots=dst_slots,
            live_counts=live_counts,
            pending_values=pending_v_a,
            pending_gates=pending_g_a,
            pending_position=pending_p_a,
            out=out_a,
            emitted=emitted_a,
            emitted_slots=eslots_a,
        )
        binding_b = op.bind(
            plan,
            values=values,
            gates=gates,
            weight=weight,
            query_start_loc=qsl,
            positions=positions,
            state_ids=state_ids,
            destination_slots=dst_slots,
            live_counts=live_counts,
            pending_values=pending_v_b,
            pending_gates=pending_g_b,
            pending_position=pending_p_b,
            out=out_b,
            emitted=emitted_b,
            emitted_slots=eslots_b,
        )

        op.run(binding_a, skip_commit=False)
        op.run(binding_b, skip_commit=True)
        torch.cuda.synchronize(device)

    assert torch.equal(emitted_a, emitted_b)
    assert torch.equal(out_a[emitted_a], out_b[emitted_b])
    assert torch.equal(eslots_a[emitted_a], eslots_b[emitted_b])
    # skip_commit=True must leave pending state untouched while skip_commit=False commits odd trailing tokens
    assert torch.all(pending_p_b == -1)
    assert (pending_p_a != -1).any()


def test_h24_prefill_split_adaptive_s1_zero_active_tiles_no_deadlock() -> None:
    """Regression for SMEM WAR race: adaptive_s1=True, live_rows=95 (rows 0..31 empty), SWA=0 & extra>3 tiles."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill
    from b12x.attention._shared.mla.prefill import run_unified_prefill
    from b12x.attention._shared.mla.traits import (
        ComputeMode,
        ModelType,
        ScaleFormat,
        make_unified_traits,
    )

    device = torch.device("cuda")
    page_size = 64
    rows = 127  # 32 empty rows (0..31) + 95 live rows (32..126) -> live_rows == 95 < 96
    swa_w, idx_w = (
        128,
        512,
    )  # extra_valid_tiles = 8 > 3; split 0 has section_len=0 -> active_tiles=0
    gen = torch.Generator(device=device).manual_seed(34401)
    traits = make_unified_traits(
        ModelType.DSV41, ComputeMode.BF16, ScaleFormat.NVFP4_E4M3, fp8_rope=False
    )
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    # Rows 0..31 completely empty; rows 32..126 have section_len=0 and extra_section_len=512.
    swa_lengths = torch.zeros((rows,), device=device, dtype=torch.int32)
    idx_lengths = torch.zeros((rows,), device=device, dtype=torch.int32)
    idx_lengths[32:] = idx_w

    out_ref, lse_ref = run_unified_prefill(
        q=q,
        kv_cache=swa_cache,
        topk_indices=swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        traits_override=traits,
        use_h24=False,
    )
    for _ in range(8):
        out_h24, lse_h24 = run_h24_prefill(
            q=q,
            kv_cache=swa_cache,
            topk_indices=swa_indices,
            sm_scale=_SM_SCALE,
            page_block_size=page_size,
            topk_length=swa_lengths,
            attn_sink=sink,
            extra_kv_cache=idx_cache,
            extra_indices=idx_indices,
            extra_topk_length=idx_lengths,
            extra_page_block_size=page_size,
            num_splits=4,
            adaptive_s1=True,
            adaptive_s1_min_live=96,
        )
    torch.cuda.synchronize(device)
    max_o_err = (out_h24.float() - out_ref.float()).abs().max().item()
    assert max_o_err <= 2e-2, f"adaptive_s1 zero-active-tiles max O err {max_o_err}"
    max_lse_err = (lse_h24[32:] - lse_ref[32:]).abs().max().item()
    assert max_lse_err <= 5e-3, (
        f"adaptive_s1 zero-active-tiles max LSE err {max_lse_err}"
    )


def test_prepared_h24_decode_and_split_prefill_cuda_graph_capture_and_stride_guards() -> (
    None
):
    """Verify prepared H24 decode (fused_merge) & split-KV prefill capture into CUDA graphs with zero replay allocs."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x._lib.device_constants import clear_device_constants
    from b12x.attention import compressed_sparse_mla as csm
    from b12x.attention._shared.mla.h24_prefill import H24PrefillLaunch, run_h24_prefill
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", torch.cuda.current_device())
    page_size = 64
    swa_w, idx_w = 512, 1024
    gen = torch.Generator(device=device).manual_seed(34402)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1

    # 1. Prepared H24 decode (fused_merge=True): clear device constants BEFORE prepare so materialize must prewarm.
    clear_device_constants()
    rows_dec = 48
    q_dec = (
        torch.randn((rows_dec, 24, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    swa_idx_dec = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows_dec, -1)
        .contiguous()
    )
    idx_idx_dec = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows_dec, -1)
        .contiguous()
    )
    swa_len_dec = torch.full((rows_dec,), swa_w, device=device, dtype=torch.int32)
    idx_len_dec = torch.full((rows_dec,), idx_w, device=device, dtype=torch.int32)
    out_dec = torch.empty((rows_dec, 24, 512), device=device, dtype=torch.bfloat16)

    dec_caps = csm.Caps(
        device=device,
        num_q_heads=24,
        max_q_rows=rows_dec,
        max_width=swa_w + idx_w,
        swa_width=swa_w,
        indexed_width=idx_w,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        cache_format="deepseek_v41",
        mode="decode",
        compute_mode="bf16",
        use_cuda_graph=True,
        output_mode="provided",
    )
    dec_inv = csm.invocation_from_tensors(
        q=q_dec,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=sink,
        out=out_dec,
        return_lse=False,
    )
    dec_scratch_holder = []

    def _prep_dec(state):
        spec = state.scratch_specs()[0]
        buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        dec_scratch_holder.append(buf)
        b = state.bind_for_preparation(
            scratch=buf,
            q=q_dec,
            swa_indices=swa_idx_dec,
            swa_lengths=swa_len_dec,
            indexed_indices=idx_idx_dec,
            indexed_lengths=idx_len_dec,
        )
        return PreparedCall(
            run=lambda: state.run(
                b,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                sm_scale=_SM_SCALE,
                attn_sink=sink,
                out=out_dec,
            )
        )

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        dec_plan = csm.plan(dec_caps, invocation=dec_inv)
        sess.prepare((dec_plan.request(name="h24_dec_cg", prepare_call=_prep_dec),))
        dec_binding = csm.bind(
            dec_plan,
            scratch=dec_scratch_holder[0],
            q=q_dec,
            swa_indices=swa_idx_dec,
            swa_lengths=swa_len_dec,
            indexed_indices=idx_idx_dec,
            indexed_lengths=idx_len_dec,
        )
        # Clear device constants AGAIN to prove materialize-owned h24_split_arrive avoids capture crash?
        # No — materialize prewarmed it! Capture IMMEDIATELY on a fresh non-default stream WITHOUT eager replay.
        torch.cuda.synchronize(device)
        g_dec = torch.cuda.CUDAGraph()
        s_dec = torch.cuda.Stream(device=device)
        s_dec.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s_dec):
            with torch.cuda.graph(g_dec, stream=s_dec):
                csm.run(
                    plan=dec_plan,
                    binding=dec_binding,
                    swa_k_cache=swa_cache,
                    indexed_k_cache=idx_cache,
                    sm_scale=_SM_SCALE,
                    attn_sink=sink,
                    out=out_dec,
                )
        torch.cuda.current_stream(device).wait_stream(s_dec)
        out_dec.zero_()
        g_dec.replay()
        torch.cuda.synchronize(device)
        out_dec_graph = out_dec.clone()
        out_dec.zero_()
        csm.run(
            plan=dec_plan,
            binding=dec_binding,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            sm_scale=_SM_SCALE,
            attn_sink=sink,
            out=out_dec,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_dec_graph, out_dec, atol=1e-3, rtol=1e-3)

    # 2. Prepared H24 split-KV prefill (rows=32 <= 128): CUDA graph capture + zero dynamic alloc + stride validation.
    clear_device_constants()
    rows_pf = 32
    q_pf = (
        torch.randn((rows_pf, 24, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    swa_idx_pf = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows_pf, -1)
        .contiguous()
    )
    idx_idx_pf = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows_pf, -1)
        .contiguous()
    )
    swa_len_pf = torch.full((rows_pf,), swa_w, device=device, dtype=torch.int32)
    idx_len_pf = torch.full((rows_pf,), idx_w, device=device, dtype=torch.int32)
    out_pf = torch.empty((rows_pf, 24, 512), device=device, dtype=torch.bfloat16)

    pf_caps = csm.Caps(
        device=device,
        num_q_heads=24,
        max_q_rows=rows_pf,
        max_width=swa_w + idx_w,
        swa_width=swa_w,
        indexed_width=idx_w,
        swa_page_size=page_size,
        indexed_page_size=page_size,
        cache_format="deepseek_v41",
        mode="extend",
        compute_mode="bf16",
        use_cuda_graph=True,
        output_mode="provided",
    )
    pf_inv = csm.invocation_from_tensors(
        q=q_pf,
        swa_k_cache=swa_cache,
        indexed_k_cache=idx_cache,
        attn_sink=sink,
        out=out_pf,
        return_lse=False,
    )
    pf_scratch_holder = []
    pf_state_holder = []

    def _prep_pf(state):
        pf_state_holder.append(state)
        spec = state.scratch_specs()[0]
        buf = torch.empty(spec.shape, dtype=spec.dtype, device=spec.device)
        pf_scratch_holder.append(buf)
        b = state.bind_for_preparation(
            scratch=buf,
            q=q_pf,
            swa_indices=swa_idx_pf,
            swa_lengths=swa_len_pf,
            indexed_indices=idx_idx_pf,
            indexed_lengths=idx_len_pf,
        )
        return PreparedCall(
            run=lambda: state.run(
                b,
                swa_k_cache=swa_cache,
                indexed_k_cache=idx_cache,
                sm_scale=_SM_SCALE,
                attn_sink=sink,
                out=out_pf,
            )
        )

    with PreparationSession(device=device, autotune=False, compile_workers=2) as sess:
        pf_plan = csm.plan(pf_caps, invocation=pf_inv)
        sess.prepare((pf_plan.request(name="h24_pf_cg", prepare_call=_prep_pf),))
        pf_state = pf_state_holder[0]
        assert pf_state.h24_prefill_splits > 1
        assert isinstance(pf_state.launch[0], H24PrefillLaunch)
        assert pf_state.launch[0].mid_out_stride is not None
        assert pf_state.launch[0].mid_lse_stride is not None

        pf_binding = csm.bind(
            pf_plan,
            scratch=pf_scratch_holder[0],
            q=q_pf,
            swa_indices=swa_idx_pf,
            swa_lengths=swa_len_pf,
            indexed_indices=idx_idx_pf,
            indexed_lengths=idx_len_pf,
        )
        assert pf_binding.scratch.h24_mid_out is not None
        assert pf_binding.scratch.h24_mid_lse is not None

        # Capture directly into a CUDA graph with ZERO replay allocations!
        torch.cuda.synchronize(device)
        g_pf = torch.cuda.CUDAGraph()
        s_pf = torch.cuda.Stream(device=device)
        s_pf.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s_pf):
            with torch.cuda.graph(g_pf, stream=s_pf):
                csm.run(
                    plan=pf_plan,
                    binding=pf_binding,
                    swa_k_cache=swa_cache,
                    indexed_k_cache=idx_cache,
                    sm_scale=_SM_SCALE,
                    attn_sink=sink,
                    out=out_pf,
                )
        torch.cuda.current_stream(device).wait_stream(s_pf)
        out_pf.zero_()
        g_pf.replay()
        torch.cuda.synchronize(device)
        out_pf_graph = out_pf.clone()
        out_pf.zero_()
        csm.run(
            plan=pf_plan,
            binding=pf_binding,
            swa_k_cache=swa_cache,
            indexed_k_cache=idx_cache,
            sm_scale=_SM_SCALE,
            attn_sink=sink,
            out=out_pf,
        )
        torch.cuda.synchronize(device)
        torch.testing.assert_close(out_pf_graph, out_pf, atol=1e-3, rtol=1e-3)

        # Prepared H24 split-KV replay rejects missing mid_out/mid_lse and mismatched strides.
        prepared_h24 = pf_state.launch[0]
        lse_buf = torch.empty((rows_pf, 24), device=device, dtype=torch.float32)
        with pytest.raises(ValueError, match="caller-owned mid_out and mid_lse"):
            run_h24_prefill(
                q=q_pf,
                kv_cache=swa_cache,
                topk_indices=swa_idx_pf,
                sm_scale=_SM_SCALE,
                page_block_size=page_size,
                topk_length=swa_len_pf,
                attn_sink=sink,
                output=out_pf,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_idx_pf,
                extra_topk_length=idx_len_pf,
                extra_page_block_size=page_size,
                prepared=prepared_h24,
            )
        bad_mid_out = torch.empty(
            (rows_pf, 24, prepared_h24.num_splits, 520),
            device=device,
            dtype=torch.bfloat16,
        )[..., :512]
        with pytest.raises(ValueError, match="stride"):
            run_h24_prefill(
                q=q_pf,
                kv_cache=swa_cache,
                topk_indices=swa_idx_pf,
                sm_scale=_SM_SCALE,
                page_block_size=page_size,
                topk_length=swa_len_pf,
                attn_sink=sink,
                output=out_pf,
                lse_out=lse_buf,
                extra_kv_cache=idx_cache,
                extra_indices=idx_idx_pf,
                extra_topk_length=idx_len_pf,
                extra_page_block_size=page_size,
                mid_out=bad_mid_out,
                mid_lse=pf_binding.scratch.h24_mid_lse,
                split_arrive=pf_state.h24_split_arrive,
                prepared=prepared_h24,
            )


def test_snapshot_cache_writer_pdl_on_and_off_gpu(monkeypatch) -> None:
    """Verify SnapshotAndCacheDsv41SwaKernel runs cleanly with PDL enabled and disabled on SM120."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla import kv_cache as kv_mod
    from b12x.attention._shared.mla.compressed_reference import (
        pack_deepseek_v41_cache_reference,
    )
    from b12x.attention.compressed_sparse_mla.cache_writer import (
        CacheWriterQuery,
        plan as plan_cw,
        write_cache,
    )
    from b12x.preparation import PreparationSession, PreparedCall

    device = torch.device("cuda", torch.cuda.current_device())
    gen = torch.Generator(device=device).manual_seed(34403)
    page_size = 136
    snapshot_tokens = 128
    append_rows = 8
    hist_kv = (
        torch.randn((snapshot_tokens, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    hist_ref = pack_deepseek_v41_cache_reference(
        hist_kv, page_size=snapshot_tokens, cache_kind="swa"
    )
    history = hist_ref.reshape(1, snapshot_tokens * 528).contiguous()
    history_rows = torch.zeros((1,), device=device, dtype=torch.int64)
    append_kv = (
        torch.randn((append_rows, 512), device=device, generator=gen) * 0.25
    ).bfloat16()
    append_ref = pack_deepseek_v41_cache_reference(
        append_kv, page_size=append_rows, cache_kind="swa"
    ).reshape(append_rows * 528)
    slots = torch.arange(
        snapshot_tokens, snapshot_tokens + append_rows, device=device, dtype=torch.int64
    )

    outputs = {}
    for pdl_val in ("1", "0"):
        monkeypatch.setenv("B12X_SM120_CONSUMER_PDL", pdl_val)
        cache = torch.zeros((1, page_size * 528), device=device, dtype=torch.uint8)
        q = CacheWriterQuery(
            max_rows=append_rows,
            page_size=page_size,
            cache_kind="swa",
            cache_format="deepseek_v41",
            slot_dtype="int64",
            snapshot_tokens=snapshot_tokens,
            max_requests=1,
        )
        decl = plan_cw(q, device=device)
        with PreparationSession(
            device=device, autotune=False, compile_workers=2
        ) as sess:
            sess.prepare(
                (
                    decl.request(
                        name=f"snap_pdl_{pdl_val}",
                        prepare_call=lambda s: PreparedCall(
                            run=lambda: s.run(
                                append_kv,
                                cache,
                                slots,
                                history=history,
                                history_rows=history_rows,
                            )
                        ),
                    ),
                )
            )
            cache.zero_()
            write_cache(
                append_kv,
                cache,
                slots,
                plan=decl,
                history=history,
                history_rows=history_rows,
            )
            torch.cuda.synchronize(device)
        outputs[pdl_val] = cache.clone()
        assert torch.equal(cache[0, : snapshot_tokens * 528], history[0])
        assert torch.equal(
            cache[0, snapshot_tokens * 528 : (snapshot_tokens + append_rows) * 528],
            append_ref,
        )
    assert torch.equal(outputs["1"], outputs["0"])
    assert kv_mod._cache_writer_pdl_enabled(device) is False


def test_h24_prefill_unaligned_output_row_stride_gpu() -> None:
    """Verify H24PrefillKernel handles odd output_stride_row % 8 != 0 without misaligned stores."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill

    device = torch.device("cuda")
    page_size = 64
    rows = 130  # > 128 -> H24PrefillKernel single-pass V2
    swa_w, idx_w = 128, 256
    gen = torch.Generator(device=device).manual_seed(34409)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)
    # Include empty odd row (row 1) + live odd rows to exercise both empty-row and normal epilogues.
    swa_lengths[1] = 0
    idx_lengths[1] = 0

    out_contig = torch.empty((rows, 24, 512), device=device, dtype=torch.bfloat16)
    lse_contig = torch.empty((rows, 24), device=device, dtype=torch.float32)
    run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        output=out_contig,
        lse_out=lse_contig,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        num_splits=1,
    )

    # Row stride = 24 * 512 + 4 -> stride(0) % 8 == 4 (odd rows are 8B-aligned, NOT 16B-aligned).
    row_stride = 24 * 512 + 4
    backing = torch.full((rows, row_stride), 123, device=device, dtype=torch.bfloat16)
    out_strided = backing.as_strided((rows, 24, 512), (row_stride, 512, 1))
    lse_strided = torch.empty((rows, 24), device=device, dtype=torch.float32)
    run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        output=out_strided,
        lse_out=lse_strided,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_strided, out_contig)
    assert torch.equal(lse_strided, lse_contig)
    assert (backing[:, 24 * 512 :] == 123).all()

    # 2. H24PrefillSplitKernel (rows=100 live >= adaptive_s1_min_live=96, num_splits=2 -> use_s1_fast)
    rows_s1 = 100
    q_s1 = q[:rows_s1].contiguous()
    swa_idx_s1 = swa_indices[:rows_s1].contiguous()
    idx_idx_s1 = idx_indices[:rows_s1].contiguous()
    swa_len_s1 = torch.full((rows_s1,), swa_w, device=device, dtype=torch.int32)
    idx_len_s1 = torch.full((rows_s1,), idx_w, device=device, dtype=torch.int32)
    out_s1_contig = torch.empty((rows_s1, 24, 512), device=device, dtype=torch.bfloat16)
    lse_s1_contig = torch.empty((rows_s1, 24), device=device, dtype=torch.float32)
    run_h24_prefill(
        q_s1,
        swa_cache,
        swa_idx_s1,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_len_s1,
        attn_sink=sink,
        output=out_s1_contig,
        lse_out=lse_s1_contig,
        extra_kv_cache=idx_cache,
        extra_indices=idx_idx_s1,
        extra_topk_length=idx_len_s1,
        extra_page_block_size=page_size,
        num_splits=2,
    )
    backing_s1 = torch.full(
        (rows_s1, row_stride), 123, device=device, dtype=torch.bfloat16
    )
    out_s1_strided = backing_s1.as_strided((rows_s1, 24, 512), (row_stride, 512, 1))
    lse_s1_strided = torch.empty((rows_s1, 24), device=device, dtype=torch.float32)
    run_h24_prefill(
        q_s1,
        swa_cache,
        swa_idx_s1,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_len_s1,
        attn_sink=sink,
        output=out_s1_strided,
        lse_out=lse_s1_strided,
        extra_kv_cache=idx_cache,
        extra_indices=idx_idx_s1,
        extra_topk_length=idx_len_s1,
        extra_page_block_size=page_size,
        num_splits=2,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_s1_strided, out_s1_contig)
    assert torch.equal(lse_s1_strided, lse_s1_contig)
    assert (backing_s1[:, 24 * 512 :] == 123).all()

    # 3. H24DecodeKernel (num_splits=1 direct final_epilogue, empty odd row + live odd rows)
    from b12x.attention._shared.mla.h24_decode import run_h24_decode

    rows_dec = 8
    q_dec = q[:rows_dec].contiguous()
    swa_idx_dec = swa_indices[:rows_dec].contiguous()
    idx_idx_dec = idx_indices[:rows_dec].contiguous()
    swa_len_dec = torch.full((rows_dec,), swa_w, device=device, dtype=torch.int32)
    idx_len_dec = torch.full((rows_dec,), idx_w, device=device, dtype=torch.int32)
    swa_len_dec[1] = 0
    idx_len_dec[1] = 0
    out_dec_contig = torch.empty(
        (rows_dec, 24, 512), device=device, dtype=torch.bfloat16
    )
    run_h24_decode(
        q_dec,
        swa_cache,
        swa_idx_dec,
        swa_len_dec,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_idx_dec,
        indexed_topk_lengths=idx_len_dec,
        indexed_page_size=page_size,
        attn_sink=sink,
        out=out_dec_contig,
        num_splits=1,
    )
    backing_dec = torch.full(
        (rows_dec, row_stride), 123, device=device, dtype=torch.bfloat16
    )
    out_dec_strided = backing_dec.as_strided((rows_dec, 24, 512), (row_stride, 512, 1))
    run_h24_decode(
        q_dec,
        swa_cache,
        swa_idx_dec,
        swa_len_dec,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        indexed_k_cache=idx_cache,
        indexed_indices=idx_idx_dec,
        indexed_topk_lengths=idx_len_dec,
        indexed_page_size=page_size,
        attn_sink=sink,
        out=out_dec_strided,
        num_splits=1,
    )
    torch.cuda.synchronize(device)
    assert torch.equal(out_dec_strided, out_dec_contig)
    assert (backing_dec[:, 24 * 512 :] == 123).all()


@pytest.mark.parametrize("num_splits", [1, 4])
def test_h24_prefill_strided_2d_mxfp8_output_gpu(num_splits: int) -> None:
    """Strided 2D out_mxfp8_values writes directly into caller storage with zero OOB corruption."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    from b12x.attention._shared.mla.h24_prefill import run_h24_prefill

    device = torch.device("cuda")

    rows, swa_w, idx_w, page_size = 8, 256, 256, 64
    gen = torch.Generator(device=device).manual_seed(3440 + num_splits)
    swa_cache, idx_cache = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=idx_w, page_size=page_size
    )
    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    idx_indices = (
        torch.arange(idx_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    idx_lengths = torch.full((rows,), idx_w, device=device, dtype=torch.int32)
    swa_lengths[1] = 0
    idx_lengths[1] = 0
    theta = torch.randn((rows, 32), device=device, dtype=torch.float32, generator=gen)
    inv_angles = torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1).contiguous()

    group_width = 24 * 512
    m_tiles = (rows + 127) // 128
    k_tiles = 24 * 4

    val_contig = torch.empty(
        (rows, group_width), device=device, dtype=torch.float8_e4m3fn
    )
    sc_contig = torch.zeros(
        (1, m_tiles, k_tiles, 32, 4, 4), device=device, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    _, _, lse_contig = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        out_mxfp8_values=val_contig,
        out_mxfp8_scale_mma=sc_contig,
        inv_rope_angles=inv_angles,
        mxfp8_heads_per_group=24,
        num_splits=num_splits,
    )

    row_stride = group_width + 64  # 16B-aligned padded stride > group_width
    sentinel = 0xA5
    backing_u8 = torch.full(
        (rows, row_stride), sentinel, device=device, dtype=torch.uint8
    )
    val_strided = backing_u8.as_strided((rows, group_width), (row_stride, 1)).view(
        torch.float8_e4m3fn
    )
    sc_strided = torch.zeros(
        (1, m_tiles, k_tiles, 32, 4, 4), device=device, dtype=torch.uint8
    ).view(torch.float8_e8m0fnu)
    _, _, lse_strided = run_h24_prefill(
        q,
        swa_cache,
        swa_indices,
        sm_scale=_SM_SCALE,
        page_block_size=page_size,
        topk_length=swa_lengths,
        attn_sink=sink,
        extra_kv_cache=idx_cache,
        extra_indices=idx_indices,
        extra_topk_length=idx_lengths,
        extra_page_block_size=page_size,
        out_mxfp8_values=val_strided,
        out_mxfp8_scale_mma=sc_strided,
        inv_rope_angles=inv_angles,
        mxfp8_heads_per_group=24,
        num_splits=num_splits,
    )
    torch.cuda.synchronize(device)

    assert torch.equal(val_strided.view(torch.uint8), val_contig.view(torch.uint8))
    assert torch.equal(sc_strided.view(torch.uint8), sc_contig.view(torch.uint8))
    assert torch.equal(lse_strided, lse_contig)
    assert (backing_u8[:, group_width:] == sentinel).all()


def test_dynamic_sm_count_scales_cw32_and_c1_fast_merge() -> None:
    """CW32 CTA budget and C=1 fast-merge grid scale with device sm_count (not hardcoded 188)."""
    from b12x.attention._shared.mla.h24_decode import should_use_cw32
    from b12x.attention._shared.mla.merge import plan_reg_direct_launch

    # SWA-only draft C=16: 70 rows * 3 splits = 210 CTAs fits 2*188=376 and 2*170=340,
    # but exceeds 2*84=168 (RTX 5080) and must be disabled there.
    en_188, _, sp_188 = should_use_cw32(
        70,
        has_extra=False,
        topk=192,
        extra_topk=0,
        num_splits=3,
        chunks_per_split=1,
        max_chunks_per_row=32,
        sm_count=188,
    )
    en_170, _, sp_170 = should_use_cw32(
        70,
        has_extra=False,
        topk=192,
        extra_topk=0,
        num_splits=3,
        chunks_per_split=1,
        max_chunks_per_row=32,
        sm_count=170,
    )
    en_84, _, _ = should_use_cw32(
        70,
        has_extra=False,
        topk=192,
        extra_topk=0,
        num_splits=3,
        chunks_per_split=1,
        max_chunks_per_row=32,
        sm_count=84,
    )
    assert (en_188, sp_188) == (True, 3)
    assert (en_170, sp_170) == (True, 3)
    assert en_84 is False

    # C=1 fast merge bounds total_ctas <= sm_count across diverse SM120 SKUs.
    for sm_count in (48, 84, 170, 188):
        plan = plan_reg_direct_launch(8, 24, 20, sm_count=sm_count)
        assert plan["total_ctas"] <= sm_count
        assert plan["heads_per_cta"] >= 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("num_splits", [1, 4])
def test_h24_decode_kv_ready_before_pdl_split_swa_gpu_parity(num_splits: int) -> None:
    """GPU parity for pure-SWA split_swa kv_ready_before_pdl=True vs False (incl. empty row)."""
    from b12x.attention._shared.mla.h24_decode import run_h24_decode

    device = torch.device("cuda")
    page_size = 64
    swa_w = 512
    rows = 8
    gen = torch.Generator(device=device).manual_seed(4762 + num_splits)
    swa_cache, _ = _make_dsv41_caches(
        device, gen, swa_len=swa_w, idx_len=64, page_size=page_size
    )
    num_blocks = swa_w // 128
    swa_u8_blocks = swa_cache[: swa_w // page_size].view(num_blocks, 2, page_size, 528)
    hist_cache = swa_u8_blocks[:, 0].contiguous().view(num_blocks, page_size * 528)
    tail_cache = swa_u8_blocks[:, 1].contiguous().view(num_blocks, page_size * 528)
    hist_rows = torch.arange(num_blocks, device=device, dtype=torch.int64)

    q = (torch.randn((rows, 24, 512), device=device, generator=gen) * 0.25).bfloat16()
    sink = torch.randn((24,), device=device, dtype=torch.float32, generator=gen) * 0.1
    swa_indices = (
        torch.arange(swa_w, device=device, dtype=torch.int32)
        .unsqueeze(0)
        .expand(rows, -1)
        .contiguous()
    )
    swa_lengths = torch.full((rows,), swa_w, device=device, dtype=torch.int32)
    # Row 0 exercises the active_chunks == 0 empty-split path; row 1 exercises partial chunks.
    swa_lengths[0] = 0
    swa_lengths[1] = 128

    common = dict(
        q=q,
        swa_k_cache=tail_cache,
        swa_indices=swa_indices,
        swa_topk_lengths=swa_lengths,
        sm_scale=_SM_SCALE,
        swa_page_size=page_size,
        attn_sink=sink,
        return_lse=False,
        swa_history=hist_cache,
        swa_history_rows=hist_rows,
        swa_history_tokens=page_size,
        num_splits=num_splits,
        use_pdl=True,
    )
    out_default = run_h24_decode(**common, kv_ready_before_pdl=False)
    out_deferred = run_h24_decode(**common, kv_ready_before_pdl=True)
    torch.cuda.synchronize(device)
    assert torch.equal(out_deferred, out_default)
