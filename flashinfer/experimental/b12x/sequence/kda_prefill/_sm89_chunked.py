"""Chunkwise parallel BF16 Tensor Core + FP32 carry KDA prefill for SM89 (Ada)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl
from triton.runtime.jit import MockTensor

from b12x._lib.program_cache import program_cache
from b12x._lib.scratch_layout import SCRATCH_ALIGN_BYTES, align_up, ceil_div, materialize_scratch_view
from .._shared.kda_math import KDA_HEAD_DIM
from . import _impl, _tuning

CHUNK_TOKENS = 64
SUBCHUNK_TOKENS = 16
SERIAL_MAX_TOKENS = 64
_LOG2E = tl.constexpr(1.4426950408889634)
_K1_GATE_BK = 64
_K2_BV = 32
_K2_CKPT_BV = 16
_K3_BV = 32


@dataclass(frozen=True)
class Sm89ChunkedSchedule:
    """Head-windowed scratch plan keeping SM89 chunked execution inside budget."""

    max_chunks: int
    head_window: int
    ws_required_bytes: int
    max_seqs: int


def max_chunk_count(max_tokens: int, max_seqs: int) -> int:
    """Tight upper bound on total ``CHUNK_TOKENS`` chunks across varlen sequences."""
    tokens = int(max_tokens)
    seqs = int(max_seqs)
    if tokens <= 0 or seqs <= 0:
        return 0
    active = min(tokens, seqs)
    return active + (tokens - active) // CHUNK_TOKENS


def _varlen_metadata_bytes(max_tokens: int, max_seqs: int) -> int:
    if max_seqs <= 1:
        return 0
    chunks = max_chunk_count(max_tokens, max_seqs)
    offset = 0
    for count in (max_seqs + 1, chunks, chunks, chunks, 1):
        offset = align_up(offset, SCRATCH_ALIGN_BYTES) + int(count) * 4
    return align_up(offset, SCRATCH_ALIGN_BYTES)


def compute_ws_required_bytes(*, max_chunks: int, head_window: int, max_seqs: int, max_tokens: int) -> int:
    """Exact 1024-byte-aligned byte requirement inside ``binding.ws``."""
    ch = max(int(max_chunks) * int(head_window), 1)
    offset = _varlen_metadata_bytes(max_tokens, max_seqs)
    # wu_buf (2, ch, 64, 128) bf16 == gc_buf (ch, 64, 128) fp32
    offset = align_up(offset, SCRATCH_ALIGN_BYTES) + 2 * ch * CHUNK_TOKENS * KDA_HEAD_DIM * 2
    # qkd_buf (2, ch, 64, 128) bf16
    offset = align_up(offset, SCRATCH_ALIGN_BYTES) + 2 * ch * CHUNK_TOKENS * KDA_HEAD_DIM * 2
    # aqk_buf (ch, 64, 64) bf16
    offset = align_up(offset, SCRATCH_ALIGN_BYTES) + ch * CHUNK_TOKENS * CHUNK_TOKENS * 2
    # s_buf (ch, 128, 128) bf16 == l_buf (ch, 64, 64) fp32 + ktb_buf (ch, 64, 128) bf16
    offset = align_up(offset, SCRATCH_ALIGN_BYTES) + ch * KDA_HEAD_DIM * KDA_HEAD_DIM * 2
    # lamc_buf (ch, 128) fp32
    offset = align_up(offset, SCRATCH_ALIGN_BYTES) + ch * KDA_HEAD_DIM * 4
    return align_up(offset, SCRATCH_ALIGN_BYTES)


def select_chunked_schedule(caps: _impl.Caps, *, ws_avail_bytes: int) -> Sm89ChunkedSchedule:
    """Choose a balanced ``head_window`` fitting inside existing ``binding.ws`` when possible."""
    chunks = max_chunk_count(caps.max_tokens, caps.max_seqs)
    heads = int(caps.heads)
    best_h = 0
    for cand in range(heads, 0, -1):
        req = compute_ws_required_bytes(
            max_chunks=chunks,
            head_window=cand,
            max_seqs=caps.max_seqs,
            max_tokens=caps.max_tokens,
        )
        if req <= ws_avail_bytes:
            best_h = cand
            break
    if best_h == 0:
        head_window = 1
        req = compute_ws_required_bytes(
            max_chunks=chunks,
            head_window=1,
            max_seqs=caps.max_seqs,
            max_tokens=caps.max_tokens,
        )
        return Sm89ChunkedSchedule(
            max_chunks=chunks,
            head_window=head_window,
            ws_required_bytes=req,
            max_seqs=int(caps.max_seqs),
        )
    num_windows = ceil_div(heads, best_h)
    head_window = ceil_div(heads, num_windows)
    req = compute_ws_required_bytes(
        max_chunks=chunks,
        head_window=head_window,
        max_seqs=caps.max_seqs,
        max_tokens=caps.max_tokens,
    )
    return Sm89ChunkedSchedule(
        max_chunks=chunks,
        head_window=head_window,
        ws_required_bytes=req,
        max_seqs=int(caps.max_seqs),
    )


def ensure_chunked_layout(caps: _impl.Caps, native_layout: _impl._Layout) -> tuple[_impl._Layout, Sm89ChunkedSchedule]:
    """Ensure ``native_layout`` scratch buffer accommodates at least one head window."""
    spec = native_layout.scratch_specs()[0]
    ws_offset = int(native_layout.offsets["ws"])
    ws_avail = spec.nbytes - ws_offset
    sched = select_chunked_schedule(caps, ws_avail_bytes=ws_avail)
    ws_bytes = max(ws_avail, sched.ws_required_bytes)
    needed_total = ws_offset + ws_bytes
    enlarged = (
        spec if needed_total <= spec.nbytes else replace(spec, shape=(needed_total,))
    )
    return replace(native_layout, _scratch_specs=(enlarged,), ws_bytes=ws_bytes), sched


@dataclass(frozen=True)
class _ChunkedWsViews:
    wu_buf: torch.Tensor
    gc_buf: torch.Tensor
    qkd_buf: torch.Tensor
    aqk_buf: torch.Tensor
    s_buf: torch.Tensor
    l_buf: torch.Tensor
    ktb_buf: torch.Tensor
    lamc_buf: torch.Tensor
    seq_chunk_off: torch.Tensor | None
    chunk_seq: torch.Tensor | None
    chunk_start: torch.Tensor | None
    chunk_end: torch.Tensor | None
    total_chunks: torch.Tensor | None


def _bind_ws_views(ws: torch.Tensor, sched: Sm89ChunkedSchedule) -> _ChunkedWsViews:
    flat = ws.reshape(-1)
    cursor = 0
    seq_chunk_off = chunk_seq = chunk_start = chunk_end = total_chunks = None
    if sched.max_seqs > 1:
        seq_chunk_off, cursor = materialize_scratch_view(
            flat, offset_bytes=cursor, shape=(sched.max_seqs + 1,), dtype=torch.int32
        )
        chunk_seq, cursor = materialize_scratch_view(
            flat, offset_bytes=cursor, shape=(sched.max_chunks,), dtype=torch.int32
        )
        chunk_start, cursor = materialize_scratch_view(
            flat, offset_bytes=cursor, shape=(sched.max_chunks,), dtype=torch.int32
        )
        chunk_end, cursor = materialize_scratch_view(
            flat, offset_bytes=cursor, shape=(sched.max_chunks,), dtype=torch.int32
        )
        total_chunks, cursor = materialize_scratch_view(
            flat, offset_bytes=cursor, shape=(1,), dtype=torch.int32
        )

    wu_offset = align_up(cursor, SCRATCH_ALIGN_BYTES)
    wu_buf, cursor = materialize_scratch_view(
        flat,
        offset_bytes=wu_offset,
        shape=(2, sched.max_chunks, sched.head_window, CHUNK_TOKENS, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    gc_buf, _ = materialize_scratch_view(
        flat,
        offset_bytes=wu_offset,
        shape=(sched.max_chunks, sched.head_window, CHUNK_TOKENS, KDA_HEAD_DIM),
        dtype=torch.float32,
    )
    qkd_buf, cursor = materialize_scratch_view(
        flat,
        offset_bytes=cursor,
        shape=(2, sched.max_chunks, sched.head_window, CHUNK_TOKENS, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    aqk_buf, cursor = materialize_scratch_view(
        flat,
        offset_bytes=cursor,
        shape=(sched.max_chunks, sched.head_window, CHUNK_TOKENS, CHUNK_TOKENS),
        dtype=torch.bfloat16,
    )
    s_offset = align_up(cursor, SCRATCH_ALIGN_BYTES)
    s_buf, cursor = materialize_scratch_view(
        flat,
        offset_bytes=s_offset,
        shape=(sched.max_chunks, sched.head_window, KDA_HEAD_DIM, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    l_buf, l_end = materialize_scratch_view(
        flat,
        offset_bytes=s_offset,
        shape=(sched.max_chunks, sched.head_window, CHUNK_TOKENS, CHUNK_TOKENS),
        dtype=torch.float32,
    )
    ktb_buf, _ = materialize_scratch_view(
        flat,
        offset_bytes=l_end,
        shape=(sched.max_chunks, sched.head_window, CHUNK_TOKENS, KDA_HEAD_DIM),
        dtype=torch.bfloat16,
    )
    lamc_buf, cursor = materialize_scratch_view(
        flat,
        offset_bytes=cursor,
        shape=(sched.max_chunks, sched.head_window, KDA_HEAD_DIM),
        dtype=torch.float32,
    )
    if cursor > flat.numel():
        raise ValueError(f"SM89 chunked ws requires {cursor} bytes, got {flat.numel()}")
    return _ChunkedWsViews(
        wu_buf=wu_buf,
        gc_buf=gc_buf,
        qkd_buf=qkd_buf,
        aqk_buf=aqk_buf,
        s_buf=s_buf,
        l_buf=l_buf,
        ktb_buf=ktb_buf,
        lamc_buf=lamc_buf,
        seq_chunk_off=seq_chunk_off,
        chunk_seq=chunk_seq,
        chunk_start=chunk_start,
        chunk_end=chunk_end,
        total_chunks=total_chunks,
    )


# ---------------------------------------------------------------------------
# Triton Kernels (SM89)
# ---------------------------------------------------------------------------


@triton.jit(
    do_not_specialize=["max_seqs", "cu_seqlens_stride"],
    do_not_specialize_on_alignment=[
        "cu_seqlens_ptr",
        "num_seqs_ptr",
        "num_tokens_ptr",
    ],
)
def _build_chunk_map_kernel(
    cu_seqlens_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    seq_chunk_off_ptr,
    chunk_seq_ptr,
    chunk_start_ptr,
    chunk_end_ptr,
    total_chunks_ptr,
    max_seqs,
    cu_seqlens_stride,
    BT: tl.constexpr,
):
    if tl.program_id(0) != 0:
        return
    live_seqs = tl.minimum(tl.load(num_seqs_ptr).to(tl.int32), max_seqs)
    live_seqs = tl.maximum(live_seqs, 0)
    live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
    c_off = 0
    for s in range(0, live_seqs):
        tl.store(seq_chunk_off_ptr + s, c_off)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr + s.to(tl.int64) * cu_seqlens_stride).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + (s + 1).to(tl.int64) * cu_seqlens_stride).to(tl.int32), live_toks)
        length = tl.maximum(s1 - s0, 0)
        n_c = (length + BT - 1) // BT
        for lc in range(0, n_c):
            tok0 = s0 + lc * BT
            tok1 = tl.minimum(s1, tok0 + BT)
            gc = c_off + lc
            tl.store(chunk_seq_ptr + gc, s)
            tl.store(chunk_start_ptr + gc, tok0)
            tl.store(chunk_end_ptr + gc, tok1)
        c_off += n_c
    tl.store(seq_chunk_off_ptr + live_seqs, c_off)
    tl.store(total_chunks_ptr, c_off)


@triton.jit(
    do_not_specialize=[
        "stride_gt",
        "stride_gh",
        "a_log_stride",
        "dt_bias_stride",
        "cu_seqlens_stride",
        "h0",
        "H",
        "h_win",
        "max_chunks",
        "lower_bound",
    ],
    do_not_specialize_on_alignment=[
        "a_log_ptr",
        "dt_bias_ptr",
        "cu_seqlens_ptr",
        "num_tokens_ptr",
    ],
)
def _k1_gate_kernel(
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    gc_ptr,
    lamc_ptr,
    cu_seqlens_ptr,
    num_tokens_ptr,
    chunk_start_ptr,
    chunk_end_ptr,
    total_chunks_ptr,
    stride_gt,
    stride_gh,
    a_log_stride,
    dt_bias_stride,
    cu_seqlens_stride,
    h0,
    H,
    h_win,
    max_chunks,
    lower_bound,
    BT: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
):
    pid = tl.program_id(0)
    ik = pid % (K // BK)
    ch_local = pid // (K // BK)
    h_local = ch_local % h_win
    c = ch_local // h_win
    h_global = h0 + h_local
    if (h_global >= H) | (c >= max_chunks):
        return

    if MAX_SEQS_ONE:
        live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + cu_seqlens_stride).to(tl.int32), live_toks)
        seq_len = tl.maximum(s1 - s0, 0)
        n_chunks = (seq_len + BT - 1) // BT
        if c >= n_chunks:
            return
        tok_start = s0 + c * BT
        tok_end = tl.minimum(s1, tok_start + BT)
    else:
        if c >= tl.load(total_chunks_ptr):
            return
        tok_start = tl.load(chunk_start_ptr + c)
        tok_end = tl.load(chunk_end_ptr + c)

    valid_len = tl.maximum(tok_end - tok_start, 0)
    off_k = ik * BK + tl.arange(0, BK)
    exp_a = tl.exp(tl.load(a_log_ptr + h_global.to(tl.int64) * a_log_stride).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h_global.to(tl.int64) * dt_bias_stride + off_k).to(tl.float32)
    lb_l2 = lower_bound * _LOG2E

    ch_s = (c * h_win + h_local).to(tl.int64)
    gc_base = gc_ptr + ch_s * (BT * K)
    g_h_base = g_ptr + h_global.to(tl.int64) * stride_gh

    off16 = tl.arange(0, 16)
    g_acc = tl.zeros([BK], dtype=tl.float32)
    for sub in tl.static_range(BT // 16):
        rows = sub * 16 + off16
        row_mask = rows < valid_len
        tok_idx = tok_start + rows
        g_in = tl.load(
            g_h_base + tok_idx[:, None].to(tl.int64) * stride_gt + off_k[None, :],
            mask=row_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        g_step = lb_l2 * tl.sigmoid(exp_a * (g_in + dt_b[None, :]))
        g_step = tl.where(row_mask[:, None], g_step, 0.0)
        gc = g_acc[None, :] + tl.cumsum(g_step, axis=0)
        tl.store(gc_base + rows[:, None] * K + off_k[None, :], gc)
        g_acc = tl.sum(tl.where(off16[:, None] == 15, gc, 0.0), axis=0)
    tl.store(lamc_ptr + ch_s * K + off_k, tl.exp2(g_acc))


@triton.jit(
    do_not_specialize=[
        "stride_qt",
        "stride_qh",
        "stride_kt",
        "stride_kh",
        "stride_bt",
        "stride_bh",
        "cu_seqlens_stride",
        "h0",
        "H",
        "h_win",
        "max_chunks",
        "scale",
        "eps",
    ],
    do_not_specialize_on_alignment=[
        "beta_ptr",
        "cu_seqlens_ptr",
        "num_tokens_ptr",
    ],
)
def _k1_gram_kernel(
    q_ptr,
    k_ptr,
    beta_ptr,
    gc_ptr,
    qkd_ptr,
    ktb_ptr,
    aqk_ptr,
    l_ptr,
    cu_seqlens_ptr,
    num_tokens_ptr,
    chunk_start_ptr,
    chunk_end_ptr,
    total_chunks_ptr,
    stride_qt,
    stride_qh,
    stride_kt,
    stride_kh,
    stride_bt,
    stride_bh,
    cu_seqlens_stride,
    h0,
    H,
    h_win,
    max_chunks,
    scale,
    eps,
    BT: tl.constexpr,
    K: tl.constexpr,
    QK_L2NORM: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
):
    ch_local = tl.program_id(0)
    h_local = ch_local % h_win
    c = ch_local // h_win
    h_global = h0 + h_local
    if (h_global >= H) | (c >= max_chunks):
        return

    if MAX_SEQS_ONE:
        live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + cu_seqlens_stride).to(tl.int32), live_toks)
        seq_len = tl.maximum(s1 - s0, 0)
        n_chunks = (seq_len + BT - 1) // BT
        if c >= n_chunks:
            return
        tok_start = s0 + c * BT
        tok_end = tl.minimum(s1, tok_start + BT)
    else:
        if c >= tl.load(total_chunks_ptr):
            return
        tok_start = tl.load(chunk_start_ptr + c)
        tok_end = tl.load(chunk_end_ptr + c)

    valid_len = tl.maximum(tok_end - tok_start, 0)
    ch_s = (c * h_win + h_local).to(tl.int64)
    total_ch_hw = max_chunks.to(tl.int64) * h_win.to(tl.int64)

    gc_base = gc_ptr + ch_s * (BT * K)
    qt_base = qkd_ptr + ch_s * (BT * K)
    kd_base = qkd_ptr + (total_ch_hw + ch_s) * (BT * K)
    ktb_base = ktb_ptr + ch_s * (BT * K)
    aqk_base = aqk_ptr + ch_s * (BT * BT)
    l_base = l_ptr + ch_s * (BT * BT)

    q_h_base = q_ptr + h_global.to(tl.int64) * stride_qh
    k_h_base = k_ptr + h_global.to(tl.int64) * stride_kh
    b_h_base = beta_ptr + h_global.to(tl.int64) * stride_bh

    off16 = tl.arange(0, 16)
    off_k = tl.arange(0, K)
    g_last = tl.load(gc_base + (BT - 1) * K + off_k).to(tl.float32)

    for si in range(0, 4):
        i_rows = si * 16 + off16
        i_mask = i_rows < valid_len
        i_tok = tok_start + i_rows
        gc_off_i = i_rows[:, None] * K + off_k[None, :]

        gi = tl.load(gc_base + gc_off_i).to(tl.float32)
        bi_raw = tl.load(
            b_h_base + i_tok.to(tl.int64) * stride_bt,
            mask=i_mask,
            other=0.0,
        ).to(tl.float32)
        bi = tl.where(i_mask, tl.sigmoid(bi_raw), 0.0)

        ki = tl.load(
            k_h_base + i_tok[:, None].to(tl.int64) * stride_kt + off_k[None, :],
            mask=i_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if QK_L2NORM:
            ki = ki * tl.rsqrt(tl.sum(ki * ki, axis=1)[:, None] + eps)
            ki = tl.where(i_mask[:, None], ki, 0.0)

        tl.store(kd_base + gc_off_i, (ki * tl.exp2(g_last[None, :] - gi)).to(tl.bfloat16))
        tl.store(ktb_base + gc_off_i, (ki * tl.exp2(gi) * bi[:, None]).to(tl.bfloat16))

        qi = tl.load(
            q_h_base + i_tok[:, None].to(tl.int64) * stride_qt + off_k[None, :],
            mask=i_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        if QK_L2NORM:
            qi = qi * tl.rsqrt(tl.sum(qi * qi, axis=1)[:, None] + eps)
            qi = tl.where(i_mask[:, None], qi, 0.0)
        tl.store(qt_base + gc_off_i, (qi * tl.exp2(gi) * scale).to(tl.bfloat16))

        akk_ii = tl.zeros((16, 16), dtype=tl.float32)
        aqk_ii = tl.zeros((16, 16), dtype=tl.float32)
        for jj in range(0, 16):
            row_j = off16[:, None] == jj
            kj_row = tl.sum(tl.where(row_j, ki, 0.0), axis=0)[None, :]
            gj_row = tl.sum(tl.where(row_j, gi, 0.0), axis=0)[None, :]
            col_mask = off16[None, :] == jj
            caus_eq = off16[:, None] >= jj
            caus_gt = off16[:, None] > jj
            decay = tl.where(caus_eq, tl.exp2(tl.minimum(gi - gj_row, 0.0)), 0.0)
            kd = kj_row * decay
            col_kk = tl.where(caus_gt, tl.sum(ki * kd, axis=1)[:, None], 0.0)
            col_qk = tl.where(caus_eq, tl.sum(qi * kd, axis=1)[:, None], 0.0)
            akk_ii = tl.where(col_mask, col_kk, akk_ii)
            aqk_ii = tl.where(col_mask, col_qk, aqk_ii)
        p_ii = i_rows[:, None] * BT + i_rows[None, :]
        tl.store(l_base + p_ii, akk_ii * bi[:, None])
        tl.store(aqk_base + p_ii, (aqk_ii * scale).to(tl.bfloat16))

        if si > 0:
            g_sub = tl.load(gc_base + (si * 16 - 1) * K + off_k)[None, :]
            k_rel = (ki * tl.exp2(gi - g_sub)).to(tl.bfloat16)
            q_rel = (qi * scale * tl.exp2(gi - g_sub)).to(tl.bfloat16)
            for sj in range(0, si):
                j_rows = sj * 16 + off16
                j_mask = j_rows < valid_len
                j_tok = tok_start + j_rows
                gc_off_j = j_rows[:, None] * K + off_k[None, :]
                gj = tl.load(gc_base + gc_off_j).to(tl.float32)
                kj = tl.load(
                    k_h_base + j_tok[:, None].to(tl.int64) * stride_kt + off_k[None, :],
                    mask=j_mask[:, None],
                    other=0.0,
                ).to(tl.float32)
                if QK_L2NORM:
                    kj = kj * tl.rsqrt(tl.sum(kj * kj, axis=1)[:, None] + eps)
                    kj = tl.where(j_mask[:, None], kj, 0.0)
                k_col = (kj * tl.exp2(g_sub - gj)).to(tl.bfloat16)
                p_ij = i_rows[:, None] * BT + j_rows[None, :]
                tl.store(l_base + p_ij, tl.dot(k_rel, tl.trans(k_col)) * bi[:, None])
                tl.store(aqk_base + p_ij, tl.dot(q_rel, tl.trans(k_col)).to(tl.bfloat16))


@triton.jit(
    do_not_specialize=[
        "stride_vt",
        "stride_vh",
        "stride_bt",
        "stride_bh",
        "cu_seqlens_stride",
        "h0",
        "H",
        "h_win",
        "max_chunks",
    ],
    do_not_specialize_on_alignment=[
        "beta_ptr",
        "cu_seqlens_ptr",
        "num_tokens_ptr",
    ],
)
def _k1_wy_kernel(
    v_ptr,
    beta_ptr,
    l_ptr,
    ktb_ptr,
    wu_ptr,
    cu_seqlens_ptr,
    num_tokens_ptr,
    chunk_start_ptr,
    chunk_end_ptr,
    total_chunks_ptr,
    stride_vt,
    stride_vh,
    stride_bt,
    stride_bh,
    cu_seqlens_stride,
    h0,
    H,
    h_win,
    max_chunks,
    BT: tl.constexpr,
    K: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
):
    ch_local = tl.program_id(0)
    h_local = ch_local % h_win
    c = ch_local // h_win
    h_global = h0 + h_local
    if (h_global >= H) | (c >= max_chunks):
        return

    if MAX_SEQS_ONE:
        live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + cu_seqlens_stride).to(tl.int32), live_toks)
        seq_len = tl.maximum(s1 - s0, 0)
        n_chunks = (seq_len + BT - 1) // BT
        if c >= n_chunks:
            return
        tok_start = s0 + c * BT
        tok_end = tl.minimum(s1, tok_start + BT)
    else:
        if c >= tl.load(total_chunks_ptr):
            return
        tok_start = tl.load(chunk_start_ptr + c)
        tok_end = tl.load(chunk_end_ptr + c)

    valid_len = tl.maximum(tok_end - tok_start, 0)
    ch_s = (c * h_win + h_local).to(tl.int64)
    total_ch_hw = max_chunks.to(tl.int64) * h_win.to(tl.int64)

    l_base = l_ptr + ch_s * (BT * BT)
    ktb_base = ktb_ptr + ch_s * (BT * K)
    w_base = wu_ptr + ch_s * (BT * K)
    u_base = wu_ptr + (total_ch_hw + ch_s) * (BT * K)

    off64 = tl.arange(0, BT)
    off_k = tl.arange(0, K)

    L = tl.load(l_base + off64[:, None] * BT + off64[None, :]).to(tl.float32)
    L = tl.where(off64[:, None] > off64[None, :], L, 0.0)
    same16 = (off64[:, None] // 16) == (off64[None, :] // 16)
    L_diag = tl.where(same16, L, 0.0)
    B = tl.where(off64[:, None] == off64[None, :], 1.0, 0.0)
    for row in tl.static_range(1, 16):
        is_row = (off64 % 16) == row
        r_l = tl.sum(tl.where(is_row[:, None], L_diag, 0.0), axis=0)
        upd = -tl.sum(r_l[:, None] * B, axis=0)
        cmask = is_row[:, None] & ((off64 % 16) < row)[None, :] & same16
        B = tl.where(cmask, upd[None, :], B)

    pair_merge = ((off64[:, None] // 16) == (off64[None, :] // 16) + 1) & (
        ((off64[:, None] // 16) % 2) == 1
    )
    L32 = tl.where(pair_merge, L, 0.0)
    B = B - tl.dot(
        tl.dot(B.to(tl.bfloat16), L32.to(tl.bfloat16)).to(tl.bfloat16),
        B.to(tl.bfloat16),
    )
    L64 = tl.where((off64[:, None] >= 32) & (off64[None, :] < 32), L, 0.0)
    B = B - tl.dot(
        tl.dot(B.to(tl.bfloat16), L64.to(tl.bfloat16)).to(tl.bfloat16),
        B.to(tl.bfloat16),
    )
    B_bf16 = B.to(tl.bfloat16)

    ktb = tl.load(ktb_base + off64[:, None] * K + off_k[None, :]).to(tl.bfloat16)
    tl.store(w_base + off64[:, None] * K + off_k[None, :], tl.dot(B_bf16, ktb).to(tl.bfloat16))

    row_mask = off64 < valid_len
    tok_idx = tok_start + off64
    b_raw = tl.load(
        beta_ptr + h_global.to(tl.int64) * stride_bh + tok_idx.to(tl.int64) * stride_bt,
        mask=row_mask,
        other=0.0,
    ).to(tl.float32)
    beta = tl.where(row_mask, tl.sigmoid(b_raw), 0.0)
    v = tl.load(
        v_ptr + tok_idx[:, None].to(tl.int64) * stride_vt + h_global.to(tl.int64) * stride_vh + off_k[None, :],
        mask=row_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    U = tl.dot(B_bf16, (v * beta[:, None]).to(tl.bfloat16))
    tl.store(u_base + off64[:, None] * K + off_k[None, :], U.to(tl.bfloat16))


@triton.jit(
    do_not_specialize=[
        "state_stride_slot",
        "state_stride_h",
        "init_idx_stride",
        "final_idx_stride",
        "cu_seqlens_stride",
        "null_state_idx",
        "h0",
        "H",
        "h_win",
        "max_chunks",
    ],
    do_not_specialize_on_alignment=[
        "cu_seqlens_ptr",
        "init_idx_ptr",
        "final_idx_ptr",
        "num_seqs_ptr",
        "num_tokens_ptr",
    ],
)
def _k2_state_carry_kernel(
    wu_ptr,
    kd_ptr,
    lamc_ptr,
    sch_ptr,
    state_ptr,
    cu_seqlens_ptr,
    init_idx_ptr,
    final_idx_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    seq_chunk_off_ptr,
    state_stride_slot,
    state_stride_h,
    init_idx_stride,
    final_idx_stride,
    cu_seqlens_stride,
    null_state_idx,
    h0,
    H,
    h_win,
    max_chunks,
    BT: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
):
    hv = tl.program_id(0)
    seq_id = tl.program_id(1)
    iv = hv % (K // BV)
    h_local = hv // (K // BV)
    h_global = h0 + h_local
    if h_global >= H:
        return
    if seq_id >= tl.load(num_seqs_ptr):
        return

    off_k = tl.arange(0, K)
    off_v = iv * BV + tl.arange(0, BV)
    off_t = tl.arange(0, BT)

    init_slot = tl.load(init_idx_ptr + seq_id.to(tl.int64) * init_idx_stride).to(tl.int64)
    final_slot = tl.load(final_idx_ptr + seq_id.to(tl.int64) * final_idx_stride).to(tl.int64)
    null_i64 = null_state_idx.to(tl.int64)
    slot_stride_i64 = state_stride_slot.to(tl.int64)
    head_offset = h_global.to(tl.int64) * state_stride_h.to(tl.int64)
    tile_offset = off_v[:, None] * K + off_k[None, :]

    if HAS_NULL_SLOT:
        if init_slot == null_i64:
            S = tl.zeros([BV, K], dtype=tl.float32)
        else:
            S = tl.load(
                state_ptr + init_slot * slot_stride_i64 + head_offset + tile_offset
            ).to(tl.float32)
    else:
        S = tl.load(
            state_ptr + init_slot * slot_stride_i64 + head_offset + tile_offset
        ).to(tl.float32)

    if MAX_SEQS_ONE:
        live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + cu_seqlens_stride).to(tl.int32), live_toks)
        seq_len = tl.maximum(s1 - s0, 0)
        c0 = 0
        c1 = (seq_len + BT - 1) // BT
    else:
        c0 = tl.load(seq_chunk_off_ptr + seq_id)
        c1 = tl.load(seq_chunk_off_ptr + seq_id + 1)

    total_ch_hw = max_chunks.to(tl.int64) * h_win.to(tl.int64)
    w_base = wu_ptr
    u_base = wu_ptr + total_ch_hw * (BT * K)
    kd_base = kd_ptr + total_ch_hw * (BT * K)

    for c in range(c0, c1):
        ch_s = (c * h_win + h_local).to(tl.int64)
        tl.store(sch_ptr + ch_s * (K * K) + tile_offset, S.to(tl.bfloat16))
        lam_c = tl.load(lamc_ptr + ch_s * K + off_k).to(tl.float32)
        c_tk = ch_s * (BT * K) + off_t[:, None] * K + off_k[None, :]
        c_tv = ch_s * (BT * K) + off_t[:, None] * K + off_v[None, :]
        W = tl.load(w_base + c_tk).to(tl.bfloat16)
        U = tl.load(u_base + c_tv).to(tl.float32)
        v_new = U - tl.dot(W, tl.trans(S.to(tl.bfloat16)))
        tl.store(u_base + c_tv, v_new.to(tl.bfloat16))
        kd = tl.load(kd_base + c_tk).to(tl.bfloat16)
        S = S * lam_c[None, :] + tl.dot(tl.trans(v_new.to(tl.bfloat16)), kd)

    if HAS_NULL_SLOT:
        if final_slot != null_i64:
            tl.store(state_ptr + final_slot * slot_stride_i64 + head_offset + tile_offset, S)
    else:
        tl.store(state_ptr + final_slot * slot_stride_i64 + head_offset + tile_offset, S)


@triton.jit(
    do_not_specialize=[
        "stride_kt",
        "stride_kh",
        "stride_gt",
        "stride_gh",
        "a_log_stride",
        "dt_bias_stride",
        "state_stride_slot",
        "state_stride_h",
        "cu_seqlens_stride",
        "ckpt_off_stride",
        "ckpt_idx_stride",
        "null_state_idx",
        "h0",
        "H",
        "h_win",
        "max_chunks",
        "lower_bound",
        "eps",
    ],
    do_not_specialize_on_alignment=[
        "a_log_ptr",
        "dt_bias_ptr",
        "cu_seqlens_ptr",
        "num_seqs_ptr",
        "num_tokens_ptr",
        "ckpt_off_ptr",
        "ckpt_idx_ptr",
    ],
)
def _k2_ckpt_kernel(
    wu_ptr,
    sch_ptr,
    state_ptr,
    k_ptr,
    g_ptr,
    a_log_ptr,
    dt_bias_ptr,
    cu_seqlens_ptr,
    num_seqs_ptr,
    num_tokens_ptr,
    seq_chunk_off_ptr,
    chunk_start_ptr,
    ckpt_off_ptr,
    ckpt_idx_ptr,
    stride_kt,
    stride_kh,
    stride_gt,
    stride_gh,
    a_log_stride,
    dt_bias_stride,
    state_stride_slot,
    state_stride_h,
    cu_seqlens_stride,
    ckpt_off_stride,
    ckpt_idx_stride,
    null_state_idx,
    h0,
    H,
    h_win,
    max_chunks,
    lower_bound,
    eps,
    BT: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    QK_L2NORM: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
    HAS_NULL_SLOT: tl.constexpr,
):
    hv = tl.program_id(0)
    seq_id = tl.program_id(1)
    iv = hv % (K // BV)
    h_local = hv // (K // BV)
    h_global = h0 + h_local
    if h_global >= H:
        return
    if seq_id >= tl.load(num_seqs_ptr):
        return

    ckpt_off = tl.load(ckpt_off_ptr + seq_id.to(tl.int64) * ckpt_off_stride).to(tl.int32)
    ckpt_slot = tl.load(ckpt_idx_ptr + seq_id.to(tl.int64) * ckpt_idx_stride).to(tl.int64)
    if ckpt_off <= 0:
        return
    if HAS_NULL_SLOT:
        if ckpt_slot == null_state_idx.to(tl.int64):
            return

    live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
    s0 = tl.minimum(tl.load(cu_seqlens_ptr + seq_id.to(tl.int64) * cu_seqlens_stride).to(tl.int32), live_toks)
    s1 = tl.minimum(tl.load(cu_seqlens_ptr + (seq_id + 1).to(tl.int64) * cu_seqlens_stride).to(tl.int32), live_toks)
    seq_len = tl.maximum(s1 - s0, 0)
    if ckpt_off > seq_len:
        return

    c_local = (ckpt_off - 1) // BT
    if MAX_SEQS_ONE:
        c = c_local
        c_tok_start = s0 + c_local * BT
    else:
        c = tl.load(seq_chunk_off_ptr + seq_id) + c_local
        c_tok_start = tl.load(chunk_start_ptr + c)

    m = ckpt_off - c_local * BT
    off_t = tl.arange(0, BT)
    off_k = tl.arange(0, K)
    off_v = iv * BV + tl.arange(0, BV)
    m_mask = off_t < m

    exp_a = tl.exp(tl.load(a_log_ptr + h_global.to(tl.int64) * a_log_stride).to(tl.float32))
    dt_b = tl.load(dt_bias_ptr + h_global.to(tl.int64) * dt_bias_stride + off_k).to(tl.float32)
    lb_l2 = lower_bound * _LOG2E
    tok_idx = c_tok_start + off_t
    g_in = tl.load(
        g_ptr + tok_idx[:, None].to(tl.int64) * stride_gt + h_global.to(tl.int64) * stride_gh + off_k[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    g_step = tl.where(m_mask[:, None], lb_l2 * tl.sigmoid(exp_a * (g_in + dt_b[None, :])), 0.0)
    gc_m = tl.cumsum(g_step, axis=0)
    g_last_m = tl.sum(tl.where(off_t[:, None] == (BT - 1), gc_m, 0.0), axis=0)
    lam_m = tl.exp2(g_last_m)

    km = tl.load(
        k_ptr + tok_idx[:, None].to(tl.int64) * stride_kt + h_global.to(tl.int64) * stride_kh + off_k[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.float32)
    if QK_L2NORM:
        km = km * tl.rsqrt(tl.sum(km * km, axis=1)[:, None] + eps)
        km = tl.where(m_mask[:, None], km, 0.0)
    km_dec = (km * tl.where(m_mask[:, None], tl.exp2(g_last_m[None, :] - gc_m), 0.0)).to(tl.bfloat16)

    ch_s = (c * h_win + h_local).to(tl.int64)
    total_ch_hw = max_chunks.to(tl.int64) * h_win.to(tl.int64)
    u_base = wu_ptr + total_ch_hw * (BT * K)
    vn = tl.load(
        u_base + ch_s * (BT * K) + off_t[:, None] * K + off_v[None, :],
        mask=m_mask[:, None],
        other=0.0,
    ).to(tl.bfloat16)
    upd = tl.dot(tl.trans(vn), km_dec)

    # Load S_in last so earlier k/g/v tiles release registers before state accumulation.
    S_in = tl.load(sch_ptr + ch_s * (K * K) + off_v[:, None] * K + off_k[None, :]).to(tl.float32)
    S_ck = S_in * lam_m[None, :] + upd
    tl.store(
        state_ptr
        + ckpt_slot * state_stride_slot.to(tl.int64)
        + h_global.to(tl.int64) * state_stride_h.to(tl.int64)
        + off_v[:, None] * K
        + off_k[None, :],
        S_ck,
    )


@triton.jit(
    do_not_specialize=[
        "stride_ot",
        "stride_oh",
        "cu_seqlens_stride",
        "h0",
        "H",
        "h_win",
        "max_chunks",
    ],
    do_not_specialize_on_alignment=[
        "cu_seqlens_ptr",
        "num_tokens_ptr",
    ],
)
def _k3_output_kernel(
    qkd_ptr,
    aqk_ptr,
    wu_ptr,
    sch_ptr,
    o_ptr,
    cu_seqlens_ptr,
    num_tokens_ptr,
    chunk_start_ptr,
    chunk_end_ptr,
    total_chunks_ptr,
    stride_ot,
    stride_oh,
    cu_seqlens_stride,
    h0,
    H,
    h_win,
    max_chunks,
    BT: tl.constexpr,
    K: tl.constexpr,
    BV: tl.constexpr,
    MAX_SEQS_ONE: tl.constexpr,
):
    pid = tl.program_id(0)
    iv = pid % (K // BV)
    ch_local = pid // (K // BV)
    h_local = ch_local % h_win
    c = ch_local // h_win
    h_global = h0 + h_local
    if (h_global >= H) | (c >= max_chunks):
        return

    if MAX_SEQS_ONE:
        live_toks = tl.maximum(tl.load(num_tokens_ptr).to(tl.int32), 0)
        s0 = tl.minimum(tl.load(cu_seqlens_ptr).to(tl.int32), live_toks)
        s1 = tl.minimum(tl.load(cu_seqlens_ptr + cu_seqlens_stride).to(tl.int32), live_toks)
        seq_len = tl.maximum(s1 - s0, 0)
        n_chunks = (seq_len + BT - 1) // BT
        if c >= n_chunks:
            return
        tok_start = s0 + c * BT
        tok_end = tl.minimum(s1, tok_start + BT)
    else:
        if c >= tl.load(total_chunks_ptr):
            return
        tok_start = tl.load(chunk_start_ptr + c)
        tok_end = tl.load(chunk_end_ptr + c)

    valid_len = tl.maximum(tok_end - tok_start, 0)
    ch_s = (c * h_win + h_local).to(tl.int64)
    total_ch_hw = max_chunks.to(tl.int64) * h_win.to(tl.int64)
    qt_base = qkd_ptr + ch_s * (BT * K)
    vn_base = wu_ptr + (total_ch_hw + ch_s) * (BT * K)
    aqk_base = aqk_ptr + ch_s * (BT * BT)
    sch_base = sch_ptr + ch_s * (K * K)

    off_t = tl.arange(0, BT)
    off_k = tl.arange(0, K)
    off_v = iv * BV + tl.arange(0, BV)

    qt = tl.load(qt_base + off_t[:, None] * K + off_k[None, :]).to(tl.bfloat16)
    S_chunk = tl.load(sch_base + off_v[:, None] * K + off_k[None, :]).to(tl.bfloat16)
    aqk_raw = tl.load(aqk_base + off_t[:, None] * BT + off_t[None, :])
    aqk = tl.where(off_t[:, None] >= off_t[None, :], aqk_raw, 0.0).to(tl.bfloat16)
    vn = tl.load(vn_base + off_t[:, None] * K + off_v[None, :]).to(tl.bfloat16)

    out = tl.dot(qt, tl.trans(S_chunk)) + tl.dot(aqk, vn)
    tok_idx = tok_start + off_t
    row_mask = off_t < valid_len
    tl.store(
        o_ptr + tok_idx[:, None].to(tl.int64) * stride_ot + h_global.to(tl.int64) * stride_oh + off_v[None, :],
        out.to(tl.bfloat16),
        mask=row_mask[:, None],
    )


# ---------------------------------------------------------------------------
# Offline Compile Spec / Warmup / Launch Integration
# ---------------------------------------------------------------------------


def _kernel_signatures(
    *,
    qk_l2norm: bool,
    max_seqs_one: bool,
    checkpoint_export: bool,
    a_log_dtype: str = "float32",
    dt_bias_dtype: str = "float32",
    idx_dtype: str = "int32",
    has_null_slot: bool = True,
):
    a_sig = "*bf16" if a_log_dtype == "bfloat16" else "*fp32"
    dt_sig = "*bf16" if dt_bias_dtype == "bfloat16" else "*fp32"
    idx_sig = "*i64" if idx_dtype == "int64" else "*i32"

    specs = []
    if not max_seqs_one:
        specs.append(
            (
                "_build_chunk_map_kernel",
                _build_chunk_map_kernel,
                {
                    "cu_seqlens_ptr": "*i32",
                    "num_seqs_ptr": "*i32",
                    "num_tokens_ptr": "*i32",
                    "seq_chunk_off_ptr": "*i32",
                    "chunk_seq_ptr": "*i32",
                    "chunk_start_ptr": "*i32",
                    "chunk_end_ptr": "*i32",
                    "total_chunks_ptr": "*i32",
                    "max_seqs": "i32",
                    "cu_seqlens_stride": "i64",
                    "BT": "constexpr",
                },
                {"BT": CHUNK_TOKENS},
                1,
                1,
            )
        )
    specs.append(
        (
            "_k1_gate_kernel",
            _k1_gate_kernel,
            {
                "g_ptr": "*bf16",
                "a_log_ptr": a_sig,
                "dt_bias_ptr": dt_sig,
                "gc_ptr": "*fp32",
                "lamc_ptr": "*fp32",
                "cu_seqlens_ptr": "*i32",
                "num_tokens_ptr": "*i32",
                "chunk_start_ptr": "*i32",
                "chunk_end_ptr": "*i32",
                "total_chunks_ptr": "*i32",
                "stride_gt": "i64",
                "stride_gh": "i64",
                "a_log_stride": "i64",
                "dt_bias_stride": "i64",
                "cu_seqlens_stride": "i64",
                "h0": "i32",
                "H": "i32",
                "h_win": "i32",
                "max_chunks": "i32",
                "lower_bound": "fp32",
                "BT": "constexpr",
                "K": "constexpr",
                "BK": "constexpr",
                "MAX_SEQS_ONE": "constexpr",
            },
            {"BT": CHUNK_TOKENS, "K": KDA_HEAD_DIM, "BK": _K1_GATE_BK, "MAX_SEQS_ONE": max_seqs_one},
            4,
            2,
        )
    )
    specs.append(
        (
            "_k1_gram_kernel",
            _k1_gram_kernel,
            {
                "q_ptr": "*bf16",
                "k_ptr": "*bf16",
                "beta_ptr": "*bf16",
                "gc_ptr": "*fp32",
                "qkd_ptr": "*bf16",
                "ktb_ptr": "*bf16",
                "aqk_ptr": "*bf16",
                "l_ptr": "*fp32",
                "cu_seqlens_ptr": "*i32",
                "num_tokens_ptr": "*i32",
                "chunk_start_ptr": "*i32",
                "chunk_end_ptr": "*i32",
                "total_chunks_ptr": "*i32",
                "stride_qt": "i64",
                "stride_qh": "i64",
                "stride_kt": "i64",
                "stride_kh": "i64",
                "stride_bt": "i64",
                "stride_bh": "i64",
                "cu_seqlens_stride": "i64",
                "h0": "i32",
                "H": "i32",
                "h_win": "i32",
                "max_chunks": "i32",
                "scale": "fp32",
                "eps": "fp32",
                "BT": "constexpr",
                "K": "constexpr",
                "QK_L2NORM": "constexpr",
                "MAX_SEQS_ONE": "constexpr",
            },
            {
                "BT": CHUNK_TOKENS,
                "K": KDA_HEAD_DIM,
                "QK_L2NORM": qk_l2norm,
                "MAX_SEQS_ONE": max_seqs_one,
            },
            8,
            1,
        )
    )
    specs.append(
        (
            "_k1_wy_kernel",
            _k1_wy_kernel,
            {
                "v_ptr": "*bf16",
                "beta_ptr": "*bf16",
                "l_ptr": "*fp32",
                "ktb_ptr": "*bf16",
                "wu_ptr": "*bf16",
                "cu_seqlens_ptr": "*i32",
                "num_tokens_ptr": "*i32",
                "chunk_start_ptr": "*i32",
                "chunk_end_ptr": "*i32",
                "total_chunks_ptr": "*i32",
                "stride_vt": "i64",
                "stride_vh": "i64",
                "stride_bt": "i64",
                "stride_bh": "i64",
                "cu_seqlens_stride": "i64",
                "h0": "i32",
                "H": "i32",
                "h_win": "i32",
                "max_chunks": "i32",
                "BT": "constexpr",
                "K": "constexpr",
                "MAX_SEQS_ONE": "constexpr",
            },
            {"BT": CHUNK_TOKENS, "K": KDA_HEAD_DIM, "MAX_SEQS_ONE": max_seqs_one},
            8,
            2,
        )
    )
    specs.append(
        (
            "_k2_state_carry_kernel",
            _k2_state_carry_kernel,
            {
                "wu_ptr": "*bf16",
                "kd_ptr": "*bf16",
                "lamc_ptr": "*fp32",
                "sch_ptr": "*bf16",
                "state_ptr": "*fp32",
                "cu_seqlens_ptr": "*i32",
                "init_idx_ptr": idx_sig,
                "final_idx_ptr": idx_sig,
                "num_seqs_ptr": "*i32",
                "num_tokens_ptr": "*i32",
                "seq_chunk_off_ptr": "*i32",
                "state_stride_slot": "i64",
                "state_stride_h": "i64",
                "init_idx_stride": "i64",
                "final_idx_stride": "i64",
                "cu_seqlens_stride": "i64",
                "null_state_idx": "i32",
                "h0": "i32",
                "H": "i32",
                "h_win": "i32",
                "max_chunks": "i32",
                "BT": "constexpr",
                "K": "constexpr",
                "BV": "constexpr",
                "MAX_SEQS_ONE": "constexpr",
                "HAS_NULL_SLOT": "constexpr",
            },
            {
                "BT": CHUNK_TOKENS,
                "K": KDA_HEAD_DIM,
                "BV": _K2_BV,
                "MAX_SEQS_ONE": max_seqs_one,
                "HAS_NULL_SLOT": has_null_slot,
            },
            4,
            2,
        )
    )
    if checkpoint_export:
        specs.append(
            (
                "_k2_ckpt_kernel",
                _k2_ckpt_kernel,
                {
                    "wu_ptr": "*bf16",
                    "sch_ptr": "*bf16",
                    "state_ptr": "*fp32",
                    "k_ptr": "*bf16",
                    "g_ptr": "*bf16",
                    "a_log_ptr": a_sig,
                    "dt_bias_ptr": dt_sig,
                    "cu_seqlens_ptr": "*i32",
                    "num_seqs_ptr": "*i32",
                    "num_tokens_ptr": "*i32",
                    "seq_chunk_off_ptr": "*i32",
                    "chunk_start_ptr": "*i32",
                    "ckpt_off_ptr": "*i32",
                    "ckpt_idx_ptr": idx_sig,
                    "stride_kt": "i64",
                    "stride_kh": "i64",
                    "stride_gt": "i64",
                    "stride_gh": "i64",
                    "a_log_stride": "i64",
                    "dt_bias_stride": "i64",
                    "state_stride_slot": "i64",
                    "state_stride_h": "i64",
                    "cu_seqlens_stride": "i64",
                    "ckpt_off_stride": "i64",
                    "ckpt_idx_stride": "i64",
                    "null_state_idx": "i32",
                    "h0": "i32",
                    "H": "i32",
                    "h_win": "i32",
                    "max_chunks": "i32",
                    "lower_bound": "fp32",
                    "eps": "fp32",
                    "BT": "constexpr",
                    "K": "constexpr",
                    "BV": "constexpr",
                    "QK_L2NORM": "constexpr",
                    "MAX_SEQS_ONE": "constexpr",
                    "HAS_NULL_SLOT": "constexpr",
                },
                {
                    "BT": CHUNK_TOKENS,
                    "K": KDA_HEAD_DIM,
                    "BV": _K2_CKPT_BV,
                    "QK_L2NORM": qk_l2norm,
                    "MAX_SEQS_ONE": max_seqs_one,
                    "HAS_NULL_SLOT": has_null_slot,
                },
                8,
                1,
            )
        )
    specs.append(
        (
            "_k3_output_kernel",
            _k3_output_kernel,
            {
                "qkd_ptr": "*bf16",
                "aqk_ptr": "*bf16",
                "wu_ptr": "*bf16",
                "sch_ptr": "*bf16",
                "o_ptr": "*bf16",
                "cu_seqlens_ptr": "*i32",
                "num_tokens_ptr": "*i32",
                "chunk_start_ptr": "*i32",
                "chunk_end_ptr": "*i32",
                "total_chunks_ptr": "*i32",
                "stride_ot": "i64",
                "stride_oh": "i64",
                "cu_seqlens_stride": "i64",
                "h0": "i32",
                "H": "i32",
                "h_win": "i32",
                "max_chunks": "i32",
                "BT": "constexpr",
                "K": "constexpr",
                "BV": "constexpr",
                "MAX_SEQS_ONE": "constexpr",
            },
            {
                "BT": CHUNK_TOKENS,
                "K": KDA_HEAD_DIM,
                "BV": _K3_BV,
                "MAX_SEQS_ONE": max_seqs_one,
            },
            4,
            2,
        )
    )
    return specs


def build_offline_compile_specs(
    *,
    qk_l2norm: bool = True,
    max_seqs_one: bool = False,
    checkpoint_export: bool = False,
    a_log_dtype: str = "float32",
    dt_bias_dtype: str = "float32",
    idx_dtype: str = "int32",
    has_null_slot: bool = True,
):
    """Return ``(name, fn, signature, constexprs, num_warps, num_stages)`` specs for offline checks."""
    return _kernel_signatures(
        qk_l2norm=qk_l2norm,
        max_seqs_one=max_seqs_one,
        checkpoint_export=checkpoint_export,
        a_log_dtype=a_log_dtype,
        dt_bias_dtype=dt_bias_dtype,
        idx_dtype=idx_dtype,
        has_null_slot=has_null_slot,
    )


def _warmup_arg(sig_type: str):
    if sig_type.startswith("*"):
        dtype_map = {
            "*bf16": torch.bfloat16,
            "*fp32": torch.float32,
            "*i32": torch.int32,
            "*i64": torch.int64,
        }
        return MockTensor(dtype_map[sig_type], (1,))
    if sig_type == "i32":
        # Sentinel not equal to 1 and not divisible by 16 matches do_not_specialize safely.
        return 3
    if sig_type == "i64":
        # Force 64-bit scalar IR specialization for do_not_specialize stride parameters.
        return 1 << 32
    if sig_type == "fp32":
        return 1.0
    raise ValueError(f"unsupported warmup signature type {sig_type!r}")


def _warmup_spec(spec) -> object:
    _, fn, signature, constexprs, num_warps, num_stages = spec
    kwargs = {}
    for name, sig_type in signature.items():
        if sig_type == "constexpr":
            kwargs[name] = constexprs[name]
        else:
            kwargs[name] = _warmup_arg(sig_type)
    return fn.warmup(grid=(1, 1, 1), num_warps=num_warps, num_stages=num_stages, **kwargs)


@program_cache(scope="preparation")
def compile_sm89_chunked(
    query_payload: Mapping[str, object],
    config_payload: Mapping[str, object],
    ordinal: int,
) -> tuple:
    """Compile and cache all SM89 chunked Triton kernels matching ``query_payload``."""
    del config_payload
    query = _tuning.KdaPrefillQuery(**dict(query_payload))
    specs = _kernel_signatures(
        qk_l2norm=bool(query.qk_l2norm),
        max_seqs_one=int(query.max_seqs) == 1,
        checkpoint_export=bool(query.checkpoint_export),
        a_log_dtype=str(query.a_log_dtype),
        dt_bias_dtype=str(query.dt_bias_dtype),
        idx_dtype=str(query.state_indices_dtype),
        has_null_slot=query.null_state_index is not None,
    )
    with torch.cuda.device(ordinal):
        programs = tuple(_warmup_spec(spec) for spec in specs)
    return programs


def launch_sm89_chunked(
    programs: tuple,
    sched: Sm89ChunkedSchedule,
    binding: _impl.Binding,
    *,
    lower_bound: float,
    scale: float,
    eps: float,
    qk_l2norm: bool,
    checkpoint_export: bool,
    grid_seqs: int,
) -> None:
    """Execute the SM89 chunked KDA prefill pipeline inside ``binding.ws``."""
    del qk_l2norm
    if binding.token_capacity <= 0 or grid_seqs <= 0 or sched.max_chunks <= 0:
        return

    caps = binding._state.caps
    ws = _bind_ws_views(binding.ws, sched)
    max_seqs_one = sched.max_seqs == 1
    heads = int(binding.q.shape[1])
    null_state_idx = -1 if caps.null_state_index is None else int(caps.null_state_index)

    # Programs tuple order matches _kernel_signatures(...)
    idx = 0
    k_map = None if max_seqs_one else programs[idx]
    if not max_seqs_one:
        idx += 1
    k1_gate = programs[idx]
    k1_gram = programs[idx + 1]
    k1_wy = programs[idx + 2]
    k2_state = programs[idx + 3]
    idx += 4
    k2_ckpt = programs[idx] if checkpoint_export else None
    if checkpoint_export:
        idx += 1
    k3_out = programs[idx]

    # Common strides
    stride_qt, stride_qh = int(binding.q.stride(0)), int(binding.q.stride(1))
    stride_kt, stride_kh = int(binding.k.stride(0)), int(binding.k.stride(1))
    stride_vt, stride_vh = int(binding.v.stride(0)), int(binding.v.stride(1))
    stride_gt, stride_gh = int(binding.raw_g.stride(0)), int(binding.raw_g.stride(1))
    stride_bt, stride_bh = int(binding.raw_beta.stride(0)), int(binding.raw_beta.stride(1))
    stride_ot, stride_oh = int(binding.output.stride(0)), int(binding.output.stride(1))
    a_log_stride = int(binding.A_log.stride(0))
    dt_bias_stride = int(binding.dt_bias.stride(0))
    state_stride_slot = int(binding.recurrent_state.stride(0))
    state_stride_h = int(binding.recurrent_state.stride(1))
    cu_seqlens_stride = int(binding.cu_seqlens.stride(0))
    init_idx_stride = int(binding.initial_state_indices.stride(0))
    final_idx_stride = int(binding.final_state_indices.stride(0))
    ckpt_off_stride = int(binding.checkpoint_offsets.stride(0))
    ckpt_idx_stride = int(binding.checkpoint_state_indices.stride(0))

    dummy_i32 = binding.num_tokens
    seq_chunk_off = dummy_i32 if ws.seq_chunk_off is None else ws.seq_chunk_off
    chunk_seq = dummy_i32 if ws.chunk_seq is None else ws.chunk_seq
    chunk_start = dummy_i32 if ws.chunk_start is None else ws.chunk_start
    chunk_end = dummy_i32 if ws.chunk_end is None else ws.chunk_end
    total_chunks = dummy_i32 if ws.total_chunks is None else ws.total_chunks

    h_win = sched.head_window
    max_chunks = sched.max_chunks
    num_k_tiles = KDA_HEAD_DIM // _K1_GATE_BK
    k2_v_tiles = KDA_HEAD_DIM // _K2_BV
    k2_ckpt_v_tiles = KDA_HEAD_DIM // _K2_CKPT_BV
    k3_v_tiles = KDA_HEAD_DIM // _K3_BV

    with torch.cuda.device(caps.device):
        if not max_seqs_one:
            k_map[(1, 1, 1)](
                binding.cu_seqlens,
                binding.num_seqs,
                binding.num_tokens,
                seq_chunk_off,
                chunk_seq,
                chunk_start,
                chunk_end,
                total_chunks,
                int(grid_seqs),
                cu_seqlens_stride,
            )

        for h0 in range(0, heads, h_win):
            k1_gate[(max_chunks * h_win * num_k_tiles, 1, 1)](
                binding.raw_g,
                binding.A_log,
                binding.dt_bias,
                ws.gc_buf,
                ws.lamc_buf,
                binding.cu_seqlens,
                binding.num_tokens,
                chunk_start,
                chunk_end,
                total_chunks,
                stride_gt,
                stride_gh,
                a_log_stride,
                dt_bias_stride,
                cu_seqlens_stride,
                int(h0),
                int(heads),
                int(h_win),
                int(max_chunks),
                float(lower_bound),
            )
            k1_gram[(max_chunks * h_win, 1, 1)](
                binding.q,
                binding.k,
                binding.raw_beta,
                ws.gc_buf,
                ws.qkd_buf,
                ws.ktb_buf,
                ws.aqk_buf,
                ws.l_buf,
                binding.cu_seqlens,
                binding.num_tokens,
                chunk_start,
                chunk_end,
                total_chunks,
                stride_qt,
                stride_qh,
                stride_kt,
                stride_kh,
                stride_bt,
                stride_bh,
                cu_seqlens_stride,
                int(h0),
                int(heads),
                int(h_win),
                int(max_chunks),
                float(scale),
                float(eps),
            )
            k1_wy[(max_chunks * h_win, 1, 1)](
                binding.v,
                binding.raw_beta,
                ws.l_buf,
                ws.ktb_buf,
                ws.wu_buf,
                binding.cu_seqlens,
                binding.num_tokens,
                chunk_start,
                chunk_end,
                total_chunks,
                stride_vt,
                stride_vh,
                stride_bt,
                stride_bh,
                cu_seqlens_stride,
                int(h0),
                int(heads),
                int(h_win),
                int(max_chunks),
            )
            k2_state[(h_win * k2_v_tiles, int(grid_seqs), 1)](
                ws.wu_buf,
                ws.qkd_buf,
                ws.lamc_buf,
                ws.s_buf,
                binding.recurrent_state,
                binding.cu_seqlens,
                binding.initial_state_indices,
                binding.final_state_indices,
                binding.num_seqs,
                binding.num_tokens,
                seq_chunk_off,
                state_stride_slot,
                state_stride_h,
                init_idx_stride,
                final_idx_stride,
                cu_seqlens_stride,
                int(null_state_idx),
                int(h0),
                int(heads),
                int(h_win),
                int(max_chunks),
            )
            if checkpoint_export:
                k2_ckpt[(h_win * k2_ckpt_v_tiles, int(grid_seqs), 1)](
                    ws.wu_buf,
                    ws.s_buf,
                    binding.recurrent_state,
                    binding.k,
                    binding.raw_g,
                    binding.A_log,
                    binding.dt_bias,
                    binding.cu_seqlens,
                    binding.num_seqs,
                    binding.num_tokens,
                    seq_chunk_off,
                    chunk_start,
                    binding.checkpoint_offsets,
                    binding.checkpoint_state_indices,
                    stride_kt,
                    stride_kh,
                    stride_gt,
                    stride_gh,
                    a_log_stride,
                    dt_bias_stride,
                    state_stride_slot,
                    state_stride_h,
                    cu_seqlens_stride,
                    ckpt_off_stride,
                    ckpt_idx_stride,
                    int(null_state_idx),
                    int(h0),
                    int(heads),
                    int(h_win),
                    int(max_chunks),
                    float(lower_bound),
                    float(eps),
                )
            k3_out[(max_chunks * h_win * k3_v_tiles, 1, 1)](
                ws.qkd_buf,
                ws.aqk_buf,
                ws.wu_buf,
                ws.s_buf,
                binding.output,
                binding.cu_seqlens,
                binding.num_tokens,
                chunk_start,
                chunk_end,
                total_chunks,
                stride_ot,
                stride_oh,
                cu_seqlens_stride,
                int(h0),
                int(heads),
                int(h_win),
                int(max_chunks),
            )
