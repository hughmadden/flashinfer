"""Native Triton batched and packed-varlen attention fallback for pre-Hopper (SM89) GPUs.

The CuTe DSL contiguous attention kernel in ``attention._shared.contiguous``
uses Hopper/Blackwell TMA descriptors and SM90+ pipelines. On Ada (SM89)
devices, this module implements the identical ``attention.varlen`` planned
batched and varlen contracts (including GQA, non-contiguous 16B-aligned row
strides, causal/sliding-window masks, natural-log attention sinks, block-sparse
CSR masks, and ``eager_bf16`` math mode) with precompiled, capture-safe Triton
kernels.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
import triton
import triton.language as tl

from b12x._lib.compile_plan import attach_programs, load_programs
from b12x._lib.compile_pool import CompileJob
from b12x._lib.program_cache import program_cache
from b12x._lib.scratch import (
    ScratchBufferSpec,
    scratch_buffer_spec,
    scratch_tensor,
)
from b12x.preparation import FrozenMapping, Plan

from ._tuning import TUNING, VarlenAttentionConfig, VarlenAttentionQuery

_LOG2E = tl.constexpr(1.4426950408889634)
_LN2 = tl.constexpr(0.6931471805599453)


@dataclass(frozen=True)
class _CompilePointer:
    dtype: torch.dtype
    alignment: int

    def data_ptr(self) -> int:
        return self.alignment


def _next_pow2(value: int) -> int:
    v = 1
    while v < int(value):
        v <<= 1
    return v


def _resolve_sm89_tile(
    *,
    q_head_dim: int,
    v_head_dim: int,
    block_sparse: bool,
    tile_m: int,
    tile_n: int,
    eager_bf16: bool,
) -> tuple[int, int, int, int, int, int]:
    """Return (sub_m, sub_n, block_d_qk, block_d_v, num_warps, num_stages).

    Keeps per-CTA shared memory comfortably below the 99 KiB Ada limit across
    all head dimensions up to 256 and block-sparse CSR geometries.
    """
    block_d_qk = max(16, _next_pow2(q_head_dim))
    block_d_v = max(16, _next_pow2(v_head_dim))
    if block_d_qk > 256 or block_d_v > 256:
        raise ValueError(
            f"SM89 Triton attention supports head dims <= 256, got q={q_head_dim}, v={v_head_dim}"
        )
    max_d = max(block_d_qk, block_d_v)
    if block_sparse:
        if tile_m <= 0 or tile_n <= 0:
            raise ValueError("block-sparse tile dimensions must be positive")
        sub_m = 64 if (tile_m % 64 == 0 and max_d <= 128) else (32 if tile_m % 32 == 0 else _next_pow2(min(tile_m, 64)))
        if max_d > 128 and sub_m > 32:
            sub_m = 32 if tile_m % 32 == 0 else sub_m
        sub_n = 32 if (tile_n % 32 == 0) else _next_pow2(min(tile_n, 64))
        num_stages = 1 if max_d > 128 else 2
        return sub_m, sub_n, block_d_qk, block_d_v, 4, num_stages
    if max_d <= 128:
        if eager_bf16:
            return 64, 32, block_d_qk, block_d_v, 4, 2
        return 64, 32, block_d_qk, block_d_v, 4, 2
    return 32, 32, block_d_qk, block_d_v, 4, 1


@triton.jit(
    do_not_specialize=[
        "q_stride_b",
        "q_stride_m",
        "q_stride_h",
        "k_stride_b",
        "k_stride_n",
        "k_stride_h",
        "v_stride_b",
        "v_stride_n",
        "v_stride_h",
        "o_stride_b",
        "o_stride_m",
        "o_stride_h",
        "lse_stride_b",
        "lse_stride_h",
        "seqlen_q_fixed",
        "seqlen_k_fixed",
        "softmax_scale",
        "window_left",
        "window_right",
    ]
)
def _sm89_attention_fwd_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    o_ptr,
    lse_ptr,
    cu_q_ptr,
    cu_k_ptr,
    sink_ptr,
    block_indices_ptr,
    block_offsets_ptr,
    q_stride_b,
    q_stride_m,
    q_stride_h,
    k_stride_b,
    k_stride_n,
    k_stride_h,
    v_stride_b,
    v_stride_n,
    v_stride_h,
    o_stride_b,
    o_stride_m,
    o_stride_h,
    lse_stride_b,
    lse_stride_h,
    seqlen_q_fixed,
    seqlen_k_fixed,
    softmax_scale,
    window_left,
    window_right,
    Q_HEAD_DIM: tl.constexpr,
    V_HEAD_DIM: tl.constexpr,
    BLOCK_D_QK: tl.constexpr,
    BLOCK_D_V: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    QHEAD_PER_KVHEAD: tl.constexpr,
    IS_VARLEN: tl.constexpr,
    CAUSAL: tl.constexpr,
    HAS_WINDOW_LEFT: tl.constexpr,
    HAS_WINDOW_RIGHT: tl.constexpr,
    HAS_SINK: tl.constexpr,
    BLOCK_SPARSE: tl.constexpr,
    PER_SEGMENT_TILES: tl.constexpr,
    SPARSE_TILE_M: tl.constexpr,
    SPARSE_TILE_N: tl.constexpr,
    EAGER_BF16: tl.constexpr,
):
    pid_m = tl.program_id(0)
    q_head = tl.program_id(1)
    batch_idx = tl.program_id(2)
    kv_head = q_head // QHEAD_PER_KVHEAD

    if IS_VARLEN:
        q_start = tl.load(cu_q_ptr + batch_idx).to(tl.int32)
        q_end = tl.load(cu_q_ptr + batch_idx + 1).to(tl.int32)
        k_start = tl.load(cu_k_ptr + batch_idx).to(tl.int32)
        k_end = tl.load(cu_k_ptr + batch_idx + 1).to(tl.int32)
        seqlen_q = tl.maximum(q_end - q_start, 0)
        seqlen_k = tl.maximum(k_end - k_start, 0)
        q_batch_base = q_start.to(tl.int64) * q_stride_m
        k_batch_base = k_start.to(tl.int64) * k_stride_n
        v_batch_base = k_start.to(tl.int64) * v_stride_n
        o_batch_base = q_start.to(tl.int64) * o_stride_m
        lse_batch_base = q_start.to(tl.int64)
    else:
        q_start = tl.zeros((), dtype=tl.int32)
        seqlen_q = seqlen_q_fixed.to(tl.int32)
        seqlen_k = seqlen_k_fixed.to(tl.int32)
        q_batch_base = batch_idx.to(tl.int64) * q_stride_b
        k_batch_base = batch_idx.to(tl.int64) * k_stride_b
        v_batch_base = batch_idx.to(tl.int64) * v_stride_b
        o_batch_base = batch_idx.to(tl.int64) * o_stride_b
        lse_batch_base = batch_idx.to(tl.int64) * lse_stride_b

    if BLOCK_SPARSE:
        sub_per_tile_m: tl.constexpr = (SPARSE_TILE_M + BLOCK_M - 1) // BLOCK_M
        csr_m_block = pid_m // sub_per_tile_m
        sub_m_idx = pid_m % sub_per_tile_m
        m_start = csr_m_block * SPARSE_TILE_M + sub_m_idx * BLOCK_M
        m_tile_end = tl.minimum((csr_m_block + 1) * SPARSE_TILE_M, seqlen_q)
    else:
        m_start = pid_m * BLOCK_M
        m_tile_end = seqlen_q

    if m_start >= seqlen_q:
        return

    m_offs = m_start + tl.arange(0, BLOCK_M)
    m_mask = m_offs < m_tile_end
    d_qk = tl.arange(0, BLOCK_D_QK)
    d_qk_mask = d_qk < Q_HEAD_DIM
    d_v = tl.arange(0, BLOCK_D_V)
    d_v_mask = d_v < V_HEAD_DIM
    n_arange = tl.arange(0, BLOCK_N)

    q_head_i64 = q_head.to(tl.int64)
    kv_head_i64 = kv_head.to(tl.int64)

    q_base = q_ptr + q_batch_base + q_head_i64 * q_stride_h
    k_base = k_ptr + k_batch_base + kv_head_i64 * k_stride_h
    v_base = v_ptr + v_batch_base + kv_head_i64 * v_stride_h

    q_tile = tl.load(
        q_base + m_offs.to(tl.int64)[:, None] * q_stride_m + d_qk.to(tl.int64)[None, :],
        mask=m_mask[:, None] & d_qk_mask[None, :],
        other=0.0,
    )

    scale = softmax_scale.to(tl.float32)
    scale_log2 = (scale * _LOG2E).to(tl.float32)
    neg_inf = tl.full((), float("-inf"), dtype=tl.float32)

    if EAGER_BF16:
        # Two-pass BF16-rounded score and normalized-probability path matching
        # varlen._eager_bf16's numerical boundary without intermediate buffers.
        row_max = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        row_sum = tl.zeros((BLOCK_M,), dtype=tl.float32)
        num_n_blocks = (seqlen_k + BLOCK_N - 1) // BLOCK_N
        for n_block in range(0, num_n_blocks):
            n_start = n_block * BLOCK_N
            n_offs = n_start + n_arange
            n_mask = n_offs < seqlen_k
            k_tile = tl.load(
                k_base
                + n_offs.to(tl.int64)[:, None] * k_stride_n
                + d_qk.to(tl.int64)[None, :],
                mask=n_mask[:, None] & d_qk_mask[None, :],
                other=0.0,
            )
            qk = tl.dot(q_tile, tl.trans(k_tile))
            qk = (qk.to(tl.bfloat16).to(tl.float32) * scale).to(tl.bfloat16).to(
                tl.float32
            )
            valid = m_mask[:, None] & n_mask[None, :]
            s = tl.where(valid, qk, neg_inf)
            m_ij = tl.max(s, axis=1)
            m_new = tl.maximum(row_max, m_ij)
            alpha = tl.where(m_new > neg_inf, tl.exp(row_max - m_new), 0.0)
            p = tl.where(valid, tl.exp(s - m_new[:, None]), 0.0)
            row_sum = row_sum * alpha + tl.sum(p, axis=1)
            row_max = m_new

        valid_sum = (row_sum > 0.0) & (row_sum == row_sum)
        safe_sum = tl.where(valid_sum, row_sum, 1.0)
        inv_sum = tl.where(valid_sum, 1.0 / safe_sum, 0.0)
        acc = tl.zeros((BLOCK_M, BLOCK_D_V), dtype=tl.float32)
        for n_block in range(0, num_n_blocks):
            n_start = n_block * BLOCK_N
            n_offs = n_start + n_arange
            n_mask = n_offs < seqlen_k
            k_tile = tl.load(
                k_base
                + n_offs.to(tl.int64)[:, None] * k_stride_n
                + d_qk.to(tl.int64)[None, :],
                mask=n_mask[:, None] & d_qk_mask[None, :],
                other=0.0,
            )
            v_tile = tl.load(
                v_base
                + n_offs.to(tl.int64)[:, None] * v_stride_n
                + d_v.to(tl.int64)[None, :],
                mask=n_mask[:, None] & d_v_mask[None, :],
                other=0.0,
            )
            qk = tl.dot(q_tile, tl.trans(k_tile))
            qk = (qk.to(tl.bfloat16).to(tl.float32) * scale).to(tl.bfloat16).to(
                tl.float32
            )
            valid = m_mask[:, None] & n_mask[None, :]
            diff = tl.where(valid, qk - row_max[:, None], neg_inf)
            p = tl.where(valid, tl.exp(diff) * inv_sum[:, None], 0.0)
            acc += tl.dot(p.to(tl.bfloat16), v_tile)

        out_tile = acc
        lse_tile = tl.where(valid_sum, row_max + tl.log(safe_sum), neg_inf)
    else:
        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D_V), dtype=tl.float32)

        if BLOCK_SPARSE:
            tile_idx = csr_m_block
            if PER_SEGMENT_TILES:
                tile_idx = q_start // SPARSE_TILE_M + csr_m_block
            csr_begin = tl.load(block_offsets_ptr + tile_idx).to(tl.int32)
            csr_end = tl.load(block_offsets_ptr + tile_idx + 1).to(tl.int32)
            list_count = tl.maximum(csr_end - csr_begin, 0)
            sub_per_tile_n: tl.constexpr = (SPARSE_TILE_N + BLOCK_N - 1) // BLOCK_N
            for list_i in range(0, list_count):
                k_block = tl.load(block_indices_ptr + csr_begin + list_i).to(tl.int32)
                k_block_start = k_block * SPARSE_TILE_N
                k_block_end = tl.minimum(k_block_start + SPARSE_TILE_N, seqlen_k)
                for sub_n in tl.static_range(sub_per_tile_n):
                    n_start = k_block_start + sub_n * BLOCK_N
                    n_offs = n_start + n_arange
                    n_mask = n_offs < k_block_end
                    k_tile = tl.load(
                        k_base
                        + n_offs.to(tl.int64)[:, None] * k_stride_n
                        + d_qk.to(tl.int64)[None, :],
                        mask=n_mask[:, None] & d_qk_mask[None, :],
                        other=0.0,
                    )
                    v_tile = tl.load(
                        v_base
                        + n_offs.to(tl.int64)[:, None] * v_stride_n
                        + d_v.to(tl.int64)[None, :],
                        mask=n_mask[:, None] & d_v_mask[None, :],
                        other=0.0,
                    )
                    qk = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
                    valid = m_mask[:, None] & n_mask[None, :]
                    qk = tl.where(valid, qk, neg_inf)
                    m_ij = tl.max(qk, axis=1)
                    m_new = tl.maximum(m_i, m_ij)
                    alpha = tl.where(m_new > neg_inf, tl.exp2(m_i - m_new), 0.0)
                    p = tl.where(valid, tl.exp2(qk - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p, axis=1)
                    acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                    m_i = m_new
        else:
            # Compute tight [n_block_min, n_block_max) bounds matching BlockInfo.
            n_block_min = tl.zeros((), dtype=tl.int32)
            n_block_max = (seqlen_k + BLOCK_N - 1) // BLOCK_N
            diag_shift = seqlen_k - seqlen_q
            if CAUSAL:
                max_k_excl = m_start + BLOCK_M + diag_shift
                causal_max = tl.where(
                    max_k_excl > 0, (max_k_excl + BLOCK_N - 1) // BLOCK_N, 0
                )
                n_block_max = tl.minimum(n_block_max, causal_max)
            if HAS_WINDOW_RIGHT:
                max_k_excl = m_start + BLOCK_M + diag_shift + window_right
                right_max = tl.where(
                    max_k_excl > 0, (max_k_excl + BLOCK_N - 1) // BLOCK_N, 0
                )
                n_block_max = tl.minimum(n_block_max, right_max)
            if HAS_WINDOW_LEFT:
                min_k_incl = m_start + diag_shift - window_left
                n_block_min = tl.where(min_k_incl > 0, min_k_incl // BLOCK_N, 0)

            for n_block in range(n_block_min, n_block_max):
                n_start = n_block * BLOCK_N
                n_offs = n_start + n_arange
                n_mask = n_offs < seqlen_k
                k_tile = tl.load(
                    k_base
                    + n_offs.to(tl.int64)[:, None] * k_stride_n
                    + d_qk.to(tl.int64)[None, :],
                    mask=n_mask[:, None] & d_qk_mask[None, :],
                    other=0.0,
                )
                v_tile = tl.load(
                    v_base
                    + n_offs.to(tl.int64)[:, None] * v_stride_n
                    + d_v.to(tl.int64)[None, :],
                    mask=n_mask[:, None] & d_v_mask[None, :],
                    other=0.0,
                )
                qk = tl.dot(q_tile, tl.trans(k_tile)) * scale_log2
                valid = m_mask[:, None] & n_mask[None, :]
                anchor = m_offs[:, None] + diag_shift
                if CAUSAL:
                    valid = valid & (n_offs[None, :] <= anchor)
                if HAS_WINDOW_LEFT:
                    valid = valid & (n_offs[None, :] >= anchor - window_left)
                if HAS_WINDOW_RIGHT:
                    valid = valid & (n_offs[None, :] <= anchor + window_right)
                qk = tl.where(valid, qk, neg_inf)
                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                alpha = tl.where(m_new > neg_inf, tl.exp2(m_i - m_new), 0.0)
                p = tl.where(valid, tl.exp2(qk - m_new[:, None]), 0.0)
                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v_tile.dtype), v_tile)
                m_i = m_new

        m_i_ln = (m_i * _LN2).to(tl.float32)
        if HAS_SINK:
            sink_val = tl.load(sink_ptr + q_head_i64).to(tl.float32)
            m_final = tl.maximum(m_i_ln, sink_val)
            s_alpha = tl.where(m_i_ln > neg_inf, tl.exp(m_i_ln - m_final), 0.0)
            acc = acc * s_alpha[:, None]
            l_i = l_i * s_alpha + tl.exp(sink_val - m_final)
            m_i_ln = m_final

        valid_sum = (l_i > 0.0) & (l_i == l_i)
        safe_sum = tl.where(valid_sum, l_i, 1.0)
        inv_sum = tl.where(valid_sum, 1.0 / safe_sum, 0.0)
        out_tile = acc * inv_sum[:, None]
        lse_tile = tl.where(valid_sum, m_i_ln + tl.log(safe_sum), neg_inf)

    o_base = o_ptr + o_batch_base + q_head_i64 * o_stride_h
    tl.store(
        o_base + m_offs.to(tl.int64)[:, None] * o_stride_m + d_v.to(tl.int64)[None, :],
        out_tile.to(q_tile.dtype),
        mask=m_mask[:, None] & d_v_mask[None, :],
    )
    lse_base = lse_ptr + lse_batch_base + q_head_i64 * lse_stride_h
    tl.store(
        lse_base + m_offs.to(tl.int64),
        lse_tile,
        mask=m_mask,
    )


def _warmup_attention_kernel(
    *,
    dtype: torch.dtype,
    q_heads: int,
    kv_heads: int,
    q_head_dim: int,
    v_head_dim: int,
    is_varlen: bool,
    causal: bool,
    window_left: int,
    window_right: int,
    has_sink: bool,
    block_sparse: bool,
    per_segment_tiles: bool,
    tile_m: int,
    tile_n: int,
    eager_bf16: bool,
):
    sub_m, sub_n, block_d_qk, block_d_v, num_warps, num_stages = _resolve_sm89_tile(
        q_head_dim=q_head_dim,
        v_head_dim=v_head_dim,
        block_sparse=block_sparse,
        tile_m=tile_m,
        tile_n=tile_n,
        eager_bf16=eager_bf16,
    )
    io_align = (
        16
        if (q_head_dim * dtype.itemsize) % 16 == 0
        and (v_head_dim * dtype.itemsize) % 16 == 0
        else dtype.itemsize
    )
    p_io = _CompilePointer(dtype, io_align)
    p_f32 = _CompilePointer(torch.float32, 4)
    p_i32 = _CompilePointer(torch.int32, 4)
    qhead_per_kvhead = q_heads // kv_heads
    prog = _sm89_attention_fwd_kernel.warmup(
        p_io,  # q
        p_io,  # k
        p_io,  # v
        p_io,  # o
        p_f32,  # lse
        p_i32,  # cu_q
        p_i32,  # cu_k
        p_f32,  # sink
        p_i32,  # block_indices
        p_i32,  # block_offsets
        q_heads * q_head_dim,  # q_stride_b
        q_heads * q_head_dim,  # q_stride_m
        q_head_dim,  # q_stride_h
        kv_heads * q_head_dim,  # k_stride_b
        kv_heads * q_head_dim,  # k_stride_n
        q_head_dim,  # k_stride_h
        kv_heads * v_head_dim,  # v_stride_b
        kv_heads * v_head_dim,  # v_stride_n
        v_head_dim,  # v_stride_h
        q_heads * v_head_dim,  # o_stride_b
        q_heads * v_head_dim,  # o_stride_m
        v_head_dim,  # o_stride_h
        q_heads,  # lse_stride_b
        1,  # lse_stride_h
        1,  # seqlen_q_fixed
        1,  # seqlen_k_fixed
        q_head_dim**-0.5,  # softmax_scale
        int(window_left),
        int(window_right),
        Q_HEAD_DIM=int(q_head_dim),
        V_HEAD_DIM=int(v_head_dim),
        BLOCK_D_QK=int(block_d_qk),
        BLOCK_D_V=int(block_d_v),
        BLOCK_M=int(sub_m),
        BLOCK_N=int(sub_n),
        QHEAD_PER_KVHEAD=int(qhead_per_kvhead),
        IS_VARLEN=bool(is_varlen),
        CAUSAL=bool(causal and not block_sparse),
        HAS_WINDOW_LEFT=bool(window_left >= 0 and not block_sparse),
        HAS_WINDOW_RIGHT=bool(window_right >= 0 and not block_sparse),
        HAS_SINK=bool(has_sink),
        BLOCK_SPARSE=bool(block_sparse),
        PER_SEGMENT_TILES=bool(per_segment_tiles),
        SPARSE_TILE_M=int(tile_m) if block_sparse else int(sub_m),
        SPARSE_TILE_N=int(tile_n) if block_sparse else int(sub_n),
        EAGER_BF16=bool(eager_bf16),
        num_warps=num_warps,
        num_stages=num_stages,
        grid=(1, q_heads, 1),
    )
    return prog, sub_m, sub_n, block_d_qk, block_d_v


@program_cache(scope="preparation")
def compile_sm89_batched_attention(query_payload, invocation, config_payload, ordinal):
    query = VarlenAttentionQuery(**dict(query_payload))
    config = VarlenAttentionConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    values = dict(invocation)
    with torch.cuda.device(ordinal):
        prog, *_ = _warmup_attention_kernel(
            dtype=getattr(torch, values["dtype"]),
            q_heads=query.q_heads,
            kv_heads=query.kv_heads,
            q_head_dim=query.q_head_dim,
            v_head_dim=query.v_head_dim,
            is_varlen=False,
            causal=bool(values["causal"]),
            window_left=int(values["window_size_left"]),
            window_right=int(values["window_size_right"]),
            has_sink=bool(values["has_attention_sink_bias"]),
            block_sparse=False,
            per_segment_tiles=False,
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            eager_bf16=False,
        )
    return (prog,)


@program_cache(scope="preparation")
def compile_sm89_varlen_attention(query_payload, invocation, config_payload, ordinal):
    query = VarlenAttentionQuery(**dict(query_payload))
    config = VarlenAttentionConfig.from_config(FrozenMapping(config_payload))
    TUNING.validate_query(query, None)
    TUNING.validate_config(query, config, None)
    values = dict(invocation)
    with torch.cuda.device(ordinal):
        prog, *_ = _warmup_attention_kernel(
            dtype=getattr(torch, values["dtype"]),
            q_heads=query.q_heads,
            kv_heads=query.kv_heads,
            q_head_dim=query.q_head_dim,
            v_head_dim=query.v_head_dim,
            is_varlen=True,
            causal=bool(values["causal"]),
            window_left=int(values["window_size_left"]),
            window_right=int(values["window_size_right"]),
            has_sink=bool(values["has_attention_sink_bias"]),
            block_sparse=bool(values.get("block_sparse", False)),
            per_segment_tiles=bool(values.get("per_segment_tiles", False)),
            tile_m=config.tile_m,
            tile_n=config.tile_n,
            eager_bf16=query.math_mode == "eager_bf16",
        )
    return (prog,)


@dataclass(frozen=True)
class _Sm89BatchedPlan:
    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    causal: bool
    window_size_left: int
    window_size_right: int
    has_attention_sink_bias: bool
    tile_m: int
    tile_n: int
    sub_m: int
    sub_n: int
    block_d_qk: int
    block_d_v: int
    compiled: tuple


@dataclass(frozen=True)
class _Sm89VarlenPlan:
    q_shape: tuple[int, ...]
    k_shape: tuple[int, ...]
    v_shape: tuple[int, ...]
    q_stride: tuple[int, ...]
    k_stride: tuple[int, ...]
    v_stride: tuple[int, ...]
    cu_seqlens_q_shape: tuple[int, ...]
    cu_seqlens_k_shape: tuple[int, ...]
    device: torch.device
    dtype: torch.dtype
    causal: bool
    window_size_left: int
    window_size_right: int
    has_attention_sink_bias: bool
    max_seqlen_q: int
    max_seqlen_k: int
    block_sparse: bool
    per_segment_tiles: bool
    num_q_tiles: int
    total_blocks_cap: int
    math_mode: str
    tile_m: int
    tile_n: int
    sub_m: int
    sub_n: int
    block_d_qk: int
    block_d_v: int
    compiled: tuple


@dataclass(frozen=True)
class _Sm89ScratchPlan:
    plan: object
    _scratch_specs: tuple[ScratchBufferSpec, ...]

    def scratch_specs(self) -> tuple[ScratchBufferSpec, ...]:
        return self._scratch_specs

    def shapes_and_dtypes(self) -> tuple[tuple[tuple[int, ...], torch.dtype], ...]:
        return tuple((spec.shape, spec.dtype) for spec in self._scratch_specs)


@dataclass(frozen=True)
class _Sm89BatchedRuntimeBinding:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    output: torch.Tensor
    lse: torch.Tensor
    plan: _Sm89BatchedPlan
    softmax_scale: float
    attention_sink_bias: torch.Tensor | None


@dataclass(frozen=True)
class _Sm89VarlenRuntimeBinding:
    q: torch.Tensor
    k: torch.Tensor
    v: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    output: torch.Tensor
    lse: torch.Tensor
    plan: _Sm89VarlenPlan
    max_seqlen_q: int
    max_seqlen_k: int
    softmax_scale: float
    attention_sink_bias: torch.Tensor | None


def _lse_shape(q_shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(q_shape) == 3:
        return (q_shape[1], q_shape[0])
    return (q_shape[0], q_shape[2], q_shape[1])


def _output_shape(
    q_shape: tuple[int, ...], v_shape: tuple[int, ...]
) -> tuple[int, ...]:
    return (*q_shape[:-1], int(v_shape[-1]))


def _arena_lse_view(arena: torch.Tensor, shape: tuple[int, ...]) -> torch.Tensor:
    numel = 1
    for dim in shape:
        numel *= int(dim)
    return arena.narrow(0, 0, numel * 4).view(torch.float32).view(shape)


@dataclass(frozen=True)
class _Sm89BatchedState:
    plan: _Sm89BatchedPlan
    scratch_plan: _Sm89ScratchPlan
    sink_storage: torch.Tensor | None

    @property
    def __b12x_dependencies__(self):
        return (self.plan,)

    def _sink(self, attention_sink_bias):
        from b12x.attention._shared.contiguous import api as contiguous

        sink = contiguous._validate_attention_sink_bias_metadata(
            attention_sink_bias,
            q_shape=self.plan.q_shape,
            device=self.plan.device,
        )
        if sink is None:
            if self.plan.has_attention_sink_bias:
                raise ValueError(
                    "attention_sink_bias is required by this prepared plan"
                )
            return self.sink_storage
        if not self.plan.has_attention_sink_bias:
            raise ValueError(
                "attention_sink_bias is not enabled for this prepared plan"
            )
        if self.sink_storage is not None:
            return self.sink_storage
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            raise ValueError("prepared attention sink requires conversion storage")
        return sink

    def bind(
        self,
        *,
        plan: Plan | None = None,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        softmax_scale=None,
        attention_sink_bias=None,
    ):
        from b12x.attention._shared.contiguous import api as contiguous
        from ._preparation import BatchedBinding

        q_shape, k_shape, v_shape, device, dtype = contiguous._validate_forward_inputs(
            q, k, v
        )
        if (
            q_shape != self.plan.q_shape
            or k_shape != self.plan.k_shape
            or v_shape != self.plan.v_shape
            or device != self.plan.device
            or dtype != self.plan.dtype
        ):
            raise ValueError(
                "attention plan mismatch: "
                f"expected q/k/v/device/dtype="
                f"{(self.plan.q_shape, self.plan.k_shape, self.plan.v_shape, self.plan.device, self.plan.dtype)}, "
                f"got {(q_shape, k_shape, v_shape, device, dtype)}"
            )
        sink = self._sink(attention_sink_bias)
        arena = scratch_tensor(
            scratch, self.scratch_plan.scratch_specs(), owner="contiguous attention"
        )
        return_lse = lse is not None or out is None
        expected_out = _output_shape(q_shape, v_shape)
        expected_lse = _lse_shape(q_shape)
        if out is None:
            out = torch.empty(expected_out, dtype=dtype, device=device)
        if lse is None:
            lse = (
                torch.empty(expected_lse, dtype=torch.float32, device=device)
                if return_lse
                else _arena_lse_view(arena, expected_lse)
            )
        if (
            out.shape != expected_out
            or out.dtype != dtype
            or out.device != device
            or not out.is_contiguous()
            or lse.shape != expected_lse
            or lse.dtype != torch.float32
            or lse.device != device
            or not lse.is_contiguous()
        ):
            raise ValueError("attention output and lse must match plan geometry")
        scale = q_shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
        if not math.isfinite(scale):
            raise ValueError("softmax_scale must be finite")
        runtime_binding = _Sm89BatchedRuntimeBinding(
            q=q,
            k=k,
            v=v,
            output=out,
            lse=lse,
            plan=self.plan,
            softmax_scale=scale,
            attention_sink_bias=sink,
        )
        return BatchedBinding(
            plan,
            runtime_binding,
            attention_sink_bias
            if self.sink_storage is not None and attention_sink_bias is not None
            else None,
            self.sink_storage if attention_sink_bias is not None else None,
            return_lse=return_lse,
        )

    def run(self, binding):
        if binding.sink_source is not None:
            binding.sink_storage.copy_(binding.sink_source)
        active = binding.binding
        if active.plan is not self.plan:
            raise ValueError("batched attention binding belongs to another plan")
        q, k, v = active.q, active.k, active.v
        out, lse = active.output, active.lse
        if q.ndim == 3:
            num_batch = 1
            seqlen_q, q_heads, q_dim = q.shape
            seqlen_k, kv_heads, _ = k.shape
            v_dim = v.shape[-1]
            q_sb, q_sm, q_sh = 0, q.stride(0), q.stride(1)
            k_sb, k_sn, k_sh = 0, k.stride(0), k.stride(1)
            v_sb, v_sn, v_sh = 0, v.stride(0), v.stride(1)
            o_sb, o_sm, o_sh = 0, out.stride(0), out.stride(1)
            lse_sb, lse_sh = 0, lse.stride(0)
        else:
            num_batch, seqlen_q, q_heads, q_dim = q.shape
            _, seqlen_k, kv_heads, _ = k.shape
            v_dim = v.shape[-1]
            q_sb, q_sm, q_sh = q.stride(0), q.stride(1), q.stride(2)
            k_sb, k_sn, k_sh = k.stride(0), k.stride(1), k.stride(2)
            v_sb, v_sn, v_sh = v.stride(0), v.stride(1), v.stride(2)
            o_sb, o_sm, o_sh = out.stride(0), out.stride(1), out.stride(2)
            lse_sb, lse_sh = lse.stride(0), lse.stride(1)
        if num_batch <= 0 or seqlen_q <= 0:
            return out, lse
        grid_m = triton.cdiv(seqlen_q, self.plan.sub_m)
        sink_ptr = (
            active.attention_sink_bias
            if active.attention_sink_bias is not None
            else lse
        )
        dummy_i32 = lse.view(torch.int32)
        with torch.cuda.device(self.plan.device):
            self.plan.compiled[0][(grid_m, q_heads, num_batch)](
                q,
                k,
                v,
                out,
                lse,
                dummy_i32,
                dummy_i32,
                sink_ptr,
                dummy_i32,
                dummy_i32,
                int(q_sb),
                int(q_sm),
                int(q_sh),
                int(k_sb),
                int(k_sn),
                int(k_sh),
                int(v_sb),
                int(v_sn),
                int(v_sh),
                int(o_sb),
                int(o_sm),
                int(o_sh),
                int(lse_sb),
                int(lse_sh),
                int(seqlen_q),
                int(seqlen_k),
                float(active.softmax_scale),
                int(self.plan.window_size_left),
                int(self.plan.window_size_right),
                int(q_dim),
                int(v_dim),
                int(self.plan.block_d_qk),
                int(self.plan.block_d_v),
                int(self.plan.sub_m),
                int(self.plan.sub_n),
                int(q_heads // kv_heads),
                False,
                bool(self.plan.causal),
                bool(self.plan.window_size_left >= 0),
                bool(self.plan.window_size_right >= 0),
                bool(self.plan.has_attention_sink_bias),
                False,
                False,
                int(self.plan.sub_m),
                int(self.plan.sub_n),
                False,
            )
        return out, lse


@dataclass(frozen=True)
class _Sm89VarlenState:
    plan: _Sm89VarlenPlan
    scratch_plan: _Sm89ScratchPlan
    sink_storage: torch.Tensor | None

    @property
    def __b12x_dependencies__(self):
        return (self.plan,)

    def _sink(self, attention_sink_bias):
        from b12x.attention._shared.contiguous import api as contiguous

        sink = contiguous._validate_attention_sink_bias_metadata(
            attention_sink_bias,
            q_shape=self.plan.q_shape,
            device=self.plan.device,
        )
        if sink is None:
            if self.plan.has_attention_sink_bias:
                raise ValueError(
                    "attention_sink_bias is required by this prepared plan"
                )
            return self.sink_storage
        if not self.plan.has_attention_sink_bias:
            raise ValueError(
                "attention_sink_bias is not enabled for this prepared plan"
            )
        if self.sink_storage is not None:
            return self.sink_storage
        if sink.dtype != torch.float32 or not sink.is_contiguous():
            raise ValueError("prepared attention sink requires conversion storage")
        return sink

    def bind(
        self,
        *,
        plan: Plan | None = None,
        scratch,
        out=None,
        lse=None,
        q,
        k,
        v,
        cu_seqlens_q,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        softmax_scale=None,
        causal=None,
        window_size=None,
        attention_sink_bias=None,
        block_indices=None,
        block_offsets=None,
    ):
        from b12x.attention._shared.contiguous import api as contiguous
        from ._preparation import VarlenBinding

        if cu_seqlens_k is None:
            cu_seqlens_k = cu_seqlens_q
        eager_bf16 = self.plan.math_mode == "eager_bf16"
        if eager_bf16 and (
            causal not in (None, False)
            or any(
                value is not None
                for value in (
                    window_size,
                    attention_sink_bias,
                    block_indices,
                    block_offsets,
                )
            )
        ):
            raise ValueError(
                "eager_bf16 binding requires dense noncausal attention without windows or sinks"
            )
        (
            q_shape,
            k_shape,
            v_shape,
            cu_q_shape,
            cu_k_shape,
            device,
            dtype,
        ) = contiguous._validate_varlen_inputs(
            q,
            k,
            v,
            cu_seqlens_q,
            cu_seqlens_k,
            allow_row_padding=not eager_bf16,
        )
        if device != self.plan.device or dtype != self.plan.dtype:
            raise ValueError("varlen binding device or dtype differs from plan")
        for name, shape, capacity in (
            ("q", q_shape, self.plan.q_shape),
            ("k", k_shape, self.plan.k_shape),
            ("v", v_shape, self.plan.v_shape),
            ("cu_seqlens_q", cu_q_shape, self.plan.cu_seqlens_q_shape),
            ("cu_seqlens_k", cu_k_shape, self.plan.cu_seqlens_k_shape),
        ):
            if shape[1:] != capacity[1:] or shape[0] > capacity[0]:
                raise ValueError(
                    f"{name} shape {shape} exceeds or differs from prepared {capacity}"
                )
        if not eager_bf16:
            if (
                tuple(q.stride()) != self.plan.q_stride
                or tuple(k.stride()) != self.plan.k_stride
                or tuple(v.stride()) != self.plan.v_stride
            ):
                raise ValueError("varlen attention input strides must match the prepared q/k/v strides")
        if self.plan.block_sparse:
            for name, tensor, capacity in (
                ("block_indices", block_indices, self.plan.total_blocks_cap),
                ("block_offsets", block_offsets, self.plan.num_q_tiles + 1),
            ):
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"Sparse attention requires {name}")
                if (
                    tensor.dtype != torch.int32
                    or tensor.device != self.plan.device
                    or tensor.ndim != 1
                    or not tensor.is_contiguous()
                    or tensor.numel() < capacity
                ):
                    raise ValueError(
                        f"{name} must be contiguous CUDA int32 with capacity {capacity}"
                    )
        resolved_max_q = (
            self.plan.max_seqlen_q if max_seqlen_q is None else int(max_seqlen_q)
        )
        resolved_max_k = (
            self.plan.max_seqlen_k if max_seqlen_k is None else int(max_seqlen_k)
        )
        if not 0 <= resolved_max_q <= self.plan.max_seqlen_q:
            raise ValueError(
                f"max_seqlen_q mismatch: plan has {self.plan.max_seqlen_q}, got {resolved_max_q}"
            )
        if not 0 <= resolved_max_k <= self.plan.max_seqlen_k:
            raise ValueError(
                f"max_seqlen_k mismatch: plan has {self.plan.max_seqlen_k}, got {resolved_max_k}"
            )
        if causal is not None and bool(causal) != self.plan.causal:
            raise ValueError(
                f"causal mismatch: plan has {self.plan.causal}, got {causal}"
            )
        if window_size is not None:
            left, right = contiguous._normalize_window_size(window_size)
            if (
                left != self.plan.window_size_left
                or right != self.plan.window_size_right
            ):
                raise ValueError(
                    "window_size mismatch: "
                    f"plan has {(self.plan.window_size_left, self.plan.window_size_right)}, "
                    f"got {(left, right)}"
                )
        sink = self._sink(attention_sink_bias)
        arena = scratch_tensor(
            scratch,
            self.scratch_plan.scratch_specs(),
            owner="varlen contiguous attention",
        )
        return_lse = lse is not None or out is None
        live_q, q_heads, _ = q_shape
        v_dim = v_shape[-1]
        expected_out = (live_q, q_heads, v_dim)
        expected_lse = (q_heads, live_q)
        if out is None:
            out = torch.empty(expected_out, dtype=dtype, device=device)
        if lse is None:
            lse = (
                torch.empty(expected_lse, dtype=torch.float32, device=device)
                if return_lse
                else _arena_lse_view(arena, expected_lse)
            )
        if (
            out.shape != expected_out
            or out.dtype != dtype
            or out.device != device
            or not out.is_contiguous()
            or lse.shape != expected_lse
            or lse.dtype != torch.float32
            or lse.device != device
            or lse.stride(1) != 1
            or lse.stride(0) < live_q
        ):
            raise ValueError(
                "attention output and lse must match the live query geometry"
            )
        scale = q_shape[-1] ** -0.5 if softmax_scale is None else float(softmax_scale)
        if not math.isfinite(scale):
            raise ValueError("softmax_scale must be finite")
        runtime_binding = _Sm89VarlenRuntimeBinding(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            output=out,
            lse=lse,
            plan=self.plan,
            max_seqlen_q=resolved_max_q,
            max_seqlen_k=resolved_max_k,
            softmax_scale=scale,
            attention_sink_bias=sink,
        )
        return VarlenBinding(
            plan,
            runtime_binding,
            attention_sink_bias
            if self.sink_storage is not None and attention_sink_bias is not None
            else None,
            self.sink_storage if attention_sink_bias is not None else None,
            block_indices,
            block_offsets,
            return_lse=return_lse,
        )

    def run(self, binding):
        if binding.sink_source is not None:
            binding.sink_storage.copy_(binding.sink_source)
        active = binding.binding
        if active.plan is not self.plan:
            raise ValueError("varlen attention binding belongs to another plan")
        q, k, v = active.q, active.k, active.v
        out, lse = active.output, active.lse
        cu_q, cu_k = active.cu_seqlens_q, active.cu_seqlens_k
        num_batch = int(cu_q.shape[0]) - 1
        live_q, q_heads, q_dim = q.shape
        kv_heads = k.shape[1]
        v_dim = v.shape[2]
        if num_batch <= 0 or live_q <= 0 or active.max_seqlen_q <= 0:
            return out, lse
        if self.plan.block_sparse:
            sub_per_tile_m = triton.cdiv(self.plan.tile_m, self.plan.sub_m)
            grid_m = triton.cdiv(active.max_seqlen_q, self.plan.tile_m) * sub_per_tile_m
            block_indices = binding.block_indices
            block_offsets = binding.block_offsets
        else:
            grid_m = triton.cdiv(active.max_seqlen_q, self.plan.sub_m)
            block_indices = cu_q
            block_offsets = cu_q
        sink_ptr = (
            active.attention_sink_bias
            if active.attention_sink_bias is not None
            else lse
        )
        eager_bf16 = self.plan.math_mode == "eager_bf16"
        with torch.cuda.device(self.plan.device):
            self.plan.compiled[0][(grid_m, q_heads, num_batch)](
                q,
                k,
                v,
                out,
                lse,
                cu_q,
                cu_k,
                sink_ptr,
                block_indices,
                block_offsets,
                0,
                int(q.stride(0)),
                int(q.stride(1)),
                0,
                int(k.stride(0)),
                int(k.stride(1)),
                0,
                int(v.stride(0)),
                int(v.stride(1)),
                0,
                int(out.stride(0)),
                int(out.stride(1)),
                0,
                int(lse.stride(0)),
                0,
                0,
                float(active.softmax_scale),
                int(self.plan.window_size_left),
                int(self.plan.window_size_right),
                int(q_dim),
                int(v_dim),
                int(self.plan.block_d_qk),
                int(self.plan.block_d_v),
                int(self.plan.sub_m),
                int(self.plan.sub_n),
                int(q_heads // kv_heads),
                True,
                bool(self.plan.causal and not self.plan.block_sparse),
                bool(self.plan.window_size_left >= 0 and not self.plan.block_sparse),
                bool(self.plan.window_size_right >= 0 and not self.plan.block_sparse),
                bool(self.plan.has_attention_sink_bias),
                bool(self.plan.block_sparse),
                bool(self.plan.per_segment_tiles),
                int(self.plan.tile_m) if self.plan.block_sparse else int(self.plan.sub_m),
                int(self.plan.tile_n) if self.plan.block_sparse else int(self.plan.sub_n),
                bool(eager_bf16),
            )
        return out, lse


def make_sm89_batched_plan(query, invocation, *, override, device):
    from ._preparation import _batched_memory, _sink_storage

    def materialize(selection, dev):
        values = dict(invocation)
        dtype = getattr(torch, values["dtype"])
        sub_m, sub_n, block_d_qk, block_d_v, _, _ = _resolve_sm89_tile(
            q_head_dim=query.q_head_dim,
            v_head_dim=query.v_head_dim,
            block_sparse=False,
            tile_m=selection.config.tile_m,
            tile_n=selection.config.tile_n,
            eager_bf16=False,
        )
        compiled = compile_sm89_batched_attention(
            TUNING.encode_query(replace(query, autotune_effort="default")),
            invocation.to_dict(),
            selection.config.to_dict(),
            dev.ordinal,
        )
        concrete = _Sm89BatchedPlan(
            q_shape=tuple(values["q_shape"]),
            k_shape=tuple(values["k_shape"]),
            v_shape=tuple(values["v_shape"]),
            device=torch.device("cuda", dev.ordinal),
            dtype=dtype,
            causal=bool(values["causal"]),
            window_size_left=int(values["window_size_left"]),
            window_size_right=int(values["window_size_right"]),
            has_attention_sink_bias=bool(values["has_attention_sink_bias"]),
            tile_m=selection.config.tile_m,
            tile_n=selection.config.tile_n,
            sub_m=sub_m,
            sub_n=sub_n,
            block_d_qk=block_d_qk,
            block_d_v=block_d_v,
            compiled=compiled,
        )
        attach_programs(concrete, *compiled)
        load_programs(concrete)
        mem = _batched_memory(invocation, dev)
        return _Sm89BatchedState(
            plan=concrete,
            scratch_plan=_Sm89ScratchPlan(concrete, mem.scratch),
            sink_storage=_sink_storage(invocation, dev),
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, dev: (
            CompileJob.create(
                "b12x.attention.varlen._sm89_triton:compile_sm89_batched_attention",
                TUNING.encode_query(replace(query, autotune_effort="default")),
                invocation.to_dict(),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, dev: _batched_memory(invocation, dev),
        _materialize=materialize,
        _device=device,
    )


def make_sm89_varlen_plan(query, invocation, *, override, device):
    from ._preparation import _sink_storage, _varlen_memory

    def materialize(selection, dev):
        values = dict(invocation)
        dtype = getattr(torch, values["dtype"])
        block_sparse = bool(values.get("block_sparse", False))
        eager_bf16 = query.math_mode == "eager_bf16"
        sub_m, sub_n, block_d_qk, block_d_v, _, _ = _resolve_sm89_tile(
            q_head_dim=query.q_head_dim,
            v_head_dim=query.v_head_dim,
            block_sparse=block_sparse,
            tile_m=selection.config.tile_m,
            tile_n=selection.config.tile_n,
            eager_bf16=eager_bf16,
        )
        compiled = compile_sm89_varlen_attention(
            TUNING.encode_query(replace(query, autotune_effort="default")),
            invocation.to_dict(),
            selection.config.to_dict(),
            dev.ordinal,
        )
        concrete = _Sm89VarlenPlan(
            q_shape=tuple(values["q_shape"]),
            k_shape=tuple(values["k_shape"]),
            v_shape=tuple(values["v_shape"]),
            q_stride=tuple(values["q_stride"]),
            k_stride=tuple(values["k_stride"]),
            v_stride=tuple(values["v_stride"]),
            cu_seqlens_q_shape=tuple(values["cu_seqlens_q_shape"]),
            cu_seqlens_k_shape=tuple(values["cu_seqlens_k_shape"]),
            device=torch.device("cuda", dev.ordinal),
            dtype=dtype,
            causal=bool(values["causal"]),
            window_size_left=int(values["window_size_left"]),
            window_size_right=int(values["window_size_right"]),
            has_attention_sink_bias=bool(values["has_attention_sink_bias"]),
            max_seqlen_q=int(values["max_seqlen_q"]),
            max_seqlen_k=int(values["max_seqlen_k"]),
            block_sparse=block_sparse,
            per_segment_tiles=bool(values.get("per_segment_tiles", False)),
            num_q_tiles=int(values["num_q_tiles"]),
            total_blocks_cap=int(values["total_blocks_cap"]),
            math_mode=query.math_mode,
            tile_m=selection.config.tile_m,
            tile_n=selection.config.tile_n,
            sub_m=sub_m,
            sub_n=sub_n,
            block_d_qk=block_d_qk,
            block_d_v=block_d_v,
            compiled=compiled,
        )
        attach_programs(concrete, *compiled)
        load_programs(concrete)
        mem = _varlen_memory(invocation, dev)
        return _Sm89VarlenState(
            plan=concrete,
            scratch_plan=_Sm89ScratchPlan(concrete, mem.scratch),
            sink_storage=None if eager_bf16 else _sink_storage(invocation, dev),
        )

    return Plan(
        contract=TUNING,
        query=query,
        invocation=invocation,
        override=override,
        _compile_jobs=lambda config, dev: (
            CompileJob.create(
                "b12x.attention.varlen._sm89_triton:compile_sm89_varlen_attention",
                TUNING.encode_query(replace(query, autotune_effort="default")),
                invocation.to_dict(),
                config.to_dict(),
                CompileJob.DEVICE_ORDINAL,
            ),
        ),
        _memory_requirements=lambda config, dev: _varlen_memory(invocation, dev),
        _materialize=materialize,
        _device=device,
    )


__all__ = [
    "compile_sm89_batched_attention",
    "compile_sm89_varlen_attention",
    "make_sm89_batched_plan",
    "make_sm89_varlen_plan",
]
