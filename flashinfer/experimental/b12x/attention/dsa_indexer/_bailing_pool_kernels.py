# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bailing CSA C4 weighted pooling, post-pool LayerNorm + MRoPE, tail updates,
and FP8 index-query rotation/quantization for Ling-3.3-flash."""

import triton
import triton.language as tl


@triton.jit
def _bailing_mrope_cos_sin_32(
    inv_freq_ptr,
    pos_t,
    pos_h,
    pos_w,
    attention_scaling,
    HW_SECTION: tl.constexpr,
):
    """Compute 32 interleaved Bailing MRoPE (cos, sin) pairs cast to BF16->FP32."""
    p = tl.arange(0, 32)
    is_hw = p < HW_SECTION
    is_h = is_hw & ((p & 1) == 0)
    pos_p = tl.where(is_hw, tl.where(is_h, pos_h, pos_w), pos_t)
    freq = tl.load(inv_freq_ptr + p).to(tl.float32)
    angle = pos_p * freq
    c = (tl.cos(angle) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    s = (tl.sin(angle) * attention_scaling).to(tl.bfloat16).to(tl.float32)
    return c, s


@triton.jit
def _bailing_rotate_bf16_64(x_rot_bf16, c_f32, s_f32):
    """Rotate 64-element BF16 vector in interleaved pairs matching HF BF16 arithmetic."""
    x_even, x_odd = tl.split(tl.reshape(x_rot_bf16, (32, 2)))
    xe = x_even.to(tl.float32)
    xo = x_odd.to(tl.float32)
    t_ec = (xe * c_f32).to(tl.bfloat16).to(tl.float32)
    t_os = (xo * s_f32).to(tl.bfloat16).to(tl.float32)
    t_oc = (xo * c_f32).to(tl.bfloat16).to(tl.float32)
    t_es = (xe * s_f32).to(tl.bfloat16).to(tl.float32)
    o_even = (t_ec - t_os).to(tl.bfloat16).to(tl.float32)
    o_odd = (t_oc + t_es).to(tl.bfloat16).to(tl.float32)
    return tl.reshape(tl.join(o_even, o_odd), (64,))


@triton.jit
def _bailing_quant_queries_kernel(
    q_ptr,
    positions_3d_ptr,
    inv_freq_ptr,
    q_out_ptr,
    scale_out_ptr,
    weights_ptr,
    q_stride_t,
    q_stride_h,
    pos3d_stride_0,
    pos3d_stride_1,
    num_tokens,
    num_heads,
    attention_scaling,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HW_SECTION: tl.constexpr,
    BLOCK_H: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr = False,
):
    """Rotate Q [T, H, 128] dims 0..63 via Bailing MRoPE, quantize to FP8 E4M3
    (HADAMARD=False), and fold q_scale into weights [T, H] with WEIGHT_NORM=1.0."""
    tok = tl.program_id(0).to(tl.int64)
    head_block = tl.program_id(1)
    if tok >= num_tokens:
        return

    pos_t = tl.load(positions_3d_ptr + tok * pos3d_stride_1).to(tl.float32)
    pos_h = tl.load(positions_3d_ptr + pos3d_stride_0 + tok * pos3d_stride_1).to(
        tl.float32
    )
    pos_w = tl.load(positions_3d_ptr + 2 * pos3d_stride_0 + tok * pos3d_stride_1).to(
        tl.float32
    )
    c, s = _bailing_mrope_cos_sin_32(
        inv_freq_ptr, pos_t, pos_h, pos_w, attention_scaling, HW_SECTION
    )

    d64 = tl.arange(0, 64)
    base_h = head_block * BLOCK_H
    for h_off in tl.static_range(0, BLOCK_H):
        h = base_h + h_off
        if h < num_heads:
            src_base = q_ptr + tok * q_stride_t + h.to(tl.int64) * q_stride_h
            q_rot_bf16 = tl.load(src_base + d64).to(tl.bfloat16)
            q_nope_f32 = tl.load(src_base + 64 + d64).to(tl.bfloat16).to(tl.float32)
            q_rot_f32 = _bailing_rotate_bf16_64(q_rot_bf16, c, s)

            absmax_rot = tl.max(tl.abs(q_rot_f32), axis=0)
            absmax_nope = tl.max(tl.abs(q_nope_f32), axis=0)
            absmax = tl.maximum(tl.maximum(absmax_rot, absmax_nope), 1e-4)

            if POWER_OF_TWO_SCALE:
                scale = tl.exp2(tl.ceil(tl.log2(absmax / FP8_MAX)))
                q_rot_fp8 = tl.minimum(tl.maximum(q_rot_f32 / scale, -FP8_MAX), FP8_MAX)
                q_nope_fp8 = tl.minimum(
                    tl.maximum(q_nope_f32 / scale, -FP8_MAX), FP8_MAX
                )
            else:
                scale = tl.div_rn(absmax, FP8_MAX)
                inv_scale = tl.div_rn(1.0, scale)
                q_rot_fp8 = tl.minimum(
                    tl.maximum(q_rot_f32 * inv_scale, -FP8_MAX), FP8_MAX
                )
                q_nope_fp8 = tl.minimum(
                    tl.maximum(q_nope_f32 * inv_scale, -FP8_MAX), FP8_MAX
                )

            flat_h = tok * num_heads + h.to(tl.int64)
            dst_base = q_out_ptr + flat_h * HEAD_DIM
            tl.store(dst_base + d64, q_rot_fp8)
            tl.store(dst_base + 64 + d64, q_nope_fp8)
            tl.store(scale_out_ptr + flat_h, scale)

            # BailingCSAIndexer uses raw weights_proj(x) with NO 1/sqrt(d) or 1/64
            # divisor; folding q_scale matches dsa_indexer's FP8 scoring contract.
            w = tl.load(weights_ptr + flat_h).to(tl.float32)
            tl.store(weights_ptr + flat_h, w * scale)


@triton.jit
def _write_bailing_pool(
    cache_fp8,
    cache_fp32,
    cache_location,
    pooled_f32,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    pos0_t,
    pos0_h,
    pos0_w,
    k_norm_eps,
    attention_scaling,
    dim,
    write_mask,
    page_stride_bytes,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HW_SECTION: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr = False,
):
    """Apply BF16 round -> LayerNorm(128, eps) -> interleaved Bailing MRoPE on
    dims 0..63 -> FP8 E4M3 quantization (HADAMARD=False) -> planar cache write."""
    # 1. Exact HF boundary: pooled.to(raw.dtype) before LayerNorm.
    x = pooled_f32.to(tl.bfloat16).to(tl.float32)

    # 2. Post-pool LayerNorm(128, eps=1e-6) in FP32, output cast to BF16.
    mean = tl.sum(x, axis=0) * (1.0 / HEAD_DIM)
    centered = x - mean
    var = tl.sum(centered * centered, axis=0) * (1.0 / HEAD_DIM)
    rstd = tl.rsqrt(var + k_norm_eps)
    ln_w = tl.load(k_norm_weight + dim).to(tl.float32)
    ln_b = tl.load(k_norm_bias + dim).to(tl.float32)
    normed = (centered * rstd * ln_w + ln_b).to(tl.bfloat16)

    # 3. Interleaved Bailing MRoPE on leading rotary dims 0..63 using block slot 0's 3D pos.
    rot_bf16, nope_bf16 = tl.split(tl.trans(tl.reshape(normed, (2, 64)), 1, 0))
    c, s = _bailing_mrope_cos_sin_32(
        inv_freq,
        pos0_t.to(tl.float32),
        pos0_h.to(tl.float32),
        pos0_w.to(tl.float32),
        attention_scaling,
        HW_SECTION,
    )
    rot_out_f32 = _bailing_rotate_bf16_64(rot_bf16, c, s)
    nope_f32 = nope_bf16.to(tl.float32)
    full_k = tl.reshape(tl.trans(tl.join(rot_out_f32, nope_f32), 1, 0), (HEAD_DIM,))

    # 4. FP8 E4M3 quantization (HADAMARD=False) + planar [pages, 64, 132] write.
    absmax = tl.maximum(tl.max(tl.abs(full_k), axis=0), 1e-4)
    if POWER_OF_TWO_SCALE:
        scale = tl.exp2(tl.ceil(tl.log2(absmax / FP8_MAX)))
        quantized = tl.minimum(tl.maximum(full_k / scale, -FP8_MAX), FP8_MAX)
    else:
        scale = tl.div_rn(absmax, FP8_MAX)
        inv_scale = tl.div_rn(1.0, scale)
        quantized = tl.minimum(tl.maximum(full_k * inv_scale, -FP8_MAX), FP8_MAX)

    location = cache_location.to(tl.int64)
    page = location // PAGE_SIZE
    offset = location - page * PAGE_SIZE
    page_bytes = page * page_stride_bytes.to(tl.int64)
    k_offsets = page_bytes + offset * HEAD_DIM + dim.to(tl.int64)
    scale_byte_offset = page_bytes + PAGE_SIZE * HEAD_DIM + offset * 4
    tl.store(cache_fp8 + k_offsets, quantized, mask=write_mask)
    tl.store(cache_fp32 + scale_byte_offset // 4, scale, mask=write_mask)


@triton.jit
def _bailing_decode_update_kernel(
    cache_fp8,
    cache_fp32,
    tail,
    tail_positions,
    state_slots,
    query_start_loc,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slot_mapping,
    positions,
    positions_3d,
    k_norm_eps,
    attention_scaling,
    page_stride_bytes,
    model_block_size,
    parent_stride_pages,
    tail_stride_0,
    tail_stride_1,
    tail_stride_2,
    tail_pos_stride_0,
    tail_pos_stride_1,
    key_stride_0,
    gate_stride_0,
    ape_stride_0,
    pos3d_stride_0,
    pos3d_stride_1,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_CAPACITY: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HW_SECTION: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
    PACKED_MAIN_SLOTS: tl.constexpr,
):
    request = tl.program_id(0)
    state_slot = tl.load(state_slots + request).to(tl.int64)
    start = tl.load(query_start_loc + request)
    end = tl.load(query_start_loc + request + 1)
    dim = tl.arange(0, HEAD_DIM)
    valid_req = state_slot >= 0

    for row in tl.range(start, end):
        row64 = row.to(tl.int64)
        position = tl.load(positions + row64, mask=valid_req, other=0).to(tl.int64)
        valid_tok = valid_req & (position >= 0)
        physical_slot = position % TAIL_CAPACITY

        current_key = tl.load(
            key + row64 * key_stride_0 + dim, mask=valid_tok, other=0.0
        ).to(tl.float32)
        current_gate = tl.load(
            gate + row64 * gate_stride_0 + dim, mask=valid_tok, other=0.0
        ).to(tl.float32)
        cur_pos_t = tl.load(
            positions_3d + row64 * pos3d_stride_1, mask=valid_tok, other=0
        ).to(tl.int64)
        cur_pos_h = tl.load(
            positions_3d + pos3d_stride_0 + row64 * pos3d_stride_1,
            mask=valid_tok,
            other=0,
        ).to(tl.int64)
        cur_pos_w = tl.load(
            positions_3d + 2 * pos3d_stride_0 + row64 * pos3d_stride_1,
            mask=valid_tok,
            other=0,
        ).to(tl.int64)

        cache_location = tl.load(slot_mapping + row64, mask=valid_tok, other=-1).to(
            tl.int64
        )
        write_pool = valid_tok & (cache_location >= 0) & (position >= POOL_SIZE - 1)
        if PACKED_MAIN_SLOTS:
            write_pool &= position % POOL_SIZE == POOL_SIZE - 1
            parent_page = cache_location // model_block_size
            model_page_offset = cache_location - parent_page * model_block_size
            pool_offset = model_page_offset // POOL_SIZE
            child_page = pool_offset // PAGE_SIZE
            child_offset = pool_offset - child_page * PAGE_SIZE
            cache_location = (
                parent_page * parent_stride_pages + child_page
            ) * PAGE_SIZE + child_offset

        maximum = tl.full((HEAD_DIM,), -float("inf"), tl.float32)
        for slot in tl.static_range(0, POOL_SIZE):
            score = current_gate
            if slot != POOL_SIZE - 1:
                ring_slot = (position - POOL_SIZE + 1 + slot) % TAIL_CAPACITY
                tail_offset = (
                    state_slot * tail_stride_0
                    + tail_stride_1
                    + ring_slot * tail_stride_2
                    + dim
                )
                score = tl.load(tail + tail_offset, mask=write_pool, other=0.0).to(
                    tl.float32
                )
            score += tl.load(
                ape + slot * ape_stride_0 + dim, mask=write_pool, other=0.0
            ).to(tl.float32)
            maximum = tl.maximum(maximum, score)

        numerator = tl.zeros((HEAD_DIM,), tl.float32)
        denominator = tl.zeros((HEAD_DIM,), tl.float32)
        for slot in tl.static_range(0, POOL_SIZE):
            value = current_key
            score = current_gate
            if slot != POOL_SIZE - 1:
                ring_slot = (position - POOL_SIZE + 1 + slot) % TAIL_CAPACITY
                base = state_slot * tail_stride_0 + ring_slot * tail_stride_2 + dim
                value = tl.load(tail + base, mask=write_pool, other=0.0).to(tl.float32)
                score = tl.load(
                    tail + base + tail_stride_1, mask=write_pool, other=0.0
                ).to(tl.float32)
            score += tl.load(
                ape + slot * ape_stride_0 + dim, mask=write_pool, other=0.0
            ).to(tl.float32)
            weight = tl.exp(score - maximum)
            numerator += value * weight
            denominator += weight

        pooled = numerator / tl.maximum(denominator, 1e-20)

        slot0_ring = (position - POOL_SIZE + 1) % TAIL_CAPACITY
        pos0_base = state_slot * tail_pos_stride_0 + slot0_ring
        pos0_t = tl.load(tail_positions + pos0_base, mask=write_pool, other=0).to(
            tl.int64
        )
        pos0_h = tl.load(
            tail_positions + pos0_base + tail_pos_stride_1, mask=write_pool, other=0
        ).to(tl.int64)
        pos0_w = tl.load(
            tail_positions + pos0_base + 2 * tail_pos_stride_1, mask=write_pool, other=0
        ).to(tl.int64)

        _write_bailing_pool(
            cache_fp8,
            cache_fp32,
            cache_location,
            pooled,
            k_norm_weight,
            k_norm_bias,
            inv_freq,
            pos0_t,
            pos0_h,
            pos0_w,
            k_norm_eps,
            attention_scaling,
            dim,
            write_pool,
            page_stride_bytes,
            PAGE_SIZE,
            HEAD_DIM,
            FP8_MAX,
            HW_SECTION,
            POWER_OF_TWO_SCALE,
        )

        # Store current token's raw key, gate, and 3D position into ring tail.
        tail_base = state_slot * tail_stride_0 + physical_slot * tail_stride_2
        tl.store(tail + tail_base + dim, current_key, mask=valid_tok)
        tl.store(tail + tail_base + tail_stride_1 + dim, current_gate, mask=valid_tok)
        tp_base = state_slot * tail_pos_stride_0 + physical_slot
        tl.store(tail_positions + tp_base, cur_pos_t, mask=valid_tok)
        tl.store(tail_positions + tp_base + tail_pos_stride_1, cur_pos_h, mask=valid_tok)
        tl.store(
            tail_positions + tp_base + 2 * tail_pos_stride_1, cur_pos_w, mask=valid_tok
        )


@triton.jit
def _bailing_prefill_pool_kernel(
    cache_fp8,
    cache_fp32,
    tail,
    tail_positions,
    state_slots,
    query_start_loc,
    key,
    gate,
    ape,
    k_norm_weight,
    k_norm_bias,
    inv_freq,
    slot_mapping,
    positions,
    positions_3d,
    request_offset,
    k_norm_eps,
    attention_scaling,
    page_stride_bytes,
    model_block_size,
    parent_stride_pages,
    tail_stride_0,
    tail_stride_1,
    tail_stride_2,
    tail_pos_stride_0,
    tail_pos_stride_1,
    key_stride_0,
    gate_stride_0,
    ape_stride_0,
    pos3d_stride_0,
    pos3d_stride_1,
    PAGE_SIZE: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    POOL_SIZE: tl.constexpr,
    TAIL_CAPACITY: tl.constexpr,
    FP8_MAX: tl.constexpr,
    HW_SECTION: tl.constexpr,
    POWER_OF_TWO_SCALE: tl.constexpr,
):
    request = request_offset + tl.program_id(0)
    pool_ordinal = tl.program_id(1)
    state_slot = tl.load(state_slots + request).to(tl.int64)
    start = tl.load(query_start_loc + request).to(tl.int64)
    end = tl.load(query_start_loc + request + 1).to(tl.int64)
    has_rows = end > start
    first_position = tl.load(positions + start, mask=has_rows, other=0).to(tl.int64)
    first_physical_slot = first_position % POOL_SIZE
    first_completion = start + (POOL_SIZE - 1 - first_physical_slot)
    completion_row = first_completion + pool_ordinal * POOL_SIZE
    write_pool = has_rows & (completion_row < end) & (state_slot >= 0)
    completion_position = tl.load(
        positions + completion_row, mask=write_pool, other=-1
    ).to(tl.int64)
    write_pool &= (completion_position >= POOL_SIZE - 1) & (
        completion_position % POOL_SIZE == POOL_SIZE - 1
    )
    main_cache_location = tl.load(
        slot_mapping + completion_row, mask=write_pool, other=-1
    ).to(tl.int64)
    write_pool &= main_cache_location >= 0

    parent_page = main_cache_location // model_block_size
    model_page_offset = main_cache_location - parent_page * model_block_size
    pool_offset = model_page_offset // POOL_SIZE
    child_page = pool_offset // PAGE_SIZE
    child_offset = pool_offset - child_page * PAGE_SIZE
    cache_location = (
        parent_page * parent_stride_pages + child_page
    ) * PAGE_SIZE + child_offset

    dim = tl.arange(0, HEAD_DIM)
    maximum = tl.full((HEAD_DIM,), -float("inf"), tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        source_row = completion_row - (POOL_SIZE - 1 - slot)
        from_current_chunk = source_row >= start
        tail_slot = (completion_position - POOL_SIZE + 1 + slot) % TAIL_CAPACITY
        tail_offset = (
            state_slot * tail_stride_0 + tail_stride_1 + tail_slot * tail_stride_2 + dim
        )
        current_score = tl.load(
            gate + source_row * gate_stride_0 + dim,
            mask=write_pool & from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        previous_score = tl.load(
            tail + tail_offset,
            mask=write_pool & ~from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        score = tl.where(from_current_chunk, current_score, previous_score)
        score += tl.load(
            ape + slot * ape_stride_0 + dim, mask=write_pool, other=0.0
        ).to(tl.float32)
        maximum = tl.maximum(maximum, score)

    numerator = tl.zeros((HEAD_DIM,), tl.float32)
    denominator = tl.zeros((HEAD_DIM,), tl.float32)
    for slot in tl.static_range(0, POOL_SIZE):
        source_row = completion_row - (POOL_SIZE - 1 - slot)
        from_current_chunk = source_row >= start
        tail_slot = (completion_position - POOL_SIZE + 1 + slot) % TAIL_CAPACITY
        tail_offset = state_slot * tail_stride_0 + tail_slot * tail_stride_2 + dim
        current_value = tl.load(
            key + source_row * key_stride_0 + dim,
            mask=write_pool & from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        previous_value = tl.load(
            tail + tail_offset,
            mask=write_pool & ~from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        value = tl.where(from_current_chunk, current_value, previous_value)
        current_score = tl.load(
            gate + source_row * gate_stride_0 + dim,
            mask=write_pool & from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        previous_score = tl.load(
            tail + tail_offset + tail_stride_1,
            mask=write_pool & ~from_current_chunk,
            other=0.0,
        ).to(tl.float32)
        score = tl.where(from_current_chunk, current_score, previous_score)
        score += tl.load(
            ape + slot * ape_stride_0 + dim, mask=write_pool, other=0.0
        ).to(tl.float32)
        weight = tl.exp(score - maximum)
        numerator += value * weight
        denominator += weight

    pooled = numerator / tl.maximum(denominator, 1e-20)

    # Resolve block slot 0's 3D position from current chunk or tail_positions.
    slot0_row = completion_row - (POOL_SIZE - 1)
    slot0_in_chunk = slot0_row >= start
    slot0_tail = (completion_position - (POOL_SIZE - 1)) % TAIL_CAPACITY
    tp_base = state_slot * tail_pos_stride_0 + slot0_tail
    pos0_t = tl.where(
        slot0_in_chunk,
        tl.load(
            positions_3d + slot0_row * pos3d_stride_1,
            mask=write_pool & slot0_in_chunk,
            other=0,
        ).to(tl.int64),
        tl.load(
            tail_positions + tp_base,
            mask=write_pool & ~slot0_in_chunk,
            other=0,
        ).to(tl.int64),
    )
    pos0_h = tl.where(
        slot0_in_chunk,
        tl.load(
            positions_3d + pos3d_stride_0 + slot0_row * pos3d_stride_1,
            mask=write_pool & slot0_in_chunk,
            other=0,
        ).to(tl.int64),
        tl.load(
            tail_positions + tp_base + tail_pos_stride_1,
            mask=write_pool & ~slot0_in_chunk,
            other=0,
        ).to(tl.int64),
    )
    pos0_w = tl.where(
        slot0_in_chunk,
        tl.load(
            positions_3d + 2 * pos3d_stride_0 + slot0_row * pos3d_stride_1,
            mask=write_pool & slot0_in_chunk,
            other=0,
        ).to(tl.int64),
        tl.load(
            tail_positions + tp_base + 2 * tail_pos_stride_1,
            mask=write_pool & ~slot0_in_chunk,
            other=0,
        ).to(tl.int64),
    )

    _write_bailing_pool(
        cache_fp8,
        cache_fp32,
        cache_location,
        pooled,
        k_norm_weight,
        k_norm_bias,
        inv_freq,
        pos0_t,
        pos0_h,
        pos0_w,
        k_norm_eps,
        attention_scaling,
        dim,
        write_pool,
        page_stride_bytes,
        PAGE_SIZE,
        HEAD_DIM,
        FP8_MAX,
        HW_SECTION,
        POWER_OF_TWO_SCALE,
    )


@triton.jit
def _bailing_prefill_tail_kernel(
    tail,
    tail_positions,
    state_slots,
    query_start_loc,
    key,
    gate,
    positions,
    positions_3d,
    request_offset,
    tail_stride_0,
    tail_stride_1,
    tail_stride_2,
    tail_pos_stride_0,
    tail_pos_stride_1,
    key_stride_0,
    gate_stride_0,
    pos3d_stride_0,
    pos3d_stride_1,
    HEAD_DIM: tl.constexpr,
    TAIL_CAPACITY: tl.constexpr,
):
    request = request_offset + tl.program_id(0)
    state_slot = tl.load(state_slots + request).to(tl.int64)
    start = tl.load(query_start_loc + request).to(tl.int64)
    end = tl.load(query_start_loc + request + 1).to(tl.int64)
    last_row = end - 1
    has_rows = end > start
    last_position = tl.load(positions + last_row, mask=has_rows, other=0).to(tl.int64)
    last_physical_slot = last_position % TAIL_CAPACITY
    dim = tl.arange(0, HEAD_DIM)
    valid_req = has_rows & (state_slot >= 0)

    for slot in tl.static_range(0, TAIL_CAPACITY):
        distance = (last_physical_slot - slot + TAIL_CAPACITY) % TAIL_CAPACITY
        source_row = last_row - distance
        source_in_chunk = source_row >= start
        source_position = tl.load(
            positions + source_row,
            mask=valid_req & source_in_chunk,
            other=-1,
        ).to(tl.int64)
        write_slot = (
            valid_req
            & source_in_chunk
            & (source_position >= 0)
            & (source_position % TAIL_CAPACITY == slot)
        )
        value = tl.load(
            key + source_row * key_stride_0 + dim, mask=write_slot, other=0.0
        )
        score = tl.load(
            gate + source_row * gate_stride_0 + dim, mask=write_slot, other=0.0
        )
        tail_offset = state_slot * tail_stride_0 + slot * tail_stride_2 + dim
        tl.store(tail + tail_offset, value, mask=write_slot)
        tl.store(tail + tail_offset + tail_stride_1, score, mask=write_slot)

        p_t = tl.load(
            positions_3d + source_row * pos3d_stride_1, mask=write_slot, other=0
        ).to(tl.int64)
        p_h = tl.load(
            positions_3d + pos3d_stride_0 + source_row * pos3d_stride_1,
            mask=write_slot,
            other=0,
        ).to(tl.int64)
        p_w = tl.load(
            positions_3d + 2 * pos3d_stride_0 + source_row * pos3d_stride_1,
            mask=write_slot,
            other=0,
        ).to(tl.int64)
        tp_base = state_slot * tail_pos_stride_0 + slot
        tl.store(tail_positions + tp_base, p_t, mask=write_slot)
        tl.store(tail_positions + tp_base + tail_pos_stride_1, p_h, mask=write_slot)
        tl.store(
            tail_positions + tp_base + 2 * tail_pos_stride_1, p_w, mask=write_slot
        )
