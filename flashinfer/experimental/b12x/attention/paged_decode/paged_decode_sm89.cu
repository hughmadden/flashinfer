// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Split-KV Paged GQA Decode & Verify
// Compiled to pure ELF64 cubin (`nvcc -O3 --use_fast_math --cubin -arch=sm_89`)
// Loaded via cuModuleLoadData + cuLaunchKernel so heliopause captures & strips
// the cubin natively for CUDA_DISABLE_JIT=1 Flare runtime!
//
// Full b12x.attention.paged_decode contract support:
//   - BF16 and FP8 E4M3FN paged K/V caches (arbitrary outer strides, unit inner)
//   - Any head_dim_qk, head_dim_vo <= 256 (fast D<=128 specialization + D<=256)
//   - Arbitrary GQA group_size, page_size, max_q_per_req (decode & verify)
//   - Causal & non-causal, sliding window (window_left >= 0) & global (-1)
//   - FP8 descale layouts: tensor (0), request (1), head (2)
//   - Attention sinks: none (0), head (1), row (2) (exact +inf/-inf handling)
//   - Optional relative_attention_bias[T, Hq, extent] (BF16)
//   - Optional private tail_k_cache / tail_v_cache (tail_pages_per_request > 0)
//   - Split-KV (num_splits >= 1) + Merge kernel (100% CUDA-graph safe!)
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <math.h>

static constexpr float LOG2E = 1.4426950408889634074f;
static constexpr float NEG_INF = -3.402823466e+38f;
static constexpr int TILE_KV = 16;

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t x) {
    __half_raw h = __nv_cvt_fp8_to_halfraw(x, __NV_E4M3);
    return __half2float(__half(h));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, d);
    }
    return v;
}

__device__ __forceinline__ float apply_sink_scale(float lse, float sink) {
    if (isinf(sink)) {
        return (sink > 0.0f) ? 0.0f : 1.0f;
    }
    // sigmoid(lse - sink) = 1 / (1 + exp(sink - lse))
    float diff = sink - lse;
    if (diff > 80.0f) return 0.0f;
    if (diff < -80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(diff));
}

// Generic template:
//   KV_FP8:  0 = BF16, 1 = FP8 E4M3FN
//   D_MAX:   128 (4 elems/lane) or 256 (8 elems/lane)
// Grid:  (max_batch, num_kv_heads * q_row_blocks, num_splits)
// Block: 256 threads (8 warps = 8 packed (q_tok, q_head) rows per CTA)
template <bool KV_FP8, int D_MAX>
__device__ __forceinline__ void paged_decode_sm89_impl(
    const uint16_t* __restrict__ q,               // [T, Hq, Dqk] BF16
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,             // [pages, page_size, Hkv, Dqk]
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,             // [pages, page_size, Hkv, Dvo]
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,       // [B, max_pages]
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, Dvo] BF16
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ o_part,                   // [T, Hq, S, Dvo] FP32
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* __restrict__ lse_part,                 // [T, Hq, S] FP32
    int64_t lp_s0, int64_t lp_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    const float* __restrict__ k_descale,          // [1] or [B] or [B, Hkv]
    int64_t kd_s0,
    const float* __restrict__ v_descale,          // [1] or [B] or [B, Hkv]
    int64_t vd_s0,
    const uint16_t* __restrict__ rel_bias,        // [T, Hq, extent] or nullptr
    int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* __restrict__ tail_k_cache,        // [B*P, page_size, Hkv, Dqk] or nullptr
    int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* __restrict__ tail_v_cache,        // [B*P, page_size, Hkv, Dvo] or nullptr
    int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim_qk,
    int32_t head_dim_vo,
    int32_t page_size,
    int32_t window_left,
    int32_t causal,
    int32_t split_kv,
    int32_t sink_mode,       // 0=none, 1=head[Hq], 2=row[T,Hq]
    int32_t descale_mode,    // 0=tensor[1], 1=request[B], 2=head[B,Hkv]
    int32_t tail_pages,
    int32_t q_row_blocks,
    float softmax_scale
) {
    constexpr int EPL = D_MAX / 32; // 4 for D_MAX=128, 8 for D_MAX=256
    const int req_idx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int kv_head = by / q_row_blocks;
    const int q_blk = by - kv_head * q_row_blocks;
    const int split_idx = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = cache_seqlens[req_idx];
    const int q_start = cu_seqlens_q[req_idx];
    const int q_end = cu_seqlens_q[req_idx + 1];
    const int qo_len = q_end - q_start;
    if (seq_len <= 0 || qo_len <= 0) return;

    const int group_size = num_q_heads / num_kv_heads;
    const int packed_rows = qo_len * group_size;
    const int packed_row = q_blk * 8 + warp;
    const bool row_valid = (packed_row < packed_rows);

    const int q_local = row_valid ? (packed_row / group_size) : 0;
    const int q_head  = row_valid ? (kv_head * group_size + (packed_row - q_local * group_size)) : 0;
    const int q_tok   = q_start + q_local;

    const int context_len = seq_len - qo_len;
    const int q_pos = context_len + q_local;
    const int row_hi = causal ? q_pos : (seq_len - 1);
    const int row_win_lo = (window_left >= 0) ? max(0, q_pos - window_left) : 0;

    // Global key tile range across all packed rows of this request
    const int req_first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
    const int num_tiles = (seq_len - req_first_key + TILE_KV - 1) / TILE_KV;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
        my_tile_lo = split_idx * tiles_per_split;
        my_tile_hi = min(num_tiles, my_tile_lo + tiles_per_split);
    }

    if (my_tile_lo >= my_tile_hi) {
        if (split_kv && row_valid && lane == 0) {
            lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
        }
        return;
    }

    // Descale factors for FP8 KV
    float k_sc = 1.0f, v_sc = 1.0f;
    if constexpr (KV_FP8) {
        if (descale_mode == 0) {
            k_sc = k_descale[0];
            v_sc = v_descale[0];
        } else if (descale_mode == 1) {
            k_sc = k_descale[req_idx];
            v_sc = v_descale[req_idx];
        } else {
            k_sc = k_descale[static_cast<int64_t>(req_idx) * kd_s0 + kv_head];
            v_sc = v_descale[static_cast<int64_t>(req_idx) * vd_s0 + kv_head];
        }
    }
    const float qk_scale = softmax_scale * k_sc;

    // Load query vector into warp registers ONCE
    float q_reg[EPL];
    float o_reg[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; ++i) {
        int d = lane + i * 32;
        if (row_valid && d < head_dim_qk) {
            q_reg[i] = bf16_to_f32(__ldg(&q[static_cast<int64_t>(q_tok) * q_s0 + static_cast<int64_t>(q_head) * q_s1 + d]));
        } else {
            q_reg[i] = 0.0f;
        }
        o_reg[i] = 0.0f;
    }

    __shared__ float sm_k[TILE_KV * D_MAX];
    __shared__ float sm_v[TILE_KV * D_MAX];

    const int tail_first_page = (tail_pages > 0) ? (context_len / page_size) : 0x7FFFFFFF;
    const uint16_t* k_bf16 = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* v_bf16 = reinterpret_cast<const uint16_t*>(v_cache);
    const uint8_t*  k_fp8  = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t*  v_fp8  = reinterpret_cast<const uint8_t*>(v_cache);
    const uint16_t* tk_bf16 = reinterpret_cast<const uint16_t*>(tail_k_cache);
    const uint16_t* tv_bf16 = reinterpret_cast<const uint16_t*>(tail_v_cache);
    const uint8_t*  tk_fp8  = reinterpret_cast<const uint8_t*>(tail_k_cache);
    const uint8_t*  tv_fp8  = reinterpret_cast<const uint8_t*>(tail_v_cache);

    float m_val = NEG_INF;
    float l_val = 0.0f;

    const int total_k_elems = TILE_KV * D_MAX;
    const int elems_per_tid = total_k_elems / 256; // 8 for D_MAX=128, 16 for D_MAX=256

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = req_first_key + tile * TILE_KV;
        const int tile_len = min(TILE_KV, seq_len - tile_key_base);

        // Cooperative load of TILE_KV x D_MAX K and V into SMEM
        #pragma unroll
        for (int it = 0; it < elems_per_tid; ++it) {
            int idx = it * 256 + tid;
            int tk = idx / D_MAX;
            int d  = idx - tk * D_MAX;
            float kv = 0.0f, vv = 0.0f;
            if (tk < tile_len) {
                int key_pos = tile_key_base + tk;
                int log_page = key_pos / page_size;
                int page_off = key_pos - log_page * page_size;
                bool use_tail = (tail_pages > 0) && (log_page >= tail_first_page);
                if (use_tail) {
                    int64_t tp = static_cast<int64_t>(req_idx) * tail_pages + (log_page - tail_first_page);
                    if (d < head_dim_qk) {
                        int64_t off = tp * tk_s0 + static_cast<int64_t>(page_off) * tk_s1 + static_cast<int64_t>(kv_head) * tk_s2 + d;
                        kv = KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tk_fp8[off])) : bf16_to_f32(__ldg(&tk_bf16[off]));
                    }
                    if (d < head_dim_vo) {
                        int64_t off = tp * tv_s0 + static_cast<int64_t>(page_off) * tv_s1 + static_cast<int64_t>(kv_head) * tv_s2 + d;
                        vv = KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tv_fp8[off])) : bf16_to_f32(__ldg(&tv_bf16[off]));
                    }
                } else {
                    int64_t phys_page = static_cast<int64_t>(__ldg(&page_table[static_cast<int64_t>(req_idx) * pt_s0 + log_page]));
                    if (d < head_dim_qk) {
                        int64_t off = phys_page * k_s0 + static_cast<int64_t>(page_off) * k_s1 + static_cast<int64_t>(kv_head) * k_s2 + d;
                        kv = KV_FP8 ? fp8_e4m3_to_f32(__ldg(&k_fp8[off])) : bf16_to_f32(__ldg(&k_bf16[off]));
                    }
                    if (d < head_dim_vo) {
                        int64_t off = phys_page * v_s0 + static_cast<int64_t>(page_off) * v_s1 + static_cast<int64_t>(kv_head) * v_s2 + d;
                        vv = KV_FP8 ? fp8_e4m3_to_f32(__ldg(&v_fp8[off])) : bf16_to_f32(__ldg(&v_bf16[off]));
                    }
                }
            }
            sm_k[idx] = kv;
            sm_v[idx] = vv;
        }
        __syncthreads();

        if (row_valid) {
            for (int tk = 0; tk < tile_len; ++tk) {
                int key_pos = tile_key_base + tk;
                if (key_pos < row_win_lo || key_pos > row_hi) continue;
                const float* kp = sm_k + tk * D_MAX;
                const float* vp = sm_v + tk * D_MAX;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    dot = fmaf(q_reg[i], kp[lane + i * 32], dot);
                }
                dot = warp_sum(dot);
                float score = dot * qk_scale;
                if (rel_bias != nullptr) {
                    int dist = q_pos - key_pos;
                    if (dist >= 0 && dist < rb_extent) {
                        score += bf16_to_f32(__ldg(&rel_bias[static_cast<int64_t>(q_tok) * rb_s0 + static_cast<int64_t>(q_head) * rb_s1 + dist]));
                    }
                }
                float m_new = fmaxf(m_val, score);
                float alpha = (m_val <= NEG_INF * 0.5f) ? 0.0f : exp2f((m_val - m_new) * LOG2E);
                float p = exp2f((score - m_new) * LOG2E);
                l_val = l_val * alpha + p;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_reg[i] = fmaf(p, vp[lane + i * 32], o_reg[i] * alpha);
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;

    if (split_kv) {
        if (l_val > 0.0f) {
            float inv_l_v = (1.0f / l_val) * v_sc;
            float lse = m_val + logf(l_val);
            float* op_dst = o_part + static_cast<int64_t>(q_tok) * op_s0 + static_cast<int64_t>(q_head) * op_s1 + static_cast<int64_t>(split_idx) * op_s2;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) op_dst[d] = o_reg[i] * inv_l_v;
            }
            if (lane == 0) {
                lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = lse;
            }
        } else {
            if (lane == 0) {
                lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
            }
        }
    } else {
        uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
        if (l_val > 0.0f) {
            float lse = m_val + logf(l_val);
            float sink_sc = 1.0f;
            if (sink_mode == 1) {
                sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head]));
            } else if (sink_mode == 2) {
                sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]));
            }
            float out_sc = (1.0f / l_val) * v_sc * sink_sc;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) o_dst[d] = f32_to_bf16(o_reg[i] * out_sc);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) o_dst[d] = 0u;
            }
        }
    }
}

extern "C" __global__ void paged_decode_sm89_bf16_d128(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    const uint16_t* rel_bias, int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* tail_k_cache, int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* tail_v_cache, int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim_qk, int32_t head_dim_vo,
    int32_t page_size, int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, int32_t tail_pages, int32_t q_row_blocks,
    float softmax_scale
) {
    paged_decode_sm89_impl<false, 128>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1, sinks, sink_s0,
        k_descale, kd_s0, v_descale, vd_s0, rel_bias, rb_s0, rb_s1, rb_extent,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, window_left,
        causal, split_kv, sink_mode, descale_mode, tail_pages, q_row_blocks, softmax_scale);
}

extern "C" __global__ void paged_decode_sm89_fp8_d128(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    const uint16_t* rel_bias, int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* tail_k_cache, int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* tail_v_cache, int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim_qk, int32_t head_dim_vo,
    int32_t page_size, int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, int32_t tail_pages, int32_t q_row_blocks,
    float softmax_scale
) {
    paged_decode_sm89_impl<true, 128>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1, sinks, sink_s0,
        k_descale, kd_s0, v_descale, vd_s0, rel_bias, rb_s0, rb_s1, rb_extent,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, window_left,
        causal, split_kv, sink_mode, descale_mode, tail_pages, q_row_blocks, softmax_scale);
}

extern "C" __global__ void paged_decode_sm89_bf16_d256(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    const uint16_t* rel_bias, int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* tail_k_cache, int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* tail_v_cache, int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim_qk, int32_t head_dim_vo,
    int32_t page_size, int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, int32_t tail_pages, int32_t q_row_blocks,
    float softmax_scale
) {
    paged_decode_sm89_impl<false, 256>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1, sinks, sink_s0,
        k_descale, kd_s0, v_descale, vd_s0, rel_bias, rb_s0, rb_s1, rb_extent,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, window_left,
        causal, split_kv, sink_mode, descale_mode, tail_pages, q_row_blocks, softmax_scale);
}

extern "C" __global__ void paged_decode_sm89_fp8_d256(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    const uint16_t* rel_bias, int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* tail_k_cache, int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* tail_v_cache, int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim_qk, int32_t head_dim_vo,
    int32_t page_size, int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, int32_t tail_pages, int32_t q_row_blocks,
    float softmax_scale
) {
    paged_decode_sm89_impl<true, 256>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1, sinks, sink_s0,
        k_descale, kd_s0, v_descale, vd_s0, rel_bias, rb_s0, rb_s1, rb_extent,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, window_left,
        causal, split_kv, sink_mode, descale_mode, tail_pages, q_row_blocks, softmax_scale);
}

// ============================================================================
// Split-KV Merge Kernel
// Grid: (max_batch, max_q_per_req, num_q_heads), Block: 128 threads
// ============================================================================
extern "C" __global__ void paged_decode_sm89_merge(
    const float* __restrict__ o_part,             // [T, Hq, S, Dvo]
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    const float* __restrict__ lse_part,           // [T, Hq, S]
    int64_t lp_s0, int64_t lp_s1,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, Dvo]
    int64_t o_s0, int64_t o_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    int32_t num_splits,
    int32_t head_dim_vo,
    int32_t sink_mode
) {
    const int req_idx = static_cast<int>(blockIdx.x);
    const int q_local = static_cast<int>(blockIdx.y);
    const int q_head  = static_cast<int>(blockIdx.z);
    const int tid = static_cast<int>(threadIdx.x);

    const int seq_len = cache_seqlens[req_idx];
    const int q_start = cu_seqlens_q[req_idx];
    const int qo_len  = cu_seqlens_q[req_idx + 1] - q_start;
    if (seq_len <= 0 || q_local >= qo_len) return;

    const int q_tok = q_start + q_local;
    const float* lse_row = lse_part + static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1;
    const float* op_base = o_part + static_cast<int64_t>(q_tok) * op_s0 + static_cast<int64_t>(q_head) * op_s1;
    uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;

    float max_lse = NEG_INF;
    for (int s = 0; s < num_splits; ++s) {
        max_lse = fmaxf(max_lse, lse_row[s]);
    }
    if (max_lse <= NEG_INF * 0.5f) {
        for (int d = tid; d < head_dim_vo; d += blockDim.x) o_dst[d] = 0u;
        return;
    }

    float sum_w = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ls = lse_row[s];
        if (ls > NEG_INF * 0.5f) sum_w += expf(ls - max_lse);
    }
    float final_lse = max_lse + logf(sum_w);
    float sink_sc = 1.0f;
    if (sink_mode == 1) {
        sink_sc = apply_sink_scale(final_lse, __ldg(&sinks[q_head]));
    } else if (sink_mode == 2) {
        sink_sc = apply_sink_scale(final_lse, __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]));
    }
    float scale = sink_sc / sum_w;

    for (int d = tid; d < head_dim_vo; d += blockDim.x) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float ls = lse_row[s];
            if (ls > NEG_INF * 0.5f) {
                float w = expf(ls - max_lse);
                acc = fmaf(w, op_base[static_cast<int64_t>(s) * op_s2 + d], acc);
            }
        }
        o_dst[d] = f32_to_bf16(acc * scale);
    }
}
