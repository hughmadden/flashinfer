// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Split-KV Paged GQA Decode, Verify &
// Extend Kernels
//
// Compiled to pure ELF64 cubin:
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 paged_decode_sm89.cu
// Loaded via cuModuleLoadData + cuLaunchKernel so heliopause captures & strips
// the cubin natively for CUDA_DISABLE_JIT=1 Flare runtime!
//
// Kernels:
//   1. Tensor-Core Split-KV Hot Paths (`paged_decode_sm89_tc_bf16_split`,
//      `paged_decode_sm89_tc_fp8_split`):
//      - Packs up to 80 (q_tok, q_head) rows (e.g. Qwen4 DFlash2 TP2 W=8 x 8Q
//        = 64 rows, Ergo W=9 x 8Q = 72 rows) into ONE 5-warp (160-thread) CTA,
//        reading each KV token ONCE per CTA instead of once per 8 rows.
//      - BF16 KV path uses native SM89 `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`
//        with zero Q/K/V conversion and zero FP16 range clamping.
//      - FP8 E4M3FN KV path uses native SM89 `cvt.rn.f16x2.e4m3x2` +
//        `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32`.
//      - Bank-conflict-free Swizzle<3,3,3> SMEM (16 KiB total: 8 KiB K + 8 KiB V),
//        `ldmatrix.sync.aligned.m8n8.x4` (K) + `.trans` (V), coalesced 128-bit
//        uint4 loads, exact right-aligned causal + inclusive sliding window
//        (never reading out-of-window / out-of-bounds KV), sinks, optional
//        base-2 LSE output.
//   2. General Vectorized Fallbacks (`paged_decode_sm89_{bf16,fp8}_d{128,256}`):
//      - Full b12x.attention.{paged_decode,paged} contract: arbitrary
//        head_dim_qk/vo <= 256, BF16/FP16/FP8 KV, arbitrary page_size & strides,
//        causal/non-causal, sliding window, sinks (head/row, bit-exact +/-inf),
//        dense & factored relative attention bias, private tail pages, optional
//        base-2 LSE output, per-CTA causal/window tile pruning for extend.
//   3. Parallel Split-KV Merge (`paged_decode_sm89_merge`):
//      - Block-reduced max_lse & sum_w, SMEM weight cache (up to 512 splits),
//        fast 4-warp float4/uint2 Dvo=128 path, optional base-2 LSE output.
//   4. MSA Block-Sparse Paged Attention (`paged_decode_sm89_msa`):
//      - Full b12x.attention.paged MSA block-sparse contract (`q2k_indices`).
// ============================================================================
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <math.h>

static constexpr float LOG2E = 1.4426950408889634074f;
static constexpr float NEG_INF = -3.402823466e+38f;
static constexpr int FB_TILE_KV = 16;
static constexpr int TC_TILE_KV = 32;
static constexpr int TC_WARPS = 5;
static constexpr int TC_THREADS = TC_WARPS * 32; // 160 threads -> 80 packed Q rows
static constexpr int MERGE_MAX_CACHED_SPLITS = 512;

// ============================================================================
// Device Conversion, Masking & Reduction Primitives
// ============================================================================
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

__device__ __forceinline__ uint16_t f32_to_fp16(float f) {
    __half h = __float2half_rn(f);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float elem16_to_f32(uint16_t x, int32_t io_fp16) {
    return io_fp16 ? fp16_to_f32(x) : bf16_to_f32(x);
}

__device__ __forceinline__ uint16_t f32_to_elem16(float f, int32_t io_fp16) {
    return io_fp16 ? f32_to_fp16(f) : f32_to_bf16(f);
}

__device__ __forceinline__ uint32_t f32_pair_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4_u2(float a, float b, float c, float d) {
    return make_uint2(f32_pair_to_bf16x2_u32(a, b), f32_pair_to_bf16x2_u32(c, d));
}

__device__ __forceinline__ uint32_t bf16_pair_to_f16x2_u32(uint16_t lo_b, uint16_t hi_b) {
    float f0 = fminf(fmaxf(bf16_to_f32(lo_b), -65504.0f), 65504.0f);
    float f1 = fminf(fmaxf(bf16_to_f32(hi_b), -65504.0f), 65504.0f);
    __half2 h2 = __floats2half2_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint32_t fp8x2_e4m3_to_f16x2_u32(uint16_t x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t res;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(res) : "h"(x));
    return res;
#else
    __half2_raw h2 = __nv_cvt_fp8x2_to_halfraw2(x, __NV_E4M3);
    return *reinterpret_cast<const uint32_t*>(&h2);
#endif
}

__device__ __forceinline__ void fp8x16_to_f16x8x2(uint4 raw, uint4& lo, uint4& hi) {
    lo.x = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.x & 0xFFFFu));
    lo.y = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.x >> 16));
    lo.z = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.y & 0xFFFFu));
    lo.w = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.y >> 16));
    hi.x = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.z & 0xFFFFu));
    hi.y = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.z >> 16));
    hi.z = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.w & 0xFFFFu));
    hi.w = fp8x2_e4m3_to_f16x2_u32(static_cast<uint16_t>(raw.w >> 16));
}

__device__ __forceinline__ void fp8x2_e4m3_to_f32x2(uint16_t x, float& f0, float& f1) {
    uint32_t h2_u32 = fp8x2_e4m3_to_f16x2_u32(x);
    __half2 h2 = *reinterpret_cast<const __half2*>(&h2_u32);
    float2 f2 = __half22float2(h2);
    f0 = f2.x;
    f1 = f2.y;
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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, d));
    }
    return v;
}

__device__ __forceinline__ bool is_pos_inf_f32(float x) {
    return __float_as_uint(x) == 0x7F800000u;
}

__device__ __forceinline__ bool is_neg_inf_f32(float x) {
    return __float_as_uint(x) == 0xFF800000u;
}

__device__ __forceinline__ float apply_sink_scale(float lse_nat, float sink) {
    if (is_pos_inf_f32(sink)) return 0.0f;
    if (is_neg_inf_f32(sink)) return 1.0f;
    // sigmoid(lse_nat - sink) = 1 / (1 + exp(sink - lse_nat))
    float diff = sink - lse_nat;
    if (diff > 80.0f) return 0.0f;
    if (diff < -80.0f) return 1.0f;
    return 1.0f / (1.0f + expf(diff));
}

__device__ __forceinline__ float combine_lse_with_sink_log2(
    float key_lse_nat, bool has_keys, float sink, int32_t sink_mode
) {
    if (sink_mode == 0) {
        return has_keys ? (key_lse_nat * LOG2E) : __uint_as_float(0xFF800000u);
    }
    if (is_pos_inf_f32(sink)) {
        return __uint_as_float(0x7F800000u);
    }
    if (is_neg_inf_f32(sink)) {
        return has_keys ? (key_lse_nat * LOG2E) : __uint_as_float(0xFF800000u);
    }
    if (!has_keys) {
        return sink * LOG2E;
    }
    float hi = fmaxf(key_lse_nat, sink);
    float lo = fminf(key_lse_nat, sink);
    return (hi + log1pf(expf(lo - hi))) * LOG2E;
}

template <bool USE_FP16>
__device__ __forceinline__ void mma_m16n8k16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    if constexpr (USE_FP16) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    } else {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }
}

template <bool USE_FP16>
__device__ __forceinline__ uint32_t pack_p_pair(float lo, float hi) {
    if constexpr (USE_FP16) {
        __half2 h = __floats2half2_rn(lo, hi);
        return *reinterpret_cast<const uint32_t*>(&h);
    } else {
        return f32_pair_to_bf16x2_u32(lo, hi);
    }
}

// ============================================================================
// Fast Multi-Q Tensor-Core Split-KV Template (`KV_FP8 = false` BF16 native TC,
// `KV_FP8 = true` FP8->FP16 native TC)
//
// Preconditions (enforced by Python dispatcher):
//   - Q and output are BF16 (unit inner stride)
//   - KV cache is BF16 (`KV_FP8=false`) or FP8 E4M3FN (`KV_FP8=true`),
//     unit inner stride, 16-byte aligned base & outer strides
//   - head_dim_qk == 128 && head_dim_vo == 128
//   - page_size > 0 && (page_size & (page_size - 1)) == 0
//   - rel_bias == nullptr && tail_pages == 0
//   - packed_rows = qo_len * (num_q_heads / num_kv_heads) <= 80
//
// Grid:  (max_batch, num_kv_heads, num_splits)
// Block: (160, 1, 1)  [5 warps x 16 Q-rows/warp = 80 Q-rows in 1 CTA]
// ============================================================================
template <bool KV_FP8>
__device__ __forceinline__ void paged_decode_sm89_tc_impl(
    const uint16_t* __restrict__ q,               // [T, Hq, 128] BF16
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,             // [pages, page_size, Hkv, 128]
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,             // [pages, page_size, Hkv, 128]
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,       // [B, max_pages]
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, 128] BF16
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ lse_out,                  // [T, Hq] or [Hq, T] FP32 (base-2) or nullptr
    int64_t lo_s0, int64_t lo_s1,
    float* __restrict__ o_part,                   // [T, Hq, S, 128] FP32
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* __restrict__ lse_part,                 // [T, Hq, S] FP32 (natural log)
    int64_t lp_s0, int64_t lp_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    const float* __restrict__ k_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t kd_s0,
    const float* __restrict__ v_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t vd_s0,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t window_left,
    int32_t causal,
    int32_t split_kv,
    int32_t sink_mode,
    int32_t descale_mode,
    float softmax_scale
) {
    const int req_idx    = static_cast<int>(blockIdx.x);
    const int kv_head    = static_cast<int>(blockIdx.y);
    const int split_idx  = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;           // 0..4
    const int lane  = tid & 31;           // 0..31
    const int g     = lane >> 2;          // 0..7
    const int t_idx = lane & 3;           // 0..3
    const int t     = t_idx << 1;         // 0, 2, 4, 6

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int q_end   = __ldg(&cu_seqlens_q[req_idx + 1]);
    const int qo_len  = q_end - q_start;
    if (seq_len <= 0 || qo_len <= 0) return;

    const int group_size  = num_q_heads / num_kv_heads;
    const int packed_rows = qo_len * group_size;
    const bool warp_active = (warp * 16 < packed_rows);

    const int row0 = warp * 16 + g;
    const int row1 = warp * 16 + g + 8;
    const bool row0_valid = (row0 < packed_rows);
    const bool row1_valid = (row1 < packed_rows);

    const int q_local0 = row0_valid ? (row0 / group_size) : 0;
    const int q_head0  = row0_valid ? (kv_head * group_size + (row0 - q_local0 * group_size)) : 0;
    const int q_tok0   = q_start + q_local0;

    const int q_local1 = row1_valid ? (row1 / group_size) : 0;
    const int q_head1  = row1_valid ? (kv_head * group_size + (row1 - q_local1 * group_size)) : 0;
    const int q_tok1   = q_start + q_local1;

    // Exact right-aligned causality and inclusive sliding window (window_left=2047 -> 2048 keys)
    const int context_len = seq_len - qo_len;
    const int q_pos0  = context_len + q_local0;
    const int row0_hi = causal ? q_pos0 : (seq_len - 1);
    const int row0_lo = (window_left >= 0) ? max(0, q_pos0 - window_left) : 0;

    const int q_pos1  = context_len + q_local1;
    const int row1_hi = causal ? q_pos1 : (seq_len - 1);
    const int row1_lo = (window_left >= 0) ? max(0, q_pos1 - window_left) : 0;

    // CTA-uniform key tile partitioning across splits; never loads < req_first_key or >= seq_len
    const int req_first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
    const int num_tiles = (seq_len > req_first_key)
        ? ((seq_len - req_first_key + TC_TILE_KV - 1) / TC_TILE_KV)
        : 0;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
        my_tile_lo = split_idx * tiles_per_split;
        my_tile_hi = min(num_tiles, my_tile_lo + tiles_per_split);
    }

    if (my_tile_lo >= my_tile_hi) {
        if (split_kv) {
            if (row0_valid && t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok0) * lp_s0 + static_cast<int64_t>(q_head0) * lp_s1 + split_idx] = NEG_INF;
            }
            if (row1_valid && t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok1) * lp_s0 + static_cast<int64_t>(q_head1) * lp_s1 + split_idx] = NEG_INF;
            }
        } else {
            if (row0_valid) {
                uint16_t* o_dst0 = output + static_cast<int64_t>(q_tok0) * o_s0 + static_cast<int64_t>(q_head0) * o_s1;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst0[(dn << 3) + t]     = 0u;
                    o_dst0[(dn << 3) + t + 1] = 0u;
                }
                if (lse_out != nullptr && t_idx == 0) {
                    float s0 = 0.0f;
                    if (sink_mode == 1) s0 = __ldg(&sinks[q_head0]);
                    else if (sink_mode == 2) s0 = __ldg(&sinks[static_cast<int64_t>(q_tok0) * sink_s0 + q_head0]);
                    lse_out[static_cast<int64_t>(q_tok0) * lo_s0 + static_cast<int64_t>(q_head0) * lo_s1] =
                        combine_lse_with_sink_log2(0.0f, false, s0, sink_mode);
                }
            }
            if (row1_valid) {
                uint16_t* o_dst1 = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst1[(dn << 3) + t]     = 0u;
                    o_dst1[(dn << 3) + t + 1] = 0u;
                }
                if (lse_out != nullptr && t_idx == 0) {
                    float s1 = 0.0f;
                    if (sink_mode == 1) s1 = __ldg(&sinks[q_head1]);
                    else if (sink_mode == 2) s1 = __ldg(&sinks[static_cast<int64_t>(q_tok1) * sink_s0 + q_head1]);
                    lse_out[static_cast<int64_t>(q_tok1) * lo_s0 + static_cast<int64_t>(q_head1) * lo_s1] =
                        combine_lse_with_sink_log2(0.0f, false, s1, sink_mode);
                }
            }
        }
        return;
    }

    // Descale factors for FP8 KV (1.0f for BF16 KV or null pointer)
    float k_sc = 1.0f, v_sc = 1.0f;
    if constexpr (KV_FP8) {
        if (k_descale != nullptr) {
            if (descale_mode == 0) {
                k_sc = __ldg(&k_descale[0]);
            } else if (descale_mode == 1) {
                k_sc = __ldg(&k_descale[req_idx]);
            } else {
                k_sc = __ldg(&k_descale[static_cast<int64_t>(req_idx) * kd_s0 + kv_head]);
            }
        }
        if (v_descale != nullptr) {
            if (descale_mode == 0) {
                v_sc = __ldg(&v_descale[0]);
            } else if (descale_mode == 1) {
                v_sc = __ldg(&v_descale[req_idx]);
            } else {
                v_sc = __ldg(&v_descale[static_cast<int64_t>(req_idx) * vd_s0 + kv_head]);
            }
        }
    }
    const float qk_scale = softmax_scale * k_sc;

    // Load Q[16, 128] ONCE into m16n8k16 A-fragments (32 regs/thread)
    // BF16 KV path loads exact BF16 pairs directly (zero conversion, zero clamp).
    // FP8 KV path converts BF16 -> FP16 pairs for exact FP8->FP16 Tensor Core MMA.
    uint32_t q_frag[8][4];
    if (warp_active) {
        const uint16_t* q_ptr0 = q + static_cast<int64_t>(q_tok0) * q_s0 + static_cast<int64_t>(q_head0) * q_s1;
        const uint16_t* q_ptr1 = q + static_cast<int64_t>(q_tok1) * q_s0 + static_cast<int64_t>(q_head1) * q_s1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = (ks << 4) + t;
            if (row0_valid) {
                uint16_t a_lo = __ldg(&q_ptr0[d0]);
                uint16_t a_hi = __ldg(&q_ptr0[d0 + 1]);
                uint16_t c_lo = __ldg(&q_ptr0[d0 + 8]);
                uint16_t c_hi = __ldg(&q_ptr0[d0 + 9]);
                if constexpr (KV_FP8) {
                    q_frag[ks][0] = bf16_pair_to_f16x2_u32(a_lo, a_hi);
                    q_frag[ks][2] = bf16_pair_to_f16x2_u32(c_lo, c_hi);
                } else {
                    q_frag[ks][0] = static_cast<uint32_t>(a_lo) | (static_cast<uint32_t>(a_hi) << 16);
                    q_frag[ks][2] = static_cast<uint32_t>(c_lo) | (static_cast<uint32_t>(c_hi) << 16);
                }
            } else {
                q_frag[ks][0] = 0u;
                q_frag[ks][2] = 0u;
            }
            if (row1_valid) {
                uint16_t b_lo = __ldg(&q_ptr1[d0]);
                uint16_t b_hi = __ldg(&q_ptr1[d0 + 1]);
                uint16_t d_lo = __ldg(&q_ptr1[d0 + 8]);
                uint16_t d_hi = __ldg(&q_ptr1[d0 + 9]);
                if constexpr (KV_FP8) {
                    q_frag[ks][1] = bf16_pair_to_f16x2_u32(b_lo, b_hi);
                    q_frag[ks][3] = bf16_pair_to_f16x2_u32(d_lo, d_hi);
                } else {
                    q_frag[ks][1] = static_cast<uint32_t>(b_lo) | (static_cast<uint32_t>(b_hi) << 16);
                    q_frag[ks][3] = static_cast<uint32_t>(d_lo) | (static_cast<uint32_t>(d_hi) << 16);
                }
            } else {
                q_frag[ks][1] = 0u;
                q_frag[ks][3] = 0u;
            }
        }
    }

    // Running FP32 output accumulator O[16, 128] (16 N-tiles x 4 FP32 regs = 64 regs/thread)
    float o[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        o[dn][0] = 0.0f;
        o[dn][1] = 0.0f;
        o[dn][2] = 0.0f;
        o[dn][3] = 0.0f;
    }
    float m0 = NEG_INF, l0 = 0.0f;
    float m1 = NEG_INF, l1 = 0.0f;

    // Swizzle<3,3,3> SMEM: 32 tokens x 16 chunks of 8x16-bit (16 B) = 8 KiB each (16 KiB total)
    __shared__ uint4 sm_k[TC_TILE_KV][16];
    __shared__ uint4 sm_v[TC_TILE_KV][16];

    const int page_shift = __ffs(page_size) - 1;
    const int page_mask  = page_size - 1;
    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;
    const uint8_t*  k_fp8  = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t*  v_fp8  = reinterpret_cast<const uint8_t*>(v_cache);
    const uint16_t* k_bf16 = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* v_bf16 = reinterpret_cast<const uint16_t*>(v_cache);
    const int64_t k_head_off = static_cast<int64_t>(kv_head) * k_s2;
    const int64_t v_head_off = static_cast<int64_t>(kv_head) * v_s2;

    // Lane-invariant ldmatrix offsets
    const int k_m_id    = lane >> 3;                          // 0..3
    const int k_row_off = ((k_m_id >> 1) << 3) + (lane & 7);  // 0..7 (M0/M1), 8..15 (M2/M3)
    const int k_col_off = k_m_id & 1;                         // 0 (M0/M2), 1 (M1/M3)
    const int v_row_off = lane & 15;                          // 0..7 (M0/M2), 8..15 (M1/M3)
    const int v_col_off = lane >> 4;                          // 0 (M0/M1), 1 (M2/M3)

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = req_first_key + tile * TC_TILE_KV;
        const int tile_len = min(TC_TILE_KV, seq_len - tile_key_base);

        // Cooperative 128-bit coalesced load of K & V into swizzled SMEM
        if constexpr (KV_FP8) {
            // 256 uint4 chunks (16 FP8 = 16 B) across 160 threads (2 passes)
            const int idx0 = tid;
            const int tk0  = idx0 >> 3;
            const int dc0  = idx0 & 7;
            const int idx1 = tid + TC_THREADS;
            const int tk1  = idx1 >> 3;
            const int dc1  = idx1 & 7;

            uint4 k_raw0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_raw0 = make_uint4(0u, 0u, 0u, 0u);
            if (tk0 < tile_len) {
                const int key_pos0 = tile_key_base + tk0;
                const int log_page0 = key_pos0 >> page_shift;
                const int page_off0 = key_pos0 & page_mask;
                const int64_t phys_page0 = static_cast<int64_t>(__ldg(&pt_row[log_page0]));
                const int64_t k_off0 = phys_page0 * k_s0 + static_cast<int64_t>(page_off0) * k_s1 + k_head_off + (dc0 << 4);
                const int64_t v_off0 = phys_page0 * v_s0 + static_cast<int64_t>(page_off0) * v_s1 + v_head_off + (dc0 << 4);
                k_raw0 = __ldg(reinterpret_cast<const uint4*>(k_fp8 + k_off0));
                v_raw0 = __ldg(reinterpret_cast<const uint4*>(v_fp8 + v_off0));
            }

            uint4 k_raw1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 v_raw1 = make_uint4(0u, 0u, 0u, 0u);
            if (idx1 < 256 && tk1 < tile_len) {
                const int key_pos1 = tile_key_base + tk1;
                const int log_page1 = key_pos1 >> page_shift;
                const int page_off1 = key_pos1 & page_mask;
                const int64_t phys_page1 = static_cast<int64_t>(__ldg(&pt_row[log_page1]));
                const int64_t k_off1 = phys_page1 * k_s0 + static_cast<int64_t>(page_off1) * k_s1 + k_head_off + (dc1 << 4);
                const int64_t v_off1 = phys_page1 * v_s0 + static_cast<int64_t>(page_off1) * v_s1 + v_head_off + (dc1 << 4);
                k_raw1 = __ldg(reinterpret_cast<const uint4*>(k_fp8 + k_off1));
                v_raw1 = __ldg(reinterpret_cast<const uint4*>(v_fp8 + v_off1));
            }

            {
                uint4 lo, hi;
                const int sw0 = tk0 & 7;
                fp8x16_to_f16x8x2(k_raw0, lo, hi);
                sm_k[tk0][(dc0 << 1)       ^ sw0] = lo;
                sm_k[tk0][((dc0 << 1) + 1) ^ sw0] = hi;
                fp8x16_to_f16x8x2(v_raw0, lo, hi);
                sm_v[tk0][(dc0 << 1)       ^ sw0] = lo;
                sm_v[tk0][((dc0 << 1) + 1) ^ sw0] = hi;
            }
            if (idx1 < 256) {
                uint4 lo, hi;
                const int sw1 = tk1 & 7;
                fp8x16_to_f16x8x2(k_raw1, lo, hi);
                sm_k[tk1][(dc1 << 1)       ^ sw1] = lo;
                sm_k[tk1][((dc1 << 1) + 1) ^ sw1] = hi;
                fp8x16_to_f16x8x2(v_raw1, lo, hi);
                sm_v[tk1][(dc1 << 1)       ^ sw1] = lo;
                sm_v[tk1][((dc1 << 1) + 1) ^ sw1] = hi;
            }
        } else {
            // BF16 KV: 512 uint4 chunks (8 BF16 = 16 B) across 160 threads (2x2 pipelined passes)
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const int idx_a = tid + (pair * 2) * TC_THREADS;
                const int tk_a  = idx_a >> 4;
                const int col_a = idx_a & 15;
                const int idx_b = tid + (pair * 2 + 1) * TC_THREADS;
                const int tk_b  = idx_b >> 4;
                const int col_b = idx_b & 15;

                uint4 k_a = make_uint4(0u, 0u, 0u, 0u);
                uint4 v_a = make_uint4(0u, 0u, 0u, 0u);
                if (tk_a < tile_len) {
                    const int key_pos_a = tile_key_base + tk_a;
                    const int log_page_a = key_pos_a >> page_shift;
                    const int page_off_a = key_pos_a & page_mask;
                    const int64_t phys_page_a = static_cast<int64_t>(__ldg(&pt_row[log_page_a]));
                    const int64_t k_off_a = phys_page_a * k_s0 + static_cast<int64_t>(page_off_a) * k_s1 + k_head_off + (col_a << 3);
                    const int64_t v_off_a = phys_page_a * v_s0 + static_cast<int64_t>(page_off_a) * v_s1 + v_head_off + (col_a << 3);
                    k_a = __ldg(reinterpret_cast<const uint4*>(k_bf16 + k_off_a));
                    v_a = __ldg(reinterpret_cast<const uint4*>(v_bf16 + v_off_a));
                }

                uint4 k_b = make_uint4(0u, 0u, 0u, 0u);
                uint4 v_b = make_uint4(0u, 0u, 0u, 0u);
                if (idx_b < 512 && tk_b < tile_len) {
                    const int key_pos_b = tile_key_base + tk_b;
                    const int log_page_b = key_pos_b >> page_shift;
                    const int page_off_b = key_pos_b & page_mask;
                    const int64_t phys_page_b = static_cast<int64_t>(__ldg(&pt_row[log_page_b]));
                    const int64_t k_off_b = phys_page_b * k_s0 + static_cast<int64_t>(page_off_b) * k_s1 + k_head_off + (col_b << 3);
                    const int64_t v_off_b = phys_page_b * v_s0 + static_cast<int64_t>(page_off_b) * v_s1 + v_head_off + (col_b << 3);
                    k_b = __ldg(reinterpret_cast<const uint4*>(k_bf16 + k_off_b));
                    v_b = __ldg(reinterpret_cast<const uint4*>(v_bf16 + v_off_b));
                }

                sm_k[tk_a][col_a ^ (tk_a & 7)] = k_a;
                sm_v[tk_a][col_a ^ (tk_a & 7)] = v_a;
                if (idx_b < 512) {
                    sm_k[tk_b][col_b ^ (tk_b & 7)] = k_b;
                    sm_v[tk_b][col_b ^ (tk_b & 7)] = v_b;
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            // 1. S[16, 32] = Q[16, 128] @ K[32, 128]^T via mma.sync.aligned.m16n8k16
            float s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
            }

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t a0 = q_frag[ks][0];
                const uint32_t a1 = q_frag[ks][1];
                const uint32_t a2 = q_frag[ks][2];
                const uint32_t a3 = q_frag[ks][3];
                const int col8 = (ks << 1) + k_col_off;

                // Keys 0..15 -> s[0], s[1]
                {
                    const int k_row = k_row_off;
                    const uint32_t sm_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sm_k[k_row][col8 ^ (k_row & 7)])
                    );
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0_lo), "=r"(b1_lo), "=r"(b0_hi), "=r"(b1_hi)
                        : "r"(sm_addr)
                    );
                    mma_m16n8k16_f32<KV_FP8>(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0_lo, b1_lo);
                    mma_m16n8k16_f32<KV_FP8>(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b0_hi, b1_hi);
                }

                // Keys 16..31 -> s[2], s[3]
                {
                    const int k_row = 16 + k_row_off;
                    const uint32_t sm_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sm_k[k_row][col8 ^ (k_row & 7)])
                    );
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    asm volatile(
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                        : "=r"(b0_lo), "=r"(b1_lo), "=r"(b0_hi), "=r"(b1_hi)
                        : "r"(sm_addr)
                    );
                    mma_m16n8k16_f32<KV_FP8>(s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0_lo, b1_lo);
                    mma_m16n8k16_f32<KV_FP8>(s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b0_hi, b1_hi);
                }
            }

            // 2. Exact right-aligned causal + inclusive sliding-window mask & tile-wise online softmax
            float tile_m0 = NEG_INF;
            float tile_m1 = NEG_INF;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tk_a = (nt << 3) + t;
                const int tk_b = tk_a + 1;
                const int kp_a = tile_key_base + tk_a;
                const int kp_b = tile_key_base + tk_b;

                const bool v0a = row0_valid && (tk_a < tile_len) && (kp_a >= row0_lo) && (kp_a <= row0_hi);
                const bool v0b = row0_valid && (tk_b < tile_len) && (kp_b >= row0_lo) && (kp_b <= row0_hi);
                const bool v1a = row1_valid && (tk_a < tile_len) && (kp_a >= row1_lo) && (kp_a <= row1_hi);
                const bool v1b = row1_valid && (tk_b < tile_len) && (kp_b >= row1_lo) && (kp_b <= row1_hi);

                s[nt][0] = v0a ? (s[nt][0] * qk_scale) : NEG_INF;
                s[nt][1] = v0b ? (s[nt][1] * qk_scale) : NEG_INF;
                s[nt][2] = v1a ? (s[nt][2] * qk_scale) : NEG_INF;
                s[nt][3] = v1b ? (s[nt][3] * qk_scale) : NEG_INF;

                tile_m0 = fmaxf(tile_m0, fmaxf(s[nt][0], s[nt][1]));
                tile_m1 = fmaxf(tile_m1, fmaxf(s[nt][2], s[nt][3]));
            }

            // Quad reduction across the 4 lanes owning each row
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 1));
            tile_m0 = fmaxf(tile_m0, __shfl_xor_sync(0xFFFFFFFFu, tile_m0, 2));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 1));
            tile_m1 = fmaxf(tile_m1, __shfl_xor_sync(0xFFFFFFFFu, tile_m1, 2));

            const bool has0 = (tile_m0 > NEG_INF * 0.5f);
            const bool has1 = (tile_m1 > NEG_INF * 0.5f);

            if (__any_sync(0xFFFFFFFFu, has0 || has1)) {
                const float m0_new = has0 ? fmaxf(m0, tile_m0) : m0;
                const float m1_new = has1 ? fmaxf(m1, tile_m1) : m1;

                const float alpha0 = has0 ? ((m0 <= NEG_INF * 0.5f) ? 0.0f : exp2f((m0 - m0_new) * LOG2E)) : 1.0f;
                const float alpha1 = has1 ? ((m1 <= NEG_INF * 0.5f) ? 0.0f : exp2f((m1 - m1_new) * LOG2E)) : 1.0f;

                float tile_l0 = 0.0f;
                float tile_l1 = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = (s[nt][0] > NEG_INF * 0.5f) ? exp2f((s[nt][0] - m0_new) * LOG2E) : 0.0f;
                    s[nt][1] = (s[nt][1] > NEG_INF * 0.5f) ? exp2f((s[nt][1] - m0_new) * LOG2E) : 0.0f;
                    s[nt][2] = (s[nt][2] > NEG_INF * 0.5f) ? exp2f((s[nt][2] - m1_new) * LOG2E) : 0.0f;
                    s[nt][3] = (s[nt][3] > NEG_INF * 0.5f) ? exp2f((s[nt][3] - m1_new) * LOG2E) : 0.0f;
                    tile_l0 += s[nt][0] + s[nt][1];
                    tile_l1 += s[nt][2] + s[nt][3];
                }

                // Pack P[16, 32] into m16n8k16 A-fragments (FP16 for FP8 path, BF16 for BF16 path)
                const uint32_t p0_a0 = pack_p_pair<KV_FP8>(s[0][0], s[0][1]);
                const uint32_t p0_a1 = pack_p_pair<KV_FP8>(s[0][2], s[0][3]);
                const uint32_t p0_a2 = pack_p_pair<KV_FP8>(s[1][0], s[1][1]);
                const uint32_t p0_a3 = pack_p_pair<KV_FP8>(s[1][2], s[1][3]);

                const uint32_t p1_a0 = pack_p_pair<KV_FP8>(s[2][0], s[2][1]);
                const uint32_t p1_a1 = pack_p_pair<KV_FP8>(s[2][2], s[2][3]);
                const uint32_t p1_a2 = pack_p_pair<KV_FP8>(s[3][0], s[3][1]);
                const uint32_t p1_a3 = pack_p_pair<KV_FP8>(s[3][2], s[3][3]);

                tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 1);
                tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 2);
                tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 1);
                tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 2);

                l0 = l0 * alpha0 + tile_l0;
                l1 = l1 * alpha1 + tile_l1;
                m0 = m0_new;
                m1 = m1_new;

                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o[dn][0] *= alpha0;
                    o[dn][1] *= alpha0;
                    o[dn][2] *= alpha1;
                    o[dn][3] *= alpha1;
                }

                // 3. O[16, 128] += P[16, 32] @ V[32, 128] via ldmatrix.x4.trans + m16n8k16
                #pragma unroll
                for (int dn_pair = 0; dn_pair < 8; ++dn_pair) {
                    const int col8  = (dn_pair << 1) + v_col_off;
                    const int dn_lo = dn_pair << 1;
                    const int dn_hi = dn_lo + 1;

                    // K-step 0: keys 0..15
                    {
                        const int v_row = v_row_off;
                        const uint32_t sm_addr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sm_v[v_row][col8 ^ (v_row & 7)])
                        );
                        uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(vb0_lo), "=r"(vb1_lo), "=r"(vb0_hi), "=r"(vb1_hi)
                            : "r"(sm_addr)
                        );
                        mma_m16n8k16_f32<KV_FP8>(o[dn_lo][0], o[dn_lo][1], o[dn_lo][2], o[dn_lo][3], p0_a0, p0_a1, p0_a2, p0_a3, vb0_lo, vb1_lo);
                        mma_m16n8k16_f32<KV_FP8>(o[dn_hi][0], o[dn_hi][1], o[dn_hi][2], o[dn_hi][3], p0_a0, p0_a1, p0_a2, p0_a3, vb0_hi, vb1_hi);
                    }

                    // K-step 1: keys 16..31
                    {
                        const int v_row = 16 + v_row_off;
                        const uint32_t sm_addr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sm_v[v_row][col8 ^ (v_row & 7)])
                        );
                        uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
                        asm volatile(
                            "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                            : "=r"(vb0_lo), "=r"(vb1_lo), "=r"(vb0_hi), "=r"(vb1_hi)
                            : "r"(sm_addr)
                        );
                        mma_m16n8k16_f32<KV_FP8>(o[dn_lo][0], o[dn_lo][1], o[dn_lo][2], o[dn_lo][3], p1_a0, p1_a1, p1_a2, p1_a3, vb0_lo, vb1_lo);
                        mma_m16n8k16_f32<KV_FP8>(o[dn_hi][0], o[dn_hi][1], o[dn_hi][2], o[dn_hi][3], p1_a0, p1_a1, p1_a2, p1_a3, vb0_hi, vb1_hi);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    // Epilogue: store [T, Hq, S, 128] o_part + [T, Hq, S] lse_part, or direct BF16 output + optional base-2 LSE
    if (split_kv) {
        const bool op_f2_ok = (((op_s0 | op_s1 | op_s2) & 1) == 0)
                           && ((reinterpret_cast<uintptr_t>(o_part) & 7u) == 0u);
        if (row0_valid) {
            if (l0 > 0.0f) {
                const float inv_l_v = (1.0f / l0) * v_sc;
                const float lse = m0 + logf(l0);
                float* op_dst = o_part + static_cast<int64_t>(q_tok0) * op_s0
                                       + static_cast<int64_t>(q_head0) * op_s1
                                       + static_cast<int64_t>(split_idx) * op_s2;
                if (op_f2_ok) {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        *reinterpret_cast<float2*>(&op_dst[(dn << 3) + t]) =
                            make_float2(o[dn][0] * inv_l_v, o[dn][1] * inv_l_v);
                    }
                } else {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        op_dst[(dn << 3) + t]     = o[dn][0] * inv_l_v;
                        op_dst[(dn << 3) + t + 1] = o[dn][1] * inv_l_v;
                    }
                }
                if (t_idx == 0) {
                    lse_part[static_cast<int64_t>(q_tok0) * lp_s0 + static_cast<int64_t>(q_head0) * lp_s1 + split_idx] = lse;
                }
            } else if (t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok0) * lp_s0 + static_cast<int64_t>(q_head0) * lp_s1 + split_idx] = NEG_INF;
            }
        }
        if (row1_valid) {
            if (l1 > 0.0f) {
                const float inv_l_v = (1.0f / l1) * v_sc;
                const float lse = m1 + logf(l1);
                float* op_dst = o_part + static_cast<int64_t>(q_tok1) * op_s0
                                       + static_cast<int64_t>(q_head1) * op_s1
                                       + static_cast<int64_t>(split_idx) * op_s2;
                if (op_f2_ok) {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        *reinterpret_cast<float2*>(&op_dst[(dn << 3) + t]) =
                            make_float2(o[dn][2] * inv_l_v, o[dn][3] * inv_l_v);
                    }
                } else {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        op_dst[(dn << 3) + t]     = o[dn][2] * inv_l_v;
                        op_dst[(dn << 3) + t + 1] = o[dn][3] * inv_l_v;
                    }
                }
                if (t_idx == 0) {
                    lse_part[static_cast<int64_t>(q_tok1) * lp_s0 + static_cast<int64_t>(q_head1) * lp_s1 + split_idx] = lse;
                }
            } else if (t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok1) * lp_s0 + static_cast<int64_t>(q_head1) * lp_s1 + split_idx] = NEG_INF;
            }
        }
    } else {
        const bool o_u32_ok = (((o_s0 | o_s1) & 1) == 0)
                           && ((reinterpret_cast<uintptr_t>(output) & 3u) == 0u);
        if (row0_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok0) * o_s0 + static_cast<int64_t>(q_head0) * o_s1;
            float sink0 = 0.0f;
            if (sink_mode == 1) sink0 = __ldg(&sinks[q_head0]);
            else if (sink_mode == 2) sink0 = __ldg(&sinks[static_cast<int64_t>(q_tok0) * sink_s0 + q_head0]);

            if (l0 > 0.0f) {
                const float lse_nat = m0 + logf(l0);
                const float sink_sc = (sink_mode > 0) ? apply_sink_scale(lse_nat, sink0) : 1.0f;
                const float out_sc = (1.0f / l0) * v_sc * sink_sc;
                if (o_u32_ok) {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        *reinterpret_cast<uint32_t*>(&o_dst[(dn << 3) + t]) =
                            f32_pair_to_bf16x2_u32(o[dn][0] * out_sc, o[dn][1] * out_sc);
                    }
                } else {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][0] * out_sc);
                        o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][1] * out_sc);
                    }
                }
                if (lse_out != nullptr && t_idx == 0) {
                    lse_out[static_cast<int64_t>(q_tok0) * lo_s0 + static_cast<int64_t>(q_head0) * lo_s1] =
                        combine_lse_with_sink_log2(lse_nat, true, sink0, sink_mode);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = 0u;
                    o_dst[(dn << 3) + t + 1] = 0u;
                }
                if (lse_out != nullptr && t_idx == 0) {
                    lse_out[static_cast<int64_t>(q_tok0) * lo_s0 + static_cast<int64_t>(q_head0) * lo_s1] =
                        combine_lse_with_sink_log2(0.0f, false, sink0, sink_mode);
                }
            }
        }
        if (row1_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
            float sink1 = 0.0f;
            if (sink_mode == 1) sink1 = __ldg(&sinks[q_head1]);
            else if (sink_mode == 2) sink1 = __ldg(&sinks[static_cast<int64_t>(q_tok1) * sink_s0 + q_head1]);

            if (l1 > 0.0f) {
                const float lse_nat = m1 + logf(l1);
                const float sink_sc = (sink_mode > 0) ? apply_sink_scale(lse_nat, sink1) : 1.0f;
                const float out_sc = (1.0f / l1) * v_sc * sink_sc;
                if (o_u32_ok) {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        *reinterpret_cast<uint32_t*>(&o_dst[(dn << 3) + t]) =
                            f32_pair_to_bf16x2_u32(o[dn][2] * out_sc, o[dn][3] * out_sc);
                    }
                } else {
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][2] * out_sc);
                        o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][3] * out_sc);
                    }
                }
                if (lse_out != nullptr && t_idx == 0) {
                    lse_out[static_cast<int64_t>(q_tok1) * lo_s0 + static_cast<int64_t>(q_head1) * lo_s1] =
                        combine_lse_with_sink_log2(lse_nat, true, sink1, sink_mode);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = 0u;
                    o_dst[(dn << 3) + t + 1] = 0u;
                }
                if (lse_out != nullptr && t_idx == 0) {
                    lse_out[static_cast<int64_t>(q_tok1) * lo_s0 + static_cast<int64_t>(q_head1) * lo_s1] =
                        combine_lse_with_sink_log2(0.0f, false, sink1, sink_mode);
                }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(TC_THREADS, 2) paged_decode_sm89_tc_bf16_split(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* lse_out, int64_t lo_s0, int64_t lo_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, float softmax_scale
) {
    paged_decode_sm89_tc_impl<false>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        lse_out, lo_s0, lo_s1, o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1,
        sinks, sink_s0, k_descale, kd_s0, v_descale, vd_s0,
        num_q_heads, num_kv_heads, page_size, window_left, causal, split_kv,
        sink_mode, descale_mode, softmax_scale);
}

extern "C" __global__ void __launch_bounds__(TC_THREADS, 2) paged_decode_sm89_tc_fp8_split(
    const uint16_t* q, int64_t q_s0, int64_t q_s1,
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* page_table, int64_t pt_s0,
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q,
    uint16_t* output, int64_t o_s0, int64_t o_s1,
    float* lse_out, int64_t lo_s0, int64_t lo_s1,
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* lse_part, int64_t lp_s0, int64_t lp_s1,
    const float* sinks, int64_t sink_s0,
    const float* k_descale, int64_t kd_s0,
    const float* v_descale, int64_t vd_s0,
    int32_t num_q_heads, int32_t num_kv_heads, int32_t page_size,
    int32_t window_left, int32_t causal, int32_t split_kv,
    int32_t sink_mode, int32_t descale_mode, float softmax_scale
) {
    paged_decode_sm89_tc_impl<true>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        lse_out, lo_s0, lo_s1, o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1,
        sinks, sink_s0, k_descale, kd_s0, v_descale, vd_s0,
        num_q_heads, num_kv_heads, page_size, window_left, causal, split_kv,
        sink_mode, descale_mode, softmax_scale);
}

// ============================================================================
// General Vectorized Fallback Template (BF16 / FP16 / FP8, D_MAX = 128 or 256)
//   - Covers arbitrary head_dim <= 256 (64, 128, 192/128, 256), dense &
//     factored relative bias, private tail pages, FP16 I/O, non-pow2 page_size,
//     unaligned strides, q_rows > 80 (extend/prefill), optional base-2 LSE.
//   - Grid: (max_batch * q_row_blocks, num_kv_heads, num_splits)
//           so gridDim.y == num_kv_heads NEVER overflows 65535 on long extend!
//   - Block: 256 threads (8 warps = 8 packed (q_tok, q_head) rows per CTA)
// ============================================================================
template <bool KV_FP8, int D_MAX>
__device__ __forceinline__ void load_kv_vec_to_smem(
    const void* __restrict__ cache,
    int64_t base_off,
    int lane16,
    float* __restrict__ sm_row
) {
    if constexpr (KV_FP8 && D_MAX == 128) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(cache) + base_off + (lane16 << 3);
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(ptr));
        float f0, f1, f2, f3, f4, f5, f6, f7;
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.x & 0xFFFFu), f0, f1);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.x >> 16),     f2, f3);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.y & 0xFFFFu), f4, f5);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.y >> 16),     f6, f7);
        float* dst = sm_row + (lane16 << 3);
        *reinterpret_cast<float4*>(dst)     = make_float4(f0, f1, f2, f3);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(f4, f5, f6, f7);
    } else if constexpr (KV_FP8 && D_MAX == 256) {
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(cache) + base_off + (lane16 << 4);
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
        float f0, f1, f2, f3;
        float* dst = sm_row + (lane16 << 4);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.x & 0xFFFFu), f0, f1);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.x >> 16),     f2, f3);
        *reinterpret_cast<float4*>(dst) = make_float4(f0, f1, f2, f3);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.y & 0xFFFFu), f0, f1);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.y >> 16),     f2, f3);
        *reinterpret_cast<float4*>(dst + 4) = make_float4(f0, f1, f2, f3);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.z & 0xFFFFu), f0, f1);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.z >> 16),     f2, f3);
        *reinterpret_cast<float4*>(dst + 8) = make_float4(f0, f1, f2, f3);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.w & 0xFFFFu), f0, f1);
        fp8x2_e4m3_to_f32x2(static_cast<uint16_t>(raw.w >> 16),     f2, f3);
        *reinterpret_cast<float4*>(dst + 12) = make_float4(f0, f1, f2, f3);
    } else if constexpr (!KV_FP8 && D_MAX == 128) {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(cache) + base_off + (lane16 << 3);
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(ptr));
        float* dst = sm_row + (lane16 << 3);
        *reinterpret_cast<float4*>(dst) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw.x & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw.x >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw.y & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw.y >> 16))
        );
        *reinterpret_cast<float4*>(dst + 4) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw.z & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw.z >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw.w & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw.w >> 16))
        );
    } else {
        const uint16_t* ptr = reinterpret_cast<const uint16_t*>(cache) + base_off + (lane16 << 4);
        uint4 raw0 = __ldg(reinterpret_cast<const uint4*>(ptr));
        uint4 raw1 = __ldg(reinterpret_cast<const uint4*>(ptr + 8));
        float* dst = sm_row + (lane16 << 4);
        *reinterpret_cast<float4*>(dst) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw0.x & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw0.x >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw0.y & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw0.y >> 16))
        );
        *reinterpret_cast<float4*>(dst + 4) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw0.z & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw0.z >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw0.w & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw0.w >> 16))
        );
        *reinterpret_cast<float4*>(dst + 8) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw1.x & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw1.x >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw1.y & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw1.y >> 16))
        );
        *reinterpret_cast<float4*>(dst + 12) = make_float4(
            bf16_to_f32(static_cast<uint16_t>(raw1.z & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw1.z >> 16)),
            bf16_to_f32(static_cast<uint16_t>(raw1.w & 0xFFFFu)),
            bf16_to_f32(static_cast<uint16_t>(raw1.w >> 16))
        );
    }
}

template <bool KV_FP8, int D_MAX>
__device__ __forceinline__ void paged_decode_sm89_impl(
    const uint16_t* __restrict__ q,               // [T, Hq, Dqk] BF16/FP16
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,             // [pages, page_size, Hkv, Dqk]
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,             // [pages, page_size, Hkv, Dvo]
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,       // [B, max_pages]
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, Dvo] BF16/FP16
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ lse_out,                  // [T, Hq] or [Hq, T] FP32 (base-2) or nullptr
    int64_t lo_s0, int64_t lo_s1,
    float* __restrict__ o_part,                   // [T, Hq, S, Dvo] FP32
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* __restrict__ lse_part,                 // [T, Hq, S] FP32 (natural log)
    int64_t lp_s0, int64_t lp_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    const float* __restrict__ k_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t kd_s0,
    const float* __restrict__ v_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t vd_s0,
    const uint16_t* __restrict__ rel_bias,        // [T, Hq, extent] or nullptr
    int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const uint16_t* __restrict__ rb_factors,      // [T, Hq, 16] BF16 or nullptr
    int64_t rbf_s0, int64_t rbf_s1,
    const uint16_t* __restrict__ rb_proj,         // [extent, 16] BF16 or nullptr
    int64_t rbp_s0, int32_t rbp_extent,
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
    int32_t io_fp16,         // 0=BF16, 1=FP16 (Q/O and non-FP8 K/V)
    float softmax_scale
) {
    constexpr int EPL = D_MAX / 32;           // 4 for D_MAX=128, 8 for D_MAX=256
    constexpr int ELEMS_PER_T16 = D_MAX / 16; // 8 for D_MAX=128, 16 for D_MAX=256

    const int bx = static_cast<int>(blockIdx.x);
    const int req_idx = bx / q_row_blocks;
    const int q_blk   = bx - req_idx * q_row_blocks;
    const int kv_head = static_cast<int>(blockIdx.y);
    const int split_idx  = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);

    const int tid  = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int q_end   = __ldg(&cu_seqlens_q[req_idx + 1]);
    const int qo_len  = q_end - q_start;
    if (seq_len <= 0 || qo_len <= 0) return;

    const int group_size  = num_q_heads / num_kv_heads;
    const int packed_rows = qo_len * group_size;
    if (q_blk * 8 >= packed_rows) return;

    const int packed_row = q_blk * 8 + warp;
    const bool row_valid = (packed_row < packed_rows);

    const int q_local = row_valid ? (packed_row / group_size) : 0;
    const int q_head  = row_valid ? (kv_head * group_size + (packed_row - q_local * group_size)) : 0;
    const int q_tok   = q_start + q_local;

    const int context_len = seq_len - qo_len;
    const int q_pos      = context_len + q_local;
    const int row_hi     = causal ? q_pos : (seq_len - 1);
    const int row_win_lo = (window_left >= 0) ? max(0, q_pos - window_left) : 0;

    // Key range: per-CTA causal/window bounds when unsplit (fast extend),
    // request-uniform bounds when split-KV.
    int first_key;
    int end_key;
    if (!split_kv) {
        const int cta_min_q = (q_blk * 8) / group_size;
        const int cta_max_q = min(packed_rows - 1, q_blk * 8 + 7) / group_size;
        first_key = (window_left >= 0) ? max(0, context_len + cta_min_q - window_left) : 0;
        end_key   = causal ? min(seq_len, context_len + cta_max_q + 1) : seq_len;
    } else {
        first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
        end_key   = seq_len;
    }
    const int num_tiles = (end_key > first_key)
        ? ((end_key - first_key + FB_TILE_KV - 1) / FB_TILE_KV)
        : 0;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int tiles_per_split = (num_tiles + num_splits - 1) / num_splits;
        my_tile_lo = split_idx * tiles_per_split;
        my_tile_hi = min(num_tiles, my_tile_lo + tiles_per_split);
    }

    if (my_tile_lo >= my_tile_hi) {
        if (split_kv) {
            if (row_valid && lane == 0) {
                lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
            }
        } else if (row_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) o_dst[d] = 0u;
            }
            if (lse_out != nullptr && lane == 0) {
                float s_val = 0.0f;
                if (sink_mode == 1) s_val = __ldg(&sinks[q_head]);
                else if (sink_mode == 2) s_val = __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]);
                lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                    combine_lse_with_sink_log2(0.0f, false, s_val, sink_mode);
            }
        }
        return;
    }

    // Descale factors for FP8 KV
    float k_sc = 1.0f, v_sc = 1.0f;
    if constexpr (KV_FP8) {
        if (k_descale != nullptr) {
            if (descale_mode == 0) {
                k_sc = __ldg(&k_descale[0]);
            } else if (descale_mode == 1) {
                k_sc = __ldg(&k_descale[req_idx]);
            } else {
                k_sc = __ldg(&k_descale[static_cast<int64_t>(req_idx) * kd_s0 + kv_head]);
            }
        }
        if (v_descale != nullptr) {
            if (descale_mode == 0) {
                v_sc = __ldg(&v_descale[0]);
            } else if (descale_mode == 1) {
                v_sc = __ldg(&v_descale[req_idx]);
            } else {
                v_sc = __ldg(&v_descale[static_cast<int64_t>(req_idx) * vd_s0 + kv_head]);
            }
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
            uint16_t raw = __ldg(&q[static_cast<int64_t>(q_tok) * q_s0 + static_cast<int64_t>(q_head) * q_s1 + d]);
            q_reg[i] = elem16_to_f32(raw, io_fp16);
        } else {
            q_reg[i] = 0.0f;
        }
        o_reg[i] = 0.0f;
    }

    alignas(16) __shared__ float sm_k[FB_TILE_KV * D_MAX];
    alignas(16) __shared__ float sm_v[FB_TILE_KV * D_MAX];

    const bool pow2_page = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int page_shift = pow2_page ? (__ffs(page_size) - 1) : 0;
    const int page_mask  = page_size - 1;
    const int safe_ctx   = max(0, context_len);
    const int tail_first_page = (tail_pages > 0)
        ? (pow2_page ? (safe_ctx >> page_shift) : (safe_ctx / page_size))
        : 0x7FFFFFFF;

    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;
    const uint16_t* k_16  = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* v_16  = reinterpret_cast<const uint16_t*>(v_cache);
    const uint8_t*  k_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t*  v_fp8 = reinterpret_cast<const uint8_t*>(v_cache);
    const uint16_t* tk_16  = reinterpret_cast<const uint16_t*>(tail_k_cache);
    const uint16_t* tv_16  = reinterpret_cast<const uint16_t*>(tail_v_cache);
    const uint8_t*  tk_fp8 = reinterpret_cast<const uint8_t*>(tail_k_cache);
    const uint8_t*  tv_fp8 = reinterpret_cast<const uint8_t*>(tail_v_cache);

    constexpr uintptr_t VEC_BYTE_MASK = (KV_FP8 && D_MAX == 128) ? 7u : 15u;
    constexpr int64_t VEC_ELEM_MASK = (KV_FP8 && D_MAX == 256) ? 15 : 7;
    const bool vec_fmt_ok = KV_FP8 || (io_fp16 == 0);
    const bool k_vec_ok = vec_fmt_ok && (head_dim_qk == D_MAX)
        && ((reinterpret_cast<uintptr_t>(k_cache) & VEC_BYTE_MASK) == 0u)
        && (((k_s0 | k_s1 | k_s2) & VEC_ELEM_MASK) == 0);
    const bool v_vec_ok = vec_fmt_ok && (head_dim_vo == D_MAX)
        && ((reinterpret_cast<uintptr_t>(v_cache) & VEC_BYTE_MASK) == 0u)
        && (((v_s0 | v_s1 | v_s2) & VEC_ELEM_MASK) == 0);
    const bool tk_vec_ok = vec_fmt_ok && (tail_pages > 0) && (head_dim_qk == D_MAX)
        && ((reinterpret_cast<uintptr_t>(tail_k_cache) & VEC_BYTE_MASK) == 0u)
        && (((tk_s0 | tk_s1 | tk_s2) & VEC_ELEM_MASK) == 0);
    const bool tv_vec_ok = vec_fmt_ok && (tail_pages > 0) && (head_dim_vo == D_MAX)
        && ((reinterpret_cast<uintptr_t>(tail_v_cache) & VEC_BYTE_MASK) == 0u)
        && (((tv_s0 | tv_s1 | tv_s2) & VEC_ELEM_MASK) == 0);

    const int ld_tk = tid >> 4;     // 0..15
    const int ld_l16 = tid & 15;    // 0..15
    const int ld_d_base = ld_l16 * ELEMS_PER_T16;

    float m_val = NEG_INF;
    float l_val = 0.0f;

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = first_key + tile * FB_TILE_KV;
        const int tile_len = min(FB_TILE_KV, end_key - tile_key_base);

        float* sm_k_row = sm_k + ld_tk * D_MAX;
        float* sm_v_row = sm_v + ld_tk * D_MAX;
        if (ld_tk < tile_len) {
            const int key_pos  = tile_key_base + ld_tk;
            const int log_page = pow2_page ? (key_pos >> page_shift) : (key_pos / page_size);
            const int page_off = pow2_page ? (key_pos & page_mask) : (key_pos - log_page * page_size);
            const bool use_tail = (tail_pages > 0) && (log_page >= tail_first_page);

            if (use_tail) {
                const int64_t tp = static_cast<int64_t>(req_idx) * tail_pages + (log_page - tail_first_page);
                const int64_t tk_base = tp * tk_s0 + static_cast<int64_t>(page_off) * tk_s1 + static_cast<int64_t>(kv_head) * tk_s2;
                const int64_t tv_base = tp * tv_s0 + static_cast<int64_t>(page_off) * tv_s1 + static_cast<int64_t>(kv_head) * tv_s2;
                if (tk_vec_ok) {
                    load_kv_vec_to_smem<KV_FP8, D_MAX>(tail_k_cache, tk_base, ld_l16, sm_k_row);
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_T16; ++e) {
                        int d = ld_d_base + e;
                        sm_k_row[d] = (d < head_dim_qk)
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tk_fp8[tk_base + d])) : elem16_to_f32(__ldg(&tk_16[tk_base + d]), io_fp16))
                            : 0.0f;
                    }
                }
                if (tv_vec_ok) {
                    load_kv_vec_to_smem<KV_FP8, D_MAX>(tail_v_cache, tv_base, ld_l16, sm_v_row);
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_T16; ++e) {
                        int d = ld_d_base + e;
                        sm_v_row[d] = (d < head_dim_vo)
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tv_fp8[tv_base + d])) : elem16_to_f32(__ldg(&tv_16[tv_base + d]), io_fp16))
                            : 0.0f;
                    }
                }
            } else {
                const int64_t phys_page = static_cast<int64_t>(__ldg(&pt_row[log_page]));
                const int64_t k_base = phys_page * k_s0 + static_cast<int64_t>(page_off) * k_s1 + static_cast<int64_t>(kv_head) * k_s2;
                const int64_t v_base = phys_page * v_s0 + static_cast<int64_t>(page_off) * v_s1 + static_cast<int64_t>(kv_head) * v_s2;
                if (k_vec_ok) {
                    load_kv_vec_to_smem<KV_FP8, D_MAX>(k_cache, k_base, ld_l16, sm_k_row);
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_T16; ++e) {
                        int d = ld_d_base + e;
                        sm_k_row[d] = (d < head_dim_qk)
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&k_fp8[k_base + d])) : elem16_to_f32(__ldg(&k_16[k_base + d]), io_fp16))
                            : 0.0f;
                    }
                }
                if (v_vec_ok) {
                    load_kv_vec_to_smem<KV_FP8, D_MAX>(v_cache, v_base, ld_l16, sm_v_row);
                } else {
                    #pragma unroll
                    for (int e = 0; e < ELEMS_PER_T16; ++e) {
                        int d = ld_d_base + e;
                        sm_v_row[d] = (d < head_dim_vo)
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&v_fp8[v_base + d])) : elem16_to_f32(__ldg(&v_16[v_base + d]), io_fp16))
                            : 0.0f;
                    }
                }
            }
        } else {
            #pragma unroll
            for (int e = 0; e < ELEMS_PER_T16; ++e) {
                int d = ld_d_base + e;
                sm_k_row[d] = 0.0f;
                sm_v_row[d] = 0.0f;
            }
        }
        __syncthreads();

        if (row_valid) {
            float scores[FB_TILE_KV];
            float tile_m = NEG_INF;
            #pragma unroll
            for (int tk = 0; tk < FB_TILE_KV; ++tk) {
                const int key_pos = tile_key_base + tk;
                if (tk >= tile_len || key_pos < row_win_lo || key_pos > row_hi) {
                    scores[tk] = NEG_INF;
                    continue;
                }
                const float* kp = sm_k + tk * D_MAX;
                float dot = 0.0f;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    dot = fmaf(q_reg[i], kp[lane + i * 32], dot);
                }
                dot = warp_sum(dot);
                float score = dot * qk_scale;
                if (rel_bias != nullptr) {
                    const int dist = q_pos - key_pos;
                    if (dist >= 0 && dist < rb_extent) {
                        uint16_t raw = __ldg(&rel_bias[static_cast<int64_t>(q_tok) * rb_s0 + static_cast<int64_t>(q_head) * rb_s1 + dist]);
                        score += elem16_to_f32(raw, io_fp16);
                    }
                } else if (rb_factors != nullptr && rb_proj != nullptr) {
                    const int dist = q_pos - key_pos;
                    if (dist >= 0 && dist < rbp_extent) {
                        const uint16_t* f_row = rb_factors + static_cast<int64_t>(q_tok) * rbf_s0 + static_cast<int64_t>(q_head) * rbf_s1;
                        const uint16_t* p_row = rb_proj + static_cast<int64_t>(dist) * rbp_s0;
                        float rb_acc = 0.0f;
                        #pragma unroll
                        for (int c = 0; c < 16; ++c) {
                            rb_acc = fmaf(bf16_to_f32(__ldg(&f_row[c])), bf16_to_f32(__ldg(&p_row[c])), rb_acc);
                        }
                        score += bf16_to_f32(f32_to_bf16(rb_acc));
                    }
                }
                scores[tk] = score;
                tile_m = fmaxf(tile_m, score);
            }

            if (tile_m > NEG_INF * 0.5f) {
                const float m_new = fmaxf(m_val, tile_m);
                const float alpha = (m_val <= NEG_INF * 0.5f) ? 0.0f : exp2f((m_val - m_new) * LOG2E);
                #pragma unroll
                for (int i = 0; i < EPL; ++i) {
                    o_reg[i] *= alpha;
                }
                float tile_l = 0.0f;
                #pragma unroll
                for (int tk = 0; tk < FB_TILE_KV; ++tk) {
                    const float sc = scores[tk];
                    if (sc <= NEG_INF * 0.5f) continue;
                    const float p = exp2f((sc - m_new) * LOG2E);
                    tile_l += p;
                    const float* vp = sm_v + tk * D_MAX;
                    #pragma unroll
                    for (int i = 0; i < EPL; ++i) {
                        o_reg[i] = fmaf(p, vp[lane + i * 32], o_reg[i]);
                    }
                }
                l_val = l_val * alpha + tile_l;
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (!row_valid) return;

    if (split_kv) {
        if (l_val > 0.0f) {
            const float inv_l_v = (1.0f / l_val) * v_sc;
            const float lse = m_val + logf(l_val);
            float* op_dst = o_part + static_cast<int64_t>(q_tok) * op_s0 + static_cast<int64_t>(q_head) * op_s1 + static_cast<int64_t>(split_idx) * op_s2;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) op_dst[d] = o_reg[i] * inv_l_v;
            }
            if (lane == 0) {
                lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = lse;
            }
        } else if (lane == 0) {
            lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
        }
    } else {
        uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
        float sink_val = 0.0f;
        if (sink_mode == 1) sink_val = __ldg(&sinks[q_head]);
        else if (sink_mode == 2) sink_val = __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]);

        if (l_val > 0.0f) {
            const float lse_nat = m_val + logf(l_val);
            const float sink_sc = (sink_mode > 0) ? apply_sink_scale(lse_nat, sink_val) : 1.0f;
            const float out_sc = (1.0f / l_val) * v_sc * sink_sc;
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) o_dst[d] = f32_to_elem16(o_reg[i] * out_sc, io_fp16);
            }
            if (lse_out != nullptr && lane == 0) {
                lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                    combine_lse_with_sink_log2(lse_nat, true, sink_val, sink_mode);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < EPL; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) o_dst[d] = 0u;
            }
            if (lse_out != nullptr && lane == 0) {
                lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                    combine_lse_with_sink_log2(0.0f, false, sink_val, sink_mode);
            }
        }
    }
}

#define DEFINE_SM89_FALLBACK_ENTRY(NAME, IS_FP8, DMAX) \
extern "C" __global__ void NAME( \
    const uint16_t* q, int64_t q_s0, int64_t q_s1, \
    const void* k_cache, int64_t k_s0, int64_t k_s1, int64_t k_s2, \
    const void* v_cache, int64_t v_s0, int64_t v_s1, int64_t v_s2, \
    const int32_t* page_table, int64_t pt_s0, \
    const int32_t* cache_seqlens, const int32_t* cu_seqlens_q, \
    uint16_t* output, int64_t o_s0, int64_t o_s1, \
    float* lse_out, int64_t lo_s0, int64_t lo_s1, \
    float* o_part, int64_t op_s0, int64_t op_s1, int64_t op_s2, \
    float* lse_part, int64_t lp_s0, int64_t lp_s1, \
    const float* sinks, int64_t sink_s0, \
    const float* k_descale, int64_t kd_s0, \
    const float* v_descale, int64_t vd_s0, \
    const uint16_t* rel_bias, int64_t rb_s0, int64_t rb_s1, int32_t rb_extent, \
    const uint16_t* rb_factors, int64_t rbf_s0, int64_t rbf_s1, \
    const uint16_t* rb_proj, int64_t rbp_s0, int32_t rbp_extent, \
    const void* tail_k_cache, int64_t tk_s0, int64_t tk_s1, int64_t tk_s2, \
    const void* tail_v_cache, int64_t tv_s0, int64_t tv_s1, int64_t tv_s2, \
    int32_t num_q_heads, int32_t num_kv_heads, int32_t head_dim_qk, int32_t head_dim_vo, \
    int32_t page_size, int32_t window_left, int32_t causal, int32_t split_kv, \
    int32_t sink_mode, int32_t descale_mode, int32_t tail_pages, int32_t q_row_blocks, \
    int32_t io_fp16, float softmax_scale \
) { \
    paged_decode_sm89_impl<IS_FP8, DMAX>( \
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2, \
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1, \
        lse_out, lo_s0, lo_s1, o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1, \
        sinks, sink_s0, k_descale, kd_s0, v_descale, vd_s0, \
        rel_bias, rb_s0, rb_s1, rb_extent, rb_factors, rbf_s0, rbf_s1, rb_proj, rbp_s0, rbp_extent, \
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2, \
        num_q_heads, num_kv_heads, head_dim_qk, head_dim_vo, page_size, window_left, \
        causal, split_kv, sink_mode, descale_mode, tail_pages, q_row_blocks, io_fp16, softmax_scale); \
}

DEFINE_SM89_FALLBACK_ENTRY(paged_decode_sm89_bf16_d128, false, 128)
DEFINE_SM89_FALLBACK_ENTRY(paged_decode_sm89_fp8_d128,  true,  128)
DEFINE_SM89_FALLBACK_ENTRY(paged_decode_sm89_bf16_d256, false, 256)
DEFINE_SM89_FALLBACK_ENTRY(paged_decode_sm89_fp8_d256,  true,  256)

// ============================================================================
// Optimized Split-KV Merge Kernel
//   - Parallel block reduction for max_lse and sum_w
//   - Caches normalized split weights in SMEM (up to 512 splits)
//   - Fast 4-warp split-parallel float4 load + uint2 BF16 store for Dvo == 128
//   - Optional base-2 LSE output for b12x.attention.paged
// Grid:  (max_batch * max_q_per_req, num_q_heads, 1)
// Block: (128, 1, 1)
// ============================================================================
extern "C" __global__ void paged_decode_sm89_merge(
    const float* __restrict__ o_part,             // [T, Hq, S, Dvo]
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    const float* __restrict__ lse_part,           // [T, Hq, S] (natural log)
    int64_t lp_s0, int64_t lp_s1,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, Dvo]
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ lse_out,                  // [T, Hq] or [Hq, T] (base-2) or nullptr
    int64_t lo_s0, int64_t lo_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    int32_t max_q_per_req,
    int32_t num_splits,
    int32_t head_dim_vo,
    int32_t sink_mode,
    int32_t io_fp16
) {
    const int bx      = static_cast<int>(blockIdx.x);
    const int req_idx = bx / max_q_per_req;
    const int q_local = bx - req_idx * max_q_per_req;
    const int q_head  = static_cast<int>(blockIdx.y);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int qo_len  = __ldg(&cu_seqlens_q[req_idx + 1]) - q_start;
    if (seq_len <= 0 || q_local >= qo_len) return;

    const int q_tok = q_start + q_local;
    const float* lse_row = lse_part + static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1;
    const float* op_base = o_part + static_cast<int64_t>(q_tok) * op_s0 + static_cast<int64_t>(q_head) * op_s1;
    uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;

    __shared__ float sm_w[MERGE_MAX_CACHED_SPLITS];
    __shared__ float sm_red[32];
    __shared__ float4 sm_acc[4][32];

    // 1. Parallel max_lse across all splits
    float t_max = NEG_INF;
    for (int s = tid; s < num_splits; s += static_cast<int>(blockDim.x)) {
        t_max = fmaxf(t_max, __ldg(&lse_row[s]));
    }
    t_max = warp_max(t_max);
    if (lane == 0) sm_red[warp] = t_max;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? sm_red[lane] : NEG_INF;
        v = warp_max(v);
        if (lane == 0) sm_red[0] = v;
    }
    __syncthreads();
    const float max_lse = sm_red[0];

    float sink_val = 0.0f;
    if (sink_mode == 1) sink_val = __ldg(&sinks[q_head]);
    else if (sink_mode == 2) sink_val = __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]);

    if (max_lse <= NEG_INF * 0.5f) {
        for (int d = tid; d < head_dim_vo; d += static_cast<int>(blockDim.x)) o_dst[d] = 0u;
        if (lse_out != nullptr && tid == 0) {
            lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                combine_lse_with_sink_log2(0.0f, false, sink_val, sink_mode);
        }
        return;
    }

    // 2. Parallel exp(lse - max_lse), SMEM weight cache, and sum_w reduction
    float t_sum = 0.0f;
    for (int s = tid; s < num_splits; s += static_cast<int>(blockDim.x)) {
        const float ls = __ldg(&lse_row[s]);
        const float w = (ls > NEG_INF * 0.5f) ? expf(ls - max_lse) : 0.0f;
        if (s < MERGE_MAX_CACHED_SPLITS) sm_w[s] = w;
        t_sum += w;
    }
    t_sum = warp_sum(t_sum);
    if (lane == 0) sm_red[warp] = t_sum;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < num_warps) ? sm_red[lane] : 0.0f;
        v = warp_sum(v);
        if (lane == 0) sm_red[0] = v;
    }
    __syncthreads();
    const float sum_w = sm_red[0];

    const float final_lse = max_lse + logf(sum_w);
    const float sink_sc = (sink_mode > 0) ? apply_sink_scale(final_lse, sink_val) : 1.0f;
    const float scale = sink_sc / sum_w;

    if (lse_out != nullptr && tid == 0) {
        lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
            combine_lse_with_sink_log2(final_lse, true, sink_val, sink_mode);
    }

    // 3. Vectorized 4-warp split-parallel path for BF16 Dvo == 128
    const bool fast_d128 = (io_fp16 == 0)
        && (head_dim_vo == 128)
        && (static_cast<int>(blockDim.x) == 128)
        && ((reinterpret_cast<uintptr_t>(op_base) & 15u) == 0u)
        && ((op_s2 & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(o_dst) & 7u) == 0u);

    if (fast_d128) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int d4 = lane << 2;
        for (int s = warp; s < num_splits; s += 4) {
            float w;
            if (s < MERGE_MAX_CACHED_SPLITS) {
                w = sm_w[s];
            } else {
                const float ls = __ldg(&lse_row[s]);
                w = (ls > NEG_INF * 0.5f) ? expf(ls - max_lse) : 0.0f;
            }
            if (w > 0.0f) {
                const float4 v = __ldg(reinterpret_cast<const float4*>(op_base + static_cast<int64_t>(s) * op_s2 + d4));
                acc.x = fmaf(w, v.x, acc.x);
                acc.y = fmaf(w, v.y, acc.y);
                acc.z = fmaf(w, v.z, acc.z);
                acc.w = fmaf(w, v.w, acc.w);
            }
        }
        sm_acc[warp][lane] = acc;
        __syncthreads();
        if (warp == 0) {
            const float4 a0 = sm_acc[0][lane];
            const float4 a1 = sm_acc[1][lane];
            const float4 a2 = sm_acc[2][lane];
            const float4 a3 = sm_acc[3][lane];
            const float x = (a0.x + a1.x + a2.x + a3.x) * scale;
            const float y = (a0.y + a1.y + a2.y + a3.y) * scale;
            const float z = (a0.z + a1.z + a2.z + a3.z) * scale;
            const float w = (a0.w + a1.w + a2.w + a3.w) * scale;
            *reinterpret_cast<uint2*>(o_dst + d4) = f32x4_to_bf16x4_u2(x, y, z, w);
        }
        return;
    }

    // 4. General path for arbitrary head_dim_vo, FP16 output, or unaligned strides
    for (int d = tid; d < head_dim_vo; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < num_splits; ++s) {
            float w;
            if (s < MERGE_MAX_CACHED_SPLITS) {
                w = sm_w[s];
            } else {
                const float ls = __ldg(&lse_row[s]);
                w = (ls > NEG_INF * 0.5f) ? expf(ls - max_lse) : 0.0f;
            }
            if (w > 0.0f) {
                acc = fmaf(w, __ldg(&op_base[static_cast<int64_t>(s) * op_s2 + d]), acc);
            }
        }
        o_dst[d] = f32_to_elem16(acc * scale, io_fp16);
    }
}

// ============================================================================
// MSA Block-Sparse Paged Attention Kernel (`q2k_indices [Hkv, T_cap, topk]`)
// Grid:  (max_batch * max_q_per_req, num_q_heads, 1)
// Block: (32, 1, 1)  [1 warp per (req, q_local, q_head)]
// ============================================================================
extern "C" __global__ void paged_decode_sm89_msa(
    const uint16_t* __restrict__ q,               // [T, Hq, Dqk]
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,             // [pages, page_size, Hkv, Dqk]
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,             // [pages, page_size, Hkv, Dvo]
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,       // [B, max_pages]
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    const int32_t* __restrict__ q2k_indices,      // [Hkv, T_cap, topk] contiguous
    int64_t q2k_s0, int64_t q2k_s1, int32_t q2k_topk,
    uint16_t* __restrict__ output,                // [T, Hq, Dvo]
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ lse_out,                  // [T, Hq] or [Hq, T] (base-2) or nullptr
    int64_t lo_s0, int64_t lo_s1,
    const float* __restrict__ k_descale, int64_t kd_s0,
    const float* __restrict__ v_descale, int64_t vd_s0,
    int32_t num_q_heads, int32_t num_kv_heads,
    int32_t head_dim_qk, int32_t head_dim_vo,
    int32_t page_size, int32_t max_q_per_req,
    int32_t kv_fp8, int32_t descale_mode, int32_t io_fp16,
    float softmax_scale
) {
    const int bx      = static_cast<int>(blockIdx.x);
    const int req_idx = bx / max_q_per_req;
    const int q_local = bx - req_idx * max_q_per_req;
    const int q_head  = static_cast<int>(blockIdx.y);
    const int lane    = static_cast<int>(threadIdx.x);

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int qo_len  = __ldg(&cu_seqlens_q[req_idx + 1]) - q_start;
    if (seq_len <= 0 || q_local >= qo_len) return;

    const int q_tok      = q_start + q_local;
    const int group_size = num_q_heads / num_kv_heads;
    const int kv_head    = q_head / group_size;
    const int causal_lim = q_local + seq_len - qo_len;
    const int visible_lim = max(min(causal_lim + 1, seq_len), 0);

    float k_sc = 1.0f, v_sc = 1.0f;
    if (kv_fp8) {
        if (k_descale != nullptr) {
            if (descale_mode == 0) k_sc = __ldg(&k_descale[0]);
            else if (descale_mode == 1) k_sc = __ldg(&k_descale[req_idx]);
            else k_sc = __ldg(&k_descale[static_cast<int64_t>(req_idx) * kd_s0 + kv_head]);
        }
        if (v_descale != nullptr) {
            if (descale_mode == 0) v_sc = __ldg(&v_descale[0]);
            else if (descale_mode == 1) v_sc = __ldg(&v_descale[req_idx]);
            else v_sc = __ldg(&v_descale[static_cast<int64_t>(req_idx) * vd_s0 + kv_head]);
        }
    }
    const float qk_scale = softmax_scale * k_sc;

    float q_reg[8];
    float o_reg[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim_qk) {
            q_reg[i] = elem16_to_f32(__ldg(&q[static_cast<int64_t>(q_tok) * q_s0 + static_cast<int64_t>(q_head) * q_s1 + d]), io_fp16);
        } else {
            q_reg[i] = 0.0f;
        }
        o_reg[i] = 0.0f;
    }

    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;
    const int32_t* blk_ptr = q2k_indices + static_cast<int64_t>(kv_head) * q2k_s0 + static_cast<int64_t>(q_tok) * q2k_s1;
    const uint16_t* k_16  = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* v_16  = reinterpret_cast<const uint16_t*>(v_cache);
    const uint8_t*  k_fp8 = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t*  v_fp8 = reinterpret_cast<const uint8_t*>(v_cache);

    float m_val = NEG_INF;
    float l_val = 0.0f;

    for (int bi = 0; bi < q2k_topk; ++bi) {
        const int block_id = __ldg(&blk_ptr[bi]);
        if (block_id < 0) continue;
        const int b_start = block_id * 128;
        const int b_end   = min(b_start + 128, visible_lim);
        if (b_end <= b_start) continue;

        for (int key_pos = b_start; key_pos < b_end; ++key_pos) {
            const int log_page = key_pos / page_size;
            const int page_off = key_pos - log_page * page_size;
            const int64_t phys_page = static_cast<int64_t>(__ldg(&pt_row[log_page]));
            const int64_t k_base = phys_page * k_s0 + static_cast<int64_t>(page_off) * k_s1 + static_cast<int64_t>(kv_head) * k_s2;
            const int64_t v_base = phys_page * v_s0 + static_cast<int64_t>(page_off) * v_s1 + static_cast<int64_t>(kv_head) * v_s2;

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_qk) {
                    float kv = kv_fp8
                        ? fp8_e4m3_to_f32(__ldg(&k_fp8[k_base + d]))
                        : elem16_to_f32(__ldg(&k_16[k_base + d]), io_fp16);
                    dot = fmaf(q_reg[i], kv, dot);
                }
            }
            dot = warp_sum(dot);
            const float score = dot * qk_scale;
            const float m_new = fmaxf(m_val, score);
            const float alpha = (m_val <= NEG_INF * 0.5f) ? 0.0f : exp2f((m_val - m_new) * LOG2E);
            const float p = exp2f((score - m_new) * LOG2E);
            l_val = l_val * alpha + p;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim_vo) {
                    float vv = kv_fp8
                        ? fp8_e4m3_to_f32(__ldg(&v_fp8[v_base + d]))
                        : elem16_to_f32(__ldg(&v_16[v_base + d]), io_fp16);
                    o_reg[i] = fmaf(p, vv, o_reg[i] * alpha);
                }
            }
            m_val = m_new;
        }
    }

    uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
    if (l_val > 0.0f) {
        const float out_sc = (1.0f / l_val) * v_sc;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim_vo) o_dst[d] = f32_to_elem16(o_reg[i] * out_sc, io_fp16);
        }
        if (lse_out != nullptr && lane == 0) {
            lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                (m_val + logf(l_val)) * LOG2E;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim_vo) o_dst[d] = 0u;
        }
        if (lse_out != nullptr && lane == 0) {
            lse_out[static_cast<int64_t>(q_tok) * lo_s0 + static_cast<int64_t>(q_head) * lo_s1] =
                __uint_as_float(0xFF800000u);
        }
    }
}
