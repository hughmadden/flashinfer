// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Split-KV Paged GQA Decode & Verify v2
// Compiled to pure ELF64 cubin:
//   nvcc -O3 --use_fast_math -std=c++17 --cubin -arch=sm_89 paged_decode_sm89_v2.cu
// Loaded via cuModuleLoadData + cuLaunchKernel so heliopause captures & strips
// the cubin natively for CUDA_DISABLE_JIT=1 Flare runtime!
//
// v2 Hot-Path Kernel (`paged_decode_sm89_tc_split`):
//   - Packs up to 80 (q_tok, q_head) rows (W=1..10 x 8Q, covering both plain
//     decode W=1 and DSpark verify W=2..9) into ONE single CTA (q_row_blocks=1),
//     eliminating 9x redundant GDDR6X KV cache reads!
//   - 5 warps (160 threads, 16 Q-rows/warp, __launch_bounds__(160, 2)):
//       * Q[16, 128] held permanently in FP16 warp registers (32 regs/thread)
//       * FP8 E4M3FN KV streamed in TILE_KV=32 blocks via coalesced 128-bit
//         uint4 loads (8 threads/token x 16 B = exact 128 B cache line)
//       * Native SM89 `cvt.rn.f16x2.e4m3x2` FP8->FP16 conversion (exact!)
//       * Bank-conflict-free Swizzle<3,3,3> SMEM (16 KiB total: 8 KiB K + 8 KiB V)
//       * `ldmatrix.sync.aligned.m8n8.x4` (K) + `.trans` (V)
//       * `mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32` (exact FP32 acc)
//       * Power-of-2 page_size shift/mask, exact causal + sliding-window mask
//       * Tile-wise online softmax (1 rescale per 32 KV tokens, quad-reduced)
//
// v2 Optimized Fallback (`paged_decode_sm89_{bf16,fp8}_d{128,256}`) + Merge:
//   - 100% ABI & feature compatible with v1 (arbitrary head_dim<=256, BF16 KV
//     for DSpark 5L, rel_bias, tail_pages, non-pow2 page_size, q_rows > 80)
//   - Vectorized uint4/uint2 loads, pow2 page shift, 16-token tile softmax
//   - Parallel block-reduced merge with SMEM-cached weights & float4/uint2 I/O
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
// Device Conversion & Reduction Primitives
// ============================================================================
__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4_u2(float a, float b, float c, float d) {
    uint32_t lo = static_cast<uint32_t>(f32_to_bf16(a)) | (static_cast<uint32_t>(f32_to_bf16(b)) << 16);
    uint32_t hi = static_cast<uint32_t>(f32_to_bf16(c)) | (static_cast<uint32_t>(f32_to_bf16(d)) << 16);
    return make_uint2(lo, hi);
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

// ============================================================================
// Fast Multi-Q Tensor-Core Split-KV Kernel (`paged_decode_sm89_tc_split`)
//
// Preconditions (enforced by Python dispatcher):
//   - KV cache dtype is FP8 E4M3FN, inner stride == 1, 16-byte aligned base/strides
//   - head_dim_qk == 128 && head_dim_vo == 128
//   - page_size > 0 && (page_size & (page_size - 1)) == 0
//   - rel_bias == nullptr && tail_pages == 0
//   - packed_rows = qo_len * (num_q_heads / num_kv_heads) <= 80
//
// Grid:  (max_batch, num_kv_heads, num_splits)
// Block: (160, 1, 1)  [5 warps x 16 Q-rows/warp = 80 Q-rows in 1 CTA]
// ============================================================================
extern "C" __global__ void __launch_bounds__(TC_THREADS, 2) paged_decode_sm89_tc_split(
    const uint16_t* __restrict__ q,               // [T, Hq, 128] BF16
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,             // [pages, page_size, Hkv, 128] FP8 E4M3FN
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,             // [pages, page_size, Hkv, 128] FP8 E4M3FN
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,       // [B, max_pages]
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,    // [B]
    const int32_t* __restrict__ cu_seqlens_q,     // [B + 1]
    uint16_t* __restrict__ output,                // [T, Hq, 128] BF16
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ o_part,                   // [T, Hq, S, 128] FP32
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* __restrict__ lse_part,                 // [T, Hq, S] FP32
    int64_t lp_s0, int64_t lp_s1,
    const float* __restrict__ sinks,              // [Hq] or [T, Hq] or nullptr
    int64_t sink_s0,
    const float* __restrict__ k_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t kd_s0,
    const float* __restrict__ v_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t vd_s0,
    const uint16_t* __restrict__ rel_bias,        // unused (nullptr)
    int64_t rb_s0, int64_t rb_s1, int32_t rb_extent,
    const void* __restrict__ tail_k_cache,        // unused (nullptr)
    int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* __restrict__ tail_v_cache,        // unused (nullptr)
    int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim_qk,
    int32_t head_dim_vo,
    int32_t page_size,
    int32_t window_left,
    int32_t causal,
    int32_t split_kv,
    int32_t sink_mode,
    int32_t descale_mode,
    int32_t tail_pages,
    int32_t q_row_blocks,
    float softmax_scale
) {
    (void)rel_bias; (void)rb_s0; (void)rb_s1; (void)rb_extent;
    (void)tail_k_cache; (void)tk_s0; (void)tk_s1; (void)tk_s2;
    (void)tail_v_cache; (void)tv_s0; (void)tv_s1; (void)tv_s2;
    (void)head_dim_qk; (void)head_dim_vo; (void)tail_pages; (void)q_row_blocks;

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

    const int context_len = seq_len - qo_len;
    const int q_pos0  = context_len + q_local0;
    const int row0_hi = causal ? q_pos0 : (seq_len - 1);
    const int row0_lo = (window_left >= 0) ? max(0, q_pos0 - window_left) : 0;

    const int q_pos1  = context_len + q_local1;
    const int row1_hi = causal ? q_pos1 : (seq_len - 1);
    const int row1_lo = (window_left >= 0) ? max(0, q_pos1 - window_left) : 0;

    // CTA-uniform key tile partitioning across splits
    const int req_first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
    const int num_tiles = (seq_len - req_first_key + TC_TILE_KV - 1) / TC_TILE_KV;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int eff_splits = min(num_splits, max(1, (num_tiles + 1) >> 1));
        if (split_idx >= eff_splits) return;
        const int tiles_per_split = (num_tiles + eff_splits - 1) / eff_splits;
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
                    o_dst0[dn * 8 + t]     = 0u;
                    o_dst0[dn * 8 + t + 1] = 0u;
                }
            }
            if (row1_valid) {
                uint16_t* o_dst1 = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst1[dn * 8 + t]     = 0u;
                    o_dst1[dn * 8 + t + 1] = 0u;
                }
            }
        }
        return;
    }

    // Descale factors for FP8 KV (default 1.0f if pointer is null)
    float k_sc = 1.0f, v_sc = 1.0f;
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
    const float qk_scale = softmax_scale * k_sc;

    // Load Q[16, 128] ONCE into FP16 m16n8k16 A-fragments (32 regs/thread)
    uint32_t q_frag[8][4];
    if (warp_active) {
        const uint16_t* q_ptr0 = q + static_cast<int64_t>(q_tok0) * q_s0 + static_cast<int64_t>(q_head0) * q_s1;
        const uint16_t* q_ptr1 = q + static_cast<int64_t>(q_tok1) * q_s0 + static_cast<int64_t>(q_head1) * q_s1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = (ks << 4) + t;
            if (row0_valid) {
                q_frag[ks][0] = bf16_pair_to_f16x2_u32(__ldg(&q_ptr0[d0]),     __ldg(&q_ptr0[d0 + 1]));
                q_frag[ks][2] = bf16_pair_to_f16x2_u32(__ldg(&q_ptr0[d0 + 8]), __ldg(&q_ptr0[d0 + 9]));
            } else {
                q_frag[ks][0] = 0u;
                q_frag[ks][2] = 0u;
            }
            if (row1_valid) {
                q_frag[ks][1] = bf16_pair_to_f16x2_u32(__ldg(&q_ptr1[d0]),     __ldg(&q_ptr1[d0 + 1]));
                q_frag[ks][3] = bf16_pair_to_f16x2_u32(__ldg(&q_ptr1[d0 + 8]), __ldg(&q_ptr1[d0 + 9]));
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

    // Swizzle<3,3,3> SMEM: 32 tokens x 16 chunks of 8 FP16 (16 B) = 8 KiB each (16 KiB total)
    __shared__ uint4 sm_k[TC_TILE_KV][16];
    __shared__ uint4 sm_v[TC_TILE_KV][16];

    const int page_shift = __ffs(page_size) - 1;
    const int page_mask  = page_size - 1;
    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;
    const uint8_t* k_fp8  = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t* v_fp8  = reinterpret_cast<const uint8_t*>(v_cache);
    const int64_t k_head_off = static_cast<int64_t>(kv_head) * k_s2;
    const int64_t v_head_off = static_cast<int64_t>(kv_head) * v_s2;

    // Lane-invariant ldmatrix offsets
    const int k_m_id    = lane >> 3;                     // 0..3
    const int k_row_off = ((k_m_id >> 1) << 3) + (lane & 7); // 0..7 (M0/M1), 8..15 (M2/M3)
    const int k_col_off = k_m_id & 1;                    // 0 (M0/M2), 1 (M1/M3)
    const int v_row_off = lane & 15;                     // 0..7 (M0/M2), 8..15 (M1/M3)
    const int v_col_off = lane >> 4;                     // 0 (M0/M1), 1 (M2/M3)

    // Cooperative load thread mapping: 256 uint4 chunks across 160 threads (2 passes)
    const int idx0 = tid;                 // 0..159  -> tk0 in 0..19
    const int tk0  = idx0 >> 3;
    const int dc0  = idx0 & 7;
    const int idx1 = tid + TC_THREADS;    // 160..319 -> valid iff idx1 < 256 (tk1 in 20..31)
    const int tk1  = idx1 >> 3;
    const int dc1  = idx1 & 7;

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = req_first_key + tile * TC_TILE_KV;
        const int tile_len = min(TC_TILE_KV, seq_len - tile_key_base);

        // Issue ALL global 128-bit FP8 loads up front for maximum memory-level parallelism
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

        // Convert FP8 E4M3FN -> FP16 (exact) and store into swizzled SMEM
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
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s[0][0]), "+f"(s[0][1]), "+f"(s[0][2]), "+f"(s[0][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s[1][0]), "+f"(s[1][1]), "+f"(s[1][2]), "+f"(s[1][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi)
                    );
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
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s[2][0]), "+f"(s[2][1]), "+f"(s[2][2]), "+f"(s[2][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo)
                    );
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+f"(s[3][0]), "+f"(s[3][1]), "+f"(s[3][2]), "+f"(s[3][3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi)
                    );
                }
            }

            // 2. Exact causal + sliding-window mask & tile-wise online softmax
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

                // Pack P[16, 32] into exact m16n8k16 A-fragments immediately so s[4][4] dies early
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3;
                uint32_t p1_a0, p1_a1, p1_a2, p1_a3;
                {
                    __half2 h;
                    h = __floats2half2_rn(s[0][0], s[0][1]); p0_a0 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[0][2], s[0][3]); p0_a1 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[1][0], s[1][1]); p0_a2 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[1][2], s[1][3]); p0_a3 = *reinterpret_cast<const uint32_t*>(&h);

                    h = __floats2half2_rn(s[2][0], s[2][1]); p1_a0 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[2][2], s[2][3]); p1_a1 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[3][0], s[3][1]); p1_a2 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[3][2], s[3][3]); p1_a3 = *reinterpret_cast<const uint32_t*>(&h);
                }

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
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(o[dn_lo][0]), "+f"(o[dn_lo][1]), "+f"(o[dn_lo][2]), "+f"(o[dn_lo][3])
                            : "r"(p0_a0), "r"(p0_a1), "r"(p0_a2), "r"(p0_a3), "r"(vb0_lo), "r"(vb1_lo)
                        );
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(o[dn_hi][0]), "+f"(o[dn_hi][1]), "+f"(o[dn_hi][2]), "+f"(o[dn_hi][3])
                            : "r"(p0_a0), "r"(p0_a1), "r"(p0_a2), "r"(p0_a3), "r"(vb0_hi), "r"(vb1_hi)
                        );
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
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(o[dn_lo][0]), "+f"(o[dn_lo][1]), "+f"(o[dn_lo][2]), "+f"(o[dn_lo][3])
                            : "r"(p1_a0), "r"(p1_a1), "r"(p1_a2), "r"(p1_a3), "r"(vb0_lo), "r"(vb1_lo)
                        );
                        asm volatile(
                            "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+f"(o[dn_hi][0]), "+f"(o[dn_hi][1]), "+f"(o[dn_hi][2]), "+f"(o[dn_hi][3])
                            : "r"(p1_a0), "r"(p1_a1), "r"(p1_a2), "r"(p1_a3), "r"(vb0_hi), "r"(vb1_hi)
                        );
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    // Epilogue: store exact [T, Hq, S, 128] o_part + [T, Hq, S] lse_part (or direct BF16 output)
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
        if (row0_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok0) * o_s0 + static_cast<int64_t>(q_head0) * o_s1;
            if (l0 > 0.0f) {
                const float lse = m0 + logf(l0);
                float sink_sc = 1.0f;
                if (sink_mode == 1) {
                    sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head0]));
                } else if (sink_mode == 2) {
                    sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok0) * sink_s0 + q_head0]));
                }
                const float out_sc = (1.0f / l0) * v_sc * sink_sc;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][0] * out_sc);
                    o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][1] * out_sc);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = 0u;
                    o_dst[(dn << 3) + t + 1] = 0u;
                }
            }
        }
        if (row1_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
            if (l1 > 0.0f) {
                const float lse = m1 + logf(l1);
                float sink_sc = 1.0f;
                if (sink_mode == 1) {
                    sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head1]));
                } else if (sink_mode == 2) {
                    sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok1) * sink_s0 + q_head1]));
                }
                const float out_sc = (1.0f / l1) * v_sc * sink_sc;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][2] * out_sc);
                    o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][3] * out_sc);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = 0u;
                    o_dst[(dn << 3) + t + 1] = 0u;
                }
            }
        }
    }
}

// ============================================================================
// General Optimized Fallback Template (BF16 / FP8, D_MAX = 128 or 256)
//   - Covers BF16 KV (DSpark 5L!), head_dim != 128, rel_bias, tail_pages,
//     non-power-of-2 page_size, unaligned strides, q_rows > 80.
//   - Vectorized uint4/uint2 loads (16 threads/token, 1 page lookup/token),
//     power-of-2 page shift, and 16-token tile-wise online softmax.
// Grid:  (max_batch, num_kv_heads * q_row_blocks, num_splits)
// Block: 256 threads (8 warps = 8 packed (q_tok, q_head) rows per CTA)
// ============================================================================
template <bool KV_FP8, int D_MAX>
__device__ __forceinline__ void load_kv_vec_to_smem(
    const void* __restrict__ cache,
    int64_t base_off,
    int lane16,
    float* __restrict__ sm_row
) {
    if constexpr (KV_FP8 && D_MAX == 128) {
        // 16 threads x 8 FP8 (uint2 = 8 B) = 128 B = 1 full cache line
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
        // 16 threads x 16 FP8 (uint4 = 16 B) = 256 B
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
        // 16 threads x 8 BF16 (uint4 = 16 B) = 256 B (DSpark 5L BF16 KV hot path!)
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
        // !KV_FP8 && D_MAX == 256: 16 threads x 16 BF16 (2 x uint4 = 32 B)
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
    const float* __restrict__ k_descale,          // [1] or [B] or [B, Hkv] or nullptr
    int64_t kd_s0,
    const float* __restrict__ v_descale,          // [1] or [B] or [B, Hkv] or nullptr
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
    constexpr int EPL = D_MAX / 32;         // 4 for D_MAX=128, 8 for D_MAX=256
    constexpr int ELEMS_PER_T16 = D_MAX / 16; // 8 for D_MAX=128, 16 for D_MAX=256

    const int req_idx = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int kv_head = by / q_row_blocks;
    const int q_blk = by - kv_head * q_row_blocks;
    const int split_idx = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int q_end = __ldg(&cu_seqlens_q[req_idx + 1]);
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
    const int num_tiles = (seq_len - req_first_key + FB_TILE_KV - 1) / FB_TILE_KV;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int eff_splits = min(num_splits, max(1, (num_tiles + 1) >> 1));
        if (split_idx >= eff_splits) return;
        const int tiles_per_split = (num_tiles + eff_splits - 1) / eff_splits;
        my_tile_lo = split_idx * tiles_per_split;
        my_tile_hi = min(num_tiles, my_tile_lo + tiles_per_split);
    }

    if (my_tile_lo >= my_tile_hi) {
        if (split_kv && row_valid && lane == 0) {
            lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
        }
        return;
    }

    // Descale factors for FP8 KV (default 1.0f if null)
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
            q_reg[i] = bf16_to_f32(__ldg(&q[static_cast<int64_t>(q_tok) * q_s0 + static_cast<int64_t>(q_head) * q_s1 + d]));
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
    const int tail_first_page = (tail_pages > 0) ? (pow2_page ? (context_len >> page_shift) : (context_len / page_size)) : 0x7FFFFFFF;

    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;
    const uint16_t* k_bf16 = reinterpret_cast<const uint16_t*>(k_cache);
    const uint16_t* v_bf16 = reinterpret_cast<const uint16_t*>(v_cache);
    const uint8_t*  k_fp8  = reinterpret_cast<const uint8_t*>(k_cache);
    const uint8_t*  v_fp8  = reinterpret_cast<const uint8_t*>(v_cache);
    const uint16_t* tk_bf16 = reinterpret_cast<const uint16_t*>(tail_k_cache);
    const uint16_t* tv_bf16 = reinterpret_cast<const uint16_t*>(tail_v_cache);
    const uint8_t*  tk_fp8  = reinterpret_cast<const uint8_t*>(tail_k_cache);
    const uint8_t*  tv_fp8  = reinterpret_cast<const uint8_t*>(tail_v_cache);

    // Alignment guards for vectorized 64-bit / 128-bit loads (unit inner stride assumed by contract)
    constexpr uintptr_t VEC_BYTE_MASK = (KV_FP8 && D_MAX == 128) ? 7u : 15u;
    constexpr int64_t VEC_ELEM_MASK = (KV_FP8 && D_MAX == 256) ? 15 : 7;
    const bool k_vec_ok = (head_dim_qk == D_MAX)
        && ((reinterpret_cast<uintptr_t>(k_cache) & VEC_BYTE_MASK) == 0u)
        && (((k_s0 | k_s1 | k_s2) & VEC_ELEM_MASK) == 0);
    const bool v_vec_ok = (head_dim_vo == D_MAX)
        && ((reinterpret_cast<uintptr_t>(v_cache) & VEC_BYTE_MASK) == 0u)
        && (((v_s0 | v_s1 | v_s2) & VEC_ELEM_MASK) == 0);
    const bool tk_vec_ok = (tail_pages > 0) && (head_dim_qk == D_MAX)
        && ((reinterpret_cast<uintptr_t>(tail_k_cache) & VEC_BYTE_MASK) == 0u)
        && (((tk_s0 | tk_s1 | tk_s2) & VEC_ELEM_MASK) == 0);
    const bool tv_vec_ok = (tail_pages > 0) && (head_dim_vo == D_MAX)
        && ((reinterpret_cast<uintptr_t>(tail_v_cache) & VEC_BYTE_MASK) == 0u)
        && (((tv_s0 | tv_s1 | tv_s2) & VEC_ELEM_MASK) == 0);

    // 256 threads = 16 tokens x 16 threads/token (1 page lookup per thread per tile!)
    const int ld_tk = tid >> 4;     // 0..15
    const int ld_l16 = tid & 15;    // 0..15
    const int ld_d_base = ld_l16 * ELEMS_PER_T16;

    float m_val = NEG_INF;
    float l_val = 0.0f;

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = req_first_key + tile * FB_TILE_KV;
        const int tile_len = min(FB_TILE_KV, seq_len - tile_key_base);

        // Cooperative load of FB_TILE_KV x D_MAX K and V into SMEM
        float* sm_k_row = sm_k + ld_tk * D_MAX;
        float* sm_v_row = sm_v + ld_tk * D_MAX;
        if (ld_tk < tile_len) {
            const int key_pos = tile_key_base + ld_tk;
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
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tk_fp8[tk_base + d])) : bf16_to_f32(__ldg(&tk_bf16[tk_base + d])))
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
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&tv_fp8[tv_base + d])) : bf16_to_f32(__ldg(&tv_bf16[tv_base + d])))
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
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&k_fp8[k_base + d])) : bf16_to_f32(__ldg(&k_bf16[k_base + d])))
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
                            ? (KV_FP8 ? fp8_e4m3_to_f32(__ldg(&v_fp8[v_base + d])) : bf16_to_f32(__ldg(&v_bf16[v_base + d])))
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

        // Tile-wise online softmax (1 rescale of o_reg per 16 KV tokens)
        if (row_valid) {
            float scores[FB_TILE_KV];
            float tile_m = NEG_INF;
            for (int tk = 0; tk < tile_len; ++tk) {
                const int key_pos = tile_key_base + tk;
                if (key_pos < row_win_lo || key_pos > row_hi) {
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
                        score += bf16_to_f32(__ldg(&rel_bias[static_cast<int64_t>(q_tok) * rb_s0 + static_cast<int64_t>(q_head) * rb_s1 + dist]));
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
                for (int tk = 0; tk < tile_len; ++tk) {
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
        } else {
            if (lane == 0) {
                lse_part[static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1 + split_idx] = NEG_INF;
            }
        }
    } else {
        uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;
        if (l_val > 0.0f) {
            const float lse = m_val + logf(l_val);
            float sink_sc = 1.0f;
            if (sink_mode == 1) {
                sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head]));
            } else if (sink_mode == 2) {
                sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]));
            }
            const float out_sc = (1.0f / l_val) * v_sc * sink_sc;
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
// Optimized Split-KV Merge Kernel (100% ABI-compatible with v1)
//   - Parallel block reduction for max_lse and sum_w
//   - Caches normalized split weights in SMEM (up to 512 splits), skipping
//     empty splits (w == 0) without touching o_part global memory
//   - Fast 4-warp split-parallel float4 load + uint2 BF16 store path for Dvo=128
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
    int32_t sink_mode,
    int32_t window_left,
    int32_t tile_kv
) {
    const int req_idx = static_cast<int>(blockIdx.x);
    const int q_local = static_cast<int>(blockIdx.y);
    const int q_head  = static_cast<int>(blockIdx.z);
    const int tid     = static_cast<int>(threadIdx.x);
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    const int num_warps = (static_cast<int>(blockDim.x) + 31) >> 5;

    const int seq_len = __ldg(&cache_seqlens[req_idx]);
    const int q_start = __ldg(&cu_seqlens_q[req_idx]);
    const int qo_len  = __ldg(&cu_seqlens_q[req_idx + 1]) - q_start;
    if (seq_len <= 0 || q_local >= qo_len) return;

    const int context_len = seq_len - qo_len;
    const int req_first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
    const int kv_span = max(0, seq_len - req_first_key);
    const int num_tiles = (kv_span + tile_kv - 1) / tile_kv;
    const int eff_splits = min(num_splits, max(1, (num_tiles + 1) >> 1));

    const int q_tok = q_start + q_local;
    const float* lse_row = lse_part + static_cast<int64_t>(q_tok) * lp_s0 + static_cast<int64_t>(q_head) * lp_s1;
    const float* op_base = o_part + static_cast<int64_t>(q_tok) * op_s0 + static_cast<int64_t>(q_head) * op_s1;
    uint16_t* o_dst = output + static_cast<int64_t>(q_tok) * o_s0 + static_cast<int64_t>(q_head) * o_s1;

    __shared__ float sm_w[MERGE_MAX_CACHED_SPLITS];
    __shared__ float sm_red[32];
    __shared__ float4 sm_acc[4][32];

    // 1. Parallel max_lse across all splits
    float t_max = NEG_INF;
    for (int s = tid; s < eff_splits; s += static_cast<int>(blockDim.x)) {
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

    if (max_lse <= NEG_INF * 0.5f) {
        for (int d = tid; d < head_dim_vo; d += static_cast<int>(blockDim.x)) o_dst[d] = 0u;
        return;
    }

    // 2. Parallel exp(lse - max_lse), SMEM weight cache, and sum_w reduction
    float t_sum = 0.0f;
    for (int s = tid; s < eff_splits; s += static_cast<int>(blockDim.x)) {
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
    float sink_sc = 1.0f;
    if (sink_mode == 1) {
        sink_sc = apply_sink_scale(final_lse, __ldg(&sinks[q_head]));
    } else if (sink_mode == 2) {
        sink_sc = apply_sink_scale(final_lse, __ldg(&sinks[static_cast<int64_t>(q_tok) * sink_s0 + q_head]));
    }
    const float scale = sink_sc / sum_w;

    // 3. Vectorized 4-warp split-parallel path for Dvo == 128 (4x MLP, float4 loads, uint2 BF16 store)
    const bool fast_d128 = (head_dim_vo == 128)
        && (static_cast<int>(blockDim.x) == 128)
        && ((reinterpret_cast<uintptr_t>(op_base) & 15u) == 0u)
        && ((op_s2 & 3) == 0)
        && ((reinterpret_cast<uintptr_t>(o_dst) & 7u) == 0u);

    if (fast_d128) {
        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const int d4 = lane << 2;
        for (int s = warp; s < eff_splits; s += 4) {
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

    // 4. General path for arbitrary head_dim_vo or unaligned strides (still uses SMEM weight cache)
    for (int d = tid; d < head_dim_vo; d += static_cast<int>(blockDim.x)) {
        float acc = 0.0f;
        for (int s = 0; s < eff_splits; ++s) {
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
        o_dst[d] = f32_to_bf16(acc * scale);
    }
}


// === Native BF16/FP8 Tensor-Core Split-KV with tail_pages (DSpark 5L) ===
__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float a, float b) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&b2);
}


template <bool KV_FP8>
__device__ __forceinline__ void paged_decode_sm89_tc_tail_impl(
    const uint16_t* __restrict__ q,
    int64_t q_s0, int64_t q_s1,
    const void* __restrict__ k_cache,
    int64_t k_s0, int64_t k_s1, int64_t k_s2,
    const void* __restrict__ v_cache,
    int64_t v_s0, int64_t v_s1, int64_t v_s2,
    const int32_t* __restrict__ page_table,
    int64_t pt_s0,
    const int32_t* __restrict__ cache_seqlens,
    const int32_t* __restrict__ cu_seqlens_q,
    uint16_t* __restrict__ output,
    int64_t o_s0, int64_t o_s1,
    float* __restrict__ o_part,
    int64_t op_s0, int64_t op_s1, int64_t op_s2,
    float* __restrict__ lse_part,
    int64_t lp_s0, int64_t lp_s1,
    const float* __restrict__ sinks,
    int64_t sink_s0,
    const float* __restrict__ k_descale,
    int64_t kd_s0,
    const float* __restrict__ v_descale,
    int64_t vd_s0,
    const void* __restrict__ tail_k_cache,
    int64_t tk_s0, int64_t tk_s1, int64_t tk_s2,
    const void* __restrict__ tail_v_cache,
    int64_t tv_s0, int64_t tv_s1, int64_t tv_s2,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t page_size,
    int32_t window_left,
    int32_t causal,
    int32_t split_kv,
    int32_t sink_mode,
    int32_t descale_mode,
    int32_t tail_pages,
    float softmax_scale
) {
    const int req_idx    = static_cast<int>(blockIdx.x);
    const int kv_head    = static_cast<int>(blockIdx.y);
    const int split_idx  = static_cast<int>(blockIdx.z);
    const int num_splits = static_cast<int>(gridDim.z);

    const int tid   = static_cast<int>(threadIdx.x);
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t_idx = lane & 3;
    const int t     = t_idx << 1;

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

    const int context_len = seq_len - qo_len;
    const int q_pos0  = context_len + q_local0;
    const int row0_hi = causal ? q_pos0 : (seq_len - 1);
    const int row0_lo = (window_left >= 0) ? max(0, q_pos0 - window_left) : 0;

    const int q_pos1  = context_len + q_local1;
    const int row1_hi = causal ? q_pos1 : (seq_len - 1);
    const int row1_lo = (window_left >= 0) ? max(0, q_pos1 - window_left) : 0;

    const int req_first_key = (window_left >= 0) ? max(0, context_len - window_left) : 0;
    const int num_tiles = (seq_len - req_first_key + TC_TILE_KV - 1) / TC_TILE_KV;
    int my_tile_lo = 0;
    int my_tile_hi = num_tiles;
    if (split_kv) {
        const int eff_splits = min(num_splits, max(1, (num_tiles + 1) >> 1));
        if (split_idx >= eff_splits) return;
        const int tiles_per_split = (num_tiles + eff_splits - 1) / eff_splits;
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
                for (int dn = 0; dn < 16; ++dn) { o_dst0[dn * 8 + t] = 0u; o_dst0[dn * 8 + t + 1] = 0u; }
            }
            if (row1_valid) {
                uint16_t* o_dst1 = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) { o_dst1[dn * 8 + t] = 0u; o_dst1[dn * 8 + t + 1] = 0u; }
            }
        }
        return;
    }

    float k_sc = 1.0f, v_sc = 1.0f;
    if constexpr (KV_FP8) {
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

    // Load Q[16, 128] once into warp registers (FP16 for KV_FP8, native BF16 for !KV_FP8!)
    uint32_t q_frag[8][4];
    if (warp_active) {
        const uint16_t* q_ptr0 = q + static_cast<int64_t>(q_tok0) * q_s0 + static_cast<int64_t>(q_head0) * q_s1;
        const uint16_t* q_ptr1 = q + static_cast<int64_t>(q_tok1) * q_s0 + static_cast<int64_t>(q_head1) * q_s1;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int d0 = ks * 16 + t;
            const int d1 = ks * 16 + 8 + t;
            if (row0_valid) {
                uint16_t a = __ldg(&q_ptr0[d0]), b = __ldg(&q_ptr0[d0 + 1]);
                uint16_t c = __ldg(&q_ptr0[d1]), d = __ldg(&q_ptr0[d1 + 1]);
                if constexpr (KV_FP8) {
                    q_frag[ks][0] = bf16_pair_to_f16x2_u32(a, b);
                    q_frag[ks][2] = bf16_pair_to_f16x2_u32(c, d);
                } else {
                    q_frag[ks][0] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
                    q_frag[ks][2] = static_cast<uint32_t>(c) | (static_cast<uint32_t>(d) << 16);
                }
            } else {
                q_frag[ks][0] = 0u; q_frag[ks][2] = 0u;
            }
            if (row1_valid) {
                uint16_t a = __ldg(&q_ptr1[d0]), b = __ldg(&q_ptr1[d0 + 1]);
                uint16_t c = __ldg(&q_ptr1[d1]), d = __ldg(&q_ptr1[d1 + 1]);
                if constexpr (KV_FP8) {
                    q_frag[ks][1] = bf16_pair_to_f16x2_u32(a, b);
                    q_frag[ks][3] = bf16_pair_to_f16x2_u32(c, d);
                } else {
                    q_frag[ks][1] = static_cast<uint32_t>(a) | (static_cast<uint32_t>(b) << 16);
                    q_frag[ks][3] = static_cast<uint32_t>(c) | (static_cast<uint32_t>(d) << 16);
                }
            } else {
                q_frag[ks][1] = 0u; q_frag[ks][3] = 0u;
            }
        }
    }

    float o[16][4];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) { o[dn][0] = 0.0f; o[dn][1] = 0.0f; o[dn][2] = 0.0f; o[dn][3] = 0.0f; }
    float m0 = NEG_INF, l0 = 0.0f;
    float m1 = NEG_INF, l1 = 0.0f;

    // 16 KiB SMEM: 32 tokens x 16 uint4 (128 half/bf16 elems = 256 B/token) for K and V
    alignas(16) __shared__ uint4 sm_k[TC_TILE_KV][16];
    alignas(16) __shared__ uint4 sm_v[TC_TILE_KV][16];

    const int page_shift = __ffs(page_size) - 1;
    const int page_mask  = page_size - 1;
    const int tail_first_page = (tail_pages > 0) ? (context_len >> page_shift) : 0x7FFFFFFF;
    const int32_t* pt_row = page_table + static_cast<int64_t>(req_idx) * pt_s0;

    const int64_t k_head_off  = static_cast<int64_t>(kv_head) * k_s2;
    const int64_t v_head_off  = static_cast<int64_t>(kv_head) * v_s2;
    const int64_t tk_head_off = static_cast<int64_t>(kv_head) * tk_s2;
    const int64_t tv_head_off = static_cast<int64_t>(kv_head) * tv_s2;

    const int k_row_off = (lane & 7) + ((lane >> 4) << 3);
    const int k_col_off = (lane >> 3) & 1;
    const int v_row_off = lane & 15;
    const int v_col_off = (lane >> 4) & 1;

    for (int tile = my_tile_lo; tile < my_tile_hi; ++tile) {
        const int tile_key_base = req_first_key + tile * TC_TILE_KV;
        const int tile_len = min(TC_TILE_KV, seq_len - tile_key_base);

        if constexpr (KV_FP8) {
            const uint8_t* k_fp8  = reinterpret_cast<const uint8_t*>(k_cache);
            const uint8_t* v_fp8  = reinterpret_cast<const uint8_t*>(v_cache);
            const uint8_t* tk_fp8 = reinterpret_cast<const uint8_t*>(tail_k_cache);
            const uint8_t* tv_fp8 = reinterpret_cast<const uint8_t*>(tail_v_cache);

            // 256 FP8 uint4 chunks (32 tokens x 8 chunks) across 160 threads
            const int idx0 = tid;
            const int tk0  = idx0 >> 3;
            const int dc0  = idx0 & 7;
            const int idx1 = tid + TC_THREADS;
            const int tk1  = idx1 >> 3;
            const int dc1  = idx1 & 7;

            uint4 k_raw0 = make_uint4(0u, 0u, 0u, 0u), v_raw0 = make_uint4(0u, 0u, 0u, 0u);
            if (tk0 < tile_len) {
                const int kp = tile_key_base + tk0;
                const int lp = kp >> page_shift;
                const int po = kp & page_mask;
                if (tail_pages > 0 && lp >= tail_first_page) {
                    const int64_t tp = static_cast<int64_t>(req_idx) * tail_pages + (lp - tail_first_page);
                    k_raw0 = __ldg(reinterpret_cast<const uint4*>(tk_fp8 + tp * tk_s0 + static_cast<int64_t>(po) * tk_s1 + tk_head_off + (dc0 << 4)));
                    v_raw0 = __ldg(reinterpret_cast<const uint4*>(tv_fp8 + tp * tv_s0 + static_cast<int64_t>(po) * tv_s1 + tv_head_off + (dc0 << 4)));
                } else {
                    const int64_t pp = static_cast<int64_t>(__ldg(&pt_row[lp]));
                    k_raw0 = __ldg(reinterpret_cast<const uint4*>(k_fp8 + pp * k_s0 + static_cast<int64_t>(po) * k_s1 + k_head_off + (dc0 << 4)));
                    v_raw0 = __ldg(reinterpret_cast<const uint4*>(v_fp8 + pp * v_s0 + static_cast<int64_t>(po) * v_s1 + v_head_off + (dc0 << 4)));
                }
            }
            uint4 k_raw1 = make_uint4(0u, 0u, 0u, 0u), v_raw1 = make_uint4(0u, 0u, 0u, 0u);
            if (idx1 < 256 && tk1 < tile_len) {
                const int kp = tile_key_base + tk1;
                const int lp = kp >> page_shift;
                const int po = kp & page_mask;
                if (tail_pages > 0 && lp >= tail_first_page) {
                    const int64_t tp = static_cast<int64_t>(req_idx) * tail_pages + (lp - tail_first_page);
                    k_raw1 = __ldg(reinterpret_cast<const uint4*>(tk_fp8 + tp * tk_s0 + static_cast<int64_t>(po) * tk_s1 + tk_head_off + (dc1 << 4)));
                    v_raw1 = __ldg(reinterpret_cast<const uint4*>(tv_fp8 + tp * tv_s0 + static_cast<int64_t>(po) * tv_s1 + tv_head_off + (dc1 << 4)));
                } else {
                    const int64_t pp = static_cast<int64_t>(__ldg(&pt_row[lp]));
                    k_raw1 = __ldg(reinterpret_cast<const uint4*>(k_fp8 + pp * k_s0 + static_cast<int64_t>(po) * k_s1 + k_head_off + (dc1 << 4)));
                    v_raw1 = __ldg(reinterpret_cast<const uint4*>(v_fp8 + pp * v_s0 + static_cast<int64_t>(po) * v_s1 + v_head_off + (dc1 << 4)));
                }
            }
            uint4 lo, hi;
            const int sw0 = tk0 & 7;
            fp8x16_to_f16x8x2(k_raw0, lo, hi);
            sm_k[tk0][(dc0 << 1) ^ sw0] = lo; sm_k[tk0][((dc0 << 1) + 1) ^ sw0] = hi;
            fp8x16_to_f16x8x2(v_raw0, lo, hi);
            sm_v[tk0][(dc0 << 1) ^ sw0] = lo; sm_v[tk0][((dc0 << 1) + 1) ^ sw0] = hi;
            if (idx1 < 256) {
                const int sw1 = tk1 & 7;
                fp8x16_to_f16x8x2(k_raw1, lo, hi);
                sm_k[tk1][(dc1 << 1) ^ sw1] = lo; sm_k[tk1][((dc1 << 1) + 1) ^ sw1] = hi;
                fp8x16_to_f16x8x2(v_raw1, lo, hi);
                sm_v[tk1][(dc1 << 1) ^ sw1] = lo; sm_v[tk1][((dc1 << 1) + 1) ^ sw1] = hi;
            }
        } else {
            // Native BF16 KV: 32 tokens x 16 uint4 (8 BF16 = 16 B each, 16 threads/tok = 256 B) = 512 chunks across 160 threads!
            const uint16_t* k_bf16  = reinterpret_cast<const uint16_t*>(k_cache);
            const uint16_t* v_bf16  = reinterpret_cast<const uint16_t*>(v_cache);
            const uint16_t* tk_bf16 = reinterpret_cast<const uint16_t*>(tail_k_cache);
            const uint16_t* tv_bf16 = reinterpret_cast<const uint16_t*>(tail_v_cache);

            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int idx = tid + iter * TC_THREADS;
                if (idx < 512) {
                    const int tk = idx >> 4;   // 0..31
                    const int c16 = idx & 15;  // 0..15 (each is 8 BF16 = 16 B)
                    uint4 kr = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vr = make_uint4(0u, 0u, 0u, 0u);
                    if (tk < tile_len) {
                        const int kp = tile_key_base + tk;
                        const int lp = kp >> page_shift;
                        const int po = kp & page_mask;
                        if (tail_pages > 0 && lp >= tail_first_page) {
                            const int64_t tp = static_cast<int64_t>(req_idx) * tail_pages + (lp - tail_first_page);
                            kr = __ldg(reinterpret_cast<const uint4*>(tk_bf16 + tp * tk_s0 + static_cast<int64_t>(po) * tk_s1 + tk_head_off + (c16 << 3)));
                            vr = __ldg(reinterpret_cast<const uint4*>(tv_bf16 + tp * tv_s0 + static_cast<int64_t>(po) * tv_s1 + tv_head_off + (c16 << 3)));
                        } else {
                            const int64_t pp = static_cast<int64_t>(__ldg(&pt_row[lp]));
                            kr = __ldg(reinterpret_cast<const uint4*>(k_bf16 + pp * k_s0 + static_cast<int64_t>(po) * k_s1 + k_head_off + (c16 << 3)));
                            vr = __ldg(reinterpret_cast<const uint4*>(v_bf16 + pp * v_s0 + static_cast<int64_t>(po) * v_s1 + v_head_off + (c16 << 3)));
                        }
                    }
                    sm_k[tk][c16 ^ (tk & 7)] = kr;
                    sm_v[tk][c16 ^ (tk & 7)] = vr;
                }
            }
        }
        __syncthreads();

        if (warp_active) {
            float s[4][4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) { s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f; }

            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const uint32_t a0 = q_frag[ks][0], a1 = q_frag[ks][1], a2 = q_frag[ks][2], a3 = q_frag[ks][3];
                const int col8 = (ks << 1) + k_col_off;
                #pragma unroll
                for (int half_k = 0; half_k < 2; ++half_k) {
                    const int k_row = half_k * 16 + k_row_off;
                    const uint32_t sm_addr = static_cast<uint32_t>(
                        __cvta_generic_to_shared(&sm_k[k_row][col8 ^ (k_row & 7)])
                    );
                    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                 : "=r"(b0_lo), "=r"(b1_lo), "=r"(b0_hi), "=r"(b1_hi) : "r"(sm_addr));
                    const int s0 = half_k * 2;
                    const int s1 = s0 + 1;
                    if constexpr (KV_FP8) {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(s[s0][0]), "+f"(s[s0][1]), "+f"(s[s0][2]), "+f"(s[s0][3])
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(s[s1][0]), "+f"(s[s1][1]), "+f"(s[s1][2]), "+f"(s[s1][3])
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
                    } else {
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(s[s0][0]), "+f"(s[s0][1]), "+f"(s[s0][2]), "+f"(s[s0][3])
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_lo), "r"(b1_lo));
                        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                     : "+f"(s[s1][0]), "+f"(s[s1][1]), "+f"(s[s1][2]), "+f"(s[s1][3])
                                     : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0_hi), "r"(b1_hi));
                    }
                }
            }

            float tile_m0 = NEG_INF, tile_m1 = NEG_INF;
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
                float tile_l0 = 0.0f, tile_l1 = 0.0f;
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    s[nt][0] = (s[nt][0] > NEG_INF * 0.5f) ? exp2f((s[nt][0] - m0_new) * LOG2E) : 0.0f;
                    s[nt][1] = (s[nt][1] > NEG_INF * 0.5f) ? exp2f((s[nt][1] - m0_new) * LOG2E) : 0.0f;
                    s[nt][2] = (s[nt][2] > NEG_INF * 0.5f) ? exp2f((s[nt][2] - m1_new) * LOG2E) : 0.0f;
                    s[nt][3] = (s[nt][3] > NEG_INF * 0.5f) ? exp2f((s[nt][3] - m1_new) * LOG2E) : 0.0f;
                    tile_l0 += s[nt][0] + s[nt][1];
                    tile_l1 += s[nt][2] + s[nt][3];
                }
                uint32_t p0_a0, p0_a1, p0_a2, p0_a3, p1_a0, p1_a1, p1_a2, p1_a3;
                if constexpr (KV_FP8) {
                    __half2 h;
                    h = __floats2half2_rn(s[0][0], s[0][1]); p0_a0 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[0][2], s[0][3]); p0_a1 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[1][0], s[1][1]); p0_a2 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[1][2], s[1][3]); p0_a3 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[2][0], s[2][1]); p1_a0 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[2][2], s[2][3]); p1_a1 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[3][0], s[3][1]); p1_a2 = *reinterpret_cast<const uint32_t*>(&h);
                    h = __floats2half2_rn(s[3][2], s[3][3]); p1_a3 = *reinterpret_cast<const uint32_t*>(&h);
                } else {
                    p0_a0 = f32x2_to_bf16x2_u32(s[0][0], s[0][1]);
                    p0_a1 = f32x2_to_bf16x2_u32(s[0][2], s[0][3]);
                    p0_a2 = f32x2_to_bf16x2_u32(s[1][0], s[1][1]);
                    p0_a3 = f32x2_to_bf16x2_u32(s[1][2], s[1][3]);
                    p1_a0 = f32x2_to_bf16x2_u32(s[2][0], s[2][1]);
                    p1_a1 = f32x2_to_bf16x2_u32(s[2][2], s[2][3]);
                    p1_a2 = f32x2_to_bf16x2_u32(s[3][0], s[3][1]);
                    p1_a3 = f32x2_to_bf16x2_u32(s[3][2], s[3][3]);
                }
                tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 1);
                tile_l0 += __shfl_xor_sync(0xFFFFFFFFu, tile_l0, 2);
                tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 1);
                tile_l1 += __shfl_xor_sync(0xFFFFFFFFu, tile_l1, 2);
                l0 = l0 * alpha0 + tile_l0;
                l1 = l1 * alpha1 + tile_l1;
                m0 = m0_new; m1 = m1_new;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o[dn][0] *= alpha0; o[dn][1] *= alpha0;
                    o[dn][2] *= alpha1; o[dn][3] *= alpha1;
                }
                #pragma unroll
                for (int dn_pair = 0; dn_pair < 8; ++dn_pair) {
                    const int col8  = (dn_pair << 1) + v_col_off;
                    const int dn_lo = dn_pair << 1;
                    const int dn_hi = dn_lo + 1;
                    #pragma unroll
                    for (int hk = 0; hk < 2; ++hk) {
                        const int v_row = hk * 16 + v_row_off;
                        const uint32_t sm_addr = static_cast<uint32_t>(
                            __cvta_generic_to_shared(&sm_v[v_row][col8 ^ (v_row & 7)])
                        );
                        uint32_t vb0_lo, vb1_lo, vb0_hi, vb1_hi;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                                     : "=r"(vb0_lo), "=r"(vb1_lo), "=r"(vb0_hi), "=r"(vb1_hi) : "r"(sm_addr));
                        const uint32_t pa0 = (hk == 0) ? p0_a0 : p1_a0;
                        const uint32_t pa1 = (hk == 0) ? p0_a1 : p1_a1;
                        const uint32_t pa2 = (hk == 0) ? p0_a2 : p1_a2;
                        const uint32_t pa3 = (hk == 0) ? p0_a3 : p1_a3;
                        if constexpr (KV_FP8) {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(o[dn_lo][0]), "+f"(o[dn_lo][1]), "+f"(o[dn_lo][2]), "+f"(o[dn_lo][3])
                                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0_lo), "r"(vb1_lo));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(o[dn_hi][0]), "+f"(o[dn_hi][1]), "+f"(o[dn_hi][2]), "+f"(o[dn_hi][3])
                                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0_hi), "r"(vb1_hi));
                        } else {
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(o[dn_lo][0]), "+f"(o[dn_lo][1]), "+f"(o[dn_lo][2]), "+f"(o[dn_lo][3])
                                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0_lo), "r"(vb1_lo));
                            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                                         : "+f"(o[dn_hi][0]), "+f"(o[dn_hi][1]), "+f"(o[dn_hi][2]), "+f"(o[dn_hi][3])
                                         : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(vb0_hi), "r"(vb1_hi));
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!warp_active) return;

    if (split_kv) {
        if (row0_valid) {
            if (l0 > 0.0f) {
                const float inv_l_v = (1.0f / l0) * v_sc;
                const float lse = m0 + logf(l0);
                float* op_dst = o_part + static_cast<int64_t>(q_tok0) * op_s0 + static_cast<int64_t>(q_head0) * op_s1 + static_cast<int64_t>(split_idx) * op_s2;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    op_dst[(dn << 3) + t]     = o[dn][0] * inv_l_v;
                    op_dst[(dn << 3) + t + 1] = o[dn][1] * inv_l_v;
                }
                if (t_idx == 0) lse_part[static_cast<int64_t>(q_tok0) * lp_s0 + static_cast<int64_t>(q_head0) * lp_s1 + split_idx] = lse;
            } else if (t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok0) * lp_s0 + static_cast<int64_t>(q_head0) * lp_s1 + split_idx] = NEG_INF;
            }
        }
        if (row1_valid) {
            if (l1 > 0.0f) {
                const float inv_l_v = (1.0f / l1) * v_sc;
                const float lse = m1 + logf(l1);
                float* op_dst = o_part + static_cast<int64_t>(q_tok1) * op_s0 + static_cast<int64_t>(q_head1) * op_s1 + static_cast<int64_t>(split_idx) * op_s2;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    op_dst[(dn << 3) + t]     = o[dn][2] * inv_l_v;
                    op_dst[(dn << 3) + t + 1] = o[dn][3] * inv_l_v;
                }
                if (t_idx == 0) lse_part[static_cast<int64_t>(q_tok1) * lp_s0 + static_cast<int64_t>(q_head1) * lp_s1 + split_idx] = lse;
            } else if (t_idx == 0) {
                lse_part[static_cast<int64_t>(q_tok1) * lp_s0 + static_cast<int64_t>(q_head1) * lp_s1 + split_idx] = NEG_INF;
            }
        }
    } else {
        if (row0_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok0) * o_s0 + static_cast<int64_t>(q_head0) * o_s1;
            if (l0 > 0.0f) {
                const float lse = m0 + logf(l0);
                float sink_sc = 1.0f;
                if (sink_mode == 1) sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head0]));
                else if (sink_mode == 2) sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok0) * sink_s0 + q_head0]));
                const float out_sc = (1.0f / l0) * v_sc * sink_sc;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][0] * out_sc);
                    o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][1] * out_sc);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) { o_dst[(dn << 3) + t] = 0u; o_dst[(dn << 3) + t + 1] = 0u; }
            }
        }
        if (row1_valid) {
            uint16_t* o_dst = output + static_cast<int64_t>(q_tok1) * o_s0 + static_cast<int64_t>(q_head1) * o_s1;
            if (l1 > 0.0f) {
                const float lse = m1 + logf(l1);
                float sink_sc = 1.0f;
                if (sink_mode == 1) sink_sc = apply_sink_scale(lse, __ldg(&sinks[q_head1]));
                else if (sink_mode == 2) sink_sc = apply_sink_scale(lse, __ldg(&sinks[static_cast<int64_t>(q_tok1) * sink_s0 + q_head1]));
                const float out_sc = (1.0f / l1) * v_sc * sink_sc;
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    o_dst[(dn << 3) + t]     = f32_to_bf16(o[dn][2] * out_sc);
                    o_dst[(dn << 3) + t + 1] = f32_to_bf16(o[dn][3] * out_sc);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) { o_dst[(dn << 3) + t] = 0u; o_dst[(dn << 3) + t + 1] = 0u; }
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(TC_THREADS, 2) paged_decode_sm89_fp8_tc_tail_split(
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
    (void)rel_bias; (void)rb_s0; (void)rb_s1; (void)rb_extent;
    (void)head_dim_qk; (void)head_dim_vo; (void)q_row_blocks;
    paged_decode_sm89_tc_tail_impl<true>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1,
        sinks, sink_s0, k_descale, kd_s0, v_descale, vd_s0,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, page_size, window_left, causal, split_kv,
        sink_mode, descale_mode, tail_pages, softmax_scale
    );
}

extern "C" __global__ void __launch_bounds__(TC_THREADS, 2) paged_decode_sm89_bf16_tc_tail_split(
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
    (void)rel_bias; (void)rb_s0; (void)rb_s1; (void)rb_extent;
    (void)head_dim_qk; (void)head_dim_vo; (void)q_row_blocks;
    paged_decode_sm89_tc_tail_impl<false>(
        q, q_s0, q_s1, k_cache, k_s0, k_s1, k_s2, v_cache, v_s0, v_s1, v_s2,
        page_table, pt_s0, cache_seqlens, cu_seqlens_q, output, o_s0, o_s1,
        o_part, op_s0, op_s1, op_s2, lse_part, lp_s0, lp_s1,
        sinks, sink_s0, k_descale, kd_s0, v_descale, vd_s0,
        tail_k_cache, tk_s0, tk_s1, tk_s2, tail_v_cache, tv_s0, tv_s1, tv_s2,
        num_q_heads, num_kv_heads, page_size, window_left, causal, split_kv,
        sink_mode, descale_mode, tail_pages, softmax_scale
    );
}
