// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) Unrotated Plain8 (INT8, rot_in=1)
// Kernels for lm_head, Fused lm_head -> Exact Top-16 Shortlist (DFlash2),
// and 5-Layer DFlash2 Drafter Linear Projections.
//
// Unified MMA-aligned SoA weight layout (ZERO Hadamard rotation, ZERO sign_bits):
//   - w_packed: [N/16, K/128, 4(k_sub), 4(word), 32(lane)] uint32
//   - s_packed: [N/16, scale_num_kb, 16] float16
//       * block-128 (g128): scale_num_kb = K/128
//       * per-row  (row):   scale_num_kb = 1
//
// Implemented SM89 Kernels (ALL 0 bytes stack, 0 spill stores, 0 spill loads):
//   1. plain8_repack_sm89                  — row-major int8 + f16 -> MMA SoA
//   2. plain8_quantize_repack_bf16_sm89    — fused online BF16 -> MMA SoA (g128/row)
//   3. plain8_prep_f16_sm89                — unrotated BF16 -> safe FP16 + scale
//   4. plain8_prep_int8_sm89               — unrotated BF16 -> dynamic g128 INT8
//   5. plain8_decode_tc_w8a16_sm89         — Swap-AB FP16 TC GEMV (M=1..8, split_k)
//   6. plain8_gemm_w8a8_m32n64_sm89        — 2-stage async m16n8k32 (BM=32, BN=64)
//   7. plain8_gemm_w8a8_m64n64_sm89        — 3-stage async m16n8k32 (BM=64, BN=64)
//   8. plain8_gemm_w8a8_m64n128_sm89       — 3-stage async m16n8k32 (BM=64, BN=128)
//   9. hx_plain8_lmhead_topk16_w8a16_sm89  — Fused lm_head -> exact top-16 (M=1..8)
//  10. hx_plain8_lmhead_topk16_w8a8_sm89   — Fused lm_head -> exact top-16 (M>=9)
//  11. hx_plain8_topk16_merge_sm89         — Exact rank-local top-16 final merge
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

static constexpr uint32_t MAGIC_I32_BITS = 0x4B400000u; // 1.5 * 2^23 = 12582912.0f
static constexpr float FP16_MIN_SUBNORMAL = 5.960464477539063e-8f; // 2^-24
static constexpr float FP16_MAX_VAL = 65504.0f;
static constexpr int32_t TOPK_SENTINEL_ID = 0x7FFFFFFF;

// ============================================================================
// Low-Level PTX & Bit-Manipulation Primitives (SM89, Zero Spills)
// ============================================================================

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint32_t ld_nc_evict_u32(const uint32_t* ptr, uint64_t policy) {
    uint32_t v;
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;"
        : "=r"(v)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ void cp_async_cg_16_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int32_t live
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .u32 n;\n\t"
        "setp.ne.b32 p, %2, 0;\n\t"
        "selp.u32 n, 16, 0, p;\n\t"
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16, n;\n\t"
        "}\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(live));
}

__device__ __forceinline__ void cp_async_cg_16_evict_zfill(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy, int32_t live
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .u32 n;\n\t"
        "setp.ne.b32 p, %3, 0;\n\t"
        "selp.u32 n, 16, 0, p;\n\t"
        "cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], 16, n, %2;\n\t"
        "}\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy), "r"(live));
}

__device__ __forceinline__ void cp_async_ca_4_zfill(
    uint32_t smem_addr, const void* gmem_ptr, int32_t live
) {
    asm volatile(
        "{\n\t"
        ".reg .pred p;\n\t"
        ".reg .u32 n;\n\t"
        "setp.ne.b32 p, %2, 0;\n\t"
        "selp.u32 n, 4, 0, p;\n\t"
        "cp.async.ca.shared.global [%0], [%1], 4, n;\n\t"
        "}\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(live));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void fence_acq_rel_gpu() {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* addr, uint32_t val) {
    uint32_t old;
    asm volatile(
        "atom.add.acq_rel.gpu.global.u32 %0, [%1], %2;\n"
        : "=r"(old)
        : "l"(addr), "r"(val)
        : "memory");
    return old;
}

__device__ __forceinline__ float2 ldcg_f32x2(const float2* ptr) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ bool cta_arrive_and_is_last(
    uint32_t* flag_ptr, uint32_t target_count, int tid, int& s_is_last
) {
    fence_acq_rel_gpu();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = atomic_add_acq_rel_gpu_u32(flag_ptr, 1u);
        s_is_last = (old == (target_count - 1u)) ? 1 : 0;
    }
    __syncthreads();
    if (!s_is_last) return false;
    fence_acq_rel_gpu();
    return true;
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void mma_int8_s32_m16n8k32(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    int32_t c0, int32_t c1, int32_t c2, int32_t c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(c0), "r"(c1), "r"(c2), "r"(c3));
}

__device__ __forceinline__ void mma_f16_f32_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ float a8_magic_promote(float acc, int32_t magic_bits, float scale) {
    float out;
    asm("{\n\t"
        ".reg .f32 t;\n\t"
        "mov.b32 t, %2;\n\t"
        "sub.rn.f32 t, t, 0f4B400000;\n\t"
        "fma.rn.f32 %0, t, %3, %1;\n\t"
        "}"
        : "=f"(out)
        : "f"(acc), "r"(magic_bits), "f"(scale));
    return out;
}

__device__ __forceinline__ uint32_t f32x4_to_s8x4_magic(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    uint32_t out;
    asm("{\n\t"
        ".reg .f32 a, b, c, d;\n\t"
        ".reg .b32 m, p, q;\n\t"
        "mov.b32 m, 0x4B400000;\n\t"
        "fma.rn.f32 a, %1, %5, m;\n\t"
        "fma.rn.f32 b, %2, %5, m;\n\t"
        "fma.rn.f32 c, %3, %5, m;\n\t"
        "fma.rn.f32 d, %4, %5, m;\n\t"
        "prmt.b32 p, a, b, 0x0040;\n\t"
        "prmt.b32 q, c, d, 0x0040;\n\t"
        "prmt.b32 %0, p, q, 0x5410;\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3), "f"(inv_scale));
    return out;
}

__device__ __forceinline__ uint32_t f32x4_to_s8x4_clamped(
    float v0, float v1, float v2, float v3, float inv_scale
) {
    float c0 = fminf(fmaxf(v0 * inv_scale, -127.0f), 127.0f);
    float c1 = fminf(fmaxf(v1 * inv_scale, -127.0f), 127.0f);
    float c2 = fminf(fmaxf(v2 * inv_scale, -127.0f), 127.0f);
    float c3 = fminf(fmaxf(v3 * inv_scale, -127.0f), 127.0f);
    return f32x4_to_s8x4_magic(c0, c1, c2, c3, 1.0f);
}

// Exact int8x4 ([-128..127]) -> 2x fp16x2 via 0x6400 magic bias (5 ops, bit-exact for all 256 values!)
__device__ __forceinline__ void s8x4_to_f16x2_pair(
    uint32_t w, uint32_t& h_lo, uint32_t& h_hi
) {
    uint32_t x = w ^ 0x80808080u;
    uint32_t lo_b = __byte_perm(x, 0x64006400u, 0x5150u);
    uint32_t hi_b = __byte_perm(x, 0x64006400u, 0x5352u);
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h_lo) : "r"(lo_b), "r"(0x64806480u));
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(h_hi) : "r"(hi_b), "r"(0x64806480u));
}

__device__ __forceinline__ uint32_t f32_pair_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t f32_pair_to_f16x2_u32(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint16_t f32_to_f16_u16(float x) {
    __half h = __float2half_rn(x);
    return *reinterpret_cast<const uint16_t*>(&h);
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

template <int GROUP_M>
__device__ __forceinline__ void swizzle_cta_mn(
    int& bm_idx, int& bn_idx, int grid_m, int grid_n
) {
    int linear = blockIdx.y * grid_n + blockIdx.x;
    int group_size = GROUP_M * grid_n;
    int group_id = linear / group_size;
    int first_m = group_id * GROUP_M;
    int rem = linear - group_id * group_size;
    int gm = min(GROUP_M, grid_m - first_m);
    bm_idx = first_m + (rem % gm);
    bn_idx = rem / gm;
}

// Strict total order for top-16 selection:
//   - Larger finite float wins;
//   - NaN never beats non-NaN;
//   - Equal floats break ties deterministically by smaller token ID.
__device__ __forceinline__ bool topk_better(float va, int32_t ida, float vb, int32_t idb) {
    if (va > vb) return true;
    if (va < vb) return false;
    bool a_nan = isnan(va);
    bool b_nan = isnan(vb);
    if (a_nan) return false;
    if (b_nan) return true;
    return ida < idb;
}

// Half-warp (16-lane) exact minimum finder across 16 top-k slots.
// Tie-breaks identical (val, id) pairs by lane index r so all 16 lanes agree on min_r!
__device__ __forceinline__ void halfwarp_find_min16(
    float my_v, int32_t my_id, int my_r, uint32_t hw_mask,
    float& min_v, int32_t& min_id, int& min_r
) {
    min_v = my_v;
    min_id = my_id;
    min_r = my_r;
    #pragma unroll
    for (int offset = 8; offset >= 1; offset >>= 1) {
        float ov = __shfl_xor_sync(hw_mask, min_v, offset);
        int32_t oid = __shfl_xor_sync(hw_mask, min_id, offset);
        int or_ = __shfl_xor_sync(hw_mask, min_r, offset);
        bool cur_better = topk_better(min_v, min_id, ov, oid)
            || (!topk_better(ov, oid, min_v, min_id) && (min_r < or_));
        if (cur_better) {
            min_v = ov;
            min_id = oid;
            min_r = or_;
        }
    }
}

__device__ __forceinline__ float apply_logit_transform(
    float raw_val, float multiplier, float softcap
) {
    float v = raw_val * multiplier;
    if (softcap > 0.0f) {
        v = tanhf(v / softcap) * softcap;
    }
    return v;
}

// ============================================================================
// 1. Plain8 Weight Repack & Fused Online BF16 -> Plain8 Quantize+Repack
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 4) void plain8_repack_sm89(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ scale_f16,
    uint32_t* __restrict__ w_packed,
    uint16_t* __restrict__ s_packed,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb
) {
    const int n16 = N >> 4;
    const int num_kb = K >> 7;
    const int64_t total_warps = static_cast<int64_t>(n16) * num_kb * 4;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (warp_global >= total_warps) return;

    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int t = lane & 3;

    const int k_sub = static_cast<int>(warp_global & 3);
    const int64_t nt_kb = warp_global >> 2;
    const int nt = static_cast<int>(nt_kb / num_kb);
    const int kb = static_cast<int>(nt_kb - static_cast<int64_t>(nt) * num_kb);

    const int row_lo = nt * 16 + group;
    const int row_hi = row_lo + 8;
    const int k_base = (kb << 7) + (k_sub << 5);

    const uint32_t b_lo_k0 = *reinterpret_cast<const uint32_t*>(
        &w_i8[static_cast<int64_t>(row_lo) * K + k_base + t * 4]);
    const uint32_t b_lo_k16 = *reinterpret_cast<const uint32_t*>(
        &w_i8[static_cast<int64_t>(row_lo) * K + k_base + 16 + t * 4]);
    const uint32_t b_hi_k0 = *reinterpret_cast<const uint32_t*>(
        &w_i8[static_cast<int64_t>(row_hi) * K + k_base + t * 4]);
    const uint32_t b_hi_k16 = *reinterpret_cast<const uint32_t*>(
        &w_i8[static_cast<int64_t>(row_hi) * K + k_base + 16 + t * 4]);

    const int64_t dst_base = warp_global * 128;
    w_packed[dst_base + 0 * 32 + lane] = b_lo_k0;
    w_packed[dst_base + 1 * 32 + lane] = b_lo_k16;
    w_packed[dst_base + 2 * 32 + lane] = b_hi_k0;
    w_packed[dst_base + 3 * 32 + lane] = b_hi_k16;

    if (k_sub == 0 && lane < 16) {
        if (scale_num_kb == 1) {
            if (kb == 0) {
                s_packed[static_cast<int64_t>(nt) * 16 + lane] =
                    scale_f16[static_cast<int64_t>(nt * 16 + lane)];
            }
        } else {
            s_packed[(static_cast<int64_t>(nt) * scale_num_kb + kb) * 16 + lane] =
                scale_f16[static_cast<int64_t>(nt * 16 + lane) * scale_num_kb + kb];
        }
    }
}

// Direct online BF16 [N, K] -> MMA SoA Plain8 (w_packed, s_packed) with ZERO
// intermediate [N, K] global int8 staging! Supports BOTH g128 (scale_num_kb = K/128)
// and per-row (scale_num_kb = 1).
extern "C" __global__ __launch_bounds__(128, 4) void plain8_quantize_repack_bf16_sm89(
    const uint16_t* __restrict__ w_bf16,
    uint32_t* __restrict__ w_packed,
    uint16_t* __restrict__ s_packed,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb
) {
    const int nt = blockIdx.x;
    const int n16 = N >> 4;
    if (nt >= n16) return;

    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;

    __shared__ __align__(16) int8_t sQ[16][128]; // 2 KiB
    __shared__ float sRowInv[16];

    if (scale_num_kb == 1) {
        // Per-row symmetric INT8: Pass 1 finds row amax across all K
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int lr = pass * 4 + warp;
            const int gr = nt * 16 + lr;
            float amax = 0.0f;
            for (int kb = 0; kb < num_kb; ++kb) {
                const int k0 = kb << 7;
                uint2 raw = *reinterpret_cast<const uint2*>(
                    &w_bf16[static_cast<int64_t>(gr) * K + k0 + 4 * lane]);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                amax = fmaxf(amax, fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))));
            }
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));

            if (lane == 0) {
                float sc = 0.0f;
                float inv = 0.0f;
                uint16_t s_u16 = 0u;
                if (amax > 0.0f) {
                    float raw_s = fminf(fmaxf(amax * (1.0f / 127.0f), FP16_MIN_SUBNORMAL), FP16_MAX_VAL);
                    s_u16 = f32_to_f16_u16(raw_s);
                    sc = f16_u16_to_f32(s_u16);
                    inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                }
                s_packed[static_cast<int64_t>(nt) * 16 + lr] = s_u16;
                sRowInv[lr] = inv;
            }
        }
        __syncthreads();

        // Pass 2: quantize and pack each kb into MMA SoA layout
        for (int kb = 0; kb < num_kb; ++kb) {
            const int k0 = kb << 7;
            #pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int lr = pass * 4 + warp;
                const int gr = nt * 16 + lr;
                const float inv = sRowInv[lr];
                uint2 raw = *reinterpret_cast<const uint2*>(
                    &w_bf16[static_cast<int64_t>(gr) * K + k0 + 4 * lane]);
                float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
                float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
                uint32_t q4 = (inv > 0.0f) ? f32x4_to_s8x4_clamped(f0.x, f0.y, f1.x, f1.y, inv) : 0u;
                *reinterpret_cast<uint32_t*>(&sQ[lr][4 * lane]) = q4;
            }
            __syncthreads();

            const int k_sub = warp;
            const int64_t dst_base = ((static_cast<int64_t>(nt) * num_kb + kb) * 4 + k_sub) * 128;
            const int k_lo = k_sub * 32 + t * 4;
            w_packed[dst_base + 0 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp][k_lo]);
            w_packed[dst_base + 1 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp][k_lo + 16]);
            w_packed[dst_base + 2 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8][k_lo]);
            w_packed[dst_base + 3 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8][k_lo + 16]);
            __syncthreads();
        }
        return;
    }

    // Block-128 (g128) symmetric INT8: single pass over kb
    for (int kb = 0; kb < num_kb; ++kb) {
        const int k0 = kb << 7;
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int lr = pass * 4 + warp;
            const int gr = nt * 16 + lr;
            uint2 raw = *reinterpret_cast<const uint2*>(
                &w_bf16[static_cast<int64_t>(gr) * K + k0 + 4 * lane]);
            float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
            float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
            float amax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
            #pragma unroll
            for (int mask = 16; mask >= 1; mask >>= 1)
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));

            float inv = 0.0f;
            uint16_t s_u16 = 0u;
            if (amax > 0.0f) {
                float raw_s = fminf(fmaxf(amax * (1.0f / 127.0f), FP16_MIN_SUBNORMAL), FP16_MAX_VAL);
                s_u16 = f32_to_f16_u16(raw_s);
                float sc = f16_u16_to_f32(s_u16);
                inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            }
            if (lane == 0) {
                s_packed[(static_cast<int64_t>(nt) * num_kb + kb) * 16 + lr] = s_u16;
            }
            uint32_t q4 = (inv > 0.0f) ? f32x4_to_s8x4_clamped(f0.x, f0.y, f1.x, f1.y, inv) : 0u;
            *reinterpret_cast<uint32_t*>(&sQ[lr][4 * lane]) = q4;
        }
        __syncthreads();

        const int k_sub = warp;
        const int64_t dst_base = ((static_cast<int64_t>(nt) * num_kb + kb) * 4 + k_sub) * 128;
        const int k_lo = k_sub * 32 + t * 4;
        w_packed[dst_base + 0 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp][k_lo]);
        w_packed[dst_base + 1 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp][k_lo + 16]);
        w_packed[dst_base + 2 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8][k_lo]);
        w_packed[dst_base + 3 * 32 + lane] = *reinterpret_cast<const uint32_t*>(&sQ[grp + 8][k_lo + 16]);
        __syncthreads();
    }
}

// ============================================================================
// 2. Unrotated Activation Prep Kernels (ZERO RHT!)
// ============================================================================

extern "C" __global__ __launch_bounds__(64, 4) void plain8_prep_f16_sm89(
    const uint16_t* __restrict__ X,
    uint16_t* __restrict__ X_f16,
    float* __restrict__ X_s,
    uint32_t* __restrict__ clear_flags,
    int32_t num_clear_flags,
    int32_t M,
    int32_t K
) {
    if (blockIdx.x == 0 && clear_flags != nullptr) {
        for (int i = threadIdx.x; i < num_clear_flags; i += blockDim.x) {
            clear_flags[i] = 0u;
        }
    }
    const int num_kb = K >> 7;
    const int warp_global = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (warp_global >= M * num_kb) return;

    const uint32_t lane = threadIdx.x & 31u;
    const int m = warp_global / num_kb;
    const int kb = warp_global - m * num_kb;
    const int k0 = kb << 7;

    uint2 raw = *reinterpret_cast<const uint2*>(
        &X[static_cast<int64_t>(m) * K + k0 + 4 * lane]);
    float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

    float amax = fmaxf(fmaxf(fabsf(fl0.x), fabsf(fl0.y)), fmaxf(fabsf(fl1.x), fabsf(fl1.y)));
    #pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));

    float sc = 1.0f;
    float inv = 1.0f;
    if (amax <= 1e-30f) {
        sc = 0.0f;
        inv = 0.0f;
    } else if (amax > 4096.0f || amax < 1e-2f) {
        sc = amax * (1.0f / 4096.0f);
        inv = 4096.0f / amax;
    }

    uint2 out2;
    out2.x = f32_pair_to_f16x2_u32(fl0.x * inv, fl0.y * inv);
    out2.y = f32_pair_to_f16x2_u32(fl1.x * inv, fl1.y * inv);
    *reinterpret_cast<uint2*>(&X_f16[static_cast<int64_t>(m) * K + k0 + 4 * lane]) = out2;
    if (lane == 0u) {
        X_s[static_cast<int64_t>(m) * num_kb + kb] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void plain8_prep_int8_sm89(
    const uint16_t* __restrict__ X,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    uint32_t* __restrict__ clear_flags,
    int32_t num_clear_flags,
    int32_t M,
    int32_t K
) {
    if (blockIdx.x == 0 && clear_flags != nullptr) {
        for (int i = threadIdx.x; i < num_clear_flags; i += blockDim.x) {
            clear_flags[i] = 0u;
        }
    }
    const int num_kb = K >> 7;
    const int total_blks = M * num_kb;
    const int warp_global = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int blk0 = warp_global * 2;
    if (blk0 >= total_blks) return;

    const uint32_t lane = threadIdx.x & 31u;
    const int hw = static_cast<int>(lane >> 4);
    const uint32_t h = lane & 15u;
    const int blk = blk0 + hw;
    const bool active = (blk < total_blks);

    int m = 0, kb = 0;
    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (active) {
        m = blk / num_kb;
        kb = blk - m * num_kb;
        const int k0 = kb << 7;
        uint4 raw = *reinterpret_cast<const uint4*>(
            &X[static_cast<int64_t>(m) * K + k0 + 8u * h]);
        uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            v[2 * p + 0] = fl.x;
            v[2 * p + 1] = fl.y;
        }
    }

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const uint32_t hw_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    #pragma unroll
    for (uint32_t mask = 8u; mask >= 1u; mask >>= 1)
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, mask));

    if (active) {
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        uint2 out2;
        out2.x = f32x4_to_s8x4_magic(v[0], v[1], v[2], v[3], inv);
        out2.y = f32x4_to_s8x4_magic(v[4], v[5], v[6], v[7], inv);
        const int k0 = kb << 7;
        *reinterpret_cast<uint2*>(&X_q[static_cast<int64_t>(m) * K + k0 + 8u * h]) = out2;
        if (h == 0u) {
            X_s[static_cast<int64_t>(m) * num_kb + kb] = sc;
        }
    }
}

// ============================================================================
// 3. Unrotated Plain8 Linear GEMM Kernels (lm_head + 5L DFlash2)
// ============================================================================

// Swap-AB FP16 Tensor-Core Decode GEMV for M = 1..8 (g128 or per-row scales, split_k >= 1)
extern "C" __global__ __launch_bounds__(128, 6) void plain8_decode_tc_w8a16_sm89(
    const uint16_t* __restrict__ X_f16,
    const float* __restrict__ X_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    float* __restrict__ split_partials,
    uint32_t* __restrict__ split_flags,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb,
    int32_t split_k
) {
    const int nt = blockIdx.x;
    const int ks = blockIdx.y;
    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int kb_start = (num_kb * ks) / split_k;
    const int kb_end = (num_kb * (ks + 1)) / split_k;
    const int kb_count = kb_end - kb_start;
    const uint64_t policy = make_evict_first_policy();

    const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 512;
    const int64_t s_nt_base = static_cast<int64_t>(nt) * scale_num_kb * 16;

    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    if (kb_count >= 4) {
        for (int kb = kb_start + warp; kb < kb_end; kb += 4) {
            const uint32_t* w_kb = w_packed + w_nt_base + static_cast<int64_t>(kb) * 512;
            const int k_kb = kb << 7;

            uint32_t w0 = ld_nc_evict_u32(w_kb + 0 * 32 + lane, policy);
            uint32_t w1 = ld_nc_evict_u32(w_kb + 1 * 32 + lane, policy);
            uint32_t w2 = ld_nc_evict_u32(w_kb + 2 * 32 + lane, policy);
            uint32_t w3 = ld_nc_evict_u32(w_kb + 3 * 32 + lane, policy);

            uint2 x0 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_kb + t * 4]))
                : make_uint2(0u, 0u);
            uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_kb + 16 + t * 4]))
                : make_uint2(0u, 0u);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
                uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
                if (k_sub < 3) {
                    const uint32_t* wn = w_kb + (k_sub + 1) * 128;
                    nw0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                    nw1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                    nw2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                    nw3 = ld_nc_evict_u32(wn + 3 * 32 + lane, policy);
                    if (valid_grp) {
                        const int nk = k_kb + (k_sub + 1) * 32 + t * 4;
                        nx0 = __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + nk]));
                        nx1 = __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + nk + 16]));
                    }
                }

                uint32_t a0, a1, a2, a3;
                s8x4_to_f16x2_pair(w0, a0, a2);
                s8x4_to_f16x2_pair(w2, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                s8x4_to_f16x2_pair(w1, a0, a2);
                s8x4_to_f16x2_pair(w3, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                x0 = nx0; x1 = nx1;
            }

            const int s_kb = (scale_num_kb == 1) ? 0 : kb;
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

            facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
            facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
            facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
            facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);
        }
    } else {
        const int k_sub = warp;
        for (int kb = kb_start; kb < kb_end; ++kb) {
            const uint32_t* w_sub = w_packed + w_nt_base + static_cast<int64_t>(kb) * 512 + k_sub * 128;
            const uint32_t w0 = ld_nc_evict_u32(w_sub + 0 * 32 + lane, policy);
            const uint32_t w1 = ld_nc_evict_u32(w_sub + 1 * 32 + lane, policy);
            const uint32_t w2 = ld_nc_evict_u32(w_sub + 2 * 32 + lane, policy);
            const uint32_t w3 = ld_nc_evict_u32(w_sub + 3 * 32 + lane, policy);

            const int k_off = (kb << 7) + k_sub * 32 + t * 4;
            const uint2 x0 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_off]))
                : make_uint2(0u, 0u);
            const uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_off + 16]))
                : make_uint2(0u, 0u);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t a0, a1, a2, a3;
            s8x4_to_f16x2_pair(w0, a0, a2);
            s8x4_to_f16x2_pair(w2, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            s8x4_to_f16x2_pair(w1, a0, a2);
            s8x4_to_f16x2_pair(w3, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            const int s_kb = (scale_num_kb == 1) ? 0 : kb;
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

            facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
            facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
            facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
            facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);
        }
    }

    __shared__ float s_red[4][8][16];
    if (m0 < M) {
        s_red[warp][m0][grp] = facc[0];
        s_red[warp][m0][grp + 8] = facc[2];
    }
    if (m1 < M) {
        s_red[warp][m1][grp] = facc[1];
        s_red[warp][m1][grp + 8] = facc[3];
    }
    __syncthreads();

    const int total_out = M * 16;
    if (split_k == 1) {
        for (int p = tid; p < total_out / 2; p += blockDim.x) {
            const int m = p >> 3;
            const int r2 = (p & 7) * 2;
            const float v0 = s_red[0][m][r2] + s_red[1][m][r2] + s_red[2][m][r2] + s_red[3][m][r2];
            const float v1 = s_red[0][m][r2 + 1] + s_red[1][m][r2 + 1] + s_red[2][m][r2 + 1] + s_red[3][m][r2 + 1];
            *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(m) * N + nt * 16 + r2]) =
                f32_pair_to_bf16x2_u32(v0, v1);
        }
        return;
    }

    const int64_t part_base = (static_cast<int64_t>(nt) * split_k + ks) * total_out;
    for (int idx = tid; idx < total_out; idx += blockDim.x) {
        const int m = idx >> 4;
        const int r = idx & 15;
        split_partials[part_base + idx] =
            s_red[0][m][r] + s_red[1][m][r] + s_red[2][m][r] + s_red[3][m][r];
    }
    __shared__ int s_is_last;
    if (!cta_arrive_and_is_last(&split_flags[nt], static_cast<uint32_t>(split_k), tid, s_is_last)) {
        return;
    }

    const int64_t nt_part_base = static_cast<int64_t>(nt) * split_k * total_out;
    for (int p = tid; p < total_out / 2; p += blockDim.x) {
        float v0 = 0.0f, v1 = 0.0f;
        for (int s = 0; s < split_k; ++s) {
            const float2 pv = ldcg_f32x2(reinterpret_cast<const float2*>(
                &split_partials[nt_part_base + static_cast<int64_t>(s) * total_out + p * 2]));
            v0 += pv.x;
            v1 += pv.y;
        }
        const int m = p >> 3;
        const int r2 = (p & 7) * 2;
        *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(m) * N + nt * 16 + r2]) =
            f32_pair_to_bf16x2_u32(v0, v1);
    }
}

// Mid-M / Batched Plain8 W8A8 (BM=32, BN=64, 4 warps = 1M x 4N), 2-stage 100% async + split_k
extern "C" __global__ __launch_bounds__(128, 4) void plain8_gemm_w8a8_m32n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    float* __restrict__ split_partials,
    uint32_t* __restrict__ split_flags,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb,
    int32_t split_k
) {
    constexpr int BM = 32, BN = 64, STRIDE = 128;
    __shared__ __align__(16) int8_t sA[2][BM * STRIDE];
    __shared__ __align__(16) uint32_t sB[2][4][4][4][32];
    __shared__ __align__(16) float sSA[2][BM];
    __shared__ __align__(16) uint16_t sSB_u16[2][BN];

    const int n16 = N >> 4;
    const int num_kb = K >> 7;
    const int bn_tile = blockIdx.x;
    const int bm_tile = blockIdx.y;
    const int ks = blockIdx.z;
    const int bm = bm_tile * BM;
    const int bn16 = bn_tile * 4;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int nt = bn16 + warp;
    const bool valid_nt = (nt < n16);

    const int kb_start = (num_kb * ks) / split_k;
    const int kb_end = (num_kb * (ks + 1)) / split_k;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx) {
        const int k0 = kb_idx << 7;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sA[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k0 + (c16 << 4)],
                live);
        }
        {
            const int live_b = valid_nt ? 1 : 0;
            const int safe_nt = valid_nt ? nt : 0;
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512;
            uint32_t* dst = &sB[buf][warp][0][0][0];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int u4 = lane + i * 32;
                cp_async_cg_16_zfill(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, live_b);
            }
        }
        if (tid < BM) {
            const int gr = bm + tid;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&sSA[buf][tid]),
                &A_s[static_cast<int64_t>(safe_r) * num_kb + kb_idx],
                live);
        } else if (tid < BM + 8) {
            const int j = tid - BM;
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int g_nt = bn16 + nt_loc;
            const int live_b = (g_nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? g_nt : 0;
            const int s_kb = (scale_num_kb == 1) ? 0 : kb_idx;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sSB_u16[buf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * scale_num_kb + s_kb) * 16 + h8],
                live_b);
        }
    };

    float facc[2][2][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    if (kb_start < kb_end) {
        issue_stage(0, kb_start);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < kb_end) {
            issue_stage(nxt, kb + 1);
            cp_async_commit();
        }

        int32_t iacc[2][2][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                iacc[ms][ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
            }

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int c16 = k_sub * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&sA[cur][r * STRIDE + (c16_phys << 4)]));
            }
            const uint32_t b00 = sB[cur][warp][k_sub][0][lane];
            const uint32_t b01 = sB[cur][warp][k_sub][1][lane];
            const uint32_t b10 = sB[cur][warp][k_sub][2][lane];
            const uint32_t b11 = sB[cur][warp][k_sub][3][lane];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                mma_int8_s32_m16n8k32(
                    iacc[ms][0][0], iacc[ms][0][1], iacc[ms][0][2], iacc[ms][0][3],
                    a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                    iacc[ms][0][0], iacc[ms][0][1], iacc[ms][0][2], iacc[ms][0][3]);
                mma_int8_s32_m16n8k32(
                    iacc[ms][1][0], iacc[ms][1][1], iacc[ms][1][2], iacc[ms][1][3],
                    a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                    iacc[ms][1][0], iacc[ms][1][1], iacc[ms][1][2], iacc[ms][1][3]);
            }
        }

        if (valid_nt) {
            const float2 sb0 = __half22float2(
                *reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 2 * t]));
            const float2 sb1 = __half22float2(
                *reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 8 + 2 * t]));

            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const float sa0 = sSA[cur][ms * 16 + g];
                const float sa1 = sSA[cur][ms * 16 + g + 8];
                facc[ms][0][0] = a8_magic_promote(facc[ms][0][0], iacc[ms][0][0], sa0 * sb0.x);
                facc[ms][0][1] = a8_magic_promote(facc[ms][0][1], iacc[ms][0][1], sa0 * sb0.y);
                facc[ms][0][2] = a8_magic_promote(facc[ms][0][2], iacc[ms][0][2], sa1 * sb0.x);
                facc[ms][0][3] = a8_magic_promote(facc[ms][0][3], iacc[ms][0][3], sa1 * sb0.y);

                facc[ms][1][0] = a8_magic_promote(facc[ms][1][0], iacc[ms][1][0], sa0 * sb1.x);
                facc[ms][1][1] = a8_magic_promote(facc[ms][1][1], iacc[ms][1][1], sa0 * sb1.y);
                facc[ms][1][2] = a8_magic_promote(facc[ms][1][2], iacc[ms][1][2], sa1 * sb1.x);
                facc[ms][1][3] = a8_magic_promote(facc[ms][1][3], iacc[ms][1][3], sa1 * sb1.y);
            }
        }

        if (kb + 1 < kb_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (split_k == 1) {
        if (!valid_nt) return;
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int r0 = bm + ms * 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = nt * 16 + ns * 8 + 2 * t;
                if (r0 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
                }
            }
        }
        return;
    }

    const int tile_id = bm_tile * gridDim.x + bn_tile;
    const int64_t tile_stride = static_cast<int64_t>(BM) * BN;
    float* dst_p = split_partials + (static_cast<int64_t>(tile_id) * split_k + ks) * tile_stride;
    if (valid_nt) {
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int lr0 = ms * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&dst_p[lr0 * BN + lc0]) =
                    make_float2(facc[ms][ns][0], facc[ms][ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * BN + lc0]) =
                    make_float2(facc[ms][ns][2], facc[ms][ns][3]);
            }
        }
    }

    __shared__ int s_is_last;
    if (!cta_arrive_and_is_last(&split_flags[tile_id], static_cast<uint32_t>(split_k), tid, s_is_last)) {
        return;
    }

    const float* base_p = split_partials + static_cast<int64_t>(tile_id) * split_k * tile_stride;
    for (int p_idx = tid; p_idx < (BM * BN) / 2; p_idx += blockDim.x) {
        const int lr = p_idx / (BN / 2);
        const int lc2 = (p_idx - lr * (BN / 2)) * 2;
        const int gr = bm + lr;
        const int gc = bn16 * 16 + lc2;
        if (gr < M && gc < N) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int s = 0; s < split_k; ++s) {
                const float2 v = ldcg_f32x2(reinterpret_cast<const float2*>(
                    &base_p[static_cast<int64_t>(s) * tile_stride + lr * BN + lc2]));
                s0 += v.x;
                s1 += v.y;
            }
            *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(gr) * N + gc]) =
                f32_pair_to_bf16x2_u32(s0, s1);
        }
    }
}

// Prefill Plain8 W8A8 (BM=64, BN=64, 4 warps = 2M x 2N), 3-stage cp.async.cg
extern "C" __global__ __launch_bounds__(128, 3) void plain8_gemm_w8a8_m64n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb
) {
    constexpr int BM = 64, BN = 64, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][4][2][4][32];
            __align__(16) float sa[2][BM];
            __align__(16) uint16_t sb_u16[2][BN];
        } main;
        __align__(16) uint16_t out[BM][BN + 8];
    } smem;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;
    const int num_kb = K >> 7;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;
    const int wn_nt = (warp & 1) * 2;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_phys = c16 ^ (r & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            const int nt = bn16 + warp;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512 + half * 256;
            uint32_t* dst = &smem.main.b[buf][warp][0][0][0];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u4 = lane + i * 32;
                cp_async_cg_16_zfill(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, live_b);
            }
        }
    };

    auto issue_scales = [&](int sbuf, int kb_idx) {
        if (tid < BM) {
            const int gr = bm + tid;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[sbuf][tid]),
                &A_s[static_cast<int64_t>(safe_r) * num_kb + kb_idx],
                live);
        } else if (tid < BM + 8) {
            const int j = tid - BM;
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const int s_kb = (scale_num_kb == 1) ? 0 : kb_idx;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * scale_num_kb + s_kb) * 16 + h8],
                live_b);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    issue_stage(0, 0, 0);
    issue_scales(0, 0);
    cp_async_commit();
    issue_stage(1, 0, 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    int s0 = 0, s1 = 1, s2 = 2;
    for (int kb = 0; kb < num_kb; ++kb) {
        const int cur_sb = kb & 1;
        int32_t iacc[2][4][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                iacc[ms][ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
            }

        if (kb + 1 < num_kb) {
            issue_stage(s2, kb + 1, 0);
            issue_scales((kb + 1) & 1, kb + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[s0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[s0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[s0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[s0][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[s0][wn_nt + nt_loc][ks][3][lane];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (kb + 1 < num_kb) {
            issue_stage(s0, kb + 1, 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[s1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[s1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[s1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[s1][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[s1][wn_nt + nt_loc][ks][3][lane];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const float sa0 = smem.main.sa[cur_sb][wm + ms * 16 + g];
            const float sa1 = smem.main.sa[cur_sb][wm + ms * 16 + g + 8];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int col_loc = wn_nt * 16 + ns * 8 + 2 * t;
                const float2 sb2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
                facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<1>();
            __syncthreads();
            const int old_s0 = s0, old_s1 = s1, old_s2 = s2;
            s0 = old_s2; s1 = old_s0; s2 = old_s1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int lr0 = wm + ms * 16 + g;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) =
                f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) =
                f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 128;
        const int r = idx >> 3;
        const int c8 = (idx & 7) << 3;
        const int gr = bm + r;
        const int gc = bn + c8;
        if (gr < M && gc < N) {
            *reinterpret_cast<uint4*>(&output[static_cast<int64_t>(gr) * N + gc]) =
                *reinterpret_cast<const uint4*>(&smem.out[r][c8]);
        }
    }
}

// Large-M / Prefill Plain8 W8A8 (BM=64, BN=128, 8 warps = 2M x 4N), 3-stage cp.async.cg
extern "C" __global__ __launch_bounds__(256, 2) void plain8_gemm_w8a8_m64n128_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb
) {
    constexpr int BM = 64, BN = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][8][2][4][32];
            __align__(16) float sa[2][BM];
            __align__(16) uint16_t sb_u16[2][BN];
        } main;
        __align__(16) uint16_t out[BM][BN + 8];
    } smem;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;
    const int num_kb = K >> 7;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;
    const int wn_nt = (warp & 3) * 2;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        {
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int c16_phys = c16 ^ (r & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            const int nt = bn16 + warp;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512 + half * 256;
            uint32_t* dst = &smem.main.b[buf][warp][0][0][0];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u4 = lane + i * 32;
                cp_async_cg_16_zfill(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, live_b);
            }
        }
    };

    auto issue_scales = [&](int sbuf, int kb_idx) {
        if (tid < BM) {
            const int gr = bm + tid;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[sbuf][tid]),
                &A_s[static_cast<int64_t>(safe_r) * num_kb + kb_idx],
                live);
        } else if (tid < BM + 16) {
            const int j = tid - BM;
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const int s_kb = (scale_num_kb == 1) ? 0 : kb_idx;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * scale_num_kb + s_kb) * 16 + h8],
                live_b);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    issue_stage(0, 0, 0);
    issue_scales(0, 0);
    cp_async_commit();
    issue_stage(1, 0, 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

    int s0 = 0, s1 = 1, s2 = 2;
    for (int kb = 0; kb < num_kb; ++kb) {
        const int cur_sb = kb & 1;
        int32_t iacc[2][4][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                iacc[ms][ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
                iacc[ms][ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
            }

        if (kb + 1 < num_kb) {
            issue_stage(s2, kb + 1, 0);
            issue_scales((kb + 1) & 1, kb + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[s0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[s0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[s0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[s0][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[s0][wn_nt + nt_loc][ks][3][lane];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<1>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        if (kb + 1 < num_kb) {
            issue_stage(s0, kb + 1, 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[s1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[s1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[s1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[s1][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[s1][wn_nt + nt_loc][ks][3][lane];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1],
                        iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1],
                        iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const float sa0 = smem.main.sa[cur_sb][wm + ms * 16 + g];
            const float sa1 = smem.main.sa[cur_sb][wm + ms * 16 + g + 8];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int col_loc = wn_nt * 16 + ns * 8 + 2 * t;
                const float2 sb2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
                facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<1>();
            __syncthreads();
            const int old_s0 = s0, old_s1 = s1, old_s2 = s2;
            s0 = old_s2; s1 = old_s0; s2 = old_s1;
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int lr0 = wm + ms * 16 + g;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) =
                f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) =
                f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 4;
        const int c8 = (idx & 15) << 3;
        const int gr = bm + r;
        const int gc = bn + c8;
        if (gr < M && gc < N) {
            *reinterpret_cast<uint4*>(&output[static_cast<int64_t>(gr) * N + gc]) =
                *reinterpret_cast<const uint4*>(&smem.out[r][c8]);
        }
    }
}

// ============================================================================
// 4. Fused Register-Direct Plain8 lm_head -> Exact Top-16 Shortlist Kernels
//    Eliminates full [M, N_shard] BF16 logit HBM materialization!
// ============================================================================

// Decode / C=1 Fused Register-Direct Top-16 (1 <= M <= 8):
//   - Persistent CTA grid over N16 tiles (e.g., 228 CTAs = 2 waves on 114-SM 4090 D).
//   - 8 half-warps (16 lanes each) hold the 16 running top-k slots per token PURELY
//     IN REGISTERS (0 B SMEM for top-16!).
//   - 1-instruction __ballot_sync fast-reject skips 99%+ of N16 tiles with zero overhead.
//   - Writes ONLY [M, num_n_blocks, 16] (f32 val, i32 id) partials.
extern "C" __global__ __launch_bounds__(128, 6) void hx_plain8_lmhead_topk16_w8a16_sm89(
    const uint16_t* __restrict__ X_f16,
    const float* __restrict__ X_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    const int32_t* __restrict__ vocab_offset_ptr,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb,
    int32_t vocab_size,
    float multiplier,
    float softcap
) {
    const int n16 = N >> 4;
    const int num_kb = K >> 7;
    const int num_blocks = gridDim.x;
    const int bid = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int hw = tid >> 4;       // 0..7 -> token index m for top-16 update!
    const int r = tid & 15;        // 0..15 -> lane within half-warp
    const int hw_hi = (lane >> 4); // 0 or 1 within warp
    const uint32_t hw_mask = hw_hi ? 0xFFFF0000u : 0x0000FFFFu;
    const int hw_base = hw_hi << 4;

    const int32_t vocab_offset = (vocab_offset_ptr != nullptr) ? __ldg(vocab_offset_ptr) : 0;
    const bool monotonic = (multiplier == 1.0f) && !(softcap > 0.0f);
    const uint64_t policy = make_evict_first_policy();

    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    // Pure register-direct top-16 state (each of the 16 lanes in half-warp hw holds 1 slot!)
    float top_v = -INFINITY;
    int32_t top_id = TOPK_SENTINEL_ID;
    float min_v = -INFINITY;
    int32_t min_id = TOPK_SENTINEL_ID;
    int min_r = 15;

    __shared__ float s_red[4][8][16];

    for (int nt = bid; nt < n16; nt += num_blocks) {
        const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 512;
        const int64_t s_nt_base = static_cast<int64_t>(nt) * scale_num_kb * 16;

        float facc[4] = {0.f, 0.f, 0.f, 0.f};

        for (int kb = warp; kb < num_kb; kb += 4) {
            const uint32_t* w_kb = w_packed + w_nt_base + static_cast<int64_t>(kb) * 512;
            const int k_kb = kb << 7;

            uint32_t w0 = ld_nc_evict_u32(w_kb + 0 * 32 + lane, policy);
            uint32_t w1 = ld_nc_evict_u32(w_kb + 1 * 32 + lane, policy);
            uint32_t w2 = ld_nc_evict_u32(w_kb + 2 * 32 + lane, policy);
            uint32_t w3 = ld_nc_evict_u32(w_kb + 3 * 32 + lane, policy);

            uint2 x0 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_kb + t * 4]))
                : make_uint2(0u, 0u);
            uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + k_kb + 16 + t * 4]))
                : make_uint2(0u, 0u);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};

            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
                uint2 nx0 = make_uint2(0u, 0u), nx1 = make_uint2(0u, 0u);
                if (k_sub < 3) {
                    const uint32_t* wn = w_kb + (k_sub + 1) * 128;
                    nw0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                    nw1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                    nw2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                    nw3 = ld_nc_evict_u32(wn + 3 * 32 + lane, policy);
                    if (valid_grp) {
                        const int nk = k_kb + (k_sub + 1) * 32 + t * 4;
                        nx0 = __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + nk]));
                        nx1 = __ldg(reinterpret_cast<const uint2*>(&X_f16[static_cast<int64_t>(grp) * K + nk + 16]));
                    }
                }

                uint32_t a0, a1, a2, a3;
                s8x4_to_f16x2_pair(w0, a0, a2);
                s8x4_to_f16x2_pair(w2, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                s8x4_to_f16x2_pair(w1, a0, a2);
                s8x4_to_f16x2_pair(w3, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
                x0 = nx0; x1 = nx1;
            }

            const int s_kb = (scale_num_kb == 1) ? 0 : kb;
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + s_kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

            facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
            facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
            facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
            facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);
        }

        if (m0 < M) {
            s_red[warp][m0][grp] = facc[0];
            s_red[warp][m0][grp + 8] = facc[2];
        }
        if (m1 < M) {
            s_red[warp][m1][grp] = facc[1];
            s_red[warp][m1][grp + 8] = facc[3];
        }
        __syncthreads();

        if (hw < M) {
            const int32_t gid = vocab_offset + nt * 16 + r;
            float v = s_red[0][hw][r] + s_red[1][hw][r] + s_red[2][hw][r] + s_red[3][hw][r];
            if (!monotonic) {
                v = apply_logit_transform(v, multiplier, softcap);
            }
            if (gid >= vocab_size || gid < 0) {
                v = -INFINITY;
            }

            const bool cand = topk_better(v, gid, min_v, min_id);
            const uint32_t ballot = __ballot_sync(hw_mask, cand);
            uint32_t mask = hw_hi ? (ballot >> 16) : (ballot & 0xFFFFu);
            while (mask != 0u) {
                const int src_r = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                const float cv = __shfl_sync(hw_mask, v, hw_base + src_r);
                const int32_t cid = __shfl_sync(hw_mask, gid, hw_base + src_r);
                if (topk_better(cv, cid, min_v, min_id)) {
                    if (r == min_r) {
                        top_v = cv;
                        top_id = cid;
                    }
                    halfwarp_find_min16(top_v, top_id, r, hw_mask, min_v, min_id, min_r);
                }
            }
        }
        __syncthreads();
    }

    if (hw < M) {
        const int64_t out_off = (static_cast<int64_t>(hw) * num_blocks + bid) * 16 + r;
        part_vals[out_off] = top_v;
        part_ids[out_off] = top_id;
    }
}

// Batched Fused Register-Direct Top-16 (M >= 9, covers DFlash2 C=2..64 -> M=16..512):
//   - BM=32, BN=64 (4 warps = 1M x 4N), 2-stage 100% async cp.async.cg m16n8k32 INT8 TC.
//   - Persistent N-tile loop per CTA; persistent 4.4 KiB SMEM top-16 state keeps ZERO
//     extra register pressure in the inner GEMM K-loop -> guaranteed 0 register spills!
//   - Unioned 8 KiB SMEM logit staging + half-warp __ballot_sync fast-reject -> ZERO
//     global [M, N_shard] logit traffic!
extern "C" __global__ __launch_bounds__(128, 3) void hx_plain8_lmhead_topk16_w8a8_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    const int32_t* __restrict__ vocab_offset_ptr,
    float* __restrict__ part_vals,
    int32_t* __restrict__ part_ids,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t scale_num_kb,
    int32_t vocab_size,
    float multiplier,
    float softcap
) {
    constexpr int BM = 32, BN = 64, STRIDE = 128;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][BM * STRIDE];     //  8,192 B
            __align__(16) uint32_t b[2][4][4][4][32];   // 16,384 B
            __align__(16) float sa[2][BM];              //    256 B
            __align__(16) uint16_t sb_u16[2][BN];       //    256 B
        } gemm;
        __align__(16) float logits[BM][BN];             //  8,192 B
    } smem;

    // Persistent per-row top-16 state (4,480 B total -> total SMEM = 29,568 B < 32 KiB!)
    __shared__ float s_top_val[BM][16];
    __shared__ int32_t s_top_id[BM][16];
    __shared__ float s_min_val[BM];
    __shared__ int32_t s_min_id[BM];
    __shared__ int32_t s_min_pos[BM];

    const int n16 = N >> 4;
    const int grid_n = (N + BN - 1) / BN;
    const int num_kb = K >> 7;
    const int num_n_blocks = gridDim.x;
    const int bid_n = blockIdx.x;
    const int bm_tile = blockIdx.y;
    const int bm = bm_tile * BM;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int hw = tid >> 4;       // 0..7
    const int r = tid & 15;        // 0..15
    const int hw_hi = (lane >> 4);
    const uint32_t hw_mask = hw_hi ? 0xFFFF0000u : 0x0000FFFFu;
    const int hw_base = hw_hi << 4;

    const int32_t vocab_offset = (vocab_offset_ptr != nullptr) ? __ldg(vocab_offset_ptr) : 0;
    const bool monotonic = (multiplier == 1.0f) && !(softcap > 0.0f);
    const uint64_t policy = make_evict_first_policy();

    // Initialize persistent SMEM top-16 tables
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int lr = p * 8 + hw;
        s_top_val[lr][r] = -INFINITY;
        s_top_id[lr][r] = TOPK_SENTINEL_ID;
        if (r == 0) {
            s_min_val[lr] = -INFINITY;
            s_min_id[lr] = TOPK_SENTINEL_ID;
            s_min_pos[lr] = 15;
        }
    }
    __syncthreads();

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    for (int bn_tile = bid_n; bn_tile < grid_n; bn_tile += num_n_blocks) {
        const int bn16 = bn_tile * 4;
        const int nt = bn16 + warp;
        const bool valid_nt = (nt < n16);

        auto issue_stage = [&](int buf, int kb_idx) {
            const int k0 = kb_idx << 7;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int idx = tid + i * 128;
                const int row = idx >> 3;
                const int c16 = idx & 7;
                const int c16_phys = c16 ^ (row & 7);
                const int gr = bm + row;
                const int live = (gr < M) ? 1 : 0;
                const int safe_r = live ? gr : 0;
                cp_async_cg_16_zfill(
                    cvta_smem_u32(&smem.gemm.a[buf][row * STRIDE + (c16_phys << 4)]),
                    &A_q[static_cast<int64_t>(safe_r) * K + k0 + (c16 << 4)],
                    live);
            }
            {
                const int live_b = valid_nt ? 1 : 0;
                const int safe_nt = valid_nt ? nt : 0;
                const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512;
                uint32_t* dst = &smem.gemm.b[buf][warp][0][0][0];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16_evict_zfill(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy, live_b);
                }
            }
            if (tid < BM) {
                const int gr = bm + tid;
                const int live = (gr < M) ? 1 : 0;
                const int safe_r = live ? gr : 0;
                cp_async_ca_4_zfill(
                    cvta_smem_u32(&smem.gemm.sa[buf][tid]),
                    &A_s[static_cast<int64_t>(safe_r) * num_kb + kb_idx],
                    live);
            } else if (tid < BM + 8) {
                const int j = tid - BM;
                const int nt_loc = j >> 1;
                const int h8 = (j & 1) << 3;
                const int g_nt = bn16 + nt_loc;
                const int live_b = (g_nt < n16) ? 1 : 0;
                const int safe_nt = live_b ? g_nt : 0;
                const int s_kb = (scale_num_kb == 1) ? 0 : kb_idx;
                cp_async_cg_16_zfill(
                    cvta_smem_u32(&smem.gemm.sb_u16[buf][nt_loc * 16 + h8]),
                    &s_packed[(static_cast<int64_t>(safe_nt) * scale_num_kb + s_kb) * 16 + h8],
                    live_b);
            }
        };

        float facc[2][2][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns)
                facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

        issue_stage(0, 0);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        for (int kb = 0; kb < num_kb; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;
            if (kb + 1 < num_kb) {
                issue_stage(nxt, kb + 1);
                cp_async_commit();
            }

            int32_t iacc[2][2][4];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms)
                #pragma unroll
                for (int ns = 0; ns < 2; ++ns) {
                    iacc[ms][ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
                    iacc[ms][ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
                    iacc[ms][ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
                    iacc[ms][ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
                }

            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                const int c16 = k_sub * 2 + ldm_a_c16_sub;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const int row = ms * 16 + ldm_a_row;
                    const int c16_phys = c16 ^ (row & 7);
                    ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                                cvta_smem_u32(&smem.gemm.a[cur][row * STRIDE + (c16_phys << 4)]));
                }
                const uint32_t b00 = smem.gemm.b[cur][warp][k_sub][0][lane];
                const uint32_t b01 = smem.gemm.b[cur][warp][k_sub][1][lane];
                const uint32_t b10 = smem.gemm.b[cur][warp][k_sub][2][lane];
                const uint32_t b11 = smem.gemm.b[cur][warp][k_sub][3][lane];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][0][0], iacc[ms][0][1], iacc[ms][0][2], iacc[ms][0][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][0][0], iacc[ms][0][1], iacc[ms][0][2], iacc[ms][0][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][1][0], iacc[ms][1][1], iacc[ms][1][2], iacc[ms][1][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][1][0], iacc[ms][1][1], iacc[ms][1][2], iacc[ms][1][3]);
                }
            }

            if (valid_nt) {
                const float2 sb0 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.gemm.sb_u16[cur][warp * 16 + 2 * t]));
                const float2 sb1 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.gemm.sb_u16[cur][warp * 16 + 8 + 2 * t]));

                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const float sa0 = smem.gemm.sa[cur][ms * 16 + g];
                    const float sa1 = smem.gemm.sa[cur][ms * 16 + g + 8];
                    facc[ms][0][0] = a8_magic_promote(facc[ms][0][0], iacc[ms][0][0], sa0 * sb0.x);
                    facc[ms][0][1] = a8_magic_promote(facc[ms][0][1], iacc[ms][0][1], sa0 * sb0.y);
                    facc[ms][0][2] = a8_magic_promote(facc[ms][0][2], iacc[ms][0][2], sa1 * sb0.x);
                    facc[ms][0][3] = a8_magic_promote(facc[ms][0][3], iacc[ms][0][3], sa1 * sb0.y);

                    facc[ms][1][0] = a8_magic_promote(facc[ms][1][0], iacc[ms][1][0], sa0 * sb1.x);
                    facc[ms][1][1] = a8_magic_promote(facc[ms][1][1], iacc[ms][1][1], sa0 * sb1.y);
                    facc[ms][1][2] = a8_magic_promote(facc[ms][1][2], iacc[ms][1][2], sa1 * sb1.x);
                    facc[ms][1][3] = a8_magic_promote(facc[ms][1][3], iacc[ms][1][3], sa1 * sb1.y);
                }
            }

            if (kb + 1 < num_kb) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Stage 32 x 64 FP32 logits in unioned SMEM (ZERO HBM write!)
        __syncthreads();
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int lr0 = ms * 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&smem.logits[lr0][lc0]) =
                    make_float2(facc[ms][ns][0], facc[ms][ns][1]);
                *reinterpret_cast<float2*>(&smem.logits[lr1][lc0]) =
                    make_float2(facc[ms][ns][2], facc[ms][ns][3]);
            }
        }
        __syncthreads();

        // 8 half-warps each update 4 rows x 64 cols (4 chunks of 16) via fast-reject ballot
        const int col_base = bn_tile * BN;
        #pragma unroll
        for (int rp = 0; rp < 4; ++rp) {
            const int lr = rp * 8 + hw;
            if (bm + lr >= M) continue;

            float min_v = s_min_val[lr];
            int32_t min_id = s_min_id[lr];
            int min_pos = s_min_pos[lr];

            #pragma unroll
            for (int chunk = 0; chunk < 4; ++chunk) {
                const int lc = chunk * 16 + r;
                const int local_col = col_base + lc;
                bool in_shard = (local_col < N);
                const int32_t gid = in_shard ? (vocab_offset + local_col) : TOPK_SENTINEL_ID;
                float v = in_shard ? smem.logits[lr][lc] : -INFINITY;
                if (in_shard) {
                    if (!monotonic) {
                        v = apply_logit_transform(v, multiplier, softcap);
                    }
                    if (gid >= vocab_size || gid < 0) {
                        v = -INFINITY;
                    }
                }

                const bool cand = in_shard && topk_better(v, gid, min_v, min_id);
                const uint32_t ballot = __ballot_sync(hw_mask, cand);
                uint32_t mask = hw_hi ? (ballot >> 16) : (ballot & 0xFFFFu);
                if (mask != 0u) {
                    float top_v = s_top_val[lr][r];
                    int32_t top_id = s_top_id[lr][r];
                    while (mask != 0u) {
                        const int src_r = __ffs(static_cast<int>(mask)) - 1;
                        mask &= (mask - 1u);
                        const float cv = __shfl_sync(hw_mask, v, hw_base + src_r);
                        const int32_t cid = __shfl_sync(hw_mask, gid, hw_base + src_r);
                        if (topk_better(cv, cid, min_v, min_id)) {
                            if (r == min_pos) {
                                top_v = cv;
                                top_id = cid;
                            }
                            halfwarp_find_min16(top_v, top_id, r, hw_mask, min_v, min_id, min_pos);
                        }
                    }
                    s_top_val[lr][r] = top_v;
                    s_top_id[lr][r] = top_id;
                    if (r == 0) {
                        s_min_val[lr] = min_v;
                        s_min_id[lr] = min_id;
                        s_min_pos[lr] = min_pos;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Write final per-CTA top-16 partials [M, num_n_blocks, 16]
    #pragma unroll
    for (int rp = 0; rp < 4; ++rp) {
        const int lr = rp * 8 + hw;
        const int gr = bm + lr;
        if (gr < M) {
            const int64_t out_off = (static_cast<int64_t>(gr) * num_n_blocks + bid_n) * 16 + r;
            part_vals[out_off] = s_top_val[lr][r];
            part_ids[out_off] = s_top_id[lr][r];
        }
    }
}

// Final Exact Rank-Local Top-16 Merge Kernel:
//   - Grid: (M, 1, 1), Block: (128, 1, 1) (8 half-warps of 16 lanes).
//   - Merges [M, num_n_blocks, 16] partials into exact descending rank-local
//     (out_vals_f32 [M, 16], out_ids_i32 [M, 16]), applying monotonic multiplier/softcap
//     and padding validity mask, ready for shortlist_gather_collective!
extern "C" __global__ __launch_bounds__(128, 6) void hx_plain8_topk16_merge_sm89(
    const float* __restrict__ part_vals,
    const int32_t* __restrict__ part_ids,
    float* __restrict__ out_vals,
    int32_t* __restrict__ out_ids,
    int32_t M,
    int32_t num_n_blocks,
    int32_t vocab_size,
    float multiplier,
    float softcap
) {
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int hw = tid >> 4;       // 0..7
    const int r = tid & 15;        // 0..15
    const int hw_hi = (lane >> 4);
    const uint32_t hw_mask = hw_hi ? 0xFFFF0000u : 0x0000FFFFu;
    const int hw_base = hw_hi << 4;

    float top_v = -INFINITY;
    int32_t top_id = TOPK_SENTINEL_ID;
    float min_v = -INFINITY;
    int32_t min_id = TOPK_SENTINEL_ID;
    int min_r = 15;

    const int64_t row_base = static_cast<int64_t>(m) * num_n_blocks * 16;

    // Phase 1: 8 half-warps reduce num_n_blocks in parallel
    for (int b = hw; b < num_n_blocks; b += 8) {
        const float v = part_vals[row_base + static_cast<int64_t>(b) * 16 + r];
        const int32_t cid = part_ids[row_base + static_cast<int64_t>(b) * 16 + r];
        const bool cand = (cid != TOPK_SENTINEL_ID) && topk_better(v, cid, min_v, min_id);
        const uint32_t ballot = __ballot_sync(hw_mask, cand);
        uint32_t mask = hw_hi ? (ballot >> 16) : (ballot & 0xFFFFu);
        while (mask != 0u) {
            const int src_r = __ffs(static_cast<int>(mask)) - 1;
            mask &= (mask - 1u);
            const float cv = __shfl_sync(hw_mask, v, hw_base + src_r);
            const int32_t id = __shfl_sync(hw_mask, cid, hw_base + src_r);
            if (topk_better(cv, id, min_v, min_id)) {
                if (r == min_r) {
                    top_v = cv;
                    top_id = id;
                }
                halfwarp_find_min16(top_v, top_id, r, hw_mask, min_v, min_id, min_r);
            }
        }
    }

    __shared__ float s_vals[8][16];
    __shared__ int32_t s_ids[8][16];
    s_vals[hw][r] = top_v;
    s_ids[hw][r] = top_id;
    __syncthreads();

    // Phase 2: Half-warp 0 merges the 7 remaining half-warp lists into exact final top-16
    if (hw == 0) {
        #pragma unroll
        for (int other = 1; other < 8; ++other) {
            const float v = s_vals[other][r];
            const int32_t cid = s_ids[other][r];
            const bool cand = (cid != TOPK_SENTINEL_ID) && topk_better(v, cid, min_v, min_id);
            uint32_t mask = __ballot_sync(0x0000FFFFu, cand) & 0xFFFFu;
            while (mask != 0u) {
                const int src_r = __ffs(static_cast<int>(mask)) - 1;
                mask &= (mask - 1u);
                const float cv = __shfl_sync(0x0000FFFFu, v, src_r);
                const int32_t id = __shfl_sync(0x0000FFFFu, cid, src_r);
                if (topk_better(cv, id, min_v, min_id)) {
                    if (r == min_r) {
                        top_v = cv;
                        top_id = id;
                    }
                    halfwarp_find_min16(top_v, top_id, r, 0x0000FFFFu, min_v, min_id, min_r);
                }
            }
        }

        // Phase 3: 16-lane bitonic sort (descending by value, ascending by token ID)
        #pragma unroll
        for (int size = 2; size <= 16; size <<= 1) {
            const bool dir = ((r & size) == 0);
            #pragma unroll
            for (int stride = size >> 1; stride >= 1; stride >>= 1) {
                const float ov = __shfl_xor_sync(0x0000FFFFu, top_v, stride);
                const int32_t oid = __shfl_xor_sync(0x0000FFFFu, top_id, stride);
                const bool partner_hi = ((r & stride) != 0);
                const bool o_better = topk_better(ov, oid, top_v, top_id);
                const bool t_better = topk_better(top_v, top_id, ov, oid);
                if ((dir != partner_hi) ? o_better : t_better) {
                    top_v = ov;
                    top_id = oid;
                }
            }
        }

        // Phase 4: Apply monotonic post-transform + exact out-of-vocab masking
        if (top_id == TOPK_SENTINEL_ID) {
            top_v = -INFINITY;
            top_id = vocab_size;
        } else if (top_id >= vocab_size || top_id < 0) {
            top_v = -INFINITY;
        } else if (multiplier == 1.0f && !(softcap > 0.0f)) {
            top_v = apply_logit_transform(top_v, multiplier, softcap);
        }

        out_vals[static_cast<int64_t>(m) * 16 + r] = top_v;
        out_ids[static_cast<int64_t>(m) * 16 + r] = top_id;
    }
}
