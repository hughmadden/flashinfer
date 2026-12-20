// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) HexInt8 (HX8) & HexInt6 (HX6) Kernels
//
// Unified MMA-aligned SoA weight buffers serving BOTH decode and prefill:
//   - HX8 dense: w_packed [N/16, K/128, 4, 4, 32] u32, s_packed [N/16, K/128, 16] f16
//   - HX6 MoE:   w_packed [E, N/16, K/128, 4, 3, 32] u32, s_packed [E, N/16, K/128, 16] f16
//
// Implemented SM89 Kernels (all 0 bytes stack, 0 spill stores, 0 spill loads):
//   - Weight Repack: hx8_repack_sm89, hx6_repack_sm89
//   - Activation Prep / Zero: hx_prep_rht128_{bf16,f16,int8}_sm89,
//     hx8_swiglu_rht128_int8_sm89 (fused SwiGLU + RHT-128 + INT8 transition), hx_zero_f32_sm89
//   - HX8 Decode (M<=8, W8A16): exact 0x6400 s8->f16x2 + Swap-AB mma.m16n8k16
//     (hx8_decode_tc_m1_fused_sm89, hx8_decode_tc_m8_fused_sm89, hx8_decode_tc_w8a16_sm89)
//   - HX8 Narrow-N (N<=64, M>8, exact W8A16): Dual-Side Inverse-RHT hx8_unrht_bf16_sm89
//     + 2-stage cp.async.cg BF16 TC GEMM hx8_gemm_bf16_n32_sm89
//   - HX8 Mid/Prefill (N>64, M>8, W8A8 m16n8k32 + 0x4B400000): 2-stage async-B
//     hx8_gemm_w8a8_m32n64_sm89, 3-stage zero-bank-conflict async-scale
//     hx8_gemm_w8a8_m64n64_sm89 & hx8_gemm_w8a8_m64n128_sm89, and Wave 4 2-stage
//     BM=128 dense prefill hx8_gemm_w8a8_m128n128_sm89 & hx8_gemm_w8a8_m128n64_sm89
//     (BM=128 2-stage dense prefill schedule inspired by MiaAI-Lab / TensorFold
//      Morrowmake qmmf.cu / cuda_tiles.zig; adapted to HexInt8 g128 + RHT-128 on
//      both sm_89 and sm_121a with zero precision shortcuts).
//   - HX6 Route Grouping (E<=1024): fused small-batch hx6_prep_and_route_small_sm89
//     (T<=8, bitonic sort in parallel with RHT-128), 512-thread 4-bank hx6_route_group_sm89,
//     & 32-CTA parallel hx6_route_hist_multi_sm89 + hx6_route_scatter_multi_sm89 (routes>1024)
//   - HX6 MoE Decode (W6A16): 0x4300 BF16 Swap-AB TC + fused SwiGLU+RHT-128 FC1
//     (ks1/2/4/8), double-buffered SMEM X FC2 (bn64/128, fused/non-fused TopK reduce)
//   - HX6 MoE Verify (W6A8 BM=16, M=16..255): direct-to-reg mma.m16n8k32
//     hx6_moe_verify_fc1_bm16_sm89 (fused SwiGLU+RHT-128+INT8 quant -> mid_q8/mid_s)
//     & pinned-SMEM multi-N-tile hx6_moe_verify_fc2_bm16_sm89 (I=128..512, 4x sub_tiles)
//   - HX6 MoE Prefill (W6A8): BM=64 FC1/FC2 (adaptive L2::evict_first & async scales),
//     multi-N-tile pinned-SMEM hx6_moe_prefill_fc2_n512_nofinal_sm89 + 114-SM
//     hx6_accum_to_bf16_sm89 (T>1024), & 512-thread 3-stage BM=128 FC1/FC2 (rpe>=256)
//   - Cross-CTA Barriers: full-CTA .gpu release/acquire fence + atom.add.acq_rel.gpu + ldcg
// ============================================================================

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <math.h>

static constexpr uint32_t MAGIC_I32_BITS = 0x4B400000u; // 1.5 * 2^23 = 12582912.0f
static constexpr float INV_SQRT128 = 0.08838834764831844f;
static constexpr int ROUTE_MAX_EXPERTS_SMEM = 1024;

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

__device__ __forceinline__ void cp_async_cg_16(uint32_t smem_addr, const void* gmem_ptr) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_cg_16_evict(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t policy
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::128B.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(policy));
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

__device__ __forceinline__ float4 ldcg_f32x4(const float4* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

// Sound cross-CTA release/acquire arrival barrier for split-K & fused-reduce epilogues:
//   1. ALL threads flush their global writes with .gpu release scope before __syncthreads().
//   2. tid==0 executes atom.add.acq_rel.gpu.global.u32 on the arrival flag.
//   3. Single winning CTA executes full-CTA .gpu acquire fence (L1 coherence) before reading partials.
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

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" :::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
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

__device__ __forceinline__ void mma_bf16_f32_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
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

// Magic-bias 0x4B400000 int32 -> fp32 block promotion (exact for |sum| < 2^22)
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

__device__ __forceinline__ float a8_magic_scale(int32_t magic_bits, float scale) {
    float out;
    asm("{\n\t"
        ".reg .f32 t;\n\t"
        "mov.b32 t, %1;\n\t"
        "sub.rn.f32 t, t, 0f4B400000;\n\t"
        "mul.rn.f32 %0, t, %2;\n\t"
        "}"
        : "=f"(out)
        : "r"(magic_bits), "f"(scale));
    return out;
}

// Pack 4 floats -> int8x4 via 0x4B400000 magic-add rounding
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

// Fast 4x 6-bit (in low 24 bits, biased +32 in [0..63]) -> u8x4 ([0..63] per byte)
__device__ __forceinline__ uint32_t unpack_4x6b_to_u8x4(uint32_t g) {
    return (g & 0x0000003Fu)
         | ((g << 2) & 0x00003F00u)
         | ((g << 4) & 0x003F0000u)
         | ((g << 6) & 0x3F000000u);
}

// Fast 4x 6-bit -> s8x4 ([-32..31] two's complement per byte)
__device__ __forceinline__ uint32_t unpack_4x6b_to_s8x4(uint32_t g) {
    uint32_t u = unpack_4x6b_to_u8x4(g);
    return (u + 0x60606060u) ^ 0x80808080u;
}

__device__ __forceinline__ void unpack_16x6b_to_s8x4x4(
    uint32_t p0, uint32_t p1, uint32_t p2,
    uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3
) {
    s0 = unpack_4x6b_to_s8x4(p0);
    s1 = unpack_4x6b_to_s8x4(__funnelshift_r(p0, p1, 24));
    s2 = unpack_4x6b_to_s8x4(__funnelshift_r(p1, p2, 16));
    s3 = unpack_4x6b_to_s8x4(p2 >> 8);
}

// Convert u8x4 (each byte c in [0..63]) -> 2x bf16x2 representing (128.0 + c) = (160.0 + q)
__device__ __forceinline__ void u8x4_6b_to_bf16x2_pair(
    uint32_t u, uint32_t& bf_lo, uint32_t& bf_hi
) {
    bf_lo = __byte_perm(u, 0x43004300u, 0x5150u);
    bf_hi = __byte_perm(u, 0x43004300u, 0x5352u);
}

__device__ __forceinline__ uint32_t f32_pair_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ uint32_t f32_pair_to_f16x2_u32(float lo, float hi) {
    __half2 h2 = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h2);
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float f16_u16_to_f32(uint16_t h) {
    __half_raw r;
    r.x = h;
    return __half2float(__half(r));
}

__device__ __forceinline__ float silu_mul(float g, float u) {
    return (g / (1.0f + __expf(-g))) * u;
}

__device__ __forceinline__ float apply_sign_bit(float v, uint32_t bit0) {
    return __uint_as_float(__float_as_uint(v) ^ ((bit0 & 1u) << 31));
}

// Warp-level Sylvester FWHT-128 (32 lanes x 4 contiguous floats = 128)
__device__ __forceinline__ void fwht128_warp4_contig(
    float& v0, float& v1, float& v2, float& v3, uint32_t lane
) {
    float a0 = v0 + v1, a1 = v0 - v1;
    float a2 = v2 + v3, a3 = v2 - v3;
    v0 = a0 + a2; v1 = a1 + a3; v2 = a0 - a2; v3 = a1 - a3;
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 16u; mask <<= 1) {
        float p0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        float p1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        float p2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        float p3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        bool hi = (lane & mask) != 0u;
        v0 = hi ? (p0 - v0) : (v0 + p0);
        v1 = hi ? (p1 - v1) : (v1 + p1);
        v2 = hi ? (p2 - v2) : (v2 + p2);
        v3 = hi ? (p3 - v3) : (v3 + p3);
    }
    v0 *= INV_SQRT128; v1 *= INV_SQRT128; v2 *= INV_SQRT128; v3 *= INV_SQRT128;
}

__device__ __forceinline__ void fwht8_local(float v[8]) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1];
    float a2 = v[2] + v[3], a3 = v[2] - v[3];
    float a4 = v[4] + v[5], a5 = v[4] - v[5];
    float a6 = v[6] + v[7], a7 = v[6] - v[7];

    float b0 = a0 + a2, b1 = a1 + a3, b2 = a0 - a2, b3 = a1 - a3;
    float b4 = a4 + a6, b5 = a5 + a7, b6 = a4 - a6, b7 = a5 - a7;

    v[0] = b0 + b4; v[1] = b1 + b5; v[2] = b2 + b6; v[3] = b3 + b7;
    v[4] = b0 - b4; v[5] = b1 - b5; v[6] = b2 - b6; v[7] = b3 - b7;
}

// Half-warp Sylvester FWHT-128 (16 lanes x 8 contiguous floats = 128)
__device__ __forceinline__ void fwht128_halfwarp8_contig(float v[8], uint32_t lane) {
    const uint32_t hw_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    fwht8_local(v);
    #pragma unroll
    for (uint32_t mask = 1u; mask <= 8u; mask <<= 1) {
        bool hi = (lane & mask) != 0u;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float p = __shfl_xor_sync(hw_mask, v[j], mask);
            v[j] = hi ? (p - v[j]) : (v[j] + p);
        }
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] *= INV_SQRT128;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1)
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    return v;
}

__device__ __forceinline__ int read_num_valid_tokens(
    const void* nvt_ptr, int32_t nvt_is_i64, int T_cap
) {
    if (nvt_ptr == nullptr) return T_cap;
    int64_t v = nvt_is_i64
        ? *reinterpret_cast<const int64_t*>(nvt_ptr)
        : static_cast<int64_t>(*reinterpret_cast<const int32_t*>(nvt_ptr));
    if (v < 0) return 0;
    if (v > T_cap) return T_cap;
    return static_cast<int>(v);
}

__device__ __forceinline__ float load_router_weight(
    const void* rw_ptr, int32_t rw_is_bf16, int idx
) {
    if (rw_is_bf16) {
        uint16_t raw = __ldg(&reinterpret_cast<const uint16_t*>(rw_ptr)[idx]);
        return __uint_as_float(static_cast<uint32_t>(raw) << 16);
    }
    return __ldg(&reinterpret_cast<const float*>(rw_ptr)[idx]);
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

// ============================================================================
// 1. Weight Repack Kernels (HX8 & HX6 -> Unified SoA MMA-Aligned Layout)
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 4) void hx8_repack_sm89(
    const int8_t* __restrict__ w_i8,
    const uint16_t* __restrict__ scale_f16,
    uint32_t* __restrict__ w_packed,
    uint16_t* __restrict__ s_packed,
    int32_t N,
    int32_t K
) {
    const int n16 = N >> 4;
    const int num_kb = K >> 7;
    const int total_warps = n16 * num_kb * 4;
    const int warp_global = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (warp_global >= total_warps) return;

    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int t = lane & 3;

    const int k_sub = warp_global & 3;
    const int nt_kb = warp_global >> 2;
    const int nt = nt_kb / num_kb;
    const int kb = nt_kb - nt * num_kb;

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

    const int64_t dst_base = static_cast<int64_t>(warp_global) * 128;
    w_packed[dst_base + 0 * 32 + lane] = b_lo_k0;
    w_packed[dst_base + 1 * 32 + lane] = b_lo_k16;
    w_packed[dst_base + 2 * 32 + lane] = b_hi_k0;
    w_packed[dst_base + 3 * 32 + lane] = b_hi_k16;

    if (k_sub == 0 && lane < 16) {
        s_packed[static_cast<int64_t>(nt_kb) * 16 + lane] =
            scale_f16[static_cast<int64_t>(nt * 16 + lane) * num_kb + kb];
    }
}

__device__ __forceinline__ uint32_t extract_4x6b_from_3u32(
    uint32_t p0, uint32_t p1, uint32_t p2, int t
) {
    if (t == 0) return p0 & 0xFFFFFFu;
    if (t == 1) return __funnelshift_r(p0, p1, 24) & 0xFFFFFFu;
    if (t == 2) return __funnelshift_r(p1, p2, 16) & 0xFFFFFFu;
    return (p2 >> 8) & 0xFFFFFFu;
}

extern "C" __global__ __launch_bounds__(128, 4) void hx6_repack_sm89(
    const uint32_t* __restrict__ w_u32,
    const uint16_t* __restrict__ scale_f16,
    uint32_t* __restrict__ w_packed,
    uint16_t* __restrict__ s_packed,
    int32_t E,
    int32_t N,
    int32_t K
) {
    const int n16 = N >> 4;
    const int num_kb = K >> 7;
    const int64_t total_warps = static_cast<int64_t>(E) * n16 * num_kb * 4;
    const int64_t warp_global = static_cast<int64_t>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    if (warp_global >= total_warps) return;

    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int t = lane & 3;

    const int k_sub = static_cast<int>(warp_global & 3);
    const int64_t e_nt_kb = warp_global >> 2;
    const int kb = static_cast<int>(e_nt_kb % num_kb);
    const int64_t e_nt = e_nt_kb / num_kb;
    const int nt = static_cast<int>(e_nt % n16);
    const int e = static_cast<int>(e_nt / n16);

    const int row_stride_u32 = (K >> 4) * 3;
    const int row_lo = nt * 16 + group;
    const int row_hi = row_lo + 8;
    const int k16_0 = kb * 8 + k_sub * 2;
    const int k16_1 = k16_0 + 1;

    const int64_t e_row_base = static_cast<int64_t>(e) * N;
    const uint32_t* rlo0 = &w_u32[(e_row_base + row_lo) * row_stride_u32 + k16_0 * 3];
    const uint32_t* rlo1 = &w_u32[(e_row_base + row_lo) * row_stride_u32 + k16_1 * 3];
    const uint32_t* rhi0 = &w_u32[(e_row_base + row_hi) * row_stride_u32 + k16_0 * 3];
    const uint32_t* rhi1 = &w_u32[(e_row_base + row_hi) * row_stride_u32 + k16_1 * 3];

    const uint32_t g0 = extract_4x6b_from_3u32(__ldg(&rlo0[0]), __ldg(&rlo0[1]), __ldg(&rlo0[2]), t);
    const uint32_t g1 = extract_4x6b_from_3u32(__ldg(&rlo1[0]), __ldg(&rlo1[1]), __ldg(&rlo1[2]), t);
    const uint32_t g2 = extract_4x6b_from_3u32(__ldg(&rhi0[0]), __ldg(&rhi0[1]), __ldg(&rhi0[2]), t);
    const uint32_t g3 = extract_4x6b_from_3u32(__ldg(&rhi1[0]), __ldg(&rhi1[1]), __ldg(&rhi1[2]), t);

    const uint32_t p0 = g0 | (g1 << 24);
    const uint32_t p1 = (g1 >> 8) | (g2 << 16);
    const uint32_t p2 = (g2 >> 16) | (g3 << 8);

    const int64_t dst_base = warp_global * 96;
    w_packed[dst_base + 0 * 32 + lane] = p0;
    w_packed[dst_base + 1 * 32 + lane] = p1;
    w_packed[dst_base + 2 * 32 + lane] = p2;

    if (k_sub == 0 && lane < 16) {
        s_packed[e_nt_kb * 16 + lane] =
            scale_f16[(e_row_base + nt * 16 + lane) * num_kb + kb];
    }
}

// ============================================================================
// 2. Activation Prep Kernels (RHT-128 -> BF16+Bias, FP16+SafeScale, INT8+Scale)
// ============================================================================

extern "C" __global__ __launch_bounds__(64, 4) void hx_prep_rht128_bf16_sm89(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ sign_bits,
    uint16_t* __restrict__ X_rot,
    float* __restrict__ X_bias,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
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
    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, M);
    const int num_kb = K >> 7;
    const int warp_global = blockIdx.x * 2 + (threadIdx.x >> 5);
    if (warp_global >= n_valid * num_kb) return;

    const uint32_t lane = threadIdx.x & 31u;
    const int m = warp_global / num_kb;
    const int kb = warp_global - m * num_kb;
    const int k0 = kb << 7;

    uint2 raw = *reinterpret_cast<const uint2*>(
        &X[static_cast<int64_t>(m) * K + k0 + 4 * lane]);
    float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

    uint32_t sb = __ldg(&sign_bits[(kb << 2) + (lane >> 3)]);
    uint32_t nib = sb >> ((lane & 7u) << 2);
    float v0 = apply_sign_bit(fl0.x, nib);
    float v1 = apply_sign_bit(fl0.y, nib >> 1);
    float v2 = apply_sign_bit(fl1.x, nib >> 2);
    float v3 = apply_sign_bit(fl1.y, nib >> 3);

    fwht128_warp4_contig(v0, v1, v2, v3, lane);

    __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&o0);
    out2.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(&X_rot[static_cast<int64_t>(m) * K + k0 + 4 * lane]) = out2;

    if (X_bias != nullptr) {
        float2 r0 = __bfloat1622float2(o0);
        float2 r1 = __bfloat1622float2(o1);
        float s = warp_reduce_sum((r0.x + r0.y) + (r1.x + r1.y));
        if (lane == 0u) {
            X_bias[static_cast<int64_t>(m) * num_kb + kb] = -160.0f * s;
        }
    }
}

// RHT-128 -> safe range-scaled FP16 [M, K] + FP32 block scale [M, K/128]
// Used by HX8 Swap-AB FP16 Tensor-Core decode (M=1..8): 10-bit mantissa, zero overflow!
extern "C" __global__ __launch_bounds__(64, 4) void hx_prep_rht128_f16_sm89(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ sign_bits,
    uint16_t* __restrict__ X_rot_f16,
    float* __restrict__ X_rot_s,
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

    uint32_t sb = __ldg(&sign_bits[(kb << 2) + (lane >> 3)]);
    uint32_t nib = sb >> ((lane & 7u) << 2);
    float v0 = apply_sign_bit(fl0.x, nib);
    float v1 = apply_sign_bit(fl0.y, nib >> 1);
    float v2 = apply_sign_bit(fl1.x, nib >> 2);
    float v3 = apply_sign_bit(fl1.y, nib >> 3);

    fwht128_warp4_contig(v0, v1, v2, v3, lane);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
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
    out2.x = f32_pair_to_f16x2_u32(v0 * inv, v1 * inv);
    out2.y = f32_pair_to_f16x2_u32(v2 * inv, v3 * inv);
    *reinterpret_cast<uint2*>(&X_rot_f16[static_cast<int64_t>(m) * K + k0 + 4 * lane]) = out2;
    if (lane == 0u) {
        X_rot_s[static_cast<int64_t>(m) * num_kb + kb] = sc;
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void hx_prep_rht128_int8_sm89(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
    uint32_t* __restrict__ clear_flags,
    int32_t num_clear_flags,
    float* __restrict__ zero_f32,
    int64_t num_zero_f32,
    int32_t M,
    int32_t K
) {
    if (blockIdx.x == 0 && clear_flags != nullptr) {
        for (int i = threadIdx.x; i < num_clear_flags; i += blockDim.x) {
            clear_flags[i] = 0u;
        }
    }
    if (zero_f32 != nullptr) {
        const int64_t n4 = num_zero_f32 >> 2;
        const int64_t gtid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
        const float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t i = gtid; i < n4; i += stride) {
            reinterpret_cast<float4*>(zero_f32)[i] = z;
        }
        const int64_t tail = n4 << 2;
        if (tail + gtid < num_zero_f32) {
            zero_f32[tail + gtid] = 0.0f;
        }
    }
    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, M);
    const int num_kb = K >> 7;
    const int total_blks = n_valid * num_kb;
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
        uint32_t sb = __ldg(&sign_bits[(kb << 2) + (h >> 2)]);
        uint32_t byte_s = sb >> ((h & 3u) << 3);
        uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            v[2 * p + 0] = apply_sign_bit(fl.x, byte_s >> (2 * p + 0));
            v[2 * p + 1] = apply_sign_bit(fl.y, byte_s >> (2 * p + 1));
        }
    }

    fwht128_halfwarp8_contig(v, lane);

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

// Fused SwiGLU + RHT-128 + Dynamic INT8 Transition (Wave 4 Upgrade P1).
// Eliminates the intermediate [M, K] BF16 round-trip and separate hx_prep_rht128_int8 launch
// between shared_expert.gate_up [M, 2*K] (gate first, then up) and shared_expert.down (HX8).
// Attribution: per-block dense prefill activation fusion pattern inspired by MiaAI-Lab / TensorFold.
extern "C" __global__ __launch_bounds__(256, 4) void hx8_swiglu_rht128_int8_sm89(
    const uint16_t* __restrict__ gate_up,
    const uint32_t* __restrict__ sign_bits,
    int8_t* __restrict__ X_q,
    float* __restrict__ X_s,
    uint32_t* __restrict__ clear_flags,
    int32_t num_clear_flags,
    int32_t M,
    int32_t K,
    int32_t round_silu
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
        const int64_t row_base = static_cast<int64_t>(m) * (static_cast<int64_t>(K) << 1);
        const uint4 g_raw = *reinterpret_cast<const uint4*>(&gate_up[row_base + k0 + 8u * h]);
        const uint4 u_raw = *reinterpret_cast<const uint4*>(&gate_up[row_base + K + k0 + 8u * h]);
        const uint32_t sb = __ldg(&sign_bits[(kb << 2) + (h >> 2)]);
        const uint32_t byte_s = sb >> ((h & 3u) << 3);
        const uint32_t gs[4] = {g_raw.x, g_raw.y, g_raw.z, g_raw.w};
        const uint32_t us[4] = {u_raw.x, u_raw.y, u_raw.z, u_raw.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const float2 gfl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&gs[p]));
            const float2 ufl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&us[p]));
            float sg0 = gfl.x / (1.0f + __expf(-gfl.x));
            float sg1 = gfl.y / (1.0f + __expf(-gfl.y));
            if (round_silu) {
                const __nv_bfloat162 sgb = __floats2bfloat162_rn(sg0, sg1);
                const float2 sgf = __bfloat1622float2(sgb);
                sg0 = sgf.x;
                sg1 = sgf.y;
            }
            const __nv_bfloat162 prod_bf = __floats2bfloat162_rn(sg0 * ufl.x, sg1 * ufl.y);
            const float2 prod = __bfloat1622float2(prod_bf);
            v[2 * p + 0] = apply_sign_bit(prod.x, byte_s >> (2 * p + 0));
            v[2 * p + 1] = apply_sign_bit(prod.y, byte_s >> (2 * p + 1));
        }
    }

    fwht128_halfwarp8_contig(v, lane);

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

extern "C" __global__ __launch_bounds__(256, 4) void hx_zero_f32_sm89(
    float* __restrict__ ptr,
    int64_t num_floats
) {
    const int64_t n4 = num_floats >> 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    float4 z = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int64_t i = idx; i < n4; i += stride) {
        reinterpret_cast<float4*>(ptr)[i] = z;
    }
    const int64_t tail_start = n4 << 2;
    if (tail_start + idx < num_floats) {
        ptr[tail_start + idx] = 0.0f;
    }
}

// ============================================================================
// 3. Dense HX8 Linear Kernels
// ============================================================================

// Single-launch ZERO-SYNC Fused RHT-128 + Swap-AB FP16 TC-GEMV for M = 1!
// Processes 2 consecutive N16 strips (32 rows/CTA -> 64 CTAs on N=2048 = 1 wave!),
// reusing register-resident fwht128 across BOTH strips with ZERO SMEM for X!
extern "C" __global__ __launch_bounds__(128, 8) void hx8_decode_tc_m1_fused_sm89(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ sign_bits,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t N,
    int32_t K
) {
    const int n16 = N >> 4;
    const int nt0 = blockIdx.x * 2;
    const int nt1 = nt0 + 1;
    const bool has_nt1 = (nt1 < n16);
    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const uint64_t policy = make_evict_first_policy();

    const int64_t w_nt0_base = static_cast<int64_t>(nt0) * num_kb * 512;
    const int64_t s_nt0_base = static_cast<int64_t>(nt0) * num_kb * 16;
    const int64_t w_nt1_base = static_cast<int64_t>(has_nt1 ? nt1 : nt0) * num_kb * 512;
    const int64_t s_nt1_base = static_cast<int64_t>(has_nt1 ? nt1 : nt0) * num_kb * 16;

    float facc0_a = 0.0f, facc2_a = 0.0f;
    float facc0_b = 0.0f, facc2_b = 0.0f;

    for (int kb = warp; kb < num_kb; kb += 4) {
        const uint32_t* w_kb0 = w_packed + w_nt0_base + static_cast<int64_t>(kb) * 512;
        uint32_t w0 = ld_nc_evict_u32(w_kb0 + 0 * 32 + lane, policy);
        uint32_t w1 = ld_nc_evict_u32(w_kb0 + 1 * 32 + lane, policy);
        uint32_t w2 = ld_nc_evict_u32(w_kb0 + 2 * 32 + lane, policy);
        uint32_t w3 = ld_nc_evict_u32(w_kb0 + 3 * 32 + lane, policy);

        const int k0 = kb << 7;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(&X_bf16[k0 + 4 * lane]));
        float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        uint32_t sb = __ldg(&sign_bits[(kb << 2) + (lane >> 3)]);
        uint32_t nib = sb >> ((lane & 7u) << 2);
        float v0 = apply_sign_bit(fl0.x, nib);
        float v1 = apply_sign_bit(fl0.y, nib >> 1);
        float v2 = apply_sign_bit(fl1.x, nib >> 2);
        float v3 = apply_sign_bit(fl1.y, nib >> 3);
        fwht128_warp4_contig(v0, v1, v2, v3, lane);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));

        float sc = 1.0f, inv = 1.0f;
        if (amax <= 1e-30f) {
            sc = 0.0f; inv = 0.0f;
        } else if (amax > 4096.0f || amax < 1e-2f) {
            sc = amax * (1.0f / 4096.0f);
            inv = 4096.0f / amax;
        }
        const uint32_t xl_x = f32_pair_to_f16x2_u32(v0 * inv, v1 * inv);
        const uint32_t xl_y = f32_pair_to_f16x2_u32(v2 * inv, v3 * inv);

        const uint32_t* w_kb1 = w_packed + w_nt1_base + static_cast<int64_t>(kb) * 512;

        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
            if (k_sub < 3) {
                const uint32_t* wn = w_kb0 + (k_sub + 1) * 128;
                nw0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                nw1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                nw2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                nw3 = ld_nc_evict_u32(wn + 3 * 32 + lane, policy);
            } else if (has_nt1) {
                nw0 = ld_nc_evict_u32(w_kb1 + 0 * 32 + lane, policy);
                nw1 = ld_nc_evict_u32(w_kb1 + 1 * 32 + lane, policy);
                nw2 = ld_nc_evict_u32(w_kb1 + 2 * 32 + lane, policy);
                nw3 = ld_nc_evict_u32(w_kb1 + 3 * 32 + lane, policy);
            }
            const int src0 = k_sub * 8 + t;
            const int src1 = k_sub * 8 + 4 + t;
            uint32_t x0x = __shfl_sync(0xFFFFFFFFu, xl_x, src0);
            uint32_t x0y = __shfl_sync(0xFFFFFFFFu, xl_y, src0);
            uint32_t x1x = __shfl_sync(0xFFFFFFFFu, xl_x, src1);
            uint32_t x1y = __shfl_sync(0xFFFFFFFFu, xl_y, src1);
            if (grp != 0) {
                x0x = 0u; x0y = 0u; x1x = 0u; x1y = 0u;
            }

            uint32_t a0, a1, a2, a3;
            s8x4_to_f16x2_pair(w0, a0, a2);
            s8x4_to_f16x2_pair(w2, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0x, x0y, bacc[0], bacc[1], bacc[2], bacc[3]);

            s8x4_to_f16x2_pair(w1, a0, a2);
            s8x4_to_f16x2_pair(w3, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1x, x1y, bacc[0], bacc[1], bacc[2], bacc[3]);

            w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
        }
        if (t == 0) {
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt0_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt0_base + kb * 16 + grp + 8]));
            facc0_a = fmaf(bacc[0], sw0 * sc, facc0_a);
            facc2_a = fmaf(bacc[2], sw1 * sc, facc2_a);
        }

        if (has_nt1) {
            bacc[0] = bacc[1] = bacc[2] = bacc[3] = 0.0f;
            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
                if (k_sub < 3) {
                    const uint32_t* wn = w_kb1 + (k_sub + 1) * 128;
                    nw0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                    nw1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                    nw2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                    nw3 = ld_nc_evict_u32(wn + 3 * 32 + lane, policy);
                }
                const int src0 = k_sub * 8 + t;
                const int src1 = k_sub * 8 + 4 + t;
                uint32_t x0x = __shfl_sync(0xFFFFFFFFu, xl_x, src0);
                uint32_t x0y = __shfl_sync(0xFFFFFFFFu, xl_y, src0);
                uint32_t x1x = __shfl_sync(0xFFFFFFFFu, xl_x, src1);
                uint32_t x1y = __shfl_sync(0xFFFFFFFFu, xl_y, src1);
                if (grp != 0) {
                    x0x = 0u; x0y = 0u; x1x = 0u; x1y = 0u;
                }

                uint32_t a0, a1, a2, a3;
                s8x4_to_f16x2_pair(w0, a0, a2);
                s8x4_to_f16x2_pair(w2, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0x, x0y, bacc[0], bacc[1], bacc[2], bacc[3]);

                s8x4_to_f16x2_pair(w1, a0, a2);
                s8x4_to_f16x2_pair(w3, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1x, x1y, bacc[0], bacc[1], bacc[2], bacc[3]);

                w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
            }
            if (t == 0) {
                const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt1_base + kb * 16 + grp]));
                const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt1_base + kb * 16 + grp + 8]));
                facc0_b = fmaf(bacc[0], sw0 * sc, facc0_b);
                facc2_b = fmaf(bacc[2], sw1 * sc, facc2_b);
            }
        }
    }

    __shared__ float s_red[4][32];
    if (t == 0) {
        s_red[warp][grp] = facc0_a;
        s_red[warp][grp + 8] = facc2_a;
        s_red[warp][16 + grp] = facc0_b;
        s_red[warp][16 + grp + 8] = facc2_b;
    }
    __syncthreads();

    const int out_pairs = has_nt1 ? 16 : 8;
    if (tid < out_pairs) {
        const int r2 = tid * 2;
        const float v0 = s_red[0][r2] + s_red[1][r2] + s_red[2][r2] + s_red[3][r2];
        const float v1 = s_red[0][r2 + 1] + s_red[1][r2 + 1] + s_red[2][r2 + 1] + s_red[3][r2 + 1];
        *reinterpret_cast<uint32_t*>(&output[nt0 * 16 + r2]) = f32_pair_to_bf16x2_u32(v0, v1);
    }
}

// Single-launch 256-thread (8-warp, 16-halfwarp) Fused RHT-128 + Swap-AB FP16 TC-GEMV
// for 1 <= M <= 8, num_kb <= 4 (K <= 512)!
// For K=256 (num_kb=2, total_slices=8): ALL 8 (kb, k_sub) weight slices issue in ONE
// DRAM round-trip BEFORE FWHT-128, ALL M*2 <= 16 blocks transform in ONE half-warp pass,
// and ALL 8 slices execute in ONE MMA step (ZERO K-loop)!
extern "C" __global__ __launch_bounds__(256, 4) void hx8_decode_tc_m8_fused_sm89(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ sign_bits,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    const int nt = blockIdx.x;
    const int num_kb = K >> 7;
    const int total_slices = num_kb << 2; // num_kb * 4 (<= 16)
    const int tid = threadIdx.x;
    const int warp = tid >> 5;            // 0..7
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    const uint64_t policy = make_evict_first_policy();
    const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 512;
    const int64_t s_nt_base = static_cast<int64_t>(nt) * num_kb * 16;

    // Issue initial cold-DRAM weight loads across ALL 8 warps FIRST!
    uint32_t w0 = 0u, w1 = 0u, w2 = 0u, w3 = 0u;
    if (warp < total_slices) {
        const uint32_t* w_init = w_packed + w_nt_base + static_cast<int64_t>(warp) * 128;
        w0 = ld_nc_evict_u32(w_init + 0 * 32 + lane, policy);
        w1 = ld_nc_evict_u32(w_init + 1 * 32 + lane, policy);
        w2 = ld_nc_evict_u32(w_init + 2 * 32 + lane, policy);
        w3 = ld_nc_evict_u32(w_init + 3 * 32 + lane, policy);
    }

    __shared__ union {
        struct {
            __align__(16) uint16_t sx[8][4 * 128]; // 8,192 B (covers M<=8, num_kb<=4)
            float sxs[8][4];                       //   128 B
        } x;
        float red[8][8][16];                       // 4,096 B
    } smem;

    // 16 half-warps transform all M * num_kb blocks (<= 16 for K=256 -> ONE pass!)
    const int hw_global = warp * 2 + (lane >> 4);
    const uint32_t h = lane & 15u;
    const int total_blks = M * num_kb;
    for (int blk = hw_global; blk < total_blks; blk += 16) {
        const int m = blk / num_kb;
        const int kb = blk - m * num_kb;
        const int k0 = kb << 7;
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            &X_bf16[static_cast<int64_t>(m) * K + k0 + 8u * h]));
        const uint32_t sb = __ldg(&sign_bits[(kb << 2) + (h >> 2)]);
        const uint32_t byte_s = sb >> ((h & 3u) << 3);
        uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            v[2 * p + 0] = apply_sign_bit(fl.x, byte_s >> (2 * p + 0));
            v[2 * p + 1] = apply_sign_bit(fl.y, byte_s >> (2 * p + 1));
        }
        fwht128_halfwarp8_contig(v, lane);

        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        const uint32_t hw_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
        #pragma unroll
        for (uint32_t mask = 8u; mask >= 1u; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, mask));

        float sc = 1.0f, inv = 1.0f;
        if (amax <= 1e-30f) {
            sc = 0.0f; inv = 0.0f;
        } else if (amax > 4096.0f || amax < 1e-2f) {
            sc = amax * (1.0f / 4096.0f);
            inv = 4096.0f / amax;
        }
        uint4 out4;
        out4.x = f32_pair_to_f16x2_u32(v[0] * inv, v[1] * inv);
        out4.y = f32_pair_to_f16x2_u32(v[2] * inv, v[3] * inv);
        out4.z = f32_pair_to_f16x2_u32(v[4] * inv, v[5] * inv);
        out4.w = f32_pair_to_f16x2_u32(v[6] * inv, v[7] * inv);
        *reinterpret_cast<uint4*>(&smem.x.sx[m][k0 + 8u * h]) = out4;
        if (h == 0u) smem.x.sxs[m][kb] = sc;
    }
    __syncthreads();

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int sl = warp; sl < total_slices; sl += 8) {
        const int kb = sl >> 2;
        const int k_sub = sl & 3;
        uint32_t nw0 = 0u, nw1 = 0u, nw2 = 0u, nw3 = 0u;
        if (sl + 8 < total_slices) {
            const uint32_t* wn = w_packed + w_nt_base + static_cast<int64_t>(sl + 8) * 128;
            nw0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
            nw1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
            nw2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
            nw3 = ld_nc_evict_u32(wn + 3 * 32 + lane, policy);
        }

        const int k_off = (kb << 7) + k_sub * 32 + t * 4;
        const uint2 x0 = valid_grp
            ? *reinterpret_cast<const uint2*>(&smem.x.sx[grp][k_off])
            : make_uint2(0u, 0u);
        const uint2 x1 = valid_grp
            ? *reinterpret_cast<const uint2*>(&smem.x.sx[grp][k_off + 16])
            : make_uint2(0u, 0u);

        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t a0, a1, a2, a3;
        s8x4_to_f16x2_pair(w0, a0, a2);
        s8x4_to_f16x2_pair(w2, a1, a3);
        mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

        s8x4_to_f16x2_pair(w1, a0, a2);
        s8x4_to_f16x2_pair(w3, a1, a3);
        mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

        const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
        const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
        const float sa0 = (m0 < M) ? smem.x.sxs[m0][kb] : 0.0f;
        const float sa1 = (m1 < M) ? smem.x.sxs[m1][kb] : 0.0f;

        facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
        facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
        facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
        facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);

        w0 = nw0; w1 = nw1; w2 = nw2; w3 = nw3;
    }

    __syncthreads();
    if (m0 < M) {
        smem.red[warp][m0][grp] = facc[0];
        smem.red[warp][m0][grp + 8] = facc[2];
    }
    if (m1 < M) {
        smem.red[warp][m1][grp] = facc[1];
        smem.red[warp][m1][grp + 8] = facc[3];
    }
    __syncthreads();

    const int total_pairs = M * 8;
    if (tid < total_pairs) {
        const int m = tid >> 3;
        const int r2 = (tid & 7) * 2;
        float v0 = 0.0f, v1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            v0 += smem.red[w][m][r2];
            v1 += smem.red[w][m][r2 + 1];
        }
        *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(m) * N + nt * 16 + r2]) =
            f32_pair_to_bf16x2_u32(v0, v1);
    }
}

// Unified Swap-AB FP16 Tensor-Core Decode GEMV for ALL M = 1..8!
// 1 CTA = 1 N16-tile (16 rows) x 4 warps splitting K, 2-stage k_sub register
// prefetching, exact 0x6400 s8->f16x2 + mma.m16n8k16.f32.f16, single-launch split_k!
extern "C" __global__ __launch_bounds__(128, 6) void hx8_decode_tc_w8a16_sm89(
    const uint16_t* __restrict__ X_rot_f16,
    const float* __restrict__ X_rot_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    float* __restrict__ split_partials,
    uint32_t* __restrict__ split_flags,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k
) {
    const int nt = blockIdx.x;
    const int ks = blockIdx.y;
    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2; // 0..7 -> token index for B AND row index for A!
    const int t = lane & 3;

    const int kb_start = (num_kb * ks) / split_k;
    const int kb_end = (num_kb * (ks + 1)) / split_k;
    const int kb_count = kb_end - kb_start;
    const uint64_t policy = make_evict_first_policy();

    const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 512;
    const int64_t s_nt_base = static_cast<int64_t>(nt) * num_kb * 16;

    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    if (kb_count >= 4) {
        for (int kb = kb_start + warp; kb < kb_end; kb += 4) {
            const uint32_t* w_kb = w_packed + w_nt_base + static_cast<int64_t>(kb) * 512;
            const int k_kb = kb << 7;

            // Software-pipelined 2-stage register prefetch across k_sub = 0..3
            uint32_t w0 = ld_nc_evict_u32(w_kb + 0 * 32 + lane, policy);
            uint32_t w1 = ld_nc_evict_u32(w_kb + 1 * 32 + lane, policy);
            uint32_t w2 = ld_nc_evict_u32(w_kb + 2 * 32 + lane, policy);
            uint32_t w3 = ld_nc_evict_u32(w_kb + 3 * 32 + lane, policy);

            uint2 x0 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_kb + t * 4]))
                : make_uint2(0u, 0u);
            uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_kb + 16 + t * 4]))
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
                        nx0 = __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + nk]));
                        nx1 = __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + nk + 16]));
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

            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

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
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off]))
                : make_uint2(0u, 0u);
            const uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off + 16]))
                : make_uint2(0u, 0u);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t a0, a1, a2, a3;
            s8x4_to_f16x2_pair(w0, a0, a2);
            s8x4_to_f16x2_pair(w2, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            s8x4_to_f16x2_pair(w1, a0, a2);
            s8x4_to_f16x2_pair(w3, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

            facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
            facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
            facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
            facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);
        }
    }

    // Reduce 4 warps in tiny SMEM [4][8][16] (2 KiB)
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
        // Coalesced bf16x2 stores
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

// Dual-Side Inverse-RHT Weight Materializer for Narrow-N (N <= 64, M > 8, e.g. in_proj_ba 32x2048):
// Transforms tiny W [N, K] (128 KiB -> 512 FWHT blocks!) ONCE instead of transforming huge X [4096, K]
// (65,536 blocks = 128x more work!). Exact W8A16 fidelity, clears split_flags in-band!
extern "C" __global__ __launch_bounds__(128, 4) void hx8_unrht_bf16_sm89(
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    const uint32_t* __restrict__ sign_bits,
    uint16_t* __restrict__ W_bf16,
    uint32_t* __restrict__ clear_flags,
    int32_t num_clear_flags,
    int32_t N,
    int32_t K
) {
    if (blockIdx.x == 0 && blockIdx.y == 0 && clear_flags != nullptr) {
        for (int i = threadIdx.x; i < num_clear_flags; i += blockDim.x) {
            clear_flags[i] = 0u;
        }
    }
    const int nt = blockIdx.x;   // 0 .. N/16 - 1
    const int kb = blockIdx.y;   // 0 .. K/128 - 1
    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> k_sub
    const int lane = tid & 31;
    const int grp = lane >> 2;   // 0..7 -> row within N16
    const int t = lane & 3;

    __shared__ float sW[16][128];

    const uint32_t* w_sub = w_packed + (static_cast<int64_t>(nt) * num_kb + kb) * 512 + warp * 128;
    const uint32_t w0 = __ldg(w_sub + 0 * 32 + lane);
    const uint32_t w1 = __ldg(w_sub + 1 * 32 + lane);
    const uint32_t w2 = __ldg(w_sub + 2 * 32 + lane);
    const uint32_t w3 = __ldg(w_sub + 3 * 32 + lane);

    const uint16_t* s_kb = s_packed + (static_cast<int64_t>(nt) * num_kb + kb) * 16;
    const float sw0 = f16_u16_to_f32(__ldg(&s_kb[grp]));
    const float sw1 = f16_u16_to_f32(__ldg(&s_kb[grp + 8]));

    const int k_lo = warp * 32 + t * 4;
    const int k_hi = k_lo + 16;

    auto unpack4_store = [&](int row, int col, uint32_t packed, float sc) {
        sW[row][col + 0] = static_cast<float>(static_cast<int8_t>(packed & 0xFFu)) * sc;
        sW[row][col + 1] = static_cast<float>(static_cast<int8_t>((packed >> 8) & 0xFFu)) * sc;
        sW[row][col + 2] = static_cast<float>(static_cast<int8_t>((packed >> 16) & 0xFFu)) * sc;
        sW[row][col + 3] = static_cast<float>(static_cast<int8_t>((packed >> 24) & 0xFFu)) * sc;
    };
    unpack4_store(grp,     k_lo, w0, sw0);
    unpack4_store(grp,     k_hi, w1, sw0);
    unpack4_store(grp + 8, k_lo, w2, sw1);
    unpack4_store(grp + 8, k_hi, w3, sw1);
    __syncthreads();

    const uint32_t sb = __ldg(&sign_bits[(kb << 2) + (lane >> 3)]);
    const uint32_t nib = sb >> ((lane & 7u) << 2);
    const int k0 = kb << 7;

    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int lr = pass * 4 + warp;
        float v0 = sW[lr][4 * lane + 0];
        float v1 = sW[lr][4 * lane + 1];
        float v2 = sW[lr][4 * lane + 2];
        float v3 = sW[lr][4 * lane + 3];
        fwht128_warp4_contig(v0, v1, v2, v3, lane);
        v0 = apply_sign_bit(v0, nib);
        v1 = apply_sign_bit(v1, nib >> 1);
        v2 = apply_sign_bit(v2, nib >> 2);
        v3 = apply_sign_bit(v3, nib >> 3);
        uint2 out2;
        out2.x = f32_pair_to_bf16x2_u32(v0, v1);
        out2.y = f32_pair_to_bf16x2_u32(v2, v3);
        *reinterpret_cast<uint2*>(&W_bf16[static_cast<int64_t>(nt * 16 + lr) * K + k0 + 4 * lane]) = out2;
    }
}

// High-BW Native SM89 BF16 Tensor-Core GEMM for Narrow-N (N <= 64, e.g. in_proj_ba 32x2048)!
// BM=32, BN=32, BK=64, 4 warps (2M x 2N = 100% active on N=32!), 2-stage cp.async.cg,
// zero-bank-conflict XOR-swizzled sX/sW, split_k for full 800+ GB/s DRAM streaming!
extern "C" __global__ __launch_bounds__(128, 6) void hx8_gemm_bf16_n32_sm89(
    const uint16_t* __restrict__ X_bf16,
    const uint16_t* __restrict__ W_bf16,
    uint16_t* __restrict__ output,
    float* __restrict__ split_partials,
    uint32_t* __restrict__ split_flags,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k
) {
    constexpr int BM = 32, BN = 32, BK = 64;
    __shared__ __align__(16) uint16_t sA[2][BM * BK]; // 2 x 4 KiB = 8 KiB
    __shared__ __align__(16) uint16_t sB[2][BN * BK]; // 2 x 4 KiB = 8 KiB

    const int bm_tile = blockIdx.x;
    const int bn_tile = blockIdx.y;
    const int ks = blockIdx.z;
    const int bm = bm_tile * BM;
    const int bn = bn_tile * BN;
    const int num_kt = K >> 6; // K / 64

    const int kt_start = (num_kt * ks) / split_k;
    const int kt_end = (num_kt * (ks + 1)) / split_k;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 16; // 0, 16
    const int wn = (warp & 1) * 16;  // 0, 16
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4); // 0 or 1
    const int ldm_b_row = (lane & 7) + (lane >> 4) * 8;
    const int ldm_b_c16_sub = (lane >> 3) & 1;

    // 32 rows x 64 bf16 = 256 uint4 -> 2 per thread (128 threads)
    auto issue_stage = [&](int buf, int kt_idx) {
        const int k0 = kt_idx << 6;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 128;
            const int r = idx >> 3;       // 0..31
            const int c16 = idx & 7;      // 0..7 (8 bf16 = 16 B)
            const int c16_phys = c16 ^ (r & 7);
            const int gr = bm + r;
            const int live_a = (gr < M) ? 1 : 0;
            const int safe_r = live_a ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sA[buf][r * BK + (c16_phys << 3)]),
                &X_bf16[static_cast<int64_t>(safe_r) * K + k0 + (c16 << 3)],
                live_a);

            const int gc = bn + r;
            const int live_b = (gc < N) ? 1 : 0;
            const int safe_c = live_b ? gc : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sB[buf][r * BK + (c16_phys << 3)]),
                &W_bf16[static_cast<int64_t>(safe_c) * K + k0 + (c16 << 3)],
                live_b);
        }
    };

    float facc[2][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    if (kt_start < kt_end) {
        issue_stage(0, kt_start);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();
    }

    for (int kt = kt_start; kt < kt_end; ++kt) {
        const int cur = (kt - kt_start) & 1;
        const int nxt = cur ^ 1;
        if (kt + 1 < kt_end) {
            issue_stage(nxt, kt + 1);
            cp_async_commit();
        }

        #pragma unroll
        for (int ksub = 0; ksub < 4; ++ksub) {
            const int ra = wm + ldm_a_row;
            const int ca = (ksub * 2 + ldm_a_c16_sub) ^ (ra & 7);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, cvta_smem_u32(&sA[cur][ra * BK + (ca << 3)]));

            const int rb = wn + ldm_b_row;
            const int cb = (ksub * 2 + ldm_b_c16_sub) ^ (rb & 7);
            uint32_t b00, b01, b10, b11;
            ldmatrix_x4(b00, b01, b10, b11, cvta_smem_u32(&sB[cur][rb * BK + (cb << 3)]));

            mma_bf16_f32_m16n8k16(
                facc[0][0], facc[0][1], facc[0][2], facc[0][3],
                a0, a1, a2, a3, b00, b01,
                facc[0][0], facc[0][1], facc[0][2], facc[0][3]);
            mma_bf16_f32_m16n8k16(
                facc[1][0], facc[1][1], facc[1][2], facc[1][3],
                a0, a1, a2, a3, b10, b11,
                facc[1][0], facc[1][1], facc[1][2], facc[1][3]);
        }

        if (kt + 1 < kt_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (split_k == 1) {
        const int r0 = bm + wm + g;
        const int r1 = r0 + 8;
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            const int c0 = bn + wn + ns * 8 + 2 * t;
            if (c0 < N) {
                if (r0 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[ns][0], facc[ns][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[ns][2], facc[ns][3]);
                }
            }
        }
        return;
    }

    const int tile_id = bm_tile * gridDim.y + bn_tile;
    const int64_t tile_stride = static_cast<int64_t>(BM) * BN;
    float* dst_p = split_partials + (static_cast<int64_t>(tile_id) * split_k + ks) * tile_stride;
    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        const int lc0 = wn + ns * 8 + 2 * t;
        *reinterpret_cast<float2*>(&dst_p[(wm + g) * BN + lc0]) =
            make_float2(facc[ns][0], facc[ns][1]);
        *reinterpret_cast<float2*>(&dst_p[(wm + g + 8) * BN + lc0]) =
            make_float2(facc[ns][2], facc[ns][3]);
    }
    __shared__ int s_is_last;
    if (!cta_arrive_and_is_last(&split_flags[tile_id], static_cast<uint32_t>(split_k), tid, s_is_last)) {
        return;
    }

    const float* base_p = split_partials + static_cast<int64_t>(tile_id) * split_k * tile_stride;
    for (int p_idx = tid; p_idx < (BM * BN) / 2; p_idx += blockDim.x) {
        const int lr = p_idx >> 4;
        const int lc2 = (p_idx & 15) * 2;
        const int gr = bm + lr;
        const int gc = bn + lc2;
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

// Batched HX8 W8A8 (BM=32, BN=64, 4 warps = 1M x 4N): 2-stage 100% async cp.async.cg for
// A, B, A_s, and s_packed (zero blocking GMEM loads in K-loop!) + sound P0-2 split_k!
extern "C" __global__ __launch_bounds__(128, 4) void hx8_gemm_w8a8_m32n64_sm89(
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
    int32_t split_k
) {
    constexpr int BM = 32, BN = 64, STRIDE = 128;
    __shared__ __align__(16) int8_t sA[2][BM * STRIDE];       // 8,192 B
    __shared__ __align__(16) uint32_t sB[2][4][4][4][32];     // 16,384 B
    __shared__ __align__(16) float sSA[2][BM];                // 256 B
    __shared__ __align__(16) uint16_t sSB_u16[2][BN];         // 256 B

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
    const bool has_ms1 = (bm + 16 < M);

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx) {
        const int k0 = kb_idx << 7;
        {
            const int r = tid >> 3;
            const int c16 = tid & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sA[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k0 + (c16 << 4)],
                live);
        }
        if (has_ms1) {
            const int idx = tid + 128;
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sSB_u16[buf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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
            uint32_t a0_0, a1_0, a2_0, a3_0;
            {
                const int r = ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                            cvta_smem_u32(&sA[cur][r * STRIDE + (c16_phys << 4)]));
            }
            const uint32_t b00 = sB[cur][warp][k_sub][0][lane];
            const uint32_t b01 = sB[cur][warp][k_sub][1][lane];
            const uint32_t b10 = sB[cur][warp][k_sub][2][lane];
            const uint32_t b11 = sB[cur][warp][k_sub][3][lane];
            mma_int8_s32_m16n8k32(
                iacc[0][0][0], iacc[0][0][1], iacc[0][0][2], iacc[0][0][3],
                a0_0, a1_0, a2_0, a3_0, b00, b01,
                iacc[0][0][0], iacc[0][0][1], iacc[0][0][2], iacc[0][0][3]);
            mma_int8_s32_m16n8k32(
                iacc[0][1][0], iacc[0][1][1], iacc[0][1][2], iacc[0][1][3],
                a0_0, a1_0, a2_0, a3_0, b10, b11,
                iacc[0][1][0], iacc[0][1][1], iacc[0][1][2], iacc[0][1][3]);
            if (has_ms1) {
                uint32_t a0_1, a1_1, a2_1, a3_1;
                const int r = 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                            cvta_smem_u32(&sA[cur][r * STRIDE + (c16_phys << 4)]));
                mma_int8_s32_m16n8k32(
                    iacc[1][0][0], iacc[1][0][1], iacc[1][0][2], iacc[1][0][3],
                    a0_1, a1_1, a2_1, a3_1, b00, b01,
                    iacc[1][0][0], iacc[1][0][1], iacc[1][0][2], iacc[1][0][3]);
                mma_int8_s32_m16n8k32(
                    iacc[1][1][0], iacc[1][1][1], iacc[1][1][2], iacc[1][1][3],
                    a0_1, a1_1, a2_1, a3_1, b10, b11,
                    iacc[1][1][0], iacc[1][1][1], iacc[1][1][2], iacc[1][1][3]);
            }
        }

        if (valid_nt) {
            const float2 sb0 = __half22float2(
                *reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 2 * t]));
            const float2 sb1 = __half22float2(
                *reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 8 + 2 * t]));

            {
                const float sa0 = sSA[cur][g];
                const float sa1 = sSA[cur][g + 8];
                facc[0][0][0] = a8_magic_promote(facc[0][0][0], iacc[0][0][0], sa0 * sb0.x);
                facc[0][0][1] = a8_magic_promote(facc[0][0][1], iacc[0][0][1], sa0 * sb0.y);
                facc[0][0][2] = a8_magic_promote(facc[0][0][2], iacc[0][0][2], sa1 * sb0.x);
                facc[0][0][3] = a8_magic_promote(facc[0][0][3], iacc[0][0][3], sa1 * sb0.y);

                facc[0][1][0] = a8_magic_promote(facc[0][1][0], iacc[0][1][0], sa0 * sb1.x);
                facc[0][1][1] = a8_magic_promote(facc[0][1][1], iacc[0][1][1], sa0 * sb1.y);
                facc[0][1][2] = a8_magic_promote(facc[0][1][2], iacc[0][1][2], sa1 * sb1.x);
                facc[0][1][3] = a8_magic_promote(facc[0][1][3], iacc[0][1][3], sa1 * sb1.y);
            }
            if (has_ms1) {
                const float sa0 = sSA[cur][16 + g];
                const float sa1 = sSA[cur][16 + g + 8];
                facc[1][0][0] = a8_magic_promote(facc[1][0][0], iacc[1][0][0], sa0 * sb0.x);
                facc[1][0][1] = a8_magic_promote(facc[1][0][1], iacc[1][0][1], sa0 * sb0.y);
                facc[1][0][2] = a8_magic_promote(facc[1][0][2], iacc[1][0][2], sa1 * sb0.x);
                facc[1][0][3] = a8_magic_promote(facc[1][0][3], iacc[1][0][3], sa1 * sb0.y);

                facc[1][1][0] = a8_magic_promote(facc[1][1][0], iacc[1][1][0], sa0 * sb1.x);
                facc[1][1][1] = a8_magic_promote(facc[1][1][1], iacc[1][1][1], sa0 * sb1.y);
                facc[1][1][2] = a8_magic_promote(facc[1][1][2], iacc[1][1][2], sa1 * sb1.x);
                facc[1][1][3] = a8_magic_promote(facc[1][1][3], iacc[1][1][3], sa1 * sb1.y);
            }
        }

        if (kb + 1 < kb_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (split_k == 1) {
        if (!valid_nt) return;
        {
            const int r0 = bm + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = nt * 16 + ns * 8 + 2 * t;
                if (r0 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[0][ns][0], facc[0][ns][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[0][ns][2], facc[0][ns][3]);
                }
            }
        }
        if (has_ms1) {
            const int r0 = bm + 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = nt * 16 + ns * 8 + 2 * t;
                if (r0 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[1][ns][0], facc[1][ns][1]);
                }
                if (r1 < M) {
                    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) =
                        f32_pair_to_bf16x2_u32(facc[1][ns][2], facc[1][ns][3]);
                }
            }
        }
        return;
    }

    const int tile_id = bm_tile * gridDim.x + bn_tile;
    const int64_t tile_stride = static_cast<int64_t>(BM) * BN;
    float* dst_p = split_partials + (static_cast<int64_t>(tile_id) * split_k + ks) * tile_stride;
    if (valid_nt) {
        {
            const int lr0 = g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&dst_p[lr0 * BN + lc0]) =
                    make_float2(facc[0][ns][0], facc[0][ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * BN + lc0]) =
                    make_float2(facc[0][ns][2], facc[0][ns][3]);
            }
        }
        if (has_ms1) {
            const int lr0 = 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&dst_p[lr0 * BN + lc0]) =
                    make_float2(facc[1][ns][0], facc[1][ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * BN + lc0]) =
                    make_float2(facc[1][ns][2], facc[1][ns][3]);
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

// Prefill HX8 W8A8: BM=64, BN=128 (8 warps = 2M x 4N), 3-stage BK_STAGE=64 cp.async.cg,
// zero-bank-conflict XOR-swizzled sA (STRIDE=64), 100% async scale loading (zero sync stall!),
// L2-resident B, GROUP_M=8 swizzle, coalesced uint4 SMEM epilogue!
extern "C" __global__ __launch_bounds__(256, 2) void hx8_gemm_w8a8_m64n128_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 64, BN = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][8][2][4][32];
            __align__(16) float sa[2][BM];
            __align__(16) uint16_t sb_u16[2][BN];
        } main;
        __align__(16) uint16_t out[BM][BN + 8]; // 136*2=272B (% 16 == 0)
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
    const int ldm_a_c16_sub = (lane >> 4); // 0 or 1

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
                cp_async_cg_16_zfill(
                    cvta_smem_u32(dst + u4 * 4),
                    src + u4 * 4,
                    live_b);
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
            const int j = tid - BM; // 0..15 -> 8 N16 tiles x 2 (8x f16 = 16 B)
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
                live_b);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    // 3-stage ring prologue: commit (kb=0, h=0)+sc0 and (kb=0, h=1), wait for (kb=0, h=0)+sc0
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

        // Half 0 (stage s0)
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

        // Half 1 (stage s1)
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

    // Coalesced SMEM epilogue -> 128-bit uint4 (8 BF16) stores!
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

    // 64 rows x 16 uint4 = 1024 uint4 -> 4 per thread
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

// Mid-N Prefill HX8 W8A8 (for N=512 etc.): BM=64, BN=64 (4 warps = 2M x 2N), 3-stage cp.async.cg,
// zero-bank-conflict swizzled sA, 100% async scales, L2-resident B, coalesced uint4 epilogue!
extern "C" __global__ __launch_bounds__(128, 3) void hx8_gemm_w8a8_m64n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 64, BN = 64, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][4][2][4][32];
            __align__(16) float sa[2][BM];
            __align__(16) uint16_t sb_u16[2][BN];
        } main;
        __align__(16) uint16_t out[BM][BN + 8]; // 72*2=144B (% 16 == 0)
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
                cp_async_cg_16_zfill(
                    cvta_smem_u32(dst + u4 * 4),
                    src + u4 * 4,
                    live_b);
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
            const int j = tid - BM; // 0..7 -> 4 N16 tiles x 2
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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

    // 64 rows x 8 uint4 = 512 uint4 -> 4 per thread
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

// Wave 4 Upgrade P1 — Wide Dense Prefill HX8 W8A8: BM=128, BN=128, BK=64
// (512 threads = 16 warps = 4M x 4N, 2-stage cp.async.cg pipelined mma.m16n8k32 +
// 0x4B400000 promotion, 0-bank-conflict c16^((r>>1)&3) sA swizzle, 34.8 KiB SMEM < 48 KiB).
// Attribution: BM=128 2-stage dense prefill schedule inspired by MiaAI-Lab / TensorFold
// (Morrowmake qmmf.cu / cuda_tiles.zig), adapted for HexInt8 g128 + RHT-128 on sm_89 & sm_121a.
extern "C" __global__ __launch_bounds__(512, 1) void hx8_gemm_w8a8_m128n128_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 128, BN = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][BM * STRIDE];       // 16,384 B
            __align__(16) uint32_t b[2][8][2][4][32];     // 16,384 B
            __align__(16) float sa[2][BM];                //  1,024 B
            __align__(16) uint16_t sb_u16[2][BN];         //    512 B
        } main;                                           // 34,304 B
        __align__(16) uint16_t out[BM][BN + 8];           // 34,816 B (< 48 KiB!)
    } smem;

    const int num_kb = K >> 7;
    if (num_kb <= 0) return;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;

    const int tid = threadIdx.x;       // 0..511
    const int warp = tid >> 5;         // 0..15
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;   // 0, 32, 64, 96
    const int wn_nt = (warp & 3) * 2;  // 0, 2, 4, 6
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4); // 0 or 1

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        {
            // 128 rows x 4 uint4 = 512 uint4 -> 1 coalesced cp.async.cg per thread!
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            // 8 N16 tiles x 64 uint4 = 512 uint4 -> 1 coalesced cp.async.cg per thread!
            const int nt_loc = tid >> 6; // 0..7
            const int u4 = tid & 63;     // 0..63
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512 + half * 256;
            uint32_t* dst = &smem.main.b[buf][nt_loc][0][0][0];
            cp_async_cg_16_zfill(
                cvta_smem_u32(dst + u4 * 4),
                src + u4 * 4,
                live_b);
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
            const int j = tid - BM; // 0..15 -> 8 N16 tiles x 2 (8 f16 = 16 B)
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
                live_b);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    // 2-stage prologue: stage 0 = (kb=0, half=0) + scales(0); stage 1 = (kb=0, half=1)
    issue_stage(0, 0, 0);
    issue_scales(0, 0);
    cp_async_commit();
    issue_stage(1, 0, 1);
    cp_async_commit();
    cp_async_wait<1>();
    __syncthreads();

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

        // Half 0 (stage 0) while stage 1 arrives in background
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[0][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[0][wn_nt + nt_loc][ks][3][lane];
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

        cp_async_wait<0>();
        __syncthreads();

        // Prefetch (kb+1, half=0) + scales((kb+1)&1) into stage 0 while computing Half 1
        if (kb + 1 < num_kb) {
            issue_stage(0, kb + 1, 0);
            issue_scales((kb + 1) & 1, kb + 1);
            cp_async_commit();
        }

        // Half 1 (stage 1)
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[1][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[1][wn_nt + nt_loc][ks][3][lane];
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
            cp_async_wait<0>();
            __syncthreads();
            issue_stage(1, kb + 1, 1);
            cp_async_commit();
        }
    }

    // Single-pass coalesced SMEM epilogue -> 128-bit uint4 (8 BF16) stores!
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

    // 128 rows x 16 uint4 = 2048 uint4 -> 4 per thread (512 threads)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 512;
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

// Wave 4 Upgrade P1 — Narrow-N Dense Prefill HX8 W8A8: BM=128, BN=64, BK=64
// (256 threads = 8 warps = 4M x 2N, 2 CTAs/SM occupancy, 25.3 KiB SMEM, 2-stage cp.async.cg,
// 0-bank-conflict c16^((r>>1)&3) sA swizzle; tuned for narrow TP4/TP2 shards N=256..1024).
// Attribution: BM=128 2-stage dense prefill schedule inspired by MiaAI-Lab / TensorFold
// (Morrowmake qmmf.cu / cuda_tiles.zig), adapted for HexInt8 g128 + RHT-128 on sm_89 & sm_121a.
extern "C" __global__ __launch_bounds__(256, 2) void hx8_gemm_w8a8_m128n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 128, BN = 64, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][BM * STRIDE];       // 16,384 B
            __align__(16) uint32_t b[2][4][2][4][32];     //  8,192 B
            __align__(16) float sa[2][BM];                //  1,024 B
            __align__(16) uint16_t sb_u16[2][BN];         //    256 B
        } main;                                           // 25,856 B (2 CTAs/SM <= 100 KiB!)
        __align__(16) uint16_t out[BM][BN + 8];           // 18,432 B
    } smem;

    const int num_kb = K >> 7;
    if (num_kb <= 0) return;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;

    const int tid = threadIdx.x;       // 0..255
    const int warp = tid >> 5;         // 0..7
    const int lane = tid & 31;
    const int wm = (warp >> 1) * 32;   // 0, 32, 64, 96
    const int wn_nt = (warp & 1) * 2;  // 0, 2
    const int g = lane >> 2;
    const int t = lane & 3;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4); // 0 or 1

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            // 4 N16 tiles x 64 uint4 = 256 uint4 -> 1 coalesced cp.async.cg per thread!
            const int nt_loc = tid >> 6; // 0..3
            const int u4 = tid & 63;     // 0..63
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 512 + half * 256;
            uint32_t* dst = &smem.main.b[buf][nt_loc][0][0][0];
            cp_async_cg_16_zfill(
                cvta_smem_u32(dst + u4 * 4),
                src + u4 * 4,
                live_b);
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
            const int j = tid - BM; // 0..7 -> 4 N16 tiles x 2 (8 f16 = 16 B)
            const int nt_loc = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bn16 + nt_loc;
            const int live_b = (nt < n16) ? 1 : 0;
            const int safe_nt = live_b ? nt : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[0][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[0][wn_nt + nt_loc][ks][3][lane];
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

        cp_async_wait<0>();
        __syncthreads();

        if (kb + 1 < num_kb) {
            issue_stage(0, kb + 1, 0);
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
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t b00 = smem.main.b[1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t b01 = smem.main.b[1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t b10 = smem.main.b[1][wn_nt + nt_loc][ks][2][lane];
                const uint32_t b11 = smem.main.b[1][wn_nt + nt_loc][ks][3][lane];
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
            cp_async_wait<0>();
            __syncthreads();
            issue_stage(1, kb + 1, 1);
            cp_async_commit();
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

    // 128 rows x 8 uint4 = 1024 uint4 -> 4 per thread (256 threads)
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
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

// ============================================================================
// 4. Single-Pass CUDA Route Grouping (100% CUDA-Graph Safe, E <= 1024)
//    - hx6_prep_and_route_small_sm89: single-launch fused RHT-128(BF16) +
//      128-element SMEM bitonic route grouping for T <= 8 (routes <= 128)!
//    - hx6_route_group_sm89: 512-thread 4-bank histogram for arbitrary T!
// ============================================================================

extern "C" __global__ __launch_bounds__(128, 4) void hx6_prep_and_route_small_sm89(
    const uint16_t* __restrict__ X,
    const uint32_t* __restrict__ sign_gu,
    uint16_t* __restrict__ X_rot,
    float* __restrict__ X_bias,
    const void* __restrict__ router_ids,
    int32_t ids_is_i64,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
    int4* __restrict__ group_meta,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ valid_slot,
    int32_t* __restrict__ active_out,
    uint32_t* __restrict__ fc1_flags,
    int32_t num_fc1_flags,
    uint32_t* __restrict__ aux_flags,
    int32_t num_aux_flags,
    int32_t T,
    int32_t H,
    int32_t top_k,
    int32_t E,
    int32_t group_m
) {
    const int tid = threadIdx.x;
    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, T);

    // Block 0: clears split/aux flags AND groups <= 128 routes via SMEM bitonic sort
    // IN PARALLEL with blocks >= 1 transforming X via RHT-128!
    if (blockIdx.x == 0) {
        if (fc1_flags != nullptr) {
            for (int i = tid; i < num_fc1_flags; i += 128) fc1_flags[i] = 0u;
        }
        if (aux_flags != nullptr) {
            for (int i = tid; i < num_aux_flags; i += 128) aux_flags[i] = 0u;
        }

        const int total_routes = T * top_k; // guaranteed <= 128
        const int valid_routes = n_valid * top_k;
        __shared__ uint32_t s_key[128];

        uint32_t key = 0xFFFFFFFFu;
        if (tid < total_routes) {
            int32_t eid = -1;
            if (tid < valid_routes) {
                int64_t raw = ids_is_i64
                    ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[tid])
                    : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[tid]));
                if (raw >= 0 && raw < E) eid = static_cast<int32_t>(raw);
            }
            const int ok = (eid >= 0) ? 1 : 0;
            valid_slot[tid] = ok;
            if (ok) {
                key = (static_cast<uint32_t>(eid) << 8) | static_cast<uint32_t>(tid);
            }
        }
        s_key[tid] = key;
        __syncthreads();

        // 128-element SMEM bitonic sort ascending by (expert_id, orig_r)
        #pragma unroll
        for (int k = 2; k <= 128; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                const int ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_key[tid];
                    const uint32_t b = s_key[ixj];
                    const bool asc = ((tid & k) == 0);
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_key[tid] = b;
                        s_key[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }

        const uint32_t sorted_k = s_key[tid];
        if (tid < total_routes && sorted_k != 0xFFFFFFFFu) {
            sorted_slots[tid] = static_cast<int32_t>(sorted_k & 0xFFu);
        }

        if (tid == 0) {
            int total_valid = 0;
            int total_groups = 0;
            int i = 0;
            while (i < total_routes && s_key[i] != 0xFFFFFFFFu) {
                const uint32_t cur_e = s_key[i] >> 8;
                const int run_start = i;
                while (i < total_routes && s_key[i] != 0xFFFFFFFFu && (s_key[i] >> 8) == cur_e) {
                    ++i;
                }
                const int run_len = i - run_start;
                total_valid += run_len;
                for (int off = 0; off < run_len; off += group_m) {
                    const int take = (run_len - off < group_m) ? (run_len - off) : group_m;
                    group_meta[total_groups++] = make_int4(
                        static_cast<int32_t>(cur_e), run_start + off, take, 0);
                }
            }
            active_out[0] = total_groups;
            active_out[1] = total_valid;
            active_out[2] = 0;
            active_out[3] = 0;
        }
        return;
    }

    // Blocks >= 1: 4 warps/CTA transform X -> RHT-128 BF16 + -160*sum bias
    const int num_kb = H >> 7;
    const int warp_global = (blockIdx.x - 1) * 4 + (tid >> 5);
    if (warp_global >= n_valid * num_kb) return;

    const uint32_t lane = static_cast<uint32_t>(tid & 31);
    const int m = warp_global / num_kb;
    const int kb = warp_global - m * num_kb;
    const int k0 = kb << 7;

    uint2 raw = *reinterpret_cast<const uint2*>(
        &X[static_cast<int64_t>(m) * H + k0 + 4 * lane]);
    float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));

    uint32_t sb = __ldg(&sign_gu[(kb << 2) + (lane >> 3)]);
    uint32_t nib = sb >> ((lane & 7u) << 2);
    float v0 = apply_sign_bit(fl0.x, nib);
    float v1 = apply_sign_bit(fl0.y, nib >> 1);
    float v2 = apply_sign_bit(fl1.x, nib >> 2);
    float v3 = apply_sign_bit(fl1.y, nib >> 3);

    fwht128_warp4_contig(v0, v1, v2, v3, lane);

    __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
    __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
    uint2 out2;
    out2.x = *reinterpret_cast<const uint32_t*>(&o0);
    out2.y = *reinterpret_cast<const uint32_t*>(&o1);
    *reinterpret_cast<uint2*>(&X_rot[static_cast<int64_t>(m) * H + k0 + 4 * lane]) = out2;

    float2 r0 = __bfloat1622float2(o0);
    float2 r1 = __bfloat1622float2(o1);
    float s_sum = warp_reduce_sum((r0.x + r0.y) + (r1.x + r1.y));
    if (lane == 0u) {
        X_bias[static_cast<int64_t>(m) * num_kb + kb] = -160.0f * s_sum;
    }
}

extern "C" __global__ __launch_bounds__(512, 1) void hx6_route_group_sm89(
    const void* __restrict__ router_ids,
    int32_t ids_is_i64,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
    int4* __restrict__ group_meta,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ valid_slot,
    int32_t* __restrict__ active_out,
    uint32_t* __restrict__ fc1_flags,
    int32_t num_fc1_flags,
    uint32_t* __restrict__ aux_flags,
    int32_t num_aux_flags,
    int32_t T,
    int32_t top_k,
    int32_t E,
    int32_t group_m
) {
    if (blockIdx.x != 0) return;

    __shared__ int32_t s_counts[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_slot_off[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_grp_off[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_cursor[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_bank[4][256]; // 4-way low-contention histogram when E <= 256
    __shared__ int32_t s_warp_cnt[16];
    __shared__ int32_t s_warp_grp[16];
    __shared__ int32_t s_tile_cnt;
    __shared__ int32_t s_tile_grp;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, T);
    const int total_routes = T * top_k;
    const int valid_routes = n_valid * top_k;

    if (E <= 256) {
        s_bank[tid >> 8][tid & 255] = 0;
        s_bank[2 + (tid >> 8)][tid & 255] = 0;
    } else {
        for (int e = tid; e < E; e += 512) s_counts[e] = 0;
    }
    if (fc1_flags != nullptr) {
        for (int i = tid; i < num_fc1_flags; i += 512) fc1_flags[i] = 0u;
    }
    if (aux_flags != nullptr) {
        for (int i = tid; i < num_aux_flags; i += 512) aux_flags[i] = 0u;
    }
    __syncthreads();

    // Pass 1: count routes per expert + mark valid_slot
    if (E <= 256) {
        const int bank = warp & 3;
        for (int r = tid; r < total_routes; r += 512) {
            int32_t eid = -1;
            if (r < valid_routes) {
                int64_t raw = ids_is_i64
                    ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[r])
                    : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]));
                if (raw >= 0 && raw < E) eid = static_cast<int32_t>(raw);
            }
            const int ok = (eid >= 0) ? 1 : 0;
            valid_slot[r] = ok;
            if (ok) atomicAdd(&s_bank[bank][eid], 1);
        }
        __syncthreads();
        if (tid < E) {
            s_counts[tid] = s_bank[0][tid] + s_bank[1][tid] + s_bank[2][tid] + s_bank[3][tid];
        }
    } else {
        for (int r = tid; r < total_routes; r += 512) {
            int32_t eid = -1;
            if (r < valid_routes) {
                int64_t raw = ids_is_i64
                    ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[r])
                    : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]));
                if (raw >= 0 && raw < E) eid = static_cast<int32_t>(raw);
            }
            const int ok = (eid >= 0) ? 1 : 0;
            valid_slot[r] = ok;
            if (ok) atomicAdd(&s_counts[eid], 1);
        }
    }
    __syncthreads();

    // Exclusive prefix sum over experts [0..E-1] in 512-wide tiles (16 warps!)
    int32_t carry_slot = 0;
    int32_t carry_grp = 0;
    for (int base = 0; base < E; base += 512) {
        const int e = base + tid;
        const int32_t cnt = (e < E) ? s_counts[e] : 0;
        const int32_t ng = (cnt > 0) ? ((cnt + group_m - 1) / group_m) : 0;

        int32_t w_cnt = cnt;
        int32_t w_grp = ng;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            int32_t up_c = __shfl_up_sync(0xFFFFFFFFu, w_cnt, off);
            int32_t up_g = __shfl_up_sync(0xFFFFFFFFu, w_grp, off);
            if (lane >= off) {
                w_cnt += up_c;
                w_grp += up_g;
            }
        }
        if (lane == 31) {
            s_warp_cnt[warp] = w_cnt;
            s_warp_grp[warp] = w_grp;
        }
        __syncthreads();

        if (warp == 0) {
            int32_t wc = (lane < 16) ? s_warp_cnt[lane] : 0;
            int32_t wg = (lane < 16) ? s_warp_grp[lane] : 0;
            int32_t sc = wc, sg = wg;
            #pragma unroll
            for (int off = 1; off <= 8; off <<= 1) {
                int32_t uc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
                int32_t ug = __shfl_up_sync(0xFFFFFFFFu, sg, off);
                if (lane >= off) {
                    sc += uc;
                    sg += ug;
                }
            }
            if (lane < 16) {
                s_warp_cnt[lane] = sc - wc;
                s_warp_grp[lane] = sg - wg;
            }
            if (lane == 15) {
                s_tile_cnt = sc;
                s_tile_grp = sg;
            }
        }
        __syncthreads();

        if (e < E) {
            const int32_t excl_slot = carry_slot + s_warp_cnt[warp] + (w_cnt - cnt);
            const int32_t excl_grp = carry_grp + s_warp_grp[warp] + (w_grp - ng);
            s_slot_off[e] = excl_slot;
            s_cursor[e] = excl_slot;
            s_grp_off[e] = excl_grp;
        }
        carry_slot += s_tile_cnt;
        carry_grp += s_tile_grp;
        __syncthreads();
    }

    if (tid == 0) {
        active_out[0] = carry_grp;
        active_out[1] = carry_slot;
        active_out[2] = n_valid;
        active_out[3] = 0;
    }

    for (int e = tid; e < E; e += 512) {
        const int cnt = s_counts[e];
        if (cnt > 0) {
            const int g0 = s_grp_off[e];
            const int s0 = s_slot_off[e];
            const int ng = (cnt + group_m - 1) / group_m;
            for (int gi = 0; gi < ng; ++gi) {
                const int start = s0 + gi * group_m;
                const int rows = min(group_m, cnt - gi * group_m);
                group_meta[g0 + gi] = make_int4(e, start, rows, 0);
            }
        }
    }

    for (int r = tid; r < valid_routes; r += 512) {
        if (valid_slot[r]) {
            const int32_t eid = ids_is_i64
                ? static_cast<int32_t>(__ldg(&reinterpret_cast<const int64_t*>(router_ids)[r]))
                : __ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]);
            const int pos = atomicAdd(&s_cursor[eid], 1);
            sorted_slots[pos] = r;
        }
    }
}

// 32-CTA Parallel Route Grouping for Prefill (T > 128): eliminates the 61 us single-CTA bottleneck!
// Pass 1: 32 CTAs histogram disjoint route slices into cta_hist[32][E] (<= 128 KiB L2-hot).
extern "C" __global__ __launch_bounds__(256, 4) void hx6_route_hist_multi_sm89(
    const void* __restrict__ router_ids,
    int32_t ids_is_i64,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
    int32_t* __restrict__ cta_hist,
    uint32_t* __restrict__ aux_flags,
    int32_t num_aux_flags,
    int32_t T,
    int32_t top_k,
    int32_t E
) {
    const int cta = blockIdx.x;
    const int num_ctas = gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;

    if (cta == 0 && aux_flags != nullptr) {
        for (int i = tid; i < num_aux_flags; i += 256) aux_flags[i] = 0u;
    }

    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, T);
    const int valid_routes = n_valid * top_k;
    const int r_beg = (valid_routes * cta) / num_ctas;
    const int r_end = (valid_routes * (cta + 1)) / num_ctas;

    __shared__ int32_t s_cnt[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_bank[4][256];

    if (E <= 256) {
        s_bank[0][tid] = 0;
        s_bank[1][tid] = 0;
        s_bank[2][tid] = 0;
        s_bank[3][tid] = 0;
        __syncthreads();
        const int bank = warp & 3;
        for (int r = r_beg + tid; r < r_end; r += 256) {
            int64_t raw = ids_is_i64
                ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[r])
                : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]));
            if (raw >= 0 && raw < E) {
                atomicAdd(&s_bank[bank][static_cast<int32_t>(raw)], 1);
            }
        }
        __syncthreads();
        if (tid < E) {
            cta_hist[cta * E + tid] =
                s_bank[0][tid] + s_bank[1][tid] + s_bank[2][tid] + s_bank[3][tid];
        }
    } else {
        for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
        __syncthreads();
        for (int r = r_beg + tid; r < r_end; r += 256) {
            int64_t raw = ids_is_i64
                ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[r])
                : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]));
            if (raw >= 0 && raw < E) {
                atomicAdd(&s_cnt[static_cast<int32_t>(raw)], 1);
            }
        }
        __syncthreads();
        for (int e = tid; e < E; e += 256) {
            cta_hist[cta * E + e] = s_cnt[e];
        }
    }
}

// Pass 2: 32 CTAs read L2-hot cta_hist[32][E], compute exact global + per-CTA offsets,
// CTA 0 writes group_meta + active_out, and ALL 32 CTAs scatter sorted_slots in parallel!
extern "C" __global__ __launch_bounds__(256, 2) void hx6_route_scatter_multi_sm89(
    const void* __restrict__ router_ids,
    int32_t ids_is_i64,
    const void* __restrict__ nvt_ptr,
    int32_t nvt_is_i64,
    const int32_t* __restrict__ cta_hist,
    int4* __restrict__ group_meta,
    int32_t* __restrict__ sorted_slots,
    int32_t* __restrict__ active_out,
    int32_t T,
    int32_t top_k,
    int32_t E,
    int32_t group_m
) {
    const int cta = blockIdx.x;
    const int num_ctas = gridDim.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_total[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_before[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_slot_off[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_grp_off[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_cursor[ROUTE_MAX_EXPERTS_SMEM];
    __shared__ int32_t s_warp_cnt[8];
    __shared__ int32_t s_warp_grp[8];
    __shared__ int32_t s_tile_cnt;
    __shared__ int32_t s_tile_grp;

    for (int e = tid; e < E; e += 256) {
        int32_t tot = 0;
        int32_t bef = 0;
        for (int c = 0; c < num_ctas; ++c) {
            const int32_t h = __ldg(&cta_hist[c * E + e]);
            if (c < cta) bef += h;
            tot += h;
        }
        s_total[e] = tot;
        s_before[e] = bef;
    }
    __syncthreads();

    int32_t carry_slot = 0;
    int32_t carry_grp = 0;
    for (int base = 0; base < E; base += 256) {
        const int e = base + tid;
        const int32_t cnt = (e < E) ? s_total[e] : 0;
        const int32_t ng = (cnt > 0) ? ((cnt + group_m - 1) / group_m) : 0;

        int32_t w_cnt = cnt;
        int32_t w_grp = ng;
        #pragma unroll
        for (int off = 1; off <= 16; off <<= 1) {
            int32_t up_c = __shfl_up_sync(0xFFFFFFFFu, w_cnt, off);
            int32_t up_g = __shfl_up_sync(0xFFFFFFFFu, w_grp, off);
            if (lane >= off) {
                w_cnt += up_c;
                w_grp += up_g;
            }
        }
        if (lane == 31) {
            s_warp_cnt[warp] = w_cnt;
            s_warp_grp[warp] = w_grp;
        }
        __syncthreads();

        if (warp == 0) {
            int32_t wc = (lane < 8) ? s_warp_cnt[lane] : 0;
            int32_t wg = (lane < 8) ? s_warp_grp[lane] : 0;
            int32_t sc = wc, sg = wg;
            #pragma unroll
            for (int off = 1; off <= 4; off <<= 1) {
                int32_t uc = __shfl_up_sync(0xFFFFFFFFu, sc, off);
                int32_t ug = __shfl_up_sync(0xFFFFFFFFu, sg, off);
                if (lane >= off) {
                    sc += uc;
                    sg += ug;
                }
            }
            if (lane < 8) {
                s_warp_cnt[lane] = sc - wc;
                s_warp_grp[lane] = sg - wg;
            }
            if (lane == 7) {
                s_tile_cnt = sc;
                s_tile_grp = sg;
            }
        }
        __syncthreads();

        if (e < E) {
            const int32_t excl_slot = carry_slot + s_warp_cnt[warp] + (w_cnt - cnt);
            const int32_t excl_grp = carry_grp + s_warp_grp[warp] + (w_grp - ng);
            s_slot_off[e] = excl_slot;
            s_grp_off[e] = excl_grp;
            s_cursor[e] = excl_slot + s_before[e];
        }
        carry_slot += s_tile_cnt;
        carry_grp += s_tile_grp;
        __syncthreads();
    }

    const int n_valid = read_num_valid_tokens(nvt_ptr, nvt_is_i64, T);
    if (cta == 0) {
        if (tid == 0) {
            active_out[0] = carry_grp;
            active_out[1] = carry_slot;
            active_out[2] = n_valid;
            active_out[3] = 0;
        }
        for (int e = tid; e < E; e += 256) {
            const int cnt = s_total[e];
            if (cnt > 0) {
                const int g0 = s_grp_off[e];
                const int s0 = s_slot_off[e];
                const int ng = (cnt + group_m - 1) / group_m;
                for (int gi = 0; gi < ng; ++gi) {
                    const int start = s0 + gi * group_m;
                    const int rows = min(group_m, cnt - gi * group_m);
                    group_meta[g0 + gi] = make_int4(e, start, rows, 0);
                }
            }
        }
    }

    const int valid_routes = n_valid * top_k;
    const int r_beg = (valid_routes * cta) / num_ctas;
    const int r_end = (valid_routes * (cta + 1)) / num_ctas;
    for (int r = r_beg + tid; r < r_end; r += 256) {
        int64_t raw = ids_is_i64
            ? __ldg(&reinterpret_cast<const int64_t*>(router_ids)[r])
            : static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(router_ids)[r]));
        if (raw >= 0 && raw < E) {
            const int pos = atomicAdd(&s_cursor[static_cast<int32_t>(raw)], 1);
            sorted_slots[pos] = r;
        }
    }
}

// ============================================================================
// 5. HX6 MoE Decode Kernels (T <= 128, GROUP_M = 8, W6A16 via 0x4300 BF16 MMA)
//    Upgraded with double-buffered SMEM X + 2-stage k_sub register prefetching!
// ============================================================================

template <int KSPLIT>
__device__ __forceinline__ void hx6_moe_decode_fc1_impl(
    const uint16_t* __restrict__ X_rot,
    const float* __restrict__ X_bias,
    const uint32_t* __restrict__ w13_packed,
    const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_rot_bf16,
    float* __restrict__ mid_bias,
    float* __restrict__ split_scratch,
    uint32_t* __restrict__ split_flags,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int g = blockIdx.y;
    if (g >= active_out[0]) return;

    const int blk128 = blockIdx.x;
    const int ks = (KSPLIT > 1) ? blockIdx.z : 0;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z;

    __shared__ int32_t s_tok[8];
    __shared__ union {
        struct {
            uint2 x[2][8][33];
            float xbias[2][8];
        } in;
        float mid[8][132];
    } smem;
    __shared__ int s_is_last;

    if (tid < 8) {
        s_tok[tid] = (tid < rows) ? (sorted_slots[slot_start + tid] / top_k) : -1;
    }
    __syncthreads();

    const int num_kb = H >> 7;
    const int kb_start = (KSPLIT == 1) ? 0 : ((num_kb * ks) / KSPLIT);
    const int kb_end = (KSPLIT == 1) ? num_kb : ((num_kb * (ks + 1)) / KSPLIT);
    const uint64_t policy = make_evict_first_policy();

    const int n16_total = (2 * I) >> 4;
    const int nt_up = blk128 * 8 + warp;
    const int nt_gate = (I >> 4) + nt_up;

    const int64_t exp_w_base = static_cast<int64_t>(expert) * n16_total * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * n16_total * num_kb * 16;

    auto load_x_stage = [&](int buf, int kb_idx) {
        const int r = tid >> 5;
        const int c = tid & 31;
        const int tok = s_tok[r];
        smem.in.x[buf][r][c] = (tok >= 0)
            ? __ldg(reinterpret_cast<const uint2*>(
                &X_rot[static_cast<int64_t>(tok) * H + (kb_idx << 7) + c * 4]))
            : make_uint2(0u, 0u);
        if (tid < 8) {
            const int tk = s_tok[tid];
            smem.in.xbias[buf][tid] = (tk >= 0)
                ? __ldg(&X_bias[static_cast<int64_t>(tk) * num_kb + kb_idx])
                : 0.0f;
        }
    };

    float fu[4] = {0.f, 0.f, 0.f, 0.f};
    float fg[4] = {0.f, 0.f, 0.f, 0.f};

    if (kb_start < kb_end) {
        load_x_stage(0, kb_start);
        __syncthreads();
    }

    for (int kb = kb_start; kb < kb_end; ++kb) {
        const int cur = (kb - kb_start) & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < kb_end) {
            load_x_stage(nxt, kb + 1);
        }

        float bu[4] = {0.f, 0.f, 0.f, 0.f};
        float bg[4] = {0.f, 0.f, 0.f, 0.f};

        const uint32_t* wu_kb = w13_packed + exp_w_base + (static_cast<int64_t>(nt_up) * num_kb + kb) * 384;
        const uint32_t* wg_kb = w13_packed + exp_w_base + (static_cast<int64_t>(nt_gate) * num_kb + kb) * 384;

        // Prefetch k_sub=0 UP + GATE together (6 loads = high MLP!)
        uint32_t pu0 = ld_nc_evict_u32(wu_kb + 0 * 32 + lane, policy);
        uint32_t pu1 = ld_nc_evict_u32(wu_kb + 1 * 32 + lane, policy);
        uint32_t pu2 = ld_nc_evict_u32(wu_kb + 2 * 32 + lane, policy);
        uint32_t pg0 = ld_nc_evict_u32(wg_kb + 0 * 32 + lane, policy);
        uint32_t pg1 = ld_nc_evict_u32(wg_kb + 1 * 32 + lane, policy);
        uint32_t pg2 = ld_nc_evict_u32(wg_kb + 2 * 32 + lane, policy);

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const uint2 x0 = smem.in.x[cur][grp][k_sub * 8 + t];
            const uint2 x1 = smem.in.x[cur][grp][k_sub * 8 + 4 + t];

            uint32_t npu0 = 0u, npu1 = 0u, npu2 = 0u;
            uint32_t npg0 = 0u, npg1 = 0u, npg2 = 0u;
            if (k_sub < 3) {
                const uint32_t* wun = wu_kb + (k_sub + 1) * 96;
                const uint32_t* wgn = wg_kb + (k_sub + 1) * 96;
                npu0 = ld_nc_evict_u32(wun + 0 * 32 + lane, policy);
                npu1 = ld_nc_evict_u32(wun + 1 * 32 + lane, policy);
                npu2 = ld_nc_evict_u32(wun + 2 * 32 + lane, policy);
                npg0 = ld_nc_evict_u32(wgn + 0 * 32 + lane, policy);
                npg1 = ld_nc_evict_u32(wgn + 1 * 32 + lane, policy);
                npg2 = ld_nc_evict_u32(wgn + 2 * 32 + lane, policy);
            }

            {
                const uint32_t u0 = unpack_4x6b_to_u8x4(pu0);
                const uint32_t u1 = unpack_4x6b_to_u8x4(__funnelshift_r(pu0, pu1, 24));
                const uint32_t u2 = unpack_4x6b_to_u8x4(__funnelshift_r(pu1, pu2, 16));
                const uint32_t u3 = unpack_4x6b_to_u8x4(pu2 >> 8);
                uint32_t a0, a1, a2, a3;
                u8x4_6b_to_bf16x2_pair(u0, a0, a2);
                u8x4_6b_to_bf16x2_pair(u2, a1, a3);
                mma_bf16_f32_m16n8k16(bu[0], bu[1], bu[2], bu[3], a0, a1, a2, a3, x0.x, x0.y, bu[0], bu[1], bu[2], bu[3]);
                u8x4_6b_to_bf16x2_pair(u1, a0, a2);
                u8x4_6b_to_bf16x2_pair(u3, a1, a3);
                mma_bf16_f32_m16n8k16(bu[0], bu[1], bu[2], bu[3], a0, a1, a2, a3, x1.x, x1.y, bu[0], bu[1], bu[2], bu[3]);
            }
            {
                const uint32_t u0 = unpack_4x6b_to_u8x4(pg0);
                const uint32_t u1 = unpack_4x6b_to_u8x4(__funnelshift_r(pg0, pg1, 24));
                const uint32_t u2 = unpack_4x6b_to_u8x4(__funnelshift_r(pg1, pg2, 16));
                const uint32_t u3 = unpack_4x6b_to_u8x4(pg2 >> 8);
                uint32_t a0, a1, a2, a3;
                u8x4_6b_to_bf16x2_pair(u0, a0, a2);
                u8x4_6b_to_bf16x2_pair(u2, a1, a3);
                mma_bf16_f32_m16n8k16(bg[0], bg[1], bg[2], bg[3], a0, a1, a2, a3, x0.x, x0.y, bg[0], bg[1], bg[2], bg[3]);
                u8x4_6b_to_bf16x2_pair(u1, a0, a2);
                u8x4_6b_to_bf16x2_pair(u3, a1, a3);
                mma_bf16_f32_m16n8k16(bg[0], bg[1], bg[2], bg[3], a0, a1, a2, a3, x1.x, x1.y, bg[0], bg[1], bg[2], bg[3]);
            }
            pu0 = npu0; pu1 = npu1; pu2 = npu2;
            pg0 = npg0; pg1 = npg1; pg2 = npg2;
        }

        const float bx0 = smem.in.xbias[cur][2 * t + 0];
        const float bx1 = smem.in.xbias[cur][2 * t + 1];

        const uint16_t* su_kb = s13_packed + exp_s_base + (static_cast<int64_t>(nt_up) * num_kb + kb) * 16;
        const float sw_u0 = f16_u16_to_f32(__ldg(&su_kb[grp]));
        const float sw_u1 = f16_u16_to_f32(__ldg(&su_kb[grp + 8]));
        fu[0] = fmaf(bu[0] + bx0, sw_u0, fu[0]);
        fu[1] = fmaf(bu[1] + bx1, sw_u0, fu[1]);
        fu[2] = fmaf(bu[2] + bx0, sw_u1, fu[2]);
        fu[3] = fmaf(bu[3] + bx1, sw_u1, fu[3]);

        const uint16_t* sg_kb = s13_packed + exp_s_base + (static_cast<int64_t>(nt_gate) * num_kb + kb) * 16;
        const float sw_g0 = f16_u16_to_f32(__ldg(&sg_kb[grp]));
        const float sw_g1 = f16_u16_to_f32(__ldg(&sg_kb[grp + 8]));
        fg[0] = fmaf(bg[0] + bx0, sw_g0, fg[0]);
        fg[1] = fmaf(bg[1] + bx1, sw_g0, fg[1]);
        fg[2] = fmaf(bg[2] + bx0, sw_g1, fg[2]);
        fg[3] = fmaf(bg[3] + bx1, sw_g1, fg[3]);

        if (kb + 1 < kb_end) {
            __syncthreads();
        }
    }

    const int num_iblk = I >> 7;
    if constexpr (KSPLIT == 1) {
        __syncthreads();
        const int col0 = warp * 16 + grp;
        const int col1 = col0 + 8;
        const int m0 = 2 * t + 0;
        const int m1 = 2 * t + 1;
        if (m0 < rows) {
            smem.mid[m0][col0] = silu_mul(fg[0], fu[0]);
            smem.mid[m0][col1] = silu_mul(fg[2], fu[2]);
        }
        if (m1 < rows) {
            smem.mid[m1][col0] = silu_mul(fg[1], fu[1]);
            smem.mid[m1][col1] = silu_mul(fg[3], fu[3]);
        }
        __syncthreads();

        if (warp < rows) {
            const float4 mv = *reinterpret_cast<const float4*>(&smem.mid[warp][4 * lane]);
            const uint32_t sb = __ldg(&sign_dn[(blk128 << 2) + (lane >> 3)]);
            const uint32_t nib = sb >> ((lane & 7u) << 2);
            float v0 = apply_sign_bit(mv.x, nib);
            float v1 = apply_sign_bit(mv.y, nib >> 1);
            float v2 = apply_sign_bit(mv.z, nib >> 2);
            float v3 = apply_sign_bit(mv.w, nib >> 3);
            fwht128_warp4_contig(v0, v1, v2, v3, lane);

            __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
            __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
            uint2 out2;
            out2.x = *reinterpret_cast<const uint32_t*>(&o0);
            out2.y = *reinterpret_cast<const uint32_t*>(&o1);
            const int dst_slot = slot_start + warp;
            *reinterpret_cast<uint2*>(
                &mid_rot_bf16[static_cast<int64_t>(dst_slot) * I + blk128 * 128 + 4 * lane]) = out2;

            float2 r0 = __bfloat1622float2(o0);
            float2 r1 = __bfloat1622float2(o1);
            float s = warp_reduce_sum((r0.x + r0.y) + (r1.x + r1.y));
            if (lane == 0) {
                mid_bias[static_cast<int64_t>(dst_slot) * num_iblk + blk128] = -160.0f * s;
            }
        }
        return;
    }

    const int pair_id = g * num_iblk + blk128;
    float* dst_p = split_scratch + (static_cast<int64_t>(pair_id) * KSPLIT + ks) * 2048;
    const int col0 = warp * 16 + grp;
    const int col1 = col0 + 8;
    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    if (m0 < rows) {
        dst_p[(0 * 8 + m0) * 128 + col0] = fu[0];
        dst_p[(0 * 8 + m0) * 128 + col1] = fu[2];
        dst_p[(1 * 8 + m0) * 128 + col0] = fg[0];
        dst_p[(1 * 8 + m0) * 128 + col1] = fg[2];
    }
    if (m1 < rows) {
        dst_p[(0 * 8 + m1) * 128 + col0] = fu[1];
        dst_p[(0 * 8 + m1) * 128 + col1] = fu[3];
        dst_p[(1 * 8 + m1) * 128 + col0] = fg[1];
        dst_p[(1 * 8 + m1) * 128 + col1] = fg[3];
    }
    if (!cta_arrive_and_is_last(&split_flags[pair_id], static_cast<uint32_t>(KSPLIT), tid, s_is_last)) {
        return;
    }

    if (warp < rows) {
        const float* base_p = split_scratch + static_cast<int64_t>(pair_id) * KSPLIT * 2048;
        float4 su = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 sg = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int s = 0; s < KSPLIT; ++s) {
            const float* sp = base_p + s * 2048;
            float4 vu = ldcg_f32x4(reinterpret_cast<const float4*>(&sp[(0 * 8 + warp) * 128 + 4 * lane]));
            float4 vg = ldcg_f32x4(reinterpret_cast<const float4*>(&sp[(1 * 8 + warp) * 128 + 4 * lane]));
            su.x += vu.x; su.y += vu.y; su.z += vu.z; su.w += vu.w;
            sg.x += vg.x; sg.y += vg.y; sg.z += vg.z; sg.w += vg.w;
        }
        const uint32_t sb = __ldg(&sign_dn[(blk128 << 2) + (lane >> 3)]);
        const uint32_t nib = sb >> ((lane & 7u) << 2);
        float v0 = apply_sign_bit(silu_mul(sg.x, su.x), nib);
        float v1 = apply_sign_bit(silu_mul(sg.y, su.y), nib >> 1);
        float v2 = apply_sign_bit(silu_mul(sg.z, su.z), nib >> 2);
        float v3 = apply_sign_bit(silu_mul(sg.w, su.w), nib >> 3);
        fwht128_warp4_contig(v0, v1, v2, v3, lane);

        __nv_bfloat162 o0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(v2, v3);
        uint2 out2;
        out2.x = *reinterpret_cast<const uint32_t*>(&o0);
        out2.y = *reinterpret_cast<const uint32_t*>(&o1);
        const int dst_slot = slot_start + warp;
        *reinterpret_cast<uint2*>(
            &mid_rot_bf16[static_cast<int64_t>(dst_slot) * I + blk128 * 128 + 4 * lane]) = out2;

        float2 r0 = __bfloat1622float2(o0);
        float2 r1 = __bfloat1622float2(o1);
        float s_sum = warp_reduce_sum((r0.x + r0.y) + (r1.x + r1.y));
        if (lane == 0) {
            mid_bias[static_cast<int64_t>(dst_slot) * num_iblk + blk128] = -160.0f * s_sum;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc1_ks1_sm89(
    const uint16_t* __restrict__ X_rot, const float* __restrict__ X_bias,
    const uint32_t* __restrict__ w13_packed, const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn, const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots, const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_rot_bf16, float* __restrict__ mid_bias,
    float* __restrict__ split_scratch, uint32_t* __restrict__ split_flags,
    int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc1_impl<1>(
        X_rot, X_bias, w13_packed, s13_packed, sign_dn, group_meta, sorted_slots,
        active_out, mid_rot_bf16, mid_bias, split_scratch, split_flags, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc1_ks2_sm89(
    const uint16_t* __restrict__ X_rot, const float* __restrict__ X_bias,
    const uint32_t* __restrict__ w13_packed, const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn, const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots, const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_rot_bf16, float* __restrict__ mid_bias,
    float* __restrict__ split_scratch, uint32_t* __restrict__ split_flags,
    int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc1_impl<2>(
        X_rot, X_bias, w13_packed, s13_packed, sign_dn, group_meta, sorted_slots,
        active_out, mid_rot_bf16, mid_bias, split_scratch, split_flags, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc1_ks4_sm89(
    const uint16_t* __restrict__ X_rot, const float* __restrict__ X_bias,
    const uint32_t* __restrict__ w13_packed, const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn, const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots, const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_rot_bf16, float* __restrict__ mid_bias,
    float* __restrict__ split_scratch, uint32_t* __restrict__ split_flags,
    int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc1_impl<4>(
        X_rot, X_bias, w13_packed, s13_packed, sign_dn, group_meta, sorted_slots,
        active_out, mid_rot_bf16, mid_bias, split_scratch, split_flags, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc1_ks8_sm89(
    const uint16_t* __restrict__ X_rot, const float* __restrict__ X_bias,
    const uint32_t* __restrict__ w13_packed, const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn, const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots, const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_rot_bf16, float* __restrict__ mid_bias,
    float* __restrict__ split_scratch, uint32_t* __restrict__ split_flags,
    int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc1_impl<8>(
        X_rot, X_bias, w13_packed, s13_packed, sign_dn, group_meta, sorted_slots,
        active_out, mid_rot_bf16, mid_bias, split_scratch, split_flags, H, I, top_k);
}

template <int BN, bool FUSED_REDUCE>
__device__ __forceinline__ void hx6_moe_decode_fc2_impl(
    const uint16_t* __restrict__ mid_rot_bf16,
    const float* __restrict__ mid_bias,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ valid_slot,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ fc2_part,
    uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    constexpr int NWARPS = BN / 16;
    const int bh = blockIdx.x;
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    const int tid = threadIdx.x;

    if (active_groups == 0) {
        if constexpr (FUSED_REDUCE) {
            if (g == 0) {
                const int col0 = bh * BN;
                for (int tok = 0; tok < T; ++tok) {
                    for (int c = tid; c < BN / 2; c += blockDim.x) {
                        *reinterpret_cast<uint32_t*>(
                            &output[static_cast<int64_t>(tok) * H + col0 + c * 2]) = 0u;
                    }
                }
            }
        }
        return;
    }
    if (g >= active_groups) return;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z;

    __shared__ int32_t s_orig[8];
    __shared__ union {
        struct {
            uint2 x[2][8][33];
            float xbias[2][8];
        } in;
        float out[8][BN + 4];
    } smem;
    __shared__ int s_is_last;

    if (tid < 8) {
        s_orig[tid] = (tid < rows) ? sorted_slots[slot_start + tid] : -1;
    }

    const int num_kb = I >> 7;
    const int h16 = H >> 4;
    const int nt = bh * NWARPS + warp;
    const uint64_t policy = make_evict_first_policy();

    const int64_t w_base = (static_cast<int64_t>(expert) * h16 + nt) * num_kb * 384;
    const int64_t s_base = (static_cast<int64_t>(expert) * h16 + nt) * num_kb * 16;

    auto load_x_stage = [&](int buf, int kb_idx) {
        for (int idx = tid; idx < 256; idx += blockDim.x) {
            const int r = idx >> 5;
            const int c = idx & 31;
            smem.in.x[buf][r][c] = (r < rows)
                ? __ldg(reinterpret_cast<const uint2*>(
                    &mid_rot_bf16[static_cast<int64_t>(slot_start + r) * I + (kb_idx << 7) + c * 4]))
                : make_uint2(0u, 0u);
        }
        if (tid < 8) {
            smem.in.xbias[buf][tid] = (tid < rows)
                ? __ldg(&mid_bias[static_cast<int64_t>(slot_start + tid) * num_kb + kb_idx])
                : 0.0f;
        }
    };

    load_x_stage(0, 0);
    __syncthreads();

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int kb = 0; kb < num_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < num_kb) {
            load_x_stage(nxt, kb + 1);
        }

        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        const uint32_t* w_kb = w2_packed + w_base + static_cast<int64_t>(kb) * 384;

        uint32_t p0 = ld_nc_evict_u32(w_kb + 0 * 32 + lane, policy);
        uint32_t p1 = ld_nc_evict_u32(w_kb + 1 * 32 + lane, policy);
        uint32_t p2 = ld_nc_evict_u32(w_kb + 2 * 32 + lane, policy);

        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const uint2 x0 = smem.in.x[cur][grp][k_sub * 8 + t];
            const uint2 x1 = smem.in.x[cur][grp][k_sub * 8 + 4 + t];
            uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
            if (k_sub < 3) {
                const uint32_t* wn = w_kb + (k_sub + 1) * 96;
                np0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                np1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                np2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
            }
            const uint32_t u0 = unpack_4x6b_to_u8x4(p0);
            const uint32_t u1 = unpack_4x6b_to_u8x4(__funnelshift_r(p0, p1, 24));
            const uint32_t u2 = unpack_4x6b_to_u8x4(__funnelshift_r(p1, p2, 16));
            const uint32_t u3 = unpack_4x6b_to_u8x4(p2 >> 8);
            uint32_t a0, a1, a2, a3;
            u8x4_6b_to_bf16x2_pair(u0, a0, a2);
            u8x4_6b_to_bf16x2_pair(u2, a1, a3);
            mma_bf16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);
            u8x4_6b_to_bf16x2_pair(u1, a0, a2);
            u8x4_6b_to_bf16x2_pair(u3, a1, a3);
            mma_bf16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);
            p0 = np0; p1 = np1; p2 = np2;
        }

        const float bx0 = smem.in.xbias[cur][2 * t + 0];
        const float bx1 = smem.in.xbias[cur][2 * t + 1];
        const uint16_t* s_kb = s2_packed + s_base + kb * 16;
        const float sw0 = f16_u16_to_f32(__ldg(&s_kb[grp]));
        const float sw1 = f16_u16_to_f32(__ldg(&s_kb[grp + 8]));

        facc[0] = fmaf(bacc[0] + bx0, sw0, facc[0]);
        facc[1] = fmaf(bacc[1] + bx1, sw0, facc[1]);
        facc[2] = fmaf(bacc[2] + bx0, sw1, facc[2]);
        facc[3] = fmaf(bacc[3] + bx1, sw1, facc[3]);
        if (kb + 1 < num_kb) {
            __syncthreads();
        }
    }

    __syncthreads();
    {
        const int col0 = warp * 16 + grp;
        const int col1 = col0 + 8;
        const int m0 = 2 * t + 0;
        const int m1 = 2 * t + 1;
        if (m0 < rows) {
            smem.out[m0][col0] = facc[0];
            smem.out[m0][col1] = facc[2];
        }
        if (m1 < rows) {
            smem.out[m1][col0] = facc[1];
            smem.out[m1][col1] = facc[3];
        }
    }
    __syncthreads();

    const int col_base = bh * BN;
    constexpr int V4_PER_ROW = BN / 4;
    for (int idx = tid; idx < rows * V4_PER_ROW; idx += blockDim.x) {
        const int r = idx / V4_PER_ROW;
        const int c4 = (idx - r * V4_PER_ROW) * 4;
        const int orig_r = s_orig[r];
        *reinterpret_cast<float4*>(&fc2_part[static_cast<int64_t>(orig_r) * H + col_base + c4]) =
            *reinterpret_cast<const float4*>(&smem.out[r][c4]);
    }

    if constexpr (!FUSED_REDUCE) return;

    if (!cta_arrive_and_is_last(&aux_flags[bh], static_cast<uint32_t>(active_groups), tid, s_is_last)) {
        return;
    }

    constexpr int PAIRS = BN / 2;
    for (int idx = tid; idx < T * PAIRS; idx += blockDim.x) {
        const int tok = idx / PAIRS;
        const int c2 = (idx - tok * PAIRS) * 2;
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int slot = tok * top_k + k;
            if (valid_slot[slot]) {
                const float rw = load_router_weight(router_weights, rw_is_bf16, slot);
                const float2 v = ldcg_f32x2(reinterpret_cast<const float2*>(
                    &fc2_part[static_cast<int64_t>(slot) * H + col_base + c2]));
                s0 = fmaf(rw, v.x, s0);
                s1 = fmaf(rw, v.y, s1);
            }
        }
        *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(tok) * H + col_base + c2]) =
            f32_pair_to_bf16x2_u32(s0, s1);
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void hx6_moe_decode_fc2_bn64_fr_sm89(
    const uint16_t* __restrict__ mid_rot_bf16, const float* __restrict__ mid_bias,
    const uint32_t* __restrict__ w2_packed, const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta, const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ valid_slot, const void* __restrict__ router_weights,
    int32_t rw_is_bf16, const int32_t* __restrict__ active_out,
    float* __restrict__ fc2_part, uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags, int32_t T, int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc2_impl<64, true>(
        mid_rot_bf16, mid_bias, w2_packed, s2_packed, group_meta, sorted_slots,
        valid_slot, router_weights, rw_is_bf16, active_out, fc2_part, output,
        aux_flags, T, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc2_bn128_fr_sm89(
    const uint16_t* __restrict__ mid_rot_bf16, const float* __restrict__ mid_bias,
    const uint32_t* __restrict__ w2_packed, const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta, const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ valid_slot, const void* __restrict__ router_weights,
    int32_t rw_is_bf16, const int32_t* __restrict__ active_out,
    float* __restrict__ fc2_part, uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags, int32_t T, int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc2_impl<128, true>(
        mid_rot_bf16, mid_bias, w2_packed, s2_packed, group_meta, sorted_slots,
        valid_slot, router_weights, rw_is_bf16, active_out, fc2_part, output,
        aux_flags, T, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_decode_fc2_bn128_nf_sm89(
    const uint16_t* __restrict__ mid_rot_bf16, const float* __restrict__ mid_bias,
    const uint32_t* __restrict__ w2_packed, const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta, const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ valid_slot, const void* __restrict__ router_weights,
    int32_t rw_is_bf16, const int32_t* __restrict__ active_out,
    float* __restrict__ fc2_part, uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags, int32_t T, int32_t H, int32_t I, int32_t top_k
) {
    hx6_moe_decode_fc2_impl<128, false>(
        mid_rot_bf16, mid_bias, w2_packed, s2_packed, group_meta, sorted_slots,
        valid_slot, router_weights, rw_is_bf16, active_out, fc2_part, output,
        aux_flags, T, H, I, top_k);
}

extern "C" __global__ __launch_bounds__(128, 4) void hx6_topk_reduce_sm89(
    const float* __restrict__ fc2_part,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ valid_slot,
    uint16_t* __restrict__ output,
    int32_t T,
    int32_t H,
    int32_t top_k
) {
    const int tok = blockIdx.y;
    const int c2 = (blockIdx.x * 128 + threadIdx.x) * 2;
    if (tok >= T || c2 >= H) return;

    float s0 = 0.0f, s1 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int slot = tok * top_k + k;
        if (valid_slot[slot]) {
            const float rw = load_router_weight(router_weights, rw_is_bf16, slot);
            const float2 v = *reinterpret_cast<const float2*>(
                &fc2_part[static_cast<int64_t>(slot) * H + c2]);
            s0 = fmaf(rw, v.x, s0);
            s1 = fmaf(rw, v.y, s1);
        }
    }
    *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(tok) * H + c2]) =
        f32_pair_to_bf16x2_u32(s0, s1);
}

// ============================================================================
// 6. HX6 MoE Prefill Kernels (W6A8 m16n8k32 + 0x4B400000)
//    - Flipped grid (g = blockIdx.x, bi/bh = blockIdx.y): 16x smaller live
//      accum_f32 footprint (2 MB vs 32 MB!), consecutive same-expert groups
//      run 1 CTA apart, X_q and mid_q8 stay 100% L2-hot across N-slices!
//    - Adaptive per-group L2::evict_first: keeps w in L2 iff g+1 == same expert!
//    - 100% async cp.async scale loading (zero synchronous GMEM stalls!).
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_prefill_fc1_sm89(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const uint32_t* __restrict__ w13_packed,
    const uint16_t* __restrict__ s13_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_bf16,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int bi = blockIdx.x;
    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z;

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[64];
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][64 * 128];
            __align__(16) uint32_t bp[2][8][4][3][32];
            __align__(16) float sa[2][64];
            __align__(16) uint16_t sb_u16[2][128];
        } main;
        __align__(16) uint16_t out[64][72];
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;
    const int wn = warp & 3;
    const int grp = lane >> 2;
    const int t = lane & 3;

    if (tid < 64) {
        s_tok[tid] = (tid < rows) ? (sorted_slots[slot_start + tid] / top_k) : -1;
    }
    __syncthreads();

    const int num_kb = H >> 7;
    const int n16_total = (2 * I) >> 4;
    const int i16 = I >> 4;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * n16_total * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * n16_total * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx) {
        const int k0 = kb_idx << 7;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int tok = s_tok[r];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * 128 + (c16_phys << 4)]),
                &X_q[static_cast<int64_t>(safe_tok) * H + k0 + (c16 << 4)],
                live);
        }
        {
            const int nt = (warp < 4) ? (bi * 4 + warp) : (i16 + bi * 4 + (warp - 4));
            const uint32_t* src = w13_packed + exp_w_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 384;
            uint32_t* dst = &smem.main.bp[buf][warp][0][0][0];
            if (use_evict) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
        if (tid < 64) {
            const int tok = s_tok[tid];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[buf][tid]),
                &X_s[static_cast<int64_t>(safe_tok) * num_kb + kb_idx],
                live);
        } else if (tid < 80) {
            const int j = tid - 64;
            const int w_nt = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = (w_nt < 4) ? (bi * 4 + w_nt) : (i16 + bi * 4 + (w_nt - 4));
            cp_async_cg_16(
                cvta_smem_u32(&smem.main.sb_u16[buf][w_nt * 16 + h8]),
                &s13_packed[exp_s_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 16 + h8]);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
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

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[cur][r * 128 + (c16_phys << 4)]));
            }
            {
                const uint32_t p0 = smem.main.bp[cur][wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[cur][wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[cur][wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
            {
                const uint32_t p0 = smem.main.bp[cur][4 + wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[cur][4 + wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[cur][4 + wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3]);
                }
            }
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const float sa0 = smem.main.sa[cur][wm + ms * 16 + grp];
            const float sa1 = smem.main.sa[cur][wm + ms * 16 + grp + 8];
            #pragma unroll
            for (int ns2 = 0; ns2 < 2; ++ns2) {
                const int cu = wn * 16 + ns2 * 8 + 2 * t;
                const int cg = 64 + cu;
                const float2 su2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur][cu]));
                const float2 sg2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur][cg]));

                facc[ms][ns2][0] = a8_magic_promote(facc[ms][ns2][0], iacc[ms][ns2][0], sa0 * su2.x);
                facc[ms][ns2][1] = a8_magic_promote(facc[ms][ns2][1], iacc[ms][ns2][1], sa0 * su2.y);
                facc[ms][ns2][2] = a8_magic_promote(facc[ms][ns2][2], iacc[ms][ns2][2], sa1 * su2.x);
                facc[ms][ns2][3] = a8_magic_promote(facc[ms][ns2][3], iacc[ms][ns2][3], sa1 * su2.y);

                facc[ms][2 + ns2][0] = a8_magic_promote(facc[ms][2 + ns2][0], iacc[ms][2 + ns2][0], sa0 * sg2.x);
                facc[ms][2 + ns2][1] = a8_magic_promote(facc[ms][2 + ns2][1], iacc[ms][2 + ns2][1], sa0 * sg2.y);
                facc[ms][2 + ns2][2] = a8_magic_promote(facc[ms][2 + ns2][2], iacc[ms][2 + ns2][2], sa1 * sg2.x);
                facc[ms][2 + ns2][3] = a8_magic_promote(facc[ms][2 + ns2][3], iacc[ms][2 + ns2][3], sa1 * sg2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int lr0 = wm + ms * 16 + grp;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ns2 = 0; ns2 < 2; ++ns2) {
            const int lc0 = wn * 16 + ns2 * 8 + 2 * t;
            const float v00 = silu_mul(facc[ms][2 + ns2][0], facc[ms][ns2][0]);
            const float v01 = silu_mul(facc[ms][2 + ns2][1], facc[ms][ns2][1]);
            const float v10 = silu_mul(facc[ms][2 + ns2][2], facc[ms][ns2][2]);
            const float v11 = silu_mul(facc[ms][2 + ns2][3], facc[ms][ns2][3]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(v00, v01);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(v10, v11);
        }
    }
    __syncthreads();

    const int col_base = bi * 64;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 3;
        const int c8 = (idx & 7) << 3;
        if (r < rows) {
            *reinterpret_cast<uint4*>(
                &mid_bf16[static_cast<int64_t>(slot_start + r) * I + col_base + c8]) =
                *reinterpret_cast<const uint4*>(&smem.out[r][c8]);
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_prefill_fc2_sm89(
    const int8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_s,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ accum_f32,
    uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t top_k,
    int32_t flip_grid
) {
    const int g  = flip_grid ? blockIdx.x : blockIdx.y;
    const int bh = flip_grid ? blockIdx.y : blockIdx.x;
    const int active_groups = active_out[0];
    const int tid = threadIdx.x;

    if (active_groups == 0) {
        if (g == 0) {
            const int col_base = bh * 128;
            const int total_u4 = T * 16;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < total_u4; idx += blockDim.x) {
                const int tok = idx >> 4;
                const int c8 = (idx & 15) << 3;
                *reinterpret_cast<uint4*>(&output[static_cast<int64_t>(tok) * H + col_base + c8]) = z;
            }
        }
        return;
    }
    if (g >= active_groups) return;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z;

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[64];
    __shared__ float s_rw[64];
    __shared__ int s_is_last;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][64 * 128];
            __align__(16) uint32_t bp[2][8][4][3][32];
            __align__(16) float sa[2][64];
            __align__(16) uint16_t sb_u16[2][128];
        } main;
        __align__(16) float out[64][132];
    } smem;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32;
    const int wn_nt = (warp & 3) * 2;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int num_kb = I >> 7;
    const int h16 = H >> 4;
    const int bh16 = bh * 8;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * h16 * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * h16 * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx) {
        const int k0 = kb_idx << 7;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int live = (r < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + r) : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * 128 + (c16_phys << 4)]),
                &mid_q8[static_cast<int64_t>(safe_slot) * I + k0 + (c16 << 4)],
                live);
        }
        {
            const int nt = bh16 + warp;
            const uint32_t* src = w2_packed + exp_w_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 384;
            uint32_t* dst = &smem.main.bp[buf][warp][0][0][0];
            if (use_evict) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
        if (tid < 64) {
            const int live = (tid < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + tid) : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[buf][tid]),
                &mid_s[static_cast<int64_t>(safe_slot) * num_kb + kb_idx],
                live);
        } else if (tid < 80) {
            const int j = tid - 64;
            const int w_nt = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bh16 + w_nt;
            cp_async_cg_16(
                cvta_smem_u32(&smem.main.sb_u16[buf][w_nt * 16 + h8]),
                &s2_packed[exp_s_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 16 + h8]);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    issue_stage(0, 0);
    cp_async_commit();
    if (tid < 64) {
        if (tid < rows) {
            const int orig_r = sorted_slots[slot_start + tid];
            s_tok[tid] = orig_r / top_k;
            s_rw[tid] = load_router_weight(router_weights, rw_is_bf16, orig_r);
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < num_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < num_kb) {
            issue_stage(nxt, kb + 1);
            cp_async_commit();
        }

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

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&smem.main.a[cur][r * 128 + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.bp[cur][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.bp[cur][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.bp[cur][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
            const float sa0 = smem.main.sa[cur][wm + ms * 16 + grp];
            const float sa1 = smem.main.sa[cur][wm + ms * 16 + grp + 8];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int col_loc = wn_nt * 16 + ns * 8 + 2 * t;
                const float2 sb2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur][col_loc]));
                facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    __syncthreads();
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms) {
        const int lr0 = wm + ms * 16 + grp;
        const int lr1 = lr0 + 8;
        const float rw0 = s_rw[lr0];
        const float rw1 = s_rw[lr1];
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
            smem.out[lr0][lc0 + 0] = facc[ms][ns][0] * rw0;
            smem.out[lr0][lc0 + 1] = facc[ms][ns][1] * rw0;
            smem.out[lr1][lc0 + 0] = facc[ms][ns][2] * rw1;
            smem.out[lr1][lc0 + 1] = facc[ms][ns][3] * rw1;
        }
    }
    __syncthreads();

    const int col_base = bh * 128;
    const int c_tid = tid & 127;
    const int r_init = tid >> 7;
    for (int r = r_init; r < rows; r += 2) {
        const int tok = s_tok[r];
        atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], smem.out[r][c_tid]);
    }

    if (!cta_arrive_and_is_last(&aux_flags[bh], static_cast<uint32_t>(active_groups), tid, s_is_last)) {
        return;
    }

    const int total_v4 = T * 32;
    for (int idx = tid; idx < total_v4; idx += blockDim.x) {
        const int tok = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const float4 v = ldcg_f32x4(reinterpret_cast<const float4*>(
            &accum_f32[static_cast<int64_t>(tok) * H + col_base + c4]));
        uint2 out2;
        out2.x = f32_pair_to_bf16x2_u32(v.x, v.y);
        out2.y = f32_pair_to_bf16x2_u32(v.z, v.w);
        *reinterpret_cast<uint2*>(&output[static_cast<int64_t>(tok) * H + col_base + c4]) = out2;
    }
}

// High-Throughput Multi-N-Tile Prefill FC2 for I == 256 (num_kb == 2) & H % 512 == 0:
// Pins ALL 16 KiB of mid_q8 (kb=0 & kb=1) in SMEM ONCE across 4 consecutive 128-col tiles
// (512 cols/CTA -> 4x less mid_q8 reads, 4x fewer CTAs, ZERO cross-CTA fences/barriers!).
// Pairs with full-GPU hx6_accum_to_bf16_sm89 (114 SMs instead of 16-CTA tail!).
extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_prefill_fc2_n512_nofinal_sm89(
    const int8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_s,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ accum_f32,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int bh_group = blockIdx.x;
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z;

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[64];
    __shared__ float s_rw[64];
    __shared__ __align__(16) int8_t s_a[2][64 * 128];   // 16,384 B (pinned across all 4 sub-tiles!)
    __shared__ __align__(16) float s_sa[2][64];         //    512 B (pinned!)
    __shared__ union {
        struct {
            __align__(16) uint32_t bp[2][8][4][3][32];  // 24,576 B
            __align__(16) uint16_t sb_u16[2][128];      //    512 B
        } w;
        __align__(16) float out[32][132];               // 16,896 B (2-half coalesced drain)
    } u;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm_idx = warp >> 2;
    const int wm = wm_idx * 32;
    const int wn_nt = (warp & 3) * 2;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int num_kb = 2; // specialized for I == 256
    const int h16 = H >> 4;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * h16 * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * h16 * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    // Load BOTH kb=0 and kb=1 of mid_q8 + mid_s ONCE for all 4 N-tiles!
    #pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        const int k0 = kb << 7;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int live = (r < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + r) : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&s_a[kb][r * 128 + (c16_phys << 4)]),
                &mid_q8[static_cast<int64_t>(safe_slot) * I + k0 + (c16 << 4)],
                live);
        }
        if (tid < 64) {
            const int live = (tid < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + tid) : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&s_sa[kb][tid]),
                &mid_s[static_cast<int64_t>(safe_slot) * num_kb + kb],
                live);
        }
    }
    cp_async_commit();
    if (tid < 64) {
        if (tid < rows) {
            const int orig_r = sorted_slots[slot_start + tid];
            s_tok[tid] = orig_r / top_k;
            s_rw[tid] = load_router_weight(router_weights, rw_is_bf16, orig_r);
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    auto issue_w = [&](int buf, int bh16, int kb_idx) {
        {
            const int nt = bh16 + warp;
            const uint32_t* src = w2_packed + exp_w_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 384;
            uint32_t* dst = &u.w.bp[buf][warp][0][0][0];
            if (use_evict) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
        if (tid < 16) {
            const int w_nt = tid >> 1;
            const int h8 = (tid & 1) << 3;
            const int nt = bh16 + w_nt;
            cp_async_cg_16(
                cvta_smem_u32(&u.w.sb_u16[buf][w_nt * 16 + h8]),
                &s2_packed[exp_s_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 16 + h8]);
        }
    };

    const int c_tid = tid & 127;
    const int r_init = tid >> 7;

    for (int sub = 0; sub < 4; ++sub) {
        const int bh = bh_group * 4 + sub;
        const int bh16 = bh * 8;
        const int col_base = bh * 128;

        issue_w(0, bh16, 0);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

        issue_w(1, bh16, 1);
        cp_async_commit();

        float facc[2][4][4];
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms)
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns)
                facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

        // kb = 0
        {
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
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16 = ks * 2 + ldm_a_c16_sub;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const int r = wm + ms * 16 + ldm_a_row;
                    const int c16_phys = c16 ^ (r & 7);
                    ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                                cvta_smem_u32(&s_a[0][r * 128 + (c16_phys << 4)]));
                }
                #pragma unroll
                for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                    const uint32_t p0 = u.w.bp[0][wn_nt + nt_loc][ks][0][lane];
                    const uint32_t p1 = u.w.bp[0][wn_nt + nt_loc][ks][1][lane];
                    const uint32_t p2 = u.w.bp[0][wn_nt + nt_loc][ks][2][lane];
                    uint32_t b00, b01, b10, b11;
                    unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
                const float sa0 = s_sa[0][wm + ms * 16 + grp];
                const float sa1 = s_sa[0][wm + ms * 16 + grp + 8];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int col_loc = wn_nt * 16 + ns * 8 + 2 * t;
                    const float2 sb2 = __half22float2(
                        *reinterpret_cast<const __half2*>(&u.w.sb_u16[0][col_loc]));
                    facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                    facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                    facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                    facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        // kb = 1
        {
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
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16 = ks * 2 + ldm_a_c16_sub;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    const int r = wm + ms * 16 + ldm_a_row;
                    const int c16_phys = c16 ^ (r & 7);
                    ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                                cvta_smem_u32(&s_a[1][r * 128 + (c16_phys << 4)]));
                }
                #pragma unroll
                for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                    const uint32_t p0 = u.w.bp[1][wn_nt + nt_loc][ks][0][lane];
                    const uint32_t p1 = u.w.bp[1][wn_nt + nt_loc][ks][1][lane];
                    const uint32_t p2 = u.w.bp[1][wn_nt + nt_loc][ks][2][lane];
                    uint32_t b00, b01, b10, b11;
                    unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
                const float sa0 = s_sa[1][wm + ms * 16 + grp];
                const float sa1 = s_sa[1][wm + ms * 16 + grp + 8];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int col_loc = wn_nt * 16 + ns * 8 + 2 * t;
                    const float2 sb2 = __half22float2(
                        *reinterpret_cast<const __half2*>(&u.w.sb_u16[1][col_loc]));
                    facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                    facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                    facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                    facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
                }
            }
        }

        __syncthreads();
        // Half 0 drain (ms = 0: rows 0..15 and 32..47)
        {
            const int sr0 = wm_idx * 16 + grp;
            const int sr1 = sr0 + 8;
            const float rw0 = s_rw[wm + grp];
            const float rw1 = s_rw[wm + grp + 8];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
                u.out[sr0][lc0 + 0] = facc[0][ns][0] * rw0;
                u.out[sr0][lc0 + 1] = facc[0][ns][1] * rw0;
                u.out[sr1][lc0 + 0] = facc[0][ns][2] * rw1;
                u.out[sr1][lc0 + 1] = facc[0][ns][3] * rw1;
            }
        }
        __syncthreads();
        for (int rr = r_init; rr < 32; rr += 2) {
            const int gr = (rr < 16) ? rr : (rr + 16);
            if (gr < rows) {
                const int tok = s_tok[gr];
                atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], u.out[rr][c_tid]);
            }
        }

        // Half 1 drain (ms = 1: rows 16..31 and 48..63)
        if (rows > 16) {
            __syncthreads();
            {
                const int sr0 = wm_idx * 16 + grp;
                const int sr1 = sr0 + 8;
                const float rw0 = s_rw[wm + 16 + grp];
                const float rw1 = s_rw[wm + 16 + grp + 8];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
                    u.out[sr0][lc0 + 0] = facc[1][ns][0] * rw0;
                    u.out[sr0][lc0 + 1] = facc[1][ns][1] * rw0;
                    u.out[sr1][lc0 + 0] = facc[1][ns][2] * rw1;
                    u.out[sr1][lc0 + 1] = facc[1][ns][3] * rw1;
                }
            }
            __syncthreads();
            for (int rr = r_init; rr < 32; rr += 2) {
                const int gr = (rr < 16) ? (rr + 16) : (rr + 32);
                if (gr < rows) {
                    const int tok = s_tok[gr];
                    atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], u.out[rr][c_tid]);
                }
            }
        }

        if (sub + 1 < 4) {
            __syncthreads();
        }
    }
}

// High-Throughput Multi-N-Tile Prefill FC2 for TP4 I == 128 (num_kb == 1) & H % 512 == 0:
// Pins ALL 8 KiB of mid_q8 + 256 B mid_s in SMEM ONCE across 4 consecutive 128-col tiles
// (512 cols/CTA -> 4x less mid_q8 reads, 4x fewer CTAs, ZERO cross-CTA fences/barriers!).
// Separate 8,448 B 4-quarter drain buffer (42,496 B <= 48 KiB static SMEM) allows full
// 2-stage cp.async double-buffering of sub+1 weights overlapped behind sub MMA + atomicAdd!
// Single-kb direct iacc->scale->rw drain cuts 32 accumulator regs/thread (ZERO PTX spills!).
extern "C" __global__ __launch_bounds__(256, 2) void hx6_moe_prefill_fc2_n512_i128_nofinal_sm89(
    const int8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_s,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ accum_f32,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int bh_group = blockIdx.x;
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z; // 1..64

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[64];                       //    256 B
    __shared__ float s_rw[64];                          //    256 B
    __shared__ __align__(16) int8_t s_a[64 * 128];      //  8,192 B (pinned!)
    __shared__ __align__(16) float s_sa[64];            //    256 B (pinned!)
    __shared__ __align__(16) uint32_t s_bp[2][8][4][3][32]; // 24,576 B (2-stage across sub!)
    __shared__ __align__(16) uint16_t s_sb[2][128];     //    512 B (2-stage across sub!)
    __shared__ __align__(16) float s_out[16][136];      //  8,704 B (0-bank-conflict 4-quarter drain)

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm_idx = warp >> 2; // 0: rows 0..31, 1: rows 32..63
    const int wm = wm_idx * 32;
    const int wn_nt = (warp & 3) * 2;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int h16 = H >> 4;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * h16 * 384; // num_kb == 1
    const int64_t exp_s_base = static_cast<int64_t>(expert) * h16 * 16;  // num_kb == 1

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_w = [&](int buf, int bh16) {
        {
            const int nt = bh16 + warp;
            const uint32_t* src = w2_packed + exp_w_base + static_cast<int64_t>(nt) * 384;
            uint32_t* dst = &s_bp[buf][warp][0][0][0];
            if (use_evict) {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int u4 = lane + i * 32;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
        if (tid < 16) {
            const int w_nt = tid >> 1;
            const int h8 = (tid & 1) << 3;
            const int nt = bh16 + w_nt;
            cp_async_cg_16(
                cvta_smem_u32(&s_sb[buf][w_nt * 16 + h8]),
                &s2_packed[exp_s_base + static_cast<int64_t>(nt) * 16 + h8]);
        }
    };

    // Prologue: load ALL mid_q8 + mid_s + sub=0 weights in ONE cp.async batch,
    // overlapped with s_tok / s_rw metadata loads!
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 256;
        const int r = idx >> 3;
        const int c16 = idx & 7;
        const int c16_phys = c16 ^ (r & 7);
        const int live = (r < rows) ? 1 : 0;
        const int safe_slot = live ? (slot_start + r) : 0;
        cp_async_cg_16_zfill(
            cvta_smem_u32(&s_a[r * 128 + (c16_phys << 4)]),
            &mid_q8[static_cast<int64_t>(safe_slot) * I + (c16 << 4)],
            live);
    }
    if (tid < 64) {
        const int live = (tid < rows) ? 1 : 0;
        const int safe_slot = live ? (slot_start + tid) : 0;
        cp_async_ca_4_zfill(
            cvta_smem_u32(&s_sa[tid]),
            &mid_s[safe_slot],
            live);
    }
    issue_w(0, bh_group * 32);
    cp_async_commit();

    if (tid < 64) {
        if (tid < rows) {
            const int orig_r = sorted_slots[slot_start + tid];
            s_tok[tid] = orig_r / top_k;
            s_rw[tid] = load_router_weight(router_weights, rw_is_bf16, orig_r);
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    const int c_tid = tid & 127;
    const int r_init = tid >> 7; // 0 or 1

    #pragma unroll 1
    for (int sub = 0; sub < 4; ++sub) {
        const int cur = sub & 1;
        const int nxt = cur ^ 1;
        const int bh = bh_group * 4 + sub;
        const int col_base = bh * 128;

        // Overlap sub+1 weight & scale fetch behind sub MMA + 4-quarter drain!
        if (sub + 1 < 4) {
            issue_w(nxt, (bh + 1) * 8);
            cp_async_commit();
        }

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

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms],
                            cvta_smem_u32(&s_a[r * 128 + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = s_bp[cur][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = s_bp[cur][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = s_bp[cur][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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

        // Direct iacc -> (sa * rw * sb) -> coalesced 16-row s_out -> atomicAdd
        auto drain_quarter = [&](int target_wm_idx, int ms_idx, int base_row) {
            if (wm_idx == target_wm_idx) {
                const float sa0_rw = s_sa[base_row + grp] * s_rw[base_row + grp];
                const float sa1_rw = s_sa[base_row + grp + 8] * s_rw[base_row + grp + 8];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
                    const float2 sb2 = __half22float2(
                        *reinterpret_cast<const __half2*>(&s_sb[cur][lc0]));
                    s_out[grp][lc0 + 0]     = a8_magic_scale(iacc[ms_idx][ns][0], sa0_rw * sb2.x);
                    s_out[grp][lc0 + 1]     = a8_magic_scale(iacc[ms_idx][ns][1], sa0_rw * sb2.y);
                    s_out[grp + 8][lc0 + 0] = a8_magic_scale(iacc[ms_idx][ns][2], sa1_rw * sb2.x);
                    s_out[grp + 8][lc0 + 1] = a8_magic_scale(iacc[ms_idx][ns][3], sa1_rw * sb2.y);
                }
            }
            __syncthreads();
            const int rem = rows - base_row;
            const int q_rows = (rem < 16) ? rem : 16;
            for (int rr = r_init; rr < q_rows; rr += 2) {
                const int tok = s_tok[base_row + rr];
                atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], s_out[rr][c_tid]);
            }
        };

        // Quarter 0: rows 0..15 (always runs for active group since rows >= 1)
        drain_quarter(0, 0, 0);
        if (rows > 16) {
            __syncthreads();
            drain_quarter(0, 1, 16);
        }
        if (rows > 32) {
            __syncthreads();
            drain_quarter(1, 0, 32);
        }
        if (rows > 48) {
            __syncthreads();
            drain_quarter(1, 1, 48);
        }

        if (sub + 1 < 4) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }
}

// Full-GPU 114-SM FP32 Accumulator -> BF16 Output Converter (eliminates 16-CTA tail at large T!)
extern "C" __global__ __launch_bounds__(256, 4) void hx6_accum_to_bf16_sm89(
    const float* __restrict__ accum_f32,
    uint16_t* __restrict__ output,
    int64_t num_elems
) {
    const int64_t n4 = num_elems >> 2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n4) {
        const float4 v = reinterpret_cast<const float4*>(accum_f32)[idx];
        uint2 out2;
        out2.x = f32_pair_to_bf16x2_u32(v.x, v.y);
        out2.y = f32_pair_to_bf16x2_u32(v.z, v.w);
        reinterpret_cast<uint2*>(output)[idx] = out2;
    }
}

// High-RPE Prefill FC1 (T >= 1536): BM=128, BN_inter=64 (FULL up+gate=128!), BK_STAGE=64
// 3-stage cp.async.cg, 512 threads (16 warps = 4M x 4N -> 1 CTA/SM = 16 warps/SM!),
// 45,056 B SMEM (<= 48 KiB), adaptive L2::evict_first, 100% async scales, ZERO SPILLS!
extern "C" __global__ __launch_bounds__(512, 1) void hx6_moe_prefill_fc1_bm128_sm89(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const uint32_t* __restrict__ w13_packed,
    const uint16_t* __restrict__ s13_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_out,
    uint16_t* __restrict__ mid_bf16,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int bi = blockIdx.x;
    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z; // 1..128

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    constexpr int BM = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ int32_t s_tok[BM];
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];      // 24,576 B
            __align__(16) uint32_t bp[3][8][2][3][32];   // 18,432 B
            __align__(16) float sa[2][BM];               // 1,024 B
            __align__(16) uint16_t sb_u16[2][128];       // 512 B
        } main;
        __align__(16) uint16_t out[BM][72];              // 18,432 B (144B % 16 == 0)
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..15
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32; // 0, 32, 64, 96
    const int wn = warp & 3;         // 0, 1, 2, 3
    const int grp = lane >> 2;
    const int t = lane & 3;

    if (tid < BM) {
        s_tok[tid] = (tid < rows) ? (sorted_slots[slot_start + tid] / top_k) : -1;
    }
    __syncthreads();

    const int num_kb = H >> 7;
    const int n16_total = (2 * I) >> 4;
    const int i16 = I >> 4;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * n16_total * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * n16_total * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        {
            // 512 threads = 128 rows x 4 (16B) chunks -> 1 cp.async per thread!
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int c16_phys = c16 ^ (r & 3);
            const int tok = s_tok[r];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &X_q[static_cast<int64_t>(safe_tok) * H + k_off + (c16 << 4)],
                live);
        }
        if (warp < 8) {
            const int nt = (warp < 4) ? (bi * 4 + warp) : (i16 + bi * 4 + (warp - 4));
            const uint32_t* src = w13_packed + exp_w_base
                + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 384 + half * 192;
            uint32_t* dst = &smem.main.bp[buf][warp][0][0][0];
            if (use_evict) {
                cp_async_cg_16_evict(cvta_smem_u32(dst + lane * 4), src + lane * 4, policy);
                if (lane < 16) {
                    const int u4 = 32 + lane;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                cp_async_cg_16(cvta_smem_u32(dst + lane * 4), src + lane * 4);
                if (lane < 16) {
                    const int u4 = 32 + lane;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
    };

    auto issue_scales = [&](int sbuf, int kb_idx) {
        if (tid < BM) {
            const int tok = s_tok[tid];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[sbuf][tid]),
                &X_s[static_cast<int64_t>(safe_tok) * num_kb + kb_idx],
                live);
        } else if (tid < BM + 16) {
            const int j = tid - BM;
            const int w_nt = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = (w_nt < 4) ? (bi * 4 + w_nt) : (i16 + bi * 4 + (w_nt - 4));
            cp_async_cg_16(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][w_nt * 16 + h8]),
                &s13_packed[exp_s_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 16 + h8]);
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

        // Half 0 (stage s0)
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
            {
                const uint32_t p0 = smem.main.bp[s0][wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s0][wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s0][wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
            {
                const uint32_t p0 = smem.main.bp[s0][4 + wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s0][4 + wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s0][4 + wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3]);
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

        // Half 1 (stage s1)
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
            {
                const uint32_t p0 = smem.main.bp[s1][wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s1][wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s1][wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
            {
                const uint32_t p0 = smem.main.bp[s1][4 + wn][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s1][4 + wn][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s1][4 + wn][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b00, b01,
                        iacc[ms][2][0], iacc[ms][2][1], iacc[ms][2][2], iacc[ms][2][3]);
                    mma_int8_s32_m16n8k32(
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3],
                        a0[ms], a1[ms], a2[ms], a3[ms], b10, b11,
                        iacc[ms][3][0], iacc[ms][3][1], iacc[ms][3][2], iacc[ms][3][3]);
                }
            }
        }

        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const float sa0 = smem.main.sa[cur_sb][wm + ms * 16 + grp];
            const float sa1 = smem.main.sa[cur_sb][wm + ms * 16 + grp + 8];
            #pragma unroll
            for (int ns2 = 0; ns2 < 2; ++ns2) {
                const int cu = wn * 16 + ns2 * 8 + 2 * t;
                const int cg = 64 + cu;
                const float2 su2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][cu]));
                const float2 sg2 = __half22float2(
                    *reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][cg]));

                facc[ms][ns2][0] = a8_magic_promote(facc[ms][ns2][0], iacc[ms][ns2][0], sa0 * su2.x);
                facc[ms][ns2][1] = a8_magic_promote(facc[ms][ns2][1], iacc[ms][ns2][1], sa0 * su2.y);
                facc[ms][ns2][2] = a8_magic_promote(facc[ms][ns2][2], iacc[ms][ns2][2], sa1 * su2.x);
                facc[ms][ns2][3] = a8_magic_promote(facc[ms][ns2][3], iacc[ms][ns2][3], sa1 * su2.y);

                facc[ms][2 + ns2][0] = a8_magic_promote(facc[ms][2 + ns2][0], iacc[ms][2 + ns2][0], sa0 * sg2.x);
                facc[ms][2 + ns2][1] = a8_magic_promote(facc[ms][2 + ns2][1], iacc[ms][2 + ns2][1], sa0 * sg2.y);
                facc[ms][2 + ns2][2] = a8_magic_promote(facc[ms][2 + ns2][2], iacc[ms][2 + ns2][2], sa1 * sg2.x);
                facc[ms][2 + ns2][3] = a8_magic_promote(facc[ms][2 + ns2][3], iacc[ms][2 + ns2][3], sa1 * sg2.y);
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
        const int lr0 = wm + ms * 16 + grp;
        const int lr1 = lr0 + 8;
        #pragma unroll
        for (int ns2 = 0; ns2 < 2; ++ns2) {
            const int lc0 = wn * 16 + ns2 * 8 + 2 * t;
            const float v00 = silu_mul(facc[ms][2 + ns2][0], facc[ms][ns2][0]);
            const float v01 = silu_mul(facc[ms][2 + ns2][1], facc[ms][ns2][1]);
            const float v10 = silu_mul(facc[ms][2 + ns2][2], facc[ms][ns2][2]);
            const float v11 = silu_mul(facc[ms][2 + ns2][3], facc[ms][ns2][3]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(v00, v01);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(v10, v11);
        }
    }
    __syncthreads();

    // 128 rows x 8 uint4 = 1024 uint4 -> 2 per thread (512 threads)
    const int col_base = bi * 64;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int idx = tid + i * 512;
        const int r = idx >> 3;
        const int c8 = (idx & 7) << 3;
        if (r < rows) {
            *reinterpret_cast<uint4*>(
                &mid_bf16[static_cast<int64_t>(slot_start + r) * I + col_base + c8]) =
                *reinterpret_cast<const uint4*>(&smem.out[r][c8]);
        }
    }
}

// High-RPE Prefill FC2 (T >= 1536): BM=128, BN=128 (FULL width!), BK_STAGE=64 3-stage
// cp.async.cg, 512 threads (16 warps = 4M x 4N), 45,572 B SMEM (<= 48 KiB), 2-half drain,
// flipped grid (max_g, H/128), adaptive L2::evict_first, sound P0-2 barrier, ZERO SPILLS!
extern "C" __global__ __launch_bounds__(512, 1) void hx6_moe_prefill_fc2_bm128_sm89(
    const int8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_s,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ accum_f32,
    uint16_t* __restrict__ output,
    uint32_t* __restrict__ aux_flags,
    int32_t T,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int g = blockIdx.x;
    const int bh = blockIdx.y;
    const int active_groups = active_out[0];
    const int tid = threadIdx.x;

    if (active_groups == 0) {
        if (g == 0) {
            const int col_base = bh * 128;
            const int total_u4 = T * 16;
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            for (int idx = tid; idx < total_u4; idx += blockDim.x) {
                const int tok = idx >> 4;
                const int c8 = (idx & 15) << 3;
                *reinterpret_cast<uint4*>(&output[static_cast<int64_t>(tok) * H + col_base + c8]) = z;
            }
        }
        return;
    }
    if (g >= active_groups) return;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z; // 1..128

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    constexpr int BM = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ int32_t s_tok[BM];
    __shared__ float s_rw[BM];
    __shared__ int s_is_last;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];      // 24,576 B
            __align__(16) uint32_t bp[3][8][2][3][32];   // 18,432 B
            __align__(16) float sa[2][BM];               // 1,024 B
            __align__(16) uint16_t sb_u16[2][128];       // 512 B
        } main;
        __align__(16) float out[64][132];                // 33,792 B (2-half drain)
    } smem;

    const int warp = tid >> 5;       // 0..15
    const int lane = tid & 31;
    const int wm = (warp >> 2) * 32; // 0, 32, 64, 96
    const int wn_nt = (warp & 3) * 2;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int num_kb = I >> 7;
    const int h16 = H >> 4;
    const int bh16 = bh * 8;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * h16 * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * h16 * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx, int half) {
        const int k_off = (kb_idx << 7) + half * BK_STAGE;
        {
            const int r = tid >> 2;
            const int c16 = tid & 3;
            const int c16_phys = c16 ^ (r & 3);
            const int live = (r < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + r) : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &mid_q8[static_cast<int64_t>(safe_slot) * I + k_off + (c16 << 4)],
                live);
        }
        if (warp < 8) {
            const int nt = bh16 + warp;
            const uint32_t* src = w2_packed + exp_w_base
                + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 384 + half * 192;
            uint32_t* dst = &smem.main.bp[buf][warp][0][0][0];
            if (use_evict) {
                cp_async_cg_16_evict(cvta_smem_u32(dst + lane * 4), src + lane * 4, policy);
                if (lane < 16) {
                    const int u4 = 32 + lane;
                    cp_async_cg_16_evict(cvta_smem_u32(dst + u4 * 4), src + u4 * 4, policy);
                }
            } else {
                cp_async_cg_16(cvta_smem_u32(dst + lane * 4), src + lane * 4);
                if (lane < 16) {
                    const int u4 = 32 + lane;
                    cp_async_cg_16(cvta_smem_u32(dst + u4 * 4), src + u4 * 4);
                }
            }
        }
    };

    auto issue_scales = [&](int sbuf, int kb_idx) {
        if (tid < BM) {
            const int live = (tid < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + tid) : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[sbuf][tid]),
                &mid_s[static_cast<int64_t>(safe_slot) * num_kb + kb_idx],
                live);
        } else if (tid < BM + 16) {
            const int j = tid - BM;
            const int w_nt = j >> 1;
            const int h8 = (j & 1) << 3;
            const int nt = bh16 + w_nt;
            cp_async_cg_16(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][w_nt * 16 + h8]),
                &s2_packed[exp_s_base + (static_cast<int64_t>(nt) * num_kb + kb_idx) * 16 + h8]);
        }
    };

    float facc[2][4][4];
    #pragma unroll
    for (int ms = 0; ms < 2; ++ms)
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns)
            facc[ms][ns][0] = facc[ms][ns][1] = facc[ms][ns][2] = facc[ms][ns][3] = 0.0f;

    // Issue stage 0 & 1 FIRST, overlap s_tok/s_rw loads under stage-0 cp.async latency!
    issue_stage(0, 0, 0);
    issue_scales(0, 0);
    cp_async_commit();
    issue_stage(1, 0, 1);
    cp_async_commit();
    if (tid < BM) {
        if (tid < rows) {
            const int orig_r = sorted_slots[slot_start + tid];
            s_tok[tid] = orig_r / top_k;
            s_rw[tid] = load_router_weight(router_weights, rw_is_bf16, orig_r);
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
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

        // Half 0 (stage s0)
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
                const uint32_t p0 = smem.main.bp[s0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s0][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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

        // Half 1 (stage s1)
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
                const uint32_t p0 = smem.main.bp[s1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.bp[s1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.bp[s1][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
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
            const float sa0 = smem.main.sa[cur_sb][wm + ms * 16 + grp];
            const float sa1 = smem.main.sa[cur_sb][wm + ms * 16 + grp + 8];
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

    const int col_base = bh * 128;
    const int c_tid = tid & 127;
    const int r_init = tid >> 7; // 0..3 -> 512 threads = 4 rows x 128 cols per step!

    // Half 0 drain: rows 0..min(64, rows)-1
    __syncthreads();
    if (warp < 8) {
        #pragma unroll
        for (int ms = 0; ms < 2; ++ms) {
            const int lr0 = wm + ms * 16 + grp;
            const int lr1 = lr0 + 8;
            const float rw0 = s_rw[lr0];
            const float rw1 = s_rw[lr1];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
                smem.out[lr0][lc0 + 0] = facc[ms][ns][0] * rw0;
                smem.out[lr0][lc0 + 1] = facc[ms][ns][1] * rw0;
                smem.out[lr1][lc0 + 0] = facc[ms][ns][2] * rw1;
                smem.out[lr1][lc0 + 1] = facc[ms][ns][3] * rw1;
            }
        }
    }
    __syncthreads();
    {
        const int rows_h0 = (rows < 64) ? rows : 64;
        for (int r = r_init; r < rows_h0; r += 4) {
            const int tok = s_tok[r];
            atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], smem.out[r][c_tid]);
        }
    }

    // Half 1 drain (CTA-uniform): rows 64..rows-1
    if (rows > 64) {
        __syncthreads();
        if (warp >= 8) {
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int lr0 = (wm - 64) + ms * 16 + grp;
                const int lr1 = lr0 + 8;
                const float rw0 = s_rw[64 + lr0];
                const float rw1 = s_rw[64 + lr1];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    const int lc0 = wn_nt * 16 + ns * 8 + 2 * t;
                    smem.out[lr0][lc0 + 0] = facc[ms][ns][0] * rw0;
                    smem.out[lr0][lc0 + 1] = facc[ms][ns][1] * rw0;
                    smem.out[lr1][lc0 + 0] = facc[ms][ns][2] * rw1;
                    smem.out[lr1][lc0 + 1] = facc[ms][ns][3] * rw1;
                }
            }
        }
        __syncthreads();
        const int rows_h1 = rows - 64;
        for (int r = r_init; r < rows_h1; r += 4) {
            const int tok = s_tok[64 + r];
            atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], smem.out[r][c_tid]);
        }
    }

    if (!cta_arrive_and_is_last(&aux_flags[bh], static_cast<uint32_t>(active_groups), tid, s_is_last)) {
        return;
    }

    const int total_v4 = T * 32;
    for (int idx = tid; idx < total_v4; idx += blockDim.x) {
        const int tok = idx >> 5;
        const int c4 = (idx & 31) << 2;
        const float4 v = ldcg_f32x4(reinterpret_cast<const float4*>(
            &accum_f32[static_cast<int64_t>(tok) * H + col_base + c4]));
        uint2 out2;
        out2.x = f32_pair_to_bf16x2_u32(v.x, v.y);
        out2.y = f32_pair_to_bf16x2_u32(v.z, v.w);
        *reinterpret_cast<uint2*>(&output[static_cast<int64_t>(tok) * H + col_base + c4]) = out2;
    }
}

// ============================================================================
// 7. HX6 MoE Mid-Batch Verify Kernels (W6A8 BM=16 mma.m16n8k32, M=16..255)
//    - Unlocks Ada's 2x INT8 Tensor Core peak (1,213 TOPS) & 2x smaller INT8
//      activation traffic during high-concurrency speculative verify (C=4..64)
//      on BOTH TP2 (I=256) and TP4 (I=128) without BM=64 empty-tile waste!
//    - FC1 fuses FP32 SwiGLU + half-warp RHT-128(sign_dn) + INT8 quant straight
//      into mid_q8/mid_s (eliminates mid_bf16 HBM round-trip & 2nd prep launch).
//    - FC2 pins all num_kb (1..4) of mid_q8/mid_s in SMEM across up to 4x128
//      output columns (512 cols/CTA) with direct-to-register 2-stage weight
//      prefetch and coalesced L2-hot FP32 atomicAdd (ZERO cross-CTA barriers!).
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 3) void hx6_moe_verify_fc1_bm16_sm89(
    const int8_t* __restrict__ X_q,
    const float* __restrict__ X_s,
    const uint32_t* __restrict__ w13_packed,
    const uint16_t* __restrict__ s13_packed,
    const uint32_t* __restrict__ sign_dn,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const int32_t* __restrict__ active_out,
    int8_t* __restrict__ mid_q8,
    float* __restrict__ mid_s,
    int32_t H,
    int32_t I,
    int32_t top_k
) {
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int bi = blockIdx.x; // 0 .. (I / 128 - 1)
    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z; // 1..16

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[16];
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][16 * 128]; // 4,096 B
            __align__(16) float sa[2][16];       //   128 B
        } main;
        __align__(16) float mid[16][136];        // 8,704 B (544B stride % 16 == 0)
    } smem;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;   // 0..7 -> 1 UP + 1 GATE N16 tile each = 128 cols total!
    const int lane = tid & 31;
    const int grp = lane >> 2;   // 0..7
    const int t = lane & 3;      // 0..3

    if (tid < 16) {
        s_tok[tid] = (tid < rows) ? (sorted_slots[slot_start + tid] / top_k) : -1;
    }
    __syncthreads();

    const int num_kb = H >> 7;
    const int i16 = I >> 4;
    const int n16_total = (2 * I) >> 4;
    const int64_t exp_w_base = static_cast<int64_t>(expert) * n16_total * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * n16_total * num_kb * 16;

    const int nt_u = bi * 8 + warp;
    const int nt_g = i16 + nt_u;
    const uint32_t* w_u_base = w13_packed + exp_w_base + static_cast<int64_t>(nt_u) * num_kb * 384 + lane;
    const uint32_t* w_g_base = w13_packed + exp_w_base + static_cast<int64_t>(nt_g) * num_kb * 384 + lane;
    const uint16_t* s_u_base = s13_packed + exp_s_base + static_cast<int64_t>(nt_u) * num_kb * 16;
    const uint16_t* s_g_base = s13_packed + exp_s_base + static_cast<int64_t>(nt_g) * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto ld_w = [&](const uint32_t* ptr) -> uint32_t {
        return use_evict ? ld_nc_evict_u32(ptr, policy) : __ldg(ptr);
    };

    auto issue_a = [&](int buf, int kb_idx) {
        if (tid < 128) {
            const int r = tid >> 3;
            const int c16 = tid & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int tok = s_tok[r];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * 128 + (c16_phys << 4)]),
                &X_q[static_cast<int64_t>(safe_tok) * H + (kb_idx << 7) + (c16 << 4)],
                live);
        } else if (tid < 144) {
            const int r = tid - 128;
            const int tok = s_tok[r];
            const int live = (tok >= 0) ? 1 : 0;
            const int safe_tok = live ? tok : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&smem.main.sa[buf][r]),
                &X_s[static_cast<int64_t>(safe_tok) * num_kb + kb_idx],
                live);
        }
    };

    float facc_u[2][4];
    float facc_g[2][4];
    #pragma unroll
    for (int ns = 0; ns < 2; ++ns) {
        facc_u[ns][0] = facc_u[ns][1] = facc_u[ns][2] = facc_u[ns][3] = 0.0f;
        facc_g[ns][0] = facc_g[ns][1] = facc_g[ns][2] = facc_g[ns][3] = 0.0f;
    }

    issue_a(0, 0);
    cp_async_commit();
    cp_async_wait<0>();
    __syncthreads();

    for (int kb = 0; kb < num_kb; ++kb) {
        const int cur = kb & 1;
        const int nxt = cur ^ 1;
        if (kb + 1 < num_kb) {
            issue_a(nxt, kb + 1);
            cp_async_commit();
        }

        int32_t iacc_u[2][4];
        int32_t iacc_g[2][4];
        #pragma unroll
        for (int ns = 0; ns < 2; ++ns) {
            iacc_u[ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_u[ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_u[ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_u[ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_g[ns][0] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_g[ns][1] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_g[ns][2] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc_g[ns][3] = static_cast<int32_t>(MAGIC_I32_BITS);
        }

        const uint32_t* wu_kb = w_u_base + static_cast<int64_t>(kb) * 384;
        const uint32_t* wg_kb = w_g_base + static_cast<int64_t>(kb) * 384;

        // Interleaved UP/GATE direct-to-register weight prefetch hides global latency!
        uint32_t up0 = ld_w(wu_kb + 0);
        uint32_t up1 = ld_w(wu_kb + 32);
        uint32_t up2 = ld_w(wu_kb + 64);

        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            const int c16_phys = c16 ^ (ldm_a_row & 7);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3,
                        cvta_smem_u32(&smem.main.a[cur][ldm_a_row * 128 + (c16_phys << 4)]));

            const uint32_t gp0 = ld_w(wg_kb + ks * 96 + 0);
            const uint32_t gp1 = ld_w(wg_kb + ks * 96 + 32);
            const uint32_t gp2 = ld_w(wg_kb + ks * 96 + 64);

            uint32_t b00, b01, b10, b11;
            unpack_16x6b_to_s8x4x4(up0, up1, up2, b00, b01, b10, b11);
            mma_int8_s32_m16n8k32(
                iacc_u[0][0], iacc_u[0][1], iacc_u[0][2], iacc_u[0][3],
                a0, a1, a2, a3, b00, b01,
                iacc_u[0][0], iacc_u[0][1], iacc_u[0][2], iacc_u[0][3]);
            mma_int8_s32_m16n8k32(
                iacc_u[1][0], iacc_u[1][1], iacc_u[1][2], iacc_u[1][3],
                a0, a1, a2, a3, b10, b11,
                iacc_u[1][0], iacc_u[1][1], iacc_u[1][2], iacc_u[1][3]);

            if (ks + 1 < 4) {
                up0 = ld_w(wu_kb + (ks + 1) * 96 + 0);
                up1 = ld_w(wu_kb + (ks + 1) * 96 + 32);
                up2 = ld_w(wu_kb + (ks + 1) * 96 + 64);
            }

            unpack_16x6b_to_s8x4x4(gp0, gp1, gp2, b00, b01, b10, b11);
            mma_int8_s32_m16n8k32(
                iacc_g[0][0], iacc_g[0][1], iacc_g[0][2], iacc_g[0][3],
                a0, a1, a2, a3, b00, b01,
                iacc_g[0][0], iacc_g[0][1], iacc_g[0][2], iacc_g[0][3]);
            mma_int8_s32_m16n8k32(
                iacc_g[1][0], iacc_g[1][1], iacc_g[1][2], iacc_g[1][3],
                a0, a1, a2, a3, b10, b11,
                iacc_g[1][0], iacc_g[1][1], iacc_g[1][2], iacc_g[1][3]);
        }

        const float sa0 = smem.main.sa[cur][grp];
        const float sa1 = smem.main.sa[cur][grp + 8];
        const float2 su0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_u_base + kb * 16 + 2 * t)));
        const float2 su1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_u_base + kb * 16 + 8 + 2 * t)));
        const float2 sg0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_g_base + kb * 16 + 2 * t)));
        const float2 sg1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_g_base + kb * 16 + 8 + 2 * t)));

        facc_u[0][0] = a8_magic_promote(facc_u[0][0], iacc_u[0][0], sa0 * su0.x);
        facc_u[0][1] = a8_magic_promote(facc_u[0][1], iacc_u[0][1], sa0 * su0.y);
        facc_u[0][2] = a8_magic_promote(facc_u[0][2], iacc_u[0][2], sa1 * su0.x);
        facc_u[0][3] = a8_magic_promote(facc_u[0][3], iacc_u[0][3], sa1 * su0.y);

        facc_u[1][0] = a8_magic_promote(facc_u[1][0], iacc_u[1][0], sa0 * su1.x);
        facc_u[1][1] = a8_magic_promote(facc_u[1][1], iacc_u[1][1], sa0 * su1.y);
        facc_u[1][2] = a8_magic_promote(facc_u[1][2], iacc_u[1][2], sa1 * su1.x);
        facc_u[1][3] = a8_magic_promote(facc_u[1][3], iacc_u[1][3], sa1 * su1.y);

        facc_g[0][0] = a8_magic_promote(facc_g[0][0], iacc_g[0][0], sa0 * sg0.x);
        facc_g[0][1] = a8_magic_promote(facc_g[0][1], iacc_g[0][1], sa0 * sg0.y);
        facc_g[0][2] = a8_magic_promote(facc_g[0][2], iacc_g[0][2], sa1 * sg0.x);
        facc_g[0][3] = a8_magic_promote(facc_g[0][3], iacc_g[0][3], sa1 * sg0.y);

        facc_g[1][0] = a8_magic_promote(facc_g[1][0], iacc_g[1][0], sa0 * sg1.x);
        facc_g[1][1] = a8_magic_promote(facc_g[1][1], iacc_g[1][1], sa0 * sg1.y);
        facc_g[1][2] = a8_magic_promote(facc_g[1][2], iacc_g[1][2], sa1 * sg1.x);
        facc_g[1][3] = a8_magic_promote(facc_g[1][3], iacc_g[1][3], sa1 * sg1.y);

        if (kb + 1 < num_kb) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Fused Epilogue: FP32 SwiGLU -> SMEM -> 16 half-warp RHT-128(sign_dn) -> INT8 mid_q8 + mid_s
    __syncthreads();
    {
        const int c0 = warp * 16 + 2 * t;
        const int c1 = c0 + 8;
        smem.mid[grp][c0 + 0]     = silu_mul(facc_g[0][0], facc_u[0][0]);
        smem.mid[grp][c0 + 1]     = silu_mul(facc_g[0][1], facc_u[0][1]);
        smem.mid[grp + 8][c0 + 0] = silu_mul(facc_g[0][2], facc_u[0][2]);
        smem.mid[grp + 8][c0 + 1] = silu_mul(facc_g[0][3], facc_u[0][3]);
        smem.mid[grp][c1 + 0]     = silu_mul(facc_g[1][0], facc_u[1][0]);
        smem.mid[grp][c1 + 1]     = silu_mul(facc_g[1][1], facc_u[1][1]);
        smem.mid[grp + 8][c1 + 0] = silu_mul(facc_g[1][2], facc_u[1][2]);
        smem.mid[grp + 8][c1 + 1] = silu_mul(facc_g[1][3], facc_u[1][3]);
    }
    __syncthreads();

    // 256 threads = 16 half-warps -> row r = tid >> 4 (0..15), lane within half-warp h = tid & 15
    const int r = tid >> 4;
    const uint32_t h = static_cast<uint32_t>(tid & 15);
    const uint32_t lane_u = static_cast<uint32_t>(lane);
    const bool row_live = (r < rows);

    float v[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (row_live) {
        const float4 f0 = *reinterpret_cast<const float4*>(&smem.mid[r][8u * h]);
        const float4 f1 = *reinterpret_cast<const float4*>(&smem.mid[r][8u * h + 4u]);
        const uint32_t sb = __ldg(&sign_dn[(bi << 2) + (h >> 2)]);
        const uint32_t byte_s = sb >> ((h & 3u) << 3);
        v[0] = apply_sign_bit(f0.x, byte_s >> 0);
        v[1] = apply_sign_bit(f0.y, byte_s >> 1);
        v[2] = apply_sign_bit(f0.z, byte_s >> 2);
        v[3] = apply_sign_bit(f0.w, byte_s >> 3);
        v[4] = apply_sign_bit(f1.x, byte_s >> 4);
        v[5] = apply_sign_bit(f1.y, byte_s >> 5);
        v[6] = apply_sign_bit(f1.z, byte_s >> 6);
        v[7] = apply_sign_bit(f1.w, byte_s >> 7);
    }

    // All 32 warp lanes participate unconditionally; hw_mask keeps each half-warp isolated!
    fwht128_halfwarp8_contig(v, lane_u);

    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
    const uint32_t hw_mask = (lane_u < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
    #pragma unroll
    for (uint32_t mask = 8u; mask >= 1u; mask >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, mask));
    }

    if (row_live) {
        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float inv = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        uint2 out2;
        out2.x = f32x4_to_s8x4_magic(v[0], v[1], v[2], v[3], inv);
        out2.y = f32x4_to_s8x4_magic(v[4], v[5], v[6], v[7], inv);
        const int64_t slot = static_cast<int64_t>(slot_start + r);
        *reinterpret_cast<uint2*>(&mid_q8[slot * I + (bi << 7) + 8u * h]) = out2;
        if (h == 0u) {
            mid_s[slot * (I >> 7) + bi] = sc;
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void hx6_moe_verify_fc2_bm16_sm89(
    const int8_t* __restrict__ mid_q8,
    const float* __restrict__ mid_s,
    const uint32_t* __restrict__ w2_packed,
    const uint16_t* __restrict__ s2_packed,
    const int4* __restrict__ group_meta,
    const int32_t* __restrict__ sorted_slots,
    const void* __restrict__ router_weights,
    int32_t rw_is_bf16,
    const int32_t* __restrict__ active_out,
    float* __restrict__ accum_f32,
    int32_t H,
    int32_t I,
    int32_t top_k,
    int32_t sub_tiles
) {
    const int bh_group = blockIdx.x;
    const int g = blockIdx.y;
    const int active_groups = active_out[0];
    if (g >= active_groups) return;

    const int4 meta = group_meta[g];
    const int expert = meta.x;
    const int slot_start = meta.y;
    const int rows = meta.z; // 1..16

    const bool use_evict = !((g + 1 < active_groups) && (group_meta[g + 1].x == expert));
    const uint64_t policy = make_evict_first_policy();

    __shared__ int32_t s_tok[16];                 //    64 B
    __shared__ float s_rw[16];                    //    64 B
    __shared__ __align__(16) int8_t s_a[4][16 * 128]; // 8,192 B (pins up to I=512!)
    __shared__ __align__(16) float s_sa[4][16];   //   256 B
    __shared__ __align__(16) float s_out[16][136]; // 8,704 B

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;

    const int h16 = H >> 4;
    const int num_kb = I >> 7; // 1..4 (I = 128..512)
    const int64_t exp_w_base = static_cast<int64_t>(expert) * h16 * num_kb * 384;
    const int64_t exp_s_base = static_cast<int64_t>(expert) * h16 * num_kb * 16;

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto ld_w = [&](const uint32_t* ptr) -> uint32_t {
        return use_evict ? ld_nc_evict_u32(ptr, policy) : __ldg(ptr);
    };

    // Pin ALL num_kb (1..4) of mid_q8 + mid_s into SMEM ONCE across all sub_tiles!
    for (int kb = 0; kb < num_kb; ++kb) {
        if (tid < 128) {
            const int r = tid >> 3;
            const int c16 = tid & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int live = (r < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + r) : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&s_a[kb][r * 128 + (c16_phys << 4)]),
                &mid_q8[static_cast<int64_t>(safe_slot) * I + (kb << 7) + (c16 << 4)],
                live);
        } else if (tid < 144) {
            const int r = tid - 128;
            const int live = (r < rows) ? 1 : 0;
            const int safe_slot = live ? (slot_start + r) : 0;
            cp_async_ca_4_zfill(
                cvta_smem_u32(&s_sa[kb][r]),
                &mid_s[static_cast<int64_t>(safe_slot) * num_kb + kb],
                live);
        }
    }
    cp_async_commit();

    if (tid < 16) {
        if (tid < rows) {
            const int orig_r = sorted_slots[slot_start + tid];
            s_tok[tid] = orig_r / top_k;
            s_rw[tid] = load_router_weight(router_weights, rw_is_bf16, orig_r);
        } else {
            s_tok[tid] = -1;
            s_rw[tid] = 0.0f;
        }
    }
    cp_async_wait<0>();
    __syncthreads();

    const int c_tid = tid & 127;
    const int r_init = tid >> 7; // 0 or 1

    #pragma unroll 1
    for (int sub = 0; sub < sub_tiles; ++sub) {
        const int bh = bh_group * sub_tiles + sub;
        const int col_base = bh * 128;
        const int nt = bh * 8 + warp;

        const uint32_t* w_nt_base = w2_packed + exp_w_base + static_cast<int64_t>(nt) * num_kb * 384 + lane;
        const uint16_t* s_nt_base = s2_packed + exp_s_base + static_cast<int64_t>(nt) * num_kb * 16;

        float facc[2][4];
        facc[0][0] = facc[0][1] = facc[0][2] = facc[0][3] = 0.0f;
        facc[1][0] = facc[1][1] = facc[1][2] = facc[1][3] = 0.0f;

        for (int kb = 0; kb < num_kb; ++kb) {
            int32_t iacc[2][4];
            iacc[0][0] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[0][1] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[0][2] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[0][3] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[1][0] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[1][1] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[1][2] = static_cast<int32_t>(MAGIC_I32_BITS);
            iacc[1][3] = static_cast<int32_t>(MAGIC_I32_BITS);

            const uint32_t* w_kb = w_nt_base + static_cast<int64_t>(kb) * 384;
            uint32_t p0 = ld_w(w_kb + 0);
            uint32_t p1 = ld_w(w_kb + 32);
            uint32_t p2 = ld_w(w_kb + 64);

            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int c16 = ks * 2 + ldm_a_c16_sub;
                const int c16_phys = c16 ^ (ldm_a_row & 7);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3,
                            cvta_smem_u32(&s_a[kb][ldm_a_row * 128 + (c16_phys << 4)]));

                uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
                if (ks + 1 < 4) {
                    np0 = ld_w(w_kb + (ks + 1) * 96 + 0);
                    np1 = ld_w(w_kb + (ks + 1) * 96 + 32);
                    np2 = ld_w(w_kb + (ks + 1) * 96 + 64);
                }

                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                mma_int8_s32_m16n8k32(
                    iacc[0][0], iacc[0][1], iacc[0][2], iacc[0][3],
                    a0, a1, a2, a3, b00, b01,
                    iacc[0][0], iacc[0][1], iacc[0][2], iacc[0][3]);
                mma_int8_s32_m16n8k32(
                    iacc[1][0], iacc[1][1], iacc[1][2], iacc[1][3],
                    a0, a1, a2, a3, b10, b11,
                    iacc[1][0], iacc[1][1], iacc[1][2], iacc[1][3]);

                if (ks + 1 < 4) {
                    p0 = np0;
                    p1 = np1;
                    p2 = np2;
                }
            }

            const float sa0 = s_sa[kb][grp];
            const float sa1 = s_sa[kb][grp + 8];
            const float2 sb0 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_nt_base + kb * 16 + 2 * t)));
            const float2 sb1 = __half22float2(__ldg(reinterpret_cast<const __half2*>(s_nt_base + kb * 16 + 8 + 2 * t)));

            facc[0][0] = a8_magic_promote(facc[0][0], iacc[0][0], sa0 * sb0.x);
            facc[0][1] = a8_magic_promote(facc[0][1], iacc[0][1], sa0 * sb0.y);
            facc[0][2] = a8_magic_promote(facc[0][2], iacc[0][2], sa1 * sb0.x);
            facc[0][3] = a8_magic_promote(facc[0][3], iacc[0][3], sa1 * sb0.y);

            facc[1][0] = a8_magic_promote(facc[1][0], iacc[1][0], sa0 * sb1.x);
            facc[1][1] = a8_magic_promote(facc[1][1], iacc[1][1], sa0 * sb1.y);
            facc[1][2] = a8_magic_promote(facc[1][2], iacc[1][2], sa1 * sb1.x);
            facc[1][3] = a8_magic_promote(facc[1][3], iacc[1][3], sa1 * sb1.y);
        }

        // Coalesced 16-row s_out drain -> L2-hot FP32 atomicAdd into accum_f32
        {
            const float rw0 = s_rw[grp];
            const float rw1 = s_rw[grp + 8];
            const int c0 = warp * 16 + 2 * t;
            const int c1 = c0 + 8;
            s_out[grp][c0 + 0]     = facc[0][0] * rw0;
            s_out[grp][c0 + 1]     = facc[0][1] * rw0;
            s_out[grp + 8][c0 + 0] = facc[0][2] * rw1;
            s_out[grp + 8][c0 + 1] = facc[0][3] * rw1;
            s_out[grp][c1 + 0]     = facc[1][0] * rw0;
            s_out[grp][c1 + 1]     = facc[1][1] * rw0;
            s_out[grp + 8][c1 + 0] = facc[1][2] * rw1;
            s_out[grp + 8][c1 + 1] = facc[1][3] * rw1;
        }
        __syncthreads();
        for (int r = r_init; r < rows; r += 2) {
            const int tok = s_tok[r];
            atomicAdd(&accum_f32[static_cast<int64_t>(tok) * H + col_base + c_tid], s_out[r][c_tid]);
        }
        if (sub + 1 < sub_tiles) {
            __syncthreads();
        }
    }
}

// ============================================================================
// 7. Dense HexInt6 (HX6) Kernels (SM89, Unified SoA [N/16, K/128, 4, 3, 32])
//    Mirrors dense HX8 kernels using existing hx6_repack_sm89 (E=1) and
//    unpack_16x6b_to_s8x4x4. 25% smaller weights / DRAM traffic than HX8!
// ============================================================================

// Single-launch ZERO-SYNC Fused RHT-128 + Swap-AB FP16 TC-GEMV for M = 1 (HX6)
extern "C" __global__ __launch_bounds__(128, 8) void hx6_decode_tc_m1_fused_sm89(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ sign_bits,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t N,
    int32_t K
) {
    const int n16 = N >> 4;
    const int nt0 = blockIdx.x * 2;
    const int nt1 = nt0 + 1;
    const bool has_nt1 = (nt1 < n16);
    const int num_kb = K >> 7;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const uint64_t policy = make_evict_first_policy();

    const int64_t w_nt0_base = static_cast<int64_t>(nt0) * num_kb * 384;
    const int64_t s_nt0_base = static_cast<int64_t>(nt0) * num_kb * 16;
    const int64_t w_nt1_base = static_cast<int64_t>(has_nt1 ? nt1 : nt0) * num_kb * 384;
    const int64_t s_nt1_base = static_cast<int64_t>(has_nt1 ? nt1 : nt0) * num_kb * 16;

    float facc0_a = 0.0f, facc2_a = 0.0f;
    float facc0_b = 0.0f, facc2_b = 0.0f;

    for (int kb = warp; kb < num_kb; kb += 4) {
        const uint32_t* w_kb0 = w_packed + w_nt0_base + static_cast<int64_t>(kb) * 384;
        uint32_t p0 = ld_nc_evict_u32(w_kb0 + 0 * 32 + lane, policy);
        uint32_t p1 = ld_nc_evict_u32(w_kb0 + 1 * 32 + lane, policy);
        uint32_t p2 = ld_nc_evict_u32(w_kb0 + 2 * 32 + lane, policy);

        const int k0 = kb << 7;
        uint2 raw = __ldg(reinterpret_cast<const uint2*>(&X_bf16[k0 + 4 * lane]));
        float2 fl0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
        float2 fl1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
        uint32_t sb = __ldg(&sign_bits[(kb << 2) + (lane >> 3)]);
        uint32_t nib = sb >> ((lane & 7u) << 2);
        float v0 = apply_sign_bit(fl0.x, nib);
        float v1 = apply_sign_bit(fl0.y, nib >> 1);
        float v2 = apply_sign_bit(fl1.x, nib >> 2);
        float v3 = apply_sign_bit(fl1.y, nib >> 3);
        fwht128_warp4_contig(v0, v1, v2, v3, lane);

        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        #pragma unroll
        for (int mask = 16; mask >= 1; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, mask));

        float sc = 1.0f, inv = 1.0f;
        if (amax <= 1e-30f) {
            sc = 0.0f; inv = 0.0f;
        } else if (amax > 4096.0f || amax < 1e-2f) {
            sc = amax * (1.0f / 4096.0f);
            inv = 4096.0f / amax;
        }
        const uint32_t xl_x = f32_pair_to_f16x2_u32(v0 * inv, v1 * inv);
        const uint32_t xl_y = f32_pair_to_f16x2_u32(v2 * inv, v3 * inv);

        const uint32_t* w_kb1 = w_packed + w_nt1_base + static_cast<int64_t>(kb) * 384;

        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
            if (k_sub < 3) {
                const uint32_t* wn = w_kb0 + (k_sub + 1) * 96;
                np0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                np1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                np2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
            } else if (has_nt1) {
                np0 = ld_nc_evict_u32(w_kb1 + 0 * 32 + lane, policy);
                np1 = ld_nc_evict_u32(w_kb1 + 1 * 32 + lane, policy);
                np2 = ld_nc_evict_u32(w_kb1 + 2 * 32 + lane, policy);
            }
            const int src0 = k_sub * 8 + t;
            const int src1 = k_sub * 8 + 4 + t;
            uint32_t x0x = __shfl_sync(0xFFFFFFFFu, xl_x, src0);
            uint32_t x0y = __shfl_sync(0xFFFFFFFFu, xl_y, src0);
            uint32_t x1x = __shfl_sync(0xFFFFFFFFu, xl_x, src1);
            uint32_t x1y = __shfl_sync(0xFFFFFFFFu, xl_y, src1);
            if (grp != 0) {
                x0x = 0u; x0y = 0u; x1x = 0u; x1y = 0u;
            }

            uint32_t w0, w1, w2, w3;
            unpack_16x6b_to_s8x4x4(p0, p1, p2, w0, w1, w2, w3);

            uint32_t a0, a1, a2, a3;
            s8x4_to_f16x2_pair(w0, a0, a2);
            s8x4_to_f16x2_pair(w2, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0x, x0y, bacc[0], bacc[1], bacc[2], bacc[3]);

            s8x4_to_f16x2_pair(w1, a0, a2);
            s8x4_to_f16x2_pair(w3, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1x, x1y, bacc[0], bacc[1], bacc[2], bacc[3]);

            p0 = np0; p1 = np1; p2 = np2;
        }
        if (t == 0) {
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt0_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt0_base + kb * 16 + grp + 8]));
            facc0_a = fmaf(bacc[0], sw0 * sc, facc0_a);
            facc2_a = fmaf(bacc[2], sw1 * sc, facc2_a);
        }

        if (has_nt1) {
            bacc[0] = bacc[1] = bacc[2] = bacc[3] = 0.0f;
            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
                if (k_sub < 3) {
                    const uint32_t* wn = w_kb1 + (k_sub + 1) * 96;
                    np0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                    np1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                    np2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                }
                const int src0 = k_sub * 8 + t;
                const int src1 = k_sub * 8 + 4 + t;
                uint32_t x0x = __shfl_sync(0xFFFFFFFFu, xl_x, src0);
                uint32_t x0y = __shfl_sync(0xFFFFFFFFu, xl_y, src0);
                uint32_t x1x = __shfl_sync(0xFFFFFFFFu, xl_x, src1);
                uint32_t x1y = __shfl_sync(0xFFFFFFFFu, xl_y, src1);
                if (grp != 0) {
                    x0x = 0u; x0y = 0u; x1x = 0u; x1y = 0u;
                }

                uint32_t w0, w1, w2, w3;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, w0, w1, w2, w3);

                uint32_t a0, a1, a2, a3;
                s8x4_to_f16x2_pair(w0, a0, a2);
                s8x4_to_f16x2_pair(w2, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0x, x0y, bacc[0], bacc[1], bacc[2], bacc[3]);

                s8x4_to_f16x2_pair(w1, a0, a2);
                s8x4_to_f16x2_pair(w3, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1x, x1y, bacc[0], bacc[1], bacc[2], bacc[3]);

                p0 = np0; p1 = np1; p2 = np2;
            }
            if (t == 0) {
                const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt1_base + kb * 16 + grp]));
                const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt1_base + kb * 16 + grp + 8]));
                facc0_b = fmaf(bacc[0], sw0 * sc, facc0_b);
                facc2_b = fmaf(bacc[2], sw1 * sc, facc2_b);
            }
        }
    }

    __shared__ float s_red[4][32];
    if (t == 0) {
        s_red[warp][grp] = facc0_a;
        s_red[warp][grp + 8] = facc2_a;
        s_red[warp][16 + grp] = facc0_b;
        s_red[warp][16 + grp + 8] = facc2_b;
    }
    __syncthreads();

    const int out_pairs = has_nt1 ? 16 : 8;
    if (tid < out_pairs) {
        const int r2 = tid * 2;
        const float v0 = s_red[0][r2] + s_red[1][r2] + s_red[2][r2] + s_red[3][r2];
        const float v1 = s_red[0][r2 + 1] + s_red[1][r2 + 1] + s_red[2][r2 + 1] + s_red[3][r2 + 1];
        *reinterpret_cast<uint32_t*>(&output[nt0 * 16 + r2]) = f32_pair_to_bf16x2_u32(v0, v1);
    }
}

// Single-launch 256-thread Fused RHT-128 + Swap-AB FP16 TC-GEMV for M<=8, K<=512 (HX6)
extern "C" __global__ __launch_bounds__(256, 4) void hx6_decode_tc_m8_fused_sm89(
    const uint16_t* __restrict__ X_bf16,
    const uint32_t* __restrict__ sign_bits,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    const int nt = blockIdx.x;
    const int num_kb = K >> 7;
    const int total_slices = num_kb << 2;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    const uint64_t policy = make_evict_first_policy();
    const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 384;
    const int64_t s_nt_base = static_cast<int64_t>(nt) * num_kb * 16;

    uint32_t p0 = 0u, p1 = 0u, p2 = 0u;
    if (warp < total_slices) {
        const uint32_t* w_init = w_packed + w_nt_base + static_cast<int64_t>(warp) * 96;
        p0 = ld_nc_evict_u32(w_init + 0 * 32 + lane, policy);
        p1 = ld_nc_evict_u32(w_init + 1 * 32 + lane, policy);
        p2 = ld_nc_evict_u32(w_init + 2 * 32 + lane, policy);
    }

    __shared__ union {
        struct {
            __align__(16) uint16_t sx[8][4 * 128];
            float sxs[8][4];
        } x;
        float red[8][8][16];
    } smem;

    const int hw_global = warp * 2 + (lane >> 4);
    const uint32_t h = lane & 15u;
    const int total_blks = M * num_kb;
    for (int blk = hw_global; blk < total_blks; blk += 16) {
        const int m = blk / num_kb;
        const int kb = blk - m * num_kb;
        const int k0 = kb << 7;
        uint4 raw = __ldg(reinterpret_cast<const uint4*>(
            &X_bf16[static_cast<int64_t>(m) * K + k0 + 8u * h]));
        const uint32_t sb = __ldg(&sign_bits[(kb << 2) + (h >> 2)]);
        const uint32_t byte_s = sb >> ((h & 3u) << 3);
        uint32_t ws[4] = {raw.x, raw.y, raw.z, raw.w};
        float v[8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fl = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&ws[p]));
            v[2 * p + 0] = apply_sign_bit(fl.x, byte_s >> (2 * p + 0));
            v[2 * p + 1] = apply_sign_bit(fl.y, byte_s >> (2 * p + 1));
        }
        fwht128_halfwarp8_contig(v, lane);

        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) amax = fmaxf(amax, fabsf(v[j]));
        const uint32_t hw_mask = (lane < 16u) ? 0x0000FFFFu : 0xFFFF0000u;
        #pragma unroll
        for (uint32_t mask = 8u; mask >= 1u; mask >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(hw_mask, amax, mask));

        float sc = 1.0f, inv = 1.0f;
        if (amax <= 1e-30f) {
            sc = 0.0f; inv = 0.0f;
        } else if (amax > 4096.0f || amax < 1e-2f) {
            sc = amax * (1.0f / 4096.0f);
            inv = 4096.0f / amax;
        }
        uint4 out4;
        out4.x = f32_pair_to_f16x2_u32(v[0] * inv, v[1] * inv);
        out4.y = f32_pair_to_f16x2_u32(v[2] * inv, v[3] * inv);
        out4.z = f32_pair_to_f16x2_u32(v[4] * inv, v[5] * inv);
        out4.w = f32_pair_to_f16x2_u32(v[6] * inv, v[7] * inv);
        *reinterpret_cast<uint4*>(&smem.x.sx[m][k0 + 8u * h]) = out4;
        if (h == 0u) smem.x.sxs[m][kb] = sc;
    }
    __syncthreads();

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int sl = warp; sl < total_slices; sl += 8) {
        const int kb = sl >> 2;
        const int k_sub = sl & 3;
        uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
        if (sl + 8 < total_slices) {
            const uint32_t* wn = w_packed + w_nt_base + static_cast<int64_t>(sl + 8) * 96;
            np0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
            np1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
            np2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
        }

        const int k_off = (kb << 7) + k_sub * 32 + t * 4;
        const uint2 x0 = valid_grp
            ? *reinterpret_cast<const uint2*>(&smem.x.sx[grp][k_off])
            : make_uint2(0u, 0u);
        const uint2 x1 = valid_grp
            ? *reinterpret_cast<const uint2*>(&smem.x.sx[grp][k_off + 16])
            : make_uint2(0u, 0u);

        uint32_t w0, w1, w2, w3;
        unpack_16x6b_to_s8x4x4(p0, p1, p2, w0, w1, w2, w3);

        float bacc[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t a0, a1, a2, a3;
        s8x4_to_f16x2_pair(w0, a0, a2);
        s8x4_to_f16x2_pair(w2, a1, a3);
        mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

        s8x4_to_f16x2_pair(w1, a0, a2);
        s8x4_to_f16x2_pair(w3, a1, a3);
        mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

        const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
        const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
        const float sa0 = (m0 < M) ? smem.x.sxs[m0][kb] : 0.0f;
        const float sa1 = (m1 < M) ? smem.x.sxs[m1][kb] : 0.0f;

        facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
        facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
        facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
        facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);

        p0 = np0; p1 = np1; p2 = np2;
    }

    __syncthreads();
    if (m0 < M) {
        smem.red[warp][m0][grp] = facc[0];
        smem.red[warp][m0][grp + 8] = facc[2];
    }
    if (m1 < M) {
        smem.red[warp][m1][grp] = facc[1];
        smem.red[warp][m1][grp + 8] = facc[3];
    }
    __syncthreads();

    const int total_pairs = M * 8;
    if (tid < total_pairs) {
        const int m = tid >> 3;
        const int r2 = (tid & 7) * 2;
        float v0 = 0.0f, v1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            v0 += smem.red[w][m][r2];
            v1 += smem.red[w][m][r2 + 1];
        }
        *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(m) * N + nt * 16 + r2]) =
            f32_pair_to_bf16x2_u32(v0, v1);
    }
}

// Unified Swap-AB FP16 Tensor-Core Decode GEMV for ALL M = 1..8 (HX6)
extern "C" __global__ __launch_bounds__(128, 6) void hx6_decode_tc_w6a16_sm89(
    const uint16_t* __restrict__ X_rot_f16,
    const float* __restrict__ X_rot_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    float* __restrict__ split_partials,
    uint32_t* __restrict__ split_flags,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t split_k
) {
    const int nt = blockIdx.x;
    const int ks = blockIdx.y;
    const int num_kb = K >> 7;
    const int kb_start = (num_kb * ks) / split_k;
    const int kb_end = (num_kb * (ks + 1)) / split_k;
    const int kb_count = kb_end - kb_start;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = lane >> 2;
    const int t = lane & 3;
    const int m0 = 2 * t + 0;
    const int m1 = 2 * t + 1;
    const bool valid_grp = (grp < M);

    const uint64_t policy = make_evict_first_policy();
    const int64_t w_nt_base = static_cast<int64_t>(nt) * num_kb * 384;
    const int64_t s_nt_base = static_cast<int64_t>(nt) * num_kb * 16;

    float facc[4] = {0.f, 0.f, 0.f, 0.f};

    if (kb_count >= 4) {
        for (int kb = kb_start + warp; kb < kb_end; kb += 4) {
            const uint32_t* w_kb = w_packed + w_nt_base + static_cast<int64_t>(kb) * 384;
            uint32_t p0 = ld_nc_evict_u32(w_kb + 0 * 32 + lane, policy);
            uint32_t p1 = ld_nc_evict_u32(w_kb + 1 * 32 + lane, policy);
            uint32_t p2 = ld_nc_evict_u32(w_kb + 2 * 32 + lane, policy);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int k_sub = 0; k_sub < 4; ++k_sub) {
                uint32_t np0 = 0u, np1 = 0u, np2 = 0u;
                if (k_sub < 3) {
                    const uint32_t* wn = w_kb + (k_sub + 1) * 96;
                    np0 = ld_nc_evict_u32(wn + 0 * 32 + lane, policy);
                    np1 = ld_nc_evict_u32(wn + 1 * 32 + lane, policy);
                    np2 = ld_nc_evict_u32(wn + 2 * 32 + lane, policy);
                }

                const int k_off = (kb << 7) + k_sub * 32 + t * 4;
                const uint2 x0 = valid_grp
                    ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off]))
                    : make_uint2(0u, 0u);
                const uint2 x1 = valid_grp
                    ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off + 16]))
                    : make_uint2(0u, 0u);

                uint32_t w0, w1, w2, w3;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, w0, w1, w2, w3);

                uint32_t a0, a1, a2, a3;
                s8x4_to_f16x2_pair(w0, a0, a2);
                s8x4_to_f16x2_pair(w2, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                s8x4_to_f16x2_pair(w1, a0, a2);
                s8x4_to_f16x2_pair(w3, a1, a3);
                mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

                p0 = np0; p1 = np1; p2 = np2;
            }
            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

            facc[0] = fmaf(bacc[0], sw0 * sa0, facc[0]);
            facc[1] = fmaf(bacc[1], sw0 * sa1, facc[1]);
            facc[2] = fmaf(bacc[2], sw1 * sa0, facc[2]);
            facc[3] = fmaf(bacc[3], sw1 * sa1, facc[3]);
        }
    } else {
        const int k_sub = warp;
        for (int kb = kb_start; kb < kb_end; ++kb) {
            const uint32_t* w_sub = w_packed + w_nt_base + static_cast<int64_t>(kb) * 384 + k_sub * 96;
            const uint32_t p0 = ld_nc_evict_u32(w_sub + 0 * 32 + lane, policy);
            const uint32_t p1 = ld_nc_evict_u32(w_sub + 1 * 32 + lane, policy);
            const uint32_t p2 = ld_nc_evict_u32(w_sub + 2 * 32 + lane, policy);

            const int k_off = (kb << 7) + k_sub * 32 + t * 4;
            const uint2 x0 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off]))
                : make_uint2(0u, 0u);
            const uint2 x1 = valid_grp
                ? __ldg(reinterpret_cast<const uint2*>(&X_rot_f16[static_cast<int64_t>(grp) * K + k_off + 16]))
                : make_uint2(0u, 0u);

            uint32_t w0, w1, w2, w3;
            unpack_16x6b_to_s8x4x4(p0, p1, p2, w0, w1, w2, w3);

            float bacc[4] = {0.f, 0.f, 0.f, 0.f};
            uint32_t a0, a1, a2, a3;
            s8x4_to_f16x2_pair(w0, a0, a2);
            s8x4_to_f16x2_pair(w2, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x0.x, x0.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            s8x4_to_f16x2_pair(w1, a0, a2);
            s8x4_to_f16x2_pair(w3, a1, a3);
            mma_f16_f32_m16n8k16(bacc[0], bacc[1], bacc[2], bacc[3], a0, a1, a2, a3, x1.x, x1.y, bacc[0], bacc[1], bacc[2], bacc[3]);

            const float sw0 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp]));
            const float sw1 = f16_u16_to_f32(__ldg(&s_packed[s_nt_base + kb * 16 + grp + 8]));
            const float sa0 = (m0 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m0) * num_kb + kb]) : 0.0f;
            const float sa1 = (m1 < M) ? __ldg(&X_rot_s[static_cast<int64_t>(m1) * num_kb + kb]) : 0.0f;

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

// Mid-batch HX6 W6A8: BM=32, BN=64 (4 warps), 2-stage cp.async.cg, optional split-K
extern "C" __global__ __launch_bounds__(128, 4) void hx6_gemm_w6a8_m32n64_sm89(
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
    int32_t split_k
) {
    constexpr int BM = 32, BN = 64, STRIDE = 128;
    __shared__ __align__(16) int8_t sA[2][BM * STRIDE];       //  8,192 B
    __shared__ __align__(16) uint32_t sB[2][4][4][3][32];     // 12,288 B
    __shared__ __align__(16) float sSA[2][BM];                //    256 B
    __shared__ __align__(16) uint16_t sSB_u16[2][BN];         //    256 B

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
    const bool has_ms1 = (bm + 16 < M);

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);

    auto issue_stage = [&](int buf, int kb_idx) {
        const int k0 = kb_idx << 7;
        {
            const int r = tid >> 3;
            const int c16 = tid & 7;
            const int c16_phys = c16 ^ (r & 7);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sA[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k0 + (c16 << 4)],
                live);
        }
        if (has_ms1) {
            const int idx = tid + 128;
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
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 384;
            uint32_t* dst = &sB[buf][warp][0][0][0];
            #pragma unroll
            for (int i = 0; i < 3; ++i) {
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sSB_u16[buf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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
            const uint32_t p0 = sB[cur][warp][k_sub][0][lane];
            const uint32_t p1 = sB[cur][warp][k_sub][1][lane];
            const uint32_t p2 = sB[cur][warp][k_sub][2][lane];
            uint32_t b00, b01, b10, b11;
            unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);

            const int c16 = k_sub * 2 + ldm_a_c16_sub;
            {
                const int r = ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, cvta_smem_u32(&sA[cur][r * STRIDE + (c16_phys << 4)]));
                mma_int8_s32_m16n8k32(iacc[0][0][0], iacc[0][0][1], iacc[0][0][2], iacc[0][0][3], a0, a1, a2, a3, b00, b01, iacc[0][0][0], iacc[0][0][1], iacc[0][0][2], iacc[0][0][3]);
                mma_int8_s32_m16n8k32(iacc[0][1][0], iacc[0][1][1], iacc[0][1][2], iacc[0][1][3], a0, a1, a2, a3, b10, b11, iacc[0][1][0], iacc[0][1][1], iacc[0][1][2], iacc[0][1][3]);
            }
            if (has_ms1) {
                const int r = 16 + ldm_a_row;
                const int c16_phys = c16 ^ (r & 7);
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, cvta_smem_u32(&sA[cur][r * STRIDE + (c16_phys << 4)]));
                mma_int8_s32_m16n8k32(iacc[1][0][0], iacc[1][0][1], iacc[1][0][2], iacc[1][0][3], a0, a1, a2, a3, b00, b01, iacc[1][0][0], iacc[1][0][1], iacc[1][0][2], iacc[1][0][3]);
                mma_int8_s32_m16n8k32(iacc[1][1][0], iacc[1][1][1], iacc[1][1][2], iacc[1][1][3], a0, a1, a2, a3, b10, b11, iacc[1][1][0], iacc[1][1][1], iacc[1][1][2], iacc[1][1][3]);
            }
        }

        const float2 sb0 = __half22float2(*reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 2 * t]));
        const float2 sb1 = __half22float2(*reinterpret_cast<const __half2*>(&sSB_u16[cur][warp * 16 + 8 + 2 * t]));
        {
            const float sa0 = sSA[cur][g];
            const float sa1 = sSA[cur][g + 8];
            facc[0][0][0] = a8_magic_promote(facc[0][0][0], iacc[0][0][0], sa0 * sb0.x);
            facc[0][0][1] = a8_magic_promote(facc[0][0][1], iacc[0][0][1], sa0 * sb0.y);
            facc[0][0][2] = a8_magic_promote(facc[0][0][2], iacc[0][0][2], sa1 * sb0.x);
            facc[0][0][3] = a8_magic_promote(facc[0][0][3], iacc[0][0][3], sa1 * sb0.y);
            facc[0][1][0] = a8_magic_promote(facc[0][1][0], iacc[0][1][0], sa0 * sb1.x);
            facc[0][1][1] = a8_magic_promote(facc[0][1][1], iacc[0][1][1], sa0 * sb1.y);
            facc[0][1][2] = a8_magic_promote(facc[0][1][2], iacc[0][1][2], sa1 * sb1.x);
            facc[0][1][3] = a8_magic_promote(facc[0][1][3], iacc[0][1][3], sa1 * sb1.y);
        }
        if (has_ms1) {
            const float sa0 = sSA[cur][16 + g];
            const float sa1 = sSA[cur][16 + g + 8];
            facc[1][0][0] = a8_magic_promote(facc[1][0][0], iacc[1][0][0], sa0 * sb0.x);
            facc[1][0][1] = a8_magic_promote(facc[1][0][1], iacc[1][0][1], sa0 * sb0.y);
            facc[1][0][2] = a8_magic_promote(facc[1][0][2], iacc[1][0][2], sa1 * sb0.x);
            facc[1][0][3] = a8_magic_promote(facc[1][0][3], iacc[1][0][3], sa1 * sb0.y);
            facc[1][1][0] = a8_magic_promote(facc[1][1][0], iacc[1][1][0], sa0 * sb1.x);
            facc[1][1][1] = a8_magic_promote(facc[1][1][1], iacc[1][1][1], sa0 * sb1.y);
            facc[1][1][2] = a8_magic_promote(facc[1][1][2], iacc[1][1][2], sa1 * sb1.x);
            facc[1][1][3] = a8_magic_promote(facc[1][1][3], iacc[1][1][3], sa1 * sb1.y);
        }

        if (kb + 1 < kb_end) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    if (split_k == 1) {
        if (!valid_nt) return;
        {
            const int r0 = bm + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = nt * 16 + ns * 8 + 2 * t;
                if (r0 < M) *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) = f32_pair_to_bf16x2_u32(facc[0][ns][0], facc[0][ns][1]);
                if (r1 < M) *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) = f32_pair_to_bf16x2_u32(facc[0][ns][2], facc[0][ns][3]);
            }
        }
        if (has_ms1) {
            const int r0 = bm + 16 + g;
            const int r1 = r0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int c0 = nt * 16 + ns * 8 + 2 * t;
                if (r0 < M) *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r0) * N + c0]) = f32_pair_to_bf16x2_u32(facc[1][ns][0], facc[1][ns][1]);
                if (r1 < M) *reinterpret_cast<uint32_t*>(&output[static_cast<int64_t>(r1) * N + c0]) = f32_pair_to_bf16x2_u32(facc[1][ns][2], facc[1][ns][3]);
            }
        }
        return;
    }

    const int tile_id = bm_tile * gridDim.x + bn_tile;
    const int64_t tile_stride = static_cast<int64_t>(BM) * BN;
    float* dst_p = split_partials + (static_cast<int64_t>(tile_id) * split_k + ks) * tile_stride;
    if (valid_nt) {
        {
            const int lr0 = g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&dst_p[lr0 * BN + lc0]) = make_float2(facc[0][ns][0], facc[0][ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * BN + lc0]) = make_float2(facc[0][ns][2], facc[0][ns][3]);
            }
        }
        if (has_ms1) {
            const int lr0 = 16 + g;
            const int lr1 = lr0 + 8;
            #pragma unroll
            for (int ns = 0; ns < 2; ++ns) {
                const int lc0 = warp * 16 + ns * 8 + 2 * t;
                *reinterpret_cast<float2*>(&dst_p[lr0 * BN + lc0]) = make_float2(facc[1][ns][0], facc[1][ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * BN + lc0]) = make_float2(facc[1][ns][2], facc[1][ns][3]);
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

// Prefill HX6 W6A8: BM=64, BN=128 (8 warps = 2M x 4N), 3-stage BK_STAGE=64 cp.async.cg
extern "C" __global__ __launch_bounds__(256, 2) void hx6_gemm_w6a8_m64n128_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 64, BN = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][8][2][3][32];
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
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 384 + half * 192;
            uint32_t* dst = &smem.main.b[buf][warp][0][0][0];
            cp_async_cg_16_zfill(cvta_smem_u32(dst + lane * 4), src + lane * 4, live_b);
            if (lane < 16) {
                const int u4 = lane + 32;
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[s0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[s0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[s0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[s0][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[s1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[s1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[s1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[s1][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                const float2 sb2 = __half22float2(*reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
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
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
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

// Prefill HX6 W6A8: BM=64, BN=64 (4 warps = 2M x 2N), 3-stage BK_STAGE=64 cp.async.cg
extern "C" __global__ __launch_bounds__(128, 3) void hx6_gemm_w6a8_m64n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 64, BN = 64, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[3][BM * STRIDE];
            __align__(16) uint32_t b[3][4][2][3][32];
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
            const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 384 + half * 192;
            uint32_t* dst = &smem.main.b[buf][warp][0][0][0];
            cp_async_cg_16_zfill(cvta_smem_u32(dst + lane * 4), src + lane * 4, live_b);
            if (lane < 16) {
                const int u4 = lane + 32;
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[s0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[s0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[s0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[s0][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[s1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[s1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[s1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[s1][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                const float2 sb2 = __half22float2(*reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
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
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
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

// Dense Prefill HX6 W6A8: BM=128, BN=128 (512 threads = 4M x 4N), 2-stage BK_STAGE=64 cp.async.cg
extern "C" __global__ __launch_bounds__(512, 1) void hx6_gemm_w6a8_m128n128_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 128, BN = 128, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][BM * STRIDE];       // 16,384 B
            __align__(16) uint32_t b[2][8][2][3][32];     // 12,288 B
            __align__(16) float sa[2][BM];                //  1,024 B
            __align__(16) uint16_t sb_u16[2][BN];         //    512 B
        } main;                                           // 30,208 B
        __align__(16) uint16_t out[BM][BN + 8];           // 34,816 B
    } smem;

    const int num_kb = K >> 7;
    if (num_kb <= 0) return;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;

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
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            const int nt_loc = tid >> 6; // 0..7
            const int u4 = tid & 63;     // 0..47 live
            if (u4 < 48) {
                const int nt = bn16 + nt_loc;
                const int live_b = (nt < n16) ? 1 : 0;
                const int safe_nt = live_b ? nt : 0;
                const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 384 + half * 192;
                uint32_t* dst = &smem.main.b[buf][nt_loc][0][0][0];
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[0][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if (kb + 1 < num_kb) {
            issue_stage(0, kb + 1, 0);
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
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[1][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                const float2 sb2 = __half22float2(*reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
                facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<0>();
            __syncthreads();
            issue_stage(1, kb + 1, 1);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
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
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 512;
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

// Dense Prefill HX6 W6A8: BM=128, BN=64 (256 threads = 4M x 2N), 2-stage BK_STAGE=64 cp.async.cg
extern "C" __global__ __launch_bounds__(256, 2) void hx6_gemm_w6a8_m128n64_sm89(
    const int8_t* __restrict__ A_q,
    const float* __restrict__ A_s,
    const uint32_t* __restrict__ w_packed,
    const uint16_t* __restrict__ s_packed,
    uint16_t* __restrict__ output,
    int32_t M,
    int32_t N,
    int32_t K
) {
    constexpr int BM = 128, BN = 64, BK_STAGE = 64, STRIDE = 64;
    __shared__ union {
        struct {
            __align__(16) int8_t a[2][BM * STRIDE];       // 16,384 B
            __align__(16) uint32_t b[2][4][2][3][32];     //  6,144 B
            __align__(16) float sa[2][BM];                //  1,024 B
            __align__(16) uint16_t sb_u16[2][BN];         //    256 B
        } main;                                           // 23,808 B
        __align__(16) uint16_t out[BM][BN + 8];           // 18,432 B
    } smem;

    const int num_kb = K >> 7;
    if (num_kb <= 0) return;

    int bm_idx, bn_idx;
    swizzle_cta_mn<8>(bm_idx, bn_idx, gridDim.y, gridDim.x);
    const int bm = bm_idx * BM;
    const int bn = bn_idx * BN;
    const int bn16 = bn >> 4;
    const int n16 = N >> 4;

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
            const int idx = tid + i * 256;
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gr = bm + r;
            const int live = (gr < M) ? 1 : 0;
            const int safe_r = live ? gr : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.a[buf][r * STRIDE + (c16_phys << 4)]),
                &A_q[static_cast<int64_t>(safe_r) * K + k_off + (c16 << 4)],
                live);
        }
        {
            const int nt_loc = tid >> 6; // 0..3
            const int u4 = tid & 63;     // 0..47 live
            if (u4 < 48) {
                const int nt = bn16 + nt_loc;
                const int live_b = (nt < n16) ? 1 : 0;
                const int safe_nt = live_b ? nt : 0;
                const uint32_t* src = w_packed + (static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 384 + half * 192;
                uint32_t* dst = &smem.main.b[buf][nt_loc][0][0][0];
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
            cp_async_cg_16_zfill(
                cvta_smem_u32(&smem.main.sb_u16[sbuf][nt_loc * 16 + h8]),
                &s_packed[(static_cast<int64_t>(safe_nt) * num_kb + kb_idx) * 16 + h8],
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

        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c16 = ks * 2 + ldm_a_c16_sub;
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int ms = 0; ms < 2; ++ms) {
                const int r = wm + ms * 16 + ldm_a_row;
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[0][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[0][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[0][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[0][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
                }
            }
        }

        cp_async_wait<0>();
        __syncthreads();

        if (kb + 1 < num_kb) {
            issue_stage(0, kb + 1, 0);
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
                const int c16_phys = c16 ^ ((r >> 1) & 3);
                ldmatrix_x4(a0[ms], a1[ms], a2[ms], a3[ms], cvta_smem_u32(&smem.main.a[1][r * STRIDE + (c16_phys << 4)]));
            }
            #pragma unroll
            for (int nt_loc = 0; nt_loc < 2; ++nt_loc) {
                const uint32_t p0 = smem.main.b[1][wn_nt + nt_loc][ks][0][lane];
                const uint32_t p1 = smem.main.b[1][wn_nt + nt_loc][ks][1][lane];
                const uint32_t p2 = smem.main.b[1][wn_nt + nt_loc][ks][2][lane];
                uint32_t b00, b01, b10, b11;
                unpack_16x6b_to_s8x4x4(p0, p1, p2, b00, b01, b10, b11);
                #pragma unroll
                for (int ms = 0; ms < 2; ++ms) {
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3], a0[ms], a1[ms], a2[ms], a3[ms], b00, b01, iacc[ms][nt_loc * 2 + 0][0], iacc[ms][nt_loc * 2 + 0][1], iacc[ms][nt_loc * 2 + 0][2], iacc[ms][nt_loc * 2 + 0][3]);
                    mma_int8_s32_m16n8k32(iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3], a0[ms], a1[ms], a2[ms], a3[ms], b10, b11, iacc[ms][nt_loc * 2 + 1][0], iacc[ms][nt_loc * 2 + 1][1], iacc[ms][nt_loc * 2 + 1][2], iacc[ms][nt_loc * 2 + 1][3]);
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
                const float2 sb2 = __half22float2(*reinterpret_cast<const __half2*>(&smem.main.sb_u16[cur_sb][col_loc]));
                facc[ms][ns][0] = a8_magic_promote(facc[ms][ns][0], iacc[ms][ns][0], sa0 * sb2.x);
                facc[ms][ns][1] = a8_magic_promote(facc[ms][ns][1], iacc[ms][ns][1], sa0 * sb2.y);
                facc[ms][ns][2] = a8_magic_promote(facc[ms][ns][2], iacc[ms][ns][2], sa1 * sb2.x);
                facc[ms][ns][3] = a8_magic_promote(facc[ms][ns][3], iacc[ms][ns][3], sa1 * sb2.y);
            }
        }

        if (kb + 1 < num_kb) {
            cp_async_wait<0>();
            __syncthreads();
            issue_stage(1, kb + 1, 1);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();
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
            *reinterpret_cast<uint32_t*>(&smem.out[lr0][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][0], facc[ms][ns][1]);
            *reinterpret_cast<uint32_t*>(&smem.out[lr1][lc0]) = f32_pair_to_bf16x2_u32(facc[ms][ns][2], facc[ms][ns][3]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int idx = tid + i * 256;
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
