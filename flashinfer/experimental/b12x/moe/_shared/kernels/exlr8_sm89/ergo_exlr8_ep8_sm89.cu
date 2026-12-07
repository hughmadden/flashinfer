// ============================================================================
// Native SM89 (Ada) & SM120/SM121 (Blackwell) EXLR8-V2 `mul1` (0x83DCD12D)
// & ExLlamaV3 `mcg` (0xCBAC1FED) EP4/EP8 MoE Kernel Suite for Ergo (ReLU^2)
// ============================================================================
//
// Hardware-First SM89 + SM120 Optimizations:
//   1. P16 activation layout ([0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15] per K16)
//      applied once in exlr8_up_prep_fp8 and UP epilogues -> ZERO SHFL & ZERO PRMT
//      in ALL weight tile decode loops (both dec_fp8 and prefill)!
//   2. Single-word K2 shf.r.wrap.b32 (30-bit span fits in 1x 32-bit funnel shift)
//      for BOTH CB_MCG and CB_MUL1 -> eliminates 64-bit shifts & second window!
//   3. Double-buffered coalesced 16B cp.async.cg.L2::cache_hint (evict_first)
//      sm_wraw[2] -> 100% 128B-aligned streaming weight loads without polluting
//      SM120 128 MB L2 cache (keeps hot activations/KV resident)!
//   4. True __hfma2 (fma.rn.f16x2) inner loop in dec_fp16 nb==1
//      (cap=256 -> max sum <= 16,176 << 65,504) -> eliminates 96 FP16->FP32
//      CVTs per bc per warp!
//   5. Multi-M-tile sm_b ldmatrix_x4 sharing in prefill:
//      - RUN_2MI_F32ACC across BM=128/256/320 (2x fewer B-LDSMs for SM120 default!)
//      - RUN_2MI_F16ACC across BM=128/256/320 and 4-way on BM=256 F16Acc!
//   6. EP4/EP2-ready route grouping (SMEM[128], parallel 4-warp prefix-sum).
//
// 100% pure SM89+/SM120a PTX — zero LUT SMEM, zero register spills.
// ============================================================================

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>

// ============================================================================
// Common Device Primitives (100% SM89 native)
// ============================================================================

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ float bf16_lo_to_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16_hi_to_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float bf16_round_f32(float f) {
    __nv_bfloat16 b = __float2bfloat16(f);
    return __bfloat162float(b);
}

__device__ __forceinline__ uint2 f32x4_to_h2x2_sat(float4 v) {
    __half2 h01 = __floats2half2_rn(
        fminf(fmaxf(v.x, -65504.0f), 65504.0f),
        fminf(fmaxf(v.y, -65504.0f), 65504.0f));
    __half2 h23 = __floats2half2_rn(
        fminf(fmaxf(v.z, -65504.0f), 65504.0f),
        fminf(fmaxf(v.w, -65504.0f), 65504.0f));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    return out;
}

__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 v) {
    __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
    __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b01);
    out.y = *reinterpret_cast<const uint32_t*>(&b23);
    return out;
}

__device__ __forceinline__ uint32_t f32x4_to_e4m3x4(float4 v) {
    uint16_t lo, hi;
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(lo) : "f"(v.y), "f"(v.x));
    asm volatile("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(hi) : "f"(v.w), "f"(v.z));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// Within-K16 permutation P16 = [0,1,8,9, 2,3,10,11, 4,5,12,13, 6,7,14,15]:
// Maps 4 consecutive lanes (q = lane&3) holding [4q, 4q+1, 4q+2, 4q+3] into
// exact native mul1 output order [2q, 2q+1, 2q+8, 2q+9] so weight tile decode
// needs ZERO shuffles and ZERO byte_perms!
__device__ __forceinline__ uint32_t exlr8_e4m3_to_p16(uint32_t q4, uint32_t lane) {
    const uint32_t q = lane & 3u;
    const uint32_t base4 = lane & ~3u;
    const uint32_t lo_lane = base4 + (q >> 1);
    const uint32_t hi_lane = lo_lane + 2u;
    const uint32_t v_lo = __shfl_sync(0xFFFFFFFFu, q4, lo_lane);
    const uint32_t v_hi = __shfl_sync(0xFFFFFFFFu, q4, hi_lane);
    return ((q & 1u) == 0u) ? __byte_perm(v_lo, v_hi, 0x5410u)
                            : __byte_perm(v_lo, v_hi, 0x7632u);
}

__device__ __forceinline__ uint32_t e4m3x2_to_f16x2(uint16_t e2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(e2));
    return h2;
}

__device__ __forceinline__ uint32_t smem_u32addr(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ void cp_async_16_w_stream(
    uint32_t smem_addr, const void* gmem_ptr, uint64_t l2_policy
) {
    asm volatile(
        "cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "l"(l2_policy)
    );
}

__device__ __forceinline__ void cp_async_16_zfill(uint32_t smem_addr, const void* gmem_ptr, bool pred) {
    int src_bytes = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes)
    );
}

__device__ __forceinline__ uint32_t exlr8_shf_r_wrap(
    uint32_t lo, uint32_t hi, uint32_t shift
) {
    uint32_t out;
    asm("shf.r.wrap.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(lo), "r"(hi), "r"(shift));
    return out;
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::);
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr)
    );
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

__device__ __forceinline__ void accum_f16_16x16_scaled(
    float (&acc)[8],
    uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3,
    float s_lo, float s_hi
) {
    float2 f0 = __half22float2(u32_to_h2(c0));
    float2 f1 = __half22float2(u32_to_h2(c1));
    float2 f2 = __half22float2(u32_to_h2(c2));
    float2 f3 = __half22float2(u32_to_h2(c3));
    acc[0] = fmaf(f0.x, s_lo, acc[0]);
    acc[1] = fmaf(f0.y, s_lo, acc[1]);
    acc[2] = fmaf(f1.x, s_hi, acc[2]);
    acc[3] = fmaf(f1.y, s_hi, acc[3]);
    acc[4] = fmaf(f2.x, s_lo, acc[4]);
    acc[5] = fmaf(f2.y, s_lo, acc[5]);
    acc[6] = fmaf(f3.x, s_hi, acc[6]);
    acc[7] = fmaf(f3.y, s_hi, acc[7]);
}

__device__ __forceinline__ void exlr8_fwht128_contig4(float4& v, uint32_t lane) {
    float a0 = v.x + v.y, b0 = v.x - v.y;
    float a1 = v.z + v.w, b1 = v.z - v.w;
    v.x = a0 + a1;
    v.y = b0 + b1;
    v.z = a0 - a1;
    v.w = b0 - b1;
    #pragma unroll
    for (int d = 1; d <= 16; d <<= 1) {
        float ox = __shfl_xor_sync(0xFFFFFFFFu, v.x, d);
        float oy = __shfl_xor_sync(0xFFFFFFFFu, v.y, d);
        float oz = __shfl_xor_sync(0xFFFFFFFFu, v.z, d);
        float ow = __shfl_xor_sync(0xFFFFFFFFu, v.w, d);
        bool lo = ((lane & static_cast<uint32_t>(d)) == 0u);
        v.x = lo ? (v.x + ox) : (ox - v.x);
        v.y = lo ? (v.y + oy) : (oy - v.y);
        v.z = lo ? (v.z + oz) : (oz - v.z);
        v.w = lo ? (v.w + ow) : (ow - v.w);
    }
    constexpr float inv = 0.08838834764831845f;
    v.x *= inv;
    v.y *= inv;
    v.z *= inv;
    v.w *= inv;
}

// ============================================================================
// EXLR8-V2 `mul1` (0x83DCD12D, FP8 E4M3) Core Tile Decoders (K=2 and K=3)
// ============================================================================

template <int K>
__device__ __forceinline__ void exlr8_lane_geom(
    uint32_t lane, uint32_t& ia, uint32_t& ib, uint32_t& s2
) {
    constexpr uint32_t RING = 8u * static_cast<uint32_t>(K);
    const uint32_t b1 = (8u * lane + 257u) * static_cast<uint32_t>(K);
    const uint32_t b0 = b1 - 16u;
    const uint32_t b2 = b1 + 7u * static_cast<uint32_t>(K);
    const uint32_t i0 = b0 >> 5;
    const uint32_t i2 = (b2 - 1u) >> 5;
    ia = (i0 >= RING) ? (i0 - RING) : i0;
    ib = (i2 >= RING) ? (i2 - RING) : i2;
    s2 = (i2 + 1u) * 32u - b2;
}

// Single-word K=2 EXLR8-V2 `mul1` decoder: 30-bit span fits in 1x shf.r.wrap.b32!
__device__ __forceinline__ void exlr8_mul1_e4m3x8_core_k2(
    uint32_t win_a, uint32_t& e_lo, uint32_t& e_hi
) {
    asm(
        "{\n"
        "  .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7;\n"
        "  .reg .b32 h01,h23,h45,h67, M, ones, acc, kinv, kbias;\n"
        "  .reg .b16 e01,e23,e45,e67;\n"
        "  mov.b32 M, 0x83DCD12D;\n"
        "  mov.b32 ones, 0x01010101;\n"
        "  mov.b32 acc, 0x00006400;\n"
        "  mov.b32 kinv, 0x1eee1eee;\n"
        "  mov.b32 kbias, 0xc931c931;\n"
        "  prmt.b32 w7, %2, 0, 0x4410;\n"
        "  shl.b32 w6, %2, 14; shr.u32 w6, w6, 16;\n"
        "  shr.u32 w5, %2, 4;  and.b32 w5, w5, 0xffff;\n"
        "  shl.b32 w4, %2, 10; shr.u32 w4, w4, 16;\n"
        "  prmt.b32 w3, %2, 0, 0x4421;\n"
        "  shl.b32 w2, %2, 6;  shr.u32 w2, w2, 16;\n"
        "  shr.u32 w1, %2, 12; and.b32 w1, w1, 0xffff;\n"
        "  shl.b32 w0, %2, 2;  shr.u32 w0, w0, 16;\n"
        "  mul.lo.u32 w0, w0, M;  dp4a.u32.u32 w0, w0, ones, acc;\n"
        "  mul.lo.u32 w1, w1, M;  dp4a.u32.u32 w1, w1, ones, acc;\n"
        "  mul.lo.u32 w2, w2, M;  dp4a.u32.u32 w2, w2, ones, acc;\n"
        "  mul.lo.u32 w3, w3, M;  dp4a.u32.u32 w3, w3, ones, acc;\n"
        "  mul.lo.u32 w4, w4, M;  dp4a.u32.u32 w4, w4, ones, acc;\n"
        "  mul.lo.u32 w5, w5, M;  dp4a.u32.u32 w5, w5, ones, acc;\n"
        "  mul.lo.u32 w6, w6, M;  dp4a.u32.u32 w6, w6, ones, acc;\n"
        "  mul.lo.u32 w7, w7, M;  dp4a.u32.u32 w7, w7, ones, acc;\n"
        "  prmt.b32 h01, w0, w1, 0x5410;\n"
        "  prmt.b32 h23, w2, w3, 0x5410;\n"
        "  prmt.b32 h45, w4, w5, 0x5410;\n"
        "  prmt.b32 h67, w6, w7, 0x5410;\n"
        "  fma.rn.f16x2 h01, h01, kinv, kbias;\n"
        "  fma.rn.f16x2 h23, h23, kinv, kbias;\n"
        "  fma.rn.f16x2 h45, h45, kinv, kbias;\n"
        "  fma.rn.f16x2 h67, h67, kinv, kbias;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e01, h01;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e23, h23;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e45, h45;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e67, h67;\n"
        "  mov.b32 %0, {e01, e23};\n"
        "  mov.b32 %1, {e45, e67};\n"
        "}\n"
        : "=r"(e_lo), "=r"(e_hi)
        : "r"(win_a)
    );
}

__device__ __forceinline__ void exlr8_mul1_e4m3x8_core_k3(
    uint32_t win_a, uint32_t win_b, uint32_t& e_lo, uint32_t& e_hi
) {
    asm(
        "{\n"
        "  .reg .b32 w0,w1,w2,w3,w4,w5,w6,w7;\n"
        "  .reg .b32 h01,h23,h45,h67, M, ones, acc, kinv, kbias;\n"
        "  .reg .b16 e01,e23,e45,e67;\n"
        "  mov.b32 M, 0x83DCD12D;\n"
        "  mov.b32 ones, 0x01010101;\n"
        "  mov.b32 acc, 0x00006400;\n"
        "  mov.b32 kinv, 0x1eee1eee;\n"
        "  mov.b32 kbias, 0xc931c931;\n"
        "  and.b32 w7, %2, 0xffff;\n"
        "  shr.u32 w6, %2, 3;  and.b32 w6, w6, 0xffff;\n"
        "  shr.u32 w5, %2, 6;  and.b32 w5, w5, 0xffff;\n"
        "  shr.u32 w4, %2, 9;  and.b32 w4, w4, 0xffff;\n"
        "  and.b32 w3, %3, 0xffff;\n"
        "  shr.u32 w2, %3, 3;  and.b32 w2, w2, 0xffff;\n"
        "  shr.u32 w1, %3, 6;  and.b32 w1, w1, 0xffff;\n"
        "  shr.u32 w0, %3, 9;  and.b32 w0, w0, 0xffff;\n"
        "  mul.lo.u32 w0, w0, M;  dp4a.u32.u32 w0, w0, ones, acc;\n"
        "  mul.lo.u32 w1, w1, M;  dp4a.u32.u32 w1, w1, ones, acc;\n"
        "  mul.lo.u32 w2, w2, M;  dp4a.u32.u32 w2, w2, ones, acc;\n"
        "  mul.lo.u32 w3, w3, M;  dp4a.u32.u32 w3, w3, ones, acc;\n"
        "  mul.lo.u32 w4, w4, M;  dp4a.u32.u32 w4, w4, ones, acc;\n"
        "  mul.lo.u32 w5, w5, M;  dp4a.u32.u32 w5, w5, ones, acc;\n"
        "  mul.lo.u32 w6, w6, M;  dp4a.u32.u32 w6, w6, ones, acc;\n"
        "  mul.lo.u32 w7, w7, M;  dp4a.u32.u32 w7, w7, ones, acc;\n"
        "  prmt.b32 h01, w0, w1, 0x5410;\n"
        "  prmt.b32 h23, w2, w3, 0x5410;\n"
        "  prmt.b32 h45, w4, w5, 0x5410;\n"
        "  prmt.b32 h67, w6, w7, 0x5410;\n"
        "  fma.rn.f16x2 h01, h01, kinv, kbias;\n"
        "  fma.rn.f16x2 h23, h23, kinv, kbias;\n"
        "  fma.rn.f16x2 h45, h45, kinv, kbias;\n"
        "  fma.rn.f16x2 h67, h67, kinv, kbias;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e01, h01;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e23, h23;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e45, h45;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e67, h67;\n"
        "  mov.b32 %0, {e01, e23};\n"
        "  mov.b32 %1, {e45, e67};\n"
        "}\n"
        : "=r"(e_lo), "=r"(e_hi)
        : "r"(win_a), "r"(win_b)
    );
}

enum Exlr8Codebook : int {
    CB_MUL1 = 0,
    CB_MCG  = 1,
};

// ============================================================================
// ExLlamaV3 v1.2.0 `mcg` (0xCBAC1FED, FP16 exact / E4M3) Core Tile Decoders
//   - Register-minimal pair-wise extraction (only 7 live regs vs 15!)
//   - Single-word K=2 shf.r.wrap.b32 (30-bit span -> 0x 64-bit shift, 0 win_b!)
//   - Exact 5-op PTX per pair: mul.lo.u32 + lop3.b32 (0x6a) + 2x prmt + add.rn.f16x2
//   - Direct exact FP16 for dec_fp16 (ZERO E4M3 quantization loss, fewer ops than mul1!)
// ============================================================================
__device__ __forceinline__ void exlr8_mcg_f16x4_core_k2(
    uint32_t win_a,
    uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67
) {
    asm(
        "{\n"
        "  .reg .b32 wa, wb, t0, t1, M, mask, bias;\n"
        "  mov.b32 M, 0xCBAC1FED;\n"
        "  mov.b32 mask, 0x8fff8fff;\n"
        "  mov.b32 bias, 0x3b603b60;\n"
        "  shl.b32 wa, %4, 2;  shr.u32 wa, wa, 16;\n"
        "  shr.u32 wb, %4, 12; and.b32 wb, wb, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %0, t0, t1;\n"
        "  shl.b32 wa, %4, 6;  shr.u32 wa, wa, 16;\n"
        "  prmt.b32 wb, %4, 0, 0x4421;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %1, t0, t1;\n"
        "  shl.b32 wa, %4, 10; shr.u32 wa, wa, 16;\n"
        "  shr.u32 wb, %4, 4;  and.b32 wb, wb, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %2, t0, t1;\n"
        "  shl.b32 wa, %4, 14; shr.u32 wa, wa, 16;\n"
        "  prmt.b32 wb, %4, 0, 0x4410;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %3, t0, t1;\n"
        "}\n"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(win_a)
    );
}

__device__ __forceinline__ void exlr8_mcg_f16x4_core_k3(
    uint32_t win_a, uint32_t win_b,
    uint32_t& h01, uint32_t& h23, uint32_t& h45, uint32_t& h67
) {
    asm(
        "{\n"
        "  .reg .b32 wa, wb, t0, t1, M, mask, bias;\n"
        "  mov.b32 M, 0xCBAC1FED;\n"
        "  mov.b32 mask, 0x8fff8fff;\n"
        "  mov.b32 bias, 0x3b603b60;\n"
        "  shr.u32 wa, %5, 9;  and.b32 wa, wa, 0xffff;\n"
        "  shr.u32 wb, %5, 6;  and.b32 wb, wb, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %0, t0, t1;\n"
        "  shr.u32 wa, %5, 3;  and.b32 wa, wa, 0xffff;\n"
        "  and.b32 wb, %5, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %1, t0, t1;\n"
        "  shr.u32 wa, %4, 9;  and.b32 wa, wa, 0xffff;\n"
        "  shr.u32 wb, %4, 6;  and.b32 wb, wb, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %2, t0, t1;\n"
        "  shr.u32 wa, %4, 3;  and.b32 wa, wa, 0xffff;\n"
        "  and.b32 wb, %4, 0xffff;\n"
        "  mul.lo.u32 wa, wa, M;  lop3.b32 wa, wa, mask, bias, 0x6a;\n"
        "  mul.lo.u32 wb, wb, M;  lop3.b32 wb, wb, mask, bias, 0x6a;\n"
        "  prmt.b32 t0, wa, wb, 0x5410;  prmt.b32 t1, wa, wb, 0x7632;  add.rn.f16x2 %3, t0, t1;\n"
        "}\n"
        : "=r"(h01), "=r"(h23), "=r"(h45), "=r"(h67)
        : "r"(win_a), "r"(win_b)
    );
}

__device__ __forceinline__ void exlr8_f16x4_to_e4m3x8(
    uint32_t h01, uint32_t h23, uint32_t h45, uint32_t h67,
    uint32_t& e_lo, uint32_t& e_hi
) {
    asm(
        "{\n"
        "  .reg .b16 e01, e23, e45, e67;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e01, %2;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e23, %3;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e45, %4;\n"
        "  cvt.rn.satfinite.e4m3x2.f16x2 e67, %5;\n"
        "  mov.b32 %0, {e01, e23};\n"
        "  mov.b32 %1, {e45, e67};\n"
        "}\n"
        : "=r"(e_lo), "=r"(e_hi)
        : "r"(h01), "r"(h23), "r"(h45), "r"(h67)
    );
}

// ZERO-SHFL SMEM tile decoder -> native P16 E4M3 (e_lo, e_hi)!
// Bank-free on sm_wraw (0 shuffles, 0 byte_perms; single-word shf.r.wrap.b32 for K=2!).
template <int K, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_decode_b_e4m3_p16_smem(
    const uint32_t* __restrict__ tile_smem,
    uint32_t ia, uint32_t ib, uint32_t s2,
    uint32_t& e_lo, uint32_t& e_hi
) {
    static_assert(K == 2 || K == 3, "EXLR8/EXL3 supports K=2 and K=3");
    const uint32_t a = tile_smem[ia];
    const uint32_t b = tile_smem[ib];
    if constexpr (K == 2) {
        const uint32_t win_a = exlr8_shf_r_wrap(b, a, s2);
        if constexpr (CB == CB_MUL1) {
            exlr8_mul1_e4m3x8_core_k2(win_a, e_lo, e_hi);
        } else {
            uint32_t h01, h23, h45, h67;
            exlr8_mcg_f16x4_core_k2(win_a, h01, h23, h45, h67);
            exlr8_f16x4_to_e4m3x8(h01, h23, h45, h67, e_lo, e_hi);
        }
    } else {
        const uint32_t win_a = exlr8_shf_r_wrap(b, a, s2);
        const uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        const uint32_t win_b = static_cast<uint32_t>(merged >> (s2 + 12u));
        if constexpr (CB == CB_MUL1) {
            exlr8_mul1_e4m3x8_core_k3(win_a, win_b, e_lo, e_hi);
        } else {
            uint32_t h01, h23, h45, h67;
            exlr8_mcg_f16x4_core_k3(win_a, win_b, h01, h23, h45, h67);
            exlr8_f16x4_to_e4m3x8(h01, h23, h45, h67, e_lo, e_hi);
        }
    }
}

// ZERO-SHFL SMEM tile decoder -> exact FP16 m16n8k16 B-fragment!
template <int K, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_decode_b_fp16_smem(
    const uint32_t* __restrict__ tile_smem,
    uint32_t ia, uint32_t ib, uint32_t s2,
    uint32_t& b0_lo, uint32_t& b1_lo, uint32_t& b0_hi, uint32_t& b1_hi
) {
    static_assert(K == 2 || K == 3, "EXLR8/EXL3 supports K=2 and K=3");
    if constexpr (CB == CB_MUL1) {
        uint32_t e_lo, e_hi;
        exlr8_decode_b_e4m3_p16_smem<K, CB_MUL1>(tile_smem, ia, ib, s2, e_lo, e_hi);
        b0_lo = e4m3x2_to_f16x2(static_cast<uint16_t>(e_lo));
        b1_lo = e4m3x2_to_f16x2(static_cast<uint16_t>(e_lo >> 16));
        b0_hi = e4m3x2_to_f16x2(static_cast<uint16_t>(e_hi));
        b1_hi = e4m3x2_to_f16x2(static_cast<uint16_t>(e_hi >> 16));
    } else {
        const uint32_t a = tile_smem[ia];
        const uint32_t b = tile_smem[ib];
        if constexpr (K == 2) {
            const uint32_t win_a = exlr8_shf_r_wrap(b, a, s2);
            exlr8_mcg_f16x4_core_k2(win_a, b0_lo, b1_lo, b0_hi, b1_hi);
        } else {
            const uint32_t win_a = exlr8_shf_r_wrap(b, a, s2);
            const uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
            const uint32_t win_b = static_cast<uint32_t>(merged >> (s2 + 12u));
            exlr8_mcg_f16x4_core_k3(win_a, win_b, b0_lo, b1_lo, b0_hi, b1_hi);
        }
    }
}

// Helper to stage one 128x128 weight block (4 KiB K2 / 6 KiB K3) using 256 threads
// Uses L2::evict_first streaming cache policy to preserve SM120 128 MB L2 for activations/KV.
template <int K>
__device__ __forceinline__ void exlr8_cp_async_wblk_256(
    uint32_t smem_dst_addr, const uint32_t* gmem_blk_ptr, uint32_t tid
) {
    const uint64_t l2_pol = l2_evict_first_policy();
    // K=2: 256 chunks x 16B = 4096 B (1 per thread)
    // K=3: 384 chunks x 16B = 6144 B (1 per thread + 1 for tid < 128)
    cp_async_16_w_stream(smem_dst_addr + tid * 16u, gmem_blk_ptr + tid * 4u, l2_pol);
    if constexpr (K == 3) {
        if (tid < 128u) {
            cp_async_16_w_stream(smem_dst_addr + (tid + 256u) * 16u, gmem_blk_ptr + (tid + 256u) * 4u, l2_pol);
        }
    }
}

// ============================================================================
// Unit-Test Microkernels: Bit-Exact Tile Decoder Verification (K=2 and K=3)
// ============================================================================

template <int K, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_test_decode_tile_impl(
    const uint32_t* __restrict__ tile_u32,
    float* __restrict__ out_fp16_path,
    uint8_t* __restrict__ out_contig4_path,
    uint8_t* __restrict__ out_mma_path,
    uint32_t n_tiles
) {
    constexpr uint32_t TW = 8u * static_cast<uint32_t>(K);
    const uint32_t tidx = blockIdx.x;
    if (tidx >= n_tiles) return;
    const uint32_t lane = threadIdx.x;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    uint32_t ia, ib, s2;
    exlr8_lane_geom<K>(lane, ia, ib, s2);

    __shared__ uint32_t sm_tile[24];
    const uint32_t* src = tile_u32 + static_cast<uint64_t>(tidx) * TW;
    if (lane < TW) sm_tile[lane] = __ldcs(&src[lane]);
    __syncthreads();

    // 1. FP16 SMEM path
    uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
    exlr8_decode_b_fp16_smem<K, CB>(sm_tile, ia, ib, s2, b0_lo, b1_lo, b0_hi, b1_hi);
    float2 f0l = __half22float2(u32_to_h2(b0_lo));
    float2 f1l = __half22float2(u32_to_h2(b1_lo));
    float2 f0h = __half22float2(u32_to_h2(b0_hi));
    float2 f1h = __half22float2(u32_to_h2(b1_hi));
    float* dst_f = out_fp16_path + static_cast<uint64_t>(tidx) * 256u;
    dst_f[g * 16u + 2u * t + 0u] = f0l.x;
    dst_f[g * 16u + 2u * t + 1u] = f0l.y;
    dst_f[g * 16u + 2u * t + 8u] = f1l.x;
    dst_f[g * 16u + 2u * t + 9u] = f1l.y;
    dst_f[(g + 8u) * 16u + 2u * t + 0u] = f0h.x;
    dst_f[(g + 8u) * 16u + 2u * t + 1u] = f0h.y;
    dst_f[(g + 8u) * 16u + 2u * t + 8u] = f1h.x;
    dst_f[(g + 8u) * 16u + 2u * t + 9u] = f1h.y;

    // 2. Native P16 E4M3 SMEM path (unpacked back to natural [16_n, 16_k] to verify exact bit match!)
    uint32_t e_lo, e_hi;
    exlr8_decode_b_e4m3_p16_smem<K, CB>(sm_tile, ia, ib, s2, e_lo, e_hi);
    uint8_t* dst_c = out_contig4_path + static_cast<uint64_t>(tidx) * 256u;
    dst_c[g * 16u + 2u * t + 0u] = static_cast<uint8_t>(e_lo & 0xFFu);
    dst_c[g * 16u + 2u * t + 1u] = static_cast<uint8_t>((e_lo >> 8) & 0xFFu);
    dst_c[g * 16u + 2u * t + 8u] = static_cast<uint8_t>((e_lo >> 16) & 0xFFu);
    dst_c[g * 16u + 2u * t + 9u] = static_cast<uint8_t>((e_lo >> 24) & 0xFFu);
    dst_c[(g + 8u) * 16u + 2u * t + 0u] = static_cast<uint8_t>(e_hi & 0xFFu);
    dst_c[(g + 8u) * 16u + 2u * t + 1u] = static_cast<uint8_t>((e_hi >> 8) & 0xFFu);
    dst_c[(g + 8u) * 16u + 2u * t + 8u] = static_cast<uint8_t>((e_hi >> 16) & 0xFFu);
    dst_c[(g + 8u) * 16u + 2u * t + 9u] = static_cast<uint8_t>((e_hi >> 24) & 0xFFu);

    // 3. Verify inverse of exlr8_e4m3_to_p16 matches e_lo/e_hi identically!
    const uint32_t p_lo = __shfl_xor_sync(0xFFFFFFFFu, e_lo, 1);
    const uint32_t p_hi = __shfl_xor_sync(0xFFFFFFFFu, e_hi, 1);
    const uint32_t c_lo = ((t & 1u) == 0u) ? __byte_perm(e_lo, p_lo, 0x5410u) : __byte_perm(p_lo, e_lo, 0x7632u);
    const uint32_t c_hi = ((t & 1u) == 0u) ? __byte_perm(e_hi, p_hi, 0x5410u) : __byte_perm(p_hi, e_hi, 0x7632u);
    const uint32_t k_quad = ((t & 1u) << 1) | (t >> 1);
    uint8_t* dst_m = out_mma_path + static_cast<uint64_t>(tidx) * 256u;
    *reinterpret_cast<uint32_t*>(dst_m + g * 16u + k_quad * 4u) = c_lo;
    *reinterpret_cast<uint32_t*>(dst_m + (g + 8u) * 16u + k_quad * 4u) = c_hi;
}

extern "C" __global__ __launch_bounds__(32, 8) void exlr8_test_decode_tile_k2(
    const uint32_t* tile_u32, float* out_fp16, uint8_t* out_c4, uint8_t* out_mma, uint32_t n_tiles
) { exlr8_test_decode_tile_impl<2, CB_MUL1>(tile_u32, out_fp16, out_c4, out_mma, n_tiles); }

extern "C" __global__ __launch_bounds__(32, 8) void exlr8_test_decode_tile_k3(
    const uint32_t* tile_u32, float* out_fp16, uint8_t* out_c4, uint8_t* out_mma, uint32_t n_tiles
) { exlr8_test_decode_tile_impl<3, CB_MUL1>(tile_u32, out_fp16, out_c4, out_mma, n_tiles); }

extern "C" __global__ __launch_bounds__(32, 8) void exlr8_test_decode_tile_mcg_k2(
    const uint32_t* tile_u32, float* out_fp16, uint8_t* out_c4, uint8_t* out_mma, uint32_t n_tiles
) { exlr8_test_decode_tile_impl<2, CB_MCG>(tile_u32, out_fp16, out_c4, out_mma, n_tiles); }

extern "C" __global__ __launch_bounds__(32, 8) void exlr8_test_decode_tile_mcg_k3(
    const uint32_t* tile_u32, float* out_fp16, uint8_t* out_c4, uint8_t* out_mma, uint32_t n_tiles
) { exlr8_test_decode_tile_impl<3, CB_MCG>(tile_u32, out_fp16, out_c4, out_mma, n_tiles); }

// ============================================================================
// Section 0: EP8 Route Grouping -> TaskDesc[] (100% CUDA Graph Safe)
// ============================================================================

// 16-byte aligned task descriptor:
//   slot >= 0  -> W_vram[slot]
//   slot <= -2 -> W_stage[-slot - 2] (async prefill VRAM cold-stage buffer)
//   slot == -1 -> W_host[expert_id]  (pinned host DRAM zero-copy fallback)
struct Exlr8TaskDesc {
    uint32_t expert_id;
    uint32_t start;
    uint32_t count;
    int32_t  slot;
};

template <uint32_t BM>
__device__ __forceinline__ void exlr8_route_group_impl(
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ valid_tokens_ptr,
    const int32_t* __restrict__ expert_to_slot,
    const int32_t* __restrict__ active_slots_ptr,
    uint32_t* __restrict__ d_counts,
    int32_t* __restrict__ sorted_ridx,
    int32_t* __restrict__ route_to_pos,
    Exlr8TaskDesc* __restrict__ tasks,
    uint32_t* __restrict__ num_tasks,
    uint32_t* __restrict__ num_local_routes,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t E_local,
    uint32_t max_slots,
    uint32_t r_cap,
    uint32_t max_tasks,
    uint32_t* __restrict__ overflow_cnt
) {
    const uint32_t tid = threadIdx.x;
    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }
    uint32_t eff_slots = max_slots;
    if (active_slots_ptr != nullptr) {
        int32_t as = active_slots_ptr[0];
        if (as < 0) as = 0;
        if (static_cast<uint32_t>(as) < eff_slots) eff_slots = static_cast<uint32_t>(as);
    }
    const uint32_t R_max = max_tokens * top_k;
    const uint32_t R_valid = n_tok * top_k;

    if (E_local > 128u) {
        if (tid == 0u) {
            num_tasks[0] = 0u;
            if (num_local_routes != nullptr) num_local_routes[0] = 0u;
            if (overflow_cnt != nullptr) overflow_cnt[0] = R_valid;
        }
        for (uint32_t r = tid; r < R_max; r += 256u) route_to_pos[r] = -1;
        return;
    }

    __shared__ uint32_t s_cnt[128];
    __shared__ uint32_t s_off[128];
    __shared__ uint32_t s_cur[128];
    __shared__ uint32_t s_toff[128];
    __shared__ uint32_t s_warp_c[4];
    __shared__ uint32_t s_warp_t[4];

    if (tid < 128u) {
        s_cnt[tid] = 0u;
        s_off[tid] = 0u;
        s_cur[tid] = 0u;
        s_toff[tid] = 0u;
    }
    __syncthreads();

    for (uint32_t r = tid; r < R_max; r += 256u) {
        if (r < R_valid) {
            int32_t ge = topk_ids[r];
            int32_t le = (ge >= 0) ? ((global_to_local != nullptr) ? global_to_local[ge] : ge) : -1;
            if (le >= 0 && static_cast<uint32_t>(le) < E_local) {
                atomicAdd(&s_cnt[le], 1u);
            } else {
                route_to_pos[r] = -1;
            }
        } else {
            route_to_pos[r] = -1;
        }
    }
    __syncthreads();

    // Parallel 4-warp (128-expert) prefix sum for route & task offsets.
    // Fast path (no r_cap / max_tasks overflow): O(log 128) warp-shuffle scan with zero serial loop.
    // Rare overflow path: exact sequential clamping preserves E-01 overflow semantics bit-for-bit.
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    uint32_t c_val = 0u;
    uint32_t t_val = 0u;
    uint32_t c_inc = 0u;
    uint32_t t_inc = 0u;
    if (tid < 128u) {
        c_val = (tid < E_local) ? s_cnt[tid] : 0u;
        t_val = (c_val > 0u) ? ((c_val + BM - 1u) / BM) : 0u;
        c_inc = c_val;
        t_inc = t_val;
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const uint32_t cp = __shfl_up_sync(0xFFFFFFFFu, c_inc, d);
            const uint32_t tp = __shfl_up_sync(0xFFFFFFFFu, t_inc, d);
            if (lane >= static_cast<uint32_t>(d)) {
                c_inc += cp;
                t_inc += tp;
            }
        }
        if (lane == 31u) {
            s_warp_c[warp] = c_inc;
            s_warp_t[warp] = t_inc;
        }
    }
    __syncthreads();

    const uint32_t total_r = s_warp_c[0] + s_warp_c[1] + s_warp_c[2] + s_warp_c[3];
    const uint32_t total_t = s_warp_t[0] + s_warp_t[1] + s_warp_t[2] + s_warp_t[3];

    if (total_r <= r_cap && total_t <= max_tasks) {
        if (tid < E_local) {
            uint32_t w_off_c = 0u;
            uint32_t w_off_t = 0u;
            if (warp >= 1u) { w_off_c += s_warp_c[0]; w_off_t += s_warp_t[0]; }
            if (warp >= 2u) { w_off_c += s_warp_c[1]; w_off_t += s_warp_t[1]; }
            if (warp >= 3u) { w_off_c += s_warp_c[2]; w_off_t += s_warp_t[2]; }
            const uint32_t roff = w_off_c + (c_inc - c_val);
            const uint32_t toff = w_off_t + (t_inc - t_val);
            s_off[tid] = roff;
            s_cur[tid] = roff;
            s_toff[tid] = toff;
        }
        if (tid == 0u) {
            if (overflow_cnt != nullptr) overflow_cnt[0] = 0u;
            num_tasks[0] = total_t;
            if (num_local_routes != nullptr) num_local_routes[0] = total_r;
        }
    } else if (tid == 0u) {
        if (overflow_cnt != nullptr) overflow_cnt[0] = 0u;
        uint32_t roff = 0u;
        uint32_t toff = 0u;
        for (uint32_t e = 0u; e < E_local; ++e) {
            const uint32_t avail_r = (roff < r_cap) ? (r_cap - roff) : 0u;
            uint32_t c = (s_cnt[e] < avail_r) ? s_cnt[e] : avail_r;
            const uint32_t avail_t = (toff < max_tasks) ? (max_tasks - toff) : 0u;
            const uint32_t max_c_by_t = avail_t * BM;
            if (c > max_c_by_t) c = max_c_by_t;
            s_cnt[e] = c;
            s_off[e] = roff;
            s_cur[e] = roff;
            s_toff[e] = toff;
            roff += c;
            if (c > 0u) toff += (c + BM - 1u) / BM;
        }
        num_tasks[0] = toff;
        if (num_local_routes != nullptr) num_local_routes[0] = roff;
    }
    __syncthreads();

    for (uint32_t r = tid; r < R_valid; r += 256u) {
        int32_t ge = topk_ids[r];
        int32_t le = (ge >= 0) ? ((global_to_local != nullptr) ? global_to_local[ge] : ge) : -1;
        if (le >= 0 && static_cast<uint32_t>(le) < E_local) {
            uint32_t pos = atomicAdd(&s_cur[le], 1u);
            const uint32_t end_e = s_off[le] + s_cnt[le];
            if (pos < end_e && pos < r_cap) {
                sorted_ridx[pos] = static_cast<int32_t>(r);
                route_to_pos[r] = static_cast<int32_t>(pos);
            } else {
                route_to_pos[r] = -1;
                if (overflow_cnt != nullptr) atomicAdd(overflow_cnt, 1u);
            }
        }
    }
    __syncthreads();

    for (uint32_t e = tid; e < E_local; e += 256u) {
        const uint32_t c = s_cnt[e];
        if (d_counts != nullptr) d_counts[e] = c;
        if (c == 0u) continue;
        int32_t sl = (expert_to_slot != nullptr) ? expert_to_slot[e] : static_cast<int32_t>(e);
        if (sl >= static_cast<int32_t>(eff_slots)) sl = -1;
        const uint32_t base = s_off[e];
        const uint32_t tbase = s_toff[e];
        const uint32_t nchunks = (c + BM - 1u) / BM;
        for (uint32_t ch = 0u; ch < nchunks; ++ch) {
            const uint32_t off = ch * BM;
            const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
            Exlr8TaskDesc d;
            d.expert_id = e;
            d.start = base + off;
            d.count = cnt;
            d.slot = sl;
            tasks[tbase + ch] = d;
        }
    }
}

#define DEFINE_RG(NAME, BM_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
    const int32_t* topk_ids, const int32_t* g2l, const int32_t* vt, \
    int32_t* sorted_ridx, int32_t* route_to_pos, Exlr8TaskDesc* tasks, \
    uint32_t* num_tasks, uint32_t* num_local_routes, uint32_t max_tokens, uint32_t top_k, uint32_t E_local, \
    uint32_t r_cap, uint32_t max_tasks, uint32_t* overflow_cnt \
) { exlr8_route_group_impl<BM_VAL>(topk_ids, g2l, vt, nullptr, nullptr, nullptr, sorted_ridx, route_to_pos, tasks, num_tasks, num_local_routes, max_tokens, top_k, E_local, E_local, r_cap, max_tasks, overflow_cnt); }

DEFINE_RG(exlr8_route_group_bm16,  16u)
DEFINE_RG(exlr8_route_group_bm64,  64u)
DEFINE_RG(exlr8_route_group_bm128, 128u)
DEFINE_RG(exlr8_route_group_bm256, 256u)
DEFINE_RG(exlr8_route_group_bm320, 320u)
#undef DEFINE_RG

#define DEFINE_RG_ELASTIC(NAME, BM_VAL) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
    const int32_t* topk_ids, const int32_t* g2l, const int32_t* vt, \
    const int32_t* e2s, const int32_t* active_slots, uint32_t* d_counts, \
    int32_t* sorted_ridx, int32_t* route_to_pos, Exlr8TaskDesc* tasks, \
    uint32_t* num_tasks, uint32_t* num_local_routes, \
    uint32_t max_tokens, uint32_t top_k, uint32_t E_local, uint32_t max_slots, \
    uint32_t r_cap, uint32_t max_tasks, uint32_t* overflow_cnt \
) { exlr8_route_group_impl<BM_VAL>(topk_ids, g2l, vt, e2s, active_slots, d_counts, sorted_ridx, route_to_pos, tasks, num_tasks, num_local_routes, max_tokens, top_k, E_local, max_slots, r_cap, max_tasks, overflow_cnt); }

DEFINE_RG_ELASTIC(exlr8_route_group_elastic_bm16,  16u)
DEFINE_RG_ELASTIC(exlr8_route_group_elastic_bm64,  64u)
DEFINE_RG_ELASTIC(exlr8_route_group_elastic_bm128, 128u)
DEFINE_RG_ELASTIC(exlr8_route_group_elastic_bm256, 256u)
DEFINE_RG_ELASTIC(exlr8_route_group_elastic_bm320, 320u)
#undef DEFINE_RG_ELASTIC

// ============================================================================
// Section 1: Shared-Sign Per-Token Input Prep
//   - exlr8_up_prep_fp16: natural order, cap=256.0f (guarantees zero hfma2 overflow!)
//   - exlr8_up_prep_fp8 : P16 order, cap=quant_cap (64.0f for f16acc safety)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_up_prep_fp16(
    const uint16_t* __restrict__ X_bf16,
    const int8_t* __restrict__ signs_in,
    const int32_t* __restrict__ valid_tokens_ptr,
    uint16_t* __restrict__ X_rot_fp16,
    float* __restrict__ X_sc,
    uint32_t max_tokens,
    uint32_t H
) {
    const uint32_t tok = blockIdx.y;
    if (tok >= max_tokens) return;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (tok >= static_cast<uint32_t>(vt)) return;
    }
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bc = blockIdx.x * 8u + warp;
    if (bc >= n_bc) return;

    const uint32_t col = bc * 128u + lane * 4u;
    const uint2 xu2 = *reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(tok) * H + col);
    const uint32_t s4 = *reinterpret_cast<const uint32_t*>(signs_in + col);
    const float s0 = static_cast<float>(static_cast<int8_t>(s4 & 0xFFu));
    const float s1 = static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu));
    const float s2 = static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu));
    const float s3 = static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu));

    float4 v = make_float4(
        bf16_lo_to_f32(xu2.x) * s0,
        bf16_hi_to_f32(xu2.x) * s1,
        bf16_lo_to_f32(xu2.y) * s2,
        bf16_hi_to_f32(xu2.y) * s3);
    exlr8_fwht128_contig4(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    // Cap at 256.0f so nb==1 hfma2 (16 products/lane * 256 * 3.5 = 14,336 << 65,504) never overflows!
    const float sc = (amax > 256.0f) ? (amax * (1.0f / 256.0f)) : 1.0f;
    const float inv_sc = 1.0f / sc;
    v.x *= inv_sc; v.y *= inv_sc; v.z *= inv_sc; v.w *= inv_sc;

    *reinterpret_cast<uint2*>(X_rot_fp16 + static_cast<uint64_t>(tok) * H + col) = f32x4_to_h2x2_sat(v);
    if (lane == 0u) X_sc[static_cast<uint64_t>(tok) * n_bc + bc] = sc;
}

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_up_prep_fp8(
    const uint16_t* __restrict__ X_bf16,
    const int8_t* __restrict__ signs_in,
    const int32_t* __restrict__ valid_tokens_ptr,
    uint8_t* __restrict__ X_rot_e4m3,
    float* __restrict__ X_sc,
    uint32_t max_tokens,
    uint32_t H,
    float quant_cap
) {
    const uint32_t tok = blockIdx.y;
    if (tok >= max_tokens) return;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (tok >= static_cast<uint32_t>(vt)) return;
    }
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bc = blockIdx.x * 8u + warp;
    if (bc >= n_bc) return;

    const uint32_t col = bc * 128u + lane * 4u;
    const uint2 xu2 = *reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(tok) * H + col);
    const uint32_t s4 = *reinterpret_cast<const uint32_t*>(signs_in + col);
    const float s0 = static_cast<float>(static_cast<int8_t>(s4 & 0xFFu));
    const float s1 = static_cast<float>(static_cast<int8_t>((s4 >> 8) & 0xFFu));
    const float s2 = static_cast<float>(static_cast<int8_t>((s4 >> 16) & 0xFFu));
    const float s3 = static_cast<float>(static_cast<int8_t>((s4 >> 24) & 0xFFu));

    float4 v = make_float4(
        bf16_lo_to_f32(xu2.x) * s0,
        bf16_hi_to_f32(xu2.x) * s1,
        bf16_lo_to_f32(xu2.y) * s2,
        bf16_hi_to_f32(xu2.y) * s3);
    exlr8_fwht128_contig4(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float sc = (amax > 1e-30f) ? (amax / quant_cap) : 1.0f;
    const float inv_sc = 1.0f / sc;

    const uint32_t q4 = f32x4_to_e4m3x4(make_float4(v.x * inv_sc, v.y * inv_sc, v.z * inv_sc, v.w * inv_sc));
    const uint32_t p16 = exlr8_e4m3_to_p16(q4, lane);
    *reinterpret_cast<uint32_t*>(X_rot_e4m3 + static_cast<uint64_t>(tok) * H + col) = p16;
    if (lane == 0u) X_sc[static_cast<uint64_t>(tok) * n_bc + bc] = sc;
}

// Shared-FP16 suh_in per-token prep (Mia-AiLab EXL3: bit-identical F16 up_proj.suh [H] across all 256 experts).
// Always normalizes non-zero 128-blocks to amax=256.0f (FP16) or quant_cap (FP8) -> ZERO subnormal loss!
extern "C" __global__ __launch_bounds__(256, 4) void exlr8_up_prep_f16suh_fp16(
    const uint16_t* __restrict__ X_bf16,
    const __half* __restrict__ suh_in,
    const int32_t* __restrict__ valid_tokens_ptr,
    uint16_t* __restrict__ X_rot_fp16,
    float* __restrict__ X_sc,
    uint32_t max_tokens,
    uint32_t H
) {
    const uint32_t tok = blockIdx.y;
    if (tok >= max_tokens) return;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (tok >= static_cast<uint32_t>(vt)) return;
    }
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bc = blockIdx.x * 8u + warp;
    if (bc >= n_bc) return;

    const uint32_t col = bc * 128u + lane * 4u;
    const uint2 xu2 = *reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(tok) * H + col);
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_in + col));
    const float2 s01 = __half22float2(u32_to_h2(su2.x));
    const float2 s23 = __half22float2(u32_to_h2(su2.y));

    float4 v = make_float4(
        bf16_lo_to_f32(xu2.x) * s01.x,
        bf16_hi_to_f32(xu2.x) * s01.y,
        bf16_lo_to_f32(xu2.y) * s23.x,
        bf16_hi_to_f32(xu2.y) * s23.y);
    exlr8_fwht128_contig4(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float sc = (amax > 1e-30f) ? (amax * (1.0f / 256.0f)) : 1.0f;
    const float inv_sc = 1.0f / sc;
    v.x *= inv_sc; v.y *= inv_sc; v.z *= inv_sc; v.w *= inv_sc;

    *reinterpret_cast<uint2*>(X_rot_fp16 + static_cast<uint64_t>(tok) * H + col) = f32x4_to_h2x2_sat(v);
    if (lane == 0u) X_sc[static_cast<uint64_t>(tok) * n_bc + bc] = sc;
}

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_up_prep_f16suh_fp8(
    const uint16_t* __restrict__ X_bf16,
    const __half* __restrict__ suh_in,
    const int32_t* __restrict__ valid_tokens_ptr,
    uint8_t* __restrict__ X_rot_e4m3,
    float* __restrict__ X_sc,
    uint32_t max_tokens,
    uint32_t H,
    float quant_cap
) {
    const uint32_t tok = blockIdx.y;
    if (tok >= max_tokens) return;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (tok >= static_cast<uint32_t>(vt)) return;
    }
    const uint32_t n_bc = H >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t bc = blockIdx.x * 8u + warp;
    if (bc >= n_bc) return;

    const uint32_t col = bc * 128u + lane * 4u;
    const uint2 xu2 = *reinterpret_cast<const uint2*>(X_bf16 + static_cast<uint64_t>(tok) * H + col);
    const uint2 su2 = __ldg(reinterpret_cast<const uint2*>(suh_in + col));
    const float2 s01 = __half22float2(u32_to_h2(su2.x));
    const float2 s23 = __half22float2(u32_to_h2(su2.y));

    float4 v = make_float4(
        bf16_lo_to_f32(xu2.x) * s01.x,
        bf16_hi_to_f32(xu2.x) * s01.y,
        bf16_lo_to_f32(xu2.y) * s23.x,
        bf16_hi_to_f32(xu2.y) * s23.y);
    exlr8_fwht128_contig4(v, lane);

    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
    const float sc = (amax > 1e-30f) ? (amax / quant_cap) : 1.0f;
    const float inv_sc = 1.0f / sc;

    const uint32_t q4 = f32x4_to_e4m3x4(make_float4(v.x * inv_sc, v.y * inv_sc, v.z * inv_sc, v.w * inv_sc));
    const uint32_t p16 = exlr8_e4m3_to_p16(q4, lane);
    *reinterpret_cast<uint32_t*>(X_rot_e4m3 + static_cast<uint64_t>(tok) * H + col) = p16;
    if (lane == 0u) X_sc[static_cast<uint64_t>(tok) * n_bc + bc] = sc;
}

// 3-tier Elastic VMM v2 / All-VRAM expert weight pointer helper (computed once per CTA!)
__device__ __forceinline__ const uint32_t* exlr8_resolve_w_exp(
    const uint32_t* W_packed,
    const uint32_t* W_stage,
    const uint32_t* W_host,
    uint32_t eid,
    int32_t slot,
    uint64_t exp_words,
    uint64_t slab_words,
    uint64_t mat_offset_words
) {
    const uint64_t stride = (slab_words != 0ull) ? slab_words : exp_words;
    if (slot >= 0) {
        return W_packed + static_cast<uint64_t>(slot) * stride + mat_offset_words;
    }
    if (slot <= -2 && W_stage != nullptr) {
        return W_stage + static_cast<uint64_t>(-slot - 2) * stride + mat_offset_words;
    }
    if (W_host != nullptr) {
        return W_host + static_cast<uint64_t>(eid) * stride + mat_offset_words;
    }
    return W_packed + static_cast<uint64_t>(eid) * stride + mat_offset_words;
}

// ============================================================================
// Section 2A: Decode FP16 Path v2
//   - Double-buffered coalesced 16B cp.async sm_wraw[2] (0 shuffles for a, b!)
//   - nb==1: hfma2 inner k16=0..7 loop (eliminates 96 FP16->FP32 CVTs/bc!)
//   - nb>=2: m16n8k16 Tensor Core
// ============================================================================

template <int K, bool IS_DOWN, uint32_t BR_PER_CTA, bool USE_SK, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_dec_fp16_impl(
    const uint32_t* __restrict__ W_packed,
    const __half* __restrict__ up_su_block,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint16_t* __restrict__ A_rot_fp16,
    const float* __restrict__ A_sc,
    const int32_t* __restrict__ sorted_ridx,
    const Exlr8TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K_dim,
    uint32_t top_k,
    uint32_t ksplit,
    const uint32_t* __restrict__ W_stage,
    const uint32_t* __restrict__ W_host,
    uint64_t slab_words,
    uint64_t mat_offset_words
) {
    constexpr uint32_t TW = 8u * static_cast<uint32_t>(K);
    constexpr uint32_t BLK_WORDS = 64u * TW;

    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;

    const uint32_t n_br = N >> 7;
    const uint32_t n_bc = K_dim >> 7;
    const uint32_t split_id = USE_SK ? (blockIdx.x % ksplit) : 0u;
    const uint32_t br_grp   = USE_SK ? (blockIdx.x / ksplit) : blockIdx.x;
    const uint32_t br_base  = br_grp * BR_PER_CTA;
    if (br_base >= n_br) return;

    const Exlr8TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    uint32_t ia, ib, s2;
    exlr8_lane_geom<K>(lane, ia, ib, s2);

    const uint32_t bc_per_sk = USE_SK ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;
    const uint32_t bc_start  = USE_SK ? (split_id * bc_per_sk) : 0u;
    const uint32_t bc_end    = USE_SK ? ((bc_start + bc_per_sk < n_bc) ? (bc_start + bc_per_sk) : n_bc) : n_bc;

    __shared__ uint32_t sm_row_idx[16];
    __shared__ float    sm_asc[16];
    __shared__ __align__(16) uint32_t sm_wraw[2][BLK_WORDS];
    __shared__ __align__(16) uint8_t  sm_union[8192];
    uint16_t* sm_a   = reinterpret_cast<uint16_t*>(sm_union);
    float*    sm_out = reinterpret_cast<float*>(sm_union);

    if (tid < 16u) {
        if (tid < nb) {
            if constexpr (!IS_DOWN) {
                sm_row_idx[tid] = static_cast<uint32_t>(sorted_ridx[start + tid]) / top_k;
            } else {
                sm_row_idx[tid] = start + tid;
            }
        } else {
            sm_row_idx[tid] = 0u;
        }
    }
    __syncthreads();

    const uint64_t exp_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint32_t* W_exp = exlr8_resolve_w_exp(W_packed, W_stage, W_host, eid, task.slot, exp_words, slab_words, mat_offset_words);
    const __half* su_row = (!IS_DOWN && up_su_block != nullptr) ? (up_su_block + static_cast<uint64_t>(eid) * n_bc) : nullptr;
    const uint32_t sm_w0 = smem_u32addr(sm_wraw[0]);
    const uint32_t sm_w1 = smem_u32addr(sm_wraw[1]);

    if (nb == 1u) {
        const uint32_t row0 = sm_row_idx[0];
        const uint16_t* A_row = A_rot_fp16 + static_cast<uint64_t>(row0) * K_dim;
        const float* Asc_row  = A_sc + static_cast<uint64_t>(row0) * n_bc;

        float acc_lo[BR_PER_CTA];
        float acc_hi[BR_PER_CTA];
        #pragma unroll
        for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
            acc_lo[bi] = 0.0f;
            acc_hi[bi] = 0.0f;
        }

        if (bc_start < bc_end) {
            // Double-buffered across (bc, bi) steps!
            // Prime first weight block (bc_start, bi=0)
            const uint32_t br0 = br_base;
            const uint64_t blk0 = IS_DOWN
                ? (static_cast<uint64_t>(bc_start) * n_br + br0)
                : (static_cast<uint64_t>(br0) * n_bc + bc_start);
            exlr8_cp_async_wblk_256<K>(sm_w0, W_exp + blk0 * BLK_WORDS, tid);
            cp_async_commit();

            uint32_t buf = 0u;
            for (uint32_t bc = bc_start; bc < bc_end; ++bc) {
                if (tid < 64u) {
                    *reinterpret_cast<uint32_t*>(sm_a + tid * 2u) =
                        __ldg(reinterpret_cast<const uint32_t*>(A_row + bc * 128u + tid * 2u));
                }
                const float fsc = __ldg(&Asc_row[bc]) * ((!IS_DOWN && su_row != nullptr) ? __half2float(__ldg(&su_row[bc])) : 1.0f);

                #pragma unroll
                for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
                    const uint32_t br = br_base + bi;
                    const uint32_t next_bi = (bi + 1u < BR_PER_CTA) ? (bi + 1u) : 0u;
                    const uint32_t next_bc = (bi + 1u < BR_PER_CTA) ? bc : (bc + 1u);
                    const bool has_next = (next_bc < bc_end) && ((br_base + next_bi) < n_br);

                    if (has_next) {
                        const uint32_t nbr = br_base + next_bi;
                        const uint64_t nblk = IS_DOWN
                            ? (static_cast<uint64_t>(next_bc) * n_br + nbr)
                            : (static_cast<uint64_t>(nbr) * n_bc + next_bc);
                        exlr8_cp_async_wblk_256<K>(buf ? sm_w0 : sm_w1, W_exp + nblk * BLK_WORDS, tid);
                        cp_async_commit();
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();

                    if (br < n_br) {
                        const uint32_t* cur_w = sm_wraw[buf];
                        // True __hfma2 (fma.rn.f16x2) inner loop: amax=256.0f guarantees
                        // max |h| <= 16 * 256 * 3.95 = 16,176 << 65,504 (zero overflow!).
                        // Converts to FP32 ONCE after k16=0..7, eliminating 96 CVTs/bc!
                        __half2 h_lo = u32_to_h2(0u);
                        __half2 h_hi = u32_to_h2(0u);

                        #pragma unroll 1
                        for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
                            uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                            exlr8_decode_b_fp16_smem<K, CB>(cur_w + (k16 * 8u + warp) * TW, ia, ib, s2, b0_lo, b1_lo, b0_hi, b1_hi);
                            const __half2 x0 = u32_to_h2(*reinterpret_cast<const uint32_t*>(sm_a + k16 * 16u + 2u * t));
                            const __half2 x1 = u32_to_h2(*reinterpret_cast<const uint32_t*>(sm_a + k16 * 16u + 2u * t + 8u));
                            h_lo = __hfma2(u32_to_h2(b0_lo), x0, h_lo);
                            h_lo = __hfma2(u32_to_h2(b1_lo), x1, h_lo);
                            h_hi = __hfma2(u32_to_h2(b0_hi), x0, h_hi);
                            h_hi = __hfma2(u32_to_h2(b1_hi), x1, h_hi);
                        }
                        const float2 fl = __half22float2(h_lo);
                        const float2 fh = __half22float2(h_hi);
                        acc_lo[bi] = fmaf(fl.x + fl.y, fsc, acc_lo[bi]);
                        acc_hi[bi] = fmaf(fh.x + fh.y, fsc, acc_hi[bi]);
                    }
                    __syncthreads();
                    buf ^= 1u;
                }
            }
        }

        #pragma unroll
        for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
            const uint32_t br = br_base + bi;
            if (br >= n_br) continue;
            float vl = acc_lo[bi];
            float vh = acc_hi[bi];
            vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 1);
            vl += __shfl_xor_sync(0xFFFFFFFFu, vl, 2);
            vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 1);
            vh += __shfl_xor_sync(0xFFFFFFFFu, vh, 2);

            if (t == 0u) {
                sm_out[warp * 16u + g]      = vl;
                sm_out[warp * 16u + g + 8u] = vh;
            }
            __syncthreads();

            if constexpr (USE_SK) {
                if (warp == 0u) {
                    float* dst = reinterpret_cast<float*>(out_void)
                        + (static_cast<uint64_t>(start) * ksplit + split_id) * N + br * 128u;
                    *reinterpret_cast<float4*>(dst + lane * 4u) =
                        *reinterpret_cast<const float4*>(sm_out + lane * 4u);
                }
            } else {
                if (warp == 0u) {
                    const uint32_t r0 = br * 128u;
                    float4 v = *reinterpret_cast<const float4*>(sm_out + lane * 4u);
                    exlr8_fwht128_contig4(v, lane);
                    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
                    const float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
                    const float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
                    if constexpr (IS_DOWN) {
                        uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + static_cast<uint64_t>(start) * N + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                            make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                    } else {
                        const uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
                        const float2 dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                        const float2 dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
                        const float u0 = fmaxf(v.x * sv01.x, 0.0f);
                        const float u1 = fmaxf(v.y * sv01.y, 0.0f);
                        const float u2 = fmaxf(v.z * sv23.x, 0.0f);
                        const float u3 = fmaxf(v.w * sv23.y, 0.0f);
                        float4 z = make_float4(
                            bf16_round_f32(u0 * u0) * dsu01.x,
                            bf16_round_f32(u1 * u1) * dsu01.y,
                            bf16_round_f32(u2 * u2) * dsu23.x,
                            bf16_round_f32(u3 * u3) * dsu23.y);
                        exlr8_fwht128_contig4(z, lane);
                        float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                        #pragma unroll
                        for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                        const float sc = (amax > 1e-30f) ? (amax * (1.0f / 256.0f)) : 1.0f;
                        const float inv_sc = 1.0f / sc;
                        uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + static_cast<uint64_t>(start) * N + r0;
                        *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                            make_float4(z.x * inv_sc, z.y * inv_sc, z.z * inv_sc, z.w * inv_sc));
                        if (lane == 0u) out_sc[static_cast<uint64_t>(start) * n_br + br] = sc;
                    }
                }
            }
            __syncthreads();
        }
        return;
    }

    // nb >= 2 (up to 16 routes): double-buffered sm_wraw + m16n8k16
    float acc[BR_PER_CTA][8];
    #pragma unroll
    for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[bi][i] = 0.0f;
    }

    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t ld_r = tid >> 4;
    const uint32_t ld_c = tid & 15u;
    const uint32_t a_swz_off = ld_r * 256u + (ld_c ^ (ld_r & 7u)) * 16u;
    const uint32_t a_row = lane & 15u;

    if (bc_start < bc_end) {
        const uint64_t blk0 = IS_DOWN
            ? (static_cast<uint64_t>(bc_start) * n_br + br_base)
            : (static_cast<uint64_t>(br_base) * n_bc + bc_start);
        exlr8_cp_async_wblk_256<K>(sm_w0, W_exp + blk0 * BLK_WORDS, tid);
        cp_async_commit();

        uint32_t buf = 0u;
        for (uint32_t bc = bc_start; bc < bc_end; ++bc) {
            if (tid < 16u) {
                sm_asc[tid] = (tid < nb)
                    ? __ldg(&A_sc[static_cast<uint64_t>(sm_row_idx[tid]) * n_bc + bc])
                    : 1.0f;
            }
            {
                const uint32_t src_r = sm_row_idx[ld_r];
                cp_async_16_zfill(
                    sm_a_base + a_swz_off,
                    A_rot_fp16 + static_cast<uint64_t>(src_r) * K_dim + bc * 128u + ld_c * 8u,
                    ld_r < nb);
                cp_async_commit();
            }

            const float fsc = (!IS_DOWN && su_row != nullptr) ? __half2float(__ldg(&su_row[bc])) : 1.0f;

            #pragma unroll
            for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
                const uint32_t br = br_base + bi;
                const uint32_t next_bi = (bi + 1u < BR_PER_CTA) ? (bi + 1u) : 0u;
                const uint32_t next_bc = (bi + 1u < BR_PER_CTA) ? bc : (bc + 1u);
                const bool has_next = (next_bc < bc_end) && ((br_base + next_bi) < n_br);

                if (bi == 0u) {
                    cp_async_wait<0>();
                    __syncthreads();
                } else {
                    cp_async_wait<0>();
                    __syncthreads();
                }
                if (has_next) {
                    const uint32_t nbr = br_base + next_bi;
                    const uint64_t nblk = IS_DOWN
                        ? (static_cast<uint64_t>(next_bc) * n_br + nbr)
                        : (static_cast<uint64_t>(nbr) * n_bc + next_bc);
                    exlr8_cp_async_wblk_256<K>(buf ? sm_w0 : sm_w1, W_exp + nblk * BLK_WORDS, tid);
                    cp_async_commit();
                }

                if (br < n_br) {
                    const float s_lo = fsc * sm_asc[g];
                    const float s_hi = fsc * sm_asc[g + 8u];
                    const uint32_t* cur_w = sm_wraw[buf];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

                    #pragma unroll 1
                    for (uint32_t k16 = 0u; k16 < 8u; ++k16) {
                        uint32_t b0_lo, b1_lo, b0_hi, b1_hi;
                        exlr8_decode_b_fp16_smem<K, CB>(cur_w + (k16 * 8u + warp) * TW, ia, ib, s2, b0_lo, b1_lo, b0_hi, b1_hi);
                        const uint32_t a_chunk = (k16 * 2u + (lane >> 4)) ^ (a_row & 7u);
                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3, sm_a_base + a_row * 256u + a_chunk * 16u);
                        mma_m16n8k16_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo);
                        mma_m16n8k16_f16(d4, d5, d6, d7, a0, a1, a2, a3, b0_hi, b1_hi);
                    }
                    acc[bi][0] = fmaf(d0, s_lo, acc[bi][0]);
                    acc[bi][1] = fmaf(d1, s_lo, acc[bi][1]);
                    acc[bi][2] = fmaf(d2, s_hi, acc[bi][2]);
                    acc[bi][3] = fmaf(d3, s_hi, acc[bi][3]);
                    acc[bi][4] = fmaf(d4, s_lo, acc[bi][4]);
                    acc[bi][5] = fmaf(d5, s_lo, acc[bi][5]);
                    acc[bi][6] = fmaf(d6, s_hi, acc[bi][6]);
                    acc[bi][7] = fmaf(d7, s_hi, acc[bi][7]);
                }
                __syncthreads();
                buf ^= 1u;
            }
        }
    }

    #pragma unroll
    for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
        const uint32_t br = br_base + bi;
        if (br >= n_br) continue;

        const uint32_t c_lo = warp * 16u + (t << 1);
        const uint32_t c_hi = c_lo + 8u;
        if (g < nb) {
            float* p = sm_out + g * 128u;
            p[c_lo + 0u] = acc[bi][0]; p[c_lo + 1u] = acc[bi][1];
            p[c_hi + 0u] = acc[bi][4]; p[c_hi + 1u] = acc[bi][5];
        }
        if (g + 8u < nb) {
            float* p = sm_out + (g + 8u) * 128u;
            p[c_lo + 0u] = acc[bi][2]; p[c_lo + 1u] = acc[bi][3];
            p[c_hi + 0u] = acc[bi][6]; p[c_hi + 1u] = acc[bi][7];
        }
        __syncthreads();

        const uint32_t r0 = br * 128u;
        if constexpr (USE_SK) {
            for (uint32_t r = warp; r < nb; r += 8u) {
                float* dst = reinterpret_cast<float*>(out_void)
                    + (static_cast<uint64_t>(start + r) * ksplit + split_id) * N + r0;
                *reinterpret_cast<float4*>(dst + lane * 4u) =
                    *reinterpret_cast<const float4*>(sm_out + r * 128u + lane * 4u);
            }
        } else {
            const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
            const float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
            const float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
            float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
            if constexpr (!IS_DOWN) {
                const uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
                dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
            }
            for (uint32_t r = warp; r < nb; r += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_out + r * 128u + 4u * lane);
                exlr8_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + r);
                if constexpr (IS_DOWN) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                        make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                } else {
                    const float u0 = fmaxf(v.x * sv01.x, 0.0f);
                    const float u1 = fmaxf(v.y * sv01.y, 0.0f);
                    const float u2 = fmaxf(v.z * sv23.x, 0.0f);
                    const float u3 = fmaxf(v.w * sv23.y, 0.0f);
                    float4 z = make_float4(
                        bf16_round_f32(u0 * u0) * dsu01.x,
                        bf16_round_f32(u1 * u1) * dsu01.y,
                        bf16_round_f32(u2 * u2) * dsu23.x,
                        bf16_round_f32(u3 * u3) * dsu23.y);
                    exlr8_fwht128_contig4(z, lane);
                    float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                    #pragma unroll
                    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                    const float sc = (amax > 1e-30f) ? (amax * (1.0f / 256.0f)) : 1.0f;
                    const float inv_sc = 1.0f / sc;
                    uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                        make_float4(z.x * inv_sc, z.y * inv_sc, z.z * inv_sc, z.w * inv_sc));
                    if (lane == 0u) out_sc[pos * n_br + br] = sc;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Section 2B: Decode FP8 P16 Zero-SHFL Path v2
//   - Double-buffered coalesced 16B cp.async sm_wraw[2]
//   - ZERO SHFL + ZERO PRMT in inner weight decode loop (P16 A matches mul1 directly!)
//   - mma.m16n8k32.f32.e4m3.e4m3.f32
// ============================================================================

template <int K, bool IS_DOWN, uint32_t BR_PER_CTA, bool USE_SK, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_dec_fp8_impl(
    const uint32_t* __restrict__ W_packed,
    const __half* __restrict__ up_su_block,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint8_t* __restrict__ A_rot_e4m3,
    const float* __restrict__ A_sc,
    const int32_t* __restrict__ sorted_ridx,
    const Exlr8TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K_dim,
    uint32_t top_k,
    uint32_t ksplit,
    float quant_cap,
    const uint32_t* __restrict__ W_stage,
    const uint32_t* __restrict__ W_host,
    uint64_t slab_words,
    uint64_t mat_offset_words
) {
    constexpr uint32_t TW = 8u * static_cast<uint32_t>(K);
    constexpr uint32_t BLK_WORDS = 64u * TW;

    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;

    const uint32_t n_br = N >> 7;
    const uint32_t n_bc = K_dim >> 7;
    const uint32_t split_id = USE_SK ? (blockIdx.x % ksplit) : 0u;
    const uint32_t br_grp   = USE_SK ? (blockIdx.x / ksplit) : blockIdx.x;
    const uint32_t br_base  = br_grp * BR_PER_CTA;
    if (br_base >= n_br) return;

    const Exlr8TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    uint32_t ia, ib, s2;
    exlr8_lane_geom<K>(lane, ia, ib, s2);

    const uint32_t bc_per_sk = USE_SK ? ((n_bc + ksplit - 1u) / ksplit) : n_bc;
    const uint32_t bc_start  = USE_SK ? (split_id * bc_per_sk) : 0u;
    const uint32_t bc_end    = USE_SK ? ((bc_start + bc_per_sk < n_bc) ? (bc_start + bc_per_sk) : n_bc) : n_bc;

    __shared__ uint32_t sm_row_idx[16];
    __shared__ float    sm_asc[16];
    __shared__ __align__(16) uint32_t sm_wraw[2][BLK_WORDS];
    __shared__ __align__(16) uint8_t  sm_union[8192];
    uint8_t* sm_a   = sm_union;
    float*   sm_out = reinterpret_cast<float*>(sm_union);

    if (tid < 16u) {
        if (tid < nb) {
            if constexpr (!IS_DOWN) {
                sm_row_idx[tid] = static_cast<uint32_t>(sorted_ridx[start + tid]) / top_k;
            } else {
                sm_row_idx[tid] = start + tid;
            }
        } else {
            sm_row_idx[tid] = 0u;
        }
    }
    __syncthreads();

    const uint64_t exp_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
    const uint32_t* W_exp = exlr8_resolve_w_exp(W_packed, W_stage, W_host, eid, task.slot, exp_words, slab_words, mat_offset_words);
    const __half* su_row = (!IS_DOWN && up_su_block != nullptr) ? (up_su_block + static_cast<uint64_t>(eid) * n_bc) : nullptr;
    const uint32_t sm_w0 = smem_u32addr(sm_wraw[0]);
    const uint32_t sm_w1 = smem_u32addr(sm_wraw[1]);

    float acc[BR_PER_CTA][8];
    #pragma unroll
    for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
        #pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) acc[bi][i] = 0.0f;
    }

    const uint32_t sm_a_base = smem_u32addr(sm_a);
    const uint32_t ld_r = tid >> 3;
    const uint32_t ld_c = tid & 7u;
    const uint32_t a_swz_off = ld_r * 128u + (ld_c ^ (ld_r & 7u)) * 16u;
    const uint32_t a_row = lane & 15u;

    if (bc_start < bc_end) {
        // Prime first weight block
        const uint64_t blk0 = IS_DOWN
            ? (static_cast<uint64_t>(bc_start) * n_br + br_base)
            : (static_cast<uint64_t>(br_base) * n_bc + bc_start);
        exlr8_cp_async_wblk_256<K>(sm_w0, W_exp + blk0 * BLK_WORDS, tid);
        cp_async_commit();

        uint32_t buf = 0u;
        for (uint32_t bc = bc_start; bc < bc_end; ++bc) {
            if (tid < 16u) {
                sm_asc[tid] = (tid < nb)
                    ? __ldg(&A_sc[static_cast<uint64_t>(sm_row_idx[tid]) * n_bc + bc])
                    : 1.0f;
            }
            if (tid < 128u) {
                const uint32_t src_r = sm_row_idx[ld_r];
                cp_async_16_zfill(
                    sm_a_base + a_swz_off,
                    A_rot_e4m3 + static_cast<uint64_t>(src_r) * K_dim + bc * 128u + ld_c * 16u,
                    ld_r < nb);
            }
            cp_async_commit();

            const float fsc = (!IS_DOWN && su_row != nullptr) ? __half2float(__ldg(&su_row[bc])) : 1.0f;

            #pragma unroll
            for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
                const uint32_t br = br_base + bi;
                const uint32_t next_bi = (bi + 1u < BR_PER_CTA) ? (bi + 1u) : 0u;
                const uint32_t next_bc = (bi + 1u < BR_PER_CTA) ? bc : (bc + 1u);
                const bool has_next = (next_bc < bc_end) && ((br_base + next_bi) < n_br);

                cp_async_wait<0>();
                __syncthreads();

                if (has_next) {
                    const uint32_t nbr = br_base + next_bi;
                    const uint64_t nblk = IS_DOWN
                        ? (static_cast<uint64_t>(next_bc) * n_br + nbr)
                        : (static_cast<uint64_t>(nbr) * n_bc + next_bc);
                    exlr8_cp_async_wblk_256<K>(buf ? sm_w0 : sm_w1, W_exp + nblk * BLK_WORDS, tid);
                    cp_async_commit();
                }

                if (br < n_br) {
                    const float s_lo = fsc * sm_asc[g];
                    const float s_hi = fsc * sm_asc[g + 8u];
                    const uint32_t* cur_w = sm_wraw[buf];
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

                    #pragma unroll 1
                    for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                        // ZERO SHFL, ZERO PRMT: P16 mul1 output feeds m16n8k32 directly!
                        uint32_t b0_lo, b0_hi, b1_lo, b1_hi;
                        exlr8_decode_b_e4m3_p16_smem<K, CB>(cur_w + ((k32 * 2u + 0u) * 8u + warp) * TW, ia, ib, s2, b0_lo, b0_hi);
                        exlr8_decode_b_e4m3_p16_smem<K, CB>(cur_w + ((k32 * 2u + 1u) * 8u + warp) * TW, ia, ib, s2, b1_lo, b1_hi);

                        uint32_t a0, a1, a2, a3;
                        ldmatrix_x4(a0, a1, a2, a3,
                            sm_a_base + a_row * 128u + ((k32 * 2u + (lane >> 4)) ^ (a_row & 7u)) * 16u);

                        mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0_lo, b1_lo);
                        mma_m16n8k32_e4m3_f32(d4, d5, d6, d7, a0, a1, a2, a3, b0_hi, b1_hi);
                    }
                    acc[bi][0] = fmaf(d0, s_lo, acc[bi][0]);
                    acc[bi][1] = fmaf(d1, s_lo, acc[bi][1]);
                    acc[bi][2] = fmaf(d2, s_hi, acc[bi][2]);
                    acc[bi][3] = fmaf(d3, s_hi, acc[bi][3]);
                    acc[bi][4] = fmaf(d4, s_lo, acc[bi][4]);
                    acc[bi][5] = fmaf(d5, s_lo, acc[bi][5]);
                    acc[bi][6] = fmaf(d6, s_hi, acc[bi][6]);
                    acc[bi][7] = fmaf(d7, s_hi, acc[bi][7]);
                }
                __syncthreads();
                buf ^= 1u;
            }
        }
    }

    #pragma unroll
    for (uint32_t bi = 0u; bi < BR_PER_CTA; ++bi) {
        const uint32_t br = br_base + bi;
        if (br >= n_br) continue;

        const uint32_t c_lo = warp * 16u + (t << 1);
        const uint32_t c_hi = c_lo + 8u;
        if (g < nb) {
            float* p = sm_out + g * 128u;
            p[c_lo + 0u] = acc[bi][0]; p[c_lo + 1u] = acc[bi][1];
            p[c_hi + 0u] = acc[bi][4]; p[c_hi + 1u] = acc[bi][5];
        }
        if (g + 8u < nb) {
            float* p = sm_out + (g + 8u) * 128u;
            p[c_lo + 0u] = acc[bi][2]; p[c_lo + 1u] = acc[bi][3];
            p[c_hi + 0u] = acc[bi][6]; p[c_hi + 1u] = acc[bi][7];
        }
        __syncthreads();

        const uint32_t r0 = br * 128u;
        if constexpr (USE_SK) {
            for (uint32_t r = warp; r < nb; r += 8u) {
                float* dst = reinterpret_cast<float*>(out_void)
                    + (static_cast<uint64_t>(start + r) * ksplit + split_id) * N + r0;
                *reinterpret_cast<float4*>(dst + lane * 4u) =
                    *reinterpret_cast<const float4*>(sm_out + r * 128u + lane * 4u);
            }
        } else {
            const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
            const float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
            const float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
            float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
            if constexpr (!IS_DOWN) {
                const uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
                dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
                dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
            }
            for (uint32_t r = warp; r < nb; r += 8u) {
                float4 v = *reinterpret_cast<const float4*>(sm_out + r * 128u + 4u * lane);
                exlr8_fwht128_contig4(v, lane);
                const uint64_t pos = static_cast<uint64_t>(start + r);
                if constexpr (IS_DOWN) {
                    uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                        make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
                } else {
                    const float u0 = fmaxf(v.x * sv01.x, 0.0f);
                    const float u1 = fmaxf(v.y * sv01.y, 0.0f);
                    const float u2 = fmaxf(v.z * sv23.x, 0.0f);
                    const float u3 = fmaxf(v.w * sv23.y, 0.0f);
                    float4 z = make_float4(
                        bf16_round_f32(u0 * u0) * dsu01.x,
                        bf16_round_f32(u1 * u1) * dsu01.y,
                        bf16_round_f32(u2 * u2) * dsu23.x,
                        bf16_round_f32(u3 * u3) * dsu23.y);
                    exlr8_fwht128_contig4(z, lane);
                    float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                    #pragma unroll
                    for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                    const float sc = (amax > 1e-30f) ? (amax / quant_cap) : 1.0f;
                    const float inv_sc = 1.0f / sc;
                    const uint32_t q4 = f32x4_to_e4m3x4(
                        make_float4(z.x * inv_sc, z.y * inv_sc, z.z * inv_sc, z.w * inv_sc));
                    uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                    *reinterpret_cast<uint32_t*>(dst + 4u * lane) = exlr8_e4m3_to_p16(q4, lane);
                    if (lane == 0u) out_sc[pos * n_br + br] = sc;
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// Section 2C: Split-K Reduction + FWHT128 + Epilogue Kernels
// ============================================================================

template <bool IS_DOWN, bool OUT_FP8>
__device__ __forceinline__ void exlr8_sk_epilogue_impl(
    const float* __restrict__ sk_buf,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const Exlr8TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t ksplit,
    float quant_cap
) {
    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t n_br = N >> 7;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t br = blockIdx.x * 8u + warp;
    if (br >= n_br) return;

    const Exlr8TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;
    const uint32_t r0 = br * 128u;

    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    const float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    const float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        const uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    for (uint32_t r = 0u; r < nb; ++r) {
        const uint64_t pos = static_cast<uint64_t>(start + r);
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll 1
        for (uint32_t s = 0u; s < ksplit; ++s) {
            const float* src = sk_buf + (pos * ksplit + s) * N + r0 + 4u * lane;
            const float4 p = *reinterpret_cast<const float4*>(src);
            v.x += p.x; v.y += p.y; v.z += p.z; v.w += p.w;
        }
        exlr8_fwht128_contig4(v, lane);
        if constexpr (IS_DOWN) {
            uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
            *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
        } else {
            const float u0 = fmaxf(v.x * sv01.x, 0.0f);
            const float u1 = fmaxf(v.y * sv01.y, 0.0f);
            const float u2 = fmaxf(v.z * sv23.x, 0.0f);
            const float u3 = fmaxf(v.w * sv23.y, 0.0f);
            float4 z = make_float4(
                bf16_round_f32(u0 * u0) * dsu01.x,
                bf16_round_f32(u1 * u1) * dsu01.y,
                bf16_round_f32(u2 * u2) * dsu23.x,
                bf16_round_f32(u3 * u3) * dsu23.y);
            exlr8_fwht128_contig4(z, lane);
            float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
            if constexpr (OUT_FP8) {
                const float sc = (amax > 1e-30f) ? (amax / quant_cap) : 1.0f;
                const float inv_sc = 1.0f / sc;
                const uint32_t q4 = f32x4_to_e4m3x4(
                    make_float4(z.x * inv_sc, z.y * inv_sc, z.z * inv_sc, z.w * inv_sc));
                uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint32_t*>(dst + 4u * lane) = exlr8_e4m3_to_p16(q4, lane);
                if (lane == 0u) out_sc[pos * n_br + br] = sc;
            } else {
                const float sc = (amax > 1e-30f) ? (amax * (1.0f / 256.0f)) : 1.0f;
                const float inv_sc = 1.0f / sc;
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_h2x2_sat(
                    make_float4(z.x * inv_sc, z.y * inv_sc, z.z * inv_sc, z.w * inv_sc));
                if (lane == 0u) out_sc[pos * n_br + br] = sc;
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_sk_epilogue_up_fp16(
    const float* sk_buf, const __half* sv_up, const __half* su_dn,
    const Exlr8TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* act_rot_fp16, float* act_sc, uint32_t N, uint32_t ksplit
) { exlr8_sk_epilogue_impl<false, false>(sk_buf, sv_up, su_dn, tasks, num_tasks, act_rot_fp16, act_sc, N, ksplit, 256.0f); }

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_sk_epilogue_up_fp8(
    const float* sk_buf, const __half* sv_up, const __half* su_dn,
    const Exlr8TaskDesc* tasks, const uint32_t* num_tasks,
    uint8_t* act_rot_e4m3, float* act_sc, uint32_t N, uint32_t ksplit, float quant_cap
) { exlr8_sk_epilogue_impl<false, true>(sk_buf, sv_up, su_dn, tasks, num_tasks, act_rot_e4m3, act_sc, N, ksplit, quant_cap); }

extern "C" __global__ __launch_bounds__(256, 4) void exlr8_sk_epilogue_down(
    const float* sk_buf, const __half* sv_dn,
    const Exlr8TaskDesc* tasks, const uint32_t* num_tasks,
    uint16_t* down_out_bf16, uint32_t N, uint32_t ksplit
) { exlr8_sk_epilogue_impl<true, false>(sk_buf, sv_dn, nullptr, tasks, num_tasks, down_out_bf16, nullptr, N, ksplit, 1.0f); }

#define DEFINE_DEC_FP16(NAME, K_VAL, IS_DN, BR_VAL, SK_VAL, CB_VAL, LB_OCC) \
extern "C" __global__ __launch_bounds__(256, LB_OCC) void NAME( \
    const uint32_t* W, const __half* su_blk, const __half* sv_w, const __half* su_nxt, \
    const uint16_t* A_rot, const float* A_sc, const int32_t* sr, \
    const Exlr8TaskDesc* tasks, const uint32_t* n_tasks, \
    void* out_v, float* out_sc, uint32_t N, uint32_t K_dim, uint32_t top_k, uint32_t ksplit, \
    const uint32_t* W_stage, const uint32_t* W_host, uint64_t slab_words, uint64_t mat_offset_words \
) { exlr8_dec_fp16_impl<K_VAL, IS_DN, BR_VAL, SK_VAL, CB_VAL>(W, su_blk, sv_w, su_nxt, A_rot, A_sc, sr, tasks, n_tasks, out_v, out_sc, N, K_dim, top_k, ksplit, W_stage, W_host, slab_words, mat_offset_words); }

DEFINE_DEC_FP16(exlr8_dec_up_k2_fp16_br1,         2, false, 1u, false, CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_up_k2_fp16_br1_sk,      2, false, 1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_up_k2_fp16_br2,         2, false, 2u, false, CB_MUL1, 2)
DEFINE_DEC_FP16(exlr8_dec_down_k2_fp16_br1,       2, true,  1u, false, CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_down_k2_fp16_br1_sk,    2, true,  1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_down_k2_fp16_br2,       2, true,  2u, false, CB_MUL1, 2)

DEFINE_DEC_FP16(exlr8_dec_up_k3_fp16_br1,         3, false, 1u, false, CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_up_k3_fp16_br1_sk,      3, false, 1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_up_k3_fp16_br2,         3, false, 2u, false, CB_MUL1, 2)
DEFINE_DEC_FP16(exlr8_dec_down_k3_fp16_br1,       3, true,  1u, false, CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_down_k3_fp16_br1_sk,    3, true,  1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP16(exlr8_dec_down_k3_fp16_br2,       3, true,  2u, false, CB_MUL1, 2)

DEFINE_DEC_FP16(exlr8_dec_up_mcg_k2_fp16_br1,     2, false, 1u, false, CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_up_mcg_k2_fp16_br1_sk,  2, false, 1u, true,  CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_up_mcg_k2_fp16_br2,     2, false, 2u, false, CB_MCG,  2)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k2_fp16_br1,   2, true,  1u, false, CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k2_fp16_br1_sk,2, true,  1u, true,  CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k2_fp16_br2,   2, true,  2u, false, CB_MCG,  2)

DEFINE_DEC_FP16(exlr8_dec_up_mcg_k3_fp16_br1,     3, false, 1u, false, CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_up_mcg_k3_fp16_br1_sk,  3, false, 1u, true,  CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_up_mcg_k3_fp16_br2,     3, false, 2u, false, CB_MCG,  2)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k3_fp16_br1,   3, true,  1u, false, CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k3_fp16_br1_sk,3, true,  1u, true,  CB_MCG,  4)
DEFINE_DEC_FP16(exlr8_dec_down_mcg_k3_fp16_br2,   3, true,  2u, false, CB_MCG,  2)
#undef DEFINE_DEC_FP16

#define DEFINE_DEC_FP8(NAME, K_VAL, IS_DN, BR_VAL, SK_VAL, CB_VAL, LB_OCC) \
extern "C" __global__ __launch_bounds__(256, LB_OCC) void NAME( \
    const uint32_t* W, const __half* su_blk, const __half* sv_w, const __half* su_nxt, \
    const uint8_t* A_rot, const float* A_sc, const int32_t* sr, \
    const Exlr8TaskDesc* tasks, const uint32_t* n_tasks, \
    void* out_v, float* out_sc, uint32_t N, uint32_t K_dim, uint32_t top_k, uint32_t ksplit, float qcap, \
    const uint32_t* W_stage, const uint32_t* W_host, uint64_t slab_words, uint64_t mat_offset_words \
) { exlr8_dec_fp8_impl<K_VAL, IS_DN, BR_VAL, SK_VAL, CB_VAL>(W, su_blk, sv_w, su_nxt, A_rot, A_sc, sr, tasks, n_tasks, out_v, out_sc, N, K_dim, top_k, ksplit, qcap, W_stage, W_host, slab_words, mat_offset_words); }

DEFINE_DEC_FP8(exlr8_dec_up_k2_fp8_br1,          2, false, 1u, false, CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_up_k2_fp8_br1_sk,       2, false, 1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_up_k2_fp8_br2,          2, false, 2u, false, CB_MUL1, 2)
DEFINE_DEC_FP8(exlr8_dec_down_k2_fp8_br1,        2, true,  1u, false, CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_down_k2_fp8_br1_sk,     2, true,  1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_down_k2_fp8_br2,        2, true,  2u, false, CB_MUL1, 2)

DEFINE_DEC_FP8(exlr8_dec_up_k3_fp8_br1,          3, false, 1u, false, CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_up_k3_fp8_br1_sk,       3, false, 1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_up_k3_fp8_br2,          3, false, 2u, false, CB_MUL1, 2)
DEFINE_DEC_FP8(exlr8_dec_down_k3_fp8_br1,        3, true,  1u, false, CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_down_k3_fp8_br1_sk,     3, true,  1u, true,  CB_MUL1, 4)
DEFINE_DEC_FP8(exlr8_dec_down_k3_fp8_br2,        3, true,  2u, false, CB_MUL1, 2)

DEFINE_DEC_FP8(exlr8_dec_up_mcg_k2_fp8_br1,      2, false, 1u, false, CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_up_mcg_k2_fp8_br1_sk,   2, false, 1u, true,  CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_up_mcg_k2_fp8_br2,      2, false, 2u, false, CB_MCG,  2)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k2_fp8_br1,    2, true,  1u, false, CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k2_fp8_br1_sk, 2, true,  1u, true,  CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k2_fp8_br2,    2, true,  2u, false, CB_MCG,  2)

DEFINE_DEC_FP8(exlr8_dec_up_mcg_k3_fp8_br1,      3, false, 1u, false, CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_up_mcg_k3_fp8_br1_sk,   3, false, 1u, true,  CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_up_mcg_k3_fp8_br2,      3, false, 2u, false, CB_MCG,  2)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k3_fp8_br1,    3, true,  1u, false, CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k3_fp8_br1_sk, 3, true,  1u, true,  CB_MCG,  4)
DEFINE_DEC_FP8(exlr8_dec_down_mcg_k3_fp8_br2,    3, true,  2u, false, CB_MCG,  2)
#undef DEFINE_DEC_FP8

// ============================================================================
// Section 3: EP8 Local Finalize (Exact Full-H RMSNorm + BF16 Round + Routing)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void exlr8_ep8_local_finalize_bf16(
    const uint16_t* __restrict__ local_down_out,
    const float* __restrict__ expert_out_norm,
    const float* __restrict__ topk_weights,
    const int32_t* __restrict__ topk_ids,
    const int32_t* __restrict__ global_to_local,
    const int32_t* __restrict__ route_to_pos,
    const int32_t* __restrict__ valid_tokens_ptr,
    const uint16_t* __restrict__ shared_partial,
    uint16_t* __restrict__ out_bf16,
    uint32_t max_tokens,
    uint32_t top_k,
    uint32_t H,
    float eps,
    float extra_scale,
    const uint32_t* __restrict__ overflow_cnt
) {
    const uint32_t tok = blockIdx.x;
    if (tok >= max_tokens) return;
    uint32_t n_tok = max_tokens;
    if (valid_tokens_ptr != nullptr) {
        int32_t vt = valid_tokens_ptr[0];
        if (vt < 0) vt = 0;
        if (static_cast<uint32_t>(vt) < n_tok) n_tok = static_cast<uint32_t>(vt);
    }

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ float s_warp_sq[8];

    const uint32_t n_bi = H >> 10;
    float4 acc[8];
    #pragma unroll
    for (uint32_t bi = 0u; bi < 8u; ++bi) acc[bi] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (tok < n_tok) {
        float renorm = 1.0f;
        if (overflow_cnt != nullptr && __ldg(overflow_cnt) != 0u) {
            float w_all = 0.0f;
            float w_kept = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                const uint32_t ridx = tok * top_k + k;
                const int32_t ge = topk_ids[ridx];
                if (ge < 0) continue;
                const int32_t eid_s = (global_to_local != nullptr) ? global_to_local[ge] : ge;
                if (eid_s < 0) continue;
                const float wk = topk_weights[ridx];
                w_all += wk;
                if (route_to_pos[ridx] >= 0) w_kept += wk;
            }
            if (w_kept > 1e-30f && w_kept < w_all) renorm = w_all / w_kept;
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t ridx = tok * top_k + k;
            const int32_t pos = route_to_pos[ridx];
            if (pos < 0) continue;

            const int32_t ge = topk_ids[ridx];
            if (ge < 0) continue;
            const int32_t eid_s = (global_to_local != nullptr) ? global_to_local[ge] : ge;
            if (eid_s < 0) continue;
            const uint32_t eid = static_cast<uint32_t>(eid_s);
            const float w = topk_weights[ridx] * extra_scale * renorm;

            const uint16_t* src_row = local_down_out + static_cast<uint64_t>(pos) * H;
            const float* norm_row = expert_out_norm + static_cast<uint64_t>(eid) * H;

            float4 x_reg[8];
            float local_sq = 0.0f;
            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    uint2 xu2 = *reinterpret_cast<const uint2*>(src_row + col);
                    float4 x = make_float4(
                        bf16_lo_to_f32(xu2.x), bf16_hi_to_f32(xu2.x),
                        bf16_lo_to_f32(xu2.y), bf16_hi_to_f32(xu2.y));
                    x_reg[bi] = x;
                    local_sq = fmaf(x.x, x.x, fmaf(x.y, x.y, fmaf(x.z, x.z, fmaf(x.w, x.w, local_sq))));
                }
            }
            #pragma unroll
            for (int d = 16; d >= 1; d >>= 1) local_sq += __shfl_xor_sync(0xFFFFFFFFu, local_sq, d);
            if (lane == 0u) s_warp_sq[warp] = local_sq;
            __syncthreads();
            float total_sq = (lane < 8u) ? s_warp_sq[lane] : 0.0f;
            #pragma unroll
            for (int d = 4; d >= 1; d >>= 1) total_sq += __shfl_xor_sync(0xFFFFFFFFu, total_sq, d);
            total_sq = __shfl_sync(0xFFFFFFFFu, total_sq, 0);
            const float rstd = rsqrtf(total_sq * (1.0f / static_cast<float>(H)) + eps);

            #pragma unroll
            for (uint32_t bi = 0u; bi < 8u; ++bi) {
                if (bi < n_bi) {
                    const uint32_t col = (bi * 256u + tid) * 4u;
                    float4 sc = __ldg(reinterpret_cast<const float4*>(norm_row + col));
                    float4 x = x_reg[bi];
                    acc[bi].x = fmaf(bf16_round_f32(x.x * rstd * sc.x), w, acc[bi].x);
                    acc[bi].y = fmaf(bf16_round_f32(x.y * rstd * sc.y), w, acc[bi].y);
                    acc[bi].z = fmaf(bf16_round_f32(x.z * rstd * sc.z), w, acc[bi].z);
                    acc[bi].w = fmaf(bf16_round_f32(x.w * rstd * sc.w), w, acc[bi].w);
                }
            }
            __syncthreads();
        }
    }

    uint16_t* dst_row = out_bf16 + static_cast<uint64_t>(tok) * H;
    if (shared_partial != nullptr && tok < n_tok) {
        const uint16_t* sp_row = shared_partial + static_cast<uint64_t>(tok) * H;
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            if (bi < n_bi) {
                const uint32_t col = (bi * 256u + tid) * 4u;
                uint2 su2 = *reinterpret_cast<const uint2*>(sp_row + col);
                acc[bi].x += bf16_lo_to_f32(su2.x);
                acc[bi].y += bf16_hi_to_f32(su2.x);
                acc[bi].z += bf16_lo_to_f32(su2.y);
                acc[bi].w += bf16_hi_to_f32(su2.y);
                *reinterpret_cast<uint2*>(dst_row + col) = f32x4_to_bf16x4(acc[bi]);
            }
        }
    } else {
        #pragma unroll
        for (uint32_t bi = 0u; bi < 8u; ++bi) {
            if (bi < n_bi) {
                const uint32_t col = (bi * 256u + tid) * 4u;
                *reinterpret_cast<uint2*>(dst_row + col) = f32x4_to_bf16x4(acc[bi]);
            }
        }
    }
}

// ============================================================================
// Section 4: High-Throughput SM89 FP8 P16 Prefill Kernels v2 (BM=64..320)
//   - ZERO SHFL / ZERO PRMT in 64-tile mul1 decode loop (P16 directly to sm_b!)
//   - 2-way sm_b LDSM sharing (RUN_2MI_F16ACC) on BM=128, 256, 320!
//   - 4-way sm_b LDSM sharing (RUN_4MI_F16ACC) on BM=256 F16Acc when has_h1!
// ============================================================================

template <int K, uint32_t BM, bool IS_DOWN, bool F16_ACC, int CB = CB_MUL1>
__device__ __forceinline__ void exlr8_prefill_impl(
    const uint32_t* __restrict__ W_packed,
    const __half* __restrict__ up_su_block,
    const __half* __restrict__ sv_w,
    const __half* __restrict__ su_next,
    const uint8_t* __restrict__ A_rot_e4m3,
    const float* __restrict__ A_sc,
    const int32_t* __restrict__ sorted_ridx,
    const Exlr8TaskDesc* __restrict__ tasks,
    const uint32_t* __restrict__ num_tasks,
    void* __restrict__ out_void,
    float* __restrict__ out_sc,
    uint32_t N,
    uint32_t K_dim,
    uint32_t top_k,
    const uint32_t* __restrict__ W_stage,
    const uint32_t* __restrict__ W_host,
    uint64_t slab_words,
    uint64_t mat_offset_words
) {
    static_assert(BM == 64u || BM == 128u || BM == 256u || BM == 320u, "BM must be 64, 128, 256, or 320");
    constexpr uint32_t TW = 8u * static_cast<uint32_t>(K);
    constexpr uint32_t BLK_WORDS = 64u * TW;
    constexpr uint32_t BLK_BYTES = BLK_WORDS * 4u;
    constexpr uint32_t W_CP_CHUNKS = BLK_BYTES / 16u;

    const uint32_t task_idx = blockIdx.y;
    if (task_idx >= num_tasks[0]) return;
    const uint32_t br = blockIdx.x;
    const uint32_t n_br = N >> 7;
    if (br >= n_br) return;
    const uint32_t n_bc = K_dim >> 7;

    const Exlr8TaskDesc task = tasks[task_idx];
    const uint32_t eid = task.expert_id;
    const uint32_t start = task.start;
    const uint32_t nb = task.count;

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm = warp >> 2;
    const uint32_t wn = warp & 3u;
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;

    uint32_t ia, ib, s2;
    exlr8_lane_geom<K>(lane, ia, ib, s2);

    extern __shared__ uint8_t sm_dyn[];
    uint32_t* sm_tok  = reinterpret_cast<uint32_t*>(sm_dyn);
    float*    sm_asc  = reinterpret_cast<float*>(sm_dyn + BM * 4u);
    uint32_t* sm_wraw = reinterpret_cast<uint32_t*>(sm_dyn + BM * 8u);
    uint8_t*  sm_b    = sm_dyn + BM * 8u + BLK_BYTES;
    float*    sm_out  = reinterpret_cast<float*>(sm_b);

    if (tid < BM) {
        if (tid < nb) {
            if constexpr (!IS_DOWN) {
                sm_tok[tid] = static_cast<uint32_t>(sorted_ridx[start + tid]) / top_k;
            } else {
                sm_tok[tid] = start + tid;
            }
        } else {
            sm_tok[tid] = 0u;
        }
    }

    constexpr bool USE_SM_FSC = (!IS_DOWN && !F16_ACC && BM == 320u);
    __shared__ const uint32_t* sm_w_exp;
    __shared__ float           sm_fsc;
    if (tid == 0u) {
        const uint64_t exp_words = static_cast<uint64_t>(n_br) * n_bc * BLK_WORDS;
        sm_w_exp = exlr8_resolve_w_exp(W_packed, W_stage, W_host, eid, task.slot, exp_words, slab_words, mat_offset_words);
    }
    __syncthreads();
    const __half* su_row = (!IS_DOWN && !USE_SM_FSC && up_su_block != nullptr)
        ? (up_su_block + static_cast<uint64_t>(eid) * n_bc)
        : nullptr;

    const uint32_t sm_w_base = smem_u32addr(sm_wraw);
    const uint32_t sm_b_base = smem_u32addr(sm_b);
    const uint64_t l2_w_pol  = l2_evict_first_policy();

    {
        const uint64_t blk0 = IS_DOWN ? static_cast<uint64_t>(br) : (static_cast<uint64_t>(br) * n_bc);
        if (tid < W_CP_CHUNKS) {
            cp_async_16_w_stream(sm_w_base + tid * 16u, sm_w_exp + blk0 * BLK_WORDS + tid * 4u, l2_w_pol);
        }
        cp_async_commit();
    }
    cp_async_wait<0>();
    __syncthreads();

    constexpr uint32_t N_HALVES = (BM >= 256u) ? 2u : 1u;
    constexpr uint32_t N_MI     = (BM == 64u)  ? 1u : 2u;
    float acc[N_HALVES][N_MI][2][8];
    #pragma unroll
    for (uint32_t mh = 0u; mh < N_HALVES; ++mh)
        #pragma unroll
        for (uint32_t mi = 0u; mi < N_MI; ++mi)
            #pragma unroll
            for (uint32_t ni = 0u; ni < 2u; ++ni)
                #pragma unroll
                for (uint32_t i = 0u; i < 8u; ++i) acc[mh][mi][ni][i] = 0.0f;

    float acc2[2][8];
    if constexpr (BM == 320u) {
        #pragma unroll
        for (uint32_t ni = 0u; ni < 2u; ++ni)
            #pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) acc2[ni][i] = 0.0f;
    }

    const bool has_h1 = (BM >= 256u) && (nb > 128u);
    const bool has_h2 = (BM == 320u) && (nb > 256u);

    const uint32_t ld_r0 = tid >> 3;
    const uint32_t ld_r1 = ld_r0 + 64u;
    const uint32_t ld_c  = tid & 7u;
    const uint32_t a_off0 = ld_r0 * 128u + (ld_c ^ (ld_r0 & 7u)) * 16u;
    const uint32_t a_off1 = ld_r1 * 128u + (ld_c ^ (ld_r1 & 7u)) * 16u;

    const uint32_t dec_tr8 = warp & 7u;
    const uint32_t tc0 = (warp >> 3) * 4u;
    const uint32_t r_lo_dec = dec_tr8 * 16u + g;
    const uint32_t r_hi_dec = r_lo_dec + 8u;
    const uint32_t nr0 = wn * 32u + ((lane >> 4) * 8u + (lane & 7u));

    for (uint32_t bc = 0u; bc < n_bc; ++bc) {
        if constexpr (USE_SM_FSC) {
            if (tid == 0u) {
                sm_fsc = (up_su_block != nullptr)
                    ? __half2float(__ldg(&up_su_block[static_cast<uint64_t>(eid) * n_bc + bc]))
                    : 1.0f;
            }
        }
        if (tid < BM) {
            sm_asc[tid] = (tid < nb)
                ? __ldg(&A_sc[static_cast<uint64_t>(sm_tok[tid]) * n_bc + bc])
                : 1.0f;
        }
        {
            const uint32_t k_off = bc * 128u + ld_c * 16u;
            cp_async_16_zfill(
                sm_b_base + 16384u + a_off0,
                A_rot_e4m3 + static_cast<uint64_t>(sm_tok[ld_r0]) * K_dim + k_off,
                ld_r0 < nb);
            if constexpr (BM >= 128u) {
                cp_async_16_zfill(
                    sm_b_base + 16384u + a_off1,
                    A_rot_e4m3 + static_cast<uint64_t>(sm_tok[ld_r1]) * K_dim + k_off,
                    ld_r1 < nb);
            }
            if constexpr (BM >= 256u) {
                if (has_h1) {
                    cp_async_16_zfill(
                        sm_b_base + 32768u + a_off0,
                        A_rot_e4m3 + static_cast<uint64_t>(sm_tok[128u + ld_r0]) * K_dim + k_off,
                        128u + ld_r0 < nb);
                    cp_async_16_zfill(
                        sm_b_base + 32768u + a_off1,
                        A_rot_e4m3 + static_cast<uint64_t>(sm_tok[128u + ld_r1]) * K_dim + k_off,
                        128u + ld_r1 < nb);
                }
            }
            if constexpr (BM == 320u) {
                if (has_h2) {
                    cp_async_16_zfill(
                        sm_b_base + 49152u + a_off0,
                        A_rot_e4m3 + static_cast<uint64_t>(sm_tok[256u + ld_r0]) * K_dim + k_off,
                        256u + ld_r0 < nb);
                }
            }
            cp_async_commit();
        }

        // ZERO SHFL, ZERO PRMT: decode 64 mul1 tiles straight into P16 swizzled sm_b!
        #pragma unroll 1
        for (uint32_t dt = 0u; dt < 4u; ++dt) {
            const uint32_t tc8 = tc0 + dt;
            const uint32_t* tile_smem = sm_wraw + (tc8 * 8u + dec_tr8) * TW;
            uint32_t e_lo, e_hi;
            exlr8_decode_b_e4m3_p16_smem<K, CB>(tile_smem, ia, ib, s2, e_lo, e_hi);
            *reinterpret_cast<uint32_t*>(sm_b + r_lo_dec * 128u + (tc8 ^ (r_lo_dec & 7u)) * 16u + t * 4u) = e_lo;
            *reinterpret_cast<uint32_t*>(sm_b + r_hi_dec * 128u + (tc8 ^ (r_hi_dec & 7u)) * 16u + t * 4u) = e_hi;
        }
        cp_async_wait<0>();
        __syncthreads();

        if (bc + 1u < n_bc) {
            const uint64_t blk_nxt = IS_DOWN
                ? (static_cast<uint64_t>(bc + 1u) * n_br + br)
                : (static_cast<uint64_t>(br) * n_bc + (bc + 1u));
            if (tid < W_CP_CHUNKS) {
                cp_async_16_w_stream(sm_w_base + tid * 16u, sm_w_exp + blk_nxt * BLK_WORDS + tid * 4u, l2_w_pol);
            }
            cp_async_commit();
        }

        const float fsc = USE_SM_FSC
            ? sm_fsc
            : ((!IS_DOWN && su_row != nullptr) ? __half2float(__ldg(&su_row[bc])) : 1.0f);

        // 1-MI single tile macro (BM=64, BM=320 h2, and F32Acc fallback)
        #define RUN_1MI_PREFILL(SM_A_PTR, ROW_BASE, S_LO, S_HI, ACC0, ACC1) do { \
            const uint32_t row_a = (ROW_BASE) + (lane & 15u); \
            if constexpr (F16_ACC) { \
                uint32_t c0 = 0u, c1 = 0u, c2 = 0u, c3 = 0u; \
                uint32_t d0 = 0u, d1 = 0u, d2 = 0u, d3 = 0u; \
                _Pragma("unroll 1") \
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                    uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                    const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u; \
                    ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                    ldmatrix_x4(p0, p1, p2, p3, b_addr); \
                    ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u); \
                    mma_m16n8k32_e4m3_f16(c0, c1, a0, a1, a2, a3, p0, p1); \
                    mma_m16n8k32_e4m3_f16(c2, c3, a0, a1, a2, a3, p2, p3); \
                    mma_m16n8k32_e4m3_f16(d0, d1, a0, a1, a2, a3, q0, q1); \
                    mma_m16n8k32_e4m3_f16(d2, d3, a0, a1, a2, a3, q2, q3); \
                } \
                accum_f16_16x16_scaled((ACC0), c0, c1, c2, c3, (S_LO), (S_HI)); \
                accum_f16_16x16_scaled((ACC1), d0, d1, d2, d3, (S_LO), (S_HI)); \
            } else { \
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f; \
                float c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f; \
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f; \
                float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f; \
                _Pragma("unroll 1") \
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                    uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                    const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u; \
                    ldmatrix_x4(a0, a1, a2, a3, (SM_A_PTR) + row_a * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a & 7u)) * 16u); \
                    ldmatrix_x4(p0, p1, p2, p3, b_addr); \
                    ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u); \
                    mma_m16n8k32_e4m3_f32(c0, c1, c2, c3, a0, a1, a2, a3, p0, p1); \
                    mma_m16n8k32_e4m3_f32(c4, c5, c6, c7, a0, a1, a2, a3, p2, p3); \
                    mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, q0, q1); \
                    mma_m16n8k32_e4m3_f32(d4, d5, d6, d7, a0, a1, a2, a3, q2, q3); \
                } \
                (ACC0)[0] = fmaf(c0, (S_LO), (ACC0)[0]); (ACC0)[1] = fmaf(c1, (S_LO), (ACC0)[1]); \
                (ACC0)[2] = fmaf(c2, (S_HI), (ACC0)[2]); (ACC0)[3] = fmaf(c3, (S_HI), (ACC0)[3]); \
                (ACC0)[4] = fmaf(c4, (S_LO), (ACC0)[4]); (ACC0)[5] = fmaf(c5, (S_LO), (ACC0)[5]); \
                (ACC0)[6] = fmaf(c6, (S_HI), (ACC0)[6]); (ACC0)[7] = fmaf(c7, (S_HI), (ACC0)[7]); \
                (ACC1)[0] = fmaf(d0, (S_LO), (ACC1)[0]); (ACC1)[1] = fmaf(d1, (S_LO), (ACC1)[1]); \
                (ACC1)[2] = fmaf(d2, (S_HI), (ACC1)[2]); (ACC1)[3] = fmaf(d3, (S_HI), (ACC1)[3]); \
                (ACC1)[4] = fmaf(d4, (S_LO), (ACC1)[4]); (ACC1)[5] = fmaf(d5, (S_LO), (ACC1)[5]); \
                (ACC1)[6] = fmaf(d6, (S_HI), (ACC1)[6]); (ACC1)[7] = fmaf(d7, (S_HI), (ACC1)[7]); \
            } \
        } while (0)

        // 2-MI shared-B macro for F32_ACC: loads p0..p3 & q0..q3 ONCE for both mi=0 and mi=1 (2x fewer B-LDSMs!)
        #define RUN_2MI_F32ACC(SM_A_PTR, ROW_BASE0, S0_LO, S0_HI, S1_LO, S1_HI, A00, A01, A10, A11) do { \
            const uint32_t row_a0 = (ROW_BASE0) + (lane & 15u); \
            float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f, c03 = 0.0f; \
            float c04 = 0.0f, c05 = 0.0f, c06 = 0.0f, c07 = 0.0f; \
            float d00 = 0.0f, d01 = 0.0f, d02 = 0.0f, d03 = 0.0f; \
            float d04 = 0.0f, d05 = 0.0f, d06 = 0.0f, d07 = 0.0f; \
            float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f, c13 = 0.0f; \
            float c14 = 0.0f, c15 = 0.0f, c16 = 0.0f, c17 = 0.0f; \
            float d10 = 0.0f, d11 = 0.0f, d12 = 0.0f, d13 = 0.0f; \
            float d14 = 0.0f, d15 = 0.0f, d16 = 0.0f, d17 = 0.0f; \
            _Pragma("unroll 1") \
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u; \
                const uint32_t a_addr = (SM_A_PTR) + row_a0 * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a0 & 7u)) * 16u; \
                ldmatrix_x4(p0, p1, p2, p3, b_addr); \
                ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u); \
                ldmatrix_x4(a0, a1, a2, a3, a_addr); \
                mma_m16n8k32_e4m3_f32(c00, c01, c02, c03, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f32(c04, c05, c06, c07, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f32(d00, d01, d02, d03, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f32(d04, d05, d06, d07, a0, a1, a2, a3, q2, q3); \
                ldmatrix_x4(a0, a1, a2, a3, a_addr + 2048u); \
                mma_m16n8k32_e4m3_f32(c10, c11, c12, c13, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f32(c14, c15, c16, c17, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f32(d10, d11, d12, d13, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f32(d14, d15, d16, d17, a0, a1, a2, a3, q2, q3); \
            } \
            const float _s0l = (S0_LO), _s0h = (S0_HI), _s1l = (S1_LO), _s1h = (S1_HI); \
            (A00)[0] = fmaf(c00, _s0l, (A00)[0]); (A00)[1] = fmaf(c01, _s0l, (A00)[1]); \
            (A00)[2] = fmaf(c02, _s0h, (A00)[2]); (A00)[3] = fmaf(c03, _s0h, (A00)[3]); \
            (A00)[4] = fmaf(c04, _s0l, (A00)[4]); (A00)[5] = fmaf(c05, _s0l, (A00)[5]); \
            (A00)[6] = fmaf(c06, _s0h, (A00)[6]); (A00)[7] = fmaf(c07, _s0h, (A00)[7]); \
            (A01)[0] = fmaf(d00, _s0l, (A01)[0]); (A01)[1] = fmaf(d01, _s0l, (A01)[1]); \
            (A01)[2] = fmaf(d02, _s0h, (A01)[2]); (A01)[3] = fmaf(d03, _s0h, (A01)[3]); \
            (A01)[4] = fmaf(d04, _s0l, (A01)[4]); (A01)[5] = fmaf(d05, _s0l, (A01)[5]); \
            (A01)[6] = fmaf(d06, _s0h, (A01)[6]); (A01)[7] = fmaf(d07, _s0h, (A01)[7]); \
            (A10)[0] = fmaf(c10, _s1l, (A10)[0]); (A10)[1] = fmaf(c11, _s1l, (A10)[1]); \
            (A10)[2] = fmaf(c12, _s1h, (A10)[2]); (A10)[3] = fmaf(c13, _s1h, (A10)[3]); \
            (A10)[4] = fmaf(c14, _s1l, (A10)[4]); (A10)[5] = fmaf(c15, _s1l, (A10)[5]); \
            (A10)[6] = fmaf(c16, _s1h, (A10)[6]); (A10)[7] = fmaf(c17, _s1h, (A10)[7]); \
            (A11)[0] = fmaf(d10, _s1l, (A11)[0]); (A11)[1] = fmaf(d11, _s1l, (A11)[1]); \
            (A11)[2] = fmaf(d12, _s1h, (A11)[2]); (A11)[3] = fmaf(d13, _s1h, (A11)[3]); \
            (A11)[4] = fmaf(d14, _s1l, (A11)[4]); (A11)[5] = fmaf(d15, _s1l, (A11)[5]); \
            (A11)[6] = fmaf(d16, _s1h, (A11)[6]); (A11)[7] = fmaf(d17, _s1h, (A11)[7]); \
        } while (0)

        // Low-register 2-MI shared-B macro for BM=320 F32_ACC (acc+acc2 already holds 80 regs):
        // Shares p0..p3 & q0..q3 ONCE per k32 across mi=0 and mi=1 (2x fewer B-LDSMs!) using only
        // 4 FP32 temp regs (t0..t3) and immediate +2048B offsets so all bm320_f32acc have 0 spills!
        #define RUN_2MI_F32ACC_LOWREG(SM_A_PTR, ROW_BASE0, S0_LO, S0_HI, S1_LO, S1_HI, A00, A01, A10, A11) do { \
            const uint32_t row_a0 = (ROW_BASE0) + (lane & 15u); \
            _Pragma("unroll 1") \
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                float t0, t1, t2, t3; \
                const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u; \
                const uint32_t a_addr = (SM_A_PTR) + row_a0 * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a0 & 7u)) * 16u; \
                ldmatrix_x4(p0, p1, p2, p3, b_addr); \
                ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u); \
                { \
                    const float _sl = (S0_LO), _sh = (S0_HI); \
                    ldmatrix_x4(a0, a1, a2, a3, a_addr); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, p0, p1); \
                    (A00)[0] = fmaf(t0, _sl, (A00)[0]); (A00)[1] = fmaf(t1, _sl, (A00)[1]); \
                    (A00)[2] = fmaf(t2, _sh, (A00)[2]); (A00)[3] = fmaf(t3, _sh, (A00)[3]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, p2, p3); \
                    (A00)[4] = fmaf(t0, _sl, (A00)[4]); (A00)[5] = fmaf(t1, _sl, (A00)[5]); \
                    (A00)[6] = fmaf(t2, _sh, (A00)[6]); (A00)[7] = fmaf(t3, _sh, (A00)[7]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, q0, q1); \
                    (A01)[0] = fmaf(t0, _sl, (A01)[0]); (A01)[1] = fmaf(t1, _sl, (A01)[1]); \
                    (A01)[2] = fmaf(t2, _sh, (A01)[2]); (A01)[3] = fmaf(t3, _sh, (A01)[3]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, q2, q3); \
                    (A01)[4] = fmaf(t0, _sl, (A01)[4]); (A01)[5] = fmaf(t1, _sl, (A01)[5]); \
                    (A01)[6] = fmaf(t2, _sh, (A01)[6]); (A01)[7] = fmaf(t3, _sh, (A01)[7]); \
                } \
                { \
                    const float _sl = (S1_LO), _sh = (S1_HI); \
                    ldmatrix_x4(a0, a1, a2, a3, a_addr + 2048u); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, p0, p1); \
                    (A10)[0] = fmaf(t0, _sl, (A10)[0]); (A10)[1] = fmaf(t1, _sl, (A10)[1]); \
                    (A10)[2] = fmaf(t2, _sh, (A10)[2]); (A10)[3] = fmaf(t3, _sh, (A10)[3]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, p2, p3); \
                    (A10)[4] = fmaf(t0, _sl, (A10)[4]); (A10)[5] = fmaf(t1, _sl, (A10)[5]); \
                    (A10)[6] = fmaf(t2, _sh, (A10)[6]); (A10)[7] = fmaf(t3, _sh, (A10)[7]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, q0, q1); \
                    (A11)[0] = fmaf(t0, _sl, (A11)[0]); (A11)[1] = fmaf(t1, _sl, (A11)[1]); \
                    (A11)[2] = fmaf(t2, _sh, (A11)[2]); (A11)[3] = fmaf(t3, _sh, (A11)[3]); \
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                    mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0, a1, a2, a3, q2, q3); \
                    (A11)[4] = fmaf(t0, _sl, (A11)[4]); (A11)[5] = fmaf(t1, _sl, (A11)[5]); \
                    (A11)[6] = fmaf(t2, _sh, (A11)[6]); (A11)[7] = fmaf(t3, _sh, (A11)[7]); \
                } \
            } \
        } while (0)

        // 2-MI shared-B macro for F16_ACC: loads p0..p3 & q0..q3 ONCE for both mi=0 and mi=1 (2x fewer B-LDSMs!)
        #define RUN_2MI_F16ACC(SM_A_PTR, ROW_BASE0, S0_LO, S0_HI, S1_LO, S1_HI, A00, A01, A10, A11) do { \
            const uint32_t row_a0 = (ROW_BASE0) + (lane & 15u); \
            uint32_t c00 = 0u, c01 = 0u, c02 = 0u, c03 = 0u; \
            uint32_t d00 = 0u, d01 = 0u, d02 = 0u, d03 = 0u; \
            uint32_t c10 = 0u, c11 = 0u, c12 = 0u, c13 = 0u; \
            uint32_t d10 = 0u, d11 = 0u, d12 = 0u, d13 = 0u; \
            _Pragma("unroll 1") \
            for (uint32_t k32 = 0u; k32 < 4u; ++k32) { \
                uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3; \
                const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u; \
                const uint32_t a_addr = (SM_A_PTR) + row_a0 * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a0 & 7u)) * 16u; \
                ldmatrix_x4(p0, p1, p2, p3, b_addr); \
                ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u); \
                ldmatrix_x4(a0, a1, a2, a3, a_addr); \
                mma_m16n8k32_e4m3_f16(c00, c01, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f16(c02, c03, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f16(d00, d01, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f16(d02, d03, a0, a1, a2, a3, q2, q3); \
                ldmatrix_x4(a0, a1, a2, a3, a_addr + 2048u); \
                mma_m16n8k32_e4m3_f16(c10, c11, a0, a1, a2, a3, p0, p1); \
                mma_m16n8k32_e4m3_f16(c12, c13, a0, a1, a2, a3, p2, p3); \
                mma_m16n8k32_e4m3_f16(d10, d11, a0, a1, a2, a3, q0, q1); \
                mma_m16n8k32_e4m3_f16(d12, d13, a0, a1, a2, a3, q2, q3); \
            } \
            accum_f16_16x16_scaled((A00), c00, c01, c02, c03, (S0_LO), (S0_HI)); \
            accum_f16_16x16_scaled((A01), d00, d01, d02, d03, (S0_LO), (S0_HI)); \
            accum_f16_16x16_scaled((A10), c10, c11, c12, c13, (S1_LO), (S1_HI)); \
            accum_f16_16x16_scaled((A11), d10, d11, d12, d13, (S1_LO), (S1_HI)); \
        } while (0)

        if constexpr (BM == 64u) {
            const float s_lo = fsc * sm_asc[wm * 16u + g];
            const float s_hi = fsc * sm_asc[wm * 16u + g + 8u];
            RUN_1MI_PREFILL(sm_b_base + 16384u, wm * 16u, s_lo, s_hi, acc[0][0][0], acc[0][0][1]);
        } else if constexpr (F16_ACC && BM == 256u) {
            if (has_h1) {
                // 4-MI shared-B for BM=256 F16Acc: loads p0..p3 & q0..q3 ONCE across ALL 4 M-tiles (4x fewer B-LDSMs!)
                const uint32_t row_a0 = wm * 32u + (lane & 15u);
                uint32_t c00 = 0u, c01 = 0u, c02 = 0u, c03 = 0u, d00 = 0u, d01 = 0u, d02 = 0u, d03 = 0u;
                uint32_t c10 = 0u, c11 = 0u, c12 = 0u, c13 = 0u, d10 = 0u, d11 = 0u, d12 = 0u, d13 = 0u;
                uint32_t c20 = 0u, c21 = 0u, c22 = 0u, c23 = 0u, d20 = 0u, d21 = 0u, d22 = 0u, d23 = 0u;
                uint32_t c30 = 0u, c31 = 0u, c32 = 0u, c33 = 0u, d30 = 0u, d31 = 0u, d32 = 0u, d33 = 0u;
                #pragma unroll 1
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t a0, a1, a2, a3, p0, p1, p2, p3, q0, q1, q2, q3;
                    const uint32_t b_addr = sm_b_base + nr0 * 128u + ((k32 * 2u + ((lane >> 3) & 1u)) ^ (nr0 & 7u)) * 16u;
                    const uint32_t a_addr = (sm_b_base + 16384u) + row_a0 * 128u + ((k32 * 2u + (lane >> 4)) ^ (row_a0 & 7u)) * 16u;
                    ldmatrix_x4(p0, p1, p2, p3, b_addr);
                    ldmatrix_x4(q0, q1, q2, q3, b_addr + 2048u);

                    ldmatrix_x4(a0, a1, a2, a3, a_addr);
                    mma_m16n8k32_e4m3_f16(c00, c01, a0, a1, a2, a3, p0, p1);
                    mma_m16n8k32_e4m3_f16(c02, c03, a0, a1, a2, a3, p2, p3);
                    mma_m16n8k32_e4m3_f16(d00, d01, a0, a1, a2, a3, q0, q1);
                    mma_m16n8k32_e4m3_f16(d02, d03, a0, a1, a2, a3, q2, q3);

                    ldmatrix_x4(a0, a1, a2, a3, a_addr + 2048u);
                    mma_m16n8k32_e4m3_f16(c10, c11, a0, a1, a2, a3, p0, p1);
                    mma_m16n8k32_e4m3_f16(c12, c13, a0, a1, a2, a3, p2, p3);
                    mma_m16n8k32_e4m3_f16(d10, d11, a0, a1, a2, a3, q0, q1);
                    mma_m16n8k32_e4m3_f16(d12, d13, a0, a1, a2, a3, q2, q3);

                    ldmatrix_x4(a0, a1, a2, a3, a_addr + 16384u);
                    mma_m16n8k32_e4m3_f16(c20, c21, a0, a1, a2, a3, p0, p1);
                    mma_m16n8k32_e4m3_f16(c22, c23, a0, a1, a2, a3, p2, p3);
                    mma_m16n8k32_e4m3_f16(d20, d21, a0, a1, a2, a3, q0, q1);
                    mma_m16n8k32_e4m3_f16(d22, d23, a0, a1, a2, a3, q2, q3);

                    ldmatrix_x4(a0, a1, a2, a3, a_addr + 18432u);
                    mma_m16n8k32_e4m3_f16(c30, c31, a0, a1, a2, a3, p0, p1);
                    mma_m16n8k32_e4m3_f16(c32, c33, a0, a1, a2, a3, p2, p3);
                    mma_m16n8k32_e4m3_f16(d30, d31, a0, a1, a2, a3, q0, q1);
                    mma_m16n8k32_e4m3_f16(d32, d33, a0, a1, a2, a3, q2, q3);
                }
                accum_f16_16x16_scaled(acc[0][0][0], c00, c01, c02, c03, fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u]);
                accum_f16_16x16_scaled(acc[0][0][1], d00, d01, d02, d03, fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u]);
                accum_f16_16x16_scaled(acc[0][1][0], c10, c11, c12, c13, fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g]);
                accum_f16_16x16_scaled(acc[0][1][1], d10, d11, d12, d13, fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g]);
                accum_f16_16x16_scaled(acc[1][0][0], c20, c21, c22, c23, fsc * sm_asc[128u + wm * 32u + g], fsc * sm_asc[128u + wm * 32u + g + 8u]);
                accum_f16_16x16_scaled(acc[1][0][1], d20, d21, d22, d23, fsc * sm_asc[128u + wm * 32u + g], fsc * sm_asc[128u + wm * 32u + g + 8u]);
                accum_f16_16x16_scaled(acc[1][1][0], c30, c31, c32, c33, fsc * sm_asc[128u + wm * 32u + 16u + g], fsc * sm_asc[128u + wm * 32u + 24u + g]);
                accum_f16_16x16_scaled(acc[1][1][1], d30, d31, d32, d33, fsc * sm_asc[128u + wm * 32u + 16u + g], fsc * sm_asc[128u + wm * 32u + 24u + g]);
            } else {
                RUN_2MI_F16ACC(
                    sm_b_base + 16384u, wm * 32u,
                    fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u],
                    fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g],
                    acc[0][0][0], acc[0][0][1], acc[0][1][0], acc[0][1][1]);
            }
        } else if constexpr (F16_ACC) {
            // BM=128 and BM=320 F16Acc: 2-way shared-B per 128-row half!
            RUN_2MI_F16ACC(
                sm_b_base + 16384u, wm * 32u,
                fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u],
                fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g],
                acc[0][0][0], acc[0][0][1], acc[0][1][0], acc[0][1][1]);
            if constexpr (BM == 320u) {
                if (has_h1) {
                    RUN_2MI_F16ACC(
                        sm_b_base + 32768u, wm * 32u,
                        fsc * sm_asc[128u + wm * 32u + g], fsc * sm_asc[128u + wm * 32u + g + 8u],
                        fsc * sm_asc[128u + wm * 32u + 16u + g], fsc * sm_asc[128u + wm * 32u + 24u + g],
                        acc[1][0][0], acc[1][0][1], acc[1][1][0], acc[1][1][1]);
                }
                if (has_h2) {
                    const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                    const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                    RUN_1MI_PREFILL(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
                }
            }
        } else {
            // BM=128, 256 F32_ACC: full 2-way shared-B per 128-row half (2x fewer B-LDSMs, 0 spills!)
            // BM=320 F32_ACC: low-reg 2-way shared-B (2x fewer B-LDSMs while fitting 80-reg acc+acc2 in <=128 regs!)
            if constexpr (BM == 320u) {
                RUN_2MI_F32ACC_LOWREG(
                    sm_b_base + 16384u, wm * 32u,
                    fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u],
                    fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g],
                    acc[0][0][0], acc[0][0][1], acc[0][1][0], acc[0][1][1]);
                if (has_h1) {
                    RUN_2MI_F32ACC_LOWREG(
                        sm_b_base + 32768u, wm * 32u,
                        fsc * sm_asc[128u + wm * 32u + g], fsc * sm_asc[128u + wm * 32u + g + 8u],
                        fsc * sm_asc[128u + wm * 32u + 16u + g], fsc * sm_asc[128u + wm * 32u + 24u + g],
                        acc[1][0][0], acc[1][0][1], acc[1][1][0], acc[1][1][1]);
                }
                if (has_h2) {
                    const float s_lo = fsc * sm_asc[256u + wm * 16u + g];
                    const float s_hi = fsc * sm_asc[256u + wm * 16u + g + 8u];
                    RUN_1MI_PREFILL(sm_b_base + 49152u, wm * 16u, s_lo, s_hi, acc2[0], acc2[1]);
                }
            } else {
                RUN_2MI_F32ACC(
                    sm_b_base + 16384u, wm * 32u,
                    fsc * sm_asc[wm * 32u + g], fsc * sm_asc[wm * 32u + g + 8u],
                    fsc * sm_asc[wm * 32u + 16u + g], fsc * sm_asc[wm * 32u + 24u + g],
                    acc[0][0][0], acc[0][0][1], acc[0][1][0], acc[0][1][1]);
                if constexpr (BM >= 256u) {
                    if (has_h1) {
                        RUN_2MI_F32ACC(
                            sm_b_base + 32768u, wm * 32u,
                            fsc * sm_asc[128u + wm * 32u + g], fsc * sm_asc[128u + wm * 32u + g + 8u],
                            fsc * sm_asc[128u + wm * 32u + 16u + g], fsc * sm_asc[128u + wm * 32u + 24u + g],
                            acc[1][0][0], acc[1][0][1], acc[1][1][0], acc[1][1][1]);
                    }
                }
            }
        }
        #undef RUN_1MI_PREFILL
        #undef RUN_2MI_F32ACC
        #undef RUN_2MI_F32ACC_LOWREG
        #undef RUN_2MI_F16ACC

        if (bc + 1u < n_bc) cp_async_wait<0>();
        __syncthreads();
    }

    const uint32_t r0 = br * 128u;
    const uint2 sv_u2 = __ldg(reinterpret_cast<const uint2*>(sv_w + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
    const float2 sv01 = __half22float2(u32_to_h2(sv_u2.x));
    const float2 sv23 = __half22float2(u32_to_h2(sv_u2.y));
    float2 dsu01 = make_float2(1.0f, 1.0f), dsu23 = make_float2(1.0f, 1.0f);
    if constexpr (!IS_DOWN) {
        const uint2 dsu_u2 = __ldg(reinterpret_cast<const uint2*>(su_next + static_cast<uint64_t>(eid) * N + r0 + 4u * lane));
        dsu01 = __half22float2(u32_to_h2(dsu_u2.x));
        dsu23 = __half22float2(u32_to_h2(dsu_u2.y));
    }

    auto emit_epilogue_slice = [&](uint32_t m_off, uint32_t pass_rows) {
        for (uint32_t r_p = warp; r_p < pass_rows; r_p += 16u) {
            float4 v = *reinterpret_cast<const float4*>(sm_out + r_p * 128u + 4u * lane);
            exlr8_fwht128_contig4(v, lane);
            const uint64_t pos = static_cast<uint64_t>(start + m_off + r_p);
            if constexpr (IS_DOWN) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint2*>(dst + 4u * lane) = f32x4_to_bf16x4(
                    make_float4(v.x * sv01.x, v.y * sv01.y, v.z * sv23.x, v.w * sv23.y));
            } else {
                const float u0 = fmaxf(v.x * sv01.x, 0.0f);
                const float u1 = fmaxf(v.y * sv01.y, 0.0f);
                const float u2 = fmaxf(v.z * sv23.x, 0.0f);
                const float u3 = fmaxf(v.w * sv23.y, 0.0f);
                float4 z = make_float4(
                    bf16_round_f32(u0 * u0) * dsu01.x,
                    bf16_round_f32(u1 * u1) * dsu01.y,
                    bf16_round_f32(u2 * u2) * dsu23.x,
                    bf16_round_f32(u3 * u3) * dsu23.y);
                exlr8_fwht128_contig4(z, lane);
                float amax = fmaxf(fmaxf(fabsf(z.x), fabsf(z.y)), fmaxf(fabsf(z.z), fabsf(z.w)));
                #pragma unroll
                for (int d = 16; d >= 1; d >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, d));
                const float s_bc = (amax > 1e-30f) ? (amax * (1.0f / 64.0f)) : 1.0f;
                const float inv_s = 1.0f / s_bc;
                const uint32_t q4 = f32x4_to_e4m3x4(
                    make_float4(z.x * inv_s, z.y * inv_s, z.z * inv_s, z.w * inv_s));
                uint8_t* dst = reinterpret_cast<uint8_t*>(out_void) + pos * N + r0;
                *reinterpret_cast<uint32_t*>(dst + 4u * lane) = exlr8_e4m3_to_p16(q4, lane);
                if (lane == 0u) out_sc[pos * n_br + br] = s_bc;
            }
        }
    };

    if constexpr (BM == 64u) {
        #pragma unroll
        for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
            const uint32_t m_off = sub_h * 32u;
            if (m_off < nb) {
                const uint32_t pass_rows = (nb - m_off < 32u) ? (nb - m_off) : 32u;
                if ((wm >> 1) == sub_h) {
                    const uint32_t r_lo = (wm & 1u) * 16u + g;
                    const uint32_t r_hi = r_lo + 8u;
                    #pragma unroll
                    for (uint32_t ni = 0u; ni < 2u; ++ni) {
                        const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                        const uint32_t c_hi = c_lo + 8u;
                        if (r_lo < pass_rows) {
                            float* p = sm_out + r_lo * 128u;
                            p[c_lo + 0u] = acc[0][0][ni][0]; p[c_lo + 1u] = acc[0][0][ni][1];
                            p[c_hi + 0u] = acc[0][0][ni][4]; p[c_hi + 1u] = acc[0][0][ni][5];
                        }
                        if (r_hi < pass_rows) {
                            float* p = sm_out + r_hi * 128u;
                            p[c_lo + 0u] = acc[0][0][ni][2]; p[c_lo + 1u] = acc[0][0][ni][3];
                            p[c_hi + 0u] = acc[0][0][ni][6]; p[c_hi + 1u] = acc[0][0][ni][7];
                        }
                    }
                }
                __syncthreads();
                emit_epilogue_slice(m_off, pass_rows);
                __syncthreads();
            }
        }
    } else {
        #pragma unroll
        for (uint32_t mh = 0u; mh < N_HALVES; ++mh) {
            #pragma unroll
            for (uint32_t sub_h = 0u; sub_h < 2u; ++sub_h) {
                const uint32_t m_off = mh * 128u + sub_h * 64u;
                if (m_off < nb) {
                    const uint32_t pass_rows = (nb - m_off < 64u) ? (nb - m_off) : 64u;
                    if ((wm >> 1) == sub_h) {
                        const uint32_t local_wm = wm & 1u;
                        #pragma unroll
                        for (uint32_t mi = 0u; mi < 2u; ++mi) {
                            const uint32_t r_lo = local_wm * 32u + mi * 16u + g;
                            const uint32_t r_hi = r_lo + 8u;
                            #pragma unroll
                            for (uint32_t ni = 0u; ni < 2u; ++ni) {
                                const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                                const uint32_t c_hi = c_lo + 8u;
                                if (r_lo < pass_rows) {
                                    float* p = sm_out + r_lo * 128u;
                                    p[c_lo + 0u] = acc[mh][mi][ni][0]; p[c_lo + 1u] = acc[mh][mi][ni][1];
                                    p[c_hi + 0u] = acc[mh][mi][ni][4]; p[c_hi + 1u] = acc[mh][mi][ni][5];
                                }
                                if (r_hi < pass_rows) {
                                    float* p = sm_out + r_hi * 128u;
                                    p[c_lo + 0u] = acc[mh][mi][ni][2]; p[c_lo + 1u] = acc[mh][mi][ni][3];
                                    p[c_hi + 0u] = acc[mh][mi][ni][6]; p[c_hi + 1u] = acc[mh][mi][ni][7];
                                }
                            }
                        }
                    }
                    __syncthreads();
                    emit_epilogue_slice(m_off, pass_rows);
                    __syncthreads();
                }
            }
        }
        if constexpr (BM == 320u) {
            if (has_h2) {
                const uint32_t pass_rows = nb - 256u;
                const uint32_t r_lo = wm * 16u + g;
                const uint32_t r_hi = r_lo + 8u;
                #pragma unroll
                for (uint32_t ni = 0u; ni < 2u; ++ni) {
                    const uint32_t c_lo = wn * 32u + ni * 16u + (t << 1);
                    const uint32_t c_hi = c_lo + 8u;
                    if (r_lo < pass_rows) {
                        float* p = sm_out + r_lo * 128u;
                        p[c_lo + 0u] = acc2[ni][0]; p[c_lo + 1u] = acc2[ni][1];
                        p[c_hi + 0u] = acc2[ni][4]; p[c_hi + 1u] = acc2[ni][5];
                    }
                    if (r_hi < pass_rows) {
                        float* p = sm_out + r_hi * 128u;
                        p[c_lo + 0u] = acc2[ni][2]; p[c_lo + 1u] = acc2[ni][3];
                        p[c_hi + 0u] = acc2[ni][6]; p[c_hi + 1u] = acc2[ni][7];
                    }
                }
                __syncthreads();
                emit_epilogue_slice(256u, pass_rows);
                __syncthreads();
            }
        }
    }
}

#define DEFINE_PREFILL(NAME, K_VAL, BM_VAL, IS_DN, F16_VAL, CB_VAL, LB_OCC) \
extern "C" __global__ __launch_bounds__(512, LB_OCC) void NAME( \
    const uint32_t* W, const __half* su_blk, const __half* sv_w, const __half* su_nxt, \
    const uint8_t* A_rot, const float* A_sc, const int32_t* sr, \
    const Exlr8TaskDesc* tasks, const uint32_t* n_tasks, \
    void* out_v, float* out_sc, uint32_t N, uint32_t K_dim, uint32_t top_k, \
    const uint32_t* W_stage, const uint32_t* W_host, uint64_t slab_words, uint64_t mat_offset_words \
) { exlr8_prefill_impl<K_VAL, BM_VAL, IS_DN, F16_VAL, CB_VAL>(W, su_blk, sv_w, su_nxt, A_rot, A_sc, sr, tasks, n_tasks, out_v, out_sc, N, K_dim, top_k, W_stage, W_host, slab_words, mat_offset_words); }

DEFINE_PREFILL(exlr8_prefill_up_k2_bm64_f16acc,        2,  64u, false, true,  CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm64_f32acc,        2,  64u, false, false, CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm128_f16acc,       2, 128u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm128_f32acc,       2, 128u, false, false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm256_f16acc,       2, 256u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm256_f32acc,       2, 256u, false, false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm320_f16acc,       2, 320u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k2_bm320_f32acc,       2, 320u, false, false, CB_MUL1, 1)

DEFINE_PREFILL(exlr8_prefill_down_k2_bm64_f16acc,      2,  64u, true,  true,  CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm64_f32acc,      2,  64u, true,  false, CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm128_f16acc,     2, 128u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm128_f32acc,     2, 128u, true,  false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm256_f16acc,     2, 256u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm256_f32acc,     2, 256u, true,  false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm320_f16acc,     2, 320u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k2_bm320_f32acc,     2, 320u, true,  false, CB_MUL1, 1)

DEFINE_PREFILL(exlr8_prefill_up_k3_bm64_f16acc,        3,  64u, false, true,  CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm64_f32acc,        3,  64u, false, false, CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm128_f16acc,       3, 128u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm128_f32acc,       3, 128u, false, false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm256_f16acc,       3, 256u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm256_f32acc,       3, 256u, false, false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm320_f16acc,       3, 320u, false, true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_up_k3_bm320_f32acc,       3, 320u, false, false, CB_MUL1, 1)

DEFINE_PREFILL(exlr8_prefill_down_k3_bm64_f16acc,      3,  64u, true,  true,  CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm64_f32acc,      3,  64u, true,  false, CB_MUL1, 2)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm128_f16acc,     3, 128u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm128_f32acc,     3, 128u, true,  false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm256_f16acc,     3, 256u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm256_f32acc,     3, 256u, true,  false, CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm320_f16acc,     3, 320u, true,  true,  CB_MUL1, 1)
DEFINE_PREFILL(exlr8_prefill_down_k3_bm320_f32acc,     3, 320u, true,  false, CB_MUL1, 1)

DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm64_f16acc,    2,  64u, false, true,  CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm64_f32acc,    2,  64u, false, false, CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm128_f16acc,   2, 128u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm128_f32acc,   2, 128u, false, false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm256_f16acc,   2, 256u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm256_f32acc,   2, 256u, false, false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm320_f16acc,   2, 320u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k2_bm320_f32acc,   2, 320u, false, false, CB_MCG,  1)

DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm64_f16acc,  2,  64u, true,  true,  CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm64_f32acc,  2,  64u, true,  false, CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm128_f16acc, 2, 128u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm128_f32acc, 2, 128u, true,  false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm256_f16acc, 2, 256u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm256_f32acc, 2, 256u, true,  false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm320_f16acc, 2, 320u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k2_bm320_f32acc, 2, 320u, true,  false, CB_MCG,  1)

DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm64_f16acc,    3,  64u, false, true,  CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm64_f32acc,    3,  64u, false, false, CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm128_f16acc,   3, 128u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm128_f32acc,   3, 128u, false, false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm256_f16acc,   3, 256u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm256_f32acc,   3, 256u, false, false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm320_f16acc,   3, 320u, false, true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_up_mcg_k3_bm320_f32acc,   3, 320u, false, false, CB_MCG,  1)

DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm64_f16acc,  3,  64u, true,  true,  CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm64_f32acc,  3,  64u, true,  false, CB_MCG,  2)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm128_f16acc, 3, 128u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm128_f32acc, 3, 128u, true,  false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm256_f16acc, 3, 256u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm256_f32acc, 3, 256u, true,  false, CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm320_f16acc, 3, 320u, true,  true,  CB_MCG,  1)
DEFINE_PREFILL(exlr8_prefill_down_mcg_k3_bm320_f32acc, 3, 320u, true,  false, CB_MCG,  1)
#undef DEFINE_PREFILL
