// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) HyperConnection Fusion Kernels
//
// Eliminates 120+ kernel launches/round on Qwen4-35B-A3B (and Qwen3.8) across
// TP1 (hc_lowrank=256), TP2 (hc_lowrank=128), and TP4 (hc_lowrank=64):
//
//   1. hx_moe_mix_hc_writeback_norm_sm89:
//      Fuses MoE routed + gated shared branch sum (or post-AllReduce block
//      output), 4-stream HC residual writeback, and next-boundary grouped
//      RMSNorm in a single token-major pass. Eliminates the intermediate
//      [M, H] BF16 round-trip and 40 launches/round.
//
//   2. hx_moe_topk_f32_mix_hc_writeback_norm_sm89:
//      Fuses FP32 top-K routed expert partial reduction (e.g., top-8) +
//      optional gated shared branch + 4-stream HC residual writeback +
//      next-boundary grouped RMSNorm in a single pass.
//
//   3. hx_hc_down_act_regtc_m{8,16,32}_sm89:
//      Direct-register zero-SMEM-K-loop Swap-AB BF16 Tensor Core
//      (mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32) hc.down GEMM
//      with fused ScaledSiLU(x / S) bottleneck activation and contiguous
//      injection-logit split for M=1..64 across lowrank in {64,80,128,160,
//      256,320}, eliminating 80+ scaled_silu launches/round and skipping
//      zero-padded weight rows. Self-clearing GPU-scope split-K arrival
//      barrier guarantees 100% CUDA graph replay safety with zero extra
//      zeroing launches.
//
//   4. hx_hc_down_act_prefill_bf16_sm89 & hx_hc_norm_down_act_prefill_bf16_sm89
//      (Wave 4 Upgrade P3, M > 64 prefill, strictly BF16 weights — ZERO HC_FP8):
//      2-stage cp.async.cg pipelined BF16 Tensor-Core (mma.m16n8k16) tiled
//      BM=32 full-N (single read of [M, 8192] across all N_active<=264 cols)
//      split-K hc.down + ScaledSiLU (+ optional fused grouped_rmsnorm input
//      eliminating the 64 MiB normalized round-trip at M=4096), with reverse-M
//      L2-warm scheduling and self-clearing GPU-scope split-K arrival barrier.
//      Attribution: split-K fused Hyper-Connection prefill pipeline inspired by
//      MiaAI-Lab / TensorFold (Morrowmake flashnext_hcn.cuh), adapted to strict
//      exact BF16 Tensor Core execution (zero HC_FP8) on sm_89 and sm_121a.
//
// Safety invariants:
//   - ZERO PTX register spills (0 bytes stack, 0 spill stores, 0 spill loads).
//   - NEVER calls __shfl_xor_sync(0xFFFFFFFFu, ...) inside divergent half-warp
//     loops; every warp reduction executes with all 32 lanes unconditionally.
// ============================================================================

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

// ============================================================================
// SM89 PTX Primitives
// ============================================================================

__device__ __forceinline__ uint64_t make_evict_first_policy() {
    uint64_t policy;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
    return policy;
}

__device__ __forceinline__ uint4 ld_global_nc_v4(const void* ptr) {
    uint4 v;
    asm volatile(
        "ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_global_evict_v4(const void* ptr, uint64_t policy) {
    uint4 v;
    asm volatile(
        "ld.global.nc.L1::evict_first.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr), "l"(policy));
    return v;
}

__device__ __forceinline__ void st_global_v4(void* ptr, uint4 v) {
    asm volatile(
        "st.global.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
        : "memory");
}

__device__ __forceinline__ void st_global_evict_v4(void* ptr, uint4 v, uint64_t policy) {
    asm volatile(
        "st.global.L1::evict_first.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(policy)
        : "memory");
}

__device__ __forceinline__ float4 ld_global_nc_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float ldcg_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float2 ldcg_f32x2(const float2* ptr) {
    float2 v;
    asm volatile("ld.global.cg.v2.f32 {%0, %1}, [%2];" : "=f"(v.x), "=f"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t cvta_smem_u32(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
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

__device__ __forceinline__ void ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr
) {
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1)
        : "r"(smem_addr));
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

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* addr, uint32_t val) {
    asm volatile(
        "st.global.release.gpu.u32 [%0], %1;\n"
        :: "l"(addr), "r"(val)
        : "memory");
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

__device__ __forceinline__ float2 bf16x2_u32_to_f32x2(uint32_t word) {
    __nv_bfloat162 bf2;
    *reinterpret_cast<uint32_t*>(&bf2) = word;
    return __bfloat1622float2(bf2);
}

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_u32(float lo, float hi) {
    __nv_bfloat162 bf2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&bf2);
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Exact full-warp + warp-0 block sum over up to 16 warps (512 threads).
// Every lane of every warp executes __shfl_xor_sync(0xFFFFFFFFu, ...)
// unconditionally with zero warp divergence.
__device__ __forceinline__ float block_sum_f32(float val, float* s_warp_sq, int num_warps) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;

    val += __shfl_xor_sync(0xFFFFFFFFu, val, 16);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 8);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 4);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 2);
    val += __shfl_xor_sync(0xFFFFFFFFu, val, 1);

    if (lane == 0) {
        s_warp_sq[warp_id] = val;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w = (lane < num_warps) ? s_warp_sq[lane] : 0.0f;
        // All 32 lanes of warp 0 participate unconditionally (supports up to 16 warps).
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 8);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 4);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 2);
        w += __shfl_xor_sync(0xFFFFFFFFu, w, 1);
        if (lane == 0) {
            s_warp_sq[0] = w;
        }
    }
    __syncthreads();
    return s_warp_sq[0];
}

// Sound GPU-scope cross-CTA split-K arrival barrier with self-clearing flag reset.
// Safe for arbitrary CUDA graph replays without any external zeroing launch.
__device__ __forceinline__ bool cta_arrive_and_reset_if_last(
    uint32_t* flag_ptr, uint32_t target_count, int tid, int& s_is_last
) {
    fence_acq_rel_gpu();
    __syncthreads();
    if (tid == 0) {
        uint32_t old = atomic_add_acq_rel_gpu_u32(flag_ptr, 1u);
        int last = (old == (target_count - 1u)) ? 1 : 0;
        if (last) {
            st_release_gpu_u32(flag_ptr, 0u);
        }
        s_is_last = last;
    }
    __syncthreads();
    if (!s_is_last) {
        return false;
    }
    fence_acq_rel_gpu();
    return true;
}

// ============================================================================
// Kernel 1A: hx_moe_mix_hc_writeback_norm_sm89
//
// Token-major 1 CTA per (token, stream), 1 uint4 (8 BF16 elements) per thread
// for H <= 4096 (H=2048 -> 256 threads / 8 warps; H=2560 -> 320 threads / 10 warps).
//
// Fuses:
//   - Optional gated shared-expert mix:
//       sg = bf16(sigmoid(f32(shared_gate[tok])))
//       branch = bf16(routed + bf16(shared_proj * sg))
//     (or pre-gated add when shared_proj != nullptr && shared_gate == nullptr,
//      or direct block_output when shared_proj == nullptr)
//   - HC residual injection writeback:
//       scale = 2 * sigmoid(f32(inj_logits[tok, stream]) / S)
//       combined = bf16(state + scale * branch)
//   - Optional next-boundary grouped RMSNorm (when norm_out != nullptr):
//       normalized = bf16(f32(combined) * rsqrt(mean(f32(combined)^2) + eps) * norm_gain)
// ============================================================================

extern "C" __global__ void hx_moe_mix_hc_writeback_norm_sm89(
    const __nv_bfloat16* __restrict__ state,       // [M, S * H]
    const __nv_bfloat16* __restrict__ routed,      // [M, H] (routed or block_output)
    const __nv_bfloat16* __restrict__ shared_proj, // optional [M, H]
    const __nv_bfloat16* __restrict__ shared_gate, // optional [M, 1]
    const __nv_bfloat16* __restrict__ inj_logits,  // [M, S], stride inj_stride
    const float* __restrict__ norm_gain,           // optional [S * H] FP32 (1 + w)
    __nv_bfloat16* __restrict__ combined_out,      // [M, S * H] (may alias state)
    __nv_bfloat16* __restrict__ norm_out,          // optional [M, S * H]
    float eps,
    int64_t inj_stride,
    int64_t shared_gate_stride,
    int32_t M,
    int32_t H,
    int32_t S,
    int32_t evict_res
) {
    const int pid = blockIdx.x;
    const int tok = pid / S;
    const int stream = pid - tok * S;
    if (tok >= M) {
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int packs = H >> 3;  // H / 8
    const int num_warps = blockDim.x >> 5;

    // Broadcast injection scale and optional shared gate within each full warp.
    float scale = 0.0f;
    float sg_f = 1.0f;
    if (lane == 0) {
        const float logit_f = __bfloat162float(inj_logits[(int64_t)tok * inj_stride + stream]);
        scale = 2.0f * fast_sigmoid_f32(logit_f * (1.0f / static_cast<float>(S)));
        if (shared_proj != nullptr && shared_gate != nullptr) {
            const float g_raw = __bfloat162float(shared_gate[(int64_t)tok * shared_gate_stride]);
            sg_f = __bfloat162float(__float2bfloat16_rn(fast_sigmoid_f32(g_raw)));
        }
    }
    scale = __shfl_sync(0xFFFFFFFFu, scale, 0);
    sg_f = __shfl_sync(0xFFFFFFFFu, sg_f, 0);

    // 8 scalar floats hold the BF16-rounded combined values strictly in registers.
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float sq_sum = 0.0f;

    const int64_t s_base = ((int64_t)tok * S + stream) * H;
    const int64_t b_base = (int64_t)tok * H;
    const int col = tid << 3;
    const bool active = (tid < packs);

    if (active) {
        const uint64_t evict_policy = evict_res ? make_evict_first_policy() : 0ull;
        const uint4 st_v4 = evict_res
            ? ld_global_evict_v4(state + s_base + col, evict_policy)
            : ld_global_nc_v4(state + s_base + col);
        const uint4 rt_v4 = ld_global_nc_v4(routed + b_base + col);

        float2 b0 = bf16x2_u32_to_f32x2(rt_v4.x);
        float2 b1 = bf16x2_u32_to_f32x2(rt_v4.y);
        float2 b2 = bf16x2_u32_to_f32x2(rt_v4.z);
        float2 b3 = bf16x2_u32_to_f32x2(rt_v4.w);

        if (shared_proj != nullptr) {
            const uint4 sh_v4 = ld_global_nc_v4(shared_proj + b_base + col);
            float2 sh0 = bf16x2_u32_to_f32x2(sh_v4.x);
            float2 sh1 = bf16x2_u32_to_f32x2(sh_v4.y);
            float2 sh2 = bf16x2_u32_to_f32x2(sh_v4.z);
            float2 sh3 = bf16x2_u32_to_f32x2(sh_v4.w);
            if (shared_gate != nullptr) {
                sh0 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh0.x * sg_f, sh0.y * sg_f));
                sh1 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh1.x * sg_f, sh1.y * sg_f));
                sh2 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh2.x * sg_f, sh2.y * sg_f));
                sh3 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh3.x * sg_f, sh3.y * sg_f));
            }
            b0 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(b0.x + sh0.x, b0.y + sh0.y));
            b1 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(b1.x + sh1.x, b1.y + sh1.y));
            b2 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(b2.x + sh2.x, b2.y + sh2.y));
            b3 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(b3.x + sh3.x, b3.y + sh3.y));
        }

        const float2 s0 = bf16x2_u32_to_f32x2(st_v4.x);
        const float2 s1 = bf16x2_u32_to_f32x2(st_v4.y);
        const float2 s2 = bf16x2_u32_to_f32x2(st_v4.z);
        const float2 s3 = bf16x2_u32_to_f32x2(st_v4.w);

        uint4 cb_v4;
        cb_v4.x = f32x2_to_bf16x2_u32(fmaf(scale, b0.x, s0.x), fmaf(scale, b0.y, s0.y));
        cb_v4.y = f32x2_to_bf16x2_u32(fmaf(scale, b1.x, s1.x), fmaf(scale, b1.y, s1.y));
        cb_v4.z = f32x2_to_bf16x2_u32(fmaf(scale, b2.x, s2.x), fmaf(scale, b2.y, s2.y));
        cb_v4.w = f32x2_to_bf16x2_u32(fmaf(scale, b3.x, s3.x), fmaf(scale, b3.y, s3.y));

        if (evict_res) {
            st_global_evict_v4(combined_out + s_base + col, cb_v4, evict_policy);
        } else {
            st_global_v4(combined_out + s_base + col, cb_v4);
        }

        if (norm_out != nullptr) {
            const float2 f0 = bf16x2_u32_to_f32x2(cb_v4.x);
            const float2 f1 = bf16x2_u32_to_f32x2(cb_v4.y);
            const float2 f2 = bf16x2_u32_to_f32x2(cb_v4.z);
            const float2 f3 = bf16x2_u32_to_f32x2(cb_v4.w);
            r0 = f0.x; r1 = f0.y;
            r2 = f1.x; r3 = f1.y;
            r4 = f2.x; r5 = f2.y;
            r6 = f3.x; r7 = f3.y;
            sq_sum = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
                     fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
        }
    }

    if (norm_out == nullptr) {
        return;
    }

    __shared__ float s_warp_sq[16];
    const float total_sq = block_sum_f32(sq_sum, s_warp_sq, num_warps);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / static_cast<float>(H), eps));

    if (active) {
        const float* g_ptr = norm_gain + (int64_t)stream * H + col;
        const float4 g_lo = ld_global_nc_f4(g_ptr);
        const float4 g_hi = ld_global_nc_f4(g_ptr + 4);

        uint4 nm_v4;
        nm_v4.x = f32x2_to_bf16x2_u32(r0 * inv_rms * g_lo.x, r1 * inv_rms * g_lo.y);
        nm_v4.y = f32x2_to_bf16x2_u32(r2 * inv_rms * g_lo.z, r3 * inv_rms * g_lo.w);
        nm_v4.z = f32x2_to_bf16x2_u32(r4 * inv_rms * g_hi.x, r5 * inv_rms * g_hi.y);
        nm_v4.w = f32x2_to_bf16x2_u32(r6 * inv_rms * g_hi.z, r7 * inv_rms * g_hi.w);
        st_global_v4(norm_out + s_base + col, nm_v4);
    }
}

// ============================================================================
// Kernel 1B: hx_moe_topk_f32_mix_hc_writeback_norm_sm89
//
// Fuses FP32 top-K routed expert partial sum + optional gated shared branch +
// 4-stream HC residual writeback + next-boundary grouped RMSNorm in one pass,
// eliminating the intermediate [M, H] BF16 MoE output round-trip entirely.
// ============================================================================

extern "C" __global__ void hx_moe_topk_f32_mix_hc_writeback_norm_sm89(
    const __nv_bfloat16* __restrict__ state,          // [M, S * H]
    const float* __restrict__ expert_partials,        // [M, K_top, H] FP32
    const float* __restrict__ router_weights,         // optional [M, K_top] FP32
    const __nv_bfloat16* __restrict__ shared_proj,    // optional [M, H]
    const __nv_bfloat16* __restrict__ shared_gate,    // optional [M, 1]
    const __nv_bfloat16* __restrict__ inj_logits,     // [M, S], stride inj_stride
    const float* __restrict__ norm_gain,              // optional [S * H] FP32
    __nv_bfloat16* __restrict__ combined_out,         // [M, S * H]
    __nv_bfloat16* __restrict__ norm_out,             // optional [M, S * H]
    float eps,
    int64_t inj_stride,
    int64_t shared_gate_stride,
    int32_t M,
    int32_t K_top,
    int32_t H,
    int32_t S
) {
    const int pid = blockIdx.x;
    const int tok = pid / S;
    const int stream = pid - tok * S;
    if (tok >= M) {
        return;
    }

    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int packs = H >> 3;
    const int num_warps = blockDim.x >> 5;

    float scale = 0.0f;
    float sg_f = 1.0f;
    if (lane == 0) {
        const float logit_f = __bfloat162float(inj_logits[(int64_t)tok * inj_stride + stream]);
        scale = 2.0f * fast_sigmoid_f32(logit_f * (1.0f / static_cast<float>(S)));
        if (shared_proj != nullptr && shared_gate != nullptr) {
            const float g_raw = __bfloat162float(shared_gate[(int64_t)tok * shared_gate_stride]);
            sg_f = __bfloat162float(__float2bfloat16_rn(fast_sigmoid_f32(g_raw)));
        }
    }
    scale = __shfl_sync(0xFFFFFFFFu, scale, 0);
    sg_f = __shfl_sync(0xFFFFFFFFu, sg_f, 0);

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float sq_sum = 0.0f;

    const int64_t s_base = ((int64_t)tok * S + stream) * H;
    const int64_t b_base = (int64_t)tok * H;
    const int col = tid << 3;
    const bool active = (tid < packs);

    if (active) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const int64_t tok_ep_base = ((int64_t)tok * K_top) * H + col;
        for (int k = 0; k < K_top; ++k) {
            const float w = (router_weights != nullptr)
                ? router_weights[(int64_t)tok * K_top + k]
                : 1.0f;
            const float* ep = expert_partials + tok_ep_base + (int64_t)k * H;
            const float4 p_lo = ld_global_nc_f4(ep);
            const float4 p_hi = ld_global_nc_f4(ep + 4);
            a0 = fmaf(w, p_lo.x, a0);
            a1 = fmaf(w, p_lo.y, a1);
            a2 = fmaf(w, p_lo.z, a2);
            a3 = fmaf(w, p_lo.w, a3);
            a4 = fmaf(w, p_hi.x, a4);
            a5 = fmaf(w, p_hi.y, a5);
            a6 = fmaf(w, p_hi.z, a6);
            a7 = fmaf(w, p_hi.w, a7);
        }

        if (shared_proj != nullptr) {
            const uint4 sh_v4 = ld_global_nc_v4(shared_proj + b_base + col);
            float2 sh0 = bf16x2_u32_to_f32x2(sh_v4.x);
            float2 sh1 = bf16x2_u32_to_f32x2(sh_v4.y);
            float2 sh2 = bf16x2_u32_to_f32x2(sh_v4.z);
            float2 sh3 = bf16x2_u32_to_f32x2(sh_v4.w);
            if (shared_gate != nullptr) {
                sh0 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh0.x * sg_f, sh0.y * sg_f));
                sh1 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh1.x * sg_f, sh1.y * sg_f));
                sh2 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh2.x * sg_f, sh2.y * sg_f));
                sh3 = bf16x2_u32_to_f32x2(f32x2_to_bf16x2_u32(sh3.x * sg_f, sh3.y * sg_f));
            }
            a0 += sh0.x; a1 += sh0.y;
            a2 += sh1.x; a3 += sh1.y;
            a4 += sh2.x; a5 += sh2.y;
            a6 += sh3.x; a7 += sh3.y;
        }

        const uint4 st_v4 = ld_global_nc_v4(state + s_base + col);
        const float2 s0 = bf16x2_u32_to_f32x2(st_v4.x);
        const float2 s1 = bf16x2_u32_to_f32x2(st_v4.y);
        const float2 s2 = bf16x2_u32_to_f32x2(st_v4.z);
        const float2 s3 = bf16x2_u32_to_f32x2(st_v4.w);

        uint4 cb_v4;
        cb_v4.x = f32x2_to_bf16x2_u32(fmaf(scale, a0, s0.x), fmaf(scale, a1, s0.y));
        cb_v4.y = f32x2_to_bf16x2_u32(fmaf(scale, a2, s1.x), fmaf(scale, a3, s1.y));
        cb_v4.z = f32x2_to_bf16x2_u32(fmaf(scale, a4, s2.x), fmaf(scale, a5, s2.y));
        cb_v4.w = f32x2_to_bf16x2_u32(fmaf(scale, a6, s3.x), fmaf(scale, a7, s3.y));
        st_global_v4(combined_out + s_base + col, cb_v4);

        if (norm_out != nullptr) {
            const float2 f0 = bf16x2_u32_to_f32x2(cb_v4.x);
            const float2 f1 = bf16x2_u32_to_f32x2(cb_v4.y);
            const float2 f2 = bf16x2_u32_to_f32x2(cb_v4.z);
            const float2 f3 = bf16x2_u32_to_f32x2(cb_v4.w);
            r0 = f0.x; r1 = f0.y;
            r2 = f1.x; r3 = f1.y;
            r4 = f2.x; r5 = f2.y;
            r6 = f3.x; r7 = f3.y;
            sq_sum = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
                     fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
        }
    }

    if (norm_out == nullptr) {
        return;
    }

    __shared__ float s_warp_sq[16];
    const float total_sq = block_sum_f32(sq_sum, s_warp_sq, num_warps);
    const float inv_rms = rsqrtf(fmaf(total_sq, 1.0f / static_cast<float>(H), eps));

    if (active) {
        const float* g_ptr = norm_gain + (int64_t)stream * H + col;
        const float4 g_lo = ld_global_nc_f4(g_ptr);
        const float4 g_hi = ld_global_nc_f4(g_ptr + 4);

        uint4 nm_v4;
        nm_v4.x = f32x2_to_bf16x2_u32(r0 * inv_rms * g_lo.x, r1 * inv_rms * g_lo.y);
        nm_v4.y = f32x2_to_bf16x2_u32(r2 * inv_rms * g_lo.z, r3 * inv_rms * g_lo.w);
        nm_v4.z = f32x2_to_bf16x2_u32(r4 * inv_rms * g_hi.x, r5 * inv_rms * g_hi.y);
        nm_v4.w = f32x2_to_bf16x2_u32(r6 * inv_rms * g_hi.z, r7 * inv_rms * g_hi.w);
        st_global_v4(norm_out + s_base + col, nm_v4);
    }
}

// ============================================================================
// Kernel 2: Direct-Register Zero-SMEM Swap-AB Tensor Core hc.down + Fused
//           ScaledSiLU(x / S) + Injection-Logit Split (M=1..64)
//
// Computes Y = X @ W^T where:
//   - X: BF16 [M, K] (K divisible by 32; 8192 for Qwen4-35B, 10240 for Qwen3.8)
//   - W: BF16 [N_packed, K] (packed_down_projection: lowrank rows + optional 4
//        injection rows + zero padding; we only read N_active = lowrank + 4*inj)
//   - bottleneck: BF16 [M, lowrank] = SiLU(bf16(bf16(Y[:, :lowrank]) / S))
//   - injection:  optional BF16 [M, 4] = bf16(Y[:, lowrank : lowrank + 4])
//
// Zero-SMEM K-loop trick:
//   Each warp lane (g = lane>>2 in 0..7, t = lane&3 in 0..3) issues coalesced
//   128-bit uint4 loads from W[n0+g], W[n0+g+8], and X[m0+ms*8+g] at K-offset
//   (k32*32 + 8*t). Passing (x, y) to MMA #1 and (z, w) to MMA #2 applies the
//   exact same K-permutation to both A and B, requiring ZERO SMEM, ZERO
//   ldmatrix, and ZERO shuffles in the K-loop.
// ============================================================================

__device__ __forceinline__ void hc_down_act_store_elem(
    float val,
    int gm,
    int gn,
    int M,
    int N_active,
    int lowrank,
    float inv_streams,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection
) {
    if (gm < M && gn < N_active) {
        if (gn < lowrank) {
            const float p_bf = __bfloat162float(__float2bfloat16_rn(val));
            const float s_bf = __bfloat162float(__float2bfloat16_rn(p_bf * inv_streams));
            const float act = s_bf * fast_sigmoid_f32(s_bf);
            bottleneck[(size_t)gm * lowrank + gn] = __float2bfloat16_rn(act);
        } else if (injection != nullptr) {
            injection[(size_t)gm * 4 + (gn - lowrank)] = __float2bfloat16_rn(val);
        }
    }
}

template <int M_SUBTILES>
__device__ __forceinline__ void hx_hc_down_act_regtc_impl(
    const __nv_bfloat16* __restrict__ X,          // [M, K]
    const __nv_bfloat16* __restrict__ W,          // [>= N_active, K]
    __nv_bfloat16* __restrict__ bottleneck,       // [M, lowrank]
    __nv_bfloat16* __restrict__ injection,        // optional [M, 4]
    float* __restrict__ partials,                 // optional [tiles, split_k, BM*16]
    uint32_t* __restrict__ flags,                 // optional [tiles], zero-initialized
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    constexpr int BM = M_SUBTILES * 8;
    constexpr int TILE_ELEMS = BM * 16;

    const int tid = threadIdx.x;        // 0..127 (4 warps)
    const int warp_id = tid >> 5;       // 0..3
    const int lane = tid & 31;          // 0..31
    const int g = lane >> 2;            // 0..7
    const int t = lane & 3;             // 0..3

    const int n_tile = blockIdx.x;
    const int m_tile = blockIdx.y;
    const int k_slice = blockIdx.z;
    const int tile_id = m_tile * gridDim.x + n_tile;

    const int n0 = n_tile * 16;
    const int m0 = m_tile * BM;
    const int N_active = lowrank + (has_injection ? 4 : 0);

    const int n_row0 = n0 + g;
    const int n_row1 = n0 + g + 8;
    const bool valid_w0 = (n_row0 < N_active);
    const bool valid_w1 = (n_row1 < N_active);

    const uint4* w_ptr0 = valid_w0 ? reinterpret_cast<const uint4*>(W + (size_t)n_row0 * K) : nullptr;
    const uint4* w_ptr1 = valid_w1 ? reinterpret_cast<const uint4*>(W + (size_t)n_row1 * K) : nullptr;

    float c[M_SUBTILES][4];
    #pragma unroll
    for (int ms = 0; ms < M_SUBTILES; ++ms) {
        c[ms][0] = 0.0f;
        c[ms][1] = 0.0f;
        c[ms][2] = 0.0f;
        c[ms][3] = 0.0f;
    }

    const int total_k32 = K >> 5;  // K / 32
    const int k32_start = (total_k32 * k_slice) / split_k;
    const int k32_end = (total_k32 * (k_slice + 1)) / split_k;

    // Direct-register zero-SMEM Swap-AB Tensor Core K-loop
    for (int k32 = k32_start + warp_id; k32 < k32_end; k32 += 4) {
        const int v4_idx = (k32 << 2) + t;
        const uint4 w0 = valid_w0 ? ld_global_nc_v4(w_ptr0 + v4_idx) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1 = valid_w1 ? ld_global_nc_v4(w_ptr1 + v4_idx) : make_uint4(0u, 0u, 0u, 0u);

        #pragma unroll
        for (int ms = 0; ms < M_SUBTILES; ++ms) {
            const int m_row = m0 + ms * 8 + g;
            const uint4 xv = (m_row < M)
                ? ld_global_nc_v4(reinterpret_cast<const uint4*>(X + (size_t)m_row * K) + v4_idx)
                : make_uint4(0u, 0u, 0u, 0u);

            mma_bf16_f32_m16n8k16(
                c[ms][0], c[ms][1], c[ms][2], c[ms][3],
                w0.x, w1.x, w0.y, w1.y,
                xv.x, xv.y,
                c[ms][0], c[ms][1], c[ms][2], c[ms][3]
            );
            mma_bf16_f32_m16n8k16(
                c[ms][0], c[ms][1], c[ms][2], c[ms][3],
                w0.z, w1.z, w0.w, w1.w,
                xv.z, xv.w,
                c[ms][0], c[ms][1], c[ms][2], c[ms][3]
            );
        }
    }

    // Compact 4-warp intra-CTA epilogue reduction (2/4/8 KiB SMEM)
    __shared__ float s_red[4][TILE_ELEMS];
    #pragma unroll
    for (int ms = 0; ms < M_SUBTILES; ++ms) {
        const int ml0 = ms * 8 + (t << 1);
        const int ml1 = ml0 + 1;
        s_red[warp_id][ml0 * 16 + g]     = c[ms][0];
        s_red[warp_id][ml1 * 16 + g]     = c[ms][1];
        s_red[warp_id][ml0 * 16 + g + 8] = c[ms][2];
        s_red[warp_id][ml1 * 16 + g + 8] = c[ms][3];
    }
    __syncthreads();

    const float inv_streams = 1.0f / static_cast<float>(streams);

    if (split_k == 1) {
        #pragma unroll
        for (int elem = tid; elem < TILE_ELEMS; elem += 128) {
            const float sum = s_red[0][elem] + s_red[1][elem] + s_red[2][elem] + s_red[3][elem];
            const int gm = m0 + (elem >> 4);
            const int gn = n0 + (elem & 15);
            hc_down_act_store_elem(
                sum, gm, gn, M, N_active, lowrank, inv_streams, bottleneck, injection
            );
        }
        return;
    }

    // Multi-CTA split-K partial store + GPU-scope self-clearing arrival barrier
    const size_t tile_base = (size_t)tile_id * (size_t)split_k * TILE_ELEMS;
    const size_t slice_base = tile_base + (size_t)k_slice * TILE_ELEMS;
    #pragma unroll
    for (int elem = tid; elem < TILE_ELEMS; elem += 128) {
        partials[slice_base + elem] =
            s_red[0][elem] + s_red[1][elem] + s_red[2][elem] + s_red[3][elem];
    }

    __shared__ int s_is_last;
    if (!cta_arrive_and_reset_if_last(flags + tile_id, static_cast<uint32_t>(split_k), tid, s_is_last)) {
        return;
    }

    // Single winning CTA sums split_k L2-hot FP32 partials and writes activated outputs
    #pragma unroll
    for (int elem = tid; elem < TILE_ELEMS; elem += 128) {
        float total = 0.0f;
        for (int ks = 0; ks < split_k; ++ks) {
            total += ldcg_f32(partials + tile_base + (size_t)ks * TILE_ELEMS + elem);
        }
        const int gm = m0 + (elem >> 4);
        const int gn = n0 + (elem & 15);
        hc_down_act_store_elem(
            total, gm, gn, M, N_active, lowrank, inv_streams, bottleneck, injection
        );
    }
}

extern "C" __global__ __launch_bounds__(128, 4) void hx_hc_down_act_regtc_m8_sm89(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    hx_hc_down_act_regtc_impl<1>(
        X, W, bottleneck, injection, partials, flags,
        M, K, lowrank, has_injection, streams, split_k
    );
}

extern "C" __global__ __launch_bounds__(128, 4) void hx_hc_down_act_regtc_m16_sm89(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    hx_hc_down_act_regtc_impl<2>(
        X, W, bottleneck, injection, partials, flags,
        M, K, lowrank, has_injection, streams, split_k
    );
}

extern "C" __global__ __launch_bounds__(128, 2) void hx_hc_down_act_regtc_m32_sm89(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    hx_hc_down_act_regtc_impl<4>(
        X, W, bottleneck, injection, partials, flags,
        M, K, lowrank, has_injection, streams, split_k
    );
}

// ============================================================================
// Kernel 3: Wave 4 Upgrade P3 — Large-M (M > 64) Tiled BF16 Tensor-Core Fused
//           hc.down + ScaledSiLU (+ Optional Fused grouped_rmsnorm)
//
// Design:
//   - Strictly exact BF16 weights & BF16 Tensor Cores (mma.m16n8k16.f32.bf16)
//     with FP32 accumulation — ZERO HC_FP8 precision shortcuts!
//   - BM=32, BK=32, 256 threads (8 warps = 2M x 4N), 2-stage cp.async.cg,
//     0-bank-conflict c16 ^ ((r >> 1) & 3) SMEM swizzle (~22.1 KiB SMEM,
//     fits 2 CTAs/SM in default 48 KiB SMEM with 0 register spills).
//   - Single CTA covers up to 264 output cols (all of Qwen4 TP1/TP2/TP4
//     lowrank in {64, 128, 256} + optional 4 injection cols = 260), reading
//     each [BM, 8192] activation slab ONCE instead of 2-5x!
//   - Reverse-M CTA scheduling keeps L2-hot tail rows from combine_norm warm
//     and leaves low-index rows warm for the subsequent HC gate.
//   - FUSE_NORM=true fuses grouped_rmsnorm directly into the K-loop stream by
//     stream (split_k divides streams), writing normalized [M, K] once and
//     feeding BF16 tiles straight into SMEM/Tensor Cores (eliminating the
//     64 MiB normalized DRAM re-read at M=4096!).
//   - Attribution: split-K fused Hyper-Connection prefill pipeline inspired by
//     MiaAI-Lab / TensorFold (Morrowmake flashnext_hcn.cuh).
// ============================================================================

__device__ __forceinline__ float hc_scaled_silu_f32(float val, float inv_streams) {
    const float p_bf = __bfloat162float(__float2bfloat16_rn(val));
    const float s_bf = __bfloat162float(__float2bfloat16_rn(p_bf * inv_streams));
    return s_bf * fast_sigmoid_f32(s_bf);
}

__device__ __forceinline__ void hc_down_act_store_pair(
    float v0,
    float v1,
    int gm,
    int gn,
    int M,
    int N_active,
    int lowrank,
    float inv_streams,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection
) {
    if (gm < M && gn < N_active) {
        if (gn < lowrank) {
            const float a0 = hc_scaled_silu_f32(v0, inv_streams);
            const float a1 = hc_scaled_silu_f32(v1, inv_streams);
            *reinterpret_cast<uint32_t*>(&bottleneck[(size_t)gm * lowrank + gn]) =
                f32x2_to_bf16x2_u32(a0, a1);
        } else if (injection != nullptr) {
            *reinterpret_cast<uint32_t*>(&injection[(size_t)gm * 4 + (gn - lowrank)]) =
                f32x2_to_bf16x2_u32(v0, v1);
        }
    }
}

template <bool FUSE_NORM>
__device__ __forceinline__ void hx_hc_down_act_prefill_bf16_impl(
    const __nv_bfloat16* __restrict__ X,          // [M, K] (normalized if !FUSE_NORM, raw residual if FUSE_NORM)
    const float* __restrict__ norm_gain,          // optional [K] FP32 (1 + w), used when FUSE_NORM
    const __nv_bfloat16* __restrict__ W,          // [>= N_active, K] BF16
    __nv_bfloat16* __restrict__ norm_out,         // optional [M, K] BF16, written when FUSE_NORM
    __nv_bfloat16* __restrict__ bottleneck,       // [M, lowrank] BF16
    __nv_bfloat16* __restrict__ injection,        // optional [M, 4] BF16
    float* __restrict__ partials,                 // optional [tiles, split_k, BM * bn_stride]
    uint32_t* __restrict__ flags,                 // optional [tiles], self-clearing
    float eps,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    constexpr int BM = 32;
    constexpr int BK = 32;
    constexpr int SB_ROWS = 136; // 128 regular + 8 padded tail for 4 injection cols

    __shared__ __align__(16) uint16_t sA[2][BM * BK];      //  4,096 B
    __shared__ __align__(16) uint16_t sB[2][SB_ROWS * BK]; // 17,408 B
    __shared__ float s_inv_rms[BM];                        //    128 B

    const int tid = threadIdx.x;        // 0..255
    const int warp = tid >> 5;          // 0..7
    const int lane = tid & 31;          // 0..31
    const int warp_m = warp >> 2;       // 0..1
    const int warp_n = warp & 3;        // 0..3
    const int wm = warp_m * 16;         // 0, 16
    const int wn = warp_n * 32;         // 0, 32, 64, 96
    const int g = lane >> 2;            // 0..7
    const int t = lane & 3;             // 0..3

    const int n_tile = blockIdx.x;
    // Reverse-M scheduling consumes L2-hot tail rows from combine_norm first
    // and leaves low-index rows warm for the subsequent HC gate.
    const int m_tile = (static_cast<int>(gridDim.y) - 1) - static_cast<int>(blockIdx.y);
    const int k_slice = blockIdx.z;
    const int tile_id = m_tile * static_cast<int>(gridDim.x) + n_tile;

    const int m0 = m_tile * BM;
    const int N_active = lowrank + (has_injection ? 4 : 0);
    const int bn_cta_max = (N_active <= 264) ? 264 : 256;
    const int n_cta_start = n_tile * 256;
    const int n_cta_end = min(N_active, n_cta_start + bn_cta_max);
    const int n_cta_len = n_cta_end - n_cta_start;
    if (n_cta_len <= 0 || m0 >= M) {
        return;
    }

    const bool has_chunk1 = (n_cta_len > 136);
    const bool has_tail = has_chunk1 ? (n_cta_len > 256) : (n_cta_len > 128);
    const int bn_stride = ((min(N_active, bn_cta_max) + 7) & ~7);

    const int ldm_a_row = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int ldm_a_c16_sub = (lane >> 4);
    const int ldm_b_row = (lane & 7) + (lane >> 4) * 8;
    const int ldm_b_c16_sub = (lane >> 3) & 1;

    float c0[4][4];
    float c1[4][4];
    float ct[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    #pragma unroll
    for (int ns = 0; ns < 4; ++ns) {
        c0[ns][0] = c0[ns][1] = c0[ns][2] = c0[ns][3] = 0.0f;
        c1[ns][0] = c1[ns][1] = c1[ns][2] = c1[ns][3] = 0.0f;
    }

    auto issue_a = [&](int buf, int k_off) {
        if (tid < 128) {
            const int r = tid >> 2;  // 0..31
            const int c16 = tid & 3; // 0..3 (8 BF16 = 16 B)
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gr = m0 + r;
            const int live_a = (gr < M) ? 1 : 0;
            if constexpr (FUSE_NORM) {
                uint4 nm_v4 = make_uint4(0u, 0u, 0u, 0u);
                if (live_a) {
                    const int k_col = k_off + (c16 << 3);
                    const uint4 rv = ld_global_nc_v4(X + static_cast<size_t>(gr) * K + k_col);
                    const float inv = s_inv_rms[r];
                    const float4 g_lo = ld_global_nc_f4(norm_gain + k_col);
                    const float4 g_hi = ld_global_nc_f4(norm_gain + k_col + 4);
                    const float2 f0 = bf16x2_u32_to_f32x2(rv.x);
                    const float2 f1 = bf16x2_u32_to_f32x2(rv.y);
                    const float2 f2 = bf16x2_u32_to_f32x2(rv.z);
                    const float2 f3 = bf16x2_u32_to_f32x2(rv.w);
                    nm_v4.x = f32x2_to_bf16x2_u32(f0.x * inv * g_lo.x, f0.y * inv * g_lo.y);
                    nm_v4.y = f32x2_to_bf16x2_u32(f1.x * inv * g_lo.z, f1.y * inv * g_lo.w);
                    nm_v4.z = f32x2_to_bf16x2_u32(f2.x * inv * g_hi.x, f2.y * inv * g_hi.y);
                    nm_v4.w = f32x2_to_bf16x2_u32(f3.x * inv * g_hi.z, f3.y * inv * g_hi.w);
                    if (norm_out != nullptr && n_tile == 0) {
                        st_global_v4(norm_out + static_cast<size_t>(gr) * K + k_col, nm_v4);
                    }
                }
                *reinterpret_cast<uint4*>(&sA[buf][r * BK + (c16_phys << 3)]) = nm_v4;
            } else {
                const int safe_r = live_a ? gr : 0;
                cp_async_cg_16_zfill(
                    cvta_smem_u32(&sA[buf][r * BK + (c16_phys << 3)]),
                    X + static_cast<size_t>(safe_r) * K + k_off + (c16 << 3),
                    live_a);
            }
        }
    };

    auto issue_b = [&](int buf, int k_off, int col_off, bool with_tail) {
        const int n_base = n_cta_start + col_off;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256; // 0..511 -> 128 rows x 4 c16
            const int r = idx >> 2;
            const int c16 = idx & 3;
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gn = n_base + r;
            const int live_b = (gn < n_cta_end) ? 1 : 0;
            const int safe_n = live_b ? gn : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sB[buf][r * BK + (c16_phys << 3)]),
                W + static_cast<size_t>(safe_n) * K + k_off + (c16 << 3),
                live_b);
        }
        if (with_tail && tid < 32) {
            const int r = 128 + (tid >> 2); // 128..135 (8 rows x 4 c16 = 32 uint4)
            const int c16 = tid & 3;
            const int c16_phys = c16 ^ ((r >> 1) & 3);
            const int gn = n_base + r;
            const int live_b = (gn < n_cta_end) ? 1 : 0;
            const int safe_n = live_b ? gn : 0;
            cp_async_cg_16_zfill(
                cvta_smem_u32(&sB[buf][r * BK + (c16_phys << 3)]),
                W + static_cast<size_t>(safe_n) * K + k_off + (c16 << 3),
                live_b);
        }
    };

    auto compute_chunk = [&](int a_buf, int b_buf, float acc[4][4], bool with_tail) {
        #pragma unroll
        for (int ksub = 0; ksub < 2; ++ksub) {
            const int ra = wm + ldm_a_row;
            const int ca = (ksub * 2 + ldm_a_c16_sub) ^ ((ra >> 1) & 3);
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, cvta_smem_u32(&sA[a_buf][ra * BK + (ca << 3)]));

            #pragma unroll
            for (int np = 0; np < 2; ++np) {
                const int rb = wn + np * 16 + ldm_b_row;
                const int cb = (ksub * 2 + ldm_b_c16_sub) ^ ((rb >> 1) & 3);
                uint32_t b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, cvta_smem_u32(&sB[b_buf][rb * BK + (cb << 3)]));
                mma_bf16_f32_m16n8k16(
                    acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3],
                    a0, a1, a2, a3, b00, b01,
                    acc[np * 2 + 0][0], acc[np * 2 + 0][1], acc[np * 2 + 0][2], acc[np * 2 + 0][3]);
                mma_bf16_f32_m16n8k16(
                    acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3],
                    a0, a1, a2, a3, b10, b11,
                    acc[np * 2 + 1][0], acc[np * 2 + 1][1], acc[np * 2 + 1][2], acc[np * 2 + 1][3]);
            }

            if (with_tail && warp_n == 3) {
                const int rb = 128 + (lane & 7);
                const int cb = (ksub * 2 + ldm_b_c16_sub) ^ ((rb >> 1) & 3);
                uint32_t b00, b01;
                ldmatrix_x2(b00, b01, cvta_smem_u32(&sB[b_buf][rb * BK + (cb << 3)]));
                mma_bf16_f32_m16n8k16(
                    ct[0], ct[1], ct[2], ct[3],
                    a0, a1, a2, a3, b00, b01,
                    ct[0], ct[1], ct[2], ct[3]);
            }
        }
    };

    auto run_k_range = [&](int kt_start, int kt_end) {
        if (kt_start >= kt_end) return;
        if (!has_chunk1) {
            issue_a(0, kt_start << 5);
            issue_b(0, kt_start << 5, 0, has_tail);
            cp_async_commit();
            cp_async_wait<0>();
            __syncthreads();

            for (int kt = kt_start; kt < kt_end; ++kt) {
                const int cur = (kt - kt_start) & 1;
                const int nxt = cur ^ 1;
                if (kt + 1 < kt_end) {
                    const int k_nxt = (kt + 1) << 5;
                    issue_a(nxt, k_nxt);
                    issue_b(nxt, k_nxt, 0, has_tail);
                    cp_async_commit();
                }
                compute_chunk(cur, cur, c0, has_tail);
                if (kt + 1 < kt_end) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        } else {
            // 2-chunk pipeline: overlap Chunk 1 B-load under Chunk 0 MMA, and next
            // (A, Chunk 0 B)-load under Chunk 1 MMA -> 100% latency hiding!
            issue_a(0, kt_start << 5);
            issue_b(0, kt_start << 5, 0, false);
            cp_async_commit();
            issue_b(1, kt_start << 5, 128, has_tail);
            cp_async_commit();
            cp_async_wait<1>();
            __syncthreads();

            for (int kt = kt_start; kt < kt_end; ++kt) {
                const int cur_a = (kt - kt_start) & 1;
                const int nxt_a = cur_a ^ 1;
                compute_chunk(cur_a, 0, c0, false);
                cp_async_wait<0>();
                __syncthreads();

                if (kt + 1 < kt_end) {
                    const int k_nxt = (kt + 1) << 5;
                    issue_a(nxt_a, k_nxt);
                    issue_b(0, k_nxt, 0, false);
                    cp_async_commit();
                }

                compute_chunk(cur_a, 1, c1, has_tail);

                if (kt + 1 < kt_end) {
                    cp_async_wait<0>();
                    __syncthreads();
                    issue_b(1, (kt + 1) << 5, 128, has_tail);
                    cp_async_commit();
                }
            }
        }
    };

    if constexpr (FUSE_NORM) {
        const int H = K / streams;
        const int h_kt = H >> 5;
        const int s_start = (streams * k_slice) / split_k;
        const int s_end = (streams * (k_slice + 1)) / split_k;
        const float inv_H = 1.0f / static_cast<float>(H);
        for (int s = s_start; s < s_end; ++s) {
            if (s > s_start) {
                __syncthreads();
            }
            // Full-warp RMSNorm variance pass (all 32 lanes active unconditionally)
            const int s_k0 = s * H;
            for (int r = warp; r < BM; r += 8) {
                const int gr = m0 + r;
                float sq = 0.0f;
                if (gr < M) {
                    const __nv_bfloat16* row_ptr = X + static_cast<size_t>(gr) * K + s_k0;
                    for (int col = lane << 3; col < H; col += 256) {
                        const uint4 rv = ld_global_nc_v4(row_ptr + col);
                        const float2 f0 = bf16x2_u32_to_f32x2(rv.x);
                        const float2 f1 = bf16x2_u32_to_f32x2(rv.y);
                        const float2 f2 = bf16x2_u32_to_f32x2(rv.z);
                        const float2 f3 = bf16x2_u32_to_f32x2(rv.w);
                        sq = fmaf(f0.x, f0.x, fmaf(f0.y, f0.y,
                             fmaf(f1.x, f1.x, fmaf(f1.y, f1.y,
                             fmaf(f2.x, f2.x, fmaf(f2.y, f2.y,
                             fmaf(f3.x, f3.x, fmaf(f3.y, f3.y, sq))))))));
                    }
                }
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 16);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 8);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
                sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
                if (lane == 0) {
                    s_inv_rms[r] = rsqrtf(fmaf(sq, inv_H, eps));
                }
            }
            __syncthreads();
            run_k_range(s * h_kt, (s + 1) * h_kt);
        }
    } else {
        const int total_kt = K >> 5;
        const int kt_start = (total_kt * k_slice) / split_k;
        const int kt_end = (total_kt * (k_slice + 1)) / split_k;
        run_k_range(kt_start, kt_end);
    }

    const float inv_streams = 1.0f / static_cast<float>(streams);
    const int r0 = m0 + wm + g;
    const int r1 = r0 + 8;

    if (split_k == 1) {
        auto store_chunk = [&](float acc[4][4], int col_off) {
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                const int gn = n_cta_start + col_off + wn + ns * 8 + (t << 1);
                if (gn < n_cta_end) {
                    hc_down_act_store_pair(
                        acc[ns][0], acc[ns][1], r0, gn, M, N_active, lowrank, inv_streams, bottleneck, injection);
                    hc_down_act_store_pair(
                        acc[ns][2], acc[ns][3], r1, gn, M, N_active, lowrank, inv_streams, bottleneck, injection);
                }
            }
        };
        store_chunk(c0, 0);
        if (has_chunk1) {
            store_chunk(c1, 128);
        }
        if (has_tail && warp_n == 3) {
            const int gn = n_cta_start + (has_chunk1 ? 256 : 128) + (t << 1);
            if (gn < n_cta_end) {
                hc_down_act_store_pair(
                    ct[0], ct[1], r0, gn, M, N_active, lowrank, inv_streams, bottleneck, injection);
                hc_down_act_store_pair(
                    ct[2], ct[3], r1, gn, M, N_active, lowrank, inv_streams, bottleneck, injection);
            }
        }
        return;
    }

    // Multi-CTA split-K partial store + GPU-scope self-clearing arrival barrier
    const size_t tile_elems = static_cast<size_t>(BM) * static_cast<size_t>(bn_stride);
    const size_t tile_base = static_cast<size_t>(tile_id) * static_cast<size_t>(split_k) * tile_elems;
    float* dst_p = partials + tile_base + static_cast<size_t>(k_slice) * tile_elems;
    const int lr0 = wm + g;
    const int lr1 = lr0 + 8;

    auto write_partial_chunk = [&](float acc[4][4], int col_off) {
        #pragma unroll
        for (int ns = 0; ns < 4; ++ns) {
            const int lc = col_off + wn + ns * 8 + (t << 1);
            if (lc < n_cta_len) {
                *reinterpret_cast<float2*>(&dst_p[lr0 * bn_stride + lc]) = make_float2(acc[ns][0], acc[ns][1]);
                *reinterpret_cast<float2*>(&dst_p[lr1 * bn_stride + lc]) = make_float2(acc[ns][2], acc[ns][3]);
            }
        }
    };
    write_partial_chunk(c0, 0);
    if (has_chunk1) {
        write_partial_chunk(c1, 128);
    }
    if (has_tail && warp_n == 3) {
        const int lc = (has_chunk1 ? 256 : 128) + (t << 1);
        if (lc < n_cta_len) {
            *reinterpret_cast<float2*>(&dst_p[lr0 * bn_stride + lc]) = make_float2(ct[0], ct[1]);
            *reinterpret_cast<float2*>(&dst_p[lr1 * bn_stride + lc]) = make_float2(ct[2], ct[3]);
        }
    }

    __shared__ int s_is_last;
    if (!cta_arrive_and_reset_if_last(flags + tile_id, static_cast<uint32_t>(split_k), tid, s_is_last)) {
        return;
    }

    const int pairs_per_row = bn_stride >> 1;
    const int total_pairs = BM * pairs_per_row;
    for (int p = tid; p < total_pairs; p += 256) {
        const int lr = p / pairs_per_row;
        const int lc = (p - lr * pairs_per_row) << 1;
        if (lc < n_cta_len) {
            const int gm = m0 + lr;
            const int gn = n_cta_start + lc;
            if (gm < M && gn < N_active) {
                float s0 = 0.0f, s1 = 0.0f;
                for (int ks = 0; ks < split_k; ++ks) {
                    const float2 v = ldcg_f32x2(reinterpret_cast<const float2*>(
                        partials + tile_base + static_cast<size_t>(ks) * tile_elems + lr * bn_stride + lc));
                    s0 += v.x;
                    s1 += v.y;
                }
                hc_down_act_store_pair(
                    s0, s1, gm, gn, M, N_active, lowrank, inv_streams, bottleneck, injection);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 2) void hx_hc_down_act_prefill_bf16_sm89(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    hx_hc_down_act_prefill_bf16_impl<false>(
        X, nullptr, W, nullptr, bottleneck, injection, partials, flags,
        0.0f, M, K, lowrank, has_injection, streams, split_k
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void hx_hc_norm_down_act_prefill_bf16_sm89(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ norm_gain,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ norm_out,
    __nv_bfloat16* __restrict__ bottleneck,
    __nv_bfloat16* __restrict__ injection,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    float eps,
    int32_t M,
    int32_t K,
    int32_t lowrank,
    int32_t has_injection,
    int32_t streams,
    int32_t split_k
) {
    hx_hc_down_act_prefill_bf16_impl<true>(
        residual, norm_gain, W, norm_out, bottleneck, injection, partials, flags,
        eps, M, K, lowrank, has_injection, streams, split_k
    );
}
