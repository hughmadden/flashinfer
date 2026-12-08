// ============================================================================
// Native SM89 (Ada Lovelace) 512-Thread Preloaded-State Multi-Row GDN Verify
//
// Fused scalar-GDN speculative verification (K_dim = V_dim = 128, W = 1..8):
//   1. Line-1 hoisted `ld.global.cs.v4.f32` (ldcs_f4) preload of FP32 S_0
//      across 16 warps (8 wm x 2 wk = 512 threads, 16x64 warp tiles = 8 float4
//      per thread) to overlap GDDR6X state latency behind conv/norm/WY setup.
//   2. Single-pass 512-thread Q/K/V 4-tap depthwise short conv + SiLU + V
//      conv_state commit (Q/K conv_state committed in-place when group_size==1,
//      or by L2-hot epilogue `sm89_gdn_qk_conv_state_commit_sm89` when
//      group_size > 1 to guarantee 100% race-free multi-head parallelism).
//   3. Exact L2 normalization of Q (scaled) and K + scalar decay / BF16-rounded
//      beta + backward-accumulated division-free 8x8 WY matrices M, A, G_init.
//   4. 2-part BF16 residual-split Tensor-Core `mma.sync.aligned.m16n8k16`
//      projection [U, P] = S_0 @ [K^T, Q^T] with intra-CTA `ksplit` reduction
//      in SMEM (15-bit FP32-grade accuracy, ZERO global ys_buf, ZERO atomics).
//   5. Multi-row WY delta recurrence + coalesced delta/keys/decay record writes
//      + fused Triton-order gated RMSNorm (SiLU / sigmoid, BF16 rounding) and
//      trailing padded-token zero-fill.
//
// Supports TP2 (value_heads=16, key_heads=8), TP4 (value_heads=8, key_heads=4),
// Qwen3.8 (group_size=3), KDA-like (group_size=1), B=1..64+, W=1..8, int32/int64
// state_indices, BF16/FP32 conv_weight/A_log/dt_bias/norm_weight, optional
// is_prefilling, and padding (conv_slot < 0 or state_index == null or < 0).
// ============================================================================

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

// ============================================================================
// Low-Level PTX Primitives (SM89, Zero Spills, Full-Warp Uniform Shuffles Only)
// ============================================================================

__device__ __forceinline__ float4 ldcs_f4(const float* ptr) {
    float4 v;
    asm volatile(
        "ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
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

__device__ __forceinline__ float load_bf16_or_f32(
    const void* ptr, int32_t is_f32, int64_t idx
) {
    if (is_f32) {
        return __ldg(&reinterpret_cast<const float*>(ptr)[idx]);
    }
    return __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]));
}

__device__ __forceinline__ int64_t load_i32_or_i64(
    const void* ptr, int32_t is_i64, int64_t idx
) {
    if (is_i64) {
        return __ldg(&reinterpret_cast<const int64_t*>(ptr)[idx]);
    }
    return static_cast<int64_t>(__ldg(&reinterpret_cast<const int32_t*>(ptr)[idx]));
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    __nv_bfloat16 b = __float2bfloat16(x);
    return *reinterpret_cast<const uint16_t*>(&b);
}

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
    __nv_bfloat16 b = *reinterpret_cast<const __nv_bfloat16*>(&u);
    return __bfloat162float(b);
}

__device__ __forceinline__ float round_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16(x));
}

// 2-part BF16 residual split: x ≈ bf16(x) + bf16(x - bf16(x)) (~15-bit mantissa)
__device__ __forceinline__ void f32_to_bf16_split_u16(
    float x, uint16_t& hi_u16, uint16_t& lo_u16
) {
    const __nv_bfloat16 h = __float2bfloat16(x);
    const float rem = x - __bfloat162float(h);
    const __nv_bfloat16 l = __float2bfloat16(rem);
    hi_u16 = *reinterpret_cast<const uint16_t*>(&h);
    lo_u16 = *reinterpret_cast<const uint16_t*>(&l);
}

static constexpr float LOG2E_NEG_F32 = -1.4426950408889634f; // 0xBFB8AA3B (exact Triton exp lowering)

__device__ __forceinline__ float ex2_approx_f32(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float div_full_f32(float a, float b) {
    float y;
    asm("div.full.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
    return y;
}

__device__ __forceinline__ float rsqrt_approx_ftz_f32(float x) {
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float sigmoid_exact_f32(float x) {
    return div_full_f32(1.0f, 1.0f + ex2_approx_f32(x * LOG2E_NEG_F32));
}

// Full-warp butterfly sum (ONLY called when all 32 lanes of the warp are active).
__device__ __forceinline__ float warp_reduce_sum_full(float v) {
    #pragma unroll
    for (int offset = 16; offset >= 1; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

// Bit-flags packed into `flags` argument:
//   bit 0: conv_weight_is_f32
//   bit 1: a_log_is_f32
//   bit 2: dt_bias_is_f32
//   bit 3: norm_weight_is_f32
//   bit 4: state_indices_is_i64
//   bit 5: silu_gate (1 = silu, 0 = sigmoid)
//   bit 6: round_normalized
//   bit 7: use_accepted_state_col (0 = col 0 recovery mode, 1 = accepted-1 col)
//   bit 8: commit_qk_conv_in_kernel (1 when group_size == 1, 0 when epilogue runs)
static constexpr uint32_t FLAG_CONV_W_F32      = 1u << 0;
static constexpr uint32_t FLAG_ALOG_F32        = 1u << 1;
static constexpr uint32_t FLAG_DTBIAS_F32      = 1u << 2;
static constexpr uint32_t FLAG_NORMW_F32       = 1u << 3;
static constexpr uint32_t FLAG_IDX_I64         = 1u << 4;
static constexpr uint32_t FLAG_SILU_GATE       = 1u << 5;
static constexpr uint32_t FLAG_ROUND_NORM      = 1u << 6;
static constexpr uint32_t FLAG_ACCEPTED_SCOL   = 1u << 7;
static constexpr uint32_t FLAG_COMMIT_QK_CONV  = 1u << 8;

// ============================================================================
// 1. Main 512-Thread Preloaded-State Multi-Row GDN Verify Kernel
//    Grid: (value_heads, capacity_seqs, 1), Block: (512, 1, 1)
// ============================================================================

extern "C" __global__ __launch_bounds__(512, 2) void sm89_gdn_preload_verify_sm89(
    const uint16_t* __restrict__ x,               // [max_tokens, x_stride] bf16
    const void* __restrict__ conv_weight,         // [conv_dim, 4] bf16/fp32
    const int64_t* __restrict__ conv_slots,       // [max_seqs] int64 (<0 = pad)
    const uint8_t* __restrict__ fresh,            // [max_seqs] uint8/bool
    const int32_t* __restrict__ accepted,         // [max_seqs] int32
    const uint8_t* __restrict__ is_prefilling,    // optional [max_seqs] uint8/bool (nullable)
    uint16_t* __restrict__ conv_state,            // [max_slots, conv_dim, state_cap] bf16
    const uint16_t* __restrict__ a_in,            // [max_tokens, value_heads] bf16
    const uint16_t* __restrict__ b_in,            // [max_tokens, value_heads] bf16
    const void* __restrict__ a_log,               // [value_heads] fp32/bf16
    const void* __restrict__ dt_bias,             // [value_heads] fp32/bf16
    const float* __restrict__ state,              // [max_slots, value_heads, 128, 128] fp32
    const int32_t* __restrict__ starts,           // [max_seqs + 1] int32
    const void* __restrict__ state_indices,       // [max_seqs, window] int32/int64
    const int32_t* __restrict__ live_seqs,        // [1] int32
    const int32_t* __restrict__ live_tokens,      // [1] int32
    uint16_t* __restrict__ output,                // [max_tokens, value_heads, 128] bf16
    const uint16_t* __restrict__ z,               // [max_tokens, value_heads, 128] bf16
    const void* __restrict__ norm_weight,         // [128] fp32/bf16
    float* __restrict__ delta_out,                // [record_rows, value_heads, record_width, 128] fp32
    float* __restrict__ keys_out,                 // [record_rows, key_heads, record_width, 128] fp32
    float* __restrict__ decay_out,                // [record_rows, value_heads, record_width] fp32
    int64_t x_stride,
    int64_t conv_slot_stride,
    int64_t conv_ch_stride,
    int64_t conv_pos_stride,
    int64_t index_stride,
    int64_t state_stride,
    int64_t delta_stride,
    int64_t keys_stride,
    int64_t decay_stride,
    int64_t a_row_stride,
    int64_t a_head_stride,
    int64_t b_row_stride,
    int64_t b_head_stride,
    int64_t z_row_stride,
    int64_t z_head_stride,
    int32_t key_heads,
    int32_t value_heads,
    int32_t window,                               // 1..8
    int32_t record_width,                         // window..16
    int32_t max_spec,                             // 1..15 (state_cap = 3 + max_spec)
    int32_t capacity,                             // max_seqs
    int32_t token_capacity,                       // max_tokens
    int64_t null_state_index,                     // e.g. 0, or -1 if none
    float scale,                                  // 1 / sqrt(128)
    float eps,                                    // norm variance epsilon
    uint32_t flags
) {
    const int vh = blockIdx.x;
    const int request = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;       // 0..15
    const int lane = tid & 31;       // 0..31
    const int wm = warp >> 1;        // 0..7 -> 16 value rows [16*wm .. 16*wm+15]
    const int wk = warp & 1;         // 0..1 -> 64 key cols   [64*wk .. 64*wk+63]
    const int grp = lane >> 2;       // 0..7
    const int t = lane & 3;          // 0..3

    const int group_size = value_heads / key_heads;
    const int kh = vh / group_size;
    const bool is_group_leader = (vh == kh * group_size);
    const int64_t out_row_stride = static_cast<int64_t>(value_heads) * 128;

    // ------------------------------------------------------------------
    // 0. Trailing padded-token zero-fill (done once by request == 0 CTAs)
    // ------------------------------------------------------------------
    if (request == 0) {
        int bounded = __ldg(live_tokens);
        if (bounded < 0) bounded = 0;
        if (bounded > token_capacity) bounded = token_capacity;
        const int tail_tokens = token_capacity - bounded;
        for (int idx = tid; idx < tail_tokens * 128; idx += 512) {
            const int tok = bounded + (idx >> 7);
            const int col = idx & 127;
            output[static_cast<int64_t>(tok) * out_row_stride + static_cast<int64_t>(vh) * 128 + col] = 0u;
        }
    }

    const int seqs = __ldg(live_seqs);
    if (request >= seqs || request >= capacity) return;

    const int start = __ldg(&starts[request]);
    const int end = __ldg(&starts[request + 1]);
    const int count = end - start;
    if (count <= 0) return;
    const int eff_count = (count < window) ? count : window;

    const int32_t acc_tok = __ldg(&accepted[request]);
    const int state_col = (flags & FLAG_ACCEPTED_SCOL)
        ? min(max(acc_tok - 1, 0), window - 1)
        : 0;
    const int64_t source = load_i32_or_i64(
        state_indices,
        (flags & FLAG_IDX_I64) ? 1 : 0,
        static_cast<int64_t>(request) * index_stride + state_col);
    const bool valid_state = (source >= 0) && (source != null_state_index);

    // ------------------------------------------------------------------
    // 1. HOISTED S_0 ld.global.cs.v4.f32 PRELOAD AT KERNEL ENTRY!
    //    8 float4 loads/thread = 64 KiB across 512 threads, streaming
    //    from GDDR6X completely overlapped behind conv + norm + WY setup!
    // ------------------------------------------------------------------
    float4 s_lo[4], s_hi[4];
    if (valid_state) {
        const float* s_base = state
            + source * state_stride
            + static_cast<int64_t>(vh) * 16384
            + static_cast<int64_t>(wm * 16 + grp) * 128
            + wk * 64 + t * 4;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            s_lo[ks] = ldcs_f4(s_base + ks * 16);
            s_hi[ks] = ldcs_f4(s_base + 8 * 128 + ks * 16);
        }
    }

    // ------------------------------------------------------------------
    // Shared Memory Layout (~26.7 KiB -> 2+ CTAs/SM on SM89!)
    // ------------------------------------------------------------------
    __shared__ union {
        struct {
            __align__(16) float q_f32[8][128];        // 4,096 B
            __align__(16) float k_f32[8][128];        // 4,096 B
            __align__(16) uint16_t q_hi[8][136];      // 2,176 B (bank-conflict-free)
            __align__(16) uint16_t q_lo[8][136];      // 2,176 B
            __align__(16) uint16_t k_hi[8][136];      // 2,176 B
            __align__(16) uint16_t k_lo[8][136];      // 2,176 B
        } qk;                                         // 16,896 B
        struct {
            __align__(16) float u_part[2][128][8];    // 8,192 B (XOR-swizzled intra-CTA ksplit!)
            __align__(16) float p_part[2][128][8];    // 8,192 B
        } up;                                         // 16,384 B
    } u_smem;

    __shared__ __align__(16) float s_v_f32[8][128];       // 4,096 B
    __shared__ __align__(16) float s_decoded[8][128];     // 4,096 B
    __shared__ __align__(16) float s_M[8][8];             //   256 B
    __shared__ __align__(16) float s_A[8][8];             //   256 B
    __shared__ __align__(16) float s_norm_w[128];         //   512 B
    __shared__ float s_decay[8];
    __shared__ float s_beta[8];
    __shared__ float s_G_init[8];
    __shared__ float s_inv_rms[8];

    // ------------------------------------------------------------------
    // 2. OVERLAPPED SETUP BEHIND S_0 DRAM LATENCY:
    //    - Threads   0..127: Q 4-tap conv + SiLU
    //    - Threads 128..255: K 4-tap conv + SiLU
    //    - Threads 256..383: V 4-tap conv + SiLU + V conv_state update
    //    - Threads 384..511: norm_weight load + scalar decay/beta + decay_out
    // ------------------------------------------------------------------
    const int64_t conv_slot = __ldg(&conv_slots[request]);
    const int32_t is_fresh = static_cast<int32_t>(__ldg(&fresh[request]));
    const bool is_pref = (is_prefilling != nullptr) && (__ldg(&is_prefilling[request]) != 0u);
    const int32_t state_cap = 3 + max_spec;
    const int32_t rollback = is_pref ? 0 : min(acc_tok - 1, max_spec);

    if (tid < 384) {
        const int part = tid >> 7;        // 0=Q, 1=K, 2=V
        const int col = tid & 127;
        const int ch = (part == 0) ? (kh * 128 + col)
                     : (part == 1) ? ((key_heads + kh) * 128 + col)
                                   : ((2 * key_heads + vh) * 128 + col);
        const int64_t cs_base = conv_slot * conv_slot_stride + static_cast<int64_t>(ch) * conv_ch_stride;

        float hist0 = 0.0f, hist1 = 0.0f, hist2 = 0.0f;
        if (conv_slot >= 0 && is_fresh == 0) {
            const int32_t sp0 = 0 + rollback;
            const int32_t sp1 = 1 + rollback;
            const int32_t sp2 = 2 + rollback;
            if (sp0 >= 0 && sp0 < state_cap) hist0 = bf16_u16_to_f32(__ldg(&conv_state[cs_base + sp0 * conv_pos_stride]));
            if (sp1 >= 0 && sp1 < state_cap) hist1 = bf16_u16_to_f32(__ldg(&conv_state[cs_base + sp1 * conv_pos_stride]));
            if (sp2 >= 0 && sp2 < state_cap) hist2 = bf16_u16_to_f32(__ldg(&conv_state[cs_base + sp2 * conv_pos_stride]));
        }

        const int32_t cw_f32 = (flags & FLAG_CONV_W_F32) ? 1 : 0;
        const float w0 = load_bf16_or_f32(conv_weight, cw_f32, static_cast<int64_t>(ch) * 4 + 0);
        const float w1 = load_bf16_or_f32(conv_weight, cw_f32, static_cast<int64_t>(ch) * 4 + 1);
        const float w2 = load_bf16_or_f32(conv_weight, cw_f32, static_cast<int64_t>(ch) * 4 + 2);
        const float w3 = load_bf16_or_f32(conv_weight, cw_f32, static_cast<int64_t>(ch) * 4 + 3);

        // Sliding 3-tap window over [hist0, hist1, hist2, q0, q1, ...] -> only 4 scalar regs!
        float prev2 = hist0;
        float prev1 = hist1;
        float prev0 = hist2;
        float q_first = 0.0f;

        for (int rel = 0; rel < 8; ++rel) {
            if (rel < eff_count) {
                const float cur_q = bf16_u16_to_f32(
                    __ldg(&x[static_cast<int64_t>(start + rel) * x_stride + ch]));
                if (rel == 0) q_first = cur_q;

                float acc = fmaf(prev2, w0, 0.0f);
                acc = fmaf(prev1, w1, acc);
                acc = fmaf(prev0, w2, acc);
                acc = fmaf(cur_q, w3, acc);

                float act = 0.0f;
                if (conv_slot >= 0) {
                    const float conv_bf = round_bf16_f32(acc);
                    act = round_bf16_f32(conv_bf * sigmoid_exact_f32(conv_bf));
                }

                if (part == 0) {
                    u_smem.qk.q_f32[rel][col] = act;
                } else if (part == 1) {
                    u_smem.qk.k_f32[rel][col] = act;
                } else {
                    s_v_f32[rel][col] = act;
                }

                prev2 = prev1;
                prev1 = prev0;
                prev0 = cur_q;
            } else {
                if (part == 0) {
                    u_smem.qk.q_f32[rel][col] = 0.0f;
                } else if (part == 1) {
                    u_smem.qk.k_f32[rel][col] = 0.0f;
                } else {
                    s_v_f32[rel][col] = 0.0f;
                }
            }
        }

        // Update conv_state for V channels always (disjoint per vh),
        // and for Q/K channels iff FLAG_COMMIT_QK_CONV (group_size == 1).
        const bool commit_here = (part == 2) || ((flags & FLAG_COMMIT_QK_CONV) != 0u);
        if (commit_here && conv_slot >= 0) {
            if (!is_pref) {
                conv_state[cs_base + 0 * conv_pos_stride] = f32_to_bf16_u16(hist1);
                conv_state[cs_base + 1 * conv_pos_stride] = f32_to_bf16_u16(hist2);
                conv_state[cs_base + 2 * conv_pos_stride] = f32_to_bf16_u16(q_first);
                for (int cand = 0; cand < max_spec; ++cand) {
                    const int rel = cand + 1;
                    const uint16_t val_u16 = (rel < count)
                        ? __ldg(&x[static_cast<int64_t>(start + rel) * x_stride + ch])
                        : 0u;
                    conv_state[cs_base + (3 + cand) * conv_pos_stride] = val_u16;
                }
            } else {
                // Prefill conv_state update: last 3 tokens of [hist0..2, x[start..end-1]]
                for (int p = 0; p < 3; ++p) {
                    const int src_pos = p + count;
                    uint16_t val_u16 = 0u;
                    if (src_pos < 3) {
                        val_u16 = f32_to_bf16_u16((src_pos == 1) ? hist1 : hist2);
                    } else {
                        const int rel = src_pos - 3;
                        if (rel < count) {
                            val_u16 = __ldg(&x[static_cast<int64_t>(start + rel) * x_stride + ch]);
                        }
                    }
                    conv_state[cs_base + p * conv_pos_stride] = val_u16;
                }
                for (int cand = 0; cand < max_spec; ++cand) {
                    conv_state[cs_base + (3 + cand) * conv_pos_stride] = 0u;
                }
            }
        }
    } else {
        // Threads 384..511: preload norm_weight[0..127] AND compute scalar decay/beta!
        const int col = tid - 384;
        s_norm_w[col] = load_bf16_or_f32(norm_weight, (flags & FLAG_NORMW_F32) ? 1 : 0, col);
        if (col < 8) {
            if (valid_state && col < eff_count) {
                const int64_t tok = static_cast<int64_t>(start + col);
                const float al = load_bf16_or_f32(a_log, (flags & FLAG_ALOG_F32) ? 1 : 0, vh);
                const float db = load_bf16_or_f32(dt_bias, (flags & FLAG_DTBIAS_F32) ? 1 : 0, vh);
                const float a_scale = expf(al);
                const float a_val = bf16_u16_to_f32(
                    __ldg(&a_in[tok * a_row_stride + static_cast<int64_t>(vh) * a_head_stride])) + db;
                const float sp = (a_val <= 20.0f) ? log1pf(expf(a_val)) : a_val;
                const float dec = expf(-a_scale * sp);
                s_decay[col] = dec;

                const float bv = bf16_u16_to_f32(
                    __ldg(&b_in[tok * b_row_stride + static_cast<int64_t>(vh) * b_head_stride]));
                s_beta[col] = round_bf16_f32(sigmoid_exact_f32(bv));

                if (decay_out != nullptr) {
                    decay_out[static_cast<int64_t>(request) * decay_stride
                              + static_cast<int64_t>(vh) * record_width + col] = dec;
                }
            } else {
                s_decay[col] = 1.0f;
                s_beta[col] = 0.0f;
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // 3. Q/K L2 NORMALIZATION + 2-PART BF16 PACK + keys_out RECORDING
    //    Warps 0..7: Q[pos] (1 warp/token, all 32 lanes uniform!)
    //    Warps 8..15: K[pos] (1 warp/token, all 32 lanes uniform!)
    // ------------------------------------------------------------------
    if (warp < 8) {
        const int pos = warp;
        if (valid_state && pos < eff_count) {
            float qsum = 0.0f;
            float qv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                qv[j] = u_smem.qk.q_f32[pos][k];
                qsum = fmaf(qv[j], qv[j], qsum);
            }
            const float qinv = rsqrtf(warp_reduce_sum_full(qsum) + 1.0e-6f) * scale;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                const float qn = qv[j] * qinv;
                u_smem.qk.q_f32[pos][k] = qn;
                uint16_t hi_u16, lo_u16;
                f32_to_bf16_split_u16(qn, hi_u16, lo_u16);
                u_smem.qk.q_hi[pos][k] = hi_u16;
                u_smem.qk.q_lo[pos][k] = lo_u16;
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                u_smem.qk.q_hi[pos][k] = 0u;
                u_smem.qk.q_lo[pos][k] = 0u;
            }
        }
    } else {
        const int pos = warp - 8;
        if (valid_state && pos < eff_count) {
            float ksum = 0.0f;
            float kv[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                kv[j] = u_smem.qk.k_f32[pos][k];
                ksum = fmaf(kv[j], kv[j], ksum);
            }
            const float kinv = rsqrtf(warp_reduce_sum_full(ksum) + 1.0e-6f);
            const int64_t keys_base = static_cast<int64_t>(request) * keys_stride
                + (static_cast<int64_t>(kh) * record_width + pos) * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                const float kn = kv[j] * kinv;
                u_smem.qk.k_f32[pos][k] = kn;
                uint16_t hi_u16, lo_u16;
                f32_to_bf16_split_u16(kn, hi_u16, lo_u16);
                u_smem.qk.k_hi[pos][k] = hi_u16;
                u_smem.qk.k_lo[pos][k] = lo_u16;
                if (is_group_leader && keys_out != nullptr) {
                    keys_out[keys_base + k] = kn;
                }
            }
        } else {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = lane + j * 32;
                u_smem.qk.k_hi[pos][k] = 0u;
                u_smem.qk.k_lo[pos][k] = 0u;
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // 4. DIVISION-FREE 8x8 WY MATRICES M[t][j], A[t][j], G_init[t]
    //    Warps 0..7: M[t][j] = G_{t,j} * (k_j . k_t) for 0 <= j < t
    //    Warps 8..15: A[t][j] = G_{t,j} * (k_j . q_t) for 0 <= j <= t,
    //                 plus G_init[t] = prod_{i=0..t} decay[i]
    // ------------------------------------------------------------------
    if (valid_state) {
        if (warp < 8) {
            const int pos = warp;
            if (pos < eff_count) {
                float g_acc = s_decay[pos];
                for (int j = pos - 1; j >= 0; --j) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int idx = lane + c * 32;
                        dot = fmaf(u_smem.qk.k_f32[j][idx], u_smem.qk.k_f32[pos][idx], dot);
                    }
                    dot = warp_reduce_sum_full(dot);
                    if (lane == 0) s_M[pos][j] = g_acc * dot;
                    g_acc *= s_decay[j];
                }
            }
        } else {
            const int pos = warp - 8;
            if (pos < eff_count) {
                float g_acc = 1.0f;
                for (int j = pos; j >= 0; --j) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const int idx = lane + c * 32;
                        dot = fmaf(u_smem.qk.k_f32[j][idx], u_smem.qk.q_f32[pos][idx], dot);
                    }
                    dot = warp_reduce_sum_full(dot);
                    if (lane == 0) s_A[pos][j] = g_acc * dot;
                    g_acc *= s_decay[j];
                }
                if (lane == 0) s_G_init[pos] = g_acc;
            }
        }
    }

    // ------------------------------------------------------------------
    // 5. 8 wm x 2 wk BF16 TENSOR-CORE PROJECTION [U, P] = S_0 @ [K^T, Q^T]
    //    Uses K-axis bijection pi((2t+c), (2t+8+c)) = (4t+c, 4t+2+c) so
    //    both hoisted ldcs_f4 S_0 regs and uint2 SMEM B reads need ZERO
    //    shuffles, with 2-part BF16 residual split for ~15-bit precision!
    // ------------------------------------------------------------------
    float u_acc[4] = {0.f, 0.f, 0.f, 0.f};
    float p_acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (valid_state) {
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int k_off = wk * 64 + ks * 16 + t * 4;
            const uint2 kh_u2 = *reinterpret_cast<const uint2*>(&u_smem.qk.k_hi[grp][k_off]);
            const uint2 qh_u2 = *reinterpret_cast<const uint2*>(&u_smem.qk.q_hi[grp][k_off]);
            {
                const uint32_t a_hi0 = static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].x))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].y)) << 16);
                const uint32_t a_hi1 = static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].x))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].y)) << 16);
                const uint32_t a_hi2 = static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].z))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].w)) << 16);
                const uint32_t a_hi3 = static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].z))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].w)) << 16);
                mma_bf16_f32_m16n8k16(
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3],
                    a_hi0, a_hi1, a_hi2, a_hi3, kh_u2.x, kh_u2.y,
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3]);
                mma_bf16_f32_m16n8k16(
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3],
                    a_hi0, a_hi1, a_hi2, a_hi3, qh_u2.x, qh_u2.y,
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3]);
                const uint2 kl_u2 = *reinterpret_cast<const uint2*>(&u_smem.qk.k_lo[grp][k_off]);
                const uint2 ql_u2 = *reinterpret_cast<const uint2*>(&u_smem.qk.q_lo[grp][k_off]);
                mma_bf16_f32_m16n8k16(
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3],
                    a_hi0, a_hi1, a_hi2, a_hi3, kl_u2.x, kl_u2.y,
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3]);
                mma_bf16_f32_m16n8k16(
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3],
                    a_hi0, a_hi1, a_hi2, a_hi3, ql_u2.x, ql_u2.y,
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3]);
            }
            {
                const uint32_t a_lo0 = static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].x - round_bf16_f32(s_lo[ks].x)))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].y - round_bf16_f32(s_lo[ks].y))) << 16);
                const uint32_t a_lo1 = static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].x - round_bf16_f32(s_hi[ks].x)))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].y - round_bf16_f32(s_hi[ks].y))) << 16);
                const uint32_t a_lo2 = static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].z - round_bf16_f32(s_lo[ks].z)))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_lo[ks].w - round_bf16_f32(s_lo[ks].w))) << 16);
                const uint32_t a_lo3 = static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].z - round_bf16_f32(s_hi[ks].z)))
                                     | (static_cast<uint32_t>(f32_to_bf16_u16(s_hi[ks].w - round_bf16_f32(s_hi[ks].w))) << 16);
                mma_bf16_f32_m16n8k16(
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3],
                    a_lo0, a_lo1, a_lo2, a_lo3, kh_u2.x, kh_u2.y,
                    u_acc[0], u_acc[1], u_acc[2], u_acc[3]);
                mma_bf16_f32_m16n8k16(
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3],
                    a_lo0, a_lo1, a_lo2, a_lo3, qh_u2.x, qh_u2.y,
                    p_acc[0], p_acc[1], p_acc[2], p_acc[3]);
            }
        }
    }
    // Wait for all warps to finish reading u_smem.qk before reusing union as u_smem.up!
    __syncthreads();

    // Intra-CTA ksplit store (ZERO global ys_buf, ZERO global atomics!)
    if (valid_state) {
        const int r0 = wm * 16 + grp;
        const int r1 = r0 + 8;
        const int c0 = 2 * t;
        const int c1 = c0 + 1;
        u_smem.up.u_part[wk][r0][c0 ^ (r0 & 7)] = u_acc[0];
        u_smem.up.u_part[wk][r0][c1 ^ (r0 & 7)] = u_acc[1];
        u_smem.up.u_part[wk][r1][c0 ^ (r1 & 7)] = u_acc[2];
        u_smem.up.u_part[wk][r1][c1 ^ (r1 & 7)] = u_acc[3];
        u_smem.up.p_part[wk][r0][c0 ^ (r0 & 7)] = p_acc[0];
        u_smem.up.p_part[wk][r0][c1 ^ (r0 & 7)] = p_acc[1];
        u_smem.up.p_part[wk][r1][c0 ^ (r1 & 7)] = p_acc[2];
        u_smem.up.p_part[wk][r1][c1 ^ (r1 & 7)] = p_acc[3];
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // 6. MULTI-ROW WY RECURRENCE + DELTA RECORDING
    //    Threads 0..127 (1 thread per value row -> 100% coalesced delta_out;
    //    reuses s_v_f32[pos][row] in-place for delta[pos] -> 0 stack frame!)
    // ------------------------------------------------------------------
    if (tid < 128) {
        const int row = tid;
        if (!valid_state) {
            for (int pos = 0; pos < eff_count; ++pos) {
                s_decoded[pos][row] = 0.0f;
            }
        } else {
            const int64_t delta_base = static_cast<int64_t>(request) * delta_stride
                + static_cast<int64_t>(vh) * record_width * 128 + row;
            for (int pos = 0; pos < eff_count; ++pos) {
                const int sp = pos ^ (row & 7);
                const float u_val = u_smem.up.u_part[0][row][sp] + u_smem.up.u_part[1][row][sp];
                const float p_val = u_smem.up.p_part[0][row][sp] + u_smem.up.p_part[1][row][sp];
                const float g_init = s_G_init[pos];

                float dot_k = g_init * u_val;
                for (int j = 0; j < pos; ++j) {
                    dot_k = fmaf(s_M[pos][j], s_v_f32[j][row], dot_k);
                }
                const float delta = (s_v_f32[pos][row] - dot_k) * s_beta[pos];
                s_v_f32[pos][row] = delta;
                if (delta_out != nullptr) {
                    delta_out[delta_base + static_cast<int64_t>(pos) * 128] = delta;
                }

                float o_val = g_init * p_val;
                for (int j = 0; j <= pos; ++j) {
                    o_val = fmaf(s_A[pos][j], s_v_f32[j][row], o_val);
                }
                s_decoded[pos][row] = round_bf16_f32(o_val);
            }
        }
    }
    __syncthreads();

    // ------------------------------------------------------------------
    // 7. FUSED GATED RMSNORM (Exact Triton Butterfly Order, 512-Thread Store)
    // ------------------------------------------------------------------
    if (warp < 8) {
        const int pos = warp;
        if (pos < eff_count) {
            float sums[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                const float val = s_decoded[pos][w * 32 + lane];
                sums[w] = warp_reduce_sum_full(val * val);
            }
            const float total = (sums[0] + sums[2]) + (sums[1] + sums[3]);
            if (lane == 0) {
                s_inv_rms[pos] = rsqrt_approx_ftz_f32(eps + div_full_f32(total, 128.0f));
            }
        }
    }
    __syncthreads();

    const bool round_norm = (flags & FLAG_ROUND_NORM) != 0u;
    const bool bf16_norm_w = (flags & FLAG_NORMW_F32) == 0u;
    const bool silu_gate = (flags & FLAG_SILU_GATE) != 0u;

    for (int idx = tid; idx < eff_count * 128; idx += 512) {
        const int pos = idx >> 7;
        const int row = idx & 127;
        const int64_t tok = static_cast<int64_t>(start + pos);
        const float gate_in = bf16_u16_to_f32(
            __ldg(&z[tok * z_row_stride + static_cast<int64_t>(vh) * z_head_stride + row]));
        const float nw = s_norm_w[row];
        float norm = s_inv_rms[pos] * s_decoded[pos][row];
        float weighted;
        if (round_norm) {
            norm = round_bf16_f32(norm);
            weighted = bf16_norm_w ? round_bf16_f32(norm * nw) : (norm * nw);
        } else {
            weighted = norm * nw;
        }
        float gate = sigmoid_exact_f32(gate_in);
        if (silu_gate) gate *= gate_in;
        output[tok * out_row_stride + static_cast<int64_t>(vh) * 128 + row] =
            f32_to_bf16_u16(weighted * gate);
    }
}

// ============================================================================
// 2. Race-Free Q/K Conv-State Commit Epilogue (Launched ONLY when group_size > 1)
//    Grid: (key_heads, capacity_seqs, 1), Block: (256, 1, 1)
//    Touches L2-hot x and conv_state (<= 40 KiB at B=1 TP2) in < 1.5 us!
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 4) void sm89_gdn_qk_conv_state_commit_sm89(
    const uint16_t* __restrict__ x,
    const int64_t* __restrict__ conv_slots,
    const uint8_t* __restrict__ fresh,
    const int32_t* __restrict__ accepted,
    const uint8_t* __restrict__ is_prefilling,
    uint16_t* __restrict__ conv_state,
    const int32_t* __restrict__ starts,
    const int32_t* __restrict__ live_seqs,
    int64_t x_stride,
    int64_t conv_slot_stride,
    int64_t conv_ch_stride,
    int64_t conv_pos_stride,
    int32_t key_heads,
    int32_t max_spec,
    int32_t capacity
) {
    const int kh = blockIdx.x;
    const int request = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 -> Q, 128..255 -> K

    const int seqs = __ldg(live_seqs);
    if (request >= seqs || request >= capacity) return;

    const int64_t conv_slot = __ldg(&conv_slots[request]);
    if (conv_slot < 0) return;

    const int start = __ldg(&starts[request]);
    const int end = __ldg(&starts[request + 1]);
    const int count = end - start;
    if (count <= 0) return;

    const int part = tid >> 7; // 0=Q, 1=K
    const int col = tid & 127;
    const int ch = (part * key_heads + kh) * 128 + col;
    const int64_t cs_base = conv_slot * conv_slot_stride + static_cast<int64_t>(ch) * conv_ch_stride;

    const int32_t is_fresh = static_cast<int32_t>(__ldg(&fresh[request]));
    const bool is_pref = (is_prefilling != nullptr) && (__ldg(&is_prefilling[request]) != 0u);
    const int32_t acc_tok = __ldg(&accepted[request]);
    const int32_t state_cap = 3 + max_spec;
    const int32_t rollback = is_pref ? 0 : min(acc_tok - 1, max_spec);

    uint16_t h1 = 0u, h2 = 0u;
    if (is_fresh == 0) {
        const int32_t sp1 = 1 + rollback;
        const int32_t sp2 = 2 + rollback;
        if (sp1 >= 0 && sp1 < state_cap) h1 = __ldg(&conv_state[cs_base + sp1 * conv_pos_stride]);
        if (sp2 >= 0 && sp2 < state_cap) h2 = __ldg(&conv_state[cs_base + sp2 * conv_pos_stride]);
    }

    if (!is_pref) {
        const uint16_t q0 = __ldg(&x[static_cast<int64_t>(start) * x_stride + ch]);
        conv_state[cs_base + 0 * conv_pos_stride] = h1;
        conv_state[cs_base + 1 * conv_pos_stride] = h2;
        conv_state[cs_base + 2 * conv_pos_stride] = q0;
        for (int cand = 0; cand < max_spec; ++cand) {
            const int rel = cand + 1;
            const uint16_t val_u16 = (rel < count)
                ? __ldg(&x[static_cast<int64_t>(start + rel) * x_stride + ch])
                : 0u;
            conv_state[cs_base + (3 + cand) * conv_pos_stride] = val_u16;
        }
    } else {
        for (int p = 0; p < 3; ++p) {
            const int src_pos = p + count;
            uint16_t val_u16 = 0u;
            if (src_pos < 3) {
                val_u16 = (src_pos == 1) ? h1 : h2;
            } else {
                const int rel = src_pos - 3;
                if (rel < count) {
                    val_u16 = __ldg(&x[static_cast<int64_t>(start + rel) * x_stride + ch]);
                }
            }
            conv_state[cs_base + p * conv_pos_stride] = val_u16;
        }
        for (int cand = 0; cand < max_spec; ++cand) {
            conv_state[cs_base + (3 + cand) * conv_pos_stride] = 0u;
        }
    }
}
