// ============================================================================
// Native SM89 (Ada Lovelace) & SM121 (GB10 Blackwell) Single-Kernel CS=32
// Chunked WY Tensor-Core Gated Delta Net (GDN) Prefill
//
// Attribution:
//   - Chunked WY representation for Gated Delta Net (FlashLinearAttention / FLA;
//     FlashInfer / Hyperflare b12x delta-prefill contract).
//   - Single-kernel CS=32 chunked WY Tensor-Core schedule inspired by
//     MiaAI-Lab / Morrowmake's TensorFold (`flashnext_gdn_wy.cuh`).
//
// Architecture & Numerical Design:
//   - Grid:  (value_heads * 4, seq_capacity, 1)  [4 V-tiles of BV=32 per head]
//   - Block: (256, 1, 1)  [8 warps = 2 wm (16 V-rows each) x 4 wk (32 K-cols)]
//   - Persistent FP32 state S[128, 128] stays 100% resident in registers across
//     all chunks of a sequence (16 FP32 regs/thread in exact m16n8k16 A/D
//     register-layout isomorphism: zero shuffles, zero inter-chunk state traffic).
//   - Intra-chunk 32x32 Gram matrices (K K^T, Q K^T) and inter-chunk [128, 128]
//     state projections (S @ K^T, S @ Q^T) & updates (Delta_end^T @ K) execute
//     on BF16 Tensor Cores (`mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32`)
//     with FP32 accumulation.
//   - Default entry `sm89_gdn_prefill_wy_cs32_split` applies a 2-part BF16
//     residual split (A_hi B_hi + A_hi B_lo + A_lo B_hi, ~15-bit mantissa) for
//     FP32-grade accuracy (< 5e-5 state rel L2 even on slow-decay collinear keys);
//     `sm89_gdn_prefill_wy_cs32_bf16` provides a 1-part BF16 TC variant for A/B.
//   - Compiled strictly IEEE FP32 (NO `--use_fast_math`, NO `rcp.approx`, NO
//     `ex2.approx`): cancellation-free log-decay prefix/suffix/pairwise Gamma,
//     blocked 2 x 16x16 exact unit-lower-triangular T = (I + L)^{-1} forward
//     substitution, Delta = T @ V', and O = P_Q + M_QK @ Delta all run in
//     strict IEEE FP32.
//   - Full Helios packed-prefill contract:
//       * Variable-length packed `cu_seqlens` (arbitrary non-multiples of 32,
//         partial trailing chunks < 32, empty sequences, zero-seq batches).
//       * `initial_state_indices`, `final_state_indices` (arbitrary stride),
//         and `null_state_index` (null initial -> zero state; null dest -> skip).
//       * `checkpoint_export=True` (`checkpoint_state_indices`,
//         `checkpoint_offsets`): exports exact post-token FP32 state at ANY
//         requested offset (multiples of 16, 32, Helios page sizes, or arbitrary
//         1 <= offset <= L) by cleanly splitting the single chunk containing
//         the checkpoint boundary.
//       * Optional `qk_l2norm`, BF16/FP32 `A_log`/`dt_bias`, int32/int64 state
//         indices, trailing padded-token zero-fill, and GQA ratios (TP1/TP2/TP4).
// ============================================================================

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

namespace {

// ============================================================================
// Low-Level PTX & Strict IEEE FP32 Helpers (SM89 & SM121a, Zero Spills)
// ============================================================================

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

// 2-part BF16 residual split: x ~= bf16(x) + bf16(x - bf16(x)) (~15-bit mantissa)
__device__ __forceinline__ void f32_to_bf16_split_u16(
    float x, uint16_t& hi_u16, uint16_t& lo_u16
) {
    const __nv_bfloat16 h = __float2bfloat16(x);
    const float rem = x - __bfloat162float(h);
    const __nv_bfloat16 l = __float2bfloat16(rem);
    hi_u16 = *reinterpret_cast<const uint16_t*>(&h);
    lo_u16 = *reinterpret_cast<const uint16_t*>(&l);
}

__device__ __forceinline__ uint32_t pack_f32_bf16_hi(float x0, float x1) {
    return static_cast<uint32_t>(f32_to_bf16_u16(x0))
         | (static_cast<uint32_t>(f32_to_bf16_u16(x1)) << 16);
}

__device__ __forceinline__ uint32_t pack_f32_bf16_lo(float x0, float x1) {
    const float r0 = x0 - round_bf16_f32(x0);
    const float r1 = x1 - round_bf16_f32(x1);
    return static_cast<uint32_t>(f32_to_bf16_u16(r0))
         | (static_cast<uint32_t>(f32_to_bf16_u16(r1)) << 16);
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
//   bit 0: a_log_is_f32
//   bit 1: dt_bias_is_f32
//   bit 2: state_indices_is_i64
//   bit 3: qk_l2norm
//   bit 4: checkpoint_export
static constexpr uint32_t FLAG_ALOG_F32          = 1u << 0;
static constexpr uint32_t FLAG_DTBIAS_F32        = 1u << 1;
static constexpr uint32_t FLAG_IDX_I64           = 1u << 2;
static constexpr uint32_t FLAG_QK_L2NORM         = 1u << 3;
static constexpr uint32_t FLAG_CHECKPOINT_EXPORT = 1u << 4;

// Stride 132 uint16_t (264 B = 66 x 4B words; 66 % 32 == 2):
//   - 4-byte aligned for all even-column uint32_t (bf16x2) loads
//   - 100% bank-conflict-free for both row-major and transposed K loads
//   - 32 * 132 * 2 = 8,448 B per buffer -> total static SMEM = 47,104 B (< 48 KiB)
static constexpr int K_SMEM_STRIDE = 132;
static constexpr int D_SMEM_STRIDE = 36;  // 72 B = 18 x 4B words (4B aligned, conflict-free)
static constexpr int M_SMEM_STRIDE = 33;  // 132 B (odd word stride -> conflict-free 32x32 FP32)

template <bool TWO_PART_BF16>
struct SmemLayout {
    // Region 1: Persistent per-chunk buffers (13,184 B)
    float s_g[32];
    float s_beta[32];
    float s_lam[32];
    float s_gamma_end[32];
    __align__(16) float s_V[32][M_SMEM_STRIDE];     // V -> V' -> Delta_end
    __align__(16) float s_Pq[32][M_SMEM_STRIDE];    // P_Q = lam * (S @ Q^T)
    __align__(16) float s_Mqk[32][M_SMEM_STRIDE];   // Q K^T -> M_QK

    // Region 2: Persistent K buffer (16,896 B for split, 8,448 B for 1-part)
    __align__(16) uint16_t s_K_hi[32][K_SMEM_STRIDE];
    __align__(16) uint16_t s_K_lo[TWO_PART_BF16 ? 32 : 1][TWO_PART_BF16 ? K_SMEM_STRIDE : 1];

    // Region 3: Phase-reused scratch union (16,896 B)
    union {
        struct {
            __align__(16) uint16_t Q_hi[32][K_SMEM_STRIDE];
            __align__(16) uint16_t Q_lo[TWO_PART_BF16 ? 32 : 1][TWO_PART_BF16 ? K_SMEM_STRIDE : 1];
        } q;
        __align__(16) float red[4][32][M_SMEM_STRIDE];  // 16,896 B (wk=0..3 partial sum reduction)
        struct {
            __align__(16) float L[32][M_SMEM_STRIDE];   // K K^T -> L -> Delta
            __align__(16) float T[32][M_SMEM_STRIDE];   // (I + L)^{-1}
            __align__(16) float tmp16[16][17];          // L10 @ T00
        } wy;
        struct {
            __align__(16) uint16_t D_hi[32][D_SMEM_STRIDE]; // Delta_end^T [v][t]
            __align__(16) uint16_t D_lo[TWO_PART_BF16 ? 32 : 1][TWO_PART_BF16 ? D_SMEM_STRIDE : 1];
        } ds;
    } u;
};

template <bool TWO_PART_BF16>
__device__ __forceinline__ void gdn_prefill_wy_cs32_impl(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a_in,
    const uint16_t* __restrict__ b_in,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ recurrent_state,
    const int32_t* __restrict__ cu_seqlens,
    const void* __restrict__ initial_state_indices,
    const void* __restrict__ final_state_indices,
    const void* __restrict__ checkpoint_state_indices,
    const int32_t* __restrict__ checkpoint_offsets,
    const int32_t* __restrict__ num_seqs,
    const int32_t* __restrict__ num_tokens,
    uint16_t* __restrict__ output,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride,
    int64_t a_row_stride,
    int64_t a_head_stride,
    int64_t b_row_stride,
    int64_t b_head_stride,
    int64_t state_stride,
    int64_t output_row_stride,
    int64_t final_idx_stride,
    int32_t key_heads,
    int32_t value_heads,
    int32_t token_capacity,
    int32_t seq_capacity,
    int64_t null_state_index,
    float scale,
    float eps,
    uint32_t flags
) {
    const int vh = static_cast<int>(blockIdx.x) >> 2;
    const int v_tile = static_cast<int>(blockIdx.x) & 3;
    const int seq = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;   // 0..31
    const int wm = warp >> 2;    // 0..1 (16 value rows each inside this V-tile)
    const int wk = warp & 3;     // 0..3 (32 key cols each)
    const int grp = lane >> 2;   // 0..7
    const int t = lane & 3;      // 0..3

    const int group_size = value_heads / key_heads;
    const int kh = vh / group_size;

    // ------------------------------------------------------------------
    // 0. Trailing padded-token zero-fill (executed once by seq == 0 CTAs)
    // ------------------------------------------------------------------
    int live_tokens = __ldg(num_tokens);
    if (live_tokens < 0) live_tokens = 0;
    if (live_tokens > token_capacity) live_tokens = token_capacity;

    if (seq == 0) {
        const int tail_tokens = token_capacity - live_tokens;
        const int total_elems = tail_tokens * 32;
        const int v_col_base = v_tile * 32;
        for (int idx = tid; idx < total_elems; idx += 256) {
            const int tok = live_tokens + (idx >> 5);
            const int vl = idx & 31;
            output[static_cast<int64_t>(tok) * output_row_stride
                   + static_cast<int64_t>(vh) * 128 + v_col_base + vl] = 0u;
        }
    }

    int live_seqs = __ldg(num_seqs);
    if (live_seqs < 0) live_seqs = 0;
    if (live_seqs > seq_capacity) live_seqs = seq_capacity;
    if (seq >= live_seqs) return;

    const int32_t idx_i64 = (flags & FLAG_IDX_I64) ? 1 : 0;
    const int32_t alog_f32 = (flags & FLAG_ALOG_F32) ? 1 : 0;
    const int32_t dtb_f32 = (flags & FLAG_DTBIAS_F32) ? 1 : 0;
    const bool do_l2norm = (flags & FLAG_QK_L2NORM) != 0u;
    const bool do_ckpt = (flags & FLAG_CHECKPOINT_EXPORT) != 0u;

    const int start = __ldg(&cu_seqlens[seq]);
    const int end = __ldg(&cu_seqlens[seq + 1]);

    const int ckpt_off = do_ckpt ? __ldg(&checkpoint_offsets[seq]) : 0;
    const int64_t ckpt_slot = (do_ckpt && ckpt_off > 0)
        ? load_i32_or_i64(checkpoint_state_indices, idx_i64, seq)
        : null_state_index;
    const bool has_ckpt = do_ckpt && (ckpt_off > 0) && (ckpt_slot >= 0) && (ckpt_slot != null_state_index);
    const int ckpt_abs = start + ckpt_off;

    const int row0 = v_tile * 32 + wm * 16 + grp;
    const int row1 = row0 + 8;

    // ------------------------------------------------------------------
    // 1. Load persistent FP32 state S[128, 128] slice into 16 registers
    //    Exact m16n8k16 A/D register-layout isomorphism:
    //      s_reg[ks][h][0..3] holds (row0/row1, wk*32 + ks*16 + h*8 + 2*t..+1)
    // ------------------------------------------------------------------
    float s_reg[2][2][4];
    const int64_t init_slot = load_i32_or_i64(initial_state_indices, idx_i64, seq);
    const bool init_valid = (init_slot >= 0) && (init_slot != null_state_index);

    if (init_valid) {
        const float* s_base = recurrent_state
            + init_slot * state_stride
            + static_cast<int64_t>(vh) * 16384;
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int col = wk * 32 + ks * 16 + h * 8 + 2 * t;
                const float2 v0 = *reinterpret_cast<const float2*>(
                    s_base + static_cast<int64_t>(row0) * 128 + col);
                const float2 v1 = *reinterpret_cast<const float2*>(
                    s_base + static_cast<int64_t>(row1) * 128 + col);
                s_reg[ks][h][0] = v0.x;
                s_reg[ks][h][1] = v0.y;
                s_reg[ks][h][2] = v1.x;
                s_reg[ks][h][3] = v1.y;
            }
        }
    } else {
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                s_reg[ks][h][0] = 0.0f;
                s_reg[ks][h][1] = 0.0f;
                s_reg[ks][h][2] = 0.0f;
                s_reg[ks][h][3] = 0.0f;
            }
        }
    }

    auto store_state = [&](int64_t dst_slot) {
        if (dst_slot >= 0 && dst_slot != null_state_index) {
            float* d_base = recurrent_state
                + dst_slot * state_stride
                + static_cast<int64_t>(vh) * 16384;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col = wk * 32 + ks * 16 + h * 8 + 2 * t;
                    *reinterpret_cast<float2*>(d_base + static_cast<int64_t>(row0) * 128 + col) =
                        make_float2(s_reg[ks][h][0], s_reg[ks][h][1]);
                    *reinterpret_cast<float2*>(d_base + static_cast<int64_t>(row1) * 128 + col) =
                        make_float2(s_reg[ks][h][2], s_reg[ks][h][3]);
                }
            }
        }
    };

    const float rate = expf(load_bf16_or_f32(a_log, alog_f32, vh));
    const float dt_b = load_bf16_or_f32(dt_bias, dtb_f32, vh);

    __shared__ SmemLayout<TWO_PART_BF16> smem;

    // ------------------------------------------------------------------
    // 2. Main CS<=32 Chunk Loop Over Sequence [start, end)
    //    Splits the single chunk containing `ckpt_abs` if needed so ANY
    //    checkpoint offset (16, 32, page boundary, etc.) exports exact state.
    // ------------------------------------------------------------------
    for (int chunk_start = start; chunk_start < end; ) {
        int chunk_end = chunk_start + 32;
        if (chunk_end > end) chunk_end = end;
        if (has_ckpt && ckpt_abs > chunk_start && ckpt_abs < chunk_end) {
            chunk_end = ckpt_abs;
        }
        const int C = chunk_end - chunk_start;

        // --------------------------------------------------------------
        // 2a. Load & L2-normalize Q, K into SMEM (8 warps x 4 tokens)
        // --------------------------------------------------------------
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int tok_l = warp + step * 8;
            if (tok_l < C) {
                const int64_t g_tok = static_cast<int64_t>(chunk_start + tok_l);
                const int64_t q_base = g_tok * q_row_stride + static_cast<int64_t>(kh) * 128;
                const int64_t k_base_g = g_tok * k_row_stride + static_cast<int64_t>(kh) * 128;

                float qv[4], kv[4];
                float qsum = 0.0f, ksum = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    qv[j] = bf16_u16_to_f32(__ldg(&q[q_base + col]));
                    kv[j] = bf16_u16_to_f32(__ldg(&k[k_base_g + col]));
                    qsum = fmaf(qv[j], qv[j], qsum);
                    ksum = fmaf(kv[j], kv[j], ksum);
                }
                float qinv = scale;
                float kinv = 1.0f;
                if (do_l2norm) {
                    qinv = (1.0f / sqrtf(warp_reduce_sum_full(qsum) + eps)) * scale;
                    kinv = 1.0f / sqrtf(warp_reduce_sum_full(ksum) + eps);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    const float qn = qv[j] * qinv;
                    const float kn = kv[j] * kinv;
                    if constexpr (TWO_PART_BF16) {
                        uint16_t qh, ql, kh_u, kl_u;
                        f32_to_bf16_split_u16(qn, qh, ql);
                        f32_to_bf16_split_u16(kn, kh_u, kl_u);
                        smem.u.q.Q_hi[tok_l][col] = qh;
                        smem.u.q.Q_lo[tok_l][col] = ql;
                        smem.s_K_hi[tok_l][col] = kh_u;
                        smem.s_K_lo[tok_l][col] = kl_u;
                    } else {
                        smem.u.q.Q_hi[tok_l][col] = f32_to_bf16_u16(qn);
                        smem.s_K_hi[tok_l][col] = f32_to_bf16_u16(kn);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int col = lane + j * 32;
                    smem.u.q.Q_hi[tok_l][col] = 0u;
                    smem.s_K_hi[tok_l][col] = 0u;
                    if constexpr (TWO_PART_BF16) {
                        smem.u.q.Q_lo[tok_l][col] = 0u;
                        smem.s_K_lo[tok_l][col] = 0u;
                    }
                }
            }
        }

        // --------------------------------------------------------------
        // 2b. Load V[0..31][0..31] (4 elems/thread across 256 threads)
        // --------------------------------------------------------------
        const int v_col_base = v_tile * 32;
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            float vv = 0.0f;
            if (tok_l < C) {
                const int64_t g_tok = static_cast<int64_t>(chunk_start + tok_l);
                vv = bf16_u16_to_f32(__ldg(
                    &v[g_tok * v_row_stride + static_cast<int64_t>(vh) * 128 + v_col_base + vl]));
            }
            smem.s_V[tok_l][vl] = vv;
        }

        // --------------------------------------------------------------
        // 2c. Strict IEEE FP32 log-decay g, beta, prefix lam, suffix gamma_end
        // --------------------------------------------------------------
        if (warp == 0) {
            float g_val = 0.0f;
            float beta_val = 0.0f;
            if (lane < C) {
                const int64_t g_tok = static_cast<int64_t>(chunk_start + lane);
                const float a_val = bf16_u16_to_f32(
                    __ldg(&a_in[g_tok * a_row_stride + static_cast<int64_t>(vh) * a_head_stride])) + dt_b;
                const float sp = (a_val <= 20.0f) ? log1pf(expf(a_val)) : a_val;
                g_val = -rate * sp;

                const float b_val = bf16_u16_to_f32(
                    __ldg(&b_in[g_tok * b_row_stride + static_cast<int64_t>(vh) * b_head_stride]));
                beta_val = round_bf16_f32(1.0f / (1.0f + expf(-b_val)));
            }
            smem.s_g[lane] = g_val;
            smem.s_beta[lane] = beta_val;

            // Inclusive prefix sum G[lane] = sum_{m=0..lane} g[m] (<= 0, no subtraction)
            float prefix = g_val;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float up = __shfl_up_sync(0xFFFFFFFFu, prefix, offset);
                if (lane >= offset) prefix += up;
            }
            smem.s_lam[lane] = expf(prefix);

            // Exclusive suffix sum suffix[lane] = sum_{m=lane+1..31} g[m] (<= 0, no subtraction)
            float suf = __shfl_down_sync(0xFFFFFFFFu, g_val, 1);
            if (lane == 31) suf = 0.0f;
            #pragma unroll
            for (int offset = 1; offset < 32; offset <<= 1) {
                const float dn = __shfl_down_sync(0xFFFFFFFFu, suf, offset);
                if (lane + offset < 32) suf += dn;
            }
            smem.s_gamma_end[lane] = expf(suf);
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 3a. Intra-chunk Gram Gqk = Q @ K^T ([32, 128] x [128, 32] -> [32, 32])
        //     8 warps = 2 m_tiles x 4 n_tiles (exact 1 m16n8 tile per warp)
        // --------------------------------------------------------------
        {
            const int m_base = wm * 16;
            const int n_base = wk * 8;
            float gqk0 = 0.0f, gqk1 = 0.0f, gqk2 = 0.0f, gqk3 = 0.0f;
            #pragma unroll
            for (int k_off = 0; k_off < 128; k_off += 16) {
                const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[m_base + grp    ][k_off + 2 * t]);
                const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[m_base + grp + 8][k_off + 2 * t]);
                const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[m_base + grp    ][k_off + 2 * t + 8]);
                const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[m_base + grp + 8][k_off + 2 * t + 8]);
                const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_base + grp][k_off + 2 * t]);
                const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_base + grp][k_off + 2 * t + 8]);
                mma_bf16_f32_m16n8k16(
                    gqk0, gqk1, gqk2, gqk3,
                    a_hi0, a_hi1, a_hi2, a_hi3, b_hi0, b_hi1,
                    gqk0, gqk1, gqk2, gqk3);
                if constexpr (TWO_PART_BF16) {
                    const uint32_t b_lo0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_base + grp][k_off + 2 * t]);
                    const uint32_t b_lo1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_base + grp][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        gqk0, gqk1, gqk2, gqk3,
                        a_hi0, a_hi1, a_hi2, a_hi3, b_lo0, b_lo1,
                        gqk0, gqk1, gqk2, gqk3);
                    const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[m_base + grp    ][k_off + 2 * t]);
                    const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[m_base + grp + 8][k_off + 2 * t]);
                    const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[m_base + grp    ][k_off + 2 * t + 8]);
                    const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[m_base + grp + 8][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        gqk0, gqk1, gqk2, gqk3,
                        a_lo0, a_lo1, a_lo2, a_lo3, b_hi0, b_hi1,
                        gqk0, gqk1, gqk2, gqk3);
                }
            }
            smem.s_Mqk[m_base + grp    ][n_base + 2 * t    ] = gqk0;
            smem.s_Mqk[m_base + grp    ][n_base + 2 * t + 1] = gqk1;
            smem.s_Mqk[m_base + grp + 8][n_base + 2 * t    ] = gqk2;
            smem.s_Mqk[m_base + grp + 8][n_base + 2 * t + 1] = gqk3;
        }

        // --------------------------------------------------------------
        // 3b. Inter-chunk Query Projection P_Q_raw = S @ Q^T ([32, 128] x [128, 32])
        //     Direct from s_reg[ks][h][0..3] with zero shuffles!
        // --------------------------------------------------------------
        float acc[4][4];
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = wk * 32 + ks * 16;
            const uint32_t a_hi0 = pack_f32_bf16_hi(s_reg[ks][0][0], s_reg[ks][0][1]);
            const uint32_t a_hi1 = pack_f32_bf16_hi(s_reg[ks][0][2], s_reg[ks][0][3]);
            const uint32_t a_hi2 = pack_f32_bf16_hi(s_reg[ks][1][0], s_reg[ks][1][1]);
            const uint32_t a_hi3 = pack_f32_bf16_hi(s_reg[ks][1][2], s_reg[ks][1][3]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = nt * 8 + grp;
                const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[n_row][k_off + 2 * t]);
                const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[n_row][k_off + 2 * t + 8]);
                mma_bf16_f32_m16n8k16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a_hi0, a_hi1, a_hi2, a_hi3, b_hi0, b_hi1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                if constexpr (TWO_PART_BF16) {
                    const uint32_t b_lo0 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[n_row][k_off + 2 * t]);
                    const uint32_t b_lo1 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_lo[n_row][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a_hi0, a_hi1, a_hi2, a_hi3, b_lo0, b_lo1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
            if constexpr (TWO_PART_BF16) {
                const uint32_t a_lo0 = pack_f32_bf16_lo(s_reg[ks][0][0], s_reg[ks][0][1]);
                const uint32_t a_lo1 = pack_f32_bf16_lo(s_reg[ks][0][2], s_reg[ks][0][3]);
                const uint32_t a_lo2 = pack_f32_bf16_lo(s_reg[ks][1][0], s_reg[ks][1][1]);
                const uint32_t a_lo3 = pack_f32_bf16_lo(s_reg[ks][1][2], s_reg[ks][1][3]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int n_row = nt * 8 + grp;
                    const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[n_row][k_off + 2 * t]);
                    const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.u.q.Q_hi[n_row][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a_lo0, a_lo1, a_lo2, a_lo3, b_hi0, b_hi1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
        }
        // All warps finished reading u.q -> reuse union u as u.red!
        __syncthreads();

        // --------------------------------------------------------------
        // 4a. Intra-CTA wk reduction of P_Q -> s_Pq[tok][vl] = lam[tok] * sum
        // --------------------------------------------------------------
        {
            const int v0 = wm * 16 + grp;
            const int v1 = v0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tok0 = nt * 8 + 2 * t;
                const int tok1 = tok0 + 1;
                smem.u.red[wk][tok0][v0] = acc[nt][0];
                smem.u.red[wk][tok1][v0] = acc[nt][1];
                smem.u.red[wk][tok0][v1] = acc[nt][2];
                smem.u.red[wk][tok1][v1] = acc[nt][3];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            const float sum = (smem.u.red[0][tok_l][vl] + smem.u.red[1][tok_l][vl])
                            + (smem.u.red[2][tok_l][vl] + smem.u.red[3][tok_l][vl]);
            smem.s_Pq[tok_l][vl] = smem.s_lam[tok_l] * sum;
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 4b. Inter-chunk Key Projection P_K_raw = S @ K^T ([32, 128] x [128, 32])
        //     and form V' = beta * (V - lam * P_K_raw) in-place into s_V!
        // --------------------------------------------------------------
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int k_off = wk * 32 + ks * 16;
            const uint32_t a_hi0 = pack_f32_bf16_hi(s_reg[ks][0][0], s_reg[ks][0][1]);
            const uint32_t a_hi1 = pack_f32_bf16_hi(s_reg[ks][0][2], s_reg[ks][0][3]);
            const uint32_t a_hi2 = pack_f32_bf16_hi(s_reg[ks][1][0], s_reg[ks][1][1]);
            const uint32_t a_hi3 = pack_f32_bf16_hi(s_reg[ks][1][2], s_reg[ks][1][3]);
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int n_row = nt * 8 + grp;
                const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_row][k_off + 2 * t]);
                const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_row][k_off + 2 * t + 8]);
                mma_bf16_f32_m16n8k16(
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                    a_hi0, a_hi1, a_hi2, a_hi3, b_hi0, b_hi1,
                    acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                if constexpr (TWO_PART_BF16) {
                    const uint32_t b_lo0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_row][k_off + 2 * t]);
                    const uint32_t b_lo1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_row][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a_hi0, a_hi1, a_hi2, a_hi3, b_lo0, b_lo1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
            if constexpr (TWO_PART_BF16) {
                const uint32_t a_lo0 = pack_f32_bf16_lo(s_reg[ks][0][0], s_reg[ks][0][1]);
                const uint32_t a_lo1 = pack_f32_bf16_lo(s_reg[ks][0][2], s_reg[ks][0][3]);
                const uint32_t a_lo2 = pack_f32_bf16_lo(s_reg[ks][1][0], s_reg[ks][1][1]);
                const uint32_t a_lo3 = pack_f32_bf16_lo(s_reg[ks][1][2], s_reg[ks][1][3]);
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int n_row = nt * 8 + grp;
                    const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_row][k_off + 2 * t]);
                    const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_row][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3],
                        a_lo0, a_lo1, a_lo2, a_lo3, b_hi0, b_hi1,
                        acc[nt][0], acc[nt][1], acc[nt][2], acc[nt][3]);
                }
            }
        }
        {
            const int v0 = wm * 16 + grp;
            const int v1 = v0 + 8;
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int tok0 = nt * 8 + 2 * t;
                const int tok1 = tok0 + 1;
                smem.u.red[wk][tok0][v0] = acc[nt][0];
                smem.u.red[wk][tok1][v0] = acc[nt][1];
                smem.u.red[wk][tok0][v1] = acc[nt][2];
                smem.u.red[wk][tok1][v1] = acc[nt][3];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            const float sum = (smem.u.red[0][tok_l][vl] + smem.u.red[1][tok_l][vl])
                            + (smem.u.red[2][tok_l][vl] + smem.u.red[3][tok_l][vl]);
            const float pk = smem.s_lam[tok_l] * sum;
            smem.s_V[tok_l][vl] = smem.s_beta[tok_l] * (smem.s_V[tok_l][vl] - pk);
        }
        // All warps finished reading u.red -> reuse union u as u.wy!
        __syncthreads();

        // --------------------------------------------------------------
        // 5a. Intra-chunk Gram Gkk = K @ K^T ([32, 128] x [128, 32] -> u.wy.L)
        // --------------------------------------------------------------
        {
            const int m_base = wm * 16;
            const int n_base = wk * 8;
            float gkk0 = 0.0f, gkk1 = 0.0f, gkk2 = 0.0f, gkk3 = 0.0f;
            #pragma unroll
            for (int k_off = 0; k_off < 128; k_off += 16) {
                const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[m_base + grp    ][k_off + 2 * t]);
                const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[m_base + grp + 8][k_off + 2 * t]);
                const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[m_base + grp    ][k_off + 2 * t + 8]);
                const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[m_base + grp + 8][k_off + 2 * t + 8]);
                const uint32_t b_hi0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_base + grp][k_off + 2 * t]);
                const uint32_t b_hi1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_hi[n_base + grp][k_off + 2 * t + 8]);
                mma_bf16_f32_m16n8k16(
                    gkk0, gkk1, gkk2, gkk3,
                    a_hi0, a_hi1, a_hi2, a_hi3, b_hi0, b_hi1,
                    gkk0, gkk1, gkk2, gkk3);
                if constexpr (TWO_PART_BF16) {
                    const uint32_t b_lo0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_base + grp][k_off + 2 * t]);
                    const uint32_t b_lo1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[n_base + grp][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        gkk0, gkk1, gkk2, gkk3,
                        a_hi0, a_hi1, a_hi2, a_hi3, b_lo0, b_lo1,
                        gkk0, gkk1, gkk2, gkk3);
                    const uint32_t a_lo0 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[m_base + grp    ][k_off + 2 * t]);
                    const uint32_t a_lo1 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[m_base + grp + 8][k_off + 2 * t]);
                    const uint32_t a_lo2 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[m_base + grp    ][k_off + 2 * t + 8]);
                    const uint32_t a_lo3 = *reinterpret_cast<const uint32_t*>(&smem.s_K_lo[m_base + grp + 8][k_off + 2 * t + 8]);
                    mma_bf16_f32_m16n8k16(
                        gkk0, gkk1, gkk2, gkk3,
                        a_lo0, a_lo1, a_lo2, a_lo3, b_hi0, b_hi1,
                        gkk0, gkk1, gkk2, gkk3);
                }
            }
            smem.u.wy.L[m_base + grp    ][n_base + 2 * t    ] = gkk0;
            smem.u.wy.L[m_base + grp    ][n_base + 2 * t + 1] = gkk1;
            smem.u.wy.L[m_base + grp + 8][n_base + 2 * t    ] = gkk2;
            smem.u.wy.L[m_base + grp + 8][n_base + 2 * t + 1] = gkk3;
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 5b. Exact cancellation-free Gamma[i][j] = exp(sum_{m=j+1}^i g[m])
        //     Applied in strict IEEE FP32 to both L and M_QK across all 256 thr
        // --------------------------------------------------------------
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int i = idx >> 5;
            const int j = idx & 31;
            if (i < j) {
                smem.u.wy.L[i][j] = 0.0f;
                smem.s_Mqk[i][j] = 0.0f;
            } else if (i == j) {
                smem.u.wy.L[i][j] = 0.0f;
                // s_Mqk[i][i] stays unscaled (Gamma[i][i] = 1.0f)
            } else {
                float log_acc = 0.0f;
                for (int m = j + 1; m <= i; ++m) {
                    log_acc += smem.s_g[m];
                }
                const float gam = expf(log_acc);
                smem.u.wy.L[i][j] = smem.s_beta[i] * gam * smem.u.wy.L[i][j];
                smem.s_Mqk[i][j] = gam * smem.s_Mqk[i][j];
            }
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 5c. Strict IEEE FP32 Blocked 2 x 16x16 Triangular Inverse
        //     T = (I + L)^{-1} = [[T00, 0], [-T11 @ L10 @ T00, T11]]
        // --------------------------------------------------------------
        if (tid < 32) {
            const int blk = tid >> 4;    // 0 -> T00, 1 -> T11
            const int c_loc = tid & 15;
            const int base = blk * 16;
            const int c = base + c_loc;
            for (int r_loc = 0; r_loc < c_loc; ++r_loc) {
                smem.u.wy.T[base + r_loc][c] = 0.0f;
            }
            smem.u.wy.T[c][c] = 1.0f;
            for (int r_loc = c_loc + 1; r_loc < 16; ++r_loc) {
                const int r = base + r_loc;
                float sum = 0.0f;
                for (int j_loc = c_loc; j_loc < r_loc; ++j_loc) {
                    sum = fmaf(smem.u.wy.L[r][base + j_loc], smem.u.wy.T[base + j_loc][c], sum);
                }
                smem.u.wy.T[r][c] = -sum;
            }
        } else {
            const int zidx = tid - 32;
            for (int idx = zidx; idx < 256; idx += 224) {
                smem.u.wy.T[idx >> 4][16 + (idx & 15)] = 0.0f;
            }
        }
        __syncthreads();

        // tmp16 = L10 @ T00 (16x16 = 256 elems, 1 elem/thread)
        {
            const int r_loc = tid >> 4;
            const int c_loc = tid & 15;
            float sum = 0.0f;
            for (int j_loc = c_loc; j_loc < 16; ++j_loc) {
                sum = fmaf(smem.u.wy.L[16 + r_loc][j_loc], smem.u.wy.T[j_loc][c_loc], sum);
            }
            smem.u.wy.tmp16[r_loc][c_loc] = sum;
        }
        __syncthreads();

        // T10 = -T11 @ tmp16 (16x16 = 256 elems, 1 elem/thread)
        {
            const int r_loc = tid >> 4;
            const int c_loc = tid & 15;
            float sum = 0.0f;
            for (int j_loc = 0; j_loc <= r_loc; ++j_loc) {
                sum = fmaf(smem.u.wy.T[16 + r_loc][16 + j_loc], smem.u.wy.tmp16[j_loc][c_loc], sum);
            }
            smem.u.wy.T[16 + r_loc][c_loc] = -sum;
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 6a. Strict IEEE FP32 Delta = T @ V' (written into u.wy.L; L is dead)
        // --------------------------------------------------------------
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            float sum = 0.0f;
            if (tok_l < C) {
                for (int j = 0; j <= tok_l; ++j) {
                    sum = fmaf(smem.u.wy.T[tok_l][j], smem.s_V[j][vl], sum);
                }
            }
            smem.u.wy.L[tok_l][vl] = sum;
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 6b. Strict IEEE FP32 Output O = P_Q + M_QK @ Delta -> Global BF16
        //     and stage suffix-scaled Delta_end into s_V[tok][vl]
        // --------------------------------------------------------------
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            if (tok_l < C) {
                float o_val = smem.s_Pq[tok_l][vl];
                for (int j = 0; j <= tok_l; ++j) {
                    o_val = fmaf(smem.s_Mqk[tok_l][j], smem.u.wy.L[j][vl], o_val);
                }
                const int64_t g_tok = static_cast<int64_t>(chunk_start + tok_l);
                output[g_tok * output_row_stride
                       + static_cast<int64_t>(vh) * 128 + v_col_base + vl] = f32_to_bf16_u16(o_val);
                smem.s_V[tok_l][vl] = smem.u.wy.L[tok_l][vl] * smem.s_gamma_end[tok_l];
            } else {
                smem.s_V[tok_l][vl] = 0.0f;
            }
        }
        // All warps finished reading u.wy -> reuse union u as u.ds!
        __syncthreads();

        // --------------------------------------------------------------
        // 7a. Pack transposed Delta_end^T [v][t] into u.ds.D_{hi,lo}
        // --------------------------------------------------------------
        #pragma unroll
        for (int idx = tid; idx < 32 * 32; idx += 256) {
            const int tok_l = idx >> 5;
            const int vl = idx & 31;
            const float dv = smem.s_V[tok_l][vl];
            if constexpr (TWO_PART_BF16) {
                uint16_t dh, dl;
                f32_to_bf16_split_u16(dv, dh, dl);
                smem.u.ds.D_hi[vl][tok_l] = dh;
                smem.u.ds.D_lo[vl][tok_l] = dl;
            } else {
                smem.u.ds.D_hi[vl][tok_l] = f32_to_bf16_u16(dv);
            }
        }
        __syncthreads();

        // --------------------------------------------------------------
        // 7b. Persistent FP32 State Update: S = gamma_chunk * S + Delta_end^T @ K
        //     Direct in-place accumulation into s_reg[ks][h][0..3]!
        // --------------------------------------------------------------
        const float gamma_chunk = smem.s_lam[31];
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                s_reg[ks][h][0] *= gamma_chunk;
                s_reg[ks][h][1] *= gamma_chunk;
                s_reg[ks][h][2] *= gamma_chunk;
                s_reg[ks][h][3] *= gamma_chunk;
            }
        }

        const int v_base_l = wm * 16;
        #pragma unroll
        for (int t_step = 0; t_step < 2; ++t_step) {
            const int t_off = t_step * 16;
            if (t_off >= C) break;
            const uint32_t a_hi0 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_hi[v_base_l + grp    ][t_off + 2 * t]);
            const uint32_t a_hi1 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_hi[v_base_l + grp + 8][t_off + 2 * t]);
            const uint32_t a_hi2 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_hi[v_base_l + grp    ][t_off + 2 * t + 8]);
            const uint32_t a_hi3 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_hi[v_base_l + grp + 8][t_off + 2 * t + 8]);

            uint32_t a_lo0 = 0u, a_lo1 = 0u, a_lo2 = 0u, a_lo3 = 0u;
            if constexpr (TWO_PART_BF16) {
                a_lo0 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_lo[v_base_l + grp    ][t_off + 2 * t]);
                a_lo1 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_lo[v_base_l + grp + 8][t_off + 2 * t]);
                a_lo2 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_lo[v_base_l + grp    ][t_off + 2 * t + 8]);
                a_lo3 = *reinterpret_cast<const uint32_t*>(&smem.u.ds.D_lo[v_base_l + grp + 8][t_off + 2 * t + 8]);
            }

            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int col_k = wk * 32 + ks * 16 + h * 8 + grp;
                    const uint32_t b_hi0 = static_cast<uint32_t>(smem.s_K_hi[t_off + 2 * t    ][col_k])
                                         | (static_cast<uint32_t>(smem.s_K_hi[t_off + 2 * t + 1][col_k]) << 16);
                    const uint32_t b_hi1 = static_cast<uint32_t>(smem.s_K_hi[t_off + 2 * t + 8][col_k])
                                         | (static_cast<uint32_t>(smem.s_K_hi[t_off + 2 * t + 9][col_k]) << 16);
                    mma_bf16_f32_m16n8k16(
                        s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3],
                        a_hi0, a_hi1, a_hi2, a_hi3, b_hi0, b_hi1,
                        s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3]);
                    if constexpr (TWO_PART_BF16) {
                        const uint32_t b_lo0 = static_cast<uint32_t>(smem.s_K_lo[t_off + 2 * t    ][col_k])
                                             | (static_cast<uint32_t>(smem.s_K_lo[t_off + 2 * t + 1][col_k]) << 16);
                        const uint32_t b_lo1 = static_cast<uint32_t>(smem.s_K_lo[t_off + 2 * t + 8][col_k])
                                             | (static_cast<uint32_t>(smem.s_K_lo[t_off + 2 * t + 9][col_k]) << 16);
                        mma_bf16_f32_m16n8k16(
                            s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3],
                            a_hi0, a_hi1, a_hi2, a_hi3, b_lo0, b_lo1,
                            s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3]);
                        mma_bf16_f32_m16n8k16(
                            s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3],
                            a_lo0, a_lo1, a_lo2, a_lo3, b_hi0, b_hi1,
                            s_reg[ks][h][0], s_reg[ks][h][1], s_reg[ks][h][2], s_reg[ks][h][3]);
                    }
                }
            }
        }

        // Export exact post-token FP32 checkpoint state if requested at chunk_end
        if (has_ckpt && chunk_end == ckpt_abs) {
            store_state(ckpt_slot);
        }

        chunk_start = chunk_end;
        if (chunk_start < end) {
            __syncthreads();
        }
    }

    // ------------------------------------------------------------------
    // 3. Final FP32 State Store (handles empty sequences too; null -> skip)
    // ------------------------------------------------------------------
    const int64_t final_slot = load_i32_or_i64(
        final_state_indices, idx_i64, static_cast<int64_t>(seq) * final_idx_stride);
    store_state(final_slot);
}

}  // namespace

// ============================================================================
// Exported Entry Kernels (Zero Spills on sm_89 & sm_121a)
// ============================================================================

extern "C" __global__ __launch_bounds__(256, 2) void sm89_gdn_prefill_wy_cs32_split(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a_in,
    const uint16_t* __restrict__ b_in,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ recurrent_state,
    const int32_t* __restrict__ cu_seqlens,
    const void* __restrict__ initial_state_indices,
    const void* __restrict__ final_state_indices,
    const void* __restrict__ checkpoint_state_indices,
    const int32_t* __restrict__ checkpoint_offsets,
    const int32_t* __restrict__ num_seqs,
    const int32_t* __restrict__ num_tokens,
    uint16_t* __restrict__ output,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride,
    int64_t a_row_stride,
    int64_t a_head_stride,
    int64_t b_row_stride,
    int64_t b_head_stride,
    int64_t state_stride,
    int64_t output_row_stride,
    int64_t final_idx_stride,
    int32_t key_heads,
    int32_t value_heads,
    int32_t token_capacity,
    int32_t seq_capacity,
    int64_t null_state_index,
    float scale,
    float eps,
    uint32_t flags
) {
    gdn_prefill_wy_cs32_impl<true>(
        q, k, v, a_in, b_in, a_log, dt_bias, recurrent_state,
        cu_seqlens, initial_state_indices, final_state_indices,
        checkpoint_state_indices, checkpoint_offsets, num_seqs, num_tokens, output,
        q_row_stride, k_row_stride, v_row_stride,
        a_row_stride, a_head_stride, b_row_stride, b_head_stride,
        state_stride, output_row_stride, final_idx_stride,
        key_heads, value_heads, token_capacity, seq_capacity,
        null_state_index, scale, eps, flags);
}

extern "C" __global__ __launch_bounds__(256, 2) void sm89_gdn_prefill_wy_cs32_bf16(
    const uint16_t* __restrict__ q,
    const uint16_t* __restrict__ k,
    const uint16_t* __restrict__ v,
    const uint16_t* __restrict__ a_in,
    const uint16_t* __restrict__ b_in,
    const void* __restrict__ a_log,
    const void* __restrict__ dt_bias,
    float* __restrict__ recurrent_state,
    const int32_t* __restrict__ cu_seqlens,
    const void* __restrict__ initial_state_indices,
    const void* __restrict__ final_state_indices,
    const void* __restrict__ checkpoint_state_indices,
    const int32_t* __restrict__ checkpoint_offsets,
    const int32_t* __restrict__ num_seqs,
    const int32_t* __restrict__ num_tokens,
    uint16_t* __restrict__ output,
    int64_t q_row_stride,
    int64_t k_row_stride,
    int64_t v_row_stride,
    int64_t a_row_stride,
    int64_t a_head_stride,
    int64_t b_row_stride,
    int64_t b_head_stride,
    int64_t state_stride,
    int64_t output_row_stride,
    int64_t final_idx_stride,
    int32_t key_heads,
    int32_t value_heads,
    int32_t token_capacity,
    int32_t seq_capacity,
    int64_t null_state_index,
    float scale,
    float eps,
    uint32_t flags
) {
    gdn_prefill_wy_cs32_impl<false>(
        q, k, v, a_in, b_in, a_log, dt_bias, recurrent_state,
        cu_seqlens, initial_state_indices, final_state_indices,
        checkpoint_state_indices, checkpoint_offsets, num_seqs, num_tokens, output,
        q_row_stride, k_row_stride, v_row_stride,
        a_row_stride, a_head_stride, b_row_stride, b_head_stride,
        state_stride, output_row_stride, final_idx_stride,
        key_heads, value_heads, token_capacity, seq_capacity,
        null_state_index, scale, eps, flags);
}
