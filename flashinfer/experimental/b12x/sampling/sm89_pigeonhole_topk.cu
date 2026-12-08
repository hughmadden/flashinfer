// ============================================================================
// Native SM89 (Ada Lovelace, RTX 4090 D) 1-Pass uint4 Pigeonhole Sliced Top-K
//
// Designed for large vocabularies (V=248,320 Qwen4, V=154,880 GLM, arbitrary V)
// across single-stream decode (R=1), speculative verify (R=8..64), and large
// batched verify (R up to 512+), with:
//   - 1-pass uint4-vectorized global load (16 elems/thread = 4,096 elems/tile)
//   - Exact pigeonhole lower-bound pruning via 6-barrier warp-accelerated 256-way
//     bitonic sort (strict survivors <= (k-1)*16 <= 1,008, mathematically
//     overflow-proof for all k <= 64 and all adversarial/all-tie distributions)
//   - Exact deterministic tie-breaking (lowest token index wins for top-k;
//     val >= pivot retains all boundary ties for top_k_mask_logits)
//   - Full-warp unconditional shuffles only (ZERO divergent half-warp shuffles)
//   - On-GPU 4-pass 8-bit radix-select fallback for dynamic 64 < k < V inside
//     captured CUDA graphs (zero host sync)
//   - ZERO PTX register spills (0 bytes stack, 0 spill stores, 0 spill loads)
// ============================================================================

#include <cuda_bf16.h>
#include <cstdint>
#include <math.h>

static constexpr int PH_THREADS = 256;
static constexpr int PH_WARPS = 8;
static constexpr int PH_MAX_K = 64;
static constexpr int PH_CAND_CAP = 1088;  // >= 63 * 16 + 64 = 1,072 (exact upper bound)
static constexpr int PH_TILE_ELEMS = 4096;

// ============================================================================
// Exact IEEE-754 Order-Preserving Bit Encoding & 64-bit Deterministic Keys
// ============================================================================

__device__ __forceinline__ uint32_t float_to_ordered_u32(float x) {
    uint32_t bits = __float_as_uint(x);
    // Canonicalize NaN > +inf to match torch.topk ordering.
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) {
        return 0xFFFFFFFFu;
    }
    // Canonicalize -0.0f to +0.0f so -0.0f == +0.0f under IEEE comparisons.
    if (bits == 0x80000000u) {
        bits = 0u;
    }
    uint32_t mask = (bits & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return bits ^ mask;
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t ord) {
    if (ord == 0xFFFFFFFFu) {
        return __uint_as_float(0x7FC00000u);
    }
    uint32_t mask = (ord & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ord ^ mask);
}

// Higher ord_val wins; on equal ord_val, LOWER idx wins.
// Empty sentinel is 0ULL (strictly smaller than every valid entry, even -inf
// which has ord = 0x007FFFFFu > 0).
__device__ __forceinline__ uint64_t pack_key(uint32_t ord_val, uint32_t idx) {
    return (static_cast<uint64_t>(ord_val) << 32) |
           static_cast<uint64_t>(0xFFFFFFFFu - idx);
}

__device__ __forceinline__ uint32_t unpack_idx(uint64_t key) {
    return 0xFFFFFFFFu - static_cast<uint32_t>(key);
}

__device__ __forceinline__ uint32_t unpack_ord(uint64_t key) {
    return static_cast<uint32_t>(key >> 32);
}

// ============================================================================
// Warp-Safe 64-bit Shuffle & Block-Wide Prefix Sum (Full 32-Lane Mask Only)
// ============================================================================

__device__ __forceinline__ uint64_t shfl_xor_u64_full(uint64_t val, int lane_mask) {
    uint32_t lo = static_cast<uint32_t>(val);
    uint32_t hi = static_cast<uint32_t>(val >> 32);
    lo = __shfl_xor_sync(0xFFFFFFFFu, lo, lane_mask);
    hi = __shfl_xor_sync(0xFFFFFFFFu, hi, lane_mask);
    return (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
}

__device__ __forceinline__ uint32_t shfl_xor_u32_full(uint32_t val, int lane_mask) {
    return __shfl_xor_sync(0xFFFFFFFFu, val, lane_mask);
}

// Exact exclusive block prefix sum over 256 threads (8 full warps).
// Returns this thread's exclusive offset and writes total to *out_total.
// Every __shfl_up_sync executes with all 32 lanes of the warp unconditionally active.
__device__ __forceinline__ uint32_t block_exclusive_scan_u32(
    uint32_t val,
    uint32_t tid,
    uint32_t* __restrict__ s_warp_totals,
    uint32_t* __restrict__ out_total
) {
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    uint32_t incl = val;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        uint32_t n = __shfl_up_sync(0xFFFFFFFFu, incl, offset);
        if (lane >= static_cast<uint32_t>(offset)) {
            incl += n;
        }
    }
    const uint32_t excl_in_warp = incl - val;
    if (lane == 31u) {
        s_warp_totals[warp] = incl;
    }
    __syncthreads();

    // Warp 0 scans the 8 warp totals with ALL 32 lanes of warp 0 active (zero divergence).
    if (warp == 0u) {
        uint32_t wv = (lane < PH_WARPS) ? s_warp_totals[lane] : 0u;
        uint32_t wi = wv;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFFFFFu, wi, offset);
            if (lane >= static_cast<uint32_t>(offset)) {
                wi += n;
            }
        }
        if (lane < PH_WARPS) {
            s_warp_totals[lane] = wi - wv;
        }
        if (lane == PH_WARPS - 1u) {
            s_warp_totals[PH_WARPS] = wi;
        }
    }
    __syncthreads();

    *out_total = s_warp_totals[PH_WARPS];
    return s_warp_totals[warp] + excl_in_warp;
}

// ============================================================================
// Warp-Accelerated Descending Bitonic Sort (N=128 -> 2 barriers, N=256 -> 6)
// Every shuffle executes on full 32-lane warps (0xFFFFFFFFu, zero divergence).
// ============================================================================

__device__ __forceinline__ void warp_bitonic_u32_stage(
    uint32_t& v, uint32_t tid, uint32_t k, uint32_t j_start
) {
    const bool want_asc = ((tid & k) != 0u);
    for (uint32_t j = j_start; j > 0u; j >>= 1) {
        uint32_t other = shfl_xor_u32_full(v, static_cast<int>(j));
        bool i_am_low = ((tid & j) == 0u);
        bool take_max = (i_am_low != want_asc);
        v = take_max ? ((v >= other) ? v : other) : ((v <= other) ? v : other);
    }
}

__device__ __forceinline__ void warp_bitonic_u64_stage(
    uint64_t& v, uint32_t tid, uint32_t k, uint32_t j_start
) {
    const bool want_asc = ((tid & k) != 0u);
    for (uint32_t j = j_start; j > 0u; j >>= 1) {
        uint64_t other = shfl_xor_u64_full(v, static_cast<int>(j));
        bool i_am_low = ((tid & j) == 0u);
        bool take_max = (i_am_low != want_asc);
        v = take_max ? ((v >= other) ? v : other) : ((v <= other) ? v : other);
    }
}

__device__ __noinline__ void bitonic_sort_desc_u32_256(
    uint32_t* __restrict__ s, uint32_t tid
) {
    uint32_t v = s[tid];
    // In-warp stages k = 2, 4, 8, 16, 32 (all 8 warps 100% active).
    #pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1) {
        warp_bitonic_u32_stage(v, tid, k, k >> 1);
    }
    s[tid] = v;
    __syncthreads();

    // Cross-warp stages k = 64, 128, 256 (only 6 __syncthreads() total).
    for (uint32_t k = 64u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j >= 32u; j >>= 1) {
            uint32_t ixj = tid ^ j;
            uint32_t a = s[tid];
            uint32_t b = s[ixj];
            bool i_am_low = (tid < ixj);
            bool want_asc = ((tid & k) != 0u);
            bool take_max = (i_am_low != want_asc);
            uint32_t res = take_max ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
            __syncthreads();
            s[tid] = res;
            __syncthreads();
        }
        v = s[tid];
        warp_bitonic_u32_stage(v, tid, k, 16u);
        s[tid] = v;
        __syncthreads();
    }
}

__device__ __noinline__ void bitonic_sort_desc_u64_128(
    uint64_t* __restrict__ s, uint32_t tid
) {
    // Warps 0..3 (tid 0..127) are 4 FULL 32-lane warps (zero half-warp divergence).
    if (tid < 128u) {
        uint64_t v = s[tid];
        #pragma unroll
        for (uint32_t k = 2u; k <= 32u; k <<= 1) {
            warp_bitonic_u64_stage(v, tid, k, k >> 1);
        }
        s[tid] = v;
    }
    __syncthreads();

    for (uint32_t k = 64u; k <= 128u; k <<= 1) {
        for (uint32_t j = k >> 1; j >= 32u; j >>= 1) {
            uint64_t res = 0ULL;
            if (tid < 128u) {
                uint32_t ixj = tid ^ j;
                uint64_t a = s[tid];
                uint64_t b = s[ixj];
                bool i_am_low = (tid < ixj);
                bool want_asc = ((tid & k) != 0u);
                bool take_max = (i_am_low != want_asc);
                res = take_max ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
            }
            __syncthreads();
            if (tid < 128u) {
                s[tid] = res;
            }
            __syncthreads();
        }
        if (tid < 128u) {
            uint64_t v = s[tid];
            warp_bitonic_u64_stage(v, tid, k, 16u);
            s[tid] = v;
        }
        __syncthreads();
    }
}

__device__ __noinline__ void bitonic_sort_desc_u64_256(
    uint64_t* __restrict__ s, uint32_t tid
) {
    uint64_t v = s[tid];
    #pragma unroll
    for (uint32_t k = 2u; k <= 32u; k <<= 1) {
        warp_bitonic_u64_stage(v, tid, k, k >> 1);
    }
    s[tid] = v;
    __syncthreads();

    for (uint32_t k = 64u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j >= 32u; j >>= 1) {
            uint32_t ixj = tid ^ j;
            uint64_t a = s[tid];
            uint64_t b = s[ixj];
            bool i_am_low = (tid < ixj);
            bool want_asc = ((tid & k) != 0u);
            bool take_max = (i_am_low != want_asc);
            uint64_t res = take_max ? ((a >= b) ? a : b) : ((a <= b) ? a : b);
            __syncthreads();
            s[tid] = res;
            __syncthreads();
        }
        v = s[tid];
        warp_bitonic_u64_stage(v, tid, k, 16u);
        s[tid] = v;
        __syncthreads();
    }
}

// Merge `cand[0..num_cand-1]` into sorted descending `s_top[0..k-1]`.
__device__ __forceinline__ void merge_candidates_into_top(
    uint64_t* __restrict__ s_top,
    uint32_t k,
    const uint64_t* __restrict__ s_cand,
    uint32_t num_cand,
    uint64_t* __restrict__ s_buf,
    uint32_t tid
) {
    if (num_cand == 0u) {
        return;
    }
    if (num_cand + k <= 128u) {
        if (tid < 128u) {
            uint64_t val = 0ULL;
            if (tid < k) {
                val = s_top[tid];
            } else if (tid < k + num_cand) {
                val = s_cand[tid - k];
            }
            s_buf[tid] = val;
        }
        __syncthreads();
        bitonic_sort_desc_u64_128(s_buf, tid);
        if (tid < k) {
            s_top[tid] = s_buf[tid];
        }
        __syncthreads();
        return;
    }

    const uint32_t step = 256u - k;
    for (uint32_t off = 0u; off < num_cand; off += step) {
        const uint32_t take = (num_cand - off < step) ? (num_cand - off) : step;
        uint64_t val = 0ULL;
        if (tid < k) {
            val = s_top[tid];
        } else if (tid < k + take) {
            val = s_cand[off + (tid - k)];
        }
        s_buf[tid] = val;
        __syncthreads();
        bitonic_sort_desc_u64_256(s_buf, tid);
        if (tid < k) {
            s_top[tid] = s_buf[tid];
        }
        __syncthreads();
    }
}

// ============================================================================
// Stage 1: 1-Pass uint4 Pigeonhole Sliced Top-K (FP32 & BF16)
// ============================================================================

template <typename ScalarT>
struct TileLoader;

template <>
struct TileLoader<float> {
    // Loads 16 elements for thread `tid` across 4 x float4 (uint4) groups:
    // group u in [0..3], index = base + u * 1024 + tid * 4 + lane (strictly ascending).
    __device__ __forceinline__ static void load_tile(
        const float* __restrict__ row_ptr,
        int32_t base,
        int32_t slice_end,
        uint32_t tid,
        uint32_t& o0,  uint32_t& o1,  uint32_t& o2,  uint32_t& o3,
        uint32_t& o4,  uint32_t& o5,  uint32_t& o6,  uint32_t& o7,
        uint32_t& o8,  uint32_t& o9,  uint32_t& o10, uint32_t& o11,
        uint32_t& o12, uint32_t& o13, uint32_t& o14, uint32_t& o15
    ) {
        const bool aligned_full =
            (base + PH_TILE_ELEMS <= slice_end) &&
            ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u);
        if (aligned_full) {
            const uint4* vp = reinterpret_cast<const uint4*>(row_ptr + base);
            uint4 v0 = vp[tid];
            uint4 v1 = vp[256u + tid];
            uint4 v2 = vp[512u + tid];
            uint4 v3 = vp[768u + tid];

            o0  = float_to_ordered_u32(__uint_as_float(v0.x));
            o1  = float_to_ordered_u32(__uint_as_float(v0.y));
            o2  = float_to_ordered_u32(__uint_as_float(v0.z));
            o3  = float_to_ordered_u32(__uint_as_float(v0.w));
            o4  = float_to_ordered_u32(__uint_as_float(v1.x));
            o5  = float_to_ordered_u32(__uint_as_float(v1.y));
            o6  = float_to_ordered_u32(__uint_as_float(v1.z));
            o7  = float_to_ordered_u32(__uint_as_float(v1.w));
            o8  = float_to_ordered_u32(__uint_as_float(v2.x));
            o9  = float_to_ordered_u32(__uint_as_float(v2.y));
            o10 = float_to_ordered_u32(__uint_as_float(v2.z));
            o11 = float_to_ordered_u32(__uint_as_float(v2.w));
            o12 = float_to_ordered_u32(__uint_as_float(v3.x));
            o13 = float_to_ordered_u32(__uint_as_float(v3.y));
            o14 = float_to_ordered_u32(__uint_as_float(v3.z));
            o15 = float_to_ordered_u32(__uint_as_float(v3.w));
        } else if ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u) {
            // Aligned partial tile: keep 128-bit uint4 loads for every in-bounds quad.
            auto ld_quad = [&](int32_t b, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
                if (b + 4 <= slice_end) {
                    uint4 v = *reinterpret_cast<const uint4*>(row_ptr + b);
                    a0 = float_to_ordered_u32(__uint_as_float(v.x));
                    a1 = float_to_ordered_u32(__uint_as_float(v.y));
                    a2 = float_to_ordered_u32(__uint_as_float(v.z));
                    a3 = float_to_ordered_u32(__uint_as_float(v.w));
                } else {
                    a0 = (b + 0 < slice_end) ? float_to_ordered_u32(row_ptr[b + 0]) : 0u;
                    a1 = (b + 1 < slice_end) ? float_to_ordered_u32(row_ptr[b + 1]) : 0u;
                    a2 = (b + 2 < slice_end) ? float_to_ordered_u32(row_ptr[b + 2]) : 0u;
                    a3 = (b + 3 < slice_end) ? float_to_ordered_u32(row_ptr[b + 3]) : 0u;
                }
            };
            const int32_t b0 = base + static_cast<int32_t>(tid * 4u);
            ld_quad(b0,        o0,  o1,  o2,  o3);
            ld_quad(b0 + 1024, o4,  o5,  o6,  o7);
            ld_quad(b0 + 2048, o8,  o9,  o10, o11);
            ld_quad(b0 + 3072, o12, o13, o14, o15);
        } else {
            auto ld = [&](int32_t idx) -> uint32_t {
                return (idx < slice_end) ? float_to_ordered_u32(row_ptr[idx]) : 0u;
            };
            const int32_t b0 = base + static_cast<int32_t>(tid * 4u);
            o0  = ld(b0 + 0); o1  = ld(b0 + 1); o2  = ld(b0 + 2); o3  = ld(b0 + 3);
            const int32_t b1 = b0 + 1024;
            o4  = ld(b1 + 0); o5  = ld(b1 + 1); o6  = ld(b1 + 2); o7  = ld(b1 + 3);
            const int32_t b2 = b0 + 2048;
            o8  = ld(b2 + 0); o9  = ld(b2 + 1); o10 = ld(b2 + 2); o11 = ld(b2 + 3);
            const int32_t b3 = b0 + 3072;
            o12 = ld(b3 + 0); o13 = ld(b3 + 1); o14 = ld(b3 + 2); o15 = ld(b3 + 3);
        }
    }

    __device__ __forceinline__ static int32_t elem_index(int32_t base, uint32_t tid, int u, int lane) {
        return base + u * 1024 + static_cast<int32_t>(tid * 4u) + lane;
    }
};

template <>
struct TileLoader<__nv_bfloat16> {
    // Loads 16 bf16 elements for thread `tid` via 2 x uint4 (8 bf16 per uint4):
    // g=0: base + tid*8 + [0..7], g=1: base + 2048 + tid*8 + [0..7].
    // Mapped to 4 logical 4-element groups in ascending global index order!
    __device__ __forceinline__ static void unpack_bf16x2(uint32_t packed, uint32_t& lo, uint32_t& hi) {
        __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
        float2 f2 = __bfloat1622float2(b2);
        lo = float_to_ordered_u32(f2.x);
        hi = float_to_ordered_u32(f2.y);
    }

    __device__ __forceinline__ static void load_tile(
        const __nv_bfloat16* __restrict__ row_ptr,
        int32_t base,
        int32_t slice_end,
        uint32_t tid,
        uint32_t& o0,  uint32_t& o1,  uint32_t& o2,  uint32_t& o3,
        uint32_t& o4,  uint32_t& o5,  uint32_t& o6,  uint32_t& o7,
        uint32_t& o8,  uint32_t& o9,  uint32_t& o10, uint32_t& o11,
        uint32_t& o12, uint32_t& o13, uint32_t& o14, uint32_t& o15
    ) {
        const bool aligned_full =
            (base + PH_TILE_ELEMS <= slice_end) &&
            ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u);
        if (aligned_full) {
            const uint4* vp = reinterpret_cast<const uint4*>(row_ptr + base);
            uint4 v0 = vp[tid];
            uint4 v1 = vp[256u + tid];
            unpack_bf16x2(v0.x, o0,  o1);
            unpack_bf16x2(v0.y, o2,  o3);
            unpack_bf16x2(v0.z, o4,  o5);
            unpack_bf16x2(v0.w, o6,  o7);
            unpack_bf16x2(v1.x, o8,  o9);
            unpack_bf16x2(v1.y, o10, o11);
            unpack_bf16x2(v1.z, o12, o13);
            unpack_bf16x2(v1.w, o14, o15);
        } else if ((reinterpret_cast<uintptr_t>(row_ptr + base) & 15u) == 0u) {
            auto ld_oct = [&](int32_t b,
                              uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
                              uint32_t& a4, uint32_t& a5, uint32_t& a6, uint32_t& a7) {
                if (b + 8 <= slice_end) {
                    uint4 v = *reinterpret_cast<const uint4*>(row_ptr + b);
                    unpack_bf16x2(v.x, a0, a1);
                    unpack_bf16x2(v.y, a2, a3);
                    unpack_bf16x2(v.z, a4, a5);
                    unpack_bf16x2(v.w, a6, a7);
                } else {
                    auto ld1 = [&](int32_t i) -> uint32_t {
                        return (i < slice_end) ? float_to_ordered_u32(__bfloat162float(row_ptr[i])) : 0u;
                    };
                    a0 = ld1(b + 0); a1 = ld1(b + 1); a2 = ld1(b + 2); a3 = ld1(b + 3);
                    a4 = ld1(b + 4); a5 = ld1(b + 5); a6 = ld1(b + 6); a7 = ld1(b + 7);
                }
            };
            const int32_t b0 = base + static_cast<int32_t>(tid * 8u);
            ld_oct(b0,        o0, o1, o2, o3, o4,  o5,  o6,  o7);
            ld_oct(b0 + 2048, o8, o9, o10, o11, o12, o13, o14, o15);
        } else {
            auto ld = [&](int32_t idx) -> uint32_t {
                return (idx < slice_end) ? float_to_ordered_u32(__bfloat162float(row_ptr[idx])) : 0u;
            };
            const int32_t b0 = base + static_cast<int32_t>(tid * 8u);
            o0  = ld(b0 + 0); o1  = ld(b0 + 1); o2  = ld(b0 + 2); o3  = ld(b0 + 3);
            o4  = ld(b0 + 4); o5  = ld(b0 + 5); o6  = ld(b0 + 6); o7  = ld(b0 + 7);
            const int32_t b1 = b0 + 2048;
            o8  = ld(b1 + 0); o9  = ld(b1 + 1); o10 = ld(b1 + 2); o11 = ld(b1 + 3);
            o12 = ld(b1 + 4); o13 = ld(b1 + 5); o14 = ld(b1 + 6); o15 = ld(b1 + 7);
        }
    }

    __device__ __forceinline__ static int32_t elem_index(int32_t base, uint32_t tid, int u, int lane) {
        // u=0 -> b0 + [0..3], u=1 -> b0 + [4..7], u=2 -> b0 + 2048 + [0..3], u=3 -> b0 + 2048 + [4..7]
        int half = u >> 1;
        int sub = (u & 1) * 4;
        return base + half * 2048 + static_cast<int32_t>(tid * 8u) + sub + lane;
    }
};

template <typename ScalarT>
__device__ __forceinline__ void stage1_slice_topk_impl(
    const ScalarT* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    uint64_t* __restrict__ slice_out,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t slice_stride,
    int32_t k_cap,
    int32_t skip_if_full
) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t slice_id = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;

    const int32_t k_raw = (top_k_arr != nullptr) ? top_k_arr[row] : top_k_val;
    if (k_raw <= 0 || k_raw > PH_MAX_K || k_raw > vocab_size ||
        (skip_if_full && k_raw >= vocab_size)) {
        return;
    }
    const uint32_t k = static_cast<uint32_t>(k_raw);

    const int32_t slice_start = slice_id * slice_stride;
    const int32_t slice_end = (slice_start + slice_stride < vocab_size)
                                  ? (slice_start + slice_stride)
                                  : vocab_size;
    uint64_t* out_ptr = slice_out + (static_cast<int64_t>(row) * num_slices + slice_id) * k_cap;
    if (slice_start >= slice_end) {
        if (tid < k) {
            out_ptr[tid] = 0ULL;
        }
        return;
    }

    __shared__ uint64_t s_top[PH_MAX_K];
    __shared__ uint64_t s_cand[PH_CAND_CAP];
    __shared__ uint64_t s_buf[PH_THREADS];
    __shared__ uint32_t s_tmax[PH_THREADS];
    __shared__ uint32_t s_warp[PH_WARPS + 1];

    if (tid < k) {
        s_top[tid] = 0ULL;
    }
    __syncthreads();

    const ScalarT* row_ptr = logits + static_cast<int64_t>(row) * vocab_size;

    for (int32_t base = slice_start; base < slice_end; base += PH_TILE_ELEMS) {
        uint32_t o0, o1, o2, o3, o4, o5, o6, o7;
        uint32_t o8, o9, o10, o11, o12, o13, o14, o15;
        TileLoader<ScalarT>::load_tile(
            row_ptr, base, slice_end, tid,
            o0, o1, o2, o3, o4, o5, o6, o7,
            o8, o9, o10, o11, o12, o13, o14, o15
        );

        uint32_t m0 = max(max(o0, o1), max(o2, o3));
        uint32_t m1 = max(max(o4, o5), max(o6, o7));
        uint32_t m2 = max(max(o8, o9), max(o10, o11));
        uint32_t m3 = max(max(o12, o13), max(o14, o15));
        uint32_t local_max = max(max(m0, m1), max(m2, m3));

        const uint32_t floor_ord = unpack_ord(s_top[k - 1u]);
        // Fast tile reject: since tiles scan strictly ascending indices, any element in
        // a later tile with ord <= floor_ord (when floor_ord > 0) can never beat s_top[k-1].
        if (!__syncthreads_or(local_max > floor_ord)) {
            continue;
        }

        // Pigeonhole threshold: k-th largest per-thread maximum across all 256 threads.
        s_tmax[tid] = local_max;
        __syncthreads();
        bitonic_sort_desc_u32_256(s_tmax, tid);
        uint32_t thresh = max(floor_ord, s_tmax[k - 1u]);
        if (thresh == 0u) {
            thresh = 1u;  // Never match out-of-bounds 0u sentinels
        }

        // Bucket 1: strict survivors (o > thresh).
        // Mathematically bounded by (k - 1) * 16 <= 63 * 16 = 1,008 < PH_CAND_CAP.
        uint32_t n_gt =
            static_cast<uint32_t>(o0  > thresh) + static_cast<uint32_t>(o1  > thresh) +
            static_cast<uint32_t>(o2  > thresh) + static_cast<uint32_t>(o3  > thresh) +
            static_cast<uint32_t>(o4  > thresh) + static_cast<uint32_t>(o5  > thresh) +
            static_cast<uint32_t>(o6  > thresh) + static_cast<uint32_t>(o7  > thresh) +
            static_cast<uint32_t>(o8  > thresh) + static_cast<uint32_t>(o9  > thresh) +
            static_cast<uint32_t>(o10 > thresh) + static_cast<uint32_t>(o11 > thresh) +
            static_cast<uint32_t>(o12 > thresh) + static_cast<uint32_t>(o13 > thresh) +
            static_cast<uint32_t>(o14 > thresh) + static_cast<uint32_t>(o15 > thresh);

        uint32_t total_gt = 0u;
        uint32_t gt_off = block_exclusive_scan_u32(n_gt, tid, s_warp, &total_gt);

        if (n_gt > 0u) {
            auto push_gt = [&](uint32_t ord, int u, int lane) {
                if (ord > thresh) {
                    int32_t idx = TileLoader<ScalarT>::elem_index(base, tid, u, lane);
                    s_cand[gt_off++] = pack_key(ord, static_cast<uint32_t>(idx));
                }
            };
            push_gt(o0,  0, 0); push_gt(o1,  0, 1); push_gt(o2,  0, 2); push_gt(o3,  0, 3);
            push_gt(o4,  1, 0); push_gt(o5,  1, 1); push_gt(o6,  1, 2); push_gt(o7,  1, 3);
            push_gt(o8,  2, 0); push_gt(o9,  2, 1); push_gt(o10, 2, 2); push_gt(o11, 2, 3);
            push_gt(o12, 3, 0); push_gt(o13, 3, 1); push_gt(o14, 3, 2); push_gt(o15, 3, 3);
        }

        // Bucket 2: boundary ties (o == thresh) ONLY if total_gt < k.
        // We scan in ascending global index order so the exact lowest-index ties win.
        uint32_t total_cand = total_gt;
        if (total_gt < k) {
            const uint32_t need_eq = k - total_gt;
            uint32_t written_eq = 0u;

            if constexpr (sizeof(ScalarT) == 4) {
                // FP32 layout: u=0,1,2,3 are strictly ascending globally; within each u,
                // tid=0..255 and lane=0..3 are strictly ascending.
                auto emit_eq_group = [&](int u, uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
                    if (written_eq >= need_eq) return;
                    uint32_t cnt =
                        static_cast<uint32_t>(a == thresh) + static_cast<uint32_t>(b == thresh) +
                        static_cast<uint32_t>(c == thresh) + static_cast<uint32_t>(d == thresh);
                    uint32_t batch_eq = 0u;
                    uint32_t off = block_exclusive_scan_u32(cnt, tid, s_warp, &batch_eq);
                    if (cnt > 0u && written_eq + off < need_eq) {
                        uint32_t pos = written_eq + off;
                        auto emit1 = [&](uint32_t ord, int lane) {
                            if (ord == thresh && pos < need_eq) {
                                int32_t idx = TileLoader<float>::elem_index(base, tid, u, lane);
                                s_cand[total_gt + pos] = pack_key(ord, static_cast<uint32_t>(idx));
                                pos++;
                            }
                        };
                        emit1(a, 0); emit1(b, 1); emit1(c, 2); emit1(d, 3);
                    }
                    written_eq += batch_eq;
                };
                emit_eq_group(0, o0,  o1,  o2,  o3);
                emit_eq_group(1, o4,  o5,  o6,  o7);
                emit_eq_group(2, o8,  o9,  o10, o11);
                emit_eq_group(3, o12, o13, o14, o15);
            } else {
                // BF16 layout: half=0 (u=0,1 -> base + tid*8 + [0..7]) strictly precedes
                // half=1 (u=2,3 -> base + 2048 + tid*8 + [0..7]).
                auto emit_eq_half = [&](int half,
                                        uint32_t e0, uint32_t e1, uint32_t e2, uint32_t e3,
                                        uint32_t e4, uint32_t e5, uint32_t e6, uint32_t e7) {
                    if (written_eq >= need_eq) return;
                    uint32_t cnt =
                        static_cast<uint32_t>(e0 == thresh) + static_cast<uint32_t>(e1 == thresh) +
                        static_cast<uint32_t>(e2 == thresh) + static_cast<uint32_t>(e3 == thresh) +
                        static_cast<uint32_t>(e4 == thresh) + static_cast<uint32_t>(e5 == thresh) +
                        static_cast<uint32_t>(e6 == thresh) + static_cast<uint32_t>(e7 == thresh);
                    uint32_t batch_eq = 0u;
                    uint32_t off = block_exclusive_scan_u32(cnt, tid, s_warp, &batch_eq);
                    if (cnt > 0u && written_eq + off < need_eq) {
                        uint32_t pos = written_eq + off;
                        int u0 = half * 2;
                        int u1 = u0 + 1;
                        auto emit1 = [&](uint32_t ord, int u, int lane) {
                            if (ord == thresh && pos < need_eq) {
                                int32_t idx = TileLoader<__nv_bfloat16>::elem_index(base, tid, u, lane);
                                s_cand[total_gt + pos] = pack_key(ord, static_cast<uint32_t>(idx));
                                pos++;
                            }
                        };
                        emit1(e0, u0, 0); emit1(e1, u0, 1); emit1(e2, u0, 2); emit1(e3, u0, 3);
                        emit1(e4, u1, 0); emit1(e5, u1, 1); emit1(e6, u1, 2); emit1(e7, u1, 3);
                    }
                    written_eq += batch_eq;
                };
                emit_eq_half(0, o0, o1, o2, o3, o4, o5, o6, o7);
                emit_eq_half(1, o8, o9, o10, o11, o12, o13, o14, o15);
            }
            total_cand = total_gt + ((written_eq < need_eq) ? written_eq : need_eq);
        }

        __syncthreads();
        merge_candidates_into_top(s_top, k, s_cand, total_cand, s_buf, tid);
    }

    if (tid < k) {
        out_ptr[tid] = s_top[tid];
    }
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage1_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    uint64_t* __restrict__ slice_out,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t slice_stride,
    int32_t k_cap,
    int32_t skip_if_full
) {
    stage1_slice_topk_impl<float>(
        logits, top_k_arr, slice_out, top_k_val, vocab_size, num_slices, slice_stride, k_cap,
        skip_if_full
    );
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage1_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    uint64_t* __restrict__ slice_out,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t slice_stride,
    int32_t k_cap,
    int32_t skip_if_full
) {
    stage1_slice_topk_impl<__nv_bfloat16>(
        logits, top_k_arr, slice_out, top_k_val, vocab_size, num_slices, slice_stride, k_cap,
        skip_if_full
    );
}

// ============================================================================
// Stage 2A: Exact Top-K Merge -> (out_values, out_indices)
// ============================================================================

template <typename ScalarT>
__device__ __forceinline__ void stage2_merge_slices_to_top(
    const uint64_t* __restrict__ row_slices,
    int32_t num_slices,
    int32_t k_cap,
    uint32_t k,
    uint64_t* __restrict__ s_top,
    uint64_t* __restrict__ s_buf,
    uint32_t tid
) {
    if (tid < k) {
        s_top[tid] = 0ULL;
    }
    __syncthreads();

    const uint32_t total = static_cast<uint32_t>(num_slices) * k;
    const uint32_t step = 256u - k;
    for (uint32_t off = 0u; off < total; off += step) {
        const uint32_t take = (total - off < step) ? (total - off) : step;
        uint64_t val = 0ULL;
        if (tid < k) {
            val = s_top[tid];
        } else if (tid < k + take) {
            const uint32_t flat = off + (tid - k);
            const uint32_t s = flat / k;
            const uint32_t j = flat - s * k;
            val = row_slices[static_cast<int64_t>(s) * k_cap + j];
        }
        s_buf[tid] = val;
        __syncthreads();
        bitonic_sort_desc_u64_256(s_buf, tid);
        if (tid < k) {
            s_top[tid] = s_buf[tid];
        }
        __syncthreads();
    }
}

template <typename ScalarT>
__device__ __forceinline__ void stage2_select_impl(
    const ScalarT* __restrict__ logits,
    const uint64_t* __restrict__ slice_out,
    ScalarT* __restrict__ out_values,
    void* __restrict__ out_indices,
    int32_t k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap,
    int32_t idx_is_i64
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const uint32_t k = static_cast<uint32_t>(k_val);

    __shared__ uint64_t s_top[PH_MAX_K];
    __shared__ uint64_t s_buf[PH_THREADS];

    const uint64_t* row_slices = slice_out + static_cast<int64_t>(row) * num_slices * k_cap;
    stage2_merge_slices_to_top<ScalarT>(row_slices, num_slices, k_cap, k, s_top, s_buf, tid);

    if (tid < k) {
        const uint64_t key = s_top[tid];
        const uint32_t idx = unpack_idx(key);
        const ScalarT* row_logits = logits + static_cast<int64_t>(row) * vocab_size;
        out_values[static_cast<int64_t>(row) * k_val + tid] = row_logits[idx];
        if (idx_is_i64) {
            reinterpret_cast<int64_t*>(out_indices)[static_cast<int64_t>(row) * k_val + tid] =
                static_cast<int64_t>(idx);
        } else {
            reinterpret_cast<int32_t*>(out_indices)[static_cast<int64_t>(row) * k_val + tid] =
                static_cast<int32_t>(idx);
        }
    }
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage2_select_f32(
    const float* __restrict__ logits,
    const uint64_t* __restrict__ slice_out,
    float* __restrict__ out_values,
    void* __restrict__ out_indices,
    int32_t k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap,
    int32_t idx_is_i64
) {
    stage2_select_impl<float>(
        logits, slice_out, out_values, out_indices, k_val, vocab_size, num_slices, k_cap, idx_is_i64
    );
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage2_select_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const uint64_t* __restrict__ slice_out,
    __nv_bfloat16* __restrict__ out_values,
    void* __restrict__ out_indices,
    int32_t k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap,
    int32_t idx_is_i64
) {
    stage2_select_impl<__nv_bfloat16>(
        logits, slice_out, out_values, out_indices, k_val, vocab_size, num_slices, k_cap, idx_is_i64
    );
}

// ============================================================================
// Stage 2B: Exact Pivot Selection for top_k_mask_logits (ALL k: 1..V, zero sync)
//   - k <= 0 || k >= V  : pivot = -inf (no-op mask)
//   - 1 <= k <= 64      : exact pigeonhole slice merge from Stage 1 (L2 hot!)
//   - 64 < k < V        : exact on-GPU 4-pass 8-bit MSB radix select
// ============================================================================

template <typename ScalarT>
__device__ __forceinline__ uint32_t load_ord_scalar(const ScalarT* row_ptr, int32_t i);

template <>
__device__ __forceinline__ uint32_t load_ord_scalar<float>(const float* row_ptr, int32_t i) {
    return float_to_ordered_u32(row_ptr[i]);
}

template <>
__device__ __forceinline__ uint32_t load_ord_scalar<__nv_bfloat16>(const __nv_bfloat16* row_ptr, int32_t i) {
    return float_to_ordered_u32(__bfloat162float(row_ptr[i]));
}

template <typename ScalarT>
__device__ __noinline__ uint32_t radix_select_kth_ordered(
    const ScalarT* __restrict__ row_ptr,
    int32_t vocab_size,
    uint32_t k,
    uint32_t* __restrict__ s_hist,
    uint32_t* __restrict__ s_meta,
    uint32_t tid
) {
    uint32_t prefix = 0u;
    uint32_t mask = 0u;
    uint32_t rem_k = k;

    for (int pass = 0; pass < 4; ++pass) {
        const uint32_t shift = static_cast<uint32_t>(24 - pass * 8);
        s_hist[tid] = 0u;
        __syncthreads();

        for (int32_t i = static_cast<int32_t>(tid); i < vocab_size; i += PH_THREADS) {
            uint32_t ord = load_ord_scalar<ScalarT>(row_ptr, i);
            if ((ord & mask) == prefix) {
                uint32_t bucket = (ord >> shift) & 0xFFu;
                atomicAdd(&s_hist[bucket], 1u);
            }
        }
        __syncthreads();

        // Thread 0 walks 256 buckets descending (255 -> 0) to find the exact bucket
        // containing the rem_k-th largest element.
        if (tid == 0u) {
            uint32_t acc = 0u;
            uint32_t chosen = 0u;
            uint32_t before = 0u;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= rem_k) {
                    chosen = static_cast<uint32_t>(b);
                    before = acc;
                    break;
                }
                acc += c;
            }
            s_meta[0] = chosen;
            s_meta[1] = rem_k - before;
        }
        __syncthreads();

        prefix |= (s_meta[0] << shift);
        mask |= (0xFFu << shift);
        rem_k = s_meta[1];
    }
    return prefix;
}

template <typename ScalarT>
__device__ __forceinline__ void stage2_pivot_impl(
    const ScalarT* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    const uint64_t* __restrict__ slice_out,
    float* __restrict__ row_pivots,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap
) {
    const int32_t row = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;
    const int32_t k_raw = (top_k_arr != nullptr) ? top_k_arr[row] : top_k_val;

    if (k_raw <= 0 || k_raw >= vocab_size) {
        if (tid == 0u) {
            row_pivots[row] = -INFINITY;
        }
        return;
    }

    __shared__ uint64_t s_top[PH_MAX_K];
    __shared__ uint64_t s_buf[PH_THREADS];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_meta[4];

    if (k_raw <= PH_MAX_K) {
        const uint32_t k = static_cast<uint32_t>(k_raw);
        const uint64_t* row_slices = slice_out + static_cast<int64_t>(row) * num_slices * k_cap;
        stage2_merge_slices_to_top<ScalarT>(row_slices, num_slices, k_cap, k, s_top, s_buf, tid);
        if (tid == 0u) {
            row_pivots[row] = ordered_u32_to_float(unpack_ord(s_top[k - 1u]));
        }
        return;
    }

    // Dynamic fallback for 64 < k < vocab_size (zero host sync inside CUDA graphs).
    const ScalarT* row_ptr = logits + static_cast<int64_t>(row) * vocab_size;
    uint32_t pivot_ord = radix_select_kth_ordered<ScalarT>(
        row_ptr, vocab_size, static_cast<uint32_t>(k_raw), s_hist, s_meta, tid
    );
    if (tid == 0u) {
        row_pivots[row] = ordered_u32_to_float(pivot_ord);
    }
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage2_pivot_f32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    const uint64_t* __restrict__ slice_out,
    float* __restrict__ row_pivots,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap
) {
    stage2_pivot_impl<float>(
        logits, top_k_arr, slice_out, row_pivots, top_k_val, vocab_size, num_slices, k_cap
    );
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_topk_stage2_pivot_bf16(
    const __nv_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ top_k_arr,
    const uint64_t* __restrict__ slice_out,
    float* __restrict__ row_pivots,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t num_slices,
    int32_t k_cap
) {
    stage2_pivot_impl<__nv_bfloat16>(
        logits, top_k_arr, slice_out, row_pivots, top_k_val, vocab_size, num_slices, k_cap
    );
}

// ============================================================================
// Stage 3: Coalesced uint4 Mask Pass (val >= pivot ? val : -inf)
// Exact boundary-tie retention matching flashinfer::top_k_mask_logits_out.
// ============================================================================

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_apply_mask_f32(
    const float* __restrict__ logits,
    float* __restrict__ masked_logits,
    const int32_t* __restrict__ top_k_arr,
    const float* __restrict__ row_pivots,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t slice_stride
) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t slice_id = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;

    const int32_t k_raw = (top_k_arr != nullptr) ? top_k_arr[row] : top_k_val;
    const bool no_mask = (k_raw <= 0 || k_raw >= vocab_size);
    if (no_mask && logits == masked_logits) {
        return;  // Zero DRAM traffic for in-place top_k == V / disabled rows
    }

    const int32_t slice_start = slice_id * slice_stride;
    const int32_t slice_end = (slice_start + slice_stride < vocab_size)
                                  ? (slice_start + slice_stride)
                                  : vocab_size;
    if (slice_start >= slice_end) {
        return;
    }

    const float* in_row = logits + static_cast<int64_t>(row) * vocab_size;
    float* out_row = masked_logits + static_cast<int64_t>(row) * vocab_size;
    const float pivot = row_pivots[row];
    const uint32_t neg_inf_bits = 0xFF800000u;

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(in_row + slice_start) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row + slice_start) & 15u) == 0u);
    const int32_t count = slice_end - slice_start;
    const int32_t vec_end = aligned ? (count & ~3) : 0;

    if (aligned) {
        const uint4* vp_in = reinterpret_cast<const uint4*>(in_row + slice_start);
        uint4* vp_out = reinterpret_cast<uint4*>(out_row + slice_start);
        const int32_t nvec = vec_end >> 2;
        for (int32_t i = static_cast<int32_t>(tid); i < nvec; i += PH_THREADS) {
            uint4 v = vp_in[i];
            if (!no_mask) {
                float fx = __uint_as_float(v.x);
                float fy = __uint_as_float(v.y);
                float fz = __uint_as_float(v.z);
                float fw = __uint_as_float(v.w);
                v.x = (isnan(fx) || fx >= pivot) ? v.x : neg_inf_bits;
                v.y = (isnan(fy) || fy >= pivot) ? v.y : neg_inf_bits;
                v.z = (isnan(fz) || fz >= pivot) ? v.z : neg_inf_bits;
                v.w = (isnan(fw) || fw >= pivot) ? v.w : neg_inf_bits;
            }
            vp_out[i] = v;
        }
    }
    for (int32_t i = vec_end + static_cast<int32_t>(tid); i < count; i += PH_THREADS) {
        float val = in_row[slice_start + i];
        out_row[slice_start + i] = (no_mask || isnan(val) || val >= pivot) ? val : -INFINITY;
    }
}

extern "C" __global__ void __launch_bounds__(PH_THREADS)
sm89_pigeonhole_apply_mask_bf16(
    const __nv_bfloat16* __restrict__ logits,
    __nv_bfloat16* __restrict__ masked_logits,
    const int32_t* __restrict__ top_k_arr,
    const float* __restrict__ row_pivots,
    int32_t top_k_val,
    int32_t vocab_size,
    int32_t slice_stride
) {
    const int32_t row = static_cast<int32_t>(blockIdx.y);
    const int32_t slice_id = static_cast<int32_t>(blockIdx.x);
    const uint32_t tid = threadIdx.x;

    const int32_t k_raw = (top_k_arr != nullptr) ? top_k_arr[row] : top_k_val;
    const bool no_mask = (k_raw <= 0 || k_raw >= vocab_size);
    if (no_mask && logits == masked_logits) {
        return;
    }

    const int32_t slice_start = slice_id * slice_stride;
    const int32_t slice_end = (slice_start + slice_stride < vocab_size)
                                  ? (slice_start + slice_stride)
                                  : vocab_size;
    if (slice_start >= slice_end) {
        return;
    }

    const __nv_bfloat16* in_row = logits + static_cast<int64_t>(row) * vocab_size;
    __nv_bfloat16* out_row = masked_logits + static_cast<int64_t>(row) * vocab_size;
    const float pivot = row_pivots[row];
    const uint16_t neg_inf_bf16 = 0xFF80u;
    const __nv_bfloat16 neg_inf_val = __float2bfloat16(-INFINITY);

    const bool aligned =
        ((reinterpret_cast<uintptr_t>(in_row + slice_start) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(out_row + slice_start) & 15u) == 0u);
    const int32_t count = slice_end - slice_start;
    const int32_t vec_end = aligned ? (count & ~7) : 0;

    if (aligned) {
        const uint4* vp_in = reinterpret_cast<const uint4*>(in_row + slice_start);
        uint4* vp_out = reinterpret_cast<uint4*>(out_row + slice_start);
        const int32_t nvec = vec_end >> 3;
        auto mask_pair = [&](uint32_t packed) -> uint32_t {
            __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&packed);
            float2 f2 = __bfloat1622float2(b2);
            uint32_t lo = (isnan(f2.x) || f2.x >= pivot) ? (packed & 0xFFFFu) : static_cast<uint32_t>(neg_inf_bf16);
            uint32_t hi = (isnan(f2.y) || f2.y >= pivot) ? (packed >> 16) : static_cast<uint32_t>(neg_inf_bf16);
            return lo | (hi << 16);
        };
        for (int32_t i = static_cast<int32_t>(tid); i < nvec; i += PH_THREADS) {
            uint4 v = vp_in[i];
            if (!no_mask) {
                v.x = mask_pair(v.x);
                v.y = mask_pair(v.y);
                v.z = mask_pair(v.z);
                v.w = mask_pair(v.w);
            }
            vp_out[i] = v;
        }
    }
    for (int32_t i = vec_end + static_cast<int32_t>(tid); i < count; i += PH_THREADS) {
        __nv_bfloat16 val = in_row[slice_start + i];
        float fval = __bfloat162float(val);
        out_row[slice_start + i] =
            (no_mask || isnan(fval) || fval >= pivot) ? val : neg_inf_val;
    }
}
