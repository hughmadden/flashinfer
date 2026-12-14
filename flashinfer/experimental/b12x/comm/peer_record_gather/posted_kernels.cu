// SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
// SPDX-License-Identifier: Apache-2.0
//
// SM89 PCIe posted-write P2P kernels for:
//   1. Published top-K candidate exchange (K1 push_candidates, K2 fused_owner_topk_push_selected, K3 wait_and_unpack)
//   2. KV record deduplication across slices + twin-link 2-hop posted P2P staging (D0..D4d, K5)

#include <stddef.h>
#include <stdint.h>

extern "C" {

// ---------------------------------------------------------------------------
// System-scope PTX primitives & SM89 topology helpers
// ---------------------------------------------------------------------------

__device__ __forceinline__ void st_release_sys_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_sys_u32(const uint32_t* ptr) {
    uint32_t out;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
    return out;
}

__device__ __forceinline__ void st_release_gpu_u32(uint32_t* ptr, uint32_t val) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(const uint32_t* ptr) {
    uint32_t out;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(out) : "l"(ptr) : "memory");
    return out;
}

__device__ __forceinline__ uint32_t atomic_add_acq_rel_gpu_u32(uint32_t* ptr, uint32_t val) {
    uint32_t prev;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(prev) : "l"(ptr), "r"(val) : "memory");
    return prev;
}

__device__ __forceinline__ bool seq_reached(uint32_t cur, uint32_t target) {
    return static_cast<int32_t>(cur - target) >= 0;
}

__device__ __forceinline__ void wait_seq_ge(const uint32_t* seq_ptr, uint32_t target) {
    while (!seq_reached(ld_acquire_sys_u32(seq_ptr), target)) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(64);
#endif
    }
}

__device__ __forceinline__ void wait_local_u32_ge_acq(const uint32_t* ptr, uint32_t target) {
    while (ld_acquire_gpu_u32(ptr) < target) {
#if __CUDA_ARCH__ >= 700
        __nanosleep(32);
#endif
    }
}

// IEEE float32 -> order-preserving uint32 key matching hyperflare_recipes.ordered_row_topk._ordered_key:
// - Positive values (including +0.0 -> 0x80000000, +inf -> 0xFF800000, +NaN) -> bits | 0x80000000
// - Negative values (including -0.0 -> 0x7FFFFFFF, -inf -> 0x007FFFFF, -NaN) -> ~bits
__device__ __forceinline__ uint32_t ordered_float_key(uint32_t bits) {
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// SM89 dual-socket twin bijection verified against gpu19 & gpu20 slow P2P links:
// 0<->7, 1<->4, 2<->6, 3<->5 (all cross-edges run at 21.9-22.7 GB/s; zero 10 GB/s slow links).
__device__ __forceinline__ uint32_t sm89_twin(uint32_t rank) {
    return (0x02315647u >> ((rank & 7u) << 2)) & 7u;
}

__device__ __forceinline__ bool resolve_valid_rank(
    const int64_t* rank_ptr,
    uint32_t& rank,
    uint32_t world
) {
    if (rank_ptr != nullptr) {
        int64_t rv = *rank_ptr;
        if (rv < 0 || rv >= static_cast<int64_t>(world)) {
            return false;
        }
        rank = static_cast<uint32_t>(rv);
        return true;
    }
    return rank < world;
}

__device__ __forceinline__ uint32_t warp_reduce_max_u32(uint32_t v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, v, offset);
        if (o > v) v = o;
    }
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_sum_u32(uint32_t v) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
}

__device__ __forceinline__ void copy_bytes_v4(
    char* __restrict__ dst,
    const char* __restrict__ src,
    uint64_t nbytes,
    uint32_t tid,
    uint32_t nthreads
) {
    if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u) {
        uint64_t nvecs = nbytes >> 4;
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        for (uint64_t i = tid; i < nvecs; i += nthreads) {
            d4[i] = s4[i];
        }
        uint64_t rem_start = nvecs << 4;
        for (uint64_t i = rem_start + tid; i < nbytes; i += nthreads) {
            dst[i] = src[i];
        }
    } else if (((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 3u) == 0u) {
        uint64_t nwords = nbytes >> 2;
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        for (uint64_t i = tid; i < nwords; i += nthreads) {
            d4[i] = s4[i];
        }
        uint64_t rem_start = nwords << 2;
        for (uint64_t i = rem_start + tid; i < nbytes; i += nthreads) {
            dst[i] = src[i];
        }
    } else {
        for (uint64_t i = tid; i < nbytes; i += nthreads) {
            dst[i] = src[i];
        }
    }
}

// Copy single 576B record (36 x uint4 = 9 x 64B cache lines) cleanly using a warp (32 lanes).
__device__ __forceinline__ void copy_576b_warp(
    char* __restrict__ dst,
    const char* __restrict__ src,
    uint32_t lane
) {
    uintptr_t bits = reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src);
    if ((bits & 15u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4 v0 = s4[lane];
        uint4 v1;
        if (lane < 4u) {
            v1 = s4[32u + lane];
        }
        d4[lane] = v0;
        if (lane < 4u) {
            d4[32u + lane] = v1;
        }
    } else if ((bits & 3u) == 0u) {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
        for (uint32_t i = lane; i < 144u; i += 32u) {
            d4[i] = s4[i];
        }
    } else {
        uint8_t* d1 = reinterpret_cast<uint8_t*>(dst);
        const uint8_t* s1 = reinterpret_cast<const uint8_t*>(src);
        for (uint32_t i = lane; i < 576u; i += 32u) {
            d1[i] = s1[i];
        }
    }
}

__device__ __forceinline__ void zero_576b_warp(
    char* __restrict__ dst,
    uint32_t lane
) {
    uintptr_t bits = reinterpret_cast<uintptr_t>(dst);
    if ((bits & 15u) == 0u) {
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        uint4 z = make_uint4(0u, 0u, 0u, 0u);
        d4[lane] = z;
        if (lane < 4u) {
            d4[32u + lane] = z;
        }
    } else if ((bits & 3u) == 0u) {
        uint32_t* d4 = reinterpret_cast<uint32_t*>(dst);
        for (uint32_t i = lane; i < 144u; i += 32u) {
            d4[i] = 0u;
        }
    } else {
        uint8_t* d1 = reinterpret_cast<uint8_t*>(dst);
        for (uint32_t i = lane; i < 576u; i += 32u) {
            d1[i] = 0u;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel K1: Owner-side posted push for Phase 1 candidate exchange
// Grid: (world, ctas_per_peer), Block: 256 threads
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
posted_push_candidates(
    const uint64_t* __restrict__ packed,      // [rows, K]
    const uint8_t* __restrict__ active,       // [rows]
    const int64_t* __restrict__ peer_bases,   // [world]
    const int64_t* __restrict__ rank_ptr,     // optional [1] rank tensor
    uint32_t rank,
    uint32_t world,
    uint32_t rows,
    uint32_t K,
    uint64_t p1_off0,
    uint64_t p1_off1,
    uint64_t meta_off0,
    uint64_t meta_off1,
    uint64_t p1_seq_off,
    uint64_t step_off,
    uint64_t arr_p1_off
) {
    if (!resolve_valid_rank(rank_ptr, rank, world)) return;
    uint32_t w = blockIdx.x;
    uint32_t cta_k = blockIdx.y;
    uint32_t ctas_per_peer = gridDim.y;
    uint32_t tid = threadIdx.x;

    const char* self_base = reinterpret_cast<const char*>(peer_bases[rank]);
    uint32_t epoch = (*reinterpret_cast<const uint32_t*>(self_base + step_off)) + 1u;
    uint32_t bank = epoch & 1u;
    uint64_t p1_off = bank ? p1_off1 : p1_off0;
    uint64_t meta_off = bank ? meta_off1 : meta_off0;

    char* dst_base = reinterpret_cast<char*>(peer_bases[w]);
    uint64_t* dst_p1 = reinterpret_cast<uint64_t*>(dst_base + p1_off);
    uint32_t* dst_meta = reinterpret_cast<uint32_t*>(dst_base + meta_off);

    uint32_t owner_rows = (rows + world - 1u) / world;

    __shared__ uint32_t s_max_nonpad[8];
    __shared__ uint32_t s_live_sum[8];
    __shared__ uint32_t s_flags[8];
    __shared__ uint32_t s_nonpad_len;
    __shared__ uint32_t s_meta_w1;
    __shared__ uint32_t s_active;

    for (uint32_t lr = cta_k; lr < owner_rows; lr += ctas_per_peer) {
        uint32_t global_row = w * owner_rows + lr;
        uint32_t dst_row = rank * owner_rows + lr;

        if (tid == 0u) {
            s_active = (global_row < rows && active[global_row]) ? 1u : 0u;
        }
        __syncthreads();

        if (!s_active) {
            if (tid == 0u) {
                dst_meta[dst_row * 2u + 0u] = 0xFFFFFFFFu;
                dst_meta[dst_row * 2u + 1u] = 0u;
            }
            __syncthreads();
            continue;
        }

        const uint64_t* src_row = packed + static_cast<uint64_t>(global_row) * K;
        uint32_t local_max_nonpad = 0u;
        uint32_t local_live = 0u;
        uint32_t local_flags = 0u;

        bool src_aligned16 = ((reinterpret_cast<uintptr_t>(src_row) & 15u) == 0u) && ((K & 1u) == 0u);
        if (src_aligned16) {
            uint32_t vec_cols = K >> 1;
            const uint4* src_v4 = reinterpret_cast<const uint4*>(src_row);
            for (uint32_t v = tid; v < vec_cols; v += 256u) {
                uint4 q = src_v4[v];
                uint32_t s0 = q.x;
                int32_t id0 = static_cast<int32_t>(q.y);
                uint32_t s1 = q.z;
                int32_t id1 = static_cast<int32_t>(q.w);

                bool pad0 = (s0 == 0xFF800000u && id0 == -1);
                bool pad1 = (s1 == 0xFF800000u && id1 == -1);
                uint32_t c0 = v * 2u;
                uint32_t c1 = c0 + 1u;
                if (!pad0) local_max_nonpad = c0 + 1u;
                if (!pad1) local_max_nonpad = c1 + 1u;

                bool live0 = (id0 >= 0);
                bool live1 = (id1 >= 0);
                local_live += static_cast<uint32_t>(live0) + static_cast<uint32_t>(live1);

                bool fin0 = ((s0 & 0x7F800000u) != 0x7F800000u);
                bool fin1 = ((s1 & 0x7F800000u) != 0x7F800000u);
                bool exc0 = (id0 < -1) || (id0 == -1 && s0 != 0xFF800000u) || (live0 && !fin0);
                bool exc1 = (id1 < -1) || (id1 == -1 && s1 != 0xFF800000u) || (live1 && !fin1);
                bool nan0 = ((s0 & 0x7FFFFFFFu) > 0x7F800000u);
                bool nan1 = ((s1 & 0x7FFFFFFFu) > 0x7F800000u);
                if (exc0 || exc1) local_flags |= 1u;
                if (nan0 || nan1) local_flags |= 2u;
            }
        } else if ((reinterpret_cast<uintptr_t>(src_row) & 7u) == 0u) {
            for (uint32_t c = tid; c < K; c += 256u) {
                uint64_t val = src_row[c];
                uint32_t s = static_cast<uint32_t>(val & 0xFFFFFFFFu);
                int32_t id = static_cast<int32_t>(val >> 32);
                bool pad = (s == 0xFF800000u && id == -1);
                if (!pad) local_max_nonpad = c + 1u;
                bool live = (id >= 0);
                if (live) local_live += 1u;
                bool fin = ((s & 0x7F800000u) != 0x7F800000u);
                bool exc = (id < -1) || (id == -1 && s != 0xFF800000u) || (live && !fin);
                bool isn = ((s & 0x7FFFFFFFu) > 0x7F800000u);
                if (exc) local_flags |= 1u;
                if (isn) local_flags |= 2u;
            }
        } else {
            const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_row);
            for (uint32_t c = tid; c < K; c += 256u) {
                uint32_t s = src_u32[2u * c];
                int32_t id = static_cast<int32_t>(src_u32[2u * c + 1u]);
                bool pad = (s == 0xFF800000u && id == -1);
                if (!pad) local_max_nonpad = c + 1u;
                bool live = (id >= 0);
                if (live) local_live += 1u;
                bool fin = ((s & 0x7F800000u) != 0x7F800000u);
                bool exc = (id < -1) || (id == -1 && s != 0xFF800000u) || (live && !fin);
                bool isn = ((s & 0x7FFFFFFFu) > 0x7F800000u);
                if (exc) local_flags |= 1u;
                if (isn) local_flags |= 2u;
            }
        }

        uint32_t w_max = warp_reduce_max_u32(local_max_nonpad);
        uint32_t w_live = warp_reduce_sum_u32(local_live);
        uint32_t w_flg = __reduce_or_sync(0xFFFFFFFFu, local_flags);

        uint32_t warp_id = tid >> 5;
        uint32_t lane = tid & 31u;
        if (lane == 0u) {
            s_max_nonpad[warp_id] = w_max;
            s_live_sum[warp_id] = w_live;
            s_flags[warp_id] = w_flg;
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t max_np = 0u, tot_live = 0u, flg = 0u;
            for (int i = 0; i < 8; ++i) {
                if (s_max_nonpad[i] > max_np) max_np = s_max_nonpad[i];
                tot_live += s_live_sum[i];
                flg |= s_flags[i];
            }
            s_nonpad_len = max_np;
            s_meta_w1 = (tot_live & 0xFFFFu) | (flg << 16);
        }
        __syncthreads();

        uint32_t nonpad_len = s_nonpad_len;
        if (nonpad_len > 0u) {
            uint64_t* dst_row_ptr = dst_p1 + static_cast<uint64_t>(dst_row) * K;
            if (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row_ptr)) & 15u) == 0u) {
                const uint4* src_v4 = reinterpret_cast<const uint4*>(src_row);
                uint4* dst_v4 = reinterpret_cast<uint4*>(dst_row_ptr);
                uint32_t copy_vecs = (nonpad_len >> 1);
                for (uint32_t v = tid; v < copy_vecs; v += 256u) {
                    dst_v4[v] = src_v4[v];
                }
                if ((nonpad_len & 1u) && tid == 0u) {
                    dst_row_ptr[nonpad_len - 1u] = src_row[nonpad_len - 1u];
                }
            } else if (((reinterpret_cast<uintptr_t>(src_row) | reinterpret_cast<uintptr_t>(dst_row_ptr)) & 7u) == 0u) {
                for (uint32_t c = tid; c < nonpad_len; c += 256u) {
                    dst_row_ptr[c] = src_row[c];
                }
            } else {
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src_row);
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(dst_row_ptr);
                for (uint32_t c = tid; c < nonpad_len * 2u; c += 256u) {
                    dst_u32[c] = src_u32[c];
                }
            }
        }
        if (tid == 0u) {
            dst_meta[dst_row * 2u + 0u] = nonpad_len;
            dst_meta[dst_row * 2u + 1u] = s_meta_w1;
        }
        __syncthreads();
    }

    // System fence ALL threads in this CTA before gpu-scope acq/rel barrier + st.release.sys
    __threadfence_system();
    __syncthreads();
    if (tid == 0u) {
        uint32_t* local_arr = reinterpret_cast<uint32_t*>(const_cast<char*>(self_base) + arr_p1_off);
        uint32_t* slot_arr = &local_arr[bank * 16u + w];
        uint32_t prev = atomic_add_acq_rel_gpu_u32(slot_arr, 1u);
        if ((prev + 1u) == ctas_per_peer) {
            st_release_gpu_u32(slot_arr, 0u);
            __threadfence_system();
            uint32_t* dst_seq = reinterpret_cast<uint32_t*>(dst_base + p1_seq_off);
            st_release_sys_u32(&dst_seq[rank], epoch);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel K2: Owner waits Phase 1, computes ordered top-K, pushes Phase 2 via posted stores
// Grid: (owner_rows, 1), Block: 512 threads (16 warps)
// Supports world <= 16 and K <= 2048 cleanly in SMEM output buffer (8 KiB).
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t block512_prefix_sum(uint32_t val, uint32_t tid, uint32_t* s_warp, uint32_t* s_tot) {
    uint32_t lane = tid & 31u;
    uint32_t wid = tid >> 5;
    uint32_t mask = __ballot_sync(0xFFFFFFFFu, val != 0u);
    uint32_t lower_mask = (lane == 0u) ? 0u : ((1u << lane) - 1u);
    uint32_t intra = __popc(mask & lower_mask);
    if (lane == 31u) {
        s_warp[wid] = __popc(mask);
    }
    __syncthreads();
    if (tid < 16u) {
        uint32_t x = s_warp[tid];
        uint32_t inc = x;
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xFFFFu, inc, off);
            if (tid >= static_cast<uint32_t>(off)) inc += n;
        }
        s_warp[tid] = inc - x;
        if (tid == 15u) {
            *s_tot = inc;
        }
    }
    __syncthreads();
    return s_warp[wid] + intra;
}

__global__ void __launch_bounds__(512, 1)
fused_owner_topk_push_selected(
    const int64_t* __restrict__ peer_bases,
    const int64_t* __restrict__ rank_ptr,
    uint32_t rank,
    uint32_t world,
    uint32_t rows,
    uint32_t K,
    uint64_t p1_off0,
    uint64_t p1_off1,
    uint64_t p2_off0,
    uint64_t p2_off1,
    uint64_t meta_off0,
    uint64_t meta_off1,
    uint64_t p2_len_off0,
    uint64_t p2_len_off1,
    uint64_t p1_seq_off,
    uint64_t p2_seq_off,
    uint64_t step_off,
    uint64_t arr_p2_off
) {
    if (!resolve_valid_rank(rank_ptr, rank, world)) return;
    uint32_t lr = blockIdx.x;
    uint32_t owner_rows = (rows + world - 1u) / world;
    uint32_t tid = threadIdx.x;

    char* self_base = reinterpret_cast<char*>(peer_bases[rank]);
    uint32_t epoch = (*reinterpret_cast<const uint32_t*>(self_base + step_off)) + 1u;
    uint32_t bank = epoch & 1u;

    const uint32_t* p1_seq = reinterpret_cast<const uint32_t*>(self_base + p1_seq_off);
    if (tid < world) {
        wait_seq_ge(&p1_seq[tid], epoch);
    }
    __syncthreads();

    const uint64_t* p1_buf = reinterpret_cast<const uint64_t*>(self_base + (bank ? p1_off1 : p1_off0));
    const uint32_t* meta_buf = reinterpret_cast<const uint32_t*>(self_base + (bank ? meta_off1 : meta_off0));

    __shared__ uint32_t s_nonpad[16];
    __shared__ uint32_t s_peer_off[17];
    __shared__ uint32_t s_hist[256];
    __shared__ uint32_t s_warp[16];
    alignas(16) __shared__ int32_t  s_out[2048];
    __shared__ uint32_t s_tot_nonpad;
    __shared__ uint32_t s_tot_live;
    __shared__ uint32_t s_any_exc;
    __shared__ uint32_t s_inactive;
    __shared__ uint32_t s_b_cut;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_tmp_tot;

    if (tid == 0u) {
        uint32_t tot_np = 0u, tot_lv = 0u, exc = 0u, inact = 1u;
        s_peer_off[0] = 0u;
        for (uint32_t p = 0u; p < world; ++p) {
            uint32_t row_idx = p * owner_rows + lr;
            uint32_t w0 = meta_buf[row_idx * 2u + 0u];
            uint32_t w1 = meta_buf[row_idx * 2u + 1u];
            if (w0 != 0xFFFFFFFFu) {
                inact = 0u;
                s_nonpad[p] = w0;
                uint32_t lv = w1 & 0xFFFFu;
                tot_np += w0;
                tot_lv += lv;
                if ((w1 >> 16) & 1u) exc = 1u;
            } else {
                s_nonpad[p] = 0u;
            }
            s_peer_off[p + 1u] = tot_np;
        }
        s_tot_nonpad = tot_np;
        s_tot_live = tot_lv;
        s_any_exc = exc;
        s_inactive = inact;
    }
    __syncthreads();

    uint32_t out_len = 0u;
    if (s_inactive) {
        out_len = 0xFFFFFFFFu;
    } else if (!s_any_exc && s_tot_live <= K) {
        // Fast Path 1: every live element fits within topk; emit left-to-right!
        uint32_t out_cursor = 0u;
        uint32_t tot_np = s_tot_nonpad;
        for (uint32_t base = 0u; base < tot_np; base += 512u) {
            uint32_t lin = base + tid;
            int32_t my_id = -1;
            uint32_t is_live = 0u;
            if (lin < tot_np) {
                // Binary / linear search peer <= 16
                uint32_t p = 0u;
                while (p + 1u < world && lin >= s_peer_off[p + 1u]) ++p;
                uint32_t col = lin - s_peer_off[p];
                uint64_t val = p1_buf[static_cast<uint64_t>(p * owner_rows + lr) * K + col];
                my_id = static_cast<int32_t>(val >> 32);
                is_live = (my_id >= 0) ? 1u : 0u;
            }
            uint32_t pos = block512_prefix_sum(is_live, tid, s_warp, &s_tmp_tot);
            if (is_live && (out_cursor + pos) < K) {
                s_out[out_cursor + pos] = my_id;
            }
            out_cursor += s_tmp_tot;
            __syncthreads();
        }
        out_len = (out_cursor < K) ? out_cursor : K;
    } else {
        // Fast Path 2 (!s_any_exc && tot_live > K) OR Case 3 (s_any_exc == 1):
        // 4-pass MSB-first 256-bucket radix top-K over L2-cached Phase1_bank.
        uint32_t tot_np = s_tot_nonpad;
        bool use_exc = (s_any_exc != 0u);
        uint32_t rem = K;
        uint32_t prefix_mask = 0u;
        uint32_t prefix_val = 0u;
        uint32_t virtual_pad_cnt = use_exc ? (world * K - tot_np) : 0u;
        constexpr uint32_t kNegInfKey = 0x007FFFFFu;

        for (int pass = 0; pass < 4; ++pass) {
            uint32_t shift = 24u - 8u * static_cast<uint32_t>(pass);
            if (tid < 256u) {
                s_hist[tid] = 0u;
            }
            __syncthreads();

            for (uint32_t lin = tid; lin < tot_np; lin += 512u) {
                uint32_t p = 0u;
                while (p + 1u < world && lin >= s_peer_off[p + 1u]) ++p;
                uint32_t col = lin - s_peer_off[p];
                uint64_t val = p1_buf[static_cast<uint64_t>(p * owner_rows + lr) * K + col];
                int32_t id = static_cast<int32_t>(val >> 32);
                if (use_exc || id >= 0) {
                    uint32_t key = ordered_float_key(static_cast<uint32_t>(val & 0xFFFFFFFFu));
                    if ((key & prefix_mask) == prefix_val) {
                        uint32_t bucket = (key >> shift) & 0xFFu;
                        atomicAdd(&s_hist[bucket], 1u);
                    }
                }
            }
            if (tid == 0u && virtual_pad_cnt > 0u) {
                if ((kNegInfKey & prefix_mask) == prefix_val) {
                    atomicAdd(&s_hist[(kNegInfKey >> shift) & 0xFFu], virtual_pad_cnt);
                }
            }
            __syncthreads();

            if (tid == 0u) {
                uint32_t cumul = 0u;
                uint32_t b_cut = 0u;
                uint32_t next_rem = rem;
                for (int b = 255; b >= 0; --b) {
                    uint32_t c = s_hist[b];
                    if (cumul + c >= rem) {
                        b_cut = static_cast<uint32_t>(b);
                        next_rem = rem - cumul;
                        break;
                    }
                    cumul += c;
                }
                s_b_cut = b_cut;
                s_rem = next_rem;
            }
            __syncthreads();
            rem = s_rem;
            prefix_val |= (s_b_cut << shift);
            prefix_mask |= (0xFFu << shift);
        }

        uint32_t cutoff_key = prefix_val;
        uint32_t tie_budget = rem;
        uint32_t tie_running = 0u;
        uint32_t out_cursor = 0u;

        // Emit winners in exact left-to-right input order (per peer 0..world-1, per column 0..K-1)
        if (!use_exc || cutoff_key > kNegInfKey) {
            for (uint32_t base = 0u; base < tot_np && out_cursor < K; base += 512u) {
                uint32_t lin = base + tid;
                int32_t my_id = -1;
                uint32_t is_gt = 0u;
                uint32_t is_tie = 0u;
                if (lin < tot_np) {
                    uint32_t p = 0u;
                    while (p + 1u < world && lin >= s_peer_off[p + 1u]) ++p;
                    uint32_t col = lin - s_peer_off[p];
                    uint64_t val = p1_buf[static_cast<uint64_t>(p * owner_rows + lr) * K + col];
                    int32_t raw_id = static_cast<int32_t>(val >> 32);
                    my_id = (raw_id >= 0) ? raw_id : -1;
                    if (use_exc || raw_id >= 0) {
                        uint32_t key = ordered_float_key(static_cast<uint32_t>(val & 0xFFFFFFFFu));
                        is_gt = (key > cutoff_key) ? 1u : 0u;
                        is_tie = (key == cutoff_key) ? 1u : 0u;
                    }
                }
                uint32_t tie_pos = block512_prefix_sum(is_tie, tid, s_warp, &s_tmp_tot);
                uint32_t tie_tot = s_tmp_tot;
                uint32_t keep = (is_gt || (is_tie && (tie_running + tie_pos) < tie_budget)) ? 1u : 0u;
                uint32_t out_pos = block512_prefix_sum(keep, tid, s_warp, &s_tmp_tot);
                if (keep && (out_cursor + out_pos) < K) {
                    s_out[out_cursor + out_pos] = my_id;
                }
                tie_running += tie_tot;
                out_cursor += s_tmp_tot;
                __syncthreads();
            }
        } else {
            // Corner case: use_exc && cutoff_key <= kNegInfKey -> must walk per peer [0..K-1] including virtual (-inf, -1) tails
            uint32_t total_all = world * K;
            for (uint32_t base = 0u; base < total_all && out_cursor < K; base += 512u) {
                uint32_t lin = base + tid;
                int32_t my_id = -1;
                uint32_t is_gt = 0u;
                uint32_t is_tie = 0u;
                if (lin < total_all) {
                    uint32_t p = lin / K;
                    uint32_t col = lin - p * K;
                    if (col < s_nonpad[p]) {
                        uint64_t val = p1_buf[static_cast<uint64_t>(p * owner_rows + lr) * K + col];
                        int32_t raw_id = static_cast<int32_t>(val >> 32);
                        my_id = (raw_id >= 0) ? raw_id : -1;
                        uint32_t key = ordered_float_key(static_cast<uint32_t>(val & 0xFFFFFFFFu));
                        is_gt = (key > cutoff_key) ? 1u : 0u;
                        is_tie = (key == cutoff_key) ? 1u : 0u;
                    } else {
                        is_gt = (kNegInfKey > cutoff_key) ? 1u : 0u;
                        is_tie = (kNegInfKey == cutoff_key) ? 1u : 0u;
                    }
                }
                uint32_t tie_pos = block512_prefix_sum(is_tie, tid, s_warp, &s_tmp_tot);
                uint32_t tie_tot = s_tmp_tot;
                uint32_t keep = (is_gt || (is_tie && (tie_running + tie_pos) < tie_budget)) ? 1u : 0u;
                uint32_t out_pos = block512_prefix_sum(keep, tid, s_warp, &s_tmp_tot);
                if (keep && (out_cursor + out_pos) < K) {
                    s_out[out_cursor + out_pos] = my_id;
                }
                tie_running += tie_tot;
                out_cursor += s_tmp_tot;
                __syncthreads();
            }
        }
        out_len = (out_cursor < K) ? out_cursor : K;
    }

    __syncthreads();

    uint32_t global_row = rank * owner_rows + lr;
    uint32_t copy_cnt = (out_len == 0xFFFFFFFFu) ? 0u : out_len;
    uint32_t copy_vecs = (copy_cnt + 3u) >> 2;
    uint32_t max_vecs = (K + 3u) >> 2;
    if (copy_vecs > max_vecs) copy_vecs = max_vecs;

    // Pad tail of SMEM output buffer cleanly up to multiple of 4 with -1
    if (tid < 4u && copy_cnt < K && (copy_cnt + tid) < (copy_vecs << 2)) {
        s_out[copy_cnt + tid] = -1;
    }
    __syncthreads();

    uint64_t p2_off = bank ? p2_off1 : p2_off0;
    uint64_t p2_len_off = bank ? p2_len_off1 : p2_len_off0;
    const uint4* s_out_v4 = reinterpret_cast<const uint4*>(s_out);

    if (global_row < rows) {
        for (uint32_t p = 0u; p < world; ++p) {
            char* p_base = reinterpret_cast<char*>(peer_bases[p]);
            int32_t* dst_row = reinterpret_cast<int32_t*>(p_base + p2_off) + static_cast<uint64_t>(global_row) * K;
            uint32_t* dst_len = reinterpret_cast<uint32_t*>(p_base + p2_len_off);
            if (copy_cnt > 0u) {
                if ((reinterpret_cast<uintptr_t>(dst_row) & 15u) == 0u && copy_cnt >= 4u) {
                    uint4* dst_v4 = reinterpret_cast<uint4*>(dst_row);
                    uint32_t aligned_vecs = copy_cnt >> 2;
                    for (uint32_t v = tid; v < aligned_vecs; v += 512u) {
                        dst_v4[v] = s_out_v4[v];
                    }
                    for (uint32_t c = (aligned_vecs << 2) + tid; c < copy_cnt; c += 512u) {
                        dst_row[c] = s_out[c];
                    }
                } else {
                    for (uint32_t c = tid; c < copy_cnt; c += 512u) {
                        dst_row[c] = s_out[c];
                    }
                }
            }
            if (tid == 0u) {
                dst_len[global_row] = out_len;
            }
        }
    }

    __threadfence_system();
    __syncthreads();

    if (tid < world) {
        uint32_t* local_arr = reinterpret_cast<uint32_t*>(self_base + arr_p2_off);
        uint32_t* slot_arr = &local_arr[bank * 16u + tid];
        uint32_t prev = atomic_add_acq_rel_gpu_u32(slot_arr, 1u);
        if ((prev + 1u) == owner_rows) {
            st_release_gpu_u32(slot_arr, 0u);
            __threadfence_system();
            char* p_base = reinterpret_cast<char*>(peer_bases[tid]);
            uint32_t* dst_seq = reinterpret_cast<uint32_t*>(p_base + p2_seq_off);
            st_release_sys_u32(&dst_seq[rank], epoch);
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel K3: Wait for Phase 2 arrival, unpack/pad into output (step_ptr stays immutable)
// Grid: (rows, 1), Block: 256 threads
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
wait_and_unpack_selected(
    const int64_t* __restrict__ peer_bases,
    int32_t* __restrict__ output,   // [rows, K]
    const int64_t* __restrict__ rank_ptr,
    uint32_t rank,
    uint32_t world,
    uint32_t rows,
    uint32_t K,
    uint64_t p2_off0,
    uint64_t p2_off1,
    uint64_t p2_len_off0,
    uint64_t p2_len_off1,
    uint64_t p2_seq_off,
    uint64_t step_off
) {
    if (!resolve_valid_rank(rank_ptr, rank, world)) return;
    uint32_t r = blockIdx.x;
    uint32_t tid = threadIdx.x;

    const char* self_base = reinterpret_cast<const char*>(peer_bases[rank]);
    const uint32_t* step_ptr = reinterpret_cast<const uint32_t*>(self_base + step_off);
    uint32_t epoch = (*step_ptr) + 1u;
    uint32_t bank = epoch & 1u;

    const uint32_t* p2_seq = reinterpret_cast<const uint32_t*>(self_base + p2_seq_off);
    if (tid < world) {
        wait_seq_ge(&p2_seq[tid], epoch);
    }
    __syncthreads();

    const uint32_t* p2_len = reinterpret_cast<const uint32_t*>(self_base + (bank ? p2_len_off1 : p2_len_off0));
    const int32_t* p2_buf = reinterpret_cast<const int32_t*>(self_base + (bank ? p2_off1 : p2_off0));

    uint32_t len = p2_len[r];
    int32_t* dst = output + static_cast<uint64_t>(r) * K;
    const int32_t* src = p2_buf + static_cast<uint64_t>(r) * K;

    bool aligned16 = ((reinterpret_cast<uintptr_t>(dst) | reinterpret_cast<uintptr_t>(src)) & 15u) == 0u;
    if (len == 0xFFFFFFFFu || len == 0u) {
        if ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) {
            uint32_t nvecs = K >> 2;
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            uint4 neg = make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
            for (uint32_t v = tid; v < nvecs; v += 256u) {
                d4[v] = neg;
            }
            for (uint32_t c = (nvecs << 2) + tid; c < K; c += 256u) {
                dst[c] = -1;
            }
        } else {
            for (uint32_t c = tid; c < K; c += 256u) {
                dst[c] = -1;
            }
        }
    } else {
        uint32_t copy_len = (len < K) ? len : K;
        if (aligned16) {
            uint32_t copy_vecs = copy_len >> 2;
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (uint32_t v = tid; v < copy_vecs; v += 256u) {
                d4[v] = s4[v];
            }
            for (uint32_t c = (copy_vecs << 2) + tid; c < copy_len; c += 256u) {
                dst[c] = src[c];
            }
        } else {
            for (uint32_t c = tid; c < copy_len; c += 256u) {
                dst[c] = src[c];
            }
        }
        for (uint32_t c = copy_len + tid; c < K; c += 256u) {
            dst[c] = -1;
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel K4_step: Stream-ordered 1-thread advance of storage.step after unpack
// Grid: (1, 1), Block: 1 thread
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(1)
advance_candidate_step(
    const int64_t* __restrict__ peer_bases,
    const int64_t* __restrict__ rank_ptr,
    uint32_t rank,
    uint32_t world,
    uint64_t step_off
) {
    if (!resolve_valid_rank(rank_ptr, rank, world)) return;
    char* self_base = reinterpret_cast<char*>(peer_bases[rank]);
    uint32_t* step_ptr = reinterpret_cast<uint32_t*>(self_base + step_off);
    *step_ptr = (*step_ptr) + 1u;
}

// ---------------------------------------------------------------------------
// Kernel Group D0..D4d: CUDA-graph-safe Cross-Slice Deterministic GPU Deduplication
// ---------------------------------------------------------------------------
// ctrl layout (64 x uint32):
//   0: epoch (uint32, lower; upper 32 bits unused or uint64 epoch step in ctrl64)
//   Use uint64 ctrl[0..3] for 44+ bit wrap-free epoch / slice_step? Even better:
//   Let ctrl be uint32[64], with epoch & slice_step incremented in uint64 slots ctrl_u64[0], ctrl_u64[1]!
//   Bytes:
//     0..7:   epoch (uint64)
//     8..15:  slice_step (uint64)
//     16..19: cursor (uint32)
//     20..23: mode (0=prefix_noop, 1=prefix_push, 2=dedup_push)
//     24..27: new_base (uint32)
//     28..31: new_count (uint32)
//     32..35: needs_reset (uint32)
//     36..39: num_blocks (uint32)
//     40..43: overflow (uint32)
//     44..47: last_mode (uint32)
//     48..55: staged_prefix_end (uint64)
//     56..63: _pad[2] (uint32)
//     64..127:  owner_counts[16] (uint32)
//     128..195: owner_offsets[17] (uint32)

struct DedupCtrl {
    uint64_t epoch;
    uint64_t slice_step;
    uint32_t cursor;
    uint32_t mode;
    uint32_t new_base;
    uint32_t new_count;
    uint32_t needs_reset;
    uint32_t num_blocks;
    uint32_t overflow;
    uint32_t last_mode;
    uint64_t staged_prefix_end;
    uint32_t _pad[2];
    uint32_t owner_counts[16];
    uint32_t owner_offsets[17];
};
static_assert(
    sizeof(DedupCtrl) <= 256 &&
        offsetof(DedupCtrl, last_mode) == 44 &&
        offsetof(DedupCtrl, staged_prefix_end) == 48 &&
        offsetof(DedupCtrl, owner_counts) == 64,
    "DedupCtrl layout"
);

__global__ void __launch_bounds__(32)
dedup_begin(
    DedupCtrl* __restrict__ ctrl,
    const int64_t* __restrict__ end_ptr,
    const int64_t* __restrict__ rank_ptr,
    uint32_t rank,
    uint32_t capacity,
    uint32_t world,
    uint32_t first,
    uint32_t num_blocks
) {
    uint32_t tid = threadIdx.x;
    if (!resolve_valid_rank(rank_ptr, rank, world)) {
        if (tid == 0u) {
            ctrl->mode = 0u;
            ctrl->overflow = 1u;
            ctrl->new_count = 0u;
            ctrl->new_base = 0u;
            ctrl->needs_reset = 0u;
        }
        if (tid < world + 1u) {
            if (tid < world) ctrl->owner_counts[tid] = 0u;
            ctrl->owner_offsets[tid] = 0u;
        }
        return;
    }
    if (tid == 0u) {
        uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
        ctrl->num_blocks = num_blocks;
        ctrl->needs_reset = 0u;
        ctrl->overflow = 0u;
        ctrl->new_count = 0u;
        ctrl->new_base = 0u;
        if (first) {
            ctrl->epoch += 1ULL;
            ctrl->cursor = 0u;
        }
        uint32_t mode = 0u;
        if (end <= static_cast<uint64_t>(capacity)) {
            if (first || ctrl->last_mode == 2u || end > ctrl->staged_prefix_end) {
                if (!first && ctrl->last_mode == 2u) {
                    ctrl->epoch += 1ULL;
                    ctrl->cursor = 0u;
                }
                mode = 1u;
                ctrl->staged_prefix_end = end;
            } else {
                mode = 0u;
            }
        } else {
            mode = 2u;
            ctrl->slice_step += 1ULL;
            ctrl->staged_prefix_end = 0ULL;
        }
        ctrl->mode = mode;
        ctrl->last_mode = mode;
    }
    if (tid < world + 1u) {
        if (tid < world) ctrl->owner_counts[tid] = 0u;
        ctrl->owner_offsets[tid] = 0u;
    }
}

// D1: When mode != 2 (prefix), writes out_pages directly and exits cleanly.
//     When mode == 2 (dedup), claims earliest linear pos in winner_pos[tok] via atomicMax.
__global__ void __launch_bounds__(512)
dedup_claim_and_prefix_pages(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,   // [N] (rows * TOPK)
    const int32_t* __restrict__ counts,   // [rows]
    int32_t* __restrict__ out_pages,      // [N]
    const int64_t* __restrict__ end_ptr,
    uint64_t* __restrict__ cache_map,     // [max_tokens]
    uint64_t* __restrict__ winner_pos,    // [max_tokens]
    uint32_t rows,
    uint32_t topk,
    uint64_t max_tokens
) {
    uint32_t pos = blockIdx.x * 512u + threadIdx.x;
    uint32_t total = rows * topk;
    if (pos >= total) return;
    if (ctrl->overflow != 0u) {
        out_pages[pos] = 0;
        return;
    }

    uint32_t r = pos / topk;
    uint32_t c = pos - r * topk;
    int32_t cnt = counts[r];
    int32_t tok = tokens[pos];

    uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
    uint32_t mode = ctrl->mode;
    if (mode != 2u) {
        bool valid = (static_cast<int32_t>(c) < cnt && tok >= 0);
        if (valid) {
            uint64_t utok = static_cast<uint64_t>(tok);
            valid = (utok < end && utok < max_tokens);
        }
        out_pages[pos] = valid ? tok : 0;
        return;
    }

    if (static_cast<int32_t>(c) < cnt && tok >= 0) {
        uint64_t utok = static_cast<uint64_t>(tok);
        if (utok < end && utok < max_tokens) {
            uint64_t entry = cache_map[utok];
            if ((entry >> 20) != ctrl->epoch) {
                uint64_t claim = (ctrl->slice_step << 20) | (0xFFFFFULL - static_cast<uint64_t>(pos));
                atomicMax(reinterpret_cast<unsigned long long*>(&winner_pos[utok]),
                          static_cast<unsigned long long>(claim));
            }
        }
    }
}

// D2: Count newly claimed unique tokens per block (runs only when mode == 2, gated or reset-retry)
__global__ void __launch_bounds__(512)
dedup_count_blocks(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ end_ptr,
    const uint64_t* __restrict__ cache_map,
    const uint64_t* __restrict__ winner_pos,
    uint32_t* __restrict__ block_counts,
    uint32_t rows,
    uint32_t topk,
    uint64_t max_tokens,
    uint32_t reset_gate  // 0 = normal mode==2; 1 = only run if needs_reset==1
) {
    if (ctrl->mode != 2u) return;
    if (reset_gate && !ctrl->needs_reset) return;

    uint32_t tid = threadIdx.x;
    uint32_t pos = blockIdx.x * 512u + tid;
    uint32_t is_new = 0u;
    if (pos < rows * topk) {
        uint32_t r = pos / topk;
        uint32_t c = pos - r * topk;
        int32_t cnt = counts[r];
        int32_t tok = tokens[pos];
        uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
        if (static_cast<int32_t>(c) < cnt && tok >= 0) {
            uint64_t utok = static_cast<uint64_t>(tok);
            if (utok < end && utok < max_tokens) {
                if ((cache_map[utok] >> 20) != ctrl->epoch) {
                    uint64_t expected = (ctrl->slice_step << 20) | (0xFFFFFULL - static_cast<uint64_t>(pos));
                    if (winner_pos[utok] == expected) {
                        is_new = 1u;
                    }
                }
            }
        }
    }
    uint32_t wsum = warp_reduce_sum_u32(is_new);
    __shared__ uint32_t s_warp[16];
    if ((tid & 31u) == 0u) s_warp[tid >> 5] = wsum;
    __syncthreads();
    if (tid == 0u) {
        uint32_t tot = 0u;
        for (int i = 0; i < 16; ++i) tot += s_warp[i];
        block_counts[blockIdx.x] = tot;
    }
}

// D3: Single-CTA scan over block_counts; triggers epoch reset cleanly on overflow
__global__ void __launch_bounds__(32)
dedup_scan_and_check_overflow(
    DedupCtrl* __restrict__ ctrl,
    const uint32_t* __restrict__ block_counts,
    uint32_t capacity,
    uint32_t reset_gate
) {
    if (threadIdx.x != 0u) return;
    if (ctrl->mode != 2u) return;
    if (reset_gate && !ctrl->needs_reset) return;

    uint32_t tot = 0u;
    uint32_t nb = ctrl->num_blocks;
    for (uint32_t i = 0u; i < nb; ++i) {
        tot += block_counts[i];
    }
    uint64_t needed = static_cast<uint64_t>(ctrl->cursor) + static_cast<uint64_t>(tot);
    if (!reset_gate && (needed > static_cast<uint64_t>(capacity))) {
        ctrl->needs_reset = 1u;
        ctrl->epoch += 1ULL;
        ctrl->slice_step += 1ULL;
        ctrl->cursor = 0u;
    } else if (needed > static_cast<uint64_t>(capacity)) {
        ctrl->overflow = 1u;
        ctrl->new_base = 0u;
        ctrl->new_count = 0u;
    } else {
        ctrl->new_base = ctrl->cursor;
        ctrl->cursor += tot;
        ctrl->new_count = tot;
    }
}

// D3b: Conditional reclaim ONLY when needs_reset == 1
__global__ void __launch_bounds__(512)
dedup_reclaim_on_reset(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ end_ptr,
    uint64_t* __restrict__ cache_map,
    uint64_t* __restrict__ winner_pos,
    uint32_t rows,
    uint32_t topk,
    uint64_t max_tokens
) {
    if (ctrl->mode != 2u || !ctrl->needs_reset) return;
    uint32_t pos = blockIdx.x * 512u + threadIdx.x;
    if (pos >= rows * topk) return;
    uint32_t r = pos / topk;
    uint32_t c = pos - r * topk;
    int32_t cnt = counts[r];
    int32_t tok = tokens[pos];
    uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
    if (static_cast<int32_t>(c) < cnt && tok >= 0) {
        uint64_t utok = static_cast<uint64_t>(tok);
        if (utok < end && utok < max_tokens) {
            if ((cache_map[utok] >> 20) != ctrl->epoch) {
                uint64_t claim = (ctrl->slice_step << 20) | (0xFFFFFULL - static_cast<uint64_t>(pos));
                atomicMax(reinterpret_cast<unsigned long long*>(&winner_pos[utok]),
                          static_cast<unsigned long long>(claim));
            }
        }
    }
}

// D4a: Per-block owner histogram (for deterministic owner-contiguous packing in record_slab)
__global__ void __launch_bounds__(512)
dedup_bucket_count_owners(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ end_ptr,
    const uint64_t* __restrict__ cache_map,
    const uint64_t* __restrict__ winner_pos,
    uint32_t* __restrict__ block_owner_counts,  // [num_blocks * world]
    uint32_t rows,
    uint32_t topk,
    uint32_t world,
    uint64_t max_tokens
) {
    if (ctrl->mode != 2u || ctrl->overflow != 0u || ctrl->new_count == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t pos = blockIdx.x * 512u + tid;
    __shared__ uint32_t s_own[16];
    if (tid < world) s_own[tid] = 0u;
    __syncthreads();

    if (pos < rows * topk) {
        uint32_t r = pos / topk;
        uint32_t c = pos - r * topk;
        int32_t cnt = counts[r];
        int32_t tok = tokens[pos];
        uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
        if (static_cast<int32_t>(c) < cnt && tok >= 0) {
            uint64_t utok = static_cast<uint64_t>(tok);
            if (utok < end && utok < max_tokens && (cache_map[utok] >> 20) != ctrl->epoch) {
                uint64_t expected = (ctrl->slice_step << 20) | (0xFFFFFULL - static_cast<uint64_t>(pos));
                if (winner_pos[utok] == expected) {
                    uint32_t owner = static_cast<uint32_t>(utok % world);
                    atomicAdd(&s_own[owner], 1u);
                }
            }
        }
    }
    __syncthreads();
    if (tid < world) {
        block_owner_counts[blockIdx.x * world + tid] = s_own[tid];
    }
}

// D4b: Scan block_owner_counts into per-(block, owner) offsets and global owner_offsets
__global__ void __launch_bounds__(32)
dedup_scan_owner_offsets(
    DedupCtrl* __restrict__ ctrl,
    uint32_t* __restrict__ block_owner_offsets,  // in-place over block_owner_counts [num_blocks * world]
    uint32_t world
) {
    uint32_t tid = threadIdx.x;
    if (ctrl->mode != 2u || ctrl->overflow != 0u || ctrl->new_count == 0u) return;

    if (tid < world) {
        uint32_t nb = ctrl->num_blocks;
        uint32_t running = 0u;
        for (uint32_t b = 0u; b < nb; ++b) {
            uint32_t c = block_owner_offsets[b * world + tid];
            block_owner_offsets[b * world + tid] = running;
            running += c;
        }
        ctrl->owner_counts[tid] = running;
    }
    __syncwarp();
    if (tid == 0u) {
        uint32_t acc = 0u;
        for (uint32_t p = 0u; p < world; ++p) {
            ctrl->owner_offsets[p] = acc;
            acc += ctrl->owner_counts[p];
        }
        ctrl->owner_offsets[world] = acc;
    }
}

// D4c: Assign deterministic contiguous owner-bucketed slots into new_tokens & cache_map
__global__ void __launch_bounds__(512)
dedup_commit_bucketed_tokens(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ end_ptr,
    uint64_t* __restrict__ cache_map,
    const uint64_t* __restrict__ winner_pos,
    const uint32_t* __restrict__ block_owner_offsets,
    int32_t* __restrict__ new_tokens,
    uint32_t rows,
    uint32_t topk,
    uint32_t world,
    uint64_t max_tokens
) {
    if (ctrl->mode != 2u || ctrl->overflow != 0u || ctrl->new_count == 0u) return;

    uint32_t tid = threadIdx.x;
    uint32_t pos = blockIdx.x * 512u + tid;
    bool is_new = false;
    int32_t tok = -1;
    uint32_t owner = 0u;

    if (pos < rows * topk) {
        uint32_t r = pos / topk;
        uint32_t c = pos - r * topk;
        int32_t cnt = counts[r];
        tok = tokens[pos];
        uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
        if (static_cast<int32_t>(c) < cnt && tok >= 0) {
            uint64_t utok = static_cast<uint64_t>(tok);
            if (utok < end && utok < max_tokens) {
                uint64_t expected = (ctrl->slice_step << 20) | (0xFFFFFULL - static_cast<uint64_t>(pos));
                if (winner_pos[utok] == expected) {
                    is_new = true;
                    owner = static_cast<uint32_t>(utok % world);
                }
            }
        }
    }

    // For each owner p = 0..world-1, compute intra-block warp rank cleanly
    __shared__ uint32_t s_warp[16];
    __shared__ uint32_t s_tmp_tot;
    for (uint32_t p = 0u; p < world; ++p) {
        uint32_t match = (is_new && owner == p) ? 1u : 0u;
        uint32_t rank_in_blk = block512_prefix_sum(match, tid, s_warp, &s_tmp_tot);
        if (match) {
            uint32_t local_slot =
                ctrl->owner_offsets[p] + block_owner_offsets[blockIdx.x * world + p] + rank_in_blk;
            new_tokens[local_slot] = tok;
            cache_map[static_cast<uint64_t>(tok)] =
                (ctrl->epoch << 20) | static_cast<uint64_t>(ctrl->new_base + local_slot);
        }
    }
}

// D4d: Remap all query token positions [0..rows*topk-1] to their record_slab slots
__global__ void __launch_bounds__(512)
dedup_remap_pages(
    const DedupCtrl* __restrict__ ctrl,
    const int32_t* __restrict__ tokens,
    const int32_t* __restrict__ counts,
    const int64_t* __restrict__ end_ptr,
    const uint64_t* __restrict__ cache_map,
    int32_t* __restrict__ out_pages,
    uint32_t rows,
    uint32_t topk,
    uint64_t max_tokens
) {
    if (ctrl->mode != 2u) return;
    uint32_t pos = blockIdx.x * 512u + threadIdx.x;
    if (pos >= rows * topk) return;
    if (ctrl->overflow != 0u) {
        out_pages[pos] = 0;
        return;
    }
    uint32_t r = pos / topk;
    uint32_t c = pos - r * topk;
    int32_t cnt = counts[r];
    int32_t tok = tokens[pos];
    uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
    if (static_cast<int32_t>(c) < cnt && tok >= 0) {
        uint64_t utok = static_cast<uint64_t>(tok);
        if (utok < end && utok < max_tokens) {
            out_pages[pos] = static_cast<int32_t>(cache_map[utok] & 0xFFFFFULL);
            return;
        }
    }
    out_pages[pos] = 0;
}

// ---------------------------------------------------------------------------
// Kernel K5: Persistent-Chunk Posted P2P Record Staging (Prefix + Deduplicated)
// Grid: (world, 1), Block: 256 threads (8 warps)
// Uses SM89 twin-link 2-hop topology when world == 8, 1-hop fallback otherwise.
// ---------------------------------------------------------------------------
__device__ __forceinline__ const char* lookup_local_kv_record(
    const char* local_cache,
    const int32_t* table,
    uint32_t page_size,
    uint32_t world,
    uint32_t global_tok,
    uint64_t page_stride_bytes,
    uint64_t record_bytes,
    uint32_t table_width,
    uint32_t num_physical_pages
) {
    if (page_size == 0u) {
        return nullptr;
    }
    uint32_t local_idx = global_tok / world;
    uint32_t page_idx = local_idx / page_size;
    if (page_idx >= table_width) {
        return nullptr;
    }
    uint32_t row_in_page = local_idx - page_idx * page_size;
    int32_t phys_page = table[page_idx];
    if (phys_page < 0 || static_cast<uint32_t>(phys_page) >= num_physical_pages) {
        return nullptr;
    }
    uint64_t rec_off = static_cast<uint64_t>(phys_page) * page_stride_bytes
                     + static_cast<uint64_t>(row_in_page) * record_bytes;
    return local_cache + rec_off;
}

__device__ __forceinline__ void push_local_records_to_dst(
    char* __restrict__ dst_buf,
    const char* __restrict__ local_cache,
    const int32_t* __restrict__ table,
    const int32_t* __restrict__ new_tokens,
    bool is_prefix,
    uint32_t peer_owner,
    uint32_t world,
    uint32_t page_size,
    uint32_t chunk_start,
    uint32_t cnt,
    uint32_t owner_off,
    uint64_t page_stride_bytes,
    uint64_t record_bytes,
    uint32_t table_width,
    uint32_t num_physical_pages,
    bool strided_prefix_dst,
    uint32_t tid
) {
    // 8 warps in 256-thread CTA process 8 records per iteration using 1 warp per record (36 uint4)
    uint32_t wid = tid >> 5;
    uint32_t lane = tid & 31u;
    for (uint32_t k = wid; k < cnt; k += 8u) {
        bool valid = true;
        uint32_t gtok = 0u;
        if (is_prefix) {
            gtok = (chunk_start + k) * world + peer_owner;
        } else {
            int32_t raw_tok = new_tokens[owner_off + chunk_start + k];
            if (raw_tok < 0) {
                valid = false;
            } else {
                gtok = static_cast<uint32_t>(raw_tok);
            }
        }
        uint64_t dst_slot = strided_prefix_dst
            ? static_cast<uint64_t>(gtok)
            : static_cast<uint64_t>(k);
        char* dst = dst_buf + dst_slot * record_bytes;
        const char* src = valid
            ? lookup_local_kv_record(
                local_cache, table, page_size, world, gtok, page_stride_bytes, record_bytes,
                table_width, num_physical_pages)
            : nullptr;
        if (src != nullptr) {
            copy_576b_warp(dst, src, lane);
        } else {
            zero_576b_warp(dst, lane);
        }
    }
}

__device__ __forceinline__ void unpack_slot_to_slab(
    char* __restrict__ slab,
    const char* __restrict__ src_slot_buf,
    bool is_prefix,
    uint32_t new_base,
    uint32_t owner_off,
    uint32_t p,
    uint32_t world,
    uint32_t chunk_start,
    uint32_t cnt,
    uint64_t record_bytes,
    uint32_t tid
) {
    if (cnt == 0u) return;
    if (!is_prefix) {
        // Deduplicated slots are contiguous in record_slab[new_base + owner_off + chunk_start ..]!
        char* dst = slab + static_cast<uint64_t>(new_base + owner_off + chunk_start) * record_bytes;
        copy_bytes_v4(dst, src_slot_buf, static_cast<uint64_t>(cnt) * record_bytes, tid, 256u);
    } else {
        uint32_t wid = tid >> 5;
        uint32_t lane = tid & 31u;
        for (uint32_t k = wid; k < cnt; k += 8u) {
            uint64_t gtok = static_cast<uint64_t>(chunk_start + k) * world + p;
            copy_576b_warp(slab + gtok * record_bytes, src_slot_buf + static_cast<uint64_t>(k) * record_bytes, lane);
        }
    }
}

__global__ void __launch_bounds__(256, 2)
posted_stage_records(
    const DedupCtrl* __restrict__ ctrl,
    const char* __restrict__ local_cache,
    const int32_t* __restrict__ table,
    const int32_t* __restrict__ new_tokens,
    char* __restrict__ record_slab,
    const int64_t* __restrict__ peer_bases,
    const int64_t* __restrict__ end_ptr,
    const int64_t* __restrict__ rank_ptr,
    uint32_t rank,
    uint32_t world,
    uint32_t page_size,
    uint32_t table_width,
    uint32_t num_physical_pages,
    uint64_t page_stride_bytes,
    uint32_t record_bytes,
    uint32_t chunk_cap,
    uint64_t stage_off,
    uint64_t seqA_off,
    uint64_t seqB_off,
    uint64_t can_send_off,
    uint64_t stage_step_off,
    uint64_t stage_arr_off
) {
    if (!resolve_valid_rank(rank_ptr, rank, world)) return;
    uint32_t cta = blockIdx.x;
    uint32_t tid = threadIdx.x;

    uint32_t mode = ctrl->mode;
    if (mode == 0u || ctrl->overflow != 0u || record_bytes != 576u) return;

    bool is_prefix = (mode == 1u);
    uint64_t end = (*end_ptr > 0) ? static_cast<uint64_t>(*end_ptr) : 0ULL;
    uint32_t new_base = is_prefix ? 0u : ctrl->new_base;

    __shared__ uint32_t s_cnt[16];
    __shared__ uint32_t s_off[16];
    __shared__ uint32_t s_max_cnt;
    if (tid == 0u) {
        uint32_t m = 0u;
        for (uint32_t p = 0u; p < world; ++p) {
            uint32_t c;
            uint32_t o;
            if (is_prefix) {
                c = (end > p) ? static_cast<uint32_t>((end - 1ULL - p) / world + 1ULL) : 0u;
                o = 0u;
            } else {
                c = ctrl->owner_counts[p];
                o = ctrl->owner_offsets[p];
            }
            s_cnt[p] = c;
            s_off[p] = o;
            if (c > m) m = c;
        }
        s_max_cnt = m;
    }
    __syncthreads();

    uint32_t max_cnt = s_max_cnt;
    if (max_cnt == 0u) return;

    uint32_t num_chunks = (max_cnt + chunk_cap - 1u) / chunk_cap;
    char* self_base = reinterpret_cast<char*>(peer_bases[rank]);
    uint32_t* stage_step_ptr = reinterpret_cast<uint32_t*>(self_base + stage_step_off);
    uint32_t base_epoch = *stage_step_ptr;
    uint32_t* local_arr = reinterpret_cast<uint32_t*>(self_base + stage_arr_off);
    uint32_t* local_seqA = reinterpret_cast<uint32_t*>(self_base + seqA_off);
    uint32_t* local_seqB = reinterpret_cast<uint32_t*>(self_base + seqB_off);
    uint32_t* local_can_send = reinterpret_cast<uint32_t*>(self_base + can_send_off);

    uint64_t slot_stride = static_cast<uint64_t>(chunk_cap) * record_bytes;
    uint64_t bank_stride = static_cast<uint64_t>(world) * slot_stride;

    for (uint32_t ch = 0u; ch < num_chunks; ++ch) {
        uint32_t epoch = base_epoch + ch + 1u;
        uint32_t bank = epoch & 1u;
        uint32_t cstart = ch * chunk_cap;

        uint32_t my_cnt = (s_cnt[rank] > cstart) ? (s_cnt[rank] - cstart) : 0u;
        if (my_cnt > chunk_cap) my_cnt = chunk_cap;

        char* self_bank = self_base + stage_off + static_cast<uint64_t>(bank) * bank_stride;

        if (world == 8u) {
            uint32_t sock_base = rank & 4u;
            uint32_t twin = sm89_twin(rank);
            bool cta_same_sock = ((cta & 4u) == sock_base);
            bool cta_is_self = (cta == rank);
            bool cta_is_twin = (cta == twin);

            // Step 1: Wait until target peer finished reading this bank in epoch - 2 before writing
            if (cta_same_sock && !cta_is_self) {
                if (tid == 0u) wait_seq_ge(&local_can_send[cta], epoch - 2u);
                __syncthreads();
            } else if (cta_is_twin) {
                if (tid == 0u) wait_seq_ge(&local_can_send[twin], epoch - 2u);
                __syncthreads();
            } else if (!cta_same_sock) {
                // This CTA forwards twin's shard to intra peer target = sm89_twin(cta)
                uint32_t fwd_dst = sm89_twin(cta);
                if (tid == 0u) wait_seq_ge(&local_can_send[fwd_dst], epoch - 2u);
                __syncthreads();
            }

            // Step 2: Phase A (self + 3 intra peers + twin) OR Phase B forwarder (3 remote-slot CTAs)
            if (cta_is_self) {
                if (my_cnt > 0u) {
                    char* dst_self = is_prefix
                        ? record_slab
                        : (record_slab + static_cast<uint64_t>(new_base + s_off[rank] + cstart) * record_bytes);
                    push_local_records_to_dst(
                        dst_self, local_cache, table, new_tokens, is_prefix,
                        rank, world, page_size, cstart, my_cnt, s_off[rank], page_stride_bytes,
                        record_bytes, table_width, num_physical_pages, is_prefix, tid);
                }
            } else if (cta_same_sock || cta_is_twin) {
                char* dst_base = reinterpret_cast<char*>(peer_bases[cta]);
                if (my_cnt > 0u) {
                    char* dst_slot = dst_base + stage_off + static_cast<uint64_t>(bank) * bank_stride
                                   + static_cast<uint64_t>(rank) * slot_stride;
                    push_local_records_to_dst(
                        dst_slot, local_cache, table, new_tokens, is_prefix,
                        rank, world, page_size, cstart, my_cnt, s_off[rank], page_stride_bytes,
                        record_bytes, table_width, num_physical_pages, false, tid);
                }
                __threadfence_system();
                __syncthreads();
                if (tid == 0u) {
                    uint32_t* dst_seqA = reinterpret_cast<uint32_t*>(dst_base + seqA_off);
                    st_release_sys_u32(&dst_seqA[rank], epoch);
                }
            } else {
                // cta is on remote socket and NOT twin -> waits for twin's shard, forwards to intra peer fwd_dst
                uint32_t fwd_dst = sm89_twin(cta);
                uint32_t twin_cnt = (s_cnt[twin] > cstart) ? (s_cnt[twin] - cstart) : 0u;
                if (twin_cnt > chunk_cap) twin_cnt = chunk_cap;
                if (tid == 0u) {
                    wait_seq_ge(&local_seqA[twin], epoch);
                }
                __syncthreads();
                char* dst_base = reinterpret_cast<char*>(peer_bases[fwd_dst]);
                if (twin_cnt > 0u) {
                    const char* src_slot = self_bank + static_cast<uint64_t>(twin) * slot_stride;
                    char* dst_slot = dst_base + stage_off + static_cast<uint64_t>(bank) * bank_stride
                                   + static_cast<uint64_t>(twin) * slot_stride;
                    copy_bytes_v4(dst_slot, src_slot, static_cast<uint64_t>(twin_cnt) * record_bytes, tid, 256u);
                }
                __threadfence_system();
                __syncthreads();
                if (tid == 0u) {
                    uint32_t* dst_seqB = reinterpret_cast<uint32_t*>(dst_base + seqB_off);
                    st_release_sys_u32(&dst_seqB[twin], epoch);
                }
            }

            // Step 3: Each CTA cta != rank unpacks slot cta from local bank into local record_slab
            if (!cta_is_self) {
                uint32_t p_cnt = (s_cnt[cta] > cstart) ? (s_cnt[cta] - cstart) : 0u;
                if (p_cnt > chunk_cap) p_cnt = chunk_cap;
                if (cta_same_sock || cta_is_twin) {
                    if (tid == 0u) wait_seq_ge(&local_seqA[cta], epoch);
                } else {
                    if (tid == 0u) wait_seq_ge(&local_seqB[cta], epoch);
                }
                __syncthreads();
                unpack_slot_to_slab(
                    record_slab, self_bank + static_cast<uint64_t>(cta) * slot_stride,
                    is_prefix, new_base, s_off[cta], cta, world, cstart, p_cnt, record_bytes, tid);
            }
        } else {
            // Generic world != 8 1-hop posted-write path
            if (cta == rank) {
                if (my_cnt > 0u) {
                    char* dst_self = is_prefix
                        ? record_slab
                        : (record_slab + static_cast<uint64_t>(new_base + s_off[rank] + cstart) * record_bytes);
                    push_local_records_to_dst(
                        dst_self, local_cache, table, new_tokens, is_prefix,
                        rank, world, page_size, cstart, my_cnt, s_off[rank], page_stride_bytes,
                        record_bytes, table_width, num_physical_pages, is_prefix, tid);
                }
            } else {
                if (tid == 0u) wait_seq_ge(&local_can_send[cta], epoch - 2u);
                __syncthreads();
                char* dst_base = reinterpret_cast<char*>(peer_bases[cta]);
                if (my_cnt > 0u) {
                    char* dst_slot = dst_base + stage_off + static_cast<uint64_t>(bank) * bank_stride
                                   + static_cast<uint64_t>(rank) * slot_stride;
                    push_local_records_to_dst(
                        dst_slot, local_cache, table, new_tokens, is_prefix,
                        rank, world, page_size, cstart, my_cnt, s_off[rank], page_stride_bytes,
                        record_bytes, table_width, num_physical_pages, false, tid);
                }
                __threadfence_system();
                __syncthreads();
                if (tid == 0u) {
                    uint32_t* dst_seqA = reinterpret_cast<uint32_t*>(dst_base + seqA_off);
                    st_release_sys_u32(&dst_seqA[rank], epoch);
                    wait_seq_ge(&local_seqA[cta], epoch);
                }
                __syncthreads();
                uint32_t p_cnt = (s_cnt[cta] > cstart) ? (s_cnt[cta] - cstart) : 0u;
                if (p_cnt > chunk_cap) p_cnt = chunk_cap;
                unpack_slot_to_slab(
                    record_slab, self_bank + static_cast<uint64_t>(cta) * slot_stride,
                    is_prefix, new_base, s_off[cta], cta, world, cstart, p_cnt, record_bytes, tid);
            }
        }

        // Step 4: Ensure all local CTAs finished reading self_bank[bank] before releasing it to peers
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            uint32_t arr_slot = epoch & 3u;
            atomic_add_acq_rel_gpu_u32(&local_arr[arr_slot], 1u);
            wait_local_u32_ge_acq(&local_arr[arr_slot], world);
            if (cta != rank) {
                __threadfence_system();
                char* dst_base = reinterpret_cast<char*>(peer_bases[cta]);
                uint32_t* dst_can = reinterpret_cast<uint32_t*>(dst_base + can_send_off);
                st_release_sys_u32(&dst_can[rank], epoch);
            }
        }
        __syncthreads();
        if (cta == rank && tid == 0u) {
            uint32_t arr_prev_slot = (epoch - 2u) & 3u;
            st_release_gpu_u32(&local_arr[arr_prev_slot], 0u);
        }
        __syncthreads();
    }

    if (cta == rank && tid == 0u) {
        *stage_step_ptr = base_epoch + num_chunks;
    }
}

}  // extern "C"
