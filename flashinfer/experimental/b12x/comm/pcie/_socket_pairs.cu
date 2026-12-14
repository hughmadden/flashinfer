// TP8 BF16 all-reduce for two groups of four PCIe peers. Small transfers
// use FP32 partials between local groups [0,4) and [4,8). Larger transfers
// distribute the BF16 inputs by eighths. Both reduce the same rank pairs
// in FP32 and round the result once.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda/std/bit>

using cuda::std::bit_cast;

namespace {

using Pack = uint4;
using Word = unsigned;
constexpr int kPointerStride = 16;
constexpr int kFlatMinPacks = 57344;
constexpr int kFlatMaxPacks = 524288;
// Reserve [150_528, 159_744) bytes in each rank's signal slab exclusively for
// socket_pairs so CuTe oneshot barriers and counters in [0, 150_528) cannot collide.
constexpr int kSignalWordOffset = 150528 / sizeof(Word);

__device__ __forceinline__ Word* flag_bank(Word* const* flags, int rank) {
    return flags[rank] + kSignalWordOffset;
}

__device__ __forceinline__ int twin_of(int rank) {
    // Packed 4-bit LUT {7, 4, 6, 5, 1, 3, 2, 0} avoids slow 1->0 links on gpu19 & gpu20.
    return int((0x02315647u >> ((rank & 7) * 4)) & 7u);
}

__device__ __forceinline__ int owner_of(int rank) {
    return rank < 4 ? rank : twin_of(rank);
}

__device__ __forceinline__ Word add_pair(Word x, Word y) {
    Word out;
    float lo = __uint_as_float(x << 16) + __uint_as_float(y << 16);
    float hi = __uint_as_float(x & 0xffff0000u) + __uint_as_float(y & 0xffff0000u);
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

__device__ __forceinline__ Pack input(const Pack* src, const Pack* extra, int i) {
    Pack a = src[i];
    if (extra) {
        Pack b = extra[i];
        a = make_uint4(add_pair(a.x, b.x), add_pair(a.y, b.y),
                       add_pair(a.z, b.z), add_pair(a.w, b.w));
    }
    return a;
}

__device__ __forceinline__ float2 expand(Word x) {
    return make_float2(__uint_as_float(x << 16), __uint_as_float(x & 0xffff0000u));
}

__device__ __forceinline__ float2 reduce(Word a, Word b, Word c, Word d) {
    auto x = expand(a), y = expand(b), z = expand(c), w = expand(d);
    return make_float2((x.x + y.x) + (z.x + w.x), (x.y + y.y) + (z.y + w.y));
}

__device__ __forceinline__ Word finish(float x, float y, float a, float b) {
    Word v;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(v) : "f"(y + b), "f"(x + a));
    return v;
}

// Each block handles the same lane positions on every rank. The final
// acknowledgement prevents even a differently sized next launch from
// overwriting a slow reader. Reuse of a phase flag requires the peer to
// have participated in a later phase, so equality works across rollover.
template<int Phase, int First, int End>
__device__ __forceinline__ void exchange(Word* const* flags, int rank, Word epoch) {
    __syncthreads();
    int n = int(threadIdx.x) + First;
    if (n < End) {
        int other = (End <= 4 && n == 3) ? twin_of(rank) : (rank ^ (n + 1));
        int offset = 64 * int(blockIdx.x) + 8 * (Phase + 1);
        Word* remote = flag_bank(flags, other) + offset + rank;
        Word* local = flag_bank(flags, rank) + offset + other;
        asm volatile("st.release.sys.global.u32 [%0], %1;" ::
                     "l"(remote), "r"(epoch) : "memory");
        Word seen;
        do {
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" :
                         "=r"(seen) : "l"(local) : "memory");
        } while (seen != epoch);
    }
    __syncthreads();
}

__device__ __forceinline__ Pack* result(Pack* const* table, int rank,
                                        int channel, int capacity,
                                        long long payload_offset) {
    // For each stripe, three quarters of slab 0 hold partner inputs.
    // Two quarters of slab 1 hold the twin's FP32 partial. The other
    // three quarters hold the final all-gather from local partners.
    return channel == 0 ? table[rank] + payload_offset + 3 * capacity
                        : table[kPointerStride + rank] + payload_offset + (channel + 1) * capacity;
}

__device__ __forceinline__ Word reduce_eight(
        Word x0, Word x1, Word x2, Word x3,
        Word x4, Word x5, Word x6, Word x7) {
    float2 a = reduce(x0, x1, x2, x3);
    float2 b = reduce(x4, x5, x6, x7);
    return finish(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ Pack add_eight(const Pack (&x)[8]) {
    return make_uint4(
        reduce_eight(x[0].x, x[1].x, x[2].x, x[3].x,
                     x[4].x, x[5].x, x[6].x, x[7].x),
        reduce_eight(x[0].y, x[1].y, x[2].y, x[3].y,
                     x[4].y, x[5].y, x[6].y, x[7].y),
        reduce_eight(x[0].z, x[1].z, x[2].z, x[3].z,
                     x[4].z, x[5].z, x[6].z, x[7].z),
        reduce_eight(x[0].w, x[1].w, x[2].w, x[3].w,
                     x[4].w, x[5].w, x[6].w, x[7].w));
}

__device__ __forceinline__ Pack* flat_input(Pack* const* table, int rank,
                                            int partner, int n,
                                            long long payload_offset) {
    // Store partner 7 in slab 1 [0, n) so slab 0 writes stay in [0, 6*n) <=
    // 3/4 of capacity and stay disjoint from trailing paired-path reads of
    // slab 0 [3/4 * capacity, capacity) and slab 1 [1/2 * capacity, capacity).
    return partner == 7 ? table[kPointerStride + rank] + payload_offset
                        : table[rank] + payload_offset + (partner - 1) * n;
}

__device__ __forceinline__ void flat_eighth(
        Pack* const* table, Word* const* flags, const Pack* src, const Pack* extra,
        Pack* out, int rank, int size, Word epoch, long long payload_offset) {
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int n = size / 8;
    const int start = rank * n;
    for (int i = first; i < n; i += stride) {
        #pragma unroll
        for (int p = 1; p < 8; ++p) {
            int other = rank ^ p;
            flat_input(table, other, p, n, payload_offset)[i] =
                input(src, extra, other * n + i);
        }
    }
    // An earlier paired launch acknowledged all local ranks and the twin.
    // The twin gathered from its three peers before acknowledging, so none
    // of those peers still needs its input slots. Wait for every rank before
    // replacing any output slots, even if the launch geometry changed.
    exchange<4, 0, 7>(flags, rank, epoch);
    for (int i = first; i < n; i += stride) {
        Pack terms[8];
        terms[0] = input(src, extra, start + i);
        #pragma unroll
        for (int p = 1; p < 8; ++p) {
            terms[p] = flat_input(table, rank, p, n, payload_offset)[i];
        }
        Pack value = add_eight(terms);
        out[start + i] = value;
        #pragma unroll
        for (int p = 1; p < 8; ++p) {
            table[kPointerStride + (rank ^ p)][payload_offset + p * n + i] = value;
        }
    }
    exchange<5, 0, 7>(flags, rank, epoch);
    for (int i = first; i < n; i += stride) {
        #pragma unroll
        for (int p = 1; p < 8; ++p) {
            out[(rank ^ p) * n + i] =
                table[kPointerStride + rank][payload_offset + p * n + i];
        }
    }
    exchange<6, 0, 7>(flags, rank, epoch);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(1024) socket_pairs_bf16(
        Pack* const* table, Word* const* flags, const Pack* src, const Pack* extra,
        Pack* out, int rank, int size, int capacity, long long payload_offset) {
    __shared__ Word sequence;
    if (size >= kFlatMinPacks && size < kFlatMaxPacks && (size & 7) == 0) {
        // Each rank owns one eighth and exchanges BF16 inputs and results with
        // all seven partners using its own per-block counter and phase flags.
        if (threadIdx.x == 0) {
            sequence = ++flag_bank(flags, rank)[64 * blockIdx.x + 1];
        }
        __syncthreads();
        flat_eighth(table, flags, src, extra, out, rank, size, sequence, payload_offset);
        return;
    }
    if (threadIdx.x == 0) {
        sequence = ++flag_bank(flags, rank)[64 * blockIdx.x];
    }
    __syncthreads();
    const Word epoch = sequence;
    const int lane = owner_of(rank);
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int width = size / 4;
    const int quarter = capacity / 4;
    Pack* const local = table[rank] + payload_offset;
    for (int i = first; i < width; i += stride) {
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            int other = rank ^ (p + 1);
            Pack* peer = table[other] + payload_offset;
            peer[p * quarter + i] = input(src, extra, owner_of(other) * width + i);
        }
    }
    exchange<0, 0, 3>(flags, rank, epoch);

    Pack* twin = table[kPointerStride + twin_of(rank)] + payload_offset;
    for (int i = first; i < width; i += stride) {
        Pack a = input(src, extra, lane * width + i);
        Pack b = local[i], c = local[quarter + i], d = local[2 * quarter + i];
        float2 w = reduce(a.x, b.x, c.x, d.x);
        float2 x = reduce(a.y, b.y, c.y, d.y);
        float2 y = reduce(a.z, b.z, c.z, d.z);
        float2 z = reduce(a.w, b.w, c.w, d.w);
        Pack lo = bit_cast<Pack>(make_float4(w.x, w.y, x.x, x.y));
        Pack hi = bit_cast<Pack>(make_float4(y.x, y.y, z.x, z.y));
        // Only the owning thread reuses these two input positions.
        local[i] = lo;
        local[quarter + i] = hi;
        twin[i] = lo;
        twin[quarter + i] = hi;
    }
    exchange<1, 3, 4>(flags, rank, epoch);

    const Pack* received = table[kPointerStride + rank] + payload_offset;
    for (int i = first; i < width; i += stride) {
        float4 a = bit_cast<float4>(local[i]), b = bit_cast<float4>(local[quarter + i]);
        float4 c = bit_cast<float4>(received[i]), d = bit_cast<float4>(received[quarter + i]);
        Pack value = make_uint4(finish(a.x, a.y, c.x, c.y), finish(a.z, a.w, c.z, c.w),
                                finish(b.x, b.y, d.x, d.y), finish(b.z, b.w, d.z, d.w));
        out[lane * width + i] = value;
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            result(table, rank ^ (p + 1), p, quarter, payload_offset)[i] = value;
        }
    }
    exchange<2, 0, 3>(flags, rank, epoch);
    for (int i = first; i < width; i += stride) {
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            out[owner_of(rank ^ (p + 1)) * width + i] =
                result(table, rank, p, quarter, payload_offset)[i];
        }
    }
    exchange<3, 0, 4>(flags, rank, epoch);
}
