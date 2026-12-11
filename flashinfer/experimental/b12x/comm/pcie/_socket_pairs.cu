// TP8 BF16 all-reduce for two groups of four PCIe peers. Ranks [0,4)
// and [4,8) are local groups. Only equal quarters cross the socket
// boundary. Each crossing carries FP32 partials, never quantized values.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda/std/bit>

using cuda::std::bit_cast;

namespace {

using Pack = uint4;
using Word = unsigned;
constexpr int kPointerStride = 16;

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
        int other = n == 3 ? (rank ^ 4) : (rank ^ (n + 1));
        int offset = 64 * int(blockIdx.x) + 8 * (Phase + 1);
        Word* remote = flags[other] + offset + rank;
        Word* local = flags[rank] + offset + other;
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
                                        int channel, int capacity) {
    // For each stripe, three quarters of slab 0 hold partner inputs.
    // Two quarters of slab 1 hold the twin's FP32 partial. The other
    // three quarters hold the final all-gather from local partners.
    return channel == 0 ? table[rank] + 3 * capacity
                        : table[kPointerStride + rank] + (channel + 1) * capacity;
}

}  // namespace

extern "C" __global__ void socket_pairs_bf16(
        Pack* const* table, Word* const* flags, const Pack* src, const Pack* extra,
        Pack* out, int rank, int size, int capacity) {
    __shared__ Word sequence;
    if (threadIdx.x == 0) sequence = ++flags[rank][64 * blockIdx.x];
    __syncthreads();
    const Word epoch = sequence;
    const int lane = rank & 3;
    const int first = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int width = size / 4;
    const int quarter = capacity / 4;
    Pack* const local = table[rank];
    for (int i = first; i < width; i += stride) {
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            int other = rank ^ (p + 1);
            table[other][p * quarter + i] = input(src, extra, (other & 3) * width + i);
        }
    }
    exchange<0, 0, 3>(flags, rank, epoch);

    Pack* twin = table[kPointerStride + (rank ^ 4)];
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

    const Pack* received = table[kPointerStride + rank];
    for (int i = first; i < width; i += stride) {
        float4 a = bit_cast<float4>(local[i]), b = bit_cast<float4>(local[quarter + i]);
        float4 c = bit_cast<float4>(received[i]), d = bit_cast<float4>(received[quarter + i]);
        Pack value = make_uint4(finish(a.x, a.y, c.x, c.y), finish(a.z, a.w, c.z, c.w),
                                finish(b.x, b.y, d.x, d.y), finish(b.z, b.w, d.z, d.w));
        out[lane * width + i] = value;
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            result(table, rank ^ (p + 1), p, quarter)[i] = value;
        }
    }
    exchange<2, 0, 3>(flags, rank, epoch);
    for (int i = first; i < width; i += stride) {
        #pragma unroll
        for (int p = 0; p < 3; ++p) {
            out[(lane ^ (p + 1)) * width + i] = result(table, rank, p, quarter)[i];
        }
    }
    exchange<3, 0, 4>(flags, rank, epoch);
}
