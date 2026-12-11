// EXLR8 v4 PMUL1X-F16 grouped feed-forward projections for SM89.
//
// The ring, product constants, FP16 codebook and 16x16 fragment order follow
// knapcio/kimi-fast (kimi_ptx.cuh, 8a7a036) and KindlingAI EXLR8. The launch
// geometry here decouples the number of 128-column units from the world size.
// Each warp computes 16 output channels for 8 or 16 rows. Each CTA fuses two
// projections, their inverse transforms, SiTU and the next input transform.
// All kernels take device-resident counts, including during graph replay.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {
using U = uint32_t;
using BF = __nv_bfloat16;
constexpr float kScale = 1774.f / 262144.f;
constexpr float kNorm = 0.08838834764831844f;

__device__ __forceinline__ U pair_value(U state) {
    U a = state * 0x13755ec1u, b = state * 0xf8d9b559u;
    U x = __dp4a(__byte_perm(a, b, 0x7610), 0x01010101u, 0x6400u);
    U y = __dp4a(__byte_perm(a, b, 0x5432), 0x01010101u, 0x6400u);
    U sums = __byte_perm(x, y, 0x5410);
    U result;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(result) : "r"(sums), "r"(0x65fe65feu));
    return result;
}

// Four pairs in the MMA A operand. The stream runs MSB first in little-endian
// words. The first state wraps from the end of each 128-pair ring.
template<int Bits>
struct Ring {
    int w, next, offset;
    __device__ __forceinline__ explicit Ring(int lane) {
        constexpr int width = Bits * 128;
        int pos = ((4 * lane + 1) * Bits + width - 20) % width;
        w = pos / 32;
        next = (w + 1) % (4 * Bits);
        offset = pos & 31;
    }
    __device__ __forceinline__ void unpack(const U* codes, U (&a)[4]) const {
        U words = __funnelshift_l(codes[next], codes[w], offset);
        a[0] = pair_value(words >> 12);
        a[2] = pair_value((words >> (12 - Bits)) & 0xfffff);
        a[1] = pair_value((words >> (12 - 2 * Bits)) & 0xfffff);
        a[3] = pair_value((words >> (12 - 3 * Bits)) & 0xfffff);
    }
};

__device__ __forceinline__ void mma(const U (&a)[4], U lo, U hi, float (&out)[4]) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(out[0]), "+f"(out[1]), "+f"(out[2]), "+f"(out[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi));
}

__device__ __forceinline__ void transform(float (&x)[4]) {
    float a = x[0] + x[1], b = x[0] - x[1], c = x[2] + x[3], d = x[2] - x[3];
    x[0] = a + c; x[1] = b + d; x[2] = a - c; x[3] = b - d;
    #pragma unroll
    for (int m = 1; m <= 16; m *= 2) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float peer = __shfl_xor_sync(0xffffffff, x[i], m);
            x[i] = peer + ((threadIdx.x & m) ? -x[i] : x[i]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) x[i] *= kNorm;
}

__device__ __forceinline__ void async16(U* dest, const U* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"((U)__cvta_generic_to_shared(dest)), "l"(src) : "memory");
}

__device__ __forceinline__ void wait_tile() {
    asm volatile("cp.async.commit_group; cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

__device__ __forceinline__ int2 prefix(int2 x) {
    #pragma unroll
    for (int offset = 1; offset < 32; offset *= 2) {
        int a = __shfl_up_sync(0xffffffff, x.x, offset);
        int b = __shfl_up_sync(0xffffffff, x.y, offset);
        if ((threadIdx.x & 31) >= offset) { x.x += a; x.y += b; }
    }
    return x;
}

constexpr int kThreads = 256;
constexpr int kStride = 136;
struct Group { int expert, start, size; };

template<int Bits, int Rows>
struct Tile {
    static constexpr int words = 64 * 4 * Bits;
    union {
        struct {
            U code[2][words];
            half in[2][Rows][kStride];
        } step;
        float out[2][Rows][kStride];
    };
    int slots[Rows];
    __device__ __forceinline__ void load(int i, const U* src) {
        #pragma unroll
        for (int j = threadIdx.x * 4; j < words; j += kThreads * 4)
            async16(&step.code[i][j], src + j);
    }
    __device__ __forceinline__ void multiply(int i, Ring<Bits> ring, float (&acc)[Rows / 8][4]) {
        int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            U a[4];
            ring.unpack(step.code[i] + (8 * k + warp) * 4 * Bits, a);
            #pragma unroll
            for (int r = 0; r < Rows / 8; ++r) {
                const U* p = reinterpret_cast<const U*>(&step.in[i][8 * r + lane / 4][16 * k]);
                mma(a, p[lane % 4], p[4 + lane % 4], acc[r]);
            }
        }
    }
    __device__ __forceinline__ void scatter(int i, const float (&acc)[Rows / 8][4], float scale = kScale) {
        int lane = threadIdx.x % 32, col = 16 * (threadIdx.x / 32) + lane / 4;
        #pragma unroll
        for (int r = 0; r < Rows / 8; ++r) {
            int row = 8 * r + 2 * (lane % 4);
            out[i][row][col] = acc[r][0] * scale;
            out[i][row + 1][col] = acc[r][1] * scale;
            out[i][row][col + 8] = acc[r][2] * scale;
            out[i][row + 1][col + 8] = acc[r][3] * scale;
        }
    }
    __device__ __forceinline__ void inverse(int i, int row, float (&x)[4]) {
        int col = (threadIdx.x % 32) * 4;
        #pragma unroll
        for (int j = 0; j < 4; ++j) x[j] = out[i][row][col + j];
        transform(x);
    }
};

template<int Rows, bool Shared>
__device__ __forceinline__ Group assignment(const int* groups, const int* slots, int tokens,
                                            int (&ids)[Rows]) {
    int i = blockIdx.y;
    Group g;
    if constexpr (Shared) {
        g = {0, Rows * i, min(Rows, tokens - Rows * i)};
    } else {
        if (i >= groups[0]) return {0, 0, 0};
        g = reinterpret_cast<const Group*>(groups + 1)[i];
    }
    if (threadIdx.x < g.size) {
        int p = g.start + threadIdx.x;
        ids[threadIdx.x] = Shared ? p : slots[p];
    }
    __syncthreads();
    return g;
}

__device__ __forceinline__ void activate(float (&a)[4], const float (&b)[4], const half* inner,
                                        half* intermediate, int lane, int expert, int slot, int unit,
                                        int experts, int units) {
    int col = unit * 128 + lane * 4;
    int base = expert * units * 128 + col, pitch = experts * units * 128;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float x = a[i] * __half2float(inner[base + i]);
        float y = b[i] * __half2float(inner[base + pitch + i]);
        float z = 2.f * tanhf(x * .25f);
        a[i] = (z + z * tanhf(.5f * x)) * (25.f * tanhf(.04f * y))
            * __half2float(inner[base + 2 * pitch + i]);
    }
    transform(a);
    auto* p = reinterpret_cast<half2*>(intermediate + slot * units * 128 + col);
    p[0] = __floats2half2_rn(a[0], a[1]);
    p[1] = __floats2half2_rn(a[2], a[3]);
}

template<int Bits, int Rows, bool Split>
__device__ __forceinline__ void fc1(const float* prepared, const U* code, const half* outer,
                                   const half* inner, const int* groups, const int* slots,
                                   half* intermediate, int tokens, int experts, int blocks, int units,
                                   float* sums, int slices) {
    constexpr bool shared = Bits == 4;
    __shared__ Tile<Bits, Rows> s;
    Group g = assignment<Rows, shared>(groups, slots, tokens, s.slots);
    if (!g.size) return;
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32, unit = Split ? blockIdx.x / slices : blockIdx.x;
    const int slice = Split ? blockIdx.x % slices : 0;
    const int begin = Split ? (slice * blocks) / slices : 0;
    const int end = Split ? ((slice + 1) * blocks) / slices : blocks;
    Ring<Bits> ring(lane);
    float gate[Rows / 8][4] = {}, up[Rows / 8][4] = {};
    const size_t proj = size_t(experts) * units * blocks * s.words;
    const U* first = code + (size_t(g.expert) * units + unit) * blocks * s.words;
    for (int k = begin; k < end; ++k) {
        const U* tile = first + k * s.words;
        s.load(0, tile);
        s.load(1, tile + proj);
        #pragma unroll
        for (int row = warp; row < Rows; row += 8) {
            int src = row < g.size ? (s.slots[row] / (shared ? 1 : 16)) : 0;
            float4 v = (row < g.size)
                ? reinterpret_cast<const float4*>(prepared)[(src * blocks + k) * 32 + lane]
                : make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                float m = __half2float(outer[(i * experts + g.expert) * blocks + k]);
                auto* p = reinterpret_cast<half2*>(&s.step.in[i][row][lane * 4]);
                p[0] = __floats2half2_rn(v.x * m, v.y * m);
                p[1] = __floats2half2_rn(v.z * m, v.w * m);
            }
        }
        wait_tile();
        s.multiply(0, ring, gate);
        s.multiply(1, ring, up);
        __syncthreads();
    }
    if constexpr (Split) {
        // Write in original route order. A warp reduces the slices in that
        // order before scaling or applying any nonlinear operation.
        s.scatter(0, gate, 1.f);
        s.scatter(1, up, 1.f);
        __syncthreads();
        for (int row = warp; row < g.size; row += 8) {
            int index = (s.slots[row] * units + unit) * slices + slice;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                reinterpret_cast<float4*>(sums)[(index * 2 + i) * 32 + lane] =
                    reinterpret_cast<const float4*>(s.out[i][row])[lane];
            }
        }
        return;
    }
    s.scatter(0, gate);
    s.scatter(1, up);
    __syncthreads();
    for (int row = warp; row < g.size; row += 8) {
        float a[4], b[4];
        s.inverse(0, row, a);
        s.inverse(1, row, b);
        activate(a, b, inner, intermediate, lane, g.expert, s.slots[row], unit, experts, units);
    }
}

template<int Bits, int Rows>
__device__ __forceinline__ void fc2(const half* intermediate, const U* code, const half* outer,
                                   const int8_t* signs, const int* groups, const int* slots,
                                   float* partial, BF* output, int tokens, int experts,
                                   int blocks, int units, int first) {
    constexpr bool shared = Bits == 4;
    __shared__ Tile<Bits, Rows> s;
    Group g = assignment<Rows, shared>(groups, slots, tokens, s.slots);
    if (!g.size) return;
    int lane = threadIdx.x % 32, warp = threadIdx.x / 32, ob = first + blockIdx.x;
    Ring<Bits> ring(lane);
    float acc[Rows / 8][4] = {};
    const U* down = code + (size_t(2 * experts + g.expert) * blocks + ob) * units * s.words;
    for (int k = 0; k < units; ++k) {
        s.load(0, down + k * s.words);
        #pragma unroll
        for (int row = warp; row < Rows; row += 8) {
            uint2 v = row < g.size
                ? reinterpret_cast<const uint2*>(intermediate)[(s.slots[row] * units + k) * 32 + lane]
                : make_uint2(0, 0);
            *reinterpret_cast<uint2*>(&s.step.in[0][row][lane * 4]) = v;
        }
        wait_tile();
        s.multiply(0, ring, acc);
        __syncthreads();
    }
    s.scatter(0, acc);
    __syncthreads();
    float mag = __half2float(outer[(2 * experts + g.expert) * blocks + ob]);
    for (int row = warp; row < g.size; row += 8) {
        int col = ob * 128 + lane * 4;
        float v[4];
        if constexpr (shared) s.inverse(0, row, v);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int p = s.slots[row] * blocks * 128 + col + i;
            if constexpr (shared) {
                output[p] = __float2bfloat16(v[i] * mag * float(signs[blocks * 128 + col + i]));
            } else {
                // All routes use the same sign vector. Apply the inverse WHT once after summation.
                int dst = (s.slots[row] * gridDim.x + blockIdx.x) * 128 + lane * 4 + i;
                partial[dst] = s.out[0][row][lane * 4 + i] * mag;
            }
        }
    }
}
}  // namespace

// Run only for small launches. Masked slots have no producer and must
// remain unread even if they held valid values on the previous graph replay.
extern "C" __global__ __launch_bounds__(256)
void pmul_gate_merge(const float* sums, const half* inner, const int* ids, half* intermediate,
                     int pairs, int units, int experts, int slices) {
    const int index = blockIdx.x * 8 + threadIdx.x / 32;
    if (index >= pairs * units) return;
    const int lane = threadIdx.x % 32, unit = index % units, slot = index / units;
    const int expert = ids ? ids[slot] : 0;
    if (unsigned(expert) >= unsigned(experts)) return;
    float a[4] = {}, b[4] = {};
    for (int j = 0; j < slices; ++j) {
        const float4* p = reinterpret_cast<const float4*>(sums) + (index * slices + j) * 64 + lane;
        float4 x = p[0], y = p[32];
        a[0] += x.x; a[1] += x.y; a[2] += x.z; a[3] += x.w;
        b[0] += y.x; b[1] += y.y; b[2] += y.z; b[3] += y.w;
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[j] *= kScale;
        b[j] *= kScale;
    }
    transform(a);
    transform(b);
    activate(a, b, inner, intermediate, lane, expert, slot, unit, experts, units);
}

// A single 1024-thread CTA creates a compact table of non-empty expert groups.
// Scatter order has no effect on the sum, which reads the original top-k slots.
extern "C" __global__ __launch_bounds__(1024)
void pmul_groups(const int* ids, int* groups, int* slots, int pairs, int experts, int rows) {
    __shared__ int count[1024], cursor[1024];
    __shared__ int2 totals[32];
    int t = threadIdx.x;
    count[t] = 0;
    __syncthreads();
    for (int p = t; p < pairs; p += 1024) {
        int e = ids[p];
        if (unsigned(e) < unsigned(experts)) atomicAdd(&count[e], 1);
    }
    __syncthreads();
    int n = count[t], tile_count = (n + rows - 1) / rows;
    int2 scan = prefix(make_int2(n, tile_count));
    if ((t & 31) == 31) totals[t / 32] = scan;
    __syncthreads();
    if (t < 32) {
        int2 v = prefix(totals[t]);
        totals[t] = v;
        if (t == 31) groups[0] = v.y;
    }
    __syncthreads();
    int2 prev = t >= 32 ? totals[t / 32 - 1] : make_int2(0, 0);
    int begin = prev.x + scan.x - n, tile = prev.y + scan.y - tile_count;
    cursor[t] = begin;
    for (int i = 0; i < tile_count; ++i)
        reinterpret_cast<Group*>(groups + 1)[tile + i] = {t, begin + i * rows, min(rows, n - i * rows)};
    __syncthreads();
    for (int p = t; p < pairs; p += 1024) {
        int e = ids[p];
        if (unsigned(e) < unsigned(experts)) slots[atomicAdd(&cursor[e], 1)] = p;
    }
}

extern "C" __global__ __launch_bounds__(256)
void pmul_input(const BF* x, const int8_t* signs, float* prepared, int tokens, int blocks) {
    int i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= tokens * blocks) return;
    int col = (threadIdx.x & 31) * 4, base = i * 128 + col;
    float v[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        v[j] = __bfloat162float(x[base + j]) * float(signs[(i % blocks) * 128 + col + j]);
    transform(v);
    *reinterpret_cast<float4*>(prepared + base) = make_float4(v[0], v[1], v[2], v[3]);
}

extern "C" __global__ __launch_bounds__(256)
void pmul_sum(const float* partial, const int8_t* signs, const int* ids, const float* weights,
              BF* output, int tokens, int experts, int blocks, int first, int width) {
    int i = blockIdx.x * 8 + threadIdx.x / 32;
    if (i >= tokens * width) return;
    int row = i / width, local = (i % width) * 128 + (threadIdx.x & 31) * 4;
    int col = first * 128 + local;
    float v[4] = {};
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        int p = row * 16 + k;
        if (unsigned(ids[p]) < unsigned(experts)) {
            float4 x = *reinterpret_cast<const float4*>(partial + p * width * 128 + local);
            float w = weights[p];
            v[0] += x.x * w; v[1] += x.y * w; v[2] += x.z * w; v[3] += x.w * w;
        }
    }
    transform(v);
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        output[row * blocks * 128 + col + j] = __float2bfloat16(v[j] * float(signs[blocks * 128 + col + j]));
}

// A tile decoder also supports independent format checks on a real shard.
template<int Bits>
__device__ __forceinline__ void decode(const U* code, half* dest) {
    int lane = threadIdx.x, tile = blockIdx.x;
    U pairs[4];
    Ring<Bits> ring(lane);
    ring.unpack(code + tile * Bits * 4, pairs);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int r = lane / 4 + 8 * (i % 2), c = 2 * (lane % 4) + 8 * (i / 2);
        *reinterpret_cast<U*>(dest + tile * 256 + r * 16 + c) = pairs[i];
    }
}

#define INSTANTIATE(B, R) \
extern "C" __global__ __launch_bounds__(256, 3) \
void pmul_gate_##B##_##R(const float* x, const U* c, const half* o, const half* in, \
    const int* groups, const int* slots, half* y, int t, int e, int b, int u) { \
    fc1<B, R, false>(x, c, o, in, groups, slots, y, t, e, b, u, nullptr, 1); \
} \
extern "C" __global__ __launch_bounds__(256, 3) \
void pmul_split_##B##_##R(const float* x, const U* c, const half* o, const half* in, \
    const int* groups, const int* slots, half* y, int t, int e, int b, int u, float* p, int slices) { \
    fc1<B, R, true>(x, c, o, in, groups, slots, y, t, e, b, u, p, slices); \
} \
extern "C" __global__ __launch_bounds__(256, 3) \
void pmul_down_##B##_##R(const half* x, const U* c, const half* o, const int8_t* s, \
    const int* groups, const int* slots, float* p, BF* y, int t, int e, int b, int u, int first) { \
    fc2<B, R>(x, c, o, s, groups, slots, p, y, t, e, b, u, first); \
}
INSTANTIATE(3, 8)
INSTANTIATE(3, 16)
INSTANTIATE(4, 8)
INSTANTIATE(4, 16)

extern "C" __global__ void pmul_tile_3(const U* code, half* out) { decode<3>(code, out); }
extern "C" __global__ void pmul_tile_4(const U* code, half* out) { decode<4>(code, out); }
