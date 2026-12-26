// engine/src/nemochonk/nc_tile_kernels.cu - GGUF weights (IQ2 / IQ3 / IQ4_XS / Q4_K / Q8_0) through RDNA4's matrix cores, without int8 activations.
//
// One loop serves the prompt experts, the experts of decode windows and the dense matrix-vector products.  A wave takes 16 rows of a matrix
// (nc_tile_quant.hpp), turns their integer codes into BF16 (exact: every code of these types has at most 8 significant bits), multiplies them
// with up to 4 x 16 tokens by BF16 WMMA into a sum that starts at zero with every scale block, and adds that sum times the block's scale to
// the result, both in fp32.  Weights are never rounded: the only roundings are those of fp32 sums.
//
// Codes are looked up in a table in shared memory that holds the grids' entries as BF16 values, so the 8 waves of a block share one copy.
#include "nc_gfx12.cuh"
#include "nc_tile_quant.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::nemochonk {

#if defined(STRATA_USE_HIP)
namespace {

#if defined(__GFX12__)
using namespace moe_tiled;
template <class T> using gp = const __attribute__((address_space(1))) T*;   // global memory
using gbyte = gp<char>;
template <class T> __device__ __forceinline__ T gload(gbyte p) { return *(gp<T>)p; }

// Two small integers as BF16 pair (their fp32 forms end in 16 zero bits)
__device__ __forceinline__ uint32_t bf16_pair(int a, int b) { return perm(__float_as_uint((float)b), __float_as_uint((float)a), 0x07060302u); }
__device__ __forceinline__ float half_at(gbyte p) { return __half2float(__ushort_as_half(gload<uint16_t>(p))); }
template <class E> __device__ __forceinline__ E lut_at(const E* lut, uint32_t byte_off) { return *reinterpret_cast<const E*>(reinterpret_cast<const char*>(lut) + byte_off); }

// A codec: what a lane reads of a record (load), its 8 BF16 weights without scale at step kk (codes), the scale of kk's block (scale),
// the table (Entry, kEntries, entry).  kStride: steps per scale block.  kMin: the block also has a minimum to subtract (min_).
template <NcQuantType QT> struct Codec;

struct SignedRegs { u4_t s; float d; uint32_t nib; };
__device__ __forceinline__ uint32_t sign_or(uint32_t v, uint32_t s, int kk) { return ((s << kk) & 0x80008000u) | v; }
// 7 of 8 signs are stored; the last one's column holds the block scales (tq::pack_xxs_signs)
__device__ __forceinline__ void load_xxs(gbyte rec, const tq::Parts& at, int lane, SignedRegs& r) {
    gbyte p = rec + at.sign + lane * 16;
    u4_t s = gload<u4_t>(p);
    const uint32_t other = gload<uint32_t>(rec + at.sign + (lane ^ 16) * 16 + 12);
    r.nib = (lane & 16) ? ((other >> 16) | (s[3] & 0xFFFF0000u)) : ((s[3] >> 16) | (other & 0xFFFF0000u));
    const uint32_t x = s[0] ^ s[1] ^ s[2];
    s[3] = (s[3] & 0xFFFFu) | ((x ^ (x >> 16) ^ s[3]) << 16);
    r.s = s;
}
__device__ __forceinline__ float odd_scale(float d, uint32_t nib, int b) { return d * (float)(((nib >> (4 * b)) & 15u) * 2u + 1u); }

template <bool XXS> struct CodecIq3 {
    static constexpr NcQuantType kType = XXS ? NcQuantType::IQ3_XXS : NcQuantType::IQ3_S;
    static constexpr int kEntries = XXS ? 256 : 512, kStride = 2;
    static constexpr bool kMin = false;
    using Entry = uint2;   // 4 weights
    __device__ static Entry entry(int i) {
        const uint32_t g = XXS ? iq::c_iq3xxs_grid[i] : iq::c_iq3s_grid[i];
        return make_uint2(bf16_pair(g & 255u, (g >> 8) & 255u), bf16_pair((g >> 16) & 255u, g >> 24));
    }
    struct Regs : SignedRegs { u4_t c[2]; uint32_t h; };
    __device__ __forceinline__ static void load(gbyte rec, int lane, Regs& r) {
        constexpr tq::Parts at = tq::parts(kType);
        r.c[0] = gload<u4_t>(rec + lane * 16);
        r.c[1] = gload<u4_t>(rec + tq::kLanePart + lane * 16);
        const int row = lane & 15;
        if constexpr (XXS) {
            load_xxs(rec, at, lane, r);
            r.d = half_at(rec + at.scale + row * 2) * 0.25f;
        } else {
            r.s = gload<u4_t>(rec + at.sign + lane * 16);
            r.h = gload<uint32_t>(rec + at.high + lane * 4);
            r.nib = gload<uint32_t>(rec + at.scale + row * 4);
            r.d = half_at(rec + at.scale + 64 + row * 2);
        }
    }
    __device__ __forceinline__ static b8_t codes(const Regs& r, const Entry* lut, int kk) {
        const uint32_t w = r.c[kk >> 3][(kk >> 1) & 3];
        uint32_t a = (kk & 1) ? (w >> 13) & 0x7F8u : (w << 3) & 0x7F8u, b = (kk & 1) ? (w >> 21) & 0x7F8u : (w >> 5) & 0x7F8u;
        if constexpr (!XXS) {
            const int p = 2 * kk;   // the ninth bits: p and p + 1, to bit 11
            a |= (p <= 11 ? r.h << (11 - p) : r.h >> (p - 11)) & 0x800u;
            b |= (p + 1 <= 11 ? r.h << (10 - p) : r.h >> (p - 10)) & 0x800u;
        }
        const Entry e = lut_at(lut, a), f = lut_at(lut, b);
        return __builtin_bit_cast(b8_t, (u4_t{sign_or(e.x, r.s[0], kk), sign_or(e.y, r.s[1], kk), sign_or(f.x, r.s[2], kk), sign_or(f.y, r.s[3], kk)}));
    }
    __device__ __forceinline__ static float scale(const Regs& r, int kk) { return odd_scale(r.d, r.nib, kk >> 1); }
};
template <> struct Codec<NcQuantType::IQ3_XXS> : CodecIq3<true> {};
template <> struct Codec<NcQuantType::IQ3_S> : CodecIq3<false> {};

template <bool XXS> struct CodecIq2 {
    static constexpr NcQuantType kType = XXS ? NcQuantType::IQ2_XXS : NcQuantType::IQ2_S;
    static constexpr int kEntries = XXS ? 256 : 1024, kStride = XXS ? 2 : 1;
    static constexpr bool kMin = false;
    using Entry = uint4;   // 8 weights
    __device__ static Entry entry(int i) {
        const uint64_t g = XXS ? iq::c_iq2xxs_grid[i] : iq::c_iq2s_grid[i];
        auto b = [&](int j) { return (int)((g >> (8 * j)) & 255u); };
        return make_uint4(bf16_pair(b(0), b(1)), bf16_pair(b(2), b(3)), bf16_pair(b(4), b(5)), bf16_pair(b(6), b(7)));
    }
    struct Regs : SignedRegs { u4_t c; uint32_t h, nib2; };
    __device__ __forceinline__ static void load(gbyte rec, int lane, Regs& r) {
        constexpr tq::Parts at = tq::parts(kType);
        r.c = gload<u4_t>(rec + lane * 16);
        const int row = lane & 15;
        if constexpr (XXS) {
            load_xxs(rec, at, lane, r);
            r.d = half_at(rec + at.scale + row * 2) * 0.125f;
        } else {
            r.s = gload<u4_t>(rec + at.sign + lane * 16);
            r.h = gload<uint32_t>(rec + at.high + lane * 4);
            const uint2 n = gload<uint2>(rec + at.scale + row * 8);
            r.nib = n.x; r.nib2 = n.y;
            r.d = half_at(rec + at.scale + 128 + row * 2) * 0.125f;
        }
    }
    __device__ __forceinline__ static b8_t codes(const Regs& r, const Entry* lut, int kk) {
        const uint32_t w = r.c[kk >> 2];
        const int sh = 8 * (kk & 3);
        uint32_t a = (sh ? w >> (sh - 4) : w << 4) & 0xFF0u;
        if constexpr (!XXS) {
            const int p = 2 * kk;   // bits p and p + 1, to bits 12 and 13
            a |= (p <= 12 ? r.h << (12 - p) : r.h >> (p - 12)) & 0x3000u;
        }
        const Entry e = lut_at(lut, a);
        return __builtin_bit_cast(b8_t, (u4_t{sign_or(e.x, r.s[0], kk), sign_or(e.y, r.s[1], kk), sign_or(e.z, r.s[2], kk), sign_or(e.w, r.s[3], kk)}));
    }
    __device__ __forceinline__ static float scale(const Regs& r, int kk) {
        if constexpr (XXS) return odd_scale(r.d, r.nib, kk >> 1);
        else return odd_scale(r.d, kk < 8 ? r.nib : r.nib2, kk & 7);
    }
};
template <> struct Codec<NcQuantType::IQ2_XXS> : CodecIq2<true> {};
template <> struct Codec<NcQuantType::IQ2_S> : CodecIq2<false> {};

template <bool XS> struct CodecNibble {
    static constexpr NcQuantType kType = XS ? NcQuantType::IQ4_XS : NcQuantType::Q4_K;
    static constexpr int kEntries = 256, kStride = 2;
    static constexpr bool kMin = !XS;
    using Entry = uint32_t;   // 2 weights
    __device__ static Entry entry(int i) { return XS ? bf16_pair(iq::c_kvalues_iq4nl[i & 15], iq::c_kvalues_iq4nl[i >> 4]) : bf16_pair(i & 15, i >> 4); }
    struct Regs { u4_t c[4]; uint32_t w[3]; float d, dmin; };
    __device__ __forceinline__ static void load(gbyte rec, int lane, Regs& r) {
        constexpr tq::Parts at = tq::parts(kType);
        #pragma unroll
        for (int i = 0; i < 4; ++i) r.c[i] = gload<u4_t>(rec + i * tq::kLanePart + lane * 16);
        const int row = lane & 15;
        uint32_t dd;
        if constexpr (XS) {
            const uint2 s = gload<uint2>(rec + at.scale + row * 8);
            r.w[0] = s.x; r.w[1] = s.y; dd = s.y;
        } else {
            const u4_t s = gload<u4_t>(rec + at.scale + row * 16);
            r.w[0] = s[0]; r.w[1] = s[1]; r.w[2] = s[2]; dd = s[3];
            r.dmin = __half2float(__ushort_as_half((uint16_t)(dd >> 16)));
        }
        r.d = __half2float(__ushort_as_half((uint16_t)dd));
    }
    __device__ __forceinline__ static b8_t codes(const Regs& r, const Entry* lut, int kk) {
        const uint32_t w = r.c[kk >> 2][kk & 3];
        return __builtin_bit_cast(b8_t, (u4_t{lut_at(lut, (w << 2) & 0x3FCu), lut_at(lut, (w >> 6) & 0x3FCu), lut_at(lut, (w >> 14) & 0x3FCu),
                                              lut_at(lut, (w >> 22) & 0x3FCu)}));
    }
    __device__ __forceinline__ static float scale(const Regs& r, int kk) {
        const int b = kk >> 1;
        if constexpr (XS) {
            const uint32_t ls = b < 5 ? (r.w[0] >> (6 * b)) & 63u : b < 7 ? (r.w[1] >> (16 + 6 * (b - 5))) & 63u : (r.w[0] >> 30) | (r.w[1] >> 28) << 2;
            return r.d * ((float)ls - 32.0f);
        } else {
            const uint32_t ls = b < 5 ? (r.w[0] >> (6 * b)) & 63u : b < 7 ? (r.w[1] >> (6 * (b - 5))) & 63u
                                      : (r.w[0] >> 30) | (r.w[1] >> 30) << 2 | (r.w[2] >> 30) << 4;
            return r.d * (float)ls;
        }
    }
    __device__ __forceinline__ static float min_(const Regs& r, int kk) {
        const int b = kk >> 1;
        return r.dmin * (float)(b < 3 ? (r.w[1] >> (12 + 6 * b)) & 63u : (r.w[2] >> (6 * (b - 3))) & 63u);
    }
};
template <> struct Codec<NcQuantType::IQ4_XS> : CodecNibble<true> {};
template <> struct Codec<NcQuantType::Q4_K> : CodecNibble<false> {};

template <> struct Codec<NcQuantType::Q8_0> {
    static constexpr NcQuantType kType = NcQuantType::Q8_0;
    static constexpr int kEntries = 0, kStride = 2;
    static constexpr bool kMin = false;
    using Entry = uint32_t;
    __device__ static Entry entry(int) { return 0u; }
    struct Regs { u4_t c[8], d; };
    __device__ __forceinline__ static void load(gbyte rec, int lane, Regs& r) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) r.c[i] = gload<u4_t>(rec + i * tq::kLanePart + lane * 16);
        r.d = gload<u4_t>(rec + tq::parts(kType).scale + (lane & 15) * 16);
    }
    __device__ __forceinline__ static b8_t codes(const Regs& r, const Entry*, int kk) {
        const u4_t& w = r.c[kk >> 1];
        return rdna4::d_i8_fragment(rdna4::Bytes8{w[2 * (kk & 1)], w[2 * (kk & 1) + 1]});
    }
    __device__ __forceinline__ static float scale(const Regs& r, int kk) {
        const int b = kk >> 1;
        return __half2float(__ushort_as_half((uint16_t)(r.d[b >> 1] >> (16 * (b & 1)))));
    }
};

template <> struct Codec<NcQuantType::BF16> {   // the values themselves
    static constexpr NcQuantType kType = NcQuantType::BF16;
    static constexpr int kEntries = 0, kStride = 2;
    static constexpr bool kMin = false;
    using Entry = uint32_t;
    __device__ static Entry entry(int) { return 0u; }
    struct Regs { gbyte p; };   // read step by step: a lane's part of a record is 256 bytes
    __device__ __forceinline__ static void load(gbyte rec, int lane, Regs& r) { r.p = rec + lane * 16; }
    __device__ __forceinline__ static b8_t codes(const Regs& r, const Entry*, int kk) { return gload<b8_t>(r.p + kk * tq::kLanePart); }
    __device__ __forceinline__ static float scale(const Regs&, int) { return 1.0f; }
};

// The table in shared memory, filled by a block's 256 threads; the caller synchronizes.
template <class C> __device__ __forceinline__ void fill_lut(typename C::Entry* lut) {
    for (int i = threadIdx.x; i < C::kEntries; i += 256) lut[i] = C::entry(i);
}
constexpr int lut_size(int n) { return n > 0 ? n : 1; }

// Token rows of a WMMA's first operand: lane l reads row l & 15, columns 8 (l >> 4) .. + 7 of a step.
//   tiled: [16-token tile][step][16 tokens x 16 columns]     plain: every token's row on its own (at most 16 tokens)
struct ActTiled {
    const b8_t* p; int tile;   // tile: b8_t per token tile
    __device__ __forceinline__ b8_t at(int st, int step) const { return p[(int64_t)st * tile + (int64_t)step * 32]; }
};
struct ActPlain {
    const b8_t* p;
    __device__ __forceinline__ b8_t at(int, int step) const { return p[(int64_t)step * 2]; }
};
constexpr b8_t kOnes = b8_t{0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80, 0x3F80};

template <int NT> __device__ __forceinline__ void hold(float (&v)[NT]) {
    #pragma unroll
    for (int i = 0; i < NT; ++i) asm volatile("" : "+v"(v[i]));
}
template <class T> __device__ __forceinline__ void hold(T*& p) { asm volatile("" : "+v"(p)); }

// acc[st][nw][i] += row (l & 15) of weight tile nw times token 16 st + 8 (l >> 4) + i, over nrec records of 256 columns; i < NT.
// PIPE (prompt kernels): the loads run one scale block ahead of the products and no further.  Left alone, clang issues a record's loads and products
// first and keeps every result: 256 registers and spills.  The empty asm statements tie the order, the values cannot change.
template <class C, int NS, int NW, int NT, bool PIPE, class ACT>
__device__ __forceinline__ void tile_loop(ACT act, gbyte* rec, int nrec, const typename C::Entry* lut, int lane, float (&acc)[NS][NW][NT]) {
    constexpr int SS = C::kStride;
    constexpr uint32_t rec_b = nc_tq_record_bytes(C::kType);
    b8_t next[NS][SS];
    auto load_act = [&](b8_t (&a)[NS][SS], int step) {
        #pragma unroll
        for (int j = 0; j < SS; ++j)
            #pragma unroll
            for (int st = 0; st < NS; ++st) a[st][j] = act.at(st, step + j);
    };
    typename C::Regs r[NW];
    auto load_rec = [&](typename C::Regs (&q)[NW]) {
        #pragma unroll
        for (int nw = 0; nw < NW; ++nw) { C::load(rec[nw], lane, q[nw]); rec[nw] += rec_b; }
    };
    if constexpr (PIPE) { load_rec(r); load_act(next, 0); }
    for (int s = 0; s < nrec; ++s) {
        if constexpr (!PIPE) load_rec(r);
        #pragma unroll
        for (int kk = 0; kk < kTqSteps; kk += SS) {
            const int step = s * kTqSteps + kk;
            b8_t a[NS][SS], w[NW][SS];
            float sc[NW], mn[NW];
            #pragma unroll
            for (int nw = 0; nw < NW; ++nw) {
                #pragma unroll
                for (int j = 0; j < SS; ++j) w[nw][j] = C::codes(r[nw], lut, kk + j);
                sc[nw] = C::scale(r[nw], kk);
                if constexpr (C::kMin) mn[nw] = C::min_(r[nw], kk);
            }
            if constexpr (PIPE) {
                #pragma unroll
                for (int st = 0; st < NS; ++st)
                    #pragma unroll
                    for (int j = 0; j < SS; ++j) a[st][j] = next[st][j];
                if (kk + SS == kTqSteps && s + 1 < nrec) load_rec(r);
                if (kk + SS < kTqSteps || s + 1 < nrec) load_act(next, step + SS);
            } else {
                load_act(a, step);
            }
            #pragma unroll
            for (int st = 0; st < NS; ++st) {
                f8_t xs;
                if constexpr (C::kMin) {   // the block's sum of the token's values
                    xs = rdna4::kZero8;
                    #pragma unroll
                    for (int j = 0; j < SS; ++j) xs = rdna4::d_wmma(a[st][j], kOnes, xs);
                }
                #pragma unroll
                for (int nw = 0; nw < NW; ++nw) {
                    f8_t part = rdna4::kZero8;
                    #pragma unroll
                    for (int j = 0; j < SS; ++j) part = rdna4::d_wmma(a[st][j], w[nw][j], part);
                    #pragma unroll
                    for (int i = 0; i < NT; ++i) {
                        if constexpr (C::kMin) acc[st][nw][i] = fmaf(-mn[nw], xs[i], acc[st][nw][i]);
                        acc[st][nw][i] = fmaf(sc[nw], part[i], acc[st][nw][i]);
                    }
                    if constexpr (PIPE) hold(acc[st][nw]);
                }
            }
            if constexpr (PIPE) hold(act.p);
        }
    }
}
template <int NS, int NW, int NT> __device__ __forceinline__ void zero(float (&acc)[NS][NW][NT]) {
    #pragma unroll
    for (int st = 0; st < NS; ++st)
        #pragma unroll
        for (int nw = 0; nw < NW; ++nw)
            #pragma unroll
            for (int i = 0; i < NT; ++i) acc[st][nw][i] = 0.0f;
}
#endif   // __GFX12__

// Where a kernel finds its experts: a prompt pass's or window's groups, or the packet of a one-token forward.
struct Task { const uint8_t *w1, *w2, *s1, *s2; int first, count; };   // s1, s2: MXFP4 scales of a group
struct GroupTasks {
    const GpuExpertGroup* g;
    __device__ __forceinline__ Task at(int i) const { const GpuExpertGroup q = g[i]; return {q.w1_packed, q.w2_packed, q.w1_scale, q.w2_scale, q.tok_offset, q.count}; }
};
struct PacketTasks {
    const uint8_t* const* w1; const uint8_t* const* w2;
    __device__ __forceinline__ Task at(int i) const { return {w1[i], w2[i], nullptr, nullptr, i, 1}; }
};

// ---- Prompt passes: groups of up to 64 tokens, 256 weight rows per block, 2 weight tiles per wave.  Buffers as k_mxfp4_moe_tiled's. ----
template <NcQuantType QT, bool W2>
__global__ void __launch_bounds__(256) k_tile_experts(const void* __restrict__ act_in, const GpuExpertGroup* __restrict__ groups,
                                                      const int32_t* __restrict__ group_tok_ids, const float* __restrict__ group_weights,
                                                      void* __restrict__ out, int task0, int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if defined(__GFX12__)
    using C = Codec<QT>;
    constexpr int NW = 2;
    __shared__ __align__(16) typename C::Entry lut[lut_size(C::kEntries)];
    fill_lut<C>(lut);
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;                                    // <= 64
    __syncthreads();
    if (cnt <= 0) return;
    const int Kd = W2 ? inter_dim : latent_dim, nrec = Kd / kTqCols;
    const int lane = threadIdx.x & 31, l16 = lane & 15, half = lane >> 4;
    const int tile = (blockIdx.x * 8 + (threadIdx.x >> 5)) * NW, row = tile * 16 + l16;   // weight row = output column
    const int nsub = (cnt + 15) >> 4;
    const ActTiled act{static_cast<const b8_t*>(act_in) + (int64_t)(grp.tok_offset - task0) * (Kd >> 3) + l16 * 2 + half, 2 * Kd};
    const size_t tile_b = nc_tq_record_bytes(QT) * (size_t)nrec;
    gbyte rec[NW];
    #pragma unroll
    for (int nw = 0; nw < NW; ++nw) rec[nw] = (gbyte)(W2 ? grp.w2_packed : grp.w1_packed) + (size_t)(tile + nw) * tile_b;
    float acc[4][NW][8];
    zero(acc);
    switch (nsub) {
        case 1:  tile_loop<C, 1, NW, 8, true>(act, rec, nrec, lut, lane, reinterpret_cast<float(&)[1][NW][8]>(acc)); break;
        case 2:  tile_loop<C, 2, NW, 8, true>(act, rec, nrec, lut, lane, reinterpret_cast<float(&)[2][NW][8]>(acc)); break;
        case 3:  tile_loop<C, 3, NW, 8, true>(act, rec, nrec, lut, lane, reinterpret_cast<float(&)[3][NW][8]>(acc)); break;
        default: tile_loop<C, 4, NW, 8, true>(act, rec, nrec, lut, lane, acc); break;
    }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st >= nsub) break;
        #pragma unroll
        for (int nw = 0; nw < NW; ++nw) {
            if constexpr (!W2) {
                // the lane holds one column of 8 tokens; W2 reads tiles of [16 tokens x 16 columns]
                f8_t v;
                #pragma unroll
                for (int i = 0; i < 8; ++i) v[i] = acc[st][nw][i];
                const u4_t o = d_act_tile(v, clamp_scale, inv_clamp);
                uint16_t* q = static_cast<uint16_t*>(out) + (int64_t)((grp.tok_offset - task0) + st * 16) * inter_dim + (int64_t)(tile + nw) * 256 + half * 128 + l16;
                #pragma unroll
                for (int i = 0; i < 8; ++i) q[i * 16] = (uint16_t)(o[i >> 1] >> (16 * (i & 1)));
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int r = st * 16 + 8 * half + i;
                    if (r >= cnt) break;
                    d_accum_fixed(static_cast<long long*>(out) + (int64_t)group_tok_ids[grp.tok_offset + r] * latent_dim + row + nw * 16,
                                  group_weights[grp.tok_offset + r] * acc[st][nw][i]);
                }
            }
        }
    }
#endif
}

// ---- Decode windows: at most 8 tokens per expert, plain rows.  A wave takes one weight tile, or for W2 a segment of its columns: the sums of
// the segments meet in the fixed-point accumulator, as those of the experts do, so the result does not depend on who runs where. ----
template <NcQuantType QT, bool W2, int NT, class TASKS>
__global__ void __launch_bounds__(256) k_tile_experts_window(const __nv_bfloat16* __restrict__ act_in, TASKS tasks, const int32_t* __restrict__ tok_ids,
                                                             const float* __restrict__ weights, void* __restrict__ out, int nseg, int inter_dim, int latent_dim,
                                                             float clamp_scale, float inv_clamp) {
#if defined(__GFX12__)
    using C = Codec<QT>;
    __shared__ __align__(16) typename C::Entry lut[lut_size(C::kEntries)];
    fill_lut<C>(lut);
    const Task t = tasks.at(blockIdx.y);
    __syncthreads();
    const int Kd = W2 ? inter_dim : latent_dim, nrec = Kd / kTqCols / nseg;
    const int lane = threadIdx.x & 31, l16 = lane & 15, half = lane >> 4;
    const int wave = blockIdx.x * 8 + (threadIdx.x >> 5), tile = wave / nseg, seg = wave % nseg, row = tile * 16 + l16;
    const int r = l16 < t.count ? l16 : 0;                        // the products of the lanes past the count are never read
    const int64_t arow = W2 ? t.first + r : tok_ids[t.first + r];
    const ActPlain act{reinterpret_cast<const b8_t*>(act_in + arow * Kd + seg * nrec * kTqCols) + half};
    gbyte rec[1] = {(gbyte)(W2 ? t.w2 : t.w1) + ((size_t)tile * nseg + seg) * nrec * nc_tq_record_bytes(QT)};
    float acc[1][1][NT];
    zero(acc);
    tile_loop<C, 1, 1, NT, false>(act, rec, nrec, lut, lane, acc);
    if (half != 0) return;                                        // tokens 8 .. 15: none
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (i >= t.count) break;
        if constexpr (!W2) static_cast<uint16_t*>(out)[(int64_t)(t.first + i) * inter_dim + row] =
            (uint16_t)(__float_as_uint(d_act_square(clamp_scale * tanhf(fmaxf(acc[0][0][i], 0.0f) * inv_clamp))) >> 16);
        else d_accum_fixed(static_cast<long long*>(out) + (int64_t)tok_ids[t.first + i] * latent_dim + row, weights[t.first + i] * acc[0][0][i]);
    }
#endif
}

// ---- The same for MXFP4 experts (rows as the checkpoint has them: 4-bit E2M1 codes, one power-of-two scale per 32).  E2M1 x 2^k is exact in
// BF16, so the products go straight into the fp32 sum.  A wave reads 64 bytes of each of its 16 rows at once. ----
template <bool W2, int NT, class TASKS>
__global__ void __launch_bounds__(32) k_mxfp4_experts_window(const __nv_bfloat16* __restrict__ act_in, TASKS tasks, const uint8_t* const* __restrict__ s1,
                                                             const uint8_t* const* __restrict__ s2, const int32_t* __restrict__ tok_ids,
                                                             const float* __restrict__ weights, void* __restrict__ out, int nseg, int inter_dim, int latent_dim,
                                                             float clamp_scale, float inv_clamp) {
#if defined(__GFX12__)
    const Task t = tasks.at(blockIdx.y);
    const int Kd = W2 ? inter_dim : latent_dim, cols = Kd / nseg;  // cols: a multiple of 128
    const int lane = threadIdx.x, l16 = lane & 15, half = lane >> 4;
    const int tile = blockIdx.x / nseg, seg = blockIdx.x % nseg, row = tile * 16 + l16;
    const int r = l16 < t.count ? l16 : 0;
    const int64_t arow = W2 ? t.first + r : tok_ids[t.first + r];
    gp<b8_t> act = (gp<b8_t>)(act_in + arow * Kd + seg * cols) + half;
    const uint8_t* wb = W2 ? t.w2 : t.w1;
    const uint8_t* sb = W2 ? (s2 ? s2[blockIdx.y] : t.s2) : (s1 ? s1[blockIdx.y] : t.s1);
    gword_t* wp = (gword_t*)(wb + (int64_t)row * (Kd >> 1) + seg * (cols >> 1)) + half;
    gword_t* sp = (gword_t*)(sb + (int64_t)row * (Kd >> 5) + seg * (cols >> 5));
    f8_t acc = rdna4::kZero8;
    for (int k = 0; k < cols / 128; ++k) {
        uint32_t w[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = wp[(k * 8 + j) * 2];
        const uint32_t sc = sp[k];                                // the scales of these 4 blocks
        Lut e;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (!(j & 1)) e = d_e2m1_bf16_lut((sc >> (4 * j)) & 0xFFu);
            acc = rdna4::d_wmma(act[(k * 8 + j) * 2], d_e2m1_fragment(w[j], e), acc);
        }
    }
    if (half != 0) return;
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        if (i >= t.count) break;
        if constexpr (!W2) static_cast<uint16_t*>(out)[(int64_t)(t.first + i) * inter_dim + row] =
            (uint16_t)(__float_as_uint(d_act_square(clamp_scale * tanhf(fmaxf(acc[i], 0.0f) * inv_clamp))) >> 16);
        else d_accum_fixed(static_cast<long long*>(out) + (int64_t)tok_ids[t.first + i] * latent_dim + row, weights[t.first + i] * acc[i]);
    }
#endif
}

// ---- Dense matrix-vector products for up to 8 tokens: C [NT, N] = A [NT, K] W^T, several matrices of one type in one launch. ----
// Kernels of one stream run one after the other, and each loses ~2 us while it fills and drains the card; a linear-attention layer has six input
// projections.  (One kernel for all types was slower: clang gives the switch 250 registers.)  nseg waves share a row tile's columns.
struct GemvJob {
    const __nv_bfloat16* A;
    const uint8_t* W;
    void* C;
    int N, K, nseg, first;   // first: the job's first block
    bool f32;                // C is float, else BF16
};
constexpr int kMaxGemvJobs = 8;
struct GemvJobs { GemvJob j[kMaxGemvJobs]; int n; };

template <NcQuantType QT, int NT>
__global__ void __launch_bounds__(256) k_tile_gemv(GemvJobs jobs) {
#if defined(__GFX12__)
    using C = Codec<QT>;
    __shared__ __align__(16) typename C::Entry lut[lut_size(C::kEntries)];
    __shared__ float part[8][16][NT];
    fill_lut<C>(lut);
    __syncthreads();
    int ji = 0;
    while (ji + 1 < jobs.n && (int)blockIdx.x >= jobs.j[ji + 1].first) ++ji;
    const GemvJob q = jobs.j[ji];
    const int nrec = q.K / kTqCols / q.nseg;
    const int lane = threadIdx.x & 31, l16 = lane & 15, half = lane >> 4;
    const int w8 = threadIdx.x >> 5, wave = ((int)blockIdx.x - q.first) * 8 + w8, tile = wave / q.nseg, seg = wave % q.nseg, row = tile * 16 + l16;
    const bool live = tile * 16 < q.N;                            // whole waves: the rows up to a multiple of 16 exist, as zeros
    if (live) {
        const ActPlain act{reinterpret_cast<const b8_t*>(q.A + (int64_t)(l16 < NT ? l16 : 0) * q.K + seg * nrec * kTqCols) + half};
        gbyte rec[1] = {(gbyte)q.W + ((size_t)tile * q.nseg + seg) * nrec * nc_tq_record_bytes(QT)};
        float acc[1][1][NT];
        zero(acc);
        tile_loop<C, 1, 1, NT, false>(act, rec, nrec, lut, lane, acc);
        if (half == 0) {
            #pragma unroll
            for (int i = 0; i < NT; ++i) part[w8][l16][i] = acc[0][0][i];
        }
    }
    __syncthreads();
    if (!live || half != 0 || seg != 0 || row >= q.N) return;
    #pragma unroll
    for (int i = 0; i < NT; ++i) {
        float v = part[w8][l16][i];
        for (int s = 1; s < q.nseg; ++s) v += part[w8 + s][l16][i];
        if (q.f32) static_cast<float*>(q.C)[(int64_t)i * q.N + row] = v;
        else static_cast<__nv_bfloat16*>(q.C)[(int64_t)i * q.N + row] = nc_f32_to_bf16_dev(v);
    }
#endif
}

// ---- [N, K] BF16 rows for prompt GEMMs: code x scale rounded once ----
template <NcQuantType QT>
__global__ void __launch_bounds__(256) k_tile_unpack(const uint8_t* __restrict__ W, __nv_bfloat16* __restrict__ out, int N, int K) {
#if defined(__GFX12__)
    using C = Codec<QT>;
    __shared__ __align__(16) typename C::Entry lut[lut_size(C::kEntries)];
    fill_lut<C>(lut);
    __syncthreads();
    const int lane = threadIdx.x & 31, l16 = lane & 15, half = lane >> 4, nrec = K / kTqCols;
    const int tile = blockIdx.x * 8 + (threadIdx.x >> 5), row = tile * 16 + l16;
    if (row >= N) return;
    gbyte rec = (gbyte)W + (size_t)tile * nrec * nc_tq_record_bytes(QT);
    b8_t* o = reinterpret_cast<b8_t*>(out + (int64_t)row * K) + half;
    for (int s = 0; s < nrec; ++s, rec += nc_tq_record_bytes(QT)) {
        typename C::Regs r;
        C::load(rec, lane, r);
        #pragma unroll
        for (int kk = 0; kk < kTqSteps; ++kk) {
            const b8_t c = C::codes(r, lut, kk);
            const float sc = C::scale(r, kk);
            float mn = 0.0f;
            if constexpr (C::kMin) mn = C::min_(r, kk);
            const u4_t q = __builtin_bit_cast(u4_t, c);
            u4_t v;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float a = __uint_as_float(q[j] << 16) * sc, b = __uint_as_float(q[j] & 0xFFFF0000u) * sc;
                if constexpr (C::kMin) { a -= mn; b -= mn; }
                v[j] = nc_f32x2_to_bf162_bits(a, b);
            }
            o[((int64_t)s * kTqSteps + kk) * 2] = __builtin_bit_cast(b8_t, v);
        }
    }
#endif
}

// fn(std::integral_constant<NcQuantType, qt>) for a type with kernels here
template <class F> bool with_type(NcQuantType qt, F&& fn) {
    switch (qt) {
#define NC_TQ_CASE(T) case NcQuantType::T: fn(std::integral_constant<NcQuantType, NcQuantType::T>{}); return true;
        NC_TQ_CASE(IQ2_XXS) NC_TQ_CASE(IQ2_S) NC_TQ_CASE(IQ3_XXS) NC_TQ_CASE(IQ3_S) NC_TQ_CASE(IQ4_XS) NC_TQ_CASE(Q4_K) NC_TQ_CASE(Q8_0) NC_TQ_CASE(BF16)
#undef NC_TQ_CASE
        default: std::fprintf(stderr, "[nc] ERROR: no tiled kernel for %s\n", nc_qtype_name(qt)); return false;
    }
}
template <class F> void with_tokens(int n, F&& fn) {   // the smallest compiled token count that holds n <= 8
    if (n <= 1) fn(std::integral_constant<int, 1>{});
    else if (n <= 2) fn(std::integral_constant<int, 2>{});
    else if (n <= 4) fn(std::integral_constant<int, 4>{});
    else fn(std::integral_constant<int, 8>{});
}

template <class TASKS>
void run_mx_window(const __nv_bfloat16* latent_in, TASKS tasks, const uint8_t* const* s1, const uint8_t* const* s2, int n, int max_tokens, const int32_t* tok_ids,
                   const float* weights, __nv_bfloat16* inter_scratch, long long* accum, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    const float inv = 1.0f / clamp_scale;
    const int seg2 = inter_dim % 1024 == 0 ? std::min(8, inter_dim / 1024) : 1;
    with_tokens(max_tokens, [&](auto nt) {
        constexpr int NT = decltype(nt)::value;
        k_mxfp4_experts_window<false, NT, TASKS><<<dim3(inter_dim / 16, n), 32, 0, stream>>>(
            latent_in, tasks, s1, s2, tok_ids, weights, inter_scratch, 1, inter_dim, latent_dim, clamp_scale, inv);
        k_mxfp4_experts_window<true, NT, TASKS><<<dim3(latent_dim / 16 * seg2, n), 32, 0, stream>>>(
            inter_scratch, tasks, s1, s2, tok_ids, weights, accum, seg2, inter_dim, latent_dim, clamp_scale, inv);
    });
}

template <class TASKS>
void run_window(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, TASKS tasks, int n, int max_tokens, const int32_t* tok_ids, const float* weights,
                __nv_bfloat16* inter_scratch, long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    const float inv = 1.0f / clamp_scale;
    const int seg2 = std::max(1, std::min(8, inter_dim / kTqCols / 4));   // 4 records per wave
    with_tokens(max_tokens, [&](auto nt) {
        constexpr int NT = decltype(nt)::value;
        with_type(q1, [&](auto t) {
            k_tile_experts_window<decltype(t)::value, false, NT, TASKS><<<dim3(inter_dim / 128, n), 256, 0, stream>>>(
                latent_in, tasks, tok_ids, weights, inter_scratch, 1, inter_dim, latent_dim, clamp_scale, inv);
        });
        with_type(q2, [&](auto t) {
            k_tile_experts_window<decltype(t)::value, true, NT, TASKS><<<dim3(latent_dim / 16 * seg2 / 8, n), 256, 0, stream>>>(
                inter_scratch, tasks, tok_ids, weights, accum_fixed, seg2, inter_dim, latent_dim, clamp_scale, inv);
        });
    });
}
}  // namespace

bool nc_tq_supported() {
    static const bool off = [] { const char* e = std::getenv("NC_IQ_KERNEL"); return e && std::strcmp(e, "int8") == 0; }();
    return !off && nc_grouped_mxfp4_tc_supported(0);
}

int nc_tq_experts_tiled(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, const GpuExpertGroup* h_groups,
                        int n_groups, const int32_t* d_group_tok_ids, const float* d_group_weights, __nv_bfloat16* latent_tiled,
                        __nv_bfloat16* inter_scratch, int scratch_tasks, long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale,
                        cudaStream_t stream) {
    const float inv = 1.0f / clamp_scale;
    int passes = 0;
    for (int a = 0; a < n_groups; ++passes) {
        const int task0 = h_groups[a].tok_offset, b = nc_moe_pass_end(h_groups, a, n_groups, scratch_tasks), n = b - a;
        const GpuExpertGroup* g = d_groups + a;
        nc_moe_gather_tiled(latent_in, g, n, d_group_tok_ids, latent_tiled, task0, latent_dim, stream);
        with_type(q1, [&](auto t) {
            k_tile_experts<decltype(t)::value, false><<<dim3(inter_dim / 256, n), 256, 0, stream>>>(
                latent_tiled, g, d_group_tok_ids, d_group_weights, inter_scratch, task0, inter_dim, latent_dim, clamp_scale, inv);
        });
        with_type(q2, [&](auto t) {
            k_tile_experts<decltype(t)::value, true><<<dim3(latent_dim / 256, n), 256, 0, stream>>>(
                inter_scratch, g, d_group_tok_ids, d_group_weights, accum_fixed, task0, inter_dim, latent_dim, clamp_scale, inv);
        });
        a = b;
    }
    return passes;
}

void nc_mx_experts_groups(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups, int max_count, const int32_t* d_group_tok_ids,
                          const float* d_group_weights, __nv_bfloat16* inter_scratch, long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale,
                          cudaStream_t stream) {
    if (n_groups > 0) run_mx_window(latent_in, GroupTasks{d_groups}, nullptr, nullptr, n_groups, max_count, d_group_tok_ids, d_group_weights, inter_scratch,
                                    accum_fixed, latent_dim, inter_dim, clamp_scale, stream);
}
void nc_mx_experts_packet(const __nv_bfloat16* latent_in, const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint8_t* const* d_w2_ptrs,
                          const uint8_t* const* d_s2_ptrs, const int32_t* d_tok_idx, const float* d_weights, int n_tasks, __nv_bfloat16* inter_scratch,
                          long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_tasks > 0) run_mx_window(latent_in, PacketTasks{d_w1_ptrs, d_w2_ptrs}, d_s1_ptrs, d_s2_ptrs, n_tasks, 1, d_tok_idx, d_weights, inter_scratch,
                                   accum_fixed, latent_dim, inter_dim, clamp_scale, stream);
}
void nc_tq_experts_groups(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups, int max_count,
                          const int32_t* d_group_tok_ids, const float* d_group_weights, __nv_bfloat16* inter_scratch, long long* accum_fixed,
                          int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups > 0) run_window(q1, q2, latent_in, GroupTasks{d_groups}, n_groups, max_count, d_group_tok_ids, d_group_weights, inter_scratch, accum_fixed,
                                 latent_dim, inter_dim, clamp_scale, stream);
}
void nc_tq_experts_packet(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
                          const int32_t* d_tok_idx, const float* d_weights, int n_tasks, __nv_bfloat16* inter_scratch, long long* accum_fixed,
                          int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_tasks > 0) run_window(q1, q2, latent_in, PacketTasks{d_w1_ptrs, d_w2_ptrs}, n_tasks, 1, d_tok_idx, d_weights, inter_scratch, accum_fixed,
                                latent_dim, inter_dim, clamp_scale, stream);
}

static void tq_gemv_launch(NcQuantType type, const GemvJobs& jobs, int blocks, int M, cudaStream_t stream) {
    with_type(type, [&](auto t) {
        auto run = [&](auto nt, int m) {   // tokens m .. m + NT - 1
            GemvJobs at = jobs;
            for (int i = 0; i < at.n; ++i) {
                GemvJob& j = at.j[i];
                j.A += (int64_t)m * j.K;
                j.C = static_cast<char*>(j.C) + (int64_t)m * j.N * (j.f32 ? 4 : 2);
            }
            k_tile_gemv<decltype(t)::value, decltype(nt)::value><<<blocks, 256, 0, stream>>>(at);
        };
        int m = 0;   // the outputs have room for M rows only: exact token counts
        for (; M - m >= 8; m += 8) run(std::integral_constant<int, 8>{}, m);
        if (M - m >= 4) { run(std::integral_constant<int, 4>{}, m); m += 4; }
        if (M - m == 3) { run(std::integral_constant<int, 3>{}, m); m += 3; }
        if (M - m == 2) { run(std::integral_constant<int, 2>{}, m); m += 2; }
        if (M - m == 1) run(std::integral_constant<int, 1>{}, m);
    });
}
void nc_tq_gemv(const NcTqGemv* q, int n, int M, cudaStream_t stream) {
    uint64_t done = 0;   // n <= 64
    for (int a = 0; a < n; ++a) {
        if (done >> a & 1) continue;
        const NcQuantType type = q[a].W->tile_type;
        GemvJobs jobs{};
        int blocks = 0;
        for (int i = a; i < n && jobs.n < kMaxGemvJobs; ++i) {
            const NcLinearWeight& W = *q[i].W;
            if ((done >> i & 1) || W.tile_type != type) continue;
            done |= uint64_t(1) << i;
            const int nrec = W.K / kTqCols;
            int nseg = 1;
            while (nseg < 8 && nrec % (2 * nseg) == 0 && nrec / nseg > 4) nseg *= 2;   // 3 or 4 records per wave where the width allows it
            jobs.j[jobs.n++] = GemvJob{q[i].A, W.raw, q[i].C, W.N, W.K, nseg, blocks, q[i].f32};
            blocks += ((W.N + kTqRows - 1) / kTqRows * nseg + 7) / 8;
        }
        tq_gemv_launch(type, jobs, blocks, M, stream);
    }
}

void nc_tq_unpack_bf16(const NcLinearWeight& W, __nv_bfloat16* dst, cudaStream_t stream) {
    with_type(W.tile_type, [&](auto t) { k_tile_unpack<decltype(t)::value><<<((W.N + kTqRows - 1) / kTqRows + 7) / 8, 256, 0, stream>>>(W.raw, dst, W.N, W.K); });
}
#else   // CUDA: these layers keep the K-quant kernels
bool nc_tq_supported() { return false; }
int nc_tq_experts_tiled(NcQuantType, NcQuantType, const __nv_bfloat16*, const GpuExpertGroup*, const GpuExpertGroup*, int, const int32_t*, const float*,
                        __nv_bfloat16*, __nv_bfloat16*, int, long long*, int, int, float, cudaStream_t) { return 0; }
void nc_tq_experts_groups(NcQuantType, NcQuantType, const __nv_bfloat16*, const GpuExpertGroup*, int, int, const int32_t*, const float*, __nv_bfloat16*,
                          long long*, int, int, float, cudaStream_t) {}
void nc_tq_experts_packet(NcQuantType, NcQuantType, const __nv_bfloat16*, const uint8_t* const*, const uint8_t* const*, const int32_t*, const float*, int,
                          __nv_bfloat16*, long long*, int, int, float, cudaStream_t) {}
void nc_tq_gemv(const NcTqGemv*, int, int, cudaStream_t) {}
void nc_mx_experts_groups(const __nv_bfloat16*, const GpuExpertGroup*, int, int, const int32_t*, const float*, __nv_bfloat16*, long long*, int, int, float, cudaStream_t) {}
void nc_mx_experts_packet(const __nv_bfloat16*, const uint8_t* const*, const uint8_t* const*, const uint8_t* const*, const uint8_t* const*, const int32_t*,
                          const float*, int, __nv_bfloat16*, long long*, int, int, float, cudaStream_t) {}
void nc_tq_unpack_bf16(const NcLinearWeight&, __nv_bfloat16*, cudaStream_t) {}
#endif

}  // namespace strata::nemochonk
