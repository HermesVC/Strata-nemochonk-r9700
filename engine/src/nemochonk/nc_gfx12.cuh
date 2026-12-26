// engine/src/nemochonk/nc_gfx12.cuh - device helpers shared by the kernel files: BF16 conversions, RDNA4 (gfx12) matrix-core building blocks,
// the prompt experts' activation and their reproducible sum.
#pragma once

#include "nc_kernels.cuh"

#include <cstring>

namespace strata::nemochonk {

// ---- Cross-SM (sm_75..sm_120) bit-exact BF16 device helpers ----
__device__ __forceinline__ float nc_bf16_to_f32_dev(__nv_bfloat16 x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __bfloat162float(x);
#else
    uint16_t raw;
    memcpy(&raw, &x, 2);
    return __uint_as_float(static_cast<uint32_t>(raw) << 16);
#endif
}

__device__ __forceinline__ __nv_bfloat16 nc_f32_to_bf16_dev(float x) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    return __float2bfloat16(x);
#else
    uint32_t i = __float_as_uint(x);
    uint16_t raw = ((i & 0x7FFFFFFFu) > 0x7F800000u)
        ? static_cast<uint16_t>((i >> 16) | 64u)
        : static_cast<uint16_t>((i + ((i >> 16) & 1u) + 0x7FFFu) >> 16);
    __nv_bfloat16 out;
    memcpy(&out, &raw, 2);
    return out;
#endif
}

__device__ __forceinline__ float2 nc_bf162_to_f32x2_dev(uint32_t pair_bits) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __nv_bfloat162 b2;
    memcpy(&b2, &pair_bits, 4);
    return __bfloat1622float2(b2);
#else
    float2 r;
    r.x = __uint_as_float((pair_bits & 0xFFFFu) << 16);
    r.y = __uint_as_float(pair_bits & 0xFFFF0000u);
    return r;
#endif
}

__device__ __forceinline__ uint32_t nc_f32x2_to_bf162_bits(float a, float b) {
    __nv_bfloat16 ba = nc_f32_to_bf16_dev(a);
    __nv_bfloat16 bb = nc_f32_to_bf16_dev(b);
    uint16_t ra, rb;
    memcpy(&ra, &ba, 2);
    memcpy(&rb, &bb, 2);
    return static_cast<uint32_t>(ra) | (static_cast<uint32_t>(rb) << 16);
}

#if defined(__GFX12__)
// RDNA4 WMMA building blocks.  A BF16 fragment (b8_t per lane) is 16 x 16: lane l holds row l & 15, the 8 columns from 8 (l >> 4) on.
namespace rdna4 {
using b8_t = short __attribute__((ext_vector_type(8)));
using f8_t = float __attribute__((ext_vector_type(8)));
using u4_t = unsigned int __attribute__((ext_vector_type(4)));
constexpr f8_t kZero8 = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

// c + A B^T for the fragments of A and B: lane l gets rows 8 (l >> 4) .. + 7 of column l & 15.
__device__ __forceinline__ f8_t d_wmma(const b8_t& a, const b8_t& b, const f8_t& c) { return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c); }
// The high halves of 8 floats = their BF16 bits, truncated (exact for an int8, which needs 8 bits of mantissa).
__device__ __forceinline__ b8_t d_high_halves(const float* f) {
    auto two = [](float a, float b) { return __builtin_amdgcn_perm(__float_as_uint(b), __float_as_uint(a), 0x07060302u); };
    return __builtin_bit_cast(b8_t, (u4_t{two(f[0], f[1]), two(f[2], f[3]), two(f[4], f[5]), two(f[6], f[7])}));
}
struct __attribute__((packed, aligned(2))) Bytes8 { uint32_t x, y; };   // 8 bytes at a 2-byte boundary
__device__ __forceinline__ b8_t d_i8_fragment(const Bytes8& w) {
    float f[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[i]     = (float)((int32_t)(w.x << (24 - 8 * i)) >> 24);
        f[i + 4] = (float)((int32_t)(w.y << (24 - 8 * i)) >> 24);
    }
    return d_high_halves(f);
}
__device__ __forceinline__ float d_q8_scale(const uint8_t* p) { return __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(p))); }
// x = r[0] + r[1] + r[2] exactly: each part takes 8 of the 24 bits of the mantissa.
__device__ __forceinline__ void d_split3(const f8_t& x, b8_t r[3]) {
    float a[8], b[8], c[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = __uint_as_float(__float_as_uint(x[i]) & 0xFFFF0000u);
        const float d = x[i] - a[i];
        b[i] = __uint_as_float(__float_as_uint(d) & 0xFFFF0000u);
        c[i] = d - b[i];
    }
    r[0] = d_high_halves(a); r[1] = d_high_halves(b); r[2] = d_high_halves(c);
}
}  // namespace rdna4
#endif

#if defined(STRATA_USE_HIP) && defined(__GFX12__)
namespace moe_tiled {
using rdna4::b8_t;
using rdna4::f8_t;
using rdna4::u4_t;
using gword_t = const __attribute__((address_space(1))) uint32_t;   // global memory: a plain pointer read from GpuExpertGroup would load as flat

__device__ __forceinline__ uint32_t perm(uint32_t hi, uint32_t lo, uint32_t sel) { return __builtin_amdgcn_perm(hi, lo, sel); }

// The BF16 low / high bytes of the 8 E2M1 magnitudes {0, .5, 1, 1.5, 2, 3, 4, 6} times 2^(e - 127), as two 8-byte tables.
// 1 < e <= 127 (nc_moe_scales_ok checks the checkpoint's scales): every exponent stays in range and no subtraction borrows.
struct Lut { uint32_t lo0, lo1, hi0, hi1; };
__device__ __forceinline__ Lut d_e2m1_bf16_lut(uint32_t e) {
    const uint32_t s = (127u - e) << 7, ss = s | (s << 16);
    const uint32_t p01 = 0x3F000000u - (s << 16), p23 = 0x3FC03F80u - ss, p45 = 0x40404000u - ss, p67 = 0x40C04080u - ss;
    Lut t;
    t.lo0 = perm(p23, p01, 0x06040200u); t.hi0 = perm(p23, p01, 0x07050301u);
    t.lo1 = perm(p67, p45, 0x06040200u); t.hi1 = perm(p67, p45, 0x07050301u);
    return t;
}
// 8 MXFP4 nibbles (low nibble first) -> 8 BF16, one lane's part of a WMMA fragment
__device__ __forceinline__ b8_t d_e2m1_fragment(uint32_t w, const Lut& t) {
    const uint32_t sa = w & 0x07070707u, sb = (w >> 4) & 0x07070707u;
    const uint32_t la = perm(t.lo1, t.lo0, sa), lb = perm(t.lo1, t.lo0, sb);
    const uint32_t ha = perm(t.hi1, t.hi0, sa) | ((w & 0x08080808u) << 4), hb = perm(t.hi1, t.hi0, sb) | (w & 0x80808080u);
    const uint32_t e0 = perm(ha, la, 0x05010400u), o0 = perm(hb, lb, 0x05010400u);
    const uint32_t e1 = perm(ha, la, 0x07030602u), o1 = perm(hb, lb, 0x07030602u);
    const u4_t r = {perm(o0, e0, 0x05040100u), perm(o0, e0, 0x07060302u), perm(o1, e1, 0x05040100u), perm(o1, e1, 0x07060302u)};
    return __builtin_bit_cast(b8_t, r);
}

constexpr uint32_t kActMargin = 24;   // fp32 ulp; the approximation is within a few
__device__ __forceinline__ float d_act_fast(float x, float clamp_scale, float inv_clamp) {   // clamp_scale * tanh(x / clamp_scale), x >= 0
    const float u = fminf(x * inv_clamp, 7.90531110763549805f), u2 = u * u;
    float p = fmaf(u2, -2.76076847742355e-16f, 2.00018790482477e-13f);
    p = fmaf(u2, p, -8.60467152213735e-11f);
    p = fmaf(u2, p, 5.12229709037114e-08f);
    p = fmaf(u2, p, 1.48572235717979e-05f);
    p = fmaf(u2, p, 6.37261928875436e-04f);
    p = fmaf(u2, p, 4.89352455891786e-03f);
    float q = fmaf(u2, 1.19825839466702e-06f, 1.18534705686654e-04f);
    q = fmaf(u2, q, 2.26843463243900e-03f);
    q = fmaf(u2, q, 4.89352518554385e-03f);
    return (clamp_scale * u) * p * __builtin_amdgcn_rcpf(q);
}
__device__ __forceinline__ bool d_act_near(float c) {
    return (__float_as_uint(c) & 0xFFFFu) - (0x8000u - kActMargin) <= 2u * kActMargin;
}
__device__ __forceinline__ float d_round_bf16_pos(float c) {   // finite c >= 0, to BF16 precision (ties to even)
    const uint32_t i = __float_as_uint(c);
    return __uint_as_float((i + ((i >> 16) & 1u) + 0x7FFFu) & 0xFFFF0000u);
}
__device__ __forceinline__ float d_act_square(float c) { c = d_round_bf16_pos(c); return d_round_bf16_pos(c * c); }
// The 8 values a lane holds of an accumulator tile -> 8 BF16 of nc_f32_to_bf16_dev(d_clamped_relu2(v)).
__device__ __forceinline__ u4_t d_act_tile(const f8_t& v, float clamp_scale, float inv_clamp) {
    float c[8];
    bool near = false;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        c[i] = d_act_fast(fmaxf(v[i], 0.0f), clamp_scale, inv_clamp);
        near |= d_act_near(c[i]);
    }
    if (__builtin_expect(near, 0)) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (d_act_near(c[i])) c[i] = clamp_scale * tanhf(fmaxf(v[i], 0.0f) * inv_clamp);
    }
    u4_t o;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        o[i] = (__float_as_uint(d_act_square(c[2 * i])) >> 16) | __float_as_uint(d_act_square(c[2 * i + 1]));
    return o;
}

// *p += x in fixed point, 2^-40: |x| * 2^40 split exactly into 32-bit halves (what lies below 2^-40 is cut off; |sum| < 2^23)
__device__ __forceinline__ void d_accum_fixed(long long* p, float x) {
    const float v = fabsf(x) * 1099511627776.0f;
    const float h = floorf(v * 2.3283064365386963e-10f);
    const float l = fmaf(h, -4294967296.0f, v);
    const long long q = (static_cast<long long>(static_cast<unsigned int>(h)) << 32) + static_cast<long long>(static_cast<unsigned int>(l));
    atomicAdd(reinterpret_cast<unsigned long long*>(p), static_cast<unsigned long long>(x < 0.0f ? -q : q));
}
}  // namespace moe_tiled
#endif

}  // namespace strata::nemochonk
