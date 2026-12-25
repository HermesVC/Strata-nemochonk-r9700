// engine/src/nemochonk/nc_kernels.cu - Multi-SM (sm_75..sm_120) roofline CUDA kernels for Mistral 5 NemoChonk.
#include "nc_kernels.cuh"
#include "strata/kernels/dp4a.hpp"

#if !defined(STRATA_USE_HIP)
#include <mma.h>
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <float.h>
#include <thread>
#include <vector>

namespace strata::nemochonk {

// ---- Runtime per-device SM capability cache ----
static int g_dev_sm_cache[32] = {};

int nc_device_sm_version(int dev_id) {
    if (dev_id >= 0 && dev_id < 32 && g_dev_sm_cache[dev_id] != 0) {
        return g_dev_sm_cache[dev_id];
    }
    int major = 8, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev_id) != cudaSuccess) {
        return 80;
    }
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev_id);
    int sm = major * 10 + minor;
    if (dev_id >= 0 && dev_id < 32) g_dev_sm_cache[dev_id] = sm;
    return sm;
}

bool nc_device_has_bf16_tc(int dev_id) {
    return nc_device_sm_version(dev_id) >= 80;
}

bool nc_grouped_mxfp4_tc_supported(int sm_version) {
#if defined(STRATA_USE_HIP)
    // RDNA4 (gfx12) has BF16 WMMA bodies of the grouped kernels; other AMD targets keep the CUDA-core kernels.  The answer is
    // for the current device (one card per process here).
    (void)sm_version;
    static const bool gfx12 = [] {
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return std::strncmp(p.gcnArchName, "gfx12", 5) == 0;
    }();
    return gfx12;
#else
    return sm_version >= 80;
#endif
}

static int current_device_sm() {
    int dev = 0;
    cudaGetDevice(&dev);
    return nc_device_sm_version(dev);
}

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

// ---- Device math helpers ----
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float d_softplus(float x) {
    return (x <= 20.0f) ? log1pf(expf(x)) : x;
}

__device__ __forceinline__ float d_bf16_round(float x) {
    return nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x));
}

__device__ __forceinline__ float d_clamped_relu2(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    c = d_bf16_round(c);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_clamped_relu2_fp32(float x, float clamp_scale, float inv_clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = clamp_scale * tanhf(x * inv_clamp);
    return (c > 0.0f) ? (c * c) : 0.0f;
}

__device__ __forceinline__ float d_e8m0_to_f32(uint8_t e) {
    if (e == 0) return 0.0f;
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

// Zero-memory, branchless, 3-instruction register-only 2x OCP MXFP4 E2M1 decode (0 constant-memory serialization!).
// Packing 2*|E2M1(0..7)| = {0,1,2,3,4,6,8,12} into one 32-bit literal 0xC8643210u (scale by 0.5f once per 32-weight block!).
__device__ __forceinline__ float d_e2m1_2x_reg(uint32_t nib) {
    uint32_t mag = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

// ============================================================================
// 1. Wide Residual (3 FP32 streams) - Single-Pass float4 Vectorized Roofline
// ============================================================================

// Fused Q8_1 block epilogue helpers (100% bit-exact match with k_quant_bf16_to_act_img!)
// Group of 8 contiguous threads (sub8 = 0..7), each holding 4 consecutive BF16-rounded floats -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_8x4(
    float y0, float y1, float y2, float y3,
    int blk, int sub8, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(y0 * id)));
    const int q1 = max(-127, min(127, __float2int_rn(y1 * id)));
    const int q2 = max(-127, min(127, __float2int_rn(y2 * id)));
    const int q3 = max(-127, min(127, __float2int_rn(y3 * id)));
    const uint32_t packed = ((uint32_t)(uint8_t)(int8_t)q0)
                          | ((uint32_t)(uint8_t)(int8_t)q1 << 8)
                          | ((uint32_t)(uint8_t)(int8_t)q2 << 16)
                          | ((uint32_t)(uint8_t)(int8_t)q3 << 24);
    reinterpret_cast<uint32_t*>(act_q8)[blk * 8 + sub8] = packed;
    int sq = q0 + q1 + q2 + q3;
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 4);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 2);
    sq += __shfl_xor_sync(0xFFFFFFFFu, sq, 1);
    if (sub8 == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

// Full warp (32 lanes), each holding 1 BF16-rounded float -> 1 Q8_1 block (32 elems)
__device__ __forceinline__ void d_store_q8_block_32x1(
    float y, int blk, int lane, uint8_t* __restrict__ act_q8, int K, size_t dsz) {
    float amax = fabsf(y);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const bool live = (amax >= 1e-30f);
    const float d  = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = live ? (127.0f / amax) : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(y * id)));
    reinterpret_cast<int8_t*>(act_q8)[blk * 32 + lane] = (int8_t)q;
    int sq = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) {
        reinterpret_cast<float*>(act_q8 + K)[blk] = d;
        reinterpret_cast<float*>(act_q8 + K + dsz)[blk] = d * (float)sq;
    }
}

__global__ void k_embed_to_wide_streams(const __nv_bfloat16* __restrict__ emb_rows,
                                        float* __restrict__ streams,
                                        int T, int H, int R) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * R * H;
    if (idx >= total) return;
    int h = (int)(idx % H);
    int t = (int)(idx / ((int64_t)R * H));
    streams[idx] = nc_bf16_to_f32_dev(emb_rows[(int64_t)t * H + h]);
}

void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream) {
    int64_t total = (int64_t)T * R * H;
    k_embed_to_wide_streams<<<(int)((total + 255) / 256), 256, 0, stream>>>(emb_rows, streams, T, H, R);
}

// Fast single-pass float4 WideResidual read+RMSNorm for H%4==0 && H<=6144 && R==3 (Nano H=3072, Flash H=5632)
// Reads the 3 FP32 streams ONCE (2x less memory traffic!), caches up to 6 float4s in registers (0 spills!).
// N reads of the same streams at once: a MoE block's router and mixer both start from them.
template <int N>
__global__ void k_wide_read_rmsnorm_v4(const float* __restrict__ streams,
                                       NcWideRead r0, NcWideRead r1,
                                       int H, float eps, bool prebaked,
                                       uint8_t* __restrict__ out_act_q8, size_t dsz) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x; // 0..255
    const int H4 = H >> 2;       // 768 for Nano, 1408 for Flash
    const NcWideRead rd[2] = {r0, r1};
    __shared__ float s_warp[N][8];

    float f[N][3];
    #pragma unroll
    for (int n = 0; n < N; ++n)
        #pragma unroll
        for (int r = 0; r < 3; ++r) f[n][r] = prebaked ? rd[n].param[r] : d_sigmoid(rd[n].param[r]);

    const float4* st0 = reinterpret_cast<const float4*>(streams + (int64_t)t * 3 * H);
    const float4* st1 = st0 + H4;
    const float4* st2 = st1 + H4;

    float4 xr[N][6];
    float sumsq[N];
    #pragma unroll
    for (int n = 0; n < N; ++n) sumsq[n] = 0.0f;
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                float4 m;
                m.x = d_bf16_round(fmaf(a.x, f[n][0], fmaf(b.x, f[n][1], c.x * f[n][2])));
                m.y = d_bf16_round(fmaf(a.y, f[n][0], fmaf(b.y, f[n][1], c.y * f[n][2])));
                m.z = d_bf16_round(fmaf(a.z, f[n][0], fmaf(b.z, f[n][1], c.z * f[n][2])));
                m.w = d_bf16_round(fmaf(a.w, f[n][0], fmaf(b.w, f[n][1], c.w * f[n][2])));
                xr[n][k] = m;
                sumsq[n] = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, sumsq[n]))));
            }
        }
    }

    const int lane = tid & 31;
    const int wid  = tid >> 5;
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const float s = warp_reduce_sum(sumsq[n]);
        if (lane == 0) s_warp[n][wid] = s;
    }
    __syncthreads();
    #pragma unroll
    for (int n = 0; n < N; ++n) {
        float total = (tid < 8) ? s_warp[n][tid] : 0.0f;
        if (wid == 0) total = warp_reduce_sum(total);
        if (tid == 0) s_warp[n][0] = rsqrtf(total / (float)H + eps);
    }
    __syncthreads();

    #pragma unroll
    for (int n = 0; n < N; ++n) {
        const float inv_rms = s_warp[n][0];
        const uint2* nw4 = reinterpret_cast<const uint2*>(rd[n].norm);
        uint2* out4 = reinterpret_cast<uint2*>(rd[n].out + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < 6; ++k) {
            int i = tid + k * 256;
            if (i < H4) {
                uint2 wbits = nw4[i];
                float2 w01 = nc_bf162_to_f32x2_dev(wbits.x);
                float2 w23 = nc_bf162_to_f32x2_dev(wbits.y);
                float4 m = xr[n][k];
                uint2 ob;
                ob.x = nc_f32x2_to_bf162_bits(m.x * inv_rms * w01.x, m.y * inv_rms * w01.y);
                ob.y = nc_f32x2_to_bf162_bits(m.z * inv_rms * w23.x, m.w * inv_rms * w23.y);
                out4[i] = ob;
                if (N == 1 && out_act_q8 != nullptr && t == 0) {
                    float2 y01 = nc_bf162_to_f32x2_dev(ob.x);
                    float2 y23 = nc_bf162_to_f32x2_dev(ob.y);
                    d_store_q8_block_8x4(y01.x, y01.y, y23.x, y23.y, i >> 3, i & 7, out_act_q8, H, dsz);
                }
            }
        }
    }
}

__global__ void k_wide_read_rmsnorm(const float* __restrict__ streams,
                                    const float* __restrict__ read_param,
                                    const __nv_bfloat16* __restrict__ norm_w,
                                    __nv_bfloat16* __restrict__ out,
                                    int H, int R, float eps, bool prebaked) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_factors[8];
    __shared__ float s_warp[8];
    if (tid < R) s_factors[tid] = prebaked ? read_param[tid] : d_sigmoid(read_param[tid]);
    __syncthreads();

    const float* st = streams + (int64_t)t * R * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float total = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (tid == 0) s_warp[0] = rsqrtf(total / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* out_row = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float mix = 0.0f;
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            if (r < R) mix = fmaf(st[(int64_t)r * H + h], s_factors[r], mix);
        }
        float x = d_bf16_round(mix);
        out_row[h] = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(norm_w[h]));
    }
}

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream, bool prebaked,
                          uint8_t* out_act_q8) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 127) == 0);
        const NcWideRead r{d_read_param, norm_w, out};
        k_wide_read_rmsnorm_v4<1><<<T, 256, 0, stream>>>(
            streams, r, r, H, eps, prebaked,
            fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
    } else {
        k_wide_read_rmsnorm<<<T, 256, 0, stream>>>(streams, d_read_param, norm_w, out, H, R, eps, prebaked);
        if (out_act_q8 != nullptr && T == 1) nc_quant_bf16_to_act_img(out, out_act_q8, 1, H, stream);
    }
}

void nc_wide_read2_rmsnorm(const float* streams, const NcWideRead& a, const NcWideRead& b, int T, int H, int R, float eps, cudaStream_t stream) {
    if (R == 3 && (H & 3) == 0 && H <= 6144) {
        k_wide_read_rmsnorm_v4<2><<<T, 256, 0, stream>>>(streams, a, b, H, eps, false, nullptr, 0);
    } else {
        for (const NcWideRead* r : {&a, &b}) nc_wide_read_rmsnorm(streams, r->param, r->norm, r->out, T, H, R, eps, stream, false, nullptr);
    }
}

__global__ void k_wide_write_v4(float* __restrict__ streams,
                                const __nv_bfloat16* __restrict__ update,
                                const __nv_bfloat16* __restrict__ extra_update,
                                const float* __restrict__ write_param,
                                const float* __restrict__ ret_param,
                                float max_forget, int T, int H, bool prebaked) {
    const int H4 = H >> 2;
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)T * H4;
    if (idx >= total) return;

    const float w0 = prebaked ? write_param[0] : (2.0f * d_sigmoid(write_param[0]));
    const float w1 = prebaked ? write_param[1] : (2.0f * d_sigmoid(write_param[1]));
    const float w2 = prebaked ? write_param[2] : (2.0f * d_sigmoid(write_param[2]));
    const float r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[0]));
    const float r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[1]));
    const float r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[2]));

    const int t = (int)(idx / H4);
    const int i = (int)(idx % H4);

    uint2 u = reinterpret_cast<const uint2*>(update)[idx];
    float2 u01 = nc_bf162_to_f32x2_dev(u.x);
    float2 u23 = nc_bf162_to_f32x2_dev(u.y);
    if (extra_update != nullptr) {
        uint2 e = reinterpret_cast<const uint2*>(extra_update)[idx];
        float2 e01 = nc_bf162_to_f32x2_dev(e.x);
        float2 e23 = nc_bf162_to_f32x2_dev(e.y);
        u01.x += e01.x; u01.y += e01.y;
        u23.x += e23.x; u23.y += e23.y;
    }

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H) + i;
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    auto upd = [&](float4* ptr, float rf, float wf) {
        float4 s = *ptr;
        s.x = fmaf(s.x, rf, wf * u01.x);
        s.y = fmaf(s.y, rf, wf * u01.y);
        s.z = fmaf(s.z, rf, wf * u23.x);
        s.w = fmaf(s.w, rf, wf * u23.y);
        *ptr = s;
    };
    upd(st0, r0, w0);
    upd(st1, r1, w1);
    upd(st2, r2, w2);
}

__global__ void k_wide_write(float* __restrict__ streams,
                             const __nv_bfloat16* __restrict__ update,
                             const __nv_bfloat16* __restrict__ extra_update,
                             const float* __restrict__ write_param,
                             const float* __restrict__ ret_param,
                             float max_forget, int T, int H, int R, bool prebaked) {
    __shared__ float s_wf[8];
    __shared__ float s_rf[8];
    if (threadIdx.x < R) {
        s_wf[threadIdx.x] = prebaked ? write_param[threadIdx.x] : (2.0f * d_sigmoid(write_param[threadIdx.x]));
        s_rf[threadIdx.x] = prebaked ? ret_param[threadIdx.x] : (1.0f - max_forget + max_forget * d_sigmoid(ret_param[threadIdx.x]));
    }
    __syncthreads();

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * H;
    if (idx >= total) return;
    int t = (int)(idx / H);
    int h = (int)(idx % H);

    float u = nc_bf16_to_f32_dev(update[idx]);
    if (extra_update != nullptr) u += nc_bf16_to_f32_dev(extra_update[idx]);

    float* st = streams + (int64_t)t * R * H + h;
    #pragma unroll
    for (int r = 0; r < 3; ++r) {
        if (r < R) {
            int64_t off = (int64_t)r * H;
            st[off] = fmaf(st[off], s_rf[r], s_wf[r] * u);
        }
    }
}

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream, bool prebaked) {
    if (R == 3 && (H & 3) == 0) {
        int64_t total = (int64_t)T * (H >> 2);
        k_wide_write_v4<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, prebaked);
    } else {
        int64_t total = (int64_t)T * H;
        k_wide_write<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            streams, update, extra_update, d_write_param, d_ret_param, max_forget, T, H, R, prebaked);
    }
}

// ============================================================================
// 2. RMSNorm, LayerNorm, ClampedReLU2, Elementwise & Fused Projection Splitters
// ============================================================================
template <typename InT>
__global__ void k_rmsnorm_tmpl(const InT* __restrict__ in,
                               const __nv_bfloat16* __restrict__ w,
                               __nv_bfloat16* __restrict__ out,
                               int H, float eps,
                               uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_warp[8];
    const InT* row = in + (int64_t)t * H;
    float sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        sumsq = fmaf(x, x, sumsq);
    }
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) s_warp[wid] = sumsq;
    __syncthreads();
    float tot = (tid < 8) ? s_warp[tid] : 0.0f;
    if (wid == 0) tot = warp_reduce_sum(tot);
    if (tid == 0) s_warp[0] = rsqrtf(tot / (float)H + eps);
    __syncthreads();
    float inv_rms = s_warp[0];

    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x;
        if constexpr (std::is_same_v<InT, __nv_bfloat16>) x = nc_bf16_to_f32_dev(row[h]);
        else x = row[h];
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(x * inv_rms * nc_bf16_to_f32_dev(w[h]));
        dst[h] = ob;
        if (out_act_q8 != nullptr && t == 0) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8, H, dsz);
        }
    }
}

void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream) {
    k_rmsnorm_tmpl<__nv_bfloat16><<<T, 256, 0, stream>>>(in, w, out, H, eps, nullptr, 0);
}

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (H & 31) == 0);
    k_rmsnorm_tmpl<float><<<T, 256, 0, stream>>>(
        in, w, out, H, eps, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_layernorm_bf16(const __nv_bfloat16* __restrict__ in,
                                 const __nv_bfloat16* __restrict__ w,
                                 const __nv_bfloat16* __restrict__ b,
                                 __nv_bfloat16* __restrict__ out,
                                 int H, float eps,
                                 uint8_t* __restrict__ out_act_q8, size_t cs, size_t dsz) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_sum[8];
    __shared__ float s_sq[8];
    const __nv_bfloat16* row = in + (int64_t)t * H;
    float sum = 0.0f, sumsq = 0.0f;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = nc_bf16_to_f32_dev(row[h]);
        sum += x;
        sumsq = fmaf(x, x, sumsq);
    }
    sum = warp_reduce_sum(sum);
    sumsq = warp_reduce_sum(sumsq);
    int lane = tid & 31;
    int wid  = tid >> 5;
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sumsq; }
    __syncthreads();
    float ts = (tid < 8) ? s_sum[tid] : 0.0f;
    float tq = (tid < 8) ? s_sq[tid] : 0.0f;
    if (wid == 0) { ts = warp_reduce_sum(ts); tq = warp_reduce_sum(tq); }
    if (tid == 0) {
        float mean = ts / (float)H;
        float var = fmaxf(0.0f, tq / (float)H - mean * mean);
        s_sum[0] = mean;
        s_sq[0]  = rsqrtf(var + eps);
    }
    __syncthreads();
    float mean = s_sum[0];
    float inv_std = s_sq[0];
    __nv_bfloat16* dst = out + (int64_t)t * H;
    for (int h = tid; h < H; h += blockDim.x) {
        float x = (nc_bf16_to_f32_dev(row[h]) - mean) * inv_std;
        float y = fmaf(x, nc_bf16_to_f32_dev(w[h]), nc_bf16_to_f32_dev(b[h]));
        __nv_bfloat16 ob = nc_f32_to_bf16_dev(y);
        dst[h] = ob;
        if (out_act_q8 != nullptr) {
            d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), h >> 5, h & 31, out_act_q8 + (size_t)t * cs, H, dsz);
        }
    }
}

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (H & 31) == 0);
    k_layernorm_bf16<<<T, 256, 0, stream>>>(
        in, w, b, out, H, eps, fuse_q8 ? out_act_q8 : nullptr,
        fuse_q8 ? nc_act_img_col_bytes(H) : 0, fuse_q8 ? nc_act_img_dsz(H) : 0);
}

__global__ void k_clamped_relu2_inplace(__nv_bfloat16* __restrict__ x, int64_t n,
                                        float clamp_scale, float inv_clamp,
                                        uint8_t* __restrict__ out_act_q8,
                                        int K_per_tok, size_t cs, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(x[i]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(d_clamped_relu2_fp32(v, clamp_scale, inv_clamp));
    x[i] = ob;
    if (out_act_q8 != nullptr) {
        const int row = (int)(i / K_per_tok);
        const int col = (int)(i % K_per_tok);
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, col & 31,
                              out_act_q8 + (size_t)row * cs, K_per_tok, dsz);
    }
}

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8, int K_per_tok) {
    const int K = (K_per_tok > 0) ? K_per_tok : (int)n;
    const bool fuse_q8 = (out_act_q8 != nullptr && K > 0 && (K & 31) == 0 && (n % K) == 0 && (n / K) <= 6);
    k_clamped_relu2_inplace<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        x, n, clamp_scale, 1.0f / clamp_scale,
        fuse_q8 ? out_act_q8 : nullptr, K,
        fuse_q8 ? nc_act_img_col_bytes(K) : 0, fuse_q8 ? nc_act_img_dsz(K) : 0);
}

__global__ void k_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(nc_bf16_to_f32_dev(a[i]) + nc_bf16_to_f32_dev(b[i]));
}

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t n, cudaStream_t stream) {
    k_add_bf16<<<(int)((n + 255) / 256), 256, 0, stream>>>(a, b, out, n);
}

__global__ void k_add_f32(float* dst, const float* src, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream) {
    k_add_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(dst, src, n);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out,
                              int64_t n, uint8_t* __restrict__ out_act_q8, size_t dsz) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = nc_bf16_to_f32_dev(in[i]);
    out[i] = v;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(v, (int)(i >> 5), (int)(i & 31), out_act_q8, (int)n, dsz);
    }
}

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8) {
    const bool fuse_q8 = (out_act_q8 != nullptr && (n & 31) == 0);
    k_bf16_to_f32<<<(int)((n + 255) / 256), 256, 0, stream>>>(
        in, out, n, fuse_q8 ? out_act_q8 : nullptr, fuse_q8 ? nc_act_img_dsz((int)n) : 0);
}

__global__ void k_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                              __nv_bfloat16* out, int T, int H) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * 2 * H;
    if (idx >= total) return;
    int t = (int)(idx / (2 * H));
    int c = (int)(idx % (2 * H));
    out[idx] = (c < H) ? a[(int64_t)t * H + c] : b[(int64_t)t * H + (c - H)];
}

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream) {
    int64_t total = (int64_t)T * 2 * H;
    k_concat_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(a, b, out, T, H);
}

__global__ void k_split_6_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               __nv_bfloat16* __restrict__ o5, int d5,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    if (c < d4) { o4[(int64_t)t * d4 + c] = v; return; }
    c -= d4;
    o5[(int64_t)t * d5 + c] = v;
}

void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4 + d5;
    int64_t total = (int64_t)T * total_d;
    k_split_6_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, o5, d5, T, total_d);
}

__global__ void k_split_5_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3,
                               __nv_bfloat16* __restrict__ o4, int d4,
                               int T, int total_d) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * total_d;
    if (idx >= total) return;
    int t = (int)(idx / total_d);
    int c = (int)(idx % total_d);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    if (c < d3) { o3[(int64_t)t * d3 + c] = v; return; }
    c -= d3;
    o4[(int64_t)t * d4 + c] = v;
}

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0, __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2, __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4, int T, cudaStream_t stream) {
    int total_d = d0 + d1 + d2 + d3 + d4;
    int64_t total = (int64_t)T * total_d;
    k_split_5_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, o4, d4, T, total_d);
}

__global__ void k_split_4_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1,
                               __nv_bfloat16* __restrict__ o2, int d2,
                               __nv_bfloat16* __restrict__ o3, int d3, int T) {
    const int tot = d0 + d1 + d2 + d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) { o0[(int64_t)t * d0 + c] = v; return; }
    c -= d0;
    if (c < d1) { o1[(int64_t)t * d1 + c] = v; return; }
    c -= d1;
    if (c < d2) { o2[(int64_t)t * d2 + c] = v; return; }
    c -= d2;
    o3[(int64_t)t * d3 + c] = v;
}

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1 + d2 + d3);
    k_split_4_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        fused, o0, d0, o1, d1, o2, d2, o3, d3, T);
}

__global__ void k_split_2_bf16(const __nv_bfloat16* __restrict__ fused,
                               __nv_bfloat16* __restrict__ o0, int d0,
                               __nv_bfloat16* __restrict__ o1, int d1, int T) {
    const int tot = d0 + d1;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (int64_t)T * tot) return;
    int t = (int)(idx / tot);
    int c = (int)(idx - (int64_t)t * tot);
    __nv_bfloat16 v = fused[idx];
    if (c < d0) o0[(int64_t)t * d0 + c] = v;
    else        o1[(int64_t)t * d1 + (c - d0)] = v;
}

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream) {
    int64_t total = (int64_t)T * (d0 + d1);
    k_split_2_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fused, o0, d0, o1, d1, T);
}

// ---- Turing sm_75 BF16 <-> FP16 conversion helpers for FP16 Tensor Core cuBLAS fallback ----
__global__ void k_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(nc_bf16_to_f32_dev(in[i]));
}

__global__ void k_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = nc_f32_to_bf16_dev(__half2float(in[i]));
}

// ============================================================================
// 3. Vectorized BF16 GEMV (M=1 fast path + M<=4) + Multi-SM cuBLAS TC GEMM
// ============================================================================
template <typename OutT>
__global__ void k_bf16_gemv_m1(const __nv_bfloat16* __restrict__ A,
                               const __nv_bfloat16* __restrict__ W,
                               OutT* __restrict__ C,
                               int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        uint4 av = __ldg(a_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x), a0 = nc_bf162_to_f32x2_dev(av.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y), a1 = nc_bf162_to_f32x2_dev(av.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z), a2 = nc_bf162_to_f32x2_dev(av.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w), a3 = nc_bf162_to_f32x2_dev(av.w);
        acc = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
              fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
              fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
              fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc))))))));
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

template <typename OutT>
__global__ void k_bf16_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                const __nv_bfloat16* __restrict__ W,
                                OutT* __restrict__ C,
                                int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(W + (int64_t)row * K);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K8; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y,
                     fmaf(w1.x, a1.x, fmaf(w1.y, a1.y,
                     fmaf(w2.x, a2.x, fmaf(w2.y, a2.y,
                     fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, acc[m]))))))));
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 6 && (K & 7) == 0) {
        k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_16BF, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        // Turing sm_75: FP16 Tensor Cores with FP32 accumulation (avoids CUBLAS_STATUS_ARCH_MISMATCH on BF16)
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K, nc = (int64_t)M * N;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     c_f16, CUDA_R_16F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    } else {
        // Safe fallback if no sm_75 scratch supplied
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch) {
    if (M == 1 && (K & 7) == 0) {
        k_bf16_gemv_m1<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, N, K);
        return;
    }
    if (M <= 6 && (K & 7) == 0) {
        k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(A, W, C, M, N, K);
        return;
    }
    cublasSetStream(handle, stream);
    const float alpha = 1.0f, beta = 0.0f;
    if (current_device_sm() >= 80) {
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     W, CUDA_R_16BF, K,
                     A, CUDA_R_16BF, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (sm75_scratch != nullptr) {
        __half* w_f16 = reinterpret_cast<__half*>(sm75_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        int64_t nw = (int64_t)N * K, na = (int64_t)M * K;
        k_bf16_to_f16<<<(int)((nw + 255) / 256), 256, 0, stream>>>(W, w_f16, nw);
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasGemmEx(handle,
                     CUBLAS_OP_T, CUBLAS_OP_N,
                     N, M, K,
                     &alpha,
                     w_f16, CUDA_R_16F, K,
                     a_f16, CUDA_R_16F, K,
                     &beta,
                     C, CUDA_R_32F, N,
                     CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else {
        for (int m = 0; m < M; m += 4) {
            int mc = (M - m < 4) ? (M - m) : 4;
            k_bf16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                A + (int64_t)m * K, W, C + (int64_t)m * N, mc, N, K);
        }
    }
}

// ============================================================================
// 3b. Native FP8-E4M3FN block-32 UE8M0 Linear (M=1 fast path + M<=4 + Prefill)
// ============================================================================
__device__ __forceinline__ float d_fp8_e4m3_to_f32(uint8_t b) {
    uint32_t e = (b >> 3) & 0x0Fu;
    uint32_t m = b & 0x07u;
    if (e == 0u) {
        float v = (float)m * (1.0f / 512.0f);
        return (b & 0x80u) ? -v : v;
    }
    uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
    return __uint_as_float(bits);
}

template <typename OutT>
__global__ void k_fp8_block32_gemv_m1(const __nv_bfloat16* __restrict__ A,
                                      const uint8_t* __restrict__ W_fp8,
                                      const uint8_t* __restrict__ W_e8m0,
                                      OutT* __restrict__ C,
                                      int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);
    const uint4* a_row = reinterpret_cast<const uint4*>(A);

    float acc = 0.0f;
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        uint4 av0 = __ldg(a_row + (j << 1) + 0);
        uint4 av1 = __ldg(a_row + (j << 1) + 1);
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(&wv);
        const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
        const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);

        float bacc = 0.0f;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t wp = w32[2 + u];
            float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
            float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
            bacc = fmaf(d_fp8_e4m3_to_f32(wp & 0xFFu), a01.x,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 8) & 0xFFu), a01.y,
                   fmaf(d_fp8_e4m3_to_f32((wp >> 16) & 0xFFu), a23.x,
                   fmaf(d_fp8_e4m3_to_f32(wp >> 24), a23.y, bacc))));
        }
        acc = fmaf(bacc, sc, acc);
    }
    float s = warp_reduce_sum(acc);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[row] = nc_f32_to_bf16_dev(s);
        else C[row] = s;
    }
}

// M = 2..6 rows (verify windows, drafts): per row exactly k_fp8_block32_gemv_m1's arithmetic (16 unscaled products in the
// same fma nesting, then fma(sum, block scale, acc), the same lane split and reduction), so a token's dense output is the
// same bits at M = 1 and in a window - as with the BF16 GEMVs (nc_unit_test: test_dense_mxfp8_exact, M=1 vs M=4).
template <typename OutT>
__global__ void k_fp8_block32_gemv_vec(const __nv_bfloat16* __restrict__ A,
                                       const uint8_t* __restrict__ W_fp8,
                                       const uint8_t* __restrict__ W_e8m0,
                                       OutT* __restrict__ C,
                                       int M, int N, int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N) return;

    const int K16 = K >> 4;
    const uint4* w_row = reinterpret_cast<const uint4*>(W_fp8 + (int64_t)row * K);
    const uint8_t* s_row = W_e8m0 + (int64_t)row * (K >> 5);

    float acc[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int j = lane; j < K16; j += 32) {
        uint4 wv = __ldg(w_row + j);
        const float sc = d_e8m0_to_f32(__ldg(s_row + (j >> 1)));
        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&wv);
        float wf[16];
        #pragma unroll
        for (int u = 0; u < 16; ++u) wf[u] = d_fp8_e4m3_to_f32(wb[u]);   // unscaled, as in the M = 1 kernel

        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m >= M) break;
            const uint4* a_row = reinterpret_cast<const uint4*>(A + (int64_t)m * K);
            uint4 av0 = __ldg(a_row + (j << 1) + 0);
            uint4 av1 = __ldg(a_row + (j << 1) + 1);
            const uint32_t* a32_0 = reinterpret_cast<const uint32_t*>(&av0);
            const uint32_t* a32_1 = reinterpret_cast<const uint32_t*>(&av1);
            float bacc = 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float2 a01 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 0]);
                float2 a23 = nc_bf162_to_f32x2_dev(a32_0[2 * u + 1]);
                bacc = fmaf(wf[4 * u + 0], a01.x,
                       fmaf(wf[4 * u + 1], a01.y,
                       fmaf(wf[4 * u + 2], a23.x,
                       fmaf(wf[4 * u + 3], a23.y, bacc))));
            }
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                float2 a01 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 0]);
                float2 a23 = nc_bf162_to_f32x2_dev(a32_1[2 * u + 1]);
                bacc = fmaf(wf[8 + 4 * u + 0], a01.x,
                       fmaf(wf[8 + 4 * u + 1], a01.y,
                       fmaf(wf[8 + 4 * u + 2], a23.x,
                       fmaf(wf[8 + 4 * u + 3], a23.y, bacc))));
            }
            acc[m] = fmaf(bacc, sc, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m >= M) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>)
                C[(int64_t)m * N + row] = nc_f32_to_bf16_dev(s);
            else
                C[(int64_t)m * N + row] = s;
        }
    }
}

__global__ void k_fp8_block32_dequant_bf16(const uint8_t* __restrict__ W_fp8,
                                           const uint8_t* __restrict__ W_e8m0,
                                           __nv_bfloat16* __restrict__ W_bf16,
                                           int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_bf16[idx] = nc_f32_to_bf16_dev(v);
}

// The same dequantization, 16 weights per thread (one 16-byte load of E4M3 bytes, two 16-byte stores of BF16): the
// per-byte kernel above ran at a few GB/s and cost ~0.2 s per 4096-token prompt chunk with FP8 dense weights.  Same value
// per weight (an E4M3 value times a power of two, exact in BF16).  Needs N * K to be a multiple of 16 (K % 32 == 0 here).
__global__ void k_fp8_block32_dequant_bf16_x16(const uint4* __restrict__ W_fp8,
                                               const uint8_t* __restrict__ W_e8m0,
                                               uint4* __restrict__ W_bf16,
                                               int64_t n16) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n16) return;
    const uint4 q = __ldg(W_fp8 + i);
    const float sc = d_e8m0_to_f32(__ldg(W_e8m0 + (i >> 1)));   // 16 weights = half a block of 32
    const uint8_t* b = reinterpret_cast<const uint8_t*>(&q);
    uint32_t o[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t lo = __float_as_uint(d_fp8_e4m3_to_f32(b[2 * j]) * sc) >> 16;       // exact: no rounding needed
        const uint32_t hi = __float_as_uint(d_fp8_e4m3_to_f32(b[2 * j + 1]) * sc) >> 16;
        o[j] = lo | (hi << 16);
    }
    W_bf16[2 * i]     = make_uint4(o[0], o[1], o[2], o[3]);
    W_bf16[2 * i + 1] = make_uint4(o[4], o[5], o[6], o[7]);
}

// The x16 kernel when K % 32 == 0 (always for block-32 FP8); the per-byte kernel otherwise.
static void nc_fp8_block32_dequant_bf16(const uint8_t* fp8, const uint8_t* e8m0, __nv_bfloat16* dst, int N, int K,
                                        cudaStream_t stream) {
    const int64_t total = (int64_t)N * K;
    if ((K & 31) == 0) {
        const int64_t n16 = total >> 4;
        k_fp8_block32_dequant_bf16_x16<<<(unsigned)((n16 + 255) / 256), 256, 0, stream>>>(
            reinterpret_cast<const uint4*>(fp8), e8m0, reinterpret_cast<uint4*>(dst), n16);
    } else {
        k_fp8_block32_dequant_bf16<<<(int)((total + 255) / 256), 256, 0, stream>>>(fp8, e8m0, dst, N, K);
    }
}

// Host: BF16 weights that are exactly e4m3 x s per block of 32 (the dense weights the safetensors loader builds from a
// block-32 E4M3 qscale'd checkpoint, apply_qscale_if_present) as FP8_B32: E4M3FN bytes + UE8M0 exponents holding the same
// values bit for bit (k_fp8_block32_dequant_bf16 gives back the input BF16).  A block with scale <= 0 is all zero (the
// loader zeroes it) and gets exponent byte 0 (scale 0).  Returns false - and the caller keeps BF16 - when a scale is not
// a normal power of two or a weight is not exactly an E4M3 value times it.
static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    const uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
    float v;
    if (e == 0u) {
        v = (float)m * (1.0f / 512.0f);
    } else {
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        std::memcpy(&v, &bits, 4);
    }
    return (b & 0x80u) ? -v : v;
}

static bool nc_pack_fp8_b32_rows(const uint16_t* w_bf16, const float* scales, int r0, int r1, int K, uint8_t* fp8,
                                  uint8_t* e8m0) {
    const int bpr = K / 32;
    for (int r = r0; r < r1; ++r) {
        for (int blk = 0; blk < bpr; ++blk) {
            const size_t bi = (size_t)r * bpr + blk;
            const uint16_t* w = w_bf16 + (size_t)r * K + (size_t)blk * 32;
            uint8_t* q = fp8 + (size_t)r * K + (size_t)blk * 32;
            const float s = scales[bi];
            if (!(s > 0.0f)) {
                for (int j = 0; j < 32; ++j) {
                    if ((w[j] & 0x7FFFu) != 0) return false;
                    q[j] = (uint8_t)((w[j] >> 8) & 0x80u);   // +-0
                }
                e8m0[bi] = 0;
                continue;
            }
            uint32_t sb;
            std::memcpy(&sb, &s, 4);
            const uint32_t ex = (sb >> 23) & 0xFFu;
            if ((sb & 0x807FFFFFu) != 0 || ex == 0u || ex == 255u) return false;   // a positive normal power of two
            e8m0[bi] = (uint8_t)ex;
            for (int j = 0; j < 32; ++j) {
                const uint32_t wb = (uint32_t)w[j] << 16;
                float wf;
                std::memcpy(&wf, &wb, 4);
                const float v = wf / s;                       // exact: s is a power of two (checked below by the round trip)
                if (!std::isfinite(v)) return false;
                const float a = std::fabs(v);
                uint8_t code = 0;
                if (a != 0.0f) {
                    int e2 = 0;
                    const float f = std::frexp(a, &e2);       // a = f * 2^e2, f in [0.5, 1)
                    const int ue = e2 - 1;                    // a = (2f) * 2^ue, 2f in [1, 2)
                    if (ue >= -6) {
                        if (ue > 8) return false;
                        const float mf = (2.0f * f - 1.0f) * 8.0f;
                        const int m = (int)mf;
                        if ((float)m != mf) return false;
                        if (ue == 8 && m == 7) return false;  // 0x7F / 0xFF are NaN in E4M3FN
                        code = (uint8_t)(((ue + 7) << 3) | m);
                    } else {
                        const float mf = a * 512.0f;
                        const int m = (int)mf;
                        if ((float)m != mf || m < 1 || m > 7) return false;
                        code = (uint8_t)m;
                    }
                }
                if (std::signbit(v)) code |= 0x80u;
                // the device dequant (fp8 * 2^(ex - 127), rounded to bf16) must give back exactly this weight
                const float back = host_fp8_e4m3_to_f32(code) * s;
                uint32_t bb;
                std::memcpy(&bb, &back, 4);
                if ((bb >> 16) != w[j] || (bb & 0xFFFFu) != 0) return false;
                if ((bb & 0x7F800000u) == 0 && (bb & 0x007FFFFFu) != 0) return false;   // subnormal: the device flushes it
                q[j] = code;
            }
        }
    }
    return true;
}

bool nc_pack_fp8_b32_exact(const uint16_t* w_bf16, const float* scales, int N, int K, uint8_t* fp8, uint8_t* e8m0) {
    if (N <= 0 || K <= 0 || (K & 31) != 0) return false;
    // rows in parallel (the dense weights are ~1.2 G values: single-threaded this added ~30 s to the load)
    const int nt = std::max(1, std::min<int>((int)std::thread::hardware_concurrency(), (N + 255) / 256));
    if (nt == 1) return nc_pack_fp8_b32_rows(w_bf16, scales, 0, N, K, fp8, e8m0);
    std::vector<std::thread> th;
    std::vector<char> ok((size_t)nt, 0);
    for (int t = 0; t < nt; ++t) {
        const int r0 = (int)((int64_t)N * t / nt), r1 = (int)((int64_t)N * (t + 1) / nt);
        th.emplace_back([&, t, r0, r1]() { ok[(size_t)t] = nc_pack_fp8_b32_rows(w_bf16, scales, r0, r1, K, fp8, e8m0); });
    }
    for (auto& x : th) x.join();
    for (char c : ok) if (!c) return false;
    return true;
}

__global__ void k_fp8_block32_dequant_f16(const uint8_t* __restrict__ W_fp8,
                                          const uint8_t* __restrict__ W_e8m0,
                                          __half* __restrict__ W_f16,
                                          int N, int K) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * K;
    if (idx >= total) return;
    int64_t blk = idx >> 5;
    float v = d_fp8_e4m3_to_f32(W_fp8[idx]) * d_e8m0_to_f32(W_e8m0[blk]);
    W_f16[idx] = __float2half(v);
}

// ============================================================================
// 3b. BF16 weights in 12 bits (NcQuantType::BF16_P12): the same values, a quarter less to read
// ============================================================================
static bool nc_pack_p12_rows(const uint16_t* w, int r0, int r1, int K, NcP12Host& out, std::vector<std::vector<uint32_t>>& fixes) {
    for (int r = r0; r < r1; ++r) {
        const uint16_t* x = w + (size_t)r * K;
        uint32_t top = 17;                       // so that the row's smallest value 2^(top - 15 - 127) is a normal number
        for (int c = 0; c < K; ++c) {
            const uint32_t e = (x[c] >> 7) & 0xFFu;
            if (e == 255u) return false;
            top = std::max(top, e);
        }
        out.top[(size_t)r] = (uint8_t)top;
        uint8_t* sm = out.sm.data() + (size_t)r * K;
        uint8_t* dist = out.dist.data() + (size_t)r * (K / 2);
        std::vector<uint32_t>& fix = fixes[(size_t)r];
        for (int c = 0; c < K; ++c) {
            uint32_t b = ((x[c] >> 8) & 0x80u) | (x[c] & 0x7Fu), d = top - ((x[c] >> 7) & 0xFFu);
            if (d > 15u) {
                fix.push_back((uint32_t)c | ((uint32_t)x[c] << 16));
                b = 0; d = 15;
            }
            sm[c] = (uint8_t)b;
            dist[c >> 1] = (uint8_t)(dist[c >> 1] | (d << (4 * (c & 1))));
        }
        // the proof: the row decodes to the input's bits
        size_t f = 0;
        for (int c = 0; c < K; ++c) {
            const uint32_t d = (dist[c >> 1] >> (4 * (c & 1))) & 15u;
            uint16_t bits = (uint16_t)(((sm[c] & 0x80u) << 8) | ((top - d) << 7) | (sm[c] & 0x7Fu));
            if (f < fix.size() && (fix[f] & 0xFFFFu) == (uint32_t)c) bits = (uint16_t)(fix[f++] >> 16);
            if (bits != x[c]) return false;
        }
        if (f != fix.size()) return false;
    }
    return true;
}

bool nc_pack_bf16_p12(const uint16_t* w_bf16, int N, int K, NcP12Host& out) {
    if (N <= 0 || K <= 0 || K > 65536 || (K & 15) != 0) return false;
    const size_t elems = (size_t)N * K;
    out.sm.assign(elems, 0); out.dist.assign(elems / 2, 0); out.top.assign((size_t)N, 0);
    std::vector<std::vector<uint32_t>> fixes((size_t)N);
    const int n_thr = std::max(1, std::min(8, (int)std::thread::hardware_concurrency()));
    std::atomic<bool> ok{true};
    std::vector<std::thread> pool;
    for (int t = 0; t < n_thr; ++t)
        pool.emplace_back([&, t] {
            if (!nc_pack_p12_rows(w_bf16, (int)((int64_t)N * t / n_thr), (int)((int64_t)N * (t + 1) / n_thr), K, out, fixes)) ok = false;
        });
    for (auto& th : pool) th.join();
    if (!ok) return false;
    out.row.assign((size_t)N + 1, 0);
    out.fix.clear();
    for (int r = 0; r < N; ++r) {
        out.fix.insert(out.fix.end(), fixes[(size_t)r].begin(), fixes[(size_t)r].end());
        out.row[(size_t)r + 1] = (uint32_t)out.fix.size();
    }
    if (out.fix.empty()) out.fix.push_back(0u);   // never an empty allocation; no row refers to it
    return out.bytes() <= 2 * elems / 8 * 7;
}

bool nc_bf16_p12_supported() {
#if defined(STRATA_USE_HIP)
    static const bool off = [] { const char* e = std::getenv("NC_DENSE_P12"); return e && e[0] == '0'; }();
    return !off && nc_grouped_mxfp4_tc_supported(0);
#else
    return false;
#endif
}

// 4 weights as fp32: sm = their bytes, dist = their 4 distances in bits 0..15, top = the row's largest exponent << 23
__device__ __forceinline__ void d_p12_decode4(uint32_t sm, uint32_t dist, uint32_t top, float* w) {
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t b = (i == 3) ? (sm & 0xFF000000u) : (sm << (24 - 8 * i));   // sign and mantissa at the top
        w[i] = __uint_as_float((b & 0x80000000u) | ((top - (((dist >> (4 * i)) & 15u) << 23)) + ((b >> 8) & 0x007F0000u)));
    }
}

// k_bf16_gemv_m1 / _vec over packed weights: the same lanes, products and fma order, so a row without listed weights gives the same bits.
// A listed weight is put right after the row's last column: minus the stand-in's product, plus its own (another summation order).
template <int M, typename OutT>
__global__ void __launch_bounds__(128) k_bf16_p12_gemv(const __nv_bfloat16* __restrict__ A, const uint8_t* __restrict__ sm, const uint8_t* __restrict__ dist,
                                                       const uint8_t* __restrict__ top, const uint32_t* __restrict__ fix_row,
                                                       const uint32_t* __restrict__ fix, OutT* __restrict__ C, int N, int K, int K_out) {
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint2* s_row = reinterpret_cast<const uint2*>(sm + (int64_t)row * K);
    const uint32_t* d_row = reinterpret_cast<const uint32_t*>(dist + (int64_t)row * (K >> 1));
    const uint32_t t = (uint32_t)top[row] << 23;
    const uint32_t f0 = fix_row[row], f1 = fix_row[row + 1];
    const float stand_in = __uint_as_float(t - (15u << 23));
    float acc[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) acc[m] = 0.0f;
    for (int j = lane; j < K8; j += 32) {
        const uint2 s = s_row[j];
        const uint32_t d = d_row[j];
        float w[8];
        d_p12_decode4(s.x, d, t, w);
        d_p12_decode4(s.y, d >> 16, t, w + 4);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            const float2 a0 = nc_bf162_to_f32x2_dev(av.x), a1 = nc_bf162_to_f32x2_dev(av.y);
            const float2 a2 = nc_bf162_to_f32x2_dev(av.z), a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m] = fmaf(w[0], a0.x, fmaf(w[1], a0.y, fmaf(w[2], a1.x, fmaf(w[3], a1.y,
                     fmaf(w[4], a2.x, fmaf(w[5], a2.y, fmaf(w[6], a3.x, fmaf(w[7], a3.y, acc[m]))))))));
        }
    }
    for (uint32_t f = f0 + lane; f < f1; f += 32) {
        const float v = __uint_as_float(fix[f] & 0xFFFF0000u);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float a = nc_bf16_to_f32_dev(A[(int64_t)m * K + (fix[f] & 0xFFFFu)]);
            acc[m] = fmaf(v, a, fmaf(-stand_in, a, acc[m]));
        }
    }
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float v = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if constexpr (std::is_same_v<OutT, __nv_bfloat16>) C[(int64_t)m * K_out + row] = nc_f32_to_bf16_dev(v);
            else C[(int64_t)m * K_out + row] = v;
        }
    }
}

// Packed rows back to the BF16 they came from (prompt GEMMs)
__global__ void k_bf16_p12_unpack(const uint8_t* __restrict__ sm, const uint8_t* __restrict__ dist, const uint8_t* __restrict__ top,
                                  const uint32_t* __restrict__ fix_row, const uint32_t* __restrict__ fix, __nv_bfloat16* __restrict__ out, int N, int K) {
    const int row = blockIdx.x;
    if (row >= N) return;
    const uint32_t t = (uint32_t)top[row] << 23;
    const uint32_t* s_row = reinterpret_cast<const uint32_t*>(sm + (int64_t)row * K);
    const uint16_t* d_row = reinterpret_cast<const uint16_t*>(dist + (int64_t)row * (K >> 1));
    uint2* o = reinterpret_cast<uint2*>(out + (int64_t)row * K);
    for (int j = threadIdx.x; j < (K >> 2); j += blockDim.x) {
        float w[4];
        d_p12_decode4(s_row[j], d_row[j], t, w);
        o[j] = make_uint2((__float_as_uint(w[0]) >> 16) | __float_as_uint(w[1]), (__float_as_uint(w[2]) >> 16) | __float_as_uint(w[3]));
    }
    __syncthreads();
    uint16_t* o16 = reinterpret_cast<uint16_t*>(o);
    for (uint32_t f = fix_row[row] + threadIdx.x; f < fix_row[row + 1]; f += blockDim.x) o16[fix[f] & 0xFFFFu] = (uint16_t)(fix[f] >> 16);
}
static void nc_p12_unpack(const NcLinearWeight& W, __nv_bfloat16* dst, cudaStream_t stream) {
    k_bf16_p12_unpack<<<W.N, 128, 0, stream>>>(W.raw, W.p12_dist, W.p12_top, W.p12_row, W.p12_fix, dst, W.N, W.K);
}

template <typename OutT>
static void nc_p12_gemv(const __nv_bfloat16* A, const NcLinearWeight& W, OutT* C, int M, cudaStream_t stream) {
    const dim3 grid((W.N + 3) / 4);
    for (int m = 0; m < M;) {
        const int n = std::min(M - m, 4);
        const __nv_bfloat16* a = A + (int64_t)m * W.K;
        OutT* c = C + (int64_t)m * W.N;
#define NC_P12_GEMV(MM) k_bf16_p12_gemv<MM, OutT><<<grid, 128, 0, stream>>>(a, W.raw, W.p12_dist, W.p12_top, W.p12_row, W.p12_fix, c, W.N, W.K, W.N)
        switch (n) {
            case 1: NC_P12_GEMV(1); break;
            case 2: NC_P12_GEMV(2); break;
            case 3: NC_P12_GEMV(3); break;
            default: NC_P12_GEMV(4); break;
        }
#undef NC_P12_GEMV
        m += n;
    }
}

void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img, uint8_t* act_scratch,
               size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype == NcQuantType::BF16_P12) {
        if (M <= 6 || scratch == nullptr || scratch_elems < (size_t)W.N * W.K) {
            nc_p12_gemv(A, W, C, M, stream);
        } else {
            nc_p12_unpack(W, scratch, stream);
            nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        }
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K + (size_t)M * (size_t)W.N);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<__nv_bfloat16><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        nc_fp8_block32_dequant_bf16(W.fp8, W.e8m0, scratch, W.N, W.K, stream);
        nc_bf16_linear(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        __half* c_f16 = a_f16 + (int64_t)M * W.K;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K, nc = (int64_t)M * W.N;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     c_f16, CUDA_R_16F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_f16_to_bf16<<<(int)((nc + 255) / 256), 256, 0, stream>>>(c_f16, C, nc);
    }
}

bool nc_can_unpack_linear_bf16(const NcLinearWeight& W) {
    return W.raw != nullptr && W.N > 0 && W.K > 0 && (W.qtype == NcQuantType::BF16_P12 || W.qtype == NcQuantType::FP8_B32);
}
void nc_unpack_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (W.qtype == NcQuantType::BF16_P12) nc_p12_unpack(W, dst_bf16, stream);
    else nc_fp8_block32_dequant_bf16(W.fp8, W.e8m0, dst_bf16, W.N, W.K, stream);
}

bool nc_can_cache_linear_bf16(const NcLinearWeight& W) {
    if (W.bf16 != nullptr || W.N <= 0 || W.K <= 0) return false;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return W.fp8 != nullptr && W.e8m0 != nullptr;
    return W.raw != nullptr && (
        W.qtype == NcQuantType::Q4_K || W.qtype == NcQuantType::Q6_K ||
        W.qtype == NcQuantType::Q5_K || W.qtype == NcQuantType::Q3_K ||
        W.qtype == NcQuantType::Q8_0);
}

void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream) {
    if (!dst_bf16 || !nc_can_cache_linear_bf16(W)) return;
    const int64_t total = (int64_t)W.N * W.K;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) {
        nc_fp8_block32_dequant_bf16(W.fp8, W.e8m0, dst_bf16, W.N, W.K, stream);
    } else {
        nc_dequant_to_bf16(W.qtype, W.raw, dst_bf16, total, stream);
    }
}

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img, uint8_t* act_scratch,
                   size_t scratch_elems) {
    if (M > 6 && W.bf16 != nullptr) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (W.qtype == NcQuantType::BF16_P12) {
        if (M <= 6 || scratch == nullptr || scratch_elems < (size_t)W.N * W.K) {
            nc_p12_gemv(A, W, C, M, stream);
        } else {
            nc_p12_unpack(W, scratch, stream);
            nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
        }
        return;
    }
    if (W.qtype != NcQuantType::BF16 && W.qtype != NcQuantType::FP8_B32) {
        nc_kquant_linear_f32(handle, A, A_act_img, W, C, M, scratch, act_scratch, stream, scratch_elems);
        return;
    }
    if (!W.is_fp8 && W.qtype == NcQuantType::BF16) {
        nc_bf16_linear_f32(handle, A, W.bf16, C, M, W.N, W.K, stream, scratch);
        return;
    }
    if (M == 1 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_m1<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, W.N, W.K);
        return;
    }
    if (M <= 6 && (W.K & 15) == 0) {
        k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(A, W.fp8, W.e8m0, C, M, W.N, W.K);
        return;
    }
    const int64_t total = (int64_t)W.N * W.K;
    const bool has_bf16_tc = (current_device_sm() >= 80);
    const size_t need = has_bf16_tc
        ? (size_t)total
        : ((size_t)total + (size_t)M * (size_t)W.K);
    if (scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        if ((W.K & 15) == 0) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_fp8_block32_gemv_vec<float><<<(W.N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * W.K, W.fp8, W.e8m0, C + (int64_t)m * W.N, mc, W.N, W.K);
            }
            return;
        }
        std::fprintf(stderr, "[nc] ERROR: nc_linear_f32 FP8 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)scratch);
        return;
    }
    if (has_bf16_tc) {
        nc_fp8_block32_dequant_bf16(W.fp8, W.e8m0, scratch, W.N, W.K, stream);
        nc_bf16_linear_f32(handle, A, scratch, C, M, W.N, W.K, stream, nullptr);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(scratch);
        __half* a_f16 = w_f16 + total;
        k_fp8_block32_dequant_f16<<<(int)((total + 255) / 256), 256, 0, stream>>>(W.fp8, W.e8m0, w_f16, W.N, W.K);
        int64_t na = (int64_t)M * W.K;
        k_bf16_to_f16<<<(int)((na + 255) / 256), 256, 0, stream>>>(A, a_f16, na);
        cublasSetStream(handle, stream);
        const float alpha = 1.0f, beta = 0.0f;
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, W.N, M, W.K, &alpha,
                     w_f16, CUDA_R_16F, W.K, a_f16, CUDA_R_16F, W.K, &beta,
                     C, CUDA_R_32F, W.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

// ============================================================================
// 4. GDP (Gated Delta Product, Householder-3, 192-block high-occupancy 128x8)
// ============================================================================
__global__ void k_gdp_conv1d_silu(const __nv_bfloat16* __restrict__ in,
                                  __nv_bfloat16* __restrict__ out,
                                  __nv_bfloat16* __restrict__ conv_state,
                                  const __nv_bfloat16* __restrict__ conv_w,
                                  int T, int C,
                                  __nv_bfloat16* __restrict__ conv_hist) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist) {
    k_gdp_conv1d_silu<<<(C + 255) / 256, 256, 0, stream>>>(in, out, conv_state, conv_w, T, C, conv_hist);
}
__global__ void k_gdp_conv1d_silu_qkv(
    const __nv_bfloat16* __restrict__ q_in, __nv_bfloat16* __restrict__ q_out, __nv_bfloat16* __restrict__ q_st, const __nv_bfloat16* __restrict__ q_w, int dq,
    const __nv_bfloat16* __restrict__ k_in, __nv_bfloat16* __restrict__ k_out, __nv_bfloat16* __restrict__ k_st, const __nv_bfloat16* __restrict__ k_w, int dk,
    const __nv_bfloat16* __restrict__ v_in, __nv_bfloat16* __restrict__ v_out, __nv_bfloat16* __restrict__ v_st, const __nv_bfloat16* __restrict__ v_w, int dv,
    int T, __nv_bfloat16* __restrict__ q_hist, __nv_bfloat16* __restrict__ k_hist, __nv_bfloat16* __restrict__ v_hist) {
    int g = blockIdx.x * blockDim.x + threadIdx.x;
    const __nv_bfloat16* in;
    __nv_bfloat16* out;
    __nv_bfloat16* conv_state;
    const __nv_bfloat16* conv_w;
    __nv_bfloat16* conv_hist;
    int c, C;
    if (g < dq) {
        in = q_in; out = q_out; conv_state = q_st; conv_w = q_w; conv_hist = q_hist; c = g; C = dq;
    } else if (g < dq + dk) {
        in = k_in; out = k_out; conv_state = k_st; conv_w = k_w; conv_hist = k_hist; c = g - dq; C = dk;
    } else if (g < dq + dk + dv) {
        in = v_in; out = v_out; conv_state = v_st; conv_w = v_w; conv_hist = v_hist; c = g - dq - dk; C = dv;
    } else {
        return;
    }

    const __nv_bfloat16* w = conv_w + (int64_t)c * 4;
    float w0 = nc_bf16_to_f32_dev(w[0]);
    float w1 = nc_bf16_to_f32_dev(w[1]);
    float w2 = nc_bf16_to_f32_dev(w[2]);
    float w3 = nc_bf16_to_f32_dev(w[3]);

    __nv_bfloat16* st = conv_state + (int64_t)c * 3;
    float s0 = nc_bf16_to_f32_dev(st[0]);
    float s1 = nc_bf16_to_f32_dev(st[1]);
    float s2 = nc_bf16_to_f32_dev(st[2]);

    for (int t = 0; t < T; ++t) {
        float x = nc_bf16_to_f32_dev(in[(int64_t)t * C + c]);
        float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
        if (conv_hist != nullptr) {
            __nv_bfloat16* ht = conv_hist + ((int64_t)t * C + c) * 3;
            ht[0] = nc_f32_to_bf16_dev(s0);
            ht[1] = nc_f32_to_bf16_dev(s1);
            ht[2] = nc_f32_to_bf16_dev(s2);
        }
    }
    st[0] = nc_f32_to_bf16_dev(s0);
    st[1] = nc_f32_to_bf16_dev(s1);
    st[2] = nc_f32_to_bf16_dev(s2);
}

// Prompt chunks: the same convolution cut into segments of kConvSeg tokens that run at once - the carried state is only the last three
// inputs, which every segment but the first reads from the input itself.  Bit-identical to k_gdp_conv1d_silu_qkv.
constexpr int kConvSeg = 64;
struct GdpConvPart { const __nv_bfloat16* in; __nv_bfloat16* out; __nv_bfloat16* state; const __nv_bfloat16* w; int C; int S; };   // S: in's row stride
__global__ void k_gdp_conv_prompt(GdpConvPart q, GdpConvPart k, GdpConvPart v, int T) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    const GdpConvPart* p = &q;
    if (c >= p->C) { c -= p->C; p = &k; }
    if (c >= p->C && p == &k) { c -= p->C; p = &v; }
    if (c >= p->C) return;
    const __nv_bfloat16* in = p->in;
    __nv_bfloat16* out = p->out;
    const int C = p->C, S = p->S, t0 = blockIdx.y * kConvSeg, t1 = min(T, t0 + kConvSeg);
    const __nv_bfloat16* w = p->w + (int64_t)c * 4;
    const float w0 = nc_bf16_to_f32_dev(w[0]), w1 = nc_bf16_to_f32_dev(w[1]), w2 = nc_bf16_to_f32_dev(w[2]), w3 = nc_bf16_to_f32_dev(w[3]);
    const __nv_bfloat16* st = p->state + (int64_t)c * 3;
    auto before = [&](int back) {   // the input 'back' tokens before the segment
        return nc_bf16_to_f32_dev(t0 >= back ? in[(int64_t)(t0 - back) * S + c] : st[3 - back + t0]);
    };
    float s0 = before(3), s1 = before(2), s2 = before(1);
    for (int t = t0; t < t1; ++t) {
        const float x = nc_bf16_to_f32_dev(in[(int64_t)t * S + c]);
        const float y = fmaf(s0, w0, fmaf(s1, w1, fmaf(s2, w2, x * w3)));
        out[(int64_t)t * C + c] = nc_f32_to_bf16_dev(d_silu(y));
        s0 = s1; s1 = s2; s2 = x;
    }
}
__global__ void k_gdp_conv_prompt_state(GdpConvPart q, GdpConvPart k, GdpConvPart v, int T) {   // T >= 3
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    const GdpConvPart* p = &q;
    if (c >= p->C) { c -= p->C; p = &k; }
    if (c >= p->C && p == &k) { c -= p->C; p = &v; }
    if (c >= p->C) return;
    for (int i = 0; i < 3; ++i) p->state[(int64_t)c * 3 + i] = p->in[(int64_t)(T - 3 + i) * p->S + c];
}

void nc_gdp_conv_prompt(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                        const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                        const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                        int T, int in_stride, cudaStream_t stream) {
    const bool s = in_stride > 0;
    const GdpConvPart q{q_in, q_out, q_st, q_w, dq, s ? in_stride : dq}, k{k_in, k_out, k_st, k_w, dk, s ? in_stride : dk},
        v{v_in, v_out, v_st, v_w, dv, s ? in_stride : dv};
    const int nx = (dq + dk + dv + 255) / 256;
    k_gdp_conv_prompt<<<dim3(nx, (T + kConvSeg - 1) / kConvSeg), 256, 0, stream>>>(q, k, v, T);
    k_gdp_conv_prompt_state<<<nx, 256, 0, stream>>>(q, k, v, T);
}

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist, __nv_bfloat16* k_hist, __nv_bfloat16* v_hist) {
    int tot = dq + dk + dv;
    k_gdp_conv1d_silu_qkv<<<(tot + 255) / 256, 256, 0, stream>>>(
        q_in, q_out, q_st, q_w, dq,
        k_in, k_out, k_st, k_w, dk,
        v_in, v_out, v_st, v_w, dv,
        T, q_hist, k_hist, v_hist);
}


// High-occupancy register-resident GDP recurrence (dv_tile=8 -> 192 blocks Nano / 320 Flash, 2x SM wave balance, ~36 regs, 0 spills!)
__global__ void k_gdp_recurrence_128x8(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128]
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {

    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * 8;
    const int dk      = threadIdx.x; // 0..127
    const int lane    = dk & 31;
    const int wid     = dk >> 5;     // 0..3

    __shared__ float s_red[8][4];
    __shared__ float s_norm[4];
    __shared__ float s_v[8];

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        s[r] = head_state[(int64_t)(dv_base + r) * 128 + dk];
    }

    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        float d_in = nc_bf16_to_f32_dev(decay_raw[(int64_t)t * H + h]) + bias_h;
        float g_log = fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound);
        float decay_f = expf(g_log);
        #pragma unroll
        for (int r = 0; r < 8; ++r) s[r] *= decay_f;

        for (int hh = 0; hh < n_hh; ++hh) {
            const int64_t kh_idx = hh_outer
                ? (((int64_t)t * n_hh + hh) * H + h)
                : ((((int64_t)t * H + h) * n_hh) + hh);
            float kv_val = nc_bf16_to_f32_dev(k[kh_idx * 128 + dk]);
            float ksq = warp_reduce_sum(kv_val * kv_val);
            if (lane == 0) s_norm[wid] = ksq;
            if (dk < 8) {
                s_v[dk] = nc_bf16_to_f32_dev(v[kh_idx * 64 + dv_base + dk]);
            }
            __syncthreads();
            float k_hat = kv_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f);

            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float p = warp_reduce_sum(s[r] * k_hat);
                if (lane == 0) s_red[r][wid] = p;
            }
            __syncthreads();

            float beta_f = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[kh_idx]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float kv_mem = s_red[r][0] + s_red[r][1] + s_red[r][2] + s_red[r][3];
                float delta  = (s_v[r] - kv_mem) * beta_f;
                s[r] = fmaf(delta, k_hat, s[r]);
            }
            __syncthreads();
        }

        float q_val = nc_bf16_to_f32_dev(q[((int64_t)t * H + h) * 128 + dk]);
        float qsq = warp_reduce_sum(q_val * q_val);
        if (lane == 0) s_norm[wid] = qsq;
        __syncthreads();
        float q_hat = q_val * rsqrtf(s_norm[0] + s_norm[1] + s_norm[2] + s_norm[3] + 1e-6f) * q_scale;

        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float p = warp_reduce_sum(s[r] * q_hat);
            if (lane == 0) s_red[r][wid] = p;
        }
        __syncthreads();
        if (dk < 8) {
            float o_val = s_red[dk][0] + s_red[dk][1] + s_red[dk][2] + s_red[dk][3];
            out[((int64_t)t * H + h) * 64 + dv_base + dk] = nc_f32_to_bf16_dev(o_val);
        }
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) hist_h[(int64_t)(dv_base + r) * 128 + dk] = s[r];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        head_state[(int64_t)(dv_base + r) * 128 + dk] = s[r];
    }
}

// Sum over a wave of 32 without the LDS crossbar (__shfl_xor is ds_bpermute on AMD, tens of cycles each): DPP row_xmask
// inside each row of 16 lanes, then permlanex16 across the two rows (gfx12). Every lane gets the sum; the partial sums are
// those of warp_reduce_sum in another order.
__device__ __forceinline__ float wave32_sum_fast(float v) {
#if defined(STRATA_USE_HIP) && defined(__GFX12__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, false));   // row_xmask:1
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, false));   // row_xmask:2
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, false));   // row_xmask:4
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, false));   // row_xmask:8
    v += __uint_as_float(__builtin_amdgcn_permlanex16(__float_as_uint(v), __float_as_uint(v), 0x76543210u, 0xfedcba98u,
                                                      false, false));                                  // lane ^ 16
    return v;
#else
    return warp_reduce_sum(v);
#endif
}

// Prompt chunks: a token's scalars - the decay, the 3 betas, the inverse norms of the 3 keys and of the query (kGdpScalars floats per token
// and head) - for all tokens at the same time, ahead of the recurrence (k_gdp_recurrence_block).
template <int NHH>
__global__ void __launch_bounds__(256) k_gdp_prompt_scalars(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                                           const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
                                                           const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                           float* __restrict__ out, int H, float decay_lower_bound, bool neg_exp_a_prebaked, bool hh_outer,
                                                           int decay_stride, int beta_stride, int n) {   // strides: elements per token; n tokens x heads
    static_assert(2 + 2 * NHH == kGdpScalars, "decay, NHH betas, NHH key norms, query norm");
    const int64_t th = blockIdx.x * 8 + (threadIdx.x >> 5);                     // a wave each
    if (th >= n) return;
    const int lane = threadIdx.x & 31, h = (int)(th % H);
    const int64_t t = th / H;
    auto inv_norm = [&](const __nv_bfloat16* v) {
        const uint2 u = *reinterpret_cast<const uint2*>(v + lane * 4);
        const float2 a = nc_bf162_to_f32x2_dev(u.x), b = nc_bf162_to_f32x2_dev(u.y);
        return rsqrtf(wave32_sum_fast(a.x * a.x + a.y * a.y + b.x * b.x + b.y * b.y) + 1e-6f);
    };
    float r[kGdpScalars];
    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float d_in = nc_bf16_to_f32_dev(decay_raw[t * decay_stride + h]) + dt_bias[h];
    r[0] = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
    #pragma unroll
    for (int hh = 0; hh < NHH; ++hh) {
        const int64_t kh_idx = hh_outer ? ((t * NHH + hh) * H + h) : (th * NHH + hh);
        r[1 + hh] = d_sigmoid(nc_bf16_to_f32_dev(beta_raw[t * beta_stride + (hh_outer ? hh * H + h : h * NHH + hh)]));
        r[1 + NHH + hh] = inv_norm(k + kh_idx * 128);
    }
    r[1 + 2 * NHH] = inv_norm(q + th * 128) * rsqrtf(128.0f);
    if (lane < kGdpScalars) out[th * kGdpScalars + lane] = r[lane];
}

// One wave per (head, R state rows): lane l owns the key dims 4l..4l+3 of every row, so each dot product over the 128 key dims
// is the lane's own 4 products plus one butterfly over the wave - no shared memory, no block barrier. The tokens stay
// strictly sequential (the recurrence); the next token's inputs load while this one computes. Same arithmetic as
// k_gdp_recurrence_128x8 except the summation order of those dot products (rounding-level differences).
template <int R, int NHH>
__global__ void __launch_bounds__(32) k_gdp_recurrence_w32(
    const __nv_bfloat16* __restrict__ q,          // [T, H, 128]
    const __nv_bfloat16* __restrict__ k,          // [T, H, n_hh, 128] (hh_outer: [T, n_hh, H, 128])
    const __nv_bfloat16* __restrict__ v,          // [T, H, n_hh, 64]
    const __nv_bfloat16* __restrict__ decay_raw,  // [T, H]
    const __nv_bfloat16* __restrict__ beta_raw,   // [T, H, n_hh]
    const float* __restrict__ A_log,              // [H]
    const float* __restrict__ dt_bias,            // [H]
    float* __restrict__ ssm_state,                // [H, 64, 128]
    __nv_bfloat16* __restrict__ out,              // [T, H, 64]
    int T, int H, int n_hh, float decay_lower_bound,
    float* __restrict__ ssm_hist, bool neg_exp_a_prebaked, bool hh_outer) {
    static_assert(R % 4 == 0, "rows come in groups of 4 (one 8-byte load of v each)");
    (void)n_hh;                           // == NHH: a compile-time count keeps the per-step arrays in registers
    const int h       = blockIdx.x;
    const int dv_base = blockIdx.y * R;
    const int lane    = threadIdx.x;      // key dims 4 * lane .. 4 * lane + 3

    float* head_state = ssm_state + (int64_t)h * 64 * 128;
    float s[R][4];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const float4 st = *reinterpret_cast<const float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4);
        s[r][0] = st.x; s[r][1] = st.y; s[r][2] = st.z; s[r][3] = st.w;
    }
    const float neg_exp_a = neg_exp_a_prebaked ? A_log[h] : -expf(A_log[h]);
    const float bias_h    = dt_bias[h];
    const float q_scale   = rsqrtf(128.0f);

    // one token's inputs, raw: loaded a token ahead
    struct In { __nv_bfloat16 dec; uint2 kq[NHH]; uint2 vv[NHH][R / 4]; __nv_bfloat16 beta[NHH]; uint2 qq; };
    auto load_in = [&](int t, In& in) {
        in.dec = decay_raw[(int64_t)t * H + h];
        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            const int64_t kh_idx = hh_outer ? (((int64_t)t * NHH + hh) * H + h) : ((((int64_t)t * H + h) * NHH) + hh);
            in.kq[hh] = *reinterpret_cast<const uint2*>(k + kh_idx * 128 + lane * 4);
            #pragma unroll
            for (int j = 0; j < R / 4; ++j) in.vv[hh][j] = *reinterpret_cast<const uint2*>(v + kh_idx * 64 + dv_base + 4 * j);
            in.beta[hh] = beta_raw[kh_idx];
        }
        in.qq = *reinterpret_cast<const uint2*>(q + ((int64_t)t * H + h) * 128 + lane * 4);
    };
    auto f4 = [](uint2 u, float f[4]) {
        const float2 a = nc_bf162_to_f32x2_dev(u.x);
        const float2 b = nc_bf162_to_f32x2_dev(u.y);
        f[0] = a.x; f[1] = a.y; f[2] = b.x; f[3] = b.y;
    };

    In cur, nxt;
    if (T > 0) load_in(0, cur);
    for (int t = 0; t < T; ++t) {
        if (t + 1 < T) load_in(t + 1, nxt);

        const float d_in = nc_bf16_to_f32_dev(cur.dec) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * d_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) s[r][i] *= decay_f;
        }

        #pragma unroll
        for (int hh = 0; hh < NHH; ++hh) {
            float kf[4];
            f4(cur.kq[hh], kf);
            float vr[R];
            #pragma unroll
            for (int j = 0; j < R / 4; ++j) f4(cur.vv[hh][j], vr + 4 * j);
            const float beta_f = d_sigmoid(nc_bf16_to_f32_dev(cur.beta[hh]));
            const float ksq = wave32_sum_fast(kf[0] * kf[0] + kf[1] * kf[1] + kf[2] * kf[2] + kf[3] * kf[3]);
            const float kinv = rsqrtf(ksq + 1e-6f);
            float kh[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) kh[i] = kf[i] * kinv;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float kv_mem = wave32_sum_fast(s[r][0] * kh[0] + s[r][1] * kh[1] + s[r][2] * kh[2] + s[r][3] * kh[3]);
                const float delta = (vr[r] - kv_mem) * beta_f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) s[r][i] = fmaf(delta, kh[i], s[r][i]);
            }
        }

        float qf[4];
        f4(cur.qq, qf);
        const float qsq = wave32_sum_fast(qf[0] * qf[0] + qf[1] * qf[1] + qf[2] * qf[2] + qf[3] * qf[3]);
        const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
        float qh[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) qh[i] = qf[i] * qinv;
        float o_mine = 0.0f;   // lane r keeps row r's output
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float o = wave32_sum_fast(s[r][0] * qh[0] + s[r][1] * qh[1] + s[r][2] * qh[2] + s[r][3] * qh[3]);
            if (lane == r) o_mine = o;
        }
        if (lane < R) out[((int64_t)t * H + h) * 64 + dv_base + lane] = nc_f32_to_bf16_dev(o_mine);
        if (ssm_hist != nullptr) {
            float* hist_h = ssm_hist + ((int64_t)t * H + h) * 64 * 128;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                *reinterpret_cast<float4*>(hist_h + (int64_t)(dv_base + r) * 128 + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
            }
        }
        cur = nxt;
    }
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        *reinterpret_cast<float4*>(head_state + (int64_t)(dv_base + r) * 128 + lane * 4) = make_float4(s[r][0], s[r][1], s[r][2], s[r][3]);
    }
}

#if defined(STRATA_USE_HIP)
// Prompt chunks: the recurrence kBlk tokens at a time.  With S0 the state before a block, k_j its 3 kBlk normalized keys, q_t its queries and D the
// product of the decays so far, the state after key j is S = D S0 + sum e_i k_i^T, where e_i only depends on the products S0 k and k_i . k_j:
//   P = S0 [K Q]^T, G = K [K Q]^T    WMMA; keys and queries are BF16, S0 goes in as three BF16 parts (exact);
//   e and the outputs                a forward substitution over G per state row, scalar fp32 (GdpSolve);
//   S = D S0 + e K                   WMMA, e in three parts.
// The same numbers as the token-by-token kernel, summed in another order (nc_unit_test: test_gdp_prompt, both against fp64).
// One block = one head, 10 waves: waves 0..7 hold the state (wave w: rows 16 (w & 3) .. + 15, key dims 64 (w >> 2) .. + 63) and do the
// matrix products, waves 8 and 9 the substitution (one state row per lane).
constexpr int kBlk = 8, kBlkKeys = 3 * kBlk, kBlkCols = 4 * kBlk;   // columns: the keys, then the queries

// Everything indexed by a template argument, so that a[] and g[] live in registers.
struct GdpSolve {
    static constexpr int AHEAD = 3;
    float a[kBlkCols], dec[kBlk];               // a[c]: S k_c or S q_c of this row for the state so far; from key j's turn on, a[j] is e_j
    float4 g[kBlkKeys], u[kBlk], z[kBlk];       // rows of G (this lane's 4 columns) and k_gdp_prompt_scalars, loaded AHEAD tokens early
    const float (*s_g)[kBlkCols][kBlkCols];
    const float (*s_sc)[kGdpScalars];
    const uint16_t* v;
    __nv_bfloat16* out;
    int64_t out_stride;
    int col0, n_tok;

    template <int C, int E> __device__ __forceinline__ void decay(float d) {
        if constexpr (C < E) { a[C] *= d; decay<C + 1, E>(d); }
    }
    template <int J, int C, int E> __device__ __forceinline__ void add(float e) {        // a[c] += G[j][c] e for c = C .. E - 1
        if constexpr (C < E) {
            const float gv = (C & 3) == 0 ? g[J].x : (C & 3) == 1 ? g[J].y : (C & 3) == 2 ? g[J].z : g[J].w;
#if defined(__GFX12__)
            // the multiply-add broadcasts G[j][c] from lane c / 4 itself; volatile: done here, not when a[c] is needed, or g[] would pile up
            asm volatile("v_fmac_f32_dpp %0, %1, %2 row_share:%3 row_mask:0xf bank_mask:0xf" : "+v"(a[C]) : "v"(gv), "v"(e), "n"(C >> 2));
#else
            a[C] = fmaf(__shfl_sync(0xFFFFFFFFu, gv, C >> 2), e, a[C]);
#endif
            add<J, C + 1, E>(e);
        }
    }
    template <int T_> __device__ __forceinline__ void load() {
        if constexpr (T_ < kBlk) {
            u[T_] = *reinterpret_cast<const float4*>(&s_sc[T_][0]);
            z[T_] = *reinterpret_cast<const float4*>(&s_sc[T_][4]);
            #pragma unroll
            for (int j = 3 * T_; j < 3 * T_ + 3; ++j) {
                const float4 x = *reinterpret_cast<const float4*>(&s_g[0][j][col0]), y = *reinterpret_cast<const float4*>(&s_g[1][j][col0]);
                g[j] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
            }
        }
    }
    template <int J> __device__ __forceinline__ void key() {
        constexpr int t = J / 3, hh = J % 3;
        const float beta = hh == 0 ? u[t].y : hh == 1 ? u[t].z : u[t].w, kinv = hh == 0 ? z[t].x : hh == 1 ? z[t].y : z[t].z;
        const float e = (__uint_as_float((uint32_t)v[J] << 16) - a[J] * kinv) * (beta * kinv);
        a[J] = e;
        add<J, J + 1, kBlkKeys>(e);
        add<J, kBlkKeys + t, kBlkCols>(e);
    }
    template <int T_> __device__ __forceinline__ void token() {
        if constexpr (T_ < kBlk) {
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
            load<T_ + AHEAD>();
            dec[T_] = u[T_].x;
            decay<3 * T_, kBlkKeys>(u[T_].x);
            decay<kBlkKeys + T_, kBlkCols>(u[T_].x);
            key<3 * T_>(); key<3 * T_ + 1>(); key<3 * T_ + 2>();
            if (T_ < n_tok) out[T_ * out_stride] = nc_f32_to_bf16_dev(a[kBlkKeys + T_] * z[T_].w);
            token<T_ + 1>();
        }
    }
    template <int T_> __device__ __forceinline__ float finish(float d) {     // e_j times the decays after its token; returns D
        if constexpr (T_ >= 0) { a[3 * T_] *= d; a[3 * T_ + 1] *= d; a[3 * T_ + 2] *= d; return finish<T_ - 1>(d * dec[T_]); }
        else return d;
    }
};

__global__ void __launch_bounds__(320) k_gdp_recurrence_block(const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
                                                              const __nv_bfloat16* __restrict__ v, const float* __restrict__ scalars,
                                                              float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, int T, int H, bool hh_outer) {
#if defined(__GFX12__)
    using namespace rdna4;
    static_assert(kBlkCols == 32, "two 16-column tiles: keys 0..15 | keys 16..23, queries");
    const int h = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int rt = w & 3, dh = w >> 2;                          // waves 0..7: state row tile, half of the key dims
    __shared__ float s_sc[kBlk][kGdpScalars];
    __shared__ __align__(32) float s_p[2][kBlkCols][64];        // [dim half][column][state row]; the two halves add up to P
    __shared__ __align__(32) float s_g[2][kBlkCols][kBlkCols];  // [dim half][key][column]
    __shared__ __align__(32) float s_e[64][kBlkCols];           // [state row][key]
    __shared__ __align__(16) short s_k[kBlkCols][136];          // keys, 8 more than the dims: the rows a fragment reads spread over the banks
    __shared__ float s_d;
    const int64_t ktok = (int64_t)3 * H * 128, vtok = (int64_t)3 * H * 64, khh = (hh_outer ? H : 1) * 128, vhh = (hh_outer ? H : 1) * 64;
    const __nv_bfloat16* k0 = k + h * (hh_outer ? 1 : 3) * 128;
    const __nv_bfloat16* q0 = q + h * 128;

    if (w >= 8) {
        const int row = tid - 256;
        const uint16_t* v0 = reinterpret_cast<const uint16_t*>(v) + h * (hh_outer ? 1 : 3) * 64 + row;
        uint16_t next[kBlkKeys];
        auto load_v = [&](int b0) {
            #pragma unroll
            for (int t = 0; t < kBlk; ++t) {
                const uint16_t* p = v0 + min(b0 + t, T - 1) * vtok;
                next[3 * t] = p[0]; next[3 * t + 1] = p[vhh]; next[3 * t + 2] = p[2 * vhh];
            }
        };
        load_v(0);
        #pragma unroll 1
        for (int b0 = 0; b0 < T; b0 += kBlk) {
            uint16_t cur[kBlkKeys];
            #pragma unroll
            for (int j = 0; j < kBlkKeys; ++j) cur[j] = next[j];
            load_v(b0 + kBlk);
            __syncthreads();                                    // P, G and the scalars are there
            GdpSolve f;
            f.s_g = s_g; f.s_sc = s_sc; f.v = cur; f.col0 = (4 * l16) & (kBlkCols - 1); f.n_tok = T - b0;
            f.out = out + ((int64_t)b0 * H + h) * 64 + row; f.out_stride = (int64_t)H * 64;
            #pragma unroll
            for (int c = 0; c < kBlkCols; ++c) f.a[c] = s_p[0][c][row] + s_p[1][c][row];
            f.load<0>(); f.load<1>(); f.load<2>();
            f.token<0>();
            const float D = f.finish<kBlk - 1>(1.0f);
            #pragma unroll
            for (int j = 0; j < kBlkCols; j += 4)
                *reinterpret_cast<float4*>(&s_e[row][j]) = (j < kBlkKeys) ? make_float4(f.a[j], f.a[j + 1], f.a[j + 2], f.a[j + 3]) : make_float4(0.f, 0.f, 0.f, 0.f);
            if (row == 0) s_d = D;
            __syncthreads();                                    // e and D are there
            __syncthreads();                                    // and used
        }
        return;
    }

    float* st = ssm_state + ((int64_t)h * 64 + 16 * rt + l16) * 128 + 64 * dh + 8 * half;
    f8_t s[4];                                                  // state row 16 rt + l16, dims 64 dh + 16 ks + 8 half ..
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) s[ks] = *reinterpret_cast<const f8_t*>(st + 16 * ks);
    b8_t x[2][4];                                               // column 16 ct + l16, the same dims
    auto load_x = [&](int b0) {
        #pragma unroll
        for (int ct = 0; ct < 2; ++ct) {
            const int c = 16 * ct + l16;
            const int64_t t = min(b0 + (c < kBlkKeys ? c / 3 : c - kBlkKeys), T - 1);
            const __nv_bfloat16* p = (c < kBlkKeys ? k0 + t * ktok + (c % 3) * khh : q0 + t * H * 128) + 64 * dh + 8 * half;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) x[ct][ks] = *reinterpret_cast<const b8_t*>(p + 16 * ks);
        }
    };
    auto load_scalar = [&](int b0) {                            // a token past the end changes nothing: decay 1, the rest 0
        const int t = b0 + tid / kGdpScalars, i = tid % kGdpScalars;
        return (tid < kBlk * kGdpScalars && t < T) ? scalars[((int64_t)t * H + h) * kGdpScalars + i] : (i == 0 ? 1.0f : 0.0f);
    };
    load_x(0);
    float sc = load_scalar(0);
    #pragma unroll 1
    for (int b0 = 0; b0 < T; b0 += kBlk) {
        if (tid < kBlk * kGdpScalars) s_sc[tid / kGdpScalars][tid % kGdpScalars] = sc;
        sc = load_scalar(b0 + kBlk);
        if (rt < 2) {
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) *reinterpret_cast<b8_t*>(&s_k[16 * rt + l16][64 * dh + 16 * ks + 8 * half]) = (rt == 0) ? x[0][ks] : x[1][ks];
        }
        f8_t p0 = kZero8, p1 = kZero8, g = kZero8;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            b8_t a[3];
            d_split3(s[ks], a);
            #pragma unroll
            for (int m = 0; m < 3; ++m) { p0 = d_wmma(a[m], x[0][ks], p0); p1 = d_wmma(a[m], x[1][ks], p1); }
            // G's tiles (keys, columns): wave rt = 0: (0, 0), 1: (0, 1), 2: (1, 1); selected per operand - with one branch per tile clang 6.4 mixed them up
            g = d_wmma(rt == 0 ? x[0][ks] : x[1][ks], rt <= 1 ? x[0][ks] : x[1][ks], g);
        }
        *reinterpret_cast<f8_t*>(&s_p[dh][l16][16 * rt + 8 * half]) = p0;
        *reinterpret_cast<f8_t*>(&s_p[dh][16 + l16][16 * rt + 8 * half]) = p1;
        if (rt < 3) *reinterpret_cast<f8_t*>(&s_g[dh][(rt == 2 ? 16 : 0) + l16][(rt == 0 ? 0 : 16) + 8 * half]) = g;
        __syncthreads();
        load_x(b0 + kBlk);
        __syncthreads();
        const float D = s_d;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) s[ks] *= D;
        #pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            b8_t e[3];
            d_split3(*reinterpret_cast<const f8_t*>(&s_e[16 * rt + l16][16 * jt + 8 * half]), e);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                b8_t kt;                                        // dim 64 dh + 16 ks + l16, keys 16 jt + 8 half + i
                #pragma unroll
                for (int i = 0; i < 8; ++i) kt[i] = s_k[16 * jt + 8 * half + i][64 * dh + 16 * ks + l16];
                #pragma unroll
                for (int m = 0; m < 3; ++m) s[ks] = d_wmma(kt, e[m], s[ks]);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) *reinterpret_cast<f8_t*>(st + 16 * ks) = s[ks];
#else
    (void)q; (void)k; (void)v; (void)scalars; (void)ssm_state; (void)out; (void)T; (void)H; (void)hh_outer;
    __builtin_trap();                                           // chosen on RDNA4 only (nc_gdp_recurrence)
#endif
}
#endif  // STRATA_USE_HIP

// NC_GDP_KERNEL=block|wave picks the recurrence kernel: the 4-wave block one or one wave per 4 state rows (default on gfx12);
// impl >= 0 overrides it (unit tests).
static int nc_gdp_kernel_choice() {
    static int choice = -1;
    if (choice < 0) {
        const char* e = std::getenv("NC_GDP_KERNEL");
#if defined(STRATA_USE_HIP)
        const int dflt = nc_grouped_mxfp4_tc_supported(0) ? 1 : 0;   // measured on RDNA4 (gfx12) only
#else
        const int dflt = 0;
#endif
        choice = (e && std::strcmp(e, "block") == 0) ? 0 : ((e && std::strcmp(e, "wave") == 0) ? 1 : dflt);
        if (e && std::strcmp(e, "block") != 0 && std::strcmp(e, "wave") != 0) {
            std::fprintf(stderr, "[nc] NC_GDP_KERNEL=%s: expected block or wave; using the default\n", e);
        }
    }
    return choice;
}

bool nc_gdp_prompt_kernels(int dk, int dv, int n_hh) {
#if defined(STRATA_USE_HIP)
    return dk == 128 && dv == 64 && n_hh == 3 && nc_grouped_mxfp4_tc_supported(0) && nc_gdp_kernel_choice() == 1;
#else
    (void)dk; (void)dv; (void)n_hh;
    return false;
#endif
}

void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist, bool neg_exp_a_prebaked, bool hh_outer, int impl, float* scalars, int raw_stride) {
    const int choice = (impl >= 0) ? impl : nc_gdp_kernel_choice();
    if (dk == 128 && dv == 64 && n_hh == 3 && choice == 1) {
#if defined(STRATA_USE_HIP)
        if (scalars != nullptr && ssm_hist == nullptr) {
            k_gdp_prompt_scalars<3><<<(T * n_heads + 7) / 8, 256, 0, stream>>>(q, k, decay_raw, beta_raw, A_log, dt_bias, scalars, n_heads,
                                                                    decay_lower_bound, neg_exp_a_prebaked, hh_outer,
                                                                    raw_stride > 0 ? raw_stride : n_heads, raw_stride > 0 ? raw_stride : n_heads * 3, T * n_heads);
            k_gdp_recurrence_block<<<n_heads, 320, 0, stream>>>(q, k, v, scalars, ssm_state, out, T, n_heads, hh_outer);
            return;
        }
#endif
        k_gdp_recurrence_w32<4, 3><<<dim3(n_heads, dv / 4), 32, 0, stream>>>(
            q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
            decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
        return;
    }
    dim3 grid(n_heads, dv / 8);
    k_gdp_recurrence_128x8<<<grid, 128, 0, stream>>>(
        q, k, v, decay_raw, beta_raw, A_log, dt_bias, ssm_state, out, T, n_heads, n_hh,
        decay_lower_bound, ssm_hist, neg_exp_a_prebaked, hh_outer);
}

__global__ void k_gdp_o_norm_gated(const __nv_bfloat16* __restrict__ x,
                                   const __nv_bfloat16* __restrict__ z,
                                   const __nv_bfloat16* __restrict__ w,
                                   __nv_bfloat16* __restrict__ out,
                                   int n_heads, int dv, float eps, int z_stride,
                                   uint8_t* __restrict__ out_act_q8, int K_tot, size_t cs, size_t dsz) {
    int th  = blockIdx.x;
    int t   = th / n_heads;
    int h   = th % n_heads;
    int tid = threadIdx.x; // 0..63

    __shared__ float s_w[2];
    int64_t idx = (int64_t)th * dv + tid;
    float g = nc_bf16_to_f32_dev(x[idx]) * d_silu(nc_bf16_to_f32_dev(z[(int64_t)t * z_stride + h * dv + tid]));
    float sq = warp_reduce_sum(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((s_w[0] + s_w[1]) / (float)dv + eps);
    float wt = nc_bf16_to_f32_dev(w[(int64_t)h * dv + tid]);
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g * inv_rms * wt);
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        const int col = h * dv + tid;
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), col >> 5, tid & 31,
                              out_act_q8 + (size_t)t * cs, K_tot, dsz);
    }
}

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8, int z_stride) {
    const int K_tot = n_heads * head_v_dim;
    const bool fuse_q8 = (out_act_q8 != nullptr && T <= 6 && (head_v_dim & 31) == 0);
    k_gdp_o_norm_gated<<<T * n_heads, head_v_dim, 0, stream>>>(
        x, z, w, out, n_heads, head_v_dim, eps, z_stride > 0 ? z_stride : K_tot,
        fuse_q8 ? out_act_q8 : nullptr, K_tot,
        fuse_q8 ? nc_act_img_col_bytes(K_tot) : 0, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 5. DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, KV=1, D=256)
// ============================================================================
__global__ void k_kv_cache_append(const __nv_bfloat16* __restrict__ k,
                                  const __nv_bfloat16* __restrict__ v,
                                  __nv_bfloat16* __restrict__ k_cache,
                                  __nv_bfloat16* __restrict__ v_cache,
                                  int pos_start, int T, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    int64_t dst = (int64_t)(pos_start + t) * D + d;
    k_cache[dst] = k[idx];
    v_cache[dst] = v[idx];
}

__global__ void k_kv_cache_append_q8_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 34) + blk * 34;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float amax = fabsf(xf);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float d  = amax * (1.0f / 127.0f);
        const float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(xf * id);
        q = max(-127, min(127, q));
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        dst[2 + lane] = static_cast<uint8_t>(static_cast<int8_t>(q));
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

__global__ void k_kv_cache_append_q4_0(const __nv_bfloat16* __restrict__ k,
                                        const __nv_bfloat16* __restrict__ v,
                                        uint8_t* __restrict__ k_cache,
                                        uint8_t* __restrict__ v_cache,
                                        int pos_start, int T, int D) {
    const int64_t b = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int blocks_per_tok = D >> 5;
    const int64_t total_blocks = (int64_t)T * blocks_per_tok;
    if (b >= total_blocks) return;

    const int lane = threadIdx.x & 31;
    const int t    = (int)(b / blocks_per_tok);
    const int blk  = (int)(b % blocks_per_tok);
    const int64_t src_idx = (int64_t)t * D + blk * 32 + lane;
    const int64_t dst_off = (int64_t)(pos_start + t) * (blocks_per_tok * 18) + blk * 18;

    auto quant_one = [&](const __nv_bfloat16* src, uint8_t* cache) {
        const float xf = nc_bf16_to_f32_dev(src[src_idx]);
        float vmax = xf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float o = __shfl_xor_sync(0xffffffffu, vmax, off);
            if (fabsf(o) > fabsf(vmax) || (fabsf(o) == fabsf(vmax) && o > vmax)) vmax = o;
        }
        const float d  = vmax * (-0.125f);
        const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
        int xi = __float2int_rn(xf * id + 8.0f);
        xi = max(0, min(15, xi));
        const int xi_hi = __shfl_down_sync(0xffffffffu, xi, 16);
        uint8_t* dst = cache + dst_off;
        if (lane == 0) {
            *reinterpret_cast<uint16_t*>(dst) = __half_as_ushort(__float2half(d));
        }
        if (lane < 16) {
            dst[2 + lane] = static_cast<uint8_t>((xi & 0xF) | ((xi_hi & 0xF) << 4));
        }
    };

    quant_one(k, k_cache);
    quant_one(v, v_cache);
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type) {
    if (T <= 0) return;
    if (kv_type == NcKvType::BF16) {
        int64_t total = (int64_t)T * head_dim;
        k_kv_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
            k, v, static_cast<__nv_bfloat16*>(k_cache), static_cast<__nv_bfloat16*>(v_cache),
            pos_start, T, head_dim);
    } else if (kv_type == NcKvType::Q8_0) {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q8_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    } else {
        int64_t total_blocks = (int64_t)T * (head_dim >> 5);
        k_kv_cache_append_q4_0<<<(int)((total_blocks + 7) / 8), 256, 0, stream>>>(
            k, v, static_cast<uint8_t*>(k_cache), static_cast<uint8_t*>(v_cache),
            pos_start, T, head_dim);
    }
}

__global__ void k_idx_k_cache_append(const __nv_bfloat16* __restrict__ k_idx,
                                     __nv_bfloat16* __restrict__ idx_k_cache,
                                     int pos_start, int T, int D) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * D;
    if (idx >= total) return;
    int t = (int)(idx / D);
    int d = (int)(idx % D);
    idx_k_cache[(int64_t)(pos_start + t) * D + d] = k_idx[idx];
}

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream) {
    int64_t total = (int64_t)T * idx_dim;
    k_idx_k_cache_append<<<(int)((total + 255) / 256), 256, 0, stream>>>(
        k_idx, idx_k_cache, pos_start, T, idx_dim);
}

// Vectorized 128-bit LDG.E.128 DSA Lightning Indexer scorer (8 keys/block, shared Q_idx, ~850 GB/s at 256K!)
__global__ void __launch_bounds__(128, 4)
k_dsa_indexer_scores_vec(const __nv_bfloat16* __restrict__ q_idx,
                         const __nv_bfloat16* __restrict__ w_idx,
                         const __nv_bfloat16* __restrict__ idx_k_cache,
                         float* __restrict__ scores,
                         int pos_start, int score_stride, int idx_heads, float w_scale) {
    const int t = blockIdx.y;
    const int q_pos = pos_start + t;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7 (8 keys per 128-thread block)
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[8][16];
    __shared__ float s_w[8];

    const __nv_bfloat16* q_tok = q_idx + (int64_t)t * idx_heads * 128;
    const __nv_bfloat16* w_tok = w_idx + (int64_t)t * idx_heads;
    const int nq_vecs = idx_heads * 16;
    if (tid < nq_vecs) {
        const int h = tid >> 4;
        const int v = tid & 15;
        s_q[h][v] = __ldg(reinterpret_cast<const uint4*>(q_tok + (int64_t)h * 128) + v);
    }
    if (tid < idx_heads) {
        s_w[tid] = nc_bf16_to_f32_dev(w_tok[tid]) * w_scale;
    }
    __syncthreads();

    const int j = blockIdx.x * 8 + hw;
    const bool valid = (j <= q_pos);
    const uint4 kb = valid
        ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
        : make_uint4(0u, 0u, 0u, 0u);
    const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
    const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
    const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
    const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);

    float total = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const uint4 qb = s_q[h][slane];
        const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
        const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
        const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
        const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
        float dot = q01.x * k01.x + q01.y * k01.y
                  + q23.x * k23.x + q23.y * k23.y
                  + q45.x * k45.x + q45.y * k45.y
                  + q67.x * k67.x + q67.y * k67.y;
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
        if (slane == 0) {
            total = fmaf(s_w[h], fmaxf(0.0f, dot), total);
        }
    }
    if (valid && slane == 0) {
        scores[(int64_t)t * score_stride + j] = total;
    }
}

#if defined(STRATA_USE_HIP)
// Tiled scalar scorer for HIP: prompt chunks with NC_IDX_KERNEL=scalar, and AMD targets without the RDNA4 scorers below.
// k_dsa_indexer_scores_vec reads every key
// once per query: a chunk of T queries over a long context reads the key cache T times (at 500K that is ~128 MB per query
// and per indexed layer).  Here a block keeps kIdxTileQ queries in LDS and walks kIdxTileKeyGroups groups of 8 keys, so each
// key is read once per kIdxTileQ queries.  The value of every (query, key) is computed with the same per-lane expression,
// the same butterfly and the same head order as k_dsa_indexer_scores_vec, so the scores are bit-identical to it
// (nc_unit_test: test_dsa_indexer_tiled_bitwise).
constexpr int kIdxTileQ = 8;
constexpr int kIdxTileHeads = 4;                          // the model's indexer heads; more fall back to the per-query kernel
constexpr int kIdxTileKeyGroups = 8;                      // 8 groups x 8 keys = 64 keys per block
constexpr int kIdxTileKeys = 8 * kIdxTileKeyGroups;

__global__ void __launch_bounds__(128)
k_dsa_indexer_scores_tiled(const __nv_bfloat16* __restrict__ q_idx,
                           const __nv_bfloat16* __restrict__ w_idx,
                           const __nv_bfloat16* __restrict__ idx_k_cache,
                           float* __restrict__ scores,
                           int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
    const int t0 = blockIdx.y * kIdxTileQ;
    const int tid = threadIdx.x;
    const int hw = tid >> 4;     // 0..7: the key of the group
    const int slane = tid & 15;  // 0..15 (16 lanes x 8 BF16s = 128 dims)

    __shared__ uint4 s_q[kIdxTileQ][kIdxTileHeads][16];   // 8 KB: queries of the tile
    __shared__ float s_w[kIdxTileQ][kIdxTileHeads];

    const int nq_vecs = idx_heads * 16;
    for (int i = tid; i < kIdxTileQ * nq_vecs; i += 128) {
        const int qi = i / nq_vecs;
        const int r = i - qi * nq_vecs;
        const int t = t0 + qi;
        s_q[qi][r >> 4][r & 15] = (t < T)
            ? __ldg(reinterpret_cast<const uint4*>(q_idx + ((int64_t)t * idx_heads + (r >> 4)) * 128) + (r & 15))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < kIdxTileQ * idx_heads; i += 128) {
        const int qi = i / idx_heads;
        const int h = i - qi * idx_heads;
        const int t = t0 + qi;
        s_w[qi][h] = (t < T) ? nc_bf16_to_f32_dev(w_idx[(int64_t)t * idx_heads + h]) * w_scale : 0.0f;
    }
    __syncthreads();

    const int n_q = (T - t0 < kIdxTileQ) ? (T - t0) : kIdxTileQ;  // uniform over the block
    for (int g = 0; g < kIdxTileKeyGroups; ++g) {
        const int j = blockIdx.x * kIdxTileKeys + g * 8 + hw;
        const uint4 kb = (j < score_stride)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + slane)
            : make_uint4(0u, 0u, 0u, 0u);
        const float2 k01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 k23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 k45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 k67 = nc_bf162_to_f32x2_dev(kb.w);
        for (int qi = 0; qi < n_q; ++qi) {
            float total = 0.0f;
            for (int h = 0; h < idx_heads; ++h) {
                const uint4 qb = s_q[qi][h][slane];
                const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
                const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
                const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
                const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
                float dot = q01.x * k01.x + q01.y * k01.y
                          + q23.x * k23.x + q23.y * k23.y
                          + q45.x * k45.x + q45.y * k45.y
                          + q67.x * k67.x + q67.y * k67.y;
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 8);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (slane == 0) {
                    total = fmaf(s_w[qi][h], fmaxf(0.0f, dot), total);
                }
            }
            if (slane == 0 && j <= pos_start + t0 + qi) {
                scores[(int64_t)(t0 + qi) * score_stride + j] = total;
            }
        }
    }
}

// RDNA4 scorer of decode windows (2..15 queries, 4 heads of 128 dims): one wave keeps up to 4 queries in registers and reads every key once
// for them, 8 keys at a time; the sum over the 16 lanes of a key stays in registers too (DPP).  Bit-identical to k_dsa_indexer_scores_vec:
// the same expression per lane, the same butterfly, the same head order (nc_unit_test: test_dsa_indexer_tiled_bitwise).
constexpr int kIdxWinQ = 4;
constexpr int kIdxWinKeys = 8;                            // per step: 4 loads of 16 bytes per lane
constexpr int kIdxWinSteps = 4;

template <int NQ>
__global__ void __launch_bounds__(32) k_dsa_indexer_scores_window(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                                  const __nv_bfloat16* __restrict__ idx_k_cache, float* __restrict__ scores,
                                                                  int pos_start, int score_stride, float w_scale) {
#if defined(__GFX12__)
    const int lane = threadIdx.x, slane = lane & 15, hw = lane >> 4;
    float2 q[NQ][4][4];
    float w[NQ][4];
    #pragma unroll
    for (int t = 0; t < NQ; ++t) {
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint4 qb = *reinterpret_cast<const uint4*>(q_idx + (t * 4 + h) * 128 + slane * 8);
            q[t][h][0] = nc_bf162_to_f32x2_dev(qb.x);
            q[t][h][1] = nc_bf162_to_f32x2_dev(qb.y);
            q[t][h][2] = nc_bf162_to_f32x2_dev(qb.z);
            q[t][h][3] = nc_bf162_to_f32x2_dev(qb.w);
            w[t][h] = nc_bf16_to_f32_dev(w_idx[t * 4 + h]) * w_scale;
        }
    }
    auto sum16 = [](float v) {                            // v += v of lane ^ 8, ^ 4, ^ 2, ^ 1
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xF, 0xF, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xF, 0xF, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xF, 0xF, false));
        v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xF, 0xF, false));
        return v;
    };
    const int j_last = pos_start + NQ - 1;
    #pragma unroll 1
    for (int st = 0; st < kIdxWinSteps; ++st) {
        const int j0 = (blockIdx.x * kIdxWinSteps + st) * kIdxWinKeys;
        if (j0 > j_last) break;
        uint4 kb[kIdxWinKeys / 2];
        #pragma unroll
        for (int g = 0; g < kIdxWinKeys / 2; ++g)
            kb[g] = *reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)min(j0 + 2 * g + hw, j_last) * 128 + slane * 8);
        #pragma unroll
        for (int g = 0; g < kIdxWinKeys / 2; ++g) {
            const int j = j0 + 2 * g + hw;
            const float2 k01 = nc_bf162_to_f32x2_dev(kb[g].x);
            const float2 k23 = nc_bf162_to_f32x2_dev(kb[g].y);
            const float2 k45 = nc_bf162_to_f32x2_dev(kb[g].z);
            const float2 k67 = nc_bf162_to_f32x2_dev(kb[g].w);
            #pragma unroll
            for (int t = 0; t < NQ; ++t) {
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float2 q01 = q[t][h][0], q23 = q[t][h][1], q45 = q[t][h][2], q67 = q[t][h][3];
                    const float dot = q01.x * k01.x + q01.y * k01.y
                                    + q23.x * k23.x + q23.y * k23.y
                                    + q45.x * k45.x + q45.y * k45.y
                                    + q67.x * k67.x + q67.y * k67.y;
                    total = fmaf(w[t][h], fmaxf(0.0f, sum16(dot)), total);
                }
                if (slane == 0 && j <= pos_start + t) scores[(int64_t)t * score_stride + j] = total;
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)pos_start; (void)score_stride; (void)w_scale;
    __builtin_trap();
#endif
}

// RDNA4 (gfx12) BF16 WMMA prompt scorer, for exactly 4 indexer heads of 128 dims.  A block owns kIdxWmmaQ = 32 queries and
// walks `nsub` sub-blocks of 64 keys (each staged in LDS once and shared by the 4 waves).  Wave w owns queries 8w .. 8w + 7
// as two row tiles of 16 rows = 4 queries x 4 heads (row r: query r / 4, head r % 4); a 16 x 16 x 16 WMMA multiplies them
// by 16 keys, 8 steps over the 128 dims.  The products of bf16 q and k are exact in fp32; only the order of the fp32
// summation of each dot differs from k_dsa_indexer_scores_vec (same size of error vs FP64).  The accumulator puts the 4 heads of a query in one lane, so
// ReLU, the head weight (bf16 -> fp32 times w_scale, the same expression) and the head sum run as in the scalar scorer:
// total = fma(w[h], max(0, dot[h]), total) for h = 0, 1, 2, 3 from 0.  Same score layout, same causal stores.
// (nc_unit_test: test_dsa_indexer_wmma_vs_fp64.)
constexpr int kIdxWmmaQ = 32;
constexpr int kIdxWmmaKeys = 64;
constexpr int kIdxWmmaRow = 136;   // bf16 per staged key row: 128 + 8, so the 16 rows a fragment load reads spread over the banks

__global__ void __launch_bounds__(128)
k_dsa_indexer_scores_wmma(const __nv_bfloat16* __restrict__ q_idx,
                          const __nv_bfloat16* __restrict__ w_idx,
                          const __nv_bfloat16* __restrict__ idx_k_cache,
                          float* __restrict__ scores,
                          int pos_start, int T, int score_stride, int nsub, float w_scale) {
#if defined(__GFX12__)
    using rdna4::b8_t;
    using rdna4::f8_t;
    const int t0 = blockIdx.y * kIdxWmmaQ;
    const int jb = blockIdx.x * kIdxWmmaKeys * nsub;
    const int t_last = min(T, t0 + kIdxWmmaQ) - 1;
    if (jb > pos_start + t_last) return;              // every key of the block is past every query of the block (uniform)
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int l16   = lane & 15;
    const int khalf = lane >> 4;

    __shared__ __align__(16) short s_k[kIdxWmmaKeys * kIdxWmmaRow];

    // A fragments: row tile rt, row l16 = query 8 wid + 4 rt + l16 / 4, head l16 % 4; dims 16 ks + 8 khalf .. + 7
    b8_t qa[2][8];
    // head weights of the accumulator rows this lane holds: rows 8 khalf + i = query 2 khalf + i / 4, head i % 4
    float wv[2][8];
    #pragma unroll
    for (int rt = 0; rt < 2; ++rt) {
        const int t = t0 + 8 * wid + 4 * rt + (l16 >> 2);
        const short* qrow = reinterpret_cast<const short*>(q_idx) + ((int64_t)t * 4 + (l16 & 3)) * 128 + khalf * 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            qa[rt][ks] = (t < T) ? *reinterpret_cast<const b8_t*>(qrow + ks * 16) : b8_t{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tw = t0 + 8 * wid + 4 * rt + 2 * khalf + (i >> 2);
            wv[rt][i] = (tw < T) ? nc_bf16_to_f32_dev(w_idx[(int64_t)tw * 4 + (i & 3)]) * w_scale : 0.0f;
        }
    }

    for (int sb = 0; sb < nsub; ++sb) {
        const int j0 = jb + sb * kIdxWmmaKeys;
        if (j0 > pos_start + t_last) break;            // uniform: the rest of the block's keys are masked for all its queries
        __syncthreads();                               // the previous sub-block's fragment reads are done
        for (int idx = tid; idx < kIdxWmmaKeys * 16; idx += 128) {
            const int key = idx >> 4, c = idx & 15;
            const int j = j0 + key;
            *reinterpret_cast<uint4*>(s_k + key * kIdxWmmaRow + c * 8) = (j < score_stride)
                ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)j * 128) + c)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
        #pragma unroll
        for (int ct = 0; ct < kIdxWmmaKeys / 16; ++ct) {
            const int key = ct * 16 + l16;
            const int j = j0 + key;
            b8_t kb[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) kb[ks] = *reinterpret_cast<const b8_t*>(s_k + key * kIdxWmmaRow + ks * 16 + khalf * 8);
            #pragma unroll
            for (int rt = 0; rt < 2; ++rt) {
                // every 16-dim step from a zero accumulator, the partial dots summed in fp32 adds: chaining the accumulator
                // through the 8 steps measured 1.15-1.4x the scalar scorer's error vs FP64 (mean), this 0.95-1.1x
                const f8_t zero = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f8_t acc = zero;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) acc += __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(qa[rt][ks], kb[ks], zero);
                float tot0 = 0.0f, tot1 = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) {
                    tot0 = fmaf(wv[rt][h], fmaxf(0.0f, acc[h]), tot0);
                    tot1 = fmaf(wv[rt][4 + h], fmaxf(0.0f, acc[4 + h]), tot1);
                }
                const int ta = t0 + 8 * wid + 4 * rt + 2 * khalf;
                if (ta < T && j <= pos_start + ta) scores[(int64_t)ta * score_stride + j] = tot0;
                if (ta + 1 < T && j <= pos_start + ta + 1) scores[(int64_t)(ta + 1) * score_stride + j] = tot1;
            }
        }
    }
#else
    // only gfx12 has this body; nc_idx_wmma_choice never picks it elsewhere - fail loudly rather than leave scores unwritten
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)pos_start; (void)T; (void)score_stride; (void)nsub;
    (void)w_scale;
    __builtin_trap();
#endif
}
#endif

#if defined(STRATA_USE_HIP)
// NC_IDX_KERNEL=scalar keeps prompt chunks on the scalar scorers (tiled on HIP); impl >= 0 overrides it (unit tests: 0 scalar,
// 1 WMMA).  The WMMA scorer exists for RDNA4 (gfx12) only.
static bool nc_idx_wmma_choice(int impl) {
    if (!nc_grouped_mxfp4_tc_supported(0)) return false;
    if (impl >= 0) return impl == 1;
    static int choice = -1;
    if (choice < 0) {
        const char* e = std::getenv("NC_IDX_KERNEL");
        if (e && std::strcmp(e, "scalar") != 0 && std::strcmp(e, "wmma") != 0)
            std::fprintf(stderr, "[nc] NC_IDX_KERNEL=%s: expected scalar or wmma; using wmma\n", e);
        choice = (e && std::strcmp(e, "scalar") == 0) ? 0 : 1;
    }
    return choice == 1;
}
#endif

// Tensor Core (sm_80+/sm_89/sm_120a) DSA Lightning Indexer prefill scorer:
// 32 query tokens x 32 keys per CTA (64 threads = 2 warps), 32x less K-cache DRAM traffic + BF16 WMMA TC.
__global__ void __launch_bounds__(64, 8)
k_dsa_indexer_scores_tc(const __nv_bfloat16* __restrict__ q_idx,
                        const __nv_bfloat16* __restrict__ w_idx,
                        const __nv_bfloat16* __restrict__ idx_k_cache,
                        float* __restrict__ scores,
                        int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int j0  = blockIdx.x * 32;
    const int t0  = blockIdx.y * 32;
    const int tid = threadIdx.x;       // 0..63
    const int wid = tid >> 5;          // 0..1 (16 query tokens each)
    const int tc  = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc  = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __nv_bfloat16 s_Q[32][128];
    __shared__ __nv_bfloat16 s_K[32][128];
    __shared__ float s_W[32][8];
    __shared__ float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        s_tot[idx >> 5][idx & 31] = 0.0f;
    }
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc)
                ? (nc_bf16_to_f32_dev(__ldg(w_idx + (int64_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+31][0..127] once into s_K (32 * 16 uint4s = 512 uint4s -> 8 uint4s/thread)
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4;       // 0..31
        const int kc = (idx & 15) << 3;
        *reinterpret_cast<uint4*>(&s_K[jr][kc]) = (jr < jc)
            ? __ldg(reinterpret_cast<const uint4*>(idx_k_cache + (int64_t)(j0 + jr) * 128 + kc))
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            *reinterpret_cast<uint4*>(&s_Q[qr][kc]) = (qr < tc)
                ? __ldg(reinterpret_cast<const uint4*>(
                      q_idx + ((int64_t)(t0 + qr) * idx_heads + h) * 128 + kc))
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c0, c1;
        nvcuda::wmma::fill_fragment(c0, 0.0f);
        nvcuda::wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a,  &s_Q[wid * 16][k0], 128);
            nvcuda::wmma::load_matrix_sync(b0, &s_K[0][k0],  128);
            nvcuda::wmma::load_matrix_sync(b1, &s_K[16][k0], 128);
            nvcuda::wmma::mma_sync(c0, a, b0, c0);
            nvcuda::wmma::mma_sync(c1, a, b1, c1);
        }
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][0],  c0, 32, nvcuda::wmma::mem_row_major);
        nvcuda::wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5;
            const int jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }

    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5;
        const int jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) {
            scores[(int64_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) { return __uint_as_float((u & 0x80000000u) ? (u ^ 0x80000000u) : ~u); }

__global__ void k_dsa_radix_topk(const float* __restrict__ scores, int score_stride,
                                 int32_t* __restrict__ topk_out,
                                 int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (int64_t)t * score_stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_write_cnt;

    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_write_cnt = 0; }
    __syncthreads();

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (int i = tid; i < 256; i += blockDim.x) hist[i] = 0;
        __syncthreads();
        uint32_t pref = s_prefix;
        uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            uint32_t key = float_to_ordered_u32(s_row[j]);
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 255; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) > thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
    __syncthreads();
    for (int j = tid; j < kv_len; j += blockDim.x) {
        if (float_to_ordered_u32(s_row[j]) == thresh) {
            uint32_t pos = atomicAdd(&s_write_cnt, 1u);
            if ((int)pos < topk) dst[pos] = j;
        }
    }
}

#if defined(STRATA_USE_HIP)   // its shared memory (61.6 KB) is more than CUDA allows, and it was measured on RDNA4 only
// The same selection for prompt sub-tiles and decode windows with two reads of the row instead of six (up to six for a row without a list), and one answer: the topk
// largest scores, ties by the lower key, in ascending key order (k_dsa_radix_topk emits in the order its atomics land, so two runs sum
// the attention over the kept keys in different orders).  One block of 32 waves per row:
//   1. a histogram over the keys' top 11 bits finds the bin that holds the topk-th key;
//   2. everything from that bin up goes into a list (its size is known from the histogram; a list that would not fit is replaced
//      by re-reading the row);
//   3. two more histograms (11 + 10 bits) over the list give the exact threshold; ties at it are cut by key index;
//   4. the kept keys become bits of a map in shared memory, which is read back in order, one part of the row after the other.
constexpr int kTopkThreads = 1024;
constexpr int kTopkCand = 16384;        // list entries per row
constexpr int kTopkMapWords = 13312;    // histogram + map stay under 64 KB of shared memory: 425,984 keys at a time
constexpr int kTopkMaxKeys = 2048 * 512;   // ties are cut in 2048 bins of 512 keys

__device__ __forceinline__ uint32_t d_wave_incl_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t o = __shfl_sync(0xFFFFFFFFu, v, (lane - off) & 31);
        if (lane >= off) v += o;
    }
    return v;
}

// The bin where the running count from bin 2047 down reaches rem (1 <= rem <= total): res = {bin, rank inside it, its count}.
__device__ __forceinline__ void d_topk_find_bin(const uint32_t* s_hist, uint32_t* s_wave, uint32_t* s_res, uint32_t rem,
                                                uint32_t& bin, uint32_t& rank, uint32_t& count) {
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int b = 2047 - 2 * tid;
    const uint32_t c0 = s_hist[b], c1 = s_hist[b - 1], pair = c0 + c1;
    const uint32_t incl = d_wave_incl_scan(pair, lane);
    if (lane == 31) s_wave[wave] = incl;
    __syncthreads();
    uint32_t base = (lane < wave) ? s_wave[lane] : 0u;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) base += __shfl_xor_sync(0xFFFFFFFFu, base, off);
    const uint32_t before = base + incl - pair;
    if (before < rem && rem <= before + pair) {
        const bool first = rem - before <= c0;
        s_res[0] = (uint32_t)(first ? b : b - 1);
        s_res[1] = first ? rem - before : rem - before - c0;
        s_res[2] = first ? c0 : c1;
    }
    __syncthreads();
    bin = s_res[0]; rank = s_res[1]; count = s_res[2];
    __syncthreads();
}

// LIST: the row's candidates are already in cand (n_cand of them, everything from a bound up: k_dsa_scores_filter).  A list that is too
// short or overflowed (thousands of equal scores: long runs of one token) is dropped and the row's scores are computed here, with the
// arithmetic and so the bits of k_dsa_scores_filter.
struct TopkRowScorer { const __nv_bfloat16* q; const __nv_bfloat16* w; const __nv_bfloat16* k; float w_scale; };   // [T, 4, 128], [T, 4], [keys, 128]
template <bool LIST>
__global__ void __launch_bounds__(kTopkThreads) k_dsa_topk_ordered(const float* __restrict__ scores, int score_stride,
                                                                   uint2* __restrict__ cand, int cand_cap, const uint32_t* __restrict__ n_cand_in,
                                                                   TopkRowScorer sc, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += kTopkThreads) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
    const float4* row = LIST ? nullptr : reinterpret_cast<const float4*>(scores + (int64_t)t * score_stride);
    uint2* list = cand + (int64_t)t * cand_cap;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_map[kTopkMapWords];
    __shared__ uint32_t s_wave[32];
    __shared__ uint32_t s_res[4];

    auto each_key = [&](auto&& fn, int lo, int hi) {   // the row's keys lo .. hi - 1; lo: a multiple of 16
        if constexpr (LIST) {
#if defined(__GFX12__)
            // one wave per 16 keys: the fragments' rows 0..3 are the query's 4 heads, lanes 0..15 get a key each
            using rdna4::b8_t;
            using rdna4::f8_t;
            const int lane = tid & 31, l16 = lane & 15, half = lane >> 4;
            const short* qr = reinterpret_cast<const short*>(sc.q) + ((int64_t)t * 4 + min(l16, 3)) * 128 + half * 8;
            b8_t qa[8];
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                qa[ks] = *reinterpret_cast<const b8_t*>(qr + ks * 16);
                if (l16 > 3) qa[ks] = b8_t{0, 0, 0, 0, 0, 0, 0, 0};
            }
            float wv[4];
            #pragma unroll
            for (int h = 0; h < 4; ++h) wv[h] = nc_bf16_to_f32_dev(sc.w[(int64_t)t * 4 + h]) * sc.w_scale;
            for (int j0 = lo + (tid >> 5) * 16; j0 < hi; j0 += (kTopkThreads >> 5) * 16) {
                const int j = j0 + l16;
                const short* kr = reinterpret_cast<const short*>(sc.k) + (int64_t)min(j, kv_len - 1) * 128 + half * 8;
                f8_t acc = rdna4::kZero8;
                #pragma unroll
                for (int ks = 0; ks < 8; ++ks) acc += rdna4::d_wmma(qa[ks], *reinterpret_cast<const b8_t*>(kr + ks * 16), rdna4::kZero8);
                float total = 0.0f;
                #pragma unroll
                for (int h = 0; h < 4; ++h) total = fmaf(wv[h], fmaxf(0.0f, acc[h]), total);
                if (half == 0 && j < hi) fn(float_to_ordered_u32(total), j);
            }
#endif
            return;
        }
        for (int j = lo + tid * 4; j < hi; j += 4 * kTopkThreads) {
            const float4 v = row[j >> 2];
            fn(float_to_ordered_u32(v.x), j);
            if (j + 1 < hi) fn(float_to_ordered_u32(v.y), j + 1);
            if (j + 2 < hi) fn(float_to_ordered_u32(v.z), j + 2);
            if (j + 3 < hi) fn(float_to_ordered_u32(v.w), j + 3);
        }
    };
    int n_list = -1;                     // -1: no list, read the row
    if (LIST && n_cand_in[t] >= (uint32_t)topk && n_cand_in[t] <= (uint32_t)cand_cap) n_list = (int)n_cand_in[t];
    auto each = [&](auto&& fn, int lo, int hi) {   // every key of lo .. hi - 1 that can still matter; a list is read whole
        if (n_list < 0) { each_key(fn, lo, hi); return; }
        for (int i = tid; i < n_list; i += kTopkThreads) { const uint2 c = list[i]; fn(c.x, (int)c.y); }
    };
    auto histogram = [&](auto&& bin_of) {   // bin_of(key, j): the bin, or < 0 to skip
        s_hist[tid] = 0; s_hist[tid + 1024] = 0;
        __syncthreads();
        each([&](uint32_t key, int j) { const int b = bin_of(key, j); if (b >= 0) atomicAdd(&s_hist[b], 1u); }, 0, kv_len);
        __syncthreads();
    };

    uint32_t bin, rank, count;
    histogram([](uint32_t key, int) { return (int)(key >> 21); });
    d_topk_find_bin(s_hist, s_wave, s_res, (uint32_t)topk, bin, rank, count);
    const uint32_t top = bin;
    const uint32_t n_cand = (uint32_t)topk - rank + count;
    if (n_list < 0 && n_cand <= (uint32_t)cand_cap) {
        if (tid == 0) s_res[3] = 0;
        __syncthreads();
        each_key([&](uint32_t key, int j) {
            if ((key >> 21) >= top) list[atomicAdd(&s_res[3], 1u)] = make_uint2(key, (uint32_t)j);
        }, 0, kv_len);
        __threadfence_block();
        __syncthreads();
        n_list = (int)n_cand;
    }
    uint32_t thresh = top << 21;         // keep key > thresh, or key == thresh with j < tie_end; "every key >= thresh" is tie_end = max
    int tie_end = 0x7FFFFFFF;
    if (rank != count) {
        histogram([top](uint32_t key, int) { return (key >> 21) == top ? (int)((key >> 10) & 0x7FFu) : -1; });
        d_topk_find_bin(s_hist, s_wave, s_res, rank, bin, rank, count);
        thresh |= bin << 10;
        if (rank != count) {
            const uint32_t pre = thresh >> 10;
            histogram([pre](uint32_t key, int) { return (key >> 10) == pre ? (int)(key & 0x3FFu) : -1; });
            d_topk_find_bin(s_hist, s_wave, s_res, rank, bin, rank, count);
            thresh |= bin;
            if (rank != count) {         // ties at the threshold: the lowest keys
                const uint32_t th = thresh;
                histogram([th](uint32_t key, int j) { return key == th ? 2047 - (j >> 9) : -1; });
                d_topk_find_bin(s_hist, s_wave, s_res, rank, bin, rank, count);
                const int blk = 2047 - (int)bin;
                tie_end = (blk + 1) << 9;
                if (rank != count) {
                    histogram([th, blk](uint32_t key, int j) { return (key == th && (j >> 9) == blk) ? 2047 - (j & 511) : -1; });
                    d_topk_find_bin(s_hist, s_wave, s_res, rank, bin, rank, count);
                    tie_end = (blk << 9) + (2047 - (int)bin) + 1;
                }
            }
        }
    }

    constexpr int kMapKeys = kTopkMapWords * 32;
    const int lane = tid & 31, wave = tid >> 5;
    uint32_t done = 0;                   // kept keys below j0
    #pragma unroll 1
    for (int j0 = 0; j0 < kv_len; j0 += kMapKeys) {
        const int j1 = min(kv_len, j0 + kMapKeys), words = (j1 - j0 + 31) >> 5;
        for (int w = tid; w < words; w += kTopkThreads) s_map[w] = 0;
        __syncthreads();
        each([&](uint32_t key, int j) {
            const int b = j - j0;
            if (j >= j0 && j < j1 && (key > thresh || (key == thresh && j < tie_end))) atomicOr(&s_map[b >> 5], 1u << (b & 31));
        }, j0, j1);
        __syncthreads();
        const int per = (words + kTopkThreads - 1) / kTopkThreads, w0 = tid * per, w1 = min(words, w0 + per);
        uint32_t mine = 0;
        for (int w = w0; w < w1; ++w) mine += __popc(s_map[w]);
        const uint32_t incl = d_wave_incl_scan(mine, lane);
        if (lane == 31) s_wave[wave] = incl;
        __syncthreads();
        uint32_t before = (lane < wave) ? s_wave[lane] : 0u, all = s_wave[lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            before += __shfl_xor_sync(0xFFFFFFFFu, before, off);
            all += __shfl_xor_sync(0xFFFFFFFFu, all, off);
        }
        uint32_t at = done + before + incl - mine;
        for (int w = w0; w < w1; ++w) {
            for (uint32_t m = s_map[w]; m != 0; m &= m - 1) {
                if (at < (uint32_t)topk) dst[at] = j0 + w * 32 + (__ffs((int)m) - 1);
                ++at;
            }
        }
        done += all;
        __syncthreads();
    }
}

// Prompt rows over a long cache: the topk best keys without writing and reading back every score (nc_dsa_indexer_topk_filtered).
//   1. every kIdxSampleStep-th key is scored (k_dsa_scores_filter<false>);
//   2. k_dsa_sample_bound: the row's bound is the sample's score of rank topk / step + 6 sigma, rounded down;
//   3. every key is scored; the ones at or above the bound go into the row's list (k_dsa_scores_filter<true>);
//   4. k_dsa_topk_ordered<true> selects from the list.
// Same scores as k_dsa_indexer_scores_wmma, so a list with at least topk keys holds the topk best of the row.
constexpr int kIdxSampleStep = 16;
constexpr int kIdxFilterMinKeys = 65536;     // over shorter caches the full score rows are as fast
constexpr int kIdxFilterCand = 6144;         // list entries per row; 1.87 M rows of a 299K-token text had lists of 2315 .. 4175 (topk 2048)

__global__ void __launch_bounds__(kTopkThreads) k_dsa_sample_bound(const float* __restrict__ sample, int stride, uint32_t* __restrict__ bound,
                                                                   int pos_start, int rank_in) {
    const int t = blockIdx.x, tid = threadIdx.x;
    const int n = (pos_start + t) / kIdxSampleStep + 1;
    const float* row = sample + (int64_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wave[32];
    __shared__ uint32_t s_res[4];
    uint32_t bin, rank = (uint32_t)min(rank_in, n), count, top = 0;
    #pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        s_hist[tid] = 0; s_hist[tid + 1024] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += kTopkThreads) {
            const uint32_t key = float_to_ordered_u32(row[i]);
            if (pass == 0) atomicAdd(&s_hist[key >> 21], 1u);
            else if ((key >> 21) == top) atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
        }
        __syncthreads();
        d_topk_find_bin(s_hist, s_wave, s_res, rank, bin, rank, count);
        if (pass == 0) top = bin;
    }
    if (tid == 0) bound[t] = (top << 21) | (bin << 10);
}

// One wave = 12 queries (row tiles of 4) x nsub tiles of 16 keys, the arithmetic of k_dsa_indexer_scores_wmma without its shared-memory staging.
// FILTER false: scores of the keys 0, step, 2 step, ... into sample; true: all keys, those at or above the row's bound into its list.
constexpr int kIdxFilterTiles = 3;           // row tiles per wave; with 4 the compiler spills registers
template <bool FILTER>
__global__ void __launch_bounds__(32) k_dsa_scores_filter(const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx,
                                                          const __nv_bfloat16* __restrict__ idx_k_cache, float* __restrict__ sample, int sample_stride,
                                                          const uint32_t* __restrict__ bound, uint2* __restrict__ cand, uint32_t* __restrict__ n_cand,
                                                          int pos_start, int T, int nsub, float w_scale) {   // cand: kIdxFilterCand per row
#if defined(__GFX12__)
    using rdna4::b8_t;
    using rdna4::f8_t;
    constexpr int STEP = FILTER ? 1 : kIdxSampleStep, NRT = kIdxFilterTiles;
    const int lane = threadIdx.x, l16 = lane & 15, khalf = lane >> 4;
    const int t0 = blockIdx.x * 4 * NRT, j_last = pos_start + min(T, t0 + 4 * NRT) - 1;
    const int kt0 = blockIdx.y * nsub;
    if (kt0 * 16 * STEP > j_last) return;

    b8_t qa[NRT][8];        // row tile rt: row l16 = query 4 rt + l16 / 4, head l16 % 4; dims 16 ks + 8 khalf .. + 7
    float wv[NRT][8];       // head weights of the accumulator rows of this lane: query 4 rt + 2 khalf + i / 4, head i % 4
    float bnd[NRT][2];      // their queries' bounds as scores; a query past T passes nothing
    #pragma unroll
    for (int rt = 0; rt < NRT; ++rt) {
        const int t = t0 + 4 * rt + (l16 >> 2);
        const short* qrow = reinterpret_cast<const short*>(q_idx) + ((int64_t)t * 4 + (l16 & 3)) * 128 + khalf * 8;
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) qa[rt][ks] = (t < T) ? *reinterpret_cast<const b8_t*>(qrow + ks * 16) : b8_t{0, 0, 0, 0, 0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tw = t0 + 4 * rt + 2 * khalf + (i >> 2);
            wv[rt][i] = (tw < T) ? nc_bf16_to_f32_dev(w_idx[(int64_t)tw * 4 + (i & 3)]) * w_scale : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int tw = t0 + 4 * rt + 2 * khalf + i;
            bnd[rt][i] = (FILTER && tw < T) ? ordered_u32_to_float(bound[tw]) : FLT_MAX;
        }
    }
    #pragma unroll 1
    for (int sb = 0; sb < nsub; ++sb) {
        const int j0 = (kt0 + sb) * 16 * STEP;
        if (j0 > j_last) break;
        const int j = j0 + l16 * STEP;
        const short* krow = reinterpret_cast<const short*>(idx_k_cache) + (int64_t)min(j, j_last) * 128 + khalf * 8;
        b8_t kb[8];
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks) kb[ks] = *reinterpret_cast<const b8_t*>(krow + ks * 16);
        #pragma unroll
        for (int rt = 0; rt < NRT; ++rt) {
            f8_t acc = rdna4::d_wmma(qa[rt][0], kb[0], rdna4::kZero8);
            #pragma unroll
            for (int ks = 1; ks < 8; ++ks) {
                asm volatile("" : "+v"(acc), "+v"(kb[ks]));   // one product at a time: scheduled together, the products need 50 registers more
                acc += rdna4::d_wmma(qa[rt][ks], kb[ks], rdna4::kZero8);
            }
            float tot[2];
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                #pragma unroll
                for (int which = 0; which < 2; ++which) {
                    const float w = wv[rt][4 * which + h], x = fmaxf(0.0f, acc[4 * which + h]);
                    tot[which] = fmaf(w, x, h == 0 ? 0.0f : tot[which]);
                }
            }
            // at depth most tiles end here; which keys a query may see is checked for the others only
            if (FILTER && __builtin_amdgcn_ballot_w32(tot[0] >= bnd[rt][0] || tot[1] >= bnd[rt][1]) == 0u) continue;
            #pragma unroll
            for (int which = 0; which < 2; ++which) {
                const int t = t0 + 4 * rt + 2 * khalf + which;
                const bool valid = t < T && j <= pos_start + t;
                if constexpr (!FILTER) {
                    if (valid) sample[(int64_t)t * sample_stride + j / STEP] = tot[which];
                } else {
                    const bool keep = valid && tot[which] >= bnd[rt][which];
                    const uint32_t mask = __builtin_amdgcn_ballot_w32(keep);
                    if (mask == 0u) continue;                     // uniform
                    // lanes 0..15 and 16..31 hold two queries: the first lane of each makes room for its half
                    const uint32_t half = (mask >> (16 * khalf)) & 0xFFFFu;
                    uint32_t base = 0;
                    if (half != 0u && l16 == 0) base = atomicAdd(&n_cand[t], (uint32_t)__popc(half));
                    base = __shfl_sync(0xFFFFFFFFu, base, 16 * khalf);
                    const uint32_t at = base + (uint32_t)__popc(half & ((1u << l16) - 1u));
                    if (keep && at < (uint32_t)kIdxFilterCand) cand[(int64_t)t * kIdxFilterCand + at] = make_uint2(float_to_ordered_u32(tot[which]), (uint32_t)j);
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)sample; (void)sample_stride; (void)bound; (void)cand; (void)n_cand; (void)pos_start; (void)T;
    (void)nsub; (void)w_scale;
    __builtin_trap();
#endif
}
#endif

// Multi-block 11-bit parallel radix Top-K for long-context decode (kv_len up to 262,144+ in ~20 us!)
// topk_scratch layout: [0..2047] g_hist, [2048..2051] g_meta {bound_bin, rem, out_cnt, cand_cnt}, [2052..] g_cand_idx
__global__ void __launch_bounds__(256, 2)
k_dsa_hist11(const float* __restrict__ scores, int kv_len, uint32_t* __restrict__ g_hist) {
    __shared__ uint32_t s_hist[2048];
    for (int b = threadIdx.x; b < 2048; b += blockDim.x) s_hist[b] = 0;
    __syncthreads();

    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = threadIdx.x; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

__global__ void __launch_bounds__(256, 2)
k_dsa_find_bin11(const uint32_t* __restrict__ g_hist, uint32_t* __restrict__ g_meta, int topk) {
    // 256-thread parallel coalesced load of 2048 bins (8 bins/thread, descending) -> ~2.5 us vs 62.5 us serial!
    __shared__ uint32_t s_h[2048];
    __shared__ uint32_t s_grp[256];
    const int tid = threadIdx.x;
    const uint4* g4 = reinterpret_cast<const uint4*>(g_hist);
    uint4* s4 = reinterpret_cast<uint4*>(s_h);
    s4[tid]       = __ldg(g4 + tid);
    s4[tid + 256] = __ldg(g4 + tid + 256);
    __syncthreads();

    // Group tid covers bins [2047 - tid*8 .. 2040 - tid*8] in descending order
    const int b_hi = 2047 - tid * 8;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) gsum += s_h[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();

    if (tid == 0) {
        uint32_t rem = (uint32_t)topk;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            uint32_t gs = s_grp[g];
            if (gs >= rem) {
                int bh = 2047 - g * 8;
                for (int k = 0; k < 8; ++k) {
                    uint32_t c = s_h[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        g_meta[0] = chosen;
        g_meta[1] = rem;
        g_meta[2] = 0; // out_cnt
        g_meta[3] = 0; // cand_cnt
    }
}

__global__ void __launch_bounds__(256, 4)
k_dsa_emit11(const float* __restrict__ scores, int kv_len, int topk,
             uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out, uint32_t* __restrict__ g_cand) {
    const uint32_t bound_bin = g_meta[0];
    const int stride = gridDim.x * blockDim.x;
    for (int j = blockIdx.x * blockDim.x + threadIdx.x; j < kv_len; j += stride) {
        uint32_t bin = float_to_ordered_u32(__ldg(scores + j)) >> 21;
        if (bin > bound_bin) {
            uint32_t pos = atomicAdd(&g_meta[2], 1u);
            if ((int)pos < topk) topk_out[pos] = j;
        } else if (bin == bound_bin) {
            uint32_t cpos = atomicAdd(&g_meta[3], 1u);
            g_cand[cpos] = (uint32_t)j;
        }
    }
}

__global__ void k_dsa_finish11(const float* __restrict__ scores, int topk,
                               uint32_t* __restrict__ g_meta, int32_t* __restrict__ topk_out,
                               const uint32_t* __restrict__ g_cand) {
    const int tid = threadIdx.x;
    const uint32_t bound_bin = g_meta[0];
    const uint32_t rem0      = g_meta[1];
    const uint32_t out_base  = g_meta[2];
    const uint32_t n_cand    = g_meta[3];
    if (rem0 == 0 || n_cand == 0 || (int)out_base >= topk) return;

    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_rem;
    __shared__ uint32_t s_wcnt;

    if (tid == 0) {
        s_prefix = bound_bin << 21;
        s_rem    = rem0;
        s_wcnt   = out_base;
    }
    __syncthreads();

    // 3 radix passes covering remaining 21 bits: [20..14] (7b), [13..7] (7b), [6..0] (7b)
    const int shifts[3] = {14, 7, 0};
    #pragma unroll
    for (int p = 0; p < 3; ++p) {
        const int shift = shifts[p];
        const uint32_t mask = ~0u << (shift + 7);
        if (tid < 128) hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
            uint32_t key = float_to_ordered_u32(__ldg(scores + g_cand[i]));
            if ((key & mask) == pref) {
                atomicAdd(&hist[(key >> shift) & 0x7Fu], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem;
            uint32_t chosen = 0;
            for (int b = 127; b >= 0; --b) {
                uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }

    const uint32_t thresh = s_prefix;
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) > thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n_cand; i += blockDim.x) {
        uint32_t j = g_cand[i];
        if (float_to_ordered_u32(__ldg(scores + j)) == thresh) {
            uint32_t pos = atomicAdd(&s_wcnt, 1u);
            if ((int)pos < topk) topk_out[pos] = (int32_t)j;
        }
    }
}

// Indexer scores of T queries (rows of score_scratch, stride pos_start + T; row t written for keys 0 .. pos_start + t).
void nc_dsa_indexer_scores(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                           const __nv_bfloat16* idx_k_cache, float* score_scratch,
                           int pos_start, int T, int idx_heads, int idx_dim,
                           cudaStream_t stream, bool use_tc, int impl) {
    int max_kv = pos_start + T;
    float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if defined(STRATA_USE_HIP)
    if (use_tc && T >= 16 && idx_dim == 128 && idx_heads == 4 && nc_idx_wmma_choice(impl)) {
        // keys per block: enough sub-blocks to reuse the block's queries, few enough to keep >= ~4 blocks per CU busy
        const int nsub = std::max(1, std::min(8, max_kv / (kIdxWmmaKeys * 256)));
        dim3 grid((max_kv + kIdxWmmaKeys * nsub - 1) / (kIdxWmmaKeys * nsub), (T + kIdxWmmaQ - 1) / kIdxWmmaQ);
        k_dsa_indexer_scores_wmma<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, nsub, w_scale);
    } else
#endif
#if !defined(STRATA_USE_HIP)
    if (use_tc && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        dim3 grid_tc((max_kv + 31) / 32, (T + 31) / 32);
        k_dsa_indexer_scores_tc<<<grid_tc, 64, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale);
    } else
#else
    // Decode windows of 2..15 queries read each key once per window (tile of 4) instead of once per query; T == 1 keeps the per-query
    // kernel.  The tiled scalar scorer does the same without RDNA4, and prompt chunks without the WMMA scorer (NC_IDX_KERNEL=scalar).
    // All of these are bit-identical to k_dsa_indexer_scores_vec.
    if (use_tc && T >= 2 && T < 16 && idx_dim == 128 && idx_heads == 4 && impl < 0 && nc_grouped_mxfp4_tc_supported(0)) {
        for (int t0 = 0; t0 < T; t0 += kIdxWinQ) {
            const int n = std::min(kIdxWinQ, T - t0), pos = pos_start + t0, per = kIdxWinKeys * kIdxWinSteps, blocks = (pos + n + per - 1) / per;
            const __nv_bfloat16 *q = q_idx + (size_t)t0 * 4 * 128, *w = w_idx + (size_t)t0 * 4;
            float* out = score_scratch + (size_t)t0 * max_kv;
            auto go = [&](auto nq) {
                k_dsa_indexer_scores_window<decltype(nq)::value><<<blocks, 32, 0, stream>>>(q, w, idx_k_cache, out, pos, max_kv, w_scale);
            };
            if (n == 1) go(std::integral_constant<int, 1>{});
            else if (n == 2) go(std::integral_constant<int, 2>{});
            else if (n == 3) go(std::integral_constant<int, 3>{});
            else go(std::integral_constant<int, 4>{});
        }
    } else
    if (use_tc && T >= 2 && idx_dim == 128 && idx_heads <= kIdxTileHeads) {
        dim3 grid_tiled((max_kv + kIdxTileKeys - 1) / kIdxTileKeys, (T + kIdxTileQ - 1) / kIdxTileQ);
        k_dsa_indexer_scores_tiled<<<grid_tiled, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, max_kv, idx_heads, w_scale);
    } else
#endif
    {
        dim3 grid((max_kv + 7) / 8, T);
        k_dsa_indexer_scores_vec<<<grid, 128, 0, stream>>>(
            q_idx, w_idx, idx_k_cache, score_scratch, pos_start, max_kv, idx_heads, w_scale);
    }

}

int nc_dsa_filter_list_cap() {
#if defined(STRATA_USE_HIP)
    return kIdxFilterCand;
#else
    return 0;
#endif
}

// Bytes per row of the candidate scratch nc_dsa_radix_topk_rows can use.
size_t nc_dsa_topk_cand_bytes() {
#if defined(STRATA_USE_HIP)
    return (size_t)kTopkCand * sizeof(uint2);
#else
    return 0;
#endif
}

#if defined(STRATA_USE_HIP)
static bool nc_topk_ordered_choice() {
    static const bool old_kernel = [] {
        const char* e = std::getenv("NC_TOPK_KERNEL");
        if (e && std::strcmp(e, "old") != 0 && std::strcmp(e, "ordered") != 0)
            std::fprintf(stderr, "[nc] NC_TOPK_KERNEL=%s: expected old or ordered; using ordered\n", e);
        return e && std::strcmp(e, "old") == 0;
    }();
    return !old_kernel;
}
#endif

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch, bool use_tc, int impl, void* cand) {
    const int max_kv = pos_start + T;
    nc_dsa_indexer_scores(q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, idx_heads, idx_dim, stream, use_tc, impl);
    if (T == 1 && max_kv > 8192 && max_kv > topk && topk_scratch != nullptr) {
        uint32_t* g_hist = topk_scratch;
        uint32_t* g_meta = topk_scratch + 2048;
        uint32_t* g_cand = topk_scratch + 2052;
        cudaMemsetAsync(g_hist, 0, 2048 * sizeof(uint32_t), stream);
        int nb = (max_kv + 4095) / 4096;
        if (nb > 82) nb = 82;
        k_dsa_hist11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, g_hist);
        k_dsa_find_bin11<<<1, 256, 0, stream>>>(g_hist, g_meta, topk);
        k_dsa_emit11<<<nb, 256, 0, stream>>>(score_scratch, max_kv, topk, g_meta, topk_out, g_cand);
        k_dsa_finish11<<<1, 256, 0, stream>>>(score_scratch, topk, g_meta, topk_out, g_cand);
    } else {
        nc_dsa_radix_topk_rows(score_scratch, max_kv, topk_out, pos_start, T, topk, 0, stream, cand);
    }
}

bool nc_dsa_filter_applies(int pos_start, int T, int idx_heads, int idx_dim, int topk) {
#if defined(STRATA_USE_HIP)
    return T >= 64 && idx_dim == 128 && idx_heads == 4 && pos_start >= std::max(kIdxFilterMinKeys, 4 * topk) && 2 * topk <= kIdxFilterCand &&
           pos_start + T <= kTopkMaxKeys && nc_idx_wmma_choice(-1) && nc_topk_ordered_choice();
#else
    (void)pos_start; (void)T; (void)idx_heads; (void)idx_dim; (void)topk;
    return false;
#endif
}

void nc_dsa_indexer_topk_filtered(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, int32_t* topk_out,
                                  int pos_start, int T, int topk, void* scratch, size_t scratch_bytes, cudaStream_t stream, uint32_t* list_lengths) {
#if defined(STRATA_USE_HIP)
    const int sample_stride = (pos_start + T - 1) / kIdxSampleStep + 1;
    const float w_scale = 1.0f / sqrtf(128.0f * 4.0f), expect = (float)topk / kIdxSampleStep;
    const int rank = (int)(expect + 6.0f * sqrtf(expect)) + 1;
    // per row: the sample's scores, the list, its length, the bound
    const size_t row_b = (size_t)sample_stride * sizeof(float) + (size_t)kIdxFilterCand * sizeof(uint2) + 2 * sizeof(uint32_t);
    constexpr int wave_q = 4 * kIdxFilterTiles;
    int rows = (int)std::min<size_t>(scratch_bytes / row_b, (size_t)T);
    if (rows < T) rows -= rows % wave_q;
    if (rows < 1) { std::fprintf(stderr, "[nc] FATAL: the indexer scratch (%zu bytes) holds no %d rows\n", scratch_bytes, wave_q); std::abort(); }
    for (int t0 = 0; t0 < T; t0 += rows) {
        const int n = std::min(rows, T - t0), pos = pos_start + t0;
        uint2* list = static_cast<uint2*>(scratch);
        uint32_t* n_list = reinterpret_cast<uint32_t*>(list + (size_t)rows * kIdxFilterCand);
        uint32_t* bound = n_list + rows;
        float* sample = reinterpret_cast<float*>(bound + rows);
        const TopkRowScorer sc{q_idx + (int64_t)t0 * 4 * 128, w_idx + (int64_t)t0 * 4, idx_k_cache, w_scale};
        auto blocks = [&](int keys, int nsub) { return dim3((n + wave_q - 1) / wave_q, (keys + 16 * nsub - 1) / (16 * nsub)); };
        k_dsa_scores_filter<false><<<blocks(sample_stride, 16), 32, 0, stream>>>(sc.q, sc.w, sc.k, sample, sample_stride, nullptr, nullptr, nullptr, pos, n, 16,
                                                                               w_scale);
        k_dsa_sample_bound<<<n, kTopkThreads, 0, stream>>>(sample, sample_stride, bound, pos, rank);
        cudaMemsetAsync(n_list, 0, (size_t)n * sizeof(uint32_t), stream);
        k_dsa_scores_filter<true><<<blocks(pos + n, 64), 32, 0, stream>>>(sc.q, sc.w, sc.k, nullptr, 0, bound, list, n_list, pos, n, 64, w_scale);
        k_dsa_topk_ordered<true><<<n, kTopkThreads, 0, stream>>>(nullptr, 0, list, kIdxFilterCand, n_list, sc, topk_out + (int64_t)t0 * topk, pos, topk);
        if (list_lengths) cudaMemcpyAsync(list_lengths + t0, n_list, (size_t)n * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)topk_out; (void)pos_start; (void)T; (void)topk; (void)scratch; (void)scratch_bytes; (void)stream;
    (void)list_lengths;
#endif
}

// One block per query row.  With cand (nc_dsa_topk_cand_bytes per row) and rows of at most kTopkMaxKeys keys, k_dsa_topk_ordered.
// Otherwise k_dsa_radix_topk: rows over a context of more than 16K keys (score_stride) get 1024 threads there, four times the loads in
// flight per block for the same passes; the kept set does not depend on the block size.  threads 0: choose by score_stride.
void nc_dsa_radix_topk_rows(const float* scores, int score_stride, int32_t* topk_out, int pos_start, int T, int topk,
                            int threads, cudaStream_t stream, void* cand) {
#if defined(STRATA_USE_HIP)
    if (cand != nullptr && threads <= 0 && score_stride <= kTopkMaxKeys && nc_topk_ordered_choice()) {
        k_dsa_topk_ordered<false><<<T, kTopkThreads, 0, stream>>>(scores, score_stride, static_cast<uint2*>(cand), kTopkCand, nullptr,
                                                                  TopkRowScorer{}, topk_out, pos_start, topk);
        return;
    }
#endif
    if (threads <= 0) threads = (score_stride > 16384) ? 1024 : 256;
    k_dsa_radix_topk<<<T, threads, 0, stream>>>(scores, score_stride, topk_out, pos_start, topk);
}

template <NcKvType KV>
__device__ __forceinline__ void d_unpack_smem_kv8(const uint4* smem_row, int lane, float out[8]) {
    if constexpr (KV == NcKvType::BF16) {
        const uint4 kb = smem_row[lane];
        const float2 p01 = nc_bf162_to_f32x2_dev(kb.x);
        const float2 p23 = nc_bf162_to_f32x2_dev(kb.y);
        const float2 p45 = nc_bf162_to_f32x2_dev(kb.z);
        const float2 p67 = nc_bf162_to_f32x2_dev(kb.w);
        out[0] = p01.x; out[1] = p01.y;
        out[2] = p23.x; out[3] = p23.y;
        out[4] = p45.x; out[5] = p45.y;
        out[6] = p67.x; out[7] = p67.y;
    } else if constexpr (KV == NcKvType::Q8_0) {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 34;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2 + ((lane & 3) << 3));
        #pragma unroll
        for (int i = 0; i < 8; ++i) out[i] = d * static_cast<float>(qs[i]);
    } else {
        const uint8_t* bp = reinterpret_cast<const uint8_t*>(smem_row) + (lane >> 2) * 18;
        const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t* qs = bp + 2 + ((lane & 1) << 3);
        const int shift = (lane & 2) << 1; // 0 for low nibble (0..15), 4 for high nibble (16..31)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = d * static_cast<float>(((qs[i] >> shift) & 0xF) - 8);
        }
    }
}

// Roofline 16-Warp Shared-KV MQA FlashAttention (reads K,V ONCE across all 16 Q heads via LDG.E.128!)
// 16 warps (512 threads) = 16 Q heads; 32 lanes x 8 dims = 256 head_dim; 8 KV vectors per tile in smem!
template <NcKvType KV>
__global__ void __launch_bounds__(512, 2)
k_mqa_attn_mqa16(const __nv_bfloat16* __restrict__ q,
                 const void* __restrict__ k_cache,
                 const void* __restrict__ v_cache,
                 const int32_t* __restrict__ sparse_idx,
                 int topk,
                 __nv_bfloat16* __restrict__ direct_out,
                 float* __restrict__ partial_out,
                 float* __restrict__ partial_ml,
                 int pos_start, int n_heads, int n_splits) {
    const int n_hg = n_heads >> 4; // 1 for Nano-95B (16h), 2 for Flash-422B (32h)
    const int t    = blockIdx.x / n_hg;
    const int hg   = blockIdx.x % n_hg;
    const int sp   = blockIdx.y;
    const int tid  = threadIdx.x;  // 0..511
    const int wid  = tid >> 5;     // 0..15 (local Q head)
    const int lane = tid & 31;     // 0..31 (8 dims/lane)
    const int h    = hg * 16 + wid;
    const int th   = t * n_heads + h;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    constexpr int ROW_BYTES = (KV == NcKvType::BF16) ? 512 : ((KV == NcKvType::Q8_0) ? 272 : 144);
    constexpr int ROW_U4    = ROW_BYTES / 16; // 32 (BF16), 17 (Q8_0), 9 (Q4_0)
    constexpr int SMEM_U4   = (KV == NcKvType::BF16) ? 32 : ((KV == NcKvType::Q8_0) ? 18 : 10);
    __shared__ uint4 s_k[8][SMEM_U4];
    __shared__ uint4 s_v[8][SMEM_U4];

    const float scale = 1.0f / 16.0f; // 1 / sqrt(256)
    const uint4 qb = __ldg(reinterpret_cast<const uint4*>(q + (int64_t)th * 256) + lane);
    const float2 q01 = nc_bf162_to_f32x2_dev(qb.x);
    const float2 q23 = nc_bf162_to_f32x2_dev(qb.y);
    const float2 q45 = nc_bf162_to_f32x2_dev(qb.z);
    const float2 q67 = nc_bf162_to_f32x2_dev(qb.w);
    const float q0 = q01.x * scale, q1 = q01.y * scale;
    const float q2 = q23.x * scale, q3 = q23.y * scale;
    const float q4 = q45.x * scale, q5 = q45.y * scale;
    const float q6 = q67.x * scale, q7 = q67.y * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    const int is_v_loader = tid >> 8;        // 0 -> K, 1 -> V
    const int ld_tk       = (tid >> 5) & 7;  // 0..7
    const int ld_d8       = tid & 31;        // 0..31
    const uint8_t* k_bytes = static_cast<const uint8_t*>(k_cache);
    const uint8_t* v_bytes = static_cast<const uint8_t*>(v_cache);

    for (int base = i0; base < i1; base += 8) {
        const int cnt = min(8, i1 - base);
        int kv_pos = -1;
        if (ld_tk < cnt) {
            kv_pos = sp_row ? __ldg(sp_row + base + ld_tk) : (base + ld_tk);
        }
        if (kv_pos >= 0 && ld_d8 < ROW_U4) {
            if (!is_v_loader) {
                s_k[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(k_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
            } else {
                s_v[ld_tk][ld_d8] = __ldg(reinterpret_cast<const uint4*>(v_bytes + (int64_t)kv_pos * ROW_BYTES) + ld_d8);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            int pos = sp_row ? __ldg(sp_row + base + tk) : (base + tk);
            if (pos < 0) continue;
            float kv[8];
            d_unpack_smem_kv8<KV>(s_k[tk], lane, kv);
            float dot = q0 * kv[0] + q1 * kv[1]
                      + q2 * kv[2] + q3 * kv[3]
                      + q4 * kv[4] + q5 * kv[5]
                      + q6 * kv[6] + q7 * kv[7];
            float qk = warp_reduce_sum(dot);

            float new_max = fmaxf(m_max, qk);
            float alpha   = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - new_max);
            float p       = __expf(qk - new_max);

            float vv[8];
            d_unpack_smem_kv8<KV>(s_v[tk], lane, vv);

            a0 = fmaf(a0, alpha, p * vv[0]);
            a1 = fmaf(a1, alpha, p * vv[1]);
            a2 = fmaf(a2, alpha, p * vv[2]);
            a3 = fmaf(a3, alpha, p * vv[3]);
            a4 = fmaf(a4, alpha, p * vv[4]);
            a5 = fmaf(a5, alpha, p * vv[5]);
            a6 = fmaf(a6, alpha, p * vv[6]);
            a7 = fmaf(a7, alpha, p * vv[7]);
            l_sum = fmaf(l_sum, alpha, p);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (n_splits == 1) {
        float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        uint4 ob;
        ob.x = nc_f32x2_to_bf162_bits(a0 * inv_l, a1 * inv_l);
        ob.y = nc_f32x2_to_bf162_bits(a2 * inv_l, a3 * inv_l);
        ob.z = nc_f32x2_to_bf162_bits(a4 * inv_l, a5 * inv_l);
        ob.w = nc_f32x2_to_bf162_bits(a6 * inv_l, a7 * inv_l);
        reinterpret_cast<uint4*>(direct_out + (int64_t)th * 256)[lane] = ob;
    } else {
        float* po = partial_out + ((int64_t)th * n_splits + sp) * 256 + lane * 8;
        reinterpret_cast<float4*>(po)[0] = make_float4(a0, a1, a2, a3);
        reinterpret_cast<float4*>(po)[1] = make_float4(a4, a5, a6, a7);
        if (lane == 0) {
            int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
            partial_ml[ml_idx + 0] = m_max;
            partial_ml[ml_idx + 1] = l_sum;
        }
    }
}

#if defined(STRATA_USE_HIP)
// Prompt-chunk MQA on RDNA4 BF16 WMMA (head_dim 256, 16 query heads per block, K/V in BF16 or Q8_0).  One block = one query token x
// 16 heads; its 4 waves take every 4th step of 16 keys (sparse: the token's top-k list, -1 = none; dense: 0..pos), each with its
// own sums, which are merged at the end.  Per step:
//   S = Q K^T: Q and the int8 / bf16 keys are exact in bf16, the products exact in fp32; a Q8_0 key block's scale multiplies its
//     partial sum.  x 1/16 (= 1/sqrt(256), exact).
//   P = exp(S - m_ref): m_ref is the wave's reference per head.  It only moves when a score is more than 40 above it (exp stays far
//     from overflow); the sums are then rescaled.  The final division makes the result independent of it.
//   O += V^T P: V (int8 or bf16, exact) comes from the step's rows in shared memory, P times the key's Q8_0 V-block scale is split
//     into two bf16 (~16 bits of mantissa).
// Same math as k_mqa_attn_mqa16 (fp32 scalar, one key at a time); the differences are summation order and the split of P, far below
// the bf16 rounding of the output (nc_unit_test: test_mqa_wmma_vs_old).
template <NcKvType KV>
__global__ void __launch_bounds__(128) k_mqa_attn_wmma(const __nv_bfloat16* __restrict__ q,
                                                       const void* __restrict__ k_cache,
                                                       const void* __restrict__ v_cache,
                                                       const int32_t* __restrict__ sparse_idx,
                                                       int topk,
                                                       __nv_bfloat16* __restrict__ out,
                                                       int pos_start, int n_heads) {
#if defined(__GFX12__)
    using namespace rdna4;
    static_assert(KV == NcKvType::BF16 || KV == NcKvType::Q8_0, "BF16 or Q8_0 K/V");
    constexpr bool Q8  = KV == NcKvType::Q8_0;
    constexpr int NW   = 4;                      // waves per block
    constexpr int ROWB = Q8 ? 272 : 512;         // bytes per cached K / V row
    constexpr int VB   = Q8 ? 8 : 1;             // V blocks with a scale of their own
    constexpr int HALF = Q8 ? 9 : 16;            // 16-byte words of a V row that lanes 0..15 load; the others load the rest
    const int n_hg = n_heads >> 4;
    const int t = blockIdx.x / n_hg, hg = blockIdx.x % n_hg;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;

    __shared__ __align__(16) uint8_t s_q[16 * 512];               // Q fragments [16-dim step][lane]: head l16, dims 16 ks + 8 half ..+7
    __shared__ __align__(16) union { uint8_t v[NW][16 * ROWB]; float o[16][256]; } u;   // the step's V rows; the sums while they merge
    __shared__ float s_s[NW][16][16];                             // scores [head][key]
    __shared__ float s_m[NW][16];                                 // the waves' references
    __shared__ float s_l[16];                                     // the merged sums of P
    const uint4* q_in = reinterpret_cast<const uint4*>(q + ((int64_t)t * n_heads + hg * 16) * 256);
    for (int i = tid; i < 512; i += 128) reinterpret_cast<uint4*>(s_q)[i] = q_in[(i & 15) * 32 + (i >> 5) * 2 + ((i >> 4) & 1)];
    __syncthreads();

    f8_t o[16];                                                   // of head l16: dims 16 n + 8 half + i
    #pragma unroll
    for (int n = 0; n < 16; ++n) o[n] = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float m_ref = -FLT_MAX, l_sum = 0.0f;                         // of head l16 (lanes l16 and l16 + 16 agree)
    uint8_t* sv = u.v[wid];
    const b8_t* sq = reinterpret_cast<const b8_t*>(s_q) + lane;
    #pragma unroll 1
    for (int base = wid * 16; base < kv_len; base += NW * 16) {
        const int i = base + l16;
        const int pos = (i < kv_len) ? (sp_row ? sp_row[i] : i) : -1;
        const uint32_t valid = (__builtin_amdgcn_ballot_w32(pos >= 0) >> (8 * half)) & 0xFFu;   // of keys 8 half .. + 7
        const int64_t row = (int64_t)(pos >= 0 ? pos : 0) * ROWB;
        const uint8_t* kr = static_cast<const uint8_t*>(k_cache) + row;
        const uint4* vr = reinterpret_cast<const uint4*>(static_cast<const uint8_t*>(v_cache) + row) + half * HALF;
        uint4* svr = reinterpret_cast<uint4*>(sv + l16 * ROWB) + half * HALF;

        f8_t s = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};    // key l16, heads 8 half + i
        if constexpr (Q8) {
            Bytes8 kb[16];
            uint16_t ks[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                kb[2 * b]     = *reinterpret_cast<const Bytes8*>(kr + b * 34 + 2 + half * 8);
                kb[2 * b + 1] = *reinterpret_cast<const Bytes8*>(kr + b * 34 + 18 + half * 8);
                ks[b] = *reinterpret_cast<const uint16_t*>(kr + b * 34);
            }
            uint4 vw[9];
            #pragma unroll
            for (int c = 0; c < 8; ++c) vw[c] = vr[c];
            if (half == 0) vw[8] = vr[8];
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                f8_t a = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                a = d_wmma(sq[2 * b * 32], d_i8_fragment(kb[2 * b]), a);
                a = d_wmma(sq[(2 * b + 1) * 32], d_i8_fragment(kb[2 * b + 1]), a);
                const float sc = __half2float(__ushort_as_half(ks[b]));
                #pragma unroll
                for (int j = 0; j < 8; ++j) s[j] = fmaf(a[j], sc, s[j]);
            }
            #pragma unroll
            for (int c = 0; c < 8; ++c) svr[c] = vw[c];
            if (half == 0) svr[8] = vw[8];
        } else {
            #pragma unroll
            for (int c = 0; c < 16; ++c) svr[c] = vr[c];
            #pragma unroll
            for (int ks = 0; ks < 16; ++ks) s = d_wmma(sq[ks * 32], *reinterpret_cast<const b8_t*>(kr + ks * 32 + half * 16), s);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) s_s[wid][8 * half + j][l16] = s[j] * (1.0f / 16.0f);
        __atomic_signal_fence(__ATOMIC_SEQ_CST);   // one wave: its shared-memory accesses complete in program order

        float p[8], mx = -FLT_MAX;                                // head l16, keys 8 half + j
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = ((valid >> j) & 1u) ? s_s[wid][l16][8 * half + j] : -FLT_MAX;
            mx = fmaxf(mx, p[j]);
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 16));
        if (__builtin_amdgcn_ballot_w32(mx > m_ref + 40.0f) != 0u) {   // the first step, rarely a later one
            const float m_new = (mx > m_ref + 40.0f) ? mx : m_ref;
            const float al = (m_ref == -FLT_MAX) ? 0.0f : __expf(m_ref - m_new);
            l_sum *= al;
            #pragma unroll
            for (int n = 0; n < 16; ++n) o[n] *= al;
            m_ref = m_new;
        }
        float psum = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = ((valid >> j) & 1u) ? __expf(p[j] - m_ref) : 0.0f;
            psum += p[j];
        }
        l_sum += psum + __shfl_xor_sync(0xFFFFFFFFu, psum, 16);

        const uint8_t* v8 = sv + 8 * half * ROWB;                 // the rows of this lane's 8 keys
        #pragma unroll
        for (int b = 0; b < VB; ++b) {
            float hi[8], lo[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x = p[j];
                if constexpr (Q8) x *= d_q8_scale(v8 + j * ROWB + b * 34);
                hi[j] = __uint_as_float(__float_as_uint(x) & 0xFFFF0000u);
                lo[j] = __uint_as_float(__float_as_uint(x - hi[j]) + 0x8000u);
            }
            const b8_t ph = d_high_halves(hi), pl = d_high_halves(lo);
            #pragma unroll
            for (int n = b * 16 / VB; n < (b + 1) * 16 / VB; ++n) {
                b8_t vf;                                          // dim 16 n + l16, keys 8 half + j
                if constexpr (Q8) {
                    float f[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) f[j] = (float)*reinterpret_cast<const int8_t*>(v8 + j * ROWB + b * 34 + 2 + 16 * (n & 1) + l16);
                    vf = d_high_halves(f);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) vf[j] = *reinterpret_cast<const short*>(v8 + j * ROWB + (16 * n + l16) * 2);
                }
                o[n] = d_wmma(vf, pl, d_wmma(vf, ph, o[n]));
            }
        }
    }

    if (lane < 16) s_m[wid][l16] = m_ref;
    __syncthreads();
    const float m_all = fmaxf(fmaxf(s_m[0][l16], s_m[1][l16]), fmaxf(s_m[2][l16], s_m[3][l16]));
    const float al = (m_ref == -FLT_MAX) ? 0.0f : __expf(m_ref - m_all);
    #pragma unroll 1
    for (int w = 0; w < NW; ++w) {                                // one wave after the other adds its sums
        if (w == wid) {
            #pragma unroll
            for (int n = 0; n < 16; ++n) {
                f8_t* so = reinterpret_cast<f8_t*>(&u.o[l16][16 * n + 8 * half]);
                o[n] = (w == 0) ? o[n] * al : o[n] * al + *so;
                if (w < NW - 1) *so = o[n];
            }
            l_sum = (w == 0) ? l_sum * al : l_sum * al + s_l[l16];
            __atomic_signal_fence(__ATOMIC_SEQ_CST);
            if (w < NW - 1 && lane < 16) s_l[l16] = l_sum;
        }
        __syncthreads();
    }
    if (wid != NW - 1) return;
    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    b8_t* o_row = reinterpret_cast<b8_t*>(out + ((int64_t)t * n_heads + hg * 16 + l16) * 256);
    #pragma unroll
    for (int n = 0; n < 16; ++n) {
        const f8_t r = o[n] * inv_l;
        o_row[2 * n + half] = __builtin_bit_cast(b8_t, (u4_t{nc_f32x2_to_bf162_bits(r[0], r[1]), nc_f32x2_to_bf162_bits(r[2], r[3]),
                                                             nc_f32x2_to_bf162_bits(r[4], r[5]), nc_f32x2_to_bf162_bits(r[6], r[7])}));
    }
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start; (void)n_heads;
#endif
}
#endif  // STRATA_USE_HIP

// NC_MQA_KERNEL=old keeps prompt chunks on k_mqa_attn_mqa16; impl >= 0 overrides (unit tests: 0 old, 1 WMMA).
static bool nc_mqa_wmma_choice(int impl) {
    if (impl >= 0) return impl == 1;
    static int choice = -1;
    if (choice < 0) {
        const char* e = std::getenv("NC_MQA_KERNEL");
        choice = (e && std::strcmp(e, "old") == 0) ? 0 : 1;
    }
    return choice == 1;
}

template <NcKvType KV>
__device__ __forceinline__ float d_load_kv_elem(const void* cache, int kv_pos, int d, int head_dim) {
    if constexpr (KV == NcKvType::BF16) {
        return nc_bf16_to_f32_dev(static_cast<const __nv_bfloat16*>(cache)[(int64_t)kv_pos * head_dim + d]);
    } else if constexpr (KV == NcKvType::Q8_0) {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 34) + blk * 34;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        return scale * static_cast<float>(reinterpret_cast<const int8_t*>(bp + 2)[sub]);
    } else {
        const int blk = d >> 5;
        const int sub = d & 31;
        const uint8_t* bp = static_cast<const uint8_t*>(cache) + (int64_t)kv_pos * ((head_dim >> 5) * 18) + blk * 18;
        const float scale = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
        const uint8_t b = bp[2 + (sub & 15)];
        const int q = ((sub < 16) ? (b & 0xF) : (b >> 4)) - 8;
        return scale * static_cast<float>(q);
    }
}

template <NcKvType KV>
__global__ void k_mqa_attn_split(const __nv_bfloat16* __restrict__ q,
                                 const void* __restrict__ k_cache,
                                 const void* __restrict__ v_cache,
                                 const int32_t* __restrict__ sparse_idx,
                                 int topk,
                                 float* __restrict__ partial_out,
                                 float* __restrict__ partial_ml,
                                 int pos_start, int n_heads, int n_splits) {
    const int th    = blockIdx.x;
    const int sp    = blockIdx.y;
    const int t     = th / n_heads;
    const int d     = threadIdx.x; // 0..255
    const int lane  = d & 31;
    const int wid   = d >> 5;

    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int chunk  = (kv_len + n_splits - 1) / n_splits;
    const int i0     = sp * chunk;
    const int i1     = min(i0 + chunk, kv_len);

    __shared__ float s_dot[8];
    const float scale = rsqrtf(256.0f);
    const float q_val = nc_bf16_to_f32_dev(q[(int64_t)th * 256 + d]) * scale;

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    float acc   = 0.0f;

    const int32_t* sp_row = sparse_idx ? (sparse_idx + (int64_t)t * topk) : nullptr;
    for (int i = i0; i < i1; ++i) {
        int kv_pos = sp_row ? sp_row[i] : i;
        if (kv_pos < 0) continue;
        float k_val = d_load_kv_elem<KV>(k_cache, kv_pos, d, 256);
        float dot = warp_reduce_sum(q_val * k_val);
        if (lane == 0) s_dot[wid] = dot;
        __syncthreads();
        float qk = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3]
                 + s_dot[4] + s_dot[5] + s_dot[6] + s_dot[7];

        float new_max = fmaxf(m_max, qk);
        float alpha   = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - new_max);
        float p       = expf(qk - new_max);
        float v_val   = d_load_kv_elem<KV>(v_cache, kv_pos, d, 256);
        acc   = fmaf(acc, alpha, p * v_val);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = new_max;
        __syncthreads();
    }

    int64_t out_idx = ((int64_t)th * n_splits + sp) * 256 + d;
    partial_out[out_idx] = acc;
    if (d == 0) {
        int64_t ml_idx = ((int64_t)th * n_splits + sp) * 2;
        partial_ml[ml_idx + 0] = m_max;
        partial_ml[ml_idx + 1] = l_sum;
    }
}

__global__ void k_mqa_attn_merge(const float* __restrict__ partial_out,
                                 const float* __restrict__ partial_ml,
                                 __nv_bfloat16* __restrict__ out,
                                 int n_splits,
                                 uint8_t* __restrict__ out_act_q8, int K_tot, size_t dsz) {
    const int th = blockIdx.x;
    const int d  = threadIdx.x;

    float g_max = -FLT_MAX;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        if (m > g_max) g_max = m;
    }
    float g_sum = 0.0f;
    float g_acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float m = partial_ml[((int64_t)th * n_splits + sp) * 2 + 0];
        float l = partial_ml[((int64_t)th * n_splits + sp) * 2 + 1];
        if (l > 0.0f) {
            float w = expf(m - g_max);
            g_sum = fmaf(l, w, g_sum);
            g_acc = fmaf(partial_out[((int64_t)th * n_splits + sp) * 256 + d], w, g_acc);
        }
    }
    __nv_bfloat16 ob = nc_f32_to_bf16_dev(g_sum > 0.0f ? (g_acc / g_sum) : 0.0f);
    int64_t idx = (int64_t)th * 256 + d;
    out[idx] = ob;
    if (out_act_q8 != nullptr) {
        d_store_q8_block_32x1(nc_bf16_to_f32_dev(ob), (int)(idx >> 5), d & 31, out_act_q8, K_tot, dsz);
    }
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type, int impl) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
#if defined(STRATA_USE_HIP)
    // prompt chunks on RDNA4: the WMMA kernel (k_mqa_attn_wmma); decode, verify windows and drafts keep the kernels below
    if (head_dim == 256 && (n_heads & 15) == 0 && T > 16 && (kv_type == NcKvType::BF16 || kv_type == NcKvType::Q8_0) &&
        nc_grouped_mxfp4_tc_supported(0) && nc_mqa_wmma_choice(impl)) {
        const dim3 grid(T * (n_heads >> 4));
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_wmma<NcKvType::BF16><<<grid, 128, 0, stream>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads);
        } else {
            k_mqa_attn_wmma<NcKvType::Q8_0><<<grid, 128, 0, stream>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads);
        }
        return;
    }
#endif
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        } else {
            k_mqa_attn_mqa16<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (T <= 4 && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float* l_row = logits + (int64_t)t * E;
    const int e0 = tid;
    const int e1 = tid + 256;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e0] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b) : (lg + b));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        float b = biases ? biases[e1] : 0.0f;
        if (nc_f32_isnan_bits(b)) b = 0.0f;
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b) : (lg + b));
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    __shared__ float   s_sc[8];
    __shared__ int32_t s_win;
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; s_sc[wid] = bs; }
        __syncthreads();

        if (wid == 0) {
            float   wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
            int32_t wi = (lane < 8) ? s_idx[lane] : 0x7FFFFFFF;
            float   ws = (lane < 8) ? s_sc[lane]  : 0.0f;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float   ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float   os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (lane == 0) {
                s_win = wi;
                const bool valid_win = (wi >= 0 && wi < E);
                ids[k] = valid_win ? wi : 0;
                const float safe_ws = valid_win ? ws : 0.0f;
                s_out_w[k] = safe_ws;
                sum_w += safe_ws;
            }
        }
        __syncthreads();

        int32_t win = s_win;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream) {
    k_moe_router_topk_par<<<T, 256, 0, stream>>>(
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
// ============================================================================
__device__ __forceinline__ float dot8_mxfp4_2x_bf16x8(uint32_t packed, uint4 xv) {
    float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
    float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
    float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
    float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
    float s = d_e2m1_2x_reg(packed) * x0.x;
    s = fmaf(d_e2m1_2x_reg(packed >> 4),  x0.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 8),  x1.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 12), x1.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 16), x2.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 20), x2.y, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 24), x3.x, s);
    s = fmaf(d_e2m1_2x_reg(packed >> 28), x3.y, s);
    return s;
}

__device__ __forceinline__ float dot32_mxfp4_bf16(uint4 wv, float sc_half, const uint4* x_blk4) {
    float b = dot8_mxfp4_2x_bf16x8(wv.x, __ldg(x_blk4 + 0))
            + dot8_mxfp4_2x_bf16x8(wv.y, __ldg(x_blk4 + 1))
            + dot8_mxfp4_2x_bf16x8(wv.z, __ldg(x_blk4 + 2))
            + dot8_mxfp4_2x_bf16x8(wv.w, __ldg(x_blk4 + 3));
    return b * sc_half;
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_batched(
    const __nv_bfloat16* __restrict__ latent_in,
    const uint8_t* const* __restrict__ w1_ptrs,
    const uint8_t* const* __restrict__ s1_ptrs,
    const int32_t* __restrict__ tok_idx,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const int task_i   = blockIdx.y;
    const int sub_wid  = threadIdx.x >> 3;  // 0..15 (16 rows per 128-thread block)
    const int sub_lane = threadIdx.x & 7;   // 0..7 (8 lanes/row = 128B coalesced line)
    const int row      = blockIdx.x * 16 + sub_wid;
    if (row >= inter_dim) return;

    const int tok = tok_idx[task_i];
    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w1_ptrs[task_i] + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = s1_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(latent_in + (int64_t)tok * latent_dim);

    float acc = 0.0f;
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (sub_lane == 0) {
        inter_out[(int64_t)task_i * inter_dim + row] =
            nc_f32_to_bf16_dev(d_clamped_relu2(acc, clamp_scale, inv_clamp));
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_batched(
    const __nv_bfloat16* __restrict__ inter_in,
    const uint8_t* const* __restrict__ w2_ptrs,
    const uint8_t* const* __restrict__ s2_ptrs,
    const int32_t* __restrict__ tok_idx,
    const float* __restrict__ weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const int task_i = blockIdx.y;
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int row    = blockIdx.x * 4 + wid;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(w2_ptrs[task_i] + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = s2_ptrs[task_i] + (int64_t)row * n_blocks;
    const uint4* xp = reinterpret_cast<const uint4*>(inter_in + (int64_t)task_i * inter_dim);

    float acc = 0.0f;
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        acc += dot32_mxfp4_bf16(wv, sc_half, xp + (blk << 2));
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        int tok = tok_idx[task_i];
        atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], acc * weights[task_i]);
    }
}

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs, const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx, const float* d_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_tasks <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_tasks);
    k_mxfp4_w1_act_batched<<<g1, 128, 0, stream>>>(
        latent_in, d_w1_ptrs, d_s1_ptrs, d_tok_idx, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_tasks);
    k_mxfp4_w2_accum_batched<<<g2, 128, 0, stream>>>(
        inter_scratch, d_w2_ptrs, d_s2_ptrs, d_tok_idx, d_weights, latent_accum,
        latent_dim, inter_dim);
}

// Grouped Prefill W1: decodes each 8-weight word ONCE into 8 regs, multiplies across cnt<=8 tokens (low regs, 0 spills, 0B smem!)
__global__ void __launch_bounds__(128, 4) k_mxfp4_w1_act_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int sub_wid  = threadIdx.x >> 3;
    const int sub_lane = threadIdx.x & 7;
    const int row      = blockIdx.x * 16 + sub_wid;
    const int cnt      = grp.count;

    __shared__ int32_t s_toks[8];
    if (threadIdx.x < cnt) s_toks[threadIdx.x] = group_tok_ids[grp.tok_offset + threadIdx.x];
    __syncthreads();
    if (row >= inter_dim) return;

    const int n_blocks = latent_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w1_packed + (int64_t)row * (latent_dim >> 1));
    const uint8_t* sp = grp.w1_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = sub_lane; blk < n_blocks; blk += 8) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[m] * latent_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = acc[m];
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 2);
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 1);
        if (sub_lane == 0) {
            inter_out[(int64_t)(grp.tok_offset + m) * inter_dim + row] =
                nc_f32_to_bf16_dev(d_clamped_relu2(s, clamp_scale, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(128, 4) k_mxfp4_w2_accum_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {

    const GpuExpertGroup grp = groups[blockIdx.y];
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + wid;
    const int cnt  = grp.count;
    if (row >= latent_dim) return;

    const int n_blocks = inter_dim >> 5;
    const uint4* wp = reinterpret_cast<const uint4*>(grp.w2_packed + (int64_t)row * (inter_dim >> 1));
    const uint8_t* sp = grp.w2_scale + (int64_t)row * n_blocks;

    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int blk = lane; blk < n_blocks; blk += 32) {
        uint4 wv = __ldg(wp + blk);
        float sc_half = 0.5f * d_e8m0_to_f32(__ldg(sp + blk));
        const uint32_t wwords[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t p = wwords[u];
            float w0 = d_e2m1_2x_reg(p)       * sc_half;
            float w1 = d_e2m1_2x_reg(p >> 4)  * sc_half;
            float w2 = d_e2m1_2x_reg(p >> 8)  * sc_half;
            float w3 = d_e2m1_2x_reg(p >> 12) * sc_half;
            float w4 = d_e2m1_2x_reg(p >> 16) * sc_half;
            float w5 = d_e2m1_2x_reg(p >> 20) * sc_half;
            float w6 = d_e2m1_2x_reg(p >> 24) * sc_half;
            float w7 = d_e2m1_2x_reg(p >> 28) * sc_half;
            const int xoff = (blk << 2) + u;
            #pragma unroll
            for (int m = 0; m < 8; ++m) {
                if (m >= cnt) break;
                uint4 xv = __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + m) * inter_dim) + xoff);
                float2 x0 = nc_bf162_to_f32x2_dev(xv.x);
                float2 x1 = nc_bf162_to_f32x2_dev(xv.y);
                float2 x2 = nc_bf162_to_f32x2_dev(xv.z);
                float2 x3 = nc_bf162_to_f32x2_dev(xv.w);
                acc[m] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x1.x, fmaf(w3, x1.y,
                         fmaf(w4, x2.x, fmaf(w5, x2.y, fmaf(w6, x3.x, fmaf(w7, x3.y, acc[m]))))))));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        if (m >= cnt) break;
        float s = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            int tok = group_tok_ids[grp.tok_offset + m];
            float wt = group_weights[grp.tok_offset + m];
            atomicAdd(&latent_accum[(int64_t)tok * latent_dim + row], s * wt);
        }
    }
}

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    if (n_groups <= 0 || inter_dim <= 0) return;
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_out,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);
}

#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
__device__ __forceinline__ uint32_t nc_smem_u32(const void* p) {
    return (uint32_t)__cvta_generic_to_shared(p);
}
__device__ __forceinline__ void nc_ldsm4(uint32_t (&r)[4], const void* src_smem) {
    const uint32_t a = nc_smem_u32(src_smem);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void nc_mma_mxfp8_m16n8k32(float (&d)[4], const uint32_t (&a)[4],
                                                      uint32_t b0, uint32_t b1,
                                                      uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}
__device__ __forceinline__ uint32_t nc_pack_e4m3x4(float f0, float f1, float f2, float f3) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(lo) : "f"(f0), "f"(f1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(hi) : "f"(f2), "f"(f3));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}
__device__ __forceinline__ void nc_amax_to_ue8m0(float amax, uint8_t& ue8m0, float& inv) {
    if (amax > 0.0f) {
        const float req = amax * (1.0f / 448.0f);
        const uint32_t u = __float_as_uint(req);
        int e = (int)((u >> 23) & 0xFFu) - 127;
        if ((u & 0x007FFFFFu) != 0u) ++e;
        e = max(-126, min(126, e));
        ue8m0 = (uint8_t)(e + 127);
        inv = __uint_as_float((uint32_t)(127 - e) << 23);
    } else {
        ue8m0 = 1u;
        inv = 0.0f;
    }
}
__device__ __forceinline__ uint8_t nc_e2m1_to_e4m3_u8(uint32_t nib) {
    static constexpr uint8_t LUT[16] = {
        0x00, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C,
        0x80, 0xB0, 0xB8, 0xBC, 0xC0, 0xC4, 0xC8, 0xCC
    };
    return LUT[nib & 15u];
}
#endif

// Tensor Core Grouped Prefill W1+ReLU^2 (sm_120a native mxf8f6f4 block-scaled MMA, sm_80..sm_90 WMMA BF16)
__global__ void __launch_bounds__(64, 8) k_mxfp4_w1_tc_grouped(
    const __nv_bfloat16* __restrict__ latent_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    __nv_bfloat16* __restrict__ inter_out,
    int inter_dim, int latent_dim, float clamp_scale, float inv_clamp) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = latent_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[0], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[1], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[0], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r0] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[1], clamp_scale, inv_clamp));
        }
        if (r1 < inter_dim) {
            if (c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[2], clamp_scale, inv_clamp));
            if (c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc0[3], clamp_scale, inv_clamp));
            if (8 + c0 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c0) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[2], clamp_scale, inv_clamp));
            if (8 + c1 < tc) inter_out[(int64_t)(grp.tok_offset + t0 + 8 + c1) * inter_dim + r1] = nc_f32_to_bf16_dev(d_clamped_relu2(acc1[3], clamp_scale, inv_clamp));
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= inter_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = latent_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            // 1. Load s_A[16][32] (64 threads -> 8 uint4s/warp = 16x32 BF16)
            {
                const int r = tid >> 2;          // 0..15 (token)
                const int c = (tid & 3) << 3;    // 0,8,16,24
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        latent_in + (int64_t)s_toks[t0 + r] * latent_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            // 2. Dequantize 32 rows x 32 MXFP4 weights into s_W[32][32] (2 threads per row -> 16 weights/thread)
            {
                const int rr = tid >> 1;         // 0..31 (row)
                const int half = tid & 1;        // 0 or 1 (16 weights = 8 bytes)
                const int gr = row0 + rr;
                if (gr < inter_dim) {
                    const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + t0 + r) * inter_dim + row0 + c] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(s_C[r][c], clamp_scale, inv_clamp));
            }
        }
        __syncthreads();
    }
#elif defined(STRATA_USE_HIP) && defined(__GFX12__)
    // RDNA4 gfx12 BF16 WMMA.  A block owns 32 weight rows (2 waves x 16) and the whole group (<= 64 tokens): each MX block of
    // 32 inputs is dequantised once into LDS and used by up to 4 token sub-tiles of 16.  Fragment layout: A / B lane l reads
    // row l & 15, k half l >> 4 (8 BF16); the fp32 accumulator lane l holds column l & 15 (a weight row), rows
    // 8 * (l >> 4) + 0..7 (tokens).  LDS rows padded to 40 BF16 against bank conflicts.
    using rdna4::b8_t;
    using rdna4::f8_t;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0  = blockIdx.x * 32;
    const int tid   = threadIdx.x;       // 0..63
    const int wid   = tid >> 5;          // 0..1: weight rows row0 + wid * 16 ..
    const int l16   = tid & 15;
    const int khalf = (tid >> 4) & 1;
    const int cnt   = grp.count;         // <= 64 (nc_grouped_mxfp4_tc_supported sizes groups)
    if (row0 >= inter_dim || cnt <= 0) return;
    const int nsub = (cnt + 15) >> 4;

    __shared__ int32_t s_toks[64];
    if (tid < cnt) s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
    __syncthreads();

    __shared__ __align__(16) __nv_bfloat16 s_A[64][40];
    __shared__ __align__(16) __nv_bfloat16 s_W[32][40];

    f8_t acc[4];
    #pragma unroll
    for (int st = 0; st < 4; ++st) acc[st] = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int n_blocks = latent_dim >> 5;
    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int idx = tid; idx < nsub * 64; idx += 64) {      // 16 tokens x 4 uint4 per sub-tile
            const int r = idx >> 2;
            const int c = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&s_A[r][c]) = (r < cnt)
                ? __ldg(reinterpret_cast<const uint4*>(latent_in + (int64_t)s_toks[r] * latent_dim + blk * 32 + c))
                : make_uint4(0, 0, 0, 0);
        }
        {
            const int rr = tid >> 1;         // 0..31 (weight row)
            const int half = tid & 1;
            const int gr = row0 + rr;
            if (gr < inter_dim) {
                const uint8_t* wp = grp.w1_packed + (int64_t)gr * (latent_dim >> 1) + blk * 16 + half * 8;
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w1_scale + (int64_t)gr * n_blocks + blk));
                const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                const uint32_t ww[2] = {w2.x, w2.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint32_t p = ww[u];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const b8_t b = *reinterpret_cast<const b8_t*>(&s_W[wid * 16 + l16][ks + khalf * 8]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < nsub) {
                    const b8_t a = *reinterpret_cast<const b8_t*>(&s_A[st * 16 + l16][ks + khalf * 8]);
                    acc[st] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[st]);
                }
            }
        }
        __syncthreads();
    }
    const int col = row0 + wid * 16 + l16;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = st * 16 + 8 * khalf + i;
            if (r < cnt && col < inter_dim) {
                inter_out[(int64_t)(grp.tok_offset + r) * inter_dim + col] =
                    nc_f32_to_bf16_dev(d_clamped_relu2(acc[st][i], clamp_scale, inv_clamp));
            }
        }
    }
#else
    (void)latent_in; (void)groups; (void)group_tok_ids; (void)inter_out;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#elif defined(STRATA_USE_HIP) && defined(__GFX12__)
    // RDNA4 gfx12 BF16 WMMA, the W2 counterpart of k_mxfp4_w1_tc_grouped (one dequantisation per MX block for the whole group).
    using rdna4::b8_t;
    using rdna4::f8_t;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0  = blockIdx.x * 32;
    const int tid   = threadIdx.x;       // 0..63
    const int wid   = tid >> 5;
    const int l16   = tid & 15;
    const int khalf = (tid >> 4) & 1;
    const int cnt   = grp.count;         // <= 64
    if (row0 >= latent_dim || cnt <= 0) return;
    const int nsub = (cnt + 15) >> 4;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __align__(16) __nv_bfloat16 s_A[64][40];
    __shared__ __align__(16) __nv_bfloat16 s_W[32][40];

    f8_t acc[4];
    #pragma unroll
    for (int st = 0; st < 4; ++st) acc[st] = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int n_blocks = inter_dim >> 5;
    for (int blk = 0; blk < n_blocks; ++blk) {
        for (int idx = tid; idx < nsub * 64; idx += 64) {
            const int r = idx >> 2;
            const int c = (idx & 3) << 3;
            *reinterpret_cast<uint4*>(&s_A[r][c]) = (r < cnt)
                ? __ldg(reinterpret_cast<const uint4*>(inter_in + (int64_t)(grp.tok_offset + r) * inter_dim + blk * 32 + c))
                : make_uint4(0, 0, 0, 0);
        }
        {
            const int rr = tid >> 1;
            const int half = tid & 1;
            const int gr = row0 + rr;
            if (gr < latent_dim) {
                const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                const uint32_t ww[2] = {w2.x, w2.y};
                #pragma unroll
                for (int u = 0; u < 2; ++u) {
                    uint32_t p = ww[u];
                    #pragma unroll
                    for (int b = 0; b < 8; ++b) {
                        s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const b8_t b = *reinterpret_cast<const b8_t*>(&s_W[wid * 16 + l16][ks + khalf * 8]);
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                if (st < nsub) {
                    const b8_t a = *reinterpret_cast<const b8_t*>(&s_A[st * 16 + l16][ks + khalf * 8]);
                    acc[st] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, acc[st]);
                }
            }
        }
        __syncthreads();
    }
    const int col = row0 + wid * 16 + l16;
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int r = st * 16 + 8 * khalf + i;
            if (r < cnt && col < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[r] * latent_dim + col], s_wts[r] * acc[st][i]);
            }
        }
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc) {
    if (n_groups <= 0) return;
#if defined(STRATA_USE_HIP)
    // On HIP the tensor-core kernels have bodies for gfx12 only; anywhere else a caller asking for them gets the CUDA-core
    // kernels (which take groups of at most 8 tokens: callers size groups by nc_grouped_mxfp4_tc_supported).
    if (!nc_grouped_mxfp4_tc_supported(0)) use_tc = false;
#endif
    if (use_tc && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
        return;
    }
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim);
}

// ============================================================================
// 6b'. Prompt chunks on RDNA4: the tiled expert kernels
// ============================================================================
// A prompt chunk's experts, register-only on gfx12: one wave multiplies up to 4 token tiles of 16 by 2 weight tiles of 16 rows
// (BF16 WMMA, fp32 accumulators), no shared memory and no barrier.  Against k_mxfp4_w1/w2_tc_grouped:
//   - activations are read from a tiled buffer, [16-task tile][16-column step][16 tasks x 16 columns] = 512 contiguous bytes per
//     (tile, step): the latents are gathered into it once per pass, and W1 writes its output in the same layout for W2;
//   - a weight row's 64 bytes (128 columns) are loaded back to back, so a line is fetched once, not once per step (rows are
//     384 B and 2 KB apart: re-reading them thrashed the L0 sets), and MXFP4 becomes BF16 by byte permutes in registers. The
//     values are exactly those of the other kernels: E2M1 x 2^k is exact in BF16 (d_e2m1_bf16_lut);
//   - the 16 tanh(x / 16) of the activation is a rational approximation, and the exact tanhf decides where the result is within
//     kActMargin fp32 ulp of a BF16 rounding boundary: the stored BF16 value is the exact path's for every float
//     (nc_unit_test: test_moe_tiled_vs_grouped);
//   - the 10 expert outputs of a token are summed in 64-bit fixed point (2^-40), not by float atomics: integer addition does not
//     depend on the order, so the sum is the same in every run, and it is exact where the fp32 sum rounds.
// W1's output is bit-identical to k_mxfp4_w1_tc_grouped's; the sum differs from the fp32 atomics' by rounding.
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

// NS token tiles x NW weight tiles over all Kd columns.  Fragment layout: lane l reads row l & 15, columns 8 * (l >> 4) + 0..7 of a
// 16-column step; the accumulator's lane l holds column l & 15 (a B row) and rows 8 * (l >> 4) + 0..7 (A rows).
template <int NS, int NW, bool W2, class ACC>
__device__ __forceinline__ void d_moe_tile_loop(const b8_t* act, gword_t* const* wp, gword_t* const* sp, int Kd, ACC& acc) {
    const int steps = Kd >> 4;
    Lut t[NW];
    for (int k = 0; k < steps; k += 8) {
        uint32_t w[NW][8], sc[NW];
        #pragma unroll
        for (int nw = 0; nw < NW; ++nw) {
            sc[nw] = sp[nw][k >> 3];   // the scales of the 4 MX blocks of these 128 columns
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[nw][j] = wp[nw][(k + j) * 2];
        }
        #pragma unroll
        for (int kk = 0; kk < 8; ++kk) {
            b8_t a[NS];
            #pragma unroll
            for (int st = 0; st < NS; ++st) a[st] = act[(int64_t)st * (2 * Kd) + (int64_t)(k + kk) * 32];
            #pragma unroll
            for (int nw = 0; nw < NW; ++nw) {
                if (!(kk & 1)) t[nw] = d_e2m1_bf16_lut((sc[nw] >> (4 * kk)) & 0xFFu);
                const b8_t b = d_e2m1_fragment(w[nw][kk], t[nw]);
                #pragma unroll
                for (int st = 0; st < NS; ++st)
                    acc[st][nw] = W2 ? __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a[st], b, acc[st][nw])
                                     : __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(b, a[st], acc[st][nw]);
            }
        }
    }
}
}  // namespace moe_tiled
#endif

// The latent rows of the pass's tasks, tiled (see above).  Rows past a group's count stay unwritten: nothing reads their products.
__global__ void k_moe_gather_tiled(const uint4* __restrict__ latent_in, const GpuExpertGroup* __restrict__ groups,
                                   const int32_t* __restrict__ group_tok_ids, uint4* __restrict__ out, int task0, int latent_dim) {
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int nq = latent_dim >> 3;                               // uint4 per row
    const int n = grp.count * nq;
    for (int x = blockIdx.x * blockDim.x + threadIdx.x; x < n; x += gridDim.x * blockDim.x) {
        const int r = x / nq, q = x % nq;                         // task of the group, 8-column half step
        const int tile0 = (grp.tok_offset - task0) + (r & ~15);
        out[(int64_t)tile0 * nq + (q >> 1) * 32 + (r & 15) * 2 + (q & 1)] = latent_in[(int64_t)group_tok_ids[grp.tok_offset + r] * nq + q];
    }
}

// W1 + activation (W2 = false: act = gathered latents, out = the intermediate) or W2 (act = the intermediate, out = the token sums).
template <int NW, bool W2>
__global__ void __launch_bounds__(32) k_mxfp4_moe_tiled(const void* __restrict__ act_in, const GpuExpertGroup* __restrict__ groups,
                                                        const int32_t* __restrict__ group_tok_ids, const float* __restrict__ group_weights,
                                                        void* __restrict__ out, int task0, int inter_dim, int latent_dim,
                                                        float clamp_scale, float inv_clamp) {
#if defined(STRATA_USE_HIP) && defined(__GFX12__)
    using namespace moe_tiled;
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int cnt = grp.count;                                    // <= 64
    if (cnt <= 0) return;
    const int Kd = W2 ? inter_dim : latent_dim;
    const int l16 = threadIdx.x & 15, half = threadIdx.x >> 4;
    const int row = blockIdx.x * 16 * NW + l16;                   // weight row = output column
    const int nsub = (cnt + 15) >> 4;
    const b8_t* act = static_cast<const b8_t*>(act_in) + (int64_t)(grp.tok_offset - task0) * (Kd >> 3) + l16 * 2 + half;
    const uint8_t* wb = W2 ? grp.w2_packed : grp.w1_packed;
    const uint8_t* sb = W2 ? grp.w2_scale : grp.w1_scale;
    gword_t* wp[NW];
    gword_t* sp[NW];
    #pragma unroll
    for (int nw = 0; nw < NW; ++nw) {
        wp[nw] = (gword_t*)(wb + (int64_t)(row + nw * 16) * (Kd >> 1)) + half;
        sp[nw] = (gword_t*)(sb + (int64_t)(row + nw * 16) * (Kd >> 5));
    }
    f8_t acc[4][NW];
    #pragma unroll
    for (int st = 0; st < 4; ++st)
        for (int nw = 0; nw < NW; ++nw) acc[st][nw] = f8_t{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    switch (nsub) {   // straight-line loops: a tile test inside keeps the compiler from scheduling loads ahead
        case 1:  d_moe_tile_loop<1, NW, W2>(act, wp, sp, Kd, acc); break;
        case 2:  d_moe_tile_loop<2, NW, W2>(act, wp, sp, Kd, acc); break;
        case 3:  d_moe_tile_loop<3, NW, W2>(act, wp, sp, Kd, acc); break;
        default: d_moe_tile_loop<4, NW, W2>(act, wp, sp, Kd, acc); break;
    }
    #pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (st >= nsub) break;
        if constexpr (!W2) {
            // weights were A, tokens B: the lane holds token l16 and 8 neighbouring columns, one 16-byte store in W2's layout
            uint16_t* tile = static_cast<uint16_t*>(out) + (int64_t)((grp.tok_offset - task0) + st * 16) * inter_dim + (int64_t)blockIdx.x * NW * 256;
            #pragma unroll
            for (int nw = 0; nw < NW; ++nw)
                *(reinterpret_cast<u4_t*>(tile + nw * 256) + l16 * 2 + half) = d_act_tile(acc[st][nw], clamp_scale, inv_clamp);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = st * 16 + 8 * half + i;
                if (r >= cnt) break;
                long long* dst = static_cast<long long*>(out) + (int64_t)group_tok_ids[grp.tok_offset + r] * latent_dim + row;
                const float wt = group_weights[grp.tok_offset + r];
                #pragma unroll
                for (int nw = 0; nw < NW; ++nw) d_accum_fixed(dst + nw * 16, wt * acc[st][nw][i]);
            }
        }
    }
#else
    (void)act_in; (void)groups; (void)group_tok_ids; (void)group_weights; (void)out; (void)task0;
    (void)inter_dim; (void)latent_dim; (void)clamp_scale; (void)inv_clamp;
#endif
}

__global__ void k_moe_accum_to_f32(const long long* __restrict__ fixed, float* __restrict__ out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = static_cast<float>(fixed[i]) * 9.094947017729282e-13f;   // 2^-40
}

// For every positive float: how often the prompt activation differs from the exact one, and how often it takes the exact path
// (unit test).
__global__ void k_moe_act_check(uint32_t first, uint32_t* counts, float clamp_scale, float inv_clamp) {
#if defined(STRATA_USE_HIP) && defined(__GFX12__)
    using namespace moe_tiled;
    f8_t v;
    #pragma unroll
    for (int i = 0; i < 8; ++i) v[i] = __uint_as_float(first + (blockIdx.x * blockDim.x + threadIdx.x) * 8u + i);
    const u4_t o = d_act_tile(v, clamp_scale, inv_clamp);
    uint32_t bad = 0, exact = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (!(v[i] <= 3.4028234663852886e38f)) continue;
        uint16_t want;
        const __nv_bfloat16 wb = nc_f32_to_bf16_dev(d_clamped_relu2(v[i], clamp_scale, inv_clamp));
        memcpy(&want, &wb, 2);
        bad += static_cast<uint16_t>(o[i >> 1] >> (16 * (i & 1))) != want;
        exact += d_act_near(d_act_fast(fmaxf(v[i], 0.0f), clamp_scale, inv_clamp));
    }
    if (bad) atomicAdd(counts, bad);
    if (exact) atomicAdd(counts + 1, exact);
#else
    (void)first; (void)counts; (void)clamp_scale; (void)inv_clamp;
#endif
}

bool nc_moe_tiled_supported(int latent_dim, int inter_dim) {
#if defined(STRATA_USE_HIP)
    static const bool old_kernel = [] {
        const char* e = std::getenv("NC_MOE_KERNEL");
        if (e && std::strcmp(e, "old") != 0 && std::strcmp(e, "tiled") != 0)
            std::fprintf(stderr, "[nc] NC_MOE_KERNEL=%s: expected old or tiled; using tiled\n", e);
        return e && std::strcmp(e, "old") == 0;
    }();
    return !old_kernel && nc_grouped_mxfp4_tc_supported(0) && (latent_dim & 127) == 0 && (inter_dim & 127) == 0;
#else
    (void)latent_dim; (void)inter_dim;
    return false;
#endif
}

bool nc_moe_scales_ok(const uint8_t* scales, size_t n) {
    unsigned bad = 0;
    for (size_t i = 0; i < n; ++i) bad |= static_cast<uint8_t>(scales[i] - 2) > 125;   // no early exit: this vectorises
    return bad == 0;
}

int nc_mxfp4_experts_tiled(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, const GpuExpertGroup* h_groups, int n_groups,
                           const int32_t* d_group_tok_ids, const float* d_group_weights,
                           __nv_bfloat16* latent_tiled, __nv_bfloat16* inter_scratch, int scratch_tasks, long long* accum_fixed,
                           int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream) {
    constexpr int NW = 2;
    const float inv = 1.0f / clamp_scale;
    int passes = 0;
    for (int a = 0; a < n_groups; ++passes) {
        const int task0 = h_groups[a].tok_offset;
        int b = a + 1;
        while (b < n_groups && ((h_groups[b].tok_offset + h_groups[b].count + 15) & ~15) - task0 <= scratch_tasks) ++b;
        const GpuExpertGroup* g = d_groups + a;
        const int n = b - a;
        k_moe_gather_tiled<<<dim3(8, n), 64, 0, stream>>>(reinterpret_cast<const uint4*>(latent_in), g, d_group_tok_ids,
                                                          reinterpret_cast<uint4*>(latent_tiled), task0, latent_dim);
        k_mxfp4_moe_tiled<NW, false><<<dim3(inter_dim / (16 * NW), n), 32, 0, stream>>>(
            latent_tiled, g, d_group_tok_ids, d_group_weights, inter_scratch, task0, inter_dim, latent_dim, clamp_scale, inv);
        k_mxfp4_moe_tiled<NW, true><<<dim3(latent_dim / (16 * NW), n), 32, 0, stream>>>(
            inter_scratch, g, d_group_tok_ids, d_group_weights, accum_fixed, task0, inter_dim, latent_dim, clamp_scale, inv);
        a = b;
    }
    return passes;
}

void nc_moe_accum_to_f32(const long long* accum_fixed, float* latent_accum, int64_t n, cudaStream_t stream) {
    k_moe_accum_to_f32<<<(unsigned)((n + 255) / 256), 256, 0, stream>>>(accum_fixed, latent_accum, n);
}

void nc_moe_activation_check(uint32_t* d_counts, float clamp_scale, cudaStream_t stream) {
    constexpr uint32_t kPerLaunch = 1u << 27;
    for (uint32_t b = 0; b < 0x80000000u; b += kPerLaunch)
        k_moe_act_check<<<kPerLaunch / 8 / 256, 256, 0, stream>>>(b, d_counts, clamp_scale, 1.0f / clamp_scale);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

// nc_draft_top1_f32: 32 blocks each find their maximum (ties: the lower id) and the sum of exp(logit - maximum); one wave joins them.
__global__ void __launch_bounds__(256) k_draft_top1_p1(const float* __restrict__ logits, int V, float* __restrict__ scratch) {
    __shared__ float s_v[8], s_s[8];
    __shared__ int32_t s_i[8];
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    float bv = -FLT_MAX, sum = 0.0f;
    int32_t bi = 0;
    for (int i = blockIdx.x * 256 + tid; i < V; i += gridDim.x * 256) {
        const float v = logits[i];
        if (v > bv) { sum = sum * __expf(bv - v) + 1.0f; bv = v; bi = i; }
        else sum += __expf(v - bv);
    }
    auto join = [](float& v, int32_t& i, float& s, float ov, int32_t oi, float os) {
        const float m = fmaxf(v, ov);
        s = s * __expf(v - m) + os * __expf(ov - m);
        if (ov > v || (ov == v && oi < i)) i = oi;
        v = m;
    };
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        join(bv, bi, sum, __shfl_xor_sync(0xFFFFFFFFu, bv, off), __shfl_xor_sync(0xFFFFFFFFu, bi, off), __shfl_xor_sync(0xFFFFFFFFu, sum, off));
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; s_s[wid] = sum; }
    __syncthreads();
    if (tid == 0) {
        for (int w = 1; w < 8; ++w) join(bv, bi, sum, s_v[w], s_i[w], s_s[w]);
        scratch[blockIdx.x] = bv;
        scratch[32 + blockIdx.x] = sum;
        reinterpret_cast<int32_t*>(scratch)[64 + blockIdx.x] = bi;
    }
}
__global__ void __launch_bounds__(32) k_draft_top1_p2(const float* __restrict__ scratch, int32_t* __restrict__ out) {
    const int b = threadIdx.x;
    float v = scratch[b], s = scratch[32 + b];
    int32_t i = reinterpret_cast<const int32_t*>(scratch)[64 + b];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, off), os = __shfl_xor_sync(0xFFFFFFFFu, s, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
        const float m = fmaxf(v, ov);
        s = s * __expf(v - m) + os * __expf(ov - m);
        if (ov > v || (ov == v && oi < i)) i = oi;
        v = m;
    }
    if (b == 0) { out[0] = i; reinterpret_cast<float*>(out)[1] = 1.0f / s; }
}
void nc_draft_top1_f32(const float* logits, int V, int32_t* out, float* scratch, cudaStream_t stream) {
    k_draft_top1_p1<<<32, 256, 0, stream>>>(logits, V, scratch);
    k_draft_top1_p2<<<1, 32, 0, stream>>>(scratch, out);
}

__device__ __forceinline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Open interval (0, 1) so logf(-logf(u)) is always finite
    return ((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
}

__global__ void k_sample_gumbel_f32_p1(const float* __restrict__ logits, int V,
                                       const float* __restrict__ d_max_val,
                                       float inv_temp, float min_log_cut_off, uint64_t seed,
                                       float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -logf(-logf(u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    k_sample_gumbel_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, d_out_val, inv_t, min_off, seed, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void k_filter_logits_f32(const float* __restrict__ logits, int V,
                                    const float* __restrict__ d_max_val, float min_log_cut_off,
                                    int32_t* __restrict__ d_cand_cnt,
                                    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_id,
                                    int max_cands) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = atomicAdd(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float min_off = temp * logf(eff_min_p);
    k_filter_logits_f32<<<32, 256, 0, stream>>>(
        logits, V, d_max_val, min_off, d_cand_cnt, d_cand_val, d_cand_id, max_cands);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ULL;
#endif
}

// Decode profiler clock (nc_profile.hpp): one thread writes the GPU's constant-rate clock. A kernel on an in-order stream
// starts only after the work before it finished, so consecutive stamps bracket that work (events on HIP/Windows do not:
// their timestamps can come before the preceding kernel ends).
__global__ void k_nc_prof_stamp(unsigned long long* dst) {
#if defined(__HIP_PLATFORM_AMD__)
    *dst = (unsigned long long)wall_clock64();
#elif defined(__CUDA_ARCH__)
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    *dst = t;
#endif
}

void nc_prof_stamp(unsigned long long* dst, cudaStream_t stream) {
    k_nc_prof_stamp<<<1, 1, 0, stream>>>(dst);
}

// nc_copy_segments: one block; 16-byte words when a segment allows it, bytes otherwise; then the optional sequence word, after
// a system-scope fence by every thread, so the host that sees the word also sees every byte copied before it.
__global__ void __launch_bounds__(256) k_copy_segments(NcCopySegs c, unsigned int* flag, unsigned int seq) {
    for (int i = 0; i < c.n; ++i) {
        const NcCopySeg s = c.seg[i];
        const uintptr_t align = (uintptr_t)s.src | (uintptr_t)s.dst | (uintptr_t)s.bytes;
        if ((align & 15u) == 0) {
            const uint4* a = static_cast<const uint4*>(s.src);
            uint4* b = static_cast<uint4*>(s.dst);
            for (uint32_t j = threadIdx.x; j < s.bytes / 16u; j += blockDim.x) b[j] = a[j];
        } else {
            const uint8_t* a = static_cast<const uint8_t*>(s.src);
            uint8_t* b = static_cast<uint8_t*>(s.dst);
            for (uint32_t j = threadIdx.x; j < s.bytes; j += blockDim.x) b[j] = a[j];
        }
    }
    if (flag) {
        __threadfence_system();
        __syncthreads();
        if (threadIdx.x == 0) *reinterpret_cast<volatile unsigned int*>(flag) = seq;
    }
}

void nc_copy_segments(const NcCopySegs& segs, cudaStream_t stream, unsigned int* flag, unsigned int seq) {
    if (segs.n <= 0 && !flag) return;
    k_copy_segments<<<1, 256, 0, stream>>>(segs, flag, seq);
}

// nc_copy_mapped: one segment on many blocks, in 16-byte words (the last word may reach up to 15 bytes past the segment).
__global__ void k_copy_mapped(const uint4* __restrict__ src, uint4* __restrict__ dst, uint32_t words) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < words) dst[i] = src[i];
}
void nc_copy_mapped(const void* src, void* dst, size_t bytes, cudaStream_t stream) {
    const uint32_t words = (uint32_t)((bytes + 15) / 16);
    if (words > 0) k_copy_mapped<<<(words + 255) / 256, 256, 0, stream>>>(static_cast<const uint4*>(src), static_cast<uint4*>(dst), words);
}

// nc_copy_table: a block copies kCopyTablePiece bytes of one segment.
constexpr uint32_t kCopyTablePiece = 16384;
struct NcCopyTable { NcCopySeg seg[kMaxCopyTable]; };
__global__ void k_copy_table(NcCopyTable c, int n) {
    uint32_t piece = blockIdx.x;
    for (int i = 0; i < n; ++i) {
        const uint32_t pieces = (c.seg[i].bytes + kCopyTablePiece - 1) / kCopyTablePiece;
        if (piece >= pieces) { piece -= pieces; continue; }
        const uint4* a = static_cast<const uint4*>(c.seg[i].src);
        uint4* b = static_cast<uint4*>(c.seg[i].dst);
        const uint32_t w0 = piece * (kCopyTablePiece / 16), w1 = min(c.seg[i].bytes / 16u, w0 + kCopyTablePiece / 16);
        for (uint32_t w = w0 + threadIdx.x; w < w1; w += blockDim.x) b[w] = a[w];
        return;
    }
}
void nc_copy_table(const std::vector<NcCopySeg>& segs, cudaStream_t stream) {
    for (size_t at = 0; at < segs.size(); at += kMaxCopyTable) {
        NcCopyTable c;
        const int n = (int)std::min<size_t>(kMaxCopyTable, segs.size() - at);
        uint32_t pieces = 0;
        for (int i = 0; i < n; ++i) { c.seg[i] = segs[at + (size_t)i]; pieces += (c.seg[i].bytes + kCopyTablePiece - 1) / kCopyTablePiece; }
        if (pieces > 0) k_copy_table<<<pieces, 256, 0, stream>>>(c, n);
    }
}

// --microbench-copies: GPU-timeline cost of the small transfers and markers a decode step queues on its compute stream,
// alone and while another stream keeps the copy engine busy with expert-sized host-to-device copies (LRU promotions).
__global__ void k_mb_touch(float* p) {
    if (threadIdx.x == 0) p[0] += 1.0f;
}

__global__ void k_mb_copy(const float* __restrict__ src, float* __restrict__ dst, int n) {
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}

int nc_microbench_small_copies(int dev) {
    cudaSetDevice(dev);
    const double ns_tick = nc_prof_clock_ns_per_tick(dev);
    if (ns_tick <= 0.0) { std::fprintf(stderr, "[mb] no device clock\n"); return 1; }
    const int n_small = 800;                       // floats: the router readback / CPU expert output of one token (3.2 KB)
    const size_t small_b = (size_t)n_small * sizeof(float);
    const size_t big_b = 3342336;                  // one MXFP4 expert of the model (w1 + w2 + scales)
    const int n_big = 8, reps = 200;
    cudaStream_t s = nullptr, c = nullptr;
    cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    cudaStreamCreateWithFlags(&c, cudaStreamNonBlocking);
    float *d_a = nullptr, *d_b = nullptr, *h_pin = nullptr, *h_map = nullptr, *d_map = nullptr;
    uint8_t *h_big = nullptr, *d_big = nullptr;
    unsigned long long* d_st = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_a), 1 << 20);
    cudaMalloc(reinterpret_cast<void**>(&d_b), 1 << 20);
    cudaMallocHost(reinterpret_cast<void**>(&h_pin), 1 << 16);
    cudaHostAlloc(reinterpret_cast<void**>(&h_map), 1 << 16, cudaHostAllocMapped);
    cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_map), h_map, 0);
    cudaMallocHost(reinterpret_cast<void**>(&h_big), big_b * n_big);
    cudaMalloc(reinterpret_cast<void**>(&d_big), big_b * n_big);
    cudaMalloc(reinterpret_cast<void**>(&d_st), sizeof(unsigned long long) * 2 * reps);
    std::memset(h_pin, 0, 1 << 16);
    std::memset(h_map, 0, 1 << 16);
    cudaMemset(d_a, 0, 1 << 20);
    cudaEvent_t ev_t = nullptr, ev_nt = nullptr;
    cudaEventCreate(&ev_t);
    cudaEventCreateWithFlags(&ev_nt, cudaEventDisableTiming);
    if (cudaGetLastError() != cudaSuccess || !d_a || !d_b || !h_pin || !h_map || !d_map || !h_big || !d_big || !d_st) {
        std::fprintf(stderr, "[mb] allocation failed\n");
        return 1;
    }
    struct Op { const char* name; int kind; };
    const Op ops[] = {
        {"nothing (stamp to stamp)", 0}, {"tiny kernel (1 block)", 1}, {"H2D 3.2 KB from pinned", 2},
        {"D2H 3.2 KB to pinned", 3}, {"memset 3.2 KB", 4}, {"D2D 3.2 KB", 5}, {"event record (timing)", 6},
        {"event record (no timing)", 7}, {"kernel reads 3.2 KB of mapped host memory", 8},
        {"kernel writes 3.2 KB to mapped host memory", 9}};
    auto run_op = [&](int kind) {
        switch (kind) {
            case 1: k_mb_touch<<<1, 32, 0, s>>>(d_a); break;
            case 2: cudaMemcpyAsync(d_a, h_pin, small_b, cudaMemcpyHostToDevice, s); break;
            case 3: cudaMemcpyAsync(h_pin, d_a, small_b, cudaMemcpyDeviceToHost, s); break;
            case 4: cudaMemsetAsync(d_b, 0, small_b, s); break;
            case 5: cudaMemcpyAsync(d_b, d_a, small_b, cudaMemcpyDeviceToDevice, s); break;
            case 6: cudaEventRecord(ev_t, s); break;
            case 7: cudaEventRecord(ev_nt, s); break;
            case 8: k_mb_copy<<<1, 256, 0, s>>>(d_map, d_b, n_small); break;
            case 9: k_mb_copy<<<1, 256, 0, s>>>(d_a, d_map + 4096, n_small); break;
            default: break;
        }
    };
    std::vector<unsigned long long> st((size_t)2 * reps);
    auto med = [](std::vector<double> v, double p) {
        std::sort(v.begin(), v.end());
        return v.empty() ? 0.0 : v[std::min(v.size() - 1, (size_t)(p * (double)(v.size() - 1) + 0.5))];
    };
    // third condition: 6 CPU threads stream a 512 MB buffer (what the CPU expert pool does to DRAM during a decode step)
    std::vector<uint8_t> dram((size_t)512 << 20, 1);
    std::atomic<bool> load_on{false}, load_stop{false};
    std::vector<std::thread> loaders;
    for (int t = 0; t < 6; ++t) {
        loaders.emplace_back([&, t]() {
            volatile uint64_t sink = 0;
            const size_t per = dram.size() / 6 / 8;
            const uint64_t* p = reinterpret_cast<const uint64_t*>(dram.data()) + (size_t)t * per;
            while (!load_stop.load()) {
                if (!load_on.load()) { std::this_thread::sleep_for(std::chrono::milliseconds(1)); continue; }   // off: no CPU load
                uint64_t s0 = 0;
                for (size_t i = 0; i < per && load_on.load(std::memory_order_relaxed); i += 8) s0 += p[i];
                sink = sink + s0;
            }
        });
    }
    std::fprintf(stderr, "[mb] GPU-timeline cost on the compute stream (us; stamp to stamp, median / p90), host enqueue (us, median)\n");
    std::fprintf(stderr, "[mb] %-44s %17s %25s %22s %13s\n", "", "idle copy engine", "copy engine busy (3.3 MB)",
                 "6 CPU threads on DRAM", "host enqueue");
    for (const auto& op : ops) {
        double res[3][2] = {};
        std::vector<double> host_us;
        for (int bg = 0; bg < 3; ++bg) {
            cudaStreamSynchronize(s);
            cudaStreamSynchronize(c);
            load_on.store(bg == 2);
            if (bg == 2) std::this_thread::sleep_for(std::chrono::milliseconds(20));
            if (bg == 1) {   // ~120 expert copies (~16 ms at 25 GB/s) keep the engine busy through the measurement
                for (int i = 0; i < 120; ++i) {
                    cudaMemcpyAsync(d_big + (size_t)(i % n_big) * big_b, h_big + (size_t)(i % n_big) * big_b, big_b,
                                    cudaMemcpyHostToDevice, c);
                }
            }
            for (int r = 0; r < reps; ++r) {
                nc_prof_stamp(d_st + 2 * r, s);
                const auto h0 = std::chrono::steady_clock::now();
                run_op(op.kind);
                const auto h1 = std::chrono::steady_clock::now();
                if (!bg) host_us.push_back(std::chrono::duration<double, std::micro>(h1 - h0).count());
                nc_prof_stamp(d_st + 2 * r + 1, s);
            }
            cudaStreamSynchronize(s);
            cudaMemcpy(st.data(), d_st, sizeof(unsigned long long) * 2 * reps, cudaMemcpyDeviceToHost);
            std::vector<double> d;
            for (int r = 10; r < reps; ++r) d.push_back((double)(int64_t)(st[2 * r + 1] - st[2 * r]) * ns_tick * 1e-3);
            res[bg][0] = med(d, 0.5);
            res[bg][1] = med(d, 0.9);
        }
        cudaStreamSynchronize(c);
        load_on.store(false);
        std::fprintf(stderr, "[mb] %-44s %8.1f / %6.1f %12.1f / %10.1f %11.1f / %8.1f %13.1f\n", op.name, res[0][0], res[0][1],
                     res[1][0], res[1][1], res[2][0], res[2][1], med(host_us, 0.5));
    }
    load_stop.store(true);
    for (auto& t : loaders) t.join();
    const cudaError_t e = cudaGetLastError();
    std::fprintf(stderr, "[mb] %s\n", e == cudaSuccess ? "done" : cudaGetErrorString(e));
    cudaFree(d_a); cudaFree(d_b); cudaFreeHost(h_pin); cudaFreeHost(h_map); cudaFreeHost(h_big); cudaFree(d_big); cudaFree(d_st);
    cudaEventDestroy(ev_t); cudaEventDestroy(ev_nt);
    cudaStreamDestroy(s); cudaStreamDestroy(c);
    return e == cudaSuccess ? 0 : 1;
}

double nc_prof_clock_ns_per_tick(int dev) {
#if defined(__HIP_PLATFORM_AMD__)
    int khz = 0;
    if (hipDeviceGetAttribute(&khz, hipDeviceAttributeWallClockRate, dev) != hipSuccess || khz <= 0) {
        (void)hipGetLastError();
        return 0.0;
    }
    return 1.0e6 / (double)khz;
#else
    (void)dev;
    return 1.0;   // %globaltimer counts nanoseconds
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
        int ticket = atomicAdd_system(d_blocks_finished, 1);
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}

}  // namespace strata::nemochonk
