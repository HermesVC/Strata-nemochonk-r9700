// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "nc_draft_policy.hpp"
#include "nc_config.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_kernels.cuh"
#include "nc_vision_gpu.hpp"
#include "nc_vision_host_ops.hpp"
#include "nc_tekken.hpp"
#include "nc_tile_quant.hpp"

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <string>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
// IEEE half bits to float (host; normals, subnormals, inf / NaN)
static inline float h16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1F;
    const uint32_t man = h & 0x3FFu;
    float v;
    if (exp == 0) v = std::ldexp((float)man, -24);
    else if (exp == 31) v = man ? NAN : INFINITY;
    else v = std::ldexp((float)(man | 0x400u), exp - 25);
    return sign ? -v : v;
}

static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

// The one-wave recurrence (impl 1) against the 4-wave block kernel (impl 0) on the same inputs: only
// the summation order of the 128-dim dot products differs, so the outputs (BF16) and the final state (FP32) must agree to
// rounding. T = 1 and 4 (decode, verify windows, with the state history) and 4096 (a prompt chunk); both key layouts.
static bool test_gdp_recurrence_wave_vs_block() {
    const int H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    bool ok = true;
    for (int T : {1, 4, 4096}) {
        for (int outer = 0; outer < 2; ++outer) {
            auto rand_bf16 = [&](size_t n) {
                std::vector<uint16_t> v(n);
                for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
                return v;
            };
            auto hq = rand_bf16((size_t)T * H * dk), hk = rand_bf16((size_t)T * H * hh * dk);
            auto hv = rand_bf16((size_t)T * H * hh * dv), hdec = rand_bf16((size_t)T * H), hbet = rand_bf16((size_t)T * H * hh);
            std::vector<float> hA(H), hdt(H), hs0((size_t)H * dv * dk);
            for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }
            for (auto& x : hs0) x = 0.2f * nd(rng);
            const bool hist = (T <= 4);
            __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
            float *dA, *ddt, *dssm, *dhist = nullptr;
            cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
            cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, (size_t)T * H * dv * 2);
            cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, hs0.size() * 4);
            if (hist) cudaMalloc(&dhist, (size_t)T * hs0.size() * 4);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
            std::vector<uint16_t> out[2];
            std::vector<float> st[2], hs[2];
            double ms[2] = {0, 0};
            for (int impl = 0; impl < 2; ++impl) {
                const int reps = (T >= 1024) ? 3 : 1;
                for (int rep = 0; rep < reps; ++rep) {
                    cudaMemcpy(dssm, hs0.data(), hs0.size() * 4, cudaMemcpyHostToDevice);
                    cudaMemset(dout, 0xFF, (size_t)T * H * dv * 2);   // NaNs: an output a kernel misses shows
                    if (dhist) cudaMemset(dhist, 0xFF, (size_t)T * hs0.size() * 4);
                    cudaDeviceSynchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0,
                                      dhist, false, outer == 1, impl);
                    cudaDeviceSynchronize();
                    const double m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    ms[impl] = (rep == 0) ? m : std::min(ms[impl], m);
                }
                out[impl].resize((size_t)T * H * dv);
                st[impl].resize(hs0.size());
                cudaMemcpy(out[impl].data(), dout, out[impl].size() * 2, cudaMemcpyDeviceToHost);
                cudaMemcpy(st[impl].data(), dssm, st[impl].size() * 4, cudaMemcpyDeviceToHost);
                if (hist) {
                    hs[impl].resize((size_t)T * hs0.size());
                    cudaMemcpy(hs[impl].data(), dhist, hs[impl].size() * 4, cudaMemcpyDeviceToHost);
                }
            }
            for (int impl = 1; impl < 2; ++impl) {
                double max_rel_out = 0, max_rel_st = 0, max_rel_hist = 0;
                size_t bf16_diff = 0;
                for (size_t i = 0; i < out[0].size(); ++i) {
                    const float a = bf16_to_f32(out[0][i]), b = bf16_to_f32(out[impl][i]);
                    if (out[0][i] != out[impl][i]) ++bf16_diff;
                    if (std::isnan(a) || std::isnan(b)) { max_rel_out = INFINITY; continue; }   // an output never written
                    max_rel_out = std::max(max_rel_out, (double)std::abs(a - b) / (std::abs(a) + 1e-3));
                }
                for (size_t i = 0; i < st[0].size(); ++i)
                    max_rel_st = std::max(max_rel_st, (double)std::abs(st[0][i] - st[impl][i]) / (std::abs(st[0][i]) + 1e-3));
                for (size_t i = 0; i < hs[0].size(); ++i) {
                    if (std::isnan(hs[0][i]) || std::isnan(hs[impl][i])) { max_rel_hist = INFINITY; continue; }
                    max_rel_hist = std::max(max_rel_hist, (double)std::abs(hs[0][i] - hs[impl][i]) / (std::abs(hs[0][i]) + 1e-3));
                }
                const bool pass = max_rel_out < 2e-2 && max_rel_st < 1e-4 && max_rel_hist < 1e-4;
                std::printf("[%s] GDP recurrence wave vs block, T=%d %s: out bf16 differ %zu/%zu (max rel %.2e), state max rel %.2e%s; "
                            "%.3f ms vs %.3f ms (%.1fx)\n", pass ? "PASS" : "FAIL", T, outer ? "hh_outer" : "hh_inner",
                            bf16_diff, out[0].size(), max_rel_out, max_rel_st,
                            hist ? (std::string(", history max rel ") + std::to_string(max_rel_hist)).c_str() : "",
                            ms[impl], ms[0], ms[0] / std::max(ms[impl], 1e-6));
                ok &= pass;
            }
            cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
            cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
            if (dhist) cudaFree(dhist);
        }
    }
    return ok;
}

// The prompt-chunk GDP kernels: the convolution cut into segments gives the bits of the one it replaces (output and carried state); the
// recurrence 8 tokens at a time is as close to fp64 as the token-by-token kernel.
static bool test_gdp_prompt() {
    if (!nc_gdp_prompt_kernels(128, 64, 3)) { std::printf("[SKIP] GDP prompt kernels: not on this device\n"); return true; }
    const int H = 24, dk = 128, dv = 64, hh = 3, DQ = H * dk, DK = H * hh * dk, DV = H * hh * dv;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.6f);
    bool ok = true;
    for (int T : {33, 64, 1000, 4096}) {
        auto up = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(nd(rng));
            __nv_bfloat16* d; cudaMalloc(&d, n * 2); cudaMemcpy(d, v.data(), n * 2, cudaMemcpyHostToDevice);
            return d;
        };
        auto down = [](const void* d, size_t bytes) {
            std::vector<uint8_t> h(bytes); cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost); return h;
        };
        __nv_bfloat16 *q = up((size_t)T * DQ), *k = up((size_t)T * DK), *v = up((size_t)T * DV);
        __nv_bfloat16 *wq = up((size_t)DQ * 4), *wk = up((size_t)DK * 4), *wv = up((size_t)DV * 4);
        __nv_bfloat16 *dec = up((size_t)T * H), *bet = up((size_t)T * H * hh);
        const int C = DQ + DK + DV;
        __nv_bfloat16* st0 = up((size_t)C * 3);
        std::vector<uint8_t> out[2], state[2], rout[2], rstate[2];
        double ms[4] = {};
        // the engine's layout: one row per token holding q, k, v, decay and beta (the new kernels read it in place)
        const int S = DQ + DK + DV + H + H * hh;
        __nv_bfloat16* fused; cudaMalloc(&fused, (size_t)T * S * 2);
        {
            std::vector<uint16_t> f((size_t)T * S);
            size_t col = 0;
            for (auto [src, n] : {std::pair<__nv_bfloat16*, int>{q, DQ}, {k, DK}, {v, DV}, {dec, H}, {bet, H * hh}}) {
                const std::vector<uint8_t> h = down(src, (size_t)T * n * 2);
                for (int t = 0; t < T; ++t) std::memcpy(&f[(size_t)t * S + col], &h[(size_t)t * n * 2], (size_t)n * 2);
                col += (size_t)n;
            }
            cudaMemcpy(fused, f.data(), f.size() * 2, cudaMemcpyHostToDevice);
        }
        auto timed = [&](double& best, auto&& fn, auto&& reset) {
            for (int rep = 0; rep < 3; ++rep) {
                reset(); cudaDeviceSynchronize();
                const auto t0 = std::chrono::steady_clock::now();
                fn(); cudaDeviceSynchronize();
                const double m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                best = rep == 0 ? m : std::min(best, m);
            }
        };
        __nv_bfloat16 *o, *st, *ro; float *ssm, *ssm0, *A, *dt, *sc;
        cudaMalloc(&o, (size_t)T * C * 2); cudaMalloc(&st, (size_t)C * 3 * 2); cudaMalloc(&ro, (size_t)T * H * dv * 2);
        cudaMalloc(&ssm, (size_t)H * dv * dk * 4); cudaMalloc(&ssm0, (size_t)H * dv * dk * 4);
        cudaMalloc(&A, H * 4); cudaMalloc(&dt, H * 4); cudaMalloc(&sc, (size_t)T * H * 8 * 4);
        std::vector<float> hA(H), hdt(H), hs((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }
        for (auto& x : hs) x = 0.2f * nd(rng);
        cudaMemcpy(A, hA.data(), H * 4, cudaMemcpyHostToDevice); cudaMemcpy(dt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ssm0, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        __nv_bfloat16 *oq = o, *ok_ = o + (size_t)T * DQ, *ov = ok_ + (size_t)T * DK;
        __nv_bfloat16 *sq = st, *sk = st + (size_t)DQ * 3, *sv = sk + (size_t)DK * 3;
        for (int impl = 0; impl < 2; ++impl) {
            timed(ms[impl], [&] {
                if (impl == 0) nc_gdp_conv1d_silu_qkv(q, oq, sq, wq, DQ, k, ok_, sk, wk, DK, v, ov, sv, wv, DV, T, nullptr);
                else           nc_gdp_conv_prompt(fused, oq, sq, wq, DQ, fused + DQ, ok_, sk, wk, DK, fused + DQ + DK, ov, sv, wv, DV, T, S, nullptr);
            }, [&] { cudaMemcpy(st, st0, (size_t)C * 3 * 2, cudaMemcpyDeviceToDevice); cudaMemset(o, 0xFF, (size_t)T * C * 2); });
            out[impl] = down(o, (size_t)T * C * 2); state[impl] = down(st, (size_t)C * 3 * 2);
        }
        for (int outer = 0; outer < 2; ++outer) {
            for (int impl = 0; impl < 2; ++impl) {
                timed(ms[2 + impl], [&] {
                    nc_gdp_recurrence(oq, ok_, ov, impl ? fused + C : dec, impl ? fused + C + H : bet, A, dt, ssm, ro, T, H, dk, dv, hh, -1e30f, nullptr,
                                      nullptr, false, outer == 1, 1, impl ? sc : nullptr, impl ? S : 0);
                }, [&] { cudaMemcpy(ssm, ssm0, hs.size() * 4, cudaMemcpyDeviceToDevice); cudaMemset(ro, 0xFF, (size_t)T * H * dv * 2); });
                rout[impl] = down(ro, (size_t)T * H * dv * 2); rstate[impl] = down(ssm, hs.size() * 4);
            }
            // the recurrence against fp64, two heads (a short run of them for the longest T)
            double eo[2] = {}, es[2] = {}, no = 0, ns = 0;
            {
                const std::vector<uint8_t> hk = down(ok_, (size_t)T * DK * 2), hq = down(oq, (size_t)T * DQ * 2), hv = down(ov, (size_t)T * DV * 2),
                                           hd = down(dec, (size_t)T * H * 2), hb = down(bet, (size_t)T * H * hh * 2);
                auto at = [](const std::vector<uint8_t>& b, size_t i) { return (double)bf16_to_f32(reinterpret_cast<const uint16_t*>(b.data())[i]); };
                for (const int h : {0, 13}) {
                    std::vector<double> S(hs.begin() + (ptrdiff_t)h * dv * dk, hs.begin() + (ptrdiff_t)(h + 1) * dv * dk);
                    for (int t = 0; t < T; ++t) {
                        const size_t th = (size_t)t * H + h;
                        const double d = std::exp(-std::exp((double)hA[h]) * std::log1p(std::exp(at(hd, th) + hdt[h])));
                        for (double& x : S) x *= d;
                        for (int j = 0; j < hh; ++j) {
                            const size_t kh = outer ? ((size_t)t * hh + j) * H + h : th * hh + j;
                            double n = 1e-6, K[128];
                            for (int i = 0; i < dk; ++i) { K[i] = at(hk, kh * dk + i); n += K[i] * K[i]; }
                            for (double& x : K) x /= std::sqrt(n);
                            const double be = 1.0 / (1.0 + std::exp(-at(hb, kh)));
                            for (int r = 0; r < dv; ++r) {
                                double m = 0; double* row = &S[(size_t)r * dk];
                                for (int i = 0; i < dk; ++i) m += row[i] * K[i];
                                const double e = (at(hv, kh * dv + r) - m) * be;
                                for (int i = 0; i < dk; ++i) row[i] += e * K[i];
                            }
                        }
                        double n = 1e-6; for (int i = 0; i < dk; ++i) n += at(hq, th * dk + i) * at(hq, th * dk + i);
                        const double qs = 1.0 / std::sqrt(n * 128.0);
                        for (int r = 0; r < dv; ++r) {
                            double o_ = 0; for (int i = 0; i < dk; ++i) o_ += S[(size_t)r * dk + i] * at(hq, th * dk + i) * qs;
                            for (int m = 0; m < 2; ++m) eo[m] += std::pow(at(rout[m], th * dv + r) - o_, 2);
                            no += o_ * o_;
                        }
                    }
                    for (int m = 0; m < 2; ++m) for (int i = 0; i < dv * dk; ++i) es[m] += std::pow((double)reinterpret_cast<const float*>(rstate[m].data())[(size_t)h * dv * dk + i] - S[(size_t)i], 2);
                    for (double x : S) ns += x * x;
                }
                for (int m = 0; m < 2; ++m) { eo[m] = std::sqrt(eo[m] / no); es[m] = std::sqrt(es[m] / ns); }
            }
            const bool pass = out[0] == out[1] && state[0] == state[1] && eo[1] < 1.02 * eo[0] && es[1] < 5e-7;
            ok = ok && pass;
            std::printf("[%s] GDP prompt kernels, T=%d %s: conv %s, state %s; recurrence rms error vs fp64: output %.3e (token by token %.3e), state %.1e (%.1e); "
                        "conv %.3f -> %.3f ms, recurrence %.3f -> %.3f ms\n", pass ? "PASS" : "FAIL", T, outer ? "hh_outer" : "hh_inner",
                        out[0] == out[1] ? "equal" : "DIFFERS", state[0] == state[1] ? "equal" : "DIFFERS", eo[1], eo[0], es[1], es[0], ms[0], ms[1], ms[2], ms[3]);
        }
        for (void* p : {(void*)q, (void*)k, (void*)v, (void*)wq, (void*)wk, (void*)wv, (void*)dec, (void*)bet, (void*)st0, (void*)o, (void*)st, (void*)ro,
                        (void*)ssm, (void*)ssm0, (void*)A, (void*)dt, (void*)sc, (void*)fused}) cudaFree(p);
    }
    return ok;
}

// Two stream reads in one pass give the bytes of two single ones.
static bool test_wide_read2() {
    const int T = 37, H = 3072, R = 3;
    std::mt19937 rng(8);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> st((size_t)T * R * H), par(6);
    std::vector<uint16_t> nw(2 * H);
    for (auto& x : st) x = nd(rng);
    for (auto& x : par) x = nd(rng);
    for (auto& x : nw) x = f32_to_bf16(1.0f + 0.1f * nd(rng));
    float *ds, *dp; __nv_bfloat16 *dn, *o;
    cudaMalloc(&ds, st.size() * 4); cudaMalloc(&dp, 24); cudaMalloc(&dn, nw.size() * 2); cudaMalloc(&o, (size_t)T * H * 4 * 2);
    cudaMemcpy(ds, st.data(), st.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dp, par.data(), 24, cudaMemcpyHostToDevice);
    cudaMemcpy(dn, nw.data(), nw.size() * 2, cudaMemcpyHostToDevice);
    const size_t n = (size_t)T * H;
    nc_wide_read_rmsnorm(ds, dp, dn, o, T, H, R, 1e-5f, nullptr);
    nc_wide_read_rmsnorm(ds, dp + 3, dn + H, o + n, T, H, R, 1e-5f, nullptr);
    nc_wide_read2_rmsnorm(ds, {dp, dn, o + 2 * n}, {dp + 3, dn + H, o + 3 * n}, T, H, R, 1e-5f, nullptr);
    std::vector<uint16_t> h(4 * n);
    cudaMemcpy(h.data(), o, h.size() * 2, cudaMemcpyDeviceToHost);
    const bool ok = std::memcmp(h.data(), h.data() + 2 * n, 2 * n * 2) == 0 && h[0] != h[n];
    std::printf("[%s] two stream reads at once = two single reads\n", ok ? "PASS" : "FAIL");
    for (void* p : {(void*)ds, (void*)dp, (void*)dn, (void*)o}) cudaFree(p);
    return ok;
}

// The draft's token and probability against the host: argmax with ties to the lower id, softmax in fp64.
static bool test_draft_top1() {
    std::mt19937 rng(77);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    for (const int V : {1000, 65536, 262144}) {
        for (int kind = 0; kind < 3; ++kind) {
            std::vector<float> h((size_t)V);
            for (auto& x : h) x = nd(rng);
            if (kind == 1) { h[(size_t)V / 3] = 25.0f; h[(size_t)V / 2] = 25.0f; }        // a tie
            if (kind == 2) h[(size_t)V - 1] = 60.0f;                                       // one sure token
            float *d, *scr; int32_t* o;
            cudaMalloc(&d, h.size() * 4); cudaMalloc(&scr, 96 * 4); cudaMalloc(&o, 8);
            cudaMemcpy(d, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            nc_draft_top1_f32(d, V, o, scr, nullptr);
            struct { int32_t id; float p; } r;
            cudaMemcpy(&r, o, 8, cudaMemcpyDeviceToHost);
            const int want = (int)(std::max_element(h.begin(), h.end()) - h.begin());
            double sum = 0.0; for (float x : h) sum += std::exp((double)x - (double)h[(size_t)want]);
            const bool pass = r.id == want && std::fabs((double)r.p * sum - 1.0) < 1e-5;
            if (!pass) std::printf("  V %d case %d: id %d (want %d), p %.7g (want %.7g)\n", V, kind, r.id, want, r.p, 1.0 / sum);
            ok = ok && pass;
            cudaFree(d); cudaFree(scr); cudaFree(o);
        }
    }
    std::printf("[%s] draft token and its probability\n", ok ? "PASS" : "FAIL");
    return ok;
}

// The draft policy on synthetic steps: its times stay positive and it earns nearly what the best fixed depth does (in the likely regimes more),
// even where a draft costs three times the plain step (the last one: only its probes lose there).
static bool test_draft_policy() {
    bool ok = true;
    double worst = 1e9;
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    for (const auto& [base, slope, noise] : {std::array<double, 3>{18, 3, 0.1}, {18, 3, 0.3}, {10, 8, 0.25}, {20, 0.5, 0.2}, {5, 14, 0.3}}) {
        for (const int max_d : {2, 3, 5}) {
            for (const double sure : {0.2, 0.6, 0.9}) {                       // the share of tokens the head is sure of
                auto draw = [&](float& p) { const bool s = u(rng) < sure; p = (float)(s ? 0.9 + 0.1 * u(rng) : 0.45 * u(rng)); return u(rng) < p; };
                auto time = [&](int m) { return std::max(1.0, (base + slope * m) * (1.0 + noise * nd(rng)) + (u(rng) < 0.005 ? 200.0 : 0.0)); };
                double fixed = 0.0;
                for (int d = 0; d <= max_d; ++d) {
                    double tok = 0, ms = 0;
                    for (int i = 0; i < 4000; ++i) { int a = 0; bool alive = true; for (int k = 0; k < d; ++k) { float p; alive = draw(p) && alive; a += alive; } tok += 1 + a; ms += 1.4 * d + time(d); }
                    fixed = std::max(fixed, tok / ms);
                }
                MtpDraftPolicy pol;
                double tok = 0, ms = 0;
                for (int i = 0; i < 6000; ++i) {
                    pol.begin(max_d);
                    std::vector<float> conf; std::vector<uint8_t> hit;
                    while (pol.more(conf, max_d)) { float p; hit.push_back(draw(p)); conf.push_back(p); }
                    const int kept = pol.keep(conf);
                    ok = ok && kept >= 0 && kept <= (int)conf.size() && (int)conf.size() <= max_d;
                    int a = 0; while (a < kept && hit[(size_t)a]) ++a;
                    const double td = 1.4 * (double)conf.size(), tv = time(kept);
                    pol.observe(conf, kept, a, td, tv);
                    ok = ok && pol.ms > 0.0 && pol.st > 0.0 && pol.verify_ms(0) > 0.0 && pol.rate() > 0.0;
                    if (i >= 2000) { tok += 1 + a; ms += td + tv; }
                }
                worst = std::min(worst, tok / ms / fixed);
            }
        }
    }
    ok = ok && worst > 0.8;
    std::printf("[%s] draft policy: times positive, at least %.2f of the best fixed depth's tokens per ms\n", ok ? "PASS" : "FAIL", worst);
    return ok;
}

// The parts of the draft policy that steady regimes do not need, each against the case it is there for (without that part: the number behind it):
// learnt acceptance, the probes, the damping of slow drafts and of slow steps.  A draft of probability p is accepted with trust * p.
static bool test_draft_policy_changes() {
    struct Case { const char* what; double base, slope, trust0, trust, draft_stall, step_stall, least; };
    const Case cases[] = {{"overconfident head", 18, 3, 0.25, 0.25, 0, 0, 0.95},       // 0.78
                          {"drafts stop paying", 12, 6, 1.0, 0.1, 0, 0, 0.90},         // 0.48
                          {"drafts start to pay", 18, 3, 0.02, 1.0, 0, 0, 1.00},       // 0.65
                          {"slow drafts", 18, 3, 1.0, 1.0, 400, 0, 1.05},              // 0.90
                          {"slow steps", 18, 3, 1.0, 1.0, 0, 2000, 1.05}};             // 1.01
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    std::normal_distribution<double> nd(0.0, 1.0);
    const int max_d = 3;
    bool ok = true;
    std::string line;
    for (const Case& c : cases) {
        auto draw = [&](float& p, double trust) { p = (float)(u(rng) < 0.7 ? 0.9 + 0.1 * u(rng) : 0.45 * u(rng)); return u(rng) < trust * p; };
        auto cost = [&](int drafts, int kept) { return 1.4 * drafts + c.base + c.slope * kept; };     // without the stalls: they are nobody's fault
        double fixed = 0.0, mean = 0.0;
        for (int d = 0; d <= max_d; ++d) {
            double tok = 0;
            for (int i = 0; i < 8000; ++i) { bool alive = true; for (int k = 0; k < d; ++k) { float p; alive = draw(p, c.trust) && alive; tok += alive; } tok += 1; }
            fixed = std::max(fixed, tok / 8000 / cost(d, d));
        }
        for (int rep = 0; rep < 8; ++rep) {
            MtpDraftPolicy pol;
            double tok = 0, ms = 0;
            for (int i = 0; i < 6000; ++i) {
                pol.begin(max_d);
                std::vector<float> conf; std::vector<uint8_t> hit;
                while (pol.more(conf, max_d)) { float p; hit.push_back(draw(p, i < 2000 ? c.trust0 : c.trust)); conf.push_back(p); }
                const int n = (int)conf.size(), kept = pol.keep(conf);
                int a = 0; while (a < kept && hit[(size_t)a]) ++a;
                pol.observe(conf, kept, a, 1.4 * n + (n && u(rng) < 0.01 ? c.draft_stall : 0.0),
                            std::max(1.0, (c.base + c.slope * kept) * (1.0 + 0.1 * nd(rng))) + (u(rng) < 0.01 ? c.step_stall : 0.0));
                if (i >= 3000) { tok += 1 + a; ms += cost(n, kept); }
            }
            mean += tok / ms / fixed / 8;
        }
        ok = ok && mean > c.least;
        char buf[96]; std::snprintf(buf, sizeof buf, "%s%s %.2f", line.empty() ? "" : ", ", c.what, mean);
        line += buf;
    }
    std::printf("[%s] draft policy, against the best fixed depth: %s\n", ok ? "PASS" : "FAIL", line.c_str());
    return ok;
}

// nc_copy_table: segments of every size around a piece, more of them than one launch takes, land where they should and nowhere else.
static bool test_copy_table() {
    const size_t N = 40u << 20;
    std::vector<uint32_t> src(N / 4), want(N / 4, 0xDEADBEEFu), got(N / 4);
    std::mt19937 rng(12);
    for (auto& x : src) x = rng();
    uint8_t *a, *b;
    cudaMalloc(&a, N); cudaMalloc(&b, N);
    cudaMemcpy(a, src.data(), N, cudaMemcpyHostToDevice);
    cudaMemcpy(b, want.data(), N, cudaMemcpyHostToDevice);
    std::vector<NcCopySeg> segs;
    size_t at = 0;
    for (int i = 0; i < 150; ++i) {
        const uint32_t bytes = i % 5 == 0 ? 786432u : i % 5 == 1 ? 16u : i % 5 == 2 ? 16384u : i % 5 == 3 ? 16400u : 55296u;
        const size_t from = (rng() % ((N - bytes) / 16)) * 16;
        segs.push_back({a + from, b + at, bytes});
        std::memcpy(reinterpret_cast<uint8_t*>(want.data()) + at, reinterpret_cast<const uint8_t*>(src.data()) + from, bytes);
        at += bytes + 16;                                   // a 16-byte gap that must stay as it is
    }
    nc_copy_table(segs, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(got.data(), b, N, cudaMemcpyDeviceToHost);
    cudaFree(a); cudaFree(b);
    const bool ok = got == want;
    std::printf("[%s] nc_copy_table: %zu segments, %.1f MB\n", ok ? "PASS" : "FAIL", segs.size(), (double)at / 1e6);
    return ok;
}

// BF16 in 12 bits (nc_pack_bf16_p12): every bit comes back (unpack), rows without listed weights give the bits of k_bf16_gemv, the
// others agree within fp32 rounding; an Inf is refused.
static bool test_bf16_p12() {
    if (!nc_bf16_p12_supported()) { std::printf("[SKIP] BF16 in 12 bits: not on this device\n"); return true; }
    const int N = 257, K = 3072, M = 40;
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> w((size_t)N * K), a((size_t)M * K);
    for (int r = 0; r < N; ++r)
        for (int c = 0; c < K; ++c) {
            float v = 0.02f * nd(rng);
            if (std::fabs(v) < 1e-5f) v = 1e-5f;                              // rows of kind 0: in range throughout
            const int kind = r % 8;
            if (kind == 1 && c % 97 == 0) v = 0.0f;
            if (kind == 2 && c == 3071) v = 900.0f;                           // one large weight pushes the whole row out of range
            if (kind == 3) v = 0.0f;
            if (kind == 4 && c % 301 == 5) v = std::ldexp(v, -40);
            uint16_t b = f32_to_bf16(v);
            if (kind == 5 && c % 500 == 7) b = (uint16_t)(0x8000u | (c & 0x7F));   // -0 and subnormals
            if (kind == 6 && c == 0) b = 0x7F7F;                              // the largest finite value
            if (kind == 7) b = (uint16_t)((rng() & 0x807Fu) | ((100u + (rng() & 15u)) << 7));   // every distance and mantissa
            w[(size_t)r * K + c] = b;
        }
    for (auto& x : a) x = f32_to_bf16(nd(rng));
    NcP12Host p;
    // kinds 2, 3 and 6 list nearly every weight of their rows; the whole matrix must still pack
    std::vector<uint16_t> few;
    for (int r = 0; r < N; ++r) if (r % 8 != 2 && r % 8 != 3 && r % 8 != 6) few.insert(few.end(), w.begin() + (std::ptrdiff_t)r * K, w.begin() + (std::ptrdiff_t)(r + 1) * K);
    const bool wide_refused = !nc_pack_bf16_p12(w.data(), N, K, p);
    for (int r : {2, 3, 6}) few.insert(few.end(), w.begin() + (std::ptrdiff_t)r * K, w.begin() + (std::ptrdiff_t)(r + 1) * K);
    const int n = (int)(few.size() / K);
    const bool packed = nc_pack_bf16_p12(few.data(), n, K, p);
    std::vector<uint16_t> inf = few; inf[12345] = 0x7F80;
    NcP12Host q;
    const bool inf_refused = !nc_pack_bf16_p12(inf.data(), n, K, q);
    bool ok = packed && inf_refused && wide_refused;
    auto up = [](const auto& v) { void* d = nullptr; cudaMalloc(&d, v.size() * sizeof(v[0])); cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); return d; };
    if (packed) {
        NcLinearWeight B, P;
        B.N = P.N = n; B.K = P.K = K;
        B.bf16 = (__nv_bfloat16*)up(few);
        P.qtype = NcQuantType::BF16_P12;
        P.raw = (uint8_t*)up(p.sm); P.p12_dist = (uint8_t*)up(p.dist); P.p12_top = (uint8_t*)up(p.top);
        P.p12_row = (uint32_t*)up(p.row); P.p12_fix = (uint32_t*)up(p.fix);
        __nv_bfloat16* da = (__nv_bfloat16*)up(a);
        float *o0, *o1; __nv_bfloat16* back;
        cudaMalloc(&o0, (size_t)M * n * 4); cudaMalloc(&o1, (size_t)M * n * 4); cudaMalloc(&back, few.size() * 2);
        cublasHandle_t h; cublasCreate(&h);
        int bit_rows = 0, bad_bits = 0; double worst = 0.0;
        std::vector<float> r0((size_t)M * n), r1((size_t)M * n);
        for (int m : {1, 2, 3, 4, 6, M}) {
            nc_linear_f32(h, da, B, o0, m, nullptr, nullptr);
            nc_linear_f32(h, da, P, o1, m, back, nullptr, nullptr, nullptr, few.size());
            cudaMemcpy(r0.data(), o0, (size_t)m * n * 4, cudaMemcpyDeviceToHost); cudaMemcpy(r1.data(), o1, (size_t)m * n * 4, cudaMemcpyDeviceToHost);
            for (int i = 0; i < m; ++i)
                for (int r = 0; r < n; ++r) {
                    const float x = r0[(size_t)i * n + r], y = r1[(size_t)i * n + r];
                    if (m == M || p.row[r] == p.row[r + 1]) { ++bit_rows; bad_bits += std::memcmp(&x, &y, 4) != 0; }
                    else {
                        double mass = 1e-30;
                        for (int c = 0; c < K; ++c) mass += std::fabs((double)bf16_to_f32(few[(size_t)r * K + c]) * (double)bf16_to_f32(a[(size_t)i * K + c]));
                        worst = std::max(worst, std::fabs((double)x - (double)y) / mass);
                    }
                }
        }
        std::vector<uint16_t> got(few.size());
        cudaMemcpy(got.data(), back, got.size() * 2, cudaMemcpyDeviceToHost);
        const bool same = got == few;
        ok = ok && same && bad_bits == 0 && bit_rows > 0 && worst < 1e-6;
        std::printf("  unpacked %s, %d of %d outputs differ in rows without listed weights, others within %.2g of the summed products; %zu listed\n",
                    same ? "equal" : "DIFFERS", bad_bits, bit_rows, worst, p.fix.size());
        cublasDestroy(h);
        for (void* d : {(void*)B.bf16, (void*)P.raw, (void*)P.p12_dist, (void*)P.p12_top, (void*)P.p12_row, (void*)P.p12_fix, (void*)da, (void*)o0, (void*)o1, (void*)back}) cudaFree(d);
    }
    std::printf("[%s] BF16 in 12 bits: packed %d, Inf refused %d, poor fit refused %d\n", ok ? "PASS" : "FAIL", packed, inf_refused, wide_refused);
    return ok;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, N * K * 2);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (int i = 0; i < M * N; ++i) { dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i]; }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) cos=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999);
}

static bool test_grouped_cpu_mxfp4() {
    // Verify grouped 5-token AVX2 MXFP4 matches 5 independent single-token calls bit-for-bit!
    std::mt19937 rng(31415);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 6));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 6));
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat(T * L);
    for (auto& x : lat) x = nd(rng);

    CpuMxfp4Pool pool(4);
    std::vector<float> out_single(T * L, 0.0f), out_grp(T * L, 0.0f);
    std::vector<CpuExpertTask> tasks(T);
    CpuExpertGroup grp;
    grp.fmt = ExpertFmt::MXFP4;
    grp.w1_packed = w1p.data(); grp.w1_scale = w1s.data();
    grp.w2_packed = w2p.data(); grp.w2_scale = w2s.data();
    grp.count = T;
    for (int t = 0; t < T; ++t) {
        float w = 0.2f * (t + 1);
        tasks[t] = {w1p.data(), w1s.data(), w2p.data(), w2s.data(), lat.data() + t * L, w, t};
        grp.token_idx[t] = t;
        grp.weight[t] = w;
    }
    pool.run_tasks(tasks.data(), T, out_single.data(), T, L, I, 16.0f);
    pool.run_groups(&grp, 1, lat.data(), out_grp.data(), T, L, I, 16.0f);

    double max_d = 0, nrm = 0;
    for (int i = 0; i < T * L; ++i) { max_d = std::max(max_d, (double)std::abs(out_single[i] - out_grp[i])); nrm += out_single[i]*out_single[i]; }
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ2_XS || qt == NcQuantType::IQ3_XXS ||
                   qt == NcQuantType::IQ2_S || qt == NcQuantType::IQ3_S || qt == NcQuantType::IQ4_XS ||
                   qt == NcQuantType::IQ1_S) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::IQ4_NL || qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::IQ1_M) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 56u;
                uint16_t sc3 = 0x3C00u; // fp16 1.0 in top 4 bits (0x3000 -> 0.5)
                std::memcpy(p + 54, &sc3, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[19] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K, NcQuantType::IQ2_XXS, NcQuantType::IQ2_XS, NcQuantType::IQ2_S,
        NcQuantType::IQ3_XXS, NcQuantType::IQ3_S, NcQuantType::IQ4_NL, NcQuantType::IQ4_XS,
        NcQuantType::IQ1_S, NcQuantType::IQ1_M
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, (size_t)N * K * 2 + 16 * (K + N) * 2);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (5 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

// Prompt-chunk MQA: the RDNA4 WMMA kernel (impl 1) against k_mqa_attn_mqa16 (impl 0) on the same inputs. Dense (kv = 0..pos)
// and sparse (top-k lists with -1 holes) chunks, BF16 and Q8_0 caches filled by nc_kv_cache_append. Every output value must
// be as close to an FP64 reference as the old kernel's (only the summation order, the fast exp's arguments and P's hi/lo
// split differ; values near zero can differ by several bf16 ulps in both).
static bool test_mqa_wmma_vs_old() {
#if !defined(STRATA_USE_HIP)
    return true;
#else
    if (!nc_grouped_mxfp4_tc_supported(0)) { std::printf("[SKIP] MQA WMMA: not an RDNA4 device\n"); return true; }
    const int H = 16, D = 256, TOPK = 2048;
    std::mt19937 rng(31337);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool ok = true;
    struct Case { int T, pos_start; bool sparse; };
    for (NcKvType kv : {NcKvType::BF16, NcKvType::Q8_0}) {
        for (Case c : {Case{48, 100, false}, Case{40, 5000, true}, Case{512, 6000, true}}) {
            const int rows = c.pos_start + c.T;
            std::vector<uint16_t> hq((size_t)c.T * H * D), hk((size_t)rows * D), hv((size_t)rows * D);
            for (auto& x : hq) x = f32_to_bf16(nd(rng));
            for (auto& x : hk) x = f32_to_bf16(0.5f * nd(rng));
            for (auto& x : hv) x = f32_to_bf16(nd(rng));
            std::vector<int32_t> hidx;
            if (c.sparse) {
                hidx.assign((size_t)c.T * TOPK, -1);
                for (int t = 0; t < c.T; ++t) {
                    const int pos = c.pos_start + t;
                    std::vector<int32_t> all(pos + 1);
                    for (int i = 0; i <= pos; ++i) all[i] = i;
                    std::shuffle(all.begin(), all.end(), rng);
                    const int n = std::min(pos + 1, TOPK - (t % 5) * 37);   // some lists end early (-1 holes)
                    for (int i = 0; i < n; ++i) hidx[(size_t)t * TOPK + i] = all[i];
                }
            }
            const size_t rb = nc_kv_row_bytes(D, kv);
            __nv_bfloat16 *dq, *dkb, *dvb, *dout0, *dout1;
            void *kc, *vc;
            int32_t* didx = nullptr;
            float *dso, *dsml;
            cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkb, hk.size() * 2); cudaMalloc(&dvb, hv.size() * 2);
            cudaMalloc(&dout0, hq.size() * 2); cudaMalloc(&dout1, hq.size() * 2);
            cudaMalloc(&kc, (size_t)rows * rb); cudaMalloc(&vc, (size_t)rows * rb);
            cudaMalloc(&dso, (size_t)c.T * H * D * 4 * 4); cudaMalloc(&dsml, (size_t)c.T * H * 2 * 4 * 4);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dkb, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dvb, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            nc_kv_cache_append(dkb, dvb, kc, vc, 0, rows, D, nullptr, kv);
            if (c.sparse) {
                cudaMalloc(&didx, hidx.size() * 4);
                cudaMemcpy(didx, hidx.data(), hidx.size() * 4, cudaMemcpyHostToDevice);
            }
            double ms[2] = {0, 0};
            for (int impl = 0; impl < 2; ++impl) {
                __nv_bfloat16* o = impl ? dout1 : dout0;
                cudaMemset(o, 0xFF, hq.size() * 2);
                for (int rep = 0; rep < 3; ++rep) {
                    cudaDeviceSynchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    nc_mqa_attention(dq, kc, vc, didx, TOPK, o, dso, dsml, c.pos_start, c.T, H, D, nullptr, nullptr, kv, impl);
                    cudaDeviceSynchronize();
                    const double m = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    ms[impl] = rep ? std::min(ms[impl], m) : m;
                }
            }
            std::vector<uint16_t> a(hq.size()), b(hq.size());
            cudaMemcpy(a.data(), dout0, a.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dout1, b.size() * 2, cudaMemcpyDeviceToHost);
            // FP64 reference on the dequantised cache for the first 16 tokens: both kernels' error over the row's RMS
            std::vector<uint8_t> kraw((size_t)rows * rb), vraw((size_t)rows * rb);
            cudaMemcpy(kraw.data(), kc, kraw.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(vraw.data(), vc, vraw.size(), cudaMemcpyDeviceToHost);
            auto deq = [&](const std::vector<uint8_t>& raw, int row, int d) -> double {
                const uint8_t* r = raw.data() + (size_t)row * rb;
                if (kv == NcKvType::BF16) { uint16_t u; std::memcpy(&u, r + d * 2, 2); return bf16_to_f32(u); }
                const uint8_t* blk = r + (d >> 5) * 34;
                uint16_t hs; std::memcpy(&hs, blk, 2);
                return (double)h16_to_f32(hs) * (double)(int8_t)blk[2 + (d & 31)];
            };
            double err_max[2] = {0, 0}, err_sum[2] = {0, 0};
            size_t err_n = 0;
            for (int t = 0; t < std::min(c.T, 16); ++t) {
                std::vector<int> keys;
                const int kl = c.sparse ? TOPK : (c.pos_start + t + 1);
                for (int i = 0; i < kl; ++i) {
                    const int p = c.sparse ? hidx[(size_t)t * TOPK + i] : i;
                    if (p >= 0) keys.push_back(p);
                }
                std::vector<double> kd(keys.size() * D), vd(keys.size() * D);
                for (size_t j = 0; j < keys.size(); ++j)
                    for (int d = 0; d < D; ++d) { kd[j * D + d] = deq(kraw, keys[j], d); vd[j * D + d] = deq(vraw, keys[j], d); }
                for (int h = 0; h < H; ++h) {
                    const uint16_t* qr = hq.data() + ((size_t)t * H + h) * D;
                    std::vector<double> sc(keys.size());
                    double mx = -1e300;
                    for (size_t j = 0; j < keys.size(); ++j) {
                        double s2 = 0;
                        for (int d = 0; d < D; ++d) s2 += (double)bf16_to_f32(qr[d]) * kd[j * D + d];
                        sc[j] = s2 / 16.0;
                        mx = std::max(mx, sc[j]);
                    }
                    double l = 0;
                    for (auto& x : sc) { x = std::exp(x - mx); l += x; }
                    std::vector<double> ref(D, 0.0);
                    for (size_t j = 0; j < keys.size(); ++j) for (int d = 0; d < D; ++d) ref[d] += sc[j] * vd[j * D + d];
                    double rms = 0;
                    for (auto& x : ref) { x /= l; rms += x * x; }
                    rms = std::sqrt(rms / D) + 1e-30;
                    for (int d = 0; d < D; ++d) {
                        const size_t i = ((size_t)t * H + h) * D + d;
                        const double e0 = std::abs(bf16_to_f32(a[i]) - ref[d]) / rms, e1 = std::abs(bf16_to_f32(b[i]) - ref[d]) / rms;
                        err_max[0] = std::max(err_max[0], e0); err_max[1] = std::max(err_max[1], e1);
                        err_sum[0] += e0; err_sum[1] += e1; ++err_n;
                    }
                }
            }
            size_t diff = 0, over1 = 0, nan = 0;
            double dot = 0, na = 0, nb = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                const float x = bf16_to_f32(a[i]), y = bf16_to_f32(b[i]);
                if (std::isnan(x) || std::isnan(y)) { ++nan; continue; }
                dot += (double)x * y; na += (double)x * x; nb += (double)y * y;
                if (a[i] == b[i]) continue;
                ++diff;
                int e = 0;
                std::frexp(std::max(std::abs(x), std::abs(y)), &e);
                if (std::abs(x - y) > std::ldexp(1.0f, e - 8) * 1.0001f) ++over1;
            }
            const double cosv = dot / (std::sqrt(na * nb) + 1e-30);
            // the new kernel must be as close to the exact result as the old one (both round the output to bf16)
            const bool pass = nan == 0 && cosv > 0.99999 && err_max[1] <= 1.25 * err_max[0] + 1e-4 &&
                              err_sum[1] <= 1.05 * err_sum[0] + 1e-9;
            std::printf("[%s] MQA WMMA vs mqa16, %s %s T=%d pos=%d: %zu/%zu values differ (%zu by > 1 bf16 ulp), %zu NaN, cos %.8f; "
                        "error vs FP64 / row RMS: max %.2e (old %.2e), mean %.2e (old %.2e); %.3f ms vs %.3f ms (%.1fx)\n",
                        pass ? "PASS" : "FAIL", kv == NcKvType::BF16 ? "bf16" : "q8_0", c.sparse ? "sparse" : "dense", c.T, c.pos_start,
                        diff, a.size(), over1, nan, cosv, err_max[1], err_max[0], err_sum[1] / std::max<size_t>(err_n, 1),
                        err_sum[0] / std::max<size_t>(err_n, 1), ms[1], ms[0], ms[0] / std::max(ms[1], 1e-6));
            ok &= pass;
            cudaFree(dq); cudaFree(dkb); cudaFree(dvb); cudaFree(dout0); cudaFree(dout1); cudaFree(kc); cudaFree(vc);
            cudaFree(dso); cudaFree(dsml);
            if (didx) cudaFree(didx);
        }
    }
    return ok;
#endif
}

static bool test_mqa16_and_256k_dsa_topk() {
    std::mt19937 rng(99123);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    bool ok = true;

    // 1) Shared-KV 16-warp MQA FlashAttention (n_splits=1 @ kv=64 AND n_splits=32 @ kv=1024 + fused Q8_1!)
    const int n_heads = 16, D = 256;
    for (int kv_len : {64, 1024}) {
        std::vector<uint16_t> hq(n_heads * D), hk(kv_len * D), hv(kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));

        std::vector<float> ref(n_heads * D, 0.0f);
        const float sc = 1.0f / std::sqrt((float)D);
        for (int h = 0; h < n_heads; ++h) {
            std::vector<float> scores(kv_len);
            float mx = -1e30f;
            for (int j = 0; j < kv_len; ++j) {
                double s = 0;
                for (int d = 0; d < D; ++d) s += (double)bf16_to_f32(hq[h * D + d]) * (double)bf16_to_f32(hk[j * D + d]);
                scores[j] = (float)s * sc;
                mx = std::max(mx, scores[j]);
            }
            double lsum = 0;
            for (int j = 0; j < kv_len; ++j) { scores[j] = std::exp(scores[j] - mx); lsum += scores[j]; }
            for (int d = 0; d < D; ++d) {
                double acc = 0;
                for (int j = 0; j < kv_len; ++j) acc += (double)scores[j] * (double)bf16_to_f32(hv[j * D + d]);
                ref[h * D + d] = (float)(acc / lsum);
            }
        }

        __nv_bfloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *dout = nullptr;
        float *dso = nullptr, *dsml = nullptr;
        uint8_t *dq8_f = nullptr, *dq8_r = nullptr;
        const size_t q8b = nc_act_img_col_bytes(n_heads * D);
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2); cudaMalloc(&dout, hq.size() * 2);
        cudaMalloc(&dso, 64 * n_heads * D * 4); cudaMalloc(&dsml, 64 * n_heads * 2 * 4);
        cudaMalloc(&dq8_f, q8b); cudaMalloc(&dq8_r, q8b);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, nullptr, 2048, dout, dso, dsml, kv_len - 1, 1, n_heads, D, nullptr,
                         (kv_len >= 512) ? dq8_f : nullptr);
        if (kv_len >= 512) nc_quant_bf16_to_act_img(dout, dq8_r, 1, n_heads * D, nullptr);
        cudaDeviceSynchronize();

        std::vector<uint16_t> gout(n_heads * D);
        cudaMemcpy(gout.data(), dout, gout.size() * 2, cudaMemcpyDeviceToHost);
        double dot = 0, na = 0, nb = 0;
        for (int i = 0; i < n_heads * D; ++i) {
            double a = ref[i], b = bf16_to_f32(gout[i]);
            dot += a * b; na += a * a; nb += b * b;
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);
        int q8_bad = 0;
        if (kv_len >= 512) {
            std::vector<uint8_t> a(q8b), b(q8b);
            cudaMemcpy(a.data(), dq8_f, q8b, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dq8_r, q8b, cudaMemcpyDeviceToHost);
            for (size_t i = 0; i < q8b; ++i) if (a[i] != b[i]) q8_bad++;
        }
        std::printf("[PASS/CHECK] MQA-16 Shared-KV (kv=%4d): cos=%.7f q8_byte_diff=%d\n", kv_len, cos_s, q8_bad);
        if (cos_s < 0.9999 || q8_bad != 0) ok = false;
        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(dout);
        cudaFree(dso); cudaFree(dsml); cudaFree(dq8_f); cudaFree(dq8_r);
    }

    // 2) Multi-block 11-bit parallel radix Top-2048 over 65,536 tokens (256K DSA path!)
    const int KV = 65536, IH = 4, ID = 128, TOPK = 2048;
    std::vector<uint16_t> hq(IH * ID), hw(IH), hk((size_t)KV * ID);
    for (auto& x : hq) x = f32_to_bf16(dist(rng));
    for (auto& x : hw) x = f32_to_bf16(0.2f + std::abs(dist(rng)));
    for (auto& x : hk) x = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float *dsc = nullptr;
    int32_t *dtop = nullptr;
    uint32_t *dscr = nullptr;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, (size_t)KV * 4); cudaMalloc(&dtop, (size_t)TOPK * 4);
    cudaMalloc(&dscr, ((size_t)2052 + KV) * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtop, KV - 1, 1, IH, ID, TOPK, nullptr, dscr);
    cudaDeviceSynchronize();

    std::vector<float> scores(KV);
    std::vector<int32_t> gtop(TOPK);
    cudaMemcpy(scores.data(), dsc, (size_t)KV * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gtop.data(), dtop, (size_t)TOPK * 4, cudaMemcpyDeviceToHost);

    std::vector<float> sorted_sc = scores;
    std::nth_element(sorted_sc.begin(), sorted_sc.begin() + (TOPK - 1), sorted_sc.end(), std::greater<float>());
    float kth = sorted_sc[TOPK - 1];
    std::vector<uint8_t> seen(KV, 0);
    int bad = 0;
    for (int i = 0; i < TOPK; ++i) {
        int j = gtop[i];
        if (j < 0 || j >= KV || seen[j] || scores[j] < kth) bad++;
        else seen[j] = 1;
    }
    std::printf("[PASS/CHECK] 256K DSA 11-bit parallel radix Top-2048 over 65536 tokens: bad=%d\n", bad);
    if (bad != 0) ok = false;
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtop); cudaFree(dscr);
    return ok;
}

static bool test_peer_direct_signal_mxfp4() {
    bool ok = true;

    // 1) Bounded timeout + abort flag verification on GPU 0 (never hangs!)
    {
        cudaSetDevice(0);
        cudaStream_t s = nullptr;
        cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_abort = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_flag,  sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_abort, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to,    sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        uint32_t *d_flag = nullptr, *d_abort = nullptr, *d_to = nullptr;
        cudaHostGetDevicePointer(&d_flag,  (void*)h_flag,  0);
        cudaHostGetDevicePointer(&d_abort, (void*)h_abort, 0);
        cudaHostGetDevicePointer(&d_to,    (void*)h_to,    0);

        // Timeout test (5 ms) with unsignaled flag -> must exit with *h_to == 1
        *h_flag = 0; *h_abort = 0; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t to_res = *h_to;

        // Immediate abort test -> must exit with *h_to == 2
        *h_flag = 0; *h_abort = 1; *h_to = 0;
        nc_wait_flag_ge(d_flag, 1u, s, d_abort, 5000000000ULL, d_to);
        cudaStreamSynchronize(s);
        const uint32_t ab_res = *h_to;

        std::printf("[PASS/CHECK] Peer Direct Wait Timeout/Abort: timeout_flag=%u abort_flag=%u\n",
                    (unsigned)to_res, (unsigned)ab_res);
        if (to_res != 1u || ab_res != 2u) ok = false;

        cudaStreamDestroy(s);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_abort);
        cudaFreeHost((void*)h_to);
    }

    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count < 2) {
        std::printf("[SKIP] Peer Direct Signal MXFP4 GPU1->GPU0 test requires >= 2 CUDA devices (found %d)\n", dev_count);
        return ok;
    }

    // 2) Test BOTH single-block L=768 (blocks=1) AND multi-block L=4096 (blocks=4 > 1)!
    for (int L : {768, 4096}) {
        std::mt19937 rng(424242u + (unsigned)L);
        const int I = (L == 768) ? 4096 : 1024;
        const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
        const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

        std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> exp_dist(118, 127);
        for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w2p) b = (uint8_t)byte_dist(rng);
        for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);
        for (auto& b : h_w2s) b = (uint8_t)exp_dist(rng);

        std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
        std::vector<uint16_t> h_x_bf16(L);
        std::vector<float> h_x_f32(L), cpu_out(L, 0.0f);
        for (int i = 0; i < L; ++i) {
            h_x_bf16[i] = f32_to_bf16(fdist(rng));
            h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
        }
        CpuExpertGroup cg{};
        cg.fmt = ExpertFmt::MXFP4;
        cg.w1_packed = h_w1p.data(); cg.w1_scale = h_w1s.data();
        cg.w2_packed = h_w2p.data(); cg.w2_scale = h_w2s.data();
        cg.count = 1; cg.token_idx[0] = 0; cg.weight[0] = 1.5f;
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_x_f32.data(), cpu_out.data(), 1, L, I, 16.0f);

        float* h_mapped_out = nullptr;
        volatile uint32_t* h_flag = nullptr;
        volatile uint32_t* h_to = nullptr;
        cudaHostAlloc((void**)&h_mapped_out, (size_t)L * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_flag, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        cudaHostAlloc((void**)&h_to, sizeof(uint32_t), cudaHostAllocPortable | cudaHostAllocMapped);
        std::memset(h_mapped_out, 0, (size_t)L * sizeof(float));
        *h_flag = 0;
        *h_to = 0;

        cudaSetDevice(1);
        cudaStream_t peer_stream = nullptr, main_stream = nullptr;
        cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking);

        __nv_bfloat16 *p_x, *p_inter;
        uint8_t *p_w1p, *p_w1s, *p_w2p, *p_w2s;
        const uint8_t **p_p1, **p_ps1, **p_p2, **p_ps2;
        int32_t* p_tok; float *p_wt, *p_accum;
        int* p_blk_fin;
        cudaMalloc(&p_x, (size_t)L * 2); cudaMalloc(&p_inter, (size_t)I * 2);
        cudaMalloc(&p_w1p, w1p); cudaMalloc(&p_w1s, w1s);
        cudaMalloc(&p_w2p, w2p); cudaMalloc(&p_w2s, w2s);
        cudaMalloc(&p_p1, 8); cudaMalloc(&p_ps1, 8); cudaMalloc(&p_p2, 8); cudaMalloc(&p_ps2, 8);
        cudaMalloc(&p_tok, 4); cudaMalloc(&p_wt, 4); cudaMalloc(&p_accum, (size_t)L * 4);
        cudaMalloc(&p_blk_fin, sizeof(int));
        cudaMemset(p_blk_fin, 0, sizeof(int));
        cudaMemset(p_accum, 0, (size_t)L * 4);

        cudaMemcpy(p_x, h_x_bf16.data(), (size_t)L * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
        cudaMemcpy(p_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
        const uint8_t *pp1 = p_w1p, *pps1 = p_w1s, *pp2 = p_w2p, *pps2 = p_w2s;
        int32_t tok0 = 0; float wt0 = 1.5f;
        cudaMemcpy(p_p1, &pp1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps1, &pps1, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_p2, &pp2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_ps2, &pps2, 8, cudaMemcpyHostToDevice);
        cudaMemcpy(p_tok, &tok0, 4, cudaMemcpyHostToDevice);
        cudaMemcpy(p_wt, &wt0, 4, cudaMemcpyHostToDevice);

        float* d_out_peer = nullptr; uint32_t* d_flag_peer = nullptr;
        cudaHostGetDevicePointer(&d_out_peer, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_peer, (void*)h_flag, 0);

        cudaSetDevice(0);
        cudaStreamCreateWithFlags(&main_stream, cudaStreamNonBlocking);
        float* d_main_accum = nullptr;
        cudaMalloc(&d_main_accum, (size_t)L * 4);
        cudaMemset(d_main_accum, 0, (size_t)L * 4);
        float* d_out_main = nullptr; uint32_t* d_flag_main = nullptr; uint32_t* d_to_main = nullptr;
        cudaHostGetDevicePointer(&d_out_main, h_mapped_out, 0);
        cudaHostGetDevicePointer(&d_flag_main, (void*)h_flag, 0);
        cudaHostGetDevicePointer(&d_to_main, (void*)h_to, 0);

        nc_wait_flag_ge(d_flag_main, 1u, main_stream, nullptr, 5000000000ULL, d_to_main);
        nc_add_f32(d_main_accum, d_out_main, L, main_stream);

        cudaSetDevice(1);
        nc_mxfp4_experts_gpu_batched(p_x, p_p1, p_ps1, p_p2, p_ps2, p_tok, p_wt, p_inter, p_accum, 1, L, I, 16.0f, peer_stream);
        nc_peer_copy_and_signal(p_accum, d_out_peer, L, p_blk_fin, d_flag_peer, 1u, peer_stream);

        cudaSetDevice(0);
        cudaStreamSynchronize(main_stream);
        std::vector<float> main_out(L);
        cudaMemcpy(main_out.data(), d_main_accum, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_diff = 0;
        for (int i = 0; i < L; ++i) {
            double a = cpu_out[i], b = main_out[i];
            dot += a * b; na += a * a; nb += b * b;
            max_diff = std::max(max_diff, std::abs(a - b));
        }
        double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
        const uint32_t final_flag = *h_flag;
        const uint32_t to_flag = *h_to;
        const int blocks = std::max(1, ((L >> 2) + 255) / 256);
        std::printf("[PASS/CHECK] Peer Direct Signal MXFP4 (GPU1->GPU0, L=%d, blocks=%d): cos=%.7f max_abs=%.6f flag=%u timeout=%u\n",
                    L, blocks, cos_sim, max_diff, (unsigned)final_flag, (unsigned)to_flag);
        if (!(cos_sim > 0.99999 && final_flag == 1u && to_flag == 0u)) ok = false;

        cudaFree(d_main_accum);
        cudaStreamDestroy(main_stream);
        cudaSetDevice(1);
        cudaStreamSynchronize(peer_stream);
        cudaStreamDestroy(peer_stream);
        cudaFree(p_x); cudaFree(p_inter); cudaFree(p_w1p); cudaFree(p_w1s); cudaFree(p_w2p); cudaFree(p_w2s);
        cudaFree(p_p1); cudaFree(p_ps1); cudaFree(p_p2); cudaFree(p_ps2);
        cudaFree(p_tok); cudaFree(p_wt); cudaFree(p_accum); cudaFree(p_blk_fin);
        cudaFreeHost(h_mapped_out);
        cudaFreeHost((void*)h_flag);
        cudaFreeHost((void*)h_to);
        cudaSetDevice(0);
    }
    return ok;
}

static bool test_q8_1_subnormal_zero() {
    bool ok = true;
    const int K = 256;
    const float sub = 1e-38f;
    const uint16_t sub_bf16 = f32_to_bf16(sub);

    // 1) K-quant Q8_1 activation image (nc_quant_bf16_to_act_img)
    {
        std::vector<uint16_t> h_in(K, sub_bf16);
        const size_t col_b = nc_act_img_col_bytes(K);
        const size_t dsz = nc_act_img_dsz(K);
        __nv_bfloat16* d_in = nullptr;
        uint8_t* d_img = nullptr;
        cudaMalloc(&d_in, (size_t)K * 2);
        cudaMalloc(&d_img, col_b);
        cudaMemcpy(d_in, h_in.data(), (size_t)K * 2, cudaMemcpyHostToDevice);
        nc_quant_bf16_to_act_img(d_in, d_img, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint8_t> h_img(col_b);
        cudaMemcpy(h_img.data(), d_img, col_b, cudaMemcpyDeviceToHost);
        const int nb = K / 32;
        const float* ds = reinterpret_cast<const float*>(h_img.data() + K);
        const float* ss = reinterpret_cast<const float*>(h_img.data() + K + dsz);
        int bad = 0;
        for (int i = 0; i < K; ++i) if (h_img[(size_t)i] != 0) bad++;
        for (int b = 0; b < nb; ++b) {
            if (!std::isfinite(ds[b]) || ds[b] != 0.0f || !std::isfinite(ss[b]) || ss[b] != 0.0f) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1 ActImg Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_img);
    }

    // 2) Strata S_K FWHT64 + Q8_1_G64 (nc_fwht64_quant_q8_1_gpu)
    {
        std::vector<float> h_in(K, sub);
        float* d_in = nullptr;
        NcBlockQ8_1_G64* d_out = nullptr;
        cudaMalloc(&d_in, (size_t)K * sizeof(float));
        cudaMalloc(&d_out, (size_t)(K / 64) * sizeof(NcBlockQ8_1_G64));
        cudaMemcpy(d_in, h_in.data(), (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
        nc_fwht64_quant_q8_1_gpu(d_in, d_out, 1, K, nullptr);
        cudaDeviceSynchronize();
        std::vector<NcBlockQ8_1_G64> h_out(K / 64);
        cudaMemcpy(h_out.data(), d_out, h_out.size() * sizeof(NcBlockQ8_1_G64), cudaMemcpyDeviceToHost);
        int bad = 0;
        for (const auto& blk : h_out) {
            if (!std::isfinite(blk.d) || blk.d != 0.0f || !std::isfinite(blk.s) || blk.s != 0.0f) bad++;
            for (int i = 0; i < 64; ++i) if (blk.qs[i] != 0) bad++;
        }
        std::printf("[PASS/CHECK] Q8_1_G64 FWHT64 Subnormal (1e-38f -> finite 0): bad=%d\n", bad);
        if (bad != 0) ok = false;
        cudaFree(d_in); cudaFree(d_out);
    }
    return ok;
}

static bool test_mxfp4_w1_grouped_non_mult16() {
    // Tests k_mxfp4_w1_act_grouped with inter_dim=100 (100 % 16 == 4 != 0) so partial tail CTA
    // must still reach __syncthreads() cleanly without deadlock and match scalar reference!
    std::mt19937 rng(777100);
    const int L = 64, I = 100, T = 4;
    const float clamp_scale = 16.0f;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> exp_dist(118, 127);
    for (auto& b : h_w1p) b = (uint8_t)byte_dist(rng);
    for (auto& b : h_w1s) b = (uint8_t)exp_dist(rng);

    std::uniform_real_distribution<float> fdist(-1.0f, 1.0f);
    std::vector<uint16_t> h_x_bf16((size_t)T * L);
    std::vector<float> h_x_f32((size_t)T * L);
    for (size_t i = 0; i < h_x_bf16.size(); ++i) {
        h_x_bf16[i] = f32_to_bf16(fdist(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }
    const int32_t h_toks[T] = {2, 0, 3, 1};

    static const float e2m1_lut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    auto e8m0_f = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float v; std::memcpy(&v, &bits, 4);
        return v;
    };
    std::vector<float> ref((size_t)T * I, 0.0f);
    for (int m = 0; m < T; ++m) {
        const float* xm = h_x_f32.data() + (size_t)h_toks[m] * L;
        for (int r = 0; r < I; ++r) {
            float acc = 0.0f;
            for (int blk = 0; blk < L / 32; ++blk) {
                float sc = e8m0_f(h_w1s[(size_t)r * (L / 32) + blk]);
                const uint8_t* bp = h_w1p.data() + (size_t)r * (L / 2) + blk * 16;
                for (int j = 0; j < 16; ++j) {
                    float w0 = e2m1_lut[bp[j] & 0x0Fu] * sc;
                    float w1 = e2m1_lut[bp[j] >> 4]    * sc;
                    acc += w0 * xm[blk * 32 + 2 * j] + w1 * xm[blk * 32 + 2 * j + 1];
                }
            }
            float y = 0.0f;
            if (acc > 0.0f) {
                float c = bf16_to_f32(f32_to_bf16(clamp_scale * std::tanh(acc / clamp_scale)));
                y = bf16_to_f32(f32_to_bf16(c * c));
            }
            ref[(size_t)m * I + r] = y;
        }
    }

    __nv_bfloat16 *d_x = nullptr, *d_inter = nullptr;
    uint8_t *d_w1p = nullptr, *d_w1s = nullptr;
    GpuExpertGroup* d_grp = nullptr;
    int32_t* d_toks = nullptr;
    cudaMalloc(&d_x, h_x_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_w1p, w1p);
    cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
    cudaMalloc(&d_toks, sizeof(h_toks));
    cudaMemcpy(d_x, h_x_bf16.data(), h_x_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks, sizeof(h_toks), cudaMemcpyHostToDevice);
    GpuExpertGroup hg{};
    hg.w1_packed = d_w1p; hg.w1_scale = d_w1s;
    hg.tok_offset = 0; hg.count = T;
    cudaMemcpy(d_grp, &hg, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_w1_act_grouped(d_x, d_grp, 1, d_toks, d_inter, L, I, clamp_scale, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();
    std::vector<uint16_t> h_out((size_t)T * I);
    cudaMemcpy(h_out.data(), d_inter, h_out.size() * 2, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double a = ref[i], b = bf16_to_f32(h_out[i]);
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = (na > 0.0 || nb > 0.0) ? (dot / (std::sqrt(na * nb) + 1e-12)) : 1.0;
    std::printf("[PASS/CHECK] MXFP4 W1 Grouped (inter_dim=%d, non-mult16): err=%d cos=%.7f max_abs=%.6f\n",
                I, (int)ce, cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s);
    cudaFree(d_grp); cudaFree(d_toks);
    return ce == cudaSuccess && cos_sim > 0.9999;
}

static bool test_router_topk_nonfinite_logits() {
    const int T = 3, E = 256, K = 8;
    const float ninf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    std::vector<float> h_logits((size_t)T * E);
    for (int e = 0; e < E; ++e) h_logits[(size_t)0 * E + e] = ninf;
    for (int e = 0; e < E; ++e) h_logits[(size_t)1 * E + e] = qnan;
    for (int e = 0; e < E; ++e) h_logits[(size_t)2 * E + e] = (e & 1) ? qnan : ninf;
    h_logits[(size_t)2 * E + 17]  = 1.0f;
    h_logits[(size_t)2 * E + 42]  = 2.0f;
    h_logits[(size_t)2 * E + 200] = 3.0f;

    float *d_logits = nullptr, *d_wts = nullptr;
    int32_t *d_ids = nullptr;
    cudaMalloc(&d_logits, h_logits.size() * sizeof(float));
    cudaMalloc(&d_ids, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_wts, (size_t)T * K * sizeof(float));
    cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice);

    nc_moe_router_topk(d_logits, nullptr, d_ids, d_wts, T, E, K, 2.5f, false, nullptr);
    cudaError_t ce = cudaDeviceSynchronize();

    std::vector<int32_t> h_ids((size_t)T * K);
    std::vector<float> h_wts((size_t)T * K);
    cudaMemcpy(h_ids.data(), d_ids, h_ids.size() * sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_wts.data(), d_wts, h_wts.size() * sizeof(float), cudaMemcpyDeviceToHost);

    bool ok = (ce == cudaSuccess);
    int oob = 0, dup = 0, nonfin = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> seen;
        for (int k = 0; k < K; ++k) {
            int32_t id = h_ids[(size_t)t * K + k];
            float w = h_wts[(size_t)t * K + k];
            if (id < 0 || id >= E) oob++;
            if (!seen.insert(id).second) dup++;
            if (!std::isfinite(w)) nonfin++;
        }
    }
    bool order_ok = (h_ids[(size_t)2 * K + 0] == 200 &&
                     h_ids[(size_t)2 * K + 1] == 42 &&
                     h_ids[(size_t)2 * K + 2] == 17);
    if (oob != 0 || dup != 0 || nonfin != 0 || !order_ok) ok = false;
    std::printf("[PASS/CHECK] Router Top-K (-inf/NaN, E=%d): oob=%d dup=%d nonfin=%d finite_top3=(%d,%d,%d)\n",
                E, oob, dup, nonfin,
                (int)h_ids[(size_t)2 * K + 0], (int)h_ids[(size_t)2 * K + 1], (int)h_ids[(size_t)2 * K + 2]);
    cudaFree(d_logits); cudaFree(d_ids); cudaFree(d_wts);
    return ok;
}

static bool test_prefix_kv_invalidation() {
    struct MockCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
    };
    NcPrefixKvTracker tr;
    std::vector<MockCheckpoint> cps;
    bool ok = true;

    // 1) Conv A prefills [10, 20, 30, 40] + MTP [20, 30, 40] and saves CP_A (pos=4, mtp_pos=3)
    const int seqA[4] = {10, 20, 30, 40};
    tr.on_trunk_write(0, seqA, 4, cps);
    tr.on_mtp_write(0, seqA + 1, 3, false, cps);
    cps.push_back({4, 3, {10, 20, 30, 40}, tr.mtp_kv_tokens});

    // Conv B resets (cur_pos=0, physical KV NOT cleared!) and overwrites [99, 88, 77] -> CP_A MUST be invalidated!
    const int seqB[3] = {99, 88, 77};
    tr.on_trunk_write(0, seqB, 3, cps);
    const int seqA_next[5] = {10, 20, 30, 40, 50};
    int match_after_B = tr.find_best_checkpoint_idx(seqA_next, 4, true, cps);
    if (!cps.empty() || match_after_B != -1) ok = false;

    // 2) Shared prefix [1, 2] -> save CP_P (pos=2), extend A [3, 4] -> save CP_A2 (pos=4),
    //    branch B restores CP_P and writes [9] at pos=2 -> CP_A2 MUST be invalidated, CP_P MUST stay valid!
    tr.clear();
    cps.clear();
    const int pref[2] = {1, 2};
    const int extA[2] = {3, 4};
    tr.on_trunk_write(0, pref, 2, cps);
    cps.push_back({2, 0, {1, 2}, {}});
    tr.on_trunk_write(2, extA, 2, cps);
    cps.push_back({4, 0, {1, 2, 3, 4}, {}});
    const int extB[1] = {9};
    tr.on_trunk_write(2, extB, 1, cps);
    const int q_shared[3] = {1, 2, 7};
    const int q_oldA[5]   = {1, 2, 3, 4, 5};
    int m_shared = tr.find_best_checkpoint_idx(q_shared, 2, false, cps);
    int m_oldA   = tr.find_best_checkpoint_idx(q_oldA, 4, false, cps);
    if (cps.size() != 1 || m_shared != 0 || m_oldA != 0 || cps[0].pos != 2) ok = false;

    // 3) Single-token overwrite at pos=0 invalidates CP at pos=2
    const int diff0[1] = {777};
    tr.on_trunk_write(0, diff0, 1, cps);
    if (!cps.empty() || tr.find_best_checkpoint_idx(q_shared, 2, false, cps) != -1) ok = false;

    // 4) MTP speculative draft overwrite at mtp_pos=2 invalidates CP with mtp_pos=3 while keeping CP with mtp_pos=1
    tr.clear();
    cps.clear();
    const int s4[4] = {5, 6, 7, 8};
    tr.on_trunk_write(0, s4, 4, cps);
    tr.on_mtp_write(0, s4 + 1, 3, false, cps);
    cps.push_back({2, 1, {5, 6}, {6}});
    cps.push_back({4, 3, {5, 6, 7, 8}, {6, 7, 8}});
    const int draft1[1] = {8};
    tr.on_mtp_write(2, draft1, 1, true, cps);
    int m_mtp = tr.find_best_checkpoint_idx(s4, 3, true, cps);
    if (cps.size() != 1 || m_mtp != 0 || cps[0].pos != 2) ok = false;

    // 5) Non-token BF16 embedding write (nullptr) invalidates overlapping checkpoints
    tr.on_trunk_write(1, nullptr, 1, cps);
    if (!cps.empty()) ok = false;

    std::printf("[PASS/CHECK] Prefix Checkpoint DSA/MTP KV Invalidation: %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_elastic_vmm() {
    int dev = 0;
    cudaGetDevice(&dev);
    if (nc_vmm_granularity(dev) == 0) {
        std::printf("[SKIP] Elastic VMM test: CUDA VMM unsupported on device %d\n", dev);
        return true;
    }
    const uint64_t gran = nc_vmm_chunk_bytes(dev);   // the chunk the ranges map (a multiple of the driver granularity)
    NcVmmRange exp_r, kv_r;
    if (!exp_r.reserve(dev, 4 * gran) || !kv_r.reserve(dev, 4 * gran)) {
        std::printf("[FAIL] Elastic VMM reserve failed\n");
        return false;
    }
    if (!exp_r.map_range(0, 4, [&]() { return nc_vmm_chunk_new(dev, gran); })) {
        std::printf("[FAIL] Elastic VMM initial map_range failed\n");
        return false;
    }
    // Write sentinel into expert chunk 0 and chunk 3
    uint32_t w0 = 0xCAFEBABEu, w3 = 0xDEADBEEFu, r0 = 0, r3 = 0;
    cudaMemcpy(exp_r.base(), &w0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(exp_r.base() + 3 * gran, &w3, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r3, exp_r.base() + 3 * gran, 4, cudaMemcpyDeviceToHost);
    if (r0 != w0 || r3 != w3 || exp_r.mapped_prefix() != 4) {
        std::printf("[FAIL] Elastic VMM initial RW mismatch\n");
        return false;
    }
    // Borrow 2 tail chunks from exp_r -> kv_r
    auto borrow_fn = [&]() -> uint64_t {
        int64_t m = exp_r.mapped_prefix();
        return m > 0 ? exp_r.unmap(m - 1) : 0;
    };
    if (!kv_r.map_range(0, 2, borrow_fn)) {
        std::printf("[FAIL] Elastic VMM borrow failed\n");
        return false;
    }
    if (exp_r.mapped_prefix() != 2 || kv_r.mapped_prefix() != 2) {
        std::printf("[FAIL] Elastic VMM count mismatch after borrow\n");
        return false;
    }
    uint32_t kv_w = 0x12345678u, kv_rval = 0;
    cudaMemcpy(kv_r.base() + gran, &kv_w, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(&kv_rval, kv_r.base() + gran, 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(&r0, exp_r.base(), 4, cudaMemcpyDeviceToHost);
    if (kv_rval != kv_w || r0 != w0) {
        std::printf("[FAIL] Elastic VMM RW mismatch after borrow\n");
        return false;
    }
    // Return 1 chunk from kv_r -> exp_r
    uint64_t ret_h = kv_r.unmap(1);
    if (ret_h == 0 || !exp_r.map_range(2, 3, [&]() { return ret_h; })) {
        std::printf("[FAIL] Elastic VMM return failed\n");
        return false;
    }
    bool pass = (exp_r.mapped_prefix() == 3 && kv_r.mapped_prefix() == 1);
    std::printf("[%s] Elastic CUDA VMM (dev=%d, gran=%llu MiB): borrow 2 chunks & return 1 OK\n",
                pass ? "PASS/CHECK" : "FAIL", dev, (unsigned long long)(gran >> 20));
    return pass;
}

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// --host-transfers mapped: nc_copy_segments moves the per-layer transfers through mapped host memory. Host -> device (the
// task list, the CPU experts' output, embeddings) and device -> host with the polled sequence word (the router's output):
// every byte must arrive, for aligned and unaligned sizes, and the host that sees the word must see the bytes before it.
static bool test_copy_segments_mapped() {
    const size_t cap = 64 * 1024;
    uint8_t* h_map = nullptr;
    uint8_t* d_map = nullptr;
    uint8_t* d_buf = nullptr;
    cudaStream_t s = nullptr;
    bool ok = cudaHostAlloc(&h_map, cap + 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
              cudaHostGetDevicePointer(reinterpret_cast<void**>(&d_map), h_map, 0) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&d_buf), cap) == cudaSuccess &&
              cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    if (!ok) {
        std::printf("[FAIL] mapped copy segments: allocation failed\n");
        return false;
    }
    unsigned int* d_flag = reinterpret_cast<unsigned int*>(d_map + cap);
    volatile unsigned int* h_flag = reinterpret_cast<volatile unsigned int*>(h_map + cap);
    *h_flag = 0;
    std::mt19937 rng(7);
    const size_t sizes[3][3] = {{3200, 320, 320}, {3203, 41, 7}, {24576, 640, 6144}};
    std::vector<uint8_t> want(cap), got(cap);
    int bad_in = 0, bad_out = 0, timeouts = 0;
    for (int round = 0; round < 200; ++round) {
        const size_t* sz = sizes[round % 3];
        const size_t offs[3] = {0, 32 * 1024, 48 * 1024 + 16 * (size_t)(round % 2)};
        // in: mapped -> device
        for (size_t i = 0; i < cap; ++i) want[i] = (uint8_t)rng();
        std::memcpy(h_map, want.data(), cap);
        cudaMemsetAsync(d_buf, 0, cap, s);   // on `s`: the default stream does not order against a non-blocking stream
        NcCopySegs in;
        for (int k = 0; k < 3; ++k) in.add(d_map + offs[k], d_buf + offs[k], sz[k]);
        nc_copy_segments(in, s);
        cudaStreamSynchronize(s);
        cudaMemcpy(got.data(), d_buf, cap, cudaMemcpyDeviceToHost);
        for (int k = 0; k < 3; ++k) {
            if (std::memcmp(got.data() + offs[k], want.data() + offs[k], sz[k]) != 0) ++bad_in;
        }
        // out: device -> mapped, then the word
        for (size_t i = 0; i < cap; ++i) want[i] = (uint8_t)rng();
        cudaMemcpy(d_buf, want.data(), cap, cudaMemcpyHostToDevice);
        std::memset(h_map, 0, cap);
        NcCopySegs out;
        for (int k = 0; k < 3; ++k) out.add(d_buf + offs[k], d_map + offs[k], sz[k]);
        const unsigned int seq = (unsigned int)round + 1u;
        nc_copy_segments(out, s, d_flag, seq);
        (void)cudaStreamQuery(s);
        (void)cudaGetLastError();
        const auto t0 = std::chrono::steady_clock::now();
        while (*h_flag != seq) {
            if (std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) { ++timeouts; break; }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        for (int k = 0; k < 3; ++k) {
            if (std::memcmp(h_map + offs[k], want.data() + offs[k], sz[k]) != 0) ++bad_out;
        }
        cudaStreamSynchronize(s);
    }
    const bool err = cudaGetLastError() != cudaSuccess;
    cudaStreamDestroy(s);
    cudaFree(d_buf);
    cudaFreeHost(h_map);
    const bool pass = bad_in == 0 && bad_out == 0 && timeouts == 0 && !err;
    std::printf("[%s] mapped copy segments (200 rounds x 3 segments each way): bad in %d, bad out %d, word timeouts %d\n",
                pass ? "PASS" : "FAIL", bad_in, bad_out, timeouts);
    return pass;
}

// The router words of a prompt pass: three copies of a 4096-token chunk's router output queued at once, each with a word of its own; the
// data of each must be whole as soon as its word shows this round's number.
static bool test_pass_words() {
    const size_t bytes = 4096 * 2 * 10 * sizeof(int32_t), n = bytes / 4, flags = 3 * bytes;
    uint8_t *h = nullptr, *d = nullptr;
    uint32_t* d_buf = nullptr;
    cudaStream_t s = nullptr;
    bool ok = cudaHostAlloc(&h, flags + 3 * 64, cudaHostAllocMapped | cudaHostAllocPortable) == cudaSuccess &&
              cudaHostGetDevicePointer(reinterpret_cast<void**>(&d), h, 0) == cudaSuccess &&
              cudaMalloc(reinterpret_cast<void**>(&d_buf), 3 * bytes) == cudaSuccess && cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) == cudaSuccess;
    int bad = 0, timeouts = 0;
    std::vector<uint32_t> want(3 * n);
    if (ok) std::memset(h, 0, flags + 3 * 64);
    for (uint32_t round = 1; ok && round <= 60; ++round) {
        for (size_t i = 0; i < 3 * n; ++i) want[i] = round * 2654435761u + (uint32_t)i;
        cudaMemcpy(d_buf, want.data(), 3 * bytes, cudaMemcpyHostToDevice);
        for (size_t k = 0; k < 3; ++k) {
            NcCopySegs cs;
            cs.add(d_buf + k * n, d + k * bytes, bytes);
            nc_copy_segments(cs, s, reinterpret_cast<unsigned int*>(d + flags + k * 64), round);
            (void)cudaStreamQuery(s);
        }
        for (size_t k = 0; k < 3; ++k) {
            volatile const unsigned int* word = reinterpret_cast<volatile const unsigned int*>(h + flags + k * 64);
            const auto t0 = std::chrono::steady_clock::now();
            while (*word != round && std::chrono::steady_clock::now() - t0 < std::chrono::seconds(2)) {}
            timeouts += *word != round;
            std::atomic_thread_fence(std::memory_order_acquire);
            bad += std::memcmp(h + k * bytes, want.data() + k * n, bytes) != 0;
        }
        cudaStreamSynchronize(s);
    }
    (void)cudaGetLastError();   // the stream queries' "not ready"
    if (s) cudaStreamDestroy(s);
    if (d_buf) cudaFree(d_buf);
    if (h) cudaFreeHost(h);
    ok = ok && bad == 0 && timeouts == 0;
    std::printf("[%s] router words of a prompt pass (60 rounds x 3 chunks of %zu KB): bad %d, timeouts %d\n", ok ? "PASS" : "FAIL", bytes / 1024, bad, timeouts);
    return ok;
}

// MTP speculative sampling reads the min_p candidates the GPU cut (nc_filter_logits_f32) instead of a full logit row:
// nc_sampling_dist_from_cands on them must give exactly the distribution nc_sampling_dist gives on the full row
// (same ids in the same order, same weights), for several temperatures, min_p, top_p and top_k, and with ties.
static bool test_spec_dist_gpu_cands() {
    const int V = 262144, C = 1024;
    float* d_logits = nullptr;
    float* d_max = nullptr;
    int32_t* d_cnt = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max, 64 * sizeof(float));
    cudaMalloc(&d_cnt, sizeof(int32_t));
    cudaMalloc(&d_val, (size_t)C * sizeof(float));
    cudaMalloc(&d_id, (size_t)(C + 64) * sizeof(int32_t));
    std::mt19937 rng(11);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    std::vector<float> lg((size_t)V);
    const NcSamplingParams cases[] = {{0.7f, 0.95f, 0.005f, 0}, {1.0f, 1.0f, 0.005f, 0}, {0.3f, 0.9f, 0.05f, 40},
                                      {1.5f, 0.8f, 0.001f, 0}, {1.0f, 0.95f, 0.1f, 5}};
    int rows = 0, mismatches = 0, fallbacks = 0;
    for (int r = 0; r < 12; ++r) {
        for (int i = 0; i < V; ++i) lg[(size_t)i] = nd(rng);
        for (int k = 0; k < 8; ++k) lg[(size_t)(rng() % V)] = 14.0f + (float)(rng() % 4);   // a few peaks, some tied
        cudaMemcpy(d_logits, lg.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);
        for (const auto& sp : cases) {
            nc_filter_logits_f32(d_logits, V, sp.temp, sp.min_p, d_max, d_cnt, d_val, d_id, C, nullptr);
            int cnt = 0;
            float mx = 0.0f;
            int am = 0;
            cudaMemcpy(&cnt, d_cnt, sizeof(int), cudaMemcpyDeviceToHost);
            cudaMemcpy(&mx, d_max, sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(&am, d_id + C, sizeof(int), cudaMemcpyDeviceToHost);
            if (cnt <= 0 || cnt > C) { ++fallbacks; continue; }
            std::vector<float> val((size_t)cnt);
            std::vector<int32_t> id((size_t)cnt);
            cudaMemcpy(val.data(), d_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost);
            cudaMemcpy(id.data(), d_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost);
            std::vector<std::pair<float, int>> cands;
            for (int k = 0; k < cnt; ++k) cands.push_back({val[(size_t)k], (int)id[(size_t)k]});
            NcSamplingDist a, b;
            nc_sampling_dist_from_cands(cands, mx, am, sp, a);
            nc_sampling_dist(lg.data(), V, sp, b);
            ++rows;
            if (a.ids != b.ids || a.w != b.w || a.total != b.total || a.greedy != b.greedy) ++mismatches;
        }
    }
    cudaFree(d_logits); cudaFree(d_max); cudaFree(d_cnt); cudaFree(d_val); cudaFree(d_id);
    const bool pass = mismatches == 0 && rows > 0;
    std::printf("[%s] speculative sampling from GPU candidates == full row: %d rows compared, %d mismatches, %d over %d candidates\n",
                pass ? "PASS" : "FAIL", rows, mismatches, fallbacks, C);
    return pass;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
    int cc_major = 0, cc_minor = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    cudaDeviceGetAttribute(&cc_minor, cudaDevAttrComputeCapabilityMinor, 0);
    if (!nc_grouped_mxfp4_tc_supported(cc_major * 10 + cc_minor)) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: no tensor-core path on this device (groups stay <= 8 tokens)\n");
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

// The tiled prompt kernels (nc_mxfp4_experts_tiled) against the grouped WMMA kernels: groups of every size 1..64 and several per
// expert; the intermediate must be bit-identical, the token sums equal up to fp32 rounding, two runs and any cut into passes
// byte-equal.
static bool test_moe_tiled_vs_grouped() {
    const int T = 512, L = 768, I = 4096, E = 48;
    if (!nc_moe_tiled_supported(L, I)) {
        std::printf("[PASS/CHECK] tiled MoE kernels: not on this device\n");
        return true;
    }
    std::mt19937 rng(20261222);
    const size_t w1b = (size_t)I * L / 2, s1b = (size_t)I * L / 32, eb = 2 * (w1b + s1b);
    std::vector<uint8_t> h_exp(eb * E);
    for (auto& b : h_exp) b = (uint8_t)(rng() & 0xFF);
    for (int e = 0; e < E; ++e)
        for (size_t i = 0; i < s1b; ++i) {   // scales over the checkpoint's range (2^-66 .. 2^-1) in some experts, a usual range in the rest
            const int lo = (e % 8 == 0) ? 61 : 116, n = (e % 8 == 0) ? 66 : 8;
            h_exp[eb * e + w1b + i] = (uint8_t)(lo + rng() % n);
            h_exp[eb * e + 2 * w1b + s1b + i] = (uint8_t)(lo + rng() % n);
        }
    std::vector<uint16_t> h_lat((size_t)T * L);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    for (auto& v : h_lat) v = f32_to_bf16(nd(rng));
    uint8_t* d_exp; __nv_bfloat16 *d_lat, *d_inter, *d_inter_t, *d_lat_t; float *d_ref, *d_sum, *d_wt; int32_t* d_tok; GpuExpertGroup* d_grp;
    long long* d_fix;
    std::vector<GpuExpertGroup> groups;
    std::vector<int32_t> tok; std::vector<float> wt;
    for (int e = 0; e < E; ++e) {
        int left = (e < 40) ? 1 + (e * 64) / 39 : 65 + (int)(rng() % 120);   // counts 1..64, then experts with 2-3 groups
        while (left > 0) {
            const int c = std::min(left, 64);
            GpuExpertGroup g{};
            g.w1_packed = reinterpret_cast<const uint8_t*>((size_t)e);   // the expert's index until d_exp exists
            g.tok_offset = (int)tok.size(); g.count = c;
            for (int j = 0; j < c; ++j) { tok.push_back((int32_t)(rng() % T)); wt.push_back(0.02f + 0.3f * (float)(rng() % 1000) / 1000.0f); }
            while (tok.size() & 15) { tok.push_back(0); wt.push_back(0.0f); }
            groups.push_back(g); left -= c;
        }
    }
    const size_t NT = tok.size();
    cudaMalloc(&d_exp, h_exp.size()); cudaMalloc(&d_lat, h_lat.size() * 2);
    cudaMalloc(&d_inter, NT * I * 2); cudaMalloc(&d_inter_t, NT * I * 2); cudaMalloc(&d_lat_t, NT * L * 2);
    cudaMalloc(&d_ref, (size_t)T * L * 4); cudaMalloc(&d_sum, (size_t)T * L * 4); cudaMalloc(&d_fix, (size_t)T * L * 8);
    cudaMalloc(&d_tok, NT * 4); cudaMalloc(&d_wt, NT * 4); cudaMalloc(&d_grp, groups.size() * sizeof(GpuExpertGroup));
    for (auto& g : groups) {
        const uint8_t* b = d_exp + eb * reinterpret_cast<size_t>(g.w1_packed);
        g.w1_packed = b; g.w1_scale = b + w1b; g.w2_packed = b + w1b + s1b; g.w2_scale = b + 2 * w1b + s1b;
    }
    cudaMemcpy(d_exp, h_exp.data(), h_exp.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat.data(), h_lat.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, tok.data(), NT * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, wt.data(), NT * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, groups.data(), groups.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemset(d_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_inter, 0, NT * I * 2);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, (int)groups.size(), d_tok, d_wt, d_inter, d_ref, L, I, 16.0f, nullptr, true);
    auto run = [&](int scratch_tasks, std::vector<float>& out) {
        cudaMemset(d_fix, 0, (size_t)T * L * 8);
        const int passes = nc_mxfp4_experts_tiled(d_lat, d_grp, groups.data(), (int)groups.size(), d_tok, d_wt, d_lat_t, d_inter_t, scratch_tasks,
                                                  d_fix, L, I, 16.0f, nullptr);
        nc_moe_accum_to_f32(d_fix, d_sum, (int64_t)T * L, nullptr);
        cudaDeviceSynchronize();
        out.resize((size_t)T * L);
        cudaMemcpy(out.data(), d_sum, out.size() * 4, cudaMemcpyDeviceToHost);
        return passes;
    };
    std::vector<float> a, b, c, ref((size_t)T * L);
    const int p1 = run((int)NT, a);
    std::vector<uint16_t> hi(NT * I), hit(NT * I);
    cudaMemcpy(hi.data(), d_inter, hi.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(hit.data(), d_inter_t, hit.size() * 2, cudaMemcpyDeviceToHost);
    run((int)NT, b);
    const int p2 = run(160, c);
    cudaMemcpy(ref.data(), d_ref, ref.size() * 4, cudaMemcpyDeviceToHost);
    size_t inter_bad = 0, inter_nz = 0;
    for (const auto& g : groups)
        for (int r = 0; r < g.count; ++r)
            for (int x = 0; x < I; ++x) {
                const size_t t = (size_t)(g.tok_offset + (r & ~15)) * I + (size_t)(x >> 4) * 256 + (size_t)(r & 15) * 16 + (x & 15);
                const uint16_t want = hi[(size_t)(g.tok_offset + r) * I + x];
                inter_bad += hit[t] != want; inter_nz += want != 0;
            }
    double e2 = 0, s2 = 0, mx = 0;
    for (size_t i = 0; i < ref.size(); ++i) { const double d = (double)a[i] - ref[i]; e2 += d * d; s2 += (double)ref[i] * ref[i]; mx = std::max(mx, std::fabs(d)); }
    const double rel = std::sqrt(e2 / s2);
    const bool same = std::memcmp(a.data(), b.data(), a.size() * 4) == 0, same_cut = std::memcmp(a.data(), c.data(), a.size() * 4) == 0;
    uint32_t* d_cnt; uint32_t cnt[2] = {1, 1};
    cudaMalloc(&d_cnt, 8); cudaMemset(d_cnt, 0, 8);
    nc_moe_activation_check(d_cnt, 16.0f, nullptr);
    cudaDeviceSynchronize();
    cudaMemcpy(cnt, d_cnt, 8, cudaMemcpyDeviceToHost);
    const uint8_t s_ok[3] = {2, 100, 127}, s_lo[3] = {2, 1, 127}, s_hi[3] = {128, 100, 3};
    const bool scales = nc_moe_scales_ok(s_ok, 3) && !nc_moe_scales_ok(s_lo, 3) && !nc_moe_scales_ok(s_hi, 3);
    const bool ok = inter_bad == 0 && inter_nz > NT && rel < 3e-7 && same && same_cut && p1 == 1 && p2 > 3 && cnt[0] == 0 && cnt[1] > 0 && scales;
    std::printf("[%s] tiled MoE kernels: %zu groups, intermediate values differing %zu (nonzero %zu), sums rel rms %.2e max %.2e, rerun %s, "
                "%d passes %s, activation: %u of all positive floats differ, %u exact\n", ok ? "PASS" : "FAIL", groups.size(), inter_bad, inter_nz,
                rel, mx, same ? "equal" : "DIFFERS", p2, same_cut ? "equal" : "DIFFER", cnt[0], cnt[1]);
    for (void* p : {(void*)d_exp, (void*)d_lat, (void*)d_inter, (void*)d_inter_t, (void*)d_lat_t, (void*)d_ref, (void*)d_sum, (void*)d_fix,
                    (void*)d_tok, (void*)d_wt, (void*)d_grp, (void*)d_cnt}) cudaFree(p);
    return ok;
}

// GGUF blocks with random codes; the fp16 scales finite, some subnormal, a few zero.
static std::vector<uint8_t> random_gguf_rows(NcQuantType qt, int N, int K, std::mt19937& rng) {
    std::vector<uint8_t> v((size_t)N * nc_qtype_row_bytes(qt, K));
    for (auto& b : v) b = (uint8_t)rng();
    for (size_t at = 0; at < v.size(); at += nc_qtype_block_bytes(qt))
        for (int k = 0; k < (qt == NcQuantType::Q4_K ? 2 : 1); ++k) {   // Q4_K: d and dmin
            const uint32_t r = rng();
            const uint16_t h = (r >> 16) % 50 == 0 ? 0 : (uint16_t)((r & 0x83FFu) | ((r >> 24) % 8) << 10);
            std::memcpy(&v[at + 2 * k], &h, 2);
        }
    return v;
}
static const NcQuantType kTileTypes[] = {NcQuantType::IQ2_XXS, NcQuantType::IQ2_S, NcQuantType::IQ3_XXS, NcQuantType::IQ3_S,
                                         NcQuantType::IQ4_XS, NcQuantType::Q4_K, NcQuantType::Q8_0, NcQuantType::BF16};

// nc_tq_pack moves bits only: every weight decoded from a record equals the GGUF decoder's.
static bool test_tile_layout() {
    std::mt19937 rng(20261226);
    size_t bad = 0, n = 0;
    bool sizes = !nc_tq_fits(NcQuantType::IQ3_S, 24, 768) && !nc_tq_fits(NcQuantType::IQ3_S, 16, 128) && !nc_tq_fits(NcQuantType::Q6_K, 16, 256);
    for (NcQuantType qt : kTileTypes) {
        const int N = 48, K = 1024;
        sizes = sizes && nc_tq_fits(qt, N, K) && nc_tq_record_bytes(qt) == 16 * nc_qtype_row_bytes(qt, 256);
        const std::vector<uint8_t> src = random_gguf_rows(qt, N, K, rng);
        std::vector<uint8_t> t(src.size());
        nc_tq_pack(qt, src.data(), t.data(), N, K);
        std::vector<float> want((size_t)K);
        float got[16][256];
        for (int r = 0; r < N; ++r) {
            nc_dq::dequant_row_f32(qt, src.data() + (size_t)r * nc_qtype_row_bytes(qt, K), want.data(), K);
            for (int c = 0; c < K / 256; ++c) {
                nc_tq_unpack_f32(qt, t.data() + (size_t)((r / 16) * (K / 256) + c) * nc_tq_record_bytes(qt), got);
                for (int j = 0; j < 256; ++j, ++n) bad += !(got[r & 15][j] == want[(size_t)(c * 256 + j)]);
            }
        }
    }
    const bool ok = bad == 0 && sizes;
    std::printf("[%s] GGUF blocks laid out for the matrix cores: %zu of %zu weights differ, sizes %s\n", ok ? "PASS" : "FAIL", bad, n, sizes ? "ok" : "WRONG");
    return ok;
}

// The kernels of nc_tile_kernels.cu against float64: dense products, the unpacked BF16 matrix, and experts as prompt groups, window groups and
// the packet of one token.  The sums over a token's experts must not depend on how the tasks were grouped.
static bool test_tile_kernels() {
    if (!nc_tq_supported()) {
        std::printf("[PASS/CHECK] tiled GGUF kernels: not on this device\n");
        return true;
    }
    using bf = __nv_bfloat16;
    std::mt19937 rng(20261227);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<void*> mem;
    auto up = [&](const auto& v) {
        void* p = nullptr;
        cudaMalloc(&p, v.size() * sizeof(v[0]));
        cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice);
        mem.push_back(p);
        return p;
    };
    auto zeros = [&](size_t bytes) { return up(std::vector<uint8_t>(bytes, 0)); };
    auto values = [&](size_t n) { std::vector<uint16_t> v(n); for (auto& x : v) x = f32_to_bf16(nd(rng) * std::exp(nd(rng))); return v; };
    // row r of a GGUF matrix times x in float64, and the sum of the products' magnitudes
    auto dot = [&](NcQuantType qt, const std::vector<uint8_t>& w, int r, int K, const uint16_t* x, double& mag) {
        static thread_local std::vector<float> row;
        row.resize((size_t)K);
        nc_dq::dequant_row_f32(qt, w.data() + (size_t)r * nc_qtype_row_bytes(qt, K), row.data(), K);
        double y = 0;
        mag = 1e-300;
        for (int k = 0; k < K; ++k) { const double q = (double)row[(size_t)k] * bf16_to_f32(x[k]); y += q; mag += std::fabs(q); }
        return y;
    };
    // rows laid out as the engine does it: zero rows up to a multiple of 16
    auto packed = [&](NcQuantType qt, std::vector<uint8_t> rows, int N, int K) {
        rows.resize((size_t)((N + 15) / 16 * 16) * nc_qtype_row_bytes(qt, K), 0);
        std::vector<uint8_t> t(rows.size());
        nc_tq_pack(qt, rows.data(), t.data(), (N + 15) / 16 * 16, K);
        return t;
    };
    double dense_err = 0;
    size_t unpack_bad = 0, round_bad = 0, beyond = 0;
    for (NcQuantType qt : kTileTypes)
        for (int K : {768, 3072}) {   // one wave and several waves per row tile
            const int N = K == 768 ? 48 : 40, M = 11;   // 8 + 3 tokens; whole and padded tiles
            const std::vector<uint8_t> src = random_gguf_rows(qt, N, K, rng), t = packed(qt, src, N, K);
            const std::vector<uint16_t> x = values((size_t)M * K);
            NcLinearWeight W;
            W.qtype = NcQuantType::TILED; W.tile_type = qt; W.N = N; W.K = K;
            W.raw = static_cast<uint8_t*>(up(t));
            const bf* dx = static_cast<const bf*>(up(x));
            void *d32 = zeros((size_t)M * N * 4), *d16 = zeros((size_t)M * N * 2), *du = zeros((size_t)N * K * 2);
            nc_tq_gemv(dx, W, static_cast<float*>(d32), M, nullptr);
            nc_tq_gemv(dx, W, static_cast<bf*>(d16), M, nullptr);
            nc_tq_unpack_bf16(W, static_cast<bf*>(du), nullptr);
            cudaDeviceSynchronize();
            std::vector<float> y((size_t)M * N), row((size_t)K);
            std::vector<uint16_t> y16(y.size()), u((size_t)N * K);
            cudaMemcpy(y.data(), d32, y.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(y16.data(), d16, y16.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(u.data(), du, u.size() * 2, cudaMemcpyDeviceToHost);
            for (int m = 0; m < M; ++m)
                for (int r = 0; r < N; ++r) {
                    double mag;
                    const double want = dot(qt, src, r, K, x.data() + (size_t)m * K, mag);
                    dense_err = std::max(dense_err, std::fabs(y[(size_t)m * N + r] - want) / mag);
                    round_bad += y16[(size_t)m * N + r] != f32_to_bf16(y[(size_t)m * N + r]);
                }
            for (int r = 0; r < N; ++r) {
                nc_dq::dequant_row_f32(qt, src.data() + (size_t)r * nc_qtype_row_bytes(qt, K), row.data(), K);
                for (int k = 0; k < K; ++k) unpack_bad += bf16_to_f32(u[(size_t)r * K + k]) != bf16_to_f32(f32_to_bf16(row[(size_t)k]));
            }
        }
    // what a decode window does: matrices of different types and sizes over one input, 1 .. 8 tokens; nothing may be written past the last token
    for (int M = 1; M <= 8; ++M) {
        const int K = 3072, n = 5, N[n] = {3072, 24, 1536, 72, 4};
        const NcQuantType qt[n] = {NcQuantType::IQ3_S, NcQuantType::BF16, NcQuantType::IQ3_S, NcQuantType::BF16, NcQuantType::Q8_0};
        const std::vector<uint16_t> x = values((size_t)8 * K);
        std::vector<std::vector<uint8_t>> src;
        NcLinearWeight W[n];
        NcTqGemv q[n];
        void* out[n];
        for (int i = 0; i < n; ++i) {
            src.push_back(random_gguf_rows(qt[i], N[i], K, rng));
            W[i].qtype = NcQuantType::TILED; W[i].tile_type = qt[i]; W[i].N = N[i]; W[i].K = K;
            W[i].raw = static_cast<uint8_t*>(up(packed(qt[i], src[(size_t)i], N[i], K)));
            out[i] = up(std::vector<float>((size_t)9 * N[i], -77.0f));
        }
        const bf* dx = static_cast<const bf*>(up(x));
        for (int i = 0; i < n; ++i) q[i] = NcTqGemv{dx, &W[i], out[i], true};
        nc_tq_gemv(q, n, M, nullptr);
        cudaDeviceSynchronize();
        for (int i = 0; i < n; ++i) {
            std::vector<float> y((size_t)9 * N[i]);
            cudaMemcpy(y.data(), out[i], y.size() * 4, cudaMemcpyDeviceToHost);
            for (size_t j = (size_t)M * N[i]; j < y.size(); ++j) beyond += y[j] != -77.0f;
            for (int m = 0; m < M; ++m)
                for (int r = 0; r < N[i]; r += N[i] > 100 ? 37 : 1) {
                    double mag;
                    const double want = dot(qt[i], src[(size_t)i], r, K, x.data() + (size_t)m * K, mag);
                    dense_err = std::max(dense_err, std::fabs(y[(size_t)m * N[i] + r] - want) / mag);
                }
        }
    }
    const int L = 768, I = 4096, T = 104;
    double exp_err = 0;
    size_t act_far = 0, act_n = 0;
    int passes = 0;
    bool same = true;
    using QT = NcQuantType;
    for (auto [q1, q2] : std::vector<std::pair<QT, QT>>{{QT::IQ3_S, QT::IQ3_XXS}, {QT::IQ2_XXS, QT::IQ2_S}, {QT::IQ3_XXS, QT::IQ3_S}, {QT::Q4_K, QT::IQ4_XS},
                                                          {QT::Q8_0, QT::Q4_K}}) {
        const std::vector<uint8_t> w1 = random_gguf_rows(q1, I, L, rng), w2 = random_gguf_rows(q2, L, I, rng);
        std::vector<uint8_t> t1(w1.size()), t2(w2.size());
        nc_tq_pack(q1, w1.data(), t1.data(), I, L);
        nc_tq_pack(q2, w2.data(), t2.data(), L, I);
        const uint8_t *d1 = static_cast<const uint8_t*>(up(t1)), *d2 = static_cast<const uint8_t*>(up(t2));
        std::vector<uint16_t> x = values((size_t)T * L);
        const bf* dx = static_cast<const bf*>(up(x));
        void *fix = zeros((size_t)T * L * 8), *sum = zeros((size_t)T * L * 4), *inter = zeros((size_t)2 * T * I * 2), *til = zeros((size_t)2 * T * L * 2);
        // every token once with weight 0.25; mode 0 = prompt groups, 1 = window groups, 2 = packets of one token.  The result and the first matrix's output.
        auto run = [&](int mode, const std::vector<int>& counts, std::vector<float>& out, std::vector<uint16_t>& h, int scratch = 0) {
            std::vector<GpuExpertGroup> g;
            std::vector<int32_t> tok;
            std::vector<float> wt;
            int t = 0;
            for (int c : counts) {
                g.push_back(GpuExpertGroup{d1, nullptr, d2, nullptr, (int32_t)tok.size(), c});
                for (int i = 0; i < c; ++i) { tok.push_back(t++); wt.push_back(0.25f); }
                while (mode == 0 && (tok.size() & 15)) { tok.push_back(0); wt.push_back(0.0f); }
            }
            const GpuExpertGroup* dg = static_cast<const GpuExpertGroup*>(up(g));
            const int32_t* dt = static_cast<const int32_t*>(up(tok));
            const float* dw = static_cast<const float*>(up(wt));
            const std::vector<const uint8_t*> p1(g.size(), d1), p2(g.size(), d2);
            long long* fx = static_cast<long long*>(fix);
            bf *di = static_cast<bf*>(inter), *dl = static_cast<bf*>(til);
            cudaMemset(fix, 0, (size_t)T * L * 8);
            if (mode == 0) passes = nc_tq_experts_tiled(q1, q2, dx, dg, g.data(), (int)g.size(), dt, dw, dl, di, scratch ? scratch : 2 * T, fx, L, I, 16.0f, nullptr);
            else if (mode == 1) nc_tq_experts_groups(q1, q2, dx, dg, (int)g.size(), *std::max_element(counts.begin(), counts.end()), dt, dw, di, fx, L, I, 16.0f, nullptr);
            else nc_tq_experts_packet(q1, q2, dx, static_cast<const uint8_t* const*>(up(p1)), static_cast<const uint8_t* const*>(up(p2)), dt, dw, (int)g.size(), di, fx, L, I, 16.0f, nullptr);
            nc_moe_accum_to_f32(fx, static_cast<float*>(sum), (int64_t)T * L, nullptr);
            cudaDeviceSynchronize();
            out.resize((size_t)T * L);
            cudaMemcpy(out.data(), sum, out.size() * 4, cudaMemcpyDeviceToHost);
            if (scratch) return;                                    // several passes over a smaller scratch: only the sums are complete
            std::vector<uint16_t> raw((size_t)2 * T * I);
            cudaMemcpy(raw.data(), inter, raw.size() * 2, cudaMemcpyDeviceToHost);
            h.assign((size_t)T * I, 0);
            for (const auto& q : g)
                for (int r = 0; r < q.count; ++r)
                    for (int c = 0; c < I; ++c)
                        h[(size_t)tok[(size_t)(q.tok_offset + r)] * I + c] = mode == 0
                            ? raw[(size_t)(q.tok_offset + (r & ~15)) * I + (size_t)(c >> 4) * 256 + (size_t)(r & 15) * 16 + (c & 15)]
                            : raw[(size_t)(q.tok_offset + r) * I + c];
        };
        std::vector<float> pr, pr2, win, one;
        std::vector<uint16_t> hp, hw, ho;
        run(0, {64, 40}, pr, hp);                               // 4 and 3 token tiles
        run(0, {17, 3, 4, 50, 30}, pr2, ho);
        same = same && pr == pr2 && hp == ho && passes == 1;
        run(0, {17, 3, 4, 50, 30}, pr2, ho, 64);
        same = same && pr == pr2 && passes > 1;
        run(1, {8, 1, 2, 5, 3, 4, 1, 8, 8, 8, 8, 8, 8, 8, 8, 8, 8}, win, hw);
        run(2, std::vector<int>((size_t)T, 1), one, ho);
        same = same && win == one && hw == ho && hp == ho;
        for (int t : {0, 45, T - 1}) {
            for (int r = 0; r < I; r += 7, ++act_n) {   // first matrix and activation: BF16, so next to a rounding boundary it may be the neighbour
                double mag;
                const double v = dot(q1, w1, r, L, x.data() + (size_t)t * L, mag), c = bf16_to_f32(f32_to_bf16((float)(16.0 * std::tanh(std::max(v, 0.0) / 16.0))));
                act_far += std::abs((int)hp[(size_t)t * I + r] - (int)f32_to_bf16((float)(c * c))) > 2;
            }
            for (int r = 0; r < L; r += 3) {            // second matrix over the first one's own output
                double mag;
                const double v = 0.25 * dot(q2, w2, r, I, hp.data() + (size_t)t * I, mag);
                for (const auto* o : {&pr, &win}) exp_err = std::max(exp_err, std::fabs((*o)[(size_t)t * L + r] - v) / (0.25 * mag));
            }
        }
    }
    for (void* p : mem) cudaFree(p);
    const bool ok = dense_err < 1e-6 && unpack_bad == 0 && round_bad == 0 && beyond == 0 && exp_err < 1e-6 && act_far == 0 && same;
    std::printf("[%s] tiled GGUF kernels vs fp64: dense %.1e, experts %.1e (of the products' magnitudes), unpacked weights wrong %zu, written past the last token %zu, "
                "activations off by > 2 ulp %zu of %zu, grouping %s\n", ok ? "PASS" : "FAIL", dense_err, exp_err, unpack_bad + round_bad, beyond, act_far, act_n, same ? "changes nothing" : "CHANGES THE RESULT");
    return ok;
}

// MXFP4 experts of decode windows on the matrix cores: the first matrix's output has the bits of the prompt kernels, one-token packets give the
// bits of groups, and the second matrix is as close to fp64 as the older kernels.
static bool test_mxfp4_windows() {
    const int T = 40, L = 768, I = 4096, E = 9;
    if (!nc_moe_tiled_supported(L, I)) {
        std::printf("[PASS/CHECK] MXFP4 windows on the matrix cores: not on this device\n");
        return true;
    }
    using bf = __nv_bfloat16;
    std::mt19937 rng(20261228);
    std::normal_distribution<float> nd(0.0f, 2.0f);
    const size_t wb = (size_t)I * L / 2, sb = (size_t)I * L / 32, eb = 2 * (wb + sb);
    std::vector<uint8_t> h_exp(eb * E);
    for (auto& b : h_exp) b = (uint8_t)rng();
    for (int e = 0; e < E; ++e)
        for (size_t i = 0; i < sb; ++i) {
            h_exp[eb * e + wb + i] = (uint8_t)(e == 0 ? 2 + rng() % 126 : 114 + rng() % 10);
            h_exp[eb * e + 2 * wb + sb + i] = (uint8_t)(114 + rng() % 10);
        }
    std::vector<uint16_t> x((size_t)T * L);
    for (auto& v : x) v = f32_to_bf16(nd(rng));
    std::vector<void*> mem;
    auto up = [&](const auto& v) {
        void* p = nullptr;
        cudaMalloc(&p, v.size() * sizeof(v[0]));
        cudaMemcpy(p, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice);
        mem.push_back(p);
        return p;
    };
    const uint8_t* de = static_cast<const uint8_t*>(up(h_exp));
    const bf* dx = static_cast<const bf*>(up(x));
    bf *di = static_cast<bf*>(up(std::vector<uint16_t>((size_t)8 * T * I))), *dl = static_cast<bf*>(up(std::vector<uint16_t>((size_t)8 * T * L)));
    long long* fx = static_cast<long long*>(up(std::vector<long long>((size_t)T * L)));
    float* sum = static_cast<float*>(up(std::vector<float>((size_t)T * L)));
    // token t's expert: groups of 1, 2, 3 .. 8 tokens, then the rest
    auto expert_of = [](int t) { int e = 0; while (t > e) t -= ++e; return e; };
    int widest = 0;
    // mode 0 = prompt kernels, 1 = window groups, 2 = packets, 3 = the older window kernels
    auto run = [&](int mode, std::vector<float>& out, std::vector<uint16_t>& h) {
        std::vector<GpuExpertGroup> g;
        std::vector<int32_t> tok;
        std::vector<float> wt;
        for (int e = 0; e < E; ++e) {
            const uint8_t* b = de + eb * e;
            std::vector<int> mine;
            for (int t = 0; t < T; ++t) if (expert_of(t) == e) mine.push_back(t);
            widest = std::max(widest, (int)mine.size());
            for (size_t i = 0; i < mine.size(); i += mode == 2 ? 1 : mine.size()) {
                const int c = mode == 2 ? 1 : (int)mine.size();
                g.push_back(GpuExpertGroup{b, b + wb, b + wb + sb, b + 2 * wb + sb, (int32_t)tok.size(), c});
                for (int j = 0; j < c; ++j) { tok.push_back(mine[i + (size_t)j]); wt.push_back(0.1f + 0.01f * (float)mine[i + (size_t)j]); }
                while (mode == 0 && (tok.size() & 15)) { tok.push_back(0); wt.push_back(0.0f); }
            }
        }
        const GpuExpertGroup* dg = static_cast<const GpuExpertGroup*>(up(g));
        const int32_t* dt = static_cast<const int32_t*>(up(tok));
        const float* dw = static_cast<const float*>(up(wt));
        cudaMemset(fx, 0, (size_t)T * L * 8);
        cudaMemset(sum, 0, (size_t)T * L * 4);
        if (mode == 0) nc_mxfp4_experts_tiled(dx, dg, g.data(), (int)g.size(), dt, dw, dl, di, 8 * T, fx, L, I, 16.0f, nullptr);
        else if (mode == 1) nc_mx_experts_groups(dx, dg, (int)g.size(), widest, dt, dw, di, fx, L, I, 16.0f, nullptr);
        else if (mode == 3) nc_mxfp4_experts_gpu_grouped(dx, dg, (int)g.size(), dt, dw, di, sum, L, I, 16.0f, nullptr, false);
        else {
            std::vector<const uint8_t*> p[4];
            for (const auto& q : g) { p[0].push_back(q.w1_packed); p[1].push_back(q.w1_scale); p[2].push_back(q.w2_packed); p[3].push_back(q.w2_scale); }
            auto ptrs = [&](int k) { return static_cast<const uint8_t* const*>(up(p[k])); };
            nc_mx_experts_packet(dx, ptrs(0), ptrs(1), ptrs(2), ptrs(3), dt, dw, (int)g.size(), di, fx, L, I, 16.0f, nullptr);
        }
        if (mode != 3) nc_moe_accum_to_f32(fx, sum, (int64_t)T * L, nullptr);
        cudaDeviceSynchronize();
        out.resize((size_t)T * L);
        cudaMemcpy(out.data(), sum, out.size() * 4, cudaMemcpyDeviceToHost);
        std::vector<uint16_t> raw((size_t)8 * T * I);
        cudaMemcpy(raw.data(), di, raw.size() * 2, cudaMemcpyDeviceToHost);
        h.assign((size_t)T * I, 0);
        for (const auto& q : g)
            for (int r = 0; r < q.count; ++r)
                for (int c = 0; c < I; ++c)
                    h[(size_t)tok[(size_t)(q.tok_offset + r)] * I + c] = mode == 0
                        ? raw[(size_t)(q.tok_offset + (r & ~15)) * I + (size_t)(c >> 4) * 256 + (size_t)(r & 15) * 16 + (c & 15)]
                        : raw[(size_t)(q.tok_offset + r) * I + c];
    };
    std::vector<float> s[4];
    std::vector<uint16_t> h[4];
    for (int m = 0; m < 4; ++m) run(m, s[m], h[m]);
    // the second matrix over the first one's output in fp64: the largest error as a part of the products' magnitudes
    double err[4] = {0, 0, 0, 0};
    static const double kMag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
    for (int t = 0; t < T; t += 5)
        for (int r = 0; r < L; r += 3) {
            const uint8_t* b = h_exp.data() + eb * (size_t)expert_of(t) + wb + sb;
            double y = 0, mag = 1e-300;
            for (int k = 0; k < I; ++k) {
                const uint32_t q = b[(size_t)r * (I / 2) + (size_t)(k >> 1)] >> (4 * (k & 1));
                const double v = (q & 8 ? -1.0 : 1.0) * kMag[q & 7] * std::ldexp(1.0, (int)b[wb + (size_t)r * (I / 32) + (size_t)(k >> 5)] - 127) *
                                 bf16_to_f32(h[0][(size_t)t * I + (size_t)k]);
                y += v;
                mag += std::fabs(v);
            }
            const double w = 0.1f + 0.01f * (float)t;
            for (int m = 0; m < 4; ++m) err[m] = std::max(err[m], std::fabs(s[m][(size_t)t * L + (size_t)r] - w * y) / (w * mag));
        }
    size_t nz = 0;
    for (uint16_t v : h[0]) nz += v != 0;
    for (void* p : mem) cudaFree(p);
    const bool bits = h[1] == h[0] && h[2] == h[0] && s[1] == s[2];
    const bool ok = bits && widest == 8 && nz > h[0].size() / 4 && err[1] < 1e-6 && err[2] < 1e-6;
    std::printf("[%s] MXFP4 windows on the matrix cores: bits of the first matrix and of packets %s; error against fp64 %.1e (prompt kernels %.1e, older window kernels "
                "%.1e) of the products' magnitudes\n", ok ? "PASS" : "FAIL", bits ? "equal" : "DIFFER", err[1], err[0], err[3]);
    return ok;
}

// Slots of an interleaved pool: with equal sizes the formula of the pool before 2026-12-26 (slot s of layer i is unit s * layers + i), with
// different sizes a count by hand.
static bool test_elastic_slots() {
    size_t bad = 0, n = 0;
    const uint64_t unit = 48, layers = 5;
    for (uint64_t mapped = 0; mapped < 3000; mapped += 7)
        for (uint64_t i = 0; i < layers; ++i, ++n) {
            const uint64_t units = mapped / unit;
            const int want = units > i ? (int)std::min<uint64_t>(9, (units - i - 1) / layers + 1) : 0;
            bad += nc_elastic_slots(mapped, i * unit, unit, layers * unit, 9) != want;
        }
    const uint64_t size[4] = {32, 80, 16, 64}, row = 192;
    for (uint64_t mapped = 0; mapped < 2000; mapped += 3) {
        uint64_t off = 0;
        for (uint64_t i = 0; i < 4; off += size[i], ++i, ++n) {
            int want = 0;
            while (want < 7 && (uint64_t)want * row + off + size[i] <= mapped) ++want;
            bad += nc_elastic_slots(mapped, off, size[i], row, 7) != want;
        }
    }
    std::printf("[%s] slots of the interleaved expert pool: %zu of %zu wrong\n", bad ? "FAIL" : "PASS", bad, n);
    return bad == 0;
}

static bool test_vision_ops() {
    std::string err;
    auto gpu = nc_make_gpu_vision_ops(0, err);
    if (!gpu) {
        std::printf("[FAIL] vision GPU operations: %s\n", err.c_str());
        return false;
    }
    NcVisionHostOps host;
    std::mt19937 rng(7123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    auto random = [&](size_t n) {
        std::vector<float> v(n);
        for (float& x : v) x = dist(rng);
        return v;
    };
    auto compare = [&](const std::string& name, const std::vector<float>& a, const std::vector<float>& b, double limit = 1e-5) {
        if (a.size() != b.size()) return false;
        double d = 0.0, n = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            d += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
            n += static_cast<double>(b[i]) * b[i];
        }
        const double error = n > 0.0 ? std::sqrt(d / n) : std::sqrt(d);
        if (!(error <= limit)) {
            std::printf("[FAIL] vision %s relative error %.3g\n", name.c_str(), error);
            return false;
        }
        return true;
    };
    auto download = [&](float* p, size_t n) {
        std::vector<float> out(n);
        if (!gpu->download(out.data(), p, n, err)) ok = false;
        return out;
    };

    const size_t n = 37;
    auto src = random(n);
    float* d = gpu->alloc(n, err);
    if (!d || !gpu->upload(d, src.data(), n, err)) return false;
    ok = compare("upload", download(d, n), src) && ok;

    const int heads = 2, hd = 8, half = hd / 2;
    for (const int rows : {1, 5, 300}) {
        const int dim = 17;
        auto x = random(rows * dim), w = random(dim);
        std::vector<float> expected(rows * dim);
        float* dws = gpu->alloc(dim, err);
        float* dx = gpu->alloc(rows * dim, err), *dw = gpu->alloc(dim, err), *dn = gpu->alloc(rows * dim, err);
        std::vector<uint16_t> wb(dim);
        for (size_t i = 0; i < wb.size(); ++i) {
            wb[i] = f32_to_bf16(w[i]);
            w[i] = bf16_to_f32(wb[i]);
        }
        if (!dx || !dw || !dn || !gpu->upload(dx, x.data(), x.size(), err) ||
            !gpu->weight(dw, dws, wb.data(), wb.size(), err) ||
            !host.rmsnorm(expected.data(), x.data(), w.data(), rows, dim, err) ||
            !gpu->rmsnorm(dn, dx, dw, rows, dim, err)) return false;
        ok = compare("rmsnorm rows=" + std::to_string(rows), download(dn, expected.size()), expected) && ok;

        const int in = 17, out = 11;
        auto lin_x = random(rows * in), lin_w = random(out * in);
        std::vector<float> lin_dst(rows * out), lin_expected(rows * out);
        for (float& value : lin_dst) value = dist(rng);
        lin_expected = lin_dst;
        float* dlws = gpu->alloc(lin_w.size(), err);
        float* dlx = gpu->alloc(lin_x.size(), err), *dlw = gpu->alloc(lin_w.size(), err), *dld = gpu->alloc(lin_dst.size(), err);
        std::vector<uint16_t> lw(lin_w.size());
        for (size_t i = 0; i < lw.size(); ++i) {
            lw[i] = f32_to_bf16(lin_w[i]);
            lin_w[i] = bf16_to_f32(lw[i]);
        }
        if (!dlx || !dlw || !dld || !gpu->upload(dlx, lin_x.data(), lin_x.size(), err) ||
            !gpu->weight(dlw, dlws, lw.data(), lw.size(), err) || !gpu->upload(dld, lin_dst.data(), lin_dst.size(), err) ||
            !host.linear(lin_expected.data(), lin_x.data(), lin_w.data(), rows, in, out, true, err) ||
            !gpu->linear(dld, dlx, dlw, rows, in, out, true, err)) return false;
        ok = compare("linear rows=" + std::to_string(rows), download(dld, lin_expected.size()), lin_expected) && ok;

        auto rx = random(rows * heads * hd), rc = random(rows * half), rs = random(rows * half);
        auto rexpected = rx;
        float* drx = gpu->alloc(rx.size(), err), *drc = gpu->alloc(rc.size(), err), *drs = gpu->alloc(rs.size(), err);
        if (!drx || !drc || !drs || !gpu->upload(drx, rx.data(), rx.size(), err) ||
            !gpu->upload(drc, rc.data(), rc.size(), err) || !gpu->upload(drs, rs.data(), rs.size(), err) ||
            !host.rotate(rexpected.data(), rc.data(), rs.data(), rows, heads, hd, err) ||
            !gpu->rotate(drx, drc, drs, rows, heads, hd, err)) return false;
        ok = compare("rotate rows=" + std::to_string(rows), download(drx, rexpected.size()), rexpected) && ok;
    }

    const int N = 300;
    auto q = random(N * heads * hd), k = random(N * heads * hd), v = random(N * heads * hd);
    auto ao = random(N * heads * hd), aexpected = ao;
    const int attention_block = 7;
    std::vector<float> ascores(attention_block * N), aexpected_scores(attention_block * N);
    float *dq = gpu->alloc(q.size(), err), *dk = gpu->alloc(k.size(), err), *dv = gpu->alloc(v.size(), err);
    float *dao = gpu->alloc(ao.size(), err), *dscores = gpu->alloc(ascores.size(), err);
    if (!dq || !dk || !dv || !dao || !dscores || !gpu->upload(dq, q.data(), q.size(), err) ||
        !gpu->upload(dk, k.data(), k.size(), err) || !gpu->upload(dv, v.data(), v.size(), err) ||
        !gpu->upload(dao, ao.data(), ao.size(), err)) return false;
    auto run_attention = [&](int row0, int nr) {
        return host.attention(aexpected.data(), q.data(), k.data(), v.data(), row0, nr, N, heads, hd,
                              aexpected_scores.data(), err) &&
               gpu->attention(dao, dq, dk, dv, row0, nr, N, heads, hd, dscores, err);
    };
    if (!run_attention(0, 1)) return false;
    for (int row0 = 1; row0 < N; row0 += attention_block) {
        if (!run_attention(row0, std::min(attention_block, N - row0))) return false;
    }
    ok = compare("attention", download(dao, aexpected.size()), aexpected) && ok;

    auto gate = random(n), up = random(n), gelu = random(n), silu_expected = gate, gelu_expected = gelu;
    float* dgate = gpu->alloc(n, err), *dup = gpu->alloc(n, err), *dgelu = gpu->alloc(n, err);
    if (!dgate || !dup || !dgelu || !gpu->upload(dgate, gate.data(), n, err) ||
        !gpu->upload(dup, up.data(), n, err) || !gpu->upload(dgelu, gelu.data(), n, err) ||
        !host.silu_mul(silu_expected.data(), up.data(), n, err) || !gpu->silu_mul(dgate, dup, n, err) ||
        !host.gelu_tanh(gelu_expected.data(), n, err) || !gpu->gelu_tanh(dgelu, n, err)) return false;
    ok = compare("silu", download(dgate, n), silu_expected) && ok;
    ok = compare("gelu", download(dgelu, n), gelu_expected) && ok;

    if (const char* golden = std::getenv("STRATA_TEST_VISION_GOLDEN"); golden && golden[0]) {
        NcVisionConfig vision_cfg;
        if (!nc_read_vision_config(golden, vision_cfg, err)) return false;
        NcVisionEncoder enc;
        if (!enc.open(golden, err)) {
            std::printf("[FAIL] vision golden open: %s\n", err.c_str());
            return false;
        }
        std::ifstream cases(std::string(golden) + "/cases.txt");
        std::string name;
        int rows_g, cols_g, dim_g;
        while (cases >> name >> rows_g >> cols_g >> dim_g) {
            std::ifstream image(std::string(golden) + "/" + name + ".png", std::ios::binary);
            std::vector<uint8_t> file((std::istreambuf_iterator<char>(image)), std::istreambuf_iterator<char>());
            std::vector<uint8_t> rgb;
            int w = 0, h = 0;
            if (!nc_decode_image(file.data(), file.size(), rgb, w, h, err)) {
                std::printf("[FAIL] vision golden decode %s: %s\n", name.c_str(), err.c_str());
                return false;
            }
            const NcGrid grid = nc_image_grid(w, h, vision_cfg);
            if (grid.rows != rows_g || grid.cols != cols_g || vision_cfg.out_dim != dim_g) {
                std::printf("[FAIL] vision golden grid %s\n", name.c_str());
                return false;
            }
            std::string chw_err;
            const auto chw = nc_image_to_chw(rgb, w, h, grid, vision_cfg, &chw_err);
            if (chw.empty()) {
                std::printf("[FAIL] vision golden preprocessing %s: %s\n", name.c_str(), chw_err.c_str());
                return false;
            }
            auto golden_ops = nc_make_gpu_vision_ops(0, err);
            std::vector<uint16_t> encoded;
            std::vector<float> fp32;
            if (!golden_ops || !enc.encode(chw, grid, *golden_ops, encoded, err, &fp32)) {
                std::printf("[FAIL] vision golden encode %s: %s\n", name.c_str(), err.c_str());
                return false;
            }
            std::ifstream expected_file(std::string(golden) + "/" + name + ".emb.f32", std::ios::binary);
            std::vector<uint8_t> raw((std::istreambuf_iterator<char>(expected_file)), std::istreambuf_iterator<char>());
            std::vector<float> expected(raw.size() / sizeof(float));
            if (!raw.empty()) std::memcpy(expected.data(), raw.data(), raw.size());
            ok = compare("golden encode " + name, fp32, expected, 3e-5) && ok;   // a whole encode, as in nc_vision_test
        }
    }
    std::printf("[%s] vision GPU operations vs host\n", ok ? "PASS/CHECK" : "FAIL");
    return ok;
}

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false, 0);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true, 1);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false, 0);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true, 1);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

// HIP: the tiled scorer (NC_IDX_KERNEL=scalar for prompt chunks) and on RDNA4 the window scorer (impl -1, T = 2..15: decode) must give
// the same bits as k_dsa_indexer_scores_vec for every (query, key) a query may see, leave the others alone, and so give the same top-k
// sets.  Shapes cover partial query tiles (37, 100, and windows of 2..15), contexts that are not a multiple of the key block and chunks or
// windows after a long prefix.  Values of very different size and head weights of both signs: the order of the sums shows in the bits.
static bool test_dsa_indexer_tiled_bitwise() {
#if !defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] DSA Indexer tiled scorer: HIP only (CUDA uses the tensor-core scorer)\n");
    return true;
#else
    struct Shape { int T, pos_start; };
    // decode windows (T = 2..15, E1) and prompt sub-tiles; both sides of the 2048 dense limit
    const Shape shapes[] = {{16, 0}, {37, 3000}, {256, 32512}, {100, 70001}, {2, 2046}, {3, 9000}, {4, 131000},
                            {7, 70001}, {15, 299000}, {2, 131077}, {3, 575001}, {4, 575004}, {5, 40}, {13, 2040}};
    const int H = 4, D = 128, K = 2048;
    bool pass = true;
    for (const Shape& sh : shapes) {
        const int T = sh.T, pos_start = sh.pos_start, kv_len = pos_start + T;
        std::mt19937 rng(4242 + T);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
        for (auto& v : hq) v = f32_to_bf16(std::ldexp(dist(rng), (int)(rng() % 9) - 4));
        for (auto& v : hw) v = f32_to_bf16(dist(rng) + 0.3f);
        for (auto& v : hk) v = f32_to_bf16(std::ldexp(dist(rng), (int)(rng() % 9) - 4));

        __nv_bfloat16 *dq, *dw, *dk;
        float *d_ref, *d_til;
        int32_t *d_top_ref, *d_top_til;
        void* d_cand;                      // the ordered top-k: exact ties go to the lower key, so equal scores give equal sets
        cudaMalloc(&d_cand, T * nc_dsa_topk_cand_bytes());
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&d_ref, (size_t)T * kv_len * sizeof(float));
        cudaMalloc(&d_til, (size_t)T * kv_len * sizeof(float));
        cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
        cudaMalloc(&d_top_til, (size_t)T * K * sizeof(int32_t));
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        for (const int impl : {0, -1}) {
            if (impl < 0 && (T >= 16 || !nc_grouped_mxfp4_tc_supported(0))) continue;
            // different fill bytes: a score the tiled kernel fails to write cannot match by accident
            cudaMemset(d_ref, 0x11, (size_t)T * kv_len * sizeof(float));
            cudaMemset(d_til, 0x7f, (size_t)T * kv_len * sizeof(float));

            nc_dsa_indexer_topk(dq, dw, dk, d_ref, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false, 0, d_cand);
            nc_dsa_indexer_topk(dq, dw, dk, d_til, d_top_til, pos_start, T, H, D, K, nullptr, nullptr, true, impl, d_cand);
            cudaDeviceSynchronize();

            std::vector<float> sref((size_t)T * kv_len), stil((size_t)T * kv_len);
            cudaMemcpy(sref.data(), d_ref, sref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(stil.data(), d_til, stil.size() * 4, cudaMemcpyDeviceToHost);
            std::vector<int32_t> tref((size_t)T * K), ttil((size_t)T * K);
            cudaMemcpy(tref.data(), d_top_ref, tref.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(ttil.data(), d_top_til, ttil.size() * 4, cudaMemcpyDeviceToHost);

            long long bad_scores = 0, bad_topk = 0, stray = 0;
            for (int t = 0; t < T; ++t) {
                const int n_valid = pos_start + t + 1;
                if (std::memcmp(&sref[(size_t)t * kv_len], &stil[(size_t)t * kv_len], (size_t)n_valid * 4) != 0) {
                    for (int j = 0; j < n_valid; ++j)
                        if (std::memcmp(&sref[(size_t)t * kv_len + j], &stil[(size_t)t * kv_len + j], 4) != 0) ++bad_scores;
                }
                for (int j = n_valid; j < kv_len; ++j) {
                    uint32_t u;
                    std::memcpy(&u, &stil[(size_t)t * kv_len + j], 4);
                    stray += u != 0x7f7f7f7fu;
                }
                const int kk = std::min(K, n_valid);
                std::set<int32_t> a(tref.begin() + (size_t)t * K, tref.begin() + (size_t)t * K + kk);
                std::set<int32_t> b(ttil.begin() + (size_t)t * K, ttil.begin() + (size_t)t * K + kk);
                if (a != b) ++bad_topk;
            }
            const bool ok = bad_scores == 0 && bad_topk == 0 && stray == 0;
            std::printf("[%s] DSA Indexer %s scorer (T=%d, pos_start=%d): %lld scores differ, %lld top-k sets differ, %lld stray stores\n",
                        ok ? "PASS" : "FAIL", impl == 0 ? "tiled" : "window", T, pos_start, bad_scores, bad_topk, stray);
            pass &= ok;
        }
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_ref); cudaFree(d_til); cudaFree(d_top_ref); cudaFree(d_top_til); cudaFree(d_cand);
    }
    return pass;
#endif
}

// HIP gfx12: the WMMA prompt scorer against an FP64 scorer of the same inputs (bf16 q, k; the head weight as the kernels
// compute it, bf16 -> fp32 times w_scale), next to the scalar tiled scorer.  Per case:
//   - every score a query may see (j <= pos_start + t) is finite and every one it may not see is left untouched;
//   - error vs FP64: mean |e| of WMMA <= 1.25 x the scalar's and max |e| <= 2 x the scalar's (same math, other fp32
//     summation order: the same size of error, not a smaller one, is the bar);
//   - top-k: every key in one scorer's set and not the other's is a near-tie: its FP64 score is within the row's error
//     bound (max |e| of both scorers on that row) of the k-th FP64 score.  The number of such keys is printed.
// Inputs (head weights of either sign): uniform; wide magnitudes (rows scaled by 2^-8..2^8); real-shaped keys (a shared
// direction plus noise, so the
// dots are a large common part plus small differences); exact ties (keys repeated).  Shapes: partial query tiles,
// contexts not a multiple of the key block, rows on both sides of the 2048 dense limit, chunks after a long prefix.
static bool test_dsa_indexer_wmma_vs_fp64() {
#if !defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] DSA Indexer WMMA vs FP64: HIP gfx12 only\n");
    return true;
#else
    if (!nc_grouped_mxfp4_tc_supported(0)) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA vs FP64: skipped (not gfx12)\n");
        return true;
    }
    struct Shape { int T, pos_start; };
    const Shape shapes[] = {{16, 0}, {37, 3000}, {32, 2030}, {64, 70001}, {100, 8000}, {33, 131041}};
    const char* dists[] = {"uniform", "wide", "real-shaped", "ties"};
    const int H = 4, D = 128, K = 2048;
    const float w_scale = 1.0f / sqrtf((float)(D * H));
    bool pass = true;
    for (int di = 0; di < 4; ++di)
    for (const Shape& sh : shapes) {
        const int T = sh.T, pos_start = sh.pos_start, kv_len = pos_start + T;
        std::mt19937 rng(9100 + 31 * di + T);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::uniform_real_distribution<float> expo(-8.0f, 8.0f);
        std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
        std::vector<float> common(D);
        for (auto& v : common) v = 2.0f * dist(rng);
        for (int r = 0; r < T * H; ++r) {
            const float sc = (di == 1) ? std::exp2(expo(rng)) : 1.0f;
            for (int d = 0; d < D; ++d) hq[(size_t)r * D + d] = f32_to_bf16(sc * dist(rng));
        }
        for (auto& v : hw) v = f32_to_bf16(dist(rng));   // head weights of either sign, as the projection gives
        for (int j = 0; j < kv_len; ++j) {
            const float sc = (di == 1) ? std::exp2(expo(rng)) : 1.0f;
            for (int d = 0; d < D; ++d) {
                float x = sc * dist(rng);
                if (di == 2) x = common[(size_t)d] + 0.05f * x;
                hk[(size_t)j * D + d] = f32_to_bf16(x);
            }
            if (di == 3 && j >= 97 && (j % 3) == 0)
                std::memcpy(&hk[(size_t)j * D], &hk[(size_t)(j % 97) * D], (size_t)D * 2);
        }

        __nv_bfloat16 *dq, *dw, *dk;
        float *d_s, *d_w;
        int32_t *d_ts, *d_tw;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&d_s, (size_t)T * kv_len * sizeof(float));
        cudaMalloc(&d_w, (size_t)T * kv_len * sizeof(float));
        cudaMalloc(&d_ts, (size_t)T * K * sizeof(int32_t));
        cudaMalloc(&d_tw, (size_t)T * K * sizeof(int32_t));
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemset(d_s, 0x11, (size_t)T * kv_len * sizeof(float));
        cudaMemset(d_w, 0x7f, (size_t)T * kv_len * sizeof(float));   // 0x7f7f7f7f: a score never written stays this
        nc_dsa_indexer_topk(dq, dw, dk, d_s, d_ts, pos_start, T, H, D, K, nullptr, nullptr, true, 0);
        nc_dsa_indexer_topk(dq, dw, dk, d_w, d_tw, pos_start, T, H, D, K, nullptr, nullptr, true, 1);
        cudaDeviceSynchronize();
        std::vector<float> ss((size_t)T * kv_len), sw((size_t)T * kv_len);
        std::vector<int32_t> ts((size_t)T * K), tw((size_t)T * K);
        cudaMemcpy(ss.data(), d_s, ss.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(sw.data(), d_w, sw.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ts.data(), d_ts, ts.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(tw.data(), d_tw, tw.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_s); cudaFree(d_w); cudaFree(d_ts); cudaFree(d_tw);

        std::vector<float> qf(hq.size()), kf(hk.size());
        for (size_t i = 0; i < hq.size(); ++i) qf[i] = bf16_to_f32(hq[i]);
        for (size_t i = 0; i < hk.size(); ++i) kf[i] = bf16_to_f32(hk[i]);
        double sum_es = 0, sum_ew = 0, max_es = 0, max_ew = 0;
        long long n_sc = 0, bad_store = 0, nonfinite = 0, diff_keys = 0, bad_keys = 0;
        std::vector<double> s64(kv_len);
        for (int t = 0; t < T; ++t) {
            const int n_valid = pos_start + t + 1;
            float wt[4];
            for (int h = 0; h < H; ++h) wt[h] = bf16_to_f32(hw[(size_t)t * H + h]) * w_scale;
            double row_es = 0, row_ew = 0;
            for (int j = 0; j < n_valid; ++j) {
                double tot = 0;
                for (int h = 0; h < H; ++h) {
                    const float* qv = &qf[((size_t)t * H + h) * D];
                    const float* kv = &kf[(size_t)j * D];
                    double dot = 0;
                    for (int d = 0; d < D; ++d) dot += (double)qv[d] * (double)kv[d];
                    tot += (double)wt[h] * std::max(0.0, dot);
                }
                s64[(size_t)j] = tot;
                const float a = ss[(size_t)t * kv_len + j], b = sw[(size_t)t * kv_len + j];
                if (!std::isfinite(a) || !std::isfinite(b)) { ++nonfinite; continue; }
                const double es = std::abs((double)a - tot), ew = std::abs((double)b - tot);
                sum_es += es; sum_ew += ew; ++n_sc;
                row_es = std::max(row_es, es); row_ew = std::max(row_ew, ew);
            }
            for (int j = n_valid; j < kv_len; ++j) {
                uint32_t u;
                std::memcpy(&u, &sw[(size_t)t * kv_len + j], 4);
                if (u != 0x7f7f7f7fu) ++bad_store;
            }
            max_es = std::max(max_es, row_es); max_ew = std::max(max_ew, row_ew);
            if (n_valid <= K) continue;
            std::vector<double> srt(s64.begin(), s64.begin() + n_valid);
            std::nth_element(srt.begin(), srt.begin() + (K - 1), srt.end(), std::greater<double>());
            const double kth = srt[(size_t)K - 1];
            const double tol = row_es + row_ew;
            std::set<int32_t> a(ts.begin() + (size_t)t * K, ts.begin() + (size_t)(t + 1) * K);
            std::set<int32_t> b(tw.begin() + (size_t)t * K, tw.begin() + (size_t)(t + 1) * K);
            for (int32_t j : a) if (!b.count(j)) { ++diff_keys; if (j < 0 || std::abs(s64[(size_t)j] - kth) > tol) ++bad_keys; }
            for (int32_t j : b) if (!a.count(j)) { ++diff_keys; if (j < 0 || std::abs(s64[(size_t)j] - kth) > tol) ++bad_keys; }
        }
        const double mean_es = sum_es / std::max(1LL, n_sc), mean_ew = sum_ew / std::max(1LL, n_sc);
        const bool ok = bad_store == 0 && nonfinite == 0 && bad_keys == 0 &&
                        mean_ew <= 1.25 * mean_es + 1e-30 && max_ew <= 2.0 * max_es + 1e-30;
        std::printf("[%s] DSA Indexer WMMA vs FP64 (%s, T=%d, pos_start=%d): |err| mean %.3e (scalar %.3e) max %.3e "
                    "(scalar %.3e); top-k keys differing %lld (not near-ties %lld); stores past the diagonal %lld, "
                    "non-finite %lld\n", ok ? "PASS" : "FAIL", dists[di], T, pos_start, mean_ew, mean_es, max_ew, max_es,
                    diff_keys, bad_keys, bad_store, nonfinite);
        pass &= ok;
    }
    return pass;
#endif
}

// --dense-fp8: BF16 weights that are exactly e4m3 x 2^k per block of 32 packed as FP8_B32 (nc_pack_fp8_b32_exact).
//   1. the device dequant of the packed bytes gives back the input BF16 byte for byte (blocks with scale 0 included);
//   2. a block with a non-power-of-two scale, or a weight that is not exactly e4m3 x scale, is refused;
//   3. prefill (M = 64): nc_linear with the FP8 weight gives byte-identical outputs to the BF16 weight (same GEMM on the
//      same dequantized values);
//   4. decode (M = 1, 2, 4): the FP8 GEMV vs the BF16 GEMV, both against FP64 on the same weights: mean |err| <= 1.25x and
//      max |err| <= 2x the BF16 path's (same weights, another fp32 summation order).
static bool test_dense_mxfp8_exact() {
    const int N = 1536, K = 3072, KB = K / 32;
    std::mt19937 rng(2468);
    auto e4m3_val = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        float v;
        if (e == 0u) v = (float)m / 512.0f;
        else { uint32_t bits = ((e + 120u) << 23) | (m << 20); std::memcpy(&v, &bits, 4); }
        return (b & 0x80u) ? -v : v;
    };
    std::vector<float> scales((size_t)N * KB);
    std::vector<uint16_t> w((size_t)N * K);
    for (size_t bi = 0; bi < scales.size(); ++bi) {
        const bool zero_blk = (bi % 997) == 5;
        const int ex = 127 - 14 + (int)(rng() % 12);   // 2^-14 .. 2^-3, like the checkpoint's scales
        uint32_t sb = (uint32_t)ex << 23;
        float s;
        std::memcpy(&s, &sb, 4);
        scales[bi] = zero_blk ? 0.0f : s;
        for (int j = 0; j < 32; ++j) {
            uint8_t code = (uint8_t)(rng() & 0xFF);
            if ((code & 0x7F) == 0x7F) code &= 0xFE;   // no NaN
            const float v = zero_blk ? 0.0f : e4m3_val(code) * s;
            uint32_t vb;
            std::memcpy(&vb, &v, 4);
            w[bi * 32 + (size_t)j] = (uint16_t)(vb >> 16);   // exact: e4m3 x 2^k has <= 4 significant bits
        }
    }
    std::vector<uint8_t> q((size_t)N * K), e8((size_t)N * KB);
    bool pass = nc_pack_fp8_b32_exact(w.data(), scales.data(), N, K, q.data(), e8.data());
    if (!pass) std::printf("[FAIL] dense MXFP8: an exact tensor was refused\n");

    // 2. refusals
    {
        std::vector<float> s2 = scales;
        s2[7] = 0.3f;
        std::vector<uint8_t> q2(q.size()), e2(e8.size());
        const bool r1 = nc_pack_fp8_b32_exact(w.data(), s2.data(), N, K, q2.data(), e2.data());
        std::vector<uint16_t> w2 = w;
        size_t idx = 0;
        while (scales[idx / 32] == 0.0f || (w2[idx] & 0x7FFFu) == 0) ++idx;
        w2[idx] ^= 0x0001u;   // one ulp off: not e4m3 x scale any more (e4m3 values use 4 of bf16's 8 mantissa bits)
        const bool r2 = nc_pack_fp8_b32_exact(w2.data(), scales.data(), N, K, q2.data(), e2.data());
        if (r1 || r2) { std::printf("[FAIL] dense MXFP8: refusal (bad scale %d, inexact weight %d)\n", (int)r1, (int)r2); pass = false; }
    }

    __nv_bfloat16 *d_w, *d_back, *d_a, *d_c1, *d_c2, *d_scr;
    uint8_t *d_q, *d_e;
    float *d_f1, *d_f2;
    const int MP = 64;
    cudaMalloc(&d_w, w.size() * 2); cudaMalloc(&d_back, w.size() * 2); cudaMalloc(&d_scr, w.size() * 2);
    cudaMalloc(&d_q, q.size()); cudaMalloc(&d_e, e8.size());
    cudaMalloc(&d_a, (size_t)MP * K * 2); cudaMalloc(&d_c1, (size_t)MP * N * 2); cudaMalloc(&d_c2, (size_t)MP * N * 2);
    cudaMalloc(&d_f1, (size_t)4 * N * 4); cudaMalloc(&d_f2, (size_t)4 * N * 4);
    cudaMemcpy(d_w, w.data(), w.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, q.data(), q.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_e, e8.data(), e8.size(), cudaMemcpyHostToDevice);
    NcLinearWeight Wb{}; Wb.qtype = NcQuantType::BF16; Wb.bf16 = d_w; Wb.N = N; Wb.K = K;
    NcLinearWeight Wf{}; Wf.qtype = NcQuantType::FP8_B32; Wf.fp8 = d_q; Wf.e8m0 = d_e; Wf.N = N; Wf.K = K; Wf.is_fp8 = true;

    // 1. dequant round trip
    nc_cache_linear_bf16(Wf, d_back, nullptr);
    cudaDeviceSynchronize();
    std::vector<uint16_t> back(w.size());
    cudaMemcpy(back.data(), d_back, back.size() * 2, cudaMemcpyDeviceToHost);
    long long diff = 0;
    for (size_t i = 0; i < w.size(); ++i) diff += (back[i] != w[i]);
    if (diff) { std::printf("[FAIL] dense MXFP8: %lld dequantized weights differ from the BF16 input\n", diff); pass = false; }

    // activations
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> a((size_t)MP * K);
    for (auto& x : a) x = f32_to_bf16(nd(rng));
    cudaMemcpy(d_a, a.data(), a.size() * 2, cudaMemcpyHostToDevice);
    cublasHandle_t handle; cublasCreate(&handle);

    // 3. prefill path: byte-identical
    nc_linear(handle, d_a, Wb, d_c1, MP, nullptr, nullptr);
    nc_linear(handle, d_a, Wf, d_c2, MP, d_scr, nullptr, nullptr, nullptr, w.size());
    cudaDeviceSynchronize();
    std::vector<uint16_t> c1((size_t)MP * N), c2((size_t)MP * N);
    cudaMemcpy(c1.data(), d_c1, c1.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(c2.data(), d_c2, c2.size() * 2, cudaMemcpyDeviceToHost);
    long long pdiff = 0;
    for (size_t i = 0; i < c1.size(); ++i) pdiff += (c1[i] != c2[i]);
    if (pdiff) { std::printf("[FAIL] dense MXFP8 prefill (M=%d): %lld outputs differ from the BF16 weight's\n", MP, pdiff); pass = false; }

    // 4. decode GEMV vs FP64
    for (int M : {1, 2, 4}) {
        nc_linear_f32(handle, d_a, Wb, d_f1, M, nullptr, nullptr);
        nc_linear_f32(handle, d_a, Wf, d_f2, M, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> f1((size_t)M * N), f2((size_t)M * N);
        cudaMemcpy(f1.data(), d_f1, f1.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(f2.data(), d_f2, f2.size() * 4, cudaMemcpyDeviceToHost);
        double se_b = 0, se_f = 0, mx_b = 0, mx_f = 0;
        for (int m = 0; m < M; ++m)
            for (int n = 0; n < N; ++n) {
                double ref = 0;
                for (int k = 0; k < K; ++k) ref += (double)bf16_to_f32(a[(size_t)m * K + k]) * (double)bf16_to_f32(w[(size_t)n * K + k]);
                const double eb = std::abs(f1[(size_t)m * N + n] - ref), ef = std::abs(f2[(size_t)m * N + n] - ref);
                se_b += eb; se_f += ef; mx_b = std::max(mx_b, eb); mx_f = std::max(mx_f, ef);
            }
        const bool ok = se_f <= 1.25 * se_b + 1e-30 && mx_f <= 2.0 * mx_b + 1e-30;
        std::printf("[%s] dense MXFP8 decode GEMV M=%d (N=%d, K=%d): |err| vs FP64 mean %.3e (BF16 path %.3e) max %.3e (%.3e)\n",
                    ok ? "PASS" : "FAIL", M, N, K, se_f / (M * N), se_b / (M * N), mx_f, mx_b);
        pass &= ok;
    }
    // 5. one token's dense output is the same bits at M = 1 (plain decode) and as row 0 of a window (M = 2..6)
    {
        long long mism_f = 0, mism_b = 0;
        for (int M : {2, 4, 6}) {
            nc_linear_f32(handle, d_a, Wf, d_f1, 1, nullptr, nullptr);
            nc_linear_f32(handle, d_a, Wf, d_f2, M, nullptr, nullptr);
            cudaDeviceSynchronize();
            std::vector<float> r1(N), rM(N);
            cudaMemcpy(r1.data(), d_f1, N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(rM.data(), d_f2, N * 4, cudaMemcpyDeviceToHost);
            mism_f += (long long)(std::memcmp(r1.data(), rM.data(), N * 4) != 0);
            nc_linear_f32(handle, d_a, Wb, d_f1, 1, nullptr, nullptr);
            nc_linear_f32(handle, d_a, Wb, d_f2, M, nullptr, nullptr);
            cudaDeviceSynchronize();
            cudaMemcpy(r1.data(), d_f1, N * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(rM.data(), d_f2, N * 4, cudaMemcpyDeviceToHost);
            mism_b += (long long)(std::memcmp(r1.data(), rM.data(), N * 4) != 0);
        }
        const bool ok = mism_f == 0;
        std::printf("[%s] dense MXFP8 GEMV M=1 vs row 0 of M=2/4/6: FP8 %lld of 3 differ (BF16 GEMVs: %lld of 3)\n",
                    ok ? "PASS" : "FAIL", mism_f, mism_b);
        pass &= ok;
    }

    // 6. the vectorized dequant vs a host reference for every E4M3 code at several UE8M0 exponents (device flushes
    //    denormals: a subnormal product is 0 there)
    {
        const int exps[] = {1, 60, 120, 127, 134, 200, 254};
        const int NE = (int)(sizeof(exps) / sizeof(exps[0])), KC = 256;
        std::vector<uint8_t> qa((size_t)NE * KC), ea((size_t)NE * (KC / 32));
        for (int r = 0; r < NE; ++r) {
            for (int c = 0; c < KC; ++c) qa[(size_t)r * KC + c] = (uint8_t)c;
            for (int b = 0; b < KC / 32; ++b) ea[(size_t)r * (KC / 32) + b] = (uint8_t)exps[r];
        }
        uint8_t *dq2, *de2;
        __nv_bfloat16* dd2;
        cudaMalloc(&dq2, qa.size()); cudaMalloc(&de2, ea.size()); cudaMalloc(&dd2, qa.size() * 2);
        cudaMemcpy(dq2, qa.data(), qa.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(de2, ea.data(), ea.size(), cudaMemcpyHostToDevice);
        NcLinearWeight W2{}; W2.qtype = NcQuantType::FP8_B32; W2.fp8 = dq2; W2.e8m0 = de2; W2.N = NE; W2.K = KC; W2.is_fp8 = true;
        nc_cache_linear_bf16(W2, dd2, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> got(qa.size());
        cudaMemcpy(got.data(), dd2, got.size() * 2, cudaMemcpyDeviceToHost);
        cudaFree(dq2); cudaFree(de2); cudaFree(dd2);
        long long bad = 0;
        for (int r = 0; r < NE; ++r)
            for (int c = 0; c < KC; ++c) {
                const uint32_t sb = (uint32_t)exps[r] << 23;
                float sc;
                std::memcpy(&sc, &sb, 4);
                float v = e4m3_val((uint8_t)c) * sc;
                uint32_t vb;
                std::memcpy(&vb, &v, 4);
                if ((vb & 0x7F800000u) == 0) vb &= 0x80000000u;   // flush a subnormal to +-0
                const uint16_t want = f32_to_bf16([&] { float f; std::memcpy(&f, &vb, 4); return f; }());
                bad += (got[(size_t)r * KC + c] != want);
            }
        if (bad) { std::printf("[FAIL] dense MXFP8 x16 dequant: %lld of %d values differ from the host reference\n", bad, NE * KC); pass = false; }
    }

    // 7. more refusals: 480 x s (code 0x7F is NaN in E4M3FN), 512 x s (past 448), a non-zero weight in a zero-scale block,
    //    NaN, and a product that is an fp32 subnormal
    {
        auto one_block = [&](float s, float wv, int at) -> bool {
            std::vector<uint16_t> wb(32, 0);
            const float v = wv;
            uint32_t vb;
            std::memcpy(&vb, &v, 4);
            wb[(size_t)at] = (uint16_t)(vb >> 16);
            std::vector<uint8_t> qq(32), ee(1);
            return nc_pack_fp8_b32_exact(wb.data(), &s, 1, 32, qq.data(), ee.data());
        };
        const float s = 1.0f / 1024.0f;
        const bool r480 = one_block(s, 480.0f * s, 3), r512 = one_block(s, 512.0f * s, 4), rzero = one_block(0.0f, 1.0f, 5);
        const bool rnan = one_block(s, std::numeric_limits<float>::quiet_NaN(), 6);
        const bool rsub = one_block(std::ldexp(1.0f, -125), std::ldexp(1.0f, -128), 7);
        const bool ok448 = one_block(s, 448.0f * s, 8);
        if (r480 || r512 || rzero || rnan || rsub || !ok448) {
            std::printf("[FAIL] dense MXFP8 refusals: 480 %d, 512 %d, zero-scale %d, NaN %d, subnormal %d (must be 0); 448 %d "
                        "(must be 1)\n", (int)r480, (int)r512, (int)rzero, (int)rnan, (int)rsub, (int)ok448);
            pass = false;
        }
    }

    cublasDestroy(handle);
    cudaFree(d_w); cudaFree(d_back); cudaFree(d_scr); cudaFree(d_q); cudaFree(d_e);
    cudaFree(d_a); cudaFree(d_c1); cudaFree(d_c2); cudaFree(d_f1); cudaFree(d_f2);
    std::printf("[%s] dense MXFP8 exact packing (N=%d, K=%d): dequant round trip %lld diffs, prefill outputs %lld diffs\n",
                pass ? "PASS" : "FAIL", N, K, diff, pdiff);
    return pass;
}

// The per-row radix top-k with 256 and with 1024 threads per block: each row keeps exactly min(K, kv_len) distinct keys of
// its own range, every kept key scores >= the row's K-th best, and the two block sizes keep the same keys except exact ties
// at that K-th score (the order the atomics give decides those, for either size).  Scores with many repeated values.
static bool test_dsa_radix_topk_block_size() {
    const int K = 2048;
    struct Shape { int T, pos_start; };
    const Shape shapes[] = {{8, 100}, {32, 2040}, {32, 20000}, {17, 299000}};
    bool pass = true;
    for (const Shape& sh : shapes) {
        const int T = sh.T, pos_start = sh.pos_start, kv = pos_start + T;
        std::mt19937 rng(515 + T + pos_start);
        std::uniform_int_distribution<int> lvl(0, 3000);
        std::vector<float> hs((size_t)T * kv);
        for (auto& v : hs) v = 0.001f * (float)lvl(rng) - 1.0f;   // 3001 distinct values: plenty of exact ties
        float* d_s;
        int32_t *d_a, *d_b;
        cudaMalloc(&d_s, hs.size() * 4); cudaMalloc(&d_a, (size_t)T * K * 4); cudaMalloc(&d_b, (size_t)T * K * 4);
        cudaMemcpy(d_s, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice);
        nc_dsa_radix_topk_rows(d_s, kv, d_a, pos_start, T, K, 256, nullptr);
        nc_dsa_radix_topk_rows(d_s, kv, d_b, pos_start, T, K, 1024, nullptr);
        cudaDeviceSynchronize();
        std::vector<int32_t> ha((size_t)T * K), hb((size_t)T * K);
        cudaMemcpy(ha.data(), d_a, ha.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(hb.data(), d_b, hb.size() * 4, cudaMemcpyDeviceToHost);
        cudaFree(d_s); cudaFree(d_a); cudaFree(d_b);
        long long bad = 0, tie_diff = 0;
        for (int t = 0; t < T; ++t) {
            const int n = pos_start + t + 1, keep = std::min(K, n);
            const float* row = &hs[(size_t)t * kv];
            std::vector<float> srt(row, row + n);
            std::nth_element(srt.begin(), srt.begin() + (keep - 1), srt.end(), std::greater<float>());
            const float kth = srt[(size_t)keep - 1];
            std::set<int32_t> sa, sb;
            for (int pass_i = 0; pass_i < 2; ++pass_i) {
                const std::vector<int32_t>& h = pass_i ? hb : ha;
                std::set<int32_t>& st = pass_i ? sb : sa;
                for (int i = 0; i < K; ++i) {
                    const int32_t j = h[(size_t)t * K + i];
                    if (i >= keep) { if (j != -1) ++bad; continue; }   // a row of fewer than K keys: the rest is -1
                    if (j < 0 || j >= n || st.count(j) || row[j] < kth) ++bad;
                    st.insert(j);
                }
            }
            for (int32_t j : sa) if (!sb.count(j)) { if (row[j] == kth) ++tie_diff; else ++bad; }
            for (int32_t j : sb) if (!sa.count(j)) { if (row[j] == kth) ++tie_diff; else ++bad; }
        }
        const bool ok = bad == 0;
        std::printf("[%s] DSA radix top-k 256 vs 1024 threads (T=%d, pos_start=%d): bad %lld, keys differing at exact "
                    "threshold ties %lld\n", ok ? "PASS" : "FAIL", T, pos_start, bad, tie_diff);
        pass &= ok;
    }
    return pass;
}

// The ordered top-k (nc_dsa_radix_topk_rows with a candidate scratch) against a host sort: the topk largest scores, ties by the lower
// key, ascending keys - on spread scores, heavy ties, mostly-zero rows, a list overflow, short rows, and kept keys on both sides of the
// 425,984 keys its map holds at a time; plus its time against the old kernel.
static bool test_dsa_topk_ordered() {
    if (nc_dsa_topk_cand_bytes() == 0) { std::printf("[SKIP] ordered DSA top-k: HIP only\n"); return true; }
    const int topk = 2048, T = 32, edge = 425984;
    void* d_cand = nullptr;
    cudaMalloc(&d_cand, T * nc_dsa_topk_cand_bytes());
    std::mt19937 rng(97);
    bool ok = true;
    int cases = 0;
    for (const int kv : {1500, 2048 + 7, 5000, 40000, 131072, edge - 1, edge, edge + 1, edge + 20000, 2 * edge + 3000, 1048576}) {
        for (int kind = 0; kind < 6; ++kind) {
            if (kind == 5 && kv < edge + 20000) continue;
            const int pos = kv - T, stride = kv;
            std::vector<float> h((size_t)T * stride);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            for (size_t i = 0; i < h.size(); ++i) {
                float& v = h[i];
                const float x = nd(rng);
                switch (kind) {
                    case 0: v = std::exp(x); break;                                             // spread
                    case 1: v = std::floor(std::fabs(x) * 8.0f) * 0.25f; break;                 // few distinct values
                    case 2: v = (rng() % 1000 < 3) ? std::fabs(x) : 0.0f; break;                // fewer positive scores than topk
                    case 3: v = 1.0f + 1e-4f * x; break;                                        // all in one 11-bit bin: no list
                    case 4: v = x; break;                                                       // both signs
                    default: v = ((int)(i % stride) >= (kv > 2 * edge ? 2 * edge : edge) - 1000) ? 1.0f : 0.0f;   // ties, cut past the edge
                }
            }
            float* d_s; int32_t* d_o;
            cudaMalloc(&d_s, h.size() * 4); cudaMalloc(&d_o, (size_t)T * topk * 4);
            cudaMemcpy(d_s, h.data(), h.size() * 4, cudaMemcpyHostToDevice);
            nc_dsa_radix_topk_rows(d_s, stride, d_o, pos, T, topk, 0, nullptr, d_cand);
            cudaDeviceSynchronize();
            std::vector<int32_t> o((size_t)T * topk);
            cudaMemcpy(o.data(), d_o, o.size() * 4, cudaMemcpyDeviceToHost);
            int bad_rows = 0;
            for (int t = 0; t < T; t += (kv > 100000 ? 7 : 1)) {
                const int n = pos + t + 1;
                std::vector<int32_t> want;
                if (n <= topk) { for (int i = 0; i < topk; ++i) want.push_back(i < n ? i : -1); }
                else {
                    std::vector<int32_t> id(n);
                    for (int i = 0; i < n; ++i) id[i] = i;
                    const float* r = h.data() + (size_t)t * stride;
                    std::nth_element(id.begin(), id.begin() + topk, id.end(), [&](int a, int b) { return r[a] != r[b] ? r[a] > r[b] : a < b; });
                    want.assign(id.begin(), id.begin() + topk);
                    std::sort(want.begin(), want.end());
                }
                bad_rows += std::memcmp(want.data(), o.data() + (size_t)t * topk, topk * 4) != 0;
            }
            if (kind == 0 && (kv == 131072 || kv == edge + 20000)) {
                cudaEvent_t e0, e1, e2; cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
                cudaEventRecord(e0);
                for (int i = 0; i < 10; ++i) nc_dsa_radix_topk_rows(d_s, stride, d_o, pos, T, topk, 1024, nullptr);
                cudaEventRecord(e1);
                for (int i = 0; i < 10; ++i) nc_dsa_radix_topk_rows(d_s, stride, d_o, pos, T, topk, 0, nullptr, d_cand);
                cudaEventRecord(e2); cudaEventSynchronize(e2);
                float a = 0, b = 0; cudaEventElapsedTime(&a, e0, e1); cudaEventElapsedTime(&b, e1, e2);
                std::printf("  ordered top-k: 32 rows of %d keys: old %.3f ms, ordered %.3f ms\n", kv, a / 10, b / 10);
                cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
            }
            if (bad_rows) std::printf("  ordered top-k: kv %d kind %d: %d rows differ from the host sort\n", kv, kind, bad_rows);
            ok = ok && bad_rows == 0; ++cases;
            cudaFree(d_s); cudaFree(d_o);
        }
    }
    cudaFree(d_cand);
    std::printf("[%s] ordered DSA top-k: %d cases vs a host sort\n", ok ? "PASS" : "FAIL", cases);
    return ok;
}

// The filtered indexer path (bound from a sample, candidate lists) keeps exactly the keys of the dense path, in several tiles or one.
// The other cases need its fallback: a cache of equal keys (every score ties), scores that are mostly zero, a sample that misses every
// good key.
static bool test_dsa_topk_filtered() {
    if (!nc_grouped_mxfp4_tc_supported(0)) { std::printf("[SKIP] filtered DSA top-k: not an RDNA4 device\n"); return true; }
    const int H = 4, D = 128, topk = 2048, T = 302;                              // not a multiple of the filter's 12 queries per wave
    std::mt19937 rng(2024);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    bool ok = true;
    for (const int kv : {70000, 131072, 300000, 425984, 440000, 600000, 2 * 425984 + 3000, 1048576}) {
        for (int kind = 0; kind < 6; ++kind) {
            if (kind > 0 && kv != 70000 && kv != 440000 && !(kind <= 2 && kv == 2 * 425984 + 3000)) continue;
            std::vector<uint16_t> q((size_t)T * H * D), w((size_t)T * H), k((size_t)kv * D);
            for (auto& x : q) x = f32_to_bf16(kind == 5 ? std::fabs(nd(rng)) : nd(rng));
            for (auto& x : w) x = f32_to_bf16(kind == 4 ? nd(rng) : kind == 5 ? -std::fabs(nd(rng)) - 0.1f : std::fabs(nd(rng)));   // 4: head weights of both signs
            std::vector<float> topic(D);
            for (int j = 0; j < kv; ++j) {
                if (j % 200 == 0) for (auto& x : topic) x = nd(rng);                            // runs of related keys
                for (int d = 0; d < D; ++d) {
                    float x = 0.7f * topic[(size_t)d] + 0.5f * nd(rng);
                    if (kind == 1) x = (float)((d * 37) % 11) - 5.0f;                           // all keys equal
                    if (kind == 2 && j % 50 != 3) x = 0.0f;                                     // few keys with a score at all
                    if (kind == 3) x *= (j % 16 == 0) ? 0.01f : 1.0f;                           // the sampled keys score low
                    if (kind == 5) x = std::fabs(x);                                            // every score and so every bound negative
                    k[(size_t)j * D + d] = f32_to_bf16(x);
                }
            }
            auto up = [](const auto& v) { void* d; cudaMalloc(&d, v.size() * sizeof(v[0])); cudaMemcpy(d, v.data(), v.size() * sizeof(v[0]), cudaMemcpyHostToDevice); return d; };
            void *dq = up(q), *dw = up(w), *dk = up(k), *ds, *dc, *dout;
            const size_t dense_b = (size_t)T * kv * 4;
            cudaMalloc(&ds, dense_b); cudaMalloc(&dc, T * nc_dsa_topk_cand_bytes()); cudaMalloc(&dout, (size_t)T * topk * 4);
            std::vector<int32_t> o[3];
            std::vector<uint32_t> n_list((size_t)T);
            double ms[3] = {1e30, 1e30, 1e30};
            for (int m = 0; m < 3; ++m) {                                                       // dense; lists, all rows at once; lists, 40 rows at a time
                for (int rep = 0; rep < 3; ++rep) {
                    cudaMemset(dout, 0x55, (size_t)T * topk * 4); cudaDeviceSynchronize();
                    const auto t0 = std::chrono::steady_clock::now();
                    if (m == 0) nc_dsa_indexer_topk((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw, (const __nv_bfloat16*)dk, (float*)ds, (int32_t*)dout, kv - T, T, H, D,
                                                    topk, nullptr, nullptr, true, 1, dc);
                    else nc_dsa_indexer_topk_filtered((const __nv_bfloat16*)dq, (const __nv_bfloat16*)dw, (const __nv_bfloat16*)dk, (int32_t*)dout, kv - T, T, topk, ds,
                                                      m == 1 ? dense_b : (size_t)40 * ((size_t)nc_dsa_filter_list_cap() * 8 + 8 + kv / 4 + 4), nullptr, rep == 2 ? n_list.data() : nullptr);
                    cudaDeviceSynchronize();
                    if (rep < 2) ms[m] = std::min(ms[m], std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
                }
                o[m].resize((size_t)T * topk);
                cudaMemcpy(o[m].data(), dout, o[m].size() * 4, cudaMemcpyDeviceToHost);
            }
            uint32_t lo = ~0u, hi = 0; int redo = 0;
            for (uint32_t n : n_list) { lo = std::min(lo, n); hi = std::max(hi, n); redo += n < (uint32_t)topk || n > (uint32_t)nc_dsa_filter_list_cap(); }
            // keys only one of the two lists has, per row
            size_t other = 0;
            for (int t = 0; t < T; ++t) {
                std::vector<int32_t> d;
                std::set_difference(o[0].begin() + (ptrdiff_t)t * topk, o[0].begin() + (ptrdiff_t)(t + 1) * topk, o[1].begin() + (ptrdiff_t)t * topk,
                                    o[1].begin() + (ptrdiff_t)(t + 1) * topk, std::back_inserter(d));
                other = std::max(other, d.size());
            }
            const bool lists_ok = kind == 0 || kind == 5 ? redo == 0 : kind == 4 ? redo < T / 6 : redo == T;   // 1-3: every row needs the fallback
            // 4: at 440K keys the rows with four negative head weights (1 in 16) do: a 16th of their keys ties at score 0
            const bool pass = o[1] == o[2] && other == 0 && lists_ok;
            ok = ok && pass;
            std::printf("[%s] filtered DSA top-k, %d keys, case %d: at most %zu of 2048 keys differ from the dense path, tiles %s; lists of %u..%u, %d of %d rows by "
                        "the fallback; %.3f -> %.3f ms per %d queries (40 at a time: %.3f)\n", pass ? "PASS" : "FAIL", kv, kind, other, o[1] == o[2] ? "agree" : "DISAGREE", lo,
                        hi, redo, T, ms[0], ms[1], T, ms[2]);
            for (void* p : {dq, dw, dk, ds, dc, dout}) cudaFree(p);
        }
    }
    return ok;
}

// HIP: time of the per-query, tiled and WMMA scorers, each followed by the same top-k, and of the tiled and WMMA scorers
// alone, over growing contexts; T = 32 is the engine's prompt sub-tile (GpuCtx::IDX_TILE), T = 256 for comparison.
// Informational: prints the times, never fails.
static bool test_dsa_indexer_tiled_speed() {
#if !defined(STRATA_USE_HIP)
    return true;
#else
    const int H = 4, D = 128, K = 2048;
    const int kvs[] = {32768, 131072, 299008, 524288};
    std::mt19937 rng(99);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int T : {32, 256})
    for (int kv_len : kvs) {
        const int pos_start = kv_len - T;
        std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
        for (auto& v : hq) v = f32_to_bf16(dist(rng));
        for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
        for (auto& v : hk) v = f32_to_bf16(dist(rng));
        __nv_bfloat16 *dq, *dw, *dk;
        float* d_sc;
        int32_t* d_top;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
        cudaMalloc(&d_top, (size_t)T * K * sizeof(int32_t));
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        // 0 per-query, 1 tiled, 2 WMMA (gfx12; elsewhere tiled again); 3-4: modes 1-2 scorer alone
        float ms[5] = {0, 0, 0, 0, 0};
        for (int mode = (T > 64 ? 1 : 0); mode < 5; ++mode) {
            const int m = mode >= 3 ? mode - 2 : mode;
            const bool tc = m >= 1;
            const int impl = m == 2 ? 1 : 0;
            auto run = [&]() {
                if (mode >= 3) nc_dsa_indexer_scores(dq, dw, dk, d_sc, pos_start, T, H, D, nullptr, tc, impl);
                else nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top, pos_start, T, H, D, K, nullptr, nullptr, tc, impl);
            };
            run();  // warm-up
            cudaEvent_t e0, e1;
            cudaEventCreate(&e0); cudaEventCreate(&e1);
            cudaEventRecord(e0);
            for (int it = 0; it < 3; ++it) run();
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            cudaEventElapsedTime(&ms[mode], e0, e1);
            ms[mode] /= 3.0f;
            cudaEventDestroy(e0); cudaEventDestroy(e1);
        }
        cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top);
        char pq[32] = "-";
        if (T <= 64) std::snprintf(pq, sizeof(pq), "%.3f", ms[0]);
        std::printf("[INFO] DSA indexer T=%d kv=%d, scores+top-k: per-query %s, tiled %.3f, WMMA %.3f ms; scores alone: "
                    "tiled %.3f, WMMA %.3f ms\n", T, kv_len, pq, ms[1], ms[2], ms[3], ms[4]);
    }
    return true;
#endif
}

static bool test_dense_bf16_prefill_cache() {
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

static bool test_dsa_kv_quant_parity() {
    if (nc_kv_row_bytes(256, NcKvType::BF16) != 512 ||
        nc_kv_row_bytes(256, NcKvType::Q8_0) != 272 ||
        nc_kv_row_bytes(256, NcKvType::Q4_0) != 144) {
        std::printf("[FAIL] nc_kv_row_bytes mismatch\n");
        return false;
    }

    const int kv_len = 640;
    const int n_heads = 16;
    const int head_dim = 256;
    const int topk = 256;

    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    auto f32_to_bf16_u16 = [](float x) -> uint16_t {
        uint32_t u = 0; std::memcpy(&u, &x, 4);
        return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
    };
    auto bf16_u16_to_f32 = [](uint16_t h) -> float {
        uint32_t u = static_cast<uint32_t>(h) << 16;
        float x = 0.0f; std::memcpy(&x, &u, 4); return x;
    };

    std::vector<uint16_t> h_k((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_v((size_t)kv_len * head_dim);
    std::vector<uint16_t> h_q((size_t)n_heads * head_dim);
    for (auto& x : h_k) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_v) x = f32_to_bf16_u16(dist(rng));
    for (auto& x : h_q) x = f32_to_bf16_u16(dist(rng));
    // Give 16 keys (even indices, present in sparse_idx) realistic alignment with the 16 Q heads
    for (int h = 0; h < n_heads; ++h) {
        int t_sig = ((h * 19) % (kv_len / 2)) * 2;
        for (int d = 0; d < head_dim; ++d) {
            float kv = bf16_u16_to_f32(h_k[(size_t)t_sig * head_dim + d]) + 0.8f * bf16_u16_to_f32(h_q[(size_t)h * head_dim + d]);
            h_k[(size_t)t_sig * head_dim + d] = f32_to_bf16_u16(kv);
        }
    }

    std::vector<int32_t> h_sparse(topk);
    for (int i = 0; i < topk; ++i) h_sparse[i] = (i * 2) % kv_len;

    void *d_k_in = nullptr, *d_v_in = nullptr, *d_q = nullptr, *d_sp = nullptr;
    void *d_k_bf16 = nullptr, *d_v_bf16 = nullptr;
    void *d_k_q8 = nullptr, *d_v_q8 = nullptr;
    void *d_k_q4 = nullptr, *d_v_q4 = nullptr;
    void *d_o_bf16 = nullptr, *d_o_q8 = nullptr, *d_o_q4 = nullptr;
    void *d_split_o = nullptr, *d_split_ml = nullptr;

    cudaMalloc(&d_k_in, h_k.size() * 2);
    cudaMalloc(&d_v_in, h_v.size() * 2);
    cudaMalloc(&d_q, h_q.size() * 2);
    cudaMalloc(&d_sp, h_sparse.size() * sizeof(int32_t));
    cudaMalloc(&d_k_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_v_bf16, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::BF16));
    cudaMalloc(&d_k_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_v_q8, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q8_0));
    cudaMalloc(&d_k_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_v_q4, (size_t)kv_len * nc_kv_row_bytes(head_dim, NcKvType::Q4_0));
    cudaMalloc(&d_o_bf16, h_q.size() * 2);
    cudaMalloc(&d_o_q8, h_q.size() * 2);
    cudaMalloc(&d_o_q4, h_q.size() * 2);
    cudaMalloc(&d_split_o, (size_t)n_heads * 32 * head_dim * sizeof(float));
    cudaMalloc(&d_split_ml, (size_t)n_heads * 32 * 2 * sizeof(float));

    cudaMemcpy(d_k_in, h_k.data(), h_k.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_v_in, h_v.data(), h_v.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_sp, h_sparse.data(), h_sparse.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    // Append in two chunks (600 + 40) to exercise pos_start > 0
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_bf16, d_v_bf16, 0, 600, head_dim, 0, NcKvType::BF16);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_bf16, d_v_bf16, 600, 40, head_dim, 0, NcKvType::BF16);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q8, d_v_q8, 0, 600, head_dim, 0, NcKvType::Q8_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q8, d_v_q8, 600, 40, head_dim, 0, NcKvType::Q8_0);

    nc_kv_cache_append((const __nv_bfloat16*)d_k_in, (const __nv_bfloat16*)d_v_in, d_k_q4, d_v_q4, 0, 600, head_dim, 0, NcKvType::Q4_0);
    nc_kv_cache_append((const __nv_bfloat16*)d_k_in + 600 * head_dim, (const __nv_bfloat16*)d_v_in + 600 * head_dim, d_k_q4, d_v_q4, 600, 40, head_dim, 0, NcKvType::Q4_0);

    auto run_and_cos = [&](const int32_t* sp, double& cos_q8, double& cos_q4) {
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_bf16, d_v_bf16, sp, topk, (__nv_bfloat16*)d_o_bf16, (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::BF16);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q8,   d_v_q8,   sp, topk, (__nv_bfloat16*)d_o_q8,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q8_0);
        nc_mqa_attention((const __nv_bfloat16*)d_q, d_k_q4,   d_v_q4,   sp, topk, (__nv_bfloat16*)d_o_q4,   (float*)d_split_o, (float*)d_split_ml, kv_len - 1, 1, n_heads, head_dim, 0, nullptr, NcKvType::Q4_0);
        cudaDeviceSynchronize();

        std::vector<uint16_t> o_b(h_q.size()), o_8(h_q.size()), o_4(h_q.size());
        cudaMemcpy(o_b.data(), d_o_bf16, h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_8.data(), d_o_q8,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(o_4.data(), d_o_q4,   h_q.size() * 2, cudaMemcpyDeviceToHost);
        auto calc_cos = [&](const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t i = 0; i < a.size(); ++i) {
                double fa = bf16_u16_to_f32(a[i]), fb = bf16_u16_to_f32(b[i]);
                dot += fa * fb; na += fa * fa; nb += fb * fb;
            }
            return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        };
        cos_q8 = calc_cos(o_b, o_8);
        cos_q4 = calc_cos(o_b, o_4);
    };

    double c8_dense = 0.0, c4_dense = 0.0, c8_sp = 0.0, c4_sp = 0.0;
    run_and_cos(nullptr, c8_dense, c4_dense);
    run_and_cos((const int32_t*)d_sp, c8_sp, c4_sp);

    cudaFree(d_k_in); cudaFree(d_v_in); cudaFree(d_q); cudaFree(d_sp);
    cudaFree(d_k_bf16); cudaFree(d_v_bf16);
    cudaFree(d_k_q8); cudaFree(d_v_q8);
    cudaFree(d_k_q4); cudaFree(d_v_q4);
    cudaFree(d_o_bf16); cudaFree(d_o_q8); cudaFree(d_o_q4);
    cudaFree(d_split_o); cudaFree(d_split_ml);

    bool pass = (c8_dense > 0.9995 && c4_dense > 0.985 && c8_sp > 0.9995 && c4_sp > 0.985);
    std::printf("[%s] DSA KV quant parity (dense: Q8_0 cos=%.6f, Q4_0 cos=%.6f | sparse: Q8_0 cos=%.6f, Q4_0 cos=%.6f)\n",
                pass ? "PASS/CHECK" : "FAIL", c8_dense, c4_dense, c8_sp, c4_sp);
    return pass;
}

// MTP speculative sampling (nc_sampling.hpp) must emit tokens distributed exactly as plain sampling with the same
// temperature / top_p / min_p / top_k. CPU only, fixed seeds.
static double ut_total_variation(const std::vector<double>& p, const std::vector<long>& cnt, long n) {
    double tv = 0.0;
    for (size_t i = 0; i < p.size(); ++i) tv += std::fabs((double)cnt[i] / (double)n - p[i]);
    return 0.5 * tv;
}

static bool test_mtp_spec_sampling_single_step() {
    const int V = 64;
    const long N = 400000;
    const NcSamplingParams cfgs[4] = {{1.0f, 1.0f, 0.005f, 0}, {0.7f, 0.9f, 0.0f, 20},
                                      {1.3f, 0.95f, 0.05f, 0}, {1.0f, 1.0f, 0.0f, 0}};
    std::mt19937_64 rng(12345);
    std::normal_distribution<float> nd(0.0f, 3.0f);
    bool ok = true;
    int cases = 0;
    double worst_tv = 0.0, worst_tv_plain = 0.0, worst_acc_err = 0.0;
    for (int trial = 0; trial < 3; ++trial) {
        std::vector<float> lg((size_t)V);
        for (auto& x : lg) x = nd(rng);
        for (const auto& sp : cfgs) {
            NcSamplingDist d;
            nc_sampling_dist(lg.data(), V, sp, d);
            std::vector<double> p((size_t)V, 0.0);
            for (size_t i = 0; i < d.ids.size(); ++i) p[(size_t)d.ids[i]] = d.w[i] / d.total;
            int outside = -1;   // a token the filters removed: must always be rejected
            for (int t = 0; t < V && outside < 0; ++t) if (p[(size_t)t] == 0.0) outside = t;
            const int drafts[3] = {d.ids[0], d.ids[d.ids.size() / 2], outside};
            for (int draft : drafts) {
                if (draft < 0) continue;
                std::vector<long> cnt((size_t)V, 0), cnt_plain((size_t)V, 0);
                long acc = 0;
                for (long n = 0; n < N; ++n) {
                    bool a = false;
                    cnt[(size_t)nc_spec_accept_or_resample(d, draft, rng, a)]++;
                    acc += a;
                    cnt_plain[(size_t)nc_sample_dist(d, rng)]++;
                }
                long leaked = 0;
                for (int t = 0; t < V; ++t) if (p[(size_t)t] == 0.0) leaked += cnt[(size_t)t];
                const double tv = ut_total_variation(p, cnt, N);
                const double tv_plain = ut_total_variation(p, cnt_plain, N);
                const double acc_err = std::fabs((double)acc / (double)N - p[(size_t)draft]);
                worst_tv = std::max(worst_tv, tv);
                worst_tv_plain = std::max(worst_tv_plain, tv_plain);
                worst_acc_err = std::max(worst_acc_err, acc_err);
                if (!(tv < 0.006) || leaked != 0 || !(acc_err < 0.004)) ok = false;
                ++cases;
            }
        }
    }
    std::printf("[PASS/CHECK] MTP speculative sampling, one step (%d cases x %ld draws): max TV %.5f (plain sampling %.5f), "
                "max |accept rate - p(draft)| %.5f: %s\n", cases, N, worst_tv, worst_tv_plain, worst_acc_err, ok ? "OK" : "FAIL");
    return ok;
}

// Whole draft chains through nc_spec_verify_drafts on a toy model: the joint distribution of the first three emitted
// tokens must equal the product of the target conditionals, whatever the draft depth.
static bool test_mtp_spec_sampling_chain() {
    const int V = 8, L = 3;
    const long N = 1000000;
    const NcSamplingParams sp{0.8f, 0.95f, 0.02f, 0};
    auto mix = [](uint64_t x) {   // splitmix64 finalizer
        x += 0x9E3779B97F4A7C15ull;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
        return x ^ (x >> 31);
    };
    auto ctx_hash = [&](const std::vector<int>& ctx) {
        uint64_t h = 0x243F6A8885A308D3ull;
        for (int t : ctx) h = mix(h ^ (uint64_t)(t + 1));
        return h;
    };
    auto toy_logits = [&](const std::vector<int>& ctx, std::vector<float>& out) {   // logits in [-3, 3)
        uint64_t h = ctx_hash(ctx);
        out.resize((size_t)V);
        for (auto& x : out) { h = mix(h); x = (float)((double)(h >> 11) * 0x1.0p-53 * 6.0 - 3.0); }
    };
    auto toy_draft = [&](const std::vector<int>& ctx) {   // deterministic drafter: usually the argmax, sometimes not
        std::vector<float> lg;
        toy_logits(ctx, lg);
        const uint64_t h = ctx_hash(ctx) >> 7;
        return (h % 3 == 0) ? (int)((h >> 3) % V) : nc_argmax_logits(lg.data(), V);
    };
    std::vector<double> p_ref((size_t)V * V * V, 0.0);
    {
        std::vector<float> lg;
        NcSamplingDist d0, d1, d2;
        toy_logits({}, lg);
        nc_sampling_dist(lg.data(), V, sp, d0);
        for (size_t a = 0; a < d0.ids.size(); ++a) {
            toy_logits({d0.ids[a]}, lg);
            nc_sampling_dist(lg.data(), V, sp, d1);
            for (size_t b = 0; b < d1.ids.size(); ++b) {
                toy_logits({d0.ids[a], d1.ids[b]}, lg);
                nc_sampling_dist(lg.data(), V, sp, d2);
                for (size_t c = 0; c < d2.ids.size(); ++c) {
                    p_ref[((size_t)d0.ids[a] * V + (size_t)d1.ids[b]) * V + (size_t)d2.ids[c]] =
                        (d0.w[a] / d0.total) * (d1.w[b] / d1.total) * (d2.w[c] / d2.total);
                }
            }
        }
    }
    bool ok = true;
    std::mt19937_64 rng(777);
    for (int depth = 0; depth <= 3; ++depth) {   // depth 0: no drafts, i.e. plain sampling (the control)
        std::vector<long> cnt(p_ref.size(), 0);
        long drafted = 0, accepted = 0;
        bool depth_ok = true;
        std::vector<int> out, drafts, step, ctx;
        std::vector<std::vector<float>> rows;
        for (long n = 0; n < N; ++n) {
            out.clear();
            while ((int)out.size() < L) {
                drafts.clear();
                ctx = out;
                for (int k = 0; k < depth; ++k) { drafts.push_back(toy_draft(ctx)); ctx.push_back(drafts.back()); }
                rows.assign((size_t)depth + 1, {});
                auto target = [&](int i) -> const float* {
                    std::vector<int> c = out;
                    c.insert(c.end(), drafts.begin(), drafts.begin() + i);
                    toy_logits(c, rows[(size_t)i]);
                    return rows[(size_t)i].data();
                };
                step.clear();
                const int acc = nc_spec_verify_drafts(drafts, V, sp, target, rng, step);
                if (acc < 0 || (int)step.size() != acc + 1) { depth_ok = false; break; }
                drafted += depth;
                accepted += acc;
                out.insert(out.end(), step.begin(), step.end());
            }
            if (!depth_ok) break;
            cnt[((size_t)out[0] * V + (size_t)out[1]) * V + (size_t)out[2]]++;
        }
        long leaked = 0;
        for (size_t i = 0; i < p_ref.size(); ++i) if (p_ref[i] == 0.0) leaked += cnt[i];
        const double tv = ut_total_variation(p_ref, cnt, N);
        depth_ok = depth_ok && tv < 0.01 && leaked == 0;
        ok &= depth_ok;
        std::printf("[PASS/CHECK] MTP speculative sampling, draft chains depth %d (%ld x %d tokens): TV %.5f over %zu "
                    "outcomes, accept %.1f%%: %s\n", depth, N, L, tv, p_ref.size(),
                    100.0 * (double)accepted / (double)std::max(1L, drafted), depth_ok ? "OK" : "FAIL");
    }
    return ok;
}

static bool test_tekken_consecutive_turns() {
    using Msg = TekkenTokenizer::ChatMessage;
    using TC  = TekkenTokenizer::ToolCall;
    std::vector<Msg> in = {
        {"system", "sys", "", {}},
        {"user", "x", "", {}},
        {"user", "y", "", {}},
        {"user", "", "", {}},
        {"assistant", "a", "think1", {}},
        {"assistant", "b", "", {TC{"f", "{}"}}},
        {"tool", "res1", "", {}},
        {"tool", "res2", "", {}},
    };
    auto out = TekkenTokenizer::normalize_v15_messages(in);
    // a system message stays a block of its own; a run of assistant messages keeps its thoughts and texts in order (segments)
    using Seg = TekkenTokenizer::ChatSegment;
    auto seg = [&](size_t i, Seg::Kind k, const char* t) { return out[2].segments[i].kind == k && out[2].segments[i].text == t; };
    bool pass = (out.size() == 5) &&
                (out[0].role == "system" && out[0].content == "sys") &&
                (out[1].role == "user" && out[1].content == "x\n\ny") &&
                (out[2].role == "assistant" && out[2].segments.size() == 3 && seg(0, Seg::Think, "think1") && seg(1, Seg::Text, "a") &&
                 seg(2, Seg::Text, "b") && out[2].tool_calls.size() == 1 && out[2].tool_calls[0].name == "f") &&
                (out[3].role == "tool" && out[3].content == "res1") &&
                (out[4].role == "tool" && out[4].content == "res2");
    std::printf("[%s] Tekken v15 consecutive user/assistant normalization (8->5 turns)\n",
                pass ? "PASS/CHECK" : "FAIL");
    return pass;
}

// H2D bandwidth of expert-sized copies (3.34 MB) from page-locked memory over 1, 2 and 4 streams: does a second copy
// stream reach more DMA engines? (Measurement only; always passes.)
static bool test_pcie_streams_bw() {
    const size_t eb = 3342336, n = 96;
    uint8_t* h = nullptr;
    uint8_t* d = nullptr;
    if (cudaHostAlloc(&h, eb * n, cudaHostAllocDefault) != cudaSuccess || cudaMalloc(&d, eb * n) != cudaSuccess) {
        (void)cudaGetLastError();
        if (h) cudaFreeHost(h);
        if (d) cudaFree(d);
        std::printf("[SKIP] PCIe streams: no memory\n");
        return true;
    }
    std::memset(h, 1, eb * n);
    cudaStream_t st[4];
    for (auto& x : st) cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking);
    for (int ns : {1, 2, 4}) {
        double best = 0;
        for (int rep = 0; rep < 4; ++rep) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < n; ++i) cudaMemcpyAsync(d + i * eb, h + i * eb, eb, cudaMemcpyHostToDevice, st[i % ns]);
            for (int k = 0; k < ns; ++k) cudaStreamSynchronize(st[k]);
            const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            best = std::max(best, (double)(eb * n) / sec / 1e9);
        }
        std::printf("[INFO] H2D %zu x %.2f MB over %d stream(s): %.1f GB/s\n", n, eb / 1e6, ns, best);
    }
    // a small batch, as a decode layer stages (8 experts), latency to the last landing
    for (int ns : {1, 2, 4}) {
        double best = 1e9;
        for (int rep = 0; rep < 8; ++rep) {
            cudaDeviceSynchronize();
            const auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < 8; ++i) cudaMemcpyAsync(d + i * eb, h + i * eb, eb, cudaMemcpyHostToDevice, st[i % ns]);
            for (int k = 0; k < ns; ++k) cudaStreamSynchronize(st[k]);
            best = std::min(best, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
        }
        std::printf("[INFO] H2D 8 experts over %d stream(s): %.3f ms\n", ns, best);
    }
    for (auto& x : st) cudaStreamDestroy(x);
    cudaFreeHost(h);
    cudaFree(d);
    return true;
}

// nc_unit_test [SUBSTRING]: run only the tests whose function name contains SUBSTRING (e.g. gdp)
#define NC_RUN(fn) do { if (filter == nullptr || std::strstr(#fn, filter) != nullptr) ok &= fn(); } while (0)
int main(int argc, char** argv) {
    const char* filter = (argc > 1) ? argv[1] : nullptr;
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool ok = true;
    NC_RUN(test_auto_cpu_threads);
    NC_RUN(test_mxfp4_cpu_gpu_parity);
    NC_RUN(test_grouped_gpu_vs_cpu_mxfp4);
    NC_RUN(test_gdp_recurrence_parity);
    NC_RUN(test_gdp_recurrence_wave_vs_block);
    NC_RUN(test_gdp_prompt);
    NC_RUN(test_bf16_p12);
    NC_RUN(test_copy_table);
    NC_RUN(test_draft_top1);
    NC_RUN(test_draft_policy);
    NC_RUN(test_draft_policy_changes);
    NC_RUN(test_wide_read2);
    NC_RUN(test_dsa_radix_topk_and_mqa);
    NC_RUN(test_fp8_block32_linear);
    NC_RUN(test_dense_mxfp8_exact);
    NC_RUN(test_grouped_cpu_mxfp4);
    NC_RUN(test_sk_gpu_vs_cpu_parity);
    NC_RUN(test_parallel_moe_router);
    NC_RUN(test_kquant_cuda_and_cpu_parity);
    NC_RUN(test_fused_q8_epilogues);
    NC_RUN(test_mqa16_and_256k_dsa_topk);
    NC_RUN(test_mqa_wmma_vs_old);
    NC_RUN(test_peer_direct_signal_mxfp4);
    NC_RUN(test_q8_1_subnormal_zero);
    NC_RUN(test_mxfp4_w1_grouped_non_mult16);
    NC_RUN(test_router_topk_nonfinite_logits);
    NC_RUN(test_prefix_kv_invalidation);
    NC_RUN(test_elastic_vmm);
    NC_RUN(test_eprof_peer_interleave_placement);
    NC_RUN(test_gpu_sampling);
    NC_RUN(test_copy_segments_mapped);
    NC_RUN(test_pass_words);
    NC_RUN(test_pcie_streams_bw);
    NC_RUN(test_spec_dist_gpu_cands);
    NC_RUN(test_mxfp4_tc_grouped_parity);
    NC_RUN(test_moe_tiled_vs_grouped);
    NC_RUN(test_tile_layout);
    NC_RUN(test_tile_kernels);
    NC_RUN(test_mxfp4_windows);
    NC_RUN(test_elastic_slots);
    NC_RUN(test_vision_ops);
    NC_RUN(test_dsa_indexer_tc_parity);
    NC_RUN(test_dsa_indexer_tiled_bitwise);
    NC_RUN(test_dsa_indexer_wmma_vs_fp64);
    NC_RUN(test_dsa_radix_topk_block_size);
    NC_RUN(test_dsa_topk_ordered);
    NC_RUN(test_dsa_topk_filtered);
    NC_RUN(test_dsa_indexer_tiled_speed);
    NC_RUN(test_dense_bf16_prefill_cache);
    NC_RUN(test_dsa_kv_quant_parity);
    NC_RUN(test_mtp_spec_sampling_single_step);
    NC_RUN(test_mtp_spec_sampling_chain);
    NC_RUN(test_tekken_consecutive_turns);
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
