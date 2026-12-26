// engine/src/nemochonk/nc_kernels.cuh - Native multi-SM (sm_75..sm_120) CUDA kernel interface for Mistral 5 NemoChonk.
#pragma once

#include "nc_gguf.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// Runtime SM capability query (cached per device): true on sm_80+ (Ampere/Ada/Hopper/Blackwell), false on sm_75 (Turing)
bool nc_device_has_bf16_tc(int dev_id);
// The grouped MXFP4 tensor-core prefill kernels (64-token expert groups) exist on CUDA sm_80+ only; on HIP the engine must build
// groups of at most 8 tokens for the CUDA-core kernels, whatever compute capability the device reports.
bool nc_grouped_mxfp4_tc_supported(int sm_version);
int  nc_device_sm_version(int dev_id);

// Decode profiler clock (nc_profile.hpp): queue a one-thread kernel that writes the GPU clock to *dst (device memory) once
// the work queued before it on `stream` has finished; nanoseconds per clock tick of device `dev` (0 = no clock).
void nc_prof_stamp(unsigned long long* dst, cudaStream_t stream);
double nc_prof_clock_ns_per_tick(int dev);
// Up to four byte copies done by one small kernel on `stream`, between any device-accessible memory (device buffers, mapped
// pinned host memory). Used instead of cudaMemcpyAsync for the small per-layer transfers of decode-sized forwards: on the
// R9700 under Windows a 3.2 KB host<->device memcpy costs ~100-110 us of the GPU timeline, this kernel ~3-5 us.
// With flag != nullptr the kernel then fences system-wide and writes `seq` to *flag (mapped host memory the host polls).
struct NcCopySeg {
    const void* src = nullptr;
    void* dst = nullptr;
    uint32_t bytes = 0;
};
struct NcCopySegs {
    static constexpr int kMax = 4;
    NcCopySeg seg[kMax];
    int n = 0;
    void add(const void* src, void* dst, size_t bytes) { seg[n++] = NcCopySeg{src, dst, (uint32_t)bytes}; }
};
void nc_copy_segments(const NcCopySegs& segs, cudaStream_t stream, unsigned int* flag = nullptr, unsigned int seq = 0);
// The same for one larger piece (a prompt pass's lists): src and dst 16-byte aligned, both with room for bytes rounded up to 16.
void nc_copy_mapped(const void* src, void* dst, size_t bytes, cudaStream_t stream);
// Many device-to-device copies as one launch (16-byte aligned, sizes multiples of 16); any number, kMaxCopyTable per launch.
constexpr int kMaxCopyTable = 128;
void nc_copy_table(const std::vector<NcCopySeg>& segs, cudaStream_t stream);

// --microbench-copies: prints the GPU-timeline cost of small copies, memsets, event records and mapped-memory kernels on
// device `dev`, alone and next to expert-sized copies on another stream. Returns 0 on success.
int nc_microbench_small_copies(int dev);

// Decode Q8_1 activation image geometry (16-byte aligned: int8 q[K], float d[K/32], float s[K/32])
inline size_t nc_act_img_dsz(int K) noexcept {
    return ((((size_t)(K >> 5)) * 4u) + 15u) & ~size_t(15);
}
inline size_t nc_act_img_col_bytes(int K) noexcept {
    return (size_t)K + 2u * nc_act_img_dsz(K);
}

// ---- Wide Residual (3 FP32 streams) ----
void nc_embed_to_wide_streams(const __nv_bfloat16* emb_rows, float* streams,
                              int T, int H, int R, cudaStream_t stream);

void nc_wide_read_rmsnorm(const float* streams, const float* d_read_param,
                          const __nv_bfloat16* norm_w, __nv_bfloat16* out,
                          int T, int H, int R, float eps, cudaStream_t stream,
                          bool prebaked = false, uint8_t* out_act_q8 = nullptr);
// Two such reads of the same streams in one pass over them (no activation image)
struct NcWideRead { const float* param; const __nv_bfloat16* norm; __nv_bfloat16* out; };
void nc_wide_read2_rmsnorm(const float* streams, const NcWideRead& a, const NcWideRead& b, int T, int H, int R, float eps, cudaStream_t stream, bool prebaked = false);

void nc_wide_write(float* streams, const __nv_bfloat16* update,
                   const __nv_bfloat16* extra_update,
                   const float* d_write_param, const float* d_ret_param,
                   float max_forget, int T, int H, int R, cudaStream_t stream,
                   bool prebaked = false);

// ---- Norms, Activations, Elementwise & Fused Projection Splitters ----
void nc_rmsnorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                     __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream);

void nc_rmsnorm_f32_to_bf16(const float* in, const __nv_bfloat16* w,
                            __nv_bfloat16* out, int T, int H, float eps, cudaStream_t stream,
                            uint8_t* out_act_q8 = nullptr);

void nc_layernorm_bf16(const __nv_bfloat16* in, const __nv_bfloat16* w,
                       const __nv_bfloat16* b, __nv_bfloat16* out,
                       int T, int H, float eps, cudaStream_t stream,
                       uint8_t* out_act_q8 = nullptr);

void nc_clamped_relu2_inplace(__nv_bfloat16* x, int64_t n, float clamp_scale, cudaStream_t stream,
                              uint8_t* out_act_q8 = nullptr, int K_per_tok = 0);

void nc_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                 __nv_bfloat16* out, int64_t n, cudaStream_t stream);

void nc_add_f32(float* dst, const float* src, int64_t n, cudaStream_t stream);

void nc_bf16_to_f32(const __nv_bfloat16* in, float* out, int64_t n, cudaStream_t stream,
                    uint8_t* out_act_q8 = nullptr);

void nc_concat_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b,
                    __nv_bfloat16* out, int T, int H, cudaStream_t stream);

// Deinterleave fused [T, N_total] into contiguous output buffers (used for T>1 prefill; T=1 is zero-copy!)
void nc_split_6_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     __nv_bfloat16* o5, int d5,
                     int T, cudaStream_t stream);

void nc_split_5_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     __nv_bfloat16* o4, int d4,
                     int T, cudaStream_t stream);

void nc_split_4_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     __nv_bfloat16* o2, int d2,
                     __nv_bfloat16* o3, int d3,
                     int T, cudaStream_t stream);

void nc_split_2_bf16(const __nv_bfloat16* fused,
                     __nv_bfloat16* o0, int d0,
                     __nv_bfloat16* o1, int d1,
                     int T, cudaStream_t stream);

// ---- BF16 Linear Projections (Vectorized GEMV for M<=4, cuBLAS BF16-TC on sm_80+ / FP16-TC on sm_75 for M>4) ----
void nc_bf16_linear(cublasHandle_t handle,
                    const __nv_bfloat16* A, const __nv_bfloat16* W,
                    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream,
                    __nv_bfloat16* sm75_scratch = nullptr);

void nc_bf16_linear_f32(cublasHandle_t handle,
                        const __nv_bfloat16* A, const __nv_bfloat16* W,
                        float* C, int M, int N, int K, cudaStream_t stream,
                        __nv_bfloat16* sm75_scratch = nullptr);

// Unified dense linear weight: supports BF16, FP8-E4M3 block-32, F16, F32, Q8_0, Q3_K, Q4_K, Q5_K, Q6_K
struct NcLinearWeight {
    NcQuantType    qtype  = NcQuantType::BF16;
    __nv_bfloat16* bf16   = nullptr;      // [N, K] BF16 when qtype == BF16
    union {
        uint8_t*   raw    = nullptr;      // [N, row_bytes] for FP8_B32 / F16 / F32 / Q*_K / Q8_0
        uint8_t*   fp8;                   // alias for FP8_B32 callers
    };
    uint8_t*       e8m0   = nullptr;      // [N, K/32] UE8M0 block scales when qtype == FP8_B32
    int            N      = 0;
    int            K      = 0;
    bool           is_fp8 = false;        // kept in sync with qtype == FP8_B32 for unit tests
    // qtype == BF16_P12: the BF16 values themselves in 12 bits (nc_pack_bf16_p12). A weight is a byte (sign, 7 mantissa bits; raw,
    // [N, K]) and a 4-bit distance of its exponent below its row's largest (p12_dist, [N, K/2], low nibble first; p12_top [N]).  The few
    // weights further below, zeros among them, are stored as the row's smallest value 2^(top - 15 - 127), and p12_fix lists them, per
    // row p12_row[r] .. p12_row[r + 1]: column | BF16 bits << 16.
    const uint8_t*  p12_dist = nullptr;
    const uint8_t*  p12_top = nullptr;
    const uint32_t* p12_row = nullptr;
    const uint32_t* p12_fix = nullptr;
    NcQuantType     tile_type = NcQuantType::UNKNOWN;   // qtype == TILED: the GGUF type whose blocks nc_tq_pack laid out in raw
};

// Host copy of a packed matrix; the engine uploads the five parts.
struct NcP12Host {
    std::vector<uint8_t> sm, dist, top;
    std::vector<uint32_t> row, fix;
    size_t bytes() const { return sm.size() + dist.size() + top.size() + (row.size() + fix.size()) * sizeof(uint32_t); }
};
// Packs [N, K] BF16 (K a multiple of 16, up to 65536) and decodes it again to compare every bit. False: the matrix has an Inf / NaN, or
// so many listed weights that packing saves less than an eighth; it then stays BF16.
bool nc_pack_bf16_p12(const uint16_t* w_bf16, int N, int K, NcP12Host& out);
bool nc_bf16_p12_supported();   // measured on RDNA4 only; NC_DENSE_P12=0 turns it off

// Dispatch ANY NcLinearWeight type (optional pre-quantized Q8_1 activation image A_act_img + scratch act_scratch)
void nc_linear(cublasHandle_t handle,
               const __nv_bfloat16* A, const NcLinearWeight& W,
               __nv_bfloat16* C, int M,
               __nv_bfloat16* scratch, cudaStream_t stream,
               const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
               size_t scratch_elems = 0);

void nc_linear_f32(cublasHandle_t handle,
                   const __nv_bfloat16* A, const NcLinearWeight& W,
                   float* C, int M,
                   __nv_bfloat16* scratch, cudaStream_t stream,
                   const uint8_t* A_act_img = nullptr, uint8_t* act_scratch = nullptr,
                   size_t scratch_elems = 0);

// The BF16 values of a packed matrix for prompt GEMMs: exact for FP8_B32 and BF16_P12, code x scale rounded once for TILED
bool nc_can_unpack_linear_bf16(const NcLinearWeight& W);
void nc_unpack_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);
bool nc_can_cache_linear_bf16(const NcLinearWeight& W);
// Host: pack BF16 weights that are exactly e4m3 x scale per block of 32 (power-of-two scales) as FP8_B32 bytes + UE8M0
// exponents with the same values; false when any block is not exactly representable (keep BF16 then).
bool nc_pack_fp8_b32_exact(const uint16_t* w_bf16, const float* scales, int N, int K, uint8_t* fp8, uint8_t* e8m0);
void nc_cache_linear_bf16(const NcLinearWeight& W, __nv_bfloat16* dst_bf16, cudaStream_t stream);

// ---- K-Quant DP4A / Prefill Dequant / MoE K-Quant CUDA API (nc_kquant_kernels.cu) ----
void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream);

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream);

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream);

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems = 0);

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems = 0);

// ---- GDP (Gated Delta Product, num_householder=3, conv_k=4, mamba2 output gate) ----
void nc_gdp_conv1d_silu(const __nv_bfloat16* in, __nv_bfloat16* out,
                        __nv_bfloat16* conv_state, const __nv_bfloat16* conv_w,
                        int T, int C, cudaStream_t stream,
                        __nv_bfloat16* conv_hist = nullptr);

void nc_gdp_conv1d_silu_qkv(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                            const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                            const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                            int T, cudaStream_t stream,
                            __nv_bfloat16* q_hist = nullptr, __nv_bfloat16* k_hist = nullptr, __nv_bfloat16* v_hist = nullptr);
// Whether prompt chunks use nc_gdp_conv_prompt and nc_gdp_recurrence with scalars (RDNA4, NC_GDP_KERNEL not "block").
bool nc_gdp_prompt_kernels(int dk, int dv, int n_hh);
// The same convolution for a prompt chunk (T >= 3), cut into segments that run at once; bit-identical.
void nc_gdp_conv_prompt(const __nv_bfloat16* q_in, __nv_bfloat16* q_out, __nv_bfloat16* q_st, const __nv_bfloat16* q_w, int dq,
                        const __nv_bfloat16* k_in, __nv_bfloat16* k_out, __nv_bfloat16* k_st, const __nv_bfloat16* k_w, int dk,
                        const __nv_bfloat16* v_in, __nv_bfloat16* v_out, __nv_bfloat16* v_st, const __nv_bfloat16* v_w, int dv,
                        int T, int in_stride, cudaStream_t stream);   // in_stride: elements per token in q_in, k_in, v_in; 0: dq, dk, dv

constexpr int kGdpScalars = 8;   // per token and head: decay, 3 betas, 3 key norms, query norm
void nc_gdp_recurrence(const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
                       const __nv_bfloat16* decay_raw, const __nv_bfloat16* beta_raw,
                       const float* A_log, const float* dt_bias,
                       float* ssm_state, __nv_bfloat16* out,
                       int T, int n_heads, int dk, int dv, int n_hh, float decay_lower_bound, cudaStream_t stream,
                       float* ssm_hist = nullptr, bool neg_exp_a_prebaked = false, bool hh_outer = false,
                       int impl = -1,
                       float* scalars = nullptr, int raw_stride = 0);
// impl: -1 = NC_GDP_KERNEL (default wave), 0 block, 1 wave.  scalars: prompt chunks (nc_gdp_prompt_kernels), scratch of T * n_heads * kGdpScalars floats:
// the recurrence then runs 8 tokens at a time (k_gdp_recurrence_block; rounding differs from the token-by-token kernels); raw_stride: with
// scalars, the elements per token in decay_raw and beta_raw (0: n_heads, n_heads * n_hh).

void nc_gdp_o_norm_gated(const __nv_bfloat16* x, const __nv_bfloat16* z,
                         const __nv_bfloat16* w, __nv_bfloat16* out,
                         int T, int n_heads, int head_v_dim, float eps, cudaStream_t stream,
                         uint8_t* out_act_q8 = nullptr, int z_stride = 0);   // z_stride: elements per token in z; 0: n_heads * head_v_dim

// ---- DSA Lightning Indexer + Sparse/Full MQA Attention (NoPE, n_kv=1, d=256) ----
enum class NcKvType : uint8_t {
    BF16 = 0,
    Q8_0 = 1,
    Q4_0 = 2,
};

inline size_t nc_kv_row_bytes(int head_dim, NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return (size_t)(head_dim / 32) * 34u;
        case NcKvType::Q4_0: return (size_t)(head_dim / 32) * 18u;
        case NcKvType::BF16:
        default:             return (size_t)head_dim * sizeof(uint16_t);
    }
}

inline const char* nc_kv_type_name(NcKvType kv_type) {
    switch (kv_type) {
        case NcKvType::Q8_0: return "q8_0";
        case NcKvType::Q4_0: return "q4_0";
        case NcKvType::BF16:
        default:             return "bf16";
    }
}

void nc_kv_cache_append(const __nv_bfloat16* k, const __nv_bfloat16* v,
                        void* k_cache, void* v_cache,
                        int pos_start, int T, int head_dim, cudaStream_t stream,
                        NcKvType kv_type = NcKvType::BF16);

void nc_idx_k_cache_append(const __nv_bfloat16* k_idx, __nv_bfloat16* idx_k_cache,
                           int pos_start, int T, int idx_dim, cudaStream_t stream);

// The scorer of nc_dsa_indexer_topk alone (unit tests time and check it).
void nc_dsa_indexer_scores(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                           const __nv_bfloat16* idx_k_cache, float* score_scratch,
                           int pos_start, int T, int idx_heads, int idx_dim,
                           cudaStream_t stream, bool use_tc, int impl);

void nc_dsa_indexer_topk(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                         const __nv_bfloat16* idx_k_cache,
                         float* score_scratch, int32_t* topk_out,
                         int pos_start, int T, int idx_heads, int idx_dim, int topk,
                         cudaStream_t stream, uint32_t* topk_scratch = nullptr,
                         bool use_tc = false,
                         int impl = -1,    // -1: on RDNA4 WMMA for prompt chunks (NC_IDX_KERNEL=scalar: not) and the window kernel for T 2..15; 0 scalar, 1 WMMA
                         void* cand = nullptr);   // per-row candidate scratch of nc_dsa_radix_topk_rows

// The same selection for prompt chunks over a long cache (nc_dsa_filter_applies: RDNA4) by candidate lists instead of full score rows: the
// keys of nc_dsa_indexer_topk with the ordered top-k.  scratch holds as many rows as fit (~50 KB + keys / 4 bytes each, at least 12);
// list_lengths (tests; host memory, T entries): candidates per row.
bool nc_dsa_filter_applies(int pos_start, int T, int idx_heads, int idx_dim, int topk);
int nc_dsa_filter_list_cap();   // candidates a row's list holds; a row with more, or with fewer than topk, is scored again on its own
void nc_dsa_indexer_topk_filtered(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache, int32_t* topk_out,
                                  int pos_start, int T, int topk, void* scratch, size_t scratch_bytes, cudaStream_t stream,
                                  uint32_t* list_lengths = nullptr);

// Per-row top-k (row t keeps the topk best of its first pos_start + t + 1 scores).  With cand (T x nc_dsa_topk_cand_bytes) and threads 0,
// on HIP (NC_TOPK_KERNEL=old: never): one reproducible answer, ties by the lower key, keys ascending.  Otherwise the radix kernel,
// whose order (and choice among ties at the threshold) follows its atomics; threads 0 = by score_stride (1024 above 16K keys, else 256).
size_t nc_dsa_topk_cand_bytes();
void nc_dsa_radix_topk_rows(const float* scores, int score_stride, int32_t* topk_out, int pos_start, int T, int topk,
                            int threads, cudaStream_t stream, void* cand = nullptr);

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8 = nullptr,
                      NcKvType kv_type = NcKvType::BF16,
                      int impl = -1);   // -1: NC_MQA_KERNEL (prompt chunks on RDNA4 WMMA unless "old"), 0 old, 1 WMMA

// ---- Latent Shortcut MoE Router & Native CUDA MXFP4 / K-Quant / Strata S_K Routed Experts ----
void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream);

void nc_mxfp4_experts_gpu_batched(
    const __nv_bfloat16* latent_in,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_s1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const uint8_t* const* d_s2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

struct GpuExpertGroup {
    const uint8_t* w1_packed;
    const uint8_t* w1_scale;
    const uint8_t* w2_packed;
    const uint8_t* w2_scale;
    int32_t tok_offset;
    int32_t count;        // tokens in this group: 1..8, prompt chunks up to 64
};

void nc_mxfp4_w1_act_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    __nv_bfloat16* inter_out,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream, bool use_tc = false);

// The prompt path on RDNA4 (gfx12): tiled, register-only WMMA kernels with a reproducible (fixed-point) sum over a token's experts.
// nc_moe_tiled_supported: this device and these dimensions have them (NC_MOE_KERNEL=old keeps nc_mxfp4_experts_gpu_grouped).
// Groups hold at most 64 tasks and start at multiples of 16 (h_groups: the host copy, for cutting the groups into passes of at most
// scratch_tasks tasks); latent_tiled holds scratch_tasks x latent_dim, inter_scratch scratch_tasks x inter_dim values.  The sums go into
// accum_fixed [T, latent_dim], which the caller zeroes; nc_moe_accum_to_f32 converts them.  Returns the number of passes.
// The experts' MX scales must be 2^(e - 127) with 2 <= e <= 127: nc_moe_scales_ok.
bool nc_moe_tiled_supported(int latent_dim, int inter_dim);
bool nc_moe_scales_ok(const uint8_t* scales, size_t n);
int nc_mxfp4_experts_tiled(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, const GpuExpertGroup* h_groups, int n_groups,
                           const int32_t* d_group_tok_ids, const float* d_group_weights,
                           __nv_bfloat16* latent_tiled, __nv_bfloat16* inter_scratch, int scratch_tasks, long long* accum_fixed,
                           int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);
void nc_moe_accum_to_f32(const long long* accum_fixed, float* latent_accum, int64_t n, cudaStream_t stream);
// Its two parts that the kernels of nc_tile_kernels.cu share: the latents of the groups' tasks in tiles, and the end of the pass that starts at group a.
void nc_moe_gather_tiled(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups, const int32_t* d_group_tok_ids,
                         __nv_bfloat16* latent_tiled, int task0, int latent_dim, cudaStream_t stream);
inline int nc_moe_pass_end(const GpuExpertGroup* h_groups, int a, int n_groups, int scratch_tasks) {
    int b = a + 1;
    while (b < n_groups && ((h_groups[b].tok_offset + h_groups[b].count + 15) & ~15) - h_groups[a].tok_offset <= scratch_tasks) ++b;
    return b;
}
// Unit test: counts[0] = positive floats whose activation differs from the exact path's, counts[1] = those that take the exact path.
void nc_moe_activation_check(uint32_t* d_counts, float clamp_scale, cudaStream_t stream);

// ---- GGUF weights through the matrix cores (nc_tile_kernels.cu): matrices laid out by nc_tq_pack (nc_tile_quant.hpp), RDNA4 only ----
// No int8 activations and no rounded weights; sums over a token's experts in fixed point, so a result does not depend on the grouping, on the
// order or on where an expert was read from.  NC_IQ_KERNEL=int8 keeps the K-quant kernels below.
bool nc_tq_supported();
// Prompt passes: the interface of nc_mxfp4_experts_tiled.
int nc_tq_experts_tiled(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, const GpuExpertGroup* h_groups,
                        int n_groups, const int32_t* d_group_tok_ids, const float* d_group_weights, __nv_bfloat16* latent_tiled,
                        __nv_bfloat16* inter_scratch, int scratch_tasks, long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale,
                        cudaStream_t stream);
// Windows: groups of at most max_count <= 8 tokens, or the task packet of one token.  accum_fixed as above: zeroed by the caller.
void nc_tq_experts_groups(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups, int max_count,
                          const int32_t* d_group_tok_ids, const float* d_group_weights, __nv_bfloat16* inter_scratch, long long* accum_fixed,
                          int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);
void nc_tq_experts_packet(NcQuantType q1, NcQuantType q2, const __nv_bfloat16* latent_in, const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_w2_ptrs,
                          const int32_t* d_tok_idx, const float* d_weights, int n_tasks, __nv_bfloat16* inter_scratch, long long* accum_fixed,
                          int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);
// Decode windows of MXFP4 experts on the matrix cores (RDNA4): groups of at most max_count <= 8 tokens as nc_mxfp4_experts_gpu_grouped takes them,
// or the packet of one token, with sums in fixed point as above.  Scales as nc_moe_scales_ok wants them; dimensions as nc_moe_tiled_supported.
void nc_mx_experts_groups(const __nv_bfloat16* latent_in, const GpuExpertGroup* d_groups, int n_groups, int max_count, const int32_t* d_group_tok_ids,
                          const float* d_group_weights, __nv_bfloat16* inter_scratch, long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale,
                          cudaStream_t stream);
void nc_mx_experts_packet(const __nv_bfloat16* latent_in, const uint8_t* const* d_w1_ptrs, const uint8_t* const* d_s1_ptrs, const uint8_t* const* d_w2_ptrs,
                          const uint8_t* const* d_s2_ptrs, const int32_t* d_tok_idx, const float* d_weights, int n_tasks, __nv_bfloat16* inter_scratch,
                          long long* accum_fixed, int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream);
// Dense matrices (NcQuantType::TILED): C [M, N] = A [M, K] W^T for n matrices with one launch per type and 8 tokens (none may read another's output), and
// the BF16 matrix for a prompt GEMM.  Up to kTqGemvTokens tokens the products read less memory than unpacking the matrix writes, and they round no weight.
constexpr int kTqGemvTokens = 31;
struct NcTqGemv {
    const __nv_bfloat16* A;
    const NcLinearWeight* W;
    void* C;
    bool f32;   // C is float, else BF16
};
void nc_tq_gemv(const NcTqGemv* q, int n, int M, cudaStream_t stream);
inline void nc_tq_gemv(const __nv_bfloat16* A, const NcLinearWeight& W, __nv_bfloat16* C, int M, cudaStream_t stream) {
    const NcTqGemv q{A, &W, C, false};
    nc_tq_gemv(&q, 1, M, stream);
}
inline void nc_tq_gemv(const __nv_bfloat16* A, const NcLinearWeight& W, float* C, int M, cudaStream_t stream) {
    const NcTqGemv q{A, &W, C, true};
    nc_tq_gemv(&q, 1, M, stream);
}
void nc_tq_unpack_bf16(const NcLinearWeight& W, __nv_bfloat16* dst, cudaStream_t stream);

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre = nullptr);

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream);

// ---- Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + DP4A GEMV ----
struct NcBlockQ8_1_G64 {
    int8_t qs[64];
    float d;
    float s;
};

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream);

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream);

// Fast GPU argmax for greedy decoding
void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
// The greedy draft and how sure the head is of it: out[0] = the argmax (as nc_argmax_f32), out[1] = its softmax probability (fp32 bits).
// scratch: 3 x 32 floats.
void nc_draft_top1_f32(const float* logits, int V, int32_t* out, float* scratch, cudaStream_t stream);
void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream);
void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream);

// Asymmetric Peer Experts direct hardware signaling (mapped portable host flags, zero host sync)
void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream);

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev = nullptr,
                     uint64_t timeout_ns = 5000000000ULL,
                     uint32_t* d_timed_out = nullptr);

}  // namespace strata::nemochonk
