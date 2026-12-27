// engine/src/nemochonk/nc_engine.cu - Native Strata 1x/2x GPU Layer-Split + Shortcut MoE Overlap Engine
// Supports Mistral 5 NemoChonk-Nano-95B AND NemoChonk-Flash-422B (BF16 + FP8-E4M3 block-32 dense,
// MXFP4 + Strata S4_K/S3_K/S2_K routed experts, GDP, DSA MQA, Wide Residual, MTP).
#define NC_STB_IMPL
#include "nc_draft_policy.hpp"
#include "nc_engine.hpp"
#include "nc_elastic.hpp"
#include "nc_vision_gpu.hpp"
#include "nc_profile.hpp"
#include "nc_tile_quant.hpp"
#include "strata/spec/suffix_drafter.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <new>
#include <numeric>
#include <random>
#include <thread>
#include <type_traits>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <emmintrin.h>
#endif

namespace strata::nemochonk {

#define NC_CUDA_CHECK(call)                                                     \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            err = std::string("CUDA error at ") + __FILE__ + ":" +              \
                  std::to_string(__LINE__) + ": " + cudaGetErrorString(_e);     \
            return false;                                                       \
        }                                                                       \
    } while (0)

// The spin of a host waiting for a word in mapped memory (GpuCtx::mapped)
static inline void nc_cpu_pause() {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
    _mm_pause();
#endif
}

// Bytes a small-batch (M <= 6) nc_linear / nc_linear_f32 reads for W: the decode profiler divides them by the time (GB/s).
static inline uint64_t nc_prof_weight_bytes(const NcLinearWeight& W) {
    if (W.N <= 0 || W.K <= 0) return 0;
    const uint64_t nk = (uint64_t)W.N * (uint64_t)W.K;
    if (W.qtype == NcQuantType::BF16) return nk * 2u;
    if (W.qtype == NcQuantType::FP8_B32 || W.is_fp8) return nk + nk / 32u;
    if (W.qtype == NcQuantType::BF16_P12) return nk + nk / 2u;
    if (W.qtype == NcQuantType::TILED) return (uint64_t)W.N * nc_qtype_row_bytes(W.tile_type, W.K);
    return (uint64_t)nc_qtype_row_bytes(W.qtype, W.K) * (uint64_t)W.N;
}

static inline uint16_t host_f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

static inline float host_e4m3fn_roundtrip(float x) {
    if (x == 0.0f) return 0.0f;
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    uint32_t sign = u & 0x80000000u;
    float ax = (x < 0.0f) ? -x : x;
    if (ax >= 448.0f) {
        return sign ? -448.0f : 448.0f;
    }
    uint32_t au = u & 0x7FFFFFFFu;
    int exp_unbiased = (int)(au >> 23) - 127;
    if (exp_unbiased < -6) {
        float r = std::nearbyintf(ax * 512.0f) * (1.0f / 512.0f);
        return sign ? -r : r;
    }
    uint32_t lsb = (au >> 20) & 1u;
    au += 0x7FFFFu + lsb;
    au &= ~0xFFFFFu;
    uint32_t out_u = sign | au;
    float r = 0.0f;
    std::memcpy(&r, &out_u, sizeof(r));
    if (r > 448.0f) r = 448.0f;
    if (r < -448.0f) r = -448.0f;
    return r;
}

struct ExpertBytes {
    size_t w1_packed = 0; // 16-byte aligned slot stride for w1
    size_t w1_scale  = 0; // MXFP4 w1 scales (0 for K-quant)
    size_t w2_packed = 0; // 16-byte aligned slot stride for w2
    size_t w2_scale  = 0; // MXFP4 w2 scales (0 for K-quant)
    size_t raw_w1    = 0; // exact unpadded file bytes for w1
    size_t raw_w2    = 0; // exact unpadded file bytes for w2
    size_t total() const { return w1_packed + w1_scale + w2_packed + w2_scale; }
};

struct WideConnWeights {
    float* d_read_logit = nullptr;
    float* d_write_logit = nullptr;
    float* d_ret_logit = nullptr;
};

struct GdpWeights {
    int fused_in_mode = 0;     // 6 = [q,k,v,g,d,b], 5 = [q,k,g,d,b] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo_gate, w_decay, w_beta, wo;
    __nv_bfloat16* q_conv1d = nullptr;
    __nv_bfloat16* k_conv1d = nullptr;
    __nv_bfloat16* v_conv1d = nullptr;
    float*         A_log = nullptr;
    float*         dt_bias = nullptr;
    __nv_bfloat16* o_norm = nullptr;
};

struct DsaWeights {
    int fused_in_mode = 0;     // 5 = [q,k,v,ik,iw], 4 = [q,k,ik,iw] + separate wv, 0 = unfused
    NcLinearWeight w_fused_in;
    NcLinearWeight wq, wk, wv, wo;
    __nv_bfloat16* idx_q_norm_w = nullptr;
    __nv_bfloat16* idx_q_norm_b = nullptr;
    NcLinearWeight idx_wq_b, idx_wk, idx_w_proj;
    __nv_bfloat16* idx_k_norm_w = nullptr;
    __nv_bfloat16* idx_k_norm_b = nullptr;
};

struct DenseFfnWeights {
    NcLinearWeight w1, w2;
};

struct HostExpertSlice {
    ExpertFmt fmt = ExpertFmt::MXFP4;
    size_t w1_off = 0, s1_off = 0, w2_off = 0, s2_off = 0;
    size_t nbytes = 0;
};

// Experts the GPU cache, the staging area and the promotions handle one by one: a slot is a byte copy of the host slice.
inline bool nc_fmt_streams(ExpertFmt f) { return f == ExpertFmt::MXFP4 || f == ExpertFmt::TILED; }

struct MoeLayerWeights {
    float*         d_shortcut_read_logit = nullptr;
    __nv_bfloat16* shortcut_pre_norm = nullptr;
    NcLinearWeight gate;
    float*         router_biases = nullptr;
    NcLinearWeight down_proj, up_proj;
    __nv_bfloat16* latent_norm = nullptr;
    NcLinearWeight shared_w1, shared_w2;

    // Per-layer expert geometry & format (MXFP4, K-quant Q4_K/Q6_K/Q5_K/Q3_K/Q8_0, or Strata S_K!)
    ExpertBytes eb;
    bool is_kquant = false;
    bool tiled = false;                  // GGUF experts laid out for the matrix cores (ExpertFmt::TILED): the GPU runs them all, no CPU kernel reads them
    NcQuantType w1_qtype = NcQuantType::MXFP4_OCP;
    NcQuantType w2_qtype = NcQuantType::MXFP4_OCP;
    bool mx_cores = false;               // MXFP4 experts whose decode windows run on the matrix cores (nc_mx_experts_*)
    int w1_rows = 0, w2_rows = 0;        // tiled: rows of the two matrices (each has the other's rows as columns)
    std::string gguf_up_exps;
    std::string gguf_down_exps;
    const NcGgufDir* gguf_src = nullptr;

    // Variable-size contiguous host RAM arena holding experts (MXFP4, K-quant, or S4_K/S3_K/S2_K)
    std::unique_ptr<uint8_t[]> host_arena;
    size_t host_arena_bytes = 0;
    bool host_registered = false;        // host_arena page-locked (cudaHostRegister): prompt staging and promotion copies DMA from it
    std::string ckpt_prefix;
    std::vector<HostExpertSlice> slices; // size 512
    bool pinned_mxfp4_no_host = false;

    // GPU VRAM resident pool for MXFP4 or K-quant experts (a slot holds m.eb.total() bytes; see slot_stride)
    uint8_t* d_expert_pool = nullptr;
    int vram_slots = 0;
    size_t slot_stride = 0;              // bytes between consecutive slots: eb.total(), or (with --elastic) the layers'
                                         // slots interleaved, slot s of every layer side by side (GpuCtx::elastic_*)

    // Asymmetric Peer GPU VRAM resident pool (when --peer-device >= 0)
    uint8_t* d_peer_expert_pool = nullptr;
    int peer_vram_slots = 0;
    std::vector<int> peer_expert_to_slot;
    std::vector<int> peer_slot_to_expert;

    std::vector<int> expert_to_slot;
    std::vector<int> expert_to_stage;    // per expert: the staging slot that still holds it (GpuCtx::stage_tags), -1 = none
    std::vector<int> slot_to_expert;
    std::vector<uint64_t> slot_last_use;
    std::vector<uint32_t> expert_hits;
    std::vector<uint64_t> profile_hits;
    std::vector<float> prompt_share;     // per expert: its share of the layer's recent prompt lookups (stage_early)
    uint64_t lru_clock = 0;

    // Async g.copy_stream LRU promotion state (zero g.stream stall; batches up to 6 hot experts/prefill chunk!)
    static constexpr int MAX_PROMO_BATCH = 6;
    bool promo_in_flight = false;
    int  promo_count = 0;
    int  promo_cands[MAX_PROMO_BATCH] = {};
    int  promo_slots[MAX_PROMO_BATCH] = {};
    cudaEvent_t promo_ev = nullptr;

    // Ordering this relies on: a freed host slot is rewritten only by a later copy-back queued on the same copy_stream as
    // every staging copy that may still read it (prompt staging, window staging, promotions), so the stream's FIFO order
    // makes reuse safe - or by the synchronous copy-back of an elastic chunk return (elastic_copy_back), which runs after
    // drain_elastic_gpu has emptied both streams. Moving any of those copies to another stream needs an event between them.
    // (Promotions on a stream of their own behind such an event were measured 2026-12-21: plain decode 52.9 -> 50.7 tok/s,
    // the staging copies a layer waits for then share PCIe with the promotions. Kept on copy_stream.)
    // --host-experts exclusive: the host arena holds only the experts that are not in VRAM, in fixed-size host slots, plus
    // MAX_PROMO_BATCH spare ones (and, with --elastic, one per VRAM slot a growing KV can take back). A promotion copies its victim from the VRAM slot into a spare host slot before the
    // candidate overwrites the slot (both on copy_stream, in that order). The candidate keeps its host slot, which the CPU
    // may still read, until the batch commits; the commit frees it and gives the victim its new one. Until then the
    // victim is pending: no valid host copy yet (sync_and_dispatch_moe waits for the batch if the router picks it).
    bool exclusive_host = false;
    size_t host_stride = 0;               // bytes per host slot (eb.total() rounded up to 64)
    std::vector<int> expert_hslot;        // per expert: its host slot, -1 while it is in VRAM
    std::vector<int> free_hslots;         // spare host slots
    std::vector<uint8_t> host_pending;    // per expert: evicted by the batch in flight, its copy back not yet committed
    int  promo_victims[MAX_PROMO_BATCH] = {};   // the batch's evicted experts (-1: the slot was empty)
    int  promo_vhslots[MAX_PROMO_BATCH] = {};   // the host slots they are copied back into

    // An expert in VRAM has no host copy: its offsets point far outside the arena, so a stray read faults instead of
    // returning another expert's weights.
    static constexpr size_t kNoHostOff = size_t(1) << 60;
    void clear_hslot(int e) {
        expert_hslot[(size_t)e] = -1;
        auto& sl = slices[(size_t)e];
        sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = kNoHostOff;
    }
    void set_hslot(int e, int hs) {
        expert_hslot[(size_t)e] = hs;
        auto& sl = slices[(size_t)e];
        sl.w1_off = (size_t)hs * host_stride;
        sl.s1_off = sl.w1_off + eb.w1_packed;
        sl.w2_off = sl.s1_off + eb.w1_scale;
        sl.s2_off = sl.w2_off + eb.w2_packed;
    }

    // The copies of the batch in flight are complete (promo_ev): map the candidates and, in exclusive mode, move the
    // host slots. (Elastic shrinks drain and commit first, so a slot is never beyond vram_slots here; the check stays.)
    void commit_promo_batch() {
        for (int pi = 0; pi < promo_count; ++pi) {
            const int c = promo_cands[pi];
            const int sl = promo_slots[pi];
            const bool mapped = sl >= 0 && sl < vram_slots && c >= 0 && c < (int)expert_to_slot.size();
            if (mapped) {
                expert_to_slot[(size_t)c] = sl;
                slot_to_expert[(size_t)sl] = c;
                slot_last_use[(size_t)sl] = ++lru_clock;
            }
            if (exclusive_host) {
                // the victim's copy back landed whether or not its slot still exists; the candidate's host slot is freed
                // only when the candidate now lives in VRAM
                const int v = promo_victims[pi];
                if (v >= 0) {
                    set_hslot(v, promo_vhslots[pi]);
                    host_pending[(size_t)v] = 0;
                }
                if (mapped) {
                    free_hslots.push_back(expert_hslot[(size_t)c]);
                    clear_hslot(c);
                }
            }
        }
        promo_in_flight = false;
        promo_count = 0;
    }

    const uint8_t* host_w1_p(int e) const { return host_arena.get() + slices[(size_t)e].w1_off; }
    const uint8_t* host_w1_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s1_off) : nullptr; }
    const uint8_t* host_w2_p(int e) const { return host_arena.get() + slices[(size_t)e].w2_off; }
    const uint8_t* host_w2_s(int e) const { return slices[(size_t)e].fmt == ExpertFmt::MXFP4 ? (host_arena.get() + slices[(size_t)e].s2_off) : nullptr; }

    uint8_t* gpu_slot_base(int slot, const ExpertBytes& eb) const {
        return d_expert_pool + (size_t)slot * (slot_stride ? slot_stride : eb.total());
    }
    const uint8_t* gpu_w1_p(int slot, const ExpertBytes& eb) const { return gpu_slot_base(slot, eb); }
    const uint8_t* gpu_w1_s(int slot, const ExpertBytes& eb) const { return gpu_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* gpu_w2_p(int slot, const ExpertBytes& eb) const { return gpu_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* gpu_w2_s(int slot, const ExpertBytes& eb) const { return gpu_w2_p(slot, eb) + eb.w2_packed; }

    uint8_t* peer_slot_base(int slot, const ExpertBytes& eb) const { return d_peer_expert_pool + (size_t)slot * eb.total(); }
    const uint8_t* peer_w1_p(int slot, const ExpertBytes& eb) const { return peer_slot_base(slot, eb); }
    const uint8_t* peer_w1_s(int slot, const ExpertBytes& eb) const { return peer_w1_p(slot, eb) + eb.w1_packed; }
    const uint8_t* peer_w2_p(int slot, const ExpertBytes& eb) const { return peer_w1_s(slot, eb) + eb.w1_scale; }
    const uint8_t* peer_w2_s(int slot, const ExpertBytes& eb) const { return peer_w2_p(slot, eb) + eb.w2_packed; }
};

struct BlockWeights {
    int gpu_slot = 0;
    BlockSpec spec;

    __nv_bfloat16* attn_norm = nullptr;
    WideConnWeights attn_conn;
    GdpWeights gdp;
    DsaWeights dsa;

    __nv_bfloat16* ffn_norm = nullptr;
    WideConnWeights ffn_conn;
    DenseFfnWeights dense;
    MoeLayerWeights moe;
};

struct GdpState {
    __nv_bfloat16* q_conv = nullptr;
    __nv_bfloat16* k_conv = nullptr;
    __nv_bfloat16* v_conv = nullptr;
    float* ssm = nullptr;
    // Optional on-device history for zero-replay MTP verify rollback [4, ...]
    __nv_bfloat16* q_conv_hist = nullptr;
    __nv_bfloat16* k_conv_hist = nullptr;
    __nv_bfloat16* v_conv_hist = nullptr;
    float* ssm_hist = nullptr;
};

struct DsaCache {
    NcKvType kv_type = NcKvType::BF16;
    void* k_cache = nullptr;
    void* v_cache = nullptr;
    __nv_bfloat16* idx_k_cache = nullptr;
    NcVmmRange k_vmm;
    NcVmmRange v_vmm;
    NcVmmRange idx_vmm;
};

struct MtpWeights {
    bool loaded = false;
    int gpu_slot = 0;
    __nv_bfloat16* norm_e = nullptr;
    __nv_bfloat16* norm_h = nullptr;
    NcLinearWeight linear;
    __nv_bfloat16* attn_norm = nullptr;
    DsaWeights dsa;
    __nv_bfloat16* ffn_norm = nullptr;
    MoeLayerWeights moe;
    __nv_bfloat16* final_norm = nullptr;
    DsaCache cache;
    int pos = 0;
};

struct alignas(16) GpuTaskPacket {
    static constexpr int MAX_K = 16;
    const uint8_t* w1_ptrs[MAX_K];
    const uint8_t* s1_ptrs[MAX_K];
    const uint8_t* w2_ptrs[MAX_K];
    const uint8_t* s2_ptrs[MAX_K];
    int32_t        tok_idx[MAX_K];
    float          weights[MAX_K];
};

struct GpuCtx {
    static constexpr int PROMO_RING    = 8;
    static constexpr int TASK_PKT_RING = 32;
    static constexpr int CPU_OUT_RING  = 4;
    static constexpr int IDX_TILE      = 32;    // indexer query rows scored at once: a multiple of this, up to IDX_TILE_MAX
    static constexpr int IDX_TILE_MAX  = 128;
    int dev_id = 0;
    int sm_version = 80;
    bool has_bf16_tc = true;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaStream_t copy_stream = nullptr;
    cublasHandle_t cublas = nullptr;
    std::vector<void*> allocs;

    // Reusable scratch for FP8/K-quant prefill dequant (sm_80+) OR Turing sm_75 FP16 TC prefill fallback
    __nv_bfloat16* d_fp8_deq = nullptr;
    size_t         fp8_deq_elems = 0;
    // The packed matrices whose BF16 values d_fp8_deq holds now (Impl::linear): a prompt pass uses each for several chunks.
    struct Unpacked { const uint8_t* key; size_t off, elems; };
    std::vector<Unpacked> unpacked;
    size_t         unpacked_end = 0;
    uint8_t*       d_act_q8 = nullptr;       // decode Q8_1 activation image scratch (M<=4 DP4A)
    uint8_t*       d_moe_lat_q8 = nullptr;   // MoE latent Q8_1 activation scratch
    uint8_t*       d_moe_glat_q8 = nullptr;  // MoE grouped latent Q8_1 scratch (prefill)
    uint8_t*       d_moe_inter_q8 = nullptr; // MoE intermediate Q8_1 scratch
    size_t max_fp8_elems = 0;
    size_t max_deq_elems = 0;
    size_t max_linear_elems = 0;
    size_t max_linear_io = 0;

    // --prefill-experts gpu: VRAM staging for the experts a forward routes to but the cache does not hold.  Three users in turn:
    // prompt passes as a ring of groups (stage_ring); prompt chunks without passes from slot 0 up, one MoE layer at a time (the copies
    // of layer l+1 are issued after the host saw layer l+1's router event, which follows layer l's staged experts on `stream`); decode
    // windows as a cache of experts (stage_tags).  A change of user is safe: a window's first copy follows its first router word, which is
    // queued behind every earlier kernel, and a pass waits for a group's last use before it refills it.
    uint8_t*    d_stage_pool = nullptr;
    int         stage_slots = 0;
    size_t      stage_slot_bytes = 0;
    cudaEvent_t ev_stage = nullptr;

    // Pinned host staging ring for truly non-blocking PCIe H2D LRU promotions on copy_stream
    uint8_t*    h_promo_ring[PROMO_RING] = {};
    cudaEvent_t promo_ring_ev[PROMO_RING] = {};
    int         promo_ring_cur = 0;

    // Between prompts the staging area is a cache of what decode windows staged last: a window writes its missing experts round-robin
    // (stage_cursor), and one that is still there needs no copy.  A slot may be rewritten once the host has a later layer's router
    // word, so only the slots the current layer reads (stage_stamp == stage_clock) are skipped.  A prompt pass clears it.
    struct StageTag { MoeLayerWeights* m = nullptr; int e = -1; };
    std::vector<StageTag> stage_tags;
    std::vector<uint64_t> stage_stamp;
    uint64_t stage_clock = 0;
    int      stage_cursor = 0;
    void clear_stage_cache() {
        for (StageTag& t : stage_tags) {
            if (t.m) t.m->expert_to_stage[(size_t)t.e] = -1;
            t = StageTag{};
        }
    }
    // The staging slot that holds expert e of m, marked as read by the current layer; -1: none.
    bool stage_cache_on = true;   // NC_STAGE_CACHE=0: every window copies its missing experts anew
    int find_staged(const MoeLayerWeights& m, int e) {
        const int sl = (m.expert_to_stage.empty() || !stage_cache_on) ? -1 : m.expert_to_stage[(size_t)e];
        if (sl >= 0) stage_stamp[(size_t)sl] = stage_clock;
        return sl;
    }
    // A slot for expert e of m (its previous expert is forgotten); the caller copies the expert into it.  The current layer never reads
    // all slots (stage_window_ok), so the search ends.
    int take_stage_slot(MoeLayerWeights& m, int e) {
        while (stage_stamp[(size_t)stage_cursor] == stage_clock) stage_cursor = (stage_cursor + 1) % stage_slots;
        const int sl = stage_cursor;
        stage_cursor = (stage_cursor + 1) % stage_slots;
        StageTag& t = stage_tags[(size_t)sl];
        if (t.m) t.m->expert_to_stage[(size_t)t.e] = -1;
        t.m = &m; t.e = e;
        m.expert_to_stage[(size_t)e] = sl;
        stage_stamp[(size_t)sl] = stage_clock;
        return sl;
    }
    uint8_t* stage_base(int slot) const { return d_stage_pool + (size_t)slot * stage_slot_bytes; }

    // Prompt passes (Impl::run_prompt_blocks): up to super_tokens tokens = several chunks go through a layer before the next layer
    // starts, so an expert the cache lacks is copied once for all of them.  The staging area is a ring of STAGE_GROUPS groups of
    // stage_group_slots experts: copy_stream fills a group as soon as the kernels that read its previous content are done, the
    // compute stream waits only for the group it needs next.
    static constexpr int STAGE_GROUPS = 6;
    static constexpr int MIN_WINDOW_STAGE = 129;   // decode windows stage experts from this many slots on: more than one layer can read (8 x 16)
    static constexpr int PROMPT_MIN_T = 32;     // shorter forwards are windows (sync_and_dispatch_moe)
    struct StageGroup {
        cudaEvent_t copied = nullptr;   // on copy_stream: the group's experts have landed
        cudaEvent_t used = nullptr;     // on stream: the kernels that read them are done
        bool filled = false;            // copies queued, the kernels that read them not yet
        bool has_used = false;
    };
    StageGroup stage_ring[STAGE_GROUPS];
    int  stage_ring_head = 0;
    int  stage_group_slots = 0;
    int  super_tokens = 0;              // 0: no prompt passes (every forward takes the per-chunk path)

    float* d_streams = nullptr;
    __nv_bfloat16* d_emb_in = nullptr;
    __nv_bfloat16* d_normed = nullptr;
    __nv_bfloat16* d_shortcut = nullptr;
    __nv_bfloat16* d_mixer_out = nullptr;
    __nv_bfloat16* d_ffn_in = nullptr;
    __nv_bfloat16* d_ffn_out = nullptr;
    __nv_bfloat16* d_shared_out = nullptr;
    __nv_bfloat16* d_routed_out = nullptr;

    __nv_bfloat16* d_gdp_fused = nullptr;
    __nv_bfloat16* d_gdp_q = nullptr;
    __nv_bfloat16* d_gdp_k = nullptr;
    __nv_bfloat16* d_gdp_v = nullptr;
    __nv_bfloat16* d_gdp_q_c = nullptr;
    __nv_bfloat16* d_gdp_k_c = nullptr;
    __nv_bfloat16* d_gdp_v_c = nullptr;
    __nv_bfloat16* d_gdp_gate = nullptr;
    __nv_bfloat16* d_gdp_decay = nullptr;
    __nv_bfloat16* d_gdp_beta = nullptr;
    __nv_bfloat16* d_gdp_o = nullptr;
    __nv_bfloat16* d_gdp_onorm = nullptr;
    float*         d_gdp_scalars = nullptr;

    __nv_bfloat16* d_dsa_fused = nullptr;
    __nv_bfloat16* d_dsa_q = nullptr;
    __nv_bfloat16* d_dsa_k = nullptr;
    __nv_bfloat16* d_dsa_v = nullptr;
    __nv_bfloat16* d_dsa_o = nullptr;
    __nv_bfloat16* d_idx_qin = nullptr;
    __nv_bfloat16* d_idx_q = nullptr;
    __nv_bfloat16* d_idx_k = nullptr;
    __nv_bfloat16* d_idx_kn = nullptr;
    __nv_bfloat16* d_idx_w = nullptr;
    // Indexer scratch: what the DSA phase leaves of the arena.  Per query row the scores of every key plus nc_dsa_topk_cand_bytes, or
    // the candidate lists of nc_dsa_indexer_topk_filtered; as many rows at once as fit.
    float*         d_idx_scores = nullptr;
    size_t         idx_scratch_bytes = 0;
    int idx_tile_rows(int max_kv) const {
        const size_t rows = idx_scratch_bytes / ((size_t)max_kv * sizeof(float) + nc_dsa_topk_cand_bytes());
        return std::max(IDX_TILE, (int)std::min<size_t>(rows, IDX_TILE_MAX) / IDX_TILE * IDX_TILE);
    }
    uint32_t*      d_idx_topk_scratch = nullptr;
    int32_t*       d_idx_topk = nullptr;
    float*         d_attn_split_o = nullptr;
    float*         d_attn_split_ml = nullptr;

    __nv_bfloat16* d_dense_inter = nullptr;
    __nv_bfloat16* d_shared_inter = nullptr;
    float*         d_router_logits = nullptr;
    int32_t*       d_topk_ids = nullptr;
    float*         d_topk_wts = nullptr;
    __nv_bfloat16* d_latent_in = nullptr;
    float*         d_latent_in_f32 = nullptr;
    float*         d_latent_accum = nullptr;
    // Prompt chunks on the tiled expert kernels (nc_mxfp4_experts_tiled; null elsewhere): the fixed-point sums and the gathered
    // latents.  d_moe_inter and d_latent_tiled hold moe_scratch_tasks tasks; more groups than that run in several passes.
    long long*     d_latent_fixed = nullptr;
    __nv_bfloat16* d_latent_tiled = nullptr;
    int            moe_scratch_tasks = 0;
    float*         d_latent_cpu_in = nullptr;
    __nv_bfloat16* d_latent_normed = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;

    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t*        d_task_tok = nullptr;
    float*          d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;

    int32_t* h_topk_ids = nullptr;
    float*   h_topk_wts = nullptr;
    float*   h_latent_in = nullptr;
    float*   h_latent_cpu = nullptr;
    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float*   h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    // A prompt pass moves its lists with copy kernels (a memcpy would queue behind the staging copies on the DMA engine) through this
    // mapped, coherent memory: with the ordinary pinned buffers above neither side is sure to see the other's writes (hip_compat
    // host_alloc).  To the GPU: groups at 0, token ids at pass_tok_at, weights at pass_wt_at; to the host: the routers' output at
    // pass_router_at and, per chunk of the pass, a sequence word on a cache line of its own at pass_flag_at (queue_prompt_router).
    uint8_t* h_pass_lists = nullptr;
    uint8_t* d_pass_lists = nullptr;
    size_t   pass_tok_at = 0, pass_wt_at = 0, pass_router_at = 0, pass_flag_at = 0;
    unsigned int pass_seq = 0;

    // Event-pipelined MoE dispatch (zero GPU-idle stream syncs + single D2H router & 640B H2D task packet!)
    uint8_t*       d_router_d2h = nullptr;
    uint8_t*       h_router_d2h = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int            task_pkt_cur = 0;
    cudaEvent_t    ev_router = nullptr;
    cudaEvent_t    ev_h2d_groups = nullptr;
    bool           h2d_groups_pending = false;
    float*         h_latent_cpu_ring[CPU_OUT_RING] = {};
    cudaEvent_t    cpu_ring_ev[CPU_OUT_RING] = {};
    bool           cpu_ring_busy[CPU_OUT_RING] = {};
    int            cpu_ring_cur = 0;

    // --host-transfers mapped: the small per-layer transfers of forwards of up to MAPPED_MAX_T tokens (decode, MTP verify
    // windows and drafts) go through one mapped pinned host allocation (coherent on Windows, see hip_compat host_alloc),
    // moved by nc_copy_segments instead of cudaMemcpyAsync: the router's ids, weights and latent go out followed by a
    // sequence word the host polls (no D2H, no event); the expert task list, the CPU experts' output and the token
    // embeddings come in; the argmax ids go out at the end of a unit. A 3.2 KB memcpy costs ~100-110 us of the R9700's
    // timeline on Windows, the kernel ~3-5 us. Every region is rewritten by the host only after it has seen a later
    // router word (or the closing sync of a unit), and the kernel that read or wrote the region comes before that word
    // on the stream, so no region needs an event. Forwards of more than MAPPED_MAX_T tokens keep the copies (prompt chunks;
    // a short prompt or the last part of one goes through mapped memory like a decode window).
    static constexpr int MAPPED_MAX_T = 8;
    bool     mapped = false;
    uint8_t* h_map = nullptr;      // host view
    uint8_t* d_map = nullptr;      // device view of the same pages
    size_t   map_router = 0;       // ids at +0, weights at +map_router_wts, latent (f32) at +map_router_lat; T == 1: the d_router_d2h layout
    size_t   map_router_wts = 0, map_router_lat = 0;
    size_t   map_flag = 0;         // the sequence word (Impl::wait_word), on its own 64 bytes
    size_t   map_spec = 0;         // the sampling candidates of a verify window (d_spec)
    size_t   map_tasks = 0;        // T == 1: one GpuTaskPacket; T > 1: groups, then token ids at +map_tasks_tok, weights at +map_tasks_wt
    size_t   map_tasks_tok = 0, map_tasks_wt = 0;
    static constexpr size_t MAP_TASKS_STAGED = 1024;   // T == 1: the window-staging packet, after the hits' packet
    size_t   map_cpu = 0;          // the CPU experts' output (f32, T * latent)
    static constexpr int MAP_EMB_RING = 4;
    size_t   map_emb = 0;          // token embeddings (bf16, T * dim), MAP_EMB_RING regions of map_emb_bytes
    size_t   map_emb_bytes = 0;
    int      map_emb_cur = 0;
    size_t   map_ids = 0;          // argmax ids (up to 64)
    unsigned int map_seq = 0;
    // Windows HIP (ROCclr on PAL) hands queued work to the GPU from a per-stream queue thread, and only at a marker. A
    // marker with a waiting event (cudaStreamQuery, cudaEventQuery/Synchronize) also makes that thread wait for the whole
    // batch to finish, so the next batch cannot queue behind the running one (~150 us of GPU idle per MoE layer when the
    // router wait used cudaStreamQuery). cudaEventRecord on an event nobody waits for is a marker without that wait:
    // submit_queued() records ev_submit. Bits of NC_MAP_FLUSH, the extra submit points: 1 = after the GPU experts on a layer
    // with CPU experts, 2 = after the router's output, 4 = after the GPU experts always, 8 = after up_proj on a layer with
    // CPU experts, 16 = before the promotion memcpy (3.3 MB on the host).
    unsigned int map_flush = 0;
    cudaEvent_t  ev_submit = nullptr;   // recorded to submit, never queried or synchronized
    // Which transfers go through mapped memory (diagnostics, NC_MAP_PARTS): bits MAP_ROUTER, MAP_TASKS, MAP_CPU, MAP_EMB, MAP_IDS.
    static constexpr unsigned MAP_ROUTER = 1u, MAP_TASKS = 2u, MAP_CPU = 4u, MAP_EMB = 8u, MAP_IDS = 16u;
    unsigned int map_parts = 31u;
    uint8_t* hm(size_t off) const { return h_map + off; }
    uint8_t* dm(size_t off) const { return d_map + off; }
    bool use_map(int T, unsigned part) const { return mapped && T <= MAPPED_MAX_T && (map_parts & part) != 0u; }

    float*         d_readout_logit = nullptr;
    __nv_bfloat16* d_final_norm_w = nullptr;
    NcLinearWeight output_w;
    __nv_bfloat16* d_final_h = nullptr;
    __nv_bfloat16* d_saved_last_h = nullptr;
    __nv_bfloat16* d_mtp_concat = nullptr;
    __nv_bfloat16* d_mtp_x = nullptr;
    __nv_bfloat16* d_mtp_res = nullptr;
    float*         d_logits = nullptr;
    int32_t*       d_argmax_id = nullptr;
    float*         d_argmax_val = nullptr;
    int32_t*       d_cand_cnt = nullptr;
    float*         d_cand_val = nullptr;
    int32_t*       d_cand_id = nullptr;

    // MTP speculative sampling: the min_p candidates of every verify row, cut on the GPU (nc_filter_logits_f32) and read
    // back in one copy instead of a 1 MB logit row per position. Per row: count, maximum (argmax scratch: 64 floats),
    // up to SPEC_CANDS (logit, id) pairs (ids: + 64 for the argmax scratch).
    static constexpr int SPEC_ROWS = 8, SPEC_CANDS = 1024;
    static constexpr size_t SPEC_CNT = 0, SPEC_MAX = 256, SPEC_VAL = SPEC_MAX + (size_t)SPEC_ROWS * 64 * 4,
                            SPEC_ID = SPEC_VAL + (size_t)SPEC_ROWS * SPEC_CANDS * 4,
                            SPEC_BYTES = SPEC_ID + (size_t)SPEC_ROWS * (SPEC_CANDS + 64) * 4;
    uint8_t* d_spec = nullptr;
    uint8_t* h_spec = nullptr;   // pinned

    // Elastic VRAM (--elastic): per-GPU VMM expert pool & DSA KV tracking
    NcVmmRange elastic_exp_vmm;
    std::vector<MoeLayerWeights*> elastic_moes;
    std::vector<size_t> elastic_moe_off;
    std::vector<int> elastic_moe_max_slots;
    std::vector<DsaCache*> elastic_dsas;
    int kv_mapped_tokens = 0;
    // The expert pool is interleaved: row s holds slot s of every layer side by side, layer i's at elastic_moe_off[i] of the row (layers may
    // have experts of different sizes), so the chunks KV growth takes back from the end of the range cost every layer its top slots evenly
    // (the layers one after the other would cost the last layers all of theirs).
    size_t elastic_row = 0;             // bytes of a row: the layers' expert sizes together
    int elastic_floor_slots = 0;        // slots per layer left when the KV is mapped up to --ctx (host arenas size for it)
    uint64_t elastic_chunks_taken = 0;  // expert chunks the KV took, and the experts copied back for them (whole run)
    uint64_t elastic_copied_back = 0;

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all() {
        cudaSetDevice(dev_id);
        if (copy_stream) cudaStreamSynchronize(copy_stream);
        if (stream) cudaStreamSynchronize(stream);
        for (int i = 0; i < PROMO_RING; ++i) {
            if (promo_ring_ev[i]) { cudaEventDestroy(promo_ring_ev[i]); promo_ring_ev[i] = nullptr; }
            if (h_promo_ring[i])  { cudaFreeHost(h_promo_ring[i]); h_promo_ring[i] = nullptr; }
        }
        for (void* p : allocs) cudaFree(p);
        allocs.clear();
        elastic_exp_vmm.release();
        elastic_moes.clear();
        elastic_moe_off.clear();
        elastic_moe_max_slots.clear();
        elastic_dsas.clear();
        kv_mapped_tokens = 0;
        elastic_row = 0;
        elastic_floor_slots = 0;
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
        free_host(h_topk_ids); free_host(h_topk_wts);
        free_host(h_latent_in); free_host(h_latent_cpu);
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups);
        free_host(h_task_pkt);
        free_host(h_router_d2h);
        free_host(h_map);
        free_host(h_pass_lists);
        d_pass_lists = nullptr;
        d_map = nullptr;
        mapped = false;
        free_host(h_spec);
        d_spec = nullptr;   // freed with `allocs`
        if (ev_submit) { cudaEventDestroy(ev_submit); ev_submit = nullptr; }
        for (int i = 0; i < CPU_OUT_RING; ++i) {
            if (cpu_ring_ev[i]) { cudaEventDestroy(cpu_ring_ev[i]); cpu_ring_ev[i] = nullptr; }
            if (h_latent_cpu_ring[i]) { cudaFreeHost(h_latent_cpu_ring[i]); h_latent_cpu_ring[i] = nullptr; }
            cpu_ring_busy[i] = false;
        }
        if (ev_router) { cudaEventDestroy(ev_router); ev_router = nullptr; }
        if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
        for (StageGroup& sg : stage_ring) {
            if (sg.copied) cudaEventDestroy(sg.copied);
            if (sg.used) cudaEventDestroy(sg.used);
            sg = StageGroup{};
        }
        super_tokens = 0;
        d_latent_fixed = nullptr;
        h2d_groups_pending = false;
        if (ev_stage) { cudaEventDestroy(ev_stage); ev_stage = nullptr; }
        d_stage_pool = nullptr;   // freed with `allocs`
        stage_slots = 0;
        stage_slot_bytes = 0;
        if (cublas) { cublasDestroy(cublas); cublas = nullptr; }
        if (copy_stream) { cudaStreamDestroy(copy_stream); copy_stream = nullptr; }
        if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
    }
};

struct PeerCtx {
    static constexpr int RING = 4;
    static constexpr int TASK_PKT_RING = 32;
    int dev_id = -1;
    int sm_version = 80;
    std::string dev_name;
    cudaStream_t stream = nullptr;
    cudaEvent_t done_ev = nullptr;
    cudaEvent_t ev_h2d_groups = nullptr;
    bool h2d_groups_pending = false;
    std::vector<void*> allocs;

    __nv_bfloat16* d_latent_in = nullptr;
    __nv_bfloat16* d_moe_inter = nullptr;
    float* d_latent_accum = nullptr;
    uint8_t* d_moe_lat_q8 = nullptr;
    uint8_t* d_moe_glat_q8 = nullptr;
    uint8_t* d_moe_inter_q8 = nullptr;
    const uint8_t** d_w1_ptrs = nullptr;
    const uint8_t** d_s1_ptrs = nullptr;
    const uint8_t** d_w2_ptrs = nullptr;
    const uint8_t** d_s2_ptrs = nullptr;
    int32_t* d_task_tok = nullptr;
    float* d_task_wt = nullptr;
    GpuExpertGroup* d_groups = nullptr;
    GpuTaskPacket* d_task_pkt = nullptr;
    int* d_blocks_finished = nullptr;

    // Pinned staging rings for race-free pipelined peer dispatch
    __nv_bfloat16* h_latent_in_ring[RING] = {};
    cudaEvent_t    in_h2d_ev[RING] = {};
    bool           in_ring_busy[RING] = {};
    int            in_ring_cur = 0;

    const uint8_t** h_w1_ptrs = nullptr;
    const uint8_t** h_s1_ptrs = nullptr;
    const uint8_t** h_w2_ptrs = nullptr;
    const uint8_t** h_s2_ptrs = nullptr;
    int32_t* h_task_tok = nullptr;
    float* h_task_wt = nullptr;
    GpuExpertGroup* h_groups = nullptr;
    GpuTaskPacket* h_task_pkt = nullptr;
    int task_pkt_cur = 0;

    // Portable mapped host memory rings for zero-P2P direct hardware signaling
    float* h_latent_out_ring[RING] = {};
    float* d_latent_out_peer[RING] = {};
    float* d_latent_out_main[RING] = {};
    cudaEvent_t main_read_ev[RING] = {};
    bool out_ring_busy[RING] = {};
    int out_ring_cur = 0;

    volatile uint32_t* h_done_flag = nullptr;
    uint32_t* d_done_flag_peer = nullptr;
    uint32_t* d_done_flag_main = nullptr;
    uint32_t seq = 0;

    bool active() const { return dev_id >= 0; }

    template <typename T>
    T* dev_alloc(size_t count, std::string& err) {
        void* p = nullptr;
        cudaError_t e = cudaMalloc(&p, count * sizeof(T));
        if (e != cudaSuccess) {
            err = std::string("Peer cudaMalloc(") + std::to_string(count * sizeof(T) / (1024 * 1024)) +
                  " MiB) failed on GPU " + std::to_string(dev_id) + ": " + cudaGetErrorString(e);
            return nullptr;
        }
        allocs.push_back(p);
        return static_cast<T*>(p);
    }

    void free_all(int main_dev_id = 0) {
        if (dev_id >= 0) {
            cudaSetDevice(dev_id);
            if (stream) cudaStreamSynchronize(stream);
            for (int i = 0; i < RING; ++i) {
                if (in_h2d_ev[i]) { cudaEventDestroy(in_h2d_ev[i]); in_h2d_ev[i] = nullptr; }
                in_ring_busy[i] = false;
            }
            if (done_ev) { cudaEventDestroy(done_ev); done_ev = nullptr; }
            if (ev_h2d_groups) { cudaEventDestroy(ev_h2d_groups); ev_h2d_groups = nullptr; }
            h2d_groups_pending = false;
            for (void* p : allocs) cudaFree(p);
            allocs.clear();
            if (stream) { cudaStreamDestroy(stream); stream = nullptr; }
        }
        cudaSetDevice(main_dev_id);
        for (int i = 0; i < RING; ++i) {
            if (main_read_ev[i]) { cudaEventDestroy(main_read_ev[i]); main_read_ev[i] = nullptr; }
            out_ring_busy[i] = false;
        }
        auto free_host = [](auto*& p) { if (p) { cudaFreeHost((void*)p); p = nullptr; } };
        for (int i = 0; i < RING; ++i) {
            free_host(h_latent_in_ring[i]);
            free_host(h_latent_out_ring[i]);
            d_latent_out_peer[i] = nullptr;
            d_latent_out_main[i] = nullptr;
        }
        free_host(h_w1_ptrs); free_host(h_s1_ptrs);
        free_host(h_w2_ptrs); free_host(h_s2_ptrs);
        free_host(h_task_tok); free_host(h_task_wt);
        free_host(h_groups); free_host(h_task_pkt);
        free_host(h_done_flag);
        d_done_flag_peer = nullptr;
        d_done_flag_main = nullptr;
        seq = 0;
        dev_id = -1;
    }
};

struct NcEngine::Impl {
    NcProfiler prof;   // --profile N (nc_profile.hpp)
    // --window-stage N: in forwards of up to MAPPED_MAX_T tokens, a layer keeps its first N missing experts on the CPU and
    // copies the rest over PCIe into the staging slots for the GPU (-1: all on the CPU). Needs the staging area
    // (--prefill-experts gpu) and a page-locked arena.  Tiled experts all go
    // this way, page-locked or not: no CPU kernel reads them.
    int window_stage_keep = 2;
    int window_keep(const MoeLayerWeights& m) const { return m.tiled ? 0 : window_stage_keep; }
    bool window_stage_ok(const GpuCtx& g, const MoeLayerWeights& m, int T) const {
        return window_keep(m) >= 0 && T <= GpuCtx::MAPPED_MAX_T && g.d_stage_pool != nullptr && g.stage_slots >= GpuCtx::MIN_WINDOW_STAGE &&
               (m.host_registered || m.tiled) && !m.is_kquant && m.eb.total() <= g.stage_slot_bytes && !m.expert_to_stage.empty();
    }

    // Profiler marks by detail level (no-ops unless the running unit is traced at that level)
    void prof1(NcTag t) { prof.mark(NcProfiler::L1, t); }
    void prof2(NcTag t) { prof.mark(NcProfiler::L2, t); }
    void prof3(NcTag t, uint64_t bytes = 0) { prof.mark(NcProfiler::L3, t, bytes); }
    SafetensorsDir st;
    NcGgufDir gguf;
    NcGgufDir mtp_gguf;
    NcVisionEncoder vision;
    struct ReadAhead {   // brings the vision weights into the file cache after the load
        std::atomic<bool> stop{false};
        std::thread thread;
        void end() {
            stop.store(true);
            if (thread.joinable()) thread.join();
        }
        ~ReadAhead() { end(); }
    } vision_read_ahead;
    bool is_gguf = false;
    bool tile_gguf = false;                // GGUF weights go through the matrix cores (nc_tile_kernels.cu), not through the int8 K-quant kernels
    int  tile_linear_count = 0;
    bool has_mtp_gguf = false;
    std::string mtp_gguf_bpref;
    ExpertBytes eb;
    size_t max_eb_total = 0;
    std::vector<GpuCtx> gpus;
    std::vector<BlockWeights> blocks;
    std::vector<GdpState> gdp_states;
    std::vector<DsaCache> dsa_caches;
    MtpWeights mtp;

    std::unique_ptr<uint8_t[]> tok_emb_raw;
    NcQuantType tok_emb_qtype = NcQuantType::BF16;
    size_t tok_emb_row_bytes = 0;
    std::vector<float> tok_emb_f32_tmp;
    // Token embeddings on their way to the GPU: two pinned buffers in turn.  An upload is read whenever its stream gets there, so a buffer
    // is written again only after the event of its last upload (upload_embeddings).
    struct EmbStage {
        uint16_t* h = nullptr;
        std::vector<cudaEvent_t> ev;     // per GPU: the trunk uploads to the first, the MTP head may sit on the last
        std::vector<uint8_t> pending;
        void release() {
            if (h) cudaFreeHost(h);
            for (cudaEvent_t e : ev) if (e) cudaEventDestroy(e);
            *this = EmbStage{};
        }
    };
    EmbStage emb_stage[2];
    int      emb_cur = 0;
    uint16_t* next_emb_stage() {
        EmbStage& e = emb_stage[emb_cur ^= 1];
        for (size_t gi = 0; gi < e.ev.size(); ++gi) {
            if (e.pending[gi]) cudaEventSynchronize(e.ev[gi]);
            e.pending[gi] = 0;
        }
        return e.h;
    }
    float*    h_streams_bridge = nullptr;  // pinned
    bool p2p_ok = false;
    std::vector<bool> p2p_pair; // p2p_pair[gi] = true if GPU gi-1 <-> GPU gi supports peer access
    bool taps_dumped = false;
    bool record_gdp_hist = false;
    std::vector<float> h_spec_logits;      // one verify row of logits for MTP speculative sampling
    int fp8_linear_count = 0;
    int kquant_linear_count = 0;
    int kquant_expert_count = 0;
    int sk_expert_count = 0;
    std::string eprof_path;
    std::vector<uint64_t> eprof_counts; // [num_moe_layers * num_experts]

    static std::string resolve_eprof_path(const NcEngineOpts& opts) {
        if (opts.expert_profile == "off" || opts.expert_profile == "0" || opts.expert_profile == "none") return {};
        if (!opts.expert_profile.empty() && opts.expert_profile != "auto") return opts.expert_profile;
        std::error_code ec;
        if (std::filesystem::is_directory(opts.model_dir, ec)) {
            return (std::filesystem::path(opts.model_dir) / "nemochonk.eprof").string();
        }
        return opts.model_dir + ".eprof";
    }

    static bool read_eprof_file(const std::string& path, int n_layers, int n_exp, std::vector<uint64_t>& out) {
        if (path.empty()) return false;
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        char magic[8] = {};
        uint32_t nl = 0, ne = 0;
        f.read(magic, 8);
        f.read(reinterpret_cast<char*>(&nl), 4);
        f.read(reinterpret_cast<char*>(&ne), 4);
        if (!f || std::memcmp(magic, "NCEPROF1", 8) != 0 || (int)nl != n_layers || (int)ne != n_exp) return false;
        out.resize((size_t)n_layers * n_exp);
        f.read(reinterpret_cast<char*>(out.data()), (std::streamsize)(out.size() * sizeof(uint64_t)));
        return (bool)f;
    }

    static void write_eprof_file(const std::string& path, int n_layers, int n_exp, const std::vector<uint64_t>& data) {
        if (path.empty() || data.size() != (size_t)n_layers * n_exp) return;
        std::string tmp = path + ".tmp";
        {
            std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
            if (!f) return;
            const char magic[8] = {'N', 'C', 'E', 'P', 'R', 'O', 'F', '1'};
            uint32_t nl = (uint32_t)n_layers, ne = (uint32_t)n_exp;
            f.write(magic, 8);
            f.write(reinterpret_cast<const char*>(&nl), 4);
            f.write(reinterpret_cast<const char*>(&ne), 4);
            f.write(reinterpret_cast<const char*>(data.data()), (std::streamsize)(data.size() * sizeof(uint64_t)));
            if (!f) return;
        }
        std::error_code ec;
        std::filesystem::rename(tmp, path, ec);
        if (ec) std::filesystem::remove(tmp, ec);
    }

    struct GdpLayerSnap {
        std::vector<uint8_t> q_conv;
        std::vector<uint8_t> k_conv;
        std::vector<uint8_t> v_conv;
        std::vector<uint8_t> ssm;
    };
    struct PrefixCheckpoint {
        int pos = 0;
        int mtp_pos = 0;
        std::vector<int> tokens;
        std::vector<int> mtp_tokens;
        std::vector<GdpLayerSnap> gdp;
        std::vector<uint16_t> saved_last_h;
    };
    // ---- Elastic VRAM helpers (per-GPU VMM KV <-> MoE expert borrowing) ----
    static int64_t kv_chunks_for_bytes(int tokens, size_t row_bytes, uint64_t gran) {
        if (tokens <= 0 || gran == 0) return 0;
        const uint64_t bytes = (uint64_t)tokens * (uint64_t)row_bytes;
        return (int64_t)((bytes + gran - 1) / gran);
    }

    // The slots of elastic layer i that lie wholly inside the first mapped_b bytes of the expert range.
    static int elastic_slots_for(const GpuCtx& g, size_t i, uint64_t mapped_b) {
        return nc_elastic_slots(mapped_b, g.elastic_moe_off[i], g.elastic_moes[i]->eb.total(), g.elastic_row, g.elastic_moe_max_slots[i]);
    }

    // Exclusive host experts: before the range shrinks to mapped_b bytes, copy every expert in a slot that goes away
    // back to a free host slot (the streams are drained: drain_elastic_gpu). Synchronous; only when the KV grows.
    void elastic_copy_back(GpuCtx& g, uint64_t mapped_b) {
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            if (!mp->exclusive_host) continue;
            const int new_sl = elastic_slots_for(g, i, mapped_b);
            for (int sl = new_sl; sl < mp->vram_slots; ++sl) {
                const int e = mp->slot_to_expert[(size_t)sl];
                if (e < 0) continue;
                if (mp->free_hslots.empty()) {
                    std::fprintf(stderr, "[nc] FATAL: no free host slot for an expert leaving VRAM (%s, slot %d); the host "
                                 "arena was sized for %d VRAM slots\n", mp->ckpt_prefix.c_str(), sl, g.elastic_floor_slots);
                    std::abort();
                }
                const int hs = mp->free_hslots.back();
                mp->free_hslots.pop_back();
                uint8_t* dst = mp->host_arena.get() + (size_t)hs * mp->host_stride;
                const cudaError_t ce = cudaMemcpy(dst, mp->gpu_slot_base(sl, mp->eb), mp->eb.total(), cudaMemcpyDeviceToHost);
                if (ce != cudaSuccess) {
                    std::fprintf(stderr, "[nc] FATAL: an expert leaving VRAM could not be copied back (%s)\n", cudaGetErrorString(ce));
                    std::abort();
                }
                if (check_host_experts) check_copied_back(*mp, e, dst);
                mp->set_hslot(e, hs);
                ++g.elastic_copied_back;
            }
        }
    }

    static void sync_elastic_moe_slots(GpuCtx& g) {
        const uint64_t mapped_b = g.elastic_exp_vmm.mapped_bytes();
        for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
            MoeLayerWeights* mp = g.elastic_moes[i];
            const int new_sl = elastic_slots_for(g, i, mapped_b);
            if (new_sl < mp->vram_slots) {
                for (int s = new_sl; s < mp->vram_slots; ++s) {
                    const int e = mp->slot_to_expert[(size_t)s];
                    if (e >= 0) {
                        mp->expert_to_slot[(size_t)e] = -1;
                        mp->slot_to_expert[(size_t)s] = -1;
                    }
                    mp->slot_last_use[(size_t)s] = 0;
                }
            }
            mp->vram_slots = new_sl;
        }
    }

    uint64_t borrow_expert_chunk(GpuCtx& g, NcStats& stats) {
        const int64_t mapped_n = g.elastic_exp_vmm.mapped_prefix();
        if (mapped_n <= 0) return 0;
        elastic_copy_back(g, (uint64_t)(mapped_n - 1) * g.elastic_exp_vmm.granularity());
        const uint64_t h = g.elastic_exp_vmm.unmap(mapped_n - 1);
        if (h == 0) {
            // the copied-back experts would now own a host slot and a VRAM slot at once: the accounting is gone
            std::fprintf(stderr, "[nc] FATAL: an elastic expert chunk could not be unmapped after its experts were copied back\n");
            std::abort();
        }
        ++g.elastic_chunks_taken;
        sync_elastic_moe_slots(g);
        stats.elastic_borrows += 1;
        return h;
    }

    bool map_dsa_to_tokens(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, int tokens,
                                  NcStats* stats, std::string& err, uint64_t keep_free = 0) {
        const uint64_t gran = dc.k_vmm.granularity();
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        const int64_t ck = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t cv = kv_chunks_for_bytes(tokens, kv_row_b, gran);
        const int64_t ci = kv_chunks_for_bytes(tokens, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16), gran);
        // growing KV takes the expert pool's chunks first: free driver memory beyond the expert pool is the
        // --vram-reserve-gb headroom, which keeps Windows from failing allocations. With --vram-experts-gb the pool
        // leaves memory free for the KV (keep_free = the reserve): new memory first while more than that stays free.
        auto take_fn = [&]() -> uint64_t {
            if (keep_free > 0) {
                size_t free_b = 0, total_b = 0;
                if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && (uint64_t)free_b > keep_free + gran) {
                    const uint64_t h = nc_vmm_chunk_new(g.dev_id, gran);
                    if (h != 0) return h;
                }
            }
            if (stats && g.elastic_exp_vmm.mapped_prefix() > 0) {
                const uint64_t b = borrow_expert_chunk(g, *stats);
                if (b != 0) return b;
            }
            return nc_vmm_chunk_new(g.dev_id, gran);
        };
        if (!dc.k_vmm.map_range(0, ck, take_fn) ||
            !dc.v_vmm.map_range(0, cv, take_fn) ||
            !dc.idx_vmm.map_range(0, ci, take_fn)) {
            err = "Elastic KV out of VRAM on GPU " + std::to_string(g.dev_id) +
                  " at " + std::to_string(tokens) + " tokens";
            return false;
        }
        return true;
    }

    bool alloc_dsa_cache(GpuCtx& g, DsaCache& dc, const NcConfig& cfg, const NcEngineOpts& opts, std::string& err) {
        dc.kv_type = opts.kv_type;
        const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc.kv_type);
        if (!opts.elastic) {
            if (!(dc.k_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.v_cache     = g.dev_alloc<uint8_t>((size_t)opts.max_ctx * kv_row_b, err))) return false;
            if (!(dc.idx_k_cache = g.dev_alloc<__nv_bfloat16>((size_t)opts.max_ctx * cfg.dsa_head_dim, err))) return false;
            return true;
        }
        if (nc_vmm_granularity(g.dev_id) == 0) {
            err = "CUDA VMM (--elastic) is not supported on GPU " + std::to_string(g.dev_id);
            return false;
        }
        if (!dc.k_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.v_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * kv_row_b) ||
            !dc.idx_vmm.reserve(g.dev_id, (uint64_t)opts.max_ctx * cfg.dsa_head_dim * 2)) {
            err = "CUDA VMM reserve failed for DSA KV cache on GPU " + std::to_string(g.dev_id);
            return false;
        }
        dc.k_cache     = reinterpret_cast<void*>(dc.k_vmm.base());
        dc.v_cache     = reinterpret_cast<void*>(dc.v_vmm.base());
        dc.idx_k_cache = reinterpret_cast<__nv_bfloat16*>(dc.idx_vmm.base());
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        if (!map_dsa_to_tokens(g, dc, cfg, init_tok, nullptr, err)) return false;
        g.elastic_dsas.push_back(&dc);
        g.kv_mapped_tokens = std::max(g.kv_mapped_tokens, init_tok);
        return true;
    }

    // The GPU's streams idle and every promotion batch committed (through commit_promotions: NC_CHECK_HOST_EXPERTS
    // checks it): the elastic slots can change hands.
    void drain_elastic_gpu(GpuCtx& g) {
        cudaSetDevice(g.dev_id);
        cudaError_t e = cudaStreamSynchronize(g.stream);
        if (e == cudaSuccess && g.copy_stream) e = cudaStreamSynchronize(g.copy_stream);
        if (e != cudaSuccess) {
            // a promotion batch may not have landed: committing it would leave an expert's only copy as garbage
            std::fprintf(stderr, "[nc] FATAL: the streams failed before an elastic VRAM change (%s)\n", cudaGetErrorString(e));
            std::abort();
        }
        for (MoeLayerWeights* mp : g.elastic_moes) {
            if (mp->promo_in_flight) commit_promotions(*mp);
        }
    }

    bool ensure_kv_mapped(int need_tokens, const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats, std::string& err) {
        if (!opts.elastic) return true;
        const int step = std::max(1024, opts.kv_init_tokens);
        const int target = std::min(opts.max_ctx, ((need_tokens + step - 1) / step) * step);
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || target <= g.kv_mapped_tokens) continue;
            drain_elastic_gpu(g);
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t keep_free = (opts.vram_experts_cap_gib < 0.0) ? 0
                    : (uint64_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
                if (!map_dsa_to_tokens(g, *dc, cfg, target, &stats, err, keep_free)) return false;
            }
            g.kv_mapped_tokens = target;
        }
        return true;
    }

    void shrink_kv_to_init(const NcConfig& cfg, const NcEngineOpts& opts, NcStats& stats) {
        if (!opts.elastic) return;
        const int init_tok = std::min(opts.max_ctx, std::max(256, opts.kv_init_tokens));
        bool any_shrunk = false;
        for (auto& g : gpus) {
            if (g.elastic_dsas.empty() || g.kv_mapped_tokens <= init_tok) continue;
            any_shrunk = true;
            drain_elastic_gpu(g);
            std::vector<uint64_t> freed;
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gran = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg.head_dim, dc->kv_type);
                auto shrink_one = [&](NcVmmRange& r, size_t row_bytes) {
                    const int64_t keep = kv_chunks_for_bytes(init_tok, row_bytes, gran);
                    for (int64_t c = r.chunks() - 1; c >= keep; --c) {
                        uint64_t h = r.unmap(c);
                        if (h != 0) freed.push_back(h);
                    }
                };
                shrink_one(dc->k_vmm, kv_row_b);
                shrink_one(dc->v_vmm, kv_row_b);
                shrink_one(dc->idx_vmm, (size_t)cfg.dsa_head_dim * sizeof(__nv_bfloat16));
            }
            g.kv_mapped_tokens = init_tok;
            if (!freed.empty() && g.elastic_exp_vmm.chunks() > 0) {
                size_t fi = 0;
                const int64_t cur_mapped = g.elastic_exp_vmm.mapped_prefix();
                const int64_t want = std::min<int64_t>(g.elastic_exp_vmm.chunks(), cur_mapped + (int64_t)freed.size());
                g.elastic_exp_vmm.map_range(cur_mapped, want, [&]() -> uint64_t {
                    return (fi < freed.size()) ? freed[fi++] : 0;
                });
                for (; fi < freed.size(); ++fi) nc_vmm_chunk_free(freed[fi]);
                sync_elastic_moe_slots(g);
                stats.elastic_returns += (uint64_t)fi;
            } else {
                for (uint64_t h : freed) nc_vmm_chunk_free(h);
            }
        }
        if (any_shrunk) {
            if ((int)prefix_kv.kv_tokens.size() > init_tok) prefix_kv.kv_tokens.resize((size_t)init_tok);
            if ((int)prefix_kv.mtp_kv_tokens.size() > init_tok) prefix_kv.mtp_kv_tokens.resize((size_t)init_tok);
            checkpoints.erase(
                std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const PrefixCheckpoint& c) {
                    return c.pos > init_tok || c.mtp_pos > init_tok;
                }),
                checkpoints.end());
        }
    }

    static constexpr size_t kMaxCheckpoints = 4;
    std::vector<PrefixCheckpoint> checkpoints;
    NcPrefixKvTracker prefix_kv;
    std::unique_ptr<strata::spec::SuffixDrafter> suffix_drafter;
    size_t suffix_synced_len = 0;
    double mtp_accept_ema = 0.70;
    bool mtp_cost_on = false;   // --mtp-policy (resolved at load: cost on gfx12 unless set)
    int mtp_eff_depth = 3;
    int mtp_cooldown = 0;

    MtpDraftPolicy mtp_policy;   // --mtp-policy cost

    void sync_suffix_and_append(const std::vector<int>& committed, int pending_token) {
        if (!suffix_drafter) return;
        if (committed.size() < suffix_synced_len) {
            suffix_drafter->reset();
            suffix_synced_len = 0;
        }
        auto usable = [](int id) {
            return id >= 0 && id != TekkenTokenizer::ID_IMG && !nc_is_image_tag(id);
        };
        for (size_t i = suffix_synced_len; i < committed.size(); ++i) {
            if (usable(committed[i])) suffix_drafter->append((int32_t)committed[i]);
        }
        suffix_synced_len = committed.size();
        if (pending_token >= 0) {
            if (usable(pending_token)) suffix_drafter->append((int32_t)pending_token);
            suffix_synced_len += 1;
        }
    }

    void stage_token_embeddings(const int* ids, int T, int H, int V, uint16_t* dst_bf16,
                                const uint16_t* const* image_rows = nullptr) {
        if (tok_emb_qtype == NcQuantType::BF16) {
            auto rows = [&](int a, int b) {
                for (int t = a; t < b; ++t) {
                    uint16_t* out = dst_bf16 + (size_t)t * H;
                    if (image_rows && image_rows[t]) {
                        std::memcpy(out, image_rows[t], (size_t)H * 2);
                        continue;
                    }
                    int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                    std::memcpy(out, tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes, (size_t)H * 2);
                }
            };
            // a prompt pass: 75 MB, during which the GPU may have nothing to do
            const int n_thr = std::min(T / 1024, 4);
            std::vector<std::thread> helpers;
            for (int i = 1; i < n_thr; ++i) helpers.emplace_back(rows, (int)((int64_t)T * i / n_thr), (int)((int64_t)T * (i + 1) / n_thr));
            rows(0, n_thr > 1 ? T / n_thr : T);
            for (std::thread& h : helpers) h.join();
        } else {
            if ((int)tok_emb_f32_tmp.size() < H) tok_emb_f32_tmp.resize((size_t)H);
            for (int t = 0; t < T; ++t) {
                uint16_t* out = dst_bf16 + (size_t)t * H;
                if (image_rows && image_rows[t]) {
                    std::memcpy(out, image_rows[t], (size_t)H * 2);
                    continue;
                }
                int tid = (ids[t] >= 0 && ids[t] < V) ? ids[t] : 0;
                nc_dq::dequant_row_f32(tok_emb_qtype,
                                       tok_emb_raw.get() + (size_t)tid * tok_emb_row_bytes,
                                       tok_emb_f32_tmp.data(), H);
                for (int i = 0; i < H; ++i) out[i] = nc_dq::f32_to_bf16_rn(tok_emb_f32_tmp[(size_t)i]);
            }
        }
    }

    std::string pass_blocker;   // set while loading: why prompt passes (run_prompt_blocks) cannot be used with these experts

    // Reusable prefill expert buckets (zero per-layer heap allocs!)
    PeerCtx peer;
    bool peer_direct_signal = false;
    std::vector<std::vector<std::pair<int, float>>> gpu_buckets;
    std::vector<std::vector<std::pair<int, float>>> peer_buckets;
    std::vector<std::vector<std::pair<int, float>>> cpu_buckets;
    std::vector<int> staged_experts;   // per MoE layer of a prompt chunk: experts copied to the staging area, in slot order

    std::unique_ptr<CpuMxfp4Pool> cpu_pool;

    ~Impl() {
        for (EmbStage& e : emb_stage) e.release();
        if (h_streams_bridge) cudaFreeHost(h_streams_bridge);
    }

    void dump_f32_device(int gpu_slot, const float* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<float> buf(n);
        cudaMemcpy(buf.data(), d_ptr, n * sizeof(float), cudaMemcpyDeviceToHost);
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    // --dump-taps: the residual streams after the first blocks and the last one (of a prompt pass its last chunk, as embed.bin)
    void dump_block_streams(int gpu_slot, const float* d_streams, size_t n, int b, const std::string& dir) {
        if (b > 5 && b != (int)blocks.size() - 1) return;
        char name[32];
        std::snprintf(name, sizeof(name), "/block_%02d_streams.bin", b);
        dump_f32_device(gpu_slot, d_streams, n, dir + name);
    }

    void dump_bf16_as_f32_device(int gpu_slot, const __nv_bfloat16* d_ptr, size_t n, const std::string& path) {
        if (path.empty()) return;
        cudaSetDevice(gpus[gpu_slot].dev_id);
        cudaStreamSynchronize(gpus[gpu_slot].stream);
        std::vector<uint16_t> raw(n);
        cudaMemcpy(raw.data(), d_ptr, n * sizeof(uint16_t), cudaMemcpyDeviceToHost);
        std::vector<float> buf(n);
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = (uint32_t)raw[i] << 16;
            std::memcpy(&buf[i], &u, sizeof(float));
        }
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(buf.data()), (std::streamsize)(n * sizeof(float)));
    }

    bool upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        std::vector<uint16_t> tmp(elems);
        if (!st.read_bf16(name, tmp.data(), elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        std::vector<float> tmp;
        if (!st.read_as_f32(name, tmp, elems, err)) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    // Unified BF16 OR FP8-E4M3 block-32 Safetensors linear loader
    const TensorLoc* find_qscale_tensor(const std::string& weight_name) const {
        std::string base = weight_name;
        if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
            base = base.substr(0, base.size() - 7);
        }
        return st.find(base + ".qscale_weight");
    }

    // scales_out (optional): the tensor's block scales are appended (N x K/32 floats) when it has a qscale
    bool apply_qscale_if_present(const std::string& weight_name, int N, int K, uint16_t* w_bf16, std::string& err,
                                 std::vector<float>* scales_out = nullptr) {
        if ((K & 31) != 0) return true;
        const TensorLoc* sloc = find_qscale_tensor(weight_name);
        if (!sloc) return true;
        if (sloc->dtype != "F32") {
            err = weight_name + ": unsupported qscale_weight dtype " + sloc->dtype;
            return false;
        }
        const int blocks_per_row = K / 32;
        const size_t s_elems = (size_t)N * (size_t)blocks_per_row;
        std::vector<float> scales(s_elems);
        if (!st.read_into(*sloc, scales.data(), s_elems * sizeof(float), err)) return false;
        for (int r = 0; r < N; ++r) {
            const float* rs = scales.data() + (size_t)r * (size_t)blocks_per_row;
            uint16_t* rw = w_bf16 + (size_t)r * (size_t)K;
            for (int blk = 0; blk < blocks_per_row; ++blk) {
                const float s = rs[blk];
                if (s <= 0.0f) {
                    std::memset(rw + (size_t)blk * 32, 0, 32 * sizeof(uint16_t));
                    continue;
                }
                const float inv_s = 1.0f / s;
                for (int j = 0; j < 32; ++j) {
                    float w = host_bf16_to_f32(rw[(size_t)blk * 32 + (size_t)j]);
                    float q = host_e4m3fn_roundtrip(w * inv_s) * s;
                    rw[(size_t)blk * 32 + (size_t)j] = host_f32_to_bf16(q);
                }
            }
        }
        if (scales_out) scales_out->insert(scales_out->end(), scales.begin(), scales.end());
        return true;
    }

    // --dense-fp8 (default on): a dense matrix whose qscale'd BF16 values are exactly e4m3 x 2^k per block of 32 (true for
    // every qscale of the NemoChonk checkpoints: power-of-two scales) is stored as FP8_B32 - the same values in ~1.03 bytes
    // per weight instead of 2.  Prefill dequantizes it back to the identical BF16 for the same GEMM; decode reads the bytes
    // directly (k_fp8_block32_gemv_*: same weights, another fp32 summation order).
    // Returns 1 stored as FP8_B32, 0 not packable (keep BF16), -1 error (err set).
    bool pack_dense_fp8 = true;
    int dense_fp8_packed = 0, dense_fp8_kept = 0;
    size_t dense_fp8_saved_b = 0;
    int try_store_fp8_b32(GpuCtx& g, const uint16_t* w_bf16, const std::vector<float>& scales, int N, int K,
                          NcLinearWeight& out, bool track_prefill_deq, std::string& err) {
        const size_t wbytes = (size_t)N * (size_t)K;
        const size_t sbytes = (size_t)N * (size_t)(K / 32);
        if (!pack_dense_fp8 || (K & 31) != 0 || scales.size() != sbytes) return 0;
        std::vector<uint8_t> wq(wbytes), e8(sbytes);
        if (!nc_pack_fp8_b32_exact(w_bf16, scales.data(), N, K, wq.data(), e8.data())) {
            ++dense_fp8_kept;
            return 0;
        }
        out.qtype = NcQuantType::FP8_B32;
        out.is_fp8 = true;
        out.bf16 = nullptr;
        out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
        if (!out.fp8) return -1;
        out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
        if (!out.e8m0) return -1;
        NC_CUDA_CHECK(cudaMemcpy(out.fp8, wq.data(), wbytes, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8.data(), sbytes, cudaMemcpyHostToDevice));
        fp8_linear_count++;
        if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, wbytes);
        ++dense_fp8_packed;
        dense_fp8_saved_b += 2 * wbytes - wbytes - sbytes;
        return 1;
    }

    // The BF16 matrices that stay: stored in 12 bits per weight where that is lossless (NcQuantType::BF16_P12), else as they are.
    int dense_p12_packed = 0, dense_p12_kept = 0;
    size_t dense_p12_saved_b = 0;
    bool store_bf16(GpuCtx& g, const uint16_t* w_bf16, int N, int K, NcLinearWeight& out, bool track_prefill_deq, std::string& err) {
        const size_t elems = (size_t)N * (size_t)K;
        out.is_fp8 = false;
        NcP12Host p;
        if (nc_bf16_p12_supported() && nc_pack_bf16_p12(w_bf16, N, K, p)) {
            auto put = [&](const auto& host, auto*& dst) {
                using V = std::remove_const_t<std::remove_reference_t<decltype(*dst)>>;
                V* d = g.dev_alloc<V>(host.size(), err);
                if (!d) return false;
                dst = d;
                NC_CUDA_CHECK(cudaMemcpy(d, host.data(), host.size() * sizeof(V), cudaMemcpyHostToDevice));
                return true;
            };
            out.qtype = NcQuantType::BF16_P12;
            out.bf16 = nullptr;
            if (!put(p.sm, out.raw) || !put(p.dist, out.p12_dist) || !put(p.top, out.p12_top) || !put(p.row, out.p12_row) || !put(p.fix, out.p12_fix)) return false;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, elems);   // prompt GEMMs unpack it (d_fp8_deq)
            ++dense_p12_packed;
            dense_p12_saved_b += 2 * elems - p.bytes();
            return true;
        }
        ++dense_p12_kept;
        out.qtype = NcQuantType::BF16;
        out.bf16 = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!out.bf16) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.bf16, w_bf16, elems * sizeof(uint16_t), cudaMemcpyHostToDevice));
        return true;
    }

    bool upload_linear(GpuCtx& g, const std::string& weight_name, int N, int K, NcLinearWeight& out, std::string& err,
                       bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }
        const TensorLoc* loc = st.find(weight_name);
        if (!loc) { err = "missing linear weight: " + weight_name; return false; }

        if (loc->dtype == "BF16") {
            out.qtype = NcQuantType::BF16;
            out.is_fp8 = false;
            const size_t elems = (size_t)N * (size_t)K;
            std::vector<uint16_t> buf(elems);
            if (!st.read_bf16(weight_name, buf.data(), elems, err)) return false;
            if (find_qscale_tensor(weight_name)) {
                std::vector<float> scales;
                if (!apply_qscale_if_present(weight_name, N, K, buf.data(), err, &scales)) return false;
                const int fp8 = try_store_fp8_b32(g, buf.data(), scales, N, K, out, track_prefill_deq, err);
                if (fp8 != 0) return fp8 > 0;
            }
            return store_bf16(g, buf.data(), N, K, out, track_prefill_deq, err);
        } else if (loc->dtype == "F8_E4M3" || loc->dtype == "U8") {
            out.qtype = NcQuantType::FP8_B32;
            out.is_fp8 = true;
            fp8_linear_count++;
            if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * K);
            const size_t wbytes = (size_t)N * K;
            const size_t sbytes = (size_t)N * (size_t)(K / 32);

            std::vector<uint8_t> wbuf(wbytes);
            if (!st.read_into(*loc, wbuf.data(), wbytes, err)) return false;
            out.fp8 = g.dev_alloc<uint8_t>(wbytes, err);
            if (!out.fp8) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8, wbuf.data(), wbytes, cudaMemcpyHostToDevice));

            // Find companion block-32 scale (.qscale_weight or .weight_scale in U8 UE8M0 or F32)
            std::string base = weight_name;
            if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                base = base.substr(0, base.size() - 7);
            }
            const TensorLoc* sloc = st.find(base + ".qscale_weight");
            if (!sloc) sloc = st.find(base + ".weight_scale");
            if (!sloc) sloc = st.find(base + ".weight_scale_inv");
            if (!sloc) { err = "FP8 weight missing scale tensor: " + weight_name; return false; }

            std::vector<uint8_t> e8m0(sbytes);
            if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                if (!st.read_into(*sloc, e8m0.data(), sbytes, err)) return false;
            } else if (sloc->dtype == "F32") {
                std::vector<float> sf32(sbytes);
                if (!st.read_into(*sloc, sf32.data(), sbytes * 4, err)) return false;
                for (size_t i = 0; i < sbytes; ++i) {
                    uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                    e8m0[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                }
            } else {
                err = "unsupported FP8 scale dtype: " + sloc->dtype;
                return false;
            }
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, e8m0.data(), sbytes, cudaMemcpyHostToDevice));
            return true;
        }
        err = weight_name + ": unsupported linear weight dtype " + loc->dtype;
        return false;
    }

    // Stack multiple same-K linear matrices vertically into ONE contiguous GPU matrix (reads x_in ONCE, 1 launch!)
    bool try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                   int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const TensorLoc* loc0 = st.find(items[0].first);
        if (!loc0) { err = "missing linear weight: " + items[0].first; return false; }
        const bool is_bf16 = (loc0->dtype == "BF16");
        const bool is_fp8  = (loc0->dtype == "F8_E4M3" || loc0->dtype == "U8");
        if (!is_bf16 && !is_fp8) return true;

        int total_N = 0;
        for (const auto& it : items) {
            const TensorLoc* l = st.find(it.first);
            if (!l) { err = "missing linear weight: " + it.first; return false; }
            if (is_bf16 && l->dtype != "BF16") return true;
            if (is_fp8 && l->dtype != "F8_E4M3" && l->dtype != "U8") return true;
            total_N += it.second;
        }

        out = NcLinearWeight{};
        out.N = total_N;
        out.K = K;
        out.qtype = is_fp8 ? NcQuantType::FP8_B32 : NcQuantType::BF16;
        out.is_fp8 = is_fp8;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (is_bf16) {
            std::vector<uint16_t> buf((size_t)total_N * (size_t)K);
            std::vector<float> scales;
            bool all_scaled = (K & 31) == 0;
            size_t row_off = 0;
            for (const auto& it : items) {
                size_t elems = (size_t)it.second * (size_t)K;
                uint16_t* dst = buf.data() + row_off * (size_t)K;
                if (!st.read_bf16(it.first, dst, elems, err)) return false;
                const size_t had = scales.size();
                if (!apply_qscale_if_present(it.first, it.second, K, dst, err, &scales)) return false;
                all_scaled = all_scaled && scales.size() == had + (size_t)it.second * (size_t)(K / 32);
                row_off += (size_t)it.second;
            }
            const int fp8 = all_scaled ? try_store_fp8_b32(g, buf.data(), scales, total_N, K, out, true, err) : 0;
            if (fp8 < 0) return false;
            if (!all_scaled && pack_dense_fp8 && !scales.empty()) ++dense_fp8_kept;   // some parts unscaled: whole stack BF16
            if (fp8 > 0) {
                stacked = true;
                return true;
            }
            stacked = store_bf16(g, buf.data(), total_N, K, out, true, err);
            return stacked;
        } else {
            fp8_linear_count += (int)items.size();
            g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)total_N * (size_t)K);
            const size_t wbytes = (size_t)total_N * (size_t)K;
            const size_t sbytes = (size_t)total_N * (size_t)(K / 32);
            std::vector<uint8_t> wbuf(wbytes);
            std::vector<uint8_t> sbuf(sbytes);
            size_t row_off = 0;
            for (const auto& it : items) {
                const TensorLoc* l = st.find(it.first);
                size_t wb = (size_t)it.second * (size_t)K;
                size_t sb = (size_t)it.second * (size_t)(K / 32);
                if (!st.read_into(*l, wbuf.data() + row_off * (size_t)K, wb, err)) return false;
                std::string base = it.first;
                if (base.size() >= 7 && base.compare(base.size() - 7, 7, ".weight") == 0) {
                    base = base.substr(0, base.size() - 7);
                }
                const TensorLoc* sloc = st.find(base + ".qscale_weight");
                if (!sloc) sloc = st.find(base + ".weight_scale");
                if (!sloc) sloc = st.find(base + ".weight_scale_inv");
                if (!sloc) { err = "FP8 weight missing scale tensor: " + it.first; return false; }
                uint8_t* sdst = sbuf.data() + row_off * (size_t)(K / 32);
                if (sloc->dtype == "U8" || sloc->dtype == "F8_E8M0") {
                    if (!st.read_into(*sloc, sdst, sb, err)) return false;
                } else if (sloc->dtype == "F32") {
                    std::vector<float> sf32(sb);
                    if (!st.read_into(*sloc, sf32.data(), sb * 4, err)) return false;
                    for (size_t i = 0; i < sb; ++i) {
                        uint32_t bits; std::memcpy(&bits, &sf32[i], 4);
                        sdst[i] = (sf32[i] <= 0.0f) ? 0 : (uint8_t)((bits >> 23) & 0xFFu);
                    }
                } else {
                    err = "unsupported FP8 scale dtype: " + sloc->dtype;
                    return false;
                }
                row_off += (size_t)it.second;
            }
            out.fp8  = g.dev_alloc<uint8_t>(wbytes, err);
            out.e8m0 = g.dev_alloc<uint8_t>(sbytes, err);
            if (!out.fp8 || !out.e8m0) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.fp8,  wbuf.data(), wbytes, cudaMemcpyHostToDevice));
            NC_CUDA_CHECK(cudaMemcpy(out.e8m0, sbuf.data(), sbytes, cudaMemcpyHostToDevice));
            stacked = true;
            return true;
        }
    }

    // Whether every GDP layer's six input projections will be one matrix (try_upload_linear_stacked: safetensors, one dtype per layer).
    bool gdp_inputs_fuse(const NcConfig& cfg) const {
        if (is_gguf) return false;
        for (int b = 0; b < cfg.num_blocks(); ++b) {
            if (cfg.blocks[(size_t)b].mixer != MixerKind::GDP) continue;
            std::string dtype;
            for (const char* part : {"wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"}) {
                const TensorLoc* l = st.find("layers." + std::to_string(cfg.blocks[(size_t)b].mixer_sublayer) + ".attention." + part + ".weight");
                if (!l || (!dtype.empty() && l->dtype != dtype)) return false;
                dtype = l->dtype;
            }
            if (dtype != "BF16" && dtype != "F8_E4M3" && dtype != "U8") return false;
        }
        return true;
    }

    bool load_wide_conn(GpuCtx& g, const std::string& prefix, WideConnWeights& w, std::string& err) {
        if (!upload_f32(g, prefix + ".reader.read_logit", 3, w.d_read_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.write_logit", 3, w.d_write_logit, err)) return false;
        if (!upload_f32(g, prefix + ".writer.discount.retention_logit", 3, w.d_ret_logit, err)) return false;
        return true;
    }

    bool load_dsa(GpuCtx& g, const std::string& prefix, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;

        std::vector<std::pair<std::string, int>> fused_items = {
            {prefix + ".wq.weight", q_dim},
            {prefix + ".wk.weight", kv_dim},
            {prefix + ".wv.weight", kv_dim},
            {prefix + ".indexer.wk.weight", idx_k_dim},
            {prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads},
        };
        bool stacked = false;
        if (!try_upload_linear_stacked(g, fused_items, H, d.w_fused_in, stacked, err)) return false;
        d.fused_in_mode = stacked ? 5 : 0;
        if (!stacked) {
            if (!upload_linear(g, prefix + ".wq.weight", q_dim, H, d.wq, err)) return false;
            if (!upload_linear(g, prefix + ".wk.weight", kv_dim, H, d.wk, err)) return false;
            if (!upload_linear(g, prefix + ".wv.weight", kv_dim, H, d.wv, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.wk.weight", idx_k_dim, H, d.idx_wk, err)) return false;
            if (!upload_linear(g, prefix + ".indexer.weights_proj.weight", cfg.dsa_n_heads, H, d.idx_w_proj, err)) return false;
        }
        if (!upload_linear(g, prefix + ".wo.weight", H, q_dim, d.wo, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.weight", H, d.idx_q_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.q_input_norm.bias", H, d.idx_q_norm_b, err)) return false;
        if (!upload_linear(g, prefix + ".indexer.wq_b.weight", idx_q_dim, H, d.idx_wq_b, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.weight", idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!upload_bf16(g, prefix + ".indexer.k_norm.bias", idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }

    bool load_moe_dense_only(GpuCtx& g, const std::string& prefix, const NcConfig& cfg,
                             bool has_wide_shortcut, MoeLayerWeights& m, std::string& err) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;
        m.eb = eb;
        m.is_kquant = false;
        m.w1_qtype = NcQuantType::MXFP4_OCP;
        m.w2_qtype = NcQuantType::MXFP4_OCP;
        m.ckpt_prefix = prefix;

        if (has_wide_shortcut) {
            if (!upload_f32(g, prefix + ".shortcut_moe_reader.read_logit", 3, m.d_shortcut_read_logit, err)) return false;
        }
        if (st.find(prefix + ".shortcut_moe_pre_norm.weight")) {
            if (!upload_bf16(g, prefix + ".shortcut_moe_pre_norm.weight", H, m.shortcut_pre_norm, err)) return false;
        }
        if (!upload_linear(g, prefix + ".gate.weight", E, H, m.gate, err)) return false;
        if (cfg.use_load_balancing_bias) {
            if (!upload_f32(g, prefix + ".router_biases", E, m.router_biases, err)) return false;
        }
        if (!upload_linear(g, prefix + ".routed_expert_down_proj.weight", L, H, m.down_proj, err)) return false;
        if (!upload_bf16(g, prefix + ".routed_expert_norm.weight", L, m.latent_norm, err)) return false;
        if (!upload_linear(g, prefix + ".routed_expert_up_proj.weight", H, L, m.up_proj, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w1.weight", I, H, m.shared_w1, err)) return false;
        if (!upload_linear(g, prefix + ".shared_experts.w2.weight", H, I, m.shared_w2, err)) return false;

        m.slices.resize((size_t)E);
        for (int e = 0; e < E; ++e) {
            std::string ep = prefix + ".experts." + std::to_string(e);
            auto& sl = m.slices[(size_t)e];
            if (st.find(ep + ".w1.weight")) {
                sl.fmt = ExpertFmt::MXFP4;
                sl.nbytes = eb.total();
            } else {
                strata::quant::sk::SkCode sc = strata::quant::sk::SkCode::S3_K;
                if (st.find(ep + ".w1.s4k"))      { sl.fmt = ExpertFmt::S4_K; sc = strata::quant::sk::SkCode::S4_K; }
                else if (st.find(ep + ".w1.s3k")) { sl.fmt = ExpertFmt::S3_K; sc = strata::quant::sk::SkCode::S3_K; }
                else if (st.find(ep + ".w1.s2k")) { sl.fmt = ExpertFmt::S2_K; sc = strata::quant::sk::SkCode::S2_K; }
                else { err = "missing expert weights for " + ep; return false; }
                sk_expert_count++;
                size_t sb = strata::quant::sk::superblock_bytes(sc);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * sb;
                size_t w2b = (size_t)L * (size_t)(I / strata::quant::sk::QK_S) * sb;
                sl.nbytes = w1b + w2b;
            }
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    // Zero-duplication placed expert loader:
    // - If ALL MXFP4 experts fit in VRAM (`slots >= mxfp4_count`) OR static mode (`promote_thresh == 0`),
    //   VRAM-pinned MXFP4 experts are streamed straight to VRAM with ZERO duplicate host RAM copy!
    //   (Saves 22+ GiB DDR4 RAM on large mixed-precision MoE checkpoints and 35+ GiB on Nano-95B static!)
    // - Non-VRAM experts (and all MXFP4 experts when dynamic LRU eviction can occur) live in `m.host_arena`.
    bool load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                 int slots, int promote_thresh, bool exclusive_ok, std::string& err,
                                 PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                 const uint64_t* hot_counts = nullptr, int host_floor_slots = -1) {
        const int E = cfg.num_experts;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const ExpertBytes& eb = m.eb;
        std::vector<int> vram_ids;            // the experts VRAM can hold (nc_fmt_streams), hottest first
        vram_ids.reserve((size_t)E);
        for (int e = 0; e < E; ++e) {
            if (nc_fmt_streams(m.slices[(size_t)e].fmt)) vram_ids.push_back(e);
        }
        if (hot_counts) {
            std::stable_sort(vram_ids.begin(), vram_ids.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }

        m.vram_slots = std::min(slots, (int)vram_ids.size());
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, (int)vram_ids.size() - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        // Permanently pinned if either ALL MXFP4 experts fit in GPU0+Peer VRAM or LRU promotion is disabled (unless elastic!)
        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= (int)vram_ids.size()) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;
        // --host-experts exclusive (MoeLayerWeights::exclusive_host): only with promotions, one GPU, experts of one size and
        // streamable format in the layer; with --elastic the slots the KV takes are copied back (elastic_copy_back) into the
        // host slots kept for the floor of slots left when the KV is mapped up to --ctx (host_floor_slots)
        const bool elastic = g.elastic_exp_vmm.chunks() > 0;
        m.exclusive_host = exclusive_ok && !skip_host_for_vram && promote_thresh > 0 && m.vram_slots > 0 &&
                           m.peer_vram_slots == 0 && (int)vram_ids.size() == E;
        const int floor_slots = (elastic && host_floor_slots >= 0) ? std::min(host_floor_slots, m.vram_slots) : m.vram_slots;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(vram_ids, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;
        // the experts that get no host copy: on a peer GPU, or in VRAM when nothing can evict them or eviction copies back
        const bool vram_no_host = skip_host_for_vram || m.exclusive_host;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        // Size host RAM arena ONLY for experts that need a host copy!
        size_t cur_off = 0;
        if (m.exclusive_host) {
            // fixed-size host slots: the experts not in VRAM, then the spare ones promotions copy their victims into
            m.host_stride = (eb.total() + 63u) & ~size_t(63);
            m.expert_hslot.assign((size_t)E, -1);
            m.host_pending.assign((size_t)E, 0);
            m.free_hslots.clear();
            int hs = 0;
            for (int e = 0; e < E; ++e) {
                if (in_vram[(size_t)e]) m.clear_hslot(e);
                else m.set_hslot(e, hs++);
            }
            // spare: one promotion batch, plus the VRAM slots an elastic pool can give back to the KV
            const int spare = MoeLayerWeights::MAX_PROMO_BATCH + (m.vram_slots - floor_slots);
            for (int i = 0; i < spare; ++i) m.free_hslots.push_back(hs++);
            cur_off = (size_t)hs * m.host_stride;
        }
        for (int e = 0; e < E && !m.exclusive_host; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            if (nc_fmt_streams(sl.fmt)) {
                sl.w1_off = cur_off;
                sl.s1_off = sl.w1_off + eb.w1_packed;
                sl.w2_off = sl.s1_off + eb.w1_scale;
                sl.s2_off = sl.w2_off + eb.w2_packed;
            } else {
                auto sc = (sl.fmt == ExpertFmt::S4_K) ? strata::quant::sk::SkCode::S4_K
                        : (sl.fmt == ExpertFmt::S3_K ? strata::quant::sk::SkCode::S3_K : strata::quant::sk::SkCode::S2_K);
                size_t w1b = (size_t)I * (size_t)(L / strata::quant::sk::QK_S) * strata::quant::sk::superblock_bytes(sc);
                sl.w1_off = cur_off;
                sl.w2_off = cur_off + w1b;
            }
            cur_off = (cur_off + sl.nbytes + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) {
            // up to ~1.6 GiB per MoE layer (all its experts; less with exclusive host experts): when the OS cannot commit
            // it, say so instead of letting std::bad_alloc end the process
            m.host_arena.reset(new (std::nothrow) uint8_t[cur_off]);
            if (!m.host_arena) {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "not enough host RAM for the experts of %s: %.2f GiB more could not be allocated "
                              "(close other models)", m.ckpt_prefix.c_str(),
                              (double)cur_off / (1024.0 * 1024.0 * 1024.0));
                err = msg;
                return false;
            }
        }

        // Load host-resident experts in parallel
        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        std::vector<std::string> terrs((size_t)n_thr);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_thr);
        std::atomic<bool> scales_ok{(int)vram_ids.size() == E};
        auto read_expert = [&](int e, uint8_t* dst, std::string& lerr) {   // in the slot layout; prompt passes depend on the MX scales' range
            if (!read_expert_from_ckpt(m, e, dst, lerr)) return false;
            const uint8_t *s1 = dst + eb.w1_packed, *s2 = s1 + eb.w1_scale + eb.w2_packed;
            if (!m.tiled && (!nc_moe_scales_ok(s1, eb.w1_scale) || !nc_moe_scales_ok(s2, eb.w2_scale))) scales_ok = false;
            return true;
        };
        for (int t = 0; t < n_thr; ++t) {
            threads.emplace_back([&, t]() {
                for (int e = t; e < E; e += n_thr) {
                    if (in_peer[(size_t)e] || (in_vram[(size_t)e] && vram_no_host)) continue;
                    std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
                    const auto& sl = m.slices[(size_t)e];
                    std::string lerr;
                    if (nc_fmt_streams(sl.fmt)) {
                        if (!read_expert(e, m.host_arena.get() + sl.w1_off, lerr)) { terrs[(size_t)t] = lerr; return; }
                    } else {
                        const char* suf = (sl.fmt == ExpertFmt::S4_K) ? ".s4k" : (sl.fmt == ExpertFmt::S3_K ? ".s3k" : ".s2k");
                        size_t w1b = sl.w2_off - sl.w1_off;
                        size_t w2b = sl.nbytes - w1b;
                        if (!st.read_named_raw(ep + ".w1" + suf, m.host_arena.get() + sl.w1_off, w1b, lerr) ||
                            !st.read_named_raw(ep + ".w2" + suf, m.host_arena.get() + sl.w2_off, w2b, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }

        // Upload VRAM-resident MXFP4 experts (either from host_arena or directly via tiny staging buffer!)
        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!vram_no_host) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, eb), m.host_w1_p(e), eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                // Parallel disk read in small 16-expert batches -> H2D -> drop staging buffer (0 permanent RAM!)
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            std::string lerr;
                            if (!read_expert(m.slot_to_expert[(size_t)(s0 + j)], stage.data() + (size_t)j * eb.total(), lerr)) berrs[(size_t)j] = lerr;
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    if (m.slot_stride == 0 || m.slot_stride == eb.total()) {
                        NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, eb), stage.data(),
                                                 (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
                    } else {
                        for (int j = 0; j < cnt; ++j) {   // interleaved elastic pool: the slots are not side by side
                            NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0 + j, eb), stage.data() + (size_t)j * eb.total(),
                                                     eb.total(), cudaMemcpyHostToDevice));
                        }
                    }
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        std::string lerr;
                        if (!read_expert_from_ckpt(m, m.peer_slot_to_expert[(size_t)(s0 + j)], stage.data() + (size_t)j * eb.total(), lerr)) berrs[(size_t)j] = lerr;
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, eb), stage.data(),
                                         (size_t)cnt * eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        m.expert_to_stage.assign((size_t)E, -1);
        m.mx_cores = scales_ok && !m.tiled && g.d_latent_fixed != nullptr && nc_moe_tiled_supported(L, I);
        if (!scales_ok && &m != &mtp.moe && pass_blocker.empty())
            pass_blocker = m.ckpt_prefix + " has experts that are not MXFP4 with scales of 2^-125 .. 1";
        return true;
    }


    // ---- Native Zero-GGML GGUF Loaders (Weights Kept Quantized in VRAM!) ----
    bool gguf_upload_bf16(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        std::vector<uint16_t> bf(elems);
        for (size_t i = 0; i < elems; ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
        dst = g.dev_alloc<__nv_bfloat16>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, bf.data(), elems * 2, cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_bf16(GpuCtx& g, const std::string& name, size_t elems, __nv_bfloat16*& dst, std::string& err) {
        return gguf_upload_bf16(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_f32(const NcGgufDir& src, GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        std::vector<float> tmp;
        if (!src.read_tensor_f32(name, tmp, err)) return false;
        if (tmp.size() != elems) {
            err = "GGUF " + name + ": expected " + std::to_string(elems) + " elems, got " + std::to_string(tmp.size());
            return false;
        }
        dst = g.dev_alloc<float>(elems, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, tmp.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }
    bool gguf_upload_f32(GpuCtx& g, const std::string& name, size_t elems, float*& dst, std::string& err) {
        return gguf_upload_f32(gguf, g, name, elems, dst, err);
    }

    bool gguf_upload_hc_mix_diag(GpuCtx& g, const std::string& name, int R, float*& dst, std::string& err) {
        std::vector<float> mat;
        if (!gguf.read_tensor_f32(name, mat, err)) return false;
        if ((int)mat.size() < R * R) {
            err = "GGUF " + name + ": expected >= " + std::to_string(R * R) + " elems";
            return false;
        }
        std::vector<float> diag((size_t)R);
        for (int r = 0; r < R; ++r) diag[(size_t)r] = mat[(size_t)(r * R + r)];
        dst = g.dev_alloc<float>((size_t)R, err);
        if (!dst) return false;
        NC_CUDA_CHECK(cudaMemcpy(dst, diag.data(), (size_t)R * sizeof(float), cudaMemcpyHostToDevice));
        return true;
    }

    bool gguf_load_wide_conn(GpuCtx& g, const std::string& bpref, const std::string& kind,
                             int R, WideConnWeights& w, std::string& err) {
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_read.weight", (size_t)R, w.d_read_logit, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".hc_" + kind + "_write.weight", (size_t)R, w.d_write_logit, err)) return false;
        if (!gguf_upload_hc_mix_diag(g, bpref + ".hc_" + kind + "_mix.weight", R, w.d_ret_logit, err)) return false;
        return true;
    }

    // GGUF rows in the order the matrix cores read them (nc_tile_quant.hpp): the same bits, zero rows up to a multiple of 16
    bool store_tiled(GpuCtx& g, NcQuantType qt, std::vector<uint8_t>& rows_v, int N, int K, NcLinearWeight& out, bool track_prefill_deq, std::string& err) {
        const size_t row_b = nc_qtype_row_bytes(qt, K);
        const int tiles = (N + kTqRows - 1) / kTqRows, n_thr = N >= 4096 ? std::min(16, nc_usable_cpu_count()) : 1;
        const size_t nb = (size_t)tiles * kTqRows * row_b;
        rows_v.resize(nb, 0);
        const uint8_t* rows = rows_v.data();
        std::vector<uint8_t> t(nb);
        std::vector<std::thread> th;
        for (int i = 0; i < n_thr; ++i) {
            const int a = (int)((int64_t)tiles * i / n_thr) * kTqRows, b = (int)((int64_t)tiles * (i + 1) / n_thr) * kTqRows;
            th.emplace_back([&, a, b] { nc_tq_pack(qt, rows + (size_t)a * row_b, t.data() + (size_t)a * row_b, b - a, K); });
        }
        for (auto& x : th) x.join();
        out.qtype = NcQuantType::TILED;
        out.tile_type = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, t.data(), nb, cudaMemcpyHostToDevice));
        ++tile_linear_count;
        if (track_prefill_deq) g.max_fp8_elems = std::max(g.max_fp8_elems, (size_t)N * (size_t)K);   // prompt GEMMs unpack it (d_fp8_deq)
        return true;
    }

    bool gguf_upload_linear(const NcGgufDir& src, GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        out = NcLinearWeight{};
        out.N = N;
        out.K = K;
        const GgufTensorInfo* ti = src.find(name);
        if (!ti) { err = "missing GGUF linear weight: " + name; return false; }
        NcQuantType qt = ti->qtype;
        if (qt == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF dtype " + std::to_string(ti->gguf_type) + " for " + name;
            return false;
        }
        if (track_prefill_deq) {
            g.max_linear_elems = std::max(g.max_linear_elems, (size_t)N * (size_t)K);
            g.max_linear_io    = std::max(g.max_linear_io, (size_t)(N + K));
        }

        if (qt == NcQuantType::BF16) {
            out.qtype = NcQuantType::BF16;
            size_t nb = (size_t)N * (size_t)K * 2;
            std::vector<uint8_t> buf(nb);
            if (!src.read_tensor(name, buf.data(), nb, err)) return false;
            if (tile_gguf && nc_tq_fits(qt, kTqRows, K)) return store_tiled(g, qt, buf, N, K, out, track_prefill_deq, err);
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), nb, cudaMemcpyHostToDevice));
            return true;
        }
        if (tile_gguf && qt == NcQuantType::F32 && nc_tq_fits(NcQuantType::BF16, kTqRows, K)) {   // a converter writes small BF16 matrices as F32: the same values in half the bytes
            std::vector<uint32_t> w((size_t)N * (size_t)K);
            if (!src.read_tensor(name, reinterpret_cast<uint8_t*>(w.data()), w.size() * 4, err)) return false;
            if (std::all_of(w.begin(), w.end(), [](uint32_t v) { return (v & 0xFFFFu) == 0; })) {
                std::vector<uint8_t> bf(w.size() * 2);
                for (size_t i = 0; i < w.size(); ++i) { const uint16_t v = (uint16_t)(w[i] >> 16); std::memcpy(&bf[2 * i], &v, 2); }
                return store_tiled(g, NcQuantType::BF16, bf, N, K, out, track_prefill_deq, err);
            }
        }

        if (qt == NcQuantType::MXFP4_BLK) {
            std::vector<float> tmp;
            if (!src.read_tensor_f32(name, tmp, err)) return false;
            std::vector<uint16_t> bf(tmp.size());
            for (size_t i = 0; i < tmp.size(); ++i) bf[i] = nc_dq::f32_to_bf16_rn(tmp[i]);
            out.qtype = NcQuantType::BF16;
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, bf.data(), bf.size() * 2, cudaMemcpyHostToDevice));
            return true;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t nb = (size_t)N * row_b;
        if (ti->nbytes != nb) {
            err = "GGUF " + name + ": byte size mismatch (" + std::to_string(ti->nbytes) + " vs " + std::to_string(nb) + ")";
            return false;
        }
        std::vector<uint8_t> buf(nb);
        if (!src.read_tensor(name, buf.data(), nb, err)) return false;
        if (tile_gguf && nc_tq_fits(qt, kTqRows, K)) return store_tiled(g, qt, buf, N, K, out, track_prefill_deq, err);
        out.qtype = qt;
        out.raw = g.dev_alloc<uint8_t>(nb, err);
        if (!out.raw) return false;
        NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), nb, cudaMemcpyHostToDevice));
        if (nc_qtype_is_kquant(qt)) kquant_linear_count++;
        if (track_prefill_deq) g.max_deq_elems = std::max(g.max_deq_elems, (size_t)N * (size_t)K);
        return true;
    }
    bool gguf_upload_linear(GpuCtx& g, const std::string& name, int N, int K, NcLinearWeight& out,
                            std::string& err, bool track_prefill_deq = true) {
        return gguf_upload_linear(gguf, g, name, N, K, out, err, track_prefill_deq);
    }

    bool gguf_try_upload_linear_stacked(const NcGgufDir& src, GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        stacked = false;
        if (items.empty()) return true;
        const GgufTensorInfo* ti0 = src.find(items[0].first);
        if (!ti0) { err = "missing GGUF linear weight: " + items[0].first; return false; }
        NcQuantType qt = ti0->qtype;
        if (!(nc_qtype_is_kquant(qt) || qt == NcQuantType::BF16 || qt == NcQuantType::F16 || qt == NcQuantType::F32)) {
            return true;
        }
        if (tile_gguf && !nc_tq_fits(qt, kTqRows, K)) return true;   // one by one
        int total_N = 0;
        for (const auto& it : items) {
            const GgufTensorInfo* ti = src.find(it.first);
            if (!ti) { err = "missing GGUF linear weight: " + it.first; return false; }
            if (ti->qtype != qt) return true;
            total_N += it.second;
        }

        size_t row_b = nc_qtype_row_bytes(qt, K);
        size_t total_b = (size_t)total_N * row_b;
        std::vector<uint8_t> buf(total_b);
        size_t off = 0;
        for (const auto& it : items) {
            size_t nb = (size_t)it.second * row_b;
            if (!src.read_tensor(it.first, buf.data() + off, nb, err)) return false;
            off += nb;
        }

        out = NcLinearWeight{};
        out.qtype = qt;
        out.N = total_N;
        out.K = K;
        g.max_linear_elems = std::max(g.max_linear_elems, (size_t)total_N * (size_t)K);
        g.max_linear_io    = std::max(g.max_linear_io, (size_t)(total_N + K));

        if (qt == NcQuantType::BF16 && !tile_gguf) {
            out.bf16 = g.dev_alloc<__nv_bfloat16>((size_t)total_N * (size_t)K, err);
            if (!out.bf16) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.bf16, buf.data(), total_b, cudaMemcpyHostToDevice));
        } else if (tile_gguf) {
            if (!store_tiled(g, qt, buf, total_N, K, out, true, err)) return false;
        } else {
            out.raw = g.dev_alloc<uint8_t>(total_b, err);
            if (!out.raw) return false;
            NC_CUDA_CHECK(cudaMemcpy(out.raw, buf.data(), total_b, cudaMemcpyHostToDevice));
            if (nc_qtype_is_kquant(qt)) kquant_linear_count += (int)items.size();
            g.max_deq_elems = std::max(g.max_deq_elems, (size_t)total_N * (size_t)K);
        }
        stacked = true;
        return true;
    }
    bool gguf_try_upload_linear_stacked(GpuCtx& g, const std::vector<std::pair<std::string, int>>& items,
                                        int K, NcLinearWeight& out, bool& stacked, std::string& err) {
        return gguf_try_upload_linear_stacked(gguf, g, items, K, out, stacked, err);
    }

    bool gguf_load_gdp(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, GdpWeights& w, std::string& err) {
        const int H = cfg.dim;
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items6 = {
            {bpref + ".attn_q.weight", dq},
            {bpref + ".attn_k.weight", dk},
            {bpref + ".attn_v.weight", dv},
            {bpref + ".attn_gate.weight", dg},
            {bpref + ".ssm_alpha.weight", dd},
            {bpref + ".ssm_beta.weight", db},
        };
        if (!gguf_try_upload_linear_stacked(g, items6, H, w.w_fused_in, stacked, err)) return false;
        if (stacked) {
            w.fused_in_mode = 6;
        } else {
            std::vector<std::pair<std::string, int>> items5 = {
                {bpref + ".attn_q.weight", dq},
                {bpref + ".attn_k.weight", dk},
                {bpref + ".attn_gate.weight", dg},
                {bpref + ".ssm_alpha.weight", dd},
                {bpref + ".ssm_beta.weight", db},
            };
            if (!gguf_try_upload_linear_stacked(g, items5, H, w.w_fused_in, stacked, err)) return false;
            if (stacked) {
                w.fused_in_mode = 5;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
            } else {
                w.fused_in_mode = 0;
                if (!gguf_upload_linear(g, bpref + ".attn_q.weight", dq, H, w.wq, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_k.weight", dk, H, w.wk, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_v.weight", dv, H, w.wv, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".attn_gate.weight", dg, H, w.wo_gate, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_alpha.weight", dd, H, w.w_decay, err)) return false;
                if (!gguf_upload_linear(g, bpref + ".ssm_beta.weight", db, H, w.w_beta, err)) return false;
            }
        }

        std::vector<float> conv_f32;
        if (!gguf.read_tensor_f32(bpref + ".ssm_conv1d.weight", conv_f32, err)) return false;
        const size_t nq = (size_t)dq * 4, nk = (size_t)dk * 4, nv = (size_t)dv * 4;
        if (conv_f32.size() != nq + nk + nv) {
            err = "GGUF " + bpref + ".ssm_conv1d.weight: unexpected size " + std::to_string(conv_f32.size());
            return false;
        }
        std::vector<uint16_t> conv_bf(conv_f32.size());
        for (size_t i = 0; i < conv_f32.size(); ++i) conv_bf[i] = nc_dq::f32_to_bf16_rn(conv_f32[i]);
        w.q_conv1d = g.dev_alloc<__nv_bfloat16>(nq, err); if (!w.q_conv1d) return false;
        w.k_conv1d = g.dev_alloc<__nv_bfloat16>(nk, err); if (!w.k_conv1d) return false;
        w.v_conv1d = g.dev_alloc<__nv_bfloat16>(nv, err); if (!w.v_conv1d) return false;
        NC_CUDA_CHECK(cudaMemcpy(w.q_conv1d, conv_bf.data(),           nq * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.k_conv1d, conv_bf.data() + nq,      nk * 2, cudaMemcpyHostToDevice));
        NC_CUDA_CHECK(cudaMemcpy(w.v_conv1d, conv_bf.data() + nq + nk, nv * 2, cudaMemcpyHostToDevice));

        if (!gguf_upload_f32(g, bpref + ".ssm_a.weight", (size_t)cfg.gdp_n_v_heads, w.A_log, err)) return false;
        if (!gguf_upload_f32(g, bpref + ".ssm_dt.bias", (size_t)cfg.gdp_n_v_heads, w.dt_bias, err)) return false;
        if (!gguf_upload_bf16(g, bpref + ".ssm_norm.weight", (size_t)dg, w.o_norm, err)) return false;
        if (!gguf_upload_linear(g, bpref + ".attn_output.weight", H, dg, w.wo, err)) return false;
        return true;
    }

    bool gguf_load_dsa(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        const int H = cfg.dim;
        const int q_dim  = cfg.n_heads * cfg.head_dim;
        const int kv_dim = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        bool stacked = false;
        std::vector<std::pair<std::string, int>> items5 = {
            {bpref + ".attn_q.weight", q_dim},
            {bpref + ".attn_k.weight", kv_dim},
            {bpref + ".attn_v.weight", kv_dim},
            {bpref + ".indexer.attn_k.weight", idx_k_dim},
            {bpref + ".indexer.proj.weight", idx_w_dim},
        };
        if (!gguf_try_upload_linear_stacked(src, g, items5, H, d.w_fused_in, stacked, err)) return false;
        if (stacked) {
            d.fused_in_mode = 5;
        } else {
            std::vector<std::pair<std::string, int>> items4 = {
                {bpref + ".attn_q.weight", q_dim},
                {bpref + ".attn_k.weight", kv_dim},
                {bpref + ".indexer.attn_k.weight", idx_k_dim},
                {bpref + ".indexer.proj.weight", idx_w_dim},
            };
            if (!gguf_try_upload_linear_stacked(src, g, items4, H, d.w_fused_in, stacked, err)) return false;
            if (stacked) {
                d.fused_in_mode = 4;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
            } else {
                d.fused_in_mode = 0;
                if (!gguf_upload_linear(src, g, bpref + ".attn_q.weight", q_dim, H, d.wq, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_k.weight", kv_dim, H, d.wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".attn_v.weight", kv_dim, H, d.wv, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_k.weight", idx_k_dim, H, d.idx_wk, err)) return false;
                if (!gguf_upload_linear(src, g, bpref + ".indexer.proj.weight", idx_w_dim, H, d.idx_w_proj, err)) return false;
            }
        }
        if (!gguf_upload_linear(src, g, bpref + ".attn_output.weight", H, q_dim, d.wo, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.weight", (size_t)H, d.idx_q_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.q_norm.bias",   (size_t)H, d.idx_q_norm_b, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".indexer.attn_q_b.weight", cfg.dsa_n_heads * cfg.dsa_head_dim, H, d.idx_wq_b, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.weight", (size_t)idx_k_dim, d.idx_k_norm_w, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".indexer.k_norm.bias",   (size_t)idx_k_dim, d.idx_k_norm_b, err)) return false;
        return true;
    }
    bool gguf_load_dsa(GpuCtx& g, const std::string& bpref, const NcConfig& cfg, DsaWeights& d, std::string& err) {
        return gguf_load_dsa(gguf, g, bpref, cfg, d, err);
    }

    bool gguf_load_moe_dense_only(const NcGgufDir& src, GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        const int H = cfg.dim;
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const int E = cfg.num_experts;

        if (wide_shortcut) {
            if (!gguf_upload_f32(src, g, bpref + ".hc_moe_read.weight", (size_t)cfg.num_residuals, m.d_shortcut_read_logit, err)) return false;
        }
        if ((wide_shortcut || cfg.mtp_shortcut_moe) && src.has(bpref + ".ffn_pre_exp_norm.weight")) {
            if (!gguf_upload_bf16(src, g, bpref + ".ffn_pre_exp_norm.weight", (size_t)H, m.shortcut_pre_norm, err)) return false;
        }
        if (!gguf_upload_linear(src, g, bpref + ".ffn_gate_inp.weight", E, H, m.gate, err)) return false;
        if (!gguf_upload_f32(src, g, bpref + ".exp_probs_b.bias", (size_t)E, m.router_biases, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_down.weight", L, H, m.down_proj, err)) return false;
        if (!gguf_upload_bf16(src, g, bpref + ".ffn_routed_norm.weight", (size_t)L, m.latent_norm, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_latent_up.weight", H, L, m.up_proj, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_up_shexp.weight", I, H, m.shared_w1, err)) return false;
        if (!gguf_upload_linear(src, g, bpref + ".ffn_down_shexp.weight", H, I, m.shared_w2, err)) return false;

        m.gguf_src       = &src;
        m.gguf_up_exps   = bpref + ".ffn_up_exps.weight";
        m.gguf_down_exps = bpref + ".ffn_down_exps.weight";
        const GgufTensorInfo* tu = src.find(m.gguf_up_exps);
        const GgufTensorInfo* td = src.find(m.gguf_down_exps);
        if (!tu || !td) { err = "missing GGUF routed expert tensors for " + bpref; return false; }

        NcQuantType q1 = tu->qtype;
        NcQuantType q2 = td->qtype;
        if (q1 == NcQuantType::MXFP4_BLK && q2 == NcQuantType::MXFP4_BLK) {
            m.is_kquant = false;
            m.w1_qtype  = NcQuantType::MXFP4_OCP;
            m.w2_qtype  = NcQuantType::MXFP4_OCP;
            m.eb = eb;
            m.eb.raw_w1 = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2 = (size_t)L * nc_qtype_row_bytes(q2, I);
        } else if (nc_qtype_is_kquant(q1) && nc_qtype_is_kquant(q2)) {
            m.tiled     = tile_gguf && nc_tq_fits(q1, I, L) && nc_tq_fits(q2, L, I);
            m.is_kquant = !m.tiled;
            m.w1_rows   = I;
            m.w2_rows   = L;
            m.ckpt_prefix = bpref;
            m.w1_qtype  = q1;
            m.w2_qtype  = q2;
            m.eb = ExpertBytes{};
            m.eb.raw_w1    = (size_t)I * nc_qtype_row_bytes(q1, L);
            m.eb.raw_w2    = (size_t)L * nc_qtype_row_bytes(q2, I);
            m.eb.w1_packed = (m.eb.raw_w1 + 15u) & ~size_t(15);
            m.eb.w2_packed = (m.eb.raw_w2 + 15u) & ~size_t(15);
            kquant_expert_count += E;
        } else {
            err = "unsupported GGUF expert quant pair (" + std::string(nc_qtype_name(q1)) + ", " +
                  std::string(nc_qtype_name(q2)) + ") in " + bpref;
            return false;
        }

        m.slices.assign((size_t)E, HostExpertSlice{});
        m.expert_to_stage.assign((size_t)E, -1);
        for (int e = 0; e < E; ++e) {
            m.slices[(size_t)e].fmt = m.tiled ? ExpertFmt::TILED : m.is_kquant ? ExpertFmt::KQUANT : ExpertFmt::MXFP4;
            m.slices[(size_t)e].nbytes = m.eb.total();
        }
        m.expert_to_slot.assign((size_t)E, -1);
        m.expert_hits.assign((size_t)E, 0);
        m.profile_hits.assign((size_t)E, 0);
        return true;
    }

    bool gguf_load_moe_dense_only(GpuCtx& g, const std::string& bpref, const NcConfig& cfg,
                                  MoeLayerWeights& m, std::string& err, bool wide_shortcut = true) {
        return gguf_load_moe_dense_only(gguf, g, bpref, cfg, m, err, wide_shortcut);
    }

    bool gguf_read_one_expert(const MoeLayerWeights& m, int e, const NcConfig& cfg,
                              uint8_t* dst, std::string& err) const {
        const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
        if (m.is_kquant) {
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, dst, m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, dst + m.eb.w1_packed, m.eb.raw_w2, err)) return false;
            return true;
        } else {
            std::vector<uint8_t> r1(m.eb.raw_w1), r2(m.eb.raw_w2);
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, r1.data(), m.eb.raw_w1, err)) return false;
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, r2.data(), m.eb.raw_w2, err)) return false;
            nc_dq::convert_mxfp4_blk_to_ocp(r1.data(), dst, dst + m.eb.w1_packed,
                                            cfg.expert_hidden_dim, cfg.expert_latent_dim);
            nc_dq::convert_mxfp4_blk_to_ocp(r2.data(),
                                            dst + m.eb.w1_packed + m.eb.w1_scale,
                                            dst + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed,
                                            cfg.expert_latent_dim, cfg.expert_hidden_dim);
            return true;
        }
    }

    bool gguf_load_moe_experts_placed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                                      int slots, int promote_thresh, std::string& err,
                                      PeerCtx* peer_p = nullptr, int peer_slots = 0,
                                      const uint64_t* hot_counts = nullptr) {
        const int E = cfg.num_experts;
        std::vector<int> exp_order((size_t)E);
        std::iota(exp_order.begin(), exp_order.end(), 0);
        if (hot_counts) {
            std::stable_sort(exp_order.begin(), exp_order.end(),
                             [hot_counts](int a, int b) { return hot_counts[a] > hot_counts[b]; });
        }
        m.vram_slots = std::min(slots, E);
        m.slot_to_expert.assign((size_t)m.vram_slots, -1);
        m.slot_last_use.assign((size_t)m.vram_slots, 0);

        const int avail_for_peer = std::max(0, E - m.vram_slots);
        m.peer_vram_slots = (peer_p && peer_p->active()) ? std::min(peer_slots, avail_for_peer) : 0;
        m.peer_expert_to_slot.assign((size_t)E, -1);
        m.peer_slot_to_expert.assign((size_t)m.peer_vram_slots, -1);

        const bool skip_host_for_vram = (g.elastic_exp_vmm.chunks() == 0) &&
            ((m.vram_slots + m.peer_vram_slots >= E) || (promote_thresh <= 0));
        m.pinned_mxfp4_no_host = skip_host_for_vram;

        std::vector<bool> in_vram((size_t)E, false);
        std::vector<bool> in_peer((size_t)E, false);
        nc_assign_vram_peer_slots(exp_order, m.vram_slots, m.peer_vram_slots, hot_counts != nullptr,
                                  m.expert_to_slot, m.slot_to_expert, m.slot_last_use,
                                  m.peer_expert_to_slot, m.peer_slot_to_expert, in_vram, in_peer);
        m.lru_clock = 1;

        if (m.vram_slots > 0 && !m.d_expert_pool) {
            cudaSetDevice(g.dev_id);
            m.d_expert_pool = g.dev_alloc<uint8_t>((size_t)m.vram_slots * m.eb.total(), err);
            if (!m.d_expert_pool) return false;
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            m.d_peer_expert_pool = peer_p->dev_alloc<uint8_t>((size_t)m.peer_vram_slots * m.eb.total(), err);
            if (!m.d_peer_expert_pool) return false;
        }

        size_t cur_off = 0;
        for (int e = 0; e < E; ++e) {
            auto& sl = m.slices[(size_t)e];
            if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) {
                sl.w1_off = sl.s1_off = sl.w2_off = sl.s2_off = 0;
                continue;
            }
            sl.w1_off = cur_off;
            sl.s1_off = cur_off + m.eb.w1_packed;
            sl.w2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale;
            sl.s2_off = cur_off + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
            cur_off = (cur_off + m.eb.total() + 63u) & ~size_t(63);
        }
        m.host_arena_bytes = cur_off;
        if (cur_off > 0) {
            // up to ~1.6 GiB per MoE layer (all its experts; less with exclusive host experts): when the OS cannot commit
            // it, say so instead of letting std::bad_alloc end the process
            m.host_arena.reset(new (std::nothrow) uint8_t[cur_off]);
            if (!m.host_arena) {
                char msg[256];
                std::snprintf(msg, sizeof(msg), "not enough host RAM for the experts of %s: %.2f GiB more could not be allocated "
                              "(close other models)", m.ckpt_prefix.c_str(),
                              (double)cur_off / (1024.0 * 1024.0 * 1024.0));
                err = msg;
                return false;
            }
        }

        const int n_thr = std::min(16, nc_usable_cpu_count());   // the affinity mask, not every online CPU
        if (cur_off > 0) {
            std::vector<std::string> terrs((size_t)n_thr);
            std::vector<std::thread> threads;
            threads.reserve((size_t)n_thr);
            for (int t = 0; t < n_thr; ++t) {
                threads.emplace_back([&, t]() {
                    for (int e = t; e < E; e += n_thr) {
                        if (in_peer[(size_t)e] || (in_vram[(size_t)e] && skip_host_for_vram)) continue;
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, m.host_arena.get() + m.slices[(size_t)e].w1_off, lerr)) {
                            terrs[(size_t)t] = lerr; return;
                        }
                    }
                });
            }
            for (auto& th : threads) th.join();
            for (const auto& te : terrs) if (!te.empty()) { err = te; return false; }
        }

        if (m.vram_slots > 0) {
            cudaSetDevice(g.dev_id);
            if (!skip_host_for_vram) {
                for (int s = 0; s < m.vram_slots; ++s) {
                    int e = m.slot_to_expert[(size_t)s];
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s, m.eb), m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice));
                }
            } else {
                constexpr int BATCH = 16;
                std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
                for (int s0 = 0; s0 < m.vram_slots; s0 += BATCH) {
                    int cnt = std::min(BATCH, m.vram_slots - s0);
                    std::vector<std::string> berrs((size_t)cnt);
                    std::vector<std::thread> bths;
                    bths.reserve((size_t)cnt);
                    for (int j = 0; j < cnt; ++j) {
                        bths.emplace_back([&, j]() {
                            int e = m.slot_to_expert[(size_t)(s0 + j)];
                            std::string lerr;
                            if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                                berrs[(size_t)j] = lerr;
                            }
                        });
                    }
                    for (auto& th : bths) th.join();
                    for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                    NC_CUDA_CHECK(cudaMemcpy(m.gpu_slot_base(s0, m.eb), stage.data(),
                                             (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
                }
            }
        }
        if (m.peer_vram_slots > 0 && peer_p && peer_p->active()) {
            cudaSetDevice(peer_p->dev_id);
            constexpr int BATCH = 16;
            std::vector<uint8_t> stage((size_t)BATCH * m.eb.total());
            for (int s0 = 0; s0 < m.peer_vram_slots; s0 += BATCH) {
                int cnt = std::min(BATCH, m.peer_vram_slots - s0);
                std::vector<std::string> berrs((size_t)cnt);
                std::vector<std::thread> bths;
                bths.reserve((size_t)cnt);
                for (int j = 0; j < cnt; ++j) {
                    bths.emplace_back([&, j]() {
                        int e = m.peer_slot_to_expert[(size_t)(s0 + j)];
                        std::string lerr;
                        if (!gguf_read_one_expert(m, e, cfg, stage.data() + (size_t)j * m.eb.total(), lerr)) {
                            berrs[(size_t)j] = lerr;
                        }
                    });
                }
                for (auto& th : bths) th.join();
                for (const auto& be : berrs) if (!be.empty()) { err = be; return false; }
                NC_CUDA_CHECK(cudaMemcpy(m.peer_slot_base(s0, m.eb), stage.data(),
                                         (size_t)cnt * m.eb.total(), cudaMemcpyHostToDevice));
            }
            cudaSetDevice(g.dev_id);
        }
        return true;
    }

    void run_dsa_mixer(GpuCtx& g, const DsaWeights& d, DsaCache& c, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int pos_start, int T,
                       const uint8_t* x_q8_pre = nullptr) {   // x_out null: only append the tokens' keys and values
        const int q_dim     = cfg.n_heads * cfg.head_dim;
        const int kv_dim    = cfg.n_kv_heads * cfg.head_dim;
        const int idx_k_dim = cfg.dsa_head_dim;
        const int idx_w_dim = cfg.dsa_n_heads;

        const __nv_bfloat16* p_q  = g.d_dsa_q;
        const __nv_bfloat16* p_k  = g.d_dsa_k;
        const __nv_bfloat16* p_v  = g.d_dsa_v;
        const __nv_bfloat16* p_ik = g.d_idx_k;
        const __nv_bfloat16* p_iw = g.d_idx_w;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (d.fused_in_mode == 4 || d.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(d.w_fused_in.qtype) || nc_qtype_is_kquant(d.wv.qtype) || nc_qtype_is_kquant(d.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        const uint64_t in_bytes = (prof.level() != 3) ? 0u
                                : (d.fused_in_mode == 5) ? nc_prof_weight_bytes(d.w_fused_in)
                                : (d.fused_in_mode == 4) ? nc_prof_weight_bytes(d.w_fused_in) + nc_prof_weight_bytes(d.wv)
                                : nc_prof_weight_bytes(d.wq) + nc_prof_weight_bytes(d.wk) + nc_prof_weight_bytes(d.wv) +
                                  nc_prof_weight_bytes(d.idx_wk) + nc_prof_weight_bytes(d.idx_w_proj);
        if (d.fused_in_mode == 5) {
            linear(g, x_in, d.w_fused_in, g.d_dsa_fused, T, x_q8);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_v  = p_k  + kv_dim;
                p_ik = p_v  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_5_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim, g.d_dsa_v, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else if (d.fused_in_mode == 4) {
            linear(g, x_in, d.w_fused_in, g.d_dsa_fused, T, x_q8);
            linear(g, x_in, d.wv, g.d_dsa_v, T, x_q8);
            if (T == 1) {
                p_q  = g.d_dsa_fused;
                p_k  = p_q  + q_dim;
                p_ik = p_k  + kv_dim;
                p_iw = p_ik + idx_k_dim;
            } else {
                nc_split_4_bf16(g.d_dsa_fused,
                                g.d_dsa_q, q_dim, g.d_dsa_k, kv_dim,
                                g.d_idx_k, idx_k_dim, g.d_idx_w, idx_w_dim, T, g.stream);
            }
        } else {
            linear_set(g, x_in, {{&d.wq, g.d_dsa_q}, {&d.wk, g.d_dsa_k}, {&d.wv, g.d_dsa_v}, {&d.idx_wk, g.d_idx_k}, {&d.idx_w_proj, g.d_idx_w}}, T, x_q8);
        }
        prof3(NcTag::DsaInProj, in_bytes);

        nc_kv_cache_append(p_k, p_v, c.k_cache, c.v_cache, pos_start, T, cfg.head_dim, g.stream, c.kv_type);
        nc_layernorm_bf16(p_ik, d.idx_k_norm_w, d.idx_k_norm_b, g.d_idx_kn, T, idx_k_dim, cfg.dsa_norm_eps, g.stream);
        nc_idx_k_cache_append(g.d_idx_kn, c.idx_k_cache, pos_start, T, idx_k_dim, g.stream);
        prof3(NcTag::DsaKvAppend);
        if (x_out == nullptr) return;

        const int32_t* sparse_ptr = nullptr;
        if (pos_start + T > cfg.dsa_topk) {
            uint8_t* idxq_q8 = (T <= 6 && nc_qtype_is_kquant(d.idx_wq_b.qtype)) ? g.d_act_q8 : nullptr;
            nc_layernorm_bf16(x_in, d.idx_q_norm_w, d.idx_q_norm_b, g.d_idx_qin, T, cfg.dim, cfg.dsa_norm_eps, g.stream, idxq_q8);
            linear(g, g.d_idx_qin, d.idx_wq_b, g.d_idx_q, T, idxq_q8);
            prof3(NcTag::DsaIdxQ, nc_prof_weight_bytes(d.idx_wq_b));
            const int idx_q_stride = cfg.dsa_n_heads * cfg.dsa_head_dim;
            if (nc_dsa_filter_applies(pos_start, T, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk)) {
                nc_dsa_indexer_topk_filtered(g.d_idx_q, p_iw, c.idx_k_cache, g.d_idx_topk, pos_start, T, cfg.dsa_topk, g.d_idx_scores, g.idx_scratch_bytes,
                                             g.stream);
            } else {
                const int tile = g.idx_tile_rows(pos_start + T);
                void* cand = g.d_idx_scores + (size_t)std::min(tile, T) * (size_t)(pos_start + T);
                for (int t0 = 0; t0 < T; t0 += tile) {
                    const int tc = std::min(tile, T - t0);
                    nc_dsa_indexer_topk(g.d_idx_q + (size_t)t0 * idx_q_stride,
                                        p_iw + (size_t)t0 * idx_w_dim,
                                        c.idx_k_cache,
                                        g.d_idx_scores,
                                        g.d_idx_topk + (size_t)t0 * cfg.dsa_topk,
                                        pos_start + t0, tc, cfg.dsa_n_heads, cfg.dsa_head_dim, cfg.dsa_topk,
                                        g.stream, g.d_idx_topk_scratch, g.sm_version >= 80, -1, cand);
                }
            }
            sparse_ptr = g.d_idx_topk;
            prof3(NcTag::DsaIndexer);
        }

        const int mqa_max_kv = sparse_ptr ? cfg.dsa_topk : (pos_start + T);
        const bool mqa_uses_merge = (cfg.head_dim != 256 || (cfg.n_heads & 15) != 0) || (T == 1 && mqa_max_kv >= 512);
        uint8_t* wo_q8 = (T == 1 && mqa_uses_merge && nc_qtype_is_kquant(d.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_mqa_attention(p_q, c.k_cache, c.v_cache, sparse_ptr, cfg.dsa_topk,
                         g.d_dsa_o, g.d_attn_split_o, g.d_attn_split_ml,
                         pos_start, T, cfg.n_heads, cfg.head_dim, g.stream, wo_q8, c.kv_type);
        prof3(NcTag::DsaMqa);
        linear(g, g.d_dsa_o, d.wo, x_out, T, wo_q8);
        prof3(NcTag::DsaOutProj, nc_prof_weight_bytes(d.wo));
    }

    // C = A W^T for M tokens.  Prompt GEMMs (M > 6) of a packed matrix (FP8_B32, BF16_P12, TILED) read its BF16 values from d_fp8_deq; they stay
    // there until the room is needed, so the next chunks of a pass find them.
    template <typename OutT>
    void linear(GpuCtx& g, const __nv_bfloat16* A, const NcLinearWeight& W, OutT* C, int M, const uint8_t* act_q8 = nullptr) {
        const size_t elems = (size_t)W.N * (size_t)W.K;
        if (M > (W.qtype == NcQuantType::TILED ? kTqGemvTokens : 6) && W.bf16 == nullptr && nc_can_unpack_linear_bf16(W) && g.has_bf16_tc && elems <= g.fp8_deq_elems) {
            const __nv_bfloat16* w = nullptr;
            for (const auto& u : g.unpacked) if (u.key == W.raw) w = g.d_fp8_deq + u.off;
            if (!w) {
                if (g.unpacked_end + elems > g.fp8_deq_elems) { g.unpacked.clear(); g.unpacked_end = 0; }
                __nv_bfloat16* dst = g.d_fp8_deq + g.unpacked_end;
                nc_unpack_linear_bf16(W, dst, g.stream);
                g.unpacked.push_back({W.raw, g.unpacked_end, elems});
                g.unpacked_end += elems;
                w = dst;
            }
            if constexpr (std::is_same_v<OutT, float>) nc_bf16_linear_f32(g.cublas, A, w, C, M, W.N, W.K, g.stream, nullptr);
            else nc_bf16_linear(g.cublas, A, w, C, M, W.N, W.K, g.stream, nullptr);
            return;
        }
        if (M > 6 && W.bf16 == nullptr) { g.unpacked.clear(); g.unpacked_end = 0; }   // the call below may use d_fp8_deq as its scratch
        if constexpr (std::is_same_v<OutT, float>)
            nc_linear_f32(g.cublas, A, W, C, M, g.d_fp8_deq, g.stream, act_q8, g.d_act_q8, g.fp8_deq_elems);
        else
            nc_linear(g.cublas, A, W, C, M, g.d_fp8_deq, g.stream, act_q8, g.d_act_q8, g.fp8_deq_elems);
    }

    // Several matrices over the same input.  Decode windows of tiled matrices: one launch per type (nc_tq_gemv).
    struct LinearOut { const NcLinearWeight* W; __nv_bfloat16* C; };
    void linear_set(GpuCtx& g, const __nv_bfloat16* A, std::initializer_list<LinearOut> set, int M, const uint8_t* act_q8) {
        const bool batch = M <= kTqGemvTokens && std::all_of(set.begin(), set.end(), [](const LinearOut& o) { return o.W->qtype == NcQuantType::TILED; });
        if (!batch) {
            for (const LinearOut& o : set) linear(g, A, *o.W, o.C, M, act_q8);
            return;
        }
        std::vector<NcTqGemv> q;
        for (const LinearOut& o : set) q.push_back(NcTqGemv{A, o.W, o.C, false});
        nc_tq_gemv(q.data(), (int)q.size(), M, g.stream);
    }

    // One prompt GEMM of every shape and output type, results thrown away: the BLAS library reads its kernels from disk at the first use of
    // each, 2-6 s that the first prompt would wait for otherwise.  Touches no model state.
    void warm_up_gemms(GpuCtx& g, int slot, int T, const NcConfig& cfg) {
        std::vector<std::array<int, 3>> done;                // N, K, float32 output
        auto once = [&](const NcLinearWeight& w, const __nv_bfloat16* in, auto* out) {
            const std::array<int, 3> shape{w.N, w.K, std::is_same_v<decltype(out), float*>};
            if (w.N <= 0 || std::find(done.begin(), done.end(), shape) != done.end()) return;
            done.push_back(shape);
            linear(g, in, w, out, T);
        };
        cudaMemsetAsync(g.d_normed, 0, (size_t)T * cfg.dim * sizeof(__nv_bfloat16), g.stream);
        const int inter = std::max(cfg.hidden_dim, cfg.expert_hidden_dim);
        cudaMemsetAsync(g.d_dense_inter, 0, (size_t)T * inter * sizeof(__nv_bfloat16), g.stream);
        if (mtp.loaded && slot == (int)gpus.size() - 1 && mtp.linear.K <= inter) once(mtp.linear, g.d_dense_inter, g.d_mtp_x);
        for (const BlockWeights& b : blocks) {               // inputs: d_normed (dim) or zeros of the arena; outputs: buffers no phase keeps
            if (b.gpu_slot != slot) continue;
            once(b.moe.gate, g.d_normed, g.d_router_logits);
            once(b.moe.down_proj, g.d_normed, g.d_latent_normed);
            once(b.moe.up_proj, g.d_dense_inter, g.d_routed_out);
            once(b.moe.shared_w2, g.d_dense_inter, g.d_shared_out);
            once(b.dense.w2, g.d_dense_inter, g.d_ffn_out);
            once(b.gdp.wo, g.d_dense_inter, g.d_mixer_out);
            once(b.dsa.wo, g.d_dense_inter, g.d_mixer_out);
        }
        for (const BlockWeights& b : blocks) {               // these write over the arena's zeros
            if (b.gpu_slot != slot) continue;
            once(b.moe.shared_w1, g.d_normed, g.d_shared_inter);
            once(b.dense.w1, g.d_normed, g.d_dense_inter);
            once(b.gdp.w_fused_in, g.d_normed, g.d_gdp_fused);
            for (const NcLinearWeight* w : {&b.gdp.wq, &b.gdp.wk, &b.gdp.wv, &b.gdp.wo_gate, &b.gdp.w_decay, &b.gdp.w_beta}) once(*w, g.d_normed, g.d_gdp_fused);
            once(b.dsa.w_fused_in, g.d_normed, g.d_dsa_fused);
            for (const NcLinearWeight* w : {&b.dsa.wq, &b.dsa.wk, &b.dsa.wv, &b.dsa.idx_wk, &b.dsa.idx_w_proj}) once(*w, g.d_normed, g.d_dsa_fused);
            once(b.dsa.idx_wq_b, g.d_normed, g.d_idx_q);
        }
    }

    void run_gdp_mixer(GpuCtx& g, const GdpWeights& w, GdpState& st, const NcConfig& cfg,
                       const __nv_bfloat16* x_in, __nv_bfloat16* x_out, int T,
                       const uint8_t* x_q8_pre = nullptr) {
        const int dq = cfg.gdp_q_dim();
        const int dk = cfg.gdp_k_dim();
        const int dv = cfg.gdp_v_dim();
        const int dg = cfg.gdp_o_dim();
        const int dd = cfg.gdp_n_v_heads;
        const int db = cfg.gdp_n_v_heads * cfg.gdp_num_householder;

        const __nv_bfloat16* p_q = g.d_gdp_q;
        const __nv_bfloat16* p_k = g.d_gdp_k;
        const __nv_bfloat16* p_v = g.d_gdp_v;
        const __nv_bfloat16* p_g = g.d_gdp_gate;
        const __nv_bfloat16* p_d = g.d_gdp_decay;
        const __nv_bfloat16* p_b = g.d_gdp_beta;

        const uint8_t* x_q8 = x_q8_pre;
        if (!x_q8 && T <= 6 && (w.fused_in_mode == 5 || w.fused_in_mode == 0) &&
            (nc_qtype_is_kquant(w.w_fused_in.qtype) || nc_qtype_is_kquant(w.wv.qtype) || nc_qtype_is_kquant(w.wq.qtype))) {
            nc_quant_bf16_to_act_img(x_in, g.d_act_q8, T, cfg.dim, g.stream);
            x_q8 = g.d_act_q8;
        }

        const bool prompt = T >= GpuCtx::PROMPT_MIN_T && nc_gdp_prompt_kernels(cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_num_householder);
        int in_stride = 0;   // elements from one token to the next in p_q .. p_b; 0: each array is dense
        if (w.fused_in_mode == 6) {
            linear(g, x_in, w.w_fused_in, g.d_gdp_fused, T, x_q8);
            if (T == 1 || prompt) {   // the prompt kernels read the parts where they are
                in_stride = w.w_fused_in.N;
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_v = p_k + dk;
                p_g = p_v + dv;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_6_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk, g.d_gdp_v, dv,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else if (w.fused_in_mode == 5) {
            linear(g, x_in, w.w_fused_in, g.d_gdp_fused, T, x_q8);
            linear(g, x_in, w.wv, g.d_gdp_v, T, x_q8);
            if (T == 1) {
                p_q = g.d_gdp_fused;
                p_k = p_q + dq;
                p_g = p_k + dk;
                p_d = p_g + dg;
                p_b = p_d + dd;
            } else {
                nc_split_5_bf16(g.d_gdp_fused,
                                g.d_gdp_q, dq, g.d_gdp_k, dk,
                                g.d_gdp_gate, dg, g.d_gdp_decay, dd, g.d_gdp_beta, db, T, g.stream);
            }
        } else {
            linear_set(g, x_in, {{&w.wq, g.d_gdp_q}, {&w.wk, g.d_gdp_k}, {&w.wv, g.d_gdp_v}, {&w.wo_gate, g.d_gdp_gate}, {&w.w_decay, g.d_gdp_decay},
                                 {&w.w_beta, g.d_gdp_beta}}, T, x_q8);
        }
        if (prof.level() == 3) {
            const uint64_t in_bytes = (w.fused_in_mode == 6) ? nc_prof_weight_bytes(w.w_fused_in)
                                    : (w.fused_in_mode == 5) ? nc_prof_weight_bytes(w.w_fused_in) + nc_prof_weight_bytes(w.wv)
                                    : nc_prof_weight_bytes(w.wq) + nc_prof_weight_bytes(w.wk) + nc_prof_weight_bytes(w.wv) +
                                      nc_prof_weight_bytes(w.wo_gate) + nc_prof_weight_bytes(w.w_decay) + nc_prof_weight_bytes(w.w_beta);
            prof3(NcTag::GdpInProj, in_bytes);
        }

        const bool rec = record_gdp_hist && (T <= 6) && (st.ssm_hist != nullptr);
        if (prompt) {
            nc_gdp_conv_prompt(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq, p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                               p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv, T, in_stride, g.stream);
        } else {
            nc_gdp_conv1d_silu_qkv(p_q, g.d_gdp_q_c, st.q_conv, w.q_conv1d, dq,
                                   p_k, g.d_gdp_k_c, st.k_conv, w.k_conv1d, dk,
                                   p_v, g.d_gdp_v_c, st.v_conv, w.v_conv1d, dv,
                                   T, g.stream,
                                   rec ? st.q_conv_hist : nullptr,
                                   rec ? st.k_conv_hist : nullptr,
                                   rec ? st.v_conv_hist : nullptr);
        }
        prof3(NcTag::GdpConv);

        nc_gdp_recurrence(g.d_gdp_q_c, g.d_gdp_k_c, g.d_gdp_v_c,
                          p_d, p_b,
                          w.A_log, w.dt_bias, st.ssm, g.d_gdp_o,
                          T, cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim,
                          cfg.gdp_num_householder, cfg.gdp_decay_lower_bound, g.stream,
                          rec ? st.ssm_hist : nullptr, cfg.is_gguf, cfg.gdp_hh_outer, -1,
                          prompt ? g.d_gdp_scalars : nullptr, in_stride);
        prof3(NcTag::GdpRecurrence);

        uint8_t* onorm_q8 = (T <= 6 && nc_qtype_is_kquant(w.wo.qtype)) ? g.d_act_q8 : nullptr;
        nc_gdp_o_norm_gated(g.d_gdp_o, p_g, w.o_norm, g.d_gdp_onorm,
                            T, cfg.gdp_n_v_heads, cfg.gdp_v_head_dim, cfg.norm_eps, g.stream, onorm_q8, in_stride);
        prof3(NcTag::GdpONorm);

        linear(g, g.d_gdp_onorm, w.wo, x_out, T, onorm_q8);
        prof3(NcTag::GdpOutProj, nc_prof_weight_bytes(w.wo));
    }

    struct MoeDispatchPlan {
        int  n_gpu_tasks = 0;
        int  n_gpu_groups = 0;
        int  n_stage_groups = 0;   // staged (copied-in) expert groups, after the n_gpu_groups cached ones in d_groups
        int  n_stage_tasks = 0;    // T == 1 window staging: staged experts in their own task packet
        int  stage_pkt_slot = -1;
        int  n_peer_tasks = 0;
        int  n_peer_groups = 0;
        int  pkt_slot = -1;
        int  peer_pkt_slot = -1;
        int  peer_out_slot = -1;
        int  cpu_slot = -1;
        uint32_t peer_wait_seq = 0;
        bool use_grouped_gpu = false;
        bool use_task_pkt = false;
        bool cpu_async_started = false;
        std::vector<CpuExpertGroup> cpu_groups;
        std::vector<int> cpu_group_expert;   // T == 1: the expert of each entry of cpu_groups
        std::vector<int> promote_candidates;
    uint64_t pre_chunk_lru = 0;
        // decode profiler: the counters when the layer's plan started, and its staged experts
        uint64_t st_lookups0 = 0, st_hits0 = 0, st_misses0 = 0, st_promos0 = 0;
        int n_staged = 0;
    };

    // NC_CHECK_HOST_EXPERTS=1 (a test mode): every commit compares each promoted expert's VRAM slot and, with exclusive
    // host experts, each victim's new host copy with the checkpoint, byte for byte, and ends the process on a difference.
    bool check_host_experts = false;

    // One expert from the checkpoint in the slot layout: matrix 1, its scales, matrix 2, its scales.
    bool read_expert_from_ckpt(const MoeLayerWeights& m, int e, uint8_t* dst, std::string& err) const {
        if (m.tiled) {
            const NcGgufDir& src = m.gguf_src ? *m.gguf_src : gguf;
            std::vector<uint8_t> raw(std::max(m.eb.raw_w1, m.eb.raw_w2));
            if (!src.read_slice(m.gguf_up_exps, (uint64_t)e * m.eb.raw_w1, raw.data(), m.eb.raw_w1, err)) return false;
            nc_tq_pack(m.w1_qtype, raw.data(), dst, m.w1_rows, m.w2_rows);
            if (!src.read_slice(m.gguf_down_exps, (uint64_t)e * m.eb.raw_w2, raw.data(), m.eb.raw_w2, err)) return false;
            nc_tq_pack(m.w2_qtype, raw.data(), dst + m.eb.w1_packed, m.w2_rows, m.w1_rows);
            return true;
        }
        const std::string ep = m.ckpt_prefix + ".experts." + std::to_string(e);
        const ExpertBytes& b = m.eb;
        return st.read_named_raw(ep + ".w1.weight",       dst,                                     b.w1_packed, err) &&
               st.read_named_raw(ep + ".w1.weight_scale", dst + b.w1_packed,                       b.w1_scale,  err) &&
               st.read_named_raw(ep + ".w2.weight",       dst + b.w1_packed + b.w1_scale,          b.w2_packed, err) &&
               st.read_named_raw(ep + ".w2.weight_scale", dst + b.w1_packed + b.w1_scale + b.w2_packed, b.w2_scale, err);
    }

    void check_promo_batch(const MoeLayerWeights& m) {
        const size_t n = m.eb.total();
        std::vector<uint8_t> want(n), got(n);
        auto fail = [&](const char* what, int e, const std::string& why) {
            std::fprintf(stderr, "[nc] NC_CHECK_HOST_EXPERTS: %s of %s expert %d %s\n", what, m.ckpt_prefix.c_str(), e, why.c_str());
            std::fflush(stderr);
            std::abort();
        };
        for (int pi = 0; pi < m.promo_count; ++pi) {
            std::string err;
            const int c = m.promo_cands[pi];
            if (!read_expert_from_ckpt(m, c, want.data(), err)) fail("checkpoint read", c, err);
            if (cudaMemcpy(got.data(), m.gpu_slot_base(m.promo_slots[pi], m.eb), n, cudaMemcpyDeviceToHost) != cudaSuccess)
                fail("VRAM read", c, "failed");
            if (std::memcmp(want.data(), got.data(), n) != 0) fail("VRAM slot", c, "differs from the checkpoint");
            const int v = m.exclusive_host ? m.promo_victims[pi] : -1;
            if (v < 0) continue;
            if (!read_expert_from_ckpt(m, v, want.data(), err)) fail("checkpoint read", v, err);
            const uint8_t* h = m.host_arena.get() + (size_t)m.promo_vhslots[pi] * m.host_stride;
            if (std::memcmp(want.data(), h, n) != 0) fail("host copy back", v, "differs from the checkpoint");
        }
    }

    // NC_CHECK_HOST_EXPERTS=1: an expert copied back from an elastic slot before the KV takes it must equal the checkpoint.
    void check_copied_back(const MoeLayerWeights& m, int e, const uint8_t* host) const {
        std::vector<uint8_t> want(m.eb.total());
        std::string cerr;
        if (!read_expert_from_ckpt(m, e, want.data(), cerr) || std::memcmp(want.data(), host, want.size()) != 0) {
            std::fprintf(stderr, "[nc] NC_CHECK_HOST_EXPERTS: expert %d of %s copied back from an elastic slot differs from the "
                         "checkpoint %s\n", e, m.ckpt_prefix.c_str(), cerr.c_str());
            std::fflush(stderr);
            std::abort();
        }
    }

    // NC_CHECK_HOST_EXPERTS=1: a decode window is about to read expert e from the staging slot that should still hold it.
    void check_stage_slot(GpuCtx& g, const MoeLayerWeights& m, int e, int slot) {
        cudaStreamSynchronize(g.copy_stream);
        const size_t n = m.eb.total();
        std::vector<uint8_t> want(n), got(n);
        std::string err;
        if (!read_expert_from_ckpt(m, e, want.data(), err) ||
            cudaMemcpy(got.data(), g.stage_base(slot), n, cudaMemcpyDeviceToHost) != cudaSuccess || std::memcmp(want.data(), got.data(), n) != 0) {
            std::fprintf(stderr, "[nc] NC_CHECK_HOST_EXPERTS: staging slot %d does not hold %s expert %d %s\n", slot, m.ckpt_prefix.c_str(), e, err.c_str());
            std::fflush(stderr);
            std::abort();
        }
    }

    // The batch's copies are complete (promo_ev): check them in the test mode, then commit.
    void commit_promotions(MoeLayerWeights& m) {
        if (check_host_experts) check_promo_batch(m);
        m.commit_promo_batch();
    }

    // Whether a forward's GPU experts are summed in fixed point: always for tiled experts, for MXFP4 ones in windows.
    static bool window_fixed(const MoeLayerWeights& m, int T) { return m.tiled || (m.mx_cores && T <= GpuCtx::MAPPED_MAX_T); }

    // Phase 1 (100% async, ZERO host sync!): queue router + latent down_proj + D2H copies + ev_router
    void queue_moe_router(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* shortcut_in, int T,
                          const uint8_t* shortcut_q8 = nullptr) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        // Commit completed async copy_stream LRU promotion batch (non-blocking poll, zero g.stream stall!)
        if (m.promo_in_flight && m.promo_ev != nullptr) {
            const int64_t t_poll0 = prof.tracing() ? NcProfiler::now() : 0;
            const bool landed = cudaEventQuery(m.promo_ev) == cudaSuccess;
            if (t_poll0) prof.span(NcSpan::PromoPoll, t_poll0, NcProfiler::now());
            if (landed) commit_promotions(m);
        }

        const bool single_d2h = (T == 1 && K <= GpuTaskPacket::MAX_K && g.d_router_d2h != nullptr);
        int32_t* d_tids = single_d2h ? reinterpret_cast<int32_t*>(g.d_router_d2h) : g.d_topk_ids;
        float*   d_twts = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 64) : g.d_topk_wts;
        float*   d_latf = single_d2h ? reinterpret_cast<float*>(g.d_router_d2h + 128) : g.d_latent_in_f32;

        linear(g, shortcut_in, m.gate, g.d_router_logits, T, shortcut_q8);
        prof3(NcTag::RouterGate, nc_prof_weight_bytes(m.gate));
        nc_moe_router_topk(g.d_router_logits, m.router_biases, d_tids, d_twts,
                           T, E, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        prof3(NcTag::RouterTopk);
        linear(g, shortcut_in, m.down_proj, g.d_latent_in, T, shortcut_q8);
        prof3(NcTag::RouterDownProj, nc_prof_weight_bytes(m.down_proj));
        uint8_t* lat_q8_out = (T == 1 && m.is_kquant) ? g.d_moe_lat_q8 : nullptr;
        const size_t lat_b = m.tiled ? 0 : (size_t)L * sizeof(float);   // the CPU experts' input: tiled layers have none
        if (!m.tiled) nc_bf16_to_f32(g.d_latent_in, d_latf, (int64_t)T * L, g.stream, lat_q8_out);

        if (g.use_map(T, GpuCtx::MAP_ROUTER)) {
            // the router's output into mapped memory, then the sequence word sync_and_dispatch_moe waits for (GpuCtx::mapped)
            NcCopySegs cs;
            if (single_d2h) {
                cs.add(g.d_router_d2h, g.dm(g.map_router), 128u + lat_b);
            } else {
                cs.add(g.d_topk_ids, g.dm(g.map_router), (size_t)T * K * sizeof(int32_t));
                cs.add(g.d_topk_wts, g.dm(g.map_router + g.map_router_wts), (size_t)T * K * sizeof(float));
                if (lat_b) cs.add(g.d_latent_in_f32, g.dm(g.map_router + g.map_router_lat), T * lat_b);
            }
            nc_copy_segments(cs, g.stream, reinterpret_cast<unsigned int*>(g.dm(g.map_flag)), ++g.map_seq);
            if (g.map_flush & 2u) submit_queued(g);
        } else if (single_d2h) {
            cudaMemcpyAsync(g.h_router_d2h, g.d_router_d2h, 128u + lat_b, cudaMemcpyDeviceToHost, g.stream);
        } else {
            cudaMemcpyAsync(g.h_topk_ids, g.d_topk_ids, (size_t)T * K * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
            cudaMemcpyAsync(g.h_topk_wts, g.d_topk_wts, (size_t)T * K * sizeof(float), cudaMemcpyDeviceToHost, g.stream);
            if (lat_b) cudaMemcpyAsync(g.h_latent_in, g.d_latent_in_f32, T * lat_b, cudaMemcpyDeviceToHost, g.stream);
        }
        if (!g.use_map(T, GpuCtx::MAP_ROUTER)) cudaEventRecord(g.ev_router, g.stream);
        if (window_fixed(m, T)) cudaMemsetAsync(g.d_latent_fixed, 0, (size_t)T * L * sizeof(long long), g.stream);
        else cudaMemsetAsync(g.d_latent_accum, 0, (size_t)T * L * sizeof(float), g.stream);
        prof3(NcTag::RouterD2h);
    }

    // Hands the work queued on g.stream to the GPU without waiting for it (GpuCtx::ev_submit).
    static void submit_queued(GpuCtx& g) {
        cudaEventRecord(g.ev_submit, g.stream);
    }

    // Waits until a copy kernel on g.stream has written `seq` into *flag (mapped memory), i.e. everything queued before it is done and what
    // it copied is there. The queued work is submitted first (Windows hands it to the GPU only at a marker). A word that does not
    // come within 2 s gets a real sync, which reports an error if there is one; false: the word never came.
    static bool await_word(GpuCtx& g, volatile const unsigned int* flag, unsigned int seq, cudaError_t& e) {
        submit_queued(g);
        e = cudaSuccess;
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t spin = 1; *flag != seq; ++spin) {
            nc_cpu_pause();
            if ((spin & 0xFFFu) == 0 && std::chrono::steady_clock::now() - t0 > std::chrono::seconds(2)) {
                e = cudaStreamSynchronize(g.stream);
                if (*flag != seq) return false;
                break;
            }
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
    // The same for decode-sized forwards (GpuCtx::mapped). Without the word the process ends: the alternative is to go on with what an
    // earlier copy left there.
    void wait_word(GpuCtx& g, unsigned int seq) {
        volatile const unsigned int* flag = reinterpret_cast<volatile const unsigned int*>(g.hm(g.map_flag));
        cudaError_t e;
        if (await_word(g, flag, seq, e)) return;
        std::fprintf(stderr, "[nc] FATAL: a GPU result never reached mapped host memory (word %u, want %u; %s)\n", *flag, seq, cudaGetErrorString(e));
        std::abort();
    }

    // The router output of this layer (queue_moe_router): from mapped memory to the host buffers the plan and the CPU experts read
    // (ordinary cached pages: the CPU experts read the latent many times).
    void wait_router_mapped(GpuCtx& g, int T, bool single_d2h, int K, int L) {   // L = 0: without the latents
        wait_word(g, g.map_seq);
        if (single_d2h) {
            std::memcpy(g.h_router_d2h, g.hm(g.map_router), 128u + (size_t)L * sizeof(float));
        } else {
            std::memcpy(g.h_topk_ids, g.hm(g.map_router), (size_t)T * K * sizeof(int32_t));
            std::memcpy(g.h_topk_wts, g.hm(g.map_router + g.map_router_wts), (size_t)T * K * sizeof(float));
            std::memcpy(g.h_latent_in, g.hm(g.map_router + g.map_router_lat), (size_t)T * L * sizeof(float));
        }
    }

    // Queue shared FFN (independent of router output; runs on the GPU while the host waits for the router output)
    void queue_moe_shared(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg,
                          const __nv_bfloat16* ffn_in, __nv_bfloat16* shared_out, int T,
                          const uint8_t* ffn_q8 = nullptr) {
        const int I = cfg.expert_hidden_dim;
        linear(g, ffn_in, m.shared_w1, g.d_shared_inter, T, ffn_q8);
        prof3(NcTag::SharedW1, nc_prof_weight_bytes(m.shared_w1));
        uint8_t* sh_q8 = (T <= 6 && nc_qtype_is_kquant(m.shared_w2.qtype)) ? g.d_act_q8 : nullptr;
        nc_clamped_relu2_inplace(g.d_shared_inter, (int64_t)T * I, cfg.clamp_scale, g.stream, sh_q8, I);
        prof3(NcTag::SharedAct);
        linear(g, g.d_shared_inter, m.shared_w2, shared_out, T, sh_q8);
        prof3(NcTag::SharedW2, nc_prof_weight_bytes(m.shared_w2));
    }

    // Phase 2: wait for the router output (GpuCtx::mapped: the sequence word, else ev_router) while the GPU runs the mixer and the
    // shared expert, build the plan, start the CPU pool, queue the task list
    void sync_and_dispatch_moe(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                               int T, bool overlap_cpu, int promote_thresh, NcStats& stats,
                               MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int E = cfg.num_experts;
        const int K = cfg.num_experts_per_tok;

        const bool tr = prof.tracing();
        const bool map = g.use_map(T, GpuCtx::MAP_ROUTER);        // the router output and its word
        const bool map_tasks = g.use_map(T, GpuCtx::MAP_TASKS);  // the expert task list
        const int64_t t_wait0 = tr ? NcProfiler::now() : 0;
        if (map) {
            wait_router_mapped(g, T, T == 1 && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr, K, m.tiled ? 0 : L);
        } else {
            cudaEventSynchronize(g.ev_router);
        }
        const int64_t t_plan0 = tr ? NcProfiler::now() : 0;
        if (tr) prof.span(NcSpan::RouterWait, t_wait0, t_plan0);
        struct PlanSpan {   // the plan runs until this function returns
            NcProfiler& p; bool on; int64_t t0;
            ~PlanSpan() { if (on) p.span(NcSpan::Plan, t0, NcProfiler::now()); }
        } plan_span{prof, tr, t_plan0};
        if (m.exclusive_host && m.promo_in_flight) {
            // an expert the batch in flight evicted has no host copy until the batch commits: if the router picked one,
            // wait for the batch (rare: victims are the layer's least recently used experts)
            const bool sd = (T == 1 && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
            const int32_t* ids = sd ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
            const int n_ids = sd ? K : T * K;
            for (int i = 0; i < n_ids; ++i) {
                const int e = ids[i];
                if (e >= 0 && e < E && m.host_pending[(size_t)e]) {
                    const cudaError_t pe = cudaEventSynchronize(m.promo_ev);
                    if (pe != cudaSuccess) {
                        // the victim's copy back did not complete: its host slot is its only copy and holds garbage
                        std::fprintf(stderr, "[nc] FATAL: an expert promotion batch failed (%s)\n", cudaGetErrorString(pe));
                        std::abort();
                    }
                    commit_promotions(m);
                    stats.promo_waits++;
                    break;
                }
            }
        }
        plan.st_lookups0 = stats.total_expert_lookups;
        plan.st_hits0 = stats.vram_expert_hits;
        plan.st_misses0 = stats.cpu_expert_misses;
        plan.st_promos0 = stats.lru_promotions;
        plan.n_staged = 0;

        plan.cpu_groups.clear();
        plan.cpu_group_expert.clear();
        plan.promote_candidates.clear();
        plan.pre_chunk_lru = m.lru_clock;
        plan.n_gpu_tasks = 0;
        plan.n_gpu_groups = 0;
        plan.n_stage_groups = 0;
        plan.n_stage_tasks = 0;
        plan.stage_pkt_slot = -1;
        plan.n_peer_tasks = 0;
        plan.n_peer_groups = 0;
        plan.pkt_slot = -1;
        plan.peer_pkt_slot = -1;
        plan.peer_out_slot = -1;
        plan.cpu_slot = -1;
        plan.peer_wait_seq = 0;
        plan.use_grouped_gpu = (T > 1);
        plan.use_task_pkt = (!plan.use_grouped_gpu && K <= GpuTaskPacket::MAX_K);

        const bool single_d2h = (T == 1 && K <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr);
        const int32_t* h_tids = single_d2h ? reinterpret_cast<const int32_t*>(g.h_router_d2h) : g.h_topk_ids;
        const float*   h_twts = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 64) : g.h_topk_wts;
        const float*   h_latf = single_d2h ? reinterpret_cast<const float*>(g.h_router_d2h + 128) : g.h_latent_in;

        if (!plan.use_grouped_gpu) {
            int gcnt = 0;
            int pcnt = 0;
            const int pkt_slot = g.task_pkt_cur;
            GpuTaskPacket* hp = plan.use_task_pkt ? (g.h_task_pkt + pkt_slot) : nullptr;
            if (plan.use_task_pkt) {
                g.task_pkt_cur = (pkt_slot + 1) % GpuCtx::TASK_PKT_RING;
                plan.pkt_slot = pkt_slot;
            }
            GpuTaskPacket* pp = nullptr;
            if (peer.active() && plan.use_task_pkt) {
                const int pslot_pkt = peer.task_pkt_cur;
                peer.task_pkt_cur = (pslot_pkt + 1) % PeerCtx::TASK_PKT_RING;
                plan.peer_pkt_slot = pslot_pkt;
                pp = peer.h_task_pkt + pslot_pkt;
            }
            const bool stage_cache = hp != nullptr && window_stage_ok(g, m, T);
            ++g.stage_clock;
            for (int k = 0; k < K; ++k) {
                int e = h_tids[k];
                if (e < 0 || e >= E) continue;
                float wt = h_twts[k];
                stats.total_expert_lookups++;
                m.expert_hits[(size_t)e]++;
                if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                int slot = m.expert_to_slot[(size_t)e];
                const int staged = (slot < 0 && stage_cache) ? g.find_staged(m, e) : -1;
                if (staged >= 0) {   // still in the staging area: run it with the cached experts
                    if (check_host_experts) check_stage_slot(g, m, e, staged);
                    stats.cpu_expert_misses++;       // not in the expert cache proper
                    stats.stage_cache_hits++;
                    const uint8_t* base = g.stage_base(staged);
                    hp->w1_ptrs[gcnt] = base;
                    hp->s1_ptrs[gcnt] = base + m.eb.w1_packed;
                    hp->w2_ptrs[gcnt] = base + m.eb.w1_packed + m.eb.w1_scale;
                    hp->s2_ptrs[gcnt] = base + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
                    hp->tok_idx[gcnt] = 0;
                    hp->weights[gcnt] = wt;
                    ++gcnt;
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 && (int)m.expert_hits[(size_t)e] >= promote_thresh)
                        plan.promote_candidates.push_back(e);
                    continue;
                }
                int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                            ? m.peer_expert_to_slot[(size_t)e] : -1;
                if (slot >= 0) {
                    stats.vram_expert_hits++;
                    m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                    if (hp) {
                        hp->w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        hp->s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        hp->w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        hp->s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        hp->tok_idx[gcnt] = 0;
                        hp->weights[gcnt] = wt;
                    } else {
                        g.h_w1_ptrs[gcnt] = m.gpu_w1_p(slot, m.eb);
                        g.h_s1_ptrs[gcnt] = m.gpu_w1_s(slot, m.eb);
                        g.h_w2_ptrs[gcnt] = m.gpu_w2_p(slot, m.eb);
                        g.h_s2_ptrs[gcnt] = m.gpu_w2_s(slot, m.eb);
                        g.h_task_tok[gcnt] = 0;
                        g.h_task_wt[gcnt]  = wt;
                    }
                    ++gcnt;
                } else if (pslot >= 0) {
                    stats.peer_expert_hits++;
                    if (pp) {
                        pp->w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        pp->s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        pp->w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        pp->s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        pp->tok_idx[pcnt] = 0;
                        pp->weights[pcnt] = wt;
                    } else {
                        peer.h_w1_ptrs[pcnt] = m.peer_w1_p(pslot, m.eb);
                        peer.h_s1_ptrs[pcnt] = m.peer_w1_s(pslot, m.eb);
                        peer.h_w2_ptrs[pcnt] = m.peer_w2_p(pslot, m.eb);
                        peer.h_s2_ptrs[pcnt] = m.peer_w2_s(pslot, m.eb);
                        peer.h_task_tok[pcnt] = 0;
                        peer.h_task_wt[pcnt]  = wt;
                    }
                    ++pcnt;
                } else {
                    stats.cpu_expert_misses++;
                    CpuExpertGroup cg;
                    cg.fmt       = m.slices[(size_t)e].fmt;
                    cg.w1_qtype  = m.w1_qtype;
                    cg.w2_qtype  = m.w2_qtype;
                    cg.w1_packed = m.host_w1_p(e);
                    cg.w1_scale  = m.host_w1_s(e);
                    cg.w2_packed = m.host_w2_p(e);
                    cg.w2_scale  = m.host_w2_s(e);
                    cg.count     = 1;
                    cg.token_idx[0] = 0;
                    cg.weight[0]    = wt;
                    plan.cpu_groups.push_back(cg);
                    plan.cpu_group_expert.push_back(e);
                    if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                        (nc_fmt_streams(m.slices[(size_t)e].fmt) || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        (int)m.expert_hits[(size_t)e] >= promote_thresh) {
                        plan.promote_candidates.push_back(e);
                    }
                }
            }
            plan.n_gpu_tasks = gcnt;
            plan.n_peer_tasks = pcnt;
            // Window staging: misses beyond the first window_stage_keep are copied over PCIe into the staging slots and run by
            // the GPU experts kernel (a second task packet) instead of the CPU, so a layer's CPU job stays short enough to hide
            // behind the GPU's own work. The slots keep their experts for later windows (GpuCtx::stage_tags).
            bool stage_mx = true;
            const int keep_cpu = window_keep(m);
            for (size_t i = (size_t)std::max(0, keep_cpu); i < plan.cpu_groups.size(); ++i) {
                if (!nc_fmt_streams(plan.cpu_groups[i].fmt)) stage_mx = false;
            }
            if (hp && stage_mx && window_stage_ok(g, m, T) && (int)plan.cpu_groups.size() > keep_cpu) {
                const int spkt = g.task_pkt_cur;
                g.task_pkt_cur = (spkt + 1) % GpuCtx::TASK_PKT_RING;
                GpuTaskPacket* hs = g.h_task_pkt + spkt;
                int ns = 0;
                const size_t keep = (size_t)keep_cpu, n_stage = plan.cpu_groups.size() - keep;   // at most K: MIN_WINDOW_STAGE slots hold them
                for (size_t i = keep; i < keep + n_stage; ++i) {
                    const CpuExpertGroup& cg = plan.cpu_groups[i];
                    uint8_t* base = g.stage_base(g.take_stage_slot(m, plan.cpu_group_expert[i]));
                    cudaMemcpyAsync(base, cg.w1_packed, m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                    hs->w1_ptrs[ns] = base;
                    hs->s1_ptrs[ns] = base + m.eb.w1_packed;
                    hs->w2_ptrs[ns] = base + m.eb.w1_packed + m.eb.w1_scale;
                    hs->s2_ptrs[ns] = base + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
                    hs->tok_idx[ns] = 0;
                    hs->weights[ns] = cg.weight[0];
                    ++ns;
                }
                plan.cpu_groups.erase(plan.cpu_groups.begin() + (std::ptrdiff_t)keep,
                                      plan.cpu_groups.begin() + (std::ptrdiff_t)(keep + n_stage));
                cudaEventRecord(g.ev_stage, g.copy_stream);   // also hands the copies to the GPU at once
                prof.mark_copy(NcTag::CopyStage, (uint64_t)ns * (uint64_t)m.eb.total());
                plan.n_stage_tasks = ns;
                stats.staged_expert_lookups += ns;
                plan.stage_pkt_slot = spkt;
                plan.n_staged = ns;
                if (map_tasks) {
                    std::memcpy(g.hm(g.map_tasks + GpuCtx::MAP_TASKS_STAGED), hs, sizeof(GpuTaskPacket));
                    NcCopySegs cs;
                    cs.add(g.dm(g.map_tasks + GpuCtx::MAP_TASKS_STAGED), g.d_task_pkt + spkt, sizeof(GpuTaskPacket));
                    nc_copy_segments(cs, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_task_pkt + spkt, hs, sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, g.stream);
                }
            }
            if (gcnt > 0) {
                if (hp && map_tasks) {
                    // through mapped memory (GpuCtx::mapped): the previous packet's copy kernel ran before this layer's router word
                    std::memcpy(g.hm(g.map_tasks), hp, sizeof(GpuTaskPacket));
                    NcCopySegs cs;
                    cs.add(g.dm(g.map_tasks), g.d_task_pkt + pkt_slot, sizeof(GpuTaskPacket));
                    nc_copy_segments(cs, g.stream);
                } else if (hp) {
                    cudaMemcpyAsync(g.d_task_pkt + pkt_slot, hp, sizeof(GpuTaskPacket),
                                    cudaMemcpyHostToDevice, g.stream);
                } else {
                    cudaMemcpyAsync(g.d_w1_ptrs, g.h_w1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s1_ptrs, g.h_s1_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_w2_ptrs, g.h_w2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_s2_ptrs, g.h_s2_ptrs, (size_t)gcnt * sizeof(void*), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)gcnt * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                    cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)gcnt * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                }
            }
        } else {
            if (g.h2d_groups_pending) {
                const int64_t t0 = tr ? NcProfiler::now() : 0;
                cudaEventSynchronize(g.ev_h2d_groups);
                if (tr) prof.span(NcSpan::H2dGroupsWait, t0, NcProfiler::now());
                g.h2d_groups_pending = false;
            }
            if (peer.active() && peer.h2d_groups_pending) {
                cudaSetDevice(peer.dev_id);
                cudaEventSynchronize(peer.ev_h2d_groups);
                peer.h2d_groups_pending = false;
                cudaSetDevice(g.dev_id);
            }
            for (int e = 0; e < E; ++e) {
                gpu_buckets[(size_t)e].clear();
                if (peer.active()) peer_buckets[(size_t)e].clear();
                cpu_buckets[(size_t)e].clear();
            }
            for (int t = 0; t < T; ++t) {
                for (int k = 0; k < K; ++k) {
                    int e = g.h_topk_ids[t * K + k];
                    if (e < 0 || e >= E) continue;
                    float wt = g.h_topk_wts[t * K + k];
                    stats.total_expert_lookups++;
                    if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e]++;
                    int slot = m.expert_to_slot[(size_t)e];
                    int pslot = (slot < 0 && peer.active() && !m.peer_expert_to_slot.empty())
                                ? m.peer_expert_to_slot[(size_t)e] : -1;
                    if (slot >= 0) {
                        stats.vram_expert_hits++;
                        m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                        gpu_buckets[(size_t)e].push_back({t, wt});
                    } else if (pslot >= 0) {
                        stats.peer_expert_hits++;
                        peer_buckets[(size_t)e].push_back({t, wt});
                    } else {
                        stats.cpu_expert_misses++;
                        cpu_buckets[(size_t)e].push_back({t, wt});
                        if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0 &&
                            (nc_fmt_streams(m.slices[(size_t)e].fmt) || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT)) {
                            m.expert_hits[(size_t)e]++;
                        }
                    }
                }
            }
            if (promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0) {
                const int max_cands = (T >= 32) ? MoeLayerWeights::MAX_PROMO_BATCH : 1;
                std::vector<std::pair<uint32_t, int>> hot;
                hot.reserve(32);
                const uint32_t min_h = (uint32_t)promote_thresh;
                for (int e = 0; e < E; ++e) {
                    if (!cpu_buckets[(size_t)e].empty() && m.expert_to_slot[(size_t)e] < 0 &&
                        (m.peer_expert_to_slot.empty() || m.peer_expert_to_slot[(size_t)e] < 0) &&
                        (nc_fmt_streams(m.slices[(size_t)e].fmt) || m.slices[(size_t)e].fmt == ExpertFmt::KQUANT) &&
                        m.expert_hits[(size_t)e] >= min_h) {
                        hot.push_back({m.expert_hits[(size_t)e], e});
                    }
                }
                if ((int)hot.size() > max_cands) {
                    std::partial_sort(hot.begin(), hot.begin() + max_cands, hot.end(),
                                      [](const auto& a, const auto& b) { return a.first > b.first; });
                    hot.resize((size_t)max_cands);
                } else {
                    std::sort(hot.begin(), hot.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
                }
                for (const auto& kv : hot) plan.promote_candidates.push_back(kv.second);
            }
            const bool mxfp4_tc_shape = (!m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4 &&
                                         (cfg.expert_latent_dim & 31) == 0 && (cfg.expert_hidden_dim & 31) == 0);
            const size_t base_gpu_g = (cfg.expert_latent_dim > 1024) ? 4 : 8;
            const size_t max_gpu_g  = (T >= 32 && nc_grouped_mxfp4_tc_supported(g.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            const size_t max_peer_g = (T >= 32 && peer.active() && nc_grouped_mxfp4_tc_supported(peer.sm_version) && mxfp4_tc_shape) ? 64 : base_gpu_g;
            int tok_off = 0, grp_cnt = 0;
            int p_tok_off = 0, p_grp_cnt = 0;
            // A prompt chunk sends the experts it needs and the cache lacks to the staging area (GPU) rather than the CPU pool;
            // what does not fit there still goes to the CPU. A window (window_stage_ok) keeps its first window_stage_keep
            // missing experts on the CPU and stages the rest.
            const bool window_stage = window_stage_ok(g, m, T);
            if (window_stage) ++g.stage_clock;
            // Tiled experts are staged at any length: the area holds all a layer can miss (checked while loading).
            const bool stage_ok = ((T >= 32 || m.tiled) && g.stage_slots > 0 && !m.is_kquant && m.eb.total() <= g.stage_slot_bytes) ||
                                  window_stage;
            int cpu_experts = 0;   // missing experts sent to the CPU so far (window staging)
            staged_experts.clear();
            for (int e = 0; e < E; ++e) {
                // a window's missing expert that is still in the staging area runs with the cached ones
                const int staged = (window_stage && !cpu_buckets[(size_t)e].empty()) ? g.find_staged(m, e) : -1;
                const auto& gb = (staged >= 0) ? cpu_buckets[(size_t)e] : gpu_buckets[(size_t)e];
                if (staged >= 0) {
                    if (check_host_experts) check_stage_slot(g, m, e, staged);
                    stats.stage_cache_hits += gb.size();
                }
                if (!gb.empty()) {
                    const uint8_t* base = (staged >= 0) ? g.stage_base(staged) : m.gpu_slot_base(m.expert_to_slot[(size_t)e], m.eb);
                    for (size_t i = 0; i < gb.size(); i += max_gpu_g) {
                        int c = (int)std::min<size_t>(max_gpu_g, gb.size() - i);
                        GpuExpertGroup grp;
                        grp.w1_packed  = base;
                        grp.w1_scale   = base + m.eb.w1_packed;
                        grp.w2_packed  = base + m.eb.w1_packed + m.eb.w1_scale;
                        grp.w2_scale   = base + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
                        grp.tok_offset = tok_off;
                        grp.count      = c;
                        g.h_groups[grp_cnt++] = grp;
                        for (int j = 0; j < c; ++j) {
                            g.h_task_tok[tok_off + j] = gb[i + j].first;
                            g.h_task_wt[tok_off + j]  = gb[i + j].second;
                        }
                        tok_off += c;
                    }
                }
                if (peer.active()) {
                    const auto& pb = peer_buckets[(size_t)e];
                    if (!pb.empty()) {
                        int pslot = m.peer_expert_to_slot[(size_t)e];
                        for (size_t i = 0; i < pb.size(); i += max_peer_g) {
                            int c = (int)std::min<size_t>(max_peer_g, pb.size() - i);
                            GpuExpertGroup grp;
                            grp.w1_packed  = m.peer_w1_p(pslot, m.eb);
                            grp.w1_scale   = m.peer_w1_s(pslot, m.eb);
                            grp.w2_packed  = m.peer_w2_p(pslot, m.eb);
                            grp.w2_scale   = m.peer_w2_s(pslot, m.eb);
                            grp.tok_offset = p_tok_off;
                            grp.count      = c;
                            peer.h_groups[p_grp_cnt++] = grp;
                            for (int j = 0; j < c; ++j) {
                                peer.h_task_tok[p_tok_off + j] = pb[i + j].first;
                                peer.h_task_wt[p_tok_off + j]  = pb[i + j].second;
                            }
                            p_tok_off += c;
                        }
                    }
                }
                const auto& cb = cpu_buckets[(size_t)e];
                if (staged >= 0) continue;
                if (!cb.empty() && stage_ok && nc_fmt_streams(m.slices[(size_t)e].fmt) &&
                    (int)staged_experts.size() < g.stage_slots && (!window_stage || cpu_experts >= window_keep(m))) {
                    staged_experts.push_back(e);   // its groups follow the cached ones (below)
                    stats.staged_expert_lookups += cb.size();
                } else if (!cb.empty()) {
                    ++cpu_experts;
                    for (size_t i = 0; i < cb.size(); i += 8) {
                        int c = (int)std::min<size_t>(8, cb.size() - i);
                        CpuExpertGroup cg;
                        cg.fmt       = m.slices[(size_t)e].fmt;
                        cg.w1_qtype  = m.w1_qtype;
                        cg.w2_qtype  = m.w2_qtype;
                        cg.w1_packed = m.host_w1_p(e);
                        cg.w1_scale  = m.host_w1_s(e);
                        cg.w2_packed = m.host_w2_p(e);
                        cg.w2_scale  = m.host_w2_s(e);
                        cg.count     = c;
                        for (int j = 0; j < c; ++j) {
                            cg.token_idx[j] = cb[i + j].first;
                            cg.weight[j]    = cb[i + j].second;
                        }
                        plan.cpu_groups.push_back(cg);
                    }
                }
            }
            if (!window_stage && !staged_experts.empty()) g.clear_stage_cache();   // these overwrite the area from slot 0 up
            plan.n_gpu_tasks = tok_off;
            plan.n_gpu_groups = grp_cnt;
            plan.n_peer_tasks = p_tok_off;
            plan.n_peer_groups = p_grp_cnt;
            // Staged experts: one H2D copy each (the host slice has the slot layout: w1, w1 scales, w2, w2 scales) on
            // copy_stream, overlapping the mixer, the shared expert and the cached experts queued on `stream`.
            for (size_t si = 0; si < staged_experts.size(); ++si) {
                const int e = staged_experts[si];
                uint8_t* base = g.stage_base(window_stage ? g.take_stage_slot(m, e) : (int)si);
                cudaMemcpyAsync(base, m.host_w1_p(e), m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
                const auto& cb = cpu_buckets[(size_t)e];
                for (size_t i = 0; i < cb.size(); i += max_gpu_g) {
                    int c = (int)std::min<size_t>(max_gpu_g, cb.size() - i);
                    GpuExpertGroup grp;
                    grp.w1_packed  = base;
                    grp.w1_scale   = base + m.eb.w1_packed;
                    grp.w2_packed  = base + m.eb.w1_packed + m.eb.w1_scale;
                    grp.w2_scale   = base + m.eb.w1_packed + m.eb.w1_scale + m.eb.w2_packed;
                    grp.tok_offset = tok_off;
                    grp.count      = c;
                    g.h_groups[grp_cnt + plan.n_stage_groups++] = grp;
                    for (int j = 0; j < c; ++j) {
                        g.h_task_tok[tok_off + j] = cb[i + j].first;
                        g.h_task_wt[tok_off + j]  = cb[i + j].second;
                    }
                    tok_off += c;
                }
            }
            if (!staged_experts.empty()) {
                cudaEventRecord(g.ev_stage, g.copy_stream);
                prof.mark_copy(NcTag::CopyStage, (uint64_t)staged_experts.size() * (uint64_t)m.eb.total());
            }
            plan.n_staged = (int)staged_experts.size();
            if (grp_cnt + plan.n_stage_groups > 0 && map_tasks) {
                // through mapped memory (GpuCtx::mapped; a window has no staged groups and at most T * K tasks): the host buffers
                // stay ordinary, the mapped copy is rewritten only after a later router word, so no event is needed
                const size_t gb = (size_t)(grp_cnt + plan.n_stage_groups) * sizeof(GpuExpertGroup);
                std::memcpy(g.hm(g.map_tasks), g.h_groups, gb);
                std::memcpy(g.hm(g.map_tasks + g.map_tasks_tok), g.h_task_tok, (size_t)tok_off * sizeof(int32_t));
                std::memcpy(g.hm(g.map_tasks + g.map_tasks_wt), g.h_task_wt, (size_t)tok_off * sizeof(float));
                NcCopySegs cs;
                cs.add(g.dm(g.map_tasks), g.d_groups, gb);
                cs.add(g.dm(g.map_tasks + g.map_tasks_tok), g.d_task_tok, (size_t)tok_off * sizeof(int32_t));
                cs.add(g.dm(g.map_tasks + g.map_tasks_wt), g.d_task_wt, (size_t)tok_off * sizeof(float));
                nc_copy_segments(cs, g.stream);
            } else if (grp_cnt + plan.n_stage_groups > 0) {
                cudaMemcpyAsync(g.d_groups, g.h_groups, (size_t)(grp_cnt + plan.n_stage_groups) * sizeof(GpuExpertGroup),
                                cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_tok, g.h_task_tok, (size_t)tok_off * sizeof(int32_t), cudaMemcpyHostToDevice, g.stream);
                cudaMemcpyAsync(g.d_task_wt, g.h_task_wt, (size_t)tok_off * sizeof(float), cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.ev_h2d_groups, g.stream);
                g.h2d_groups_pending = true;
            }
        }

        // Launch Peer GPU experts asynchronously (100% parallel with GPU0 mixer+shared+hot MoE & CPU AVX2!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int islot = peer.in_ring_cur;
            peer.in_ring_cur = (islot + 1) % PeerCtx::RING;
            const int oslot = peer.out_ring_cur;
            peer.out_ring_cur = (oslot + 1) % PeerCtx::RING;
            plan.peer_out_slot = oslot;

            // Ensure GPU0 has finished reading oslot from 4 layers ago (0 us in practice, 100% race-free!)
            if (peer.out_ring_busy[oslot]) {
                cudaEventSynchronize(peer.main_read_ev[oslot]);
                peer.out_ring_busy[oslot] = false;
            }
            cudaSetDevice(peer.dev_id);
            if (peer.in_ring_busy[islot]) {
                cudaEventSynchronize(peer.in_h2d_ev[islot]);
                peer.in_ring_busy[islot] = false;
            }
            uint16_t* dst_bf16 = reinterpret_cast<uint16_t*>(peer.h_latent_in_ring[islot]);
            for (int i = 0; i < n_lat; ++i) dst_bf16[i] = host_f32_to_bf16(h_latf[i]);

            cudaMemsetAsync(peer.d_latent_accum, 0, (size_t)n_lat * sizeof(float), peer.stream);
            cudaMemcpyAsync(peer.d_latent_in, peer.h_latent_in_ring[islot], (size_t)n_lat * sizeof(__nv_bfloat16),
                            cudaMemcpyHostToDevice, peer.stream);
            cudaEventRecord(peer.in_h2d_ev[islot], peer.stream);
            peer.in_ring_busy[islot] = true;

            if (!plan.use_grouped_gpu) {
                const uint8_t* const* pp_w1 = peer.d_w1_ptrs;
                const uint8_t* const* pp_s1 = peer.d_s1_ptrs;
                const uint8_t* const* pp_w2 = peer.d_w2_ptrs;
                const uint8_t* const* pp_s2 = peer.d_s2_ptrs;
                const int32_t*        pp_tk = peer.d_task_tok;
                const float*          pp_wt = peer.d_task_wt;
                if (plan.use_task_pkt && plan.peer_pkt_slot >= 0) {
                    cudaMemcpyAsync(peer.d_task_pkt + plan.peer_pkt_slot,
                                    peer.h_task_pkt + plan.peer_pkt_slot,
                                    sizeof(GpuTaskPacket), cudaMemcpyHostToDevice, peer.stream);
                    pp_w1 = peer.d_task_pkt[plan.peer_pkt_slot].w1_ptrs;
                    pp_s1 = peer.d_task_pkt[plan.peer_pkt_slot].s1_ptrs;
                    pp_w2 = peer.d_task_pkt[plan.peer_pkt_slot].w2_ptrs;
                    pp_s2 = peer.d_task_pkt[plan.peer_pkt_slot].s2_ptrs;
                    pp_tk = peer.d_task_pkt[plan.peer_pkt_slot].tok_idx;
                    pp_wt = peer.d_task_pkt[plan.peer_pkt_slot].weights;
                } else {
                    int pcnt = plan.n_peer_tasks;
                    cudaMemcpyAsync(peer.d_w1_ptrs, peer.h_w1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s1_ptrs, peer.h_s1_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_w2_ptrs, peer.h_w2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_s2_ptrs, peer.h_s2_ptrs, (size_t)pcnt * sizeof(void*), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)pcnt * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                    cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)pcnt * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                }
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        pp_w1, pp_w2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_moe_lat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_batched(
                        peer.d_latent_in, pp_w1, pp_s1, pp_w2, pp_s2, pp_tk, pp_wt,
                        peer.d_moe_inter, peer.d_latent_accum,
                        plan.n_peer_tasks, L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                }
            } else {
                cudaMemcpyAsync(peer.d_groups, peer.h_groups, (size_t)plan.n_peer_groups * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_tok, peer.h_task_tok, (size_t)plan.n_peer_tasks * sizeof(int32_t), cudaMemcpyHostToDevice, peer.stream);
                cudaMemcpyAsync(peer.d_task_wt, peer.h_task_wt, (size_t)plan.n_peer_tasks * sizeof(float), cudaMemcpyHostToDevice, peer.stream);
                cudaEventRecord(peer.ev_h2d_groups, peer.stream);
                peer.h2d_groups_pending = true;
                if (m.is_kquant) {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, peer.d_latent_in, T,
                        peer.d_groups, plan.n_peer_groups, plan.n_peer_tasks,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter,
                        peer.d_moe_lat_q8, peer.d_moe_glat_q8, peer.d_moe_inter_q8, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream);
                } else {
                    nc_mxfp4_experts_gpu_grouped(
                        peer.d_latent_in, peer.d_groups, plan.n_peer_groups,
                        peer.d_task_tok, peer.d_task_wt, peer.d_moe_inter, peer.d_latent_accum,
                        L, cfg.expert_hidden_dim, cfg.clamp_scale, peer.stream,
                        (T >= 32 && nc_grouped_mxfp4_tc_supported(peer.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
                }
            }
            if (peer_direct_signal) {
                plan.peer_wait_seq = ++peer.seq;
                nc_peer_copy_and_signal(peer.d_latent_accum, peer.d_latent_out_peer[oslot], n_lat,
                                        peer.d_blocks_finished, peer.d_done_flag_peer, plan.peer_wait_seq,
                                        peer.stream);
            } else {
                cudaMemcpyAsync(peer.h_latent_out_ring[oslot], peer.d_latent_accum, (size_t)n_lat * sizeof(float),
                                cudaMemcpyDeviceToHost, peer.stream);
                cudaEventRecord(peer.done_ev, peer.stream);
            }
            cudaSetDevice(g.dev_id);
        }

        plan.cpu_async_started = false;
        if (m.tiled && !plan.cpu_groups.empty()) {   // no CPU kernel reads this layout
            std::fprintf(stderr, "[nc] FATAL: %zu experts of %s found no place in the staging area (%d slots, %d tokens)\n", plan.cpu_groups.size(),
                         m.ckpt_prefix.c_str(), g.stage_slots, T);
            std::abort();
        }
        if (!plan.cpu_groups.empty()) {
            const int cslot = g.cpu_ring_cur;
            g.cpu_ring_cur = (cslot + 1) % GpuCtx::CPU_OUT_RING;
            if (g.cpu_ring_busy[cslot]) {
                const int64_t t0 = tr ? NcProfiler::now() : 0;
                cudaEventSynchronize(g.cpu_ring_ev[cslot]);
                if (tr) prof.span(NcSpan::CpuRingWait, t0, NcProfiler::now());
                g.cpu_ring_busy[cslot] = false;
            }
            plan.cpu_slot = cslot;
            float* h_cpu = g.h_latent_cpu_ring[cslot];
            std::memset(h_cpu, 0, (size_t)T * L * sizeof(float));
            if (overlap_cpu) {
                cpu_pool->start_groups_async(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                             h_latf, h_cpu, T, L,
                                             cfg.expert_hidden_dim, cfg.clamp_scale, prof.pool_trace());
                plan.cpu_async_started = true;
            }
        }
        prof3(NcTag::ExpertsPlanH2d);
    }

    // Queues one LRU promotion batch on copy_stream (no wait for g.stream): the first candidates that are not in VRAM yet replace the
    // layer's least recently used experts that this forward did not touch (pre_chunk_lru: the layer's clock before it).
    static bool can_promote(const MoeLayerWeights& m, const std::vector<int>& cands) {
        return !cands.empty() && m.vram_slots > 0 && !m.promo_in_flight && m.promo_ev != nullptr;
    }
    void launch_promotions(GpuCtx& g, MoeLayerWeights& m, const std::vector<int>& cands, int T, uint64_t pre_chunk_lru, NcStats& stats) {
        const int max_b = (T >= 32) ? std::min<int>((int)cands.size(), MoeLayerWeights::MAX_PROMO_BATCH) : 1;
        const uint64_t safe_ts_cap = (T >= 32) ? pre_chunk_lru
                                               : std::min(pre_chunk_lru, m.lru_clock > 40 ? (m.lru_clock - 40) : 0);
        int launched = 0;
        // A page-locked arena (host_registered) is copied straight to the slot. Otherwise the expert goes through the
        // pinned ring: a 3.3 MB host memcpy on this thread (~150 us) before the copy can be queued.
        const bool direct = m.host_registered;
        for (int ci = 0; ci < max_b; ++ci) {
            int cand = cands[(size_t)ci];
            if (m.expert_to_slot[(size_t)cand] >= 0) continue;
            int ri = g.promo_ring_cur;
            if (!direct && (g.h_promo_ring[ri] == nullptr || cudaEventQuery(g.promo_ring_ev[ri]) != cudaSuccess)) break;
            int victim_slot = -1;
            uint64_t best_ts = UINT64_MAX;
            for (int sl = 0; sl < m.vram_slots; ++sl) {
                if (m.slot_to_expert[(size_t)sl] < 0) {
                    bool already_claimed = false;
                    for (int pi = 0; pi < launched; ++pi) {
                        if (m.promo_slots[pi] == sl) { already_claimed = true; break; }
                    }
                    if (!already_claimed) { victim_slot = sl; break; }
                }
                if (m.slot_to_expert[(size_t)sl] >= 0 &&
                    m.slot_last_use[(size_t)sl] <= safe_ts_cap &&
                    m.slot_last_use[(size_t)sl] < best_ts) {
                    best_ts = m.slot_last_use[(size_t)sl];
                    victim_slot = sl;
                }
            }
            if (victim_slot < 0) break;
            int old_e = m.slot_to_expert[(size_t)victim_slot];
            int back_hs = -1;   // exclusive host experts: the host slot the victim is copied back into
            if (m.exclusive_host && old_e >= 0) {
                if (m.free_hslots.empty()) break;
                back_hs = m.free_hslots.back();
                m.free_hslots.pop_back();
            }
            if (old_e >= 0) m.expert_to_slot[(size_t)old_e] = -1;
            m.slot_to_expert[(size_t)victim_slot] = -1;
            if (back_hs >= 0) {
                // before the candidate overwrites the slot (same stream, in order); the arena is page-locked (exclusive
                // layers without page-locking keep their VRAM set static)
                const cudaError_t ce = cudaMemcpyAsync(m.host_arena.get() + (size_t)back_hs * m.host_stride,
                                                       m.gpu_slot_base(victim_slot, m.eb), m.eb.total(),
                                                       cudaMemcpyDeviceToHost, g.copy_stream);
                if (ce != cudaSuccess) {
                    // without the copy back the victim would have no valid copy anywhere once its slot is overwritten
                    std::fprintf(stderr, "[nc] FATAL: an evicted expert could not be copied back (%s)\n", cudaGetErrorString(ce));
                    std::abort();
                }
                m.host_pending[(size_t)old_e] = 1;
            }
            m.promo_victims[launched] = (back_hs >= 0) ? old_e : -1;
            m.promo_vhslots[launched] = back_hs;
            const int staged = m.expert_to_stage.empty() ? -1 : m.expert_to_stage[(size_t)cand];
            if (staged >= 0) {   // no second trip over PCIe; a later rewrite of the staging slot is queued behind this copy
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb), g.stage_base(staged), m.eb.total(),
                                cudaMemcpyDeviceToDevice, g.copy_stream);
            } else if (direct) {
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb), m.host_w1_p(cand), m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
            } else {
                std::memcpy(g.h_promo_ring[ri], m.host_w1_p(cand), m.eb.total());
                cudaMemcpyAsync(m.gpu_slot_base(victim_slot, m.eb),
                                g.h_promo_ring[ri], m.eb.total(),
                                cudaMemcpyHostToDevice, g.copy_stream);
                cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream);
                g.promo_ring_cur = (ri + 1) % GpuCtx::PROMO_RING;
            }
            m.promo_cands[launched] = cand;
            m.promo_slots[launched] = victim_slot;
            m.expert_hits[(size_t)cand] = 0;
            ++launched;
            stats.lru_promotions++;
        }
        if (launched > 0) {
            cudaEventRecord(m.promo_ev, g.copy_stream);
            prof.mark_copy(NcTag::CopyPromote, (uint64_t)launched * (uint64_t)m.eb.total() * (m.exclusive_host ? 2u : 1u));
            m.promo_count = launched;
            m.promo_in_flight = true;
        }
    }

    // Phase 3: run GPU routed experts, merge CPU cold experts, latent RMSNorm -> up_proj, async LRU promotion
    void finish_moe_routed(GpuCtx& g, MoeLayerWeights& m, const NcConfig& cfg,
                           __nv_bfloat16* routed_out, int T,
                           NcStats& stats, MoeDispatchPlan& plan) {
        const int L = cfg.expert_latent_dim;
        const int I = cfg.expert_hidden_dim;
        const bool fixed = window_fixed(m, T), mx = fixed && m.mx_cores;

        if (plan.n_gpu_tasks > 0) {
            const uint8_t* const* dp_w1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w1_ptrs : g.d_w1_ptrs;
            const uint8_t* const* dp_s1 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s1_ptrs : g.d_s1_ptrs;
            const uint8_t* const* dp_w2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].w2_ptrs : g.d_w2_ptrs;
            const uint8_t* const* dp_s2 = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].s2_ptrs : g.d_s2_ptrs;
            const int32_t*        dp_tk = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].tok_idx : g.d_task_tok;
            const float*          dp_wt = plan.use_task_pkt ? g.d_task_pkt[plan.pkt_slot].weights : g.d_task_wt;

            if (m.tiled) {
                if (!plan.use_grouped_gpu)
                    nc_tq_experts_packet(m.w1_qtype, m.w2_qtype, g.d_latent_in, dp_w1, dp_w2, dp_tk, dp_wt, plan.n_gpu_tasks, g.d_moe_inter,
                                         g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
                else
                    nc_tq_experts_groups(m.w1_qtype, m.w2_qtype, g.d_latent_in, g.d_groups, plan.n_gpu_groups, std::min(T, 8), g.d_task_tok, g.d_task_wt,
                                         g.d_moe_inter, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            } else if (m.is_kquant) {
                if (!plan.use_grouped_gpu) {
                    nc_kquant_experts_gpu_batched(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        dp_w1, dp_w2, dp_tk, dp_wt,
                        g.d_moe_inter, g.d_moe_lat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream,
                        (T == 1) ? g.d_moe_lat_q8 : nullptr);
                } else {
                    nc_kquant_experts_gpu_grouped(
                        m.w1_qtype, m.w2_qtype, g.d_latent_in, T,
                        g.d_groups, plan.n_gpu_groups, plan.n_gpu_tasks,
                        g.d_task_tok, g.d_task_wt, g.d_moe_inter,
                        g.d_moe_lat_q8, g.d_moe_glat_q8, g.d_moe_inter_q8, g.d_latent_accum,
                        L, I, cfg.clamp_scale, g.stream);
                }
            } else if (mx) {
                if (!plan.use_grouped_gpu)
                    nc_mx_experts_packet(g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2, dp_tk, dp_wt, plan.n_gpu_tasks, g.d_moe_inter, g.d_latent_fixed, L, I,
                                         cfg.clamp_scale, g.stream);
                else
                    nc_mx_experts_groups(g.d_latent_in, g.d_groups, plan.n_gpu_groups, T, g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_fixed, L, I,
                                         cfg.clamp_scale, g.stream);
            } else if (!plan.use_grouped_gpu) {
                nc_mxfp4_experts_gpu_batched(
                    g.d_latent_in, dp_w1, dp_s1, dp_w2, dp_s2,
                    dp_tk, dp_wt, g.d_moe_inter, g.d_latent_accum,
                    plan.n_gpu_tasks, L, I, cfg.clamp_scale, g.stream);
            } else {
                nc_mxfp4_experts_gpu_grouped(
                    g.d_latent_in, g.d_groups, plan.n_gpu_groups,
                    g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                    L, I, cfg.clamp_scale, g.stream,
                    (T >= 32 && nc_grouped_mxfp4_tc_supported(g.sm_version) && !m.slices.empty() && m.slices[0].fmt == ExpertFmt::MXFP4));
            }
            // one group per cached expert at T <= 8 (a group holds up to 8 tokens), one task per expert at T == 1
            prof3(NcTag::ExpertsKernel,
                  (uint64_t)(plan.use_grouped_gpu ? plan.n_gpu_groups : plan.n_gpu_tasks) * (uint64_t)m.eb.total());
        }

        if (plan.n_stage_groups > 0) {
            // the staged experts' copies (copy_stream) must have landed
            cudaStreamWaitEvent(g.stream, g.ev_stage, 0);
            prof3(NcTag::ExpertsStageWait);
            if (m.tiled) nc_tq_experts_groups(m.w1_qtype, m.w2_qtype, g.d_latent_in, g.d_groups + plan.n_gpu_groups, plan.n_stage_groups, std::min(T, 8),
                                              g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            else if (mx) nc_mx_experts_groups(g.d_latent_in, g.d_groups + plan.n_gpu_groups, plan.n_stage_groups, T, g.d_task_tok, g.d_task_wt, g.d_moe_inter,
                                              g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            else nc_mxfp4_experts_gpu_grouped(
                g.d_latent_in, g.d_groups + plan.n_gpu_groups, plan.n_stage_groups,
                g.d_task_tok, g.d_task_wt, g.d_moe_inter, g.d_latent_accum,
                L, I, cfg.clamp_scale, g.stream,
                T >= 32 && nc_grouped_mxfp4_tc_supported(g.sm_version));   // a window's groups hold <= 8 tokens
            prof3(NcTag::ExpertsStaged, (uint64_t)plan.n_staged * (uint64_t)m.eb.total());
        }
        if (plan.n_stage_tasks > 0) {
            // T == 1 window staging (sync_and_dispatch_moe): the staged experts' own packet, once their copies landed
            cudaStreamWaitEvent(g.stream, g.ev_stage, 0);
            const GpuTaskPacket* sp = g.d_task_pkt + plan.stage_pkt_slot;
            if (m.tiled) nc_tq_experts_packet(m.w1_qtype, m.w2_qtype, g.d_latent_in, sp->w1_ptrs, sp->w2_ptrs, sp->tok_idx, sp->weights, plan.n_stage_tasks,
                                              g.d_moe_inter, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            else if (mx) nc_mx_experts_packet(g.d_latent_in, sp->w1_ptrs, sp->s1_ptrs, sp->w2_ptrs, sp->s2_ptrs, sp->tok_idx, sp->weights, plan.n_stage_tasks,
                                              g.d_moe_inter, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            else nc_mxfp4_experts_gpu_batched(
                g.d_latent_in, sp->w1_ptrs, sp->s1_ptrs, sp->w2_ptrs, sp->s2_ptrs, sp->tok_idx, sp->weights,
                g.d_moe_inter, g.d_latent_accum, plan.n_stage_tasks, L, I, cfg.clamp_scale, g.stream);
            prof3(NcTag::ExpertsStaged, (uint64_t)plan.n_stage_tasks * (uint64_t)m.eb.total());
        }
        if (fixed) nc_moe_accum_to_f32(g.d_latent_fixed, g.d_latent_accum, (int64_t)T * L, g.stream);

        prof2(NcTag::MoeExperts);
        if (g.use_map(T, GpuCtx::MAP_ROUTER) && ((g.map_flush & 4u) || ((g.map_flush & 1u) && !plan.cpu_groups.empty()))) submit_queued(g);
        const bool tr = prof.tracing();

        // PR #4: join Peer GPU output EXACTLY ONCE here after primary GPU experts launch (true 3-way GPU0 + GPU1 + CPU overlap!)
        if (plan.n_peer_tasks > 0 && peer.active()) {
            const int n_lat = T * L;
            const int oslot = plan.peer_out_slot;
            if (peer_direct_signal) {
                nc_wait_flag_ge(peer.d_done_flag_main, plan.peer_wait_seq, g.stream);
                nc_add_f32(g.d_latent_accum, peer.d_latent_out_main[oslot], (int64_t)n_lat, g.stream);
            } else {
                cudaEventSynchronize(peer.done_ev);
                cudaMemcpyAsync(g.d_latent_cpu_in, peer.h_latent_out_ring[oslot], (size_t)n_lat * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)n_lat, g.stream);
            }
            cudaEventRecord(peer.main_read_ev[oslot], g.stream);
            peer.out_ring_busy[oslot] = true;
        }

        if (!plan.cpu_groups.empty()) {
            float* h_cpu = g.h_latent_cpu_ring[plan.cpu_slot];
            int cpu_toks = 0;
            if (tr) for (const auto& cg : plan.cpu_groups) cpu_toks += cg.count;
            const uint64_t cpu_bytes = (uint64_t)plan.cpu_groups.size() * (uint64_t)m.eb.total();
            if (plan.cpu_async_started) {
                const int64_t t_cpu0 = tr ? NcProfiler::now() : 0;
                cpu_pool->wait_groups_async();
                if (tr) {
                    const int64_t t_cpu1 = NcProfiler::now();
                    prof.span(NcSpan::CpuWait, t_cpu0, t_cpu1);
                    prof.pool_job((int)plan.cpu_groups.size(), cpu_toks, cpu_bytes, t_cpu0, t_cpu1);
                }
                plan.cpu_async_started = false;
            } else {
                const float* h_lat_sync = (T == 1 && cfg.num_experts_per_tok <= GpuTaskPacket::MAX_K && g.h_router_d2h != nullptr)
                                        ? reinterpret_cast<const float*>(g.h_router_d2h + 128) : g.h_latent_in;
                const int64_t t_cpu0 = tr ? NcProfiler::now() : 0;
                cpu_pool->run_groups(plan.cpu_groups.data(), (int)plan.cpu_groups.size(),
                                     h_lat_sync, h_cpu, T, L, I, cfg.clamp_scale, prof.pool_trace());
                if (tr) {
                    const int64_t t_cpu1 = NcProfiler::now();
                    prof.span(NcSpan::CpuSync, t_cpu0, t_cpu1);
                    prof.pool_job((int)plan.cpu_groups.size(), cpu_toks, cpu_bytes, t_cpu0, t_cpu1);
                }
            }
            if (g.use_map(T, GpuCtx::MAP_CPU)) {
                // the add reads the CPU output from mapped memory (GpuCtx::mapped); the ring slot is free again at once
                std::memcpy(g.hm(g.map_cpu), h_cpu, (size_t)T * L * sizeof(float));
                nc_add_f32(g.d_latent_accum, reinterpret_cast<const float*>(g.dm(g.map_cpu)), (int64_t)T * L, g.stream);
            } else {
                cudaMemcpyAsync(g.d_latent_cpu_in, h_cpu, (size_t)T * L * sizeof(float),
                                cudaMemcpyHostToDevice, g.stream);
                cudaEventRecord(g.cpu_ring_ev[plan.cpu_slot], g.stream);
                g.cpu_ring_busy[plan.cpu_slot] = true;
                nc_add_f32(g.d_latent_accum, g.d_latent_cpu_in, (int64_t)T * L, g.stream);
            }
        }

        prof3(NcTag::CpuJoinH2dAdd);
        prof2(NcTag::MoeCpuJoin);

        uint8_t* lat_q8 = (T == 1 && nc_qtype_is_kquant(m.up_proj.qtype)) ? g.d_act_q8 : nullptr;
        nc_rmsnorm_f32_to_bf16(g.d_latent_accum, m.latent_norm, g.d_latent_normed, T, L, cfg.norm_eps, g.stream, lat_q8);
        prof3(NcTag::LatentNorm);
        linear(g, g.d_latent_normed, m.up_proj, routed_out, T, lat_q8);
        prof3(NcTag::UpProj, nc_prof_weight_bytes(m.up_proj));
        prof2(NcTag::MoeTail);

        // Async non-blocking LRU promotion batch over pinned ring + g.copy_stream (zero g.stream compute stall!)
        const bool promote = can_promote(m, plan.promote_candidates);
        if (g.use_map(T, GpuCtx::MAP_ROUTER) &&
            (((g.map_flush & 8u) && !plan.cpu_groups.empty()) || ((g.map_flush & 16u) && promote))) {
            submit_queued(g);   // the tail runs on the GPU while the host copies the promotion or queues on
        }
        const int64_t t_promo0 = tr ? NcProfiler::now() : 0;
        if (promote) launch_promotions(g, m, plan.promote_candidates, T, plan.pre_chunk_lru, stats);
        if (tr && stats.lru_promotions != plan.st_promos0) prof.span(NcSpan::Promote, t_promo0, NcProfiler::now());
        if (prof.on()) {
            int cpu_toks = 0;
            for (const auto& cg : plan.cpu_groups) cpu_toks += cg.count;
            prof.moe_layer(T, (int)(stats.total_expert_lookups - plan.st_lookups0), (int)(stats.vram_expert_hits - plan.st_hits0),
                           (int)(stats.cpu_expert_misses - plan.st_misses0), (int)plan.cpu_groups.size(), cpu_toks,
                           plan.n_gpu_tasks, plan.n_gpu_groups, plan.n_staged, (int)(stats.lru_promotions - plan.st_promos0));
        }
    }

    // ---- Prompt passes: several chunks through one layer before the next layer starts ----
    //
    // A prompt chunk routes to nearly every expert of a layer, so chunk by chunk each of them brings the same ~290 missing experts over
    // PCIe (~1 GB per layer).  A pass takes up to super_tokens tokens = several chunks: in every block the chunks run one after the other
    // through the router and the mixer (the mixer's state and the KV cache go from chunk to chunk as before), then the experts of all
    // of them at once, then the rest of the block chunk by chunk.  Every chunk sees the kernels, inputs and chunk boundaries it would
    // see alone, so the pass changes no value; the token sums over the experts do not depend on the grouping (nc_mxfp4_experts_tiled).
    struct PromptStage {
        int ring = 0;                 // GpuCtx::stage_ring index
        std::vector<int> experts;     // slot i of the group holds experts[i]
    };
    struct PromptLayer {
        MoeLayerWeights* m = nullptr;
        std::vector<PromptStage> staged;
        std::vector<uint8_t> is_staged;   // per expert
    };
    struct PromptRange { int off, n; };   // one chunk of the pass
    std::vector<std::vector<std::pair<int, float>>> prompt_buckets;   // per expert: (token of the pass, weight)

    // Copies up to stage_group_slots experts into the next group of the ring. False: that group still waits for its kernels to be queued.
    bool push_stage_group(GpuCtx& g, PromptLayer& pl, const int* experts, int n) {
        GpuCtx::StageGroup& sg = g.stage_ring[g.stage_ring_head];
        if (sg.filled) return false;
        if (sg.has_used) cudaStreamWaitEvent(g.copy_stream, sg.used, 0);
        const MoeLayerWeights& m = *pl.m;
        PromptStage st;
        st.ring = g.stage_ring_head;
        st.experts.assign(experts, experts + n);
        uint8_t* base = g.d_stage_pool + (size_t)st.ring * g.stage_group_slots * g.stage_slot_bytes;
        for (int i = 0; i < n; ++i) {
            cudaMemcpyAsync(base + (size_t)i * g.stage_slot_bytes, m.host_w1_p(experts[i]), m.eb.total(), cudaMemcpyHostToDevice, g.copy_stream);
            pl.is_staged[(size_t)experts[i]] = 1;
        }
        cudaEventRecord(sg.copied, g.copy_stream);
        prof.mark_copy(NcTag::CopyStage, (uint64_t)n * (uint64_t)m.eb.total());
        sg.filled = true;
        g.stage_ring_head = (g.stage_ring_head + 1) % GpuCtx::STAGE_GROUPS;
        pl.staged.push_back(std::move(st));
        return true;
    }

    // Starts the copies of a layer whose router has not run yet: the missing experts that a pass of n_tok tokens is all but sure to need
    // (by their share of the layer's recent prompt lookups), at most kEarlyGroups groups - enough to keep the link busy until the router's
    // answer is there.  The rest is copied on demand.
    static constexpr int   kEarlyGroups = 2;
    static constexpr float kEarlyMinTasks = 4.0f;
    void stage_early(GpuCtx& g, PromptLayer& pl, int n_tok, int K) {
        MoeLayerWeights& m = *pl.m;
        if (m.promo_in_flight) {   // launched by the previous pass or by decode; its commit moves experts between VRAM and host slots
            const cudaError_t pe = cudaEventSynchronize(m.promo_ev);
            if (pe != cudaSuccess) {
                std::fprintf(stderr, "[nc] FATAL: an expert promotion batch failed (%s)\n", cudaGetErrorString(pe));
                std::abort();
            }
            commit_promotions(m);
        }
        if (m.prompt_share.empty()) {
            uint64_t sum = 0;
            for (uint64_t h : m.profile_hits) sum += h;
            m.prompt_share.assign(m.slices.size(), 0.0f);
            for (size_t e = 0; sum > 0 && e < m.profile_hits.size(); ++e) m.prompt_share[e] = (float)((double)m.profile_hits[e] / (double)sum);
        }
        std::vector<std::pair<float, int>> want;
        for (int e = 0; e < (int)m.slices.size(); ++e) {
            const float tasks = m.prompt_share[(size_t)e] * (float)n_tok * (float)K;
            if (m.expert_to_slot[(size_t)e] < 0 && tasks >= kEarlyMinTasks) want.push_back({tasks, e});
        }
        const size_t cap = (size_t)kEarlyGroups * g.stage_group_slots;
        if (want.size() > cap) {
            std::partial_sort(want.begin(), want.begin() + (std::ptrdiff_t)cap, want.end(), std::greater<>());
            want.resize(cap);
        }
        std::vector<int> ids;
        for (size_t i = 0; i < want.size(); i += (size_t)g.stage_group_slots) {
            ids.clear();
            for (size_t j = i; j < std::min(want.size(), i + (size_t)g.stage_group_slots); ++j) ids.push_back(want[j].second);
            if (!push_stage_group(g, pl, ids.data(), (int)ids.size())) break;
        }
    }

    // The router of one chunk of a pass: expert ids and weights to the host, the latents stay on the device.
    void queue_prompt_router(GpuCtx& g, const MoeLayerWeights& m, const NcConfig& cfg, const __nv_bfloat16* shortcut_in, PromptRange r, int sub) {
        const int L = cfg.expert_latent_dim, K = cfg.num_experts_per_tok;
        const size_t at = 2 * (size_t)r.off * K, n = (size_t)r.n * K;   // the chunk's ids, then its weights
        linear(g, shortcut_in, m.gate, g.d_router_logits, r.n);
        prof3(NcTag::RouterGate, nc_prof_weight_bytes(m.gate));
        nc_moe_router_topk(g.d_router_logits, m.router_biases, g.d_topk_ids + at, reinterpret_cast<float*>(g.d_topk_ids + at + n),
                           r.n, cfg.num_experts, K, cfg.routed_scale, cfg.router_bias_in_score_space, g.stream);
        prof3(NcTag::RouterTopk);
        linear(g, shortcut_in, m.down_proj, g.d_latent_in + (size_t)r.off * L, r.n);
        prof3(NcTag::RouterDownProj, nc_prof_weight_bytes(m.down_proj));
        // the host reads it as soon as the word is there; an event would complete only with everything submitted together with it
        NcCopySegs cs;
        cs.add(g.d_topk_ids + at, g.d_pass_lists + g.pass_router_at + at * sizeof(int32_t), 2 * n * sizeof(int32_t));
        nc_copy_segments(cs, g.stream, reinterpret_cast<unsigned int*>(g.d_pass_lists + g.pass_flag_at + (size_t)sub * 64), g.pass_seq);
        submit_queued(g);
        prof3(NcTag::RouterD2h);
    }

    // The experts of a whole pass: waits for the chunks' router outputs, plans, queues the cached experts, then group after group the
    // staged ones (early groups first, then what the early choice missed), and starts the next MoE layer's early copies.
    // Leaves the token sums in d_latent_fixed.  promote: the experts to move into VRAM after this layer.
    bool run_prompt_experts(GpuCtx& g, PromptLayer& pl, PromptLayer* next, const NcConfig& cfg, const std::vector<PromptRange>& subs, int n_tok,
                            int promote_thresh, NcStats& stats, std::vector<int>& promote, std::string& err) {
        MoeLayerWeights& m = *pl.m;
        const int L = cfg.expert_latent_dim, I = cfg.expert_hidden_dim, E = cfg.num_experts, K = cfg.num_experts_per_tok;
        const bool tr = prof.tracing();
        const uint64_t hits0 = stats.vram_expert_hits, look0 = stats.total_expert_lookups, miss0 = stats.cpu_expert_misses;

        prompt_buckets.resize((size_t)E);
        for (auto& b : prompt_buckets) b.clear();
        for (size_t s = 0; s < subs.size(); ++s) {
            const int64_t t0 = tr ? NcProfiler::now() : 0;
            cudaError_t e_router;
            if (!await_word(g, reinterpret_cast<volatile const unsigned int*>(g.h_pass_lists + g.pass_flag_at + s * 64), g.pass_seq, e_router)) {
                err = std::string("prompt pass: the router's output never reached the host: ") + cudaGetErrorString(e_router);
                return false;
            }
            const int64_t t1 = tr ? NcProfiler::now() : 0;
            if (tr) prof.span(NcSpan::RouterWait, t0, t1);
            const int n = subs[s].n * K;
            const int32_t* ids = reinterpret_cast<const int32_t*>(g.h_pass_lists + g.pass_router_at) + 2 * (size_t)subs[s].off * K;
            const float* wts = reinterpret_cast<const float*>(ids + n);
            for (int i = 0; i < n; ++i)
                if (ids[i] >= 0 && ids[i] < E) prompt_buckets[(size_t)ids[i]].push_back({subs[s].off + i / K, wts[i]});
            if (tr) prof.span(NcSpan::Plan, t1, NcProfiler::now());
        }
        const int64_t t_plan0 = tr ? NcProfiler::now() : 0;
        if (g.h2d_groups_pending) {   // the previous layer's lists: read long ago, its kernels came before this layer's router
            cudaEventSynchronize(g.ev_h2d_groups);
            g.h2d_groups_pending = false;
        }

        // residency statistics, the LRU clock, promotion candidates, the on-demand list
        std::vector<int> late;
        std::vector<std::pair<uint32_t, int>> hot;
        const bool can_move = promote_thresh > 0 && !m.pinned_mxfp4_no_host && m.vram_slots > 0;
        for (int e = 0; e < E; ++e) {
            const uint32_t c = (uint32_t)prompt_buckets[(size_t)e].size();
            m.prompt_share[(size_t)e] = 0.5f * m.prompt_share[(size_t)e] + 0.5f * (float)c / ((float)n_tok * (float)K);
            if (c == 0) continue;
            stats.total_expert_lookups += c;
            if ((size_t)e < m.profile_hits.size()) m.profile_hits[(size_t)e] += c;
            const int slot = m.expert_to_slot[(size_t)e];
            if (slot >= 0) {
                stats.vram_expert_hits += c;
                m.slot_last_use[(size_t)slot] = ++m.lru_clock;
                continue;
            }
            stats.cpu_expert_misses += c;
            stats.staged_expert_lookups += c;
            if (!pl.is_staged[(size_t)e]) late.push_back(e);
            if (can_move) {
                m.expert_hits[(size_t)e] += c;
                if (m.expert_hits[(size_t)e] >= (uint32_t)promote_thresh) hot.push_back({m.expert_hits[(size_t)e], e});
            }
        }
        const size_t max_promo = std::min<size_t>(hot.size(), MoeLayerWeights::MAX_PROMO_BATCH);
        std::partial_sort(hot.begin(), hot.begin() + (std::ptrdiff_t)max_promo, hot.end(), std::greater<>());
        promote.clear();
        for (size_t i = 0; i < max_promo; ++i) promote.push_back(hot[i].second);

        // one task list: the cached experts' groups, then those of every staged group; groups start at multiples of 16 tasks
        int tok = 0, grp = 0;
        auto add_expert = [&](int e, const uint8_t* base) {
            const auto& b = prompt_buckets[(size_t)e];
            for (size_t i = 0; i < b.size(); i += 64) {
                GpuExpertGroup q;
                q.w1_packed = base;
                q.w1_scale = base + m.eb.w1_packed;
                q.w2_packed = q.w1_scale + m.eb.w1_scale;
                q.w2_scale = q.w2_packed + m.eb.w2_packed;
                q.tok_offset = tok;
                q.count = (int)std::min<size_t>(64, b.size() - i);
                for (int j = 0; j < q.count; ++j) { g.h_task_tok[tok + j] = b[i + j].first; g.h_task_wt[tok + j] = b[i + j].second; }
                for (tok += q.count; (tok & 15) != 0; ++tok) { g.h_task_tok[tok] = 0; g.h_task_wt[tok] = 0.0f; }
                g.h_groups[grp++] = q;
            }
        };
        struct Batch { int first, n, experts; };
        std::vector<Batch> batches;
        for (int e = 0; e < E; ++e) {
            const int slot = m.expert_to_slot[(size_t)e];
            if (slot >= 0) add_expert(e, m.gpu_slot_base(slot, m.eb));
        }
        const int n_cached = grp;
        auto add_batch = [&](int ring, const int* experts, int n) {
            const uint8_t* base = g.d_stage_pool + (size_t)ring * g.stage_group_slots * g.stage_slot_bytes;
            const int first = grp;
            for (int i = 0; i < n; ++i) add_expert(experts[i], base + (size_t)i * g.stage_slot_bytes);
            batches.push_back({first, grp - first, n});
        };
        const size_t n_early = pl.staged.size();
        for (const PromptStage& st : pl.staged) add_batch(st.ring, st.experts.data(), (int)st.experts.size());
        const size_t n_late = (late.size() + (size_t)g.stage_group_slots - 1) / (size_t)g.stage_group_slots;
        auto late_group = [&](size_t i) {
            const size_t a = i * (size_t)g.stage_group_slots;
            return std::pair<const int*, int>(late.data() + a, (int)std::min(late.size() - a, (size_t)g.stage_group_slots));
        };
        for (size_t i = 0; i < n_late; ++i) {
            const auto lg = late_group(i);
            add_batch((g.stage_ring_head + (int)i) % GpuCtx::STAGE_GROUPS, lg.first, lg.second);
        }

        cudaMemsetAsync(g.d_latent_fixed, 0, (size_t)n_tok * L * sizeof(long long), g.stream);
        if (grp > 0) {
            std::memcpy(g.h_pass_lists, g.h_groups, (size_t)grp * sizeof(GpuExpertGroup));
            std::memcpy(g.h_pass_lists + g.pass_tok_at, g.h_task_tok, (size_t)tok * sizeof(int32_t));
            std::memcpy(g.h_pass_lists + g.pass_wt_at, g.h_task_wt, (size_t)tok * sizeof(float));
            nc_copy_mapped(g.d_pass_lists, g.d_groups, (size_t)grp * sizeof(GpuExpertGroup), g.stream);
            nc_copy_mapped(g.d_pass_lists + g.pass_tok_at, g.d_task_tok, (size_t)tok * sizeof(int32_t), g.stream);
            nc_copy_mapped(g.d_pass_lists + g.pass_wt_at, g.d_task_wt, (size_t)tok * sizeof(float), g.stream);
            cudaEventRecord(g.ev_h2d_groups, g.stream);
            g.h2d_groups_pending = true;
        }
        prof3(NcTag::ExpertsPlanH2d);
        auto run_groups = [&](int first, int n) {
            if (n > 0 && m.tiled) nc_tq_experts_tiled(m.w1_qtype, m.w2_qtype, g.d_latent_in, g.d_groups + first, g.h_groups + first, n, g.d_task_tok, g.d_task_wt,
                                                      g.d_latent_tiled, g.d_moe_inter, g.moe_scratch_tasks, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
            else if (n > 0) nc_mxfp4_experts_tiled(g.d_latent_in, g.d_groups + first, g.h_groups + first, n, g.d_task_tok, g.d_task_wt, g.d_latent_tiled,
                                              g.d_moe_inter, g.moe_scratch_tasks, g.d_latent_fixed, L, I, cfg.clamp_scale, g.stream);
        };
        run_groups(0, n_cached);
        prof3(NcTag::ExpertsKernel);
        size_t pushed = 0;
        for (size_t i = 0; i < n_early + n_late; ++i) {
            // keep the copies of the on-demand groups ahead of the kernels: a group can be refilled once its last kernels are queued
            while (i >= n_early && pushed < n_late) {
                const auto lg = late_group(pushed);
                if (!push_stage_group(g, pl, lg.first, lg.second)) break;
                ++pushed;
            }
            GpuCtx::StageGroup& sg = g.stage_ring[pl.staged[i].ring];
            cudaStreamWaitEvent(g.stream, sg.copied, 0);
            prof3(NcTag::ExpertsStageWait);
            run_groups(batches[i].first, batches[i].n);
            cudaEventRecord(sg.used, g.stream);
            sg.has_used = true;
            sg.filled = false;
            prof3(NcTag::ExpertsStaged, (uint64_t)batches[i].experts * (uint64_t)m.eb.total());
        }
        if (next) stage_early(g, *next, n_tok, K);
        prof2(NcTag::MoeExperts);
        if (tr) prof.span(NcSpan::Plan, t_plan0, NcProfiler::now());
        if (prof.on()) {
            int n_staged = 0;
            for (const PromptStage& st : pl.staged) n_staged += (int)st.experts.size();
            prof.moe_layer(n_tok, (int)(stats.total_expert_lookups - look0), (int)(stats.vram_expert_hits - hits0), (int)(stats.cpu_expert_misses - miss0),
                           0, 0, tok, grp, n_staged, can_promote(m, promote) ? (int)promote.size() : 0);
        }
        return true;
    }

    // All blocks for the n_tok tokens whose embeddings are in d_streams (chunks subs, first position pos0).  dump_dir: --dump-taps, or empty.
    bool run_prompt_blocks(GpuCtx& g, const NcConfig& cfg, const std::vector<PromptRange>& subs, int n_tok, int pos0, const NcEngineOpts& opts,
                           NcStats& stats, const std::string& dump_dir, std::string& err) {
        const int H = cfg.dim, R = cfg.num_residuals, L = cfg.expert_latent_dim;
        const float mf = cfg.wide_max_forget;
        const bool pb = cfg.is_gguf;   // GGUF holds the residual connections' factors, the safetensors their logits
        std::vector<PromptLayer> layers;
        for (BlockWeights& bw : blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            PromptLayer pl;
            pl.m = &bw.moe;
            pl.is_staged.assign((size_t)cfg.num_experts, 0);
            layers.push_back(std::move(pl));
        }
        g.clear_stage_cache();
        for (GpuCtx::StageGroup& sg : g.stage_ring) {
            if (!sg.filled) continue;   // a pass that ended with an error left copies nobody will read
            cudaStreamSynchronize(g.copy_stream);
            sg.filled = false;
        }
        if (!layers.empty()) stage_early(g, layers[0], n_tok, cfg.num_experts_per_tok);

        size_t li = 0;
        std::vector<int> promote;
        for (int b = 0; b < (int)blocks.size(); ++b) {
            BlockWeights& bw = blocks[(size_t)b];
            const bool moe = bw.spec.ffn == FfnKind::MOE;
            prof.set_block(b);
            const uint64_t lru0 = bw.moe.lru_clock;
            ++g.pass_seq;                       // this block's router words
            auto ffn_shared = [&](float* streams, int n) {
                nc_wide_read_rmsnorm(streams, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, n, H, R, cfg.norm_eps, g.stream, pb);
                prof3(NcTag::FfnNorm);
                queue_moe_shared(g, bw.moe, cfg, g.d_ffn_in, g.d_shared_out, n);
                prof2(NcTag::MoeShared);
            };
            for (size_t s = 0; s < subs.size(); ++s) {
                const PromptRange r = subs[s];
                float* streams = g.d_streams + (size_t)r.off * R * H;
                if (moe) {   // the router and the mixer read the same streams
                    nc_wide_read2_rmsnorm(streams, {bw.moe.d_shortcut_read_logit, bw.moe.shortcut_pre_norm, g.d_shortcut},
                                          {bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed}, r.n, H, R, cfg.norm_eps, g.stream, pb);
                    prof3(NcTag::ShortcutNorm);
                    queue_prompt_router(g, bw.moe, cfg, g.d_shortcut, r, (int)s);
                    prof2(NcTag::MoeRouter);
                } else {
                    nc_wide_read_rmsnorm(streams, bw.attn_conn.d_read_logit, bw.attn_norm, g.d_normed, r.n, H, R, cfg.norm_eps, g.stream, pb);
                    prof3(NcTag::AttnNorm);
                }
                if (bw.spec.mixer == MixerKind::GDP) {
                    run_gdp_mixer(g, bw.gdp, gdp_states[(size_t)bw.spec.gdp_idx], cfg, g.d_normed, g.d_mixer_out, r.n);
                } else {
                    run_dsa_mixer(g, bw.dsa, dsa_caches[(size_t)bw.spec.dsa_idx], cfg, g.d_normed, g.d_mixer_out, pos0 + r.off, r.n);
                }
                nc_wide_write(streams, g.d_mixer_out, nullptr, bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit, mf, r.n, H, R, g.stream, pb);
                prof3(NcTag::AttnWrite);
                prof2(NcTag::Mixer);
                if (bw.spec.ffn != FfnKind::DENSE) continue;   // MoE: after the loop; some blocks have no FFN
                nc_wide_read_rmsnorm(streams, bw.ffn_conn.d_read_logit, bw.ffn_norm, g.d_ffn_in, r.n, H, R, cfg.norm_eps, g.stream, pb);
                prof3(NcTag::DenseNorm);
                linear(g, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, r.n);
                prof3(NcTag::DenseW1, nc_prof_weight_bytes(bw.dense.w1));
                nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)r.n * cfg.hidden_dim, cfg.clamp_scale, g.stream);
                prof3(NcTag::DenseAct);
                linear(g, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, r.n);
                prof3(NcTag::DenseW2, nc_prof_weight_bytes(bw.dense.w2));
                nc_wide_write(streams, g.d_ffn_out, nullptr, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit, mf, r.n, H, R, g.stream, pb);
                prof3(NcTag::DenseWrite);
                prof2(NcTag::DenseFfn);
            }
            if (moe) {
                // one chunk: its shared expert runs while the first staged experts still arrive; several chunks: d_shared_out holds one
                const bool shared_first = subs.size() == 1;
                if (shared_first) ffn_shared(g.d_streams, subs[0].n);
                PromptLayer& pl = layers[li++];
                if (!run_prompt_experts(g, pl, li < layers.size() ? &layers[li] : nullptr, cfg, subs, n_tok, opts.promote_thresh, stats, promote, err)) return false;
                for (const PromptRange r : subs) {
                    float* streams = g.d_streams + (size_t)r.off * R * H;
                    nc_moe_accum_to_f32(g.d_latent_fixed + (size_t)r.off * L, g.d_latent_accum, (int64_t)r.n * L, g.stream);
                    nc_rmsnorm_f32_to_bf16(g.d_latent_accum, bw.moe.latent_norm, g.d_latent_normed, r.n, L, cfg.norm_eps, g.stream, nullptr);
                    prof3(NcTag::LatentNorm);
                    linear(g, g.d_latent_normed, bw.moe.up_proj, g.d_routed_out, r.n);
                    prof3(NcTag::UpProj, nc_prof_weight_bytes(bw.moe.up_proj));
                    prof2(NcTag::MoeTail);
                    if (!shared_first) ffn_shared(streams, r.n);
                    nc_wide_write(streams, g.d_routed_out, g.d_shared_out, bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit, mf, r.n, H, R, g.stream, pb);
                    prof3(NcTag::FfnWrite);
                    prof2(NcTag::MoeWrite);
                }
                if (can_promote(bw.moe, promote)) launch_promotions(g, bw.moe, promote, n_tok, lru0, stats);
            }
            prof1(NcTag::Block);
            if (!dump_dir.empty()) dump_block_streams(0, g.d_streams + (size_t)subs.back().off * R * H, (size_t)subs.back().n * R * H, b, dump_dir);
        }
        return true;
    }

    // Batched MTP forward (T=1 for drafting/boundary, a chunk for the prefill's KV catch-up).  out_h null: nobody reads the block's
    // output, the tokens only have to be in the MTP attention's cache - the pass ends there, without attention or experts.
    // emb_from >= 0: the tokens' embeddings are in the current staging buffer from that row on (the trunk forward put them there).
    void run_mtp_batch(GpuCtx& gl, const NcConfig& cfg, const int* tok_ids, const __nv_bfloat16* prev_h,
                       int T, __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                       bool is_speculative_draft = false, int emb_from = -1,
                       const int* cache_ids = nullptr) {
        if (T <= 0) return;
        struct ProfBlock {   // profiler records made here belong to the MTP head's block
            NcProfiler& p; int prev;
            ~ProfBlock() { p.set_block(prev); }
        } prof_block{prof, prof.set_block(mtp_prof_block())};
        const int H = cfg.dim;
        auto& m = mtp;
        if (emb_from < 0) stage_token_embeddings(tok_ids, T, H, cfg.vocab_size, next_emb_stage());
        upload_embeddings(gl, T, H, std::max(0, emb_from));

        nc_rmsnorm_bf16(gl.d_emb_in, m.norm_e, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        nc_rmsnorm_bf16(prev_h, m.norm_h, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        nc_concat_bf16(gl.d_normed, gl.d_ffn_in, gl.d_mtp_concat, T, H, gl.stream);
        linear(gl, gl.d_mtp_concat, m.linear, gl.d_mtp_x, T);

        cudaMemcpyAsync(gl.d_mtp_res, gl.d_mtp_x, (size_t)T * H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_x, m.attn_norm, gl.d_normed, T, H, cfg.norm_eps, gl.stream);
        prof3(NcTag::MtpInputProj, nc_prof_weight_bytes(m.linear));
        prof2(NcTag::MtpInput);

        if (out_h == nullptr) {
            prefix_kv.on_mtp_write(m.pos, cache_ids ? cache_ids : tok_ids, T, is_speculative_draft, checkpoints);
            run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, nullptr, m.pos, T);
            m.pos += T;
            prof2(NcTag::Mixer);
            prof1(NcTag::Block);
            return;
        }

        MoeDispatchPlan plan;
        const bool has_sc = (m.moe.shortcut_pre_norm != nullptr) && cfg.mtp_shortcut_moe;
        if (has_sc) {
            nc_rmsnorm_bf16(gl.d_mtp_res, m.moe.shortcut_pre_norm, gl.d_shortcut, T, H, cfg.norm_eps, gl.stream);
            prof3(NcTag::ShortcutNorm);
            queue_moe_router(gl, m.moe, cfg, gl.d_shortcut, T);
            prof2(NcTag::MoeRouter);
        }

        prefix_kv.on_mtp_write(m.pos, cache_ids ? cache_ids : tok_ids, T, is_speculative_draft, checkpoints);
        run_dsa_mixer(gl, m.dsa, m.cache, cfg, gl.d_normed, gl.d_mixer_out, m.pos, T);
        prof2(NcTag::Mixer);
        m.pos += T;

        nc_add_bf16(gl.d_mtp_res, gl.d_mixer_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.ffn_norm, gl.d_ffn_in, T, H, cfg.norm_eps, gl.stream);
        prof3(NcTag::MtpFfnNorm);
        if (!has_sc) {
            queue_moe_router(gl, m.moe, cfg, gl.d_ffn_in, T);
            prof2(NcTag::MoeRouter);
        }
        queue_moe_shared(gl, m.moe, cfg, gl.d_ffn_in, gl.d_shared_out, T);
        prof2(NcTag::MoeShared);
        sync_and_dispatch_moe(gl, m.moe, cfg, T, has_sc && overlap_cpu, promote_thresh, stats, plan);
        finish_moe_routed(gl, m.moe, cfg, gl.d_routed_out, T, stats, plan);

        nc_add_bf16(gl.d_routed_out, gl.d_shared_out, gl.d_ffn_out, (int64_t)T * H, gl.stream);
        nc_add_bf16(gl.d_mtp_res, gl.d_ffn_out, gl.d_mtp_res, (int64_t)T * H, gl.stream);
        nc_rmsnorm_bf16(gl.d_mtp_res, m.final_norm, out_h, T, H, cfg.norm_eps, gl.stream);
        prof3(NcTag::MtpOutNorm);
        prof2(NcTag::MtpOut);
        prof1(NcTag::Block);
    }

    // The profiler's block index of the MTP head (after the trunk's blocks)
    int mtp_prof_block() const { return (int)blocks.size(); }

    // T token embeddings (bf16) from row `from` of the current staging buffer -> g.d_emb_in.  GpuCtx::mapped: through mapped memory for
    // T <= MAPPED_MAX_T, MAP_EMB_RING regions in turn: at most three uploads are ever queued without a router word or a closing sync
    // after them (an MTP catch-up, then the next forward), so a region's last copy kernel has run when it is written again.
    void upload_embeddings(GpuCtx& g, int T, int H, int from = 0) {
        const size_t bytes = (size_t)T * H * sizeof(uint16_t);
        EmbStage& e = emb_stage[emb_cur];
        const uint16_t* src = e.h + (size_t)from * H;
        if (g.use_map(T, GpuCtx::MAP_EMB)) {
            const size_t at = g.map_emb + (size_t)g.map_emb_cur * g.map_emb_bytes;
            g.map_emb_cur = (g.map_emb_cur + 1) % GpuCtx::MAP_EMB_RING;
            std::memcpy(g.hm(at), src, bytes);
            NcCopySegs cs;
            cs.add(g.dm(at), g.d_emb_in, bytes);
            nc_copy_segments(cs, g.stream);
        } else {
            cudaMemcpyAsync(g.d_emb_in, src, bytes, cudaMemcpyHostToDevice, g.stream);
            const size_t gi = (size_t)(&g - gpus.data());
            cudaEventRecord(e.ev[gi], g.stream);
            e.pending[gi] = 1;
        }
    }

    // Copies segments into mapped memory as the last work of a unit and waits for them: on the word (a stream sync costs ~100 us on
    // Windows), with the profiler on by a sync, the anchor of its GPU timeline.
    cudaError_t finish_mapped(GpuCtx& g, const NcCopySegs& cs) {
        nc_copy_segments(cs, g.stream, reinterpret_cast<unsigned int*>(g.dm(g.map_flag)), ++g.map_seq);
        if (prof.on()) {
            const cudaError_t e = cudaStreamSynchronize(g.stream);
            if (e != cudaSuccess) return e;
        }
        wait_word(g, g.map_seq);
        return cudaSuccess;
    }

    // n int32 ids from the device to host memory, then the stream synced (the end of a unit). GpuCtx::mapped: a copy kernel
    // writes them into mapped memory instead of a D2H copy into `out` (often pageable).
    cudaError_t read_ids_sync(GpuCtx& g, const int32_t* d_ids, int n, int32_t* out) {
        if (g.mapped && (g.map_parts & GpuCtx::MAP_IDS) != 0u && n <= 64) {
            NcCopySegs cs;
            cs.add(d_ids, g.dm(g.map_ids), (size_t)n * sizeof(int32_t));
            const cudaError_t e = finish_mapped(g, cs);
            if (e == cudaSuccess) std::memcpy(out, g.hm(g.map_ids), (size_t)n * sizeof(int32_t));
            return e;
        }
        cudaError_t e = cudaMemcpyAsync(out, d_ids, (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, g.stream);
        if (e == cudaSuccess) e = cudaStreamSynchronize(g.stream);
        return e;
    }

    void run_mtp_step(GpuCtx& gl, const NcConfig& cfg, int tok_id, const __nv_bfloat16* prev_h,
                      __nv_bfloat16* out_h, bool overlap_cpu, int promote_thresh, NcStats& stats,
                      bool is_speculative_draft = false) {
        run_mtp_batch(gl, cfg, &tok_id, prev_h, 1, out_h, overlap_cpu, promote_thresh, stats, is_speculative_draft);
    }
};

NcEngine::NcEngine() : impl_(std::make_unique<Impl>()) {}
NcEngine::~NcEngine() { unload(); }

void NcEngine::unload() {
    if (!impl_) return;
    // A promotion batch of the last forward may still be copying from (and, with exclusive host experts, into) the host
    // arenas: let every stream finish before the arenas are unregistered and freed below.
    for (auto& g : impl_->gpus) {
        if (g.elastic_chunks_taken > 0 && !opts_.quiet) {
            std::fprintf(stderr, "[nc] Elastic: the KV took %llu expert chunks on GPU %d, %llu experts copied back to the host\n",
                         (unsigned long long)g.elastic_chunks_taken, g.dev_id, (unsigned long long)g.elastic_copied_back);
        }
        cudaSetDevice(g.dev_id);
        if (g.stream) (void)cudaStreamSynchronize(g.stream);
        if (g.copy_stream) (void)cudaStreamSynchronize(g.copy_stream);
    }
    if (!impl_->eprof_path.empty() && cfg_.num_moe_layers > 0 && cfg_.num_experts > 0) {
        std::vector<uint64_t> merged((size_t)cfg_.num_moe_layers * cfg_.num_experts, 0);
        Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
        bool any_new = false;
        int moe_idx = 0;
        for (const auto& bw : impl_->blocks) {
            if (bw.spec.ffn != FfnKind::MOE) continue;
            if (moe_idx < cfg_.num_moe_layers && bw.moe.profile_hits.size() == (size_t)cfg_.num_experts) {
                for (int e = 0; e < cfg_.num_experts; ++e) {
                    const uint64_t h = bw.moe.profile_hits[(size_t)e];
                    if (h > 0) any_new = true;
                    uint64_t& dst = merged[(size_t)moe_idx * cfg_.num_experts + e];
                    dst = (dst * 7u) / 8u + h;
                }
            }
            moe_idx++;
        }
        if (any_new) Impl::write_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, merged);
    }
    impl_->eprof_path.clear();
    impl_->eprof_counts.clear();
    for (auto& bw : impl_->blocks) {
        if (bw.moe.promo_ev) {
            cudaSetDevice(impl_->gpus[(size_t)bw.gpu_slot].dev_id);
            cudaEventDestroy(bw.moe.promo_ev);
            bw.moe.promo_ev = nullptr;
        }
    }
    if (impl_->mtp.moe.promo_ev) {
        cudaSetDevice(impl_->gpus[(size_t)impl_->mtp.gpu_slot].dev_id);
        cudaEventDestroy(impl_->mtp.moe.promo_ev);
        impl_->mtp.moe.promo_ev = nullptr;
    }
    impl_->prof.release();
    auto unregister_arena = [](MoeLayerWeights& m) {
        if (m.host_registered) { (void)cudaHostUnregister(m.host_arena.get()); m.host_registered = false; }
    };
    for (auto& bw : impl_->blocks) unregister_arena(bw.moe);
    unregister_arena(impl_->mtp.moe);
    if (impl_->peer.active()) impl_->peer.free_all(impl_->gpus.empty() ? 0 : impl_->gpus[0].dev_id);
    for (auto& g : impl_->gpus) g.free_all();
    impl_->gpus.clear();
    impl_->blocks.clear();
    impl_->gdp_states.clear();
    impl_->dsa_caches.clear();
    impl_->mtp = MtpWeights{};
    impl_->tok_emb_raw.reset();
    impl_->tok_emb_f32_tmp.clear();
    for (Impl::EmbStage& e : impl_->emb_stage) e.release();
    if (impl_->h_streams_bridge) { cudaFreeHost(impl_->h_streams_bridge); impl_->h_streams_bridge = nullptr; }
    impl_->cpu_pool.reset();
    impl_->st.close();
    impl_->gguf.close();
    impl_->mtp_gguf.close();
    impl_->vision_read_ahead.end();
    impl_->vision.close();
    image_cache_.clear();
    impl_->is_gguf = false;
    impl_->has_mtp_gguf = false;
    impl_->tile_gguf = false;
    impl_->mtp_gguf_bpref.clear();
    impl_->checkpoints.clear();
    impl_->prefix_kv.clear();
    cur_pos_ = 0;
    active_tokens_.clear();
}

bool NcEngine::load(const NcEngineOpts& opts, std::string& err) {
    unload();
    opts_ = opts;
    auto t0 = std::chrono::steady_clock::now();

    impl_->is_gguf = NcGgufDir::is_gguf_path(opts.model_dir);
    if (impl_->is_gguf) {
        if (!impl_->gguf.open(opts.model_dir, err)) return false;
        if (!parse_nc_config_from_gguf(impl_->gguf, cfg_, err)) return false;
    } else {
        if (!parse_nc_config(opts.model_dir + "/params.json", cfg_, err)) return false;
        if (!impl_->st.open(opts.model_dir, err)) return false;
    }
    if (opts.kv_type != NcKvType::BF16 && (cfg_.head_dim % 32) != 0) {
        err = "Quantized KV cache (--kv q8_0/q4_0) requires head_dim % 32 == 0 (got " + std::to_string(cfg_.head_dim) + ")";
        return false;
    }
    if (opts.load_mtp && !opts.mtp_dir.empty()) {
        if (NcGgufDir::is_gguf_path(opts.mtp_dir)) {
            if (!impl_->mtp_gguf.open(opts.mtp_dir, err)) return false;
            std::string bpref;
            if (impl_->mtp_gguf.has("mtp_layers.0.nextn.eh_proj.weight") || impl_->mtp_gguf.has("mtp_layers.0.attn_q.weight")) {
                bpref = "mtp_layers.0";
            } else {
                const auto* bc = impl_->mtp_gguf.get_meta("nemochonk.block_count");
                const int total_b = bc ? (int)bc->as_i64(0) : 0;
                if (total_b > 1) {
                    std::string cand = "blk." + std::to_string(total_b - 1);
                    if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) bpref = cand;
                }
                if (bpref.empty()) {
                    for (int bi = 0; bi < 128; ++bi) {
                        std::string cand = "blk." + std::to_string(bi);
                        if (impl_->mtp_gguf.has(cand + ".nextn.eh_proj.weight")) { bpref = cand; break; }
                    }
                }
            }
            if (bpref.empty()) {
                err = "No NextN/MTP block found in external GGUF: " + opts.mtp_dir;
                return false;
            }
            impl_->has_mtp_gguf = true;
            impl_->mtp_gguf_bpref = bpref;
            cfg_.has_mtp = true;
            cfg_.mtp_depth = 3;
            cfg_.mtp_n_layers = 1;
            cfg_.mtp_is_moe = true;
            cfg_.mtp_shortcut_moe = impl_->mtp_gguf.has(bpref + ".ffn_pre_exp_norm.weight");
        } else {
            if (!impl_->st.open(opts.mtp_dir, err)) return false;
            NcConfig mtp_cfg;
            std::string mtp_cfg_err;
            if (parse_nc_config(opts.mtp_dir + "/params.json", mtp_cfg, mtp_cfg_err)) {
                cfg_.has_mtp = mtp_cfg.has_mtp;
                cfg_.mtp_depth = mtp_cfg.mtp_depth;
                cfg_.mtp_n_layers = mtp_cfg.mtp_n_layers;
                cfg_.mtp_is_moe = mtp_cfg.mtp_is_moe;
                cfg_.mtp_shortcut_moe = mtp_cfg.mtp_shortcut_moe;
            } else {
                cfg_.has_mtp = (impl_->st.find("mtp_linear.weight") != nullptr);
                cfg_.mtp_depth = 3;
                cfg_.mtp_n_layers = 1;
                cfg_.mtp_is_moe = true;
                cfg_.mtp_shortcut_moe = true;
            }
        }
    }

    impl_->eb.w1_packed = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 2);
    impl_->eb.w1_scale  = (size_t)cfg_.expert_hidden_dim * (size_t)(cfg_.expert_latent_dim / 32);
    impl_->eb.w2_packed = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 2);
    impl_->eb.w2_scale  = (size_t)cfg_.expert_latent_dim * (size_t)(cfg_.expert_hidden_dim / 32);
    impl_->eb.raw_w1    = impl_->eb.w1_packed;
    impl_->eb.raw_w2    = impl_->eb.w2_packed;
    impl_->max_eb_total = impl_->eb.total();
    impl_->gpu_buckets.resize((size_t)cfg_.num_experts);
    impl_->peer_buckets.resize((size_t)cfg_.num_experts);
    impl_->cpu_buckets.resize((size_t)cfg_.num_experts);
    if (opts.peer_direct_signal >= 0) {
        impl_->peer_direct_signal = (opts.peer_direct_signal != 0);
    } else {
        const char* env_ds = std::getenv("STRATA_PEER_DIRECT_SIGNAL");
        impl_->peer_direct_signal = (env_ds != nullptr && std::atoi(env_ds) != 0);
    }
    impl_->taps_dumped = false;
    impl_->fp8_linear_count = 0;
    impl_->pack_dense_fp8 = opts.dense_fp8;
    impl_->dense_fp8_packed = impl_->dense_fp8_kept = 0;
    impl_->dense_p12_packed = impl_->dense_p12_kept = 0;
    impl_->dense_p12_saved_b = 0;
    impl_->pass_blocker.clear();
    impl_->dense_fp8_saved_b = 0;
    impl_->kquant_linear_count = 0;
    impl_->tile_linear_count = 0;
    impl_->kquant_expert_count = 0;
    impl_->sk_expert_count = 0;

    int dev_cnt = 0;
    NC_CUDA_CHECK(cudaGetDeviceCount(&dev_cnt));
    if (opts.gpu_ids.empty() || (int)opts.gpu_ids.size() > 8) {
        err = "gpu_ids must specify 1 to 8 GPUs";
        return false;
    }
    for (int id : opts.gpu_ids) {
        if (id < 0 || id >= dev_cnt) {
            err = "invalid GPU id " + std::to_string(id);
            return false;
        }
    }

    const int n_gpus = (int)opts.gpu_ids.size();
    impl_->gpus.resize((size_t)n_gpus);
    std::vector<size_t> free_vram((size_t)n_gpus, 0);
    for (int i = 0; i < n_gpus; ++i) {
        auto& g = impl_->gpus[(size_t)i];
        g.dev_id = opts.gpu_ids[(size_t)i];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, g.dev_id));
        g.dev_name = prop.name;
        g.sm_version = nc_device_sm_version(g.dev_id);
        g.has_bf16_tc = nc_device_has_bf16_tc(g.dev_id);
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        free_vram[(size_t)i] = fb;
        NC_CUDA_CHECK(cudaStreamCreate(&g.stream));
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&g.copy_stream, cudaStreamNonBlocking));
        if (cublasCreate(&g.cublas) != CUBLAS_STATUS_SUCCESS) { err = "cublasCreate failed"; return false; }
        cublasSetMathMode(g.cublas, CUBLAS_DEFAULT_MATH);
        if (i == 0 && !opts.vision_dir.empty()) {
            NcVmmRange tmp;   // gives its memory back, which cudaFree does not on AMD under Windows
            if (tmp.reserve(g.dev_id, kNcVisionWarmBytes) && tmp.map_range(0, tmp.chunks(), [&]() { return nc_vmm_chunk_new(g.dev_id, tmp.granularity()); }) &&
                !nc_warm_vision_blas({tmp.base(), kNcVisionWarmBytes, g.stream, g.cublas}, err)) return false;
        }
        // h_promo_ring is allocated after MoE layer metadata is loaded (to match max per-layer m.eb.total())
    }

    if (impl_->is_gguf) {
        // The tiled kernels replace the whole int8 path, not a part of it: every trunk expert must have a type they know.
        int fits = 0, kquant = 0, moe = 0;
        for (int b = 0; b < cfg_.num_blocks(); ++b)
            for (const bool up : {true, false}) {
                const GgufTensorInfo* ti = impl_->gguf.find("blk." + std::to_string(b) + (up ? ".ffn_up_exps.weight" : ".ffn_down_exps.weight"));
                if (!ti) continue;
                ++moe;
                kquant += nc_qtype_is_kquant(ti->qtype);
                fits += nc_tq_fits(ti->qtype, up ? cfg_.expert_hidden_dim : cfg_.expert_latent_dim, up ? cfg_.expert_latent_dim : cfg_.expert_hidden_dim);
            }
        const char* why = !nc_tq_supported()                                  ? "this card or NC_IQ_KERNEL=int8"
                          : n_gpus != 1 || opts.peer_device >= 0              ? "more than one GPU"
                          : !opts.prefill_experts_gpu || opts.prefill_stage_slots == 0 ? "no staging area (--prefill-experts, --prefill-stage-slots)"
                          : fits != moe                                       ? "expert types without such kernels" : nullptr;
        impl_->tile_gguf = why == nullptr && moe > 0;
        if (why && kquant > 0)
            std::fprintf(stderr, "[nc] warning: this GGUF runs on the K-quant kernels, which round activations to int8, not on the matrix cores: %s\n", why);
    }

    impl_->p2p_pair.assign((size_t)n_gpus, false);
    int p2p_links = 0;
    for (int i = 1; i < n_gpus; ++i) {
        int can_ab = 0, can_ba = 0;
        cudaDeviceCanAccessPeer(&can_ab, impl_->gpus[(size_t)(i - 1)].dev_id, impl_->gpus[(size_t)i].dev_id);
        cudaDeviceCanAccessPeer(&can_ba, impl_->gpus[(size_t)i].dev_id, impl_->gpus[(size_t)(i - 1)].dev_id);
        if (can_ab && can_ba) {
            cudaSetDevice(impl_->gpus[(size_t)(i - 1)].dev_id);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)i].dev_id, 0);
            cudaSetDevice(impl_->gpus[(size_t)i].dev_id);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(impl_->gpus[(size_t)(i - 1)].dev_id, 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                impl_->p2p_pair[(size_t)i] = true;
                p2p_links++;
            }
            cudaGetLastError();
        }
    }
    impl_->p2p_ok = (n_gpus > 1 && p2p_links == n_gpus - 1);

    const int n_blocks = cfg_.num_blocks();
    placement_ = NcPlacementSummary{};
    placement_.num_gpus = n_gpus;
    placement_.gpu_ids = opts.gpu_ids;
    placement_.block_start.resize((size_t)n_gpus);
    placement_.block_end.resize((size_t)n_gpus);
    placement_.dense_gib.assign((size_t)n_gpus, 0.0);
    placement_.kv_state_gib.assign((size_t)n_gpus, 0.0);
    placement_.expert_vram_gib.assign((size_t)n_gpus, 0.0);
    placement_.vram_slots_per_moe.assign((size_t)n_gpus, 0);

    if (n_gpus == 1) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = n_blocks;
    } else if (n_gpus == 2 && opts.split_block > 0 && opts.split_block < n_blocks) {
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = opts.split_block;
        placement_.block_start[1] = opts.split_block;
        placement_.block_end[1]   = n_blocks;
    } else if (n_gpus == 2 && n_blocks == 40 &&
               std::abs((double)free_vram[0] - (double)free_vram[1]) < 0.15 * (double)std::max(free_vram[0], free_vram[1])) {
        const int auto_split = (impl_->is_gguf && !(opts.load_mtp && cfg_.has_mtp)) ? 20 : 21;
        placement_.block_start[0] = 0;
        placement_.block_end[0]   = auto_split;
        placement_.block_start[1] = auto_split;
        placement_.block_end[1]   = n_blocks;
    } else {
        std::vector<double> w((size_t)n_gpus, 1.0);
        double lm_head_reserve = (double)cfg_.vocab_size * (double)cfg_.dim * 2.0 + (opts.load_mtp ? 1.8e9 : 0.0);
        double wsum = 0.0;
        for (int i = 0; i < n_gpus; ++i) {
            double avail = (double)free_vram[(size_t)i] - (i == n_gpus - 1 ? lm_head_reserve : 0.0);
            w[(size_t)i] = std::max(1.0e9, avail);
            wsum += w[(size_t)i];
        }
        int cur = 0;
        for (int i = 0; i < n_gpus; ++i) {
            placement_.block_start[(size_t)i] = cur;
            int cnt = (i == n_gpus - 1) ? (n_blocks - cur) : std::max(1, (int)std::llround((double)n_blocks * w[(size_t)i] / wsum));
            cnt = std::min(cnt, n_blocks - cur - (n_gpus - 1 - i));
            cur += cnt;
            placement_.block_end[(size_t)i] = cur;
        }
    }

    auto gpu_of_block = [&](int b) -> int {
        for (int i = 0; i < n_gpus; ++i) {
            if (b >= placement_.block_start[(size_t)i] && b < placement_.block_end[(size_t)i]) return i;
        }
        return n_gpus - 1;
    };

    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loading Mistral 5 NemoChonk [%s] (%d blocks: %d GDP, %d DSA, %d MoE, %d Dense, H=%d) on %d GPU(s)...\n",
                     impl_->is_gguf ? "native GGUF" : "Safetensors",
                     n_blocks, cfg_.num_gdp_layers, cfg_.num_dsa_layers, cfg_.num_moe_layers, cfg_.num_dense_layers, cfg_.dim, n_gpus);
    }

    if (impl_->is_gguf) {
        const GgufTensorInfo* te = impl_->gguf.find("token_embd.weight");
        if (!te) { err = "missing GGUF token_embd.weight"; return false; }
        impl_->tok_emb_qtype = te->qtype;
        if (impl_->tok_emb_qtype == NcQuantType::UNKNOWN) {
            err = "unsupported GGUF token_embd dtype " + std::to_string(te->gguf_type);
            return false;
        }
        impl_->tok_emb_row_bytes = nc_qtype_row_bytes(impl_->tok_emb_qtype, cfg_.dim);
        size_t nb = (size_t)cfg_.vocab_size * impl_->tok_emb_row_bytes;
        impl_->tok_emb_raw.reset(new uint8_t[nb]);
        if (!impl_->gguf.read_tensor("token_embd.weight", impl_->tok_emb_raw.get(), nb, err)) return false;
    } else {
        const size_t emb_elems = (size_t)cfg_.vocab_size * (size_t)cfg_.dim;
        impl_->tok_emb_qtype = NcQuantType::BF16;
        impl_->tok_emb_row_bytes = (size_t)cfg_.dim * 2;
        impl_->tok_emb_raw.reset(new uint8_t[emb_elems * 2]);
        if (!impl_->st.read_bf16("tok_embeddings.weight",
                                 reinterpret_cast<uint16_t*>(impl_->tok_emb_raw.get()), emb_elems, err)) return false;
    }

    int Tmax = opts.max_chunk;
    if (Tmax <= 0) {
        size_t sum_free_b = 0;
        for (int gi = 0; gi < n_gpus; ++gi) {
            NC_CUDA_CHECK(cudaSetDevice(opts.gpu_ids[(size_t)gi]));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        if (opts.peer_device >= 0) {
            NC_CUDA_CHECK(cudaSetDevice(opts.peer_device));
            size_t fb = 0, tb = 0;
            cudaMemGetInfo(&fb, &tb);
            size_t rb = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
            if (fb > rb) sum_free_b += (fb - rb);
        }
        size_t model_bytes = 0;
        if (impl_->is_gguf) {
            for (const auto& kv : impl_->gguf.tensors()) model_bytes += (size_t)kv.second.nbytes;
        } else {
            for (const auto& kv : impl_->st.tensors) model_bytes += kv.second.nbytes;
        }
        const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, opts.kv_type);
        const size_t kv_est = (size_t)opts.max_ctx * (size_t)cfg_.num_dsa_layers *
                              (2u * kv_row_b + (size_t)cfg_.dsa_head_dim * 2u);
        const size_t need_b = model_bytes + kv_est;
        const size_t headroom = (sum_free_b > need_b) ? (sum_free_b - need_b) : 0;
        if (headroom >= (8ULL << 30))      Tmax = 4096;
        else if (headroom >= (4ULL << 30)) Tmax = 2048;
        else if (headroom >= (1536ULL << 20)) Tmax = 1024;
        else                               Tmax = 256;
    }
    opts_.max_chunk = Tmax;
    const int H = cfg_.dim;
    const int R = cfg_.num_residuals;
    const int L = cfg_.expert_latent_dim;
    const int I = cfg_.expert_hidden_dim;
    const int K = cfg_.num_experts_per_tok;

    const int pass_chunks = std::max(1, std::min(opts.prompt_super, (opts.max_ctx + Tmax - 1) / Tmax));   // chunks of a prompt pass
    for (Impl::EmbStage& e : impl_->emb_stage) {
        NC_CUDA_CHECK(cudaMallocHost(&e.h, (size_t)Tmax * pass_chunks * H * sizeof(uint16_t)));
        for (auto& g : impl_->gpus) {
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            cudaEvent_t ev = nullptr;
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            e.ev.push_back(ev);
            e.pending.push_back(0);
        }
    }
    NC_CUDA_CHECK(cudaMallocHost(&impl_->h_streams_bridge, (size_t)Tmax * R * H * sizeof(float)));

    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        // Prompt passes need the tiled expert kernels, one GPU and the staging area; their experts run in several passes over the per-task
        // scratch, which holds 5/8 of a chunk's tasks.  Windows (T < 32) use its first T * K rows.
        const size_t max_tasks = (size_t)Tmax * K;
        const bool tiled = Tmax >= GpuCtx::PROMPT_MIN_T && n_gpus == 1 && opts.peer_device < 0 && (!impl_->is_gguf || impl_->tile_gguf) &&
                           opts.prefill_experts_gpu && opts.prefill_stage_slots != 0 && nc_moe_tiled_supported(L, I);
        g.moe_scratch_tasks = tiled ? (int)std::max<size_t>((max_tasks * 5 / 8) & ~size_t(15), std::min<size_t>(max_tasks, 32u * K)) : (int)max_tasks;
        g.super_tokens = tiled ? Tmax * pass_chunks : 0;
        const size_t pass_tokens = tiled ? (size_t)g.super_tokens : (size_t)Tmax;   // buffers that live across a layer of a pass
        // task lists: a pass has at most tasks / 64 + num_experts groups, with up to 15 unused entries after each
        const size_t max_groups = std::max((size_t)Tmax * K, tiled ? pass_tokens * K / 64 + (size_t)cfg_.num_experts : 0);
        const size_t max_task_list = pass_tokens * K + (tiled ? 15 * (pass_tokens * K / 64 + (size_t)cfg_.num_experts) : 0);

        if (!(g.d_streams       = g.dev_alloc<float>(pass_tokens * R * H, err))) return false;
        if (!(g.d_emb_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_normed        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shortcut      = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_mixer_out     = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_in        = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_ffn_out       = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_shared_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
        if (!(g.d_routed_out    = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;

        // Scratch arena: the GDP mixer, the DSA mixer with its indexer, the dense FFN, the shared expert, the routed experts and the MTP
        // input projection each write and read their scratch between two points of one stream, never two of them at a time, so their
        // buffers share the same memory (~0.7 GB less at --chunk 4096).  Nothing may live in it across those phases.
        const int gdp_fused_dim = cfg_.gdp_q_dim() + cfg_.gdp_k_dim() + cfg_.gdp_v_dim() + cfg_.gdp_o_dim()
                                + cfg_.gdp_n_v_heads + cfg_.gdp_n_v_heads * cfg_.gdp_num_householder;
        const int dsa_fused_dim = cfg_.n_heads * cfg_.head_dim + 2 * cfg_.n_kv_heads * cfg_.head_dim
                                + cfg_.dsa_head_dim + cfg_.dsa_n_heads;
        const size_t max_split_slots = std::max<size_t>((size_t)Tmax, 64u);
        const size_t idx_need_b = (size_t)std::min(Tmax, GpuCtx::IDX_TILE) * ((size_t)opts.max_ctx * sizeof(float) + nc_dsa_topk_cand_bytes());
        uint8_t* arena = nullptr;
        size_t arena_b = 0, at = 0;
        auto phase = [&] { at = 0; };
        auto carve = [&](auto*& ptr, size_t elems) {   // first call round: sizes only (arena null)
            using V = std::remove_reference_t<decltype(*ptr)>;
            if (arena) ptr = reinterpret_cast<V*>(arena + at);
            at += (elems * sizeof(V) + 255u) & ~size_t(255);
            arena_b = std::max(arena_b, at);
        };
        for (int round = 0; round < 2; ++round) {
            if (round == 1 && !(arena = g.dev_alloc<uint8_t>(arena_b, err))) return false;
            const size_t T = (size_t)Tmax;
            phase();   // GDP mixer; the parts of a fused input projection are separate buffers only for windows of 2 .. PROMPT_MIN_T - 1 tokens
            const size_t T_split = impl_->gdp_inputs_fuse(cfg_) && nc_gdp_prompt_kernels(cfg_.gdp_qk_head_dim, cfg_.gdp_v_head_dim, cfg_.gdp_num_householder)
                                 ? std::min<size_t>(T, GpuCtx::PROMPT_MIN_T) : T;
            carve(g.d_gdp_fused, T * gdp_fused_dim);
            carve(g.d_gdp_q, T_split * cfg_.gdp_q_dim());
            carve(g.d_gdp_k, T_split * cfg_.gdp_k_dim());
            carve(g.d_gdp_v, T_split * cfg_.gdp_v_dim());
            carve(g.d_gdp_q_c, T * cfg_.gdp_q_dim());
            carve(g.d_gdp_k_c, T * cfg_.gdp_k_dim());
            carve(g.d_gdp_v_c, T * cfg_.gdp_v_dim());
            carve(g.d_gdp_gate, T_split * cfg_.gdp_o_dim());
            carve(g.d_gdp_decay, T_split * cfg_.gdp_n_v_heads);
            carve(g.d_gdp_beta, T_split * cfg_.gdp_n_v_heads * cfg_.gdp_num_householder);
            carve(g.d_gdp_scalars, T * cfg_.gdp_n_v_heads * kGdpScalars);
            carve(g.d_gdp_o, T * cfg_.gdp_o_dim());
            carve(g.d_gdp_onorm, T * cfg_.gdp_o_dim());
            phase();   // DSA mixer; the indexer's scores take what is left of the arena
            carve(g.d_dsa_fused, T * dsa_fused_dim);
            carve(g.d_dsa_q, T * cfg_.n_heads * cfg_.head_dim);
            carve(g.d_dsa_k, T * cfg_.head_dim);
            carve(g.d_dsa_v, T * cfg_.head_dim);
            carve(g.d_dsa_o, T * cfg_.n_heads * cfg_.head_dim);
            carve(g.d_idx_qin, T * H);
            carve(g.d_idx_q, T * cfg_.dsa_n_heads * cfg_.dsa_head_dim);
            carve(g.d_idx_k, T * cfg_.dsa_head_dim);
            carve(g.d_idx_kn, T * cfg_.dsa_head_dim);
            carve(g.d_idx_w, T * cfg_.dsa_n_heads);
            carve(g.d_idx_topk, T * cfg_.dsa_topk);
            carve(g.d_attn_split_o, max_split_slots * cfg_.n_heads * cfg_.head_dim);
            carve(g.d_attn_split_ml, max_split_slots * cfg_.n_heads * 2);
            const size_t idx_at = at;
            carve(g.d_idx_scores, idx_need_b / sizeof(float));
            g.idx_scratch_bytes = arena_b - idx_at;
            phase();   // dense FFN
            carve(g.d_dense_inter, T * cfg_.hidden_dim);
            phase();   // shared expert
            carve(g.d_shared_inter, T * I);
            phase();   // routed experts
            carve(g.d_moe_inter, (size_t)g.moe_scratch_tasks * I);
            if (tiled) carve(g.d_latent_tiled, (size_t)g.moe_scratch_tasks * L);
        }
        if (!(g.d_idx_topk_scratch = g.dev_alloc<uint32_t>((size_t)2052 + (size_t)opts.max_ctx, err))) return false;

        if (!(g.d_router_logits = g.dev_alloc<float>((size_t)Tmax * cfg_.num_experts, err))) return false;
        // one block: a prompt pass packs each chunk's ids and weights together (queue_prompt_router), rounded up to 16 bytes
        if (!(g.d_topk_ids      = g.dev_alloc<int32_t>(2 * pass_tokens * K + 4, err))) return false;
        g.d_topk_wts = reinterpret_cast<float*>(g.d_topk_ids + pass_tokens * K);
        if (!(g.d_latent_in     = g.dev_alloc<__nv_bfloat16>(pass_tokens * L, err))) return false;
        if ((tiled || impl_->tile_gguf) && !(g.d_latent_fixed = g.dev_alloc<long long>(pass_tokens * L, err))) return false;
        if (!(g.d_latent_in_f32 = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_accum  = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_cpu_in = g.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(g.d_latent_normed = g.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;

        if (!(g.d_w1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s1_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_w2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_s2_ptrs  = g.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(g.d_task_tok = g.dev_alloc<int32_t>(max_task_list, err))) return false;
        if (!(g.d_task_wt  = g.dev_alloc<float>(max_task_list, err))) return false;
        if (!(g.d_groups   = g.dev_alloc<GpuExpertGroup>(max_groups + 1, err))) return false;
        if (impl_->is_gguf) {
            const int max_act_k = std::max({2 * H, cfg_.hidden_dim, I, cfg_.n_heads * cfg_.head_dim, cfg_.gdp_o_dim()});
            if (!(g.d_act_q8       = g.dev_alloc<uint8_t>((size_t)6 * nc_act_img_col_bytes(max_act_k), err))) return false;
        }
        if (impl_->is_gguf && (!impl_->tile_gguf || impl_->has_mtp_gguf || cfg_.gguf_mtp_block >= 0)) {   // int8 images for K-quant experts
            const int Tq = impl_->tile_gguf ? GpuCtx::MAPPED_MAX_T : Tmax;   // beside a tiled trunk only the draft layer can need them
            if (!(g.d_moe_lat_q8   = g.dev_alloc<uint8_t>((size_t)Tq * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_glat_q8  = g.dev_alloc<uint8_t>((size_t)Tq * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(g.d_moe_inter_q8 = g.dev_alloc<uint8_t>((size_t)Tq * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_ids, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_topk_wts, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_in, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu, (size_t)Tmax * L * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_tok, max_task_list * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_wt, max_task_list * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&g.h_groups, max_groups * sizeof(GpuExpertGroup)));
        if (tiled) {
            auto up16 = [](size_t b) { return (b + 15u) & ~size_t(15); };
            g.pass_tok_at = up16(max_groups * sizeof(GpuExpertGroup));
            g.pass_wt_at = g.pass_tok_at + up16(max_task_list * sizeof(int32_t));
            g.pass_router_at = g.pass_wt_at + up16(max_task_list * sizeof(float));
            const size_t router_b = pass_tokens * K * (sizeof(int32_t) + sizeof(float));
            g.pass_flag_at = (g.pass_router_at + router_b + 127) & ~size_t(63);
            const size_t lists_b = g.pass_flag_at + (size_t)pass_chunks * 64;
            NC_CUDA_CHECK(cudaHostAlloc(&g.h_pass_lists, lists_b, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(g.h_pass_lists + g.pass_flag_at, 0, lists_b - g.pass_flag_at);
            g.pass_seq = 0;
            NC_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&g.d_pass_lists), g.h_pass_lists, 0));
            for (GpuCtx::StageGroup& sg : g.stage_ring) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&sg.copied, cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&sg.used, cudaEventDisableTiming));
            }
        }
        if (!(g.d_router_d2h = g.dev_alloc<uint8_t>(128u + (size_t)L * sizeof(float), err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_router_d2h, 128u + (size_t)L * sizeof(float)));
        if (!(g.d_task_pkt = g.dev_alloc<GpuTaskPacket>(GpuCtx::TASK_PKT_RING, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&g.h_task_pkt, (size_t)GpuCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_router, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_submit, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_h2d_groups, cudaEventDisableTiming));
        for (int ri = 0; ri < GpuCtx::CPU_OUT_RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&g.h_latent_cpu_ring[ri], (size_t)Tmax * L * sizeof(float)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.cpu_ring_ev[ri], cudaEventDisableTiming));
            g.cpu_ring_busy[ri] = false;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        placement_.kv_state_gib[(size_t)gi] += (double)(fb0 - fb1) / (1024.0 * 1024.0 * 1024.0);
    }

    impl_->blocks.resize((size_t)n_blocks);
    impl_->gdp_states.resize((size_t)cfg_.num_gdp_layers);
    impl_->dsa_caches.resize((size_t)cfg_.num_dsa_layers);
    size_t total_ram_bytes = 0;
    size_t stage_pinned_bytes = 0;   // host expert arenas page-locked for the prompt staging copies
    int exclusive_layers = 0, exclusive_static_layers = 0;   // --host-experts exclusive: layers, and those left static
    {
        const char* ck = std::getenv("NC_CHECK_HOST_EXPERTS");
        impl_->check_host_experts = (ck != nullptr && ck[0] == '1');
    }

    for (int b = 0; b < n_blocks; ++b) {
        const auto& spec = cfg_.blocks[(size_t)b];
        int gi = gpu_of_block(b);
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        auto& bw = impl_->blocks[(size_t)b];
        bw.gpu_slot = gi;
        bw.spec = spec;
        if (impl_->is_gguf) {
            std::string bpref = "blk." + std::to_string(b);
            if (!impl_->gguf_upload_bf16(g, bpref + ".attn_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->gguf_load_wide_conn(g, bpref, "attn", R, bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                if (!impl_->gguf_load_gdp(g, bpref, cfg_, bw.gdp, err)) return false;
                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if ((opts.load_mtp && cfg_.has_mtp) || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->gguf_load_dsa(g, bpref, cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_up.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->gguf_upload_linear(g, bpref + ".ffn_down.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                if (!impl_->gguf_upload_bf16(g, bpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->gguf_load_wide_conn(g, bpref, "ffn", R, bw.ffn_conn, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(g, bpref, cfg_, bw.moe, err, true)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        } else {
            std::string mpref = "layers." + std::to_string(spec.mixer_sublayer);

            if (!impl_->upload_bf16(g, mpref + ".attention_norm.weight", H, bw.attn_norm, err)) return false;
            if (!impl_->load_wide_conn(g, mpref + ".attention_connection", bw.attn_conn, err)) return false;

            if (spec.mixer == MixerKind::GDP) {
                std::string ap = mpref + ".attention";
                std::vector<std::pair<std::string, int>> gdp_items = {
                    {ap + ".wq.weight", cfg_.gdp_q_dim()},
                    {ap + ".wk.weight", cfg_.gdp_k_dim()},
                    {ap + ".wv.weight", cfg_.gdp_v_dim()},
                    {ap + ".wo_gate.weight", cfg_.gdp_o_dim()},
                    {ap + ".w_decay.weight", cfg_.gdp_n_v_heads},
                    {ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder},
                };
                bool stacked = false;
                if (!impl_->try_upload_linear_stacked(g, gdp_items, H, bw.gdp.w_fused_in, stacked, err)) return false;
                bw.gdp.fused_in_mode = stacked ? 6 : 0;
                if (!stacked) {
                    if (!impl_->upload_linear(g, ap + ".wq.weight", cfg_.gdp_q_dim(), H, bw.gdp.wq, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wk.weight", cfg_.gdp_k_dim(), H, bw.gdp.wk, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wv.weight", cfg_.gdp_v_dim(), H, bw.gdp.wv, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".wo_gate.weight", cfg_.gdp_o_dim(), H, bw.gdp.wo_gate, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_decay.weight", cfg_.gdp_n_v_heads, H, bw.gdp.w_decay, err)) return false;
                    if (!impl_->upload_linear(g, ap + ".w_beta.weight", cfg_.gdp_n_v_heads * cfg_.gdp_num_householder, H, bw.gdp.w_beta, err)) return false;
                }
                if (!impl_->upload_bf16(g, ap + ".q_conv1d.weight", (size_t)cfg_.gdp_q_dim() * 4, bw.gdp.q_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".k_conv1d.weight", (size_t)cfg_.gdp_k_dim() * 4, bw.gdp.k_conv1d, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".v_conv1d.weight", (size_t)cfg_.gdp_v_dim() * 4, bw.gdp.v_conv1d, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.A_log", cfg_.gdp_n_v_heads, bw.gdp.A_log, err)) return false;
                if (!impl_->upload_f32(g, ap + ".decay.dt_bias", cfg_.gdp_n_v_heads, bw.gdp.dt_bias, err)) return false;
                if (!impl_->upload_bf16(g, ap + ".o_norm.weight", cfg_.gdp_o_dim(), bw.gdp.o_norm, err)) return false;
                if (!impl_->upload_linear(g, ap + ".wo.weight", H, cfg_.gdp_o_dim(), bw.gdp.wo, err)) return false;

                auto& gs = impl_->gdp_states[(size_t)spec.gdp_idx];
                if (!(gs.q_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_q_dim() * 3, err))) return false;
                if (!(gs.k_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_k_dim() * 3, err))) return false;
                if (!(gs.v_conv = g.dev_alloc<__nv_bfloat16>((size_t)cfg_.gdp_v_dim() * 3, err))) return false;
                if (!(gs.ssm    = g.dev_alloc<float>((size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                if (opts.load_mtp || opts.lookup_min_match > 0) {
                    if (!(gs.q_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_q_dim() * 3, err))) return false;
                    if (!(gs.k_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_k_dim() * 3, err))) return false;
                    if (!(gs.v_conv_hist = g.dev_alloc<__nv_bfloat16>((size_t)6 * cfg_.gdp_v_dim() * 3, err))) return false;
                    if (!(gs.ssm_hist    = g.dev_alloc<float>((size_t)6 * cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim, err))) return false;
                }
            } else {
                if (!impl_->load_dsa(g, mpref + ".attention", cfg_, bw.dsa, err)) return false;
                auto& dc = impl_->dsa_caches[(size_t)spec.dsa_idx];
                if (!impl_->alloc_dsa_cache(g, dc, cfg_, opts, err)) return false;
            }

            if (spec.ffn == FfnKind::DENSE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w1.weight", cfg_.hidden_dim, H, bw.dense.w1, err)) return false;
                if (!impl_->upload_linear(g, fpref + ".ffn.ffn.w2.weight", H, cfg_.hidden_dim, bw.dense.w2, err)) return false;
            } else if (spec.ffn == FfnKind::MOE) {
                std::string fpref = "layers." + std::to_string(spec.ffn_sublayer);
                if (!impl_->upload_bf16(g, fpref + ".ffn_norm.weight", H, bw.ffn_norm, err)) return false;
                if (!impl_->load_wide_conn(g, fpref + ".ffn_connection", bw.ffn_conn, err)) return false;
                if (!impl_->load_moe_dense_only(g, fpref, cfg_, true, bw.moe, err)) return false;
                impl_->max_eb_total = std::max(impl_->max_eb_total, bw.moe.eb.total());
            }
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)gi] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    {
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        size_t fb0 = 0, tb = 0;
        cudaMemGetInfo(&fb0, &tb);

        if (impl_->is_gguf) {
            if (!impl_->gguf_upload_f32(gl, "hc_head_read.weight", (size_t)R, gl.d_readout_logit, err)) return false;
            if (!impl_->gguf_upload_bf16(gl, "output_norm.weight", (size_t)H, gl.d_final_norm_w, err)) return false;
            if (!impl_->gguf_upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        } else {
            if (!impl_->upload_f32(gl, "wide_residual_readout.read_logit", 3, gl.d_readout_logit, err)) return false;
            if (!impl_->upload_bf16(gl, "norm.weight", H, gl.d_final_norm_w, err)) return false;
            if (!impl_->upload_linear(gl, "output.weight", cfg_.vocab_size, H, gl.output_w, err, false)) return false;
        }
        if (!(gl.d_final_h      = gl.dev_alloc<__nv_bfloat16>(((size_t)Tmax + 1) * H, err))) return false;
        gl.d_final_h += H;   // the row in front: forward_input_impl's MTP catch-up
        if (!(gl.d_saved_last_h = gl.dev_alloc<__nv_bfloat16>(H, err))) return false;
        if (!(gl.d_logits       = gl.dev_alloc<float>((size_t)6 * cfg_.vocab_size, err))) return false;
        if (!(gl.d_argmax_id    = gl.dev_alloc<int32_t>(64, err))) return false;
        if (!(gl.d_argmax_val   = gl.dev_alloc<float>(96, err))) return false;
        if (!(gl.d_cand_cnt     = gl.dev_alloc<int32_t>(1, err))) return false;
        if (!(gl.d_cand_val     = gl.dev_alloc<float>(1024, err))) return false;
        if (!(gl.d_cand_id      = gl.dev_alloc<int32_t>(1024 + 64, err))) return false;
        if (!(gl.d_spec         = gl.dev_alloc<uint8_t>(GpuCtx::SPEC_BYTES, err))) return false;
        NC_CUDA_CHECK(cudaMallocHost(&gl.h_spec, GpuCtx::SPEC_BYTES));

        const bool embedded_mtp = cfg_.gguf_mtp_block >= 0 && opts.mtp_dir.empty();
        const bool use_gguf_mtp = impl_->has_mtp_gguf || embedded_mtp;
        if (opts.load_mtp && cfg_.has_mtp && (use_gguf_mtp || impl_->st.find("mtp_linear.weight"))) {
            auto& m = impl_->mtp;
            m.gpu_slot = n_gpus - 1;
            if (use_gguf_mtp) {
                const NcGgufDir& msrc = impl_->has_mtp_gguf ? impl_->mtp_gguf : impl_->gguf;
                const std::string bp = impl_->has_mtp_gguf
                    ? impl_->mtp_gguf_bpref
                    : ("blk." + std::to_string(cfg_.gguf_mtp_block));
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.enorm.weight", H, m.norm_e, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.hnorm.weight", H, m.norm_h, err)) return false;
                if (!impl_->gguf_upload_linear(msrc, gl, bp + ".nextn.eh_proj.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".nextn.shared_head_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".attn_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->gguf_load_dsa(msrc, gl, bp, cfg_, m.dsa, err)) return false;
                if (!impl_->gguf_upload_bf16(msrc, gl, bp + ".ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->gguf_load_moe_dense_only(msrc, gl, bp, cfg_, m.moe, err, false)) return false;
            } else {
                if (!impl_->upload_bf16(gl, "mtp_norm_e.weight", H, m.norm_e, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm_h.weight", H, m.norm_h, err)) return false;
                if (!impl_->upload_linear(gl, "mtp_linear.weight", H, 2 * H, m.linear, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_norm.weight", H, m.final_norm, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.attention_norm.weight", H, m.attn_norm, err)) return false;
                if (!impl_->load_dsa(gl, "mtp_layers.0.attention", cfg_, m.dsa, err)) return false;
                if (!impl_->upload_bf16(gl, "mtp_layers.0.ffn_norm.weight", H, m.ffn_norm, err)) return false;
                if (!impl_->load_moe_dense_only(gl, "mtp_layers.0", cfg_, false, m.moe, err)) return false;
            }
            if (!impl_->alloc_dsa_cache(gl, m.cache, cfg_, opts, err)) return false;
            gl.d_mtp_concat = gl.d_gdp_fused;   // the scratch arena: read by the input projection before the block's mixer runs
            if (!(gl.d_mtp_x          = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            if (!(gl.d_mtp_res        = gl.dev_alloc<__nv_bfloat16>((size_t)Tmax * H, err))) return false;
            impl_->max_eb_total = std::max(impl_->max_eb_total, m.moe.eb.total());
            m.loaded = true;
            placement_.mtp_loaded = true;
        }

        size_t fb1 = 0;
        cudaMemGetInfo(&fb1, &tb);
        const size_t used_b = (fb0 > fb1) ? (fb0 - fb1) : 0;
        placement_.dense_gib[(size_t)(n_gpus - 1)] += (double)used_b / (1024.0 * 1024.0 * 1024.0);
    }

    // Allocate reusable FP8/K-quant prefill dequant scratch (sm_80+) OR Turing sm_75 FP16 TC scratch + promo ring
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t need = 0;
        const size_t max_q = std::max(g.max_fp8_elems, g.max_deq_elems);
        const size_t f32_io_need = (size_t)2 * (size_t)Tmax * g.max_linear_io;
        if (!g.has_bf16_tc) {
            need = std::max(std::max(g.max_linear_elems, max_q) + (size_t)Tmax * g.max_linear_io, f32_io_need);
        } else if (max_q > 0) {
            // FP8 / K-quant dequant of the largest matrix; the f32 IO part only serves the K-quant f32 paths (GGUF)
            need = (g.max_deq_elems > 0) ? std::max(max_q, f32_io_need) : max_q;
        }
        if (g.has_bf16_tc && g.super_tokens > Tmax) {
            // a pass repeats a block's router and mixer matrices chunk by chunk, then its up_proj and shared expert: room for each set
            for (const auto& bw : impl_->blocks) {
                if (bw.gpu_slot != gi) continue;
                size_t first = 0, tail = 0;
                auto add = [](size_t& sum, const NcLinearWeight& w) { if (!w.bf16 && nc_can_unpack_linear_bf16(w)) sum += (size_t)w.N * (size_t)w.K; };
                for (const NcLinearWeight* w : {&bw.moe.gate, &bw.moe.down_proj, &bw.gdp.w_fused_in, &bw.gdp.wo, &bw.dsa.w_fused_in, &bw.dsa.idx_wq_b,
                                                &bw.dsa.wo, &bw.dense.w1, &bw.dense.w2, &bw.gdp.wq, &bw.gdp.wk, &bw.gdp.wv, &bw.gdp.wo_gate, &bw.gdp.w_decay,
                                                &bw.gdp.w_beta, &bw.dsa.wq, &bw.dsa.wk, &bw.dsa.wv, &bw.dsa.idx_wk, &bw.dsa.idx_w_proj}) add(first, *w);
                for (const NcLinearWeight* w : {&bw.moe.up_proj, &bw.moe.shared_w1, &bw.moe.shared_w2}) add(tail, *w);
                need = std::max({need, first, tail});
            }
        }
        if (need > 0) {
            if (!(g.d_fp8_deq = g.dev_alloc<__nv_bfloat16>(need, err))) return false;
            g.fp8_deq_elems = need;
        }
        if (opts.promote_thresh > 0 && impl_->max_eb_total > 0) {
            for (int ri = 0; ri < GpuCtx::PROMO_RING; ++ri) {
                NC_CUDA_CHECK(cudaMallocHost(&g.h_promo_ring[ri], impl_->max_eb_total));
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.promo_ring_ev[ri], cudaEventDisableTiming));
                NC_CUDA_CHECK(cudaEventRecord(g.promo_ring_ev[ri], g.copy_stream));
            }
        }
    }

    int peer_slots_per_layer = 0;
    if (opts.peer_device >= 0) {
        if (n_gpus != 1 || opts.peer_device == opts.gpu_ids[0]) {
            err = "Asymmetric --peer-device requires --gpus 1 and peer_device != primary gpu_id";
            return false;
        }
        int dev_count = 0;
        NC_CUDA_CHECK(cudaGetDeviceCount(&dev_count));
        if (opts.peer_device >= dev_count) {
            err = "Invalid --peer-device " + std::to_string(opts.peer_device) + " (only " + std::to_string(dev_count) + " CUDA devices)";
            return false;
        }
        auto& p = impl_->peer;
        p.dev_id = opts.peer_device;
        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        cudaDeviceProp prop{};
        NC_CUDA_CHECK(cudaGetDeviceProperties(&prop, p.dev_id));
        p.dev_name = prop.name;
        p.sm_version = prop.major * 10 + prop.minor;
        NC_CUDA_CHECK(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.done_ev, cudaEventDisableTiming));
        NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.ev_h2d_groups, cudaEventDisableTiming));

        if (!(p.d_latent_in       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * L, err))) return false;
        if (!(p.d_moe_inter       = p.dev_alloc<__nv_bfloat16>((size_t)Tmax * K * I, err))) return false;
        if (!(p.d_latent_accum    = p.dev_alloc<float>((size_t)Tmax * L, err))) return false;
        if (!(p.d_w1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s1_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_w2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_s2_ptrs         = p.dev_alloc<const uint8_t*>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_tok        = p.dev_alloc<int32_t>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_wt         = p.dev_alloc<float>((size_t)Tmax * K, err))) return false;
        if (!(p.d_groups          = p.dev_alloc<GpuExpertGroup>((size_t)Tmax * K, err))) return false;
        if (!(p.d_task_pkt        = p.dev_alloc<GpuTaskPacket>(PeerCtx::TASK_PKT_RING, err))) return false;
        if (!(p.d_blocks_finished = p.dev_alloc<int>(1, err))) return false;
        NC_CUDA_CHECK(cudaMemset(p.d_blocks_finished, 0, sizeof(int)));
        if (impl_->is_gguf) {
            if (!(p.d_moe_lat_q8   = p.dev_alloc<uint8_t>((size_t)Tmax * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_glat_q8  = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(L), err))) return false;
            if (!(p.d_moe_inter_q8 = p.dev_alloc<uint8_t>((size_t)Tmax * K * nc_act_img_col_bytes(I), err))) return false;
        }

        NC_CUDA_CHECK(cudaMallocHost(&p.h_w1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s1_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_w2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_s2_ptrs, (size_t)Tmax * K * sizeof(void*)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_tok, (size_t)Tmax * K * sizeof(int32_t)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_wt, (size_t)Tmax * K * sizeof(float)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_groups, (size_t)Tmax * K * sizeof(GpuExpertGroup)));
        NC_CUDA_CHECK(cudaMallocHost(&p.h_task_pkt, (size_t)PeerCtx::TASK_PKT_RING * sizeof(GpuTaskPacket)));

        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaMallocHost(&p.h_latent_in_ring[ri], (size_t)Tmax * L * sizeof(__nv_bfloat16)));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.in_h2d_ev[ri], cudaEventDisableTiming));
            NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_latent_out_ring[ri], (size_t)Tmax * L * sizeof(float),
                                        cudaHostAllocPortable | cudaHostAllocMapped));
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_peer[ri], (void*)p.h_latent_out_ring[ri], 0));
        }
        NC_CUDA_CHECK(cudaHostAlloc((void**)&p.h_done_flag, sizeof(uint32_t),
                                    cudaHostAllocPortable | cudaHostAllocMapped));
        *p.h_done_flag = 0;
        p.seq = 0;
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_peer, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(impl_->gpus[0].dev_id));
        for (int ri = 0; ri < PeerCtx::RING; ++ri) {
            NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_latent_out_main[ri], (void*)p.h_latent_out_ring[ri], 0));
            NC_CUDA_CHECK(cudaEventCreateWithFlags(&p.main_read_ev[ri], cudaEventDisableTiming));
        }
        NC_CUDA_CHECK(cudaHostGetDevicePointer(&p.d_done_flag_main, (void*)p.h_done_flag, 0));

        NC_CUDA_CHECK(cudaSetDevice(p.dev_id));
        size_t p_free = 0, p_tot = 0;
        cudaMemGetInfo(&p_free, &p_tot);
        size_t p_reserve = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t p_avail = (p_free > p_reserve) ? (p_free - p_reserve) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            p_avail = std::min(p_avail, cap_b);
        }
        size_t sum_eb_all = 0;
        for (int b = 0; b < n_blocks; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) sum_eb_all += impl_->blocks[(size_t)b].moe.eb.total();
        }
        if (impl_->mtp.loaded) sum_eb_all += impl_->mtp.moe.eb.total();
        if (sum_eb_all > 0) {
            peer_slots_per_layer = (int)(p_avail / sum_eb_all);
            peer_slots_per_layer = std::min(peer_slots_per_layer, cfg_.num_experts);
        }
        placement_.peer_device = p.dev_id;
        placement_.peer_slots_per_moe = peer_slots_per_layer;
        placement_.peer_direct_signal = impl_->peer_direct_signal;
    }

    impl_->eprof_path = Impl::resolve_eprof_path(opts);
    placement_.eprof_loaded = Impl::read_eprof_file(impl_->eprof_path, cfg_.num_moe_layers, cfg_.num_experts, impl_->eprof_counts);

    int total_vram_exp = 0;
    int total_peer_exp = 0;
    int total_moe_exp = cfg_.num_moe_layers * cfg_.num_experts + (impl_->mtp.loaded ? cfg_.num_experts : 0);
    std::vector<int> blk_moe_idx(impl_->blocks.size(), -1);
    {
        int mi = 0;
        for (size_t b = 0; b < impl_->blocks.size(); ++b) {
            if (impl_->blocks[b].spec.ffn == FfnKind::MOE) blk_moe_idx[b] = mi++;
        }
    }
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t free_b = 0, tot_b = 0;
        cudaMemGetInfo(&free_b, &tot_b);

        std::vector<std::pair<MoeLayerWeights*, int>> gpu_moes;
        for (int b = placement_.block_start[(size_t)gi]; b < placement_.block_end[(size_t)gi]; ++b) {
            if (impl_->blocks[(size_t)b].spec.ffn == FfnKind::MOE) {
                gpu_moes.push_back({&impl_->blocks[(size_t)b].moe, blk_moe_idx[(size_t)b]});
            }
        }
        if (impl_->mtp.loaded && impl_->mtp.gpu_slot == gi) gpu_moes.push_back({&impl_->mtp.moe, -1});

        size_t reserve_b = (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0);
        size_t avail_b = (free_b > reserve_b) ? (free_b - reserve_b) : 0;
        if (opts.vram_experts_cap_gib >= 0.0) {
            size_t cap_b = (size_t)(opts.vram_experts_cap_gib * 1024.0 * 1024.0 * 1024.0);
            avail_b = std::min(avail_b, cap_b);
        }
        if (opts.elastic) {
            const size_t gran = (size_t)nc_vmm_chunk_bytes(g.dev_id);   // the pool's last chunk may be partly used
            avail_b = (avail_b > gran) ? (avail_b - gran) : 0;
        }
        size_t sum_eb = 0;
        for (auto& pr : gpu_moes) sum_eb += pr.first->eb.total();
        // --elastic: what the KV still maps when it grows to --ctx, taken back from the expert pool then
        uint64_t kv_more = 0;
        if (opts.elastic) {
            for (DsaCache* dc : g.elastic_dsas) {
                const uint64_t gr = dc->k_vmm.granularity();
                const size_t kv_row_b = nc_kv_row_bytes(cfg_.head_dim, dc->kv_type);
                const size_t idx_row_b = (size_t)cfg_.dsa_head_dim * sizeof(__nv_bfloat16);
                const int64_t need = 2 * Impl::kv_chunks_for_bytes(opts.max_ctx, kv_row_b, gr) +
                                     Impl::kv_chunks_for_bytes(opts.max_ctx, idx_row_b, gr);
                const int64_t have = dc->k_vmm.mapped_prefix() + dc->v_vmm.mapped_prefix() + dc->idx_vmm.mapped_prefix();
                if (need > have) kv_more += (uint64_t)(need - have) * gr;
            }
        }
        // expert slots per layer when `stage_b` bytes go to the staging area, and the fewest a layer keeps: the elastic
        // floor (the slots left when the KV is mapped up to --ctx, minus a margin for chunk rounding) or all of them
        auto slots_for = [&](size_t stage_b) -> int {
            if (sum_eb == 0 || avail_b <= stage_b) return 0;
            return (int)std::min<size_t>((avail_b - stage_b) / sum_eb, (size_t)cfg_.num_experts);
        };
        auto fewest_slots = [&](int slots) -> int {
            if (!opts.elastic) return slots;
            const uint64_t total_exp_bytes = (uint64_t)slots * sum_eb;
            const int64_t fl = sum_eb > 0 && total_exp_bytes > kv_more ? (int64_t)((total_exp_bytes - kv_more) / sum_eb) - 2 : 0;
            return (fl <= 0) ? 0 : (fl >= slots ? slots : (int)fl);
        };
        // --prefill-experts gpu: the staging area comes out of the expert cache's share (one MXFP4 expert per slot).  By
        // default (--prefill-stage-slots auto) it holds every expert a layer can miss - all but the fewest it keeps cached -
        // so a prompt chunk sends no expert to the CPU.  Each staging slot costs every cached layer 1/L of a slot, so the size
        // settles in a few rounds.
        size_t stage_slot_b = 0;
        int stage_slots = 0;
        // tiled experts never run on the CPU: decode windows need the area even where the cache misses few experts
        const int stage_floor = impl_->tile_gguf ? GpuCtx::MIN_WINDOW_STAGE : 0;
        // pictures are encoded in the staging area
        size_t vision_b = 0;
        if (gi == 0 && !opts.vision_dir.empty()) {
            NcVisionConfig vc;
            if (!nc_read_vision_config(opts.vision_dir, vc, err)) return false;
            vision_b = nc_vision_lease_bytes(vc);
        }
        // the most experts a layer can lack: those the cache does not hold and, for tiled ones (no other place to run), a promotion batch in flight
        auto can_miss = [&](int fewest) {
            return std::min(cfg_.num_experts, cfg_.num_experts - fewest + (impl_->tile_gguf ? MoeLayerWeights::MAX_PROMO_BATCH : 0));
        };
        if (opts.prefill_experts_gpu && !gpu_moes.empty()) {
            for (auto& pr : gpu_moes) if (!pr.first->is_kquant) stage_slot_b = std::max(stage_slot_b, pr.first->eb.total());
            if (stage_slot_b > 0 && opts.prefill_stage_slots >= 0) {
                stage_slots = std::min(opts.prefill_stage_slots, cfg_.num_experts);
            } else if (stage_slot_b > 0) {
                for (int it = 0; it < 8; ++it) {
                    const int want = can_miss(fewest_slots(slots_for((size_t)stage_slots * stage_slot_b)));
                    if (want <= stage_slots) break;
                    stage_slots = want;
                }
                stage_slots = std::max({stage_slots, stage_floor, (int)((vision_b + stage_slot_b - 1) / stage_slot_b)});
                // at most what the guard below lets through (under half of the expert share), so a tight card gets a
                // smaller staging area instead of none
                stage_slots = std::min(stage_slots, (int)((avail_b / 2 > 0 ? avail_b / 2 - 1 : 0) / stage_slot_b));
            }
            const size_t stage_b = (size_t)stage_slots * stage_slot_b;
            if (stage_slots > 0 && avail_b > 2 * stage_b) avail_b -= stage_b;
            else stage_slots = 0;
        }
        const int slots_per_layer = slots_for(0);
        if (opts.elastic && !gpu_moes.empty() && slots_per_layer > 0) {
            const size_t total_exp_bytes = (size_t)slots_per_layer * sum_eb;
            size_t off = 0;
            g.elastic_row = sum_eb;
            for (auto& pr : gpu_moes) {
                g.elastic_moes.push_back(pr.first);
                g.elastic_moe_max_slots.push_back(slots_per_layer);
                g.elastic_moe_off.push_back(off);
                pr.first->slot_stride = sum_eb;
                off += pr.first->eb.total();
            }
            // the slots per layer left when the KV is mapped up to --ctx size the exclusive host arenas
            g.elastic_floor_slots = fewest_slots(slots_per_layer);
            if (!g.elastic_exp_vmm.reserve(g.dev_id, total_exp_bytes) ||
                !g.elastic_exp_vmm.map_range(0, g.elastic_exp_vmm.chunks(), [&]() {
                    return nc_vmm_chunk_new(g.dev_id, g.elastic_exp_vmm.granularity());
                })) {
                err = "CUDA VMM (--elastic) expert pool allocation failed on GPU " + std::to_string(g.dev_id);
                return false;
            }
            for (size_t i = 0; i < g.elastic_moes.size(); ++i) {
                g.elastic_moes[i]->d_expert_pool = g.elastic_exp_vmm.base() + g.elastic_moe_off[i];
            }
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Elastic expert pool on GPU %d: %d slots per layer, interleaved, %.1f MiB chunks; %d left when the "
                             "KV is mapped up to --ctx\n", g.dev_id, slots_per_layer,
                             (double)g.elastic_exp_vmm.granularity() / (1024.0 * 1024.0), g.elastic_floor_slots);
            }
        }
        if (stage_slots > 0) {
            // no layer misses more experts than the cache does not hold (at its fewest: the elastic floor)
            stage_slots = std::min(stage_slots, std::max({stage_floor, can_miss(fewest_slots(slots_per_layer)), (int)((vision_b + stage_slot_b - 1) / stage_slot_b)}));
            if (stage_slots > 0) {
                g.d_stage_pool = g.dev_alloc<uint8_t>((size_t)stage_slots * stage_slot_b, err);
                if (!g.d_stage_pool) return false;
                g.stage_slots = stage_slots;
                g.stage_slot_bytes = stage_slot_b;
                g.stage_group_slots = stage_slots / GpuCtx::STAGE_GROUPS;
                if (const char* f = std::getenv("NC_STAGE_CACHE")) g.stage_cache_on = f[0] != '0';
                if (opts.window_stage_keep >= 0 && stage_slots < GpuCtx::MIN_WINDOW_STAGE && !opts.quiet)
                    std::fprintf(stderr, "[nc] The staging area (%d slots) is too small for decode windows (%d): their missing experts run on the CPU\n",
                                 stage_slots, GpuCtx::MIN_WINDOW_STAGE);
                g.stage_tags.assign((size_t)stage_slots, GpuCtx::StageTag{});
                g.stage_stamp.assign((size_t)stage_slots, 0);
                g.stage_clock = 0;
                g.stage_cursor = 0;
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&g.ev_stage, cudaEventDisableTiming));
            }
        }
        if (impl_->tile_gguf && g.stage_slots < std::max(stage_floor, can_miss(fewest_slots(slots_per_layer)))) {
            // these experts run on the GPU only, so the staging area must hold every expert a layer can miss
            err = "the staging area holds " + std::to_string(g.stage_slots) + " experts, a layer can miss " +
                  std::to_string(can_miss(fewest_slots(slots_per_layer))) + ": use a smaller --ctx or --prefill-stage-slots auto (NC_IQ_KERNEL=int8: the K-quant kernels)";
            return false;
        }
        if (g.super_tokens > 0 && g.stage_group_slots == 0)
            impl_->pass_blocker = "the staging area has room for " + std::to_string(g.stage_slots) + " experts, fewer than its " +
                                  std::to_string(GpuCtx::STAGE_GROUPS) + " groups";
        placement_.vram_slots_per_moe[(size_t)gi] = slots_per_layer;
        for (auto& pr : gpu_moes) {
            MoeLayerWeights* mp = pr.first;
            const int mi = pr.second;
            const uint64_t* hot_ptr = (placement_.eprof_loaded && mi >= 0 && mi < cfg_.num_moe_layers)
                ? (impl_->eprof_counts.data() + (size_t)mi * cfg_.num_experts) : nullptr;
            const bool use_gguf_exp = (mp->gguf_src != nullptr) && !mp->tiled;
            PeerCtx* peer_arg = (gi == 0 && impl_->peer.active()) ? &impl_->peer : nullptr;
            int peer_sl_arg   = (gi == 0 && impl_->peer.active()) ? peer_slots_per_layer : 0;
            bool ok = use_gguf_exp
                ? impl_->gguf_load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh, err, peer_arg, peer_sl_arg, hot_ptr)
                : impl_->load_moe_experts_placed(g, *mp, cfg_, slots_per_layer, opts.promote_thresh,
                                                 opts.host_experts_exclusive, err, peer_arg, peer_sl_arg, hot_ptr,
                                                 g.elastic_exp_vmm.chunks() > 0 ? g.elastic_floor_slots : -1);
            if (!ok) return false;
            if ((g.stage_slots > 0 || mp->exclusive_host) && mp->host_arena && mp->host_arena_bytes > 0) {
                // page-locked host experts copy to the staging area at PCIe speed; where Windows refuses more locked memory
                // the copies still work, through the driver's pageable path (slower)
                if (cudaHostRegister(mp->host_arena.get(), mp->host_arena_bytes, 0) == cudaSuccess) {
                    mp->host_registered = true;
                    stage_pinned_bytes += mp->host_arena_bytes;
                } else {
                    (void)cudaGetLastError();
                }
            }
            if (mp->exclusive_host) {
                ++exclusive_layers;
                if (!mp->host_registered) {
                    // the copy back of an evicted expert needs page-locked memory: without it this layer's VRAM set stays
                    // as loaded (no promotions), which keeps every expert either in VRAM or in its host slot
                    mp->pinned_mxfp4_no_host = true;
                    ++exclusive_static_layers;
                }
            }
            if (opts.promote_thresh > 0 && !mp->pinned_mxfp4_no_host) {
                NC_CUDA_CHECK(cudaEventCreateWithFlags(&mp->promo_ev, cudaEventDisableTiming));
            }
            total_vram_exp += mp->vram_slots;
            total_peer_exp += mp->peer_vram_slots;
            total_ram_bytes += mp->host_arena_bytes;
            placement_.expert_vram_gib[(size_t)gi] += (double)((size_t)mp->vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
            placement_.peer_expert_vram_gib += (double)((size_t)mp->peer_vram_slots * mp->eb.total()) / (1024.0 * 1024.0 * 1024.0);
        }
    }
    if (!opts.quiet) {
        for (const auto& g : impl_->gpus) {
            if (g.stage_slots > 0) {
                std::fprintf(stderr, "[nc] Prompt experts on GPU %d: staging %d slots (%.2f GiB); host experts page-locked %.2f of %.2f GiB\n",
                             g.dev_id, g.stage_slots, (double)((size_t)g.stage_slots * g.stage_slot_bytes) / (1024.0 * 1024.0 * 1024.0),
                             (double)stage_pinned_bytes / (1024.0 * 1024.0 * 1024.0), (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
        if (exclusive_layers > 0) {
            std::fprintf(stderr, "[nc] Host experts exclusive in %d MoE layers: RAM holds only the experts not in VRAM (+%d spare "
                         "per layer, + the slots an elastic pool can give back); %d layer(s) static because the driver "
                         "refused to page-lock them\n",
                         exclusive_layers, MoeLayerWeights::MAX_PROMO_BATCH, exclusive_static_layers);
        }
        if (impl_->check_host_experts) {
            std::fprintf(stderr, "[nc] NC_CHECK_HOST_EXPERTS=1: every promotion is compared with the checkpoint (slow)\n");
        }
    }
    for (auto& g : impl_->gpus) {
        if (g.super_tokens == 0 || impl_->pass_blocker.empty()) continue;
        // chunk by chunk instead; the per-task scratch, sized for passes, bounds the chunk
        g.super_tokens = 0;
        opts_.max_chunk = std::min(opts_.max_chunk, g.moe_scratch_tasks / K);
        std::fprintf(stderr, "[nc] warning: no prompt passes, prompts run slower in chunks of %d tokens: %s\n", opts_.max_chunk, impl_->pass_blocker.c_str());
    }
    placement_.total_vram_experts = total_vram_exp;
    placement_.total_peer_experts = total_peer_exp;
    placement_.total_moe_experts = total_moe_exp;
    placement_.expert_ram_gib = (double)total_ram_bytes / (1024.0 * 1024.0 * 1024.0);

    // Opportunistic BF16 dense prefill cache in leftover VRAM (never steals expert/KV headroom).
    // Eliminates repeated per-chunk dequantization of quantized dense weights during long prefill.
    for (int gi = 0; gi < n_gpus; ++gi) {
        auto& g = impl_->gpus[(size_t)gi];
        if (!g.has_bf16_tc) continue;
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        size_t fb = 0, tb = 0;
        cudaMemGetInfo(&fb, &tb);
        const size_t keep_b = std::max<size_t>(256ULL << 20, (size_t)(opts.vram_reserve_gib * 1024.0 * 1024.0 * 1024.0));
        size_t budget_b = (fb > keep_b) ? (fb - keep_b) : 0;
        if (budget_b < (64ULL << 20)) continue;
        int cached_cnt = 0;
        size_t cached_bytes = 0;
        auto try_cache = [&](NcLinearWeight& w) {
            if (!nc_can_cache_linear_bf16(w)) return;
            const size_t bytes = (size_t)w.N * (size_t)w.K * sizeof(__nv_bfloat16);
            if (bytes > budget_b) return;
            std::string cerr;
            __nv_bfloat16* p = g.dev_alloc<__nv_bfloat16>((size_t)w.N * (size_t)w.K, cerr);
            if (!p) { budget_b = 0; return; }
            nc_cache_linear_bf16(w, p, g.stream);
            w.bf16 = p;
            budget_b -= bytes;
            cached_bytes += bytes;
            cached_cnt++;
        };
        for (auto& bw : impl_->blocks) {
            if (bw.gpu_slot != gi) continue;
            if (bw.spec.mixer == MixerKind::GDP) {
                try_cache(bw.gdp.w_fused_in);
                try_cache(bw.gdp.wq); try_cache(bw.gdp.wk); try_cache(bw.gdp.wv);
                try_cache(bw.gdp.wo_gate); try_cache(bw.gdp.w_decay); try_cache(bw.gdp.w_beta);
                try_cache(bw.gdp.wo);
            } else {
                try_cache(bw.dsa.w_fused_in);
                try_cache(bw.dsa.wq); try_cache(bw.dsa.wk); try_cache(bw.dsa.wv); try_cache(bw.dsa.wo);
                try_cache(bw.dsa.idx_wq_b); try_cache(bw.dsa.idx_wk); try_cache(bw.dsa.idx_w_proj);
            }
            if (bw.spec.ffn == FfnKind::DENSE) {
                try_cache(bw.dense.w1); try_cache(bw.dense.w2);
            } else {
                try_cache(bw.moe.gate); try_cache(bw.moe.down_proj); try_cache(bw.moe.up_proj);
                try_cache(bw.moe.shared_w1); try_cache(bw.moe.shared_w2);
            }
        }
        if (cached_cnt > 0) {
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
            placement_.dense_gib[(size_t)gi] += (double)cached_bytes / (1024.0 * 1024.0 * 1024.0);
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc]   GPU %d: dense BF16 prefill cache = %d weights (%.2f GiB)\n",
                             g.dev_id, cached_cnt, (double)cached_bytes / (1024.0 * 1024.0 * 1024.0));
            }
        }
    }

    impl_->cpu_pool = std::make_unique<CpuMxfp4Pool>(opts.cpu_threads);
    if (opts.lookup_min_match > 0) {
        const int min_m = std::max(3, opts.lookup_min_match);
        impl_->suffix_drafter = std::make_unique<strata::spec::SuffixDrafter>(
            min_m, 32, (size_t)std::max(opts.max_ctx, 16384));
        impl_->suffix_drafter->configure_from_env();
        impl_->suffix_synced_len = 0;
    }
    if (!opts.vision_dir.empty()) {
        if (!impl_->vision.open(opts.vision_dir, err)) return false;
        if (impl_->vision.config().out_dim != cfg_.dim) {
            err = "vision out_dim (" + std::to_string(impl_->vision.config().out_dim) +
                  ") != model dim (" + std::to_string(cfg_.dim) + ")";
            return false;
        }
    }
    if (impl_->vision.is_open()) {
        impl_->vision_read_ahead.stop.store(false);
        impl_->vision_read_ahead.thread = std::thread([this] { impl_->vision.read_ahead(impl_->vision_read_ahead.stop); });
    }
    reset_state();

    double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (!opts.quiet) {
        std::fprintf(stderr, "[nc] Loaded in %.2fs | CPU=%d thr (mxfp4=%s, sk=%s) | FP8=%d KQ_lin=%d KQ_exp=%d SK=%d | P2P=%d | overlap=%d | promote=%d | MTP=%d | eprof=%d | kv=%s | chunk=%d\n",
                     load_s, impl_->cpu_pool->num_threads(), active_mxfp4_cpu_isa(), strata::quant::sk::active_sk_isa(),
                     impl_->fp8_linear_count, impl_->kquant_linear_count, impl_->kquant_expert_count, impl_->sk_expert_count,
                     (int)impl_->p2p_ok, (int)opts.shortcut_overlap, opts.promote_thresh, (int)impl_->mtp.loaded,
                     (int)placement_.eprof_loaded, nc_kv_type_name(opts.kv_type), opts_.max_chunk);
        if (impl_->dense_fp8_packed > 0 || impl_->dense_fp8_kept > 0) {
            std::fprintf(stderr, "[nc] Dense weights as exact FP8_B32 (--dense-fp8): %d matrices, %.2f GiB saved; %d kept BF16 "
                         "(not exactly e4m3 x 2^k, or stacked with unscaled parts)\n", impl_->dense_fp8_packed,
                         (double)impl_->dense_fp8_saved_b / (1024.0 * 1024.0 * 1024.0), impl_->dense_fp8_kept);
        }
        if (impl_->tile_gguf) {
            std::fprintf(stderr, "[nc] GGUF weights through the matrix cores, no int8 activations: experts and %d dense matrices%s\n", impl_->tile_linear_count,
                         impl_->kquant_linear_count > 0 ? (" (" + std::to_string(impl_->kquant_linear_count) + " more keep the K-quant kernels)").c_str() : "");
        }
        if (impl_->dense_p12_packed > 0) {
            std::fprintf(stderr, "[nc] BF16 weights in 12 bits, lossless: %d matrices, %.2f GiB saved; %d stay BF16\n", impl_->dense_p12_packed,
                         (double)impl_->dense_p12_saved_b / (1024.0 * 1024.0 * 1024.0), impl_->dense_p12_kept);
        }
        for (int gi = 0; gi < n_gpus; ++gi) {
            const auto& g = impl_->gpus[(size_t)gi];
            std::fprintf(stderr, "[nc]   GPU %d (%s, sm_%d %s, blocks %d..%d): dense=%.2f GiB, kv+scratch=%.2f GiB, experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         opts.gpu_ids[(size_t)gi], g.dev_name.c_str(), g.sm_version, g.has_bf16_tc ? "BF16-TC" : "FP16-TC",
                         placement_.block_start[(size_t)gi], placement_.block_end[(size_t)gi] - 1,
                         placement_.dense_gib[(size_t)gi], placement_.kv_state_gib[(size_t)gi],
                         placement_.expert_vram_gib[(size_t)gi],
                         placement_.vram_slots_per_moe[(size_t)gi], cfg_.num_experts,
                         100.0 * placement_.vram_slots_per_moe[(size_t)gi] / cfg_.num_experts);
        }
        if (impl_->peer.active()) {
            std::fprintf(stderr, "[nc]   Peer GPU %d (%s, sm_%d, direct_signal=%d): experts=%.2f GiB (%d/%d slots/MoE = %.1f%%)\n",
                         impl_->peer.dev_id, impl_->peer.dev_name.c_str(), impl_->peer.sm_version,
                         (int)impl_->peer_direct_signal, placement_.peer_expert_vram_gib,
                         placement_.peer_slots_per_moe, cfg_.num_experts,
                         100.0 * placement_.peer_slots_per_moe / cfg_.num_experts);
        }
        std::fprintf(stderr, "[nc]   Total VRAM experts: %d/%d (%.1f%%, peer=%d) | Host RAM experts: %.2f GiB\n",
                     total_vram_exp + total_peer_exp, total_moe_exp,
                     100.0 * (total_vram_exp + total_peer_exp) / total_moe_exp,
                     total_peer_exp, placement_.expert_ram_gib);
    }
    impl_->window_stage_keep = opts.window_stage_keep;
    if ((!impl_->is_gguf || impl_->tile_gguf) && opts_.max_chunk > 6) {
        for (int gi = 0; gi < n_gpus; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            impl_->warm_up_gemms(g, gi, opts_.max_chunk, cfg_);
            NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
        }
    }
#if defined(__HIP_PLATFORM_AMD__)
    const bool mtp_gfx12 = nc_grouped_mxfp4_tc_supported(0);   // the cost policy was measured on RDNA4 only
#else
    const bool mtp_gfx12 = false;
#endif
    impl_->mtp_cost_on = (opts.mtp_policy == 1) || (opts.mtp_policy < 0 && mtp_gfx12);
    {
        // --host-transfers (GpuCtx::mapped): one GPU without a peer only; the copies stay for more GPUs and for CUDA by default
#if defined(__HIP_PLATFORM_AMD__) && defined(_WIN32)
        const bool want_map = (opts.host_transfers != 0);   // measured on Windows only (R9700); elsewhere opt-in
#else
        const bool want_map = (opts.host_transfers == 1);
#endif
        if (want_map && impl_->gpus.size() == 1 && !impl_->peer.active()) {
            auto& g = impl_->gpus[0];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
            const int MT = GpuCtx::MAPPED_MAX_T;
            const int K = cfg_.num_experts_per_tok, L = cfg_.expert_latent_dim, H = cfg_.dim;
            auto up = [](size_t v) { return (v + 63u) & ~size_t(63); };
            size_t off = 0;
            g.map_router = off;
            g.map_router_wts = up((size_t)MT * K * sizeof(int32_t));
            g.map_router_lat = g.map_router_wts + up((size_t)MT * K * sizeof(float));
            off += std::max(up(g.map_router_lat + (size_t)MT * L * sizeof(float)), up(128u + (size_t)L * sizeof(float)));
            g.map_flag = off;
            off += 64;
            g.map_tasks = off;
            g.map_tasks_tok = up((size_t)MT * K * sizeof(GpuExpertGroup));
            g.map_tasks_wt = g.map_tasks_tok + up((size_t)MT * K * sizeof(int32_t));
            off += std::max(up(g.map_tasks_wt + (size_t)MT * K * sizeof(float)), up(GpuCtx::MAP_TASKS_STAGED + sizeof(GpuTaskPacket)));
            g.map_cpu = off;
            off += up((size_t)MT * L * sizeof(float));
            g.map_emb = off;
            g.map_emb_bytes = up((size_t)MT * H * sizeof(uint16_t));
            off += GpuCtx::MAP_EMB_RING * g.map_emb_bytes;
            g.map_ids = off;
            off += 64 * sizeof(int32_t);
            g.map_spec = off;
            off += up(GpuCtx::SPEC_BYTES);
            NC_CUDA_CHECK(cudaHostAlloc(&g.h_map, off, cudaHostAllocMapped | cudaHostAllocPortable));
            std::memset(g.h_map, 0, off);
            NC_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&g.d_map), g.h_map, 0));
            g.map_seq = 0;
            g.mapped = true;
            g.map_flush = 1u | 2u | 8u | 16u;   // measured best on the R9700 (plain decode 42.4 -> 45.1 tok/s vs none)
            if (const char* f = std::getenv("NC_MAP_FLUSH")) g.map_flush = (unsigned int)std::strtoul(f, nullptr, 0) & 31u;
            if (const char* f = std::getenv("NC_MAP_PARTS")) g.map_parts = (unsigned int)std::strtoul(f, nullptr, 0) & 31u;
            if (std::getenv("NC_MAP_FLUSH") || std::getenv("NC_MAP_PARTS")) {
                std::fprintf(stderr, "[nc] diagnostics: NC_MAP_FLUSH=%u NC_MAP_PARTS=%u\n", g.map_flush, g.map_parts);
            }
            if (!opts.quiet) {
                std::fprintf(stderr, "[nc] Host transfers of forwards up to %d tokens: mapped memory (%.1f KiB)\n", MT, (double)off / 1024.0);
            }
        } else if (opts.host_transfers == 1) {
            std::fprintf(stderr, "[nc] --host-transfers mapped: one GPU without a peer only; using copies\n");
        }
    }
    if (opts.profile_every > 0) {
        if (impl_->gpus.size() == 1 && !impl_->peer.active()) {
            NcProfiler::Config pc;
            pc.every = opts.profile_every;
            pc.levels = opts.profile_levels;
            pc.out_dir = opts.profile_out;
            pc.prefill = opts.profile_prefill;
            cudaSetDevice(impl_->gpus[0].dev_id);
            const std::string perr = impl_->prof.init(pc, impl_->gpus[0].stream, impl_->gpus[0].dev_id);
            impl_->prof.set_copy_stream(impl_->gpus[0].copy_stream);
            if (!perr.empty()) {
                std::fprintf(stderr, "[nc] %s: the profiler stays off\n", perr.c_str());
            } else {
                auto& p = impl_->prof;
                const auto& g = impl_->gpus[0];
                p.add_meta("gpu", g.dev_name);
                p.add_meta("sm", std::to_string(g.sm_version));
                p.add_meta("blocks", std::to_string(impl_->blocks.size()));
                p.add_meta("mtp_block", std::to_string(impl_->mtp_prof_block()));
                std::string kinds;   // per block: mixer (G = GDP, D = DSA) and FFN (M = MoE, F = dense, - = none)
                for (const auto& bw : impl_->blocks) {
                    if (!kinds.empty()) kinds += ' ';
                    kinds += (bw.spec.mixer == MixerKind::GDP) ? 'G' : 'D';
                    kinds += (bw.spec.ffn == FfnKind::MOE) ? 'M' : (bw.spec.ffn == FfnKind::DENSE ? 'F' : '-');
                }
                p.add_meta("block_kinds", kinds);
                for (const auto& bw : impl_->blocks) {
                    if (bw.spec.ffn != FfnKind::MOE) continue;
                    p.add_meta("expert_bytes", std::to_string(bw.moe.eb.total()));
                    break;
                }
                p.add_meta("vram_slots_per_moe", std::to_string(placement_.vram_slots_per_moe.empty() ? 0 : placement_.vram_slots_per_moe[0]));
                p.add_meta("num_experts", std::to_string(cfg_.num_experts));
                p.add_meta("experts_per_tok", std::to_string(cfg_.num_experts_per_tok));
                p.add_meta("cpu_threads", std::to_string(impl_->cpu_pool ? impl_->cpu_pool->num_threads() : 0));
                p.add_meta("cpu_isa", active_mxfp4_cpu_isa());
                p.add_meta("max_ctx", std::to_string(opts.max_ctx));
                p.add_meta("max_chunk", std::to_string(opts_.max_chunk));
                p.add_meta("promote_thresh", std::to_string(opts.promote_thresh));
                p.add_meta("shortcut_overlap", opts.shortcut_overlap ? "1" : "0");
                p.add_meta("mtp_loaded", impl_->mtp.loaded ? "1" : "0");
                p.add_meta("lm_head_bytes", std::to_string(nc_prof_weight_bytes(g.output_w)));
                p.add_meta("host_transfers", g.mapped ? "mapped" : "copy");
                p.add_meta("map_flush", std::to_string(g.map_flush));
                p.add_meta("map_parts", std::to_string(g.map_parts));
                p.add_meta("window_stage_keep", std::to_string(impl_->window_stage_keep));
                if (!opts.quiet) {
                    std::fprintf(stderr, "[nc] Decode profiler on: every %d unit(s) or MTP step(s) traced, levels %s%s%s\n",
                                 opts.profile_every, opts.profile_levels.c_str(),
                                 opts.profile_out.empty() ? "" : ", raw trace to ", opts.profile_out.c_str());
                }
            }
        } else {
            std::fprintf(stderr, "[nc] --profile: one GPU only, the profiler stays off\n");
        }
    }
    return true;
}

void NcEngine::print_profile(std::FILE* f) const { impl_->prof.report(f); }

bool NcEngine::read_final_hidden(int row, std::vector<float>& out, std::string& err) {
    auto& gl = impl_->gpus.back();
    const int H = cfg_.dim;
    std::vector<uint16_t> bf((size_t)H);
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
    NC_CUDA_CHECK(cudaMemcpy(bf.data(), gl.d_final_h + (size_t)row * H, (size_t)H * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    out.resize((size_t)H);
    for (int i = 0; i < H; ++i) out[(size_t)i] = host_bf16_to_f32(bf[(size_t)i]);
    return true;
}

void NcEngine::reset_state() {
    cur_pos_ = 0;
    active_tokens_.clear();
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        cudaSetDevice(g.dev_id);
        if (bw.spec.mixer == MixerKind::GDP) {
            auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
            cudaMemsetAsync(gs.q_conv, 0, (size_t)cfg_.gdp_q_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.k_conv, 0, (size_t)cfg_.gdp_k_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.v_conv, 0, (size_t)cfg_.gdp_v_dim() * 3 * 2, g.stream);
            cudaMemsetAsync(gs.ssm, 0, (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float), g.stream);
        }
    }
    if (impl_->mtp.loaded) impl_->mtp.pos = 0;
    impl_->shrink_kv_to_init(cfg_, opts_, stats_);
    for (auto& g : impl_->gpus) {
        cudaSetDevice(g.dev_id);
        cudaStreamSynchronize(g.stream);
    }
}

bool NcEngine::save_prefix_checkpoint() {
    std::string err;
    if (cur_pos_ <= 0 || (int)active_tokens_.size() != cur_pos_) return false;
    if ((int)impl_->prefix_kv.kv_tokens.size() < cur_pos_) return false;
    for (int i = 0; i < cur_pos_; ++i) {
        int t = active_tokens_[(size_t)i];
        if (t < 0 || impl_->prefix_kv.kv_tokens[(size_t)i] != t) return false; // physical KV must match active tokens
    }
    if (impl_->mtp.loaded && (impl_->mtp.pos < 0 || impl_->mtp.pos > (int)impl_->prefix_kv.mtp_kv_tokens.size())) {
        return false;
    }

    Impl::PrefixCheckpoint cp;
    cp.pos = cur_pos_;
    cp.mtp_pos = impl_->mtp.loaded ? impl_->mtp.pos : 0;
    cp.tokens = active_tokens_;
    if (impl_->mtp.loaded && cp.mtp_pos > 0) {
        cp.mtp_tokens.assign(impl_->prefix_kv.mtp_kv_tokens.begin(),
                             impl_->prefix_kv.mtp_kv_tokens.begin() + cp.mtp_pos);
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);
    cp.gdp.resize((size_t)cfg_.num_gdp_layers);

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        const auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        auto& snap = cp.gdp[(size_t)bw.spec.gdp_idx];
        snap.q_conv.resize(q_bytes);
        snap.k_conv.resize(k_bytes);
        snap.v_conv.resize(v_bytes);
        snap.ssm.resize(s_bytes);
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.q_conv.data(), gs.q_conv, q_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.k_conv.data(), gs.k_conv, k_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.v_conv.data(), gs.v_conv, v_bytes, cudaMemcpyDeviceToHost, g.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(snap.ssm.data(),    gs.ssm,    s_bytes, cudaMemcpyDeviceToHost, g.stream));
    }

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    cp.saved_last_h.resize((size_t)cfg_.dim);
    NC_CUDA_CHECK(cudaMemcpyAsync(cp.saved_last_h.data(), gl.d_saved_last_h,
                                  (size_t)cfg_.dim * 2, cudaMemcpyDeviceToHost, gl.stream));

    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        NC_CUDA_CHECK(cudaStreamSynchronize(g.stream));
    }

    for (auto& existing : impl_->checkpoints) {
        if (existing.pos == cp.pos && existing.tokens == cp.tokens) {
            existing = std::move(cp);
            return true;
        }
    }
    if (impl_->checkpoints.size() >= Impl::kMaxCheckpoints) {
        impl_->checkpoints.erase(impl_->checkpoints.begin());
    }
    impl_->checkpoints.push_back(std::move(cp));
    return true;
}

int NcEngine::prompt_pass_tokens() const {
    return (!impl_->gpus.empty() && impl_->gpus[0].super_tokens > 0) ? impl_->gpus[0].super_tokens : std::max(1, opts_.max_chunk);
}

int NcEngine::reuse_prefix(const int* token_ids, int prompt_len, std::string& err) {
    return reuse_prefix(token_ids, nullptr, prompt_len, err);
}

int NcEngine::reuse_prefix(const int* token_ids, const int* cache_ids, int prompt_len, std::string& err) {
    const int* cids = cache_ids ? cache_ids : token_ids;
    (void)err;
    if (!token_ids || prompt_len <= 1) {
        reset_state();
        return 0;
    }
    const int max_match = prompt_len - 1; // leave >= 1 token to forward for output logits

    // Fast path: exact append onto active KV + GDP state (zero copy, zero rollback)
    if (cur_pos_ > 0 && cur_pos_ <= max_match &&
        (int)active_tokens_.size() == cur_pos_ &&
        (int)impl_->prefix_kv.kv_tokens.size() >= cur_pos_ &&
        (!impl_->mtp.loaded || (impl_->mtp.pos >= 0 && impl_->mtp.pos <= (int)impl_->prefix_kv.mtp_kv_tokens.size()))) {
        bool match = true;
        for (int i = 0; i < cur_pos_; ++i) {
            if (active_tokens_[(size_t)i] < 0 ||
                active_tokens_[(size_t)i] != cids[i] ||
                impl_->prefix_kv.kv_tokens[(size_t)i] != cids[i]) {
                match = false;
                break;
            }
        }
        if (match) return cur_pos_;
    }

    // Search saved checkpoints for longest matching prefix <= max_match whose physical DSA & MTP KV is intact
    const int best_idx = impl_->prefix_kv.find_best_checkpoint_idx(
        cids, max_match, impl_->mtp.loaded, impl_->checkpoints);
    const Impl::PrefixCheckpoint* best = (best_idx >= 0) ? &impl_->checkpoints[(size_t)best_idx] : nullptr;

    if (!best) {
        reset_state();
        return 0;
    }

    const size_t q_bytes = (size_t)cfg_.gdp_q_dim() * 3 * 2;
    const size_t k_bytes = (size_t)cfg_.gdp_k_dim() * 3 * 2;
    const size_t v_bytes = (size_t)cfg_.gdp_v_dim() * 3 * 2;
    const size_t s_bytes = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim * sizeof(float);

    auto cuda_chk = [&](cudaError_t ce) -> bool {
        if (ce == cudaSuccess) return true;
        err = std::string("reuse_prefix CUDA error: ") + cudaGetErrorString(ce);
        reset_state();
        return false;
    };

    for (int b = 0; b < (int)impl_->blocks.size(); ++b) {
        const auto& bw = impl_->blocks[(size_t)b];
        if (bw.spec.mixer != MixerKind::GDP) continue;
        auto& g = impl_->gpus[(size_t)bw.gpu_slot];
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
        const auto& snap = best->gdp[(size_t)bw.spec.gdp_idx];
        if (!cuda_chk(cudaMemcpyAsync(gs.q_conv, snap.q_conv.data(), q_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.k_conv, snap.k_conv.data(), k_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.v_conv, snap.v_conv.data(), v_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
        if (!cuda_chk(cudaMemcpyAsync(gs.ssm,    snap.ssm.data(),    s_bytes, cudaMemcpyHostToDevice, g.stream))) return -1;
    }

    auto& gl = impl_->gpus.back();
    if (!cuda_chk(cudaSetDevice(gl.dev_id))) return -1;
    if (!cuda_chk(cudaMemcpyAsync(gl.d_saved_last_h, best->saved_last_h.data(),
                                  (size_t)cfg_.dim * 2, cudaMemcpyHostToDevice, gl.stream))) return -1;

    for (auto& g : impl_->gpus) {
        if (!cuda_chk(cudaSetDevice(g.dev_id))) return -1;
        if (!cuda_chk(cudaStreamSynchronize(g.stream))) return -1;
    }

    cur_pos_ = best->pos;
    if (impl_->mtp.loaded) impl_->mtp.pos = best->mtp_pos;
    active_tokens_ = best->tokens;
    if (impl_->suffix_drafter) {
        impl_->suffix_drafter->reset();
        impl_->suffix_synced_len = 0;
    }
    impl_->mtp_accept_ema = 0.70;
    impl_->mtp_eff_depth = opts_.mtp_depth;
    impl_->mtp_cooldown = 0;
    return best->pos;
}

bool NcEngine::forward_tokens(const int* token_ids, int T,
                              bool need_full_logits,
                              std::vector<float>* out_last_logits,
                              int* out_greedy_id,
                              std::string& err) {
    return forward_input_impl(token_ids, nullptr, nullptr, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_tokens(const int* token_ids, const int* cache_ids, const uint16_t* const* image_rows, int T,
                              bool need_full_logits, std::vector<float>* out_last_logits,
                              int* out_greedy_id, std::string& err) {
    return forward_input_impl(token_ids, cache_ids, image_rows, T, need_full_logits, out_last_logits, out_greedy_id, err);
}

bool NcEngine::forward_and_sample(const int* token_ids, int T,
                                  float temp, float top_p, float min_p, int top_k,
                                  uint64_t rng_seed, int* out_id, std::string& err) {
    if (!out_id) { err = "forward_and_sample: out_id is null"; return false; }
    if (temp <= 0.0f) {
        return forward_tokens(token_ids, T, false, nullptr, out_id, err);
    }
    if (!forward_tokens(token_ids, T, true, nullptr, nullptr, err)) return false;

    auto& gl = impl_->gpus.back();
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    const int V = cfg_.vocab_size;

    if (top_p >= 1.0f && top_k <= 0) {
        nc_sample_gumbel_f32(gl.d_logits, V, temp, min_p, rng_seed,
                             gl.d_argmax_id, gl.d_argmax_val, gl.stream);
        int32_t pred = 0;
        NC_CUDA_CHECK(cudaMemcpyAsync(&pred, gl.d_argmax_id, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        *out_id = pred;
        return true;
    }

    constexpr int MAX_CAND = 1024;
    nc_filter_logits_f32(gl.d_logits, V, temp, min_p, gl.d_argmax_val,
                         gl.d_cand_cnt, gl.d_cand_val, gl.d_cand_id, MAX_CAND, gl.stream);
    int32_t cnt = 0;
    NC_CUDA_CHECK(cudaMemcpyAsync(&cnt, gl.d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
    NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));

    std::vector<std::pair<float, int>> cands;
    if (cnt > 0 && cnt <= MAX_CAND) {
        std::vector<float> vals((size_t)cnt);
        std::vector<int32_t> ids((size_t)cnt);
        NC_CUDA_CHECK(cudaMemcpyAsync(vals.data(), gl.d_cand_val, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaMemcpyAsync(ids.data(), gl.d_cand_id, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        cands.reserve((size_t)cnt);
        for (int i = 0; i < cnt; ++i) cands.push_back({vals[(size_t)i], ids[(size_t)i]});
    } else {
        std::vector<float> logits((size_t)V);
        NC_CUDA_CHECK(cudaMemcpyAsync(logits.data(), gl.d_logits, (size_t)V * sizeof(float), cudaMemcpyDeviceToHost, gl.stream));
        NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
        float max_l = logits[0];
        for (int i = 1; i < V; ++i) if (logits[(size_t)i] > max_l) max_l = logits[(size_t)i];
        float cut = (min_p > 0.0f && min_p < 1.0f) ? (max_l + temp * std::log(min_p)) : -1e30f;
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[(size_t)i] >= cut) cands.push_back({logits[(size_t)i], i});
        }
    }

    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    if (top_k > 0 && (int)cands.size() > top_k) cands.resize((size_t)top_k);

    const float max_l = cands.empty() ? 0.0f : cands[0].first;
    const float inv_t = 1.0f / temp;
    std::vector<double> probs(cands.size());
    double sum_p = 0.0;
    for (size_t i = 0; i < cands.size(); ++i) {
        double p = std::exp((double)(cands[i].first - max_l) * (double)inv_t);
        probs[i] = p;
        sum_p += p;
    }
    if (sum_p <= 0.0 || cands.empty()) { *out_id = cands.empty() ? 0 : cands[0].second; return true; }
    for (double& p : probs) p /= sum_p;

    if (min_p > 0.0f && min_p < 1.0f) {
        double thr = (double)min_p * probs[0];
        size_t keep = 1;
        while (keep < probs.size() && probs[keep] >= thr) ++keep;
        probs.resize(keep);
        cands.resize(keep);
    }
    if (top_p > 0.0f && top_p < 1.0f) {
        double cum = 0.0;
        size_t keep = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            keep = i + 1;
            if (cum >= (double)top_p) break;
        }
        probs.resize(keep);
        cands.resize(keep);
    }

    double tot = 0.0;
    for (double p : probs) tot += p;
    std::mt19937_64 rgen(rng_seed);
    std::uniform_real_distribution<double> u01(0.0, tot);
    double r = u01(rgen), acc = 0.0;
    for (size_t i = 0; i < probs.size(); ++i) {
        acc += probs[i];
        if (r <= acc) { *out_id = cands[i].second; return true; }
    }
    *out_id = cands.back().second;
    return true;
}

bool NcEngine::forward_input_impl(const int* token_ids, const int* cache_ids,
                                  const uint16_t* const* image_rows, int T,
                                  bool need_full_logits,
                                  std::vector<float>* out_last_logits,
                                  int* out_greedy_id,
                                  std::string& err) {
    if (T <= 0) return true;
    if (!token_ids) {
        err = "forward_input_impl: token_ids is null";
        return false;
    }
    const int* cids = cache_ids ? cache_ids : token_ids;
    if (cur_pos_ + T > opts_.max_ctx) {
        err = "context overflow: pos=" + std::to_string(cur_pos_) + " + T=" + std::to_string(T) +
              " > max_ctx=" + std::to_string(opts_.max_ctx);
        return false;
    }

    const bool do_dump = !opts_.dump_taps_dir.empty() && !impl_->taps_dumped;
    int done = 0;
    while (done < T) {
        const int left = T - done;
        const bool pass = !impl_->gpus.empty() && impl_->gpus[0].super_tokens > 0 && std::min(left, opts_.max_chunk) >= GpuCtx::PROMPT_MIN_T;
        // A pass takes several chunks (Impl::run_prompt_blocks). A last chunk too short for one stays out: it runs as a window next.
        int chunk = std::min(left, pass ? impl_->gpus[0].super_tokens : opts_.max_chunk);
        if (pass && chunk % opts_.max_chunk < GpuCtx::PROMPT_MIN_T && chunk > opts_.max_chunk) chunk -= chunk % opts_.max_chunk;
        std::vector<Impl::PromptRange> subs;
        for (int o = 0; o < chunk; o += opts_.max_chunk) subs.push_back({o, std::min(opts_.max_chunk, chunk - o)});
        // --profile: a call of a few tokens is a decode unit (a verify window when step_mtp_impl says so), a longer one prefill
        impl_->prof.begin_unit(T <= NcProfiler::kMaxProfiledT ? NcUnitKind::Decode : NcUnitKind::Prefill, chunk, cur_pos_, stats_);
        impl_->prof.set_block(-1);
        {
            const int64_t t_kv0 = impl_->prof.tracing() ? NcProfiler::now() : 0;
            if (!impl_->ensure_kv_mapped(cur_pos_ + chunk, cfg_, opts_, stats_, err)) return false;
            if (impl_->prof.tracing()) impl_->prof.span(NcSpan::KvMap, t_kv0, NcProfiler::now());
        }
        bool is_last_chunk = (done + chunk == T);
        const int H = cfg_.dim;
        const int R = cfg_.num_residuals;
        const int n_gpus = (int)impl_->gpus.size();

        // Update physical DSA KV token map and invalidate any prefix checkpoints whose KV range is overwritten
        impl_->prefix_kv.on_trunk_write(cur_pos_, cids + done, chunk, impl_->checkpoints);

        impl_->stage_token_embeddings(token_ids + done, chunk, H, cfg_.vocab_size, impl_->next_emb_stage(),
                                      image_rows ? image_rows + done : nullptr);
        auto& g0 = impl_->gpus[0];
        NC_CUDA_CHECK(cudaSetDevice(g0.dev_id));
        for (const Impl::PromptRange r : subs) {
            impl_->upload_embeddings(g0, r.n, H, r.off);
            nc_embed_to_wide_streams(g0.d_emb_in, g0.d_streams + (size_t)r.off * R * H, r.n, H, R, g0.stream);
        }
        impl_->prof.mark(NcProfiler::LALL, NcTag::Embed);
        {
            cudaError_t ke = cudaGetLastError();
            if (ke == cudaErrorNoKernelImageForDevice) {
                err = "No CUDA kernel image compiled for GPU " + std::to_string(g0.dev_id) + " (" + g0.dev_name +
                      ", sm_" + std::to_string(g0.sm_version) + "). Rebuild with -DCMAKE_CUDA_ARCHITECTURES=" +
                      std::to_string(g0.sm_version);
                return false;
            } else if (ke != cudaSuccess) {
                err = std::string("CUDA launch error: ") + cudaGetErrorString(ke);
                return false;
            }
        }

        if (do_dump && done == 0) {
            std::filesystem::create_directories(opts_.dump_taps_dir);
            impl_->dump_bf16_as_f32_device(0, g0.d_emb_in, (size_t)subs.back().n * H, opts_.dump_taps_dir + "/embed.bin");
        }

        const std::string dump_dir = (do_dump && done == 0) ? opts_.dump_taps_dir : std::string();
        if (pass && !impl_->run_prompt_blocks(g0, cfg_, subs, chunk, cur_pos_, opts_, stats_, dump_dir, err)) {
            active_tokens_.clear();   // some blocks' GDP states are past cur_pos_ now: restore a checkpoint or start over
            return false;
        }
        for (int gi = 0; gi < n_gpus && !pass; ++gi) {
            auto& g = impl_->gpus[(size_t)gi];
            NC_CUDA_CHECK(cudaSetDevice(g.dev_id));

            if (gi > 0) {
                auto& gprev = impl_->gpus[(size_t)(gi - 1)];
                size_t sbytes = (size_t)chunk * R * H * sizeof(float);
                if (impl_->p2p_pair[(size_t)gi]) {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyPeerAsync(g.d_streams, g.dev_id, gprev.d_streams, gprev.dev_id, sbytes, g.stream));
                } else {
                    cudaSetDevice(gprev.dev_id);
                    cudaStreamSynchronize(gprev.stream);
                    NC_CUDA_CHECK(cudaMemcpy(impl_->h_streams_bridge, gprev.d_streams, sbytes, cudaMemcpyDeviceToHost));
                    cudaSetDevice(g.dev_id);
                    NC_CUDA_CHECK(cudaMemcpyAsync(g.d_streams, impl_->h_streams_bridge, sbytes, cudaMemcpyHostToDevice, g.stream));
                }
            }

            const int b0 = placement_.block_start[(size_t)gi];
            const int b1 = placement_.block_end[(size_t)gi];
            for (int b = b0; b < b1; ++b) {
                auto& bw = impl_->blocks[(size_t)b];
                const auto& spec = bw.spec;
                Impl::MoeDispatchPlan moe_plan;
                impl_->prof.set_block(b);

                const bool pb = cfg_.is_gguf;
                const bool dec_q8 = (chunk == 1 && impl_->is_gguf && !impl_->tile_gguf);
                if (spec.ffn == FfnKind::MOE) {
                    uint8_t* sc_q8 = (dec_q8 && (nc_qtype_is_kquant(bw.moe.gate.qtype) || nc_qtype_is_kquant(bw.moe.down_proj.qtype)))
                                     ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.moe.d_shortcut_read_logit,
                                         bw.moe.shortcut_pre_norm, g.d_shortcut,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, sc_q8);
                    impl_->prof3(NcTag::ShortcutNorm);
                    impl_->queue_moe_router(g, bw.moe, cfg_, g.d_shortcut, chunk, sc_q8);
                    impl_->prof2(NcTag::MoeRouter);
                }

                uint8_t* attn_q8 = dec_q8 ? g.d_act_q8 : nullptr;
                nc_wide_read_rmsnorm(g.d_streams, bw.attn_conn.d_read_logit,
                                     bw.attn_norm, g.d_normed,
                                     chunk, H, R, cfg_.norm_eps, g.stream, pb, attn_q8);
                impl_->prof3(NcTag::AttnNorm);
                if (spec.mixer == MixerKind::GDP) {
                    impl_->run_gdp_mixer(g, bw.gdp, impl_->gdp_states[(size_t)spec.gdp_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, chunk, attn_q8);
                } else {
                    impl_->run_dsa_mixer(g, bw.dsa, impl_->dsa_caches[(size_t)spec.dsa_idx],
                                         cfg_, g.d_normed, g.d_mixer_out, cur_pos_, chunk, attn_q8);
                }

                nc_wide_write(g.d_streams, g.d_mixer_out, nullptr,
                              bw.attn_conn.d_write_logit, bw.attn_conn.d_ret_logit,
                              cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                impl_->prof3(NcTag::AttnWrite);
                impl_->prof2(NcTag::Mixer);

                if (spec.ffn == FfnKind::DENSE) {
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w1.qtype)) ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    impl_->prof3(NcTag::DenseNorm);
                    impl_->linear(g, g.d_ffn_in, bw.dense.w1, g.d_dense_inter, chunk, ffn_q8);
                    impl_->prof3(NcTag::DenseW1, nc_prof_weight_bytes(bw.dense.w1));
                    uint8_t* dinter_q8 = (dec_q8 && nc_qtype_is_kquant(bw.dense.w2.qtype)) ? g.d_act_q8 : nullptr;
                    nc_clamped_relu2_inplace(g.d_dense_inter, (int64_t)chunk * cfg_.hidden_dim, cfg_.clamp_scale, g.stream, dinter_q8, cfg_.hidden_dim);
                    impl_->prof3(NcTag::DenseAct);
                    impl_->linear(g, g.d_dense_inter, bw.dense.w2, g.d_ffn_out, chunk, dinter_q8);
                    impl_->prof3(NcTag::DenseW2, nc_prof_weight_bytes(bw.dense.w2));
                    nc_wide_write(g.d_streams, g.d_ffn_out, nullptr,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    impl_->prof3(NcTag::DenseWrite);
                    impl_->prof2(NcTag::DenseFfn);
                } else if (spec.ffn == FfnKind::MOE) {
                    uint8_t* ffn_q8 = (dec_q8 && nc_qtype_is_kquant(bw.moe.shared_w1.qtype)) ? g.d_act_q8 : nullptr;
                    nc_wide_read_rmsnorm(g.d_streams, bw.ffn_conn.d_read_logit,
                                         bw.ffn_norm, g.d_ffn_in,
                                         chunk, H, R, cfg_.norm_eps, g.stream, pb, ffn_q8);
                    impl_->prof3(NcTag::FfnNorm);
                    impl_->queue_moe_shared(g, bw.moe, cfg_, g.d_ffn_in, g.d_shared_out, chunk, ffn_q8);
                    impl_->prof2(NcTag::MoeShared);
                    impl_->sync_and_dispatch_moe(g, bw.moe, cfg_, chunk,
                                                 opts_.shortcut_overlap, opts_.promote_thresh,
                                                 stats_, moe_plan);
                    impl_->finish_moe_routed(g, bw.moe, cfg_, g.d_routed_out, chunk, stats_, moe_plan);
                    nc_wide_write(g.d_streams, g.d_routed_out, g.d_shared_out,
                                  bw.ffn_conn.d_write_logit, bw.ffn_conn.d_ret_logit,
                                  cfg_.wide_max_forget, chunk, H, R, g.stream, pb);
                    impl_->prof3(NcTag::FfnWrite);
                    impl_->prof2(NcTag::MoeWrite);
                }
                impl_->prof1(NcTag::Block);

                if (!dump_dir.empty()) impl_->dump_block_streams(gi, g.d_streams, (size_t)chunk * R * H, b, dump_dir);
            }
        }

        const bool had_prev = (cur_pos_ > 0);
        cur_pos_ += chunk;
        auto& gl = impl_->gpus[(size_t)(n_gpus - 1)];
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        impl_->prof.set_block(-1);   // the head
        uint8_t* head_q8 = (chunk == 1 && is_last_chunk && nc_qtype_is_kquant(gl.output_w.qtype)) ? gl.d_act_q8 : nullptr;
        const __nv_bfloat16* last_h = nullptr;
        for (const Impl::PromptRange r : subs) {   // chunk by chunk: d_final_h holds one
            const int at = done + r.off;
            nc_wide_read_rmsnorm(gl.d_streams + (size_t)r.off * R * H, gl.d_readout_logit,
                                 gl.d_final_norm_w, gl.d_final_h,
                                 r.n, H, R, cfg_.norm_eps, gl.stream, cfg_.is_gguf, head_q8);
            impl_->prof3(NcTag::FinalNorm);

            // The MTP cache takes the pairs (token i, trunk state of token i - 1); the first token of a sequence has none.  The
            // state before the chunk goes into the row in front of d_final_h.
            if (impl_->mtp.loaded) {
                const int skip = (at > 0 || had_prev) ? 0 : 1;
                if (skip == 0) cudaMemcpyAsync(gl.d_final_h - H, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
                const int n_mtp = std::min(r.n - skip, opts_.max_ctx - impl_->mtp.pos);
                impl_->run_mtp_batch(gl, cfg_, token_ids + at + skip, gl.d_final_h + ((ptrdiff_t)skip - 1) * H, n_mtp, nullptr,
                                     opts_.shortcut_overlap, 0, stats_, false, r.off + skip, cids + at + skip);
            }

            // Always save last trunk hidden state of this chunk (for next chunk MTP boundary + next decode step)
            last_h = gl.d_final_h + (size_t)(r.n - 1) * H;
            cudaMemcpyAsync(gl.d_saved_last_h, last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
        }

        done += chunk;
        for (int ci = 0; ci < chunk; ++ci) {
            active_tokens_.push_back(cids[done - chunk + ci]);
        }

        if (is_last_chunk) {
            if (do_dump) {
                impl_->dump_bf16_as_f32_device(n_gpus - 1, gl.d_final_h, (size_t)subs.back().n * H,
                                               opts_.dump_taps_dir + "/final_norm.bin");
                if (impl_->mtp.loaded) {   // the MTP head's keys: what its catch-up made of the prompt
                    std::vector<char> rows((size_t)impl_->mtp.pos * nc_kv_row_bytes(cfg_.head_dim, impl_->mtp.cache.kv_type));
                    NC_CUDA_CHECK(cudaMemcpy(rows.data(), impl_->mtp.cache.k_cache, rows.size(), cudaMemcpyDeviceToHost));
                    std::ofstream(opts_.dump_taps_dir + "/mtp_keys.bin", std::ios::binary).write(rows.data(), (std::streamsize)rows.size());
                }
                impl_->taps_dumped = true;
            }

            if (need_full_logits || out_greedy_id != nullptr) {
                impl_->linear(gl, last_h, gl.output_w, gl.d_logits, 1, head_q8);
                impl_->prof3(NcTag::LmHead, nc_prof_weight_bytes(gl.output_w));
            }

            if (need_full_logits && out_last_logits) {
                impl_->prof2(NcTag::Head);
                out_last_logits->resize((size_t)cfg_.vocab_size);
                NC_CUDA_CHECK(cudaMemcpyAsync(out_last_logits->data(), gl.d_logits,
                                              (size_t)cfg_.vocab_size * sizeof(float),
                                              cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
                if (out_greedy_id) {
                    int best = 0;
                    float bv = (*out_last_logits)[0];
                    for (int i = 1; i < cfg_.vocab_size; ++i) {
                        if ((*out_last_logits)[(size_t)i] > bv) { bv = (*out_last_logits)[(size_t)i]; best = i; }
                    }
                    *out_greedy_id = best;
                }
            } else if (out_greedy_id) {
                nc_argmax_f32(gl.d_logits, cfg_.vocab_size, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
                impl_->prof3(NcTag::Argmax);
                impl_->prof2(NcTag::Head);
                NC_CUDA_CHECK(impl_->read_ids_sync(gl, gl.d_argmax_id, 1, out_greedy_id));
            } else {
                impl_->prof2(NcTag::Head);
                // nothing to hand out: the next pass of a prompt is prepared while this one finishes, a verify window's logits follow at once
                if (!(pass || impl_->record_gdp_hist) || impl_->prof.on()) NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
        // recorded after the closing sync on an idle stream: the anchor of the unit's GPU timeline (nc_profile.hpp)
        impl_->prof.mark(NcProfiler::LALL, NcTag::UnitEnd);
        impl_->prof.end_unit(stats_);
    }
    return true;
}

bool NcEngine::wait_idle(std::string& err) {
    for (auto& g : impl_->gpus) {
        NC_CUDA_CHECK(cudaSetDevice(g.dev_id));
        cudaError_t e = cudaStreamSynchronize(g.stream);
        if (e == cudaSuccess && g.copy_stream) e = cudaStreamSynchronize(g.copy_stream);
        if (e != cudaSuccess) { err = std::string("the GPU failed: ") + cudaGetErrorString(e); return false; }
    }
    return true;
}

bool NcEngine::step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, nullptr, nullptr, out_tokens, err);
}

bool NcEngine::step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                               std::vector<int>& out_tokens, std::string& err) {
    return step_mtp_impl(last_token, depth, &sp, &rng, out_tokens, err);
}

// sp == nullptr: greedy verification (accept drafts while they equal the target argmax).
// sp != nullptr: speculative sampling against the target distribution sp (nc_spec_verify_drafts).
bool NcEngine::step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                             std::vector<int>& out_tokens, std::string& err) {
    out_tokens.clear();
    // --profile: the step's row (nc_profile.hpp), closed on every return path
    int prof_depth_req = 0, prof_drafts = 0, prof_accepted = 0, prof_vlen = 0;
    bool prof_lookup = false, prof_tail_synced = false;
    impl_->prof.begin_step(cur_pos_);
    struct StepScope {
        NcProfiler& p;
        const int& depth_req; const int& drafts; const int& accepted; const int& vlen; const bool& lookup; const bool& tail_synced;
        ~StepScope() { p.end_step(depth_req, drafts, accepted, vlen, lookup, tail_synced); }
    } prof_step{impl_->prof, prof_depth_req, prof_drafts, prof_accepted, prof_vlen, prof_lookup, prof_tail_synced};
    depth = std::min(depth, std::min(5, std::max(0, opts_.max_ctx - cur_pos_ - 1))); // history holds up to 1 + 5 = 6 positions
    const bool have_lookup = (impl_->suffix_drafter && opts_.lookup_min_match > 0);
    if (opts_.max_chunk > 1) depth = std::min(depth, opts_.max_chunk - 1);
    int req_depth = depth;
    const bool cost_policy = opts_.mtp_adaptive && impl_->mtp_cost_on && impl_->mtp.loaded && depth > 1;
    // the step's times and outcome feed the policy when the step succeeded (not for suffix-lookup drafts)
    bool cost_done = false;
    std::vector<float> conf;                                    // the probability of every draft made
    auto t_verify = std::chrono::steady_clock::now();           // the end of the drafts
    struct CostScope {
        MtpDraftPolicy& pol; const bool on; const int& drafts; const int& accepted; const bool& lookup; const bool& done;
        const std::vector<float>& conf; const std::chrono::steady_clock::time_point& t_verify;
        const std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
        ~CostScope() {
            if (!on || lookup || !done) return;
            using ms = std::chrono::duration<double, std::milli>;
            pol.observe(conf, drafts, accepted, ms(t_verify - t0).count(), ms(std::chrono::steady_clock::now() - t_verify).count());
        }
    } cost_scope{impl_->mtp_policy, cost_policy, prof_drafts, prof_accepted, prof_lookup, cost_done, conf, t_verify};
    if (cost_policy) {
        impl_->mtp_policy.begin(depth);
    } else if (opts_.mtp_adaptive && impl_->mtp.loaded && depth > 1) {
        req_depth = std::clamp(impl_->mtp_eff_depth, 0, depth);
        if (req_depth == 0) {
            if (++impl_->mtp_cooldown >= 16) {
                impl_->mtp_cooldown = 0;
                req_depth = 1;
            }
        }
    }
    prof_depth_req = req_depth;
    if ((!impl_->mtp.loaded || req_depth <= 0) && !have_lookup) {
        int nxt = 0;
        if (sp) {
            std::vector<float> lg;
            if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
            nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
        } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
            return false;
        }
        out_tokens.push_back(nxt);
        cost_done = true;
        return true;
    }

    const int H = cfg_.dim;
    auto& gl = impl_->gpus.back();
    auto& m = impl_->mtp;
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));

    const int saved_pos = cur_pos_;
    const int saved_mtp_pos = m.pos;

    std::vector<int> draft_ids;
    bool used_lookup = false;
    if (have_lookup) {
        impl_->sync_suffix_and_append(active_tokens_, last_token);
        const int max_l = std::clamp(opts_.lookup_max_t, 1, 5);
        int32_t lbuf[5] = {};
        const int ln = impl_->suffix_drafter->propose(max_l, lbuf);
        const int min_accept_len = (impl_->mtp.loaded && depth >= 2) ? 2 : 1;
        if (ln >= min_accept_len && saved_pos + 1 + ln < opts_.max_ctx) {
            draft_ids.reserve((size_t)ln);
            for (int i = 0; i < ln; ++i) draft_ids.push_back((int)lbuf[i]);
            used_lookup = true;
        }
    }

    if (!used_lookup) {
        // 1. Draft up to `req_depth` tokens sequentially using 1-layer MTP head
        if (impl_->mtp.loaded && req_depth > 0) {
            const int need_mtp_kv = std::min(opts_.max_ctx, std::max(cur_pos_, m.pos) + req_depth + 1);
            if (!impl_->ensure_kv_mapped(need_mtp_kv, cfg_, opts_, stats_, err)) return false;
            draft_ids.reserve((size_t)req_depth);
        }
        int cur_tok = last_token;
        __nv_bfloat16* cur_h = gl.d_saved_last_h;

        for (int d = 0; impl_->mtp.loaded && d < req_depth; ++d) {
            if (m.pos >= opts_.max_ctx) break;
            if (cost_policy && !impl_->mtp_policy.more(conf, req_depth)) break;
            impl_->prof.begin_unit(NcUnitKind::Draft, 1, m.pos, stats_);
            impl_->run_mtp_step(gl, cfg_, cur_tok, cur_h, gl.d_final_h,
                                opts_.shortcut_overlap, opts_.promote_thresh, stats_, d > 0);
            cur_h = gl.d_final_h;
            impl_->prof.set_block(-1);   // the head
            // --mtp-draft-vocab: the draft's head is the first draft_n rows of output.weight (row-major [vocab, H], so a prefix
            // of the same rows: every logit it computes is the full head's logit of that id); the verify pass below keeps them all
            NcLinearWeight draft_head = gl.output_w;
            const int draft_n = (opts_.mtp_draft_vocab > 0) ? std::min(opts_.mtp_draft_vocab, cfg_.vocab_size) : cfg_.vocab_size;
            draft_head.N = draft_n;
            impl_->linear(gl, gl.d_final_h, draft_head, gl.d_logits, 1);
            impl_->prof3(NcTag::LmHead, nc_prof_weight_bytes(draft_head));
            nc_draft_top1_f32(gl.d_logits, draft_n, gl.d_argmax_id, gl.d_argmax_val, gl.stream);
            impl_->prof3(NcTag::Argmax);
            impl_->prof2(NcTag::DraftLogits);
            struct { int32_t id; float p; } top = {0, 0.0f};
            NC_CUDA_CHECK(impl_->read_ids_sync(gl, gl.d_argmax_id, 2, reinterpret_cast<int32_t*>(&top)));
            impl_->prof.mark(NcProfiler::LALL, NcTag::UnitEnd);   // after the sync: the unit's anchor
            impl_->prof.end_unit(stats_);
            draft_ids.push_back(top.id);
            conf.push_back(top.p);
            cur_tok = top.id;
        }
        if (cost_policy) draft_ids.resize((size_t)impl_->mtp_policy.keep(conf));
        t_verify = std::chrono::steady_clock::now();
        if (draft_ids.empty()) {
            // plain decoding; the forward appends the MTP head's own cache entry again if a dropped draft left one
            if (m.loaded) m.pos = saved_mtp_pos;
            int nxt = 0;
            if (sp) {
                std::vector<float> lg;
                if (!forward_tokens(&last_token, 1, true, &lg, nullptr, err)) return false;
                nxt = nc_sample_logits(lg.data(), (int)lg.size(), *sp, *rng);
            } else if (!forward_tokens(&last_token, 1, false, nullptr, &nxt, err)) {
                return false;
            }
            out_tokens.push_back(nxt);
            cost_done = true;
            return true;
        }
    }
    impl_->prof.step_point(0);

    // 2. SINGLE batched trunk verify pass on [last_token, draft_0, ..., draft_{k-1}] recording on-device GDP history!
    if (used_lookup && impl_->mtp.loaded) {
        cudaMemcpyAsync(gl.d_mtp_x, gl.d_saved_last_h, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    }
    bool old_mtp_flag = m.loaded;
    m.loaded = false;
    impl_->record_gdp_hist = true;
    std::vector<int> verify_in;
    verify_in.push_back(last_token);
    for (int d : draft_ids) verify_in.push_back(d);
    const int Vlen = (int)verify_in.size();

    // Pass out_greedy_id=nullptr to skip redundant lm_head read inside forward_tokens!
    impl_->prof.next_kind(NcUnitKind::Verify);
    bool ok = forward_tokens(verify_in.data(), Vlen, false, nullptr, nullptr, err);
    impl_->prof.step_point(1);
    impl_->record_gdp_hist = false;
    m.loaded = old_mtp_flag;
    if (!ok) return false;

    // 3. Exact greedy verification over all Vlen<=4 verify positions in ONE single batched lm_head read!
    NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
    impl_->linear(gl, gl.d_final_h, gl.output_w, gl.d_logits, Vlen);
    int accepted = 0;
    if (!sp) {
        for (int i = 0; i < Vlen; ++i) {
            nc_argmax_f32(gl.d_logits + (size_t)i * cfg_.vocab_size, cfg_.vocab_size,
                          gl.d_argmax_id + i, gl.d_argmax_val + i, gl.stream);
        }
        std::vector<int> target_ids((size_t)Vlen);
        NC_CUDA_CHECK(impl_->read_ids_sync(gl, gl.d_argmax_id, Vlen, target_ids.data()));

        for (int d = 0; d < (int)draft_ids.size(); ++d) {
            if (target_ids[(size_t)d] == draft_ids[(size_t)d]) {
                out_tokens.push_back(draft_ids[(size_t)d]);
                accepted++;
            } else {
                out_tokens.push_back(target_ids[(size_t)d]);
                break;
            }
        }
        if (accepted == (int)draft_ids.size()) {
            out_tokens.push_back(target_ids[(size_t)draft_ids.size()]);
        }
    } else {
        // Speculative sampling instead of greedy verification (nc_sampling.hpp). With a min_p cut the distribution depends
        // only on the tokens above it: every row's candidates are cut on the GPU and read back in one copy (GpuCtx::d_spec),
        // which gives the same distribution as the full row (nc_sampling_dist_from_cands). A row with more than SPEC_CANDS
        // candidates, or sampling without a min_p cut, copies its full logit row instead, one row at a time.
        const int V = cfg_.vocab_size;
        const bool gpu_cands = sp->temp > 0.0f && sp->min_p > 0.0f && sp->min_p < 1.0f && Vlen <= GpuCtx::SPEC_ROWS &&
                               gl.d_spec != nullptr;
        if (gpu_cands) {
            for (int i = 0; i < Vlen; ++i) {
                nc_filter_logits_f32(gl.d_logits + (size_t)i * V, V, sp->temp, sp->min_p,
                                     reinterpret_cast<float*>(gl.d_spec + GpuCtx::SPEC_MAX) + (size_t)i * 64,
                                     reinterpret_cast<int32_t*>(gl.d_spec + GpuCtx::SPEC_CNT) + i,
                                     reinterpret_cast<float*>(gl.d_spec + GpuCtx::SPEC_VAL) + (size_t)i * GpuCtx::SPEC_CANDS,
                                     reinterpret_cast<int32_t*>(gl.d_spec + GpuCtx::SPEC_ID) + (size_t)i * (GpuCtx::SPEC_CANDS + 64),
                                     GpuCtx::SPEC_CANDS, gl.stream);
            }
            if (gl.mapped) {
                NcCopySegs cs;
                cs.add(gl.d_spec, gl.dm(gl.map_spec), GpuCtx::SPEC_BYTES);
                NC_CUDA_CHECK(impl_->finish_mapped(gl, cs));
                // only what is used: reads of mapped memory are slow
                const uint8_t* from = gl.hm(gl.map_spec);
                std::memcpy(gl.h_spec, from, GpuCtx::SPEC_VAL);     // counts and maxima
                for (int i = 0; i < Vlen; ++i) {
                    const int cnt = std::clamp(reinterpret_cast<const int32_t*>(gl.h_spec + GpuCtx::SPEC_CNT)[i], 0, (int)GpuCtx::SPEC_CANDS);
                    const size_t val = GpuCtx::SPEC_VAL + (size_t)i * GpuCtx::SPEC_CANDS * 4, id = GpuCtx::SPEC_ID + (size_t)i * (GpuCtx::SPEC_CANDS + 64) * 4;
                    std::memcpy(gl.h_spec + val, from + val, (size_t)cnt * 4);
                    std::memcpy(gl.h_spec + id, from + id, (size_t)cnt * 4);
                    std::memcpy(gl.h_spec + id + GpuCtx::SPEC_CANDS * 4, from + id + GpuCtx::SPEC_CANDS * 4, 4);   // the argmax id
                }
            } else {
                NC_CUDA_CHECK(cudaMemcpyAsync(gl.h_spec, gl.d_spec, GpuCtx::SPEC_BYTES, cudaMemcpyDeviceToHost, gl.stream));
                NC_CUDA_CHECK(cudaStreamSynchronize(gl.stream));
            }
        }
        std::vector<float>& row = impl_->h_spec_logits;
        std::vector<std::pair<float, int>> cands;
        std::string copy_err;
        auto target_dist = [&](int i, NcSamplingDist& d) -> bool {
            if (gpu_cands) {
                const int cnt = reinterpret_cast<const int32_t*>(gl.h_spec + GpuCtx::SPEC_CNT)[i];
                if (cnt > 0 && cnt <= GpuCtx::SPEC_CANDS) {
                    const float* val = reinterpret_cast<const float*>(gl.h_spec + GpuCtx::SPEC_VAL) + (size_t)i * GpuCtx::SPEC_CANDS;
                    const int32_t* id = reinterpret_cast<const int32_t*>(gl.h_spec + GpuCtx::SPEC_ID) + (size_t)i * (GpuCtx::SPEC_CANDS + 64);
                    const float max_l = reinterpret_cast<const float*>(gl.h_spec + GpuCtx::SPEC_MAX)[(size_t)i * 64];
                    cands.clear();
                    for (int k = 0; k < cnt; ++k) cands.push_back({val[k], (int)id[k]});
                    nc_sampling_dist_from_cands(cands, max_l, (int)id[GpuCtx::SPEC_CANDS], *sp, d);
                    return true;
                }
            }
            row.resize((size_t)V);
            cudaError_t ce = cudaMemcpyAsync(row.data(), gl.d_logits + (size_t)i * V, (size_t)V * sizeof(float),
                                             cudaMemcpyDeviceToHost, gl.stream);
            if (ce == cudaSuccess) ce = cudaStreamSynchronize(gl.stream);
            if (ce != cudaSuccess) { copy_err = cudaGetErrorString(ce); return false; }
            nc_sampling_dist(row.data(), V, *sp, d);
            return true;
        };
        accepted = nc_spec_verify_drafts_dist(draft_ids, target_dist, *rng, out_tokens);
        if (accepted < 0) {
            err = "MTP speculative sampling: logits copy failed: " + copy_err;
            return false;
        }
    }

    impl_->prof.step_point(2);
    prof_drafts = (int)draft_ids.size();
    prof_accepted = accepted;
    prof_vlen = Vlen;
    prof_lookup = used_lookup;
    if (used_lookup) {
        impl_->suffix_drafter->observe((int)draft_ids.size(), accepted);
        stats_.lookup_drafted += (uint64_t)draft_ids.size();
        stats_.lookup_accepted += (uint64_t)accepted;
        stats_.lookup_steps += 1;
    } else {
        stats_.mtp_drafted += (uint64_t)draft_ids.size();
        stats_.mtp_accepted += (uint64_t)accepted;
        stats_.mtp_steps += 1;
        if (opts_.mtp_adaptive && !impl_->mtp_cost_on && depth > 1 && !draft_ids.empty()) {
            const double step_acc = (double)accepted / (double)draft_ids.size();
            impl_->mtp_accept_ema = 0.80 * impl_->mtp_accept_ema + 0.20 * step_acc;
            if (impl_->mtp_accept_ema >= 0.65) {
                impl_->mtp_eff_depth = depth;
            } else if (impl_->mtp_accept_ema >= 0.45) {
                impl_->mtp_eff_depth = std::min(depth, 2);
            } else if (impl_->mtp_accept_ema >= 0.25) {
                impl_->mtp_eff_depth = 1;
            } else {
                impl_->mtp_eff_depth = (stats_.cpu_expert_misses > 0) ? 0 : 1;
            }
        }
    }

    // 4. ZERO-REPLAY on-device GDP state rollback to exact index `accepted`, one launch per GPU
    if (accepted < (int)draft_ids.size()) {
        const size_t q_sz = (size_t)cfg_.gdp_q_dim() * 3;
        const size_t k_sz = (size_t)cfg_.gdp_k_dim() * 3;
        const size_t v_sz = (size_t)cfg_.gdp_v_dim() * 3;
        const size_t s_sz = (size_t)cfg_.gdp_n_v_heads * cfg_.gdp_v_head_dim * cfg_.gdp_qk_head_dim;
        for (int gi = 0; gi < (int)impl_->gpus.size(); ++gi) {
            std::vector<NcCopySeg> segs;
            for (const auto& bw : impl_->blocks) {
                if (bw.spec.mixer != MixerKind::GDP || bw.gpu_slot != gi) continue;
                auto& gs = impl_->gdp_states[(size_t)bw.spec.gdp_idx];
                segs.push_back({gs.q_conv_hist + (size_t)accepted * q_sz, gs.q_conv, (uint32_t)(q_sz * 2)});
                segs.push_back({gs.k_conv_hist + (size_t)accepted * k_sz, gs.k_conv, (uint32_t)(k_sz * 2)});
                segs.push_back({gs.v_conv_hist + (size_t)accepted * v_sz, gs.v_conv, (uint32_t)(v_sz * 2)});
                segs.push_back({gs.ssm_hist + (size_t)accepted * s_sz, gs.ssm, (uint32_t)(s_sz * 4)});
            }
            cudaSetDevice(impl_->gpus[(size_t)gi].dev_id);
            nc_copy_table(segs, impl_->gpus[(size_t)gi].stream);
        }
        cur_pos_ = saved_pos + accepted + 1;
        active_tokens_.resize((size_t)cur_pos_);
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (impl_->mtp.loaded) {
            if (used_lookup) {
                if (m.pos < opts_.max_ctx) {
                    impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                        opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
                if (accepted > 0 && m.pos < opts_.max_ctx) {
                    const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                    impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                         opts_.shortcut_overlap, opts_.promote_thresh, stats_);
                }
            } else {
                m.pos = saved_mtp_pos + accepted + 1;
            }
        }
        cudaMemcpyAsync(gl.d_saved_last_h, gl.d_final_h + (size_t)accepted * H, (size_t)H * 2, cudaMemcpyDeviceToDevice, gl.stream);
    } else if (impl_->mtp.loaded) {
        // All drafts accepted + bonus token! Keep MTP KV cache 100% contiguous.
        NC_CUDA_CHECK(cudaSetDevice(gl.dev_id));
        if (used_lookup) {
            if (m.pos < opts_.max_ctx) {
                impl_->run_mtp_step(gl, cfg_, last_token, gl.d_mtp_x, nullptr,
                                    opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
            if (accepted > 0 && m.pos < opts_.max_ctx) {
                const int catchup = std::min(accepted, opts_.max_ctx - m.pos);
                impl_->run_mtp_batch(gl, cfg_, draft_ids.data(), gl.d_final_h, catchup, nullptr,
                                     opts_.shortcut_overlap, opts_.promote_thresh, stats_);
            }
        } else {
            m.pos = saved_mtp_pos + accepted;
            if (m.pos < opts_.max_ctx && accepted > 0) {
                impl_->run_mtp_step(gl, cfg_, draft_ids.back(), gl.d_final_h + (size_t)(accepted - 1) * H,
                                    nullptr, false, 0, stats_);
            }
        }
    }
    if (impl_->prof.step_level() > 0) {
        // a traced step: the tail's queued copies and MTP step finish inside the step, so its time is the tail's own
        cudaStreamSynchronize(gl.stream);
        prof_tail_synced = true;
    }
    cost_done = true;
    return true;
}

bool NcEngine::has_vision() const {
    return impl_ && impl_->vision.is_open();
}

bool NcEngine::image_rows(const std::vector<uint8_t>& file, uint64_t hash, NcGrid expected,
                          std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err) {
    rows.reset();
    if (!has_vision()) {
        err = "vision is not loaded (pass --vision-dir DIR)";
        return false;
    }
    if (!((expected.rows == 0 && expected.cols == 0) || (expected.rows > 0 && expected.cols > 0))) {
        err = "invalid expected picture grid";
        return false;
    }
    try {
    NcGrid cached_grid;
    if (image_cache_.get(hash, rows, &cached_grid)) {
        if (expected.rows > 0 && expected.cols > 0 &&
            (cached_grid.rows != expected.rows || cached_grid.cols != expected.cols)) {
            err = "picture grid does not match the prompt";
            rows.reset();
            return false;
        }
        err.clear();
        return true;
    }

    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    if (!nc_decode_image(file.data(), file.size(), rgb, w, h, err)) return false;
    const NcGrid grid = nc_image_grid(w, h, impl_->vision.config());
    if (expected.rows > 0 && expected.cols > 0 &&
        (grid.rows != expected.rows || grid.cols != expected.cols)) {
        err = "picture grid does not match the prompt";
        return false;
    }
    std::string chw_err;
    const auto chw = nc_image_to_chw(rgb, w, h, grid, impl_->vision.config(), &chw_err);
    if (chw.empty()) {
        err = chw_err.empty() ? "picture preprocessing failed" : chw_err;
        return false;
    }
    if (!wait_idle(err)) return false;
    // the staging area is idle between forwards; what decode windows left in it is overwritten
    auto& g = impl_->gpus[0];
    NcVisionLease lease;
    if (g.d_stage_pool) lease = {g.d_stage_pool, (size_t)g.stage_slots * g.stage_slot_bytes, g.stream, g.cublas};
    g.clear_stage_cache();
    auto ops = nc_make_gpu_vision_ops(g.dev_id, err, lease);
    if (!ops) return false;
    std::vector<uint16_t> encoded;
    if (!impl_->vision.encode(chw, grid, *ops, encoded, err)) return false;
    if (encoded.size() != static_cast<size_t>(grid.rows) * grid.cols * impl_->vision.config().out_dim) {
        err = "vision encoder returned the wrong row count";
        return false;
    }
    auto shared = std::make_shared<const std::vector<uint16_t>>(std::move(encoded));
    image_cache_.put(hash, shared, grid);
    rows = std::move(shared);
    err.clear();
    return true;
    } catch (const std::bad_alloc&) {
        rows.reset();
        err = "picture cache allocation failed";
        return false;
    }
}

}  // namespace strata::nemochonk
