// engine/src/nemochonk/nc_engine.hpp - Native Strata multi-GPU + hybrid CPU/GPU engine for Mistral 5 NemoChonk-Nano-95B-A7B.
#pragma once

#include <cstdio>

#include "nc_config.hpp"
#include "nc_prefix_kv.hpp"
#include "nc_prompt_images.hpp"
#include "nc_vision_encoder.hpp"
#include "nc_cpu_mxfp4.hpp"
#include "nc_kernels.cuh"
#include "nc_safetensors.hpp"
#include "nc_sampling.hpp"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace strata::nemochonk {

struct NcEngineOpts {
    std::string model_dir;
    std::vector<int> gpu_ids = {0};     // e.g. {0} for 1x3090, {0, 1} for 2x3090
    int peer_device = -1;               // >=0: asymmetric Peer Experts GPU (all dense/KV on gpu_ids[0], cold MoE tier on peer_device)
    int peer_direct_signal = -1;        // -1 = read STRATA_PEER_DIRECT_SIGNAL env (default 0), 0 = off, 1 = hardware mapped-flag handoff
    int split_block = -1;               // -1 = auto balanced split across gpu_ids
    int max_ctx = 8192;                 // max KV context length
    int max_chunk = 0;                  // max prefill chunk size (0 = auto: 256..4096 based on VRAM headroom)
    double vram_reserve_gib = 0.375;    // safety VRAM headroom per GPU (384 MiB)
    double vram_experts_cap_gib = -1.0; // <0 = use all remaining VRAM after dense+KV+scratch
    int cpu_threads = 0;                // 0 = auto
    int promote_thresh = 3;             // dynamic LRU promote threshold during decode (0 = off/static)
    bool host_experts_exclusive = true; // --host-experts exclusive|full: host RAM holds only the experts not in VRAM (an
                                        // evicted expert is copied back from its VRAM slot) instead of a copy of every expert
    std::string expert_profile = "auto"; // --expert-profile PATH|auto|off: hot-expert preloading profile
    bool shortcut_overlap = true;       // overlap CPU cold experts with GPU mixer + shared + hot experts
#if defined(STRATA_USE_HIP)
    bool prefill_experts_gpu = true;    // --prefill-experts gpu|cpu: prompt chunks copy the experts the VRAM cache lacks to a
#else                                   //   staging area and run them on the GPU, instead of on the CPU (default on HIP)
    bool prefill_experts_gpu = false;
#endif
    bool dense_fp8 = true;              // --dense-fp8 0|1: dense weights that are exactly e4m3 x 2^k per block of 32 (the
                                        // qscale'd checkpoint) stored as FP8_B32 - same values, ~half the bytes
    int prompt_super = 3;               // --prompt-super N: chunks of a long prompt that go through a layer together (RDNA4 prompt passes:
                                        // each staged expert is copied once for all of them; ~180 MB of VRAM per chunk more at 4096)
    int prefill_stage_slots = -1;       // --prefill-stage-slots N|auto: experts the staging area holds (one MoE layer at a
                                        // time); -1 auto = every expert a layer can miss (all but the fewest it keeps cached)
    bool load_mtp = false;              // load mtp_layers.0 + mtp_linear for speculative drafting
    std::string mtp_dir;                // optional Safetensors dir supplying MTP head for GGUF models
    int mtp_depth = 3;                  // 1..5 draft steps when load_mtp=true
    bool mtp_adaptive = true;           // --mtp-adaptive 0|1: adapt the draft depth (--mtp-policy says how)
    int mtp_policy = -1;                // --mtp-policy cost|threshold: adaptive depth by expected tokens per millisecond
                                        // (measured step times, the head's confidence in each draft) or by acceptance-EMA thresholds;
                                        // -1 = cost on RDNA4 (gfx12, where it was measured), threshold elsewhere
    bool mtp_sample = true;             // also draft for temperature > 0 (exact speculative sampling, step_mtp_sample)
    int mtp_draft_vocab = 0;            // --mtp-draft-vocab N: an MTP draft picks its token among the first N ids only (a
                                        // prefix view of output.weight's rows: the draft's LM head reads N rows instead of
                                        // the whole vocabulary). The verify pass keeps every id, so the output is exactly
                                        // what it is without drafts; only acceptance can drop. 0 = the whole vocabulary.
    int lookup_min_match = 0;           // --lookup N: suffix-lookup min match (0 = off, 3 = recommended)
    int lookup_max_t = 5;               // --lookup-max-t N: max suffix-lookup draft tokens (1..5)
    bool elastic = false;               // --elastic: CUDA VMM dynamic KV <-> experts borrowing
    int kv_init_tokens = 4096;          // --kv-init: initial mapped KV tokens when elastic=true
    NcKvType kv_type = NcKvType::BF16;  // --kv: DSA K/V cache format (bf16 | q8_0 | q4_0)
    std::string vision_dir;             // --vision-dir DIR: official Safetensors vision weights
    std::string dump_taps_dir;          // optional directory to dump FP32 layer taps for parity checks
    bool quiet = false;
    int profile_every = 0;              // --profile N: decode profiler (nc_profile.hpp), trace every Nth unit / MTP step; 0 = off
    std::string profile_levels = "123"; // --profile-levels: detail levels the traced units cycle through (1 blocks, 2 phases, 3 steps)
    std::string profile_out;            // --profile-out DIR: raw CSV trace (empty: summary only)
    bool profile_prefill = false;       // --profile-prefill: also trace prompt chunks (every chunk; copy stream stamps at level 3)
    int window_stage_keep = 2;          // --window-stage N: a decode window's layer keeps N missing experts on the CPU and
                                        // copies the rest over PCIe to the GPU (-1: all on the CPU; needs the staging area)
    int host_transfers = -1;            // --host-transfers: small per-layer transfers of decode-sized forwards by cudaMemcpyAsync
                                        // (0, copy) or through mapped host memory (1, mapped); -1 = mapped on HIP, copy on CUDA
};

struct NcStats {
    uint64_t total_expert_lookups = 0;
    uint64_t vram_expert_hits = 0;
    uint64_t peer_expert_hits = 0;
    uint64_t cpu_expert_misses = 0;
    uint64_t stage_cache_hits = 0;       // token-expert pairs of decode windows served by an expert still in the staging area (no copy)
    uint64_t staged_expert_lookups = 0;  // token-expert pairs copied to the GPU over PCIe since the last reset_stats (the
                                         // --serve DONE line: decode windows; reset_stats after the prompt drops its staging)
    uint64_t lru_promotions = 0;
    uint64_t promo_waits = 0;           // exclusive host experts: plans that waited for an evicted expert's copy back
    uint64_t mtp_drafted = 0;
    uint64_t mtp_accepted = 0;
    uint64_t mtp_steps = 0;
    uint64_t lookup_drafted = 0;
    uint64_t lookup_accepted = 0;
    uint64_t lookup_steps = 0;
    uint64_t elastic_borrows = 0;
    uint64_t elastic_returns = 0;

    void reset() {
        total_expert_lookups = vram_expert_hits = peer_expert_hits = cpu_expert_misses = stage_cache_hits = staged_expert_lookups = lru_promotions = promo_waits = 0;
        mtp_drafted = mtp_accepted = mtp_steps = 0;
        lookup_drafted = lookup_accepted = lookup_steps = 0;
        elastic_borrows = elastic_returns = 0;
    }
};

struct NcPlacementSummary {
    int num_gpus = 1;
    std::vector<int> gpu_ids;
    std::vector<int> block_start;      // per GPU
    std::vector<int> block_end;        // per GPU (exclusive)
    std::vector<double> dense_gib;     // per GPU
    std::vector<double> kv_state_gib;  // per GPU
    std::vector<double> expert_vram_gib;
    std::vector<int> vram_slots_per_moe;
    double expert_ram_gib = 0.0;
    int total_vram_experts = 0;
    int total_moe_experts = 0;
    int peer_device = -1;
    double peer_expert_vram_gib = 0.0;
    int peer_slots_per_moe = 0;
    int total_peer_experts = 0;
    bool peer_direct_signal = false;
    bool mtp_loaded = false;
    bool eprof_loaded = false;
};


class NcEngine {
public:
    NcEngine();
    ~NcEngine();

    NcEngine(const NcEngine&) = delete;
    NcEngine& operator=(const NcEngine&) = delete;

    bool load(const NcEngineOpts& opts, std::string& err);
    void unload();

    // Reset sequence state (KV caches, indexer K caches, GDP conv+ssm states, pos=0)
    void reset_state();

    // Snapshot current KV+GDP state at cur_pos() into the prefix checkpoint ring (up to 4).
    bool save_prefix_checkpoint();

    // Reuse the longest matching KV+GDP prefix for `token_ids[0..prompt_len)` (always leaving >= 1
    // token to evaluate for logits). Restores GDP state from a checkpoint if needed, or resets to 0.
    // Returns the number of reused prefix tokens P in [0, max(0, prompt_len - 1)].
    int reuse_prefix(const int* token_ids, int prompt_len, std::string& err);
    int reuse_prefix(const int* token_ids, const int* cache_ids, int prompt_len, std::string& err);

    // Process a batch of tokens (prefill chunk or single decode token).
    // Returns host pointer to FP32 logits for the LAST token in the batch (size vocab_size) if need_logits=true,
    // or runs fast GPU argmax and returns greedy token ID in out_greedy_id.
    bool forward_tokens(const int* token_ids, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);
    // cache_ids are used only for KV/prefix identity.  image_rows[t] is a BF16 row replacing position t,
    // or null to use token_ids[t]'s ordinary embedding.
    bool forward_tokens(const int* token_ids, const int* cache_ids, const uint16_t* const* image_rows, int T,
                        bool need_full_logits,
                        std::vector<float>* out_last_logits,
                        int* out_greedy_id,
                        std::string& err);

    // GPU-side sampling path (eliminates 1 MiB/token D2H logits copy when temp > 0).
    bool forward_and_sample(const int* token_ids, int T,
                            float temp, float top_p, float min_p, int top_k,
                            uint64_t rng_seed, int* out_id, std::string& err);

    bool has_vision() const;
    bool image_rows(const std::vector<uint8_t>& file, uint64_t hash, NcGrid expected,
                    std::shared_ptr<const std::vector<uint16_t>>& rows, std::string& err);

    // Optional MTP draft + target verification step (when load_mtp=true).
    // Given the last accepted token id and the trunk's final normalized hidden state (saved internally),
    // drafts up to `depth` tokens, verifies them in one trunk batch, rolls back state for rejected tokens,
    // and appends all accepted tokens (plus bonus token) to `out_tokens`.
    bool step_mtp_greedy(int last_token, int depth, std::vector<int>& out_tokens, std::string& err);

    // Same draft + verify step for temperature > 0: each draft is accepted with its probability under the target
    // distribution `sp` and the first rejected one is resampled (nc_sampling.hpp), so out_tokens is distributed exactly
    // as plain sampling with the same parameters. Draws from `rng`.
    bool step_mtp_sample(int last_token, int depth, const NcSamplingParams& sp, std::mt19937_64& rng,
                         std::vector<int>& out_tokens, std::string& err);

    const NcConfig& config() const { return cfg_; }
    const NcPlacementSummary& placement() const { return placement_; }
    const NcStats& stats() const { return stats_; }
    void reset_stats() { stats_.reset(); }
    void print_profile(std::FILE* f) const;   // the --profile report (nothing when the profiler is off)
    // The final normed hidden state (dim floats) of row `row` of the last forward, for parity checks (--decode-taps).
    bool read_final_hidden(int row, std::vector<float>& out, std::string& err);
    // Tokens forward_tokens takes in one prompt pass; feeding a long prompt in smaller pieces copies the experts more often.
    int prompt_pass_tokens() const;
    // Waits for everything queued: a prompt pass without output returns while the GPU still works on it.
    bool wait_idle(std::string& err);
    int cur_pos() const { return cur_pos_; }
    int max_ctx() const { return opts_.max_ctx; }

private:
    bool step_mtp_impl(int last_token, int depth, const NcSamplingParams* sp, std::mt19937_64* rng,
                       std::vector<int>& out_tokens, std::string& err);
    bool forward_input_impl(const int* token_ids, const int* cache_ids,
                            const uint16_t* const* image_rows, int T,
                            bool need_full_logits,
                            std::vector<float>* out_last_logits,
                            int* out_greedy_id,
                            std::string& err);

    struct Impl;
    std::unique_ptr<Impl> impl_;
    NcConfig cfg_;
    NcEngineOpts opts_;
    NcPlacementSummary placement_;
    NcStats stats_;
    int cur_pos_ = 0;
    std::vector<int> active_tokens_;
    NcImageCache image_cache_;
};


// Assign top VRAM + Peer VRAM expert slots from a priority-ordered expert list `ordered`.
// When `interleave_peer` is true (expert-profile hot-sorted order on 2-GPU Peer-Direct),
// alternate 1:1 between GPU 0 and Peer GPU 1 while both have free slots, then fill remaining
// slots on whichever GPU has more capacity. This balances parallel MoE prefill compute ~50/50
// across both GPUs while keeping hottest experts at low slot indices (coldest at tail for
// --elastic VMM shrinking).
inline void nc_assign_vram_peer_slots(const std::vector<int>& ordered,
                                      int vram_slots,
                                      int peer_vram_slots,
                                      bool interleave_peer,
                                      std::vector<int>& expert_to_slot,
                                      std::vector<int>& slot_to_expert,
                                      std::vector<uint64_t>& slot_last_use,
                                      std::vector<int>& peer_expert_to_slot,
                                      std::vector<int>& peer_slot_to_expert,
                                      std::vector<bool>& in_vram,
                                      std::vector<bool>& in_peer) {
    if (interleave_peer && vram_slots > 0 && peer_vram_slots > 0) {
        int gs = 0, ps = 0;
        const int tot = vram_slots + peer_vram_slots;
        for (int idx = 0; idx < tot; ++idx) {
            const int e = ordered[(size_t)idx];
            const bool to_gpu0 = (ps >= peer_vram_slots) || (gs < vram_slots && (idx & 1) == 0);
            if (to_gpu0) {
                in_vram[(size_t)e] = true;
                expert_to_slot[(size_t)e] = gs;
                slot_to_expert[(size_t)gs] = e;
                slot_last_use[(size_t)gs] = 1;
                gs++;
            } else {
                in_peer[(size_t)e] = true;
                peer_expert_to_slot[(size_t)e] = ps;
                peer_slot_to_expert[(size_t)ps] = e;
                ps++;
            }
        }
    } else {
        for (int s = 0; s < vram_slots; ++s) {
            const int e = ordered[(size_t)s];
            in_vram[(size_t)e] = true;
            expert_to_slot[(size_t)e] = s;
            slot_to_expert[(size_t)s] = e;
            slot_last_use[(size_t)s] = 1;
        }
        for (int s = 0; s < peer_vram_slots; ++s) {
            const int e = ordered[(size_t)(vram_slots + s)];
            in_peer[(size_t)e] = true;
            peer_expert_to_slot[(size_t)e] = s;
            peer_slot_to_expert[(size_t)s] = e;
        }
    }
}

}  // namespace strata::nemochonk
