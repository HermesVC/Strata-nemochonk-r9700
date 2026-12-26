// engine/src/nemochonk/nc_prefix_kv.hpp - Host-only physical KV identity tracker.
#pragma once

#include <algorithm>
#include <vector>

namespace strata::nemochonk {

// Tracks exact cache identities physically resident in trunk DSA KV caches and MTP KV cache.
struct NcPrefixKvTracker {
    std::vector<int> kv_tokens;
    std::vector<int> mtp_kv_tokens;

    void clear() {
        kv_tokens.clear();
        mtp_kv_tokens.clear();
    }

    template <typename CheckpointVec>
    void on_trunk_write(int write_pos, const int* token_ids, int T, CheckpointVec& checkpoints) {
        if (T <= 0 || write_pos < 0) return;
        const size_t w0 = static_cast<size_t>(write_pos);
        const size_t w1 = w0 + static_cast<size_t>(T);
        const size_t old_sz = kv_tokens.size();
        bool diverged = false;
        if (w0 > old_sz) {
            kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int new_tok = token_ids ? token_ids[i - w0] : -1;
            if (new_tok < 0 || kv_tokens[i] != new_tok) {
                diverged = true;
                break;
            }
        }
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.pos <= write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, static_cast<size_t>(c.pos));
                for (size_t i = w0; i < chk_end; ++i) {
                    const int new_tok = token_ids ? token_ids[i - w0] : -1;
                    if (new_tok < 0 || i >= c.tokens.size() || c.tokens[i] != new_tok) return true;
                }
                return false;
            }), checkpoints.end());
        if (diverged || kv_tokens.size() < w1) kv_tokens.resize(w1, -1);
        for (int j = 0; j < T; ++j) kv_tokens[w0 + static_cast<size_t>(j)] = token_ids ? token_ids[j] : -1;
    }

    template <typename CheckpointVec>
    void on_mtp_write(int mtp_write_pos, const int* tok_ids, int T, bool is_speculative_draft,
                      CheckpointVec& checkpoints) {
        if (T <= 0 || mtp_write_pos < 0) return;
        const size_t w0 = static_cast<size_t>(mtp_write_pos);
        const size_t w1 = w0 + static_cast<size_t>(T);
        const size_t old_sz = mtp_kv_tokens.size();
        auto encode_tag = [&](int raw_tok) -> int {
            if (raw_tok < 0) return -1;
            return is_speculative_draft ? -(raw_tok + 2) : raw_tok;
        };
        bool diverged = false;
        if (w0 > old_sz) {
            mtp_kv_tokens.resize(w0, -1);
            diverged = true;
        }
        const size_t overlap_end = std::min(w1, mtp_kv_tokens.size());
        for (size_t i = w0; i < overlap_end; ++i) {
            const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
            if (tag == -1 || mtp_kv_tokens[i] != tag) {
                diverged = true;
                break;
            }
        }
        checkpoints.erase(
            std::remove_if(checkpoints.begin(), checkpoints.end(), [&](const auto& c) {
                if (c.mtp_pos <= mtp_write_pos) return false;
                if (diverged) return true;
                const size_t chk_end = std::min(w1, static_cast<size_t>(c.mtp_pos));
                for (size_t i = w0; i < chk_end; ++i) {
                    const int tag = encode_tag(tok_ids ? tok_ids[i - w0] : -1);
                    if (tag == -1 || i >= c.mtp_tokens.size() || c.mtp_tokens[i] != tag) return true;
                }
                return false;
            }), checkpoints.end());
        if (diverged || mtp_kv_tokens.size() < w1) mtp_kv_tokens.resize(w1, -1);
        for (int j = 0; j < T; ++j) mtp_kv_tokens[w0 + static_cast<size_t>(j)] = encode_tag(tok_ids ? tok_ids[j] : -1);
    }

    template <typename Checkpoint>
    bool checkpoint_valid(const Checkpoint& cp, bool mtp_loaded) const {
        if (cp.pos <= 0 || static_cast<int>(cp.tokens.size()) != cp.pos) return false;
        if (static_cast<int>(kv_tokens.size()) < cp.pos) return false;
        for (int i = 0; i < cp.pos; ++i) {
            if (cp.tokens[static_cast<size_t>(i)] < 0 || kv_tokens[static_cast<size_t>(i)] != cp.tokens[static_cast<size_t>(i)]) return false;
        }
        if (mtp_loaded) {
            if (cp.mtp_pos < 0 || static_cast<int>(cp.mtp_tokens.size()) != cp.mtp_pos) return false;
            if (static_cast<int>(mtp_kv_tokens.size()) < cp.mtp_pos) return false;
            if (!std::equal(cp.mtp_tokens.begin(), cp.mtp_tokens.end(), mtp_kv_tokens.begin())) return false;
        }
        return true;
    }

    template <typename CheckpointVec>
    int find_best_checkpoint_idx(const int* token_ids, int max_match, bool mtp_loaded,
                                 const CheckpointVec& checkpoints) const {
        int best_idx = -1, best_pos = 0;
        for (size_t idx = 0; idx < checkpoints.size(); ++idx) {
            const auto& cp = checkpoints[idx];
            if (cp.pos <= best_pos || cp.pos > max_match || !checkpoint_valid(cp, mtp_loaded)) continue;
            bool match = true;
            for (int i = 0; i < cp.pos; ++i) {
                if (cp.tokens[static_cast<size_t>(i)] != token_ids[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                best_idx = static_cast<int>(idx);
                best_pos = cp.pos;
            }
        }
        return best_idx;
    }
};

}  // namespace strata::nemochonk
