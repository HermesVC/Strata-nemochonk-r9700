// engine/src/nemochonk/nc_sampling.hpp - Token sampler shared by plain decoding and MTP speculative sampling.
//
// nc_sampling_dist() builds the exact distribution the sampler draws from: min_p pre-filter in log space, sort,
// top_k, softmax at the temperature, top_p prefix. nc_sample_dist() draws one token from it.
//
// Speculative sampling (temperature > 0 with MTP): the MTP head drafts deterministically (its argmax), so the draft
// distribution q is one-hot at the draft d. Standard speculative sampling accepts d with probability
// min(1, p(d) / q(d)) = p(d) and on rejection samples from normalize(max(0, p - q)), which is p with d removed. Then
// P(out = d) = p(d) and, for x != d, P(out = x) = (1 - p(d)) * p(x) / (1 - p(d)) = p(x): every emitted token is
// distributed exactly as plain sampling from p would be, and the chain of drafts stops at the first rejection.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcSamplingParams {
    float temp = 0.0f;     // <= 0: greedy (argmax)
    float top_p = 1.0f;
    float min_p = 0.005f;
    int top_k = 0;         // 0 = off
};

// The tokens the sampler can return, sorted by logit (descending), and their unnormalized weights.
struct NcSamplingDist {
    std::vector<int> ids;
    std::vector<double> w;
    double total = 0.0;    // sum of w
    bool greedy = false;   // deterministic ids[0]: temperature <= 0, or no candidate survived the min_p cut
};

inline int nc_argmax_logits(const float* logits, int V) {
    int best = 0;
    for (int i = 1; i < V; ++i) if (logits[i] > logits[best]) best = i;
    return best;
}

// The sampler's distribution from the tokens that pass the min_p cut (logit >= max + temp * log(min_p), all tokens when
// min_p is not in (0, 1)) - from a full logit row (nc_sampling_dist) or from candidates a GPU filter already cut
// (nc_filter_logits_f32): both give the same distribution. Ties in logit are ordered by token id.
// cands: (logit, id) pairs, any order (sorted here); max_l: the row's maximum logit; argmax_id: the row's argmax.
inline void nc_sampling_dist_from_cands(std::vector<std::pair<float, int>>& cands, float max_l, int argmax_id,
                                        const NcSamplingParams& sp, NcSamplingDist& d) {
    d.ids.clear();
    d.w.clear();
    d.total = 0.0;
    d.greedy = false;
    if (sp.temp <= 0.0f || cands.empty()) {
        d.ids.assign(1, argmax_id);
        d.w.assign(1, 1.0);
        d.total = 1.0;
        d.greedy = true;
        return;
    }
    const float inv_t = 1.0f / sp.temp;
    std::sort(cands.begin(), cands.end(), [](const auto& a, const auto& b) {
        return a.first > b.first || (a.first == b.first && a.second < b.second);
    });
    if (sp.top_k > 0 && (int)cands.size() > sp.top_k) cands.resize((size_t)sp.top_k);

    double sum = 0.0;
    std::vector<double> probs(cands.size());
    for (size_t i = 0; i < cands.size(); ++i) {
        probs[i] = std::exp((double)((cands[i].first - max_l) * inv_t));
        sum += probs[i];
    }
    const double inv_sum = 1.0 / sum;
    for (auto& p : probs) p *= inv_sum;

    size_t keep = probs.size();
    if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
        double cum = 0.0;
        for (size_t i = 0; i < probs.size(); ++i) {
            cum += probs[i];
            if (cum >= (double)sp.top_p) { keep = i + 1; break; }
        }
    }
    d.ids.resize(keep);
    d.w.resize(keep);
    for (size_t i = 0; i < keep; ++i) {
        d.ids[i] = cands[i].second;
        d.w[i] = probs[i];
        d.total += probs[i];
    }
}

// The cut of the min_p pre-filter for a row whose maximum logit is max_l (-1e30: no cut). The GPU filter
// (nc_filter_logits_f32) computes the same float expression.
inline float nc_min_p_cut(float max_l, const NcSamplingParams& sp) {
    return (sp.min_p > 0.0f && sp.min_p < 1.0f) ? max_l + sp.temp * std::log(sp.min_p) : -1e30f;
}

inline void nc_sampling_dist(const float* logits, int V, const NcSamplingParams& sp, NcSamplingDist& d) {
    const int am = nc_argmax_logits(logits, V);
    std::vector<std::pair<float, int>> cands;
    if (sp.temp > 0.0f) {
        const float cut = nc_min_p_cut(logits[am], sp);
        cands.reserve(4096);
        for (int i = 0; i < V; ++i) {
            if (logits[i] >= cut) cands.push_back({logits[i], i});
        }
    }
    nc_sampling_dist_from_cands(cands, logits[am], am, sp, d);
}

inline int nc_sample_dist(const NcSamplingDist& d, std::mt19937_64& rng) {
    if (d.greedy) return d.ids[0];
    std::uniform_real_distribution<double> dist(0.0, d.total);
    const double r = dist(rng);
    double acc = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        acc += d.w[i];
        if (r <= acc) return d.ids[i];
    }
    return d.ids.back();
}

inline int nc_sample_logits(const float* logits, int V, const NcSamplingParams& sp, std::mt19937_64& rng) {
    NcSamplingDist d;
    nc_sampling_dist(logits, V, sp, d);
    return nc_sample_dist(d, rng);
}

// One speculative-sampling decision for a deterministic draft: returns `draft` (accepted = true) or an exact sample
// from d with `draft` removed (accepted = false). A greedy d accepts iff draft is its argmax and does not use rng.
inline int nc_spec_accept_or_resample(const NcSamplingDist& d, int draft, std::mt19937_64& rng, bool& accepted) {
    accepted = false;
    if (d.greedy) {
        accepted = (draft == d.ids[0]);
        return d.ids[0];
    }
    double w_draft = 0.0;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) { w_draft = d.w[i]; break; }
    }
    if (w_draft > 0.0) {
        std::uniform_real_distribution<double> u(0.0, d.total);
        if (u(rng) < w_draft) { accepted = true; return draft; }
    }
    const double rest = d.total - w_draft;
    if (!(rest > 0.0)) { accepted = true; return draft; }   // p(draft) == 1 up to rounding
    std::uniform_real_distribution<double> dist(0.0, rest);
    const double r = dist(rng);
    double acc = 0.0;
    int last = draft;
    for (size_t i = 0; i < d.ids.size(); ++i) {
        if (d.ids[i] == draft) continue;
        acc += d.w[i];
        last = d.ids[i];
        if (r <= acc) return d.ids[i];
    }
    return last;
}

// Verifies a chain of deterministic drafts by speculative sampling. target_dist(i, d) fills d with the target model's
// sampling distribution for the position that follows drafts[0..i), for i = 0..drafts.size(), and returns false on
// failure. Appends the accepted drafts to out_tokens, then the replacement for the first rejected draft or, when every
// draft was accepted, a bonus token sampled from the last position. Returns the number of accepted drafts, -1 on failure.
template <class TargetDistFn>
inline int nc_spec_verify_drafts_dist(const std::vector<int>& drafts, TargetDistFn&& target_dist, std::mt19937_64& rng,
                                      std::vector<int>& out_tokens) {
    NcSamplingDist d;
    int accepted = 0;
    for (size_t i = 0; i < drafts.size(); ++i) {
        if (!target_dist((int)i, d)) return -1;
        bool ok = false;
        out_tokens.push_back(nc_spec_accept_or_resample(d, drafts[i], rng, ok));
        if (!ok) return accepted;
        ++accepted;
    }
    if (!target_dist((int)drafts.size(), d)) return -1;
    out_tokens.push_back(nc_sample_dist(d, rng));
    return accepted;
}

// The same from full logit rows: target_logits(i) returns V floats, or nullptr on failure.
template <class TargetLogitsFn>
inline int nc_spec_verify_drafts(const std::vector<int>& drafts, int V, const NcSamplingParams& sp,
                                 TargetLogitsFn&& target_logits, std::mt19937_64& rng, std::vector<int>& out_tokens) {
    return nc_spec_verify_drafts_dist(drafts, [&](int i, NcSamplingDist& d) {
        const float* lg = target_logits(i);
        if (!lg) return false;
        nc_sampling_dist(lg, V, sp, d);
        return true;
    }, rng, out_tokens);
}

}  // namespace strata::nemochonk
