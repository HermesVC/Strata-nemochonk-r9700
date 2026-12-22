// nc_draft_policy.hpp - how many tokens the MTP head drafts per step (host arithmetic only; nc_unit_test: test_draft_policy).
#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>

namespace strata::nemochonk {

// --mtp-policy cost: how many tokens to draft, decided draft by draft from what the head itself says about each (its softmax
// probability, nc_draft_top1_f32).  Drafts are only proposals, so any rule gives the same answers; this one maximizes tokens per
// millisecond.  With rate = the tokens per ms of late, a step that verifies m drafts is worth
//     stop(m) = 1 + p1 + p1 p2 + .. (m terms) - rate * verify_ms(m),
// p_k = how often drafts of that probability were accepted.  After each draft: go on if one more draft is worth more in expectation
// than the best stop now; at the end the window takes the best m (weak last drafts are dropped).
// In practice the T=1 and verify-window kernels round rows differently and the sampling RNG draws per step, so with this policy (which
// follows wall time) two runs can differ at a near-tie - output comparisons pin --mtp-policy threshold or --mtp-adaptive 0.  The
// state is kept across requests: step times belong to the machine, acceptance re-converges in a few dozen steps.
struct MtpDraftPolicy {
    static constexpr int D = 6, B = 8;               // up to 5 drafts; probability bins
    double acc[B] = {0.1, 0.3, 0.47, 0.62, 0.76, 0.87, 0.94, 0.98};   // accepted share per bin, starting at the bins' centres
    double seen[B] = {1, 1, 1, 1, 1, 1, 1, 1};                        // recent drafts per bin
    double draft_ms = 0.0;
    int    n_draft = 0, n_steps = 0;
    // time of the verify window and the rest of a step against m: a line through the recent steps, so that a window size seldom used
    // keeps up with the others.  Sums of w, m, m^2, t, m t; the start is a guess of 18 + 3 m ms with the weight of two steps.
    double sw = 2.0, sm = 3.0, smm = 5.0, st = 45.0, smt = 69.0;
    double slope = 3.0;                                               // kept while the recent steps all had one window size
    double tokens = 0.0, ms = 0.0;                                    // recent output and time
    int64_t steps = 0;
    int    forced = -1;                                               // this step's depth when it only serves the measurements

    static int bin(float p) {
        static constexpr float edge[B - 1] = {0.2f, 0.4f, 0.55f, 0.7f, 0.82f, 0.92f, 0.97f};
        int b = 0;
        while (b < B - 1 && p >= edge[b]) ++b;
        return b;
    }
    double rate() const { return ms > 0.0 ? tokens / ms : 0.0; }
    double verify_ms(int m) const { return std::max(0.25 * st / sw, st / sw + slope * (m - sm / sw)); }   // never near zero, however steep the line
    double chain(const std::vector<float>& conf, int m) const { double p = 1.0; for (int k = 0; k < m; ++k) p *= acc[bin(conf[(size_t)k])]; return p; }
    double stop(const std::vector<float>& conf, int m) const {
        double e = 1.0, p = 1.0;
        for (int k = 0; k < m; ++k) { p *= acc[bin(conf[(size_t)k])]; e += p; }
        return e - rate() * verify_ms(m);
    }
    int best(const std::vector<float>& conf) const {
        int m = 0;
        for (int k = 1; k <= (int)conf.size(); ++k) if (stop(conf, k) > stop(conf, m)) m = k;
        return m;
    }
    void begin(int max_d) {
        max_d = std::min(max_d, D - 1);
        // every depth once, twice over; later, where drafting does not pay nothing would show that it does again: one draft every 16 steps
        forced = n_steps < 2 * (max_d + 1) ? n_steps % (max_d + 1) : (++steps % 16 == 0 ? -2 : -1);
    }
    bool more(const std::vector<float>& conf, int max_d) const {
        const int i = (int)conf.size();
        if (i >= std::min(max_d, D - 1)) return false;
        if (forced >= 0) return i < forced;
        if (forced == -2 && i == 0) return true;
        const double now = stop(conf, best(conf)), p = chain(conf, i), here = stop(conf, i) + rate() * (verify_ms(i) - verify_ms(i + 1));
        double all = 0.0, next = 0.0;
        for (int b = 0; b < B; ++b) { all += seen[b]; next += seen[b] * std::max(now, here + p * acc[b]); }
        return next / all - rate() * draft_ms > now;
    }
    int keep(const std::vector<float>& conf) const { return forced >= 0 ? (int)conf.size() : forced == -2 ? std::min((int)conf.size(), std::max(1, best(conf))) : best(conf); }
    static void average(double& x, int& n, double v) {                // the first two plainly, later ones slowly; an outlier counts at most double
        if (n >= 2) v = std::min(v, 2.0 * x);
        x = n == 0 ? v : n == 1 ? 0.5 * (x + v) : 0.9 * x + 0.1 * v;
        ++n;
    }
    // conf: every draft made; the first `kept` were verified, `accepted` of them taken
    void observe(const std::vector<float>& conf, int kept, int accepted, double drafts_ms, double rest_ms) {
        if (kept < 0 || kept >= D) return;
        if (!conf.empty()) {
            average(draft_ms, n_draft, drafts_ms / (double)conf.size());
            drafts_ms = std::min(drafts_ms, 2.0 * draft_ms * (double)conf.size());
        }
        if (n_steps++ >= 4) rest_ms = std::min(rest_ms, 2.0 * std::max(verify_ms(kept), st / sw));      // one slow step (a KV growth) counts at most double
        for (double* x : {&sw, &sm, &smm, &st, &smt}) *x *= 0.97;
        sw += 1.0; sm += kept; smm += (double)kept * kept; st += rest_ms; smt += kept * rest_ms;
        const double var = sw * smm - sm * sm;
        if (var > 0.02 * sw * sw) slope = std::max(0.0, (sw * smt - sm * st) / var);
        for (int k = 0; k < kept && k <= accepted; ++k) {             // the drafts after the first rejected one were not tested
            const int b = bin(conf[(size_t)k]);
            acc[b] += 0.05 * ((k < accepted ? 1.0 : 0.0) - acc[b]);
        }
        for (float p : conf) { for (double& x : seen) x *= 0.99; seen[bin(p)] += 1.0; }
        tokens = 0.98 * tokens + 1.0 + accepted;
        ms = 0.98 * ms + drafts_ms + rest_ms;
    }
};

}  // namespace strata::nemochonk
