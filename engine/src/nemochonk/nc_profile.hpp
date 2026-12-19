// engine/src/nemochonk/nc_profile.hpp - opt-in decode profiler (--profile N): where the time of a decode step goes.
//
// Sampling. With --profile N every Nth decode unit is traced in detail; every other unit records only its wall time and
// its expert counters, so the cost of the trace itself is read off by comparing traced and untraced units of the same run.
// A unit is one forward of the trunk (a decode token, an MTP verify window) or one MTP draft. Inside an MTP step all units
// share the step's decision, so a traced step is traced whole (drafts, verify forward, verify logits, tail).
// Traced units cycle through the detail levels of --profile-levels (default "123"):
//   level 1 - one GPU event per block,
//   level 2 - one event per phase of a block (router, mixer, shared expert, routed experts, CPU join, tail, ...),
//   level 3 - one event per step inside a phase (each projection, the recurrence, the indexer, the expert kernel, ...).
// Every traced level also records the host side: waits for the router, the expert plan, waits for the CPU experts, the
// CPU pool's own timeline per thread, and the host time spent recording the events.
//
// Clocks. All host times are steady_clock nanoseconds since the profiler started. A mark queues a one-thread kernel on the
// compute stream that writes the GPU's constant-rate clock (nc_prof_stamp): it starts only after the work queued before it
// has finished, so two stamps bracket that work. (cudaEventRecord timestamps on HIP/Windows were measured to come before the
// preceding kernel ends: a norm kernel read 0.4 us and the projection after it the time of both.) A traced unit ends with a
// stream sync; its last stamp is queued after that sync, on an idle stream, and the stream synced again: the stamp ran
// inside that host window, whose midpoint anchors the unit's GPU timeline to the host clock (half its width is written per
// unit as the anchor uncertainty; the raw ticks are written too, for an offline fit of offset and drift).
//
// Output. A summary on stderr at the end; with --profile-out DIR also raw CSV files for offline analysis
// (units, events, spans, moe, pool, pool_threads, steps, tags, meta).
// One GPU only: with more GPUs the profiler stays off.
#pragma once

#include <cuda_runtime.h>

#include "nc_engine.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

enum class NcUnitKind : uint8_t { Decode = 0, Verify, Draft, Prefill, kCount };

// GPU interval tags. The interval between two recorded events belongs to the later event's tag.
enum class NcTag : uint16_t {
    // every level
    Embed = 0, UnitEnd, UnitStart,
    // level 1
    Block,
    // level 2: phases
    MoeRouter, Mixer, DenseFfn, MoeShared, MoeExperts, MoeCpuJoin, MoeTail, MoeWrite, Head, MtpInput, MtpOut, DraftLogits,
    // level 3: steps inside the phases
    ShortcutNorm, RouterGate, RouterTopk, RouterDownProj, RouterD2h,
    AttnNorm,
    GdpInProj, GdpConv, GdpRecurrence, GdpONorm, GdpOutProj,
    DsaInProj, DsaKvAppend, DsaIdxQ, DsaIndexer, DsaMqa, DsaOutProj,
    AttnWrite,
    DenseNorm, DenseW1, DenseAct, DenseW2, DenseWrite,
    FfnNorm, SharedW1, SharedAct, SharedW2,
    ExpertsPlanH2d, ExpertsKernel, ExpertsStaged,
    CpuJoinH2dAdd,
    LatentNorm, UpProj,
    FfnWrite,
    FinalNorm, LmHead, Argmax,
    MtpInputProj, MtpFfnNorm, MtpOutNorm,
    ExpertsStageWait,          // the stream waited for the staged experts' copies (prompt chunks)
    // copy_stream stamps (copies.csv, not in the stream's event sequence)
    CopyStage, CopyPromote,
    kCount
};

struct NcTagInfo {
    const char* name;
    NcTag phase;   // the level-2 phase a level-3 step belongs to (itself for levels 1 and 2)
    int level;     // 0: every level
};

inline const NcTagInfo& nc_prof_tag_info(NcTag t) {
    static const NcTagInfo tab[] = {
        {"embed", NcTag::Embed, 0},
        {"unit_end (closing sync)", NcTag::UnitEnd, 0},
        {"unit_start", NcTag::UnitStart, 0},
        {"block", NcTag::Block, 1},
        {"moe.router", NcTag::MoeRouter, 2},
        {"mixer", NcTag::Mixer, 2},
        {"dense_ffn", NcTag::DenseFfn, 2},
        {"moe.shared", NcTag::MoeShared, 2},
        {"moe.experts", NcTag::MoeExperts, 2},
        {"moe.cpu_join", NcTag::MoeCpuJoin, 2},
        {"moe.tail", NcTag::MoeTail, 2},
        {"moe.write", NcTag::MoeWrite, 2},
        {"head", NcTag::Head, 2},
        {"mtp.input", NcTag::MtpInput, 2},
        {"mtp.out", NcTag::MtpOut, 2},
        {"draft.logits", NcTag::DraftLogits, 2},
        {"moe.router.shortcut_norm", NcTag::MoeRouter, 3},
        {"moe.router.gate", NcTag::MoeRouter, 3},
        {"moe.router.topk", NcTag::MoeRouter, 3},
        {"moe.router.down_proj", NcTag::MoeRouter, 3},
        {"moe.router.d2h", NcTag::MoeRouter, 3},
        {"mixer.attn_norm", NcTag::Mixer, 3},
        {"mixer.gdp.in_proj", NcTag::Mixer, 3},
        {"mixer.gdp.conv", NcTag::Mixer, 3},
        {"mixer.gdp.recurrence", NcTag::Mixer, 3},
        {"mixer.gdp.o_norm", NcTag::Mixer, 3},
        {"mixer.gdp.out_proj", NcTag::Mixer, 3},
        {"mixer.dsa.in_proj", NcTag::Mixer, 3},
        {"mixer.dsa.kv_append", NcTag::Mixer, 3},
        {"mixer.dsa.idx_q", NcTag::Mixer, 3},
        {"mixer.dsa.indexer", NcTag::Mixer, 3},
        {"mixer.dsa.mqa", NcTag::Mixer, 3},
        {"mixer.dsa.out_proj", NcTag::Mixer, 3},
        {"mixer.wide_write", NcTag::Mixer, 3},
        {"dense.norm", NcTag::DenseFfn, 3},
        {"dense.w1", NcTag::DenseFfn, 3},
        {"dense.act", NcTag::DenseFfn, 3},
        {"dense.w2", NcTag::DenseFfn, 3},
        {"dense.wide_write", NcTag::DenseFfn, 3},
        {"moe.shared.ffn_norm", NcTag::MoeShared, 3},
        {"moe.shared.w1", NcTag::MoeShared, 3},
        {"moe.shared.act", NcTag::MoeShared, 3},
        {"moe.shared.w2", NcTag::MoeShared, 3},
        {"moe.experts.plan_h2d", NcTag::MoeExperts, 3},
        {"moe.experts.kernel", NcTag::MoeExperts, 3},
        {"moe.experts.staged", NcTag::MoeExperts, 3},
        {"moe.cpu_join.h2d_add", NcTag::MoeCpuJoin, 3},
        {"moe.tail.latent_norm", NcTag::MoeTail, 3},
        {"moe.tail.up_proj", NcTag::MoeTail, 3},
        {"moe.write.wide_write", NcTag::MoeWrite, 3},
        {"head.final_norm", NcTag::Head, 3},
        {"head.lm_head", NcTag::Head, 3},
        {"head.argmax", NcTag::Head, 3},
        {"mtp.input.proj", NcTag::MtpInput, 3},
        {"mtp.ffn_norm", NcTag::MoeShared, 3},
        {"mtp.out.norm", NcTag::MtpOut, 3},
        {"moe.experts.stage_wait", NcTag::MoeExperts, 3},
        {"copy.stage", NcTag::MoeExperts, 3},
        {"copy.promote", NcTag::MoeTail, 3},
    };
    static_assert(sizeof(tab) / sizeof(tab[0]) == static_cast<size_t>(NcTag::kCount), "a tag without its info row");
    return tab[static_cast<size_t>(t)];
}

// Host-side intervals recorded inside traced units.
enum class NcSpan : uint8_t {
    KvMap = 0,      // ensure_kv_mapped (elastic KV growth)
    RouterWait,     // cudaEventSynchronize(ev_router): the host waits for the router ids
    Plan,           // the expert plan once the ids arrived (incl. its H2D enqueue and the CPU pool start)
    CpuRingWait,    // the CPU output ring slot is still read by the GPU
    H2dGroupsWait,  // the previous grouped-task H2D is still running
    CpuWait,        // waiting for the asynchronous CPU expert job
    CpuSync,        // a synchronous CPU expert job (no overlap)
    Promote,        // queuing the LRU promotion copies
    PromoPoll,      // asking whether a layer's promotion batch has landed (cudaEventQuery in queue_moe_router)
    kCount
};

inline const char* nc_prof_span_name(NcSpan s) {
    static const char* names[] = {"kv_map", "router_wait", "plan", "cpu_ring_wait", "h2d_groups_wait", "cpu_wait",
                                  "cpu_sync", "promote", "promo_poll"};
    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<size_t>(NcSpan::kCount), "a span without its name");
    return names[static_cast<size_t>(s)];
}

inline const char* nc_prof_unit_name(NcUnitKind k) {
    static const char* names[] = {"decode", "verify", "draft", "prefill"};
    static_assert(sizeof(names) / sizeof(names[0]) == static_cast<size_t>(NcUnitKind::kCount), "a unit kind without its name");
    return names[static_cast<size_t>(k)];
}

class NcProfiler {
public:
    static constexpr int kMaxProfiledT = 8;     // decode, verify windows and drafts; prompt chunks record wall time only
    static constexpr int kMaxEvents = 4096;     // a level-3 trunk forward records ~900
    static constexpr int kMaxCopyEvents = 512;  // copy_stream stamps per unit (two per MoE layer at most)
    static constexpr unsigned L1 = 1u, L2 = 2u, L3 = 4u, LALL = 7u;
    static constexpr size_t kMaxRecords = 4u << 20;   // records kept (records(): ~200 MB); later traced units are untraced

    struct Config {
        int every = 0;              // trace every Nth unit (or MTP step); 0 = off
        std::string levels = "123"; // the detail levels traced units cycle through
        std::string out_dir;        // raw CSV output (empty: summary only)
        bool prefill = false;       // also trace prompt chunks (every chunk, cycling the levels)
    };

    ~NcProfiler() { release(); }

    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    // Returns an error text, or "" when the profiler is on. dev: the CUDA/HIP device of `stream` (current device).
    std::string init(const Config& c, cudaStream_t stream, int dev) {
        release();
        levels_.clear();
        for (char ch : c.levels) {
            if (ch >= '1' && ch <= '3') levels_.push_back(ch - '0');
            else if (ch != ',' && ch != ' ') return std::string("--profile-levels: unknown level '") + ch + "' (expected 1, 2 or 3)";
        }
        if (levels_.empty()) return "--profile-levels: no level given (expected digits 1, 2, 3)";
        ns_per_tick_ = nc_prof_clock_ns_per_tick(dev);
        if (ns_per_tick_ <= 0.0) return "--profile: the device reports no constant-rate clock";
        if (cudaMalloc(reinterpret_cast<void**>(&d_stamps_), sizeof(unsigned long long) * (size_t)kMaxEvents) != cudaSuccess) {
            (void)cudaGetLastError();
            d_stamps_ = nullptr;
            return "--profile: no device memory for the clock stamps";
        }
        if (cudaMalloc(reinterpret_cast<void**>(&d_cstamps_), sizeof(unsigned long long) * (size_t)kMaxCopyEvents) != cudaSuccess) {
            (void)cudaGetLastError();
            d_cstamps_ = nullptr;
            return "--profile: no device memory for the copy stream stamps";
        }
        h_stamps_.assign(kMaxEvents, 0ull);
        h_cstamps_.assign(kMaxCopyEvents, 0ull);
        cpend_.assign(kMaxCopyEvents, PendingCopy{});
        trace_prefill_ = c.prefill;
        out_dir_ = c.out_dir;
        stream_ = stream;
        pend_.assign(kMaxEvents, PendingEvent{});
        origin_ = now();
        origin_unix_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                              std::chrono::system_clock::now().time_since_epoch()).count();
        every_ = std::max(1, c.every);
        return "";
    }

    // Frees the stamp buffer and turns the profiler off (engine unload).
    void release() {
        if (d_stamps_) cudaFree(d_stamps_);
        d_stamps_ = nullptr;
        if (d_cstamps_) cudaFree(d_cstamps_);
        d_cstamps_ = nullptr;
        every_ = 0;
        unit_active_ = false;
        in_step_ = false;
    }

    double ns_per_tick() const { return ns_per_tick_; }
    // The stream the expert copies (staging, promotions) run on: mark_copy stamps it.
    void set_copy_stream(cudaStream_t s) { copy_stream_ = s; }

    bool on() const { return every_ > 0; }
    void add_meta(const std::string& k, const std::string& v) { meta_.emplace_back(k, v); }

    // ---- blocks: every record carries the block it was made in (the MTP head has its own index) ----
    int set_block(int b) { const int prev = block_; block_ = b; return prev; }
    int block() const { return block_; }

    // ---- MTP steps ----
    void begin_step(int pos) {
        if (!on()) return;
        has_next_kind_ = false;   // a verify label left by a forward that returned before its unit started
        in_step_ = true;
        step_level_ = pick_level(step_seq_);
        cur_step_ = (int64_t)steps_.size();
        StepRec s;
        s.id = cur_step_;
        s.level = step_level_;
        s.pos = pos;
        s.t0 = now() - origin_;
        steps_.push_back(s);
    }
    // which: 0 = drafts done, 1 = verify forward done, 2 = verify logits done
    void step_point(int which) {
        if (!on() || !in_step_ || steps_.empty()) return;
        const int64_t t = now() - origin_;
        if (which == 0) steps_.back().t_drafts = t;
        else if (which == 1) steps_.back().t_verify = t;
        else steps_.back().t_head = t;
    }
    void end_step(int depth_req, int drafts, int accepted, int vlen, bool lookup, bool tail_synced) {
        if (!on() || !in_step_ || steps_.empty()) return;
        auto& s = steps_.back();
        s.t_end = now() - origin_;
        s.depth_req = depth_req;
        s.drafts = drafts;
        s.accepted = accepted;
        s.vlen = vlen;
        s.lookup = lookup;
        s.tail_synced = tail_synced;
        has_next_kind_ = false;
        in_step_ = false;
        cur_step_ = -1;
    }
    int step_level() const { return (on() && in_step_) ? step_level_ : 0; }

    // ---- units ----
    void next_kind(NcUnitKind k) { next_kind_ = k; has_next_kind_ = true; }

    void begin_unit(NcUnitKind kind, int T, int pos, const NcStats& st) {
        if (!on()) return;
        if (has_next_kind_) { kind = next_kind_; has_next_kind_ = false; }
        if (unit_active_) units_.back().aborted = true;   // the previous unit returned early (an error path)
        unit_active_ = true;
        n_ev_ = 0;
        n_cev_ = 0;
        overflow_ = false;
        mark_cost_ = 0;
        level_ = 0;
        if (kind != NcUnitKind::Prefill && T <= kMaxProfiledT) {
            level_ = in_step_ ? step_level_ : pick_level(unit_seq_);
        } else if (kind == NcUnitKind::Prefill && trace_prefill_) {
            level_ = levels_[(size_t)(prefill_seq_++ % (int64_t)levels_.size())];
        }
        if (level_ > 0 && records() >= kMaxRecords) { level_ = 0; capped_ = true; }
        cur_unit_ = (int64_t)units_.size();
        UnitRec u;
        u.id = cur_unit_;
        u.kind = kind;
        u.step = in_step_ ? cur_step_ : -1;
        u.T = T;
        u.pos = pos;
        u.level = level_;
        u.lookups0 = (int64_t)st.total_expert_lookups;
        u.hits0 = (int64_t)st.vram_expert_hits;
        u.misses0 = (int64_t)st.cpu_expert_misses;
        u.promos0 = (int64_t)st.lru_promotions;
        u.t0 = now() - origin_;
        units_.push_back(u);
        mark(LALL, NcTag::UnitStart);   // the first interval (embedding, MTP input) is measured from here
    }

    void end_unit(const NcStats& st) {
        if (!on() || !unit_active_) return;
        auto& u = units_.back();
        u.t1 = now() - origin_;
        u.lookups = (int64_t)st.total_expert_lookups - u.lookups0;
        u.hits = (int64_t)st.vram_expert_hits - u.hits0;
        u.misses = (int64_t)st.cpu_expert_misses - u.misses0;
        u.promos = (int64_t)st.lru_promotions - u.promos0;
        u.mark_cost_ns = mark_cost_;
        u.n_events = n_ev_;
        u.overflow = overflow_;
        if (level_ > 0 && n_ev_ > 0) resolve(u);
        unit_active_ = false;
        level_ = 0;
    }

    bool tracing() const { return unit_active_ && level_ > 0; }
    // what the traced units hold, in records (a pool job weighs as its thread table, ~38 records); the per-unit and
    // per-MoE-layer rows of untraced units are small and not counted
    size_t records() const { return events_.size() + spans_.size() + copies_.size() + 38 * pool_.size(); }
    int level() const { return unit_active_ ? level_ : 0; }

    // Queues a clock stamp when the unit is traced at one of `levels` (L1 | L2 | L3).
    void mark(unsigned levels, NcTag tag, uint64_t bytes = 0) {
        if (!unit_active_ || level_ == 0 || (levels & (1u << (level_ - 1))) == 0) return;
        if (n_ev_ >= kMaxEvents || (n_ev_ >= kMaxEvents - 1 && tag != NcTag::UnitEnd)) { overflow_ = true; return; }
        const int64_t h0 = now();
        nc_prof_stamp(d_stamps_ + n_ev_, stream_);
        const int64_t h1 = now();
        pend_[(size_t)n_ev_] = PendingEvent{tag, block_, bytes, h0 - origin_, h1 - h0};
        ++n_ev_;
        mark_cost_ += h1 - h0;
    }

    // Queues a clock stamp on the copy stream when the unit is traced at level 3: it runs once the copies queued before
    // it there have landed (copies.csv).
    void mark_copy(NcTag tag, uint64_t bytes) {
        if (!unit_active_ || level_ != 3 || copy_stream_ == nullptr || n_cev_ >= kMaxCopyEvents) return;
        nc_prof_stamp(d_cstamps_ + n_cev_, copy_stream_);
        cpend_[(size_t)n_cev_] = PendingCopy{tag, block_, bytes, now() - origin_};
        ++n_cev_;
    }

    // ---- host spans ----
    void span(NcSpan k, int64_t t0, int64_t t1) {
        if (!tracing()) return;
        spans_.push_back(SpanRec{cur_unit_, block_, k, t0 - origin_, t1 - origin_});
    }

    // ---- per MoE layer counters (every unit while the profiler is on, and MoE runs between units of a step) ----
    void moe_layer(int T, int lookups, int hits, int misses, int cpu_groups, int cpu_toks, int gpu_tasks, int gpu_groups,
                   int staged, int promos) {
        if (!on()) return;
        moe_.push_back(MoeRec{unit_active_ ? cur_unit_ : -1, in_step_ ? cur_step_ : -1, block_, T, lookups, hits, misses,
                              cpu_groups, cpu_toks, gpu_tasks, gpu_groups, staged, promos});
    }

    // ---- CPU pool jobs ----
    CpuPoolTrace* pool_trace() {
        if (!tracing()) return nullptr;
        pool_buf_ = CpuPoolTrace{};
        return &pool_buf_;
    }
    void pool_job(int n_groups, int toks, uint64_t bytes, int64_t t_wait0, int64_t t_wait1) {
        if (!tracing()) return;
        PoolRec p;
        p.unit = cur_unit_;
        p.block = block_;
        p.n_groups = n_groups;
        p.toks = toks;
        p.bytes = bytes;
        p.t_wait0 = t_wait0 ? t_wait0 - origin_ : 0;
        p.t_wait1 = t_wait1 ? t_wait1 - origin_ : 0;
        p.tr = pool_buf_;
        pool_.push_back(p);
    }

    void report(std::FILE* f) const;

private:
    struct PendingEvent {
        NcTag tag = NcTag::Embed;
        int block = -1;
        uint64_t bytes = 0;
        int64_t host = 0;      // host time when the mark was reached (every op before it was submitted)
        int64_t rec_ns = 0;    // host time of queuing the stamp kernel itself
    };
    struct UnitRec {
        int64_t id = 0;
        NcUnitKind kind = NcUnitKind::Decode;
        int64_t step = -1;
        int T = 0, pos = 0, level = 0;
        int64_t t0 = 0, t1 = 0;
        int64_t lookups0 = 0, hits0 = 0, misses0 = 0, promos0 = 0;
        int64_t lookups = 0, hits = 0, misses = 0, promos = 0;
        int n_events = 0;
        int64_t mark_cost_ns = 0, anchor_unc_ns = 0, resolve_ns = 0;
        int64_t anchor_lo = 0, anchor_hi = 0;   // host window in which the last stamp ran
        unsigned long long anchor_ticks = 0;     // that stamp's raw GPU clock
        bool overflow = false, aborted = false;
    };
    struct EventRec {
        int64_t unit;
        int seq;
        NcTag tag;
        int block;
        uint64_t bytes;
        int64_t host, rec_ns, gpu;   // gpu: the stamp's GPU clock on the host clock (the work before it had finished)
        unsigned long long ticks;    // the raw GPU clock
    };
    struct SpanRec { int64_t unit; int block; NcSpan kind; int64_t t0, t1; };
    struct PendingCopy { NcTag tag = NcTag::CopyStage; int block = -1; uint64_t bytes = 0; int64_t host = 0; };
    struct CopyRec { int64_t unit; int seq; NcTag tag; int block; uint64_t bytes; int64_t host, gpu; unsigned long long ticks; };
    struct MoeRec {
        int64_t unit, step;
        int block, T, lookups, hits, misses, cpu_groups, cpu_toks, gpu_tasks, gpu_groups, staged, promos;
    };
    struct PoolRec {
        int64_t unit = 0;
        int block = 0, n_groups = 0, toks = 0;
        uint64_t bytes = 0;
        int64_t t_wait0 = 0, t_wait1 = 0;
        CpuPoolTrace tr;
    };
    struct StepRec {
        int64_t id = 0;
        int level = 0, pos = 0, depth_req = 0, drafts = 0, accepted = 0, vlen = 0;
        bool lookup = false, tail_synced = false;
        int64_t t0 = 0, t_drafts = 0, t_verify = 0, t_head = 0, t_end = 0;
    };

    int pick_level(int64_t& seq) {
        const int64_t s = seq++;
        if ((s % every_) != 0) return 0;
        const int64_t k = s / every_;
        return levels_[(size_t)(k % (int64_t)levels_.size())];
    }

    // Reads the unit's clock stamps, anchors them to the host clock and stores them.
    void resolve(UnitRec& u) {
        const int64_t r0 = now();
        const int last = n_ev_ - 1;
        // The last stamp was queued after the unit's closing sync (an idle stream): it ran between its queuing and this sync.
        const cudaError_t se = cudaStreamSynchronize(stream_);
        const int64_t t_sync = now();
        if (se != cudaSuccess ||
            cudaMemcpy(h_stamps_.data(), d_stamps_, sizeof(unsigned long long) * (size_t)n_ev_, cudaMemcpyDeviceToHost) != cudaSuccess) {
            (void)cudaGetLastError();
            u.overflow = true;
            return;
        }
        const int64_t lo = origin_ + pend_[(size_t)last].host + pend_[(size_t)last].rec_ns;
        const int64_t anchor = (lo + t_sync) / 2;
        u.anchor_unc_ns = (t_sync - lo) / 2;
        u.anchor_ticks = h_stamps_[(size_t)last];
        u.anchor_lo = lo - origin_;
        u.anchor_hi = t_sync - origin_;
        const unsigned long long t_end = h_stamps_[(size_t)last];
        for (int i = 0; i < n_ev_; ++i) {
            const auto& p = pend_[(size_t)i];
            const unsigned long long ti = h_stamps_[(size_t)i];
            const double back_ns = (double)(int64_t)(t_end - ti) * ns_per_tick_;
            events_.push_back(EventRec{u.id, i, p.tag, p.block, p.bytes, p.host, p.rec_ns,
                                       anchor - origin_ - (int64_t)back_ns, ti});
        }
        // copy stamps: the same GPU clock, so the same anchor (a copy that landed after the last stream stamp is later)
        if (n_cev_ > 0 && cudaStreamSynchronize(copy_stream_) == cudaSuccess &&
            cudaMemcpy(h_cstamps_.data(), d_cstamps_, sizeof(unsigned long long) * (size_t)n_cev_, cudaMemcpyDeviceToHost) == cudaSuccess) {
            for (int i = 0; i < n_cev_; ++i) {
                const auto& p = cpend_[(size_t)i];
                const unsigned long long ti = h_cstamps_[(size_t)i];
                const double back_ns = (double)(int64_t)(t_end - ti) * ns_per_tick_;
                copies_.push_back(CopyRec{u.id, i, p.tag, p.block, p.bytes, p.host, anchor - origin_ - (int64_t)back_ns, ti});
            }
        } else if (n_cev_ > 0) {
            (void)cudaGetLastError();
        }
        u.resolve_ns = now() - r0;
    }

    void write_csv() const;

    int every_ = 0;
    std::vector<int> levels_;
    std::string out_dir_;
    cudaStream_t stream_ = nullptr;
    int64_t origin_ = 0;
    int64_t origin_unix_ns_ = 0;   // origin_ on the wall clock: lines the trace up with outside logs (gpumon.py)
    unsigned long long* d_stamps_ = nullptr;     // one GPU clock stamp per mark of the running unit
    unsigned long long* d_cstamps_ = nullptr;    // one per mark_copy of the running unit
    std::vector<unsigned long long> h_cstamps_;
    std::vector<PendingCopy> cpend_;
    int n_cev_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    bool trace_prefill_ = false;
    int64_t prefill_seq_ = 0;
    std::vector<unsigned long long> h_stamps_;
    double ns_per_tick_ = 0.0;
    std::vector<PendingEvent> pend_;
    int n_ev_ = 0;
    bool overflow_ = false;
    int64_t mark_cost_ = 0;

    bool unit_active_ = false;
    int level_ = 0;
    int64_t cur_unit_ = -1;
    int64_t unit_seq_ = 0;
    NcUnitKind next_kind_ = NcUnitKind::Decode;
    bool has_next_kind_ = false;

    bool in_step_ = false;
    bool capped_ = false;   // kMaxRecords reached: no more traced units
    int step_level_ = 0;
    int64_t cur_step_ = -1;
    int64_t step_seq_ = 0;

    int block_ = -1;
    CpuPoolTrace pool_buf_;

    std::vector<std::pair<std::string, std::string>> meta_;
    std::vector<UnitRec> units_;
    std::vector<EventRec> events_;
    std::vector<CopyRec> copies_;
    std::vector<SpanRec> spans_;
    std::vector<MoeRec> moe_;
    std::vector<PoolRec> pool_;
    std::vector<StepRec> steps_;
};

// ---------------------------------------------------------------------------------------------------------------------
// Report

namespace nc_prof_detail {
struct Agg {
    std::vector<double> v;
    void add(double x) { v.push_back(x); }
    size_t n() const { return v.size(); }
    double mean() const {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / (double)v.size();
    }
    double pct(double p) const {
        if (v.empty()) return 0.0;
        std::vector<double> c = v;
        std::sort(c.begin(), c.end());
        const size_t i = std::min(c.size() - 1, (size_t)(p * (double)(c.size() - 1) + 0.5));
        return c[i];
    }
};
}  // namespace nc_prof_detail

inline void NcProfiler::report(std::FILE* f) const {
    using nc_prof_detail::Agg;
    if (!on()) return;
    const double ns_ms = 1.0e-6;
    std::string lv;
    for (int l : levels_) lv += std::to_string(l);
    size_t traced = 0;
    for (const auto& u : units_) if (u.level > 0) ++traced;
    std::fprintf(f, "\n[nc] Profile: %zu units, %zu traced (every %d, levels %s), %zu MTP steps\n",
                 units_.size(), traced, every_, lv.c_str(), steps_.size());

    // 1. Wall time per unit kind, T and level: the traced levels against the untraced units are the cost of the trace.
    std::fprintf(f, "[nc]   unit wall time (ms)            n     mean   median      p90   misses   events  mark cost\n");
    for (int k = 0; k < (int)NcUnitKind::kCount; ++k) {
        for (int T = 1; T <= kMaxProfiledT; ++T) {
            for (int L = 0; L <= 3; ++L) {
                Agg w, mi, ev, mc;
                for (const auto& u : units_) {
                    if ((int)u.kind != k || u.T != T || u.level != L || u.aborted || u.t1 <= u.t0) continue;
                    w.add((double)(u.t1 - u.t0) * ns_ms);
                    mi.add((double)u.misses);
                    ev.add((double)u.n_events);
                    mc.add((double)u.mark_cost_ns * ns_ms);
                }
                if (w.n() == 0) continue;
                std::fprintf(f, "[nc]     %-7s T=%d %-9s %6zu  %7.3f  %7.3f  %7.3f  %7.2f  %7.0f  %7.3f\n",
                             nc_prof_unit_name((NcUnitKind)k), T, L == 0 ? "untraced" : (L == 1 ? "level 1" : (L == 2 ? "level 2" : "level 3")),
                             w.n(), w.mean(), w.pct(0.5), w.pct(0.9), mi.mean(), ev.mean(), mc.mean());
            }
        }
    }
    {
        Agg w;
        size_t n = 0;
        for (const auto& u : units_) if (u.kind == NcUnitKind::Prefill && u.t1 > u.t0) { w.add((double)(u.t1 - u.t0) * ns_ms); n += (size_t)u.T; }
        if (w.n() > 0) std::fprintf(f, "[nc]     prefill chunks: %zu (%zu tokens), %.1f ms each on average\n", w.n(), n, w.mean());
    }

    // 2. Level-2 phases: GPU time per unit, by unit kind (Decode/Verify/Draft, all T together) and by block family.
    for (int k = 0; k < 3; ++k) {
        std::vector<int64_t> ids;
        for (const auto& u : units_) if ((int)u.kind == k && u.level == 2 && !u.aborted && !u.overflow) ids.push_back(u.id);
        if (ids.empty()) continue;
        const size_t nt = (size_t)NcTag::kCount;
        std::vector<double> sum(nt, 0.0), cnt(nt, 0.0);
        double total = 0.0;
        size_t ui = 0;
        for (size_t i = 0; i < events_.size(); ++i) {
            const auto& e = events_[i];
            if (e.seq == 0 || events_[i - 1].unit != e.unit) continue;
            while (ui < ids.size() && ids[ui] < e.unit) ++ui;
            if (ui >= ids.size() || ids[ui] != e.unit) continue;
            const double ms = (double)(e.gpu - events_[i - 1].gpu) * ns_ms;
            sum[(size_t)e.tag] += ms;
            cnt[(size_t)e.tag] += 1.0;
            total += ms;
        }
        std::fprintf(f, "[nc]   level 2, %s units (%zu): GPU time per unit (ms)\n", nc_prof_unit_name((NcUnitKind)k), ids.size());
        for (size_t t = 0; t < nt; ++t) {
            if (cnt[t] == 0.0) continue;
            std::fprintf(f, "[nc]     %-28s %8.3f  %5.1f %%  (%.1f per unit)\n", nc_prof_tag_info((NcTag)t).name,
                         sum[t] / (double)ids.size(), total > 0 ? 100.0 * sum[t] / total : 0.0, cnt[t] / (double)ids.size());
        }
        std::fprintf(f, "[nc]     %-28s %8.3f\n", "total", total / (double)ids.size());
    }

    // 3. Host spans per traced unit kind.
    for (int k = 0; k < 3; ++k) {
        size_t nu = 0;
        for (const auto& u : units_) if ((int)u.kind == k && u.level > 0 && !u.aborted) ++nu;
        if (nu == 0) continue;
        std::vector<double> sum((size_t)NcSpan::kCount, 0.0), cnt((size_t)NcSpan::kCount, 0.0);
        for (const auto& s : spans_) {
            if ((size_t)s.unit >= units_.size() || (int)units_[(size_t)s.unit].kind != k) continue;
            sum[(size_t)s.kind] += (double)(s.t1 - s.t0) * ns_ms;
            cnt[(size_t)s.kind] += 1.0;
        }
        std::fprintf(f, "[nc]   host waits in traced %s units (%zu), ms per unit:", nc_prof_unit_name((NcUnitKind)k), nu);
        for (size_t s = 0; s < (size_t)NcSpan::kCount; ++s) {
            if (cnt[s] > 0.0) std::fprintf(f, "  %s %.3f (%.1fx)", nc_prof_span_name((NcSpan)s), sum[s] / (double)nu, cnt[s] / (double)nu);
        }
        std::fprintf(f, "\n");
    }

    // 4. CPU pool jobs.
    if (!pool_.empty()) {
        Agg wall, call_to_coord, gbps, wait, groups;
        for (const auto& p : pool_) {
            const auto& t = p.tr;
            if (t.t_call == 0 || t.t_done == 0) continue;
            const double w = (double)(t.t_done - t.t_call) * ns_ms;
            wall.add(w);
            if (t.t_coord) call_to_coord.add((double)(t.t_coord - t.t_call) * 1.0e-3);
            if (t.t_phase_begin[0] && t.t_reduce_end > t.t_phase_begin[0])
                gbps.add((double)p.bytes / (double)(t.t_reduce_end - t.t_phase_begin[0]));
            if (p.t_wait1 > p.t_wait0) wait.add((double)(p.t_wait1 - p.t_wait0) * ns_ms);
            groups.add((double)p.n_groups);
        }
        std::fprintf(f, "[nc]   CPU expert jobs: %zu traced, %.2f groups each, %.3f ms each (call to done), coordinator wake %.1f us,"
                        " %.1f GB/s while computing, host wait %.3f ms\n",
                     wall.n(), groups.mean(), wall.mean(), call_to_coord.mean(), gbps.mean(), wait.mean());
    }

    // 5. MTP steps, untraced and traced apart (traced steps carry the trace's syncs and the tail sync).
    for (int traced = 0; traced < 2; ++traced) {
        Agg drafts, verify, head, tail, total, toks;
        for (const auto& s : steps_) {
            if ((s.level > 0) != (traced != 0)) continue;
            if (s.t_end <= s.t0 || s.t_drafts == 0 || s.t_verify == 0 || s.t_head == 0) continue;
            drafts.add((double)(s.t_drafts - s.t0) * ns_ms);
            verify.add((double)(s.t_verify - s.t_drafts) * ns_ms);
            head.add((double)(s.t_head - s.t_verify) * ns_ms);
            tail.add((double)(s.t_end - s.t_head) * ns_ms);
            total.add((double)(s.t_end - s.t0) * ns_ms);
            toks.add((double)(s.accepted + 1));
        }
        if (total.n() > 0) {
            std::fprintf(f, "[nc]   MTP steps, %s (%zu, wall ms): drafts %.3f, verify %.3f, verify logits %.3f, tail %.3f, total %.3f;"
                            " %.2f tokens per step\n",
                         traced ? "traced" : "untraced", total.n(), drafts.mean(), verify.mean(), head.mean(), tail.mean(),
                         total.mean(), toks.mean());
        }
    }
    if (capped_) std::fprintf(f, "[nc]   (the trace stopped at %zu records; later units were not traced)\n", kMaxRecords);
    if (!out_dir_.empty()) {
        write_csv();
        std::fprintf(f, "[nc]   raw trace: %s\n", out_dir_.c_str());
    }
}

inline void NcProfiler::write_csv() const {
    std::error_code ec;
    std::filesystem::create_directories(out_dir_, ec);
    auto open = [&](const char* name) -> std::FILE* {
        const std::string p = (std::filesystem::path(out_dir_) / name).string();
        std::FILE* f = std::fopen(p.c_str(), "wb");
        if (!f) std::fprintf(stderr, "[nc] --profile-out: cannot write %s\n", p.c_str());
        return f;
    };
    if (std::FILE* f = open("meta.csv")) {
        std::fprintf(f, "key,value\n");
        std::string lv;
        for (int l : levels_) lv += std::to_string(l);
        std::fprintf(f, "every,%d\nlevels,%s\nclock,kernel stamps\nns_per_tick,%.6f\norigin_unix_ns,%lld\n", every_, lv.c_str(),
                     ns_per_tick_, (long long)origin_unix_ns_);
        for (const auto& kv : meta_) std::fprintf(f, "%s,%s\n", kv.first.c_str(), kv.second.c_str());
        std::fclose(f);
    }
    if (std::FILE* f = open("tags.csv")) {
        std::fprintf(f, "tag,name,phase,level\n");
        for (int t = 0; t < (int)NcTag::kCount; ++t) {
            const auto& i = nc_prof_tag_info((NcTag)t);
            std::fprintf(f, "%d,%s,%s,%d\n", t, i.name, nc_prof_tag_info(i.phase).name, i.level);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("units.csv")) {
        std::fprintf(f, "unit,kind,step,T,pos,level,t0,t1,lookups,hits,misses,promos,n_events,mark_cost_ns,anchor_unc_ns,resolve_ns,"
                        "overflow,aborted,anchor_lo,anchor_hi,anchor_ticks\n");
        for (const auto& u : units_) {
            std::fprintf(f, "%lld,%s,%lld,%d,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%d,%lld,%lld,%lld,%d,%d,%lld,%lld,%llu\n",
                         (long long)u.id, nc_prof_unit_name(u.kind), (long long)u.step, u.T, u.pos, u.level,
                         (long long)u.t0, (long long)u.t1, (long long)u.lookups, (long long)u.hits, (long long)u.misses,
                         (long long)u.promos, u.n_events, (long long)u.mark_cost_ns, (long long)u.anchor_unc_ns,
                         (long long)u.resolve_ns, u.overflow ? 1 : 0, u.aborted ? 1 : 0, (long long)u.anchor_lo,
                         (long long)u.anchor_hi, u.anchor_ticks);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("events.csv")) {
        std::fprintf(f, "unit,seq,tag,block,bytes,host,rec_ns,gpu,ticks\n");
        for (const auto& e : events_) {
            std::fprintf(f, "%lld,%d,%d,%d,%llu,%lld,%lld,%lld,%llu\n", (long long)e.unit, e.seq, (int)e.tag, e.block,
                         (unsigned long long)e.bytes, (long long)e.host, (long long)e.rec_ns, (long long)e.gpu, e.ticks);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("copies.csv")) {
        std::fprintf(f, "unit,seq,tag,block,bytes,host,gpu,ticks\n");
        for (const auto& c : copies_) {
            std::fprintf(f, "%lld,%d,%d,%d,%llu,%lld,%lld,%llu\n", (long long)c.unit, c.seq, (int)c.tag, c.block,
                         (unsigned long long)c.bytes, (long long)c.host, (long long)c.gpu, c.ticks);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("spans.csv")) {
        std::fprintf(f, "unit,block,kind,t0,t1\n");
        for (const auto& s : spans_) {
            std::fprintf(f, "%lld,%d,%s,%lld,%lld\n", (long long)s.unit, s.block, nc_prof_span_name(s.kind),
                         (long long)s.t0, (long long)s.t1);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("moe.csv")) {
        std::fprintf(f, "unit,step,block,T,lookups,hits,misses,cpu_groups,cpu_toks,gpu_tasks,gpu_groups,staged,promos\n");
        for (const auto& m : moe_) {
            std::fprintf(f, "%lld,%lld,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d\n", (long long)m.unit, (long long)m.step, m.block, m.T,
                         m.lookups, m.hits, m.misses, m.cpu_groups, m.cpu_toks, m.gpu_tasks, m.gpu_groups, m.staged, m.promos);
        }
        std::fclose(f);
    }
    auto rel = [&](int64_t t) -> long long { return t ? (long long)(t - origin_) : 0LL; };
    if (std::FILE* f = open("pool.csv")) {
        std::fprintf(f, "job,unit,block,n_groups,toks,bytes,n_threads,coord_wake,t_call,t_coord,"
                        "t_ph0_begin,t_ph0_end,t_ph2_begin,t_ph2_end,t_ph1_begin,t_ph1_end,t_reduce_end,t_done,t_wait0,t_wait1\n");
        for (size_t j = 0; j < pool_.size(); ++j) {
            const auto& p = pool_[j];
            const auto& t = p.tr;
            std::fprintf(f, "%zu,%lld,%d,%d,%d,%llu,%d,%d,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld,%lld\n",
                         j, (long long)p.unit, p.block, p.n_groups, p.toks, (unsigned long long)p.bytes, t.n_threads,
                         t.coord_wake, rel(t.t_call), rel(t.t_coord), rel(t.t_phase_begin[0]), rel(t.t_phase_end[0]),
                         rel(t.t_phase_begin[2]), rel(t.t_phase_end[2]), rel(t.t_phase_begin[1]), rel(t.t_phase_end[1]),
                         rel(t.t_reduce_end), rel(t.t_done), (long long)p.t_wait0, (long long)p.t_wait1);
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("pool_threads.csv")) {
        std::fprintf(f, "job,phase,thread,wake,items,t_begin,t_end\n");
        for (size_t j = 0; j < pool_.size(); ++j) {
            const auto& t = pool_[j].tr;
            const int nth = std::min(t.n_threads, CpuPoolTrace::kMaxThreads);
            for (int ph = 0; ph < CpuPoolTrace::kPhases; ++ph) {
                for (int th = 0; th < nth; ++th) {
                    if (t.thr_begin[ph][th] == 0) continue;
                    std::fprintf(f, "%zu,%d,%d,%d,%d,%lld,%lld\n", j, ph, th, t.thr_wake[ph][th], t.thr_items[ph][th],
                                 rel(t.thr_begin[ph][th]), rel(t.thr_end[ph][th]));
                }
            }
        }
        std::fclose(f);
    }
    if (std::FILE* f = open("steps.csv")) {
        std::fprintf(f, "step,level,pos,depth_req,drafts,accepted,vlen,lookup,tail_synced,t0,t_drafts,t_verify,t_head,t_end\n");
        for (const auto& s : steps_) {
            std::fprintf(f, "%lld,%d,%d,%d,%d,%d,%d,%d,%d,%lld,%lld,%lld,%lld,%lld\n", (long long)s.id, s.level, s.pos,
                         s.depth_req, s.drafts, s.accepted, s.vlen, s.lookup ? 1 : 0, s.tail_synced ? 1 : 0,
                         (long long)s.t0, (long long)s.t_drafts, (long long)s.t_verify, (long long)s.t_head, (long long)s.t_end);
        }
        std::fclose(f);
    }
}

}  // namespace strata::nemochonk
