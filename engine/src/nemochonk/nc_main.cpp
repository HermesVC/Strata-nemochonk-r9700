// engine/src/nemochonk/nc_main.cpp - `strata-nemochonk` native Strata CLI, benchmark runner, and --serve protocol.
#include "nc_config.hpp"
#include "nc_engine.hpp"
#include "nc_vision_gpu.hpp"
#include "nc_tekken.hpp"
#include "nc_http_server.hpp"
#include "nc_sampling.hpp"
#include "nc_serve_proto.hpp"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifndef NEMOCHONK_VERSION
#define NEMOCHONK_VERSION "0.1.83"
#endif

using namespace strata::nemochonk;

namespace {

bool parse_i32_safe(const std::string& s, int& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    long long v = std::strtoll(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
    out = (int)v;
    return true;
}

bool parse_u64_safe(const std::string& s, uint64_t& out) {
    if (s.empty() || s[0] == '-') return false;
    errno = 0;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &end, 10);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE) return false;
    out = (uint64_t)v;
    return true;
}

bool parse_f32_safe(const std::string& s, float& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    float v = std::strtof(s.c_str(), &end);
    if (end == s.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v)) return false;
    out = v;
    return true;
}

std::vector<int> parse_csv_ints(const std::string& s) {
    std::vector<int> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        int v = 0;
        if (!item.empty() && parse_i32_safe(item, v)) out.push_back(v);
    }
    return out;
}

bool parse_csv_ints_strict(const std::string& s, std::vector<int>& out) {
    out.clear();
    if (s.empty()) return false;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        int v = 0;
        if (!parse_i32_safe(item, v)) return false;
        out.push_back(v);
    }
    return !out.empty();
}

// Shared with MTP speculative sampling (nc_sampling.hpp), so both draw from exactly the same distribution.
std::string nc_decode_image_path(const std::string& text) {
    std::string out = text;
    auto replace_all = [&](const std::string& from, const std::string& to) {
        size_t at = 0;
        while ((at = out.find(from, at)) != std::string::npos) {
            out.replace(at, from.size(), to);
            at += to.size();
        }
    };
    replace_all("%20", " ");
    replace_all("%25", "%");
    return out;
}

struct NcServePictureInput {
    std::vector<NcPromptImage> images;
    std::vector<std::vector<uint8_t>> files;
    std::vector<int> cache_ids;
    std::vector<const uint16_t*> row_ptrs;
    std::vector<std::shared_ptr<const std::vector<uint16_t>>> rows;
    bool stopped = false;
};

bool nc_serve_read_picture(const std::string& path, std::vector<uint8_t>& data, std::string& err) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot read " + path;
        return false;
    }
    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    if (f.bad()) {
        err = "cannot read " + path;
        return false;
    }
    return true;
}

bool nc_serve_picture_metadata(const std::vector<int>& ids, const std::vector<std::string>& paths,
                               NcServePictureInput& input, std::string& err) {
    input = NcServePictureInput{};
    if (!nc_find_prompt_images(ids, input.images, err)) return false;
    if (paths.size() != input.images.size()) {
        const size_t number = std::min(paths.size(), input.images.size()) + 1;
        err = "picture " + std::to_string(number) + ": image= keys and prompt picture blocks differ";
        return false;
    }
    input.files.resize(input.images.size());
    for (size_t i = 0; i < input.images.size(); ++i) {
        if (!nc_serve_read_picture(paths[i], input.files[i], err)) {
            err = "picture " + std::to_string(i + 1) + ": " + err;
            return false;
        }
        input.images[i].hash = nc_image_hash(input.files[i].data(), input.files[i].size());
    }
    input.cache_ids = nc_cache_ids(ids, input.images);
    err.clear();
    return true;
}

bool nc_serve_picture_rows(NcEngine& eng, const std::vector<int>& ids, NcServePictureInput& input, int reused,
                           const std::function<bool()>& is_stopped, std::string& err) {
    input.row_ptrs.assign(ids.size(), nullptr);
    input.rows.clear();
    for (size_t i = 0; i < input.images.size(); ++i) {
        const auto& image = input.images[i];
        bool needed = false;
        for (size_t pos = static_cast<size_t>(image.first); pos < ids.size() && ids[pos] != TekkenTokenizer::ID_IMG_END; ++pos) {
            if (ids[pos] == TekkenTokenizer::ID_IMG && static_cast<int>(pos) >= reused) {
                needed = true;
                break;
            }
        }
        if (!needed) continue;
        if (is_stopped()) {
            input.stopped = true;
            return true;
        }
        std::shared_ptr<const std::vector<uint16_t>> rows;
        if (!eng.image_rows(input.files[i], image.hash, image.grid, rows, err)) {
            err = "picture " + std::to_string(i + 1) + ": " + err;
            return false;
        }
        input.rows.push_back(rows);
        size_t token = 0;
        for (size_t pos = static_cast<size_t>(image.first); pos < ids.size() && ids[pos] != TekkenTokenizer::ID_IMG_END; ++pos) {
            if (ids[pos] != TekkenTokenizer::ID_IMG) continue;
            if (static_cast<int>(pos) >= reused) {
                input.row_ptrs[pos] = rows->data() + token * eng.config().dim;
            }
            ++token;
        }
    }
    err.clear();
    return true;
}

int run_encode_image(const NcEngineOpts& opts, const std::string& image_path, const std::string& output_path,
                     std::string& err) {
    if (opts.vision_dir.empty()) {
        err = "--encode-image requires --vision-dir DIR";
        return 2;
    }
    std::vector<uint8_t> file;
    if (!nc_serve_read_picture(image_path, file, err)) return 1;
    NcVisionConfig vision_cfg;
    if (!nc_read_vision_config(opts.vision_dir, vision_cfg, err)) return 1;
    NcVisionEncoder encoder;
    if (!encoder.open(opts.vision_dir, err)) return 1;
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    if (!nc_decode_image(file.data(), file.size(), rgb, w, h, err)) return 1;
    const NcGrid grid = nc_image_grid(w, h, vision_cfg);
    std::string chw_err;
    const auto chw = nc_image_to_chw(rgb, w, h, grid, vision_cfg, &chw_err);
    if (chw.empty()) {
        err = chw_err.empty() ? "picture preprocessing failed" : chw_err;
        return 1;
    }
    const auto start = std::chrono::steady_clock::now();
    auto ops = nc_make_gpu_vision_ops(opts.gpu_ids.empty() ? 0 : opts.gpu_ids[0], err);
    if (!ops) return 1;
    std::vector<uint16_t> rows;
    if (!encoder.encode(chw, grid, *ops, rows, err)) return 1;
    std::ofstream out(output_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        err = "cannot write " + output_path;
        return 1;
    }
    out.write(reinterpret_cast<const char*>(rows.data()), static_cast<std::streamsize>(rows.size() * sizeof(uint16_t)));
    if (!out) {
        err = "cannot write " + output_path;
        return 1;
    }
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::printf("GRID %d %d %d\nSECONDS %.3f\n", grid.rows, grid.cols, vision_cfg.out_dim, seconds);
    return 0;
}

int sample_logits(const std::vector<float>& logits, float temp, float top_p, float min_p, int top_k, std::mt19937_64& rng) {
    return nc_sample_logits(logits.data(), (int)logits.size(), NcSamplingParams{temp, top_p, min_p, top_k}, rng);
}

void print_usage() {
    std::fprintf(stderr,
        "strata-nemochonk %s - Native Strata engine for Mistral 5 NemoChonk (Nano-95B & Flash-422B)\n\n"
        "Usage:\n"
        "  strata-nemochonk --info --model DIR\n"
        "  strata-nemochonk --model DIR (--chat TEXT | --prompt TEXT | --ids 1,2,3) [--gen N] [options]\n"
        "  strata-nemochonk --model DIR --bench [--pp 512,2048,4096] [--tg 128] [--repeats 1] [options]\n"
        "  strata-nemochonk --model DIR --serve [options]\n"
        "  strata-nemochonk --model DIR --port 8080 [--host 127.0.0.1] [options]\n\n"
        "Options:\n"
        "  --model PATH           HF safetensors directory OR GGUF file/directory (auto-detected, native Strata)\n"
        "  --chat TEXT            User message formatted with Mistral v15 chat + reasoning template\n"
        "  --system TEXT          Optional system prompt for --chat\n"
        "  --reasoning EFFORT     low | high | max | none (default: low)\n"
        "  --prompt TEXT          Raw text prompt (BOS + BPE, no chat tags)\n"
        "  --ids CSV              Comma-separated token IDs\n"
        "  --ids-file PATH        Token IDs as little-endian int32 (binary)\n"
        "  --ids-out PATH         Write the generated token IDs as CSV\n"
        "  --microbench-copies    No model: print what small copies, memsets and event records cost on the GPU timeline\n"
        "  --microbench-cpu-experts  No model: the CPU expert pool's GB/s on this model's expert shape vs plain reads\n"
        "                         (put --cpu-threads before it)\n"
        "  --decode-taps PATH     Parity of the decode path: feed the prompt one token at a time and write each position's\n"
        "                         final normed hidden state (float32, tokens x dim) to PATH (compare_kl.py vs a reference)\n"
        "  --stress N             Correctness stress: run the prompt N times on one load (state reset in between), each\n"
        "                         time prefill + --gen greedy tokens, and compare the last-position logits and the tokens\n"
        "                         with the first run (exit 3 when a run differs beyond rounding)\n"
        "  --prefill-experts gpu|cpu  Prompt chunks: copy the experts the VRAM cache lacks and run them on the GPU (gpu,\n"
        "                         default on HIP) or run them on the CPU (cpu, default on CUDA)\n"
        "  --dense-fp8 0|1        Dense weights that are exactly E4M3 x 2^k per block of 32 (the checkpoint's qscale'd\n"
        "                         weights) kept as FP8 bytes + exponents: same values, ~half the VRAM and reads (default 1)\n"
        "  --prefill-stage-slots N|auto  VRAM staging slots for those experts, one MoE layer at a time (default auto: every\n"
        "                         expert a layer can miss, at most half the expert VRAM, so MXFP4 prompt experts stay off the CPU)\n"
        "  --window-stage N       Decode windows: a layer keeps N missing experts on the CPU and copies the rest over PCIe\n"
        "                         to the GPU (default 2; -1 = all on the CPU; needs --prefill-experts gpu)\n"
        "  --host-transfers copy|mapped  Small per-layer transfers of decode, verify windows and drafts by cudaMemcpyAsync\n"
        "                         (copy) or through mapped host memory and a polled word (mapped; default on HIP, where a\n"
        "                         small memcpy costs ~100 us of the GPU timeline; one GPU only)\n"
        "  --profile N            Decode profiler: trace every Nth decode unit (a decode forward, or a whole MTP step);\n"
        "                         the others record their wall time, so the trace's own cost shows (0 = off, default)\n"
        "  --profile-levels L     Detail levels the traced units cycle through: 1 = per block, 2 = per phase,\n"
        "                         3 = per kernel group (default 123)\n"
        "  --profile-out DIR      Also write the raw trace as CSV files into DIR\n"
        "  --profile-prefill      Also trace prompt chunks (every chunk; copy-stream stamps in level-3 chunks)\n"
        "  --gen N                Max tokens to generate (default: 128)\n"
        "  --gpus N               Number of GPUs (1 or 2, default: 1)\n"
        "  --gpu-ids CSV          Explicit CUDA device IDs (e.g. 0 or 0,1)\n"
        "  --peer-device ID       Asymmetric Peer Experts GPU (requires --gpus 1)\n"
        "  --peer-direct 0|1      Direct hardware PCIe flag signaling for --peer-device (or STRATA_PEER_DIRECT_SIGNAL=1)\n"
        "  --split B              Block split index for 2-GPU pipeline (default: auto=21)\n"
        "  --ctx N                Max KV context length (default: 8192)\n"
        "  --chunk N              Prefill chunk size (default: 0 = auto 256..4096)\n"
        "  --prompt-super N       Chunks of a long prompt that go through a layer together, 1..16 (default 3): an expert the\n"
        "                         VRAM cache lacks is copied once for all of them (RDNA4; ~180 MB of VRAM per chunk more at 4096)\n"
        "  --vram-experts-gb F    Cap VRAM expert cache per GPU in GiB (-1 = auto fill)\n"
        "  --vram-reserve-gb F    VRAM headroom per GPU in GiB (default: 0.375)\n"
        "  --elastic 0|1          Enable CUDA VMM elastic KV <-> experts VRAM borrowing (default: 0)\n"
        "  --kv-init N            Initial mapped KV tokens when --elastic 1 (default: 4096)\n"
        "  --kv bf16|q8_0|q4_0    DSA K/V cache quantization format (default: bf16)\n"
        "  --promote N            Dynamic LRU expert promotion threshold in decode (default: 3, 0 = off)\n"
        "  --host-experts exclusive|full  Host RAM keeps only the experts not in VRAM, an evicted one is copied back from\n"
        "                         its VRAM slot (exclusive, default: saves the RAM of the experts in VRAM) or keeps a copy of\n"
        "                         every expert (full)\n"
        "  --expert-profile P     Hot-expert preload profile: auto | off | PATH (default: auto)\n"
        "  --overlap 0|1          Shortcut MoE CPU/GPU overlap (default: 1)\n"
        "  --cpu-threads N        AVX2 CPU cold-expert threads (default: auto)\n"
        "  --temp F               Sampling temperature (default: 0.0 greedy; recommended: 1.0)\n"
        "  --top-p F              Top-p nucleus sampling (default: 1.0)\n"
        "  --min-p F              Min-p threshold (default: 0.005)\n"
        "  --top-k N              Top-k cutoff (default: 0 = off)\n"
        "  --seed N               RNG seed (default: 42)\n"
        "  --mtp 0|1              Enable MTP speculative head (default: 0)\n"
        "  --mtp-dir PATH         External Safetensors dir or GGUF file supplying MTP head\n"
        "  --mtp-gguf PATH        Alias for --mtp-dir when supplying an MTP GGUF file\n"
        "  --mtp-depth K          MTP draft depth 1..5 (default: 3)\n"
        "  --mtp-adaptive 0|1     Adapt the MTP draft depth per step (default: 1; how: --mtp-policy)\n"
        "  --mtp-policy cost|threshold  Adaptive depth: the most expected tokens per ms from measured step times and\n"
        "                         the MTP head's own probability of each draft (cost; default on RDNA4) or acceptance-EMA thresholds\n"
        "                         (threshold; default elsewhere). The depth follows timing, so two runs can round\n"
        "                         differently at a near-tie: pin threshold or --mtp-adaptive 0 for output comparisons\n"
        "  --mtp-sample 0|1       Use MTP drafts for --temp > 0 too, via exact speculative sampling (default: 1)\n"
        "  --mtp-draft-vocab N    MTP drafts choose among the first N token ids only (their LM head reads N rows of\n"
        "                         output.weight; the verify pass keeps the whole vocabulary, so the output does not\n"
        "                         change, only acceptance can drop). 0 = whole vocabulary (default), else 1024..vocab\n"
        "  --vision-dir DIR       Official Safetensors directory with the vision encoder weights\n"
        "  --image PATH           Image file to attach to --chat (requires --vision-dir)\n"
        "  --encode-image PATH    Encode one picture without loading the language model\n"
        "  --encode-out FILE      Raw BF16 output for --encode-image\n"
        "  --lookup N             N-gram / suffix lookup min match (0 = off, 3 = recommended)\n"
        "  --lookup-max-t N       Max suffix lookup draft tokens 1..5 (default: 5)\n"
        "  --dump-taps DIR        Dump FP32 layer taps & top-32 logits for parity verification\n"
        "  --bench                Run official pp/tg benchmark sweep\n"
        "  --pp CSV               Prefill lengths for --bench (default: 512,2048)\n"
        "  --tg N                 Decode tokens for --bench (default: 128)\n"
        "  --repeats N            Benchmark repeats (default: 1)\n"
        "  --serve                Run Strata engine line protocol (stdin/stdout)\n"
        "  --port N               Run OpenAI-compatible HTTP+SSE server on port N (Strata Web UI & bench)\n"
        "  --host ADDR            Bind address for --port server (default: 127.0.0.1)\n"
        "  --served-model-name S  Model ID advertised by /v1/models (default: basename of --model)\n"
        "  --version              Print version\n",
        NEMOCHONK_VERSION);
}

// --microbench-cpu-experts (no model): the CPU expert pool's throughput on experts of this model's shape (latent 768,
// hidden 4096, MXFP4) streamed from RAM (96 experts, 320 MB, so nothing stays in cache), against the plain read bandwidth
// of the same number of threads. Shapes are fixed here because no model is loaded.
int run_microbench_cpu_experts(int threads) {
    const int L = 768, I = 4096, n_exp = 96;
    const size_t w1p = (size_t)I * L / 2, w1s = (size_t)I * L / 32, w2p = (size_t)L * I / 2, w2s = (size_t)L * I / 32;
    const size_t eb = w1p + w1s + w2p + w2s;
    std::vector<uint8_t> arena((size_t)n_exp * eb);
    std::mt19937 rng(3);
    for (auto& b : arena) b = (uint8_t)rng();
    for (int e = 0; e < n_exp; ++e) {   // scales near 2^0 and never 0 (a 0 exponent skips the block)
        uint8_t* base = arena.data() + (size_t)e * eb;
        for (size_t i = 0; i < w1s; ++i) base[w1p + i] = (uint8_t)(120 + rng() % 14);
        for (size_t i = 0; i < w2s; ++i) base[w1p + w1s + w2p + i] = (uint8_t)(120 + rng() % 14);
    }
    std::vector<float> x(8 * L), out(8 * L);
    for (auto& v : x) v = (float)((int)(rng() % 2001) - 1000) / 1000.0f;
    if (threads <= 0) threads = nc_auto_cpu_threads();
    std::fprintf(stderr, "[mbc] CPU experts (MXFP4 %dx%d, %.2f MB each, %d in RAM), ISA %s\n", L, I, (double)eb / 1e6, n_exp,
                 active_mxfp4_cpu_isa());
    // plain read bandwidth with t threads
    for (int t : {1, threads}) {
        std::vector<std::thread> th;
        std::vector<uint64_t> sums((size_t)t, 0);
        const size_t n64 = arena.size() / 8, per = n64 / (size_t)t;
        const auto t0 = std::chrono::steady_clock::now();
        for (int r = 0; r < 3; ++r) {
            th.clear();
            for (int k = 0; k < t; ++k) {
                th.emplace_back([&, k]() {
                    const uint64_t* p = reinterpret_cast<const uint64_t*>(arena.data()) + (size_t)k * per;
                    uint64_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (size_t i = 0; i + 3 < per; i += 4) { s0 += p[i]; s1 += p[i + 1]; s2 += p[i + 2]; s3 += p[i + 3]; }
                    sums[(size_t)k] += s0 ^ s1 ^ s2 ^ s3;
                });
            }
            for (auto& h : th) h.join();
        }
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[mbc] plain read, %d thread(s): %.1f GB/s (checksum %llu)\n", t, 3.0 * (double)arena.size() / s / 1e9,
                     (unsigned long long)(sums[0] & 0xFF));
    }
    for (int t : {1, 2, 4, threads}) {
        CpuMxfp4Pool pool(t);
        for (int tokens : {1, 4}) {
            for (int per_job : {1, 4}) {
                std::vector<CpuExpertGroup> gs((size_t)per_job);
                const int jobs = 240 / per_job;
                const auto t0 = std::chrono::steady_clock::now();
                for (int j = 0; j < jobs; ++j) {
                    for (int k = 0; k < per_job; ++k) {
                        const int e = (j * per_job + k) % n_exp;
                        uint8_t* base = arena.data() + (size_t)e * eb;
                        CpuExpertGroup& g = gs[(size_t)k];
                        g = CpuExpertGroup{};
                        g.w1_packed = base;
                        g.w1_scale = base + w1p;
                        g.w2_packed = base + w1p + w1s;
                        g.w2_scale = base + w1p + w1s + w2p;
                        g.count = tokens;
                        for (int m = 0; m < tokens; ++m) { g.token_idx[m] = m; g.weight[m] = 0.1f; }
                    }
                    std::fill(out.begin(), out.end(), 0.0f);
                    pool.run_groups(gs.data(), per_job, x.data(), out.data(), tokens, L, I, 16.0f);
                }
                const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "[mbc] pool %d thread(s), %d token(s) per expert, %d expert(s) per job: %.1f us per expert, %.1f GB/s\n",
                             t, tokens, per_job, s / 240.0 * 1e6, 240.0 * (double)eb / s / 1e9);
            }
        }
    }
    return 0;
}

int run_info(const std::string& model_dir) {
    NcConfig cfg;
    std::string err;
    size_t n_shards = 0, n_tensors = 0;
    const bool is_gguf = NcGgufDir::is_gguf_path(model_dir);
    if (is_gguf) {
        NcGgufDir gguf;
        if (!gguf.open(model_dir, err) || !parse_nc_config_from_gguf(gguf, cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = gguf.shard_paths().size();
        n_tensors = gguf.tensors().size();
    } else {
        if (!parse_nc_config(model_dir + "/params.json", cfg, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        SafetensorsDir st;
        if (!st.open(model_dir, err)) {
            std::fprintf(stderr, "ERROR: %s\n", err.c_str());
            return 1;
        }
        n_shards = st.shard_paths.size();
        n_tensors = st.tensors.size();
    }
    std::printf("architecture:       MistralLarge5 / NemoChonk\n");
    std::printf("format:             %s (%zu shard(s), %zu tensors)\n",
                is_gguf ? "Native GGUF (native Strata)" : "Safetensors", n_shards, n_tensors);
    std::printf("sublayers:          %d -> %d fused blocks (%d GDP, %d DSA, %d MoE, %d Dense)\n",
                cfg.n_sublayers, cfg.num_blocks(), cfg.num_gdp_layers, cfg.num_dsa_layers,
                cfg.num_moe_layers, cfg.num_dense_layers);
    std::printf("hidden_dim:         %d (dense_ffn=%d, vocab=%d)\n", cfg.dim, cfg.hidden_dim, cfg.vocab_size);
    std::printf("wide_residual:      %d streams (max_forget=%.3f)\n", cfg.num_residuals, cfg.wide_max_forget);
    std::printf("gdp:                heads=%d, qk_dim=%d, v_dim=%d, conv_k=%d, householder=%d\n",
                cfg.gdp_n_v_heads, cfg.gdp_qk_head_dim, cfg.gdp_v_head_dim, cfg.gdp_conv_kernel, cfg.gdp_num_householder);
    std::printf("dsa_mqa:            q_heads=%d, kv_heads=%d, head_dim=%d, NoPE, topk=%d, idx_heads=%d, idx_dim=%d\n",
                cfg.n_heads, cfg.n_kv_heads, cfg.head_dim, cfg.dsa_topk, cfg.dsa_n_heads, cfg.dsa_head_dim);
    std::printf("latent_shortcut_moe: experts=%d, topk=%d, latent=%d, inter=%d, scale=%.2f, clamp=%.1f\n",
                cfg.num_experts, cfg.num_experts_per_tok, cfg.expert_latent_dim, cfg.expert_hidden_dim,
                cfg.routed_scale, cfg.clamp_scale);
    std::printf("mtp:                %s (depth=%d, layers=%d, is_moe=%d, shortcut=%d)\n",
                cfg.has_mtp ? "present" : "none", cfg.mtp_depth, cfg.mtp_n_layers, (int)cfg.mtp_is_moe, (int)cfg.mtp_shortcut_moe);
    return 0;
}

int run_serve(NcEngine& eng, const NcEngineOpts& opts) {
    auto set_expert_stats = [](NcServeDone& d, const NcStats& st) {
        d.offloaded = st.staged_expert_lookups + st.peer_expert_hits;
        d.lookups = st.total_expert_lookups >= d.offloaded ? st.total_expert_lookups - d.offloaded : 0;
        d.hits = st.vram_expert_hits;
    };
    const auto& cfg = eng.config();
    const auto& pl  = eng.placement();
    std::printf("INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=%d blocks=%d vocab=%d chunk=%d vram_experts=%d/%d mtp=%d images=%d\n",
                pl.num_gpus, cfg.num_blocks(), cfg.vocab_size, opts.max_chunk,
                pl.total_vram_experts, pl.total_moe_experts, (int)pl.mtp_loaded, (int)eng.has_vision());
    std::printf("READY %d stop\n", opts.max_ctx);
    std::fflush(stdout);

    struct ServeCmd {
        uint64_t seq = 0;
        std::string line;
    };
    struct ServeStdinQueue {
        std::mutex mu;
        std::condition_variable cv;
        std::deque<ServeCmd> cmds;
        bool eof = false;
        std::atomic<uint64_t> gen_seq{0};
        std::atomic<uint64_t> stop_seq{0};
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> quit_requested{false};
    } sq;

    std::thread stdin_thread([&sq]() {
        std::string ln;
        while (std::getline(std::cin, ln)) {
            while (!ln.empty() && (ln.back() == '\r' || ln.back() == '\n')) ln.pop_back();
            if (ln.empty()) continue;
            if (ln == "STOP") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                continue;
            }
            if (ln == "QUIT" || ln == "EXIT") {
                const uint64_t cur = sq.gen_seq.load(std::memory_order_acquire);
                sq.stop_seq.store(cur, std::memory_order_release);
                sq.stop_requested.store(true, std::memory_order_release);
                sq.quit_requested.store(true, std::memory_order_release);
                {
                    std::lock_guard<std::mutex> lk(sq.mu);
                    sq.cmds.push_back({0, std::move(ln)});
                }
                sq.cv.notify_one();
                break;
            }
            uint64_t seq = 0;
            if (ln.rfind("GEN ", 0) == 0) {
                seq = sq.gen_seq.fetch_add(1, std::memory_order_acq_rel) + 1;
            }
            {
                std::lock_guard<std::mutex> lk(sq.mu);
                sq.cmds.push_back({seq, std::move(ln)});
            }
            sq.cv.notify_one();
        }
        {
            std::lock_guard<std::mutex> lk(sq.mu);
            sq.eof = true;
        }
        sq.cv.notify_all();
    });

    for (;;) {
        ServeCmd cmd;
        {
            std::unique_lock<std::mutex> lk(sq.mu);
            sq.cv.wait(lk, [&]() { return !sq.cmds.empty() || sq.eof; });
            if (sq.cmds.empty()) break;
            cmd = std::move(sq.cmds.front());
            sq.cmds.pop_front();
        }

        const std::string& line = cmd.line;
        if (line.empty()) continue;
        if (line == "QUIT" || line == "EXIT") break;

        const std::string reply = nc_serve_control_reply(line);
        if (!reply.empty()) {
            std::printf("%s\n", reply.c_str());
            std::fflush(stdout);
            continue;
        }

        if (line.rfind("GEN ", 0) == 0) {
            const uint64_t my_seq = cmd.seq;
            sq.stop_requested.store(sq.stop_seq.load(std::memory_order_acquire) >= my_seq,
                                    std::memory_order_release);
            auto is_stopped = [&]() -> bool {
                return sq.quit_requested.load(std::memory_order_acquire) ||
                       sq.stop_seq.load(std::memory_order_acquire) >= my_seq ||
                       sq.stop_requested.load(std::memory_order_acquire);
            };

            std::istringstream iss(line.substr(4));
            std::string max_new_str;
            int max_new = 128;
            if (!(iss >> max_new_str) || !parse_i32_safe(max_new_str, max_new)) {
                std::printf("ERR invalid_max_new\n");
                std::fflush(stdout);
                continue;
            }
            if (max_new < 0) max_new = 0;

            float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
            int top_k = 0;
            uint64_t seed = 42;
            bool prefill_only = false;
            std::string tok_csv;
            std::string tok;
            std::vector<std::string> image_paths;
            while (iss >> tok) {
                const size_t eq = tok.find('=');
                if (eq != std::string::npos) {
                    const std::string k = tok.substr(0, eq);
                    const std::string v = tok.substr(eq + 1);
                    if (k == "temperature" || k == "temp") {
                        float fv = temp;
                        if (parse_f32_safe(v, fv)) temp = fv;
                    } else if (k == "top_p") {
                        float fv = top_p;
                        if (parse_f32_safe(v, fv)) top_p = fv;
                    } else if (k == "min_p") {
                        float fv = min_p;
                        if (parse_f32_safe(v, fv)) min_p = fv;
                    } else if (k == "top_k") {
                        int iv = top_k;
                        if (parse_i32_safe(v, iv)) top_k = iv;
                    } else if (k == "seed") {
                        uint64_t uv = seed;
                        if (parse_u64_safe(v, uv)) seed = uv;
                    } else if (k == "prefill") {
                        int iv = 0;
                        if (parse_i32_safe(v, iv) && iv != 0) prefill_only = true;
                    } else if (k == "image") {
                        image_paths.push_back(nc_decode_image_path(v));
                    }
                    // Ignore unknown key=val gracefully
                } else {
                    tok_csv = tok;
                }
            }
            if (prefill_only) max_new = 0;

            std::vector<int> ids;
            if (!parse_csv_ints_strict(tok_csv, ids)) {
                std::printf("ERR empty_prompt\n");
                std::fflush(stdout);
                continue;
            }
            if ((int)ids.size() > opts.max_ctx) {
                std::printf("ERR prompt_exceeds_ctx\n");
                std::fflush(stdout);
                continue;
            }

            if (is_stopped()) {
                NcServeDone d;
                d.prompt_tokens = ids.size();
                d.finish = "stopped";
                std::printf("%s\n", nc_serve_done_line(d).c_str());
                std::fflush(stdout);
                continue;
            }

            std::string err;
            NcServePictureInput pictures;
            if (!nc_serve_picture_metadata(ids, image_paths, pictures, err)) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }
            const int reused = pictures.images.empty()
                ? eng.reuse_prefix(ids.data(), (int)ids.size(), err)
                : eng.reuse_prefix(ids.data(), pictures.cache_ids.data(), (int)ids.size(), err);
            if (reused < 0) {
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                continue;
            }

            std::printf("RESUME %d\n", reused);
            std::fflush(stdout);
            if (!pictures.images.empty()) {
                if (!nc_serve_picture_rows(eng, ids, pictures, reused, is_stopped, err)) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    continue;
                }
                if (pictures.stopped) {
                    NcServeDone d;
                    d.prompt_tokens = ids.size();
                    d.finish = "stopped";
                    d.reused = reused;
                    d.prompt_read = 0;
                    std::printf("%s\n", nc_serve_done_line(d).c_str());
                    std::fflush(stdout);
                    continue;
                }
            }

            std::mt19937_64 rng(seed);
            std::vector<float> logits;
            int next_id = 0;
            const int delta = (int)ids.size() - reused;
            const int step_chunk = eng.prompt_pass_tokens();
            bool prefill_err = false;
            bool stopped_prefill = false;

            eng.reset_stats();
            auto t0 = std::chrono::steady_clock::now();
            int off = 0;
            while (off < delta) {
                if (is_stopped()) {
                    stopped_prefill = true;
                    break;
                }
                const int chunk = std::min(delta - off, step_chunk);
                const bool is_last = (off + chunk == delta);
                const bool want_logits = is_last && (max_new > 0) && (temp > 0.0f);
                int* greedy_ptr = (is_last && max_new > 0) ? &next_id : nullptr;
                const bool forward_ok = pictures.images.empty()
                    ? eng.forward_tokens(ids.data() + reused + off, chunk, want_logits,
                                         want_logits ? &logits : nullptr, greedy_ptr, err)
                    : eng.forward_tokens(ids.data() + reused + off, pictures.cache_ids.data() + reused + off,
                                         pictures.row_ptrs.data() + reused + off, chunk, want_logits,
                                         want_logits ? &logits : nullptr, greedy_ptr, err);
                if (!forward_ok) {
                    std::printf("ERR %s\n", err.c_str());
                    std::fflush(stdout);
                    prefill_err = true;
                    break;
                }
                off += chunk;
                const double cur_pp_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t0).count();
                const double pp_tps = (cur_pp_ms > 1e-6) ? ((double)off * 1000.0 / cur_pp_ms) : 0.0;
                std::printf("PP %d %zu %.2f %.2f\n", reused + off, ids.size(), cur_pp_ms, pp_tps);
                std::fflush(stdout);
            }
            if (!prefill_err && !eng.wait_idle(err)) {   // a stopped or output-less prompt leaves its last pass running
                std::printf("ERR %s\n", err.c_str());
                std::fflush(stdout);
                prefill_err = true;
            }
            if (prefill_err) {
                if (!pictures.images.empty()) eng.reset_state();
                continue;
            }

            const double pp_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();

            if (!stopped_prefill && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            if (stopped_prefill) {
                NcServeDone d;
                d.prompt_tokens = ids.size();
                d.prompt_ms = pp_ms;
                d.finish = "stopped";
                d.reused = reused;
                d.prompt_read = off;
                set_expert_stats(d, eng.stats());
                std::printf("%s\n", nc_serve_done_line(d).c_str());
                std::fflush(stdout);
                continue;
            }
            if (max_new == 0) {
                NcServeDone d;
                d.prompt_tokens = ids.size();
                d.prompt_ms = pp_ms;
                d.finish = "length";
                d.reused = reused;
                d.prompt_read = off;
                set_expert_stats(d, eng.stats());
                std::printf("%s\n", nc_serve_done_line(d).c_str());
                std::fflush(stdout);
                continue;
            }
            if (temp > 0.0f) {
                next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);
            }
            const NcSamplingParams sp{temp, top_p, min_p, top_k};

            eng.reset_stats();
            int gen_cnt = 0;
            const char* finish = "length";
            bool decode_err = false;
            auto tg0 = std::chrono::steady_clock::now();
            while (gen_cnt < max_new) {
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                std::printf("T %d\n", next_id);
                std::fflush(stdout);
                gen_cnt++;
                if (next_id == TekkenTokenizer::ID_EOS) {
                    finish = "stop";
                    break;
                }
                if (gen_cnt >= max_new || eng.cur_pos() >= opts.max_ctx) {
                    finish = "length";
                    break;
                }
                if (is_stopped()) {
                    finish = "stopped";
                    break;
                }
                if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                    std::vector<int> step_toks;
                    const bool step_ok = temp <= 0.0f
                        ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                        : eng.step_mtp_sample(next_id, opts.mtp_depth, sp, rng, step_toks, err);
                    if (!step_ok) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                    if (is_stopped()) {
                        finish = "stopped";
                        break;
                    }
                    bool stop_loop = false;
                    for (size_t si = 0; si < step_toks.size(); ++si) {
                        int tid = step_toks[si];
                        if (si + 1 < step_toks.size()) {
                            if (is_stopped()) {
                                finish = "stopped";
                                stop_loop = true;
                                break;
                            }
                            std::printf("T %d\n", tid);
                            std::fflush(stdout);
                            gen_cnt++;
                            if (tid == TekkenTokenizer::ID_EOS) {
                                finish = "stop";
                                stop_loop = true;
                                break;
                            }
                            if (gen_cnt >= max_new) {
                                finish = "length";
                                stop_loop = true;
                                break;
                            }
                        } else {
                            next_id = tid;
                        }
                    }
                    if (stop_loop) break;
                } else {
                    if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                        std::printf("ERR %s\n", err.c_str());
                        std::fflush(stdout);
                        decode_err = true;
                        break;
                    }
                }
            }
            if (decode_err) continue;

            const double tg_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - tg0).count();
            if (gen_cnt > 0 && eng.cur_pos() >= 16) {
                eng.save_prefix_checkpoint();
            }
            const auto& st = eng.stats();
            NcServeDone d;
            d.generated = gen_cnt;
            d.prompt_tokens = ids.size();
            d.prompt_ms = pp_ms;
            d.decode_ms = tg_ms;
            d.finish = finish;
            d.drafts_accepted = st.mtp_accepted;
            d.drafts_offered = st.mtp_drafted;
            d.reused = reused;
            d.prompt_read = off;
            set_expert_stats(d, st);
            std::printf("%s\n", nc_serve_done_line(d).c_str());
            std::fflush(stdout);
        }
    }

    if (stdin_thread.joinable()) stdin_thread.join();
    eng.print_profile(stderr);   // --profile: the summary and the raw trace (--profile-out) of the whole session
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    NcEngineOpts opts;
    std::string chat_msg, system_msg, prompt_txt, ids_csv, image_path;
    std::string encode_image_path, encode_out_path;
    std::string ids_file, ids_out;  // --ids-file: little-endian int32 token ids; --ids-out: the generated ids as CSV
    std::string reasoning_effort = "low";
    std::string pp_csv = "512,2048";
    int gen_n = 128;
    int stress_reps = 0;   // --stress N: run the prompt N times on one load and compare every run with the first
    std::string decode_taps;   // --decode-taps PATH: the prompt fed one token at a time (decode path), final hidden states
    int bench_tg = 128;
    int bench_repeats = 1;
    bool explicit_gpu_ids = false;
    int num_gpus_flag = -1;
    float temp = 0.0f, top_p = 1.0f, min_p = 0.005f;
    int top_k = 0;
    uint64_t seed = 42;
    bool do_info = false, do_bench = false, do_serve = false;
    NcHttpServerConfig http_cfg;
    int http_port = 0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto nx = [&]() -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", a.c_str()); std::exit(2); }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") { print_usage(); return 0; }
        else if (a == "--version") { std::printf("strata-nemochonk %s\n", NEMOCHONK_VERSION); return 0; }
        else if (a == "--info") do_info = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--serve") do_serve = true;
        else if (a == "--port") http_port = std::atoi(nx().c_str());
        else if (a == "--host") http_cfg.host = nx();
        else if (a == "--served-model-name") http_cfg.served_model_name = nx();
        else if (a == "--model") opts.model_dir = nx();
        else if (a == "--chat") chat_msg = nx();
        else if (a == "--system") system_msg = nx();
        else if (a == "--reasoning") reasoning_effort = nx();
        else if (a == "--prompt") prompt_txt = nx();
        else if (a == "--ids") ids_csv = nx();
        else if (a == "--ids-file") ids_file = nx();
        else if (a == "--ids-out") ids_out = nx();
        else if (a == "--gen") gen_n = std::atoi(nx().c_str());
        else if (a == "--stress") stress_reps = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--decode-taps") decode_taps = nx();
        else if (a == "--microbench-cpu-experts") {
            return run_microbench_cpu_experts(opts.cpu_threads);   // --cpu-threads before it sets the pool size
        }
        else if (a == "--microbench-copies") {
            // no model needed: the cost of small transfers and markers on this GPU (nc_microbench_small_copies)
            return nc_microbench_small_copies(opts.gpu_ids.empty() ? 0 : opts.gpu_ids[0]);
        }
        else if (a == "--gpus") num_gpus_flag = std::atoi(nx().c_str());
        else if (a == "--gpu-ids") { opts.gpu_ids = parse_csv_ints(nx()); explicit_gpu_ids = true; }
        else if (a == "--peer-device") opts.peer_device = std::atoi(nx().c_str());
        else if (a == "--peer-direct") opts.peer_direct_signal = std::atoi(nx().c_str());
        else if (a == "--split") opts.split_block = std::atoi(nx().c_str());
        else if (a == "--ctx") opts.max_ctx = std::atoi(nx().c_str());
        else if (a == "--chunk") opts.max_chunk = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--prompt-super") opts.prompt_super = std::min(16, std::max(1, std::atoi(nx().c_str())));
        else if (a == "--vram-experts-gb") opts.vram_experts_cap_gib = std::atof(nx().c_str());
        else if (a == "--vram-reserve-gb") opts.vram_reserve_gib = std::atof(nx().c_str());
        else if (a == "--elastic") {
            const std::string v = nx();
            opts.elastic = (v == "1" || v == "on" || v == "true");
        }
        else if (a == "--kv-init") opts.kv_init_tokens = std::max(256, std::atoi(nx().c_str()));
        else if (a == "--kv") {
            std::string v = nx();
            for (char& ch : v) ch = (char)std::tolower((unsigned char)ch);
            if (v == "bf16" || v == "f16" || v == "fp16") opts.kv_type = strata::nemochonk::NcKvType::BF16;
            else if (v == "q8_0" || v == "q8") opts.kv_type = strata::nemochonk::NcKvType::Q8_0;
            else if (v == "q4_0" || v == "q4") opts.kv_type = strata::nemochonk::NcKvType::Q4_0;
            else {
                std::fprintf(stderr, "Unknown --kv format '%s' (expected bf16, q8_0, or q4_0)\n", v.c_str());
                return 2;
            }
        }
        else if (a == "--promote") opts.promote_thresh = std::atoi(nx().c_str());
        else if (a == "--host-experts") {
            const std::string v = nx();
            if (v == "exclusive") opts.host_experts_exclusive = true;
            else if (v == "full") opts.host_experts_exclusive = false;
            else { std::fprintf(stderr, "[nc] --host-experts: expected exclusive or full, got '%s'\n", v.c_str()); return 2; }
        }
        else if (a == "--expert-profile") opts.expert_profile = nx();
        else if (a == "--overlap") opts.shortcut_overlap = (std::atoi(nx().c_str()) != 0);
        else if (a == "--prefill-experts") {
            const std::string v = nx();
            if (v == "gpu") opts.prefill_experts_gpu = true;
            else if (v == "cpu") opts.prefill_experts_gpu = false;
            else { std::fprintf(stderr, "Unknown --prefill-experts '%s' (expected gpu or cpu)\n", v.c_str()); return 2; }
        }
        else if (a == "--dense-fp8") opts.dense_fp8 = (std::atoi(nx().c_str()) != 0);
        else if (a == "--prefill-stage-slots") {
            const std::string v = nx();
            opts.prefill_stage_slots = (v == "auto") ? -1 : std::max(0, std::atoi(v.c_str()));
        }
        else if (a == "--window-stage") {
            const std::string v = nx();
            char* end = nullptr;
            const long n = std::strtol(v.c_str(), &end, 10);
            if (v.empty() || *end != '\0' || n < -1 || n > 64) {
                std::fprintf(stderr, "Unknown --window-stage '%s' (expected -1 or a number of experts 0..64)\n", v.c_str());
                return 2;
            }
            opts.window_stage_keep = (int)n;
        }
        else if (a == "--host-transfers") {
            const std::string v = nx();
            if (v == "copy") opts.host_transfers = 0;
            else if (v == "mapped") opts.host_transfers = 1;
            else { std::fprintf(stderr, "Unknown --host-transfers '%s' (expected copy or mapped)\n", v.c_str()); return 2; }
        }
        else if (a == "--profile") opts.profile_every = std::max(0, std::atoi(nx().c_str()));
        else if (a == "--profile-levels") {
            opts.profile_levels = nx();
            if (opts.profile_levels.empty() ||
                opts.profile_levels.find_first_not_of("123") != std::string::npos) {
                std::fprintf(stderr, "Unknown --profile-levels '%s' (expected digits 1, 2, 3, e.g. 123)\n", opts.profile_levels.c_str());
                return 2;
            }
        }
        else if (a == "--profile-out") opts.profile_out = nx();
        else if (a == "--profile-prefill") opts.profile_prefill = true;
        else if (a == "--cpu-threads") opts.cpu_threads = std::atoi(nx().c_str());
        else if (a == "--temp") temp = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-p") top_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--min-p") min_p = std::strtof(nx().c_str(), nullptr);
        else if (a == "--top-k") top_k = std::atoi(nx().c_str());
        else if (a == "--seed") { uint64_t uv = seed; if (parse_u64_safe(nx(), uv)) seed = uv; }
        else if (a == "--mtp") opts.load_mtp = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-dir" || a == "--mtp-gguf") { opts.mtp_dir = nx(); opts.load_mtp = true; }
        else if (a == "--mtp-depth") opts.mtp_depth = std::atoi(nx().c_str());
        else if (a == "--mtp-adaptive") opts.mtp_adaptive = (std::atoi(nx().c_str()) != 0);
        else if (a == "--mtp-draft-vocab") {
            const int v = std::atoi(nx().c_str());
            if (v != 0 && v < 1024) {
                std::fprintf(stderr, "--mtp-draft-vocab %d: expected 0 (whole vocabulary) or at least 1024\n", v);
                return 2;
            }
            opts.mtp_draft_vocab = v;
        }
        else if (a == "--mtp-policy") {
            const std::string v = nx();
            if (v == "cost") opts.mtp_policy = 1;
            else if (v == "threshold") opts.mtp_policy = 0;
            else { std::fprintf(stderr, "Unknown --mtp-policy '%s' (expected cost or threshold)\n", v.c_str()); return 2; }
        }
        else if (a == "--mtp-sample") opts.mtp_sample = (std::atoi(nx().c_str()) != 0);
        else if (a == "--vision-dir") opts.vision_dir = nx();
        else if (a == "--encode-image") encode_image_path = nx();
        else if (a == "--encode-out") encode_out_path = nx();
        else if (a == "--mmproj") {
            (void)nx();
            std::fprintf(stderr, "ERROR: --mmproj is removed; use --vision-dir DIR\n");
            return 2;
        }
        else if (a == "--image") image_path = nx();
        else if (a == "--lookup") opts.lookup_min_match = std::atoi(nx().c_str());
        else if (a == "--lookup-max-t") opts.lookup_max_t = std::atoi(nx().c_str());
        else if (a == "--dump-taps") opts.dump_taps_dir = nx();
        else if (a == "--pp") pp_csv = nx();
        else if (a == "--tg") bench_tg = std::atoi(nx().c_str());
        else if (a == "--repeats") bench_repeats = std::atoi(nx().c_str());
        else { std::fprintf(stderr, "Unknown argument: %s\n", a.c_str()); print_usage(); return 2; }
    }

    if (!encode_image_path.empty() || !encode_out_path.empty()) {
        if (encode_image_path.empty() || encode_out_path.empty()) {
            std::fprintf(stderr, "ERROR: --encode-image and --encode-out must be used together\n");
            return 2;
        }
        std::string encode_err;
        const int encode_rc = run_encode_image(opts, encode_image_path, encode_out_path, encode_err);
        if (encode_rc != 0) std::fprintf(stderr, "ERROR: %s\n", encode_err.c_str());
        return encode_rc;
    }

    if (opts.model_dir.empty()) {
        std::fprintf(stderr, "ERROR: --model DIR is required\n");
        print_usage();
        return 2;
    }
    if (do_info) return run_info(opts.model_dir);

    if (num_gpus_flag > 0 && !explicit_gpu_ids) {
        opts.gpu_ids.clear();
        for (int g = 0; g < num_gpus_flag; ++g) opts.gpu_ids.push_back(g);
    }

    // Load tokenizer when needed
    TekkenTokenizer tok;
    std::string err;
    if (!do_serve && (http_port > 0 || do_bench || !chat_msg.empty() || !prompt_txt.empty() || gen_n > 0)) {
        auto tt0 = std::chrono::steady_clock::now();
        if (!tok.load_auto(opts.model_dir, err)) {
            std::fprintf(stderr, "ERROR loading tokenizer: %s\n", err.c_str());
            return 1;
        }
        double ts = std::chrono::duration<double>(std::chrono::steady_clock::now() - tt0).count();
        std::fprintf(stderr, "[nc] Tekken v15 tokenizer loaded (%d vocab) in %.2fs\n", tok.vocab_size, ts);
    }

    NcEngine eng;
    if (!eng.load(opts, err)) {
        std::fprintf(stderr, "ERROR loading engine: %s\n", err.c_str());
        return 1;
    }

    if (do_serve) return run_serve(eng, opts);
    if (http_port > 0) {
        http_cfg.port = http_port;
        http_cfg.default_reasoning_effort = reasoning_effort;
        http_cfg.default_temp = temp;
        http_cfg.default_top_p = top_p;
        http_cfg.default_min_p = min_p;
        http_cfg.default_top_k = top_k;
        http_cfg.default_seed = seed;
        http_cfg.default_max_tokens = (gen_n > 128) ? gen_n : 2048;
        return run_openai_http_server(eng, tok, opts, http_cfg, sample_logits);
    }

    if (do_bench) {
        auto pp_lens = parse_csv_ints(pp_csv);
        std::printf("\n| Mode | GPUs | Prompt (tok) | Gen (tok) | pp (tok/s) | tg (tok/s) | VRAM Hit%% | Promotes |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        // Build deterministic realistic English+code token sequence so MoE routing & MTP acceptance match real workloads
                std::string seed_text =
            "A hybrid Mixture-of-Experts language model combines linear-time Gated Delta Product recurrence layers "
            "with periodic DeepSeek Sparse Attention layers and latent routed experts quantized in OCP MXFP4. "
            "During inference on multi-GPU workstations, hot experts stay pinned in GPU VRAM while cold experts "
            "execute on multi-threaded AVX2 CPU cores overlapped with the mixer block. "
            "def fibonacci(n: int) -> int:\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n";
        std::vector<int> unit = tok.encode_plain(seed_text);
        if (unit.empty()) unit = {1500, 1600, 1700, 1800};
        std::vector<int> tail = tok.encode_plain(
            "Summarize the architecture and write a concise Python implementation of binary search.");
        auto make_prompt = [&](int pp_n) {
            std::vector<int> pr;
            pr.reserve((size_t)pp_n + 64);
            pr.push_back(TekkenTokenizer::ID_BOS);
            pr.push_back(TekkenTokenizer::ID_INST);
            while ((int)pr.size() + (int)tail.size() + 1 < pp_n) {
                pr.insert(pr.end(), unit.begin(), unit.end());
            }
            pr.resize((size_t)std::max(2, pp_n - (int)tail.size() - 1));
            pr.insert(pr.end(), tail.begin(), tail.end());
            pr.push_back(TekkenTokenizer::ID_INST_END);
            if ((int)pr.size() > pp_n) pr.resize((size_t)pp_n);
            return pr;
        };

        for (int pp_n : pp_lens) {
            if (pp_n + bench_tg > opts.max_ctx) {
                std::fprintf(stderr, "[bench] skipping pp=%d + tg=%d > ctx=%d\n", pp_n, bench_tg, opts.max_ctx);
                continue;
            }
            auto cur_prompt = make_prompt(pp_n);
            for (int rep = 0; rep < bench_repeats; ++rep) {
                eng.reset_state();
                eng.reset_stats();
                int next_id = 0;
                auto t0 = std::chrono::steady_clock::now();
                if (!eng.forward_tokens(cur_prompt.data(), pp_n, false, nullptr, &next_id, err)) {
                    std::fprintf(stderr, "BENCH ERROR (pp): %s\n", err.c_str());
                    return 1;
                }
                auto t1 = std::chrono::steady_clock::now();
                double pp_s = std::chrono::duration<double>(t1 - t0).count();
                double pp_tps = (double)pp_n / pp_s;

                eng.reset_stats();
                auto tg0 = std::chrono::steady_clock::now();
                int generated = 0;
                while (generated < bench_tg) {
                    if (next_id == TekkenTokenizer::ID_EOS) next_id = 1500 + (generated % 5000);
                    if (opts.load_mtp || opts.lookup_min_match > 0) {
                        std::vector<int> step_toks;
                        if (!eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)) {
                            std::fprintf(stderr, "BENCH ERROR (mtp): %s\n", err.c_str());
                            return 1;
                        }
                        generated += (int)step_toks.size();
                        next_id = step_toks.back();
                    } else {
                        if (!eng.forward_tokens(&next_id, 1, false, nullptr, &next_id, err)) {
                            std::fprintf(stderr, "BENCH ERROR (tg): %s\n", err.c_str());
                            return 1;
                        }
                        generated++;
                    }
                }
                auto tg1 = std::chrono::steady_clock::now();
                double tg_s = std::chrono::duration<double>(tg1 - tg0).count();
                double tg_tps = (double)generated / tg_s;

                const auto& st = eng.stats();
                double hit_pct = st.total_expert_lookups > 0
                    ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
                const char* mode_lbl = (opts.load_mtp && opts.lookup_min_match > 0) ? "MTP+Lookup"
                                     : (opts.load_mtp ? "MTP" : (opts.lookup_min_match > 0 ? "Lookup" : "Base"));
                std::printf("| %s | %d | %d | %d | %.2f | %.2f | %.1f%% | %llu |\n",
                            mode_lbl,
                            eng.placement().num_gpus, pp_n, generated, pp_tps, tg_tps, hit_pct,
                            (unsigned long long)st.lru_promotions);
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
                std::fflush(stdout);
            }
        }
        return 0;
    }

    // Build prompt token IDs
    std::vector<int> prompt_ids;
    if (!ids_csv.empty()) {
        prompt_ids = parse_csv_ints(ids_csv);
    } else if (!ids_file.empty()) {
        std::ifstream f(ids_file, std::ios::binary);
        if (!f) { std::fprintf(stderr, "ERROR: cannot open --ids-file %s\n", ids_file.c_str()); return 2; }
        int32_t v = 0;
        while (f.read(reinterpret_cast<char*>(&v), sizeof(v))) prompt_ids.push_back((int)v);
        if (prompt_ids.empty()) { std::fprintf(stderr, "ERROR: --ids-file %s holds no ids\n", ids_file.c_str()); return 2; }
    } else if (!chat_msg.empty()) {
        prompt_ids = tok.encode_chat_v15(chat_msg, system_msg, reasoning_effort);
    } else if (!prompt_txt.empty()) {
        prompt_ids.push_back(TekkenTokenizer::ID_BOS);
        auto e = tok.encode_plain(prompt_txt);
        prompt_ids.insert(prompt_ids.end(), e.begin(), e.end());
    } else {
        std::fprintf(stderr, "ERROR: provide --chat, --prompt, --ids, --bench, or --serve\n");
        return 2;
    }

    std::fprintf(stderr, "[nc] Prompt tokens (%zu):", prompt_ids.size());
    for (size_t i = 0; i < std::min<size_t>(24, prompt_ids.size()); ++i) std::fprintf(stderr, " %d", prompt_ids[i]);
    if (prompt_ids.size() > 24) std::fprintf(stderr, " ...");
    std::fprintf(stderr, "\n");

    if (!decode_taps.empty()) {
        // every position through a one-token forward, so the decode path (expert misses, transfers, staging) is what is
        // measured, with the same final-norm layout as --dump-taps of a prefill
        std::FILE* f = std::fopen(decode_taps.c_str(), "wb");
        if (!f) { std::fprintf(stderr, "ERROR: cannot write --decode-taps %s\n", decode_taps.c_str()); return 1; }
        eng.reset_state();
        std::vector<float> h;
        const auto t0 = std::chrono::steady_clock::now();
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            const int tid = prompt_ids[i];
            if (!eng.forward_tokens(&tid, 1, false, nullptr, nullptr, err) || !eng.read_final_hidden(0, h, err)) {
                std::fprintf(stderr, "ERROR in --decode-taps at position %zu: %s\n", i, err.c_str());
                std::fclose(f);
                return 1;
            }
            std::fwrite(h.data(), sizeof(float), h.size(), f);
        }
        std::fclose(f);
        const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::fprintf(stderr, "[nc] --decode-taps: %zu positions in %.1f s -> %s\n", prompt_ids.size(), s, decode_taps.c_str());
        return 0;
    }

    if (stress_reps > 0) {
        // --stress N. The expert cache changes between runs (promotions), so logits may differ by rounding (KL ~1e-4 measured
        // across cache states) and greedy tokens may part late; a run is corrupt when its logits are not finite, its first
        // token differs, or the KL of its last-position distribution against the first run's exceeds 0.05.
        auto softmax_d = [](const std::vector<float>& lg, std::vector<double>& p) {
            double mx = -1e300;
            for (float v : lg) mx = std::max(mx, (double)v);
            p.resize(lg.size());
            double s = 0.0;
            for (size_t i = 0; i < lg.size(); ++i) { p[i] = std::exp((double)lg[i] - mx); s += p[i]; }
            for (double& v : p) v /= s;
        };
        std::vector<double> ref_p;
        std::vector<int> ref_ids;
        int bad = 0;
        for (int rep = 0; rep < stress_reps; ++rep) {
            eng.reset_state();
            std::vector<float> lg;
            int nx_id = 0;
            const auto s0 = std::chrono::steady_clock::now();
            if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), true, &lg, &nx_id, err)) {
                std::fprintf(stderr, "ERROR in prefill (stress run %d): %s\n", rep, err.c_str());
                return 1;
            }
            const double pp_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - s0).count();
            std::vector<int> ids{nx_id};
            while ((int)ids.size() < gen_n && nx_id != TekkenTokenizer::ID_EOS) {
                if (!eng.forward_tokens(&nx_id, 1, false, nullptr, &nx_id, err)) {
                    std::fprintf(stderr, "ERROR in decode (stress run %d): %s\n", rep, err.c_str());
                    return 1;
                }
                ids.push_back(nx_id);
            }
            bool finite = true;
            for (float v : lg) if (!std::isfinite(v)) { finite = false; break; }
            std::vector<double> p;
            softmax_d(lg, p);
            double kl = 0.0;
            int part = -1;
            if (rep == 0) {
                ref_p = p;
                ref_ids = ids;
            } else {
                for (size_t i = 0; i < p.size(); ++i) {
                    if (ref_p[i] > 0.0) kl += ref_p[i] * (std::log(ref_p[i]) - std::log(std::max(p[i], 1e-300)));
                }
                for (size_t i = 0; i < std::min(ids.size(), ref_ids.size()); ++i) {
                    if (ids[i] != ref_ids[i]) { part = (int)i; break; }
                }
            }
            const bool corrupt = !finite || (rep > 0 && (ids[0] != ref_ids[0] || kl > 0.05));
            if (corrupt) ++bad;
            std::string text;
            for (size_t i = 0; i < std::min<size_t>(ids.size(), 12); ++i) text += tok.decode_token(ids[i], false);
            for (char& c : text) if (c == '\n' || c == '\r') c = ' ';
            std::fprintf(stderr, "[stress] run %2d: prefill %.0f ms, first id %d, KL vs run 0 %.2e, tokens part at %d%s | %s\n",
                         rep, pp_ms, ids[0], kl, part, corrupt ? "  CORRUPT" : "", text.c_str());
        }
        std::fprintf(stderr, "[stress] %d of %d runs corrupt\n", bad, stress_reps);
        eng.print_profile(stderr);
        return bad ? 3 : 0;
    }

    std::mt19937_64 rng(seed);
    std::vector<float> logits;
    int next_id = 0;
    bool need_logits = (temp > 0.0f) || !opts.dump_taps_dir.empty();

    auto t_pp0 = std::chrono::steady_clock::now();
    if (!image_path.empty()) {
        if (!eng.has_vision()) {
            std::fprintf(stderr, "ERROR: --image requires --vision-dir DIR\n");
            return 2;
        }
        std::vector<uint8_t> file;
        if (!nc_serve_read_picture(image_path, file, err)) {
            std::fprintf(stderr, "ERROR picture 1: %s\n", err.c_str());
            return 1;
        }
        std::vector<uint8_t> rgb;
        int w = 0, h = 0;
        if (!nc_decode_image(file.data(), file.size(), rgb, w, h, err)) {
            std::fprintf(stderr, "ERROR picture 1: %s\n", err.c_str());
            return 1;
        }
        NcVisionConfig vision_cfg;
        if (!nc_read_vision_config(opts.vision_dir, vision_cfg, err)) {
            std::fprintf(stderr, "ERROR picture 1: %s\n", err.c_str());
            return 1;
        }
        const NcGrid grid = nc_image_grid(w, h, vision_cfg);
        int split_idx = 1;
        for (size_t i = 0; i < prompt_ids.size(); ++i) {
            if (prompt_ids[i] == TekkenTokenizer::ID_INST) { split_idx = static_cast<int>(i) + 1; break; }
        }
        std::vector<int> block;
        for (int r = 0; r < grid.rows; ++r) {
            for (int c = 0; c < grid.cols; ++c) block.push_back(TekkenTokenizer::ID_IMG);
            block.push_back(r + 1 == grid.rows ? TekkenTokenizer::ID_IMG_END : TekkenTokenizer::ID_IMG_BREAK);
        }
        prompt_ids.insert(prompt_ids.begin() + split_idx, block.begin(), block.end());

        NcServePictureInput pictures;
        pictures.images.push_back({split_idx, grid, nc_image_hash(file.data(), file.size())});
        pictures.files.push_back(file);
        pictures.cache_ids = nc_cache_ids(prompt_ids, pictures.images);
        eng.reset_state();
        const int reused = eng.reuse_prefix(prompt_ids.data(), pictures.cache_ids.data(),
                                            static_cast<int>(prompt_ids.size()), err);
        if (reused < 0) {
            std::fprintf(stderr, "ERROR in prefix reuse: %s\n", err.c_str());
            return 1;
        }
        if (!nc_serve_picture_rows(eng, prompt_ids, pictures, reused, [] { return false; }, err)) {
            std::fprintf(stderr, "ERROR picture 1: %s\n", err.c_str());
            return 1;
        }
        if (!eng.forward_tokens(prompt_ids.data() + reused, pictures.cache_ids.data() + reused,
                                pictures.row_ptrs.data() + reused, static_cast<int>(prompt_ids.size()) - reused,
                                need_logits, need_logits ? &logits : nullptr, &next_id, err)) {
            std::fprintf(stderr, "ERROR in image prefill: %s\n", err.c_str());
            return 1;
        }
    } else if (!eng.forward_tokens(prompt_ids.data(), (int)prompt_ids.size(), need_logits,
                            need_logits ? &logits : nullptr, &next_id, err)) {
        std::fprintf(stderr, "ERROR in prefill: %s\n", err.c_str());
        return 1;
    }
    auto t_pp1 = std::chrono::steady_clock::now();
    double pp_s = std::chrono::duration<double>(t_pp1 - t_pp0).count();

    if (!opts.dump_taps_dir.empty() && !logits.empty()) {
        std::vector<std::pair<float, int>> top;
        top.reserve(logits.size());
        for (int i = 0; i < (int)logits.size(); ++i) top.push_back({logits[(size_t)i], i});
        std::partial_sort(top.begin(), top.begin() + 32, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        std::ofstream ofs(opts.dump_taps_dir + "/logits_top32.txt");
        for (int i = 0; i < 32; ++i) {
            ofs << i << "\t" << top[(size_t)i].second << "\t" << top[(size_t)i].first
                << "\t" << tok.decode_token(top[(size_t)i].second, true) << "\n";
        }
        std::ofstream lbin(opts.dump_taps_dir + "/last_logits.bin", std::ios::binary);
        lbin.write(reinterpret_cast<const char*>(logits.data()), (std::streamsize)(logits.size() * sizeof(float)));
        std::fprintf(stderr, "[nc] Dumped parity taps + top-32 logits to %s\n", opts.dump_taps_dir.c_str());
    }

    if (temp > 0.0f) next_id = sample_logits(logits, temp, top_p, min_p, top_k, rng);

    eng.reset_stats();
    auto t_tg0 = std::chrono::steady_clock::now();
    int gen_cnt = 0;
    std::vector<int> gen_ids;
    while (gen_cnt < gen_n) {
        gen_ids.push_back(next_id);
        std::string piece = tok.decode_token(next_id, false);
        std::fwrite(piece.data(), 1, piece.size(), stdout);
        std::fflush(stdout);
        gen_cnt++;
        if (next_id == TekkenTokenizer::ID_EOS) break;
        if (gen_cnt >= gen_n) break;

        if ((opts.load_mtp || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
            std::vector<int> step_toks;
            const bool step_ok = temp <= 0.0f
                ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                      step_toks, err);
            if (!step_ok) {
                std::fprintf(stderr, "\nERROR in MTP decode: %s\n", err.c_str());
                return 1;
            }
            for (size_t si = 0; si + 1 < step_toks.size() && gen_cnt < gen_n; ++si) {
                int tid = step_toks[si];
                gen_ids.push_back(tid);
                std::string sp = tok.decode_token(tid, false);
                std::fwrite(sp.data(), 1, sp.size(), stdout);
                std::fflush(stdout);
                gen_cnt++;
                if (tid == TekkenTokenizer::ID_EOS) { next_id = tid; break; }
            }
            if (next_id == TekkenTokenizer::ID_EOS || gen_cnt >= gen_n) break;
            next_id = step_toks.back();
        } else {
            if (!eng.forward_and_sample(&next_id, 1, temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                std::fprintf(stderr, "\nERROR in decode: %s\n", err.c_str());
                return 1;
            }
        }
    }
    auto t_tg1 = std::chrono::steady_clock::now();
    double tg_s = std::chrono::duration<double>(t_tg1 - t_tg0).count();
    if (!ids_out.empty()) {
        std::ofstream f(ids_out);
        for (size_t i = 0; i < gen_ids.size(); ++i) f << (i ? "," : "") << gen_ids[i];
        f << "\n";
        if (!f) { std::fprintf(stderr, "ERROR: cannot write --ids-out %s\n", ids_out.c_str()); return 1; }
    }

    const auto& st = eng.stats();
    double hit_pct = st.total_expert_lookups > 0
        ? (100.0 * (double)(st.vram_expert_hits + st.peer_expert_hits) / (double)st.total_expert_lookups) : 0.0;
    std::fprintf(stderr, "\n[nc] pp: %zu tok in %.3fs (%.2f tok/s) | tg: %d tok in %.3fs (%.2f tok/s) | VRAM expert hits: %.1f%% (%llu/%llu, promos=%llu)\n",
                 prompt_ids.size(), pp_s, (double)prompt_ids.size() / std::max(pp_s, 1e-9),
                 gen_cnt, tg_s, (double)std::max(0, gen_cnt - 1) / std::max(tg_s, 1e-9),
                 hit_pct, (unsigned long long)(st.vram_expert_hits + st.peer_expert_hits),
                 (unsigned long long)st.total_expert_lookups,
                 (unsigned long long)st.lru_promotions);
    if (st.promo_waits > 0) {
        std::fprintf(stderr, "[nc] Exclusive host experts: %llu layer plans waited for an evicted expert's copy back\n",
                     (unsigned long long)st.promo_waits);
    }
    if (st.mtp_steps > 0) {
        std::fprintf(stderr, "[nc] MTP: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted,
                     100.0 * (double)st.mtp_accepted / std::max<double>(1.0, (double)st.mtp_drafted),
                     (double)(st.mtp_accepted + st.mtp_steps) / (double)st.mtp_steps);
    }
    if (st.lookup_steps > 0) {
        std::fprintf(stderr, "[nc] Lookup: accepted=%llu/%llu (%.1f%%, %.2f tok/step)\n",
                     (unsigned long long)st.lookup_accepted, (unsigned long long)st.lookup_drafted,
                     100.0 * (double)st.lookup_accepted / std::max<double>(1.0, (double)st.lookup_drafted),
                     (double)(st.lookup_accepted + st.lookup_steps) / (double)st.lookup_steps);
    }
    eng.print_profile(stderr);
    if (st.elastic_borrows > 0 || st.elastic_returns > 0) {
        std::fprintf(stderr, "[nc] Elastic VMM: borrowed=%llu chunks, returned=%llu chunks\n",
                     (unsigned long long)st.elastic_borrows, (unsigned long long)st.elastic_returns);
    }
    return 0;
}
