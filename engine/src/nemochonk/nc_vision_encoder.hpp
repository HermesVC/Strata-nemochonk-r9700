// engine/src/nemochonk/nc_vision_encoder.hpp - Host-only definition of the Mistral vision pipeline.
#pragma once

#include "nc_vision_image.hpp"
#include "nc_safetensors.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <utility>
#include <vector>

namespace strata::nemochonk {

struct NcVisionOps {
    virtual ~NcVisionOps() = default;
    virtual float* alloc(size_t floats, std::string& err) = 0;
    // floats that alloc can still hand out: a picture that needs more is encoded in smaller blocks
    virtual size_t room() const { return std::numeric_limits<size_t>::max(); }
    virtual bool upload(float* dst, const float* src, size_t n, std::string& err) = 0;
    virtual bool download(float* dst, const float* src, size_t n, std::string& err) = 0;
    // BF16 on the host -> FP32; staging: room for n BF16 values
    virtual bool weight(float* dst, float* staging, const uint16_t* bf16, size_t n, std::string& err) = 0;
    virtual bool rmsnorm(float* dst, const float* src, const float* w, int rows, int dim, std::string& err) = 0;
    virtual bool linear(float* dst, const float* src, const float* w, int rows, int in, int out, bool add,
                        std::string& err) = 0;
    virtual bool rotate(float* x, const float* cos, const float* sin, int rows, int heads, int hd,
                        std::string& err) = 0;
    virtual bool attention(float* out, const float* q, const float* k, const float* v, int row0, int nrows,
                           int N, int heads, int hd, float* scores, std::string& err) = 0;
    virtual bool silu_mul(float* gate, const float* up, size_t n, std::string& err) = 0;
    virtual bool gelu_tanh(float* x, size_t n, std::string& err) = 0;
};

namespace vision_detail {

// Rows per pass.  Attention: every pass costs two BLAS calls per head whatever its size, full HD on an R9700 takes 2.5 s with 1024 rows, 1.9 s with 2048.
inline constexpr int kAttentionBlock = 2048, kFfnBlock = 1024, kSmallestBlock = 64;

using TensorSpec = std::pair<std::string, std::vector<int64_t>>;

inline std::vector<TensorSpec> tensor_specs(const NcVisionConfig& c) {
    const int H = c.hidden, F = c.ffn, D = c.out_dim, p = c.patch, m = c.merge;
    std::vector<TensorSpec> specs = {
        {"vision_encoder.patch_conv.weight", {H, 3, p, p}},
        {"vision_encoder.ln_pre.weight", {H}},
        {"pre_mm_projector_norm.weight", {H}},
        {"patch_merger.merging_layer.weight", {H, m * m * H}},
        {"vision_language_adapter.w_in.weight", {D, H}},
        {"vision_language_adapter.w_out.weight", {D, D}},
    };
    for (int i = 0; i < c.layers; ++i) {
        const std::string L = "vision_encoder.transformer.layers." + std::to_string(i) + ".";
        specs.push_back({L + "attention_norm.weight", {H}});
        specs.push_back({L + "ffn_norm.weight", {H}});
        for (const char* q : {"q", "k", "v", "o"}) specs.push_back({L + "attention.w" + q + ".weight", {H, H}});
        specs.push_back({L + "feed_forward.w1.weight", {F, H}});
        specs.push_back({L + "feed_forward.w3.weight", {F, H}});
        specs.push_back({L + "feed_forward.w2.weight", {H, F}});
    }
    return specs;
}

inline size_t elements(const std::vector<int64_t>& shape) {
    size_t n = 1;
    for (int64_t d : shape) {
        if (d < 0 || (d > 0 && n > std::numeric_limits<size_t>::max() / static_cast<size_t>(d))) {
            return std::numeric_limits<size_t>::max();
        }
        n *= static_cast<size_t>(d);
    }
    return n;
}

inline size_t largest_weight(const NcVisionConfig& c) {
    size_t largest = 0;
    for (const auto& spec : tensor_specs(c)) largest = std::max(largest, elements(spec.second));
    return largest;
}

}  // namespace vision_detail

namespace vision_detail {
inline size_t buffer_floats(const NcVisionConfig& c, int N, int attention_block, int ffn_block) {
    if (N <= 0 || c.hidden <= 0 || c.ffn <= 0 || c.patch <= 0 || c.merge <= 0 || c.out_dim <= 0) return 0;
    attention_block = std::max(1, attention_block);
    ffn_block = std::max(1, ffn_block);
    const size_t n = static_cast<size_t>(N);
    const size_t H = static_cast<size_t>(c.hidden), F = static_cast<size_t>(c.ffn);
    const size_t D = static_cast<size_t>(c.out_dim), p = static_cast<size_t>(c.patch);
    const size_t m = static_cast<size_t>(c.merge), hd = H / static_cast<size_t>(c.heads);
    const size_t M = n / (m * m);
    const size_t ar = std::min(n, static_cast<size_t>(attention_block));
    const size_t fr = std::min(n, static_cast<size_t>(ffn_block));
    const size_t patch_floats = 3 * p * p, W = largest_weight(c);
    return (patch_floats > H ? n * patch_floats : 0) + 5 * n * H + n * hd + std::max(3 * H * F, W) + std::max({ar * n, 2 * fr * F, (W + 1) / 2}) +
           (M * D > n * H ? 2 * M * D : 0);
}
}  // namespace vision_detail

// Card memory (bytes) with which every picture can be encoded, the largest in attention passes of 1024 rows; the engine's staging area is at least this big.
inline size_t nc_vision_lease_bytes(const NcVisionConfig& c) {
    const int side = c.max_image / (c.patch * c.merge) * c.merge;
    return (vision_detail::buffer_floats(c, side * side, 1024, 1024) + 4096) * sizeof(float);
}

inline size_t nc_vision_buffer_floats(const NcVisionConfig& c, int N) {
    return vision_detail::buffer_floats(c, N, vision_detail::kAttentionBlock, vision_detail::kFfnBlock);
}

#ifdef NC_VISION_TEST
inline size_t nc_vision_buffer_floats_blocks(const NcVisionConfig& c, int N, int attention_block, int ffn_block) {
    return vision_detail::buffer_floats(c, N, attention_block, ffn_block);
}
#endif

class NcVisionEncoder {
public:
    bool open(const std::string& dir, std::string& err) {
        try {
        opened_ = false;
        st_.close();
        NcVisionConfig next;
        if (!nc_read_vision_config(dir, next, err)) return false;
        if (!st_.open(dir, err)) return false;
        cfg_ = next;
        for (const auto& spec : vision_detail::tensor_specs(cfg_)) {
            const TensorLoc* loc = st_.find(spec.first);
            if (!loc) {
                err = "missing tensor: " + spec.first;
                st_.close();
                return false;
            }
            if (loc->dtype != "BF16") {
                err = "tensor " + spec.first + " has dtype " + loc->dtype + ", expected BF16";
                st_.close();
                return false;
            }
            if (loc->shape != spec.second) {
                err = "tensor " + spec.first + " has the wrong shape";
                st_.close();
                return false;
            }
            const size_t n = vision_detail::elements(spec.second);
            if (n == std::numeric_limits<size_t>::max() || n > std::numeric_limits<size_t>::max() / sizeof(uint16_t)) {
                err = "tensor " + spec.first + " element count overflow";
                st_.close();
                return false;
            }
            if (loc->nbytes != n * sizeof(uint16_t)) {
                err = "tensor " + spec.first + " has the wrong byte count";
                st_.close();
                return false;
            }
        }
        opened_ = true;
        err.clear();
        return true;
        } catch (const std::bad_alloc&) {
            opened_ = false;
            st_.close();
            err = "vision encoder open allocation failed";
            return false;
        }
    }

    bool is_open() const { return opened_; }
    const NcVisionConfig& config() const { return cfg_; }
    void set_blocks(int attention, int ffn) {
        attention_block_ = std::max(1, attention);
        ffn_block_ = std::max(1, ffn);
    }

    bool encode(const std::vector<float>& chw, NcGrid g, NcVisionOps& ops, std::vector<uint16_t>& out_bf16,
                std::string& err, std::vector<float>* out_f32 = nullptr) {
        out_bf16.clear();
        if (out_f32) out_f32->clear();
        bool completed = false;
        struct OutputGuard {
            std::vector<uint16_t>& out;
            std::vector<float>* fp32;
            bool& completed;
            ~OutputGuard() {
                if (!completed) {
                    out.clear();
                    if (fp32) fp32->clear();
                }
            }
        } guard{out_bf16, out_f32, completed};
        if (!opened_) {
            err = "vision encoder is not open";
            return false;
        }
        try {
        const int H = cfg_.hidden, F = cfg_.ffn, D = cfg_.out_dim, p = cfg_.patch, m = cfg_.merge;
        const int heads = cfg_.heads, hd = H / heads;
        const int unit = p * m;
        if (g.rows <= 0 || g.cols <= 0 || chw.size() != static_cast<size_t>(3) * g.rows * unit * g.cols * unit) {
            err = "vision input CHW shape does not match the image grid";
            return false;
        }
        const int64_t nh64 = static_cast<int64_t>(g.rows) * m;
        const int64_t nw64 = static_cast<int64_t>(g.cols) * m;
        const int64_t M64 = static_cast<int64_t>(g.rows) * g.cols;
        if (nh64 <= 0 || nw64 <= 0 || M64 <= 0) {
            err = "vision patch count is too large";
            return false;
        }
        const int64_t N64 = nh64 * nw64;
        if (N64 <= 0) {
            err = "vision patch count is too large";
            return false;
        }
        const int nh = static_cast<int>(nh64), nw = static_cast<int>(nw64);
        const int N = static_cast<int>(N64), M = static_cast<int>(M64);

        float *patches = nullptr, *x = nullptr, *norm = nullptr, *q = nullptr, *k = nullptr, *v = nullptr;
        float *scores = nullptr, *gate = nullptr, *up = nullptr, *cos = nullptr, *sin = nullptr;
        float *weight = nullptr, *work = nullptr, *staging = nullptr, *ffn_w1 = nullptr, *ffn_w3 = nullptr, *ffn_w2 = nullptr;
        float *adapter_a = nullptr, *adapter_b = nullptr;
        auto alloc = [&](size_t n, float*& dst, const char* what) -> bool {
            dst = ops.alloc(n, err);
            if (!dst) {
                if (err.empty()) err = std::string("vision allocation failed: ") + what;
                return false;
            }
            return true;
        };
        const size_t n = static_cast<size_t>(N), h = static_cast<size_t>(H), f = static_cast<size_t>(F);
        const size_t d = static_cast<size_t>(D), pp = 3 * static_cast<size_t>(p) * static_cast<size_t>(p);
        int attention_block = attention_block_, ffn_block = ffn_block_;
        while (vision_detail::buffer_floats(cfg_, N, attention_block, ffn_block) > ops.room()) {
            int& larger = static_cast<size_t>(attention_block) * n >= 2 * static_cast<size_t>(ffn_block) * f ? attention_block : ffn_block;
            if (larger <= vision_detail::kSmallestBlock) {
                err = "the picture needs " + std::to_string(vision_detail::buffer_floats(cfg_, N, attention_block, ffn_block) * 4 >> 20) +
                      " MiB of card memory, " + std::to_string(ops.room() * 4 >> 20) + " MiB are available";
                return false;
            }
            larger /= 2;
        }
        const size_t ar = std::min(n, static_cast<size_t>(attention_block));
        const size_t fr = std::min(n, static_cast<size_t>(ffn_block));
        const size_t half = static_cast<size_t>(hd / 2);
        if ((pp > h && !alloc(n * pp, patches, "patches")) || !alloc(n * h, x, "x") ||
            !alloc(n * h, norm, "norm") || !alloc(n * h, q, "q") ||
            !alloc(n * h, k, "k") || !alloc(n * h, v, "v") ||
            !alloc(n * half, cos, "rotary cos") || !alloc(n * half, sin, "rotary sin") ||
            !alloc(std::max(3 * h * f, vision_detail::largest_weight(cfg_)), weight, "weights") ||
            !alloc(std::max({ar * n, 2 * fr * f, (vision_detail::largest_weight(cfg_) + 1) / 2}), work, "work area")) return false;
        // Never needed together: the feed-forward's three weights and any other weight; attention scores, the feed-forward's
        // activations and the BF16 values of a weight on its way.
        ffn_w1 = weight;
        ffn_w3 = weight + h * f;
        ffn_w2 = weight + 2 * h * f;
        scores = staging = gate = work;
        up = work + fr * f;
        // the adapter's two [M, D] buffers: k and v are free after the last layer
        adapter_a = k;
        adapter_b = v;
        if (static_cast<size_t>(M) * d > n * h && (!alloc(static_cast<size_t>(M) * d, adapter_a, "adapter input") ||
                                                   !alloc(static_cast<size_t>(M) * d, adapter_b, "adapter output"))) return false;
        if (pp <= h) patches = q;

        std::vector<float> patches_host(n * pp);
        const int dh = nh * p, dw = nw * p;
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                const size_t patch = static_cast<size_t>(py * nw + px);
                for (int c = 0; c < 3; ++c) {
                    for (int ky = 0; ky < p; ++ky) {
                        for (int kx = 0; kx < p; ++kx) {
                            const size_t src = (static_cast<size_t>(c) * dh + py * p + ky) * dw + px * p + kx;
                            const size_t dst = patch * pp + (static_cast<size_t>(c * p + ky) * p + kx);
                            patches_host[dst] = chw[src];
                        }
                    }
                }
            }
        }
        if (!ops.upload(patches, patches_host.data(), patches_host.size(), err)) return false;

        std::vector<float> cos_host(n * half), sin_host(n * half);
        std::vector<double> freqs(half);
        for (size_t j = 0; j < half; ++j) freqs[j] = 1.0 / std::pow(cfg_.rope_theta, (2.0 * j) / hd);
        const size_t row_pairs = half / 2;
        for (int py = 0; py < nh; ++py) {
            for (int px = 0; px < nw; ++px) {
                const size_t row = static_cast<size_t>(py * nw + px);
                for (size_t j = 0; j < half; ++j) {
                    const double angle = j < row_pairs ? py * freqs[2 * j]
                                                       : px * freqs[2 * (j - row_pairs) + 1];
                    cos_host[row * half + j] = static_cast<float>(std::cos(angle));
                    sin_host[row * half + j] = static_cast<float>(std::sin(angle));
                }
            }
        }
        if (!ops.upload(cos, cos_host.data(), cos_host.size(), err) ||
            !ops.upload(sin, sin_host.data(), sin_host.size(), err)) return false;

        // A weight is read from its file when it is needed: 3.3 GB that would only wait in RAM for the next picture.  Windows keeps the file in
        // its cache as long as nobody else needs the memory, so later pictures do not read the disk.
        std::vector<uint16_t> file_weight(vision_detail::largest_weight(cfg_));
        auto get_weight_to = [&](const std::string& name, size_t count, float* dst) -> bool {
            const TensorLoc* loc = st_.find(name);
            if (!loc || count > file_weight.size()) {
                err = "missing tensor: " + name;
                return false;
            }
            if (!st_.read_into(*loc, file_weight.data(), count * sizeof(uint16_t), err)) {
                err = name + ": " + err;
                return false;
            }
            return ops.weight(dst, staging, file_weight.data(), count, err);
        };
        auto get_weight = [&](const std::string& name, size_t count) -> bool {
            return get_weight_to(name, count, weight);
        };
        auto op_failed = [&]() -> bool {
            if (err.empty()) err = "vision encoder operation failed";
            return false;
        };

        if (!get_weight("vision_encoder.patch_conv.weight", h * pp) ||
            !ops.linear(x, patches, weight, N, static_cast<int>(pp), H, false, err)) return op_failed();
        if (!get_weight("vision_encoder.ln_pre.weight", h) ||
            !ops.rmsnorm(x, x, weight, N, H, err)) return op_failed();

        for (int layer = 0; layer < cfg_.layers; ++layer) {
            const std::string L = "vision_encoder.transformer.layers." + std::to_string(layer) + ".";
            if (!get_weight(L + "attention_norm.weight", h) ||
                !ops.rmsnorm(norm, x, weight, N, H, err)) return op_failed();
            if (!get_weight(L + "attention.wq.weight", h * h) ||
                !ops.linear(q, norm, weight, N, H, H, false, err)) return op_failed();
            if (!get_weight(L + "attention.wk.weight", h * h) ||
                !ops.linear(k, norm, weight, N, H, H, false, err)) return op_failed();
            if (!get_weight(L + "attention.wv.weight", h * h) ||
                !ops.linear(v, norm, weight, N, H, H, false, err)) return op_failed();
            if (!ops.rotate(q, cos, sin, N, heads, hd, err) ||
                !ops.rotate(k, cos, sin, N, heads, hd, err)) return op_failed();
            for (int row0 = 0; row0 < N; row0 += attention_block) {
                const int nr = std::min(attention_block, N - row0);
                if (!ops.attention(norm, q, k, v, row0, nr, N, heads, hd, scores, err)) return op_failed();
            }
            if (!get_weight(L + "attention.wo.weight", h * h) ||
                !ops.linear(x, norm, weight, N, H, H, true, err)) return op_failed();

            if (!get_weight(L + "ffn_norm.weight", h) ||
                !ops.rmsnorm(norm, x, weight, N, H, err)) return op_failed();
            if (!get_weight_to(L + "feed_forward.w1.weight", f * h, ffn_w1) ||
                !get_weight_to(L + "feed_forward.w3.weight", f * h, ffn_w3) ||
                !get_weight_to(L + "feed_forward.w2.weight", h * f, ffn_w2)) return op_failed();
            for (int row0 = 0; row0 < N; row0 += ffn_block) {
                const int nr = std::min(ffn_block, N - row0);
                if (!ops.linear(gate, norm + static_cast<size_t>(row0) * h, ffn_w1, nr, H, F, false, err)) return op_failed();
                if (!ops.linear(up, norm + static_cast<size_t>(row0) * h, ffn_w3, nr, H, F, false, err)) return op_failed();
                if (!ops.silu_mul(gate, up, static_cast<size_t>(nr) * f, err)) return op_failed();
                if (!ops.linear(x + static_cast<size_t>(row0) * h, gate, ffn_w2, nr, F, H, true, err)) return op_failed();
            }
        }

        if (!get_weight("pre_mm_projector_norm.weight", h) ||
            !ops.rmsnorm(x, x, weight, N, H, err)) return op_failed();

        // The merger's channel-first unfold is easiest to express on the host.  q and norm are dead here and are reused.
        std::vector<float> x_host(std::max(n * h, static_cast<size_t>(M) * d)), cells_host(n * h);
        if (!ops.download(x_host.data(), x, n * h, err)) return op_failed();
        const int mh = nh / m, mw = nw / m;
        for (int my = 0; my < mh; ++my) {
            for (int mx = 0; mx < mw; ++mx) {
                const size_t cell = static_cast<size_t>(my * mw + mx);
                for (int dy = 0; dy < m; ++dy) {
                    for (int dx = 0; dx < m; ++dx) {
                        const size_t src_row = static_cast<size_t>(my * m + dy) * nw + mx * m + dx;
                        const size_t dst = cell * (m * m * h) + static_cast<size_t>(dy * m + dx);
                        for (int channel = 0; channel < H; ++channel) {
                            cells_host[dst + static_cast<size_t>(channel) * (m * m)] =
                                x_host[src_row * h + channel];
                        }
                    }
                }
            }
        }
        if (!ops.upload(q, cells_host.data(), cells_host.size(), err)) return op_failed();
        if (!get_weight("patch_merger.merging_layer.weight", h * (m * m * h)) ||
            !ops.linear(norm, q, weight, M, m * m * H, H, false, err)) return op_failed();
        if (!get_weight("vision_language_adapter.w_in.weight", d * h) ||
            !ops.linear(adapter_a, norm, weight, M, H, D, false, err)) return op_failed();
        if (!ops.gelu_tanh(adapter_a, static_cast<size_t>(M) * d, err)) return op_failed();
        if (!get_weight("vision_language_adapter.w_out.weight", d * d) ||
            !ops.linear(adapter_b, adapter_a, weight, M, D, D, false, err)) return op_failed();
        if (!ops.download(x_host.data(), adapter_b, static_cast<size_t>(M) * d, err)) return op_failed();

        out_bf16.resize(static_cast<size_t>(M) * d);
        if (out_f32) out_f32->resize(static_cast<size_t>(M) * d);
        for (size_t i = 0; i < out_bf16.size(); ++i) {
            const float value = x_host[i];
            if (!std::isfinite(value)) {
                err = "vision encoder produced a non-finite value";
                out_bf16.clear();
                if (out_f32) out_f32->clear();
                return false;
            }
            out_bf16[i] = nc_dq::f32_to_bf16_rn(value);
            if (out_f32) (*out_f32)[i] = value;
        }
        err.clear();
        completed = true;
        return true;
        } catch (const std::bad_alloc&) {
            err = "vision encoder host allocation failed";
            out_bf16.clear();
            if (out_f32) out_f32->clear();
            return false;
        }
    }

    // Reads every weight once and drops it: afterwards the file is in Windows' cache and the first picture need not wait for the disk.
    void read_ahead(const std::atomic<bool>& stop) const {
        std::vector<uint16_t> piece(vision_detail::largest_weight(cfg_));
        std::string err;
        for (const auto& spec : vision_detail::tensor_specs(cfg_)) {
            const TensorLoc* loc = st_.find(spec.first);
            if (stop.load() || !loc || !st_.read_into(*loc, piece.data(), vision_detail::elements(spec.second) * sizeof(uint16_t), err)) return;
        }
    }

private:
    friend class NcEngine;
    void close() {
        opened_ = false;
        st_.close();
    }

    NcVisionConfig cfg_;
    SafetensorsDir st_;
    bool opened_ = false;
    int attention_block_ = vision_detail::kAttentionBlock;
    int ffn_block_ = vision_detail::kFfnBlock;
};

}  // namespace strata::nemochonk
