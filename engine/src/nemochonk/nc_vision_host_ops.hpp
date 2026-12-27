// engine/src/nemochonk/nc_vision_host_ops.hpp - Plain-loop reference operations for host tests.
#pragma once

#include "nc_vision_encoder.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <limits>
#include <string>
#include <vector>

namespace strata::nemochonk {

class NcVisionHostOps : public NcVisionOps {
public:
    NcVisionHostOps() = default;
    ~NcVisionHostOps() override {
        for (float* p : allocations_) delete[] p;
    }
    NcVisionHostOps(const NcVisionHostOps&) = delete;
    NcVisionHostOps& operator=(const NcVisionHostOps&) = delete;

    size_t room() const override { return limit - std::min(limit, allocated_floats_); }
    size_t limit = std::numeric_limits<size_t>::max();   // floats alloc may hand out

    float* alloc(size_t floats, std::string& err) override {
        if (floats == 0) {
            err = "zero-sized vision allocation";
            return nullptr;
        }
        try {
            allocations_.push_back(nullptr);
        } catch (const std::bad_alloc&) {
            err = "host vision allocation tracking failed";
            return nullptr;
        }
        float* p = new (std::nothrow) float[floats];
        if (!p) {
            allocations_.pop_back();
            err = "host vision allocation failed";
            return nullptr;
        }
        allocations_.back() = p;
        allocated_floats_ += floats;
        return p;
    }

    bool upload(float* dst, const float* src, size_t n, std::string& err) override {
        if ((!dst && n) || (!src && n)) {
            err = "null host vision upload";
            return false;
        }
        if (n) std::memcpy(dst, src, n * sizeof(float));
        err.clear();
        return true;
    }

    bool download(float* dst, const float* src, size_t n, std::string& err) override {
        return upload(dst, src, n, err);
    }

    bool weight(float* dst, float*, const uint16_t* bf16, size_t n, std::string& err) override {
        if ((!dst && n) || (!bf16 && n)) {
            err = "null host vision weight";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const uint32_t bits = static_cast<uint32_t>(bf16[i]) << 16;
            std::memcpy(dst + i, &bits, sizeof(float));
        }
        err.clear();
        return true;
    }

    bool rmsnorm(float* dst, const float* src, const float* w, int rows, int dim, std::string& err) override {
        if (rows < 0 || dim <= 0 || (rows && (!dst || !src || !w))) {
            err = "invalid host RMSNorm arguments";
            return false;
        }
        for (int r = 0; r < rows; ++r) {
            const float* row = src + static_cast<size_t>(r) * dim;
            float* out = dst + static_cast<size_t>(r) * dim;
            float sum = 0.0f;
            for (int c = 0; c < dim; ++c) sum += row[c] * row[c];
            const float inv = 1.0f / std::sqrt(sum / dim + 1e-5f);
            for (int c = 0; c < dim; ++c) out[c] = row[c] * inv * w[c];
        }
        err.clear();
        return true;
    }

    bool linear(float* dst, const float* src, const float* w, int rows, int in, int out, bool add,
                std::string& err) override {
        if (rows < 0 || in <= 0 || out <= 0 || (rows && (!dst || !src || !w))) {
            err = "invalid host linear arguments";
            return false;
        }
        for (int r = 0; r < rows; ++r) {
            const float* input = src + static_cast<size_t>(r) * in;
            float* output = dst + static_cast<size_t>(r) * out;
            std::vector<float> temporary;
            if (dst == src) {
                temporary.resize(out);
                std::memcpy(temporary.data(), output, out * sizeof(float));
                output = temporary.data();
            }
            for (int o = 0; o < out; ++o) {
                float sum = add ? output[o] : 0.0f;
                const float* wr = w + static_cast<size_t>(o) * in;
                for (int i = 0; i < in; ++i) sum += input[i] * wr[i];
                output[o] = sum;
            }
            if (dst == src) std::memcpy(dst + static_cast<size_t>(r) * out, temporary.data(), out * sizeof(float));
        }
        err.clear();
        return true;
    }

    bool rotate(float* x, const float* cos, const float* sin, int rows, int heads, int hd,
                std::string& err) override {
        if (rows < 0 || heads <= 0 || hd <= 0 || hd % 2 || (rows && (!x || !cos || !sin))) {
            err = "invalid host rotary arguments";
            return false;
        }
        const int half = hd / 2;
        for (int r = 0; r < rows; ++r) {
            for (int head = 0; head < heads; ++head) {
                float* row = x + (static_cast<size_t>(r) * heads + head) * hd;
                const float* cr = cos + static_cast<size_t>(r) * half;
                const float* sr = sin + static_cast<size_t>(r) * half;
                for (int j = 0; j < half; ++j) {
                    const float a = row[2 * j], b = row[2 * j + 1];
                    const float c = cr[j], s = sr[j];
                    row[2 * j] = a * c - b * s;
                    row[2 * j + 1] = a * s + b * c;
                }
            }
        }
        err.clear();
        return true;
    }

    bool attention(float* out, const float* q, const float* k, const float* v, int row0, int nrows,
                   int N, int heads, int hd, float* scores, std::string& err) override {
        if (row0 < 0 || nrows < 0 || N <= 0 || row0 + nrows > N || heads <= 0 || hd <= 0 ||
            (nrows && (!out || !q || !k || !v || !scores))) {
            err = "invalid host attention arguments";
            return false;
        }
        const float scale = 1.0f / std::sqrt(static_cast<float>(hd));
        for (int local = 0; local < nrows; ++local) {
            const int row = row0 + local;
            float* score_row = scores + static_cast<size_t>(local) * N;
            for (int head = 0; head < heads; ++head) {
                const float* qr = q + (static_cast<size_t>(row) * heads + head) * hd;
                float maximum = -std::numeric_limits<float>::infinity();
                for (int key = 0; key < N; ++key) {
                    const float* kr = k + (static_cast<size_t>(key) * heads + head) * hd;
                    float dot = 0.0f;
                    for (int d = 0; d < hd; ++d) dot += qr[d] * kr[d];
                    const float value = dot * scale;
                    score_row[key] = value;
                    maximum = std::max(maximum, value);
                }
                float sum = 0.0f;
                for (int key = 0; key < N; ++key) {
                    const float e = std::exp(score_row[key] - maximum);
                    score_row[key] = e;
                    sum += e;
                }
                for (int d = 0; d < hd; ++d) {
                    float value = 0.0f;
                    for (int key = 0; key < N; ++key) {
                        const float* vr = v + (static_cast<size_t>(key) * heads + head) * hd;
                        value += score_row[key] * vr[d];
                    }
                    out[(static_cast<size_t>(row) * heads + head) * hd + d] = value / sum;
                }
            }
        }
        err.clear();
        return true;
    }

    bool silu_mul(float* gate, const float* up, size_t n, std::string& err) override {
        if (n && (!gate || !up)) {
            err = "null host SiLU arguments";
            return false;
        }
        for (size_t i = 0; i < n; ++i) {
            const float g = gate[i], u = up[i];
            const float sigmoid = g >= 0.0f ? 1.0f / (1.0f + std::exp(-g)) : std::exp(g) / (1.0f + std::exp(g));
            gate[i] = g * sigmoid * u;
        }
        err.clear();
        return true;
    }

    bool gelu_tanh(float* x, size_t n, std::string& err) override {
        if (n && !x) {
            err = "null host GELU arguments";
            return false;
        }
        const float constant = std::sqrt(2.0f / 3.14159265358979323846f);
        for (size_t i = 0; i < n; ++i) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + std::tanh(constant * (v + 0.044715f * v * v * v)));
        }
        err.clear();
        return true;
    }

    size_t allocated_floats() const { return allocated_floats_; }

private:
    std::vector<float*> allocations_;
    size_t allocated_floats_ = 0;
};

}  // namespace strata::nemochonk
