// engine/src/nemochonk/nc_vision_image.hpp - Host-only picture decoding and Mistral image preprocessing.
#pragma once

#include "nc_config.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <string>
#include <vector>

#if defined(NC_STB_IMPL) && !defined(STB_IMAGE_IMPLEMENTATION)
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_FAILURE_STRINGS
#endif
#include "third_party/stb/stb_image.h"

namespace strata::nemochonk {

struct NcVisionConfig {
    int patch = 14;
    int merge = 2;
    int hidden = 2048;
    int ffn = 6144;
    int layers = 30;
    int heads = 16;
    int max_image = 1540;
    int out_dim = 3072;
    double rope_theta = 10000.0;
};

inline bool nc_read_vision_config(const std::string& dir, NcVisionConfig& cfg, std::string& err) {
    std::string text;
    const std::string path = dir + "/params.json";
    if (!detail::read_file_text(path, text)) {
        err = "cannot read vision params.json at " + path;
        return false;
    }

    NcVisionConfig next;
    std::string vision_json, parse_err;
    bool have_vision = false, have_dim = false;
    const bool top_ok = detail::walk_object(text, [&](const std::string& key, detail::JsonCursor& cur) -> bool {
        if (key == "dim") {
            double v = 0.0;
            if (!cur.parse_number(v) || !std::isfinite(v) || v != std::floor(v) ||
                v < static_cast<double>(std::numeric_limits<int>::min()) ||
                v > static_cast<double>(std::numeric_limits<int>::max())) {
                parse_err = "invalid dim in params.json";
                return false;
            }
            next.out_dim = static_cast<int>(v);
            have_dim = true;
            return true;
        }
        if (key == "vision_encoder") {
            if (!cur.extract_raw_object(vision_json)) {
                parse_err = "invalid vision_encoder in params.json";
                return false;
            }
            have_vision = true;
            return true;
        }
        return false;
    });
    if (!top_ok || !parse_err.empty()) {
        err = parse_err.empty() ? "failed to parse params.json" : parse_err;
        return false;
    }
    if (!have_dim) {
        err = "missing dim in params.json";
        return false;
    }
    if (!have_vision) {
        err = "missing vision_encoder in params.json";
        return false;
    }

    enum Seen : unsigned {
        PATCH = 1u << 0, MERGE = 1u << 1, HIDDEN = 1u << 2, FFN = 1u << 3,
        LAYERS = 1u << 4, HEADS = 1u << 5, MAX_IMAGE = 1u << 6, THETA = 1u << 7,
        PROJECTOR = 1u << 8, ADAPTER_BIAS = 1u << 9, PRE_NORM = 1u << 10, GELU = 1u << 11
    };
    unsigned seen = 0;
    const bool vision_ok = detail::walk_object(vision_json, [&](const std::string& key, detail::JsonCursor& cur) -> bool {
        auto integer = [&](unsigned bit, int& dst, const char* name) -> bool {
            double v = 0.0;
            if (!cur.parse_number(v) || !std::isfinite(v) || v != std::floor(v) ||
                v < static_cast<double>(std::numeric_limits<int>::min()) ||
                v > static_cast<double>(std::numeric_limits<int>::max())) {
                parse_err = std::string("invalid ") + name;
                return false;
            }
            dst = static_cast<int>(v);
            seen |= bit;
            return true;
        };
        if (key == "patch_size") return integer(PATCH, next.patch, "vision_encoder.patch_size");
        if (key == "spatial_merge_size") return integer(MERGE, next.merge, "vision_encoder.spatial_merge_size");
        if (key == "hidden_size") return integer(HIDDEN, next.hidden, "vision_encoder.hidden_size");
        if (key == "intermediate_size") return integer(FFN, next.ffn, "vision_encoder.intermediate_size");
        if (key == "num_hidden_layers") return integer(LAYERS, next.layers, "vision_encoder.num_hidden_layers");
        if (key == "num_attention_heads") return integer(HEADS, next.heads, "vision_encoder.num_attention_heads");
        if (key == "max_image_size") return integer(MAX_IMAGE, next.max_image, "vision_encoder.max_image_size");
        if (key == "rope_theta") {
            double v = 0.0;
            if (!cur.parse_number(v) || !std::isfinite(v) || v <= 0.0) {
                parse_err = "invalid vision_encoder.rope_theta";
                return false;
            }
            next.rope_theta = v;
            seen |= THETA;
            return true;
        }
        if (key == "mm_projector_id") {
            std::string v;
            if (!cur.parse_string(v)) {
                parse_err = "invalid vision_encoder.mm_projector_id";
                return false;
            }
            seen |= PROJECTOR;
            if (v != "patch_merge") {
                parse_err = "unsupported vision_encoder.mm_projector_id: " + v;
                return false;
            }
            return true;
        }
        if (key == "adapter_bias" || key == "add_pre_mm_projector_layer_norm" ||
            key == "projector_gelu_tanh_approximate") {
            bool v = false;
            if (!cur.parse_bool(v)) {
                parse_err = "invalid vision_encoder." + key;
                return false;
            }
            if (key == "adapter_bias") {
                seen |= ADAPTER_BIAS;
                if (v) {
                    parse_err = "unsupported vision_encoder.adapter_bias=true";
                    return false;
                }
            } else if (key == "add_pre_mm_projector_layer_norm") {
                seen |= PRE_NORM;
                if (!v) {
                    parse_err = "unsupported vision_encoder.add_pre_mm_projector_layer_norm=false";
                    return false;
                }
            } else {
                seen |= GELU;
                if (!v) {
                    parse_err = "unsupported vision_encoder.projector_gelu_tanh_approximate=false";
                    return false;
                }
            }
            return true;
        }
        return false;
    });
    if (!vision_ok || !parse_err.empty()) {
        err = parse_err.empty() ? "failed to parse vision_encoder in params.json" : parse_err;
        return false;
    }
    const unsigned required = PATCH | MERGE | HIDDEN | FFN | LAYERS | HEADS | MAX_IMAGE | THETA |
                              PROJECTOR | ADAPTER_BIAS | PRE_NORM | GELU;
    if ((seen & required) != required) {
        const char* names[] = {"patch_size", "spatial_merge_size", "hidden_size", "intermediate_size",
                               "num_hidden_layers", "num_attention_heads", "max_image_size", "rope_theta",
                               "mm_projector_id", "adapter_bias", "add_pre_mm_projector_layer_norm",
                               "projector_gelu_tanh_approximate"};
        for (unsigned i = 0; i < 12; ++i) {
            if (!(seen & (1u << i))) {
                err = std::string("missing vision_encoder.") + names[i];
                return false;
            }
        }
    }
    if (next.patch <= 0 || next.merge <= 0 || next.hidden <= 0 || next.ffn <= 0 || next.layers < 0 ||
        next.heads <= 0 || next.max_image <= 0 || next.out_dim <= 0 ||
        next.patch > std::numeric_limits<int>::max() / next.merge) {
        err = "invalid vision_encoder dimensions in params.json";
        return false;
    }
    if (next.hidden % next.heads != 0) {
        err = "vision_encoder.hidden_size is not divisible by num_attention_heads";
        return false;
    }
    if ((next.hidden / next.heads) % 4 != 0) {
        err = "vision_encoder head size is not divisible by 4";
        return false;
    }
    cfg = next;
    err.clear();
    return true;
}

struct NcGrid { int rows = 0, cols = 0; };

inline int nc_round_even(double x) {
    const double lo = std::floor(x);
    const double hi = std::ceil(x);
    const double fraction = x - lo;
    if (fraction < 0.5) return static_cast<int>(lo);
    if (fraction > 0.5) return static_cast<int>(hi);
    return static_cast<int>((static_cast<long long>(lo) & 1LL) ? hi : lo);
}

inline NcGrid nc_image_grid(int w, int h, const NcVisionConfig& cfg) {
    if (w <= 0 || h <= 0 || cfg.max_image <= 0 || cfg.patch <= 0 || cfg.merge <= 0) return {};
    const double ratio = std::max(static_cast<double>(h) / cfg.max_image,
                                  static_cast<double>(w) / cfg.max_image);
    if (ratio > 1.0) {
        w = std::max(nc_round_even(w / ratio), 1);
        h = std::max(nc_round_even(h / ratio), 1);
    }
    const int64_t unit64 = static_cast<int64_t>(cfg.patch) * cfg.merge;
    if (unit64 <= 0 || unit64 > std::numeric_limits<int>::max()) return {};
    const int unit = static_cast<int>(unit64);
    return {(h - 1) / unit + 1, (w - 1) / unit + 1};
}

inline bool nc_decode_image(const uint8_t* file, size_t n, std::vector<uint8_t>& rgb, int& w, int& h,
                            std::string& err) {
    rgb.clear();
    w = h = 0;
    if (!file || n == 0) {
        err = "empty image file";
        return false;
    }
    if (n > static_cast<size_t>(std::numeric_limits<int>::max())) {
        err = "image file is too large for stb_image";
        return false;
    }
    int channels = 0;
    if (!stbi_info_from_memory(file, static_cast<int>(n), &w, &h, &channels)) {
        err = "image decode failed: not a supported image";
        w = h = 0;
        return false;
    }
    const uint64_t pixels = static_cast<uint64_t>(w) * static_cast<uint64_t>(h);
    if (w <= 0 || h <= 0 || pixels > 100000000ULL) {
        err = "image has more than 100 million pixels";
        w = h = 0;
        return false;
    }
    int decoded_w = 0, decoded_h = 0, decoded_channels = 0;
    uint8_t* decoded = stbi_load_from_memory(file, static_cast<int>(n), &decoded_w, &decoded_h,
                                             &decoded_channels, 4);
    if (!decoded || decoded_w != w || decoded_h != h) {
        if (decoded) stbi_image_free(decoded);
        err = "image decode failed";
        w = h = 0;
        return false;
    }
    try {
    rgb.resize(static_cast<size_t>(w) * static_cast<size_t>(h) * 3);
    for (size_t i = 0; i < static_cast<size_t>(w) * static_cast<size_t>(h); ++i) {
        const uint8_t* p = decoded + i * 4;
        if (channels == 3) {
            rgb[i * 3 + 0] = p[0];
            rgb[i * 3 + 1] = p[1];
            rgb[i * 3 + 2] = p[2];
        } else {
            for (int c = 0; c < 3; ++c) {
                const uint32_t a = p[3];
                const uint32_t t = static_cast<uint32_t>(p[c]) * a + 255u * (255u - a) + 128u;
                rgb[i * 3 + c] = static_cast<uint8_t>(((t >> 8) + t) >> 8);
            }
        }
    }
    } catch (const std::bad_alloc&) {
        stbi_image_free(decoded);
        rgb.clear();
        w = h = 0;
        err = "image decoding allocation failed";
        return false;
    }
    stbi_image_free(decoded);
    err.clear();
    return true;
}

namespace vision_detail {

struct AxisEntry { int index; double weight; };
using AxisTable = std::vector<std::vector<AxisEntry>>;

inline AxisTable make_axis(int n, int d, bool linear) {
    AxisTable table(static_cast<size_t>(d));
    if (linear) {
        const double inv = static_cast<double>(d) / n;
        const double scale = 1.0 / inv;
        for (int dx = 0; dx < d; ++dx) {
            int s = static_cast<int>(std::floor(dx * scale));
            float f32 = static_cast<float>((dx + 1) - (s + 1) * inv);
            double f = f32 <= 0.0f ? 0.0 : static_cast<double>(f32) - std::floor(static_cast<double>(f32));
            if (s < 0) { s = 0; f = 0.0; }
            if (s >= n - 1) { s = n - 1; f = 0.0; }
            table[dx].push_back({s, 1.0 - f});
            if (f != 0.0 && s + 1 < n) table[dx].push_back({s + 1, f});
        }
        return table;
    }

    const double scale = static_cast<double>(n) / d;
    for (int dx = 0; dx < d; ++dx) {
        const double f1 = dx * scale;
        const double f2 = f1 + scale;
        const double cell = std::min(scale, n - f1);
        int s1 = static_cast<int>(std::ceil(f1));
        int s2 = static_cast<int>(std::floor(f2));
        s2 = std::min(s2, n - 1);
        s1 = std::min(s1, s2);
        auto add = [&](int index, double weight) {
            if (index >= 0 && index < n && weight != 0.0) table[dx].push_back({index, weight});
        };
        if (s1 - f1 > 1e-3) add(s1 - 1, (s1 - f1) / cell);
        for (int s = s1; s < s2; ++s) add(s, 1.0 / cell);
        if (f2 - s2 > 1e-3) add(s2, std::min(std::min(f2 - s2, 1.0), cell) / cell);
    }
    return table;
}

}  // namespace vision_detail

inline std::vector<float> nc_image_to_chw(const std::vector<uint8_t>& rgb, int w, int h, NcGrid grid,
                                          const NcVisionConfig& cfg, std::string* error = nullptr) {
    std::vector<float> out;
    auto fail = [&](const std::string& message) {
        if (error) *error = message;
        out.clear();
        return out;
    };
    try {
    const int64_t unit64 = static_cast<int64_t>(cfg.patch) * cfg.merge;
    if (unit64 <= 0 || unit64 > std::numeric_limits<int>::max()) return fail("invalid patch/merge dimensions");
    const int unit = static_cast<int>(unit64);
    if (w <= 0 || h <= 0 || grid.rows <= 0 || grid.cols <= 0 || unit <= 0 ||
        rgb.size() != static_cast<size_t>(w) * static_cast<size_t>(h) * 3) {
        return fail("invalid RGB image or grid");
    }
    const int64_t dw64 = static_cast<int64_t>(grid.cols) * unit;
    const int64_t dh64 = static_cast<int64_t>(grid.rows) * unit;
    if (dw64 <= 0 || dh64 <= 0 || dw64 > std::numeric_limits<int>::max() ||
        dh64 > std::numeric_limits<int>::max()) return fail("invalid resized image dimensions");
    const int dw = static_cast<int>(dw64), dh = static_cast<int>(dh64);
    const size_t plane = static_cast<size_t>(dh) * dw;
    out.resize(static_cast<size_t>(3) * plane);
    if (w == dw && h == dh) {
        static constexpr double mean[3] = {0.48145466, 0.4578275, 0.40821073};
        static constexpr double stdv[3] = {0.26862954, 0.26130258, 0.27577711};
        for (int c = 0; c < 3; ++c) {
            for (int y = 0; y < dh; ++y) {
                for (int x = 0; x < dw; ++x) {
                    const double v = rgb[(static_cast<size_t>(y) * w + x) * 3 + c] / 255.0;
                    out[(static_cast<size_t>(c) * dh + y) * dw + x] =
                        static_cast<float>((v - mean[c]) / stdv[c]);
                }
            }
        }
        if (error) error->clear();
        return out;
    }

    // OpenCV uses the area table only when neither axis grows; one growing axis selects two-tap tables for both.
    const bool linear = !(w >= dw && h >= dh);
    const auto yt = vision_detail::make_axis(h, dh, linear);
    const auto xt = vision_detail::make_axis(w, dw, linear);
    std::vector<double> vertical(static_cast<size_t>(dh) * w * 3, 0.0);
    for (int y = 0; y < dh; ++y) {
        for (const auto& ye : yt[y]) {
            for (int x = 0; x < w; ++x) {
                for (int c = 0; c < 3; ++c) {
                    vertical[(static_cast<size_t>(y) * w + x) * 3 + c] +=
                        ye.weight * rgb[(static_cast<size_t>(ye.index) * w + x) * 3 + c];
                }
            }
        }
    }
    std::vector<double> resized(static_cast<size_t>(dh) * dw * 3, 0.0);
    for (int y = 0; y < dh; ++y) {
        for (int x = 0; x < dw; ++x) {
            for (const auto& xe : xt[x]) {
                for (int c = 0; c < 3; ++c) {
                    resized[(static_cast<size_t>(y) * dw + x) * 3 + c] +=
                        xe.weight * vertical[(static_cast<size_t>(y) * w + xe.index) * 3 + c];
                }
            }
        }
    }
    static constexpr double mean[3] = {0.48145466, 0.4578275, 0.40821073};
    static constexpr double stdv[3] = {0.26862954, 0.26130258, 0.27577711};
    for (int c = 0; c < 3; ++c) {
        for (int y = 0; y < dh; ++y) {
            for (int x = 0; x < dw; ++x) {
                const double v = resized[(static_cast<size_t>(y) * dw + x) * 3 + c] / 255.0;
                out[(static_cast<size_t>(c) * dh + y) * dw + x] = static_cast<float>((v - mean[c]) / stdv[c]);
            }
        }
    }
    if (error) error->clear();
    return out;
    } catch (const std::bad_alloc&) {
        return fail("image preprocessing allocation failed");
    }
}

}  // namespace strata::nemochonk
