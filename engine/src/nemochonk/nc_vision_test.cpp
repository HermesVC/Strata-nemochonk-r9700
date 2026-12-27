// engine/src/nemochonk/nc_vision_test.cpp - CPU-only golden tests for the host vision path.
#define NC_VISION_TEST
#define NC_STB_IMPL
#include "nc_vision_host_ops.hpp"
#include "nc_prompt_images.hpp"
#include "nc_prefix_kv.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <system_error>
#include <vector>

using namespace strata::nemochonk;
namespace fs = std::filesystem;

static int failures = 0;

static void result(const std::string& name, bool ok, const std::string& detail = "") {
    std::printf("[%s] %s%s%s\n", ok ? "PASS" : "FAIL", name.c_str(), detail.empty() ? "" : ": ", detail.c_str());
    if (!ok) ++failures;
}

static std::vector<uint8_t> bytes(const fs::path& path) {
    std::ifstream f(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
}

static std::vector<float> floats(const fs::path& path) {
    const auto raw = bytes(path);
    std::vector<float> out(raw.size() / sizeof(float));
    if (!raw.empty()) std::memcpy(out.data(), raw.data(), raw.size());
    return out;
}

static double relative_error(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || b.empty()) return std::numeric_limits<double>::infinity();
    double d = 0.0, n = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += static_cast<double>(a[i] - b[i]) * (a[i] - b[i]);
        n += static_cast<double>(b[i]) * b[i];
    }
    return n == 0.0 ? std::sqrt(d) : std::sqrt(d / n);
}

static std::vector<int> picture_block(int rows, int cols) {
    std::vector<int> out;
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) out.push_back(TekkenTokenizer::ID_IMG);
        out.push_back(r + 1 == rows ? TekkenTokenizer::ID_IMG_END : TekkenTokenizer::ID_IMG_BREAK);
    }
    return out;
}

static void rewrite_header(const fs::path& source, const fs::path& destination,
                           const std::string& key, const std::string& kind) {
    const auto raw = bytes(source);
    if (raw.size() < 8) return;
    const uint64_t n = *reinterpret_cast<const uint64_t*>(raw.data());
    std::string header(reinterpret_cast<const char*>(raw.data() + 8), static_cast<size_t>(n));
    const size_t at = header.find(key);
    if (at == std::string::npos) return;
    if (kind == "missing") {
        header.replace(at, key.size(), key + "_removed");
    } else if (kind == "shape") {
        const size_t p = header.find("\"shape\": [", at);
        if (p != std::string::npos) {
            const size_t begin = p + 10;
            const size_t end = header.find(']', begin);
            if (end != std::string::npos && end > begin) header.replace(begin, end - begin, "31");
        }
    } else if (kind == "dtype") {
        const size_t p = header.find("\"dtype\": \"BF16\"", at);
        if (p != std::string::npos) header.replace(p, 15, "\"dtype\": \"F32\"");
    }
    std::ofstream f(destination, std::ios::binary | std::ios::trunc);
    const uint64_t new_n = header.size();
    f.write(reinterpret_cast<const char*>(&new_n), 8);
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    f.write(reinterpret_cast<const char*>(raw.data() + 8 + n), static_cast<std::streamsize>(raw.size() - 8 - n));
}

static void test_open_errors(const fs::path& golden, const fs::path& out) {
    const fs::path broken = out / "nc_vision_broken";
    fs::create_directories(broken);
    fs::copy_file(golden / "params.json", broken / "params.json", fs::copy_options::overwrite_existing);
    const std::string key = "vision_encoder.ln_pre.weight";
    for (const std::string kind : {"missing", "shape", "dtype"}) {
        rewrite_header(golden / "consolidated.safetensors", broken / "consolidated.safetensors", key, kind);
        NcVisionEncoder enc;
        std::string err;
        const bool ok = !enc.open(broken.string(), err);
        result("open " + kind + " tensor", ok && err.find(key) != std::string::npos, err);
    }
    const auto params_bytes = bytes(golden / "params.json");
    std::string params(params_bytes.begin(), params_bytes.end());
    const size_t bias = params.find("\"adapter_bias\": false");
    if (bias != std::string::npos) params.replace(bias, 20, "\"adapter_bias\": true");
    std::ofstream params_file(broken / "params.json", std::ios::binary | std::ios::trunc);
    params_file << params;
    params_file.close();
    NcVisionEncoder enc;
    std::string err;
    const bool ok = !enc.open(broken.string(), err);
    result("open unsupported config", ok && err.find("adapter_bias") != std::string::npos, err);
}

static void test_retry(const fs::path& golden, const fs::path& out) {
    const fs::path dir = out / "nc_vision_retry";
    fs::create_directories(dir);
    fs::copy_file(golden / "params.json", dir / "params.json", fs::copy_options::overwrite_existing);
    fs::copy_file(golden / "consolidated.safetensors", dir / "consolidated.safetensors", fs::copy_options::overwrite_existing);
    NcVisionEncoder enc;
    std::string err;
    if (!enc.open(dir.string(), err)) {
        result("weight read retry open", false, err);
        return;
    }
    const auto chw = floats(golden / "one_token.chw.f32");
    NcGrid grid{1, 1};
    fs::rename(dir / "consolidated.safetensors", dir / "consolidated.away");
    NcVisionHostOps ops;
    std::vector<uint16_t> out_rows;
    const bool failed = !enc.encode(chw, grid, ops, out_rows, err);
    result("weight read failure", failed && !err.empty(), err);
    fs::rename(dir / "consolidated.away", dir / "consolidated.safetensors");
    NcVisionHostOps ops2;
    std::vector<float> fp32;
    const bool ok = enc.encode(chw, grid, ops2, out_rows, err, &fp32);
    result("weight read retry succeeds", ok, err);
}

static void test_error_injection(const fs::path& golden) {
    struct NonFiniteOps final : NcVisionHostOps {
        bool gelu_tanh(float* x, size_t n, std::string& err) override {
            for (size_t i = 0; i < n; ++i) x[i] = std::numeric_limits<float>::quiet_NaN();
            err.clear();
            return true;
        }
    };
    struct FailAllocOps final : NcVisionHostOps {
        float* alloc(size_t, std::string& err) override {
            err = "injected allocation failure";
            return nullptr;
        }
    };
    NcVisionEncoder enc;
    std::string err;
    if (!enc.open(golden.string(), err)) {
        result("error injection open", false, err);
        return;
    }
    const auto chw = floats(golden / "one_token.chw.f32");
    std::vector<uint16_t> rows;
    NonFiniteOps nonfinite;
    const bool bad = !enc.encode(chw, {1, 1}, nonfinite, rows, err) &&
                     err.find("non-finite") != std::string::npos;
    result("non-finite output refused", bad, err);
    FailAllocOps fail;
    const bool alloc_bad = !enc.encode(chw, {1, 1}, fail, rows, err) &&
                           err.find("injected") != std::string::npos;
    result("allocation failure refused", alloc_bad, err);
    NcVisionHostOps good;
    std::vector<float> fp32;
    const bool retry = enc.encode(chw, {1, 1}, good, rows, err, &fp32);
    result("encode retry after operation failures", retry, err);
}

static void test_pictures() {
    const std::vector<int> one = picture_block(1, 2);
    std::vector<NcPromptImage> images;
    std::string err;
    result("prompt one picture", nc_find_prompt_images(one, images, err) && images.size() == 1 &&
           images[0].grid.rows == 1 && images[0].grid.cols == 2, err);
    auto two = picture_block(1, 1);
    const auto second = picture_block(2, 1);
    two.insert(two.end(), second.begin(), second.end());
    // The second block starts immediately after the first end marker.
    result("prompt adjacent pictures", nc_find_prompt_images(two, images, err) && images.size() == 2, err);
    const std::vector<std::vector<int>> malformed = {
        {10, 10, 12, 10, 13}, {10, 10}, {10, 12, 12, 13}, {13}, {12}
    };
    for (size_t i = 0; i < malformed.size(); ++i) {
        const bool bad = !nc_find_prompt_images(malformed[i], images, err) && err.find("picture 1") != std::string::npos;
        result("prompt malformed " + std::to_string(i + 1), bad, err);
    }
    const uint8_t a[] = {1, 2, 3}, b[] = {3, 2, 1};
    images.clear();
    nc_find_prompt_images(one, images, err);
    images[0].hash = nc_image_hash(a, sizeof(a));
    const auto tags = nc_cache_ids(one, images);
    bool tags_ok = nc_is_image_tag(tags[0]) && nc_is_image_tag(tags[1]) &&
                   !nc_is_image_tag(tags[2]) && tags == nc_cache_ids(one, images);
    images[0].hash = nc_image_hash(b, sizeof(b));
    const auto other = nc_cache_ids(one, images);
    tags_ok = tags_ok && tags[0] != other[0] && tags[1] != other[1];
    result("prompt cache tags", tags_ok);

    NcImageCache cache(4);
    auto row = [](uint16_t v) { return std::make_shared<const std::vector<uint16_t>>(1, v); };
    cache.put(1, row(1));
    cache.put(2, row(2));
    cache.put(3, row(3)); // evicts hash 1
    std::shared_ptr<const std::vector<uint16_t>> got;
    const bool first_evicted = !cache.get(1, got);
    cache.get(2, got);    // hash 2 becomes most recent; hash 3 is next out
    cache.put(4, row(4));
    const bool lru_ok = first_evicted && !cache.get(3, got) && cache.get(2, got) && cache.get(4, got);
    cache.put(9, std::make_shared<const std::vector<uint16_t>>(10, 9)); // larger than the whole cache: kept
    result("image cache LRU and oversized entry", lru_ok && cache.get(9, got) && cache.size() >= 1);

    struct CP { int pos = 0, mtp_pos = 0; std::vector<int> tokens, mtp_tokens; };
    std::vector<CP> checkpoints;
    NcPrefixKvTracker tracker;
    images.clear();
    nc_find_prompt_images(one, images, err);
    images[0].hash = nc_image_hash(a, sizeof(a));
    const auto same = nc_cache_ids(one, images);
    tracker.on_trunk_write(0, same.data(), static_cast<int>(same.size()), checkpoints);
    checkpoints.push_back({static_cast<int>(same.size()), 0, same, {}});
    images[0].hash = nc_image_hash(b, sizeof(b));
    const auto different = nc_cache_ids(one, images);
    result("conversation cache picture identity",
           tracker.find_best_checkpoint_idx(same.data(), static_cast<int>(same.size()), false, checkpoints) == 0 &&
           tracker.find_best_checkpoint_idx(different.data(), static_cast<int>(different.size()), false, checkpoints) == -1);
}

static void test_golden(const fs::path& golden) {
    NcVisionEncoder enc;
    std::string err;
    result("golden open", enc.open(golden.string(), err), err);
    if (!enc.is_open()) return;
    std::ifstream cases(golden / "cases.txt");
    std::string name;
    int rows, cols, dim;
    while (cases >> name >> rows >> cols >> dim) {
        const auto file = bytes(golden / (name + ".png"));
        std::vector<uint8_t> rgb;
        int w = 0, h = 0;
        const bool decoded = nc_decode_image(file.data(), file.size(), rgb, w, h, err);
        const NcGrid grid = nc_image_grid(w, h, enc.config());
        result(name + " decode/grid", decoded && grid.rows == rows && grid.cols == cols, err);
        if (!decoded) continue;
        std::string chw_err;
        const auto chw = nc_image_to_chw(rgb, w, h, grid, enc.config(), &chw_err);
        const auto expected_chw = floats(golden / (name + ".chw.f32"));
        double pixel_error = 0.0;
        if (chw.size() == expected_chw.size()) {
            for (size_t i = 0; i < chw.size(); ++i) pixel_error = std::max(pixel_error, static_cast<double>(std::abs(chw[i] - expected_chw[i])));
        } else pixel_error = std::numeric_limits<double>::infinity();
        result(name + " pixels", pixel_error <= 1e-4, std::to_string(pixel_error));

        NcVisionHostOps ops;
        std::vector<uint16_t> bf16;
        std::vector<float> fp32;
        const bool encoded = enc.encode(chw, grid, ops, bf16, err, &fp32);
        const auto expected = floats(golden / (name + ".emb.f32"));
        const double error = encoded ? relative_error(fp32, expected) : std::numeric_limits<double>::infinity();
        result(name + " embeddings", encoded && error <= 3e-5, err + " rel=" + std::to_string(error));
        const int N = grid.rows * enc.config().merge * grid.cols * enc.config().merge;
        result(name + " buffer size", ops.allocated_floats() == nc_vision_buffer_floats(enc.config(), N),
               std::to_string(ops.allocated_floats()));
        if (name == "both_shrink") {
            enc.set_blocks(4, 5);
            NcVisionHostOps small_ops;
            std::vector<uint16_t> small_bf16;
            std::vector<float> small_fp32;
            const bool small = enc.encode(chw, grid, small_ops, small_bf16, err, &small_fp32);
            result("smaller attention/ffn blocks", small && relative_error(small_fp32, fp32) <= 3e-5 &&
                   small_ops.allocated_floats() == nc_vision_buffer_floats_blocks(enc.config(), N, 4, 5), err);
            enc.set_blocks(vision_detail::kAttentionBlock, vision_detail::kFfnBlock);
        }
        if (name == "exact_half") {   // borrowed memory of a fixed size: smaller blocks, the same rows; too little of it is an error
            enc.set_blocks(1024, 1024);
            const size_t least = vision_detail::buffer_floats(enc.config(), N, vision_detail::kSmallestBlock, vision_detail::kSmallestBlock);
            for (const size_t limit : {nc_vision_buffer_floats(enc.config(), N) - 1, least, least - 1}) {
                NcVisionHostOps tight;
                tight.limit = limit;
                std::vector<uint16_t> rows16;
                std::vector<float> rows32;
                const bool ran = enc.encode(chw, grid, tight, rows16, err, &rows32);
                if (limit >= least) result("borrowed memory " + std::to_string(limit), ran && tight.allocated_floats() <= limit && relative_error(rows32, fp32) <= 3e-5, err);
                else result("too little borrowed memory", !ran && err.find("card memory") != std::string::npos, err);
            }
            enc.set_blocks(vision_detail::kAttentionBlock, vision_detail::kFfnBlock);
        }
    }
    const uint8_t garbage[] = {1, 2, 3, 4};
    std::vector<uint8_t> rgb;
    int w = 0, h = 0;
    result("decode garbage", !nc_decode_image(garbage, sizeof(garbage), rgb, w, h, err) && !err.empty(), err);
    result("decode empty", !nc_decode_image(nullptr, 0, rgb, w, h, err) && !err.empty(), err);
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: nc_vision_test GOLDEN_DIR\n");
        return 2;
    }
    const fs::path golden = argv[1];
    const fs::path out = fs::temp_directory_path() / "strata-nc-vision-host-test";
    std::error_code cleanup_err;
    fs::remove_all(out, cleanup_err);
    test_golden(golden);
    test_open_errors(golden, out);
    test_retry(golden, out);
    test_error_injection(golden);
    test_pictures();
    fs::remove_all(out, cleanup_err);
    result("temporary output cleanup", !fs::exists(out), cleanup_err ? cleanup_err.message() : "");
    std::printf("VISION HOST TESTS: %s (%d failures)\n", failures ? "FAIL" : "PASS", failures);
    return failures ? 1 : 0;
}
