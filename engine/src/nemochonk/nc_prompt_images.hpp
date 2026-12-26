// engine/src/nemochonk/nc_prompt_images.hpp - Picture blocks, cache identities and the small RAM row cache.
#pragma once

#include "nc_tekken.hpp"
#include "nc_vision_image.hpp"

#include <algorithm>
#include <cstdint>
#include <list>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

struct NcPromptImage {
    int first = 0;
    NcGrid grid;
    uint64_t hash = 0;
};

inline uint64_t nc_image_hash(const uint8_t* data, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= data[i];
        h *= 1099511628211ULL;
    }
    return h;
}

inline bool nc_find_prompt_images(const std::vector<int>& ids, std::vector<NcPromptImage>& out, std::string& err) {
    out.clear();
    size_t i = 0;
    while (i < ids.size()) {
        if (ids[i] == TekkenTokenizer::ID_IMG_BREAK || ids[i] == TekkenTokenizer::ID_IMG_END) {
            err = "picture " + std::to_string(out.size() + 1) + ": image marker without a row";
            return false;
        }
        if (ids[i] != TekkenTokenizer::ID_IMG) {
            ++i;
            continue;
        }
        const int number = static_cast<int>(out.size()) + 1;
        const int first = static_cast<int>(i);
        int rows = 0, cols = -1, row_len = 0;
        bool ended = false;
        while (i < ids.size()) {
            const int id = ids[i];
            if (id == TekkenTokenizer::ID_IMG) {
                ++row_len;
                ++i;
                continue;
            }
            if (id == TekkenTokenizer::ID_IMG_BREAK) {
                if (row_len == 0) {
                    err = "picture " + std::to_string(number) + ": [IMG_BREAK] without a row";
                    return false;
                }
                if (cols < 0) cols = row_len;
                else if (row_len != cols) {
                    err = "picture " + std::to_string(number) + ": rows have different lengths";
                    return false;
                }
                ++rows;
                row_len = 0;
                ++i;
                continue;
            }
            if (id == TekkenTokenizer::ID_IMG_END) {
                if (row_len == 0) {
                    err = "picture " + std::to_string(number) + ": [IMG_END] without a row";
                    return false;
                }
                if (cols < 0) cols = row_len;
                else if (row_len != cols) {
                    err = "picture " + std::to_string(number) + ": rows have different lengths";
                    return false;
                }
                ++rows;
                ++i;
                ended = true;
                break;
            }
            err = "picture " + std::to_string(number) + ": missing [IMG_END]";
            return false;
        }
        if (!ended || rows <= 0 || cols <= 0) {
            err = "picture " + std::to_string(number) + ": missing [IMG_END]";
            return false;
        }
        out.push_back({first, {rows, cols}, 0});
    }
    err.clear();
    return true;
}

inline bool nc_is_image_tag(int id) {
    return id >= (1 << 29) && id < (1 << 30);
}

inline int nc_image_tag(uint64_t hash, size_t index) {
    uint64_t z = hash + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(index + 1);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= z >> 31;
    return (1 << 29) | static_cast<int>(z & ((1ULL << 29) - 1));
}

inline std::vector<int> nc_cache_ids(const std::vector<int>& ids, const std::vector<NcPromptImage>& images) {
    std::vector<int> out = ids;
    for (const auto& image : images) {
        size_t index = 0;
        for (size_t i = static_cast<size_t>(image.first); i < ids.size(); ++i) {
            if (ids[i] == TekkenTokenizer::ID_IMG) {
                out[i] = nc_image_tag(image.hash, index++);
            } else if (ids[i] == TekkenTokenizer::ID_IMG_END) {
                break;
            }
        }
    }
    return out;
}

class NcImageCache {
public:
    explicit NcImageCache(size_t max_bytes = 1024ULL * 1024ULL * 1024ULL) : max_bytes_(max_bytes) {}

    bool get(uint64_t hash, std::shared_ptr<const std::vector<uint16_t>>& rows, NcGrid* grid = nullptr) {
        auto it = entries_.find(hash);
        if (it == entries_.end()) return false;
        if (it->second.lru != lru_.begin()) lru_.splice(lru_.begin(), lru_, it->second.lru);
        rows = it->second.rows;
        if (grid) *grid = it->second.grid;
        return true;
    }

    void put(uint64_t hash, std::shared_ptr<const std::vector<uint16_t>> rows, NcGrid grid = {}) {
        if (!rows) return;
        auto old = entries_.find(hash);
        if (old != entries_.end()) {
            bytes_ -= old->second.bytes;
            lru_.erase(old->second.lru);
            entries_.erase(old);
        }
        Entry entry;
        entry.rows = std::move(rows);
        entry.grid = grid;
        entry.bytes = entry.rows->size() * sizeof(uint16_t);
        const size_t added_bytes = entry.bytes;
        lru_.push_front(hash);
        entry.lru = lru_.begin();
        try {
            entries_.emplace(hash, std::move(entry));
        } catch (...) {
            lru_.pop_front();
            throw;
        }
        bytes_ += added_bytes;
        while (bytes_ > max_bytes_ && lru_.size() > 1) {
            const uint64_t oldest = lru_.back();
            auto it = entries_.find(oldest);
            if (it == entries_.end()) {
                lru_.pop_back();
                continue;
            }
            bytes_ -= it->second.bytes;
            lru_.erase(it->second.lru);
            entries_.erase(it);
        }
    }

    void clear() {
        entries_.clear();
        lru_.clear();
        bytes_ = 0;
    }

    size_t size() const { return entries_.size(); }
    size_t bytes() const { return bytes_; }

private:
    struct Entry {
        std::shared_ptr<const std::vector<uint16_t>> rows;
        NcGrid grid;
        size_t bytes = 0;
        std::list<uint64_t>::iterator lru;
    };
    size_t max_bytes_;
    std::list<uint64_t> lru_;
    std::unordered_map<uint64_t, Entry> entries_;
    size_t bytes_ = 0;
};

}  // namespace strata::nemochonk
