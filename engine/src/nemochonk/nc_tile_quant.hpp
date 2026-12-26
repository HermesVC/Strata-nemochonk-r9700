// engine/src/nemochonk/nc_tile_quant.hpp - GGUF weights laid out for RDNA4's matrix cores (nc_tile_kernels.cu).
//
// The same bits in the same number of bytes, in another order.  A GGUF row is a chain of 256-weight blocks (98 or 110 bytes for the IQ3
// types: unaligned, codes, signs and scales mixed).  A wave of the kernels multiplies 16 rows at a time and reads them 16 columns a step,
// 8 columns per lane, so a matrix is stored as records of 16 rows x 256 columns, one after the other along the row, then the next 16 rows:
//
//   lane part   [32 lanes][16 bytes], one or more times: the lane's codes, then its signs; lane l = row l & 15, columns 8 (l >> 4) .. + 7 of every step
//   row part    [16 rows][2 .. 16 bytes]: the block scales
//
// so every load of a wave is one contiguous piece.  nc_tq_pack writes it from GGUF blocks; nc_tq_unpack_f32 decodes a record the way the
// kernels do (unit tests and NC_CHECK_TILE_WEIGHTS=1 compare it with the GGUF decoder, value for value).
#pragma once

#include "nc_gguf.hpp"

#include <cstdint>
#include <cstring>

namespace strata::nemochonk {

constexpr int kTqRows = 16, kTqCols = 256, kTqLanes = 32, kTqSteps = 16;

inline bool nc_tq_type_ok(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::IQ2_XXS: case NcQuantType::IQ2_S: case NcQuantType::IQ3_XXS: case NcQuantType::IQ3_S:
        case NcQuantType::IQ4_XS: case NcQuantType::Q4_K: case NcQuantType::Q8_0: case NcQuantType::BF16: return true;
        default: return false;
    }
}
inline bool nc_tq_fits(NcQuantType qt, int N, int K) noexcept {
    return nc_tq_type_ok(qt) && N > 0 && K > 0 && N % kTqRows == 0 && K % kTqCols == 0;
}
// 16 x the GGUF block's bytes (constexpr: the kernels use it)
constexpr uint32_t nc_tq_record_bytes(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::IQ2_XXS: return 16 * 66;
        case NcQuantType::IQ2_S:   return 16 * 82;
        case NcQuantType::IQ3_XXS: return 16 * 98;
        case NcQuantType::IQ3_S:   return 16 * 110;
        case NcQuantType::IQ4_XS:  return 16 * 136;
        case NcQuantType::Q4_K:    return 16 * 144;
        case NcQuantType::Q8_0:    return 16 * 272;
        case NcQuantType::BF16:    return 16 * 512;
        default:                   return 0;
    }
}

namespace tq {

// Offsets of a record's parts, bytes.  Codes start at 0.
struct Parts { uint32_t sign, high, scale; };
constexpr uint32_t kLanePart = kTqLanes * 16;
constexpr Parts parts(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::IQ2_XXS: return {1 * kLanePart, 0, 2 * kLanePart};                                 // + 16 x 2: d
        case NcQuantType::IQ2_S:   return {1 * kLanePart, 2 * kLanePart, 2 * kLanePart + 128};               // + 16 x 8: scales, + 16 x 2: d
        case NcQuantType::IQ3_XXS: return {2 * kLanePart, 0, 3 * kLanePart};                                 // + 16 x 2: d
        case NcQuantType::IQ3_S:   return {2 * kLanePart, 3 * kLanePart, 3 * kLanePart + 128};               // + 16 x 4: scales, + 16 x 2: d
        case NcQuantType::IQ4_XS:  return {0, 0, 4 * kLanePart};                                             // + 16 x 8: scales and d
        case NcQuantType::Q4_K:    return {0, 0, 4 * kLanePart};                                             // + 16 x 16: scales, mins, d, dmin
        case NcQuantType::Q8_0:    return {0, 0, 8 * kLanePart};                                             // + 16 x 16: d per 32
        default:                   return {0, 0, 0};
    }
}

inline uint32_t* words(uint8_t* rec, uint32_t off) noexcept { return reinterpret_cast<uint32_t*>(rec + off); }
inline const uint32_t* words(const uint8_t* rec, uint32_t off) noexcept { return reinterpret_cast<const uint32_t*>(rec + off); }
inline uint16_t* d_at(uint8_t* rec, uint32_t off, int row) noexcept { return reinterpret_cast<uint16_t*>(rec + off) + row; }

// The signs of a lane, 4 words S: weight 2 j of step k in bit 15 - k of S[j], weight 2 j + 1 in bit 31 - k, so that (S[j] << k) & 0x80008000
// are the sign bits of two BF16 values.
struct SignSpread {
    uint32_t w[256][4];
    constexpr SignSpread() : w() {
        for (int b = 0; b < 256; ++b)
            for (int j = 0; j < 4; ++j) w[b][j] = (((uint32_t)b >> (2 * j)) & 1u) << 15 | (((uint32_t)b >> (2 * j + 1)) & 1u) << 31;
    }
};
inline constexpr SignSpread kSignSpread{};
inline void put_signs(uint32_t* s, int step, uint8_t bits) noexcept {
    for (int j = 0; j < 4; ++j) s[j] |= kSignSpread.w[bits][j] >> step;
}
// IQ2_XXS / IQ3_XXS store 7 of 8 signs (the 8th makes their number even) and one 4-bit scale per 32 weights: 112 sign bits and the scales of
// 4 of the 8 blocks fill a lane's 4 words exactly - the scales take the place of weight 7's signs.
inline void pack_xxs_signs(uint8_t* rec, uint32_t off, int row, const uint8_t* aux, int aux_stride) noexcept {
    for (int half = 0; half < 2; ++half) {
        uint32_t s[4] = {0, 0, 0, 0}, sc = 0;
        for (int step = 0; step < kTqSteps; ++step) {
            const uint32_t a = nc_dq::rd_u32(aux + (step >> 1) * aux_stride);
            put_signs(s, step, (uint8_t)((a >> (7 * (2 * (step & 1) + half))) & 127u));
        }
        for (int b = 0; b < 4; ++b) sc |= (nc_dq::rd_u32(aux + (4 * half + b) * aux_stride) >> 28) << (16 + 4 * b);
        s[3] |= sc;
        std::memcpy(rec + off + (size_t)(half * 16 + row) * 16, s, 16);
    }
}
inline void pack_signs(uint8_t* rec, uint32_t off, int row, const uint8_t* signs) noexcept {
    for (int half = 0; half < 2; ++half) {
        uint32_t s[4] = {0, 0, 0, 0};
        for (int step = 0; step < kTqSteps; ++step) put_signs(s, step, signs[2 * step + half]);
        std::memcpy(rec + off + (size_t)(half * 16 + row) * 16, s, 16);
    }
}
// Six-bit scales, a row's words: eight fields, five to a word; the eighth is cut into the words' two spare bits.
inline uint32_t f6(uint32_t v, int i) noexcept { return (v & 63u) << (6 * i); }

// One row (a 256-weight stretch of it) into its record.  rec must be zero before the first row.
inline void pack_row(NcQuantType qt, const uint8_t* p, uint8_t* rec, int row) noexcept {
    const Parts at = parts(qt);
    auto lane16 = [&](int part, int half) { return rec + (size_t)part * kLanePart + (size_t)(half * 16 + row) * 16; };
    switch (qt) {
        case NcQuantType::IQ3_XXS:
        case NcQuantType::IQ3_S: {   // 64 indices of 4 weights: a lane takes two per step
            const uint8_t* qs = p + 2;
            for (int half = 0; half < 2; ++half)
                for (int step = 0; step < kTqSteps; ++step)
                    std::memcpy(lane16(step >> 3, half) + 2 * (step & 7), qs + 4 * step + 2 * half, 2);
            if (qt == NcQuantType::IQ3_XXS) {
                pack_xxs_signs(rec, at.sign, row, p + 66, 4);
                std::memcpy(d_at(rec, at.scale, row), p, 2);
                break;
            }
            const uint8_t* qh = p + 66;
            for (int half = 0; half < 2; ++half) {
                uint32_t h = 0;   // the ninth bits: index i of step k at 2 k + i
                for (int step = 0; step < kTqSteps; ++step) h |= (uint32_t)((qh[step >> 1] >> (4 * (step & 1) + 2 * half)) & 3u) << (2 * step);
                words(rec, at.high)[half * 16 + row] = h;
            }
            pack_signs(rec, at.sign, row, p + 74);
            std::memcpy(words(rec, at.scale) + row, p + 106, 4);
            std::memcpy(d_at(rec, at.scale + 64, row), p, 2);
            break;
        }
        case NcQuantType::IQ2_XXS:
            for (int half = 0; half < 2; ++half)
                for (int step = 0; step < kTqSteps; ++step) lane16(0, half)[step] = p[2 + 8 * (step >> 1) + 2 * (step & 1) + half];
            pack_xxs_signs(rec, at.sign, row, p + 6, 8);
            std::memcpy(d_at(rec, at.scale, row), p, 2);
            break;
        case NcQuantType::IQ2_S: {
            const uint8_t *qs = p + 2, *qh = p + 66;
            for (int half = 0; half < 2; ++half) {
                uint32_t h = 0;   // the bits above the byte: step k at 2 k
                for (int step = 0; step < kTqSteps; ++step) {
                    lane16(0, half)[step] = qs[2 * step + half];
                    h |= (uint32_t)((qh[step >> 1] >> (4 * (step & 1) + 2 * half)) & 3u) << (2 * step);
                }
                words(rec, at.high)[half * 16 + row] = h;
            }
            pack_signs(rec, at.sign, row, p + 34);
            std::memcpy(words(rec, at.scale) + 2 * row, p + 74, 8);
            std::memcpy(d_at(rec, at.scale + 128, row), p, 2);
            break;
        }
        case NcQuantType::IQ4_XS:
        case NcQuantType::Q4_K: {   // a block's 32 weights are 32 low or high nibbles of 16 (IQ4_XS) or 32 (Q4_K) bytes
            const bool xs = qt == NcQuantType::IQ4_XS;
            const uint8_t* qs = p + (xs ? 8 : 16);
            auto code = [&](int c) -> uint32_t {
                const uint8_t b = xs ? qs[(c >> 5) * 16 + (c & 15)] : qs[(c >> 6) * 32 + (c & 31)];
                return (xs ? (c & 16) : (c & 32)) ? b >> 4 : b & 15u;
            };
            for (int half = 0; half < 2; ++half)
                for (int step = 0; step < kTqSteps; ++step) {
                    uint32_t w = 0;
                    for (int j = 0; j < 8; ++j) w |= code(16 * step + 8 * half + j) << (4 * j);
                    std::memcpy(lane16(step >> 2, half) + 4 * (step & 3), &w, 4);
                }
            if (xs) {
                const uint32_t sh = nc_dq::rd_u16(p + 2);
                uint32_t ls[8], w[2];
                for (int b = 0; b < 8; ++b) ls[b] = ((p[4 + (b >> 1)] >> (4 * (b & 1))) & 15u) | (((sh >> (2 * b)) & 3u) << 4);
                w[0] = f6(ls[0], 0) | f6(ls[1], 1) | f6(ls[2], 2) | f6(ls[3], 3) | f6(ls[4], 4) | (ls[7] & 3u) << 30;
                w[1] = nc_dq::rd_u16(p) | ls[5] << 16 | ls[6] << 22 | (ls[7] >> 2) << 28;
                std::memcpy(words(rec, at.scale) + 2 * row, w, 8);
            } else {
                uint8_t ls[8], lm[8];
                for (int b = 0; b < 8; ++b) nc_dq::get_scale_min_k4(b, p + 4, ls[b], lm[b]);
                uint32_t w[4];
                w[0] = f6(ls[0], 0) | f6(ls[1], 1) | f6(ls[2], 2) | f6(ls[3], 3) | f6(ls[4], 4) | (uint32_t)(ls[7] & 3u) << 30;
                w[1] = f6(ls[5], 0) | f6(ls[6], 1) | f6(lm[0], 2) | f6(lm[1], 3) | f6(lm[2], 4) | (uint32_t)((ls[7] >> 2) & 3u) << 30;
                w[2] = f6(lm[3], 0) | f6(lm[4], 1) | f6(lm[5], 2) | f6(lm[6], 3) | f6(lm[7], 4) | (uint32_t)((ls[7] >> 4) & 3u) << 30;
                w[3] = nc_dq::rd_u16(p) | (uint32_t)nc_dq::rd_u16(p + 2) << 16;
                std::memcpy(words(rec, at.scale) + 4 * row, w, 16);
            }
            break;
        }
        case NcQuantType::BF16:
            for (int half = 0; half < 2; ++half)
                for (int step = 0; step < kTqSteps; ++step) std::memcpy(lane16(step, half), p + 32 * step + 16 * half, 16);
            break;
        case NcQuantType::Q8_0:
            for (int half = 0; half < 2; ++half)
                for (int step = 0; step < kTqSteps; ++step)
                    std::memcpy(lane16(step >> 1, half) + 8 * (step & 1), p + 34 * (step >> 1) + 2 + 16 * (step & 1) + 8 * half, 8);
            for (int b = 0; b < 8; ++b) std::memcpy(reinterpret_cast<uint16_t*>(rec + at.scale) + 8 * row + b, p + 34 * b, 2);
            break;
        default: break;
    }
}
}  // namespace tq

// [N, K] GGUF rows -> records; dst has the size of src and is 4-byte aligned (the kernels need 16).
inline void nc_tq_pack(NcQuantType qt, const uint8_t* src, uint8_t* dst, int N, int K) noexcept {
    const size_t blk = nc_qtype_row_bytes(qt, kTqCols), row_b = nc_qtype_row_bytes(qt, K), rec_b = nc_tq_record_bytes(qt);
    for (int r0 = 0; r0 < N; r0 += kTqRows)
        for (int c = 0; c < K / kTqCols; ++c, dst += rec_b) {
            std::memset(dst, 0, rec_b);
            for (int r = 0; r < kTqRows; ++r) tq::pack_row(qt, src + (size_t)(r0 + r) * row_b + (size_t)c * blk, dst, r);
        }
}

// The values of one record, computed as the kernels compute them: code x fp32 scale (- fp32 minimum).
inline void nc_tq_unpack_f32(NcQuantType qt, const uint8_t* rec, float out[kTqRows][kTqCols]) noexcept {
    using namespace tq;
    const Parts at = parts(qt);
    for (int lane = 0; lane < kTqLanes; ++lane) {
        const int row = lane & 15, half = lane >> 4;
        auto lw = [&](int part, int w) { return words(rec, (uint32_t)part * kLanePart)[lane * 4 + w]; };
        uint32_t s[4] = {0, 0, 0, 0}, nib = 0, nib2[2] = {0, 0};
        float d = 0.0f, scale[16], mn[16] = {};
        if (qt == NcQuantType::IQ2_XXS || qt == NcQuantType::IQ3_XXS) {
            const uint32_t* sw = words(rec, at.sign);
            for (int j = 0; j < 4; ++j) s[j] = sw[lane * 4 + j];
            const uint32_t x = s[0] ^ s[1] ^ s[2];
            s[3] = (s[3] & 0xFFFFu) | (((x ^ (x >> 16) ^ s[3]) & 0xFFFFu) << 16);
            nib = (sw[row * 4 + 3] >> 16) | (sw[(16 + row) * 4 + 3] & 0xFFFF0000u);
            d = nc_dq::fp16_to_f32(reinterpret_cast<const uint16_t*>(rec + at.scale)[row]) * (qt == NcQuantType::IQ2_XXS ? 0.125f : 0.25f);
        } else if (qt == NcQuantType::IQ2_S || qt == NcQuantType::IQ3_S) {
            for (int j = 0; j < 4; ++j) s[j] = words(rec, at.sign)[lane * 4 + j];
            if (qt == NcQuantType::IQ3_S) nib = words(rec, at.scale)[row];
            else { nib2[0] = words(rec, at.scale)[2 * row]; nib2[1] = words(rec, at.scale)[2 * row + 1]; }
            const uint32_t doff = at.scale + (qt == NcQuantType::IQ2_S ? 128u : 64u);
            d = nc_dq::fp16_to_f32(reinterpret_cast<const uint16_t*>(rec + doff)[row]) * (qt == NcQuantType::IQ2_S ? 0.125f : 1.0f);
        }
        for (int step = 0; step < kTqSteps; ++step) {
            const int b = step >> 1;
            if (qt == NcQuantType::IQ2_S) scale[step] = d * (float)(2u * ((nib2[step >> 3] >> (4 * (step & 7))) & 15u) + 1u);
            else if (qt == NcQuantType::IQ4_XS || qt == NcQuantType::Q4_K) {
                const uint32_t* w = words(rec, at.scale) + (qt == NcQuantType::Q4_K ? 4 : 2) * row;
                if (qt == NcQuantType::IQ4_XS) {
                    const uint32_t ls = b < 5 ? (w[0] >> (6 * b)) & 63u : b < 7 ? (w[1] >> (16 + 6 * (b - 5))) & 63u : (w[0] >> 30) | (w[1] >> 28) << 2;
                    scale[step] = nc_dq::fp16_to_f32((uint16_t)w[1]) * ((float)ls - 32.0f);
                } else {
                    const uint32_t ls = b < 5 ? (w[0] >> (6 * b)) & 63u : b < 7 ? (w[1] >> (6 * (b - 5))) & 63u
                                              : (w[0] >> 30) | (w[1] >> 30) << 2 | (w[2] >> 30) << 4;
                    const uint32_t lm = b < 3 ? (w[1] >> (12 + 6 * b)) & 63u : (w[2] >> (6 * (b - 3))) & 63u;
                    scale[step] = nc_dq::fp16_to_f32((uint16_t)w[3]) * (float)ls;
                    mn[step] = nc_dq::fp16_to_f32((uint16_t)(w[3] >> 16)) * (float)lm;
                }
            } else if (qt == NcQuantType::BF16) {
                scale[step] = 1.0f;
            } else if (qt == NcQuantType::Q8_0) {
                scale[step] = nc_dq::fp16_to_f32(reinterpret_cast<const uint16_t*>(rec + at.scale)[8 * row + b]);
            } else scale[step] = d * (float)(2u * ((nib >> (4 * b)) & 15u) + 1u);

            float code[8];
            switch (qt) {
                case NcQuantType::IQ3_XXS:
                case NcQuantType::IQ3_S:
                    for (int i = 0; i < 2; ++i) {
                        uint32_t ix = (lw(step >> 3, (step >> 1) & 3) >> (16 * (step & 1) + 8 * i)) & 255u;
                        if (qt == NcQuantType::IQ3_S) ix |= ((words(rec, at.high)[lane] >> (2 * step + i)) & 1u) << 8;
                        const uint32_t g = qt == NcQuantType::IQ3_S ? iq::iq3s_grid[ix] : iq::iq3xxs_grid[ix];
                        for (int j = 0; j < 4; ++j) code[4 * i + j] = (float)((g >> (8 * j)) & 255u);
                    }
                    break;
                case NcQuantType::IQ2_XXS:
                case NcQuantType::IQ2_S: {
                    uint32_t ix = (lw(0, step >> 2) >> (8 * (step & 3))) & 255u;
                    if (qt == NcQuantType::IQ2_S) ix |= ((words(rec, at.high)[lane] >> (2 * step)) & 3u) << 8;
                    const uint64_t g = qt == NcQuantType::IQ2_S ? iq::iq2s_grid[ix] : iq::iq2xxs_grid[ix];
                    for (int j = 0; j < 8; ++j) code[j] = (float)((g >> (8 * j)) & 255u);
                    break;
                }
                case NcQuantType::BF16:
                    for (int j = 0; j < 8; ++j) code[j] = nc_dq::bf16_to_f32((uint16_t)(lw(step, j >> 1) >> (16 * (j & 1))));
                    break;
                case NcQuantType::Q8_0:
                    for (int j = 0; j < 8; ++j) code[j] = (float)(int8_t)(lw(step >> 1, 2 * (step & 1) + (j >> 2)) >> (8 * (j & 3)));
                    break;
                default:
                    for (int j = 0; j < 8; ++j) {
                        const uint32_t q = (lw(step >> 2, step & 3) >> (4 * j)) & 15u;
                        code[j] = qt == NcQuantType::IQ4_XS ? (float)iq::kvalues_iq4nl[q] : (float)q;
                    }
            }
            for (int j = 0; j < 8; ++j) {
                const bool neg = ((s[j >> 1] << step) & ((j & 1) ? 0x80000000u : 0x8000u)) != 0;
                out[row][16 * step + 8 * half + j] = (neg ? -code[j] : code[j]) * scale[step] - mn[step];
            }
        }
    }
}

}  // namespace strata::nemochonk
