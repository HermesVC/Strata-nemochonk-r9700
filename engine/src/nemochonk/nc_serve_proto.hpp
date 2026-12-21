// engine/src/nemochonk/nc_serve_proto.hpp - Host-only --serve protocol formatting for NemoChonk.
#pragma once

#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <sstream>
#include <string>

namespace strata::nemochonk {

struct NcServeDone {
    int generated = 0;            // tokens generated (T lines sent)
    size_t prompt_tokens = 0;     // ids.size()
    double prompt_ms = 0.0;
    double decode_ms = 0.0;
    const char* finish = "length"; // "stop" | "length" | "stopped"
    uint64_t drafts_accepted = 0;  // stats.mtp_accepted
    uint64_t drafts_offered = 0;   // stats.mtp_drafted
    int reused = 0;                // prompt tokens taken from the cache
    uint64_t hits = 0;             // experts found in VRAM (serve: hit rate = hits / lookups)
    uint64_t lookups = 0;          // expert lookups, those read over PCIe excluded
    int prompt_read = 0;           // prompt tokens read by THIS request (not counting reused)
    uint64_t offloaded = 0;        // expert lookups served over PCIe (staged) or by a peer GPU
};

// Positional DONE fields consumed by StrataEngine._parse_done in terminal/serve/server.py.
inline std::string nc_serve_done_line(const NcServeDone& d) {
    std::ostringstream out;
    out << "DONE " << d.generated << ' ' << d.prompt_tokens << ' '
        << std::fixed << std::setprecision(2) << d.prompt_ms << ' ' << d.decode_ms << ' '
        << d.finish << ' ' << d.drafts_accepted << ' ' << d.drafts_offered << ' ' << d.reused
        << ' ' << d.hits << ' ' << d.lookups << " 0 0 0.0 " << d.prompt_read << ' ' << d.offloaded;
    return out.str();
}

// Control refusals consumed by StrataEngine._vram and the session handlers in terminal/serve/server.py.
inline std::string nc_serve_control_reply(const std::string& line) {
    if (line == "VRAM" || line.rfind("VRAM ", 0) == 0) {
        return "ERR the VRAM reserve cannot be changed on strata-nemochonk";
    }
    if (line.rfind("SAVE ", 0) == 0 || line.rfind("RESTORE ", 0) == 0 ||
        line == "SAVE" || line == "RESTORE") {
        return "SERR invalid 0 disk sessions are not supported by strata-nemochonk";
    }
    return "";
}

}  // namespace strata::nemochonk
