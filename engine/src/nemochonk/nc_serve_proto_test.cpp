// Host-only checks for the NemoChonk --serve protocol formatting.
#include "nc_serve_proto.hpp"

#include <iostream>

using namespace strata::nemochonk;

int main() {
    NcServeDone full;
    full.generated = 384;
    full.prompt_tokens = 1500;
    full.prompt_ms = 812.5;
    full.decode_ms = 6100.25;
    full.finish = "stop";
    full.drafts_accepted = 200;
    full.drafts_offered = 300;
    full.reused = 1200;
    full.hits = 5000;
    full.lookups = 7000;
    full.prompt_read = 300;
    full.offloaded = 1000;
    std::cout << nc_serve_done_line(full) << '\n';

    NcServeDone prefill_only;
    prefill_only.prompt_tokens = 1500;
    prefill_only.prompt_read = 1500;
    std::cout << nc_serve_done_line(prefill_only) << '\n';

    NcServeDone early_stop;
    early_stop.prompt_tokens = 39;
    early_stop.finish = "stopped";
    std::cout << nc_serve_done_line(early_stop) << '\n';

    const char* controls[] = {
        "VRAM", "VRAM 2048", "VRAM 2048 0",
        "SAVE C:\\x\\s.bin", "RESTORE C:\\x\\s.bin",
        "GEN 5 1,2,3", "STOP", "HELLO"
    };
    for (const char* control : controls) {
        const std::string reply = nc_serve_control_reply(control);
        std::cout << (reply.empty() ? "<empty>" : reply) << '\n';
    }
    return 0;
}
