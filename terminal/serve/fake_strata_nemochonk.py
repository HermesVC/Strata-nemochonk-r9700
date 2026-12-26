"""CPU-only fake for the NemoChonk ``--serve`` line protocol.

The test launcher runs this file through the same Python environment as serve.
It deliberately implements only the text protocol; it never loads a model or
uses a graphics device.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

# When this file is executed directly, Python puts terminal/serve on sys.path,
# not terminal.  Add the latter so the real serve tokenizer wrapper is used.
TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve.nemochonk_tokenizer import TekkenTokenizer  # noqa: E402


INFO = (
    "INFO engine=strata-nemochonk-serve-0 arch=nemochonk backend=cuda gpus=1 "
    "blocks=40 vocab=262144 chunk=4096 vram_experts=6032/14848 mtp=1"
)
TOOL_REPLY = '[THINK]Need the weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"location": "Paris"}</s>'
PLAIN_REPLY = "[THINK]Thinking.[/THINK]Hello from the fake engine!</s>"


def say(line: str) -> None:
    print(line, flush=True)


def main() -> int:
    tekken_path = os.environ.get("FAKE_NC_TEKKEN")
    if not tekken_path:
        raise SystemExit("FAKE_NC_TEKKEN must name tekken.json")
    tokenizer = TekkenTokenizer(tekken_path)
    log_path = os.environ.get("FAKE_NC_LOG")
    if not log_path:
        raise SystemExit("FAKE_NC_LOG must name the GEN log file")
    image_log_path = os.environ.get("FAKE_NC_IMAGE_LOG", log_path + ".images.log")

    images_on = os.environ.get("FAKE_NC_IMAGES", os.environ.get("FAKE_NC_VISION", "0")) == "1"
    try:
        image_delay = max(0.0, float(os.environ.get("FAKE_NC_DELAY", "0") or 0))
    except ValueError:
        image_delay = 0.0
    say(INFO + (" images=1" if images_on else ""))
    say("READY 400000 stop")

    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if line == "QUIT" or line == "EXIT":
            return 0
        if line == "STOP":
            continue
        if line.startswith("VRAM"):
            say("ERR the VRAM reserve cannot be changed on strata-nemochonk")
            continue
        if line.startswith(("SAVE ", "RESTORE ")):
            say("SERR invalid 0 disk sessions are not supported by strata-nemochonk")
            continue
        if not line.startswith("GEN "):
            # The real reader ignores other non-empty commands without a reply.
            continue

        # GEN <max_new> [key=value ...] <comma-separated prompt ids>.  The
        # prompt is always the final whitespace-delimited field.
        fields = line.split()
        if len(fields) < 3:
            say("ERR malformed GEN")
            continue
        try:
            max_new = max(0, int(fields[1]))
            prompt_ids = [int(value) for value in fields[-1].split(",") if value]
        except ValueError:
            say("ERR malformed GEN")
            continue

        with open(log_path, "a", encoding="utf-8") as log:
            log.write(line + "\n")
            log.flush()
        image_error = False
        for field in fields[2:-1]:
            if not field.startswith("image="):
                continue
            encoded_path = field[len("image="):]
            path = encoded_path.replace("%20", " ").replace("%25", "%")
            try:
                digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            except OSError as error:
                say(f"ERR picture: cannot read {path}: {error}")
                image_error = True
                break
            with open(image_log_path, "a", encoding="utf-8") as log:
                log.write(f"IMAGE {digest} {path}\n")
                log.flush()
        if image_error:
            continue
        if image_delay and any(field.startswith("image=") for field in fields[2:-1]):
            time.sleep(image_delay)
        reply_text = TOOL_REPLY if 5 in prompt_ids else PLAIN_REPLY
        reply_ids = tokenizer.encode(reply_text, parse_special=True)[:max_new]
        say("RESUME 0")
        say(f"PP {len(prompt_ids)} {len(prompt_ids)} 1.00 1000.00")
        for token_id in reply_ids:
            say(f"T {token_id}")
        # DONE plus fifteen positional values = the S1 16-field line.  The
        # last two values are prompt_read and offloaded (1000), respectively.
        say(
            f"DONE {len(reply_ids)} {len(prompt_ids)} 12.50 34.25 stop 3 4 0 "
            f"5000 7000 0 0 0.0 {len(prompt_ids)} 1000"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
