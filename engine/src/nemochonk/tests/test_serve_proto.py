import subprocess
import sys
import types

"""The engine's --serve protocol lines (nc_serve_proto.hpp, printed by the host-only nc_serve_proto_test) read by Strata
serve's own parser (StrataEngine._parse_done) and refusal format (SessionRefused):
  python test_serve_proto.py [PATH_TO_NC_SERVE_PROTO_TEST]   (default: <repo>/build-up-hip/nc_serve_proto_test[.exe])"""
import os
from pathlib import Path

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "terminal"))

from serve.server import StrataEngine
from serve.server_parts.engines import SessionRefused


def expect(condition, message):
    if not condition:
        raise AssertionError(message)


def parse_done(line):
    engine = types.SimpleNamespace(last={})
    StrataEngine._parse_done(engine, line)
    return engine.last


def expected_done(**values):
    expected = {
        "generated": 0,
        "prompt_tokens": 0,
        "prompt_ms": 0.0,
        "decode_ms": 0.0,
        "finish": "length",
        "drafts_accepted": 0,
        "drafts_offered": 0,
        "reused": 0,
        "hits": 0,
        "lookups": 0,
        "ram_blobs": 0,
        "file_blobs": 0,
        "file_mb": 0.0,
        "prompt_read": 0,
        "offloaded": 0,
    }
    expected.update(values)
    return expected


def hit_rate(last):
    return round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None


def pcie_share(last):
    routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
    return round(last["offloaded"] / routed, 3) if last.get("offloaded") is not None and routed else None


def valid_session_reply(reply):
    parts = reply.split(" ", 3)
    return (len(parts) == 4 and parts[0] == "SERR" and parts[1] in SessionRefused.STATUS
            and parts[2] == "0" and bool(parts[3]))


def main():
    if len(sys.argv) > 2:
        print("FAIL usage: test_serve_proto.py [PATH_TO_NC_SERVE_PROTO_TEST]")
        return 1
    if len(sys.argv) == 1:
        sys.argv.append(str(REPO / "build-up-hip" / ("nc_serve_proto_test.exe" if os.name == "nt" else "nc_serve_proto_test")))
    try:
        result = subprocess.run([sys.argv[1]], capture_output=True, text=True, check=False)
    except OSError as exc:
        print(f"FAIL executable: {exc}")
        return 1

    failures = 0

    def check(name, function):
        nonlocal failures
        try:
            result = function()
        except Exception as exc:
            failures += 1
            print(f"FAIL {name}: {exc}")
        else:
            print(f"PASS {name}")
            return result

    check("executable exit", lambda: expect(result.returncode == 0,
         f"exit {result.returncode}; stderr={result.stderr!r}"))
    lines = result.stdout.splitlines()
    check("output line count", lambda: expect(len(lines) == 11,
         f"expected 11 lines, got {len(lines)}: {lines!r}"))
    if len(lines) != 11:
        return 1

    expected = [
        expected_done(generated=384, prompt_tokens=1500, prompt_ms=812.5, decode_ms=6100.25,
                      finish="stop", drafts_accepted=200, drafts_offered=300, reused=1200,
                      hits=5000, lookups=7000, prompt_read=300, offloaded=1000),
        expected_done(prompt_tokens=1500, prompt_read=1500),
        expected_done(prompt_tokens=39, finish="stopped"),
    ]
    def verify_done(line, wanted):
        actual = parse_done(line)
        expect(actual == wanted, f"expected {wanted}, got {actual}")
        return actual

    for index, (line, wanted) in enumerate(zip(lines[:3], expected), 1):
        check(f"case {index} DONE fields",
              lambda line=line, wanted=wanted: verify_done(line, wanted))

    check("case 1 hit rate", lambda: expect(hit_rate(parse_done(lines[0])) == round(5000 / 7000, 3),
         f"expected {round(5000 / 7000, 3)}, got {hit_rate(parse_done(lines[0]))}"))
    check("case 1 PCIe share", lambda: expect(pcie_share(parse_done(lines[0])) == round(1000 / 8000, 3),
         f"expected {round(1000 / 8000, 3)}, got {pcie_share(parse_done(lines[0]))}"))

    controls = ["VRAM", "VRAM 2048", "VRAM 2048 0", r"SAVE C:\x\s.bin",
                r"RESTORE C:\x\s.bin", "GEN 5 1,2,3", "STOP", "HELLO"]
    replies = lines[3:]
    for control, reply in zip(controls[:3], replies[:3]):
        check(f"{control} refusal", lambda reply=reply: expect(reply.startswith("ERR "),
              f"expected an ERR reply, got {reply!r}"))
    for control, reply in zip(controls[3:5], replies[3:5]):
        check(f"{control} refusal", lambda reply=reply: expect(valid_session_reply(reply),
              f"expected SERR <kind> 0 <reason>, got {reply!r}"))
    for control, reply in zip(controls[5:], replies[5:]):
        check(f"{control} empty reply", lambda reply=reply: expect(reply == "<empty>",
              f"expected <empty>, got {reply!r}"))

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
