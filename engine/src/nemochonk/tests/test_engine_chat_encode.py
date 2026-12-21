from __future__ import annotations

import json
import os
import random
import subprocess
import tempfile
import unittest
from pathlib import Path

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


# The engine's chat prompt (nc_chat_prompt.hpp + nc_tekken.hpp, through the host-only nc_chat_encode_test) against
# mistral_common's own encoder (encode_chat_completion) and Python's json.dumps: run from anywhere with
#   FAKE_NC_TEKKEN=<model dir>/tekken.json  [NC_CHAT_ENCODE_TEST=<path to nc_chat_encode_test>]  python test_engine_chat_encode.py
# (default executable: <repo>/build-up-hip/nc_chat_encode_test[.exe]). Without them every test is skipped.
REPO = Path(__file__).resolve().parents[4]
EXE = Path(os.environ.get("NC_CHAT_ENCODE_TEST") or
           REPO / "build-up-hip" / ("nc_chat_encode_test.exe" if os.name == "nt" else "nc_chat_encode_test"))
TEKKEN = Path(os.environ.get("FAKE_NC_TEKKEN", ""))
WEIGHTS = TEKKEN.parent
SEED = 20261220


def _string_text(value: str, rng: random.Random) -> str:
    # Exercise raw UTF-8, JSON escapes, escaped slashes, and surrogate pairs.
    if rng.random() < 0.45:
        return json.dumps(value, ensure_ascii=False)
    pieces = ['"']
    for char in value:
        cp = ord(char)
        if char == '"':
            pieces.append('\\"')
        elif char == "\\":
            pieces.append("\\\\")
        elif char == "/" and rng.random() < 0.5:
            pieces.append("\\/")
        elif cp < 0x20:
            pieces.append(json.dumps(char, ensure_ascii=False)[1:-1])
        elif cp < 0x80 and rng.random() < 0.5:
            pieces.append(char)
        elif cp <= 0xFFFF:
            pieces.append(f"\\u{cp:04x}")
        else:
            cp -= 0x10000
            high = 0xD800 + (cp >> 10)
            low = 0xDC00 + (cp & 0x3FF)
            pieces.append(f"\\u{high:04x}\\u{low:04x}")
    pieces.append('"')
    return "".join(pieces)


def _number_text(rng: random.Random) -> str:
    special = [
        "0", "-0", "1", "-1", "1234567890123456789012345678901234567890",
        "1e400", "-1e400", "NaN", "Infinity", "-Infinity", "-0.0",
        "1e15", "1e16", "123.0", "0.0001", "1e-5", "5e-324",
        "2.2250738585072014e-308", "1.7976931348623157e308",
    ]
    if rng.random() < 0.35:
        return rng.choice(special)
    if rng.random() < 0.45:
        return str(rng.randint(-10**12, 10**12))
    value = rng.uniform(-1e20, 1e20)
    style = rng.randrange(4)
    if style == 0:
        return repr(value)
    if style == 1:
        return "%.17g" % value
    if style == 2:
        return "%e" % value
    return ("%.17g" % value) + "0" if "e" not in ("%.17g" % value) else "%e" % value


def _document(rng: random.Random, depth: int = 0) -> str:
    if depth >= 5 or rng.random() < 0.38:
        kind = rng.randrange(6)
        if kind == 0:
            return "null"
        if kind == 1:
            return "true" if rng.random() < 0.5 else "false"
        if kind in (2, 3):
            return _number_text(rng)
        if kind == 4:
            return _string_text(rng.choice([
                "", "plain", "Привет, мир!", "emoji 😀", "a/b", "line\n\t\b\f\r",
                "control \x00\x01\x1f", "quote \" and slash \\",
            ]), rng)
        return _number_text(rng)
    if rng.random() < 0.5:
        count = rng.randrange(5)
        return "[" + ",".join(_document(rng, depth + 1) for _ in range(count)) + "]"
    count = rng.randrange(5)
    pairs = []
    keys = ["a", "b", "path", "content", "type", "Привет", "😀"]
    for _ in range(count):
        key = rng.choice(keys)
        if rng.random() < 0.25 and pairs:
            key = pairs[rng.randrange(len(pairs))][0]
        pairs.append((key, _document(rng, depth + 1)))
    return "{" + ",".join(_string_text(k, rng) + ":" + v for k, v in pairs) + "}"


@unittest.skipUnless(EXE.is_file() and TEKKEN.is_file(), "set FAKE_NC_TEKKEN (and NC_CHAT_ENCODE_TEST if not built in build-up-hip)")
class EngineChatEncodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mistral = MistralTokenizer.from_file(TEKKEN)

    def _assert_layout(self, name, messages, tools=None, effort="low", ref_effort=None, extra=None):
        # ref_effort: the level mistral_common is given when the request uses a synonym (medium -> high); extra: more
        # request fields for the engine only (tool_choice)
        reference_request = ChatCompletionRequest.from_openai(
            messages, tools=tools, reasoning_effort=ref_effort or effort
        )
        expected = list(self.mistral.encode_chat_completion(reference_request).tokens)
        payload = {"messages": messages, "reasoning_effort": effort, **(extra or {})}
        if tools is not None:
            payload["tools"] = tools
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            result = subprocess.run(
                [str(EXE), "--model", str(WEIGHTS), "--request", str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        if result.returncode != 0:
            self.fail(f"{name}: engine returned {result.returncode}: "
                      f"{result.stdout.decode('utf-8', 'backslashreplace')} "
                      f"{result.stderr.decode('utf-8', 'backslashreplace')}")
        actual = [int(value) for value in result.stdout.strip().split(b",")]
        if actual != expected:
            position = next((i for i, (left, right) in enumerate(zip(actual, expected))
                             if left != right), min(len(actual), len(expected)))
            lo = max(0, position - 4)
            hi = min(max(len(actual), len(expected)), position + 5)
            print(f"layout mismatch: {name}: first difference {position}; "
                  f"expected length {len(expected)}, actual length {len(actual)}")
            print("expected ids near difference:", expected[lo:hi])
            print("actual ids near difference:", actual[lo:hi])
        if actual != expected:
            self.fail(f"{name}: token ids differ")

    def test_review_r3_cases(self):
        # review R3 (2026-12-21): arguments json.loads refuses, effort synonyms, tool_choice none (results split from their
        # calls by a user or system message: mistral_common refuses such requests, so there is no reference to test against),
        # tool_choice none
        tools = [{"type": "function", "function": {"name": "f", "description": "d",
                                                   "parameters": {"type": "object", "properties": {"p": {"type": "string"}}}}}]

        def asst(*ids, args="{}"):
            return {"role": "assistant", "content": None,
                    "tool_calls": [{"id": i, "type": "function", "function": {"name": "f", "arguments": args}} for i in ids]}

        def res(i, c):
            return {"role": "tool", "tool_call_id": i, "content": c}

        u = lambda c: {"role": "user", "content": c}
        cases = [
            ("raw newline inside an argument string", [u("U"), asst("abcdefghA", args='{"p":"a\nb"}'), res("abcdefghA", "r"), u("U2")]),
            ("unknown escape in arguments", [u("U"), asst("abcdefghA", args='{"p":"a\\xb"}'), res("abcdefghA", "r"), u("U2")]),
            ("arguments that are a list", [u("U"), asst("abcdefghA", args="[1,2]"), res("abcdefghA", "r"), u("U2")]),
            ("arguments cut short", [u("U"), asst("abcdefghA", args='{"p": "a.t'), res("abcdefghA", "r"), u("U2")]),
            ("number forms json.loads refuses", [u("U"), asst("abcdefghA", args='{"p": 01}'), res("abcdefghA", "r"), u("U2")]),
            ("surrogate then a plain escape", [u("U"), asst("abcdefghA", args='{"p": "\\ud83d\\u0041"}'), res("abcdefghA", "r"), u("U2")]),
        ]
        for name, messages in cases:
            with self.subTest(name):
                self._assert_layout(name, messages, tools, "high")
        with self.subTest("medium is high"):
            self._assert_layout("medium", [u("U")], tools, "medium", ref_effort="high")
        with self.subTest("minimal is low"):
            self._assert_layout("minimal", [u("U")], tools, "minimal", ref_effort="low")
        with self.subTest("tool_choice none keeps the tools"):
            self._assert_layout("tool_choice none", [u("U")], tools, "high", extra={"tool_choice": "none"})

    def test_layout_cases(self):
        weather_tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a location.",
                "parameters": {
                    "type": "object",
                    "properties": {"location": {"type": "string"}},
                },
            },
        }]
        nested_tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Погода в городе",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {"type": "string", "description": "Город"},
                            "units": {
                                "type": "array",
                                "items": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                            },
                        },
                        "required": ["location"],
                    },
                    "strict": True,
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_time",
                    "description": "Время в городе",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "zone": {"type": "string", "enum": ["UTC", "Europe/Moscow"]},
                        },
                    },
                },
            },
        ]
        cases = [
            ("5a one user", [{"role": "user", "content": "Hello, how are you?"}], None, "low"),
            ("5b system and user", [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What can you do?"},
            ], None, "low"),
            ("5c user assistant user", [
                {"role": "user", "content": "Hello."},
                {"role": "assistant", "content": "I can help."},
                {"role": "user", "content": "Thank you."},
            ], None, "low"),
            ("5d tool conversation", [
                {"role": "user", "content": "What is the weather in Paris?"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": {"location": "Paris"}},
                }]},
                {"role": "tool", "content": "Sunny, 22°C.", "tool_call_id": "call_1"},
                {"role": "user", "content": "Thanks, what next?"},
            ], weather_tools, "low"),
            ("5e assistant reasoning", [
                {"role": "user", "content": "Explain briefly."},
                {"role": "assistant", "content": "Because it is simple.",
                 "reasoning_content": "The question is straightforward."},
                {"role": "user", "content": "Please continue."},
            ], None, "low"),
            ("5f system tool user", [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the weather in Paris?"},
            ], weather_tools, "low"),
            ("5g nested tools and two turns", [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "What is the weather in Paris?"},
                {"role": "assistant", "content": "I will check the weather.", "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "get_weather", "arguments": {"location": "Paris", "units": ["celsius"]}},
                }]},
                {"role": "tool", "content": "Sunny, 22°C.", "tool_call_id": "call_1"},
                {"role": "user", "content": "What time is it in Moscow?"},
                {"role": "assistant", "content": "I will check the time too.", "tool_calls": [{
                    "id": "call_2", "type": "function",
                    "function": {"name": "get_time", "arguments": {"zone": "Europe/Moscow"}},
                }]},
                {"role": "tool", "content": "12:00.", "tool_call_id": "call_2"},
                {"role": "user", "content": "Thanks."},
            ], nested_tools, "low"),
            ("5h two calls and reverse results", [
                {"role": "user", "content": "U0"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_1", "type": "function",
                     "function": {"name": "f", "arguments": '{"x": 1}'}},
                    {"id": "call_2", "type": "function",
                     "function": {"name": "g", "arguments": {"y": "З"}}},
                ]},
                {"role": "tool", "content": "two", "tool_call_id": "call_2"},
                {"role": "tool", "content": "one", "tool_call_id": "call_1"},
                {"role": "user", "content": "U1"},
            ], [
                {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
                {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
            ], "low"),
            ("5i consecutive systems", [
                {"role": "system", "content": "A"},
                {"role": "system", "content": "B"},
                {"role": "user", "content": "U"},
            ], None, "low"),
            ("5i system after user", [
                {"role": "user", "content": "U1"},
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U2"},
            ], None, "low"),
            ("5j high effort", [{"role": "user", "content": "Hello."}], None, "high"),
            ("max effort", [{"role": "user", "content": "Hello."}], None, "max"),
            ("two consecutive users", [
                {"role": "user", "content": "U1"},
                {"role": "user", "content": "U2"},
            ], None, "low"),
            ("two consecutive assistants", [
                {"role": "user", "content": "U1"},
                {"role": "assistant", "content": "A1"},
                {"role": "assistant", "content": "A2"},
                {"role": "user", "content": "U3"},
            ], None, "low"),
            ("Russian system tools and nested schema", [
                {"role": "system", "content": "Ты helpful code assistant."},
                {"role": "user", "content": "Прочитай файл и верни содержимое."},
            ], [{
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Чтение файла",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "content": {"type": "string"},
                        },
                        "required": ["path"],
                    },
                },
            }], "low"),
            ("tool defaults strict and unknown fields", [
                {"role": "system", "content": "С"},
                {"role": "user", "content": "U"},
            ], [
                {"type": "function", "function": {"name": "a"}},
                {"type": "function", "function": {
                    "name": "b", "description": None, "parameters": None,
                    "strict": True, "unknown": 123,
                }},
                {"type": "function", "function": {
                    "name": "c", "description": "D",
                    "parameters": {"type": "object", "properties": {
                        "path": {"type": "string"}, "content": {"type": "string"},
                    }},
                    "strict": True, "unknown": 123,
                }},
            ], "low"),
        ]
        def user(c):
            return {"role": "user", "content": c}

        def asst(c=None, r=None, calls=()):
            message = {"role": "assistant", "content": c}
            if r is not None:
                message["reasoning_content"] = r
            if calls:
                message["tool_calls"] = [
                    {"id": i, "type": "function",
                     "function": {"name": "f", "arguments": "{}"}}
                    for i in calls
                ]
            return message

        def result(i, c):
            return {"role": "tool", "tool_call_id": i, "content": c}

        cases.extend([
            ("5k reasoning+text twice", [user("U"), asst("X", "R1"), asst("Y", "R2"), user("U2")], None, "low"),
            ("5k reasoning+text, text", [user("U"), asst("X", "R1"), asst("Y"), user("U2")], None, "low"),
            ("5k text, reasoning+text", [user("U"), asst("X"), asst("Y", "R2"), user("U2")], None, "low"),
            ("5k reasoning only twice", [user("U"), asst(None, "R1"), asst(None, "R2"), user("U2")], None, "low"),
            ("5k three texts", [user("U"), asst("X"), asst("Y"), asst("Z"), user("U2")], None, "low"),
            ("5k empty, text", [user("U"), asst(""), asst("Y"), user("U2")], None, "low"),
            ("5k calls in both, results reversed", [
                user("U"),
                asst("X", None, ["abcdefghi"]),
                asst("Y", None, ["bcdefghij"]),
                result("bcdefghij", "s"), result("abcdefghi", "r"), user("U2"),
            ], None, "low"),
            ("5k users with an empty one", [user("a"), user(""), user("c")], None, "low"),
            # joins inside one piece of text: BPE merges across "\n\n" (lead's review, 2026-12-20)
            ("5m trailing spaces", [user("U"), asst("X  "), asst("Y"), user("U2")], None, "low"),
            ("5m leading newline", [user("U"), asst("X"), asst("\nY"), user("U2")], None, "low"),
            ("5m trailing newline", [user("U"), asst("X\n"), asst("Y"), user("U2")], None, "low"),
            ("5m reasoning, trailing space", [user("U"), asst("X ", "R"), asst("Y"), user("U2")], None, "low"),
            ("5m code", [user("U"), asst("def f():\n    return 1\n"), asst("    x = 2"), user("U2")], None, "low"),
            ("5m users with spaces", [user("a \n"), user(" b")], None, "low"),
            ("5k system then two users", [
                {"role": "system", "content": "S"}, user("a"), user("b"),
            ], None, "low"),
            ("5k system between users", [
                user("a"), {"role": "system", "content": "S"}, user("b"),
            ], None, "low"),
        ])
        base_tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
        argument_cases = [
            ("compact arguments", r'{"b":1,"a":1.50,"c":[1e2,"\u00e9\/"]}'),
            ("invalid arguments", "{bad"),
            ("empty arguments", ""),
            ("object arguments", {"x": 1}),
        ]
        for name, arguments in argument_cases:
            cases.append((name, [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": arguments},
                }]},
                {"role": "tool", "content": "R", "tool_call_id": "call_1"},
                {"role": "user", "content": "U2"},
            ], [base_tool], "low"))
        cases.extend([
            ("list content user", [{"role": "user", "content": [
                {"type": "text", "text": "p1"}, {"type": "text", "text": "p2"},
            ]}], None, "low"),
            ("list content system", [
                {"role": "system", "content": [
                    {"type": "text", "text": "s1"}, {"type": "text", "text": "s2"},
                ]},
                {"role": "user", "content": "U"},
            ], None, "low"),
            ("list content tool", [
                {"role": "user", "content": "U"},
                {"role": "assistant", "content": None, "tool_calls": [{
                    "id": "call_1", "type": "function",
                    "function": {"name": "f", "arguments": {}},
                }]},
                {"role": "tool", "content": [
                    {"type": "text", "text": "r1"}, {"type": "text", "text": "r2"},
                ], "tool_call_id": "call_1"},
                {"role": "user", "content": "U2"},
            ], [base_tool], "low"),
        ])
        instructions = (
            "You are a code-agent. Inspect files before editing. Use read for source, bash for tests, "
            "and edit or write for changes. Preserve tabs, CRLF, and Unicode. Return concise results. "
        )
        pi_tools = [
            {"type": "function", "function": {"name": "read", "description": "Read a file", "parameters": {
                "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
            {"type": "function", "function": {"name": "bash", "description": "Run a shell command", "parameters": {
                "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
            {"type": "function", "function": {"name": "edit", "description": "Edit a file", "parameters": {
                "type": "object", "properties": {
                    "path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"},
                }, "required": ["path", "old_string", "new_string"]}}},
            {"type": "function", "function": {"name": "write", "description": "Write a file", "parameters": {
                "type": "object", "properties": {
                    "path": {"type": "string"}, "content": {"type": "string"},
                }, "required": ["path", "content"]}}},
        ]
        pi_messages = [
            {"role": "system", "content": (instructions * 24)[:2048]},
            {"role": "user", "content": "Inspect the repository and run the relevant checks."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_read", "type": "function",
                "function": {"name": "read", "arguments": {"path": "src/main.cpp"}},
            }]},
            {"role": "tool", "tool_call_id": "call_read",
             "content": "def greet(name):\r\n\treturn f\"Hello, {name}! 👋\"\r\n"},
            {"role": "user", "content": "Run the tests now."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_bash", "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"pytest -q"}'
                },
            }]},
            {"role": "tool", "tool_call_id": "call_bash",
             "content": "PASSED\r\n\tUnicode: Привет 😀\r\n"},
            {"role": "user", "content": "Apply the small edit."},
            {"role": "assistant", "content": None, "tool_calls": [{
                "id": "call_edit", "type": "function",
                "function": {"name": "edit", "arguments": {
                    "path": "src/main.cpp", "old_string": "old", "new_string": "new",
                }},
            }]},
            {"role": "tool", "tool_call_id": "call_edit",
             "content": "edited\r\n\tcode with tabs and Unicode: é/"},
            {"role": "user", "content": "Please continue."},
        ]
        cases.append(("real Pi-shaped request", pi_messages, pi_tools, "low"))
        for name, messages, tools, effort in cases:
            with self.subTest(name=name):
                self._assert_layout(name, messages, tools, effort)

    def test_invalid_tool_error(self):
        payload = {
            "messages": [{"role": "user", "content": "U"}],
            "reasoning_effort": "low",
            "tools": [{"type": "retrieval", "function": {"name": "f"}}],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "request.json"
            path.write_text(json.dumps(payload), encoding="utf-8")
            result = subprocess.run(
                [str(EXE), "--model", str(WEIGHTS), "--request", str(path)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            )
        print("invalid tool output:", result.stdout.decode("utf-8", "backslashreplace").strip())
        self.assertNotEqual(result.returncode, 0)
        self.assertTrue(result.stdout.startswith(b"ERR "))

    def test_dumps_fuzz(self):
        self.assertTrue(EXE.is_file(), EXE)
        rng = random.Random(SEED)
        print(f"dumps fuzz seed={SEED}, documents=3000")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "document.json"
            for index in range(3000):
                text = _document(rng)
                path.write_text(text, encoding="utf-8")
                expected = json.dumps(json.loads(text), ensure_ascii=False).encode("utf-8")
                result = subprocess.run([str(EXE), "--dumps", str(path)], stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE)
                if result.returncode != 0 or result.stdout != expected:
                    print(f"first mismatch at document {index}")
                    print("input:", ascii(text))
                    print("expected:", ascii(expected.decode("utf-8", "backslashreplace")))
                    print("actual:", ascii(result.stdout.decode("utf-8", "backslashreplace")))
                    print("stderr:", ascii(result.stderr.decode("utf-8", "backslashreplace")))
                    self.fail(f"dumps mismatch at document {index}")


if __name__ == "__main__":
    unittest.main()
