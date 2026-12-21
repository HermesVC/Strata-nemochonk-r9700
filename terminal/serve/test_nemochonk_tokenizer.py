"""Tests for the NemoChonk Tekken tokenizer; no engine or GPU is used."""

from __future__ import annotations

import os
import unittest
from pathlib import Path

from mistral_common.exceptions import InvalidRequestException
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

from serve.nemochonk_dialect import render_v15_prompt
from serve.nemochonk_tokenizer import TekkenTokenizer, find_tekken
from serve.server_parts.core import Detokenizer
from tools.strata_tokenizer import PromptEncoder

TEKKEN_FILE = Path(os.environ.get("FAKE_NC_TEKKEN", ""))
WEIGHTS_FOLDER = TEKKEN_FILE.parent


@unittest.skipUnless(TEKKEN_FILE.is_file(), "requires FAKE_NC_TEKKEN to name tekken.json")
class NemoChonkTokenizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TekkenTokenizer(TEKKEN_FILE)
        cls.tekken = cls.tok._tekken
        cls.mistral = MistralTokenizer.from_file(TEKKEN_FILE)

    def test_1_plain_text(self):
        texts = (
            "Привет, мир! Это русский абзац с несколькими словами и знаками препинания.",
            "This is an English paragraph with enough words to exercise ordinary tokenization.",
            "def greet(name):\n\treturn f\"Hello, {name}! 👋\"\n\nprint(greet(\"world\"))",
            "The literal [INST] marker must remain ordinary text here.",
        )
        for text in texts:
            with self.subTest(text=text[:40]):
                expected = self.tekken.encode(text, False, False)
                self.assertEqual(self.tok.encode(text, parse_special=False), expected)
                self.assertEqual(self.tok.decode(self.tok.encode(text)), text)

    def test_2_specials(self):
        text = "<s>[INST]hi[/INST]"
        expected = [1, 3] + self.tekken.encode("hi", False, False) + [4]
        self.assertEqual(self.tok.encode(text, parse_special=True), expected)
        ordinary = self.tok.encode(text, parse_special=False)
        self.assertTrue(all(token_id >= 1000 for token_id in ordinary))

    def test_3_plain(self):
        text = "[INST]a [THINK] b[/INST]"
        start = text.index("[THINK]")
        plain = [(start, start + len("[THINK]"))]
        ids = self.tok.encode(text, parse_special=True, plain=plain)
        self.assertEqual(ids, [3] + self.tekken.encode("a [THINK] b", False, False) + [4])
        self.assertEqual(ids[0], 3)
        self.assertEqual(ids[-1], 4)
        self.assertNotIn(34, ids)

    def test_4_marks_and_prompt_encoder(self):
        text = "<s>[INST]hi[/INST]"
        ids, marks = self.tok.encode_marked(text, parse_special=True)
        hi_ids = self.tekken.encode("hi", False, False)
        self.assertEqual(ids, [1, 3] + hi_ids + [4])
        self.assertEqual(marks, [
            (text.index("<s>") + len("<s>"), 1),
            (text.index("[INST]") + len("[INST]"), 2),
            (text.index("[/INST]") + len("[/INST]"), 3 + len(hi_ids)),
        ])

        messages = [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "First question with enough text to make a long prompt."},
            {"role": "assistant", "content": "First answer."},
            {"role": "user", "content": "Second question with another long turn of text."},
            {"role": "assistant", "content": "Second answer."},
        ]
        first = render_v15_prompt(messages)
        encoder = PromptEncoder(self.tok)
        first_ids = encoder.encode(first)
        self.assertEqual(first_ids, self.tok.encode(first, parse_special=True))
        messages.append({"role": "user", "content": "One more user turn to exercise prompt reuse."})
        second = render_v15_prompt(messages)
        second_ids = encoder.encode(second)
        self.assertEqual(second_ids, self.tok.encode(second, parse_special=True))
        self.assertGreater(encoder.last_reused, 0)

    def _assert_mistral_exact(self, name, messages, tools=None, reasoning_effort="low"):
        request = ChatCompletionRequest.from_openai(
            messages, tools=tools, reasoning_effort=reasoning_effort
        )
        mistral_ids = list(self.mistral.encode_chat_completion(request).tokens)
        # serve passes function objects to the dialect (frontend.py strips the OpenAI envelope), Mistral gets the envelope
        functions = [t["function"] for t in tools] if tools else None
        rendered = render_v15_prompt(messages, tools=functions, reasoning_effort=reasoning_effort)
        serve_ids = self.tok.encode(rendered, parse_special=True)
        if serve_ids != mistral_ids:
            position = next(
                (i for i, (left, right) in enumerate(zip(serve_ids, mistral_ids)) if left != right),
                min(len(serve_ids), len(mistral_ids)),
            )
            lo = max(0, position - 8)
            hi = min(max(len(serve_ids), len(mistral_ids)), position + 8)
            print(f"KNOWN DIFFERENCE {name}: first differing position {position}")
            print(f"  serve ids[{lo}:{hi}] = {serve_ids[lo:hi]}")
            print(f"  mistral ids[{lo}:{hi}] = {mistral_ids[lo:hi]}")
            print(f"  serve decoded = {ascii(self.tok.decode(serve_ids))}")
            print(f"  mistral decoded = {ascii(self.tok.decode(mistral_ids))}")
        self.assertEqual(serve_ids, mistral_ids, f"{name} differs; see diagnostics above")

    def test_5a_one_user(self):
        self._assert_mistral_exact("5a one user", [{"role": "user", "content": "Hello, how are you?"}])

    def test_5b_system_and_user(self):
        self._assert_mistral_exact("5b system and user", [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What can you do?"},
        ])

    def test_5c_user_assistant_user(self):
        self._assert_mistral_exact("5c user assistant user", [
            {"role": "user", "content": "Hello."},
            {"role": "assistant", "content": "I can help."},
            {"role": "user", "content": "Thank you."},
        ])

    def test_5d_tool_conversation(self):
        tools = [{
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
        messages = [
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": {"location": "Paris"}},
                }],
            },
            {"role": "tool", "content": "Sunny, 22°C.", "tool_call_id": "call_1"},
            {"role": "user", "content": "Thanks, what next?"},
        ]
        self._assert_mistral_exact("5d tool conversation", messages, tools=tools)

    def test_5e_assistant_reasoning(self):
        self._assert_mistral_exact("5e assistant reasoning", [
            {"role": "user", "content": "Explain briefly."},
            {
                "role": "assistant",
                "content": "Because it is simple.",
                "reasoning_content": "The question is straightforward.",
            },
            {"role": "user", "content": "Please continue."},
        ])

    def test_5f_system_tool_user(self):
        tools = [{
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
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the weather in Paris?"},
        ]
        self._assert_mistral_exact("5f system + tool + user", messages, tools=tools)

    def test_5g_nested_tools_and_two_turn_conversation(self):
        tools = [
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
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is the weather in Paris?"},
            {
                "role": "assistant",
                "content": "I will check the weather.",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": {"location": "Paris", "units": ["celsius"]},
                    },
                }],
            },
            {"role": "tool", "content": "Sunny, 22°C.", "tool_call_id": "call_1"},
            {"role": "user", "content": "What time is it in Moscow?"},
            {
                "role": "assistant",
                "content": "I will check the time too.",
                "tool_calls": [{
                    "id": "call_2",
                    "type": "function",
                    "function": {"name": "get_time", "arguments": {"zone": "Europe/Moscow"}},
                }],
            },
            {"role": "tool", "content": "12:00.", "tool_call_id": "call_2"},
            {"role": "user", "content": "Thanks."},
        ]
        self._assert_mistral_exact("5g nested tools and two turns", messages, tools=tools)

    def test_5h_two_calls_and_two_results(self):
        tools = [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
        ]
        messages = [
            {"role": "user", "content": "U0"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "f", "arguments": '{"x": 1}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "g", "arguments": {"y": "З"}},
                    },
                ],
            },
            {"role": "tool", "content": "two", "tool_call_id": "call_2"},
            {"role": "tool", "content": "one", "tool_call_id": "call_1"},
            {"role": "user", "content": "U1"},
        ]
        self._assert_mistral_exact("5h two calls and results", messages, tools=tools)

    def test_5i_two_system_messages(self):
        cases = [
            ("consecutive", [
                {"role": "system", "content": "A"},
                {"role": "system", "content": "B"},
                {"role": "user", "content": "U"},
            ]),
            ("non-first", [
                {"role": "user", "content": "U1"},
                {"role": "system", "content": "S"},
                {"role": "user", "content": "U2"},
            ]),
        ]
        for name, messages in cases:
            with self.subTest(name=name):
                self._assert_mistral_exact(f"5i two system messages: {name}", messages)

    def test_5j_reasoning_effort(self):
        messages = [{"role": "user", "content": "Hello."}]
        self._assert_mistral_exact("5j high", messages, reasoning_effort="high")
        # B-4: this tekken allows low/high/max; the reference rejects none.
        with self.assertRaises(InvalidRequestException):
            request = ChatCompletionRequest.from_openai(messages, reasoning_effort="none")
            self.mistral.encode_chat_completion(request)

    def test_5k_consecutive_messages(self):
        # mistral_common merges a run of user messages ("\n\n", empty ones skipped) and a run of assistant messages
        # (one </s>; [THINK] blocks and texts in order, adjacent texts "\n\n", tool calls last)
        def user(c):
            return {"role": "user", "content": c}

        def asst(c=None, r=None, calls=()):
            m = {"role": "assistant", "content": c}
            if r is not None:
                m["reasoning_content"] = r
            if calls:
                m["tool_calls"] = [{"id": i, "type": "function", "function": {"name": "f", "arguments": "{}"}}
                                   for i in calls]
            return m

        def result(i, c):
            return {"role": "tool", "tool_call_id": i, "content": c}

        cases = {
            "reasoning+text twice": [user("U"), asst("X", "R1"), asst("Y", "R2"), user("U2")],
            "reasoning+text, text": [user("U"), asst("X", "R1"), asst("Y"), user("U2")],
            "text, reasoning+text": [user("U"), asst("X"), asst("Y", "R2"), user("U2")],
            "reasoning only twice": [user("U"), asst(None, "R1"), asst(None, "R2"), user("U2")],
            "three texts": [user("U"), asst("X"), asst("Y"), asst("Z"), user("U2")],
            "empty, text": [user("U"), asst(""), asst("Y"), user("U2")],
            "calls in both, results reversed": [user("U"), asst("X", None, ["abcdefghi"]), asst("Y", None, ["bcdefghij"]),
                                                result("bcdefghij", "s"), result("abcdefghi", "r"), user("U2")],
            "users with an empty one": [user("a"), user(""), user("c")],
            "trailing spaces": [user("U"), asst("X  "), asst("Y"), user("U2")],
            "leading newline": [user("U"), asst("X"), asst("\nY"), user("U2")],
            "reasoning, trailing space": [user("U"), asst("X ", "R"), asst("Y"), user("U2")],
            "code": [user("U"), asst("def f():\n    return 1\n"), asst("    x = 2"), user("U2")],
            "users with spaces": [user("a \n"), user(" b")],
            "system then two users": [{"role": "system", "content": "S"}, user("a"), user("b")],
            "system between users": [user("a"), {"role": "system", "content": "S"}, user("b")],
        }
        for name, messages in cases.items():
            with self.subTest(name):
                self._assert_mistral_exact("5k " + name, messages)

    def test_5q_through_serve_frontend(self):
        # the requests go through serve's own conversion (frontend.openai_to_messages, family nemochonk) and the effort rule
        # of server.render_prompt, then the dialect: what serve really renders, against encode_chat_completion
        from serve import frontend
        frontend.use_family("nemochonk")
        try:
            def call(i, name="f", args="{}"):
                return {"id": i, "type": "function", "function": {"name": name, "arguments": args}}

            def asst(*calls, content=None):
                m = {"role": "assistant", "content": content}
                if calls:
                    m["tool_calls"] = list(calls)
                return m

            def res(i, content):
                return {"role": "tool", "tool_call_id": i, "content": content}

            u = lambda c: {"role": "user", "content": c}
            tools = [{"type": "function", "function": {"name": "f", "description": "d",
                                                       "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}}]
            cases = {
                "results reversed across two assistant messages": [u("U"), asst(call("abcdefghA")), asst(call("abcdefghB")),
                                                                   res("abcdefghB", "b"), res("abcdefghA", "a"), u("U2")],
                "a partial set of results": [u("U"), asst(call("abcdefghA"), call("abcdefghB"), call("abcdefghC")),
                                             res("abcdefghC", "c"), res("abcdefghA", "a"), u("U2")],
                "arguments that are a list": [u("U"), asst(call("abcdefghA", args="[1,2]")), res("abcdefghA", "r"), u("U2")],
                "arguments cut short": [u("U"), asst(call("abcdefghA", args='{"path": "a.t')), res("abcdefghA", "r"), u("U2")],
                "arguments compact with escapes": [u("U"), asst(call("abcdefghA", args='{"b":1,"a":1.50,"c":"\\u00e9\\/"}')),
                                                   res("abcdefghA", "r"), u("U2")],
                "tool content as text parts": [u("U"), asst(call("abcdefghA")),
                                               res("abcdefghA", [{"type": "text", "text": "p1"}, {"type": "text", "text": "p2"}]),
                                               u("U2")],
            }
            for name, messages in cases.items():
                for effort, ref_effort in (("high", "high"), ("medium", "high"), ("xhigh", "max")):
                    with self.subTest(f"{name} / {effort}"):
                        req = {"messages": messages, "tools": tools, "reasoning_effort": effort}
                        msgs, fn_tools, kwargs = frontend.openai_to_messages(req)
                        eff = "none" if kwargs.get("enable_thinking") is False else (kwargs.get("reasoning_effort") or "low")
                        got = self.tok.encode(render_v15_prompt(msgs, tools=fn_tools, reasoning_effort=str(eff)), parse_special=True)
                        ref = list(self.mistral.encode_chat_completion(
                            ChatCompletionRequest.from_openai(messages, tools=tools, reasoning_effort=ref_effort)).tokens)
                        self.assertEqual(got, ref, f"{name} / {effort}: serve differs from mistral_common")
        finally:
            frontend.use_family(None)

    def test_5r_content_parts_never_render_as_python(self):
        # a tool result that carried a picture stays a list of parts in serve: only its text reaches the prompt
        msgs = [{"role": "user", "content": "U"},
                {"role": "assistant", "content": None, "tool_calls": [{"id": "abcdefghA", "function": {"name": "f", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "abcdefghA",
                 "content": [{"type": "text", "text": "ok"}, {"type": "image_url", "image_url": {"url": "data:x"}}]}]
        text = render_v15_prompt(msgs, reasoning_effort="high")
        self.assertIn("[TOOL_RESULTS]ok[/TOOL_RESULTS]", text)
        self.assertNotIn("'type'", text)
        with self.assertRaises(ValueError):
            render_v15_prompt([{"role": "user", "content": "U"}], reasoning_effort="maximal")

    def test_6_streaming(self):
        text = "Привет, мир! Это потоковое декодирование русского текста."
        detokenizer = Detokenizer(self.tok)
        output = []
        for token_id in self.tok.encode(text):
            output.append(detokenizer.push(token_id))
        self.assertEqual("".join(output), text)

    def test_7_find_tekken(self):
        cfg = {"arch": "nemochonk", "tokenizer": str(WEIGHTS_FOLDER)}
        self.assertEqual(find_tekken(cfg, WEIGHTS_FOLDER), TEKKEN_FILE)
        self.assertIsNone(find_tekken({"arch": "qwen"}, WEIGHTS_FOLDER))


if __name__ == "__main__":
    unittest.main()
