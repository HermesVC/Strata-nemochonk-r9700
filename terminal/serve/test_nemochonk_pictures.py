"""CPU-only tests for NemoChonk pictures: tokens, grids, files and the fake engine protocol."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import time
import unittest
from pathlib import Path

from PIL import Image

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.tokens.tokenizers.image import ImageEncoder, SpecialImageIDs
import mistral_common.tokens.tokenizers.image as image_module

from serve.nemochonk_dialect import _image_block, render_v15_prompt
from serve.nemochonk_tokenizer import TekkenTokenizer
from serve import test_nemochonk_serve_e2e as _e2e
from serve import hy4_kind
from serve.server import MockEngine, Service
from serve.frontend import ChatTemplate

TEKKEN = Path(os.environ.get("FAKE_NC_TEKKEN", ""))


def picture(width: int, height: int, color=(1, 2, 3)) -> tuple[str, bytes]:
    buffer = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buffer, format="PNG")
    data = buffer.getvalue()
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii"), data


def damaged_picture(fmt: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (50, 90), (1, 2, 3)).save(buffer, format=fmt)
    data = buffer.getvalue()
    return data[:len(data) // 2]


def reference_messages(messages):
    out = []
    for message in messages:
        copied = dict(message)
        content = copied.get("content")
        if isinstance(content, list):
            parts = []
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image":
                    parts.append({"type": "image_url", "image_url": {"url": part["source"]}})
                else:
                    parts.append(part)
            copied["content"] = parts
        out.append(copied)
    return out


@unittest.skipUnless(TEKKEN.is_file(), "set FAKE_NC_TEKKEN to the model's tekken.json")
class NemoChonkPictureDialectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = TekkenTokenizer(TEKKEN)
        cls.mistral = MistralTokenizer.from_file(TEKKEN)
        # Pixels are irrelevant to token identity; the grid is still measured by mistral_common.
        image_module.transform_image = lambda image, new_size: __import__("numpy").zeros(
            (3, new_size[1], new_size[0]), dtype="float32"
        )
        cls.pictures = {}

    def make_picture(self, width, height, color=(1, 2, 3)):
        source, data = picture(width, height, color)
        self.pictures[source] = data
        return source

    def assert_exact(self, messages, effort="low", tools=None):
        data = {source: self.pictures[source] for source in self.pictures}
        sink = []
        rendered = render_v15_prompt(
            messages, tools=[t["function"] for t in tools] if tools else None,
            reasoning_effort=effort, picture_data=data, image_sink=sink,
            image_config=self.tok.image_config,
        )
        actual = self.tok.encode(rendered, parse_special=True)
        request = ChatCompletionRequest.from_openai(
            reference_messages(messages), tools=tools, reasoning_effort=effort
        )
        expected = list(self.mistral.encode_chat_completion(request).tokens)
        self.assertEqual(actual, expected)
        self.assertEqual(len(sink), sum(1 for m in messages for p in (m.get("content") or [])
                                        if isinstance(p, dict) and p.get("type") == "image"))

    def test_picture_alone_and_around_text(self):
        image = self.make_picture(50, 90)
        cases = [
            [{"type": "image", "source": image}],
            [{"type": "text", "text": "before"}, {"type": "image", "source": image}],
            [{"type": "image", "source": image}, {"type": "text", "text": "after"}],
            [{"type": "text", "text": "before"}, {"type": "image", "source": image},
             {"type": "text", "text": "after"}],
        ]
        for content in cases:
            with self.subTest(content=content):
                self.assert_exact([{"role": "user", "content": content}])

    def test_several_pictures_and_consecutive_users(self):
        first = self.make_picture(28, 28, (2, 3, 4))
        second = self.make_picture(50, 90, (5, 6, 7))
        self.assert_exact([{"role": "user", "content": [
            {"type": "text", "text": "two"}, {"type": "image", "source": first},
            {"type": "image", "source": second},
        ]}])
        self.assert_exact([
            {"role": "user", "content": [{"type": "image", "source": first}]},
            {"role": "user", "content": [{"type": "text", "text": "next"},
                                           {"type": "image", "source": second}]},
        ])

    def test_tool_results_with_pictures_in_call_order(self):
        tools = [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
        ]
        first = self.make_picture(28, 28, (8, 9, 10))
        second = self.make_picture(50, 90, (11, 12, 13))
        messages = [
            {"role": "user", "content": "look"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "b", "content": [
                {"type": "text", "text": "second"}, {"type": "image", "source": second},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": [
                {"type": "image", "source": first},
            ]},
        ]
        self.assert_exact(messages, tools=tools)

    def test_grid_rule_extremes(self):
        config = self.tok.image_config
        encoder = ImageEncoder(config, SpecialImageIDs(img=10, img_break=12, img_end=13))
        for width, height in [(1, 1), (28, 28), (50, 90), (301, 173), (280, 57),
                              (1540, 1), (1, 1540), (1541, 900), (4000, 3000)]:
            with self.subTest(size=(width, height)):
                source, data = picture(width, height)
                with Image.open(io.BytesIO(data)) as image:
                    cols, rows = encoder._image_to_num_tokens(image)
                block = _image_block(data, config)
                self.assertEqual(block.count("[IMG]"), rows * cols)
                self.assertEqual(block.count("[IMG_BREAK]"), rows - 1)
                self.assertEqual(block.count("[IMG_END]"), 1)

    def test_protocol_path_escaping(self):
        self.assertEqual(hy4_kind.encode_path("a b%c"), "a%20b%25c")
        self.assertEqual(hy4_kind.decode_path("a%20b%25c"), "a b%c")

    def test_no_vision_refuses_user_and_notes_tool_picture(self):
        image = self.make_picture(28, 28)
        engine = MockEngine(self.tok, "ok", max_context=400000)
        engine.nemochonk_engine = True
        engine.hy4_engine = False
        engine.info = {}
        service = Service(engine, self.tok, ChatTemplate(Path("serve/chat_template.jinja")))
        with self.assertRaises(ValueError):
            service.encode_prompt([{"role": "user", "content": [{"type": "image", "source": image}]}], None, {})
        ids = service.encode_prompt([{"role": "tool", "tool_call_id": "a",
                                      "content": [{"type": "image", "source": image}]}], None, {})
        self.assertNotIn(10, ids)
        self.assertIn("image omitted", self.tok.decode(ids))

    def test_assistant_picture_is_refused_and_literal_img_stays_text(self):
        image = self.make_picture(28, 28)
        with self.assertRaises(ValueError):
            render_v15_prompt([{"role": "assistant", "content": [{"type": "image", "source": image}]}],
                              picture_data={image: self.pictures[image]}, image_config=self.tok.image_config)
        engine = MockEngine(self.tok, "ok", max_context=400000)
        engine.nemochonk_engine = True
        engine.hy4_engine = False
        engine.info = {"images": 1}
        service = Service(engine, self.tok, ChatTemplate(Path("serve/chat_template.jinja")))
        ids = service.encode_prompt([{"role": "user", "content": "literal [IMG]"}], None, {})
        self.assertNotIn(10, ids)


@unittest.skipUnless(TEKKEN.is_file(), "set FAKE_NC_TEKKEN to the model's tekken.json")
class NemoChonkPictureServeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_images = os.environ.get("FAKE_NC_IMAGES")
        old_delay = os.environ.get("FAKE_NC_DELAY")
        os.environ["FAKE_NC_IMAGES"] = "1"
        os.environ["FAKE_NC_DELAY"] = "1"
        image_module.transform_image = lambda image, new_size: __import__("numpy").zeros(
            (3, new_size[1], new_size[0]), dtype="float32"
        )
        try:
            _e2e.NemoChonkServeE2E.setUpClass()
        finally:
            for key, old in (("FAKE_NC_IMAGES", old_images), ("FAKE_NC_DELAY", old_delay)):
                if old is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = old

    @classmethod
    def tearDownClass(cls):
        _e2e.NemoChonkServeE2E.tearDownClass()

    @classmethod
    def post(cls, path, body):
        return _e2e.NemoChonkServeE2E.post_json(path, body)

    @classmethod
    def gen(cls):
        return _e2e.NemoChonkServeE2E.last_gen()

    @classmethod
    def image_log(cls):
        image_log = Path(str(_e2e.NemoChonkServeE2E.log_path) + ".images.log")
        if not image_log.exists():
            return []
        return [line for line in image_log.read_text(encoding="utf-8").splitlines()
                if line.startswith("IMAGE ")]

    def assert_files_gone(self):
        for line in self.image_log():
            path = Path(line.split(" ", 2)[2])
            self.assertFalse(path.exists(), path)

    @staticmethod
    def logged_ids(gen):
        return [int(x) for x in gen.split()[-1].split(",") if x]

    @staticmethod
    def picture_blocks(ids):
        blocks = []
        i = 0
        while i < len(ids):
            if ids[i] != 10:
                i += 1
                continue
            start = i
            while i < len(ids) and ids[i] == 10:
                i += 1
            if i == start:
                raise AssertionError("empty picture row")
            cols = i - start
            rows = 1
            while i < len(ids) and ids[i] == 12:
                i += 1
                start = i
                while i < len(ids) and ids[i] == 10:
                    i += 1
                if i == start or i - start != cols:
                    raise AssertionError("malformed picture row")
                rows += 1
            if i >= len(ids) or ids[i] != 13:
                raise AssertionError("unterminated picture block")
            i += 1
            blocks.append((rows, cols))
        return blocks

    def assert_prompt_and_image_order(self, body, expected_data):
        before = len(self.image_log())
        status, raw = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        ids = self.logged_ids(self.gen())
        request = ChatCompletionRequest.from_openai(
            body["messages"], tools=body.get("tools"), reasoning_effort=body.get("reasoning_effort", "low")
        )
        expected = list(MistralTokenizer.from_file(TEKKEN).encode_chat_completion(request).tokens)
        self.assertEqual(ids, expected)
        logged = self.image_log()[before:]
        self.assertEqual([line.split()[1] for line in logged],
                         [hashlib.sha256(data).hexdigest() for data in expected_data])
        encoder = ImageEncoder(TekkenTokenizer(TEKKEN).image_config,
                               SpecialImageIDs(img=10, img_break=12, img_end=13))
        expected_blocks = []
        for data in expected_data:
            with Image.open(io.BytesIO(data)) as image:
                image.load()
                cols, rows = encoder._image_to_num_tokens(image)
            expected_blocks.append((rows, cols))
        self.assertEqual(self.picture_blocks(ids), expected_blocks)
        self.assert_files_gone()

    def test_round_trip_second_turn_and_token_count(self):
        source, _ = picture(50, 90)
        body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": source}},
        ]}])
        status, raw = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        prompt_ids = [int(x) for x in self.gen().split()[-1].split(",") if x]
        first_hash = self.image_log()[-1].split()[1]
        self.assert_files_gone()
        status, raw = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        self.assertEqual(self.image_log()[-1].split()[1], first_hash)
        self.assert_files_gone()
        before = len(_e2e.NemoChonkServeE2E.log_path.read_text(encoding="utf-8").splitlines())
        count_tools = [{"name": t["function"]["name"], "description": t["function"].get("description", ""),
                        "input_schema": t["function"]["parameters"]} for t in body["tools"]]
        status, raw = self.post("/v1/messages/count_tokens", {
            "model": "nemochonk-nano", "messages": body["messages"], "tools": count_tools,
            "reasoning_effort": body["reasoning_effort"],
        })
        self.assertEqual(status, 200, raw)
        self.assertEqual(__import__("json").loads(raw)["input_tokens"], len(prompt_ids))
        after = _e2e.NemoChonkServeE2E.log_path.read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(after), before)
        self.assert_files_gone()

    def test_prompt_order_matches_blocks_and_hashes(self):
        first, first_data = picture(28, 28, (8, 9, 10))
        second, second_data = picture(50, 90, (11, 12, 13))
        tools = [
            {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}},
            {"type": "function", "function": {"name": "g", "parameters": {"type": "object"}}},
        ]
        messages = [
            {"role": "user", "content": "look"},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
            ]},
            {"role": "tool", "tool_call_id": "b", "content": [
                {"type": "text", "text": "second"}, {"type": "image_url", "image_url": {"url": second}},
            ]},
            {"role": "tool", "tool_call_id": "a", "content": [
                {"type": "image_url", "image_url": {"url": first}},
            ]},
        ]
        body = _e2e.NemoChonkServeE2E.pi_body(
            messages=messages, tools=tools, reasoning_effort="low", max_tokens=32
        )
        self.assert_prompt_and_image_order(body, [first_data, second_data])

        source, data = picture(50, 90, (14, 15, 16))
        body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "user", "content": [
            {"type": "text", "text": "before"}, {"type": "image_url", "image_url": {"url": source}},
        ]}], reasoning_effort="low", max_tokens=32)
        self.assert_prompt_and_image_order(body, [data])

    def test_damaged_picture_user_and_tool(self):
        for fmt, mime in (("PNG", "image/png"), ("JPEG", "image/jpeg")):
            data = damaged_picture(fmt)
            source = "data:" + mime + ";base64," + base64.b64encode(data).decode("ascii")
            user_body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": source}},
            ]}], reasoning_effort="low", max_tokens=32)
            status, raw = self.post("/v1/chat/completions", user_body)
            self.assertEqual(status, 400, raw)
            self.assertIn("could not be read", raw)

            tool_body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "tool", "tool_call_id": "a", "content": [
                {"type": "image_url", "image_url": {"url": source}},
            ]}], tools=None, reasoning_effort="low", max_tokens=32)
            status, raw = self.post("/v1/chat/completions", tool_body)
            self.assertEqual(status, 200, raw)
            ids = self.logged_ids(self.gen())
            self.assertNotIn(10, ids)
            self.assertIn("image omitted", TekkenTokenizer(TEKKEN).decode(ids))
            status, raw = self.post("/v1/messages/count_tokens", {
                "model": "nemochonk-nano", "messages": tool_body["messages"],
                "reasoning_effort": "low",
            })
            self.assertEqual(status, 200, raw)
            self.assertEqual(__import__("json").loads(raw)["input_tokens"], len(ids))
            self.assert_files_gone()

    def test_error_cleanup(self):
        good, _ = picture(28, 28)
        bad = "data:image/png;base64,not-base64"
        body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": good}},
            {"type": "image_url", "image_url": {"url": bad}},
        ]}])
        status, raw = self.post("/v1/chat/completions", body)
        self.assertEqual(status, 400, raw)
        self.assert_files_gone()

    def test_disconnect_cleanup(self):
        import http.client
        source, _ = picture(28, 28)
        body = _e2e.NemoChonkServeE2E.pi_body(messages=[{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": source}},
        ]}], max_tokens=32)
        before = len(self.image_log())
        connection = http.client.HTTPConnection("127.0.0.1", _e2e.NemoChonkServeE2E.port, timeout=10)
        connection.request("POST", "/v1/chat/completions", body=__import__("json").dumps(body), headers={
            "Content-Type": "application/json", "Authorization": "Bearer local",
        })
        path = None
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            lines = self.image_log()
            if len(lines) > before:
                path = Path(lines[-1].split(" ", 2)[2])
                if path.exists():
                    break
            time.sleep(0.02)
        self.assertIsNotNone(path, "the fake engine did not log the picture")
        self.assertTrue(path.exists(), "the picture was not present while the engine worked")
        connection.close()
        deadline = time.monotonic() + 10
        while path.exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertFalse(path.exists(), "the disconnected request left its picture behind")
        self.assert_files_gone()


if __name__ == "__main__":
    unittest.main()
