"""End-to-end serve tests using only the CPU fake NemoChonk engine.

Run from ``terminal`` with the project virtual-environment Python::

    python -m unittest serve.test_nemochonk_serve_e2e -v

The serve process uses a socket-selected port, never 8095, and is terminated in
``tearDownClass`` (and on a startup failure).
"""
from __future__ import annotations

import http.client
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer


TEKKEN = Path(os.environ.get("FAKE_NC_TEKKEN", ""))
WEIGHTS = TEKKEN.parent
FAKE = Path(__file__).with_name("fake_strata_nemochonk.py")
AUTH = {"Authorization": "Bearer local"}


def free_port() -> int:
    """Return a free loopback port, explicitly excluding the user's 8095."""
    while True:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        if port != 8095:
            return port


@unittest.skipUnless(TEKKEN.is_file(), "set FAKE_NC_TEKKEN to the model's tekken.json to run the serve end-to-end tests")
class NemoChonkServeE2E(unittest.TestCase):
    maxDiff = None

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.proc = None
        cls.server_output = ""
        cls.pi_response = None
        cls.pi_gen = None
        cls.log_path = cls.dir / "fake-gen.log"
        cls.log_path.write_text("", encoding="utf-8")
        try:
            cls._start_serve()
        except BaseException:
            cls.stop_serve()
            cls.tmp.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        try:
            cls.stop_serve()
        finally:
            cls.tmp.cleanup()

    @classmethod
    def stop_serve(cls):
        """Terminate, then kill if needed; also retain output for diagnostics."""
        proc = cls.proc
        cls.proc = None
        if proc is None:
            return
        try:
            if proc.poll() is None:
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=15)
                    except subprocess.TimeoutExpired:
                        pass
        finally:
            try:
                cls.server_output = proc.stdout.read() or "" if proc.stdout else ""
            except (OSError, ValueError):
                pass
            try:
                if proc.stdout:
                    proc.stdout.close()
            except (OSError, ValueError):
                pass

    @classmethod
    def _start_serve(cls):
        if os.name == "nt":
            exe = cls.dir / "strata-nemochonk-fake.bat"
            exe.write_text(f'@"{sys.executable}" "{FAKE}" %*\r\n', encoding="utf-8")
        else:
            exe = cls.dir / "strata-nemochonk-fake"
            exe.write_text(
                f"#!{sys.executable}\n"
                "import runpy, sys\n"
                f"sys.argv[0] = {str(FAKE)!r}\n"
                f"runpy.run_path({str(FAKE)!r}, run_name='__main__')\n",
                encoding="utf-8",
            )
            exe.chmod(0o700)

        cls.port = free_port()
        config = {
            "arch": "nemochonk",
            "exe": str(exe),
            "args": [
                "--model", str(WEIGHTS), "--ctx", "400000", "--kv", "q8",
                "--chunk", "4096", "--elastic", "1", "--mtp", "1",
                "--mtp-depth", "3", "--mtp-adaptive", "1", "--cpu-threads", "6",
                "--vram-reserve-gb", "1.0",
            ],
            "tokenizer": str(WEIGHTS),
            "model_name": "nemochonk-nano",
            "sampling": {"temperature": 1.0, "top_p": 1.0, "min_p": 0.005},
            "cwd": str(cls.dir),
            "log": str(cls.dir / "engine.log"),
        }
        cls.config_path = cls.dir / "strata-nemochonk-test.json"
        cls.config_path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")

        env = {key: value for key, value in os.environ.items()
               if key.upper() not in {
                   "PYTHONPATH", "PYTHONHOME", "STRATA_API_KEY", "STRATA_TELEMETRY_KEY",
                   "STRATA_ALLOWED_HOSTS", "STRATA_STRICT_MODEL",
               }}
        env.update({
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONIOENCODING": "utf-8",
            "STRATA_NO_PRESET": "1",
            "STRATA_DATA_DIR": str(cls.dir / "data"),
            "FAKE_NC_LOG": str(cls.log_path),
            "FAKE_NC_TEKKEN": str(TEKKEN),
            # The fake is CPU-only; make that explicit for any child library.
            "CUDA_VISIBLE_DEVICES": "",
            "HIP_VISIBLE_DEVICES": "",
        })
        command = [
            sys.executable, "-m", "serve.server", "--engine", "strata",
            "--config", str(cls.config_path), "--host", "127.0.0.1",
            "--port", str(cls.port),
        ]
        cls.proc = subprocess.Popen(
            command,
            cwd=str(TERMINAL),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if cls.proc.poll() is not None:
                cls.stop_serve()
                raise RuntimeError(
                    f"serve exited with {cls.proc.returncode if cls.proc else 'unknown'}:\n"
                    f"{cls.server_output[-5000:]}"
                )
            try:
                status, _headers, raw = cls.http("GET", "/v1/models", timeout=2)
                if status == 200:
                    return
            except (OSError, http.client.HTTPException):
                pass
            time.sleep(0.25)
        cls.stop_serve()
        raise RuntimeError(f"serve did not answer /v1/models within 120 s:\n{cls.server_output[-5000:]}")

    @classmethod
    def http(cls, method, path, body=None, headers=None, timeout=90):
        connection = http.client.HTTPConnection("127.0.0.1", cls.port, timeout=timeout)
        try:
            payload = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
            request_headers = dict(headers or {})
            if body is not None:
                request_headers["Content-Type"] = "application/json"
            connection.request(method, path, body=payload, headers=request_headers)
            response = connection.getresponse()
            raw = response.read()
            return response.status, dict(response.getheaders()), raw
        finally:
            connection.close()

    @classmethod
    def post_json(cls, path, body, headers=None):
        merged = {**AUTH, **(headers or {})}
        status, _response_headers, raw = cls.http("POST", path, body, merged)
        return status, raw.decode("utf-8", errors="replace")

    @classmethod
    def get_json(cls, path):
        status, _response_headers, raw = cls.http("GET", path, headers=AUTH)
        return status, raw.decode("utf-8", errors="replace")

    @classmethod
    def last_gen(cls):
        lines = [line for line in cls.log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not lines:
            raise AssertionError("the fake engine logged no GEN line")
        return lines[-1]

    @classmethod
    def gen_keys(cls, line):
        fields = line.split()
        if not fields or fields[0] != "GEN" or len(fields) < 3:
            raise AssertionError(f"not a GEN line: {line}")
        return {
            key: value
            for key, value in (field.split("=", 1) for field in fields[2:-1] if "=" in field)
        }

    @classmethod
    def pi_body(cls, **changes):
        body = {
            "model": "nemochonk-nano",
            "messages": [
                {"role": "system", "content": "You are a concise assistant."},
                {"role": "user", "content": "What is the weather in Paris?"},
            ],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location.",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                        "required": ["location"],
                    },
                },
            }],
            "reasoning_effort": "high",
            "temperature": 1,
            "top_p": 1,
            "min_p": 0.005,
            "max_tokens": 512,
        }
        body.update(changes)
        return body

    @classmethod
    def pi_result(cls):
        if cls.pi_response is None:
            status, raw = cls.post_json("/v1/chat/completions", cls.pi_body())
            if status != 200:
                raise AssertionError(f"Pi-shaped request returned {status}: {raw}")
            cls.pi_response = json.loads(raw)
            cls.pi_gen = cls.last_gen()
        return cls.pi_response, cls.pi_gen

    @classmethod
    def plain_request(cls):
        status, raw = cls.post_json("/v1/chat/completions", {
            "model": "nemochonk-nano",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 512,
        })
        if status != 200:
            raise AssertionError(f"plain request returned {status}: {raw}")
        return json.loads(raw)

    def test_01_models(self):
        status, raw = self.get_json("/v1/models")
        self.assertEqual(status, 200, raw)
        models = json.loads(raw)["data"]
        self.assertIn("nemochonk-nano", [model["id"] for model in models])

    def test_02_pi_request(self):
        response, _gen = self.pi_result()
        message = response["choices"][0]["message"]
        call = message["tool_calls"][0]["function"]
        self.assertEqual(call["name"], "get_weather")
        self.assertEqual(json.loads(call["arguments"]), {"location": "Paris"})
        reasoning = message.get("reasoning_content") or message.get("reasoning") or ""
        self.assertIn("Need the weather.", reasoning)

    def test_03_prompt_ids(self):
        _response, gen = self.pi_result()
        request = ChatCompletionRequest.from_openai(
            self.pi_body()["messages"], tools=self.pi_body()["tools"], reasoning_effort="high"
        )
        expected = list(MistralTokenizer.from_file(TEKKEN).encode_chat_completion(request).tokens)
        fields = gen.split()
        actual = [int(value) for value in fields[-1].split(",") if value]
        self.assertEqual(actual, expected)
        keys = self.gen_keys(gen)
        self.assertEqual(keys.get("temperature"), "1.0")
        self.assertEqual(keys.get("min_p"), "0.005")
        self.assertNotIn("top_p", keys)
        print("GEN:", gen)

    def test_03b_top_p(self):
        status, raw = self.post_json("/v1/chat/completions", self.pi_body(top_p=0.9))
        self.assertEqual(status, 200, raw)
        keys = self.gen_keys(self.last_gen())
        self.assertEqual(keys.get("top_p"), "0.9")
        print("GEN:", self.last_gen())

    def test_03c_config_sampling(self):
        body = self.pi_body()
        for key in ("temperature", "top_p", "min_p"):
            body.pop(key, None)
        status, raw = self.post_json("/v1/chat/completions", body)
        self.assertEqual(status, 200, raw)
        gen = self.last_gen()
        keys = self.gen_keys(gen)
        self.assertEqual(keys.get("temperature"), "1.0")
        self.assertEqual(keys.get("min_p"), "0.005")
        self.assertNotIn("top_p", keys)
        print("GEN:", gen)

    def test_04_stream(self):
        nonstream, _gen = self.pi_result()
        status, _headers, raw = self.http(
            "POST", "/v1/chat/completions", self.pi_body(stream=True), {**AUTH}
        )
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        events = []
        for line in raw.decode("utf-8", errors="replace").splitlines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload and payload != "[DONE]":
                events.append(json.loads(payload))
        content = "".join(
            (event.get("choices") or [{}])[0].get("delta", {}).get("content") or ""
            for event in events
        )
        reasoning = "".join(
            (event.get("choices") or [{}])[0].get("delta", {}).get("reasoning_content") or ""
            for event in events
        )
        calls = {}
        for event in events:
            for choice in event.get("choices") or []:
                for call in choice.get("delta", {}).get("tool_calls") or []:
                    index = call.get("index", 0)
                    current = calls.setdefault(index, {"name": "", "arguments": ""})
                    function = call.get("function") or {}
                    if function.get("name"):
                        current["name"] += function["name"]
                    current["arguments"] += function.get("arguments") or ""
        self.assertEqual(content, nonstream["choices"][0]["message"].get("content") or "")
        self.assertIn("Need the weather.", reasoning)
        self.assertEqual(calls[0]["name"], "get_weather")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"location": "Paris"})

    def test_05_plain(self):
        response = self.plain_request()
        message = response["choices"][0]["message"]
        self.assertEqual(message["content"], "Hello from the fake engine!")

    def test_06_metrics(self):
        # Make this test independent when it is run alone for the mutation check.
        self.plain_request()
        status, raw = self.get_json("/metrics")
        self.assertEqual(status, 200, raw)
        metrics = json.loads(raw)
        print("live =", json.dumps(metrics["live"], sort_keys=True))
        print("engine =", json.dumps(metrics["engine"], sort_keys=True))
        last = metrics["requests"][0]
        self.assertEqual(last["hit_rate"], round(5000 / 7000, 3))
        self.assertEqual(last["pcie_share"], round(1000 / 8000, 3))
        self.assertIsNotNone(last.get("decode_tok_s"))

    def test_07_monitor(self):
        status, headers, raw = self.http("GET", "/")
        self.assertEqual(status, 200, raw.decode("utf-8", errors="replace"))
        self.assertIn("text/html", headers.get("Content-Type", headers.get("content-type", "")))
        self.assertIn(b"<html", raw.lower())

    def test_08_vram(self):
        status, raw = self.post_json("/v1/vram", {"reserve_mib": 1024})
        self.assertEqual(status, 400, raw)
        self.assertIn("cannot resize its VRAM use", raw)
        # A refusal must not kill or desynchronize the fake engine.
        response = self.plain_request()
        self.assertEqual(response["choices"][0]["message"]["content"], "Hello from the fake engine!")


if __name__ == "__main__":
    unittest.main()
