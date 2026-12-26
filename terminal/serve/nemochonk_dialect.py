"""Mistral 5 NemoChonk (Tekken v15) dialect translator for serve's OutputParser.

Translates Mistral v15 output tags into typed `("reasoning" | "content", text)` channels
(via `feed_channels()`) and into `<think>` / `<tool_call>` text (via `feed()`):
- `[THINK]...[/THINK]` -> reasoning channel (inside `[THINK]`, `[TOOL_CALLS]` / `[CALLS]` stay
  literal reasoning text and never swallow `[/THINK]`)
- `[TOOL_CALLS]NAME[ARGS]{...}` (and legacy `[CALLS]NAME[ARGS]{...}`) ->
  `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>`
"""

from __future__ import annotations

import json

THINK_OPEN, THINK_CLOSE = "[THINK]", "[/THINK]"
TOOL_CALLS_TAG, CALLS_TAG, ARGS_TAG = "[TOOL_CALLS]", "[CALLS]", "[ARGS]"
_TAGS = (THINK_OPEN, THINK_CLOSE, TOOL_CALLS_TAG, CALLS_TAG)
_NAME_TAGS = (ARGS_TAG, TOOL_CALLS_TAG, CALLS_TAG, THINK_OPEN, THINK_CLOSE)
_CALL_ABORT_TAGS = (TOOL_CALLS_TAG, CALLS_TAG, THINK_OPEN, THINK_CLOSE)
_MAX_TAG = max(len(t) for t in _TAGS)
_MAX_CALL_NAME_CHARS = 256
_MAX_BAD_JSON_CHARS = 256
_MAX_ARGS_WS_CHARS = 64
_MAX_ARGS_CHARS = 512 * 1024

EFFORT = {
    "none": None,
    "off": None,
    "minimal": "low",     # this tokenizer takes only low / high / max (mistral_common's model settings); Pi and the engine
    "disabled": None,     # map minimal -> low and medium -> high the same way
    "false": None,
    "low": "low",
    "medium": "high",
    "high": "high",
    "xhigh": "max",
    "max": "max",
    "maximum": "max",
}


def _text(content) -> str:
    """A message's content as V15 reads it: a string as it is, a list of parts as its text parts joined with "" (an image
    part has no text here: this engine reads no pictures)."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(str(p.get("text") or "") for p in content
                       if isinstance(p, dict) and p.get("type") in (None, "text", "input_text"))
    return str(content)


_IMAGE_PART_TYPES = {"image"}
_TEXT_PART_TYPES = {None, "text", "input_text"}


def _content_chunks(content) -> list[dict]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"kind": "text", "text": content}] if content else []
    if not isinstance(content, list):
        return []
    out: list[dict] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        kind = part.get("type")
        if kind in _IMAGE_PART_TYPES:
            out.append({"kind": "image", "source": part["source"]})
        elif kind in _TEXT_PART_TYPES:
            out.append({"kind": "text", "text": part.get("text") or ""})
    return out


def _aggregate_chunks(contents, msg_join: str = "\n\n", chunk_join: str = "") -> list[dict] | str:
    """The V15 content coalescing rule, retaining image chunks and their order."""
    all_content: list[dict] = []
    current: list[str] = []

    def flush() -> None:
        if current:
            all_content.append({"kind": "text", "text": "".join(current)})
            current.clear()

    for content in contents:
        chunks = _content_chunks(content)
        needs_message_separator = bool(current)
        if not chunks:
            continue
        for chunk in chunks:
            if chunk["kind"] == "text":
                text = chunk["text"]
                if not text:
                    continue
                if not current:
                    join = ""
                elif needs_message_separator:
                    join = msg_join
                else:
                    join = chunk_join
                current.append(join + text)
                needs_message_separator = False
            else:
                flush()
                all_content.append(chunk)
    if not all_content:
        return "".join(current)
    flush()
    return all_content


def _maybe_put_image_first(chunks: list[dict]) -> list[dict]:
    if len(chunks) >= 2 and chunks[-1]["kind"] == "image" and all(c["kind"] == "text" for c in chunks[:-1]):
        return [chunks[-1], *chunks[:-1]]
    return list(chunks)


def _contains_image(messages: list[dict]) -> bool:
    return any(c["kind"] == "image" for m in messages for c in _content_chunks(m.get("content")))


def _image_block(data: bytes, image_config) -> str:
    from io import BytesIO
    from PIL import Image
    from mistral_common.tokens.tokenizers.image import ImageConfig, ImageEncoder, SpecialImageIDs

    if isinstance(image_config, dict):
        image_config = ImageConfig(**image_config)
    if image_config is None:
        raise ValueError("the tokenizer has no image configuration")
    try:
        with Image.open(BytesIO(data)) as image:
            image.load()
            encoder = ImageEncoder(image_config, SpecialImageIDs(img=10, img_break=12, img_end=13))
            cols, rows = encoder._image_to_num_tokens(image)
    except Exception as error:
        raise ValueError(f"the picture could not be read ({error})") from error
    return ("[IMG]" * cols + "[IMG_BREAK]") * (rows - 1) + \
           ("[IMG]" * cols + "[IMG_END]")


def _prepare_image_messages(messages: list[dict], picture_data, image_sink, image_config) -> list[dict]:
    """Replace normalized image chunks by their literal special-token blocks.

    This runs after V15 tool-result ordering, so the sink has the exact order of the
    picture blocks in the final prompt.
    """
    prepared: list[dict] = []
    image_index = 0

    def render(chunks: list[dict], tool_result: bool = False) -> str:
        nonlocal image_index
        chunks = _maybe_put_image_first(chunks)
        out: list[str] = []
        for chunk in chunks:
            if chunk["kind"] == "text":
                out.append(chunk["text"])
                continue
            current_index = image_index
            image_index += 1
            source = chunk["source"]
            if isinstance(picture_data, dict):
                data = picture_data.get(source)
                if data is None and isinstance(source, bytes):
                    data = source
            elif isinstance(picture_data, (list, tuple)):
                data = picture_data[current_index] if current_index < len(picture_data) else None
            else:
                data = None
            if data is None:
                if tool_result:
                    out.append("[image omitted: picture data is missing]")
                    continue
                raise ValueError(f"picture data is missing for {source!r}")
            try:
                block = _image_block(bytes(data), image_config)
            except ValueError as error:
                if tool_result:
                    out.append(f"[image omitted: {error}]")
                    continue
                raise
            if image_sink is not None:
                image_sink.append(source)
            out.append(block)
        return "".join(out)

    i = 0
    while i < len(messages):
        message = messages[i]
        role = message.get("role", "")
        if role == "user":
            end = i + 1
            while end < len(messages) and messages[end].get("role") == "user":
                end += 1
            chunks = _aggregate_chunks([m.get("content") for m in messages[i:end]], "\n\n", "")
            if isinstance(chunks, str):
                chunks = [{"kind": "text", "text": chunks}] if chunks else []
            copied = dict(message)
            copied["content"] = render(chunks)
            prepared.append(copied)
            i = end
            continue
        if role == "tool":
            chunks = _aggregate_chunks([message.get("content")], "\n\n", "")
            if isinstance(chunks, str):
                chunks = [{"kind": "text", "text": chunks}] if chunks else []
            copied = dict(message)
            copied["content"] = render(chunks, tool_result=True)
            prepared.append(copied)
        elif role == "assistant":
            if any(c["kind"] == "image" for c in _content_chunks(message.get("content"))):
                raise ValueError("pictures in assistant messages are not supported")
            prepared.append(message)
        else:
            if any(c["kind"] == "image" for c in _content_chunks(message.get("content"))):
                raise ValueError("pictures in system messages are not supported")
            prepared.append(message)
        i += 1
    return prepared


def render_v15_prompt(
    messages: list[dict],
    tools: list[dict] | None = None,
    reasoning_effort: str = "low",
    picture_data=None,
    image_sink: list | None = None,
    image_config=None,
) -> str:
    """Render OpenAI-style messages using mistral_common's InstructTokenizerV15 layout (2026-12-20).

    System messages stay in their original positions, tools and model settings
    precede the first user message, and assistant/tool turns use the V15 markers.
    The trailing `[THINK][/THINK]` behavior for `reasoning_effort == "none"` is
    retained for serve's existing effort handling.
    """
    from mistral_common.protocol.instruct.tool_calls import Tool

    parts: list[str] = ["<s>"]
    rendered_tools = None
    if tools:
        rendered_tools = [
            tool.model_dump(exclude={"function": {"strict": True}})
            # serve's frontends hand over function objects ({"name", "description", "parameters"}, frontend.py
            # strips the OpenAI {"type": "function", "function": ...} envelope): wrap them back for Tool
            for tool in (Tool.from_openai({"type": "function", "function": fn}) for fn in tools)
        ]

    settings_chunk = ""
    # the levels this tokenizer accepts are low / high / max (+ serve's thinking-off "none"); the usual synonyms map onto
    # them, anything else is refused rather than shown to the model as a setting it never saw
    reasoning_effort = {"xhigh": "max", "medium": "high", "minimal": "low"}.get(reasoning_effort, reasoning_effort)
    if reasoning_effort not in (None, "", "none", "low", "high", "max"):
        raise ValueError(f"reasoning_effort {reasoning_effort!r}: this model takes none, low, high or max")
    if reasoning_effort and reasoning_effort != "none":
        eff = reasoning_effort
        settings_chunk = (
            "[MODEL_SETTINGS]"
            + json.dumps({"reasoning_effort": eff}, ensure_ascii=False)
            + "[/MODEL_SETTINGS]"
        )

    # V15 (mistral_common normalize.py _aggregate_messages) orders each group of tool results by the calls the assistant
    # groups before it made: the call ids of every assistant group are appended, the list is cleared only after a tool
    # group (a user or system message in between keeps it); results whose id matches no call keep their order after them.
    render_messages = list(messages)
    latest_call_ids: list[str] = []
    i = 0
    while i < len(messages):
        role = messages[i].get("role", "")
        if role == "assistant":
            latest_call_ids.extend(tc.get("id") or "null" for tc in messages[i].get("tool_calls") or [])
        elif role == "tool":
            end = i
            while end < len(messages) and messages[end].get("role", "") == "tool":
                end += 1
            rank = {call_id: index for index, call_id in enumerate(latest_call_ids)}
            order = sorted(
                range(i, end),
                key=lambda index: rank.get(messages[index].get("tool_call_id") or "null", float("inf")),
            )
            render_messages[i:end] = [messages[index] for index in order]
            latest_call_ids = []
            i = end
            continue
        i += 1

    if _contains_image(messages):
        render_messages = _prepare_image_messages(render_messages, picture_data, image_sink, image_config)
        messages = render_messages

    # V15 (mistral_common's normalizer) merges a run of user messages into one [INST] (non-empty contents joined
    # with "\n\n") and a run of assistant messages into one turn ending in a single </s>: per message its
    # [THINK] block then its text, adjacent texts joined with "\n\n", all tool calls after them.
    merged: list[dict] = []
    for m in render_messages:
        role = m.get("role", "")
        prev = merged[-1] if merged else None
        if role == "user":
            text = _text(m.get("content"))
            if prev is not None and prev["role"] == "user":
                if text:
                    prev["content"] = prev["content"] + "\n\n" + text if prev["content"] else text
                continue
            merged.append({"role": "user", "content": text})
        elif role == "assistant":
            if prev is None or prev["role"] != "assistant":
                prev = {"role": "assistant", "segments": [], "tool_calls": []}
                merged.append(prev)
            if m.get("reasoning_content"):
                prev["segments"].append(("think", m["reasoning_content"]))
            if _text(m.get("content")):
                prev["segments"].append(("text", _text(m.get("content"))))
            prev["tool_calls"].extend(m.get("tool_calls") or [])
        else:
            merged.append(m)

    first_user_seen = False
    for m in merged:
        role = m.get("role", "")
        if role in ("system", "developer"):
            content = m.get("content")
            if content is not None:
                parts.append(f"[SYSTEM_PROMPT]{_text(content)}[/SYSTEM_PROMPT]")
            continue
        if role == "user" and not first_user_seen:
            first_user_seen = True
            if rendered_tools is not None:
                parts.append(
                    "[AVAILABLE_TOOLS]"
                    + json.dumps(rendered_tools, ensure_ascii=False)
                    + "[/AVAILABLE_TOOLS]"
                )
            parts.append(settings_chunk)
        content = _text(m.get("content"))
        if role == "assistant":
            last_kind = None
            for kind, text in m["segments"]:
                if kind == "think":
                    parts.append(f"[THINK]{text}[/THINK]")
                else:
                    parts.append(("\n\n" if last_kind == "text" else "") + text)
                last_kind = kind
            for tc in m["tool_calls"]:
                fn = tc.get("function") or tc
                name = fn.get("name", "")
                args = fn.get("arguments", {})
                if args is None or args == "":
                    args = {}
                elif isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except (ValueError, RecursionError):
                        pass
                args = json.dumps(args, ensure_ascii=False)
                parts.append(f"[TOOL_CALLS]{name}[ARGS]{args}")
            parts.append("</s>")
        elif role == "tool":
            parts.append(f"[TOOL_RESULTS]{content}[/TOOL_RESULTS]")
        else:
            parts.append(f"[INST]{content}[/INST]")

    if reasoning_effort == "none" and messages and messages[-1].get("role") != "assistant":
        parts.append(f"{THINK_OPEN}{THINK_CLOSE}")
    return "".join(parts)


class NemochonkDialect:
    """Stateful streaming translator for Mistral v15 `[THINK]` and `[TOOL_CALLS]` / `[CALLS]`."""

    def __init__(self, *, max_args_chars: int = _MAX_ARGS_CHARS):
        self.buf = ""
        self.in_think = False
        self.in_call = False
        self.call_name = ""
        self.in_args = False
        self._call_tag = ""
        self._emitted_think = False
        self.max_args_chars = max_args_chars

    def _hold_start(self, tags: tuple[str, ...]) -> int:
        start = max(0, len(self.buf) - max(len(t) for t in tags) + 1)
        j = self.buf.find("[", start)
        while j >= 0:
            tail = self.buf[j:]
            if any(t.startswith(tail) for t in tags):
                return j
            j = self.buf.find("[", j + 1)
        return -1

    def _format_tool_json(self, name: str, raw_json: str) -> str:
        parts: list[str] = [f"<tool_call>\n<function={name.strip()}>\n"]
        try:
            obj = json.loads(raw_json)
            if isinstance(obj, dict):
                for k, v in obj.items():
                    vs = v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
                    parts.append(f"<parameter={k}>\n{vs}\n</parameter>\n")
        except Exception:
            if raw_json.strip():
                parts.append(f"<parameter=raw>\n{raw_json}\n</parameter>\n")
        parts.append("</function>\n</tool_call>")
        return "".join(parts)

    def _emit_tool_json(self, name: str, raw_json: str, out: list[str]) -> None:
        out.append(self._format_tool_json(name, raw_json))

    def _try_consume_json(self, s: str) -> int:
        """Inspect `s` after `[ARGS]`:
        - returns `end >= 2` when a complete JSON object `{...}` ends at `end` (or aborts cleanly
          at `end` right before a subsequent control tag outside a JSON string);
        - returns `0` to bail out immediately when non-JSON follows `[ARGS]` or an invalid/unclosed
          object hits its safety bound (so the stream never wedges until EOF);
        - returns `-1` when more bytes are still needed.
        """
        i = 0
        while i < len(s) and s[i].isspace():
            i += 1
        if i >= len(s):
            return 0 if len(s) > _MAX_ARGS_WS_CHARS else -1
        if s[i] != "{":
            return 0
        depth = 0
        in_str = False
        esc = False
        for k in range(i, len(s)):
            c = s[k]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            else:
                if c == "[" and k > i:
                    if any(s.startswith(t, k) for t in _CALL_ABORT_TAGS):
                        return k
                if c == '"':
                    in_str = True
                elif c == "{":
                    depth += 1
                elif c == "}":
                    depth -= 1
                    if depth == 0:
                        return k + 1
        # Unclosed `{` so far: detect guaranteed-invalid object starts early (`{` not followed by `"` or `}`).
        j = i + 1
        while j < len(s) and s[j].isspace():
            j += 1
        if j < len(s) and s[j] not in ('"', "}"):
            if "\n" in s[j:] or len(s) > _MAX_BAD_JSON_CHARS:
                return 0
        if len(s) > self.max_args_chars:
            return 0
        return -1

    def _reset_call(self) -> None:
        self.in_call = False
        self.in_args = False
        self.call_name = ""
        self._call_tag = ""

    def feed_channels(self, text: str = "", final: bool = False) -> list[tuple[str, str]]:
        """Stream raw Mistral v15 output into typed `("reasoning" | "content", text)` chunks."""
        self.buf += text
        out: list[tuple[str, str]] = []
        while self.buf:
            if self.in_think:
                i = self.buf.find(THINK_CLOSE)
                if i < 0:
                    hold = -1 if final else self._hold_start((THINK_CLOSE,))
                    end = len(self.buf) if hold < 0 else hold
                    if end > 0:
                        out.append(("reasoning", self.buf[:end]))
                        self.buf = self.buf[end:]
                    break
                if i > 0:
                    out.append(("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_CLOSE):]
                self.in_think = False
            elif not self.in_call:
                best, which = -1, None
                for t in _TAGS:
                    i = self.buf.find(t)
                    if i >= 0 and (best < 0 or i < best):
                        best, which = i, t
                if which is None:
                    hold = -1 if final else self._hold_start(_TAGS)
                    end = len(self.buf) if hold < 0 else hold
                    if end > 0:
                        out.append(("content", self.buf[:end]))
                        self.buf = self.buf[end:]
                    break
                if best > 0:
                    out.append(("content", self.buf[:best]))
                self.buf = self.buf[best + len(which):]
                if which == THINK_OPEN:
                    self.in_think = True
                elif which == THINK_CLOSE:
                    # Stray [/THINK] outside a think block: drop cleanly.
                    pass
                elif which in (TOOL_CALLS_TAG, CALLS_TAG):
                    self.in_call = True
                    self.in_args = False
                    self.call_name = ""
                    self._call_tag = which
            elif not self.in_args:
                best, which = -1, None
                for t in _NAME_TAGS:
                    i = self.buf.find(t)
                    if i >= 0 and (best < 0 or i < best):
                        best, which = i, t
                if which is None:
                    if final:
                        name = (self.call_name + self.buf).strip()
                        if name:
                            out.append(("content", self._format_tool_json(name, "{}")))
                        self.buf = ""
                        self._reset_call()
                    else:
                        hold = self._hold_start(_NAME_TAGS)
                        end = len(self.buf) if hold < 0 else hold
                        self.call_name += self.buf[:end]
                        self.buf = self.buf[end:]
                        if len(self.call_name) > _MAX_CALL_NAME_CHARS:
                            out.append(("content", self._call_tag + self.call_name))
                            self._reset_call()
                            continue
                    break
                if which == ARGS_TAG:
                    self.call_name += self.buf[:best]
                    self.buf = self.buf[best + len(ARGS_TAG):]
                    self.in_args = True
                else:
                    # Another structural tag arrived before [ARGS]: close zero-arg call and reprocess tag.
                    name = (self.call_name + self.buf[:best]).strip()
                    if name:
                        out.append(("content", self._format_tool_json(name, "{}")))
                    self.buf = self.buf[best:]
                    self._reset_call()
            else:
                end = self._try_consume_json(self.buf)
                if end == 0:
                    # Non-JSON or malformed unclosed body after [ARGS]: close call with {} and keep stream moving.
                    if self.call_name.strip():
                        out.append(("content", self._format_tool_json(self.call_name, "{}")))
                    self._reset_call()
                    continue
                if end < 0:
                    if final:
                        raw = self.buf if self.buf.strip() else "{}"
                        if self.call_name.strip():
                            out.append(("content", self._format_tool_json(self.call_name, raw)))
                        self.buf = ""
                        self._reset_call()
                    break
                if self.call_name.strip():
                    out.append(("content", self._format_tool_json(self.call_name, self.buf[:end])))
                self.buf = self.buf[end:]
                self._reset_call()

        if final:
            if self.in_call:
                if self.in_args:
                    raw = self.buf if self.buf.strip() else "{}"
                    if self.call_name.strip():
                        out.append(("content", self._format_tool_json(self.call_name, raw)))
                else:
                    name = (self.call_name + self.buf).strip()
                    if name:
                        out.append(("content", self._format_tool_json(name, "{}")))
                self.buf = ""
                self._reset_call()
            elif self.buf:
                out.append(("reasoning" if self.in_think else "content", self.buf))
                self.buf = ""
            self.in_think = False
        return out

    def feed(self, text: str = "", final: bool = False) -> str:
        """Stream raw Mistral v15 output into `<think>...</think>` + text + `<tool_call>...</tool_call>`."""
        parts: list[str] = []
        for kind, chunk in self.feed_channels(text, final=final):
            if kind == "reasoning":
                if not self._emitted_think:
                    parts.append("<think>")
                    self._emitted_think = True
                parts.append(chunk)
            else:
                if self._emitted_think:
                    parts.append("</think>")
                    self._emitted_think = False
                parts.append(chunk)
        if (not self.in_think or final) and self._emitted_think:
            parts.append("</think>")
            self._emitted_think = False
        return "".join(parts)
