"""NemoChonk tokenization through mistral_common's own Tekkenizer."""

from __future__ import annotations

import re
from pathlib import Path

from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy
from mistral_common.tokens.tokenizers.tekken import Tekkenizer

from serve import nemochonk_kind


class TekkenTokenizer:
    def __init__(self, path):
        self._tekken = Tekkenizer.from_file(path)
        self.image_config = self._tekken.image
        special = []
        for i in range(self._tekken.num_special_tokens):
            token = self._tekken.id_to_piece(i)
            if self._tekken.get_special_token(token) != i:
                raise ValueError(f"Tekken special token id mismatch at {i}: {token!r}")
            special.append(token)
        self.control_tokens = tuple(special)
        self.max_special_len = max((len(token) for token in self.control_tokens), default=0)
        self.special_ids = {"bos": self._tekken.bos_id, "eos": self._tekken.eos_id}
        self._special_re = re.compile(
            "|".join(re.escape(token) for token in sorted(self.control_tokens, key=len, reverse=True))
        )
        self.tokens = [
            special[i] if i < self._tekken.num_special_tokens else self._tekken.id_to_byte_piece(
                i, special_token_policy=SpecialTokenPolicy.KEEP
            ).decode("utf-8", errors="replace")
            for i in range(self._tekken.n_words)
        ]
        self.token_types = None

    def encode(self, text, parse_special=False, plain=()) -> list[int]:
        return self.encode_marked(text, parse_special=parse_special, plain=plain)[0]

    def encode_marked(self, text, parse_special=False, plain=()) -> tuple[list[int], list[tuple[int, int]]]:
        if not parse_special:
            return self._tekken.encode(text, bos=False, eos=False), []
        spans = tuple(plain)
        ids: list[int] = []
        marks: list[tuple[int, int]] = []
        pos = 0
        for match in self._special_re.finditer(text):
            start, end = match.span()
            if any(a <= start < b for a, b in spans):
                continue
            if start > pos:
                ids.extend(self._tekken.encode(text[pos:start], bos=False, eos=False))
            ids.append(self._tekken.get_special_token(match.group(0)))
            pos = end
            marks.append((pos, len(ids)))
        if pos < len(text):
            ids.extend(self._tekken.encode(text[pos:], bos=False, eos=False))
        return ids, marks

    def decode(self, ids, errors="replace") -> str:
        return b"".join(self.token_bytes(t) for t in ids).decode("utf-8", errors)

    def token_bytes(self, t) -> bytes:
        return self._tekken.id_to_byte_piece(t, special_token_policy=SpecialTokenPolicy.KEEP)

    def clear_caches(self) -> None:
        pass


def find_tekken(cfg: dict | None, tokenizer_path) -> Path | None:
    if not nemochonk_kind.is_nemochonk(cfg):
        return None
    path = Path(tokenizer_path) if tokenizer_path is not None else None
    candidates = []
    if path is not None:
        if path.is_file() and path.name == "tekken.json":
            candidates.append(path)
        candidates.append(path / "tekken.json")
    model_path = nemochonk_kind.model_path(cfg)
    if model_path is not None:
        candidates.append(Path(model_path) / "tekken.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None
