from __future__ import annotations

import re
from collections import defaultdict

TOKENIZER_VERSION = "ident-v1"
MIN_PART = 2
MAX_POSITION = 16383
_TOKEN = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:[./-][A-Za-z_][A-Za-z0-9_]*)*|[0-9]+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+")


def split_identifier(token: str) -> list[str]:
    parts: list[str] = []
    for piece in re.split(r"[._/-]+", token):
        parts.extend(m.group(0).lower() for m in _PART.finditer(piece))
    return [p for p in parts if len(p) >= MIN_PART]


def tokenize(text: str) -> list[str]:
    out: list[str] = []
    for m in _TOKEN.finditer(text):
        raw = m.group(0)
        whole = raw.lower().strip("._/-")
        parts = split_identifier(raw)
        if len(whole) >= MIN_PART and parts != [whole]:
            out.append(whole)
        out.extend(parts)
    return out


def tsvector_literal(tokens: list[str]) -> str:
    positions: dict[str, list[int]] = defaultdict(list)
    for i, tok in enumerate(tokens, start=1):
        if i > MAX_POSITION:
            break
        positions[tok].append(i)
    return " ".join(f"'{tok}':{','.join(map(str, pos))}" for tok, pos in sorted(positions.items()))


def tsquery_or_literal(tokens: list[str]) -> str:
    return " | ".join(f"'{tok}'" for tok in sorted(set(tokens)))
