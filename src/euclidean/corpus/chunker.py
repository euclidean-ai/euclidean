from __future__ import annotations

import fnmatch
import hashlib
from dataclasses import dataclass

from euclidean.dataset.symbols import Symbol, extract_symbols

CHUNKER_VERSION = "symbol-v1"


@dataclass(frozen=True)
class Chunk:
    path: str
    symbol: str
    start: int
    end: int
    text: str

    @property
    def symbol_id(self) -> str:
        return f"{self.path}::{self.symbol}"

    @property
    def chunk_id(self) -> str:
        return chunk_id(self.text)


def chunk_id(text: str, version: str = CHUNKER_VERSION) -> str:
    return hashlib.sha256(f"{version}\0{text}".encode("utf-8")).hexdigest()


def matches_corpus(path: str, globs: list[str]) -> bool:
    return any(fnmatch.fnmatch(path, g.replace("**/", "*")) for g in globs)


def _children(sym: Symbol, symbols: list[Symbol]) -> list[Symbol]:
    prefix = sym.qualname + "."
    return [s for s in symbols if s is not sym and s.qualname.startswith(prefix)
            and sym.start <= s.start and s.end <= sym.end]


def chunk_source(path: str, source: str) -> list[Chunk]:
    lines = source.splitlines()
    symbols = extract_symbols(source)
    chunks: list[Chunk] = []
    for sym in symbols:
        nested: set[int] = set()
        for child in _children(sym, symbols):
            nested.update(range(child.start, child.end + 1))
        own = [lines[i - 1] for i in range(sym.start, sym.end + 1) if i not in nested and i <= len(lines)]
        while own and not own[-1].strip():
            own.pop()
        text = "\n".join(own)
        if text.strip():
            chunks.append(Chunk(path, sym.qualname, sym.start, sym.end, text))
    return sorted(chunks, key=lambda c: (c.start, c.end, c.symbol))
