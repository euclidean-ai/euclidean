from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field

from euclidean.corpus.store import Entry
from euclidean.dataset.manifest import BenchmarkCase


@dataclass(frozen=True)
class RandomBaseline:
    seed: str = "euclidean-random-v1"
    name: str = field(default="random", init=False)

    @property
    def settings(self) -> dict:
        return {"seed": self.seed}

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        digest = hashlib.sha256(f"{self.seed}\0{case.id}".encode("utf-8")).digest()
        ordered = sorted(entries, key=lambda e: (e.path, e.start, e.chunk_id))
        random.Random(int.from_bytes(digest[:8], "big")).shuffle(ordered)
        return ordered


@dataclass(frozen=True)
class LargestFileBaseline:
    name: str = field(default="largest-file", init=False)

    @property
    def settings(self) -> dict:
        return {"file_size": "last line of the last symbol"}

    def rank(self, case: BenchmarkCase, entries: list[Entry]) -> list[Entry]:
        size: dict[str, int] = {}
        for e in entries:
            size[e.path] = max(size.get(e.path, 0), e.end)
        return sorted(entries, key=lambda e: (-size[e.path], e.path, e.start, e.chunk_id))


BASELINES = {"random": RandomBaseline, "largest-file": LargestFileBaseline}
