from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

from euclidean.corpus.chunker import CHUNKER_VERSION, Chunk, chunk_source, matches_corpus
from euclidean.dataset.gitrepo import GitRepo


@dataclass(frozen=True)
class Entry:
    chunk_id: str
    path: str
    symbol: str
    start: int
    end: int

    @property
    def symbol_id(self) -> str:
        return f"{self.path}::{self.symbol}"


class StoreError(RuntimeError):
    pass


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8", newline="\n")
    os.replace(tmp, path)


class ChunkStore:
    def __init__(self, root: str | Path, chunker: str = CHUNKER_VERSION):
        self.root = Path(root) / chunker
        self.chunker = chunker
        self._texts: dict[str, str] | None = None

    @property
    def _chunks_file(self) -> Path:
        return self.root / "chunks.jsonl"

    def _version_file(self, commit: str) -> Path:
        return self.root / "versions" / f"{commit}.json"

    def texts(self) -> dict[str, str]:
        if self._texts is None:
            self._texts = {}
            if self._chunks_file.exists():
                for line in self._chunks_file.read_text(encoding="utf-8").splitlines():
                    row = json.loads(line)
                    self._texts[row["id"]] = row["text"]
        return self._texts

    def text(self, cid: str) -> str:
        try:
            return self.texts()[cid]
        except KeyError as exc:
            raise StoreError(f"chunk {cid} is not in the store at {self.root}") from exc

    def has_version(self, commit: str) -> bool:
        return self._version_file(commit).exists()

    def put_version(self, commit: str, chunks: list[Chunk]) -> list[Entry]:
        texts = self.texts()
        added = False
        for c in chunks:
            if c.chunk_id not in texts:
                texts[c.chunk_id] = c.text
                added = True
        if added:
            rows = (json.dumps({"id": k, "text": texts[k]}, ensure_ascii=False) for k in sorted(texts))
            _write_atomic(self._chunks_file, "\n".join(rows) + "\n")
        entries = [Entry(c.chunk_id, c.path, c.symbol, c.start, c.end) for c in chunks]
        body = {"commit": commit, "chunker": self.chunker, "entries": [asdict(e) for e in entries]}
        _write_atomic(self._version_file(commit), json.dumps(body, indent=1, sort_keys=True) + "\n")
        return entries

    def version(self, commit: str) -> list[Entry]:
        path = self._version_file(commit)
        if not path.exists():
            raise StoreError(f"corpus version {commit} is not built; run `euclidean build-corpus`")
        return [Entry(**e) for e in json.loads(path.read_text(encoding="utf-8"))["entries"]]

    def version_sha256(self, commit: str) -> str:
        return hashlib.sha256(self._version_file(commit).read_bytes()).hexdigest()


def build_version(repo: GitRepo, commit: str, globs: list[str], store: ChunkStore) -> list[Entry]:
    chunks: list[Chunk] = []
    for path in sorted(repo.list_files(commit)):
        if path.endswith(".py") and matches_corpus(path, globs):
            chunks.extend(chunk_source(path, repo.show(commit, path)))
    return store.put_version(commit, chunks)
