from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from euclidean.corpus.document import DOCUMENT_TEMPLATE


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_id: str
    dim: int
    test_only: bool = False


MODELS = {
    "bge-small": ModelSpec("bge-small", "BAAI/bge-small-en-v1.5", 384),
    "hash-test": ModelSpec("hash-test", "euclidean/hash-test", 32, test_only=True),
}


class EmbeddingError(RuntimeError):
    pass


class Embedder(Protocol):
    spec: ModelSpec

    def passages(self, texts: list[str]) -> np.ndarray: ...

    def queries(self, texts: list[str]) -> np.ndarray: ...

    def truncated(self, texts: list[str]) -> list[bool | None]: ...


def normalize(matrix: np.ndarray) -> np.ndarray:
    matrix = np.asarray(matrix, dtype=np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise EmbeddingError("an embedding has zero length")
    return (matrix / norms).astype(np.float32)


class HashEmbedder:
    def __init__(self, spec: ModelSpec = MODELS["hash-test"]):
        self.spec = spec

    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.spec.dim, dtype=np.float32)
        for word in text.lower().split():
            digest = hashlib.sha256(word.encode("utf-8")).digest()
            vec[digest[0] % self.spec.dim] += 1.0 if digest[1] % 2 else -1.0
        vec[0] += 1e-3
        return vec

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.stack([self._one(t) for t in texts]) if texts else np.zeros((0, self.spec.dim), np.float32)

    def queries(self, texts: list[str]) -> np.ndarray:
        return self.passages(texts)

    def truncated(self, texts: list[str]) -> list[bool | None]:
        return [False for _ in texts]


class FastEmbedder:
    def __init__(self, spec: ModelSpec, cache_dir: str | None = None):
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:
            raise EmbeddingError("fastembed is not installed; run `uv sync`") from exc
        self.spec = spec
        try:
            self._model = TextEmbedding(spec.model_id, cache_dir=cache_dir)
        except Exception as exc:
            raise EmbeddingError(f"could not load {spec.model_id}: {exc}") from exc

    def passages(self, texts: list[str]) -> np.ndarray:
        return np.stack(list(self._model.passage_embed(texts))) if texts else np.zeros((0, self.spec.dim))

    def queries(self, texts: list[str]) -> np.ndarray:
        return np.stack(list(self._model.query_embed(texts))) if texts else np.zeros((0, self.spec.dim))

    def truncated(self, texts: list[str]) -> list[bool | None]:
        tokenizer = getattr(getattr(self._model, "model", None), "tokenizer", None)
        if tokenizer is None:
            return [None for _ in texts]
        return [bool(enc.overflowing) for enc in tokenizer.encode_batch(texts)]


def make_embedder(name: str) -> Embedder:
    spec = MODELS[name]
    if spec.test_only:
        return HashEmbedder(spec)
    return FastEmbedder(spec, os.environ.get("EUCLIDEAN_MODEL_CACHE"))


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class _Matrix:
    def __init__(self, folder: Path, dim: int):
        self.folder = folder
        self.dim = dim
        self.ids: list[str] = []
        self.vectors = np.zeros((0, dim), dtype=np.float32)
        self.truncated: dict[str, bool | None] = {}
        if (folder / "ids.json").exists():
            self.ids = json.loads((folder / "ids.json").read_text(encoding="utf-8"))
            self.vectors = np.load(folder / "vectors.npy")
            self.truncated = json.loads((folder / "truncated.json").read_text(encoding="utf-8"))
        self.index = {k: i for i, k in enumerate(self.ids)}

    def missing(self, keys: list[str]) -> list[str]:
        return sorted(set(keys) - self.index.keys())

    def add(self, keys: list[str], vectors: np.ndarray, truncated: list[bool | None]) -> None:
        if not keys:
            return
        if vectors.shape != (len(keys), self.dim):
            raise EmbeddingError(f"expected {(len(keys), self.dim)} vectors, got {vectors.shape}")
        merged = dict(zip(self.ids, self.vectors))
        merged.update(zip(keys, normalize(vectors)))
        self.truncated.update(zip(keys, truncated))
        self.ids = sorted(merged)
        self.vectors = np.stack([merged[k] for k in self.ids]).astype(np.float32)
        self.index = {k: i for i, k in enumerate(self.ids)}
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = self.folder / "vectors.tmp.npy"
        np.save(tmp, self.vectors)
        os.replace(tmp, self.folder / "vectors.npy")
        (self.folder / "truncated.json").write_text(json.dumps(self.truncated, sort_keys=True), encoding="utf-8")
        (self.folder / "ids.json").write_text(json.dumps(self.ids), encoding="utf-8")

    def get(self, keys: list[str]) -> np.ndarray:
        try:
            return self.vectors[[self.index[k] for k in keys]] if keys else np.zeros((0, self.dim), np.float32)
        except KeyError as exc:
            raise EmbeddingError(f"no embedding for {exc.args[0]}; run `euclidean embed`") from exc


class EmbeddingCache:
    def __init__(self, store_root: str | Path, spec: ModelSpec, template: str = DOCUMENT_TEMPLATE):
        base = Path(store_root) / "embeddings" / spec.name / template
        self.spec = spec
        self.template = template
        self.documents = _Matrix(base / "documents", spec.dim)
        self.queries = _Matrix(base / "queries", spec.dim)

    def ensure_documents(self, items: dict[str, str], embedder: Embedder, batch: int = 64,
                         flush_every: int = 4096, progress: Callable[[int, int], None] | None = None) -> int:
        todo = sorted(self.documents.missing(list(items)), key=lambda k: (len(items[k]), k))
        done = 0
        keys: list[str] = []
        vectors: list[np.ndarray] = []
        truncated: list[bool | None] = []
        for start in range(0, len(todo), batch):
            chunk = todo[start:start + batch]
            texts = [items[k] for k in chunk]
            keys.extend(chunk)
            vectors.append(np.asarray(embedder.passages(texts)))
            truncated.extend(embedder.truncated(texts))
            if len(keys) >= flush_every or start + batch >= len(todo):
                self.documents.add(keys, np.concatenate(vectors), truncated)
                done += len(keys)
                keys, vectors, truncated = [], [], []
                if progress:
                    progress(done, len(todo))
        return len(todo)

    def ensure_queries(self, texts: list[str], embedder: Embedder) -> int:
        by_key = {text_key(t): t for t in texts}
        todo = self.queries.missing(list(by_key))
        if todo:
            batch = [by_key[k] for k in todo]
            self.queries.add(todo, embedder.queries(batch), embedder.truncated(batch))
        return len(todo)

    def query_vector(self, text: str) -> np.ndarray:
        return self.queries.get([text_key(text)])[0]

    def summary(self, document_ids: list[str], query_texts: list[str]) -> dict:
        docs = [self.documents.truncated.get(c) for c in sorted(set(document_ids))]
        qs = [self.queries.truncated.get(text_key(t)) for t in sorted(set(query_texts))]
        return {
            "model": self.spec.name,
            "model_id": self.spec.model_id,
            "dim": self.spec.dim,
            "template": self.template,
            "normalized": True,
            "truncated_documents": sum(1 for t in docs if t),
            "truncated_queries": sum(1 for t in qs if t),
            "truncation_unknown": sum(1 for t in docs + qs if t is None),
        }
