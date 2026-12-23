import numpy as np
import pytest

from euclidean.corpus.store import Entry
from euclidean.embed import MODELS, EmbeddingCache, EmbeddingError, HashEmbedder
from euclidean.search.methods import exact_agreement, numpy_exact

SPEC = MODELS["hash-test"]


def test_cache_embeds_only_missing_items_and_normalizes(tmp_path):
    cache = EmbeddingCache(tmp_path, SPEC)
    embedder = HashEmbedder()
    assert cache.ensure_documents({"d1": "def main", "d2": "def prompt"}, embedder) == 2
    assert cache.ensure_documents({"d1": "def main", "d3": "class Option"}, embedder) == 1
    vectors = EmbeddingCache(tmp_path, SPEC).documents.get(["d1", "d2", "d3"])
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert cache.ensure_queries(["prompt crashes", "prompt crashes"], embedder) == 1
    assert cache.query_vector("prompt crashes").shape == (SPEC.dim,)


def test_missing_embedding_is_a_clear_error(tmp_path):
    with pytest.raises(EmbeddingError, match="euclidean embed"):
        EmbeddingCache(tmp_path, SPEC).documents.get(["nope"])


def test_numpy_exact_orders_by_similarity_then_chunk_id():
    entries = [Entry("b", "p.py", "f", 1, 2), Entry("a", "p.py", "g", 3, 4), Entry("c", "p.py", "h", 5, 6)]
    vectors = np.array([[1, 0], [1, 0], [0, 1]], dtype=np.float32)
    ranked = numpy_exact(entries, vectors, np.array([1, 0], dtype=np.float32))
    assert [e.chunk_id for e, _ in ranked] == ["a", "b", "c"]


def test_exact_agreement_tolerates_ties_at_the_boundary_only():
    a = {"q": [("x", 0.9), ("y", 0.5)]}
    tie = {"q": [("x", 0.9), ("z", 0.5)]}
    far = {"q": [("x", 0.9), ("z", 0.3)]}
    assert exact_agreement(a, tie, 2)["agree"] == 1
    assert exact_agreement(a, far, 2)["disagreements"] == ["q"]


def test_failed_embedding_keeps_flushed_batches_and_resumes(tmp_path):
    class Flaky(HashEmbedder):
        def __init__(self, fail_after):
            super().__init__()
            self.calls, self.fail_after = 0, fail_after

        def passages(self, texts):
            self.calls += 1
            if self.calls > self.fail_after:
                raise RuntimeError("model crashed")
            return super().passages(texts)

    items = {f"d{i}": f"def f{i}" for i in range(6)}
    cache = EmbeddingCache(tmp_path, SPEC)
    with pytest.raises(RuntimeError):
        cache.ensure_documents(items, Flaky(fail_after=2), batch=2, flush_every=4)
    assert EmbeddingCache(tmp_path, SPEC).documents.missing(list(items)) == ["d4", "d5"]
    assert EmbeddingCache(tmp_path, SPEC).ensure_documents(items, HashEmbedder(), batch=2) == 2


def test_ensure_documents_reports_progress_after_each_flush(tmp_path):
    seen = []
    items = {f"d{i}": f"def f{i}(): pass" for i in range(10)}
    EmbeddingCache(tmp_path, SPEC).ensure_documents(items, HashEmbedder(), batch=2, flush_every=4,
                                                    progress=lambda done, total: seen.append((done, total)))
    assert seen == [(4, 10), (8, 10), (10, 10)]


class Recording(HashEmbedder):
    def __init__(self):
        super().__init__()
        self.batches = []

    def passages(self, texts):
        self.batches.append([len(t) for t in texts])
        return super().passages(texts)


def test_ensure_documents_batches_by_length_and_keeps_vectors(tmp_path):
    items = {f"d{i}": "x" * ((i * 37) % 11 + 1) for i in range(12)}
    recorder = Recording()
    EmbeddingCache(tmp_path / "sorted", SPEC).ensure_documents(items, recorder, batch=4)
    lengths = [n for b in recorder.batches for n in b]
    assert lengths == sorted(lengths)
    sorted_cache = EmbeddingCache(tmp_path / "sorted", SPEC)
    plain = EmbeddingCache(tmp_path / "plain", SPEC)
    for key, text in items.items():
        plain.documents.add([key], HashEmbedder().passages([text]), [False])
    keys = sorted(items)
    assert np.allclose(sorted_cache.documents.get(keys), plain.documents.get(keys))
