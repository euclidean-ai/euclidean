from __future__ import annotations

import hashlib
import math
import statistics
from collections.abc import Callable, Sequence

from euclidean.corpus.store import Entry

MIN_QUERIES = 30
CONTROL_SHORT_SHARE = 0.5


def _rank(seed: int, text: str) -> str:
    return hashlib.sha256(f"{seed}\0{text}".encode("utf-8")).hexdigest()


def sample_entries(entries: Sequence[Entry], n: int, seed: int, group: Callable[[Entry], str]) -> list[int]:
    chosen: dict[str, tuple[str, int]] = {}
    for i, e in enumerate(entries):
        candidate = (_rank(seed, f"{e.chunk_id}\0{e.symbol_id}\0{e.start}"), i)
        name = group(e)
        if name not in chosen or candidate < chosen[name]:
            chosen[name] = candidate
    if len(chosen) < n:
        raise ValueError(f"asked for {n} query chunks, but only {len(chosen)} groups are eligible")
    names = sorted(chosen, key=lambda name: (_rank(seed, name), name))[:n]
    return [chosen[name][1] for name in names]


def without_self(symbols: Sequence[str], own: str, k: int) -> list[str]:
    return [s for s in symbols if s != own][:k]


def t_quantile(p: float, df: int) -> float:
    z = statistics.NormalDist().inv_cdf(p)
    return (z + (z**3 + z) / (4 * df) + (5 * z**5 + 16 * z**3 + 3 * z) / (96 * df**2)
            + (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / (384 * df**3))


def mean_bounds(differences: Sequence[float], alpha: float, cells: int) -> dict[str, float]:
    n = len(differences)
    mean = statistics.fmean(differences)
    error = statistics.stdev(differences) / math.sqrt(n)
    return {"mean": round(mean, 6),
            "lower": round(mean - t_quantile(1 - alpha, n - 1) * error, 6),
            "upper": round(mean + t_quantile(1 - alpha / cells, n - 1) * error, 6)}


def decide(cells: dict[str, dict], max_loss: float, alpha: float) -> dict:
    skipped = sorted(name for name, c in cells.items() if not all(c["index_used"]))
    if skipped:
        return {"verdict": "not_measured", "reason": f"a build skipped the index: {', '.join(skipped)}", "bounds": {}}
    small = sorted(name for name, c in cells.items() if len(c["differences"]) < MIN_QUERIES)
    if small:
        return {"verdict": "not_measured", "reason": f"fewer than {MIN_QUERIES} queries: {', '.join(small)}",
                "bounds": {}}
    thin = sorted(name for name, c in cells.items() if c["thin_references"])
    if thin:
        return {"verdict": "not_measured", "reason": f"exact search has fewer than k results: {', '.join(thin)}",
                "bounds": {}}
    bounds = {name: mean_bounds(c["differences"], alpha, len(cells)) for name, c in sorted(cells.items())}
    full = sorted(name for name, c in cells.items()
                  if any(short <= CONTROL_SHORT_SHARE * len(c["differences"]) for short in c["control_short"]))
    if full:
        return {"verdict": "invalid", "reason": f"the control did not run short: {', '.join(full)}", "bounds": bounds}
    failed = sorted(name for name, b in bounds.items() if b["upper"] < -max_loss)
    if failed:
        return {"verdict": "rejected", "reason": f"the loss exceeds {max_loss}: {', '.join(failed)}", "bounds": bounds}
    if all(b["lower"] > -max_loss for b in bounds.values()):
        return {"verdict": "supported", "reason": f"the loss is below {max_loss} in every cell", "bounds": bounds}
    return {"verdict": "inconclusive", "reason": f"the bounds do not settle a loss of {max_loss}", "bounds": bounds}
