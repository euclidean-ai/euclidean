from __future__ import annotations

import statistics

KINDS = {"ann-grid": "settings", "filtered-grid": "cells"}
SAME = (("grid", "name"), ("grid", "sha256"), ("dataset", "manifest_sha256"), ("corpus", "distractors"), ("corpus", "distractors_sha256"),
        ("corpus", "click_versions"), ("k",))


class DiffError(ValueError):
    pass


def _get(record: dict, path: tuple[str, ...]):
    value = record
    for part in path:
        value = value[part]
    return value


def _disjoint(a: dict, b: dict) -> bool:
    return a["max"] < b["min"] or b["max"] < a["min"]


def _skips_index(cell: dict) -> bool:
    return any(used < len(build) for used, build in zip(cell["index_used_cases"], cell["builds"]))


def _case_ranges(cell: dict, metric: str) -> dict[str, tuple[float, float]]:
    per_case: dict[str, list[float]] = {}
    for build in cell["builds"]:
        for cid, result in build.items():
            if result["index_used"] and metric in result["metrics"]:
                per_case.setdefault(cid, []).append(result["metrics"][metric])
    return {cid: (min(v), max(v)) for cid, v in per_case.items()}


def diff_records(a: dict, b: dict, metric: str = "ann_recall_symbols") -> dict:
    if a.get("kind") != b.get("kind") or a.get("kind") not in KINDS:
        raise DiffError(f"can only compare two records of one kind {sorted(KINDS)}, got {a.get('kind')}, {b.get('kind')}")
    for path in SAME:
        if _get(a, path) != _get(b, path):
            raise DiffError(f"records differ in {'.'.join(path)}; only the image may differ")
    section = KINDS[a["kind"]]
    if not any(metric in c["summary"] or any(metric in res["metrics"] for build in c["builds"] for res in build.values())
               for r in (a, b) for c in r[section].values()):
        raise DiffError(f"metric {metric} is not in any cell of these records")
    exact_changed = sorted(cid for cid in set(a["exact"]) | set(b["exact"]) if a["exact"].get(cid) != b["exact"].get(cid))
    cells = []
    for key in sorted(set(a[section]) & set(b[section])):
        ca, cb = a[section][key], b[section][key]
        metrics = {}
        for name in sorted(set(ca["summary"]) & set(cb["summary"])):
            sa, sb = ca["summary"][name], cb["summary"][name]
            metrics[name] = {"a": sa, "b": sb, "delta": round(sb["mean"] - sa["mean"], 6), "changed": _disjoint(sa, sb)}
        cases = []
        if (metrics.get(metric) or {}).get("changed"):
            ra, rb = _case_ranges(ca, metric), _case_ranges(cb, metric)
            cases = sorted(cid for cid in set(ra) & set(rb)
                           if ra[cid][1] < rb[cid][0] or rb[cid][1] < ra[cid][0])
        plans_a, plans_b = ca.get("plans"), cb.get("plans")
        cells.append({
            "key": key,
            "metrics": metrics,
            "underfilled": {"a": ca["underfilled_cases"], "b": cb["underfilled_cases"]},
            "index_used_cases": {"a": ca["index_used_cases"], "b": cb["index_used_cases"]},
            "index_skipped": {"a": _skips_index(ca), "b": _skips_index(cb)},
            "plans_changed": plans_a != plans_b,
            "plans": {"a": plans_a, "b": plans_b} if plans_a != plans_b else None,
            "changed_cases": cases,
        })
    settings_a, settings_b = a.get("effective_settings", {}), b.get("effective_settings", {})
    settings = {key: {"a": settings_a.get(key), "b": settings_b.get(key)}
                for key in sorted(set(settings_a) | set(settings_b)) if settings_a.get(key) != settings_b.get(key)}
    compared = [c for c in cells if metric in c["metrics"]]
    changed = [c for c in cells if (c["metrics"].get(metric) or {}).get("changed")]
    return {
        "a": {"image": a["grid"]["image"], "pgvector": a["engine"]["pgvector_version"]},
        "b": {"image": b["grid"]["image"], "pgvector": b["engine"]["pgvector_version"]},
        "metric": metric,
        "exact_reference_identical": not exact_changed,
        "exact_changed_cases": exact_changed,
        "only_in_a": sorted(set(a[section]) - set(b[section])),
        "only_in_b": sorted(set(b[section]) - set(a[section])),
        "effective_settings_changed": settings,
        "cells": cells,
        "summary": {
            "cells_compared": len(compared),
            "cells_changed": len(changed),
            "cells_with_plan_changes": sum(c["plans_changed"] for c in cells),
            "mean_delta": round(statistics.fmean(c["metrics"][metric]["delta"] for c in compared), 6)
            if compared else None,
        },
    }


def render_markdown(diff: dict) -> str:
    a, b, m = diff["a"], diff["b"], diff["metric"]
    s = diff["summary"]
    lines = [
        f"# Upgrade diff: pgvector {a['pgvector']} ({a['image']}) → {b['pgvector']} ({b['image']})",
        "",
        f"- Cells compared: {s['cells_compared']}; changed beyond build-to-build spread on `{m}`: "
        f"{s['cells_changed']}; cells whose query plan changed: {s['cells_with_plan_changes']}.",
        f"- Exact reference identical on both images: {'yes' if diff['exact_reference_identical'] else 'NO'}"
        + ("" if diff["exact_reference_identical"] else f" ({', '.join(diff['exact_changed_cases'])})"),
        "- A cell counts as changed only when the two images' min–max ranges across builds do not overlap.",
        "",
    ]
    if diff["effective_settings_changed"]:
        lines += ["## Effective settings that differ", "", "| Cell | " + a["image"] + " | " + b["image"] + " |",
                  "|---|---|---|"]
        for key, v in diff["effective_settings_changed"].items():
            lines.append(f"| {key} | `{v['a']}` | `{v['b']}` |")
        lines.append("")
    lines += [f"## `{m}` by cell", "", f"| Cell | {a['image']} mean [min–max] | {b['image']} mean [min–max] | Δ | "
              "Changed | Plan changed | Changed cases |", "|---|---|---|---|---|---|---|"]
    for c in diff["cells"]:
        if m not in c["metrics"]:
            continue
        x = c["metrics"][m]
        lines.append(f"| {c['key']} | {x['a']['mean']:.3f} [{x['a']['min']:.3f}–{x['a']['max']:.3f}] | "
                     f"{x['b']['mean']:.3f} [{x['b']['min']:.3f}–{x['b']['max']:.3f}] | {x['delta']:+.3f} | "
                     f"{'yes' if x['changed'] else ''} | {'yes' if c['plans_changed'] else ''} | "
                     f"{', '.join(c['changed_cases'])} |")
    skipped = [c for c in diff["cells"] if c["index_skipped"]["a"] or c["index_skipped"]["b"]]
    if skipped:
        lines += ["", "## Cells where a build skipped the vector index", "",
                  "Skipped searches read every row: slow, but exact. The means above leave them out, so a cell whose "
                  "counts differ compares different cases, and a cell with only zeros on one image has no mean.", "",
                  f"| Cell | {a['image']} cases using the index, per build | {b['image']} |", "|---|---|---|"]
        lines += [f"| {c['key']} | {c['index_used_cases']['a']} | {c['index_used_cases']['b']} |" for c in skipped]
    for side in ("only_in_a", "only_in_b"):
        if diff[side]:
            who = a["image"] if side == "only_in_a" else b["image"]
            lines += ["", f"Cells only in {who}: {len(diff[side])} (for example `{diff[side][0]}`)."]
    return "\n".join(lines) + "\n"
