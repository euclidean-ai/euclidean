from __future__ import annotations

import argparse
import datetime
import fnmatch
import re
import sys
from pathlib import Path

import yaml

from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.labels import base_symbol_ids, fix_labels, rebase_labels, rebase_symbol
from euclidean.dataset.manifest import Manifest, check_case

FIX_IN_NOTES = re.compile(r"fix commit ([0-9a-f]{40})")
ORDER = ["id", "query", "query_source", "relevant_files", "relevant_symbols", "dropped_symbols",
         "label_source", "source_ref", "fix_commit", "base_commit", "status", "split", "notes"]


def ordered(case: dict) -> dict:
    return {k: case[k] for k in ORDER if k in case and not (k == "dropped_symbols" and not case[k])}


def corpus_paths(repo: GitRepo, fix: str, globs: list[str]) -> list[str]:
    changed = repo._git("diff", "--name-only", f"{fix}^", fix).splitlines()
    patterns = [g.replace("**/", "*") for g in globs]
    return [p for p in changed if any(fnmatch.fnmatch(p, pat) for pat in patterns)]


def describe(before: list[str], base_symbols: set[str]) -> list[str]:
    out = []
    for sid in before:
        target = rebase_symbol(sid, base_symbols)
        if target is None:
            out.append(f"{sid.split('::', 1)[1]} dropped (not in the parent commit)")
        elif target != sid:
            out.append(f"{sid.split('::', 1)[1]} -> {target.split('::', 1)[1]}")
    return out


def append_note(case: dict, note: str) -> None:
    case["notes"] = f"{case['notes']} | {note}" if case.get("notes") else note


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".cache/repos/click")
    ap.add_argument("--manifest", default="data/click/manifest.yaml")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--on", default=datetime.date.today().isoformat())
    args = ap.parse_args()

    path = Path(args.manifest)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    repo = GitRepo(args.repo)
    globs = data["dataset"]["corpus_globs"]
    changes: list[str] = []
    new_cases = []
    for case in data["cases"]:
        case = dict(case)
        fix = case.get("fix_commit")
        if fix is None:
            m = FIX_IN_NOTES.search(case.get("notes", ""))
            if m is None:
                print(f"{case['id']}: no fix commit in fix_commit or notes", file=sys.stderr)
                return 2
            fix = m.group(1)
        fresh = fix_labels(repo, fix, corpus_paths(repo, fix, globs))
        case["fix_commit"], case["base_commit"] = fresh.fix_commit, fresh.base_commit
        if case["status"] == "candidate":
            before = (case["relevant_files"], case["relevant_symbols"], case.get("dropped_symbols", []))
            case["relevant_files"] = fresh.labels.files
            case["relevant_symbols"] = fresh.labels.symbols
            case["dropped_symbols"] = fresh.labels.dropped
            if before != (fresh.labels.files, fresh.labels.symbols, fresh.labels.dropped):
                changes.append(f"{case['id']} (candidate): labels now {fresh.labels.symbols}, "
                               f"dropped {fresh.labels.dropped}")
        elif case["status"] == "reviewed":
            base_files = repo.list_files(fresh.base_commit)
            base_ids = base_symbol_ids(repo, fresh.base_commit, case["relevant_files"], base_files)
            prior = case["relevant_symbols"]
            rebased = rebase_labels(case["relevant_files"], prior, base_files, base_ids)
            moves = describe(prior, base_ids)
            case["relevant_files"] = rebased.files
            case["relevant_symbols"] = rebased.symbols
            case["dropped_symbols"] = sorted(set(case.get("dropped_symbols", [])) | set(rebased.dropped))
            if moves:
                append_note(case, f"LABEL RULE {args.on}: scored at parent {fresh.base_commit[:7]}; "
                                  + "; ".join(moves))
                changes.append(f"{case['id']} (reviewed): {'; '.join(moves)}")
            if set(fresh.labels.symbols) != set(rebased.symbols):
                extra = sorted(set(fresh.labels.symbols) - set(rebased.symbols))
                missing = sorted(set(rebased.symbols) - set(fresh.labels.symbols))
                note = f"LABEL CHECK {args.on}: fix commit at parent also gives {extra}" if extra else ""
                if missing:
                    note += ("; " if note else f"LABEL CHECK {args.on}: ") + f"fix commit does not give {missing}"
                if note and note not in case.get("notes", ""):
                    append_note(case, note + " (reviewed labels kept; needs a person)")
                    changes.append(f"{case['id']} (reviewed): {note}")
        new_cases.append(ordered(case))
    data["cases"] = new_cases
    manifest = Manifest.model_validate(data)

    problems: list[str] = []
    for case in manifest.cases:
        if case.status.value == "rejected" or case.base_commit is None:
            continue
        files = repo.list_files(case.base_commit)
        ids = base_symbol_ids(repo, case.base_commit, case.relevant_files, files)
        problems.extend(check_case(case, files, ids))
    for line in changes:
        print(line, file=sys.stderr)
    for line in problems:
        print(f"[problem] {line}", file=sys.stderr)
    if problems:
        return 1
    if args.check:
        if changes:
            print(f"{len(changes)} cases would change; run without --check to write", file=sys.stderr)
            return 1
        print(f"ok: {len(manifest.cases)} cases, labels exist at each base commit", file=sys.stderr)
        return 0
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100), encoding="utf-8")
    print(f"wrote {path}: {len(changes)} cases changed", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
