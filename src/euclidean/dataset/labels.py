from __future__ import annotations

from dataclasses import dataclass

from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import symbol_file
from euclidean.dataset.symbols import MODULE, enclosing_symbol, extract_symbols, module_noise_lines, symbol_ids


@dataclass(frozen=True)
class RebasedLabels:
    files: list[str]
    symbols: list[str]
    dropped: list[str]


@dataclass(frozen=True)
class FixLabels:
    fix_commit: str
    base_commit: str
    labels: RebasedLabels


def rebase_symbol(symbol_id: str, base_symbols: set[str]) -> str | None:
    path, qualname = symbol_id.split("::", 1)
    while qualname != MODULE:
        candidate = f"{path}::{qualname}"
        if candidate in base_symbols:
            return candidate
        if "." not in qualname:
            return None
        qualname = qualname.rsplit(".", 1)[0]
    return None


def rebase_labels(files: list[str], symbols: list[str], base_files: set[str],
                  base_symbols: set[str]) -> RebasedLabels:
    kept_files = [f for f in files if f in base_files]
    kept: list[str] = []
    dropped: list[str] = []
    for sid in symbols:
        target = rebase_symbol(sid, base_symbols) if symbol_file(sid) in kept_files else None
        if target is None:
            dropped.append(sid)
        elif target not in kept:
            kept.append(target)
    return RebasedLabels(kept_files, kept, dropped)


def post_fix_symbols(repo: GitRepo, fix_commit: str, paths: list[str]) -> list[str]:
    present = repo.list_files(fix_commit)
    found: list[str] = []
    for path in paths:
        if path not in present:
            continue
        source = repo.show(fix_commit, path)
        syms, noise = extract_symbols(source), module_noise_lines(source)
        for line in repo.changed_lines(fix_commit, path):
            name = enclosing_symbol(syms, line)
            if name == MODULE and line in noise:
                continue
            sid = f"{path}::{name}"
            if sid not in found:
                found.append(sid)
    return found


def base_symbol_ids(repo: GitRepo, base_commit: str, paths: list[str], base_files: set[str]) -> set[str]:
    ids: set[str] = set()
    for path in paths:
        if path in base_files:
            ids |= symbol_ids(path, repo.show(base_commit, path))
    return ids


def fix_labels(repo: GitRepo, fix_commit: str, paths: list[str]) -> FixLabels:
    fix = repo.resolve(fix_commit)
    base = repo.resolve(f"{fix}^")
    post = post_fix_symbols(repo, fix, paths)
    files = [p for p in paths if any(symbol_file(s) == p for s in post)]
    base_files = repo.list_files(base)
    labels = rebase_labels(files, post, base_files, base_symbol_ids(repo, base, files, base_files))
    return FixLabels(fix, base, labels)
