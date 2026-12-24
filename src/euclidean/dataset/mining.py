from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from euclidean.corpus.chunker import matches_corpus
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.labels import fix_labels
from euclidean.dataset.linking import LinkStrength, PRKind, backport_source, issue_refs, pr_kind
from euclidean.dataset.manifest import CASE_ID_RE, Manifest, QuerySource, assign_split
from euclidean.dataset.merge import MergeResult, merge_cases

CLICK_SKIP_WORDS = ("typing", "ruff", "pyright", "pre-commit", "documentation", "doc ", "test",
                    "cleanup", "rewrap", "deprecate", "type coverage")
DEFAULT_SKIP_WORDS = CLICK_SKIP_WORDS + ("mypy", "flake8", "pylint", "lint", "typo", "black", "isort",
                                         "formatting", "spelling", "changelog")
PR_IN_SUBJECT = re.compile(r"\(#(\d+)\)\s*$")
NON_FIX_TYPE = re.compile(r"^(feat|refactor|perf|docs|chore|ci|build|style|test|tests|revert)(\([^)]*\))?!?:", re.I)
GITHUB_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
MAX_QUERY_CHARS = 1500
MAX_ISSUE_LOOKUPS = 3
MIN_QUERY_CHARS = 10
ISSUE_SOURCE = {LinkStrength.CLOSES: QuerySource.ISSUE_CLOSES,
                LinkStrength.MENTIONS: QuerySource.ISSUE_MENTIONS}


class MiningError(ValueError):
    pass


@dataclass(frozen=True)
class MineSpec:
    name: str
    case_prefix: str
    corpus_globs: tuple[str, ...]
    rev: str = "HEAD"
    since: str | None = None
    grep: str = "fix"
    max_cases: int = 20
    min_files: int = 1
    max_files: int = 3
    skip_words: tuple[str, ...] = DEFAULT_SKIP_WORDS
    heldout_fraction: float = 0.3
    strict_subject: bool = True

    def __post_init__(self) -> None:
        if not CASE_ID_RE.match(f"{self.case_prefix}-0000000"):
            raise MiningError("case prefix must be lowercase letters, digits, '_', '.', '-'")
        if not self.corpus_globs:
            raise MiningError("at least one corpus glob is required")
        try:
            re.compile(self.grep)
        except re.error as exc:
            raise MiningError(f"--grep is not a valid regular expression: {exc}") from exc
        if not 1 <= self.min_files <= self.max_files:
            raise MiningError("need 1 <= min_files <= max_files")
        if self.max_cases < 1:
            raise MiningError("max_cases must be at least 1")


@dataclass(frozen=True)
class Query:
    text: str
    source_ref: str
    source: QuerySource | None
    note: str


@dataclass
class MineResult:
    cases: list[dict] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    scanned: set[str] = field(default_factory=set)


def clean(text: str | None) -> str:
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def pathspecs(globs: tuple[str, ...]) -> list[str]:
    specs = []
    for g in globs:
        fixed = []
        for part in g.split("/")[:-1]:
            if any(ch in part for ch in "*?["):
                break
            fixed.append(part)
        if not fixed:
            return []
        specs.append("/".join(fixed))
    return sorted(set(specs))


def candidate_commits(repo: GitRepo, spec: MineSpec) -> list[tuple[str, str, list[str]]]:
    args = ["log", spec.rev, "--no-merges", "-i", *(["-E"] if spec.strict_subject else []), f"--grep={spec.grep}",
            "--format=@@%H\t%s", "--name-only"]
    if spec.since:
        args.insert(2, f"--since={spec.since}")
    specs = pathspecs(spec.corpus_globs)
    log = repo._git(*args, *(["--", *specs] if specs else []))
    out = []
    for block in log.split("@@")[1:]:
        lines = [x for x in block.splitlines() if x.strip()]
        sha, subject = lines[0].split("\t", 1)
        files = [f for f in lines[1:] if f.endswith(".py") and matches_corpus(f, list(spec.corpus_globs))]
        if spec.strict_subject and (not re.search(spec.grep, subject, re.I) or NON_FIX_TYPE.match(subject)):
            continue
        if spec.min_files <= len(files) <= spec.max_files and not any(w in subject.lower() for w in spec.skip_words):
            out.append((sha, subject, files))
    return out


class GitHubQueries:
    def __init__(self, repo: str, cache_dir: str | Path, fetch: Callable[[str], object] | None = None):
        if not GITHUB_REPO_RE.match(repo):
            raise MiningError(f"GitHub repository must look like owner/name, got {repo!r}")
        self.api = f"https://api.github.com/repos/{repo}"
        self.cache_dir = Path(cache_dir)
        self.fetch = fetch or self._fetch

    def get(self, path: str):
        cache = self.cache_dir / (hashlib.sha256(path.encode()).hexdigest()[:16] + ".json")
        if cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))["data"]
        data = self.fetch(path)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"path": path, "data": data}), encoding="utf-8")
        return data

    def _fetch(self, path: str):
        req = urllib.request.Request(f"{self.api}{path}", headers={"Accept": "application/vnd.github+json",
                                                                   "User-Agent": "euclidean-benchmark-miner"})
        token = os.environ.get("GITHUB_TOKEN")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.load(resp)
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            raise

    def find(self, sha: str, subject: str) -> Query:
        m = PR_IN_SUBJECT.search(subject)
        pr = self.get(f"/pulls/{m.group(1)}") if m else None
        if pr is None:
            pulls = self.get(f"/commits/{sha}/pulls") or []
            pulls.sort(key=lambda p: (p.get("merge_commit_sha") != sha, pr_kind(p["title"]) is PRKind.RELEASE))
            pr = pulls[0] if pulls else None
        if pr is None:
            return Query("", f"commit {sha}", None, "no PR found")
        kind = pr_kind(pr["title"])
        if kind is PRKind.BACKPORT:
            src = backport_source(pr["title"], pr.get("body") or "")
            original = self.get(f"/pulls/{src}") if src else None
            if original is None:
                return Query("", pr["html_url"], None, f"backport PR {pr['html_url']} without a reachable original PR")
            pr, kind = original, pr_kind(original["title"])
        if kind is PRKind.RELEASE:
            return Query("", pr["html_url"], None, f"release PR {pr['html_url']}: no single problem statement")
        pr_text = f"{pr['title']}\n\n{clean(pr.get('body'))}"
        for number, strength in issue_refs(pr_text, exclude={pr["number"]})[:MAX_ISSUE_LOOKUPS]:
            issue = self.get(f"/issues/{number}")
            if issue and "pull_request" not in issue:
                text = f"{issue['title']}\n\n{clean(issue.get('body'))}"[:MAX_QUERY_CHARS]
                return Query(text, issue["html_url"], ISSUE_SOURCE[strength],
                             f"query from issue ({strength.value}); fix PR {pr['html_url']}")
        return Query(pr_text[:MAX_QUERY_CHARS], pr["html_url"], QuerySource.PR_TEXT,
                     "LEAKAGE RISK: query from PR text, not an issue")


class CommitMessageQueries:
    def __init__(self, repo: GitRepo):
        self.repo = repo

    def find(self, sha: str, subject: str) -> Query:
        text = clean(self.repo._git("log", "-1", "--format=%B", sha))[:MAX_QUERY_CHARS]
        if len(text) < MIN_QUERY_CHARS:
            return Query("", f"commit {sha}", None, "commit message too short for a query")
        return Query(text, f"commit {sha}", QuerySource.COMMIT_MESSAGE,
                     "LEAKAGE RISK: query from the commit message, which describes the fix; rewrite it in review")


def mine_cases(repo: GitRepo, spec: MineSpec, queries: GitHubQueries | CommitMessageQueries,
               log: Callable[[str], None] = lambda _: None) -> MineResult:
    result = MineResult()
    for sha, subject, files in candidate_commits(repo, spec):
        if len(result.cases) >= spec.max_cases:
            break
        case_id = f"{spec.case_prefix}-{sha[:7]}"
        result.scanned.add(case_id)
        if not repo.has_parent(sha):
            result.skipped.append(f"{sha[:7]} {subject}: no parent commit in this clone")
            continue
        labels = fix_labels(repo, sha, files)
        kept_files, symbols = labels.labels.files, labels.labels.symbols
        if not kept_files or not symbols:
            result.skipped.append(f"{sha[:7]} {subject}: no labels at the parent commit")
            continue
        query = queries.find(sha, subject)
        if not query.text:
            result.skipped.append(f"{sha[:7]} {subject}: {query.note}")
            continue
        result.cases.append({
            "id": case_id,
            "query": query.text,
            "query_source": query.source.value,
            "relevant_files": kept_files,
            "relevant_symbols": symbols,
            **({"dropped_symbols": labels.labels.dropped} if labels.labels.dropped else {}),
            "label_source": "fix_commit",
            "source_ref": query.source_ref,
            "fix_commit": labels.fix_commit,
            "base_commit": labels.base_commit,
            "status": "candidate",
            "split": assign_split(case_id, spec.heldout_fraction).value,
            "notes": f"fix commit {sha}: {subject}. {query.note}",
        })
        log(f"[ok] {case_id} {subject[:60]} -> {len(symbols)} symbols")
    return result


def strip_credentials(url: str) -> str:
    parts = urllib.parse.urlsplit(url)
    if not parts.scheme or "@" not in parts.netloc:
        return url
    return urllib.parse.urlunsplit(parts._replace(netloc=parts.netloc.rsplit("@", 1)[1]))


def dataset_entry(spec: MineSpec, repo_url: str, pin: str) -> dict:
    return {"name": spec.name, "repo_url": strip_credentials(repo_url), "commit_sha": pin, "corpus_globs": list(spec.corpus_globs),
            "heldout_fraction": spec.heldout_fraction}


def dump_manifest(manifest: dict) -> str:
    return yaml.safe_dump(manifest, sort_keys=False, allow_unicode=True, width=100)


def write_manifest(out: Path, dataset: dict, result: MineResult) -> MergeResult:
    existing: list[dict] = []
    if out.exists():
        old = yaml.safe_load(out.read_text(encoding="utf-8"))
        if old["dataset"] != dataset:
            raise MiningError(f"refusing to merge: dataset in {out} differs from this run\n"
                              f"  existing: {old['dataset']}\n  this run: {dataset}")
        existing = old["cases"]
    merged = merge_cases(existing, result.cases, result.scanned)
    manifest = {"schema_version": 1, "dataset": dataset, "cases": merged.cases}
    Manifest.model_validate(manifest)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(dump_manifest(manifest), encoding="utf-8")
    return merged
