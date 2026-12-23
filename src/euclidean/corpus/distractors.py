from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from euclidean.corpus.chunker import CHUNKER_VERSION, Chunk, chunk_source
from euclidean.corpus.store import ChunkStore, Entry
from euclidean.dataset.gitrepo import GitRepo
from euclidean.dataset.manifest import SHA_RE

EXCLUDE_RE = re.compile(r"^\*\*/([^/*]+)/\*\*$")


class DistractorError(ValueError):
    pass


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class DistractorRepo(_Strict):
    repo_url: str
    commit_sha: str
    paths: list[str] = Field(min_length=1)

    @field_validator("commit_sha")
    @classmethod
    def _full_sha(cls, v: str) -> str:
        if not SHA_RE.match(v):
            raise ValueError("commit_sha must be a full 40-character lowercase hex SHA")
        return v

    @field_validator("repo_url")
    @classmethod
    def _https(cls, v: str) -> str:
        if not v.startswith("https://") or not v.endswith(".git"):
            raise ValueError("repo_url must be an https URL ending in .git")
        return v

    @property
    def name(self) -> str:
        owner, repo = self.repo_url.removesuffix(".git").split("/")[-2:]
        return f"{owner}/{repo}"

    @property
    def folder(self) -> str:
        return self.name.replace("/", "__")


class DistractorSpec(_Strict):
    schema_version: Literal[1]
    chunker: str
    python: str
    exclude: list[str] = Field(default_factory=list)
    distractors: list[DistractorRepo] = Field(min_length=1)

    @field_validator("exclude")
    @classmethod
    def _folder_patterns(cls, v: list[str]) -> list[str]:
        for pattern in v:
            if not EXCLUDE_RE.match(pattern):
                raise ValueError(f"exclude pattern {pattern!r} must look like '**/<folder>/**'")
        return v

    @field_validator("chunker")
    @classmethod
    def _current_chunker(cls, v: str) -> str:
        if v != CHUNKER_VERSION:
            raise ValueError(f"spec is for chunker {v}, but this code chunks with {CHUNKER_VERSION}")
        return v

    @property
    def key(self) -> str:
        canonical = json.dumps(self.model_dump(), sort_keys=True).encode("utf-8")
        return f"distractors-{hashlib.sha256(canonical).hexdigest()[:16]}"


@dataclass(frozen=True)
class DistractorBuild:
    key: str
    entries: list[Entry]
    counts: dict[str, int]
    skipped: list[str]


def load_distractor_spec(path: str | Path) -> DistractorSpec:
    try:
        return DistractorSpec.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
    except FileNotFoundError as exc:
        raise DistractorError(f"distractor spec not found: {path}") from exc
    except (yaml.YAMLError, ValidationError) as exc:
        raise DistractorError(f"distractor spec {path} is invalid:\n{exc}") from exc


def select_files(files: set[str], paths: list[str], exclude: list[str]) -> list[str]:
    folders = {EXCLUDE_RE.match(p).group(1) for p in exclude}
    chosen = []
    for f in sorted(files):
        if not f.endswith(".py") or not any(f.startswith(p.rstrip("/") + "/") for p in paths):
            continue
        if folders & set(f.split("/")[:-1]):
            continue
        chosen.append(f)
    return chosen


def build_distractors(spec: DistractorSpec, repos_root: str | Path, store: ChunkStore) -> DistractorBuild:
    chunks: list[Chunk] = []
    counts: dict[str, int] = {}
    skipped: list[str] = []
    owner: dict[str, str] = {}
    for d in spec.distractors:
        repo = GitRepo(Path(repos_root) / d.folder)
        n = 0
        for path in select_files(repo.list_files(d.commit_sha), d.paths, spec.exclude):
            if path in owner:
                raise DistractorError(f"{path} exists in both {owner[path]} and {d.name}")
            owner[path] = d.name
            try:
                found = chunk_source(path, repo.show(d.commit_sha, path))
            except (SyntaxError, ValueError, UnicodeDecodeError) as exc:
                skipped.append(f"{d.name}:{path}: {type(exc).__name__}")
                continue
            chunks.extend(found)
            n += len(found)
        counts[d.name] = n
    entries = store.put_version(spec.key, chunks)
    summary = {"key": spec.key, "counts": counts, "skipped": skipped, "total": len(entries)}
    folder = store.root / "distractors"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{spec.key}.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return DistractorBuild(spec.key, entries, counts, skipped)


def distractor_summary(store: ChunkStore, key: str) -> dict:
    path = store.root / "distractors" / f"{key}.json"
    if not path.exists():
        raise DistractorError(f"distractors {key} are not built; run `euclidean build-distractors`")
    return json.loads(path.read_text(encoding="utf-8"))


def fetch_distractors(spec: DistractorSpec, repos_root: str | Path) -> list[str]:
    fetched = []
    for d in spec.distractors:
        folder = Path(repos_root) / d.folder
        has_commit = folder.exists() and subprocess.run(
            ["git", "-C", str(folder), "cat-file", "-e", f"{d.commit_sha}^{{commit}}"],
            capture_output=True).returncode == 0
        if has_commit:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / ".git").exists():
            subprocess.run(["git", "-C", str(folder), "init", "-q"], check=True)
        subprocess.run(["git", "-C", str(folder), "fetch", "-q", "--depth", "1", d.repo_url, d.commit_sha],
                       check=True, timeout=1800)
        fetched.append(d.name)
    return fetched
