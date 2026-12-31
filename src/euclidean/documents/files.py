from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from euclidean.eval.evidence import Document


class InputError(ValueError):
    pass


class _Record(BaseModel):
    model_config = ConfigDict(extra="ignore", frozen=True)


class DocumentText(_Record):
    doc_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Case(_Record):
    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    required_passages: list[DocumentText] = Field(min_length=1)


class Result(_Record):
    case_id: str = Field(min_length=1)
    chunks: list[DocumentText]


Record = TypeVar("Record", bound=_Record)


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise InputError(f"{path}: not UTF-8 text") from exc


def _load(path: str | Path, model: type[Record], name: Callable[[Record], str]) -> dict[str, Record]:
    records: dict[str, Record] = {}
    for number, line in enumerate(_read(Path(path)).split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = model.model_validate_json(line)
        except ValidationError as exc:
            error = exc.errors()[0]
            field = ".".join(str(part) for part in error["loc"])
            reason = f"{field}: {error['msg']}" if field else error["msg"]
            raise InputError(f"{path} line {number}: {reason}") from exc
        if name(record) in records:
            raise InputError(f"{path} line {number}: {name(record)} is already used by an earlier line")
        records[name(record)] = record
    if not records:
        raise InputError(f"{path}: no records")
    return records


def load_cases(path: str | Path) -> dict[str, Case]:
    return _load(path, Case, lambda case: case.id)


def load_results(path: str | Path) -> dict[str, Result]:
    return _load(path, Result, lambda result: result.case_id)


def load_documents(folder: str | Path, cases: Iterable[Case]) -> dict[str, Document]:
    root = Path(folder)
    paths = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    documents: dict[str, Document] = {}
    for case in cases:
        for passage in case.required_passages:
            if passage.doc_id not in paths:
                raise InputError(f"{case.id}: {folder} has no file named {passage.doc_id}")
            if passage.doc_id not in documents:
                documents[passage.doc_id] = Document(passage.doc_id, _read(paths[passage.doc_id]))
    return documents
