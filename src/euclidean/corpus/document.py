from __future__ import annotations

import hashlib

DOCUMENT_TEMPLATE = "header-v1"


def document_text(path: str, symbol: str, text: str) -> str:
    return f"# {path}::{symbol}\n{text}"


def document_id(chunk_id: str, path: str, symbol: str, template: str = DOCUMENT_TEMPLATE) -> str:
    return hashlib.sha256(f"{template}\0{path}\0{symbol}\0{chunk_id}".encode("utf-8")).hexdigest()
