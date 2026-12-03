"""Loaders, deterministic chunking and safe ingestion into the store."""

from __future__ import annotations

import hashlib
import io
import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from .config import Settings
from .store import Store

log = logging.getLogger(__name__)

ALLOWED_EXT = {".md", ".txt", ".pdf"}
_NAME_OK = re.compile(r"^[\w][\w .\-()]*$")


class IngestError(ValueError):
    """Raised for invalid names, oversize files or unreadable documents."""


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    n: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class IngestReport:
    doc_id: str
    chunks: int
    skipped: bool


def safe_filename(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise IngestError("File name is empty.")
    if len(name) > 120 or ".." in name or "/" in name or "\\" in name or "\x00" in name:
        raise IngestError(f"Rejected file name {name[:40]!r}: path separators and '..' are not allowed.")
    if not _NAME_OK.match(name):
        raise IngestError(f"Rejected file name {name[:40]!r}: use letters, digits, spaces, . - _ ( ).")
    if Path(name).suffix.lower() not in ALLOWED_EXT:
        raise IngestError(f"Unsupported file type for {name!r}. Allowed: .md, .txt, .pdf.")
    return name


def slugify(stem: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", stem.lower()).strip("-")
    if not slug:
        raise IngestError(f"Cannot derive a document id from {stem!r}.")
    return slug


def chunk_text(text: str, doc_id: str, size: int = 250, overlap: float = 0.15) -> list[Chunk]:
    """Whitespace-token windows of `size` tokens with `overlap` fraction shared. Deterministic."""
    tokens = list(re.finditer(r"\S+", text))
    if not tokens:
        return []
    keep = int(round(size * overlap))
    step = max(1, size - keep)
    chunks: list[Chunk] = []
    i = 0
    while True:
        window = tokens[i : i + size]
        start, end = window[0].start(), window[-1].end()
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", len(chunks), start, end, text[start:end]))
        if i + size >= len(tokens):
            break
        i += step
    return chunks


def load_text(name: str, data: bytes) -> str:
    if Path(name).suffix.lower() == ".pdf":
        try:
            reader = PdfReader(io.BytesIO(data))
            pages = []
            for number, page in enumerate(reader.pages, start=1):
                text = (page.extract_text() or "").strip()
                if not text:
                    log.warning("scanned PDF? page %d of %s has no text layer; skipped", number, name)
                    continue
                pages.append(text)
        except Exception as exc:  # pypdf raises many error types for malformed files
            raise IngestError(f"Could not read PDF {name!r}: {type(exc).__name__}.") from exc
        return "\n\n".join(pages)
    return data.decode("utf-8", errors="replace")


def ingest_bytes(store: Store, name: str, data: bytes, settings: Settings) -> IngestReport:
    safe_filename(name)
    if len(data) > settings.max_file_bytes:
        raise IngestError(
            f"{name!r} is {len(data)} bytes; the limit is {settings.max_file_bytes} bytes."
        )
    doc_id = slugify(Path(name).stem)
    sha = hashlib.sha256(data).hexdigest()
    existing = store.count_doc_chunks(doc_id)
    if existing and store.doc_sha(doc_id) == sha:
        return IngestReport(doc_id, existing, True)
    chunks = chunk_text(load_text(name, data), doc_id, settings.chunk_tokens, settings.overlap)
    if not chunks:
        log.info("no extractable text in doc_id=%s", doc_id)
        return IngestReport(doc_id, 0, False)
    if store.count_chunks() - existing + len(chunks) > settings.max_chunks:
        raise IngestError(f"Chunk limit of {settings.max_chunks} would be exceeded by {name!r}.")
    store.replace_doc(doc_id, name, sha, [(c.chunk_id, c.text, c.start, c.end) for c in chunks])
    log.info("ingested doc_id=%s chunks=%d", doc_id, len(chunks))
    return IngestReport(doc_id, len(chunks), False)


def ingest_folder(store: Store, folder: str | Path, settings: Settings) -> list[IngestReport]:
    root = Path(folder)
    if not root.is_dir():
        raise IngestError(f"{str(folder)!r} is not a directory.")
    reports = []
    for path in sorted(root.iterdir()):
        if not path.is_file() or path.is_symlink() or path.suffix.lower() not in ALLOWED_EXT:
            continue
        safe_filename(path.name)
        if path.stat().st_size > settings.max_file_bytes:
            raise IngestError(f"{path.name!r} exceeds the {settings.max_file_bytes} byte limit.")
        reports.append(ingest_bytes(store, path.name, path.read_bytes(), settings))
    return reports
