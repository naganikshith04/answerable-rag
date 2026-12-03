"""SQLite storage: documents, chunks, an FTS5 index, the FAISS row map and index metadata.

Every statement is parameterised; only placeholder lists are generated dynamically.
"""

from __future__ import annotations

import sqlite3
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  doc_id TEXT PRIMARY KEY, source TEXT NOT NULL, sha256 TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
  rid INTEGER PRIMARY KEY AUTOINCREMENT,
  chunk_id TEXT NOT NULL UNIQUE,
  doc_id TEXT NOT NULL,
  text TEXT NOT NULL,
  source TEXT NOT NULL,
  char_start INTEGER NOT NULL,
  char_end INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text);
CREATE TABLE IF NOT EXISTS vec_map(pos INTEGER PRIMARY KEY, chunk_id TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""


@dataclass(frozen=True)
class ChunkRow:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    char_start: int
    char_end: int


def _row(r: sqlite3.Row) -> ChunkRow:
    return ChunkRow(r["chunk_id"], r["doc_id"], r["text"], r["source"], r["char_start"], r["char_end"])


class Store:
    def __init__(self, path: str = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.conn.executescript(SCHEMA)

    # ---- writes -------------------------------------------------------
    def replace_doc(
        self,
        doc_id: str,
        source: str,
        sha256: str,
        chunks: Sequence[tuple[str, str, int, int]],
    ) -> None:
        """Atomically replace a document. chunks = (chunk_id, text, char_start, char_end)."""
        with self.lock, self.conn:
            self._delete_doc(doc_id)
            self.conn.execute(
                "INSERT INTO docs(doc_id, source, sha256) VALUES (?, ?, ?)", (doc_id, source, sha256)
            )
            for chunk_id, text, start, end in chunks:
                cur = self.conn.execute(
                    "INSERT INTO chunks(chunk_id, doc_id, text, source, char_start, char_end)"
                    " VALUES (?, ?, ?, ?, ?, ?)",
                    (chunk_id, doc_id, text, source, start, end),
                )
                self.conn.execute(
                    "INSERT INTO chunks_fts(rowid, text) VALUES (?, ?)", (cur.lastrowid, text)
                )
            self._bump_version()

    def _delete_doc(self, doc_id: str) -> None:
        self.conn.execute(
            "DELETE FROM chunks_fts WHERE rowid IN (SELECT rid FROM chunks WHERE doc_id = ?)",
            (doc_id,),
        )
        self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        self.conn.execute("DELETE FROM docs WHERE doc_id = ?", (doc_id,))

    def _bump_version(self) -> None:
        self.conn.execute(
            "INSERT INTO meta(key, value) VALUES ('version', '1')"
            " ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1"
        )

    def set_vec_map(self, chunk_ids: Sequence[str]) -> None:
        with self.lock, self.conn:
            self.conn.execute("DELETE FROM vec_map")
            self.conn.executemany(
                "INSERT INTO vec_map(pos, chunk_id) VALUES (?, ?)", list(enumerate(chunk_ids))
            )

    def set_meta(self, key: str, value: str) -> None:
        with self.lock, self.conn:
            self.conn.execute(
                "INSERT INTO meta(key, value) VALUES (?, ?)"
                " ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ---- reads --------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with self.lock:
            r = self.conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return r["value"] if r else None

    def version(self) -> int:
        return int(self.get_meta("version") or 0)

    def doc_sha(self, doc_id: str) -> str | None:
        with self.lock:
            r = self.conn.execute("SELECT sha256 FROM docs WHERE doc_id = ?", (doc_id,)).fetchone()
        return r["sha256"] if r else None

    def count_chunks(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COUNT(*) AS n FROM chunks").fetchone()["n"])

    def count_docs(self) -> int:
        with self.lock:
            return int(self.conn.execute("SELECT COUNT(*) AS n FROM docs").fetchone()["n"])

    def count_doc_chunks(self, doc_id: str) -> int:
        with self.lock:
            r = self.conn.execute("SELECT COUNT(*) AS n FROM chunks WHERE doc_id = ?", (doc_id,))
            return int(r.fetchone()["n"])

    def all_chunks(self) -> list[ChunkRow]:
        with self.lock:
            rows = self.conn.execute("SELECT * FROM chunks ORDER BY rid").fetchall()
        return [_row(r) for r in rows]

    def doc_chunks(self, doc_id: str) -> list[ChunkRow]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? ORDER BY rid", (doc_id,)
            ).fetchall()
        return [_row(r) for r in rows]

    def chunks_overlapping(self, doc_id: str, start: int, end: int) -> list[ChunkRow]:
        with self.lock:
            rows = self.conn.execute(
                "SELECT * FROM chunks WHERE doc_id = ? AND char_start < ? AND char_end > ? ORDER BY rid",
                (doc_id, end, start),
            ).fetchall()
        return [_row(r) for r in rows]

    def chunks_by_ids(self, chunk_ids: Sequence[str]) -> dict[str, ChunkRow]:
        if not chunk_ids:
            return {}
        marks = ",".join("?" for _ in chunk_ids)
        with self.lock:
            rows = self.conn.execute(
                f"SELECT * FROM chunks WHERE chunk_id IN ({marks})", list(chunk_ids)  # noqa: S608
            ).fetchall()
        return {r["chunk_id"]: _row(r) for r in rows}

    def vec_map(self) -> list[str]:
        with self.lock:
            rows = self.conn.execute("SELECT chunk_id FROM vec_map ORDER BY pos").fetchall()
        return [r["chunk_id"] for r in rows]

    def fts_search(self, match: str, limit: int) -> list[str]:
        """BM25-ranked chunk ids for an already sanitised FTS5 MATCH expression."""
        with self.lock:
            rids = [
                r["rowid"]
                for r in self.conn.execute(
                    "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? "
                    "ORDER BY bm25(chunks_fts) LIMIT ?",
                    (match, limit),
                ).fetchall()
            ]
            if not rids:
                return []
            marks = ",".join("?" for _ in rids)
            rows = self.conn.execute(
                f"SELECT rid, chunk_id FROM chunks WHERE rid IN ({marks})", rids  # noqa: S608
            ).fetchall()
        by_rid = {r["rid"]: r["chunk_id"] for r in rows}
        return [by_rid[r] for r in rids if r in by_rid]
