"""Hybrid retrieval: FAISS dense search + SQLite FTS5 BM25, fused with reciprocal rank fusion."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sqlite3
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol, Sequence

import faiss
import numpy as np

from .llm import map_ollama_error
from .store import Store

log = logging.getLogger(__name__)
MODES = ("dense", "keyword", "hybrid")
_STOPWORDS = set(
    "a an the of in on at to is are was were be been what which who whom when where why how did does "
    "do for by with and or from as that this it its".split()
)


class IndexMismatch(RuntimeError):
    """The persisted index was built with a different embedding model or dimension."""


class IndexCorrupt(RuntimeError):
    """The index could not be read or rebuilt."""


class Embedder(Protocol):
    name: str
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    out = np.ascontiguousarray(arr, dtype=np.float32)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return np.ascontiguousarray(out / norms, dtype=np.float32)


class HashEmbedder:
    """Deterministic signed bag-of-words hashing embedder for tests and the offline harness."""

    def __init__(self, dim: int = 256, name: str | None = None) -> None:
        self.dim = dim
        self.name = name or f"hash-{dim}"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for tok in re.findall(r"\w+", text.lower()):
                h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big")
                out[i, h % self.dim] += 1.0 if (h >> 63) == 0 else -1.0
        return l2_normalize(out)


class OllamaEmbedder:
    def __init__(self, host: str, model: str = "nomic-embed-text", timeout: float = 60.0, client=None):
        import ollama

        self.name = model
        self._model = model
        self._client = client or ollama.Client(host=host, timeout=timeout)
        self._dim: int | None = None

    @property
    def dim(self) -> int:
        if self._dim is None:
            self._dim = int(self._raw(["dimension probe"]).shape[1])
        return self._dim

    def _raw(self, texts: Sequence[str]) -> np.ndarray:
        try:
            resp = self._client.embed(model=self._model, input=list(texts))
            return np.asarray(resp["embeddings"], dtype=np.float32)
        except Exception as exc:
            mapped = map_ollama_error(exc, self._model)
            if mapped:
                raise mapped from exc
            raise

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        parts = [self._raw(texts[i : i + 32]) for i in range(0, len(texts), 32)]
        arr = np.vstack(parts) if parts else np.zeros((0, self.dim), dtype=np.float32)
        self._dim = int(arr.shape[1]) if arr.size else self._dim
        return l2_normalize(arr)


@dataclass
class Hit:
    chunk_id: str
    doc_id: str
    text: str
    source: str
    char_start: int
    char_end: int
    dense: float | None
    dense_rank: int | None
    bm25_rank: int | None
    fused: float

    def to_dict(self) -> dict:
        return asdict(self)


def sanitize_fts(query: str) -> str:
    """Quote every token so FTS5 operators, NEAR, *, parentheses and quotes are inert."""
    tokens = re.findall(r"\w+", query.lower())
    content = [t for t in tokens if t not in _STOPWORDS] or tokens
    return " OR ".join(f'"{t}"' for t in content[:40])


def rrf(rank_lists: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal rank fusion. Ranks are 1-based; ties keep first-seen order."""
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: -kv[1])


def gate_score(hits: Sequence[Hit], mode: str = "hybrid") -> float:
    if not hits:
        return 0.0
    if mode == "keyword":
        return max(h.fused for h in hits)
    return max((h.dense for h in hits if h.dense is not None), default=0.0)


def merge_hits(a: Sequence[Hit], b: Sequence[Hit]) -> list[Hit]:
    best: dict[str, Hit] = {}
    for h in list(a) + list(b):
        if h.chunk_id not in best or h.fused > best[h.chunk_id].fused:
            best[h.chunk_id] = h
    return sorted(best.values(), key=lambda h: -h.fused)


class HybridIndex:
    def __init__(
        self,
        store: Store,
        embedder: Embedder,
        index_path: str | None = None,
        *,
        strict: bool = False,
        rrf_k: int = 60,
    ) -> None:
        self.store, self.embedder, self.index_path = store, embedder, index_path
        self.strict, self.rrf_k = strict, rrf_k
        self._index: faiss.Index | None = None
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}

    def _want(self) -> dict[str, str]:
        return {
            "embed_model": self.embedder.name,
            "dim": str(self.embedder.dim),
            "version": str(self.store.version()),
        }

    def _have(self) -> dict[str, str | None]:
        return {k: self.store.get_meta("index_" + k) for k in ("embed_model", "dim", "version")}

    def ensure(self) -> bool:
        """Make the in-memory index current. Returns False when there is nothing to search."""
        if self.store.count_chunks() == 0:
            self._index, self._ids, self._pos = None, [], {}
            return False
        want, have = self._want(), self._have()
        if self._index is not None and have == want:
            return True
        for key, label in (("embed_model", "embedding model"), ("dim", "dimension")):
            if have[key] is not None and have[key] != want[key] and self.strict:
                raise IndexMismatch(
                    f"Index was built with {label} {have[key]!r} but {want[key]!r} is configured."
                )
        path = Path(self.index_path) if self.index_path else None
        if have == want and path is not None and path.is_file():
            try:
                idx = faiss.read_index(str(path))
                ids = self.store.vec_map()
                if idx.d != int(want["dim"]) or idx.ntotal != len(ids):
                    raise IndexCorrupt("index file does not match the store")
                self._set(idx, ids)
                return True
            except (RuntimeError, IndexCorrupt, OSError):
                log.warning("index file unreadable; rebuilding")
        self.rebuild()
        return True

    def _set(self, idx: faiss.Index, ids: list[str]) -> None:
        self._index, self._ids = idx, ids
        self._pos = {cid: i for i, cid in enumerate(ids)}

    def rebuild(self) -> None:
        rows = self.store.all_chunks()
        vecs = l2_normalize(self.embedder.embed([r.text for r in rows]))
        idx = faiss.IndexFlatIP(int(vecs.shape[1]))
        idx.add(vecs)
        ids = [r.chunk_id for r in rows]
        if self.index_path:
            tmp = self.index_path + ".tmp"
            try:
                Path(self.index_path).parent.mkdir(parents=True, exist_ok=True)
                faiss.write_index(idx, tmp)
                os.replace(tmp, self.index_path)
            except (RuntimeError, OSError) as exc:
                raise IndexCorrupt("Could not write the index file; check the index path.") from exc
        self.store.set_vec_map(ids)
        for key, value in self._want().items():
            self.store.set_meta("index_" + key, value)
        self.store.set_meta("index_dim", str(vecs.shape[1]))
        self._set(idx, ids)

    def keyword_search(self, query: str, limit: int) -> list[str]:
        match = sanitize_fts(query)
        if not match:
            return []
        try:
            return self.store.fts_search(match, limit)
        except sqlite3.Error:
            return []

    def search(self, query: str, mode: str = "hybrid", k: int = 5) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if not self.ensure():
            return []
        cand = max(k * 4, 20)
        q = None
        dense_ids: list[str] = []
        if mode != "keyword":
            assert self._index is not None
            q = l2_normalize(self.embedder.embed([query]))
            if q.shape[1] != self._index.d:
                raise IndexMismatch("Query embedding dimension differs from the index dimension.")
            _, I = self._index.search(q, min(cand, self._index.ntotal))
            dense_ids = [self._ids[i] for i in I[0] if i >= 0]
        kw_ids = self.keyword_search(query, cand) if mode != "dense" else []
        lists = {"dense": [dense_ids], "keyword": [kw_ids], "hybrid": [dense_ids, kw_ids]}[mode]
        fused = rrf(lists, self.rrf_k)[:k]
        rows = self.store.chunks_by_ids([cid for cid, _ in fused])
        d_rank = {c: i + 1 for i, c in enumerate(dense_ids)}
        k_rank = {c: i + 1 for i, c in enumerate(kw_ids)}
        hits = []
        for cid, score in fused:
            r = rows[cid]
            dense = None
            if q is not None and self._index is not None:
                dense = float(q[0] @ self._index.reconstruct(self._pos[cid]))
            hits.append(
                Hit(cid, r.doc_id, r.text, r.source, r.char_start, r.char_end,
                    dense, d_rank.get(cid), k_rank.get(cid), score)
            )
        return hits
