import re

import pytest

from answerable_rag.config import Settings
from answerable_rag.ingest import ingest_bytes
from answerable_rag.retrieve import HashEmbedder, HybridIndex, IndexMismatch, rrf, sanitize_fts
from answerable_rag.store import Store

from .conftest import make_rag

HOSTILE = ['"', 'AND', 'OR NOT', '*', 'NEAR(', 'a AND (b', '"unbalanced', '))((', "x' OR 1=1 --",
           'NEAR(a b, 2)', '^col:thing', 'tides*', '', '   ', '\x00', '{a b}', 'title:"x" -y']

QA = [("What causes the tides in the oceans?", "tides#0"), ("capital of France", "france#0"),
      ("sourdough starter instead of yeast", "bread#0")]


def test_embeddings_float32_contiguous_normalised():
    v = HashEmbedder(64).embed(["hello world", "", "hello"])
    assert v.dtype.name == "float32" and v.flags["C_CONTIGUOUS"]
    assert abs(float((v[0] ** 2).sum()) - 1.0) < 1e-5 and float((v[1] ** 2).sum()) == 0.0


@pytest.mark.parametrize("question,expected", QA)
def test_hybrid_rank_one(rag, question, expected):
    assert rag.index.search(question, "hybrid", 3)[0].chunk_id == expected


def test_hybrid_matches_best_single_mode(rag):
    def r1(mode):
        return sum(rag.index.search(q, mode, 3)[0].chunk_id == e for q, e in QA)

    assert r1("hybrid") >= max(r1("dense"), r1("keyword"))


def test_hit_fields(rag):
    hit = rag.index.search("capital of France", "hybrid", 3)[0]
    assert hit.dense is not None and hit.bm25_rank == 1 and hit.fused > 0
    assert rag.index.search("capital of France", "keyword", 3)[0].dense is None


def test_rrf_hand_computed():
    out = rrf([["a", "b", "c"], ["b", "c", "d"]], k=60)
    assert [c for c, _ in out] == ["b", "c", "a", "d"]
    assert out[0][1] == pytest.approx(1 / 62 + 1 / 61)
    assert out[2][1] == pytest.approx(1 / 61)


@pytest.mark.parametrize("q", HOSTILE)
def test_hostile_queries_never_raise(rag, q):
    for mode in ("dense", "keyword", "hybrid"):
        assert isinstance(rag.index.search(q, mode, 3), list)
    match = sanitize_fts(q)
    assert all(re.fullmatch(r'"\w+"', part) for part in match.split(" OR ")) or match == ""


def test_empty_index_returns_empty():
    idx = HybridIndex(Store(), HashEmbedder(16))
    assert idx.search("anything") == []


def test_model_change_rebuilds_or_errors(tmp_path):
    path = str(tmp_path / "i.faiss")
    r = make_rag(dim=16, index_path=path)
    r.index.ensure()
    assert r.store.get_meta("index_dim") == "16"
    strict = HybridIndex(r.store, HashEmbedder(32), path, strict=True)
    with pytest.raises(IndexMismatch):
        strict.ensure()
    renamed = HybridIndex(r.store, HashEmbedder(16, name="other-model"), path, strict=True)
    with pytest.raises(IndexMismatch):
        renamed.ensure()
    lenient = HybridIndex(r.store, HashEmbedder(32), path)
    assert lenient.ensure() and lenient._index.d == 32
    assert r.store.get_meta("index_dim") == "32"


def test_index_persisted_and_reloaded(tmp_path):
    path = str(tmp_path / "i.faiss")
    r = make_rag(index_path=path)
    r.index.ensure()
    again = HybridIndex(r.store, HashEmbedder(128), path)
    assert again.ensure() and again._index.ntotal == r.store.count_chunks()


def test_new_document_triggers_rebuild(rag):
    rag.index.ensure()
    before = rag.index._index.ntotal
    ingest_bytes(rag.store, "extra.md", b"Volcanoes erupt molten rock", Settings())
    assert rag.index.search("volcanoes erupt", "hybrid", 1)[0].chunk_id == "extra#0"
    assert rag.index._index.ntotal == before + 1
