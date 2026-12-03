import json

import pytest
from fastapi.testclient import TestClient

from answerable_rag.api import AppState, create_app, get_state
from answerable_rag.config import Settings
from answerable_rag.llm import OllamaUnavailable, ScriptedLLM

from .conftest import make_rag

QUOTE = "caused by the gravitational pull of the Moon"
GOOD = [
    {"answerable": True, "answer_sentences": [{"text": "The Moon's pull.", "chunk_id": "tides#0", "quote": QUOTE}]},
    {"ratings": [{"index": 0, "supported": True, "score": 5}]},
]


def make_client(llm=None, docs=None, settings=None, **kw):
    rag = make_rag(llm=llm or ScriptedLLM(), settings=settings, **({"docs": docs} if docs is not None else {}))
    state = AppState(rag.settings, rag.store, rag.index, rag.pipe, ping=lambda: False)
    return TestClient(create_app(rag.settings, state)), rag


def test_openapi_and_docs_render():
    c, _ = make_client()
    assert c.get("/openapi.json").status_code == 200
    assert "/ask" in c.get("/openapi.json").json()["paths"]
    assert c.get("/docs").status_code == 200


def test_health_with_empty_index_and_with_docs():
    c, _ = make_client(docs={})
    body = c.get("/health").json()
    assert body["chunks"] == 0 and body["ollama_reachable"] is False
    c, rag = make_client()
    assert c.get("/health").json()["chunks"] == rag.store.count_chunks() == 3


def test_ask_on_empty_index_abstains_no_documents():
    c, _ = make_client(docs={})
    body = c.post("/ask", json={"question": "anything?"}).json()
    assert body["abstain"] is True and body["reason"] == "no_documents" and body["citations"] == []


def test_ask_with_scripted_llm_is_schema_valid():
    c, _ = make_client(llm=ScriptedLLM(GOOD))
    r = c.post("/ask", json={"question": "What causes the tides?", "thresholds": {"max_retries": 0, "t_retrieval": -1.0}})
    assert r.status_code == 200
    body = r.json()
    assert body["abstain"] is False and body["supported_fraction"] == 1.0
    assert body["citations"] == [{"doc": "tides", "chunk_id": "tides#0", "quote": QUOTE}]
    assert {"answer", "citations", "abstain", "reason", "supported_fraction", "trace"} <= set(body)


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "x", "extra": 1},
                                  {"question": "x", "mode": "fuzzy"}, {"question": "x", "thresholds": {"t_support": 9}},
                                  {"question": "x" * 2001}])
def test_malformed_ask_bodies_are_422(body):
    c, _ = make_client()
    assert c.post("/ask", json=body).status_code == 422


def test_ollama_down_is_503_with_json_detail():
    c, _ = make_client(llm=ScriptedLLM([OllamaUnavailable("Model 'x' is not pulled.")]))
    r = c.post("/ask", json={"question": "What causes the tides?"})
    assert r.status_code == 503 and "not pulled" in r.json()["detail"]


def test_upload_and_traversal():
    c, rag = make_client(docs={})
    ok = c.post("/ingest", params={"filename": "note.md"}, content=b"Volcanoes erupt molten rock.")
    assert ok.status_code == 200 and ok.json()["chunks_total"] == 1
    assert rag.store.count_chunks() == 1
    for bad in ["../x.md", "a/../../b.md", "evil.exe"]:
        assert c.post("/ingest", params={"filename": bad}, content=b"x").status_code == 400


def test_folder_ingest_inside_allowed_root_only(tmp_path):
    root = tmp_path / "docs"
    (root / "set").mkdir(parents=True)
    (root / "set" / "a.md").write_text("alpha beta", encoding="utf-8")
    c, rag = make_client(docs={}, settings=Settings(allowed_root=str(root)))
    assert c.post("/ingest", json={"folder": "set"}).status_code == 200
    assert rag.store.count_chunks() == 1
    assert c.post("/ingest", json={"folder": "../.."}).status_code == 400
    assert c.post("/ingest", json={"folder": str(tmp_path)}).status_code == 400
    assert c.post("/ingest", json={"folder": "set", "extra": 1}).status_code == 422


def test_oversize_body_and_unknown_fields_rejected():
    c, _ = make_client(settings=Settings(max_body_bytes=200))
    assert c.post("/ask", json={"question": "x" * 500}).status_code == 413
    assert c.post("/ingest", params={"filename": "a.md"}, content=b"y" * 500).status_code == 413


def test_eval_latest(tmp_path):
    path = tmp_path / "eval.json"
    c, _ = make_client(settings=Settings(eval_json_path=str(path)))
    assert c.get("/eval/latest").status_code == 404
    path.write_text(json.dumps({"records": []}), encoding="utf-8")
    assert c.get("/eval/latest").json() == {"records": []}


def test_dependency_override_injects_fakes():
    c, rag = make_client(docs={})
    fake = AppState(rag.settings, rag.store, rag.index, rag.pipe, ping=lambda: True)
    c.app.dependency_overrides[get_state] = lambda: fake
    assert c.get("/health").json()["ollama_reachable"] is True
