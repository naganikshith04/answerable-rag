import socket
from types import SimpleNamespace

import pytest

from answerable_rag.config import Settings
from answerable_rag.ingest import ingest_bytes
from answerable_rag.llm import ScriptedLLM
from answerable_rag.pipeline import Pipeline
from answerable_rag.retrieve import HashEmbedder, HybridIndex
from answerable_rag.store import Store

DOCS = {
    "france.md": "Paris is the capital of France. The Seine flows through Paris and the Eiffel Tower stands on the Champ de Mars.",
    "tides.md": "Tides are caused by the gravitational pull of the Moon and the Sun on the oceans.",
    "bread.md": "Sourdough bread uses a fermented starter of flour and water instead of commercial yeast.",
}

_real_connect = socket.socket.connect


@pytest.fixture(autouse=True)
def _block_ollama_port(monkeypatch):
    """No test may open a socket to the Ollama port."""

    def guarded(self, address, *a, **k):
        if isinstance(address, tuple) and len(address) >= 2 and address[1] == 11434:
            raise RuntimeError("tests must not contact Ollama (port 11434)")
        return _real_connect(self, address, *a, **k)

    monkeypatch.setattr(socket.socket, "connect", guarded)


def make_rag(docs=DOCS, settings=None, llm=None, dim=128, index_path=None):
    settings = settings or Settings()
    store = Store()
    for name, text in docs.items():
        ingest_bytes(store, name, text.encode(), settings)
    index = HybridIndex(store, HashEmbedder(dim), index_path)
    llm = llm or ScriptedLLM()
    pipe = Pipeline(index, llm, settings)
    return SimpleNamespace(settings=settings, store=store, index=index, llm=llm, pipe=pipe)


@pytest.fixture
def rag():
    return make_rag()
