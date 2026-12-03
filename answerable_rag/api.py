"""FastAPI service. Binds to 127.0.0.1 by default; CORS is limited to the local web origin."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Callable, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from .config import Settings, load_settings
from .ingest import IngestError, ingest_bytes, ingest_folder
from .llm import OllamaLLM, OllamaUnavailable, ollama_reachable
from .pipeline import AskResult, Pipeline, Thresholds
from .retrieve import HybridIndex, IndexCorrupt, IndexMismatch, OllamaEmbedder
from .store import Store

log = logging.getLogger(__name__)


@dataclass
class AppState:
    settings: Settings
    store: Store
    index: HybridIndex
    pipeline: Pipeline
    ping: Callable[[], bool] = lambda: False
    warm: Callable[[], None] | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    @classmethod
    def default(cls, settings: Settings) -> "AppState":
        store = Store(settings.db_path)
        embedder = OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.timeout_s)
        index = HybridIndex(store, embedder, settings.index_path)
        llm = OllamaLLM(settings.ollama_url, settings.gen_model, settings.num_ctx,
                        settings.timeout_s, settings.first_timeout_s)
        pipeline = Pipeline(index, llm, settings, judge_model=settings.judge_model)
        return cls(settings, store, index, pipeline,
                   ping=lambda: ollama_reachable(settings.ollama_url), warm=llm.warm)


class ThresholdsIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_retrieval: float | None = Field(None, ge=-1.0, le=1.0)
    t_support: float | None = Field(None, ge=0.0, le=1.01)
    max_retries: int | None = Field(None, ge=0, le=5)


class AskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
    mode: Literal["dense", "keyword", "hybrid"] = "hybrid"
    thresholds: ThresholdsIn | None = None


class IngestFolderRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    folder: Annotated[str, StringConstraints(min_length=1, max_length=300)]


def get_state(request: Request) -> AppState:
    return request.app.state.rag


def create_app(settings: Settings | None = None, state: AppState | None = None) -> FastAPI:
    settings = settings or (state.settings if state else load_settings())
    app = FastAPI(title="Answerable RAG", version="0.1.0")
    app.state.rag = state or AppState.default(settings)

    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.web_origin],
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )

    @app.middleware("http")
    async def limit_body(request: Request, call_next):  # type: ignore[no-untyped-def]
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > settings.max_body_bytes:
            return JSONResponse({"detail": "Request body too large."}, status_code=413)
        return await call_next(request)

    @app.exception_handler(OllamaUnavailable)
    async def _ollama(_: Request, exc: OllamaUnavailable) -> JSONResponse:
        return JSONResponse({"detail": str(exc), "kind": "ollama_unavailable"}, status_code=503)

    @app.exception_handler(IndexCorrupt)
    @app.exception_handler(IndexMismatch)
    async def _index(_: Request, exc: Exception) -> JSONResponse:
        msg = f"{exc} Re-ingest your documents to rebuild the index."
        return JSONResponse({"detail": msg, "kind": "index_error"}, status_code=503)

    @app.get("/health")
    def health(st: AppState = Depends(get_state), warm: bool = False) -> dict[str, Any]:
        warmed = None
        if warm and st.warm is not None:
            try:
                st.warm()
                warmed = True
            except Exception:  # health must never fail because the model is cold or missing
                warmed = False
        return {
            "status": "ok",
            "documents": st.store.count_docs(),
            "chunks": st.store.count_chunks(),
            "embed_model": st.settings.embed_model,
            "gen_model": st.settings.gen_model,
            "judge_model": st.settings.judge_model,
            "ollama_reachable": bool(st.ping()),
            "warmed": warmed,
        }

    @app.post("/ask", response_model=AskResult)
    def ask(body: AskRequest, st: AppState = Depends(get_state)) -> AskResult:
        th = st.pipeline.default_thresholds()
        if body.thresholds:
            update = body.thresholds.model_dump(exclude_none=True)
            th = Thresholds(**{**th.model_dump(), **update})
        log.info("ask question_chars=%d mode=%s", len(body.question), body.mode)
        with st.lock:
            return st.pipeline.ask(body.question, body.mode, th)

    @app.post("/ingest")
    async def ingest(request: Request, filename: str | None = None, st: AppState = Depends(get_state)):
        s = st.settings

        def work_upload(data: bytes) -> list[Any]:
            with st.lock:
                report = ingest_bytes(st.store, filename or "", data, s)
                st.index.ensure()
                return [report]

        def work_folder(target: Path) -> list[Any]:
            with st.lock:
                reports = ingest_folder(st.store, target, s)
                st.index.ensure()
                return reports

        try:
            if filename is not None:
                data = await request.body()
                if len(data) > s.max_file_bytes:
                    raise IngestError(f"Upload exceeds the {s.max_file_bytes} byte limit.")
                reports = await run_in_threadpool(work_upload, data)
            else:
                try:
                    req = IngestFolderRequest.model_validate(json.loads(await request.body() or b"{}"))
                except (ValueError, ValidationError) as exc:
                    raise HTTPException(422, "Expected JSON {\"folder\": \"<path>\"} or ?filename=<name>.") from exc
                root = Path(s.allowed_root).resolve()
                target = (root / req.folder).resolve()
                if not target.is_relative_to(root):
                    raise IngestError("Folder must be inside the allowed document root.")
                reports = await run_in_threadpool(work_folder, target)
        except IngestError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {
            "ingested": [{"doc_id": r.doc_id, "chunks": r.chunks, "skipped": r.skipped} for r in reports],
            "chunks_total": st.store.count_chunks(),
        }

    @app.get("/eval/latest")
    def eval_latest(st: AppState = Depends(get_state)) -> Any:
        path = Path(st.settings.eval_json_path)
        if not path.is_file():
            raise HTTPException(404, "No eval export yet. Run python -m evals.run first.")
        return JSONResponse(json.loads(path.read_text(encoding="utf-8")))

    return app
