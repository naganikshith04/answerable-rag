"""Plain-Python state machine: retrieve, gate, answer, validate, verify, retry or abstain."""

from __future__ import annotations

import logging
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from . import verify as V
from .config import Settings
from .llm import (
    AnswerOut,
    LLMBadOutput,
    RewriteOut,
    build_answer_messages,
    build_rewrite_messages,
    parse_model,
    schema_of,
)
from .retrieve import Hit, HybridIndex, gate_score, merge_hits

log = logging.getLogger(__name__)

Reason = Literal[
    "no_documents", "low_retrieval", "model_declined", "no_valid_citation", "unsupported", "retry_exhausted"
]


# A `partial` answer needs at least this fraction of sentences supported; below it the answer abstains.
MIN_PARTIAL_FRACTION = 0.3


class Thresholds(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_retrieval: float = Field(0.0, ge=-1.0, le=1.0)
    t_support: float = Field(0.5, ge=0.0, le=1.01)
    max_retries: int = Field(2, ge=0, le=5)
    max_llm_calls: int = Field(12, ge=1, le=100)


class Citation(BaseModel):
    doc: str
    chunk_id: str
    quote: str


class Passage(BaseModel):
    chunk_id: str
    doc: str
    text: str
    fused: float
    dense: float | None = None
    bm25_rank: int | None = None


class AskResult(BaseModel):
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)
    abstain: bool
    outcome: Literal["answered", "partial", "abstain"]
    reason: Reason | None = None
    supported_fraction: float | None = None
    verifier_score: float | None = None
    top_score: float | None = None
    declined: bool = False
    unsupported: list[str] = Field(default_factory=list)
    retries: int = 0
    llm_calls: int = 0
    draft: str | None = None
    passages: list[Passage] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class Pipeline:
    def __init__(
        self,
        index: HybridIndex,
        llm: Any,
        settings: Settings,
        *,
        judge_llm: Any = None,
        judge_model: str | None = None,
    ) -> None:
        self.index, self.llm, self.settings = index, llm, settings
        self.judge_llm = judge_llm or llm
        self.judge_model = judge_model

    def default_thresholds(self) -> Thresholds:
        s = self.settings
        return Thresholds(
            t_retrieval=s.t_retrieval,
            t_support=s.t_support,
            max_retries=s.max_retries,
            max_llm_calls=s.max_llm_calls,
        )

    @staticmethod
    def _passages(hits: list[Hit]) -> list[Passage]:
        return [
            Passage(chunk_id=h.chunk_id, doc=h.doc_id, text=h.text, fused=round(h.fused, 5),
                    dense=None if h.dense is None else round(h.dense, 4), bm25_rank=h.bm25_rank)
            for h in hits
        ]

    def ask(self, question: str, mode: str = "hybrid", thresholds: Thresholds | None = None) -> AskResult:
        th = thresholds or self.default_thresholds()
        k = self.settings.k
        trace: list[dict[str, Any]] = []
        calls = retries = 0
        draft: str | None = None
        top = 0.0
        hits: list[Hit] = []

        def finish(outcome: str, reason: str | None, **kw: Any) -> AskResult:
            return AskResult(
                abstain=outcome == "abstain", outcome=outcome, reason=reason,  # type: ignore[arg-type]
                top_score=round(top, 4), retries=retries, llm_calls=calls, draft=draft,
                passages=self._passages(hits[: k + 2 * retries]), trace=trace, **kw,
            )

        if self.index.store.count_chunks() == 0:
            trace.append({"step": "retrieve", "n": 0, "note": "index is empty"})
            return finish("abstain", "no_documents")

        query = question
        hits = self.index.search(question, mode, k)
        last_reason = "low_retrieval"
        while True:
            top = gate_score(hits, mode)
            trace.append({"step": "retrieve" if retries == 0 else "re-retrieve", "query": query,
                          "top_score": round(top, 4), "chunks": [h.chunk_id for h in hits]})
            frac: float | None = None
            vscore: float | None = None
            if not hits or top < th.t_retrieval:
                last_reason = "low_retrieval"
                trace.append({"step": "gate", "passed": False, "top_score": round(top, 4),
                              "t_retrieval": th.t_retrieval})
            else:
                trace.append({"step": "gate", "passed": True, "top_score": round(top, 4)})
                messages, used = build_answer_messages(question, hits[: k + 2 * retries], self.settings.num_ctx)
                calls += 1
                try:
                    out = parse_model(AnswerOut, self.llm.chat_json(schema_of(AnswerOut), messages))
                except LLMBadOutput:
                    out = None
                if out is not None:
                    draft = " ".join(s.text for s in out.answer_sentences) or draft
                trace.append({"step": "answer", "answerable": bool(out and out.answerable),
                              "sentences": len(out.answer_sentences) if out else 0})
                if out is None or not out.answerable or not out.answer_sentences:
                    last_reason = "model_declined"
                else:
                    by_id = {h.chunk_id: h for h in used}
                    valid, dropped = V.validate_citations(out.answer_sentences, by_id)
                    trace.append({"step": "validate", "valid": len(valid), "dropped": dropped})
                    if not valid:
                        last_reason = "no_valid_citation"
                    else:
                        calls += 1
                        try:
                            flags, scores = V.verify(self.judge_llm, self.judge_model, valid, by_id)
                        except LLMBadOutput:
                            flags, scores = [False] * len(valid), [1] * len(valid)
                        frac = sum(flags) / len(flags)
                        vscore = sum(scores) / len(scores)
                        trace.append({"step": "verify", "supported_fraction": round(frac, 4),
                                      "verifier_score": round(vscore, 3), "t_support": th.t_support,
                                      "ratings": [{"supported": f, "score": s} for f, s in zip(flags, scores)]})
                        supported = [v for v, f in zip(valid, flags) if f]
                        unsupported = [v.text for v, f in zip(valid, flags) if not f]
                        common: dict[str, Any] = {"supported_fraction": round(frac, 4),
                                                  "verifier_score": round(vscore, 3),
                                                  "unsupported": unsupported}
                        if frac >= th.t_support or (supported and frac >= MIN_PARTIAL_FRACTION):
                            kept = supported or valid
                            outcome = "answered" if frac >= th.t_support else "partial"
                            trace.append({"step": outcome, "kept": len(kept)})
                            return finish(
                                outcome, None, answer=" ".join(v.text for v in kept),
                                citations=[Citation(doc=v.doc_id, chunk_id=v.chunk_id, quote=v.quote)
                                           for v in kept], **common,
                            )
                        last_reason = "unsupported"

            if retries < th.max_retries and calls + 3 <= th.max_llm_calls:
                retries += 1
                calls += 1
                try:
                    raw = self.llm.chat_json(schema_of(RewriteOut), build_rewrite_messages(question, last_reason))
                    query = parse_model(RewriteOut, raw).query.strip() or question
                except LLMBadOutput:
                    query = question
                trace.append({"step": "rewrite", "reason": last_reason, "query": query})
                hits = merge_hits(hits, self.index.search(query, mode, k))
                continue
            final = "retry_exhausted" if retries > 0 else last_reason
            trace.append({"step": "abstain", "reason": final})
            log.info("abstain reason=%s retries=%d calls=%d", final, retries, calls)
            return finish("abstain", final, supported_fraction=None if frac is None else round(frac, 4),
                          verifier_score=None if vscore is None else round(vscore, 3),
                          declined=last_reason == "model_declined")
