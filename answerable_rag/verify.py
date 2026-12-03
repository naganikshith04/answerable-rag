"""Server-side citation validation and per-claim verification."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .llm import VerifyOut, build_verify_messages, parse_model, schema_of

MIN_SUPPORT_SCORE = 3


@dataclass(frozen=True)
class ValidSentence:
    text: str
    chunk_id: str
    doc_id: str
    quote: str


def normalise(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).lower()
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(s.split())


def quote_in_chunk(quote: str, chunk_text: str) -> bool:
    nq = normalise(quote)
    if len(nq) < 3:
        return False
    return f" {nq} " in f" {normalise(chunk_text)} "


def validate_citations(
    sentences: Sequence[Any], hits_by_id: Mapping[str, Any]
) -> tuple[list[ValidSentence], list[dict[str, str]]]:
    """Keep only sentences whose chunk was retrieved and whose quote is verbatim in that chunk."""
    valid: list[ValidSentence] = []
    dropped: list[dict[str, str]] = []
    for s in sentences:
        hit = hits_by_id.get(s.chunk_id)
        if not s.text.strip():
            reason = "empty_text"
        elif hit is None:
            reason = "unknown_chunk"
        elif not quote_in_chunk(s.quote, hit.text):
            reason = "quote_not_in_chunk"
        else:
            valid.append(ValidSentence(s.text.strip(), s.chunk_id, hit.doc_id, s.quote.strip()))
            continue
        dropped.append({"chunk_id": s.chunk_id[:80], "reason": reason})
    return valid, dropped


def verify(
    llm: Any,
    model: str | None,
    valid: Sequence[ValidSentence],
    hits_by_id: Mapping[str, Any],
) -> tuple[list[bool], list[int]]:
    """One judge call rating every sentence against its cited chunk. Missing ratings count as unsupported."""
    claims = [(v.text, v.chunk_id, hits_by_id[v.chunk_id].text) for v in valid]
    raw = llm.chat_json(schema_of(VerifyOut), build_verify_messages(claims), model=model)
    out = parse_model(VerifyOut, raw)
    by_index = {r.index: r for r in out.ratings}
    flags: list[bool] = []
    scores: list[int] = []
    for i in range(len(valid)):
        r = by_index.get(i)
        if r is None:
            flags.append(False)
            scores.append(1)
        else:
            flags.append(bool(r.supported and r.score >= MIN_SUPPORT_SCORE))
            scores.append(r.score)
    return flags, scores
