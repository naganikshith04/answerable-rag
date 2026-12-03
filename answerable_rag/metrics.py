"""Evaluation metrics. Abstention is the positive class.

Convention: any ratio with a zero denominator is reported as 0.0 (for example precision when
nothing was abstained). The TypeScript copy in web/lib/metrics.ts follows the same convention.
"""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np


def safe_div(n: float, d: float) -> float:
    return n / d if d else 0.0


def confusion(abstained: Sequence[bool], answerable: Sequence[bool]) -> dict[str, int]:
    """tp: unanswerable and abstained. fp: answerable but abstained (over-abstention)."""
    tp = fp = fn = tn = 0
    for a, ok in zip(abstained, answerable):
        if a and not ok:
            tp += 1
        elif a and ok:
            fp += 1
        elif not a and not ok:
            fn += 1
        else:
            tn += 1
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def abstention_metrics(c: Mapping[str, int]) -> dict[str, float]:
    precision = safe_div(c["tp"], c["tp"] + c["fp"])
    recall = safe_div(c["tp"], c["tp"] + c["fn"])
    f1 = safe_div(2 * precision * recall, precision + recall)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "over_abstention": safe_div(c["fp"], c["fp"] + c["tn"]),
    }


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred: str, golds: Iterable[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(g) for g in golds))


def _f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    overlap = sum((Counter(p) & Counter(g)).values())
    if overlap == 0:
        return 0.0
    pr, rc = overlap / len(p), overlap / len(g)
    return 2 * pr * rc / (pr + rc)


def token_f1(pred: str, golds: Iterable[str]) -> float:
    return max((_f1(pred, g) for g in golds), default=0.0)


def contains_gold(pred: str, golds: Iterable[str]) -> float:
    p = f" {normalize_answer(pred)} "
    return float(any((ng := normalize_answer(g)) and f" {ng} " in p for g in golds))


def citation_hit(cited_ids: Iterable[str], gold_ids: Iterable[str]) -> float:
    return float(bool(set(cited_ids) & set(gold_ids)))


def span_hit(cited_texts: Iterable[str], golds: Iterable[str]) -> float:
    return float(any(contains_gold(t, golds) for t in cited_texts))


def recall_at_k(ranked: Sequence[Sequence[str]], gold: Sequence[set[str]], k: int) -> float:
    pairs = [(r, g) for r, g in zip(ranked, gold) if g]
    return safe_div(sum(bool(set(r[:k]) & g) for r, g in pairs), len(pairs))


def percentile(values: Sequence[float], q: float) -> float:
    return float(np.percentile(values, q)) if len(values) else 0.0


def bootstrap_ci(
    rows: Sequence[Any], stat: Callable[[Sequence[Any]], float],
    n_boot: int = 1000, seed: int = 0, alpha: float = 0.05,
) -> tuple[float, float]:
    n = len(rows)
    if n == 0:
        return (0.0, 0.0)
    rng = np.random.default_rng(seed)
    vals = [stat([rows[i] for i in idx]) for idx in rng.integers(0, n, size=(n_boot, n))]
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def paired_difference(
    rows_a: Sequence[Any], rows_b: Sequence[Any], stat: Callable[[Sequence[Any]], float],
    n_boot: int = 1000, seed: int = 0,
) -> dict[str, Any]:
    """Paired bootstrap of stat(a) - stat(b). Flags differences whose 95% CI contains zero."""
    n = min(len(rows_a), len(rows_b))
    diff = stat(rows_a) - stat(rows_b)
    if n == 0:
        return {"diff": 0.0, "lo": 0.0, "hi": 0.0, "significant": False}
    rng = np.random.default_rng(seed)
    vals = []
    for idx in rng.integers(0, n, size=(n_boot, n)):
        vals.append(stat([rows_a[i] for i in idx]) - stat([rows_b[i] for i in idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"diff": float(diff), "lo": float(lo), "hi": float(hi), "significant": not (lo <= 0.0 <= hi)}


# ---- threshold sweep over per-question signals ---------------------------------
def abstain_at(sig: Mapping[str, Any], t_retrieval: float, t_support: float) -> bool:
    if sig.get("declined"):
        return True
    if float(sig["top_score"]) < t_retrieval:
        return True
    frac = sig.get("supported_fraction")
    if frac is None:
        return True
    return float(frac) < t_support


def metrics_from_signals(
    rows: Sequence[Mapping[str, Any]], t_retrieval: float, t_support: float
) -> dict[str, float]:
    abst = [abstain_at(r["signals"], t_retrieval, t_support) for r in rows]
    ok = [r["label"] == "answerable" for r in rows]
    return abstention_metrics(confusion(abst, ok))


def sweep(
    rows: Sequence[Mapping[str, Any]], t_retrieval: float, t_support_grid: Sequence[float]
) -> list[dict[str, float]]:
    return [
        {"t_support": t, **metrics_from_signals(rows, t_retrieval, t)} for t in t_support_grid
    ]


def select_operating_point(
    dev_rows: Sequence[Mapping[str, Any]],
    t_retrieval_grid: Sequence[float],
    t_support_grid: Sequence[float],
    over_abstention_budget: float = 0.2,
) -> dict[str, float]:
    """Max abstention recall subject to over-abstention <= budget. Refuses any non-dev row."""
    if any(r.get("split") != "dev" for r in dev_rows):
        raise ValueError("operating point must be selected on dev rows only")
    candidates = []
    for tr in t_retrieval_grid:
        for ts in t_support_grid:
            m = metrics_from_signals(dev_rows, tr, ts)
            candidates.append({"t_retrieval": tr, "t_support": ts, **m})
    if not candidates:
        return {"t_retrieval": 0.0, "t_support": 0.0, "precision": 0.0, "recall": 0.0,
                "f1": 0.0, "over_abstention": 0.0}
    within = [c for c in candidates if c["over_abstention"] <= over_abstention_budget]
    if not within:
        return min(candidates, key=lambda c: (c["over_abstention"], c["t_support"], c["t_retrieval"]))
    return max(within, key=lambda c: (c["recall"], c["precision"], -c["t_support"], -c["t_retrieval"]))
