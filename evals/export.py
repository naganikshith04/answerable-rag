"""Export web/public/eval.json from committed result files, and its pydantic schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from answerable_rag.metrics import sweep

PR_GRID = [round(i * 0.05, 2) for i in range(21)] + [1.01]


class Signals(BaseModel):
    model_config = ConfigDict(extra="forbid")
    top_score: float
    supported_fraction: float | None
    verifier_score: float | None
    declined: bool


class EvalRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str
    split: Literal["dev", "test"]
    category: str | None
    label: Literal["answerable", "unanswerable"]
    question: str
    signals: Signals
    outcome: Literal["answered", "abstain"]
    cited_quote: str | None


class PRPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_support: float
    precision: float
    recall: float
    f1: float
    over_abstention: float


class OperatingPoint(BaseModel):
    model_config = ConfigDict(extra="forbid")
    t_retrieval: float
    t_support: float


class EvalExport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    generated: str | None
    dataset_sha256: str | None
    models: dict[str, str | None]
    operating_point: OperatingPoint | None
    records: list[EvalRecord]
    pr_curve: list[PRPoint]


def _latest(results_dir: Path) -> dict[str, dict[str, Any]]:
    best: dict[str, dict[str, Any]] = {}
    for path in sorted(results_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            split = data["meta"]["split"]
        except (ValueError, KeyError):
            continue
        if "records" in data:
            best[split] = data
    return best


def export_ui(results_dir: str | Path, out_path: str | Path) -> dict[str, Any] | None:
    latest = _latest(Path(results_dir))
    if not latest:
        return None
    ref = latest.get("test") or latest["dev"]
    thr = ref["meta"]["thresholds"]
    records = [r for split in ("dev", "test") if split in latest for r in latest[split]["records"]]
    curve_rows = [r for r in records if r["split"] == ref["meta"]["split"]]
    pr = [{"t_support": p["t_support"], "precision": p["precision"], "recall": p["recall"],
           "f1": p["f1"], "over_abstention": p["over_abstention"]}
          for p in sweep(curve_rows, thr["t_retrieval"], PR_GRID)]
    doc = {
        "generated": ref["meta"]["timestamp"],
        "dataset_sha256": ref["meta"]["dataset_sha256"],
        "models": ref["meta"]["models"],
        "operating_point": {"t_retrieval": thr["t_retrieval"], "t_support": thr["t_support"]},
        "records": records,
        "pr_curve": pr,
    }
    EvalExport.model_validate(doc)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc
