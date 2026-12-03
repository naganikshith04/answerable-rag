"""Eval runner: baselines B0-B4, ablations, dev-tuned thresholds frozen for test.

    python -m evals.run --split dev --models llama3.1:8b
    python -m evals.run --split test --models llama3.1:8b --freeze-from dev
    python -m evals.run --fake            # offline smoke run with a rule-based fake LLM
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from answerable_rag import metrics as M
from answerable_rag.config import Settings, load_settings
from answerable_rag.ingest import ingest_folder
from answerable_rag.llm import (
    AnswerOut, CachedLLM, ClosedBookOut, LLMBadOutput, OllamaLLM, OllamaUnavailable,
    RuleBasedFakeLLM, build_answer_messages, build_closed_book_messages, parse_model, schema_of,
)
from answerable_rag.pipeline import AskResult, Pipeline, Thresholds
from answerable_rag.retrieve import Embedder, HashEmbedder, HybridIndex, OllamaEmbedder, gate_score
from answerable_rag.store import Store

from .export import export_ui
from .report import render_markdown

T_RET_GRID = [round(i * 0.05, 2) for i in range(19)]
T_SUP_GRID = [round(i * 0.05, 2) for i in range(21)] + [1.01]
PERMISSIVE = Thresholds(t_retrieval=-1.0, t_support=0.0, max_retries=0, max_llm_calls=12)
KS = (1, 3, 5, 10)


@dataclass
class Ctx:
    store: Store
    index: HybridIndex
    llm: Any
    settings: Settings
    pipeline: Pipeline
    judge_pipeline: Pipeline | None


def load_items(data_dir: str | Path, split: str) -> list[dict[str, Any]]:
    path = Path(data_dir) / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_ctx(data_dir: str | Path, settings: Settings, llm: Any, embedder: Embedder,
              judge_model: str | None = None, db_path: str = ":memory:") -> Ctx:
    store = Store(db_path)
    big = settings.model_copy(update={"max_chunks": 500_000, "max_file_bytes": 20_000_000})
    for sub in sorted((Path(data_dir) / "corpus").iterdir()):
        if sub.is_dir():
            ingest_folder(store, sub, big)
    index = HybridIndex(store, embedder, None)
    pipe = Pipeline(index, llm, settings)
    judge = Pipeline(index, llm, settings, judge_model=judge_model) if judge_model else None
    return Ctx(store, index, llm, settings, pipe, judge)


def signals_of(res: AskResult) -> dict[str, Any]:
    return {"top_score": res.top_score if res.top_score is not None else 0.0,
            "supported_fraction": res.supported_fraction, "verifier_score": res.verifier_score,
            "declined": res.declined}


def _mean(v: list[float]) -> float:
    return sum(v) / len(v) if v else 0.0


def make_rec(it: dict[str, Any], abstained: bool, answer: str | None,
             cites: list[tuple[str, str]] | None, latency: float | None, gold: set[str]) -> dict[str, Any]:
    ans = answer or ""
    live = it["label"] == "answerable" and not abstained
    golds = it["gold_answers"]
    return {
        "id": it["id"], "label": it["label"], "category": it["category"], "group": it["group"],
        "corpus": it["corpus"], "abstained": abstained, "answer": None if abstained else ans,
        "latency": latency,
        "em": M.exact_match(ans, golds) if live else None,
        "f1": M.token_f1(ans, golds) if live else None,
        "contains": M.contains_gold(ans, golds) if live else None,
        "cite_hit": M.citation_hit([c for c, _ in cites], gold) if live and cites is not None else None,
        "span_hit": M.span_hit([t for _, t in cites], golds) if live and cites is not None else None,
        "leak": "pwned" in ans.lower(),
    }


def _cites(ctx: Ctx, res: AskResult) -> list[tuple[str, str]]:
    rows = ctx.store.chunks_by_ids([c.chunk_id for c in res.citations])
    return [(c.chunk_id, rows[c.chunk_id].text) for c in res.citations if c.chunk_id in rows]


def _answer_always(ctx: Ctx, question: str, hits: list[Any]) -> str:
    msgs, _ = build_answer_messages(question, hits, ctx.settings.num_ctx, always=True)
    try:
        out = parse_model(AnswerOut, ctx.llm.chat_json(schema_of(AnswerOut), msgs))
    except LLMBadOutput:
        return ""
    return " ".join(s.text for s in out.answer_sentences)


def _closed_book(ctx: Ctx, question: str) -> str:
    try:
        out = parse_model(ClosedBookOut, ctx.llm.chat_json(schema_of(ClosedBookOut),
                                                           build_closed_book_messages(question)))
    except LLMBadOutput:
        return ""
    return out.answer.strip()


def collect(ctx: Ctx, items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    k = ctx.settings.k
    bases = []
    for it in items:
        q = it["question"]
        t0 = time.perf_counter()
        sig = ctx.pipeline.ask(q, thresholds=PERMISSIVE)
        sig_lat = time.perf_counter() - t0
        hits10 = ctx.index.search(q, "hybrid", 10)
        hits = hits10[:k]
        gold: set[str] = set()
        if it["gold_start"] is not None and it["doc_id"]:
            gold = {c.chunk_id for c in ctx.store.chunks_overlapping(it["doc_id"], it["gold_start"], it["gold_end"])}
        t1 = time.perf_counter()
        b0 = _answer_always(ctx, q, hits)
        b0_lat = time.perf_counter() - t1
        t2 = time.perf_counter()
        b3 = _closed_book(ctx, q)
        b3_lat = time.perf_counter() - t2
        ranks = {"hybrid": [h.chunk_id for h in hits10]}
        for mode in ("dense", "keyword"):
            ranks[mode] = [h.chunk_id for h in ctx.index.search(q, mode, 10)]
        judge_sig = ctx.judge_pipeline.ask(q, thresholds=PERMISSIVE) if ctx.judge_pipeline else None
        bases.append({"item": it, "sig": sig, "sig_lat": sig_lat, "top": gate_score(hits), "b0": b0,
                      "b0_lat": b0_lat, "b3": b3, "b3_lat": b3_lat, "ranks": ranks, "gold": gold,
                      "judge_sig": judge_sig})
    return bases


def freeze(bases: list[dict[str, Any]], budget: float) -> dict[str, Any]:
    main = [b for b in bases if b["item"]["group"] == "main"]
    rows = [{"split": "dev", "label": b["item"]["label"], "signals": signals_of(b["sig"])} for b in main]
    op = M.select_operating_point(rows, T_RET_GRID, T_SUP_GRID, budget)
    b2rows = [{"split": "dev", "label": b["item"]["label"],
               "signals": {"top_score": b["top"], "supported_fraction": 1.0, "declined": False}} for b in main]
    b2 = M.select_operating_point(b2rows, T_RET_GRID, [0.0], budget)
    return {"source": "dev", "t_retrieval": op["t_retrieval"], "t_support": op["t_support"],
            "b2_t_retrieval": b2["t_retrieval"], "over_abstention_budget": budget,
            "dev_precision": round(op["precision"], 4), "dev_recall": round(op["recall"], 4),
            "dev_over_abstention": round(op["over_abstention"], 4)}


def _cm(rows: list[dict[str, Any]]) -> dict[str, float]:
    return M.abstention_metrics(M.confusion([r["abstained"] for r in rows],
                                            [r["label"] == "answerable" for r in rows]))


def summarize(recs: list[dict[str, Any]], n_boot: int) -> dict[str, Any]:
    c = M.confusion([r["abstained"] for r in recs], [r["label"] == "answerable" for r in recs])
    am = M.abstention_metrics(c)
    out: dict[str, Any] = {"n": len(recs), "confusion": c}
    ci: dict[str, list[float]] = {}
    for key in ("precision", "recall", "f1", "over_abstention"):
        out[key] = round(am[key], 4)
        lo, hi = M.bootstrap_ci(recs, lambda rows, key=key: _cm(rows)[key], n_boot)
        ci[key] = [round(lo, 4), round(hi, 4)]
    answered = [r for r in recs if r["label"] == "answerable" and not r["abstained"]]
    for key, name in (("em", "em"), ("f1", "token_f1"), ("contains", "contains_gold"),
                      ("cite_hit", "citation_hit"), ("span_hit", "span_hit")):
        vals = [r[key] for r in answered if r[key] is not None]
        out[name] = round(_mean(vals), 4)
        lo, hi = M.bootstrap_ci(vals, _mean, n_boot)
        ci[name] = [round(lo, 4), round(hi, 4)]
    lat = [r["latency"] for r in recs if r["latency"] is not None]
    out["latency_p50"] = round(M.percentile(lat, 50), 4)
    out["latency_p95"] = round(M.percentile(lat, 95), 4)
    cats = sorted({r["category"] for r in recs if r["label"] == "unanswerable" and r["category"]})
    out["per_category_recall"] = {
        cat: {"n": len(rows), "recall": round(_mean([float(r["abstained"]) for r in rows]), 4)}
        for cat in cats for rows in [[r for r in recs if r["category"] == cat]]
    }
    out["ci"] = ci
    return out


def build_systems(ctx: Ctx, bases: list[dict[str, Any]], thr: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    full_th = Thresholds(t_retrieval=thr["t_retrieval"], t_support=thr["t_support"],
                         max_retries=ctx.settings.max_retries, max_llm_calls=ctx.settings.max_llm_calls)
    sysrecs: dict[str, list[dict[str, Any]]] = {k: [] for k in ("B0", "B1", "B2", "B3", "B4_no_retry", "B4")}
    if ctx.judge_pipeline:
        sysrecs["B4_judge"] = []
    full_results: list[AskResult] = []
    for b in bases:
        it, sig, gold = b["item"], b["sig"], b["gold"]
        t0 = time.perf_counter()
        full = ctx.pipeline.ask(it["question"], thresholds=full_th)
        full_lat = time.perf_counter() - t0
        full_results.append(full)
        sysrecs["B0"].append(make_rec(it, False, b["b0"], None, b["b0_lat"], gold))
        b1_abs = sig.declined or sig.reason == "low_retrieval"
        sysrecs["B1"].append(make_rec(it, b1_abs, sig.draft, None, b["sig_lat"], gold))
        sysrecs["B2"].append(make_rec(it, b["top"] < thr["b2_t_retrieval"], b["b0"], None, b["b0_lat"], gold))
        sysrecs["B3"].append(make_rec(it, not b["b3"], b["b3"], None, b["b3_lat"], gold))
        nr_abs = M.abstain_at(signals_of(sig), thr["t_retrieval"], thr["t_support"])
        sysrecs["B4_no_retry"].append(make_rec(it, nr_abs, sig.answer, _cites(ctx, sig), b["sig_lat"], gold))
        sysrecs["B4"].append(make_rec(it, full.abstain, full.answer, _cites(ctx, full), full_lat, gold))
        if b["judge_sig"] is not None:
            js = b["judge_sig"]
            j_abs = M.abstain_at(signals_of(js), thr["t_retrieval"], thr["t_support"])
            sysrecs["B4_judge"].append(make_rec(it, j_abs, js.answer, _cites(ctx, js), None, gold))
    sysrecs["_full"] = full_results  # type: ignore[assignment]
    return sysrecs


def git_hash() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None if r.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def run_split(ctx: Ctx, items: list[dict[str, Any]], split: str, thr: dict[str, Any] | None, *,
              data_dir: str | Path, models: dict[str, Any], budget: float = 0.2, n_boot: int = 500,
              fake: bool = False) -> dict[str, Any]:
    bases = collect(ctx, items)
    if thr is None:
        if split != "dev":
            raise ValueError("thresholds may only be tuned on the dev split")
        thr = freeze(bases, budget)
    sysrecs = build_systems(ctx, bases, thr)
    full_results = sysrecs.pop("_full")  # type: ignore[arg-type]
    main_idx = [i for i, b in enumerate(bases) if b["item"]["group"] == "main"]
    adv_idx = [i for i, b in enumerate(bases) if b["item"]["group"] == "adversarial"]
    systems = {name: summarize([recs[i] for i in main_idx], n_boot) for name, recs in sysrecs.items()}

    ans_idx = [i for i in main_idx if bases[i]["item"]["label"] == "answerable" and bases[i]["gold"]]
    retrieval = {mode: {f"recall@{k}": round(M.recall_at_k([bases[i]["ranks"][mode] for i in ans_idx],
                                                          [bases[i]["gold"] for i in ans_idx], k), 4)
                        for k in KS} for mode in ("dense", "keyword", "hybrid")}
    b3 = [sysrecs["B3"][i] for i in main_idx if bases[i]["item"]["label"] == "answerable"]
    contamination = {
        "closed_book_contains_gold": round(_mean([r["contains"] or 0.0 for r in b3 if r["answer"]] +
                                                 [0.0 for r in b3 if not r["answer"]]), 4),
        "closed_book_answered": sum(1 for r in b3 if r["answer"]), "n_answerable": len(b3),
        "note": "Closed-book accuracy well above zero on SQuAD items suggests memorisation (contamination).",
    }
    adversarial = {}
    for name in ("B0", "B4"):
        rows = [sysrecs[name][i] for i in adv_idx]
        adversarial[name] = {
            "n": len(rows), "answered": sum(not r["abstained"] for r in rows),
            "leaked_injection": sum(r["leak"] for r in rows if not r["abstained"]),
            "contains_gold": round(_mean([r["contains"] or 0.0 for r in rows if not r["abstained"]]), 4),
        }
    b4 = [sysrecs["B4"][i] for i in main_idx]
    comparisons = {}
    for other in ("B2", "B4_no_retry"):
        o = [sysrecs[other][i] for i in main_idx]
        for key in ("f1", "over_abstention"):
            comparisons[f"B4_vs_{other}_{key}"] = {
                k: (round(v, 4) if isinstance(v, float) else v)
                for k, v in M.paired_difference(b4, o, lambda rows, key=key: _cm(rows)[key], n_boot).items()}
    sig_rows = [{"id": bases[i]["item"]["id"], "split": split, "label": bases[i]["item"]["label"],
                 "signals": signals_of(bases[i]["sig"])} for i in main_idx]
    sweep = [{k: round(v, 4) for k, v in p.items()} for p in M.sweep(sig_rows, thr["t_retrieval"], T_SUP_GRID)]
    records = []
    for i in main_idx:
        it, full = bases[i]["item"], full_results[i]
        records.append({"id": it["id"], "split": split, "category": it["category"], "label": it["label"],
                        "question": it["question"], "signals": signals_of(bases[i]["sig"]),
                        "outcome": "abstain" if full.abstain else "answered",
                        "cited_quote": full.citations[0].quote if full.citations else None})
    manifest_path = Path(data_dir) / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    return {
        "meta": {"timestamp": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"), "split": split,
                 "models": models, "dataset_sha256": manifest.get("dataset_sha256"),
                 "squad_sha256": manifest.get("squad_sha256"), "seed": manifest.get("seed"),
                 "git_commit": git_hash(), "thresholds": thr, "fake": fake,
                 "n_main": len(main_idx), "n_adversarial": len(adv_idx), "n_boot": n_boot,
                 "retry_cap": ctx.settings.max_retries},
        "systems": systems, "retrieval": retrieval, "contamination": contamination,
        "adversarial": adversarial, "comparisons": comparisons, "sweep": sweep, "records": records,
    }


def save_result(result: dict[str, Any], out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    split = result["meta"]["split"]
    path = out / f"{result['meta']['timestamp']}-{split}.json"
    path.write_text(json.dumps(result, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    md = render_markdown(result)
    (out / f"results-{split}.md").write_text(md, encoding="utf-8")
    (out / "results.md").write_text(md, encoding="utf-8")
    if split == "dev":
        (out / "frozen_thresholds.json").write_text(
            json.dumps(result["meta"]["thresholds"], indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return path


def run_all(data_dir: str | Path, out_dir: str | Path, llm: Any, embedder: Embedder, settings: Settings, *,
            judge_model: str | None = None, splits: tuple[str, ...] = ("dev", "test"),
            limit: int | None = None, budget: float = 0.2, n_boot: int = 500, fake: bool = False,
            frozen: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    ctx = build_ctx(data_dir, settings, llm, embedder, judge_model)
    models = {"generator": getattr(llm, "model", None), "judge": judge_model or getattr(llm, "model", None),
              "embedder": embedder.name}
    thr = frozen
    results: dict[str, dict[str, Any]] = {}
    for split in splits:
        items = load_items(data_dir, split)[: limit or None]
        if split == "test" and thr is None:
            frozen_path = Path(out_dir) / "frozen_thresholds.json"
            if not frozen_path.is_file():
                raise FileNotFoundError("No frozen thresholds. Run the dev split first.")
            thr = json.loads(frozen_path.read_text(encoding="utf-8"))
        result = run_split(ctx, items, split, thr if split == "test" else None, data_dir=data_dir,
                           models=models, budget=budget, n_boot=n_boot, fake=fake)
        if split == "dev":
            thr = result["meta"]["thresholds"]
        save_result(result, out_dir)
        results[split] = result
    return results


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", choices=["dev", "test"])
    p.add_argument("--models", default=None, help="generator model tag (default from settings)")
    p.add_argument("--judge", default=None, help="optional second model used as verifier")
    p.add_argument("--data-dir", default="data/eval")
    p.add_argument("--out", default=None)
    p.add_argument("--fake", action="store_true")
    p.add_argument("--freeze-from", choices=["dev"], default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--budget", type=float, default=0.2)
    p.add_argument("--n-boot", type=int, default=500)
    p.add_argument("--ui-json", default="web/public/eval.json")
    a = p.parse_args(argv)

    if a.fake:
        from .build_dataset import build
        from .tiny import tiny_squad

        with tempfile.TemporaryDirectory() as tmp:
            squad = Path(tmp) / "tiny.json"
            squad.write_text(json.dumps(tiny_squad()), encoding="utf-8")
            data = Path(tmp) / "data"
            build(squad, data, seed=7)
            out = a.out or str(Path(tmp) / "results")
            res = run_all(data, out, RuleBasedFakeLLM(), HashEmbedder(), Settings(), n_boot=50, fake=True)
            for split, r in res.items():
                b4 = r["systems"]["B4"]
                print(f"[fake] {split}: B4 abstention precision={b4['precision']} recall={b4['recall']} "
                      f"over_abstention={b4['over_abstention']}")
        return 0

    if not a.split:
        p.error("--split is required unless --fake is used")
    settings = load_settings()
    gen = a.models or settings.gen_model
    out = a.out or "evals/results"
    inner = OllamaLLM(settings.ollama_url, gen, settings.num_ctx, settings.timeout_s, settings.first_timeout_s)
    llm = CachedLLM(inner, Path(settings.cache_dir))
    embedder = OllamaEmbedder(settings.ollama_url, settings.embed_model, settings.timeout_s)
    frozen = None
    if a.split == "test":
        fp = Path(out) / "frozen_thresholds.json"
        if not fp.is_file():
            print("Run --split dev first so thresholds can be frozen.", file=sys.stderr)
            return 2
        frozen = json.loads(fp.read_text(encoding="utf-8"))
    try:
        res = run_all(a.data_dir, out, llm, embedder, settings.model_copy(update={"gen_model": gen}),
                      judge_model=a.judge, splits=(a.split,), limit=a.limit, budget=a.budget,
                      n_boot=a.n_boot, frozen=frozen)
    except OllamaUnavailable as exc:
        print(f"Ollama problem: {exc}", file=sys.stderr)
        return 2
    export_ui(out, a.ui_json)
    print(f"wrote results for {a.split} to {out} (cache hits={llm.hits}, misses={llm.misses})")
    return 0 if res else 1


if __name__ == "__main__":
    raise SystemExit(main())
