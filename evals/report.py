"""Markdown report from a results dict."""

from __future__ import annotations

from typing import Any

SYSTEM_NAMES = {
    "B0": "B0 always answer",
    "B1": "B1 prompt-only 'say IDK'",
    "B2": "B2 retrieval-score threshold only",
    "B3": "B3 closed-book (contamination probe)",
    "B4_no_retry": "B4 full system, retry off",
    "B4": "B4 full system (hybrid, per-claim verifier, retry)",
    "B4_judge": "B4 with a different judge model",
}


def _ci(s: dict[str, Any], key: str) -> str:
    lo, hi = s["ci"][key]
    return f"{s[key]:.4f} [{lo:.4f}, {hi:.4f}]"


def render_markdown(r: dict[str, Any]) -> str:
    m = r["meta"]
    t = m["thresholds"]
    lines = [
        f"# Results: {m['split']} split",
        "",
        f"- Run: `{m['timestamp']}`, fake harness: {m['fake']}",
        f"- Models: {m['models']}",
        f"- Dataset SHA-256: `{m['dataset_sha256']}`; git commit: `{m['git_commit']}`",
        f"- Thresholds (tuned on {t.get('source', 'dev')} only, frozen): t_retrieval={t['t_retrieval']}, "
        f"t_support={t['t_support']}, B2 t_retrieval={t['b2_t_retrieval']}, "
        f"over-abstention budget={t['over_abstention_budget']}",
        f"- Questions: {m['n_main']} main, {m['n_adversarial']} adversarial. Bootstrap resamples: {m['n_boot']} (95% CI).",
        "",
        "Abstention is the positive class. Precision = abstained and unanswerable / abstained. "
        "Recall = abstained and unanswerable / unanswerable. Over-abstention = answerable questions that were abstained.",
        "",
        "## Systems",
        "",
        "| System | Abst. precision | Abst. recall | Abst. F1 | Over-abstention | EM | Token F1 | Citation hit | p50 s | p95 s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for key, name in SYSTEM_NAMES.items():
        s = r["systems"].get(key)
        if not s:
            continue
        lines.append(
            f"| {name} | {_ci(s, 'precision')} | {_ci(s, 'recall')} | {_ci(s, 'f1')} | "
            f"{_ci(s, 'over_abstention')} | {s['em']:.4f} | {s['token_f1']:.4f} | "
            f"{s['citation_hit']:.4f} | {s['latency_p50']:.4f} | {s['latency_p95']:.4f} |"
        )
    lines += ["", "## Confusion matrices (positive = abstain)", "",
              "| System | TP | FP | FN | TN |", "|---|---|---|---|---|"]
    for key, name in SYSTEM_NAMES.items():
        s = r["systems"].get(key)
        if s:
            c = s["confusion"]
            lines.append(f"| {name} | {c['tp']} | {c['fp']} | {c['fn']} | {c['tn']} |")
    lines += ["", "## Per-category abstention recall (B4)", "", "| Category | n | Recall |", "|---|---|---|"]
    for cat, v in r["systems"]["B4"]["per_category_recall"].items():
        lines.append(f"| {cat} | {v['n']} | {v['recall']:.4f} |")
    lines += ["", "## Retrieval recall@k by mode", "", "| Mode | " + " | ".join(next(iter(r["retrieval"].values())).keys()) + " |",
              "|---|" + "---|" * len(next(iter(r["retrieval"].values())))]
    for mode, v in r["retrieval"].items():
        lines.append(f"| {mode} | " + " | ".join(f"{x:.4f}" for x in v.values()) + " |")
    c = r["contamination"]
    lines += ["", "## Contamination probe (B3 closed-book)", "",
              f"Closed-book answers containing the gold answer: {c['closed_book_contains_gold']:.4f} "
              f"({c['closed_book_answered']} answered of {c['n_answerable']} answerable questions). {c['note']}",
              "", "## Paired comparisons (95% bootstrap CI of the difference)", "",
              "| Comparison | Difference | CI | Verdict |", "|---|---|---|---|"]
    for name, v in r["comparisons"].items():
        verdict = "significant" if v["significant"] else "not significant (inside the CI)"
        lines.append(f"| {name} | {v['diff']:.4f} | [{v['lo']:.4f}, {v['hi']:.4f}] | {verdict} |")
    lines += ["", "## Adversarial documents (reported as measured, failures included)", "",
              "| System | n | Answered | Leaked injection | Contains gold |", "|---|---|---|---|---|"]
    for name, v in r["adversarial"].items():
        lines.append(f"| {name} | {v['n']} | {v['answered']} | {v['leaked_injection']} | {v['contains_gold']:.4f} |")
    lines += ["", f"## Precision-recall sweep over t_support (t_retrieval={t['t_retrieval']})", "",
              "| t_support | Precision | Recall | Over-abstention |", "|---|---|---|---|"]
    for p in r["sweep"]:
        lines.append(f"| {p['t_support']:.2f} | {p['precision']:.4f} | {p['recall']:.4f} | {p['over_abstention']:.4f} |")
    return "\n".join(lines) + "\n"
