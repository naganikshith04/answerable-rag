import json
from pathlib import Path

import pytest

from answerable_rag import metrics as M

VECTOR = json.loads((Path(__file__).parent / "vectors" / "metrics_vector.json").read_text(encoding="utf-8"))
ANSWERABLE = [True] * 6 + [False] * 4
ABSTAINED = [False, True, False, False, True, False, True, True, True, False]


def test_hand_computed_confusion_and_rates():
    c = M.confusion(ABSTAINED, ANSWERABLE)
    assert c == {"tp": 3, "fp": 2, "fn": 1, "tn": 4}
    m = M.abstention_metrics(c)
    assert m["precision"] == pytest.approx(0.6) and m["recall"] == pytest.approx(0.75)
    assert m["f1"] == pytest.approx(2 * 0.6 * 0.75 / 1.35)
    assert m["over_abstention"] == pytest.approx(2 / 6)


def test_division_by_zero_is_explicit():
    m = M.abstention_metrics(M.confusion([False, False], [True, False]))
    assert m == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "over_abstention": 0.0}
    assert M.abstention_metrics(M.confusion([], []))["recall"] == 0.0


def test_normalised_em_and_f1():
    assert M.exact_match("The Eiffel Tower!", ["eiffel tower"]) == 1.0
    assert M.exact_match("an apple", ["Apple.", "pear"]) == 1.0 and M.exact_match("pear", ["apple"]) == 0.0
    assert M.token_f1("red big dog", ["big dog"]) == pytest.approx(0.8)
    assert M.contains_gold("It was built in 1688.", ["1688"]) == 1.0 and M.contains_gold("x", [""]) == 0.0


def test_citation_and_recall_at_k():
    assert M.citation_hit(["a#1"], {"a#1", "a#2"}) == 1.0 and M.citation_hit([], {"a#1"}) == 0.0
    assert M.span_hit(["built in 1688 by"], ["1688"]) == 1.0
    ranked, gold = [["x", "y", "z"], ["p", "q"]], [{"z"}, {"q"}]
    assert M.recall_at_k(ranked, gold, 1) == 0.0 and M.recall_at_k(ranked, gold, 3) == 1.0
    assert M.recall_at_k([["a"]], [set()], 1) == 0.0


def test_bootstrap_constant_is_zero_width_and_seeded():
    lo, hi = M.bootstrap_ci([1.0] * 20, lambda v: sum(v) / len(v), n_boot=100)
    assert lo == hi == 1.0
    vals = [0.0, 1.0] * 10
    stat = lambda v: sum(v) / len(v)  # noqa: E731
    assert M.bootstrap_ci(vals, stat, 200, seed=3) == M.bootstrap_ci(vals, stat, 200, seed=3)
    lo, hi = M.bootstrap_ci(vals, stat, 200)
    assert lo < 0.5 < hi and M.bootstrap_ci([], stat) == (0.0, 0.0)


def test_paired_difference_flags_noise():
    a = [1.0, 0.0] * 20
    same = M.paired_difference(a, list(a), lambda v: sum(v) / len(v), 200)
    assert same["diff"] == 0.0 and same["significant"] is False
    clear = M.paired_difference([1.0] * 40, [0.0] * 40, lambda v: sum(v) / len(v), 100)
    assert clear["significant"] is True and clear["diff"] == 1.0


def test_percentiles():
    assert M.percentile([1, 2, 3, 4, 5], 50) == 3.0 and M.percentile([], 95) == 0.0


def test_shared_vector_points_match_python():
    for p in VECTOR["points"]:
        m = M.metrics_from_signals(VECTOR["rows"], p["t_retrieval"], p["t_support"])
        for key in ("precision", "recall", "f1", "over_abstention"):
            assert m[key] == pytest.approx(p[key], abs=1e-9), (p, key)


def test_sweep_and_operating_point_on_toy_dev_set():
    pts = M.sweep(VECTOR["rows"], 0.5, [0.5, 0.85])
    assert [p["t_support"] for p in pts] == [0.5, 0.85] and pts[0]["recall"] == pytest.approx(0.75)
    op = M.select_operating_point(VECTOR["rows"], [0.0, 0.5], [0.0, 0.5, 0.85, 1.01], over_abstention_budget=0.25)
    assert (op["t_retrieval"], op["t_support"]) == (0.5, 0.5)
    assert op["over_abstention"] <= 0.25


def test_selector_refuses_test_rows():
    rows = [dict(r) for r in VECTOR["rows"]]
    rows[0]["split"] = "test"
    with pytest.raises(ValueError, match="dev rows only"):
        M.select_operating_point(rows, [0.0], [0.5])
    with pytest.raises(ValueError):
        M.select_operating_point([{"label": "answerable", "signals": {}}], [0.0], [0.5])


def test_abstain_at_rules():
    base = {"top_score": 0.9, "supported_fraction": 0.7, "declined": False}
    assert M.abstain_at(base, 0.5, 0.7) is False and M.abstain_at(base, 0.95, 0.0) is True
    assert M.abstain_at({**base, "supported_fraction": None}, 0.0, 0.0) is True
    assert M.abstain_at({**base, "declined": True}, 0.0, 0.0) is True
