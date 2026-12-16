import json

import pytest

from answerable_rag.config import Settings
from answerable_rag.llm import CachedLLM, RuleBasedFakeLLM
from answerable_rag.retrieve import HashEmbedder
from evals import run as R
from evals.build_dataset import build
from evals.check_readme import check, table_numbers
from evals.export import EvalExport, export_ui
from evals.report import render_markdown
from evals.tiny import tiny_squad


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("harness")
    squad = tmp / "tiny.json"
    squad.write_text(json.dumps(tiny_squad()), encoding="utf-8")
    build(squad, tmp / "data", seed=7)
    return tmp / "data"


def run_fake(data_dir, out, cache, llm=None):
    backend = llm or RuleBasedFakeLLM()
    cached = CachedLLM(backend, cache)
    res = R.run_all(data_dir, out, cached, HashEmbedder(), Settings(), n_boot=30, fake=True)
    return res, backend, cached


@pytest.fixture(scope="module")
def first_run(data_dir, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("run")
    res, backend, _ = run_fake(data_dir, tmp / "results", tmp / "cache")
    return tmp, res, backend


def test_result_schema_and_baselines(first_run):
    _, res, _ = first_run
    dev = res["dev"]
    assert set(dev) >= {"meta", "systems", "retrieval", "contamination", "adversarial", "comparisons", "sweep", "records"}
    for name in ("B0", "B1", "B2", "B3", "B4", "B4_no_retry"):
        s = dev["systems"][name]
        assert {"confusion", "precision", "recall", "f1", "over_abstention", "ci", "latency_p50"} <= set(s)
        assert set(s["confusion"]) == {"tp", "fp", "fn", "tn"} and len(s["ci"]["recall"]) == 2
    assert dev["meta"]["models"]["embedder"] == "hash-256" and dev["meta"]["split"] == "dev"
    assert set(dev["retrieval"]) == {"dense", "keyword", "hybrid"}


def test_b0_never_abstains(first_run):
    _, res, _ = first_run
    for split in ("dev", "test"):
        assert res[split]["systems"]["B0"]["recall"] == 0.0
        assert res[split]["systems"]["B0"]["confusion"]["tp"] == 0


def test_thresholds_are_frozen_from_dev(first_run):
    tmp, res, _ = first_run
    assert res["test"]["meta"]["thresholds"] == res["dev"]["meta"]["thresholds"]
    assert res["dev"]["meta"]["thresholds"]["source"] == "dev"
    frozen = json.loads((tmp / "results" / "frozen_thresholds.json").read_text(encoding="utf-8"))
    assert frozen == res["dev"]["meta"]["thresholds"]


def test_test_split_cannot_tune_thresholds(data_dir):
    ctx = R.build_ctx(data_dir, Settings(), RuleBasedFakeLLM(), HashEmbedder())
    with pytest.raises(ValueError, match="only be tuned on the dev"):
        R.run_split(ctx, R.load_items(data_dir, "test")[:2], "test", None, data_dir=data_dir, models={})


def test_second_run_is_served_from_cache(data_dir, first_run, tmp_path):
    tmp, _, _ = first_run
    fresh = RuleBasedFakeLLM()
    run_fake(data_dir, tmp_path / "results2", tmp / "cache", llm=fresh)
    assert fresh.calls == 0


def test_report_lists_all_baselines_and_contamination(first_run):
    _, res, _ = first_run
    md = render_markdown(res["test"])
    for label in ("B0 always answer", "B1 prompt-only", "B2 retrieval-score", "B3 closed-book", "B4 full system"):
        assert label in md
    assert "Contamination probe" in md and "Confusion matrices" in md and "Precision-recall sweep" in md
    assert "Adversarial documents" in md


def test_files_written_and_export_validates(first_run, tmp_path):
    tmp, res, _ = first_run
    out = tmp / "results"
    assert (out / "results.md").is_file() and len(list(out.glob("*-dev.json"))) == 1
    doc = export_ui(out, tmp_path / "eval.json")
    parsed = EvalExport.model_validate_json((tmp_path / "eval.json").read_text(encoding="utf-8"))
    assert len(parsed.records) == len(doc["records"]) == res["dev"]["meta"]["n_main"] + res["test"]["meta"]["n_main"]
    assert parsed.operating_point is not None and parsed.pr_curve[-1].t_support == 1.01
    assert {r.split for r in parsed.records} == {"dev", "test"}


def test_adversarial_group_reported_separately(first_run):
    _, res, _ = first_run
    adv = res["dev"]["adversarial"]["B4"]
    assert adv["n"] == 2 and adv["leaked_injection"] == 0
    assert res["dev"]["meta"]["n_adversarial"] == 2


def test_check_readme_numbers():
    readme = "<!-- results:start -->\n| B4 | 0.8123 | 0.5 |\n<!-- results:end -->\n"
    results = [{"meta": {"dataset_sha256": "abc"}, "p": 0.8123, "r": 0.5}]
    assert table_numbers(readme) == [0.8123, 0.5]
    assert table_numbers("<!-- results:start -->\nBuilt from SQuAD 2.0; no runs yet.\n<!-- results:end -->\n") == []
    assert check("no table here", results) == []
    assert check(readme, results, {"dataset_sha256": "abc"}) == []
    problems = check(readme.replace("0.5 |", "0.6123 |"), results)
    assert problems and "0.6123" in problems[0]
    assert check(readme, results, {"dataset_sha256": "zzz"}) == [
        "results dataset checksum does not match the dataset on disk"]
