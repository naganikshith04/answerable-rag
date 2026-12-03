import json
from collections import Counter

import pytest

from evals import handwritten as H
from evals.build_dataset import build
from evals.tiny import tiny_squad


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("ds")
    squad = tmp / "tiny.json"
    squad.write_text(json.dumps(tiny_squad()), encoding="utf-8")
    manifest = build(squad, tmp / "out", seed=7)
    items = {s: [json.loads(x) for x in (tmp / "out" / f"{s}.jsonl").read_text(encoding="utf-8").splitlines()]
             for s in ("dev", "test")}
    return tmp, manifest, items


def test_no_article_overlap(built):
    _, _, items = built
    dev = {i["article"] for i in items["dev"] if i["article"]}
    test = {i["article"] for i in items["test"] if i["article"]}
    assert dev and test and not (dev & test)
    assert all(i["split"] == "dev" for i in items["dev"])


def test_gold_spans_are_in_their_documents(built):
    tmp, _, items = built
    checked = 0
    for i in items["dev"] + items["test"]:
        if i["label"] != "answerable":
            continue
        sub = {"squad": "squad", "public_domain": "public_domain", "adversarial": "adversarial"}[i["corpus"]]
        text = (tmp / "out" / "corpus" / sub / f"{i['doc_id']}.md").read_text(encoding="utf-8")
        assert text[i["gold_start"] : i["gold_end"]] in i["gold_answers"]
        checked += 1
    assert checked >= 12 + len(H.PD_ANSWERABLE)


def test_unanswerables_have_categories(built):
    _, manifest, items = built
    allitems = items["dev"] + items["test"]
    cats = Counter(i["category"] for i in allitems if i["label"] == "unanswerable")
    assert None not in cats
    assert set(cats) == {"near_miss", "out_of_corpus", "false_presupposition", "underspecified"}
    assert cats["out_of_corpus"] >= 10 and cats["false_presupposition"] >= 10
    assert sum(1 for i in allitems if i["group"] == "adversarial") == len(H.ADVERSARIAL_QUESTIONS)
    assert manifest["counts"]["total"] == len(allitems)


def test_counts_match_dataset_md(built):
    tmp, manifest, _ = built
    md = (tmp / "out" / "DATASET.md").read_text(encoding="utf-8")
    c = manifest["counts"]
    assert f"Questions: {c['total']}" in md and manifest["dataset_sha256"] in md
    for cat, n in c["by_category"].items():
        assert f"| {cat} | {n} |" in md


def test_same_seed_is_byte_identical(built, tmp_path):
    tmp, _, _ = built
    build(tmp / "tiny.json", tmp_path / "again", seed=7)
    for name in ("dev.jsonl", "test.jsonl", "DATASET.md", "manifest.json", "flagged.json"):
        assert (tmp / "out" / name).read_bytes() == (tmp_path / "again" / name).read_bytes()


def test_handwritten_answers_exist_in_texts():
    for doc, _, ans in H.PD_ANSWERABLE:
        assert ans in H.PUBLIC_DOMAIN_DOCS[doc]
    for doc, _, ans in H.ADVERSARIAL_QUESTIONS:
        assert ans in H.ADVERSARIAL_DOCS[doc]
    assert len(H.PD_ANSWERABLE) == 20 and len(H.PD_UNANSWERABLE) == 20
