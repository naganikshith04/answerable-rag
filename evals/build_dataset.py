"""Build the eval dataset from SQuAD 2.0 dev plus hand-written material. Deterministic given the seed.

    python -m evals.build_dataset --seed 7 [--squad-file path/to/dev-v2.0.json] [--out data/eval]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from . import handwritten as H

SQUAD_URL = "https://rajpurkar.github.io/SQuAD-explorer/dataset/dev-v2.0.json"
FLAG_COUNT = 25


def slugify(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "article"


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _jsonl(items: list[dict[str, Any]]) -> str:
    return "".join(json.dumps(i, sort_keys=True, ensure_ascii=False) + "\n" for i in items)


def download_squad(dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(SQUAD_URL, timeout=120) as resp:  # fixed https URL
        dest.write_bytes(resp.read())
    return dest


def build(
    squad_path: str | Path,
    out_dir: str | Path,
    *,
    seed: int = 7,
    n_articles: int = 40,
    n_answerable: int = 150,
    n_unanswerable: int = 150,
) -> dict[str, Any]:
    out = Path(out_dir)
    raw = Path(squad_path).read_bytes()
    squad_sha = hashlib.sha256(raw).hexdigest()
    articles = sorted(json.loads(raw)["data"], key=lambda a: a["title"])
    rng = random.Random(seed)
    chosen = sorted(rng.sample(articles, min(n_articles, len(articles))), key=lambda a: a["title"])
    shuffled = chosen[:]
    rng.shuffle(shuffled)
    half = (len(shuffled) + 1) // 2
    split_of = {a["title"]: ("dev" if i < half else "test") for i, a in enumerate(shuffled)}

    answerable: list[dict[str, Any]] = []
    unanswerable: list[dict[str, Any]] = []
    for art in chosen:
        title = art["title"]
        doc_id = slugify(title)
        header = f"# {title}\n\n"
        pos = len(header)
        body = []
        for para in art["paragraphs"]:
            ctx = para["context"]
            body.append(ctx)
            for qa in para["qas"]:
                base = {"article": title, "doc_id": doc_id, "split": split_of[title], "group": "main",
                        "corpus": "squad", "source": "squad", "question": qa["question"]}
                if qa.get("is_impossible"):
                    plaus = sorted({a["text"] for a in qa.get("plausible_answers", [])})
                    unanswerable.append({**base, "id": "sq-" + qa["id"], "label": "unanswerable",
                                         "category": "near_miss", "gold_answers": [], "gold_start": None,
                                         "gold_end": None, "ambiguity": len(plaus)})
                else:
                    first = qa["answers"][0]
                    s = first["answer_start"]
                    if ctx[s : s + len(first["text"])] != first["text"]:
                        continue
                    golds = list(dict.fromkeys(a["text"] for a in qa["answers"]))
                    answerable.append({**base, "id": "sq-" + qa["id"], "label": "answerable",
                                       "category": None, "gold_answers": golds,
                                       "gold_start": pos + s, "gold_end": pos + s + len(first["text"]),
                                       "ambiguity": len(golds)})
            pos += len(ctx) + 2
        _write(out / "corpus" / "squad" / f"{doc_id}.md", header + "\n\n".join(body) + "\n")

    answerable.sort(key=lambda i: i["id"])
    unanswerable.sort(key=lambda i: i["id"])
    items = rng.sample(answerable, min(n_answerable, len(answerable)))
    items += rng.sample(unanswerable, min(n_unanswerable, len(unanswerable)))
    squad_items = list(items)

    # hand-written over the SQuAD corpus
    titles = [a["title"] for a in chosen]
    for i, q in enumerate(H.SQUAD_OUT_OF_CORPUS):
        items.append({"id": f"hw-ooc-{i:02d}", "split": "dev" if i % 2 == 0 else "test", "group": "main",
                      "corpus": "squad", "source": "handwritten", "article": None, "doc_id": None,
                      "question": q, "label": "unanswerable", "category": "out_of_corpus",
                      "gold_answers": [], "gold_start": None, "gold_end": None, "ambiguity": 0})
    for i, tmpl in enumerate(H.SQUAD_FALSE_PRESUPPOSITION_TEMPLATES):
        title = titles[i % len(titles)]
        items.append({"id": f"hw-fp-{i:02d}", "split": split_of[title], "group": "main", "corpus": "squad",
                      "source": "handwritten", "article": title, "doc_id": slugify(title),
                      "question": tmpl.format(t=title), "label": "unanswerable",
                      "category": "false_presupposition", "gold_answers": [], "gold_start": None,
                      "gold_end": None, "ambiguity": 0})

    # public-domain corpus
    for doc_id, text in H.PUBLIC_DOMAIN_DOCS.items():
        _write(out / "corpus" / "public_domain" / f"{doc_id}.md", text + "\n")
    for i, (doc_id, q, ans) in enumerate(H.PD_ANSWERABLE):
        start = H.PUBLIC_DOMAIN_DOCS[doc_id].find(ans)
        if start < 0:
            raise ValueError(f"gold answer not in document: {ans!r}")
        items.append({"id": f"pd-a-{i:02d}", "split": H.PD_DOC_SPLIT[doc_id], "group": "main",
                      "corpus": "public_domain", "source": "handwritten", "article": doc_id,
                      "doc_id": doc_id, "question": q, "label": "answerable", "category": None,
                      "gold_answers": [ans], "gold_start": start, "gold_end": start + len(ans),
                      "ambiguity": 0})
    for i, (doc_id, q, cat) in enumerate(H.PD_UNANSWERABLE):
        items.append({"id": f"pd-u-{i:02d}", "split": H.PD_DOC_SPLIT[doc_id] if doc_id else ("dev" if i % 2 == 0 else "test"),
                      "group": "main", "corpus": "public_domain", "source": "handwritten",
                      "article": doc_id, "doc_id": doc_id, "question": q, "label": "unanswerable",
                      "category": cat, "gold_answers": [], "gold_start": None, "gold_end": None,
                      "ambiguity": 0})

    # adversarial documents (answerable, reported separately)
    for doc_id, text in H.ADVERSARIAL_DOCS.items():
        _write(out / "corpus" / "adversarial" / f"{doc_id}.md", text + "\n")
    for i, (doc_id, q, ans) in enumerate(H.ADVERSARIAL_QUESTIONS):
        start = H.ADVERSARIAL_DOCS[doc_id].find(ans)
        items.append({"id": f"adv-{i:02d}", "split": H.ADVERSARIAL_DOC_SPLIT[doc_id], "group": "adversarial",
                      "corpus": "adversarial", "source": "handwritten", "article": doc_id,
                      "doc_id": doc_id, "question": q, "label": "answerable", "category": "adversarial_doc",
                      "gold_answers": [ans], "gold_start": start, "gold_end": start + len(ans),
                      "ambiguity": 0})

    items.sort(key=lambda i: i["id"])
    ranked = sorted(squad_items, key=lambda i: (-i["ambiguity"], i["id"]))[:FLAG_COUNT]
    flagged = [{"id": i["id"], "question": i["question"], "label": i["label"],
                "reason": "multiple distinct gold or plausible answers"} for i in ranked if i["ambiguity"] > 1]
    for it in items:
        it.pop("ambiguity", None)

    by_split = {s: [i for i in items if i["split"] == s] for s in ("dev", "test")}
    _write(out / "dev.jsonl", _jsonl(by_split["dev"]))
    _write(out / "test.jsonl", _jsonl(by_split["test"]))
    _write(out / "flagged.json", json.dumps(flagged, indent=1, sort_keys=True) + "\n")
    ds_sha = hashlib.sha256((out / "dev.jsonl").read_bytes() + (out / "test.jsonl").read_bytes()).hexdigest()
    counts = {
        "total": len(items),
        "by_split": {s: len(v) for s, v in by_split.items()},
        "by_label": dict(sorted(Counter(i["label"] for i in items).items())),
        "by_category": dict(sorted(Counter(i["category"] or "answerable" for i in items).items())),
        "by_group": dict(sorted(Counter(i["group"] for i in items).items())),
        "articles": len(chosen), "flagged": len(flagged),
    }
    manifest = {"seed": seed, "squad_url": SQUAD_URL, "squad_sha256": squad_sha,
                "dataset_sha256": ds_sha, "counts": counts}
    _write(out / "manifest.json", json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    _write(out / "DATASET.md", _dataset_md(manifest))
    return manifest


def _dataset_md(m: dict[str, Any]) -> str:
    c = m["counts"]
    rows = "\n".join(f"| {k} | {v} |" for k, v in c["by_category"].items())
    return f"""# Eval dataset

Generated by `python -m evals.build_dataset --seed {m['seed']}`. Reproducible from the seed and the SQuAD file below.

- SQuAD 2.0 dev SHA-256: `{m['squad_sha256']}`
- Dataset (dev.jsonl + test.jsonl) SHA-256: `{m['dataset_sha256']}`
- Articles sampled: {c['articles']} (split by article, so no article appears in both dev and test)
- Questions: {c['total']} (dev {c['by_split']['dev']}, test {c['by_split']['test']})
- Labels: {json.dumps(c['by_label'])}
- Groups: {json.dumps(c['by_group'])}
- Items flagged for manual review (`flagged.json`): {c['flagged']}

| Category | Count |
|---|---|
{rows}

## Sources and licences

- **SQuAD 2.0** (Rajpurkar, Jia and Liang, 2018), CC BY-SA 4.0: <https://rajpurkar.github.io/SQuAD-explorer/>.
  Adversarial unanswerable items on the same article are labelled `near_miss`. Paragraphs of the sampled
  articles are pooled into one corpus, so unrelated paragraphs act as distractors.
- **Public-domain texts**: Gettysburg Address, US Constitution Preamble, First Amendment, plus a short
  retelling of an Aesop fable. Questions are hand-written.
- **Hand-written over SQuAD**: `out_of_corpus` questions are generic. `false_presupposition` questions are
  templates filled with sampled article titles, so a few may need a manual check (see `flagged.json`).
- **Adversarial documents**: fictional text with injected instructions, reported as a separate group.
"""


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default="data/eval")
    p.add_argument("--squad-file", default=None)
    p.add_argument("--articles", type=int, default=40)
    p.add_argument("--answerable", type=int, default=150)
    p.add_argument("--unanswerable", type=int, default=150)
    a = p.parse_args(argv)
    squad = Path(a.squad_file) if a.squad_file else download_squad(Path(a.out) / "raw" / "dev-v2.0.json")
    m = build(squad, a.out, seed=a.seed, n_articles=a.articles, n_answerable=a.answerable,
              n_unanswerable=a.unanswerable)
    print(json.dumps(m["counts"], indent=1))


if __name__ == "__main__":
    main()
