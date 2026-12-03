# Answerable RAG

A local RAG API that answers with citations and **abstains when the documents lack the answer**. Abstention is measured against labelled answerable and unanswerable questions, not just demoed.

Built with AI assistance.

## What it does

- Ingests `.md`, `.txt` and `.pdf` files into SQLite (with an FTS5 index) and a FAISS index.
- Retrieves with dense vectors (Ollama `nomic-embed-text`), BM25 keywords, or both fused with reciprocal rank fusion.
- Asks a local Ollama model for an answer made of sentences, each with a `chunk_id` and a verbatim quote.
- Validates every citation on the server: the chunk must be in the retrieved set and the quote must be a normalised substring of it. Invalid citations are dropped.
- A separate verifier call rates each sentence against its cited chunk. The result is `answered`, `partial` (unsupported sentences dropped and listed; at least 30% of sentences must be supported, otherwise it abstains with `unsupported`) or `abstain` with a reason code (`no_documents`, `low_retrieval`, `model_declined`, `no_valid_citation`, `unsupported`, `retry_exhausted`).
- On failure it rewrites the query (capped retries), re-retrieves with a union of results and tries again. Every step is recorded in a trace.
- A Next.js UI ("The Sieve") shows the pipeline and a Threshold Lane view where dragging the support threshold re-sorts labelled questions between an answered and an abstained lane.

Everything runs locally: Ollama, SQLite, FAISS, FastAPI. No paid API is needed. The API binds to `127.0.0.1`.

## Quickstart

Python 3.12 is required.

```bash
python -m venv .venv
pip install -r requirements.txt
pip install -e . --no-deps
make test
```

The tests are offline: they use a hashing embedder and scripted or rule-based fake LLMs, and never contact Ollama.

With Ollama running locally:

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text
make serve
```

Ingest and ask (the folder must be inside `data/docs`, the allowed root):

```bash
curl -X POST "http://127.0.0.1:8000/ingest?filename=notes.md" --data-binary @notes.md
curl -X POST http://127.0.0.1:8000/ask -H "Content-Type: application/json" -d '{"question": "What causes the tides?"}'
```

The web UI (Node 22):

```bash
make web
```

On Windows without `make`, use `.\tasks.ps1 test`, `.\tasks.ps1 serve` and so on. Copy `.env.example` to `.env` or `config.toml` to change settings (every key is documented there).

### FAISS wheel check

The build plan asks to run `pip download faiss-cpu==1.16.0 --only-binary=:all:` for the target Python before pinning. **That check has still not been run and no result is recorded**: the environment that produced this revision could only read and write files (no network or shell), so the pins stay unverified, including `faiss-cpu==1.16.0`. Run `pip download faiss-cpu==1.16.0 --only-binary=:all:` yourself (Python 3.12) and note the outcome here; if it fails, pin the nearest older `faiss-cpu` that resolves. An earlier install attempt showed that `numpy==2.5.5` does not exist (latest listed was 2.4.6), so the numpy pin was corrected to 2.4.6; the other pins are not verified against PyPI either. CI installs the pin on Linux with Python 3.12. If the wheel is missing for your platform, for example Windows, use WSL2, or pin the nearest older `faiss-cpu` that has a wheel for your Python and record the result here.

## Architecture

```
            +-----------+     +---------------------------+
 files ---> |  ingest   |---> | SQLite: docs, chunks,     |
            | chunking  |     | FTS5, vec_map, meta       |
            +-----------+     +------------+--------------+
                                           |
   question --> retrieve (dense FAISS | keyword FTS5 BM25 | RRF k=60)
                  |
                  v
          pre-gate: top dense score >= t_retrieval ?  --no--> abstain (low_retrieval)
                  |
                  v
          answer (Ollama, JSON schema) --> validate citations (server side)
                  |                                   |
                  v                                   v
          verify each sentence (judge model)    none valid -> retry or abstain
                  |
        supported_fraction >= t_support ? --> answered / partial
                  |no
          rewrite query, re-retrieve (union), retry up to the cap --> retry_exhausted
```

- `answerable_rag/`: `config`, `ingest`, `store`, `retrieve`, `llm`, `pipeline`, `verify`, `metrics`, `api`.
- `evals/`: dataset builder, runner, report, UI export, README number check.
- `web/`: Next.js 16.5.0 app; `tests/`: pytest suite; `tests/vectors/`: shared Python/TypeScript metric vectors.

### API

- `POST /ask` with `{question, mode?, thresholds?}` returns `{answer, citations[{doc, chunk_id, quote}], abstain, reason, supported_fraction, trace, passages, ...}`. Unknown fields give 422.
- `POST /ingest?filename=x.md` (raw body) or JSON `{"folder": "sub"}` inside the allowed root.
- `GET /health` reports index size, models and Ollama reachability (`?warm=true` loads the model).
- `GET /eval/latest` serves `web/public/eval.json`.
- Ollama down or model not pulled gives 503 with a JSON `detail`. Request bodies over the limit give 413.

## Beyond the original

The source article ([Building a RAG System That Says "I Don't Know"](https://dev.to/abuzar18/building-a-rag-system-that-says-i-dont-know-self-correcting-rag-with-llama-31-and-langgraph-h85)) builds a self-correcting RAG with Llama 3.1 and LangGraph: it grades retrieved documents, generates, checks groundedness of the whole answer, and refuses when that fails. This project is original code that goes further in these ways:

- **Abstention is measured.** Dev/test split by article, thresholds tuned on dev only and frozen for test, bootstrap 95% CIs, confusion matrices, per-category abstention recall, and four baselines (always answer, prompt-only "say IDK", retrieval-score threshold only, closed-book contamination probe). The self-check has to beat the cheap gate to claim anything.
- **Operating-point sweep instead of one hard-coded refusal**, explorable in the UI by dragging the slider.
- **Per-claim citations.** Citations are validated server side (chunk retrieved, quote verbatim) and each sentence is verified separately, giving a `partial` outcome and a `supported_fraction`.
- **Separate judge model.** The verifier can be a different model from the generator, with an ablation for it.
- **Hybrid retrieval** (FAISS plus FTS5 BM25 with RRF) is implemented and ablated by recall@k; the article lists it as roadmap.
- **Plain Python state machine** with an inspectable trace instead of a LangGraph dependency.
- **Harder test data.** Adversarial near-miss unanswerables over a pooled corpus with distractors, plus typed unanswerables and prompt-injection documents.

Related work: UAEval4RAG (evaluating RAG systems on unanswerable requests) inspired the typed unanswerable categories. This repository does not reproduce its benchmark or numbers.

## Evaluation

Method (the numbers are **not** in this README yet; they are added only after the first real run):

1. `python -m evals.build_dataset --seed 7` downloads SQuAD 2.0 dev, picks 40 articles, pools all their paragraphs into one corpus, samples 150 answerable and 150 adversarial unanswerable (`near_miss`) questions, and adds hand-written `out_of_corpus`, `false_presupposition` and `underspecified` questions, 40 questions over public-domain texts, a small adversarial-document group, and a flagged list of ambiguous items. Output goes to `data/eval/` with `DATASET.md` and checksums.
2. `python -m evals.run --split dev --models llama3.1:8b [--judge <other-model>]` collects per-question signals, sweeps thresholds, selects the operating point on dev only (maximum abstention recall subject to an over-abstention budget, default 0.2) and freezes it.
3. `python -m evals.run --split test --models llama3.1:8b --freeze-from dev` applies the frozen thresholds once.
4. Systems: B0 always answer, B1 prompt-only IDK, B2 retrieval-score threshold, B3 closed-book, B4 full system (plus B4 without retry and, with `--judge`, a different-model judge). Retrieval recall@k is reported for dense, keyword and hybrid.
5. Metrics (abstention is the positive class): precision, recall, F1, over-abstention rate, normalised EM and token F1 on answered answerables, citation hit rate (gold chunk cited, cited text contains the gold span), per-category abstention recall, p50/p95 latency. Ratios with a zero denominator are reported as 0. Differences whose paired bootstrap CI contains zero are labelled not significant.
6. LLM calls are cached on disk, so reruns are free and reproducible. Results go to `evals/results/<timestamp>-<split>.json` and `results.md` with model tags, dataset checksum and git commit. `web/public/eval.json` is regenerated for the UI.

Reproduce:

```bash
make fake-eval
make eval
```

`make fake-eval` runs the same harness offline with a rule-based fake LLM on a tiny bundled fixture (CI uses it). It validates the harness, not the models. `python -m evals.check_readme` verifies that any numbers placed between the `results:start` and `results:end` markers below come from the committed results JSON.

<!-- results:start -->
No real evaluation has been completed, so there are no measured numbers, no committed `evals/results/` files, and `web/public/eval.json` is empty (the UI shows its empty state). The one attempted run failed immediately with exit code 2 because `nomic-embed-text` was not pulled in that environment; no model was evaluated. The dataset has not been built either: `data/eval/`, `DATASET.md` and the flagged-items list do not exist until you run `python -m evals.build_dataset --seed 7` (it needs network access to download SQuAD 2.0). To produce results, run `ollama pull llama3.1:8b` and `ollama pull nomic-embed-text`, then `python -m evals.build_dataset --seed 7`, `make eval`, and commit `data/eval/` and `evals/results/`.
<!-- results:end -->

## Limitations

- An 8B generator and a small judge are weak self-checkers; when the judge is the same model, its errors correlate with the answerer's.
- The dataset is small (about 340 questions) and Wikipedia-heavy, so closed-book contamination is possible; the closed-book number is reported for that reason.
- Differences under about 8 points are likely noise at this sample size; trust the bootstrap CIs.
- Per-claim verification is only as good as the verifier, and the quote check proves the quote exists, not that it supports the claim.
- The `false_presupposition` questions over SQuAD are templates filled with article titles, and refusal categories beyond the four listed are untested.
- Scanned PDFs are unsupported (pages without a text layer are skipped with a warning).
- The Windows `faiss-cpu` wheel may not exist for every Python; see the FAISS wheel check above.
- The hash-embedder and rule-based fake used in tests and `--fake` say nothing about real model quality.
- No screenshots, demo GIF or Lighthouse score are included yet, and the `npm test` and `next build` results have not been recorded here. Below 700px the metrics rail is static (in page flow) so it cannot cover the verdict. The only accessibility check is the automated axe test in `web/tests/ask.test.tsx` (color-contrast rule disabled because jsdom has no layout); the UI has not been audited with Lighthouse.

## Licences and credits

- This project: MIT, see [LICENSE](LICENSE).
- SQuAD 2.0 (Rajpurkar, Jia and Liang, 2018) is licensed CC BY-SA 4.0; derived corpus files and question sets built from it keep that licence. <https://rajpurkar.github.io/SQuAD-explorer/>
- Public-domain texts: Gettysburg Address, US Constitution Preamble and First Amendment; the fable is an original retelling of a public-domain Aesop fable.
- Source article and UAEval4RAG are credited above as inspiration only.
