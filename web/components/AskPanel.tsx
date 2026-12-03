"use client";

import { useState } from "react";
import { ApiError, ask } from "../lib/api";
import type { AskResponse, Passage } from "../lib/types";
import { Dropzone } from "./Dropzone";
import { CheckIcon, CrossIcon, RetryIcon, SieveIcon } from "./Icons";
import { LoadingSieve } from "./LoadingSieve";
import { StatusBadge } from "./StatusBadge";

const EXAMPLES = ["What causes the tides?", "Who invented lithography?", "What is the boiling point of tungsten?"];

const REASONS: Record<string, string> = {
  no_documents: "No documents indexed.",
  low_retrieval: "Not in these documents.",
  model_declined: "Not in these documents.",
  no_valid_citation: "The model's citations did not check out against the passages.",
  unsupported: "The self-check found the answer unsupported.",
  retry_exhausted: "Checked twice, still unsupported.",
};

type Phase =
  | { kind: "idle" }
  | { kind: "loading" }
  | { kind: "done"; result: AskResponse }
  | { kind: "error"; message: string; ollama: boolean };

function Highlighted({ passage, quote }: { passage: Passage; quote: string | null }) {
  if (!quote) return <>{passage.text}</>;
  const i = passage.text.toLowerCase().indexOf(quote.toLowerCase());
  if (i < 0) return <>{passage.text}</>;
  return (
    <>
      {passage.text.slice(0, i)}
      <mark>{passage.text.slice(i, i + quote.length)}</mark>
      {passage.text.slice(i + quote.length)}
    </>
  );
}

export function AskPanel() {
  const [question, setQuestion] = useState("");
  const [last, setLast] = useState("");
  const [phase, setPhase] = useState<Phase>({ kind: "idle" });
  const [active, setActive] = useState<{ chunk: string; quote: string } | null>(null);

  async function run(q: string) {
    const text = q.trim();
    if (!text) return;
    setLast(text);
    setActive(null);
    setPhase({ kind: "loading" });
    try {
      setPhase({ kind: "done", result: await ask(text) });
    } catch (e) {
      const ollama = e instanceof ApiError && e.kind === "ollama";
      setPhase({
        kind: "error",
        ollama,
        message: e instanceof Error && e.message ? e.message : "The API could not be reached at all.",
      });
    }
  }

  const result = phase.kind === "done" ? phase.result : null;
  const retried = !!result && (result.retries > 0 || result.trace.some((t) => t.step === "rewrite"));

  let numeral: { value: string; label: string } | null = null;
  if (result && result.reason !== "no_documents") {
    if (result.supported_fraction !== null) {
      numeral = { value: result.supported_fraction.toFixed(2), label: "supported fraction" };
    } else if (result.passages.length > 0 && typeof result.passages[0].dense === "number") {
      numeral = { value: result.passages[0].dense.toFixed(2), label: "top retrieval score" };
    }
  }

  return (
    <div className="columns">
      <section className="question-col raised" aria-labelledby="h-q">
        <h2 id="h-q">Question</h2>
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void run(question);
          }}
        >
          <label htmlFor="q" className="visually-hidden">
            Your question
          </label>
          <textarea id="q" rows={4} value={question} maxLength={2000} placeholder="Ask about your documents"
            onChange={(e) => setQuestion(e.target.value)} />
          <button type="submit" className="btn btn-primary" disabled={phase.kind === "loading" || !question.trim()}>
            <SieveIcon /> Ask the documents
          </button>
        </form>
        <ul className="chips" aria-label="Example questions">
          {EXAMPLES.map((ex) => (
            <li key={ex}>
              <button type="button" className="chip" onClick={() => { setQuestion(ex); void run(ex); }}>
                {ex}
              </button>
            </li>
          ))}
        </ul>
      </section>

      <section className={`verdict-stage raised ${result ? (result.abstain ? "glow-violet-stage" : "glow-mint-stage") : ""}`} aria-labelledby="h-v" aria-live="polite">
        <h2 id="h-v" className="stage-title">Verdict</h2>
        {numeral && (
          <p className={`numeral num ${result?.abstain ? "numeral-amber" : "numeral-mint"}`} data-testid="numeral">
            {numeral.value}
            <span className="numeral-label">{numeral.label}</span>
          </p>
        )}
        {phase.kind === "idle" && (
          <div className="poles">
            <p className="muted">Ask a question to see whether the documents can answer it.</p>
            <div className="pole-row">
              <span className="pole pole-mint">Answer, with citations</span>
              <span className="pole-or" aria-hidden="true">or</span>
              <span className="pole pole-amber">Abstain, when the documents lack it</span>
            </div>
          </div>
        )}
        {phase.kind === "loading" && <LoadingSieve />}
        {phase.kind === "error" && (
          <div role="alert" className="error-rail">
            <StatusBadge kind={phase.ollama ? "unreachable" : "abstain"} />
            <p className="error-title">{phase.ollama ? "Ollama unreachable" : "Request failed"}</p>
            <p>{phase.message}</p>
            {phase.ollama && <p className="muted">Likely causes: the Ollama server is not running, or the model is not pulled.</p>}
            <button type="button" className="btn" onClick={() => void run(last)}>
              <RetryIcon /> Retry
            </button>
          </div>
        )}
        {result && result.reason === "no_documents" && <Dropzone onUploaded={() => void run(last)} />}
        {result && result.reason !== "no_documents" && (
          <>
            <StatusBadge kind={result.abstain ? "abstain" : result.outcome === "partial" ? "partial" : "grounded"} />
            {result.abstain ? (
              <p className="verdict-text">{REASONS[result.reason ?? ""] ?? "Not in these documents."}</p>
            ) : (
              <>
                <p className="verdict-text">{result.answer}</p>
                <h3>Citations</h3>
                <ul className="cites">
                  {result.citations.map((c, i) => (
                    <li key={`${c.chunk_id}-${i}`}>
                      <button type="button" className="cite" onMouseEnter={() => setActive({ chunk: c.chunk_id, quote: c.quote })}
                        onFocus={() => setActive({ chunk: c.chunk_id, quote: c.quote })} onMouseLeave={() => setActive(null)} onBlur={() => setActive(null)}>
                        <CheckIcon /> <span className="sr-only">Supported. </span>
                        <span className="mono">{c.chunk_id}</span> “{c.quote}”
                      </button>
                    </li>
                  ))}
                  {result.unsupported.map((u) => (
                    <li key={u} className="cite-dropped"><CrossIcon /> Dropped as unsupported: {u}</li>
                  ))}
                </ul>
              </>
            )}
            {result.supported_fraction !== null && (
              <p className="muted num">Supported fraction {result.supported_fraction.toFixed(2)}</p>
            )}
            {retried && (
              <p className="retry-chip"><RetryIcon /> Retry pass: the query was rewritten and retrieval run a second time.</p>
            )}
            <details>
              <summary>Trace ({result.trace.length} steps)</summary>
              <ol className="trace mono">
                {result.trace.map((t, i) => (
                  <li key={i} className={t.step === "rewrite" || t.step === "re-retrieve" ? "trace-retry" : ""}>
                    {String(t.step)}
                    {typeof t.top_score === "number" ? ` top=${t.top_score}` : ""}
                    {typeof t.supported_fraction === "number" ? ` supported=${t.supported_fraction}` : ""}
                    {typeof t.reason === "string" ? ` reason=${t.reason}` : ""}
                  </li>
                ))}
              </ol>
            </details>
          </>
        )}
      </section>

      <section className="passages-col raised" aria-labelledby="h-p">
        <h2 id="h-p">Passages</h2>
        {result && result.passages.length > 0 ? (
          <ul className="passages">
            {result.passages.map((p) => {
              const q = active && active.chunk === p.chunk_id ? active.quote : null;
              return (
                <li key={p.chunk_id} className={`passage ${q ? "margin-line" : ""}`}>
                  <div className="passage-head mono">
                    <span>{p.chunk_id}</span>
                    <span className="num">fused {p.fused.toFixed(4)}</span>
                  </div>
                  <p><Highlighted passage={p} quote={q} /></p>
                </li>
              );
            })}
          </ul>
        ) : (
          <p className="muted">{phase.kind === "loading" ? "Retrieving passages." : "Retrieved passages appear here with their scores."}</p>
        )}
      </section>
    </div>
  );
}
