"use client";

import { useMemo, useState } from "react";
import { abstainAt, metricsAt, pct, type Metrics } from "../lib/metrics";
import type { EvalData, EvalRecord } from "../lib/types";
import { CrossIcon, WarnIcon } from "./Icons";

export const MAX_STEP = 101; // 1.01 means "abstain on everything"

export type Lane = {
  data: EvalData;
  rows: EvalRecord[];
  visible: EvalRecord[];
  step: number;
  setStep: (n: number) => void;
  cats: string[];
  toggleCat: (c: string) => void;
  tRet: number;
  tSup: number;
  metrics: Metrics;
};

const catOf = (r: EvalRecord) => r.category ?? "answerable";

export function useLane(data: EvalData): Lane {
  const rows = useMemo(() => {
    const test = data.records.filter((r) => r.split === "test");
    return test.length ? test : data.records;
  }, [data]);
  const [step, setStep] = useState(Math.round((data.operating_point?.t_support ?? 0.5) * 100));
  const [cats, setCats] = useState<string[]>([]);
  const visible = useMemo(() => (cats.length ? rows.filter((r) => cats.includes(catOf(r))) : rows), [rows, cats]);
  const tRet = data.operating_point?.t_retrieval ?? 0;
  const tSup = step / 100;
  const metrics = useMemo(() => metricsAt(visible, tRet, tSup), [visible, tRet, tSup]);
  return {
    data, rows, visible, step, setStep, cats, tRet, tSup, metrics,
    toggleCat: (c) => setCats((prev) => (prev.includes(c) ? prev.filter((x) => x !== c) : [...prev, c])),
  };
}

export function valueText(m: Metrics, tSup: number): string {
  return `Support threshold ${tSup.toFixed(2)}. Precision ${pct(m.precision)}, recall ${pct(m.recall)}.`;
}

function PRCurve({ lane }: { lane: Lane }) {
  const W = 220;
  const H = 150;
  const x = (v: number) => 24 + v * (W - 32);
  const y = (v: number) => 8 + (1 - v) * (H - 30);
  const pts = lane.data.pr_curve;
  const d = pts.map((p, i) => `${i ? "L" : "M"}${x(p.recall).toFixed(1)},${y(p.precision).toFixed(1)}`).join(" ");
  return (
    <figure className="pr">
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Precision against recall as the support threshold moves">
        <rect x={24} y={8} width={W - 32} height={H - 30} className="pr-frame" />
        {d && <path d={d} className="pr-line" />}
        <g className="pr-marker" style={{ transform: `translate(${x(lane.metrics.recall)}px, ${y(lane.metrics.precision)}px)` }}>
          <circle r={5} />
        </g>
        <text x={W / 2} y={H - 4} textAnchor="middle" className="pr-axis">Recall</text>
        <text x={4} y={H / 2} className="pr-axis" transform={`rotate(-90 4 ${H / 2})`} textAnchor="middle">Precision</text>
      </svg>
    </figure>
  );
}

function Card({ r, abstained }: { r: EvalRecord; abstained: boolean }) {
  const wrong = r.label === "unanswerable" && !abstained;
  const over = r.label === "answerable" && abstained;
  return (
    <li className={`qcard ${wrong ? "glow-amber" : ""} ${over ? "glow-violet" : ""}`} data-testid={`card-${r.id}`}>
      <p>{r.question}</p>
      <p className="tag-row">
        <span className="tag">{r.label === "answerable" ? "Answerable" : `Unanswerable · ${r.category ?? "uncategorised"}`}</span>
        {wrong && <span className="tag tag-amber"><WarnIcon /> Wrongly answered</span>}
        {over && <span className="tag tag-violet"><CrossIcon /> Over-abstained</span>}
      </p>
    </li>
  );
}

export function LaneView({ lane }: { lane: Lane }) {
  if (lane.rows.length === 0) {
    return (
      <div className="well empty-lane">
        <p className="well-title">No eval run yet.</p>
        <p className="muted">The Lane view reads web/public/eval.json. Run the eval, then reload this page.</p>
        <pre className="mono">python -m evals.run --split dev{"\n"}python -m evals.run --split test --freeze-from dev</pre>
      </div>
    );
  }
  const answered = lane.visible.filter((r) => !abstainAt(r.signals, lane.tRet, lane.tSup));
  const abstained = lane.visible.filter((r) => abstainAt(r.signals, lane.tRet, lane.tSup));
  const categories = Array.from(new Set(lane.rows.map(catOf))).sort();
  return (
    <div className="lane-view">
      <div className="raised lane-controls">
        <label htmlFor="support" className="slider-label">
          Minimum support to answer: <span className="num" data-testid="tsup">{lane.tSup.toFixed(2)}</span>
          {lane.step === MAX_STEP && <span className="muted"> (abstain on everything)</span>}
        </label>
        <input id="support" type="range" min={0} max={MAX_STEP} step={1} value={lane.step}
          aria-valuetext={valueText(lane.metrics, lane.tSup)}
          onChange={(e) => lane.setStep(Number(e.target.value))} />
        <ul className="chips" aria-label="Filter by category">
          {categories.map((c) => (
            <li key={c}>
              <button type="button" className="chip" aria-pressed={lane.cats.includes(c)} onClick={() => lane.toggleCat(c)}>
                {c.replace(/_/g, " ")}
              </button>
            </li>
          ))}
        </ul>
        <PRCurve lane={lane} />
      </div>
      <div className="lanes">
        <section className="lane" aria-labelledby="lane-a">
          <h2 id="lane-a">Answered <span className="num">({answered.length})</span></h2>
          <ul aria-label="Answered">{answered.map((r) => <Card key={r.id} r={r} abstained={false} />)}</ul>
        </section>
        <section className="lane" aria-labelledby="lane-b">
          <h2 id="lane-b">Abstained <span className="num">({abstained.length})</span></h2>
          <ul aria-label="Abstained">{abstained.map((r) => <Card key={r.id} r={r} abstained />)}</ul>
        </section>
      </div>
    </div>
  );
}

export function MetricsRail({ m, label }: { m: Metrics | null; label: string }) {
  return (
    <footer className="rail" aria-label="Evaluation metrics">
      <span className="rail-label">{label}</span>
      {m ? (
        <dl className="rail-metrics">
          <div><dt>Abstention precision</dt><dd className="num" data-testid="rail-precision">{pct(m.precision)}</dd></div>
          <div><dt>Abstention recall</dt><dd className="num" data-testid="rail-recall">{pct(m.recall)}</dd></div>
          <div><dt>Over-abstention</dt><dd className="num" data-testid="rail-over">{pct(m.overAbstention)}</dd></div>
        </dl>
      ) : (
        <span className="muted">No eval data yet. Confidence intervals are in evals/results/results.md after a run.</span>
      )}
    </footer>
  );
}

export function LaneWorkspace({ data }: { data: EvalData }) {
  const lane = useLane(data);
  return (
    <>
      <LaneView lane={lane} />
      <MetricsRail m={lane.rows.length ? lane.metrics : null} label="Test split, live" />
    </>
  );
}
