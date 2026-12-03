// Same formulas as answerable_rag/metrics.py. Ratios with a zero denominator are 0.
import type { EvalRecord, Signals } from "./types";

export type Row = Pick<EvalRecord, "label" | "signals">;

export function safeDiv(n: number, d: number): number {
  return d === 0 ? 0 : n / d;
}

export function abstainAt(sig: Signals, tRetrieval: number, tSupport: number): boolean {
  if (sig.declined) return true;
  if (sig.top_score < tRetrieval) return true;
  if (sig.supported_fraction === null || sig.supported_fraction === undefined) return true;
  return sig.supported_fraction < tSupport;
}

export type Metrics = {
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  overAbstention: number;
};

export function metricsAt(rows: Row[], tRetrieval: number, tSupport: number): Metrics {
  let tp = 0;
  let fp = 0;
  let fn = 0;
  let tn = 0;
  for (const r of rows) {
    const abstained = abstainAt(r.signals, tRetrieval, tSupport);
    const answerable = r.label === "answerable";
    if (abstained && !answerable) tp++;
    else if (abstained && answerable) fp++;
    else if (!abstained && !answerable) fn++;
    else tn++;
  }
  const precision = safeDiv(tp, tp + fp);
  const recall = safeDiv(tp, tp + fn);
  const f1 = safeDiv(2 * precision * recall, precision + recall);
  return { tp, fp, fn, tn, precision, recall, f1, overAbstention: safeDiv(fp, fp + tn) };
}

export function pct(x: number): string {
  return `${(x * 100).toFixed(1)}%`;
}
