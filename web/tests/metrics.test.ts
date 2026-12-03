import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";
import { metricsAt, type Row } from "../lib/metrics";

// Copy of tests/vectors/metrics_vector.json (a pytest keeps the two identical); it lives inside web/ so the
// web package tests run on their own. The vector is computed and asserted in Python (tests/test_metrics.py).
const vector = JSON.parse(
  readFileSync(resolve(__dirname, "./metrics_vector.json"), "utf-8"),
) as { rows: Row[]; points: { t_retrieval: number; t_support: number; precision: number; recall: number; f1: number; over_abstention: number }[] };

describe("TypeScript metrics match the Python vectors", () => {
  for (const p of vector.points) {
    it(`t_retrieval=${p.t_retrieval} t_support=${p.t_support}`, () => {
      const m = metricsAt(vector.rows, p.t_retrieval, p.t_support);
      expect(Math.abs(m.precision - p.precision)).toBeLessThan(1e-9);
      expect(Math.abs(m.recall - p.recall)).toBeLessThan(1e-9);
      expect(Math.abs(m.f1 - p.f1)).toBeLessThan(1e-9);
      expect(Math.abs(m.overAbstention - p.over_abstention)).toBeLessThan(1e-9);
    });
  }

  it("returns 0 instead of NaN when nothing is abstained", () => {
    const m = metricsAt([], 0, 0);
    expect([m.precision, m.recall, m.f1, m.overAbstention]).toEqual([0, 0, 0, 0]);
  });
});
