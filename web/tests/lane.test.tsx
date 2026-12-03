import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { LaneWorkspace } from "../components/LaneView";
import { metricsAt, pct } from "../lib/metrics";
import { EMPTY_EVAL, type EvalData, type EvalRecord } from "../lib/types";

function rec(id: string, label: EvalRecord["label"], frac: number, category: string | null = null): EvalRecord {
  return {
    id, split: "test", label, category, question: `Question ${id}?`,
    signals: { top_score: 0.9, supported_fraction: frac, verifier_score: 4, declined: false },
    outcome: "answered", cited_quote: null,
  };
}

const records = [
  rec("a1", "answerable", 0.9),
  rec("a2", "answerable", 0.4),
  rec("u1", "unanswerable", 0.2, "near_miss"),
  rec("u2", "unanswerable", 0.8, "out_of_corpus"),
];
const data: EvalData = { ...EMPTY_EVAL, records, operating_point: null, pr_curve: [{ t_support: 0.5, precision: 1, recall: 0.5, over_abstention: 0 }] };

const lane = (name: string) => within(screen.getByRole("list", { name }));
const slider = () => screen.getByRole("slider") as HTMLInputElement;

describe("Threshold Lane", () => {
  it("minimum threshold answers everything, maximum abstains on everything", () => {
    render(<LaneWorkspace data={data} />);
    fireEvent.change(slider(), { target: { value: "0" } });
    expect(lane("Answered").getAllByRole("listitem")).toHaveLength(4);
    fireEvent.change(slider(), { target: { value: "101" } });
    expect(lane("Abstained").getAllByRole("listitem")).toHaveLength(4);
  });

  it("cards change lanes at the expected threshold and glow with text labels", () => {
    render(<LaneWorkspace data={data} />);
    fireEvent.change(slider(), { target: { value: "50" } });
    expect(lane("Answered").getByTestId("card-a1")).toBeInTheDocument();
    expect(lane("Answered").getByTestId("card-u2")).toHaveClass("glow-amber");
    expect(lane("Answered").getByText("Wrongly answered")).toBeInTheDocument();
    expect(lane("Abstained").getByTestId("card-a2")).toHaveClass("glow-violet");
    expect(lane("Abstained").getByText("Over-abstained")).toBeInTheDocument();
    fireEvent.change(slider(), { target: { value: "85" } });
    expect(lane("Abstained").getByTestId("card-u2")).toBeInTheDocument();
    expect(lane("Answered").getByTestId("card-a1")).toBeInTheDocument();
  });

  it("rail text equals the metric function and the slider announces precision and recall", () => {
    render(<LaneWorkspace data={data} />);
    fireEvent.change(slider(), { target: { value: "50" } });
    const m = metricsAt(records, 0, 0.5);
    expect(screen.getByTestId("rail-precision").textContent).toBe(pct(m.precision));
    expect(screen.getByTestId("rail-recall").textContent).toBe(pct(m.recall));
    expect(screen.getByTestId("rail-over").textContent).toBe(pct(m.overAbstention));
    expect(slider().getAttribute("aria-valuetext")).toContain(`Precision ${pct(m.precision)}`);
    expect(slider().getAttribute("aria-valuetext")).toContain(`recall ${pct(m.recall)}`);
  });

  it("category filters narrow the lanes", () => {
    render(<LaneWorkspace data={data} />);
    fireEvent.change(slider(), { target: { value: "0" } });
    fireEvent.click(screen.getByRole("button", { name: "near miss" }));
    expect(lane("Answered").getAllByRole("listitem")).toHaveLength(1);
  });

  it("renders with an empty eval.json without crashing", () => {
    render(<LaneWorkspace data={EMPTY_EVAL} />);
    expect(screen.getByText("No eval run yet.")).toBeInTheDocument();
    expect(screen.queryByRole("slider")).toBeNull();
  });
});
