import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import axe from "axe-core";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AskPanel } from "../components/AskPanel";
import { isSupported } from "../components/Dropzone";
import { LoadingSieve } from "../components/LoadingSieve";
import { StatusBadge } from "../components/StatusBadge";

function mockFetch(ok: boolean, status: number, body: unknown) {
  vi.stubGlobal("fetch", vi.fn().mockResolvedValue({ ok, status, json: async () => body }));
}

const base = {
  answer: null, citations: [], abstain: true, outcome: "abstain", reason: "model_declined",
  supported_fraction: null, unsupported: [], retries: 0, passages: [], trace: [],
};

async function ask(q = "Who invented the telegraph?") {
  render(<AskPanel />);
  fireEvent.change(screen.getByLabelText("Your question"), { target: { value: q } });
  fireEvent.click(screen.getByRole("button", { name: /ask the documents/i }));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("ask flow", () => {
  it("abstain renders the violet badge with a text label and no citations", async () => {
    mockFetch(true, 200, base);
    await ask();
    await waitFor(() => expect(screen.getByTestId("status-badge")).toHaveTextContent("Not in these documents"));
    expect(screen.getByTestId("status-badge")).toHaveClass("badge-violet");
    expect(screen.queryByText("Citations")).toBeNull();
  });

  it("answered shows passages, the cited quote and the retry pass", async () => {
    mockFetch(true, 200, {
      ...base, answer: "Samuel Morse.", abstain: false, outcome: "answered", reason: null, retries: 1,
      supported_fraction: 1, citations: [{ doc: "morse", chunk_id: "morse#0", quote: "Morse built it" }],
      passages: [{ chunk_id: "morse#0", doc: "morse", text: "In 1837 Morse built it with Vail.", fused: 0.03, dense: 0.7, bm25_rank: 1 }],
      trace: [{ step: "retrieve" }, { step: "rewrite", reason: "model_declined" }],
    });
    await ask();
    await waitFor(() => expect(screen.getByTestId("status-badge")).toHaveTextContent("Grounded"));
    expect(screen.getByText(/Retry pass/)).toBeInTheDocument();
    fireEvent.mouseEnter(screen.getByRole("button", { name: /morse#0/ }));
    expect(document.querySelector("mark")?.textContent).toBe("Morse built it");
  });

  it("503 renders the Ollama error state with a working retry button", async () => {
    mockFetch(false, 503, { detail: "Ollama is unreachable or timed out. Is `ollama serve` running?" });
    await ask();
    await waitFor(() => expect(screen.getByRole("alert")).toHaveTextContent("Ollama unreachable"));
    const retry = screen.getByRole("button", { name: /retry/i });
    mockFetch(true, 200, base);
    fireEvent.click(retry);
    await waitFor(() => expect(screen.getByTestId("status-badge")).toHaveTextContent("Not in these documents"));
  });

  it("empty index shows the drop target", async () => {
    mockFetch(true, 200, { ...base, reason: "no_documents" });
    await ask();
    await waitFor(() => expect(screen.getByText("No documents indexed.")).toBeInTheDocument());
  });

  it("main screen has no serious axe violations", async () => {
    const { container } = render(<AskPanel />);
    const res = await axe.run(container, { rules: { "color-contrast": { enabled: false } } });
    expect(res.violations.filter((v) => v.impact === "serious" || v.impact === "critical")).toEqual([]);
  });
});

describe("polish", () => {
  it("every badge carries a text label", () => {
    for (const kind of ["grounded", "partial", "abstain", "unreachable"] as const) {
      const { unmount } = render(<StatusBadge kind={kind} />);
      expect(screen.getByTestId("status-badge").textContent?.trim().length).toBeGreaterThan(3);
      unmount();
    }
  });

  it("reduced motion renders static stage text and no animated class", () => {
    vi.stubGlobal("matchMedia", (q: string) => ({
      matches: q.includes("reduce"), media: q, addEventListener: () => {}, removeEventListener: () => {},
    }));
    const { container } = render(<LoadingSieve />);
    expect(screen.getByRole("status")).toHaveTextContent("Step 1 of 3: retrieving");
    expect(container.querySelector(".sieve-animated")).toBeNull();
  });

  it("normal motion renders the staged sieve", () => {
    vi.stubGlobal("matchMedia", (q: string) => ({
      matches: false, media: q, addEventListener: () => {}, removeEventListener: () => {},
    }));
    const { container } = render(<LoadingSieve />);
    expect(container.querySelector(".sieve-animated")).not.toBeNull();
  });

  it("dropzone accepts only md, txt and pdf", () => {
    expect(["a.md", "b.TXT", "c.pdf"].every(isSupported)).toBe(true);
    expect(["a.exe", "b.docx", "md"].some(isSupported)).toBe(false);
  });
});
