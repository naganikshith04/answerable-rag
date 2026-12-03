"use client";

import { useEffect, useState } from "react";
import { AskPanel } from "../components/AskPanel";
import { LaneView, MetricsRail, useLane } from "../components/LaneView";
import { health, type Health } from "../lib/api";
import { EMPTY_EVAL, type EvalData } from "../lib/types";

export default function Page() {
  const [tab, setTab] = useState<"ask" | "lane">("ask");
  const [data, setData] = useState<EvalData>(EMPTY_EVAL);
  const [status, setStatus] = useState<Health | null>(null);

  useEffect(() => {
    fetch("/eval.json")
      .then((r) => (r.ok ? r.json() : EMPTY_EVAL))
      .then((d: EvalData) => setData({ ...EMPTY_EVAL, ...d }))
      .catch(() => setData(EMPTY_EVAL));
    void health().then(setStatus);
  }, []);

  return (
    <main>
      <header className="top">
        <h1>The Sieve</h1>
        <span className="chip-status" role="status">
          {status
            ? `${status.documents} docs · ${status.chunks} chunks · ${status.gen_model}`
            : "API offline. The Lane view still works."}
        </span>
        <div role="tablist" aria-label="Views" className="tabs">
          <button role="tab" id="tab-ask" aria-selected={tab === "ask"} aria-controls="panel" onClick={() => setTab("ask")}>Ask</button>
          <button role="tab" id="tab-lane" aria-selected={tab === "lane"} aria-controls="panel" onClick={() => setTab("lane")}>Threshold Lane</button>
        </div>
      </header>
      <div id="panel" role="tabpanel" aria-labelledby={tab === "ask" ? "tab-ask" : "tab-lane"}>
        {tab === "ask" ? <AskPanel /> : <LaneTab key={data.generated ?? "empty"} data={data} />}
      </div>
      {tab === "ask" && <RailForOperatingPoint key={data.generated ?? "empty"} data={data} />}
    </main>
  );
}

function LaneTab({ data }: { data: EvalData }) {
  const lane = useLane(data);
  return (
    <>
      <LaneView lane={lane} />
      <MetricsRail m={lane.rows.length ? lane.metrics : null} label="Test split, live" />
    </>
  );
}

function RailForOperatingPoint({ data }: { data: EvalData }) {
  const lane = useLane(data);
  return <MetricsRail m={lane.rows.length ? lane.metrics : null} label="Test split, frozen operating point" />;
}
