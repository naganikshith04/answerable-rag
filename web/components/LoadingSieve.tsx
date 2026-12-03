"use client";

import { useEffect, useState } from "react";
import { useReducedMotion } from "../lib/motion";

const STAGES = ["Retrieve", "Answer", "Self-check", "Second pass"];

export function LoadingSieve() {
  const reduced = useReducedMotion();
  const [stage, setStage] = useState(0);
  const [slow, setSlow] = useState(false);

  useEffect(() => {
    const step = setInterval(() => setStage((s) => Math.min(s + 1, STAGES.length - 1)), 1600);
    const cold = setTimeout(() => setSlow(true), 6000);
    return () => {
      clearInterval(step);
      clearTimeout(cold);
    };
  }, []);

  if (reduced) {
    return (
      <div role="status" aria-live="polite" className="loading loading-static">
        <p>
          Step {Math.min(stage + 1, 3)} of 3: {["retrieving", "answering", "self-checking", "self-checking"][stage]}
          {stage === 3 ? " (second pass)" : ""}
        </p>
        {slow && <p className="muted">Warming the model, first call is slow.</p>}
      </div>
    );
  }
  return (
    <div role="status" aria-live="polite" className="loading">
      <ol className="sieve-stages">
        {STAGES.map((name, i) => (
          <li
            key={name}
            className={`sieve-stage ${i <= stage ? "sieve-on sieve-animated" : ""} ${i === 3 ? "sieve-retry" : ""}`}
            data-active={i === stage}
          >
            <span className="sieve-dot" aria-hidden="true" />
            {name}
          </li>
        ))}
      </ol>
      {slow && <p className="muted">Warming the model, first call is slow.</p>}
    </div>
  );
}
