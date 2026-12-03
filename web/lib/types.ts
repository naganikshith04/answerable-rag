export type Signals = {
  top_score: number;
  supported_fraction: number | null;
  verifier_score: number | null;
  declined: boolean;
};

export type EvalRecord = {
  id: string;
  split: string;
  category: string | null;
  label: "answerable" | "unanswerable";
  question: string;
  signals: Signals;
  outcome: "answered" | "abstain";
  cited_quote: string | null;
};

export type PRPoint = {
  t_support: number;
  precision: number;
  recall: number;
  f1?: number;
  over_abstention: number;
};

export type EvalData = {
  generated: string | null;
  dataset_sha256: string | null;
  models: Record<string, string | null>;
  operating_point: { t_retrieval: number; t_support: number } | null;
  records: EvalRecord[];
  pr_curve: PRPoint[];
};

export const EMPTY_EVAL: EvalData = {
  generated: null,
  dataset_sha256: null,
  models: {},
  operating_point: null,
  records: [],
  pr_curve: [],
};

export type Passage = {
  chunk_id: string;
  doc: string;
  text: string;
  fused: number;
  dense: number | null;
  bm25_rank: number | null;
};

export type Citation = { doc: string; chunk_id: string; quote: string };

export type AskResponse = {
  answer: string | null;
  citations: Citation[];
  abstain: boolean;
  outcome: "answered" | "partial" | "abstain";
  reason: string | null;
  supported_fraction: number | null;
  unsupported: string[];
  retries: number;
  passages: Passage[];
  trace: Record<string, unknown>[];
};
