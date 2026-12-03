import type { AskResponse } from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
    public kind: "ollama" | "other",
  ) {
    super(message);
  }
}

async function failure(res: Response): Promise<ApiError> {
  let detail = `The API answered with status ${res.status}.`;
  try {
    const body = await res.json();
    if (typeof body.detail === "string") detail = body.detail;
  } catch {
    /* keep the generic message */
  }
  return new ApiError(detail, res.status, res.status === 503 ? "ollama" : "other");
}

export async function ask(question: string): Promise<AskResponse> {
  const res = await fetch(`${API_URL}/ask`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ question }),
  });
  if (!res.ok) throw await failure(res);
  return (await res.json()) as AskResponse;
}

export async function uploadFile(file: File): Promise<void> {
  const res = await fetch(`${API_URL}/ingest?filename=${encodeURIComponent(file.name)}`, {
    method: "POST",
    body: await file.arrayBuffer(),
  });
  if (!res.ok) throw await failure(res);
}

export type Health = { chunks: number; documents: number; gen_model: string; embed_model: string; ollama_reachable: boolean };

export async function health(): Promise<Health | null> {
  try {
    const res = await fetch(`${API_URL}/health`);
    return res.ok ? ((await res.json()) as Health) : null;
  } catch {
    return null;
  }
}
