"use client";

import { useRef, useState } from "react";
import { uploadFile } from "../lib/api";
import { UploadIcon } from "./Icons";

export const ALLOWED = [".md", ".txt", ".pdf"];

export function isSupported(name: string): boolean {
  const lower = name.toLowerCase();
  return ALLOWED.some((ext) => lower.endsWith(ext));
}

export function Dropzone({ onUploaded }: { onUploaded?: () => void }) {
  const input = useRef<HTMLInputElement>(null);
  const [message, setMessage] = useState<string>("");
  const [over, setOver] = useState(false);

  async function handle(files: FileList | File[]) {
    const list = Array.from(files);
    const bad = list.filter((f) => !isSupported(f.name));
    if (bad.length) {
      setMessage(`Unsupported file type: ${bad.map((f) => f.name).join(", ")}. Use .md, .txt or .pdf.`);
      return;
    }
    try {
      for (const f of list) await uploadFile(f);
      setMessage(`Indexed ${list.length} file${list.length === 1 ? "" : "s"}.`);
      onUploaded?.();
    } catch (e) {
      setMessage(e instanceof Error ? e.message : "Upload failed.");
    }
  }

  return (
    <div
      className={`well dropzone ${over ? "dropzone-over" : ""}`}
      onDragOver={(e) => {
        e.preventDefault();
        setOver(true);
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault();
        setOver(false);
        void handle(e.dataTransfer.files);
      }}
    >
      <UploadIcon />
      <p className="well-title">No documents indexed.</p>
      <p className="muted">Drop .md, .txt or .pdf files here, or</p>
      <button type="button" className="btn" onClick={() => input.current?.click()}>
        Choose files
      </button>
      <input
        ref={input}
        type="file"
        multiple
        accept={ALLOWED.join(",")}
        className="visually-hidden"
        aria-label="Choose documents to index"
        data-testid="file-input"
        onChange={(e) => e.target.files && void handle(e.target.files)}
      />
      <p role="status" className="dropzone-msg">
        {message}
      </p>
    </div>
  );
}
