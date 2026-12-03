import { CheckIcon, CrossIcon, RetryIcon, WarnIcon } from "./Icons";

export type BadgeKind = "grounded" | "partial" | "abstain" | "unreachable";

const COPY: Record<BadgeKind, { label: string; cls: string }> = {
  grounded: { label: "Grounded", cls: "badge-mint" },
  partial: { label: "Partly grounded", cls: "badge-amber" },
  abstain: { label: "Not in these documents", cls: "badge-violet" },
  unreachable: { label: "Ollama unreachable", cls: "badge-steel" },
};

export function StatusBadge({ kind }: { kind: BadgeKind }) {
  const { label, cls } = COPY[kind];
  const Icon = kind === "grounded" ? CheckIcon : kind === "partial" ? RetryIcon : kind === "abstain" ? CrossIcon : WarnIcon;
  return (
    <span className={`badge ${cls}`} data-testid="status-badge">
      <Icon />
      <span>{label}</span>
    </span>
  );
}
