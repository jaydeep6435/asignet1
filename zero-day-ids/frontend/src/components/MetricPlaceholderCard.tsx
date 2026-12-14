import type { ReactNode } from "react";
import { StatusBadge } from "@/components/StatusBadge";

interface MetricPlaceholderCardProps {
  title: string;
  icon: ReactNode;
  statusLabel?: string;
  note: string;
}

export function MetricPlaceholderCard({
  title,
  icon,
  statusLabel = "Not Implemented",
  note,
}: MetricPlaceholderCardProps) {
  return (
    <div className="rounded-xl border border-soc-border bg-soc-surface/90 p-5 transition-colors hover:border-slate-700">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs font-medium uppercase tracking-wider text-slate-400">
          {title}
        </span>
        <span className="rounded-lg border border-slate-800 bg-soc-panel p-2 text-slate-400">
          {icon}
        </span>
      </div>
      <div className="mt-4 flex items-baseline justify-between gap-2">
        <span className="font-mono text-lg font-semibold text-slate-300">
          — / Inactive
        </span>
        <StatusBadge variant="neutral" label={statusLabel} />
      </div>
      <p className="mt-2 text-xs text-slate-500">{note}</p>
    </div>
  );
}
