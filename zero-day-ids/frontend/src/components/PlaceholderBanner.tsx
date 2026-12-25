import { Info } from "lucide-react";
import { StatusBadge } from "@/components/StatusBadge";

interface PlaceholderBannerProps {
  title: string;
  description: string;
  milestoneNote?: string;
}

export function PlaceholderBanner({
  title,
  description,
  milestoneNote = "Milestone 1 — Foundation Only",
}: PlaceholderBannerProps) {
  return (
    <div className="rounded-xl border border-warning-500/25 bg-warning-500/5 px-5 py-4">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
        <div className="flex items-start gap-3">
          <div className="mt-0.5 rounded-lg border border-warning-500/30 bg-warning-500/10 p-2 text-warning-700">
            <Info className="h-4 w-4" />
          </div>
          <div>
            <h3 className="text-sm font-semibold text-warning-700">{title}</h3>
            <p className="mt-1 text-xs leading-relaxed text-ink-2">
              {description}
            </p>
          </div>
        </div>
        <div className="shrink-0">
          <StatusBadge variant="warning" label={milestoneNote} />
        </div>
      </div>
    </div>
  );
}
