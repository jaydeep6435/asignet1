import { Layers } from "lucide-react";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";
import type { PipelineStageInfo } from "@/types/system";

interface PipelineStageListProps {
  stages: PipelineStageInfo[];
  isLoading?: boolean;
}

const FALLBACK_STAGE_NAMES = [
  "Network Traffic Collection",
  "Data Preprocessing",
  "Self-Supervised Learning",
  "Graph Construction",
  "Graph Transformer",
  "Contrastive Learning",
  "Few-Shot Classification",
  "Known and Unknown Attack Detection",
  "SHAP Explainability",
  "Monitoring Dashboard and Alerts",
];

export function PipelineStageList({
  stages,
  isLoading = false,
}: PipelineStageListProps) {
  const displayStages: PipelineStageInfo[] =
    stages.length > 0
      ? stages
      : FALLBACK_STAGE_NAMES.map((name, index) => ({
          order: index + 1,
          name,
          status: "planned",
          description: "Awaiting backend metadata.",
        }));

  return (
    <Card
      title="Architecture in the project specification"
      subtitle="Stage status comes from project metadata and may differ from the active runtime."
      className="p-1"
      action={
        <div className="flex items-center gap-2 text-xs text-ink-2">
          <Layers className="h-3.5 w-3.5 text-ink-2" />
          <span>{isLoading ? "Syncing..." : `${displayStages.length} stages`}</span>
        </div>
      }
    >
      <div className="grid grid-cols-1 gap-x-10 gap-y-2 py-2 md:grid-cols-2">
        {displayStages.map((stage) => (
          <div
            key={stage.order}
            className="flex items-start justify-between gap-4 border-t border-line/70 py-5"
          >
            <div className="flex min-w-0 flex-1 items-start gap-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-primary-500/30 bg-primary-500/10 font-mono text-xs font-semibold text-ink-2">
                {stage.order}
              </span>
              <div className="min-w-0">
                <h4 className="text-xs font-semibold text-ink">
                  {stage.name}
                </h4>
                <p className="mt-1.5 text-xs leading-relaxed text-ink-2">
                  {stage.description}
                </p>
              </div>
            </div>
            <div className="shrink-0 pt-0.5">
              {!stages.length ? (
                <StatusBadge variant="neutral" label="Unreported" />
              ) : stage.status === "implemented" ? (
                <StatusBadge variant="success" label="Implemented" />
              ) : stage.status === "implemented_with_limitations" ? (
                <StatusBadge variant="warning" label="Implemented (Limitations)" />
              ) : stage.status === "experimental" ? (
                <StatusBadge variant="info" label="Experimental" />
              ) : stage.status === "planned" ? (
                <StatusBadge variant="neutral" label="Planned" />
              ) : (
                <StatusBadge variant="neutral" label="Not implemented" />
              )}
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}
