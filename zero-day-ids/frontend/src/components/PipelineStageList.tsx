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
          status: "not_implemented",
          description: "Awaiting backend metadata or future milestone implementation.",
        }));

  return (
    <Card
      title="Target System Architecture (10-Stage Pipeline)"
      subtitle="Defined per project specification — ML execution modules are not implemented in Milestone 1"
      action={
        <div className="flex items-center gap-2 text-xs text-slate-400">
          <Layers className="h-3.5 w-3.5 text-sky-400" />
          <span>{isLoading ? "Syncing..." : "10 Planned Stages"}</span>
        </div>
      }
    >
      <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
        {displayStages.map((stage) => (
          <div
            key={stage.order}
            className="flex items-start justify-between gap-3 rounded-lg border border-soc-border bg-soc-panel/60 p-3.5 transition-colors hover:border-slate-700"
          >
            <div className="flex items-start gap-3">
              <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-md border border-sky-500/30 bg-sky-500/10 font-mono text-xs font-semibold text-sky-300">
                {stage.order}
              </span>
              <div>
                <h4 className="text-xs font-semibold text-slate-100">
                  {stage.name}
                </h4>
                <p className="mt-1 text-xs leading-relaxed text-slate-400">
                  {stage.description}
                </p>
              </div>
            </div>
            <div className="shrink-0">
              <StatusBadge variant="neutral" label="Not Implemented" />
            </div>
          </div>
        ))}
      </div>
    </Card>
  );
}
