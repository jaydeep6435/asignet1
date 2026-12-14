import { Cpu, PackageCheck } from "lucide-react";
import { Card } from "@/components/Card";
import { PipelineStageList } from "@/components/PipelineStageList";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { StatusBadge } from "@/components/StatusBadge";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";

interface ModelInformationPageProps {
  backendStatus: BackendStatusResult;
}

const PLANNED_ML_STACK = [
  { name: "PyTorch", role: "Deep learning tensor & training backbone" },
  { name: "PyTorch Geometric", role: "Graph neural layers & Graph Transformer blocks" },
  { name: "NetworkX", role: "Flow-to-graph construction & topology utilities" },
  { name: "Pandas & NumPy", role: "Tabular flow preprocessing & numerical transforms" },
  { name: "Scikit-learn", role: "Scaling, splitting, and evaluation metrics" },
  { name: "SHAP", role: "Model-agnostic & deep feature attribution" },
];

export function ModelInformationPage({
  backendStatus,
}: ModelInformationPageProps) {
  const { info, connectionState } = backendStatus;

  return (
    <div className="space-y-6">
      <PlaceholderBanner
        title="No Trained Models Loaded — Milestone 1 Scaffold"
        description="Model checkpoints, contrastive embedding spaces, and evaluation metrics do not exist yet. This page displays verified project specification metadata retrieved from GET /api/v1/info."
      />

      <Card
        title="Project & Architecture Specification"
        subtitle="Synchronized from FastAPI backend metadata"
        action={
          <StatusBadge
            variant={connectionState === "connected" ? "info" : "neutral"}
            label={info?.milestone ?? "Milestone 1 — Project Foundation"}
          />
        }
      >
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
          <div className="rounded-lg border border-soc-border bg-soc-panel/60 p-4">
            <span className="text-[11px] uppercase tracking-wider text-slate-400">
              Project Title
            </span>
            <p className="mt-1.5 text-sm font-semibold text-slate-100">
              {info?.project_title ??
                "Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks"}
            </p>
          </div>
          <div className="rounded-lg border border-soc-border bg-soc-panel/60 p-4">
            <span className="text-[11px] uppercase tracking-wider text-slate-400">
              ML Engine State
            </span>
            <div className="mt-1.5 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-amber-400" />
              <span className="font-mono text-sm font-medium text-amber-200">
                {info?.ml_engine_status ?? "not_implemented"}
              </span>
            </div>
          </div>
        </div>
        <p className="mt-4 text-xs leading-relaxed text-slate-300">
          {info?.summary ??
            "Connect the FastAPI backend to load live project summary details from /api/v1/info."}
        </p>
      </Card>

      <PipelineStageList
        stages={info?.planned_architecture ?? []}
        isLoading={connectionState === "loading"}
      />

      <Card
        title="Planned ML Stack Readiness"
        subtitle="Target Python libraries reserved for Milestone 2+ installation"
        action={
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <PackageCheck className="h-3.5 w-3.5 text-slate-400" />
            <span>Deferred in M1</span>
          </div>
        }
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {PLANNED_ML_STACK.map((lib) => (
            <div
              key={lib.name}
              className="rounded-lg border border-soc-border bg-soc-panel/60 p-3.5"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold text-slate-100">
                  {lib.name}
                </span>
                <StatusBadge variant="neutral" label="Planned" />
              </div>
              <p className="mt-1.5 text-xs text-slate-400">{lib.role}</p>
            </div>
          ))}
        </div>
      </Card>
    </div>
  );
}
