import { Activity, Cpu, ShieldAlert, Sparkles } from "lucide-react";
import { BackendConnectionCard } from "@/components/BackendConnectionCard";
import { ChartPlaceholderCard } from "@/components/ChartPlaceholderCard";
import { MetricPlaceholderCard } from "@/components/MetricPlaceholderCard";
import { PipelineStageList } from "@/components/PipelineStageList";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";

interface DashboardPageProps {
  backendStatus: BackendStatusResult;
}

export function DashboardPage({ backendStatus }: DashboardPageProps) {
  return (
    <div className="space-y-6">
      <PlaceholderBanner
        title="ML Intrusion Detection Engine Not Implemented Yet"
        description="This SOC console is in Milestone 1 (Project Foundation). Live backend API connectivity is active, while self-supervised learning, Graph Transformer inference, contrastive embeddings, few-shot classification, and SHAP explainability will be implemented in subsequent milestones. No synthetic metrics are displayed."
      />

      <BackendConnectionCard status={backendStatus} />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricPlaceholderCard
          title="Monitored Flows"
          icon={<Activity className="h-4 w-4" />}
          note="Awaiting Stage 1: Network Traffic Collection"
        />
        <MetricPlaceholderCard
          title="Known Threats"
          icon={<ShieldAlert className="h-4 w-4" />}
          note="Awaiting Stage 8: Known & Unknown Attack Detection"
        />
        <MetricPlaceholderCard
          title="Zero-Day Anomalies"
          icon={<Sparkles className="h-4 w-4" />}
          note="Awaiting Stage 6 & 7: Contrastive + Few-Shot Engine"
        />
        <MetricPlaceholderCard
          title="Graph Transformer"
          icon={<Cpu className="h-4 w-4" />}
          note="Awaiting Stage 5: Model Checkpoint & Inference"
        />
      </div>

      <ChartPlaceholderCard
        title="Network Flow & Anomaly Timeline"
        subtitle="Recharts visualization container — reserved for live traffic telemetry"
        emptyReason="Traffic ingestion and ML inference pipelines are not implemented in Milestone 1. Live flow timelines will render here once Milestone 2+ modules are connected."
      />

      <PipelineStageList
        stages={backendStatus.info?.planned_architecture ?? []}
        isLoading={backendStatus.connectionState === "loading"}
      />
    </div>
  );
}
