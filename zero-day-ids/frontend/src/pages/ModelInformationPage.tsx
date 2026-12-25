import { Card } from "@/components/Card";
import { PipelineStageList } from "@/components/PipelineStageList";
import { Cpu, PackageCheck } from "lucide-react";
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
  const { info, connectionState, health } = backendStatus;

  const runtime = backendStatus.modelStatus;
  const stage = runtime?.inference_mode === "stage_a" ? "Stage A" :
    runtime?.inference_mode === "stage_b" ? "Stage B" : "No active stage";
  const apiStatusLabel =
    connectionState === "connected"
      ? health?.status === "healthy"
        ? "API Online"
        : "API Degraded"
      : connectionState === "loading"
        ? "Checking API"
        : "API Offline";
  const phases = [
    ["Prepare", ["Traffic ingestion", "Preprocessing", "Graph construction"]],
    ["Learn", ["Self-supervised learning", "Graph Transformer", "Few-shot classification"]],
    ["Detect", ["Unknown rejection", "Continual adaptation"]],
    ["Review", ["Explainability", "SOC integration"]],
  ] as const;

  return (
    <div className="space-y-6">
      <h1 className="page-title">Model Information</h1>

      <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
        <section className="aegis-glass-card aegis-glass-pearl rounded-2xl p-4">
          <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
            1 · Runtime &amp; API Availability
          </span>
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="font-mono text-sm font-semibold text-[#263C33]">
              {apiStatusLabel}
            </span>
            <StatusBadge
              variant={
                connectionState === "connected" && health?.status === "healthy"
                  ? "success"
                  : connectionState === "loading"
                    ? "neutral"
                    : "warning"
              }
              label={health?.database ? `DB: ${health.database}` : connectionState}
            />
          </div>
        </section>

        <section className="aegis-glass-card aegis-glass-emerald rounded-2xl p-4">
          <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
            2 · Currently Loaded Model
          </span>
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="truncate font-mono text-sm font-semibold text-[#263C33]">
              {runtime?.status === "loaded"
                ? runtime.experiment_id ?? "m462_cic_webattacks_src"
                : runtime?.status ?? "Unavailable"}
            </span>
            <StatusBadge
              variant={runtime?.status === "loaded" ? "success" : "warning"}
              label={runtime?.status === "loaded" ? stage : "Not loaded"}
            />
          </div>
        </section>

        <section className="aegis-glass-card aegis-glass-pearl rounded-2xl p-4">
          <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
            3 · Project Implementation
          </span>
          <div className="mt-2 flex items-center justify-between gap-2">
            <span className="truncate font-mono text-sm font-semibold text-[#263C33]">
              {info?.ml_engine_status ?? "Unavailable"}
            </span>
            <StatusBadge
              variant={info?.ml_engine_status === "implemented" ? "success" : "neutral"}
              label={info?.milestone ?? "Milestone 4.6"}
            />
          </div>
        </section>
      </div>

      <section className="paper">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <h2>{runtime?.experiment_id ?? runtime?.experiment_name ?? "Model runtime"}</h2>
          <span className="caption">
            {runtime?.status === "loaded"
              ? `Loaded · ${runtime.checksums_verified ? "Checksums verified" : "Checksums unverified"}`
              : runtime?.status ?? (backendStatus.modelStatusLoading ? "Checking" : "Unavailable")}{" "}
            · {stage}
          </span>
        </div>
        <p className="caption mt-3">
          Active baseline: <span className="font-mono font-semibold text-[#263C33]">m462_cic_webattacks_src</span> (M4.6.2).{" "}
          Experimental candidate <span className="font-mono">standard_M10_global</span> (M4.6.3) is retained for isolated evaluation and is not promoted.
        </p>
        <details className="fold mt-5">
          <summary>Model configuration</summary>
          {runtime ? Object.entries(runtime).map(([key,value]) => (
            <div className="line-item" key={key}><span className="capitalize">{key.replace(/_/g," ")}</span>
              <span>{Array.isArray(value) ? value.join(", ") || "None" : String(value ?? "Unavailable")}</span></div>
          )) : <p className="caption">No runtime details available.</p>}
        </details>
      </section>
      <section className="paper">
        <h2>Architecture overview</h2>
        <p className="caption mt-1">Implemented 10-stage pipeline covering ingestion, graph representation, continual adaptation, and SHAP explainability.</p>
        <div className="my-7 grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {phases.map(([phase,steps],index) => (
            <div key={phase} className="border-t-2 border-[#8D9B8E] pt-3">
              <h3 className="mb-3 font-semibold">{index+1} · {phase}</h3>
              {steps.map(step => <p className="caption py-1" key={step}>{step}</p>)}
            </div>
          ))}
        </div>
        <details className="fold" open><summary>Project specification and stage status</summary>
      <div className="space-y-6 pt-3 pb-4">
      <Card
        title="Project & Architecture Specification"
        subtitle="Synchronized from FastAPI backend metadata (/api/v1/info)"
        className="p-1"
        action={
          <StatusBadge
            variant={connectionState === "connected" ? "info" : "neutral"}
            label={info?.milestone ?? "Milestone 4.6 — Frozen Baseline & Explainability"}
          />
        }
      >
        <div className="grid grid-cols-1 gap-5 md:grid-cols-2">
          <div className="border-l-2 border-line pl-4 py-2">
            <span className="text-[11px] uppercase tracking-wider text-ink-2">
              Project Title
            </span>
            <p className="mt-1.5 text-sm font-semibold text-ink">
              {info?.project_title ??
                "Self-Supervised Zero-Day Intrusion Detection for Unknown Cyber Attacks"}
            </p>
          </div>
          <div className="border-l-2 border-line pl-4 py-2">
            <span className="text-[11px] uppercase tracking-wider text-ink-2">
              ML Engine State
            </span>
            <div className="mt-1.5 flex items-center gap-2">
              <Cpu className="h-4 w-4 text-[#557568]" />
              <span className="font-mono text-sm font-medium text-[#263C33]">
                {info?.ml_engine_status ?? "Unavailable"}
              </span>
            </div>
          </div>
        </div>
        <div className="mt-5 grid grid-cols-1 gap-5 sm:grid-cols-2">
          <div className="aegis-glass-inset flex h-full flex-col rounded-2xl p-5 text-xs">
            <span className="font-semibold text-[#263C33]">Benchmarking &amp; Promotion Status</span>
            <p className="mt-2 leading-relaxed text-[#4B5951]">
              M4.6.2 (<span className="font-mono">m462_cic_webattacks_src</span>) is the active frozen baseline.
              M4.6.3 (<span className="font-mono">standard_M10_global</span>) is experimental and not promoted.
            </p>
          </div>
          <div className="aegis-glass-inset flex h-full flex-col rounded-2xl p-5 text-xs">
            <span className="font-semibold text-[#263C33]">Continual Learning Scope</span>
            <p className="mt-2 leading-relaxed text-[#4B5951]">
              Stage B prototype adaptation is implemented with documented scope limits (offline benchmarked; requires explicit operator activation).
            </p>
          </div>
        </div>
        <p className="mt-5 text-xs leading-relaxed text-ink-2">
          {info?.summary ??
            "Connect the FastAPI backend to load live project summary details from /api/v1/info."}
        </p>
      </Card>

      <PipelineStageList
        stages={info?.planned_architecture ?? []}
        isLoading={connectionState === "loading"}
      />
      </div>

      </details>
      <details className="fold"><summary>Libraries and technical roles</summary>
      <Card
        title="ML &amp; Graph Stack"
        subtitle="Core Python libraries powering preprocessing, graph modeling, and SHAP"
        action={
          <div className="flex items-center gap-1.5 text-xs text-ink-2">
            <PackageCheck className="h-3.5 w-3.5 text-[#557568]" />
            <span>Active Stack</span>
          </div>
        }
      >
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-3">
          {PLANNED_ML_STACK.map((lib) => (
            <div
              key={lib.name}
              className="border-t border-line py-3"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono text-xs font-semibold text-ink">
                  {lib.name}
                </span>
                <StatusBadge variant="success" label="Active" />
              </div>
              <p className="mt-1.5 text-xs text-ink-2">{lib.role}</p>
            </div>
          ))}
        </div>
      </Card>
      </details>
      </section>
    </div>
  );
}
