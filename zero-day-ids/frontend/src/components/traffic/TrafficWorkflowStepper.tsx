import { ArrowRight, Check } from "lucide-react";
import { Link } from "react-router-dom";
import type { TrafficDatasetResponse, TrafficGraphResponse } from "@/types/traffic";

interface TrafficWorkflowStepperProps {
  hasStagedOrUploadedFile: boolean;
  uploading: boolean;
  selectedDataset: TrafficDatasetResponse | null;
  isActivelyProcessing: boolean;
  buildingGraph: boolean;
  completedGraph: TrafficGraphResponse | null;
}

interface StepItem {
  id: string;
  label: string;
  detail: string;
  state: "completed" | "active" | "upcoming";
}

export function TrafficWorkflowStepper({
  hasStagedOrUploadedFile,
  uploading,
  selectedDataset,
  isActivelyProcessing,
  buildingGraph,
  completedGraph,
}: TrafficWorkflowStepperProps) {
  const isPreprocessed =
    selectedDataset?.status === "preprocessed" ||
    selectedDataset?.status === "graph_ready";

  const steps: StepItem[] = [
    {
      id: "upload",
      label: "Upload",
      detail: uploading ? "Uploading..." : "CSV, PCAP, PCAPNG",
      state:
        selectedDataset !== null
          ? "completed"
          : hasStagedOrUploadedFile || uploading
            ? "active"
            : "upcoming",
    },
    {
      id: "register",
      label: "Register",
      detail: selectedDataset
        ? `#${selectedDataset.id} selected`
        : "SHA-256 verified",
      state: selectedDataset !== null ? "completed" : "upcoming",
    },
    {
      id: "preprocess",
      label: "Preprocess",
      detail: isActivelyProcessing
        ? "Running..."
        : isPreprocessed
          ? "Canonical Parquet"
          : "Clean & normalize",
      state: isPreprocessed
        ? "completed"
        : isActivelyProcessing || selectedDataset !== null
          ? "active"
          : "upcoming",
    },
    {
      id: "graph",
      label: "Build Graph",
      detail: buildingGraph
        ? "Constructing..."
        : completedGraph
          ? `Graph #${completedGraph.graph_number} ready`
          : "Full or bounded",
      state: completedGraph
        ? "completed"
        : buildingGraph || isPreprocessed
          ? "active"
          : "upcoming",
    },
    {
      id: "detect",
      label: "Continue to Detection",
      detail: completedGraph ? "Ready for inference" : "Select completed graph",
      state: completedGraph ? "active" : "upcoming",
    },
  ];

  return (
    <nav
      aria-label="Traffic ingestion workflow"
      className="rounded-card border border-line bg-surface px-4 py-3 shadow-ambient"
    >
      <ol className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5">
        {steps.map((step, index) => {
          const isLast = index === steps.length - 1;
          const badgeStyle =
            step.state === "completed"
              ? "border-success-200 bg-success-50 text-success"
              : step.state === "active"
                ? "border-primary-200 bg-primary-50 text-primary"
                : "border-line bg-surface-2 text-ink-3";

          const content = (
            <div
              className={`flex items-center justify-between gap-2 rounded-panel border px-3 py-2 transition-all duration-150 ease-aegis ${
                step.state === "active"
                  ? "border-primary-200 bg-primary-50/60"
                  : step.state === "completed"
                    ? "border-success-200/80 bg-success-50/45"
                    : "border-transparent bg-surface-2"
              } ${
                isLast && completedGraph && selectedDataset
                  ? "hover:border-primary hover:bg-primary-50"
                  : ""
              }`}
            >
              <div className="flex min-w-0 items-center gap-2.5">
                <span
                  className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border font-mono text-[11px] font-semibold ${badgeStyle}`}
                >
                  {step.state === "completed" ? (
                    <Check className="h-3.5 w-3.5" />
                  ) : (
                    index + 1
                  )}
                </span>
                <div className="min-w-0">
                  <p className="truncate text-xs font-semibold text-ink">
                    {step.label}
                  </p>
                  <p className="truncate text-[11px] text-ink-2">
                    {step.detail}
                  </p>
                </div>
              </div>
              {isLast && completedGraph && selectedDataset && (
                <ArrowRight className="h-3.5 w-3.5 shrink-0 text-primary" />
              )}
            </div>
          );

          return (
            <li key={step.id}>
              {isLast && completedGraph && selectedDataset ? (
                <Link
                  to={`/detections?dataset_id=${selectedDataset.id}&graph_id=${completedGraph.id}`}
                  className="block"
                >
                  {content}
                </Link>
              ) : (
                content
              )}
            </li>
          );
        })}
      </ol>
    </nav>
  );
}
