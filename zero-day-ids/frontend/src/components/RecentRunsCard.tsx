import { ArrowRight, Shield } from "lucide-react";
import { Link } from "react-router-dom";
import { Card } from "@/components/Card";
import { RunStatusBadge } from "@/components/SocBadges";
import { StatusBadge } from "@/components/StatusBadge";
import { ButtonLink } from "@/components/ui/Button";
import { EmptyState, ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import type { StructuredApiError } from "@/services/apiClient";
import type { DetectionRunSummary } from "@/types/detection";
import { formatDateTime } from "@/utils/formatters";

interface RecentRunsCardProps {
  runs: DetectionRunSummary[];
  totalRuns: number;
  loading: boolean;
  error: StructuredApiError | null;
  onRetry: () => void;
}

export function RecentRunsCard({
  runs,
  totalRuns,
  loading,
  error,
  onRetry,
}: RecentRunsCardProps) {
  return (
    <Card
      eyebrow="Inference Log"
      title="Recent Detection Runs"
      subtitle={
        totalRuns > 0
          ? `Showing latest ${runs.length} of ${totalRuns} persisted runs`
          : "Persisted inference executions"
      }
      action={
        <ButtonLink
          to="/detections"
          variant="secondary"
          size="sm"
          rightIcon={<ArrowRight className="h-3 w-3" />}
        >
          Detection Results
        </ButtonLink>
      }
      className="h-full"
    >
      {error && runs.length === 0 ? (
        <ErrorState
          title={error.errorCode ?? "DETECTION_RUNS_FAILED"}
          statusCode={error.statusCode}
          message={error.message}
          onRetry={onRetry}
        />
      ) : loading && runs.length === 0 ? (
        <div className="space-y-2.5">
          {[0, 1, 2, 3].map((idx) => (
            <Skeleton key={idx} className="h-20 rounded-panel" />
          ))}
        </div>
      ) : runs.length === 0 ? (
        <EmptyState
          icon={<Shield className="h-5 w-5" />}
          title="No detection runs executed yet"
          description="Execute Stage A or Stage B detection on an ingested graph to view run summaries here."
        />
      ) : (
        <div className="space-y-2.5">
          {error && (
            <ErrorState
              tone="warning"
              title="Refresh error"
              message={error.message}
              onRetry={onRetry}
            />
          )}

          {runs.map((run) => (
            <Link
              key={run.run_id}
              to={`/detections?run_id=${run.run_id}`}
              className="group block rounded-panel border border-line bg-surface-2 p-3.5 transition-all duration-150 ease-aegis hover:-translate-y-0.5 hover:border-line-strong hover:bg-surface hover:shadow-ambient"
            >
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span className="font-mono text-xs font-semibold text-ink group-hover:text-primary-700">
                    Run #{run.run_id}
                  </span>
                  <RunStatusBadge status={run.status} />
                  <StatusBadge
                    variant={
                      run.model.inference_mode === "stage_b" ? "violet" : "info"
                    }
                    label={
                      run.model.inference_mode === "stage_b" ? "Stage B" : "Stage A"
                    }
                  />
                </div>
                <span className="font-mono text-[11px] text-ink-3">
                  {formatDateTime(run.created_at)}
                </span>
              </div>

              <div className="mt-2 flex flex-wrap items-center justify-between gap-2 text-xs">
                <span className="font-medium text-ink">
                  {run.dataset_filename ?? `Dataset #${run.dataset_id}`}
                </span>
                <span className="font-mono text-[11px] text-ink-3">
                  exp:{run.model.experiment_id}
                  {run.model.model_version_id
                    ? ` · ${run.model.model_version_id}`
                    : ""}
                </span>
              </div>

              {run.summary ? (
                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-line/70 pt-2 font-mono text-[11px]">
                  <div className="flex flex-wrap gap-2.5">
                    <span className="text-ink-2">
                      {run.summary.total_flows} flows
                    </span>
                    <span className="font-medium text-success-600">
                      {run.summary.normal_count} normal
                    </span>
                    <span className="font-medium text-critical-600">
                      {run.summary.known_attack_count} known
                    </span>
                    <span className="font-medium text-primary-700">
                      {run.summary.unknown_count} unknown (unconfirmed)
                    </span>
                    {run.summary.novel_attack_count > 0 && (
                      <span className="font-medium text-violet-700">
                        {run.summary.novel_attack_count} novel
                      </span>
                    )}
                  </div>
                  <span className="text-ink-3">
                    Alerts:{" "}
                    <span className="font-semibold text-ink">
                      {run.alerts_generated_count ?? "—"}
                    </span>
                  </span>
                </div>
              ) : (
                <p className="mt-2 border-t border-line/70 pt-2 font-mono text-[11px] text-ink-3">
                  {run.error_code
                    ? `Error: ${run.error_code}`
                    : "Awaiting summary"}
                </p>
              )}
            </Link>
          ))}
        </div>
      )}
    </Card>
  );
}
