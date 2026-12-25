import { CheckCircle2, Cpu, Layers, RefreshCw, ShieldCheck } from "lucide-react";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";
import { Button, ButtonLink } from "@/components/ui/Button";
import { ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
import type { DashboardSectionState } from "@/hooks/useDashboardData";
import type { BaselineExperimentListResponse } from "@/types/model";
import { formatDateTime } from "@/utils/formatters";

interface ActiveModelCardProps {
  backendStatus: BackendStatusResult;
  experiments: DashboardSectionState<BaselineExperimentListResponse | null>;
  onRetryExperiments: () => void;
}

export function ActiveModelCard({
  backendStatus,
  experiments,
  onRetryExperiments,
}: ActiveModelCardProps) {
  const {
    modelStatus,
    modelStatusLoading,
    modelStatusError,
    modelAvailabilityState,
    refreshModelStatus,
  } = backendStatus;

  const validExperiments =
    experiments.data?.experiments.filter((exp) => exp.has_valid_manifest) ?? [];

  const renderAvailabilityBadge = () => {
    switch (modelAvailabilityState) {
      case "loading":
        return <StatusBadge variant="info" label="Checking Model..." dot />;
      case "loaded_stage_a":
        return <StatusBadge variant="success" label="Loaded · Stage A" dot />;
      case "loaded_stage_b":
        return <StatusBadge variant="violet" label="Loaded · Stage B" dot />;
      case "unloaded":
        return <StatusBadge variant="neutral" label="Unloaded (Standby)" />;
      case "unavailable":
        return <StatusBadge variant="error" label="Status Unavailable" dot />;
    }
  };

  return (
    <Card
      eyebrow="Runtime Bundle"
      title="Active Model & Inference State"
      subtitle="Live model bundle and calibration status"
      action={
        <div className="flex flex-wrap items-center gap-2">
          {renderAvailabilityBadge()}
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void refreshModelStatus()}
            disabled={modelStatusLoading}
            title="Refresh active runtime model status"
            leftIcon={
              <RefreshCw
                className={`h-3 w-3 ${modelStatusLoading ? "animate-spin" : ""}`}
              />
            }
          >
            Refresh
          </Button>
        </div>
      }
      className="h-full"
    >
      {modelAvailabilityState === "loading" ? (
        <div className="space-y-3">
          <Skeleton className="h-14 rounded-panel" />
          <div className="grid grid-cols-2 gap-3">
            <Skeleton className="h-16 rounded-panel" />
            <Skeleton className="h-16 rounded-panel" />
          </div>
          <Skeleton className="h-12 rounded-panel" />
        </div>
      ) : modelAvailabilityState === "unavailable" || !modelStatus ? (
        <ErrorState
          title={modelStatusError?.errorCode ?? "MODEL_STATUS_UNAVAILABLE"}
          statusCode={modelStatusError?.statusCode}
          message={
            modelStatusError?.message ??
            "Unable to query active model status from the backend."
          }
          onRetry={() => void refreshModelStatus()}
          retryLabel="Retry Model Status"
        />
      ) : modelAvailabilityState === "unloaded" ? (
        <div className="space-y-4 text-xs">
          <div className="aegis-glass-inset flex items-start gap-3 rounded-2xl p-4 text-ink">
            <div className="flex h-8 w-8 shrink-0 items-center justify-center rounded-control border border-warning-200 bg-warning-50 text-warning-600">
              <Cpu className="h-4 w-4" />
            </div>
            <div className="min-w-0 flex-1">
              <p className="font-semibold text-ink">
                No runtime model bundle currently loaded
              </p>
              <p className="mt-1 leading-relaxed text-ink-2">
                The backend is online in standby mode (unloaded is normal prior to
                activation). Persisted detection runs and alerts remain queryable.
              </p>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Available Trained Bundles
              </span>
              {experiments.loading ? (
                <Skeleton className="mt-2 h-6 w-20" />
              ) : experiments.error ? (
                <div className="mt-1.5 space-y-1">
                  <p className="text-critical-600">{experiments.error.message}</p>
                  <Button
                    variant="link"
                    size="sm"
                    onClick={onRetryExperiments}
                  >
                    Retry
                  </Button>
                </div>
              ) : (
                <>
                  <p className="mt-1 font-mono text-lg font-semibold text-ink">
                    {validExperiments.length} verified{" "}
                    <span className="text-xs font-normal text-ink-3">
                      / {experiments.data?.total ?? 0} total
                    </span>
                  </p>
                  {validExperiments.length > 0 && (
                    <p className="mt-1 truncate font-mono text-[11px] text-ink-2">
                      Latest: {validExperiments[0].experiment_id}
                    </p>
                  )}
                </>
              )}
            </div>

            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Activation Action
              </span>
              <p className="mt-1 font-mono text-sm font-semibold text-ink">
                status: unloaded
              </p>
              <div className="mt-2">
                <ButtonLink to="/detections" variant="subtle" size="sm">
                  Load in Detection Results
                </ButtonLink>
              </div>
            </div>
          </div>
        </div>
      ) : (
        <div className="space-y-4 text-xs">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="aegis-glass-card aegis-glass-emerald rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Active Experiment
              </span>
              <p className="mt-1 font-mono text-sm font-semibold text-ink">
                {modelStatus.experiment_id ?? "—"}
              </p>
              <p className="mt-0.5 truncate text-[11px] text-ink-2">
                {modelStatus.experiment_name ?? "Baseline experiment"}
              </p>
            </div>

            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Version &amp; Lineage
              </span>
              <p className="mt-1 font-mono text-sm font-semibold text-ink">
                {modelStatus.active_version_id ?? "baseline"}
              </p>
              <p className="mt-0.5 truncate font-mono text-[11px] text-ink-2">
                Lineage: {modelStatus.lineage_id ?? "baseline (Stage A)"}
              </p>
            </div>

            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Inference Mode &amp; Calibration
              </span>
              <p className="mt-1 font-mono font-semibold text-ink">
                {modelStatus.inference_mode === "stage_b"
                  ? "stage_b (Adapted)"
                  : "stage_a (Zero-Day Discovery)"}
              </p>
              <p className="mt-0.5 font-mono text-[11px] text-ink-2">
                Threshold:{" "}
                {modelStatus.threshold !== null
                  ? modelStatus.threshold.toFixed(6)
                  : "—"}{" "}
                · {modelStatus.zero_day_protocol ?? "—"}
              </p>
            </div>

            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3.5">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Integrity &amp; Class Coverage
              </span>
              <div className="mt-1 flex items-center gap-1.5 text-ink">
                {modelStatus.checksums_verified ? (
                  <ShieldCheck className="h-3.5 w-3.5 text-success" />
                ) : (
                  <CheckCircle2 className="h-3.5 w-3.5 text-warning" />
                )}
                <span>
                  Checksums:{" "}
                  <span className="font-mono font-semibold">
                    {modelStatus.checksums_verified ? "Verified" : "Unverified"}
                  </span>
                </span>
              </div>
              <p className="mt-0.5 font-mono text-[11px] text-ink-2">
                Known: {modelStatus.known_classes.length} · Novel:{" "}
                {modelStatus.novel_classes.length} · Normal:{" "}
                {modelStatus.normal_classes.length}
              </p>
            </div>
          </div>

          <div className="aegis-glass-inset flex flex-wrap items-center justify-between gap-2 rounded-2xl px-3.5 py-2.5 text-[11px] text-ink-2">
            <span className="inline-flex items-center gap-1.5 font-mono text-ink">
              <Layers className="h-3.5 w-3.5 text-primary" />
              Checkpoint: {modelStatus.checkpoint_filename ?? "—"}
            </span>
            <span className="font-mono text-ink-3">
              Loaded: {formatDateTime(modelStatus.loaded_at)}
            </span>
          </div>
        </div>
      )}
    </Card>
  );
}
