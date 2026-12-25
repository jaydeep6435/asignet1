import { useState } from "react";
import {
  AlertTriangle,
  BarChart3,
  Info,
  Loader2,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { Card } from "@/components/Card";
import { ShortHash } from "@/components/SocBadges";
import { StatusBadge } from "@/components/StatusBadge";
import { Button } from "@/components/ui/Button";
import type { StructuredApiError } from "@/services/apiClient";
import type {
  DetectionRunSummary,
  GlobalExplanationJobStatusResponse,
  GlobalFlowExplanationResponse,
} from "@/types/detection";
import { formatDateTime } from "@/utils/formatters";

interface GlobalShapCardProps {
  selectedRun: DetectionRunSummary;
  globalExplanation: GlobalFlowExplanationResponse | null;
  globalJob?: GlobalExplanationJobStatusResponse | null;
  loading: boolean;
  error: StructuredApiError | null;
  onComputeGlobal: (forceRecompute?: boolean) => void;
}

export function GlobalShapCard({
  selectedRun,
  globalExplanation,
  globalJob = null,
  loading,
  error,
  onComputeGlobal,
}: GlobalShapCardProps) {
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  const isRunCompleted = selectedRun.status === "completed";
  const isJobActive =
    globalJob?.status === "queued" || globalJob?.status === "running";
  const isBusy = loading || isJobActive;
  const totalFlows = globalJob?.total_flows ?? 0;
  const completedFlows = globalJob?.completed_flows ?? 0;
  const progressPct =
    totalFlows > 0
      ? Math.min(100, Math.round((completedFlows / totalFlows) * 100))
      : 0;
  const features = globalExplanation?.features ?? [];
  const maxImp = features.reduce(
    (acc, f) =>
      Math.max(acc, f.covered_population_weighted_mean_abs_shap),
    0
  );
  const visibleFeatures = showAllFeatures ? features : features.slice(0, 12);

  return (
    <Card
      title={`Global SHAP Feature Importance — Run #${selectedRun.run_id}`}
      subtitle="Covered-population weighted mean |SHAP| across stratified flow samples"
      action={
        <div className="flex flex-wrap items-center gap-2">
          {globalJob && isJobActive && (
            <StatusBadge
              variant="warning"
              label={
                globalJob.status === "queued"
                  ? "Queued"
                  : `Running ${completedFlows}/${totalFlows}`
              }
            />
          )}
          {!isJobActive && globalJob?.status === "failed" && (
            <StatusBadge variant="error" label="Failed" />
          )}
          {!isJobActive && globalExplanation && (
            <StatusBadge
              variant={globalExplanation.cache.cache_hit ? "info" : "success"}
              label={
                globalExplanation.cache.cache_hit ? "Cache Hit" : "Completed"
              }
            />
          )}
          <Button
            variant="primary"
            size="sm"
            disabled={!isRunCompleted || isBusy}
            loading={isBusy}
            onClick={() => onComputeGlobal(Boolean(globalExplanation))}
          >
            {!isBusy &&
              (globalExplanation ? (
                <RefreshCw className="h-3.5 w-3.5" />
              ) : (
                <Sparkles className="h-3.5 w-3.5" />
              ))}
            {globalJob?.status === "queued"
              ? "Queued..."
              : globalJob?.status === "running"
                ? `Computing ${completedFlows}/${totalFlows}...`
                : isBusy
                  ? "Computing Global SHAP..."
                  : globalExplanation
                    ? "Recompute Global SHAP"
                    : "Compute Global SHAP"}
          </Button>
        </div>
      }
    >
      {!isRunCompleted ? (
        <div className="rounded-xl border border-dashed border-[#D9D5CB] bg-[#F7F6F1] p-6 text-center text-xs text-aegis-secondary">
          Global SHAP explanations are only available for completed detection
          runs (current status:{" "}
          <span className="font-mono font-semibold text-aegis-ink">
            {selectedRun.status}
          </span>
          ).
        </div>
      ) : (
        <div className="space-y-4 text-xs">
          {isBusy && (
            <div className="rounded-xl border border-aegis-border bg-[#F7F6F1] px-4 py-4 text-xs text-aegis-secondary">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div className="flex items-center font-medium text-[#263C33]">
                  <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#53645A]" />
                  {globalJob?.status === "queued"
                    ? "Global SHAP job queued on CPU worker..."
                    : globalJob?.status === "running"
                      ? `Computing stratified KernelSHAP: ${completedFlows} / ${totalFlows} flows explained`
                      : "Checking cached summary or submitting global SHAP job..."}
                </div>
                {globalJob && totalFlows > 0 && (
                  <span className="font-mono text-[11px] font-semibold text-[#53645A]">
                    {completedFlows} / {totalFlows} ({progressPct}%)
                  </span>
                )}
              </div>
              {globalJob && (
                <div className="mt-2.5 h-2 w-full overflow-hidden rounded-full bg-[#E4DFD3]">
                  <div
                    className="h-full rounded-full bg-[#303B32] transition-all duration-300"
                    style={{ width: `${progressPct}%` }}
                  />
                </div>
              )}
              {globalJob && (
                <p className="mt-2 font-mono text-[10px] text-[#6A766E]">
                  Job {globalJob.job_id.slice(0, 12)} · Status: {globalJob.status} · Safe to refresh browser without losing progress
                </p>
              )}
            </div>
          )}

          {error && (
            <div
              role="alert"
              className="rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] p-3.5 text-xs text-[#8F504B]"
            >
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
                <div className="min-w-0 flex-1 space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold text-[#7F1D2E]">
                      Global Explanation Unavailable
                    </span>
                    {error.errorCode && (
                      <span className="rounded-full border border-[#DFC4C0] bg-white px-2 py-0.5 font-mono text-[10px] font-semibold text-[#8F504B]">
                        {error.errorCode}
                      </span>
                    )}
                    {error.statusCode !== null && (
                      <span className="font-mono text-[10px] text-[#8F504B]">
                        HTTP {error.statusCode}
                      </span>
                    )}
                  </div>
                  <p className="break-words text-[#7F2333]">
                    {error.message}
                  </p>
                </div>
              </div>
            </div>
          )}

          {!loading && !globalExplanation && !error && (
            <div className="aegis-glass-inset flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#557568]/30 px-4 py-10 text-center">
              <div className="aegis-glass-chip flex h-10 w-10 items-center justify-center rounded-full text-[#557568]">
                <BarChart3 className="h-5 w-5" />
              </div>
              <p className="mt-3 text-sm font-medium text-[#263C33]">
                No Cached Global SHAP Summary Yet
              </p>
              <p className="mt-1 max-w-md text-xs text-[#4B5951]">
                Click{" "}
                <span className="font-semibold text-[#263C33]">
                  Compute Global SHAP
                </span>{" "}
                (requires the matching model to be loaded) to aggregate
                stratified flow explanations for Run #{selectedRun.run_id}.
              </p>
            </div>
          )}

          {globalExplanation && (
            <>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
                <div className="aegis-glass-card aegis-glass-emerald rounded-2xl p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                    Population Coverage
                  </p>
                  <p className="mt-1 font-mono font-semibold text-[#263C33]">
                    {(
                      globalExplanation.coverage
                        .represented_population_coverage * 100
                    ).toFixed(1)}
                    % ({globalExplanation.coverage.coverage_status})
                  </p>
                </div>
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                    Explained / Total
                  </p>
                  <p className="mt-1 font-mono font-semibold tabular-nums text-[#263C33]">
                    {globalExplanation.coverage.explained_flows} /{" "}
                    {globalExplanation.coverage.total_population_flows}
                  </p>
                </div>
                <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                    Cache Reused / New
                  </p>
                  <p className="mt-1 font-mono font-semibold tabular-nums text-[#263C33]">
                    {globalExplanation.coverage.reused_local_cache_count} /{" "}
                    {globalExplanation.coverage.newly_computed_count}
                  </p>
                </div>
                <div className="aegis-glass-card aegis-glass-champagne rounded-2xl p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#6B5733]">
                    Oversized Excluded
                  </p>
                  <p className="mt-1 font-mono font-semibold tabular-nums text-[#6B5733]">
                    {globalExplanation.coverage.oversized_subgraph_excluded_count}{" "}
                    (
                    {(
                      globalExplanation.coverage
                        .oversized_subgraph_excluded_rate * 100
                    ).toFixed(1)}
                    %)
                  </p>
                </div>
                <div className="rounded-xl border border-aegis-border bg-[#F7F6F1] p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                    Target / Strategy
                  </p>
                  <p className="mt-1 font-mono text-aegis-ink">
                    {globalExplanation.requested_target_mode} ·{" "}
                    {globalExplanation.sampling_strategy}
                  </p>
                </div>
                <div className="rounded-xl border border-aegis-border bg-[#F7F6F1] p-3">
                  <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                    Model / Digest
                  </p>
                  <div className="mt-1 flex items-center gap-1.5 font-mono text-aegis-ink">
                    <span className="truncate">
                      {globalExplanation.model.experiment_id}
                    </span>
                    <ShortHash value={globalExplanation.cache.payload_sha256} />
                  </div>
                </div>
              </div>

              <div className="space-y-2.5">
                <p className="font-semibold text-aegis-ink">
                  Top Features (Covered-Population Weighted Mean |SHAP|)
                </p>
                <div className="space-y-2 rounded-xl border border-aegis-border bg-[#F7F6F1] p-3.5">
                  {visibleFeatures.map((feat) => {
                    const widthPct =
                      maxImp > 0
                        ? (feat.covered_population_weighted_mean_abs_shap /
                            maxImp) *
                          100
                        : 0;
                    return (
                      <div
                        key={feat.feature_index}
                        className="grid grid-cols-12 items-center gap-2 text-[11px]"
                      >
                        <div className="col-span-5 truncate sm:col-span-4">
                          <span className="mr-1.5 font-mono text-aegis-muted">
                            #{feat.rank}
                          </span>
                          <span className="font-medium text-aegis-ink">
                            {feat.display_name}
                          </span>
                          <span className="ml-1.5 font-mono text-[10px] text-aegis-muted">
                            [{feat.group}]
                          </span>
                        </div>
                        <div className="col-span-4 sm:col-span-5">
                          <div className="h-2.5 w-full overflow-hidden rounded-full bg-[#EAE8E0]">
                            <div
                              className="h-full rounded-full bg-[#53645A] transition-all duration-200"
                              style={{ width: `${Math.min(100, widthPct)}%` }}
                            />
                          </div>
                        </div>
                        <div className="col-span-3 text-right font-mono font-medium tabular-nums text-aegis-ink">
                          {feat.covered_population_weighted_mean_abs_shap.toFixed(
                            5
                          )}{" "}
                          <span className="text-[10px] text-aegis-muted">
                            ({(feat.importance_share * 100).toFixed(1)}%)
                          </span>
                        </div>
                      </div>
                    );
                  })}

                  {features.length > 12 && (
                    <button
                      type="button"
                      onClick={() => setShowAllFeatures((v) => !v)}
                      className="aegis-btn-base aegis-btn-pearl mt-2 inline-flex items-center rounded-[16px] px-3 py-1 text-[11px] font-medium"
                    >
                      {showAllFeatures
                        ? "Show top 12 features"
                        : `Show all ${features.length} features`}
                    </button>
                  )}
                </div>
              </div>

              {globalExplanation.groups.length > 0 && (
                <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
                  {globalExplanation.groups.map((grp) => (
                    <div
                      key={grp.group}
                      className="rounded-xl border border-aegis-border bg-[#F7F6F1] p-3"
                    >
                      <div className="flex items-center justify-between">
                        <span className="font-mono font-semibold text-aegis-ink">
                          {grp.group}
                        </span>
                        <span className="font-mono text-[11px] font-semibold text-[#303B32]">
                          {(grp.feature_magnitude_sum_share * 100).toFixed(1)}%
                        </span>
                      </div>
                      <p className="mt-1 font-mono text-[10px] text-aegis-muted">
                        {grp.feature_count} features · net share{" "}
                        {(grp.net_group_importance_share * 100).toFixed(1)}%
                      </p>
                    </div>
                  ))}
                </div>
              )}

              {globalExplanation.limitations.length > 0 && (
                <div className="flex items-start gap-2 rounded-xl border border-aegis-border bg-[#F7F6F1] p-3.5 text-[11px] text-aegis-secondary">
                  <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-aegis-muted" />
                  <div>
                    <p className="font-semibold text-aegis-ink">
                      Methodological Notes:
                    </p>
                    <ul className="mt-1 list-disc space-y-0.5 pl-4">
                      {globalExplanation.limitations.map((note, idx) => (
                        <li key={idx}>{note}</li>
                      ))}
                    </ul>
                  </div>
                </div>
              )}

              <p className="font-mono text-[10px] text-aegis-muted">
                Computed {formatDateTime(globalExplanation.cache.computed_at)} ·
                nsamples={globalExplanation.nsamples} · duration=
                {globalExplanation.duration_ms.toFixed(1)} ms
              </p>
            </>
          )}
        </div>
      )}
    </Card>
  );
}
