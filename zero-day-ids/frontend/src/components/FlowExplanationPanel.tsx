import { useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Loader2,
  RefreshCw,
  Sparkles,
  X,
} from "lucide-react";
import { Card } from "@/components/Card";
import { CategoryBadge, ShortHash } from "@/components/SocBadges";
import { StatusBadge } from "@/components/StatusBadge";
import { Button } from "@/components/ui/Button";
import type { StructuredApiError } from "@/services/apiClient";
import type {
  FlowExplanationResponse,
  FlowPredictionItem,
} from "@/types/detection";
import { formatDateTime } from "@/utils/formatters";

interface FlowExplanationPanelProps {
  runId: number;
  selectedFlow: FlowPredictionItem;
  explanation: FlowExplanationResponse | null;
  loading: boolean;
  error: StructuredApiError | null;
  onCompute: (forceRecompute?: boolean) => void;
  onClose: () => void;
}

export function FlowExplanationPanel({
  runId,
  selectedFlow,
  explanation,
  loading,
  error,
  onCompute,
  onClose,
}: FlowExplanationPanelProps) {
  const [showAllFeatures, setShowAllFeatures] = useState(false);

  const attributions = explanation?.attributions ?? [];
  const maxAbs = attributions.reduce(
    (acc, item) => Math.max(acc, Math.abs(item.shap_value)),
    0
  );
  const visibleAttributions = showAllFeatures
    ? attributions
    : attributions.slice(0, 12);

  const isSubgraphTooLarge =
    error?.errorCode === "EXPLANATION_SUBGRAPH_TOO_LARGE";
  const canCompute = Boolean(explanation) || !isSubgraphTooLarge;

  return (
    <Card
      title={`Local SHAP Explanation — Flow #${selectedFlow.flow_id} (Run #${runId})`}
      subtitle={`${selectedFlow.src_ip}:${selectedFlow.src_port} → ${selectedFlow.dst_ip}:${selectedFlow.dst_port} (${selectedFlow.protocol})`}
      action={
        <div className="flex flex-wrap items-center gap-2">
          <CategoryBadge category={selectedFlow.category} />
          {explanation ? (
            <StatusBadge
              variant={explanation.cache.cache_hit ? "info" : "success"}
              label={explanation.cache.cache_hit ? "Cache Hit" : "Computed"}
            />
          ) : (
            !loading &&
            !error && <StatusBadge variant="neutral" label="Not Cached" />
          )}
          {canCompute && (
            <Button
              variant="primary"
              size="sm"
              disabled={loading}
              loading={loading}
              onClick={() => onCompute(Boolean(explanation))}
            >
              {!loading &&
                (explanation ? (
                  <RefreshCw className="h-3 w-3" />
                ) : (
                  <Sparkles className="h-3 w-3" />
                ))}
              {loading
                ? "Explaining..."
                : explanation
                  ? "Recompute"
                  : "Compute SHAP"}
            </Button>
          )}
          <Button
            variant="icon"
            size="sm"
            onClick={onClose}
            aria-label="Close local explanation"
          >
            <X className="h-3.5 w-3.5" />
          </Button>
        </div>
      }
    >
      {loading && !explanation && (
        <div className="flex items-center justify-center rounded-xl border border-aegis-border bg-[#F7F6F1] py-8 text-xs text-aegis-secondary">
          <Loader2 className="mr-2 h-4 w-4 animate-spin text-[#53645A]" />
          Checking cache / computing faithful L-hop KernelSHAP attributions...
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="mb-4 rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] p-3.5 text-xs text-[#8F504B]"
        >
          <div className="flex items-start gap-2.5">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
            <div className="min-w-0 flex-1 space-y-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-semibold text-[#7F1D2E]">
                  {isSubgraphTooLarge
                    ? "Subgraph Exceeds Faithful Explanation Limit"
                    : "Local Explanation Unavailable"}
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
              {isSubgraphTooLarge ? (
                <div className="space-y-1 text-[#7F2333]">
                  <p>
                    This flow&apos;s complete L-hop computational neighborhood
                    exceeds the current faithful explanation limit. Truncated
                    approximations are intentionally disabled because they can
                    diverge from the full-graph prediction.
                  </p>
                  <p className="font-mono text-[11px] text-[#8F504B]">
                    {error.message}
                  </p>
                </div>
              ) : (
                <p className="break-words text-[#7F2333]">{error.message}</p>
              )}
            </div>
          </div>
        </div>
      )}

      {!loading && !explanation && !error && (
        <div className="rounded-xl border border-dashed border-[#D9D5CB] bg-[#F7F6F1] p-6 text-center text-xs text-aegis-secondary">
          <p className="font-semibold text-[#263C33]">
            No cached SHAP explanation exists for Flow #{selectedFlow.flow_id}{" "}
            (Run #{runId}).
          </p>
          <p className="mt-1">
            Click{" "}
            <span className="font-semibold text-[#303B32]">Compute SHAP</span>{" "}
            above (requires the matching model to be loaded) to request local
            feature attributions.
          </p>
        </div>
      )}

      {explanation && (
        <div className="space-y-4 text-xs">
          <div className="grid grid-cols-2 gap-3 sm:grid-cols-3 lg:grid-cols-6">
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Predicted Class
              </p>
              <p className="mt-1 font-mono font-semibold text-[#263C33]">
                {explanation.category === "UNKNOWN"
                  ? "None (UNKNOWN)"
                  : (explanation.predicted_class ?? "—")}
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Explained Target
              </p>
              <p className="mt-1 font-mono text-[#263C33]">
                {explanation.explained_target}
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Base → Score
              </p>
              <p className="mt-1 font-mono font-semibold tabular-nums text-[#263C33]">
                {explanation.base_value.toFixed(4)} →{" "}
                {explanation.explained_score.toFixed(4)}
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-emerald rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Subgraph Parity
              </p>
              <p className="mt-1 flex items-center gap-1 font-mono font-semibold text-[#263C33]">
                <CheckCircle2 className="h-3.5 w-3.5 shrink-0 text-[#557568]" />
                {explanation.parity.passed ? "Verified" : "Failed"} (
                {explanation.subgraph_nodes}n / {explanation.subgraph_edges}e)
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Background
              </p>
              <p className="mt-1 font-mono text-[#4B5951]">
                {explanation.background_mode} (n=
                {explanation.background_sample_count})
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-3">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Cache / Model
              </p>
              <div className="mt-1 flex items-center gap-1.5 font-mono text-[#263C33]">
                <span className="truncate">{explanation.model.experiment_id}</span>
                <ShortHash value={explanation.cache.payload_sha256} />
              </div>
            </div>
          </div>

          <div className="space-y-2.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <p className="font-semibold text-[#263C33]">
                Feature Contributions (SHAP values sorted by |SHAP|)
              </p>
              <div className="flex items-center gap-3 text-[11px] text-[#4B5951]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#557568]" />
                  Positive (+ pushes score up)
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-sm bg-[#986D70]" />
                  Negative (− pushes score down)
                </span>
              </div>
            </div>

            <div className="aegis-glass-inset space-y-2 rounded-2xl p-4">
              {visibleAttributions.map((attr) => {
                const ratio =
                  maxAbs > 0 ? (Math.abs(attr.shap_value) / maxAbs) * 100 : 0;
                const isPos = attr.shap_value >= 0;
                return (
                  <div
                    key={attr.feature_index}
                    className="grid grid-cols-12 items-center gap-2 text-[11px]"
                  >
                    <div className="col-span-5 truncate sm:col-span-4">
                      <span className="font-medium text-[#263C33]">
                        {attr.display_name}
                      </span>
                      <span className="ml-1.5 font-mono text-[10px] text-[#6A766E]">
                        [{attr.group}]
                      </span>
                    </div>
                    <div className="col-span-4 flex items-center sm:col-span-5">
                      <div className="flex h-3.5 w-full items-center rounded-full bg-[#263C33]/10">
                        <div className="flex w-1/2 justify-end pr-0.5">
                          {!isPos && (
                            <div
                              className="h-2.5 rounded-l-full bg-[#986D70] transition-all duration-200"
                              style={{ width: `${Math.min(100, ratio)}%` }}
                            />
                          )}
                        </div>
                        <div className="h-3.5 w-px bg-[#263C33]/20" />
                        <div className="flex w-1/2 justify-start pl-0.5">
                          {isPos && (
                            <div
                              className="h-2.5 rounded-r-full bg-[#557568] transition-all duration-200"
                              style={{ width: `${Math.min(100, ratio)}%` }}
                            />
                          )}
                        </div>
                      </div>
                    </div>
                    <div
                      className={`col-span-3 text-right font-mono font-semibold tabular-nums ${
                        isPos ? "text-[#557568]" : "text-[#986D70]"
                      }`}
                    >
                      {isPos ? "+" : ""}
                      {attr.shap_value.toFixed(5)}
                    </div>
                  </div>
                );
              })}

              {attributions.length > 12 && (
                <button
                  type="button"
                  onClick={() => setShowAllFeatures((v) => !v)}
                  className="aegis-btn-base aegis-btn-pearl mt-2 inline-flex items-center rounded-[16px] px-3 py-1 text-[11px] font-medium"
                >
                  {showAllFeatures
                    ? "Show top 12 features"
                    : `Show all ${attributions.length} features`}
                </button>
              )}
            </div>
          </div>

          <p className="font-mono text-[10px] text-aegis-muted">
            Computed {formatDateTime(explanation.cache.computed_at)} · nsamples=
            {explanation.nsamples} · reconstruction_error=
            {explanation.reconstruction_error.toExponential(2)} · duration=
            {explanation.duration_ms.toFixed(1)} ms
          </p>
        </div>
      )}
    </Card>
  );
}
