import { Select } from "@/components/ui/Select";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  RefreshCw,
  Sparkles,
} from "lucide-react";
import { Card } from "@/components/Card";
import { CategoryBadge } from "@/components/SocBadges";
import { Button } from "@/components/ui/Button";
import { Skeleton } from "@/components/ui/Skeleton";
import type { StructuredApiError } from "@/services/apiClient";
import type {
  DetectionPredictionsQueryParams,
  DetectionRunSummary,
  FlowPredictionItem,
  FlowPredictionPage,
  PredictionCategoryType,
  PredictionSortField,
  SortOrder,
} from "@/types/detection";
import { formatEpochSeconds } from "@/utils/formatters";

interface RunPredictionsCardProps {
  selectedRun: DetectionRunSummary;
  predictions: FlowPredictionPage | null;
  loading: boolean;
  error: StructuredApiError | null;
  filters: DetectionPredictionsQueryParams;
  onFiltersChange: (next: DetectionPredictionsQueryParams) => void;
  onRetry: () => void;
  selectedExplainFlowId?: number | null;
  explainingFlowId?: number | null;
  onExplainFlow?: (flow: FlowPredictionItem) => void;
}

export function RunPredictionsCard({
  selectedRun,
  predictions,
  loading,
  error,
  filters,
  onFiltersChange,
  onRetry,
  selectedExplainFlowId,
  explainingFlowId,
  onExplainFlow,
}: RunPredictionsCardProps) {
  const limit = filters.limit ?? 25;
  const offset = filters.offset ?? 0;

  const handleCategoryChange = (value: string) => {
    onFiltersChange({
      ...filters,
      category: value ? (value as PredictionCategoryType) : undefined,
      offset: 0,
    });
  };

  const handleSortByChange = (value: string) => {
    onFiltersChange({
      ...filters,
      sort_by: (value || "flow_id") as PredictionSortField,
      offset: 0,
    });
  };

  const handleSortOrderChange = (value: string) => {
    onFiltersChange({
      ...filters,
      sort_order: (value || "asc") as SortOrder,
      offset: 0,
    });
  };

  const handleLimitChange = (value: number) => {
    onFiltersChange({
      ...filters,
      limit: value,
      offset: 0,
    });
  };

  return (
    <Card
      title={`Flow Predictions — Detection Run #${selectedRun.run_id}`}
      subtitle="Inspect persisted flow-level classification outputs. UNKNOWN predictions are unconfirmed anomaly candidates rejected by the threshold, not confirmed attacks."
      action={
        <Button
          variant="secondary"
          size="sm"
          onClick={onRetry}
          disabled={loading || selectedRun.status !== "completed"}
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          Reload Predictions
        </Button>
      }
    >
      {selectedRun.status !== "completed" ? (
        <div className="rounded-xl border border-dashed border-[#D9D5CB] bg-[#F7F6F1] px-4 py-8 text-center text-xs text-aegis-secondary">
          Predictions are only available after a detection run completes successfully (current status:{" "}
          <span className="font-mono font-semibold text-aegis-ink">{selectedRun.status}</span>).
        </div>
      ) : (
        <div className="space-y-4">
          <div className="grid grid-cols-1 gap-3 pb-2 sm:grid-cols-2 lg:grid-cols-5">
            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Prediction Category
              </span>
              <Select
                value={filters.category ?? ""}
                onChange={(value) => handleCategoryChange(value)}
                ariaLabel="Prediction category"
                options={[
                  { value: "", label: "All Categories" },
                  { value: "NORMAL", label: "NORMAL" },
                  { value: "KNOWN_ATTACK", label: "KNOWN_ATTACK" },
                  { value: "UNKNOWN", label: "UNKNOWN (Unconfirmed Candidate)" },
                  { value: "NOVEL_ATTACK", label: "NOVEL_ATTACK" }
                ]}
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Predicted Class
              </span>
              <input
                type="text"
                value={filters.predicted_class ?? ""}
                onChange={(e) =>
                  onFiltersChange({
                    ...filters,
                    predicted_class: e.target.value,
                    offset: 0,
                  })
                }
                placeholder="e.g. DDoS"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Sort By
              </span>
              <Select
                value={filters.sort_by ?? "flow_id"}
                onChange={(value) => handleSortByChange(value)}
                ariaLabel="Sort by"
                options={[
                  { value: "flow_id", label: "Flow ID" },
                  { value: "max_similarity", label: "Max Similarity" },
                  { value: "flow_start_ts", label: "Flow Start Time" }
                ]}
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Order
              </span>
              <Select
                value={filters.sort_order ?? "asc"}
                onChange={(value) => handleSortOrderChange(value)}
                ariaLabel="Order"
                options={[
                  { value: "asc", label: "Ascending" },
                  { value: "desc", label: "Descending" }
                ]}
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Rows Per Page
              </span>
              <Select
                value={String(limit)}
                onChange={(value) => handleLimitChange(Number(value))}
                ariaLabel="Rows per page"
                options={[
                  { value: "25", label: "25" },
                  { value: "50", label: "50" },
                  { value: "100", label: "100" }
                ]}
              />
            </label>
          </div>

          {error && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] px-4 py-3 text-xs text-[#8F504B]">
              <div className="flex items-start gap-2.5">
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
                <div>
                  <p className="font-semibold">
                    {error.errorCode ?? "PREDICTIONS_LOAD_FAILED"}
                    {error.statusCode ? ` (HTTP ${error.statusCode})` : ""}
                  </p>
                  <p className="mt-0.5 text-[#7F2333]">{error.message}</p>
                </div>
              </div>
              <Button variant="danger" size="sm" onClick={onRetry}>
                Retry
              </Button>
            </div>
          )}

          {loading ? (
            <div className="space-y-2 py-2">
              {[0, 1, 2, 3].map((idx) => (
                <Skeleton key={idx} className="h-11 rounded-xl" />
              ))}
            </div>
          ) : !predictions || predictions.items.length === 0 ? (
            <div className="aegis-glass-inset rounded-2xl border border-dashed border-[#557568]/30 px-4 py-8 text-center text-xs text-ink-2">
              No flow predictions match the active filters for Run #{selectedRun.run_id}.
            </div>
          ) : (
            <>
              <div className="aegis-glass-inset overflow-x-auto rounded-2xl">
                <table className="min-w-full divide-y divide-line/60 text-left text-xs">
                  <thead className="bg-[#F7F5EF]/60 text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                    <tr>
                      <th className="px-3.5 py-2.5">Flow / Edge</th>
                      <th className="px-3.5 py-2.5">Endpoints</th>
                      <th className="px-3.5 py-2.5">Proto</th>
                      <th className="px-3.5 py-2.5">Flow Start</th>
                      <th className="px-3.5 py-2.5">Category</th>
                      <th className="px-3.5 py-2.5">Predicted Class</th>
                      <th className="px-3.5 py-2.5 text-right">Max Sim</th>
                      <th className="px-3.5 py-2.5 text-right">Threshold</th>
                      <th
                        className="px-3.5 py-2.5 text-right"
                        title="Signed difference (max_similarity - threshold); used only as a model heuristic."
                      >
                        Margin
                      </th>
                      {onExplainFlow && (
                        <th className="px-3.5 py-2.5 text-right">Explain</th>
                      )}
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-line/45 bg-transparent">
                    {predictions.items.map((item) => {
                      const signedDiff = item.max_similarity - item.threshold;
                      const isExplainSelected =
                        selectedExplainFlowId === item.flow_id;
                      const isExplainBusy = explainingFlowId === item.flow_id;
                      return (
                        <tr
                          key={`${item.flow_id}-${item.edge_id}`}
                          className={`transition-colors ${
                            isExplainSelected
                              ? "bg-[#DCE3DA]/55"
                              : "hover:bg-[#F7F5EF]/60"
                          }`}
                        >
                          <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-aegis-ink">
                            #{item.flow_id}
                            <span className="ml-1.5 text-[11px] text-aegis-muted">
                              (edge {item.edge_id})
                            </span>
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-aegis-secondary">
                            {item.src_ip}:{item.src_port} → {item.dst_ip}:{item.dst_port}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-aegis-muted">
                            {item.protocol}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 font-mono text-[11px] text-aegis-muted">
                            {formatEpochSeconds(item.flow_start_ts)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5">
                            <CategoryBadge category={item.category} />
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5">
                            {item.category === "UNKNOWN" ? (
                              <span className="text-[#53645A]">
                                None (Unconfirmed Candidate)
                              </span>
                            ) : (
                              <span className="font-mono font-medium text-aegis-ink">
                                {item.predicted_class ?? "—"}
                              </span>
                            )}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right font-mono tabular-nums text-aegis-ink">
                            {item.max_similarity.toFixed(4)}
                          </td>
                          <td className="whitespace-nowrap px-3.5 py-2.5 text-right font-mono tabular-nums text-aegis-muted">
                            {item.threshold.toFixed(4)}
                          </td>
                          <td
                            className={`whitespace-nowrap px-3.5 py-2.5 text-right font-mono font-medium tabular-nums ${
                              signedDiff >= 0 ? "text-[#456451]" : "text-[#53645A]"
                            }`}
                          >
                            {signedDiff >= 0 ? "+" : ""}
                            {signedDiff.toFixed(4)}
                          </td>
                          {onExplainFlow && (
                            <td className="whitespace-nowrap px-3.5 py-2.5 text-right">
                              <Button
                                variant={isExplainSelected ? "primary" : "secondary"}
                                size="sm"
                                disabled={isExplainBusy}
                                onClick={() => onExplainFlow(item)}
                              >
                                <Sparkles className="h-3 w-3" />
                                {isExplainBusy ? "Loading..." : "Explain"}
                              </Button>
                            </td>
                          )}
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>

              <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-aegis-secondary">
                <p>
                  Showing{" "}
                  <span className="font-mono font-semibold text-aegis-ink">
                    {offset + 1}–{offset + predictions.items.length}
                  </span>{" "}
                  of{" "}
                  <span className="font-mono font-semibold text-aegis-ink">
                    {predictions.total}
                  </span>{" "}
                  matching flows
                </p>
                <div className="flex items-center gap-2">
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={offset === 0 || loading}
                    onClick={() =>
                      onFiltersChange({
                        ...filters,
                        offset: Math.max(0, offset - limit),
                      })
                    }
                  >
                    <ChevronLeft className="h-3.5 w-3.5" />
                    Previous
                  </Button>
                  <Button
                    variant="secondary"
                    size="sm"
                    disabled={!predictions.has_more || loading}
                    onClick={() =>
                      onFiltersChange({
                        ...filters,
                        offset: offset + limit,
                      })
                    }
                  >
                    Next
                    <ChevronRight className="h-3.5 w-3.5" />
                  </Button>
                </div>
              </div>
            </>
          )}
        </div>
      )}
    </Card>
  );
}
