import { focusSection } from "@/utils/focusSection";
import { useCallback, useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ChevronLeft,
  ChevronRight,
  KeyRound,
  RefreshCw,
  RotateCcw,
  Search,
  SlidersHorizontal,
} from "lucide-react";
import { AlertDetailTriagePanel } from "@/components/AlertDetailTriagePanel";
import {
  AlertStatusBadge,
  CategoryBadge,
  PriorityHeuristicBadge,
} from "@/components/SocBadges";
import {
  Button,
  EmptyState,
  ErrorState,
  PasswordField,
  Select,
  Skeleton,
  TextField,
  type SelectOption,
} from "@/components/ui";
import { alertService } from "@/services/alertService";
import {
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import type {
  AlertCategory,
  AlertDetailResponse,
  AlertSortField,
  AlertSortOrder,
  AlertStatus,
  AlertSummary,
  AlertSummaryStatsResponse,
  AlertTriageUpdateRequest,
  AlertType,
  AlertsListParams,
  AnalystVerdict,
  TriagePriority,
} from "@/types/alert";
import { formatDateTime } from "@/utils/formatters";
import { subscribeDatasetDeleted } from "@/utils/datasetSync";

interface AlertFilterDraft {
  status: "" | AlertStatus;
  triage_priority: "" | TriagePriority;
  alert_type: "" | AlertType;
  predicted_category: "" | AlertCategory;
  is_model_confirmed_attack: "" | "true" | "false";
  analyst_verdict: "" | AnalystVerdict;
  detection_run_id: string;
  dataset_id: string;
  experiment_id: string;
  model_version_id: string;
  predicted_class: string;
  ip_query: string;
  sort_by: AlertSortField;
  sort_order: AlertSortOrder;
}

const DEFAULT_DRAFT: AlertFilterDraft = {
  status: "",
  triage_priority: "",
  alert_type: "",
  predicted_category: "",
  is_model_confirmed_attack: "",
  analyst_verdict: "",
  detection_run_id: "",
  dataset_id: "",
  experiment_id: "",
  model_version_id: "",
  predicted_class: "",
  ip_query: "",
  sort_by: "created_at",
  sort_order: "desc",
};

const STATUS_FILTER_OPTIONS: SelectOption<"" | AlertStatus>[] = [
  { value: "", label: "All Statuses" },
  { value: "NEW", label: "NEW" },
  { value: "ACKNOWLEDGED", label: "ACKNOWLEDGED" },
  { value: "INVESTIGATING", label: "INVESTIGATING" },
  { value: "RESOLVED", label: "RESOLVED" },
  { value: "FALSE_POSITIVE", label: "FALSE_POSITIVE" },
];

const PRIORITY_FILTER_OPTIONS: SelectOption<"" | TriagePriority>[] = [
  { value: "", label: "All Priorities" },
  { value: "CRITICAL", label: "CRITICAL" },
  { value: "HIGH", label: "HIGH" },
  { value: "MEDIUM", label: "MEDIUM" },
  { value: "LOW", label: "LOW" },
];

const ALERT_TYPE_OPTIONS: SelectOption<"" | AlertType>[] = [
  { value: "", label: "All Types" },
  { value: "KNOWN_ATTACK", label: "KNOWN_ATTACK" },
  { value: "NOVEL_ATTACK", label: "NOVEL_ATTACK" },
  { value: "ZERO_DAY_CANDIDATE", label: "ZERO_DAY_CANDIDATE (Unconfirmed)" },
];

const CATEGORY_FILTER_OPTIONS: SelectOption<"" | AlertCategory>[] = [
  { value: "", label: "All Categories" },
  { value: "KNOWN_ATTACK", label: "KNOWN_ATTACK" },
  { value: "NOVEL_ATTACK", label: "NOVEL_ATTACK" },
  { value: "UNKNOWN", label: "UNKNOWN (Unconfirmed)" },
];

const CONFIRMED_FILTER_OPTIONS: SelectOption<"" | "true" | "false">[] = [
  { value: "", label: "Any" },
  { value: "true", label: "Confirmed Attack" },
  { value: "false", label: "Unconfirmed Candidate" },
];

const VERDICT_FILTER_OPTIONS: SelectOption<"" | AnalystVerdict>[] = [
  { value: "", label: "All Verdicts" },
  { value: "UNREVIEWED", label: "UNREVIEWED" },
  { value: "CONFIRMED_KNOWN_ATTACK", label: "CONFIRMED_KNOWN_ATTACK" },
  { value: "CONFIRMED_ZERO_DAY", label: "CONFIRMED_ZERO_DAY" },
  { value: "BENIGN_FALSE_POSITIVE", label: "BENIGN_FALSE_POSITIVE" },
  { value: "INCONCLUSIVE", label: "INCONCLUSIVE" },
];

const SORT_BY_OPTIONS: SelectOption<AlertSortField>[] = [
  { value: "created_at", label: "Sort: Created" },
  { value: "updated_at", label: "Sort: Updated" },
  { value: "score_margin", label: "Sort: Margin" },
  { value: "triage_priority", label: "Sort: Priority" },
];

const SORT_ORDER_OPTIONS: SelectOption<AlertSortOrder>[] = [
  { value: "desc", label: "Desc" },
  { value: "asc", label: "Asc" },
];

const PAGE_SIZE_OPTIONS: SelectOption<string>[] = [
  { value: "20", label: "20 rows" },
  { value: "50", label: "50 rows" },
  { value: "100", label: "100 rows" },
];

const QUICK_STATUS_PILLS: Array<{ label: string; value: "" | AlertStatus }> = [
  { label: "All", value: "" },
  { label: "NEW", value: "NEW" },
  { label: "ACKNOWLEDGED", value: "ACKNOWLEDGED" },
  { label: "INVESTIGATING", value: "INVESTIGATING" },
  { label: "RESOLVED", value: "RESOLVED" },
  { label: "FALSE_POSITIVE", value: "FALSE_POSITIVE" },
];

function parsePositiveInt(raw: string | null): number | undefined {
  if (!raw) {
    return undefined;
  }
  const parsed = Number(raw);
  if (!Number.isInteger(parsed) || parsed <= 0) {
    return undefined;
  }
  return parsed;
}

function buildAlertsQuery(
  draft: AlertFilterDraft,
  offset: number,
  limit: number
): AlertsListParams {
  let confirmedFilter: boolean | undefined;
  if (draft.is_model_confirmed_attack === "true") {
    confirmedFilter = true;
  } else if (draft.is_model_confirmed_attack === "false") {
    confirmedFilter = false;
  }

  return {
    status: draft.status || undefined,
    triage_priority: draft.triage_priority || undefined,
    alert_type: draft.alert_type || undefined,
    predicted_category: draft.predicted_category || undefined,
    is_model_confirmed_attack: confirmedFilter,
    analyst_verdict: draft.analyst_verdict || undefined,
    detection_run_id: parsePositiveInt(draft.detection_run_id.trim()),
    dataset_id: parsePositiveInt(draft.dataset_id.trim()),
    experiment_id: draft.experiment_id.trim() || undefined,
    model_version_id: draft.model_version_id.trim() || undefined,
    predicted_class: draft.predicted_class.trim() || undefined,
    ip_query: draft.ip_query.trim() || undefined,
    sort_by: draft.sort_by,
    sort_order: draft.sort_order,
    offset,
    limit,
  };
}

export function AlertsPage() {
  const [searchParams, setSearchParams] = useSearchParams();
  const urlDetectionRunId = parsePositiveInt(searchParams.get("detection_run_id"));
  const urlDatasetId = parsePositiveInt(searchParams.get("dataset_id"));
  const urlAlertId = parsePositiveInt(searchParams.get("alert_id"));

  const [draftFilters, setDraftFilters] = useState<AlertFilterDraft>(() => ({
    ...DEFAULT_DRAFT,
    detection_run_id: urlDetectionRunId ? String(urlDetectionRunId) : "",
    dataset_id: urlDatasetId ? String(urlDatasetId) : "",
  }));

  const [appliedFilters, setAppliedFilters] = useState<AlertsListParams>(() => ({
    detection_run_id: urlDetectionRunId,
    dataset_id: urlDatasetId,
    sort_by: "created_at",
    sort_order: "desc",
    offset: 0,
    limit: 20,
  }));

  const [operatorId, setOperatorId] = useState("soc_analyst");
  const [operatorToken, setOperatorToken] = useState("");
  const [showOperatorBar, setShowOperatorBar] = useState(false);
  const [showAdvancedFilters, setShowAdvancedFilters] = useState(false);

  const [summary, setSummary] = useState<AlertSummaryStatsResponse | null>(null);
  const [summaryError, setSummaryError] = useState<StructuredApiError | null>(
    null
  );

  const [alerts, setAlerts] = useState<AlertSummary[]>([]);
  const [alertsTotal, setAlertsTotal] = useState(0);
  const [alertsHasMore, setAlertsHasMore] = useState(false);
  const [alertsLoading, setAlertsLoading] = useState(true);
  const [alertsError, setAlertsError] = useState<StructuredApiError | null>(
    null
  );

  const [selectedAlertId, setSelectedAlertId] = useState<number | null>(
    urlAlertId ?? null
  );
  const [selectedAlert, setSelectedAlert] =
    useState<AlertDetailResponse | null>(null);
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState<StructuredApiError | null>(
    null
  );

  const [updatingTriage, setUpdatingTriage] = useState(false);
  const [triageUpdateError, setTriageUpdateError] =
    useState<StructuredApiError | null>(null);
  const [triageSuccessMessage, setTriageSuccessMessage] = useState<
    string | null
  >(null);

  const loadAlertDetail = useCallback(async (alertId: number | null) => {
    if (alertId === null) {
      setSelectedAlert(null);
      setDetailError(null);
      setDetailLoading(false);
      return;
    }
    setDetailLoading(true);
    setDetailError(null);
    try {
      const detail = await alertService.getAlertDetail(alertId);
      setSelectedAlert(detail);
    } catch (err) {
      setDetailError(extractStructuredApiError(err));
    } finally {
      setDetailLoading(false);
    }
  }, []);

  const loadQueueAndSummary = useCallback(
    async (
      params: AlertsListParams,
      preferredAlertId?: number | null,
      preserveCurrentDetail = false
    ) => {
      setAlertsLoading(true);
      setAlertsError(null);
      setSummaryError(null);

      const [listOutcome, summaryOutcome] = await Promise.allSettled([
        alertService.listAlerts(params),
        alertService.getAlertSummary({
          detection_run_id: params.detection_run_id,
          dataset_id: params.dataset_id,
        }),
      ]);

      if (summaryOutcome.status === "fulfilled") {
        setSummary(summaryOutcome.value);
      } else {
        setSummaryError(extractStructuredApiError(summaryOutcome.reason));
      }

      if (listOutcome.status === "fulfilled") {
        const page = listOutcome.value;
        setAlerts(page.alerts);
        setAlertsTotal(page.total);
        setAlertsHasMore(page.has_more);

        if (!preserveCurrentDetail) {
          let nextSelectedId: number | null = preferredAlertId ?? null;
          if (
            nextSelectedId !== null &&
            page.alerts.some((a) => a.id === nextSelectedId)
          ) {
            // Keep explicit selection present in current queue.
          } else if (
            preferredAlertId === urlAlertId &&
            urlAlertId !== undefined
          ) {
            nextSelectedId = urlAlertId;
          } else {
            nextSelectedId = page.alerts[0]?.id ?? null;
          }

          setSelectedAlertId(nextSelectedId);
          void loadAlertDetail(nextSelectedId);
        }
      } else {
        setAlertsError(extractStructuredApiError(listOutcome.reason));
      }

      setAlertsLoading(false);
    },
    [loadAlertDetail, urlAlertId]
  );

  useEffect(() => {
    void loadQueueAndSummary(
      appliedFilters,
      selectedAlertId ?? urlAlertId ?? null
    );
    // Re-run whenever appliedFilters changes; keep selection resolution intentional.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [appliedFilters]);

  useEffect(() => {
    return subscribeDatasetDeleted(() => {
      void loadQueueAndSummary(appliedFilters, selectedAlertId ?? null);
    });
  }, [appliedFilters, loadQueueAndSummary, selectedAlertId]);

  useEffect(() => {
    if (
      urlDetectionRunId !== appliedFilters.detection_run_id ||
      urlDatasetId !== appliedFilters.dataset_id
    ) {
      setDraftFilters((prev) => ({
        ...prev,
        detection_run_id: urlDetectionRunId ? String(urlDetectionRunId) : "",
        dataset_id: urlDatasetId ? String(urlDatasetId) : "",
      }));
      setAppliedFilters((prev) => ({
        ...prev,
        detection_run_id: urlDetectionRunId,
        dataset_id: urlDatasetId,
        offset: 0,
      }));
    }
    // Sync external URL navigation.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [urlDetectionRunId, urlDatasetId]);

  const applyDraftNow = (nextDraft: AlertFilterDraft) => {
    const nextQuery = buildAlertsQuery(
      nextDraft,
      0,
      appliedFilters.limit ?? 20
    );
    setAppliedFilters(nextQuery);

    const nextParams = new URLSearchParams(searchParams);
    if (nextQuery.detection_run_id) {
      nextParams.set("detection_run_id", String(nextQuery.detection_run_id));
    } else {
      nextParams.delete("detection_run_id");
    }
    if (nextQuery.dataset_id) {
      nextParams.set("dataset_id", String(nextQuery.dataset_id));
    } else {
      nextParams.delete("dataset_id");
    }
    setSearchParams(nextParams, { replace: true });
  };

  const handleApplyFilters = (event: React.FormEvent) => {
    event.preventDefault();
    applyDraftNow(draftFilters);
  };

  const handleResetFilters = () => {
    const limit = appliedFilters.limit ?? 20;
    setDraftFilters(DEFAULT_DRAFT);
    setAppliedFilters({
      sort_by: "created_at",
      sort_order: "desc",
      offset: 0,
      limit,
    });
    const nextParams = new URLSearchParams(searchParams);
    nextParams.delete("detection_run_id");
    nextParams.delete("dataset_id");
    nextParams.delete("alert_id");
    setSearchParams(nextParams, { replace: true });
  };

  const handleSelectAlertRow = (alertId: number) => {
    setTriageUpdateError(null);
    setTriageSuccessMessage(null);
    setSelectedAlertId(alertId);
    void loadAlertDetail(alertId);
    if (window.innerWidth < 1280) {
      focusSection("investigation");
    }
  };

  const handleSubmitTriage = async (payload: AlertTriageUpdateRequest) => {
    if (!selectedAlert) {
      return;
    }
    setUpdatingTriage(true);
    setTriageUpdateError(null);
    setTriageSuccessMessage(null);
    try {
      const updated = await alertService.updateAlert(selectedAlert.id, payload, {
        operatorId,
        operatorToken,
      });
      setSelectedAlert(updated);
      setSelectedAlertId(updated.id);
      setTriageSuccessMessage(
        `Saved triage update at ${formatDateTime(updated.updated_at)} (status: ${
          updated.status
        }, verdict: ${updated.analyst_verdict}).`
      );
      await loadQueueAndSummary(appliedFilters, updated.id, true);
    } catch (err) {
      setTriageUpdateError(extractStructuredApiError(err));
    } finally {
      setUpdatingTriage(false);
    }
  };

  const currentLimit = appliedFilters.limit ?? 20;
  const currentOffset = appliedFilters.offset ?? 0;

  const totalAlerts = summary?.total_alerts ?? 0;
  const critCount = summary?.by_triage_priority?.CRITICAL ?? 0;
  const critPct =
    totalAlerts > 0 ? `${((critCount / totalAlerts) * 100).toFixed(1)}%` : null;

  return (
    <div className="min-h-full">
      <div className="mx-auto space-y-4">
        <header className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <h1 className="text-[30px] font-semibold leading-tight tracking-[-0.02em] text-[#1E241E]">
              Security Alerts
            </h1>
            <p className="caption mt-1">Review evidence and record an investigation verdict.</p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="w-36">
              <Select
                id="header-priority-filter"
                ariaLabel="Priority filter"
                value={draftFilters.triage_priority}
                onChange={(val) => {
                  const next = {
                    ...draftFilters,
                    triage_priority: val as "" | TriagePriority,
                  };
                  setDraftFilters(next);
                  applyDraftNow(next);
                }}
                options={PRIORITY_FILTER_OPTIONS}
                size="sm"
              />
            </div>

            <div className="w-40">
              <Select
                id="header-status-filter"
                ariaLabel="Status filter"
                value={draftFilters.status}
                onChange={(val) => {
                  const next = {
                    ...draftFilters,
                    status: val as "" | AlertStatus,
                  };
                  setDraftFilters(next);
                  applyDraftNow(next);
                }}
                options={STATUS_FILTER_OPTIONS}
                size="sm"
              />
            </div>

            <button
              type="button"
              onClick={() => setShowOperatorBar((v) => !v)}
              className={`aegis-btn-base inline-flex h-8 items-center gap-1.5 rounded-[18px] px-3.5 text-xs font-medium ${
                showOperatorBar
                  ? "aegis-btn-subtle"
                  : "aegis-btn-pearl"
              }`}
            >
              <KeyRound className="h-3.5 w-3.5" />
              Operator: {operatorId.trim() || "Unset"}
            </button>

            <button
              type="button"
              onClick={() =>
                void loadQueueAndSummary(appliedFilters, selectedAlertId)
              }
              disabled={alertsLoading}
              className="aegis-btn-base aegis-btn-primary inline-flex h-8 items-center gap-1.5 rounded-[18px] px-4 text-xs font-semibold"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${alertsLoading ? "animate-spin" : ""}`}
              />
              Refresh
            </button>
          </div>
        </header>

        {showOperatorBar && (
          <section className="aegis-glass-shell rounded-[22px] p-5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h2 className="text-xs font-semibold uppercase tracking-[0.06em] text-[#1E241E]">
                  Operator Session Credentials (In-Memory Only)
                </h2>
                <p className="text-[11px] text-[#6B7268]">
                  Sent via X-Aegis-Operator-Id and X-Aegis-Operator-Token only
                  on triage PATCH requests. Never stored in localStorage or
                  sessionStorage.
                </p>
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
              <TextField
                id="operator-id-input"
                label="Operator ID (X-Aegis-Operator-Id)"
                maxLength={128}
                fieldSize="sm"
                value={operatorId}
                onChange={(e) => setOperatorId(e.target.value)}
                placeholder="e.g. soc_analyst"
                className="font-mono"
              />

              <div className="flex items-end gap-2">
                <PasswordField
                  id="operator-token-input"
                  label="Operator Token (X-Aegis-Operator-Token)"
                  autoComplete="off"
                  fieldSize="sm"
                  value={operatorToken}
                  onChange={(e) => setOperatorToken(e.target.value)}
                  placeholder="Required when operator auth is enabled"
                  className="font-mono"
                />
                {operatorToken && (
                  <Button
                    type="button"
                    variant="secondary"
                    size="sm"
                    onClick={() => setOperatorToken("")}
                    className="shrink-0"
                  >
                    Clear
                  </Button>
                )}
              </div>

              <div className="aegis-glass-inset flex items-center rounded-2xl px-3.5 py-2 text-[11px] leading-relaxed text-[#4B5951]">
                In dev mode with auth disabled, Operator ID attributes audit
                events. When operator auth is enforced, invalid tokens return
                HTTP 401.
              </div>
            </div>
          </section>
        )}

        <section className="queue-summary" aria-label="Alert summary">
          {[
            ["Total alerts", summary?.total_alerts],
            ["Critical (heuristic)", summary ? critCount : undefined],
            ["High priority", summary ? summary.by_triage_priority?.HIGH ?? 0 : undefined],
            ["Unconfirmed candidates", summary?.zero_day_candidate_count],
          ].map(([label,value]) => (
            <div key={label}>
              <p className="caption">{label}</p>
              <strong className="metric" key={value}>{value?.toLocaleString() ?? "—"}</strong>
            </div>
          ))}
        </section>
        <details className="fold">
          <summary>Priority breakdown and candidate criteria</summary>
          {summary && <p className="caption">Critical share {critPct ?? "—"} · Medium {summary.by_triage_priority?.MEDIUM ?? 0} · Low {summary.by_triage_priority?.LOW ?? 0}</p>}
          <p className="caption">Unknown flows fell below the model threshold. They remain unconfirmed until an analyst reviews the evidence.</p>
        </details>
        {summaryError && (
          <div className="flex items-center gap-2 rounded-xl border border-[#E7D8B6] bg-[#FAF4E6] px-4 py-2.5 text-xs text-[#73561F]">
            <AlertTriangle className="h-4 w-4 shrink-0 text-[#9B7427]" />
            <span>
              Summary statistics failed to refresh (
              {summaryError.errorCode ?? "SUMMARY_ERROR"}):{" "}
              {summaryError.message}
            </span>
          </div>
        )}

        <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
          <div className="xl:col-span-7">
            <section id="alert-queue" className="paper scroll-mt-20" tabIndex={-1}>
              <div className="mb-4 flex items-baseline justify-between">
                <h2>Alert queue</h2><span className="caption">{alertsTotal.toLocaleString()} matching</span>
              </div>
              <form onSubmit={handleApplyFilters} className="space-y-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <div className="relative min-w-[200px] flex-1">
                    <Search className="pointer-events-none absolute left-3 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#7A8177]" />
                    <input
                      type="text"
                      value={draftFilters.ip_query}
                      onChange={(e) =>
                        setDraftFilters((prev) => ({
                          ...prev,
                          ip_query: e.target.value,
                        }))
                      }
                      placeholder="Search IP substring (e.g. 192.168.)..."
                      className="aegis-glass-input h-8 w-full rounded-full pl-8 pr-3 text-xs text-[#263C33] placeholder:text-[#6A766E] focus:border-[#263C33] focus:outline-none"
                    />
                  </div>

                  <div className="w-36">
                    <Select
                      id="queue-sort-select"
                      ariaLabel="Sort field"
                      value={draftFilters.sort_by}
                      onChange={(val) => {
                        const next = {
                          ...draftFilters,
                          sort_by: val as AlertSortField,
                        };
                        setDraftFilters(next);
                        applyDraftNow(next);
                      }}
                      options={SORT_BY_OPTIONS}
                      size="sm"
                    />
                  </div>

                  <button
                    type="button"
                    aria-expanded={showAdvancedFilters}
                    onClick={() => setShowAdvancedFilters((v) => !v)}
                    className={`aegis-btn-base inline-flex h-8 items-center gap-1.5 rounded-[18px] px-3 text-xs font-medium ${
                      showAdvancedFilters
                        ? "aegis-btn-subtle"
                        : "aegis-btn-pearl"
                    }`}
                  >
                    <SlidersHorizontal className="h-3.5 w-3.5" />
                    Filters
                  </button>

                  <button
                    type="submit"
                    className="aegis-btn-base aegis-btn-primary inline-flex h-8 items-center rounded-[18px] px-3.5 text-xs font-semibold"
                  >
                    Apply
                  </button>
                </div>

                {showAdvancedFilters && (
                  <div className="aegis-glass-inset space-y-3 rounded-2xl p-3.5">
                  <div className="flex flex-wrap gap-1.5">
                    {QUICK_STATUS_PILLS.map((pill) => {
                      const active =
                        (appliedFilters.status ?? "") === pill.value;
                      return (
                        <button
                          key={pill.label}
                          type="button"
                          onClick={() => {
                            const next = {
                              ...draftFilters,
                              status: pill.value,
                            };
                            setDraftFilters(next);
                            applyDraftNow(next);
                          }}
                          className={`rounded-full px-3 py-1 text-[11px] font-medium transition-colors ${
                            active
                              ? "bg-[#262E23] text-white"
                              : "border border-[#E5E3DB] bg-[#F6F5F0] text-[#5B6258] hover:border-[#CBC8BC] hover:text-[#1E241E]"
                          }`}
                        >
                          {pill.label}
                        </button>
                      );
                    })}
                  </div>
                    <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-3">
                      <Select
                        id="filter-alert-type"
                        label="Alert Type"
                        value={draftFilters.alert_type}
                        onChange={(val) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            alert_type: val as "" | AlertType,
                          }))
                        }
                        options={ALERT_TYPE_OPTIONS}
                        size="sm"
                      />

                      <Select
                        id="filter-category"
                        label="Model Category"
                        value={draftFilters.predicted_category}
                        onChange={(val) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            predicted_category: val as "" | AlertCategory,
                          }))
                        }
                        options={CATEGORY_FILTER_OPTIONS}
                        size="sm"
                      />

                      <Select
                        id="filter-confirmed"
                        label="Model Confirmed"
                        value={draftFilters.is_model_confirmed_attack}
                        onChange={(val) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            is_model_confirmed_attack: val as
                              | ""
                              | "true"
                              | "false",
                          }))
                        }
                        options={CONFIRMED_FILTER_OPTIONS}
                        size="sm"
                      />

                      <Select
                        id="filter-verdict"
                        label="Analyst Verdict"
                        value={draftFilters.analyst_verdict}
                        onChange={(val) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            analyst_verdict: val as "" | AnalystVerdict,
                          }))
                        }
                        options={VERDICT_FILTER_OPTIONS}
                        size="sm"
                      />

                      <Select
                        id="sort-order-select"
                        label="Order"
                        value={draftFilters.sort_order}
                        onChange={(val) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            sort_order: val as AlertSortOrder,
                          }))
                        }
                        options={SORT_ORDER_OPTIONS}
                        size="sm"
                      />

                      <Select
                        id="page-size-select"
                        label="Page Size"
                        value={String(currentLimit)}
                        onChange={(val) =>
                          setAppliedFilters((prev) => ({
                            ...prev,
                            limit: Number(val),
                            offset: 0,
                          }))
                        }
                        options={PAGE_SIZE_OPTIONS}
                        size="sm"
                      />

                      <TextField
                        id="filter-run-id"
                        label="Detection Run ID"
                        type="number"
                        min={1}
                        fieldSize="sm"
                        value={draftFilters.detection_run_id}
                        onChange={(e) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            detection_run_id: e.target.value,
                          }))
                        }
                        placeholder="Any"
                      />

                      <TextField
                        id="filter-dataset-id"
                        label="Dataset ID"
                        type="number"
                        min={1}
                        fieldSize="sm"
                        value={draftFilters.dataset_id}
                        onChange={(e) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            dataset_id: e.target.value,
                          }))
                        }
                        placeholder="Any"
                      />

                      <TextField
                        id="filter-experiment-id"
                        label="Experiment ID"
                        fieldSize="sm"
                        value={draftFilters.experiment_id}
                        onChange={(e) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            experiment_id: e.target.value,
                          }))
                        }
                        placeholder="Exact ID"
                      />

                      <TextField
                        id="filter-version-id"
                        label="Model Version ID"
                        fieldSize="sm"
                        value={draftFilters.model_version_id}
                        onChange={(e) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            model_version_id: e.target.value,
                          }))
                        }
                        placeholder="Exact Version"
                      />

                      <TextField
                        id="filter-predicted-class"
                        label="Predicted Class"
                        fieldSize="sm"
                        value={draftFilters.predicted_class}
                        onChange={(e) =>
                          setDraftFilters((prev) => ({
                            ...prev,
                            predicted_class: e.target.value,
                          }))
                        }
                        placeholder="Exact Class"
                      />
                    </div>

                    <div className="flex items-center justify-end gap-2 border-t border-[#E8E6DD] pt-2.5">
                      <button
                        type="button"
                        onClick={handleResetFilters}
                        className="aegis-btn-base aegis-btn-pearl inline-flex items-center gap-1 rounded-[16px] px-3 py-1 text-[11px] font-medium"
                      >
                        <RotateCcw className="h-3 w-3" />
                        Reset All
                      </button>
                      <button
                        type="submit"
                        className="aegis-btn-base aegis-btn-primary inline-flex items-center rounded-[16px] px-3.5 py-1 text-[11px] font-semibold"
                      >
                        Apply Filters
                      </button>
                    </div>
                  </div>
                )}
              </form>

              <div className="mt-4">
                {alertsError ? (
                  <ErrorState
                    title="Failed to load alert queue"
                    errorCode={alertsError.errorCode ?? "ALERTS_LOAD_FAILED"}
                    statusCode={alertsError.statusCode}
                    message={alertsError.message}
                    onRetry={() =>
                      void loadQueueAndSummary(appliedFilters, selectedAlertId)
                    }
                  />
                ) : alertsLoading ? (
                  <div className="space-y-2">
                    {[0, 1, 2, 3, 4].map((idx) => (
                      <Skeleton key={idx} className="h-11 w-full" />
                    ))}
                  </div>
                ) : alerts.length === 0 ? (
                  <EmptyState
                    title="No matching alerts"
                    description="No alerts match your current filters. Execute a completed detection run from Detection Results to inspect generated alerts."
                  />
                ) : (
                  <>
                    <div className="queue-rows">
                          {alerts.map((item) => {
                            const isSelected = selectedAlertId === item.id;
                            const isUnknown =
                              item.model_evidence.predicted_category ===
                              "UNKNOWN";
                            const predLabel = isUnknown
                              ? "UNKNOWN (Unconfirmed)"
                              : item.model_evidence.predicted_class ??
                                item.model_evidence.predicted_category;

                            return (
                              <button key={item.id} type="button" className="alert-row"
                                onClick={() => handleSelectAlertRow(item.id)}
                                aria-pressed={isSelected} aria-controls="investigation">
                                <span className="font-mono font-semibold">#{item.id}</span>
                                <span className="min-w-0">
                                  <span className="block font-mono text-xs">
                                    {item.flow.src_ip}:{item.flow.src_port} → {item.flow.dst_ip}:{item.flow.dst_port}
                                  </span>
                                  <span className={isUnknown ? "text-warning-700" : "text-ink-2"}>{predLabel}</span>
                                </span>
                                <span className="flex flex-col items-end gap-1 text-right">
                                  <PriorityHeuristicBadge
                                    priority={item.model_evidence.triage_priority}
                                    compact
                                  />
                                  <span className="flex flex-wrap items-center justify-end gap-1.5">
                                    <CategoryBadge
                                      category={item.model_evidence.predicted_category}
                                    />
                                    <AlertStatusBadge status={item.status} />
                                  </span>
                                </span>
                              </button>
                            );
                          })}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center justify-between gap-2 border-t border-[#EAE8E0] pt-3 text-xs text-[#6B7268]">
                      <p>
                        Showing {currentOffset + 1}–
                        {currentOffset + alerts.length} of{" "}
                        {alertsTotal.toLocaleString()} alerts
                      </p>
                      <div className="flex items-center gap-2">
                        <button
                          type="button"
                          disabled={currentOffset === 0 || alertsLoading}
                          onClick={() =>
                            setAppliedFilters((prev) => ({
                              ...prev,
                              offset: Math.max(0, currentOffset - currentLimit),
                            }))
                          }
                          className="aegis-btn-base aegis-btn-pearl inline-flex items-center gap-1 rounded-[16px] px-3 py-1 text-[11px] font-medium"
                        >
                          <ChevronLeft className="h-3 w-3" />
                          Prev
                        </button>
                        <button
                          type="button"
                          disabled={!alertsHasMore || alertsLoading}
                          onClick={() =>
                            setAppliedFilters((prev) => ({
                              ...prev,
                              offset: currentOffset + currentLimit,
                            }))
                          }
                          className="aegis-btn-base aegis-btn-pearl inline-flex items-center gap-1 rounded-[16px] px-3 py-1 text-[11px] font-medium"
                        >
                          Next
                          <ChevronRight className="h-3 w-3" />
                        </button>
                      </div>
                    </div>
                  </>
                )}
              </div>
            </section>
          </div>

          <div id="investigation" tabIndex={-1} className="scroll-mt-20 xl:col-span-5 xl:self-start">
            <button type="button" className="mb-3 text-sm xl:hidden"
              onClick={() => focusSection("alert-queue")}>↑ Back to queue</button>
            <AlertDetailTriagePanel
              alert={selectedAlert}
              loading={detailLoading}
              error={detailError}
              operatorId={operatorId}
              operatorTokenPresent={operatorToken.trim().length > 0}
              updating={updatingTriage}
              updateError={triageUpdateError}
              updateSuccessMessage={triageSuccessMessage}
              onRetryLoad={() => void loadAlertDetail(selectedAlertId)}
              onReloadLatest={() => {
                setTriageUpdateError(null);
                void loadAlertDetail(selectedAlert?.id ?? selectedAlertId);
              }}
              onClearUpdateFeedback={() => {
                setTriageUpdateError(null);
                setTriageSuccessMessage(null);
              }}
              onSubmitTriage={handleSubmitTriage}
            />
          </div>
        </div>
      </div>
    </div>
  );
}
