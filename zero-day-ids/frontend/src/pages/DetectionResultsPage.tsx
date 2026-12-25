import { focusSection } from "@/utils/focusSection";
import { subscribeDatasetDeleted } from "@/utils/datasetSync";
import { Select } from "@/components/ui/Select";
import { useCallback, useEffect, useRef, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import {
  AlertTriangle,
  ArrowRight,
  BellPlus,
  CheckCircle2,
  ChevronLeft,
  ChevronRight,
  Filter,
  RefreshCw,
  RotateCcw,
  ShieldCheck,
} from "lucide-react";
import { Card } from "@/components/Card";
import { FlowExplanationPanel } from "@/components/FlowExplanationPanel";
import { GlobalShapCard } from "@/components/GlobalShapCard";
import { ModelDetectionWorkbench } from "@/components/ModelDetectionWorkbench";
import { RunPredictionsCard } from "@/components/RunPredictionsCard";
import { RunStatusBadge, ShortHash } from "@/components/SocBadges";
import { Button } from "@/components/ui/Button";
import { Skeleton } from "@/components/ui/Skeleton";
import { extractStructuredApiError, type StructuredApiError } from "@/services/apiClient";
import { detectionService } from "@/services/detectionService";
import type { AlertGenerationResponse } from "@/types/alert";
import type {
  DetectionPredictionsQueryParams,
  DetectionRunDetailResponse,
  DetectionRunStatus,
  DetectionRunSummary,
  DetectionRunsListParams,
  FlowExplanationResponse,
  FlowPredictionItem,
  FlowPredictionPage,
  GlobalExplanationJobStatusResponse,
  GlobalFlowExplanationResponse,
  InferenceMode,
} from "@/types/detection";
import { formatDateTime } from "@/utils/formatters";

interface FilterDraftState {
  dataset_id: string;
  graph_id: string;
  status: "" | DetectionRunStatus;
  inference_mode: "" | InferenceMode;
  experiment_id: string;
  lineage_id: string;
  model_version_id: string;
}

const EMPTY_DRAFT: FilterDraftState = {
  dataset_id: "",
  graph_id: "",
  status: "",
  inference_mode: "",
  experiment_id: "",
  lineage_id: "",
  model_version_id: "",
};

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

function buildRunQuery(
  draft: FilterDraftState,
  offset: number,
  limit: number
): DetectionRunsListParams {
  return {
    dataset_id: parsePositiveInt(draft.dataset_id.trim()),
    graph_id: parsePositiveInt(draft.graph_id.trim()),
    status: draft.status || undefined,
    inference_mode: draft.inference_mode || undefined,
    experiment_id: draft.experiment_id.trim() || undefined,
    lineage_id: draft.lineage_id.trim() || undefined,
    model_version_id: draft.model_version_id.trim() || undefined,
    offset,
    limit,
  };
}

interface DetectionResultsPageProps {
  onModelStatusChange?: () => Promise<void> | void;
}

export function DetectionResultsPage({
  onModelStatusChange,
}: DetectionResultsPageProps = {}) {
  const [searchParams, setSearchParams] = useSearchParams();
  const rawDatasetParam = searchParams.get("dataset_id");
  const rawGraphParam = searchParams.get("graph_id");
  const rawFlowParam = searchParams.get("flow_id");
  const urlRunId = parsePositiveInt(searchParams.get("run_id"));
  const urlFlowId = parsePositiveInt(rawFlowParam);
  const urlDatasetId = parsePositiveInt(rawDatasetParam);
  const urlGraphId = parsePositiveInt(rawGraphParam);
  const hasInvalidDatasetParam =
    rawDatasetParam !== null && rawDatasetParam.trim() !== "" && urlDatasetId === undefined;
  const hasInvalidGraphParam =
    rawGraphParam !== null && rawGraphParam.trim() !== "" && urlGraphId === undefined;
  const hasInvalidFlowParam =
    rawFlowParam !== null && rawFlowParam.trim() !== "" && urlFlowId === undefined;

  const [draftFilters, setDraftFilters] = useState<FilterDraftState>(() => ({
    ...EMPTY_DRAFT,
    dataset_id: urlDatasetId ? String(urlDatasetId) : "",
    graph_id: urlGraphId ? String(urlGraphId) : "",
  }));
  const [appliedFilters, setAppliedFilters] = useState<DetectionRunsListParams>(() => ({
    dataset_id: urlDatasetId,
    graph_id: urlGraphId,
    offset: 0,
    limit: 10,
  }));

  const [runs, setRuns] = useState<DetectionRunSummary[]>([]);
  const [runsTotal, setRunsTotal] = useState(0);
  const [runsLoading, setRunsLoading] = useState(true);
  const [runsError, setRunsError] = useState<StructuredApiError | null>(null);

  const [selectedRun, setSelectedRun] = useState<DetectionRunSummary | null>(null);
  const [predictionFilters, setPredictionFilters] = useState<DetectionPredictionsQueryParams>({
    offset: 0,
    limit: 25,
    sort_by: "flow_id",
    sort_order: "asc",
  });
  const [predictions, setPredictions] = useState<FlowPredictionPage | null>(null);
  const [predictionsLoading, setPredictionsLoading] = useState(false);
  const [predictionsError, setPredictionsError] = useState<StructuredApiError | null>(null);

  const [confirmBackfillRun, setConfirmBackfillRun] = useState<DetectionRunSummary | null>(null);
  const [backfillBusyRunId, setBackfillBusyRunId] = useState<number | null>(null);
  const [backfillResult, setBackfillResult] = useState<AlertGenerationResponse | null>(null);
  const [backfillError, setBackfillError] = useState<StructuredApiError | null>(null);

  const [predictionsFoldOpen, setPredictionsFoldOpen] = useState<boolean>(
    Boolean(urlRunId || urlFlowId || hasInvalidFlowParam)
  );
  const [explainFlowItem, setExplainFlowItem] = useState<FlowPredictionItem | null>(null);
  const [localExplanation, setLocalExplanation] = useState<FlowExplanationResponse | null>(null);
  const [localExplainLoading, setLocalExplainLoading] = useState(false);
  const [localExplainError, setLocalExplainError] = useState<StructuredApiError | null>(null);
  const [urlFlowNotice, setUrlFlowNotice] = useState<string | null>(null);
  const localExplainPanelRef = useRef<HTMLDivElement | null>(null);
  const pendingScrollToExplainRef = useRef(false);
  const handledUrlFlowKeyRef = useRef<string | null>(null);

  const [globalExplanation, setGlobalExplanation] = useState<GlobalFlowExplanationResponse | null>(
    null
  );
  const [globalExplainJob, setGlobalExplainJob] =
    useState<GlobalExplanationJobStatusResponse | null>(null);
  const [globalExplainLoading, setGlobalExplainLoading] = useState(false);
  const [globalExplainError, setGlobalExplainError] = useState<StructuredApiError | null>(null);

  const loadRuns = useCallback(async (params: DetectionRunsListParams, preferredRunId?: number) => {
    setRunsLoading(true);
    setRunsError(null);
    try {
      const response = await detectionService.listRuns(params);
      setRuns(response.runs);
      setRunsTotal(response.total);

      if (preferredRunId !== undefined) {
        const matchInPage = response.runs.find((r) => r.run_id === preferredRunId);
        if (matchInPage) {
          setSelectedRun(matchInPage);
        } else {
          try {
            const fetched = await detectionService.getRunDetail(preferredRunId, {
              includePredictions: false,
            });
            setSelectedRun(fetched);
          } catch {
            setSelectedRun((prev) => prev ?? response.runs[0] ?? null);
          }
        }
      } else {
        setSelectedRun((prev) => {
          if (prev) {
            const updated = response.runs.find((r) => r.run_id === prev.run_id);
            if (updated) {
              return updated;
            }
          }
          return response.runs[0] ?? null;
        });
      }
    } catch (err) {
      setRunsError(extractStructuredApiError(err));
    } finally {
      setRunsLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadRuns(appliedFilters, urlRunId);
  }, [appliedFilters, loadRuns, urlRunId]);

  const loadPredictions = useCallback(
    async (run: DetectionRunSummary | null, params: DetectionPredictionsQueryParams) => {
      if (!run || run.status !== "completed") {
        setPredictions(null);
        setPredictionsError(null);
        setPredictionsLoading(false);
        return;
      }
      setPredictionsLoading(true);
      setPredictionsError(null);
      try {
        const page = await detectionService.getRunPredictions(run.run_id, params);
        setPredictions(page);
      } catch (err) {
        setPredictionsError(extractStructuredApiError(err));
      } finally {
        setPredictionsLoading(false);
      }
    },
    []
  );

  useEffect(() => {
    void loadPredictions(selectedRun, predictionFilters);
  }, [loadPredictions, predictionFilters, selectedRun]);

  useEffect(() => {
    setExplainFlowItem(null);
    setLocalExplanation(null);
    setLocalExplainError(null);
    setGlobalExplanation(null);
    setGlobalExplainJob(null);
    setGlobalExplainError(null);

    if (!selectedRun || selectedRun.status !== "completed") {
      setGlobalExplainLoading(false);
      return;
    }

    let cancelled = false;
    setGlobalExplainLoading(true);
    Promise.allSettled([
      detectionService.getCachedGlobalExplanation(selectedRun.run_id),
      detectionService.getLatestRunGlobalExplanationJob(selectedRun.run_id),
    ])
      .then(([cacheRes, jobRes]) => {
        if (cancelled) {
          return;
        }
        if (cacheRes.status === "fulfilled") {
          setGlobalExplanation(cacheRes.value);
        } else {
          const parsed = extractStructuredApiError(cacheRes.reason);
          if (parsed.statusCode !== 404) {
            setGlobalExplainError(parsed);
          }
        }

        if (jobRes.status === "fulfilled") {
          const job = jobRes.value;
          if (job.status === "queued" || job.status === "running") {
            setGlobalExplainJob(job);
            setGlobalExplainError(null);
            return;
          }
          if (job.status === "completed" && job.result && cacheRes.status !== "fulfilled") {
            setGlobalExplanation(job.result);
            setGlobalExplainJob(job);
          }
        }
        setGlobalExplainLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [selectedRun]);

  useEffect(() => {
    if (
      !selectedRun ||
      !globalExplainJob ||
      globalExplainJob.run_id !== selectedRun.run_id ||
      (globalExplainJob.status !== "queued" && globalExplainJob.status !== "running")
    ) {
      return;
    }

    let cancelled = false;
    let timerId: number | undefined;
    const targetRunId = selectedRun.run_id;
    const targetJobId = globalExplainJob.job_id;

    const poll = async () => {
      try {
        const updated = await detectionService.getRunGlobalExplanationJob(
          targetRunId,
          targetJobId
        );
        if (cancelled) {
          return;
        }
        setGlobalExplainJob(updated);
        if (updated.status === "completed") {
          if (updated.result) {
            setGlobalExplanation(updated.result);
          } else {
            const cached = await detectionService.getCachedGlobalExplanation(targetRunId);
            if (!cancelled) {
              setGlobalExplanation(cached);
            }
          }
          setGlobalExplainError(null);
          setGlobalExplainLoading(false);
          return;
        }
        if (updated.status === "failed") {
          setGlobalExplainError({
            message: updated.error_message ?? "Global SHAP background job failed.",
            errorCode: updated.error_code ?? "GLOBAL_EXPLANATION_JOB_FAILED",
            statusCode: 500,
            details: null,
          });
          setGlobalExplainLoading(false);
          return;
        }
        timerId = window.setTimeout(() => void poll(), 2500);
      } catch (err) {
        if (cancelled) {
          return;
        }
        const parsed = extractStructuredApiError(err);
        if (parsed.statusCode === 404) {
          setGlobalExplainError(parsed);
          setGlobalExplainLoading(false);
          return;
        }
        timerId = window.setTimeout(() => void poll(), 3000);
      }
    };

    timerId = window.setTimeout(() => void poll(), 2500);
    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [globalExplainJob, selectedRun]);

  const handleSelectFlowToExplain = useCallback(
    async (flow: FlowPredictionItem) => {
      if (!selectedRun || (localExplainLoading && explainFlowItem?.flow_id === flow.flow_id)) {
        return;
      }
      setPredictionsFoldOpen(true);
      setUrlFlowNotice(null);
      pendingScrollToExplainRef.current = true;
      setExplainFlowItem(flow);
      setLocalExplanation(null);
      setLocalExplainError(null);
      setLocalExplainLoading(true);
      try {
        const cached = await detectionService.getCachedFlowExplanation(
          selectedRun.run_id,
          flow.flow_id
        );
        setLocalExplanation(cached);
      } catch (err) {
        const parsed = extractStructuredApiError(err);
        if (parsed.statusCode !== 404) {
          setLocalExplainError(parsed);
        }
      } finally {
        setLocalExplainLoading(false);
      }
    },
    [explainFlowItem?.flow_id, localExplainLoading, selectedRun]
  );

  useEffect(() => {
    if (!explainFlowItem || !pendingScrollToExplainRef.current) {
      return;
    }
    pendingScrollToExplainRef.current = false;
    requestAnimationFrame(() => {
      localExplainPanelRef.current?.scrollIntoView({
        behavior: "smooth",
        block: "nearest",
      });
    });
  }, [explainFlowItem]);

  useEffect(() => {
    if (urlRunId !== undefined || urlFlowId !== undefined || hasInvalidFlowParam) {
      setPredictionsFoldOpen(true);
    }

    if (hasInvalidFlowParam) {
      setUrlFlowNotice(
        "Invalid flow_id query parameter in the URL. Select a flow from the table below to inspect local SHAP."
      );
      return;
    }

    if (
      urlFlowId === undefined ||
      !selectedRun ||
      selectedRun.status !== "completed" ||
      (urlRunId !== undefined && selectedRun.run_id !== urlRunId) ||
      predictionsLoading ||
      !predictions ||
      predictions.run_id !== selectedRun.run_id
    ) {
      return;
    }

    const key = `${selectedRun.run_id}:${urlFlowId}`;
    if (handledUrlFlowKeyRef.current === key) {
      return;
    }

    const matchInCurrentPage = predictions.items.find((item) => item.flow_id === urlFlowId);
    if (matchInCurrentPage) {
      handledUrlFlowKeyRef.current = key;
      void handleSelectFlowToExplain(matchInCurrentPage);
      return;
    }

    let cancelled = false;
    const probeOffset = Math.max(0, urlFlowId - 1);
    detectionService
      .getRunPredictions(selectedRun.run_id, {
        offset: probeOffset,
        limit: 25,
        sort_by: "flow_id",
        sort_order: "asc",
      })
      .then((page) => {
        if (cancelled) {
          return;
        }
        handledUrlFlowKeyRef.current = key;
        const found = page.items.find((item) => item.flow_id === urlFlowId);
        if (found) {
          void handleSelectFlowToExplain(found);
        } else {
          setUrlFlowNotice(
            `Flow #${urlFlowId} was not found in Run #${selectedRun.run_id} predictions.`
          );
        }
      })
      .catch(() => {
        if (!cancelled) {
          setUrlFlowNotice(
            `Unable to locate Flow #${urlFlowId} in Run #${selectedRun.run_id} predictions.`
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, [
    handleSelectFlowToExplain,
    hasInvalidFlowParam,
    predictions,
    predictionsLoading,
    selectedRun,
    urlFlowId,
    urlRunId,
  ]);

  const handleComputeLocalExplanation = async (forceRecompute = false) => {
    if (!selectedRun || !explainFlowItem || localExplainLoading) {
      return;
    }
    setLocalExplainLoading(true);
    setLocalExplainError(null);
    try {
      const res = await detectionService.explainFlow(
        selectedRun.run_id,
        explainFlowItem.flow_id,
        {
          use_cache: !forceRecompute,
          force_recompute: forceRecompute,
        }
      );
      setLocalExplanation(res);
    } catch (err) {
      setLocalExplainError(extractStructuredApiError(err));
    } finally {
      setLocalExplainLoading(false);
    }
  };

  const handleComputeGlobalExplanation = async (forceRecompute = false) => {
    const hasActiveJob =
      globalExplainJob?.status === "queued" || globalExplainJob?.status === "running";
    if (!selectedRun || selectedRun.status !== "completed" || globalExplainLoading || hasActiveJob) {
      return;
    }
    setGlobalExplainLoading(true);
    setGlobalExplainError(null);
    try {
      const job = await detectionService.submitRunGlobalExplanationJob(selectedRun.run_id, {
        use_cache: !forceRecompute,
        force_recompute: forceRecompute,
      });
      setGlobalExplainJob(job);
      if (job.status === "completed") {
        if (job.result) {
          setGlobalExplanation(job.result);
        }
        setGlobalExplainLoading(false);
      } else if (job.status === "failed") {
        setGlobalExplainError({
          message: job.error_message ?? "Global SHAP background job failed.",
          errorCode: job.error_code ?? "GLOBAL_EXPLANATION_JOB_FAILED",
          statusCode: 500,
          details: null,
        });
        setGlobalExplainLoading(false);
      }
    } catch (err) {
      setGlobalExplainError(extractStructuredApiError(err));
      setGlobalExplainLoading(false);
    }
  };

  const handleSelectRun = (run: DetectionRunSummary) => {
    setSelectedRun(run);
    setPredictionFilters((prev) => ({ ...prev, offset: 0 }));
    const nextParams = new URLSearchParams(searchParams);
    nextParams.set("run_id", String(run.run_id));
    setSearchParams(nextParams, { replace: true });
  };

  const handleApplyFilters = (event: React.FormEvent) => {
    event.preventDefault();
    const limit = appliedFilters.limit ?? 10;
    setAppliedFilters(buildRunQuery(draftFilters, 0, limit));
  };

  const handleResetFilters = () => {
    setDraftFilters(EMPTY_DRAFT);
    setAppliedFilters({ offset: 0, limit: appliedFilters.limit ?? 10 });
    if (searchParams.has("dataset_id")) {
      const nextParams = new URLSearchParams(searchParams);
      nextParams.delete("dataset_id");
      setSearchParams(nextParams, { replace: true });
    }
  };

  const handleBackfillAlerts = async (run: DetectionRunSummary) => {
    setBackfillBusyRunId(run.run_id);
    setBackfillError(null);
    setBackfillResult(null);
    try {
      const result = await detectionService.generateRunAlerts(run.run_id);
      setBackfillResult(result);
      setConfirmBackfillRun(null);
      await loadRuns(appliedFilters, run.run_id);
    } catch (err) {
      setBackfillError(extractStructuredApiError(err));
    } finally {
      setBackfillBusyRunId(null);
    }
  };

  const handleDetectionCompleted = useCallback(
    (createdRun: DetectionRunDetailResponse) => {
      const nextParams = new URLSearchParams(searchParams);
      nextParams.set("run_id", String(createdRun.run_id));
      nextParams.set("dataset_id", String(createdRun.dataset_id));
      nextParams.set("graph_id", String(createdRun.graph_id));
      setSearchParams(nextParams, { replace: true });

      const nextFilters: DetectionRunsListParams = {
        dataset_id: createdRun.dataset_id,
        graph_id: createdRun.graph_id,
        offset: 0,
        limit: appliedFilters.limit ?? 10,
      };
      setDraftFilters({
        ...EMPTY_DRAFT,
        dataset_id: String(createdRun.dataset_id),
        graph_id: String(createdRun.graph_id),
      });
      setAppliedFilters(nextFilters);
      void loadRuns(nextFilters, createdRun.run_id);
    },
    [appliedFilters.limit, loadRuns, searchParams, setSearchParams]
  );

  useEffect(() => {
    return subscribeDatasetDeleted((deletedId) => {
      if (appliedFilters.dataset_id === deletedId) {
        const nextFilters: DetectionRunsListParams = {
          ...appliedFilters,
          dataset_id: undefined,
          graph_id: undefined,
          offset: 0,
        };
        setDraftFilters((prev) => ({ ...prev, dataset_id: "", graph_id: "" }));
        setAppliedFilters(nextFilters);
        void loadRuns(nextFilters, undefined);
      } else {
        void loadRuns(appliedFilters, selectedRun?.run_id ?? urlRunId);
      }
    });
  }, [appliedFilters, loadRuns, selectedRun?.run_id, urlRunId]);

  const currentLimit = appliedFilters.limit ?? 10;
  const currentOffset = appliedFilters.offset ?? 0;
  const hasMoreRuns = currentOffset + runs.length < runsTotal;

  return (
    <div className="space-y-6">
      <section className="flex flex-wrap items-end justify-between gap-4">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="page-title">Detection Results</h1>
          </div>
          <p className="caption">Run inference or inspect a previous result.</p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link
            to="/alerts"
            className="aegis-btn-base aegis-btn-primary inline-flex h-8 items-center gap-1.5 rounded-[18px] px-3.5 text-xs font-semibold"
          >
            Open Alert Queue
            <ArrowRight className="h-3.5 w-3.5" />
          </Link>
          <Button
            variant="secondary"
            size="sm"
            onClick={() =>
              void loadRuns(appliedFilters, selectedRun?.run_id ?? urlRunId)
            }
            disabled={runsLoading}
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${runsLoading ? "animate-spin" : ""}`}
            />
            Refresh
          </Button>
        </div>
      </section>

      <ModelDetectionWorkbench
        initialDatasetId={urlDatasetId}
        initialGraphId={urlGraphId}
        hasInvalidDatasetParam={hasInvalidDatasetParam}
        hasInvalidGraphParam={hasInvalidGraphParam}
        onDetectionCompleted={handleDetectionCompleted}
        onModelStatusChange={onModelStatusChange}
      />

      {backfillResult && (
        <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#C5D2C8] bg-[#EEF3EF] px-4 py-3 text-xs text-[#456451] shadow-ambient">
          <div className="flex items-start gap-2.5">
            <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#456451]" />
            <div>
              <p className="font-semibold">
                Alert Backfill Complete for Detection Run #{backfillResult.run_id}
              </p>
              <p className="mt-0.5 text-[#456451]">
                Created:{" "}
                <span className="font-mono font-semibold">
                  {backfillResult.created_count}
                </span>{" "}
                · Already persisted:{" "}
                <span className="font-mono font-semibold">
                  {backfillResult.existing_count}
                </span>{" "}
                · Policy-suppressed (cap/policy):{" "}
                <span className="font-mono font-semibold">
                  {backfillResult.suppressed_count}
                </span>{" "}
                · Total persisted for run:{" "}
                <span className="font-mono font-semibold">
                  {backfillResult.total_alerts_for_run}
                </span>
                {backfillResult.provenance_created
                  ? " · Provenance record backfilled"
                  : ""}
              </p>
            </div>
          </div>
          <Link
            to={`/alerts?detection_run_id=${backfillResult.run_id}`}
            className="aegis-btn-base aegis-btn-success rounded-[18px] px-3 py-1 text-xs font-medium"
          >
            View Run #{backfillResult.run_id} Alerts
          </Link>
        </div>
      )}

      {backfillError && (
        <div className="flex items-start gap-2.5 rounded-2xl border border-[#DFC4C0] bg-[#F7EEEC] px-4 py-3 text-xs text-[#8F504B] shadow-ambient">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
          <div>
            <p className="font-semibold">
              {backfillError.errorCode ?? "ALERT_BACKFILL_FAILED"}
              {backfillError.statusCode ? ` (HTTP ${backfillError.statusCode})` : ""}
            </p>
            <p className="mt-0.5 text-[#7F2333]">{backfillError.message}</p>
          </div>
        </div>
      )}

      {confirmBackfillRun && (
        <div id="backfill-check" className="aegis-glass-card aegis-glass-champagne rounded-2xl p-4 text-xs text-[#6B5733]">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="space-y-1">
              <p className="font-semibold text-[#263C33]">
                Generate Missing Alerts — Run #{confirmBackfillRun.run_id}
              </p>
              <p className="max-w-3xl leading-relaxed text-[#4B5951]">
                Check this run and create any missing alerts. Existing alerts will not be duplicated.
              </p>
            </div>
            <div className="flex items-center gap-2">
              <Button
                variant="secondary"
                size="sm"
                onClick={() => setConfirmBackfillRun(null)}
                disabled={backfillBusyRunId === confirmBackfillRun.run_id}
              >
                Cancel
              </Button>
              <Button
                variant="primary"
                size="sm"
                disabled={backfillBusyRunId === confirmBackfillRun.run_id}
                loading={backfillBusyRunId === confirmBackfillRun.run_id}
                onClick={() => void handleBackfillAlerts(confirmBackfillRun)}
              >
                <BellPlus className="h-3.5 w-3.5" />
                {backfillBusyRunId === confirmBackfillRun.run_id
                  ? "Generating alerts…"
                  : "Generate Alerts"}
              </Button>
            </div>
          </div>
        </div>
      )}

      <section className="paper">
        <div className="flex items-baseline justify-between gap-3">
          <h2>Detection history</h2>
          <span className="caption">{runsTotal} runs</span>
        </div>
        <details className="fold mt-4">
          <summary>Filters and page size</summary>
        <form onSubmit={handleApplyFilters} className="space-y-4">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4 xl:grid-cols-7">
            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Dataset ID
              </span>
              <input
                type="number"
                min={1}
                value={draftFilters.dataset_id}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, dataset_id: e.target.value }))
                }
                placeholder="Any"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Graph ID
              </span>
              <input
                type="number"
                min={1}
                value={draftFilters.graph_id}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, graph_id: e.target.value }))
                }
                placeholder="Any"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Status
              </span>
              <Select
                value={draftFilters.status}
                onChange={(value) =>
                  setDraftFilters((prev) => ({
                    ...prev,
                    status: value as "" | DetectionRunStatus,
                  }))
                }
                ariaLabel="Status"
                options={[
                  { value: "", label: "All Statuses" },
                  { value: "completed", label: "completed" },
                  { value: "running", label: "running" },
                  { value: "failed", label: "failed" }
                ]}
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Inference Mode
              </span>
              <Select
                value={draftFilters.inference_mode}
                onChange={(value) =>
                  setDraftFilters((prev) => ({
                    ...prev,
                    inference_mode: value as "" | InferenceMode,
                  }))
                }
                ariaLabel="Inference mode"
                options={[
                  { value: "", label: "All Modes" },
                  { value: "stage_a", label: "stage_a (Discovery)" },
                  { value: "stage_b", label: "stage_b (Adapted)" }
                ]}
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Experiment ID
              </span>
              <input
                type="text"
                value={draftFilters.experiment_id}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, experiment_id: e.target.value }))
                }
                placeholder="Exact ID"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Lineage ID
              </span>
              <input
                type="text"
                value={draftFilters.lineage_id}
                onChange={(e) =>
                  setDraftFilters((prev) => ({ ...prev, lineage_id: e.target.value }))
                }
                placeholder="Exact Lineage"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>

            <label className="block space-y-1.5 text-xs">
              <span className="text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
                Model Version ID
              </span>
              <input
                type="text"
                value={draftFilters.model_version_id}
                onChange={(e) =>
                  setDraftFilters((prev) => ({
                    ...prev,
                    model_version_id: e.target.value,
                  }))
                }
                placeholder="Exact Version"
                className="w-full rounded-xl border border-aegis-border bg-white px-3 py-2 text-xs text-aegis-ink placeholder:text-aegis-muted shadow-sm focus:border-[#53645A] focus:outline-none focus:ring-2 focus:ring-[#53645A]/15"
              />
            </label>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2">
              <Button type="submit" variant="primary" size="sm">
                <Filter className="h-3.5 w-3.5" />
                Apply Filters
              </Button>
              <Button
                type="button"
                variant="secondary"
                size="sm"
                onClick={handleResetFilters}
              >
                <RotateCcw className="h-3.5 w-3.5" />
                Reset
              </Button>
            </div>

            <label className="flex items-center gap-2 text-xs text-aegis-secondary">
              <span>Runs / page</span>
              <Select
                value={String(currentLimit)}
                onChange={(value) =>
                  setAppliedFilters((prev) => ({
                    ...prev,
                    limit: Number(value),
                    offset: 0,
                  }))
                }
                ariaLabel="Runs per page" className="!w-auto" size="sm"
                options={[
                  { value: "10", label: "10" },
                  { value: "25", label: "25" },
                  { value: "50", label: "50" }
                ]}
              />
            </label>
          </div>
        </form>
        </details>
        {runsError ? (
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] px-4 py-3 text-xs text-[#8F504B]">
            <div className="flex items-start gap-2.5">
              <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
              <div>
                <p className="font-semibold">
                  {runsError.errorCode ?? "DETECTION_RUNS_LOAD_FAILED"}
                  {runsError.statusCode ? ` (HTTP ${runsError.statusCode})` : ""}
                </p>
                <p className="mt-0.5 text-[#7F2333]">{runsError.message}</p>
              </div>
            </div>
            <Button
              variant="danger"
              size="sm"
              onClick={() =>
                void loadRuns(appliedFilters, selectedRun?.run_id ?? urlRunId)
              }
            >
              Retry
            </Button>
          </div>
        ) : runsLoading && runs.length === 0 ? (
          <div className="space-y-2.5">
            {[0, 1, 2].map((idx) => (
              <Skeleton key={idx} className="h-14 rounded-xl" />
            ))}
          </div>
        ) : runs.length === 0 ? (
          <div className="rounded-xl border border-dashed border-[#D9D5CB] bg-[#F7F6F1] px-4 py-10 text-center text-xs text-aegis-secondary">
            No detection runs found matching the active filters. Execute inference
            on a dataset graph above or adjust your filters.
          </div>
        ) : (
          <div className="space-y-4">
            <div className="run-list" aria-busy={runsLoading}>
                  {runs.map((run) => {
                    const isSelected = selectedRun?.run_id === run.run_id;
                    return (
                  <article key={run.run_id} aria-current={isSelected}>
                    <div>
                      <strong>#{run.run_id}</strong> <RunStatusBadge status={run.status} />
                      <p className="mt-1 font-medium">{run.dataset_filename ?? `Dataset #${run.dataset_id}`}</p>
                    </div>
                    <div>
                      {run.summary ? <>
                        <strong>{run.summary.total_flows.toLocaleString()} flows</strong>
                        <p className="caption mt-1">
                          <span className="text-success-700">{run.summary.normal_count.toLocaleString()} normal</span> ·{" "}
                          <span className="text-critical-700">{run.summary.known_attack_count.toLocaleString()} known</span>{" "}
                          {run.summary.novel_attack_count > 0 && `· ${run.summary.novel_attack_count.toLocaleString()} novel `}
                          · <span className="text-warning-700">{run.summary.unknown_count.toLocaleString()} unknown (unconfirmed)</span>
                        </p>
                      </> : run.error_code ?? "No summary"}
                    </div>
                    <span className="caption">{formatDateTime(run.created_at)}</span>
                    <Button disabled={runsLoading} variant={isSelected ? "primary" : "secondary"} size="sm"
                      onClick={() => {
                        handleSelectRun(run);
                        focusSection("inspected-run");
                      }}>{isSelected ? "Inspecting Run" : "Inspect"}</Button>
                  </article>
                );
              })}
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3 text-xs text-aegis-secondary">
              <p>
                Showing{" "}
                <span className="font-mono font-semibold text-aegis-ink">
                  {currentOffset + 1}–{currentOffset + runs.length}
                </span>{" "}
                of{" "}
                <span className="font-mono font-semibold text-aegis-ink">
                  {runsTotal}
                </span>{" "}
                runs
              </p>
              <div className="flex items-center gap-2">
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={currentOffset === 0 || runsLoading}
                  onClick={() =>
                    setAppliedFilters((prev) => ({
                      ...prev,
                      offset: Math.max(0, currentOffset - currentLimit),
                    }))
                  }
                >
                  <ChevronLeft className="h-3.5 w-3.5" />
                  Previous
                </Button>
                <Button
                  variant="secondary"
                  size="sm"
                  disabled={!hasMoreRuns || runsLoading}
                  onClick={() =>
                    setAppliedFilters((prev) => ({
                      ...prev,
                      offset: currentOffset + currentLimit,
                    }))
                  }
                >
                  Next
                  <ChevronRight className="h-3.5 w-3.5" />
                </Button>
              </div>
            </div>
          </div>
        )}
      </section>

      {selectedRun && (
        <section id="inspected-run" tabIndex={-1} className="space-y-4 scroll-mt-20">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2>Run #{selectedRun.run_id} · {selectedRun.dataset_filename ?? "Selected dataset"}</h2>
                            <div className="flex items-center gap-1.5">
                              <Link
                                to={`/alerts?detection_run_id=${selectedRun.run_id}`}
                                className="aegis-btn-base aegis-btn-pearl inline-flex items-center rounded-[16px] px-2.5 py-1 text-[11px] font-medium"
                              >
                                View Alerts
                              </Link>
                              {selectedRun.status === "completed" && (
                                <button
                                  type="button"
                                  onClick={() => {
                                    setBackfillError(null);
                                    setConfirmBackfillRun(selectedRun);
                                  requestAnimationFrame(() => document.getElementById("backfill-check")?.scrollIntoView({block:"center"}));
                                  }}
                                  className="aegis-btn-base aegis-btn-warning inline-flex items-center gap-1 rounded-[16px] px-2.5 py-1 text-[11px] font-medium"
                                >
                                  <BellPlus className="h-3 w-3" />
                                  Verify / Backfill
                                </button>
                              )}
                            </div>
          </div>
          {selectedRun.status === "completed" && selectedRun.summary && (
            <section className="aegis-glass-shell overflow-hidden rounded-[22px]">
              <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/60 bg-[#F7F5EF]/50 px-5 py-3">
                <span className="text-xs font-semibold uppercase tracking-[0.06em] text-[#263C33]">
                  Classification summary
                </span>
                <span className="font-mono text-[11px] text-[#557568]">
                  {selectedRun.summary.total_flows.toLocaleString()} evaluated flows
                </span>
              </div>
              <div className="grid gap-3 p-4 sm:grid-flow-col sm:auto-cols-fr [&>div]:flex [&>div]:items-center [&>div]:justify-between sm:[&>div]:block">
                <div className="aegis-glass-card aegis-glass-emerald rounded-2xl p-4">
                  <span className="caption">Normal</span>
                  <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#263C33]">
                    {selectedRun.summary.normal_count.toLocaleString()}
                  </p>
                </div>
                <div className="aegis-glass-card aegis-glass-burgundy rounded-2xl p-4">
                  <span className="caption">Known attacks</span>
                  <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#634144]">
                    {selectedRun.summary.known_attack_count.toLocaleString()}
                  </p>
                </div>
                <div className="aegis-glass-card aegis-glass-champagne rounded-2xl p-4">
                  <span className="caption">Unknown · Unconfirmed</span>
                  <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#6B5733]">
                    {selectedRun.summary.unknown_count.toLocaleString()}
                  </p>
                </div>
                {(selectedRun.model.inference_mode === "stage_b" ||
                  selectedRun.summary.novel_attack_count > 0) && (
                  <div className="aegis-glass-card aegis-glass-pearl rounded-2xl p-4">
                    <span className="caption">Novel attacks</span>
                    <p className="mt-1.5 font-mono text-2xl font-semibold tabular-nums text-[#6B5733]">
                      {selectedRun.summary.novel_attack_count.toLocaleString()}
                    </p>
                  </div>
                )}
              </div>
            </section>
          )}
          <details className="fold" open={selectedRun.status === "failed"}>
            <summary>Provenance and integrity</summary>
            <p className="caption">Dataset #{selectedRun.dataset_id} · Graph #{selectedRun.graph_id} · Graph run #{selectedRun.run_number} · Preparation #{selectedRun.preprocessing_run_id} · {selectedRun.model.experiment_name ?? selectedRun.model.experiment_id} · {selectedRun.duration_ms == null ? "Duration unavailable" : selectedRun.duration_ms.toFixed(1) + " ms"}</p>
          <Card
            title={`Run #${selectedRun.run_id} Provenance & Artifact Integrity`}
            subtitle="Read-only cryptographic digests and model configuration active at inference time."
            action={
              <Link
                to={`/alerts?detection_run_id=${selectedRun.run_id}`}
                className="aegis-btn-base aegis-btn-subtle inline-flex items-center gap-1.5 rounded-[18px] px-3 py-1 text-xs font-medium"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Triage Alerts From This Run
              </Link>
            }
          >
            <div className="grid grid-cols-1 gap-4 text-xs md:grid-cols-2 lg:grid-cols-4">
              <div className="aegis-glass-card aegis-glass-pearl space-y-1 rounded-2xl p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                  Experiment &amp; Version
                </p>
                <p className="font-mono font-semibold text-[#263C33]">
                  {selectedRun.model.experiment_id}
                </p>
                <p className="font-mono text-[#4B5951]">
                  Lineage: {selectedRun.model.lineage_id ?? "baseline"}
                </p>
                <p className="font-mono text-[#4B5951]">
                  Version: {selectedRun.model.model_version_id ?? "baseline"}
                </p>
              </div>

              <div className="aegis-glass-card aegis-glass-pearl space-y-1 rounded-2xl p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                  Stage &amp; Calibration
                </p>
                <p className="font-mono font-semibold text-[#263C33]">
                  Mode: {selectedRun.model.inference_mode}
                </p>
                <p className="font-mono text-[#4B5951]">
                  Protocol: {selectedRun.model.zero_day_protocol}
                </p>
                <p className="font-mono text-[#4B5951]">
                  Rejection Threshold: {selectedRun.model.threshold.toFixed(6)}
                </p>
              </div>

              <div className="aegis-glass-card aegis-glass-pearl space-y-1.5 rounded-2xl p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                  Cryptographic Digests
                </p>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[#4B5951]">Bundle:</span>
                  <ShortHash value={selectedRun.bundle_provenance_sha256} />
                </div>
                <div className="flex items-center justify-between gap-2">
                  <span className="text-[#4B5951]">Predictions:</span>
                  <ShortHash value={selectedRun.predictions_sha256} />
                </div>
              </div>

              <div className="aegis-glass-card aegis-glass-pearl space-y-1 rounded-2xl p-3.5">
                <p className="text-[11px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                  Alert Persistence Summary
                </p>
                <p className="font-mono font-semibold text-[#263C33]">
                  Generated: {selectedRun.alerts_generated_count ?? "Not persisted"}
                </p>
                <p className="font-mono text-[#4B5951]">
                  Policy-suppressed: {selectedRun.alerts_suppressed_count ?? "—"}
                </p>
                <p className="text-[#6A766E]">
                  Completed: {formatDateTime(selectedRun.completed_at)}
                </p>
              </div>
            </div>

            {selectedRun.error_message && (
              <div className="mt-4 rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] p-3 text-xs text-[#8F504B]">
                <span className="font-mono font-semibold">
                  {selectedRun.error_code ?? "RUN_ERROR"}:
                </span>{" "}
                {selectedRun.error_message}
              </div>
            )}
          </Card>
          </details>
          <details
            className="fold"
            open={predictionsFoldOpen}
            onToggle={(e) => setPredictionsFoldOpen(e.currentTarget.open)}
          >
            <summary>Flow predictions and local explanations</summary>
            <div className="space-y-6 pb-2">
              {urlFlowNotice && (
                <div
                  role="status"
                  className="flex items-center justify-between gap-3 rounded-xl border border-[#D9D5CB] bg-[#F7F6F1] px-4 py-2.5 text-xs text-[#4B5951]"
                >
                  <span>{urlFlowNotice}</span>
                  <button
                    type="button"
                    onClick={() => setUrlFlowNotice(null)}
                    className="font-medium text-[#263C33] underline-offset-2 hover:underline"
                  >
                    Dismiss
                  </button>
                </div>
              )}
              <RunPredictionsCard
                selectedRun={selectedRun}
                predictions={predictions}
                loading={predictionsLoading}
                error={predictionsError}
                filters={predictionFilters}
                onFiltersChange={setPredictionFilters}
                onRetry={() => void loadPredictions(selectedRun, predictionFilters)}
                selectedExplainFlowId={explainFlowItem?.flow_id ?? null}
                explainingFlowId={
                  localExplainLoading ? (explainFlowItem?.flow_id ?? null) : null
                }
                onExplainFlow={(flow) => void handleSelectFlowToExplain(flow)}
              />

              {explainFlowItem && (
                <div ref={localExplainPanelRef}>
                  <FlowExplanationPanel
                    runId={selectedRun.run_id}
                    selectedFlow={explainFlowItem}
                    explanation={localExplanation}
                    loading={localExplainLoading}
                    error={localExplainError}
                    onCompute={(force) => void handleComputeLocalExplanation(force)}
                    onClose={() => {
                      setExplainFlowItem(null);
                      setLocalExplanation(null);
                      setLocalExplainError(null);
                    }}
                  />
                </div>
              )}
            </div>
          </details>
          <details className="fold">
            <summary>Global SHAP explanation</summary>
          <GlobalShapCard
            selectedRun={selectedRun}
            globalExplanation={globalExplanation}
            globalJob={globalExplainJob}
            loading={globalExplainLoading}
            error={globalExplainError}
            onComputeGlobal={(force) => void handleComputeGlobalExplanation(force)}
          />
          </details>
        </section>
      )}
    </div>
  );
}
