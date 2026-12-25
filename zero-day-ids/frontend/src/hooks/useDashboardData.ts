import { useCallback, useEffect, useRef, useState } from "react";
import { alertService } from "@/services/alertService";
import {
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import { detectionService } from "@/services/detectionService";
import { modelService } from "@/services/modelService";
import type { AlertSummary, AlertSummaryStatsResponse } from "@/types/alert";
import type { DetectionRunSummary } from "@/types/detection";
import type { BaselineExperimentListResponse } from "@/types/model";
import { subscribeDatasetDeleted } from "@/utils/datasetSync";

const DETECTION_RUNS_WINDOW_LIMIT = 100;
const RECENT_ALERTS_LIMIT = 5;
const RECENT_RUNS_LIMIT = 5;

export interface DashboardTrafficStats {
  totalFlows: number;
  normalFlows: number;
  knownAttacks: number;
  novelAttacks: number;
  unknownCandidates: number;
  completedRunsInWindow: number;
  failedRunsInWindow: number;
  runningRunsInWindow: number;
  totalRunsInSystem: number;
  windowRunsCount: number;
  windowLimit: number;
  isTruncatedWindow: boolean;
}

export interface DashboardSectionState<T> {
  data: T;
  loading: boolean;
  error: StructuredApiError | null;
}

export interface UseDashboardDataResult {
  trafficStats: DashboardTrafficStats | null;
  recentRuns: DetectionRunSummary[];
  detectionsLoading: boolean;
  detectionsError: StructuredApiError | null;
  alertSummary: DashboardSectionState<AlertSummaryStatsResponse | null>;
  recentAlerts: DashboardSectionState<{ items: AlertSummary[]; total: number } | null>;
  experiments: DashboardSectionState<BaselineExperimentListResponse | null>;
  lastSyncedAt: string | null;
  isRefreshingAny: boolean;
  refreshAll: () => Promise<void>;
  retryDetections: () => Promise<void>;
  retryAlertSummary: () => Promise<void>;
  retryRecentAlerts: () => Promise<void>;
  retryExperiments: () => Promise<void>;
}

function aggregateCompletedRuns(
  runs: DetectionRunSummary[],
  totalRunsInSystem: number
): DashboardTrafficStats {
  let totalFlows = 0;
  let normalFlows = 0;
  let knownAttacks = 0;
  let novelAttacks = 0;
  let unknownCandidates = 0;
  let completedRunsInWindow = 0;
  let failedRunsInWindow = 0;
  let runningRunsInWindow = 0;

  for (const run of runs) {
    if (run.status === "failed") {
      failedRunsInWindow += 1;
      continue;
    }
    if (run.status === "running") {
      runningRunsInWindow += 1;
      continue;
    }
    if (run.status === "completed" && run.summary !== null) {
      completedRunsInWindow += 1;
      totalFlows += run.summary.total_flows;
      normalFlows += run.summary.normal_count;
      knownAttacks += run.summary.known_attack_count;
      novelAttacks += run.summary.novel_attack_count;
      unknownCandidates += run.summary.unknown_count;
    }
  }

  return {
    totalFlows,
    normalFlows,
    knownAttacks,
    novelAttacks,
    unknownCandidates,
    completedRunsInWindow,
    failedRunsInWindow,
    runningRunsInWindow,
    totalRunsInSystem,
    windowRunsCount: runs.length,
    windowLimit: DETECTION_RUNS_WINDOW_LIMIT,
    isTruncatedWindow: totalRunsInSystem > runs.length,
  };
}

export function useDashboardData(): UseDashboardDataResult {
  const [trafficStats, setTrafficStats] = useState<DashboardTrafficStats | null>(
    null
  );
  const [recentRuns, setRecentRuns] = useState<DetectionRunSummary[]>([]);
  const [detectionsLoading, setDetectionsLoading] = useState(true);
  const [detectionsError, setDetectionsError] =
    useState<StructuredApiError | null>(null);

  const [alertSummary, setAlertSummary] = useState<
    DashboardSectionState<AlertSummaryStatsResponse | null>
  >({
    data: null,
    loading: true,
    error: null,
  });

  const [recentAlerts, setRecentAlerts] = useState<
    DashboardSectionState<{ items: AlertSummary[]; total: number } | null>
  >({
    data: null,
    loading: true,
    error: null,
  });

  const [experiments, setExperiments] = useState<
    DashboardSectionState<BaselineExperimentListResponse | null>
  >({
    data: null,
    loading: true,
    error: null,
  });

  const [lastSyncedAt, setLastSyncedAt] = useState<string | null>(null);

  const runsSeqRef = useRef(0);
  const summarySeqRef = useRef(0);
  const alertsSeqRef = useRef(0);
  const experimentsSeqRef = useRef(0);

  const fetchDetections = useCallback(async () => {
    const seq = ++runsSeqRef.current;
    setDetectionsLoading(true);
    setDetectionsError(null);
    try {
      const resp = await detectionService.listRuns({
        offset: 0,
        limit: DETECTION_RUNS_WINDOW_LIMIT,
      });
      if (seq !== runsSeqRef.current) {
        return;
      }
      setTrafficStats(aggregateCompletedRuns(resp.runs, resp.total));
      setRecentRuns(resp.runs.slice(0, RECENT_RUNS_LIMIT));
      setDetectionsError(null);
    } catch (err) {
      if (seq !== runsSeqRef.current) {
        return;
      }
      setDetectionsError(extractStructuredApiError(err));
    } finally {
      if (seq === runsSeqRef.current) {
        setDetectionsLoading(false);
      }
    }
  }, []);

  const fetchAlertSummary = useCallback(async () => {
    const seq = ++summarySeqRef.current;
    setAlertSummary((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await alertService.getAlertSummary();
      if (seq !== summarySeqRef.current) {
        return;
      }
      setAlertSummary({ data, loading: false, error: null });
    } catch (err) {
      if (seq !== summarySeqRef.current) {
        return;
      }
      setAlertSummary((prev) => ({
        data: prev.data,
        loading: false,
        error: extractStructuredApiError(err),
      }));
    }
  }, []);

  const fetchRecentAlerts = useCallback(async () => {
    const seq = ++alertsSeqRef.current;
    setRecentAlerts((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const page = await alertService.listAlerts({
        sort_by: "created_at",
        sort_order: "desc",
        offset: 0,
        limit: RECENT_ALERTS_LIMIT,
      });
      if (seq !== alertsSeqRef.current) {
        return;
      }
      setRecentAlerts({
        data: { items: page.alerts, total: page.total },
        loading: false,
        error: null,
      });
    } catch (err) {
      if (seq !== alertsSeqRef.current) {
        return;
      }
      setRecentAlerts((prev) => ({
        data: prev.data,
        loading: false,
        error: extractStructuredApiError(err),
      }));
    }
  }, []);

  const fetchExperiments = useCallback(async () => {
    const seq = ++experimentsSeqRef.current;
    setExperiments((prev) => ({ ...prev, loading: true, error: null }));
    try {
      const data = await modelService.listExperiments();
      if (seq !== experimentsSeqRef.current) {
        return;
      }
      setExperiments({ data, loading: false, error: null });
    } catch (err) {
      if (seq !== experimentsSeqRef.current) {
        return;
      }
      setExperiments((prev) => ({
        data: prev.data,
        loading: false,
        error: extractStructuredApiError(err),
      }));
    }
  }, []);

  const refreshAll = useCallback(async () => {
    await Promise.allSettled([
      fetchDetections(),
      fetchAlertSummary(),
      fetchRecentAlerts(),
      fetchExperiments(),
    ]);
    setLastSyncedAt(new Date().toISOString());
  }, [fetchAlertSummary, fetchDetections, fetchExperiments, fetchRecentAlerts]);

  useEffect(() => {
    void refreshAll();
  }, [refreshAll]);

  useEffect(() => {
    return subscribeDatasetDeleted(() => {
      void refreshAll();
    });
  }, [refreshAll]);

  const isRefreshingAny =
    detectionsLoading ||
    alertSummary.loading ||
    recentAlerts.loading ||
    experiments.loading;

  return {
    trafficStats,
    recentRuns,
    detectionsLoading,
    detectionsError,
    alertSummary,
    recentAlerts,
    experiments,
    lastSyncedAt,
    isRefreshingAny,
    refreshAll,
    retryDetections: fetchDetections,
    retryAlertSummary: fetchAlertSummary,
    retryRecentAlerts: fetchRecentAlerts,
    retryExperiments: fetchExperiments,
  };
}
