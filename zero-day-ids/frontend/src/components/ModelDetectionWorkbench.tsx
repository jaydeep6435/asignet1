import { Select } from "@/components/ui/Select";
import { useCallback, useEffect, useMemo, useState } from "react";
import {
  AlertTriangle,
  CheckCircle2,
  Cpu,
  Info,
  Play,
  PowerOff,
  RefreshCw,
} from "lucide-react";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";
import { Button } from "@/components/ui/Button";
import { Skeleton } from "@/components/ui/Skeleton";
import {
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import { detectionService } from "@/services/detectionService";
import { modelService } from "@/services/modelService";
import { trafficService } from "@/services/trafficService";
import { subscribeDatasetDeleted } from "@/utils/datasetSync";
import type { DetectionRunDetailResponse } from "@/types/detection";
import type {
  BaselineExperimentSummary,
  ModelStatusResponse,
} from "@/types/model";
import type {
  TrafficDatasetResponse,
  TrafficGraphResponse,
} from "@/types/traffic";
import { formatDateTime } from "@/utils/formatters";

const MAX_INFERENCE_EDGES = 20_000;

interface ModelDetectionWorkbenchProps {
  initialDatasetId?: number;
  initialGraphId?: number;
  hasInvalidDatasetParam: boolean;
  hasInvalidGraphParam: boolean;
  onDetectionCompleted: (run: DetectionRunDetailResponse) => void;
  onModelStatusChange?: () => Promise<void> | void;
}

function WorkbenchErrorBanner({
  title,
  error,
}: {
  title: string;
  error: StructuredApiError;
}) {
  return (
    <div
      role="alert"
      className="rounded-xl border border-[#DFC4C0] bg-[#F7EEEC] p-3.5 text-xs text-[#8F504B]"
    >
      <div className="flex items-start gap-2.5">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#8F504B]" />
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold text-[#7F1D2E]">{title}</span>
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
          <p className="break-words text-[#7F2333]">{error.message}</p>
        </div>
      </div>
    </div>
  );
}

export function ModelDetectionWorkbench({
  initialDatasetId,
  initialGraphId,
  hasInvalidDatasetParam,
  hasInvalidGraphParam,
  onDetectionCompleted,
  onModelStatusChange,
}: ModelDetectionWorkbenchProps) {
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(
    null
  );
  const [experiments, setExperiments] = useState<BaselineExperimentSummary[]>(
    []
  );
  const [modelsLoading, setModelsLoading] = useState(true);
  const [modelsError, setModelsError] = useState<StructuredApiError | null>(
    null
  );
  const [loadingExperimentId, setLoadingExperimentId] = useState<string | null>(
    null
  );
  const [unloadingModel, setUnloadingModel] = useState(false);
  const [lifecycleError, setLifecycleError] =
    useState<StructuredApiError | null>(null);

  const [datasets, setDatasets] = useState<TrafficDatasetResponse[]>([]);
  const [graphs, setGraphs] = useState<TrafficGraphResponse[]>([]);
  const [selectedDatasetId, setSelectedDatasetId] = useState<string>(
    initialDatasetId ? String(initialDatasetId) : ""
  );
  const [selectedGraphId, setSelectedGraphId] = useState<string>(
    initialGraphId ? String(initialGraphId) : ""
  );
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [graphsLoading, setGraphsLoading] = useState(false);

  const [runningDetection, setRunningDetection] = useState(false);
  const [detectionError, setDetectionError] =
    useState<StructuredApiError | null>(null);
  const [lastTriggeredRun, setLastTriggeredRun] =
    useState<DetectionRunDetailResponse | null>(null);

  const loadModelState = useCallback(async () => {
    setModelsLoading(true);
    setModelsError(null);
    try {
      const [statusRes, expRes] = await Promise.all([
        modelService.getModelStatus(),
        modelService.listExperiments(),
      ]);
      setModelStatus(statusRes);
      setExperiments(expRes.experiments);
    } catch (err) {
      setModelsError(extractStructuredApiError(err));
    } finally {
      setModelsLoading(false);
    }
  }, []);

  const loadDatasets = useCallback(async () => {
    setDatasetsLoading(true);
    try {
      const res = await trafficService.listDatasets();
      setDatasets(res.datasets);
    } catch {
      // Keep manual numeric ID entry usable if library fetch fails temporarily
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const parsedDatasetId = useMemo(() => {
    const trimmed = selectedDatasetId.trim();
    if (!trimmed) {
      return undefined;
    }
    const num = Number(trimmed);
    return Number.isInteger(num) && num > 0 ? num : undefined;
  }, [selectedDatasetId]);

  const parsedGraphId = useMemo(() => {
    const trimmed = selectedGraphId.trim();
    if (!trimmed) {
      return undefined;
    }
    const num = Number(trimmed);
    return Number.isInteger(num) && num > 0 ? num : undefined;
  }, [selectedGraphId]);

  const loadGraphsForDataset = useCallback(async (datasetId: number) => {
    setGraphsLoading(true);
    try {
      const res = await trafficService.listGraphs(datasetId);
      setGraphs(res.graphs);
      setSelectedGraphId((prev) => {
        if (prev && res.graphs.some((g) => String(g.id) === prev)) {
          return prev;
        }
        const latestCompleted = res.graphs.find((g) => g.status === "completed");
        return latestCompleted ? String(latestCompleted.id) : prev;
      });
    } catch {
      setGraphs([]);
    } finally {
      setGraphsLoading(false);
    }
  }, []);

  useEffect(() => {
    void Promise.all([loadModelState(), loadDatasets()]);
  }, [loadModelState, loadDatasets]);

  useEffect(() => {
    if (parsedDatasetId !== undefined) {
      void loadGraphsForDataset(parsedDatasetId);
    } else {
      setGraphs([]);
    }
  }, [parsedDatasetId, loadGraphsForDataset]);

  useEffect(() => {
    return subscribeDatasetDeleted((deletedId) => {
      if (parsedDatasetId === deletedId) {
        setSelectedDatasetId("");
        setSelectedGraphId("");
        setGraphs([]);
      }
      void loadDatasets();
    });
  }, [loadDatasets, parsedDatasetId]);

  const handleLoadExperiment = async (experimentId: string) => {
    if (loadingExperimentId !== null || unloadingModel) {
      return;
    }
    setLoadingExperimentId(experimentId);
    setLifecycleError(null);
    try {
      await modelService.loadModel({
        experiment_id: experimentId,
        verify_checksums: true,
      });
      await Promise.all([loadModelState(), onModelStatusChange?.()]);
    } catch (err) {
      setLifecycleError(extractStructuredApiError(err));
      await loadModelState();
    } finally {
      setLoadingExperimentId(null);
    }
  };

  const handleUnloadModel = async () => {
    if (loadingExperimentId !== null || unloadingModel) {
      return;
    }
    setUnloadingModel(true);
    setLifecycleError(null);
    try {
      await modelService.unloadModel();
      await Promise.all([loadModelState(), onModelStatusChange?.()]);
    } catch (err) {
      setLifecycleError(extractStructuredApiError(err));
      await loadModelState();
    } finally {
      setUnloadingModel(false);
    }
  };

  const selectedGraphObj = useMemo(
    () => graphs.find((g) => g.id === parsedGraphId) ?? null,
    [graphs, parsedGraphId]
  );

  const isModelLoaded = modelStatus?.status === "loaded";
  const graphExceedsInferenceLimit =
    selectedGraphObj !== null &&
    selectedGraphObj.edge_count > MAX_INFERENCE_EDGES;
  const graphNotCompleted =
    selectedGraphObj !== null && selectedGraphObj.status !== "completed";

  const validationErrorMessage = useMemo(() => {
    if (parsedDatasetId === undefined) {
      return "Select or enter a valid positive Dataset ID.";
    }
    if (parsedGraphId === undefined) {
      return "Select or enter a valid positive Graph ID.";
    }
    if (!isModelLoaded) {
      return "Load a compatible trained model before running detection.";
    }
    if (graphNotCompleted) {
      return `Graph #${parsedGraphId} is in '${selectedGraphObj?.status}' status and is not ready for inference.`;
    }
    if (graphExceedsInferenceLimit) {
      return `Graph #${parsedGraphId} has ${selectedGraphObj?.edge_count.toLocaleString()} edges, exceeding the ${MAX_INFERENCE_EDGES.toLocaleString()}-edge inference limit. Build a bounded chronological window on Traffic Analysis first.`;
    }
    return null;
  }, [
    parsedDatasetId,
    parsedGraphId,
    isModelLoaded,
    graphNotCompleted,
    graphExceedsInferenceLimit,
    selectedGraphObj,
  ]);

  const handleRunDetection = async () => {
    if (
      runningDetection ||
      parsedDatasetId === undefined ||
      parsedGraphId === undefined ||
      !isModelLoaded ||
      graphNotCompleted ||
      graphExceedsInferenceLimit
    ) {
      return;
    }

    setRunningDetection(true);
    setDetectionError(null);
    setLastTriggeredRun(null);
    try {
      const result = await detectionService.runDetection({
        dataset_id: parsedDatasetId,
        graph_id: parsedGraphId,
        auto_build_graph: false,
        include_predictions: true,
        prediction_limit: 100,
      });
      setLastTriggeredRun(result);
      onDetectionCompleted(result);
    } catch (err) {
      setDetectionError(extractStructuredApiError(err));
    } finally {
      setRunningDetection(false);
    }
  };

  return (
    <div className="grid items-start gap-5 lg:grid-cols-12">
      <div className="lg:col-span-5">
        <Card title="Active model"
          action={
            <div className="flex items-center gap-2">
              <StatusBadge
                variant={isModelLoaded ? "success" : "neutral"}
                label={
                  modelsLoading
                    ? "Checking..."
                    : isModelLoaded
                      ? modelStatus?.inference_mode === "stage_b" ? "Loaded · Stage B" : "Loaded · Stage A"
                      : "Unloaded"
                }
                dot={!modelsLoading}
              />
              <Button
                variant="secondary"
                size="sm"
                onClick={() => void loadModelState()}
                disabled={modelsLoading}
              >
                <RefreshCw
                  className={`h-3 w-3 ${modelsLoading ? "animate-spin" : ""}`}
                />
                Refresh
              </Button>
            </div>
          }
        >
          <div className="space-y-4">
            {modelsError && (
              <WorkbenchErrorBanner
                title="Failed to query model service"
                error={modelsError}
              />
            )}
            {lifecycleError && (
              <WorkbenchErrorBanner
                title="Model lifecycle action failed"
                error={lifecycleError}
              />
            )}

            <div className="flex items-start gap-3">
              <Cpu size={18} className="mt-1 shrink-0" />
              <div className="min-w-0">
                <p className="font-medium">{modelStatus?.experiment_id ?? modelStatus?.experiment_name ?? (modelsLoading ? "Checking runtime" : "No active model")}</p>
                {isModelLoaded && modelStatus && <p className="caption mt-1">
                  {modelStatus.checksums_verified ? "Integrity verified" : "Integrity unverified"} · Threshold {modelStatus.threshold?.toFixed(6) ?? "Unavailable"}
                </p>}
              </div>
            </div>
            <details className="fold" key={isModelLoaded ? "active" : "idle"} open={!isModelLoaded}>
              <summary>Model details and selection</summary>
              <div className="space-y-4">
                {isModelLoaded && (
                  <Button
                    variant="danger"
                    size="sm"
                    disabled={unloadingModel || loadingExperimentId !== null}
                    loading={unloadingModel}
                    onClick={() => void handleUnloadModel()}
                  >
                    {!unloadingModel && <PowerOff className="h-3 w-3" />}
                    {unloadingModel ? "Unloading..." : "Unload Model"}
                  </Button>
                )}
              {isModelLoaded && modelStatus && (
                <div className="mt-3 grid grid-cols-2 gap-3 border-t border-[#C5D2C8] pt-3 text-[11px]">
                  <div>
                    <span className="font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                      Checkpoint
                    </span>
                    <p className="mt-0.5 font-mono font-medium text-aegis-ink">
                      {modelStatus.checkpoint_filename ?? "—"}
                    </p>
                  </div>
                  <div>
                    <span className="font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                      Threshold
                    </span>
                    <p className="mt-0.5 font-mono font-medium text-aegis-ink">
                      {modelStatus.threshold !== null
                        ? modelStatus.threshold.toFixed(6)
                        : "—"}
                    </p>
                  </div>
                  <div>
                    <span className="font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                      Known Classes
                    </span>
                    <p className="mt-0.5 font-mono font-medium text-aegis-ink">
                      {modelStatus.known_classes.length > 0
                        ? modelStatus.known_classes.join(", ")
                        : "—"}
                    </p>
                  </div>
                  <div>
                    <span className="font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                      Integrity
                    </span>
                    <p className="mt-0.5 font-mono font-semibold text-[#456451]">
                      {modelStatus.checksums_verified
                        ? "SHA-256 Verified"
                        : "Unverified"}
                    </p>
                  </div>
                </div>
              )}
            {modelsLoading && experiments.length === 0 ? (
              <div className="space-y-2.5">
                <Skeleton className="h-16 rounded-xl" />
                <Skeleton className="h-16 rounded-xl" />
              </div>
            ) : experiments.length === 0 ? (
              <div className="rounded-xl border border-dashed border-[#D9D5CB] bg-[#F7F6F1] p-5 text-center text-xs text-aegis-secondary">
                No trained experiments discovered in the configured experiments
                directory.
              </div>
            ) : (
              <div className="space-y-2.5">
                {experiments.map((exp) => {
                  const isActive =
                    isModelLoaded &&
                    modelStatus?.experiment_id === exp.experiment_id;
                  const isLoadingThis = loadingExperimentId === exp.experiment_id;
                  const canLoad =
                    exp.has_valid_manifest &&
                    loadingExperimentId === null &&
                    !unloadingModel;

                  return (
                    <div
                      key={exp.experiment_id}
                      className={`aegis-glass-card rounded-2xl p-3.5 text-xs ${
                        isActive
                          ? "aegis-glass-emerald"
                          : "aegis-glass-pearl"
                      }`}
                    >
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <span className="font-mono font-semibold text-aegis-ink">
                              {exp.experiment_id}
                            </span>
                            {exp.experiment_name && (
                              <span className="text-aegis-secondary">
                                ({exp.experiment_name})
                              </span>
                            )}
                            <StatusBadge
                              variant={
                                exp.has_valid_manifest ? "info" : "error"
                              }
                              label={
                                exp.has_valid_manifest
                                  ? "Compatible"
                                  : "Incompatible"
                              }
                            />
                            {isActive && (
                              <StatusBadge variant="success" label="Active" dot />
                            )}
                          </div>
                          <p className="mt-1.5 font-mono text-[11px] text-aegis-secondary">
                            arch={exp.model_architecture ?? "—"} · proto=
                            {exp.zero_day_protocol ?? "—"} · classes=[
                            {exp.known_classes.join(", ")}] · created{" "}
                            {formatDateTime(exp.created_at)}
                          </p>
                          {!exp.has_valid_manifest && exp.error_summary && (
                            <p className="mt-1.5 text-[11px] font-medium text-[#8F504B]">
                              Incompatible: {exp.error_summary}
                            </p>
                          )}
                        </div>

                        <Button
                          variant={isActive ? "secondary" : "primary"}
                          size="sm"
                          disabled={!canLoad || isActive}
                          loading={isLoadingThis}
                          onClick={() =>
                            void handleLoadExperiment(exp.experiment_id)
                          }
                        >
                          {isLoadingThis
                            ? "Loading..."
                            : isActive
                              ? "Loaded"
                              : "Load Model"}
                        </Button>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
              </div>
            </details>
          </div>
        </Card>
      </div>

      <div className="lg:col-span-7">
        <Card title="Run detection" subtitle="Choose a prepared dataset and a graph of up to 20,000 edges.">
          <div className="space-y-4">
            {(hasInvalidDatasetParam || hasInvalidGraphParam) && (
              <div
                role="alert"
                className="rounded-xl border border-[#F5DAA6] bg-[#FEF8EC] p-3 text-xs text-[#8D5D12]"
              >
                Invalid query parameter ignored:{" "}
                {hasInvalidDatasetParam ? "dataset_id " : ""}
                {hasInvalidGraphParam ? "graph_id" : ""} must be positive
                integers.
              </div>
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
              <div>
                <label
                  htmlFor="run-det-dataset-select"
                  className="block text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted"
                >
                  Target Dataset
                </label>
                <Select
                  id="run-det-dataset-select"
                  value={selectedDatasetId}
                  disabled={datasetsLoading || runningDetection}
                  onChange={(value) => {
                    setSelectedDatasetId(value);
                    setSelectedGraphId("");
                  }}
                  ariaLabel="Target dataset" className="mt-1.5"
                  options={[
                    { value: "", label: "Select dataset..." },
                    ...datasets.map(ds => ({ value: String(ds.id), label: `#${ds.id} - ${ds.filename} (${ds.status})` })),
                    ...(parsedDatasetId !== undefined && !datasets.some(d => d.id === parsedDatasetId) ? [{ value: String(parsedDatasetId), label: `Dataset #${parsedDatasetId}` }] : [])
                  ]}
                />
              </div>

              <div>
                <label
                  htmlFor="run-det-graph-select"
                  className="block text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted"
                >
                  Target Graph
                </label>
                <Select
                  id="run-det-graph-select"
                  value={selectedGraphId}
                  disabled={
                    parsedDatasetId === undefined ||
                    graphsLoading ||
                    runningDetection
                  }
                  onChange={(value) => setSelectedGraphId(value)}
                  ariaLabel="Target graph" className="mt-1.5"
                  options={[
                    { value: "", label: "Select graph..." },
                    ...graphs.map(g => ({ value: String(g.id), label: `Graph #${g.graph_number} (ID ${g.id} / ${g.edge_count.toLocaleString()} edges / ${g.window_strategy})` })),
                    ...(parsedGraphId !== undefined && !graphs.some(g => g.id === parsedGraphId) ? [{ value: String(parsedGraphId), label: `Graph ID #${parsedGraphId}` }] : [])
                  ]}
                />
              </div>
            </div>

            {selectedGraphObj && (
              <div className="aegis-glass-inset grid grid-cols-3 gap-2 rounded-2xl p-3 text-xs">
                <div>
                  <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                    Strategy
                  </span>
                  <p className="mt-0.5 font-mono font-medium text-aegis-ink">
                    {selectedGraphObj.window_strategy}
                  </p>
                </div>
                <div>
                  <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                    Edge Count
                  </span>
                  <p
                    className={`mt-0.5 font-mono font-semibold tabular-nums ${
                      graphExceedsInferenceLimit
                        ? "text-[#8F504B]"
                        : "text-aegis-ink"
                    }`}
                  >
                    {selectedGraphObj.edge_count.toLocaleString()} / 20,000
                  </p>
                </div>
                <div>
                  <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-aegis-muted">
                    Graph Status
                  </span>
                  <p className="mt-0.5 font-mono font-medium text-aegis-ink">
                    {selectedGraphObj.status}
                  </p>
                </div>
              </div>
            )}

            {validationErrorMessage && (selectedDatasetId || selectedGraphId) && (
              <div className="flex items-start gap-2 rounded-xl border border-[#F5DAA6] bg-[#FEF8EC] p-3 text-xs text-[#8D5D12]">
                <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#896936]" />
                <span>{validationErrorMessage}</span>
              </div>
            )}

            {detectionError && (
              <WorkbenchErrorBanner
                title="Detection execution failed"
                error={detectionError}
              />
            )}

            {lastTriggeredRun && (
              <div className="rounded-xl border border-[#C5D2C8] bg-[#EEF3EF] p-3.5 text-xs text-[#456451]">
                <div className="flex items-center gap-2 font-semibold">
                  <CheckCircle2 className="h-4 w-4 shrink-0 text-[#456451]" />
                  <span>
                    Detection Run #{lastTriggeredRun.run_id} (
                    {lastTriggeredRun.status})
                  </span>
                </div>
                {lastTriggeredRun.summary && (
                  <p className="mt-1 font-mono text-[11px] text-[#456451]">
                    Total={lastTriggeredRun.summary.total_flows} · NORMAL=
                    {lastTriggeredRun.summary.normal_count} · KNOWN_ATTACK=
                    {lastTriggeredRun.summary.known_attack_count} · UNKNOWN=
                    {lastTriggeredRun.summary.unknown_count}
                    {lastTriggeredRun.summary.novel_attack_count > 0
                      ? ` · NOVEL_ATTACK=${lastTriggeredRun.summary.novel_attack_count}`
                      : ""}
                  </p>
                )}
              </div>
            )}

            <Button
              variant="primary"
              size="md"
              disabled={runningDetection || validationErrorMessage !== null}
              loading={runningDetection}
              onClick={() => void handleRunDetection()}
              className="w-full"
            >
              {!runningDetection && <Play className="h-3.5 w-3.5" />}
              {runningDetection ? "Running Detection..." : "Run Detection"}
            </Button>
          </div>
        </Card>
      </div>
    </div>
  );
}
