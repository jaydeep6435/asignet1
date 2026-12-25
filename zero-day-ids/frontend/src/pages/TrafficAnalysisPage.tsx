import {
  useCallback,
  useEffect,
  useMemo,
  useState,
} from "react";
import {
  ArrowRight,
  CheckCircle2,
  Database,
  FileSpreadsheet,
  Info,
  Network,
  Play,
  RefreshCw,
  Trash2,
  UploadCloud,
} from "lucide-react";
import { Card } from "@/components/Card";
import { ShortHash } from "@/components/SocBadges";
import { StatusBadge } from "@/components/StatusBadge";
import { NetworkGraphExplorer } from "@/components/traffic/NetworkGraphExplorer";
import {
  Button,
  ButtonLink,
  Checkbox,
  ConfirmDialog,
  Dropzone,
  EmptyState,
  ErrorState,
  IconButton,
  MetricStrip,
  MetricTile,
  NumberField,
  PageHeader,
  ProgressBar,
  RadioCard,
  Select,
  Skeleton,
  TextField,
  Tooltip,
  useToast,
  type SelectOption,
} from "@/components/ui";
import {
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import { trafficService } from "@/services/trafficService";
import type {
  DatasetProcessingStatusResponse,
  DatasetProfileSummary,
  DatasetStatus,
  GraphWindowStrategy,
  PreprocessingRunResponse,
  TrafficDatasetResponse,
  TrafficGraphResponse,
} from "@/types/traffic";
import { formatDateTime, formatEpochSeconds } from "@/utils/formatters";
import { emitDatasetDeleted, subscribeDatasetDeleted } from "@/utils/datasetSync";

const ALLOWED_EXTENSIONS = [".csv", ".pcap", ".pcapng"] as const;
const MAX_INFERENCE_EDGES = 20_000;
const DEFAULT_MAX_UPLOAD_MB = (() => {
  const raw = Number(import.meta.env.VITE_MAX_UPLOAD_SIZE_MB);
  return Number.isFinite(raw) && raw > 0 ? raw : 500;
})();

const ENCODING_OPTIONS: SelectOption[] = [
  {
    value: "",
    label: "Profile Default / Auto",
    description: "Use the selected dataset profile's default encoding and fallbacks",
  },
  {
    value: "utf-8-sig",
    label: "utf-8-sig",
    description: "UTF-8 with optional BOM (standard Excel / CIC exports)",
  },
  {
    value: "utf-8",
    label: "utf-8",
    description: "Standard UTF-8 without BOM",
  },
  {
    value: "cp1252",
    label: "cp1252",
    description: "Windows-1252 legacy encoding (common in raw CIC-IDS2017)",
  },
];

function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) {
    return "—";
  }
  if (bytes < 1024) {
    return `${bytes} B`;
  }
  if (bytes < 1024 * 1024) {
    return `${(bytes / 1024).toFixed(1)} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function getFileExtension(filename: string): string {
  const dot = filename.lastIndexOf(".");
  return dot >= 0 ? filename.slice(dot).toLowerCase() : "";
}

function datasetStatusVariant(
  status: DatasetStatus
): "neutral" | "info" | "success" | "warning" | "error" {
  switch (status) {
    case "graph_ready":
      return "success";
    case "preprocessed":
      return "info";
    case "processing":
      return "warning";
    case "failed":
      return "error";
    default:
      return "neutral";
  }
}

export function TrafficAnalysisPage() {
  const { toast } = useToast();

  const [profiles, setProfiles] = useState<DatasetProfileSummary[]>([]);
  const [profilesLoading, setProfilesLoading] = useState(true);
  const [profilesError, setProfilesError] = useState<StructuredApiError | null>(
    null
  );

  const [datasets, setDatasets] = useState<TrafficDatasetResponse[]>([]);
  const [datasetsLoading, setDatasetsLoading] = useState(true);
  const [datasetsError, setDatasetsError] = useState<StructuredApiError | null>(
    null
  );
  const [selectedDatasetId, setSelectedDatasetId] = useState<number | null>(
    null
  );

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [selectedProfileId, setSelectedProfileId] = useState<string>("");
  const [selectedEncoding, setSelectedEncoding] = useState<string>("");
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState<number>(0);
  const [uploadError, setUploadError] = useState<StructuredApiError | null>(
    null
  );
  const [uploadSuccessMsg, setUploadSuccessMsg] = useState<string | null>(null);

  const [deduplicate, setDeduplicate] = useState(false);
  const [labelColumn, setLabelColumn] = useState("");
  const [preprocessingTriggering, setPreprocessingTriggering] = useState(false);
  const [preprocessError, setPreprocessError] =
    useState<StructuredApiError | null>(null);
  const [statusSnapshot, setStatusSnapshot] =
    useState<DatasetProcessingStatusResponse | null>(null);
  const [runsHistory, setRunsHistory] = useState<PreprocessingRunResponse[]>(
    []
  );

  const [windowStrategy, setWindowStrategy] =
    useState<GraphWindowStrategy>("full");
  const [maxFlowsInput, setMaxFlowsInput] = useState<string>("20000");
  const [buildingGraph, setBuildingGraph] = useState(false);
  const [graphError, setGraphError] = useState<StructuredApiError | null>(null);
  const [graphs, setGraphs] = useState<TrafficGraphResponse[]>([]);
  const [graphsLoading, setGraphsLoading] = useState(false);
  const [exploredGraphId, setExploredGraphId] = useState<number | null>(null);

  const selectedDataset = useMemo(
    () => datasets.find((d) => d.id === selectedDatasetId) ?? null,
    [datasets, selectedDatasetId]
  );

  const selectedProfileObj = useMemo(
    () => profiles.find((p) => p.profile_id === selectedProfileId) ?? null,
    [profiles, selectedProfileId]
  );

  const completedGraph = useMemo(
    () => graphs.find((g) => g.status === "completed") ?? null,
    [graphs]
  );

  const profileSelectOptions = useMemo<SelectOption[]>(() => {
    const base: SelectOption[] = [
      {
        value: "",
        label: "Auto / Default Canonical",
        description: "Automatically infer canonical CSV or PCAP structure",
        icon: <FileSpreadsheet className="h-3.5 w-3.5" />,
      },
    ];
    for (const p of profiles) {
      base.push({
        value: p.profile_id,
        label: p.display_name,
        description: `${p.supported_extensions.join(", ")} · ${p.encoding} · ${p.description}`,
        icon: <Database className="h-3.5 w-3.5" />,
      });
    }
    return base;
  }, [profiles]);

  const loadProfiles = useCallback(async () => {
    setProfilesLoading(true);
    setProfilesError(null);
    try {
      const res = await trafficService.listProfiles();
      setProfiles(res.profiles);
    } catch (err) {
      setProfilesError(extractStructuredApiError(err));
    } finally {
      setProfilesLoading(false);
    }
  }, []);

  const loadDatasets = useCallback(async (preferId?: number) => {
    setDatasetsLoading(true);
    setDatasetsError(null);
    try {
      const res = await trafficService.listDatasets();
      setDatasets(res.datasets);
      setSelectedDatasetId((prev) => {
        if (preferId && res.datasets.some((d) => d.id === preferId)) {
          return preferId;
        }
        if (prev && res.datasets.some((d) => d.id === prev)) {
          return prev;
        }
        return res.datasets[0]?.id ?? null;
      });
    } catch (err) {
      setDatasetsError(extractStructuredApiError(err));
    } finally {
      setDatasetsLoading(false);
    }
  }, []);

  const [datasetToDelete, setDatasetToDelete] =
    useState<TrafficDatasetResponse | null>(null);
  const [deletingDataset, setDeletingDataset] = useState(false);
  const [deleteError, setDeleteError] = useState<StructuredApiError | null>(null);

  const handleConfirmDeleteDataset = useCallback(async () => {
    if (!datasetToDelete || deletingDataset) {
      return;
    }
    const target = datasetToDelete;
    setDeletingDataset(true);
    setDeleteError(null);
    try {
      const res = await trafficService.deleteDataset(target.id);
      if (selectedDatasetId === target.id) {
        setSelectedDatasetId(null);
        setStatusSnapshot(null);
        setRunsHistory([]);
        setGraphs([]);
        setExploredGraphId(null);
        setStep(0);
      }
      setDatasetToDelete(null);
      await loadDatasets();
      emitDatasetDeleted(target.id);
      toast({
        title: "Dataset deleted",
        description: `Deleted "${res.filename}" (${res.deleted_files_count} artifact file${
          res.deleted_files_count === 1 ? "" : "s"
        } removed).`,
        variant: "success",
      });
    } catch (err) {
      const apiErr = extractStructuredApiError(err);
      setDeleteError(apiErr);
      toast({
        title: "Could not delete dataset",
        description: apiErr.message,
        variant: "error",
      });
    } finally {
      setDeletingDataset(false);
    }
  }, [datasetToDelete, deletingDataset, loadDatasets, selectedDatasetId, toast]);

  useEffect(() => {
    return subscribeDatasetDeleted((deletedId) => {
      if (selectedDatasetId === deletedId) {
        setSelectedDatasetId(null);
        setStatusSnapshot(null);
        setRunsHistory([]);
        setGraphs([]);
        setExploredGraphId(null);
        setStep(0);
      }
      setDeleteError(null);
      void loadDatasets();
    });
  }, [loadDatasets, selectedDatasetId]);

  const loadSelectedDatasetDetails = useCallback(async (datasetId: number) => {
    setGraphsLoading(true);
    try {
      const [st, runsRes, graphsRes] = await Promise.all([
        trafficService.getDatasetStatus(datasetId),
        trafficService.listPreprocessingRuns(datasetId),
        trafficService.listGraphs(datasetId),
      ]);
      setStatusSnapshot(st);
      setRunsHistory(runsRes.runs);
      setGraphs(graphsRes.graphs);
      setExploredGraphId((prev) => {
        const completed = graphsRes.graphs.filter((g) => g.status === "completed");
        if (prev !== null && completed.some((g) => g.id === prev)) {
          return prev;
        }
        return completed[0]?.id ?? null;
      });
      setDatasets((prev) =>
        prev.map((d) =>
          d.id === datasetId
            ? {
                ...d,
                status: st.status,
                error_message: st.error_message,
                updated_at: st.updated_at,
              }
            : d
        )
      );
    } catch (err) {
      setPreprocessError(extractStructuredApiError(err));
    } finally {
      setGraphsLoading(false);
    }
  }, []);

  useEffect(() => {
    void Promise.all([loadProfiles(), loadDatasets()]);
  }, [loadProfiles, loadDatasets]);

  useEffect(() => {
    if (selectedDatasetId === null) {
      setStatusSnapshot(null);
      setRunsHistory([]);
      setGraphs([]);
      setExploredGraphId(null);
      return;
    }
    setPreprocessError(null);
    setGraphError(null);
    void loadSelectedDatasetDetails(selectedDatasetId);
  }, [selectedDatasetId, loadSelectedDatasetDetails]);

  const isActivelyProcessing =
    statusSnapshot?.status === "processing" ||
    statusSnapshot?.latest_run?.status === "pending" ||
    statusSnapshot?.latest_run?.status === "running" ||
    selectedDataset?.status === "processing";

  useEffect(() => {
    if (selectedDatasetId === null || !isActivelyProcessing) {
      return;
    }
    const timer = window.setInterval(() => {
      void loadSelectedDatasetDetails(selectedDatasetId);
    }, 2000);
    return () => window.clearInterval(timer);
  }, [selectedDatasetId, isActivelyProcessing, loadSelectedDatasetDetails]);

  const validateAndStageFile = (file: File) => {
    setUploadError(null);
    setUploadSuccessMsg(null);
    const ext = getFileExtension(file.name);
    if (
      !ALLOWED_EXTENSIONS.includes(ext as (typeof ALLOWED_EXTENSIONS)[number])
    ) {
      setSelectedFile(null);
      setUploadError({
        statusCode: null,
        errorCode: "UNSUPPORTED_FILE_EXTENSION",
        message: `Unsupported file extension '${ext || "none"}'. Allowed formats: .csv, .pcap, .pcapng.`,
        details: null,
      });
      return;
    }
    const maxBytes = DEFAULT_MAX_UPLOAD_MB * 1024 * 1024;
    if (file.size <= 0) {
      setSelectedFile(null);
      setUploadError({
        statusCode: null,
        errorCode: "EMPTY_UPLOAD_FILE",
        message: "Selected file is empty (0 bytes).",
        details: null,
      });
      return;
    }
    if (file.size > maxBytes) {
      setSelectedFile(null);
      setUploadError({
        statusCode: null,
        errorCode: "FILE_TOO_LARGE",
        message: `File size (${formatBytes(file.size)}) exceeds the configured ${DEFAULT_MAX_UPLOAD_MB} MB upload limit. Adjust MAX_UPLOAD_SIZE_MB in backend/.env if needed.`,
        details: null,
      });
      return;
    }

    setSelectedFile(file);
    if (!selectedProfileId && (ext === ".pcap" || ext === ".pcapng")) {
      const pcapProfile = profiles.find((p) =>
        p.supported_extensions.includes(ext)
      );
      if (pcapProfile) {
        setSelectedProfileId(pcapProfile.profile_id);
      }
    }
  };

  const handleUpload = async () => {
    if (!selectedFile || uploading) {
      return;
    }
    setUploading(true);
    setUploadProgress(0);
    setUploadError(null);
    setUploadSuccessMsg(null);
    try {
      const created = await trafficService.uploadDataset(selectedFile, {
        dataset_profile: selectedProfileId || undefined,
        encoding: selectedEncoding || undefined,
        onUploadProgress: setUploadProgress,
      });
      setUploadProgress(100);
      const msg = `Registered '${created.filename}' (Dataset #${created.id}, SHA-256 ${created.file_hash.slice(0, 12)}).`;
      setUploadSuccessMsg(msg);
      toast({
        title: "Dataset registered",
        description: msg,
        variant: "success",
      });
      setSelectedFile(null);
      await loadDatasets(created.id);
    } catch (err) {
      setUploadError(extractStructuredApiError(err));
    } finally {
      setUploading(false);
    }
  };

  const handleStartPreprocess = async () => {
    if (
      selectedDatasetId === null ||
      preprocessingTriggering ||
      isActivelyProcessing
    ) {
      return;
    }
    setPreprocessingTriggering(true);
    setPreprocessError(null);
    try {
      await trafficService.triggerPreprocess(selectedDatasetId, {
        dataset_profile: selectedProfileId || undefined,
        encoding: selectedEncoding || undefined,
        label_column: labelColumn.trim() || undefined,
        deduplicate,
      });
      await loadSelectedDatasetDetails(selectedDatasetId);
    } catch (err) {
      setPreprocessError(extractStructuredApiError(err));
    } finally {
      setPreprocessingTriggering(false);
    }
  };

  const handleBuildGraph = async () => {
    if (selectedDatasetId === null || buildingGraph) {
      return;
    }
    setGraphError(null);
    let parsedMaxFlows: number | undefined;
    if (
      windowStrategy === "chronological_first" ||
      windowStrategy === "sequential_first"
    ) {
      const num = Number(maxFlowsInput.trim());
      if (
        !Number.isInteger(num) ||
        num < 1 ||
        num > MAX_INFERENCE_EDGES
      ) {
        setGraphError({
          statusCode: null,
          errorCode: "INVALID_GRAPH_WINDOW",
          message: `Bounded window requires an integer max_flows between 1 and ${MAX_INFERENCE_EDGES.toLocaleString()}.`,
          details: null,
        });
        return;
      }
      parsedMaxFlows = num;
    }

    setBuildingGraph(true);
    try {
      const built = await trafficService.buildGraph(selectedDatasetId, {
        window_strategy: windowStrategy,
        max_flows: parsedMaxFlows,
      });
      toast({
        title: `Graph #${built.graph_number} ready`,
        description: `${built.edge_count.toLocaleString()} edges across ${built.node_count.toLocaleString()} host nodes.`,
        variant: "success",
      });
      await loadSelectedDatasetDetails(selectedDatasetId);
    } catch (err) {
      setGraphError(extractStructuredApiError(err));
    } finally {
      setBuildingGraph(false);
    }
  };

  const latestRun = statusSnapshot?.latest_run ?? runsHistory[0] ?? null;
  const canPreprocess =
    selectedDataset !== null &&
    !preprocessingTriggering &&
    !isActivelyProcessing &&
    (selectedDataset.status === "uploaded" ||
      selectedDataset.status === "preprocessed" ||
      selectedDataset.status === "failed");
  const canBuildGraph =
    selectedDataset !== null &&
    !buildingGraph &&
    !isActivelyProcessing &&
    (selectedDataset.status === "preprocessed" ||
      selectedDataset.status === "graph_ready" ||
      (latestRun !== null &&
        latestRun.status === "completed" &&
        latestRun.output_record_count > 0));
  const exceedsInferenceLimit =
    latestRun !== null &&
    latestRun.status === "completed" &&
    latestRun.output_record_count > MAX_INFERENCE_EDGES;

  const [step, setStep] = useState(0);
  const current = !selectedDataset ? 0 : step === 3 && !completedGraph ? 2 : step;
  const activeGraph = graphs.find(g => g.id === exploredGraphId && g.status === "completed") ?? completedGraph;
  const stages = ["Upload Traffic", "Prepare Dataset", "Build Network Graph", "Explore or Detect"];
  return (
    <div className="space-y-6">
      <PageHeader title="Traffic Analysis"
        description="Start with a capture or select a registered dataset."
        actions={
          <Button
            variant="secondary"
            size="sm"
            onClick={() => void Promise.all([loadProfiles(), loadDatasets()])}
            disabled={datasetsLoading}
            leftIcon={
              <RefreshCw
                className={`h-3.5 w-3.5 ${datasetsLoading ? "animate-spin" : ""}`}
              />
            }
          >
            Refresh Library
          </Button>
        }
      />

      <div className="workflow" role="group" aria-label="Traffic workflow">
        {stages.map((name, index) => (
          <button key={name} aria-current={index === current ? "step" : undefined}
            disabled={index === 1 ? !selectedDataset : index === 2 ? !canBuildGraph && !buildingGraph && !graphs.length : index === 3 && !completedGraph}
            onClick={() => setStep(index)}>
            <span>{index + 1}</span>{name}
          </button>
        ))}
      </div>
      {current > 0 && selectedDataset && (
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="caption">#{selectedDataset.id} · {selectedDataset.filename}</p>
          <Button variant="secondary" size="sm" onClick={() => setStep(0)}>Change dataset</Button>
        </div>
      )}
      <div hidden={current !== 0}>
      <div className="grid grid-cols-1 items-start gap-6 xl:grid-cols-12">
        <div className="xl:col-span-5">
          <Card
            title="Upload traffic"
            subtitle={`Allowed: .csv, .pcap, .pcapng (max ${DEFAULT_MAX_UPLOAD_MB} MB)`}
            action={
              <StatusBadge
                variant={uploading ? "warning" : "info"}
                label={uploading ? `Uploading ${uploadProgress}%` : "Ready"}
              />
            }
          >
            <div className="space-y-4">
              {profilesError && (
                <ErrorState
                  title="Failed to load dataset profiles"
                  errorCode={profilesError.errorCode}
                  statusCode={profilesError.statusCode}
                  message={profilesError.message}
                  onRetry={() => void loadProfiles()}
                />
              )}

              <Dropzone
                accept=".csv,.pcap,.pcapng"
                selectedFile={selectedFile}
                fileSizeText={
                  selectedFile ? formatBytes(selectedFile.size) : undefined
                }
                onFileSelect={validateAndStageFile}
                onClear={() => setSelectedFile(null)}
                title="Drag & drop a traffic capture here, or browse"
                description="Supports raw CIC-IDS2017 CSV, UNSW-NB15 raw CSV, canonical CSV, PCAP, and PCAPNG."
                browseLabel="Choose File"
                disabled={uploading}
              />

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                <Select
                  id="dataset-profile-select"
                  label="Dataset Profile"
                  searchable
                  searchPlaceholder="Filter dataset profiles..."
                  value={selectedProfileId}
                  disabled={profilesLoading || uploading}
                  onChange={setSelectedProfileId}
                  options={profileSelectOptions}
                  hint="Schema & unit normalization profile"
                />

                {(!selectedFile || /[.]csv$/i.test(selectedFile.name)) && (
                <Select
                  id="dataset-encoding-select"
                  label="CSV Encoding"
                  value={selectedEncoding}
                  disabled={uploading}
                  onChange={setSelectedEncoding}
                  options={ENCODING_OPTIONS}
                  hint="Character decoding for CSV captures"
                />
                )}
              </div>

              {selectedProfileObj && (
                <details className="fold"><summary>Advanced options</summary>
                <div className="rounded-panel border border-line bg-surface-2 p-3 text-[11px] text-ink-2">
                  <p className="font-semibold text-ink">
                    {selectedProfileObj.display_name}
                  </p>
                  <p className="mt-0.5 leading-relaxed">
                    {selectedProfileObj.description}
                  </p>
                  <p className="mt-1.5 font-mono text-[10px] text-ink-3">
                    header={selectedProfileObj.header_format} · enc=
                    {selectedProfileObj.encoding}
                    {selectedProfileObj.fallback_encodings.length > 0
                      ? ` (fallback: ${selectedProfileObj.fallback_encodings.join(", ")})`
                      : ""}{" "}
                    · units={selectedProfileObj.duration_unit}
                  </p>
                </div>
                </details>
              )}

              {uploading && (
                <ProgressBar
                  value={uploadProgress}
                  tone="primary"
                  label="Uploading capture to server..."
                  showValue
                />
              )}

              {uploadError && (
                <ErrorState
                  title="Upload failed"
                  errorCode={uploadError.errorCode}
                  statusCode={uploadError.statusCode}
                  message={uploadError.message}
                />
              )}

              {uploadSuccessMsg && (
                <div className="flex items-start gap-2 rounded-panel border border-success-200 bg-success-50 p-3 text-xs text-success-700">
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-success" />
                  <span>{uploadSuccessMsg}</span>
                </div>
              )}

              <Button
                variant="primary"
                size="md"
                disabled={!selectedFile || uploading}
                loading={uploading}
                leftIcon={<UploadCloud className="h-4 w-4" />}
                onClick={() => void handleUpload()}
                className="w-full"
              >
                {uploading
                  ? "Uploading Dataset..."
                  : "Upload & Register Dataset"}
              </Button>
            </div>
          </Card>
        </div>

        <div className="xl:col-span-7">
          <Card
            title="Dataset library"
            action={
              <StatusBadge
                variant="neutral"
                label={`${datasets.length} registered`}
              />
            }
          >
            {datasetsError && (
              <div className="mb-3">
                <ErrorState
                  title="Could not load datasets"
                  errorCode={datasetsError.errorCode}
                  statusCode={datasetsError.statusCode}
                  message={datasetsError.message}
                  onRetry={() => void loadDatasets()}
                />
              </div>
            )}

            {deleteError && (
              <div className="mb-3">
                <ErrorState
                  title="Could not delete dataset"
                  errorCode={deleteError.errorCode}
                  statusCode={deleteError.statusCode}
                  message={deleteError.message}
                />
              </div>
            )}

            {datasetsLoading && !datasets.length ? <Skeleton className="h-32" /> :
              datasets.length ? (
              <div className="max-h-[480px] overflow-y-auto">
                {datasets.map(ds => (
                  <div
                    key={ds.id}
                    className="group flex items-center gap-2 border-t border-[var(--rule)] pr-1 first:border-t-0"
                  >
                    <button
                      type="button"
                      className="dataset-row flex-1 !border-t-0"
                      aria-pressed={ds.id === selectedDatasetId}
                      onClick={() => {
                        setDeleteError(null);
                        setSelectedDatasetId(ds.id);
                      }}
                    >
                      <span className="min-w-0">
                        <strong className="block break-words font-medium">{ds.filename}</strong>
                        <span className="caption">{ds.file_type.toUpperCase()} · {formatBytes(ds.file_size_bytes)} · {formatDateTime(ds.created_at)}</span>
                      </span>
                      <StatusBadge variant={datasetStatusVariant(ds.status)} label={ds.status.replace(/_/g," ")} />
                    </button>
                    <IconButton
                      aria-label={`Delete ${ds.filename}`}
                      title={`Delete ${ds.filename}`}
                      size="sm"
                      disabled={deletingDataset}
                      onClick={(e) => {
                        e.stopPropagation();
                        setDeleteError(null);
                        setDatasetToDelete(ds);
                      }}
                      className="shrink-0 text-[#7E5659] opacity-75 transition-opacity hover:text-[#634144] group-hover:opacity-100"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </IconButton>
                  </div>
                ))}
              </div>
            ) : (
                <EmptyState
                  icon={<Database className="h-5 w-5" />}
                  title="No Datasets Registered Yet"
                  description="Upload a raw CSV, PCAP, or PCAPNG file to begin preprocessing."
                />
            )}
            {selectedDataset && <>
              <details className="fold"><summary>Dataset #{selectedDataset.id} details</summary>
                <div className="caption flex flex-wrap gap-3">SHA-256 <ShortHash value={selectedDataset.file_hash} /></div>
              </details>
              <Button onClick={() => setStep(1)} rightIcon={<ArrowRight size={15} />}>Prepare dataset</Button>
            </>}
          </Card>
        </div>
      </div>
      </div>
      {selectedDataset && current === 1 && (
        <section className="paper mx-auto max-w-4xl">
          <Card title="Prepare dataset"
            action={
              <StatusBadge
                variant={datasetStatusVariant(selectedDataset.status)}
                label={selectedDataset.status}
                dot={isActivelyProcessing}
              />
            }
          >
            <div className="space-y-4">
              {selectedDataset.file_type === "csv" && (
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
                  <TextField
                    id="preprocess-label-col"
                    label="Optional Label Column"
                    value={labelColumn}
                    onChange={(e) => setLabelColumn(e.target.value)}
                    placeholder="e.g. Label or attack_cat"
                    hint="Optional ground-truth column if present"
                  />
                  <div className="flex items-center pt-5">
                    <Checkbox
                      checked={deduplicate}
                      onChange={setDeduplicate}
                      label="Deduplicate exact CSV rows"
                      description="Drop identical flow records during cleaning"
                    />
                  </div>
                </div>
              )}

              <div className="flex flex-wrap items-center gap-3">
                <Button
                  variant="primary"
                  size="md"
                  disabled={!canPreprocess}
                  loading={preprocessingTriggering || isActivelyProcessing}
                  leftIcon={<Play className="h-3.5 w-3.5" />}
                  onClick={() => void handleStartPreprocess()}
                >
                  {isActivelyProcessing
                    ? "Polling Processing Status..."
                    : preprocessingTriggering
                      ? "Scheduling..."
                      : "Start Preprocessing"}
                </Button>
                {selectedProfileId && (
                  <StatusBadge
                    variant="info"
                    label={`profile=${selectedProfileId}`}
                  />
                )}
              </div>

              {isActivelyProcessing && (
                <ProgressBar
                  tone="warning"
                  label="Running canonical cleaning and Parquet export..."
                />
              )}

              {preprocessError && (
                <ErrorState
                  title="Preprocessing error"
                  errorCode={preprocessError.errorCode}
                  statusCode={preprocessError.statusCode}
                  message={preprocessError.message}
                />
              )}

              {latestRun ? (
                <div className="space-y-3">
                  <MetricStrip
                    title={`Latest Run #${latestRun.run_number}`}
                    columns={3}
                    meta={
                      <StatusBadge
                        variant={
                          latestRun.status === "completed"
                            ? "success"
                            : latestRun.status === "failed"
                              ? "error"
                              : "warning"
                        }
                        label={latestRun.status}
                        dot={isActivelyProcessing}
                      />
                    }
                  >
                    <MetricTile
                      label="Input Records"
                      value={latestRun.input_record_count}
                    />
                    <MetricTile
                      label="Output Flows"
                      value={latestRun.output_record_count}
                      tone="success"
                    />
                    <MetricTile
                      label="Skipped"
                      value={latestRun.skipped_record_count}
                      tone="warning"
                    />
                  </MetricStrip>

                  <details className="fold"><summary>Processing details</summary>
                  <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-ink-3">
                    <span>
                      Deduplication:{" "}
                      <span className="font-mono text-ink-2">
                        {deduplicate ? "enabled (exact row match)" : "off"}
                      </span>
                    </span>
                    <span className="font-mono">
                      config {latestRun.config_version}
                    </span>
                  </div>
                  </details>

                  {latestRun.status === "failed" && latestRun.error_message && (
                    <ErrorState
                      title="Preprocessing run failed — verify profile/encoding and retry"
                      errorCode={latestRun.error_code}
                      message={latestRun.error_message}
                    />
                  )}
                </div>
              ) : (
                <EmptyState
                  title="No preprocessing runs yet"
                  description="Start preprocessing to validate columns, normalize units, and export canonical Parquet flows."
                />
              )}
            </div>
              {canBuildGraph && <Button onClick={() => setStep(2)}>Continue to graph</Button>}
          </Card>
        </section>
      )}
      {selectedDataset && current === 2 && (
          <Card title="Build network graph" subtitle="Detection supports up to 20,000 edges. Larger graphs are available for exploration."
            action={
              <StatusBadge
                variant="neutral"
                label={`${graphs.length} built`}
              />
            }
          >
            <div className="space-y-4">
              {exceedsInferenceLimit && windowStrategy === "full" && (
                <div className="aegis-glass-inset flex items-start gap-2.5 rounded-2xl p-3.5 text-xs text-[#263C33]">
                  <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#557568]" />
                  <div>
                    <p className="font-semibold text-[#263C33]">
                      Explore all {latestRun.output_record_count.toLocaleString()} flows with a full graph.
                    </p>
                    <p className="caption">For detection, choose a bounded window below.</p>
                  </div>
                </div>
              )}

              <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                <RadioCard
                  name="window_strategy"
                  value="full"
                  checked={windowStrategy === "full"}
                  onChange={() => setWindowStrategy("full")}
                  title="Full Graph"
                  description="All flows, with no truncation."
                />
                <RadioCard
                  name="window_strategy"
                  value="chronological_first"
                  checked={windowStrategy === "chronological_first"}
                  onChange={() => setWindowStrategy("chronological_first")}
                  title="Bounded chronological"
                  description="Earliest flows by timestamp. Requires reliable chronology."
                />
                <RadioCard
                  name="window_strategy"
                  value="sequential_first"
                  checked={windowStrategy === "sequential_first"}
                  onChange={() => setWindowStrategy("sequential_first")}
                  title="Bounded sequential"
                  description="First flows in file order, regardless of time."
                />
              </div>

              {(windowStrategy === "chronological_first" ||
                windowStrategy === "sequential_first") && (
                <div className="max-w-xs">
                  <NumberField
                    id="bounded-max-flows"
                    label="Max Flows (1 – 20,000)"
                    min={1}
                    max={MAX_INFERENCE_EDGES}
                    step={500}
                    value={maxFlowsInput}
                    onChange={setMaxFlowsInput}
                    hint={
                      windowStrategy === "sequential_first"
                        ? "First N canonical flows in ingestion order (no timestamp sorting, no label inspection)"
                        : "Deterministic chronological slice without inspecting labels"
                    }
                  />
                </div>
              )}

              <div className="flex flex-wrap items-center justify-between gap-3">
                <Button
                  variant="primary"
                  size="md"
                  disabled={!canBuildGraph}
                  loading={buildingGraph}
                  leftIcon={<Network className="h-3.5 w-3.5" />}
                  onClick={() => void handleBuildGraph()}
                >
                  {buildingGraph ? "Building Traffic Graph..." : "Build Graph"}
                </Button>

                <Tooltip
                  content="Detection runs enforce a 20,000-edge bound to preserve graph memory and latency guarantees."
                  position="top"
                >
                  <span tabIndex={0} className="inline-flex items-center gap-1.5 text-[11px] text-ink-3">
                    <Info className="h-3.5 w-3.5" />
                    Why limit graph size?
                  </span>
                </Tooltip>
              </div>

              {graphError && (
                <ErrorState
                  title="Graph construction failed"
                  errorCode={graphError.errorCode}
                  statusCode={graphError.statusCode}
                  message={graphError.message}
                />
              )}

              {graphsLoading && graphs.length === 0 ? (
                <Skeleton className="h-24 rounded-panel" />
              ) : graphs.length === 0 ? (
                <EmptyState
                  icon={<Network className="h-5 w-5" />}
                  title="No graphs built yet"
                  description="Preprocess the dataset, then choose Full Graph or Bounded Chronological Window to construct host-flow edges."
                />
              ) : (
                <div className="space-y-3.5">
                  {graphs.map((g) => (
                    <div
                      key={g.id}
                      className="aegis-glass-card aegis-glass-pearl rounded-2xl p-4 text-xs"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2.5">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="font-mono font-semibold text-[#263C33]">
                            Graph #{g.graph_number} (ID {g.id})
                          </span>
                          <StatusBadge
                            variant={
                              g.status === "completed"
                                ? "success"
                                : g.status === "failed"
                                  ? "error"
                                  : "warning"
                            }
                            label={g.status}
                          />
                          <StatusBadge
                            variant={
                              g.window_strategy === "sequential_first"
                                ? "warning"
                                : "cyan"
                            }
                            label={g.window_strategy}
                          />
                          {g.has_reliable_chronology === false && (
                            <StatusBadge
                              variant="neutral"
                              label="Ingestion Order (Non-Chronological)"
                            />
                          )}
                        </div>

                        {g.status === "completed" && (
                          <div className="flex flex-wrap items-center gap-2">
                            <Button
                              variant="secondary"
                              size="sm"
                              onClick={() => { setExploredGraphId(g.id); setStep(3); }}
                            >
                              Explore Topology
                            </Button>
                            {g.edge_count <= MAX_INFERENCE_EDGES ? (
                              <ButtonLink
                                to={`/detections?dataset_id=${selectedDataset.id}&graph_id=${g.id}`}
                                variant="primary"
                                size="sm"
                                rightIcon={<ArrowRight className="h-3 w-3" />}
                              >
                                Continue to Detection Results
                              </ButtonLink>
                            ) : (
                              <StatusBadge
                                variant="neutral"
                                label="Exploration Only (> 20k Inference Limit)"
                              />
                            )}
                          </div>
                        )}
                      </div>

                      <details className="fold mt-3"><summary>Graph statistics and time window</summary>
                      <div className="mt-3 grid grid-cols-2 gap-2.5 sm:grid-cols-5">
                        <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                            Source Flows
                          </span>
                          <p className="mt-0.5 font-mono font-semibold tabular-nums text-[#263C33]">
                            {(
                              g.source_flow_count ?? g.edge_count
                            ).toLocaleString()}
                          </p>
                        </div>
                        <div className="aegis-glass-card aegis-glass-emerald rounded-2xl px-3 py-2.5">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                            Selected
                          </span>
                          <p className="mt-0.5 font-mono font-semibold tabular-nums text-[#263C33]">
                            {(
                              g.selected_flow_count ?? g.edge_count
                            ).toLocaleString()}
                          </p>
                        </div>
                        <div className="aegis-glass-card aegis-glass-champagne rounded-2xl px-3 py-2.5">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#6B5733]">
                            Excluded
                          </span>
                          <p className="mt-0.5 font-mono font-semibold tabular-nums text-[#6B5733]">
                            {(g.excluded_flow_count ?? 0).toLocaleString()}
                          </p>
                        </div>
                        <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                            Nodes
                          </span>
                          <p className="mt-0.5 font-mono font-semibold tabular-nums text-[#263C33]">
                            {g.node_count.toLocaleString()}
                          </p>
                        </div>
                        <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
                          <span className="text-[10px] font-semibold uppercase tracking-[0.05em] text-[#557568]">
                            Edges
                          </span>
                          <p className="mt-0.5 font-mono font-semibold tabular-nums text-[#263C33]">
                            {g.edge_count.toLocaleString()}
                          </p>
                        </div>
                      </div>

                      {(g.window_start_ts !== null ||
                        g.window_end_ts !== null) && (
                        <p className="mt-2.5 font-mono text-[10px] text-ink-3">
                          Window: {formatEpochSeconds(g.window_start_ts)} →{" "}
                          {formatEpochSeconds(g.window_end_ts)}
                        </p>
                      )}
                      </details>
                    </div>
                  ))}
                </div>
              )}
            </div>
          </Card>
      )}
      {current === 3 && selectedDataset && activeGraph && <>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <p className="caption">Graph #{activeGraph.graph_number} · {activeGraph.edge_count.toLocaleString()} edges</p>
          {activeGraph.edge_count <= MAX_INFERENCE_EDGES ?
            <ButtonLink to={`/detections?dataset_id=${selectedDataset.id}&graph_id=${activeGraph.id}`}>Continue to detection</ButtonLink> :
            <Button variant="secondary" onClick={() => setStep(2)}>Build a bounded graph for detection</Button>}
        </div>
        <NetworkGraphExplorer
          graphs={graphs}
          selectedGraphId={exploredGraphId}
          onSelectGraph={setExploredGraphId}
        />
      </>}

      <ConfirmDialog
        open={Boolean(datasetToDelete)}
        onClose={() => {
          if (!deletingDataset) {
            setDatasetToDelete(null);
          }
        }}
        onConfirm={() => void handleConfirmDeleteDataset()}
        title="Delete Dataset?"
        description={
          datasetToDelete ? (
            <span>
              Are you sure you want to delete{" "}
              <strong className="font-semibold text-[#263C33]">
                {datasetToDelete.filename}
              </strong>
              ? This will permanently remove the dataset and its associated
              analysis results. This action cannot be undone.
            </span>
          ) : null
        }
        cancelLabel="Cancel"
        confirmLabel="Delete Dataset"
        tone="danger"
        loading={deletingDataset}
      />
    </div>
  );
}
