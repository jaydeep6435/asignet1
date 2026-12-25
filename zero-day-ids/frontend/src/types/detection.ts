export type DetectionRunStatus = "running" | "completed" | "failed";
export type InferenceMode = "stage_a" | "stage_b";
export type PredictionCategoryType =
  | "NORMAL"
  | "KNOWN_ATTACK"
  | "UNKNOWN"
  | "NOVEL_ATTACK";
export type PredictionSortField = "flow_id" | "max_similarity" | "flow_start_ts";
export type SortOrder = "asc" | "desc";

export interface DetectionModelProvenance {
  experiment_id: string;
  experiment_name: string;
  lineage_id: string | null;
  model_version_id: string | null;
  inference_mode: InferenceMode;
  zero_day_protocol: string;
  threshold: number;
}

export interface DetectionSummaryCounts {
  total_flows: number;
  normal_count: number;
  known_attack_count: number;
  unknown_count: number;
  novel_attack_count: number;
  class_counts: Record<string, number>;
  unknown_rate: number;
  attack_rate: number;
}

export interface FlowPredictionItem {
  flow_id: number;
  edge_id: number;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: string;
  flow_start_ts: number | null;
  flow_end_ts: number | null;
  category: PredictionCategoryType;
  predicted_class: string | null;
  max_similarity: number;
  threshold: number;
}

export interface FlowPredictionPage {
  run_id: number;
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
  items: FlowPredictionItem[];
}

export interface DetectionRunSummary {
  run_id: number;
  dataset_id: number;
  dataset_filename: string | null;
  graph_id: number;
  preprocessing_run_id: number;
  run_number: number;
  status: DetectionRunStatus;
  model: DetectionModelProvenance;
  summary: DetectionSummaryCounts | null;
  duration_ms: number | null;
  bundle_provenance_sha256: string | null;
  predictions_sha256: string | null;
  alerts_generated_count: number | null;
  alerts_suppressed_count: number | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface DetectionRunListResponse {
  total: number;
  offset: number;
  limit: number;
  runs: DetectionRunSummary[];
}

export interface DetectionRunDetailResponse extends DetectionRunSummary {
  predictions: FlowPredictionPage | null;
}

export interface DetectionRunsListParams {
  dataset_id?: number;
  graph_id?: number;
  status?: DetectionRunStatus;
  inference_mode?: InferenceMode;
  experiment_id?: string;
  lineage_id?: string;
  model_version_id?: string;
  offset?: number;
  limit?: number;
}

export interface DetectionPredictionsQueryParams {
  offset?: number;
  limit?: number;
  category?: PredictionCategoryType;
  predicted_class?: string;
  sort_by?: PredictionSortField;
  sort_order?: SortOrder;
}

export interface RunDetectionRequest {
  dataset_id: number;
  graph_id?: number;
  preprocessing_run_id?: number;
  auto_build_graph?: boolean;
  include_predictions?: boolean;
  prediction_limit?: number;
  idempotency_key?: string;
}

export type ExplainTargetMode =
  | "auto"
  | "predicted_similarity"
  | "attack_vs_normal_margin"
  | "unknown_rejection_deficit";

export type BackgroundMode =
  | "train_preprocessor_baseline"
  | "reference_dataset";

export interface ExplainFlowRequest {
  target_mode?: ExplainTargetMode;
  background_mode?: BackgroundMode;
  nsamples?: number;
  seed?: number;
  use_cache?: boolean;
  force_recompute?: boolean;
}

export interface ExplainGlobalRequest {
  target_mode?: ExplainTargetMode;
  background_mode?: BackgroundMode;
  max_samples?: number;
  sampling_strategy?: "class_balanced" | "proportional";
  nsamples?: number;
  seed?: number;
  use_cache?: boolean;
  force_recompute?: boolean;
}

export interface SubgraphParity {
  passed: boolean;
  embedding_max_abs_diff: number;
  similarity_max_abs_diff: number;
  full_category: PredictionCategoryType;
  sub_category: PredictionCategoryType;
  full_predicted_class: string | null;
  sub_predicted_class: string | null;
  full_max_similarity: number;
  sub_max_similarity: number;
  threshold: number;
  rejected_as_unknown: boolean;
}

export interface FeatureAttribution {
  feature_index: number;
  feature_name: string;
  display_name: string;
  group: string;
  raw_value: number | string | null;
  scaled_value: number;
  baseline_scaled_value: number;
  shap_value: number;
  abs_shap_value: number;
}

export interface ExplanationModelProvenance {
  provenance_version: string;
  experiment_id: string;
  experiment_name: string;
  lineage_id: string | null;
  model_version_id: string | null;
  inference_mode: InferenceMode;
  zero_day_protocol: string;
  checkpoint_filename: string;
  bundle_provenance_sha256: string;
}

export interface ExplanationCacheMetadata {
  cache_hit: boolean;
  cache_key: string;
  provenance_digest: string;
  payload_sha256: string;
  schema_version?: string;
  global_schema_version?: string;
  local_schema_version?: string;
  shap_engine_version: string;
  computed_at: string;
}

export interface FlowExplanationResponse {
  run_id: number;
  dataset_id: number;
  graph_id: number;
  preprocessing_run_id: number;
  flow_id: number;
  edge_id: number;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: string;
  category: PredictionCategoryType;
  predicted_class: string | null;
  nearest_prototype_class: string;
  nearest_rejected_prototype: string | null;
  max_similarity: number;
  threshold: number;
  decision_margin: number;
  class_similarities: Record<string, number>;
  requested_target_mode: ExplainTargetMode;
  explained_target: string;
  target_class: string | null;
  base_value: number;
  explained_score: number;
  reconstruction_error: number;
  background_mode: BackgroundMode;
  is_synthetic_baseline: boolean;
  background_description: string;
  background_sample_count: number;
  nsamples: number;
  seed: number;
  subgraph_nodes: number;
  subgraph_edges: number;
  subgraph_hops: number;
  is_self_loop: boolean;
  parity: SubgraphParity;
  attributions: FeatureAttribution[];
  group_totals: Record<string, number>;
  limitations: string[];
  duration_ms: number;
  model: ExplanationModelProvenance;
  cache: ExplanationCacheMetadata;
}

export interface GlobalFeatureImportance {
  feature_index: number;
  feature_name: string;
  display_name: string;
  group: string;
  rank: number;
  covered_population_weighted_mean_abs_shap: number;
  sample_mean_abs_shap: number;
  sample_std_abs_shap: number;
  max_abs_shap: number;
  importance_share: number;
  top5_frequency: number;
  covered_population_weighted_signed_mean_shap: number | null;
  positive_fraction: number | null;
  negative_fraction: number | null;
}

export interface GlobalGroupImportance {
  group: string;
  feature_count: number;
  rank: number;
  covered_population_weighted_mean_absolute_net_group_attribution: number;
  net_group_importance_share: number;
  feature_magnitude_sum_share: number;
}

export interface GlobalCoverageMetrics {
  total_population_flows: number;
  explained_flows: number;
  covered_population_flows: number;
  attempted_candidates: number;
  reused_local_cache_count: number;
  newly_computed_count: number;
  oversized_subgraph_excluded_count: number;
  represented_population_coverage: number;
  sampled_flow_fraction: number;
  oversized_subgraph_excluded_rate: number;
  coverage_status: string;
  is_partial_coverage: boolean;
}

export interface GlobalFlowExplanationResponse {
  run_id: number;
  dataset_id: number;
  graph_id: number;
  preprocessing_run_id: number;
  requested_target_mode: ExplainTargetMode;
  background_mode: BackgroundMode;
  max_samples: number;
  min_stratum_samples: number;
  sampling_strategy: string;
  nsamples: number;
  seed: number;
  signed_mean_status: string;
  quantiles_status: string;
  coverage: GlobalCoverageMetrics;
  features: GlobalFeatureImportance[];
  groups: GlobalGroupImportance[];
  limitations: string[];
  duration_ms: number;
  model: ExplanationModelProvenance;
  cache: ExplanationCacheMetadata;
}

export type GlobalExplanationJobState =
  | "queued"
  | "running"
  | "completed"
  | "failed";

export interface GlobalExplanationJobStatusResponse {
  job_id: string;
  run_id: number;
  cache_key: string;
  status: GlobalExplanationJobState;
  completed_flows: number;
  total_flows: number;
  reused_local_cache_count: number;
  newly_computed_count: number;
  deduplicated: boolean;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
  result: GlobalFlowExplanationResponse | null;
}
