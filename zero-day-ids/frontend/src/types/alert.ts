import type { InferenceMode } from "@/types/detection";

export type AlertType = "KNOWN_ATTACK" | "NOVEL_ATTACK" | "ZERO_DAY_CANDIDATE";
export type AlertCategory = "KNOWN_ATTACK" | "NOVEL_ATTACK" | "UNKNOWN";
export type TriagePriority = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
export type AlertStatus =
  | "NEW"
  | "ACKNOWLEDGED"
  | "INVESTIGATING"
  | "RESOLVED"
  | "FALSE_POSITIVE";
export type AnalystVerdict =
  | "UNREVIEWED"
  | "CONFIRMED_KNOWN_ATTACK"
  | "CONFIRMED_ZERO_DAY"
  | "BENIGN_FALSE_POSITIVE"
  | "INCONCLUSIVE";
export type AlertSortField =
  | "created_at"
  | "updated_at"
  | "score_margin"
  | "triage_priority";
export type AlertSortOrder = "asc" | "desc";

export interface AlertFlowSnapshot {
  flow_id: number;
  edge_id: number;
  src_ip: string;
  dst_ip: string;
  src_port: number;
  dst_port: number;
  protocol: string;
  flow_start_ts: number | null;
  flow_end_ts: number | null;
}

export interface AlertModelEvidence {
  predicted_category: AlertCategory;
  predicted_class: string | null;
  is_model_confirmed_attack: boolean;
  max_similarity: number;
  threshold: number;
  score_margin: number;
  triage_priority: TriagePriority;
  priority_basis: string;
  priority_rationale: string;
  experiment_id: string;
  lineage_id: string | null;
  model_version_id: string | null;
  inference_mode: InferenceMode;
  bundle_provenance_sha256: string | null;
}

export interface AlertRunProvenance {
  detection_run_id: number;
  dataset_id: number;
  dataset_filename: string | null;
  graph_id: number;
  preprocessing_run_id: number;
  experiment_id: string;
  experiment_name: string;
  lineage_id: string | null;
  model_version_id: string | null;
  inference_mode: InferenceMode;
  zero_day_protocol: string;
  threshold: number;
  bundle_provenance_sha256: string | null;
  checkpoint_filename: string | null;
  artifact_file_hashes: Record<string, unknown> | null;
  runtime_state_hashes: Record<string, unknown> | null;
  predictions_sha256: string;
  summary_sha256: string;
  alerts_generated_count: number;
  alerts_suppressed_count: number;
  alert_policy_version: string;
  created_at: string;
}

export interface AlertAuditEvent {
  id: number;
  alert_id: number;
  event_type: string;
  old_status: AlertStatus | null;
  new_status: AlertStatus;
  old_verdict: AnalystVerdict | null;
  new_verdict: AnalystVerdict | null;
  old_confirmed_label: string | null;
  new_confirmed_label: string | null;
  note: string | null;
  actor_id: string;
  created_at: string;
}

export interface AlertSummary {
  id: number;
  alert_uid: string;
  detection_run_id: number;
  dataset_id: number;
  graph_id: number;
  preprocessing_run_id: number;
  alert_type: AlertType;
  dedup_fingerprint: string;
  flow: AlertFlowSnapshot;
  model_evidence: AlertModelEvidence;
  status: AlertStatus;
  analyst_verdict: AnalystVerdict;
  confirmed_attack_label: string | null;
  analyst_notes: string | null;
  assigned_to: string | null;
  last_updated_by: string | null;
  created_at: string;
  updated_at: string;
  acknowledged_at: string | null;
  resolved_at: string | null;
}

export interface AlertDetailResponse extends AlertSummary {
  run_provenance: AlertRunProvenance | null;
  audit_history: AlertAuditEvent[];
}

export interface AlertListResponse {
  total: number;
  offset: number;
  limit: number;
  has_more: boolean;
  alerts: AlertSummary[];
}

export interface AlertSummaryStatsResponse {
  detection_run_id: number | null;
  dataset_id: number | null;
  total_alerts: number;
  by_status: Record<string, number>;
  by_triage_priority: Record<string, number>;
  by_alert_type: Record<string, number>;
  by_predicted_category: Record<string, number>;
  by_analyst_verdict: Record<string, number>;
  model_confirmed_attack_count: number;
  zero_day_candidate_count: number;
  priority_basis: string;
}

export interface AlertTriageUpdateRequest {
  status?: AlertStatus;
  analyst_verdict?: AnalystVerdict;
  confirmed_attack_label?: string | null;
  analyst_notes?: string | null;
  assigned_to?: string | null;
  expected_updated_at?: string;
}

export interface AlertGenerationResponse {
  run_id: number;
  provenance_created: boolean;
  created_count: number;
  existing_count: number;
  suppressed_count: number;
  total_alerts_for_run: number;
}

export interface AlertsListParams {
  status?: AlertStatus;
  triage_priority?: TriagePriority;
  alert_type?: AlertType;
  predicted_category?: AlertCategory;
  is_model_confirmed_attack?: boolean;
  analyst_verdict?: AnalystVerdict;
  detection_run_id?: number;
  dataset_id?: number;
  experiment_id?: string;
  model_version_id?: string;
  predicted_class?: string;
  ip_query?: string;
  sort_by?: AlertSortField;
  sort_order?: AlertSortOrder;
  offset?: number;
  limit?: number;
}

export interface AlertSummaryParams {
  detection_run_id?: number;
  dataset_id?: number;
}

export interface OperatorCredentialsHeaders {
  operatorId: string;
  operatorToken?: string;
}

export const ALERT_ALLOWED_TRANSITIONS: Record<AlertStatus, readonly AlertStatus[]> = {
  NEW: ["NEW", "ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"],
  ACKNOWLEDGED: ["ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"],
  INVESTIGATING: ["ACKNOWLEDGED", "INVESTIGATING", "RESOLVED", "FALSE_POSITIVE"],
  RESOLVED: ["RESOLVED", "INVESTIGATING"],
  FALSE_POSITIVE: ["FALSE_POSITIVE", "INVESTIGATING"],
};

export const ALLOWED_VERDICTS_FOR_STATUS: Record<
  AlertStatus,
  readonly AnalystVerdict[]
> = {
  NEW: ["UNREVIEWED"],
  ACKNOWLEDGED: [
    "UNREVIEWED",
    "CONFIRMED_KNOWN_ATTACK",
    "CONFIRMED_ZERO_DAY",
    "INCONCLUSIVE",
  ],
  INVESTIGATING: [
    "UNREVIEWED",
    "CONFIRMED_KNOWN_ATTACK",
    "CONFIRMED_ZERO_DAY",
    "INCONCLUSIVE",
  ],
  RESOLVED: [
    "CONFIRMED_KNOWN_ATTACK",
    "CONFIRMED_ZERO_DAY",
    "INCONCLUSIVE",
  ],
  FALSE_POSITIVE: ["BENIGN_FALSE_POSITIVE"],
};

export const CONFIRMED_ATTACK_VERDICTS: ReadonlySet<AnalystVerdict> = new Set([
  "CONFIRMED_KNOWN_ATTACK",
  "CONFIRMED_ZERO_DAY",
]);
