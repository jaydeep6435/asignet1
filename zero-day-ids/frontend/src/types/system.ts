export type ApiConnectionState = "loading" | "connected" | "error";

export interface HealthResponse {
  status: "healthy" | "degraded";
  application: string;
  version: string;
  environment: string;
  database: "connected" | "disconnected";
  timestamp: string;
}

export type PipelineStageStatus =
  | "implemented"
  | "implemented_with_limitations"
  | "experimental"
  | "planned"
  | "not_implemented";

export interface PipelineStageInfo {
  order: number;
  name: string;
  status: PipelineStageStatus;
  description: string;
}

export interface InfoResponse {
  application: string;
  project_title: string;
  version: string;
  environment: string;
  milestone: string;
  ml_engine_status: "implemented" | "not_implemented";
  summary: string;
  planned_architecture: PipelineStageInfo[];
}

export interface ApiErrorPayload {
  error?: string;
  message?: string;
  details?: unknown;
}

export interface SystemResetRequest {
  confirmation_phrase: string;
  idempotency_key?: string;
}

export interface SystemResetResponse {
  status: "reset" | "partial_cleanup_pending";
  audit_record_id: number;
  backup_filename: string;
  backup_sha256: string;
  deleted_counts: Record<string, number>;
  deleted_files_count: number;
  cleanup_pending: boolean;
  pending_cleanup_count: number;
  recovery_manifest_filename: string | null;
  active_model_preserved: boolean;
  message: string;
}
