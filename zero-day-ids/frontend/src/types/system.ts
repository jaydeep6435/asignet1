export type ApiConnectionState = "loading" | "connected" | "error";

export interface HealthResponse {
  status: "healthy" | "degraded";
  application: string;
  version: string;
  environment: string;
  database: "connected" | "disconnected";
  timestamp: string;
}

export interface PipelineStageInfo {
  order: number;
  name: string;
  status: "not_implemented" | "planned" | "ready";
  description: string;
}

export interface InfoResponse {
  application: string;
  project_title: string;
  version: string;
  environment: string;
  milestone: string;
  ml_engine_status: "not_implemented";
  summary: string;
  planned_architecture: PipelineStageInfo[];
}

export interface ApiErrorPayload {
  error?: string;
  message?: string;
  details?: unknown;
}
