import type { InferenceMode } from "@/types/detection";

export type RuntimeModelState = "loaded" | "unloaded";

export type ModelAvailabilityState =
  | "loading"
  | "loaded_stage_a"
  | "loaded_stage_b"
  | "unloaded"
  | "unavailable";

export interface ModelStatusResponse {
  status: RuntimeModelState;
  inference_mode: InferenceMode | null;
  experiment_id: string | null;
  experiment_name: string | null;
  lineage_id: string | null;
  active_version_id: string | null;
  zero_day_protocol: string | null;
  checkpoint_filename: string | null;
  threshold: number | null;
  inequality: string | null;
  normal_classes: string[];
  known_classes: string[];
  novel_classes: string[];
  withheld_classes: string[];
  checksums_verified: boolean;
  loaded_at: string | null;
}

export interface BaselineExperimentSummary {
  experiment_id: string;
  experiment_name: string | null;
  created_at: string | null;
  model_architecture: string | null;
  zero_day_protocol: string | null;
  withheld_classes: string[];
  known_classes: string[];
  threshold: number | null;
  checkpoint_filename: string | null;
  has_valid_manifest: boolean;
  error_summary: string | null;
}

export interface BaselineExperimentListResponse {
  total: number;
  experiments: BaselineExperimentSummary[];
}

export interface LoadModelRequest {
  experiment_id?: string;
  lineage_id?: string;
  verify_checksums?: boolean;
}
