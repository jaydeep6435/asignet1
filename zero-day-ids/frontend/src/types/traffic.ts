export type DatasetFileType = "pcap" | "pcapng" | "csv";

export type DatasetStatus =
  | "uploaded"
  | "processing"
  | "preprocessed"
  | "graph_ready"
  | "failed";

export type PreprocessingRunStatus =
  | "pending"
  | "running"
  | "completed"
  | "failed";

export type GraphBuildStatus = "building" | "completed" | "failed";

export type GraphWindowStrategy = "full" | "chronological_first" | "sequential_first";

export interface DatasetProfileSummary {
  profile_id: string;
  display_name: string;
  supported_extensions: string[];
  header_format: "header_row" | "explicit_headers" | "packet_capture";
  encoding: string;
  fallback_encodings: string[];
  duration_unit: string;
  iat_unit: string;
  description: string;
}

export interface DatasetProfileListResponse {
  total: number;
  profiles: DatasetProfileSummary[];
}

export interface TrafficDatasetResponse {
  id: number;
  filename: string;
  file_type: DatasetFileType;
  file_size_bytes: number;
  status: DatasetStatus;
  file_hash: string;
  error_message: string | null;
  created_at: string;
  updated_at: string;
}

export interface TrafficDatasetListResponse {
  total: number;
  datasets: TrafficDatasetResponse[];
}

export interface PreprocessDatasetRequest {
  column_mapping?: Record<string, string>;
  label_column?: string;
  deduplicate?: boolean;
  dataset_profile?: string;
  encoding?: string;
}

export interface PreprocessingRunResponse {
  id: number;
  dataset_id: number;
  run_number: number;
  status: PreprocessingRunStatus;
  input_record_count: number;
  output_record_count: number;
  skipped_record_count: number;
  error_code: string | null;
  error_message: string | null;
  config_version: string;
  created_at: string;
  completed_at: string | null;
}

export interface PreprocessTriggerResponse {
  dataset_id: number;
  run_id: number;
  run_number: number;
  dataset_status: DatasetStatus;
  run_status: PreprocessingRunStatus;
  message: string;
}

export interface DatasetProcessingStatusResponse {
  dataset_id: number;
  status: DatasetStatus;
  error_message: string | null;
  latest_run: PreprocessingRunResponse | null;
  updated_at: string;
}

export interface PreprocessingRunListResponse {
  dataset_id: number;
  total: number;
  runs: PreprocessingRunResponse[];
}

export interface BuildGraphRequest {
  run_id?: number;
  max_flows?: number;
  window_strategy?: GraphWindowStrategy;
}

export interface TrafficGraphResponse {
  id: number;
  dataset_id: number;
  preprocessing_run_id: number;
  graph_number: number;
  status: GraphBuildStatus;
  node_count: number;
  edge_count: number;
  self_loop_count: number;
  has_timestamps: boolean;
  window_strategy: GraphWindowStrategy;
  source_flow_count: number | null;
  selected_flow_count: number | null;
  excluded_flow_count: number | null;
  window_start_ts: number | null;
  window_end_ts: number | null;
  has_reliable_chronology?: boolean | null;
  selection_order?: string | null;
  max_flows?: number | null;
  selected_flow_ids_sha256?: string | null;
  error_code: string | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface TrafficGraphListResponse {
  dataset_id: number;
  total: number;
  graphs: TrafficGraphResponse[];
}

export type GraphDirectionFilter = "all" | "outbound" | "inbound";

export interface GraphExploreNode {
  node_id: number;
  ip: string;
  out_flow_count: number;
  in_flow_count: number;
  total_connections: number;
  out_bytes_total: number;
  in_bytes_total: number;
  out_packets_total: number;
  in_packets_total: number;
  unique_dst_ports: number;
  unique_src_ports: number;
}

export interface GraphExploreEdge {
  edge_id: number;
  flow_id: number;
  src_node_id: number;
  dst_node_id: number;
  src_ip: string;
  dst_ip: string;
  src_port: number | null;
  dst_port: number | null;
  protocol: string;
  flow_start_ts: number | null;
  flow_end_ts: number | null;
  flow_duration_sec: number | null;
  fwd_packets: number | null;
  bwd_packets: number | null;
  fwd_bytes: number | null;
  bwd_bytes: number | null;
  total_packets: number;
  total_bytes: number;
  syn_count: number | null;
  ack_count: number | null;
  fin_count: number | null;
  rst_count: number | null;
  psh_count: number | null;
  urg_count: number | null;
}

export interface GraphProtocolStat {
  protocol: string;
  count: number;
  pct: number;
}

export interface GraphDegreeSummary {
  min_in_degree: number;
  max_in_degree: number;
  avg_in_degree: number;
  min_out_degree: number;
  max_out_degree: number;
  avg_out_degree: number;
}

export interface GraphExploreStats {
  total_nodes: number;
  total_edges: number;
  self_loop_count: number;
  connected_components: number;
  isolated_nodes: number;
  degree_summary: GraphDegreeSummary;
  protocol_distribution: GraphProtocolStat[];
  top_hubs: GraphExploreNode[];
}

export interface GraphExploreResponse {
  graph_id: number;
  dataset_id: number;
  graph_number: number;
  window_strategy: GraphWindowStrategy;
  exceeds_inference_limit: boolean;
  max_inference_edges: number;
  sampled: boolean;
  sampling_strategy:
    | "full_graph"
    | "neighbourhood_bfs"
    | "top_hub_subgraph"
    | "filtered_subgraph";
  filtered_node_count: number;
  filtered_edge_count: number;
  rendered_node_count: number;
  rendered_edge_count: number;
  stats: GraphExploreStats;
  nodes: GraphExploreNode[];
  edges: GraphExploreEdge[];
}

export interface GraphExploreParams {
  max_nodes?: number;
  max_edges?: number;
  protocol?: string;
  search?: string;
  focus_node_id?: number;
  hops?: 1 | 2;
  direction?: GraphDirectionFilter;
}

export interface DatasetDeleteResponse {
  status: "deleted";
  dataset_id: number;
  filename: string;
  deleted_preprocessing_runs: number;
  deleted_graphs: number;
  deleted_detection_runs: number;
  deleted_alerts: number;
  deleted_provenance_records: number;
  deleted_files_count: number;
  message: string;
}
