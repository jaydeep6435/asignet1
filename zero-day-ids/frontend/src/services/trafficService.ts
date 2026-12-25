import { apiClient, buildQueryParams } from "@/services/apiClient";
import type {
  BuildGraphRequest,
  DatasetDeleteResponse,
  DatasetProcessingStatusResponse,
  DatasetProfileListResponse,
  GraphExploreParams,
  GraphExploreResponse,
  PreprocessDatasetRequest,
  PreprocessingRunListResponse,
  PreprocessTriggerResponse,
  TrafficDatasetListResponse,
  TrafficDatasetResponse,
  TrafficGraphListResponse,
  TrafficGraphResponse,
} from "@/types/traffic";

export const trafficService = {
  async listProfiles(): Promise<DatasetProfileListResponse> {
    const response = await apiClient.get<DatasetProfileListResponse>(
      "/traffic/profiles"
    );
    return response.data;
  },

  async listDatasets(): Promise<TrafficDatasetListResponse> {
    const response = await apiClient.get<TrafficDatasetListResponse>(
      "/traffic/datasets"
    );
    return response.data;
  },

  async uploadDataset(
    file: File,
    options?: {
      dataset_profile?: string;
      encoding?: string;
      onUploadProgress?: (percent: number) => void;
    }
  ): Promise<TrafficDatasetResponse> {
    const formData = new FormData();
    formData.append("file", file);

    const params = buildQueryParams({
      dataset_profile: options?.dataset_profile,
      encoding: options?.encoding,
    });

    const response = await apiClient.post<TrafficDatasetResponse>(
      "/traffic/upload",
      formData,
      {
        params,
        timeout: 300_000,
        headers: {
          "Content-Type": "multipart/form-data",
        },
        onUploadProgress: (evt) => {
          if (evt.total && evt.total > 0 && options?.onUploadProgress) {
            options.onUploadProgress(
              Math.min(100, Math.round((evt.loaded * 100) / evt.total))
            );
          }
        },
      }
    );
    return response.data;
  },

  async triggerPreprocess(
    datasetId: number,
    payload?: PreprocessDatasetRequest
  ): Promise<PreprocessTriggerResponse> {
    const response = await apiClient.post<PreprocessTriggerResponse>(
      `/traffic/datasets/${datasetId}/preprocess`,
      payload ?? {},
      { timeout: 30_000 }
    );
    return response.data;
  },

  async getDatasetStatus(
    datasetId: number
  ): Promise<DatasetProcessingStatusResponse> {
    const response = await apiClient.get<DatasetProcessingStatusResponse>(
      `/traffic/datasets/${datasetId}/status`
    );
    return response.data;
  },

  async listPreprocessingRuns(
    datasetId: number
  ): Promise<PreprocessingRunListResponse> {
    const response = await apiClient.get<PreprocessingRunListResponse>(
      `/traffic/datasets/${datasetId}/runs`
    );
    return response.data;
  },

  async buildGraph(
    datasetId: number,
    payload?: BuildGraphRequest
  ): Promise<TrafficGraphResponse> {
    const response = await apiClient.post<TrafficGraphResponse>(
      `/traffic/datasets/${datasetId}/build-graph`,
      payload ?? {},
      { timeout: 300_000 }
    );
    return response.data;
  },

  async listGraphs(datasetId: number): Promise<TrafficGraphListResponse> {
    const response = await apiClient.get<TrafficGraphListResponse>(
      `/traffic/datasets/${datasetId}/graphs`
    );
    return response.data;
  },

  async exploreGraph(
    graphId: number,
    exploreParams?: GraphExploreParams
  ): Promise<GraphExploreResponse> {
    const params = buildQueryParams({
      max_nodes: exploreParams?.max_nodes,
      max_edges: exploreParams?.max_edges,
      protocol: exploreParams?.protocol,
      search: exploreParams?.search,
      focus_node_id: exploreParams?.focus_node_id,
      hops: exploreParams?.hops,
      direction: exploreParams?.direction,
    });
    const response = await apiClient.get<GraphExploreResponse>(
      `/traffic/graphs/${graphId}/explore`,
      { params, timeout: 30_000 }
    );
    return response.data;
  },

  async deleteDataset(datasetId: number): Promise<DatasetDeleteResponse> {
    const response = await apiClient.delete<DatasetDeleteResponse>(
      `/traffic/datasets/${datasetId}`,
      { timeout: 60_000 }
    );
    return response.data;
  },
};
