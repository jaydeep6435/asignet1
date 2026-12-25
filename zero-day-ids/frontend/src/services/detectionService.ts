import { apiClient, buildQueryParams } from "@/services/apiClient";
import type { AlertGenerationResponse } from "@/types/alert";
import type {
  DetectionPredictionsQueryParams,
  DetectionRunDetailResponse,
  DetectionRunListResponse,
  DetectionRunsListParams,
  ExplainFlowRequest,
  ExplainGlobalRequest,
  FlowExplanationResponse,
  FlowPredictionPage,
  GlobalExplanationJobStatusResponse,
  GlobalFlowExplanationResponse,
  RunDetectionRequest,
} from "@/types/detection";

export const detectionService = {
  async runDetection(
    payload: RunDetectionRequest
  ): Promise<DetectionRunDetailResponse> {
    const response = await apiClient.post<DetectionRunDetailResponse>(
      "/detection/runs",
      payload,
      { timeout: 120_000 }
    );
    return response.data;
  },

  async getCachedFlowExplanation(
    runId: number,
    flowId: number
  ): Promise<FlowExplanationResponse> {
    const response = await apiClient.get<FlowExplanationResponse>(
      `/detection/runs/${runId}/explanations/flows/${flowId}`
    );
    return response.data;
  },

  async explainFlow(
    runId: number,
    flowId: number,
    payload?: ExplainFlowRequest
  ): Promise<FlowExplanationResponse> {
    const response = await apiClient.post<FlowExplanationResponse>(
      `/detection/runs/${runId}/explanations/flows/${flowId}`,
      payload ?? {},
      { timeout: 120_000 }
    );
    return response.data;
  },

  async getCachedGlobalExplanation(
    runId: number
  ): Promise<GlobalFlowExplanationResponse> {
    const response = await apiClient.get<GlobalFlowExplanationResponse>(
      `/detection/runs/${runId}/explanations/global`
    );
    return response.data;
  },

  async explainRunGlobal(
    runId: number,
    payload?: ExplainGlobalRequest
  ): Promise<GlobalFlowExplanationResponse> {
    const response = await apiClient.post<GlobalFlowExplanationResponse>(
      `/detection/runs/${runId}/explanations/global`,
      payload ?? {},
      { timeout: 180_000 }
    );
    return response.data;
  },

  async submitRunGlobalExplanationJob(
    runId: number,
    payload?: ExplainGlobalRequest
  ): Promise<GlobalExplanationJobStatusResponse> {
    const response = await apiClient.post<GlobalExplanationJobStatusResponse>(
      `/detection/runs/${runId}/explanations/global/jobs`,
      payload ?? {}
    );
    return response.data;
  },

  async getLatestRunGlobalExplanationJob(
    runId: number
  ): Promise<GlobalExplanationJobStatusResponse> {
    const response = await apiClient.get<GlobalExplanationJobStatusResponse>(
      `/detection/runs/${runId}/explanations/global/jobs`
    );
    return response.data;
  },

  async getRunGlobalExplanationJob(
    runId: number,
    jobId: string
  ): Promise<GlobalExplanationJobStatusResponse> {
    const response = await apiClient.get<GlobalExplanationJobStatusResponse>(
      `/detection/runs/${runId}/explanations/global/jobs/${jobId}`
    );
    return response.data;
  },

  async listRuns(
    params?: DetectionRunsListParams
  ): Promise<DetectionRunListResponse> {
    const response = await apiClient.get<DetectionRunListResponse>(
      "/detection/runs",
      {
        params: buildQueryParams(params),
      }
    );
    return response.data;
  },

  async getRunDetail(
    runId: number,
    options?: {
      includePredictions?: boolean;
      offset?: number;
      limit?: number;
    }
  ): Promise<DetectionRunDetailResponse> {
    const response = await apiClient.get<DetectionRunDetailResponse>(
      `/detection/runs/${runId}`,
      {
        params: buildQueryParams({
          include_predictions: options?.includePredictions,
          offset: options?.offset,
          limit: options?.limit,
        }),
      }
    );
    return response.data;
  },

  async getRunPredictions(
    runId: number,
    params?: DetectionPredictionsQueryParams
  ): Promise<FlowPredictionPage> {
    const response = await apiClient.get<FlowPredictionPage>(
      `/detection/runs/${runId}/predictions`,
      {
        params: buildQueryParams(params),
      }
    );
    return response.data;
  },

  async generateRunAlerts(runId: number): Promise<AlertGenerationResponse> {
    const response = await apiClient.post<AlertGenerationResponse>(
      `/detection/runs/${runId}/alerts/generate`,
      undefined,
      {
        timeout: 30000,
      }
    );
    return response.data;
  },
};
