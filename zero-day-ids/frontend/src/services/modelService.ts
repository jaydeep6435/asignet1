import { apiClient } from "@/services/apiClient";
import type {
  BaselineExperimentListResponse,
  LoadModelRequest,
  ModelStatusResponse,
} from "@/types/model";

export const modelService = {
  async getModelStatus(): Promise<ModelStatusResponse> {
    const response = await apiClient.get<ModelStatusResponse>("/models/status");
    return response.data;
  },

  async listExperiments(): Promise<BaselineExperimentListResponse> {
    const response = await apiClient.get<BaselineExperimentListResponse>(
      "/models/experiments"
    );
    return response.data;
  },

  async loadModel(payload: LoadModelRequest): Promise<ModelStatusResponse> {
    const response = await apiClient.post<ModelStatusResponse>(
      "/models/load",
      payload,
      { timeout: 60_000 }
    );
    return response.data;
  },

  async unloadModel(): Promise<ModelStatusResponse> {
    const response = await apiClient.post<ModelStatusResponse>("/models/unload");
    return response.data;
  },
};
