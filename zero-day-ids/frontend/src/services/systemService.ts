import { apiClient } from "@/services/apiClient";
import type { HealthResponse, InfoResponse } from "@/types/system";

/**
 * Reusable system API service. Future domain services (traffic, detections, alerts,
 * explainability) should follow this pattern using `apiClient`.
 */
export const systemService = {
  async getHealth(): Promise<HealthResponse> {
    const response = await apiClient.get<HealthResponse>("/health");
    return response.data;
  },

  async getInfo(): Promise<InfoResponse> {
    const response = await apiClient.get<InfoResponse>("/info");
    return response.data;
  },
};
