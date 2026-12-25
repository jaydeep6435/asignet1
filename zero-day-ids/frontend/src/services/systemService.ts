import { apiClient } from "@/services/apiClient";
import type {
  HealthResponse,
  InfoResponse,
  SystemResetRequest,
  SystemResetResponse,
} from "@/types/system";

export const systemService = {
  async getHealth(): Promise<HealthResponse> {
    const response = await apiClient.get<HealthResponse>("/health");
    return response.data;
  },

  async getInfo(): Promise<InfoResponse> {
    const response = await apiClient.get<InfoResponse>("/info");
    return response.data;
  },

  async resetSystem(
    payload: SystemResetRequest,
    operator?: { operatorId?: string; operatorToken?: string }
  ): Promise<SystemResetResponse> {
    const headers: Record<string, string> = {};
    if (operator?.operatorId?.trim()) {
      headers["X-Aegis-Operator-Id"] = operator.operatorId.trim();
    }
    if (operator?.operatorToken) {
      headers["X-Aegis-Operator-Token"] = operator.operatorToken;
    }
    const response = await apiClient.post<SystemResetResponse>(
      "/system/reset",
      payload,
      { headers, timeout: 60_000 }
    );
    return response.data;
  },
};
