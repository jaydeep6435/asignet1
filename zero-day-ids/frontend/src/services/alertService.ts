import { apiClient, buildQueryParams } from "@/services/apiClient";
import type {
  AlertDetailResponse,
  AlertListResponse,
  AlertSummaryParams,
  AlertSummaryStatsResponse,
  AlertTriageUpdateRequest,
  AlertsListParams,
  OperatorCredentialsHeaders,
} from "@/types/alert";

export const alertService = {
  async listAlerts(params?: AlertsListParams): Promise<AlertListResponse> {
    const response = await apiClient.get<AlertListResponse>("/alerts", {
      params: buildQueryParams(params),
    });
    return response.data;
  },

  async getAlertSummary(
    params?: AlertSummaryParams
  ): Promise<AlertSummaryStatsResponse> {
    const response = await apiClient.get<AlertSummaryStatsResponse>(
      "/alerts/summary",
      {
        params: buildQueryParams(params),
      }
    );
    return response.data;
  },

  async getAlertDetail(alertId: number): Promise<AlertDetailResponse> {
    const response = await apiClient.get<AlertDetailResponse>(
      `/alerts/${alertId}`
    );
    return response.data;
  },

  async updateAlert(
    alertId: number,
    payload: AlertTriageUpdateRequest,
    credentials: OperatorCredentialsHeaders
  ): Promise<AlertDetailResponse> {
    const headers: Record<string, string> = {};
    const trimmedOperatorId = credentials.operatorId.trim();
    if (trimmedOperatorId.length > 0) {
      headers["X-Aegis-Operator-Id"] = trimmedOperatorId;
    }
    const trimmedToken = credentials.operatorToken?.trim();
    if (trimmedToken && trimmedToken.length > 0) {
      headers["X-Aegis-Operator-Token"] = trimmedToken;
    }

    const response = await apiClient.patch<AlertDetailResponse>(
      `/alerts/${alertId}`,
      payload,
      { headers }
    );
    return response.data;
  },
};
