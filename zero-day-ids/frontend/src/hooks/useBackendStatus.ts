import { useCallback, useEffect, useState } from "react";
import { extractApiErrorMessage } from "@/services/apiClient";
import { systemService } from "@/services/systemService";
import type {
  ApiConnectionState,
  HealthResponse,
  InfoResponse,
} from "@/types/system";

export interface BackendStatusResult {
  connectionState: ApiConnectionState;
  health: HealthResponse | null;
  info: InfoResponse | null;
  error: string | null;
  lastCheckedAt: string | null;
  refresh: () => Promise<void>;
}

export function useBackendStatus(): BackendStatusResult {
  const [connectionState, setConnectionState] =
    useState<ApiConnectionState>("loading");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [info, setInfo] = useState<InfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setConnectionState("loading");
    setError(null);

    try {
      const [healthData, infoData] = await Promise.all([
        systemService.getHealth(),
        systemService.getInfo(),
      ]);
      setHealth(healthData);
      setInfo(infoData);
      setConnectionState("connected");
      setLastCheckedAt(new Date().toISOString());
    } catch (err) {
      setHealth(null);
      setError(extractApiErrorMessage(err));
      setConnectionState("error");
      setLastCheckedAt(new Date().toISOString());
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return {
    connectionState,
    health,
    info,
    error,
    lastCheckedAt,
    refresh,
  };
}
