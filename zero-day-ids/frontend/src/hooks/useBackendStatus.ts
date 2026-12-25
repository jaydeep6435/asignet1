import { useCallback, useEffect, useRef, useState } from "react";
import {
  extractApiErrorMessage,
  extractStructuredApiError,
  type StructuredApiError,
} from "@/services/apiClient";
import { modelService } from "@/services/modelService";
import { systemService } from "@/services/systemService";
import type { ModelAvailabilityState, ModelStatusResponse } from "@/types/model";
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
  modelStatus: ModelStatusResponse | null;
  modelStatusLoading: boolean;
  modelStatusError: StructuredApiError | null;
  modelAvailabilityState: ModelAvailabilityState;
  lastCheckedAt: string | null;
  refresh: () => Promise<void>;
  refreshModelStatus: () => Promise<void>;
}

function deriveModelAvailabilityState(
  modelStatus: ModelStatusResponse | null,
  modelStatusLoading: boolean,
  modelStatusError: StructuredApiError | null
): ModelAvailabilityState {
  if (modelStatusLoading && !modelStatus) {
    return "loading";
  }
  if (!modelStatus || modelStatusError) {
    return "unavailable";
  }
  if (modelStatus.status === "unloaded") {
    return "unloaded";
  }
  if (modelStatus.inference_mode === "stage_b") {
    return "loaded_stage_b";
  }
  return "loaded_stage_a";
}

export function useBackendStatus(): BackendStatusResult {
  const [connectionState, setConnectionState] =
    useState<ApiConnectionState>("loading");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [info, setInfo] = useState<InfoResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [modelStatusLoading, setModelStatusLoading] = useState(true);
  const [modelStatusError, setModelStatusError] =
    useState<StructuredApiError | null>(null);

  const [lastCheckedAt, setLastCheckedAt] = useState<string | null>(null);

  const fullRefreshSeqRef = useRef(0);
  const modelRefreshSeqRef = useRef(0);
  const refreshInFlightRef = useRef(false);
  const hasModelStatusRef = useRef(false);

  const refresh = useCallback(async () => {
    if (refreshInFlightRef.current) {
      return;
    }
    refreshInFlightRef.current = true;
    const seq = ++fullRefreshSeqRef.current;
    const modelSeq = ++modelRefreshSeqRef.current;

    setConnectionState((prev) => (prev === "connected" ? prev : "loading"));
    setError(null);
    setModelStatusLoading(!hasModelStatusRef.current);
    setModelStatusError(null);

    try {
      const [healthOutcome, infoOutcome, modelOutcome] = await Promise.allSettled([
        systemService.getHealth(),
        systemService.getInfo(),
        modelService.getModelStatus(),
      ]);

      if (seq !== fullRefreshSeqRef.current) {
        return;
      }

      if (healthOutcome.status === "fulfilled") {
        setHealth(healthOutcome.value);
        setConnectionState("connected");
        setError(null);
      } else {
        setHealth(null);
        setError(extractApiErrorMessage(healthOutcome.reason));
        setConnectionState("error");
      }

      if (infoOutcome.status === "fulfilled") {
        setInfo(infoOutcome.value);
      }

      if (modelSeq === modelRefreshSeqRef.current) {
        if (modelOutcome.status === "fulfilled") {
          hasModelStatusRef.current = true;
          setModelStatus(modelOutcome.value);
          setModelStatusError(null);
        } else {
          hasModelStatusRef.current = false;
          setModelStatus(null);
          setModelStatusError(extractStructuredApiError(modelOutcome.reason));
        }
        setModelStatusLoading(false);
      }

      setLastCheckedAt(new Date().toISOString());
    } finally {
      refreshInFlightRef.current = false;
    }
  }, []);

  const refreshModelStatus = useCallback(async () => {
    const modelSeq = ++modelRefreshSeqRef.current;
    setModelStatusLoading(true);
    setModelStatusError(null);

    try {
      const latest = await modelService.getModelStatus();
      if (modelSeq !== modelRefreshSeqRef.current) {
        return;
      }
      setModelStatus(latest);
      setModelStatusError(null);
    } catch (err) {
      if (modelSeq !== modelRefreshSeqRef.current) {
        return;
      }
      setModelStatus(null);
      setModelStatusError(extractStructuredApiError(err));
    } finally {
      if (modelSeq === modelRefreshSeqRef.current) {
        setModelStatusLoading(false);
      }
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    if (connectionState !== "error") {
      return;
    }
    const retryTimer = window.setInterval(() => {
      void refresh();
    }, 5_000);
    return () => window.clearInterval(retryTimer);
  }, [connectionState, refresh]);

  useEffect(() => {
    if (connectionState !== "connected") {
      return;
    }
    const pollTimer = window.setInterval(() => {
      void refresh();
    }, 30_000);
    return () => window.clearInterval(pollTimer);
  }, [connectionState, refresh]);

  const modelAvailabilityState = deriveModelAvailabilityState(
    modelStatus,
    modelStatusLoading,
    modelStatusError
  );

  return {
    connectionState,
    health,
    info,
    error,
    modelStatus,
    modelStatusLoading,
    modelStatusError,
    modelAvailabilityState,
    lastCheckedAt,
    refresh,
    refreshModelStatus,
  };
}
