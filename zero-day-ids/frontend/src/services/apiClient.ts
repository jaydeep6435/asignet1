import axios, { AxiosError, AxiosInstance } from "axios";
import type { ApiErrorPayload } from "@/types/system";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.trim() || "http://127.0.0.1:8000/api/v1";

export function buildQueryParams<T extends object>(
  params?: T
): Record<string, string | number | boolean> | undefined {
  if (!params) {
    return undefined;
  }
  const cleaned: Record<string, string | number | boolean> = {};
  for (const [key, rawValue] of Object.entries(params)) {
    if (rawValue === undefined || rawValue === null) {
      continue;
    }
    if (typeof rawValue === "string") {
      const trimmed = rawValue.trim();
      if (trimmed.length === 0) {
        continue;
      }
      cleaned[key] = trimmed;
      continue;
    }
    if (typeof rawValue === "number" && !Number.isFinite(rawValue)) {
      continue;
    }
    cleaned[key] = rawValue as number | boolean;
  }
  return cleaned;
}

export const apiClient: AxiosInstance = axios.create({
  baseURL: API_BASE_URL,
  timeout: 8000,
  headers: {
    "Content-Type": "application/json",
    Accept: "application/json",
  },
});

export interface StructuredApiError {
  statusCode: number | null;
  errorCode: string | null;
  message: string;
  details: unknown;
}

export function extractStructuredApiError(error: unknown): StructuredApiError {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<ApiErrorPayload>;
    const statusCode = axiosErr.response?.status ?? null;
    const payload = axiosErr.response?.data;
    const errorCode =
      typeof payload?.error === "string" && payload.error.trim()
        ? payload.error.trim()
        : null;

    let message = extractApiErrorMessage(error);
    if (
      errorCode === "VALIDATION_ERROR" &&
      Array.isArray(payload?.details) &&
      payload.details.length > 0
    ) {
      const firstDetail = payload.details[0] as { msg?: unknown; loc?: unknown };
      if (typeof firstDetail?.msg === "string") {
        const locStr = Array.isArray(firstDetail.loc)
          ? firstDetail.loc.join(".")
          : "";
        message = locStr ? `${locStr}: ${firstDetail.msg}` : firstDetail.msg;
      }
    }

    return {
      statusCode,
      errorCode,
      message,
      details: payload?.details ?? null,
    };
  }

  return {
    statusCode: null,
    errorCode: null,
    message: extractApiErrorMessage(error),
    details: null,
  };
}

export function extractApiErrorMessage(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<ApiErrorPayload>;
    if (axiosErr.response?.data?.message) {
      return axiosErr.response.data.message;
    }
    if (axiosErr.code === "ERR_NETWORK") {
      return `Unable to reach backend API at ${API_BASE_URL}. Ensure FastAPI is running.`;
    }
    if (axiosErr.message) {
      return axiosErr.message;
    }
  }
  if (error instanceof Error) {
    return error.message;
  }
  return "An unknown error occurred while contacting the backend.";
}
