import { AlertTriangle, CheckCircle2, Database, Loader2, RefreshCw, Server } from "lucide-react";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
import { API_BASE_URL } from "@/services/apiClient";
import { formatTimestamp } from "@/utils/formatters";

interface BackendConnectionCardProps {
  status: BackendStatusResult;
}

export function BackendConnectionCard({ status }: BackendConnectionCardProps) {
  const { connectionState, health, error, lastCheckedAt, refresh } = status;

  const badge = (() => {
    if (connectionState === "loading") {
      return <StatusBadge variant="info" label="Checking API..." dot />;
    }
    if (connectionState === "connected" && health?.status === "healthy") {
      return <StatusBadge variant="success" label="Connected (Healthy)" dot />;
    }
    if (connectionState === "connected" && health?.status === "degraded") {
      return <StatusBadge variant="warning" label="Connected (Degraded)" dot />;
    }
    return <StatusBadge variant="error" label="Disconnected" dot />;
  })();

  return (
    <Card
      title="Backend API Connectivity"
      subtitle={`Live check against GET ${API_BASE_URL}/health`}
      action={
        <div className="flex items-center gap-2">
          {badge}
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={connectionState === "loading"}
            className="inline-flex items-center gap-1.5 rounded-lg border border-soc-border bg-soc-panel px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-500/40 hover:text-sky-300 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${
                connectionState === "loading" ? "animate-spin" : ""
              }`}
            />
            Retry
          </button>
        </div>
      }
    >
      {connectionState === "loading" && (
        <div className="flex items-center gap-3 rounded-lg border border-sky-500/20 bg-sky-500/5 px-4 py-4 text-sm text-sky-200">
          <Loader2 className="h-4 w-4 animate-spin text-sky-400" />
          <span>Querying FastAPI health endpoint...</span>
        </div>
      )}

      {connectionState === "error" && (
        <div className="flex items-start gap-3 rounded-lg border border-rose-500/30 bg-rose-500/10 px-4 py-4 text-sm text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <div>
            <p className="font-medium">Backend connection failed</p>
            <p className="mt-1 text-xs text-rose-300/90">{error}</p>
            <p className="mt-2 font-mono text-[11px] text-slate-400">
              Last attempted: {formatTimestamp(lastCheckedAt)}
            </p>
          </div>
        </div>
      )}

      {connectionState === "connected" && health && (
        <div className="space-y-4">
          <div className="flex items-center gap-2.5 rounded-lg border border-emerald-500/20 bg-emerald-500/5 px-4 py-3 text-xs text-emerald-200">
            <CheckCircle2 className="h-4 w-4 shrink-0 text-emerald-400" />
            <span>
              Backend responded with live status from FastAPI. Last verified at{" "}
              <span className="font-mono">{formatTimestamp(lastCheckedAt)}</span>.
            </span>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-4">
            <div className="rounded-lg border border-soc-border bg-soc-panel/70 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
                <Server className="h-3.5 w-3.5 text-sky-400" />
                Application
              </div>
              <p className="mt-1.5 font-mono text-sm font-semibold text-slate-100">
                {health.application}
              </p>
            </div>

            <div className="rounded-lg border border-soc-border bg-soc-panel/70 p-3">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                Version
              </div>
              <p className="mt-1.5 font-mono text-sm font-semibold text-slate-100">
                v{health.version}
              </p>
            </div>

            <div className="rounded-lg border border-soc-border bg-soc-panel/70 p-3">
              <div className="text-[11px] uppercase tracking-wider text-slate-400">
                Environment
              </div>
              <p className="mt-1.5 font-mono text-sm font-semibold capitalize text-slate-100">
                {health.environment}
              </p>
            </div>

            <div className="rounded-lg border border-soc-border bg-soc-panel/70 p-3">
              <div className="flex items-center gap-1.5 text-[11px] uppercase tracking-wider text-slate-400">
                <Database className="h-3.5 w-3.5 text-emerald-400" />
                SQLite Database
              </div>
              <p className="mt-1.5 font-mono text-sm font-semibold capitalize text-slate-100">
                {health.database}
              </p>
            </div>
          </div>
        </div>
      )}
    </Card>
  );
}
