import { AlertTriangle, Loader2, RefreshCw } from "lucide-react";
import { StatusBadge } from "@/components/StatusBadge";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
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
    <section>
      <div className="flex flex-wrap items-center justify-between gap-3 pb-3">
        <h2>Backend connection</h2>
        <div className="flex items-center gap-2">
          {badge}
          <button
            type="button"
            onClick={() => void refresh()}
            disabled={connectionState === "loading"}
            className="inline-flex items-center gap-1.5 rounded-lg border border-soc-border bg-soc-panel px-2.5 py-1.5 text-xs font-medium text-ink transition hover:border-primary-500/40 hover:text-ink-2 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${
                connectionState === "loading" ? "animate-spin" : ""
              }`}
            />
            {connectionState === "connected" ? "Check again" : "Retry"}
          </button>
        </div>
      </div>
      {connectionState === "loading" && (
        <div className="flex items-center gap-3 rounded-lg border border-primary-500/20 bg-primary-500/5 px-4 py-4 text-sm text-primary-700">
          <Loader2 className="h-4 w-4 animate-spin text-ink-2" />
          <span>Querying FastAPI health endpoint...</span>
        </div>
      )}

      {connectionState === "error" && (
        <div className="flex items-start gap-3 rounded-lg border border-critical-500/30 bg-critical-500/10 px-4 py-4 text-sm text-critical-700">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-critical-700" />
          <div>
            <p className="font-medium">Backend connection failed</p>
            <p className="mt-1 text-xs text-critical-700/90">{error}</p>
            <p className="mt-2 font-mono text-[11px] text-ink-2">
              Last attempted: {formatTimestamp(lastCheckedAt)}
            </p>
          </div>
        </div>
      )}

      {connectionState === "connected" && health && (
        <>
          <div className="line-item"><span>Last checked</span><time>{formatTimestamp(lastCheckedAt)}</time></div>
          <div className="line-item"><span>SQLite database</span><span>{health.database}</span></div>
          <h2 className="mt-6">Application information</h2>
          <div className="line-item"><span>Application</span><span>AEGISNET · v{health.version}</span></div>
          <div className="line-item"><span>Environment</span><span>{health.environment}</span></div>
        </>
      )}
    </section>
  );
}
