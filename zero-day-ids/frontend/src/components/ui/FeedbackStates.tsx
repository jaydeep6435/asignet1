import type { ReactNode } from "react";
import { AlertTriangle, Inbox } from "lucide-react";
import { Button } from "@/components/ui/Button";

export interface EmptyStateProps {
  icon?: ReactNode;
  title: string;
  description?: string;
  action?: ReactNode;
  className?: string;
}

export function EmptyState({
  icon,
  title,
  description,
  action,
  className = "",
}: EmptyStateProps) {
  return (
    <div
      className={`aegis-glass-inset flex flex-col items-center justify-center rounded-2xl border border-dashed border-[#557568]/30 px-5 py-10 text-center ${className}`}
    >
      <div className="aegis-glass-chip flex h-10 w-10 items-center justify-center rounded-full text-ink-3">
        {icon ?? <Inbox className="h-5 w-5" />}
      </div>
      <p className="mt-3 text-sm font-semibold text-ink">{title}</p>
      {description && (
        <p className="mt-1 max-w-md text-xs leading-relaxed text-ink-2">
          {description}
        </p>
      )}
      {action && <div className="mt-4">{action}</div>}
    </div>
  );
}

export interface ErrorStateProps {
  title: string;
  message: string;
  errorCode?: string | null;
  statusCode?: number | null;
  tone?: "critical" | "warning";
  onRetry?: () => void;
  retryLabel?: string;
  className?: string;
}

export function ErrorState({
  title,
  message,
  errorCode,
  statusCode,
  tone = "critical",
  onRetry,
  retryLabel = "Retry",
  className = "",
}: ErrorStateProps) {
  const isWarning = tone === "warning";

  return (
    <div
      role="alert"
      className={`flex flex-wrap items-center justify-between gap-3 rounded-panel border p-3.5 text-xs ${
        isWarning
          ? "border-warning-200 bg-warning-50 text-warning-700"
          : "border-critical-200 bg-critical-50 text-critical-700"
      } ${className}`}
    >
      <div className="flex min-w-0 flex-1 items-start gap-2.5">
        <AlertTriangle
          className={`mt-0.5 h-4 w-4 shrink-0 ${
            isWarning ? "text-warning" : "text-critical"
          }`}
        />
        <div className="min-w-0 flex-1 space-y-1">
          <div className="flex flex-wrap items-center gap-2">
            <span className="font-semibold">{title}</span>
            {errorCode && (
              <span
                className={`rounded-full border bg-surface px-2 py-0.5 font-mono text-[10px] font-semibold ${
                  isWarning
                    ? "border-warning-200 text-warning-700"
                    : "border-critical-200 text-critical-600"
                }`}
              >
                {errorCode}
              </span>
            )}
            {statusCode !== null && statusCode !== undefined && (
              <span className="font-mono text-[10px] opacity-80">
                HTTP {statusCode}
              </span>
            )}
          </div>
          <p className="break-words leading-relaxed opacity-90">{message}</p>
        </div>
      </div>
      {onRetry && (
        <Button
          variant={isWarning ? "secondary" : "danger"}
          size="sm"
          onClick={onRetry}
        >
          {retryLabel}
        </Button>
      )}
    </div>
  );
}
