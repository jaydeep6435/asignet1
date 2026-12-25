import { Check } from "lucide-react";

export interface ProgressBarProps {
  value?: number;
  tone?: "primary" | "success" | "warning" | "critical" | "cyan" | "violet";
  label?: string;
  showValue?: boolean;
  className?: string;
}

const FILL_CLASSES = {
  primary: "bg-primary",
  success: "bg-success",
  warning: "bg-warning",
  critical: "bg-critical",
  cyan: "bg-cyan",
  violet: "bg-violet",
};

export function ProgressBar({
  value,
  tone = "primary",
  label,
  showValue = false,
  className = "",
}: ProgressBarProps) {
  const isDeterminate = value !== undefined && Number.isFinite(value);
  const pct = isDeterminate ? Math.min(100, Math.max(0, value)) : 35;

  return (
    <div className={`space-y-1.5 ${className}`}>
      {(label || (showValue && isDeterminate)) && (
        <div className="flex items-center justify-between gap-2 text-[11px]">
          {label && <span className="font-medium text-ink-2">{label}</span>}
          {showValue && isDeterminate && (
            <span className="font-mono font-semibold text-ink tabular-nums">
              {Math.round(pct)}%
            </span>
          )}
        </div>
      )}
      <div
        role="progressbar"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={isDeterminate ? Math.round(pct) : undefined}
        className="h-2 w-full overflow-hidden rounded-full bg-surface-3"
      >
        <div
          className={`h-full rounded-full transition-all duration-200 ease-aegis ${
            FILL_CLASSES[tone]
          } ${isDeterminate ? "" : "animate-pulse"}`}
          style={{ width: `${pct}%` }}
        />
      </div>
    </div>
  );
}

export interface ProgressStepItem {
  id: string;
  label: string;
  detail?: string;
  state: "completed" | "active" | "upcoming";
}

export function StepProgress({
  steps,
  className = "",
}: {
  steps: ProgressStepItem[];
  className?: string;
}) {
  return (
    <ol
      className={`grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-5 ${className}`}
    >
      {steps.map((step, idx) => (
        <li
          key={step.id}
          className={`flex items-center gap-2.5 rounded-panel border px-3 py-2 transition-colors ${
            step.state === "active"
              ? "border-primary-200 bg-primary-50/70"
              : step.state === "completed"
                ? "border-success-200 bg-success-50/50"
                : "border-transparent bg-surface-2"
          }`}
        >
          <span
            className={`flex h-6 w-6 shrink-0 items-center justify-center rounded-full border font-mono text-[11px] font-semibold ${
              step.state === "completed"
                ? "border-success-200 bg-success-50 text-success"
                : step.state === "active"
                  ? "border-primary-200 bg-primary-50 text-primary"
                  : "border-line bg-surface text-ink-3"
            }`}
          >
            {step.state === "completed" ? (
              <Check className="h-3.5 w-3.5" />
            ) : (
              idx + 1
            )}
          </span>
          <div className="min-w-0">
            <p className="truncate text-xs font-semibold text-ink">{step.label}</p>
            {step.detail && (
              <p className="truncate text-[11px] text-ink-2">{step.detail}</p>
            )}
          </div>
        </li>
      ))}
    </ol>
  );
}
