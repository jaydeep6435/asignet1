import type { ReactNode } from "react";
import { Skeleton } from "@/components/ui/Skeleton";

export type MetricTone =
  | "default"
  | "primary"
  | "cyan"
  | "violet"
  | "success"
  | "warning"
  | "critical";

export interface MetricTileProps {
  label: string;
  value: string | number | null;
  subtitle?: string;
  tone?: MetricTone;
  icon?: ReactNode;
  badge?: ReactNode;
  sharePercent?: number | null;
  loading?: boolean;
  highlight?: boolean;
  className?: string;
}

const VALUE_TONE_CLASSES: Record<MetricTone, string> = {
  default: "text-ink",
  primary: "text-primary-700",
  cyan: "text-cyan-700",
  violet: "text-violet-700",
  success: "text-success-600",
  warning: "text-warning-600",
  critical: "text-critical-600",
};

const ICON_TONE_CLASSES: Record<MetricTone, string> = {
  default: "bg-surface-2 text-ink-2 border-line",
  primary: "bg-primary-50 text-primary border-primary-200",
  cyan: "bg-cyan-50 text-cyan-600 border-cyan-200",
  violet: "bg-violet-50 text-violet border-violet-200",
  success: "bg-success-50 text-success border-success-200",
  warning: "bg-warning-50 text-warning border-warning-200",
  critical: "bg-critical-50 text-critical border-critical-200",
};

const BAR_TONE_CLASSES: Record<MetricTone, string> = {
  default: "bg-primary",
  primary: "bg-primary",
  cyan: "bg-cyan",
  violet: "bg-violet",
  success: "bg-success",
  warning: "bg-warning",
  critical: "bg-critical",
};

export function MetricTile({
  label,
  value,
  subtitle,
  tone = "default",
  icon,
  badge,
  sharePercent = null,
  loading = false,
  highlight = false,
  className = "",
}: MetricTileProps) {
  const formattedValue =
    typeof value === "number" ? value.toLocaleString() : value;

  return (
    <div
      className={`flex flex-col justify-between p-4 transition-colors duration-150 ${
        highlight ? "bg-[#DCE3DA]/40 hover:bg-[#DCE3DA]/55" : "hover:bg-[#F7F5EF]/50"
      } ${className}`}
    >
      <div>
        <div className="flex items-start justify-between gap-2">
          <div className="min-w-0 space-y-1.5">
            <span className="block text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3">
              {label}
            </span>
            {badge}
          </div>
          {icon && (
            <span
              className={`flex h-8 w-8 shrink-0 items-center justify-center rounded-panel border ${ICON_TONE_CLASSES[tone]}`}
            >
              {icon}
            </span>
          )}
        </div>

        <div className="mt-3 flex items-baseline gap-2">
          {loading ? (
            <Skeleton className="h-7 w-20" />
          ) : formattedValue === null ? (
            <span className="font-mono text-[26px] font-semibold leading-[30px] text-ink-3">
              —
            </span>
          ) : (
            <span
              className={`font-mono text-[26px] font-semibold leading-[30px] tracking-tight tabular-nums ${VALUE_TONE_CLASSES[tone]}`}
            >
              {formattedValue}
            </span>
          )}
          {!loading && sharePercent !== null && Number.isFinite(sharePercent) && (
            <span className="font-mono text-xs font-medium text-ink-3 tabular-nums">
              {sharePercent.toFixed(1)}%
            </span>
          )}
        </div>
      </div>

      {(subtitle || (sharePercent !== null && Number.isFinite(sharePercent))) && (
        <div className="mt-2.5 space-y-2">
          {!loading && sharePercent !== null && Number.isFinite(sharePercent) && (
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-surface-3">
              <div
                className={`h-full rounded-full transition-all duration-300 ${BAR_TONE_CLASSES[tone]}`}
                style={{
                  width: `${Math.min(100, Math.max(sharePercent > 0 ? 3 : 0, sharePercent))}%`,
                }}
              />
            </div>
          )}
          {subtitle && (
            <p className="text-xs leading-relaxed text-ink-2">{subtitle}</p>
          )}
        </div>
      )}
    </div>
  );
}

export interface MetricStripProps {
  title?: string;
  meta?: ReactNode;
  children: ReactNode;
  columns?: 2 | 3 | 4 | 5;
  className?: string;
}

const COLUMN_CLASSES: Record<2 | 3 | 4 | 5, string> = {
  2: "sm:grid-cols-2",
  3: "sm:grid-cols-3",
  4: "sm:grid-cols-2 xl:grid-cols-4",
  5: "sm:grid-cols-2 lg:grid-cols-5",
};

export function MetricStrip({
  title,
  meta,
  children,
  columns = 4,
  className = "",
}: MetricStripProps) {
  return (
    <section
      className={`overflow-hidden rounded-card border border-line bg-surface shadow-ambient ${className}`}
    >
      {(title || meta) && (
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-line bg-surface-2 px-5 py-3">
          {title && (
            <span className="text-xs font-semibold uppercase tracking-[0.06em] text-ink">
              {title}
            </span>
          )}
          {meta && <div className="flex flex-wrap items-center gap-3">{meta}</div>}
        </div>
      )}
      <div
        className={`grid grid-cols-1 divide-y divide-line sm:divide-x sm:divide-y-0 ${COLUMN_CLASSES[columns]}`}
      >
        {children}
      </div>
    </section>
  );
}
