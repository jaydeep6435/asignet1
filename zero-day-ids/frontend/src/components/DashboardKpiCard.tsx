import type { ReactNode } from "react";
import { StatusBadge } from "@/components/StatusBadge";
import { Skeleton } from "@/components/ui/Skeleton";

type MetricAccent = "default" | "success" | "error" | "info" | "warning";

interface DashboardKpiCardProps {
  title: string;
  value: number | null;
  icon: ReactNode;
  subtitle: string;
  accent?: MetricAccent;
  badge?: {
    variant: "success" | "warning" | "error" | "info" | "neutral";
    label: string;
  };
  loading?: boolean;
  hasError?: boolean;
  percentageShare?: number | null;
  highlight?: boolean;
}

const VALUE_ACCENT_CLASSES: Record<MetricAccent, string> = {
  default: "text-aegis-ink",
  success: "text-[#456451]",
  error: "text-[#8F504B]",
  info: "text-[#2962CC]",
  warning: "text-[#896936]",
};

const ICON_SURFACE_CLASSES: Record<MetricAccent, string> = {
  default: "bg-[#F2F5FA] text-[#4C5C74] border-[#E5EAF1]",
  success: "bg-[#EEF3EF] text-[#456451] border-[#C5D2C8]",
  error: "bg-[#FDF0F2] text-[#8F504B] border-[#F8D0D7]",
  info: "bg-[#EFF2EE] text-[#53645A] border-[#CFE0FC]",
  warning: "bg-[#FEF7EC] text-[#896936] border-[#FAE3BC]",
};

const BAR_FILL_CLASSES: Record<MetricAccent, string> = {
  default: "bg-[#53645A]",
  success: "bg-[#456451]",
  error: "bg-[#8F504B]",
  info: "bg-[#53645A]",
  warning: "bg-[#896936]",
};

export function DashboardKpiCard({
  title,
  value,
  icon,
  subtitle,
  accent = "default",
  badge,
  loading = false,
  hasError = false,
  percentageShare = null,
  highlight = false,
}: DashboardKpiCardProps) {
  return (
    <div
      className={`group flex flex-col justify-between p-5 transition-colors duration-200 ${
        highlight
          ? "bg-[#EFF2EE]/80 hover:bg-[#F1F6FF]"
          : "bg-transparent hover:bg-[#F7F6F1]"
      }`}
    >
      <div>
        <div className="flex items-start justify-between gap-2.5">
          <div className="min-w-0 space-y-1.5">
            <span className="block text-[11px] font-semibold uppercase tracking-[0.06em] text-aegis-muted">
              {title}
            </span>
            {badge && (
              <StatusBadge variant={badge.variant} label={badge.label} />
            )}
          </div>
          <div
            className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border transition-transform duration-200 group-hover:scale-105 ${ICON_SURFACE_CLASSES[accent]}`}
          >
            {icon}
          </div>
        </div>

        <div className="mt-4 flex items-baseline gap-2.5">
          {loading ? (
            <Skeleton className="h-8 w-24" />
          ) : hasError || value === null ? (
            <span className="font-mono text-2xl font-semibold text-[#99A6BA]">
              —
            </span>
          ) : (
            <span
              className={`font-mono text-[28px] font-semibold leading-none tracking-tight tabular-nums ${VALUE_ACCENT_CLASSES[accent]}`}
            >
              {value.toLocaleString()}
            </span>
          )}

          {!loading &&
            !hasError &&
            percentageShare !== null &&
            Number.isFinite(percentageShare) && (
              <span className="font-mono text-xs font-medium text-aegis-muted tabular-nums">
                {percentageShare.toFixed(1)}%
              </span>
            )}
        </div>
      </div>

      <div className="mt-3 space-y-2">
        {!loading &&
          !hasError &&
          percentageShare !== null &&
          Number.isFinite(percentageShare) && (
            <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#EEF2F7]">
              <div
                className={`h-full rounded-full transition-all duration-300 ${BAR_FILL_CLASSES[accent]}`}
                style={{
                  width: `${Math.min(100, Math.max(percentageShare > 0 ? 3 : 0, percentageShare))}%`,
                }}
              />
            </div>
          )}
        <p className="text-xs leading-relaxed text-aegis-secondary">
          {subtitle}
        </p>
      </div>
    </div>
  );
}
