import { PieChart as PieChartIcon, ShieldCheck } from "lucide-react";
import {
  Cell,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip as RechartsTooltip,
} from "recharts";
import { Card } from "@/components/Card";
import { EmptyState, ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import type { DashboardTrafficStats } from "@/hooks/useDashboardData";
import type { StructuredApiError } from "@/services/apiClient";

interface ThreatDistributionCardProps {
  stats: DashboardTrafficStats | null;
  loading: boolean;
  error: StructuredApiError | null;
  onRetry: () => void;
}

const SEGMENTS = [
  {
    key: "normal",
    label: "NORMAL",
    color: "#14946F",
    dotClass: "bg-success",
    textClass: "text-success-600",
  },
  {
    key: "known",
    label: "KNOWN_ATTACK",
    color: "#D2455C",
    dotClass: "bg-critical",
    textClass: "text-critical-600",
  },
  {
    key: "novel",
    label: "NOVEL_ATTACK (Stage B)",
    color: "#6D766F",
    dotClass: "bg-violet",
    textClass: "text-violet-700",
  },
  {
    key: "unknown",
    label: "UNKNOWN (Unconfirmed)",
    color: "#53645A",
    dotClass: "bg-primary",
    textClass: "text-primary-700",
  },
] as const;

export function ThreatDistributionCard({
  stats,
  loading,
  error,
  onRetry,
}: ThreatDistributionCardProps) {
  const counts = stats
    ? {
        normal: stats.normalFlows,
        known: stats.knownAttacks,
        novel: stats.novelAttacks,
        unknown: stats.unknownCandidates,
      }
    : null;

  const total = stats?.totalFlows ?? 0;

  const chartData = counts
    ? SEGMENTS.map((seg) => ({
        name: seg.label,
        value: counts[seg.key],
        color: seg.color,
      })).filter((d) => d.value > 0)
    : [];

  return (
    <Card
      eyebrow="Classification Posture"
      title="Threat Distribution"
      subtitle="Aggregated flow classification breakdown across completed runs"
      className="h-full"
    >
      {error && !stats ? (
        <ErrorState
          title={error.errorCode ?? "THREAT_DISTRIBUTION_FAILED"}
          statusCode={error.statusCode}
          message={error.message}
          onRetry={onRetry}
        />
      ) : loading && !stats ? (
        <div className="space-y-4">
          <Skeleton className="mx-auto h-44 w-44 rounded-full" />
          <div className="grid grid-cols-2 gap-2">
            <Skeleton className="h-10 rounded-panel" />
            <Skeleton className="h-10 rounded-panel" />
          </div>
        </div>
      ) : !stats || total === 0 ? (
        <EmptyState
          icon={<PieChartIcon className="h-5 w-5" />}
          title="No classified flows yet"
          description="Run detection on a prepared traffic graph to visualize NORMAL, KNOWN_ATTACK, NOVEL_ATTACK, and UNKNOWN candidate proportions."
        />
      ) : (
        <div className="space-y-4">
          <div className="relative h-48 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <PieChart>
                <Pie
                  data={chartData}
                  dataKey="value"
                  nameKey="name"
                  cx="50%"
                  cy="50%"
                  innerRadius={56}
                  outerRadius={78}
                  paddingAngle={chartData.length > 1 ? 3 : 0}
                  stroke="#FFFFFF"
                  strokeWidth={2}
                >
                  {chartData.map((entry) => (
                    <Cell key={entry.name} fill={entry.color} />
                  ))}
                </Pie>
                <RechartsTooltip
                  contentStyle={{
                    backgroundColor: "rgba(255, 255, 255, 0.96)",
                    borderColor: "#E4E9F0",
                    borderRadius: "12px",
                    boxShadow: "0 10px 30px rgba(20, 33, 58, 0.12)",
                    fontSize: "12px",
                    color: "#14213A",
                  }}
                  formatter={(val: number, name: string) => [
                    `${val.toLocaleString()} (${((val / total) * 100).toFixed(1)}%)`,
                    name,
                  ]}
                />
              </PieChart>
            </ResponsiveContainer>
            <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center text-center">
              <span className="font-mono text-xl font-semibold tabular-nums text-ink">
                {total.toLocaleString()}
              </span>
              <span className="text-[10px] font-semibold uppercase tracking-[0.06em] text-ink-3">
                Total Flows
              </span>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
            {SEGMENTS.map((seg) => {
              const val = counts?.[seg.key] ?? 0;
              const pct = total > 0 ? (val / total) * 100 : 0;
              return (
                <div
                  key={seg.key}
                  className="flex items-center justify-between gap-2 rounded-panel border border-line bg-surface-2 px-3 py-2 text-xs"
                >
                  <span className="flex min-w-0 items-center gap-2">
                    <span className={`h-2 w-2 shrink-0 rounded-full ${seg.dotClass}`} />
                    <span className="truncate font-medium text-ink-2">
                      {seg.label}
                    </span>
                  </span>
                  <span className={`shrink-0 font-mono font-semibold tabular-nums ${seg.textClass}`}>
                    {val.toLocaleString()}{" "}
                    <span className="text-[10px] font-normal text-ink-3">
                      ({pct.toFixed(0)}%)
                    </span>
                  </span>
                </div>
              );
            })}
          </div>

          <div className="flex items-center gap-2 rounded-panel border border-line bg-surface-2 px-3 py-2 text-[11px] text-ink-2">
            <ShieldCheck className="h-3.5 w-3.5 shrink-0 text-primary" />
            <span>
              UNKNOWN flows are threshold-rejected anomaly candidates awaiting analyst triage.
            </span>
          </div>
        </div>
      )}
    </Card>
  );
}
