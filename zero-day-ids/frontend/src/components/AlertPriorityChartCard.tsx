import { ArrowRight, Bell, Info } from "lucide-react";
import { Link } from "react-router-dom";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import { EmptyState, ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import type { DashboardSectionState } from "@/hooks/useDashboardData";
import type { AlertSummaryStatsResponse, TriagePriority } from "@/types/alert";

interface AlertPriorityChartCardProps {
  alertSummary: DashboardSectionState<AlertSummaryStatsResponse | null>;
  onRetry: () => void;
}

const PRIORITY_ORDER: readonly {
  key: TriagePriority;
  label: string;
  fill: string;
  dotColor: string;
  textColor: string;
  chipBorder: string;
}[] = [
  {
    key: "CRITICAL",
    label: "CRITICAL",
    fill: "#986D70",
    dotColor: "#986D70",
    textColor: "#6B4246",
    chipBorder: "border-[#986D70]/35",
  },
  {
    key: "HIGH",
    label: "HIGH",
    fill: "#B49A69",
    dotColor: "#B49A69",
    textColor: "#6E5A34",
    chipBorder: "border-[#B49A69]/40",
  },
  {
    key: "MEDIUM",
    label: "MEDIUM",
    fill: "#557568",
    dotColor: "#557568",
    textColor: "#263C33",
    chipBorder: "border-[#557568]/35",
  },
  {
    key: "LOW",
    label: "LOW",
    fill: "#333A35",
    dotColor: "#333A35",
    textColor: "#333A35",
    chipBorder: "border-[#333A35]/25",
  },
];

export function AlertPriorityChartCard({
  alertSummary,
  onRetry,
}: AlertPriorityChartCardProps) {
  const { data, loading, error } = alertSummary;

  const chartData = PRIORITY_ORDER.map((item) => ({
    priority: item.label,
    count: data?.by_triage_priority?.[item.key] ?? 0,
    fill: item.fill,
  }));

  return (
    <section className="aegis-alert-shell flex h-full flex-col justify-between overflow-hidden rounded-[24px] p-6">
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-12 -top-12 h-44 w-44 rounded-full bg-[#B49A69]/15 blur-2xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-16 -left-10 h-44 w-44 rounded-full bg-[#557568]/15 blur-2xl"
      />

      <div className="relative z-10">
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-[17px] font-semibold tracking-tight text-[#263C33]">
              Alert Summary &amp; Priority Heuristic
            </h2>
            <p className="mt-0.5 text-xs text-[#557568]">
              Aggregated triage counts across persisted alerts
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="rounded-full border border-white/75 bg-[#F7F5EF]/70 px-3 py-1 text-[11px] font-medium text-[#333A35] backdrop-blur-md">
              Model Heuristic
            </span>
            <Link
              to="/alerts"
              className="aegis-btn-base aegis-btn-primary inline-flex h-8 items-center gap-1.5 rounded-[18px] px-3.5 text-xs font-medium"
            >
              Triage Queue
              <ArrowRight className="h-3 w-3" />
            </Link>
          </div>
        </div>

        {error && !data ? (
          <div className="mt-5">
            <ErrorState
              title={error.errorCode ?? "ALERT_SUMMARY_FAILED"}
              statusCode={error.statusCode}
              message={error.message}
              onRetry={onRetry}
            />
          </div>
        ) : loading && !data ? (
          <div className="mt-5 space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <Skeleton className="h-28 rounded-[22px]" />
              <Skeleton className="h-28 rounded-[22px]" />
              <Skeleton className="h-28 rounded-[22px]" />
            </div>
            <Skeleton className="h-44 rounded-[22px]" />
          </div>
        ) : !data || data.total_alerts === 0 ? (
          <div className="mt-5 space-y-4">
            <EmptyState
              icon={<Bell className="h-5 w-5" />}
              title="No persisted security alerts yet"
              description="Completed detection runs that identify known attacks, novel attacks, or unconfirmed zero-day candidates automatically persist alerts here."
            />
            <p className="text-[11px] text-[#557568]">
              Priority heuristic basis:{" "}
              <span className="font-mono text-[#263C33]">
                {data?.priority_basis ?? "model_score_margin_heuristic"}
              </span>{" "}
              — indicates distance from model acceptance threshold, not
              real-world operational severity.
            </p>
          </div>
        ) : (
          <div className="mt-5 space-y-4">
            {error && (
              <ErrorState
                tone="warning"
                title="Refresh error"
                message={error.message}
                onRetry={onRetry}
              />
            )}

            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="aegis-alert-glass-card aegis-alert-glass-pearl flex flex-col justify-between rounded-[22px] p-4">
                <span className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#557568]">
                  Total Alerts
                </span>
                <p className="mt-2 font-mono text-[28px] font-semibold leading-none tabular-nums tracking-tight text-[#263C33]">
                  {data.total_alerts.toLocaleString()}
                </p>
                <div className="mt-3 flex flex-wrap items-center gap-1.5 text-[10px] font-medium text-[#333A35]">
                  <span className="rounded-full border border-white/75 bg-white/55 px-2 py-0.5">
                    New {data.by_status?.NEW ?? 0}
                  </span>
                  <span className="rounded-full border border-white/75 bg-white/55 px-2 py-0.5">
                    Investigating {data.by_status?.INVESTIGATING ?? 0}
                  </span>
                </div>
              </div>

              <div className="aegis-alert-glass-card aegis-alert-glass-burgundy flex flex-col justify-between rounded-[22px] p-4">
                <span className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#6B4246]">
                  Model-Predicted Attacks
                </span>
                <p className="mt-2 font-mono text-[28px] font-semibold leading-none tabular-nums tracking-tight text-[#5E3539]">
                  {data.model_confirmed_attack_count.toLocaleString()}
                </p>
                <p className="mt-3 text-[11px] font-medium text-[#6B4246]/90">
                  Model prediction · not confirmed
                </p>
              </div>

              <div className="aegis-alert-glass-card aegis-alert-glass-emerald flex flex-col justify-between rounded-[22px] p-4">
                <span className="text-[10px] font-semibold uppercase tracking-[0.09em] text-[#263C33]">
                  Zero-Day Candidates
                </span>
                <p className="mt-2 font-mono text-[28px] font-semibold leading-none tabular-nums tracking-tight text-[#263C33]">
                  {data.zero_day_candidate_count.toLocaleString()}
                </p>
                <span className="mt-3 inline-flex w-fit items-center rounded-full border border-[#557568]/25 bg-[#F7F5EF]/65 px-2 py-0.5 text-[10px] font-semibold text-[#263C33]">
                  Unconfirmed UNKNOWN
                </span>
              </div>
            </div>

            <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
              {PRIORITY_ORDER.map((item) => (
                <div
                  key={item.key}
                  className={`aegis-alert-glass-chip flex items-center justify-between rounded-[14px] px-3 py-2 text-xs ${item.chipBorder}`}
                >
                  <span
                    className="inline-flex items-center gap-1.5 font-mono text-[10px] font-semibold tracking-wide"
                    style={{ color: item.textColor }}
                  >
                    <span
                      className="h-2 w-2 rounded-full"
                      style={{ backgroundColor: item.dotColor }}
                    />
                    {item.label}
                  </span>
                  <span
                    className="font-mono text-sm font-semibold tabular-nums"
                    style={{ color: item.textColor }}
                  >
                    {(data.by_triage_priority?.[item.key] ?? 0).toLocaleString()}
                  </span>
                </div>
              ))}
            </div>

            <div className="aegis-alert-glass-chart h-48 w-full rounded-[22px] px-3 pt-4">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  margin={{ top: 8, right: 12, left: -16, bottom: 2 }}
                >
                  <CartesianGrid
                    strokeDasharray="3 4"
                    stroke="rgba(51, 58, 53, 0.11)"
                    vertical={false}
                  />
                  <XAxis
                    dataKey="priority"
                    tick={{ fill: "#333A35", fontSize: 10, fontWeight: 600 }}
                    axisLine={{ stroke: "rgba(51, 58, 53, 0.14)" }}
                    tickLine={false}
                  />
                  <YAxis
                    allowDecimals={false}
                    tick={{ fill: "#557568", fontSize: 10 }}
                    axisLine={{ stroke: "rgba(51, 58, 53, 0.14)" }}
                    tickLine={false}
                  />
                  <Tooltip
                    cursor={{ fill: "rgba(38, 60, 51, 0.06)" }}
                    contentStyle={{
                      backgroundColor: "rgba(247, 245, 239, 0.92)",
                      backdropFilter: "blur(16px)",
                      borderColor: "rgba(255, 255, 255, 0.85)",
                      borderRadius: "16px",
                      boxShadow: "0 10px 30px rgba(38, 60, 51, 0.12)",
                      fontSize: "12px",
                      color: "#263C33",
                    }}
                    labelStyle={{ color: "#263C33", fontWeight: 600 }}
                    itemStyle={{ color: "#557568" }}
                  />
                  <Bar
                    dataKey="count"
                    name="Alerts"
                    radius={[10, 10, 3, 3]}
                    maxBarSize={46}
                  >
                    {chartData.map((entry) => (
                      <Cell key={entry.priority} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>
        )}
      </div>

      {data && data.total_alerts > 0 && (
        <div className="relative z-10 mt-4 flex items-start gap-2 rounded-[16px] border border-white/65 bg-[#F7F5EF]/55 px-3.5 py-2.5 text-[11px] leading-relaxed text-[#333A35] backdrop-blur-md">
          <Info className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#557568]" />
          <span>
            Priority heuristic (
            <span className="font-mono font-medium text-[#263C33]">
              {data.priority_basis}
            </span>
            ) reflects model similarity margin/deficit relative to threshold,
            not operational impact or real-world severity.
          </span>
        </div>
      )}
    </section>
  );
}
