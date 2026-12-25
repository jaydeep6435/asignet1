import { ArrowRight, BellOff } from "lucide-react";
import { Link } from "react-router-dom";
import {
  AlertStatusBadge,
  CategoryBadge,
  PriorityHeuristicBadge,
  VerdictBadge,
} from "@/components/SocBadges";
import { EmptyState, ErrorState } from "@/components/ui/FeedbackStates";
import { Skeleton } from "@/components/ui/Skeleton";
import type { DashboardSectionState } from "@/hooks/useDashboardData";
import type { AlertSummary } from "@/types/alert";
import { formatDateTime } from "@/utils/formatters";

interface RecentAlertsCardProps {
  recentAlerts: DashboardSectionState<{
    items: AlertSummary[];
    total: number;
  } | null>;
  onRetry: () => void;
}

export function RecentAlertsCard({
  recentAlerts,
  onRetry,
}: RecentAlertsCardProps) {
  const { data, loading, error } = recentAlerts;
  const items = data?.items ?? [];

  return (
    <section className="aegis-glass-shell flex h-full flex-col justify-between rounded-[26px] p-6">
      <div>
        <div className="flex flex-wrap items-start justify-between gap-3">
          <div>
            <h2 className="text-[16px] font-semibold tracking-tight text-[#263C33]">
              Recent Security Alerts
            </h2>
            <p className="mt-0.5 text-xs text-[#557568]">
              Latest 5 persisted alerts ordered by creation time
            </p>
          </div>
          <Link
            to="/alerts"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-8 items-center gap-1.5 rounded-[18px] px-3.5 text-xs font-medium"
          >
            View All Alerts
            <ArrowRight className="h-3 w-3 text-[#557568]" />
          </Link>
        </div>

        {error && !data ? (
          <div className="mt-5">
            <ErrorState
              title={error.errorCode ?? "RECENT_ALERTS_FAILED"}
              statusCode={error.statusCode}
              message={error.message}
              onRetry={onRetry}
            />
          </div>
        ) : loading && !data ? (
          <div className="mt-5 space-y-2.5">
            {[0, 1, 2, 3].map((idx) => (
              <Skeleton key={idx} className="h-24 rounded-xl" />
            ))}
          </div>
        ) : items.length === 0 ? (
          <div className="mt-5">
            <EmptyState
              icon={<BellOff className="h-5 w-5" />}
              title="No alerts recorded"
              description="Non-benign detection findings will appear here for analyst triage."
            />
          </div>
        ) : (
          <div className="mt-5 space-y-2.5">
            {error && (
              <ErrorState
                tone="warning"
                title="Refresh error"
                message={error.message}
                onRetry={onRetry}
              />
            )}

            {items.map((alert) => (
              <Link
                key={alert.id}
                to={`/alerts?alert_id=${alert.id}&detection_run_id=${alert.detection_run_id}`}
                className="aegis-glass-card aegis-glass-pearl group block rounded-2xl px-4 py-3.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-mono text-xs font-semibold text-[#263C33]">
                      Alert #{alert.id}
                    </span>
                    <span className="aegis-glass-chip rounded-full px-2 py-0.5 font-mono text-[10px] font-medium text-[#557568]">
                      Run #{alert.detection_run_id}
                    </span>
                    <AlertStatusBadge status={alert.status} />
                  </div>
                  <span className="font-mono text-[11px] text-[#6E7A70]">
                    {formatDateTime(alert.created_at)}
                  </span>
                </div>

                <div className="mt-2.5 flex flex-wrap items-center gap-1.5">
                  <PriorityHeuristicBadge
                    priority={alert.model_evidence.triage_priority}
                  />
                  <CategoryBadge
                    category={alert.model_evidence.predicted_category}
                  />
                  <VerdictBadge verdict={alert.analyst_verdict} />
                </div>

                <div className="mt-2.5 flex flex-wrap items-center justify-between gap-2 border-t border-[#EAE8E0] pt-2 font-mono text-[11px] text-[#53645A]">
                  <span>
                    {alert.flow.src_ip}:{alert.flow.src_port} →{" "}
                    {alert.flow.dst_ip}:{alert.flow.dst_port} (
                    {alert.flow.protocol})
                  </span>
                  <span className="text-[#6E7A70]">
                    Class:{" "}
                    <span className="font-semibold text-[#1E241E]">
                      {alert.model_evidence.predicted_category === "UNKNOWN"
                        ? "None (Unconfirmed)"
                        : alert.model_evidence.predicted_class ?? "—"}
                    </span>
                  </span>
                </div>
              </Link>
            ))}
          </div>
        )}
      </div>
    </section>
  );
}
