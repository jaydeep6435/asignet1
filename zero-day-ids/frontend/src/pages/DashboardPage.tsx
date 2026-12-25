import { ArrowRight, Bell, RefreshCw } from "lucide-react";
import { Link } from "react-router-dom";
import { AlertPriorityChartCard } from "@/components/AlertPriorityChartCard";
import {
  InsightCarousel,
  type InsightCardItem,
} from "@/components/InsightCarousel";
import { RecentAlertsCard } from "@/components/RecentAlertsCard";
import { ErrorState, Skeleton } from "@/components/ui";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
import { useDashboardData } from "@/hooks/useDashboardData";
import { API_BASE_URL } from "@/services/apiClient";
import { formatTimestamp } from "@/utils/formatters";

interface DashboardPageProps {
  backendStatus: BackendStatusResult;
}

export function DashboardPage({ backendStatus }: DashboardPageProps) {
  const dashboard = useDashboardData();
  const stats = dashboard.trafficStats;

  const isSyncing =
    backendStatus.connectionState === "loading" || dashboard.isRefreshingAny;

  const handleRefreshAll = () => {
    void Promise.all([backendStatus.refresh(), dashboard.refreshAll()]);
  };

  const totalFlows = stats?.totalFlows ?? 0;
  const normalFlows = stats?.normalFlows ?? 0;
  const knownAttacks = stats?.knownAttacks ?? 0;
  const novelAttacks = stats?.novelAttacks ?? 0;
  const confirmedAttacks = knownAttacks + novelAttacks;
  const unknownCandidates = stats?.unknownCandidates ?? 0;

  const normalPct = totalFlows > 0 ? (normalFlows / totalFlows) * 100 : 0;
  const attackPct = totalFlows > 0 ? (confirmedAttacks / totalFlows) * 100 : 0;
  const unknownPct = totalFlows > 0 ? (unknownCandidates / totalFlows) * 100 : 0;

  const modelStatus = backendStatus.modelStatus;
  const threshold = modelStatus?.threshold;
  const stageLabel =
    backendStatus.modelAvailabilityState === "loaded_stage_a"
      ? "Stage A"
      : backendStatus.modelAvailabilityState === "loaded_stage_b"
        ? "Stage B"
        : backendStatus.modelAvailabilityState === "unloaded"
          ? "Model Unloaded"
          : "Model Unavailable";

  const priorities = dashboard.alertSummary.data?.by_triage_priority;
  const groups = [
    { label: "Model-predicted normal", value: normalFlows, pct: normalPct, color: "#557568" },
    { label: "Model-predicted attacks", value: confirmedAttacks, pct: attackPct, color: "#986D70" },
    { label: "Unknown · Unconfirmed", value: unknownCandidates, pct: unknownPct, color: "#B49A69" },
  ];
  const distPoints = [
    { label: "NORMAL", value: normalFlows },
    { label: "KNOWN", value: knownAttacks },
    { label: "NOVEL", value: novelAttacks },
    { label: "UNKNOWN", value: unknownCandidates },
  ].map(point => ({ ...point, pct: totalFlows ? point.value / totalFlows * 100 : 0 }));
  const dominantClass = [...distPoints].sort((a, b) => b.value - a.value)[0];

  const latestRun = dashboard.recentRuns[0] ?? null;

  return (
    <div className="space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <h1 className="text-[32px] font-semibold leading-tight tracking-[-0.025em] text-[#1E241E]">
            Security Overview
          </h1>
          <p className="caption mt-2">
            {stats
              ? `${stats.completedRunsInWindow} completed ${
                  stats.completedRunsInWindow === 1 ? "run" : "runs"
                }`
              : dashboard.detectionsLoading ? "Loading runs" : "Run data unavailable"}{" "}
            · {stageLabel}
            {dashboard.lastSyncedAt
              ? ` · Synced ${formatTimestamp(dashboard.lastSyncedAt)}`
              : ""}
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Link
            to="/detections"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-9 items-center gap-1.5 rounded-[18px] px-4 text-xs font-medium"
          >
            Detection Results
            <ArrowRight className="h-3.5 w-3.5 text-[#557568]" />
          </Link>
          <Link
            to="/alerts"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-9 items-center gap-1.5 rounded-[18px] px-4 text-xs font-medium"
          >
            <Bell className="h-3.5 w-3.5 text-[#557568]" />
            Alert Queue
          </Link>
          <button
            type="button"
            onClick={handleRefreshAll}
            disabled={isSyncing}
            className="aegis-btn-base aegis-btn-primary inline-flex h-9 items-center gap-1.5 rounded-[18px] px-4 text-xs font-semibold"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isSyncing ? "animate-spin" : ""}`}
            />
            Refresh
          </button>
        </div>
      </header>

      {backendStatus.connectionState === "error" && (
        <ErrorState
          title={`Backend API Offline (${API_BASE_URL})`}
          message={
            backendStatus.error ??
            "Ensure the FastAPI server is running and reachable."
          }
          onRetry={handleRefreshAll}
          retryLabel="Retry Connection"
        />
      )}

      <div className="grid gap-5 lg:grid-cols-12">
        <section className="aegis-glass-shell rounded-[26px] p-6 lg:col-span-8">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h2 className="text-[16px] font-semibold tracking-tight text-[#263C33]">
                Traffic Classification
              </h2>
              <p className="mt-0.5 text-xs text-[#557568]">
                Aggregated flow-run evaluations across completed detection runs
              </p>
            </div>
            <span className="aegis-glass-chip rounded-full px-3 py-1 font-mono text-[11px] font-medium text-[#263C33]">
              {stageLabel}
            </span>
          </div>
          {dashboard.detectionsError && !stats ? (
            <div className="mt-4">
              <ErrorState title="Traffic unavailable" message={dashboard.detectionsError.message}
                onRetry={() => void dashboard.retryDetections()} />
            </div>
          ) : !stats ? (dashboard.detectionsLoading ? <Skeleton className="my-6 h-48 rounded-2xl" /> : <p className="caption mt-4">No completed runs available.</p>) : (
            <div className="flow-summary">
              <div className="flow-ring aegis-glass-pearl rounded-full p-4">
                <svg viewBox="0 0 120 120" aria-hidden="true">
                  <circle cx="60" cy="60" r="52" fill="none" stroke="rgba(38, 60, 51, 0.08)" strokeWidth="10" />
                  {groups.map((g,i) => (
                    <circle key={g.label} cx="60" cy="60" r="52" fill="none" stroke={g.color}
                      strokeWidth="10" pathLength="100" strokeDasharray={g.pct + " 100"}
                      strokeDashoffset={-groups.slice(0,i).reduce((v,x)=>v+x.pct,0)} />
                  ))}
                </svg>
                <div className="text-center">
                  <strong key={totalFlows} className="metric text-3xl font-semibold tracking-tight text-[#263C33]">{totalFlows.toLocaleString()}</strong>
                  <p className="caption">Flow evaluations</p>
                </div>
              </div>
              <div className="aegis-glass-inset flex-1 rounded-2xl px-4 py-2">
                {groups.map(g => (
                  <div className="line-item" key={g.label}>
                    <span className="flex items-center text-[#263C33] font-medium"><i className="mr-2.5 inline-block h-2.5 w-2.5 rounded-full" style={{background:g.color}} />{g.label}</span>
                    <div><strong className="metric text-[#263C33]" key={g.value}>{g.value.toLocaleString()}</strong>
                      <div className="caption">{g.pct.toFixed(1)}%</div></div>
                  </div>
                ))}
                <details className="fold"><summary>Attack breakdown</summary>
                  <p className="caption pb-2">{knownAttacks.toLocaleString()} known · {novelAttacks.toLocaleString()} novel</p>
                </details>
              </div>
            </div>
          )}
        </section>
        {stats && totalFlows > 0 ? <InsightCarousel
          intervalMs={9000}
          cards={
            [
              {
                id: "zero-day",
                badge: "Zero-Day Insight",
                statusTag: "Unconfirmed",
                metric: stats ? unknownCandidates.toLocaleString() : "—",
                metricNote:
                  totalFlows > 0
                    ? `${unknownPct.toFixed(1)}% of evaluations`
                    : "0.0%",
                title: "What does unknown mean?",
                description: "These flows fell below the rejection threshold. They are unconfirmed anomalies, not confirmed zero-day attacks.",
                ctaLabel: "Inspect Candidates in Alerts",
                ctaTo: "/alerts?predicted_category=UNKNOWN",
              },
              {
                id: "posture",
                badge: "Detection Posture",
                statusTag: stageLabel,
                metric: totalFlows > 0 ? `${normalPct.toFixed(1)}%` : "—",
                metricNote: stats
                  ? `${normalFlows.toLocaleString()} normal`
                  : "No runs",
                title: "Model-predicted normal vs. flagged traffic",
                description: `${confirmedAttacks.toLocaleString()} model-predicted attacks (${attackPct.toFixed(
                  1
                )}%) and ${unknownCandidates.toLocaleString()} unknown candidates across ${totalFlows.toLocaleString()} flow evaluations.`,
                ctaLabel: "Inspect Detection Posture",
                ctaTo: "/detections",
              },
              {
                id: "distribution",
                badge: "Threat Distribution",
                statusTag: "4 Classes",
                metric: totalFlows > 0 ? dominantClass.label : "—",
                metricNote:
                  totalFlows > 0
                    ? `${dominantClass.pct.toFixed(1)}% share`
                    : "No data",
                title: "Dominant classification in window",
                description: `Known: ${knownAttacks.toLocaleString()} · Novel: ${novelAttacks.toLocaleString()} · Unknown: ${unknownCandidates.toLocaleString()} across ${
                  stats?.completedRunsInWindow ?? 0
                } completed runs.`,
                ctaLabel: "Explore Class Breakdown",
                ctaTo: "/detections",
              },
              {
                id: "activity",
                badge: "Recent Activity",
                statusTag: latestRun ? `Run #${latestRun.run_id}` : "Idle",
                metric: stats ? String(stats.completedRunsInWindow) : "—",
                metricNote: "completed runs",
                title: latestRun?.dataset_filename
                  ? `Latest: ${latestRun.dataset_filename}`
                  : "Awaiting detection run",
                description: latestRun
                  ? `Last run processed ${(
                      latestRun.summary?.total_flows ?? 0
                    ).toLocaleString()} flows${
                      latestRun.duration_ms != null
                        ? ` in ${(latestRun.duration_ms / 1000).toFixed(1)}s`
                        : ""
                    }.`
                  : "Build a bounded graph in Traffic Analysis and execute Stage A detection.",
                ctaLabel: "Open Traffic Analysis",
                ctaTo: "/traffic",
              },
            ] satisfies InsightCardItem[]
          }
        /> : (
          <aside className="paper lg:col-span-4">
            <h2>Zero-Day Insight</h2>
            <p className="caption mt-3">Insights require completed flow evaluations. Unknown candidates are unconfirmed until reviewed.</p>
          </aside>
        )}
      </div>

      <section className="aegis-glass-shell rounded-[26px] p-6">
        <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-[16px] font-semibold tracking-tight text-[#263C33]">
            Operations
          </h2>
          <span className="text-xs text-[#557568]">Live pipeline & model posture</span>
        </div>
        <div className="aegis-glass-inset rounded-2xl px-4">
          <Link className="line-item transition-colors hover:text-[#263C33]" to="/detections"><span>Latest detection</span>
            <span className="font-medium text-[#263C33]">{latestRun ? `Run #${latestRun.run_id} · ${latestRun.dataset_filename ?? "Dataset unavailable"}` : "No recent runs"}</span>
          </Link>
          <Link className="line-item transition-colors hover:text-[#263C33]" to="/alerts"><span>Alert priorities</span>
            <span className="text-[#263C33]">{priorities ? (["CRITICAL","HIGH","MEDIUM","LOW"] as const).map(k =>
              <span key={k} className="ml-3 inline-block capitalize">{k.toLowerCase()} <b>{(priorities[k] ?? 0).toLocaleString()}</b></span>
            ) : "Unavailable"}</span>
          </Link>
          <Link className="line-item transition-colors hover:text-[#263C33]" to="/model"><span>Runtime model</span>
            <span className="font-medium text-[#263C33]">{modelStatus?.experiment_id ?? stageLabel}{threshold != null && ` · Threshold ${threshold.toFixed(6)}`}</span>
          </Link>
        </div>
        <details className="fold mt-3" open>
          <summary>Alert distribution and recent alerts</summary>
          <div className="mt-2 grid grid-cols-1 gap-5 lg:grid-cols-12">
            <div className="lg:col-span-5">
              <AlertPriorityChartCard
                alertSummary={dashboard.alertSummary}
                onRetry={() => void dashboard.retryAlertSummary()}
              />
            </div>
            <div className="lg:col-span-7">
              <RecentAlertsCard
                recentAlerts={dashboard.recentAlerts}
                onRetry={() => void dashboard.retryRecentAlerts()}
              />
            </div>
          </div>
        </details>
      </section>
    </div>
  );
}
