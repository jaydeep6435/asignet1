import { BellOff } from "lucide-react";
import { Card } from "@/components/Card";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { StatusBadge } from "@/components/StatusBadge";

export function AlertsPage() {
  return (
    <div className="space-y-6">
      <PlaceholderBanner
        title="Security Alerting Pipeline Not Yet Implemented"
        description="Stage 10 alerting workflows will trigger when known attacks or high-novelty zero-day anomalies exceed configured thresholds. No simulated alerts are shown in Milestone 1."
      />

      <Card
        title="Active Security Alerts Queue"
        subtitle="Real-time incident triage feed (inactive in Milestone 1)"
        action={<StatusBadge variant="neutral" label="0 Alerts (Engine Offline)" />}
      >
        <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-soc-panel/50 px-6 py-14 text-center">
          <div className="rounded-full border border-slate-700 bg-soc-surface p-3 text-slate-400">
            <BellOff className="h-6 w-6" />
          </div>
          <p className="mt-4 text-sm font-medium text-slate-200">
            Alert Engine Not Active
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-400">
            Once the detection engine and SQLite alert persistence tables are built in
            upcoming milestones, flagged incidents and triage actions will appear here.
          </p>
        </div>
      </Card>
    </div>
  );
}
