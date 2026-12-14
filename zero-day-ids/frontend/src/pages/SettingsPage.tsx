import { SlidersHorizontal } from "lucide-react";
import { BackendConnectionCard } from "@/components/BackendConnectionCard";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
import { API_BASE_URL } from "@/services/apiClient";

interface SettingsPageProps {
  backendStatus: BackendStatusResult;
}

export function SettingsPage({ backendStatus }: SettingsPageProps) {
  return (
    <div className="space-y-6">
      <BackendConnectionCard status={backendStatus} />

      <Card
        title="Frontend Runtime Configuration"
        subtitle="Public client environment settings (no sensitive credentials exposed)"
        action={
          <div className="flex items-center gap-1.5 text-xs text-slate-400">
            <SlidersHorizontal className="h-3.5 w-3.5 text-sky-400" />
            <span>Read-Only</span>
          </div>
        }
      >
        <div className="divide-y divide-soc-border text-xs">
          <div className="flex flex-col justify-between gap-1 py-3 sm:flex-row sm:items-center">
            <span className="text-slate-400">Backend API Base URL</span>
            <span className="font-mono text-slate-100">{API_BASE_URL}</span>
          </div>
          <div className="flex flex-col justify-between gap-1 py-3 sm:flex-row sm:items-center">
            <span className="text-slate-400">Default Theme</span>
            <StatusBadge variant="info" label="SOC Dark Mode" />
          </div>
          <div className="flex flex-col justify-between gap-1 py-3 sm:flex-row sm:items-center">
            <span className="text-slate-400">Detection Threshold Controls</span>
            <StatusBadge variant="neutral" label="Deferred to Milestone 2+" />
          </div>
        </div>
      </Card>
    </div>
  );
}
