import { Network, UploadCloud } from "lucide-react";
import { Card } from "@/components/Card";
import { ChartPlaceholderCard } from "@/components/ChartPlaceholderCard";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { StatusBadge } from "@/components/StatusBadge";

export function TrafficAnalysisPage() {
  return (
    <div className="space-y-6">
      <PlaceholderBanner
        title="Traffic Collection & Graph Construction Not Yet Implemented"
        description="Stages 1, 2, and 4 (Network Traffic Collection, Data Preprocessing, and Graph Construction) are scheduled for future milestones. Packet capture ingestion and flow-graph inspection will appear on this page."
      />

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card
          title="Traffic Capture & Dataset Ingestion"
          subtitle="Planned interface for PCAP / NetFlow / CIC-IDS sample loading"
          action={<StatusBadge variant="neutral" label="Not Implemented" />}
        >
          <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-soc-panel/50 px-6 py-10 text-center">
            <UploadCloud className="h-8 w-8 text-slate-500" />
            <p className="mt-3 text-sm font-medium text-slate-200">
              Ingestion Pipeline Inactive
            </p>
            <p className="mt-1 max-w-sm text-xs text-slate-400">
              Local dataset loaders and flow preprocessors will be wired to `/data/raw`
              and `/data/processed` in Milestone 2.
            </p>
          </div>
        </Card>

        <Card
          title="Traffic Graph Topology Preview"
          subtitle="Planned host-to-host and flow-edge graph view (NetworkX / PyG)"
          action={<StatusBadge variant="neutral" label="Not Implemented" />}
        >
          <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-soc-panel/50 px-6 py-10 text-center">
            <Network className="h-8 w-8 text-slate-500" />
            <p className="mt-3 text-sm font-medium text-slate-200">
              Graph Builder Offline
            </p>
            <p className="mt-1 max-w-sm text-xs text-slate-400">
              Dynamic traffic graphs constructed for the Graph Transformer encoder will be
              inspected here.
            </p>
          </div>
        </Card>
      </div>

      <ChartPlaceholderCard
        title="Protocol & Flow Distribution"
        subtitle="Reserved for preprocessed traffic telemetry"
        emptyReason="No flow records have been processed because the traffic preprocessing module is not implemented yet."
      />
    </div>
  );
}
