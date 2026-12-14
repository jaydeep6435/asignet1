import { BarChart3 } from "lucide-react";
import {
  CartesianGrid,
  ResponsiveContainer,
  XAxis,
  YAxis,
} from "recharts";
import { LineChart } from "recharts";
import { Card } from "@/components/Card";
import { StatusBadge } from "@/components/StatusBadge";

interface ChartPlaceholderCardProps {
  title: string;
  subtitle: string;
  emptyReason: string;
}

export function ChartPlaceholderCard({
  title,
  subtitle,
  emptyReason,
}: ChartPlaceholderCardProps) {
  return (
    <Card
      title={title}
      subtitle={subtitle}
      action={<StatusBadge variant="neutral" label="Awaiting Pipeline" />}
    >
      <div className="relative h-56 w-full rounded-lg border border-dashed border-slate-700/80 bg-soc-panel/40 p-3">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={[]}>
            <CartesianGrid stroke="#1e293b" strokeDasharray="3 3" />
            <XAxis stroke="#475569" fontSize={11} />
            <YAxis stroke="#475569" fontSize={11} />
          </LineChart>
        </ResponsiveContainer>
        <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center px-4 text-center">
          <div className="rounded-full border border-slate-700 bg-soc-surface p-2.5 text-slate-400">
            <BarChart3 className="h-5 w-5" />
          </div>
          <p className="mt-3 text-sm font-medium text-slate-200">
            No Telemetry Data Available
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-400">{emptyReason}</p>
        </div>
      </div>
    </Card>
  );
}
