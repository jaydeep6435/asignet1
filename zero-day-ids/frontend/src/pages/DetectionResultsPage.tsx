import { BrainCircuit, ShieldAlert } from "lucide-react";
import { Card } from "@/components/Card";
import { PlaceholderBanner } from "@/components/PlaceholderBanner";
import { StatusBadge } from "@/components/StatusBadge";

export function DetectionResultsPage() {
  return (
    <div className="space-y-6">
      <PlaceholderBanner
        title="Intrusion Detection & SHAP Explainability Not Yet Implemented"
        description="Known/unknown attack classification (Graph Transformer + Contrastive Learning + Few-Shot Classification) and SHAP feature attribution are not implemented in Milestone 1. No synthetic predictions or fabricated accuracy scores are generated."
      />

      <Card
        title="Classification Results (Known & Zero-Day)"
        subtitle="Reserved for flow-level intrusion detection outputs"
        action={<StatusBadge variant="neutral" label="Awaiting Inference Engine" />}
      >
        <div className="overflow-x-auto">
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-soc-border text-slate-400">
                <th className="pb-3 font-medium">Flow ID</th>
                <th className="pb-3 font-medium">Source / Destination</th>
                <th className="pb-3 font-medium">Classification</th>
                <th className="pb-3 font-medium">Novelty Score</th>
                <th className="pb-3 font-medium">SHAP Attribution</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td colSpan={5} className="py-12 text-center">
                  <div className="mx-auto flex max-w-md flex-col items-center">
                    <ShieldAlert className="h-7 w-7 text-slate-500" />
                    <p className="mt-3 text-sm font-medium text-slate-200">
                      No Detection Records Available
                    </p>
                    <p className="mt-1 text-xs text-slate-400">
                      Detection results will populate once the ML inference service is
                      implemented in future milestones.
                    </p>
                  </div>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </Card>

      <Card
        title="SHAP Feature Attribution Panel"
        subtitle="Stage 9: Explainable AI justification for flagged flows"
        action={<StatusBadge variant="neutral" label="Not Implemented" />}
      >
        <div className="flex flex-col items-center justify-center rounded-lg border border-dashed border-slate-700 bg-soc-panel/50 px-6 py-10 text-center">
          <BrainCircuit className="h-8 w-8 text-slate-500" />
          <p className="mt-3 text-sm font-medium text-slate-200">
            SHAP Explainer Unavailable
          </p>
          <p className="mt-1 max-w-md text-xs text-slate-400">
            Per-flow SHAP contribution plots explaining why a flow was classified as
            benign, known attack, or zero-day anomaly will appear here.
          </p>
        </div>
      </Card>
    </div>
  );
}
