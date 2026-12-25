import { useState } from "react";
import { Check, Copy } from "lucide-react";
import type {
  AlertCategory,
  AlertStatus,
  AlertType,
  AnalystVerdict,
  TriagePriority,
} from "@/types/alert";
import type { DetectionRunStatus, PredictionCategoryType } from "@/types/detection";

export function CategoryBadge({
  category,
}: {
  category: PredictionCategoryType | AlertCategory;
}) {
  switch (category) {
    case "NORMAL":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--normal">
          NORMAL
        </span>
      );
    case "KNOWN_ATTACK":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--known">
          KNOWN_ATTACK
        </span>
      );
    case "NOVEL_ATTACK":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--novel">
          NOVEL_ATTACK
        </span>
      );
    case "UNKNOWN":
      return (
        <span
          title="Unconfirmed model-rejected candidate; not a confirmed zero-day attack."
          className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--unknown"
        >
          UNKNOWN · UNCONFIRMED
        </span>
      );
  }
}

export function RunStatusBadge({ status }: { status: DetectionRunStatus }) {
  switch (status) {
    case "completed":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--normal">
          COMPLETED
        </span>
      );
    case "running":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--unknown">
          RUNNING
        </span>
      );
    case "failed":
      return (
        <span className="aegis-ind-badge aegis-ind-priority aegis-ind-priority--critical">
          FAILED
        </span>
      );
  }
}

export function PriorityHeuristicBadge({
  priority,
  compact = false,
}: {
  priority: TriagePriority;
  compact?: boolean;
}) {
  const clsMap: Record<TriagePriority, string> = {
    CRITICAL: "aegis-ind-priority--critical",
    HIGH: "aegis-ind-priority--high",
    MEDIUM: "aegis-ind-priority--medium",
    LOW: "aegis-ind-priority--low",
  };

  return (
    <span
      title="Priority heuristic derived from model similarity margin/deficit; does not represent real-world operational severity or attack impact."
      className="inline-flex items-center gap-2"
    >
      <span className={`aegis-ind-badge aegis-ind-priority ${clsMap[priority]}`}>
        {priority}
      </span>
      <span className="font-mono text-[10px] font-medium uppercase tracking-[0.08em] text-[#4B5347]">
        {compact ? "HEURISTIC" : "HEURISTIC / H"}
      </span>
    </span>
  );
}

export function AlertStatusBadge({ status }: { status: AlertStatus }) {
  const styleMap: Record<AlertStatus, string> = {
    NEW: "border-[#496553]/45 bg-[#E7EDE7] text-[#263C33]",
    ACKNOWLEDGED: "border-[#967332]/40 bg-[#F4EEDB] text-[#5C4519]",
    INVESTIGATING: "border-[#4B6456]/40 bg-[#EAEFE9] text-[#2E4237]",
    RESOLVED: "border-[#364D3E]/40 bg-[#DFE9E1] text-[#263C33]",
    FALSE_POSITIVE: "border-[#666B63]/35 bg-[#ECEAE2] text-[#474B45]",
  };

  return (
    <span className={`aegis-ind-badge aegis-ind-status ${styleMap[status]}`}>
      {status}
    </span>
  );
}

export function AlertTypeBadge({ alertType }: { alertType: AlertType }) {
  switch (alertType) {
    case "KNOWN_ATTACK":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--known">
          KNOWN_ATTACK
        </span>
      );
    case "NOVEL_ATTACK":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--novel">
          NOVEL_ATTACK
        </span>
      );
    case "ZERO_DAY_CANDIDATE":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--unknown">
          ZERO_DAY_CANDIDATE · UNCONFIRMED
        </span>
      );
  }
}

export function VerdictBadge({ verdict }: { verdict: AnalystVerdict }) {
  switch (verdict) {
    case "UNREVIEWED":
      return (
        <span className="aegis-ind-badge aegis-ind-hazard">
          <span className="aegis-ind-hazard-stripe" aria-hidden="true" />
          <span className="px-2.5 py-[5px]">UNREVIEWED</span>
        </span>
      );
    case "CONFIRMED_KNOWN_ATTACK":
      return (
        <span className="aegis-ind-badge aegis-ind-priority aegis-ind-priority--critical">
          CONFIRMED_KNOWN_ATTACK
        </span>
      );
    case "CONFIRMED_ZERO_DAY":
      return (
        <span className="aegis-ind-badge aegis-ind-priority aegis-ind-priority--high">
          CONFIRMED_ZERO_DAY
        </span>
      );
    case "BENIGN_FALSE_POSITIVE":
      return (
        <span className="aegis-ind-badge aegis-ind-rect aegis-ind-cat--normal">
          BENIGN_FALSE_POSITIVE
        </span>
      );
    case "INCONCLUSIVE":
      return (
        <span className="aegis-ind-badge aegis-ind-status">
          INCONCLUSIVE
        </span>
      );
  }
}

export function ShortHash({
  value,
  emptyLabel = "—",
}: {
  value: string | null | undefined;
  emptyLabel?: string;
}) {
  const [copied, setCopied] = useState(false);

  if (!value) {
    return <span className="font-mono text-xs text-[#89958C]">{emptyLabel}</span>;
  }

  const shortened = value.length > 16 ? `${value.slice(0, 10)}…${value.slice(-6)}` : value;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(value);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      // Clipboard API may be blocked in non-secure contexts; keep full hash accessible via title.
    }
  };

  return (
    <span className="inline-flex items-center gap-1.5 font-mono text-xs text-[#53645A]">
      <span title={value}>{shortened}</span>
      <button
        type="button"
        onClick={handleCopy}
        title={`Copy full value: ${value}`}
        aria-label="Copy SHA-256 hash"
        className="rounded-md p-0.5 text-[#89958C] transition-colors hover:bg-[#EAE8E0] hover:text-[#1E241E]"
      >
        {copied ? (
          <Check className="h-3 w-3 text-[#456451]" />
        ) : (
          <Copy className="h-3 w-3" />
        )}
      </button>
    </span>
  );
}
