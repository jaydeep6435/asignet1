import type { ReactNode } from "react";

type BadgeVariant = "success" | "warning" | "error" | "info" | "neutral";

interface StatusBadgeProps {
  variant: BadgeVariant;
  label: string;
  dot?: boolean;
  icon?: ReactNode;
}

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  success:
    "border-emerald-500/30 bg-emerald-500/10 text-emerald-300",
  warning:
    "border-amber-500/30 bg-amber-500/10 text-amber-300",
  error:
    "border-rose-500/30 bg-rose-500/10 text-rose-300",
  info:
    "border-sky-500/30 bg-sky-500/10 text-sky-300",
  neutral:
    "border-slate-700 bg-slate-800/70 text-slate-300",
};

const DOT_CLASSES: Record<BadgeVariant, string> = {
  success: "bg-emerald-400",
  warning: "bg-amber-400",
  error: "bg-rose-400",
  info: "bg-sky-400 animate-pulse",
  neutral: "bg-slate-400",
};

export function StatusBadge({
  variant,
  label,
  dot = false,
  icon,
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${VARIANT_CLASSES[variant]}`}
    >
      {dot && (
        <span className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[variant]}`} />
      )}
      {icon}
      <span>{label}</span>
    </span>
  );
}
