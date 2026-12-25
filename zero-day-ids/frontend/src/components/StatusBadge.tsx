import type { ReactNode } from "react";

export type BadgeVariant =
  | "success"
  | "warning"
  | "error"
  | "info"
  | "violet"
  | "cyan"
  | "neutral";

interface StatusBadgeProps {
  variant: BadgeVariant;
  label: string;
  dot?: boolean;
  icon?: ReactNode;
}

const VARIANT_CLASSES: Record<BadgeVariant, string> = {
  success: "border-[#557568]/30 bg-[#557568]/12 text-[#263C33] backdrop-blur-md",
  warning: "border-[#B49A69]/35 bg-[#B49A69]/15 text-[#6B5733] backdrop-blur-md",
  error: "border-[#986D70]/35 bg-[#986D70]/14 text-[#634144] backdrop-blur-md",
  info: "border-[#263C33]/25 bg-[#DCE3DA]/55 text-[#263C33] backdrop-blur-md",
  violet: "border-[#6D766F]/30 bg-[#EFECE3]/80 text-[#333A35] backdrop-blur-md",
  cyan: "border-[#557568]/30 bg-[#DCE3DA]/45 text-[#263C33] backdrop-blur-md",
  neutral: "border-white/75 bg-[#F7F5EF]/70 text-[#4B5951] backdrop-blur-md",
};

const DOT_CLASSES: Record<BadgeVariant, string> = {
  success: "bg-success",
  warning: "bg-warning",
  error: "bg-critical",
  info: "bg-primary",
  violet: "bg-violet",
  cyan: "bg-cyan",
  neutral: "bg-ink-3",
};

export function StatusBadge({
  variant,
  label,
  dot = false,
  icon,
}: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-0.5 text-[11px] font-medium ${VARIANT_CLASSES[variant]}`}
    >
      {dot && (
        <span
          className={`h-1.5 w-1.5 rounded-full ${DOT_CLASSES[variant]}`}
          aria-hidden="true"
        />
      )}
      {icon}
      <span>{label}</span>
    </span>
  );
}
