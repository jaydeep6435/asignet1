import type { ReactNode } from "react";

interface CardProps {
  title?: string;
  subtitle?: string;
  eyebrow?: string;
  action?: ReactNode;
  children: ReactNode;
  className?: string;
  glass?: boolean;
  tone?: "default" | "subtle";
  padding?: "none" | "sm" | "md";
}

const PADDING_CLASSES: Record<"none" | "sm" | "md", string> = {
  none: "",
  sm: "p-4",
  md: "p-5",
};

export function Card({
  title,
  subtitle,
  eyebrow,
  action,
  children,
  className = "",
  glass = false,
  tone = "default",
  padding = "md",
}: CardProps) {
  const surfaceClass = glass
    ? "aegis-glass-shell"
    : tone === "subtle"
      ? "aegis-glass-inset"
      : "aegis-glass-shell";

  return (
    <section
      className={`min-w-0 rounded-[22px] transition-shadow duration-200 ${surfaceClass} ${className}`}
    >
      {(eyebrow || title || subtitle || action) && (
        <header className="flex flex-wrap items-center justify-between gap-3 px-5 pt-5 pb-2">
          <div className="min-w-0">
            {eyebrow && (
              <span className="mb-1 block text-[10px] font-semibold uppercase tracking-[0.08em] text-ink-3">
                {eyebrow}
              </span>
            )}
            {title && (
              <h2 className="text-base font-semibold tracking-tight text-ink">
                {title}
              </h2>
            )}
            {subtitle && (
              <p className="mt-0.5 text-xs text-ink-2">{subtitle}</p>
            )}
          </div>
          {action && <div className="flex max-w-full flex-wrap">{action}</div>}
        </header>
      )}
      <div className={PADDING_CLASSES[padding]}>{children}</div>
    </section>
  );
}
