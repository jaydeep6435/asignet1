import { useId, type ReactNode } from "react";
import { Check } from "lucide-react";

export interface CheckboxProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
  disabled?: boolean;
  id?: string;
  className?: string;
}

export function Checkbox({
  checked,
  onChange,
  label,
  description,
  disabled = false,
  id,
  className = "",
}: CheckboxProps) {
  const generatedId = useId();
  const inputId = id ?? `checkbox-${generatedId}`;

  return (
    <label
      htmlFor={inputId}
      className={`group inline-flex items-start gap-2.5 text-xs ${
        disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"
      } ${className}`}
    >
      <input
        id={inputId}
        type="checkbox"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-[5px] border transition-all duration-150 ease-aegis peer-focus-visible:ring-2 peer-focus-visible:ring-primary/30 ${
          checked
            ? "border-primary bg-primary text-white shadow-xs"
            : "border-line-strong bg-surface group-hover:border-primary/60"
        }`}
      >
        {checked && <Check className="h-3 w-3 stroke-[2.5]" />}
      </span>
      <span className="min-w-0">
        <span className="block font-medium text-ink">{label}</span>
        {description && (
          <span className="mt-0.5 block text-[11px] leading-snug text-ink-2">
            {description}
          </span>
        )}
      </span>
    </label>
  );
}

export interface RadioCardProps {
  checked: boolean;
  onChange: () => void;
  name: string;
  value: string;
  title: string;
  description?: string;
  badge?: ReactNode;
  disabled?: boolean;
  className?: string;
}

export function RadioCard({
  checked,
  onChange,
  name,
  value,
  title,
  description,
  badge,
  disabled = false,
  className = "",
}: RadioCardProps) {
  const id = useId();

  return (
    <label
      htmlFor={id}
      className={`aegis-glass-card relative flex items-start gap-3 rounded-2xl p-3.5 text-xs ${
        disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"
      } ${
        checked
          ? "aegis-glass-emerald ring-1 ring-[#263C33]/20"
          : "aegis-glass-pearl hover:border-white"
      } ${className}`}
    >
      <input
        id={id}
        type="radio"
        name={name}
        value={value}
        checked={checked}
        disabled={disabled}
        onChange={onChange}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className={`mt-0.5 flex h-4 w-4 shrink-0 items-center justify-center rounded-full border transition-all duration-150 peer-focus-visible:ring-2 peer-focus-visible:ring-[#557568]/30 ${
          checked ? "border-[#263C33] bg-[#F7F5EF]" : "border-[#557568]/40 bg-[#F7F5EF]/80"
        }`}
      >
        {checked && <span className="h-2 w-2 rounded-full bg-[#263C33]" />}
      </span>
      <span className="min-w-0 flex-1">
        <span className="flex flex-wrap items-center justify-between gap-2">
          <span className="font-semibold text-ink">{title}</span>
          {badge}
        </span>
        {description && (
          <span className="mt-1 block leading-relaxed text-ink-2">
            {description}
          </span>
        )}
      </span>
    </label>
  );
}

export interface SwitchProps {
  checked: boolean;
  onChange: (checked: boolean) => void;
  label: string;
  description?: string;
  disabled?: boolean;
  id?: string;
  className?: string;
}

export function Switch({
  checked,
  onChange,
  label,
  description,
  disabled = false,
  id,
  className = "",
}: SwitchProps) {
  const generatedId = useId();
  const inputId = id ?? `switch-${generatedId}`;

  return (
    <label
      htmlFor={inputId}
      className={`inline-flex items-start gap-2.5 text-xs ${
        disabled ? "cursor-not-allowed opacity-60" : "cursor-pointer"
      } ${className}`}
    >
      <input
        id={inputId}
        type="checkbox"
        role="switch"
        checked={checked}
        disabled={disabled}
        onChange={(e) => onChange(e.target.checked)}
        className="peer sr-only"
      />
      <span
        aria-hidden="true"
        className={`relative mt-0.5 inline-flex h-5 w-9 shrink-0 items-center rounded-full border shadow-inner transition-colors duration-150 ease-aegis peer-focus-visible:ring-2 peer-focus-visible:ring-primary/30 ${
          checked
            ? "border-primary bg-primary"
            : "border-line-strong bg-surface-3"
        }`}
      >
        <span
          className={`inline-block h-3.5 w-3.5 rounded-full bg-surface shadow-xs transition-transform duration-200 ease-[var(--control-spring)] ${
            checked ? "translate-x-[18px]" : "translate-x-0.5"
          }`}
        />
      </span>
      <span className="min-w-0">
        <span className="block font-medium text-ink">{label}</span>
        {description && (
          <span className="mt-0.5 block text-[11px] leading-snug text-ink-2">
            {description}
          </span>
        )}
      </span>
    </label>
  );
}
