import {
  forwardRef,
  useId,
  useState,
  type InputHTMLAttributes,
  type ReactNode,
  type TextareaHTMLAttributes,
} from "react";
import { Eye, EyeOff, Minus, Plus } from "lucide-react";

const FIELD_LABEL_CLASS =
  "mb-1.5 block text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3";

function inputBorderClass(hasError: boolean): string {
  return hasError
    ? "border-critical-200 focus:border-critical focus:ring-2 focus:ring-critical/20"
    : "border-line hover:border-line-strong focus:border-primary focus:ring-2 focus:ring-primary/15";
}

export interface TextFieldProps
  extends Omit<InputHTMLAttributes<HTMLInputElement>, "size"> {
  label?: string;
  hint?: string;
  error?: string;
  leftIcon?: ReactNode;
  rightIcon?: ReactNode;
  fieldSize?: "sm" | "md";
  containerClassName?: string;
}

export const TextField = forwardRef<HTMLInputElement, TextFieldProps>(
  (
    {
      label,
      hint,
      error,
      leftIcon,
      rightIcon,
      fieldSize = "md",
      containerClassName = "",
      className = "",
      id,
      ...rest
    },
    ref
  ) => {
    const generatedId = useId();
    const inputId = id ?? `field-${generatedId}`;
    const sizeClass = fieldSize === "sm" ? "h-8 text-xs" : "h-9 text-xs";

    return (
      <div className={`w-full ${containerClassName}`}>
        {label && (
          <label htmlFor={inputId} className={FIELD_LABEL_CLASS}>
            {label}
          </label>
        )}
        <div className="relative">
          {leftIcon && (
            <span className="pointer-events-none absolute left-3 top-1/2 -translate-y-1/2 text-ink-3">
              {leftIcon}
            </span>
          )}
          <input
            ref={ref}
            id={inputId}
            aria-invalid={Boolean(error) || undefined}
            className={`aegis-glass-input w-full rounded-control px-3 text-ink transition-all duration-150 ease-aegis placeholder:text-ink-3 focus:outline-none disabled:cursor-not-allowed disabled:bg-surface-2/70 disabled:text-ink-3 ${sizeClass} ${
              leftIcon ? "pl-9" : ""
            } ${rightIcon ? "pr-9" : ""} ${inputBorderClass(Boolean(error))} ${className}`}
            {...rest}
          />
          {rightIcon && (
            <span className="absolute right-3 top-1/2 -translate-y-1/2 text-ink-3">
              {rightIcon}
            </span>
          )}
        </div>
        {error ? (
          <p className="mt-1 text-[11px] font-medium text-critical-600">{error}</p>
        ) : (
          hint && <p className="mt-1 text-[11px] text-ink-2">{hint}</p>
        )}
      </div>
    );
  }
);
TextField.displayName = "TextField";

export interface PasswordFieldProps extends Omit<TextFieldProps, "type" | "rightIcon"> {
  revealLabel?: string;
  hideLabel?: string;
}

export const PasswordField = forwardRef<HTMLInputElement, PasswordFieldProps>(
  (
    {
      revealLabel = "Show password",
      hideLabel = "Hide password",
      ...props
    },
    ref
  ) => {
    const [visible, setVisible] = useState(false);

    return (
      <TextField
        ref={ref}
        type={visible ? "text" : "password"}
        rightIcon={
          <button
            type="button"
            tabIndex={0}
            aria-label={visible ? hideLabel : revealLabel}
            onClick={() => setVisible((v) => !v)}
            className="flex h-6 w-6 items-center justify-center rounded-md text-ink-3 transition-colors hover:bg-surface-3 hover:text-ink"
          >
            {visible ? (
              <EyeOff className="h-3.5 w-3.5" />
            ) : (
              <Eye className="h-3.5 w-3.5" />
            )}
          </button>
        }
        {...props}
      />
    );
  }
);
PasswordField.displayName = "PasswordField";

export interface NumberFieldProps {
  value: string;
  onChange: (value: string) => void;
  min?: number;
  max?: number;
  step?: number;
  label?: string;
  hint?: string;
  error?: string;
  placeholder?: string;
  disabled?: boolean;
  id?: string;
  name?: string;
  className?: string;
  fieldSize?: "sm" | "md";
}

export function NumberField({
  value,
  onChange,
  min,
  max,
  step = 1,
  label,
  hint,
  error,
  placeholder,
  disabled = false,
  id,
  name,
  className = "",
  fieldSize = "md",
}: NumberFieldProps) {
  const generatedId = useId();
  const inputId = id ?? `number-${generatedId}`;
  const heightClass = fieldSize === "sm" ? "h-8" : "h-9";

  const clamp = (n: number): number => {
    let next = n;
    if (min !== undefined && next < min) {
      next = min;
    }
    if (max !== undefined && next > max) {
      next = max;
    }
    return next;
  };

  const adjust = (delta: number) => {
    const current = Number(value);
    const base = Number.isFinite(current) ? current : (min ?? 0);
    onChange(String(clamp(base + delta)));
  };

  return (
    <div className={`w-full ${className}`}>
      {label && (
        <label htmlFor={inputId} className={FIELD_LABEL_CLASS}>
          {label}
        </label>
      )}
      <div
        className={`flex items-stretch overflow-hidden rounded-control border bg-surface shadow-xs transition-all duration-150 ease-aegis ${heightClass} ${
          error
            ? "border-critical-200 focus-within:border-critical focus-within:ring-2 focus-within:ring-critical/20"
            : "border-line hover:border-line-strong focus-within:border-primary focus-within:ring-2 focus-within:ring-primary/15"
        } ${disabled ? "bg-surface-2 opacity-70" : ""}`}
      >
        <button
          type="button"
          disabled={disabled}
          aria-label={`Decrease ${label ?? "value"}`}
          onClick={() => adjust(-step)}
          className="flex w-8 shrink-0 items-center justify-center border-r border-line text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink disabled:cursor-not-allowed"
        >
          <Minus className="h-3.5 w-3.5" />
        </button>
        <input
          id={inputId}
          name={name}
          type="text"
          inputMode="numeric"
          value={value}
          placeholder={placeholder}
          disabled={disabled}
          aria-invalid={Boolean(error) || undefined}
          onChange={(e) => onChange(e.target.value)}
          className="min-w-0 flex-1 bg-transparent px-2.5 text-center font-mono text-xs text-ink placeholder:text-ink-3 focus:outline-none disabled:cursor-not-allowed"
        />
        <button
          type="button"
          disabled={disabled}
          aria-label={`Increase ${label ?? "value"}`}
          onClick={() => adjust(step)}
          className="flex w-8 shrink-0 items-center justify-center border-l border-line text-ink-2 transition-colors hover:bg-surface-2 hover:text-ink disabled:cursor-not-allowed"
        >
          <Plus className="h-3.5 w-3.5" />
        </button>
      </div>
      {error ? (
        <p className="mt-1 text-[11px] font-medium text-critical-600">{error}</p>
      ) : (
        hint && <p className="mt-1 text-[11px] text-ink-2">{hint}</p>
      )}
    </div>
  );
}

export interface TextareaProps
  extends TextareaHTMLAttributes<HTMLTextAreaElement> {
  label?: string;
  hint?: string;
  error?: string;
  showCount?: boolean;
  containerClassName?: string;
}

export const Textarea = forwardRef<HTMLTextAreaElement, TextareaProps>(
  (
    {
      label,
      hint,
      error,
      showCount = false,
      maxLength,
      value,
      containerClassName = "",
      className = "",
      id,
      rows = 3,
      ...rest
    },
    ref
  ) => {
    const generatedId = useId();
    const textareaId = id ?? `textarea-${generatedId}`;
    const length = typeof value === "string" ? value.length : 0;

    return (
      <div className={`w-full ${containerClassName}`}>
        {(label || (showCount && maxLength !== undefined)) && (
          <div className="mb-1.5 flex items-center justify-between gap-2">
            {label && (
              <label htmlFor={textareaId} className={FIELD_LABEL_CLASS.replace("mb-1.5 ", "")}>
                {label}
              </label>
            )}
            {showCount && maxLength !== undefined && (
              <span className="font-mono text-[10px] text-ink-3 tabular-nums">
                {length}/{maxLength}
              </span>
            )}
          </div>
        )}
        <textarea
          ref={ref}
          id={textareaId}
          rows={rows}
          value={value}
          maxLength={maxLength}
          aria-invalid={Boolean(error) || undefined}
          className={`aegis-glass-input w-full resize-y rounded-control px-3 py-2 text-xs leading-relaxed text-ink transition-all duration-150 ease-aegis placeholder:text-ink-3 focus:outline-none disabled:cursor-not-allowed disabled:bg-surface-2/70 disabled:text-ink-3 ${inputBorderClass(
            Boolean(error)
          )} ${className}`}
          {...rest}
        />
        {error ? (
          <p className="mt-1 text-[11px] font-medium text-critical-600">{error}</p>
        ) : (
          hint && <p className="mt-1 text-[11px] text-ink-2">{hint}</p>
        )}
      </div>
    );
  }
);
Textarea.displayName = "Textarea";
