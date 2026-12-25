import { useRef, type KeyboardEvent, type ReactNode } from "react";

export interface TabItem<T extends string = string> {
  value: T;
  label: string;
  count?: number;
  icon?: ReactNode;
  disabled?: boolean;
}

export interface TabsProps<T extends string = string> {
  items: TabItem<T>[];
  value: T;
  onChange: (value: T) => void;
  ariaLabel?: string;
  className?: string;
}

function handleRovingKeyDown<T extends string>(
  evt: KeyboardEvent<HTMLButtonElement>,
  items: TabItem<T>[],
  currentIndex: number,
  onChange: (value: T) => void,
  buttonsRef: React.MutableRefObject<(HTMLButtonElement | null)[]>
) {
  let delta = 0;
  if (evt.key === "ArrowRight") {
    delta = 1;
  } else if (evt.key === "ArrowLeft") {
    delta = -1;
  } else {
    return;
  }
  evt.preventDefault();
  for (let i = 1; i <= items.length; i++) {
    const nextIdx = (currentIndex + delta * i + items.length) % items.length;
    if (!items[nextIdx].disabled) {
      onChange(items[nextIdx].value);
      buttonsRef.current[nextIdx]?.focus();
      break;
    }
  }
}

export function Tabs<T extends string = string>({
  items,
  value,
  onChange,
  ariaLabel = "Sections",
  className = "",
}: TabsProps<T>) {
  const buttonsRef = useRef<(HTMLButtonElement | null)[]>([]);

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`flex items-center gap-1 overflow-x-auto border-b border-line ${className}`}
    >
      {items.map((item, idx) => {
        const isSelected = item.value === value;
        return (
          <button
            key={item.value}
            ref={(el) => {
              buttonsRef.current[idx] = el;
            }}
            type="button"
            role="tab"
            aria-selected={isSelected}
            tabIndex={isSelected ? 0 : -1}
            disabled={item.disabled}
            onClick={() => onChange(item.value)}
            onKeyDown={(evt) =>
              handleRovingKeyDown(evt, items, idx, onChange, buttonsRef)
            }
            className={`relative inline-flex shrink-0 items-center gap-2 whitespace-nowrap px-3.5 py-2.5 text-xs font-medium transition-colors duration-150 ease-aegis disabled:cursor-not-allowed disabled:opacity-45 ${
              isSelected
                ? "font-semibold text-primary-700"
                : "text-ink-2 hover:text-ink"
            }`}
          >
            {item.icon && <span className="shrink-0">{item.icon}</span>}
            <span>{item.label}</span>
            {item.count !== undefined && (
              <span
                className={`rounded-full px-1.5 py-0.5 font-mono text-[10px] font-semibold tabular-nums ${
                  isSelected
                    ? "bg-primary-50 text-primary-700"
                    : "bg-surface-3 text-ink-2"
                }`}
              >
                {item.count}
              </span>
            )}
            <span
              aria-hidden="true"
              className={`absolute inset-x-2 bottom-0 h-[2px] rounded-t-full bg-primary transition-all duration-200 ease-aegis ${
                isSelected ? "scale-x-100 opacity-100" : "scale-x-50 opacity-0"
              }`}
            />
          </button>
        );
      })}
    </div>
  );
}

export function SegmentedControl<T extends string = string>({
  items,
  value,
  onChange,
  ariaLabel = "View selector",
  className = "",
}: TabsProps<T>) {
  const buttonsRef = useRef<(HTMLButtonElement | null)[]>([]);

  return (
    <div
      role="tablist"
      aria-label={ariaLabel}
      className={`inline-flex items-center gap-0.5 rounded-full border border-line bg-surface-3/80 p-0.5 ${className}`}
    >
      {items.map((item, idx) => {
        const isSelected = item.value === value;
        return (
          <button
            key={item.value}
            ref={(el) => {
              buttonsRef.current[idx] = el;
            }}
            type="button"
            role="tab"
            aria-selected={isSelected}
            tabIndex={isSelected ? 0 : -1}
            disabled={item.disabled}
            onClick={() => onChange(item.value)}
            onKeyDown={(evt) =>
              handleRovingKeyDown(evt, items, idx, onChange, buttonsRef)
            }
            className={`inline-flex shrink-0 items-center gap-1.5 whitespace-nowrap rounded-full px-3 py-1 text-xs font-medium transition-all duration-150 ease-aegis disabled:cursor-not-allowed disabled:opacity-45 ${
              isSelected
                ? "bg-surface font-semibold text-ink shadow-xs"
                : "text-ink-2 hover:text-ink"
            }`}
          >
            {item.icon && <span className="shrink-0">{item.icon}</span>}
            <span>{item.label}</span>
            {item.count !== undefined && (
              <span className="font-mono text-[10px] text-ink-3 tabular-nums">
                {item.count}
              </span>
            )}
          </button>
        );
      })}
    </div>
  );
}
