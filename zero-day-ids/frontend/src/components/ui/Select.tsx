import {
  useEffect,
  useId,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import { Check, ChevronDown, Search } from "lucide-react";
import { useFloatingPosition } from "@/hooks/useFloatingPosition";

export interface SelectOption<T extends string = string> {
  value: T;
  label: string;
  description?: string;
  disabled?: boolean;
  icon?: ReactNode;
}

export interface SelectProps<T extends string = string> {
  value: T;
  onChange: (value: T) => void;
  options: SelectOption<T>[];
  placeholder?: string;
  searchable?: boolean;
  searchPlaceholder?: string;
  emptyMessage?: string;
  label?: string;
  hint?: string;
  error?: string;
  size?: "sm" | "md";
  disabled?: boolean;
  id?: string;
  name?: string;
  className?: string;
  ariaLabel?: string;
}

export function Select<T extends string = string>({
  value,
  onChange,
  options,
  placeholder = "Select an option...",
  searchable = false,
  searchPlaceholder = "Filter options...",
  emptyMessage = "No matching options",
  label,
  hint,
  error,
  size = "md",
  disabled = false,
  id,
  name,
  className = "",
  ariaLabel,
}: SelectProps<T>) {
  const generatedId = useId();
  const triggerId = id ?? `select-${generatedId}`;
  const listboxId = `${triggerId}-listbox`;
  const triggerRef = useRef<HTMLButtonElement | null>(null);
  const menuRef = useRef<HTMLDivElement | null>(null);
  const searchRef = useRef<HTMLInputElement | null>(null);
  const typeaheadRef = useRef<{ buffer: string; timer: number | null }>({
    buffer: "",
    timer: null,
  });

  const [open, setOpen] = useState(false);
  const [closing, setClosing] = useState(false);
  const [query, setQuery] = useState("");
  const [activeIndex, setActiveIndex] = useState<number>(-1);

  const selectedOption = useMemo(
    () => options.find((opt) => opt.value === value) ?? null,
    [options, value]
  );

  const filteredOptions = useMemo(() => {
    if (!searchable || !query.trim()) {
      return options;
    }
    const q = query.trim().toLowerCase();
    return options.filter(
      (opt) =>
        opt.label.toLowerCase().includes(q) ||
        opt.value.toLowerCase().includes(q) ||
        (opt.description?.toLowerCase().includes(q) ?? false)
    );
  }, [options, searchable, query]);

  const floating = useFloatingPosition({
    open: open || closing,
    triggerRef,
    floatingRef: menuRef,
    placement: "bottom-start",
    offset: 6,
    matchWidth: true,
  });

  const findFirstEnabled = (list: SelectOption<T>[]) =>
    list.findIndex((opt) => !opt.disabled);

  const findNextEnabled = (
    list: SelectOption<T>[],
    start: number,
    delta: 1 | -1
  ) => {
    if (list.length === 0) {
      return -1;
    }
    let idx = start;
    for (let i = 0; i < list.length; i++) {
      idx = (idx + delta + list.length) % list.length;
      if (!list[idx].disabled) {
        return idx;
      }
    }
    return -1;
  };

  const openMenu = () => {
    if (disabled) {
      return;
    }
    setQuery("");
    const currentIdx = options.findIndex((o) => o.value === value && !o.disabled);
    setActiveIndex(currentIdx >= 0 ? currentIdx : findFirstEnabled(options));
    setClosing(false);
    setOpen(true);
  };

  const closeMenu = (restoreFocus = false) => {
    setClosing(true);
    setOpen(false);
    if (restoreFocus) {
      triggerRef.current?.focus({ preventScroll: true });
    }
  };

  const selectOption = (opt: SelectOption<T>) => {
    if (opt.disabled) {
      return;
    }
    onChange(opt.value);
    closeMenu(true);
  };

  useEffect(() => {
    if (!closing) return;
    const timer = window.setTimeout(() => setClosing(false), 140);
    return () => window.clearTimeout(timer);
  }, [closing]);

  useEffect(() => {
    if (open && floating.ready && activeIndex >= 0) {
      document.getElementById(listboxId + "-opt-" + activeIndex)
        ?.scrollIntoView({ block: "nearest" });
    }
  }, [open, floating.ready, activeIndex, listboxId]);

  useEffect(() => {
    if (!open) {
      return;
    }
    const handlePointerDown = (evt: MouseEvent) => {
      const target = evt.target as Node;
      if (
        triggerRef.current?.contains(target) ||
        menuRef.current?.contains(target)
      ) {
        return;
      }
      closeMenu(false);
    };
    document.addEventListener("pointerdown", handlePointerDown);
    return () => document.removeEventListener("pointerdown", handlePointerDown);
  }, [open]);

  useEffect(() => {
    if (open && searchable) {
      window.requestAnimationFrame(() => searchRef.current?.focus());
    }
  }, [open, searchable]);

  useEffect(() => {
    if (!open) {
      return;
    }
    if (
      activeIndex < 0 ||
      activeIndex >= filteredOptions.length ||
      filteredOptions[activeIndex]?.disabled
    ) {
      setActiveIndex(findFirstEnabled(filteredOptions));
    }
  }, [filteredOptions, open, activeIndex]);

  useEffect(() => {
    const state = typeaheadRef.current;
    return () => {
      if (state.timer !== null) {
        window.clearTimeout(state.timer);
      }
    };
  }, []);

  const handleTypeahead = (key: string) => {
    if (key.length !== 1 || /\s/.test(key)) {
      return;
    }
    const state = typeaheadRef.current;
    if (state.timer !== null) {
      window.clearTimeout(state.timer);
    }
    state.buffer += key.toLowerCase();
    state.timer = window.setTimeout(() => {
      state.buffer = "";
      state.timer = null;
    }, 500);

    const matchIdx = filteredOptions.findIndex(
      (opt) => !opt.disabled && opt.label.toLowerCase().startsWith(state.buffer)
    );
    if (matchIdx >= 0) {
      setActiveIndex(matchIdx);
    }
  };

  const handleKeyDown = (evt: KeyboardEvent<HTMLElement>) => {
    if (!open) {
      if (
        evt.key === "ArrowDown" ||
        evt.key === "ArrowUp" ||
        evt.key === "Enter" ||
        evt.key === " "
      ) {
        evt.preventDefault();
        openMenu();
      }
      return;
    }

    switch (evt.key) {
      case "Escape":
        evt.stopPropagation();
        evt.preventDefault();
        closeMenu(true);
        break;
      case "ArrowDown":
        evt.preventDefault();
        setActiveIndex((prev) => findNextEnabled(filteredOptions, prev, 1));
        break;
      case "ArrowUp":
        evt.preventDefault();
        setActiveIndex((prev) => findNextEnabled(filteredOptions, prev, -1));
        break;
      case "Home":
        evt.preventDefault();
        setActiveIndex(findFirstEnabled(filteredOptions));
        break;
      case "End": {
        evt.preventDefault();
        for (let i = filteredOptions.length - 1; i >= 0; i--) {
          if (!filteredOptions[i].disabled) {
            setActiveIndex(i);
            break;
          }
        }
        break;
      }
      case "Enter":
      case " ":
        if (searchable && evt.key === " ") {
          return;
        }
        evt.preventDefault();
        if (activeIndex >= 0 && filteredOptions[activeIndex]) {
          selectOption(filteredOptions[activeIndex]);
        }
        break;
      case "Tab":
        closeMenu(searchable);
        break;
      default:
        if (!searchable) {
          handleTypeahead(evt.key);
        }
    }
  };

  const triggerSizeClass =
    size === "sm" ? "h-8 px-2.5 text-xs" : "h-9 px-3 text-xs";
  const activeOptionId =
    open && activeIndex >= 0 && filteredOptions[activeIndex]
      ? `${listboxId}-opt-${activeIndex}`
      : undefined;

  return (
    <div className={`min-w-0 w-full ${className}`}>
      {label && (
        <label
          htmlFor={triggerId}
          className="mb-1.5 block text-[11px] font-semibold uppercase tracking-[0.06em] text-ink-3"
        >
          {label}
        </label>
      )}
      {name && <input type="hidden" name={name} value={value} />}
      <button
        ref={triggerRef}
        id={triggerId}
        type="button"
        disabled={disabled}
        role="combobox"
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-controls={open ? listboxId : undefined}
        aria-activedescendant={activeOptionId}
        aria-label={ariaLabel}
        onClick={() => (open ? closeMenu(false) : openMenu())}
        onKeyDown={handleKeyDown}
        className={`aegis-btn-base aegis-btn-pearl flex w-full items-center justify-between gap-2 rounded-[14px] text-left font-medium focus:outline-none disabled:cursor-not-allowed disabled:opacity-60 ${triggerSizeClass} ${
          error
            ? "border-[#986D70]/50 focus:ring-2 focus:ring-[#986D70]/25"
            : open
              ? "border-[#263C33]/35 ring-2 ring-[#263C33]/15"
              : ""
        }`}
      >
        <span className="flex min-w-0 items-center gap-2">
          {selectedOption?.icon && (
            <span className="shrink-0 text-[#557568]">{selectedOption.icon}</span>
          )}
          <span
            className={`truncate ${
              selectedOption ? "text-[#263C33]" : "font-normal text-[#6A766E]"
            }`}
          >
            {selectedOption ? selectedOption.label : placeholder}
          </span>
        </span>
        <ChevronDown
          className={`h-3.5 w-3.5 shrink-0 text-[#557568] transition-transform duration-200 ${
            open ? "rotate-180 text-[#263C33]" : ""
          }`}
        />
      </button>

      {error ? (
        <p className="mt-1 text-[11px] font-medium text-critical-600">{error}</p>
      ) : (
        hint && <p className="mt-1 text-[11px] text-ink-2">{hint}</p>
      )}

      {(open || closing) &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={menuRef}
            aria-hidden={closing}
            data-closing={closing}
            data-side={floating.actualPlacement}
            style={{
              position: "fixed",
              top: floating.top,
              left: floating.left,
              minWidth: floating.minWidth,
              maxHeight: floating.maxHeight,
              maxWidth: "min(420px, calc(100vw - 16px))",
              visibility: floating.ready ? "visible" : "hidden",
            }}
            className="glass-options z-[100] overflow-hidden rounded-2xl border border-white/85 bg-[#F7F5EF]/90 shadow-float backdrop-blur-xl aegis-menu-in"
          >
            {searchable && (
              <div className="border-b border-[#263C33]/10 p-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 h-3.5 w-3.5 -translate-y-1/2 text-[#557568]" />
                  <input
                    ref={searchRef}
                    id={`${triggerId}-search`}
                    name={`${triggerId}-search`}
                    type="text"
                    value={query}
                    onChange={(e) => setQuery(e.target.value)}
                    onKeyDown={handleKeyDown}
                    placeholder={searchPlaceholder}
                    aria-label={searchPlaceholder}
                    className="aegis-glass-input h-8 w-full rounded-xl pl-8 pr-2.5 text-xs text-[#263C33] placeholder:text-[#6A766E] focus:border-[#263C33]/40 focus:outline-none"
                  />
                </div>
              </div>
            )}

            <ul
              id={listboxId}
              role="listbox"
              aria-label={label ?? ariaLabel ?? "Options"}
              tabIndex={-1}
              onKeyDown={handleKeyDown}
              className="max-h-64 divide-y divide-[#263C33]/[0.06] overflow-y-auto p-1.5"
            >
              {filteredOptions.length === 0 ? (
                <li className="px-3 py-4 text-center text-xs text-[#6A766E]">
                  {emptyMessage}
                </li>
              ) : (
                filteredOptions.map((opt, idx) => {
                  const isSelected = opt.value === value;
                  const isActive = idx === activeIndex;
                  return (
                    <li
                      key={opt.value}
                      id={`${listboxId}-opt-${idx}`}
                      role="option"
                      aria-selected={isSelected}
                      aria-disabled={opt.disabled || undefined}
                      onMouseEnter={() => {
                        if (!opt.disabled) {
                          setActiveIndex(idx);
                        }
                      }}
                      onClick={() => selectOption(opt)}
                      className={`flex cursor-pointer items-start justify-between gap-2.5 rounded-xl px-2.5 py-2 text-xs transition-colors duration-150 ${
                        opt.disabled
                          ? "cursor-not-allowed opacity-45"
                          : isSelected
                            ? "bg-[#DCE3DA]/75 text-[#263C33]"
                            : isActive
                              ? "bg-[#EAE6DC]/80 text-[#263C33]"
                              : "text-[#263C33] hover:bg-[#EAE6DC]/65"
                      }`}
                    >
                      <div className="flex min-w-0 items-start gap-2">
                        {opt.icon && (
                          <span className="mt-0.5 shrink-0 text-[#557568]">
                            {opt.icon}
                          </span>
                        )}
                        <div className="min-w-0">
                          <span
                            className={`block break-words ${
                              isSelected
                                ? "font-semibold text-[#263C33]"
                                : "font-medium text-[#263C33]"
                            }`}
                          >
                            {opt.label}
                          </span>
                          {opt.description && (
                            <span className="mt-0.5 block text-[11px] leading-snug text-[#4B5951]">
                              {opt.description}
                            </span>
                          )}
                        </div>
                      </div>
                      {isSelected && (
                        <Check className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#263C33]" />
                      )}
                    </li>
                  );
                })
              )}
            </ul>
          </div>,
          document.body
        )}
    </div>
  );
}
