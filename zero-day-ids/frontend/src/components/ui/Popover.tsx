import {
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import {
  useFloatingPosition,
  type FloatingPlacement,
} from "@/hooks/useFloatingPosition";

export interface PopoverProps {
  trigger: ReactNode;
  children: ReactNode | ((controls: { close: () => void }) => ReactNode);
  placement?: FloatingPlacement;
  open?: boolean;
  onOpenChange?: (open: boolean) => void;
  className?: string;
  panelClassName?: string;
  ariaLabel?: string;
}

export function Popover({
  trigger,
  children,
  placement = "bottom-start",
  open: controlledOpen,
  onOpenChange,
  className = "",
  panelClassName = "",
  ariaLabel = "Popover panel",
}: PopoverProps) {
  const [uncontrolledOpen, setUncontrolledOpen] = useState(false);
  const isControlled = controlledOpen !== undefined;
  const open = isControlled ? controlledOpen : uncontrolledOpen;

  const setOpen = (next: boolean) => {
    if (!isControlled) {
      setUncontrolledOpen(next);
    }
    onOpenChange?.(next);
  };

  const triggerRef = useRef<HTMLDivElement | null>(null);
  const panelRef = useRef<HTMLDivElement | null>(null);

  const floating = useFloatingPosition({
    open,
    triggerRef,
    floatingRef: panelRef,
    placement,
    offset: 8,
  });

  useEffect(() => {
    if (!open) {
      return;
    }
    const handlePointerDown = (evt: MouseEvent) => {
      const target = evt.target as Node;
      if (
        triggerRef.current?.contains(target) ||
        panelRef.current?.contains(target)
      ) {
        return;
      }
      setOpen(false);
    };
    const handleKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        setOpen(false);
        const focusable = triggerRef.current?.querySelector<HTMLElement>(
          "button, a, [tabindex]:not([tabindex='-1'])"
        );
        focusable?.focus();
      }
    };
    document.addEventListener("mousedown", handlePointerDown);
    window.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      window.removeEventListener("keydown", handleKeyDown);
    };
  });

  return (
    <>
      <div
        ref={triggerRef}
        onClick={() => setOpen(!open)}
        className={`inline-flex ${className}`}
      >
        {trigger}
      </div>
      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <div
            ref={panelRef}
            role="dialog"
            aria-label={ariaLabel}
            style={{
              position: "fixed",
              top: floating.top,
              left: floating.left,
              maxWidth: "min(380px, calc(100vw - 16px))",
              visibility: floating.ready ? "visible" : "hidden",
            }}
            className={`z-[60] rounded-panel border border-line aegis-glass-strong p-4 shadow-float aegis-menu-in ${panelClassName}`}
          >
            {typeof children === "function"
              ? children({ close: () => setOpen(false) })
              : children}
          </div>,
          document.body
        )}
    </>
  );
}
