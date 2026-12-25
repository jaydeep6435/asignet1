import {
  useEffect,
  useId,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import {
  useFloatingPosition,
  type FloatingPlacement,
} from "@/hooks/useFloatingPosition";

interface TooltipProps {
  content: string;
  children: ReactNode;
  position?: "top" | "bottom" | "right" | "left";
  className?: string;
}

export function Tooltip({
  content,
  children,
  position = "top",
  className = "",
}: TooltipProps) {
  const id = useId();
  const triggerRef = useRef<HTMLSpanElement | null>(null);
  const tipRef = useRef<HTMLSpanElement | null>(null);
  const delayRef = useRef<number | null>(null);
  const [open, setOpen] = useState(false);

  const placement: FloatingPlacement = position;
  const floating = useFloatingPosition({
    open,
    triggerRef,
    floatingRef: tipRef,
    placement,
    offset: 8,
  });

  const show = () => {
    if (delayRef.current !== null) {
      window.clearTimeout(delayRef.current);
    }
    delayRef.current = window.setTimeout(() => {
      setOpen(true);
    }, 120);
  };

  const hide = () => {
    if (delayRef.current !== null) {
      window.clearTimeout(delayRef.current);
      delayRef.current = null;
    }
    setOpen(false);
  };

  useEffect(() => {
    if (!open) {
      return;
    }
    const handleKey = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        hide();
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [open]);

  useEffect(() => {
    return () => {
      if (delayRef.current !== null) {
        window.clearTimeout(delayRef.current);
      }
    };
  }, []);

  return (
    <>
      <span
        ref={triggerRef}
        aria-describedby={open ? id : undefined}
        onMouseEnter={show}
        onMouseLeave={hide}
        onFocus={show}
        onBlur={hide}
        className={`inline-flex ${className}`}
      >
        {children}
      </span>
      {open &&
        typeof document !== "undefined" &&
        createPortal(
          <span
            ref={tipRef}
            id={id}
            role="tooltip"
            style={{
              position: "fixed",
              top: floating.top,
              left: floating.left,
              visibility: floating.ready ? "visible" : "hidden",
            }}
            className="pointer-events-none z-[70] max-w-[min(20rem,calc(100vw-16px))] break-words rounded-lg bg-ink/95 px-2.5 py-1 text-[11px] font-medium text-white shadow-float backdrop-blur-sm aegis-menu-in"
          >
            {content}
          </span>,
          document.body
        )}
    </>
  );
}
