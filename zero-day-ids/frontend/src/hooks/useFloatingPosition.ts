import { useCallback, useLayoutEffect, useState, type RefObject } from "react";

export type FloatingPlacement =
  | "bottom-start"
  | "bottom-end"
  | "top-start"
  | "top-end"
  | "top"
  | "bottom"
  | "right"
  | "left";

export interface UseFloatingPositionOptions {
  open: boolean;
  triggerRef: RefObject<HTMLElement | null>;
  floatingRef: RefObject<HTMLElement | null>;
  placement?: FloatingPlacement;
  offset?: number;
  matchWidth?: boolean;
  viewportPadding?: number;
}

export interface FloatingPositionResult {
  top: number;
  left: number;
  minWidth?: number;
  maxHeight?: number;
  actualPlacement: FloatingPlacement;
  ready: boolean;
}

export function useFloatingPosition({
  open,
  triggerRef,
  floatingRef,
  placement = "bottom-start",
  offset = 6,
  matchWidth = false,
  viewportPadding = 8,
}: UseFloatingPositionOptions): FloatingPositionResult {
  const [pos, setPos] = useState<FloatingPositionResult>({
    top: 0,
    left: 0,
    actualPlacement: placement,
    ready: false,
  });

  const updatePosition = useCallback(() => {
    const trigger = triggerRef.current;
    const floating = floatingRef.current;
    if (!trigger || !floating) {
      return;
    }

    const tRect = trigger.getBoundingClientRect();
    const fRect = { width: floating.offsetWidth, height: floating.offsetHeight };
    const vw = window.innerWidth;
    const vh = window.innerHeight;
    const maxWidth = vw - viewportPadding * 2;
    const fWidth = matchWidth ? Math.min(maxWidth, Math.max(tRect.width, fRect.width)) : fRect.width;
    const fHeight = fRect.height;

    let actualPlacement: FloatingPlacement = placement;
    let top = 0;
    let left = 0;

    if (placement === "bottom-start" || placement === "bottom-end" || placement === "bottom") {
      const spaceBelow = vh - tRect.bottom - offset - viewportPadding;
      const spaceAbove = tRect.top - offset - viewportPadding;
      if (fHeight > spaceBelow && spaceAbove > spaceBelow) {
        actualPlacement =
          placement === "bottom-end"
            ? "top-end"
            : placement === "bottom"
              ? "top"
              : "top-start";
        top = tRect.top - offset - fHeight;
      } else {
        top = tRect.bottom + offset;
      }

      if (placement === "bottom-end") {
        left = tRect.right - fWidth;
      } else if (placement === "bottom") {
        left = tRect.left + tRect.width / 2 - fWidth / 2;
      } else {
        left = tRect.left;
      }
    } else if (placement === "top-start" || placement === "top-end" || placement === "top") {
      const spaceAbove = tRect.top - offset - viewportPadding;
      const spaceBelow = vh - tRect.bottom - offset - viewportPadding;
      if (fHeight > spaceAbove && spaceBelow > spaceAbove) {
        actualPlacement =
          placement === "top-end"
            ? "bottom-end"
            : placement === "top"
              ? "bottom"
              : "bottom-start";
        top = tRect.bottom + offset;
      } else {
        top = tRect.top - offset - fHeight;
      }

      if (placement === "top-end") {
        left = tRect.right - fWidth;
      } else if (placement === "top") {
        left = tRect.left + tRect.width / 2 - fWidth / 2;
      } else {
        left = tRect.left;
      }
    } else if (placement === "right") {
      const spaceRight = vw - tRect.right - offset - viewportPadding;
      const spaceLeft = tRect.left - offset - viewportPadding;
      if (fWidth > spaceRight && spaceLeft > spaceRight) {
        actualPlacement = "left";
        left = tRect.left - offset - fWidth;
      } else {
        left = tRect.right + offset;
      }
      top = tRect.top + tRect.height / 2 - fHeight / 2;
    } else if (placement === "left") {
      const spaceLeft = tRect.left - offset - viewportPadding;
      const spaceRight = vw - tRect.right - offset - viewportPadding;
      if (fWidth > spaceLeft && spaceRight > spaceLeft) {
        actualPlacement = "right";
        left = tRect.right + offset;
      } else {
        left = tRect.left - offset - fWidth;
      }
      top = tRect.top + tRect.height / 2 - fHeight / 2;
    }

    const maxLeft = Math.max(viewportPadding, vw - fWidth - viewportPadding);
    const maxTop = Math.max(viewportPadding, vh - fHeight - viewportPadding);
    left = Math.min(Math.max(viewportPadding, left), maxLeft);
    top = Math.min(Math.max(viewportPadding, top), maxTop);

    setPos({
      top,
      left,
      minWidth: matchWidth ? Math.min(maxWidth, tRect.width) : undefined,
      maxHeight: matchWidth
        ? Math.max(0, Math.min(vh - 2 * viewportPadding,
            Math.max(vh - tRect.bottom, tRect.top) - offset - viewportPadding))
        : undefined,
      actualPlacement,
      ready: true,
    });
  }, [triggerRef, floatingRef, placement, offset, matchWidth, viewportPadding]);

  useLayoutEffect(() => {
    if (!open) {
      setPos((prev) => (prev.ready ? { ...prev, ready: false } : prev));
      return;
    }

    updatePosition();
    const observer = new ResizeObserver(updatePosition);
    if (floatingRef.current) observer.observe(floatingRef.current);
    if (triggerRef.current) observer.observe(triggerRef.current);
    const rafId = window.requestAnimationFrame(updatePosition);
    window.addEventListener("resize", updatePosition);
    window.addEventListener("scroll", updatePosition, true);

    return () => {
      observer.disconnect();
      window.cancelAnimationFrame(rafId);
      window.removeEventListener("resize", updatePosition);
      window.removeEventListener("scroll", updatePosition, true);
    };
  }, [open, updatePosition]);

  return pos;
}
