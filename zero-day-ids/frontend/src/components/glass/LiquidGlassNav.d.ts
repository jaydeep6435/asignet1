import type { ComponentType, CSSProperties, MouseEvent, ReactElement } from "react";

export interface LiquidGlassNavItem {
  id: string;
  label: string;
  icon: ComponentType<{ className?: string }> | ReactElement;
  href?: string;
  target?: string;
  rel?: string;
}

export interface LiquidGlassNavMotion {
  speed?: number;
  travel?: number;
  damping?: number;
  follow?: number;
  lift?: number;
  release?: number;
  hold?: number;
  stretch?: number;
  swell?: number;
  shortcutScale?: number;
}

export interface LiquidGlassNavProps {
  items?: LiquidGlassNavItem[];
  shortcut?: Omit<LiquidGlassNavItem, "id"> | null;
  value?: string;
  defaultValue?: string;
  onChange?: (
    id: string,
    item: LiquidGlassNavItem,
    event: MouseEvent<HTMLAnchorElement | HTMLButtonElement>
  ) => void;
  onShortcut?: (
    item: Omit<LiquidGlassNavItem, "id">,
    event: MouseEvent<HTMLAnchorElement | HTMLButtonElement>
  ) => void;
  height?: number;
  itemWidth?: number;
  gap?: number;
  accent?: string;
  color?: string;
  tint?: string;
  blur?: number;
  refraction?: number;
  motion?: LiquidGlassNavMotion;
  className?: string;
  style?: CSSProperties;
  "aria-label"?: string;
}

export function LiquidGlassNav(props: LiquidGlassNavProps): ReactElement | null;
export default LiquidGlassNav;
