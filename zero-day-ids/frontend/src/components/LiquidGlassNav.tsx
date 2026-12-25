import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from "react";
import { NavLink, useLocation } from "react-router-dom";

export interface LiquidNavItem {
  to: string;
  label: string;
}

interface LiquidGlassNavProps {
  items: LiquidNavItem[];
}

function buildLiquidBubblePath(
  left: number,
  right: number,
  height: number,
  velocity: number,
  stretchRatio: number
): { body: string; topSheen: string; bottomSheen: string } {
  const w = Math.max(28, right - left);
  const r = height / 2;
  const dir = velocity >= 0 ? 1 : -1;

  const stretchFactor = Math.max(0, stretchRatio - 1);
  const velFactor = Math.abs(velocity) / 500;
  const mag = Math.min(1, stretchFactor * 1.15 + velFactor * 0.55);

  if (mag < 0.015) {
    const cap = Math.min(r, w / 2);
    const body = [
      `M ${left + cap} 0`,
      `L ${right - cap} 0`,
      `A ${cap} ${r} 0 0 1 ${right - cap} ${height}`,
      `L ${left + cap} ${height}`,
      `A ${cap} ${r} 0 0 1 ${left + cap} 0`,
      "Z",
    ].join(" ");
    const topSheen = `M ${left + cap + 4} 2 L ${right - cap - 4} 2`;
    const bottomSheen = `M ${left + cap + 6} ${height - 2} L ${right - cap - 6} ${height - 2}`;
    return { body, topSheen, bottomSheen };
  }

  const lift = mag * 2.2;
  const leadBow = dir * mag * 10;
  const trailTaper = dir * mag * 3.5;
  const neckPinch = Math.min(height * 0.22, mag * 6.0);

  const leftTip = left + (dir < 0 ? leadBow : trailTaper);
  const rightTip = right + (dir > 0 ? leadBow : -trailTaper);

  const lSpan = Math.min(r * 1.15, w * 0.34);
  const rSpan = Math.min(r * 1.15, w * 0.34);

  const neckX = dir > 0 ? left + w * 0.36 : left + w * 0.64;
  const topLeftY = dir < 0 ? -lift : neckPinch * 0.3 - lift * 0.4;
  const botLeftY = dir < 0 ? height + lift : height - neckPinch * 0.3 + lift * 0.4;
  const topRightY = dir > 0 ? -lift : neckPinch * 0.3 - lift * 0.4;
  const botRightY = dir > 0 ? height + lift : height - neckPinch * 0.3 + lift * 0.4;

  const topNeckY = neckPinch - lift * 0.3;
  const botNeckY = height - neckPinch + lift * 0.3;
  const midY = height / 2;

  const body = [
    `M ${left + lSpan} ${topLeftY}`,
    `Q ${neckX} ${topNeckY}, ${right - rSpan} ${topRightY}`,
    `C ${right - rSpan * 0.22} ${topRightY}, ${rightTip} ${midY - r * 0.58}, ${rightTip} ${midY}`,
    `C ${rightTip} ${midY + r * 0.58}, ${right - rSpan * 0.22} ${botRightY}, ${right - rSpan} ${botRightY}`,
    `Q ${neckX} ${botNeckY}, ${left + lSpan} ${botLeftY}`,
    `C ${left + lSpan * 0.22} ${botLeftY}, ${leftTip} ${midY + r * 0.58}, ${leftTip} ${midY}`,
    `C ${leftTip} ${midY - r * 0.58}, ${left + lSpan * 0.22} ${topLeftY}, ${left + lSpan} ${topLeftY}`,
    "Z",
  ].join(" ");

  const topSheen = `M ${left + lSpan + 3} ${topLeftY + 2.2} Q ${neckX} ${
    topNeckY + 2.2
  }, ${right - rSpan - 3} ${topRightY + 2.2}`;
  const bottomSheen = `M ${left + lSpan + 5} ${botLeftY - 2.2} Q ${neckX} ${
    botNeckY - 2.2
  }, ${right - rSpan - 5} ${botRightY - 2.2}`;

  return { body, topSheen, bottomSheen };
}

export function LiquidGlassNav({ items }: LiquidGlassNavProps) {
  const location = useLocation();
  const uid = useId().replace(/:/g, "");
  const navRef = useRef<HTMLElement | null>(null);
  const itemRefs = useRef<Array<HTMLAnchorElement | null>>([]);
  const bubbleWrapRef = useRef<HTMLDivElement | null>(null);
  const magnifiedLayerRef = useRef<HTMLDivElement | null>(null);

  const clipPathRef = useRef<SVGPathElement | null>(null);
  const fillPathRef = useRef<SVGPathElement | null>(null);
  const rimPathRef = useRef<SVGPathElement | null>(null);
  const topSheenRef = useRef<SVGPathElement | null>(null);
  const botSheenRef = useRef<SVGPathElement | null>(null);
  const dispRef = useRef<SVGFEDisplacementMapElement | null>(null);

  const [navBox, setNavBox] = useState({ width: 0, height: 0 });

  const springRef = useRef({
    initialized: false,
    left: 0,
    right: 0,
    vLeft: 0,
    vRight: 0,
    targetLeft: 0,
    targetRight: 0,
    baseWidth: 80,
    rafId: 0,
  });

  const activeIndex = items.findIndex((item) =>
    item.to === "/"
      ? location.pathname === "/"
      : location.pathname.startsWith(item.to)
  );

  const paintBubble = useCallback(
    (left: number, right: number, vLeft: number, vRight: number, baseW: number) => {
      const h = navRef.current?.clientHeight ? navRef.current.clientHeight - 8 : 32;
      const w = Math.max(1, right - left);
      const avgV = (vLeft + vRight) / 2;
      const stretchRatio = baseW > 0 ? w / baseW : 1;

      const { body, topSheen, bottomSheen } = buildLiquidBubblePath(
        left,
        right,
        h,
        avgV,
        stretchRatio
      );

      clipPathRef.current?.setAttribute("d", body);
      fillPathRef.current?.setAttribute("d", body);
      rimPathRef.current?.setAttribute("d", body);
      topSheenRef.current?.setAttribute("d", topSheen);
      botSheenRef.current?.setAttribute("d", bottomSheen);

      if (bubbleWrapRef.current) {
        bubbleWrapRef.current.style.opacity = w > 2 ? "1" : "0";
      }

      const motionAmt = Math.min(
        1,
        Math.abs(avgV) / 500 + Math.max(0, stretchRatio - 1) * 0.9
      );
      if (magnifiedLayerRef.current) {
        const cx = (left + right) / 2;
        const magScale = 1.06 + motionAmt * 0.03;
        magnifiedLayerRef.current.style.transformOrigin = `${cx}px 50%`;
        magnifiedLayerRef.current.style.transform = `scale(${magScale.toFixed(4)})`;
      }
      if (dispRef.current) {
        dispRef.current.setAttribute("scale", (1.2 + motionAmt * 5.2).toFixed(2));
      }
    },
    []
  );

  const syncTarget = useCallback(
    (immediate = false) => {
      const navEl = navRef.current;
      if (navEl) {
        setNavBox({ width: navEl.clientWidth, height: navEl.clientHeight });
      }

      const st = springRef.current;
      if (activeIndex < 0) {
        if (bubbleWrapRef.current) {
          bubbleWrapRef.current.style.opacity = "0";
        }
        return;
      }

      const el = itemRefs.current[activeIndex];
      if (!el) {
        return;
      }

      const nextLeft = el.offsetLeft;
      const nextRight = el.offsetLeft + el.offsetWidth;
      st.targetLeft = nextLeft;
      st.targetRight = nextRight;
      st.baseWidth = el.offsetWidth;

      const reducedMotion =
        typeof window !== "undefined" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;

      if (!st.initialized || immediate || reducedMotion) {
        st.initialized = true;
        st.left = nextLeft;
        st.right = nextRight;
        st.vLeft = 0;
        st.vRight = 0;
        paintBubble(st.left, st.right, 0, 0, st.baseWidth);
        return;
      }

      if (st.rafId) {
        return;
      }

      let lastTs = performance.now();
      const step = (now: number) => {
        const dt = Math.min(0.028, Math.max(0.004, (now - lastTs) / 1000));
        lastTs = now;

        const movingRight = st.targetLeft + st.targetRight >= st.left + st.right;
        const kLeft = movingRight ? 105 : 300;
        const dLeft = movingRight ? 15 : 21;
        const kRight = movingRight ? 300 : 105;
        const dRight = movingRight ? 21 : 15;

        const aLeft = (st.targetLeft - st.left) * kLeft - st.vLeft * dLeft;
        const aRight = (st.targetRight - st.right) * kRight - st.vRight * dRight;

        st.vLeft += aLeft * dt;
        st.vRight += aRight * dt;
        st.left += st.vLeft * dt;
        st.right += st.vRight * dt;

        if (st.right - st.left < 24) {
          const mid = (st.left + st.right) / 2;
          st.left = mid - 12;
          st.right = mid + 12;
        }

        const settled =
          Math.abs(st.targetLeft - st.left) < 0.2 &&
          Math.abs(st.targetRight - st.right) < 0.2 &&
          Math.abs(st.vLeft) < 1.5 &&
          Math.abs(st.vRight) < 1.5;

        if (settled) {
          st.left = st.targetLeft;
          st.right = st.targetRight;
          st.vLeft = 0;
          st.vRight = 0;
          st.rafId = 0;
          paintBubble(st.left, st.right, 0, 0, st.baseWidth);
          return;
        }

        paintBubble(st.left, st.right, st.vLeft, st.vRight, st.baseWidth);
        st.rafId = window.requestAnimationFrame(step);
      };

      st.rafId = window.requestAnimationFrame(step);
    },
    [activeIndex, paintBubble]
  );

  useLayoutEffect(() => {
    syncTarget(false);
  }, [syncTarget, location.pathname]);

  useEffect(() => {
    const navEl = navRef.current;
    if (!navEl || typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(() => {
      syncTarget(true);
    });
    observer.observe(navEl);
    return () => observer.disconnect();
  }, [syncTarget]);

  useEffect(() => {
    const st = springRef.current;
    return () => {
      if (st.rafId) {
        window.cancelAnimationFrame(st.rafId);
        st.rafId = 0;
      }
    };
  }, []);

  return (
    <nav
      ref={navRef}
      aria-label="Main navigation"
      className="aegis-nav-glass relative hidden items-center gap-1 rounded-full p-1 lg:flex"
    >
      <svg
        width="0"
        height="0"
        aria-hidden="true"
        className="pointer-events-none absolute"
      >
        <defs>
          <clipPath id={`${uid}-clip`} clipPathUnits="userSpaceOnUse">
            <path ref={clipPathRef} />
          </clipPath>
        </defs>
      </svg>

      {items.map((item, idx) => (
        <NavLink
          key={item.to}
          ref={(el) => {
            itemRefs.current[idx] = el;
          }}
          to={item.to}
          end={item.to === "/"}
          className={({ isActive }) =>
            `relative z-10 rounded-full px-3.5 py-1.5 text-xs font-medium transition-colors duration-150 active:scale-[0.97] ${
              isActive
                ? "text-transparent"
                : "text-[#53645A] hover:bg-white/40 hover:text-[#1E241E]"
            }`
          }
        >
          {item.label}
        </NavLink>
      ))}

      <div
        aria-hidden="true"
        style={{ clipPath: `url(#${uid}-clip)` }}
        className="pointer-events-none absolute inset-1 z-20 flex items-center gap-1"
      >
        <div
          ref={magnifiedLayerRef}
          className="flex items-center gap-1 will-change-transform"
        >
          {items.map((item) => (
            <span
              key={item.to}
              className="whitespace-nowrap rounded-full px-3.5 py-1.5 text-xs font-semibold text-[#1E241E]"
            >
              {item.label}
            </span>
          ))}
        </div>
      </div>

      <div
        ref={bubbleWrapRef}
        aria-hidden="true"
        className="pointer-events-none absolute inset-x-0 bottom-1 top-1 z-30 opacity-0 transition-opacity duration-150"
      >
        <svg
          width={Math.max(1, navBox.width)}
          height={Math.max(1, navBox.height - 8)}
          className="overflow-visible"
        >
          <defs>
            <linearGradient id={`${uid}-glass-body`} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="rgba(255, 255, 255, 0.56)" />
              <stop offset="35%" stopColor="rgba(233, 232, 227, 0.20)" />
              <stop offset="75%" stopColor="rgba(169, 178, 168, 0.22)" />
              <stop offset="100%" stopColor="rgba(83, 100, 90, 0.24)" />
            </linearGradient>
            <linearGradient id={`${uid}-glass-rim`} x1="0%" y1="0%" x2="0%" y2="100%">
              <stop offset="0%" stopColor="rgba(255, 255, 255, 0.94)" />
              <stop offset="50%" stopColor="rgba(217, 213, 203, 0.45)" />
              <stop offset="100%" stopColor="rgba(255, 255, 255, 0.72)" />
            </linearGradient>
            <filter id={`${uid}-lens`} x="-15%" y="-30%" width="130%" height="160%">
              <feTurbulence
                type="fractalNoise"
                baseFrequency="0.02 0.06"
                numOctaves="1"
                seed="7"
                result="noise"
              />
              <feDisplacementMap
                ref={dispRef}
                in="SourceGraphic"
                in2="noise"
                scale="1.2"
                xChannelSelector="R"
                yChannelSelector="G"
              />
              <feDropShadow
                dx="0"
                dy="4"
                stdDeviation="5"
                floodColor="#303B32"
                floodOpacity="0.16"
              />
            </filter>
          </defs>

          <path
            ref={fillPathRef}
            fill={`url(#${uid}-glass-body)`}
            filter={`url(#${uid}-lens)`}
          />
          <path
            ref={rimPathRef}
            fill="none"
            stroke={`url(#${uid}-glass-rim)`}
            strokeWidth="1.35"
          />
          <path
            ref={topSheenRef}
            fill="none"
            stroke="rgba(255, 255, 255, 0.85)"
            strokeWidth="1.5"
            strokeLinecap="round"
          />
          <path
            ref={botSheenRef}
            fill="none"
            stroke="rgba(255, 255, 255, 0.42)"
            strokeWidth="1"
            strokeLinecap="round"
          />
        </svg>
      </div>
    </nav>
  );
}
