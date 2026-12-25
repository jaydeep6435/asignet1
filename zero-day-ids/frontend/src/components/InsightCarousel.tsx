import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowRight, Sparkles } from "lucide-react";
import { Link } from "react-router-dom";

export interface InsightCardItem {
  id: string;
  badge: string;
  statusTag: string;
  metric: string;
  metricNote: string;
  title: string;
  description: string;
  ctaLabel: string;
  ctaTo: string;
}

interface InsightCarouselProps {
  cards: InsightCardItem[];
  intervalMs?: number;
}

function CardFaceContent({ card }: { card: InsightCardItem }) {
  return (
    <div className="flex h-full flex-col justify-between">
      <div>
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1.5 rounded-full border border-white/20 bg-white/10 px-3 py-1 text-[11px] font-medium text-white backdrop-blur-md">
            <Sparkles className="h-3 w-3 text-[#D9D5CB]" />
            {card.badge}
          </span>
          <span className="rounded-full border border-white/15 bg-black/15 px-2.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-[#DDE3DD]">
            {card.statusTag}
          </span>
        </div>

        <div className="mt-6">
          <div className="flex items-baseline justify-between gap-2">
            <p className="text-3xl font-semibold tabular-nums tracking-tight text-white sm:text-4xl">
              {card.metric}
            </p>
            <span className="font-mono text-xs text-[#C8CBC5]">
              {card.metricNote}
            </span>
          </div>
          <h3 className="mt-2 text-sm font-semibold leading-snug text-white">
            {card.title}
          </h3>
          <p className="mt-1.5  text-xs leading-relaxed text-[#DDE3DD]">
            {card.description}
          </p>
        </div>
      </div>

      <div className="mt-5">
        <Link
          to={card.ctaTo}
          className="inline-flex w-full items-center justify-between rounded-full border border-white/25 bg-white/15 px-4 py-2 text-xs font-medium text-white backdrop-blur-md transition-colors hover:bg-white/25"
        >
          <span>{card.ctaLabel}</span>
          <ArrowRight className="h-3.5 w-3.5" />
        </Link>
      </div>
    </div>
  );
}

export function InsightCarousel({
  cards,
  intervalMs = 4500,
}: InsightCarouselProps) {
  const count = cards.length;
  const [activeIndex, setActiveIndex] = useState(0);
  const [isPaused, setIsPaused] = useState(false);
  const [reducedMotion, setReducedMotion] = useState(false);
  const [cycleKey, setCycleKey] = useState(0);

  const touchStartXRef = useRef<number | null>(null);

  useEffect(() => {
    const media = window.matchMedia("(prefers-reduced-motion: reduce)");
    const update = () => setReducedMotion(media.matches);
    update();
    media.addEventListener("change", update);
    return () => media.removeEventListener("change", update);
  }, []);

  const goToIndex = useCallback((target: number) => {
    setActiveIndex(target);
    setCycleKey(key => key + 1);
  }, []);

  useEffect(() => {
    if (count <= 1 || isPaused || reducedMotion) return;
    const timer = window.setTimeout(() => goToIndex((activeIndex + 1) % count), intervalMs);
    return () => window.clearTimeout(timer);
  }, [activeIndex, count, cycleKey, goToIndex, intervalMs, isPaused, reducedMotion]);

  const frontCard = cards[activeIndex] ?? cards[0];
  if (!frontCard) return null;

  return (
    <section
      aria-label="Operational insights carousel"
      onMouseEnter={() => setIsPaused(true)}
      onMouseLeave={() => setIsPaused(false)}
      onFocusCapture={() => setIsPaused(true)}
      onBlurCapture={(e) => {
        if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
          setIsPaused(false);
        }
      }}
      onTouchStart={(e) => {
        touchStartXRef.current = e.touches[0]?.clientX ?? null;
        setIsPaused(true);
      }}
      onTouchEnd={(e) => {
        const startX = touchStartXRef.current;
        const endX = e.changedTouches[0]?.clientX ?? null;
        touchStartXRef.current = null;
        if (startX !== null && endX !== null) {
          const delta = endX - startX;
          if (Math.abs(delta) > 36) {
            goToIndex(
              delta < 0
                ? (activeIndex + 1) % count
                : (activeIndex - 1 + count) % count
            );
          }
        }
        setIsPaused(false);
      }}
      className="relative flex flex-col justify-between overflow-hidden rounded-2xl border border-[#455448] bg-[#35483C] p-6 text-white shadow-none lg:col-span-4"
    >
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -right-12 -top-12 h-44 w-44 rounded-full bg-[#A9B2A8]/20 blur-2xl"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute -bottom-16 -left-10 h-44 w-44 rounded-full bg-[#D9D5CB]/10 blur-2xl"
      />

      <div key={frontCard.id} className="insight-face relative z-10 flex-1">
        <CardFaceContent card={frontCard} />
      </div>

      <div
        className="relative z-10 mt-4 grid grid-cols-4 gap-2 pt-0.5"
        role="tablist"
        aria-label="Insight slides"
      >
        {cards.map((card, idx) => {
          const isActive = idx === activeIndex;
          return (
            <button
              key={card.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              aria-label={`Show ${card.badge}`}
              onClick={() => goToIndex(idx)}
              className="group relative h-2.5 cursor-pointer py-1 focus-visible:outline-white"
            >
              <span className="relative block h-1 w-full overflow-hidden rounded-full bg-white/25 transition-colors group-hover:bg-white/40">
                {isActive && (
                  <span
                    key={`${activeIndex}-${cycleKey}`}
                    className="block h-full w-full origin-left rounded-full bg-white/90"
                    style={
                      reducedMotion
                        ? undefined
                        : {
                            animation: `aegis-insight-progress ${intervalMs}ms linear forwards`,
                            animationPlayState: isPaused ? "paused" : "running",
                          }
                    }
                  />
                )}
              </span>
            </button>
          );
        })}
      </div>
    </section>
  );
}
