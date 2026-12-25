import { useEffect, useState, type ReactNode } from "react";
import {
  Activity,
  Bell,
  Cpu,
  LayoutDashboard,
  Menu,
  RefreshCw,
  Settings,
  Shield,
  ShieldAlert,
  X,
} from "lucide-react";
import { Link, NavLink, useLocation, useNavigate } from "react-router-dom";
import {
  LiquidGlassNav,
  type LiquidGlassNavItem,
} from "@/components/glass/LiquidGlassNav";
import { Tooltip } from "@/components/ui/Tooltip";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";

interface DashboardLayoutProps {
  backendStatus: BackendStatusResult;
  children: ReactNode;
}

interface NavItem {
  id: string;
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { id: "dashboard", to: "/", label: "Dashboard", icon: LayoutDashboard },
  { id: "traffic", to: "/traffic", label: "Traffic Analysis", icon: Activity },
  {
    id: "detections",
    to: "/detections",
    label: "Detection Results",
    icon: ShieldAlert,
  },
  { id: "alerts", to: "/alerts", label: "Alerts", icon: Bell },
  { id: "model", to: "/model", label: "Model Information", icon: Cpu },
  { id: "settings", to: "/settings", label: "Settings", icon: Settings },
];

const GLASS_NAV_ITEMS: LiquidGlassNavItem[] = NAV_ITEMS.map((item) => ({
  id: item.id,
  label: item.label,
  icon: item.icon,
  href: item.to,
}));

export function DashboardLayout({
  backendStatus,
  children,
}: DashboardLayoutProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const location = useLocation();
  const navigate = useNavigate();

  const activeNavId =
    NAV_ITEMS.find((item) =>
      item.to === "/"
        ? location.pathname === "/"
        : location.pathname === item.to ||
          location.pathname.startsWith(`${item.to}/`)
    )?.id ?? "dashboard";

  useEffect(() => {
    if (!mobileMenuOpen) {
      return;
    }
    const handleKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        setMobileMenuOpen(false);
      }
    };
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [mobileMenuOpen]);

  const isSyncing = backendStatus.connectionState === "loading";

  return (
    <div className="flex min-h-screen flex-col bg-[#EAE6DC] text-[#263C33]">
      <header className="aegis-header-glass sticky top-0 z-30 border-b border-[#D9D5CB]/80">
        <div className="mx-auto flex h-16 max-w-[1440px] items-center justify-between gap-4 px-4 sm:px-6 lg:px-8">
          <Link
            to="/"
            className="flex shrink-0 items-center gap-2.5 rounded-full pr-2 transition-opacity duration-150 hover:opacity-85"
          >
            <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-[#303B32] text-white shadow-[0_2px_8px_rgba(48,59,50,0.22)]">
              <Shield className="h-4 w-4" />
            </div>
            <div className="leading-tight">
              <span className="block text-sm font-bold tracking-tight text-[#1E241E]">
                AEGISNET{" "}
                <span className="font-mono text-[10px] font-medium uppercase tracking-widest text-[#53645A]">
                  2.0 SOC
                </span>
              </span>
            </div>
          </Link>

          <div className="hidden lg:absolute lg:left-1/2 lg:top-1/2 lg:flex lg:-translate-x-1/2 lg:-translate-y-1/2 lg:items-center lg:justify-center">
            <LiquidGlassNav
              items={GLASS_NAV_ITEMS}
              shortcut={null}
              value={activeNavId}
              onChange={(_id, item, event) => {
                event.preventDefault();
                if (item.href) {
                  navigate(item.href);
                }
              }}
              height={52}
              itemWidth={112}
              tint="transparent"
              accent="#253F2D"
              color="#303B32"
              aria-label="Primary navigation"
            />
          </div>

          <div className="flex shrink-0 items-center gap-2">

            <Tooltip content="Sync backend & model status" position="bottom">
              <button
                type="button"
                onClick={() => void backendStatus.refresh()}
                disabled={isSyncing}
                aria-label="Sync backend status"
                className="glass-action inline-flex h-8 w-8 items-center justify-center rounded-full border border-white/80 bg-white/65 text-[#53645A] shadow-xs backdrop-blur-md transition-all duration-150 hover:-translate-y-[0.5px] hover:border-[#C8CBC5] hover:bg-white/90 hover:text-[#1E241E] active:translate-y-0 active:scale-95 disabled:opacity-50"
              >
                <RefreshCw
                  className={`h-3.5 w-3.5 ${isSyncing ? "animate-spin" : ""}`}
                />
              </button>
            </Tooltip>

            <button
              type="button"
              onClick={() => setMobileMenuOpen(true)}
              aria-label="Open navigation menu"
              className="inline-flex h-9 w-9 items-center justify-center rounded-full border border-white/80 bg-white/65 text-[#303B32] shadow-xs backdrop-blur-md transition-all duration-150 hover:bg-white/90 active:scale-95 lg:hidden"
            >
              <Menu className="h-4 w-4" />
            </button>
          </div>
        </div>
      </header>

      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-40 bg-[#1E241E]/20 backdrop-blur-xs lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
          aria-hidden="true"
        />
      )}

      <aside
        aria-label="Mobile navigation"
        className={`aegis-drawer-glass fixed inset-y-2 right-2 z-50 flex w-72 flex-col rounded-2xl border border-white/75 transition-transform duration-200 lg:hidden ${
          mobileMenuOpen
            ? "translate-x-0 visible"
            : "translate-x-[110%] invisible"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-[#D9D5CB]/80 px-5">
          <span className="text-sm font-bold tracking-tight text-[#1E241E]">
            AEGISNET Navigation
          </span>
          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            aria-label="Close navigation menu"
            className="glass-action inline-flex h-8 w-8 items-center justify-center rounded-full border border-white/80 bg-white/70 text-[#53645A] transition-colors hover:bg-white hover:text-[#1E241E]"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        <nav className="flex-1 space-y-1.5 overflow-y-auto p-4">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                onClick={() => setMobileMenuOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-full px-4 py-2.5 text-xs font-medium transition-all duration-150 ${
                    isActive
                      ? "bg-[#303B32] text-white shadow-[0_2px_8px_rgba(48,59,50,0.2)]"
                      : "text-[#53645A] hover:bg-white/65 hover:text-[#1E241E]"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        {backendStatus.modelStatus?.experiment_id && (
          <div className="rounded-b-2xl border-t border-[#D9D5CB]/80 bg-white/55 p-4">
            <p className="truncate font-mono text-[11px] text-[#53645A]">
              Bundle: {backendStatus.modelStatus.experiment_id}
            </p>
          </div>
        )}
      </aside>

      <main className="flex-1 px-4 py-6 sm:px-6 lg:px-8">
        <div className="mx-auto max-w-[1440px]">{children}</div>
      </main>
    </div>
  );
}
