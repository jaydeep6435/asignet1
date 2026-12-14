import { useState, type ReactNode } from "react";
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
import { NavLink, useLocation } from "react-router-dom";
import { StatusBadge } from "@/components/StatusBadge";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";

interface DashboardLayoutProps {
  backendStatus: BackendStatusResult;
  children: ReactNode;
}

interface NavItem {
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
}

const NAV_ITEMS: NavItem[] = [
  { to: "/", label: "Dashboard", icon: LayoutDashboard },
  { to: "/traffic", label: "Traffic Analysis", icon: Activity },
  { to: "/detections", label: "Detection Results", icon: ShieldAlert },
  { to: "/alerts", label: "Alerts", icon: Bell },
  { to: "/model", label: "Model Information", icon: Cpu },
  { to: "/settings", label: "Settings", icon: Settings },
];

export function DashboardLayout({
  backendStatus,
  children,
}: DashboardLayoutProps) {
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const location = useLocation();

  const currentNav =
    NAV_ITEMS.find((item) => item.to === location.pathname) ?? NAV_ITEMS[0];

  const renderConnectionPill = () => {
    if (backendStatus.connectionState === "loading") {
      return <StatusBadge variant="info" label="API: Connecting" dot />;
    }
    if (backendStatus.connectionState === "connected") {
      return (
        <StatusBadge
          variant={
            backendStatus.health?.status === "healthy" ? "success" : "warning"
          }
          label={
            backendStatus.health?.status === "healthy"
              ? "API: Online"
              : "API: Degraded"
          }
          dot
        />
      );
    }
    return <StatusBadge variant="error" label="API: Offline" dot />;
  };

  return (
    <div className="flex min-h-screen bg-soc-bg text-slate-100">
      {/* Mobile backdrop */}
      {sidebarOpen && (
        <div
          className="fixed inset-0 z-30 bg-black/70 backdrop-blur-sm lg:hidden"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 flex w-64 flex-col border-r border-soc-border bg-soc-surface transition-transform duration-200 lg:static lg:translate-x-0 ${
          sidebarOpen ? "translate-x-0" : "-translate-x-full"
        }`}
      >
        <div className="flex h-16 items-center justify-between border-b border-soc-border px-5">
          <div className="flex items-center gap-2.5">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-sky-500/30 bg-sky-500/10 text-sky-400">
              <Shield className="h-5 w-5" />
            </div>
            <div>
              <span className="block text-sm font-bold tracking-tight text-slate-100">
                Zero-Day IDS
              </span>
              <span className="block font-mono text-[10px] uppercase tracking-wider text-slate-400">
                SOC Console
              </span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setSidebarOpen(false)}
            className="rounded-lg p-1.5 text-slate-400 hover:bg-soc-panel hover:text-slate-100 lg:hidden"
            aria-label="Close navigation menu"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        <nav className="flex-1 space-y-1 px-3 py-4" aria-label="Main navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            return (
              <NavLink
                key={item.to}
                to={item.to}
                end={item.to === "/"}
                onClick={() => setSidebarOpen(false)}
                className={({ isActive }) =>
                  `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
                    isActive
                      ? "border border-sky-500/30 bg-sky-500/10 text-sky-300"
                      : "border border-transparent text-slate-400 hover:bg-soc-panel hover:text-slate-100"
                  }`
                }
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span>{item.label}</span>
              </NavLink>
            );
          })}
        </nav>

        <div className="border-t border-soc-border p-4">
          <div className="rounded-lg border border-soc-border bg-soc-panel/70 p-3">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-medium uppercase tracking-wider text-slate-400">
                Build Phase
              </span>
              <StatusBadge variant="warning" label="M1" />
            </div>
            <p className="mt-1.5 text-xs text-slate-300">
              Milestone 1: Project Foundation
            </p>
            <p className="mt-1 text-[11px] text-slate-500">
              ML inference engine disabled.
            </p>
          </div>
        </div>
      </aside>

      {/* Main Content Shell */}
      <div className="flex min-w-0 flex-1 flex-col">
        {/* Top Bar */}
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between gap-4 border-b border-soc-border bg-soc-surface/85 px-4 backdrop-blur-md sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              className="rounded-lg border border-soc-border bg-soc-panel p-2 text-slate-300 hover:text-white lg:hidden"
              aria-label="Open navigation menu"
            >
              <Menu className="h-4 w-4" />
            </button>
            <div>
              <h1 className="text-base font-semibold text-slate-100 sm:text-lg">
                {currentNav.label}
              </h1>
              <p className="hidden text-xs text-slate-400 sm:block">
                Self-Supervised Zero-Day Intrusion Detection System
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5">
            <div className="hidden sm:block">
              <StatusBadge variant="neutral" label="ML: Not Implemented" />
            </div>
            {renderConnectionPill()}
            <button
              type="button"
              onClick={() => void backendStatus.refresh()}
              disabled={backendStatus.connectionState === "loading"}
              className="inline-flex items-center gap-1.5 rounded-lg border border-soc-border bg-soc-panel px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:border-sky-500/40 hover:text-sky-300 disabled:cursor-not-allowed disabled:opacity-50"
              title="Refresh backend status"
            >
              <RefreshCw
                className={`h-3.5 w-3.5 ${
                  backendStatus.connectionState === "loading" ? "animate-spin" : ""
                }`}
              />
              <span className="hidden md:inline">Sync</span>
            </button>
          </div>
        </header>

        {/* Page View */}
        <main className="flex-1 p-4 sm:p-6">
          <div className="mx-auto max-w-7xl space-y-6">{children}</div>
        </main>
      </div>
    </div>
  );
}
