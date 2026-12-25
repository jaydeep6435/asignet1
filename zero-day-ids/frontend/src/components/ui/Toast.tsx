import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { createPortal } from "react-dom";
import {
  AlertTriangle,
  CheckCircle2,
  Info,
  X,
} from "lucide-react";

export type ToastVariant = "success" | "error" | "warning" | "info";

export interface ToastInput {
  title: string;
  description?: string;
  variant?: ToastVariant;
  durationMs?: number;
}

interface ToastItem extends ToastInput {
  id: string;
  variant: ToastVariant;
}

interface ToastContextValue {
  toast: (input: ToastInput) => string;
  dismiss: (id: string) => void;
}

const ToastContext = createContext<ToastContextValue | null>(null);

const VARIANT_STYLES: Record<ToastVariant, { border: string; icon: typeof Info; iconColor: string }> = {
  success: {
    border: "border-success-200",
    icon: CheckCircle2,
    iconColor: "text-success",
  },
  error: {
    border: "border-critical-200",
    icon: AlertTriangle,
    iconColor: "text-critical",
  },
  warning: {
    border: "border-warning-200",
    icon: AlertTriangle,
    iconColor: "text-warning",
  },
  info: {
    border: "border-primary-200",
    icon: Info,
    iconColor: "text-primary",
  },
};

export function ToastProvider({ children }: { children: ReactNode }) {
  const [items, setItems] = useState<ToastItem[]>([]);
  const timersRef = useRef<Map<string, number>>(new Map());
  const counterRef = useRef(0);

  const dismiss = useCallback((id: string) => {
    const timer = timersRef.current.get(id);
    if (timer !== undefined) {
      window.clearTimeout(timer);
      timersRef.current.delete(id);
    }
    setItems((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const toast = useCallback(
    ({ title, description, variant = "info", durationMs = 4500 }: ToastInput) => {
      counterRef.current += 1;
      const id = `toast-${counterRef.current}`;
      setItems((prev) => [...prev, { id, title, description, variant }]);
      if (durationMs > 0) {
        const timer = window.setTimeout(() => dismiss(id), durationMs);
        timersRef.current.set(id, timer);
      }
      return id;
    },
    [dismiss]
  );

  useEffect(() => {
    const timers = timersRef.current;
    return () => {
      timers.forEach((timer) => window.clearTimeout(timer));
      timers.clear();
    };
  }, []);

  return (
    <ToastContext.Provider value={{ toast, dismiss }}>
      {children}
      {typeof document !== "undefined" &&
        items.length > 0 &&
        createPortal(
          <div
            aria-live="polite"
            aria-label="Notifications"
            className="pointer-events-none fixed right-4 top-20 z-[90] flex w-[min(360px,calc(100vw-32px))] flex-col gap-2"
          >
            {items.map((item) => {
              const style = VARIANT_STYLES[item.variant];
              const Icon = style.icon;
              return (
                <div
                  key={item.id}
                  role={item.variant === "error" ? "alert" : "status"}
                  className={`pointer-events-auto flex items-start gap-2.5 rounded-panel border aegis-glass-strong p-3.5 shadow-float aegis-menu-in ${style.border}`}
                >
                  <Icon className={`mt-0.5 h-4 w-4 shrink-0 ${style.iconColor}`} />
                  <div className="min-w-0 flex-1">
                    <p className="text-xs font-semibold text-ink">{item.title}</p>
                    {item.description && (
                      <p className="mt-0.5 text-[11px] leading-relaxed text-ink-2">
                        {item.description}
                      </p>
                    )}
                  </div>
                  <button
                    type="button"
                    aria-label="Dismiss notification"
                    onClick={() => dismiss(item.id)}
                    className="rounded-md p-0.5 text-ink-3 transition-colors hover:bg-surface-3 hover:text-ink"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              );
            })}
          </div>,
          document.body
        )}
    </ToastContext.Provider>
  );
}

export function useToast(): ToastContextValue {
  const ctx = useContext(ToastContext);
  if (!ctx) {
    throw new Error("useToast must be used within a ToastProvider");
  }
  return ctx;
}
