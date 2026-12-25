import { lazy, Suspense } from "react";
import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { ToastProvider } from "@/components/ui/Toast";
import { useBackendStatus } from "@/hooks/useBackendStatus";
import { DashboardLayout } from "@/layouts/DashboardLayout";
import { AlertsPage } from "@/pages/AlertsPage";
import { DashboardPage } from "@/pages/DashboardPage";
import { DetectionResultsPage } from "@/pages/DetectionResultsPage";
import { ModelInformationPage } from "@/pages/ModelInformationPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { TrafficAnalysisPage } from "@/pages/TrafficAnalysisPage";

const DesignSystemPreview = import.meta.env.DEV
  ? lazy(() =>
      import("@/pages/DesignSystemPreview").then((m) => ({
        default: m.DesignSystemPreview,
      }))
    )
  : null;

export function App() {
  const backendStatus = useBackendStatus();

  return (
    <ToastProvider>
      <BrowserRouter>
        <DashboardLayout backendStatus={backendStatus}>
          <Routes>
            <Route
              path="/"
              element={<DashboardPage backendStatus={backendStatus} />}
            />
            <Route path="/traffic" element={<TrafficAnalysisPage />} />
            <Route
              path="/detections"
              element={
                <DetectionResultsPage
                  onModelStatusChange={backendStatus.refreshModelStatus}
                />
              }
            />
            <Route path="/alerts" element={<AlertsPage />} />
            <Route
              path="/model"
              element={<ModelInformationPage backendStatus={backendStatus} />}
            />
            <Route
              path="/settings"
              element={<SettingsPage backendStatus={backendStatus} />}
            />
            {DesignSystemPreview && (
              <Route
                path="/__design-system"
                element={
                  <Suspense fallback={null}>
                    <DesignSystemPreview />
                  </Suspense>
                }
              />
            )}
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </DashboardLayout>
      </BrowserRouter>
    </ToastProvider>
  );
}

export default App;
