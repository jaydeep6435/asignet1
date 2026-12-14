import { BrowserRouter, Navigate, Route, Routes } from "react-router-dom";
import { useBackendStatus } from "@/hooks/useBackendStatus";
import { DashboardLayout } from "@/layouts/DashboardLayout";
import { AlertsPage } from "@/pages/AlertsPage";
import { DashboardPage } from "@/pages/DashboardPage";
import { DetectionResultsPage } from "@/pages/DetectionResultsPage";
import { ModelInformationPage } from "@/pages/ModelInformationPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { TrafficAnalysisPage } from "@/pages/TrafficAnalysisPage";

export function App() {
  const backendStatus = useBackendStatus();

  return (
    <BrowserRouter>
      <DashboardLayout backendStatus={backendStatus}>
        <Routes>
          <Route
            path="/"
            element={<DashboardPage backendStatus={backendStatus} />}
          />
          <Route path="/traffic" element={<TrafficAnalysisPage />} />
          <Route path="/detections" element={<DetectionResultsPage />} />
          <Route path="/alerts" element={<AlertsPage />} />
          <Route
            path="/model"
            element={<ModelInformationPage backendStatus={backendStatus} />}
          />
          <Route
            path="/settings"
            element={<SettingsPage backendStatus={backendStatus} />}
          />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </DashboardLayout>
    </BrowserRouter>
  );
}

export default App;
