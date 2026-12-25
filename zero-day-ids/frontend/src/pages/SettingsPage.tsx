import { useCallback, useState } from "react";
import { AlertTriangle, CheckCircle2, ShieldAlert } from "lucide-react";
import { BackendConnectionCard } from "@/components/BackendConnectionCard";
import {
  Button,
  Dialog,
  ErrorState,
  PasswordField,
  TextField,
  useToast,
} from "@/components/ui";
import type { BackendStatusResult } from "@/hooks/useBackendStatus";
import { extractStructuredApiError, type StructuredApiError } from "@/services/apiClient";
import { systemService } from "@/services/systemService";
import type { SystemResetResponse } from "@/types/system";
import { emitDatasetDeleted } from "@/utils/datasetSync";

const REQUIRED_PHRASE = "RESET AEGISNET";

export function SettingsPage({ backendStatus }: { backendStatus: BackendStatusResult }) {
  const { toast } = useToast();
  const [dialogOpen, setDialogOpen] = useState(false);
  const [confirmationPhrase, setConfirmationPhrase] = useState("");
  const [operatorId, setOperatorId] = useState("");
  const [operatorToken, setOperatorToken] = useState("");
  const [idempotencyKey, setIdempotencyKey] = useState("");
  const [resetting, setResetting] = useState(false);
  const [resetError, setResetError] = useState<StructuredApiError | null>(null);
  const [resetResult, setResetResult] = useState<SystemResetResponse | null>(null);

  const openResetDialog = () => {
    setConfirmationPhrase("");
    setResetError(null);
    setIdempotencyKey(
      typeof crypto !== "undefined" && typeof crypto.randomUUID === "function"
        ? crypto.randomUUID()
        : `reset-${Date.now()}`
    );
    setDialogOpen(true);
  };

  const handleConfirmReset = async () => {
    if (resetting || confirmationPhrase !== REQUIRED_PHRASE) {
      return;
    }
    setResetting(true);
    setResetError(null);
    try {
      const res = await systemService.resetSystem(
        {
          confirmation_phrase: confirmationPhrase,
          idempotency_key: idempotencyKey || undefined,
        },
        { operatorId, operatorToken }
      );
      setResetResult(res);
      setDialogOpen(false);
      setConfirmationPhrase("");
      setOperatorToken("");
      emitDatasetDeleted(0);
      await backendStatus.refresh();
      toast({
        title:
          res.status === "partial_cleanup_pending"
            ? "Reset completed with pending file cleanup"
            : "AEGISNET reset completed",
        description: res.message,
        variant: res.status === "partial_cleanup_pending" ? "warning" : "success",
      });
    } catch (err) {
      const apiErr = extractStructuredApiError(err);
      setResetError(apiErr);
      toast({
        title: "System reset failed",
        description: apiErr.message,
        variant: "error",
      });
    } finally {
      setResetting(false);
    }
  };

  const handleCloseDialog = useCallback(() => {
    if (!resetting) {
      setDialogOpen(false);
    }
  }, [resetting]);

  const phraseMatches = confirmationPhrase === REQUIRED_PHRASE;

  return (
    <div className="mx-auto max-w-4xl space-y-6">
      <header>
        <h1>Settings</h1>
        <p className="caption mt-2">Connection and runtime configuration · Read only</p>
      </header>
      <div className="paper space-y-6">
        <BackendConnectionCard status={backendStatus} />
      </div>

      <section className="aegis-glass-shell rounded-[22px] p-6">
        <div className="aegis-glass-burgundy rounded-2xl p-5">
          <div className="flex flex-wrap items-start justify-between gap-4">
            <div className="min-w-0 flex-1 space-y-1.5">
              <div className="flex items-center gap-2">
                <ShieldAlert className="h-4 w-4 shrink-0 text-[#7E5659]" />
                <h2 className="text-sm font-semibold text-[#263C33]">
                  Danger Zone
                </h2>
              </div>
              <p className="text-xs leading-relaxed text-[#4B5951]">
                Permanently clear all uploaded datasets, preprocessing artifacts,
                graphs, detection runs, alerts, audit logs, and SHAP caches while
                preserving the active M4.6.2 model, checkpoints, and schema. An
                immutable pre-reset database backup and minimal reset security
                record are retained.
              </p>
            </div>
            <Button
              variant="danger"
              size="md"
              onClick={openResetDialog}
              className="shrink-0"
            >
              Reset AEGISNET
            </Button>
          </div>

          {resetResult && (
            <div
              className={`mt-4 flex items-start gap-2.5 rounded-xl border p-3.5 text-xs ${
                resetResult.cleanup_pending
                  ? "border-[#B49A69]/45 bg-[#F7F3EA]/90 text-[#6B5733]"
                  : "border-[#557568]/35 bg-[#EEF3EF]/90 text-[#263C33]"
              }`}
            >
              {resetResult.cleanup_pending ? (
                <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#B49A69]" />
              ) : (
                <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#557568]" />
              )}
              <div className="min-w-0 space-y-1">
                <p className="font-semibold">{resetResult.message}</p>
                <p className="font-mono text-[11px]">
                  Backup: {resetResult.backup_filename} · Audit #{resetResult.audit_record_id} ·{" "}
                  Files purged: {resetResult.deleted_files_count}
                  {resetResult.recovery_manifest_filename
                    ? ` · Recovery manifest: ${resetResult.recovery_manifest_filename}`
                    : ""}
                </p>
              </div>
            </div>
          )}
        </div>
      </section>

      <Dialog
        open={dialogOpen}
        onClose={handleCloseDialog}
        title="Reset AEGISNET"
        description="This operation is irreversible on the active workspace."
        size="md"
        footer={
          <>
            <Button
              variant="secondary"
              size="sm"
              disabled={resetting}
              onClick={() => setDialogOpen(false)}
            >
              Cancel
            </Button>
            <Button
              variant="danger"
              size="sm"
              disabled={!phraseMatches || resetting}
              loading={resetting}
              onClick={() => void handleConfirmReset()}
            >
              {resetting ? "Resetting AEGISNET…" : "Reset AEGISNET"}
            </Button>
          </>
        }
      >
        <div className="space-y-4 text-xs text-[#4B5951]">
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div className="aegis-glass-inset rounded-xl p-3">
              <p className="font-semibold text-[#634144]">Permanently Deleted</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-4">
                <li>Registered datasets &amp; raw uploads</li>
                <li>Preprocessing &amp; graph artifacts</li>
                <li>Detection runs &amp; predictions</li>
                <li>Alerts, triage &amp; deletion audits</li>
                <li>SHAP caches &amp; derived metrics</li>
              </ul>
            </div>
            <div className="aegis-glass-inset rounded-xl p-3">
              <p className="font-semibold text-[#263C33]">Preserved</p>
              <ul className="mt-1.5 list-disc space-y-1 pl-4">
                <li>Active M4.6.2 model &amp; checkpoints</li>
                <li>Database schema &amp; triggers</li>
                <li>Application &amp; environment config</li>
                <li>Immutable pre-reset DB backup</li>
                <li>Minimal reset security audit record</li>
              </ul>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <TextField
              id="reset-operator-id"
              label="Operator ID (Optional)"
              fieldSize="sm"
              value={operatorId}
              onChange={(e) => setOperatorId(e.target.value)}
              placeholder="e.g. soc_admin"
              disabled={resetting}
            />
            <PasswordField
              id="reset-operator-token"
              label="Operator Token (If Auth Enabled)"
              fieldSize="sm"
              autoComplete="off"
              value={operatorToken}
              onChange={(e) => setOperatorToken(e.target.value)}
              placeholder="Required when auth is enforced"
              disabled={resetting}
            />
          </div>

          <TextField
            id="reset-confirmation-phrase"
            label={`Type ${REQUIRED_PHRASE} to confirm`}
            value={confirmationPhrase}
            onChange={(e) => setConfirmationPhrase(e.target.value)}
            placeholder={REQUIRED_PHRASE}
            disabled={resetting}
            className="font-mono"
          />

          {resetError && (
            <ErrorState
              title="Reset failed"
              errorCode={resetError.errorCode}
              statusCode={resetError.statusCode}
              message={resetError.message}
            />
          )}
        </div>
      </Dialog>
    </div>
  );
}
