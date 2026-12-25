import { useEffect, useMemo, useState } from "react";
import { Link } from "react-router-dom";
import {
  AlertTriangle,
  CheckCircle2,
  ChevronDown,
  ExternalLink,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import {
  AlertStatusBadge,
  CategoryBadge,
  PriorityHeuristicBadge,
  ShortHash,
  VerdictBadge,
} from "@/components/SocBadges";
import {
  EmptyState,
  ErrorState,
  Select,
  Skeleton,
  Textarea,
  TextField,
  type SelectOption,
} from "@/components/ui";
import type { StructuredApiError } from "@/services/apiClient";
import {
  ALERT_ALLOWED_TRANSITIONS,
  ALLOWED_VERDICTS_FOR_STATUS,
  CONFIRMED_ATTACK_VERDICTS,
  type AlertDetailResponse,
  type AlertStatus,
  type AlertTriageUpdateRequest,
  type AnalystVerdict,
} from "@/types/alert";
import { formatDateTime, formatEpochSeconds } from "@/utils/formatters";

interface AlertDetailTriagePanelProps {
  alert: AlertDetailResponse | null;
  loading: boolean;
  error: StructuredApiError | null;
  operatorId: string;
  operatorTokenPresent: boolean;
  updating: boolean;
  updateError: StructuredApiError | null;
  updateSuccessMessage: string | null;
  onRetryLoad: () => void;
  onReloadLatest: () => void;
  onClearUpdateFeedback: () => void;
  onSubmitTriage: (payload: AlertTriageUpdateRequest) => Promise<void>;
}

interface TriageDraft {
  status: AlertStatus;
  analyst_verdict: AnalystVerdict;
  confirmed_attack_label: string;
  assigned_to: string;
  analyst_notes: string;
}

function createDraftFromAlert(alert: AlertDetailResponse): TriageDraft {
  return {
    status: alert.status,
    analyst_verdict: alert.analyst_verdict,
    confirmed_attack_label: alert.confirmed_attack_label ?? "",
    assigned_to: alert.assigned_to ?? "",
    analyst_notes: alert.analyst_notes ?? "",
  };
}

function defaultVerdictForStatus(
  nextStatus: AlertStatus,
  currentVerdict: AnalystVerdict
): AnalystVerdict {
  const allowed = ALLOWED_VERDICTS_FOR_STATUS[nextStatus];
  if (allowed.includes(currentVerdict)) {
    return currentVerdict;
  }
  if (nextStatus === "FALSE_POSITIVE") {
    return "BENIGN_FALSE_POSITIVE";
  }
  if (nextStatus === "NEW") {
    return "UNREVIEWED";
  }
  if (nextStatus === "RESOLVED") {
    return "INCONCLUSIVE";
  }
  return allowed[0];
}

function describeHttpGuidance(error: StructuredApiError): string | null {
  if (error.statusCode === 409) {
    if (error.errorCode === "CONCURRENT_ALERT_MODIFICATION") {
      return "Another analyst updated this alert after you loaded it. Reload the latest state before retrying your triage update.";
    }
    return "The requested status or state transition violates the backend alert state machine.";
  }
  if (error.statusCode === 422) {
    return "The server rejected the triage field combination (check status/verdict rules and confirmed attack label constraints). Your form edits were preserved.";
  }
  if (error.statusCode === 401) {
    return "Operator authentication failed. Verify Operator ID and in-memory Operator Token in the session bar.";
  }
  if (error.statusCode === 503) {
    return "Backend operator authentication is not configured or temporarily unavailable on the server.";
  }
  return null;
}

export function AlertDetailTriagePanel({
  alert,
  loading,
  error,
  operatorId,
  operatorTokenPresent,
  updating,
  updateError,
  updateSuccessMessage,
  onRetryLoad,
  onReloadLatest,
  onClearUpdateFeedback,
  onSubmitTriage,
}: AlertDetailTriagePanelProps) {
  const [draft, setDraft] = useState<TriageDraft | null>(() =>
    alert ? createDraftFromAlert(alert) : null
  );
  const [pendingPayload, setPendingPayload] =
    useState<AlertTriageUpdateRequest | null>(null);
  const [localValidationError, setLocalValidationError] = useState<string | null>(
    null
  );
  const [provenanceOpen, setProvenanceOpen] = useState(false);
  const [auditOpen, setAuditOpen] = useState(false);

  useEffect(() => {
    if (alert) {
      setDraft(createDraftFromAlert(alert));
      setPendingPayload(null);
      setLocalValidationError(null);
    } else {
      setDraft(null);
      setPendingPayload(null);
    }
  }, [alert]);

  const statusOptions = useMemo<SelectOption<AlertStatus>[]>(() => {
    if (!alert) {
      return [];
    }
    return ALERT_ALLOWED_TRANSITIONS[alert.status].map((s) => ({
      value: s,
      label: s,
    }));
  }, [alert]);

  const verdictOptions = useMemo<SelectOption<AnalystVerdict>[]>(() => {
    if (!draft) {
      return [];
    }
    return ALLOWED_VERDICTS_FOR_STATUS[draft.status].map((v) => ({
      value: v,
      label: v,
    }));
  }, [draft]);

  if (loading && !alert) {
    return (
      <div className="aegis-glass-shell rounded-[22px] p-5">
        <div className="space-y-4">
          <Skeleton className="h-10 w-2/3" />
          <Skeleton className="h-32 w-full" />
          <Skeleton className="h-44 w-full" />
        </div>
      </div>
    );
  }

  if (error && !alert) {
    return (
      <div className="aegis-glass-shell rounded-[22px] p-5">
        <ErrorState
          title="Unable to load alert detail"
          errorCode={error.errorCode ?? "ALERT_DETAIL_LOAD_FAILED"}
          statusCode={error.statusCode}
          message={error.message}
          onRetry={onRetryLoad}
        />
      </div>
    );
  }

  if (!alert || !draft) {
    return (
      <div className="aegis-glass-shell rounded-[22px] p-6">
        <EmptyState
          title="No alert selected"
          description="Select an alert row from the queue on the left to inspect model telemetry, provenance, and submit a triage verdict."
        />
      </div>
    );
  }

  const labelAllowed = CONFIRMED_ATTACK_VERDICTS.has(draft.analyst_verdict);
  const normalizedDraftLabel = labelAllowed
    ? draft.confirmed_attack_label.trim()
    : "";
  const currentLabel = alert.confirmed_attack_label ?? "";
  const currentAssignee = alert.assigned_to ?? "";
  const currentNotes = alert.analyst_notes ?? "";

  const statusChanged = draft.status !== alert.status;
  const verdictChanged = draft.analyst_verdict !== alert.analyst_verdict;
  const labelChanged = normalizedDraftLabel !== currentLabel;
  const assigneeChanged = draft.assigned_to.trim() !== currentAssignee;
  const notesChanged = draft.analyst_notes.trim() !== currentNotes.trim();
  const hasAnyChange =
    statusChanged ||
    verdictChanged ||
    labelChanged ||
    assigneeChanged ||
    notesChanged;
  const isConsequentialChange = statusChanged || verdictChanged || labelChanged;

  const handleStatusSelect = (nextStatus: AlertStatus) => {
    onClearUpdateFeedback();
    setLocalValidationError(null);
    setPendingPayload(null);

    const nextVerdict = defaultVerdictForStatus(
      nextStatus,
      draft.analyst_verdict
    );
    const keepLabel = CONFIRMED_ATTACK_VERDICTS.has(nextVerdict);
    setDraft({
      ...draft,
      status: nextStatus,
      analyst_verdict: nextVerdict,
      confirmed_attack_label: keepLabel ? draft.confirmed_attack_label : "",
    });
  };

  const handleVerdictSelect = (nextVerdict: AnalystVerdict) => {
    onClearUpdateFeedback();
    setLocalValidationError(null);
    setPendingPayload(null);

    const keepLabel = CONFIRMED_ATTACK_VERDICTS.has(nextVerdict);
    setDraft({
      ...draft,
      analyst_verdict: nextVerdict,
      confirmed_attack_label: keepLabel ? draft.confirmed_attack_label : "",
    });
  };

  const buildPatchPayload = (): AlertTriageUpdateRequest => {
    const payload: AlertTriageUpdateRequest = {
      expected_updated_at: alert.updated_at,
    };
    if (statusChanged) {
      payload.status = draft.status;
    }
    if (verdictChanged) {
      payload.analyst_verdict = draft.analyst_verdict;
    }
    if (labelChanged) {
      payload.confirmed_attack_label = normalizedDraftLabel || null;
    }
    if (assigneeChanged) {
      payload.assigned_to = draft.assigned_to.trim() || null;
    }
    if (notesChanged) {
      payload.analyst_notes = draft.analyst_notes.trim()
        ? draft.analyst_notes
        : null;
    }
    return payload;
  };

  const handlePrepareSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    onClearUpdateFeedback();
    setLocalValidationError(null);

    if (!hasAnyChange) {
      setLocalValidationError(
        "Modify at least one triage field before submitting."
      );
      return;
    }
    if (!operatorId.trim()) {
      setLocalValidationError(
        "Enter an Operator ID in the session bar so audit events record actor attribution."
      );
      return;
    }
    if (!labelAllowed && normalizedDraftLabel.length > 0) {
      setLocalValidationError(
        "Confirmed attack label is permitted only for CONFIRMED_KNOWN_ATTACK or CONFIRMED_ZERO_DAY verdicts."
      );
      return;
    }

    const payload = buildPatchPayload();
    if (isConsequentialChange) {
      setPendingPayload(payload);
      return;
    }
    void onSubmitTriage(payload);
  };

  const handleConfirmConsequential = async () => {
    if (!pendingPayload) {
      return;
    }
    await onSubmitTriage(pendingPayload);
    setPendingPayload(null);
  };

  const isUnknownCandidate =
    alert.model_evidence.predicted_category === "UNKNOWN" ||
    alert.alert_type === "ZERO_DAY_CANDIDATE";

  const stageLabel =
    alert.model_evidence.inference_mode === "stage_b" ? "Stage B" : "Stage A";

  const predictionSummary = isUnknownCandidate
    ? "UNKNOWN (Unconfirmed)"
    : alert.model_evidence.predicted_class ??
      alert.model_evidence.predicted_category;

  return (
    <div className="paper">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2>Alert #{alert.id}</h2>
          <div className="mt-2.5 flex flex-wrap items-center gap-2">
            <PriorityHeuristicBadge
              priority={alert.model_evidence.triage_priority}
            />
            <CategoryBadge category={alert.model_evidence.predicted_category} />
            <AlertStatusBadge status={alert.status} />
            <VerdictBadge verdict={alert.analyst_verdict} />
          </div>
        </div>

        <div className="flex items-center gap-2">
          <span className="rounded-full border border-[#EAE8E0] bg-[#F9F8F4] px-2.5 py-1 text-[11px] font-medium text-[#5B6258]">
            Run #{alert.detection_run_id} · {stageLabel}
          </span>
          <button
            type="button"
            onClick={onReloadLatest}
            disabled={loading || updating}
            aria-label="Reload latest alert state"
            className="aegis-btn-base aegis-btn-pearl inline-flex h-7 w-7 items-center justify-center rounded-full text-[#4B5951]"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? "animate-spin" : ""}`} />
          </button>
        </div>
      </div>

      <div className="mt-5 space-y-4">
        <h3 className="font-semibold">Evidence <span className="caption">· Read only</span></h3>
        <div className="border-t border-line pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#7A8177]">
              Network Flow
            </span>
            <span className="font-mono text-[11px] text-[#7A8177]">
              Flow #{alert.flow.flow_id} · Edge #{alert.flow.edge_id} · {alert.flow.protocol}
            </span>
          </div>
          <p className="mt-1.5 font-mono text-[13px] font-medium text-[#1E241E]">
            {alert.flow.src_ip}:{alert.flow.src_port} → {alert.flow.dst_ip}:{alert.flow.dst_port}
          </p>
          <p className="mt-1 text-[11px] text-[#7A8177]">
            Captured {formatEpochSeconds(alert.flow.flow_start_ts)}
          </p>
        </div>

        <div className="border-t border-line pt-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <span className="text-[10px] font-semibold uppercase tracking-[0.08em] text-[#7A8177]">
              Model Classification
            </span>
            <span className="text-[11px] text-[#6B7268]">
              {alert.model_evidence.is_model_confirmed_attack
                ? "Prototype Match"
                : "Threshold Rejection"}
            </span>
          </div>
          <p className={isUnknownCandidate ? "mt-1 text-warning-700" : "mt-1 text-sm font-medium"}>
            {predictionSummary}
            {isUnknownCandidate && alert.model_evidence.predicted_class && ` · ${alert.model_evidence.predicted_class}`}
          </p>
          <div className="mt-3 grid grid-cols-3 gap-2.5 border-t border-[#263C33]/10 pt-3">
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Similarity
              </p>
              <p className="mt-0.5 font-mono text-[13px] font-semibold tabular-nums text-[#263C33]">
                {alert.model_evidence.max_similarity.toFixed(4)}
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Calibration τ
              </p>
              <p className="mt-0.5 font-mono text-[13px] font-semibold tabular-nums text-[#263C33]">
                {alert.model_evidence.threshold.toFixed(4)}
              </p>
            </div>
            <div className="aegis-glass-card aegis-glass-pearl rounded-2xl px-3 py-2.5">
              <p className="text-[10px] font-semibold uppercase tracking-[0.06em] text-[#557568]">
                Margin
              </p>
              <p
                className={`mt-0.5 font-mono text-[13px] font-semibold tabular-nums ${
                  alert.model_evidence.score_margin < 0
                    ? "text-[#986D70]"
                    : "text-[#557568]"
                }`}
              >
                {alert.model_evidence.score_margin.toFixed(4)}
              </p>
            </div>
          </div>
        </div>
      </div>

      {updateSuccessMessage && (
        <div className="mt-4 flex items-center gap-2 rounded-xl border border-[#C8DBC9] bg-[#EFF6EF] px-3.5 py-2.5 text-xs text-[#2E5434]">
          <CheckCircle2 className="h-4 w-4 shrink-0 text-[#3F6F47]" />
          <span>{updateSuccessMessage}</span>
        </div>
      )}

      {localValidationError && (
        <div className="mt-4 flex items-start gap-2 rounded-xl border border-[#E7D8B6] bg-[#FAF4E6] px-3.5 py-2.5 text-xs text-[#73561F]">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-[#9B7427]" />
          <span>{localValidationError}</span>
        </div>
      )}

      {updateError && (
        <div className="mt-4 space-y-2 rounded-xl border border-[#E6CECE] bg-[#F7ECEC] px-3.5 py-3 text-xs text-[#7B3535]">
          <div className="flex items-start justify-between gap-3">
            <div className="flex items-start gap-2">
              <ShieldAlert className="mt-0.5 h-4 w-4 shrink-0 text-[#9D4B4B]" />
              <div>
                <p className="font-semibold">
                  {updateError.errorCode ?? "TRIAGE_UPDATE_FAILED"}
                  {updateError.statusCode
                    ? ` (HTTP ${updateError.statusCode})`
                    : ""}
                </p>
                <p className="mt-0.5">{updateError.message}</p>
                {describeHttpGuidance(updateError) && (
                  <p className="mt-1 text-[11px] opacity-90">
                    {describeHttpGuidance(updateError)}
                  </p>
                )}
              </div>
            </div>

            {updateError.statusCode === 409 && (
              <button
                type="button"
                onClick={onReloadLatest}
                className="shrink-0 rounded-full border border-[#D4B4B4] bg-white px-3 py-1 text-[11px] font-medium text-[#7B3535] hover:bg-[#FDFBFB]"
              >
                Reload Latest
              </button>
            )}
          </div>
        </div>
      )}

      <form
        onSubmit={handlePrepareSubmit}
        className="mt-5 space-y-4 border-t border-[#EAE8E0] pt-5"
      >
        <div className="flex items-center justify-between gap-2">
          <h3 className="font-semibold">Analyst triage</h3>
          <span className="text-[11px] text-[#7A8177]">
            {alert.last_updated_by
              ? `Last updated by ${alert.last_updated_by}`
              : "Awaiting review"}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-3.5 sm:grid-cols-2">
          <Select
            id="triage-status-select"
            label="Investigation Status"
            value={draft.status}
            onChange={(val) => handleStatusSelect(val as AlertStatus)}
            options={statusOptions}
            size="md"
          />

          <Select
            id="triage-verdict-select"
            label="Analyst Verdict"
            value={draft.analyst_verdict}
            onChange={(val) => handleVerdictSelect(val as AnalystVerdict)}
            options={verdictOptions}
            size="md"
          />
        </div>

        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            {labelAllowed && (
          <TextField
            id="triage-confirmed-label"
            label="Confirmed Attack Label (optional)"
            maxLength={128}
            disabled={!labelAllowed}
            value={draft.confirmed_attack_label}
            onChange={(e) => {
              onClearUpdateFeedback();
              setPendingPayload(null);
              setDraft({
                ...draft,
                confirmed_attack_label: e.target.value,
              });
            }}
            placeholder={
              labelAllowed
                ? "e.g. C2_BEACON, DNS_TUNNELING"
                : "Requires CONFIRMED verdict"
            }
          />
            )}
          <TextField
            id="triage-assigned-to"
            label="Assigned To (optional)"
            maxLength={128}
            value={draft.assigned_to}
            onChange={(e) => {
              onClearUpdateFeedback();
              setPendingPayload(null);
              setDraft({ ...draft, assigned_to: e.target.value });
            }}
            placeholder="Analyst ID"
          />
        </div>

        <Textarea
          id="triage-analyst-notes"
          label="Analyst Notes"
          rows={3}
          maxLength={4000}
          value={draft.analyst_notes}
          onChange={(e) => {
            onClearUpdateFeedback();
            setPendingPayload(null);
            setDraft({ ...draft, analyst_notes: e.target.value });
          }}
          placeholder="Record packet inspection findings, host context, or escalation notes..."
        />

        {pendingPayload && (
          <div className="space-y-2.5 rounded-xl border border-[#E7D8B6] bg-[#FAF4E6] p-3.5 text-xs text-[#3A3528]">
            <p className="font-semibold text-[#73561F]">
              Confirm Triage State / Verdict Update
            </p>
            <div className="grid grid-cols-1 gap-1.5 font-mono text-[11px] sm:grid-cols-2">
              <div>
                Status: {alert.status} →{" "}
                <span className="font-semibold">
                  {pendingPayload.status ?? alert.status}
                </span>
              </div>
              <div>
                Verdict: {alert.analyst_verdict} →{" "}
                <span className="font-semibold">
                  {pendingPayload.analyst_verdict ?? alert.analyst_verdict}
                </span>
              </div>
              <div>
                Label: {alert.confirmed_attack_label ?? "None"} →{" "}
                <span className="font-semibold">
                  {"confirmed_attack_label" in pendingPayload
                    ? pendingPayload.confirmed_attack_label ?? "None"
                    : alert.confirmed_attack_label ?? "None"}
                </span>
              </div>
              <div>
                Operator: {operatorId.trim()} · Token:{" "}
                {operatorTokenPresent ? "In-Memory" : "None"}
              </div>
            </div>
            {isUnknownCandidate &&
              (pendingPayload.analyst_verdict ?? alert.analyst_verdict) ===
                "CONFIRMED_ZERO_DAY" && (
                <p className="text-[11px] text-[#73561F]">
                  Human analyst confirmation does not retroactively alter the
                  frozen model&apos;s UNKNOWN prediction.
                </p>
              )}
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <button
                type="button"
                disabled={updating}
                onClick={() => void handleConfirmConsequential()}
                className="aegis-btn-base aegis-btn-primary rounded-[18px] px-4 py-1.5 text-xs font-semibold"
              >
                {updating ? "Submitting..." : "Confirm & Save Triage Update"}
              </button>
              <button
                type="button"
                disabled={updating}
                onClick={() => setPendingPayload(null)}
                className="aegis-btn-base aegis-btn-pearl rounded-[18px] px-4 py-1.5 text-xs font-medium"
              >
                Cancel
              </button>
            </div>
          </div>
        )}

        <div className="space-y-2.5 pt-2">
          <button
            type="submit"
            disabled={!hasAnyChange || updating || Boolean(pendingPayload)}
            className="aegis-btn-base aegis-btn-primary h-10 w-full rounded-[20px] px-5 text-[13px] font-semibold"
          >
            {updating
              ? "Saving Triage Update..."
              : isConsequentialChange
                ? "Save Triage Update"
                : "Save Notes / Assignment"}
          </button>

          <div className="flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#7A8177]">
          <details className="text-xs">
            <summary className="cursor-pointer">Record version</summary>
            <span className="font-mono">
              expected_updated_at: {alert.updated_at}
            </span>
          </details>
            {hasAnyChange && (
              <button
                type="button"
                onClick={() => {
                  setDraft(createDraftFromAlert(alert));
                  setPendingPayload(null);
                  setLocalValidationError(null);
                  onClearUpdateFeedback();
                }}
                className="font-medium text-[#4B5249] underline-offset-2 hover:text-[#1E241E] hover:underline"
              >
                Discard Edits
              </button>
            )}
          </div>
        </div>
      </form>

      <div className="mt-5 border-t border-[#EAE8E0] pt-3">
        <button
          type="button"
          aria-expanded={provenanceOpen}
          onClick={() => setProvenanceOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 py-1 text-left"
        >
          <span className="text-xs font-semibold text-[#1E241E]">
            Local SHAP &amp; Prediction Provenance
          </span>
          <div className="flex items-center gap-2">
            {alert.run_provenance?.bundle_provenance_sha256 && (
              <span className="font-mono text-[11px] text-[#7A8177]">
                Bundle:{" "}
                {alert.run_provenance.bundle_provenance_sha256.slice(0, 6)}…
                {alert.run_provenance.bundle_provenance_sha256.slice(-6)}
              </span>
            )}
            <ChevronDown
              className={`h-4 w-4 text-[#7A8177] transition-transform ${
                provenanceOpen ? "rotate-180" : ""
              }`}
            />
          </div>
        </button>

        {provenanceOpen && (
          <div className="aegis-glass-inset mt-2.5 space-y-2.5 rounded-2xl p-3.5 text-[11px] text-[#4B5951]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="font-medium text-[#1E241E]">
                Run #{alert.detection_run_id} ·{" "}
                {alert.run_provenance?.experiment_id ??
                  alert.model_evidence.experiment_id}
              </span>
              <Link
                to={`/detections?run_id=${alert.detection_run_id}&flow_id=${alert.flow.flow_id}`}
                className="aegis-btn-base aegis-btn-pearl inline-flex items-center gap-1 rounded-[16px] px-2.5 py-1 text-[11px] font-medium"
              >
                Open Run &amp; Local SHAP
                <ExternalLink className="h-3 w-3" />
              </Link>
            </div>

            {alert.run_provenance ? (
              <div className="grid grid-cols-1 gap-2 font-mono sm:grid-cols-2">
                <p>
                  Dataset:{" "}
                  {alert.run_provenance.dataset_filename ??
                    `#${alert.run_provenance.dataset_id}`}
                </p>
                <p>
                  Graph / Prep: g:{alert.run_provenance.graph_id} · prep:
                  {alert.run_provenance.preprocessing_run_id}
                </p>
                <p>
                  Mode: {alert.run_provenance.inference_mode} ·{" "}
                  {alert.run_provenance.zero_day_protocol}
                </p>
                <p>
                  Alerts ({alert.run_provenance.alert_policy_version}):{" "}
                  {alert.run_provenance.alerts_generated_count} gen /{" "}
                  {alert.run_provenance.alerts_suppressed_count} supp
                </p>
                <div className="flex items-center gap-1.5 sm:col-span-2">
                  <span>Predictions SHA:</span>
                  <ShortHash value={alert.run_provenance.predictions_sha256} />
                </div>
                <div className="flex items-center gap-1.5 sm:col-span-2">
                  <span>Bundle SHA:</span>
                  <ShortHash
                    value={alert.run_provenance.bundle_provenance_sha256}
                  />
                </div>
              </div>
            ) : (
              <p>
                Provenance snapshot not yet attached to Detection Run #
                {alert.detection_run_id}.
              </p>
            )}
          </div>
        )}
      </div>

      <div className="mt-3 border-t border-[#EAE8E0] pt-3">
        <button
          type="button"
          aria-expanded={auditOpen}
          onClick={() => setAuditOpen((v) => !v)}
          className="flex w-full items-center justify-between gap-2 py-1 text-left"
        >
          <span className="text-xs font-semibold text-[#1E241E]">
            Audit History ({alert.audit_history.length})
          </span>
          <ChevronDown
            className={`h-4 w-4 text-[#7A8177] transition-transform ${
              auditOpen ? "rotate-180" : ""
            }`}
          />
        </button>

        {auditOpen && (
          <div className="mt-2 space-y-2">
            {alert.audit_history.length === 0 ? (
              <p className="text-xs text-[#6B7268]">
                No audit events recorded.
              </p>
            ) : (
              <ul className="space-y-1.5">
                {alert.audit_history.map((event) => (
                  <li
                    key={event.id}
                    className="flex items-start gap-2 text-[11px] text-[#4B5249]"
                  >
                    <span className="mt-1.5 h-1.5 w-1.5 shrink-0 rounded-full bg-[#4B5249]" />
                    <div className="min-w-0 flex-1">
                      <p className="font-mono">
                        <span className="text-[#7A8177]">
                          {formatDateTime(event.created_at)}
                        </span>{" "}
                        ·{" "}
                        <span className="font-semibold text-[#1E241E]">
                          {event.event_type}
                        </span>{" "}
                        ({event.actor_id}) ·{" "}
                        <span>
                          {event.old_status ?? "∅"} → {event.new_status}
                        </span>
                        {event.new_verdict &&
                          ` · ${event.new_verdict}`}
                      </p>
                      {event.note && (
                        <p className="mt-0.5 text-[#6B7268]">{event.note}</p>
                      )}
                    </div>
                  </li>
                ))}
              </ul>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
