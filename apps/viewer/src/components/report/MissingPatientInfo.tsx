import { useState } from "react";

import { usePatientDrafts } from "../../hooks/usePatientDrafts";
import { commitInput, inputsDisabled } from "../../utils/updateReportLogic";

import { DEFAULT_COST_LIMIT_USD } from "../../constants";
import { costLimitFromField } from "../../utils/costLimit";

import {
  evaluateSignal,
  fetchPatientAssignmentCache,
  runLiveSession,
  savePatientAssignmentCache,
  startReasoningRun,
  type PatientAssignment,
} from "../../services/api";
import type { MissingInfoEntry, MissingInfoField, SignalEvaluationResponse } from "../../types";
import { formatApiError } from "../../utils/apiError";
import { evaluationKbStale } from "../../utils/legacyKbKeys";
import { liveSessionIdFromSignal } from "../../utils/livePlot";
import {
  graphRunKey,
  signalRunParts,
  slotRangeFromWindow,
} from "../DiagnosisReasoningWindow";

export type MissingPatientApplyResult = {
  runId: string;
  values: Record<string, string | number | boolean>;
  evaluation: SignalEvaluationResponse;
};

type MissingPatientInfoProps = {
  entries: MissingInfoEntry[];
  graphPath?: string | null;
  patientId?: string | null;
  signalId?: string | null;
  delineationStrategy?: string;
  windowStartSample?: number;
  windowEndSample?: number;
  agentName?: string;
  /** With a case session, values are saved as server drafts and one Update report button applies them. */
  caseSessionId?: string | null;
  onApplied?: (result: MissingPatientApplyResult) => void;
};

function datatypeOf(datatype: string): "bool" | "number" | "string" {
  const kind = datatype.trim().toLowerCase();
  if (kind === "bool" || kind === "number") {
    return kind;
  }
  return "string";
}

function isStaged(datatype: string, raw: string | undefined): boolean {
  if (raw == null) {
    return false;
  }
  if (datatypeOf(datatype) === "bool") {
    return raw === "yes" || raw === "no";
  }
  return raw.trim() !== "";
}

function stagedValue(datatype: string, raw: string): string | number | boolean | null {
  const kind = datatypeOf(datatype);
  if (kind === "bool") {
    if (raw === "yes") {
      return true;
    }
    if (raw === "no") {
      return false;
    }
    return null;
  }
  if (kind === "number") {
    const parsed = Number(raw.trim().replace(/,/g, ""));
    if (!Number.isFinite(parsed)) {
      return null;
    }
    return Number.isInteger(parsed) ? parsed : parsed;
  }
  const text = raw.trim();
  return text || null;
}

function mergeAssignments(existing: PatientAssignment[], staged: PatientAssignment[]): PatientAssignment[] {
  const byName = new Map<string, PatientAssignment>();
  const order: string[] = [];
  for (const row of existing) {
    if (!row?.node_name || byName.has(row.node_name)) {
      continue;
    }
    byName.set(row.node_name, row);
    order.push(row.node_name);
  }
  for (const row of staged) {
    if (!byName.has(row.node_name)) {
      order.push(row.node_name);
    }
    byName.set(row.node_name, row);
  }
  return order.map((name) => byName.get(name) as PatientAssignment);
}

function valuesFromAssignments(rows: PatientAssignment[]): Record<string, string | number | boolean> {
  const values: Record<string, string | number | boolean> = {};
  for (const row of rows) {
    const key = (row.subject_key || "").trim() || row.node_name;
    const value = row.value;
    if (!key || value == null) {
      continue;
    }
    if (typeof value === "string") {
      const text = value.trim();
      if (!text) {
        continue;
      }
      values[key] = text;
      continue;
    }
    if (typeof value === "number" && !Number.isFinite(value)) {
      continue;
    }
    values[key] = value;
  }
  return values;
}

function fieldRows(entries: MissingInfoEntry[]): MissingInfoField[] {
  const rows: MissingInfoField[] = [];
  const seen = new Set<string>();
  for (const entry of entries) {
    for (const field of entry.fields || []) {
      const id = (field.id || "").trim();
      if (!id || seen.has(id)) {
        continue;
      }
      seen.add(id);
      rows.push({ ...field, id });
    }
  }
  return rows;
}

export function MissingPatientInfo({
  entries,
  graphPath = null,
  patientId = null,
  signalId = null,
  delineationStrategy,
  windowStartSample,
  windowEndSample,
  onApplied,
  caseSessionId = null,
}: MissingPatientInfoProps) {
  const drafts = usePatientDrafts();
  const draftMode = Boolean((caseSessionId ?? drafts?.caseSessionId) && drafts);
  const [rawValues, setRawValues] = useState<Record<string, string>>({});
  const [busy, setBusy] = useState(false);
  const [runCost, setRunCost] = useState(String(DEFAULT_COST_LIMIT_USD));
  const [error, setError] = useState<string | null>(null);
  const fields = fieldRows(entries);
  if (!fields.length) {
    return null;
  }
  const stagedCount = fields.filter((field) => isStaged(field.datatype || "", rawValues[field.id])).length;

  function setRaw(nodeName: string, value: string) {
    setRawValues((current) => ({ ...current, [nodeName]: value }));
  }

  async function onApply() {
    if (!stagedCount || busy) {
      return;
    }
    if (!graphPath || !patientId || !signalId) {
      setError("Select a graph, a patient, and a signal first.");
      return;
    }
    const stagedRows: PatientAssignment[] = [];
    for (const field of fields) {
      const raw = rawValues[field.id] ?? "";
      const datatype = field.datatype || "";
      if (!isStaged(datatype, raw)) {
        continue;
      }
      const value = stagedValue(datatype, raw);
      if (value == null) {
        continue;
      }
      stagedRows.push({
        node_name: field.id,
        label: field.label || field.id,
        datatype: datatypeOf(datatype),
        subject_key: field.subject_key || field.id,
        description: field.description || "",
        value,
        quotes: [],
        spans: [],
      });
    }
    if (!stagedRows.length) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const cached = await fetchPatientAssignmentCache({ graphPath, patientId, signalId });
      const merged = mergeAssignments(cached?.assignments ?? [], stagedRows);
      await savePatientAssignmentCache({
        graphPath,
        patientId,
        signalId,
        assignments: merged,
      });
      const values = valuesFromAssignments(merged);
      const evaluation = await evaluateSignal({
        graphPath,
        signalId,
        delineationStrategy,
        windowStartSample,
        windowEndSample,
        patientValues: values,
      });
      if (evaluationKbStale(evaluation)) {
        throw new Error("Accept this knowledge base again before running Diagnosis Reasoning.");
      }
      const liveId = liveSessionIdFromSignal(signalId);
      const started = liveId
        ? await runLiveSession(liveId)
        : await startReasoningRun({
          graphRunKey: graphRunKey(graphPath),
          ...signalRunParts(signalId),
          recordingId: signalId,
          graphPath,
          slotRange: slotRangeFromWindow(windowStartSample, windowEndSample),
          costLimitUsd: costLimitFromField(runCost, DEFAULT_COST_LIMIT_USD),
        });
      const runId = liveId
        ? String(("last_reasoning_run_id" in started && started.last_reasoning_run_id) || "")
        : String(("id" in started && started.id) || "");
      setRawValues({});
      onApplied?.({ runId, values, evaluation });
    } catch (applyError: unknown) {
      setError(formatApiError(applyError));
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="missing-patient-info" data-testid="missing-patient-info">
      <header className="report-widget-title">Missing patient information</header>
      {entries.map((entry, entryIndex) => {
        const entryFields = (entry.fields || []).filter((field) => (field.id || "").trim()).map((field) => {
          const known = draftMode ? drafts?.state?.fields.find((row) => row.id === field.id) : undefined;
          return known
            ? { ...field, label: field.label || known.label, datatype: field.datatype || known.datatype, unit: field.unit || known.unit || undefined }
            : field;
        });
        if (!entryFields.length) {
          return null;
        }
        return (
          <div key={entryIndex} className="missing-patient-entry" data-testid="missing-patient-entry">
            {entryFields.length > 1 ? <p className="missing-patient-entry-label">Together</p> : null}
            {entryFields.map((field) => {
              const kind = datatypeOf(field.datatype || "");
              const label = field.label || field.id;
              const inputId = `missing-patient-${entryIndex}-${field.id}`;
              const draftField = draftMode ? drafts?.state?.fields.find((row) => row.id === field.id) : undefined;
              const saved = draftField?.draft;
              const raw = rawValues[field.id] ?? (saved == null ? "" : typeof saved === "boolean" ? (saved ? "yes" : "no") : String(saved));
              const locked = busy || (draftMode && inputsDisabled(drafts?.state?.mapping_settled === true).disabled);
              const commit = (text: string) => {
                if (!draftMode || !drafts) return;
                const parsed = text === "" ? null : stagedValue(field.datatype || "", text);
                const { send } = commitInput(drafts.fieldErrors, field.id, text, parsed);
                if (send === undefined) {
                  drafts.reportUnparsed(field.id, text);
                  return;
                }
                if (send === null) drafts.clearField(field.id);
                void drafts.saveValue(field.id, send);
              };
              const fieldError = draftMode ? drafts?.fieldErrors[field.id] : undefined;
              return (
                <div key={field.id} className="missing-patient-row">
                  <label htmlFor={inputId} title={field.description || undefined}>{label}</label>
                  {kind === "bool" ? (
                    <select
                      id={inputId}
                      aria-label={label}
                      value={raw}
                      onChange={(event) => {
                        setRaw(field.id, event.target.value);
                        commit(event.target.value);
                      }}
                      disabled={locked}
                    >
                      <option value="">—</option>
                      <option value="yes">Yes</option>
                      <option value="no">No</option>
                    </select>
                  ) : (
                    <input
                      id={inputId}
                      aria-label={label}
                      type={kind === "number" ? "number" : "text"}
                      step={kind === "number" ? "any" : undefined}
                      value={raw}
                      onChange={(event) => setRaw(field.id, event.target.value)}
                      onBlur={(event) => commit(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") commit((event.target as HTMLInputElement).value);
                      }}
                      disabled={locked}
                    />
                  )}
                  {kind === "number" && field.unit ? (
                    <span className="missing-patient-unit">{field.unit}</span>
                  ) : null}
                  {fieldError ? (
                    <span className="missing-patient-error" role="alert" data-testid={`missing-patient-error-${field.id}`}>
                      {fieldError}
                    </span>
                  ) : null}
                </div>
              );
            })}
          </div>
        );
      })}
      {draftMode ? (
        inputsDisabled(drafts?.state?.mapping_settled === true).hint
          ? <p className="signal-meta-hz">{inputsDisabled(false).hint}</p>
          : null
      ) : liveSessionIdFromSignal(signalId) ? (
        <p className="signal-meta-hz">Live runs use the session's runner and default agent.</p>
      ) : (
      <label className="home-llm-field">
        Cost limit ($)
        <input
          data-testid="missing-patient-cost"
          inputMode="decimal"
          value={runCost}
          onChange={(event) => setRunCost(event.target.value)}
        />
      </label>
      )}
      {draftMode ? null : <button
        type="button"
        className="run-btn is-start"
        data-testid="missing-patient-apply"
        onClick={() => void onApply()}
        disabled={stagedCount === 0 || busy}
      >
        {busy ? "Applying…" : "Apply and re-run"}
      </button>}
      {error ? <p className="missing-patient-error" role="alert">{error}</p> : null}
    </section>
  );
}
