// STA-427: pure logic for the Update report button. No imports, erasable syntax only,
// so `node --test apps/viewer/node-checks/` runs it with built-in type stripping.

export const SERVER_TEXTS = {
  sessionClosed: "session is closed",
  draftMappingUnsettled: "mapping is not finished: wait for it to run, or accept the mapping review",
  updateInProgress: "update in progress",
  mappingUnsettled: "mapping is unsettled",
  mathInFlight: "math in flight",
  runIsRunning: "run is running",
  reportNotSubmitted: "report is not submitted",
  exportInputsStale: "export inputs are stale",
  draftsChanged: "drafts changed, reload",
  busyRetry: "busy, retry",
  changedRetry: "changed, retry",
  inputsChanged: "inputs changed since the paid call; press Update report again",
  costLimit: "Report update stopped: the reasoning run has reached its cost limit.",
  noAgent: "This run has no recorded reasoning agent; start a new reasoning run to update the report.",
  runLinkUnchecked: "run link can't be checked, retry",
  caseChanged: "this case changed in another window, reload",
};

export const MAPPING_HINT = "Values can be typed once mapping is finished and its review is accepted.";
export const NO_RUN_REPORT_TEXT = "No current report for these values. Start a reasoning run.";
export const CHANGED_RETRY_NOTE =
  "Retry is free; if the values moved meanwhile you'll be asked to press Update again, which is a paid call.";
export const LABEL_PAID = "Update report (one paid call)";
export const LABEL_PAID_NO_LIMIT = "Update report (one paid call, no cost limit on this run)";
export const LABEL_FREE = "Update report (no model call)";
export const NOT_SAVED_WARNING = "Values applied but not saved to disk; close the file and reload.";

export type SaveState = "idle" | "pending" | "failed";

export type ButtonInput = {
  draftCount: number;
  saveState: SaveState;
  mappingSettled: boolean;
  posting: boolean;
};

export function draftCount(valueDrafts: number, labDrafts: number): number {
  return Math.max(0, valueDrafts) + Math.max(0, labDrafts);
}

// A pending or failed save blocks the POST: the server would not see what the clinician typed.
export function saveBlocksPost(saveState: SaveState): boolean {
  return saveState === "pending" || saveState === "failed";
}

// Per-field block (STA-427 r1): a field with a server error or unparsable text blocks Update until
// that field is saved again or cleared. A successful save of another field never lifts it.
export type FieldBlocks = Record<string, string>;

export const NOT_A_NUMBER_TEXT = "not a number";

export function recordSaveError(state: FieldBlocks, field: string, error: string): FieldBlocks {
  return { ...state, [field]: error };
}

export function clearField(state: FieldBlocks, field: string): FieldBlocks {
  const next: FieldBlocks = {};
  for (const key of Object.keys(state)) if (key !== field) next[key] = state[key];
  return next;
}

// Text the input cannot parse is shown as that field's error and nothing is sent for it.
export function recordUnparsed(state: FieldBlocks, field: string, text: string): FieldBlocks {
  return text.trim() === "" ? clearField(state, field) : { ...state, [field]: NOT_A_NUMBER_TEXT };
}

export function updateBlocked(state: FieldBlocks): boolean {
  return Object.keys(state).length > 0;
}

export type SaveOutcome =
  | { kind: "ok" }
  | { kind: "validation"; rows: { field: string; error: string }[]; text: string }
  | { kind: "refusal"; text: string };

// The one place a save result changes the blocks: success clears only the saved field,
// a 422 records every row (or the text on the saved field when there are none), any other refusal marks the field.
export function applySaveOutcome(blocks: FieldBlocks, field: string, outcome: SaveOutcome): FieldBlocks {
  if (outcome.kind === "ok") return clearField(blocks, field);
  if (outcome.kind === "refusal") return recordSaveError(blocks, field, outcome.text);
  let next = blocks;
  for (const row of outcome.rows) next = recordSaveError(next, row.field || field, row.error);
  return outcome.rows.length ? next : recordSaveError(next, field, outcome.text);
}

// A classified save refusal as a save outcome: 422 keeps its rows, every other refusal is one text.
export function saveOutcomeOf(result: Refusal): SaveOutcome {
  return result.kind === "validation"
    ? { kind: "validation", rows: result.fieldErrors, text: result.text }
    : { kind: "refusal", text: result.text };
}

export function saveStateOf(pending: number, blocks: FieldBlocks): SaveState {
  if (pending > 0) return "pending";
  return updateBlocked(blocks) ? "failed" : "idle";
}

// send: null = clear the draft, undefined = send nothing (unparsed), else the parsed value.
export function commitInput(
  blocks: FieldBlocks,
  field: string,
  text: string,
  parsed: string | number | boolean | null,
): { blocks: FieldBlocks; send: string | number | boolean | null | undefined } {
  if (text === "") return { blocks: clearField(blocks, field), send: null };
  if (parsed == null) return { blocks: recordUnparsed(blocks, field, text), send: undefined };
  return { blocks, send: parsed };
}

export function updateButtonEnabled(input: ButtonInput): boolean {
  if (saveBlocksPost(input.saveState)) return false;
  if (!input.mappingSettled) return false;
  if (input.posting) return false;
  return input.draftCount > 0;
}

export function paidCallLabel(paidUpdate: boolean, costLimitUsd: number | null | undefined): string {
  if (!paidUpdate) return LABEL_FREE;
  if (costLimitUsd === null || costLimitUsd === undefined) return LABEL_PAID_NO_LIMIT;
  return LABEL_PAID;
}

export type FieldError = { field: string; error: string };

export type RefusalKind =
  | "session_closed"
  | "mapping_unsettled"
  | "update_in_progress"
  | "math_in_flight"
  | "run_is_running"
  | "report_not_submitted"
  | "export_stale"
  | "drafts_changed"
  | "busy"
  | "changed_retry"
  | "inputs_changed"
  | "cost_limit"
  | "no_agent"
  | "run_link_unchecked"
  | "case_changed"
  | "validation"
  | "other";

export type Refusal = {
  kind: RefusalKind;
  text: string;
  retry: boolean;
  fieldErrors: FieldError[];
};

function detailText(detail: unknown): string {
  if (typeof detail === "string") return detail;
  return "";
}

function fieldErrorsOf(detail: unknown): FieldError[] {
  if (!Array.isArray(detail)) return [];
  const out: FieldError[] = [];
  for (const item of detail) {
    if (!item || typeof item !== "object") continue;
    const row = item as Record<string, unknown>;
    if (typeof row.field === "string" && typeof row.error === "string") {
      out.push({ field: row.field, error: row.error });
    } else if (typeof row.msg === "string") {
      const loc = Array.isArray(row.loc) ? row.loc.filter((part) => part !== "body").join(".") : "";
      out.push({ field: loc, error: row.msg });
    }
  }
  return out;
}

export function classifyRefusal(status: number, detail: unknown): Refusal {
  if (status === 422) {
    const fieldErrors = fieldErrorsOf(detail);
    const text = fieldErrors.length
      ? fieldErrors.map((row) => (row.field ? `${row.field}: ${row.error}` : row.error)).join("; ")
      : detailText(detail) || "invalid value";
    return { kind: "validation", text, retry: false, fieldErrors };
  }
  const text = detailText(detail) || `request failed (${status})`;
  const T = SERVER_TEXTS;
  let kind: RefusalKind = "other";
  if (text.startsWith(T.busyRetry)) kind = "busy";
  else if (text === T.changedRetry) kind = "changed_retry";
  else if (text === T.runLinkUnchecked) kind = "run_link_unchecked";
  else if (text === T.sessionClosed) kind = "session_closed";
  else if (text === T.draftMappingUnsettled || text === T.mappingUnsettled) kind = "mapping_unsettled";
  else if (text === T.updateInProgress) kind = "update_in_progress";
  else if (text === T.mathInFlight) kind = "math_in_flight";
  else if (text === T.runIsRunning) kind = "run_is_running";
  else if (text === T.reportNotSubmitted) kind = "report_not_submitted";
  else if (text === T.exportInputsStale) kind = "export_stale";
  else if (text === T.draftsChanged) kind = "drafts_changed";
  else if (text.startsWith("inputs changed since the paid call")) kind = "inputs_changed";
  else if (text === T.costLimit) kind = "cost_limit";
  else if (text === T.noAgent) kind = "no_agent";
  else if (text === T.caseChanged) kind = "case_changed";
  return { kind, text, retry: retryEligible(kind), fieldErrors: [] };
}

// Retry is offered only for the three transient refusals; every other 409 is shown as is.
export function retryEligible(kind: RefusalKind): boolean {
  return kind === "busy" || kind === "changed_retry" || kind === "run_link_unchecked";
}

export function refusalNote(refusal: Refusal): string {
  return refusal.kind === "changed_retry" ? CHANGED_RETRY_NOTE : "";
}

// A POST is never re-sent on its own after a refusal: only an explicit press that passes this gate.
export function mayPost(input: ButtonInput & { pressed: boolean; lastRefusal: Refusal | null }): boolean {
  // lastRefusal is accepted so a caller cannot re-send on its own after a 409: only a new press posts.
  if (!input.pressed) return false;
  return updateButtonEnabled(input);
}

export type EvaluationLike = {
  current?: boolean | null;
  corrections_available?: boolean;
  corrections_unavailable_reason?: string | null;
};

export function overlayState(log: EvaluationLike | null | undefined): { overlayOn: boolean; reason: string } {
  if (!log) return { overlayOn: false, reason: "" };
  if (log.current === false) {
    return { overlayOn: false, reason: String(log.corrections_unavailable_reason || "") };
  }
  return { overlayOn: Boolean(log.corrections_available), reason: String(log.corrections_unavailable_reason || "") };
}

export function isOutOfDate(log: EvaluationLike | null | undefined): boolean {
  return Boolean(log) && log?.current === false;
}

export type ReportSource =
  | { kind: "run"; path: string }
  | { kind: "none"; text: string };

// The report is the run's own report.json. The cache log's report is never a source.
export function reportSource(runId: string | null | undefined): ReportSource {
  const id = String(runId || "").trim();
  if (id) return { kind: "run", path: id };
  return { kind: "none", text: NO_RUN_REPORT_TEXT };
}

export function inputsDisabled(mappingSettled: boolean): { disabled: boolean; hint: string } {
  return mappingSettled ? { disabled: false, hint: "" } : { disabled: true, hint: MAPPING_HINT };
}
