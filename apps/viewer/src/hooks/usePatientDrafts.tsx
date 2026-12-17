import { createContext, createElement, useCallback, useContext, useEffect, useRef, useState } from "react";
import type { ReactNode } from "react";

import { fetchPatientValues, postUpdateReport, savePatientDraft } from "../services/api";
import type { PatientValuesState, UpdateReportResult } from "../types";
import {
  classifyRefusal,
  applySaveOutcome,
  clearField,
  commitInput,
  draftCount,
  mayPost,
  saveOutcomeOf,
  saveStateOf,
  updateButtonEnabled,
  type Refusal,
  type SaveState,
} from "../utils/updateReportLogic";

function refusalFromError(error: unknown): Refusal {
  const response = (error as { response?: { status?: number; data?: { detail?: unknown } } } | null)?.response;
  if (response?.status) {
    return classifyRefusal(response.status, response.data?.detail);
  }
  return { kind: "other", text: error instanceof Error ? error.message : "request failed", retry: false, fieldErrors: [] };
}

export type PatientDrafts = {
  caseSessionId: string;
  state: PatientValuesState | null;
  saveState: SaveState;
  fieldErrors: Record<string, string>;
  posting: boolean;
  refusal: Refusal | null;
  notSaved: boolean;
  runDeleted: boolean;
  buttonEnabled: boolean;
  saveValue: (fieldId: string, value: string | number | boolean | null) => Promise<void>;
  draftTotal: number;
  clearField: (fieldId: string) => void;
  reportUnparsed: (fieldId: string, text: string) => void;
  update: () => Promise<void>;
  retry: () => Promise<void>;
};

export function usePatientDraftStore(
  caseSessionId: string | null,
  onUpdated?: (result: UpdateReportResult) => void,
  reloadKey?: string | null,
): PatientDrafts | null {
  const [state, setState] = useState<PatientValuesState | null>(null);
  const [pending, setPending] = useState(0);
  const [fieldErrors, setFieldErrors] = useState<Record<string, string>>({});
  const [posting, setPosting] = useState(false);
  const [refusal, setRefusal] = useState<Refusal | null>(null);
  const [notSaved, setNotSaved] = useState(false);
  const [runDeleted, setRunDeleted] = useState(false);
  const chain = useRef<Promise<void>>(Promise.resolve());

  const reload = useCallback(async () => {
    if (!caseSessionId) return;
    try {
      setState(await fetchPatientValues(caseSessionId));
    } catch (error: unknown) {
      setRefusal(refusalFromError(error));
    }
  }, [caseSessionId]);

  useEffect(() => {
    setState(null);
    setFieldErrors({});
    setRefusal(null);
  }, [caseSessionId]);

  useEffect(() => {
    // A new run link (or a deleted one) changes the server's `run_id`: read it again.
    void reload();
  }, [reload, reloadKey]);

  const saveValue = useCallback(async (fieldId: string, value: string | number | boolean | null) => {
    if (!caseSessionId) return;
    setPending((n) => n + 1);
    // Saves go one after another so the server never sees them out of order.
    const run = chain.current.then(async () => {
      try {
        setState(await savePatientDraft(caseSessionId, { values: { [fieldId]: value } }));
        setFieldErrors((current) => applySaveOutcome(current, fieldId, { kind: "ok" }));
      } catch (error: unknown) {
        const result = refusalFromError(error);
        if (result.kind !== "validation") setRefusal(result);
        setFieldErrors((current) => applySaveOutcome(current, fieldId, saveOutcomeOf(result)));
      } finally {
        setPending((n) => n - 1);
      }
    });
    chain.current = run;
    await run;
  }, [caseSessionId]);

  const total = state ? draftCount(state.fields.filter((row) => row.draft != null).length, state.lab_drafts.length) : 0;
  const saveState: SaveState = saveStateOf(pending, fieldErrors);
  const buttonInput = {
    draftCount: total,
    saveState,
    mappingSettled: state?.mapping_settled === true,
    posting,
  };

  // Every POST goes through mayPost with an explicit press: update() and Retry are the only callers.
  const post = useCallback(async () => {
    if (!caseSessionId || !state) return;
    if (!mayPost({ ...buttonInput, pressed: true, lastRefusal: refusal })) return;
    setPosting(true);
    setRefusal(null);
    try {
      const result = await postUpdateReport(caseSessionId, state.rev);
      setNotSaved(result.saved === false);
      setRunDeleted(result.run_deleted === true);
      await reload();
      onUpdated?.(result);
    } catch (error: unknown) {
      setRefusal(refusalFromError(error)); // never re-sent here: only a new press posts
    } finally {
      setPosting(false);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [caseSessionId, onUpdated, reload, state, refusal, total, saveState, posting]);

  const update = useCallback(() => post(), [post]);
  const retry = useCallback(() => post(), [post]);

  const clearFieldError = useCallback((fieldId: string) => setFieldErrors((current) => clearField(current, fieldId)), []);
  const reportUnparsed = useCallback(
    (fieldId: string, text: string) => setFieldErrors((current) => commitInput(current, fieldId, text, null).blocks),
    [],
  );

  if (!caseSessionId) return null;
  const buttonEnabled = updateButtonEnabled(buttonInput);
  return {
    caseSessionId, state, saveState, fieldErrors, posting, refusal, notSaved, runDeleted, buttonEnabled, saveValue,
    draftTotal: total, clearField: clearFieldError, reportUnparsed, update, retry,
  };
}

const PatientDraftsContext = createContext<PatientDrafts | null>(null);

export function PatientDraftsProvider({ value, children }: { value: PatientDrafts | null; children: ReactNode }) {
  return createElement(PatientDraftsContext.Provider, { value }, children);
}

export function usePatientDrafts(): PatientDrafts | null {
  return useContext(PatientDraftsContext);
}
