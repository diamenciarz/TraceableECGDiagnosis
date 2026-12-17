import { useCallback, useEffect, useMemo, useRef, useState, type PointerEvent as ReactPointerEvent, type ReactElement } from "react";

import { DEFAULT_COST_LIMIT_USD } from "../../constants";
import { costLimitFromField } from "../../utils/costLimit";
import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import {
  assignPatientValues,
  clearDiagnosisRuleCache,
  fetchDiagnosisRuleCache,
  fetchPatientAssignmentCache,
  fetchSignalContext,
  fetchUploadedDocumentText,
  savePatientAssignmentCache,
  uploadedDocumentUrl,
  type PatientAssignment,
  type PatientQuoteSpan,
} from "../../services/api";
import type { PatientDocument, PatientRecord } from "../../types";
import { formatApiError } from "../../utils/apiError";
import { useFoldState } from "../../hooks/useFoldState";
import {
  documentsForDiagnose,
  patientHasSignal,
  recordForSignal,
  signalIdFromContextValue,
} from "../../utils/patientSignals";
import {
  clampUnitRatio,
  DEFAULT_DIAGNOSE_KB_RATIO,
  DEFAULT_DIAGNOSE_PICKS_RATIO,
  DEFAULT_DIAGNOSE_SIGNAL_RATIO,
  diagnosePaneRatios,
  snapColumnLayout,
  threePaneColumnTemplate,
} from "../../utils/uiPreferences";
import { documentLinkForQuoteSpan } from "../../utils/patientQuoteSpans";
import { PaneSplit } from "../PaneSplit";
import { QuoteChip } from "../QuoteChip";
import { ContextTextPreview, type ContextTextHighlight } from "../patient/ContextTextPreview";
import { Icon } from "../kit/Icon";
import { orderedPatients, PatientSignalTree } from "../patient/PatientSignalTree";
import { OpenInInspectorLink } from "../inspector/OpenInInspectorLink";

export type DiagnoseLayout = { picks: number; kb: number; signal: number };
export type DiagnoseSelection = {
  graphPath: string;
  patientId: string;
  signalId: string;
};
type DragKind = "kb" | "signal";

const QUOTE_WITHOUT_SPAN_TITLE = "No source location for this quote.";

type DiagnosePatientWindowProps = {
  open: boolean;
  patients: PatientRecord[];
  graphPath?: string;
  patientId?: string;
  signalId?: string;
  hideKb?: boolean;
  picksRatio?: number;
  kbRatio?: number;
  signalRatio?: number;
  onLayoutChange?: (next: DiagnoseLayout) => void;
  onLayoutCommit?: (next: DiagnoseLayout) => void;
  onSelectionChange?: (next: DiagnoseSelection) => void;
  onAccept: (selection: {
    graphPath: string;
    signalId: string;
    values: Record<string, string | number | boolean>;
  }) => void;
  onRuleCacheCleared?: (signalId: string) => void;
  onClose: () => void;
  inspectorRunId?: string | null;
};

function snappedLayout(layout: DiagnoseLayout, dragged: DragKind): DiagnoseLayout {
  const columns = snapColumnLayout(
    layout.kb,
    layout.signal,
    dragged === "kb" ? "left" : "right",
  );
  return { ...layout, kb: columns.left, signal: columns.right };
}

function disabledTitle(disabled: boolean, title: string, button: ReactElement) {
  if (!disabled) {
    return button;
  }
  return (
    <span className="home-screen-disabled-wrap" title={title}>
      {button}
    </span>
  );
}

function datatypeOf(datatype: string): "bool" | "number" | "string" {
  const kind = datatype.trim().toLowerCase();
  if (kind === "bool" || kind === "number") {
    return kind;
  }
  return "string";
}

export function patientValuesFromAssignments(
  rows: PatientAssignment[],
): Record<string, string | number | boolean> {
  const values: Record<string, string | number | boolean> = {};
  for (const row of rows) {
    const key = (row.subject_key || "").trim() || row.node_name;
    const value = acceptedValue(row);
    if (!key || value === null) {
      continue;
    }
    values[key] = value;
  }
  return values;
}

function DocumentPreview({
  document,
  text,
  format,
  highlight,
  showPdfAsText,
}: {
  document: PatientDocument;
  text: string;
  format?: string | null;
  highlight?: ContextTextHighlight | null;
  showPdfAsText?: boolean;
}) {
  if (document.media === "pdf" && !showPdfAsText) {
    const href = uploadedDocumentUrl(document.link);
    return (
      <object
        className="patient-document-preview is-pdf"
        data={href}
        type="application/pdf"
        data-testid="diagnose-document-preview"
        aria-label={document.name}
      >
        <iframe title={document.name} src={href} />
      </object>
    );
  }
  return (
    <ContextTextPreview
      text={text}
      format={format || document.original_format}
      testId="diagnose-document-preview"
      highlight={highlight}
    />
  );
}

function acceptedValue(row: PatientAssignment): string | number | boolean | null {
  const kind = datatypeOf(row.datatype);
  if (kind === "bool") {
    return row.value === true || row.value === false ? row.value : null;
  }
  if (kind === "number") {
    if (typeof row.value === "number" && Number.isFinite(row.value)) {
      return Number.isInteger(row.value) ? row.value : row.value;
    }
    if (typeof row.value !== "string") {
      return null;
    }
    const text = row.value.trim().replace(/,/g, "");
    if (!text) {
      return null;
    }
    const parsed = Number(text);
    if (!Number.isFinite(parsed)) {
      return null;
    }
    return Number.isInteger(parsed) ? parsed : parsed;
  }
  if (row.value === null || row.value === undefined) {
    return null;
  }
  const text = String(row.value);
  return text.trim() ? text : null;
}

function diagnosePickerLabel(patient: PatientRecord | null, signalId: string): string {
  if (!patient) {
    return "Select patient and signal";
  }
  const record = recordForSignal(patient, signalId);
  if (!record) {
    return patient.name;
  }
  return `${patient.name} · ${record.label || record.name}`;
}

export function DiagnosePatientWindow({
  open,
  patients,
  graphPath = "",
  patientId: savedPatientId = "",
  signalId: savedSignalId = "",
  hideKb = false,
  picksRatio = DEFAULT_DIAGNOSE_PICKS_RATIO,
  kbRatio = DEFAULT_DIAGNOSE_KB_RATIO,
  signalRatio = DEFAULT_DIAGNOSE_SIGNAL_RATIO,
  onLayoutChange,
  onLayoutCommit,
  onSelectionChange,
  onAccept,
  onRuleCacheCleared,
  onClose,
  inspectorRunId = null,
}: DiagnosePatientWindowProps) {
  const [localSelection, setLocalSelection] = useState<DiagnoseSelection>({
    graphPath,
    patientId: savedPatientId,
    signalId: savedSignalId,
  });
  const controlled = Boolean(onSelectionChange);
  const patientId = controlled ? savedPatientId : localSelection.patientId;
  const signalId = controlled ? savedSignalId : localSelection.signalId;
  const [pickerOpen, setPickerOpen] = useState(false);
  const [previewLink, setPreviewLink] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState("");
  const [previewFormat, setPreviewFormat] = useState("text");
  const [previewHighlight, setPreviewHighlight] = useState<ContextTextHighlight | null>(null);
  const [previewPdfAsText, setPreviewPdfAsText] = useState(false);
  const [assignments, setAssignments] = useState<PatientAssignment[] | null>(null);
  const [hasCache, setHasCache] = useState(false);
  const [confirmOverwrite, setConfirmOverwrite] = useState(false);
  const [assigning, setAssigning] = useState(false);
  const [assignCost, setAssignCost] = useState(String(DEFAULT_COST_LIMIT_USD));
  const [loadingCache, setLoadingCache] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState("");
  const [ruleCacheIds, setRuleCacheIds] = useState<string[]>([]);
  const [ruleCacheListEpoch, setRuleCacheListEpoch] = useState(0);
  const [drag, setDrag] = useState<DragKind | null>(null);
  const [localLayout, setLocalLayout] = useState<DiagnoseLayout>({
    picks: picksRatio,
    kb: kbRatio,
    signal: signalRatio,
  });
  const loadGen = useRef(0);
  const splitRef = useRef<HTMLDivElement | null>(null);
  const dragRef = useRef<DragKind | null>(null);
  const liveRef = useRef<DiagnoseLayout>({
    picks: picksRatio,
    kb: kbRatio,
    signal: signalRatio,
  });
  const onLayoutChangeRef = useRef(onLayoutChange);
  const onLayoutCommitRef = useRef(onLayoutCommit);
  const onSelectionChangeRef = useRef(onSelectionChange);
  const selectionRef = useRef<DiagnoseSelection>({ graphPath, patientId, signalId });
  onLayoutChangeRef.current = onLayoutChange;
  onLayoutCommitRef.current = onLayoutCommit;
  onSelectionChangeRef.current = onSelectionChange;
  selectionRef.current = { graphPath, patientId, signalId };
  const layoutFromProps: DiagnoseLayout = onLayoutChange
    ? { picks: picksRatio, kb: kbRatio, signal: signalRatio }
    : localLayout;
  if (!dragRef.current) {
    liveRef.current = layoutFromProps;
  }
  const layout = drag ? liveRef.current : layoutFromProps;
  const columns = diagnosePaneRatios(layout);
  const onRuleCacheClearedRef = useRef(onRuleCacheCleared);
  const ruleCacheRequest = useRef(0);
  onRuleCacheClearedRef.current = onRuleCacheCleared;
  const clearRuleCacheFor = useCallback((id: string) => {
    if (!graphPath || !patientId) {
      return;
    }
    ruleCacheRequest.current += 1;
    void clearDiagnosisRuleCache({ graphPath, patientId, signalId: id })
      .then(() => {
        setRuleCacheIds((current) => current.filter((item) => item !== id));
        onRuleCacheClearedRef.current?.(id);
      })
      .catch((clearError: unknown) => setError(formatApiError(clearError)));
  }, [graphPath, patientId]);
  const ruleCacheSignalIds = useMemo(() => new Set(ruleCacheIds), [ruleCacheIds]);
  const pickerPatients = useMemo(() => orderedPatients(patients), [patients]);
  const {
    isOpen: isPickerPatientOpen,
    toggle: togglePickerPatientFold,
    foldAll: foldAllPickerPatients,
    unfoldAll: unfoldAllPickerPatients,
    setOpenIds: setPickerOpenPatients,
  } = useFoldState(() => (patientId ? [patientId] : []));
  const patient = patients.find((item) => item.id === patientId) ?? null;
  const contextDocuments = useMemo(
    () => documentsForDiagnose(patient, signalId),
    [patient, signalId],
  );
  const previewDocument = contextDocuments.find((item) => item.link === previewLink) ?? null;
  const previewSignalId = previewDocument ? signalIdFromContextValue(previewDocument.link) : null;

  useEscapeToClose(open && !pickerOpen && !confirmOverwrite, onClose);
  useEscapeToClose(open && pickerOpen, () => setPickerOpen(false));
  useEscapeToClose(open && confirmOverwrite, () => setConfirmOverwrite(false));

  function commitSelection(next: DiagnoseSelection) {
    const current = selectionRef.current;
    if (
      next.graphPath === current.graphPath
      && next.patientId === current.patientId
      && next.signalId === current.signalId
    ) {
      return;
    }
    if (onSelectionChangeRef.current) {
      onSelectionChangeRef.current(next);
    } else {
      setLocalSelection(next);
    }
  }

  useEffect(() => {
    if (!open) {
      setPickerOpen(false);
    }
  }, [open]);

  useEffect(() => {
    if (!pickerOpen || !patientId) {
      return;
    }
    setPickerOpenPatients((current) => {
      if (current.has(patientId)) {
        return current;
      }
      const next = new Set(current);
      next.add(patientId);
      return next;
    });
  }, [patientId, pickerOpen, setPickerOpenPatients]);

  useEffect(() => {
    if (!open || !graphPath || !patientId) {
      setRuleCacheIds([]);
      return;
    }
    const request = ruleCacheRequest.current + 1;
    ruleCacheRequest.current = request;
    let cancelled = false;
    fetchDiagnosisRuleCache({ graphPath, patientId })
      .then((ids) => {
        if (!cancelled && ruleCacheRequest.current === request) {
          setRuleCacheIds(ids);
        }
      })
      .catch(() => {
        if (!cancelled && ruleCacheRequest.current === request) {
          setRuleCacheIds([]);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open, graphPath, patientId, ruleCacheListEpoch]);

  useEffect(() => {
    let nextPatient = patientId;
    let nextSignal = signalId;
    if (patients.length > 0 && patientId && !patients.some((item) => item.id === patientId)) {
      nextPatient = "";
      nextSignal = "";
    } else {
      const currentPatient = patients.find((item) => item.id === nextPatient) ?? null;
      if (currentPatient && nextSignal && !patientHasSignal(currentPatient, nextSignal)) {
        nextSignal = "";
      }
    }
    if (nextPatient !== patientId || nextSignal !== signalId) {
      commitSelection({ graphPath, patientId: nextPatient, signalId: nextSignal });
      clearResults();
    }
  }, [graphPath, patientId, patients, signalId]);

  useEffect(() => {
    if (!open || !graphPath || !patientId || !signalId) {
      loadGen.current += 1;
      setLoadingCache(false);
      setConfirmOverwrite(false);
      return;
    }
    const gen = ++loadGen.current;
    setError("");
    setAssignments(null);
    setHasCache(false);
    setConfirmOverwrite(false);
    setLoadingCache(true);
    void fetchPatientAssignmentCache({ graphPath, patientId, signalId })
      .then((cached) => {
        if (gen !== loadGen.current) {
          return;
        }
        if (cached) {
          setAssignments(cached.assignments ?? []);
          setHasCache(true);
        } else {
          setAssignments(null);
          setHasCache(false);
        }
      })
      .catch((loadError: unknown) => {
        if (gen !== loadGen.current) {
          return;
        }
        setAssignments(null);
        setHasCache(false);
        setError(formatApiError(loadError));
      })
      .finally(() => {
        if (gen === loadGen.current) {
          setLoadingCache(false);
        }
      });
  }, [open, graphPath, patientId, signalId]);

  useEffect(() => {
    if (!previewDocument) {
      return;
    }
    if (previewDocument.media === "pdf" && !previewPdfAsText) {
      return;
    }
    let cancelled = false;
    const contextId = signalIdFromContextValue(previewDocument.link);
    if (!contextId) {
      setPreviewFormat(previewDocument.original_format || "text");
    }
    const load = contextId && patientId
      ? fetchSignalContext(patientId, contextId).then((result) => ({
          text: result.text,
          format: result.original_format || "text",
        }))
      : fetchUploadedDocumentText(previewDocument.text_link || previewDocument.link).then((text) => ({
          text,
          format: previewDocument.original_format || "text",
        }));
    void load
      .then((result) => {
        if (!cancelled) {
          setPreviewText(result.text);
          setPreviewFormat(result.format);
        }
      })
      .catch((loadError: unknown) => {
        if (!cancelled) {
          setPreviewText(formatApiError(loadError));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [previewDocument, patientId, previewPdfAsText]);

  function clearResults() {
    setAssignments(null);
    setHasCache(false);
    setConfirmOverwrite(false);
    setError("");
  }

  function selectPatient(nextId: string) {
    if (nextId === patientId) {
      return;
    }
    const nextPatient = patients.find((item) => item.id === nextId) ?? null;
    const keepSignal = patientHasSignal(nextPatient, signalId);
    commitSelection({
      graphPath,
      patientId: nextId,
      signalId: keepSignal ? signalId : "",
    });
    setPreviewLink(null);
    setPreviewText("");
    clearPreviewHighlight();
    clearResults();
    setPickerOpenPatients((current) => {
      if (current.has(nextId)) {
        return current;
      }
      const next = new Set(current);
      next.add(nextId);
      return next;
    });
  }

  function selectPickerSignal(nextPatientId: string, nextSignalId: string) {
    if (nextPatientId === patientId && nextSignalId === signalId) {
      setPickerOpen(false);
      return;
    }
    const openContext = signalIdFromContextValue(previewLink ?? "");
    if (openContext && openContext !== nextSignalId) {
      setPreviewLink(null);
      setPreviewText("");
      clearPreviewHighlight();
    }
    commitSelection({ graphPath, patientId: nextPatientId, signalId: nextSignalId });
    clearResults();
    setPickerOpen(false);
  }

  function clearPreviewHighlight() {
    setPreviewHighlight(null);
    setPreviewPdfAsText(false);
  }

  function openQuoteEvidence(quote: string, span: PatientQuoteSpan | undefined) {
    if (!span?.doc_id?.trim()) {
      return;
    }
    const link = documentLinkForQuoteSpan(contextDocuments, String(span.doc_id ?? ""));
    if (!link) {
      return;
    }
    const document = contextDocuments.find((item) => item.link === link) ?? null;
    setPreviewLink(link);
    setPreviewText("");
    setPreviewHighlight({ quote, span });
    setPreviewPdfAsText(document?.media === "pdf");
  }

  function toggleDocument(link: string) {
    if (previewLink === link) {
      setPreviewLink(null);
      setPreviewText("");
      clearPreviewHighlight();
      return;
    }
    setPreviewLink(link);
    setPreviewText("");
    clearPreviewHighlight();
  }

  function requestAssign() {
    if (!graphPath || !patientId || !signalId || assigning || loadingCache) {
      return;
    }
    if (hasCache || assignments !== null) {
      setConfirmOverwrite(true);
      return;
    }
    void runAssign();
  }

  async function runAssign() {
    if (!graphPath || !patientId || !signalId || assigning) {
      return;
    }
    loadGen.current += 1;
    setConfirmOverwrite(false);
    setLoadingCache(false);
    setAssigning(true);
    setError("");
    try {
      const response = await assignPatientValues({
        graphPath,
        patientId,
        signalId,
        costLimitUsd: costLimitFromField(assignCost, DEFAULT_COST_LIMIT_USD),
      });
      setAssignments(response.assignments ?? []);
      setHasCache(true);
      setRuleCacheListEpoch((current) => current + 1);
    } catch (assignError: unknown) {
      setAssignments(null);
      setHasCache(false);
      setError(formatApiError(assignError));
    } finally {
      setAssigning(false);
    }
  }

  function updateValue(nodeName: string, value: PatientAssignment["value"]) {
    setAssignments((current) => (
      current?.map((row) => (
        row.node_name === nodeName ? { ...row, value, quotes: [], spans: [] } : row
      )) ?? current
    ));
  }

  const publishLayout = useCallback((next: DiagnoseLayout) => {
    liveRef.current = next;
    if (onLayoutChangeRef.current) {
      onLayoutChangeRef.current(next);
    } else {
      setLocalLayout(next);
    }
  }, []);

  const applyDrag = useCallback((clientX: number) => {
    const kind = dragRef.current;
    if (!kind) {
      return;
    }
    const bounds = splitRef.current?.getBoundingClientRect();
    if (!bounds || bounds.width <= 0) {
      return;
    }
    const ratio = (clientX - bounds.left) / bounds.width;
    const live = liveRef.current;
    const next = kind === "kb"
      ? {
        ...live,
        kb: clampUnitRatio(Math.min(ratio, 1 - live.signal)),
      }
      : {
        ...live,
        signal: clampUnitRatio(Math.min(1 - ratio, 1 - live.kb)),
      };
    publishLayout(next);
  }, [publishLayout]);

  useEffect(() => {
    if (!drag) {
      return;
    }
    function handleMove(event: PointerEvent) {
      event.preventDefault();
      applyDrag(event.clientX);
    }
    function handleUp() {
      const kind = dragRef.current;
      dragRef.current = null;
      setDrag(null);
      if (!kind) {
        return;
      }
      const snapped = snappedLayout(liveRef.current, kind);
      publishLayout(snapped);
      onLayoutCommitRef.current?.(snapped);
    }
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applyDrag, drag, publishLayout]);

  function startDrag(kind: DragKind, event: ReactPointerEvent<HTMLButtonElement>) {
    event.preventDefault();
    event.stopPropagation();
    dragRef.current = kind;
    liveRef.current = layout;
    setDrag(kind);
    applyDrag(event.clientX);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }

  async function accept() {
    if (confirmOverwrite || pickerOpen || !assignments || !graphPath || !patientId || !signalId || saving) {
      return;
    }
    setSaving(true);
    setError("");
    try {
      await savePatientAssignmentCache({
        graphPath,
        patientId,
        signalId,
        assignments,
      });
      setHasCache(true);
      onAccept({
        graphPath,
        signalId,
        values: patientValuesFromAssignments(assignments),
      });
    } catch (saveError: unknown) {
      setError(formatApiError(saveError));
    } finally {
      setSaving(false);
    }
  }

  if (!open) {
    return null;
  }

  const ready = Boolean(graphPath && patientId && signalId);
  const busy = assigning || loadingCache || saving;
  const extractDisabled = !ready || assigning || loadingCache;
  const acceptDisabled = assignments === null || !ready || busy;
  const contextCollapsed = columns.kb <= 0;
  const previewCollapsed = columns.kb + columns.signal >= 0.999;
  const resultsCollapsed = columns.signal <= 0;
  const extractTitle = ready ? "Please wait." : (
    graphPath ? "Select a patient and a signal." : "Publish an active knowledge base first."
  );
  const acceptTitle = assignments === null ? "Extract Context from Documents first." : "Please wait.";

  return (
    <div
      className={`home-screen${drag ? " is-dragging is-dragging-ew" : ""}`}
      role="dialog"
      aria-modal="true"
      aria-labelledby="diagnose-patient-title"
      data-testid="diagnose-patient-window"
    >
      <form
        className="diagnose-patient-body"
        data-testid="diagnose-patient-form"
        onSubmit={(event) => {
          event.preventDefault();
          void accept();
        }}
      >
        <header className="home-screen-header">
          <div className="diagnose-patient-header">
            <h2 id="diagnose-patient-title">Diagnose Patient</h2>
            <OpenInInspectorLink runId={inspectorRunId} />
            {disabledTitle(
              acceptDisabled,
              acceptTitle,
              <button
                type="submit"
                className="kb-run-btn is-start"
                data-testid="diagnose-accept"
                disabled={acceptDisabled}
                title="Accept"
              >
                {saving ? "Saving…" : "Accept"}
              </button>,
            )}
            <button type="button" title="Close" onClick={onClose}>Close</button>
          </div>
        </header>
        <div
          className="diagnose-patient-split"
          ref={splitRef}
          style={{ gridTemplateColumns: threePaneColumnTemplate(columns.kb, columns.signal) }}
        >
          <section
            className={`patient-context-pane${contextCollapsed ? " is-collapsed" : ""}`}
            aria-label="Context"
          >
            {!contextCollapsed ? <>
              <button
                type="button"
                className="signal-open-button"
                data-testid="diagnose-open-picker"
                title="Choose a patient and signal"
                onClick={() => setPickerOpen(true)}
              >
                {diagnosePickerLabel(patient, signalId)}
              </button>
              <p className="diagnose-patient-note" data-testid="diagnose-active-kb">
                {graphPath || "No active knowledge base"}
              </p>
              <h3>Context documents</h3>
              {!patient ? (
                <p className="diagnose-patient-note">Select a patient.</p>
              ) : contextDocuments.length === 0 ? (
                <p className="diagnose-patient-note">No context documents</p>
              ) : (
                <div className="diagnose-choice-list">
                  {contextDocuments.map((document) => {
                    const selected = previewLink === document.link;
                    return (
                      <button
                        key={document.link}
                        type="button"
                        className={`patient-document-name ${selected ? "is-selected" : ""}`}
                        aria-pressed={selected}
                        aria-expanded={selected}
                        data-testid={`diagnose-document-${document.name}`}
                        title={document.name}
                        onClick={() => toggleDocument(document.link)}
                      >
                        {document.name}
                      </button>
                    );
                  })}
                </div>
              )}
            </> : null}
          </section>
          <PaneSplit
            axis="vertical"
            label="Resize context pane"
            valueNow={Math.round(columns.kb * 100)}
            testId="diagnose-context-split"
            dragging={drag === "kb"}
            onPointerDown={(event) => startDrag("kb", event)}
            onPointerUp={() => undefined}
          />
          <section
            className={`patient-context-pane is-viewer${previewCollapsed ? " is-collapsed" : ""}`}
            aria-label="Chosen context"
          >
            {!previewCollapsed ? (
              previewDocument ? (
                <DocumentPreview
                  document={previewDocument}
                  text={previewText}
                  format={previewSignalId ? previewFormat : previewDocument.original_format}
                  highlight={previewHighlight}
                  showPdfAsText={previewPdfAsText}
                />
              ) : (
                <p className="diagnose-patient-note">Choose a context document.</p>
              )
            ) : null}
          </section>
          <PaneSplit
            axis="vertical"
            label="Resize results pane"
            valueNow={Math.round((1 - columns.signal) * 100)}
            testId="diagnose-results-split"
            dragging={drag === "signal"}
            onPointerDown={(event) => startDrag("signal", event)}
            onPointerUp={() => undefined}
          />
          <div
            className={`diagnose-patient-results${resultsCollapsed ? " is-collapsed" : ""}`}
            aria-label="Results"
          >
            {!resultsCollapsed ? (
              <>
                <div className="diagnose-patient-results-toolbar">
                  {error ? <p className="diagnose-patient-error" data-testid="diagnose-patient-error">{error}</p> : null}
                  <label className="home-llm-field">
                    Cost limit ($)
                    <input
                      data-testid="diagnose-assign-cost"
                      inputMode="decimal"
                      value={assignCost}
                      onChange={(event) => setAssignCost(event.target.value)}
                    />
                  </label>
                  {disabledTitle(
                    extractDisabled,
                    extractTitle,
                    <button
                      type="button"
                      className="signal-open-button"
                      data-testid="diagnose-assign"
                      disabled={extractDisabled}
                      title="Extract Context from Documents"
                      onClick={() => requestAssign()}
                    >
                      {assigning ? "Extracting…" : "Extract Context from Documents"}
                    </button>,
                  )}
                </div>
                <div className="diagnose-patient-results-list">
                  {assignments === null ? (
                    <p className="diagnose-patient-note" data-testid="diagnose-extract-hint">
                      Extract Context from Documents reads the context documents and fills the Patient nodes.
                    </p>
                  ) : assignments.length === 0 ? (
                    <p className="diagnose-patient-note" data-testid="diagnose-assignment-empty">This knowledge base has no Patient values to assign.</p>
                  ) : (
                    <div className="diagnose-assignment-list">
                      {assignments.map((row) => {
                        const kind = datatypeOf(row.datatype);
                        return (
                          <div key={row.node_name} className="diagnose-assignment" data-testid={`diagnose-assignment-${row.node_name}`}>
                            <div className="diagnose-assignment-copy">
                              <strong>{row.label || row.node_name}</strong>
                              <span>{kind}</span>
                              {row.description ? <p>{row.description}</p> : null}
                              {(row.quotes ?? []).length > 0 ? (
                                <ul className="diagnose-assignment-evidence">
                                  {(row.quotes ?? []).map((quote, index) => {
                                    const span = row.spans?.[index];
                                    const clickable = Boolean(span?.doc_id?.trim());
                                    return (
                                      <li key={`${index}-${quote}`}>
                                        <QuoteChip
                                          clickable={clickable}
                                          title={clickable ? quote : QUOTE_WITHOUT_SPAN_TITLE}
                                          data-testid={`diagnose-quote-chip-${row.node_name}-${index}`}
                                          onClick={clickable ? () => openQuoteEvidence(quote, span) : undefined}
                                        >
                                          <span className="node-history-quote-item">
                                            <span className="node-history-quote-bullet" aria-hidden="true">•</span>
                                            <span>{quote}</span>
                                          </span>
                                        </QuoteChip>
                                      </li>
                                    );
                                  })}
                                </ul>
                              ) : null}
                            </div>
                            {kind === "bool" ? (
                              <select
                                data-testid={`diagnose-value-${row.node_name}`}
                                aria-label={`${row.label || row.node_name} value`}
                                title={`${row.label || row.node_name} value`}
                                value={row.value === true ? "true" : row.value === false ? "false" : ""}
                                onChange={(event) => {
                                  const next = event.target.value;
                                  updateValue(row.node_name, next === "true" ? true : next === "false" ? false : null);
                                }}
                              >
                                <option value="">unavailable</option>
                                <option value="true">true</option>
                                <option value="false">false</option>
                              </select>
                            ) : (
                              <input
                                type="text"
                                inputMode={kind === "number" ? "decimal" : "text"}
                                data-testid={`diagnose-value-${row.node_name}`}
                                aria-label={`${row.label || row.node_name} value`}
                                title={`${row.label || row.node_name} value`}
                                value={row.value === null || row.value === undefined ? "" : String(row.value)}
                                onChange={(event) => {
                                  updateValue(row.node_name, event.target.value === "" ? null : event.target.value);
                                }}
                              />
                            )}
                          </div>
                        );
                      })}
                    </div>
                  )}
                </div>
              </>
            ) : null}
          </div>
        </div>
      </form>
      {pickerOpen ? (
        <div
          className="signal-settings-backdrop"
          role="presentation"
          data-testid="diagnose-picker-backdrop"
          onClick={() => setPickerOpen(false)}
        >
          <div
            className="signal-browser-dialog"
            role="dialog"
            aria-labelledby="diagnose-picker-title"
            aria-modal="true"
            data-testid="diagnose-picker-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="signal-settings-modal-header">
              <h2 id="diagnose-picker-title">Select patient and signal</h2>
              <button
                type="button"
                className="signal-settings-close"
                aria-label="Close patient and signal picker"
                title="Close"
                onClick={() => setPickerOpen(false)}
              >
                ×
              </button>
            </div>
            <div className="diagnose-picker-body">
              <PatientSignalTree
                patients={patients}
                selectedPatientId={patientId}
                selectedSignalId={signalId}
                isPatientOpen={isPickerPatientOpen}
                onTogglePatientFold={(id, shiftKey) => {
                  togglePickerPatientFold(id, { recursive: shiftKey });
                }}
                onFoldAll={foldAllPickerPatients}
                onUnfoldAll={() => unfoldAllPickerPatients(pickerPatients.map((item) => item.id))}
                readOnly
                showHeading
                foldAllTestId="diagnose-picker-fold-all"
                unfoldAllTestId="diagnose-picker-unfold-all"
                onSelectPatient={selectPatient}
                onSelectSignal={selectPickerSignal}
                renderActions={(target) => {
                  if (
                    target.scope !== "signal"
                    || hideKb
                    || !graphPath
                    || !target.signalId
                    || !ruleCacheSignalIds.has(target.signalId)
                  ) {
                    return null;
                  }
                  const actionSignalId = target.signalId;
                  return (
                    <div className="source-extractor-version-actions">
                      <button
                        type="button"
                        className="source-extractor-icon-btn"
                        data-testid={`diagnose-clear-rule-cache-${actionSignalId}`}
                        aria-label="Clear rule cache"
                        title="Clear rule cache"
                        onClick={(event) => {
                          event.stopPropagation();
                          clearRuleCacheFor(actionSignalId);
                        }}
                      >
                        <Icon name="broom" label="Clear rule cache" showLabel={false} />
                      </button>
                    </div>
                  );
                }}
              />
            </div>
          </div>
        </div>
      ) : null}
      {confirmOverwrite ? (
        <div
          className="extractor-modal"
          role="presentation"
          data-testid="diagnose-overwrite-confirm"
          onClick={() => setConfirmOverwrite(false)}
        >
          <div
            className="extractor-modal-card"
            role="dialog"
            aria-labelledby="diagnose-overwrite-title"
            onClick={(event) => event.stopPropagation()}
          >
            <h3 id="diagnose-overwrite-title">Overwrite extracted values?</h3>
            <p>
              Extracting context again overwrites the Patient values for this knowledge base, patient, and signal.
            </p>
            <div className="extractor-modal-actions">
              <button
                type="button"
                data-testid="diagnose-overwrite-cancel"
                title="Cancel"
                onClick={() => setConfirmOverwrite(false)}
              >
                Cancel
              </button>
              <button
                type="button"
                data-testid="diagnose-overwrite-confirm-button"
                title="Overwrite"
                onClick={() => void runAssign()}
              >
                Overwrite
              </button>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  );
}
