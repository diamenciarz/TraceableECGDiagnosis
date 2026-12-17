import { useCallback, useEffect, useMemo, useRef, useState, type ChangeEvent, type PointerEvent as ReactPointerEvent, type ReactElement } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import {
  createPatient,
  deletePatient,
  deletePatientDocument,
  deletePatientSignal,
  deleteSignalContext,
  fetchSignalAnnotations,
  fetchSignalContext,
  fetchUploadedDocumentText,
  renamePatient,
  renamePatientDocument,
  renamePatientSignal,
  resetPatientDocumentText,
  resetSignalContextText,
  savePatientDocumentText,
  saveSignalContextText,
  uploadedDocumentUrl,
  uploadPatientDocuments,
  uploadSignalContext,
} from "../../services/api";
import type { AnnotationsResponse, PatientRecord } from "../../types";
import { formatApiError } from "../../utils/apiError";
import {
  isUploadedPatientSignal,
  recordForSignal,
  signalAnnotationsValue,
  signalContextValue,
  signalIdFromAnnotationsValue,
  signalIdFromContextValue,
} from "../../utils/patientSignals";
import { useFoldState } from "../../hooks/useFoldState";
import { Icon } from "../kit/Icon";
import { PatientSignalTree } from "./PatientSignalTree";
import { orderedPatients } from "../../utils/orderedPatients";
import {
  clampUnitRatio,
  snapColumnLayout,
  threePaneColumnTemplate,
} from "../../utils/uiPreferences";
import { PaneSplit } from "../PaneSplit";
import { AnnotationEditor } from "./AnnotationEditor";
import { AnnotationSummary } from "./AnnotationSummary";
import { ContextDocumentEditor } from "./ContextDocumentEditor";
import { ContextTextPreview } from "./ContextTextPreview";

type PatientLayout = { list: number; docs: number };
type DragKind = "list" | "docs";
type ItemTarget = "patient" | "signal" | "document" | "signal-context";
type ItemDialog =
  | { kind: "rename"; target: ItemTarget; id: string; name: string; label: string; patientId: string }
  | { kind: "delete"; target: ItemTarget; id: string; name: string; patientId: string }
  | { kind: "add-patient"; name: string };
type DocumentsDialog =
  | { kind: "patient"; patientId: string }
  | { kind: "signal"; patientId: string; signalId: string; signalName: string };
type PendingDocumentFile = { file: File; error?: string };
type PreviewTarget =
  | { kind: "document"; patientId: string; link: string }
  | { kind: "signal-context"; patientId: string; signalId: string }
  | { kind: "annotations"; patientId: string; signalId: string };

type PatientContextWindowProps = {
  open: boolean;
  patients: PatientRecord[];
  selectedSignalId: string;
  listRatio: number;
  docsRatio: number;
  onLayoutChange: (next: PatientLayout) => void;
  onLayoutCommit: (next: PatientLayout) => void;
  onSelectSignal: (signalId: string) => void;
  onUploadSignal: (patientId: string, files: File[], contextFile?: File) => void | Promise<void>;
  onRefresh: () => void | Promise<void>;
  onAnnotationsSaved?: () => void;
  onClose: () => void;
};

function ownerId(patients: PatientRecord[], signalId: string): string {
  const owner = patients.find((patient) => (
    patient.datasets.some((dataset) => dataset.records.some((record) => record.signal_id === signalId))
  ));
  if (owner) {
    return owner.id;
  }
  return patients[0]?.id ?? "";
}

function slugSignalName(raw: string): string {
  return raw.trim().replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[._-]+|[._-]+$/g, "");
}

function fileIdentity(file: File): string {
  return `${file.name}\0${file.size}\0${file.lastModified}`;
}

function mergeDocumentFiles(existing: PendingDocumentFile[], incoming: File[]): PendingDocumentFile[] {
  const seen = new Set(existing.map((entry) => fileIdentity(entry.file)));
  const next = [...existing];
  for (const file of incoming) {
    const key = fileIdentity(file);
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    next.push({ file });
  }
  return next;
}

function snappedLayout(list: number, docs: number, dragged: DragKind): PatientLayout {
  const columns = snapColumnLayout(list, docs, dragged === "list" ? "left" : "right");
  return { list: columns.left, docs: columns.right };
}
function disabledTitle(disabled: boolean, title: string, button: ReactElement) {
  if (!disabled) {
    return button;
  }
  return (
    <span className="patient-context-disabled-wrap" title={title}>
      {button}
    </span>
  );
}

export function PatientContextWindow({
  open,
  patients,
  selectedSignalId,
  listRatio,
  docsRatio,
  onLayoutChange,
  onLayoutCommit,
  onSelectSignal,
  onUploadSignal,
  onRefresh,
  onAnnotationsSaved,
  onClose,
}: PatientContextWindowProps) {
  const ordered = useMemo(() => orderedPatients(patients), [patients]);
  const [selectedId, setSelectedId] = useState(() => ownerId(ordered, selectedSignalId));
  const [selectedTreeSignalId, setSelectedTreeSignalId] = useState(selectedSignalId);
  const {
    isOpen: isPatientOpen,
    toggle: togglePatientFold,
    foldAll,
    unfoldAll,
    setOpenIds: setExpandedIds,
  } = useFoldState(() => {
    const owner = ownerId(ordered, selectedSignalId);
    return owner ? [owner] : [];
  });
  const [dialog, setDialog] = useState<ItemDialog | null>(null);
  const [error, setError] = useState("");
  const [busy, setBusy] = useState(false);
  const [previewLink, setPreviewLink] = useState<string | null>(null);
  const [previewText, setPreviewText] = useState("");
  const [previewError, setPreviewError] = useState("");
  const [signalFormat, setSignalFormat] = useState("text");
  const [editing, setEditing] = useState(false);
  const [draft, setDraft] = useState("");
  const [savedText, setSavedText] = useState("");
  const [drag, setDrag] = useState<DragKind | null>(null);
  const [uploadDialogOpen, setUploadDialogOpen] = useState(false);
  const [uploadPatientId, setUploadPatientId] = useState("");
  const [signalFiles, setSignalFiles] = useState<File[]>([]);
  const [labelFiles, setLabelFiles] = useState<File[]>([]);
  const [contextFile, setContextFile] = useState<File | null>(null);
  const [documentsDialog, setDocumentsDialog] = useState<DocumentsDialog | null>(null);
  const [pendingDocumentFiles, setPendingDocumentFiles] = useState<PendingDocumentFile[]>([]);
  const [documentsUploading, setDocumentsUploading] = useState(false);
  const [annotations, setAnnotations] = useState<AnnotationsResponse | null>(null);
  const bodyRef = useRef<HTMLDivElement | null>(null);
  const documentsFileRef = useRef<HTMLInputElement | null>(null);
  const dragRef = useRef<DragKind | null>(null);
  const liveRef = useRef<PatientLayout>({ list: listRatio, docs: docsRatio });
  const onLayoutChangeRef = useRef(onLayoutChange);
  const onLayoutCommitRef = useRef(onLayoutCommit);
  onLayoutChangeRef.current = onLayoutChange;
  onLayoutCommitRef.current = onLayoutCommit;
  if (!dragRef.current) {
    liveRef.current = { list: listRatio, docs: docsRatio };
  }

  const selected = ordered.find((patient) => patient.id === selectedId) ?? null;
  const uploadPatient = ordered.find((patient) => patient.id === uploadPatientId) ?? null;
  const selectedRecord = recordForSignal(selected, selectedTreeSignalId);
  const preview = selected?.documents.find((document) => document.link === previewLink) ?? null;
  const editorRef = useRef<HTMLTextAreaElement | null>(null);
  const editingRef = useRef(false);
  const draftRef = useRef("");
  const savedTextRef = useRef("");
  const savingRef = useRef(false);
  const onRefreshRef = useRef(onRefresh);
  const targetRef = useRef<PreviewTarget | null>(null);
  const contextSignalId = signalIdFromContextValue(previewLink ?? "");
  const annotationsSignalId = signalIdFromAnnotationsValue(previewLink ?? "");
  editingRef.current = editing;
  draftRef.current = draft;
  savedTextRef.current = savedText;
  onRefreshRef.current = onRefresh;
  if (selected && contextSignalId) {
    targetRef.current = { kind: "signal-context", patientId: selected.id, signalId: contextSignalId };
  } else if (selected && annotationsSignalId) {
    targetRef.current = { kind: "annotations", patientId: selected.id, signalId: annotationsSignalId };
  } else if (selected && preview && preview.source === "patient") {
    targetRef.current = { kind: "document", patientId: selected.id, link: preview.link };
  } else {
    targetRef.current = null;
  }
  const canEditPreview = Boolean(contextSignalId) || preview?.source === "patient";
  const annotationsLink = selectedRecord?.signal_id
    ? signalAnnotationsValue(selectedRecord.signal_id)
    : null;
  const signalContextLink = selectedRecord?.has_context && selectedRecord.signal_id
    ? signalContextValue(selectedRecord.signal_id)
    : null;

  useEscapeToClose(open, onClose);
  useEscapeToClose(open && uploadDialogOpen, () => {
    setUploadDialogOpen(false);
    setUploadPatientId("");
    setSignalFiles([]);
    setLabelFiles([]);
    setContextFile(null);
  });
  useEscapeToClose(open && documentsDialog !== null && !documentsUploading, () => {
    setDocumentsDialog(null);
    setPendingDocumentFiles([]);
  });
  useEscapeToClose(open && dialog !== null, () => setDialog(null));

  useEffect(() => {
    if (!open) {
      setSelectedId("");
      setSelectedTreeSignalId("");
      setExpandedIds(new Set());
      setError("");
      setPreviewLink(null);
      setEditing(false);
      setUploadDialogOpen(false);
      setUploadPatientId("");
      setSignalFiles([]);
      setLabelFiles([]);
      setContextFile(null);
      setDocumentsDialog(null);
      setPendingDocumentFiles([]);
      setDocumentsUploading(false);
      setDialog(null);
      return;
    }
    setSelectedId((current) => {
      if (current && ordered.some((patient) => patient.id === current)) {
        return current;
      }
      return ownerId(ordered, selectedSignalId);
    });
    setSelectedTreeSignalId((current) => {
      const stillPresent = (signalId: string) => ordered.some((patient) => (
        patient.datasets.some((dataset) => dataset.records.some((record) => record.signal_id === signalId))
      ));
      if (current && stillPresent(current)) {
        return current;
      }
      return selectedSignalId && stillPresent(selectedSignalId) ? selectedSignalId : "";
    });
    setExpandedIds((current) => {
      const valid = new Set(ordered.map((patient) => patient.id));
      const next = new Set([...current].filter((id) => valid.has(id)));
      if (next.size === 0) {
        const owner = ownerId(ordered, selectedSignalId);
        if (owner) {
          next.add(owner);
        }
      }
      return next;
    });
  }, [open, ordered, selectedSignalId]);

  useEffect(() => {
    setPreviewLink(null);
    setEditing(false);
  }, [selected?.id]);

  const saveIfDirty = useCallback(async (): Promise<boolean> => {
    if (!editingRef.current || draftRef.current === savedTextRef.current) {
      return true;
    }
    const target = targetRef.current;
    if (!target || savingRef.current) {
      return false;
    }
    savingRef.current = true;
    setBusy(true);
    setError("");
    try {
      if (target.kind !== "signal-context" && target.kind !== "document") {
        return true;
      }
      const result = target.kind === "signal-context"
        ? await saveSignalContextText(target.patientId, target.signalId, draftRef.current)
        : await savePatientDocumentText(target.patientId, target.link, draftRef.current);
      draftRef.current = result.text;
      savedTextRef.current = result.text;
      setDraft(result.text);
      setSavedText(result.text);
      setPreviewText(result.text);
      await onRefreshRef.current();
      return true;
    } catch (saveError: unknown) {
      setError(formatApiError(saveError));
      return false;
    } finally {
      savingRef.current = false;
      setBusy(false);
    }
  }, []);

  const revertDocument = useCallback(async () => {
    const target = targetRef.current;
    if (!target || savingRef.current) {
      return;
    }
    savingRef.current = true;
    setBusy(true);
    setError("");
    try {
      if (target.kind !== "signal-context" && target.kind !== "document") {
        return;
      }
      const result = target.kind === "signal-context"
        ? await resetSignalContextText(target.patientId, target.signalId)
        : await resetPatientDocumentText(target.patientId, target.link);
      draftRef.current = result.text;
      savedTextRef.current = result.text;
      setDraft(result.text);
      setSavedText(result.text);
      setPreviewText(result.text);
      await onRefreshRef.current();
    } catch (revertError: unknown) {
      setError(formatApiError(revertError));
    } finally {
      savingRef.current = false;
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    const link = preview?.text_link || preview?.link || "";
    if (!link && !contextSignalId) {
      setPreviewText("");
      setDraft("");
      setSavedText("");
      setPreviewError("");
      draftRef.current = "";
      savedTextRef.current = "";
      return;
    }
    let cancelled = false;
    setPreviewText("");
    setDraft("");
    setSavedText("");
    setPreviewError("");
    draftRef.current = "";
    savedTextRef.current = "";
    const load = contextSignalId && selected
      ? fetchSignalContext(selected.id, contextSignalId).then((result) => ({
          text: result.text,
          format: result.original_format || "text",
        }))
      : fetchUploadedDocumentText(link).then((text) => ({ text, format: "text" }));
    load
      .then((result) => {
        if (cancelled || (editingRef.current && draftRef.current !== savedTextRef.current)) {
          return;
        }
        draftRef.current = result.text;
        savedTextRef.current = result.text;
        setPreviewText(result.text);
        setDraft(result.text);
        setSavedText(result.text);
        if (contextSignalId) {
          setSignalFormat(result.format);
        }
      })
      .catch((fetchError: unknown) => {
        if (!cancelled) {
          setPreviewError(formatApiError(fetchError));
        }
      });
    return () => {
      cancelled = true;
    };
  }, [preview?.link, preview?.text_link, contextSignalId, selected?.id]);

  useEffect(() => {
    if (!selected || !selectedTreeSignalId || !isUploadedPatientSignal(selectedTreeSignalId)) {
      setAnnotations(null);
      return;
    }
    let cancelled = false;
    fetchSignalAnnotations(selected.id, selectedTreeSignalId)
      .then((payload) => {
        if (!cancelled) {
          setAnnotations(payload);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setAnnotations(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [selected?.id, selectedTreeSignalId]);

  useEffect(() => {
    if (!open) {
      return;
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (!((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "s")) {
        return;
      }
      const editor = editorRef.current;
      if (!editor?.contains(document.activeElement)) {
        return;
      }
      event.preventDefault();
      if (draftRef.current === savedTextRef.current) {
        return;
      }
      void saveIfDirty();
    }
    window.addEventListener("keydown", handleKeyDown);
    return () => window.removeEventListener("keydown", handleKeyDown);
  }, [open, saveIfDirty]);

  useEffect(() => {
    if (editing) {
      editorRef.current?.focus();
    }
  }, [editing]);

  const applyDrag = useCallback((clientX: number) => {
    const kind = dragRef.current;
    const bounds = bodyRef.current?.getBoundingClientRect();
    if (!kind || !bounds || bounds.width <= 0) {
      return;
    }
    const ratio = (clientX - bounds.left) / bounds.width;
    const next = kind === "list"
      ? {
        list: clampUnitRatio(Math.min(ratio, 1 - liveRef.current.docs)),
        docs: liveRef.current.docs,
      }
      : {
        list: liveRef.current.list,
        docs: clampUnitRatio(Math.min(1 - ratio, 1 - liveRef.current.list)),
      };
    liveRef.current = next;
    onLayoutChangeRef.current(next);
  }, []);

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
      onLayoutCommitRef.current(snappedLayout(liveRef.current.list, liveRef.current.docs, kind));
    }
    window.addEventListener("pointermove", handleMove);
    window.addEventListener("pointerup", handleUp);
    window.addEventListener("pointercancel", handleUp);
    return () => {
      window.removeEventListener("pointermove", handleMove);
      window.removeEventListener("pointerup", handleUp);
      window.removeEventListener("pointercancel", handleUp);
    };
  }, [applyDrag, drag]);

  async function run(action: () => Promise<void>) {
    setBusy(true);
    setError("");
    try {
      await action();
    } catch (actionError: unknown) {
      setError(formatApiError(actionError));
    } finally {
      setBusy(false);
    }
  }

  function expandPatient(id: string) {
    setExpandedIds((current) => {
      if (current.has(id)) {
        return current;
      }
      const next = new Set(current);
      next.add(id);
      return next;
    });
  }

  function togglePatient(id: string, shiftKey = false) {
    togglePatientFold(id, { recursive: shiftKey });
  }

  function dialogPatientId(current: ItemDialog): string {
    if (current.kind === "add-patient") {
      return "";
    }
    return current.patientId;
  }

  async function confirmCreate() {
    if (!dialog || dialog.kind !== "add-patient" || busy) {
      return;
    }
    const name = dialog.name.trim();
    if (!name) {
      return;
    }
    await run(async () => {
      const created = await createPatient(name);
      await onRefresh();
      setSelectedId(created.id);
      setSelectedTreeSignalId("");
      onSelectSignal("");
      expandPatient(created.id);
      setDialog(null);
    });
  }

  async function confirmRename() {
    if (!dialog || dialog.kind !== "rename" || busy) {
      return;
    }
    const label = dialog.target === "signal" ? slugSignalName(dialog.label) : dialog.label.trim();
    if (!label) {
      return;
    }
    const current = dialog;
    const patientId = dialogPatientId(current);
    await run(async () => {
      if (current.target === "patient") {
        await renamePatient(current.id, label);
      } else if (current.target === "signal") {
        const updated = await renamePatientSignal(patientId, current.id, label);
        if (current.id === selectedTreeSignalId) {
          setSelectedTreeSignalId(updated.signal_id);
          onSelectSignal(updated.signal_id);
        }
      } else {
        await renamePatientDocument(patientId, current.id, label);
      }
      await onRefresh();
      setDialog(null);
    });
  }

  async function confirmDelete() {
    if (!dialog || dialog.kind !== "delete" || busy) {
      return;
    }
    const current = dialog;
    const patientId = dialogPatientId(current);
    await run(async () => {
      if (current.target === "patient") {
        await deletePatient(current.id);
        if (current.id === selectedId) {
          setSelectedId("");
          setSelectedTreeSignalId("");
          onSelectSignal("");
        }
      } else if (current.target === "signal") {
        await deletePatientSignal(patientId, current.id);
        if (current.id === selectedTreeSignalId) {
          setSelectedTreeSignalId("");
          onSelectSignal("");
        }
      } else if (current.target === "signal-context") {
        await deleteSignalContext(patientId, current.id);
        if (signalIdFromContextValue(previewLink ?? "") === current.id) {
          setPreviewLink(null);
          setEditing(false);
        }
      } else {
        await deletePatientDocument(patientId, current.id);
        if (previewLink === current.id) {
          setPreviewLink(null);
        }
      }
      await onRefresh();
      setDialog(null);
    });
  }

  function selectPatient(id: string) {
    const already = id === selectedId && !selectedTreeSignalId;
    if (already) {
      return;
    }
    const apply = () => {
      setEditing(false);
      setSelectedId(id);
      setSelectedTreeSignalId("");
      onSelectSignal("");
      expandPatient(id);
      if (id === selectedId && signalIdFromContextValue(previewLink ?? "")) {
        setPreviewLink(null);
      }
    };
    if (!editingRef.current || draftRef.current === savedTextRef.current) {
      apply();
      return;
    }
    void saveIfDirty().then((saved) => {
      if (!saved) {
        return;
      }
      apply();
    });
  }

  function selectDocument(link: string) {
    if (link === previewLink) {
      return;
    }
    if (!editingRef.current || draftRef.current === savedTextRef.current) {
      setEditing(false);
      setPreviewLink(link);
      return;
    }
    void saveIfDirty().then((saved) => {
      if (!saved) {
        return;
      }
      setEditing(false);
      setPreviewLink(link);
    });
  }

  function selectTreeSignal(patientId: string, signalId: string) {
    const already = patientId === selectedId && signalId === selectedTreeSignalId;
    if (already) {
      return;
    }
    const apply = () => {
      setEditing(false);
      setSelectedId(patientId);
      setSelectedTreeSignalId(signalId);
      onSelectSignal(signalId);
      expandPatient(patientId);
      const openContext = signalIdFromContextValue(previewLink ?? "");
      if (openContext && openContext !== signalId) {
        setPreviewLink(null);
      }
    };
    if (!editingRef.current || draftRef.current === savedTextRef.current) {
      apply();
      return;
    }
    void saveIfDirty().then((saved) => {
      if (!saved) {
        return;
      }
      apply();
    });
  }

  function closeDocumentsDialog() {
    if (documentsUploading) {
      return;
    }
    setDocumentsDialog(null);
    setPendingDocumentFiles([]);
  }

  function openDocumentsDialog(target: DocumentsDialog) {
    setPendingDocumentFiles([]);
    setDocumentsDialog(target);
  }

  async function confirmDocumentsUpload() {
    if (!documentsDialog || documentsUploading || pendingDocumentFiles.length === 0) {
      return;
    }
    const current = documentsDialog;
    setDocumentsUploading(true);
    setError("");
    const failed: PendingDocumentFile[] = [];
    let succeeded = 0;
    try {
      for (const entry of pendingDocumentFiles) {
        try {
          if (current.kind === "patient") {
            await uploadPatientDocuments(current.patientId, [entry.file]);
          } else {
            await uploadSignalContext(current.patientId, current.signalId, entry.file);
          }
          succeeded += 1;
        } catch (uploadError: unknown) {
          failed.push({ file: entry.file, error: formatApiError(uploadError) });
        }
      }
      if (succeeded > 0) {
        await onRefresh();
      }
      if (failed.length === 0) {
        setDocumentsDialog(null);
        setPendingDocumentFiles([]);
        if (current.kind === "signal") {
          setSelectedId(current.patientId);
          setSelectedTreeSignalId(current.signalId);
          if (current.signalId !== selectedSignalId) {
            onSelectSignal(current.signalId);
          }
          setPreviewLink(signalContextValue(current.signalId));
          setEditing(false);
        }
        return;
      }
      setPendingDocumentFiles(failed);
    } finally {
      setDocumentsUploading(false);
    }
  }

  function openUpload(patientId: string) {
    setUploadPatientId(patientId);
    setSignalFiles([]);
    setLabelFiles([]);
    setContextFile(null);
    setUploadDialogOpen(true);
  }

  function closeUpload() {
    setUploadDialogOpen(false);
    setUploadPatientId("");
    setSignalFiles([]);
    setLabelFiles([]);
    setContextFile(null);
  }

  function startDrag(kind: DragKind, event: ReactPointerEvent<HTMLButtonElement>) {
    event.preventDefault();
    event.stopPropagation();
    dragRef.current = kind;
    liveRef.current = { list: listRatio, docs: docsRatio };
    setDrag(kind);
    applyDrag(event.clientX);
    if (typeof event.currentTarget.setPointerCapture === "function") {
      event.currentTarget.setPointerCapture(event.pointerId);
    }
  }

  if (!open) {
    return null;
  }

  const listCollapsed = listRatio <= 0;
  const docsCollapsed = listRatio + docsRatio >= 0.999;
  const viewerCollapsed = docsRatio <= 0;
  const canEditSelected = selected?.kind === "user";

  return (
    <div className={`patient-context${drag ? " is-dragging" : ""}`} role="dialog" aria-modal="true" aria-labelledby="patient-context-title" data-testid="patient-context">
      <header className="patient-context-header">
        <h2 id="patient-context-title">Manage Patient Context</h2>
        <button type="button" onClick={onClose}>Close</button>
      </header>
      {error ? <p className="patient-context-error" data-testid="patient-context-error">{error}</p> : null}
      <div
        className="patient-context-body"
        ref={bodyRef}
        style={{ gridTemplateColumns: threePaneColumnTemplate(listRatio, docsRatio) }}
      >
        <section className={`patient-context-pane ${listCollapsed ? "is-collapsed" : ""}`} aria-label="Patients/Signals">
          {!listCollapsed ? (
            <PatientSignalTree
              patients={ordered}
              selectedPatientId={selectedId}
              selectedSignalId={selectedTreeSignalId}
              isPatientOpen={isPatientOpen}
              onTogglePatientFold={togglePatient}
              onFoldAll={foldAll}
              onUnfoldAll={() => unfoldAll(ordered.map((patient) => patient.id))}
              busy={busy}
              onSelectPatient={selectPatient}
              onSelectSignal={selectTreeSignal}
              onAddPatient={() => setDialog({ kind: "add-patient", name: "" })}
              onUploadSignal={openUpload}
              onRenamePatient={(patient) => {
                setDialog({
                  kind: "rename",
                  target: "patient",
                  id: patient.id,
                  patientId: patient.id,
                  name: patient.name,
                  label: patient.name,
                });
              }}
              onDeletePatient={(patient) => {
                setDialog({
                  kind: "delete",
                  target: "patient",
                  id: patient.id,
                  patientId: patient.id,
                  name: patient.name,
                });
              }}
              onRenameSignal={(patientId, signalId, name) => {
                setDialog({
                  kind: "rename",
                  target: "signal",
                  id: signalId,
                  patientId,
                  name,
                  label: name,
                });
              }}
              onDeleteSignal={(patientId, signalId, name) => {
                setDialog({
                  kind: "delete",
                  target: "signal",
                  id: signalId,
                  patientId,
                  name,
                });
              }}
            />
          ) : null}
        </section>
        <PaneSplit
          axis="vertical"
          label="Resize patient list"
          valueNow={Math.round(listRatio * 100)}
          testId="patient-list-split"
          dragging={drag === "list"}
          onPointerDown={(event) => startDrag("list", event)}
          onPointerUp={() => undefined}
        />
        <section className={`patient-context-pane ${docsCollapsed ? "is-collapsed" : ""}`} aria-label="Context documents">
          {!docsCollapsed && <>
          <div className="patient-context-section" data-testid="patient-context-section">
            <h3>Patient context</h3>
            {selected && selected.documents.length === 0 ? (
              <p className="patient-context-note" data-testid="patient-documents-empty">No patient context documents</p>
            ) : null}
            {selected && selected.documents.length > 0 ? (
              <ul className="patient-document-list">
                {selected.documents.map((document) => (
                  <li key={document.link} className="patient-context-row">
                    <button
                      type="button"
                      className={`patient-document-name ${previewLink === document.link ? "is-selected" : ""}`}
                      data-testid={`patient-document-${document.name}`}
                      onClick={() => selectDocument(document.link)}
                    >
                      {document.name}
                    </button>
                    {document.source === "patient" ? (
                      <div className="source-extractor-version-actions">
                        <button
                          type="button"
                          className="source-extractor-icon-btn"
                          data-testid={`patient-document-edit-${document.name}`}
                          disabled={busy}
                          aria-label={`Rename ${document.name}`}
                          title="Rename document"
                          onClick={() => {
                            setDialog({
                              kind: "rename",
                              target: "document",
                              id: document.link,
                              patientId: selected.id,
                              name: document.name,
                              label: document.name,
                            });
                          }}
                        >
                          <Icon name="edit" label="Edit" showLabel={false} />
                        </button>
                        <button
                          type="button"
                          className="source-extractor-icon-btn is-danger"
                          data-testid={`patient-document-delete-${document.name}`}
                          disabled={busy}
                          aria-label={`Delete ${document.name}`}
                          title="Delete document"
                          onClick={() => {
                            setDialog({
                              kind: "delete",
                              target: "document",
                              id: document.link,
                              patientId: selected.id,
                              name: document.name,
                            });
                          }}
                        >
                          <Icon name="delete" label="Delete" showLabel={false} />
                        </button>
                      </div>
                    ) : null}
                    {document.warning ? <p className="patient-context-note">{document.warning}</p> : null}
                  </li>
                ))}
              </ul>
            ) : null}
            {canEditSelected ? (
              <button
                type="button"
                className="source-extractor-add-version patient-context-add"
                data-testid="patient-add-document"
                disabled={busy || documentsUploading}
                onClick={() => {
                  if (!selected) {
                    return;
                  }
                  openDocumentsDialog({ kind: "patient", patientId: selected.id });
                }}
              >
                <Icon name="add" label="Add" showLabel={false} />
                <span>Add documents</span>
              </button>
            ) : null}
          </div>
          <div className="patient-context-section" data-testid="signal-context-section">
            <h3>Signal context</h3>
            {!selectedTreeSignalId ? (
              <p className="patient-context-note" data-testid="signal-context-hint">Select a signal to see its context.</p>
            ) : null}
            {selectedTreeSignalId && selectedRecord && !selectedRecord.has_context ? (
              <p className="patient-context-note" data-testid="signal-context-empty">No signal context documents</p>
            ) : null}
            {selectedTreeSignalId && selectedRecord?.has_context && selectedRecord.signal_id ? (
              <ul className="patient-document-list">
                <li className="patient-context-row">
                  <button
                    type="button"
                    className={`patient-document-name ${previewLink === signalContextLink ? "is-selected" : ""}`}
                    data-testid={`patient-signal-context-${selectedRecord.signal_id}`}
                    onClick={() => selectDocument(signalContextValue(selectedRecord.signal_id as string))}
                  >
                    context
                  </button>
                  {canEditSelected ? (
                    <div className="source-extractor-version-actions">
                      <button
                        type="button"
                        className="source-extractor-icon-btn is-danger"
                        data-testid={`patient-signal-delete-context-${selectedRecord.signal_id}`}
                        disabled={busy}
                        aria-label={`Delete context for ${selectedRecord.name}`}
                        title="Delete context"
                        onClick={() => {
                          setDialog({
                            kind: "delete",
                            target: "signal-context",
                            id: selectedRecord.signal_id as string,
                            patientId: selected?.id ?? "",
                            name: selectedRecord.name,
                          });
                        }}
                      >
                        <Icon name="delete" label="Delete" showLabel={false} />
                      </button>
                    </div>
                  ) : null}
                </li>
              </ul>
            ) : null}
            {selectedTreeSignalId && selectedRecord?.signal_id && isUploadedPatientSignal(selectedRecord.signal_id) ? (
              <AnnotationSummary
                annotations={annotations}
                selected={previewLink === annotationsLink}
                onSelect={() => {
                  if (annotationsLink) {
                    setPreviewLink(annotationsLink);
                    setEditing(false);
                  }
                }}
              />
            ) : null}
            {canEditSelected && selectedTreeSignalId && selectedRecord ? (
              <button
                type="button"
                className="source-extractor-add-version patient-context-add"
                data-testid="signal-add-document"
                disabled={busy}
                onClick={() => {
                  openDocumentsDialog({
                    kind: "signal",
                    patientId: selected?.id ?? "",
                    signalId: selectedRecord.signal_id as string,
                    signalName: selectedRecord.name,
                  });
                }}
              >
                <Icon name="add" label="Add" showLabel={false} />
                <span>Add documents</span>
              </button>
            ) : null}
          </div>
          </>}
        </section>
        <PaneSplit
          axis="vertical"
          label="Resize document viewer"
          valueNow={Math.round((1 - docsRatio) * 100)}
          testId="patient-docs-split"
          dragging={drag === "docs"}
          onPointerDown={(event) => startDrag("docs", event)}
          onPointerUp={() => undefined}
        />
        <section className={`patient-context-pane is-viewer ${viewerCollapsed ? "is-collapsed" : ""}`} aria-label="Document viewer">
          {!viewerCollapsed && <>
          <h3>{annotationsSignalId ? "Annotations" : preview?.name || (contextSignalId ? "context" : "Document")}</h3>
          {annotationsSignalId && annotations ? (
            <AnnotationEditor
              patientId={selected?.id ?? ""}
              signalId={annotationsSignalId}
              value={annotations}
              canEdit={canEditSelected}
              onSaved={(saved) => {
                setAnnotations(saved);
                onAnnotationsSaved?.();
              }}
              onReload={async () => {
                if (!selected) {
                  throw new Error("No patient");
                }
                const latest = await fetchSignalAnnotations(selected.id, annotationsSignalId);
                setAnnotations(latest);
                return latest;
              }}
            />
          ) : null}
          {!annotationsSignalId ? (
          <ContextDocumentEditor
            canEdit={canEditPreview}
            editing={editing}
            draft={draft}
            savedText={savedText}
            editorRef={editorRef}
            onToggle={() => {
              if (!editing) {
                setEditing(true);
                return;
              }
              void saveIfDirty().then((saved) => {
                if (saved) {
                  setEditing(false);
                }
              });
            }}
            onRevert={() => {
              void revertDocument();
            }}
            onChange={setDraft}
          >
            {preview && preview.media === "pdf" ? (
              <object
                className="patient-document-preview is-pdf"
                data={uploadedDocumentUrl(preview.link)}
                type="application/pdf"
                data-testid="patient-document-preview"
                aria-label={preview.name}
              >
                <iframe title={preview.name} src={uploadedDocumentUrl(preview.link)} />
              </object>
            ) : null}
            {(preview || contextSignalId) && preview?.media !== "pdf" ? (
              previewError ? (
                <pre className="patient-document-preview is-text" data-testid="patient-document-preview">
                  {previewError}
                </pre>
              ) : (
                <ContextTextPreview
                  text={previewText}
                  format={contextSignalId ? signalFormat : preview?.original_format}
                  testId="patient-document-preview"
                />
              )
            ) : null}
          </ContextDocumentEditor>
          ) : null}
          {!preview && !contextSignalId && !annotationsSignalId ? (
            <p className="patient-context-note" data-testid="document-viewer-empty">Select a context document to view it.</p>
          ) : null}
          </>}
        </section>
      </div>
      {uploadDialogOpen && uploadPatient?.kind === "user" ? (
        <div
          className="signal-settings-backdrop is-above-overlay"
          role="presentation"
          data-testid="patient-signal-upload-dialog"
          onClick={() => closeUpload()}
        >
          <div
            className="signal-settings-modal patient-signal-upload-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="patient-signal-upload-title"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="signal-settings-modal-header">
              <h2 id="patient-signal-upload-title">Upload signal</h2>
              <button
                type="button"
                className="signal-settings-close"
                aria-label="Close upload signal"
                onClick={() => closeUpload()}
              >
                ×
              </button>
            </div>
            <p className="patient-context-note">
              Choose the signal, the label file, and the patient context file separately.
              Files that share a name, such as rec.npy and rec.json, are uploaded together.
              Context is clinical facts such as age, sex, height, and weight. Never put
              diagnoses or labels in that file. label.json holds everything else, including
              diagnoses and recording metadata. Context is optional and is stored as written.
              The upload does not remove labels from it.
            </p>
            <div className="patient-signal-upload-row">
              <span className="signal-field-label">Signal</span>
              <label className="signal-open-button patient-context-upload">
                Choose signal
                <input
                  className="patient-context-file"
                  type="file"
                  accept=".npy"
                  multiple
                  data-testid="patient-signal-file"
                  onChange={(event: ChangeEvent<HTMLInputElement>) => {
                    setSignalFiles(Array.from(event.target.files ?? []));
                    event.target.value = "";
                  }}
                />
              </label>
              <p className="patient-signal-upload-name" data-testid="patient-signal-file-name">
                {signalFiles.length > 0 ? signalFiles.map((file) => file.name).join(", ") : "No signal selected"}
              </p>
            </div>
            <div className="patient-signal-upload-row">
              <span className="signal-field-label">Label</span>
              <label className="signal-open-button patient-context-upload">
                Choose label
                <input
                  className="patient-context-file"
                  type="file"
                  accept=".json"
                  multiple
                  data-testid="patient-label-file"
                  onChange={(event: ChangeEvent<HTMLInputElement>) => {
                    setLabelFiles(Array.from(event.target.files ?? []));
                    event.target.value = "";
                  }}
                />
              </label>
              <p className="patient-signal-upload-name" data-testid="patient-label-file-name">
                {labelFiles.length > 0 ? labelFiles.map((file) => file.name).join(", ") : "No label selected"}
              </p>
              <p className="patient-context-note">Diagnoses and recording metadata belong in this JSON file.</p>
            </div>
            <div className="patient-signal-upload-row">
              <span className="signal-field-label">Context</span>
              <label className="signal-open-button patient-context-upload">
                Choose context
                <input
                  className="patient-context-file"
                  type="file"
                  accept=".txt,.md,.pdf"
                  data-testid="patient-context-file"
                  onChange={(event: ChangeEvent<HTMLInputElement>) => {
                    setContextFile(event.target.files?.[0] ?? null);
                    event.target.value = "";
                  }}
                />
              </label>
              <p className="patient-signal-upload-name" data-testid="patient-context-file-name">
                {contextFile ? contextFile.name : "No context selected"}
              </p>
              <p className="patient-context-note">Age, sex, height, and weight only. Do not include diagnoses or labels.</p>
            </div>
            <div className="patient-signal-upload-actions">
              <button
                type="button"
                className="signal-open-button"
                onClick={() => closeUpload()}
              >
                Cancel
              </button>
              {disabledTitle(
                signalFiles.length === 0 || labelFiles.length === 0,
                "Choose a signal and a label.",
                <button
                  type="button"
                  className="signal-open-button"
                  data-testid="patient-signal-upload-confirm"
                  disabled={signalFiles.length === 0 || labelFiles.length === 0}
                  onClick={() => {
                    const files = [...signalFiles, ...labelFiles];
                    const patientId = uploadPatient.id;
                    const extra = contextFile ?? undefined;
                    closeUpload();
                    void onUploadSignal(patientId, files, extra);
                  }}
                >
                  Upload
                </button>,
              )}
            </div>
          </div>
        </div>
      ) : null}
      {documentsDialog ? (
        <div
          className="signal-settings-backdrop is-above-overlay"
          role="presentation"
          data-testid={
            documentsDialog.kind === "patient"
              ? "patient-documents-upload-dialog"
              : "signal-documents-upload-dialog"
          }
          onClick={() => closeDocumentsDialog()}
        >
          <div
            className="signal-settings-modal patient-documents-upload-dialog"
            role="dialog"
            aria-modal="true"
            aria-busy={documentsUploading}
            aria-labelledby="patient-documents-upload-title"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="signal-settings-modal-header">
              <h2 id="patient-documents-upload-title">Add documents</h2>
              <button
                type="button"
                className="signal-settings-close"
                aria-label="Close add documents"
                disabled={documentsUploading}
                onClick={() => closeDocumentsDialog()}
              >
                ×
              </button>
            </div>
            {documentsDialog.kind === "signal" ? (
              <p className="patient-context-note">
                Add context files for {documentsDialog.signalName}. Choose .txt, .md, or .pdf files.
                PDF text is extracted into the context file. Put clinical facts here, such as age, sex,
                height, and weight. Do not put diagnoses or labels in these files.
              </p>
            ) : (
              <p className="patient-context-note">
                Choose .txt, .md, or .pdf files to add to this patient&apos;s context documents.
              </p>
            )}
            <label className="signal-open-button patient-context-upload">
              Choose files
              <input
                ref={documentsFileRef}
                className="patient-context-file"
                type="file"
                accept=".txt,.md,.pdf"
                multiple
                disabled={documentsUploading}
                data-testid={
                  documentsDialog.kind === "patient"
                    ? "patient-document-upload"
                    : "patient-signal-context-file"
                }
                onChange={(event: ChangeEvent<HTMLInputElement>) => {
                  const files = Array.from(event.target.files ?? []);
                  event.target.value = "";
                  if (files.length === 0) {
                    return;
                  }
                  setPendingDocumentFiles((current) => mergeDocumentFiles(current, files));
                }}
              />
            </label>
            <ul className="patient-documents-upload-list" data-testid="patient-documents-upload-list">
              {pendingDocumentFiles.length === 0 ? (
                <li className="patient-context-note" data-testid="patient-documents-upload-empty">
                  No files selected
                </li>
              ) : (
                pendingDocumentFiles.map((entry) => (
                  <li
                    key={fileIdentity(entry.file)}
                    className={`patient-documents-upload-item${entry.error ? " has-error" : ""}`}
                    data-testid={`patient-documents-upload-item-${entry.file.name}`}
                  >
                    <span className="patient-documents-upload-name">{entry.file.name}</span>
                    {entry.error ? (
                      <span className="patient-documents-upload-error" role="alert">{entry.error}</span>
                    ) : null}
                    <button
                      type="button"
                      className="source-extractor-icon-btn is-danger"
                      data-testid={`patient-documents-remove-${entry.file.name}`}
                      disabled={documentsUploading}
                      aria-label={`Remove ${entry.file.name}`}
                      title="Remove file"
                      onClick={() => {
                        setPendingDocumentFiles((current) => (
                          current.filter((item) => fileIdentity(item.file) !== fileIdentity(entry.file))
                        ));
                      }}
                    >
                      <Icon name="delete" label="Delete" showLabel={false} />
                    </button>
                  </li>
                ))
              )}
            </ul>
            <div className="patient-signal-upload-actions">
              <button
                type="button"
                className="signal-open-button"
                data-testid="patient-documents-upload-cancel"
                disabled={documentsUploading}
                onClick={() => closeDocumentsDialog()}
              >
                Cancel
              </button>
              <button
                type="button"
                className="signal-open-button"
                data-testid={
                  documentsDialog.kind === "patient"
                    ? "patient-documents-upload-confirm"
                    : "patient-signal-context-upload"
                }
                disabled={documentsUploading || pendingDocumentFiles.length === 0}
                onClick={() => void confirmDocumentsUpload()}
              >
                {documentsUploading ? "Uploading…" : "Upload"}
              </button>
            </div>
          </div>
        </div>
      ) : null}
      {dialog ? (
        <div className="extractor-modal" role="dialog" aria-modal="true" data-testid="patient-item-dialog">
          <div className="extractor-modal-card">
            {dialog.kind === "add-patient" ? (
              <>
                <h3>Add patient</h3>
                <label>
                  Name
                  <input
                    value={dialog.name}
                    autoFocus
                    aria-label="patient name"
                    data-testid="patient-create-name"
                    onChange={(event) => setDialog({ ...dialog, name: event.target.value })}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        void confirmCreate();
                      }
                    }}
                  />
                </label>
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)} disabled={busy}>Cancel</button>
                  {disabledTitle(
                    busy || !dialog.name.trim(),
                    dialog.name.trim() ? "Please wait." : "Enter a patient name.",
                    <button
                      type="button"
                      data-testid="patient-create"
                      onClick={() => void confirmCreate()}
                      disabled={busy || !dialog.name.trim()}
                    >
                      Create
                    </button>,
                  )}
                </div>
              </>
            ) : dialog.kind === "rename" ? (
              <>
                <h3>Rename {dialog.name}</h3>
                {dialog.target === "signal" ? (
                  <p>The typed name becomes the recording file stem.</p>
                ) : null}
                <label>
                  Name
                  <input
                    value={dialog.label}
                    autoFocus
                    aria-label={`${dialog.target} name`}
                    data-testid="patient-item-rename-input"
                    onChange={(event) => setDialog({ ...dialog, label: event.target.value })}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        void confirmRename();
                      }
                    }}
                  />
                </label>
                {dialog.target === "signal" ? (
                  <p className="extractor-modal-preview">{slugSignalName(dialog.label) || dialog.name}</p>
                ) : null}
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)} disabled={busy}>Cancel</button>
                  <button
                    type="button"
                    data-testid="patient-item-rename-save"
                    onClick={() => void confirmRename()}
                    disabled={busy || !(dialog.target === "signal" ? slugSignalName(dialog.label) : dialog.label.trim())}
                  >
                    Save
                  </button>
                </div>
              </>
            ) : (
              <>
                <h3>Delete {dialog.target === "signal-context" ? "context" : dialog.name}?</h3>
                <p>
                  {dialog.target === "patient"
                    ? `This removes ${dialog.name}. Assigned signals must be deleted first. This cannot be undone.`
                    : dialog.target === "signal"
                      ? `This removes the recording \`${dialog.name}\` from disk. This cannot be undone.`
                      : dialog.target === "signal-context"
                        ? `This removes the context file from \`${dialog.name}\`. This cannot be undone.`
                        : `This removes \`${dialog.name}\` from this patient. The file is deleted if no other patient uses it. This cannot be undone.`}
                </p>
                <div className="extractor-modal-actions">
                  <button type="button" onClick={() => setDialog(null)} disabled={busy}>Cancel</button>
                  <button
                    type="button"
                    className="is-danger"
                    data-testid="patient-item-delete-confirm"
                    onClick={() => void confirmDelete()}
                    disabled={busy}
                  >
                    Delete
                  </button>
                </div>
              </>
            )}
          </div>
        </div>
      ) : null}
    </div>
  );
}
