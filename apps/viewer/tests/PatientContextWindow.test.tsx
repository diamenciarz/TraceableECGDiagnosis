import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { PatientContextWindow } from "../src/components/patient/PatientContextWindow";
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
  uploadPatientDocuments,
  uploadSignalContext,
} from "../src/services/api";
import type { PatientDocument, PatientRecord } from "../src/types";

vi.mock("../src/services/api", () => ({
  createPatient: vi.fn(),
  deletePatient: vi.fn(),
  deletePatientDocument: vi.fn(),
  deletePatientSignal: vi.fn(),
  deleteSignalContext: vi.fn(),
  fetchSignalAnnotations: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    schema: 1 as const,
    diagnoses: [],
    events: [],
    ranges: [],
    updated_at: null,
    base_hash: "an1:empty",
    n_samples: 50000,
    channels: ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"],
    fs: 500,
  })),
  saveSignalAnnotations: vi.fn(),
  fetchSignalContext: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    text: "age: 62\n",
    has_original: true,
  })),
  fetchUploadedDocumentText: vi.fn(async () => "ward note"),
  renamePatient: vi.fn(),
  renamePatientDocument: vi.fn(),
  renamePatientSignal: vi.fn(),
  resetPatientDocumentText: vi.fn(async (_patientId: string, link: string) => ({
    patient_id: "demo",
    link,
    text: "uploaded note",
  })),
  resetSignalContextText: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    text: "age: 62\n",
  })),
  savePatientDocumentText: vi.fn(async (_patientId: string, link: string, text: string) => ({
    patient_id: "demo",
    link,
    text,
  })),
  saveSignalContextText: vi.fn(async (_patientId: string, _signalId: string, text: string) => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    text,
  })),
  uploadedDocumentUrl: (name: string) => `/api/uploaded/documents/${name}`,
  uploadPatientDocuments: vi.fn(),
  uploadSignalContext: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    has_context: true,
    text: "age: 62\n",
    warning: "",
  })),
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

const demo: PatientRecord = {
  id: "demo",
  name: "demo",
  kind: "user",
  signal_ids: ["uploaded:demo/rec"],
  documents: [],
  datasets: [
    {
      name: "demo",
      records: [
        {
          name: "rec",
          dataset: "demo",
          source_kind: "uploaded",
          signal_id: "uploaded:demo/rec",
          selectable: true,
          label: "rec",
          relative_path: "uploaded/demo/rec",
          has_cache: true,
          has_context: false,
        },
      ],
    },
  ],
};

const ptb: PatientRecord = {
  id: "ptb_xl",
  name: "PTB-XL",
  kind: "user",
  signal_ids: ["uploaded:ptb_xl/00001_hr"],
  documents: [],
  datasets: [
    {
      name: "ptb_xl",
      records: [
        {
          name: "00001_hr",
          dataset: "ptb_xl",
          source_kind: "uploaded",
          signal_id: "uploaded:ptb_xl/00001_hr",
          selectable: true,
          label: "00001_hr",
          relative_path: "uploaded/ptb_xl/00001_hr",
          has_cache: true,
          has_context: true,
        },
      ],
    },
  ],
};

function withContext(patient: PatientRecord, hasContext: boolean): PatientRecord {
  return {
    ...patient,
    datasets: patient.datasets.map((dataset) => ({
      ...dataset,
      records: dataset.records.map((record) => ({ ...record, has_context: hasContext })),
    })),
  };
}

function withDocuments(documents: PatientDocument[]): PatientRecord {
  return { ...demo, documents };
}

function renderWindow(overrides: Partial<Parameters<typeof PatientContextWindow>[0]> = {}) {
  const props = {
    open: true,
    patients: [demo],
    selectedSignalId: "uploaded:demo/rec",
    listRatio: 0.22,
    docsRatio: 0.34,
    onLayoutChange: vi.fn() as (next: { list: number; docs: number }) => void,
    onLayoutCommit: vi.fn() as (next: { list: number; docs: number }) => void,
    onSelectSignal: vi.fn(),
    onUploadSignal: vi.fn(),
    onRefresh: vi.fn(),
    onClose: vi.fn(),
    ...overrides,
  };
  render(<PatientContextWindow {...props} />);
  return props;
}

const note: PatientDocument = {
  name: "note.txt",
  link: "documents/note.txt",
  text_link: "documents/note.txt",
  source: "patient",
  media: "text",
};

const otherNote: PatientDocument = {
  name: "other.txt",
  link: "documents/other.txt",
  text_link: "documents/other.txt",
  source: "patient",
  media: "text",
};

describe("PatientContextWindow", () => {
  afterEach(() => {
    cleanup();
    vi.mocked(createPatient).mockClear();
    vi.mocked(savePatientDocumentText).mockClear();
    vi.mocked(resetPatientDocumentText).mockClear();
    vi.mocked(renamePatient).mockClear();
    vi.mocked(deletePatient).mockClear();
    vi.mocked(renamePatientDocument).mockClear();
    vi.mocked(deletePatientDocument).mockClear();
    vi.mocked(renamePatientSignal).mockClear();
    vi.mocked(deletePatientSignal).mockClear();
    vi.mocked(uploadPatientDocuments).mockClear();
    vi.mocked(uploadSignalContext).mockClear();
    vi.mocked(deleteSignalContext).mockClear();
    vi.mocked(saveSignalContextText).mockClear();
    vi.mocked(resetSignalContextText).mockClear();
    vi.mocked(fetchSignalAnnotations).mockClear();
  });

  it("lists user patients with upload, rename, and delete in a tree", () => {
    renderWindow({ patients: [demo, ptb] });

    expect(screen.getByRole("button", { name: "Close" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Patients/Signals" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Patient context" })).toBeInTheDocument();
    expect(screen.getByRole("heading", { name: "Signal context" })).toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Signals" })).not.toBeInTheDocument();
    expect(screen.queryByLabelText("New patient")).not.toBeInTheDocument();
    const rows = screen.getAllByTestId(/patient-row-/);
    expect(rows.map((row) => row.textContent)).toEqual(["demo", "PTB-XL"]);
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getAllByRole("button", { name: "Add documents" })).toHaveLength(2);
    expect(screen.getByTestId("patient-signal-upload-demo")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-upload-ptb_xl")).toBeInTheDocument();
    expect(screen.getByTestId("patient-edit-demo")).toBeInTheDocument();
    expect(screen.getByTestId("patient-delete-demo")).toBeInTheDocument();
    expect(screen.getByTestId("patient-edit-ptb_xl")).toBeInTheDocument();
    expect(screen.getByTestId("patient-add")).toHaveClass("source-extractor-add-version");
    expect(screen.getByTestId("patient-add-document")).toHaveClass("source-extractor-add-version");
    expect(screen.getByTestId("signal-add-document")).toHaveClass("source-extractor-add-version");
  });

  it("shows the annotations section under Signal context", async () => {
    renderWindow();
    await waitFor(() => {
      expect(screen.getByTestId("annotation-summary-note")).toHaveTextContent(
        "The reasoning agent reads these. They are never scored.",
      );
    });
    expect(screen.getByTestId("annotation-summary-counts")).toHaveTextContent("0 labels, 0 events, 0 ranges");
    fireEvent.click(screen.getByTestId("annotation-summary-open"));
    await waitFor(() => {
      expect(screen.getByTestId("annotation-editor-note")).toHaveTextContent(
        "The reasoning agent reads these. They are never scored.",
      );
    });
  });

  it("shows empty hints for patient context, signal context, and the viewer", () => {
    renderWindow();

    expect(screen.getByTestId("patient-documents-empty")).toHaveTextContent("No patient context documents");
    expect(screen.getByTestId("signal-context-empty")).toHaveTextContent("No signal context documents");
    expect(screen.getByTestId("document-viewer-empty")).toHaveTextContent("Select a context document to view it.");
    expect(document.querySelector(".patient-document-list")).toBeNull();
    expect(screen.getAllByRole("button", { name: "Add documents" })).toHaveLength(2);
    expect(screen.getByTestId("patient-signal-upload-demo")).toBeInTheDocument();
  });

  it("folds and unfolds any number of patients without changing selection", () => {
    renderWindow({ patients: [demo, ptb], selectedSignalId: "uploaded:demo/rec" });

    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByTestId("patient-fold-demo"));
    expect(screen.queryByTestId("patient-signal-file-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByTestId("patient-fold-ptb_xl"));
    expect(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).toBeInTheDocument();
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("patient-row-ptb_xl")).toHaveAttribute("aria-pressed", "false");

    fireEvent.click(screen.getByTestId("patient-fold-demo"));
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-context-fold-all"));
    expect(screen.queryByTestId("patient-signal-file-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-fold-demo"), { shiftKey: true });
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-context-unfold-all"));
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).toBeInTheDocument();
  });

  it("selects only one patient/signal pair at a time", () => {
    const props = renderWindow({ patients: [demo, ptb], selectedSignalId: "uploaded:demo/rec" });

    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveAttribute("aria-pressed", "true");

    fireEvent.click(screen.getByTestId("patient-row-ptb_xl"));
    expect(screen.getByTestId("patient-row-ptb_xl")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveAttribute("aria-pressed", "false");
    expect(props.onSelectSignal).toHaveBeenCalledWith("");
    expect(screen.getByTestId("signal-context-hint")).toHaveTextContent("Select a signal to see its context.");
    expect(screen.queryByTestId("signal-add-document")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr"));
    expect(screen.getByTestId("patient-row-ptb_xl")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).toHaveAttribute("aria-pressed", "true");
    expect(props.onSelectSignal).toHaveBeenCalledWith("uploaded:ptb_xl/00001_hr");
    expect(screen.queryByTestId("signal-context-hint")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-row-demo"));
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");
    expect(screen.getByTestId("patient-signal-file-uploaded:ptb_xl/00001_hr")).toHaveAttribute("aria-pressed", "false");
    expect(screen.getByTestId("signal-context-hint")).toBeInTheDocument();
  });

  it("adds a patient from the Add patient dialog", async () => {
    vi.mocked(createPatient).mockResolvedValue({ id: "ada", name: "Ada", kind: "user" });
    const props = renderWindow();

    fireEvent.click(screen.getByTestId("patient-add"));
    expect(screen.getByTestId("patient-item-dialog")).toHaveTextContent("Add patient");
    fireEvent.change(screen.getByTestId("patient-create-name"), { target: { value: "Ada" } });
    fireEvent.keyDown(screen.getByTestId("patient-create-name"), { key: "Enter" });
    await waitFor(() => expect(createPatient).toHaveBeenCalledWith("Ada"));
    expect(props.onRefresh).toHaveBeenCalled();
    expect(props.onSelectSignal).toHaveBeenCalledWith("");
    expect(screen.queryByTestId("patient-item-dialog")).not.toBeInTheDocument();
  });

  it("opens the upload-signal dialog for the patient whose upload button was pressed", () => {
    const props = renderWindow({ patients: [demo, ptb], selectedSignalId: "uploaded:demo/rec" });
    fireEvent.click(screen.getByTestId("patient-signal-upload-ptb_xl"));
    const npy = new File([new Uint8Array([1])], "rec.npy");
    const json = new File(["{}"], "rec.json", { type: "application/json" });
    const signal = screen.getByTestId("patient-signal-file") as HTMLInputElement;
    const label = screen.getByTestId("patient-label-file") as HTMLInputElement;
    Object.defineProperty(signal, "files", { configurable: true, value: [npy] });
    fireEvent.change(signal);
    Object.defineProperty(label, "files", { configurable: true, value: [json] });
    fireEvent.change(label);
    fireEvent.click(screen.getByTestId("patient-signal-upload-confirm"));
    expect(props.onUploadSignal).toHaveBeenCalledWith("ptb_xl", [npy, json], undefined);
    expect(screen.getByTestId("patient-row-demo")).toHaveAttribute("aria-pressed", "true");
  });

  it("keeps Patient context and Signal context lists separate with Add documents at each bottom", async () => {
    vi.mocked(uploadPatientDocuments).mockResolvedValue({
      patient_id: "demo",
      documents: [note],
      warnings: [],
    });
    const props = renderWindow({ patients: [withDocuments([note])] });

    expect(screen.getByTestId("patient-document-note.txt")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-context-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.getByTestId("signal-context-empty")).toBeInTheDocument();
    expect(screen.getByTestId("patient-add-document")).toHaveClass("source-extractor-add-version");
    expect(screen.getByTestId("signal-add-document")).toHaveClass("source-extractor-add-version");
    expect(screen.queryByRole("button", { name: "Upload document" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-add-document"));
    expect(screen.getByTestId("patient-documents-upload-dialog")).toBeInTheDocument();
    const picker = screen.getByTestId("patient-document-upload") as HTMLInputElement;
    const file = new File(["ward note"], "extra.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [file] });
    fireEvent.change(picker);
    fireEvent.click(screen.getByTestId("patient-documents-upload-confirm"));
    await waitFor(() => expect(uploadPatientDocuments).toHaveBeenCalledWith("demo", [file]));
    expect(props.onRefresh).toHaveBeenCalled();
    expect(screen.queryByTestId("patient-documents-upload-dialog")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("signal-add-document"));
    expect(screen.getByTestId("signal-documents-upload-dialog")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-item-dialog")).not.toBeInTheDocument();
  });

  it("shows the selected document in the right-hand viewer", async () => {
    renderWindow({ patients: [withDocuments([note])] });

    expect(screen.getByTestId("document-viewer-empty")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-document-preview")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-document-note.txt"));
    expect(await screen.findByTestId("patient-document-preview")).toHaveTextContent("ward note");
    expect(screen.getByRole("heading", { name: "note.txt" })).toBeInTheDocument();
    expect(document.querySelector('[aria-label="Document viewer"]')).toContainElement(
      screen.getByTestId("patient-document-preview"),
    );
    expect(document.querySelector('[aria-label="Context documents"]')).not.toContainElement(
      screen.getByTestId("patient-document-preview"),
    );
  });

  it("renames and deletes from the same icon dialogs as Extract Sources", async () => {
    vi.mocked(renamePatient).mockResolvedValue({ id: "demo", name: "Dana", kind: "user" });
    vi.mocked(renamePatientSignal).mockResolvedValue({
      patient_id: "demo",
      signal_id: "uploaded:demo/resting",
      name: "resting",
    });
    vi.mocked(deletePatientDocument).mockResolvedValue({ patient_id: "demo" });
    vi.mocked(deletePatientSignal).mockResolvedValue({
      deleted: "uploaded:demo/rec",
      patient_id: "demo",
    });
    vi.mocked(deletePatient).mockResolvedValue({ deleted: "demo" });
    const props = renderWindow({
      patients: [withDocuments([note])],
      selectedSignalId: "uploaded:demo/rec",
    });

    expect(screen.queryByTestId("signal-reset-cache-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear cache" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-edit-uploaded:demo/rec")).toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-edit-demo"));
    const renameInput = screen.getByTestId("patient-item-rename-input");
    const renameSave = screen.getByTestId("patient-item-rename-save");
    expect(renameSave.parentElement).toHaveClass("extractor-modal-actions");
    expect(renameInput.compareDocumentPosition(renameSave) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    fireEvent.change(renameInput, { target: { value: "Dana" } });
    fireEvent.keyDown(screen.getByTestId("patient-item-rename-input"), { key: "Enter" });
    await waitFor(() => expect(renamePatient).toHaveBeenCalledWith("demo", "Dana"));
    expect(screen.queryByTestId("patient-item-dialog")).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-signal-edit-uploaded:demo/rec"));
    fireEvent.change(screen.getByTestId("patient-item-rename-input"), { target: { value: "resting" } });
    fireEvent.click(screen.getByTestId("patient-item-rename-save"));
    await waitFor(() => expect(renamePatientSignal).toHaveBeenCalledWith("demo", "uploaded:demo/rec", "resting"));
    expect(props.onSelectSignal).toHaveBeenCalledWith("uploaded:demo/resting");

    fireEvent.click(screen.getByTestId("patient-document-delete-note.txt"));
    expect(screen.getByTestId("patient-item-dialog")).toHaveTextContent("Delete note.txt?");
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("patient-item-dialog")).not.toBeInTheDocument();
    expect(props.onClose).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId("patient-document-delete-note.txt"));
    fireEvent.click(screen.getByTestId("patient-item-delete-confirm"));
    await waitFor(() => expect(deletePatientDocument).toHaveBeenCalledWith("demo", "documents/note.txt"));

    fireEvent.click(screen.getByTestId("patient-signal-delete-uploaded:demo/rec"));
    fireEvent.click(screen.getByTestId("patient-item-delete-confirm"));
    await waitFor(() => expect(deletePatientSignal).toHaveBeenCalledWith("demo", "uploaded:demo/rec"));

    fireEvent.click(screen.getByTestId("patient-delete-demo"));
    fireEvent.click(screen.getByTestId("patient-item-delete-confirm"));
    await waitFor(() => expect(deletePatient).toHaveBeenCalledWith("demo"));
  });

  it("selects a recording without closing and does not offer cache deletion", () => {
    const props = renderWindow({ patients: [demo, ptb], selectedSignalId: "uploaded:ptb_xl/00001_hr" });

    expect(screen.queryByRole("button", { name: "Clear cache" })).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();

    fireEvent.click(screen.getByTestId("patient-row-demo"));
    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:demo/rec"));
    expect(props.onSelectSignal).toHaveBeenCalledWith("uploaded:demo/rec");
    expect(props.onClose).not.toHaveBeenCalled();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
  });

  it("closes on Escape", () => {
    const props = renderWindow();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("sends a signal and a label chosen from separate pickers", () => {
    const props = renderWindow();
    fireEvent.click(screen.getByTestId("patient-signal-upload-demo"));
    expect(screen.getByTestId("patient-signal-upload-confirm")).toBeDisabled();

    const npy = new File([new Uint8Array([1])], "rec.npy");
    const json = new File(["{}"], "rec.json", { type: "application/json" });
    const signal = screen.getByTestId("patient-signal-file") as HTMLInputElement;
    const label = screen.getByTestId("patient-label-file") as HTMLInputElement;
    Object.defineProperty(signal, "files", { configurable: true, value: [npy] });
    fireEvent.change(signal);
    Object.defineProperty(label, "files", { configurable: true, value: [json] });
    fireEvent.change(label);

    expect(screen.getByTestId("patient-signal-file-name")).toHaveTextContent("rec.npy");
    expect(screen.getByTestId("patient-label-file-name")).toHaveTextContent("rec.json");
    expect(screen.getByTestId("patient-context-file-name")).toHaveTextContent("No context selected");
    fireEvent.click(screen.getByTestId("patient-signal-upload-confirm"));
    expect(props.onUploadSignal).toHaveBeenCalledWith("demo", [npy, json], undefined);
    expect(screen.queryByTestId("patient-signal-upload-dialog")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-context")).toBeInTheDocument();
  });

  it("attaches an optional context file on upload", () => {
    const props = renderWindow();
    fireEvent.click(screen.getByTestId("patient-signal-upload-demo"));
    const npy = new File([new Uint8Array([1])], "rec.npy");
    const json = new File(["{}"], "rec.json", { type: "application/json" });
    const noteFile = new File(["age: 62\n"], "note.txt", { type: "text/plain" });
    const signal = screen.getByTestId("patient-signal-file") as HTMLInputElement;
    const label = screen.getByTestId("patient-label-file") as HTMLInputElement;
    const context = screen.getByTestId("patient-context-file") as HTMLInputElement;
    Object.defineProperty(signal, "files", { configurable: true, value: [npy] });
    fireEvent.change(signal);
    Object.defineProperty(label, "files", { configurable: true, value: [json] });
    fireEvent.change(label);
    Object.defineProperty(context, "files", { configurable: true, value: [noteFile] });
    fireEvent.change(context);
    expect(screen.getByTestId("patient-context-file-name")).toHaveTextContent("note.txt");
    fireEvent.click(screen.getByTestId("patient-signal-upload-confirm"));
    expect(props.onUploadSignal).toHaveBeenCalledWith("demo", [npy, json], noteFile);
  });

  it("explains why Create and Upload stay disabled", () => {
    renderWindow();
    fireEvent.click(screen.getByTestId("patient-add"));
    expect(screen.getByTestId("patient-create").parentElement).toHaveAttribute("title", "Enter a patient name.");
    fireEvent.keyDown(window, { key: "Escape" });

    fireEvent.click(screen.getByTestId("patient-signal-upload-demo"));
    expect(screen.getByTestId("patient-signal-upload-confirm").parentElement).toHaveAttribute(
      "title",
      "Choose a signal and a label.",
    );
  });

  it("unmounts collapsed panes and keeps both splits", () => {
    renderWindow({ listRatio: 0, docsRatio: 0 });

    expect(screen.getByTestId("patient-list-split")).toBeInTheDocument();
    expect(screen.getByTestId("patient-docs-split")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-row-demo")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(document.querySelector('[aria-label="Patients/Signals"]')).toHaveClass("is-collapsed");
    expect(document.querySelector('[aria-label="Document viewer"]')).toHaveClass("is-collapsed");
    expect(document.querySelector('[aria-label="Context documents"]')).not.toHaveClass("is-collapsed");
    expect(screen.getByTestId("patient-documents-empty")).toBeInTheDocument();
  });

  it("unmounts the document viewer when the right pane is closed", () => {
    renderWindow({ listRatio: 0.22, docsRatio: 0 });

    expect(screen.queryByTestId("document-viewer-empty")).not.toBeInTheDocument();
    expect(document.querySelector('[aria-label="Document viewer"]')).toHaveClass("is-collapsed");
    expect(screen.getByTestId("patient-documents-empty")).toBeInTheDocument();
    expect(screen.getByTestId("patient-list-split")).toBeInTheDocument();
    expect(screen.getByTestId("patient-docs-split")).toBeInTheDocument();
  });

  it("unmounts the PDF preview when the viewer pane collapses", () => {
    const withPdf: PatientRecord = {
      ...demo,
      documents: [
        {
          name: "note.pdf",
          link: "documents/note.pdf",
          text_link: "documents/note.extract.txt",
          source: "patient",
          media: "pdf",
        },
      ],
    };
    const props = {
      open: true,
      patients: [withPdf],
      selectedSignalId: "uploaded:demo/rec",
      listRatio: 0.22,
      docsRatio: 0.34,
      onLayoutChange: vi.fn() as (next: { list: number; docs: number }) => void,
      onLayoutCommit: vi.fn() as (next: { list: number; docs: number }) => void,
      onSelectSignal: vi.fn(),
      onUploadSignal: vi.fn(),
      onRefresh: vi.fn(),
      onClose: vi.fn(),
    };
    const view = render(<PatientContextWindow {...props} />);
    fireEvent.click(screen.getByTestId("patient-document-note.pdf"));
    expect(screen.getByTestId("patient-document-preview").tagName).toBe("OBJECT");

    view.rerender(<PatientContextWindow {...props} listRatio={0.22} docsRatio={0} />);
    expect(screen.queryByTestId("patient-document-preview")).not.toBeInTheDocument();
    expect(document.querySelector('[aria-label="Document viewer"]')).toHaveClass("is-collapsed");
    expect(screen.getByTestId("patient-docs-split")).toBeInTheDocument();
  });

  it("keeps the viewer open when the document list pane collapses", () => {
    const props = {
      open: true,
      patients: [withDocuments([note])],
      selectedSignalId: "uploaded:demo/rec",
      listRatio: 0.22,
      docsRatio: 0.34,
      onLayoutChange: vi.fn() as (next: { list: number; docs: number }) => void,
      onLayoutCommit: vi.fn() as (next: { list: number; docs: number }) => void,
      onSelectSignal: vi.fn(),
      onUploadSignal: vi.fn(),
      onRefresh: vi.fn(),
      onClose: vi.fn(),
    };
    const view = render(<PatientContextWindow {...props} />);
    fireEvent.click(screen.getByTestId("patient-document-note.txt"));
    expect(screen.getByTestId("patient-document-preview")).toBeInTheDocument();

    view.rerender(<PatientContextWindow {...props} listRatio={0.22} docsRatio={0.78} />);
    expect(screen.getByTestId("patient-document-preview")).toBeInTheDocument();
    expect(document.querySelector('[aria-label="Context documents"]')).toHaveClass("is-collapsed");
    expect(screen.queryByTestId("patient-document-note.txt")).not.toBeInTheDocument();
  });

  it("captures the pointer, applies the first position, and snaps onto the other split", () => {
    const previousCapture = HTMLElement.prototype.setPointerCapture;
    const capture = vi.fn();
    HTMLElement.prototype.setPointerCapture = capture;
    const props = renderWindow({ listRatio: 0.5, docsRatio: 0.2 });
    const body = document.querySelector(".patient-context-body") as HTMLElement;
    vi.spyOn(body, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      width: 1000,
      height: 600,
      top: 0,
      left: 0,
      bottom: 600,
      right: 1000,
      toJSON() {
        return {};
      },
    });

    const split = screen.getByTestId("patient-list-split");
    fireEvent.pointerDown(split, { clientX: 740, pointerId: 1 });
    expect(capture).toHaveBeenCalledWith(1);
    const live = vi.mocked(props.onLayoutChange).mock.calls.at(-1)?.[0] as { list: number; docs: number };
    expect(live.docs).toBe(0.2);
    expect(live.list).toBeCloseTo(0.74, 5);
    expect(screen.getByTestId("patient-context")).toHaveClass("is-dragging");

    fireEvent.pointerUp(split, { clientX: 740, pointerId: 1 });
    expect(props.onLayoutCommit).toHaveBeenCalledWith({ list: 0.8, docs: 0.2 });
    expect(screen.getByTestId("patient-context")).not.toHaveClass("is-dragging");
    HTMLElement.prototype.setPointerCapture = previousCapture;
  });

  it("snaps a list pane within 8% closed on release", () => {
    const props = renderWindow();
    const body = document.querySelector(".patient-context-body") as HTMLElement;
    vi.spyOn(body, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      width: 1000,
      height: 600,
      top: 0,
      left: 0,
      bottom: 600,
      right: 1000,
      toJSON() {
        return {};
      },
    });

    const split = screen.getByTestId("patient-list-split");
    fireEvent.pointerDown(split, { clientX: 40, pointerId: 1 });
    const live = vi.mocked(props.onLayoutChange).mock.calls.at(-1)?.[0] as { list: number; docs: number };
    expect(live.docs).toBe(0.34);
    expect(live.list).toBeCloseTo(0.04, 5);

    fireEvent.pointerUp(split, { clientX: 40, pointerId: 1 });
    expect(props.onLayoutCommit).toHaveBeenCalledWith({ list: 0, docs: 0.34 });
  });

  it("closes the upload dialog on Escape before the patient window", () => {
    const props = renderWindow();
    fireEvent.click(screen.getByTestId("patient-signal-upload-demo"));
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("patient-signal-upload-dialog")).not.toBeInTheDocument();
    expect(props.onClose).not.toHaveBeenCalled();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(props.onClose).toHaveBeenCalledTimes(1);
  });

  it("adds signal context from the Signal context Add documents button", async () => {
    vi.mocked(uploadSignalContext).mockResolvedValue({
      patient_id: "demo",
      signal_id: "uploaded:demo/rec",
      has_context: true,
      text: "age: 62\n",
      warning: "",
    });
    const props = renderWindow();
    expect(screen.getByTestId("signal-context-empty")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("signal-add-document"));
    const picker = screen.getByTestId("patient-signal-context-file") as HTMLInputElement;
    const noteFile = new File(["age: 62\n"], "note.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [noteFile] });
    fireEvent.change(picker);
    fireEvent.click(screen.getByTestId("patient-signal-context-upload"));
    await waitFor(() => expect(uploadSignalContext).toHaveBeenCalledWith("demo", "uploaded:demo/rec", noteFile));
    expect(props.onRefresh).toHaveBeenCalled();
    expect(screen.queryByTestId("signal-documents-upload-dialog")).not.toBeInTheDocument();
  });

  it("appends multi-select picks, skips duplicate files, and removes items with trash", () => {
    renderWindow();
    fireEvent.click(screen.getByTestId("patient-add-document"));
    const picker = screen.getByTestId("patient-document-upload") as HTMLInputElement;
    const first = new File(["one"], "one.txt", { type: "text/plain" });
    const second = new File(["two"], "two.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [first, second] });
    fireEvent.change(picker);
    Object.defineProperty(picker, "files", { configurable: true, value: [first] });
    fireEvent.change(picker);
    expect(screen.getByTestId("patient-documents-upload-item-one.txt")).toBeInTheDocument();
    expect(screen.getByTestId("patient-documents-upload-item-two.txt")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-documents-remove-one.txt"));
    expect(screen.queryByTestId("patient-documents-upload-item-one.txt")).not.toBeInTheDocument();
    expect(screen.getByTestId("patient-documents-upload-item-two.txt")).toBeInTheDocument();
  });

  it("uploads patient documents with one API call per file and closes on full success", async () => {
    vi.mocked(uploadPatientDocuments).mockResolvedValue({
      patient_id: "demo",
      documents: [],
      warnings: [],
    });
    const props = renderWindow();
    fireEvent.click(screen.getByTestId("patient-add-document"));
    const picker = screen.getByTestId("patient-document-upload") as HTMLInputElement;
    const alpha = new File(["a"], "alpha.txt", { type: "text/plain" });
    const beta = new File(["b"], "beta.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [alpha, beta] });
    fireEvent.change(picker);
    fireEvent.click(screen.getByTestId("patient-documents-upload-confirm"));
    await waitFor(() => expect(uploadPatientDocuments).toHaveBeenCalledTimes(2));
    expect(uploadPatientDocuments).toHaveBeenNthCalledWith(1, "demo", [alpha]);
    expect(uploadPatientDocuments).toHaveBeenNthCalledWith(2, "demo", [beta]);
    expect(props.onRefresh).toHaveBeenCalled();
    expect(screen.queryByTestId("patient-documents-upload-dialog")).not.toBeInTheDocument();
  });

  it("keeps the popup open with errors when some patient uploads fail", async () => {
    vi.mocked(uploadPatientDocuments)
      .mockResolvedValueOnce({ patient_id: "demo", documents: [note], warnings: [] })
      .mockRejectedValueOnce(new Error("upload failed"));
    const props = renderWindow();
    fireEvent.click(screen.getByTestId("patient-add-document"));
    const picker = screen.getByTestId("patient-document-upload") as HTMLInputElement;
    const good = new File(["ok"], "good.txt", { type: "text/plain" });
    const bad = new File(["no"], "bad.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [good, bad] });
    fireEvent.change(picker);
    fireEvent.click(screen.getByTestId("patient-documents-upload-confirm"));
    await waitFor(() => expect(uploadPatientDocuments).toHaveBeenCalledTimes(2));
    expect(props.onRefresh).toHaveBeenCalled();
    expect(screen.getByTestId("patient-documents-upload-dialog")).toBeInTheDocument();
    expect(screen.getByTestId("patient-documents-upload-item-bad.txt")).toHaveTextContent("upload failed");
    expect(screen.queryByTestId("patient-documents-upload-item-good.txt")).not.toBeInTheDocument();
  });

  it("uploads signal context files sequentially with one API call per file", async () => {
    vi.mocked(uploadSignalContext).mockResolvedValue({
      patient_id: "demo",
      signal_id: "uploaded:demo/rec",
      has_context: true,
      text: "age: 62\n",
      warning: "",
    });
    renderWindow();
    fireEvent.click(screen.getByTestId("signal-add-document"));
    const picker = screen.getByTestId("patient-signal-context-file") as HTMLInputElement;
    const first = new File(["a"], "ctx-a.txt", { type: "text/plain" });
    const second = new File(["b"], "ctx-b.txt", { type: "text/plain" });
    Object.defineProperty(picker, "files", { configurable: true, value: [first, second] });
    fireEvent.change(picker);
    fireEvent.click(screen.getByTestId("patient-signal-context-upload"));
    await waitFor(() => expect(uploadSignalContext).toHaveBeenCalledTimes(2));
    expect(uploadSignalContext).toHaveBeenNthCalledWith(1, "demo", "uploaded:demo/rec", first);
    expect(uploadSignalContext).toHaveBeenNthCalledWith(2, "demo", "uploaded:demo/rec", second);
  });

  it("renders a markdown patient note and a markdown signal context", async () => {
    const uploaded = vi.mocked(fetchUploadedDocumentText);
    const signal = vi.mocked(fetchSignalContext);
    const previousUpload = uploaded.getMockImplementation();
    const previousSignal = signal.getMockImplementation();
    uploaded.mockImplementation(async () => "# Title\n\n- one\n<script>alert(1)</script>");
    signal.mockImplementation(async () => ({
      patient_id: "demo",
      signal_id: "uploaded:demo/rec",
      text: "## Limits\n\n- alpha\n",
      has_original: true,
      original_format: "markdown",
    }));
    try {
      const markdownNote: PatientDocument = {
        name: "facts.md",
        link: "documents/facts.md",
        text_link: "documents/facts.md",
        source: "patient",
        media: "text",
        original_format: "markdown",
      };
      renderWindow({ patients: [withDocuments([markdownNote])] });
      fireEvent.click(screen.getByTestId("patient-document-facts.md"));
      await waitFor(() => {
        const preview = screen.getByTestId("patient-document-preview");
        expect(preview.tagName).toBe("DIV");
        expect(preview.querySelector("h1")).toHaveTextContent("Title");
        expect(preview.querySelector("li")).toHaveTextContent("one");
        expect(preview.querySelector("script")).toBeNull();
      });
      cleanup();

      renderWindow({ patients: [withContext(demo, true)] });
      fireEvent.click(screen.getByTestId("patient-signal-context-uploaded:demo/rec"));
      await waitFor(() => {
        const preview = screen.getByTestId("patient-document-preview");
        expect(preview.querySelector("h2")).toHaveTextContent("Limits");
        expect(preview.querySelector("li")).toHaveTextContent("alpha");
      });
    } finally {
      if (previousUpload) {
        uploaded.mockImplementation(previousUpload);
      }
      if (previousSignal) {
        signal.mockImplementation(previousSignal);
      }
    }
  });

  it("previews signal context in the document viewer", async () => {
    renderWindow({ patients: [withContext(demo, true)] });
    fireEvent.click(screen.getByTestId("patient-signal-context-uploaded:demo/rec"));
    expect(await screen.findByTestId("patient-document-preview")).toHaveTextContent("age: 62");
    expect(screen.getByTestId("patient-document-mode-toggle")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-context-uploaded:demo/rec")).toHaveClass("is-selected");
  });

  it("edits and saves signal context with the same editor as patient documents", async () => {
    const props = renderWindow({ patients: [withContext(demo, true)] });
    fireEvent.click(screen.getByTestId("patient-signal-context-uploaded:demo/rec"));
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    const editor = await screen.findByTestId("patient-document-editor");
    await waitFor(() => expect(editor).toHaveValue("age: 62\n"));
    fireEvent.change(editor, { target: { value: "age: 71\n" } });
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    await waitFor(() => {
      expect(saveSignalContextText).toHaveBeenCalledWith("demo", "uploaded:demo/rec", "age: 71\n");
    });
    expect(savePatientDocumentText).not.toHaveBeenCalled();
    expect(props.onRefresh).toHaveBeenCalled();
    expect(await screen.findByTestId("patient-document-preview")).toHaveTextContent("age: 71");
  });

  it("deletes signal context after a warning", async () => {
    vi.mocked(deleteSignalContext).mockResolvedValue({
      deleted: "uploaded:demo/rec",
      patient_id: "demo",
    });
    renderWindow({ patients: [withContext(demo, true)] });
    fireEvent.click(screen.getByTestId("patient-signal-delete-context-uploaded:demo/rec"));
    expect(screen.getByTestId("patient-item-dialog")).toHaveTextContent("Delete context?");
    fireEvent.click(screen.getByTestId("patient-item-delete-confirm"));
    await waitFor(() => expect(deleteSignalContext).toHaveBeenCalledWith("demo", "uploaded:demo/rec"));
  });

  it("edits a patient document, saves from the editor, and reverts to the upload", async () => {
    const props = renderWindow({
      patients: [withDocuments([note, otherNote])],
      selectedSignalId: "uploaded:demo/rec",
    });
    fireEvent.click(screen.getByTestId("patient-document-note.txt"));
    const toggle = screen.getByTestId("patient-document-mode-toggle");
    expect(toggle).toHaveAttribute("aria-checked", "false");
    expect(toggle).toHaveClass("is-right");
    expect((await screen.findByTestId("patient-document-preview")).textContent).toBe("ward note");

    fireEvent.click(toggle);
    const editor = await screen.findByTestId("patient-document-editor");
    await waitFor(() => expect(editor).toHaveValue("ward note"));
    expect(screen.getByTestId("patient-document-mode-toggle")).toHaveAttribute("aria-checked", "true");
    expect(screen.getByTestId("patient-document-mode-toggle")).toHaveClass("is-left");
    expect(screen.queryByTestId("patient-document-preview")).not.toBeInTheDocument();

    editor.focus();
    const cleanSave = new KeyboardEvent("keydown", { key: "s", ctrlKey: true, bubbles: true, cancelable: true });
    window.dispatchEvent(cleanSave);
    expect(cleanSave.defaultPrevented).toBe(true);
    expect(savePatientDocumentText).not.toHaveBeenCalled();

    screen.getByRole("button", { name: "Close" }).focus();
    fireEvent.change(editor, { target: { value: "edited note" } });
    const renameSave = new KeyboardEvent("keydown", { key: "s", ctrlKey: true, bubbles: true, cancelable: true });
    window.dispatchEvent(renameSave);
    expect(renameSave.defaultPrevented).toBe(false);
    expect(savePatientDocumentText).not.toHaveBeenCalled();
    expect(screen.getByTestId("patient-document-dirty")).toHaveClass("is-visible");

    editor.focus();
    window.dispatchEvent(new KeyboardEvent("keydown", { key: "s", ctrlKey: true, bubbles: true, cancelable: true }));
    await waitFor(() => {
      expect(savePatientDocumentText).toHaveBeenCalledWith("demo", "documents/note.txt", "edited note");
    });
    expect(props.onRefresh).toHaveBeenCalled();
    expect(screen.getByTestId("patient-document-dirty")).not.toHaveClass("is-visible");

    fireEvent.change(screen.getByTestId("patient-document-editor"), { target: { value: "edited again" } });
    fireEvent.click(screen.getByTestId("patient-document-revert"));
    await waitFor(() => expect(resetPatientDocumentText).toHaveBeenCalledWith("demo", "documents/note.txt"));
    await waitFor(() => expect(screen.getByTestId("patient-document-editor")).toHaveValue("uploaded note"));
    expect(savePatientDocumentText).toHaveBeenCalledTimes(1);

    fireEvent.change(screen.getByTestId("patient-document-editor"), { target: { value: "leave edit" } });
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    await waitFor(() => {
      expect(savePatientDocumentText).toHaveBeenCalledWith("demo", "documents/note.txt", "leave edit");
    });
    expect(screen.getByTestId("patient-document-preview").textContent).toBe("leave edit");
    expect(screen.getByTestId("patient-document-mode-toggle")).toHaveAttribute("aria-checked", "false");

    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    const editorAgain = await screen.findByTestId("patient-document-editor");
    fireEvent.change(editorAgain, { target: { value: "switched" } });
    fireEvent.click(screen.getByTestId("patient-document-other.txt"));
    await waitFor(() => {
      expect(savePatientDocumentText).toHaveBeenCalledWith("demo", "documents/note.txt", "switched");
    });
    expect(screen.getByTestId("patient-document-other.txt")).toHaveClass("is-selected");
    expect(screen.getByTestId("patient-document-note.txt")).not.toHaveClass("is-selected");
  });

  it("shows the PDF again when edit mode closes without changes", async () => {
    renderWindow({
      patients: [withDocuments([{
        name: "note.pdf",
        link: "documents/note.pdf",
        text_link: "documents/note.extract.txt",
        source: "patient",
        media: "pdf",
      }])],
      selectedSignalId: "uploaded:demo/rec",
    });
    fireEvent.click(screen.getByTestId("patient-document-note.pdf"));
    expect(screen.getByTestId("patient-document-preview").tagName).toBe("OBJECT");
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    const editor = await screen.findByTestId("patient-document-editor");
    await waitFor(() => expect(editor).toHaveValue("ward note"));
    expect(screen.queryByTestId("patient-document-preview")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    await waitFor(() => expect(screen.getByTestId("patient-document-preview").tagName).toBe("OBJECT"));
    expect(savePatientDocumentText).not.toHaveBeenCalled();
  });

  it("stays on the document when the save fails", async () => {
    vi.mocked(savePatientDocumentText).mockRejectedValueOnce(new Error("nope"));
    renderWindow({
      patients: [withDocuments([note, otherNote])],
      selectedSignalId: "uploaded:demo/rec",
    });
    fireEvent.click(screen.getByTestId("patient-document-note.txt"));
    fireEvent.click(screen.getByTestId("patient-document-mode-toggle"));
    const editor = await screen.findByTestId("patient-document-editor");
    await waitFor(() => expect(editor).toHaveValue("ward note"));
    fireEvent.change(editor, { target: { value: "unsaved" } });
    fireEvent.click(screen.getByTestId("patient-document-other.txt"));
    expect(await screen.findByTestId("patient-context-error")).toHaveTextContent("nope");
    expect(screen.getByTestId("patient-document-editor")).toHaveValue("unsaved");
    expect(screen.getByTestId("patient-document-note.txt")).toHaveClass("is-selected");
    expect(screen.getByTestId("patient-document-other.txt")).not.toHaveClass("is-selected");
  });
});
