import { useState } from "react";
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import type { PatientRecord } from "../src/types";

const mocks = vi.hoisted(() => ({
  assignPatientValues: vi.fn(),
  clearDiagnosisRuleCache: vi.fn(),
  fetchDiagnosisRuleCache: vi.fn(),
  fetchPatientAssignmentCache: vi.fn(),
  savePatientAssignmentCache: vi.fn(),
  fetchUploadedDocumentText: vi.fn(async () => ""),
  fetchSignalContext: vi.fn(async () => ({
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    text: "age: 62\n",
    has_original: true,
  })),
}));

vi.mock("../src/services/api", () => ({
  assignPatientValues: mocks.assignPatientValues,
  clearDiagnosisRuleCache: mocks.clearDiagnosisRuleCache,
  fetchDiagnosisRuleCache: mocks.fetchDiagnosisRuleCache,
  fetchPatientAssignmentCache: mocks.fetchPatientAssignmentCache,
  savePatientAssignmentCache: mocks.savePatientAssignmentCache,
  fetchUploadedDocumentText: mocks.fetchUploadedDocumentText,
  fetchSignalContext: mocks.fetchSignalContext,
  uploadedDocumentUrl: (link: string) => `/api/uploaded/documents/${link.split(/[/\\]/).pop() || link}`,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

import { DiagnosePatientWindow } from "../src/components/home/DiagnosePatientWindow";
import {
  DEFAULT_DIAGNOSE_KB_RATIO,
  DEFAULT_DIAGNOSE_SIGNAL_RATIO,
  SNAP_GRAPH_PANE_EDGE_RATIO,
  threePaneColumnTemplate,
} from "../src/utils/uiPreferences";

const ageRow = {
  node_name: "age",
  label: "Age",
  datatype: "number",
  subject_key: "age",
  description: "Age in years",
  value: 70,
  quotes: ["The patient is 70 years old."],
};

const patients: PatientRecord[] = [
  {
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
            has_context: false,
          },
        ],
      },
    ],
  },
];

const onAccept = vi.fn();
const onClose = vi.fn();

function renderDiagnose(props: Partial<Parameters<typeof DiagnosePatientWindow>[0]> = {}) {
  return render(
    <DiagnosePatientWindow
      open
      patients={patients}
      graphPath="a.graphml"
      onAccept={onAccept}
      onClose={onClose}
      {...props}
    />,
  );
}

function openPicker() {
  fireEvent.click(screen.getByTestId("diagnose-open-picker"));
  expect(screen.getByTestId("diagnose-picker-dialog")).toBeInTheDocument();
}

async function selectPatientAndSignal(
  patientId = "demo",
  signalId = "uploaded:demo/rec",
) {
  openPicker();
  fireEvent.click(screen.getByTestId(`patient-row-${patientId}`));
  fireEvent.click(screen.getByTestId(`patient-signal-file-${signalId}`));
  await waitFor(() => {
    expect(screen.getByTestId("diagnose-assign")).toBeEnabled();
  });
}

function mockDiagnoseSplitBounds() {
  const split = document.querySelector(".diagnose-patient-split") as HTMLElement;
  vi.spyOn(split, "getBoundingClientRect").mockReturnValue({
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
  return split;
}

describe("DiagnosePatientWindow assignment cache", () => {
  it("shows Clear rule cache only for a signal that has one, then hides it", async () => {
    const onRuleCacheCleared = vi.fn();
    mocks.fetchDiagnosisRuleCache.mockResolvedValue(["uploaded:demo/rec"]);
    renderDiagnose({ onRuleCacheCleared });
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();

    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    const clear = await screen.findByRole("button", { name: "Clear rule cache" });
    expect(mocks.fetchDiagnosisRuleCache).toHaveBeenCalledWith({
      graphPath: "a.graphml",
      patientId: "demo",
    });
    fireEvent.click(clear);
    await waitFor(() => {
      expect(mocks.clearDiagnosisRuleCache).toHaveBeenCalledWith({
        graphPath: "a.graphml",
        patientId: "demo",
        signalId: "uploaded:demo/rec",
      });
    });
    expect(onRuleCacheCleared).toHaveBeenCalledWith("uploaded:demo/rec");
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();
  });

  beforeEach(() => {
    onAccept.mockReset();
    onClose.mockReset();
    mocks.fetchPatientAssignmentCache.mockReset();
    mocks.fetchPatientAssignmentCache.mockResolvedValue(null);
    mocks.assignPatientValues.mockReset();
    mocks.assignPatientValues.mockResolvedValue({ assignments: [ageRow] });
    mocks.savePatientAssignmentCache.mockReset();
    mocks.savePatientAssignmentCache.mockImplementation(async ({ assignments }) => ({ assignments }));
    mocks.clearDiagnosisRuleCache.mockReset();
    mocks.clearDiagnosisRuleCache.mockResolvedValue({ deleted_rules: 1 });
    mocks.fetchDiagnosisRuleCache.mockReset();
    mocks.fetchDiagnosisRuleCache.mockResolvedValue([]);
    mocks.fetchUploadedDocumentText.mockReset();
    mocks.fetchUploadedDocumentText.mockResolvedValue("");
    mocks.fetchSignalContext.mockReset();
    mocks.fetchSignalContext.mockResolvedValue({
      patient_id: "demo",
      signal_id: "uploaded:demo/rec",
      text: "age: 62\n",
      has_original: true,
    });
  });

  afterEach(() => {
    cleanup();
  });

  it("opens a long document in the chosen-context pane", async () => {
    mocks.fetchUploadedDocumentText.mockResolvedValue(`${"paragraph\n".repeat(40)}end`);
    const withDoc: PatientRecord[] = [{
      ...patients[0],
      documents: [{
        name: "note.txt",
        link: "note.txt",
        text_link: "note.txt",
        source: "patient",
        media: "text",
      }],
    }];
    renderDiagnose({ patients: withDoc });
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    fireEvent.click(screen.getByTestId("diagnose-document-note.txt"));
    const preview = await screen.findByTestId("diagnose-document-preview");
    expect(preview).toHaveTextContent("end");
    expect(preview.closest('[aria-label="Chosen context"]')).not.toBeNull();
    expect(preview.closest(".diagnose-choice-list")).toBeNull();
    fireEvent.click(screen.getByTestId("diagnose-document-note.txt"));
    expect(screen.queryByTestId("diagnose-document-preview")).not.toBeInTheDocument();
  });

  it("reports patient and signal picks against the active knowledge base", () => {
    const onSelectionChange = vi.fn();
    function Harness() {
      const [selection, setSelection] = useState({ graphPath: "a.graphml", patientId: "", signalId: "" });
      return (
        <DiagnosePatientWindow
          open
          patients={patients}
          graphPath={selection.graphPath}
          patientId={selection.patientId}
          signalId={selection.signalId}
          onSelectionChange={(next) => {
            onSelectionChange(next);
            setSelection(next);
          }}
          onAccept={onAccept}
          onClose={onClose}
        />
      );
    }
    render(<Harness />);
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("a.graphml");
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    expect(onSelectionChange).toHaveBeenCalledWith({
      graphPath: "a.graphml",
      patientId: "demo",
      signalId: "",
    });
    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:demo/rec"));
    expect(onSelectionChange).toHaveBeenLastCalledWith({
      graphPath: "a.graphml",
      patientId: "demo",
      signalId: "uploaded:demo/rec",
    });
  });

  it("restores the saved knowledge base, patient, and signal", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose({
      patientId: "demo",
      signalId: "uploaded:demo/rec",
    });
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("a.graphml");
    expect(screen.getByTestId("diagnose-open-picker")).toHaveTextContent("demo · rec");
    openPicker();
    expect(screen.getByTestId("patient-row-demo")).toHaveClass("is-selected");
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveClass("is-selected");
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
  });

  it("keeps the selected signal when the same patient is clicked again", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    const calls = mocks.fetchPatientAssignmentCache.mock.calls.length;
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveClass("is-selected");
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(mocks.fetchPatientAssignmentCache).toHaveBeenCalledTimes(calls);
  });

  it("clears a signal that the next patient does not own", async () => {
    const other: PatientRecord = {
      id: "other",
      name: "other",
      kind: "user",
      signal_ids: ["uploaded:other/rec"],
      documents: [],
      datasets: [
        {
          name: "other",
          records: [
            {
              name: "rec",
              dataset: "other",
              source_kind: "uploaded",
              signal_id: "uploaded:other/rec",
              selectable: true,
              label: "other-rec",
              relative_path: "uploaded/other/rec",
            },
          ],
        },
      ],
    };
    renderDiagnose({ patients: [patients[0], other] });
    await selectPatientAndSignal();
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-other"));
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-file-uploaded:other/rec")).not.toHaveClass("is-selected");
    expect(screen.getByTestId("diagnose-assign")).toBeDisabled();
  });

  it("opens a context document while a signal stays selected", async () => {
    mocks.fetchUploadedDocumentText.mockResolvedValue("admission note");
    const withDoc: PatientRecord[] = [{
      ...patients[0],
      documents: [{
        name: "note.txt",
        link: "note.txt",
        text_link: "note.txt",
        source: "patient",
        media: "text",
      }],
    }];
    renderDiagnose({ patients: withDoc });
    await selectPatientAndSignal();
    fireEvent.click(screen.getByTestId("diagnose-document-note.txt"));
    expect(await screen.findByTestId("diagnose-document-preview")).toHaveTextContent("admission note");
    openPicker();
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveClass("is-selected");
  });

  it("lists the selected recording context with the patient documents", async () => {
    const withBoth: PatientRecord[] = [{
      ...patients[0],
      documents: [{
        name: "note.txt",
        link: "note.txt",
        text_link: "note.txt",
        source: "patient",
        media: "text",
      }],
      datasets: [{
        ...patients[0].datasets[0],
        records: [{ ...patients[0].datasets[0].records[0], has_context: true }],
      }],
    }];
    renderDiagnose({ patients: withBoth });
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    expect(screen.getByTestId("diagnose-document-note.txt")).toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-document-context")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:demo/rec"));
    fireEvent.click(screen.getByTestId("diagnose-document-context"));
    expect(await screen.findByTestId("diagnose-document-preview")).toHaveTextContent("age: 62");
    expect(mocks.fetchSignalContext).toHaveBeenCalledWith("demo", "uploaded:demo/rec");
  });

  it("opens a PDF context document in the chosen-context pane", async () => {
    const withPdf: PatientRecord[] = [{
      ...patients[0],
      documents: [{
        name: "scan.pdf",
        link: "documents/scan.pdf",
        text_link: "documents/scan.txt",
        source: "patient",
        media: "pdf",
      }],
    }];
    renderDiagnose({ patients: withPdf });
    openPicker();
    fireEvent.click(screen.getByTestId("patient-row-demo"));
    fireEvent.click(screen.getByTestId("diagnose-document-scan.pdf"));
    const preview = await screen.findByTestId("diagnose-document-preview");
    expect(preview.tagName.toLowerCase()).toBe("object");
    expect(preview).toHaveAttribute("data", "/api/uploaded/documents/scan.pdf");
    expect(preview.closest('[aria-label="Chosen context"]')).not.toBeNull();
    expect(preview.closest(".diagnose-choice-list")).toBeNull();
    expect(screen.queryByText("This PDF is included when context is extracted.")).not.toBeInTheDocument();
  });

  it("loads results for the active knowledge base only", async () => {
    mocks.fetchPatientAssignmentCache.mockImplementation(async ({ graphPath }: { graphPath: string }) => {
      if (graphPath === "a.graphml") {
        return { assignments: [ageRow] };
      }
      return null;
    });
    function Harness({ graphPath }: { graphPath: string }) {
      const [selection, setSelection] = useState({
        graphPath,
        patientId: "demo",
        signalId: "uploaded:demo/rec",
      });
      return (
        <DiagnosePatientWindow
          open
          patients={patients}
          graphPath={graphPath}
          patientId={selection.patientId}
          signalId={selection.signalId}
          onSelectionChange={setSelection}
          onAccept={onAccept}
          onClose={onClose}
        />
      );
    }
    const { rerender } = render(<Harness graphPath="a.graphml" />);
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    rerender(<Harness graphPath="b.graphml" />);
    expect(await screen.findByTestId("diagnose-extract-hint")).toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-value-age")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("b.graphml");
    rerender(<Harness graphPath="a.graphml" />);
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(screen.queryByTestId("diagnose-extract-hint")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("a.graphml");
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
  });

  it("fills rows from the cache for the selected patient and signal", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(screen.getByTestId("diagnose-accept")).toBeEnabled();
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
  });

  it("assigns without a popup when there is no cache", async () => {
    renderDiagnose();
    await selectPatientAndSignal();
    expect(screen.getByTestId("diagnose-assign")).toHaveTextContent("Extract Context from Documents");
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    expect(screen.queryByTestId("diagnose-overwrite-confirm")).not.toBeInTheDocument();
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(mocks.assignPatientValues).toHaveBeenCalledWith({
      graphPath: "a.graphml",
      patientId: "demo",
      signalId: "uploaded:demo/rec",
      costLimitUsd: 2,
    });
  });

  it("an empty assign cost field sends null, not 0", async () => {
    renderDiagnose();
    await selectPatientAndSignal();
    fireEvent.change(screen.getByTestId("diagnose-assign-cost"), { target: { value: "" } });
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(mocks.assignPatientValues).toHaveBeenCalledWith(expect.objectContaining({
      costLimitUsd: null,
    }));
  });

  it("asks before overwriting cached values", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    expect(screen.getByTestId("diagnose-overwrite-confirm")).toBeInTheDocument();
    expect(screen.getByText("Overwrite extracted values?")).toBeInTheDocument();
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
    fireEvent.click(screen.getByTestId("diagnose-overwrite-cancel"));
    expect(screen.queryByTestId("diagnose-overwrite-confirm")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-patient-window")).toBeInTheDocument();
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
  });

  it("closes the overwrite confirm on Escape without closing Diagnose", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    expect(screen.getByTestId("diagnose-overwrite-confirm")).toBeInTheDocument();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("diagnose-overwrite-confirm")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-patient-window")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });

  it("overwrites the cache after confirm", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    mocks.assignPatientValues.mockResolvedValue({
      assignments: [{ ...ageRow, value: 62, quotes: ["The patient is 62 years old."] }],
    });
    renderDiagnose();
    await selectPatientAndSignal();
    await screen.findByTestId("diagnose-value-age");
    const ruleCacheCalls = mocks.fetchDiagnosisRuleCache.mock.calls.length;
    fireEvent.click(screen.getByTestId("diagnose-assign"));
    fireEvent.click(screen.getByTestId("diagnose-overwrite-confirm-button"));
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("62");
    expect(screen.getByText("The patient is 62 years old.")).toBeInTheDocument();
    expect(mocks.assignPatientValues).toHaveBeenCalledTimes(1);
    expect(screen.queryByTestId("diagnose-overwrite-confirm")).not.toBeInTheDocument();
    await waitFor(() => {
      expect(mocks.fetchDiagnosisRuleCache.mock.calls.length).toBeGreaterThan(ruleCacheCalls);
    });
  });

  it("puts Accept in the header with the Start Run class and Extract at the top of results", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    await screen.findByTestId("diagnose-value-age");
    const title = screen.getByRole("heading", { name: "Diagnose Patient" });
    const extract = screen.getByTestId("diagnose-assign");
    const accept = screen.getByTestId("diagnose-accept");
    const close = screen.getByRole("button", { name: "Close" });
    expect(extract).toHaveTextContent("Extract Context from Documents");
    expect(extract.closest(".diagnose-patient-results")).not.toBeNull();
    expect(accept).toHaveAttribute("type", "submit");
    expect(accept).toHaveClass("kb-run-btn", "is-start");
    expect(accept).toHaveAttribute("title", "Accept");
    expect(close).toHaveAttribute("title", "Close");
    expect(screen.getByTestId("diagnose-open-picker")).toHaveAttribute("title", "Choose a patient and signal");
    expect(extract).toHaveAttribute("title", "Extract Context from Documents");
    expect(title.compareDocumentPosition(accept) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    expect(accept.compareDocumentPosition(close) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy();
    const header = title.closest(".diagnose-patient-header");
    expect(header).not.toBeNull();
    expect(header!).toContainElement(accept);
    expect(header!).toContainElement(close);
    fireEvent.submit(screen.getByTestId("diagnose-patient-form"));
    await waitFor(() => {
      expect(onAccept).toHaveBeenCalled();
    });
  });

  it("saves the cache on Accept", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    const age = await screen.findByTestId("diagnose-value-age");
    fireEvent.change(age, { target: { value: "71" } });
    fireEvent.click(screen.getByTestId("diagnose-accept"));
    await waitFor(() => {
      expect(mocks.savePatientAssignmentCache).toHaveBeenCalledWith({
        graphPath: "a.graphml",
        patientId: "demo",
        signalId: "uploaded:demo/rec",
        assignments: [{ ...ageRow, value: "71", quotes: [], spans: [] }],
      });
    });
    expect(onAccept).toHaveBeenCalledWith({
      graphPath: "a.graphml",
      signalId: "uploaded:demo/rec",
      values: { age: 71 },
    });
  });

  it("keeps Diagnose open when saving the cache fails", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    mocks.savePatientAssignmentCache.mockRejectedValue(new Error("disk full"));
    renderDiagnose();
    await selectPatientAndSignal();
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-accept"));
    expect(await screen.findByTestId("diagnose-patient-error")).toHaveTextContent("disk full");
    expect(onAccept).not.toHaveBeenCalled();
    expect(screen.getByTestId("diagnose-patient-window")).toBeInTheDocument();
  });

  it("lists signals in the same patient/signal tree as Manage Patient Context", () => {
    renderDiagnose();
    openPicker();
    fireEvent.click(screen.getByTestId("diagnose-picker-unfold-all"));
    expect(screen.getByTestId("patient-node-demo")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-signal-file-uploaded:demo/rec"));
    expect(screen.queryByTestId("diagnose-picker-dialog")).not.toBeInTheDocument();
    openPicker();
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toHaveClass("is-selected");
  });

  it("renders the diagnose picker tree without edit controls", () => {
    renderDiagnose();
    openPicker();
    expect(screen.queryByTestId("patient-add")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-upload-demo")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-edit-demo")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-delete-demo")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-edit-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-delete-uploaded:demo/rec")).not.toBeInTheDocument();
  });

  it("does not select a corrupt signal from the picker tree", () => {
    const corruptPatients: PatientRecord[] = [{
      ...patients[0],
      datasets: [{
        ...patients[0].datasets[0],
        records: [{
          ...patients[0].datasets[0].records[0],
          selectable: false,
          corrupt_reason: "npy missing",
          signal_id: "uploaded:demo/bad",
        }],
      }],
    }];
    renderDiagnose({ patients: corruptPatients });
    openPicker();
    fireEvent.click(screen.getByTestId("diagnose-picker-unfold-all"));
    expect(screen.getByText(/corrupted: npy missing/)).toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:demo/bad")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-assign")).toBeDisabled();
  });

  it("shift-clicks fold all patients in the picker tree", () => {
    const other: PatientRecord = {
      id: "other",
      name: "other",
      kind: "user",
      signal_ids: ["uploaded:other/rec"],
      documents: [],
      datasets: [{
        name: "other",
        records: [{
          name: "rec",
          dataset: "other",
          source_kind: "uploaded",
          signal_id: "uploaded:other/rec",
          selectable: true,
          label: "other-rec",
          relative_path: "uploaded/other/rec",
        }],
      }],
    };
    renderDiagnose({ patients: [patients[0], other] });
    openPicker();
    fireEvent.click(screen.getByTestId("diagnose-picker-unfold-all"));
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.getByTestId("patient-signal-file-uploaded:other/rec")).toBeInTheDocument();
    fireEvent.click(screen.getByTestId("diagnose-picker-fold-all"));
    expect(screen.queryByTestId("patient-signal-file-uploaded:demo/rec")).not.toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:other/rec")).not.toBeInTheDocument();
    fireEvent.click(screen.getByTestId("patient-fold-demo"), { shiftKey: true });
    expect(screen.getByTestId("patient-signal-file-uploaded:demo/rec")).toBeInTheDocument();
    expect(screen.queryByTestId("patient-signal-file-uploaded:other/rec")).not.toBeInTheDocument();
  });

  it("renders the same three panes in clinician and developer mode", () => {
    const { unmount } = renderDiagnose({ hideKb: true, graphPath: "b.graphml" });
    expect(screen.queryByTestId("diagnose-kb-file-a.graphml")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-kb-split")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-picks-split")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-open-picker")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("b.graphml");
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-assign")).toBeInTheDocument();
    expect(document.querySelector('[aria-label="Context"]')).toHaveClass("patient-context-pane");
    expect(document.querySelector('[aria-label="Chosen context"]')).toHaveClass("patient-context-pane");
    unmount();
    renderDiagnose({ graphPath: "b.graphml" });
    expect(screen.queryByTestId("diagnose-kb-file-a.graphml")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-open-picker")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-active-kb")).toHaveTextContent("b.graphml");
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
  });

  it("hides cache wording in clinician mode", async () => {
    mocks.fetchDiagnosisRuleCache.mockResolvedValue(["uploaded:demo/rec"]);
    renderDiagnose({ hideKb: true });
    await selectPatientAndSignal();
    openPicker();
    expect(screen.queryByRole("button", { name: "Clear rule cache" })).not.toBeInTheDocument();
    expect(screen.queryByText(/cache/i)).not.toBeInTheDocument();
  });

  it("unmounts the context pane when the left column is closed", () => {
    renderDiagnose({
      kbRatio: 0,
      signalRatio: 0.34,
      onLayoutChange: vi.fn(),
    });
    expect(screen.queryByTestId("diagnose-open-picker")).not.toBeInTheDocument();
    expect(document.querySelector('[aria-label="Context"]')).toHaveClass("is-collapsed");
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
  });

  it("unmounts the results pane when the right column is closed", () => {
    renderDiagnose({
      kbRatio: 0.34,
      signalRatio: 0,
      onLayoutChange: vi.fn(),
    });
    expect(screen.queryByTestId("diagnose-assign")).not.toBeInTheDocument();
    expect(document.querySelector('[aria-label="Results"]')).toHaveClass("is-collapsed");
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
  });

  it("unmounts the chosen-context pane when the center column is closed", () => {
    renderDiagnose({
      kbRatio: 0.5,
      signalRatio: 0.5,
      onLayoutChange: vi.fn(),
    });
    expect(document.querySelector('[aria-label="Chosen context"]')).toHaveClass("is-collapsed");
    expect(screen.getByTestId("diagnose-context-split")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-results-split")).toBeInTheDocument();
  });

  it("opens a saved picks layout without a white screen", () => {
    renderDiagnose({
      picksRatio: 0,
      kbRatio: 0.41,
      signalRatio: 0.29,
      onLayoutChange: vi.fn(),
    });
    const split = document.querySelector(".diagnose-patient-split") as HTMLElement;
    expect(split.style.gridTemplateColumns).toBe(threePaneColumnTemplate(0.41, 0.29));
    expect(screen.getByTestId("diagnose-open-picker")).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-assign")).toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-picks-split")).not.toBeInTheDocument();
  });

  it("falls back to default column widths for unknown split keys", () => {
    renderDiagnose({
      picksRatio: 0,
      onLayoutChange: vi.fn(),
    });
    const split = document.querySelector(".diagnose-patient-split") as HTMLElement;
    expect(split.style.gridTemplateColumns).toBe(
      threePaneColumnTemplate(DEFAULT_DIAGNOSE_KB_RATIO, DEFAULT_DIAGNOSE_SIGNAL_RATIO),
    );
    expect(screen.getByTestId("diagnose-patient-window")).toBeInTheDocument();
  });

  it("captures the pointer, applies the first position, and snaps onto the other split", () => {
    const previousCapture = HTMLElement.prototype.setPointerCapture;
    const capture = vi.fn();
    HTMLElement.prototype.setPointerCapture = capture;
    const onLayoutChange = vi.fn();
    const onLayoutCommit = vi.fn();
    renderDiagnose({
      picksRatio: 0.5,
      kbRatio: 0.5,
      signalRatio: 0.2,
      onLayoutChange,
      onLayoutCommit,
    });
    mockDiagnoseSplitBounds();

    const split = screen.getByTestId("diagnose-context-split");
    fireEvent.pointerDown(split, { clientX: 740, pointerId: 1 });
    expect(capture).toHaveBeenCalledWith(1);
    const live = onLayoutChange.mock.calls.at(-1)?.[0] as { picks: number; kb: number; signal: number };
    expect(live.signal).toBe(0.2);
    expect(live.kb).toBeCloseTo(0.74, 5);
    expect(screen.getByTestId("diagnose-patient-window")).toHaveClass("is-dragging");
    expect(screen.getByTestId("diagnose-patient-window")).toHaveClass("is-dragging-ew");

    fireEvent.pointerUp(split, { clientX: 740, pointerId: 1 });
    expect(onLayoutCommit).toHaveBeenCalledWith({ picks: 0.5, kb: 0.8, signal: 0.2 });
    expect(screen.getByTestId("diagnose-patient-window")).not.toHaveClass("is-dragging");
    HTMLElement.prototype.setPointerCapture = previousCapture;
  });

  it("snaps a context pane within 8% closed on release", () => {
    const onLayoutChange = vi.fn();
    const onLayoutCommit = vi.fn();
    renderDiagnose({
      picksRatio: 0.5,
      kbRatio: 0.5,
      signalRatio: 0.34,
      onLayoutChange,
      onLayoutCommit,
    });
    mockDiagnoseSplitBounds();

    const split = screen.getByTestId("diagnose-context-split");
    fireEvent.pointerDown(split, { clientX: 40, pointerId: 1 });
    const live = onLayoutChange.mock.calls.at(-1)?.[0] as { kb: number; signal: number };
    expect(live.signal).toBe(0.34);
    expect(live.kb).toBeCloseTo(0.04, 5);

    fireEvent.pointerUp(split, { clientX: 40, pointerId: 1 });
    expect(onLayoutCommit).toHaveBeenCalledWith({ picks: 0.5, kb: 0, signal: 0.34 });
  });

  it("opens the context pane from a saved collapsed width", () => {
    const onLayoutChange = vi.fn();
    const onLayoutCommit = vi.fn();
    renderDiagnose({
      picksRatio: 0.5,
      kbRatio: 0,
      signalRatio: 0.34,
      onLayoutChange,
      onLayoutCommit,
    });
    expect(screen.queryByTestId("diagnose-open-picker")).not.toBeInTheDocument();
    mockDiagnoseSplitBounds();

    const split = screen.getByTestId("diagnose-context-split");
    fireEvent.pointerDown(split, { clientX: 280, pointerId: 1 });
    fireEvent.pointerMove(window, { clientX: 280, pointerId: 1 });
    expect(screen.getByTestId("diagnose-open-picker")).toBeInTheDocument();

    fireEvent.pointerUp(window, { clientX: 280, pointerId: 1 });
    const committed = onLayoutCommit.mock.calls.at(-1)?.[0] as { kb: number; signal: number };
    expect(committed.signal).toBe(0.34);
    expect(committed.kb).toBeGreaterThan(SNAP_GRAPH_PANE_EDGE_RATIO);
  });

  it("says a run is needed when there is no result yet", () => {
    renderDiagnose({
      patientId: "demo",
      signalId: "uploaded:demo/rec",
    });
    expect(screen.getByTestId("diagnose-extract-hint")).toHaveTextContent(
      "Extract Context from Documents reads the context documents and fills the Patient nodes.",
    );
    expect(screen.queryByTestId("diagnose-assignment-empty")).not.toBeInTheDocument();
  });

  it("keeps Accept disabled until Extract produces a mapping, then Accept does not call the model", async () => {
    renderDiagnose();
    await selectPatientAndSignal();
    const accept = screen.getByTestId("diagnose-accept");
    expect(accept).toBeDisabled();
    expect(accept.closest(".home-screen-disabled-wrap")).toHaveAttribute(
      "title",
      "Extract Context from Documents first.",
    );
    fireEvent.submit(screen.getByTestId("diagnose-patient-form"));
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
    expect(onAccept).not.toHaveBeenCalled();

    fireEvent.click(screen.getByTestId("diagnose-assign"));
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(mocks.assignPatientValues).toHaveBeenCalledTimes(1);
    expect(screen.getByTestId("diagnose-accept")).toBeEnabled();

    fireEvent.click(screen.getByTestId("diagnose-accept"));
    await waitFor(() => {
      expect(onAccept).toHaveBeenCalled();
    });
    expect(mocks.assignPatientValues).toHaveBeenCalledTimes(1);
    expect(mocks.savePatientAssignmentCache).toHaveBeenCalled();
  });

  it("enables Accept from an existing mapping cache without calling Extract", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [ageRow] });
    renderDiagnose();
    await selectPatientAndSignal();
    expect(await screen.findByTestId("diagnose-value-age")).toHaveValue("70");
    expect(screen.getByTestId("diagnose-accept")).toBeEnabled();
    fireEvent.click(screen.getByTestId("diagnose-accept"));
    await waitFor(() => {
      expect(onAccept).toHaveBeenCalled();
    });
    expect(mocks.assignPatientValues).not.toHaveBeenCalled();
  });

  it("does not edit context in Diagnose Patient", async () => {
    const withContext: PatientRecord[] = [{
      ...patients[0],
      datasets: [{
        ...patients[0].datasets[0],
        records: [{ ...patients[0].datasets[0].records[0], has_context: true }],
      }],
    }];
    renderDiagnose({ patients: withContext });
    await selectPatientAndSignal();
    fireEvent.click(screen.getByTestId("diagnose-document-context"));
    expect(await screen.findByTestId("diagnose-document-preview")).toHaveTextContent("age: 62");
    expect(screen.queryByTestId("diagnose-document-mode-toggle")).not.toBeInTheDocument();
    expect(screen.queryByTestId("diagnose-document-editor")).not.toBeInTheDocument();
  });

  it("closes the patient picker on Escape without closing Diagnose", () => {
    renderDiagnose();
    openPicker();
    fireEvent.keyDown(window, { key: "Escape" });
    expect(screen.queryByTestId("diagnose-picker-dialog")).not.toBeInTheDocument();
    expect(screen.getByTestId("diagnose-patient-window")).toBeInTheDocument();
    expect(onClose).not.toHaveBeenCalled();
  });
});

describe("DiagnosePatientWindow quote chips", () => {
  const docText = "Chart notes say the subject is seventy years old today.";
  const quote = "subject is seventy years old";
  const span = { doc_id: "note.txt", start: docText.indexOf(quote), end: docText.indexOf(quote) + quote.length };
  const assignmentRow = {
    node_name: "age",
    label: "Age",
    datatype: "number",
    subject_key: "age",
    description: "Age in years",
    value: 70,
    quotes: [quote],
    spans: [span],
  };
  const withDoc: PatientRecord[] = [{
    ...patients[0],
    documents: [{
      name: "note.txt",
      link: "note.txt",
      text_link: "note.txt",
      source: "patient",
      media: "text",
    }],
  }];

  beforeEach(() => {
    mocks.fetchPatientAssignmentCache.mockReset();
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [assignmentRow] });
    mocks.fetchUploadedDocumentText.mockReset();
    mocks.fetchUploadedDocumentText.mockResolvedValue(docText);
  });

  afterEach(() => {
    cleanup();
  });

  it("opens the source document and highlights the quote", async () => {
    renderDiagnose({ patients: withDoc, patientId: "demo", signalId: "uploaded:demo/rec" });
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-quote-chip-age-0"));
    const preview = await screen.findByTestId("diagnose-document-preview");
    expect(preview).toBeInTheDocument();
    expect(screen.getByTestId("diagnose-document-note.txt")).toHaveClass("is-selected");
    const marks = screen.getAllByTestId("patient-quote-mark");
    expect(marks).toHaveLength(1);
    expect(marks[0]).toHaveTextContent(docText.slice(span.start, span.end));
  });

  it("highlights a quote whose whitespace differs from the document", async () => {
    const spacedQuote = "subject is seventy\nyears old";
    mocks.fetchPatientAssignmentCache.mockResolvedValue({
      assignments: [{ ...assignmentRow, quotes: [spacedQuote] }],
    });
    renderDiagnose({ patients: withDoc, patientId: "demo", signalId: "uploaded:demo/rec" });
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-quote-chip-age-0"));
    await screen.findByTestId("patient-quote-mark");
    expect(screen.getAllByTestId("patient-quote-mark")).toHaveLength(1);
  });

  it("chooses the quote occurrence nearest the span start", async () => {
    const repeated = "Marker alpha. Padding text. Marker alpha again.";
    const first = repeated.indexOf("Marker alpha");
    const second = repeated.lastIndexOf("Marker alpha");
    expect(first).toBeLessThan(second);
    mocks.fetchUploadedDocumentText.mockResolvedValue(repeated);
    mocks.fetchPatientAssignmentCache.mockResolvedValue({
      assignments: [{
        ...assignmentRow,
        quotes: ["Marker alpha"],
        spans: [{ doc_id: "note.txt", start: second, end: second + "Marker alpha".length }],
      }],
    });
    renderDiagnose({ patients: withDoc, patientId: "demo", signalId: "uploaded:demo/rec" });
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-quote-chip-age-0"));
    const mark = await screen.findByTestId("patient-quote-mark");
    expect(mark.textContent).toBe("Marker alpha");
    expect(repeated.slice(second, second + "Marker alpha".length)).toBe("Marker alpha");
  });

  it("shows extracted text for a pdf when a quote chip is clicked", async () => {
    const pdfText = "Extracted pdf line about labs.";
    const pdfQuote = "pdf line about labs";
    const pdfSpan = { doc_id: "scan.pdf", start: pdfText.indexOf(pdfQuote), end: pdfText.indexOf(pdfQuote) + pdfQuote.length };
    const pdfPatients: PatientRecord[] = [{
      ...patients[0],
      documents: [{
        name: "scan.pdf",
        link: "scan.pdf",
        text_link: "scan.pdf",
        source: "patient",
        media: "pdf",
      }],
    }];
    mocks.fetchUploadedDocumentText.mockResolvedValue(pdfText);
    mocks.fetchPatientAssignmentCache.mockResolvedValue({
      assignments: [{
        ...assignmentRow,
        quotes: [pdfQuote],
        spans: [pdfSpan],
      }],
    });
    renderDiagnose({ patients: pdfPatients, patientId: "demo", signalId: "uploaded:demo/rec" });
    await screen.findByTestId("diagnose-value-age");
    fireEvent.click(screen.getByTestId("diagnose-quote-chip-age-0"));
    await waitFor(() => {
      expect(screen.getByTestId("patient-quote-mark")).toBeInTheDocument();
    });
    expect(document.querySelector(".patient-document-preview.is-pdf")).toBeNull();
    expect(screen.getAllByTestId("patient-quote-mark")).toHaveLength(1);
  });

  it("renders a quote without a span as a non-clickable chip", async () => {
    mocks.fetchPatientAssignmentCache.mockResolvedValue({
      assignments: [{ ...assignmentRow, spans: [] }],
    });
    renderDiagnose({ patients: withDoc, patientId: "demo", signalId: "uploaded:demo/rec" });
    await screen.findByTestId("diagnose-value-age");
    const chip = screen.getByTestId("diagnose-quote-chip-age-0");
    expect(chip.tagName).toBe("SPAN");
    fireEvent.click(chip);
    expect(screen.queryByTestId("patient-quote-mark")).not.toBeInTheDocument();
  });
});
