import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";

import type { MissingInfoEntry } from "../src/types";

const mocks = vi.hoisted(() => ({
  fetchPatientAssignmentCache: vi.fn(),
  savePatientAssignmentCache: vi.fn(),
  evaluateSignal: vi.fn(),
  startReasoningRun: vi.fn(),
  runLiveSession: vi.fn(),
}));

vi.mock("../src/services/api", () => ({
  fetchPatientAssignmentCache: mocks.fetchPatientAssignmentCache,
  savePatientAssignmentCache: mocks.savePatientAssignmentCache,
  evaluateSignal: mocks.evaluateSignal,
  startReasoningRun: mocks.startReasoningRun,
  runLiveSession: mocks.runLiveSession,
  fetchWikiIndex: vi.fn(async () => []),
  fetchActiveKb: vi.fn(async () => ({ path: "", source: "fallback" })),
}));

import { MissingPatientInfo } from "../src/components/report/MissingPatientInfo";

const weightRow = {
  node_name: "weight",
  label: "Weight",
  datatype: "number",
  subject_key: "weight",
  description: "kg",
  value: 80,
  quotes: ["chart"],
};

const entries: MissingInfoEntry[] = [
  {
    fields: [{
      id: "chest_pain",
      subject_key: "chest_pain",
      label: "Chest pain",
      datatype: "bool",
      unit: "",
      description: "Current pain",
    }],
  },
  {
    fields: [
      {
        id: "age",
        subject_key: "age",
        label: "Age",
        datatype: "number",
        unit: "years",
        description: "Age in years",
      },
      {
        id: "sex",
        subject_key: "sex",
        label: "Sex",
        datatype: "string",
        unit: "",
        description: "",
      },
    ],
  },
];

function renderWidget(next = entries) {
  const onApplied = vi.fn();
  render(
    <MissingPatientInfo
      entries={next}
      graphPath="g.graphml"
      patientId="ward"
      signalId="uploaded:ward/ecg1"
      delineationStrategy="NeurokitProminence"
      windowStartSample={0}
      windowEndSample={500}
      onApplied={onApplied}
    />,
  );
  return onApplied;
}

describe("MissingPatientInfo", () => {
  beforeEach(() => {
    mocks.fetchPatientAssignmentCache.mockReset();
    mocks.savePatientAssignmentCache.mockReset();
    mocks.evaluateSignal.mockReset();
    mocks.startReasoningRun.mockReset();
    mocks.fetchPatientAssignmentCache.mockResolvedValue({ assignments: [weightRow] });
    mocks.savePatientAssignmentCache.mockImplementation(async ({ assignments }) => ({ assignments }));
    mocks.evaluateSignal.mockResolvedValue({ kb_stale: false });
    mocks.startReasoningRun.mockResolvedValue({ id: "demo/run-1", status: "running" });
  });

  it("hides itself when there is nothing missing", () => {
    renderWidget([]);
    expect(screen.queryByTestId("missing-patient-info")).not.toBeInTheDocument();
  });

  it("renders typed inputs and applies staged values before re-running", async () => {
    const onApplied = renderWidget();
    expect(screen.getByLabelText("Chest pain").tagName).toBe("SELECT");
    expect(screen.getByLabelText("Age")).toHaveAttribute("type", "number");
    expect(screen.getByText("years")).toBeInTheDocument();
    expect(screen.getByLabelText("Sex")).toHaveAttribute("type", "text");
    const apply = screen.getByRole("button", { name: "Apply and re-run" });
    expect(apply).toBeDisabled();

    fireEvent.change(screen.getByLabelText("Age"), { target: { value: "71" } });
    expect(apply).toBeEnabled();

    fireEvent.click(apply);
    await waitFor(() => {
      expect(mocks.startReasoningRun).toHaveBeenCalled();
    });
    expect(mocks.savePatientAssignmentCache).toHaveBeenCalledWith({
      graphPath: "g.graphml",
      patientId: "ward",
      signalId: "uploaded:ward/ecg1",
      assignments: [
        weightRow,
        {
          node_name: "age",
          label: "Age",
          datatype: "number",
          subject_key: "age",
          description: "Age in years",
          value: 71,
          quotes: [],
          spans: [],
        },
      ],
    });
    const saveOrder = mocks.savePatientAssignmentCache.mock.invocationCallOrder[0];
    const startOrder = mocks.startReasoningRun.mock.invocationCallOrder[0];
    expect(saveOrder).toBeLessThan(startOrder);
    expect(mocks.startReasoningRun).toHaveBeenCalledWith(expect.objectContaining({
      graphPath: "g.graphml",
      recordingId: "uploaded:ward/ecg1",
      slotRange: "0-500",
      costLimitUsd: 2,
    }));
    expect(mocks.startReasoningRun.mock.calls[0][0].agent).toBeUndefined();
    expect(mocks.evaluateSignal.mock.invocationCallOrder[0]).toBeGreaterThan(saveOrder);
    expect(mocks.evaluateSignal.mock.invocationCallOrder[0]).toBeLessThan(startOrder);
    expect(onApplied).toHaveBeenCalledWith(expect.objectContaining({
      runId: "demo/run-1",
      values: { weight: 80, age: 71 },
    }));
  });
});

describe("STA-495 troponin yes/no answers", () => {
  it("renders the two troponin fields as yes/no selects, not lab-row inputs", () => {
    render(
      <MissingPatientInfo
        entries={[
          {
            diagnosis: "stemi",
            fields: [
              { id: "troponin_above_99th_percentile_url", label: "Troponin above the 99th percentile?", datatype: "bool" },
              { id: "troponin_rising_or_falling", label: "Troponin rising or falling?", datatype: "bool" },
            ],
          },
        ]}
      />,
    );
    for (const label of ["Troponin above the 99th percentile?", "Troponin rising or falling?"]) {
      const select = screen.getByLabelText(label) as HTMLSelectElement;
      expect(select.tagName).toBe("SELECT");
      expect(Array.from(select.options).map((option) => option.textContent)).toEqual(["—", "Yes", "No"]);
    }
    // No lab-row widgets (value / unit / time / url / assay) for these fields.
    expect(screen.queryByLabelText(/assay/i)).toBeNull();
    expect(screen.queryByLabelText(/unit/i)).toBeNull();
  });
});
