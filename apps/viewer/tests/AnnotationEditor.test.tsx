import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import { AnnotationEditor } from "../src/components/patient/AnnotationEditor";
import type { AnnotationsResponse } from "../src/types";

const mocks = vi.hoisted(() => ({
  saveSignalAnnotations: vi.fn(),
}));

vi.mock("../src/services/api", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../src/services/api")>()),
  ...mocks,
}));

const CHANNELS = ["I", "II", "V1"];

function fixture(overrides: Partial<AnnotationsResponse> = {}): AnnotationsResponse {
  return {
    patient_id: "demo",
    signal_id: "uploaded:demo/rec",
    schema: 1,
    diagnoses: [{ label: "chest pain on admission" }],
    events: [{ label: "blood test taken", sample: 4 }],
    ranges: [{ label: "patient laid down", start_sample: 2, end_sample: 8, leads: ["II"] }],
    updated_at: "2026-11-02T12:00:00Z",
    base_hash: "an1:start",
    n_samples: 20,
    channels: CHANNELS,
    fs: 500,
    ...overrides,
  };
}

function httpError(status: number, detail: string) {
  return Object.assign(new Error(detail), {
    isAxiosError: true,
    response: { status, data: { detail } },
  });
}

function renderEditor(
  value: AnnotationsResponse = fixture(),
  extras: { onReload?: () => Promise<AnnotationsResponse> } = {},
) {
  const onSaved = vi.fn();
  const onReload = extras.onReload ?? vi.fn(async () => value);
  render(
    <AnnotationEditor
      patientId={value.patient_id}
      signalId={value.signal_id}
      value={value}
      canEdit
      onSaved={onSaved}
      onReload={onReload}
    />,
  );
  return { onSaved, onReload };
}

describe("AnnotationEditor", () => {
  afterEach(() => {
    cleanup();
  });

  beforeEach(() => {
    mocks.saveSignalAnnotations.mockReset();
  });

  it("blocks a sample beyond the recording length", () => {
    renderEditor();
    fireEvent.change(screen.getByTestId("annotation-event-sample-0"), { target: { value: "20" } });
    expect(screen.getByTestId("annotation-editor-invalid")).toHaveTextContent(
      "Sample 20 is outside the recording (length 20)",
    );
    expect(screen.getByTestId("annotation-editor-save")).toBeDisabled();
  });

  it("blocks a lead that is not in the recording", () => {
    renderEditor();
    fireEvent.change(screen.getByTestId("annotation-range-leads-0"), { target: { value: "XX" } });
    expect(screen.getByTestId("annotation-editor-invalid")).toHaveTextContent(
      "Lead XX is not in this recording",
    );
    expect(screen.getByTestId("annotation-editor-save")).toBeDisabled();
  });

  it("blocks a range whose start is not before end", () => {
    renderEditor();
    fireEvent.change(screen.getByTestId("annotation-range-end-0"), { target: { value: "2" } });
    expect(screen.getByTestId("annotation-editor-invalid")).toHaveTextContent(
      "Range start must be before end",
    );
    expect(screen.getByTestId("annotation-editor-save")).toBeDisabled();
  });

  it("sends base_hash on save", async () => {
    const saved = fixture({ base_hash: "an1:saved", diagnoses: [{ label: "chest pain on admission" }] });
    mocks.saveSignalAnnotations.mockResolvedValue(saved);
    renderEditor();
    fireEvent.click(screen.getByTestId("annotation-editor-save"));
    await waitFor(() => {
      expect(mocks.saveSignalAnnotations).toHaveBeenCalledWith(
        "demo",
        "uploaded:demo/rec",
        expect.objectContaining({
          base_hash: "an1:start",
          diagnoses: [{ label: "chest pain on admission" }],
        }),
      );
    });
  });

  it("reloads on 409 conflict", async () => {
    const latest = fixture({
      base_hash: "an1:later",
      diagnoses: [{ label: "updated by someone else" }],
    });
    mocks.saveSignalAnnotations.mockRejectedValue(httpError(409, "Annotations changed; reload"));
    const onReload = vi.fn(async () => latest);
    renderEditor(fixture(), { onReload });
    fireEvent.click(screen.getByTestId("annotation-editor-save"));
    await waitFor(() => {
      expect(screen.getByTestId("annotation-editor-error")).toHaveTextContent(
        "Annotations changed; reload",
      );
    });
    expect(onReload).toHaveBeenCalled();
    await waitFor(() => {
      expect(screen.getByTestId("annotation-label-0")).toHaveValue("updated by someone else");
    });
  });
});
