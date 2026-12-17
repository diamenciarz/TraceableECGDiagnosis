import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";

import { UploadReportDialog } from "../src/components/UploadReportDialog";
import type { UploadValidationReport } from "../src/utils/uploadValidation";

function makeReport(overrides: Partial<UploadValidationReport> = {}): UploadValidationReport {
  return {
    id: "stem:a",
    stem: "a",
    canUpload: false,
    uploaded: false,
    title: "Upload failed",
    summary: "File names do not match.",
    fileIssues: ["File names do not match. Got a.npy and b.json."],
    selectedNames: ["a.npy", "b.json"],
    npyName: "a.npy",
    jsonName: "b.json",
    npyFile: null,
    jsonFile: null,
    jsonParseError: null,
    jsonKeyReports: [
      { key: "fs", status: "accepted", detail: "500 Hz" },
      { key: "inflations", status: "unknown", detail: "not in the viewer interface (ignored)" },
    ],
    apiError: null,
    ...overrides,
  };
}

const report = makeReport();

describe("UploadReportDialog", () => {
  afterEach(() => {
    cleanup();
  });

  it("shows file issues and colors JSON keys", () => {
    const onClose = vi.fn();
    render(<UploadReportDialog reports={[report]} onClose={onClose} />);

    expect(screen.getByTestId("upload-report-dialog")).toBeInTheDocument();
    expect(screen.getByTestId("upload-report-summary")).toHaveTextContent("File names do not match.");
    expect(screen.getByTestId("upload-json-key-fs")).toHaveClass("is-ok");
    expect(screen.getByTestId("upload-json-key-inflations")).toHaveClass("is-bad");
    expect(screen.getByTestId("upload-json-key-inflations")).toHaveTextContent("unknown");

    fireEvent.click(screen.getByRole("button", { name: "Close upload report" }));
    expect(onClose).toHaveBeenCalledTimes(1);
  });

  it("pages through reports and can show only errors", () => {
    const ok = makeReport({
      id: "stem:ok",
      stem: "ok",
      canUpload: true,
      uploaded: true,
      title: "Upload complete",
      summary: "Uploaded ok.npy + ok.json.",
      fileIssues: [],
      selectedNames: ["ok.npy", "ok.json"],
      npyName: "ok.npy",
      jsonName: "ok.json",
      jsonKeyReports: [{ key: "fs", status: "accepted", detail: "500 Hz" }],
    });
    render(<UploadReportDialog reports={[ok, report]} onClose={vi.fn()} />);

    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("1 / 2");
    expect(screen.getByTestId("upload-report-summary")).toHaveTextContent("Uploaded ok.npy");

    fireEvent.click(screen.getByTestId("upload-report-next"));
    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("2 / 2");
    expect(screen.getByTestId("upload-report-summary")).toHaveTextContent("File names do not match.");

    fireEvent.click(screen.getByTestId("upload-report-only-errors"));
    expect(screen.getByTestId("upload-report-page")).toHaveTextContent("1 / 1");
    expect(screen.getByTestId("upload-report-summary")).toHaveTextContent("File names do not match.");
  });
});
