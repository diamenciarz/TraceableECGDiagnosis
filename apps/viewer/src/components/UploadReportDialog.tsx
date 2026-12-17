import { useMemo, useState } from "react";

import { useEscapeToClose } from "../hooks/useEscapeToClose";

import {
  uploadReportHasError,
  type JsonKeyReport,
  type UploadValidationReport,
} from "../utils/uploadValidation";

type UploadReportDialogProps = {
  reports: UploadValidationReport[];
  onClose: () => void;
};

function keyClassName(status: JsonKeyReport["status"]): string {
  return status === "accepted" ? "is-ok" : "is-bad";
}

function keyStatusLabel(status: JsonKeyReport["status"]): string {
  if (status === "accepted") return "accepted";
  if (status === "missing") return "missing";
  if (status === "invalid") return "invalid";
  return "unknown";
}

function renderReportBody(report: UploadValidationReport) {
  return (
    <>
      <p
        className={`upload-report-summary ${report.uploaded || report.canUpload ? "is-ok" : "is-bad"}`}
        data-testid="upload-report-summary"
      >
        {report.uploaded
          ? `Uploaded ${report.npyName} + ${report.jsonName}.`
          : report.summary}
      </p>

      {report.apiError ? (
        <p className="upload-report-summary is-bad" data-testid="upload-report-api-error">
          {report.apiError}
        </p>
      ) : null}

      <section className="upload-report-section">
        <h3>Selected files</h3>
        {report.selectedNames.length === 0 ? (
          <p className="upload-report-empty">No files were selected.</p>
        ) : (
          <ul className="upload-report-files">
            {report.selectedNames.map((name) => (
              <li key={name}>{name}</li>
            ))}
          </ul>
        )}
        {report.fileIssues.length > 0 ? (
          <ul className="upload-report-issues" data-testid="upload-report-file-issues">
            {report.fileIssues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        ) : (
          <p className="upload-report-ok-note">File names and types match (&lt;name&gt;.npy + &lt;name&gt;.json).</p>
        )}
      </section>

      <section className="upload-report-section">
        <h3>JSON interface keys</h3>
        {report.jsonParseError ? (
          <p className="upload-report-summary is-bad">{report.jsonParseError}</p>
        ) : null}
        {report.jsonKeyReports.length === 0 ? (
          <p className="upload-report-empty">No JSON object was available to check against the viewer interface.</p>
        ) : (
          <ul className="upload-report-keys" data-testid="upload-report-json-keys">
            {report.jsonKeyReports.map((item) => (
              <li
                key={`${item.status}-${item.key}`}
                className={keyClassName(item.status)}
                data-testid={`upload-json-key-${item.key}`}
                data-status={item.status}
              >
                <span className="upload-report-key-name">{item.key}</span>
                <span className="upload-report-key-status">{keyStatusLabel(item.status)}</span>
                <span className="upload-report-key-detail">{item.detail}</span>
              </li>
            ))}
          </ul>
        )}
      </section>
    </>
  );
}

export function UploadReportDialog({ reports, onClose }: UploadReportDialogProps) {
  useEscapeToClose(true, onClose);
  const [index, setIndex] = useState(0);
  const [onlyErrors, setOnlyErrors] = useState(false);

  const visibleReports = useMemo(
    () => (onlyErrors ? reports.filter(uploadReportHasError) : reports),
    [onlyErrors, reports],
  );
  const count = visibleReports.length;
  const currentIndex = count === 0 ? 0 : Math.min(Math.max(0, index), count - 1);
  const report = count === 0 ? null : visibleReports[currentIndex];
  const errorCount = reports.filter(uploadReportHasError).length;

  function go(delta: number) {
    if (count <= 1) {
      return;
    }
    setIndex((current) => {
      const clamped = Math.min(Math.max(0, current), count - 1);
      return (clamped + delta + count) % count;
    });
  }

  return (
    <div
      className="signal-settings-backdrop is-above-overlay"
      role="presentation"
      onClick={onClose}
      data-testid="upload-report-backdrop"
    >
      <div
        className="upload-report-dialog"
        role="dialog"
        aria-labelledby="upload-report-title"
        aria-modal="true"
        data-testid="upload-report-dialog"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="signal-settings-modal-header">
          <h2 id="upload-report-title">
            {report?.uploaded ? "Upload complete" : report?.title ?? "Upload report"}
          </h2>
          <button
            type="button"
            className="signal-settings-close"
            aria-label="Close upload report"
            onClick={onClose}
          >
            ×
          </button>
        </div>

        <div className="upload-report-pager">
          <button
            type="button"
            className="upload-report-nav"
            aria-label="Previous upload report"
            data-testid="upload-report-prev"
            disabled={count <= 1}
            onClick={() => go(-1)}
          >
            {"<"}
          </button>
          <span className="upload-report-pager-status" data-testid="upload-report-page">
            {count === 0 ? "0 / 0" : `${currentIndex + 1} / ${count}`}
          </span>
          <button
            type="button"
            className="upload-report-nav"
            aria-label="Next upload report"
            data-testid="upload-report-next"
            disabled={count <= 1}
            onClick={() => go(1)}
          >
            {">"}
          </button>
          <label className="upload-report-only-errors">
            <input
              type="checkbox"
              checked={onlyErrors}
              data-testid="upload-report-only-errors"
              onChange={(event) => {
                setOnlyErrors(event.target.checked);
                setIndex(0);
              }}
            />
            only errors
            {errorCount > 0 ? ` (${errorCount})` : ""}
          </label>
        </div>

        {report ? (
          renderReportBody(report)
        ) : (
          <p className="upload-report-empty" data-testid="upload-report-no-errors">
            No errors in this upload batch.
          </p>
        )}
      </div>
    </div>
  );
}
