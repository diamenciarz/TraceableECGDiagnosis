import { useState } from "react";

import { DatasetErrors } from "./DatasetErrors";
import { DatasetUploadButton } from "./DatasetUploadButton";
import { useEvaluation } from "./state";

export function DatasetsSection() {
  const { state, actions } = useEvaluation();
  const [collapsed, setCollapsed] = useState(false);
  return (
    <section
      className={`evaluation-area evaluation-area-datasets${collapsed ? " is-collapsed" : ""}`}
      data-testid="evaluation-datasets"
      aria-label="Datasets"
    >
      <header className="evaluation-section-header">
        <h3>Datasets</h3>
        <div className="evaluation-section-actions">
          <DatasetUploadButton
            onUpload={actions.uploadDataset}
            busy={state.upload.busy}
          />
          <details
            className="evaluation-dataset-format"
            data-testid="evaluation-dataset-format"
          >
            <summary>Dataset format</summary>
            <pre>{state.formatHelp}</pre>
          </details>
          <button
            type="button"
            className="signal-open-button"
            data-testid="evaluation-datasets-fold"
            onClick={() => setCollapsed((value) => !value)}
          >
            {collapsed ? "Expand" : "Collapse"}
          </button>
        </div>
      </header>
      <ul className="evaluation-dataset-list">
        {state.datasets.map((row) => (
          <li key={row.name} data-testid={`evaluation-dataset-${row.name}`}>
            <strong>{row.title || row.name}</strong>
            {" · "}
            {row.records} records
            {" · "}
            {row.patient_id_column ? `${row.patients} patients` : "one per record"}
            {row.source_url ? ` · ${row.source_url}` : ""}
            {row.license ? ` · ${row.license}` : ""}
            {row.columns.length ? ` · ${row.columns.join(", ")}` : ""}
            {" · "}
            <span data-testid={`evaluation-dataset-status-${row.name}`}>{row.status}</span>
            {row.problems.length ? (
              <ul data-testid={`evaluation-dataset-problems-${row.name}`}>
                {row.problems.map((problem) => <li key={problem}>{problem}</li>)}
              </ul>
            ) : null}
          </li>
        ))}
      </ul>
      <DatasetErrors result={state.upload.result} />
    </section>
  );
}
