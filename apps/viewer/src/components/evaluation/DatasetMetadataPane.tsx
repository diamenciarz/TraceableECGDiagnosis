import type { MetaValue } from "../../types";

export type DatasetMetadataPaneProps = {
  metadata: Record<string, MetaValue>;
  dataset: string;
  recordId: string;
  contextText?: string | null;
};

function isKnown(value: MetaValue | undefined): value is { known: true; value: string | number | boolean } {
  return Boolean(value && value.known === true);
}

function formatKnown(value: string | number | boolean): string {
  if (typeof value === "boolean") {
    return value ? "true" : "false";
  }
  return String(value);
}

export function DatasetMetadataPane({
  metadata,
  dataset,
  recordId,
  contextText = null,
}: DatasetMetadataPaneProps) {
  const entries = Object.entries(metadata);
  const context = contextText == null ? "" : String(contextText);
  return (
    <div className="dataset-metadata-pane" data-testid="dataset-metadata-pane">
      <section data-testid="dataset-metadata-identity">
        <strong>Dataset</strong>
        <p data-testid="dataset-metadata-dataset">{dataset}</p>
        <p data-testid="dataset-metadata-record">{recordId}</p>
      </section>
      <table className="dataset-metadata-table">
        <tbody>
          {entries.map(([key, cell]) => (
            <tr key={key} data-testid={`dataset-metadata-field-${key}`}>
              <th>{key}</th>
              <td>
                {isKnown(cell) ? (
                  formatKnown(cell.value)
                ) : (
                  <span className="dataset-metadata-unknown" data-testid={`dataset-metadata-unknown-${key}`}>
                    unknown
                  </span>
                )}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
      {context ? (
        <section data-testid="dataset-metadata-context">
          <strong>Context</strong>
          <pre className="dataset-metadata-context">{context}</pre>
        </section>
      ) : null}
    </div>
  );
}
