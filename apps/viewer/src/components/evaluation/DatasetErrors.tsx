import type { DatasetImportResult, DatasetProblem } from "../../types";

type DatasetErrorsProps = {
  result: DatasetImportResult | null;
};

function rowKey(kind: string, item: DatasetProblem, index: number): string {
  return `${kind}:${item.path}:${item.message}:${index}`;
}

function ProblemList({
  kind,
  items,
}: {
  kind: "error" | "warning";
  items: DatasetProblem[];
}) {
  if (!items.length) {
    return null;
  }
  return (
    <>
      {items.map((item, index) => (
        <li
          key={rowKey(kind, item, index)}
          data-kind={kind}
          data-testid={`evaluation-dataset-${kind}-${index}`}
        >
          <span data-testid={`evaluation-dataset-${kind}-path-${index}`}>{item.path}</span>
          {item.path ? ": " : null}
          <span data-testid={`evaluation-dataset-${kind}-message-${index}`}>{item.message}</span>
        </li>
      ))}
    </>
  );
}

export function DatasetErrors({ result }: DatasetErrorsProps) {
  if (!result) {
    return null;
  }
  const errors = result.errors ?? [];
  const warnings = result.warnings ?? [];
  if (!errors.length && !warnings.length) {
    return null;
  }
  return (
    <ul className="evaluation-dataset-errors" data-testid="evaluation-dataset-errors">
      <ProblemList kind="error" items={errors} />
      <ProblemList kind="warning" items={warnings} />
    </ul>
  );
}
