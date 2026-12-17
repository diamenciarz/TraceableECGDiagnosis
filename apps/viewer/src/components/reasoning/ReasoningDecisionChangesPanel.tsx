import type { ReasoningDecisionChange } from "../../services/api";

export function ReasoningDecisionChangesPanel({
  changes,
}: {
  changes: ReasoningDecisionChange[];
}) {
  if (!changes.length) {
    return (
      <p className="kb-builder-progress-note" data-testid="reasoning-decision-changes-empty">
        No decision changes yet
      </p>
    );
  }
  return (
    <section data-testid="reasoning-decision-changes">
      <strong>Decision changes</strong>
      <ul>
        {changes.map((row) => (
          <li key={`${row.diagnosis}:${row.from}:${row.to}`}>
            {row.diagnosis}: {row.from} → {row.to}
            {row.by ? ` (${row.by})` : ""}
          </li>
        ))}
      </ul>
    </section>
  );
}
