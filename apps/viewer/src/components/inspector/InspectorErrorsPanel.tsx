import type { InspectorRunTree } from "./inspectorTypes";
import { stopLines } from "./inspectorModel";

export function InspectorErrorsPanel({ tree }: { tree: InspectorRunTree | null }) {
  const lines = stopLines(tree);
  return (
    <section className="inspector-panel" data-testid="inspector-errors-panel">
      <h3>Errors and stops</h3>
      {!tree ? (
        <p className="kb-builder-progress-note">Select a run.</p>
      ) : lines.length === 0 ? (
        <p className="kb-builder-progress-note">No errors or stops.</p>
      ) : (
        <ul className="inspector-error-list">
          {lines.map((line, index) => (
            <li
              key={`${line.scope}:${index}`}
              data-testid="inspector-error-line"
            >
              <span className="kb-builder-chip">{line.scope}</span>
              {" "}
              <span className="inspector-error-text">{line.text}</span>
            </li>
          ))}
        </ul>
      )}
    </section>
  );
}
