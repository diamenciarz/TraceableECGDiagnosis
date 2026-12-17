import { MatrixHeader, SelectionMatrix } from "./SelectionMatrix";
import { useEvaluation } from "./state";

export function SelectSection() {
  const { actions, setupReady } = useEvaluation();
  return (
    <section
      className="evaluation-area evaluation-area-select"
      data-testid="evaluation-select"
      aria-label="Select"
      aria-disabled={!setupReady}
    >
      <header className="evaluation-section-header">
        <h3>Select</h3>
        <div className="evaluation-section-actions">
          <button
            type="button"
            className="signal-open-button"
            disabled={!setupReady}
            onClick={actions.sortRecordsByName}
          >
            Sort by name
          </button>
          <button
            type="button"
            className="signal-open-button"
            disabled={!setupReady}
            data-testid="evaluation-clear-ticks"
            onClick={actions.clearTicks}
          >
            Clear ticks
          </button>
        </div>
      </header>
      <MatrixHeader />
      <SelectionMatrix />
    </section>
  );
}
