import { canCompareStrategies } from "../../utils/delineationCompare";
import { delineationStatusText, type DelineationStatusRow } from "../../utils/delineationStatus";

export type { DelineationStatusRow };

type DelineationStrategyBoxProps = {
  strategies: string[];
  statuses?: DelineationStatusRow[];
  primary: string;
  onPrimaryChange: (strategy: string) => void;
  compare: string;
  onCompareChange: (strategy: string) => void;
  onClear: () => void;
  onSwap: () => void;
};

export function DelineationStrategyBox({
  strategies,
  statuses,
  primary,
  onPrimaryChange,
  compare,
  onCompareChange,
  onClear,
  onSwap,
}: DelineationStrategyBoxProps) {
  const canSwap = canCompareStrategies(primary, compare);

  function onCompareSelect(value: string) {
    if (!value || value === primary) {
      onClear();
      return;
    }
    onCompareChange(value);
  }

  const compareValue = compare && compare !== primary ? compare : "";
  const compareChoices = strategies.filter((strategy) => strategy !== primary);

  return (
    <section
      className="signal-cockpit-group signal-cockpit-group--delineation"
      aria-label="Delineation Strategy"
    >
      <h3 className="signal-cockpit-heading">Delineation Strategy</h3>
      <div className="delineation-compare-controls" data-testid="delineation-compare-controls">
        <span className="delineation-compare-caption">Main</span>
        <select
          aria-label="Primary delineation strategy"
          value={primary}
          onChange={(event) => onPrimaryChange(event.target.value)}
          disabled={strategies.length === 0}
        >
          {strategies.map((strategy) => (
            <option key={`main-${strategy}`} value={strategy}>{strategy}</option>
          ))}
        </select>
        {delineationStatusText(primary, statuses) ? (
          <span className="delineation-compare-caption" data-testid="delineation-strategy-status">
            {delineationStatusText(primary, statuses)}
          </span>
        ) : null}
        <div className="delineation-compare-to-row">
          <span className="delineation-compare-caption">Compare to</span>
          <button
            type="button"
            className="delineation-compare-separator"
            aria-label="Swap delineation strategies"
            title="Swap delineation strategies"
            disabled={!canSwap}
            onClick={onSwap}
          >
            <svg viewBox="0 0 12 16" aria-hidden="true">
              <path d="M6 1.2 9.6 5.4H7.1V10.6h2.5L6 14.8 2.4 10.6H4.9V5.4H2.4Z" fill="currentColor" />
            </svg>
          </button>
        </div>
        <span className="delineation-compare-select-wrap">
          <select
            aria-label="Compare delineation strategy"
            value={compareValue}
            disabled={compareChoices.length === 0}
            onChange={(event) => onCompareSelect(event.target.value)}
          >
            <option value="">—</option>
            {compareChoices.map((strategy) => (
              <option key={`compare-${strategy}`} value={strategy}>{strategy}</option>
            ))}
          </select>
          {compareValue ? (
            <button
              type="button"
              className="delineation-compare-clear"
              aria-label="Turn off delineation comparison"
              title="Hide comparison plots"
              onClick={onClear}
            >
              ×
            </button>
          ) : null}
        </span>
      </div>
    </section>
  );
}
