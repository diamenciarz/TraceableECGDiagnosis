import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";
import type { InspectorRunListItem } from "./inspectorTypes";

const KIND_ORDER = [
  "kb_build",
  "reasoning",
  "evaluation_job",
  "case_session",
  "mapping_lead",
  "mapping",
];

export function groupRunsByKind(runs: InspectorRunListItem[]): { kind: string; runs: InspectorRunListItem[] }[] {
  const buckets = new Map<string, InspectorRunListItem[]>();
  for (const run of runs) {
    const kind = run.kind.trim() || "run";
    const existing = buckets.get(kind);
    if (existing) {
      existing.push(run);
    } else {
      buckets.set(kind, [run]);
    }
  }
  const known = KIND_ORDER.filter((kind) => buckets.has(kind));
  const rest = [...buckets.keys()].filter((kind) => !KIND_ORDER.includes(kind)).sort();
  return [...known, ...rest].map((kind) => ({ kind, runs: buckets.get(kind) ?? [] }));
}

function RunRow({
  run,
  selectedRunId,
  onSelect,
}: {
  run: InspectorRunListItem;
  selectedRunId: string;
  onSelect: (runId: string) => void;
}) {
  const usd = formatUsd(run.cost_usd);
  const selected = run.run_id === selectedRunId;
  return (
    <li>
      <button
        type="button"
        className={`inspector-run-row${selected ? " is-selected" : ""}`}
        data-testid="inspector-run-row"
        data-run-id={run.run_id}
        data-run-kind={run.kind}
        onClick={() => onSelect(run.run_id)}
      >
        <span className="inspector-run-id">{run.run_id}</span>
        <span className="inspector-run-meta">
          {run.status}
          {run.agent_version ? ` · ${run.agent_version}` : ""}
          {usd ? ` · ${usd}` : ""}
          {` · ${formatTokenCount(run.tokens?.prompt ?? 0)} in`}
          {run.stop?.reason ? ` · ${run.stop.reason}` : ""}
        </span>
      </button>
    </li>
  );
}

export function RunListPanel({
  runs,
  selectedRunId,
  onSelect,
}: {
  runs: InspectorRunListItem[];
  selectedRunId: string;
  onSelect: (runId: string) => void;
}) {
  const groups = groupRunsByKind(runs);
  return (
    <section className="inspector-panel" data-testid="inspector-run-list">
      <h3>Runs</h3>
      {runs.length === 0 ? (
        <p className="kb-builder-progress-note">No runs on disk.</p>
      ) : (
        groups.map((group) => (
          <section
            key={group.kind}
            className="inspector-run-group"
            data-testid="inspector-run-group"
            data-kind={group.kind}
          >
            <h4>{group.kind}</h4>
            <ul className="inspector-run-rows">
              {group.runs.map((run) => (
                <RunRow
                  key={run.run_id}
                  run={run}
                  selectedRunId={selectedRunId}
                  onSelect={onSelect}
                />
              ))}
            </ul>
          </section>
        ))
      )}
    </section>
  );
}
