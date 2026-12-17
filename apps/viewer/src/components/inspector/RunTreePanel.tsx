import type { InspectorAgent, InspectorRunTree } from "./inspectorTypes";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { formatUsd } from "../../utils/formatUsd";

export function RunTreePanel({
  tree,
  selectedAgentId,
  onSelectAgent,
}: {
  tree: InspectorRunTree | null;
  selectedAgentId: string;
  onSelectAgent: (agentId: string) => void;
}) {
  if (!tree) {
    return (
      <section className="inspector-panel" data-testid="inspector-run-tree">
        <h3>Tree</h3>
        <p className="kb-builder-progress-note">Select a run.</p>
      </section>
    );
  }
  return (
    <section className="inspector-panel" data-testid="inspector-run-tree">
      <h3>Tree</h3>
      <p className="inspector-tree-run" data-testid="inspector-tree-run">
        {tree.run_id}
        {" · "}
        {tree.status}
        {tree.cost_usd != null ? ` · ${formatUsd(tree.cost_usd)}` : ""}
      </p>
      {tree.documents.length > 0 ? (
        <ul className="inspector-doc-links" data-testid="inspector-doc-links">
          {tree.documents.map((doc) => (
            <li key={`${doc.role}:${doc.path}`}>
              <span className="kb-builder-chip">{doc.role}</span>
              {" "}
              {doc.path}
            </li>
          ))}
        </ul>
      ) : null}
      {tree.phases.map((phase) => (
        <div key={phase.phase_id} className="inspector-phase" data-testid="inspector-phase">
          <p>
            <strong>{phase.phase_id}</strong>
            {" · "}
            {phase.status}
            {phase.cost_usd != null ? ` · ${formatUsd(phase.cost_usd)}` : ""}
            {phase.stop?.reason ? ` · ${phase.stop.reason}` : ""}
          </p>
          {phase.counts && Object.keys(phase.counts).length > 0 ? (
            <p data-testid="inspector-phase-counts">
              {Object.entries(phase.counts).map(([key, value]) => `${key} ${value}`).join(" · ")}
            </p>
          ) : null}
          {phase.child_runs && phase.child_runs.length > 0 ? (
            <ul className="inspector-doc-links" data-testid="inspector-child-runs">
              {phase.child_runs.map((child) => (
                <li key={`${child.role}:${child.run_id}`} data-testid="inspector-child-run">
                  {child.role}: {child.run_id}
                </li>
              ))}
            </ul>
          ) : null}
          <ul className="inspector-agent-list">
            {phase.agents.map((agent) => (
              <li key={agent.agent_id}>
                <AgentRow
                  agent={agent}
                  selected={agent.agent_id === selectedAgentId}
                  onSelect={onSelectAgent}
                />
              </li>
            ))}
          </ul>
        </div>
      ))}
    </section>
  );
}

function AgentRow({
  agent,
  selected,
  onSelect,
}: {
  agent: InspectorAgent;
  selected: boolean;
  onSelect: (agentId: string) => void;
}) {
  const usd = formatUsd(agent.cost_usd);
  return (
    <button
      type="button"
      className={`inspector-agent-row${selected ? " is-selected" : ""}`}
      data-testid="inspector-agent-row"
      data-agent-id={agent.agent_id}
      onClick={() => onSelect(agent.agent_id)}
    >
      <span className="kb-builder-chip">{agent.kind}</span>
      <strong>{agent.diagnosis_id || agent.agent_id}</strong>
      <span className="inspector-run-meta">
        {agent.status}
        {` · ${agent.call_count} call${agent.call_count === 1 ? "" : "s"}`}
        {` · ${formatTokenCount(agent.tokens?.prompt ?? 0)} in`}
        {usd ? ` · ${usd}` : ""}
      </span>
    </button>
  );
}
