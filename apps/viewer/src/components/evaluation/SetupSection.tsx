import { kbDisplayName, shortKbHash } from "../../utils/evaluationFormat";
import { delineationStatusText } from "../../utils/delineationStatus";
import { useEvaluation } from "./state";
import type { AgentName } from "./state";

const AGENT_ROWS: { id: AgentName; label: string }[] = [
  { id: "patient_values", label: "Patient values" },
  { id: "reasoning", label: "Reasoning" },
  { id: "judge", label: "Judge" },
];

function CoverageWarning() {
  const { state } = useEvaluation();
  const rows = state.coverage?.uncovered ?? [];
  if (rows.length === 0) {
    return null;
  }
  return (
    <div
      className="evaluation-coverage-warning"
      data-testid="evaluation-coverage-warning"
      role="status"
    >
      <p>Labels this KB cannot diagnose</p>
      <ul>
        {rows.map((row) => (
          <li
            key={`${row.dataset}:${row.diagnosis}`}
            data-testid={`evaluation-coverage-row-${row.dataset}-${row.diagnosis}`}
          >
            {row.diagnosis} · {row.dataset} · {row.record_count}
          </li>
        ))}
      </ul>
    </div>
  );
}

export function SetupSection() {
  const { state, actions } = useEvaluation();
  const kbName = kbDisplayName(state.accepted?.kb || state.activeKb);
  const hash = shortKbHash(state.accepted?.kb_hash || state.kbHash);

  if (state.setupMode === "fixed" && state.accepted) {
    const agents = state.accepted.agents;
    const line = [
      kbName,
      `patient values ${agents.patient_values.version} / ${agents.patient_values.model}`,
      `reasoning ${agents.reasoning.version} / ${agents.reasoning.model}`,
      `judge ${agents.judge.version} / ${agents.judge.model}`,
    ].join(" · ");
    return (
      <section className="evaluation-area evaluation-area-setup" data-testid="evaluation-setup" aria-label="Setup">
        <header className="evaluation-section-header">
          <h3>Setup</h3>
        </header>
        <p data-testid="evaluation-setup-line" className="evaluation-setup-line">{line}</p>
        {state.setupNotice ? <p className="evaluation-error" role="alert">{state.setupNotice}</p> : null}
        <CoverageWarning />
        <button
          type="button"
          className="signal-open-button"
          data-testid="evaluation-new-setup"
          onClick={actions.newSetup}
        >
          New setup
        </button>
      </section>
    );
  }

  return (
    <section className="evaluation-area evaluation-area-setup" data-testid="evaluation-setup" aria-label="Setup">
      <header className="evaluation-section-header">
        <h3>Setup</h3>
      </header>
      <p data-testid="evaluation-setup-kb">
        KB: {kbName} · {hash || "—"}
      </p>
      <div className="evaluation-setup-agents">
        {AGENT_ROWS.map((row) => {
          const catalog = state.agents?.[row.id];
          const chosen = state.draft[row.id];
          return (
            <div key={row.id} className="evaluation-setup-agent" data-testid={`evaluation-setup-agent-${row.id}`}>
              <span>{row.label}</span>
              <label>
                Version
                <select
                  aria-label={`${row.label} version`}
                  value={chosen.version}
                  onChange={(event) => actions.setDraftAgent(row.id, "version", event.target.value)}
                >
                  {(catalog?.versions ?? []).map((item) => (
                    <option key={item.version} value={item.version}>
                      {item.version}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Model
                <select
                  aria-label={`${row.label} model`}
                  value={chosen.model}
                  onChange={(event) => actions.setDraftAgent(row.id, "model", event.target.value)}
                >
                  {(catalog?.models ?? []).map((model) => (
                    <option key={model} value={model}>{model}</option>
                  ))}
                </select>
              </label>
            </div>
          );
        })}
      </div>
      <label>
        Delineator
        <select
          aria-label="Setup delineator"
          data-testid="evaluation-setup-delineator"
          value={state.delineator}
          onChange={(event) => actions.setDelineator(event.target.value)}
        >
          {(state.strategies.length ? state.strategies : (state.delineator ? [state.delineator] : [])).map((name) => (
            <option key={name} value={name}>{name}</option>
          ))}
        </select>
        {delineationStatusText(state.delineator, state.statuses) ? (
          <span data-testid="evaluation-setup-delineator-status">
            {delineationStatusText(state.delineator, state.statuses)}
          </span>
        ) : null}
      </label>
      <label>
        <input
          type="checkbox"
          data-testid="evaluation-setup-reasoning"
          checked={state.reasoningEnabled}
          onChange={(event) => actions.setReasoningEnabled(event.target.checked)}
        />
        Reasoning
      </label>
      <label>
        <input
          type="checkbox"
          data-testid="evaluation-setup-preclose"
          checked={state.precloseEnabled}
          onChange={(event) => actions.setPrecloseEnabled(event.target.checked)}
        />
        Pre-close
      </label>
      <p data-testid="evaluation-setup-adr-note">
        Agent identity is the version name plus the model. An edit that keeps the name can still hit the cache.
      </p>
      {state.setupNotice ? <p className="evaluation-error" role="alert">{state.setupNotice}</p> : null}
      <CoverageWarning />
      <button
        type="button"
        className="signal-open-button"
        data-testid="evaluation-setup-accept"
        disabled={state.busy}
        onClick={() => void actions.acceptSetup()}
      >
        Confirm
      </button>
    </section>
  );
}
