import { kbDisplayName, shortKbHash } from "../../utils/evaluationFormat";
import { delineationStatusText } from "../../utils/delineationStatus";
import { PhaseCostCounter } from "./PhaseCostCounter";
import { useEvaluation } from "./state";

function planSummary(plan: ReturnType<typeof useEvaluation>["state"]["plan"]): string {
  if (!plan) {
    return "No cells ticked.";
  }
  const paid = plan.counts.paid ?? {};
  const paidBits = Object.entries(paid)
    .filter(([, count]) => count)
    .map(([step, count]) => `${step} ${count}`);
  const paidText = paidBits.length ? ` (${paidBits.join(", ")})` : "";
  const ticked = plan.counts.done + plan.counts.compute + plan.counts.rejected;
  return `${ticked} ticked: ${plan.counts.done} done, ${plan.counts.compute} to compute${paidText}`;
}

export function RunSection() {
  const { state, actions, setupReady } = useEvaluation();
  const running = state.job?.status === "running";
  const kbName = kbDisplayName(state.accepted?.kb || state.activeKb);
  const hash = shortKbHash(state.accepted?.kb_hash || state.kbHash);
  const delineators = Array.from(new Set([
    state.delineator,
    ...state.strategies,
  ].filter((name): name is string => Boolean(name))));
  const runDisabled = !setupReady || running || state.busy;
  return (
    <section
      className="evaluation-area evaluation-area-run"
      data-testid="evaluation-run"
      aria-label="Run"
      aria-disabled={!setupReady}
    >
      <header className="evaluation-section-header">
        <h3>Run</h3>
      </header>
      <p data-testid="evaluation-active-kb">KB: {kbName} · {hash || "—"}</p>
      <div className="evaluation-controls">
        <label className="home-llm-field">
          Delineator
          <select
            aria-label="Evaluation delineator"
            value={state.delineator}
            disabled={!setupReady}
            onChange={(event) => actions.setDelineator(event.target.value)}
          >
            {delineators.map((name) => <option key={name} value={name}>{name}</option>)}
          </select>
          {delineationStatusText(state.delineator, state.statuses) ? (
            <span data-testid="evaluation-run-delineator-status">
              {delineationStatusText(state.delineator, state.statuses)}
            </span>
          ) : null}
        </label>
        <label className="home-llm-field">
          Cost limit for the whole evaluation ($)
          <input
            aria-label="Cost limit for the whole evaluation ($)"
            inputMode="decimal"
            value={state.costLimit}
            disabled={!setupReady}
            onChange={(event) => actions.setCostLimit(event.target.value)}
          />
          <span className="home-llm-hint">
            One cap for all tests in this run together, not per test. When it is reached, no new paid call starts.
          </span>
        </label>
        <span className={runDisabled ? "signal-open-button-wrap is-disabled" : undefined} title={running ? "A job is running" : undefined}>
          <button
            type="button"
            className="signal-open-button"
            data-testid="evaluation-run-ticked"
            disabled={runDisabled}
            onClick={() => void actions.run()}
          >
            Run ticked
          </button>
        </span>
      </div>
      <p data-testid="evaluation-plan-summary">
        {planSummary(state.plan)}
        {state.costLimit.trim() ? "" : " Paid steps will be skipped: no cost limit"}
      </p>
      <PhaseCostCounter jobCost={state.job?.cost ?? null} kbCost={state.kbCost} />
      {state.job?.status === "running" ? (
        <p data-testid="evaluation-job-progress">Job running{state.job.folder ? ` · ${state.job.folder}` : ""}</p>
      ) : null}
    </section>
  );
}
