import { useEffect, useRef, useState } from "react";

import {
  CASE_SESSION_STAGES,
  CASE_STAGE_LABEL,
  STAGE_LABEL_DELAY_MS,
  contextTabsDone,
  mappingReviewCounts,
  parseReasoningSubSteps,
  stageErrorReason,
  type CaseSessionStageName,
  type CaseStageRow,
  type CaseStageState,
} from "../../utils/caseSession";
import {
  normalizeCaseSessionReasoningAgent,
  type CaseSessionReasoningAgent,
} from "../../utils/uiPreferences";
import { DEFAULT_COST_LIMIT_USD } from "../../constants";
import { fetchReasoningAgents } from "../../services/api";
import { costLimitFromField } from "../../utils/costLimit";
import { CASE_SESSION_REASONING_AGENT_DEFAULT } from "../../utils/uiPreferences";
import { Icon } from "./Icon";

type StageProgressProps = {
  stages: Record<string, CaseStageRow>;
  onReportReadyClick?: () => void;
  onMappingClick?: () => void;
  onRunClick?: (costLimitUsd: number | null) => void;
  runEnabled?: boolean;
  reasoningAgent?: CaseSessionReasoningAgent;
  onReasoningAgentChange?: (agent: CaseSessionReasoningAgent) => void;
  /** When false, labels stay hidden until a segment runs longer than the analysis window. */
  forceLabels?: boolean;
  testId?: string;
};

function stateClass(state: CaseStageState | undefined): string {
  if (state === "running") {
    return "is-running";
  }
  if (state === "done") {
    return "is-done";
  }
  if (state === "error") {
    return "is-error";
  }
  if (state === "action_required") {
    return "is-action-required";
  }
  return "is-queued";
}

export function StageProgress({
  stages,
  onReportReadyClick,
  onMappingClick,
  onRunClick,
  runEnabled = false,
  reasoningAgent = CASE_SESSION_REASONING_AGENT_DEFAULT,
  onReasoningAgentChange,
  forceLabels = false,
  testId = "stage-progress",
}: StageProgressProps) {
  const [now, setNow] = useState(() => Date.now());
  const [reasoningAgents, setReasoningAgents] = useState<Array<{ name: string }>>([]);
  const runningStartedRef = useRef<Partial<Record<CaseSessionStageName, number>>>({});

  useEffect(() => {
    if (!onReasoningAgentChange) {
      return;
    }
    let cancelled = false;
    void fetchReasoningAgents()
      .then((rows) => {
        if (!cancelled) {
          setReasoningAgents(rows);
        }
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
  }, [onReasoningAgentChange]);

  useEffect(() => {
    for (const name of CASE_SESSION_STAGES) {
      if (stages[name]?.state === "running") {
        if (!runningStartedRef.current[name]) {
          runningStartedRef.current[name] = Date.now();
        }
      } else {
        delete runningStartedRef.current[name];
      }
    }
  }, [stages]);

  useEffect(() => {
    const hasRunning = CASE_SESSION_STAGES.some((name) => stages[name]?.state === "running");
    if (!hasRunning) {
      return;
    }
    const timer = window.setInterval(() => setNow(Date.now()), 500);
    return () => window.clearInterval(timer);
  }, [stages]);

  const showLabels = forceLabels
    || CASE_SESSION_STAGES.some((name) => {
      const row = stages[name];
      if (!row) {
        return false;
      }
      if (row.state === "done" || row.state === "error" || row.state === "action_required") {
        return true;
      }
      if (row.state !== "running") {
        return false;
      }
      const started = runningStartedRef.current[name];
      return started !== undefined && now - started >= STAGE_LABEL_DELAY_MS;
    });

  return (
    <div className="stage-progress" data-testid={testId} role="group" aria-label="Case session progress">
      {CASE_SESSION_STAGES.map((name) => {
        const row = stages[name] ?? { state: "queued" as const };
        const label = CASE_STAGE_LABEL[name];
        const reportReady = name === "report" && row.state === "done";
        const mappingOpen = name === "mapping" && (row.state === "action_required" || row.state === "done") && onMappingClick;
        const subSteps = name === "reasoning" ? parseReasoningSubSteps(row.detail) : [];
        const tabsDone = name === "context" ? contextTabsDone(row.detail) : null;
        const mappingCounts = name === "mapping" ? mappingReviewCounts(row.detail) : null;
        const mappingCount = mappingCounts
          ? mappingCounts.escalated + mappingCounts.decided
          : null;
        const errorReason = row.state === "error" ? stageErrorReason(row.detail) : "";
        const segmentTitle = errorReason || (row.state === "error" ? `${label}: error` : undefined);
        const segment = (
          <div
            className={`stage-progress-segment ${stateClass(row.state)}`}
            data-testid={`stage-progress-${name}`}
            data-state={row.state}
            aria-label={errorReason ? `${label}: error: ${errorReason}` : `${label}: ${row.state}`}
            title={segmentTitle}
          >
            {showLabels ? <span className="stage-progress-label">{label}</span> : null}
            {tabsDone != null ? (
              <span className="stage-progress-count" data-testid={`stage-progress-${name}-count`}>
                <span className="stage-progress-count-value">{tabsDone}</span>
                <span className="stage-progress-count-label">tabs done</span>
              </span>
            ) : null}
            {mappingCount != null && mappingCount > 0 ? (
              <span className="stage-progress-count" data-testid={`stage-progress-${name}-count`}>
                <span className="stage-progress-count-value">{mappingCount}</span>
                <span className="stage-progress-count-label">to review</span>
              </span>
            ) : null}
            {subSteps.length ? (
              <div className="stage-progress-substeps" data-testid={`stage-progress-${name}-substeps`}>
                {subSteps.map((step) => (
                  <span
                    key={step.id}
                    className={`stage-progress-substep ${stateClass(step.state)}`}
                    data-testid={`stage-progress-substep-${step.id}`}
                    aria-label={`${step.label}: ${step.state}`}
                    title={`${step.label}: ${step.state}`}
                  >
                    {step.id}
                  </span>
                ))}
              </div>
            ) : null}
            {name === "reasoning" ? (
              <>
                {onReasoningAgentChange ? (
                  <label className="stage-progress-agent-select">
                    <span className="visually-hidden">Reasoning agent</span>
                    <select
                      data-testid="stage-progress-reasoning-agent"
                      value={reasoningAgent || CASE_SESSION_REASONING_AGENT_DEFAULT}
                      disabled={row.state === "running"}
                      onChange={(event) => onReasoningAgentChange(
                        normalizeCaseSessionReasoningAgent(event.target.value),
                      )}
                      aria-label="Reasoning agent"
                    >
                      {(reasoningAgents.length
                        ? reasoningAgents
                        : [{ name: CASE_SESSION_REASONING_AGENT_DEFAULT }]
                      ).map((agent) => (
                        <option key={agent.name} value={agent.name}>{agent.name}</option>
                      ))}
                    </select>
                  </label>
                ) : null}
                <label className="stage-progress-agent-select">
                  <span className="visually-hidden">Cost limit for this run ($)</span>
                  <input
                    data-testid="stage-progress-cost-limit"
                    inputMode="decimal"
                    defaultValue={String(DEFAULT_COST_LIMIT_USD)}
                    aria-label="Cost limit for this run ($)"
                    onChange={(event) => {
                      event.currentTarget.dataset.value = event.target.value;
                    }}
                  />
                </label>
                <button
                  type="button"
                  className="stage-progress-run-button"
                  data-testid="stage-progress-run-button"
                  onClick={(event) => {
                    const field = event.currentTarget.parentElement?.querySelector<HTMLInputElement>(
                      "[data-testid='stage-progress-cost-limit']",
                    );
                    onRunClick?.(costLimitFromField(field?.value ?? "", DEFAULT_COST_LIMIT_USD));
                  }}
                  disabled={!runEnabled}
                  title="Run reasoning on the current signal window"
                  aria-label="Run reasoning"
                >
                  <Icon name="run" label="Run" />
                </button>
              </>
            ) : null}
          </div>
        );
        if (reportReady) {
          return (
            <button
              key={name}
              type="button"
              className="stage-progress-report-button"
              data-testid="stage-progress-report-button"
              onClick={onReportReadyClick}
              title="Open the reasoning report"
              aria-label="Open report"
            >
              {segment}
            </button>
          );
        }
        if (mappingOpen) {
          return (
            <button
              key={name}
              type="button"
              className="stage-progress-report-button"
              data-testid="stage-progress-mapping-button"
              onClick={onMappingClick}
              title="Open mapping review"
              aria-label="Open mapping review"
            >
              {segment}
            </button>
          );
        }
        return (
          <div key={name} className="stage-progress-segment-wrap">
            {segment}
          </div>
        );
      })}
    </div>
  );
}
