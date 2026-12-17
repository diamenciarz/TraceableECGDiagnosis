import { useEffect, useState } from "react";

import { useEscapeToClose } from "../../hooks/useEscapeToClose";
import {
  compareBuilderGraphs,
  fetchBuilderRuns,
  matchBuilderDiagnoses,
  type BuilderRunSummary,
  type CompareDiagnosisRow,
  type CompareReport,
  type CompareScore,
} from "../../services/api";
import { formatApiError } from "../../utils/apiError";
import { DEFAULT_COST_LIMIT_USD } from "../../constants";
import { CompareRuleBoards, formatNameLabel, type CompareRuleBoard } from "../kb/CompareRuleBoards";

type ComparePageProps = {
  open: boolean;
  onClose: () => void;
};

const SCORE_ORDER = [
  ["diagnosis_overlap", "Diagnosis overlap"],
  ["rule_agreement", "Rule agreement"],
  ["threshold_agreement", "Threshold agreement"],
  ["citation_overlap", "Citation overlap"],
  ["patient_agreement", "Patient agreement"],
] as const;

function formatScore(value: number | null | undefined): string {
  if (value == null || Number.isNaN(value)) {
    return "—";
  }
  return `${(value * 100).toFixed(1)}%`;
}

function builderName(run: BuilderRunSummary): string {
  const name = (run.builder || run.agent_name || "").trim();
  return name || "—";
}

function parentName(run: BuilderRunSummary): string {
  const parent = (run.parent || "").trim();
  return parent || "—";
}

function graphCaption(path: string): string {
  const parts = path.split("/");
  const checkpoint = parts.indexOf("checkpoints");
  if (checkpoint >= 0 && parts[checkpoint + 1]) {
    return parts[checkpoint + 1];
  }
  return "Current";
}

function bandTitle(row: CompareDiagnosisRow): string {
  if (row.kind === "llm") {
    return (row.reason || "").trim() || "Matched by the model";
  }
  if (row.kind === "candidate") {
    return "Proposed pair";
  }
  return "Exact match";
}

export function ComparePage({ open, onClose }: ComparePageProps) {
  useEscapeToClose(open, onClose);
  const [runs, setRuns] = useState<BuilderRunSummary[]>([]);
  const [pathA, setPathA] = useState("");
  const [pathB, setPathB] = useState("");
  const [compared, setCompared] = useState<{ a: string; b: string } | null>(null);
  const [report, setReport] = useState<CompareReport | null>(null);
  const [busy, setBusy] = useState(false);
  const [matching, setMatching] = useState(false);
  const [matcher, setMatcher] = useState("earlier");
  const [costLimit, setCostLimit] = useState(String(DEFAULT_COST_LIMIT_USD));
  const [error, setError] = useState<string | null>(null);
  const [loadingRuns, setLoadingRuns] = useState(false);

  useEffect(() => {
    if (!open) {
      return;
    }
    let cancelled = false;
    setLoadingRuns(true);
    setError(null);
    void fetchBuilderRuns()
      .then((listed) => {
        if (!cancelled) {
          setRuns(listed);
        }
      })
      .catch((caught: unknown) => {
        if (!cancelled) {
          setError(formatApiError(caught));
        }
      })
      .finally(() => {
        if (!cancelled) {
          setLoadingRuns(false);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [open]);

  if (!open) {
    return null;
  }

  const canCompare = Boolean(pathA && pathB && pathA !== pathB && !busy && !matching);
  const rows = report?.diagnoses.rows ?? [];
  const matched = rows.filter((row) => (row.kind === "exact" || row.kind === "llm") && row.a && row.b);
  const proposed = rows.filter((row) => row.kind === "candidate" && row.a && row.b);
  const unmatchedA = rows.filter((row) => row.kind === "only_a" && row.a);
  const unmatchedB = rows.filter((row) => row.kind === "only_b" && row.b);
  const decisionsApplied = Boolean(report?.diagnoses.decisions_applied);
  const pairMatchesReport = Boolean(compared && compared.a === pathA && compared.b === pathB);
  const canMatch = Boolean(pairMatchesReport && !busy && !matching);
  const boards = (report?.rules.boards ?? []) as CompareRuleBoard[];
  const summary = report?.summary;

  async function onCompare() {
    if (!pathA || !pathB || pathA === pathB) {
      return;
    }
    setBusy(true);
    setError(null);
    try {
      const next = await compareBuilderGraphs(pathA, pathB);
      setCompared({ a: pathA, b: pathB });
      setReport(next);
    } catch (caught) {
      setReport(null);
      setError(formatApiError(caught));
    } finally {
      setBusy(false);
    }
  }

  async function onMatch() {
    if (!pathA || !pathB || pathA === pathB) {
      return;
    }
    setMatching(true);
    setError(null);
    try {
      const parsed = Number(costLimit);
      const next = await matchBuilderDiagnoses(pathA, pathB, {
        matcher: matcher || "earlier",
        costLimitUsd: Number.isFinite(parsed) ? parsed : DEFAULT_COST_LIMIT_USD,
      });
      setReport(next);
    } catch (caught) {
      setError(formatApiError(caught));
    } finally {
      setMatching(false);
    }
  }

  return (
    <div className="compare-page" data-testid="compare-page">
      <header className="compare-page-header">
        <h2>Compare Knowledge Bases</h2>
        <button type="button" className="signal-open-button" onClick={onClose}>
          Close
        </button>
      </header>
      <div className="compare-page-body">
        <section className="compare-picker" data-testid="compare-picker" aria-label="Choose two knowledge bases">
          <PairColumn
            side="a"
            title="Knowledge Base A"
            runs={runs}
            selected={pathA}
            onSelect={setPathA}
          />
          <PairColumn
            side="b"
            title="Knowledge Base B"
            runs={runs}
            selected={pathB}
            onSelect={setPathB}
          />
          <div className="compare-picker-actions">
            {loadingRuns ? <p className="compare-note">Loading knowledge bases…</p> : null}
            {!loadingRuns && runs.length === 0 ? (
              <p className="compare-note" data-testid="compare-picker-empty">No knowledge bases to compare yet.</p>
            ) : null}
            <span title={pathA && pathB && pathA === pathB ? "Choose two different knowledge bases." : undefined}>
              <button
                type="button"
                className="signal-open-button"
                data-testid="compare-confirm"
                disabled={!canCompare}
                onClick={() => void onCompare()}
              >
                {busy ? "Comparing…" : "Compare"}
              </button>
            </span>
            {error ? <p className="compare-error" data-testid="compare-error">{error}</p> : null}
          </div>
        </section>

        {summary ? (
          <>
            <section className="compare-summary" data-testid="compare-summary" aria-label="Comparison scores">
              {SCORE_ORDER.map(([key, label]) => (
                <ScoreCard key={key} testId={`compare-score-${key.replaceAll("_", "-")}`} label={label} score={summary[key]} />
              ))}
            </section>

            <section className="compare-alignment" data-testid="compare-alignment" aria-label="Diagnosis alignment">
              <div className="compare-alignment-heading">
                <h3>Diagnosis alignment</h3>
                <label className="home-llm-field">
                  Matcher
                  <select
                    data-testid="compare-matcher"
                    value={matcher}
                    onChange={(event) => setMatcher(event.target.value || "earlier")}
                  >
                    <option value="earlier">Earlier matcher</option>
                    <option value="kb_matching-V1">kb_matching V1</option>
                  </select>
                </label>
                <label className="home-llm-field">
                  Cost limit for the whole compare ($)
                  <input
                    data-testid="compare-cost-limit"
                    inputMode="decimal"
                    value={costLimit}
                    onChange={(event) => setCostLimit(event.target.value)}
                  />
                </label>
                <button
                  type="button"
                  className="signal-open-button"
                  data-testid="compare-match-diagnoses"
                  disabled={!canMatch}
                  onClick={() => void onMatch()}
                >
                  {matching
                    ? "Matching…"
                    : decisionsApplied
                      ? "Match again"
                      : matcher === "kb_matching-V1"
                        ? "Match diagnoses and rules"
                        : "Match diagnoses"}
                </button>
              </div>
              {proposed.length > 0 ? (
                <p className="compare-note" data-testid="compare-proposed-note">
                  Proposed pairs are not counted until you match diagnoses.
                </p>
              ) : null}
              <div className="compare-alignment-grid">
                <div className="compare-alignment-edge" data-side="a" data-testid="compare-unmatched-a">
                  {unmatchedA.map((row) => (
                    <div key={`a-${row.a}-${row.b}`} className="compare-chip is-a" data-testid={`compare-unmatched-a-${row.a}`}>
                      {formatNameLabel(row.a_name, row.a)}
                    </div>
                  ))}
                </div>
                <div className="compare-alignment-matched">
                  {matched.map((row) => (
                    <div className="compare-alignment-pair" data-kind={row.kind} key={`${row.kind}-${row.a}-${row.b}`}>
                      <div className="compare-chip is-neutral">{formatNameLabel(row.a_name, row.a)}</div>
                      <span
                        className="compare-band"
                        data-testid={`compare-band-${row.a}`}
                        data-kind={row.kind}
                        title={bandTitle(row)}
                      />
                      <div className="compare-chip is-neutral">{formatNameLabel(row.b_name, row.b)}</div>
                      {row.kind === "llm" && row.reason ? (
                        <p className="compare-note compare-reason" data-testid={`compare-reason-${row.a}`}>{row.reason}</p>
                      ) : null}
                    </div>
                  ))}
                  {proposed.map((row) => (
                    <div className="compare-alignment-pair is-proposed" data-kind="candidate" key={`candidate-${row.a}-${row.b}`}>
                      <div className="compare-chip is-neutral">{formatNameLabel(row.a_name, row.a)}</div>
                      <span
                        className="compare-band is-proposed"
                        data-testid={`compare-proposed-${row.a}`}
                        data-kind="candidate"
                        title="Proposed pair"
                      />
                      <div className="compare-chip is-neutral">{formatNameLabel(row.b_name, row.b)}</div>
                    </div>
                  ))}
                </div>
                <div className="compare-alignment-edge" data-side="b" data-testid="compare-unmatched-b">
                  {unmatchedB.map((row) => (
                    <div key={`b-${row.a}-${row.b}`} className="compare-chip is-b" data-testid={`compare-unmatched-b-${row.b}`}>
                      {formatNameLabel(row.b_name, row.b)}
                    </div>
                  ))}
                </div>
              </div>
            </section>

            <section className="compare-drilldown" data-testid="compare-drilldown" aria-label="Diagnosis drill-down">
              <CompareRuleBoards
                boards={boards}
                diagnosisRows={rows.map((row) => ({
                  a: row.a,
                  b: row.b,
                  kind: row.kind,
                  score: row.score,
                }))}
              />
            </section>

            <section className="compare-coverage" data-testid="compare-source-coverage" aria-label="Source coverage">
              <h3>Source coverage</h3>
              <p className="compare-note">{report?.source_coverage.passage_rule}</p>
              {(report?.source_coverage.sources ?? []).length === 0 ? (
                <p className="compare-note">Neither knowledge base cites a source section.</p>
              ) : (report?.source_coverage.sources ?? []).map((source) => (
                <div key={source.source_id} className="compare-coverage-source" data-testid={`compare-source-${source.source_id}`}>
                  <h4>{source.source_id}</h4>
                  <div className="compare-coverage-labels">
                    {source.sections.map((section) => (
                      <span key={section.section_id} title={section.section || section.section_id}>
                        {section.section || section.section_id}
                      </span>
                    ))}
                  </div>
                  <CoverageTrack side="a" sections={source.sections} />
                  <CoverageTrack side="b" sections={source.sections} />
                </div>
              ))}
            </section>

            <section className="compare-patients" data-testid="compare-patient-agreement" aria-label="Patient agreement">
              <h3>Patient agreement</h3>
              <p className="compare-note" data-testid="compare-patient-empty">
                {summary.patient_agreement.explanation}
              </p>
              <table className="compare-patient-grid" data-testid="compare-patient-grid">
                <thead>
                  <tr>
                    <th>Patient</th>
                    <th>Diagnosis</th>
                    <th>A only</th>
                    <th>B only</th>
                    <th>Both</th>
                    <th>Neither</th>
                  </tr>
                </thead>
                <tbody>
                  <tr>
                    <td colSpan={6}>No evaluation test set is chosen, so this grid is empty.</td>
                  </tr>
                </tbody>
              </table>
            </section>
          </>
        ) : null}
      </div>
    </div>
  );
}

function ScoreCard({ testId, label, score }: { testId: string; label: string; score: CompareScore }) {
  const empty = score.value == null;
  return (
    <article className={`compare-score${empty ? " is-empty" : ""}`} data-testid={testId}>
      <h3>{label}</h3>
      <p className="compare-score-value">{formatScore(score.value)}</p>
      <p className="compare-score-explanation">{score.explanation}</p>
    </article>
  );
}

function PairColumn({
  side,
  title,
  runs,
  selected,
  onSelect,
}: {
  side: "a" | "b";
  title: string;
  runs: BuilderRunSummary[];
  selected: string;
  onSelect: (path: string) => void;
}) {
  return (
    <div className={`compare-picker-column is-${side}`} data-testid={`compare-column-${side}`}>
      <h3>{title}</h3>
      {runs.map((run) => (
        <div key={run.id} className="compare-run" data-testid={`compare-run-${side}-${run.id}`}>
          <div className="compare-run-meta">
            <strong>{run.id}</strong>
            <span data-testid={`compare-parent-${side}-${run.id}`}>Parent {parentName(run)}</span>
            <span data-testid={`compare-builder-${side}-${run.id}`}>Builder {builderName(run)}</span>
          </div>
          {(run.graphs ?? []).map((path) => (
            <button
              key={path}
              type="button"
              className={`compare-choice${selected === path ? " is-selected" : ""}`}
              aria-pressed={selected === path}
              data-testid={`compare-choice-${side}-${path}`}
              onClick={() => onSelect(path)}
            >
              {graphCaption(path)}
              <span className="compare-choice-path">{path}</span>
            </button>
          ))}
        </div>
      ))}
    </div>
  );
}

function CoverageTrack({
  side,
  sections,
}: {
  side: "a" | "b";
  sections: Array<{ section_id: string; a: boolean; b: boolean }>;
}) {
  return (
    <div className={`compare-coverage-track is-${side}`} aria-label={`Knowledge base ${side.toUpperCase()}`}>
      {sections.map((section) => {
        const cited = side === "a" ? section.a : section.b;
        return (
          <span
            key={section.section_id}
            className={`compare-coverage-cell${cited ? " is-cited" : " is-gap"}`}
            data-testid={`compare-coverage-${section.section_id}-${side}`}
            title={cited ? `${section.section_id} cited` : `${section.section_id} not cited`}
          />
        );
      })}
    </div>
  );
}
