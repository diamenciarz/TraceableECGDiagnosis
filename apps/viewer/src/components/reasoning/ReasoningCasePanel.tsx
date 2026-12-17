import { useEffect, useState } from "react";

import {
  fetchBuilderGraphStats,
  fetchReasoningCase,
  type BuilderGraphStats,
  type ReasoningCasePayload,
} from "../../services/api";

function GraphStatsPanel({ stats, loaded }: { stats: BuilderGraphStats | null; loaded: string }) {
  if (!loaded) {
    return <p className="kb-builder-progress-note">No graph path in the case.</p>;
  }
  if (!stats) {
    return <p className="kb-builder-progress-note">Loading graph statistics…</p>;
  }
  const types = stats.node_types || {};
  return (
    <div className="kb-builder-stats" data-testid="reasoning-graph-stats">
      <strong>Graph</strong>
      <table className="kb-builder-table">
        <tbody>
          <tr><th>Nodes</th><td>{stats.node_count}</td></tr>
          <tr><th>Diagnosis</th><td>{types.Diagnosis ?? 0}</td></tr>
          <tr><th>Rule</th><td>{types.Rule ?? 0}</td></tr>
        </tbody>
      </table>
    </div>
  );
}

function fallbackCase(params: {
  graphPath?: string | null;
  signalId?: string | null;
  windowStartSample?: number;
  windowEndSample?: number;
}): ReasoningCasePayload {
  return {
    signal_id: params.signalId || "",
    graph_path: params.graphPath || "",
    slot_range: "",
    evaluability: {},
    case_facts: [],
    candidates: [],
    patient_fields: { available: [], missing: [] },
    documents: [],
  };
}

export function ReasoningCasePanel({
  runPath,
  graphPath,
  signalId,
  windowStartSample,
  windowEndSample,
}: {
  runPath: string;
  graphPath?: string | null;
  signalId?: string | null;
  windowStartSample?: number;
  windowEndSample?: number;
}) {
  const [payload, setPayload] = useState<ReasoningCasePayload | null>(null);
  const [error, setError] = useState("");
  const [stats, setStats] = useState<BuilderGraphStats | null>(null);
  const usable = (runPath || "").trim();

  useEffect(() => {
    if (!usable) {
      setPayload(fallbackCase({ graphPath, signalId, windowStartSample, windowEndSample }));
      setError("");
      return;
    }
    let cancelled = false;
    setError("");
    void fetchReasoningCase(usable)
      .then((next) => {
        if (!cancelled) {
          setPayload(next);
        }
      })
      .catch((err: unknown) => {
        if (!cancelled) {
          setPayload(fallbackCase({ graphPath, signalId, windowStartSample, windowEndSample }));
          setError(err instanceof Error ? err.message : "Could not load case.");
        }
      });
    return () => {
      cancelled = true;
    };
  }, [usable, graphPath, signalId, windowStartSample, windowEndSample]);

  const graphLabel = payload?.graph_path || graphPath || "";
  useEffect(() => {
    if (!graphLabel) {
      setStats(null);
      return;
    }
    let cancelled = false;
    void fetchBuilderGraphStats(graphLabel)
      .then((next) => {
        if (!cancelled) {
          setStats(next);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setStats(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [graphLabel]);

  const facts = payload?.case_facts?.length
    ? payload.case_facts
    : formatEvaluabilityFacts(payload?.evaluability);
  const patient = payload?.patient_fields || { available: [], missing: [] };

  return (
    <div className="reasoning-case-panel" data-testid="reasoning-case-panel">
      {error ? <p className="kb-builder-progress-note">{error}</p> : null}
      <section className="reasoning-case-facts" data-testid="reasoning-case-facts">
        <strong>Case facts</strong>
        {facts.length === 0 ? (
          <p className="kb-builder-progress-note">No evaluability summary yet.</p>
        ) : (
          <ul>
            {facts.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        )}
      </section>
      <section data-testid="reasoning-case-recording">
        <strong>Recording</strong>
        <p className="kb-builder-progress-note">
          {payload?.signal_id || signalId || "No signal selected"}
        </p>
        <p className="kb-builder-progress-note">
          Slot / window:{" "}
          {payload?.slot_range
            || formatSampleWindow(windowStartSample, windowEndSample)
            || "—"}
        </p>
      </section>
      <GraphStatsPanel stats={stats} loaded={graphLabel} />
      <section data-testid="reasoning-case-patient">
        <strong>Patient fields</strong>
        <p className="kb-builder-progress-note">Available</p>
        {(patient.available?.length ?? 0) === 0 ? (
          <p className="kb-builder-progress-note">None listed</p>
        ) : (
          <ul>
            {(patient.available ?? []).map((row) => (
              <li key={row}>{row}</li>
            ))}
          </ul>
        )}
        <p className="kb-builder-progress-note">Missing</p>
        {(patient.missing?.length ?? 0) === 0 ? (
          <p className="kb-builder-progress-note">None listed</p>
        ) : (
          <ul>
            {(patient.missing ?? []).map((row) => (
              <li key={row}>{row}</li>
            ))}
          </ul>
        )}
      </section>
      <section data-testid="reasoning-case-documents">
        <strong>Documents</strong>
        {(payload?.documents?.length ?? 0) === 0 ? (
          <p className="kb-builder-progress-note">No documents in the case pack.</p>
        ) : (
          <ul>
            {(payload?.documents ?? []).map((doc) => {
              const id = typeof doc === "string" ? doc : (doc.id ?? doc.name ?? "document");
              const label = typeof doc === "string" ? doc : (doc.name ?? doc.id ?? doc);
              return (
                <li key={String(id)}>{String(label)}</li>
              );
            })}
          </ul>
        )}
      </section>
    </div>
  );
}

function formatSampleWindow(start?: number, end?: number): string {
  if (start == null && end == null) {
    return "";
  }
  if (start != null && end != null) {
    return `${start}–${end} samples`;
  }
  return String(start ?? end);
}

function formatEvaluabilityFacts(evaluability: ReasoningCasePayload["evaluability"] | undefined): string[] {
  if (!evaluability) {
    return [];
  }
  const lines: string[] = [];
  const beats = evaluability.analysable_beats;
  if (typeof beats === "number") {
    lines.push(`${beats} analysable beat${beats === 1 ? "" : "s"} in the window`);
  }
  const missing = evaluability.missing_inputs;
  if (Array.isArray(missing) && missing.length) {
    lines.push(`Missing inputs: ${missing.join(", ")}`);
  }
  return lines;
}
