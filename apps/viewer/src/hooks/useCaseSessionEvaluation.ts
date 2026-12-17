import { useEffect, useState } from "react";

import { fetchCaseSessionEvaluation } from "../services/api";
import type { DiagnosisRankingEntry, RuleVisualization, SignalDataPayload } from "../types";
import { stageIsReady, type CaseSessionHookState } from "../utils/caseSession";

export type CaseSessionEvaluationPayload = {
  seq: number;
  signal: SignalDataPayload;
  rules: { visualization: RuleVisualization[] };
  ranking: DiagnosisRankingEntry[];
};

function mathFetchKey(session: CaseSessionHookState | null): number {
  if (!session?.sessionId) {
    return 0;
  }
  const math = session.stages.math;
  if (!math || math.state === "queued") {
    return 0;
  }
  return typeof math.seq === "number" ? math.seq : 0;
}

export function mergeCaseSessionSignalPayload(
  base: SignalDataPayload | null,
  evaluation: CaseSessionEvaluationPayload | null,
): SignalDataPayload | null {
  if (evaluation?.signal) {
    if (!base) {
      return evaluation.signal;
    }
    return {
      ...base,
      ...evaluation.signal,
      delineation: evaluation.signal.delineation ?? base.delineation,
    };
  }
  return base;
}

export function useCaseSessionEvaluation(
  session: CaseSessionHookState | null,
): CaseSessionEvaluationPayload | null {
  const [payload, setPayload] = useState<CaseSessionEvaluationPayload | null>(null);
  const mathKey = mathFetchKey(session);
  const mathReady = Boolean(
    session && (session.stages.math?.state === "running" || stageIsReady(session.stages, "math")),
  );

  useEffect(() => {
    if (!session?.sessionId || !mathReady || mathKey <= 0) {
      setPayload(null);
      return;
    }
    let cancelled = false;
    void fetchCaseSessionEvaluation(session.sessionId)
      .then((body) => {
        if (!cancelled) {
          setPayload(body);
        }
      })
      .catch(() => {
        if (!cancelled) {
          setPayload(null);
        }
      });
    return () => {
      cancelled = true;
    };
  }, [mathKey, mathReady, session?.sessionId]);

  return mathReady ? payload : null;
}
