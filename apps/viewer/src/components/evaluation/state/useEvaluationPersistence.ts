import { useEffect, useRef } from "react";

import { saveUiPreferences } from "../../../services/evaluationApi";
import { formatApiError } from "../../../utils/apiError";

export const EVALUATION_PERSIST_DEBOUNCE_MS = 200;

export type EvaluationPersistencePayload = {
  evaluation_splits: Record<string, string>;
};

type UseEvaluationPersistenceArgs = {
  ready: boolean;
  payload: EvaluationPersistencePayload;
  onSaved: (payload: EvaluationPersistencePayload) => void;
  onError: (message: string) => void;
};

/** Debounced writer for evaluation_splits. Writes whenever the payload changes. */
export function useEvaluationPersistence({
  ready,
  payload,
  onSaved,
  onError,
}: UseEvaluationPersistenceArgs) {
  const lastWritten = useRef<string | null>(null);
  const skippedHydration = useRef(false);
  const payloadRef = useRef(payload);
  payloadRef.current = payload;
  const onSavedRef = useRef(onSaved);
  const onErrorRef = useRef(onError);
  onSavedRef.current = onSaved;
  onErrorRef.current = onError;
  const serialized = JSON.stringify(payload);

  useEffect(() => {
    if (!ready) {
      skippedHydration.current = false;
      lastWritten.current = null;
      return;
    }
    if (!skippedHydration.current) {
      skippedHydration.current = true;
      lastWritten.current = serialized;
      return;
    }
    if (serialized === lastWritten.current) {
      return;
    }
    const timer = window.setTimeout(() => {
      const current = payloadRef.current;
      lastWritten.current = JSON.stringify(current);
      void saveUiPreferences({
        evaluation_splits: current.evaluation_splits,
      })
        .then(() => {
          onSavedRef.current(current);
        })
        .catch((err: unknown) => {
          onErrorRef.current(formatApiError(err));
        });
    }, EVALUATION_PERSIST_DEBOUNCE_MS);
    return () => window.clearTimeout(timer);
  }, [ready, serialized]);
}
