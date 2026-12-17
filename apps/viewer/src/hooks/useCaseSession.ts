import { useEffect, useState } from "react";

import { caseEventsUrl, fetchCaseSession } from "../services/api";
import {
  applyCaseSessionEvent,
  applyCaseSessionSnapshot,
  emptyCaseSessionState,
  type CaseSessionEvent,
  type CaseSessionHookState,
} from "../utils/caseSession";

export type { CaseSessionHookState } from "../utils/caseSession";

export function useCaseSession(sessionId: string | null): CaseSessionHookState {
  const [state, setState] = useState<CaseSessionHookState>(emptyCaseSessionState());

  useEffect(() => {
    if (!sessionId) {
      setState(emptyCaseSessionState());
      return;
    }
    let cancelled = false;
    const source = new EventSource(caseEventsUrl(sessionId, 0));
    fetchCaseSession(sessionId)
      .then((body) => {
        if (cancelled) {
          return;
        }
        setState((current) => applyCaseSessionSnapshot({ ...emptyCaseSessionState(sessionId), ...current }, body));
      })
      .catch(() => undefined);
    source.onmessage = (message) => {
      let payload: CaseSessionEvent;
      try {
        payload = JSON.parse(message.data) as CaseSessionEvent;
      } catch {
        return;
      }
      if (cancelled) {
        return;
      }
      setState((current) => applyCaseSessionEvent(current, payload));
    };
    source.onerror = () => {
      if (!cancelled) {
        setState((current) => ({ ...current, connected: false }));
      }
    };
    return () => {
      cancelled = true;
      source.close();
    };
  }, [sessionId]);

  return state;
}

/** Re-open SSE after the client already applied events through ``since``. */
export function resumeCaseSessionEvents(sessionId: string, since: number): EventSource {
  return new EventSource(caseEventsUrl(sessionId, since));
}
