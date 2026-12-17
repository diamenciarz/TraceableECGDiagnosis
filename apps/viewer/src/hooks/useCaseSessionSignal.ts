import { useEffect, useState } from "react";

import { fetchSignal } from "../services/api";
import type { SignalDataPayload } from "../types";
import { stageIsReady, type CaseSessionHookState } from "../utils/caseSession";

export function useCaseSessionSignal(session: CaseSessionHookState | null): SignalDataPayload | null {
  const [payload, setPayload] = useState<SignalDataPayload | null>(null);
  const signalReady = Boolean(session && stageIsReady(session.stages, "signal"));

  useEffect(() => {
    if (!session || !signalReady || !session.signalId) {
      setPayload(null);
      return;
    }
    let cancelled = false;
    void fetchSignal(session.signalId, { graphPath: session.graphPath || undefined })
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
  }, [session, session?.graphPath, session?.signalId, signalReady]);

  return signalReady ? payload : null;
}
