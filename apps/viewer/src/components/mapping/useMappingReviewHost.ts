import { useCallback, useEffect, useRef, useState } from "react";

import { formatApiError } from "../../utils/apiError";
import {
  MAPPING_NEEDS_RERUN,
  type MappingReviewPayload,
  type MappingReviewPick,
} from "./mappingReviewModel";

/** What a host supplies: where one record's review is read, drafted and accepted. */
export type MappingReviewHostApi = {
  fetch: () => Promise<MappingReviewPayload>;
  saveDraft: (picks: MappingReviewPick[]) => Promise<unknown>;
  accept: (picks: MappingReviewPick[]) => Promise<unknown>;
};

export type MappingReviewHostOptions = {
  /** False while there is nothing to review: the hook stays idle. */
  open: boolean;
  /** Names the record (session id, setup + signal). Empty means no record to load. */
  identity: string;
  /** Any change refetches (for example the mapping stage state). */
  reloadKey?: string;
  api: MappingReviewHostApi;
  /** Maps a load failure to the shown text. */
  loadError?: (message: string) => string;
};

export type MappingReviewHostStatus = "idle" | "loading" | "ready" | "error";

export type MappingReviewHost = {
  status: MappingReviewHostStatus;
  error: string;
  payload: MappingReviewPayload | null;
  picks: MappingReviewPick[];
  accepting: boolean;
  acceptError: string;
  persist: (next: MappingReviewPick[]) => void;
  accept: () => void;
};

/**
 * The load / draft / accept state machine behind `MappingReview`.
 * The Wiki tab and the Evaluation review section both host the component through it.
 */
export function useMappingReviewHost({
  open,
  identity,
  reloadKey = "",
  api,
  loadError,
}: MappingReviewHostOptions): MappingReviewHost {
  const [payload, setPayload] = useState<MappingReviewPayload | null>(null);
  const [picks, setPicks] = useState<MappingReviewPick[]>([]);
  const [status, setStatus] = useState<MappingReviewHostStatus>("idle");
  const [error, setError] = useState("");
  const [accepting, setAccepting] = useState(false);
  const [acceptError, setAcceptError] = useState("");
  const apiRef = useRef(api);
  apiRef.current = api;
  const loadErrorRef = useRef(loadError);
  loadErrorRef.current = loadError;

  useEffect(() => {
    if (!open) {
      setPayload(null);
      setPicks([]);
      setStatus("idle");
      setError("");
      return;
    }
    if (!identity.trim()) {
      setPayload(null);
      setStatus("error");
      setError(MAPPING_NEEDS_RERUN);
      return;
    }
    let cancelled = false;
    setStatus("loading");
    void apiRef.current
      .fetch()
      .then((next) => {
        if (cancelled) {
          return;
        }
        setPayload(next);
        setPicks(next.draft ?? []);
        setStatus("ready");
      })
      .catch((err: unknown) => {
        if (cancelled) {
          return;
        }
        setPayload(null);
        setStatus("error");
        const message = formatApiError(err);
        setError(loadErrorRef.current ? loadErrorRef.current(message) : message);
      });
    return () => {
      cancelled = true;
    };
  }, [open, identity, reloadKey]);

  const persist = useCallback(
    (next: MappingReviewPick[]) => {
      setPicks(next);
      setAcceptError("");
      if (!identity.trim()) {
        return;
      }
      void apiRef.current.saveDraft(next).catch(() => undefined);
    },
    [identity],
  );

  const accept = useCallback(() => {
    if (!identity.trim()) {
      return;
    }
    setAccepting(true);
    setAcceptError("");
    void apiRef.current
      .accept(picks)
      .then(() => apiRef.current.fetch())
      .then((next) => {
        setPayload(next);
        setPicks(next.picks?.length ? next.picks : next.draft ?? picks);
      })
      .catch((err: unknown) => {
        setAcceptError(formatApiError(err));
      })
      .finally(() => setAccepting(false));
  }, [identity, picks]);

  return { status, error, payload, picks, accepting, acceptError, persist, accept };
}
