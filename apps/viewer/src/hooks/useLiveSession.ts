import { useCallback, useEffect, useState } from "react";

import {
  fetchLiveSession,
  liveEventsUrl,
  setLiveReasoningAuto,
  type LivePublicState,
  type LiveSessionEvent,
} from "../services/api";
import type { DiagnosisTimelinePayload, SignalEventLabel } from "../types";
import {
  applyTimelineDelta,
  DEFAULT_LIVE_PLOT_MODE,
  mergeEventMarkers,
  nextLiveRanking,
  type LivePlotMode,
} from "../utils/livePlot";

export type LiveHookState = {
  connected: boolean;
  status: string;
  samplesWritten: number;
  tokensUsed: number;
  tokenCap: number | null;
  reasoningAuto: boolean;
  reasoningPaused: "off" | "token_cap" | null;
  plotMode: LivePlotMode;
  samplingRate: number;
  signalId: string;
  eventMarkers: SignalEventLabel[];
  ranking: Array<Record<string, unknown>>;
  timeline: DiagnosisTimelinePayload | null;
  lastEvent: LiveSessionEvent | null;
  seq: number;
  coveredRanges: Array<{ start_sample: number; end_sample: number }>;
  lastRunEndSample: number | null;
  runReady: boolean;
  setReasoningAuto: (enabled: boolean) => void;
};

const EMPTY_LIVE: LiveHookState = {
  connected: false,
  status: "",
  samplesWritten: 0,
  tokensUsed: 0,
  tokenCap: null,
  reasoningAuto: true,
  reasoningPaused: null,
  plotMode: DEFAULT_LIVE_PLOT_MODE,
  samplingRate: 0,
  signalId: "",
  eventMarkers: [],
  ranking: [],
  timeline: null,
  lastEvent: null,
  seq: 0,
  coveredRanges: [],
  lastRunEndSample: null,
  runReady: false,
  setReasoningAuto: () => undefined,
};

/**
 * Subscribe to one live session. Pass null when the open signal is not that
 * session: a live recording must not replace any other open diagnosis session.
 */
function applyPublic(current: LiveHookState, body: LivePublicState): LiveHookState {
  return {
    ...current,
    status: body.status,
    samplesWritten: body.samples_written,
    tokensUsed: body.tokens_used,
    tokenCap: body.token_cap,
    reasoningAuto: body.reasoning_auto,
    reasoningPaused: body.reasoning_paused ?? null,
    plotMode: body.plot_mode === "sweep" ? "sweep" : "scroll",
    samplingRate: body.sampling_rate,
    signalId: body.signal_id,
    eventMarkers: body.event_markers ?? [],
    ranking: Array.isArray(body.ranking) ? body.ranking : current.ranking,
    timeline: body.timeline ?? current.timeline,
    seq: body.flushed_seq ?? body.seq ?? current.seq,
    coveredRanges: body.covered_ranges ?? current.coveredRanges,
    lastRunEndSample: body.last_run_end_sample ?? current.lastRunEndSample,
    runReady: Boolean(body.run_ready),
  };
}

function applyEvent(current: LiveHookState, payload: LiveSessionEvent): LiveHookState {
  const timeline = payload.kind === "delta"
    ? (payload.timeline ?? current.timeline)
    : (payload.timeline ?? applyTimelineDelta(current.timeline, payload.timeline_delta ?? null));
  return {
    ...current,
    connected: true,
    status: payload.status ?? current.status,
    samplesWritten: payload.samples_written ?? current.samplesWritten,
    tokensUsed: payload.tokens_used ?? current.tokensUsed,
    tokenCap: payload.token_cap === undefined ? current.tokenCap : payload.token_cap,
    reasoningAuto: payload.reasoning_auto ?? current.reasoningAuto,
    plotMode: payload.plot_mode === "sweep"
      ? "sweep"
      : payload.plot_mode === "scroll"
        ? "scroll"
        : current.plotMode,
    samplingRate: payload.sampling_rate ?? current.samplingRate,
    signalId: payload.signal_id || current.signalId,
    eventMarkers: mergeEventMarkers(current.eventMarkers, payload.event_markers ?? []),
    ranking: nextLiveRanking(current.ranking, payload),
    timeline,
    lastEvent: payload,
    seq: payload.seq,
    coveredRanges: payload.covered_ranges ?? current.coveredRanges,
    lastRunEndSample:
      payload.last_run_end_sample !== undefined
        ? payload.last_run_end_sample
        : current.lastRunEndSample,
    runReady: payload.run_ready ?? current.runReady,
  };
}

export function useLiveSession(sessionId: string | null): LiveHookState {
  const [state, setState] = useState<LiveHookState>(EMPTY_LIVE);

  const setReasoningAuto = useCallback((enabled: boolean) => {
    if (!sessionId) {
      return;
    }
    void setLiveReasoningAuto(sessionId, enabled)
      .then((body) => {
        setState((current) => applyPublic(current, body));
      })
      .catch(() => undefined);
  }, [sessionId]);

  useEffect(() => {
    if (!sessionId) {
      setState(EMPTY_LIVE);
      return;
    }
    let cancelled = false;
    let source: EventSource | null = null;

    const attach = (since: number) => {
      if (cancelled) {
        return;
      }
      source = new EventSource(liveEventsUrl(sessionId, since));
      source.onmessage = (message) => {
        let payload: LiveSessionEvent;
        try {
          payload = JSON.parse(message.data) as LiveSessionEvent;
        } catch {
          return;
        }
        if (cancelled) {
          return;
        }
        setState((current) => applyEvent(current, payload));
      };
      source.onerror = () => {
        if (!cancelled) {
          setState((current) => ({ ...current, connected: false }));
        }
      };
    };

    fetchLiveSession(sessionId)
      .then((body) => {
        if (cancelled) {
          return;
        }
        setState((current) => applyPublic(current, body));
        attach(body.flushed_seq ?? 0);
      })
      .catch(() => {
        attach(0);
      });
    return () => {
      cancelled = true;
      source?.close();
    };
  }, [sessionId]);

  return { ...state, setReasoningAuto };
}
