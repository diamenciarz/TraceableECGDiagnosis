import { useMemo, useRef, useState } from "react";

import {
  ANALYSIS_OVERVIEW_POINTS,
  ANALYSIS_WINDOW_SECONDS,
  analysisWindowSampleCount,
  clampAnalysisWindow,
  rollingAverageOverview,
  slotBoundarySamples,
} from "../../analysisWindow";
import type { SignalEventLabel, SignalRegionLabel } from "../../types";

type CachedRange = {
  start_sample: number;
  end_sample: number;
};

type AnalysisWindowSliderProps = {
  overview: Array<number | null>;
  nSamples: number;
  samplingRate: number;
  windowStart: number;
  windowEnd: number;
  cachedRanges?: CachedRange[];
  regions?: SignalRegionLabel[];
  events?: SignalEventLabel[];
  lockedZoom?: { startFraction: number; endFraction: number } | null;
  onWindowChange?: (startSample: number, endSample: number) => void;
  onZoomPan?: (fractions: { startFraction: number; endFraction: number }) => void;
  onWindowCommit: (startSample: number, endSample: number) => void;
  /** Live recording. Follow live keeps the window on the newest samples. */
  live?: boolean;
  followLive?: boolean;
  onFollowLiveChange?: (follow: boolean) => void;
  tokensUsed?: number | null;
  reasoningAuto?: boolean;
  reasoningPaused?: "off" | "token_cap" | null;
  onReasoningAutoChange?: (enabled: boolean) => void;
};

export function AnalysisWindowSlider({
  overview,
  nSamples,
  samplingRate,
  windowStart,
  windowEnd,
  cachedRanges = [],
  regions = [],
  events = [],
  lockedZoom = null,
  onZoomPan,
  onWindowCommit,
  live = false,
  followLive = false,
  onFollowLiveChange,
  tokensUsed = null,
  reasoningAuto = true,
  reasoningPaused = null,
  onReasoningAutoChange,
}: AnalysisWindowSliderProps) {
  const trackRef = useRef<HTMLDivElement | null>(null);
  const dragOffsetRef = useRef(0);
  const draggingRef = useRef(false);
  const brushRef = useRef<HTMLDivElement | null>(null);
  const zoomDragRef = useRef<{
    span: number;
    grabOffset: number;
  } | null>(null);
  const [zoomDragging, setZoomDragging] = useState(false);
  const [draftWindow, setDraftWindow] = useState<{ start: number; end: number } | null>(null);
  const [hoverTip, setHoverTip] = useState<{ label: string; left: number; top: number } | null>(null);
  const windowLength = analysisWindowSampleCount(nSamples, samplingRate);
  const displayStart = draftWindow?.start ?? windowStart;
  const displayEnd = draftWindow?.end ?? windowEnd;

  const path = useMemo(() => {
    const points = rollingAverageOverview(overview, ANALYSIS_OVERVIEW_POINTS);
    if (points.length === 0) {
      return "";
    }
    let min = Number.POSITIVE_INFINITY;
    let max = Number.NEGATIVE_INFINITY;
    for (const [, value] of points) {
      if (typeof value !== "number" || !Number.isFinite(value)) {
        continue;
      }
      if (value < min) min = value;
      if (value > max) max = value;
    }
    if (!Number.isFinite(min) || !Number.isFinite(max)) {
      min = -1;
      max = 1;
    }
    const span = max - min || 1;
    let drawing = false;
    const commands: string[] = [];
    for (const [x, y] of points) {
      if (typeof y !== "number" || !Number.isFinite(y)) {
        drawing = false;
        continue;
      }
      const px = (x / Math.max(1, nSamples - 1)) * 100;
      const py = 100 - ((y - min) / span) * 100;
      commands.push(`${drawing ? "L" : "M"} ${px.toFixed(3)} ${py.toFixed(3)}`);
      drawing = true;
    }
    return commands.join(" ");
  }, [nSamples, overview]);

  if (nSamples <= 0) {
    return null;
  }

  const canSlide = nSamples > windowLength;
  const zoomSpan = lockedZoom ? lockedZoom.endFraction - lockedZoom.startFraction : 1;
  const zoomDraggable = Boolean(lockedZoom && onZoomPan && zoomSpan > 0 && zoomSpan < 0.999);
  const leftPct = (displayStart / nSamples) * 100;
  const widthPct = ((displayEnd - displayStart) / nSamples) * 100;
  const startSeconds = displayStart / Math.max(1, samplingRate);
  const endSeconds = displayEnd / Math.max(1, samplingRate);
  const durationSeconds = nSamples / Math.max(1, samplingRate);
  const slotBoundaries = slotBoundarySamples(nSamples, samplingRate);

  function sampleFromClientX(clientX: number, target?: EventTarget | null): number {
    const track = (target instanceof HTMLElement ? target : null) ?? trackRef.current;
    if (!track) {
      return displayStart;
    }
    const rect = track.getBoundingClientRect();
    const width = rect.width || 1;
    const ratio = (clientX - rect.left) / width;
    return Math.round(Math.min(1, Math.max(0, ratio)) * nSamples);
  }

  function windowFromStart(start: number) {
    return clampAnalysisWindow(start, start + windowLength, nSamples, samplingRate);
  }

  function previewStart(start: number) {
    const next = windowFromStart(start);
    setDraftWindow({ start: next.startSample, end: next.endSample });
  }

  function commitStart(start: number) {
    const next = windowFromStart(start);
    setDraftWindow(null);
    draggingRef.current = false;
    if (live && followLive) {
      onFollowLiveChange?.(false);
    }
    onWindowCommit(next.startSample, next.endSample);
  }

  function eventClientX(event: { clientX: number }): number | null {
    const value = Number(event.clientX);
    return Number.isFinite(value) ? value : null;
  }

  function beginZoomDrag(clientX: number, pointerId: number, target: HTMLElement) {
    const brush = brushRef.current;
    if (!zoomDraggable || !lockedZoom || !brush) {
      return;
    }
    setHoverTip(null);
    draggingRef.current = false;
    const brushRect = brush.getBoundingClientRect();
    const width = Math.max(1, brushRect.width);
    zoomDragRef.current = {
      span: Math.max(1e-6, lockedZoom.endFraction - lockedZoom.startFraction),
      grabOffset: (clientX - brushRect.left) / width - lockedZoom.startFraction,
    };
    setZoomDragging(true);
    target.setPointerCapture?.(pointerId);
  }

  function panZoomFromClientX(clientX: number) {
    const brush = brushRef.current;
    const drag = zoomDragRef.current;
    if (!brush || !drag || !onZoomPan) {
      return;
    }
    const rect = brush.getBoundingClientRect();
    const width = Math.max(1, rect.width);
    const pointerRatio = (clientX - rect.left) / width;
    const start = Math.min(1 - drag.span, Math.max(0, pointerRatio - drag.grabOffset));
    onZoomPan({ startFraction: start, endFraction: start + drag.span });
  }

  function endZoomDrag(clientX: number | null, pointerId: number, target: HTMLElement) {
    if (!zoomDragRef.current) {
      return;
    }
    if (clientX != null) {
      panZoomFromClientX(clientX);
    }
    if (target.hasPointerCapture?.(pointerId)) {
      target.releasePointerCapture?.(pointerId);
    }
    zoomDragRef.current = null;
    setZoomDragging(false);
  }

  function showLabelTip(label: string, clientX: number, clientY: number) {
    if (draggingRef.current) {
      setHoverTip(null);
      return;
    }
    setHoverTip({ label, left: clientX + 8, top: clientY + 8 });
  }

  return (
    <div className="signal-analysis-window" data-testid="signal-analysis-window">
      <div className="signal-analysis-window-meta">
        <span>{`Showing ${startSeconds.toFixed(1)}–${endSeconds.toFixed(1)} s of ${durationSeconds.toFixed(1)} s`}</span>
        <span className="signal-analysis-window-actions">
          {live ? (
            <button
              type="button"
              className={`signal-follow-live ${followLive ? "is-on" : ""}`}
              data-testid="signal-follow-live"
              aria-pressed={followLive}
              onClick={() => onFollowLiveChange?.(!followLive)}
            >
              Follow live
            </button>
          ) : null}
          {live ? (
            <button
              type="button"
              className={`signal-follow-live ${reasoningAuto ? "is-on" : ""}`}
              data-testid="signal-reasoning-auto"
              aria-pressed={reasoningAuto}
              disabled={reasoningPaused === "token_cap"}
              onClick={() => onReasoningAutoChange?.(!reasoningAuto)}
            >
              {reasoningPaused === "token_cap" ? "Reasoning paused" : reasoningAuto ? "Auto reasoning" : "Reasoning off"}
            </button>
          ) : null}
          {live && typeof tokensUsed === "number" ? (
            <span data-testid="signal-live-tokens">{`${tokensUsed} tokens`}</span>
          ) : null}
          <span>{`${ANALYSIS_WINDOW_SECONDS.toFixed(0)} s window`}</span>
        </span>
      </div>
      <div
        ref={trackRef}
        className={`signal-analysis-window-track ${canSlide ? "" : "is-fixed"}`.trim()}
        data-testid="signal-analysis-window-track"
        onPointerDown={(event) => {
          setHoverTip(null);
          if (!canSlide) {
            return;
          }
          draggingRef.current = true;
          const sample = sampleFromClientX(event.clientX, event.currentTarget);
          if (sample < displayStart || sample > displayEnd) {
            const half = Math.floor(windowLength / 2);
            dragOffsetRef.current = half;
            previewStart(sample - half);
          } else {
            dragOffsetRef.current = sample - displayStart;
          }
          event.currentTarget.setPointerCapture?.(event.pointerId);
        }}
        onPointerMove={(event) => {
          if (!canSlide || !draggingRef.current) {
            return;
          }
          const sample = sampleFromClientX(event.clientX, event.currentTarget);
          previewStart(sample - dragOffsetRef.current);
        }}
        onPointerUp={(event) => {
          if (event.currentTarget.hasPointerCapture?.(event.pointerId)) {
            event.currentTarget.releasePointerCapture?.(event.pointerId);
          }
          if (!canSlide || !draggingRef.current) {
            return;
          }
          const sample = sampleFromClientX(event.clientX, event.currentTarget);
          commitStart(sample - dragOffsetRef.current);
        }}
        onPointerCancel={() => {
          draggingRef.current = false;
          setDraftWindow(null);
          setHoverTip(null);
        }}
      >
        <svg className="signal-analysis-window-wave" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
          <path d={path} fill="none" vectorEffect="non-scaling-stroke" />
        </svg>
        <div className="signal-analysis-window-labels" data-testid="signal-analysis-window-labels">
          {regions.map((region) => {
            const start = Math.max(0, region.start_sample);
            const end = Math.min(nSamples, region.end_sample);
            if (end <= start || nSamples <= 0) {
              return null;
            }
            return (
              <div
                key={`region-${region.id}`}
                className="signal-analysis-window-region"
                data-testid={`signal-analysis-window-region-${region.id}`}
                aria-label={region.label}
                onMouseEnter={(event) => showLabelTip(region.label, event.clientX, event.clientY)}
                onMouseMove={(event) => showLabelTip(region.label, event.clientX, event.clientY)}
                onMouseLeave={() => setHoverTip(null)}
                style={{
                  left: `${(start / nSamples) * 100}%`,
                  width: `${((end - start) / nSamples) * 100}%`,
                  background: region.color ?? "#c0392b",
                }}
              />
            );
          })}
          {events.map((marker) => {
            if (marker.sample < 0 || marker.sample > nSamples || nSamples <= 0) {
              return null;
            }
            return (
              <div
                key={`event-${marker.id}`}
                className="signal-analysis-window-event"
                data-testid={`signal-analysis-window-event-${marker.id}`}
                aria-label={marker.label}
                onMouseEnter={(event) => showLabelTip(marker.label, event.clientX, event.clientY)}
                onMouseMove={(event) => showLabelTip(marker.label, event.clientX, event.clientY)}
                onMouseLeave={() => setHoverTip(null)}
                style={{
                  left: `${(marker.sample / nSamples) * 100}%`,
                  background: marker.color ?? "#2980b9",
                }}
              />
            );
          })}
        </div>
        <div className="signal-analysis-window-slots" data-testid="signal-analysis-window-slots" aria-hidden="true">
          {slotBoundaries.map((sample) => (
            <div
              key={sample}
              className="signal-analysis-window-slot"
              data-testid={`signal-analysis-window-slot-${sample}`}
              style={{ left: `${(sample / nSamples) * 100}%` }}
            />
          ))}
        </div>
        <div className="signal-analysis-window-cache" data-testid="signal-analysis-window-cache" aria-hidden="true">
          {cachedRanges.map((range) => {
            const start = Math.max(0, range.start_sample);
            const end = Math.min(nSamples, range.end_sample);
            if (end <= start || nSamples <= 0) {
              return null;
            }
            return (
              <div
                key={`${start}-${end}`}
                className="signal-analysis-window-cache-seg"
                data-testid={`signal-analysis-window-cache-seg-${start}-${end}`}
                style={{
                  left: `${(start / nSamples) * 100}%`,
                  width: `${((end - start) / nSamples) * 100}%`,
                }}
              />
            );
          })}
        </div>
        <div
          ref={brushRef}
          className="signal-analysis-window-brush"
          data-testid="signal-analysis-window-brush"
          style={{ left: `${leftPct}%`, width: `${widthPct}%` }}
        >
          {lockedZoom && (
            <div
              className={`signal-analysis-window-zoom${zoomDraggable ? " is-draggable" : ""}${zoomDragging ? " is-dragging" : ""}`}
              data-testid="signal-analysis-window-zoom"
              style={{
                left: `${lockedZoom.startFraction * 100}%`,
                width: `${Math.max(0, lockedZoom.endFraction - lockedZoom.startFraction) * 100}%`,
              }}
              onPointerDown={(event) => {
                const clientX = eventClientX(event);
                if (clientX == null) {
                  return;
                }
                event.stopPropagation();
                event.preventDefault();
                beginZoomDrag(clientX, event.pointerId, event.currentTarget);
              }}
              onPointerMove={(event) => {
                if (!zoomDragRef.current) {
                  return;
                }
                const clientX = eventClientX(event);
                if (clientX == null) {
                  return;
                }
                event.stopPropagation();
                panZoomFromClientX(clientX);
              }}
              onPointerUp={(event) => {
                if (!zoomDragRef.current) {
                  return;
                }
                event.stopPropagation();
                endZoomDrag(eventClientX(event), event.pointerId, event.currentTarget);
              }}
              onPointerCancel={(event) => {
                event.stopPropagation();
                zoomDragRef.current = null;
                setZoomDragging(false);
              }}
              onMouseDown={(event) => {
                if (event.button !== 0) {
                  return;
                }
                event.stopPropagation();
                event.preventDefault();
                beginZoomDrag(event.clientX, 1, event.currentTarget);
              }}
              onMouseMove={(event) => {
                if (!zoomDragRef.current) {
                  return;
                }
                event.stopPropagation();
                panZoomFromClientX(event.clientX);
              }}
              onMouseUp={(event) => {
                if (!zoomDragRef.current) {
                  return;
                }
                event.stopPropagation();
                endZoomDrag(event.clientX, 1, event.currentTarget);
              }}
            />
          )}
        </div>
      </div>
      {hoverTip && (
        <div
          className="signal-analysis-window-tooltip"
          data-testid="signal-analysis-window-tooltip"
          role="tooltip"
          style={{ left: `${hoverTip.left}px`, top: `${hoverTip.top}px` }}
        >
          {hoverTip.label}
        </div>
      )}
    </div>
  );
}
