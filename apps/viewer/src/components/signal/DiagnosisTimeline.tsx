import { scaleLinear } from "d3";
import { useEffect, useLayoutEffect, useMemo, useRef, useState } from "react";

import type { DiagnosisTimelinePayload } from "../../types";
import {
  DIAGNOSIS_TIMELINE_LABEL_WIDTH,
  DIAGNOSIS_TIMELINE_ROW_HEIGHT,
  DIAGNOSIS_UNKNOWN,
  SIGNAL_PLOT_SCROLL_PAD_RIGHT,
  diagnosisCellFill,
} from "../../utils/diagnosisTimeline";

type Domain = [number, number];

type DiagnosisTimelineProps = {
  payload: DiagnosisTimelinePayload | null;
  samplingRate: number;
  height: number;
  fill?: boolean;
  xLocked: boolean;
  onToggleXLock: () => void;
  xDomain: Domain;
  onXDomainChange: (domain: Domain) => void;
  onXReset: () => void;
  /** When X-locked, match the ECG plot data-area width (svg host minus y-axis). */
  alignInnerWidth?: number;
};

const AXIS_HEIGHT = 18;
const HEADER_HEIGHT = 24;
const MIN_DRAG_PX = 8;

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function clampDomain(domain: Domain, full: Domain): Domain {
  const span = Math.max(1e-6, domain[1] - domain[0]);
  const fullSpan = Math.max(1e-6, full[1] - full[0]);
  const nextSpan = Math.min(span, fullSpan);
  let start = domain[0];
  let end = start + nextSpan;
  if (start < full[0]) {
    start = full[0];
    end = start + nextSpan;
  }
  if (end > full[1]) {
    end = full[1];
    start = end - nextSpan;
  }
  return [start, Math.max(start + 1e-6, end)];
}

function formatSeconds(sample: number, samplingRate: number): string {
  const fs = Math.max(1, samplingRate);
  return `${(sample / fs).toFixed(1)}s`;
}

function formatValue(value: boolean | number | null | undefined): string {
  if (value == null) {
    return "unknown";
  }
  if (typeof value === "boolean") {
    return value ? "present" : "absent";
  }
  return Number(value).toFixed(2);
}

export function DiagnosisTimeline({
  payload,
  samplingRate,
  height,
  fill = false,
  xLocked,
  onToggleXLock,
  xDomain,
  onXDomainChange,
  onXReset,
  alignInnerWidth,
}: DiagnosisTimelineProps) {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const plotRef = useRef<HTMLDivElement | null>(null);
  const scrollRef = useRef<HTMLDivElement | null>(null);
  const [plotWidth, setPlotWidth] = useState(640);
  const [hover, setHover] = useState<{
    diagnosis: string;
    start: number;
    end: number;
    value: boolean | number | null;
    x: number;
    y: number;
  } | null>(null);
  const dragRef = useRef<{
    button: number;
    shift: boolean;
    startX: number;
    currentX: number;
    startDomain: Domain;
    mode: "pan" | "zoom" | null;
  } | null>(null);
  const [dragPreview, setDragPreview] = useState<{ x1: number; x2: number } | null>(null);

  const nSamples = Math.max(0, payload?.n_samples ?? 0);
  const fullDomain: Domain = [0, Math.max(1, nSamples - 1)];
  const diagnoses = useMemo(() => {
    const raw = payload?.diagnoses ?? [];
    const seen = new Set<string>();
    return raw.filter((item) => {
      const name = item.name;
      if (seen.has(name)) {
        return false;
      }
      seen.add(name);
      return true;
    });
  }, [payload?.diagnoses]);
  const heartbeats = payload?.heartbeats ?? [];
  const values = payload?.values ?? {};

  const innerPlotWidth = alignInnerWidth && alignInnerWidth >= 1 ? alignInnerWidth : plotWidth;
  const plotLeft = 0;
  const plotRight = Math.max(8, innerPlotWidth);
  const innerHeight = Math.max(0, height - HEADER_HEIGHT);
  const plotBodyHeight = Math.max(1, innerHeight - AXIS_HEIGHT);
  const contentHeight = Math.max(plotBodyHeight, diagnoses.length * DIAGNOSIS_TIMELINE_ROW_HEIGHT);
  const xScale = useMemo(
    () => scaleLinear().domain(xDomain).range([plotLeft, plotRight]),
    [plotLeft, plotRight, xDomain],
  );

  useLayoutEffect(() => {
    const plot = plotRef.current;
    const host = hostRef.current;
    const node = plot ?? host;
    if (!node) {
      return;
    }
    const read = () => {
      const target = plotRef.current ?? node;
      const width = target.getBoundingClientRect().width;
      if (Number.isFinite(width) && width >= 1) {
        setPlotWidth((current) => {
          const next = Math.max(1, Math.round(width));
          return current === next ? current : next;
        });
      }
    };
    const observer = new ResizeObserver(read);
    observer.observe(node);
    if (host && host !== node) {
      observer.observe(host);
    }
    const signalsPanel = node.closest(".main-panel-signals");
    if (signalsPanel) {
      observer.observe(signalsPanel);
    }
    read();
    return () => observer.disconnect();
  }, [fill, height]);

  useEffect(() => {
    function onMove(event: PointerEvent) {
      const drag = dragRef.current;
      if (!drag) {
        return;
      }
      drag.currentX = event.clientX;
      const dx = Math.abs(event.clientX - drag.startX);
      if (!drag.mode && dx >= MIN_DRAG_PX) {
        drag.mode = drag.button === 2 || drag.shift ? "pan" : "zoom";
      }
      if (drag.mode === "zoom") {
        const plot = plotRef.current;
        if (!plot) {
          return;
        }
        const rect = plot.getBoundingClientRect();
        setDragPreview({
          x1: clamp(drag.startX - rect.left, plotLeft, plotRight),
          x2: clamp(event.clientX - rect.left, plotLeft, plotRight),
        });
      } else if (drag.mode === "pan") {
        const span = drag.startDomain[1] - drag.startDomain[0];
        const delta = -((event.clientX - drag.startX) / Math.max(1, plotRight - plotLeft)) * span;
        onXDomainChange(clampDomain([drag.startDomain[0] + delta, drag.startDomain[1] + delta], fullDomain));
      }
    }

    function onUp() {
      const drag = dragRef.current;
      dragRef.current = null;
      setDragPreview(null);
      if (!drag || drag.mode !== "zoom") {
        return;
      }
      const plot = plotRef.current;
      if (!plot) {
        return;
      }
      const rect = plot.getBoundingClientRect();
      const x1 = clamp(drag.startX - rect.left, plotLeft, plotRight);
      const x2 = clamp(drag.currentX - rect.left, plotLeft, plotRight);
      if (Math.abs(x2 - x1) < MIN_DRAG_PX) {
        return;
      }
      const next: Domain = [
        xScale.invert(Math.min(x1, x2)),
        xScale.invert(Math.max(x1, x2)),
      ];
      onXDomainChange(clampDomain(next, fullDomain));
    }

    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
    };
  }, [fullDomain, onXDomainChange, plotLeft, plotRight, xScale]);

  const visibleBeats = useMemo(
    () => heartbeats
      .map((beat, index) => ({ beat, index }))
      .filter(({ beat }) => beat.end_sample > xDomain[0] && beat.start_sample < xDomain[1]),
    [heartbeats, xDomain],
  );

  const xTicks = useMemo(() => {
    const start = xDomain[0];
    const end = xDomain[1];
    return [start, (start + end) / 2, end];
  }, [xDomain]);

  function beatAt(clientX: number, clientY: number) {
    const plot = plotRef.current;
    if (!plot) {
      return null;
    }
    const rect = plot.getBoundingClientRect();
    const x = clientX - rect.left;
    const y = clientY - rect.top;
    const sample = xScale.invert(x);
    const row = Math.floor(y / DIAGNOSIS_TIMELINE_ROW_HEIGHT);
    const diagnosis = diagnoses[row];
    if (!diagnosis || x < plotLeft || x > plotRight) {
      return null;
    }
    const hit = visibleBeats.find(({ beat }) => sample >= beat.start_sample && sample < beat.end_sample);
    if (!hit) {
      return {
        diagnosis: diagnosis.name,
        start: sample,
        end: sample,
        value: null as boolean | number | null,
        x: clientX,
        y: clientY,
      };
    }
    return {
      diagnosis: diagnosis.name,
      start: hit.beat.start_sample,
      end: hit.beat.end_sample,
      value: values[diagnosis.name]?.[hit.index] ?? null,
      x: clientX,
      y: clientY,
    };
  }

  const boundarySamples = useMemo(() => {
    const marks = new Set<number>();
    for (const { beat } of visibleBeats) {
      marks.add(beat.start_sample);
      marks.add(beat.end_sample);
    }
    return Array.from(marks).sort((left, right) => left - right);
  }, [visibleBeats]);

  return (
    <div
      className={`signal-diagnosis-timeline ${fill ? "is-fill" : ""}`}
      data-testid="signal-diagnosis-timeline"
      style={fill ? undefined : { height }}
      ref={hostRef}
    >
      <div className="signal-diagnosis-timeline-header">
        <span className="signal-diagnosis-timeline-title">Diagnosis timeline</span>
        <button
          type="button"
          className={`signal-lead-lock-button ${xLocked ? "is-active" : ""}`}
          onClick={onToggleXLock}
          aria-pressed={xLocked}
          aria-label="Toggle X lock for diagnosis timeline"
          data-testid="signal-diagnosis-timeline-x-lock"
        >
          X
        </button>
      </div>
      <div
        className="signal-diagnosis-timeline-body"
        style={fill ? { flex: 1, minHeight: 0 } : { height: innerHeight }}
      >
        <div
          className="signal-diagnosis-timeline-plot-align"
          data-testid="signal-diagnosis-timeline-align"
          data-x-locked={xLocked ? "true" : "false"}
          data-x-domain={`${xDomain[0]}:${xDomain[1]}`}
          style={{ paddingRight: SIGNAL_PLOT_SCROLL_PAD_RIGHT }}
        >
        <div
          className="signal-diagnosis-timeline-scroll"
          ref={scrollRef}
          style={{
            ...(fill ? { flex: 1, minHeight: 0 } : { height: plotBodyHeight }),
            gridTemplateColumns: `${DIAGNOSIS_TIMELINE_LABEL_WIDTH}px minmax(0, 1fr)`,
          }}
        >
        <div
          className="signal-diagnosis-timeline-labels"
          aria-hidden="true"
          style={{ width: DIAGNOSIS_TIMELINE_LABEL_WIDTH, height: contentHeight, minHeight: contentHeight }}
        >
          {diagnoses.map((diagnosis, row) => (
            <div
              key={`label-${row}-${diagnosis.name}`}
              className="signal-diagnosis-timeline-label"
              style={{ height: DIAGNOSIS_TIMELINE_ROW_HEIGHT }}
              title={diagnosis.name}
            >
              {diagnosis.name}
            </div>
          ))}
        </div>
        <div
          className="signal-diagnosis-timeline-plot"
          ref={plotRef}
          data-testid="signal-diagnosis-timeline-plot"
          style={{ height: contentHeight, minHeight: contentHeight }}
          onPointerDown={(event) => {
            if (event.button !== 0 && event.button !== 2) {
              return;
            }
            event.preventDefault();
            dragRef.current = {
              button: event.button,
              shift: event.shiftKey,
              startX: event.clientX,
              currentX: event.clientX,
              startDomain: xDomain,
              mode: null,
            };
          }}
          onDoubleClick={(event) => {
            event.preventDefault();
            onXReset();
          }}
          onContextMenu={(event) => event.preventDefault()}
          onPointerMove={(event) => setHover(beatAt(event.clientX, event.clientY))}
          onPointerLeave={() => setHover(null)}
        >
          <svg
            width="100%"
            height={contentHeight}
            viewBox={`0 0 ${innerPlotWidth} ${contentHeight}`}
            preserveAspectRatio="none"
            className="signal-diagnosis-timeline-svg"
            style={{ width: "100%", height: contentHeight }}
            role="img"
            aria-label="Diagnosis occurrence timeline"
          >
            <rect
              x={plotLeft}
              y={0}
              width={Math.max(1, plotRight - plotLeft)}
              height={contentHeight}
              className="signal-diagnosis-timeline-plot-bg"
            />
            {diagnoses.map((diagnosis, row) => {
              const y = row * DIAGNOSIS_TIMELINE_ROW_HEIGHT;
              return visibleBeats.map(({ beat, index }) => {
                const value = values[diagnosis.name]?.[index];
                if (value !== true && (diagnosis.kind === "boolean" || typeof value === "boolean" || value == null)) {
                  return null;
                }
                const fill = diagnosisCellFill(value, diagnosis.kind);
                if (!fill || fill === DIAGNOSIS_UNKNOWN) {
                  return null;
                }
                const x = xScale(beat.start_sample);
                const width = Math.max(1, xScale(beat.end_sample) - x);
                return (
                  <rect
                    key={`${row}-${diagnosis.name}-${index}`}
                    x={x}
                    y={y + 1}
                    width={width}
                    height={DIAGNOSIS_TIMELINE_ROW_HEIGHT - 2}
                    fill={fill}
                    className="signal-diagnosis-timeline-cell"
                    data-testid={`signal-diagnosis-timeline-cell-${diagnosis.name}-${index}`}
                    data-present={value === true ? "true" : undefined}
                  />
                );
              });
            })}
            {boundarySamples.map((sample) => {
              const x = xScale(sample);
              return (
                <line
                  key={`boundary-${sample}`}
                  x1={x}
                  x2={x}
                  y1={0}
                  y2={contentHeight}
                  className="signal-diagnosis-timeline-boundary"
                  data-testid={`signal-diagnosis-timeline-boundary-${sample}`}
                />
              );
            })}
            {diagnoses.map((diagnosis, row) => (
              <line
                key={`row-${row}-${diagnosis.name}`}
                x1={plotLeft}
                x2={plotRight}
                y1={(row + 1) * DIAGNOSIS_TIMELINE_ROW_HEIGHT}
                y2={(row + 1) * DIAGNOSIS_TIMELINE_ROW_HEIGHT}
                className="signal-diagnosis-timeline-row-line"
              />
            ))}
            {dragPreview && (
              <rect
                x={Math.min(dragPreview.x1, dragPreview.x2)}
                y={0}
                width={Math.max(1, Math.abs(dragPreview.x2 - dragPreview.x1))}
                height={contentHeight}
                className="signal-diagnosis-timeline-zoom"
              />
            )}
          </svg>
        </div>
        </div>
        <div
          className="signal-diagnosis-timeline-axis"
          style={{ marginLeft: DIAGNOSIS_TIMELINE_LABEL_WIDTH }}
        >
          {xTicks.map((sample, index) => (
            <span
              key={`tick-${index}`}
              className="signal-diagnosis-timeline-tick"
              style={{
                left: xScale(sample),
                transform: index === 0 ? "translateX(0)" : index === 2 ? "translateX(-100%)" : "translateX(-50%)",
              }}
            >
              {formatSeconds(sample, samplingRate)}
            </span>
          ))}
        </div>
        </div>
      </div>
      {hover && (
        <div
          className="signal-diagnosis-timeline-tooltip"
          data-testid="signal-diagnosis-timeline-tooltip"
          style={{ left: hover.x + 12, top: hover.y + 12 }}
        >
          <div>{hover.diagnosis}</div>
          <div>{formatSeconds(hover.start, samplingRate)}–{formatSeconds(hover.end, samplingRate)}</div>
          <div>{formatValue(hover.value)}</div>
        </div>
      )}
    </div>
  );
}
