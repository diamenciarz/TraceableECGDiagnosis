import { createPortal } from "react-dom";
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  useSyncExternalStore,
  type ReactNode,
} from "react";

import { formatAxisNumber } from "../../utils/plotGeometry";
import type { DelineationMarkerKind } from "../../utils/delineationMarkers";
import { formatHeartRateBpm, formatRrLengthComparison } from "../../utils/signalTrace";

const HOVER_TOOLTIP_DELAY_MS = 0;
const PLOT_CONTROLS_TOOLTIP_DELAY_MS = 250;
const TOOLTIP_OFFSET_PX = 8;
const TOOLTIP_SCREEN_PADDING_PX = 8;

export type TooltipPlacement = "above" | "below" | "cursor";

export type TooltipAnchor = {
  x: number;
  y: number;
  placement: TooltipPlacement;
};

export type NearbyDelineationMarker = {
  feature: string;
  label: string;
  kind: DelineationMarkerKind;
  sample: number;
  shownSample: number;
  seconds: number;
  millivolts: number;
  color: string;
  distanceSamples: number;
};

export type NearbyEventMarker = {
  id: string;
  label: string;
  sample: number;
  seconds: number;
  millivolts: number;
  color: string;
};

export type NearbySteBar = {
  sample: number;
  shownSample: number;
  seconds: number;
  value: number;
  positive: boolean;
};

export type NearbyRrBracket = {
  sample: number;
  bpm: number;
  delta: number;
  color: string;
};

export type HoverTooltipContent = {
  lead: string;
  seconds: number;
  millivolts: number;
  sampleIndex: number;
  beatOrdinal: number | null;
  nearbyMarkers: NearbyDelineationMarker[];
  nearbyEvents: NearbyEventMarker[];
  nearbySteBars: NearbySteBar[];
  nearbyRrBrackets: NearbyRrBracket[];
};

export type HoverDot = {
  /** Lead name, shared by the time plot, its compare pane, and beat widgets. */
  lead: string;
  /** Index in that lead's source waveform. Stitched plots map this through their beat segments. */
  sourceSample: number;
  color: string;
};

type HoverTooltipRequest = {
  ownerId: string;
  anchor: TooltipAnchor;
  content: HoverTooltipContent;
  dot: HoverDot;
  revision: number;
};

type ControlsTooltipRequest = {
  ownerId: string;
  anchor: TooltipAnchor;
  mentionAxisLock: boolean;
  revision: number;
};

type TooltipSnapshot = {
  hover: HoverTooltipRequest | null;
  controls: ControlsTooltipRequest | null;
};

type TooltipFeatureRow =
  | { kind: "marker"; sample: number; marker: NearbyDelineationMarker }
  | { kind: "ste"; sample: number; bar: NearbySteBar }
  | { kind: "rr"; sample: number; bracket: NearbyRrBracket };

const IDLE_SNAPSHOT: TooltipSnapshot = { hover: null, controls: null };

let revisionCounter = 0;
let hover: HoverTooltipRequest | null = null;
let controls: ControlsTooltipRequest | null = null;
let pendingHover: HoverTooltipRequest | null = null;
let pendingControls: ControlsTooltipRequest | null = null;
let hoverTimer: number | null = null;
let controlsTimer: number | null = null;
let leaderSnapshot: TooltipSnapshot = IDLE_SNAPSHOT;
let leaderId = 0;
let nextHostId = 0;
const hostRegistry: number[] = [];
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function publish(): void {
  leaderSnapshot = { hover, controls };
  for (const listener of listeners) listener();
}

function registerHost(id: number): void {
  if (!hostRegistry.includes(id)) hostRegistry.push(id);
  if (leaderId !== 0) return;
  leaderId = id;
  publish();
}

function unregisterHost(id: number): void {
  const index = hostRegistry.indexOf(id);
  if (index >= 0) hostRegistry.splice(index, 1);
  if (leaderId !== id) return;
  leaderId = hostRegistry[0] ?? 0;
  if (leaderId !== 0) {
    publish();
    return;
  }
  hover = null;
  controls = null;
  pendingHover = null;
  pendingControls = null;
  clearHoverTimer();
  clearControlsTimer();
  leaderSnapshot = { hover: null, controls: null };
}

export function formatSteBarValue(value: number): string {
  const magnitude = formatAxisNumber(Math.abs(value));
  if (value > 0) return `+${magnitude}`;
  if (value < 0) return `-${magnitude}`;
  return magnitude;
}

function sortedTooltipFeatures(
  markers: NearbyDelineationMarker[],
  steBars: NearbySteBar[],
  rrBrackets: NearbyRrBracket[],
): TooltipFeatureRow[] {
  const rows: TooltipFeatureRow[] = [
    ...markers.map((marker) => ({ kind: "marker" as const, sample: marker.sample, marker })),
    ...steBars.map((bar) => ({ kind: "ste" as const, sample: bar.sample, bar })),
    ...rrBrackets.map((bracket) => ({ kind: "rr" as const, sample: bracket.sample, bracket })),
  ];
  rows.sort((left, right) => left.sample - right.sample || left.kind.localeCompare(right.kind));
  return rows;
}

export function preferredTooltipOrigin(
  anchor: TooltipAnchor,
  height: number,
): { left: number; top: number } {
  const left = anchor.x + TOOLTIP_OFFSET_PX;
  if (anchor.placement === "below") return { left, top: anchor.y + TOOLTIP_OFFSET_PX };
  if (anchor.placement === "above") return { left, top: anchor.y - TOOLTIP_OFFSET_PX - height };
  return { left, top: anchor.y + TOOLTIP_OFFSET_PX };
}

export function clampTooltipPosition(
  left: number,
  top: number,
  width: number,
  height: number,
  viewportWidth = window.innerWidth,
  viewportHeight = window.innerHeight,
): { left: number; top: number } {
  const usedWidth = Math.min(Math.max(0, width), Math.max(1, viewportWidth - TOOLTIP_SCREEN_PADDING_PX * 2));
  const usedHeight = Math.min(Math.max(0, height), Math.max(1, viewportHeight - TOOLTIP_SCREEN_PADDING_PX * 2));
  const maxLeft = Math.max(TOOLTIP_SCREEN_PADDING_PX, viewportWidth - TOOLTIP_SCREEN_PADDING_PX - usedWidth);
  const maxTop = Math.max(TOOLTIP_SCREEN_PADDING_PX, viewportHeight - TOOLTIP_SCREEN_PADDING_PX - usedHeight);
  return {
    left: Math.min(maxLeft, Math.max(TOOLTIP_SCREEN_PADDING_PX, left)),
    top: Math.min(maxTop, Math.max(TOOLTIP_SCREEN_PADDING_PX, top)),
  };
}

function clearHoverTimer(): void {
  if (hoverTimer == null) return;
  window.clearTimeout(hoverTimer);
  hoverTimer = null;
}

function clearControlsTimer(): void {
  if (controlsTimer == null) return;
  window.clearTimeout(controlsTimer);
  controlsTimer = null;
}

export const plotHoverTooltip = {
  show(request: {
    ownerId: string;
    anchor: TooltipAnchor;
    content: HoverTooltipContent;
    dot: HoverDot;
  }): void {
    const next: HoverTooltipRequest = { ...request, revision: ++revisionCounter };
    if (hover?.ownerId === next.ownerId) {
      pendingHover = null;
      hover = next;
      publish();
      return;
    }
    pendingHover = next;
    if (hover != null) {
      hover = null;
      publish();
    }
    if (hoverTimer != null) return;
    hoverTimer = window.setTimeout(() => {
      hoverTimer = null;
      if (pendingHover == null) return;
      hover = pendingHover;
      pendingHover = null;
      publish();
    }, HOVER_TOOLTIP_DELAY_MS);
  },

  hide(ownerId: string): void {
    if (pendingHover?.ownerId === ownerId) {
      pendingHover = null;
      clearHoverTimer();
    }
    if (hover?.ownerId !== ownerId) return;
    hover = null;
    publish();
  },
};

export const plotControlsTooltip = {
  show(request: { ownerId: string; x: number; y: number; mentionAxisLock: boolean }): void {
    const next: ControlsTooltipRequest = {
      ownerId: request.ownerId,
      anchor: { x: request.x, y: request.y, placement: "cursor" },
      mentionAxisLock: request.mentionAxisLock,
      revision: ++revisionCounter,
    };
    pendingControls = next;
    if (controls != null) {
      controls = null;
      publish();
    }
    clearControlsTimer();
    controlsTimer = window.setTimeout(() => {
      controlsTimer = null;
      if (pendingControls !== next) return;
      pendingControls = null;
      controls = next;
      publish();
    }, PLOT_CONTROLS_TOOLTIP_DELAY_MS);
  },

  /** Hide after the pointer actually leaves the click point. Click jitter stays put. */
  hideIfMoved(clientX: number, clientY: number): void {
    const anchor = controls?.anchor ?? pendingControls?.anchor;
    if (!anchor) return;
    if (Math.hypot(clientX - anchor.x, clientY - anchor.y) < 4) return;
    this.hide();
  },

  hide(ownerId?: string): void {
    const ownsPending = pendingControls != null && (ownerId == null || pendingControls.ownerId === ownerId);
    const ownsVisible = controls != null && (ownerId == null || controls.ownerId === ownerId);
    if (!ownsPending && !ownsVisible) return;
    if (ownsPending) {
      pendingControls = null;
      clearControlsTimer();
    }
    if (!ownsVisible) return;
    controls = null;
    publish();
  },

  isVisible(): boolean {
    return controls != null;
  },
};

export function useHoverDot(lead: string): HoverDot | null {
  return useSyncExternalStore(
    subscribe,
    () => {
      const dot = hover?.dot;
      if (!dot || dot.lead !== lead) return null;
      return dot;
    },
    () => null,
  );
}

function HoverTooltipBody({ content }: { content: HoverTooltipContent }) {
  const rows = sortedTooltipFeatures(content.nearbyMarkers, content.nearbySteBars, content.nearbyRrBrackets);
  const hasRows = content.nearbyEvents.length > 0 || rows.length > 0;
  const beatPrefix = content.beatOrdinal != null ? `beat ${content.beatOrdinal} · ` : "";
  const lead = content.lead;
  return (
    <>
      <div className="signal-hover-tooltip-coords">
        <span>{`${beatPrefix}${formatAxisNumber(content.seconds)}s [${content.sampleIndex}] ${formatAxisNumber(content.millivolts)}mV`}</span>
      </div>
      {hasRows ? (
        <div className="signal-hover-tooltip-markers" data-testid={`signal-hover-tooltip-markers-${lead}`}>
          {content.nearbyEvents.map((event) => (
            <div
              key={`event-${event.id}-${event.sample}`}
              className="signal-hover-tooltip-marker-row"
              data-testid={`signal-hover-tooltip-event-${lead}-${event.id}`}
            >
              <svg className="signal-hover-tooltip-marker-swatch" viewBox="0 0 14 14" aria-hidden="true" style={{ color: event.color }}>
                <line x1="7" y1="1.5" x2="7" y2="12.5" stroke="currentColor" strokeWidth="2.4" />
              </svg>
              <span className="signal-hover-tooltip-marker-label">{event.label}</span>
              <span>{`${formatAxisNumber(event.seconds)}s [${event.sample}]`}</span>
              <span>{`${formatAxisNumber(event.millivolts)}mV`}</span>
            </div>
          ))}
          {rows.map((item) => (
            item.kind === "marker" ? (
              <div
                key={`${item.marker.feature}-${item.marker.sample}`}
                className="signal-hover-tooltip-marker-row"
                data-testid={`signal-hover-tooltip-marker-${lead}-${item.marker.feature}`}
              >
                <svg className="signal-hover-tooltip-marker-swatch" viewBox="0 0 14 14" aria-hidden="true" style={{ color: item.marker.color }}>
                  {item.marker.kind === "onset" ? <path d="M7 1.5 L12.5 11.5 L1.5 11.5 Z" fill="currentColor" /> : null}
                  {item.marker.kind === "offset" ? <path d="M7 12.5 L12.5 2.5 L1.5 2.5 Z" fill="currentColor" /> : null}
                  {item.marker.kind === "peak" ? <circle cx="7" cy="7" r="4.2" fill="currentColor" /> : null}
                </svg>
                <span className="signal-hover-tooltip-marker-label">{item.marker.label}</span>
                <span>{`${formatAxisNumber(item.marker.seconds)}s [${item.marker.shownSample}]`}</span>
                <span>{`${formatAxisNumber(item.marker.millivolts)}mV`}</span>
              </div>
            ) : item.kind === "ste" ? (
              <div
                key={`ste-${item.bar.sample}-${item.bar.value}`}
                className="signal-hover-tooltip-marker-row"
                data-testid={`signal-hover-tooltip-ste-${lead}-${item.bar.sample}`}
              >
                <svg className="signal-hover-tooltip-marker-swatch" viewBox="0 0 14 14" aria-hidden="true" style={{ color: item.bar.positive ? "#2ecc71" : "#e74c3c" }}>
                  <path d="M3.5 2 H10.5 M7 2 V12 M3.5 12 H10.5" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
                </svg>
                <span className="signal-hover-tooltip-marker-label">STE</span>
                <span>{`${formatAxisNumber(item.bar.seconds)}s [${item.bar.shownSample}]`}</span>
                <span>{`${formatSteBarValue(item.bar.value)}mV`}</span>
              </div>
            ) : (
              <div
                key={`rr-${item.bracket.sample}-${item.bracket.bpm}`}
                className="signal-hover-tooltip-marker-row"
                data-testid={`signal-hover-tooltip-rr-${lead}-${item.bracket.sample}`}
              >
                <svg className="signal-hover-tooltip-marker-swatch" viewBox="0 0 14 14" aria-hidden="true" style={{ color: item.bracket.color }}>
                  <path d="M2 4 H12 M2 4 V7 M12 4 V7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="square" />
                </svg>
                <span className="signal-hover-tooltip-marker-label">{`Heart Rate ${formatHeartRateBpm(item.bracket.bpm)}`}</span>
                <span>{formatRrLengthComparison(item.bracket.delta)}</span>
              </div>
            )
          ))}
        </div>
      ) : null}
    </>
  );
}

function ControlsTooltipBody({ mentionAxisLock }: { mentionAxisLock: boolean }) {
  return (
    <>
      <div className="signal-plot-controls-title">Plot controls</div>
      <ul className="signal-plot-controls-list">
        <li>Drag horizontally — zoom time</li>
        <li>Drag vertically — zoom voltage</li>
        <li>Drag diagonally — zoom both</li>
        <li>Right-drag — zoom out</li>
        <li>Shift-drag — pan</li>
        <li>Double-click — reset view</li>
        {mentionAxisLock ? <li>X / Y buttons — lock axis</li> : null}
      </ul>
    </>
  );
}

function viewportLimits(): { width: number; height: number; maxWidth: number; maxHeight: number } {
  const width = window.innerWidth;
  const height = window.innerHeight;
  return {
    width,
    height,
    maxWidth: Math.max(1, width - TOOLTIP_SCREEN_PADDING_PX * 2),
    maxHeight: Math.max(1, height - TOOLTIP_SCREEN_PADDING_PX * 2),
  };
}

function ScreenTooltip({
  anchor,
  revision,
  className,
  testId,
  live,
  children,
}: {
  anchor: TooltipAnchor;
  revision: number;
  className: string;
  testId: string;
  live: boolean;
  children: ReactNode;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [size, setSize] = useState({ width: 0, height: 0, scroll: false });
  const [viewport, setViewport] = useState(viewportLimits);
  const preferred = preferredTooltipOrigin(anchor, size.height);
  const placed = clampTooltipPosition(
    preferred.left,
    preferred.top,
    size.width,
    size.height,
    viewport.width,
    viewport.height,
  );

  useEffect(() => {
    const onResize = () => setViewport(viewportLimits());
    window.addEventListener("resize", onResize);
    return () => window.removeEventListener("resize", onResize);
  }, []);

  useLayoutEffect(() => {
    const node = ref.current;
    if (!node) return;
    const rect = node.getBoundingClientRect();
    const width = rect.width || node.scrollWidth;
    const height = rect.height || node.scrollHeight;
    const limits = viewportLimits();
    const scroll = node.scrollWidth > limits.maxWidth + 1 || node.scrollHeight > limits.maxHeight + 1;
    setSize((current) => {
      if (
        Math.abs(current.width - width) < 0.5
        && Math.abs(current.height - height) < 0.5
        && current.scroll === scroll
      ) {
        return current;
      }
      return { width, height, scroll };
    });
    setViewport((current) => (
      current.width === limits.width
      && current.height === limits.height
      && current.maxWidth === limits.maxWidth
      && current.maxHeight === limits.maxHeight
        ? current
        : limits
    ));
  }, [anchor.placement, anchor.x, anchor.y, revision]);

  return (
    <div
      ref={ref}
      className={className}
      style={{
        position: "fixed",
        left: `${placed.left}px`,
        top: `${placed.top}px`,
        width: "max-content",
        maxWidth: `${viewport.maxWidth}px`,
        maxHeight: `${viewport.maxHeight}px`,
        overflow: size.scroll ? "auto" : "visible",
      }}
      role="status"
      aria-live={live ? "polite" : undefined}
      data-testid={testId}
    >
      {children}
    </div>
  );
}

export function PlotTooltipHost() {
  const idRef = useRef(0);
  if (idRef.current === 0) {
    nextHostId += 1;
    idRef.current = nextHostId;
  }
  const hostId = idRef.current;
  const snap = useSyncExternalStore(
    subscribe,
    () => (leaderId === hostId ? leaderSnapshot : IDLE_SNAPSHOT),
    () => IDLE_SNAPSHOT,
  );

  useEffect(() => {
    registerHost(hostId);
    return () => unregisterHost(hostId);
  }, [hostId]);

  const isLeader = snap !== IDLE_SNAPSHOT;
  useEffect(() => {
    if (!isLeader) return undefined;
    const onMove = (event: MouseEvent | PointerEvent) => {
      plotControlsTooltip.hideIfMoved(event.clientX, event.clientY);
    };
    window.addEventListener("pointermove", onMove);
    window.addEventListener("mousemove", onMove);
    return () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("mousemove", onMove);
    };
  }, [isLeader]);

  if (!isLeader) return null;
  return createPortal(
    <>
      {snap.hover ? (
        <ScreenTooltip
          anchor={snap.hover.anchor}
          revision={snap.hover.revision}
          className="signal-hover-tooltip"
          testId={`signal-hover-tooltip-${snap.hover.content.lead}`}
          live
        >
          <HoverTooltipBody content={snap.hover.content} />
        </ScreenTooltip>
      ) : null}
      {snap.controls ? (
        <ScreenTooltip
          anchor={snap.controls.anchor}
          revision={snap.controls.revision}
          className="signal-hover-tooltip signal-plot-controls-tooltip"
          testId="signal-plot-controls-tooltip"
          live={false}
        >
          <ControlsTooltipBody mentionAxisLock={snap.controls.mentionAxisLock} />
        </ScreenTooltip>
      ) : null}
    </>,
    document.body,
  );
}
