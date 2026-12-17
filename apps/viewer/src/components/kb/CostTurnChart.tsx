import { useLayoutEffect, useRef, useState } from "react";

import type { TurnCostTotal } from "../../utils/turnContext";
import { turnCostTooltipLines } from "../../utils/turnContext";
import { placePanelTooltip } from "./RunCostPanel";

const WIDTH = 320;
const HEIGHT = 168;
const MARGIN = { top: 10, right: 10, bottom: 30, left: 46 };
const PLOT_W = WIDTH - MARGIN.left - MARGIN.right;
const PLOT_H = HEIGHT - MARGIN.top - MARGIN.bottom;
const GRID_COLOR = "rgba(255, 255, 255, 0.1)";
const AXIS_COLOR = "rgba(255, 255, 255, 0.45)";
const LINE_COLOR = "#5ec8ff";

function formatAxisUsd(value: number): string {
  if (value >= 1) {
    return `$${value.toFixed(2)}`;
  }
  if (value >= 0.01) {
    return `$${value.toFixed(2)}`;
  }
  return `$${value.toFixed(4)}`;
}

function turnAxisLabel(row: TurnCostTotal): string {
  return row.checkpoint_index > 0 ? `${row.checkpoint_index}·${row.turn}` : String(row.turn);
}

function yTicks(maxUsd: number): number[] {
  if (maxUsd <= 0) {
    return [0];
  }
  const step = maxUsd <= 0.05 ? 0.01 : maxUsd <= 0.5 ? 0.05 : 0.1;
  const top = Math.ceil(maxUsd / step) * step;
  const ticks: number[] = [];
  for (let value = 0; value <= top + step * 0.01; value += step) {
    ticks.push(Number(value.toFixed(8)));
  }
  return ticks.length ? ticks : [0, top];
}

export function CostTurnChart({
  rows,
  costKnown,
}: {
  rows: TurnCostTotal[];
  costKnown: boolean;
}) {
  const tipRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<{
    index: number;
    cursorX: number;
    cursorY: number;
    x: number;
    y: number;
    panel: { left: number; top: number; right: number; bottom: number };
  } | null>(null);

  useLayoutEffect(() => {
    if (!hover || !tipRef.current) {
      return;
    }
    const tip = tipRef.current.getBoundingClientRect();
    if (tip.width <= 0 || tip.height <= 0) {
      return;
    }
    const next = placePanelTooltip(hover.cursorX, hover.cursorY, tip.width, tip.height, hover.panel);
    if (Math.abs(next.x - hover.x) > 0.5 || Math.abs(next.y - hover.y) > 0.5) {
      setHover({ ...hover, ...next });
    }
  }, [hover]);

  if (!costKnown || rows.length === 0) {
    return null;
  }
  const values = rows.map((row) => Math.max(0, Number(row.usd || 0)));
  const maxUsd = Math.max(0.0001, ...values);
  const ticks = yTicks(maxUsd);
  const yMax = ticks[ticks.length - 1] || maxUsd;
  const xAt = (index: number) => (
    rows.length <= 1 ? PLOT_W / 2 : (index / (rows.length - 1)) * PLOT_W
  );
  const yAt = (usd: number) => PLOT_H - (usd / yMax) * PLOT_H;
  const poly = values.map((value, index) => `${xAt(index)},${yAt(value)}`).join(" ");
  const hovered = hover != null ? rows[hover.index] : null;

  function moveTip(index: number, event: { currentTarget: Element; clientX: number; clientY: number }) {
    const box = event.currentTarget.closest(".kb-builder-right")?.getBoundingClientRect();
    const panel = box
      ? { left: box.left, top: box.top, right: box.right, bottom: box.bottom }
      : { left: 0, top: 0, right: window.innerWidth, bottom: window.innerHeight };
    const next = placePanelTooltip(event.clientX, event.clientY, 0, 0, panel);
    setHover({
      index,
      cursorX: event.clientX,
      cursorY: event.clientY,
      x: next.x,
      y: next.y,
      panel,
    });
  }

  return (
    <div
      className="builder-cost-turn-chart-wrap"
      data-testid="builder-cost-turn-chart"
    >
      <svg
        className="kb-builder-chart builder-cost-turn-chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        onMouseLeave={() => setHover(null)}
      >
        <g transform={`translate(${MARGIN.left}, ${MARGIN.top})`}>
          {ticks.map((tick) => {
            const y = yAt(tick);
            return (
              <g key={tick}>
                <line
                  x1={0}
                  y1={y}
                  x2={PLOT_W}
                  y2={y}
                  stroke={GRID_COLOR}
                  strokeWidth={1}
                />
                <text
                  x={-6}
                  y={y}
                  textAnchor="end"
                  dominantBaseline="middle"
                  className="builder-cost-turn-chart-axis"
                  fill={AXIS_COLOR}
                  fontSize={9}
                >
                  {formatAxisUsd(tick)}
                </text>
              </g>
            );
          })}
          <line x1={0} y1={PLOT_H} x2={PLOT_W} y2={PLOT_H} stroke={AXIS_COLOR} strokeWidth={1} />
          <line x1={0} y1={0} x2={0} y2={PLOT_H} stroke={AXIS_COLOR} strokeWidth={1} />
          {rows.length > 1 ? (
            <polyline
              fill="none"
              stroke={LINE_COLOR}
              strokeWidth={2}
              points={poly}
            />
          ) : null}
          {rows.map((row, index) => {
            const cx = xAt(index);
            const cy = yAt(values[index]);
            return (
              <g key={`${row.checkpoint_index}:${row.turn}`}>
                <circle
                  cx={cx}
                  cy={cy}
                  r={rows.length === 1 ? 5 : 4}
                  fill={LINE_COLOR}
                  className="builder-cost-turn-chart-point"
                  data-testid={`builder-cost-turn-chart-point-${row.turn}`}
                  onMouseEnter={(event) => moveTip(index, event)}
                  onMouseMove={(event) => moveTip(index, event)}
                />
                <text
                  x={cx}
                  y={PLOT_H + 14}
                  textAnchor="middle"
                  className="builder-cost-turn-chart-axis"
                  fill={AXIS_COLOR}
                  fontSize={9}
                >
                  {turnAxisLabel(row)}
                </text>
              </g>
            );
          })}
          <text
            x={PLOT_W / 2}
            y={PLOT_H + 26}
            textAnchor="middle"
            className="builder-cost-turn-chart-axis-label"
            fill={AXIS_COLOR}
            fontSize={9}
          >
            Turn
          </text>
          <text
            x={-MARGIN.left + 8}
            y={PLOT_H / 2}
            textAnchor="middle"
            transform={`rotate(-90, ${-MARGIN.left + 8}, ${PLOT_H / 2})`}
            className="builder-cost-turn-chart-axis-label"
            fill={AXIS_COLOR}
            fontSize={9}
          >
            Cost (USD)
          </text>
        </g>
      </svg>
      {hovered && hover ? (
        <div
          ref={tipRef}
          className="builder-cost-pie-tooltip builder-cost-turn-chart-tooltip"
          role="tooltip"
          data-testid="builder-cost-turn-chart-tooltip"
          style={{
            left: hover.x,
            top: hover.y,
            maxWidth: Math.max(120, hover.panel.right - hover.panel.left - 16),
          }}
        >
          {turnCostTooltipLines(hovered, costKnown).map((line) => (
            <div key={line}>{line}</div>
          ))}
        </div>
      ) : null}
    </div>
  );
}
