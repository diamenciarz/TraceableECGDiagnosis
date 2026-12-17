import { useLayoutEffect, useMemo, useRef, useState } from "react";

import { LlmUsageSummary } from "../LlmUsageSummary";
import type { BuilderCostPoint, BuilderRunStatus } from "../../services/api";
import { formatTokenCount } from "../../utils/formatTokenCount";
import { aggregateTurnCosts } from "../../utils/turnContext";
import { CostTurnChart } from "./CostTurnChart";

const PIE_COLORS = ["#5ec8ff", "#c4a35a", "#3d7a5a", "#8c4a4a", "#f3cf79", "#30cadf", "#E53935", "#a78bfa"];

type PieRow = { label: string; value: number; color?: string };

function polar(cx: number, cy: number, radius: number, angle: number): { x: number; y: number } {
  const radians = ((angle - 90) * Math.PI) / 180;
  return { x: cx + radius * Math.cos(radians), y: cy + radius * Math.sin(radians) };
}

function slicePath(cx: number, cy: number, radius: number, start: number, end: number): string {
  const from = polar(cx, cy, radius, start);
  const to = polar(cx, cy, radius, end);
  const large = end - start > 180 ? 1 : 0;
  return `M ${cx} ${cy} L ${from.x} ${from.y} A ${radius} ${radius} 0 ${large} 1 ${to.x} ${to.y} Z`;
}

function sliceTip(
  slice: { label: string; value: number; percent: number },
  formatValue: (value: number) => string,
): string {
  return `${slice.label}: ${formatValue(slice.value)} (${slice.percent.toFixed(1)}%)`;
}

function toolNames(value: BuilderCostPoint["tool_names"]): string[] {
  if (!Array.isArray(value)) {
    return [];
  }
  return value.map((name) => String(name || "").trim()).filter((name) => name.length > 0);
}

export function toolTokenShares(points: BuilderCostPoint[]): { inputs: PieRow[]; outputs: PieRow[] } {
  const inputs = new Map<string, number>();
  const outputs = new Map<string, number>();
  for (const point of points) {
    const names = toolNames(point.tool_names);
    if (names.length === 0) {
      continue;
    }
    const inputShare = Math.max(0, Number(point.prompt_tokens || 0)) / names.length;
    const outputShare = Math.max(0, Number(point.completion_tokens || 0)) / names.length;
    for (const name of names) {
      if (inputShare > 0) {
        inputs.set(name, (inputs.get(name) || 0) + inputShare);
      }
      if (outputShare > 0) {
        outputs.set(name, (outputs.get(name) || 0) + outputShare);
      }
    }
  }
  const names = [...new Set([...inputs.keys(), ...outputs.keys()])];
  names.sort((left, right) => {
    const rightTotal = (inputs.get(right) || 0) + (outputs.get(right) || 0);
    const leftTotal = (inputs.get(left) || 0) + (outputs.get(left) || 0);
    return rightTotal - leftTotal || left.localeCompare(right);
  });
  const colors = new Map(names.map((name, index) => [name, PIE_COLORS[index % PIE_COLORS.length]]));
  const rows = (totals: Map<string, number>) => names
    .filter((name) => (totals.get(name) || 0) > 0)
    .map((name) => ({ label: name, value: totals.get(name) || 0, color: colors.get(name) }));
  return { inputs: rows(inputs), outputs: rows(outputs) };
}

type PanelBox = { left: number; top: number; right: number; bottom: number };

export function placePanelTooltip(
  cursorX: number,
  cursorY: number,
  tipW: number,
  tipH: number,
  panel: PanelBox,
  pad = 8,
  offset = 12,
): { x: number; y: number } {
  let x = cursorX + offset;
  let y = cursorY + offset;
  if (x + tipW > panel.right - pad) {
    x = cursorX - offset - tipW;
  }
  if (y + tipH > panel.bottom - pad) {
    y = cursorY - offset - tipH;
  }
  const minX = panel.left + pad;
  const minY = panel.top + pad;
  const maxX = panel.right - pad - tipW;
  const maxY = panel.bottom - pad - tipH;
  return {
    x: Math.min(Math.max(x, minX), Math.max(minX, maxX)),
    y: Math.min(Math.max(y, minY), Math.max(minY, maxY)),
  };
}

function CostPie({
  title,
  rows,
  testId,
  formatValue,
}: {
  title: string;
  rows: PieRow[];
  testId: string;
  formatValue: (value: number) => string;
}) {
  const tipRef = useRef<HTMLDivElement | null>(null);
  const [hover, setHover] = useState<{
    index: number;
    cursorX: number;
    cursorY: number;
    x: number;
    y: number;
    panel: PanelBox;
  } | null>(null);
  const usable = rows.filter((row) => row.value > 0);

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

  if (usable.length === 0) {
    return null;
  }
  const total = usable.reduce((sum, row) => sum + row.value, 0);
  const cx = 70;
  const cy = 70;
  const radius = 62;
  let angle = 0;
  const slices = usable.map((row, index) => {
    const sweep = (row.value / total) * 360;
    const start = angle;
    const end = angle + sweep;
    angle = end;
    return {
      ...row,
      start,
      end,
      percent: (100 * row.value) / total,
      color: row.color || PIE_COLORS[index % PIE_COLORS.length],
    };
  });
  const hovered = hover ? slices[hover.index] : null;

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
    <div className="builder-cost-pie" data-testid={testId}>
      <strong>{title}</strong>
      <div className="builder-cost-pie-chart-wrap">
        <svg
          viewBox="0 0 140 140"
          className="builder-cost-pie-chart"
          onMouseLeave={() => setHover(null)}
        >
          {slices.length === 1 ? (
            <circle
              cx={cx}
              cy={cy}
              r={radius}
              fill={slices[0].color}
              className="builder-cost-pie-slice"
              data-testid={`${testId}-slice-${slices[0].label}`}
              onMouseEnter={(event) => moveTip(0, event)}
              onMouseMove={(event) => moveTip(0, event)}
            />
          ) : (
            slices.map((slice, index) => (
              <path
                key={slice.label}
                d={slicePath(cx, cy, radius, slice.start, slice.end)}
                fill={slice.color}
                className="builder-cost-pie-slice"
                data-testid={`${testId}-slice-${slice.label}`}
                onMouseEnter={(event) => moveTip(index, event)}
                onMouseMove={(event) => moveTip(index, event)}
              />
            ))
          )}
        </svg>
        {hovered && hover ? (
          <div
            ref={tipRef}
            className="builder-cost-pie-tooltip"
            role="tooltip"
            data-testid={`${testId}-tooltip`}
            style={{
              left: hover.x,
              top: hover.y,
              maxWidth: Math.max(80, hover.panel.right - hover.panel.left - 16),
            }}
          >
            {sliceTip(hovered, formatValue)}
          </div>
        ) : null}
      </div>
      <ul className="builder-cost-pie-legend">
        {slices.map((slice) => (
          <li key={slice.label}>
            <span style={{ color: slice.color }}>●</span>
            {slice.label}
            <span>{formatValue(slice.value)} ({slice.percent.toFixed(1)}%)</span>
          </li>
        ))}
      </ul>
    </div>
  );
}

function AgentCostSplit({ run }: { run: BuilderRunStatus }) {
  const leadUsd = run.cost.lead_usd;
  const subUsd = run.cost.subagents_usd;
  const leadTokens = (run.cost.lead_prompt_tokens || 0) + (run.cost.lead_completion_tokens || 0);
  const subTokens = (run.cost.subagents_prompt_tokens || 0) + (run.cost.subagents_completion_tokens || 0);
  if (leadUsd == null && subUsd == null && leadTokens === 0 && subTokens === 0) {
    return null;
  }
  const formatUsd = (value: number) => `$${value.toFixed(4)}`;
  const useMoney = Boolean(run.cost.cost_known && (leadUsd != null || subUsd != null));
  const agentRows: PieRow[] = useMoney
    ? [
        { label: "lead", value: Number(leadUsd || 0) },
        { label: "subagents", value: Number(subUsd || 0) },
      ].filter((row) => row.value > 0)
    : [
        { label: "lead", value: leadTokens },
        { label: "subagents", value: subTokens },
      ].filter((row) => row.value > 0);
  return (
    <section className="builder-cost-split" data-testid="builder-cost-split">
      <CostPie
        title="Lead vs subagents"
        rows={agentRows}
        testId="builder-cost-pie-agents"
        formatValue={useMoney ? formatUsd : formatTokenCount}
      />
      <ul className="builder-cost-split-list">
        <li data-testid="builder-cost-split-lead">
          Lead
          <span>
            {useMoney && leadUsd != null ? `${formatUsd(leadUsd)} · ` : ""}
            {formatTokenCount(run.cost.lead_prompt_tokens || 0)} in
          </span>
        </li>
        <li data-testid="builder-cost-split-subagents">
          Subagents
          <span>
            {useMoney && subUsd != null ? `${formatUsd(subUsd)} · ` : ""}
            {formatTokenCount(run.cost.subagents_prompt_tokens || 0)} in
          </span>
        </li>
      </ul>
      {(run.cost.by_turn_subagents ?? []).length > 0 ? (
        <ul className="builder-cost-turn-subagents" data-testid="builder-cost-turn-subagents">
          {(run.cost.by_turn_subagents ?? []).map((row) => (
            <li key={`${row.checkpoint_index}-${row.turn}`}>
              Turn {row.turn}
              <span>
                {row.usd != null ? formatUsd(row.usd) : formatTokenCount(row.prompt_tokens)}
              </span>
            </li>
          ))}
        </ul>
      ) : null}
    </section>
  );
}

export function RunCostPanel({ run }: { run: BuilderRunStatus | null }) {
  const points = run?.cost.points ?? [];
  const turnCosts = useMemo(() => aggregateTurnCosts(points), [points]);
  if (!run?.cost.cost_known) {
    return (
      <div className="builder-run-costs" data-testid="builder-cost">
        <LlmUsageSummary
          totalUsd={null}
          promptTokens={run?.cost.prompt_tokens || 0}
          completionTokens={run?.cost.completion_tokens || 0}
          cachedTokens={run?.cost.cached_tokens || 0}
          cacheWriteTokens={run?.cost.cache_write_tokens || 0}
        />
        {run ? <AgentCostSplit run={run} /> : null}
      </div>
    );
  }
  const formatUsd = (value: number) => `$${value.toFixed(4)}`;
  const categoryRows: PieRow[] = Object.entries(run.cost.by_category || {})
    .map(([label, usd]) => ({ label, value: Number(usd || 0) }))
    .filter((row) => row.value > 0);
  const toolShares = toolTokenShares(points);
  const fileRows: PieRow[] = (run.cost.files ?? []).map((row) => ({ label: row.file_name, value: row.usd }));
  return (
    <div className="builder-run-costs" data-testid="builder-cost">
      <LlmUsageSummary
        totalUsd={run.cost.total_usd}
        promptTokens={run.cost.prompt_tokens || 0}
        completionTokens={run.cost.completion_tokens || 0}
        cachedTokens={run.cost.cached_tokens || 0}
        cacheWriteTokens={run.cost.cache_write_tokens || 0}
      />
      <CostTurnChart rows={turnCosts} costKnown={run.cost.cost_known} />
      <div className="builder-cost-stack">
        <AgentCostSplit run={run} />
        <CostPie title="Categories" rows={categoryRows} testId="builder-cost-pie-categories" formatValue={formatUsd} />
        {toolShares.inputs.length > 0 || toolShares.outputs.length > 0 ? (
          <section className="builder-cost-tool-pies" data-testid="builder-cost-pie-tools">
            <strong className="builder-cost-tool-pies-title">Tools</strong>
            <CostPie
              title="Inputs"
              rows={toolShares.inputs}
              testId="builder-cost-pie-tool-inputs"
              formatValue={formatTokenCount}
            />
            <CostPie
              title="Outputs"
              rows={toolShares.outputs}
              testId="builder-cost-pie-tool-outputs"
              formatValue={formatTokenCount}
            />
          </section>
        ) : null}
        <CostPie title="Documents" rows={fileRows} testId="builder-cost-pie-documents" formatValue={formatUsd} />
      </div>
    </div>
  );
}
