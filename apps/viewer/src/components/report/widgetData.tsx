import type { MouseEvent } from "react";

import type { RuleVisualization, SignalDataPayload, SignalTraceNode, TrendPoint } from "../../types";
import { ALLOWED_SCHEMES } from "../../utils/citationGrammar";
import { safeMarkdownHref } from "../../utils/markdownTokens";
import { attributedBeatIds } from "../../utils/signalTrace";
import { findTraceNodeByName, parseBeatsSpec, type ReportLink } from "../../utils/reportLinks";

export function beatList(spec: string): number[] {
  const parsed = parseBeatsSpec(spec);
  if (parsed.error || !parsed.ordinals) {
    return [];
  }
  return [...parsed.ordinals].sort((left, right) => left - right);
}

/** null means every beat in the loaded window. An empty list means the range matched nothing. */
export function trendOrdinals(spec: string): number[] | null {
  const text = spec.trim();
  const lower = text.toLowerCase();
  if (!text || lower === "all" || lower.startsWith("windows:")) {
    return null;
  }
  if (lower.startsWith("samples:")) {
    return [];
  }
  const parsed = parseBeatsSpec(text);
  if (parsed.error || !parsed.ordinals) {
    return [];
  }
  return [...parsed.ordinals].sort((left, right) => left - right);
}

export function formatWidgetValue(value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? (Number.isInteger(value) ? String(value) : value.toFixed(2)) : String(value);
  }
  if (value == null) {
    return "";
  }
  return String(value);
}

export function StepLink({
  scheme,
  id,
  label,
  onReportLink,
  testId,
}: {
  scheme: string;
  id: string;
  label: string;
  onReportLink?: (link: ReportLink) => void;
  testId?: string;
}) {
  const rawHref = `${scheme}:${id}`;
  const href = safeMarkdownHref(rawHref, { grammar: true });
  const link: ReportLink = {
    scheme,
    id,
    href: href ?? rawHref,
    query: {},
    label,
  };

  if (!ALLOWED_SCHEMES.has(scheme) || !href) {
    return <span data-scheme={scheme} data-id={id} data-testid={testId}>{label}</span>;
  }

  function onClick(event: MouseEvent<HTMLAnchorElement>) {
    event.preventDefault();
    event.stopPropagation();
    onReportLink?.(link);
  }

  return (
    <a
      className="motivation-link"
      href={href}
      data-scheme={scheme}
      data-id={id}
      data-testid={testId}
      onClick={onClick}
      onAuxClick={(event) => event.preventDefault()}
    >
      {label}
    </a>
  );
}

export function subjectField(
  _signal: SignalDataPayload | null | undefined,
  _field: string,
): string {
  return "";
}

function valuesByBeat(node: SignalTraceNode): Map<number, unknown> {
  const map = new Map<number, unknown>();
  const raw = node.value;
  if (Array.isArray(raw)) {
    const beats = attributedBeatIds(raw, node.beat_ids);
    beats?.forEach((beat, index) => {
      if (raw[index] !== undefined) {
        map.set(beat, raw[index]);
      }
    });
    return map;
  }
  if (raw != null) {
    map.set(-1, raw);
  }
  return map;
}

export function featureValues(
  ruleViews: RuleVisualization[] | null | undefined,
  feature: string,
  ruleName?: string,
): Map<number, unknown> {
  const rules = ruleViews ?? [];
  const ordered = ruleName
    ? [...rules.filter((rule) => rule.rule_name === ruleName), ...rules.filter((rule) => rule.rule_name !== ruleName)]
    : rules;
  for (const rule of ordered) {
    const found = findTraceNodeByName([rule], feature);
    if (found) {
      return valuesByBeat(found.node);
    }
  }
  return new Map();
}

export function ruleByName(
  ruleViews: RuleVisualization[] | null | undefined,
  ruleName: string,
): RuleVisualization | null {
  return (ruleViews ?? []).find((rule) => rule.rule_name === ruleName) ?? null;
}

export function ruleOutputs(rule: RuleVisualization | null): Map<number, unknown> {
  const map = new Map<number, unknown>();
  if (!rule || !Array.isArray(rule.value)) {
    return map;
  }
  const beats = attributedBeatIds(rule.value, rule.beat_ids);
  beats?.forEach((beat, index) => {
    if (rule.value && Array.isArray(rule.value) && rule.value[index] !== undefined) {
      map.set(beat, rule.value[index]);
    }
  });
  return map;
}

export function parseInputToken(token: string): { scheme: string; id: string } {
  if (token.includes(":")) {
    const colon = token.indexOf(":");
    return { scheme: token.slice(0, colon).trim() || "node", id: token.slice(colon + 1).trim() };
  }
  return { scheme: "node", id: token.trim() };
}

export function pointsFromRule(
  ruleViews: RuleVisualization[] | null | undefined,
  feature: string,
  ordinals: number[] | null,
): TrendPoint[] {
  const values = featureValues(ruleViews, feature);
  const beats = ordinals == null
    ? [...values.keys()].filter((beat) => beat >= 0).sort((a, b) => a - b)
    : ordinals;
  return beats.flatMap((ordinal) => {
    const value = values.get(ordinal);
    return typeof value === "number" && Number.isFinite(value) ? [{ window: null, ordinal, value }] : [];
  });
}

function comparisons(formula: string): Array<{ name: string; value: number }> {
  const found: Array<{ name: string; value: number }> = [];
  const pattern = /([A-Za-z_][\w]*)\s*(?:<=|>=|<|>|==)\s*(-?\d+(?:\.\d+)?)|(-?\d+(?:\.\d+)?)\s*(?:<=|>=|<|>|==)\s*([A-Za-z_][\w]*)/g;
  for (const match of formula.matchAll(pattern)) {
    if (match[1] && match[2]) {
      found.push({ name: match[1], value: Number(match[2]) });
    } else if (match[3] && match[4]) {
      found.push({ name: match[4], value: Number(match[3]) });
    }
  }
  return found;
}

function nameScore(name: string, feature: string): number {
  if (!name || !feature) {
    return 0;
  }
  if (name === feature) {
    return 100;
  }
  const featureTokens = new Set(feature.toLowerCase().split("_").filter(Boolean));
  const nameTokens = name.toLowerCase().split("_").filter(Boolean);
  if (name.toLowerCase() === feature.toLowerCase()) {
    return 100;
  }
  if (nameTokens.length > 0 && nameTokens.every((token) => featureTokens.has(token))) {
    return 80;
  }
  if (feature.includes(name) || name.includes(feature)) {
    return 60;
  }
  const shared = nameTokens.filter((token) => featureTokens.has(token)).length;
  return shared > 0 ? 20 + shared : 0;
}

export function currentFeatureValue(
  ruleViews: RuleVisualization[] | null | undefined,
  feature: string,
  ruleName?: string,
): number | null {
  const values = featureValues(ruleViews, feature, ruleName);
  const beats = [...values.keys()].filter((beat) => beat >= 0).sort((left, right) => left - right);
  for (let index = beats.length - 1; index >= 0; index -= 1) {
    const value = values.get(beats[index]);
    if (typeof value === "number" && Number.isFinite(value)) {
      return value;
    }
  }
  const scalar = values.get(-1);
  return typeof scalar === "number" && Number.isFinite(scalar) ? scalar : null;
}

export function ruleCutPoint(
  ruleViews: RuleVisualization[] | null | undefined,
  feature: string,
  ruleName?: string,
): number | null {
  const rules = ruleViews ?? [];
  const named = ruleName ? rules.find((rule) => rule.rule_name === ruleName) ?? null : null;
  const ownsFeature = (rule: RuleVisualization) => findTraceNodeByName([rule], feature) != null;
  const rule = named ?? rules.find(ownsFeature) ?? null;
  if (!rule?.formula) {
    return null;
  }
  const options = comparisons(rule.formula);
  if (!options.length) {
    return null;
  }
  let best = options[0];
  let bestScore = nameScore(best.name, feature);
  for (const option of options.slice(1)) {
    const score = nameScore(option.name, feature);
    if (score > bestScore) {
      best = option;
      bestScore = score;
    }
  }
  return bestScore > 0 ? best.value : null;
}
