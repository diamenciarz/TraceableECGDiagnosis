import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, type MouseEvent, type ReactNode } from "react";

import { FoldTriangle } from "../FoldTriangle";
import { FormulaChip } from "./FormulaChip";
import { PaneLoadingBar } from "../PaneLoadingBar";
import { canonicalNodeType, nodeTypeWash } from "../../constants";
import type {
  DiagnosisRankingEntry,
  GraphNode,
  GraphResponse,
  PinnedCardSelection,
  PinnedTraceSelection,
  RuleVisualization,
  SignalIndexPayload,
  SignalTraceNode,
  TraceTreeNode,
} from "../../types";
import {
  collectPatientsFeedingRules,
  collectQualifiersForTargets,
  findGraphNodeByName,
} from "../../utils/diagnosisScope";
import {
  alignHeartbeats,
  buildOrderedDiagnosisGroups,
  buildTraceTreesByRule,
  findTraceAncestorIds,
  isConcreteLead,
  isDiagnosisActive,
  isRecordingScopedTree,
  isRuleSatisfied,
  isScalarHeartRateNode,
  normalizeIndexes,
  parentCoversUnmentionedBeats,
  releaseInheritedAreas,
  resolveTracePresentation,
  ruleAsTraceNode,
  slotDisplayLabel,
  slotsColoredByParent,
  type BeatSlot,
  type BeatVerdict,
  type StickyTraceGuide,
  type TraceGuideKind,
} from "../../utils/signalTrace";
import { collectFormulaEnv, formulaSubjectStatuses, type FormulaAcceptance } from "../../utils/formulaHighlight";
import { ConfidenceLabel } from "../report/ConfidenceLabel";
import type { MathVerdict } from "../../utils/caseSession";

type OrderedDiagnosisPanelProps = {
  ruleViews: RuleVisualization[];
  selectedRuleName: string;
  onSelectedRuleNameChange: (ruleName: string) => void;
  pinnedCardSelection: PinnedCardSelection | null;
  onTraceNodeHover: (selection: PinnedTraceSelection) => void;
  onTraceNodeHoverEnd: () => void;
  onTraceIndexesHover: (
    node: PinnedTraceSelection["node"],
    kind?: TraceGuideKind,
    usedBeatIds?: number[],
    verdict?: BeatVerdict | null,
  ) => void;
  onTraceIndexesHoverEnd: () => void;
  /** Ids of value, heartbeat, and index chips whose plot marks stay visible. */
  selectedTraceGuideIds?: readonly string[];
  onToggleTraceGuide?: (guide: StickyTraceGuide, releaseAreas?: readonly StickyTraceGuide[]) => void;
  onTraceNodePin: (selection: PinnedTraceSelection) => void;
  onRuleNameClick: (ruleName: string, diagnosisName?: string) => void;
  onRuleHover?: (ruleName: string) => void;
  onDiagnosisNameClick?: (diagnosisName: string) => void;
  onDiagnosisHover?: (diagnosisName: string) => void;
  onChildrenSearch?: (nodeName: string) => void;
  selectedDiagnosisName?: string;
  onClearPinnedTrace: () => void;
  loading?: boolean;
  diagnosisRanking?: DiagnosisRankingEntry[] | null;
  onOpenMotivation?: (diagnosisName: string) => void;
  onOpenDiagnosisReasoning?: () => void;
  reasoningReady?: boolean;
  reasoningBlockedReason?: string;
  kbStale?: boolean;
  onOpenAllReasoning?: () => void;
  reasoningOverlayAvailable?: boolean;
  correctionsAvailable?: boolean;
  correctionsUnavailableReason?: string;
  diagnosisApplied?: "math" | "reasoning";
  onToggleDiagnosisApplied?: () => void;
  graph?: GraphResponse | null;
  reasoningAgent?: boolean;
  onSideNodeClick?: (nodeName: string, diagnosisName: string) => void;
  expectedBeatCount?: number;
  heartbeatIntervals?: Array<[number, number]>;
  onOpenAgentChanges?: (entryIds: readonly string[]) => void;
  readOnly?: boolean;
  sessionVerdicts?: MathVerdict[];
  onSessionEvidenceClick?: (diagnosisId: string) => void;
};

function isNodeInside(current: EventTarget, related: EventTarget | null): boolean {
  return related instanceof Node && current instanceof Node && current.contains(related);
}

function formatTraceListItem(value: unknown): string {
  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }
  if (typeof value === "number") {
    return Number.isFinite(value) ? value.toFixed(3) : String(value);
  }
  if (typeof value === "string") {
    return value;
  }
  if (value === null) {
    return "null";
  }
  return "n/a";
}

function resolveReferencedValuePositions(
  valueCount: number,
  indexes: SignalIndexPayload | null | undefined,
): Set<number> {
  if (valueCount <= 0) {
    return new Set<number>();
  }

  const safe = normalizeIndexes(indexes);
  const refs = safe.points.length > 0
    ? safe.points
    : safe.ranges.map(([start]) => start);
  if (refs.length === 0) {
    return new Set<number>();
  }

  const directRefs = refs
    .map((item) => Math.round(item))
    .filter((item) => Number.isFinite(item) && item >= 0 && item < valueCount);

  if (directRefs.length === refs.length) {
    return new Set(directRefs);
  }

  if (refs.length >= valueCount) {
    return new Set(Array.from({ length: valueCount }, (_, index) => index));
  }

  return new Set(refs.map((_, refIndex) => Math.floor((refIndex * valueCount) / refs.length)));
}

const QUALIFIER_PREVIEW_LINES = 2;

type TraceValueChipProps = {
  value: unknown;
  indexes?: SignalIndexPayload | null;
  status?: FormulaAcceptance | null;
};

function qualifierTextOverflows(node: HTMLElement): boolean {
  const wasClamped = node.classList.contains("is-clamped");
  if (wasClamped) {
    node.classList.remove("is-clamped");
  }
  const fullHeight = node.scrollHeight;
  const lineHeight = Number.parseFloat(window.getComputedStyle(node).lineHeight);
  if (wasClamped) {
    node.classList.add("is-clamped");
  }
  if (Number.isFinite(lineHeight) && lineHeight > 0) {
    return fullHeight > lineHeight * QUALIFIER_PREVIEW_LINES + 1;
  }
  return fullHeight > node.clientHeight + 1;
}

function FoldableText({ text }: { text: string }) {
  const [expanded, setExpanded] = useState(false);
  const [overflows, setOverflows] = useState(false);
  const textRef = useRef<HTMLSpanElement | null>(null);
  const trimmed = text.trim();

  useLayoutEffect(() => {
    const node = textRef.current;
    if (!node) {
      return;
    }
    const measure = () => setOverflows(qualifierTextOverflows(node));
    measure();
    if (typeof ResizeObserver === "undefined") {
      return;
    }
    const observer = new ResizeObserver(measure);
    observer.observe(node);
    return () => observer.disconnect();
  }, [trimmed]);

  if (!trimmed) {
    return null;
  }
  const collapsed = !expanded;
  return (
    <span className="signal-trace-chip-value-wrap signal-qualifier-fold">
      <span
        ref={textRef}
        className={`signal-trace-chip-value-text${collapsed ? " is-clamped" : ""}`}
        data-testid="signal-qualifier-text"
      >
        {trimmed}
      </span>
      {overflows && (
        <span
          className="fold-toggle signal-trace-chip-fold-toggle"
          role="button"
          tabIndex={0}
          aria-label={expanded ? "Fold" : "Unfold"}
          onClick={(event) => {
            event.stopPropagation();
            setExpanded((current) => !current);
          }}
          onKeyDown={(event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              event.stopPropagation();
              setExpanded((current) => !current);
            }
          }}
        >
          <FoldTriangle expanded={expanded} />
        </span>
      )}
    </span>
  );
}

function leftPanelKind(
  graph: GraphResponse | null | undefined,
  name: string,
  source?: string | null,
): string {
  const node = findGraphNodeByName(graph ?? null, name);
  if (node) {
    return canonicalNodeType(node.type);
  }
  if (source === "patient" || source === "patient_formula") {
    return "Patient";
  }
  if (source === "qualifier") {
    return "Qualifier";
  }
  if (source === "diagnosis") {
    return "Diagnosis";
  }
  return "ECG";
}

function washStyle(kind: string, inactive: boolean): { backgroundColor: string } {
  return { backgroundColor: nodeTypeWash(kind, inactive) };
}

function cardNameClass(inactive: boolean): string {
  return `signal-trace-node-name ${inactive ? "is-inactive" : "is-active"}`;
}

/** Canvas title (GraphML ``Name`` / API ``label``), falling back to the snake_case id. */
function graphNodeTitle(
  graph: GraphResponse | null | undefined,
  identity: string,
): string {
  const title = findGraphNodeByName(graph ?? null, identity)?.label?.trim();
  return title || identity;
}

function patientNodeDescription(
  graph: GraphResponse | null | undefined,
  nodeName: string,
): string {
  const graphNode = findGraphNodeByName(graph ?? null, nodeName);
  return String(graphNode?.attrs?.description ?? graphNode?.attrs?.text ?? "").trim();
}

function patientValueQuoteLabel(quote: string | null | undefined): string {
  const text = typeof quote === "string" ? quote.trim() : "";
  return text || "none stored";
}

function renderPatientTraceMeta(
  graph: GraphResponse | null | undefined,
  node: SignalTraceNode,
) {
  const desc = patientNodeDescription(graph, node.node_name);
  const quote = patientValueQuoteLabel(node.value_quote);
  return (
    <>
      {desc ? (
        <span
          className="signal-trace-chip signal-trace-chip-patient-meta"
          data-testid={`signal-trace-desc-${node.node_name}`}
        >
          desc: {desc}
        </span>
      ) : null}
      <span
        className="signal-trace-chip signal-trace-chip-patient-meta"
        data-testid={`signal-trace-quote-${node.node_name}`}
      >
        quote: {quote}
      </span>
    </>
  );
}

function resolveNodeFormula(
  graph: GraphResponse | null | undefined,
  nodeName: string,
  fallback?: string | null,
): string {
  const fromPayload = fallback?.trim() || "";
  if (fromPayload) {
    return fromPayload;
  }
  const node = findGraphNodeByName(graph ?? null, nodeName);
  const fromGraph = node?.attrs?.formula;
  return typeof fromGraph === "string" ? fromGraph.trim() : "";
}

function formatPatientValue(value: unknown, available?: boolean): string {
  if (available === false || value === undefined || value === null) {
    return "unavailable";
  }
  if (Array.isArray(value) && value.length === 0) {
    return "unavailable";
  }
  return formatTraceListItem(value);
}

type SlotColorParent = {
  slots: BeatSlot[];
  coverUnmentioned: boolean;
  formula: string;
  components: SignalTraceNode[];
};

function valueStatusClass(status: FormulaAcceptance): string {
  return [
    "signal-trace-chip-value-item",
    status === "used" ? "is-bool-true" : "",
    status === "unused" ? "is-bool-false" : "",
    status === "missing" ? "is-missing" : "",
  ].filter(Boolean).join(" ");
}

function subjectAcceptance(parent: SlotColorParent | null, node: SignalTraceNode): FormulaAcceptance[] | null {
  if (!parent?.formula) {
    return null;
  }
  if (node.available === false || node.value == null) {
    return null;
  }
  if (Array.isArray(node.value) && node.value.length === 0) {
    return null;
  }
  const env = collectFormulaEnv(parent.components);
  env[node.node_name] = { value: node.value, beatIds: node.beat_ids };
  return formulaSubjectStatuses(parent.formula, env, node.node_name);
}

function inheritedVerdict(ownSlots: BeatSlot[], displayedSlots: BeatSlot[]): BeatVerdict | null {
  const changed = displayedSlots.some((slot, index) => slot.status !== ownSlots[index]?.status);
  if (!changed) {
    return null;
  }
  return displayedSlots.map((slot) => ({ beatId: slot.beatId, status: slot.status }));
}

/** Areas guides for every ECG row under a rule, with the same parent coloring as the cards. */
function collectPlotAreasGuides(
  graph: GraphResponse | null | undefined,
  diagnosisName: string,
  rule: RuleVisualization,
  trees: TraceTreeNode[],
  expectedBeatCount: number,
  heartbeatIntervals: Array<[number, number]>,
): StickyTraceGuide[] {
  const align = { expectedCount: expectedBeatCount, intervals: heartbeatIntervals };
  const ruleNode = ruleAsTraceNode(rule);
  const ruleSlots = alignHeartbeats(ruleNode, align);
  const ruleParent: SlotColorParent = {
    slots: ruleSlots,
    coverUnmentioned: parentCoversUnmentionedBeats(ruleNode),
    formula: resolveNodeFormula(graph, rule.rule_name, rule.formula),
    components: rule.triggered_symptoms ?? [],
  };
  const guides: StickyTraceGuide[] = [];
  const walk = (
    treeNode: TraceTreeNode,
    parent: SlotColorParent | null,
    ancestorAreaIds: string[],
  ) => {
    const kind = leftPanelKind(graph, treeNode.node.node_name, treeNode.node.source);
    const ownSlots = alignHeartbeats(treeNode.node, align);
    const slots = parent
      ? slotsColoredByParent(ownSlots, parent.slots, parent.coverUnmentioned)
      : ownSlots;
    const verdict = inheritedVerdict(ownSlots, slots);
    const areasId = traceAreasGuideId(diagnosisName, treeNode.id);
    const plotTarget = kind !== "Patient" && kind !== "Qualifier";
    if (plotTarget) {
      guides.push({
        id: areasId,
        kind: "areas",
        ancestorAreaIds,
        node: treeNode.node,
        ...(verdict ? { verdict } : {}),
      });
    }
    const childParent: SlotColorParent = {
      slots,
      coverUnmentioned: parentCoversUnmentionedBeats(treeNode.node),
      formula: resolveNodeFormula(graph, treeNode.node.node_name, treeNode.node.formula),
      components: treeNode.node.components,
    };
    const nextAncestors = plotTarget ? [...ancestorAreaIds, areasId] : ancestorAreaIds;
    for (const child of treeNode.children) {
      walk(child, childParent, nextAncestors);
    }
  };
  const ruleAreasId = ruleAreasGuideId(diagnosisName, rule.rule_name);
  for (const tree of trees) {
    walk(tree, ruleParent, [ruleAreasId]);
  }
  return guides;
}

function PatientValue({
  node,
  statuses,
}: {
  node: SignalTraceNode;
  statuses: FormulaAcceptance[] | null;
}) {
  const unavailable = formatPatientValue(node.value, node.available) === "unavailable";
  if (unavailable || !Array.isArray(node.value)) {
    const text = unavailable ? "unavailable" : formatTraceListItem(node.value);
    const status = unavailable ? "missing" : statuses?.[0] ?? null;
    return (
      <span className="signal-trace-chip" data-testid={`signal-trace-values-${node.node_name}`}>
        value: {status ? (
          <span className={valueStatusClass(status)} data-beat-status={status}>{text}</span>
        ) : (
          <span className="signal-trace-chip-value-text">{text}</span>
        )}
      </span>
    );
  }
  return (
    <span className="signal-trace-chip" data-testid={`signal-trace-values-${node.node_name}`}>
      <span className="signal-trace-chip-value-list" aria-label="Trace value list">
        {"value: ["}
        {node.value.map((item, index) => {
          const status = item == null ? "missing" : statuses?.[index] ?? null;
          return (
            <span key={`${index}-${String(item)}`}>
              {index > 0 ? ", " : null}
              <span
                className={status ? valueStatusClass(status) : "signal-trace-chip-value-item"}
                data-beat-status={status ?? undefined}
              >
                {formatTraceListItem(item)}
              </span>
            </span>
          );
        })}
        ]
      </span>
    </span>
  );
}

function isAllBooleanFalse(value: unknown): boolean {
  if (typeof value === "boolean") {
    return value === false;
  }
  if (!Array.isArray(value) || value.length === 0) {
    return false;
  }
  return value.every((item) => item === false);
}

function isAllMissingValue(value: unknown): boolean {
  if (value == null) {
    return true;
  }
  return Array.isArray(value) && value.length > 0 && value.every((item) => item == null);
}

function isLeftPanelCardInactive(
  kind: string,
  node: { value?: unknown; available?: boolean },
  reasoningAgent: boolean,
): boolean {
  if (kind === "Qualifier") {
    return !reasoningAgent;
  }
  if (kind === "Patient") {
    return formatPatientValue(node.value, node.available) === "unavailable";
  }
  if (kind === "ECG") {
    return isAllBooleanFalse(node.value);
  }
  if (kind === "Diagnosis") {
    if (node.available === false || isAllMissingValue(node.value)) {
      return true;
    }
    return isAllBooleanFalse(node.value);
  }
  return false;
}

function citationMentionsNode(
  citation: { id?: string; target?: string; field?: string },
  node: GraphNode,
): boolean {
  const keys = [citation.id, citation.target, citation.field]
    .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
    .map((item) => item.trim().toLowerCase());
  if (keys.length === 0) {
    return false;
  }
  const names = [node.id, node.label]
    .filter(Boolean)
    .map((item) => item.trim().toLowerCase());
  return keys.some((key) => names.includes(key));
}

function qualifierAgentNotes(
  ranking: DiagnosisRankingEntry[] | null | undefined,
  node: GraphNode,
  diagnosisName: string,
): { modified: boolean; texts: string[] } | null {
  const scoped = (ranking ?? []).filter((entry) => entry.name === diagnosisName);
  const pool = scoped.length > 0 ? scoped : (ranking ?? []);
  const texts: string[] = [];
  let modified = false;
  for (const entry of pool) {
    const citations = [
      ...(entry.citations ?? []),
      ...(entry.motivations ?? []).flatMap((item) => item.citations),
    ];
    if (!citations.some((citation) => citationMentionsNode(citation, node))) {
      continue;
    }
    if (entry.modified) {
      modified = true;
    }
    const rationale = entry.rationale?.trim();
    if (rationale) {
      texts.push(rationale);
    }
    for (const motivation of entry.motivations ?? []) {
      const text = motivation.text?.trim();
      if (text && !texts.includes(text)) {
        texts.push(text);
      }
    }
  }
  if (!modified && texts.length === 0) {
    return null;
  }
  return { modified, texts };
}

function walkTraceNames(trees: TraceTreeNode[], names: Set<string>): void {
  for (const tree of trees) {
    names.add(tree.node.node_name);
    walkTraceNames(tree.children, names);
  }
}

function nodeAlreadyShown(shown: Set<string>, node: GraphNode): boolean {
  return shown.has(node.id) || shown.has(node.label);
}

function middleClickProps(action: () => void) {
  return {
    onMouseDown: (event: MouseEvent<HTMLButtonElement>) => {
      if (event.button !== 1) {
        return;
      }
      event.preventDefault();
      action();
    },
  };
}

const EMPTY_GUIDE_IDS: readonly string[] = [];

function chipClass(hoverTarget: boolean, selected = false): string {
  return [
    "signal-trace-chip",
    hoverTarget ? "signal-trace-chip-hover-target" : "",
    selected ? "is-guide-selected" : "",
  ].filter(Boolean).join(" ");
}

function traceAreasGuideId(diagnosisName: string, traceNodeId: string): string {
  return `trace:${diagnosisName}:${traceNodeId}:areas`;
}

function traceIndexesGuideId(diagnosisName: string, traceNodeId: string): string {
  return `trace:${diagnosisName}:${traceNodeId}:indexes`;
}

function ruleAreasGuideId(diagnosisName: string, ruleName: string): string {
  return `rule:${diagnosisName}:${ruleName}:areas`;
}

function ruleIndexesGuideId(diagnosisName: string, ruleName: string): string {
  return `rule:${diagnosisName}:${ruleName}:indexes`;
}

function isGuideSelected(
  selectedIds: ReadonlySet<string>,
  id: string,
  kind: TraceGuideKind,
  ancestorAreaIds: readonly string[],
): boolean {
  if (selectedIds.has(id)) {
    return true;
  }
  if (kind !== "areas") {
    return false;
  }
  return ancestorAreaIds.some((ancestorId) => selectedIds.has(ancestorId));
}

function isGuideChipEvent(event: MouseEvent<HTMLElement>): boolean {
  const target = event.target;
  return target instanceof Element && Boolean(target.closest(".signal-trace-chip-hover-target"));
}

function onGuideMouseDown(event: MouseEvent<HTMLElement>, onToggle?: () => void) {
  if (event.button !== 0) {
    return;
  }
  event.preventDefault();
  event.stopPropagation();
  event.currentTarget.dataset.guidePressed = "true";
  onToggle?.();
}

function onGuideClick(event: MouseEvent<HTMLElement>, onToggle?: () => void) {
  event.preventDefault();
  event.stopPropagation();
  if (event.currentTarget.dataset.guidePressed === "true") {
    delete event.currentTarget.dataset.guidePressed;
    return;
  }
  onToggle?.();
}

function BeatSlotChip({
  slots,
  onHover,
  onHoverEnd,
  onToggle,
  testId,
  label,
  mode = "index",
  hoverTarget = false,
  selected = false,
}: {
  slots: BeatSlot[];
  onHover?: () => void;
  onHoverEnd?: () => void;
  onToggle?: () => void;
  testId?: string;
  label: string;
  mode?: "index" | "heartbeat" | "value";
  /** Outline this chip as its own hover and click target. */
  hoverTarget?: boolean;
  selected?: boolean;
}) {
  if (slots.length === 0) {
    return null;
  }
  const booleanValues = slots.map((slot) => slot.value).filter((item): item is boolean => typeof item === "boolean");
  const showBooleanSummary = mode === "value"
    && booleanValues.length > 0
    && slots.every((slot) => typeof slot.value === "boolean" || slot.value === undefined || slot.value === null);
  const Tag = hoverTarget ? "div" : "span";
  return (
    <Tag
      className={chipClass(hoverTarget, selected)}
      data-testid={testId}
      onMouseEnter={onHover}
      onMouseLeave={onHoverEnd}
      onFocus={onHover}
      onBlur={onHoverEnd}
      onMouseDown={hoverTarget ? (event) => onGuideMouseDown(event, onToggle) : undefined}
      onClick={hoverTarget ? (event) => onGuideClick(event, onToggle) : undefined}
    >
      {showBooleanSummary && (
        <span className="signal-trace-chip-boolean-summary">
          {`${booleanValues.filter((item) => item).length}/${booleanValues.length} True`}
        </span>
      )}
      <span
        className="signal-trace-chip-value-list"
        aria-label={mode === "value" ? "Trace value list" : undefined}
      >
        {[
          `${label}: [`,
          ...slots.map((slot, index) => {
            const className = [
              "signal-trace-chip-value-item",
              slot.status === "used" ? "is-bool-true" : "",
              slot.status === "unused" ? "is-bool-false" : "",
              slot.status === "missing" ? "is-missing" : "",
            ].filter(Boolean).join(" ");
            return (
              <span key={`${slot.beatId}-${slotDisplayLabel(slot, mode)}-${index}`}>
                <span className={className} data-beat-status={slot.status}>{slotDisplayLabel(slot, mode)}</span>
                {index < slots.length - 1 ? ", " : null}
              </span>
            );
          }),
          "]",
        ]}
      </span>
    </Tag>
  );
}

function AreasGuideFrame({
  grouped,
  testId,
  selected = false,
  onHover,
  onHoverEnd,
  onToggle,
  children,
}: {
  grouped: boolean;
  testId?: string;
  selected?: boolean;
  onHover?: () => void;
  onHoverEnd?: () => void;
  onToggle?: () => void;
  children: ReactNode;
}) {
  if (!grouped) {
    return <>{children}</>;
  }
  return (
    <div
      className={chipClass(true, selected)}
      data-testid={testId}
      onMouseEnter={onHover}
      onMouseLeave={onHoverEnd}
      onFocus={onHover}
      onBlur={onHoverEnd}
      onMouseDown={(event) => onGuideMouseDown(event, onToggle)}
      onClick={(event) => onGuideClick(event, onToggle)}
    >
      {children}
    </div>
  );
}

function ScalarGuideChip({
  testId,
  value,
  indexes,
  status,
  onHover,
  onHoverEnd,
  onToggle,
  selected = false,
  hoverTarget = true,
}: TraceValueChipProps & {
  testId?: string;
  onHover?: () => void;
  onHoverEnd?: () => void;
  onToggle?: () => void;
  selected?: boolean;
  /** False when a parent areas frame owns the hover and click. */
  hoverTarget?: boolean;
}) {
  const Tag = hoverTarget ? "div" : "span";
  return (
    <Tag
      className={chipClass(hoverTarget, hoverTarget && selected)}
      data-testid={testId}
      onMouseEnter={hoverTarget ? onHover : undefined}
      onMouseLeave={hoverTarget ? onHoverEnd : undefined}
      onFocus={hoverTarget ? onHover : undefined}
      onBlur={hoverTarget ? onHoverEnd : undefined}
      onMouseDown={hoverTarget ? (event) => onGuideMouseDown(event, onToggle) : undefined}
      onClick={hoverTarget ? (event) => onGuideClick(event, onToggle) : undefined}
    >
      value: <TraceValueChip value={value} indexes={indexes} status={status} />
    </Tag>
  );
}

function TraceValueChip({ value, indexes, status }: TraceValueChipProps) {
  if (!Array.isArray(value)) {
    if (!status) {
      return <span className="signal-trace-chip-value-text">{formatTraceListItem(value)}</span>;
    }
    return (
      <span className={valueStatusClass(status)} data-beat-status={status}>
        {formatTraceListItem(value)}
      </span>
    );
  }

  const highlightedPositions = resolveReferencedValuePositions(value.length, indexes);
  const allBoolean = value.every((item) => typeof item === "boolean");
  const trueCount = allBoolean ? value.filter((item) => item === true).length : 0;

  return (
    <span className="signal-trace-chip-value-wrap">
      {allBoolean && (
        <span className="signal-trace-chip-boolean-summary">{`${trueCount}/${value.length} True`}</span>
      )}
      <span className="signal-trace-chip-value-list" aria-label="Trace value list">
        <span>[</span>
        {value.map((item, sourceIndex) => {
          const isReferenced = highlightedPositions.has(sourceIndex);
          const isBoolTrue = item === true;
          const isBoolFalse = item === false;
          const className = [
            "signal-trace-chip-value-item",
            isReferenced ? "is-referenced" : "",
            isBoolTrue ? "is-bool-true" : "",
            isBoolFalse ? "is-bool-false" : "",
          ].filter(Boolean).join(" ");

          return (
            <span key={`${sourceIndex}-${String(item)}`}>
              <span className={className}>{formatTraceListItem(item)}</span>
              {sourceIndex < value.length - 1 ? <span>, </span> : null}
            </span>
          );
        })}
        <span>]</span>
      </span>
    </span>
  );
}

function OrderedDiagnosisPanelComponent({
  ruleViews,
  selectedRuleName,
  onSelectedRuleNameChange,
  pinnedCardSelection,
  onTraceNodeHover,
  onTraceNodeHoverEnd,
  onTraceIndexesHover,
  onTraceIndexesHoverEnd,
  selectedTraceGuideIds = EMPTY_GUIDE_IDS,
  onToggleTraceGuide,
  onTraceNodePin,
  onRuleNameClick,
  onRuleHover,
  onDiagnosisNameClick,
  onDiagnosisHover,
  onChildrenSearch,
  selectedDiagnosisName,
  onClearPinnedTrace,
  loading = false,
  diagnosisRanking = null,
  onOpenMotivation,
  onOpenDiagnosisReasoning,
  reasoningReady = true,
  reasoningBlockedReason = "Rules for this stretch are not ready.",
  kbStale = false,
  onOpenAllReasoning,
  reasoningOverlayAvailable = false,
  correctionsAvailable,
  correctionsUnavailableReason = "Available after the reasoning agent finishes",
  diagnosisApplied = "math",
  onToggleDiagnosisApplied,
  graph = null,
  reasoningAgent = false,
  onSideNodeClick,
  expectedBeatCount = 0,
  heartbeatIntervals = [],
  onOpenAgentChanges,
  readOnly = false,
  sessionVerdicts = [],
  onSessionEvidenceClick,
}: OrderedDiagnosisPanelProps) {
  const [expandedDiagnoses, setExpandedDiagnoses] = useState<string[]>([]);
  const [expandedRules, setExpandedRules] = useState<string[]>([]);
  const [expandedTraceNodeIds, setExpandedTraceNodeIds] = useState<string[]>([]);
  const listRef = useRef<HTMLElement | null>(null);
  const pinScrollModeRef = useRef<"pin" | "keep" | "top">("pin");
  const correctionsEnabled = correctionsAvailable ?? reasoningOverlayAvailable;
  const correctionsChecked = correctionsEnabled && diagnosisApplied === "reasoning";
  const correctionsToggleTitle = correctionsEnabled
    ? "Show values with or without the reasoning agent's corrections"
    : correctionsUnavailableReason;
  const sessionVerdictById = useMemo(() => {
    const map = new Map<string, MathVerdict>();
    for (const row of sessionVerdicts) {
      map.set(row.id, row);
    }
    return map;
  }, [sessionVerdicts]);

  const diagnosisGroups = useMemo(
    () => buildOrderedDiagnosisGroups(ruleViews, diagnosisRanking),
    [diagnosisRanking, ruleViews],
  );
  const traceTreesByRule = useMemo(() => buildTraceTreesByRule(ruleViews), [ruleViews]);
  const selectedGuideIds = useMemo(
    () => new Set(selectedTraceGuideIds),
    [selectedTraceGuideIds],
  );
  const areasGuideCatalog = useMemo(() => (
    diagnosisGroups.flatMap((group) => group.rules.flatMap((rule) => collectPlotAreasGuides(
      graph,
      group.diagnosisName,
      rule,
      traceTreesByRule[rule.rule_name] ?? [],
      expectedBeatCount,
      heartbeatIntervals,
    )))
  ), [diagnosisGroups, expectedBeatCount, graph, heartbeatIntervals, traceTreesByRule]);
  const releaseAreasFor = (guide: StickyTraceGuide) => (
    releaseInheritedAreas(guide, selectedGuideIds, areasGuideCatalog)
  );

  useEffect(() => {
    if (!pinnedCardSelection || pinnedCardSelection.kind !== "trace") {
      return;
    }

    const ruleName = pinnedCardSelection.ruleName;
    const diagnosisName = pinnedCardSelection.diagnosisName
      ?? diagnosisGroups.find((group) => (
        group.rules.some((rule) => rule.rule_name === ruleName)
      ))?.diagnosisName;
    if (diagnosisName) {
      setExpandedDiagnoses((current) => addUnique(current, [diagnosisName]));
    }
    setExpandedRules((current) => addUnique(current, [ruleName]));
    const ancestors = findTraceAncestorIds(
      traceTreesByRule[ruleName] ?? [],
      pinnedCardSelection.traceNodeId,
    );
    setExpandedTraceNodeIds((current) => addUnique(current, ancestors));
  }, [diagnosisGroups, pinnedCardSelection, traceTreesByRule]);

  function scrollRuleListToTop() {
    const root = listRef.current;
    if (!root) {
      return;
    }
    const scroller = root.closest(".left-panel-body");
    if (scroller instanceof HTMLElement) {
      scroller.scrollTop = 0;
      return;
    }
    root.scrollTop = 0;
  }

  useEffect(() => {
    const mode = pinScrollModeRef.current;
    pinScrollModeRef.current = "pin";
    if (mode === "top") {
      scrollRuleListToTop();
      return;
    }
    if (mode === "keep" || !pinnedCardSelection) {
      return;
    }

    const attr = (value: string) => CSS.escape(value);
    const selector = pinnedCardSelection.kind === "trace" && pinnedCardSelection.diagnosisName
      ? `[data-testid="signal-trace-node-${attr(pinnedCardSelection.node.node_name)}"][data-diagnosis-name="${attr(pinnedCardSelection.diagnosisName)}"][data-trace-node-id="${attr(pinnedCardSelection.traceNodeId)}"]`
      : pinnedCardSelection.kind === "rule" && pinnedCardSelection.diagnosisName
        ? `[data-testid="signal-rule-card-${attr(pinnedCardSelection.ruleName)}"][data-diagnosis-name="${attr(pinnedCardSelection.diagnosisName)}"]`
        : pinnedCardSelection.kind === "trace"
          ? `[data-testid="signal-trace-node-${attr(pinnedCardSelection.node.node_name)}"]`
          : pinnedCardSelection.kind === "rule"
            ? `[data-testid="signal-rule-card-${attr(pinnedCardSelection.ruleName)}"]`
            : pinnedCardSelection.kind === "side"
              ? `[data-testid="signal-trace-node-${attr(pinnedCardSelection.nodeId)}"][data-side-node="true"][data-diagnosis-name="${attr(pinnedCardSelection.diagnosisName)}"]`
              : `[data-testid="signal-diagnosis-card-${attr(pinnedCardSelection.diagnosisName)}"]`;
    const target = document.querySelector(selector);
    if (target instanceof HTMLElement && typeof target.scrollIntoView === "function") {
      target.scrollIntoView({ block: "nearest" });
    }
  }, [expandedDiagnoses, expandedRules, expandedTraceNodeIds, pinnedCardSelection]);
  const expandedDiagnosisSet = useMemo(() => new Set(expandedDiagnoses), [expandedDiagnoses]);
  const expandedRuleSet = useMemo(() => new Set(expandedRules), [expandedRules]);
  const expandedTraceNodeSet = useMemo(() => new Set(expandedTraceNodeIds), [expandedTraceNodeIds]);

  const handleDiagnosisClick = onDiagnosisNameClick ?? onRuleNameClick;

  function selectOrClearPin(isPinned: boolean, select: () => void) {
    if (readOnly) {
      select();
      return;
    }
    if (isPinned) {
      onClearPinnedTrace();
      return;
    }
    select();
  }

  function flattenTraceNodeIds(
    nodes: ReturnType<typeof buildTraceTreesByRule>[string],
  ): string[] {
    return nodes.flatMap((node) => [node.id, ...flattenTraceNodeIds(node.children)]);
  }

  function collectUnfoldedIds() {
    const allDiagnosisNames = diagnosisGroups.map((group) => group.diagnosisName);
    const allRuleNames = ruleViews.map((rule) => rule.rule_name);
    const allNodeIds = allRuleNames.flatMap((ruleName) => flattenTraceNodeIds(traceTreesByRule[ruleName] ?? []));
    return { allDiagnosisNames, allRuleNames, allNodeIds };
  }

  function foldAll() {
    pinScrollModeRef.current = "top";
    setExpandedDiagnoses([]);
    setExpandedRules([]);
    setExpandedTraceNodeIds([]);
  }

  function unfoldAll() {
    pinScrollModeRef.current = "top";
    const { allDiagnosisNames, allRuleNames, allNodeIds } = collectUnfoldedIds();
    setExpandedDiagnoses(allDiagnosisNames);
    setExpandedRules(allRuleNames);
    setExpandedTraceNodeIds(allNodeIds);
  }

  function addUnique(current: string[], items: string[]): string[] {
    if (items.length === 0) {
      return current;
    }
    const next = new Set(current);
    let changed = false;
    for (const item of items) {
      if (!next.has(item)) {
        next.add(item);
        changed = true;
      }
    }
    return changed ? Array.from(next) : current;
  }

  function removeAll(current: string[], items: string[]): string[] {
    const drop = new Set(items);
    return current.filter((item) => !drop.has(item));
  }

  function toggleDiagnosisExpanded(diagnosisName: string, recursive = false) {
    pinScrollModeRef.current = "keep";
    const isExpanded = expandedDiagnosisSet.has(diagnosisName);
    const group = diagnosisGroups.find((item) => item.diagnosisName === diagnosisName);
    const ruleNames = group?.rules.map((rule) => rule.rule_name) ?? [];
    const childTraceIds = ruleNames.flatMap((ruleName) => flattenTraceNodeIds(traceTreesByRule[ruleName] ?? []));

    setExpandedDiagnoses((current) => (
      isExpanded
        ? current.filter((item) => item !== diagnosisName)
        : addUnique(current, [diagnosisName])
    ));

    if (!recursive) {
      return;
    }

    if (isExpanded) {
      setExpandedRules((current) => removeAll(current, ruleNames));
      setExpandedTraceNodeIds((current) => removeAll(current, childTraceIds));
      return;
    }

    setExpandedRules((current) => addUnique(current, ruleNames));
    setExpandedTraceNodeIds((current) => addUnique(current, childTraceIds));
  }

  function toggleRuleExpanded(ruleName: string, recursive = false) {
    pinScrollModeRef.current = "keep";
    const trees = traceTreesByRule[ruleName] ?? [];
    const descendantIds = flattenTraceNodeIds(trees);
    const isExpanded = expandedRuleSet.has(ruleName);

    setExpandedRules((current) => (
      isExpanded
        ? current.filter((item) => item !== ruleName)
        : addUnique(current, [ruleName])
    ));

    if (recursive) {
      if (isExpanded) {
        setExpandedTraceNodeIds((current) => removeAll(current, descendantIds));
      } else {
        setExpandedTraceNodeIds((current) => addUnique(current, descendantIds));
      }
      return;
    }

    setExpandedTraceNodeIds((current) => {
      const next = new Set(current);
      for (const tree of trees) {
        next.add(tree.id);
      }
      return Array.from(next);
    });
  }

  function toggleTraceNodeExpanded(
    treeNode: ReturnType<typeof buildTraceTreesByRule>[string][number],
    recursive = false,
  ) {
    pinScrollModeRef.current = "keep";
    const isExpanded = expandedTraceNodeSet.has(treeNode.id);
    const ids = recursive ? flattenTraceNodeIds([treeNode]) : [treeNode.id];

    setExpandedTraceNodeIds((current) => (
      isExpanded ? removeAll(current, ids) : addUnique(current, ids)
    ));
  }

  function extraNodesForGroup(group: { diagnosisName: string; rules: RuleVisualization[] }) {
    const shown = new Set<string>();
    for (const rule of group.rules) {
      walkTraceNames(traceTreesByRule[rule.rule_name] ?? [], shown);
    }
    const diagnosisNode = findGraphNodeByName(graph, group.diagnosisName);
    const ruleNodes = group.rules
      .map((rule) => findGraphNodeByName(graph, rule.rule_name))
      .filter((node): node is GraphNode => Boolean(node));
    const targetIds = [
      diagnosisNode?.id,
      ...ruleNodes.map((node) => node.id),
    ].filter((id): id is string => Boolean(id));
    for (const name of shown) {
      const node = findGraphNodeByName(graph, name);
      if (node) {
        targetIds.push(node.id);
      }
    }
    const qualifiers = collectQualifiersForTargets(graph, targetIds)
      .filter((node) => !nodeAlreadyShown(shown, node));
    const patients = collectPatientsFeedingRules(graph, ruleNodes.map((node) => node.id))
      .filter((node) => !nodeAlreadyShown(shown, node));
    return { patients, qualifiers };
  }

  function renderQualifierNotes(node: GraphNode | null, diagnosisName: string) {
    if (!node) {
      return null;
    }
    const notes = qualifierAgentNotes(diagnosisRanking, node, diagnosisName);
    if (!notes) {
      return null;
    }
    return (
      <>
        {notes.modified && diagnosisApplied === "reasoning" && <span className="signal-trace-chip">modified</span>}
        {notes.texts.map((text) => (
          <span key={text} className="signal-trace-chip">
            reasoning: <FoldableText text={text} />
          </span>
        ))}
      </>
    );
  }

  function renderSideGraphNode(node: GraphNode, diagnosisName: string) {
    const kind = canonicalNodeType(node.type);
    const isPatient = kind === "Patient";
    const isQualifier = kind === "Qualifier";
    const inactive = isLeftPanelCardInactive(kind, {}, reasoningAgent);
    const datatype = typeof node.attrs?.datatype === "string" ? node.attrs.datatype : null;
    const qualifierText = String(node.attrs?.text ?? node.attrs?.description ?? "").trim();
    const isPinned = pinnedCardSelection?.kind === "side"
      && pinnedCardSelection.nodeId === node.id
      && pinnedCardSelection.diagnosisName === diagnosisName;

    return (
      <li key={`side-${node.id}`} className="signal-trace-item" role="treeitem">
        <div className="signal-trace-row">
          <span className="signal-trace-toggle-placeholder" aria-hidden="true" />
          <button
            type="button"
            className={`signal-trace-node-button ${isPinned ? "is-pinned" : ""} ${inactive ? "is-inactive" : ""}`.trim()}
            data-testid={`signal-trace-node-${node.id}`}
            data-diagnosis-name={diagnosisName}
            data-node-kind={kind}
            data-side-node="true"
            data-node-inactive={inactive ? "true" : "false"}
            style={washStyle(kind, inactive)}
            onClick={() => selectOrClearPin(isPinned, () => onSideNodeClick?.(node.id, diagnosisName))}
            {...middleClickProps(() => onChildrenSearch?.(node.id))}
          >
            <span className="signal-trace-node-heading">
              <span className={cardNameClass(inactive)}>{node.label || node.id}</span>
              {inactive && <span className="signal-trace-inactive-label">(inactive)</span>}
            </span>
            {isPatient ? (
              <>
                {datatype && <span className="signal-trace-chip">datatype: {datatype}</span>}
                <span className="signal-trace-chip">value: unavailable</span>
              </>
            ) : isQualifier ? (
              <>
                {qualifierText && (
                  <span className="signal-trace-chip">
                    text: <FoldableText text={qualifierText} />
                  </span>
                )}
                {renderQualifierNotes(node, diagnosisName)}
              </>
            ) : null}
          </button>
        </div>
      </li>
    );
  }

  function renderTraceNode(
    ruleName: string,
    diagnosisName: string,
    treeNode: ReturnType<typeof buildTraceTreesByRule>[string][number],
    parent: SlotColorParent | null = null,
    ancestorAreaIds: string[] = [],
  ) {
    const hasChildren = treeNode.children.length > 0;
    const expanded = expandedTraceNodeSet.has(treeNode.id);
    const isPinned = pinnedCardSelection?.kind === "trace"
      && pinnedCardSelection.traceNodeId === treeNode.id
      && (pinnedCardSelection.diagnosisName === undefined || pinnedCardSelection.diagnosisName === diagnosisName);
    const formulaText = resolveNodeFormula(graph, treeNode.node.node_name, treeNode.node.formula);
    const presentation = resolveTracePresentation(treeNode.node);
    const leadText = presentation.lead;
    const ownSlots = alignHeartbeats(treeNode.node, {
      expectedCount: expectedBeatCount,
      intervals: heartbeatIntervals,
    });
    const slots = parent
      ? slotsColoredByParent(ownSlots, parent.slots, parent.coverUnmentioned)
      : ownSlots;
    const verdict = inheritedVerdict(ownSlots, slots);
    const usedBeatIdList = slots.length === 0
      ? undefined
      : slots.filter((slot) => slot.status === "used").map((slot) => slot.beatId);
    const hoverAreas = () => {
      if (verdict) {
        onTraceIndexesHover(treeNode.node, "areas", undefined, verdict);
      } else {
        onTraceIndexesHover(treeNode.node, "areas");
      }
    };
    const hoverIndexes = () => onTraceIndexesHover(treeNode.node, "indexes", usedBeatIdList);
    const showIndexList = isConcreteLead(leadText) && (
      presentation.showIndexes
      || slots.some((slot) => slot.sample != null)
    );
    const kind = leftPanelKind(graph, treeNode.node.node_name, treeNode.node.source);
    const isPatient = kind === "Patient";
    const isQualifier = kind === "Qualifier";
    const cardInactive = isLeftPanelCardInactive(kind, treeNode.node, reasoningAgent);
    const selection: PinnedTraceSelection = {
      kind: "trace",
      ruleName,
      traceNodeId: treeNode.id,
      node: treeNode.node,
      diagnosisName,
    };
    const showCardAreas = hasChildren || isScalarHeartRateNode(treeNode.node);
    const groupAreas = Boolean(formulaText) && presentation.showHeartbeats;
    const paintsCardAreas = showCardAreas && !groupAreas;
    const areasId = traceAreasGuideId(diagnosisName, treeNode.id);
    const indexesId = traceIndexesGuideId(diagnosisName, treeNode.id);
    const areasSelected = isGuideSelected(selectedGuideIds, areasId, "areas", ancestorAreaIds);
    const indexesSelected = isGuideSelected(selectedGuideIds, indexesId, "indexes", ancestorAreaIds);
    const toggleAreas = () => {
      const guide: StickyTraceGuide = {
        id: areasId,
        kind: "areas",
        ancestorAreaIds,
        node: treeNode.node,
        verdict,
      };
      onToggleTraceGuide?.(guide, releaseAreasFor(guide));
    };
    const toggleIndexes = () => {
      onToggleTraceGuide?.({
        id: indexesId,
        kind: "indexes",
        ancestorAreaIds,
        node: treeNode.node,
        usedBeatIds: usedBeatIdList,
      });
    };
    const enterCard = () => {
      onTraceNodeHover(selection);
      if (paintsCardAreas) {
        hoverAreas();
      }
    };
    const leaveCardGuides = () => {
      if (paintsCardAreas) {
        onTraceIndexesHoverEnd();
      }
      onTraceNodeHoverEnd();
    };
    const leaveChipGuides = paintsCardAreas ? hoverAreas : onTraceIndexesHoverEnd;
    const graphNode = findGraphNodeByName(graph, treeNode.node.node_name);
    const patientDatatype = (
      typeof graphNode?.attrs?.datatype === "string"
        ? graphNode.attrs.datatype
        : treeNode.node.datatype
    ) || null;
    const qualifierText = String(
      graphNode?.attrs?.text ?? graphNode?.attrs?.description ?? "",
    ).trim();
    const acceptance = (isPatient || (!isQualifier && !Array.isArray(treeNode.node.value)))
      ? subjectAcceptance(parent, treeNode.node)
      : null;
    const childParent: SlotColorParent = {
      slots,
      coverUnmentioned: parentCoversUnmentionedBeats(treeNode.node),
      formula: formulaText,
      components: treeNode.node.components,
    };
    const chipHover = !groupAreas;
    const valueList = Array.isArray(treeNode.node.value) ? (
      <BeatSlotChip
        label="value"
        mode="value"
        testId={`signal-trace-values-${treeNode.node.node_name}`}
        slots={slots}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    ) : (
      <ScalarGuideChip
        testId={`signal-trace-values-${treeNode.node.node_name}`}
        value={treeNode.node.value}
        indexes={presentation.indexes}
        status={acceptance?.[0] ?? null}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    );
    const heartbeatList = presentation.showHeartbeats ? (
      <BeatSlotChip
        label="heartbeats"
        mode="heartbeat"
        testId={`signal-trace-heartbeats-${treeNode.node.node_name}`}
        slots={slots}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    ) : null;
    const indexList = showIndexList ? (
      <BeatSlotChip
        label="indexes"
        mode="index"
        testId={`signal-trace-indexes-${treeNode.node.node_name}`}
        slots={slots}
        hoverTarget
        selected={indexesSelected}
        onToggle={toggleIndexes}
        onHover={hoverIndexes}
        onHoverEnd={leaveChipGuides}
      />
    ) : null;

    return (
      <li key={treeNode.id} className="signal-trace-item" role="treeitem" aria-expanded={hasChildren ? expanded : undefined}>
        <div className="signal-trace-row">
          {hasChildren ? (
            <button
              type="button"
              className="fold-toggle signal-trace-toggle"
              title="Shift+click to fold or unfold all nested children"
              onClick={(event) => toggleTraceNodeExpanded(treeNode, event.shiftKey)}
              aria-label={expanded ? `Collapse ${treeNode.node.node_name}` : `Expand ${treeNode.node.node_name}`}
            >
              <FoldTriangle expanded={expanded} />
            </button>
          ) : (
            <span className="signal-trace-toggle-placeholder" aria-hidden="true" />
          )}

          <button
            type="button"
            className={`signal-trace-node-button ${isPinned ? "is-pinned" : ""} ${cardInactive ? "is-inactive" : ""}`.trim()}
            data-testid={`signal-trace-node-${treeNode.node.node_name}`}
            data-diagnosis-name={diagnosisName}
            data-trace-node-id={treeNode.id}
            data-node-kind={kind}
            data-node-inactive={cardInactive ? "true" : "false"}
            style={washStyle(kind, cardInactive)}
            onMouseEnter={enterCard}
            onMouseLeave={(event) => {
              if (isNodeInside(event.currentTarget, event.relatedTarget)) {
                return;
              }
              leaveCardGuides();
            }}
            onFocus={enterCard}
            onBlur={leaveCardGuides}
            onClick={(event) => {
              if (isGuideChipEvent(event)) {
                return;
              }
              selectOrClearPin(isPinned, () => {
                onSelectedRuleNameChange(ruleName);
                if (!readOnly) {
                  onTraceNodePin(selection);
                }
              });
            }}
            {...middleClickProps(() => onChildrenSearch?.(treeNode.node.node_name))}
          >
            <span className="signal-trace-node-heading">
              <span className={cardNameClass(cardInactive)}>{treeNode.node.node_name}</span>
              {cardInactive && <span className="signal-trace-inactive-label">(inactive)</span>}
            </span>
            {isPatient ? (
              <>
                {patientDatatype && <span className="signal-trace-chip">datatype: {patientDatatype}</span>}
                {formulaText && (
                  <FormulaChip formula={formulaText} values={collectFormulaEnv(treeNode.node.components)} />
                )}
                <PatientValue node={treeNode.node} statuses={acceptance} />
                {renderPatientTraceMeta(graph, treeNode.node)}
              </>
            ) : isQualifier ? (
              <>
                {qualifierText && (
                  <span className="signal-trace-chip">
                    text: <FoldableText text={qualifierText} />
                  </span>
                )}
                {graphNode && renderQualifierNotes(graphNode, diagnosisName)}
              </>
            ) : (
              <>
                {isConcreteLead(leadText) && (
                  <span className="signal-trace-chip">lead: {leadText}</span>
                )}
                {formulaText && (
                  <FormulaChip formula={formulaText} values={collectFormulaEnv(treeNode.node.components)} />
                )}
                {groupAreas ? (
                  <AreasGuideFrame
                    grouped
                    testId={`signal-trace-areas-${treeNode.node.node_name}`}
                    selected={areasSelected}
                    onHover={hoverAreas}
                    onHoverEnd={onTraceIndexesHoverEnd}
                    onToggle={toggleAreas}
                  >
                    {valueList}
                    {heartbeatList}
                  </AreasGuideFrame>
                ) : valueList}
                {indexList}
                {groupAreas ? null : heartbeatList}
              </>
            )}
          </button>
        </div>

        {hasChildren && expanded && (
          <ul className="signal-trace-children" role="group">
            {treeNode.children.map((child) => renderTraceNode(
              ruleName,
              diagnosisName,
              child,
              childParent,
              [...ancestorAreaIds, areasId],
            ))}
          </ul>
        )}
      </li>
    );
  }

  function renderRuleUnderDiagnosis(rule: RuleVisualization, diagnosisName: string) {
    const ruleExpanded = expandedRuleSet.has(rule.rule_name);
    const trees = traceTreesByRule[rule.rule_name] ?? [];
    const isSelected = rule.rule_name === selectedRuleName;
    const isPinned = pinnedCardSelection?.kind === "rule"
      && pinnedCardSelection.ruleName === rule.rule_name
      && (pinnedCardSelection.diagnosisName === undefined || pinnedCardSelection.diagnosisName === diagnosisName);
    const isActive = isRuleSatisfied(rule);
    const formulaText = resolveNodeFormula(graph, rule.rule_name, rule.formula);
    const ruleNode = ruleAsTraceNode(rule);
    const presentation = resolveTracePresentation(ruleNode);
    const slots = alignHeartbeats(ruleNode, {
      expectedCount: expectedBeatCount,
      intervals: heartbeatIntervals,
    });
    const usedBeatIdList = slots.length === 0
      ? undefined
      : slots.filter((slot) => slot.status === "used").map((slot) => slot.beatId);
    const childParent: SlotColorParent = {
      slots,
      coverUnmentioned: parentCoversUnmentionedBeats(ruleNode),
      formula: formulaText,
      components: rule.triggered_symptoms ?? [],
    };
    const hoverAreas = () => onTraceIndexesHover(ruleNode, "areas");
    const hoverIndexes = () => onTraceIndexesHover(ruleNode, "indexes", usedBeatIdList);
    const hasRuleValue = rule.value !== undefined && rule.value !== null;
    const hasRuleBeats = (rule.beat_ids?.length ?? 0) > 0
      || ((rule.indexes?.points?.length ?? 0) > 0)
      || ((rule.indexes?.ranges?.length ?? 0) > 0);
    const beatScoped = (rule.beat_ids?.length ?? 0) > 0 || Array.isArray(rule.value);
    // A patient scalar covers the whole card. ECG children keep the card on the tracing.
    const recordingOnly = isRecordingScopedTree(ruleNode);
    const showRuleIndexes = isConcreteLead(presentation.lead) && (
      presentation.showIndexes
      || slots.some((slot) => slot.sample != null)
    );
    const showCardAreas = trees.length > 0 || hasRuleValue || hasRuleBeats;
    const showsRuleHeartbeats = beatScoped && (hasRuleValue || hasRuleBeats) && (
      presentation.showHeartbeats || (!showRuleIndexes && slots.some((slot) => slot.status !== "missing"))
    );
    const groupAreas = Boolean(formulaText) && hasRuleValue && showsRuleHeartbeats;
    const paintsCardAreas = !recordingOnly && showCardAreas && !groupAreas;
    const areasId = ruleAreasGuideId(diagnosisName, rule.rule_name);
    const indexesId = ruleIndexesGuideId(diagnosisName, rule.rule_name);
    const areasSelected = isGuideSelected(selectedGuideIds, areasId, "areas", []);
    const indexesSelected = isGuideSelected(selectedGuideIds, indexesId, "indexes", []);
    const toggleAreas = () => {
      const guide: StickyTraceGuide = {
        id: areasId,
        kind: "areas",
        ancestorAreaIds: [],
        node: ruleNode,
      };
      onToggleTraceGuide?.(guide, releaseAreasFor(guide));
    };
    const toggleIndexes = () => {
      onToggleTraceGuide?.({
        id: indexesId,
        kind: "indexes",
        ancestorAreaIds: [],
        node: ruleNode,
        usedBeatIds: usedBeatIdList,
      });
    };
    const enterCard = () => {
      onRuleHover?.(rule.rule_name);
      if (paintsCardAreas) {
        hoverAreas();
      }
    };
    const leaveCardGuides = () => {
      if (paintsCardAreas) {
        onTraceIndexesHoverEnd();
      }
      onTraceNodeHoverEnd();
    };
    const leaveChipGuides = paintsCardAreas ? hoverAreas : onTraceIndexesHoverEnd;
    const chipHover = !groupAreas && !recordingOnly;
    const valueList = !hasRuleValue ? null : Array.isArray(rule.value) ? (
      <BeatSlotChip
        label="value"
        mode="value"
        testId={`signal-trace-values-${rule.rule_name}`}
        slots={slots}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    ) : (
      <ScalarGuideChip
        testId={`signal-trace-values-${rule.rule_name}`}
        value={rule.value}
        indexes={presentation.indexes}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    );
    const heartbeatList = showsRuleHeartbeats ? (
      <BeatSlotChip
        label="heartbeats"
        mode="heartbeat"
        testId={`signal-trace-heartbeats-${rule.rule_name}`}
        slots={slots}
        hoverTarget={chipHover}
        selected={chipHover && areasSelected}
        onToggle={chipHover ? toggleAreas : undefined}
        onHover={chipHover ? hoverAreas : undefined}
        onHoverEnd={chipHover ? leaveChipGuides : undefined}
      />
    ) : null;
    const indexList = showRuleIndexes ? (
      <BeatSlotChip
        label="indexes"
        mode="index"
        testId={`signal-trace-indexes-${rule.rule_name}`}
        slots={slots}
        hoverTarget
        selected={indexesSelected}
        onToggle={toggleIndexes}
        onHover={hoverIndexes}
        onHoverEnd={leaveChipGuides}
      />
    ) : null;

    return (
      <li
        key={rule.rule_name}
        className={`signal-trace-item signal-rule-under-diagnosis ${isSelected ? "is-selected" : ""} ${isPinned ? "is-pinned" : ""} ${isActive ? "" : "is-inactive"}`.trim()}
        role="treeitem"
        aria-expanded={ruleExpanded}
      >
        <div className="signal-trace-row">
          <button
            type="button"
            className="fold-toggle signal-trace-toggle"
            title="Shift+click to fold or unfold all nested children"
            onClick={(event) => toggleRuleExpanded(rule.rule_name, event.shiftKey)}
            aria-label={ruleExpanded ? `Collapse ${graphNodeTitle(graph, rule.rule_name)}` : `Expand ${graphNodeTitle(graph, rule.rule_name)}`}
          >
            <FoldTriangle expanded={ruleExpanded} />
          </button>
          <button
            type="button"
            className={`signal-trace-node-button signal-rule-node-button ${isPinned ? "is-pinned" : ""} ${isActive ? "" : "is-inactive"}`.trim()}
            data-testid={`signal-rule-card-${rule.rule_name}`}
            data-diagnosis-name={diagnosisName}
            data-rule-active={isActive ? "true" : "false"}
            data-node-kind="Rule"
            style={washStyle("Rule", !isActive)}
            onMouseEnter={enterCard}
            onMouseLeave={(event) => {
              if (isNodeInside(event.currentTarget, event.relatedTarget)) {
                return;
              }
              leaveCardGuides();
            }}
            onFocus={enterCard}
            onBlur={leaveCardGuides}
            onClick={(event) => {
              if (isGuideChipEvent(event)) {
                return;
              }
              selectOrClearPin(isPinned, () => {
                onSelectedRuleNameChange(rule.rule_name);
                onRuleNameClick(rule.rule_name, diagnosisName);
              });
            }}
            {...middleClickProps(() => onChildrenSearch?.(rule.rule_name))}
          >
            <span className="signal-trace-node-heading">
              <span className={cardNameClass(!isActive)}>{graphNodeTitle(graph, rule.rule_name)}</span>
              {!isActive && <span className="signal-trace-inactive-label">(inactive)</span>}
            </span>
            {formulaText ? (
              <FormulaChip formula={formulaText} values={collectFormulaEnv(rule.triggered_symptoms)} />
            ) : null}
            {groupAreas ? (
              <AreasGuideFrame
                grouped
                testId={`signal-trace-areas-${rule.rule_name}`}
                selected={areasSelected}
                onHover={hoverAreas}
                onHoverEnd={onTraceIndexesHoverEnd}
                onToggle={toggleAreas}
              >
                {valueList}
                {heartbeatList}
              </AreasGuideFrame>
            ) : valueList}
            {indexList}
            {groupAreas ? null : heartbeatList}
          </button>
          {rule.modified ? (
            <button
              type="button"
              className="signal-agent-change-badge"
              data-testid={`signal-rule-changed-by-agent-${rule.rule_name}`}
              aria-label={`Changed by agent: ${graphNodeTitle(graph, rule.rule_name)}`}
              onClick={(event) => {
                event.stopPropagation();
                onOpenAgentChanges?.(rule.correction_entry_ids ?? []);
              }}
            >
              Changed by agent
            </button>
          ) : null}
        </div>

        {ruleExpanded && (
          trees.length === 0 ? (
            <p className="signal-trace-empty">Trace unavailable for this rule.</p>
          ) : (
            <ul className="signal-trace-children" role="group">
              {trees.map((treeNode) => renderTraceNode(
                rule.rule_name,
                diagnosisName,
                treeNode,
                childParent,
                [areasId],
              ))}
            </ul>
          )
        )}
      </li>
    );
  }

  return (
    <section
      ref={listRef}
      className="signal-rule-list"
      aria-label="Ordered diagnosis"
      data-read-only={readOnly ? "true" : undefined}
    >
      <div className="signal-rule-list-header signal-rule-list-header-stack">
        <h3>Ordered Diagnosis</h3>
        <div className="signal-open-actions">
          <span
            className={`signal-open-button-wrap${reasoningReady ? "" : " is-disabled"}`}
            title={reasoningReady ? "Run Diagnosis Reasoning on the rules in this stretch." : reasoningBlockedReason}
          >
            <button
              type="button"
              className="signal-open-button"
              onClick={onOpenDiagnosisReasoning}
              disabled={!reasoningReady}
              data-testid="open-diagnosis-reasoning"
            >
              Apply Diagnosis Reasoning
            </button>
          </span>
          <span
            className={`signal-open-button-wrap${!reasoningOverlayAvailable ? " is-disabled" : ""}`}
            title={
              reasoningOverlayAvailable
                ? "Inspect every diagnosis the reasoning agent changed"
                : "Run Diagnosis Reasoning first, then inspect its changes here"
            }
          >
            <button
              type="button"
              className="signal-open-button"
              onClick={onOpenAllReasoning}
              disabled={!reasoningOverlayAvailable}
              data-testid="open-diagnosis-viewer"
            >
              Open Diagnosis
            </button>
          </span>
        </div>
        <div className="signal-rule-list-actions">
          <button
            type="button"
            className="signal-rule-list-action"
            onClick={foldAll}
            disabled={diagnosisGroups.length === 0}
            data-testid="signal-diagnosis-fold-all"
          >
            Fold all
          </button>
          <button
            type="button"
            className="signal-rule-list-action"
            onClick={unfoldAll}
            disabled={diagnosisGroups.length === 0}
            data-testid="signal-diagnosis-unfold-all"
          >
            Unfold all
          </button>
          <span
            className={`signal-open-button-wrap${!correctionsEnabled ? " is-disabled" : ""}`}
            title={correctionsToggleTitle}
          >
            {!readOnly ? (
            <label className={`signal-corrections-toggle${!correctionsEnabled ? " is-disabled" : ""}`}>
              <button
                type="button"
                role="checkbox"
                className={`docs-mode-toggle ${correctionsChecked ? "is-right" : "is-left"}`}
                aria-checked={correctionsChecked}
                aria-label="Include agent corrections"
                aria-description={!correctionsEnabled ? correctionsUnavailableReason : undefined}
                disabled={!correctionsEnabled}
                data-testid="signal-diagnosis-math-reasoning-toggle"
                onClick={onToggleDiagnosisApplied}
              >
                <span className="docs-mode-toggle-knob" aria-hidden="true" />
              </button>
              Include agent corrections
            </label>
            ) : null}
          </span>
        </div>
      </div>
      {loading && diagnosisGroups.length === 0 && (
        <PaneLoadingBar label="Loading rule nodes" testId="rule-nodes-loading" compact />
      )}
      {!loading && kbStale && (
        <p>This knowledge base changed. Accept it again in Diagnose Patient.</p>
      )}
      {!loading && !kbStale && diagnosisGroups.length === 0 && <p>No diagnoses with rules for this signal.</p>}
      {diagnosisGroups.map((group, index) => {
        const diagnosisExpanded = expandedDiagnosisSet.has(group.diagnosisName);
        const hasSelectedRule = group.rules.some((rule) => rule.rule_name === selectedRuleName);
        const isPinned = pinnedCardSelection?.kind === "diagnosis"
          && pinnedCardSelection.diagnosisName === group.diagnosisName;
        const isScope = selectedDiagnosisName === group.diagnosisName;
        const rankingEntry = diagnosisRanking?.find((item) => item.name === group.diagnosisName);
        const isActive = isDiagnosisActive(group, diagnosisRanking);
        const extra = extraNodesForGroup(group);
        const hasExtra = extra.patients.length > 0 || extra.qualifiers.length > 0;
        const sessionVerdict = sessionVerdictById.get(group.diagnosisName);

        return (
          <article
            key={`diagnosis-${group.diagnosisName}-${index}`}
            className={`signal-rule-card ${hasSelectedRule ? "active" : ""} ${isPinned ? "is-pinned" : ""} ${isScope ? "is-scope" : ""} ${isActive ? "" : "is-inactive"}`.trim()}
            data-testid={`signal-diagnosis-card-${group.diagnosisName}`}
            data-diagnosis-name={group.diagnosisName}
            data-diagnosis-active={isActive ? "true" : "false"}
            data-node-kind="Diagnosis"
            onMouseLeave={(event) => {
              if (!isNodeInside(event.currentTarget, event.relatedTarget)) {
                onTraceNodeHoverEnd();
              }
            }}
          >
            <div className="signal-rule-card-header">
              <button
                type="button"
                className="fold-toggle signal-rule-card-toggle"
                title="Shift+click to fold or unfold all nested children"
                onClick={(event) => toggleDiagnosisExpanded(group.diagnosisName, event.shiftKey)}
                aria-expanded={diagnosisExpanded}
                aria-label={diagnosisExpanded ? "Collapse diagnosis" : "Expand diagnosis"}
              >
                <FoldTriangle expanded={diagnosisExpanded} />
              </button>
              <button
                type="button"
                className={`signal-rule-card-title ${isActive ? "" : "is-inactive"}`.trim()}
                data-node-kind="Diagnosis"
                style={washStyle("Diagnosis", !isActive)}
                onMouseEnter={() => onDiagnosisHover?.(group.diagnosisName)}
                onMouseLeave={(event) => {
                  if (isNodeInside(event.currentTarget, event.relatedTarget)) {
                    return;
                  }
                  onTraceNodeHoverEnd();
                }}
                onFocus={() => onDiagnosisHover?.(group.diagnosisName)}
                onClick={() => selectOrClearPin(isPinned, () => handleDiagnosisClick(group.diagnosisName))}
                {...middleClickProps(() => onChildrenSearch?.(group.diagnosisName))}
              >
                <span className="signal-trace-node-heading">
                  <span className={cardNameClass(!isActive)}>{graphNodeTitle(graph, group.diagnosisName)}</span>
                  {!isActive && <span className="signal-trace-inactive-label">(inactive)</span>}
                </span>
              </button>
              {rankingEntry?.modified && diagnosisApplied === "reasoning" ? (
                <button
                  type="button"
                  className="signal-open-button"
                  data-testid={`signal-motivation-${group.diagnosisName}`}
                  aria-label={`Open reasoning for ${group.diagnosisName}`}
                  onClick={() => onOpenMotivation?.(group.diagnosisName)}
                >
                  Open Reasoning
                </button>
              ) : null}
              {sessionVerdict ? (
                <>
                  <button
                    type="button"
                    className="motivation-link math-verdict-evidence"
                    data-testid={`math-verdict-evidence-${group.diagnosisName}`}
                    onClick={() => onSessionEvidenceClick?.(group.diagnosisName)}
                  >
                    Evidence
                  </button>
                  <ConfidenceLabel
                    block={{
                      type: "confidence",
                      node: group.diagnosisName,
                      value: sessionVerdict.confidence_value,
                    }}
                    showUnlabelledValue
                  />
                </>
              ) : null}
            </div>

            {diagnosisExpanded && (
              <div className="signal-rule-card-body">
                {group.rules.length === 0 && !hasExtra ? (
                  <p className="signal-trace-empty">No rules point to this diagnosis.</p>
                ) : (
                  <ul
                    className="signal-trace-tree"
                    role="tree"
                    aria-label={`Rules for ${group.diagnosisName}`}
                  >
                    {group.rules.map((rule) => renderRuleUnderDiagnosis(rule, group.diagnosisName))}
                    {extra.patients.map((node) => renderSideGraphNode(node, group.diagnosisName))}
                    {extra.qualifiers.map((node) => renderSideGraphNode(node, group.diagnosisName))}
                  </ul>
                )}
              </div>
            )}
          </article>
        );
      })}

      {pinnedCardSelection && !readOnly && (
        <button
          type="button"
          className="signal-clear-trace-button"
          onClick={onClearPinnedTrace}
        >
          Clear pinned trace highlight
        </button>
      )}
    </section>
  );
}

export const OrderedDiagnosisPanel = memo(OrderedDiagnosisPanelComponent);
