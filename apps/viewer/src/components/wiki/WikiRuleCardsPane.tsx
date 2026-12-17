import { useEffect, useRef, type ReactNode } from "react";

import { OrderedDiagnosisPanel } from "../signal/OrderedDiagnosisPanel";
import type {
  DiagnosisRankingEntry,
  GraphResponse,
  PinnedCardSelection,
  PinnedTraceSelection,
  RuleVisualization,
  SignalLeadOverlay,
} from "../../types";
import { collectFormulaLeads } from "../../utils/diagnosisScope";
import { resolveGraphNodeIds } from "../../utils/signalGraphSelection";
import {
  isConcreteLead,
  type BeatVerdict,
  type StickyTraceGuide,
  type TraceGuideKind,
} from "../../utils/signalTrace";
import type { WikiEventBus } from "./wikiEventBus";
import { WIKI_RULE_CARDS_TAB_ID, type WikiTarget } from "./wikiTabs";
import type { MathVerdict } from "../../utils/caseSession";

type WikiRuleCardsPaneProps = {
  ruleViews: RuleVisualization[];
  selectedRuleName: string;
  onSelectedRuleNameChange: (ruleName: string) => void;
  pinnedCardSelection: PinnedCardSelection | null;
  pinnedTraceOverlays: SignalLeadOverlay[];
  hoverTraceOverlays: SignalLeadOverlay[];
  hoveredGraphNodeIds: ReadonlySet<string>;
  onTraceNodeHover: (selection: PinnedTraceSelection) => void;
  onTraceNodeHoverEnd: () => void;
  onTraceIndexesHover: (
    node: PinnedTraceSelection["node"],
    kind?: TraceGuideKind,
    usedBeatIds?: number[],
    verdict?: BeatVerdict | null,
  ) => void;
  onTraceIndexesHoverEnd: () => void;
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
  loadingRules?: boolean;
  diagnosisRanking?: DiagnosisRankingEntry[] | null;
  onOpenMotivation?: (diagnosisName: string) => void;
  onOpenDiagnosisReasoning?: () => void;
  reasoningReady?: boolean;
  reasoningBlockedReason?: string;
  kbStale?: boolean;
  onOpenAllReasoning?: () => void;
  reasoningOverlayAvailable?: boolean;
  diagnosisApplied?: "math" | "reasoning";
  onToggleDiagnosisApplied?: () => void;
  graph?: GraphResponse | null;
  reasoningAgent?: boolean;
  onSideNodeClick?: (nodeName: string, diagnosisName: string) => void;
  expectedBeatCount?: number;
  heartbeatIntervals?: Array<[number, number]>;
  diagnosisPanel?: ReactNode;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
  wikiTarget?: WikiTarget | null;
  readOnly?: boolean;
  sessionVerdicts?: MathVerdict[];
  onSessionEvidenceClick?: (diagnosisId: string) => void;
};

function nodeIdsForNames(graph: GraphResponse | null | undefined, names: string[]): string[] {
  return resolveGraphNodeIds(graph ?? null, names);
}

function pinHighlightNames(selection: PinnedCardSelection | null): string[] {
  if (!selection) {
    return [];
  }
  if (selection.kind === "rule") {
    return [selection.ruleName];
  }
  if (selection.kind === "diagnosis") {
    return [selection.diagnosisName];
  }
  if (selection.kind === "side") {
    return [selection.nodeId];
  }
  return [selection.node.node_name];
}

export function WikiRuleCardsPane({
  ruleViews,
  selectedRuleName,
  onSelectedRuleNameChange,
  pinnedCardSelection,
  pinnedTraceOverlays,
  hoverTraceOverlays,
  hoveredGraphNodeIds,
  onTraceNodeHover,
  onTraceNodeHoverEnd,
  onTraceIndexesHover,
  onTraceIndexesHoverEnd,
  selectedTraceGuideIds,
  onToggleTraceGuide,
  onTraceNodePin,
  onRuleNameClick,
  onRuleHover,
  onDiagnosisNameClick,
  onDiagnosisHover,
  onChildrenSearch,
  selectedDiagnosisName,
  onClearPinnedTrace,
  loadingRules = false,
  diagnosisRanking = null,
  onOpenMotivation,
  onOpenDiagnosisReasoning,
  reasoningReady = false,
  reasoningBlockedReason,
  kbStale = false,
  onOpenAllReasoning,
  reasoningOverlayAvailable = false,
  diagnosisApplied = "math",
  onToggleDiagnosisApplied,
  graph = null,
  reasoningAgent = false,
  onSideNodeClick,
  expectedBeatCount = 0,
  heartbeatIntervals = [],
  diagnosisPanel,
  wikiEventBus,
  wikiTabId = WIKI_RULE_CARDS_TAB_ID,
  onOpenTarget,
  readOnly = false,
  sessionVerdicts = [],
  onSessionEvidenceClick,
}: WikiRuleCardsPaneProps) {
  const focusTokenRef = useRef(0);
  const graphRef = useRef(graph);
  graphRef.current = graph;
  const ruleViewsRef = useRef(ruleViews);
  ruleViewsRef.current = ruleViews;

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    wikiEventBus.publish({
      topic: "card-hover",
      tabId: wikiTabId,
      overlays: hoverTraceOverlays,
      highlightedNodeIds: [...hoveredGraphNodeIds].sort(),
    });
    return undefined;
  }, [hoverTraceOverlays, hoveredGraphNodeIds, wikiEventBus, wikiTabId]);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    wikiEventBus.publish({
      topic: "card-pin",
      tabId: wikiTabId,
      overlays: pinnedTraceOverlays,
      selection: pinnedCardSelection,
      highlightedNodeIds: nodeIdsForNames(graph, pinHighlightNames(pinnedCardSelection)),
    });
    return undefined;
  }, [graph, pinnedCardSelection, pinnedTraceOverlays, wikiEventBus, wikiTabId]);

  useEffect(() => {
    if (!wikiEventBus) {
      return undefined;
    }
    return () => {
      wikiEventBus.closePublisher(wikiTabId);
    };
  }, [wikiEventBus, wikiTabId]);

  function publishGraphFocus(name: string) {
    const nodeId = nodeIdsForNames(graphRef.current, [name])[0];
    if (!wikiEventBus || !nodeId) {
      return;
    }
    focusTokenRef.current += 1;
    wikiEventBus.publish({
      topic: "graph-focus",
      tabId: wikiTabId,
      request: { id: nodeId, token: focusTokenRef.current },
    });
  }

  function publishScrollLead(lead: string | null | undefined) {
    if (!wikiEventBus || !isConcreteLead(lead)) {
      return;
    }
    wikiEventBus.publish({
      topic: "scroll-lead",
      tabId: wikiTabId,
      request: { lead, token: Date.now() },
    });
  }

  function handleRuleNameClick(ruleName: string, diagnosisName?: string) {
    onRuleNameClick(ruleName, diagnosisName);
    publishGraphFocus(ruleName);
    const rule = ruleViewsRef.current.find((item) => item.rule_name === ruleName) ?? null;
    const leads = collectFormulaLeads(rule ? [rule] : []);
    if (leads.length === 1) {
      publishScrollLead(leads[0]);
    }
  }

  function handleDiagnosisNameClick(diagnosisName: string) {
    onDiagnosisNameClick?.(diagnosisName);
    publishGraphFocus(diagnosisName);
  }

  function handleSideNodeClick(nodeName: string, diagnosisName: string) {
    onSideNodeClick?.(nodeName, diagnosisName);
    publishGraphFocus(nodeName);
  }

  function handleTraceNodePin(selection: PinnedTraceSelection) {
    onTraceNodePin(selection);
    publishGraphFocus(selection.node.node_name);
    publishScrollLead(selection.node.lead);
  }

  return (
    <aside className="left-panel wiki-rule-cards-pane" data-testid="wiki-rule-cards">
      <div className="left-panel-body">
        {diagnosisPanel}
        <OrderedDiagnosisPanel
          ruleViews={ruleViews}
          selectedRuleName={selectedRuleName}
          onSelectedRuleNameChange={onSelectedRuleNameChange}
          pinnedCardSelection={pinnedCardSelection}
          onTraceNodeHover={onTraceNodeHover}
          onTraceNodeHoverEnd={onTraceNodeHoverEnd}
          onTraceIndexesHover={onTraceIndexesHover}
          onTraceIndexesHoverEnd={onTraceIndexesHoverEnd}
          selectedTraceGuideIds={selectedTraceGuideIds}
          onToggleTraceGuide={onToggleTraceGuide}
          onTraceNodePin={handleTraceNodePin}
          onRuleNameClick={handleRuleNameClick}
          onRuleHover={onRuleHover}
          onDiagnosisNameClick={handleDiagnosisNameClick}
          onDiagnosisHover={onDiagnosisHover}
          onChildrenSearch={onChildrenSearch}
          selectedDiagnosisName={selectedDiagnosisName}
          onClearPinnedTrace={onClearPinnedTrace}
          loading={loadingRules}
          diagnosisRanking={diagnosisRanking}
          onOpenMotivation={onOpenMotivation}
          onOpenDiagnosisReasoning={onOpenDiagnosisReasoning}
          reasoningReady={reasoningReady}
          reasoningBlockedReason={reasoningBlockedReason}
          kbStale={kbStale}
          onOpenAllReasoning={onOpenAllReasoning}
          reasoningOverlayAvailable={reasoningOverlayAvailable}
          diagnosisApplied={diagnosisApplied}
          onToggleDiagnosisApplied={onToggleDiagnosisApplied}
          graph={graph}
          reasoningAgent={reasoningAgent}
          onSideNodeClick={handleSideNodeClick}
          expectedBeatCount={expectedBeatCount}
          heartbeatIntervals={heartbeatIntervals}
          onOpenAgentChanges={(entryIds) => {
            onOpenTarget?.({
              type: "agent_changes",
              id: "agent_changes",
              label: "Agent changes",
              entryIds: [...entryIds],
            });
          }}
          readOnly={readOnly}
          sessionVerdicts={sessionVerdicts}
          onSessionEvidenceClick={onSessionEvidenceClick}
        />
      </div>
    </aside>
  );
}
