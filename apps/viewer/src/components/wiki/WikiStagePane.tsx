import { cloneElement, isValidElement, type ReactElement, type ReactNode } from "react";

import { StageWaiting, wikiPanelStageWaitingTestId } from "./StageWaiting";
import { wikiPanelContentReady, wikiPanelRequiredStage, type WikiPanelKind } from "./wikiTabs";
import type { CaseStageRow } from "../../utils/caseSession";
import type { WikiEventBus } from "./wikiEventBus";
import type { WikiTarget } from "./wikiTabs";

type WikiPaneForwardProps = {
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
  wikiTarget?: WikiTarget | null;
  sessionId?: string;
  highlightMetrics?: readonly string[];
};

type WikiStagePaneProps = {
  panelKind: WikiPanelKind;
  stages?: Record<string, CaseStageRow>;
  onOpenMappingReview?: () => void;
  testId?: string;
  children: ReactNode;
  wikiEventBus?: WikiEventBus;
  wikiTabId?: string;
  onOpenTarget?: (target: WikiTarget) => void;
  wikiTarget?: WikiTarget | null;
  sessionId?: string;
  highlightMetrics?: readonly string[];
};

function forwardInjectedProps(
  node: ReactNode,
  props: WikiPaneForwardProps,
): ReactNode {
  if (!isValidElement(node) || typeof node.type === "string") {
    return node;
  }
  return cloneElement(node as ReactElement<typeof props>, props);
}

export function WikiStagePane({
  panelKind,
  stages,
  onOpenMappingReview,
  testId,
  children,
  wikiEventBus,
  wikiTabId,
  onOpenTarget,
  wikiTarget,
  sessionId,
  highlightMetrics,
}: WikiStagePaneProps) {
  if (stages && !wikiPanelContentReady(stages, panelKind)) {
    return (
      <StageWaiting
        panelKind={panelKind}
        requiredStage={wikiPanelRequiredStage(panelKind)}
        stages={stages}
        onOpenMappingReview={onOpenMappingReview}
        testId={testId ?? wikiPanelStageWaitingTestId(panelKind)}
      />
    );
  }
  return <>{forwardInjectedProps(children, { wikiEventBus, wikiTabId, onOpenTarget, wikiTarget, sessionId, highlightMetrics })}</>;
}
