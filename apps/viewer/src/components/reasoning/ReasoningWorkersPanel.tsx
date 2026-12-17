import type { Ref } from "react";

import { WorkersPanel } from "../inspector/WorkersPanel";
import type { ReasoningWorkerIndex } from "../../utils/reasoningWorkers";
import type { ReasoningWorkersPanelHandle } from "../inspector/reasoningWorkers";

export { ReasoningLeadWorkerExtras } from "../inspector/reasoningWorkers";
export type { ReasoningWorkersPanelHandle } from "../inspector/reasoningWorkers";

export function ReasoningWorkersPanel({
  index,
  highlightWorkerId = "",
  panelRef,
}: {
  index: ReasoningWorkerIndex | null;
  highlightWorkerId?: string;
  panelRef?: Ref<ReasoningWorkersPanelHandle>;
}) {
  return (
    <WorkersPanel
      variant="reasoning"
      index={index}
      highlightWorkerId={highlightWorkerId}
      panelRef={panelRef}
    />
  );
}
