import type { BuilderCostPoint, BuilderSubagents } from "../../services/api";
import { WorkersPanel } from "../inspector/WorkersPanel";

export {
  CacheHitMarker,
  groupWorkersByTurn,
  workerStatusClass,
  WorkerCard,
  type FoldApi,
  type WorkerTurnGroup,
} from "../inspector/builderWorkers";

export function SubagentsPanel({
  subagents,
  costPoints,
  costKnown = false,
}: {
  subagents: BuilderSubagents | null | undefined;
  costPoints?: BuilderCostPoint[] | null;
  costKnown?: boolean;
}) {
  return (
    <WorkersPanel
      variant="builder"
      subagents={subagents}
      costPoints={costPoints}
      costKnown={costKnown}
    />
  );
}
