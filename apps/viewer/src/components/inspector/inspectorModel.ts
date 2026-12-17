import type { BuilderCostPoint, BuilderRunStatus, BuilderSubagents, BuilderWorker } from "../../services/api";
import type { EvaluationPhaseCost } from "../../types";
import { rowCostUsd } from "../../utils/costRow";
import type {
  InspectorAgent,
  InspectorCall,
  InspectorPhase,
  InspectorRunTree,
  InspectorWorker,
} from "./inspectorTypes";

const EMPTY_TOKENS = { prompt: 0, completion: 0, cached: 0, total: 0 };

export function agentsFromTree(tree: InspectorRunTree | null): InspectorAgent[] {
  if (!tree) {
    return [];
  }
  return tree.phases.flatMap((phase) => phase.agents);
}

const BUILDER_STATUSES = new Set<BuilderWorker["status"]>([
  "queued",
  "running",
  "finished",
  "failed",
  "stopped",
]);

function builderStatus(status: string): BuilderWorker["status"] {
  return BUILDER_STATUSES.has(status as BuilderWorker["status"])
    ? (status as BuilderWorker["status"])
    : "finished";
}

export function builderSubagentsFromTree(tree: InspectorRunTree | null): BuilderSubagents | null {
  if (!tree || tree.kind !== "kb_build") {
    return null;
  }
  const workers = agentsFromTree(tree).filter((agent) => agent.parent_id);
  return {
    queue_count: workers.filter((agent) => agent.status === "queued").length,
    workers: workers.map((agent) => ({
      id: agent.agent_id,
      turn: agent.turns,
      checkpoint_index: 0,
      status: builderStatus(agent.status),
      queue_position: null,
      section_id: agent.section_id || undefined,
      role: agent.kind,
      parent_id: agent.parent_id,
      tool_calls: [],
      prompt_tokens: agent.tokens?.prompt ?? 0,
      completion_tokens: agent.tokens?.completion ?? 0,
      usd: agent.cost_usd,
    })),
    cache_hits: [],
  };
}

export function inspectorWorkersFromTree(tree: InspectorRunTree | null): InspectorWorker[] {
  return agentsFromTree(tree)
    .filter((agent) => agent.parent_id)
    .map((agent) => ({
      id: agent.agent_id,
      kind: agent.kind || "worker",
      parentId: agent.parent_id,
      status: agent.status,
      diagnosisId: agent.diagnosis_id,
      turns: agent.turns,
      callCount: agent.call_count,
      costUsd: agent.cost_usd,
      tokens: agent.tokens ?? EMPTY_TOKENS,
    }));
}

export function findAgent(tree: InspectorRunTree | null, agentId: string): InspectorAgent | null {
  if (!tree || !agentId) {
    return null;
  }
  for (const phase of tree.phases) {
    for (const agent of phase.agents) {
      if (agent.agent_id === agentId) {
        return agent;
      }
    }
  }
  return null;
}

const STAGE_NAMES = ["delineation", "mapping", "rules", "reasoning", "judge", "scores"] as const;

export function phaseCostFromTree(tree: InspectorRunTree | null): EvaluationPhaseCost | null {
  if (!tree) {
    return null;
  }
  const staged = tree.phases.filter((phase) =>
    STAGE_NAMES.includes(phase.phase_id as (typeof STAGE_NAMES)[number]),
  );
  if (staged.length === 0) {
    const phase = tree.phases[0];
    return {
      usd_known: tree.cost_usd != null,
      total: tree.cost_usd,
      kb_hash: tree.kb_hash ?? undefined,
      by_phase: {
        reasoning: {
          usd: phase?.cost_usd ?? tree.cost_usd,
          prompt_tokens: tree.tokens?.prompt ?? 0,
          completion_tokens: tree.tokens?.completion ?? 0,
          calls: tree.call_count,
          usd_known: (phase?.cost_usd ?? tree.cost_usd) != null,
        },
      },
    };
  }
  const by_phase: NonNullable<EvaluationPhaseCost["by_phase"]> = {};
  for (const phase of staged) {
    const name = phase.phase_id as keyof typeof by_phase;
    by_phase[name] = {
      usd: phase.cost_usd,
      prompt_tokens: phase.tokens?.prompt ?? 0,
      completion_tokens: phase.tokens?.completion ?? 0,
      calls: (phase.counts?.done ?? 0) + (phase.counts?.cache_hit ?? 0) + (phase.counts?.failed ?? 0),
      usd_known: phase.cost_usd != null,
    };
  }
  return {
    usd_known: tree.cost_usd != null,
    total: tree.cost_usd,
    kb_hash: tree.kb_hash ?? undefined,
    by_phase,
  };
}

function leadAgent(tree: InspectorRunTree): InspectorAgent | undefined {
  return tree.phases[0]?.agents.find((agent) => !agent.parent_id) ?? tree.phases[0]?.agents[0];
}

export function builderRunStatusFromTree(
  tree: InspectorRunTree | null,
  calls: InspectorCall[],
): BuilderRunStatus | null {
  if (!tree) {
    return null;
  }
  const lead = leadAgent(tree);
  const workers = (tree.phases[0]?.agents ?? []).filter((agent) => agent.agent_id !== lead?.agent_id);
  const leadUsd = lead?.cost_usd ?? null;
  const subUsd = workers.reduce<number | null>((sum, agent) => {
    if (agent.cost_usd == null) {
      return sum;
    }
    return (sum ?? 0) + agent.cost_usd;
  }, null);
  const points: BuilderCostPoint[] = calls.map((call, index) => ({
    turn: call.turn ?? index,
    checkpoint_index: 0,
    cost_usd: call.cost_usd,
    prompt_tokens: call.tokens?.prompt ?? 0,
    completion_tokens: call.tokens?.completion ?? 0,
    cached_tokens: call.tokens?.cached ?? 0,
    tool_names: call.tool ? [call.tool] : [],
    agent_id: call.agent_id,
    role: call.agent_id === lead?.agent_id ? "lead" : "worker",
    category: call.tool || "llm",
  }));
  if (points.length === 0) {
    for (const agent of tree.phases[0]?.agents ?? []) {
      points.push({
        turn: 0,
        checkpoint_index: 0,
        cost_usd: agent.cost_usd,
        prompt_tokens: agent.tokens?.prompt ?? 0,
        completion_tokens: agent.tokens?.completion ?? 0,
        cached_tokens: agent.tokens?.cached ?? 0,
        agent_id: agent.agent_id,
        role: agent.parent_id ? "worker" : "lead",
        category: agent.kind,
        tool_names: [agent.kind],
      });
    }
  }
  const known = tree.cost_usd != null || points.some((point) => rowCostUsd(point) != null);
  return {
    id: tree.run_id,
    status: tree.status,
    agent: tree.agent_version,
    progress: { note: tree.stop?.reason || tree.status },
    cost: {
      points,
      cost_known: known,
      total_usd: tree.cost_usd,
      prompt_tokens: tree.tokens?.prompt ?? 0,
      completion_tokens: tree.tokens?.completion ?? 0,
      cached_tokens: tree.tokens?.cached ?? 0,
      by_category: { reasoning: tree.cost_usd ?? 0 },
      tools: [],
      files: (tree.documents ?? []).map((doc) => ({ file_name: doc.path, usd: 0, percent: 0 })),
      lead_usd: leadUsd,
      subagents_usd: subUsd,
      lead_prompt_tokens: lead?.tokens?.prompt ?? 0,
      lead_completion_tokens: lead?.tokens?.completion ?? 0,
      subagents_prompt_tokens: workers.reduce((sum, agent) => sum + (agent.tokens?.prompt ?? 0), 0),
      subagents_completion_tokens: workers.reduce((sum, agent) => sum + (agent.tokens?.completion ?? 0), 0),
    },
    documents: [],
  };
}

export function stopLines(tree: InspectorRunTree | null): Array<{ scope: string; text: string }> {
  if (!tree) {
    return [];
  }
  const lines: Array<{ scope: string; text: string }> = [];
  if (tree.stop?.reason) {
    lines.push({ scope: `run ${tree.run_id}`, text: tree.stop.reason });
  }
  if (tree.error) {
    lines.push({ scope: `run ${tree.run_id}`, text: tree.error });
  }
  for (const phase of tree.phases as InspectorPhase[]) {
    if (phase.stop?.reason) {
      lines.push({ scope: `phase ${phase.phase_id}`, text: phase.stop.reason });
    }
    if (phase.error) {
      lines.push({ scope: `phase ${phase.phase_id}`, text: phase.error });
    }
  }
  return lines;
}
