export type InspectorTokens = {
  prompt: number;
  completion: number;
  cached: number;
  total: number;
};

export type InspectorDocumentRef = {
  kind: string;
  path: string;
  role: string;
};

export type InspectorStop = {
  reason: string;
  status: string;
};

export type InspectorCall = {
  call_id: string;
  turn: number | null;
  tool: string;
  arg_keys: string[];
  result_bytes: number | null;
  tokens: InspectorTokens;
  cost_usd: number | null;
  status: string;
  agent_id: string;
};

export type InspectorRunRef = {
  run_id: string;
  kind: string;
  role: string;
};

export type InspectorAgent = {
  agent_id: string;
  parent_id: string | null;
  kind: string;
  turns: number;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  call_count: number;
  diagnosis_id?: string | null;
  section_id?: string | null;
};

export type InspectorPhase = {
  phase_id: string;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  inputs: InspectorDocumentRef[];
  outputs: InspectorDocumentRef[];
  error: string | null;
  stop: InspectorStop | null;
  agent_count: number;
  agents: InspectorAgent[];
  counts?: Record<string, number>;
  child_runs?: InspectorRunRef[];
};

export type InspectorRunListItem = {
  run_id: string;
  kind: string;
  kb_hash: string | null;
  signal_id: string | null;
  setup_id: string | null;
  agent_version: string | null;
  dataset: string | null;
  path_kind: string | null;
  status: string;
  cost_usd: number | null;
  tokens: InspectorTokens;
  stop: InspectorStop | null;
  error: string | null;
  phase_count: number;
  agent_count: number;
  call_count: number;
  documents: InspectorDocumentRef[];
  source?: string;
  git?: { commit: string | null; dirty: boolean } | null;
  started_at?: string | null;
  ended_at?: string | null;
};

export type InspectorRunTree = InspectorRunListItem & {
  phases: InspectorPhase[];
};

export type InspectorCallsPage = {
  run_id: string;
  agent_id: string;
  offset: number;
  limit: number;
  total: number;
  calls: InspectorCall[];
};

export type InspectorWorker = {
  id: string;
  kind: string;
  parentId: string | null;
  status: string;
  diagnosisId?: string | null;
  turns: number;
  callCount: number;
  costUsd: number | null;
  tokens: InspectorTokens;
};

export const INSPECTOR_POLL_MS = 800;

export const INSPECTOR_PANEL_IDS = [
  "runs",
  "tree",
  "call",
  "cost",
  "workers",
  "errors",
] as const;

export type InspectorPanelId = (typeof INSPECTOR_PANEL_IDS)[number];

export const INSPECTOR_PANEL_TITLES: Record<InspectorPanelId, string> = {
  runs: "Runs",
  tree: "Tree",
  call: "Call",
  cost: "Cost",
  workers: "Workers",
  errors: "Errors",
};
