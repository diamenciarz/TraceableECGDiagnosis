import type { PatientEvidenceCardModel } from "../patient/patientEvidence";

export const MAPPING_UNKNOWN_LABEL = "Unknown, leave empty";
export const MAPPING_NEEDS_RERUN = "mapping needs re-running";
export const MAPPING_CONFLICT_PICK_HINT = "Pick a value for each conflict";

export type MappingReviewPick = {
  kind: "node";
  node_name?: string;
  value?: string | number | boolean | null;
  unknown?: boolean;
  candidate_id?: string;
  candidate_set_hash?: string;
  comment?: string;
  stale?: boolean;
  picked_at?: string;
  current_hash?: string;
};

export type MappingReviewCandidate = {
  candidate_id: string;
  value?: string | number | boolean | null;
  quotes: string[];
  spans: Array<{ doc_id: string; start: number; end: number }>;
  comment?: string;
  card?: PatientEvidenceCardModel;
};

export type MappingReviewNode = {
  kind: "node";
  section: "escalated" | "decided" | "resolved";
  node_name: string;
  label: string;
  datatype: "bool" | "number" | "enum" | string;
  allowed_values?: string[];
  candidate_set_hash: string;
  resolution_status: string;
  reason?: string;
  agent_choice?: string | number | boolean | null;
  candidates: MappingReviewCandidate[];
  card?: PatientEvidenceCardModel;
};

export type MappingReviewDocument = {
  document_id: string;
  document_name: string;
  text?: string;
};

export type MappingReviewPayload = {
  needs_rerun: boolean;
  message: string;
  state: string;
  accepted: boolean;
  stale: boolean;
  counts: { escalated: number; decided: number };
  escalated: MappingReviewNode[];
  decided: MappingReviewNode[];
  resolved: MappingReviewNode[];
  documents: MappingReviewDocument[];
  draft: MappingReviewPick[];
  picks: MappingReviewPick[];
  can_accept: boolean;
  error?: string;
};

export function pickForNode(picks: readonly MappingReviewPick[], nodeName: string): MappingReviewPick | undefined {
  return picks.find((row) => row.kind === "node" && row.node_name === nodeName);
}

function candidateValueKeys(candidates: readonly MappingReviewCandidate[]): string[] {
  const seen = new Set<string>();
  const keys: string[] = [];
  for (const item of candidates) {
    if (item.value === undefined || item.value === null) {
      continue;
    }
    const key = JSON.stringify(item.value);
    if (seen.has(key)) {
      continue;
    }
    seen.add(key);
    keys.push(key);
  }
  return keys;
}

export function isMappingConflictNode(node: MappingReviewNode): boolean {
  return candidateValueKeys(node.candidates).length >= 2;
}

export function conflictPickResolved(pick: MappingReviewPick | undefined): boolean {
  if (!pick || pick.stale) {
    return false;
  }
  return pick.unknown !== true && pick.value !== undefined && pick.value !== null;
}

export function unresolvedConflictNodes(
  nodes: readonly MappingReviewNode[],
  picks: readonly MappingReviewPick[],
): MappingReviewNode[] {
  return nodes.filter((node) => isMappingConflictNode(node) && !conflictPickResolved(pickForNode(picks, node.node_name)));
}

export function nodeSelectionComplete(nodes: readonly MappingReviewNode[], picks: readonly MappingReviewPick[]): boolean {
  return nodes.every((node) => {
    const pick = pickForNode(picks, node.node_name);
    if (!pick || pick.stale) {
      return false;
    }
    if (isMappingConflictNode(node)) {
      return conflictPickResolved(pick);
    }
    return pick.unknown === true || pick.value !== undefined;
  });
}

export function isNumericInput(raw: string): boolean {
  const text = raw.trim();
  if (!text) {
    return false;
  }
  return /^-?(?:\d+\.?\d*|\.\d+)$/.test(text);
}

export function parseNumericInput(raw: string): number | null {
  if (!isNumericInput(raw)) {
    return null;
  }
  const value = Number(raw.trim());
  return Number.isFinite(value) ? value : null;
}
