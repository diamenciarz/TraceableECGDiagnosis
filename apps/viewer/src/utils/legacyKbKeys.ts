/** Stored names from before STA-215. Loaders still accept these. */

export const LEGACY_LLM_USE_CASE_IDS: Record<string, string> = {
  ontology_building: "kb_building",
  ontology_finding_check: "kb_finding_check",
};

export const LEGACY_UI_PREF_KEYS: Record<string, string> = {
  diagnose_ontology_ratio: "diagnose_kb_ratio",
};

export const LEGACY_EVAL_STALE_KEY = "ontology_stale";

export function migrateLlmUseCaseModels(
  models: Record<string, string> | null | undefined,
): Record<string, string> {
  const next: Record<string, string> = { ...(models ?? {}) };
  for (const [oldId, newId] of Object.entries(LEGACY_LLM_USE_CASE_IDS)) {
    const oldValue = next[oldId];
    if ((next[newId] == null || next[newId] === "") && typeof oldValue === "string") {
      next[newId] = oldValue;
    }
  }
  return next;
}

export function migrateLlmUseCaseId(id: string): string {
  return LEGACY_LLM_USE_CASE_IDS[id] ?? id;
}

export function evaluationKbStale(payload: {
  kb_stale?: boolean;
  ontology_stale?: boolean;
} | null | undefined): boolean {
  if (!payload) {
    return false;
  }
  return Boolean(payload.kb_stale ?? payload.ontology_stale);
}
