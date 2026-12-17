import { describe, expect, it } from "vitest";

import {
  evaluationKbStale,
  migrateLlmUseCaseId,
  migrateLlmUseCaseModels,
} from "../src/utils/legacyKbKeys";

describe("STA-215 legacy knowledge-base keys", () => {
  it("loads ontology_building into kb_building", () => {
    const migrated = migrateLlmUseCaseModels({
      ontology_building: "anthropic/claude-sonnet-4",
      source_extraction: "openai/gpt-4",
    });
    expect(migrated.kb_building).toBe("anthropic/claude-sonnet-4");
    expect(migrateLlmUseCaseId("ontology_building")).toBe("kb_building");
  });

  it("loads ontology_finding_check into kb_finding_check", () => {
    const migrated = migrateLlmUseCaseModels({
      ontology_finding_check: "openai/cheap",
    });
    expect(migrated.kb_finding_check).toBe("openai/cheap");
    expect(migrateLlmUseCaseId("ontology_finding_check")).toBe("kb_finding_check");
  });

  it("prefers an already-saved new use-case id", () => {
    const migrated = migrateLlmUseCaseModels({
      ontology_building: "old/model",
      kb_building: "new/model",
    });
    expect(migrated.kb_building).toBe("new/model");
  });

  it("loads ontology_stale into kb_stale", () => {
    expect(evaluationKbStale({ ontology_stale: true })).toBe(true);
    expect(evaluationKbStale({ kb_stale: true })).toBe(true);
    expect(evaluationKbStale({ ontology_stale: false, kb_stale: true })).toBe(true);
    expect(evaluationKbStale({ ontology_stale: true, kb_stale: false })).toBe(false);
    expect(evaluationKbStale({})).toBe(false);
  });
});
