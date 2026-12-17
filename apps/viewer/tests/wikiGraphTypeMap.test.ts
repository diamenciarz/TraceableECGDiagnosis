import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";

import {
  GRAPH_TYPE_TO_WIKI,
  normalizeStoredWikiPageType,
  remapLegacyEntityTabId,
  wikiTypeForGraphNodeType,
} from "../src/components/wiki/wikiGraphTypeMap";

function findRepoRoot(start: string): string {
  let dir = start;
  for (let step = 0; step < 8; step += 1) {
    if (existsSync(path.join(dir, "pyproject.toml")) && existsSync(path.join(dir, "fixtures"))) {
      return dir;
    }
    dir = path.dirname(dir);
  }
  return path.resolve(start, "../../..");
}

const repoRoot = findRepoRoot(path.dirname(fileURLToPath(import.meta.url)));
const fixturePath = path.join(repoRoot, "fixtures/graph_type_to_wiki.json");
const fixture = JSON.parse(readFileSync(fixturePath, "utf8")) as Record<string, string>;

describe("wikiGraphTypeMap", () => {
  it("matches the shared graph_type_to_wiki fixture used by wiki_index.py", () => {
    expect(GRAPH_TYPE_TO_WIKI).toEqual(fixture);
    expect(wikiTypeForGraphNodeType("ECG")).toBe(fixture.ECG);
  });

  it("falls back to lowercasing unknown graph node types", () => {
    expect(wikiTypeForGraphNodeType("Custom")).toBe("custom");
  });

  it("normalizes legacy stored ecg tabs to feature", () => {
    expect(normalizeStoredWikiPageType("ecg")).toBe("feature");
    expect(normalizeStoredWikiPageType("diagnosis")).toBe("diagnosis");
    expect(remapLegacyEntityTabId("ecg:qrs_duration_lead_V1")).toBe("feature:qrs_duration_lead_V1");
  });
});
