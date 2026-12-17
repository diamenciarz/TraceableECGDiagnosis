import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const VIEWER_SRC_ROOT = join(process.cwd(), "src");

/** Stored names from before STA-215. Loaders still accept these. */
const ALLOWED_SUBSTRINGS = [
  "ontology_building",
  "ontology_finding_check",
  "ontology_stale",
  "diagnose_ontology_ratio",
] as const;

const ALLOWED_FILES = new Set(["utils/legacyKbKeys.ts"]);

function walkFiles(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) {
      out.push(...walkFiles(path));
      continue;
    }
    if (entry.isFile() && /\.(ts|tsx|css)$/.test(entry.name)) {
      out.push(path);
    }
  }
  return out;
}

function tokenAround(text: string, start: number, length: number): string {
  let left = start;
  while (left > 0 && /[A-Za-z0-9_]/.test(text[left - 1] ?? "")) {
    left -= 1;
  }
  let right = start + length;
  while (right < text.length && /[A-Za-z0-9_]/.test(text[right] ?? "")) {
    right += 1;
  }
  return text.slice(left, right);
}

describe("apps/viewer/src has no new user-visible ontology strings", () => {
  it("flags ontology outside the STA-215 compat-key allowlist", () => {
    expect(statSync(VIEWER_SRC_ROOT).isDirectory()).toBe(true);
    const failures: string[] = [];
    const pattern = /ontolog(?:y|ies)/gi;
    for (const file of walkFiles(VIEWER_SRC_ROOT)) {
      const rel = relative(VIEWER_SRC_ROOT, file).replaceAll("\\", "/");
      if (ALLOWED_FILES.has(rel)) {
        continue;
      }
      const text = readFileSync(file, "utf8");
      pattern.lastIndex = 0;
      let match = pattern.exec(text);
      while (match) {
        const token = tokenAround(text, match.index, match[0].length);
        if (ALLOWED_SUBSTRINGS.some((allowed) => token.includes(allowed))) {
          match = pattern.exec(text);
          continue;
        }
        const line = text.slice(0, match.index).split("\n").length;
        failures.push(`${rel}:${line} ${JSON.stringify(match[0])} in ${JSON.stringify(token)}`);
        match = pattern.exec(text);
      }
    }
    expect(failures, failures.join("\n")).toEqual([]);
  });
});
