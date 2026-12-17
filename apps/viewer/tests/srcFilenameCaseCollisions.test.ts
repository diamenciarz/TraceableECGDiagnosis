import { readdirSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import { describe, expect, it } from "vitest";

const VIEWER_SRC_ROOT = join(process.cwd(), "src");

const SOURCE_EXTENSIONS = [".tsx", ".ts", ".jsx", ".js"] as const;

/** Strip a single source extension, longest match first (`.tsx` before `.ts`). */
export function stripSourceExtension(filename: string): string {
  for (const ext of SOURCE_EXTENSIONS) {
    if (filename.endsWith(ext)) {
      return filename.slice(0, -ext.length);
    }
  }
  return filename;
}

/** Strip `.test` or `.spec` once after the extension has been removed. */
export function stripTestOrSpecSuffix(basename: string): string {
  for (const suffix of [".test", ".spec"] as const) {
    if (basename.endsWith(suffix)) {
      return basename.slice(0, -suffix.length);
    }
  }
  return basename;
}

/** Case-insensitive identity for sibling files (extension and test suffix stripped). */
export function sourceFileCollisionKey(filename: string): string {
  const withoutExt = stripSourceExtension(filename);
  const withoutTest = stripTestOrSpecSuffix(withoutExt);
  return withoutTest.toLowerCase();
}


function findCaseCollisionsUnderSrcRoot(srcRoot: string): string[] {
  const messages: string[] = [];

  function walk(dir: string): void {
    const entries = readdirSync(dir, { withFileTypes: true });
    const filesInDir = entries.filter((e) => e.isFile()).map((e) => e.name);
    const byKey = new Map<string, string[]>();
    for (const name of filesInDir) {
      if (!SOURCE_EXTENSIONS.some((ext) => name.endsWith(ext))) {
        continue;
      }
      const key = sourceFileCollisionKey(name);
      const group = byKey.get(key) ?? [];
      group.push(name);
      byKey.set(key, group);
    }
    for (const [key, names] of byKey) {
      if (names.length > 1) {
        const rel = relative(srcRoot, dir) || ".";
        messages.push(`${rel}: ${names.sort().join(" vs ")} (key "${key}")`);
      }
    }
    for (const entry of entries) {
      if (entry.isDirectory()) {
        walk(join(dir, entry.name));
      }
    }
  }

  walk(srcRoot);
  return messages.sort();
}

describe("apps/viewer/src filename case collisions", () => {
  it("has no case-insensitive basename collisions under apps/viewer/src", () => {
    expect(statSync(VIEWER_SRC_ROOT).isDirectory()).toBe(true);
    const collisions = findCaseCollisionsUnderSrcRoot(VIEWER_SRC_ROOT);
    expect(collisions, collisions.join("\n")).toEqual([]);
  });
});
