import path from "node:path";
import { existsSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { configDefaults, defineConfig } from "vitest/config";
import react from "@vitejs/plugin-react";

function findRepoRoot(start: string): string {
  let dir = start;
  for (let step = 0; step < 8; step += 1) {
    if (existsSync(path.join(dir, "pyproject.toml")) && existsSync(path.join(dir, "fixtures"))) {
      return dir;
    }
    dir = path.dirname(dir);
  }
  return path.resolve(start, "../..");
}

const viewerRoot = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = findRepoRoot(viewerRoot);

/** Vitest config for `npm run test:mutate` only. Default `npm test` is unchanged. */
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@shared-fixtures": path.join(repoRoot, "fixtures"),
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: "./tests/setup.ts",
    exclude: [...configDefaults.exclude, "**/.stryker-tmp/**"],
    include: [
      "tests/reportLinks.test.ts",
      "tests/wikiIndex.test.ts",
      "tests/caseSessionLogic.test.ts",
      "tests/windowGeometry.test.ts",
      "tests/motivationLinks.test.ts",
      "tests/wikiTabs.test.ts",
      "tests/wikiDockLayout.test.ts",
      "tests/wikiGraphTab.test.ts",
      "tests/wikiGraphTypeMap.test.ts",
      "tests/reasoningReportParse.test.ts",
      "tests/citationGrammar.test.ts",
    ],
  },
});
