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

export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      "@shared-fixtures": path.join(repoRoot, "fixtures"),
    },
  },
  server: {
    fs: {
      allow: [repoRoot],
    },
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
      },
    },
  },
  test: {
    environment: "jsdom",
    setupFiles: "./tests/setup.ts",
    // Leftover Stryker sandboxes must not inflate `npm test`.
    exclude: [...configDefaults.exclude, "**/.stryker-tmp/**"],
  },
});
