#!/usr/bin/env node
import fs from "node:fs";
import path from "node:path";

const reportPath = process.argv[2];
const viewerRoot = path.resolve(import.meta.dirname, "..");
if (!reportPath) {
  console.error("Usage: node sta212-per-function.mjs <stryker.json>");
  process.exit(1);
}

const report = JSON.parse(fs.readFileSync(reportPath, "utf8"));
const sources = [
  "src/components/wiki/wikiTabs.ts",
  "src/utils/caseSession.ts",
  "src/components/reasoning/reasoningReportParse.ts",
];

function functionsFor(fileRel) {
  const text = fs.readFileSync(path.join(viewerRoot, fileRel), "utf8");
  const lines = text.split("\n");
  const fns = [];
  for (let i = 0; i < lines.length; i += 1) {
    const m = lines[i].match(/^export function (\w+)/);
    if (m) {
      fns.push({ name: m[1], start: i + 1 });
    }
  }
  for (let i = 0; i < fns.length; i += 1) {
    fns[i].end = (fns[i + 1]?.start ?? lines.length + 1) - 1;
  }
  return fns;
}

function fnAt(fns, line) {
  return fns.find((fn) => line >= fn.start && line <= fn.end)?.name ?? "(module)";
}

for (const rel of sources) {
  const base = path.basename(rel);
  const fns = functionsFor(rel);
  const fileReport = Object.entries(report.files).find(([k]) => k.endsWith(base))?.[1];
  if (!fileReport) {
    console.log(base, "missing");
    continue;
  }
  const stats = {};
  for (const m of fileReport.mutants ?? []) {
    const line = m.location?.start?.line ?? 0;
    const name = fnAt(fns, line);
    if (!stats[name]) {
      stats[name] = { Killed: 0, Survived: 0, NoCoverage: 0, Timeout: 0, Ignored: 0 };
    }
    if (stats[name][m.status] !== undefined) {
      stats[name][m.status] += 1;
    }
  }
  console.log(`\n## ${base}`);
  console.log("| Function | Killed | Survived | NoCoverage |");
  console.log("| --- | --- | --- | --- |");
  for (const [name, row] of Object.entries(stats).sort((a, b) => a[0].localeCompare(b[0]))) {
    if (row.Survived || row.NoCoverage || row.Killed) {
      console.log(`| ${name} | ${row.Killed} | ${row.Survived} | ${row.NoCoverage} |`);
    }
  }
}
