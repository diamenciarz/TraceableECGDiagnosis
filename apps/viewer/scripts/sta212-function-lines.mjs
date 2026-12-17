#!/usr/bin/env node
/** Map wikiTabs / caseSession / reasoningReportParse line → exported function (for STA-212 tables). */
import fs from "node:fs";
import path from "node:path";

const viewerRoot = path.resolve(import.meta.dirname, "..");
const targets = [
  { file: "src/components/wiki/wikiTabs.ts", label: "wikiTabs.ts" },
  { file: "src/utils/caseSession.ts", label: "caseSession.ts" },
  { file: "src/components/reasoning/reasoningReportParse.ts", label: "reasoningReportParse.ts" },
];

for (const { file, label } of targets) {
  const text = fs.readFileSync(path.join(viewerRoot, file), "utf8");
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
  console.log(`\n# ${label}`);
  for (const fn of fns) {
    console.log(`${fn.name}\t${fn.start}-${fn.end}`);
  }
}
