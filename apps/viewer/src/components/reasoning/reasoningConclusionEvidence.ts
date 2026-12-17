/** Parse code-built conclusion evidence fold lines like `[E47: rule x; feature:...@2,9:V1]`. */

export type ConclusionEvidenceBullet = {
  text: string;
  featureRef?: { id: string; label: string; beats?: string; lead?: string };
  ruleRef?: { id: string; label: string };
  docRef?: { id: string; label: string };
  quoteRef?: { id: string; label: string };
};

export type ParsedConclusionEvidenceLine = {
  evidenceId: string;
  bullets: ConclusionEvidenceBullet[];
  raw: string;
};

const LINE_RE = /^\[(E\d+):\s*(.*)\]$/s;
const FEATURE_PART_RE = /^([^:@]+)(?::@([^,]+(?:,[^:]*)?):([^;]+))?$/;

function humanizeToken(id: string): string {
  return id.replace(/_/g, " ");
}

function parseBulletPart(part: string): ConclusionEvidenceBullet {
  const text = part.trim();
  if (!text) {
    return { text: "" };
  }
  if (text.startsWith("quote ")) {
    const id = text.slice("quote ".length).trim();
    return { text, quoteRef: { id, label: id } };
  }
  if (text.startsWith("quote:")) {
    const id = text.slice("quote:".length).split(":", 1)[0].trim();
    return { text, quoteRef: { id, label: id } };
  }
  if (text.startsWith("doc:")) {
    const id = text.slice("doc:".length).trim();
    return { text, docRef: { id, label: id } };
  }
  const featureMatch = text.match(FEATURE_PART_RE);
  if (featureMatch && text.includes("@")) {
    const id = featureMatch[1].trim();
    const beats = featureMatch[2]?.trim();
    const lead = featureMatch[3]?.trim();
    const label = humanizeToken(id);
    const beatLabel = beats ? `beats ${beats}` : "";
    const leadLabel = lead ? `lead ${lead}` : "";
    const pretty = [label, beatLabel, leadLabel].filter(Boolean).join(", ");
    return {
      text: pretty || text,
      featureRef: { id, label, beats, lead },
    };
  }
  const ruleOn = text.match(/^(\S+)\s+(fired|not_fired|true|false|unknown)\s+on\s+(.+)$/i);
  if (ruleOn) {
    const id = ruleOn[1];
    return {
      text: `${humanizeToken(id)} ${ruleOn[2].replace(/_/g, " ")} on ${ruleOn[3]}`,
      ruleRef: { id, label: humanizeToken(id) },
    };
  }
  if (text.includes(" cut-off ")) {
    return { text };
  }
  return { text };
}

export function parseConclusionEvidenceLine(line: string): ParsedConclusionEvidenceLine | null {
  const trimmed = line.trim();
  const match = trimmed.match(LINE_RE);
  if (!match) {
    return null;
  }
  const evidenceId = match[1];
  const summary = match[2].trim();
  const parts = summary.split(/\s*;\s*/).filter(Boolean);
  return {
    evidenceId,
    bullets: parts.map(parseBulletPart),
    raw: trimmed,
  };
}

export function parseConclusionEvidenceBody(body: string): ParsedConclusionEvidenceLine[] {
  return String(body || "")
    .split("\n")
    .map((line) => parseConclusionEvidenceLine(line))
    .filter((row): row is ParsedConclusionEvidenceLine => row != null);
}
