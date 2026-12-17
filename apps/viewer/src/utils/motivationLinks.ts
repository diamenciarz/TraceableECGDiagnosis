export type MotivationCitation = {
  kind: string;
  id?: string;
  field?: string;
  value?: string;
  target?: string;
  span?: string;
  beats?: number[];
  values?: unknown[];
};

export type MotivationPart =
  | { kind: "text"; text: string }
  | { kind: "link"; text: string; citation: MotivationCitation };

export function parseMotivationLinks(
  text: string,
  citations: MotivationCitation[] | null | undefined,
): MotivationPart[] {
  const pool = [...(citations ?? [])];
  const parts: MotivationPart[] = [];
  const pattern = /\{([^{}]+)\}/g;
  let cursor = 0;
  let match: RegExpExecArray | null = pattern.exec(text);
  while (match) {
    if (match.index > cursor) {
      parts.push({ kind: "text", text: text.slice(cursor, match.index) });
    }
    const token = match[1] ?? "";
    const citation = takeCitation(pool, token, citations ?? []);
    if (citation) {
      parts.push({ kind: "link", text: token, citation });
    } else {
      parts.push({ kind: "text", text: match[0] });
    }
    cursor = match.index + match[0].length;
    match = pattern.exec(text);
  }
  if (cursor < text.length) {
    parts.push({ kind: "text", text: text.slice(cursor) });
  }
  return parts;
}

function takeCitation(
  unused: MotivationCitation[],
  token: string,
  all: MotivationCitation[],
): MotivationCitation | null {
  if (/^\d+$/.test(token)) {
    const indexed = all[Number(token)];
    if (indexed) {
      return indexed;
    }
  }
  const index = unused.findIndex((citation) => citationMatches(citation, token));
  if (index >= 0) {
    return unused.splice(index, 1)[0] ?? null;
  }
  return all.find((citation) => citationMatches(citation, token)) ?? null;
}

function citationMatches(citation: MotivationCitation, token: string): boolean {
  return token === citation.id || token === citation.field || token === String(citation.value ?? "");
}
