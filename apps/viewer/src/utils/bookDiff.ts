export type DiffChunk = {
  value: string;
  added?: boolean;
  removed?: boolean;
};

function tokenize(text: string): string[] {
  return text.split(/(\s+)/).filter((part) => part.length > 0);
}

function lcsBacktrack(left: string[], right: string[]): Array<[number, number]> {
  const n = left.length;
  const m = right.length;
  const dp: number[][] = Array.from({ length: n + 1 }, () => Array(m + 1).fill(0));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      dp[i][j] = left[i] === right[j] ? dp[i + 1][j + 1] + 1 : Math.max(dp[i + 1][j], dp[i][j + 1]);
    }
  }
  const pairs: Array<[number, number]> = [];
  let i = 0;
  let j = 0;
  while (i < n && j < m) {
    if (left[i] === right[j]) {
      pairs.push([i, j]);
      i += 1;
      j += 1;
    } else if (dp[i + 1][j] >= dp[i][j + 1]) {
      i += 1;
    } else {
      j += 1;
    }
  }
  return pairs;
}

function pushChunk(chunks: DiffChunk[], value: string, kind: "equal" | "added" | "removed"): void {
  if (!value) {
    return;
  }
  const last = chunks[chunks.length - 1];
  const added = kind === "added";
  const removed = kind === "removed";
  if (last && Boolean(last.added) === added && Boolean(last.removed) === removed) {
    last.value += value;
    return;
  }
  chunks.push({
    value,
    ...(added ? { added: true } : {}),
    ...(removed ? { removed: true } : {}),
  });
}

export function splitDiffSides(leftText: string, rightText: string): { left: DiffChunk[]; right: DiffChunk[] } {
  const leftTokens = tokenize(leftText);
  const rightTokens = tokenize(rightText);
  const matches = lcsBacktrack(leftTokens, rightTokens);
  const left: DiffChunk[] = [];
  const right: DiffChunk[] = [];
  let li = 0;
  let ri = 0;
  for (const [matchLeft, matchRight] of matches) {
    while (li < matchLeft) {
      pushChunk(left, leftTokens[li], "removed");
      li += 1;
    }
    while (ri < matchRight) {
      pushChunk(right, rightTokens[ri], "added");
      ri += 1;
    }
    pushChunk(left, leftTokens[li], "equal");
    pushChunk(right, rightTokens[ri], "equal");
    li += 1;
    ri += 1;
  }
  while (li < leftTokens.length) {
    pushChunk(left, leftTokens[li], "removed");
    li += 1;
  }
  while (ri < rightTokens.length) {
    pushChunk(right, rightTokens[ri], "added");
    ri += 1;
  }
  return { left, right };
}

export type DiffCharCounts = {
  added: number;
  removed: number;
};

export function emptyDiffCounts(): DiffCharCounts {
  return { added: 0, removed: 0 };
}

export function countDiffChars(leftText: string, rightText: string): DiffCharCounts {
  if (leftText === rightText) {
    return emptyDiffCounts();
  }
  const { left, right } = splitDiffSides(leftText, rightText);
  let removed = 0;
  let added = 0;
  for (const chunk of left) {
    if (chunk.removed) {
      removed += chunk.value.length;
    }
  }
  for (const chunk of right) {
    if (chunk.added) {
      added += chunk.value.length;
    }
  }
  return { added, removed };
}

export function buildSectionDiff(
  leftText: string | null | undefined,
  rightText: string | null | undefined,
): { added: number; removed: number; left_chunks: DiffChunk[]; right_chunks: DiffChunk[] } {
  const left = leftText ?? "";
  const right = rightText ?? "";
  if (!left && !right) {
    return { added: 0, removed: 0, left_chunks: [], right_chunks: [] };
  }
  if (left === right) {
    const chunks = left ? [{ value: left }] : [];
    return { added: 0, removed: 0, left_chunks: chunks, right_chunks: chunks };
  }
  const sides = splitDiffSides(left, right);
  let removed = 0;
  let added = 0;
  for (const chunk of sides.left) {
    if (chunk.removed) {
      removed += chunk.value.length;
    }
  }
  for (const chunk of sides.right) {
    if (chunk.added) {
      added += chunk.value.length;
    }
  }
  return {
    added,
    removed,
    left_chunks: sides.left,
    right_chunks: sides.right,
  };
}

export function countContentDiff(leftText: string | null | undefined, rightText: string | null | undefined): DiffCharCounts {
  const left = leftText ?? "";
  const right = rightText ?? "";
  if (!left && !right) {
    return emptyDiffCounts();
  }
  if (!left) {
    return { added: right.length, removed: 0 };
  }
  if (!right) {
    return { added: 0, removed: left.length };
  }
  return countDiffChars(left, right);
}

export function defaultComparePair(versions: string[]): { left: string; right: string } | null {
  const unique = versions.filter(Boolean);
  if (unique.length < 2) {
    return null;
  }
  return { left: unique[unique.length - 2], right: unique[unique.length - 1] };
}

export function defaultCompareTarget(base: string, versions: string[]): string | null {
  const others = versions.filter((version) => version && version !== base);
  if (!others.length) {
    return null;
  }
  const baseIndex = versions.indexOf(base);
  if (baseIndex > 0) {
    return versions[baseIndex - 1];
  }
  return others[others.length - 1];
}

export function comparePairFromBase(
  base: string,
  versions: string[],
): { left: string; right: string } | null {
  const target = defaultCompareTarget(base, versions);
  if (!base || !target) {
    return null;
  }
  return { left: target, right: base };
}

export function canCompare(left: string, right: string): boolean {
  return Boolean(left) && Boolean(right) && left !== right;
}
