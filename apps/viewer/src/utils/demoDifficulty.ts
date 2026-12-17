/** User-only labels for ``ground_truth.demo_difficulty``. The agent never sees these. */
const DEMO_DIFFICULTY_BADGES: Record<string, string> = {
  most_suggestive: "Demo: most suggestive context",
  intermediate: "Demo: intermediate context",
  least_suggestive: "Demo: least suggestive context",
  baseline: "Demo: healthy baseline",
};

export function demoDifficultyBadge(
  labels: { ground_truth?: { demo_difficulty?: unknown } | null } | null | undefined,
): string | null {
  const value = labels?.ground_truth?.demo_difficulty;
  if (typeof value !== "string") {
    return null;
  }
  return DEMO_DIFFICULTY_BADGES[value] ?? null;
}
