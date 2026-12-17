import { formatTokenCount } from "../utils/formatTokenCount";

function splitPrompt(prompt: number, cached: number, cacheWrite: number): {
  input: number;
  cached: number;
  cacheWrite: number;
} {
  const total = Math.max(0, prompt);
  const read = Math.min(Math.max(0, cached), total);
  const written = Math.min(Math.max(0, cacheWrite), total - read);
  return { input: total - read - written, cached: read, cacheWrite: written };
}

export function LlmUsageSummary({
  totalUsd,
  promptTokens,
  completionTokens,
  cachedTokens,
  cacheWriteTokens,
}: {
  totalUsd: number | null;
  promptTokens: number;
  completionTokens: number;
  cachedTokens?: number;
  cacheWriteTokens?: number;
}) {
  const split = cachedTokens != null || cacheWriteTokens != null;
  const parts = splitPrompt(promptTokens, cachedTokens ?? 0, cacheWriteTokens ?? 0);
  const input = split ? parts.input : promptTokens;
  return (
    <div className="llm-usage-summary">
      {totalUsd != null ? <strong>${totalUsd.toFixed(4)}</strong> : null}
      <div>
        <strong>{formatTokenCount(input)} input tokens</strong>
        {split ? <div>{formatTokenCount(parts.cached)} cached input tokens</div> : null}
        <div>
          {formatTokenCount(completionTokens)} {split ? "write tokens" : "output tokens"}
        </div>
        {split && parts.cacheWrite > 0 ? (
          <div>{formatTokenCount(parts.cacheWrite)} cache write tokens</div>
        ) : null}
      </div>
    </div>
  );
}
