import { useEffect, useRef, useState } from "react";

import { fetchLlmModels, fetchLlmSettings } from "../services/api";
import {
  contextTickIndex,
  contextTokenTicks,
  parseContextTokens,
} from "../utils/uiPreferences";
import { formatContextTokensLabel } from "../utils/turnContext";

export function useLlmUseCaseContextLength(useCase: string, open: boolean): number | null {
  const [length, setLength] = useState<number | null>(null);
  useEffect(() => {
    if (!open) {
      return undefined;
    }
    let cancelled = false;
    void (async () => {
      try {
        const settings = await fetchLlmSettings();
        if (cancelled) {
          return;
        }
        const modelId = (settings.models?.[useCase] || settings.default_model || "").trim();
        if (!modelId) {
          setLength(null);
          return;
        }
        const catalog = await fetchLlmModels({
          provider: settings.provider,
          base_url: settings.provider === "local" ? settings.local_base : settings.openrouter_base,
          api_key: settings.provider === "local" ? settings.local_api_key : undefined,
        });
        if (cancelled) {
          return;
        }
        const row = catalog.models.find((item) => item.id === modelId);
        const value = row?.context_length;
        setLength(typeof value === "number" && value > 0 ? value : null);
      } catch {
        if (!cancelled) {
          setLength(null);
        }
      }
    })();
    return () => {
      cancelled = true;
    };
  }, [open, useCase]);
  return length;
}

type ContextTokensFieldProps = {
  value: number | null;
  modelContextLength: number | null;
  onChange?: (next: number | null) => void;
  title: string;
  testId: string;
  labelTestId: string;
};

export function ContextTokensField({
  value,
  modelContextLength,
  onChange,
  title,
  testId,
  labelTestId,
}: ContextTokensFieldProps) {
  const ticks = contextTokenTicks(modelContextLength);
  const stored = parseContextTokens(value);
  const selected = contextTickIndex(ticks, stored);
  const [draft, setDraft] = useState(selected);
  const dragging = useRef(false);
  const committed = useRef(selected);
  const onChangeRef = useRef(onChange);
  onChangeRef.current = onChange;
  useEffect(() => {
    if (!dragging.current) {
      setDraft(selected);
      committed.current = selected;
    }
  }, [selected]);
  function commit(nextRaw: number) {
    const next = Number.isFinite(nextRaw)
      ? Math.min(ticks.length - 1, Math.max(0, Math.round(nextRaw)))
      : selected;
    dragging.current = false;
    setDraft(next);
    if (next === committed.current) {
      return;
    }
    committed.current = next;
    const tokens = next >= ticks.length - 1 ? null : ticks[next];
    onChangeRef.current?.(tokens);
  }
  if (ticks.length === 0) {
    return null;
  }
  const thumb = ticks[Math.min(draft, ticks.length - 1)] ?? ticks[ticks.length - 1];
  const full = thumb === ticks[ticks.length - 1];
  const label = formatContextTokensLabel(thumb, full);
  return (
    <label
      className="kb-builder-field is-inline builder-context-limit"
      title={title}
    >
      Max context
      <input
        type="range"
        min={0}
        max={ticks.length - 1}
        step={1}
        value={draft}
        data-testid={testId}
        aria-valuemin={0}
        aria-valuemax={ticks.length - 1}
        aria-valuenow={draft}
        aria-valuetext={label}
        onPointerDown={() => {
          dragging.current = true;
        }}
        onChange={(event) => setDraft(Number(event.target.value))}
        onPointerUp={(event) => commit(Number(event.currentTarget.value))}
        onKeyUp={(event) => commit(Number(event.currentTarget.value))}
        onBlur={(event) => commit(Number(event.currentTarget.value))}
      />
      <span className="builder-context-eighths" data-testid={labelTestId}>
        {label}
      </span>
    </label>
  );
}
