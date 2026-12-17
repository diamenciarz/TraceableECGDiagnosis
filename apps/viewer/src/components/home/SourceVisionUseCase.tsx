import { useEffect, useRef, useState } from "react";

import {
  fetchLlmVisionModels,
  type LlmCatalogModel,
  type LlmUseCase,
  type LlmVisionCatalog,
} from "../../services/api";
import { ModelCombobox, type ModelChoice } from "./ModelCombobox";

export const SOURCE_VISION_ID = "source_vision";

function perMillion(value: number | null | undefined): string {
  if (value == null) {
    return "—";
  }
  if (value === 0) {
    return "free";
  }
  return value < 0.01 ? `$${value.toFixed(4)}/M` : `$${value.toFixed(2)}/M`;
}

function perImage(value: number | null | undefined): string | null {
  if (value == null) {
    return null;
  }
  if (value === 0) {
    return "free";
  }
  return `$${value.toPrecision(2)}/image`;
}

export function visionPriceLine(model: LlmCatalogModel): string {
  const parts = [`in ${perMillion(model.pricing_prompt_per_million)}`, `out ${perMillion(model.pricing_completion_per_million)}`];
  const image = perImage(model.pricing_image_per_image);
  if (image) {
    parts.push(`image ${image}`);
  }
  return parts.join(" · ");
}

export function visionChoiceMeta(model: LlmCatalogModel): string {
  if (model.image_support === "unknown") {
    return "image support unknown";
  }
  const hasPrice = model.pricing_prompt_per_million != null
    || model.pricing_completion_per_million != null
    || model.pricing_image_per_image != null;
  if (!hasPrice) {
    return "accepts images";
  }
  return visionPriceLine(model);
}

function imageSupport(model: LlmCatalogModel): "yes" | "unknown" {
  if (model.image_support === "unknown") {
    return "unknown";
  }
  if (model.image_support === "yes") {
    return "yes";
  }
  const modalities = model.input_modalities ?? [];
  return modalities.some((item) => item.toLowerCase() === "image") ? "yes" : "unknown";
}

export function visionChoices(
  models: LlmCatalogModel[],
  favorites: string[],
  current: string,
  defaultModel: string,
): ModelChoice[] {
  const byId = new Map(models.map((item) => [item.id, item]));
  const out: ModelChoice[] = [
    {
      id: "",
      name: defaultModel ? `Default model (${defaultModel})` : "Default model",
      favorite: false,
      meta: "Uses the default model; pick a vision model if the default cannot read images.",
    },
  ];
  const seen = new Set<string>([""]);
  const push = (id: string, favorite: boolean) => {
    if (seen.has(id)) {
      return;
    }
    const row = byId.get(id);
    out.push({
      id,
      name: row?.name || id,
      favorite,
      meta: row ? visionChoiceMeta(row) : "not in the vision list",
    });
    seen.add(id);
  };
  const vision = models.filter((item) => imageSupport(item) === "yes");
  const unknown = models.filter((item) => imageSupport(item) === "unknown");
  const pushGroup = (group: LlmCatalogModel[]) => {
    const ids = new Set(group.map((item) => item.id));
    for (const id of favorites) {
      if (ids.has(id)) {
        push(id, true);
      }
    }
    if (current && ids.has(current)) {
      push(current, false);
    }
    for (const item of group) {
      push(item.id, false);
    }
  };
  if (current && !byId.has(current)) {
    push(current, false);
  }
  pushGroup(vision);
  pushGroup(unknown);
  return out;
}

function visionStatus(
  provider: "openrouter" | "local",
  loading: boolean,
  failed: boolean,
  models: LlmCatalogModel[],
  catalog: LlmVisionCatalog | null,
): string {
  if (provider === "openrouter") {
    if (loading) {
      return "Loading OpenRouter vision models…";
    }
    const offline = failed || (catalog?.offline ?? false);
    if (offline) {
      return models.length > 0
        ? `OpenRouter is unreachable; showing the cached list of ${models.length} vision models.`
        : "OpenRouter is unreachable, so the vision list is unavailable. Type a model id (empty = default).";
    }
    return `${models.length} OpenRouter models accept images.`;
  }
  if (loading) {
    return "Loading local models…";
  }
  if (failed) {
    return "The vision list is unavailable. Type a model id (empty = default).";
  }
  if (catalog?.offline) {
    return models.length > 0
      ? `The local server is unreachable; showing the cached list of ${models.length} models.`
      : "The local model list is unavailable. Type a model id (empty = default).";
  }
  if (models.length === 0) {
    return "This server returned no models. Type a model id (empty = default).";
  }
  const unknown = models.filter((item) => imageSupport(item) === "unknown").length;
  const known = models.length - unknown;
  if (unknown === 0) {
    return known === 1 ? "1 local model accepts images." : `${known} local models accept images.`;
  }
  if (known === 0) {
    return unknown === 1
      ? "1 local model listed; the server did not report image support."
      : `${unknown} local models listed; the server did not report image support.`;
  }
  const knownText = known === 1 ? "1 local model accepts images" : `${known} local models accept images`;
  const unknownText = unknown === 1 ? "1 more has unknown image support" : `${unknown} more have unknown image support`;
  return `${knownText}. ${unknownText}.`;
}

type Props = {
  useCase: LlmUseCase;
  current: string;
  defaultModel: string;
  favorites: string[];
  provider: "openrouter" | "local";
  /** Bumped after the provider is saved, so the list matches the saved server. */
  visionReload: number;
  onChange: (modelId: string) => void;
};

export function SourceVisionUseCase({
  useCase,
  current,
  defaultModel,
  favorites,
  provider,
  visionReload,
  onChange,
}: Props) {
  const [catalog, setCatalog] = useState<LlmVisionCatalog | null>(null);
  const [loading, setLoading] = useState(true);
  const [failed, setFailed] = useState(false);
  const [draft, setDraft] = useState(current);
  const requestSeq = useRef(0);
  const providerRef = useRef(provider);
  const seenProvider = useRef(provider);
  providerRef.current = provider;

  useEffect(() => {
    setDraft(current);
  }, [current]);

  async function load(refresh: boolean) {
    const seq = ++requestSeq.current;
    setLoading(true);
    try {
      const next = await fetchLlmVisionModels(refresh);
      if (seq !== requestSeq.current) {
        return;
      }
      if (next.provider && next.provider !== providerRef.current) {
        setCatalog(null);
        setFailed(true);
        return;
      }
      setCatalog(next);
      setFailed(false);
    } catch {
      if (seq !== requestSeq.current) {
        return;
      }
      setCatalog(null);
      setFailed(true);
    } finally {
      if (seq === requestSeq.current) {
        setLoading(false);
      }
    }
  }

  useEffect(() => {
    if (seenProvider.current === provider) {
      return;
    }
    seenProvider.current = provider;
    requestSeq.current += 1;
    setCatalog(null);
    setFailed(false);
    setLoading(true);
  }, [provider]);

  useEffect(() => {
    if (visionReload === 0) {
      return;
    }
    void load(false);
    // load closes over the latest provider; visionReload is the saved-settings signal.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [visionReload]);

  const models = catalog?.models ?? [];
  const offline = !loading && (failed || (catalog?.offline ?? false));
  const freeText = provider === "local"
    ? !loading && models.length === 0
    : offline && models.length === 0;
  const selected = models.find((item) => item.id === current) ?? null;
  const error = freeText ? catalog?.error : null;
  const unknownListed = models.some((item) => imageSupport(item) === "unknown");

  return (
    <article className="home-use-case" data-testid={`llm-use-case-${useCase.id}`}>
      <h4>{useCase.label}</h4>
      <p>{useCase.description}</p>
      {freeText ? (
        <label className="home-llm-field">
          Model id
          <input
            value={draft}
            placeholder={defaultModel ? `empty = default (${defaultModel})` : "empty = default model"}
            spellCheck={false}
            data-testid="llm-vision-model-input"
            onChange={(event) => setDraft(event.target.value)}
            onBlur={() => {
              if (draft.trim() !== current) {
                onChange(draft.trim());
              }
            }}
          />
        </label>
      ) : (
        <div className="home-llm-field">
          Model
          <ModelCombobox
            label={`${useCase.label} model`}
            value={current}
            options={visionChoices(models, favorites, current, defaultModel)}
            onChange={onChange}
          />
        </div>
      )}
      {selected ? (
        <p className="home-llm-note" data-testid="llm-vision-selected">
          <code>{selected.id}</code> · {visionChoiceMeta(selected)}
        </p>
      ) : null}
      <p className="home-llm-note" data-testid="llm-vision-status">
        {visionStatus(provider, loading, failed, models, catalog)}{" "}
        <button
          type="button"
          className="signal-open-button"
          data-testid="llm-vision-refresh"
          onClick={() => void load(true)}
          disabled={loading}
        >
          Refresh
        </button>
      </p>
      {provider === "local" && !freeText && unknownListed ? (
        <p className="home-llm-note" data-testid="llm-vision-unknown-note">
          Image support unknown means this server did not say whether the model accepts images.
          Those models can still be selected.
        </p>
      ) : null}
      {error ? (
        <aside className="home-llm-notice" role="alert" data-testid="llm-vision-error">
          {error.title ? <h4>{error.title}</h4> : null}
          {error.message ? <p>{error.message}</p> : null}
          {(error.steps ?? []).length > 0 ? (
            <ol>
              {(error.steps ?? []).map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          ) : null}
        </aside>
      ) : null}
    </article>
  );
}
