import { safeMarkdownHref } from "../../utils/markdownTokens";
import { MarkdownView } from "../MarkdownView";

const OPENROUTER_ORIGIN = "https://openrouter.ai";

/** Build the public OpenRouter model page URL from a catalog model id. */
export function openRouterModelPageHref(modelId: string): string | null {
  const trimmed = modelId.trim();
  if (!trimmed) {
    return null;
  }
  const path = trimmed.includes("/") && trimmed.includes(":")
    ? trimmed.slice(0, trimmed.lastIndexOf(":"))
    : trimmed;
  if (!path) {
    return null;
  }
  const segments = path.split("/").filter((segment) => segment.length > 0);
  if (segments.length === 0) {
    return null;
  }
  const encoded = segments.map((segment) => encodeURIComponent(segment)).join("/");
  return `${OPENROUTER_ORIGIN}/${encoded}`;
}

type OpenRouterCatalogLinkProps = {
  modelId: string;
  provider: "openrouter" | "local";
};

export function OpenRouterCatalogLink({ modelId, provider }: OpenRouterCatalogLinkProps) {
  if (provider !== "openrouter") {
    return null;
  }
  const href = openRouterModelPageHref(modelId);
  if (!href) {
    return null;
  }
  return (
    <p className="home-model-openrouter-link">
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        data-testid="llm-model-openrouter-link"
      >
        View on OpenRouter
      </a>
    </p>
  );
}

/** OpenRouter catalog links are external https URLs only. */
export function catalogModelLinkHref(raw: string): string | null {
  const href = safeMarkdownHref(raw);
  if (!href) {
    return null;
  }
  const lower = href.trim().toLowerCase();
  if (!lower.startsWith("http://") && !lower.startsWith("https://")) {
    return null;
  }
  return href;
}

type ModelCatalogDescriptionProps = {
  source: string;
};

export function ModelCatalogDescription({ source }: ModelCatalogDescriptionProps) {
  return (
    <MarkdownView
      source={source}
      className="home-model-description"
      testId="llm-model-description"
      linkHref={catalogModelLinkHref}
    />
  );
}
