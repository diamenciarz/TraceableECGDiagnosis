"""Per-use-case LLM connection: OpenRouter or a local OpenAI-compatible server."""

from __future__ import annotations

import json
import os
import threading
import time
import urllib.error
import urllib.request
import contextvars
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Iterator, Mapping
from urllib.parse import urlparse

from ecgpipeline.atomic_io import replace_text
from ecgpipeline.file_queue import file_access
from ecgpipeline.paths import GENERATED_ROOT

OPENROUTER_DEFAULT_BASE = "https://openrouter.ai/api/v1"
LOCAL_DEFAULT_BASE = "http://127.0.0.1:11434/v1"
# OpenRouter id for OpenAI's small embedding model. Used when the operator
# leaves embedding_model empty on OpenRouter. A local server has no default.
OPENROUTER_EMBEDDING_FALLBACK = "openai/text-embedding-3-small"
PREFERENCES_PATH = GENERATED_ROOT / "ui_preferences.json"
LLM_PREFERENCES_KEY = "llm"

# Select LLM Provider renders one dropdown per entry. Add a dict here, then call
# chat_openai("<id>") (or connection_for("<id>")) at the call site. catalog "vision"
# uses the image-model list; empty_means_default keeps "" as "follow default_model".
USE_CASES: tuple[dict[str, Any], ...] = (
    {
        "id": "source_toc",
        "label": "Source table of contents",
        "description": "Scans pages for headings and freezes the document outline.",
        "catalog": "chat",
    },
    {
        "id": "source_extraction",
        "label": "Source transcription",
        "description": "Copies textbook pages into markdown without paraphrasing.",
        "catalog": "chat",
    },
    {
        "id": "source_vision",
        "label": "Source vision (figures/tables)",
        "description": "Transcribes tables and describes figures drawn as images in source PDFs.",
        "catalog": "vision",
        "empty_means_default": True,
    },
    {
        "id": "source_prompt_edit",
        "label": "Extractor prompt editor",
        "description": "Edits Extract Sources skills and prompts from the operator's request.",
        "catalog": "chat",
    },
    {
        "id": "kb_building",
        "label": "Build Knowledge Base",
        "description": "Writes the knowledge graph with tools during a Build Knowledge Base run.",
        "catalog": "chat",
    },
    {
        "id": "diagnosis_reasoning",
        "label": "Diagnosis Reasoning",
        "description": "Reviews math-rule results and writes a cited diagnosis report.",
        "catalog": "chat",
    },
    {
        "id": "reasoning_judge",
        "label": "Reasoning judge (evaluation)",
        "description": "Scores saved reasoning traces for efficiency, factuality, and completeness.",
        "catalog": "chat",
    },
    {
        "id": "reasoning_claim_check",
        "label": "Reasoning claim check",
        "description": "Checks whether a cited quote supports a free-text interpretive claim. A cheaper model is enough. Leave empty to use the default model. Structured claims are checked in code.",
        "catalog": "chat",
        "empty_means_default": True,
    },
    {
        "id": "kb_finding_check",
        "label": "Build Knowledge Base finding check",
        "description": "Checks whether a worker's quotes support its claim. A cheaper model is enough. Leave empty to use the default model.",
        "catalog": "chat",
        "empty_means_default": True,
    },
    {
        "id": "patient_assignment",
        "label": "Diagnose Patient",
        "description": "Fills leaf Patient nodes from clinical notes.",
        "catalog": "chat",
    },
    {
        "id": "diagnosis_matching",
        "label": "Compare diagnoses",
        "description": "Pairs equivalent diagnoses when comparing two knowledge graphs.",
        "catalog": "chat",
    },
)

USE_CASE_IDS: tuple[str, ...] = tuple(str(item["id"]) for item in USE_CASES)
# Under a budget the seam sends this bound as max_completion_tokens.
# None means the model's catalogue max_completion_tokens. Every entry is None
# in this change, so the bound is the provider's own ceiling.
MAX_OUTPUT_TOKENS: dict[str, int | None] = {use_case: None for use_case in USE_CASE_IDS}
# STA-215: saved llm.models still uses these ids.
LEGACY_USE_CASE_IDS: dict[str, str] = {
    "ontology_building": "kb_building",
    "ontology_finding_check": "kb_finding_check",
}
# Use cases whose empty value is kept empty ("use the default model") instead of being
# filled with the default model on save, so they keep following the default.
EMPTY_MEANS_DEFAULT: frozenset[str] = frozenset(
    str(item["id"]) for item in USE_CASES if item.get("empty_means_default")
)
VISION_USE_CASES: frozenset[str] = frozenset(
    str(item["id"]) for item in USE_CASES if item.get("catalog") == "vision"
)
VISION_USE_CASE = "source_vision"

_MODEL_OVERRIDE: contextvars.ContextVar[dict[str, str] | None] = contextvars.ContextVar(
    "llm_use_case_model_override",
    default=None,
)


@contextmanager
def override_use_case_models(mapping: Mapping[str, str] | None) -> Iterator[None]:
    """Temporarily use these models for paid evaluation calls. Diagnose is unchanged."""
    token = _MODEL_OVERRIDE.set(dict(mapping or {}))
    try:
        yield
    finally:
        _MODEL_OVERRIDE.reset(token)


def migrate_use_case_models(assigned_raw: dict[str, Any]) -> dict[str, Any]:
    """Copy old LLM use-case ids onto the current ids when the new key is empty."""
    migrated = dict(assigned_raw)
    for old, new in LEGACY_USE_CASE_IDS.items():
        if not _strip(migrated.get(new)) and old in migrated:
            migrated[new] = migrated[old]
    return migrated


def _unique_strings(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in value:
        text = _strip(item)
        if not text or text in seen:
            continue
        seen.add(text)
        out.append(text)
    return out


def _strip(value: object) -> str:
    if value is None:
        return ""
    return str(value).strip().strip('"').strip("'")


def _env(name: str) -> str:
    return _strip(os.environ.get(name, ""))


def openrouter_base() -> str:
    return OPENROUTER_DEFAULT_BASE


def openrouter_key() -> str:
    return _env("API_KEY")


@dataclass(frozen=True)
class LlmConnection:
    use_case: str
    provider: str
    model: str
    base_url: str
    api_key: str
    openrouter: bool


def default_settings() -> dict[str, Any]:
    return {
        "provider": "openrouter",
        "local_base": LOCAL_DEFAULT_BASE,
        "local_api_key": "ollama",
        "default_model": "",
        "models": {use_case: "" for use_case in USE_CASE_IDS},
        "favorites": [],
        "embedding_model": "",
    }


def _read_object(path: Any) -> dict[str, Any]:
    if path is None or not getattr(path, "is_file", lambda: False)():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError):
        return {}
    return raw if isinstance(raw, dict) else {}


def _preferences_target(path: Any | None) -> Any:
    return path if path is not None else PREFERENCES_PATH


def _stored_llm(path: Any | None) -> dict[str, Any]:
    stored = _read_object(_preferences_target(path)).get(LLM_PREFERENCES_KEY)
    return stored if isinstance(stored, dict) else {}


def normalize_settings(raw: dict[str, Any] | None = None) -> dict[str, Any]:
    base = default_settings()
    incoming = raw if isinstance(raw, dict) else {}
    provider = _strip(incoming.get("provider") or base["provider"]).lower()
    if provider not in {"openrouter", "local"}:
        provider = base["provider"]
    local_base = _strip(incoming.get("local_base") or base["local_base"]).rstrip("/")
    if not local_base:
        local_base = LOCAL_DEFAULT_BASE
    local_key = _strip(incoming.get("local_api_key"))
    if not local_key:
        local_key = _strip(base["local_api_key"]) or "ollama"
    default_model = _strip(incoming.get("default_model") or base["default_model"])
    assigned_raw = incoming.get("models") if isinstance(incoming.get("models"), dict) else {}
    assigned_raw = migrate_use_case_models(assigned_raw)
    models: dict[str, str] = {}
    for use_case in USE_CASE_IDS:
        if use_case in EMPTY_MEANS_DEFAULT:
            models[use_case] = _strip(assigned_raw.get(use_case))
            continue
        chosen = _strip(assigned_raw.get(use_case) or default_model)
        models[use_case] = chosen
    if not default_model:
        default_model = next(
            (models[key] for key in USE_CASE_IDS if models[key] and key not in EMPTY_MEANS_DEFAULT),
            "",
        )
    favorites = _unique_strings(incoming.get("favorites", base.get("favorites")))
    if "embedding_model" in incoming:
        embedding_model = _strip(incoming.get("embedding_model"))
    else:
        embedding_model = _strip(base.get("embedding_model"))
    return {
        "provider": provider,
        "local_base": local_base,
        "local_api_key": local_key,
        "default_model": default_model,
        "models": models,
        "favorites": favorites,
        "embedding_model": embedding_model,
    }


def load_llm_settings(path: Any | None = None) -> dict[str, Any]:
    stored = _stored_llm(path)
    if not stored:
        return default_settings()
    return normalize_settings({**default_settings(), **stored})


def save_llm_settings(payload: dict[str, Any], path: Any | None = None) -> dict[str, Any]:
    normalized = normalize_settings(payload)
    if normalized["provider"] == "local":
        parsed = urlparse(normalized["local_base"])
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Local base URL must be http(s), for example http://127.0.0.1:11434/v1.")
    target = _preferences_target(path)
    with file_access(target):
        current = _read_object(target)
        current[LLM_PREFERENCES_KEY] = normalized
        replace_text(target, json.dumps(current, indent=2) + "\n")
    return normalized


def settings_status(path: Any | None = None) -> dict[str, Any]:
    settings = load_llm_settings(path)
    return {
        **settings,
        "openrouter_base": openrouter_base(),
        "openrouter_key_set": bool(openrouter_key()),
        "use_cases": [dict(item) for item in USE_CASES],
    }


def resolve_embedding_model(settings: dict[str, Any] | None = None) -> str:
    """Embedding model from connection settings.

    OpenRouter with an empty field uses ``OPENROUTER_EMBEDDING_FALLBACK``.
    A local server with an empty field returns "" so search can fall back to
    keyword-only BM25 instead of sending an OpenRouter model name.
    """
    data = normalize_settings(settings or load_llm_settings())
    chosen = _strip(data.get("embedding_model"))
    if chosen:
        return chosen
    if data.get("provider") == "openrouter":
        return OPENROUTER_EMBEDDING_FALLBACK
    return ""


def connection_for(use_case: str, settings: dict[str, Any] | None = None) -> LlmConnection:
    data = normalize_settings(settings or load_llm_settings())
    if use_case not in USE_CASE_IDS:
        raise ValueError(f"Unknown LLM use case: {use_case}")
    override = _MODEL_OVERRIDE.get() or {}
    model = override.get(use_case) or data["models"].get(use_case) or data["default_model"]
    if data["provider"] == "local":
        key = data["local_api_key"] or "ollama"
        return LlmConnection(
            use_case=use_case,
            provider="local",
            model=model,
            base_url=data["local_base"],
            api_key=key,
            openrouter=False,
        )
    return LlmConnection(
        use_case=use_case,
        provider="openrouter",
        model=model,
        base_url=openrouter_base(),
        api_key=openrouter_key(),
        openrouter=True,
    )


class CatalogFetchError(Exception):
    """The OpenRouter or local /models request failed."""

    def __init__(self, payload: dict[str, Any]):
        self.payload = payload
        super().__init__(str(payload.get("message") or "Could not list models."))


_REFUSED_CODES = {10061, 111, 61}
_TIMEOUT_CODES = {10060, 110, 60}
_UNREACHABLE_CODES = {10051, 10065, 101, 113, 51, 65}


def _catalog_base(url: str) -> str:
    if url.endswith("/models"):
        return url[: -len("/models")]
    return url.rstrip("/")


def _exception_blob(exc: BaseException) -> tuple[str, set[int], int | None]:
    texts: list[str] = []
    codes: set[int] = set()
    http_status: int | None = None
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        marker = id(item)
        if marker in seen:
            continue
        seen.add(marker)
        texts.append(str(item))
        if isinstance(item, urllib.error.HTTPError):
            http_status = int(item.code)
        for attr in ("winerror", "errno"):
            value = getattr(item, attr, None)
            if isinstance(value, int):
                codes.add(value)
        reason = getattr(item, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        elif reason not in (None, ""):
            texts.append(str(reason))
        if item.__cause__ is not None:
            stack.append(item.__cause__)
        if item.__context__ is not None:
            stack.append(item.__context__)
    return " ".join(texts).lower(), codes, http_status


def _local_refused_steps(url: str) -> list[str]:
    port = urlparse(url).port
    if port == 11434:
        return [
            "Install Ollama from https://ollama.com if it is not installed.",
            "Start it with ollama serve (the tray app also starts the server).",
            "Download a chat model, for example ollama pull llama3.2.",
            "Keep Base URL at http://127.0.0.1:11434/v1, then click Fetch models.",
        ]
    if port == 1234:
        return [
            "Open LM Studio, load a model, and start the local server (Developer).",
            "Keep Base URL at http://127.0.0.1:1234/v1, then click Fetch models.",
        ]
    if port == 8080:
        return [
            "Start llama.cpp with its OpenAI-compatible HTTP server on port 8080.",
            "Keep Base URL at http://127.0.0.1:8080/v1, then click Fetch models.",
        ]
    if port == 8000:
        return [
            "Start vLLM (or another OpenAI-compatible server) on a port that is not this viewer API.",
            "This viewer already uses port 8000; pick another port and put it in Base URL, ending with /v1.",
            "Click Fetch models.",
        ]
    return [
        "Start an OpenAI-compatible local server (Ollama, LM Studio, llama.cpp, or vLLM).",
        f"Set Base URL to that server, including /v1 (currently {_catalog_base(url)}).",
        "Click Fetch models.",
    ]


def explain_catalog_failure(provider: str, url: str, exc: BaseException) -> dict[str, Any]:
    blob, codes, http_status = _exception_blob(exc)
    if isinstance(exc, urllib.error.HTTPError) and http_status is None:
        http_status = int(exc.code)
    base = _catalog_base(url)
    local = provider == "local"
    refused = bool(codes & _REFUSED_CODES) or "refused" in blob or "10061" in blob
    timed_out = (
        isinstance(exc, TimeoutError)
        or bool(codes & _TIMEOUT_CODES)
        or "timed out" in blob
        or "timeout" in blob
    )
    unreachable = bool(codes & _UNREACHABLE_CODES) or "unreachable" in blob
    if local and refused:
        return {
            "code": "llm_catalog_unreachable",
            "title": "Local GPU is not connected",
            "message": (
                f"Nothing is listening at {base}. "
                "Start the local LLM server, then fetch the catalog again."
            ),
            "steps": _local_refused_steps(url),
        }
    if local and timed_out:
        return {
            "code": "llm_catalog_unreachable",
            "title": "The local LLM did not respond",
            "message": f"{base} did not answer in time. The process may still be loading a model.",
            "steps": [
                "Confirm the server window is running and the Base URL matches it, including /v1.",
                "Wait until the model has finished loading, then click Fetch models.",
            ],
        }
    if local and unreachable:
        return {
            "code": "llm_catalog_unreachable",
            "title": "Local GPU is not reachable",
            "message": f"This machine could not reach {base}.",
            "steps": [
                "For a server on this PC, use 127.0.0.1 and the port it prints.",
                "For a server on another machine, use that host’s IP and confirm the firewall allows it.",
                "Click Fetch models.",
            ],
        }
    if http_status in {401, 403}:
        if local:
            return {
                "code": "llm_catalog_unreachable",
                "title": "The local server rejected the API key",
                "message": f"{base} returned HTTP {http_status}.",
                "steps": [
                    "Ollama ignores the key; ollama is a valid dummy value.",
                    "LM Studio and some vLLM setups expect the key shown in their server settings.",
                    "Update API key, then click Fetch models.",
                ],
            }
        return {
            "code": "llm_catalog_unreachable",
            "title": "OpenRouter rejected the API key",
            "message": f"OpenRouter returned HTTP {http_status} for {base}.",
            "steps": [
                "Set API_KEY in the project .env to an OpenRouter key.",
                "Restart the viewer API so it reloads .env.",
            ],
        }
    if http_status == 404:
        return {
            "code": "llm_catalog_unreachable",
            "title": "This URL did not expose a model list",
            "message": f"{url} returned HTTP 404.",
            "steps": [
                f"OpenAI-compatible servers list models at {base}/models.",
                "Ollama, LM Studio, llama.cpp, and vLLM expect Base URL to end with /v1.",
                "Fix Base URL, then click Fetch models.",
            ],
        }
    if isinstance(exc, json.JSONDecodeError) or "json" in blob and "decode" in blob:
        return {
            "code": "llm_catalog_unreachable",
            "title": "The server is not OpenAI-compatible",
            "message": f"{url} answered, but the body was not a model catalog.",
            "steps": [
                "Point Base URL at a chat server that implements GET /v1/models.",
                "Ollama, LM Studio, llama.cpp, and vLLM all use a URL ending in /v1.",
                "Click Fetch models.",
            ],
        }
    if http_status:
        target = "local LLM" if local else "OpenRouter"
        return {
            "code": "llm_catalog_unreachable",
            "title": f"The {target} returned HTTP {http_status}",
            "message": f"Could not list models at {url}.",
            "steps": [
                "Confirm the server is a chat endpoint and Base URL ends with /v1.",
                "Click Fetch models after the server is healthy.",
            ],
        }
    if not local:
        return {
            "code": "llm_catalog_unreachable",
            "title": "Could not reach OpenRouter",
            "message": f"No model catalog came back from {base}.",
            "steps": [
                "Check the network connection.",
                "Confirm API_KEY is set in .env, then restart the viewer API.",
            ],
        }
    return {
        "code": "llm_catalog_unreachable",
        "title": "Could not list local models",
        "message": f"No model catalog came back from {base}.",
        "steps": _local_refused_steps(url),
    }


def _http_get_json(url: str, api_key: str, timeout: float = 20) -> dict[str, Any]:
    return _http_json(url, api_key, method="GET", body=None, timeout=timeout)


def catalog_get_json(url: str, api_key: str, timeout: float = 20) -> dict[str, Any]:
    """Public catalogue GET. Callers outside this package use this name."""
    return _http_get_json(url, api_key, timeout=timeout)


def embedding_price_snapshot(model: str) -> dict[str, Any]:
    """Dated embedding rate from the catalogue, or ``unavailable`` when it cannot be read.

    No request is made when the connection has no key. A failed read does not raise.
    ``pricing.prompt`` is USD per token, the same field ``freeze_prices`` stores as ``p_in``.
    """
    from datetime import datetime, timezone

    fetched_at = datetime.now(timezone.utc).isoformat()
    name = str(model or "").strip()
    snapshot: dict[str, Any] = {"fetched_at": fetched_at}
    if not name:
        return snapshot
    key = openrouter_key()
    base = str(openrouter_base() or "").rstrip("/")
    if not key or not base:
        snapshot[name] = "unavailable"
        return snapshot
    try:
        payload = catalog_get_json(base + "/embeddings/models", key, timeout=20)
    except Exception:
        snapshot[name] = "unavailable"
        return snapshot
    rows = payload.get("data") if isinstance(payload, dict) else None
    price: float | None = None
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        row_id = str(row.get("id") or row.get("name") or "").strip()
        if row_id != name:
            continue
        pricing = row.get("pricing") if isinstance(row.get("pricing"), dict) else {}
        raw = pricing.get("prompt")
        try:
            number = float(raw)
        except (TypeError, ValueError):
            number = None
        if number is not None and number >= 0:
            price = number
        break
    if price is None:
        snapshot[name] = "unavailable"
    else:
        snapshot[name] = {
            "p_in": price,
            "p_out": 0.0,
            "max_completion_tokens": None,
            "fetched_at": fetched_at,
        }
    return snapshot


def _http_post_json(
    url: str,
    api_key: str,
    body: dict[str, Any],
    timeout: float = 20,
) -> dict[str, Any]:
    return _http_json(url, api_key, method="POST", body=body, timeout=timeout)


def _http_json(
    url: str,
    api_key: str,
    *,
    method: str,
    body: dict[str, Any] | None,
    timeout: float,
) -> dict[str, Any]:
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = json.loads(response.read().decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Response was not a JSON object.")
    return payload


def _as_float(value: object) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _as_int(value: object) -> int | None:
    number = _as_float(value)
    if number is None:
        return None
    return int(number)


def _string_list(value: object) -> list[str]:
    if not isinstance(value, list):
        return []
    return [str(item) for item in value if str(item).strip()]


def normalize_model_row(row: dict[str, Any]) -> dict[str, Any] | None:
    model_id = _strip(row.get("id") or row.get("name"))
    if not model_id:
        return None
    architecture = row.get("architecture") if isinstance(row.get("architecture"), dict) else {}
    pricing = row.get("pricing") if isinstance(row.get("pricing"), dict) else {}
    top_provider = row.get("top_provider") if isinstance(row.get("top_provider"), dict) else {}
    # OpenRouter uses -1 for "variable" (router) pricing; show that as unknown.
    prompt, completion, image = (
        None if value is not None and value < 0 else value
        for value in (_as_float(pricing.get(k)) for k in ("prompt", "completion", "image"))
    )
    cache_write = _as_float(pricing.get("input_cache_write"))
    cache_read = _as_float(pricing.get("input_cache_read"))
    if cache_write is not None and cache_write < 0:
        cache_write = None
    if cache_read is not None and cache_read < 0:
        cache_read = None
    overrides = pricing.get("overrides") if isinstance(pricing.get("overrides"), list) else []
    reasoning_raw = row.get("reasoning")
    reasoning_config = dict(reasoning_raw) if isinstance(reasoning_raw, dict) else None
    input_modalities = _string_list(architecture.get("input_modalities"))
    output_modalities = _string_list(architecture.get("output_modalities"))
    if not output_modalities and architecture.get("modality"):
        output_modalities = ["text"] if "text" in str(architecture.get("modality")) else []
    if output_modalities and "text" not in [item.lower() for item in output_modalities]:
        return None
    return {
        "id": model_id,
        "name": _strip(row.get("name")) or model_id,
        "description": _strip(row.get("description")),
        "context_length": _as_int(row.get("context_length") or top_provider.get("context_length")),
        "max_completion_tokens": _as_int(top_provider.get("max_completion_tokens")),
        "pricing_prompt_per_million": None if prompt is None else prompt * 1_000_000,
        "pricing_completion_per_million": None if completion is None else completion * 1_000_000,
        "pricing_image_per_image": image,
        "pricing_prompt": prompt,
        "pricing_completion": completion,
        "input_cache_write": cache_write,
        "input_cache_read": cache_read,
        "pricing_overrides": [item for item in overrides if isinstance(item, dict)],
        "input_modalities": input_modalities,
        "output_modalities": output_modalities or ["text"],
        "tokenizer": _strip(architecture.get("tokenizer")) or None,
        "instruct_type": _strip(architecture.get("instruct_type")) or None,
        "reasoning": bool(reasoning_raw) if reasoning_raw else False,
        "reasoning_config": reasoning_config,
        "owned_by": _strip(row.get("owned_by")) or None,
    }


def fetch_model_catalog(
    *,
    provider: str | None = None,
    base_url: str | None = None,
    api_key: str | None = None,
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    data = normalize_settings(settings or load_llm_settings())
    kind = _strip(provider or data["provider"]).lower()
    if kind not in {"openrouter", "local"}:
        kind = data["provider"]
    if kind == "local":
        url_base = _strip(base_url or data["local_base"]).rstrip("/")
        parsed = urlparse(url_base)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Local base URL must be http(s), for example http://127.0.0.1:11434/v1.")
        key = _strip(api_key if api_key is not None else data["local_api_key"]) or "ollama"
    else:
        url_base = _strip(base_url or openrouter_base()).rstrip("/")
        key = _strip(api_key if api_key is not None else openrouter_key())
    url = url_base + "/models"
    try:
        payload = _http_get_json(url, key)
    except urllib.error.HTTPError as exc:
        raise CatalogFetchError(explain_catalog_failure(kind, url, exc)) from exc
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        raise CatalogFetchError(explain_catalog_failure(kind, url, exc)) from exc
    rows = payload.get("data") if isinstance(payload.get("data"), list) else []
    models = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized = normalize_model_row(row)
        if normalized is not None:
            models.append(normalized)
    models.sort(key=lambda item: (str(item.get("name") or "").lower(), item["id"]))
    return {"provider": kind, "base_url": url_base, "models": models}


# --- Vision models (source_vision) -------------------------------------------------

VISION_CATALOG_TTL_SECONDS = 60 * 60
# Local model lists change when a model is loaded or pulled, so they expire sooner
# than the public OpenRouter catalog. Keyed separately so a local picker never
# shows a stale OpenRouter list.
LOCAL_VISION_CATALOG_TTL_SECONDS = 60
# The model list itself uses the 20s catalog timeout. The capability probe is
# optional; a short timeout keeps a dead probe from holding the picker.
LOCAL_CAPABILITY_TIMEOUT_SECONDS = 5.0
_vision_cache: dict[str, dict[str, Any]] = {}
_vision_lock = threading.Lock()


def is_vision_model(model: dict[str, Any]) -> bool:
    """True when a normalized catalog row accepts image input."""
    modalities = model.get("input_modalities") or []
    return "image" in [str(item).strip().lower() for item in modalities]


def filter_vision_models(rows: list[Any]) -> list[dict[str, Any]]:
    """Normalize raw OpenRouter ``/models`` rows and keep image-input, text-output models."""
    out: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized = normalize_model_row(row)
        if normalized is not None and is_vision_model(normalized):
            normalized["image_support"] = "yes"
            out.append(normalized)
    out.sort(key=lambda item: (str(item.get("name") or "").lower(), item["id"]))
    return out


def clear_vision_cache() -> None:
    with _vision_lock:
        _vision_cache.clear()


def _vision_cache_key(provider: str, base_url: str) -> str:
    if provider == "local":
        return "local|" + base_url.rstrip("/")
    return "openrouter"


def _cached_vision_models(key: str) -> tuple[list[dict[str, Any]] | None, float]:
    with _vision_lock:
        slot = _vision_cache.get(key)
        if not isinstance(slot, dict):
            return None, 0.0
        models = slot.get("models")
        fetched_at = float(slot.get("fetched_at") or 0.0)
    if not isinstance(models, list):
        return None, 0.0
    return models, fetched_at


def _store_vision_models(key: str, models: list[dict[str, Any]], fetched_at: float) -> None:
    with _vision_lock:
        _vision_cache[key] = {"models": models, "fetched_at": fetched_at}


def _vision_ttl(provider: str, ttl: float | None) -> float:
    if ttl is not None:
        return ttl
    if provider == "local":
        return LOCAL_VISION_CATALOG_TTL_SECONDS
    return VISION_CATALOG_TTL_SECONDS


def _vision_result(
    *,
    current: dict[str, str],
    ttl: float,
    models: list[dict[str, Any]],
    fetched_at: float | None,
    cached: bool,
    stale: bool,
    offline: bool,
    error: dict[str, Any] | None,
    provider: str,
    base_url: str,
) -> dict[str, Any]:
    return {
        "current": current,
        "ttl_seconds": ttl,
        "models": models,
        "fetched_at": fetched_at,
        "cached": cached,
        "stale": stale,
        "offline": offline,
        "error": error,
        "provider": provider,
        "base_url": base_url,
    }


def _by_model_name(models: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(models, key=lambda item: (str(item.get("name") or "").lower(), str(item.get("id") or "")))


def _with_image_support(model: dict[str, Any], support: str) -> dict[str, Any]:
    if support != "yes":
        return {**model, "image_support": "unknown"}
    modalities = [str(item) for item in (model.get("input_modalities") or [])]
    if "image" not in [item.lower() for item in modalities]:
        modalities = [*modalities, "image"]
    return {**model, "input_modalities": modalities, "image_support": "yes"}


def _server_origin(base_url: str) -> str:
    parsed = urlparse(base_url)
    return f"{parsed.scheme}://{parsed.netloc}"


def _local_server_kind(base_url: str) -> str:
    """Which documented capability API to call, chosen from the server port.

    11434 is Ollama and 1234 is LM Studio, the same defaults as the connection
    help. llama.cpp (8080), vLLM (8000), and any other port do not document an
    image-support field on ``GET /v1/models``, so they are not probed.
    """
    port = urlparse(base_url).port
    if port == 11434:
        return "ollama"
    if port == 1234:
        return "lmstudio"
    return "unknown"


def _probe_is_down(exc: BaseException) -> bool:
    """True when the capability endpoint is not answering at all.

    ``HTTPError`` means the server responded, so other models can still be asked.
    """
    return not isinstance(exc, urllib.error.HTTPError)


def _annotate_ollama(models: list[dict[str, Any]], origin: str, api_key: str) -> list[dict[str, Any]]:
    """``POST /api/show``; ``capabilities`` containing ``vision`` marks the model.

    https://docs.ollama.com/api-reference/show-model-details
    A reported capability list without ``vision`` drops the model. A missing
    list, or a failed show, keeps that model as unknown. A connection failure
    stops the remaining shows and marks those models unknown too.
    """
    vision: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    probe_down = False
    for model in models:
        if probe_down:
            unknown.append(_with_image_support(model, "unknown"))
            continue
        try:
            payload = _http_post_json(
                f"{origin}/api/show",
                api_key,
                {"model": model["id"]},
                timeout=LOCAL_CAPABILITY_TIMEOUT_SECONDS,
            )
        except Exception as exc:
            unknown.append(_with_image_support(model, "unknown"))
            if _probe_is_down(exc):
                probe_down = True
            continue
        capabilities = payload.get("capabilities")
        if not isinstance(capabilities, list):
            unknown.append(_with_image_support(model, "unknown"))
            continue
        names = [str(item).strip().lower() for item in capabilities]
        if "vision" in names:
            vision.append(_with_image_support(model, "yes"))
    return _by_model_name(vision) + _by_model_name(unknown)


def _annotate_lmstudio(models: list[dict[str, Any]], origin: str, api_key: str) -> list[dict[str, Any]]:
    """``GET /api/v0/models``; ``type: "vlm"`` marks the model.

    https://lmstudio.ai/docs/developer/rest/endpoints
    Any other reported type is omitted. An id that the probe does not mention,
    or a failed probe, stays in the list as unknown.
    """
    try:
        payload = _http_get_json(
            f"{origin}/api/v0/models",
            api_key,
            timeout=LOCAL_CAPABILITY_TIMEOUT_SECONDS,
        )
    except Exception:
        return _by_model_name([_with_image_support(model, "unknown") for model in models])
    rows = payload.get("data") if isinstance(payload.get("data"), list) else None
    if rows is None:
        return _by_model_name([_with_image_support(model, "unknown") for model in models])
    kinds: dict[str, str] = {}
    for row in rows:
        if not isinstance(row, dict):
            continue
        model_id = _strip(row.get("id"))
        if not model_id:
            continue
        kinds[model_id] = _strip(row.get("type")).lower()
    vision: list[dict[str, Any]] = []
    unknown: list[dict[str, Any]] = []
    for model in models:
        if model["id"] not in kinds:
            unknown.append(_with_image_support(model, "unknown"))
            continue
        kind = kinds[model["id"]]
        if kind == "vlm":
            vision.append(_with_image_support(model, "yes"))
        elif not kind:
            unknown.append(_with_image_support(model, "unknown"))
    return _by_model_name(vision) + _by_model_name(unknown)


def _annotate_local_models(
    models: list[dict[str, Any]],
    base_url: str,
    api_key: str,
) -> list[dict[str, Any]]:
    kind = _local_server_kind(base_url)
    origin = _server_origin(base_url)
    if kind == "ollama":
        return _annotate_ollama(models, origin, api_key)
    if kind == "lmstudio":
        return _annotate_lmstudio(models, origin, api_key)
    return _by_model_name([_with_image_support(model, "unknown") for model in models])


def _normalize_catalog_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    rows = payload.get("data") if isinstance(payload.get("data"), list) else []
    models: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        normalized = normalize_model_row(row)
        if normalized is not None:
            models.append(normalized)
    return models


def get_source_vision_model(path: Any | None = None) -> dict[str, str]:
    """Saved source_vision id ('' = default) and the model that will actually be used."""
    data = load_llm_settings(path)
    saved = data["models"].get(VISION_USE_CASE, "")
    return {
        "saved": saved,
        "effective": saved or data["default_model"],
        "default_model": data["default_model"],
    }


def set_source_vision_model(model_id: str, path: Any | None = None) -> dict[str, str]:
    """Persist the source_vision model; an empty string means 'use the default model'."""
    data = load_llm_settings(path)
    data["models"] = {**data["models"], VISION_USE_CASE: _strip(model_id)}
    save_llm_settings(data, path)
    return get_source_vision_model(path)


def list_vision_models(
    *,
    refresh: bool = False,
    ttl: float | None = None,
    path: Any | None = None,
) -> dict[str, Any]:
    """Models for ``source_vision``, cached per provider.

    OpenRouter: public ``/models`` (no key), image-input rows only. When it cannot
    be reached the last OpenRouter list is returned (``stale``); with no list,
    ``offline`` is true and ``models`` is empty.

    Local: ``GET {local_base}/models`` with the saved key. Ollama and LM Studio
    are probed for image support; other servers list every model as unknown.
    A failed probe does not fail the list. The OpenRouter cache is never served
    for the local provider. An unreachable local server with no cache for that
    base URL returns an empty list and ``explain_catalog_failure``.
    """
    data = load_llm_settings(path)
    current = get_source_vision_model(path)
    if data["provider"] == "local":
        return _list_local_vision_models(data, current=current, refresh=refresh, ttl=ttl)
    return _list_openrouter_vision_models(current=current, refresh=refresh, ttl=ttl)


def _list_openrouter_vision_models(
    *,
    current: dict[str, str],
    refresh: bool,
    ttl: float | None,
) -> dict[str, Any]:
    effective = _vision_ttl("openrouter", ttl)
    cache_key = _vision_cache_key("openrouter", "")
    now = time.time()
    cached, fetched_at = _cached_vision_models(cache_key)
    base_url = openrouter_base().rstrip("/")
    common = {
        "current": current,
        "ttl": effective,
        "provider": "openrouter",
        "base_url": base_url,
    }
    if not refresh and cached is not None and now - fetched_at < effective:
        return _vision_result(
            **common,
            models=cached,
            fetched_at=fetched_at,
            cached=True,
            stale=False,
            offline=False,
            error=None,
        )
    url = base_url + "/models"
    try:
        payload = _http_get_json(url, "")
        models = filter_vision_models(payload.get("data") if isinstance(payload.get("data"), list) else [])
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        error = explain_catalog_failure("openrouter", url, exc)
        if cached is not None:
            return _vision_result(
                **common,
                models=cached,
                fetched_at=fetched_at,
                cached=True,
                stale=True,
                offline=True,
                error=error,
            )
        return _vision_result(
            **common,
            models=[],
            fetched_at=None,
            cached=False,
            stale=False,
            offline=True,
            error=error,
        )
    _store_vision_models(cache_key, models, now)
    return _vision_result(
        **common,
        models=models,
        fetched_at=now,
        cached=False,
        stale=False,
        offline=False,
        error=None,
    )


def _invalid_local_base_error() -> dict[str, Any]:
    return {
        "code": "llm_catalog_unreachable",
        "title": "Local base URL is not valid",
        "message": "Local base URL must be http(s), for example http://127.0.0.1:11434/v1.",
        "steps": [
            "Set Base URL to the server address, including /v1.",
            "Click Refresh on the source-vision model.",
        ],
    }


def _list_local_vision_models(
    data: dict[str, Any],
    *,
    current: dict[str, str],
    refresh: bool,
    ttl: float | None,
) -> dict[str, Any]:
    effective = _vision_ttl("local", ttl)
    url_base = _strip(data.get("local_base")).rstrip("/") or LOCAL_DEFAULT_BASE
    api_key = _strip(data.get("local_api_key")) or "ollama"
    cache_key = _vision_cache_key("local", url_base)
    now = time.time()
    cached, fetched_at = _cached_vision_models(cache_key)
    common = {
        "current": current,
        "ttl": effective,
        "provider": "local",
        "base_url": url_base,
    }
    parsed = urlparse(url_base)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc:
        return _vision_result(
            **common,
            models=[],
            fetched_at=None,
            cached=False,
            stale=False,
            offline=True,
            error=_invalid_local_base_error(),
        )
    if not refresh and cached is not None and now - fetched_at < effective:
        return _vision_result(
            **common,
            models=cached,
            fetched_at=fetched_at,
            cached=True,
            stale=False,
            offline=False,
            error=None,
        )
    url = url_base + "/models"
    try:
        payload = _http_get_json(url, api_key)
        models = _annotate_local_models(_normalize_catalog_rows(payload), url_base, api_key)
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError, OSError) as exc:
        error = explain_catalog_failure("local", url, exc)
        if cached is not None:
            return _vision_result(
                **common,
                models=cached,
                fetched_at=fetched_at,
                cached=True,
                stale=True,
                offline=True,
                error=error,
            )
        return _vision_result(
            **common,
            models=[],
            fetched_at=None,
            cached=False,
            stale=False,
            offline=True,
            error=error,
        )
    _store_vision_models(cache_key, models, now)
    return _vision_result(
        **common,
        models=models,
        fetched_at=now,
        cached=False,
        stale=False,
        offline=False,
        error=None,
    )


CAUSE_NO_INTERNET = "no_internet"
CAUSE_OUT_OF_CREDITS = "out_of_credits"
CAUSE_BAD_KEY = "bad_key"
CAUSE_RATE_LIMITED = "rate_limited"
CAUSE_PROVIDER_DOWN = "provider_down"
CAUSE_UNKNOWN = "unknown"

MODEL_UNREACHABLE_CAUSES = frozenset({
    CAUSE_NO_INTERNET,
    CAUSE_OUT_OF_CREDITS,
    CAUSE_BAD_KEY,
    CAUSE_RATE_LIMITED,
    CAUSE_PROVIDER_DOWN,
    CAUSE_UNKNOWN,
})
USER_FIXABLE_CAUSES = frozenset({CAUSE_NO_INTERNET, CAUSE_OUT_OF_CREDITS, CAUSE_BAD_KEY})
WAIT_CAUSES = frozenset({CAUSE_RATE_LIMITED, CAUSE_PROVIDER_DOWN})

MODEL_UNREACHABLE_MESSAGES = {
    CAUSE_NO_INTERNET: "No internet connection. Check your connection, then Accept again.",
    CAUSE_OUT_OF_CREDITS: "The model account is out of credits. Top up, then Accept again.",
    CAUSE_BAD_KEY: "The model API key is missing or invalid. Set it in settings.",
    CAUSE_RATE_LIMITED: "The provider is rate-limiting requests. Wait a minute and retry.",
    CAUSE_PROVIDER_DOWN: "The model provider is having an outage. Wait and retry later.",
}

# OpenRouter error_type (docs/api_reference/errors-and-debugging) and OpenAI
# error.code / error.type. Look these up before HTTP status: a 429 can be
# rate_limit_exceeded or insufficient_quota.
_BODY_CAUSE_BY_TYPE = {
    "authentication": CAUSE_BAD_KEY,
    "authentication_error": CAUSE_BAD_KEY,
    "invalid_api_key": CAUSE_BAD_KEY,
    "permission_denied": CAUSE_BAD_KEY,
    "permission_error": CAUSE_BAD_KEY,
    "payment_required": CAUSE_OUT_OF_CREDITS,
    "insufficient_quota": CAUSE_OUT_OF_CREDITS,
    "insufficient_credits": CAUSE_OUT_OF_CREDITS,
    "rate_limit_exceeded": CAUSE_RATE_LIMITED,
    "rate_limit_error": CAUSE_RATE_LIMITED,
    "provider_overloaded": CAUSE_PROVIDER_DOWN,
    "provider_unavailable": CAUSE_PROVIDER_DOWN,
    "overloaded_error": CAUSE_PROVIDER_DOWN,
    "timeout": CAUSE_PROVIDER_DOWN,
    "server": CAUSE_PROVIDER_DOWN,
}

_CONNECTION_TYPE_NAMES = frozenset({
    "APIConnectionError",
    "ConnectError",
    "ConnectTimeout",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "NameResolutionError",
    "gaierror",
})
_TIMEOUT_TYPE_NAMES = frozenset({
    "APITimeoutError",
    "ReadTimeout",
    "TimeoutException",
    "TimeoutError",
})
_PROVIDER_TYPE_NAMES = frozenset({
    "APIConnectionError",
    "APITimeoutError",
    "APIStatusError",
    "RateLimitError",
    "AuthenticationError",
    "InternalServerError",
    "PermissionDeniedError",
    "APIError",
    "OpenAIError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "TimeoutException",
    "HTTPError",
    "URLError",
    "TimeoutError",
    "ConnectionError",
    "ConnectionRefusedError",
    "ConnectionResetError",
    "NameResolutionError",
    "gaierror",
})


class ModelUnreachable(Exception):
    """The chat provider is down after transport retries, or the config cannot be used."""

    def __init__(
        self,
        message: str | None = None,
        *,
        cause: str = CAUSE_UNKNOWN,
        status_code: int | None = None,
        provider_message: str = "",
    ):
        known = cause if cause in MODEL_UNREACHABLE_CAUSES else CAUSE_UNKNOWN
        self.cause = known
        self.status_code = status_code
        self.provider_message = str(provider_message or "").strip()
        self.user_fixable = known in USER_FIXABLE_CAUSES
        self.wait = known in WAIT_CAUSES
        if message:
            text = message
        elif known != CAUSE_UNKNOWN:
            text = MODEL_UNREACHABLE_MESSAGES[known]
        else:
            text = _unknown_unreachable_text(status_code, self.provider_message)
        super().__init__(text)

    def notice(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "cause": self.cause,
            "message": str(self),
            "user_fixable": self.user_fixable,
            "wait": self.wait,
        }
        if self.status_code is not None:
            payload["status_code"] = self.status_code
        return payload


def _unknown_unreachable_text(status_code: int | None, provider_message: str) -> str:
    short = str(provider_message or "").strip()
    if status_code is not None and short:
        return f"{status_code}: {short}"
    if status_code is not None:
        return str(status_code)
    if short:
        return short
    return "Model unreachable"


def _norm_error_type(value: Any) -> str:
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    return text


def _http_status(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if 100 <= value <= 599 else None
    if isinstance(value, str) and value.isdigit():
        parsed = int(value)
        return parsed if 100 <= parsed <= 599 else None
    return None


def _walk_exceptions(exc: BaseException) -> list[BaseException]:
    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    items: list[BaseException] = []
    while stack:
        item = stack.pop()
        marker = id(item)
        if marker in seen:
            continue
        seen.add(marker)
        items.append(item)
        reason = getattr(item, "reason", None)
        if isinstance(reason, BaseException):
            stack.append(reason)
        if item.__cause__ is not None:
            stack.append(item.__cause__)
        if item.__context__ is not None:
            stack.append(item.__context__)
    return items


def _response_payload(item: BaseException) -> Any:
    for attr in ("body", "response"):
        value = getattr(item, attr, None)
        if isinstance(value, (bytes, bytearray)):
            try:
                value = value.decode("utf-8")
            except UnicodeDecodeError:
                continue
        if isinstance(value, str):
            text = value.strip()
            if text.startswith("{") or text.startswith("["):
                try:
                    return json.loads(text)
                except json.JSONDecodeError:
                    continue
            continue
        if isinstance(value, dict):
            return value
        nested = getattr(value, "json", None)
        if callable(nested):
            try:
                parsed = nested()
            except Exception:
                parsed = None
            if isinstance(parsed, dict):
                return parsed
    return None


def _status_from_exception(item: BaseException) -> int | None:
    for attr in ("status_code", "status", "code"):
        found = _http_status(getattr(item, attr, None))
        if found is not None:
            return found
    if isinstance(item, urllib.error.HTTPError):
        return _http_status(item.code)
    response = getattr(item, "response", None)
    if response is not None:
        found = _http_status(getattr(response, "status_code", None) or getattr(response, "status", None))
        if found is not None:
            return found
    return None


def _type_tokens_from_payload(payload: Any) -> list[str]:
    if not isinstance(payload, dict):
        return []
    error = payload.get("error") if isinstance(payload.get("error"), dict) else payload
    if not isinstance(error, dict):
        error = {}
    metadata = error.get("metadata") if isinstance(error.get("metadata"), dict) else {}
    tokens: list[str] = []
    for value in (
        payload.get("error_type"),
        error.get("error_type"),
        metadata.get("error_type"),
        error.get("type"),
        error.get("code"),
        metadata.get("provider_code"),
        payload.get("code"),
        payload.get("type"),
    ):
        if _http_status(value) is not None:
            continue
        token = _norm_error_type(value)
        if token and token not in tokens:
            tokens.append(token)
    return tokens


def _provider_message_from_payload(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    error = payload.get("error") if isinstance(payload.get("error"), dict) else None
    for candidate in (
        None if not isinstance(error, dict) else error.get("message"),
        payload.get("message"),
        payload.get("detail"),
    ):
        text = str(candidate or "").strip()
        if text:
            return text
    return ""


def _cause_from_body_types(tokens: list[str]) -> str | None:
    for token in tokens:
        cause = _BODY_CAUSE_BY_TYPE.get(token)
        if cause:
            return cause
    return None


def _cause_from_http_status(status_code: int | None) -> str | None:
    if status_code is None:
        return None
    if status_code in {401, 403}:
        return CAUSE_BAD_KEY
    if status_code == 402:
        return CAUSE_OUT_OF_CREDITS
    if status_code in {408, 500, 502, 503, 504} or status_code >= 500:
        return CAUSE_PROVIDER_DOWN
    return None


def classify_provider_failure(exc: BaseException) -> tuple[str, int | None, str]:
    """Return ``(cause, status_code, provider_message)`` from a chat failure.

    Body ``error_type`` / ``code`` / ``type`` win. HTTP status is a fallback.
    A bare 429 is not ``rate_limited``.
    """
    tokens: list[str] = []
    status_code: int | None = None
    provider_message = ""
    type_names: set[str] = set()
    for item in _walk_exceptions(exc):
        type_names.add(type(item).__name__)
        payload = _response_payload(item)
        for token in _type_tokens_from_payload(payload):
            if token not in tokens:
                tokens.append(token)
        for attr in ("code", "type"):
            value = getattr(item, attr, None)
            if _http_status(value) is None:
                token = _norm_error_type(value)
                if token and token not in tokens:
                    tokens.append(token)
        if not provider_message:
            provider_message = _provider_message_from_payload(payload)
        if status_code is None:
            status_code = _status_from_exception(item)
            if status_code is None and isinstance(payload, dict):
                error = payload.get("error") if isinstance(payload.get("error"), dict) else payload
                if isinstance(error, dict):
                    status_code = _http_status(error.get("code"))
    cause = _cause_from_body_types(tokens)
    if cause is None:
        cause = _cause_from_http_status(status_code)
    if cause is None and (type_names & _CONNECTION_TYPE_NAMES or isinstance(exc, ConnectionError)):
        cause = CAUSE_NO_INTERNET
    if cause is None and (type_names & _TIMEOUT_TYPE_NAMES or isinstance(exc, TimeoutError)):
        cause = CAUSE_PROVIDER_DOWN
    if cause is None and isinstance(exc, urllib.error.URLError) and not isinstance(exc, urllib.error.HTTPError):
        cause = CAUSE_NO_INTERNET
    if cause is None:
        cause = CAUSE_UNKNOWN
    if not provider_message:
        # LangChain re-wraps the SDK timeout as a bare "Request timed out."
        from ecgpipeline.paid_attempt import DEADLINE_MESSAGE_PREFIX

        provider_message = next(
            (str(item) for item in _walk_exceptions(exc) if str(item).startswith(DEADLINE_MESSAGE_PREFIX)), ""
        )
    if not provider_message:
        provider_message = str(exc).strip()
    return cause, status_code, provider_message


def model_unreachable_from_exc(exc: BaseException) -> ModelUnreachable:
    if isinstance(exc, ModelUnreachable):
        return exc
    cause, status_code, provider_message = classify_provider_failure(exc)
    return ModelUnreachable(cause=cause, status_code=status_code, provider_message=provider_message)


def is_provider_failure(exc: BaseException) -> bool:
    """True when a chat call failed because the provider or config is unusable."""
    from ecgpipeline.llm_resilience import is_retryable_provider_body

    stack: list[BaseException] = [exc]
    seen: set[int] = set()
    while stack:
        item = stack.pop()
        marker = id(item)
        if marker in seen:
            continue
        seen.add(marker)
        if isinstance(item, ModelUnreachable):
            return True
        if is_retryable_provider_body(item):
            return True
        if type(item).__name__ in _PROVIDER_TYPE_NAMES:
            return True
        if isinstance(item, (TimeoutError, ConnectionError, urllib.error.URLError, urllib.error.HTTPError)):
            return True
        if isinstance(item, json.JSONDecodeError):
            return True
        if item.__cause__ is not None:
            stack.append(item.__cause__)
        if item.__context__ is not None:
            stack.append(item.__context__)
    return False


# Wall-clock limit for one whole chat request (headers and body). ``timeout`` below
# is per read, and a provider can defeat it with keep-alive bytes.
# Workers and finding checks answer in seconds; the builder sends 100k-220k token prompts.
WORKER_CALL_DEADLINE_S = 90.0
BUILDER_CALL_DEADLINE_S = 600.0
EMBEDDING_CALL_DEADLINE_S = 120.0
ROLE_CALL_DEADLINE_S: dict[str, float] = {
    "builder": BUILDER_CALL_DEADLINE_S,
    "worker": WORKER_CALL_DEADLINE_S,
    "audit_worker": WORKER_CALL_DEADLINE_S,
    "finding_check": WORKER_CALL_DEADLINE_S,
}


def deadline_for_role(role: str | None) -> float:
    """Deadline of a client built for ``role``. Unknown roles get the builder's."""
    return ROLE_CALL_DEADLINE_S.get(str(role or ""), BUILDER_CALL_DEADLINE_S)


def call_role(agent: Any) -> str | None:
    """Role that picks a request's deadline cap.

    Reasoning ``WorkerSpec`` workers (the diagnosis trees) bind a ``worker_kind`` but no ``role``,
    so a role-only lookup left them on the builder's 600 s. A bound worker kind is a worker.
    """
    if agent is None:
        return None
    role = getattr(agent, "role", None)
    if role:
        return str(role)
    return "worker" if getattr(agent, "worker_kind", None) else None


def worker_deadline_in_force(agent: Any) -> bool:
    """True when the calling agent runs under the worker deadline."""
    cap = ROLE_CALL_DEADLINE_S.get(str(call_role(agent) or ""))
    return cap is not None and cap == WORKER_CALL_DEADLINE_S


def effective_deadline(base: float | None, role: str | None) -> float | None:
    """A request made under a worker role never outlives the worker deadline.

    Workers share the builder's client, so the role comes from the running agent.
    """
    if base is None:
        return None
    cap = ROLE_CALL_DEADLINE_S.get(str(role or ""))
    return base if cap is None else min(float(base), cap)


def chat_openai(
    use_case: str,
    *,
    timeout: float | None = 180,
    role: str = "builder",
    deadline: float | None = None,
    max_retries: int = 6,
    extra_headers: dict[str, str] | None = None,
    prompt_cache: str | None = None,
    prompt_cache_key: str | None = None,
    model: str | None = None,
    provider: str | None = None,
    base_url: str | None = None,
):
    from agent_harness.prompt_cache import (
        PROMPT_CACHE_MODE_EXPLICIT,
        configure_prompt_cache,
    )
    from ecgpipeline.llm_resilience import ResilientChatOpenAI
    from ecgpipeline.paid_attempt import hooked_http_clients, installed_client_callbacks
    from pydantic import SecretStr

    try:
        conn = connection_for(use_case)
    except Exception as exc:
        raise model_unreachable_from_exc(exc) from exc
    if conn.openrouter and not conn.api_key:
        raise ModelUnreachable(cause=CAUSE_BAD_KEY)
    extra_body: dict[str, Any] = {}
    headers = dict(extra_headers or {})
    explicit = prompt_cache == PROMPT_CACHE_MODE_EXPLICIT
    if conn.openrouter:
        if not explicit:
            extra_body["cache_control"] = {"type": "ephemeral"}
        headers.setdefault("X-Title", "ECGPipeline")
    chosen = str(model or conn.model or "unknown")
    frozen_base = conn.base_url if base_url is None else base_url
    if provider and provider != conn.provider:
        frozen_base = base_url if base_url is not None else frozen_base
    if deadline is None:
        deadline = deadline_for_role(role)
    http_client, http_async_client = hooked_http_clients(
        base_url=frozen_base or None, timeout=timeout, deadline=deadline
    )
    callbacks = list(installed_client_callbacks())
    llm = ResilientChatOpenAI(
        model=chosen,
        api_key=SecretStr(conn.api_key or "local"),
        base_url=frozen_base or None,
        temperature=0,
        timeout=timeout,
        max_retries=0,
        extra_body=extra_body or None,
        default_headers=headers or None,
        http_client=http_client,
        http_async_client=http_async_client,
        callbacks=callbacks or None,
        transport_max_retries=int(max_retries),
        paid_use_case=str(use_case),
        call_deadline_s=deadline,
    )
    if explicit:
        configure_prompt_cache(llm, prompt_cache_key or "", isolate=True)
    return llm
