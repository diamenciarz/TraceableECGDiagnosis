"""Remove secrets before anything is written to a run file.

API keys, passwords, and environment values are replaced. Token *counts*
(``prompt_tokens``, ``max_tokens``) are kept.
"""

from __future__ import annotations

import os
import re
from typing import Any
from urllib.parse import urlsplit, urlunsplit

REDACTED = "[redacted]"

_EXACT_KEYS = frozenset(
    {
        "apikey",
        "authorization",
        "auth",
        "secret",
        "password",
        "passwd",
        "accesstoken",
        "refreshtoken",
        "idtoken",
        "privatekey",
        "credential",
        "credentials",
        "openaiapikey",
        "openrouterkey",
        "localapikey",
        "bearer",
        "env",
        "environ",
        "environment",
    }
)
_URL_KEYS = frozenset({"baseurl", "apibase", "url"})
_ENV_NAME_PARTS = ("KEY", "SECRET", "TOKEN", "PASSWORD", "CREDENTIAL")
_KEY_LIKE = re.compile(r"(?i)\b(?:sk|rk|pk)-[A-Za-z0-9_\-]{8,}")
_BEARER = re.compile(r"(?i)\bBearer\s+\S+")
_DEPTH_LIMIT = 20


def _norm_key(key: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(key).lower())


def is_secret_key(key: str) -> bool:
    norm = _norm_key(key)
    if not norm:
        return False
    if norm in _EXACT_KEYS or "apikey" in norm:
        return True
    if norm.endswith("password") or norm.endswith("secret"):
        return True
    if norm.endswith("token") and not norm.endswith("tokens"):
        return True
    return False


def _env_secrets() -> list[str]:
    found: list[str] = []
    for name, value in os.environ.items():
        upper = str(name).upper()
        if not any(part in upper for part in _ENV_NAME_PARTS):
            continue
        if not isinstance(value, str):
            continue
        text = value.strip()
        if len(text) < 8:
            continue
        found.append(text)
    found.sort(key=len, reverse=True)
    return found


def redact_text(value: str, secrets: list[str] | None = None) -> str:
    """Replace secret substrings. ``secrets`` defaults to sensitive env values."""
    text = _KEY_LIKE.sub(REDACTED, value)
    text = _BEARER.sub(REDACTED, text)
    for secret in secrets if secrets is not None else _env_secrets():
        if secret and secret in text:
            text = text.replace(secret, REDACTED)
    return text


def _strip_url(url: str, secrets: list[str]) -> str:
    cleaned = redact_text(url, secrets)
    try:
        parts = urlsplit(cleaned)
    except ValueError:
        return cleaned
    netloc = parts.netloc
    if "@" in netloc:
        netloc = netloc.split("@", 1)[1]
    query = parts.query
    if query:
        kept: list[str] = []
        for pair in query.split("&"):
            name = pair.split("=", 1)[0]
            if is_secret_key(name):
                continue
            kept.append(pair)
        query = "&".join(kept)
    return urlunsplit((parts.scheme, netloc, parts.path, query, parts.fragment))


def redact(value: Any, secrets: list[str] | None = None, _depth: int = 0) -> Any:
    """Return a JSON-safe copy with secrets removed."""
    known = secrets if secrets is not None else _env_secrets()
    if _depth > _DEPTH_LIMIT:
        return REDACTED
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return redact_text(value, known)
    if isinstance(value, os.PathLike):
        return redact_text(str(value), known)
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if is_secret_key(name):
                cleaned[name] = REDACTED
                continue
            if _norm_key(name) in _URL_KEYS and isinstance(item, str):
                cleaned[name] = _strip_url(item, known)
                continue
            cleaned[name] = redact(item, known, _depth + 1)
        return cleaned
    if isinstance(value, (list, tuple)):
        return [redact(item, known, _depth + 1) for item in value]
    return redact_text(str(value), known)
