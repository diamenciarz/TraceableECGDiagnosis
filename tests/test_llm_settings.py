import json
import urllib.error
from pathlib import Path

import pytest

from ecgpipeline import llm_settings


def _settings_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "ui_preferences.json"
    monkeypatch.setattr(llm_settings, "PREFERENCES_PATH", path)
    return path


def test_default_settings_do_not_use_env_model(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_BASE", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("MODEL_NAME", "openai/gpt-5.6-luna")
    data = llm_settings.default_settings()
    assert data["provider"] == "openrouter"
    assert data["models"]["kb_building"] == ""
    assert data["default_model"] == ""
    assert data["favorites"] == []
    assert data["local_base"] == llm_settings.LOCAL_DEFAULT_BASE


def test_registry_is_the_select_llm_provider_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _settings_file(tmp_path, monkeypatch)
    ids = llm_settings.USE_CASE_IDS
    assert ids == (
        "source_toc",
        "source_extraction",
        "source_vision",
        "source_prompt_edit",
        "kb_building",
        "diagnosis_reasoning",
        "reasoning_judge",
        "reasoning_claim_check",
        "kb_finding_check",
        "patient_assignment",
        "diagnosis_matching",
    )
    assert llm_settings.EMPTY_MEANS_DEFAULT == frozenset(
        {"source_vision", "reasoning_claim_check", "kb_finding_check"}
    )
    assert llm_settings.VISION_USE_CASES == frozenset({"source_vision"})
    for item in llm_settings.USE_CASES:
        assert item["id"]
        assert item["label"]
        assert item["description"]
        assert "\n" not in item["description"]
        assert item["catalog"] in {"chat", "vision"}
    status = llm_settings.settings_status()
    assert [row["id"] for row in status["use_cases"]] == list(ids)
    assert set(llm_settings.default_settings()["models"]) == set(ids)


def test_split_uses_keep_independent_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    saved = llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-4",
            "models": {
                "source_toc": "openai/toc",
                "source_extraction": "openai/transcribe",
                "source_prompt_edit": "openai/editor",
                "patient_assignment": "openai/assign",
                "diagnosis_matching": "openai/match",
            },
        },
        path,
    )
    assert saved["models"]["source_toc"] == "openai/toc"
    assert saved["models"]["source_extraction"] == "openai/transcribe"
    assert saved["models"]["source_prompt_edit"] == "openai/editor"
    assert saved["models"]["patient_assignment"] == "openai/assign"
    assert saved["models"]["diagnosis_matching"] == "openai/match"
    assert llm_settings.connection_for("source_toc").model == "openai/toc"
    assert llm_settings.connection_for("source_extraction").model == "openai/transcribe"
    assert llm_settings.connection_for("diagnosis_matching").model == "openai/match"
    assert llm_settings.connection_for("patient_assignment").model == "openai/assign"


def test_save_and_connection_per_use_case(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    monkeypatch.setenv("API_BASE", "https://openrouter.ai/api/v1")
    monkeypatch.setenv("API_KEY", "sk-test")
    saved = llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-5.6-luna",
            "models": {
                "source_extraction": "openai/gpt-4.1-mini",
                "kb_building": "anthropic/claude-sonnet-4",
            },
        },
        path,
    )
    assert saved["models"]["source_extraction"] == "openai/gpt-4.1-mini"
    assert saved["models"]["kb_building"] == "anthropic/claude-sonnet-4"
    assert saved["models"]["patient_assignment"] == "openai/gpt-5.6-luna"
    extract = llm_settings.connection_for("source_extraction")
    build = llm_settings.connection_for("kb_building")
    assert extract.model == "openai/gpt-4.1-mini"
    assert build.model == "anthropic/claude-sonnet-4"
    assert extract.openrouter is True
    assert extract.api_key == "sk-test"
    assert saved["favorites"] == []
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["llm"]["models"]["kb_building"] == "anthropic/claude-sonnet-4"
    monkeypatch.delenv("MODEL_NAME", raising=False)
    llm_settings.save_llm_settings(saved, path)
    assert "MODEL_NAME" not in __import__("os").environ


def test_save_merges_llm_into_ui_preferences(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    path.write_text('{"graph_pane_height_ratio": 0.5}\n', encoding="utf-8")
    saved = llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-4",
            "models": {"kb_building": "openai/gpt-4"},
            "favorites": ["openai/gpt-4"],
        },
        path,
    )
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["graph_pane_height_ratio"] == 0.5
    assert raw["llm"]["models"]["kb_building"] == "openai/gpt-4"
    assert raw["llm"]["favorites"] == ["openai/gpt-4"]
    loaded = llm_settings.load_llm_settings(path)
    assert loaded["favorites"] == ["openai/gpt-4"]
    assert saved["favorites"] == ["openai/gpt-4"]


def test_save_keeps_unique_favorite_order(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    saved = llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-4",
            "favorites": ["openai/gpt-4", "meta-llama/llama-3.1-8b-instruct", "openai/gpt-4", ""],
        },
        path,
    )
    assert saved["favorites"] == ["openai/gpt-4", "meta-llama/llama-3.1-8b-instruct"]


def test_local_connection_uses_dummy_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    llm_settings.save_llm_settings(
        {
            "provider": "local",
            "local_base": "http://127.0.0.1:1234/v1",
            "local_api_key": "",
            "default_model": "qwen2.5",
        },
        path,
    )
    conn = llm_settings.connection_for("diagnosis_reasoning")
    assert conn.provider == "local"
    assert conn.base_url == "http://127.0.0.1:1234/v1"
    assert conn.api_key == "ollama"
    assert conn.openrouter is False


def test_local_save_rejects_bad_url(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="http"):
        llm_settings.save_llm_settings(
            {"provider": "local", "local_base": "not-a-url", "default_model": "x"},
            path,
        )


def test_normalize_model_row_skips_non_text():
    skipped = llm_settings.normalize_model_row(
        {
            "id": "vendor/embed",
            "architecture": {"output_modalities": ["embeddings"]},
        }
    )
    assert skipped is None
    kept = llm_settings.normalize_model_row(
        {
            "id": "openai/gpt-4",
            "name": "GPT-4",
            "description": "A model",
            "context_length": 8192,
            "pricing": {"prompt": "0.000003", "completion": "0.000006"},
            "architecture": {
                "input_modalities": ["text"],
                "output_modalities": ["text"],
                "tokenizer": "GPT",
            },
            "top_provider": {"max_completion_tokens": 4096},
        }
    )
    assert kept is not None
    assert kept["pricing_prompt_per_million"] == pytest.approx(3.0)
    assert kept["pricing_completion_per_million"] == pytest.approx(6.0)
    assert kept["max_completion_tokens"] == 4096


def test_explain_catalog_failure_local_refused():
    cause = ConnectionRefusedError(10061, "No connection could be made because the target machine actively refused it")
    error = urllib.error.URLError(cause)
    payload = llm_settings.explain_catalog_failure(
        "local",
        "http://127.0.0.1:11434/v1/models",
        error,
    )
    assert payload["code"] == "llm_catalog_unreachable"
    assert payload["title"] == "Local GPU is not connected"
    assert "11434" in payload["message"]
    assert "WinError" not in payload["message"]
    assert "urlopen" not in payload["message"].lower()
    assert any("ollama serve" in step for step in payload["steps"])


def test_explain_catalog_failure_http_404():
    error = urllib.error.HTTPError(
        "http://127.0.0.1:1234/v1/models",
        404,
        "Not Found",
        hdrs=None,  # type: ignore[arg-type]
        fp=None,
    )
    payload = llm_settings.explain_catalog_failure(
        "local",
        "http://127.0.0.1:1234/v1/models",
        error,
    )
    assert payload["title"] == "This URL did not expose a model list"
    assert any("/v1" in step for step in payload["steps"])


def test_extractor_helpers_request_split_use_cases(monkeypatch: pytest.MonkeyPatch):
    seen: list[str] = []

    class Fake:
        def with_structured_output(self, *_args, **_kwargs):
            raise RuntimeError("stop")

    monkeypatch.setattr(
        "ecgpipeline.llm_settings.chat_openai",
        lambda use_case, **_kwargs: seen.append(use_case) or Fake(),
    )
    from literature.extractor.agent import (
        ExtractorState,
        OutlineEntry,
        edit_agent_files,
        llm_consolidate_outline,
        llm_plan_page,
        llm_transform_page,
    )

    with pytest.raises(RuntimeError, match="stop"):
        llm_plan_page(page_number=1, raw="x", instructions="", state=ExtractorState())
    with pytest.raises(RuntimeError, match="stop"):
        llm_transform_page(page_number=1, raw="x", instructions="", state=ExtractorState())
    with pytest.raises(RuntimeError, match="stop"):
        llm_consolidate_outline(
            candidates=[OutlineEntry(title="A", page=1)],
            notes=[],
            instructions="",
        )
    with pytest.raises(Exception):
        edit_agent_files({"prompt.md": "hi"}, "tighten skip rules", selected_path="prompt.md")
    assert seen == ["source_toc", "source_extraction", "source_toc", "source_prompt_edit"]


def test_embedding_model_openrouter_falls_back_and_local_stays_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _settings_file(tmp_path, monkeypatch)
    llm_settings.save_llm_settings({"provider": "openrouter", "default_model": "openai/gpt-4"}, path)
    assert llm_settings.resolve_embedding_model() == llm_settings.OPENROUTER_EMBEDDING_FALLBACK
    llm_settings.save_llm_settings(
        {"provider": "openrouter", "embedding_model": "openai/text-embedding-3-large"},
        path,
    )
    assert llm_settings.resolve_embedding_model() == "openai/text-embedding-3-large"
    llm_settings.save_llm_settings(
        {
            "provider": "local",
            "local_base": "http://127.0.0.1:11434/v1",
            "default_model": "llama3",
            "embedding_model": "",
        },
        path,
    )
    assert llm_settings.resolve_embedding_model() == ""
    llm_settings.save_llm_settings(
        {
            "provider": "local",
            "local_base": "http://127.0.0.1:11434/v1",
            "embedding_model": "nomic-embed-text",
        },
        path,
    )
    assert llm_settings.resolve_embedding_model() == "nomic-embed-text"


def test_load_maps_ontology_building_to_kb_building(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    path = _settings_file(tmp_path, monkeypatch)
    path.write_text(
        json.dumps(
            {
                "llm": {
                    "provider": "openrouter",
                    "default_model": "openai/gpt-4",
                    "models": {"ontology_building": "anthropic/claude-sonnet-4"},
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = llm_settings.load_llm_settings(path)
    assert loaded["models"]["kb_building"] == "anthropic/claude-sonnet-4"
    assert "ontology_building" not in loaded["models"]
    assert llm_settings.connection_for("kb_building").model == "anthropic/claude-sonnet-4"


def test_load_maps_ontology_finding_check_to_kb_finding_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _settings_file(tmp_path, monkeypatch)
    path.write_text(
        json.dumps(
            {
                "llm": {
                    "provider": "openrouter",
                    "default_model": "openai/gpt-4",
                    "models": {"ontology_finding_check": "openai/cheap"},
                }
            }
        )
        + "\n",
        encoding="utf-8",
    )
    loaded = llm_settings.load_llm_settings(path)
    assert loaded["models"]["kb_finding_check"] == "openai/cheap"
    assert "ontology_finding_check" not in loaded["models"]


def test_chat_openai_default_keeps_ephemeral_cache_control(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    path = _settings_file(tmp_path, monkeypatch)
    monkeypatch.setenv("API_KEY", "sk-test")
    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-test",
            "models": {"diagnosis_reasoning": "openai/gpt-test"},
        },
        path,
    )
    llm = llm_settings.chat_openai("diagnosis_reasoning")
    assert (llm.extra_body or {}).get("cache_control") == {"type": "ephemeral"}
    assert getattr(llm, "prompt_cache_options", None) in (None, {})


def test_chat_openai_explicit_is_the_v7_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from agent_harness.prompt_cache import PROMPT_CACHE_MODE_EXPLICIT, prompt_cache_isolated

    path = _settings_file(tmp_path, monkeypatch)
    monkeypatch.setenv("API_KEY", "sk-test")
    llm_settings.save_llm_settings(
        {
            "provider": "openrouter",
            "default_model": "openai/gpt-test",
            "models": {"diagnosis_reasoning": "openai/gpt-test"},
        },
        path,
    )
    llm = llm_settings.chat_openai(
        "diagnosis_reasoning",
        prompt_cache=PROMPT_CACHE_MODE_EXPLICIT,
        prompt_cache_key="run_v7",
    )
    assert "cache_control" not in (llm.extra_body or {})
    assert llm.prompt_cache_options == {"mode": "explicit", "ttl": "30m"}
    assert llm.model_kwargs["prompt_cache_key"] == "run_v7"
    assert prompt_cache_isolated(llm) is True


def test_chat_openai_missing_openrouter_key_is_model_unreachable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _settings_file(tmp_path, monkeypatch)
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(llm_settings, "openrouter_key", lambda: "")
    with pytest.raises(llm_settings.ModelUnreachable) as exc:
        llm_settings.chat_openai("patient_assignment")
    assert exc.value.cause == llm_settings.CAUSE_BAD_KEY
    assert exc.value.user_fixable is True
    assert "API key" in str(exc.value)


class _FakeProviderError(Exception):
    def __init__(self, status_code=None, body=None, code=None, message=""):
        self.status_code = status_code
        self.body = body
        self.code = code
        super().__init__(message or (body.get("error", {}).get("message") if isinstance(body, dict) else "") or "")


def _unreachable(exc: BaseException) -> llm_settings.ModelUnreachable:
    return llm_settings.model_unreachable_from_exc(exc)


def test_body_type_wins_over_http_status_for_429_insufficient_quota():
    exc = _FakeProviderError(
        status_code=429,
        body={
            "error": {
                "message": "You exceeded your current quota, please check your plan and billing details.",
                "type": "insufficient_quota",
                "code": "insufficient_quota",
            }
        },
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_OUT_OF_CREDITS
    assert raised.user_fixable is True
    assert raised.wait is False
    assert raised.status_code == 429
    assert "out of credits" in str(raised)


def test_openrouter_rate_limit_type_is_rate_limited():
    exc = _FakeProviderError(
        status_code=429,
        body={
            "error": {
                "code": 429,
                "message": "Rate limit exceeded",
                "metadata": {"error_type": "rate_limit_exceeded"},
            }
        },
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_RATE_LIMITED
    assert raised.wait is True
    assert raised.user_fixable is False
    assert "rate-limiting" in str(raised)


def test_bare_429_is_not_guessed_as_rate_limited():
    exc = _FakeProviderError(
        status_code=429,
        body={"error": {"code": 429, "message": "Please slow down"}},
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_UNKNOWN
    assert raised.wait is False
    assert raised.user_fixable is False
    assert str(raised) == "429: Please slow down"


def test_classify_no_internet_from_connection_error():
    class APIConnectionError(Exception):
        pass

    raised = _unreachable(APIConnectionError("getaddrinfo failed"))
    assert raised.cause == llm_settings.CAUSE_NO_INTERNET
    assert raised.user_fixable is True
    assert "internet" in str(raised).lower()


def test_classify_out_of_credits_from_openrouter_402():
    exc = _FakeProviderError(
        status_code=402,
        body={
            "error": {
                "code": 402,
                "message": "Your account or API key has insufficient credits. Add more credits and retry the request.",
            }
        },
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_OUT_OF_CREDITS
    assert raised.user_fixable is True


def test_classify_out_of_credits_from_payment_required_type():
    exc = _FakeProviderError(
        status_code=402,
        body={"error": {"code": 402, "metadata": {"error_type": "payment_required"}, "message": "Add credits"}},
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_OUT_OF_CREDITS


def test_classify_bad_key_from_401_and_403_fallback():
    unauthorized = _unreachable(_FakeProviderError(status_code=401, body={"error": {"message": "Invalid credentials"}}))
    forbidden = _unreachable(_FakeProviderError(status_code=403, body={"error": {"message": "Forbidden"}}))
    assert unauthorized.cause == llm_settings.CAUSE_BAD_KEY
    assert forbidden.cause == llm_settings.CAUSE_BAD_KEY
    assert unauthorized.user_fixable is True


def test_classify_authentication_type_before_status():
    exc = _FakeProviderError(
        status_code=500,
        body={"error_type": "authentication", "error": {"message": "Invalid credentials"}},
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_BAD_KEY


def test_classify_provider_down_from_502_and_timeout_type():
    down = _unreachable(_FakeProviderError(
        status_code=502,
        body={"error": {"code": 502, "message": "Provider disconnected", "metadata": {"error_type": "provider_unavailable"}}},
    ))
    timed = _unreachable(_FakeProviderError(
        status_code=504,
        body={"error": {"metadata": {"error_type": "timeout"}, "message": "The provider did not respond"}},
    ))
    assert down.cause == llm_settings.CAUSE_PROVIDER_DOWN
    assert timed.cause == llm_settings.CAUSE_PROVIDER_DOWN
    assert down.wait is True
    assert timed.wait is True


def test_timeout_exception_is_provider_down_wait():
    raised = _unreachable(TimeoutError("timed out"))
    assert raised.cause == llm_settings.CAUSE_PROVIDER_DOWN
    assert raised.wait is True


def test_unknown_shows_status_and_provider_message():
    exc = _FakeProviderError(
        status_code=400,
        body={"error": {"code": 400, "message": "invalid or missing params", "metadata": {"error_type": "invalid_request"}}},
    )
    raised = _unreachable(exc)
    assert raised.cause == llm_settings.CAUSE_UNKNOWN
    assert str(raised) == "400: invalid or missing params"
    assert raised.notice()["wait"] is False
    assert raised.notice()["user_fixable"] is False
