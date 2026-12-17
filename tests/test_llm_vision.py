"""source_vision model selection: OpenRouter vision filter, cache/fallback, persistence, CLI, API."""

import json
import urllib.error
from pathlib import Path

import pytest

from ecgpipeline import cli, llm_settings

CATALOG = {
    "data": [
        {
            "id": "google/gemini-2.5-flash",
            "name": "Google: Gemini 2.5 Flash",
            "architecture": {"input_modalities": ["text", "image", "file"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.0000003", "completion": "0.0000025", "image": "0.0000003"},
        },
        {
            "id": "openai/gpt-4.1-mini",
            "name": "OpenAI: GPT-4.1 Mini",
            "architecture": {"input_modalities": ["Image", "text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.0000004", "completion": "0.0000016"},
        },
        {
            "id": "deepseek/deepseek-chat",
            "name": "DeepSeek Chat",
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "pricing": {"prompt": "0.0000002", "completion": "0.0000008"},
        },
        {
            "id": "google/imagen-like",
            "name": "Image generator",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["image"]},
            "pricing": {"prompt": "0", "completion": "0"},
        },
        {
            "id": "openrouter/auto",
            "name": "Auto Router",
            "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            "pricing": {"prompt": "-1", "completion": "-1"},
        },
        {"id": "no-architecture", "name": "Unknown"},
    ]
}


@pytest.fixture(autouse=True)
def _isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(llm_settings, "PREFERENCES_PATH", tmp_path / "ui_preferences.json")
    llm_settings.clear_vision_cache()
    yield
    llm_settings.clear_vision_cache()


def _mock_catalog(monkeypatch: pytest.MonkeyPatch, payload=CATALOG) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []

    def fake(url: str, api_key: str, timeout: float = 20):
        calls.append((url, api_key))
        if isinstance(payload, BaseException):
            raise payload
        return payload

    monkeypatch.setattr(llm_settings, "_http_get_json", fake)
    return calls


def test_filter_keeps_only_image_input_text_output_models():
    models = llm_settings.filter_vision_models(CATALOG["data"] + ["junk"])
    ids = [m["id"] for m in models]
    assert ids == ["openrouter/auto", "google/gemini-2.5-flash", "openai/gpt-4.1-mini"]
    gemini = next(m for m in models if m["id"] == "google/gemini-2.5-flash")
    assert gemini["name"] == "Google: Gemini 2.5 Flash"
    assert gemini["pricing_prompt_per_million"] == pytest.approx(0.3)
    assert gemini["pricing_completion_per_million"] == pytest.approx(2.5)
    assert gemini["pricing_image_per_image"] == pytest.approx(3e-7)
    mini = next(m for m in models if m["id"] == "openai/gpt-4.1-mini")
    assert mini["pricing_image_per_image"] is None
    auto = next(m for m in models if m["id"] == "openrouter/auto")
    assert auto["pricing_prompt_per_million"] is None  # -1 = variable price


def test_list_uses_public_catalog_without_key_and_caches(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("API_KEY", "sk-secret")
    calls = _mock_catalog(monkeypatch)
    first = llm_settings.list_vision_models()
    assert calls == [("https://openrouter.ai/api/v1/models", "")]
    assert first["offline"] is False and first["cached"] is False
    assert len(first["models"]) == 3
    second = llm_settings.list_vision_models()
    assert len(calls) == 1 and second["cached"] is True
    llm_settings.list_vision_models(refresh=True)
    assert len(calls) == 2
    llm_settings.list_vision_models(ttl=0)
    assert len(calls) == 3


def test_offline_without_cache_returns_saved_id_and_no_models(monkeypatch: pytest.MonkeyPatch):
    llm_settings.set_source_vision_model("google/gemini-2.5-flash")
    _mock_catalog(monkeypatch, urllib.error.URLError(OSError(101, "Network is unreachable")))
    result = llm_settings.list_vision_models()
    assert result["offline"] is True
    assert result["models"] == []
    assert result["current"]["saved"] == "google/gemini-2.5-flash"
    assert result["error"]["code"] == "llm_catalog_unreachable"


def test_offline_with_cache_serves_stale_list(monkeypatch: pytest.MonkeyPatch):
    _mock_catalog(monkeypatch)
    llm_settings.list_vision_models()
    _mock_catalog(monkeypatch, TimeoutError("timed out"))
    result = llm_settings.list_vision_models(refresh=True)
    assert result["offline"] is True and result["stale"] is True
    assert len(result["models"]) == 3


def test_source_vision_persists_and_empty_means_default(tmp_path: Path):
    path = tmp_path / "ui_preferences.json"
    llm_settings.save_llm_settings(
        {"default_model": "deepseek/deepseek-chat", "models": {"kb_building": "x/y"}}, path
    )
    assert llm_settings.get_source_vision_model(path) == {
        "saved": "",
        "effective": "deepseek/deepseek-chat",
        "default_model": "deepseek/deepseek-chat",
    }
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["llm"]["models"]["source_vision"] == ""
    assert raw["llm"]["models"]["patient_assignment"] == "deepseek/deepseek-chat"

    state = llm_settings.set_source_vision_model(" google/gemini-2.5-flash ", path)
    assert state["saved"] == state["effective"] == "google/gemini-2.5-flash"
    assert llm_settings.load_llm_settings(path)["models"]["kb_building"] == "x/y"
    assert llm_settings.connection_for(
        "source_vision", llm_settings.load_llm_settings(path)
    ).model == "google/gemini-2.5-flash"

    state = llm_settings.set_source_vision_model("", path)
    assert state["saved"] == "" and state["effective"] == "deepseek/deepseek-chat"
    assert llm_settings.connection_for(
        "source_vision", llm_settings.load_llm_settings(path)
    ).model == "deepseek/deepseek-chat"


def test_default_model_is_not_taken_from_source_vision():
    data = llm_settings.normalize_settings({"models": {"source_vision": "google/gemini-2.5-flash"}})
    assert data["default_model"] == ""
    assert data["models"]["source_extraction"] == ""


def test_use_case_label():
    labels = {item["id"]: item["label"] for item in llm_settings.USE_CASES}
    assert labels["source_vision"] == "Source vision (figures/tables)"


def test_cli_lists_sets_and_gets(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(cli, "_repo_cwd", lambda: None)
    _mock_catalog(monkeypatch)
    assert cli.main(["llm", "vision-models", "--sort", "price"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("openai/gpt-4.1-mini") or out[0].startswith("google/gemini-2.5-flash")
    assert any("image $3e-07/img" in line for line in out)
    assert all("deepseek/deepseek-chat" not in line for line in out)

    assert cli.main(["llm", "set-vision", "deepseek/deepseek-chat"]) == 2  # not a vision model
    assert cli.main(["llm", "set-vision", "google/gemini-2.5-flash"]) == 0
    capsys.readouterr()
    assert cli.main(["llm", "get-vision"]) == 0
    assert capsys.readouterr().out.strip() == "google/gemini-2.5-flash"
    assert cli.main(["llm", "set-vision", ""]) == 0
    capsys.readouterr()
    cli.main(["llm", "get-vision"])
    assert capsys.readouterr().out.strip() == ""


def test_cli_offline_exit_code(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    monkeypatch.setattr(cli, "_repo_cwd", lambda: None)
    _mock_catalog(monkeypatch, urllib.error.URLError("offline"))
    assert cli.main(["llm", "vision-models"]) == 1
    assert "offline" in capsys.readouterr().err
    # Offline, the id is saved unchecked rather than refused.
    assert cli.main(["llm", "set-vision", "some/model"]) == 0


def _save_local(base: str, key: str = "ollama") -> None:
    llm_settings.save_llm_settings(
        {
            "provider": "local",
            "local_base": base,
            "local_api_key": key,
            "default_model": "llama3.2",
        }
    )


def test_local_ollama_capabilities(monkeypatch: pytest.MonkeyPatch):
    _save_local("http://127.0.0.1:11434/v1", "ollama")
    shows: dict[str, object] = {
        "llama3.2:latest": {"capabilities": ["completion"]},
        "llava:latest": {"capabilities": ["completion", "vision"]},
        "moondream:latest": {"capabilities": ["completion", "Vision"]},
        "nomic-embed-text:latest": {"capabilities": ["embedding"]},
        "missing:latest": urllib.error.HTTPError(
            "http://127.0.0.1:11434/api/show",
            404,
            "not found",
            hdrs=None,  # type: ignore[arg-type]
            fp=None,
        ),
    }
    gets: list[tuple[str, str]] = []
    posts: list[str] = []

    def fake_get(url: str, api_key: str, timeout: float = 20):
        gets.append((url, api_key))
        assert timeout == 20
        return {
            "data": [
                {"id": "llama3.2:latest"},
                {"id": "llava:latest"},
                {"id": "nomic-embed-text:latest"},
                {"id": "missing:latest"},
                {"id": "moondream:latest"},
            ]
        }

    def fake_post(url: str, api_key: str, body: dict, timeout: float = 20):
        posts.append(body["model"])
        assert url == "http://127.0.0.1:11434/api/show"
        assert api_key == "ollama"
        assert timeout == llm_settings.LOCAL_CAPABILITY_TIMEOUT_SECONDS
        result = shows[body["model"]]
        if isinstance(result, BaseException):
            raise result
        return result

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    result = llm_settings.list_vision_models()
    assert gets == [("http://127.0.0.1:11434/v1/models", "ollama")]
    assert posts == [
        "llama3.2:latest",
        "llava:latest",
        "nomic-embed-text:latest",
        "missing:latest",
        "moondream:latest",
    ]
    assert [item["id"] for item in result["models"]] == ["llava:latest", "moondream:latest", "missing:latest"]
    assert [item["image_support"] for item in result["models"]] == ["yes", "yes", "unknown"]
    assert "image" in result["models"][0]["input_modalities"]
    assert result["offline"] is False and result["error"] is None
    assert result["provider"] == "local"
    assert result["base_url"] == "http://127.0.0.1:11434/v1"
    assert result["ttl_seconds"] == llm_settings.LOCAL_VISION_CATALOG_TTL_SECONDS
    cached = llm_settings.list_vision_models()
    assert cached["cached"] is True
    assert len(gets) == 1 and len(posts) == 5


def test_local_lmstudio_type(monkeypatch: pytest.MonkeyPatch):
    _save_local("http://127.0.0.1:1234/v1", "lmstudio-key")
    calls: list[tuple[str, str, float]] = []

    def fake_get(url: str, api_key: str, timeout: float = 20):
        calls.append((url, api_key, timeout))
        if url.endswith("/v1/models"):
            return {
                "data": [
                    {"id": "qwen2-vl-7b-instruct"},
                    {"id": "aya-vision"},
                    {"id": "meta-llama-3.1-8b-instruct"},
                    {"id": "text-embedding-nomic"},
                    {"id": "only-in-openai-list"},
                ]
            }
        if url.endswith("/api/v0/models"):
            return {
                "object": "list",
                "data": [
                    {"id": "qwen2-vl-7b-instruct", "type": "vlm"},
                    {"id": "aya-vision", "type": "VLM"},
                    {"id": "meta-llama-3.1-8b-instruct", "type": "llm"},
                    {"id": "text-embedding-nomic", "type": "embeddings"},
                ],
            }
        raise AssertionError(url)

    def fake_post(*_args, **_kwargs):
        raise AssertionError("LM Studio capability data comes from GET /api/v0/models")

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    result = llm_settings.list_vision_models()
    assert [item[0] for item in calls] == [
        "http://127.0.0.1:1234/v1/models",
        "http://127.0.0.1:1234/api/v0/models",
    ]
    assert {item[1] for item in calls} == {"lmstudio-key"}
    assert calls[1][2] == llm_settings.LOCAL_CAPABILITY_TIMEOUT_SECONDS
    assert [item["id"] for item in result["models"]] == ["aya-vision", "qwen2-vl-7b-instruct", "only-in-openai-list"]
    assert [item["image_support"] for item in result["models"]] == ["yes", "yes", "unknown"]
    assert "image" in result["models"][0]["input_modalities"]
    assert result["offline"] is False and result["error"] is None


@pytest.mark.parametrize("base", ["http://127.0.0.1:8080/v1", "http://127.0.0.1:8000/v1", "http://127.0.0.1:9999/v1"])
def test_local_unknown_capability_server_lists_all(monkeypatch: pytest.MonkeyPatch, base: str):
    _save_local(base)
    calls: list[str] = []

    def fake_get(url: str, api_key: str, timeout: float = 20):
        calls.append(url)
        assert api_key == "ollama"
        return {"data": [{"id": "zeta", "name": "Zeta"}, {"id": "alpha", "name": "Alpha"}]}

    def fake_post(*_args, **_kwargs):
        raise AssertionError("servers that do not report image support are not probed")

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    result = llm_settings.list_vision_models()
    assert calls == [base + "/models"]
    assert [item["id"] for item in result["models"]] == ["alpha", "zeta"]
    assert [item["image_support"] for item in result["models"]] == ["unknown", "unknown"]
    assert result["offline"] is False and result["provider"] == "local"


def test_local_capability_probe_failure_still_lists(monkeypatch: pytest.MonkeyPatch):
    _save_local("http://127.0.0.1:11434/v1")
    posts: list[str] = []

    def fake_get(url: str, api_key: str, timeout: float = 20):
        assert url == "http://127.0.0.1:11434/v1/models"
        return {"data": [{"id": "b-model"}, {"id": "a-model"}]}

    def fake_post(url: str, api_key: str, body: dict, timeout: float = 20):
        posts.append(body["model"])
        raise urllib.error.URLError(ConnectionRefusedError(111, "connection refused"))

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    result = llm_settings.list_vision_models()
    assert posts == ["b-model"]
    assert result["offline"] is False and result["error"] is None
    assert [item["id"] for item in result["models"]] == ["a-model", "b-model"]
    assert [item["image_support"] for item in result["models"]] == ["unknown", "unknown"]


def test_local_unreachable_does_not_reuse_openrouter_cache(monkeypatch: pytest.MonkeyPatch):
    _mock_catalog(monkeypatch)
    warmed = llm_settings.list_vision_models()
    assert len(warmed["models"]) == 3 and warmed["provider"] == "openrouter"

    _save_local("http://127.0.0.1:11434/v1")

    def fake_get(url: str, api_key: str, timeout: float = 20):
        raise urllib.error.URLError(ConnectionRefusedError(111, "connection refused"))

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    result = llm_settings.list_vision_models(refresh=True)
    assert result["models"] == []
    assert result["offline"] is True and result["stale"] is False and result["cached"] is False
    assert result["provider"] == "local"
    assert result["error"]["code"] == "llm_catalog_unreachable"
    assert result["error"]["title"] == "Local GPU is not connected"
    assert "11434" in result["error"]["message"]
    assert any("ollama serve" in step for step in result["error"]["steps"])


def test_local_stale_cache_stays_on_that_base(monkeypatch: pytest.MonkeyPatch):
    _save_local("http://127.0.0.1:8080/v1")

    def fake_get(url: str, api_key: str, timeout: float = 20):
        return {"data": [{"id": "loaded-model"}]}

    def fake_post(*_args, **_kwargs):
        raise AssertionError("servers that do not report image support are not probed")

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    first = llm_settings.list_vision_models()
    assert [item["id"] for item in first["models"]] == ["loaded-model"]

    def fail_get(url: str, api_key: str, timeout: float = 20):
        raise TimeoutError("timed out")

    monkeypatch.setattr(llm_settings, "_http_get_json", fail_get)
    stale = llm_settings.list_vision_models(refresh=True)
    assert stale["offline"] is True and stale["stale"] is True
    assert [item["id"] for item in stale["models"]] == ["loaded-model"]

    _save_local("http://127.0.0.1:8000/v1")
    other = llm_settings.list_vision_models(refresh=True)
    assert other["models"] == []
    assert other["offline"] is True and other["stale"] is False
    assert other["base_url"] == "http://127.0.0.1:8000/v1"


def test_api_local_vision_models(monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from app.main import app

    _save_local("http://127.0.0.1:8080/v1")

    def fake_get(url: str, api_key: str, timeout: float = 20):
        assert url == "http://127.0.0.1:8080/v1/models"
        return {"data": [{"id": "local-gguf"}]}

    def fake_post(*_args, **_kwargs):
        raise AssertionError("servers that do not report image support are not probed")

    monkeypatch.setattr(llm_settings, "_http_get_json", fake_get)
    monkeypatch.setattr(llm_settings, "_http_post_json", fake_post)
    body = TestClient(app).get("/api/llm-vision-models").json()
    assert body["provider"] == "local"
    assert body["models"][0]["id"] == "local-gguf"
    assert body["models"][0]["image_support"] == "unknown"


def test_api_endpoints(monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient

    from app.main import app

    _mock_catalog(monkeypatch)
    client = TestClient(app)
    body = client.get("/api/llm-vision-models").json()
    assert [m["id"] for m in body["models"]] == ["openrouter/auto", "google/gemini-2.5-flash", "openai/gpt-4.1-mini"]
    put = client.put("/api/llm-settings/source-vision", json={"model": "openai/gpt-4.1-mini"})
    assert put.status_code == 200 and put.json()["saved"] == "openai/gpt-4.1-mini"
    assert client.get("/api/llm-settings/source-vision").json()["saved"] == "openai/gpt-4.1-mini"
    assert client.get("/api/llm-settings").json()["models"]["source_vision"] == "openai/gpt-4.1-mini"
    assert client.put("/api/llm-settings/source-vision", json={"model": 3}).status_code == 400
