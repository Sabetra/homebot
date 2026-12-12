# -*- coding: utf-8 -*-
"""P2.5 — LLM-Backend-Selektor: Router + LM-Studio-Backend.

Deckt ab:
* Default bleibt ``local`` (Backward-Kompatibilität).
* Unbekannter ``APP_LLM_BACKEND`` → ``RuntimeError`` (laut).
* ``ModelLoader()`` liefert bei ``lmstudio`` das LM-Studio-Backend
  (Singleton-Routing über ``__new__``) — ohne lokale Modell-Instanz.
* ``LmStudioBackend``: generate_response / generate_with_tools /
  repair_response / recover_tool_calls / Health-Check / lauter Fehler.
"""

import json
import os
import sys
from pathlib import Path
from typing import Any, Dict
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))

from agent.llm_backend import LmStudioBackend  # noqa: E402
from scripts import model_loader_router as router  # noqa: E402
import scripts.model_loader as ml_module  # noqa: E402


@pytest.fixture(autouse=True)
def _clean_router_state(monkeypatch):
    """Router-Cache + Env pro Test isoliert."""
    monkeypatch.delenv("APP_LLM_BACKEND", raising=False)
    monkeypatch.delenv("LMSTUDIO_BASE_URL", raising=False)
    monkeypatch.delenv("LMSTUDIO_MODEL", raising=False)
    router.set_explicit_backend(None, None)
    yield
    router.set_explicit_backend(None, None)
    ml_module.ModelLoader._instance = None


class _FakeResponse:
    def __init__(self, payload: Any, status: int = 200):
        self._payload = payload
        self.status_code = status

    def raise_for_status(self):
        if self.status_code >= 400:
            import requests as _rq
            raise _rq.exceptions.HTTPError(f"HTTP {self.status_code}")

    def json(self):
        return self._payload


def _session_mock(handler):
    """Erzeugt ein requests.Session-Doppel, dessen get/post `handler` ruft."""
    fake = MagicMock()
    fake.get.side_effect = lambda *a, **kw: handler("GET", *a, **kw)
    fake.post.side_effect = lambda *a, **kw: handler("POST", *a, **kw)
    return fake


MODELS_PAYLOAD = {"data": [{"id": "qwen3.8-27b"}]}
CHAT_PAYLOAD = {
    "choices": [{"message": {"role": "assistant", "content": "Hallo!"}, "finish_reason": "stop"}]
}


class TestRouter:
    def test_default_is_local(self, monkeypatch):
        monkeypatch.delenv("APP_LLM_BACKEND", raising=False)
        assert router.resolve_backend() == "local"

    def test_unknown_backend_raises(self, monkeypatch):
        monkeypatch.setenv("APP_LLM_BACKEND", "mistral")
        with pytest.raises(RuntimeError, match="unbekannt"):
            router.resolve_backend()

    def test_lmstudio_selection_returns_backend(self, monkeypatch):
        monkeypatch.setenv("APP_LLM_BACKEND", "lmstudio")
        monkeypatch.setenv("LMSTUDIO_MODEL", "qwen3.8-27b")
        obj = router.select_llm_backend()
        assert isinstance(obj, LmStudioBackend)
        # Zweiter Call: dieselbe Instanz (Singleton-Semantik)
        assert obj is router.select_llm_backend()

    def test_explicit_override_wins(self, monkeypatch):
        monkeypatch.setenv("APP_LLM_BACKEND", "local")
        sentinel = object()
        router.set_explicit_backend(sentinel, "custom")
        assert router.select_llm_backend() is sentinel
        router.set_explicit_backend(None, None)


class TestModelLoaderHook:
    def test_local_default_returns_modelloader_class(self, monkeypatch):
        monkeypatch.delenv("APP_LLM_BACKEND", raising=False)
        from scripts.model_loader import ModelLoader
        assert isinstance(ModelLoader(), ml_module.ModelLoader)

    def test_lmstudio_hook_returns_backend_not_local(self, monkeypatch):
        monkeypatch.setenv("APP_LLM_BACKEND", "lmstudio")
        monkeypatch.setenv("LMSTUDIO_MODEL", "qwen3.8-27b")
        from scripts.model_loader import ModelLoader
        obj = ModelLoader()
        # Laut Routing: kein lokaler ModelLoader, sondern das LM-Studio-Backend
        assert isinstance(obj, LmStudioBackend)
        assert not isinstance(obj, ml_module.ModelLoader)

    def test_no_silent_fallback_on_down_server(self, monkeypatch):
        """lmstudio + Server down → Backend bleibt gewählt (kein local-Failover)."""
        monkeypatch.setenv("APP_LLM_BACKEND", "lmstudio")
        monkeypatch.setenv("LMSTUDIO_MODEL", "qwen3.8-27b")
        fake_session = _session_mock(
            lambda *a, **kw: _raise_conn()
        )
        with patch("agent.llm_backend.requests.Session", return_value=fake_session):
            from scripts.model_loader import ModelLoader
            obj = ModelLoader()
            assert isinstance(obj, LmStudioBackend)
            # is_model_loaded meldet laut "nicht erreichbar", wirft nicht still
            assert obj.is_model_loaded() is False


def _raise_conn():
    import requests as _rq
    raise _rq.exceptions.ConnectionError("Connection refused (getaddrinfo failed)")


class TestLmStudioBackend:
    def _backend(self, monkeypatch) -> LmStudioBackend:
        monkeypatch.setenv("LMSTUDIO_MODEL", "qwen3.8-27b")
        monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234")
        return LmStudioBackend()

    def test_model_name_from_env(self, monkeypatch):
        b = self._backend(monkeypatch)
        assert b.model_name == "qwen3.8-27b"

    def test_first_model_falls_back_to_v1_models(self, monkeypatch):
        monkeypatch.delenv("LMSTUDIO_MODEL", raising=False)
        monkeypatch.setenv("LMSTUDIO_BASE_URL", "http://127.0.0.1:1234")
        b = LmStudioBackend()
        fake = _session_mock(lambda m, *a, **kw: _FakeResponse(MODELS_PAYLOAD))
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            assert b.model_name == "qwen3.8-27b"

    def test_first_model_down_raises_loud(self, monkeypatch):
        monkeypatch.delenv("LMSTUDIO_MODEL", raising=False)
        b = LmStudioBackend()
        fake = _session_mock(lambda *a, **kw: _raise_conn())
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            with pytest.raises(RuntimeError, match="kein Modell"):
                b.model_name

    def test_generate_response(self, monkeypatch):
        b = self._backend(monkeypatch)
        fake = _session_mock(lambda m, *a, **kw: _FakeResponse(CHAT_PAYLOAD))
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            out = b.generate_response(prompt="Hi")
        assert out == "Hallo!"

    def test_generate_response_down_returns_error_string(self, monkeypatch):
        b = self._backend(monkeypatch)
        fake = _session_mock(lambda *a, **kw: _raise_conn())
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            out = b.generate_response(prompt="Hi")
        assert out.startswith("Fehler:")
        assert "LM-Studio" in out

    def test_generate_with_tools_parsing(self, monkeypatch):
        b = self._backend(monkeypatch)
        payload = {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "calculator",
                            "arguments": json.dumps({"expression": "2+2"}),
                        },
                    }],
                },
            }]
        }
        fake = _session_mock(lambda m, *a, **kw: _FakeResponse(payload))
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            out = b.generate_with_tools(
                messages=[{"role": "user", "content": "2+2"}],
                tools=[{"type": "function", "function": {"name": "calculator", "parameters": {}}}],
            )
        assert out["finish_reason"] == "tool_calls"
        tc = out["tool_calls"][0]
        assert tc["function"]["name"] == "calculator"
        assert tc["function"]["arguments"] == {"expression": "2+2"}

    def test_generate_with_tools_error_shape(self, monkeypatch):
        b = self._backend(monkeypatch)
        fake = _session_mock(lambda *a, **kw: _raise_conn())
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            out = b.generate_with_tools(messages=[], tools=[])
        assert out["tool_calls"] is None
        assert out["finish_reason"] == "error"
        assert out["content"].startswith("Fehler:")

    def test_recover_tool_calls_recognizes_json_text(self):
        b = LmStudioBackend()
        text = '```json\n{"name": "calculator", "arguments": {"expression": "3*7"}}\n```'
        tools = [{"type": "function", "function": {"name": "calculator"}}]
        out = b.recover_tool_calls(text, tools)
        assert out is not None
        assert out[0]["function"]["name"] == "calculator"
        assert out[0]["function"]["arguments"] == {"expression": "3*7"}

    def test_recover_tool_calls_rejects_unknown_name(self):
        b = LmStudioBackend()
        text = '{"name": "hacker_tool", "arguments": {}}'
        tools = [{"type": "function", "function": {"name": "calculator"}}]
        assert b.recover_tool_calls(text, tools) is None

    def test_grammar_prompt_injection(self, monkeypatch):
        b = self._backend(monkeypatch)
        captured = {}

        def handler(method, *a, **kw):
            captured["body"] = kw.get("json")
            return _FakeResponse(CHAT_PAYLOAD)

        fake = _session_mock(handler)
        with patch("agent.llm_backend.requests.Session", return_value=fake):
            b.generate_with_grammar(
                messages=[{"role": "user", "content": "date"}],
                grammar_str='root = "{"date" : DATE}"',
            )
        # Grammar muss im System-Prompt landen
        sys_content = captured["body"]["messages"][0]["content"]
        assert "root =" in sys_content

    def test_token_budgets(self):
        b = LmStudioBackend()
        assert b.count_tokens("") == 0
        assert b.count_tokens("abcd" * 10) == 10
        assert b.count_messages_tokens([{"content": "abcd"}]) > 0
        assert b.get_max_context_tokens() > 0

    def test_noop_lifecycle_methods(self, monkeypatch):
        b = self._backend(monkeypatch)
        b.load_model("irrelevant")  # No-Op, darf nicht werfen
        b.unload_model()
        b.set_progress_callback(lambda p, t: None)
        assert b.is_model_loaded() in (True, False)  # Health-Check laut, kein Crash
