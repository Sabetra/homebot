# -*- coding: utf-8 -*-
"""P2.5 — LLM-Backend-Selektor.

``LmStudioBackend`` ist eine OpenAI-kompatible Anbindung an LM Studio
(oder jeden anderen OpenAI-API-Server). Sie spiegelt die relevante
Methodenfläche des lokalen ``scripts.model_loader.ModelLoader`` (die
Singleton-Routing-Ebene), damit alle ~20 Aufrufstellen im Codebase
identisch weiterlaufen — ohne dass der lokale Pfad (llama.cpp) angefasst
wird.

Konfiguration (Env):
    APP_LLM_BACKEND          = "local" (Default) | "lmstudio"
    LMSTUDIO_BASE_URL        = http://localhost:1234   (Default)
    LMSTUDIO_MODEL           = (optional; leer → ``/v1/models`` First)
    LMSTUDIO_API_KEY         = (optional; Default "lm-studio")
    LMSTUDIO_TIMEOUT         = Sekunden, Default 120
    LMSTUDIO_CONTEXT         = Kontext-Große für Budget-Checks, Default 32768

Sichtbare Fehler:
    * ``APP_LLM_BACKEND=lmstudio`` + Server unerreichbar →
      ``RuntimeError`` laut (kein stiller Failover auf local).
    * ``APP_LLM_BACKEND`` mit unbekanntem Wert → ``RuntimeError``.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Optional

import requests

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "http://localhost:1234"
DEFAULT_API_KEY = "lm-studio"
DEFAULT_TIMEOUT = 120
DEFAULT_CONTEXT = 32768


class LmStudioBackend:
    """OpenAI-kompatibler Backend für LM-Studio-API.

    Ersetzt (wenn ``APP_LLM_BACKEND=lmstudio``) die Singleton-Instanz
    des lokalen ``ModelLoader``. Methodenfläche deckt die Aufrufstellen
    im Codebase: ``generate_response``, ``generate_with_tools``,
    ``generate_response_stream``, ``generate_with_grammar``,
    ``repair_response``, ``recover_tool_calls``, ``count_tokens``,
    ``count_messages_tokens``, ``get_max_context_tokens``,
    ``is_model_loaded``, ``get_current_model_name/id``, ``load_model``.
    """

    def __init__(self) -> None:
        self.base_url = os.environ.get("LMSTUDIO_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
        self.api_key = os.environ.get("LMSTUDIO_API_KEY", DEFAULT_API_KEY)
        try:
            self.timeout = int(os.environ.get("LMSTUDIO_TIMEOUT", str(DEFAULT_TIMEOUT)))
        except (TypeError, ValueError):
            self.timeout = DEFAULT_TIMEOUT
        try:
            self._context = int(os.environ.get("LMSTUDIO_CONTEXT", str(DEFAULT_CONTEXT)))
        except (TypeError, ValueError):
            self._context = DEFAULT_CONTEXT
        self._model_name: str = os.environ.get("LMSTUDIO_MODEL", "")
        self._llm_call_count = 0

    # ── Konfig ────────────────────────────────────────────────────────────
    @property
    def model_name(self) -> str:
        """Aktuell konfiguriertes LM-Studio-Modell (oder erzwungenes First)."""
        if not self._model_name:
            self._model_name = self._first_model()
        return self._model_name

    def _first_model(self) -> str:
        """Erstes Modell aus ``/v1/models`` — nur wenn ``LMSTUDIO_MODEL`` leer.

        Sichtbarer Fehler (kein stiller Default): Server down → RuntimeError.
        """
        try:
            r = self._session().get(
                f"{self.base_url}/v1/models",
                timeout=max(5, min(self.timeout, 10)),
            )
            r.raise_for_status()
            data = r.json()
            items = (data or {}).get("data") or []
            if items:
                return str(items[0].get("id", "")) or ""
        except Exception as e:
            raise RuntimeError(
                f"LM-Studio Backend: kein Modell via /v1/models "
                f"(base_url={self.base_url}): {e!r}. "
                f"Setze LMSTUDIO_MODEL explizit oder starte den Server."
            ) from e
        raise RuntimeError(
            f"LM-Studio Backend: /v1/models liefert keine Einträge "
            f"(base_url={self.base_url}). Lade mindestens ein Modell."
        )

    def health_check(self) -> Dict[str, Any]:
        """Nicht-Blockierender Health-Check gegen LM Studio (max 10s)."""
        try:
            r = self._session().get(
                f"{self.base_url}/v1/models", timeout=10
            )
            r.raise_for_status()
            data = r.json() or {}
            models = [m.get("id") for m in (data.get("data") or [])]
            return {"ok": True, "base_url": self.base_url, "models": models}
        except Exception as e:
            return {"ok": False, "base_url": self.base_url, "error": repr(e)}

    def _session(self) -> requests.Session:
        s = requests.Session()
        s.headers["Authorization"] = f"Bearer {self.api_key}"
        return s

    # ── Lade-Semantik (kein-op) ─────────────────────────────────────────
    def load_model(self, *args: Any, **kwargs: Any) -> None:
        """No-Op: LM Studio lädt extern. Aufruf bleibt kompatible."""

    def unload_model(self) -> None:
        """No-Op."""

    def is_model_loaded(self) -> bool:
        """True, wenn LM Studio erreichbar UND mindestens ein Modell geladen."""
        hc = self.health_check()
        return bool(hc.get("ok")) and len(hc.get("models", [])) > 0

    def get_current_model_id(self) -> Optional[str]:
        return self.model_name

    def get_current_model_name(self) -> str:
        return self.model_name

    def set_progress_callback(self, callback: Any) -> None:
        """No-Op: kein Fortschritt (Server läuft extern)."""

    # ── Token-Budget ──────────────────────────────────────────────────────
    def count_tokens(self, text: str) -> int:
        """Heuristik ohne Tokenizer: ``len(text)//4`` (untere Grenze)."""
        if not text:
            return 0
        return max(1, len(str(text)) // 4)

    def count_messages_tokens(self, messages: List[Dict[str, Any]]) -> int:
        total = 0
        for msg in messages or []:
            content = msg.get("content", "")
            if isinstance(content, str) and content:
                total += self.count_tokens(content)
            total += 4  # Overhead pro Message
        return total

    def get_max_context_tokens(self) -> int:
        return self._context

    # ── Kern-API ─────────────────────────────────────────────────────────
    def generate_response(
        self,
        prompt: str = "",
        image_path: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: float = 0.7,
        messages: Optional[List[Dict[str, Any]]] = None,
        stop: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> str:
        """OpenAI-``/v1/chat/completions``-Aufruf.

        * ``messages`` wird bevorzugt, sonst ``prompt`` als User-Message.
        * ``image_path`` wird verworfen (keine Vision via LM Studio-Backend).
        * Fehler → ``"Fehler: LM-Studio Backend ..."`` (lokale Semantik).
        """
        self._llm_call_count += 1
        msgs = list(messages or [])
        if not msgs and prompt:
            msgs = [{"role": "user", "content": prompt}]
        if not msgs:
            return "Fehler: keine Messages übergeben."
        if image_path:
            logger.warning(
                "[LM-Studio] image_path wird verworfen (Backend ohne Vision-Support)"
            )

        body = {
            "model": self.model_name,
            "messages": msgs,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if stop:
            body["stop"] = list(stop)

        try:
            r = self._session().post(
                f"{self.base_url}/v1/chat/completions",
                json=body,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
            choices = data.get("choices") or []
            if not choices:
                return "Fehler: LM-Studio Antwort ohne choices."
            msg = choices[0].get("message") or {}
            return str(msg.get("content") or "").strip()
        except requests.exceptions.RequestException as e:
            logger.error(f"[LM-Studio] generate_response fehlgeschlagen: {e!r}")
            return f"Fehler: LM-Studio Backend nicht erreichbar: {e!r}"
        except Exception as e:  # noqa: BLE001 — laut, nicht still
            logger.error(f"[LM-Studio] generate_response unerwarteter Fehler: {e!r}")
            return f"Fehler: LM-Studio Backend: {e!r}"

    def generate_with_grammar(
        self,
        messages: List[Dict[str, Any]],
        grammar_str: str,
        max_tokens: int = 512,
        temperature: float = 0.1,
    ) -> str:
        """Grammar-Constraint via System-Prompt (kein GBNF-Enforcement).

        LM Studio hat kein GBNF-Backend. Wir injizieren die GBNF-Regeln
        als Prompt-Hinweis und bitten um JSON — Aufrufer validieren ohnehin
        (``date_validator``, ``intent_detector_enhanced``).
        """
        msgs = [dict(m) for m in (messages or [])]
        if msgs and msgs[0].get("role") == "system":
            msgs[0]["content"] = (
                str(msgs[0].get("content", ""))
                + "\n\nWICHTIG: Antworte AUSSCHLIESSLICH mit validem JSON, das der "
                + "folgenden GBNF-Grammar entspricht:\n"
                + str(grammar_str)
            )
        else:
            msgs.insert(0, {
                "role": "system",
                "content": (
                    "WICHTIG: Antworte AUSSCHLIESSLICH mit validem JSON, das der "
                    "folgenden GBNF-Grammar entspricht:\n" + str(grammar_str)
                ),
            })
        raw = self.generate_response(
            messages=msgs, max_tokens=max_tokens, temperature=temperature
        )
        if not raw:
            return ""
        return self._extract_json(raw)

    def generate_with_tools(
        self,
        messages: List[Dict[str, Any]],
        tools: List[Dict[str, Any]],
        tool_choice: str = "auto",
        max_tokens: int = 2048,
        temperature: float = 0.3,
        top_p: float = 0.9,
        top_k: int = 40,
        repeat_penalty: float = 1.1,
        min_p: float = 0.05,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """OpenAI-``tools``-API → Rückgabe ``{content, tool_calls, finish_reason}``.

        * ``top_k`` / ``repeat_penalty`` / ``min_p`` werden verworfen (OpenAI-API kennt diese nicht).
        * Fehler → ``{"content": "Fehler: ...", "tool_calls": None, "finish_reason": "error"}``.
        """
        self._llm_call_count += 1
        body = {
            "model": self.model_name,
            "messages": list(messages or []),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools and tool_choice != "none":
            body["tools"] = tools
            if tool_choice in ("required", "auto"):
                body["tool_choice"] = tool_choice
        if top_p is not None:
            body["top_p"] = top_p

        try:
            r = self._session().post(
                f"{self.base_url}/v1/chat/completions",
                json=body,
                timeout=self.timeout,
            )
            r.raise_for_status()
            data = r.json()
            choices = data.get("choices") or []
            if not choices:
                return {
                    "content": "Fehler: LM-Studio Antwort ohne choices.",
                    "tool_calls": None,
                    "finish_reason": "error",
                }
            choice = choices[0]
            msg = choice.get("message") or {}
            content = str(msg.get("content") or "").strip()
            finish_reason = choice.get("finish_reason", "stop")

            tool_calls = []
            for tc in (msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                name = str(fn.get("name", ""))
                args_raw = fn.get("arguments", "")
                if isinstance(args_raw, str):
                    try:
                        args = json.loads(args_raw) if args_raw else {}
                    except json.JSONDecodeError:
                        args = {"_raw": args_raw}
                else:
                    args = args_raw if isinstance(args_raw, dict) else {}
                tool_calls.append({
                    "id": str(tc.get("id") or f"call_{len(tool_calls)}"),
                    "type": "function",
                    "function": {"name": name, "arguments": args},
                })
            return {
                "content": content,
                "tool_calls": tool_calls or None,
                "finish_reason": finish_reason,
            }
        except requests.exceptions.RequestException as e:
            logger.error(f"[LM-Studio] generate_with_tools fehlgeschlagen: {e!r}")
            return {
                "content": f"Fehler: LM-Studio Backend nicht erreichbar: {e!r}",
                "tool_calls": None,
                "finish_reason": "error",
            }
        except Exception as e:  # noqa: BLE001 — laut
            logger.error(f"[LM-Studio] generate_with_tools unerwarteter Fehler: {e!r}")
            return {
                "content": f"Fehler: LM-Studio Backend: {e!r}",
                "tool_calls": None,
                "finish_reason": "error",
            }

    def generate_response_stream(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 2048,
        temperature: float = 0.7,
        stop: Optional[List[str]] = None,
        is_cancelled: Optional[Any] = None,
        **kwargs: Any,
    ):
        """SSE-Stream aus ``/v1/chat/completions`` mit ``stream=True``.

        Yields Text-Chunk (str). Fehler → loggt + stoppt leise.
        """
        self._llm_call_count += 1
        body = {
            "model": self.model_name,
            "messages": list(messages or []),
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": True,
        }
        if stop:
            body["stop"] = list(stop)

        try:
            r = self._session().post(
                f"{self.base_url}/v1/chat/completions",
                json=body,
                timeout=self.timeout,
                stream=True,
            )
            r.raise_for_status()
            for raw_line in r.iter_lines(decode_unicode=True):
                if is_cancelled is not None and is_cancelled():
                    break
                line = raw_line.decode("utf-8") if isinstance(raw_line, (bytes, bytearray)) else str(raw_line or "")
                if not line or not line.startswith("data:"):
                    continue
                payload = line[len("data:"):].strip()
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                text = delta.get("content")
                if text:
                    yield text
        except Exception as e:  # noqa: BLE001 — laut loggen, Stream endet
            logger.error(f"[LM-Studio] Stream fehlgeschlagen: {e!r}")

    # ── Recovery ─────────────────────────────────────────────────────────
    def recover_tool_calls(
        self, text: str, tools: List[Dict[str, Any]]
    ) -> Optional[List[Dict[str, Any]]]:
        """Erkennt JSON-Block mit ``{"name": ..., "arguments": {...}}``.

        Gilt für LM-Studio-Modelle, die Tool-Calls als Text statt native
        ``tool_calls`` ausgeben.
        """
        if not text or not tools:
            return None
        try:
            obj = self._try_json(text)
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        name = str(obj.get("name", "")).strip()
        valid = {t.get("function", {}).get("name") for t in tools if isinstance(t, dict)}
        if name not in valid:
            return None
        args = obj.get("arguments")
        if not isinstance(args, dict):
            args = {}
        return [{
            "id": "call_recovered_0",
            "type": "function",
            "function": {"name": name, "arguments": args},
        }]

    def repair_response(
        self,
        messages: List[Dict[str, Any]],
        grammar_str: str,
        original_response: str,
        max_tokens: int = 512,
    ) -> str:
        """Neu-Generierung mit Fehlerfeedback aus ``original_response``."""
        msgs = [dict(m) for m in (messages or [])]
        if msgs and msgs[-1].get("role") == "user":
            msgs[-1]["content"] = (
                str(msgs[-1].get("content", ""))
                + "\n\nDie vorherige Antwort war ungültig. "
                "Antworte erneut, diesmal AUSSCHLIESSLICH mit validem JSON."
            )
        else:
            msgs.append({
                "role": "user",
                "content": "Die vorherige Antwort war ungültig. "
                "Antworte erneut, diesmal AUSSCHLIESSLICH mit validem JSON.",
            })
        raw = self.generate_response(
            messages=msgs, max_tokens=max_tokens, temperature=0.0
        )
        return self._extract_json(raw) if raw else ""

    # ── Helpers ─────────────────────────────────────────────────────────
    @staticmethod
    def _try_json(text: str) -> Any:
        t = str(text or "").strip()
        if t.startswith("{") and t.endswith("}"):
            return json.loads(t)
        # Suche den ersten JSON-Block
        for i, ch in enumerate(t):
            if ch == "{":
                # bis passendes }
                depth = 0
                for j in range(i, len(t)):
                    if t[j] == "{":
                        depth += 1
                    elif t[j] == "}":
                        depth -= 1
                        if depth == 0:
                            return json.loads(t[i:j + 1])
        raise ValueError("kein JSON-Block gefunden")

    @classmethod
    def _extract_json(cls, text: str) -> str:
        try:
            obj = cls._try_json(text)
        except Exception:
            return str(text or "").strip()
        return json.dumps(obj, ensure_ascii=False)


__all__ = ["LmStudioBackend"]
