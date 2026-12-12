# -*- coding: utf-8 -*-
"""P2.5 — LLM-Backend-Selektor (``APP_LLM_BACKEND``).

Auflösungsreihenfolge bei ``ModelLoader()`` / ``get_model_loader()``:
    1. Explizit gesetztes Singleton (``select_llm_backend``) → wird respektiert
    2. ``APP_LLM_BACKEND`` Env:
         - ``local``    → lokale ``ModelLoader`` (llama.cpp, Default)
         - ``lmstudio`` → ``agent.llm_backend.LmStudioBackend``
    3. Default: ``local`` (Backward-Kompatibilität)

**Kein stiller Failover:** ``lmstudio`` + Server down → lauter
``RuntimeError`` beim ersten LLM-Call (die Backend-Methoden liefern
``"Fehler: ..."``-Strings, wie sie der lokale Pfad auch liefert).

Einschränkung (bewusst): Der Router ersetzt NUR die Singleton-Routing-
Ebene. Module, die ``ModelLoader``-spezifische Interna aufrufen
(``load_model_by_path``, ``_render_chat_template``, ``generate_with_grammar``
auf echten GBNF-Objekten) laufen mit LM Studio nicht — das ist gewollt
und wird laut gemeldet, nicht still umgeleitet.
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Optional

logger = logging.getLogger(__name__)

BACKEND_LOCAL = "local"
BACKEND_LMSTUDIO = "lmstudio"
_VALID_BACKENDS = {BACKEND_LOCAL, BACKEND_LMSTUDIO}

_router_lock = threading.Lock()
_explicit_backend: Optional[Any] = None
_explicit_backend_name: Optional[str] = None


def resolve_backend() -> str:
    """Gibt den konfigurierten Backend-Namen zurück (Default: ``local``).

    Unbekannter Wert → ``RuntimeError`` (laut, kein Default).
    """
    raw = os.environ.get("APP_LLM_BACKEND", BACKEND_LOCAL)
    name = str(raw or "").strip().lower()
    if name in _VALID_BACKENDS:
        return name
    raise RuntimeError(
        f"APP_LLM_BACKEND={raw!r} ist unbekannt. "
        f"Erlaubt: {sorted(_VALID_BACKENDS)}"
    )


def select_llm_backend() -> Any:
    """Liefert die Singleton-Instanz des konfigurierten Backends.

    * ``local`` → das eigentliche ``scripts.model_loader.ModelLoader``
      (Singleton, exakt wie heute).
    * ``lmstudio`` → ein ``LmStudioBackend``-Objekt (prozessweit eine
      Instanz — dieselbe, die alle Aufrufstellen teilen).
    """
    global _explicit_backend, _explicit_backend_name
    with _router_lock:
        # 1) Explizit gesetzter Backend (Tests, UI-Switch)
        if _explicit_backend is not None:
            return _explicit_backend
        # 2) Env
        name = resolve_backend()
        if name == BACKEND_LMSTUDIO:
            if _explicit_backend_name != BACKEND_LMSTUDIO:
                from agent.llm_backend import LmStudioBackend
                _explicit_backend = LmStudioBackend()
                _explicit_backend_name = BACKEND_LMSTUDIO
                logger.info(
                    f"[BACKEND] APP_LLM_BACKEND=lmstudio aktiv — "
                    f"Base-URL={_explicit_backend.base_url}"
                )
            return _explicit_backend
        # local → Default-Pfad (ModelLoader unten)
        return _local_model_loader()


def _local_model_loader() -> Any:
    """Lazy-Import des echten ModelLoaders (meidet zyklische Imports)."""
    from scripts import model_loader as _ml
    return _ml.ModelLoader()


def set_explicit_backend(obj: Optional[Any], name: Optional[str] = None) -> None:
    """Setzt (oder entfernt) den expliziten Backend. Für Tests / UI."""
    global _explicit_backend, _explicit_backend_name
    with _router_lock:
        _explicit_backend = obj
        _explicit_backend_name = name
        if obj is None:
            logger.info("[BACKEND] Expliziter Backend entfernt (Default-Pfad)")


def backend_name() -> str:
    """Gibt den Namen des aktuell aktiven Backends zurück (``local``/``lmstudio``)."""
    return resolve_backend()


def health_check() -> dict:
    """Aktives Backend prüfen: ``{"backend", "ok", "details"}``."""
    if _explicit_backend is not None and _explicit_backend_name == BACKEND_LMSTUDIO:
        return {
            "backend": BACKEND_LMSTUDIO,
            "ok": _explicit_backend.is_model_loaded(),
            "details": _explicit_backend.health_check(),
        }
    return {"backend": BACKEND_LOCAL, "ok": True, "details": "local ModelLoader (Default)"}


__all__ = [
    "BACKEND_LOCAL",
    "BACKEND_LMSTUDIO",
    "resolve_backend",
    "select_llm_backend",
    "set_explicit_backend",
    "backend_name",
    "health_check",
]
