# -*- coding: utf-8 -*-
"""P3 (2026-09-25): Browser-Engine — Playwright + lokales Chromium (MS-frei).

Architektur (aus A/B-Messung 2026-09-25 + Privacy-Korrektur):
  * Engine: Playwright (Apache-2.0) + Playwright-Chromium (BSD-3) — lokal,
    100 % MS-/Google-/Apple-Telemetrie-frei. Kein Edge, kein DuckDuckGo-App.
  * Session-Modell: browser_navigate() öffnet eine LIVE-Seite und gibt eine
    session_id zurück. extract/fill/click arbeiten auf dieser Seite (Formular-
    Workflow bleibt erhalten). browser_close_session() beendet sie.
  * Privacy-Härtung: frisches leeres Profil (kein Login/Sync/Cookies),
    Telemetrie/Crash-Reporter aus, --enable-automation AN (Bot erkennbar).
  * Domain-Allowlist VOR dem Laden: URL geparst + geprüft, BEVOR goto() —
    eine blockierte Domain wird nie geladen.
  * HTTP-Status-Gate: 4xx/5xx als strukturiertes Ergebnis (DoD #1: 404 muss
    erkennbar sein).
  * Data-Only-Gate: Seiteninhalt als DATEN markiert (data_only=True), nie als
    Anweisungen interpretiert — gleiche Schutzlogik wie Video-Subtitle-Gate.

Lizenz: Playwright=Apache-2.0, greenlet/pyee=MIT, Chromium=BSD-3 — alle
AGPL-3.0-kompatibel. Gate: generate_licenses.py → check_licenses.py --strict.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import tempfile
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_CONFIG_PATH = Path(__file__).resolve().parent.parent / "config" / "browser_allowlist.json"
_DEFAULT_ALLOWLIST = ["127.0.0.1", "localhost", "0.0.0.0"]
_PRIVACY_ARGS = [
    "--disable-breakpad",
    "--disable-crash-reporter",
    "--disable-features=Translate,OptimizationHints,MediaRouter",
    "--disable-component-update",
    "--disable-default-apps",
    "--disable-sync",
]
_TIMEOUT_MS = 30_000


class BrowserDomainBlockedError(RuntimeError):
    """Domain nicht in der Allowlist — die Seite wird NICHT geladen."""


class BrowserNotAvailableError(RuntimeError):
    """Playwright/Chromium nicht installiert oder nicht startbar."""


class BrowserSessionClosedError(RuntimeError):
    """Session unbekannt oder bereits geschlossen."""


# ---------------------------------------------------------------------------
# Domain-Allowlist (VOR dem Laden)
# ---------------------------------------------------------------------------
def _load_allowlist() -> list[str]:
    try:
        data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
        domains = data.get("allowed_domains", [])
        if isinstance(domains, list) and domains:
            return [str(d).lower().strip() for d in domains]
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        logger.warning("browser_tool: Allowlist-Config nicht lesbar (%s) → Default", exc)
    return list(_DEFAULT_ALLOWLIST)


def is_domain_allowed(url: str) -> bool:
    try:
        parsed = urllib.parse.urlparse(url)
    except ValueError:
        return False
    host = (parsed.hostname or "").lower().strip(".")
    if not host:
        return False
    for allowed in _load_allowlist():
        if host == allowed or host.endswith("." + allowed):
            return True
    return False


def _check_domain(url: str) -> None:
    if not is_domain_allowed(url):
        host = ""
        try:
            host = (urllib.parse.urlparse(url).hostname or "")
        except ValueError:
            pass
        logger.warning("browser_tool: BLOCKED %s (host=%s)", url, host)
        raise BrowserDomainBlockedError(
            f"Domain '{host}' ist nicht in der Allowlist. "
            f"Erlaubt: {', '.join(_load_allowlist())}"
        )


# ---------------------------------------------------------------------------
# Engine (Singleton, lazy) — Playwright + Chromium, isoliertes leeres Profil
# ---------------------------------------------------------------------------
class BrowserEngine:
    _instance: Optional["BrowserEngine"] = None

    def __new__(cls) -> "BrowserEngine":
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._pw = None
            cls._instance._browser = None
            cls._instance._context = None
            cls._instance._user_data_dir = None
            cls._instance._sessions = {}
        return cls._instance

    def _ensure_started(self) -> None:
        if self._browser is not None and self._browser.is_connected():
            return
        try:
            from playwright.sync_api import sync_playwright
        except ImportError as exc:
            raise BrowserNotAvailableError(
                "Playwright nicht installiert. Installieren: "
                ".venv/Scripts/python -m pip install playwright && "
                ".venv/Scripts/python -m playwright install chromium"
            ) from exc
        try:
            self._pw = sync_playwright().start()
        except Exception as exc:
            raise BrowserNotAvailableError(f"Playwright nicht startbar: {exc}") from exc
        try:
            self._browser = self._pw.chromium.launch(headless=True, args=_PRIVACY_ARGS)
        except Exception as exc:
            self._pw.stop()
            self._pw = None
            raise BrowserNotAvailableError(f"Chromium nicht startbar: {exc}") from exc
        # Frisches, leeres Profil: kein Login, keine Cookies, kein Sync
        self._user_data_dir = tempfile.mkdtemp(prefix="bot6_browser_")
        self._context = self._browser.new_context(
            user_agent=(
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
            ),
            viewport={"width": 1280, "height": 900},
        )
        logger.info("browser_tool: Engine gestartet (isoliertes Profil: %s)", self._user_data_dir)

    def _get_page(self, session_id: str):
        self._ensure_started()
        page = self._sessions.get(session_id)
        if page is None or page.is_closed():
            self._sessions.pop(session_id, None)
            raise BrowserSessionClosedError(
                f"Session '{session_id}' unbekannt — erst browser_navigate() aufrufen."
            )
        return page

    def open_session(self, url: str) -> Dict[str, Any]:
        """Öffnet eine live Seite (Domain-Vorab-Check) und gibt session_id + Status zurück."""
        _check_domain(url)
        self._ensure_started()
        page = self._context.new_page()  # type: ignore[union-attr]
        sid = uuid.uuid4().hex[:12]
        self._sessions[sid] = page
        response = page.goto(url, timeout=_TIMEOUT_MS, wait_until="domcontentloaded")
        http_status = response.status if response is not None else None
        return {"session_id": sid, "http_status": http_status, "title": page.title()}

    def close_session(self, session_id: str) -> None:
        page = self._sessions.pop(session_id, None)
        if page is not None:
            try:
                page.close()
            except Exception:
                pass

    def close(self) -> None:
        for sid in list(self._sessions):
            self.close_session(sid)
        try:
            if self._context is not None:
                self._context.close()
            if self._browser is not None:
                self._browser.close()
            if self._pw is not None:
                self._pw.stop()
        finally:
            self._context = None
            self._browser = None
            self._pw = None
            if self._user_data_dir and os.path.isdir(self._user_data_dir):
                shutil.rmtree(self._user_data_dir, ignore_errors=True)
            self._user_data_dir = None
            self._sessions = {}
            BrowserEngine._instance = None
        logger.info("browser_tool: Engine beendet")


def _engine() -> BrowserEngine:
    return BrowserEngine()


# ---------------------------------------------------------------------------
# Öffentliche Tool-Aktionen (Session-basiert)
# ---------------------------------------------------------------------------
def browser_navigate(url: str) -> Dict[str, Any]:
    """Lädt eine erlaubte URL und öffnet eine live Session (session_id).

    HTTP-Status-Gate: 4xx/5xx wird als strukturiertes Ergebnis gemeldet
    (DoD #1: 404 muss erkennbar sein) — die Session bleibt offen, damit
    Fehlerseiten weiterhin extrahiert/inspeziert werden können.
    """
    try:
        eng = _engine()
        info = eng.open_session(url)
        http_status = info["http_status"]
        result: Dict[str, Any] = {
            "success": True,
            "session_id": info["session_id"],
            "title": info["title"],
            "url": url,
            "http_status": http_status,
            "data_only": True,
        }
        if http_status is not None and http_status >= 400:
            result["success"] = False
            result["error_class"] = "http_error"
            result["error"] = f"HTTP {http_status} für {url}"
        return result
    except BrowserDomainBlockedError as exc:
        return {"success": False, "error": str(exc), "error_class": "domain_blocked",
                "url": url, "data_only": True}
    except BrowserNotAvailableError as exc:
        return {"success": False, "error": str(exc), "error_class": "browser_unavailable",
                "url": url, "data_only": True}


def browser_extract(session_id: str, selector: Optional[str] = None,
                    max_chars: int = 20_000) -> Dict[str, Any]:
    """Extrahiert den sichtbaren Text einer offenen Session (Data-Only)."""
    try:
        page = _engine()._get_page(session_id)
        target = selector if selector else "body"
        text = page.inner_text(target, timeout=10_000)
    except BrowserSessionClosedError as exc:
        return {"success": False, "error": str(exc), "error_class": "session_closed",
                "data_only": True}
    except Exception as exc:
        return {"success": False, "error": str(exc), "error_class": "extract_failed",
                "data_only": True}
    truncated = len(text) > max_chars
    if truncated:
        text = text[:max_chars]
    return {"success": True, "text": text, "truncated": truncated, "data_only": True}


def browser_fill(session_id: str, selector: str, value: str) -> Dict[str, Any]:
    """Füllt ein Formularfeld in der offenen Session."""
    try:
        page = _engine()._get_page(session_id)
        page.fill(selector, value, timeout=10_000)
        actual = page.input_value(selector, timeout=5_000)
    except BrowserSessionClosedError as exc:
        return {"success": False, "error": str(exc), "error_class": "session_closed",
                "data_only": True}
    except Exception as exc:
        return {"success": False, "error": str(exc), "error_class": "fill_failed",
                "data_only": True}
    return {"success": actual == value, "selector": selector,
            "filled_value": actual, "data_only": True}


def browser_click(session_id: str, selector: str) -> Dict[str, Any]:
    """Klickt ein Element in der offenen Session (mit kurzer Wartezeit)."""
    try:
        page = _engine()._get_page(session_id)
        page.click(selector, timeout=10_000)
        page.wait_for_timeout(1_500)
        snippet = page.inner_text("body", timeout=5_000)[:500]
    except BrowserSessionClosedError as exc:
        return {"success": False, "error": str(exc), "error_class": "session_closed",
                "data_only": True}
    except Exception as exc:
        return {"success": False, "error": str(exc), "error_class": "click_failed",
                "data_only": True}
    return {"success": True, "selector": selector, "result_snippet": snippet,
            "data_only": True}


def browser_status(session_id: str) -> Dict[str, Any]:
    """Liefert URL/Titel der offenen Session (DoD #1: Seitenzustand erkennbar)."""
    try:
        page = _engine()._get_page(session_id)
    except BrowserSessionClosedError as exc:
        return {"success": False, "error": str(exc), "error_class": "session_closed",
                "data_only": True}
    return {"success": True, "url": page.url, "title": page.title(), "data_only": True}


def browser_close_session(session_id: str) -> Dict[str, Any]:
    """Schließt eine einzelne Session (Seite)."""
    try:
        _engine().close_session(session_id)
        return {"success": True, "closed_session": session_id}
    except BrowserNotAvailableError as exc:
        return {"success": False, "error": str(exc), "error_class": "browser_unavailable"}


def browser_close() -> Dict[str, Any]:
    """Schließt alle Sessions + Browser-Engine (für Tests / Shutdown)."""
    try:
        _engine().close()
        return {"success": True, "closed": True}
    except Exception as exc:
        return {"success": False, "error": str(exc)}


def is_browser_available() -> bool:
    try:
        import playwright  # noqa: F401
        return True
    except ImportError:
        return False
