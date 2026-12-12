"""
P2: Tool-Call Robustheit (WORKDOC AGENT_MODULE_WORKDOC_2026-09-25, Phase P2).

Kernidee (SOTA-Referenz: Hermes Tool-Loop):
- Nur IDEMPOTENTE Tools werden automatisch wiederholt (Read/Search/Fetch).
  Schreibende Tools (file_writer, save_file, vault_write, code_executor)
  werden NIEMALS automatisch wiederholt — Doppel-Write wäre ein Sicherheitsrisiko.
- Nur TRANSIENTE Fehlerklassen sind retry-bar (Timeout, Connect, 429, 5xx,
  Network). 4xx/404, Sandbox, Consent-Pendings, Schema-Fehler → sofort fatal.
- Kein Silent-Failover: Ein abgelehnter Tool-Call bleibt ein sichtbarer Fehler
  mit error_class — konsistent mit AGENTS.md „keine silent-fallbacks".
- P2.1: Schema-geführte Pflichtparameter-Prüfung VOR dem Handler-Dispatch
  (einheitliches error_class=missing_parameter statt 20 Inline-Varianten).

Umgebung:
- APP_TOOL_RETRY_ENABLED  (Default "1"; "0" deaktiviert Auto-Retries)
- APP_TOOL_RETRY_MAX      (Default 1; Clamp 0..3)
"""

from __future__ import annotations

import logging
import os
import threading
from typing import Any, Callable, Dict, Optional

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════
# RETRY POLICY
# ═══════════════════════════════════════════════════════════════════

#: Tools ohne Seiteneffekte — sicher automatisch wiederholbar.
#: Bewusst NICHT enthalten: file_writer, save_file, vault_write,
#: code_executor, create_diagram, canvas, vision_analyze.
IDEMPOTENT_RETRYABLE_TOOLS = frozenset({
    "web_search",
    "fetch_content",
    "calculator",
    "file_reader",
    "search_files",
    "pdf_extract",
    "vault_list",
    "vault_read",
    "session_search",
    "session_read",
})

#: Transiente Fehlerklassen, die ein erneuter Versuch plausibel heilt.
#: Bewusst NICHT enthalten: http_4xx/http (404 bleibt 404),
#: sandbox_error, missing_parameter, vault_* (Consent/Policy).
RETRYABLE_ERROR_CLASSES = frozenset({
    "timeout",
    "connect",
    "http_429",
    "http_5xx",
    "network_error",
})

_MAX_RETRY_CAP = 3
_RETRYABLE_PENDING_KEYS = (
    "permission_request",
    "pending_permission_request",
    "pending_vault_write",
)


def is_retry_enabled() -> bool:
    """APP_TOOL_RETRY_ENABLED — Default aktiv, "0"/"false" deaktiviert."""
    raw = os.environ.get("APP_TOOL_RETRY_ENABLED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


def get_max_retries() -> int:
    """APP_TOOL_RETRY_MAX — Default 1, geclampet auf 0..3 (Defensive Coding)."""
    try:
        value = int(os.environ.get("APP_TOOL_RETRY_MAX", "1").strip())
    except ValueError:
        return 1
    return max(0, min(_MAX_RETRY_CAP, value))


def is_idempotent_tool(tool_name: str) -> bool:
    """True, wenn das Tool ohne Seiteneffekte wiederholbar ist."""
    return tool_name in IDEMPOTENT_RETRYABLE_TOOLS


def _is_success(result: Any) -> bool:
    return isinstance(result, dict) and bool(result.get("success"))


def _handler_is_zero_arg(handler: Callable[..., Any]) -> bool:
    """Erkennt 0-Argumente-Closures (Toolkit-_invoke) vs. params->dict-Handler."""
    try:
        import inspect
        sig = inspect.signature(handler)
        n_pos = sum(
            1 for p in sig.parameters.values()
            if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)
        )
        return n_pos == 0
    except (TypeError, ValueError):
        return False


def is_retryable_failure(tool_name: str, result: Any) -> bool:
    """Entscheidet, ob ein fehlgeschlagener Tool-Call wiederholt werden DARF.

    Regeln (alle müssen gelten):
      1. Ergebnis ist ein Structured Result (dict) und success=False.
      2. Tool ist idempotent (keine Schreibeffects).
      3. error_class ist transient (Timeout/Connect/429/5xx/Network).
      4. Kein Consent/Permission-Pending hängt — Retry würde den
         Pending-Request doppeln oder umgehen.
    """
    if not isinstance(result, dict) or result.get("success"):
        return False
    if tool_name not in IDEMPOTENT_RETRYABLE_TOOLS:
        return False
    for key in _RETRYABLE_PENDING_KEYS:
        if key in result:
            return False
    return result.get("error_class") in RETRYABLE_ERROR_CLASSES


def classify_result(tool_name: str, result: Any) -> str:
    """Einordnung eines Tool-Ergebnisses für Metriken/Logging.

    Returns:
        "success" | "retryable_error" | "fatal_error"
    """
    if _is_success(result):
        return "success"
    if is_retryable_failure(tool_name, result):
        return "retryable_error"
    return "fatal_error"


# ═══════════════════════════════════════════════════════════════════
# P2.1: PRE-FLIGHT VALIDATION (Schema-geführt, vor dem Handler)
# ═══════════════════════════════════════════════════════════════════

def preflight_error(
    tool_name: str, params: Optional[Dict[str, Any]]
) -> Optional[Dict[str, Any]]:
    """P2.1: Prüft Pflichtparameter (aus den Tool-Schemas) VOR dem Dispatch.

    Returns:
        None, wenn alle Pflichtparameter vorhanden und nicht leer sind.
        Andernfalls ein Structured Error (error_class=missing_parameter)
        mit expliziter Liste der fehlenden Parameter — dieselbe Form,
        die die einzelnen Handler bereits inline erzeugen.
    """
    try:
        # Lazy Import: vermeidet Import-Zeitrunden bei Test-/CLI-Nutzung
        # und hält tool_reliability unabhängig von der Toolkit-Klasse.
        from agent.tool_schemas import get_toolkit_format_schemas
        raw_schemas = get_toolkit_format_schemas()
    except Exception:  # noqa: BLE001 - Schemas dürfen den Tool-Loop nie blockieren
        return None

    # get_toolkit_format_schemas() liefert {tool_name: {description, parameters}}
    schema = raw_schemas.get(tool_name)
    if not isinstance(schema, dict):
        return None
    required = (schema.get("parameters") or {}).get("required") or []
    if not required:
        return None

    params = params or {}
    missing = []
    for key in required:
        value = params.get(key)
        if value is None:
            missing.append(key)
        elif isinstance(value, str) and not value.strip():
            missing.append(key)
    if not missing:
        return None

    logger.info(f"[RELIABILITY] Preflight {tool_name}: fehlende Parameter {missing}")
    return {
        "success": False,
        "error": f"Fehlende Parameter: {', '.join(missing)}",
        "error_class": "missing_parameter",
        "hint": f"Pflichtparameter für '{tool_name}': {', '.join(required)}",
    }


# ═══════════════════════════════════════════════════════════════════
# P2.2: AUTO-RETRY (nur idempotent + transient)
# ═══════════════════════════════════════════════════════════════════

def execute_with_retry(
    handler: Callable[..., Any],
    tool_name: str,
    params: Optional[Dict[str, Any]],
    *,
    max_retries: Optional[int] = None,
    sleep: Optional[Callable[[float], None]] = None,
    metrics: Optional["ToolCallMetrics"] = None,
) -> Any:
    """Führt einen Tool-Handler aus und wiederholt transient fehlgeschlagene
    Aufrufe — aber nur, wenn ``is_retryable_failure()`` es erlaubt.

    Args:
        handler: Der konkrete Tool-Handler ``params -> dict`` (aus
            ``AgentToolkit._handlers``). Kein Rückgriff auf
            ``execute_tool`` — das wäre rekursiv.
        tool_name: Name des Tools (für Policy- und Metrik-Entscheidungen).
        params: Tool-Parameter.
        max_retries: Override (Default: ``get_max_retries()``).
        sleep: Wartezeit-Funktion (Test-Injection; Default: kein Sleep,
            da die Delays bei 0.5s kurz sind — Tests injizieren eine NoOp).
        metrics: Optionale ``ToolCallMetrics`` für Zählung.

    Returns:
        Das (letzte) Handler-Ergebnis. Ein Fehler bleibt ein Fehler:
        Es wird NIE ein Success erfunden (keine silent-fallbacks).
    """
    params = params or {}
    attempts = (get_max_retries() if max_retries is None else max_retries) + 1
    do_sleep = sleep or (lambda _seconds: None)

    last_result: Any = None
    for attempt in range(attempts):
        try:
            # Der Toolkit-übergabe-Pfad übergibt eine 0-Argumente-Closure
            # (_invoke), der Direkt-Testpfad ein params->dict-Handler.
            last_result = handler() if _handler_is_zero_arg(handler) else handler(params)
        except Exception as exc:  # noqa: BLE001 - Handler-Ausnahmen dürfen nie den Loop reißen
            logger.warning(f"[RELIABILITY] {tool_name}: Handler-Ausnahme: {exc}")
            last_result = {
                "success": False,
                "error": str(exc),
                "error_class": "unexpected_error",
            }

        if not is_retryable_failure(tool_name, last_result):
            if metrics:
                metrics.record(tool_name, "success" if _is_success(last_result) else "fatal_error")
            return last_result

        logger.info(
            f"[RELIABILITY] {tool_name}: retrybarer Fehler "
            f"(Versuch {attempt + 1}/{attempts}, class={last_result.get('error_class')})"
        )
        if attempt < attempts - 1:
            if metrics:
                metrics.record_retry()
            do_sleep(0.5 * (2 ** attempt))

    # Loop nur erreichbar, wenn ALLE Versuche retrybar fehlgeschlagen sind.
    if metrics:
        metrics.record(tool_name, "fatal_error")
    return last_result


# ═══════════════════════════════════════════════════════════════════
# METRIKEN (P2.2 / spätere P4.3)
# ═══════════════════════════════════════════════════════════════════

class ToolCallMetrics:
    """Thread-sichere Zähler für Tool-Aufrufe (P2.2, Basis für P4.3).

    Bewusst minimal: Zählung ohne Timing-Statistik — die ReAct-Loop-Metriken
    (state['latency_stats']) bleiben die Quelle für Latenzen.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.calls = 0
        self.success = 0
        self.fatal_errors = 0
        self.retries = 0

    def record(self, _tool_name: str, outcome: str) -> None:
        with self._lock:
            self.calls += 1
            if outcome == "success":
                self.success += 1
            else:
                self.fatal_errors += 1

    def record_retry(self) -> None:
        with self._lock:
            self.retries += 1

    def as_dict(self) -> Dict[str, int]:
        with self._lock:
            return {
                "calls": self.calls,
                "success": self.success,
                "fatal_errors": self.fatal_errors,
                "retries": self.retries,
            }

    def to_log_line(self) -> str:
        d = self.as_dict()
        return (
            f"calls={d['calls']} success={d['success']} "
            f"fatal={d['fatal_errors']} retries={d['retries']}"
        )
