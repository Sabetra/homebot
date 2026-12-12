"""P2: Tool-Call-Robustheit (WORKDOC AGENT_MODULE_WORKDOC_2026-09-25, Phase P2).

Gedeckt:
- Retry-Policy: Idempotenz-Whitelist, transient Fehlerklassen,
  Consent/Pending-Schutz, Env-Flags (APP_TOOL_RETRY_ENABLED/MAX).
- execute_with_retry(): Transient-Fehler heilen, 4xx bleibt fatal,
  Schreibeffecte werden NIE automatisch wiederholt, kein Success erfunden.
- preflight_error(): Schema-geführte Pflichtparameter (missing_parameter).
- Integration: AgentToolkit.execute_tool nutzt Preflight + Retry,
  Sandbox/Permission-Request bleibt unberührt.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pytest

from agent.tool_reliability import (
    IDEMPOTENT_RETRYABLE_TOOLS,
    RETRYABLE_ERROR_CLASSES,
    ToolCallMetrics,
    classify_result,
    execute_with_retry,
    get_max_retries,
    is_idempotent_tool,
    is_retry_enabled,
    is_retryable_failure,
    preflight_error,
)


# ═══════════════════════════════════════════════════════════════════
# 1. Policy: Idempotenz & Fehlerklassen
# ═══════════════════════════════════════════════════════════════════


class TestRetryPolicy:
    def test_write_tools_are_never_retryable(self):
        """Schreibende Tools dürfen NICHT auf der Whitelist stehen."""
        write_tools = {
            "file_writer", "save_file", "vault_write", "code_executor",
            "create_diagram", "canvas", "finance_sql_query",
        }
        assert write_tools.isdisjoint(IDEMPOTENT_RETRYABLE_TOOLS)

    def test_read_tools_are_retryable(self):
        assert is_idempotent_tool("file_reader")
        assert is_idempotent_tool("web_search")
        assert is_idempotent_tool("vault_read")

    def test_retryable_error_classes_are_transient_only(self):
        assert "timeout" in RETRYABLE_ERROR_CLASSES
        assert "http_429" in RETRYABLE_ERROR_CLASSES
        # 404/4xx bleibt fatal — ein Retry heilt keinen fehlenden Pfad.
        assert "http" not in RETRYABLE_ERROR_CLASSES
        assert "http_4xx" not in RETRYABLE_ERROR_CLASSES
        assert "sandbox_violation" not in RETRYABLE_ERROR_CLASSES

    def test_is_retryable_failure_requires_all_conditions(self):
        ok = {"success": False, "error_class": "timeout", "error": "x"}
        assert is_retryable_failure("file_reader", ok) is True
        # Nicht-idempotentes Tool → nein
        assert is_retryable_failure("code_executor", ok) is False
        # Nicht-transiente Fehlerklasse → nein
        assert is_retryable_failure(
            "file_reader", {"success": False, "error_class": "http_4xx"}
        ) is False
        # Erfolg → nein
        assert is_retryable_failure("file_reader", {"success": True}) is False
        # Nicht-dict → nein (defensive)
        assert is_retryable_failure("file_reader", "kaputt") is False

    def test_pending_consent_blocks_retry(self):
        """Ein Pending-Permission/Vault-Request darf nicht gedoppelt werden."""
        with_pending = {
            "success": False,
            "error_class": "timeout",
            "permission_request": {"path": "C:/x"},
        }
        assert is_retryable_failure("file_reader", with_pending) is False
        vault_pending = {
            "success": False,
            "error_class": "timeout",
            "pending_vault_write": {"path": "20-wissen/x.md"},
        }
        assert is_retryable_failure("vault_read", vault_pending) is False


# ═══════════════════════════════════════════════════════════════════
# 2. Env-Flags (APP_TOOL_RETRY_ENABLED / APP_TOOL_RETRY_MAX)
# ═══════════════════════════════════════════════════════════════════


class TestEnvFlags:
    def test_retry_enabled_by_default(self, monkeypatch):
        monkeypatch.delenv("APP_TOOL_RETRY_ENABLED", raising=False)
        assert is_retry_enabled() is True

    def test_retry_can_be_disabled(self, monkeypatch):
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "0")
        assert is_retry_enabled() is False
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "false")
        assert is_retry_enabled() is False
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "1")
        assert is_retry_enabled() is True

    def test_max_retries_default_and_clamp(self, monkeypatch):
        monkeypatch.delenv("APP_TOOL_RETRY_MAX", raising=False)
        assert get_max_retries() == 1
        monkeypatch.setenv("APP_TOOL_RETRY_MAX", "5")
        assert get_max_retries() == 3  # Clamp auf 3
        monkeypatch.setenv("APP_TOOL_RETRY_MAX", "-2")
        assert get_max_retries() == 0
        monkeypatch.setenv("APP_TOOL_RETRY_MAX", "keine Zahl")
        assert get_max_retries() == 1  # Fallback


# ═══════════════════════════════════════════════════════════════════
# 3. execute_with_retry()
# ═══════════════════════════════════════════════════════════════════


class TestExecuteWithRetry:
    def test_transient_failure_heals_on_second_attempt(self):
        calls = []

        def flaky(params):
            calls.append(1)
            if len(calls) == 1:
                return {"success": False, "error": "timeout", "error_class": "timeout"}
            return {"success": True, "result": "ok"}

        result = execute_with_retry(
            flaky, "file_reader", {"file_path": "a"}, max_retries=1, sleep=lambda _s: None
        )
        assert result["success"] is True
        assert len(calls) == 2

    def test_exhausted_retries_keep_last_error(self):
        calls = []

        def always_fails(params):
            calls.append(1)
            return {"success": False, "error": "down", "error_class": "connect"}

        result = execute_with_retry(
            always_fails, "web_search", {"query": "x"}, max_retries=2, sleep=lambda _s: None
        )
        # Fehler bleibt Fehler — kein erfundener Success (keine silent-fallbacks).
        assert result["success"] is False
        assert result["error_class"] == "connect"
        assert len(calls) == 3  # initial + 2 Retries

    def test_non_transient_error_not_retried(self):
        calls = []

        def not_found(params):
            calls.append(1)
            return {"success": False, "error": "404", "error_class": "http_4xx"}

        result = execute_with_retry(
            not_found, "file_reader", {"file_path": "x"}, max_retries=2, sleep=lambda _s: None
        )
        assert result["error_class"] == "http_4xx"
        assert len(calls) == 1

    def test_non_idempotent_tool_never_retried(self):
        calls = []

        def write(params):
            calls.append(1)
            return {"success": False, "error": "timeout", "error_class": "timeout"}

        result = execute_with_retry(
            write, "file_writer", {"content": "x"}, max_retries=2, sleep=lambda _s: None
        )
        assert len(calls) == 1, "Schreibende Tools dürfen nie automatisch wiederholt werden"

    def test_handler_exception_is_captured_not_raised(self):
        def boom(params):
            raise RuntimeError("kaputt")

        result = execute_with_retry(
            boom, "calculator", {"expression": "1+1"}, max_retries=0, sleep=lambda _s: None
        )
        assert result["success"] is False
        assert result["error_class"] == "unexpected_error"

    def test_metrics_recorded(self):
        metrics = ToolCallMetrics()
        calls = []

        def flaky(params):
            calls.append(1)
            if len(calls) == 1:
                return {"success": False, "error": "timeout", "error_class": "timeout"}
            return {"success": True, "result": "ok"}

        execute_with_retry(
            flaky, "file_reader", {}, max_retries=1, sleep=lambda _s: None, metrics=metrics
        )
        d = metrics.as_dict()
        assert d["retries"] == 1
        assert d["success"] == 1
        assert d["fatal_errors"] == 0
        assert d["calls"] == 1


# ═══════════════════════════════════════════════════════════════════
# 4. classify_result()
# ═══════════════════════════════════════════════════════════════════


class TestClassifyResult:
    def test_success(self):
        assert classify_result("file_reader", {"success": True}) == "success"

    def test_retryable(self):
        assert classify_result(
            "web_search", {"success": False, "error_class": "http_5xx"}
        ) == "retryable_error"

    def test_fatal(self):
        assert classify_result(
            "file_reader", {"success": False, "error_class": "http_4xx"}
        ) == "fatal_error"


# ═══════════════════════════════════════════════════════════════════
# 5. preflight_error() (P2.1)
# ═══════════════════════════════════════════════════════════════════


class TestPreflight:
    def test_missing_required_param_detected(self):
        err = preflight_error("file_reader", {})
        assert err is not None
        assert err["error_class"] == "missing_parameter"
        assert "file_path" in err["error"]

    def test_empty_string_counts_as_missing(self):
        err = preflight_error("web_search", {"query": "   "})
        assert err is not None
        assert err["error_class"] == "missing_parameter"

    def test_valid_params_pass(self):
        assert preflight_error("file_reader", {"file_path": "C:/x.txt"}) is None

    def test_unknown_tool_passes(self):
        assert preflight_error("nicht_existierendes_tool", {}) is None


# ═══════════════════════════════════════════════════════════════════
# 6. Integration: AgentToolkit.execute_tool
# ═══════════════════════════════════════════════════════════════════


class TestToolkitIntegration:
    @pytest.fixture()
    def toolkit(self):
        from agent_toolkit import AgentToolkit
        return AgentToolkit()

    def test_execute_tool_preflight_missing_param(self, toolkit, monkeypatch):
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "1")
        result = toolkit.execute_tool("file_reader", {})
        assert result["success"] is False
        assert result["error_class"] == "missing_parameter"

    def test_retry_disabled_respects_env(self, toolkit, monkeypatch):
        """APP_TOOL_RETRY_ENABLED=0 → kein Retry-Pfad (Handler wird 1x aufgerufen)."""
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "0")
        calls = []
        orig = toolkit._file_reader
        toolkit._file_reader = lambda p: (
            calls.append(1),
            {"success": False, "error": "t", "error_class": "timeout"},
        )[1]
        try:
            result = toolkit.execute_tool("file_reader", {"file_path": "C:/Users/x/y.txt"})
        finally:
            toolkit._file_reader = orig
        assert len(calls) == 1
        assert result["success"] is False

    def test_sandbox_violation_not_retried(self, toolkit, monkeypatch):
        """Sandbox-Request bleibt ein strukturierter Consent-Request, kein Retry."""
        monkeypatch.setenv("APP_TOOL_RETRY_ENABLED", "1")
        from agent.path_sandbox import PathSandboxError
        calls = []

        def _raise_sandbox(params):
            calls.append(1)
            raise PathSandboxError("Zugriff außerhalb der Sandbox")

        orig = toolkit._file_reader
        toolkit._file_reader = _raise_sandbox
        try:
            result = toolkit.execute_tool(
                "file_reader", {"file_path": "C:/Dokumente/heimlich_chat.pdf"}
            )
        finally:
            toolkit._file_reader = orig
        assert result["success"] is False
        assert result["error_class"] == "sandbox_violation"
        assert len(calls) == 1, "Sandbox-Request darf nie automatisch wiederholt werden"

    def test_metrics_attribute_exists(self, toolkit):
        assert isinstance(toolkit._tool_metrics, ToolCallMetrics)
