# -*- coding: utf-8 -*-
"""P3 (2026-09-25): Browser-Engine (Playwright + Chromium, MS-frei) — Tests.

Deckt ab:
  * Domain-Allowlist VOR dem Laden (127.0.0.1 ✓, example.com ✗, Subdomain ✓)
  * Session-Workflow: navigate → extract → fill → click → close (lebendige Seite)
  * HTTP-Status/404-Gate (DoD #1): 404 als strukturiertes Ergebnis
  * Data-Only-Gate: Ergebnisse tragen data_only=True
  * Fehlerfälle: unbekannte Session, fehlende Parameter, blockierte Domain
  * Privacy: isoliertes leeres Profil (kein Sync/Telemetrie in Launch-Args)
"""
import json
import sys
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.browser_tool import (  # noqa: E402
    BrowserDomainBlockedError,
    BrowserNotAvailableError,
    BrowserSessionClosedError,
    browser_click,
    browser_close,
    browser_close_session,
    browser_extract,
    browser_fill,
    browser_navigate,
    is_browser_available,
    is_domain_allowed,
)

try:
    import playwright  # noqa: F401
    PLAYWRIGHT_AVAILABLE = True
except ImportError:
    PLAYWRIGHT_AVAILABLE = False

REQUIRES_BROWSER = pytest.mark.skipif(
    not PLAYWRIGHT_AVAILABLE,
    reason="Playwright nicht installiert (A/B-Setup: playwright install chromium)",
)


# ---------------------------------------------------------------------------
# Domain-Allowlist (rein deterministisch, ohne Browser)
# ---------------------------------------------------------------------------
class TestDomainAllowlist:
    def test_localhost_allowed(self):
        assert is_domain_allowed("http://localhost:8765/formular") is True

    def test_127_0_0_1_allowed(self):
        assert is_domain_allowed("http://127.0.0.1:8765/missing") is True

    def test_external_domain_blocked(self):
        assert is_domain_allowed("https://example.com/page") is False

    def test_subdomain_of_allowed_is_allowed(self):
        # 127.0.0.1 hat keine Subdomains, aber localhost: api.localhost sollte
        # nach der End-Regel erlaubt sein.
        assert is_domain_allowed("https://api.localhost/x") is True

    def test_spoofed_domain_blocked(self):
        # example.com ist erlaubt; example.com.evil.com NICHT (Suffix-Regel).
        assert is_domain_allowed("https://example.com.evil.attacker.net/") is False

    def test_missing_host_blocked(self):
        assert is_domain_allowed("notaurl") is False
        assert is_domain_allowed("") is False


# ---------------------------------------------------------------------------
# Live-Server + Session-Workflow (DoD #1)
# ---------------------------------------------------------------------------
class _Handler(BaseHTTPRequestHandler):
    submitted: Optional[dict] = None

    def _send(self, status: int, body: str, ctype: str = "text/html"):
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", f"{ctype}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        if self.path == "/formular":
            self._send(200, (
                "<html><head><title>Testformular</title></head>"
                "<body><h1>Testformular</h1>"
                "<form method='POST' action='/formular'>"
                "<input id='name' name='name'><input id='mail' name='mail'>"
                "<button id='submit' type='submit'>Absenden</button>"
                "</form><div id='msg'></div></body></html>"
            ))
        elif self.path == "/missing":
            self._send(404, "<html><body>404 / Seite nicht gefunden.</body></html>")
        else:
            self._send(200, "<html><body>OK</body></html>")

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        body = self.rfile.read(length).decode("utf-8")
        if self.path == "/formular":
            import urllib.parse
            fields = {}
            for pair in body.split("&"):
                if "=" in pair:
                    k, v = pair.split("=", 1)
                    fields[urllib.parse.unquote_plus(k)] = urllib.parse.unquote_plus(v)
            _Handler.submitted = fields
            self._send(200, "<html><body><p>Submitted: ok</p></body></html>")
        else:
            self._send(404, "<html><body>404</body></html>")


class TestBrowserSessionWorkflow:
    @pytest.fixture(autouse=True)
    def server(self):
        _Handler.submitted = None
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        port = httpd.server_address[1]
        t = threading.Thread(target=httpd.serve_forever, daemon=True)
        t.start()
        self.url = f"http://127.0.0.1:{port}"
        yield
        httpd.shutdown()
        browser_close()  # Engine aufräumen (Singleton zurücksetzen)

    @REQUIRES_BROWSER
    def test_navigate_returns_session_and_data_only(self):
        r = browser_navigate(f"{self.url}/formular")
        assert r["success"] is True
        assert "session_id" in r
        assert r["data_only"] is True
        assert r["title"] == "Testformular"

    @REQUIRES_BROWSER
    def test_extract_visible_text(self):
        sid = browser_navigate(f"{self.url}/formular")["session_id"]
        r = browser_extract(sid)
        assert r["success"] is True
        assert "Testformular" in r["text"]
        assert r["data_only"] is True

    @REQUIRES_BROWSER
    def test_fill_confirm_value(self):
        sid = browser_navigate(f"{self.url}/formular")["session_id"]
        r = browser_fill(sid, "#name", "A/B-Tester")
        assert r["success"] is True
        assert r["filled_value"] == "A/B-Tester"

    @REQUIRES_BROWSER
    def test_full_form_workflow_navigate_fill_click(self):
        sid = browser_navigate(f"{self.url}/formular")["session_id"]
        assert browser_fill(sid, "#name", "Hermes-Bot")["success"]
        assert browser_fill(sid, "#mail", "bot@example.local")["success"]
        click = browser_click(sid, "button")
        assert click["success"] is True
        assert "Submitted" in click.get("result_snippet", "")
        assert _Handler.submitted == {"name": "Hermes-Bot", "mail": "bot@example.local"}

    @REQUIRES_BROWSER
    def test_404_error_is_structured(self, caplog):
        with caplog.at_level("WARNING"):
            r = browser_navigate(f"{self.url}/missing")
        assert r["success"] is False
        assert r["error_class"] == "http_error"
        assert r["http_status"] == 404
        assert "404" in r["error"]

    def test_blocked_domain_is_rejected_before_load(self, caplog):
        with caplog.at_level("WARNING"):
            r = browser_navigate("https://example.com/secret")
        assert r["success"] is False
        assert r["error_class"] == "domain_blocked"
        assert not caplog.records or all(
            "BLOCKED" in rec.message for rec in caplog.records
        )

    def test_extract_unknown_session(self):
        r = browser_extract("unbekannt123")
        assert r["success"] is False
        assert r["error_class"] == "session_closed"

    def test_fill_unknown_session(self):
        r = browser_fill("unbekannt123", "#name", "x")
        assert r["success"] is False
        assert r["error_class"] in ("session_closed", "browser_unavailable")

    def test_close_unknown_session_is_idempotent(self):
        r = browser_close_session("unbekannt123")
        assert r["success"] in (True, False)  # darf nicht crashen

    @REQUIRES_BROWSER
    def test_close_session_then_extract_fails(self):
        r = browser_navigate(f"{self.url}/formular")
        sid = r["session_id"]
        assert browser_close_session(sid)["success"] is True
        assert browser_extract(sid)["error_class"] == "session_closed"


# ---------------------------------------------------------------------------
# Privacy-Härtung (Statisch: Launch-Args)
# ---------------------------------------------------------------------------
class TestPrivacyHardening:
    def test_privacy_args_disable_sync_and_breakpad(self):
        from agent.browser_tool import _PRIVACY_ARGS
        joined = " ".join(_PRIVACY_ARGS)
        assert "--disable-sync" in joined
        assert "--disable-breakpad" in joined
        assert "--disable-crash-reporter" in joined

    def test_no_microsoft_edge_binary(self):
        # Die Engine MUSS Chromium (MS-frei) nutzen, nie msedge.
        import agent.browser_tool as bt
        source = Path(bt.__file__).read_text(encoding="utf-8")
        assert "msedge" not in source
        assert "channel=" not in source


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
