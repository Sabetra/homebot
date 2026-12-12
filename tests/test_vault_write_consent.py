"""Tests für den Chat-Consent-Flow des Vault Write-Gates (P1).

Gleiches Muster wie test_permission_consent_flow.py: Toolkit-Stub +
AgentChatbotLogic ohne vollständigen __init__.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_chatbot_logic import AgentChatbotLogic


class _VaultToolkitStub:
    def __init__(self):
        self.pending = {
            "rel_path": "20-wissen/neue-lektion.md",
            "content": "Lektion",
            "action": "create",
            "needs_user_confirmation": True,
            "suggested_user_prompt": "Bestätige mit 'ja, in den Vault schreiben'",
        }
        self.committed = False
        self.cleared = False

    def get_pending_vault_write(self):
        return dict(self.pending) if self.pending else None

    def clear_pending_vault_write(self):
        self.cleared = True
        self.pending = None

    def confirm_vault_write(self):
        self.committed = True
        self.pending = None
        return {
            "success": True,
            "path": "20-wissen/neue-lektion.md",
            "action": "create",
            "bytes_written": 12,
            "post_sha256": "abc123def456abc123def456abc123def456abc123",
        }


def _build() -> AgentChatbotLogic:
    logic = AgentChatbotLogic.__new__(AgentChatbotLogic)
    logic.agent_toolkit = _VaultToolkitStub()  # type: ignore[assignment]
    return logic


def test_vault_write_approved():
    logic = _build()
    reply = logic._try_handle_pending_vault_write_consent("ja, in den Vault schreiben")
    assert reply is not None and "gespeichert" in reply.lower()
    tk = logic.agent_toolkit  # type: ignore[union-attr]
    assert tk.committed is True  # type: ignore[union-attr]
    assert tk.pending is None  # type: ignore[union-attr]


def test_vault_write_denied():
    logic = _build()
    reply = logic._try_handle_pending_vault_write_consent("nein, lass die Finger davon")
    assert reply is not None and "verworfen" in reply.lower()
    tk = logic.agent_toolkit  # type: ignore[union-attr]
    assert tk.cleared is True  # type: ignore[union-attr]
    assert tk.committed is False  # type: ignore[union-attr]


def test_vault_write_neutral_ignored():
    """Unverwandte Eingabe darf das Gate NICHT triggern."""
    logic = _build()
    reply = logic._try_handle_pending_vault_write_consent("was ist das Wetter heute?")
    assert reply is None
    tk = logic.agent_toolkit  # type: ignore[union-attr]
    assert tk.committed is False  # type: ignore[union-attr]
    assert tk.pending is not None  # type: ignore[union-attr]
