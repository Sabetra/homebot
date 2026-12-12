"""
P8 (2026-10-23): Test-Suite für den Session Store (Rückgriff auf frühere Chats).

Deckung:
- session_store: Schema, new_session/record_turn/read_session, FTS5-Suche
  (Treffer, kein Treffer, exclude_session, Sonderzeichen), list_sessions,
  purge_session, disabled-Flag.
- AgentToolkit: Dispatch-Registrierung session_search/session_read.
- Profile/Schemas: main_chat + subagent enthalten beide Tools, Schemas vorhanden.

Alle Tests laufen gegen eine temporäre DB (APP_SESSIONS_DB), berühren also
nie data/sessions.db.
"""

import sys
from pathlib import Path

import pytest

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from agent import session_store  # noqa: E402


@pytest.fixture
def store(tmp_path, monkeypatch):
    db = tmp_path / "sessions.db"
    monkeypatch.setenv("APP_SESSIONS_DB", str(db))
    monkeypatch.delenv("APP_SESSION_STORE_ENABLED", raising=False)
    session_store.reset_store_for_tests()
    s = session_store.get_store()
    yield s
    s.close()
    session_store.reset_store_for_tests()


# ── Store-Kern ─────────────────────────────────────────────────────────────

def test_schema_created_and_db_at_override_path(store, tmp_path):
    assert (tmp_path / "sessions.db").exists()
    assert store.is_enabled()


def test_record_and_read_roundtrip(store):
    sid = store.new_session(title="Finanzen Oktober")
    store.record_turn(sid, "Wie hoch waren die Mietkosten?", "1.450 EUR im Oktober.")
    store.record_turn(sid, "Und Strom?", "92 EUR.")
    turns = store.read_session(sid)
    assert [t.role for t in turns] == ["user", "assistant", "user", "assistant"]
    assert turns[1].content == "1.450 EUR im Oktober."
    info = store.list_sessions()[0]
    assert info.session_id == sid
    assert info.title == "Finanzen Oktober"
    assert info.turns == 4


def test_search_finds_hit_in_other_session(store):
    s1 = store.new_session()
    s2 = store.new_session()
    store.record_turn(s1, "Welche Schraube für Gipskarton?", "Hohlraumdübel mit M5.")
    store.record_turn(s2, "Wetter morgen?", "Regen.")
    hits = store.search("Gipskarton")
    assert len(hits) == 1
    assert hits[0].session_id == s1
    assert "Gipskarton" in hits[0].content


def test_search_no_hit_returns_empty(store):
    sid = store.new_session()
    store.record_turn(sid, "Hallo", "Hi.")
    assert store.search("Quantenchromodynamik") == []


def test_search_exclude_current_session(store):
    s1 = store.new_session()
    s2 = store.new_session()
    store.record_turn(s1, "Thema Dübel", "Antwort A")
    store.record_turn(s2, "Thema Dübel nochmal", "Antwort B")
    hits = store.search("Dübel", exclude_session=s2)
    assert {h.session_id for h in hits} == {s1}


def test_search_special_chars_do_not_raise(store):
    sid = store.new_session()
    store.record_turn(sid, "C++ oder C# (2026)?", "Kommt drauf an.")
    # FTS5-Syntaxzeichen in der Query dürfen keinen OperationalError auslösen
    for q in ['C++', 'c# (2026)', '"unterminated', 'a AND', 'NOT', '*', '']:
        store.search(q)


def test_search_limit(store):
    sid = store.new_session()
    for i in range(7):
        store.record_turn(sid, f"Frage {i} über Kaffee", f"Antwort {i}")
    assert len(store.search("Kaffee", limit=3)) == 3


def test_purge_session_removes_turns_and_fts(store):
    sid = store.new_session()
    store.record_turn(sid, "Geheime Notiz Alpha", "ok")
    assert store.search("Alpha")
    store.purge_session(sid)
    assert store.search("Alpha") == []
    assert store.read_session(sid) == []
    assert store.list_sessions() == []


def test_empty_turns_are_ignored(store):
    sid = store.new_session()
    store.record_turn(sid, "   ", "")
    assert store.read_session(sid) == []


def test_disabled_flag_makes_store_noop(tmp_path, monkeypatch):
    monkeypatch.setenv("APP_SESSIONS_DB", str(tmp_path / "x.db"))
    monkeypatch.setenv("APP_SESSION_STORE_ENABLED", "0")
    session_store.reset_store_for_tests()
    s = session_store.get_store()
    try:
        assert not s.is_enabled()
        sid = s.new_session()
        s.record_turn(sid, "a", "b")
        assert s.search("a") == []
        assert s.read_session(sid) == []
        assert not (tmp_path / "x.db").exists()
    finally:
        s.close()
        session_store.reset_store_for_tests()


# ── Toolkit / Profile / Schemas ────────────────────────────────────────────

def test_toolkit_dispatch_and_handlers(store):
    from agent_toolkit import AgentToolkit

    tk = AgentToolkit()
    sid = store.new_session()
    store.record_turn(sid, "Frage zu Pomorie", "Schwarzmeerküste, Bulgarien.")

    res = tk.execute_tool("session_search", {"query": "Pomorie"})
    assert res["success"] is True
    assert res["count"] == 1
    assert res["hits"][0]["session_id"] == sid

    res = tk.execute_tool("session_read", {"session_id": sid})
    assert res["success"] is True
    assert len(res["turns"]) == 2

    res = tk.execute_tool("session_search", {})
    assert res["success"] is False
    assert res["error_class"] == "missing_parameter"


def test_profiles_and_schemas_contain_session_tools():
    from agent.tool_profiles import TOOL_PROFILES
    from agent.tool_schemas import get_tool_schema_by_name

    for prof in ("main_chat", "subagent"):
        allowed = TOOL_PROFILES[prof].allowed_tools
        assert "session_search" in allowed
        assert "session_read" in allowed

    for name in ("session_search", "session_read"):
        schema = get_tool_schema_by_name(name)
        assert schema is not None
        assert schema["function"]["name"] == name
