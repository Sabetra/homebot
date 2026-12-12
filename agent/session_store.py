"""
Session Store (P8, 2026-10-23)
==============================
Rückgriff auf frühere Chats für homebot (analog Hermes' ``session_search``).

Design-Grundsätze (Workdoc docs/AGENT_SESSION_STORE_WORKDOC.md):
- PERSISTENZ: abgeschlossene Turns (user + assistant) in SQLite
  ``data/sessions.db`` (Override ``APP_SESSIONS_DB``; Tests nutzen tmp).
- SUCHE: SQLite FTS5 (im Projekt-venv verifiziert), Query wird in sichere
  Phrasen-Tokens zerlegt → FTS-Syntaxzeichen des Users können nicht brechen.
- NIE den Chat brechen: alle Store-Fehler werden geloggt, nicht geworfen.
- ABSCHALTBAR: ``APP_SESSION_STORE_ENABLED=0`` → reiner No-Op, keine Datei.
- INJECTION-SCHUTZ: Treffer sind DATEN (frühere Chats), nie Anweisungen.
- LOKAL-FIRST: keine Netz-/Cloud-Komponente, keine neuen Dependencies.
- PROZESS-GLOBAL: ein Store pro Prozess (``get_store()``), thread-safe per Lock.
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_DB = _PROJECT_ROOT / "data" / "sessions.db"

_MAX_CONTENT_CHARS = 20_000
_SNIPPET_CHARS = 240


# ── Datentypen ─────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Turn:
    turn_id: int
    session_id: str
    ts: str
    role: str
    content: str


@dataclass(frozen=True)
class SessionInfo:
    session_id: str
    started_at: str
    last_at: str
    title: Optional[str]
    turns: int


@dataclass(frozen=True)
class Hit:
    turn_id: int
    session_id: str
    ts: str
    role: str
    content: str      # gekürzter Treffer-Ausschnitt
    session_title: Optional[str]


# ── Hilfsfunktionen ────────────────────────────────────────────────────────

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _enabled_from_env() -> bool:
    raw = os.environ.get("APP_SESSION_STORE_ENABLED", "1").strip().lower()
    return raw not in ("0", "false", "no", "off", "")


def _db_path_from_env() -> Path:
    raw = os.environ.get("APP_SESSIONS_DB", "").strip()
    return Path(raw) if raw else _DEFAULT_DB


_TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def build_fts_query(user_query: str) -> str:
    """Zerlegt eine freie User-Query in sichere FTS5-Phrasen-Tokens.

    Jedes Wort wird in Anführungszeichen gesetzt (→ Literal, keine Operatoren),
    Tokens werden implizit per AND verknüpft. ``C++``/``c#``/``AND``/``*``
    können so keinen OperationalError mehr auslösen. Leer → "".
    """
    tokens = _TOKEN_RE.findall(user_query or "")
    tokens = [t for t in tokens if t]
    if not tokens:
        return ""
    return " ".join(f'"{t}"' for t in tokens)


def _snippet(text: str, query_tokens: List[str], width: int = _SNIPPET_CHARS) -> str:
    if len(text) <= width:
        return text
    low = text.lower()
    pos = -1
    for tok in query_tokens:
        pos = low.find(tok.lower())
        if pos >= 0:
            break
    if pos < 0:
        return text[:width].rstrip() + " …"
    start = max(0, pos - width // 3)
    end = min(len(text), start + width)
    prefix = "… " if start > 0 else ""
    suffix = " …" if end < len(text) else ""
    return prefix + text[start:end].strip() + suffix


# ── Store ──────────────────────────────────────────────────────────────────

class SessionStore:
    """SQLite-basierter Chat-Verlaufsspeicher mit FTS5-Suche."""

    def __init__(self, db_path: Optional[Path] = None, enabled: Optional[bool] = None):
        self._enabled = _enabled_from_env() if enabled is None else bool(enabled)
        self._db_path = Path(db_path) if db_path else _db_path_from_env()
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        if self._enabled:
            try:
                self._open()
            except Exception as exc:  # pragma: no cover - defensiv
                logger.warning("SessionStore deaktiviert (Open fehlgeschlagen): %s", exc)
                self._enabled = False
                self._conn = None

    # ── Lifecycle ──

    def _open(self) -> None:
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS sessions (
                id         TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                last_at    TEXT NOT NULL,
                title      TEXT,
                turns      INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE IF NOT EXISTS turns (
                id         INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                ts         TEXT NOT NULL,
                role       TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content    TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_turns_session ON turns(session_id, id);
            CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
                content, content='turns', content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            );
            CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
                INSERT INTO turns_fts(rowid, content) VALUES (new.id, new.content);
            END;
            CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
                INSERT INTO turns_fts(turns_fts, rowid, content)
                VALUES ('delete', old.id, old.content);
            END;
            """
        )
        conn.commit()
        self._conn = conn

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                finally:
                    self._conn = None

    def is_enabled(self) -> bool:
        return self._enabled and self._conn is not None

    def _db(self) -> sqlite3.Connection:
        """Verbindung für Aufrufer, die is_enabled() bereits geprüft haben."""
        conn = self._conn
        if conn is None:  # pragma: no cover - durch is_enabled() ausgeschlossen
            raise RuntimeError("SessionStore nicht geöffnet")
        return conn

    @property
    def db_path(self) -> Path:
        return self._db_path

    # ── Schreiben ──

    def new_session(self, title: Optional[str] = None) -> str:
        sid = uuid.uuid4().hex[:16]
        if not self.is_enabled():
            return sid
        ts = _now()
        try:
            with self._lock:
                self._db().execute(
                    "INSERT INTO sessions(id, started_at, last_at, title, turns) VALUES (?,?,?,?,0)",
                    (sid, ts, ts, (title or None)),
                )
                self._db().commit()
        except Exception as exc:
            logger.warning("SessionStore.new_session fehlgeschlagen: %s", exc)
        return sid

    def record_turn(self, session_id: str, user_text: str, assistant_text: str) -> bool:
        """Speichert ein user/assistant-Paar. Leere Texte werden ignoriert."""
        if not self.is_enabled() or not session_id:
            return False
        rows = []
        for role, text in (("user", user_text), ("assistant", assistant_text)):
            if isinstance(text, str) and text.strip():
                rows.append((session_id, _now(), role, text.strip()[:_MAX_CONTENT_CHARS]))
        if not rows:
            return False
        try:
            with self._lock:
                cur = self._db().cursor()
                # Session anlegen, falls sie über einen fremden Pfad entstand
                cur.execute(
                    "INSERT OR IGNORE INTO sessions(id, started_at, last_at, title, turns) VALUES (?,?,?,NULL,0)",
                    (session_id, rows[0][1], rows[0][1]),
                )
                cur.executemany(
                    "INSERT INTO turns(session_id, ts, role, content) VALUES (?,?,?,?)", rows
                )
                cur.execute(
                    "UPDATE sessions SET last_at=?, turns=turns+? WHERE id=?",
                    (rows[-1][1], len(rows), session_id),
                )
                self._db().commit()
            return True
        except Exception as exc:
            logger.warning("SessionStore.record_turn fehlgeschlagen: %s", exc)
            return False

    def purge_session(self, session_id: str) -> bool:
        if not self.is_enabled():
            return False
        try:
            with self._lock:
                self._db().execute("DELETE FROM turns WHERE session_id=?", (session_id,))
                self._db().execute("DELETE FROM sessions WHERE id=?", (session_id,))
                self._db().commit()
            return True
        except Exception as exc:
            logger.warning("SessionStore.purge_session fehlgeschlagen: %s", exc)
            return False

    # ── Lesen ──

    def search(self, query: str, limit: int = 10, exclude_session: Optional[str] = None) -> List[Hit]:
        if not self.is_enabled():
            return []
        fts = build_fts_query(query)
        if not fts:
            return []
        limit = max(1, min(int(limit or 10), 50))
        tokens = _TOKEN_RE.findall(query or "")
        sql = (
            "SELECT t.id, t.session_id, t.ts, t.role, t.content, s.title "
            "FROM turns_fts f JOIN turns t ON t.id = f.rowid "
            "JOIN sessions s ON s.id = t.session_id "
            "WHERE turns_fts MATCH ? "
        )
        params: list = [fts]
        if exclude_session:
            sql += "AND t.session_id != ? "
            params.append(exclude_session)
        sql += "ORDER BY bm25(turns_fts), t.id DESC LIMIT ?"
        params.append(limit)
        try:
            with self._lock:
                rows = self._db().execute(sql, params).fetchall()
        except sqlite3.OperationalError as exc:
            logger.warning("SessionStore.search FTS-Fehler (Query=%r): %s", query, exc)
            return []
        except Exception as exc:
            logger.warning("SessionStore.search fehlgeschlagen: %s", exc)
            return []
        return [
            Hit(
                turn_id=r[0], session_id=r[1], ts=r[2], role=r[3],
                content=_snippet(r[4], tokens), session_title=r[5],
            )
            for r in rows
        ]

    def read_session(self, session_id: str, limit: int = 50) -> List[Turn]:
        if not self.is_enabled() or not session_id:
            return []
        limit = max(1, min(int(limit or 50), 500))
        try:
            with self._lock:
                rows = self._db().execute(
                    "SELECT id, session_id, ts, role, content FROM turns "
                    "WHERE session_id=? ORDER BY id DESC LIMIT ?",
                    (session_id, limit),
                ).fetchall()
        except Exception as exc:
            logger.warning("SessionStore.read_session fehlgeschlagen: %s", exc)
            return []
        rows.reverse()  # chronologisch, aber die letzten ``limit`` Turns
        return [Turn(*r) for r in rows]

    def list_sessions(self, limit: int = 20) -> List[SessionInfo]:
        if not self.is_enabled():
            return []
        limit = max(1, min(int(limit or 20), 200))
        try:
            with self._lock:
                rows = self._db().execute(
                    "SELECT id, started_at, last_at, title, turns FROM sessions "
                    "WHERE turns > 0 ORDER BY last_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        except Exception as exc:
            logger.warning("SessionStore.list_sessions fehlgeschlagen: %s", exc)
            return []
        return [SessionInfo(*r) for r in rows]


# ── Prozess-globaler Zugriff ───────────────────────────────────────────────

_STORE: Optional[SessionStore] = None
_STORE_LOCK = threading.Lock()


def get_store() -> SessionStore:
    """Einziger Zugriffspunkt (prozess-global, lazy) — analog get_shared_manager()."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is None:
            _STORE = SessionStore()
        return _STORE


def reset_store_for_tests() -> None:
    """Nur für Tests: globalen Store schließen und verwerfen."""
    global _STORE
    with _STORE_LOCK:
        if _STORE is not None:
            try:
                _STORE.close()
            except Exception:
                pass
        _STORE = None
