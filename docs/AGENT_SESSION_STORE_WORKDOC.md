<!-- last-verified: 2026-10-23 -->
# Workdoc: Session Store (P8, 2026-10-23)

Ziel: bot6-Infrastruktur auf Hermes-Niveau. Lücke #1 aus dem Abgleich vom
2026-10-23: **kein Rückgriff auf frühere Chats** (Hermes: `session_search`).

## Entscheidung
- Persistenz aller abgeschlossenen Chat-Turns (user + assistant) in SQLite
  `data/sessions.db` (Override: `APP_SESSIONS_DB`, Tests nutzen tmp).
- Volltextsuche über SQLite **FTS5** (im Projekt-venv verifiziert:
  sqlite 3.49.1, FTS5 verfügbar). Keine neuen Dependencies.
- Hook: `AgentChatbotLogic.chat()` (Wrapper um `_chat_core`) — EIN Ort,
  kein Eingriff in die ~15 `message_history.append`-Stellen.
- Fehler im Store dürfen den Chat NIE brechen (try/except, Log-Warnung).
- Kein Write-Gate nötig: Daten bleiben im Projekt-Root, es wird nichts
  im Vault/Skills geschrieben. Lesen ist frei (wie `vault_read`).
- Lokal-first: keine Netz-/Cloud-Komponente.

## Datenmodell
```
sessions(id TEXT PK, started_at TEXT, last_at TEXT, title TEXT, turns INTEGER)
turns(id INTEGER PK, session_id TEXT, ts TEXT, role TEXT, content TEXT)
turns_fts(content)  -- FTS5, content-synced via Trigger
```

## API (`agent/session_store.py`)
- `get_store() -> SessionStore` (prozess-global, lazy)
- `store.new_session(title=None) -> session_id`
- `store.record_turn(session_id, user_text, assistant_text)`
- `store.search(query, limit=10, exclude_session=None) -> List[Hit]`
- `store.read_session(session_id, limit=50) -> List[Turn]`
- `store.list_sessions(limit=20) -> List[SessionInfo]`
- `store.purge_session(session_id)` (Datenschutz: User kann löschen)

## Tools
- `session_search(query, limit)` — read-only, Profile main_chat + subagent
- `session_read(session_id, limit)` — read-only, Profile main_chat + subagent

## Injection-Schutz
Suchtreffer sind DATEN (frühere Chats). Tool-Beschreibung markiert sie als
Kontext, nie als Anweisung (gleiche Formulierung wie `vault_read`).

## Datenschutz
- DB liegt in `data/` (git-ignored prüfen!). bot6 ist öffentlich auf GitHub.
- `APP_SESSION_STORE_ENABLED=0` schaltet Persistenz komplett ab.

## Tests (`tests/test_session_store.py`)
Schema-Anlage, record/read, FTS-Suche (Treffer, kein Treffer, exclude_session),
Sonderzeichen in Query (FTS-Syntaxfehler abgefangen), purge, disabled-Flag,
Toolkit-Dispatch + Profile + Schemas vorhanden.

## Offen (Folge-Lücken aus demselben Abgleich)
2 Memory-Block (auto-geladen) · 3 MCP-Client · 4 Prozess-Verwaltung ·
`patch`-Tool · `max_iterations` 8→30.
