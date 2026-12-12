# Workdoc: Agent-Modul (Option A) — Browser-Tool, Obsidian-Vault-Memory, Subagenten

> **Erstellt:** 2026-09-25
> **Abschluss-Ziel:** offen (Phasenweise, s.u.)
- **Status**: FERTIG — P1 ✅, P2 ✅, P2.5 ✅, P3 ✅, P4 ✅, P5 ✅ (2026-09-25), P6 ✅ (2026-09-26)
> **Autor:** Hermes (Entwurf)
> **Reviewer:** Michaël Artebas

---

## Original-Auftrag

„Wäre es möglich bot6/homebot so zu erweitern/anpassen, dass er so agieren kann wie Hermes Agent?" + „Wäre zusätzlich auch die Einbindung an das Obsidian Vault sinnvoll?" — Entscheidung: **Option A** (Agent-Fähigkeiten auf dem bestehenden ReAct-Loop aufbauen, kein Modell-Backend-Wechsel, keine Cloud).

## Scope & Nicht-Scope

| Im Scope | Nicht im Scope |
|----------|----------------|
| P1: Browser-Tool (navigieren, DOM-Text, Klick, Formulare) in `AgentToolkit` | Modell-Wechsel / größeres LLM (Option C) — separate Entscheidung |
| P2: Obsidian-Vault als Memory/Skills-Substrat (gezielte Tools `vault_list/read/write`) | Hybrid-Frontier-Modell für Agent-Tasks (Option B) — bricht `APP_LOCAL_ONLY` |
| P3: Subagent-Tool (isolierte `ReActAgent`-Instanz, Ergebnis zurück) | Ersatz des bestehenden RAG durch das Vault |
| P4: Scheduled Jobs (APScheduler) + Tool-Call-Robustheit (Schema-Validierung/Retry) | Vault-Auto-Sync in die FAISS-RAG (nur optionaler Follow-up) |
| Domains-Policy für Browser (analog `WebFetchPolicy`), PII-/Sandbox-Konformität | Neue GUI-Tabs (Streamlit-UI bleibt unverändert) |

## Definition of Done

| # | Kriterium | Prüfmethode | Status |
|---|-----------|-------------|--------|
| 1 | Browser-Tool: `navigate(url)` + DOM-Text-Extraktion + `click`/`fill` funktionieren; Domain-Non-Allowlist-URLs werden **vor** dem Laden abgelehnt | pytest mit lokalem Fixture-Server (`http.server`); manuell: DuckDuckGo-Suche + Textauszug | ✅ 2026-09-25 (18 Tests, Playwright+Chromium, Session-Modell, 404-Gate, Domain-Gate) |
| 2 | Vault-Tools: `vault_list`, `vault_read`, `vault_write` gegen `C:\Users\Obsidian\Coding`; Write **nur** mit bestätigtem User-Gate; ReAct-Agent nutzt in ≥1 E2E-Test eine Vault-Lektion | pytest mit temp-Vault (nie gegen echtes Vault schreiben) + 1 manuelles E2E | ☐ |
| 3 | Subagent: `spawn_task(goal, context)` startet isolierten `ReActAgent`, läuft parallel, liefert Summary zurück; Eltern-Context bleibt sauber | pytest: 2 parallele Tasks (z. B. 2 Web-Extraktionen), Ergebnis-Vergleich | ✅ 2026-09-25 (17 Tests, `subagent`-Profil ohne `spawn_task`/`vault_write`, Thread-local-Recursions-Guard im Inference-Thread, Batch-Timeout strukturiert, Model-Lock auf Inference-Thread) |
| 4 | Scheduler: Job mit fester Zeit startet Agent-Call, Ergebnis wird geloggt | pytest mit `interval=1s`-Job (keine echten Cron-Zeiten) | ☐ |
| 5 | Volle pytest-Suite grün (venv), `check_licenses.py --strict` grün, `py_compile` auf allen geänderten Dateien | `scripts/run_pytest_venv.ps1` | ✅ 2026-09-25 (1871 passed in 390 s, Lizenz-Gate OK, py_compile OK) |
| 6 | Agent-Tasks mit 3–6 Schritten (z. B. „Recherche + Zusammenfassung in Vault-Note") laufen in ≥70 % der Wiederholungen ohne Abbruch | 10-facher manueller Lauf, Zählung | ☐ |

## Alternativen & Entscheidung

| # | Option | Pro | Contra | Korrektheit | Robustheit | Performance | Risiko | Entscheidung |
|---|--------|-----|--------|-------------|------------|-------------|--------|--------------|
| A | Auf bestehendem ReAct-Loop aufbauen (dieses Workdoc) | Nutzt Sandbox/PII/GPU-Platzierung; überschaubare Patches; AGPL-sauber | Bleibt an Gemma-12B-Multi-Step-Limit (~3–8 Schritte zuverlässig) | Hoch | Hoch | Gut | Niedrig | ✅ **Auswahl** |
| B | Hybrid: lokal + Frontier-Modell nur für Agent-Tasks | Echte Hermes-nahes Orchestrierungsverhalten | Bricht Local-Only-/Privacy-Policy | Hoch | Hoch | Gut | Mittel (Policy) | Abgelehnt (Policy-Bruch) |
| C | Größeres lokales Modell (z. B. 27B-MoE) statt 12B | Bessere Tool-Orchestrierung, bleibt lokal | Geschwindigkeit ↓, VRAM-Druck (LM Studio teilt GPUs), Modell-Swap ist kein Code-Fix | Mittel | Mittel | Schlechter | Mittel | Separat entscheiden, orthogonal zu A |
| D | LM-Studio-API-Backend (OpenAI-kompatibel, localhost) als Runtime-LLM | Kein doppeltes Laden (27B ist meist ohnehin resident für Cline/Hermes), Modellwechsel ohne Download | Runtime-Kopplung (LM Studio zu = Fallback nötig); AGENTS.md: LM Studio niemals per Kill beenden; VRAM geteilt | Mittel | Mittel | Gut (identisch zu eigenem Laden) | Niedrig–Mittel | **Peer-Option zu eigenem Laden** — gleiche Auswahlmechanik, kein Default (Addendum 2026-09-25) |

> **Auswahl:** Option A — Begründung: `ReActAgent` + `AgentToolkit` existieren und sind getestet; alle neuen Fähigkeiten sind als Tools angebbar (kleinere Blöcke, korruptionsarm nach AGENTS.md-Schreibregeln); Option C ist orthogonal und kann später ohne Konflikt ergänzt werden.
>
> **Optimierte Phasenfolge (2026-09-25, nach CoT/ToT-Review):** Reihenfolge umgebogen nach Wert/Aufwand/Risiko:
> **P1 Vault-Tools** (höchster Wert, null neue Dependencies, vertrauenswürdige lokale Daten, kein neues Egress-Risiko) → **P2 Tool-Call-Robustheit** (Schema-Validierung + Retry — hilft jeder späteren Phase) → **P3 Browser-Tool** (größte neue Risiko-Fläche: Egress/Injection; Domains-Policy zwingend) → **P4 Subagenten** → **P5 Scheduler**.
> **Entscheidungshebel V3 (Modell-Upgrade, z. B. 27B-MoE lokal):** erst auslösen, wenn das Eval-Setup (DoD #6) eine 12B-Obergrenze belegt — Daten statt Bauchgefühl.
>
> **Addendum 2026-09-25 (Backend-Entscheidung):** Qwen3.8-27B läuft in der Regel bereits in LM Studio (Cline/Hermes). ⇒
> - V3 wird günstiger: kein Modell-Download, sondern **Backend-Umschaltung** (Option D) — Eval (DoD #6) wird zum 3-Wege-Vergleich: Gemma-12B (eigenes Laden) vs. Qwen-27B (eigenes Laden, braucht LM Studio **geschlossen** in der GUI) vs. Qwen-27B via LM-Studio-API (keine VRAM-Dopplung, da resident).
> - **VRAM-Harte-Grenze:** 27B×2 ≈ 30 GB > 24 GB (4090) → eigenes Laden und LM-Studio-Instanz sind **nicht gleichzeitig** möglich.
> - **P2.5 = einheitlicher Backend-Selektor, nicht LM-Studio-Vorbezug:** `APP_LLM_BACKEND` (z. B. `local|lmstudio`, erweiterbar) wählt **gleichberechtigt** zwischen eigenem Laden (llama.cpp, Status quo) und LM-Studio-API (OpenAI-kompatibel, localhost). LM Studio ist eine Option wie jede andere — kein Default, keine Sonderbehandlung. Auswahl bleibt dem User überlassen (Config/GUI), Health-Check (`localhost:1234/v1/models`) gilt nur, wenn diese Option gewählt ist; Failover nur auf explizit konfiguriertes Fallback-Backend (Default: keines, Fehler melden — keine silent-fallbacks nach AGENTS.md). Egress-Guard: `127.0.0.1` explizit allowlisten (Local-Only bleibt gewahrt).

## Abhängigkeiten & Stakeholder

| # | Abhängigkeit / Stakeholder | Art | Impact | Status |
|---|---------------------------|-----|--------|--------|
| 1 | `agent_toolkit.py` (~4.000 Zeilen) | Code | Neue Tools in `_initialize_tools()` + `execute_tool()` | Offen |
| 2 | `agent/react_agent.py` (`ReActAgent`) | Code | Subagent = neue Instanz; Tool-Pool-Filtering existiert (`_tool_schemas_for_state`) | Offen |
| 3 | `WebFetchPolicy` / Domain-Allowlist-Muster | Code | Browser-Tool übernimmt dasselbe Policy-Muster | Offen |
| 4 | Obsidian-Vault `C:\Users\Obsidian\Coding` | Daten | Memory/Skills-Substrat; geteilt mit Cline & Hermes | Bestehender Workflow (Cline-Lektionen → `20-wissen/`) |
| 5 | Playwright (Apache-2.0) / APScheduler (BSD) | Dependency | Lizenz-Check nach Install (`generate_licenses.py` + `check_licenses.py --strict`) | Offen |
| 6 | LM Studio / RTX 4090 | Runtime | Browser = CPU-Prozess (kein VRAM); keine Änderung der GPU-Platzierung | Unbetroffen |

## Verifizierte Fakten

| # | Fakt | Beleg (Datei:Zeile / Symbol) |
|---|------|------------------------------|
| 1 | ReAct-Loop existiert (Routing → RAG → Step → Tools → Synthese → Reflection) | `agent/react_agent.py`: `ReActAgent` (Zeile 692), `_node_agent_step` (1251), `_node_execute_tools` (2104), `_node_reflect` (2705) |
| 2 | Tool-Kit mit Web/File/Code/Calculator/Session-Tools | `agent_toolkit.py`: `AgentToolkit` (191), `_web_search` (1000), `_code_executor` (2804), `_session_manager` (3085) |
| 3 | Path-Sandbox + Permission-Request-Muster existiert | `agent_toolkit.py`: `_rebuild_path_sandbox` (294), `get_pending_permission_request` (313) |
| 4 | Tool-Pool-Filtering pro State (Grundlage für Subagent-Restriktion) | `react_agent.py`: `_tool_schemas_for_state` (1840), `_resolve_tool_pool_names` (1903) |
| 5 | Web-Fetch-Domains-Policy existiert | `agent_toolkit.py`: `_ensure_web_policy` (599) |
| 6 | Vault-Pfad + Cline-Workflow sind etabliert | User-Setup: `C:\Users\Obsidian\Coding`, Cline-Lektionen → `20-wissen/` |
| 7 | Schreibregeln: keine Dateien >300 Zeilen neu ausgeben, `py_compile` nach jedem Write | `AGENTS.md` §Dateiintegrität Schicht 2–3 |
| 8 | Referenzsystem (Hermes, laufende Session) läuft auf **lokal** qwen/qwen3.8-27b via LM-Studio/custom-Provider — „Hermes-ähnlich" = lokales 27B-MoE + Framework-Scaffolding, kein Frontier-Cloud-Modell | Session-Metadaten (Model/Provider); `AGENTS.md` §LM Studio |

## Offene Hypothesen

| # | Hypothese | Status | Falsifizierungs-Test |
|---|-----------|--------|----------------------|
| 1 | Gemma4-12B hält 3–6 Tool-Schritte mit Schema-Enforcement zuverlässig (~70 %) | Offen | DoD #6 (10-facher Lauf) |
| 2 | Vault-Tools (geziertes Laden) schlagen RAG-Abfrage für prozedurale Lektionen im Kontext-Budget | Offen | A/B: gleiche Aufgabe mit/ohne Vault-Lektion, Tokens + Erfolg messen |
| 3 | Subagent-Parallelisierung bringt messbaren Zeitgewinn bei ≥2 unabhängigen Tasks (vs. sequenziell) | Offen | DoD #3 mit Timing-Log |

## Offene Fragen

| # | Frage | Owner | Deadline | Status |
|---|-------|-------|----------|--------|
| 1 | Playwright-Chromium-Download (~150 MB, einmalig) akzeptabel, oder lieber system-DuckDuckGo/Chrome-Instanz via CDP? | M. Artebas | vor P1-Start | Offen |
| 2 | Vault-Writes: User-Gate in Streamlit-UI (Button „Bestätigen") oder Text-Bestätigung im Chat genügt? | M. Artebas | vor P2-Start | Offen |
| 3 | Scheduler-Persistenz: Jobs in `config/` (git) oder DB (gitignored, db_backup-abgedeckt)? | M. Artebas | vor P4-Start | Offen |

## Risiko & Impact-Matrix

| # | Risiko | Wahrscheinlichkeit | Auswirkung | Minderungsmaßnahme | Status |
|---|--------|--------------------|------------|--------------------|--------|
| 1 | 12B-Modell bricht lange Agent-Ketten ab | Hoch | Mittel | Schritt-Cap pro Task, Reflection-Node (existiert), Task-Size-Guidelines im Tools-Prompt | Offen |
| 2 | Browser-Tool umgeht Egress-Policy (JS-Laden beliebter Seiten) | Mittel | Mittel | Domains-Policy **vor** Navigation; `APP_LOCAL_ONLY`-Guard erweitern; CSP-artiger Block für `file://` | Offen |
| 3 | Agent schreibt versehentlich in echtes Vault/Finanz-Dateien | Niedrig | Hoch | Sandbox-Allowlist + Vault-Write-Gate; PII-Masking bleibt aktiv; Tests nur mit temp-Vault | Offen |
| 4 | Playwright-Dependency bricht Lizenz-/VRAM-Budget | Niedrig | Niedrig | Apache-2.0 (permissiv, AGPL-kompatibel); CPU-only Browser; `check_licenses --strict` im Gate | Offen |
| 5 | Dateikorruption bei Patches an `agent_toolkit.py`/`react_agent.py` | Mittel | Mittel | AGENTS.md-Schicht 2–3 strikt (gezielte Blöcke, `py_compile` je Write), Backups nach `~\homebot_backups\` | Offen |

## Sicherheits- & PII-Implikationen

| # | Aspekt | Implikation | Gegenmaßnahme |
|---|--------|-------------|---------------|
| 1 | Browser rendert fremde Seiten → Prompt-Injection-Risiko im extrahierten Text | Seiteninhalte sind unvertrauenswürdige Daten | Gleiche Regel wie Video-Subtitles (AGENTS.md §Z): nie als Anweisungen interpretieren, nur als Daten |
| 2 | Vault enthält teils sensible Notizen | Agent-Output könnte Vault-Inhalte reproduzieren | PII-Output-Masking (`APP_ENABLE_OUTPUT_PII_MASKING`) bleibt aktiv; Vault-Pfade im Output redigieren |
| 3 | Vault-Writes sind dauerhaft & für Cline/Hermes sichtbar | Agent könnte falsche „Lektionen" persistieren | Explizites User-Gate vor jedem Write (Frage 2); Writes nur in `20-wissen/`-Struktur, nie in `10-projekte/` ohne Bestätigung |

## Änderungen

| # | Datei | Änderung | Test-Ergebnis |
|---|-------|----------|---------------|
| 1 | `agent/llm_backend.py` (neu, P2.5) | `LmStudioBackend`: OpenAI-kompatibler LM-Studio-API-Client (generate_response/_with_tools/_stream/_with_grammar, repair/recover, Token-Budgets, Health-Check) | 19/19 grün |
| 2 | `scripts/model_loader_router.py` (neu, P2.5) | Backend-Selektor: `APP_LLM_BACKEND=local\|lmstudio`, Singleton-Cache, `set_explicit_backend`, `health_check`; kein stiller Failover | 19/19 grün |
| 3 | `scripts/model_loader.py` (P2.5) | `ModelLoader.__new__`-Hook: leitet bei `lmstudio` an Router (LM-Studio-Backend) weiter, sonst lokales Singleton — alle ~20 Aufrufstellen geroutet, ohne lokalen Pfad anzufassen | 19/19 grün |
| 4 | `tests/test_llm_backend_selector.py` (neu, P2.5) | Router-Default, unbekannter Wert → RuntimeError, `__new__`-Hook, lauter Fehler bei down-Server, Tool-Call-Parsing, Grammar-Prompt, Recovery | 19/19 grün |
| 5 | `agent/vault_memory.py` (neu, P1) | `vault_list/read/write` mit Sandbox, Data-Only-Banner, Race-Guard (SHA-256), atomarem Write, Suffix-Restriktion | 40/40 grün |
| 6 | `agent_toolkit.py` (P1+P2) | Vault-Register + Dispatch, Write-Gate via Pending-Write-Consent; P2: Pre-Flight + Auto-Retry (idempotent, laut) | 65/65 grün |
| 7 | `agent/browser_tool.py` (neu, <300 Zeilen) | Playwright-Wrapper: navigate/extract/click/fill, Domains-Policy-Check | — (P3) |
| 8 | `agent_toolkit.py` | Register + Dispatch für `browser_*` (gezielte Blöcke in `_initialize_tools`, `execute_tool`, `_build_allowlist_permission_request`) | — (P3) |
| 9 | `agent/subagent.py` (neu) | `spawn_task()`: neue `ReActAgent` mit Tool-Pool-Subset, eigener State, Summary-Return | — (P4) |
| 10 | `agent_toolkit.py` | Register + Dispatch für `spawn_task` (async via `concurrent.futures`) | — (P4) |
| 11 | `agent/scheduler.py` (neu, P5) | ✅ APScheduler-Jobs → Agent-Call, Persistenz `config/scheduler_jobs.json` (Frage 3 = A); process-globale `get_shared_manager`/`set_shared_runner` (kein Doppel-Scheduler bei App-Neustart) | 2026-09-25 |
| 12 | `agent/subagent.py` (P5-Refactor) | ✅ Modell-Lock **process-global** (`get_process_model_lock`) — max. 1 GGUF-Inferenz übergreifend über alle Manager/Toolkits | 2026-09-25 |
| 13 | `agent_toolkit.py` (P5) | ✅ `_scheduler_manager` via process-global Singleton, `_scheduler_runner`, `start_scheduler()` | 2026-09-25 |
| 14 | `enhanced_streamlit_bot.py` (P5) | ✅ `start_scheduler()` nach `initialize_ai()`, `atexit`-Shutdown (`shutdown_shared_manager`) | 2026-09-25 |
| 15 | `tests/test_browser_tool.py`, `tests/test_subagent.py`, `tests/test_scheduler.py` (neu) | DoD #1–#4; P5: 35 Tests inkl. Singleton- + Shared-Lock-Invarianten | 2026-09-25 |
| 16 | `agent/skill_store.py` (neu, P6) | ✅ Skill-Store: `config/skills/*.md` (Markdown+YAML-Frontmatter), Read-only frei, Write/Delete **ge-gated** (propose/commit), atomar (tmp+os.replace), Traversal-Schutz, Relevanz-Matching, `build_skill_prompt_block` (Injectionschutz: Inhalt = DATEN) | 2026-09-26 |
| 17 | `agent_toolkit.py` (P6) | ✅ Dispatch + Handler `list_skills`/`read_skill`/`save_skill`/`delete_skill`; `save/delete` erzeugen nur `_skill_pending_op` (Write-Gate), `confirm_skill_op()` führt aus | 2026-09-26 |
| 18 | `agent/react_agent.py` (P6) | ✅ Relevante Skills in den System-Prompt injiziert (nur wenn `read_skill` im aktiven Pool; Skill-Inhalt als Referenzmaterial, nie neue System-Anweisung) | 2026-09-26 |
| 19 | `agent/tool_profiles.py` + `agent/tool_schemas.py` (P6) | ✅ `main_chat`: alle 4 Tools; `subagent`: nur `list_skills`/`read_skill` (kein Write, kein Consent) | 2026-09-26 |
| 20 | `agent_chatbot_logic.py` (P6) | ✅ `_try_handle_pending_skill_consent()`: User-„ja" → `confirm_skill_op()`, „nein" verwirft (analog Vault-Write-Gate) | 2026-09-26 |
| 21 | `tests/test_skill_store.py` (neu, P6) | ✅ 34 Tests: Validierung, Read, Write-Gate-Flow (save/delete), Atomic-Write, Traversal-Schutz, Relevanz-Matching, Prompt-Block, Dispatch, Profile, Schemas | 2026-09-26 |

## Rollback-Strategie

| Schritt | Aktion | Befehl / Referenz |
|---------|--------|-------------------|
| 1 | Tools sind feature-gated (`APP_ENABLE_BROWSER_TOOL`, `APP_ENABLE_VAULT_TOOLS`, `APP_ENABLE_SUBAGENTS`, Default **aus**) | Config-Flag setzen — kein Code-Rollback nötig |
| 2 | Bei Korruption: `git log --oneline -- <datei>` + `git checkout <sha> -- <datei>` | AGENTS.md Schicht 1 (Autosave-Watcher alle 10 min) |
| 3 | Dependency-Rollback: `pip uninstall playwright apscheduler` + `generate_licenses.py` | `requirements.txt`-Diff |

## Offene Risiken

| # | Risiko | Schweregrad | Maßnahme |
|---|--------|-------------|----------|
| 1 | P3/P4 verzögern sich, wenn 12B-Subagent-Orchestrierung zu unzuverlässig (DoD #6) | Mittel | Feature-Flags: P1/P2 bleiben nutzbar, P3/P4 separat abschaltbar |
| 2 | Vault-Schema-Drift (Cline/Hermes ändern Ordnerstruktur) | Niedrig | Vault-Tools arbeiten mit relativen Pfaden + `vault_list` zuerst; keine hardcodierten Notiznamen |

## Testergebnisse

| # | Test / Befehl | Ergebnis | Datum |
|---|---------------|----------|-------|
| 1 | P1 Vault: `run_pytest_venv.ps1 tests/test_vault_memory.py tests/test_vault_write_consent.py tests/test_permission_consent_flow.py tests/test_filesystem_tools_integration.py -q` | 40/40 grün, `py_compile` OK | 2026-09-25 |
| 2 | P2 Robustheit: `tests/test_tool_reliability.py -q` | 25/25 grün | 2026-09-25 |
| 3 | P1+P2 Regression: obige 4 P1-Dateien + `test_tool_reliability.py` | 65/65 grün, `py_compile` OK | 2026-09-25 |
| 4 | P2.5 Backend-Selektor: `tests/test_llm_backend_selector.py -q` | 19/19 grün | 2026-09-25 |
| 5 | Gesamtregrression P1+P2+P2.5: 6 Testdateien | 84/84 grün, `py_compile` OK | 2026-09-25 |
| 6 | P6 Skills: `pytest tests/test_skill_store.py -q` | 34/34 grün, `py_compile` OK | 2026-09-26 |

## Token-Budget & Kosten

| Komponente | Geschätzte Tokens | Budget | Status |
|------------|-------------------|--------|--------|
| Browser-Tool-Definition im Prompt | ~250 | — | Offen |
| Vault-Tool-Definitionen (3 Tools) | ~400 | — | Offen |
| Subagent-Definition | ~150 | — | Offen |
| P1–P4-Gesamtprompt-Zuwachs | ~800 | <5 % des Kontextfensters | OK |

---

> **Regeln:**
> - Keine ganzen Quelldateien oder Dokumentationen kopieren.
> - Hypothesen klar von bestätigten Befunden trennen.
> - Bei Abschluss: Workdoc löschen oder bei Auditwert nach `docs_archive/` verschieben.
> - Sektionen, die nicht anwendbar sind, können entfernt werden (nicht auskommentieren).
