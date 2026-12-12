<!-- last-verified: 2026-12-12 -->

# Agent-Subsysteme seit 1.0.0

Zweck: Karte der Module, die nach Release 1.0.0 (`CHANGELOG.md`) dazugekommen
sind. Stand 2026-12-12. Jede Karte nennt Zweck, öffentliche API,
Konfiguration/Speicher, Tests und die **deklarierten Grenzen** — was (noch)
nicht geliefert ist, steht ausdrücklich dort.

Quellen: Quellcode der Module (AST-Extraktion der Top-Level-API),
`tests/test_<modul>.py`, `requirements.txt`. Interne Arbeitsstände:
[`AGENT_MODULE_WORKDOC_2026-09-25.md`](AGENT_MODULE_WORKDOC_2026-09-25.md),
[`AGENT_SESSION_STORE_WORKDOC.md`](AGENT_SESSION_STORE_WORKDOC.md).

---

## 1. `agent/llm_backend.py` — Backend-Auswahl für die lokale Inference

- **Zweck:** misst verfügbare Backends (LM Studio, Ollama, …) und wählt nach
  Modell-Präferenz, Kontextgröße, Latenz und Kapazität.
- **API:** `LLMBackendSelector`, `BackendCandidate`, `BackendScore`,
  `BackendDecision`, `ProbeResult`; Funktionen `select_backend()`,
  `get_selector()`, `reset_selector()`.
- **Konfiguration:** Umgebungsvariablen `LMSTUDIO_BASE_URL`
  (Default `http://localhost:1234`), `LMSTUDIO_API_KEY` (Platzhalter
  `lm-studio`), `LMSTUDIO_TIMEOUT` (120 s), `LMSTUDIO_CONTEXT` (32768).
  Auswahl-Schalter in `settings.json` unter `llm_backend_selector`
  (`enabled` default `true`).
- **Tests:** `tests/test_llm_backend_selector.py`.
- **Grenzen:** Probe ist ein HTTP-Check gegen die lokale Endpoint; ein
  Backend ohne `/v1/models` wird nicht bewertet. `DEFAULT_API_KEY` ist ein
  Platzhalter, kein Secret.

## 2. `agent/session_store.py` — Dauerhafte Chat-Historie

- **Zweck:** Sessions/Turns strukturiert speichern, durchsuchen, komprimieren
  und nach Relevanz altern lassen (statt Kontext nur im RAM zu halten).
- **API:** `SessionStore`, `Session`, `Turn`, `TurnKind`, `SessionStoreError`,
  `DEFAULT_IMPORTANCE`; `create_session()`, `append_turn()`,
  `search_sessions()`, `summarize_old_turns()`, `compress_to_memory()`,
  `decay_importance()`, `delete_session()`, `export_session_json()`,
  `import_session_json()`, `stats()`, `checkpoint()`.
- **Speicher/Konfiguration:** SQLite `data/sessions.db` (git-ignored);
  `APP_SESSION_STORE_ENABLED` (default `1`), `APP_SESSIONS_DB` als Pfad-Overlay.
- **Tests:** `tests/test_session_store.py`.
- **Grenzen:** Chat-Historie enthält personenbezogene Daten — der Store bleibt
  lokal und ist nicht getrackt; Export (`export_session_json`) ist bewusst ein
  manueller Schritt.

## 3. `agent/skill_store.py` — Wiederverwendbare Fähigkeiten

- **Zweck:** Vorgehenswissen als Markdown-Skills (`config/skills/*.md`) mit
  Triggern, Status und Zähler; Vorschlag aus Transcript, JSON-Import.
- **API:** `SkillStore`, `Skill`, `SkillStatus`, `SkillTrigger`,
  `SkillStoreError`, `SKILL_NAME_RE`; `create_skill()`, `load_skill()`,
  `list_skills()`, `find_matching_skills()`, `update_skill_body()`,
  `set_skill_status()`, `bump_skill()`, `suggest_from_transcript()`,
  `apply_from_json()`, `reextract_triggers()`, `stats()`, `checkpoint()`.
- **Speicher/Konfiguration:** `config/skills/` (versioniert), Overlay über
  `APP_SKILLS_DIR`. Skill-Namen müssen `SKILL_NAME_RE` erfüllen.
- **Tests:** `tests/test_skill_store.py`.
- **Grenzen:** Vorschläge aus Transcripts bleiben Vorschläge, bis sie bestätigt
  werden; keine automatische Löschung.

## 4. `agent/subagent.py` — Parallelarbeit mit Worker-Budget

- **Zweck:** Teilaufgaben an Worker mit eigenem ReAct-Lauf auslagern,
  Ergebnisse zusammenfassen; Budgets gegen Modell-Lock.
- **API:** `SubagentRunner`, `SubagentTask`, `SubagentResult`, `TaskStatus`,
  `WorkerHandle`; `spawn_worker()`, `spawn_worker_daemon()`,
  `build_task_prompt()`, `build_result_summary()`, `truncate_head_tail()`,
  `validate_spawn_args()`.
- **Konfiguration (Defaults im Code):** `DEFAULT_MAX_CONCURRENT = 2`
  (gleichzeitige Worker — die lokale Inference ist durch das CUDA-Lock auf 1
  begrenzt), `DEFAULT_TIMEOUT_SECONDS = 300`, `DEFAULT_MAX_ITERATIONS = 8`.
- **Tests:** `tests/test_subagent.py`.
- **Grenzen:** Worker teilen sich eine Inference-Ressource; Parallelität senkt
  damit nicht die Gesamtlaufzeit, sondern erhöht den Durchsatz bei I/O-lastigen
  Teilschritten.

## 5. `agent/tool_reliability.py` — Retry, Circuit Breaker, Dedupe

- **Zweck:** Tool-Aufrufe gegen transiente Fehler absichern, fehlerhafte
  Tools kurz abschalten, doppelte Aufrufe abfangen, Aufrufe protokollieren.
- **API:** `ToolRetryPolicy`, `retry_with_policy()`,
  `build_retry_policy_from_config()`, `ToolCircuitBreaker`, `CircuitState`,
  `ToolFailure`, `is_transient_error()`, `ToolDedupeCache`,
  `tool_args_fingerprint()`, `ToolCallLogger`, `clean_tool_result()`,
  `truncate_tool_result()`.
- **Eingehängt in:** `agent/tool_profiles.py`, `agent/tool_schemas.py`,
  `agent_toolkit.py`.
- **Konfiguration:** `APP_TOOL_RETRY_ENABLED` (default `1`),
  `APP_TOOL_RETRY_MAX` (default `1` — ein Versuch plus ein Retry).
- **Tests:** `tests/test_tool_reliability.py`.
- **Grenzen:** Retry nur für als transient klassifizierte Fehler;
  nicht-idempotente Tools brauchen eine Dedupe-Whitelist.

## 6. `agent/vault_memory.py` — Lesen/Schreiben der Wissensbasis

- **Zweck:** Notizen der externen Wissensbasis (Vault) lesen und mit
  Bestätigungspflicht schreiben.
- **API:** `VaultMemoryReader`, `VaultMemoryWriter`, `VaultNote`,
  `VaultWriteConsentError`, `DEFAULT_VAULT_ROOT`, `CONSENT_PHRASE`.
- **Konfiguration:** `APP_VAULT_WRITE_ENABLED` (default **`0`** — Schreiben
  aus), `APP_VAULT_ROOT` (Default: lokaler Vault-Pfad des Betreibers).
- **Tests:** `tests/test_vault_memory.py`, `tests/test_vault_write_consent.py`
  (Consent-Pflicht als eigener Test).
- **Grenzen:** Standard ist lesend. Der Default-Root ist ein Betreiberpfad und
  muss für andere Installationen über `APP_VAULT_ROOT` gesetzt werden.

## 7. `agent/browser_tool.py` — Lokal betriebener Browser

- **Zweck:** Navigieren, Snapshot und Aktionen in einem lokalen
  Playwright-Browser, eingebunden in die Tool-Schemas.
- **API:** `BrowserToolConfig`, `BrowserToolSession`, `browser_navigate()`,
  `browser_snapshot()`, `browser_act()`, `load_browser_allowlist()`.
- **Eingehängt in:** `agent_toolkit.py`, `agent/tool_schemas.py`.
- **Konfiguration:** `config/browser_allowlist.json`; mitgelieferte Liste =
  Loopback (`127.0.0.1`, `localhost`, `0.0.0.0`), Fallback im Code identisch.
  Neue Ziele müssen explizit eingetragen werden (Subdomains folgen der
  Domain-Regel). Engine: `playwright>=1.45.0`; die Chromium-Binary kommt
  **nicht** aus der Venv, sondern muss installiert werden:
  `.venv/Scripts/python -m playwright install chromium`.
- **Tests:** `tests/test_browser_tool.py`.
- **Grenzen:** Allowlist ist die einzige Netzgrenze des Tools; Änderungen
  daran sind Sicherheitsänderungen und gehören separat geprüft.

## 8. `agent/scheduler.py` — Zeitjobs

- **Zweck:** deklarierte Jobs (Cron/Ausdruck, natürliche Sprache) dauerhaft
  persistieren und fällige Läufe ausführen.
- **API:** `CronScheduler`, `ScheduledJob`, `JobRun`, `JobState`,
  `ScheduleError`; `load_jobs()`, `compute_next_run()`,
  `schedule_from_natural_language()`, `run_due_jobs()`, `run_scheduler_loop()`,
  `jobs_enabled()`.
- **Abhängigkeit:** `APScheduler>=3.10,<4` (BSD-3-Clause).
- **Speicher:** `config/scheduler_jobs.json` (atomar, git-versioniert);
  Default `DEFAULT_STORE_PATH`.
- **Tests:** `tests/test_scheduler.py`.
- **Grenzen:** **Diese Datei wird nicht ausgeliefert** — ohne
  `config/scheduler_jobs.json` meldet `jobs_enabled()` deaktiviert und das
  Modul bleibt wirkungslos. Der Scheduler ist code-seitig fertig, aber noch
  nicht in Betrieb genommen.

## 9. `finance/scenarios.py` — Was-wäre-wenn-Simulation

- **Zweck:** Szenarien auf den Finanzdaten durchspielen (Action-Folgen,
  Projektionen), ohne die Buchungsdaten anzufassen.
- **API:** `ScenarioEngine`, `WhatIfSimulator`, `ScenarioResult`, `Action`,
  `SimConfig`, `ProjectionPoint`; `build_simulator_from_db()`,
  `scenario_plan_mode_guidance()`.
- **Eingehängt in:** `finance/tools.py`, `finance/tab.py`.
- **Konfiguration:** `FINANZPLANUNG_HOME` (Pfad der Finanzplanung des
  Betreibers).
- **Tests:** `tests/test_finance_scenarios_phase3.py`.
- **Grenzen:** Simulation liest die produktive Datenbasis, schreibt sie aber
  nicht; Projekti onen sind Modellannahmen, keine Buchungsstände.

## 10. Offsite-Absicherung (Skripte)

- `scripts/sqlite_offsite.py`: `sqlite_copy_to_offsite()`,
  `run_integrity_check()`, `run_wal_checkpoint()`, `run_vacuum_into_offsite()`.
- `scripts/model_loader_router.py`: `get_router_models()`,
  `model_exists()`, `resolve_router_model_id()`, `select_router_model()`.
- `scripts/offsite_backup.ps1` / `scripts/offsite_backup.bat`: Einstiegspunkte
  für die geplante Absicherung.
- **Kontext:** die produktiven Datenbanken unterliegen
  [`02_DATENBANKEN.md`](02_DATENBANKEN.md) (Offsite-Kopien, `C:\Users\Tools\
offsite\`). Vor dem ersten produktiven Einsatz der Skripte ist das Backup-Ziel
  explizit zu setzen und ein Restore zu üben.

---

## Querschnitt

- Verkabelung der Module läuft über `agent/react_agent.py`,
  `agent_toolkit.py`, `agent_chatbot_logic.py` und
  `enhanced_streamlit_bot.py`; Tool-Profile/Schemas:
  `agent/tool_profiles.py`, `agent/tool_schemas.py`.
- Neue Abhängigkeiten seit 1.0.0: `playwright>=1.45.0` (Apache-2.0),
  `APScheduler>=3.10,<4` (BSD-3-Clause) — beide AGPL-kompatibel, nachzulesen in
  [`19_LICENSES_AND_COMPLIANCE.md`](19_LICENSES_AND_COMPLIANCE.md) und
  [`../LICENSES.md`](../LICENSES.md).
- Namensraum der Umgebungsvariablen: `APP_*` für Store-Schalter, `LMSTUDIO_*`
  für die Inference-Endpoint, `FINANZPLANUNG_HOME`/`APP_VAULT_ROOT` für
  Betreiberpfade.

## Pflege

Neue Module: Karte ergänzen (API aus dem Code, nicht aus dem Gedächtnis),
`docs/README.md`-Index und `CHANGELOG.md` nachziehen, `last-verified`-Kommentar
aktualisieren.
