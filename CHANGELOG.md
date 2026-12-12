# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased] - 2026-12-12

### Added
- Agent subsystems (map with API, configuration and declared limits:
  `docs/10_AGENT_SUBSYSTEMS.md`): `agent/llm_backend.py` (local backend
  selection for LM Studio/Ollama by model, context, latency, capacity),
  `agent/session_store.py` (SQLite chat history: search, summarisation,
  importance decay, JSON export/import), `agent/skill_store.py` (Markdown
  skills with triggers and status), `agent/subagent.py` (worker tasks with
  concurrency/time/iteration budgets), `agent/tool_reliability.py` (retry
  policy, circuit breaker, call dedupe, call log), `agent/vault_memory.py`
  (knowledge-base read/write behind an explicit consent gate),
  `agent/browser_tool.py` (local Playwright browser behind a host allowlist),
  `agent/scheduler.py` (persisted time jobs).
- `finance/scenarios.py` — what-if simulation over the finance data
  (`ScenarioEngine`, `WhatIfSimulator`), wired into `finance/tools.py` and
  `finance/tab.py`.
- Offsite and model-routing tooling: `scripts/sqlite_offsite.py`,
  `scripts/model_loader_router.py`, `scripts/offsite_backup.ps1`,
  `scripts/offsite_backup.bat`.
- `config/browser_allowlist.json` — loopback-only default for browser tooling.
- Twelve new test modules covering the subsystems above plus finance backup
  sourcing, reranker VRAM budget and vault write consent.
- 47 new i18n keys per locale (`de`, `en`, `bg`).
- Dependencies: `playwright>=1.45.0` (Apache-2.0), `APScheduler>=3.10,<4`
  (BSD-3-Clause) — both AGPL-compatible, inventoried in `LICENSES.md`.
- Documentation: `docs/10_AGENT_SUBSYSTEMS.md` plus index entries in
  `docs/README.md`, `docs/00_CONTEXT_MASTER.md` and a pointer section in
  `docs/01_ARCHITECTURE_DEEP_DIVE.md`; `CONTRIBUTING.md` gained a
  "Gate-Umgebung" section (hook activation, venv selection, test temp dir).

### Changed
- Agent wiring for the new subsystems: `agent/react_agent.py`,
  `agent_toolkit.py`, `agent_chatbot_logic.py`, `agent/tool_profiles.py`,
  `agent/tool_schemas.py`, `enhanced_streamlit_bot.py`.
- Finance and wellbeing stores adjusted: `finance/consistency.py`,
  `finance/db_schema.py`, `finance/extractor.py`, `finance/tools.py`,
  `finance/tab.py`, `database/finance_repair.py`, `wellbeing/wellbeing_db.py`,
  `utils/db_path_resolver.py`, `agent/reranker.py`.

### Fixed
- `pytest.ini`: `basetemp` is not an ini option in pytest 9 any more, so the
  entry was reported as "Unknown config option" and ignored — every run (and
  with it the pre-commit gate) fell back to `C:\Temp`, which produced 683
  `PermissionError` false failures after a Windows update. The base directory
  is now chosen at runtime by
  `scripts/run_release_quality_gate.py::_pytest_basetemp()` (`F:\pytest-tmp`
  when the drive is mounted, otherwise `monitoring/tmp/pytest-tmp`).
- `agent/path_sandbox.py`: OS access errors raised while probing paths
  (`resolve(strict=True)` on protected directories such as
  `C:\Windows\System32\config`) escaped as `PermissionError` instead of
  `PathSandboxError`, crashing callers that only catch the latter. Path
  resolution is now fail-closed via `_realpath()`.
- `tests/test_path_sandbox_sota.py`: symlink tests skip when the process lacks
  symlink privileges (Windows: administrator or developer mode) instead of
  failing the release gate on a normal worker box.

### Removed
- `feedback_data/user_feedback.json` — runtime feedback store is no longer
  tracked; samples live in `config/extended_feedback_sample.json`.

### Security
- Path sandbox: unresolvable/unreadable paths are rejected as sandbox
  violations instead of leaking OS exceptions (fail-closed).
- Browser tooling ships a loopback-only allowlist; any other target must be
  added explicitly to `config/browser_allowlist.json`.
- Vault write access stays disabled by default (`APP_VAULT_WRITE_ENABLED=0`)
  and requires an explicit confirmation phrase.

## [1.0.0] - 2026-08-31

### Added
- English-first `README.md` as public landing page (features, setup, privacy
  model, dual-GPU placement, i18n).
- `CODE_OF_CONDUCT.md` (project code of conduct).
- `CHANGELOG.md` (this file).
- `scripts/check_release_hygiene.py` — deterministic public-repo hygiene gate
  (machine-specific paths, sensitive tracked files, secret patterns,
  required release files).
- `assets/screenshots/` with the capture checklist (`assets/screenshots/README.md`).
- `*.example` templates for machine-specific state (e.g. `.db_root.example`).

### Changed
- `scripts/run_pytest_venv.ps1` and the pre-commit hook now select the first
  *working* virtualenv (production venv first, pytest-import check) instead of
  the first existing one — fixes misleading gate failures caused by a stale
  `.venv`.
- Active docs and scripts now use portable paths (no machine-specific
  `C:\Users\...` references); the two remaining `.gitignore` comment lines
  were made portable as well.
- `AGENTS.md` documentation hierarchy and conventions refreshed for the
  public release.

### Fixed
- `code_executor_engine.py`: the embedded worker template referenced `logger`
  without importing `logging`, which crashed the Plotly fallback path in
  environments without `plotly` installed (4 call sites removed/replaced).
- Plotly fallback now writes errors to `captured_err`, consistent with the
  matplotlib path.

### Security & Privacy
- Local-only runtime: no cloud LLM calls on the production path.
- `settings.json`, `monitoring/`, `.continue/`, `data/`, virtualenvs and all
  machine-specific runtime state are git-ignored and untracked.
- `feedback_data/user_feedback.json` is a PII-free sample only.
- PII protection via `pii_protection/`; finance data stays local.
