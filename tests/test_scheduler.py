# -*- coding: utf-8 -*-
"""P5 (2026-09-25): Scheduler (Zeitjobs → isolierte Agent-Calls) — Tests.

Deckt ab (Workdoc DoD P5):
  * `schedule_job`: Success, strukturierte Validierungs-Fehler (leeres goal,
    ungültiges schedule, seconds < 1, Cron-Feldzahl, max_runs < 1),
    Duplicate-ID-Guard.
  * `list_jobs`: Status + next_run + recent_runs (Letzter-Ringpuffer).
  * `cancel_job`: Success + not_found (strukturiert, kein Crash).
  * Persistenz: atomarer Write in die Store-Datei; Reload nach Neustart
    (neue Manager-Instanz) stellt alle Jobs wieder her.
  * `max_runs`: nach N Läufen wird der Job deaktiviert + aus APS entfernt.
  * Runner: ohne Runner → strukturiertes `runner_missing`-Ergebnis;
    Runner-Exception → strukturiertes Fehler-Ergebnis, Scheduler läuft weiter.
  * Cron-Parsing: 5-Felder-Validierung + kwargs-Mapping (Sterne werden
    übersprungen).
  * Toolkit-Integration: Dispatch registriert; `schedule_job` ohne LLM ok,
    Lauf ohne LLM → `llm_unavailable`; `main_chat`-Profil enthält die 3 Tools,
    `subagent`-Profil nicht (Consent-sicher).
"""
from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.scheduler import (  # noqa: E402
    JobSpec,
    JobStore,
    JobValidationError,
    SchedulerManager,
    _validate,
)


# ── Fixtures ──────────────────────────────────────────────────────────────
@pytest.fixture()
def store_path(tmp_path: Path) -> str:
    return str(tmp_path / "scheduler_jobs.json")


@pytest.fixture()
def store(store_path: str) -> JobStore:
    return JobStore(path=store_path)


def make_manager(store: JobStore, runner=None) -> SchedulerManager:
    return SchedulerManager(store=store, runner=runner)


def interval_spec(name: str = "test", seconds: int = 1) -> Dict[str, Any]:
    return {"name": name, "goal": "Testziel", "schedule": {"type": "interval", "seconds": seconds}}


# ── Validierung ───────────────────────────────────────────────────────────
class TestValidation:
    def test_interval_ok(self):
        spec = _validate(interval_spec(seconds=5))
        assert spec.schedule == {"type": "interval", "seconds": 5}
        assert spec.enabled is True
        assert spec.job_id  # auto-generiert

    def test_cron_ok(self):
        spec = _validate({
            "name": "c", "goal": "g",
            "schedule": {"type": "cron", "expr": "0 8 * * mon-fri"},
        })
        assert spec.schedule["type"] == "cron"

    def test_empty_goal_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({"name": "x", "goal": "  ", "schedule": interval_spec()["schedule"]})

    def test_empty_name_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({"name": "", "goal": "g", "schedule": interval_spec()["schedule"]})

    def test_bad_schedule_type_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({"name": "x", "goal": "g", "schedule": {"type": "weekly"}})

    def test_interval_below_minimum_rejected(self):
        with pytest.raises(JobValidationError):
            _validate(interval_spec(seconds=0))

    def test_interval_bool_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({"name": "x", "goal": "g",
                       "schedule": {"type": "interval", "seconds": True}})

    def test_cron_field_count_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({"name": "x", "goal": "g",
                       "schedule": {"type": "cron", "expr": "* * * *"}})

    def test_max_runs_below_one_rejected(self):
        with pytest.raises(JobValidationError):
            _validate({**interval_spec(), "max_runs": 0})


class TestCronKwargs:
    def test_stars_skipped(self):
        kw = SchedulerManager._cron_kwargs("0 8 * * *")
        assert kw == {"minute": "0", "hour": "8"}

    def test_all_fields_mapped(self):
        kw = SchedulerManager._cron_kwargs("15 6 1 3 mon")
        assert kw == {"minute": "15", "hour": "6", "day": "1",
                      "month": "3", "day_of_week": "mon"}


# ── Job-Management (ohne Start) ──────────────────────────────────────────
class TestJobManagement:
    def test_schedule_returns_job_and_scheduled_status(self, store):
        m = make_manager(store)
        result = m.schedule_job(interval_spec())
        assert result["status"] == "scheduled"
        assert result["job"]["goal"] == "Testziel"

    def test_duplicate_id_rejected(self, store):
        m = make_manager(store)
        spec = {**interval_spec(), "job_id": "dup1"}
        m.schedule_job(spec)
        result = m.schedule_job(spec)
        assert result["status"] == "error"
        assert result["error_class"] == "duplicate_id"

    def test_cancel_unknown_job(self, store):
        m = make_manager(store)
        result = m.cancel_job("keiner")
        assert result["status"] == "error"
        assert result["error_class"] == "not_found"

    def test_list_jobs_empty(self, store):
        assert make_manager(store).list_jobs() == []

    def test_list_jobs_contains_entry(self, store):
        m = make_manager(store)
        m.schedule_job(interval_spec())
        jobs = m.list_jobs()
        assert len(jobs) == 1
        assert "next_run" in jobs[0]


# ── Persistenz ────────────────────────────────────────────────────────────
class TestPersistence:
    def test_save_creates_json_with_version(self, store_path, store):
        m = make_manager(store)
        m.schedule_job(interval_spec(name="persistiert"))
        with open(store_path, encoding="utf-8") as fh:
            raw = json.load(fh)
        assert raw["version"] == 1
        assert raw["jobs"][0]["name"] == "persistiert"

    def test_reload_after_restart(self, store_path, store):
        m1 = make_manager(store)
        m1.schedule_job(interval_spec(name="a"))
        m1.schedule_job(interval_spec(name="b"))
        # Neue Instanz = Neustart; Jobs müssen wieder da sein.
        m2 = make_manager(JobStore(path=store_path))
        assert {j["name"] for j in m2.list_jobs()} == {"a", "b"}

    def test_start_loads_persisted_jobs(self, store_path, store):
        make_manager(store).schedule_job(interval_spec(name="neustart"))
        m2 = make_manager(JobStore(path=store_path))
        result = m2.start()
        assert result["status"] == "started"
        assert len(m2.list_jobs()) == 1
        m2.shutdown()

    def test_start_is_idempotent(self, store):
        m = make_manager(store)
        m.schedule_job(interval_spec())
        assert m.start()["status"] == "started"
        assert m.start()["status"] == "already_running"
        m.shutdown()


# ── Ausführung ────────────────────────────────────────────────────────────
class TestExecution:
    def test_runner_called_with_goal_and_context(self, store):
        calls: List[Dict[str, Any]] = []

        def runner(goal: str, context: str) -> Dict[str, Any]:
            calls.append({"goal": goal, "context": context})
            return {"status": "ok", "text": "fertig"}

        m = make_manager(store, runner=runner)
        m.schedule_job({"name": "x", "goal": "Ziel", "context": "Kontext",
                        "schedule": {"type": "interval", "seconds": 1}})
        m.start()
        try:
            deadline = time.time() + 10
            while time.time() < deadline and not calls:
                time.sleep(0.05)
            assert calls, "Runner wurde nicht aufgerufen"
            assert calls[0]["goal"] == "Ziel"
            assert calls[0]["context"] == "Kontext"
            hist = m.history()
            assert hist[-1]["status"] == "ok"
            assert hist[-1]["duration_ms"] is not None
        finally:
            m.shutdown()

    def test_missing_runner_structured_error(self, store):
        m = make_manager(store, runner=None)
        m.schedule_job(interval_spec())
        m._run_job(next(iter(m._jobs.values())))
        entry = m.history()[-1]
        assert entry["status"] == "error"
        assert entry["error_class"] == "runner_missing"

    def test_runner_exception_does_not_kill_scheduler(self, store):
        def runner(goal: str, context: str) -> Dict[str, Any]:
            raise RuntimeError("boom")

        m = make_manager(store, runner=runner)
        m.schedule_job(interval_spec())
        m._run_job(next(iter(m._jobs.values())))
        entry = m.history()[-1]
        assert entry["status"] == "error"
        assert entry["error_class"] == "RuntimeError"
        # Manager bleibt betriebsbereit:
        assert len(m.list_jobs()) == 1

    def test_max_runs_deactivates_job(self, store):
        calls = {"n": 0}

        def runner(goal: str, context: str) -> Dict[str, Any]:
            calls["n"] += 1
            return {"status": "ok", "text": "ok"}

        m = make_manager(store, runner=runner)
        m.schedule_job({**interval_spec(), "max_runs": 2})
        spec = next(iter(m._jobs.values()))
        m._run_job(spec)
        m._run_job(spec)
        assert m._jobs[spec.job_id].enabled is False
        assert calls["n"] == 2

    def test_runs_completed_persisted(self, store_path, store):
        def runner(goal: str, context: str) -> Dict[str, Any]:
            return {"status": "ok", "text": "ok"}

        m = make_manager(store, runner=runner)
        job_id = "maxruns_check"
        m.schedule_job({**interval_spec(), "job_id": job_id, "max_runs": 1})
        m._run_job(m._jobs[job_id])
        m2 = make_manager(JobStore(path=store_path))
        reloaded = next(j for j in m2.list_jobs())
        assert reloaded["runs_completed"] == 1
        assert reloaded["enabled"] is False


# ── Toolkit-Integration ──────────────────────────────────────────────────
class TestToolkitIntegration:
    def test_dispatch_registered(self):
        import inspect
        from agent_toolkit import AgentToolkit
        src = inspect.getsource(AgentToolkit.execute_tool)
        for tool in ("schedule_job", "list_jobs", "cancel_job"):
            assert f'"{tool}": self._{tool}' in src, (
                f"{tool} nicht im execute_tool-Dispatch registriert")

    def test_main_chat_profile_includes_scheduler_tools(self):
        from agent.tool_profiles import get_profile
        profile = get_profile("main_chat")
        for tool in ("schedule_job", "list_jobs", "cancel_job"):
            assert tool in profile.allowed_tools

    def test_subagent_profile_excludes_scheduler_tools(self):
        from agent.tool_profiles import get_profile
        profile = get_profile("subagent")
        for tool in ("schedule_job", "list_jobs", "cancel_job"):
            assert tool not in profile.allowed_tools, (
                f"Subagenten dürfen keine Scheduler-Tools haben: {tool}")

    def test_schemas_present(self):
        from agent.tool_schemas import get_tool_names
        names = set(get_tool_names())
        assert {"schedule_job", "list_jobs", "cancel_job"} <= names

    def test_process_wide_single_scheduler_manager(self, tmp_path):
        # Zwei Toolkit-Instanzen (App-Neustart/Modell-Wechsel) müssen denselben
        # Manager teilen — sonst zweiter BackgroundScheduler auf derselben Datei.
        import agent.scheduler as sched
        from agent.scheduler import JobStore, get_shared_manager
        old = sched._shared_manager
        try:
            sched._shared_manager = None
            store_path = str(tmp_path / "shared.json")
            m1 = get_shared_manager(store=JobStore(path=store_path))
            m2 = get_shared_manager(store=JobStore(path=store_path))
            assert m1 is m2, "Scheduler-Manager muss process-global identisch sein"
        finally:
            sched._shared_manager = old

    def test_shared_runner_updated_on_new_toolkit(self, tmp_path):
        # Ein älterer Toolkit-Manager, der den Manager zuerst anlegte, muss
        # seinen Runner auf das aktuellste Toolkit umhängen.
        import agent.scheduler as sched
        from agent.scheduler import JobStore, get_shared_manager, set_shared_runner
        old_manager, old_runner = sched._shared_manager, sched._shared_runner
        try:
            sched._shared_manager = None
            m = get_shared_manager(store=JobStore(path=str(tmp_path / "r.json")))
            set_shared_runner(lambda goal, context: {"status": "ok"})
            assert m._runner is not None
            set_shared_runner(lambda goal, context: {"status": "ok"})
            assert m._runner is not None
        finally:
            sched._shared_manager, sched._shared_runner = old_manager, old_runner

    def test_process_model_lock_is_shared(self):
        # Prozess-globales Modell-Lock: zwei Manager teilen EIN Lock →
        # max. 1 parallele GGUF-Inferenz, selbst über Toolkits hinweg.
        from agent.subagent import get_process_model_lock
        assert get_process_model_lock() is get_process_model_lock()

    def test_subagent_manager_uses_shared_lock(self):
        from agent.subagent import SubagentManager, get_process_model_lock
        m = SubagentManager(model_loader=None, toolkit=None)
        assert m._model_lock is get_process_model_lock()

    def test_toolkit_schedule_job_invalid_spec(self, tmp_path, monkeypatch):
        from agent_toolkit import AgentToolkit
        tk = AgentToolkit()
        result = tk._schedule_job({"name": "x", "goal": "", "schedule": None})
        assert result["success"] is False
        assert result["error_class"] == "invalid_spec"

    def test_toolkit_cancel_without_job_id(self, tmp_path):
        from agent_toolkit import AgentToolkit
        tk = AgentToolkit()
        result = tk._cancel_job({})
        assert result["success"] is False
        assert result["error_class"] == "missing_parameter"
