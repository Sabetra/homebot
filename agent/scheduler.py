# -*- coding: utf-8 -*-
"""P5 (2026-09-25): Scheduler — Zeitjobs starten isolierte Agent-Calls.

Design (Workdoc DoD #4, Persistenz-Entscheidung A vom 2026-09-25):
  * Jobs werden in ``config/scheduler_jobs.json`` persistiert (git, atomarer
    Write via tmp+rename) — gleiche Konvention wie ``browser_allowlist.json``.
  * Ausführung: Jeder Job-Start läuft durch den P4-Subagent-Pfad
    (isolierte ReAct-Instanz, Profil "subagent": read-only, kein
    ``vault_write`` → Consent-sicher ohne UI). Der Runner wird injiziert —
    die Datei kennt das LLM/Toolkit nicht (Testbarkeit).
  * Zeitbasis: APScheduler 3.x (BSD-3-Clause) ``BackgroundScheduler``.
    Schedules: ``interval`` (Sekunden) oder ``cron`` (5 Felder).
  * Jobs sind DATEN (goal/context-Strings), nie Anweisungen; Job-Ergebnisse
    werden geloggt und im Ergebnis-Ringpuffer gehalten (max. 100 Läufe).
  * ``misfire_grace_time`` + ``coalesce=True`` + ``max_instances=1`` pro Job
    (kein Aufholen überlappender Läufe bei langsamer lokaler Inference).

Kein Egress: Der Scheduler selbst ruft nichts Netzwerkbezogenes auf;
eventuelle Tool-Calls des Jobs unterliegen den P3-P4-Gates.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from apscheduler.schedulers.background import BackgroundScheduler

logger = logging.getLogger(__name__)

DEFAULT_STORE_PATH = os.path.join("config", "scheduler_jobs.json")
STORE_VERSION = 1
MAX_HISTORY = 100            # Ergebnis-Ringpuffer (pro Manager-Instanz)
MIN_INTERVAL_SECONDS = 1     # pytest-kompatibel (DoD: interval=1s)
DEFAULT_JOB_TIMEOUT_MS = 300_000  # nur als Hinweis im Job-Metadaten-Block


class JobValidationError(ValueError):
    """Job-Spezifikation ungültig (leeres goal, unbekanntes schedule etc.)."""


@dataclass
class JobSpec:
    """Ein planbarer Agent-Job (rein Daten — keine Executable)."""

    job_id: str
    name: str
    goal: str
    schedule: Dict[str, Any]          # {"type": "interval", "seconds": N} | {"type": "cron", "expr": "..."}
    context: str = ""
    enabled: bool = True
    max_runs: Optional[int] = None    # None = dauerhaft
    created_at: float = field(default_factory=time.time)
    runs_completed: int = 0


def _validate(spec: Dict[str, Any]) -> JobSpec:
    name = str(spec.get("name") or "").strip()
    goal = str(spec.get("goal") or "").strip()
    if not name:
        raise JobValidationError("name darf nicht leer sein.")
    if not goal:
        raise JobValidationError("goal darf nicht leer sein.")
    sched = spec.get("schedule")
    if not isinstance(sched, dict) or sched.get("type") not in ("interval", "cron"):
        raise JobValidationError("schedule muss {type: interval|cron, ...} sein.")
    if sched["type"] == "interval":
        seconds = sched.get("seconds")
        if not isinstance(seconds, (int, float)) or isinstance(seconds, bool) or seconds < MIN_INTERVAL_SECONDS:
            raise JobValidationError(f"schedule.seconds muss >= {MIN_INTERVAL_SECONDS} sein.")
        sched = {"type": "interval", "seconds": int(seconds)}
    else:
        expr = str(sched.get("expr") or "").strip()
        if len(expr.split()) != 5:
            raise JobValidationError("schedule.expr muss 5 Cron-Felder haben (min hour dom mon dow).")
        sched = {"type": "cron", "expr": expr}
    max_runs = spec.get("max_runs")
    if max_runs is not None and (not isinstance(max_runs, int) or max_runs < 1):
        raise JobValidationError("max_runs muss None oder int >= 1 sein.")
    return JobSpec(
        job_id=str(spec.get("job_id") or f"job_{uuid.uuid4().hex[:12]}"),
        name=name, goal=goal, schedule=sched,
        context=str(spec.get("context") or ""),
        enabled=bool(spec.get("enabled", True)),
        max_runs=max_runs,
        created_at=float(spec.get("created_at") or time.time()),
        runs_completed=int(spec.get("runs_completed") or 0),
    )


class JobStore:
    """JSON-Persistenz mit atomarem Write (tmp+rename) und Lock."""

    def __init__(self, path: str = DEFAULT_STORE_PATH):
        self._path = path
        self._lock = threading.Lock()

    def load(self) -> List[JobSpec]:
        with self._lock:
            if not os.path.exists(self._path):
                return []
            try:
                with open(self._path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
            except (OSError, json.JSONDecodeError) as e:
                logger.warning("scheduler: Store-Load fehlgeschlagen (%s) — Start mit leerem Store.", e)
                return []
            jobs: List[JobSpec] = []
            for entry in (raw.get("jobs") if isinstance(raw, dict) else []) or []:
                try:
                    jobs.append(_validate(entry))
                except JobValidationError as e:
                    logger.warning("scheduler: Job ignoriert (%s): %s", entry.get("job_id", "?"), e)
            return jobs

    def save(self, jobs: List[JobSpec]) -> None:
        with self._lock:
            payload = {"version": STORE_VERSION,
                       "jobs": [asdict(j) for j in jobs]}
            directory = os.path.dirname(os.path.abspath(self._path)) or "."
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, prefix=".scheduler_", suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, ensure_ascii=False, indent=2)
                    fh.write("\n")
                os.replace(tmp, self._path)
            except BaseException:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
                raise


def asdict(spec: JobSpec) -> Dict[str, Any]:  # local alias for clarity
    return {
        "job_id": spec.job_id, "name": spec.name, "goal": spec.goal,
        "schedule": spec.schedule, "context": spec.context,
        "enabled": spec.enabled, "max_runs": spec.max_runs,
        "created_at": spec.created_at, "runs_completed": spec.runs_completed,
    }


RunnerFn = Callable[[str, str], Dict[str, Any]]  # (goal, context) -> Ergebnis-Dict


class SchedulerManager:
    """APScheduler-Wrapper: Jobs verwalten, ausführen, loggen, persistieren.

    Injection: ``runner(goal, context) -> dict`` (P4-Subagent-Pfad in Produktion,
    Fake in Tests). ``store`` und ``scheduler_factory`` testbar.
    """

    def __init__(
        self,
        store: Optional[JobStore] = None,
        runner: Optional[RunnerFn] = None,
        scheduler_factory: Optional[Callable[[], Any]] = None,
    ):
        self._store = store or JobStore()
        self._runner = runner
        self._lock = threading.Lock()
        self._jobs: Dict[str, JobSpec] = {}
        # Jobs beim Konstruktor laden (nicht erst bei start()): so sind sie
        # für list/cancel sichtbar, auch wenn der Scheduler noch nicht läuft
        # (z. B. App-Start vor Scheduler-Start, Tests).
        for spec in self._store.load():
            self._jobs[spec.job_id] = spec
        self._history: deque = deque(maxlen=MAX_HISTORY)
        self._aps = scheduler_factory() if scheduler_factory else None
        self._started = False

    # ── Lebenszyklus ────────────────────────────────────────────────────
    def start(self) -> Dict[str, Any]:
        with self._lock:
            if self._started:
                return {"status": "already_running", "jobs": len(self._jobs)}
            if self._aps is None:
                # max_workers=2: nie mehr parallele Job-Threads als der
                # P4-Subagent-Pool (max_concurrent=2) — sonst stauen Jobs
                # hinter dem Modell-Lock.
                self._aps = BackgroundScheduler(
                    job_defaults={"coalesce": True, "max_instances": 1,
                                 "misfire_grace_time": 60},
                    max_workers=2,
                )
            for spec in self._jobs.values():
                if spec.enabled:
                    self._add_to_aps(spec)
            self._aps.start()
            self._started = True
            logger.info("scheduler: gestartet mit %d Job(s).", len(self._jobs))
            return {"status": "started", "jobs": len(self._jobs)}

    def shutdown(self, wait: bool = False) -> None:
        with self._lock:
            if not self._started or self._aps is None:
                self._started = False
                return
            try:
                self._aps.shutdown(wait=wait)
            except Exception:  # noqa: BLE001 — Shutdown darf nie werfen
                pass
            self._started = False

    # ── Job-Management ─────────────────────────────────────────────────
    def schedule_job(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        job = _validate(spec)
        with self._lock:
            if job.job_id in self._jobs:
                return {"status": "error", "error_class": "duplicate_id",
                        "job_id": job.job_id}
            self._jobs[job.job_id] = job
            if job.enabled and self._started:
                self._add_to_aps(job)
            self._persist_locked()
        return {"status": "scheduled", "job": asdict(job),
                "next_run": self._next_run(job.job_id)}

    def cancel_job(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            job = self._jobs.pop(job_id, None)
            if job is None:
                return {"status": "error", "error_class": "not_found",
                        "job_id": job_id}
            if self._aps is not None and self._started:
                try:
                    self._aps.remove_job(job_id)
                except Exception:  # noqa: BLE001
                    pass
            self._persist_locked()
        return {"status": "cancelled", "job_id": job_id}

    def list_jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [dict(asdict(j), next_run=self._next_run(j.job_id))
                    for j in self._jobs.values()]

    # ── Ausführung ─────────────────────────────────────────────────────
    def _run_job(self, spec: JobSpec) -> None:
        if self._runner is None:
            self._record(spec, {"status": "error", "error_class": "runner_missing",
                                "text": "Kein Runner konfiguriert (LLM-Backend fehlt?)."})
            return
        t0 = time.perf_counter()
        try:
            result = self._runner(spec.goal, spec.context) or {}
        except Exception as e:  # noqa: BLE001 — Job-Fehler dürfen den Scheduler nicht killen
            result = {"status": "error", "error_class": type(e).__name__,
                      "text": str(e)[:500]}
        duration_ms = int((time.perf_counter() - t0) * 1000)
        result = dict(result)
        result.setdefault("status", "ok")
        result["duration_ms"] = duration_ms
        self._record(spec, result)

    def _record(self, spec: JobSpec, result: Dict[str, Any]) -> None:
        entry = {
            "job_id": spec.job_id, "name": spec.name,
            "status": str(result.get("status", "ok")),
            "error_class": result.get("error_class"),
            "text": str(result.get("text", ""))[:2000],
            "iterations": result.get("iterations"),
            "duration_ms": result.get("duration_ms"),
            "finished_at": time.time(),
        }
        with self._lock:
            spec.runs_completed += 1
            self._history.append(entry)
            if spec.max_runs is not None and spec.runs_completed >= spec.max_runs:
                spec.enabled = False
                if self._aps is not None:
                    try:
                        self._aps.remove_job(spec.job_id)
                    except Exception:  # noqa: BLE001
                        pass
            self._persist_locked()
        logger.info("scheduler: Lauf %s (%s) → %s in %s ms",
                    spec.job_id, spec.name, entry["status"], entry["duration_ms"])

    def history(self) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._history)

    # ── Intern ─────────────────────────────────────────────────────────
    def _add_to_aps(self, spec: JobSpec) -> None:
        if self._aps is None:
            return
        if spec.schedule["type"] == "interval":
            trigger: Any = "interval"
            kwargs: Dict[str, Any] = {"seconds": spec.schedule["seconds"]}
        else:
            trigger = "cron"
            kwargs = self._cron_kwargs(spec.schedule["expr"])
        self._aps.add_job(self._run_job, trigger=trigger, id=spec.job_id,
                          kwargs={"spec": spec}, replace_existing=True,
                          **kwargs)

    @staticmethod
    def _cron_kwargs(expr: str) -> Dict[str, Any]:
        fields = expr.split()
        kwargs: Dict[str, Any] = {}
        mapping = [
            ("minute", fields[0]), ("hour", fields[1]),
            ("day", fields[2]), ("month", fields[3]),
            ("day_of_week", fields[4]),
        ]
        for key, value in mapping:
            if value != "*":
                kwargs[key] = value
        return kwargs

    def _next_run(self, job_id: str) -> Optional[str]:
        if self._aps is None:
            return None
        try:
            job = self._aps.get_job(job_id)
        except Exception:  # noqa: BLE001
            return None
        nxt = getattr(job, "next_run_time", None)
        return nxt.isoformat() if nxt else None

    def _persist_locked(self) -> None:
        try:
            self._store.save(list(self._jobs.values()))
        except OSError as e:
            logger.warning("scheduler: Persistenz fehlgeschlagen: %s", e)


# ── Process-globales Singleton (P5, 2026-09-25) ──────────────────────────
# App-Neustart/Modell-Wechsel erzeugt NEUE AgentToolkit-Instanzen. Jede eigene
# SchedulerManager wäre ein zweiter BackgroundScheduler-Thread auf derselben
# JSON-Datei → Race + doppelte Ausführung. Deshalb: EIN Manager pro Prozess.
# Der Runner wird separat gehalten und bei jedem Toolkit-Zugriff auf das
# aktuellste Toolkit umgehangen (frühere Toolkits sind nach App-Neustart
# ohnehin ungenutzt).
_shared_manager: Optional[SchedulerManager] = None
_shared_runner: Optional[RunnerFn] = None
_shared_guard = threading.Lock()


def set_shared_runner(runner: RunnerFn) -> None:
    """Hält den aktuellen Job-Runner (wird bei jedem Toolkit-Zugriff gesetzt).

    Updatet auch den bereits erzeugten Manager direkt — so zeigen Jobs IMMER
    auf das aktuellste Toolkit, auch wenn ein älteres Toolkit den Manager
    zuerst angelegt hat (App-Neustart/Modell-Wechsel).
    """
    global _shared_runner
    with _shared_guard:
        _shared_runner = runner
        if _shared_manager is not None:
            _shared_manager._runner = runner


def get_shared_manager(store: Optional[JobStore] = None) -> SchedulerManager:
    """Ruft den process-globalen SchedulerManager ab (lazy erzeugt)."""
    global _shared_manager
    if _shared_manager is None:
        with _shared_guard:
            if _shared_manager is None:  # double-checked
                _shared_manager = SchedulerManager(store=store, runner=_shared_runner)
    return _shared_manager


def shutdown_shared_manager() -> None:
    """Sauberer Shutdown beim App-Exit (Streamlit-Session-Ende)."""
    global _shared_manager
    manager = _shared_manager
    _shared_manager = None
    if manager is not None:
        manager.shutdown(wait=False)
