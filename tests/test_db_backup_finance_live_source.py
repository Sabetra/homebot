"""Regression-Schutz: db_backup.py muss die LIVE-Finance-DB sichern.

Ticket ``docs/03_FINANCE_MODULE.md`` §24 (2026-10-12): ``get_finance_path()``
loest auf die ALT-KOPIE unter ``~/.local/share/homebot_dbs`` auf (Datenstand
2026-04-30, verwaist seit dem 2026-08-10-DB-Wurzel-Split). Das taegliche
Backup sicherte damit monatealte Daten und die LIVE-DB hatte kein
db_backup.py-Backup.

Fix (2026-10-27): ``_backup_sources()`` nutzt fuer finance.db den LIVE-Pfad
(``_finance_live_path()``: Env FINANCE_DB_PATH > ``<repo>/database/finance.db``),
identisch zur Aufloesung in ``finance/db_schema.py``. Diese Datei sichert ab,
dass der Resolver-Ziel (ALT-KOPIE) nie wieder als Backup-Quelle auftritt.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
_MODULE_NAME = "db_backup_under_test"


def _load_db_backup():
    if _MODULE_NAME in sys.modules:
        return sys.modules[_MODULE_NAME]
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, REPO_ROOT / "scripts" / "db_backup.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[_MODULE_NAME] = mod
    spec.loader.exec_module(mod)
    return mod


def _finance_source(monkeypatch) -> Path:
    db_backup = _load_db_backup()
    monkeypatch.delenv("FINANCE_DB_PATH", raising=False)
    sources = dict(db_backup._backup_sources())
    assert "finance.db" in sources
    return sources["finance.db"]


def test_finance_source_is_live_repo_db(monkeypatch):
    """Ohne Env-Override: LIVE-DB = <repo>/database/finance.db (wie FinanceDB)."""
    live = _finance_source(monkeypatch)
    assert live == (REPO_ROOT / "database" / "finance.db").resolve()


def test_finance_source_not_homebot_dbs_trap(monkeypatch):
    """Die ALT-KOPIE des Resolvers darf niemals Backup-Quelle sein."""
    live = _finance_source(monkeypatch)
    assert "homebot_dbs" not in live.as_posix()


def test_finance_source_env_override(monkeypatch, tmp_path):
    """FINANCE_DB_PATH-Override wird respektiert (Semantik von FinanceDB)."""
    target = (tmp_path / "custom_finance.db").resolve()
    monkeypatch.setenv("FINANCE_DB_PATH", str(target))
    db_backup = _load_db_backup()
    sources = dict(db_backup._backup_sources())
    assert sources["finance.db"] == target


def test_finance_source_matches_db_schema_default(monkeypatch):
    """Backup-Quelle und FinanceDB-Default zeigen auf dieselbe Datei."""
    monkeypatch.delenv("FINANCE_DB_PATH", raising=False)
    live = _finance_source(monkeypatch)
    from finance.db_schema import _DEFAULT_DB_PATH  # noqa: WPS433 (Test-Zugriff)

    assert live == Path(_DEFAULT_DB_PATH).resolve()
