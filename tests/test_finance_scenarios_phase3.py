"""Finance Phase 3 (SDD_FINANZPLANUNG_PHASE3_2026-11-15): Szenario-What-If-Engine.

Validiert die Wave-1-Aenderungen:

* ``finance/scenarios.py`` — pure, deterministische Delta-Kernfunktion
  (typisierte Assumptions auf der SSoT-Baseline; kein LLM, keine DB).
* ``FinanceDB`` DAO: additive Tabellen ``scenarios`` +
  ``scenario_assumptions``, atomarer Replace, Cascade-Loeschen.
* ``FinanceTools`` API: create/list/delete/set-assumptions/
  run-scenario-simulation — alle mit ``{success}``-Envelope und
  stabilen ``error_class``-Werten; Baseline bleibt die byte-kompatible
  ``cash_flow_forecast(include_series=True)``.

Konventionen wie test_finance_forecast_ux_stage2.py (tmp_path-FinanzDB,
Embedding-Stub, synthetische Monarch-Historie).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any, Dict, List

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.fixture(autouse=True)
def _stub_finance_embeddings(monkeypatch):
    """Import-Kette abfangen (embedding-Stack braucht kein echtes Modell)."""
    stub = types.ModuleType("finance.embeddings")

    class _StubEmbeddingClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    class _StubFinanceEmbeddingService:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

    stub.FinanceEmbeddingClient = _StubEmbeddingClient
    stub.get_finance_embedding_client = lambda *a, **k: _StubEmbeddingClient()
    stub.get_finance_embedding_service = lambda *a, **k: _StubFinanceEmbeddingService()
    monkeypatch.setitem(sys.modules, "finance.embeddings", stub)
    yield


from finance.db_schema import FinanceDB  # noqa: E402
from finance.scenarios import apply_assumptions, validate_assumption  # noqa: E402
from finance.tools import FinanceTools  # noqa: E402

CH_IBAN = "CH9300762011623852957"


# ----------------------------------------------------------------------
# Pure core: Validierung
# ----------------------------------------------------------------------


def test_validate_income_delta_pct_bounds() -> None:
    assert validate_assumption("income_delta_pct", {"pct": -90})[0] is None
    assert validate_assumption("income_delta_pct", {"pct": 500})[0] is None
    err, fields = validate_assumption("income_delta_pct", {"pct": -90.5})
    assert err == "invalid_assumption" and "pct" in fields
    err, _ = validate_assumption("income_delta_pct", {"pct": "zehn"})
    assert err == "invalid_assumption"


def test_validate_category_monthly_delta() -> None:
    ok = validate_assumption(
        "category_monthly_delta_cents", {"amount_cents": -1500, "label": "Miete"}
    )
    assert ok[0] is None and ok[1] == []
    err, fields = validate_assumption("category_monthly_delta_cents", {"amount_cents": 0})
    assert err == "invalid_assumption" and "amount_cents" in fields


def test_validate_one_off() -> None:
    good = {
        "kind": "expense",
        "amount_cents": 2500,
        "due_date": "2026-12-15",
    }
    assert validate_assumption("one_off", good)[0] is None
    err, fields = validate_assumption(
        "one_off", {"kind": "expense", "amount_cents": 0, "due_date": "2026-12-15"}
    )
    assert err == "invalid_assumption" and "amount_cents" in fields
    err, _ = validate_assumption(
        "one_off", {"kind": "transfer", "amount_cents": 5, "due_date": "2026-12-15"}
    )
    assert err == "invalid_assumption"


def test_validate_start_balance_override() -> None:
    assert validate_assumption("start_balance_override", {"balance_cents": -42})[0] is None
    err, _ = validate_assumption("start_balance_override", {"balance_cents": 1.5})
    assert err == "invalid_assumption"


def test_validate_unknown_kind() -> None:
    err, fields = validate_assumption("moon_landing", {})
    assert err == "unknown_assumption_kind" and "kind" in fields


# ----------------------------------------------------------------------
# Pure core: apply_assumptions (synthetische Baseline)
# ----------------------------------------------------------------------

BASE_MONTHS: List[Dict[str, Any]] = [
    {"month": "2026-12", "income": 5000.0, "net": -300.0, "balance": 9700.0},
    {"month": "2027-01", "income": 5000.0, "net": -300.0, "balance": 9400.0},
    {"month": "2027-02", "income": 5000.0, "net": -300.0, "balance": 9100.0},
]


def test_apply_income_delta_pct_scales_net() -> None:
    out = apply_assumptions(
        BASE_MONTHS, [{"kind": "income_delta_pct", "params": {"pct": 10}}]
    )
    # +10 % von income=5000 => +500/Monat auf net.
    assert [m["net_scenario"] for m in out["months"]] == [200.0, 200.0, 200.0]


def test_apply_category_monthly_delta_every_month() -> None:
    out = apply_assumptions(
        BASE_MONTHS,
        [{"kind": "category_monthly_delta_cents", "params": {"amount_cents": -50_000}}],
    )
    assert [m["net_scenario"] for m in out["months"]] == [-800.0] * 3


def test_one_off_within_horizon_applied_once() -> None:
    out = apply_assumptions(
        BASE_MONTHS,
        [{"kind": "one_off", "params": {"kind": "expense", "amount_cents": 2500, "due_date": "2027-01-15"}}],
    )
    nets = [m["net_scenario"] for m in out["months"]]
    # Einheiten-Fix 2026-11-16: amount_cents 2'500 = 25 CHF (vorher wurden CENTS roh addiert).
    assert nets == [-300.0, -325.0, -300.0]


def test_one_off_beyond_horizon_not_applied() -> None:
    out = apply_assumptions(
        BASE_MONTHS,
        [{"kind": "one_off", "params": {"kind": "expense", "amount_cents": 2500, "due_date": "2031-06-01"}}],
    )
    assert [m["net_scenario"] for m in out["months"]] == [-300.0] * 3
    assert out["metrics"]["one_off_beyond_horizon"] == 1


def test_start_balance_override_replaces_path() -> None:
    base = [{"month": "2026-12", "income": 5000.0, "net": -300.0}]
    out = apply_assumptions(
        base,
        [
            {"kind": "start_balance_override", "params": {"balance_cents": 2_000_000}},
            {"kind": "income_delta_pct", "params": {"pct": -20}},
        ],
    )
    # Startsaldo 20'000.00; net = -300 + (5000 * -0.2) = -1300 => 18'700.00
    assert out["months"][0]["balance_scenario"] == pytest.approx(18_700.0, abs=0.01)


def test_apply_is_deterministic() -> None:
    assumptions = [
        {"kind": "income_delta_pct", "params": {"pct": 5}},
        {
            "kind": "one_off",
            "params": {"kind": "expense", "amount_cents": 100, "due_date": "2026-12-31"},
        },
    ]
    a = apply_assumptions(BASE_MONTHS, assumptions)
    b = apply_assumptions(list(BASE_MONTHS), list(assumptions))
    assert a == b


def test_metrics_computation() -> None:
    out = apply_assumptions(
        BASE_MONTHS, [{"kind": "category_monthly_delta_cents", "params": {"amount_cents": -10_000}}]
    )
    m = out["metrics"]
    # Base-Endsaldo 9100.00; Szenario: 3x (-400) => Start 10000 (abgeleitet) + ...
    assert m["end_balance_base"] == pytest.approx(9100.0, abs=0.01)
    # abgeleiteter Start = first.balance - first.net = 9700+300 = 10000;
    # Szenario-Ende = 10000 + 3*(-400) = 8800.00 => Delta -300.00 CHF
    assert m["end_balance_scenario"] == pytest.approx(8800.0, abs=0.01)
    assert m["delta_cents"] == -30_000


# ----------------------------------------------------------------------
# DAO: additive Tabellen + atomarer Replace + Cascade
# ----------------------------------------------------------------------


@pytest.fixture()
def db(tmp_path) -> FinanceDB:
    return FinanceDB(str(tmp_path / "scenarios_phase3.db"))


def test_scenario_crud_and_cascade(db: FinanceDB) -> None:
    sid = db.create_scenario("Auto 2027", description="Neuwagen + Raten")
    assert isinstance(sid, int) and sid > 0
    n = db.set_scenario_assumptions(
        sid, [{"kind": "one_off", "params": {"kind": "expense", "amount_cents": 30_000, "due_date": "2027-01-15"}}]
    )
    assert n == 1

    listed = db.list_scenarios()
    assert len(listed) == 1 and listed[0]["name"] == "Auto 2027"
    assert listed[0]["assumptions"][0]["kind"] == "one_off"

    # Cascade: Szenario loeschen => Annahmen verschwinden.
    assert db.delete_scenario(sid) is True
    with db._lock, db._connect() as conn:  # noqa: SLF001 — Test-Inspektion
        left = conn.execute("SELECT COUNT(*) FROM scenario_assumptions").fetchone()[0]
    assert left == 0


def test_duplicate_name_nocase(db: FinanceDB) -> None:
    db.create_scenario("Gehalt Plus")
    with pytest.raises(LookupError):
        db.create_scenario("GEHALT plus")


def test_empty_name_rejected(db: FinanceDB) -> None:
    with pytest.raises(ValueError):
        db.create_scenario("   ")


def test_set_assumptions_atomic_replace_and_validation(db: FinanceDB) -> None:
    sid = db.create_scenario("S1")
    good = [
        {"kind": "income_delta_pct", "params": {"pct": 5}},
        {
            "kind": "one_off",
            "params": {"kind": "expense", "amount_cents": 10, "due_date": "2027-03-01"},
        },
    ]
    assert db.set_scenario_assumptions(sid, good) == 2

    # Atomarer Replace: neue Liste mit genau 1 Eintrag.
    assert (
        db.set_scenario_assumptions(
            sid, [{"kind": "category_monthly_delta_cents", "params": {"amount_cents": -50}}]
        )
        == 1
    )

    # Ungueltige Charge => NICHTS wird geschrieben (All-or-Nothing).
    with pytest.raises(ValueError):
        db.set_scenario_assumptions(
            sid, [{"kind": "one_off", "params": {"kind": "expense", "amount_cents": 0, "due_date": "2027-03-01"}}]
        )
    assert len(db.list_scenarios()[0]["assumptions"]) == 1


def test_unknown_scenario_errors(db: FinanceDB) -> None:
    with pytest.raises(LookupError):
        db.set_scenario_assumptions(99_999, [])
    assert db.delete_scenario(99_999) is False


# ----------------------------------------------------------------------
# Tools-API (Envelope + Simulation auf synthetischer Historie)
# ----------------------------------------------------------------------

def _seed_history(db: FinanceDB) -> None:
    txs: List[Dict[str, Any]] = []
    for m in range(3, 9):  # 2026-03..2026-08
        ym = f"2026-{m:02d}"
        txs.append({"booking_date": f"{ym}-01", "amount": 5000.0, "currency": "CHF"})
        txs.append({"booking_date": f"{ym}-03", "amount": -1200.0, "currency": "CHF"})
    db.persist_statement_import(
        bank_name="Synthetic Bank",
        bank_bic=None,
        bank_country_code=None,
        iban=CH_IBAN,
        account_holder="Test Account",
        currency="CHF",
        account_type=None,
        source_pdf_hash="phase3-history",
        source_filename=None,
        period_start="2026-03-01",
        period_end=None,
        opening_balance=10_000.0,
        closing_balance=0.0,
        transactions=txs,
    )


@pytest.fixture()
def tools(tmp_path) -> FinanceTools:
    db = FinanceDB(str(tmp_path / "scenarios_tools.db"))
    _seed_history(db)
    return FinanceTools(db=db)


def test_tools_envelopes(tools: FinanceTools) -> None:
    created = tools.create_scenario({"name": "Stress-Test"})
    assert created["success"] is True and int(created["scenario_id"]) > 0

    listed = tools.list_scenarios({})
    assert listed["success"] is True and len(listed["scenarios"]) == 1

    sid = int(created["scenario_id"])
    set_res = tools.set_scenario_assumptions(
        {"scenario_id": sid, "assumptions": [{"kind": "income_delta_pct", "params": {"pct": -20}}]}
    )
    assert set_res["success"] is True

    deleted = tools.delete_scenario({"scenario_id": sid})
    assert deleted["success"] is True
    gone = tools.delete_scenario({"scenario_id": sid})
    assert gone["success"] is False and gone.get("error_class") == "unknown_scenario"


def test_run_simulation_base_vs_scenario(tools: FinanceTools) -> None:
    created = tools.create_scenario({"name": "Lohnkuerzung"})
    sid = int(created["scenario_id"])
    tools.set_scenario_assumptions(
        {
            "scenario_id": sid,
            "assumptions": [
                {"kind": "income_delta_pct", "params": {"pct": -10}},
                {
                    "kind": "one_off",
                    "params": {"kind": "expense", "amount_cents": 5_000, "due_date": "2026-12-15"},
                },
            ],
        }
    )

    res = tools.run_scenario_simulation({"scenario_id": sid, "forecast_months": 3})
    assert res["success"] is True
    base = [m["net"] for m in res["months_base"]]
    scen = [m["net_scenario"] for m in res["months_scenario"]]
    # -10 % Gehalt => ca. -500/Monat; One-Off im ersten Prognose-Monat (Horizont ab 2026-12)
    assert len(base) == 3 and len(scen) == 3
    deltas = [round(s - b, 2) for s, b in zip(scen, base)]
    assert all(d <= 0.0 for d in deltas), f"Delta muss nicht-positiv sein: {deltas}"


def test_run_simulation_unknown_scenario(tools: FinanceTools) -> None:
    res = tools.run_scenario_simulation({"scenario_id": 42_42, "forecast_months": 3})
    assert res["success"] is False and res.get("error_class") == "unknown_scenario"
