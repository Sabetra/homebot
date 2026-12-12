"""READ-ONLY Verifikation: schliessen die 48 fehlenden TXs die Chain-Luecke?

Pro Luecken-Statement:
  * chain_delta (aus DB: stated - computed, korrekte Formel je Kontotyp)
  * sum_missing (Summe der fehlenden Truth-TXs, signed)
  * close? = |chain_delta - sum_missing| <= 5 Cent  (Rundungstoleranz)
  * interne Truth-Konsistenz: truth_sum vs stated (gleiche Toleranz)
  * Duplikat-Check: fehlende TXs, die in der TRUTH mehrfach vorkommen
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict, Counter

DB = "database/finance.db"
TRUTH = "test_output/finance_truth.json"
GAP = [9, 10, 42, 46, 50, 51, 52, 53, 54, 56, 57, 61, 67, 70]
TOL = 5
KIND_TO_TYPE = {"bank": "checking", "creditcard": "credit_card"}
TYPE_TO_ACCOUNT = {"checking": 1, "credit_card": 2}

def norm(v):
    return (v or "").strip()

def main() -> None:
    truth = json.load(open(TRUTH, encoding="utf-8"))["statements"]
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    db_by_stmt: dict[int, list[dict]] = defaultdict(list)
    for r in conn.execute(
        "SELECT statement_id, booking_date, amount_cents, counterparty, purpose "
        "FROM transactions"
    ):
        db_by_stmt[r["statement_id"]].append(dict(r))

    stmt_info = {}
    for r in conn.execute(
        "SELECT id, account_id, period_start, period_end, "
        "opening_balance_cents, closing_balance_cents FROM statements"
    ):
        stmt_info[r["id"]] = dict(r)

    truth_by_db: dict[int, dict] = {}
    for t in truth:
        acct = TYPE_TO_ACCOUNT[KIND_TO_TYPE[t["kind"]]]
        for sid, info in stmt_info.items():
            if (info["account_id"] == acct
                    and info["period_start"] == t["period_start"]
                    and info["period_end"] == t["period_end"]):
                truth_by_db[sid] = t
                break

    print("=" * 100)
    print(f"{'stmt':>4} {'kind':>11} {'chain_delta':>11} {'sum_miss':>10} "
          f"{'close?':>7} {'truth_ok':>8} {'dup?':>5}  fehlend")
    print("=" * 100)
    ok_all = True
    for stmt_id in GAP:
        info = stmt_info[stmt_id]
        info["ps"] = info["period_start"]; info["pe"] = info["period_end"]
        kind = "bank" if info["account_id"] == 1 else "creditcard"
        t = truth_by_db[stmt_id]
        t_txs = t["transactions"]
        db_txs = db_by_stmt.get(stmt_id, [])
        db_pool = Counter((norm(d["booking_date"]), int(d["amount_cents"])) for d in db_txs)
        absent = []
        for tt in t_txs:
            key = (norm(tt["booking_date"]), int(tt["amount_cents"]))
            if db_pool[key] > 0:
                db_pool[key] -= 1
            else:
                absent.append(tt)

        # Chain-Delta aus der DB (korrekte Formel je Kontotyp)
        credits = sum(int(d["amount_cents"]) for d in db_txs if d["amount_cents"] > 0)
        debits = sum(-int(d["amount_cents"]) for d in db_txs if d["amount_cents"] < 0)
        if info["account_id"] == 2:  # credit_card: opening - credits + debits
            computed = info["opening_balance_cents"] - credits + debits
        else:                        # checking: opening + credits - debits
            computed = info["opening_balance_cents"] + credits - debits
        chain_delta = info["closing_balance_cents"] - computed

        sum_missing = sum(int(a["amount_cents"]) for a in absent)
        # Vorzeichen-Konvention: checking addiert fehlende signed 1:1;
        # credit_card addiert debits als Magnitude -> fehlende signed wird
        # mit Vorzeichen-Flip in die Kette eingebracht.
        expected_contribution = -sum_missing if info["account_id"] == 2 else sum_missing
        close = abs(chain_delta - expected_contribution) <= TOL
        # Truth intern konsistent?
        t_credits = sum(int(x["amount_cents"]) for x in t_txs if x["amount_cents"] > 0)
        t_debits = sum(-int(x["amount_cents"]) for x in t_txs if x["amount_cents"] < 0)
        if info["account_id"] == 2:
            t_computed = info["opening_balance_cents"] - t_credits + t_debits
        else:
            t_computed = info["opening_balance_cents"] + t_credits - t_debits
        truth_ok = abs(info["closing_balance_cents"] - t_computed) <= TOL
        # Duplikate unter den fehlenden (gleiche (date, amount, cp, purpose))
        dup = sum(1 for c in Counter(
            (norm(a["booking_date"]), int(a["amount_cents"]),
             norm(a["counterparty"]), norm(a["purpose"])) for a in absent
        ).values() if c > 1)
        if not (close and truth_ok):
            ok_all = False
        print(f"{stmt_id:>4} {kind:>11} {chain_delta:>+11} {sum_missing:>+10} "
              f"{str(close):>7} {str(truth_ok):>8} {dup:>5}  n={len(absent)} "
              f"resid={chain_delta - expected_contribution:+d}")

    print("=" * 100)
    print("ALLE LUECKEN SCHLIESSEN:" , ok_all)

if __name__ == "__main__":
    main()
