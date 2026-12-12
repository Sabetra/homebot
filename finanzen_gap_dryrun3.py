"""READ-ONLY Dryrun v3: fehlende TXs der 14 Luecken-Statements.

Robustes Matching auf (booking_date, amount_cents) INNERHALB eines Statements
(counterparty/purpose sind zwischen PDF-Truth und DB unterschiedlich normalisiert
-> duerfen KEIN fehlend-Kriterium sein). Zeigt je fehlender TX alle Felder.

NUR LESSEN.
"""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict

DB = "database/finance.db"
TRUTH = "test_output/finance_truth.json"
GAP = [9, 10, 42, 46, 50, 51, 52, 53, 54, 56, 57, 61, 67, 70]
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
        "FROM transactions ORDER BY id"
    ):
        db_by_stmt[r["statement_id"]].append(dict(r))

    stmt_info = {
        r["id"]: {"account_id": r["account_id"], "ps": r["period_start"],
                  "pe": r["period_end"]}
        for r in conn.execute("SELECT id, account_id, period_start, period_end FROM statements")
    }

    # Truth-Statement -> DB-Statement via account + exakte Periode
    def match_db_stmt(t: dict) -> int | None:
        acct = TYPE_TO_ACCOUNT[KIND_TO_TYPE[t["kind"]]]
        for sid, info in stmt_info.items():
            if (info["account_id"] == acct
                    and info["ps"] == t["period_start"]
                    and info["pe"] == t["period_end"]):
                return sid
        return None

    truth_by_db: dict[int, dict] = {}
    for t in truth:
        sid = match_db_stmt(t)
        if sid is not None:
            truth_by_db[sid] = t

    print("=" * 78)
    grand = {"truth": 0, "db": 0, "absent": 0, "matched": 0, "extra_db": 0}
    for stmt_id in GAP:
        info = stmt_info[stmt_id]
        kind = "bank" if info["account_id"] == 1 else "creditcard"
        t = truth_by_db.get(stmt_id)
        if t is None:
            print(f"stmt {stmt_id}: KEIN passendes Truth-Statement "
                  f"({info['ps']}..{info['pe']})")
            continue
        t_txs = t["transactions"]
        db_txs = db_by_stmt.get(stmt_id, [])
        # DB-Multiset auf (date, amount)
        db_pool: dict[tuple, int] = defaultdict(int)
        for d in db_txs:
            db_pool[(norm(d["booking_date"]), int(d["amount_cents"]))] += 1
        absent = []
        matched = 0
        for tt in t_txs:
            key = (norm(tt["booking_date"]), int(tt["amount_cents"]))
            if db_pool[key] > 0:
                db_pool[key] -= 1
                matched += 1
            else:
                absent.append(tt)
        extra_db = sum(db_pool.values())
        grand["truth"] += len(t_txs)
        grand["db"] += len(db_txs)
        grand["absent"] += len(absent)
        grand["matched"] += matched
        grand["extra_db"] += extra_db
        print(f"\nstmt {stmt_id} ({kind}, {info['ps']}..{info['pe']}): "
              f"truth={len(t_txs)} db={len(db_txs)} | "
              f"match={matched} MISSING={len(absent)} extra_db={extra_db}")
        for a in absent:
            print(f"   MISS {a['booking_date']} {a['amount_cents']:+d} | "
                  f"{norm(a['counterparty'])[:34]:34} | {norm(a['purpose'])[:44]}")

    print("\n" + "=" * 78)
    print(f"SUMME  truth={grand['truth']}  db={grand['db']}  "
          f"match={grand['matched']}  MISSING={grand['absent']}  "
          f"extra_db(DB-mehr)={grand['extra_db']}")
    print("=" * 78)

if __name__ == "__main__":
    main()
