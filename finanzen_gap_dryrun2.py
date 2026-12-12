"""READ-ONLY Dryrun: fehlende Transaktionen der 14 Luecken-Statements.

Vergleicht je Luecken-Statement (3 checking, 11 credit_card) die Truth-TXs
gegen die DB-TXs feldgenau (booking_date, amount_cents, counterparty, purpose).

Kategorien je Truth-TX:
  * ABSENT   -> fehlt in der DB (Safe-Insert-Kandidat)
  * SAME     -> bereits im selben Statement vorhanden (ignorieren)
  * CROSS    -> existiert, aber unter anderem Statement (Misch-Attribution!)

NUR LESSEN -- kein einzelner Schreibzugriff.
"""
from __future__ import annotations

import json
import sqlite3

DB = "database/finance.db"
TRUTH = "test_output/finance_truth.json"
GAP_CHECKING = [9, 10, 42]          # stmt ids, checking (account_id=1)
GAP_CREDITCARD = [46, 50, 51, 52, 53, 54, 56, 57, 61, 67, 70]

KIND_TO_TYPE = {"bank": "checking", "creditcard": "credit_card"}
TYPE_TO_ACCOUNT = {"checking": 1, "credit_card": 2}


def norm(v):
    return (v or "").strip()


def main() -> None:
    truth = json.load(open(TRUTH, encoding="utf-8"))["statements"]
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row

    # DB: alle Transaktionen, gruppiert nach statement
    db_by_stmt: dict[int, list[dict]] = {}
    for r in conn.execute(
        "SELECT statement_id, booking_date, amount_cents, counterparty, purpose "
        "FROM transactions ORDER BY id"
    ):
        db_by_stmt.setdefault(r["statement_id"], []).append(dict(r))

    # DB: statement -> account_id + periode
    stmt_info = {
        r["id"]: {"account_id": r["account_id"], "ps": r["period_start"],
                  "pe": r["period_end"]}
        for r in conn.execute("SELECT id, account_id, period_start, period_end FROM statements")
    }

    # Truth-Statements -> DB-Statements (account + periode)
    def match_db_stmt(t: dict) -> int | None:
        acct = TYPE_TO_ACCOUNT[KIND_TO_TYPE[t["kind"]]]
        best = None
        for sid, info in stmt_info.items():
            if info["account_id"] != acct:
                continue
            if info["ps"] == t["period_start"] and info["pe"] == t["period_end"]:
                return sid
            # fallback: gleiche account, period_start im selben Monat
            if best is None and info["ps"][:7] == t["period_start"][:7]:
                best = sid
        return best

    # Globale DB-Index: (acct, booking_date, amount, cp, purpose) -> [stmt_ids]
    from collections import defaultdict
    db_global: dict[tuple, list[int]] = defaultdict(list)
    for sid, txs in db_by_stmt.items():
        acct = stmt_info[sid]["account_id"]
        for tx in txs:
            key = (acct, norm(tx["booking_date"]), int(tx["amount_cents"]),
                   norm(tx["counterparty"]), norm(tx["purpose"]))
            db_global[key].append(sid)

    results: list[dict] = []
    totals = {"ABSENT": 0, "SAME": 0, "CROSS": 0}

    for stmt_id in GAP_CHECKING + GAP_CREDITCARD:
        info = stmt_info[stmt_id]
        acct = info["account_id"]
        kind = "bank" if acct == 1 else "creditcard"
        # passendes Truth-Statement
        t_match = None
        for t in truth:
            if t["kind"] != kind:
                continue
            db_sid = match_db_stmt(t)
            if db_sid == stmt_id:
                t_match = t
                break
        if t_match is None:
            print(f"!! stmt {stmt_id}: KEIN passendes Truth-Statement")
            continue
        t_txs = t_match["transactions"]
        db_txs = db_by_stmt.get(stmt_id, [])
        rows = []
        for tt in t_txs:
            key = (acct, norm(tt["booking_date"]), int(tt["amount_cents"]),
                   norm(tt["counterparty"]), norm(tt["purpose"]))
            hit_stmts = db_global.get(key, [])
            if stmt_id in hit_stmts:
                cat = "SAME"
            elif hit_stmts:
                cat = "CROSS"
            else:
                cat = "ABSENT"
            totals[cat] += 1
            rows.append({"cat": cat, "tx": tt, "hit_stmts": hit_stmts})
        results.append({
            "stmt_id": stmt_id, "kind": kind,
            "period": f'{info["ps"]}..{info["pe"]}',
            "truth_tx": len(t_txs), "db_tx": len(db_txs), "rows": rows,
        })

    print("=" * 72)
    print(f"SUMME: ABSENT (fehlend) = {totals['ABSENT']}   "
          f"SAME (vorhanden) = {totals['SAME']}   CROSS (anders zugeordnet) = {totals['CROSS']}")
    print("=" * 72)
    for r in results:
        absent = [x for x in r["rows"] if x["cat"] == "ABSENT"]
        same = [x for x in r["rows"] if x["cat"] == "SAME"]
        cross = [x for x in r["rows"] if x["cat"] == "CROSS"]
        print(f"\nstmt {r['stmt_id']} ({r['kind']}, {r['period']}): "
              f"truth={r['truth_tx']} db={r['db_tx']} -> "
              f"ABSENT={len(absent)} SAME={len(same)} CROSS={len(cross)}")
        for x in absent:
            t = x["tx"]
            print(f"  - [MISSING] {t['booking_date']} {t['amount_cents']:+d} "
                  f"{norm(t['counterparty'])[:40]} | {norm(t['purpose'])[:50]}")
        for x in cross:
            print(f"  - [CROSS->stmt {x['hit_stmts']}] {x['tx']['booking_date']} "
                  f"{x['tx']['amount_cents']:+d}")

    out = {"totals": totals, "statements": results}
    with open("test_output/finance_gap_dryrun.json", "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("\nDetail-JSON: test_output/finance_gap_dryrun.json")


if __name__ == "__main__":
    main()
