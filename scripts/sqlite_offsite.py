"""Kleine SQLite-Helfer fuer das Offsite-Backup (vermeidet PS/Python-Quoting).

Usage:
  sqlite_offsite.py backup <src_db> <dst_db>   # VACUUM INTO (atomare Online-Kopie)
  sqlite_offsite.py check  <db>                # PRAGMA integrity_check, exit 0/1
"""
import sqlite3
import sys


def main() -> int:
    cmd, path_a, path_b = sys.argv[1], sys.argv[2], (sys.argv[3] if len(sys.argv) > 3 else None)
    if cmd == "backup":
        if not path_b:
            print("backup: dst fehlt", file=sys.stderr)
            return 2
        src = sqlite3.connect(path_a)
        try:
            # VACUUM INTO braucht einen SQL-literalisierten Pfad:
            quoted = "'" + path_b.replace("'", "''") + "'"
            src.execute(f"VACUUM INTO {quoted}")
        finally:
            src.close()
        print(f"OK backup: {path_b}")
        return 0
    if cmd == "check":
        con = sqlite3.connect(path_a)
        try:
            result = con.execute("PRAGMA integrity_check").fetchone()[0]
        finally:
            con.close()
        print(result)
        return 0 if result == "ok" else 1
    print(f"unbekanntes Kommando: {cmd}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
