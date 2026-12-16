#!/usr/bin/env python3
"""Logical equality of two links.db files: same DDL, same rows in PK order.
usage: verify.py a.db b.db"""
import hashlib, sqlite3, sys
def digest(db):
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    out = {}
    for t, sql in c.execute("select name, sql from sqlite_master where type in ('table','index') order by name").fetchall():
        h = hashlib.sha256(sql.encode())
        if sql.upper().startswith("CREATE TABLE"):
            for r in c.execute(f"select * from {t} order by 1, 2"):
                h.update(repr(r).encode())
        out[t] = h.hexdigest()
    return out
a, b = digest(sys.argv[1]), digest(sys.argv[2])
for k in sorted(set(a) | set(b)):
    print(("ok  " if a.get(k) == b.get(k) else "DIFF"), k)
sys.exit(0 if a == b else 1)
