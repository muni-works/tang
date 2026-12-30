#!/usr/bin/env python3
"""Rebuild a queryable links.db from a columnar dump (inverse of dump.py).

usage: rebuild.py dumpdir out.db
"""
import array, os, sqlite3, sys

def main(d, db):
    if os.path.exists(db):
        os.remove(db)
    nodes = open(f"{d}/nodes.txt", "rb").read().decode().split("\n")
    schema = {}
    for line in open(f"{d}/schema.txt"):
        t, col, kind = line.split()
        schema.setdefault(t, []).append((col, kind))
    create = open(f"{d}/create.sql").read()
    c = sqlite3.connect(db)
    c.executescript("pragma journal_mode=off; pragma synchronous=off;")
    stmts = [s for s in create.split(";\n") if s.strip()]
    indexes = [s for s in stmts if s.upper().startswith("CREATE INDEX")]
    for s in stmts:
        if s not in indexes:
            c.execute(s)
    for t, cols in schema.items():
        data = []
        for col, kind in cols:
            if kind in ("src", "dst"):
                a = array.array("I"); a.frombytes(open(f"{d}/{t}.{col}.u32", "rb").read())
                data.append([nodes[i] for i in a])
            elif kind in ("ord", "int"):
                a = array.array("q"); a.frombytes(open(f"{d}/{t}.{col}.i64", "rb").read())
                data.append(a)
            else:
                lens = array.array("I"); lens.frombytes(open(f"{d}/{t}.{col}.len", "rb").read())
                dat = open(f"{d}/{t}.{col}.dat", "rb").read()
                vals, p = [], 0
                for l in lens:
                    if l == 0xFFFFFFFF:
                        vals.append(None)
                    else:
                        vals.append(dat[p:p + l].decode()); p += l
                data.append(vals)
        q = ",".join("?" * len(cols))
        c.executemany(f"insert into {t} ({','.join(x for x, _ in cols)}) values ({q})", zip(*data))
        del data
    for s in indexes:
        c.execute(s)
    c.commit()

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
