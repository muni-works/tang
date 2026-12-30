#!/usr/bin/env python3
"""Dump lore's links.db into the columnar layout the lore_links example reads.

usage: dump.py links.db outdir

Every table is read in primary-key order. Slugs become ids into nodes.txt
(sorted, newline-separated). Per column:
  src/dst  -> <t>.<c>.u32   (node ids, u32 LE)
  ord/int  -> <t>.<c>.i64   (i64 LE)
  text     -> <t>.<c>.len (u32 LE, 0xffffffff = NULL) + <t>.<c>.dat (bytes)
schema.txt lists `table column kind` lines; create.sql holds the DDL.
The dump is also the "columnar" zstd baseline: no index, slugs as ids.
"""
import array, os, sqlite3, sys

TABLES = {  # table -> [(col, kind)], in PK order
    "meta": [("key", "str"), ("value", "str")],
    "page_meta": [("slug", "src"), ("image", "str"), ("infobox", "int")],
    "links": [("src", "src"), ("ord", "ord"), ("anchor", "anchor"), ("dst", "dst")],
    "refs": [("src", "src"), ("ord", "ord"), ("name", "str"), ("title", "str"), ("url", "str"),
             ("author", "str"), ("date", "str"), ("work", "str"), ("text", "reftext")],
    "categories": [("src", "src"), ("ord", "ord"), ("name", "str")],
    "sections": [("src", "src"), ("ord", "ord"), ("level", "int"), ("title", "str")],
    "ext_links": [("src", "src"), ("ord", "ord"), ("url", "str"), ("text", "str")],
}
PK = {"meta": "key", "page_meta": "slug"}

def main(db, out):
    os.makedirs(out, exist_ok=True)
    c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    nodes = set()
    for t, cols in TABLES.items():
        for col, kind in cols:
            if kind in ("src", "dst"):
                nodes.update(r[0] for r in c.execute(f"select distinct {col} from {t}"))
    nodes = sorted(nodes, key=lambda s: s.encode())
    assert all("\n" not in s for s in nodes)
    with open(f"{out}/nodes.txt", "wb") as f:
        f.write("\n".join(nodes).encode())
    ids = {s: i for i, s in enumerate(nodes)}
    del nodes
    with open(f"{out}/create.sql", "w") as f:
        for (sql,) in c.execute("select sql from sqlite_master where sql is not null order by rowid"):
            f.write(sql + ";\n")
    with open(f"{out}/schema.txt", "w") as sch:
        for t, cols in TABLES.items():
            for col, kind in cols:
                sch.write(f"{t} {col} {kind}\n")
            order = PK.get(t, "src, ord")
            files = {}
            for col, kind in cols:
                if kind in ("src", "dst"):
                    files[col] = [open(f"{out}/{t}.{col}.u32", "wb")]
                elif kind in ("ord", "int"):
                    files[col] = [open(f"{out}/{t}.{col}.i64", "wb")]
                else:
                    files[col] = [open(f"{out}/{t}.{col}.len", "wb"), open(f"{out}/{t}.{col}.dat", "wb")]
            names = ",".join(col for col, _ in cols)
            cur = c.execute(f"select {names} from {t} order by {order}")
            while True:
                rows = cur.fetchmany(100_000)
                if not rows:
                    break
                for j, (col, kind) in enumerate(cols):
                    fs = files[col]
                    if kind in ("src", "dst"):
                        fs[0].write(array.array("I", (ids[r[j]] for r in rows)).tobytes())
                    elif kind in ("ord", "int"):
                        fs[0].write(array.array("q", (r[j] for r in rows)).tobytes())
                    else:
                        lens = array.array("I")
                        dat = bytearray()
                        for r in rows:
                            v = r[j]
                            if v is None:
                                lens.append(0xFFFFFFFF)
                            else:
                                b = v.encode()
                                lens.append(len(b)); dat += b
                        fs[0].write(lens.tobytes()); fs[1].write(dat)
            for fs in files.values():
                for f in fs:
                    f.close()

if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
