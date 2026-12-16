#!/usr/bin/env python3
"""Copy a contiguous src range of every table of a links.db into a fresh file.

usage: sample.py src.db out.db LO HI   (src slugs in [LO, HI))
Reads the source read-only by primary-key range scans; page_meta keeps the
slugs in range plus every dst those links reference.
"""
import os, sqlite3, sys

src, out, lo, hi = sys.argv[1:5]
if os.path.exists(out):
    os.remove(out)
s = sqlite3.connect(f"file:{src}?mode=ro", uri=True)
o = sqlite3.connect(out)
o.executescript("pragma journal_mode=off; pragma synchronous=off;")
ddl = [r[0] for r in s.execute("select sql from sqlite_master where sql is not null order by rowid")]
for d in ddl:
    if not d.upper().startswith("CREATE INDEX"):
        o.execute(d)
o.executemany("insert into meta values (?,?)", s.execute("select * from meta"))
dsts = set()
for t in ["links", "refs", "categories", "sections", "ext_links"]:
    n = len(s.execute(f"select * from {t} limit 0").description)
    cur = s.execute(f"select * from {t} where src >= ? and src < ? order by src, ord", (lo, hi))
    while rows := cur.fetchmany(100_000):
        if t == "links":
            dsts.update(r[3] for r in rows)
        o.executemany(f"insert into {t} values ({','.join('?' * n)})", rows)
pm = s.execute("select * from page_meta where slug >= ? and slug < ?", (lo, hi)).fetchall()
keep = {r[0] for r in pm}
for d in sorted(dsts - keep):
    r = s.execute("select * from page_meta where slug = ?", (d,)).fetchone()
    if r:
        pm.append(r)
o.executemany("insert into page_meta values (?,?,?)", pm)
for d in ddl:
    if d.upper().startswith("CREATE INDEX"):
        o.execute(d)
o.commit()
for t in ["links", "refs", "page_meta"]:
    print(t, o.execute(f"select count(*) from {t}").fetchone()[0])
