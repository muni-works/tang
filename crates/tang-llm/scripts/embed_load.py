#!/usr/bin/env python3
"""Concurrent /v1/embeddings load: clients sending batches, for a while; prints passages/s,
tokens/s (from the server's usage) and latency per client group. Stdlib only.

  embed_load.py URL [--clients 3] [--batch 64] [--words 100] [--ragged] [--small N]
                [--secs 60] [--key-file F] [--model M]

--words: words an input (~1.3 Qwen tokens a word; 100 ≈ 128 tokens). --ragged: each input
25%..250% of that. --small N: N more clients sending one input each, reported apart (the
query-embedding case). --key-file: a file holding the bearer key (never printed). For the
tiny test model's word-level tokenizer use --vocab w (inputs are `wN` words).
"""
import argparse, json, random, threading, time, urllib.request

WORDS = (
    "the of and to in a is that for it as was with be by on not he this are or his from at "
    "which but have an they you were her she there been one all we their has would when if "
    "so no will more can other some time into only new these two may first then do any like "
    "my now over such our man me even most made after also did many before must through back "
    "years where much your way well down should because each just those people how too little "
    "state good very make world still own see men work long get here between both life being "
    "under never day same another know while last might us great old year off come since against "
    "go came right used take three river city war history church county music species village "
    "district family album film school company population north south railway station season"
).split()

p = argparse.ArgumentParser()
p.add_argument("url")
p.add_argument("--clients", type=int, default=3)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--words", type=int, default=100)
p.add_argument("--ragged", action="store_true")
p.add_argument("--small", type=int, default=0)
p.add_argument("--secs", type=float, default=60)
p.add_argument("--key-file")
p.add_argument("--model", default="m")
p.add_argument("--vocab", choices=["en", "w"], default="en")
a = p.parse_args()
key = open(a.key_file).read().strip() if a.key_file else None


def text(rng):
    n = a.words if not a.ragged else max(1, int(a.words * rng.uniform(0.25, 2.5)))
    if a.vocab == "w":
        return " ".join(f"w{rng.randrange(256)}" for _ in range(n))
    return " ".join(rng.choice(WORDS) for _ in range(n))


stats = {"bulk": [], "small": []}  # (passages, tokens, latency)
lock = threading.Lock()
stop = time.time() + a.secs


def client(c, group, batch):
    rng = random.Random(c)
    while time.time() < stop:
        body = json.dumps({"model": a.model, "input": [text(rng) for _ in range(batch)]})
        req = urllib.request.Request(a.url, body.encode(), {"content-type": "application/json"})
        if key:
            req.add_header("authorization", f"Bearer {key}")
        t = time.time()
        r = json.load(urllib.request.urlopen(req, timeout=600))
        dt = time.time() - t
        assert len(r["data"]) == batch
        with lock:
            stats[group].append((batch, r["usage"]["prompt_tokens"], dt))


t0 = time.time()
ts = [threading.Thread(target=client, args=(c, "bulk", a.batch)) for c in range(a.clients)]
ts += [threading.Thread(target=client, args=(1000 + c, "small", 1)) for c in range(a.small)]
[t.start() for t in ts]
[t.join() for t in ts]
el = time.time() - t0
for g, s in stats.items():
    if not s:
        continue
    lat = sorted(x[2] for x in s)
    n, tok = sum(x[0] for x in s), sum(x[1] for x in s)
    print(
        f"{g}: clients={a.clients if g == 'bulk' else a.small} batch={a.batch if g == 'bulk' else 1} "
        f"passages/s={n / el:.1f} tokens/s={tok / el:.0f} tokens/input={tok / n:.0f} "
        f"requests={len(s)} p50={lat[len(lat) // 2] * 1e3:.0f}ms p90={lat[int(len(lat) * 0.9)] * 1e3:.0f}ms"
    )
