//! Interpolated Witten-Bell n-gram floor on raw bytes (vocab 256), the same
//! recursion as `spectral_wfa`'s `Ngram::prob`:
//! `p_l = (c(h_l, y) + d(h_l) · p_{l-1}) / (N(h_l) + d(h_l))`, from the
//! uniform `1/256` up to the longest seen context of at most `order - 1`
//! bytes. Counts live in sorted arrays (one per context length), not hash
//! maps, so order 8 on 90 MB fits in a few GB.
//!
//! `text_lm ngram` — env `NG_ORDERS` (default "5,8"), `NG_CTX` (window,
//! default 128), `NG_MULT` (long window multiple, default 4), `NG_VAL_BYTES`
//! (default 1M), `NG_TEST_BYTES` (default 5M), `LM_CORPUS`, `LM_OUT`.
use std::time::Instant;

struct Level {
    /// sorted unique (context bytes, next byte) packed big-endian, and counts
    pairs: Vec<u64>,
    counts: Vec<u32>,
    /// sorted unique contexts, with (total, distinct followers)
    ctxs: Vec<u64>,
    stats: Vec<(u32, u32)>,
}

fn pack(s: &[u8]) -> u64 {
    s.iter().fold(0u64, |k, &b| (k << 8) | b as u64)
}

fn level(data: &[u8], l: usize) -> Level {
    let mut keys: Vec<u64> = (l..data.len()).map(|i| pack(&data[i - l..=i])).collect();
    keys.sort_unstable();
    let (mut pairs, mut counts) = (Vec::new(), Vec::new());
    for k in keys {
        if pairs.last() == Some(&k) {
            *counts.last_mut().unwrap() += 1;
        } else {
            pairs.push(k);
            counts.push(1u32);
        }
    }
    let (mut ctxs, mut stats): (Vec<u64>, Vec<(u32, u32)>) = (Vec::new(), Vec::new());
    for (k, c) in pairs.iter().zip(&counts) {
        let h = k >> 8;
        if ctxs.last() == Some(&h) {
            let s = stats.last_mut().unwrap();
            s.0 += c;
            s.1 += 1;
        } else {
            ctxs.push(h);
            stats.push((*c, 1));
        }
    }
    Level { pairs, counts, ctxs, stats }
}

struct Ngram {
    levels: Vec<Level>,
}

impl Ngram {
    /// p(y | h) with at most `n` bytes of `h` (the last ones).
    fn prob(&self, h: &[u8], y: u8, n: usize) -> f64 {
        let mut p = 1.0 / 256.0;
        for l in 0..=n.min(h.len()).min(self.levels.len() - 1) {
            let lv = &self.levels[l];
            let c = pack(&h[h.len() - l..]);
            let Ok(i) = lv.ctxs.binary_search(&c) else { break };
            let (tot, distinct) = lv.stats[i];
            let k = (c << 8) | y as u64;
            let cy = lv.pairs.binary_search(&k).map(|j| lv.counts[j]).unwrap_or(0);
            p = (cy as f64 + distinct as f64 * p) / (tot as f64 + distinct as f64);
        }
        p
    }

    /// Mean bits of `data[1..=bytes]`, windows of `win` bytes (history
    /// restarts at each window, like the neural tiles): (all, positions ≥ ctx).
    fn score(&self, data: &[u8], bytes: usize, win: usize, ctx: usize, n: usize) -> (f64, f64) {
        let tiles = bytes.min(data.len() - 1) / win;
        let (mut all, mut tail, mut nt) = (0.0, 0.0, 0usize);
        for w in 0..tiles {
            let s = w * win;
            for i in 0..win {
                let b = -self.prob(&data[s..s + i + 1], data[s + i + 1], n).log2();
                all += b;
                if i >= ctx {
                    tail += b;
                    nt += 1;
                }
            }
        }
        (all / (tiles * win) as f64, if nt > 0 { tail / nt as f64 } else { f64::NAN })
    }
}

pub fn run() {
    let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
    let path = std::env::var("LM_CORPUS").unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    let corpus = std::fs::read(&path).unwrap();
    let (a, b) = if corpus.len() == 100_000_000 {
        (90_000_000, 95_000_000)
    } else {
        (corpus.len() * 90 / 100, corpus.len() * 95 / 100)
    };
    let (train, val, test) = (&corpus[..a], &corpus[a..b], &corpus[b..]);
    let orders: Vec<usize> = std::env::var("NG_ORDERS")
        .unwrap_or_else(|_| "5,8".into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    let max_order = *orders.iter().max().unwrap();
    assert!(max_order <= 8, "contexts of at most 7 bytes (u64 keys)");
    let (ctx, mult) = (env("NG_CTX", 128), env("NG_MULT", 4));
    let (vb, tb) = (env("NG_VAL_BYTES", 1_000_000), env("NG_TEST_BYTES", 5_000_000));
    let t0 = Instant::now();
    let levels: Vec<Level> = (0..max_order)
        .map(|l| {
            let lv = level(train, l);
            println!("context length {l}: {} contexts, {} pairs, {:.0}s", lv.ctxs.len(), lv.pairs.len(), t0.elapsed().as_secs_f64());
            lv
        })
        .collect();
    let ng = Ngram { levels };
    let dir = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/text".into());
    for &order in &orders {
        let n = order - 1;
        let mut cols = Vec::new();
        for (name, data, bytes) in [("val", val, vb), ("test", test, tb)] {
            let (inw, _) = ng.score(data, bytes, ctx, ctx, n);
            let (long, beyond) = ng.score(data, bytes, mult * ctx, ctx, n);
            cols.push(format!("\"{name}_bpc\": {inw:.4}, \"{name}_x{mult}_bpc\": {long:.4}, \"{name}_x{mult}_beyond_bpc\": {beyond:.4}"));
        }
        let row = format!(
            "{{\"model\": \"ngram_wb\", \"order\": {order}, \"ctx\": {ctx}, \"val_bytes\": {vb}, \"test_bytes\": {tb}, \"seconds\": {:.0}, {}}}",
            t0.elapsed().as_secs_f64(),
            cols.join(", ")
        );
        println!("{row}");
        std::fs::write(format!("{dir}/text_ngram_o{order}.json"), row + "\n").unwrap();
    }
}
