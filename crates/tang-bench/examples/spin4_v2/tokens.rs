//! Token input in place of bytes: `LM_TOKENS=<dir>` with `LM_VOCAB=<n>`.
//!
//! `<dir>/train/*.u16` and `<dir>/val/*.u16` are little-endian `u16` token
//! ids (mu0's shard format: documents end with the tokenizer's end-of-text
//! id), `<dir>/tok32k_v1.json` (or `LM_TOK_JSON`) is the lmbpe tokenizer
//! they were made with. Training windows are drawn uniformly over every
//! start at which a whole window fits in its shard, read from disk per
//! window (the shards are never loaded). Validation is the first tokens of
//! each val shard, `LM_VAL_TOKENS` (default 200000) in total, shared out by
//! shard size.
//!
//! Loss is reported per token (`bpt`) and per byte of the text the tokens
//! stand for (`bpc`, as in the byte runs): the bits of a set of positions
//! over the bytes of their target tokens. Special tokens count 0 bytes.
use std::cell::Cell;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use tang_gpu::program::Runtime;
use tang_train::Rng;

use super::{env_or, eval_windows, vocab, Cfg};

type Window = (Vec<f32>, Vec<f32>);

pub struct Tokens {
    /// (file, tokens) of each training shard
    train: Vec<(File, u64)>,
    /// (name, path, tokens) of each validation shard
    val: Vec<(String, PathBuf, u64)>,
    /// bytes of text of each token id
    len: Vec<u32>,
    /// target bytes of the windows drawn since the last `log`
    drawn: Cell<u64>,
}

/// The `.u16` files of `dir`, by name.
fn shards(dir: &Path) -> Vec<(String, PathBuf, u64)> {
    let mut out: Vec<(String, PathBuf, u64)> = std::fs::read_dir(dir)
        .unwrap_or_else(|e| panic!("{}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|x| x == "u16"))
        .map(|p| {
            let n = std::fs::metadata(&p).unwrap().len() / 2;
            (p.file_stem().unwrap().to_string_lossy().into_owned(), p, n)
        })
        .collect();
    out.sort();
    assert!(!out.is_empty(), "no .u16 files in {}", dir.display());
    out
}

/// Bytes of text per token id of an lmbpe tokenizer: 256 bytes, then one
/// token per merge, then the specials (no text).
fn token_bytes(path: &Path) -> Vec<u32> {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut len = vec![1u32; 256];
    for m in v["merges"].as_array().unwrap() {
        let id = |i: usize| m[i].as_u64().unwrap() as usize;
        len.push(len[id(0)] + len[id(1)]);
    }
    assert_eq!(len.len() as u64, v["specials_start"].as_u64().unwrap());
    len.resize(v["vocab"].as_u64().unwrap() as usize, 0);
    len
}

fn read(file: &File, start: u64, n: usize) -> Vec<f32> {
    let mut buf = vec![0u8; 2 * n];
    file.read_exact_at(&mut buf, 2 * start).unwrap();
    buf.chunks(2).map(|c| u16::from_le_bytes([c[0], c[1]]) as f32).collect()
}

impl Tokens {
    pub fn from_env() -> Option<Self> {
        let dir = PathBuf::from(std::env::var("LM_TOKENS").ok()?);
        let json = std::env::var("LM_TOK_JSON").map(PathBuf::from).unwrap_or_else(|_| dir.join("tok32k_v1.json"));
        let len = token_bytes(&json);
        assert_eq!(len.len(), vocab(), "LM_VOCAB must be the tokenizer's vocabulary ({})", len.len());
        let train: Vec<(File, u64)> = shards(&dir.join("train")).into_iter().map(|(_, p, n)| (File::open(p).unwrap(), n)).collect();
        let val = shards(&dir.join("val"));
        println!(
            "tokens: {} train in {} shards, {} held out in {} shards, vocab {}",
            train.iter().map(|s| s.1).sum::<u64>(),
            train.len(),
            val.iter().map(|s| s.2).sum::<u64>(),
            val.len(),
            len.len()
        );
        Some(Self { train, val, len, drawn: Cell::new(0) })
    }

    pub fn bytes(&self, targets: &[f32]) -> u64 {
        targets.iter().map(|&t| self.len[t as usize] as u64).sum()
    }

    /// One training window: `ctx` tokens and the next token of each.
    pub fn window(&self, rng: &mut Rng, ctx: usize) -> Window {
        let starts = |n: u64| n.saturating_sub(ctx as u64);
        let total: u64 = self.train.iter().map(|s| starts(s.1)).sum();
        let mut at = (rng.next_u64() >> 20) % total;
        for (file, n) in &self.train {
            if at < starts(*n) {
                let w = read(file, at, ctx + 1);
                self.drawn.set(self.drawn.get() + self.bytes(&w[1..]));
                return (w[..ctx].to_vec(), w[1..].to_vec());
            }
            at -= starts(*n);
        }
        unreachable!()
    }

    /// The training log line: `nats` is the mean loss per token of the
    /// `tokens` tokens drawn since the last line.
    pub fn log(&self, step: usize, nats: f64, tokens: usize, seconds: f64) {
        let bits = nats / std::f64::consts::LN_2;
        println!(
            "step {step} train_bpt {bits:.3} train_bpc {:.3} elapsed {seconds:.0}s",
            bits * tokens as f64 / self.drawn.replace(0) as f64
        );
    }

    /// Non-overlapping windows of `len` from the start of each val shard,
    /// with the shard each came from.
    fn tiles(&self, len: usize) -> (Vec<Window>, Vec<usize>) {
        let budget: u64 = env_or("LM_VAL_TOKENS", 200_000);
        let total: u64 = self.val.iter().map(|s| s.2).sum();
        let (mut windows, mut shard) = (Vec::new(), Vec::new());
        for (i, (_, path, n)) in self.val.iter().enumerate() {
            let file = File::open(path).unwrap();
            let count = ((budget as u128 * *n as u128 / total as u128) as u64).min(n - 1) / len as u64;
            for k in 0..count {
                let w = read(&file, k * len as u64, len + 1);
                windows.push((w[..len].to_vec(), w[1..].to_vec()));
                shard.push(i);
            }
        }
        (windows, shard)
    }

    /// Held-out loss: `val_bpt`, `val_bpc` and `val_<shard>_bpc` at the
    /// training length, `val_x<m>_*` at `LM_LONG_MULT`·ctx (all positions,
    /// and `_beyond`: positions ≥ ctx). `LM_EXACT=n`: the first n windows
    /// through the f64 interpreter as well.
    pub fn score(&self, rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], ctx: usize) -> Vec<(String, f64)> {
        let bits = |v: f64| v / std::f64::consts::LN_2;
        // (nats, tokens, bytes) of positions `from..` of the chosen windows
        let sums = |nll: &[Vec<f32>], windows: &[Window], from: usize, pick: &dyn Fn(usize) -> bool| {
            let mut s = (0.0f64, 0u64, 0u64);
            for (_, (row, (_, y))) in nll.iter().zip(windows).enumerate().filter(|(i, _)| pick(*i)) {
                s.0 += row[from..].iter().map(|&v| v as f64).sum::<f64>();
                s.1 += (row.len() - from) as u64;
                s.2 += self.bytes(&y[from..]);
            }
            s
        };
        let mut out = Vec::new();
        let (short, shard) = self.tiles(ctx);
        let exact: usize = env_or("LM_EXACT", 0);
        let batch = env_or("LM_EVAL_BATCH", 50usize).min(short.len());
        let (nll, ex) = eval_windows(rt, cfg, params, &short, cfg.passes, batch, exact);
        if let Some((mean, worst)) = ex {
            let n = exact.min(nll.len());
            let got = sums(&nll[..n], &short[..n], 0, &|_| true);
            println!(
                "exact val: interpreter {:.4} bpt, cuda {:.4} bpt on the same windows, worst |diff| {worst:.3e} nats",
                bits(mean),
                bits(got.0 / got.1 as f64)
            );
        }
        let (nats, tokens, bytes) = sums(&nll, &short, 0, &|_| true);
        println!("val: {tokens} tokens, {bytes} bytes, {:.3} bytes per token", bytes as f64 / tokens as f64);
        out.push(("val_tokens".to_string(), tokens as f64));
        out.push(("val_text_bytes".into(), bytes as f64));
        out.push(("val_bpt".into(), bits(nats / tokens as f64)));
        out.push(("val_bpc".into(), bits(nats / bytes as f64)));
        for (i, (name, _, _)) in self.val.iter().enumerate() {
            let (nats, _, bytes) = sums(&nll, &short, 0, &|w| shard[w] == i);
            if bytes > 0 {
                out.push((format!("val_{name}_bpc"), bits(nats / bytes as f64)));
            }
        }
        let mult: usize = env_or("LM_LONG_MULT", 4);
        let (long, _) = self.tiles(mult * ctx);
        if mult > 1 && !long.is_empty() {
            let batch = env_or("LM_LONG_BATCH", 8usize).min(long.len());
            let nll = eval_windows(rt, cfg, params, &long, cfg.passes, batch, 0).0;
            for (from, sfx) in [(0, ""), (ctx, "_beyond")] {
                let (nats, tokens, bytes) = sums(&nll, &long, from, &|_| true);
                out.push((format!("val_x{mult}{sfx}_bpt"), bits(nats / tokens as f64)));
                out.push((format!("val_x{mult}{sfx}_bpc"), bits(nats / bytes as f64)));
            }
        }
        out
    }
}
