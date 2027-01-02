//! Text generation from a checkpoint: `spin4_v2 gen` with the model's
//! `LM_*` settings and `LM_LOAD=<weights>`.
//!
//! The step programs, the settings file and the weights are `tang-spin`'s
//! (the library a server loads the model with); this file is the command
//! line, sampling, the tokenizer and the checks against the forward program.
//!
//! `GEN_MODE`:
//! - `drawcheck`: the device's sampling against the host's (see `drawcheck`).
//! - `eval`: multiple-choice items scored by likelihood (`GEN_EVAL=<jsonl>`,
//!   see `eval`); `evaltok`: the items' token ids, no model (`GEN_OUT=<jsonl>`).
//! - `step` (default): one program per byte. It takes the byte and the
//!   carried state of every block and returns the next-byte logits and the
//!   new state, so a byte costs the same at any length of text. The state of
//!   a block is its frame `F_t` (`[f, n, n]`) and what attention reads of the
//!   last `w` positions: router keys `[w, r, n]`, values `[w, f, n]` and one
//!   score offset per key (salience minus the recency lost since, `−1e30` on
//!   an empty slot). `w` is `LM_WINDOW`, or `GEN_WINDOW` (default `LM_CTX`)
//!   for a model trained without a window: exact while the text is shorter.
//! - `window`: the reference. The forward program of `LM_CTX` positions on
//!   the last `LM_CTX` bytes, read at the last one (frames restart at the
//!   window's first byte once the text is longer than it).
//! - `check`: the first `LM_CTX` validation positions through both; worst
//!   difference of the next-token probabilities over all positions (fails
//!   above `GEN_TOL`, default 5e-5). With lanes: staggered and idle lanes,
//!   a state saved and restored, a prompt prefilled in chunks (see `check`).
//!
//! The step program has `b` lanes: streams that share a run, each with its
//! own state, a lane without work keeping it (`GEN_LANES`, default 1: that
//! many samples from the prompt at once, the first one printed). A second
//! program takes a prompt `GEN_CHUNK` tokens per run (default 1: no such
//! program). A lane's state can be copied out and into any lane of any
//! step program of the model (`Lanes::save`, `restore`). `GEN_LANES=1,4,16`
//! builds a program per lane count and samples with each in turn; all step
//! programs of a run read one copy of the weights on the device
//! (`GEN_SHARE=0`: a copy each). At `GEN_TEMP=0` the device picks the
//! token and no logits are read back.
//!
//! - `tokcheck`: the tokenizer against a shard (`GEN_SHARD=<file.u16>`):
//!   its documents decoded and encoded again must give the same ids.
//!
//! A position is a byte, or a token with `LM_VOCAB=<n>` and the lmbpe
//! tokenizer of the token runs (`LM_TOK_JSON`, or `tok32k_v1.json` in the
//! `LM_TOKENS` directory: tokens.rs's settings). The prompt is encoded with
//! it (special tokens by name, `<|endoftext|>`), the output is decoded and
//! written to stdout as it is sampled, and sampling stops at the
//! end-of-text token (`GEN_STOP=0`: goes on). Without `LM_LOAD` the weights
//! are the initial ones (a smoke test).
//!
//! - `sidecar`: write the settings file of `LM_LOAD` from the current
//!   `LM_*` variables (a checkpoint saved before there were such files).
//!
//! A checkpoint `<path>` has its settings in `<path>.json`: the `LM_*`
//! variables that decide the graph and the layout of the weights, written by
//! `LM_SAVE`. Every run with `LM_LOAD` (or `LM_INIT`) takes from it what the
//! environment does not set, so `LM_LOAD=<path> spin4_v2 gen` is enough.
//!
//! `GEN_PROMPT` (or `GEN_PROMPT_FILE`), `GEN_BYTES` (400 positions to
//! sample), `GEN_TEMP` (0.8; 0 = greedy), `GEN_TOPK` (0 = all), `GEN_SEED`
//! (1), `GEN_OUT=path` (raw bytes, prompt included), `GEN_GRAPH=0` (no CUDA
//! graph replay of a step),
//! `GEN_ORTHO=0` (no re-orthonormalisation of the carried frames: one
//! Newton step `F ← F·(3I − FᵀF)/2` per byte keeps rounding from adding up),
//! `GEN_PROFILE=n` (the n slowest kernels of a step), `GEN_PHASES=1` (a
//! run's time by part: launch, device, read-back, sampling). The rate is printed
//! for the whole run and for each quarter of it.
//!
//! The step program covers the spin stack as the checkpoints use it: one
//! pass, single-head or routed attention, recency decay, additive
//! feed-forward. Other variants are refused.
use std::collections::{BinaryHeap, HashMap};
use std::io::Write;
use std::time::Instant;

use super::*;
use crate::{compile, env_or, inputs_of, weights_of, Cfg};
use tang_gpu::program::{Program, Runtime};
use tang_spin::{host_cdf, host_pick, prefill, Draw, Lanes, SpinConfig, SpinWeights, StepOpts, Weights};
use tang_train::Rng;

// ─── settings file of a checkpoint ──────────────────────────────────────────

/// The `LM_*` variables that decide the graph and the layout of the weights
/// (not how it is computed or trained). The first nine are always written,
/// with their defaults when unset; the others when set.
const SETTINGS: &[&str] = &[
    "LM_MODEL", "LM_DIM", "LM_LAYERS", "LM_FIBERS", "LM_PASSES", "LM_NS", "LM_VOCAB", "LM_REFL", "LM_CTX",
    "LM_FF", "LM_FF_HIDDEN", "LM_DECAY", "LM_ROUTE", "LM_WINDOW", "LM_BANDED", "LM_VMAP", "LM_AHEADS",
    "LM_UNTIE", "LM_BORN", "LM_NOGATE", "LM_CONNF", "LM_OMAP", "LM_ANC", "LM_FMEM", "LM_FLAT", "LM_RFRAME",
    "LM_QK", "LM_HYBRID", "LM_HEADS", "LM_FINAL_NORM", "LM_ROPE_BASE", "LM_ROPE_DECAY", "LM_ANCHOR",
    "LM_FRAME_ROPE", "LM_CORE", "LM_LOOP", "LM_LOOP_RAND", "LM_LOOP_E0", "LM_SETTLE_AT", "LM_SETTLE_HEADS",
    "LM_SETTLE_DK", "LM_SETTLE_RMIN", "LM_SETTLE_RMAX", "LM_SETTLE_TAU", "LM_SETTLE_BS", "LM_SETTLE_BETA",
    "LM_TOK_JSON",
];

/// Write `<weights>.json` for weights of `count` values saved under the
/// current settings.
pub fn write_settings(cfg: &Cfg, weights: &str, count: usize) {
    let basics = [
        cfg.model.clone(),
        cfg.dim.to_string(),
        cfg.layers.to_string(),
        cfg.fibers.to_string(),
        cfg.passes.to_string(),
        cfg.ns.to_string(),
        crate::vocab().to_string(),
        cfg.reflections().to_string(),
        env_or("LM_CTX", 64usize).to_string(),
    ];
    let mut settings: Vec<(String, String)> = Vec::new();
    for (i, key) in SETTINGS.iter().enumerate() {
        let value = std::env::var(key).ok().or_else(|| basics.get(i).cloned());
        if let Some(v) = value {
            settings.push((key.to_string(), v));
        }
    }
    let path = tang_spin::config::write_settings(weights, count, &settings).unwrap();
    println!("settings: wrote {path}");
}

/// Before anything reads the settings: those of the checkpoint named by
/// `LM_LOAD` (or `LM_INIT`), where the environment does not set them.
pub fn apply_settings() {
    let Ok(weights) = std::env::var("LM_LOAD").or_else(|_| std::env::var("LM_INIT")) else { return };
    let path = tang_spin::config::settings_path(&weights);
    let Some(settings) = tang_spin::config::read_settings(&weights).unwrap_or_else(|e| panic!("{e}")) else { return };
    let (mut taken, mut kept) = (Vec::new(), Vec::new());
    for (key, value) in &settings.values {
        match std::env::var(key) {
            Ok(mine) if &mine != value => kept.push(format!("{key}={mine} (file: {value})")),
            Ok(_) => {}
            Err(_) => {
                std::env::set_var(key, value);
                taken.push(format!("{key}={value}"));
            }
        }
    }
    println!("settings from {path}: {}", taken.join(" "));
    if !kept.is_empty() {
        println!("settings kept from the environment: {}", kept.join(" "));
    }
}

/// The model as `tang-spin`'s step programs take it. They cover the spin
/// stack as the checkpoints use it; other variants are refused.
fn spin_config(cfg: &Cfg, ctx: usize, window: usize) -> SpinConfig {
    let opts = cfg.opts();
    assert!(
        cfg.spin() && cfg.hybrid() == 0 && !core_mode() && settle_cfg().is_none() && env_or("LM_LOOP", 1usize) == 1,
        "gen step: the plain spin stack only"
    );
    assert!(
        cfg.passes == 1
            && !cfg.qk()
            && (opts.ff == 0 || opts.ff == 2)
            && !opts.vmap
            && opts.heads == 1
            && opts.untie == 0
            && opts.born == 0
            && !opts.nogate
            && !opts.connf
            && !opts.omap
            && !opts.anc
            && !opts.fmem
            && !opts.flat
            && !opts.rframe,
        "gen step: block variant not covered (use GEN_MODE=window)"
    );
    SpinConfig {
        dim: cfg.dim,
        layers: cfg.layers,
        fibers: cfg.fibers,
        vocab: crate::vocab(),
        reflections: cfg.reflections(),
        ns_steps: cfg.ns,
        ff: opts.ff,
        ff_hidden: opts.ff_hidden,
        decay: opts.decay,
        route: opts.route,
        window,
        final_norm: final_norm(),
        ctx,
    }
}

/// `GEN_ORTHO`, `GEN_GRAPH`.
fn step_opts() -> StepOpts {
    StepOpts {
        ortho: env_or("GEN_ORTHO", 1) == 1,
        graph: std::env::var("GEN_GRAPH").ok().map(|v| v == "1"),
    }
}

/// A step program of `b` lanes and `t` tokens per run, and what building it gave.
fn lanes(rt: &Runtime, scfg: &SpinConfig, weights: Weights<'_>, b: usize, t: usize) -> Lanes {
    let l = Lanes::new(rt, scfg, weights, b, t, step_opts());
    let built = &l.built;
    println!(
        "step program: {} kernels ({} cuBLAS calls, graph replay {}), {:.0} MiB of its own, {} buffers shared, compiled in {:.1}s",
        built.kernels,
        built.cublas,
        if l.replays() { "on" } else { "off" },
        built.own_words as f64 * 4.0 / 1048576.0,
        built.shared,
        built.seconds
    );
    l
}

/// The reference: the forward program of `ctx` positions.
struct Windowed {
    prog: Program,
    tokens: TensorId,
    logits: TensorId,
    ctx: usize,
    vocab: usize,
}

impl Windowed {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], ctx: usize) -> Self {
        let lm = lm_forward(&cfg.dims(1, ctx, cfg.passes, false));
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let (prog, couts) = compile(rt, &lm.graph, &[lm.logits], &lm.boundaries, &inputs);
        let tokens = prog.input(input_index(&lm.graph, lm.tokens));
        Self { prog, tokens, logits: couts[0], ctx, vocab: crate::vocab() }
    }

    /// Logits `[ctx][vocab]` after every position of `text` (at most `ctx`
    /// tokens; rows past its end are of the zero padding).
    fn all(&self, rt: &Runtime, text: &[usize]) -> Vec<f32> {
        let mut x = vec![0.0f32; self.ctx];
        for (slot, b) in x.iter_mut().zip(text) {
            *slot = *b as f32;
        }
        self.prog.write(rt, self.tokens, &x);
        self.prog.run(rt);
        self.prog.read(rt, self.logits)
    }

    /// Logits of the token after `text`, from its last `ctx` tokens.
    fn next(&self, rt: &Runtime, text: &[usize]) -> Vec<f32> {
        let tail = &text[text.len().saturating_sub(self.ctx)..];
        let all = self.all(rt, tail);
        all[(tail.len() - 1) * self.vocab..tail.len() * self.vocab].to_vec()
    }
}

fn softmax(logits: &[f32]) -> Vec<f64> {
    let m = logits.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64;
    let e: Vec<f64> = logits.iter().map(|&v| (v as f64 - m).exp()).collect();
    let s: f64 = e.iter().sum();
    e.iter().map(|v| v / s).collect()
}

/// An id from `logits / temp` over its `topk` largest (0: all); `temp` 0: the largest.
fn sample(logits: &[f32], temp: f64, topk: usize, rng: &mut Rng) -> usize {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    if temp <= 0.0 {
        return order.into_iter().max_by(|&a, &b| logits[a].total_cmp(&logits[b])).unwrap();
    }
    if topk > 0 && topk < order.len() {
        order.select_nth_unstable_by(topk - 1, |&a, &b| logits[b].total_cmp(&logits[a]));
        order.truncate(topk);
    }
    let scaled: Vec<f32> = order.iter().map(|&i| (logits[i] as f64 / temp) as f32).collect();
    let p = softmax(&scaled);
    let mut x = rng.next_f64();
    for (i, pi) in order.iter().zip(&p) {
        x -= pi;
        if x < 0.0 {
            return *i;
        }
    }
    order[0]
}

// ─── text ↔ ids ─────────────────────────────────────────────────────────────

/// The lmbpe tokenizer (byte-level BPE; mu0's `bpe.rs`, whose shards the
/// token runs train on: same pre-tokenization and merge order).
struct Tok {
    /// id of each merged pair
    ranks: HashMap<(u32, u32), u32>,
    /// text of each id (a special token: its name)
    bytes: Vec<Vec<u8>>,
    /// first special id, the end-of-text token
    eot: usize,
}

/// The tokenizer of the run, by tokens.rs's settings: `LM_TOK_JSON`, or
/// `tok32k_v1.json` in the `LM_TOKENS` directory. `None`: bytes.
fn tokenizer() -> Option<Tok> {
    let path = std::env::var("LM_TOK_JSON")
        .ok()
        .or_else(|| std::env::var("LM_TOKENS").ok().map(|d| format!("{d}/tok32k_v1.json")))?;
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let v: serde_json::Value = serde_json::from_str(&text).unwrap();
    let mut bytes: Vec<Vec<u8>> = (0..=255u8).map(|b| vec![b]).collect();
    let mut ranks = HashMap::new();
    for m in v["merges"].as_array().unwrap() {
        let (a, b) = (m[0].as_u64().unwrap() as u32, m[1].as_u64().unwrap() as u32);
        ranks.insert((a, b), bytes.len() as u32);
        let joined = [bytes[a as usize].as_slice(), bytes[b as usize].as_slice()].concat();
        bytes.push(joined);
    }
    let eot = v["specials_start"].as_u64().unwrap() as usize;
    assert_eq!(bytes.len(), eot, "{path}: merges and specials_start");
    bytes.extend(v["specials"].as_array().unwrap().iter().map(|s| s.as_str().unwrap().as_bytes().to_vec()));
    assert_eq!(bytes.len(), crate::vocab(), "LM_VOCAB must be the tokenizer's vocabulary ({})", bytes.len());
    println!("tokenizer: {path}, vocab {}", bytes.len());
    Some(Tok { ranks, bytes, eot })
}

#[derive(PartialEq, Clone, Copy)]
enum Cls {
    L,
    N,
    S,
    O,
}

fn cls(c: char) -> Cls {
    let mark = matches!(c as u32, 0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F)
        || (matches!(c as u32, 0x0900..=0x0DFF) && !c.is_alphanumeric() && !c.is_whitespace());
    if c.is_alphabetic() || mark {
        Cls::L
    } else if c.is_numeric() {
        Cls::N
    } else if c.is_whitespace() {
        Cls::S
    } else {
        Cls::O
    }
}

/// lmbpe v1 pre-tokenization (mu0 `bpe::chunks`): byte ranges of letter
/// runs, 1-3 digits, symbol runs (each with an optional leading space),
/// contractions and whitespace runs. Merges never cross a range.
fn chunks(s: &str) -> Vec<(usize, usize)> {
    let cs: Vec<(usize, char)> = s.char_indices().collect();
    let n = cs.len();
    let end = |i: usize| if i < n { cs[i].0 } else { s.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let c = cs[i].1;
        if c == '\'' && i > 0 && cls(cs[i - 1].1) == Cls::L {
            let rest = &s[cs[i].0 + 1..];
            let suffix = ["ll", "ve", "re", "s", "t", "d", "m"]
                .into_iter()
                .find(|suf| rest.starts_with(suf) && rest[suf.len()..].chars().next().is_none_or(|a| cls(a) != Cls::L));
            if let Some(suf) = suffix {
                i += 1 + suf.len();
                out.push((cs[start].0, end(i)));
                continue;
            }
        }
        let mut j = i;
        if c == ' ' && i + 1 < n && cls(cs[i + 1].1) != Cls::S {
            j += 1; // a leading space joins the next run
        }
        let k = cls(cs[j].1);
        let mut e = j;
        while e < n && cls(cs[e].1) == k && (k != Cls::N || e - j < 3) {
            e += 1;
        }
        // a whitespace run leaves its final ' ' to a following non-space
        if k == Cls::S && e < n && e - j > 1 && cs[e - 1].1 == ' ' {
            e -= 1;
        }
        i = e;
        out.push((cs[start].0, end(i)));
    }
    out
}

impl Tok {
    /// One pre-token: the pair with the lowest merge id is joined first
    /// (mu0 `BpeTokenizer::encode_chunk`).
    fn encode_chunk(&self, b: &[u8], out: &mut Vec<usize>) {
        let n = b.len();
        let mut sym: Vec<u32> = b.iter().map(|&x| x as u32).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.wrapping_sub(1)).collect();
        let mut alive = vec![true; n];
        let mut heap: BinaryHeap<std::cmp::Reverse<(u32, usize)>> = BinaryHeap::new();
        for i in 0..n.saturating_sub(1) {
            if let Some(&r) = self.ranks.get(&(sym[i], sym[i + 1])) {
                heap.push(std::cmp::Reverse((r, i)));
            }
        }
        while let Some(std::cmp::Reverse((r, i))) = heap.pop() {
            if !alive[i] {
                continue;
            }
            let j = next[i];
            if j >= n || self.ranks.get(&(sym[i], sym[j])) != Some(&r) {
                continue;
            }
            sym[i] = r;
            alive[j] = false;
            let k = next[j];
            next[i] = k;
            if k < n {
                prev[k] = i;
                if let Some(&r2) = self.ranks.get(&(sym[i], sym[k])) {
                    heap.push(std::cmp::Reverse((r2, i)));
                }
            }
            let p = prev[i];
            if p != usize::MAX {
                if let Some(&r2) = self.ranks.get(&(sym[p], sym[i])) {
                    heap.push(std::cmp::Reverse((r2, p)));
                }
            }
        }
        let mut i = 0;
        while i < n {
            out.push(sym[i] as usize);
            i = next[i];
        }
    }

    /// Ids of `s`; a special token's name gives its id.
    fn encode(&self, s: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let plain = |seg: &str, out: &mut Vec<usize>| {
            for (a, b) in chunks(seg) {
                self.encode_chunk(&seg.as_bytes()[a..b], out);
            }
        };
        let (mut seg, mut i) = (0, 0);
        while i < s.len() {
            let special = (s.as_bytes()[i] == b'<')
                .then(|| (self.eot..self.bytes.len()).find(|&id| s.as_bytes()[i..].starts_with(&self.bytes[id])))
                .flatten();
            match special {
                Some(id) => {
                    plain(&s[seg..i], &mut out);
                    out.push(id);
                    i += self.bytes[id].len();
                    seg = i;
                }
                None => i += 1,
            }
        }
        plain(&s[seg..], &mut out);
        out
    }
}

/// Ids of a text: the tokenizer's, or its bytes.
fn encode(tok: Option<&Tok>, text: &[u8]) -> Vec<usize> {
    match tok {
        Some(t) => t.encode(&String::from_utf8_lossy(text)),
        None => text.iter().map(|&b| b as usize).collect(),
    }
}

/// Text of one id.
fn decode(tok: Option<&Tok>, id: usize) -> &[u8] {
    match tok {
        Some(t) => &t.bytes[id],
        None => std::slice::from_ref(&BYTES[id]),
    }
}

static BYTES: [u8; 256] = {
    let mut b = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        b[i] = i as u8;
        i += 1;
    }
    b
};

/// `tokcheck`: the documents of a shard (up to `GEN_BYTES` tokens), decoded
/// and encoded again.
fn tokcheck(tok: &Tok) {
    let path = std::env::var("GEN_SHARD").expect("tokcheck: GEN_SHARD=<file.u16>");
    let raw = std::fs::read(&path).unwrap();
    let limit: usize = env_or("GEN_BYTES", 200_000);
    let ids: Vec<usize> = raw.chunks_exact(2).take(limit).map(|c| u16::from_le_bytes([c[0], c[1]]) as usize).collect();
    let (mut docs, mut bad, mut tokens, mut bytes) = (0, 0, 0, 0);
    for doc in ids.split(|&id| id >= tok.eot).filter(|d| !d.is_empty()) {
        let text: Vec<u8> = doc.iter().flat_map(|&id| tok.bytes[id].iter().copied()).collect();
        let again = encode(Some(tok), &text);
        docs += 1;
        tokens += doc.len();
        bytes += text.len();
        if again != doc {
            bad += 1;
            if bad <= 3 {
                let at = again.iter().zip(doc).position(|(a, b)| a != b).unwrap_or(again.len().min(doc.len()));
                println!("document {docs}: differs at token {at} of {}", doc.len());
            }
        }
    }
    println!("tokcheck: {path}: {docs} documents, {tokens} tokens, {bytes} bytes of text, {bad} documents encoded differently");
    assert_eq!(bad, 0, "tokenizer does not reproduce the shard");
}

/// The weights of `LM_LOAD`, or the initial ones.
fn load(cfg: &Cfg) -> Vec<Vec<f64>> {
    let init = cfg.init();
    let count: usize = init.iter().map(|p| p.len()).sum();
    let Ok(path) = std::env::var("LM_LOAD") else {
        println!("params {count}: no LM_LOAD, initial weights (output is noise)");
        return init;
    };
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.len(), 4 * count, "{path}: not the weights of this LM_* configuration");
    println!("params {count} from {path}");
    let mut vals = bytes.chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()) as f64);
    init.iter().map(|v| vals.by_ref().take(v.len()).collect()).collect()
}

/// Worst difference of the next-token probabilities of one position, and of its logits.
fn row_diff(got: &[f32], want: &[f32]) -> (f64, f64) {
    let (pg, pw) = (softmax(got), softmax(want));
    let dp = pg.iter().zip(&pw).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
    let dl = got.iter().zip(want).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
    (dp, dl)
}

/// `check`: the step programs against the forward program on the same
/// positions, one text per lane (`GEN_LANES`, default 1):
/// - lanes: every lane but the last starts 3 runs after the one before and
///   sits out every fifth run; the last stays idle until the others are done,
///   then runs alone;
/// - save and restore: a lane's state after half its text, copied into the
///   last lane and back into itself after it moved on; both finish the text;
/// - prefill (`GEN_CHUNK = t > 1`): three quarters of a text in chunks of `t`
///   (then single tokens), the rest one by one.
fn check(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], tok: Option<&Tok>, ctx: usize, window: usize) {
    let scfg = spin_config(cfg, ctx, window);
    let weights = SpinWeights::from_f64(&scfg, params).unwrap();
    let path = std::env::var("LM_CORPUS").unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    let corpus = std::fs::read(&path).unwrap();
    let lanes: usize = env_or("GEN_LANES", 1);
    let chunk: usize = env_or("GEN_CHUNK", 1);
    let vocab = crate::vocab();
    // more than enough bytes for ctx + 1 tokens, a different place per lane
    let span = 16 * (ctx + 1);
    let texts: Vec<Vec<usize>> = (0..lanes)
        .map(|j| {
            let at = corpus.len() * 9 / 10 + j * span;
            let mut ids = encode(tok, &corpus[at..(at + span).min(corpus.len())]);
            ids.truncate(ctx + 1);
            assert_eq!(ids.len(), ctx + 1, "corpus too short");
            ids
        })
        .collect();
    let want: Vec<Vec<f32>> = {
        let reference = Windowed::new(rt, cfg, params, ctx);
        texts.iter().map(|t| reference.all(rt, &t[..ctx])).collect()
    };
    let row = |j: usize, t: usize| &want[j][t * vocab..(t + 1) * vocab];
    let tol: f64 = env_or("GEN_TOL", 5e-5);
    let unit = if tok.is_some() { "token" } else { "byte" };
    let bits = |v: f64| v / ctx as f64 / std::f64::consts::LN_2;
    let mut worst_all = 0.0f64;

    let mut decode = self::lanes(rt, &scfg, Weights::Host(&weights), lanes, 1);
    for j in 0..lanes {
        decode.reset(rt, j);
    }
    let mut fed = vec![0usize; lanes];
    let mut worst = vec![(0.0f64, 0.0f64); lanes];
    let (mut nll_ref, mut nll_step) = (vec![0.0f64; lanes], vec![0.0f64; lanes]);
    let (mut runs, mut lane_steps, mut same_pick) = (0usize, 0usize, 0usize);
    while fed.iter().any(|&n| n < ctx) {
        let others_done = fed[..lanes - 1].iter().all(|&n| n == ctx);
        let active = |j: usize| {
            fed[j] < ctx
                && if lanes == 1 {
                    true
                } else if j == lanes - 1 {
                    others_done
                } else {
                    runs >= 3 * j && (runs + j) % 5 != 4
                }
        };
        let work: Vec<Option<&[usize]>> =
            (0..lanes).map(|j| active(j).then(|| &texts[j][fed[j]..fed[j] + 1])).collect();
        let stepping: Vec<usize> = (0..lanes).filter(|&j| work[j].is_some()).collect();
        let logits = decode.run(rt, &work);
        let picks = decode.best(rt);
        runs += 1;
        for j in stepping {
            let got = &logits[j * vocab..(j + 1) * vocab];
            let top = (0..vocab).max_by(|&a, &b| got[a].total_cmp(&got[b])).unwrap();
            same_pick += (picks[j] == top) as usize;
            let (dp, dl) = row_diff(got, row(j, fed[j]));
            worst[j] = (worst[j].0.max(dp), worst[j].1.max(dl));
            let next = texts[j][fed[j] + 1];
            nll_step[j] -= softmax(got)[next].ln();
            nll_ref[j] -= softmax(row(j, fed[j]))[next].ln();
            fed[j] += 1;
            lane_steps += 1;
        }
    }
    for j in 0..lanes {
        println!(
            "check lane {j}: {ctx} positions, vocab {vocab}, step window {window}: worst |Δp| {:.3e}, worst |Δlogit| {:.3e}; bits per {unit} window {:.4}, step {:.4}",
            worst[j].0,
            worst[j].1,
            bits(nll_ref[j]),
            bits(nll_step[j])
        );
        worst_all = worst_all.max(worst[j].0);
    }
    println!("check lanes: {lanes} lanes, {runs} runs, {lane_steps} lane steps; device argmax equal to the host's on {same_pick}");
    assert_eq!(same_pick, lane_steps, "device argmax");

    // save and restore
    let (half, spare) = (ctx / 2, lanes - 1);
    decode.reset(rt, 0);
    for t in 0..half {
        decode.step(rt, 0, texts[0][t]);
    }
    let saved = decode.save(rt, 0);
    for t in half..(half + 3).min(ctx) {
        decode.step(rt, 0, texts[0][t]);
    }
    decode.restore(rt, 0, &saved);
    decode.restore(rt, spare, &saved);
    let mut worst_sr = 0.0f64;
    for t in half..ctx {
        let mut work: Vec<Option<&[usize]>> = vec![None; lanes];
        work[0] = Some(&texts[0][t..t + 1]);
        work[spare] = Some(&texts[0][t..t + 1]);
        let logits = decode.run(rt, &work);
        for j in [0, spare] {
            worst_sr = worst_sr.max(row_diff(&logits[j * vocab..(j + 1) * vocab], row(0, t)).0);
        }
    }
    println!(
        "check save/restore: state of lane 0 after {half} positions into lanes 0 and {spare}, {} more positions each: worst |Δp| {worst_sr:.3e}",
        ctx - half
    );
    worst_all = worst_all.max(worst_sr);

    // prefill
    if chunk > 1 {
        let mut pre = self::lanes(rt, &scfg, Weights::Of(&decode), 1, chunk);
        let prompt = ctx * 3 / 4;
        let mut worst_pre = 0.0f64;
        // chunk ends against the forward program
        pre.reset(rt, 0);
        for (i, ids) in texts[0][..prompt].chunks_exact(chunk).enumerate() {
            let got = pre.run(rt, &[Some(ids)]);
            worst_pre = worst_pre.max(row_diff(&got, row(0, (i + 1) * chunk - 1)).0);
        }
        // the whole prompt, then on one by one
        let (state, logits) = prefill(rt, Some(&mut pre), &mut decode, &texts[0][..prompt]);
        worst_pre = worst_pre.max(row_diff(&logits, row(0, prompt - 1)).0);
        decode.restore(rt, spare, &state);
        for t in prompt..ctx {
            let got = decode.step(rt, spare, texts[0][t]);
            worst_pre = worst_pre.max(row_diff(&got, row(0, t)).0);
        }
        println!(
            "check prefill: {prompt} positions as {} chunks of {chunk} and {} single, then {} one by one in lane {spare}: worst |Δp| {worst_pre:.3e}",
            prompt / chunk,
            prompt % chunk,
            ctx - prompt
        );
        worst_all = worst_all.max(worst_pre);
    }
    assert!(worst_all <= tol, "step and window programs disagree: {worst_all:.3e} > {tol:.1e}");
    println!("check: ok (worst |Δp| {worst_all:.3e}, tolerance {tol:.1e})");
}

/// One multiple-choice item of an eval file: a line
/// `{"suite": …, "prompt": …, "options": […], "answer": i}` (other fields
/// are not read). A special token's name in the text is that token.
struct Item {
    suite: String,
    prompt: Vec<usize>,
    options: Vec<Vec<usize>>,
    /// Bytes of each option's text (for the normalized score).
    bytes: Vec<usize>,
    answer: usize,
}

fn eval_items(tok: Option<&Tok>) -> Vec<Item> {
    let path = std::env::var("GEN_EVAL").expect("eval: GEN_EVAL=<jsonl>");
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let items: Vec<Item> = text
        .lines()
        .filter(|l| !l.trim().is_empty())
        .enumerate()
        .map(|(n, line)| {
            let v: serde_json::Value = serde_json::from_str(line).unwrap_or_else(|e| panic!("{path} line {}: {e}", n + 1));
            let ids = |t: &serde_json::Value| encode(tok, t.as_str().unwrap_or_else(|| panic!("{path} line {}: text", n + 1)).as_bytes());
            let options: Vec<Vec<usize>> = v["options"].as_array().expect("options").iter().map(ids).collect();
            let answer = v["answer"].as_u64().expect("answer") as usize;
            assert!(answer < options.len() && options.iter().all(|o| !o.is_empty()), "{path} line {}: options", n + 1);
            let bytes = options.iter().map(|o| o.iter().map(|&id| decode(tok, id).len()).sum()).collect();
            Item { suite: v["suite"].as_str().unwrap_or("").to_string(), prompt: ids(&v["prompt"]), options, bytes, answer }
        })
        .collect();
    println!("eval: {} items from {path}", items.len());
    items
}

/// `evaltok`: per item `{"prompt": [ids], "options": [[ids], …]}` to `GEN_OUT`.
fn evaltok(tok: Option<&Tok>) {
    let out: Vec<String> = eval_items(tok)
        .iter()
        .map(|it| serde_json::json!({"prompt": it.prompt, "options": it.options}).to_string() + "\n")
        .collect();
    let path = std::env::var("GEN_OUT").expect("evaltok: GEN_OUT=<jsonl>");
    std::fs::write(&path, out.concat()).unwrap();
    println!("wrote {path}");
}

/// Log-probability of token `target` under each `(row, target)`'s logits
/// (`row` of `logits`, `vocab` wide), rows shared out over a few threads.
fn log_probs(logits: &[f32], vocab: usize, wanted: &[(usize, usize)]) -> Vec<f64> {
    let one = |&(row, target): &(usize, usize)| {
        let row = &logits[row * vocab..(row + 1) * vocab];
        let top = row.iter().fold(f32::MIN, |a, &b| a.max(b));
        let sum: f64 = row.iter().map(|&v| ((v - top) as f64).exp()).sum();
        (row[target] - top) as f64 - sum.ln()
    };
    std::thread::scope(|sc| {
        let threads: Vec<_> = wanted.chunks(4).map(|part| sc.spawn(move || part.iter().map(one).collect::<Vec<f64>>())).collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    })
}

/// `eval`: an option's score is the sum of the log-probabilities of its
/// tokens after the prompt, and the item's pick the option with the
/// largest (the first of a tie). Per suite: accuracy, its standard error
/// `sqrt(p(1 − p) / n)` and the chance level (the mean of one over the
/// number of options); also the accuracy with each score divided by the
/// option's length in bytes (`acc_norm` of lm-evaluation-harness). An item whose prompt and longest option are more
/// than the checkpoint's window (`LM_CTX`) is not scored, and counted.
///
/// A prompt runs once, in a lane of the `prompts` program; its last run
/// gives every option's first token, and each option of more tokens goes
/// on from a copy of that state in a lane of `options` (`GEN_LANES` of
/// them, default 32, and half as many prompt lanes). `GEN_EVAL_SHARE=0`:
/// every option is a stream of its own from the prompt's first token
/// instead (the same scores, more runs). `GEN_OUT=<json>`: the result.
fn eval(rt: &Runtime, prompts: &mut Lanes, options: &mut Lanes, fresh: &Lanes, items: &[Item], ctx: usize) {
    let t0 = Instant::now();
    let vocab = options.vocab;
    let share = env_or("GEN_EVAL_SHARE", 1) == 1;
    let fits = |it: &Item| !it.prompt.is_empty() && it.prompt.len() + it.options.iter().map(|o| o.len()).max().unwrap() <= ctx;
    let mut scores: Vec<Vec<f64>> = items.iter().map(|it| vec![0.0; it.options.len()]).collect();
    let (mut runs, mut stepped) = (0usize, 0usize);
    // items still to start, the longest prompt last (taken first)
    let mut queue: Vec<usize> = (0..items.len()).filter(|&i| fits(&items[i])).collect();
    queue.sort_by_key(|&i| items[i].prompt.len());
    // a prompt lane: its item and how many prompt tokens are in (all of
    // them: it waits for option lanes, `left` options still to place)
    let mut pl: Vec<Option<(usize, usize)>> = vec![None; if share { prompts.b } else { 0 }];
    let mut left: Vec<Vec<usize>> = vec![Vec::new(); pl.len()];
    // an option lane: (item, option), how many of the stream's tokens are
    // in, and where the stream starts in prompt + option
    let mut ol: Vec<Option<((usize, usize), usize)>> = vec![None; options.b];
    // without sharing: (item, option) streams still to start
    let mut whole: Vec<(usize, usize)> = Vec::new();
    if !share {
        whole = queue.drain(..).flat_map(|i| (0..items[i].options.len()).map(move |o| (i, o))).collect();
        whole.sort_by_key(|&(i, o)| items[i].prompt.len() + items[i].options[o].len());
    }
    // token `n` of the stream of an option lane: the option's alone when
    // the prompt came as a copied state
    let offset = |i: usize| if share { items[i].prompt.len() } else { 0 };
    let token = |(i, o): (usize, usize), n: usize| {
        let it = &items[i];
        if n < it.prompt.len() { it.prompt[n] } else { it.options[o][n - it.prompt.len()] }
    };
    let len = |(i, o): (usize, usize)| items[i].prompt.len() + items[i].options[o].len();
    loop {
        // prompts that are in: their options into free option lanes
        for p in 0..pl.len() {
            while let (Some(&o), Some(lane)) = (left[p].last(), ol.iter().position(|a| a.is_none())) {
                let i = pl[p].unwrap().0;
                options.take(rt, lane, prompts, p);
                ol[lane] = Some(((i, o), offset(i)));
                left[p].pop();
            }
            if pl[p].is_some_and(|(i, n)| n == items[i].prompt.len()) && left[p].is_empty() {
                pl[p] = None;
            }
        }
        for (p, slot) in pl.iter_mut().enumerate().filter(|(_, slot)| slot.is_none()) {
            let Some(i) = queue.pop() else { break };
            prompts.take(rt, p, fresh, 0);
            *slot = Some((i, 0));
        }
        for (lane, slot) in ol.iter_mut().enumerate().filter(|(_, slot)| slot.is_none()) {
            let Some(q) = whole.pop() else { break };
            options.take(rt, lane, fresh, 0);
            *slot = Some((q, 0));
        }
        if pl.iter().all(|a| a.is_none()) && ol.iter().all(|a| a.is_none()) {
            break;
        }
        // one run of the prompts: a prompt's last token gives each option's first
        // (only when an option lane is free: with all of them busy the
        // prompts wait, and more of them go in one run later)
        let feeding = |a: &Option<(usize, usize)>| a.filter(|&(i, n)| n < items[i].prompt.len());
        if pl.iter().any(|a| feeding(a).is_some()) && ol.iter().any(|a| a.is_none()) {
            let fed: Vec<[usize; 1]> = pl.iter().map(|a| [feeding(a).map_or(0, |(i, n)| items[i].prompt[n])]).collect();
            let work: Vec<Option<&[usize]>> = (0..pl.len()).map(|p| feeding(&pl[p]).map(|_| fed[p].as_slice())).collect();
            prompts.advance(rt, &work);
            runs += 1;
            stepped += work.iter().flatten().count();
            let last = |a: &Option<(usize, usize)>| feeding(a).is_some_and(|(i, n)| n + 1 == items[i].prompt.len());
            let logits = pl.iter().any(last).then(|| prompts.logits(rt));
            let mut wanted: Vec<(usize, usize)> = Vec::new();
            for (p, _) in pl.iter().enumerate().filter(|(_, a)| last(a)) {
                wanted.extend(items[pl[p].unwrap().0].options.iter().map(|o| (p, o[0])));
            }
            let mut got = logits.map(|l| log_probs(&l, vocab, &wanted)).unwrap_or_default().into_iter();
            for p in 0..pl.len() {
                let Some((i, n)) = feeding(&pl[p]) else { continue };
                pl[p] = Some((i, n + 1));
                if n + 1 == items[i].prompt.len() {
                    for (o, opt) in items[i].options.iter().enumerate() {
                        scores[i][o] += got.next().unwrap();
                        if opt.len() > 1 {
                            left[p].push(o);
                        }
                    }
                }
            }
        }
        // one run of the options: every lane's next token, scored when it is an option's
        if ol.iter().any(|a| a.is_some()) {
            let fed: Vec<[usize; 1]> = ol.iter().map(|a| [a.map_or(0, |(q, n)| token(q, n))]).collect();
            let work: Vec<Option<&[usize]>> = (0..ol.len()).map(|l| ol[l].map(|_| fed[l].as_slice())).collect();
            options.advance(rt, &work);
            runs += 1;
            stepped += work.iter().flatten().count();
            let scored = |a: &Option<((usize, usize), usize)>| a.is_some_and(|((i, _), n)| n + 1 >= items[i].prompt.len());
            let wanted: Vec<(usize, usize)> =
                ol.iter().enumerate().filter(|(_, a)| scored(a)).map(|(lane, a)| (lane, a.map(|(q, n)| token(q, n + 1)).unwrap())).collect();
            let logits = (!wanted.is_empty()).then(|| options.logits(rt));
            let mut got = logits.map(|l| log_probs(&l, vocab, &wanted)).unwrap_or_default().into_iter();
            for slot in ol.iter_mut() {
                let Some((q, n)) = *slot else { continue };
                if scored(slot) {
                    scores[q.0][q.1] += got.next().unwrap();
                }
                *slot = (n + 2 < len(q)).then_some((q, n + 1));
            }
        }
    }
    let lanes = options.b;
    let seconds = t0.elapsed().as_secs_f64();
    let mut suites: Vec<String> = Vec::new();
    for it in items {
        if !suites.contains(&it.suite) {
            suites.push(it.suite.clone());
        }
    }
    let mut picks: Vec<i64> = Vec::new();
    let mut picks_norm: Vec<i64> = Vec::new();
    let mut total = (0usize, 0usize);
    let mut rows = Vec::new();
    for suite in &suites {
        let (mut n, mut right, mut over, mut chance, mut right_norm) = (0usize, 0usize, 0usize, 0.0f64, 0usize);
        for (it, sc) in items.iter().zip(&scores).filter(|(it, _)| &it.suite == suite) {
            if !fits(it) {
                over += 1;
                picks.push(-1);
                picks_norm.push(-1);
                continue;
            }
            let pick = (0..sc.len()).rev().max_by(|&a, &b| sc[a].total_cmp(&sc[b])).unwrap();
            picks.push(pick as i64);
            let per = |o: usize| sc[o] / it.bytes[o].max(1) as f64;
            let pick_norm = (0..sc.len()).rev().max_by(|&a, &b| per(a).total_cmp(&per(b))).unwrap();
            picks_norm.push(pick_norm as i64);
            right_norm += (pick_norm == it.answer) as usize;
            n += 1;
            right += (pick == it.answer) as usize;
            chance += 1.0 / sc.len() as f64;
        }
        let acc = right as f64 / n.max(1) as f64;
        let se = (acc * (1.0 - acc) / n.max(1) as f64).sqrt();
        let acc_norm = right_norm as f64 / n.max(1) as f64;
        let se_norm = (acc_norm * (1.0 - acc_norm) / n.max(1) as f64).sqrt();
        println!(
            "eval {suite}: {right} of {n} right, accuracy {acc:.4} (standard error {se:.4}, chance {:.4}), per byte {acc_norm:.4} ({se_norm:.4}), {over} over {ctx} tokens",
            chance / n.max(1) as f64
        );
        total = (total.0 + n, total.1 + right);
        rows.push(serde_json::json!({
            "suite": suite, "items": n, "correct": right, "accuracy": acc, "stderr": se,
            "correct_norm": right_norm, "accuracy_norm": acc_norm, "stderr_norm": se_norm,
            "chance": chance / n.max(1) as f64, "over_length": over,
        }));
    }
    println!(
        "eval: {} items in {seconds:.1}s, {runs} runs of {lanes} lanes, {stepped} tokens ({:.0} tokens/s)",
        total.0,
        stepped as f64 / seconds
    );
    if let Ok(path) = std::env::var("GEN_OUT") {
        let out = serde_json::json!({
            "format": "spin eval 1",
            "weights": std::env::var("LM_LOAD").unwrap_or_default(),
            "eval": std::env::var("GEN_EVAL").unwrap_or_default(),
            "window": ctx, "lanes": lanes, "seconds": seconds, "runs": runs, "tokens": stepped,
            "items": total.0, "correct": total.1, "suites": rows, "picks": picks, "picks_norm": picks_norm,
        });
        std::fs::write(&path, serde_json::to_string_pretty(&out).unwrap() + "\n").unwrap();
        println!("wrote {path}");
    }
}

/// A uniform number in `[0, 1)` as the device takes it.
fn uniform(rng: &mut Rng) -> f32 {
    (rng.next_f64() as f32).min(1.0 - f32::EPSILON / 2.0)
}

/// `drawcheck`: the device's draws against the host's from the same logits
/// and the same uniform numbers, `GEN_BYTES` runs of `GEN_LANES` lanes (each
/// fed what the device drew, idle now and then), lane `j` with setting
/// `j mod 6` of the list below. A draw counts as the same when the ids are
/// equal, as within rounding when the host's cumulative weights put the
/// target within `GEN_TOL` (default 2e-6, of the total) of the device's id.
fn drawcheck(rt: &Runtime, s: &mut Lanes, start: usize, count: usize, seed: u64) {
    let settings: [(f32, usize); 6] = [(0.8, 0), (1.0, 40), (0.7, 200), (1.3, 1), (0.0, 0), (0.5, 5000)];
    let tol: f64 = env_or("GEN_TOL", 2e-6);
    let (lanes, vocab) = (s.b, s.vocab);
    let mut rngs: Vec<Rng> = (0..lanes).map(|j| Rng::new(seed + j as u64)).collect();
    let mut next = vec![start; lanes];
    // per setting: draws, same id, within rounding, wrong; and the largest distance
    let mut tally = [[0usize; 4]; 6];
    let mut worst = [0.0f64; 6];
    for step in 0..count {
        let fed: Vec<[usize; 1]> = next.iter().map(|&id| [id]).collect();
        let idle = |j: usize| step > 0 && (step + 3 * j) % 11 == 0;
        let work: Vec<Option<&[usize]>> = (0..lanes).map(|j| (!idle(j)).then(|| fed[j].as_slice())).collect();
        let draws: Vec<Option<Draw>> = (0..lanes)
            .map(|j| {
                let (temp, topk) = settings[j % 6];
                (!idle(j)).then(|| Draw { temp, topk, u: uniform(&mut rngs[j]) })
            })
            .collect();
        s.advance_drawn(rt, &work, &draws);
        let (picks, logits) = (s.picks(rt), s.logits(rt));
        for j in (0..lanes).filter(|&j| !idle(j)) {
            let (d, row, got) = (draws[j].unwrap(), &logits[j * vocab..(j + 1) * vocab], picks[j]);
            let t = &mut tally[j % 6];
            t[0] += 1;
            next[j] = got;
            if got == host_pick(row, &d) {
                t[1] += 1;
                continue;
            }
            // how far the target is from the device's id, in the host's weights
            let miss = if d.temp <= 0.0 || got >= vocab {
                f64::INFINITY
            } else {
                let cdf = host_cdf(row, &d);
                let (total, below) = (cdf[vocab - 1], if got == 0 { 0.0 } else { cdf[got - 1] });
                let target = d.u as f64 * total;
                if cdf[got] == below { f64::INFINITY } else { (below - target).max(target - cdf[got]) / total }
            };
            worst[j % 6] = worst[j % 6].max(miss);
            t[if miss <= tol { 2 } else { 3 }] += 1;
        }
    }
    println!("drawcheck: {count} runs of {lanes} lanes, vocabulary {vocab}, tolerance {tol:.1e} of the total weight");
    let mut wrong = 0;
    for (i, ((temp, topk), t)) in settings.iter().zip(&tally).enumerate().filter(|(_, (_, t))| t[0] > 0) {
        println!(
            "  temp {temp}, top-k {topk}: {} draws, {} the same id, {} within rounding (farthest {:.2e}), {} wrong",
            t[0], t[1], t[2], worst[i], t[3]
        );
        wrong += t[3];
    }
    println!("drawcheck: {}", if wrong == 0 { "ok" } else { "FAILED" });
    assert_eq!(wrong, 0, "drawcheck: device and host draws differ");
}

pub fn run(cfg: &Cfg) {
    let mode = std::env::var("GEN_MODE").unwrap_or_else(|_| "step".into());
    let ctx: usize = env_or("LM_CTX", 256);
    let window = match cfg.opts().window {
        0 => env_or("GEN_WINDOW", ctx),
        w => w,
    };
    if mode == "sidecar" {
        let path = std::env::var("LM_LOAD").expect("sidecar: LM_LOAD=<weights>");
        let count: usize = cfg.init().iter().map(|p| p.len()).sum();
        let len = std::fs::metadata(&path).unwrap().len() as usize;
        assert_eq!(len, 4 * count, "{path}: not the weights of this LM_* configuration");
        return write_settings(cfg, &path, count);
    }
    let tok = tokenizer();
    let tok = tok.as_ref();
    if mode == "tokcheck" {
        return tokcheck(tok.expect("tokcheck: LM_TOK_JSON or LM_TOKENS"));
    }
    if mode == "evaltok" {
        return evaltok(tok);
    }
    assert!(tok.is_some() || crate::vocab() >= 256, "bytes need LM_VOCAB >= 256");
    let params = load(cfg);
    let rt = Runtime::cuda_capturable().expect("needs the CUDA backend (an NVIDIA GPU, --features cuda)");
    println!("backend: {:?} — {}", rt.kind(), rt.name());
    if mode == "check" {
        return check(&rt, cfg, &params, tok, ctx, window);
    }
    if mode == "eval" {
        let items = eval_items(tok);
        let scfg = spin_config(cfg, ctx, window);
        let weights = SpinWeights::from_f64(&scfg, &params).unwrap();
        drop(params);
        let b: usize = env_or("GEN_LANES", 32);
        let mut options = lanes(&rt, &scfg, Weights::Host(&weights), b, 1);
        drop(weights);
        let mut prompts = lanes(&rt, &scfg, Weights::Of(&options), (b / 2).max(1), 1);
        let fresh = lanes(&rt, &scfg, Weights::Of(&options), 1, 1);
        return eval(&rt, &mut prompts, &mut options, &fresh, &items, ctx);
    }
    let prompt: Vec<u8> = match std::env::var("GEN_PROMPT_FILE") {
        Ok(p) => std::fs::read(p).unwrap(),
        Err(_) => std::env::var("GEN_PROMPT").unwrap_or_else(|_| "\n== History ==\n".into()).into_bytes(),
    };
    let prompt_ids = encode(tok, &prompt);
    assert!(!prompt_ids.is_empty(), "gen: empty prompt");
    let count: usize = env_or("GEN_BYTES", 400);
    let temp: f64 = env_or("GEN_TEMP", 0.8);
    let topk: usize = env_or("GEN_TOPK", 0);
    let seed: u64 = env_or("GEN_SEED", 1);
    // sampling ends at the end-of-text token
    let stop = tok.filter(|_| env_or("GEN_STOP", 1) == 1).map(|t| t.eot);
    let unit = if tok.is_some() { "token" } else { "byte" };
    let vocab = crate::vocab();
    println!(
        "--- prompt ({} {unit}s), then up to {count} sampled (temp {temp}, top-k {topk}, seed {seed}) ---",
        prompt_ids.len()
    );
    let mut text: Vec<u8> = prompt_ids.iter().flat_map(|&id| decode(tok, id).iter().copied()).collect();
    let quarters = |marks: &[f64]| -> String {
        let per = (count / 4).max(1) as f64;
        let q: Vec<String> = marks
            .iter()
            .scan(0.0, |last, &m| {
                let ms = 1e3 * (m - *last) / per;
                *last = m;
                Some(format!("{ms:.2}"))
            })
            .collect();
        q.join(" ")
    };
    // the text as it is produced
    let show = |piece: &[u8], text: &mut Vec<u8>| {
        let mut out = std::io::stdout().lock();
        out.write_all(piece).unwrap();
        out.flush().unwrap();
        text.extend_from_slice(piece);
    };
    show(&text.clone(), &mut Vec::new());
    if mode == "window" {
        let reference = Windowed::new(&rt, cfg, &params, ctx);
        drop(params);
        let mut rng = Rng::new(seed);
        let mut ids = prompt_ids.clone();
        let mut marks: Vec<f64> = Vec::new();
        let t0 = Instant::now();
        let mut made = 0;
        while made < count {
            let id = sample(&reference.next(&rt, &ids), temp, topk, &mut rng);
            if Some(id) == stop {
                break;
            }
            ids.push(id);
            made += 1;
            show(decode(tok, id), &mut text);
            if made % (count / 4).max(1) == 0 {
                marks.push(t0.elapsed().as_secs_f64());
            }
        }
        let seconds = t0.elapsed().as_secs_f64();
        println!("\n---");
        println!(
            "gen window (ctx {ctx}): {made} {unit}s in {seconds:.2}s: {:.1} {unit}s/s, {:.2} ms/{unit}",
            made as f64 / seconds,
            1e3 * seconds / made.max(1) as f64
        );
        println!("ms/{unit} by quarter: {}", quarters(&marks));
    } else {
        assert!(mode == "step" || mode == "drawcheck", "GEN_MODE={mode}: step, window, check, drawcheck, tokcheck or sidecar");
        // `GEN_LANES = b[,b…]`: step programs of b lanes, each sampling b
        // streams from the prompt (seeds `GEN_SEED + lane`); lane 0 of the
        // first is the one printed. `GEN_CHUNK = t`: the prompt goes in t
        // tokens per run. All programs read one copy of the weights on the
        // device (`GEN_SHARE=0`: each uploads its own).
        let tiers: Vec<usize> = std::env::var("GEN_LANES")
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_else(|_| vec![1]);
        let chunk: usize = env_or("GEN_CHUNK", 1);
        let share = env_or("GEN_SHARE", 1) == 1;
        let scfg = spin_config(cfg, ctx, window);
        let weights = SpinWeights::from_f64(&scfg, &params).unwrap();
        drop(params);
        let first = lanes(&rt, &scfg, Weights::Host(&weights), tiers[0], 1);
        let from = if share { Weights::Of(&first) } else { Weights::Host(&weights) };
        let rest: Vec<Lanes> = tiers[1..].iter().map(|&b| lanes(&rt, &scfg, from, b, 1)).collect();
        let mut pre = (chunk > 1).then(|| lanes(&rt, &scfg, from, 1, chunk));
        let mut programs = vec![first];
        programs.extend(rest);
        drop(weights);
        if mode == "drawcheck" {
            return drawcheck(&rt, &mut programs[0], prompt_ids[0], count, seed);
        }
        // the device picks (the most likely token, or a draw with the lane's
        // uniform number) and no logits come back; `GEN_DEVICE=0`: the
        // logits come back and the host samples
        let greedy = temp <= 0.0;
        let device = greedy || env_or("GEN_DEVICE", 1) == 1;
        for (tier, s) in programs.iter_mut().enumerate() {
            let lanes = s.b;
            let t0 = Instant::now();
            let (state, start) = prefill(&rt, pre.as_mut(), s, &prompt_ids);
            let mut rngs: Vec<Rng> = (0..lanes).map(|j| Rng::new(seed + j as u64)).collect();
            let mut next: Vec<usize> = (0..lanes)
                .map(|j| {
                    s.restore(&rt, j, &state);
                    sample(&start, temp, topk, &mut rngs[j])
                })
                .collect();
            let prompt_seconds = t0.elapsed().as_secs_f64();
            let t0 = Instant::now();
            // seconds since the first sampled position at the end of each quarter
            let mut marks: Vec<f64> = Vec::new();
            let mut live = vec![true; lanes];
            let (mut made, mut total) = (0, 0);
            // `GEN_PHASES=1`: where a run's time goes (each run is waited for, so the rate drops a little)
            let (mut read_s, mut sample_s) = (0.0f64, 0.0f64);
            if env_or("GEN_PHASES", 0) == 1 {
                s.phases = Some(Default::default());
            }
            while made < count && live.iter().any(|&l| l) {
                for j in 0..lanes {
                    live[j] = live[j] && Some(next[j]) != stop;
                }
                if live[0] && tier == 0 {
                    show(decode(tok, next[0]), &mut text);
                }
                let picked: Vec<[usize; 1]> = next.iter().map(|&id| [id]).collect();
                let work: Vec<Option<&[usize]>> = (0..lanes).map(|j| live[j].then(|| picked[j].as_slice())).collect();
                let stepping = work.iter().filter(|w| w.is_some()).count();
                if stepping == 0 {
                    break;
                }
                total += stepping;
                made += 1;
                if device && !greedy {
                    let draws: Vec<Option<Draw>> = (0..lanes)
                        .map(|j| live[j].then(|| Draw { temp: temp as f32, topk, u: uniform(&mut rngs[j]) }))
                        .collect();
                    s.advance_drawn(&rt, &work, &draws);
                } else {
                    s.advance(&rt, &work);
                }
                let tr = Instant::now();
                if device {
                    next = if greedy { s.best(&rt) } else { s.picks(&rt) };
                    read_s += tr.elapsed().as_secs_f64();
                } else {
                    let all = s.logits(&rt);
                    read_s += tr.elapsed().as_secs_f64();
                    let ts = Instant::now();
                    for j in (0..lanes).filter(|&j| work[j].is_some()) {
                        next[j] = sample(&all[j * vocab..(j + 1) * vocab], temp, topk, &mut rngs[j]);
                    }
                    sample_s += ts.elapsed().as_secs_f64();
                }
                if made % (count / 4).max(1) == 0 {
                    marks.push(t0.elapsed().as_secs_f64());
                }
            }
            let seconds = t0.elapsed().as_secs_f64();
            if tier == 0 {
                println!("\n---");
            }
            let ended = if live.iter().any(|&l| !l) { ", lanes ended at end-of-text" } else { "" };
            let pick = match (greedy, device) {
                (true, _) => ", device argmax",
                (false, true) => ", device sampling",
                (false, false) => ", host sampling",
            };
            println!(
                "gen step (window {window}, {lanes} lanes, prompt in chunks of {chunk}{pick}): {made} runs, {total} {unit}s over all lanes in {seconds:.2}s: {:.1} {unit}s/s in all, {:.1} per lane, {:.2} ms/run (prompt of {} {unit}s: {prompt_seconds:.2}s){ended}",
                total as f64 / seconds,
                total as f64 / seconds / lanes as f64,
                1e3 * seconds / made.max(1) as f64,
                prompt_ids.len()
            );
            println!("ms/run by quarter: {}", quarters(&marks));
            if let Some(p) = s.phases.take() {
                let ms = |v: f64| 1e3 * v / p.runs.max(1) as f64;
                let known = p.write + p.launch + p.wait + read_s + sample_s;
                println!(
                    "phases, ms/run over {} runs: write inputs {:.3}, launch {:.3}, wait for the device {:.3}, read back {:.3}, sample {:.3}, rest of the loop {:.3}",
                    p.runs,
                    ms(p.write),
                    ms(p.launch),
                    ms(p.wait),
                    ms(read_s),
                    ms(sample_s),
                    ms(seconds - known)
                );
            }
            // `GEN_PROFILE=n`: the n slowest kernels of a step, each timed alone
            // (of the program compiled last)
            let top: usize = env_or("GEN_PROFILE", 0);
            if top > 0 && tier + 1 == tiers.len() && pre.is_none() {
                let shapes = &s.built.shapes;
                let prog = s.program();
                let mut times: Vec<(f64, usize)> = prog.order().iter().map(|&i| (prog.time_kernel(&rt, i, 4), i)).collect();
                let sum: f64 = times.iter().map(|t| t.0).sum();
                times.sort_by(|a, b| b.0.total_cmp(&a.0));
                println!("profile: {} kernels, {sum:.3} ms summed", times.len());
                for (ms, i) in times.iter().take(top) {
                    println!("  {ms:.4} ms  k{i} out {:?} reads {:?}", shapes[*i].0, shapes[*i].1);
                }
            }
        }
        // `GEN_HOLD = s`: keep the programs for s seconds (device memory can be read off)
        std::thread::sleep(std::time::Duration::from_secs(env_or("GEN_HOLD", 0)));
    }
    if let Ok(path) = std::env::var("GEN_OUT") {
        std::fs::write(&path, &text).unwrap();
        println!("wrote {path}");
    }
}
