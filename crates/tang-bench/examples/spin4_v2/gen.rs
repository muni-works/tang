//! Text generation from a checkpoint: `spin4_v2 gen` with the model's
//! `LM_*` settings and `LM_LOAD=<weights>`.
//!
//! `GEN_MODE`:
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
//! graph replay),
//! `GEN_ORTHO=0` (no re-orthonormalisation of the carried frames: one
//! Newton step `F ← F·(3I − FᵀF)/2` per byte keeps rounding from adding up),
//! `GEN_PROFILE=n` (the n slowest kernels of a step). The rate is printed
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
    let mut settings = serde_json::Map::new();
    for (i, key) in SETTINGS.iter().enumerate() {
        let value = std::env::var(key).ok().or_else(|| basics.get(i).cloned());
        if let Some(v) = value {
            settings.insert(key.to_string(), serde_json::Value::String(v));
        }
    }
    let doc = serde_json::json!({ "format": "spin4_v2 settings 1", "params": count, "settings": settings });
    let path = format!("{weights}.json");
    std::fs::write(&path, serde_json::to_string_pretty(&doc).unwrap() + "\n").unwrap();
    println!("settings: wrote {path}");
}

/// Before anything reads the settings: those of the checkpoint named by
/// `LM_LOAD` (or `LM_INIT`), where the environment does not set them.
pub fn apply_settings() {
    let Ok(weights) = std::env::var("LM_LOAD").or_else(|_| std::env::var("LM_INIT")) else { return };
    let path = format!("{weights}.json");
    let Ok(text) = std::fs::read_to_string(&path) else { return };
    let doc: serde_json::Value = serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: {e}"));
    let settings = doc["settings"].as_object().unwrap_or_else(|| panic!("{path}: no settings"));
    let (mut taken, mut kept) = (Vec::new(), Vec::new());
    for (key, value) in settings {
        let value = value.as_str().unwrap_or_else(|| panic!("{path}: {key} is not a string"));
        match std::env::var(key) {
            Ok(mine) if mine != value => kept.push(format!("{key}={mine} (file: {value})")),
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

/// `(N⁻¹ [f, n, n], β [f], c [f], mixer [d, d])` of one block, as
/// `spin_block`'s `derive` computes them in the graph (same Newton–Schulz
/// iteration and step count), in f64 on the host: they depend on the
/// weights only.
fn derive_host(
    precession: &[f64],
    log_beta: &[f64],
    log_alpha: &[f64],
    normals: &[f64],
    n: usize,
    d: usize,
    ns_steps: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mul = |a: &[f64], b: &[f64]| -> Vec<f64> {
        let mut c = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    c[i * n + j] += a[i * n + k] * b[k * n + j];
                }
            }
        }
        c
    };
    let mut ninv = Vec::with_capacity(precession.len());
    for p in precession.chunks(n * n) {
        let mut nm = vec![0.0; n * n];
        let mut fro = 0.0;
        for r in 0..n {
            for c in 0..n {
                let s = DT / 4.0 * (p[r * n + c] - p[c * n + r]);
                fro += s * s;
                nm[r * n + c] = if r == c { 1.0 } else { 0.0 } - s;
            }
        }
        let mut x: Vec<f64> = (0..n * n).map(|i| nm[(i % n) * n + i / n] / (1.0 + fro)).collect();
        for _ in 0..=ns_steps {
            let xnx = mul(&x, &mul(&nm, &x));
            x = x.iter().zip(&xnx).map(|(a, b)| 2.0 * a - b).collect();
        }
        ninv.extend(x);
    }
    let beta = log_beta.iter().map(|v| v.exp()).collect();
    let cfac = log_alpha.iter().map(|v| DT / 2.0 * v.exp()).collect();
    let mut mix: Vec<f64> = (0..d * d).map(|i| if i / d == i % d { 1.0 } else { 0.0 }).collect();
    for row in normals.chunks(d) {
        let norm = (row.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        let vhat: Vec<f64> = row.iter().map(|v| v / norm).collect();
        let mut vm = vec![0.0; d];
        for (k, vk) in vhat.iter().enumerate() {
            for j in 0..d {
                vm[j] += vk * mix[k * d + j];
            }
        }
        for i in 0..d {
            for j in 0..d {
                mix[i * d + j] -= 2.0 * vhat[i] * vm[j];
            }
        }
    }
    (ninv, beta, cfac, mix)
}

/// The step graph: inputs, outputs and the carried state.
struct StepGraph {
    graph: TensorGraph,
    /// `[b, t]`: each lane's next `t` tokens.
    tokens: TensorId,
    /// `[b]`: 1 = the lane takes its tokens, 0 = it keeps its state.
    ctl: TensorId,
    /// The weights, in `Cfg::init` order.
    params: Vec<TensorId>,
    /// Per block `[N⁻¹, β, c, mixer]`.
    derived: Vec<[TensorId; 4]>,
    /// `[b, vocab]`: after each lane's last token.
    logits: TensorId,
    /// `[b, 1]`: the id with the largest logit (the highest one of a tie).
    best: TensorId,
    state: Vec<StateIo>,
    /// Intermediates kept as buffers.
    bars: Vec<TensorId>,
}

/// One carried tensor, `[b, …]`. What a lane carries from run to run is the
/// last `start.len()` values of its part; `start` is that before the first
/// token (the values in front of it are rewritten by every run).
struct StateIo {
    input: TensorId,
    output: TensorId,
    /// values per lane
    lane: usize,
    start: Vec<f64>,
}

/// `F·(3I − FᵀF)/2` of frames `[b, f, n, n]`: one Newton step back onto the rotations.
fn ortho_step(g: &mut TensorGraph, frame: TensorId, bars: &mut Vec<TensorId>) -> TensorId {
    let s: Vec<usize> = g.shape(frame).iter().map(|d| d.n()).collect();
    let n = s[3];
    let gram = ein(
        g,
        &s,
        &[n],
        &[(frame, &[D(0), D(1), D(4), D(2)]), (frame, &[D(0), D(1), D(4), D(3)])],
        |a| a[0] * a[1],
    );
    let fg = ein(
        g,
        &s,
        &[n],
        &[(frame, &[D(0), D(1), D(2), D(4)]), (gram, &[D(0), D(1), D(4), D(3)])],
        |a| a[0] * a[1],
    );
    bars.extend([frame, gram, fg]);
    g.map(&[frame, fg], |a| lit(1.5) * a[0] - lit(0.5) * a[1]).unwrap()
}

/// `t` positions of one `spin_block` (`x [b, t, d]`) for `b` lanes, from the
/// carried state. `w` holds the block's weights in graph order, `der` its
/// derived constants. A lane with `ctl = 0` keeps its state.
///
/// The window is carried oldest first with the chunk at its end: `w − 1 + t`
/// rows, of which a run keeps the last `w − 1` and appends its `t`; position
/// `i` of the chunk then reads rows `i ..= i + w − 1`.
#[allow(clippy::too_many_arguments)]
fn step_block(
    g: &mut TensorGraph,
    x: TensorId,
    ctl: TensorId,
    f: usize,
    window: usize,
    opts: &SpinOpts,
    w: &[TensorId],
    der: [TensorId; 4],
    ortho: bool,
    state: &mut Vec<StateIo>,
    bars: &mut Vec<TensorId>,
) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let n = d / f;
    let half = d / 2;
    let (conn_u, conn_v, catalyst_gate, salience, anchor) = (w[0], w[1], w[5], w[6], w[7]);
    let ff_w = (opts.ff == 2).then(|| (w[9], w[10], w[11]));
    let decay_w = opts.decay.then(|| {
        let at = 9 + if opts.ff > 0 { 3 } else { 0 };
        (w[at], w[at + 1])
    });
    let [ninv, beta, cfac, mix] = der;
    // every fiber attends for itself unless the fibers are routed in groups
    let r = if opts.route > 0 { opts.route } else { f };
    assert!(f % r == 0, "LM_ROUTE must divide LM_FIBERS");
    let gs = f / r;
    let keep = window - 1;
    let rows = keep + t;
    let last = t as i64 - 1;

    let id2: &[Ix] = &[D(0), D(1)];
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let id5: &[Ix] = &[D(0), D(1), D(2), D(3), D(4)];
    let lane: &[Ix] = &[D(0)];
    let p4 = [b, t, f, n];
    let p3 = [b, t, f];
    // new where the lane runs, old where it holds
    let held = |a: &[ExprId], new: ExprId, old: usize, ctl: usize| select(a[ctl] - lit(0.5), new, a[old]);

    let x4 = g.reshape(x, &p4).unwrap();
    let psi = normalize_fibers(g, x4);
    let psi3 = g.reshape(psi, &[b, t, d]).unwrap();
    let u = linear_nt(g, psi3, conn_u);
    let v = linear_nt(g, psi3, conn_v);
    let (u, v) = (g.reshape(u, &p4).unwrap(), g.reshape(v, &p4).unwrap());
    bars.extend([psi, u, v]);

    // frames F_i = U_i·F_{i−1} of the chunk (`[b, t, f, n, n]`) and the one carried on
    let frame_in = g.input(&[b, f, n, n]);
    let (frames, frame_last) = if t == 1 {
        // U = I + P·Qᵀ (`frames_of`, low rank), applied to the carried frame
        let fv: &[Ix] = &[D(0), C(0), D(1), D(2)];
        let uu = ein(g, &[b, f], &[n], &[(u, fv), (u, fv)], |a| a[0] * a[1]);
        let vv = ein(g, &[b, f], &[n], &[(v, fv), (v, fv)], |a| a[0] * a[1]);
        let uv = ein(g, &[b, f], &[n], &[(u, fv), (v, fv)], |a| a[0] * a[1]);
        let coef = |g: &mut TensorGraph, which: usize| {
            ein(g, &[b, f], &[], &[(uu, id2), (vv, id2), (uv, id2)], move |a| {
                let (s1, s2) = rotor_coefs(a[0], a[1], a[2]);
                match which {
                    0 => ExprId::ZERO - s2 * a[1],
                    1 => s2 * a[2] + s1,
                    2 => s2 * a[2] - s1,
                    _ => ExprId::ZERO - s2 * a[0],
                }
            })
        };
        let (m00, m10, m01, m11) = (coef(g, 0), coef(g, 1), coef(g, 2), coef(g, 3));
        let row: &[Ix] = &[D(0), C(0), D(1), D(3)];
        let fin: &[Ix] = &[D(0), D(1), D(3), D(2)];
        let uf = ein(g, &[b, f, n], &[n], &[(u, row), (frame_in, fin)], |a| a[0] * a[1]);
        let vf = ein(g, &[b, f, n], &[n], &[(v, row), (frame_in, fin)], |a| a[0] * a[1]);
        bars.extend([m00, m10, m01, m11, uf, vf]);
        let col: &[Ix] = &[D(0), D(1), D(3)];
        let frame = ein(
            g,
            &[b, f, n, n],
            &[],
            &[
                (frame_in, id4),
                (u, fv),
                (v, fv),
                (uf, col),
                (vf, col),
                (m00, id2),
                (m10, id2),
                (m01, id2),
                (m11, id2),
            ],
            |a| a[0] + (a[5] * a[1] + a[6] * a[2]) * a[3] + (a[7] * a[1] + a[8] * a[2]) * a[4],
        );
        let frame = if ortho { ortho_step(g, frame, bars) } else { frame };
        bars.push(frame);
        (g.reshape(frame, &[b, 1, f, n, n]).unwrap(), frame)
    } else {
        // the chunk's own running product from the identity, times the carried frame
        let own = frames_of(g, u, v, true);
        let frames = ein(
            g,
            &[b, t, f, n, n],
            &[n],
            &[(own, &[D(0), D(1), D(2), D(3), D(5)]), (frame_in, &[D(0), D(2), D(5), D(4)])],
            |a| a[0] * a[1],
        );
        bars.extend([own, frames]);
        let end = ein(g, &[b, f, n, n], &[], &[(frames, &[D(0), C(last), D(1), D(2), D(3)])], |a| a[0]);
        (frames, if ortho { ortho_step(g, end, bars) } else { end })
    };
    let frame_out = ein(g, &[b, f, n, n], &[], &[(frame_last, id4), (frame_in, id4), (ctl, lane)], |a| {
        held(a, a[0], 1, 2)
    });
    let eye_f: Vec<f64> = (0..f * n * n).map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 }).collect();
    state.push(StateIo { input: frame_in, output: frame_out, lane: f * n * n, start: eye_f });

    // canonical gauge: ψ̄ = Fᵀ·ψ
    let bar = ein(
        g,
        &p4,
        &[n],
        &[(frames, &[D(0), D(1), D(2), D(4), D(3)]), (psi, &[D(0), D(1), D(2), D(4)])],
        |a| a[0] * a[1],
    );
    bars.push(bar);
    let p5 = [b, t, r, gs, n];
    let bar5 = g.reshape(bar, &p5).unwrap();
    let psi5 = g.reshape(psi, &p5).unwrap();
    let sal3 = g.reshape(salience, &[r, gs, n]).unwrap();
    let beta2 = g.reshape(beta, &[r, gs]).unwrap();
    let anchor3 = g.reshape(anchor, &[r, gs, n]).unwrap();
    let router_w: &[Ix] = &[D(2), C(0), D(3)];
    let router: &[Ix] = &[D(0), D(1), D(2), C(0), D(3)];
    let sal = ein(g, &[b, t, r], &[n], &[(sal3, router_w), (psi5, router)], |a| a[0] * a[1]);
    bars.push(sal);
    // recency lost up to each position of the chunk: Σ_{k ≤ i} softplus(w·ψ_k + b), router fibers
    let cum = decay_w.map(|(dw, db)| {
        let dw3 = g.reshape(dw, &[r, gs, n]).unwrap();
        let db2 = g.reshape(db, &[r, gs]).unwrap();
        let lin = ein(g, &[b, t, r], &[n], &[(dw3, router_w), (psi5, router)], |a| a[0] * a[1]);
        let st = ein(g, &[b, t, r], &[], &[(lin, id3), (db2, &[D(2), C(0)])], |a| {
            (lit(1.0) + (a[0] + a[1]).exp()).ln()
        });
        bars.push(st);
        if t == 1 {
            return st;
        }
        let mask = causal(g, t);
        let cum = ein(g, &[b, t, r], &[t], &[(st, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])], |a| {
            a[0] * a[1].exp()
        });
        bars.push(cum);
        cum
    });

    // the window, oldest first: the rows kept, then the chunk
    let keys_in = g.input(&[b, rows, r, n]);
    let vals_in = g.input(&[b, rows, r, gs, n]);
    let offs_in = g.input(&[b, rows, r]);
    let (tt, kk) = (t as i64, keep as i64);
    let keys = ein(
        g,
        &[b, rows, r, n],
        &[],
        &[
            (keys_in, &[D(0), Shift(1, -tt), D(2), D(3)]),
            (bar5, &[D(0), Shift(1, kk), D(2), C(0), D(3)]),
            (keys_in, id4),
            (ctl, lane),
        ],
        |a| held(a, a[0] + a[1], 2, 3),
    );
    let vals = ein(
        g,
        &[b, rows, r, gs, n],
        &[],
        &[
            (vals_in, &[D(0), Shift(1, -tt), D(2), D(3), D(4)]),
            (bar5, &[D(0), Shift(1, kk), D(2), D(3), D(4)]),
            (vals_in, id5),
            (ctl, lane),
        ],
        |a| held(a, a[0] + a[1], 2, 3),
    );
    // score offset of each row before the chunk's recency: a kept row's own,
    // a chunk row's salience plus the recency up to it (taken off again below)
    let (kept, fresh): (&[Ix], &[Ix]) = (&[D(0), Shift(1, -tt), D(2)], &[D(0), Shift(1, kk), D(2)]);
    let mut eargs: Vec<(TensorId, &[Ix])> = vec![(offs_in, kept), (sal, fresh)];
    if let Some(c) = cum {
        eargs.push((c, fresh));
    }
    let dec_on = cum.is_some();
    let base = ein(g, &[b, rows, r], &[], &eargs, |a| if dec_on { a[0] + a[1] + a[2] } else { a[0] + a[1] });
    bars.push(base);
    // carried on: every row has lost the whole chunk's recency
    let mut oargs: Vec<(TensorId, &[Ix])> = vec![(base, id3), (offs_in, id3), (ctl, lane)];
    let at_end: &[Ix] = &[D(0), C(last), D(2)];
    if let Some(c) = cum {
        oargs.push((c, at_end));
    }
    let offs = ein(g, &[b, rows, r], &[], &oargs, |a| {
        let new = if dec_on { a[0] - a[3] } else { a[0] };
        held(a, new, 1, 2)
    });
    state.push(StateIo { input: keys_in, output: keys, lane: rows * r * n, start: vec![0.0; keep * r * n] });
    state.push(StateIo { input: vals_in, output: vals, lane: rows * f * n, start: vec![0.0; keep * f * n] });
    state.push(StateIo { input: offs_in, output: offs, lane: rows * r, start: vec![-1e30; keep * r] });

    // scores over (lane, router, position i, k back): β·⟨ψ̄_i, key⟩ + offset, row i + w − 1 − k
    let sp = [b, r, t, window];
    let dot = ein(
        g,
        &sp,
        &[n],
        &[(bar5, &[D(0), D(2), D(1), C(0), D(4)]), (keys, &[D(0), Back(2, 3, kk), D(1), D(4)])],
        |a| a[0] * a[1],
    );
    let back: &[Ix] = &[D(0), Back(2, 3, kk), D(1)];
    let mut margs: Vec<(TensorId, &[Ix])> = vec![(dot, id4), (beta2, &[D(1), C(0)]), (base, back)];
    if let Some(c) = cum {
        margs.push((c, &[D(0), D(2), D(1)]));
    }
    let masked = ein(g, &sp, &[], &margs, |a| {
        let sc = a[0] * a[1] + a[2];
        if dec_on { sc - a[3] } else { sc }
    });
    let m = g.reduce(masked, 3, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &sp).unwrap();
    let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 3, Monoid::sum()).unwrap();
    let o = ein(
        g,
        &p5,
        &[window],
        &[(p, &[D(0), D(2), D(1), D(5)]), (vals, &[D(0), Back(1, 5, kk), D(2), D(3), D(4)])],
        |a| a[0] * a[1],
    );
    let mu5 = ein(
        g,
        &p5,
        &[],
        &[(o, id5), (l, &[D(0), D(2), D(1), C(0)]), (anchor3, &[D(2), D(3), D(4)])],
        |a| a[0] / a[1] + a[2],
    );
    bars.extend([dot, masked, p, l, o, mu5]);
    let mu_bar = g.reshape(mu5, &p4).unwrap();
    // back to the fiber: μ = F·(μ̄ + anchor)
    let mu = ein(
        g,
        &p4,
        &[n],
        &[(frames, &[D(0), D(1), D(2), D(3), D(4)]), (mu_bar, &[D(0), D(1), D(2), D(4)])],
        |a| a[0] * a[1],
    );

    // from here on `spin_block`: Cayley step by Woodbury, mixer, gated
    // rotation, feed-forward, back onto the spheres
    let nv: &[Ix] = &[D(2), D(3), D(4)];
    let vk: &[Ix] = &[D(0), D(1), D(2), D(4)];
    let av = ein(g, &p4, &[n], &[(ninv, nv), (mu, vk)], |a| a[0] * a[1]);
    let bv = ein(g, &p4, &[n], &[(ninv, nv), (psi, vk)], |a| a[0] * a[1]);
    let ma = ein(g, &p3, &[n], &[(mu, id4), (av, id4)], |a| a[0] * a[1]);
    let mbv = ein(g, &p3, &[n], &[(mu, id4), (bv, id4)], |a| a[0] * a[1]);
    let pa = ein(g, &p3, &[n], &[(psi, id4), (av, id4)], |a| a[0] * a[1]);
    let pb = ein(g, &p3, &[n], &[(psi, id4), (bv, id4)], |a| a[0] * a[1]);
    let solve = |g: &mut TensorGraph, second: bool| {
        ein(
            g,
            &p3,
            &[],
            &[(ma, id3), (mbv, id3), (pa, id3), (pb, id3), (cfac, &[D(2)])],
            |a| {
                let c = a[4];
                let (s11, s12) = (c * a[0], c * a[1] + lit(1.0));
                let (s21, s22) = (c * a[2] - lit(1.0), c * a[3]);
                let det = s11 * s22 - s12 * s21;
                let x = if second { s11 * a[3] - s21 * a[1] } else { s22 * a[1] - s12 * a[3] };
                c * x / det
            },
        )
    };
    let g1 = solve(g, false);
    let g2 = solve(g, true);
    let y = ein(
        g,
        &p4,
        &[],
        &[(bv, id4), (av, id4), (psi, id4), (g1, id3), (g2, id3)],
        |a| lit(2.0) * (a[0] - a[1] * a[3] - a[0] * a[4]) - a[2],
    );
    bars.extend([mu, av, bv, ma, mbv, pa, pb, g1, g2, y]);
    let post = g.reshape(y, &[b, t, d]).unwrap();
    let mixed = linear_nt(g, post, mix);
    let gate = linear_nt(g, post, catalyst_gate);
    bars.extend([mixed, gate]);
    let mixed = g.reshape(mixed, &[b, t, half, 2]).unwrap();
    let rotated = givens(g, mixed, &[(gate, id3)], |a| {
        let th = a[0].tanh();
        (th.cos(), th.sin())
    });
    bars.push(rotated);
    let rotated = match ff_w {
        Some((w1, b1, w2)) => {
            let r3 = g.reshape(rotated, &[b, t, d]).unwrap();
            let h = linear_nt(g, r3, w1);
            let h = add_bias(g, h, b1);
            let h = g.map(&[h], |a| a[0] * (lit(1.0) / (lit(1.0) + (-a[0]).exp()))).unwrap();
            let down = linear_nt(g, h, w2);
            bars.extend([h, down]);
            let sum = g.map(&[r3, down], |a| a[0] + a[1]).unwrap();
            g.reshape(sum, &p4).unwrap()
        }
        None => g.reshape(rotated, &p4).unwrap(),
    };
    let out = normalize_fibers(g, rotated);
    bars.push(out);
    g.reshape(out, &[b, t, d]).unwrap()
}

/// The whole stack for `t` tokens of each of `b` lanes.
fn step_graph(cfg: &Cfg, window: usize, b: usize, t: usize, ortho: bool) -> StepGraph {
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
    let (d, f, vocab) = (cfg.dim, cfg.fibers, crate::vocab());
    let (n, half, refl) = (d / f, d / 2, cfg.reflections());
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let ctl = g.input(&[b]);
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut derived = Vec::new();
    let mut state = Vec::new();
    let mut bars = Vec::new();
    let mut h = g.gather(emb, 0, tokens, false).unwrap();
    for _ in 0..cfg.layers {
        let mut shapes: Vec<Vec<usize>> = vec![
            vec![d, d],
            vec![d, d],
            vec![f, n * n],
            vec![f],
            vec![f],
            vec![half, d],
            vec![f, n],
            vec![f, n],
            vec![refl, d],
        ];
        shapes.extend(spin_extras(&opts, d, f, 1, refl).into_iter().map(|(s, _)| s));
        let w: Vec<TensorId> = shapes.iter().map(|s| g.input(s)).collect();
        let der = [g.input(&[f, n, n]), g.input(&[f]), g.input(&[f]), g.input(&[d, d])];
        h = step_block(&mut g, h, ctl, f, window, &opts, &w, der, ortho, &mut state, &mut bars);
        params.extend(w);
        derived.push(der);
    }
    // only the last position is read out
    if t > 1 {
        h = ein(&mut g, &[b, 1, d], &[], &[(h, &[D(0), C(t as i64 - 1), D(2)])], |a| a[0]);
        bars.push(h);
    }
    if final_norm() {
        let wn = g.input(&[d]);
        params.push(wn);
        h = rmsnorm(&mut g, h, wn);
        bars.push(h);
    }
    let w_head = g.input(&[vocab, d]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    let logits = linear_nt(&mut g, h, w_head);
    let logits = add_bias(&mut g, logits, b_head);
    let logits = g.reshape(logits, &[b, vocab]).unwrap();
    bars.push(logits);
    let top = g.reduce(logits, 1, Monoid::max()).unwrap();
    let id = g.iota(&[vocab], 0);
    let at_top = ein(
        &mut g,
        &[b, vocab],
        &[],
        &[(logits, &[D(0), D(1)]), (top, &[D(0), C(0)]), (id, &[D(1)])],
        |a| select(a[1] - a[0], lit(-1.0), a[2]),
    );
    let best = g.reduce(at_top, 1, Monoid::max()).unwrap();
    StepGraph { graph: g, tokens, ctl, params, derived, logits, best, state, bars }
}

/// What one stream carries between runs, per state tensor: any step
/// program of the same model and window takes it, whatever its lanes and chunk.
#[derive(Clone)]
struct LaneState(Vec<Vec<f32>>);

/// Where a step program's weights come from.
#[derive(Clone, Copy)]
enum Weights<'a> {
    /// Uploaded: the values in `Cfg::init` order.
    Host(&'a [Vec<f64>]),
    /// The device buffers of another step program of the same model.
    Of(&'a Lanes),
}

/// `crate::compile` for a step program, with inputs bound to another
/// program's buffers (their `inputs` entries are empty).
fn compile_step(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    bars: &[TensorId],
    inputs: &[Vec<f32>],
    shared: &[tang_gpu::program::Shared<'_>],
) -> (Program, Vec<TensorId>) {
    let t0 = Instant::now();
    let (cg, couts) = tang_bench::ir_model::compile_with_barriers(g, outs, bars);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    let program = cg.to_cuda_with(&couts, false);
    crate::KSHAPES.with(|k| {
        *k.borrow_mut() = program
            .kernels
            .iter()
            .map(|kn| {
                let dims = |t: TensorId| cg.shape(t).iter().map(|d| d.n()).collect::<Vec<usize>>();
                (dims(kn.node), kn.reads.iter().map(|&r| dims(r)).collect())
            })
            .collect();
    });
    // buffers with disjoint lifetimes share an allocation; an output is
    // swapped with its input after the run, so it keeps a slot of its own
    let mut plan = cg.plan_memory(&program, &couts, &[]);
    for &o in &couts {
        let node = program.storage(o);
        let Some(i) = program.buffers.iter().position(|b| b.node == node) else { continue };
        let s = plan.slot[i];
        if plan.slot.iter().filter(|&&x| x == s).count() > 1 {
            plan.slot[i] = plan.slot_words.len();
            plan.slot_words.push(program.buffers[i].format.words(program.buffers[i].len).max(1));
            plan.slot_input.push(None);
        }
    }
    let kernels = program.kernels.len();
    let taken: Vec<usize> = shared
        .iter()
        .filter_map(|sh| program.buffers.iter().position(|b| b.input == Some(sh.input)))
        .map(|i| plan.slot[i])
        .collect();
    let own: usize = plan.slot_words.iter().enumerate().filter(|(s, _)| !taken.contains(s)).map(|(_, w)| w).sum();
    let bplan = tang_gpu::program::BufferPlan::from_memory_plan(&plan);
    let prog = Program::with_shared(rt, program, &refs, &bplan, shared);
    println!(
        "step program: {kernels} kernels, {:.0} MiB of its own, {} buffers shared, compiled in {:.1}s",
        own as f64 * 4.0 / 1048576.0,
        shared.len(),
        t0.elapsed().as_secs_f64()
    );
    (prog, couts)
}

/// A compiled step program: `b` lanes (streams), `t` tokens per run.
struct Lanes {
    prog: Program,
    b: usize,
    t: usize,
    vocab: usize,
    tokens: TensorId,
    ctl: TensorId,
    logits: TensorId,
    best: TensorId,
    /// The weights and the constants derived from them, in graph order
    /// (`None`: one the step program does not read, so it has no buffer).
    weights: Vec<Option<TensorId>>,
    /// `(state in, state out)` buffers, exchanged after every run.
    swaps: Vec<(TensorId, TensorId)>,
    /// Per state tensor: values per lane.
    lane: Vec<usize>,
    start: LaneState,
    capture: bool,
}

impl Lanes {
    fn new(rt: &Runtime, cfg: &Cfg, weights: Weights<'_>, window: usize, b: usize, t: usize) -> Self {
        let sg = step_graph(cfg, window, b, t, env_or("GEN_ORTHO", 1) == 1);
        // weights, then each block's derived constants
        let mut wids = sg.params.clone();
        wids.extend(sg.derived.iter().flatten());
        let mut set: Vec<(TensorId, Vec<f64>)> = Vec::new();
        if let Weights::Host(params) = weights {
            assert_eq!(sg.params.len(), params.len(), "parameter count");
            let n = cfg.dim / cfg.fibers;
            let mut derived = Vec::new();
            let mut at = 1;
            for l in 0..cfg.layers {
                let w = &params[at..at + cfg.layer_weights(l)];
                let (ninv, beta, cfac, mix) = derive_host(&w[2], &w[3], &w[4], &w[8], n, cfg.dim, cfg.ns);
                derived.extend([ninv, beta, cfac, mix]);
                at += w.len();
            }
            set.extend(wids.iter().copied().zip(params.iter().cloned().chain(derived)));
        }
        // every lane starts empty: the rows in front of the carried part are never read
        for s in &sg.state {
            let mut lane = vec![*s.start.last().unwrap_or(&0.0); s.lane - s.start.len()];
            lane.extend(&s.start);
            set.push((s.input, lane.repeat(b)));
        }
        let mut inputs = crate::to_f32(&inputs_of(&sg.graph, &set));
        drop(set);
        let shared: Vec<tang_gpu::program::Shared<'_>> = match weights {
            Weights::Host(_) => Vec::new(),
            Weights::Of(donor) => {
                assert_eq!(donor.weights.len(), wids.len(), "weights of another model");
                wids.iter()
                    .zip(&donor.weights)
                    .filter_map(|(mine, theirs)| {
                        let input = input_index(&sg.graph, *mine);
                        inputs[input] = Vec::new();
                        Some(tang_gpu::program::Shared { input, from: &donor.prog, tensor: (*theirs)? })
                    })
                    .collect()
            }
        };
        let mut outs = vec![sg.logits, sg.best];
        outs.extend(sg.state.iter().map(|s| s.output));
        let (prog, couts) = compile_step(rt, &sg.graph, &outs, &sg.bars, &inputs, &shared);
        let input = |t: TensorId| prog.input(input_index(&sg.graph, t));
        let swaps = sg.state.iter().zip(&couts[2..]).map(|(s, o)| (input(s.input), *o)).collect();
        let start = LaneState(sg.state.iter().map(|s| s.start.iter().map(|&v| v as f32).collect()).collect());
        let (tokens, ctl) = (input(sg.tokens), input(sg.ctl));
        let weights = wids
            .iter()
            .map(|w| {
                let k = input_index(&sg.graph, *w);
                prog.has_input(k).then(|| prog.input(k))
            })
            .collect();
        Self {
            prog,
            b,
            t,
            vocab: crate::vocab(),
            tokens,
            ctl,
            logits: couts[0],
            best: couts[1],
            weights,
            swaps,
            lane: sg.state.iter().map(|s| s.lane).collect(),
            start,
            capture: env_or("GEN_GRAPH", 1) == 1,
        }
    }

    /// Where lane `lane`'s carried part of state tensor `i` sits in its buffer.
    fn carried(&self, lane: usize, i: usize, len: usize) -> std::ops::Range<usize> {
        let end = (lane + 1) * self.lane[i];
        end - len..end
    }

    /// Copy a lane's state out.
    fn save(&self, rt: &Runtime, lane: usize) -> LaneState {
        let one = |(i, ((inp, _), s)): (usize, (&(TensorId, TensorId), &Vec<f32>))| {
            if s.is_empty() {
                return Vec::new();
            }
            self.prog.read_words(rt, *inp, self.carried(lane, i, s.len()))
        };
        LaneState(self.swaps.iter().zip(&self.start.0).enumerate().map(one).collect())
    }

    /// Copy a state into a lane: the stream goes on from it.
    fn restore(&self, rt: &Runtime, lane: usize, state: &LaneState) {
        for (i, ((inp, _), s)) in self.swaps.iter().zip(&state.0).enumerate() {
            assert_eq!(s.len(), self.start.0[i].len(), "state of another model or window");
            if !s.is_empty() {
                self.prog.write_words(rt, *inp, self.carried(lane, i, s.len()).start, s);
            }
        }
    }

    /// A lane back to the state before the first token.
    fn reset(&self, rt: &Runtime, lane: usize) {
        self.restore(rt, lane, &self.start);
    }

    /// One run: each lane with work takes its `t` tokens, the others keep
    /// their state. Logits `[b][vocab]` after each lane's last token (rows
    /// of lanes without work mean nothing).
    fn run(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) -> Vec<f32> {
        self.launch(rt, work);
        self.prog.read(rt, self.logits)
    }

    /// [`run`](Self::run) for greedy streams: the device's pick per lane,
    /// the id with the largest logit. No logits are read back.
    fn run_greedy(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) -> Vec<usize> {
        self.launch(rt, work);
        self.best(rt)
    }

    /// The device's pick per lane of the last run.
    fn best(&self, rt: &Runtime) -> Vec<usize> {
        self.prog.read(rt, self.best).iter().map(|&v| v as usize).collect()
    }

    fn launch(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) {
        assert_eq!(work.len(), self.b, "one entry per lane");
        let mut toks = vec![0.0f32; self.b * self.t];
        let mut ctl = vec![0.0f32; self.b];
        for (lane, ids) in work.iter().enumerate() {
            let Some(ids) = ids else { continue };
            assert_eq!(ids.len(), self.t, "tokens per run");
            ctl[lane] = 1.0;
            for (slot, id) in toks[lane * self.t..].iter_mut().zip(*ids) {
                *slot = *id as f32;
            }
        }
        self.prog.write(rt, self.tokens, &toks);
        self.prog.write(rt, self.ctl, &ctl);
        if self.capture && !self.prog.has_graph() {
            self.prog.capture(rt);
        }
        self.prog.run(rt);
        for &(a, b) in &self.swaps {
            self.prog.swap(a, b);
        }
    }

    /// [`run`](Self::run) for one lane of a `t = 1` program: its logits.
    fn step(&mut self, rt: &Runtime, lane: usize, id: usize) -> Vec<f32> {
        let mut work: Vec<Option<&[usize]>> = vec![None; self.b];
        let ids = [id];
        work[lane] = Some(&ids);
        let all = self.run(rt, &work);
        all[lane * self.vocab..(lane + 1) * self.vocab].to_vec()
    }
}

/// The state and next logits after `ids` from an empty stream: whole chunks
/// through the prefill program, the rest one token at a time in lane 0 of
/// `decode` (left holding the state).
fn prefill(rt: &Runtime, chunked: Option<&mut Lanes>, decode: &mut Lanes, ids: &[usize]) -> (LaneState, Vec<f32>) {
    let mut logits = Vec::new();
    let mut done = 0;
    decode.reset(rt, 0);
    if let Some(pre) = chunked {
        pre.reset(rt, 0);
        for chunk in ids.chunks_exact(pre.t) {
            logits = pre.run(rt, &[Some(chunk)]);
            done += chunk.len();
        }
        if done > 0 {
            decode.restore(rt, 0, &pre.save(rt, 0));
        }
    }
    for &id in &ids[done..] {
        logits = decode.step(rt, 0, id);
    }
    logits.truncate(decode.vocab);
    (decode.save(rt, 0), logits)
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

    let mut decode = Lanes::new(rt, cfg, Weights::Host(params), window, lanes, 1);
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
        let mut pre = Lanes::new(rt, cfg, Weights::Of(&decode), window, 1, chunk);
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
    assert!(tok.is_some() || crate::vocab() >= 256, "bytes need LM_VOCAB >= 256");
    let params = load(cfg);
    let rt = Runtime::cuda_capturable().expect("needs the CUDA backend (an NVIDIA GPU, --features cuda)");
    println!("backend: {:?} — {}", rt.kind(), rt.name());
    if mode == "check" {
        return check(&rt, cfg, &params, tok, ctx, window);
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
        assert!(mode == "step", "GEN_MODE={mode}: step, window, check, tokcheck or sidecar");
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
        let first = Lanes::new(&rt, cfg, Weights::Host(&params), window, tiers[0], 1);
        let from = if share { Weights::Of(&first) } else { Weights::Host(&params) };
        let rest: Vec<Lanes> = tiers[1..].iter().map(|&b| Lanes::new(&rt, cfg, from, window, b, 1)).collect();
        let mut pre = (chunk > 1).then(|| Lanes::new(&rt, cfg, from, window, 1, chunk));
        let mut programs = vec![first];
        programs.extend(rest);
        drop(params);
        // greedy: the device picks, no logits come back
        let greedy = temp <= 0.0;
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
                if greedy {
                    next = s.run_greedy(&rt, &work);
                } else {
                    let all = s.run(&rt, &work);
                    for j in (0..lanes).filter(|&j| work[j].is_some()) {
                        next[j] = sample(&all[j * vocab..(j + 1) * vocab], temp, topk, &mut rngs[j]);
                    }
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
            let pick = if greedy { ", device argmax" } else { "" };
            println!(
                "gen step (window {window}, {lanes} lanes, prompt in chunks of {chunk}{pick}): {made} runs, {total} {unit}s over all lanes in {seconds:.2}s: {:.1} {unit}s/s in all, {:.1} per lane, {:.2} ms/run (prompt of {} {unit}s: {prompt_seconds:.2}s){ended}",
                total as f64 / seconds,
                total as f64 / seconds / lanes as f64,
                1e3 * seconds / made.max(1) as f64,
                prompt_ids.len()
            );
            println!("ms/run by quarter: {}", quarters(&marks));
            // `GEN_PROFILE=n`: the n slowest kernels of a step, each timed alone
            // (of the program compiled last)
            let top: usize = env_or("GEN_PROFILE", 0);
            if top > 0 && tier + 1 == tiers.len() && pre.is_none() {
                let shapes = crate::KSHAPES.with(|k| k.borrow().clone());
                let mut times: Vec<(f64, usize)> =
                    s.prog.order().iter().map(|&i| (s.prog.time_kernel(&rt, i, 4), i)).collect();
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
