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
//! - `check`: the first `LM_CTX` validation bytes through both; worst
//!   difference of the next-byte probabilities over all positions (fails
//!   above `GEN_TOL`, default 5e-5).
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
    /// `[1]`: the byte.
    token: TensorId,
    /// The weights, in `Cfg::init` order.
    params: Vec<TensorId>,
    /// Per block `[N⁻¹, β, c, mixer]`.
    derived: Vec<[TensorId; 4]>,
    /// `[vocab]`.
    logits: TensorId,
    /// `(state in, state out, value before the first byte)`.
    state: Vec<(TensorId, TensorId, Vec<f64>)>,
    /// Intermediates kept as buffers.
    bars: Vec<TensorId>,
}

/// One position of one `spin_block` (`x [1, 1, d]`) from the carried state.
/// `w` holds the block's weights in graph order, `der` its derived constants.
#[allow(clippy::too_many_arguments)]
fn step_block(
    g: &mut TensorGraph,
    x: TensorId,
    f: usize,
    window: usize,
    opts: &SpinOpts,
    w: &[TensorId],
    der: [TensorId; 4],
    ortho: bool,
    state: &mut Vec<(TensorId, TensorId, Vec<f64>)>,
    bars: &mut Vec<TensorId>,
) -> TensorId {
    let d = g.shape(x)[2].n();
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

    let id1: &[Ix] = &[D(0)];
    let id2: &[Ix] = &[D(0), D(1)];
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p4 = [1, 1, f, n];
    let p3 = [1, 1, f];
    // a per-position fiber vector `[1, 1, f, n]` read over (f, n)
    let fv: &[Ix] = &[C(0), C(0), D(0), D(1)];

    let x4 = g.reshape(x, &p4).unwrap();
    let psi = normalize_fibers(g, x4);
    let psi3 = g.reshape(psi, &[1, 1, d]).unwrap();
    let u = linear_nt(g, psi3, conn_u);
    let v = linear_nt(g, psi3, conn_v);
    let (u, v) = (g.reshape(u, &p4).unwrap(), g.reshape(v, &p4).unwrap());
    bars.extend([psi, u, v]);

    // the frame: F_t = U_t·F_{t−1}, U = I + P·Qᵀ (`frames_of`, low rank)
    let uu = ein(g, &[f], &[n], &[(u, fv), (u, fv)], |a| a[0] * a[1]);
    let vv = ein(g, &[f], &[n], &[(v, fv), (v, fv)], |a| a[0] * a[1]);
    let uv = ein(g, &[f], &[n], &[(u, fv), (v, fv)], |a| a[0] * a[1]);
    let coef = |g: &mut TensorGraph, which: usize| {
        ein(g, &[f], &[], &[(uu, id1), (vv, id1), (uv, id1)], move |a| {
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
    let frame_in = g.input(&[f, n, n]);
    let row: &[Ix] = &[C(0), C(0), D(0), D(2)];
    let uf = ein(g, &[f, n], &[n], &[(u, row), (frame_in, &[D(0), D(2), D(1)])], |a| a[0] * a[1]);
    let vf = ein(g, &[f, n], &[n], &[(v, row), (frame_in, &[D(0), D(2), D(1)])], |a| a[0] * a[1]);
    bars.extend([m00, m10, m01, m11, uf, vf]);
    let col: &[Ix] = &[D(0), D(2)];
    let mut frame = ein(
        g,
        &[f, n, n],
        &[],
        &[
            (frame_in, id3),
            (u, fv),
            (v, fv),
            (uf, col),
            (vf, col),
            (m00, id1),
            (m10, id1),
            (m01, id1),
            (m11, id1),
        ],
        |a| a[0] + (a[5] * a[1] + a[6] * a[2]) * a[3] + (a[7] * a[1] + a[8] * a[2]) * a[4],
    );
    if ortho {
        bars.push(frame);
        let gram = ein(
            g,
            &[f, n, n],
            &[n],
            &[(frame, &[D(0), D(3), D(1)]), (frame, &[D(0), D(3), D(2)])],
            |a| a[0] * a[1],
        );
        let fg = ein(
            g,
            &[f, n, n],
            &[n],
            &[(frame, &[D(0), D(1), D(3)]), (gram, &[D(0), D(3), D(2)])],
            |a| a[0] * a[1],
        );
        bars.extend([gram, fg]);
        frame = g.map(&[frame, fg], |a| lit(1.5) * a[0] - lit(0.5) * a[1]).unwrap();
    }
    let eye_f: Vec<f64> = (0..f * n * n).map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 }).collect();
    state.push((frame_in, frame, eye_f));

    // canonical gauge: ψ̄ = Fᵀ·ψ
    let bar = ein(
        g,
        &[f, n],
        &[n],
        &[(frame, &[D(0), D(2), D(1)]), (psi, &[C(0), C(0), D(0), D(2)])],
        |a| a[0] * a[1],
    );
    bars.push(bar);
    let p5 = [r, gs, n];
    let bar5 = g.reshape(bar, &p5).unwrap();
    let psi5 = g.reshape(psi, &p5).unwrap();
    let sal3 = g.reshape(salience, &p5).unwrap();
    let beta2 = g.reshape(beta, &[r, gs]).unwrap();
    let anchor3 = g.reshape(anchor, &p5).unwrap();
    let router: &[Ix] = &[D(0), C(0), D(1)];
    let sal = ein(g, &[r], &[n], &[(sal3, router), (psi5, router)], |a| a[0] * a[1]);
    // recency step of this position, softplus(w·ψ + b) of the router fibers
    let dec = decay_w.map(|(dw, db)| {
        let dw3 = g.reshape(dw, &p5).unwrap();
        let db2 = g.reshape(db, &[r, gs]).unwrap();
        let lin = ein(g, &[r], &[n], &[(dw3, router), (psi5, router)], |a| a[0] * a[1]);
        let st = ein(g, &[r], &[], &[(lin, id1), (db2, &[D(0), C(0)])], |a| {
            (lit(1.0) + (a[0] + a[1]).exp()).ln()
        });
        bars.push(st);
        st
    });
    bars.push(sal);

    // the window: slot 0 is this position, slot k the one k bytes back
    let wn = window;
    let slot = g.iota(&[wn], 0);
    let keys_in = g.input(&[wn, r, n]);
    let vals_in = g.input(&[wn, r, gs, n]);
    let offs_in = g.input(&[wn, r]);
    let keys = ein(
        g,
        &[wn, r, n],
        &[],
        &[(keys_in, &[Shift(0, 1), D(1), D(2)]), (bar5, &[D(1), C(0), D(2)]), (slot, id1)],
        |a| select(lit(0.5) - a[2], a[1], a[0]),
    );
    let vals = ein(
        g,
        &[wn, r, gs, n],
        &[],
        &[(vals_in, &[Shift(0, 1), D(1), D(2), D(3)]), (bar5, &[D(1), D(2), D(3)]), (slot, id1)],
        |a| select(lit(0.5) - a[2], a[1], a[0]),
    );
    // every older key loses this position's recency step
    let mut oargs: Vec<(TensorId, &[Ix])> =
        vec![(offs_in, &[Shift(0, 1), D(1)]), (sal, &[D(1)]), (slot, id1)];
    if let Some(st) = dec {
        oargs.push((st, &[D(1)]));
    }
    let dec_on = dec.is_some();
    let offs = ein(g, &[wn, r], &[], &oargs, |a| {
        let old = if dec_on { a[0] - a[3] } else { a[0] };
        select(lit(0.5) - a[2], a[1], old)
    });
    state.push((keys_in, keys, vec![0.0; wn * r * n]));
    state.push((vals_in, vals, vec![0.0; wn * f * n]));
    state.push((offs_in, offs, vec![-1e30; wn * r]));

    // scores over (router, slot): β·⟨ψ̄, key⟩ + offset
    let dot = ein(
        g,
        &[r, wn],
        &[n],
        &[(bar5, &[D(0), C(0), D(2)]), (keys, &[D(1), D(0), D(2)])],
        |a| a[0] * a[1],
    );
    let masked = ein(
        g,
        &[r, wn],
        &[],
        &[(dot, id2), (beta2, &[D(0), C(0)]), (offs, &[D(1), D(0)])],
        |a| a[0] * a[1] + a[2],
    );
    let m = g.reduce(masked, 1, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &[r, wn]).unwrap();
    let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 1, Monoid::sum()).unwrap();
    let o = ein(
        g,
        &p5,
        &[wn],
        &[(p, &[D(0), D(3)]), (vals, &[D(3), D(0), D(1), D(2)])],
        |a| a[0] * a[1],
    );
    let mu5 = ein(
        g,
        &p5,
        &[],
        &[(o, id3), (l, &[D(0), C(0)]), (anchor3, id3)],
        |a| a[0] / a[1] + a[2],
    );
    bars.extend([dot, masked, p, l, o, mu5]);
    let mu_bar = g.reshape(mu5, &[f, n]).unwrap();
    // back to the fiber: μ = F·(μ̄ + anchor)
    let mu = ein(
        g,
        &p4,
        &[n],
        &[(frame, &[D(2), D(3), D(4)]), (mu_bar, &[D(2), D(4)])],
        |a| a[0] * a[1],
    );

    // from here on `spin_block` at b = t = 1: Cayley step by Woodbury, mixer,
    // gated rotation, feed-forward, back onto the spheres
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
    let post = g.reshape(y, &[1, 1, d]).unwrap();
    let mixed = linear_nt(g, post, mix);
    let gate = linear_nt(g, post, catalyst_gate);
    bars.extend([mixed, gate]);
    let mixed = g.reshape(mixed, &[1, 1, half, 2]).unwrap();
    let rotated = givens(g, mixed, &[(gate, id3)], |a| {
        let th = a[0].tanh();
        (th.cos(), th.sin())
    });
    bars.push(rotated);
    let rotated = match ff_w {
        Some((w1, b1, w2)) => {
            let r3 = g.reshape(rotated, &[1, 1, d]).unwrap();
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
    g.reshape(out, &[1, 1, d]).unwrap()
}

/// The whole stack for one byte.
fn step_graph(cfg: &Cfg, window: usize, ortho: bool) -> StepGraph {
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
    let token = g.input(&[1]);
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut derived = Vec::new();
    let mut state = Vec::new();
    let mut bars = Vec::new();
    let e = g.gather(emb, 0, token, false).unwrap();
    let mut h = g.reshape(e, &[1, 1, d]).unwrap();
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
        h = step_block(&mut g, h, f, window, &opts, &w, der, ortho, &mut state, &mut bars);
        params.extend(w);
        derived.push(der);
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
    let logits = g.reshape(logits, &[vocab]).unwrap();
    StepGraph { graph: g, token, params, derived, logits, state, bars }
}

/// The compiled step program and its state.
struct Stepper {
    prog: Program,
    token: TensorId,
    logits: TensorId,
    /// `(state in, state out)` buffers, exchanged after every byte.
    swaps: Vec<(TensorId, TensorId)>,
    start: Vec<Vec<f32>>,
    capture: bool,
}

impl Stepper {
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], window: usize) -> Self {
        let sg = step_graph(cfg, window, env_or("GEN_ORTHO", 1) == 1);
        assert_eq!(sg.params.len(), params.len(), "parameter count");
        let mut set: Vec<(TensorId, Vec<f64>)> = sg.params.iter().copied().zip(params.iter().cloned()).collect();
        let n = cfg.dim / cfg.fibers;
        let mut at = 1;
        for (l, der) in sg.derived.iter().enumerate() {
            let w = &params[at..at + cfg.layer_weights(l)];
            let (ninv, beta, cfac, mix) = derive_host(&w[2], &w[3], &w[4], &w[8], n, cfg.dim, cfg.ns);
            set.extend(der.iter().copied().zip([ninv, beta, cfac, mix]));
            at += w.len();
        }
        set.extend(sg.state.iter().map(|(i, _, v)| (*i, v.clone())));
        let inputs = inputs_of(&sg.graph, &set);
        drop(set);
        let mut outs = vec![sg.logits];
        outs.extend(sg.state.iter().map(|s| s.1));
        let (prog, couts) = compile(rt, &sg.graph, &outs, &sg.bars, &inputs);
        let input = |t: TensorId| prog.input(input_index(&sg.graph, t));
        let swaps = sg.state.iter().zip(&couts[1..]).map(|(s, o)| (input(s.0), *o)).collect();
        let start = sg.state.iter().map(|s| s.2.iter().map(|&v| v as f32).collect()).collect();
        let token = input(sg.token);
        Self {
            prog,
            token,
            logits: couts[0],
            swaps,
            start,
            capture: env_or("GEN_GRAPH", 1) == 1,
        }
    }

    /// Back to the state before the first byte.
    fn reset(&self, rt: &Runtime) {
        for ((inp, _), v) in self.swaps.iter().zip(&self.start) {
            self.prog.write(rt, *inp, v);
        }
    }

    /// Feed one token: the logits of the one after it.
    fn step(&mut self, rt: &Runtime, id: usize) -> Vec<f32> {
        self.prog.write(rt, self.token, &[id as f32]);
        if self.capture && !self.prog.has_graph() {
            self.prog.capture(rt);
        }
        self.prog.run(rt);
        let logits = self.prog.read(rt, self.logits);
        for &(a, b) in &self.swaps {
            self.prog.swap(a, b);
        }
        logits
    }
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

/// `check`: both programs on the same positions.
fn check(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], tok: Option<&Tok>, ctx: usize, window: usize) {
    let path = std::env::var("LM_CORPUS").unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    let corpus = std::fs::read(&path).unwrap();
    let at = corpus.len() * 9 / 10;
    // more than enough bytes for ctx + 1 tokens
    let text = encode(tok, &corpus[at..(at + 16 * (ctx + 1)).min(corpus.len())]);
    let text = &text[..ctx + 1];
    let vocab = crate::vocab();
    let want = {
        let reference = Windowed::new(rt, cfg, params, ctx);
        reference.all(rt, &text[..ctx])
    };
    let mut stepper = Stepper::new(rt, cfg, params, window);
    stepper.reset(rt);
    let (mut worst_p, mut worst_l, mut worst_at) = (0.0f64, 0.0f64, 0);
    let (mut nll_ref, mut nll_step) = (0.0f64, 0.0f64);
    for t in 0..ctx {
        let got = stepper.step(rt, text[t]);
        let row = &want[t * vocab..(t + 1) * vocab];
        let (pg, pw) = (softmax(&got), softmax(row));
        let dp = pg.iter().zip(&pw).map(|(a, b)| (a - b).abs()).fold(0.0, f64::max);
        let dl = got.iter().zip(row).map(|(a, b)| (a - b).abs() as f64).fold(0.0, f64::max);
        if dp > worst_p {
            (worst_p, worst_at) = (dp, t);
        }
        worst_l = worst_l.max(dl);
        nll_step -= pg[text[t + 1]].ln();
        nll_ref -= pw[text[t + 1]].ln();
    }
    let bits = |v: f64| v / ctx as f64 / std::f64::consts::LN_2;
    let unit = if tok.is_some() { "token" } else { "byte" };
    println!(
        "check: {ctx} positions, vocab {vocab}, step window {window}: worst |Δp| {worst_p:.3e} (position {worst_at}), worst |Δlogit| {worst_l:.3e}; bits per {unit} window {:.4}, step {:.4}",
        bits(nll_ref),
        bits(nll_step)
    );
    let tol: f64 = env_or("GEN_TOL", 5e-5);
    assert!(worst_p <= tol, "step and window programs disagree: {worst_p:.3e} > {tol:.1e}");
    println!("check: ok (tolerance {tol:.1e})");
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
    let mut ids = encode(tok, &prompt);
    assert!(!ids.is_empty(), "gen: empty prompt");
    let count: usize = env_or("GEN_BYTES", 400);
    let temp: f64 = env_or("GEN_TEMP", 0.8);
    let topk: usize = env_or("GEN_TOPK", 0);
    let seed: u64 = env_or("GEN_SEED", 1);
    // sampling ends at the end-of-text token
    let stop = tok.filter(|_| env_or("GEN_STOP", 1) == 1).map(|t| t.eot);
    let mut rng = Rng::new(seed);
    let prompt_len = ids.len();
    let unit = if tok.is_some() { "token" } else { "byte" };
    // seconds since the first sampled position at the end of each quarter
    let mut marks: Vec<f64> = Vec::new();
    let mut step = (mode == "step").then(|| Stepper::new(&rt, cfg, &params, window));
    let reference = (mode == "window").then(|| Windowed::new(&rt, cfg, &params, ctx));
    assert!(step.is_some() || reference.is_some(), "GEN_MODE={mode}: step, window, check or tokcheck");
    drop(params);
    println!("--- prompt ({prompt_len} {unit}s), then up to {count} sampled (temp {temp}, top-k {topk}, seed {seed}) ---");
    let mut out = std::io::stdout().lock();
    let mut text: Vec<u8> = ids.iter().flat_map(|&id| decode(tok, id).iter().copied()).collect();
    out.write_all(&text).unwrap();
    out.flush().unwrap();
    let t0 = Instant::now();
    let mut logits = Vec::new();
    if let Some(s) = step.as_mut() {
        s.reset(&rt);
        for &id in &ids {
            logits = s.step(&rt, id);
        }
    }
    let prompt_seconds = t0.elapsed().as_secs_f64();
    let t0 = Instant::now();
    let mut made = 0;
    while made < count {
        if let Some(r) = reference.as_ref() {
            logits = r.next(&rt, &ids);
        }
        let id = sample(&logits, temp, topk, &mut rng);
        if Some(id) == stop {
            break;
        }
        ids.push(id);
        made += 1;
        // the text as it is produced
        let piece = decode(tok, id);
        out.write_all(piece).unwrap();
        out.flush().unwrap();
        text.extend_from_slice(piece);
        if let Some(s) = step.as_mut() {
            logits = s.step(&rt, id);
        }
        if made % (count / 4).max(1) == 0 {
            marks.push(t0.elapsed().as_secs_f64());
        }
    }
    let seconds = t0.elapsed().as_secs_f64();
    drop(out);
    println!("\n---");
    // `GEN_PROFILE=n`: the n slowest kernels of a step, each timed alone
    let top: usize = env_or("GEN_PROFILE", 0);
    if let Some(s) = step.as_ref().filter(|_| top > 0) {
        let shapes = crate::KSHAPES.with(|k| k.borrow().clone());
        let mut times: Vec<(f64, usize)> = s.prog.order().iter().map(|&i| (s.prog.time_kernel(&rt, i, 4), i)).collect();
        let total: f64 = times.iter().map(|t| t.0).sum();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        println!("profile: {} kernels, {total:.3} ms summed", times.len());
        for (ms, i) in times.iter().take(top) {
            println!("  {ms:.4} ms  k{i} out {:?} reads {:?}", shapes[*i].0, shapes[*i].1);
        }
    }
    let what = if mode == "step" { format!("window {window}") } else { format!("ctx {ctx}") };
    let ended = if made < count { ", ended at end-of-text" } else { "" };
    let sampled_bytes = text.len() - prompt.len().min(text.len());
    println!(
        "gen {mode} ({what}): {made} {unit}s ({sampled_bytes} bytes of text) in {seconds:.2}s: {:.1} {unit}s/s, {:.2} ms/{unit} (prompt: {prompt_seconds:.2}s){ended}",
        made as f64 / seconds,
        1e3 * seconds / made.max(1) as f64
    );
    let per = (count / 4).max(1) as f64;
    let quarters: Vec<String> = marks
        .iter()
        .scan(0.0, |last, &m| {
            let ms = 1e3 * (m - *last) / per;
            *last = m;
            Some(format!("{ms:.2}"))
        })
        .collect();
    println!("ms/{unit} by quarter: {}", quarters.join(" "));
    if let Ok(path) = std::env::var("GEN_OUT") {
        std::fs::write(&path, &text).unwrap();
        println!("wrote {path}");
    }
}
