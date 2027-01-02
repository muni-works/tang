//! The step programs: `t` tokens of each of `b` streams per run, from the
//! state the streams carry.
//!
//! A run takes each lane's tokens and the carried state of every block and
//! returns the next-token logits and the new state, so a token costs the
//! same at any length of text. The state of a block is its frame `F_t`
//! (`[f, n, n]`) and what attention reads of the last `w` positions
//! ([`SpinConfig::window`]): router keys `[w, r, n]`, values `[w, f, n]` and
//! one score offset per key (salience minus the recency lost since, `−1e30`
//! on an empty slot).
//!
//! A lane without work keeps its state. A lane's state can be copied out and
//! into any lane of any step program of the model ([`Lanes::save`],
//! [`Lanes::restore`]), so a prompt goes in through a program of many tokens
//! per run and continues in one of many lanes. All step programs of a model
//! can read one copy of the weights on the device ([`Weights::Of`]).
use std::time::Instant;

use tang::Scalar;
use tang_compile::tensor::{Monoid, TensorGraph, TensorId};
use tang_expr::ExprId;
use tang_gpu::program::{BufferPlan, Program, Runtime, Shared};

use crate::config::SpinConfig;
use crate::graph::Ix::{Back, Shift, C, D};
use crate::graph::{
    add_bias, causal, compile_with_barriers, ein, frames_of, givens, input_index, linear_nt, lit, normalize_fibers,
    rmsnorm, rotor_coefs, select, Ix, SpinOpts,
};
use crate::weights::SpinWeights;

/// The step graph: inputs, outputs and the carried state.
struct StepGraph {
    graph: TensorGraph,
    /// `[b, t]`: each lane's next `t` tokens.
    tokens: TensorId,
    /// `[b]`: 1 = the lane takes its tokens, 0 = it keeps its state.
    ctl: TensorId,
    /// The weights, in checkpoint order.
    params: Vec<TensorId>,
    /// Per block `[N⁻¹, β, c, mixer]`.
    derived: Vec<[TensorId; 4]>,
    /// `[b, vocab]`: after each lane's last token.
    logits: TensorId,
    /// `[b, 1]`: the id with the largest logit (the highest one of a tie).
    best: TensorId,
    /// `[b, 3]`: per lane `1 / temperature` (0: the pick is `best`), top-k
    /// and a uniform number in `[0, 1)`.
    draw: TensorId,
    /// `[b, 1]`: the id drawn on the device ([`device_pick`]).
    pick: TensorId,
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

/// `t` positions of one block of the training graph (`x [b, t, d]`) for `b` lanes, from the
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

    // from here on the training graph's block: Cayley step by Woodbury, mixer, gated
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
fn step_graph(cfg: &SpinConfig, b: usize, t: usize, ortho: bool) -> StepGraph {
    let opts = cfg.opts();
    let (d, f, vocab) = (cfg.dim, cfg.fibers, cfg.vocab);
    let n = d / f;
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
        let w: Vec<TensorId> = cfg.block_shapes().iter().map(|s| g.input(s)).collect();
        let der = [g.input(&[f, n, n]), g.input(&[f]), g.input(&[f]), g.input(&[d, d])];
        h = step_block(&mut g, h, ctl, f, cfg.window, &opts, &w, der, ortho, &mut state, &mut bars);
        params.extend(w);
        derived.push(der);
    }
    // only the last position is read out
    if t > 1 {
        h = ein(&mut g, &[b, 1, d], &[], &[(h, &[D(0), C(t as i64 - 1), D(2)])], |a| a[0]);
        bars.push(h);
    }
    if cfg.final_norm {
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
    let draw = g.input(&[b, 3]);
    let pick = device_pick(&mut g, logits, top, best, draw, &mut bars);
    StepGraph { graph: g, tokens, ctl, params, derived, logits, best, draw, pick, state, bars }
}

/// How a lane's next token is drawn on the device.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Draw {
    /// Temperature; 0 or less: the most likely token.
    pub temp: f32,
    /// Only the `topk` most likely tokens (and any tied with the last of
    /// them) can be drawn; 0: all.
    pub topk: usize,
    /// Uniform in `[0, 1)`, from the host: the same number gives the same token.
    pub u: f32,
}

/// The cumulative weights the device's draw inverts, on the host in f64:
/// per id, the sum of `exp((logit − top) / temp)` over the kept ids up to
/// it (kept: among the `topk` largest or tied with the last of them).
pub fn host_cdf(logits: &[f32], d: &Draw) -> Vec<f64> {
    let k = if d.topk == 0 { logits.len() } else { d.topk.min(logits.len()) };
    let mut sorted = logits.to_vec();
    let (_, kth, _) = sorted.select_nth_unstable_by(k - 1, |a, b| b.total_cmp(a));
    let (kth, top) = (*kth, logits.iter().fold(f32::MIN, |a, &b| a.max(b)) as f64);
    let inv = 1.0 / d.temp as f64;
    logits
        .iter()
        .scan(0.0f64, |sum, &v| {
            if v >= kth {
                *sum += ((v as f64 - top) * inv).exp();
            }
            Some(*sum)
        })
        .collect()
}

/// The id the device draws for `d` from these logits, computed on the host
/// (the same up to rounding: the device sums in f32).
pub fn host_pick(logits: &[f32], d: &Draw) -> usize {
    if d.temp <= 0.0 {
        let top = logits.iter().fold(f32::MIN, |a, &b| a.max(b));
        return logits.iter().rposition(|&v| v == top).unwrap();
    }
    let cdf = host_cdf(logits, d);
    let target = d.u as f64 * cdf[cdf.len() - 1];
    cdf.partition_point(|&c| c <= target).min(cdf.len() - 1)
}

/// Candidate thresholds per round of the top-k search, and its rounds: the
/// bracket around the k-th largest logit shrinks by `CANDS` per round, to
/// below the spacing of f32 logits after `ROUNDS`.
const CANDS: usize = 32;
const ROUNDS: usize = 6;

/// The divisor `d` of `vocab` with the smallest `d + vocab / d`.
fn block_size(vocab: usize) -> usize {
    (1..=vocab).filter(|d| vocab % d == 0).min_by_key(|d| d + vocab / d).unwrap()
}

/// The token each lane draws from `softmax(logits / temperature)` over its
/// top-k (`[b, 1]`, ids as floats), by inverting the cumulative
/// distribution at `u`:
/// - the top-k threshold by bracketing: each round counts the logits above
///   `CANDS − 1` values between `lo` and `hi` and keeps the pair around the
///   k-th largest (`lo` has at least k logits above it, `hi` fewer);
/// - the kept probabilities summed per block of ids, the block whose
///   cumulative sum first exceeds `u · total`, then the id inside it the
///   same way. Rounding can leave the target just past the block's end;
///   the pick is then `best`.
fn device_pick(
    g: &mut TensorGraph,
    logits: TensorId,
    top: TensorId,
    best: TensorId,
    draw: TensorId,
    bars: &mut Vec<TensorId>,
) -> TensorId {
    let s: Vec<usize> = g.shape(logits).iter().map(|d| d.n()).collect();
    let (b, vocab) = (s[0], s[1]);
    let lane: &[Ix] = &[D(0)];
    let first: &[Ix] = &[D(0), C(0)];
    let (inv, topk, uni): (&[Ix], &[Ix], &[Ix]) = (&[D(0), C(0)], &[D(0), C(1)], &[D(0), C(2)]);
    let cand = |lo: ExprId, hi: ExprId, n: ExprId| lo + (hi - lo) * (n * lit(1.0 / CANDS as f64));
    let onehot = |x: ExprId, at: ExprId| {
        let d = x - at;
        select(lit(0.25) - d * d, ExprId::ONE, ExprId::ZERO)
    };

    let neg = g.map(&[logits], |a| ExprId::ZERO - a[0]).unwrap();
    let neg_bottom = g.reduce(neg, 1, Monoid::max()).unwrap();
    let mut lo = ein(g, &[b], &[], &[(neg_bottom, first)], |a| ExprId::ZERO - a[0] - lit(1.0));
    let mut hi = ein(g, &[b], &[], &[(top, first)], |a| a[0]);
    bars.extend([lo, hi]);
    let m = g.iota(&[CANDS - 1], 0);
    for _ in 0..ROUNDS {
        let above = ein(
            g,
            &[b, CANDS - 1],
            &[vocab],
            &[(logits, &[D(0), D(2)]), (lo, lane), (hi, lane), (m, &[D(1)])],
            |a| select(a[0] - cand(a[1], a[2], a[3] + lit(1.0)), ExprId::ONE, ExprId::ZERO),
        );
        // candidates with k or more logits above them (they come first)
        let n = ein(g, &[b], &[CANDS - 1], &[(above, &[D(0), D(1)]), (draw, topk)], |a| {
            select(a[0] - a[1] + lit(0.5), ExprId::ONE, ExprId::ZERO)
        });
        let args: &[(TensorId, &[Ix])] = &[(lo, lane), (hi, lane), (n, lane)];
        let lo2 = ein(g, &[b], &[], args, |a| cand(a[0], a[1], a[2]));
        let hi2 = ein(g, &[b], &[], args, |a| {
            select(a[2] - lit(CANDS as f64 - 1.5), a[1], cand(a[0], a[1], a[2] + lit(1.0)))
        });
        bars.extend([above, n, lo2, hi2]);
        (lo, hi) = (lo2, hi2);
    }
    let p = ein(
        g,
        &[b, vocab],
        &[],
        &[(logits, &[D(0), D(1)]), (lo, lane), (top, first), (draw, inv)],
        |a| select(a[0] - a[1], ((a[0] - a[2]) * a[3]).exp(), ExprId::ZERO),
    );
    let bs = block_size(vocab);
    let nb = vocab / bs;
    let p3 = g.reshape(p, &[b, nb, bs]).unwrap();
    let sums = ein(g, &[b, nb], &[bs], &[(p3, &[D(0), D(1), D(2)])], |a| a[0]);
    let mask_nb = causal(g, nb);
    let cum = ein(g, &[b, nb], &[nb], &[(sums, &[D(0), D(2)]), (mask_nb, &[D(1), D(2)])], |a| a[0] * a[1].exp());
    let target = ein(g, &[b], &[], &[(cum, &[D(0), C(nb as i64 - 1)]), (draw, uni)], |a| a[0] * a[1]);
    bars.extend([p, sums, cum, target]);
    // the first block whose cumulative sum is above the target
    let jb = ein(g, &[b], &[nb], &[(cum, &[D(0), D(1)]), (target, lane)], |a| {
        select(a[0] - a[1], ExprId::ZERO, ExprId::ONE)
    });
    let jb = ein(g, &[b], &[], &[(jb, lane)], |a| select(a[0] - lit(nb as f64 - 0.5), lit(nb as f64 - 1.0), a[0]));
    let jid = g.iota(&[nb], 0);
    let before = ein(g, &[b], &[nb], &[(cum, &[D(0), D(1)]), (jb, lane), (jid, &[D(1)])], |a| {
        onehot(a[2] + lit(1.0), a[1]) * a[0]
    });
    let row = ein(g, &[b, bs], &[nb], &[(p3, &[D(0), D(2), D(1)]), (jb, lane), (jid, &[D(2)])], |a| {
        onehot(a[2], a[1]) * a[0]
    });
    let mask_bs = causal(g, bs);
    let within = ein(g, &[b, bs], &[bs], &[(row, &[D(0), D(2)]), (mask_bs, &[D(1), D(2)])], |a| a[0] * a[1].exp());
    bars.extend([jb, before, row, within]);
    let ib = ein(g, &[b], &[bs], &[(within, &[D(0), D(1)]), (target, lane), (before, lane)], |a| {
        select(a[0] - (a[1] - a[2]), ExprId::ZERO, ExprId::ONE)
    });
    let ib = ein(g, &[b], &[], &[(ib, lane)], |a| select(a[0] - lit(bs as f64 - 0.5), lit(bs as f64 - 1.0), a[0]));
    let iid = g.iota(&[bs], 0);
    let chosen = ein(g, &[b], &[bs], &[(row, &[D(0), D(1)]), (ib, lane), (iid, &[D(1)])], |a| onehot(a[2], a[1]) * a[0]);
    bars.extend([ib, chosen]);
    ein(
        g,
        &[b, 1],
        &[],
        &[(jb, lane), (ib, lane), (chosen, lane), (best, first), (draw, inv)],
        |a| select(a[4], select(a[2], a[0] * lit(bs as f64) + a[1], a[3]), a[3]),
    )
}

/// What one stream carries between runs, per state tensor: any step
/// program of the same model takes it, whatever its lanes and chunk.
#[derive(Clone)]
pub struct LaneState(Vec<Vec<f32>>);

impl LaneState {
    /// Number of f32 values.
    pub fn len(&self) -> usize {
        self.0.iter().map(|s| s.len()).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Where a step program's weights come from.
#[derive(Clone, Copy)]
pub enum Weights<'a> {
    /// Uploaded from the host.
    Host(&'a SpinWeights),
    /// The device buffers of another step program of the same model.
    Of(&'a Lanes),
}

/// How a step program is built and run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepOpts {
    /// One Newton step `F ← F·(3I − FᵀF)/2` on the carried frames per run,
    /// which keeps rounding from adding up over a long text.
    pub ortho: bool,
    /// Runs replay a captured CUDA graph instead of launching every kernel
    /// (`None`: yes).
    pub graph: Option<bool>,
}

impl Default for StepOpts {
    fn default() -> Self {
        Self { ortho: true, graph: None }
    }
}

/// What compiling a step program gave.
#[derive(Clone, Debug)]
pub struct Built {
    pub kernels: usize,
    /// Kernels that are cuBLAS calls.
    pub cublas: usize,
    /// f32 words of the buffers the program allocated itself.
    pub own_words: usize,
    /// Inputs bound to another program's buffers.
    pub shared: usize,
    pub seconds: f64,
    /// Per kernel: shape of its output and of what it reads.
    pub shapes: Vec<(Vec<usize>, Vec<Vec<usize>>)>,
}

/// Compile a step graph with its memory plan; `shared` inputs are bound to
/// another program's buffers (their `inputs` entries are empty).
fn compile_step(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    bars: &[TensorId],
    inputs: &[&[f32]],
    shared: &[Shared<'_>],
) -> (Program, Vec<TensorId>, Built) {
    let t0 = Instant::now();
    let (cg, couts) = compile_with_barriers(g, outs, bars);
    let program = cg.to_cuda_with(&couts, false);
    let dims = |t: TensorId| cg.shape(t).iter().map(|d| d.n()).collect::<Vec<usize>>();
    let shapes = program.kernels.iter().map(|kn| (dims(kn.node), kn.reads.iter().map(|&r| dims(r)).collect())).collect();
    let cublas = program.kernels.iter().filter(|k| k.source.starts_with("// cublas-gemm")).count();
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
    let own_words: usize = plan.slot_words.iter().enumerate().filter(|(s, _)| !taken.contains(s)).map(|(_, w)| w).sum();
    let bplan = BufferPlan::from_memory_plan(&plan);
    let prog = Program::with_shared(rt, program, inputs, &bplan, shared);
    let built = Built { kernels, cublas, own_words, shared: shared.len(), seconds: t0.elapsed().as_secs_f64(), shapes };
    (prog, couts, built)
}

/// A compiled step program: `b` lanes (streams), `t` tokens per run. It
/// lives on the thread of its runtime.
pub struct Lanes {
    prog: Program,
    /// Lanes.
    pub b: usize,
    /// Tokens per run.
    pub t: usize,
    pub vocab: usize,
    pub built: Built,
    tokens: TensorId,
    ctl: TensorId,
    logits: TensorId,
    best: TensorId,
    draw: TensorId,
    pick: TensorId,
    /// Lanes of the last run had a `Draw` (the input is not all zero).
    drawn: bool,
    /// The weights and the constants derived from them, in graph order
    /// (`None`: one the step program does not read, so it has no buffer).
    weights: Vec<Option<TensorId>>,
    /// `(state in, state out)` buffers, exchanged after every run.
    swaps: Vec<(TensorId, TensorId)>,
    /// Per state tensor: values per lane.
    lane: Vec<usize>,
    start: LaneState,
    capture: bool,
    /// `Some`: every run is timed in its parts (and waited for).
    pub phases: Option<Phases>,
}

/// Seconds of the runs of a step program, by part.
#[derive(Clone, Copy, Debug, Default)]
pub struct Phases {
    /// Host: tokens and lane flags to the device, a graph capture when due.
    pub write: f64,
    /// Host: launching the kernels, or the graph.
    pub launch: f64,
    /// From the last launch until the device is done.
    pub wait: f64,
    pub runs: usize,
}

impl Lanes {
    /// A step program of `b` lanes taking `t` tokens per run. Every lane
    /// starts empty (before the first token of a text).
    pub fn new(rt: &Runtime, cfg: &SpinConfig, weights: Weights<'_>, b: usize, t: usize, opts: StepOpts) -> Self {
        cfg.check().unwrap_or_else(|e| panic!("spin configuration: {e}"));
        assert!(b >= 1 && t >= 1, "lanes and tokens per run must be positive");
        let sg = step_graph(cfg, b, t, opts.ortho);
        // weights, then each block's derived constants
        let mut wids = sg.params.clone();
        wids.extend(sg.derived.iter().flatten());
        // zeros for every input (tokens, ctl), then the lanes' state: every
        // lane starts empty, the rows in front of the carried part are never read
        let mut owned: Vec<Vec<f32>> = Vec::new();
        for node in sg.graph.nodes() {
            if let tang_compile::tensor::Op::Input(k) = node.op {
                if owned.len() <= k {
                    owned.resize(k + 1, Vec::new());
                }
                owned[k] = vec![0.0; tang_compile::tensor::numel(&node.shape)];
            }
        }
        for s in &sg.state {
            let mut lane = vec![*s.start.last().unwrap_or(&0.0) as f32; s.lane - s.start.len()];
            lane.extend(s.start.iter().map(|&v| v as f32));
            owned[input_index(&sg.graph, s.input)] = lane.repeat(b);
        }
        for w in &wids {
            owned[input_index(&sg.graph, *w)] = Vec::new();
        }
        let mut refs: Vec<&[f32]> = owned.iter().map(|v| v.as_slice()).collect();
        let shared: Vec<Shared<'_>> = match weights {
            Weights::Host(host) => {
                assert_eq!(sg.params.len(), host.tensors.len(), "parameter count");
                for (w, values) in wids.iter().zip(host.tensors.iter().chain(&host.derived)) {
                    let k = input_index(&sg.graph, *w);
                    assert_eq!(tang_compile::tensor::numel(sg.graph.shape(*w)), values.len(), "weight {k} length");
                    refs[k] = values;
                }
                Vec::new()
            }
            Weights::Of(donor) => {
                assert_eq!(donor.weights.len(), wids.len(), "weights of another model");
                wids.iter()
                    .zip(&donor.weights)
                    .filter_map(|(mine, theirs)| {
                        Some(Shared { input: input_index(&sg.graph, *mine), from: &donor.prog, tensor: (*theirs)? })
                    })
                    .collect()
            }
        };
        let mut outs = vec![sg.logits, sg.best, sg.pick];
        outs.extend(sg.state.iter().map(|s| s.output));
        let (prog, couts, built) = compile_step(rt, &sg.graph, &outs, &sg.bars, &refs, &shared);
        let input = |t: TensorId| prog.input(input_index(&sg.graph, t));
        let swaps = sg.state.iter().zip(&couts[3..]).map(|(s, o)| (input(s.input), *o)).collect();
        let start = LaneState(sg.state.iter().map(|s| s.start.iter().map(|&v| v as f32).collect()).collect());
        let (tokens, ctl, draw) = (input(sg.tokens), input(sg.ctl), input(sg.draw));
        let weights = wids
            .iter()
            .map(|w| {
                let k = input_index(&sg.graph, *w);
                prog.has_input(k).then(|| prog.input(k))
            })
            .collect();
        let capture = opts.graph.unwrap_or(true);
        Self {
            prog,
            b,
            t,
            vocab: cfg.vocab,
            built,
            tokens,
            ctl,
            logits: couts[0],
            best: couts[1],
            draw,
            pick: couts[2],
            drawn: false,
            weights,
            swaps,
            lane: sg.state.iter().map(|s| s.lane).collect(),
            start,
            capture,
            phases: None,
        }
    }

    /// The compiled program (kernel timings).
    pub fn program(&self) -> &Program {
        &self.prog
    }

    /// Runs replay a captured CUDA graph.
    pub fn replays(&self) -> bool {
        self.capture
    }

    /// Where lane `lane`'s carried part of state tensor `i` sits in its buffer.
    fn carried(&self, lane: usize, i: usize, len: usize) -> std::ops::Range<usize> {
        let end = (lane + 1) * self.lane[i];
        end - len..end
    }

    /// Copy a lane's state out (one wait for the device).
    pub fn save(&self, rt: &Runtime, lane: usize) -> LaneState {
        assert!(lane < self.b, "lane {lane} of {}", self.b);
        let parts: Vec<(TensorId, std::ops::Range<usize>)> = self
            .swaps
            .iter()
            .zip(&self.start.0)
            .enumerate()
            .map(|(i, ((inp, _), s))| (*inp, self.carried(lane, i, s.len())))
            .collect();
        LaneState(self.prog.read_words_all(rt, &parts))
    }

    /// Copy a state into a lane: the stream goes on from it (one wait for
    /// the device).
    pub fn restore(&self, rt: &Runtime, lane: usize, state: &LaneState) {
        assert!(lane < self.b, "lane {lane} of {}", self.b);
        assert_eq!(state.0.len(), self.start.0.len(), "state of another model");
        let parts: Vec<(TensorId, usize, &[f32])> = self
            .swaps
            .iter()
            .zip(&state.0)
            .enumerate()
            .map(|(i, ((inp, _), s))| {
                assert_eq!(s.len(), self.start.0[i].len(), "state of another model or window");
                (*inp, self.carried(lane, i, s.len()).start, s.as_slice())
            })
            .collect();
        self.prog.write_words_all(rt, &parts);
    }

    /// Lane `from_lane` of `from` (any step program of the model on this
    /// runtime) into lane `lane`, on the device: queued behind the runs,
    /// nothing comes to the host and nothing is waited for.
    pub fn take(&self, rt: &Runtime, lane: usize, from: &Lanes, from_lane: usize) {
        assert!(lane < self.b && from_lane < from.b, "lane out of range");
        assert_eq!(self.start.0.len(), from.start.0.len(), "state of another model");
        for (i, ((inp, _), s)) in self.swaps.iter().zip(&self.start.0).enumerate() {
            assert_eq!(s.len(), from.start.0[i].len(), "state of another model or window");
            let (dst, src) = (self.carried(lane, i, s.len()), from.carried(from_lane, i, s.len()));
            self.prog.copy_words(rt, *inp, dst.start, &from.prog, from.swaps[i].0, src.start, s.len());
        }
    }

    /// A lane back to the state before the first token.
    pub fn reset(&self, rt: &Runtime, lane: usize) {
        self.restore(rt, lane, &self.start);
    }

    /// One run: each lane with work takes its `t` tokens, the others keep
    /// their state. Logits `[b][vocab]` after each lane's last token (rows
    /// of lanes without work mean nothing).
    pub fn run(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) -> Vec<f32> {
        self.advance(rt, work);
        self.logits(rt)
    }

    /// [`run`](Self::run) for greedy streams: the device's pick per lane,
    /// the id with the largest logit. No logits are read back.
    pub fn run_greedy(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) -> Vec<usize> {
        self.advance(rt, work);
        self.best(rt)
    }

    /// The logits `[b][vocab]` of the last run.
    pub fn logits(&self, rt: &Runtime) -> Vec<f32> {
        self.prog.read(rt, self.logits)
    }

    /// The device's pick per lane of the last run.
    pub fn best(&self, rt: &Runtime) -> Vec<usize> {
        self.prog.read(rt, self.best).iter().map(|&v| v as usize).collect()
    }

    /// The token each lane drew in the last run ([`advance_drawn`](Self::advance_drawn)),
    /// the most likely one for a lane without a `Draw`.
    pub fn picks(&self, rt: &Runtime) -> Vec<usize> {
        self.prog.read(rt, self.pick).iter().map(|&v| v as usize).collect()
    }

    /// [`advance`](Self::advance) with the next token of each lane drawn on
    /// the device as `draws` say; [`picks`](Self::picks) reads the ids, so
    /// no logits come back.
    pub fn advance_drawn(&mut self, rt: &Runtime, work: &[Option<&[usize]>], draws: &[Option<Draw>]) {
        assert_eq!(draws.len(), self.b, "one entry per lane");
        let mut rows = vec![0.0f32; 3 * self.b];
        for (row, d) in rows.chunks_mut(3).zip(draws) {
            let Some(d) = d else { continue };
            let k = if d.topk == 0 { self.vocab } else { d.topk.min(self.vocab) };
            row.copy_from_slice(&[if d.temp > 0.0 { 1.0 / d.temp } else { 0.0 }, k as f32, d.u]);
        }
        self.prog.write_queued(rt, self.draw, &rows);
        self.drawn = true;
        self.launch(rt, work);
    }

    /// One run with nothing read back ([`logits`](Self::logits) and
    /// [`best`](Self::best) read it afterwards).
    pub fn advance(&mut self, rt: &Runtime, work: &[Option<&[usize]>]) {
        if self.drawn {
            self.prog.write_queued(rt, self.draw, &vec![0.0f32; 3 * self.b]);
            self.drawn = false;
        }
        self.launch(rt, work);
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
                assert!(*id < self.vocab, "token {id} of a vocabulary of {}", self.vocab);
                *slot = *id as f32;
            }
        }
        let t0 = Instant::now();
        // queued with the kernels: nothing to wait for before the read-back
        self.prog.write_queued(rt, self.tokens, &toks);
        self.prog.write_queued(rt, self.ctl, &ctl);
        if self.capture && !self.prog.has_graph() {
            self.prog.capture(rt);
        }
        let t1 = Instant::now();
        self.prog.run(rt);
        let t2 = Instant::now();
        if let Some(p) = self.phases.as_mut() {
            // the launches return before the device is done: wait, so the two show apart
            rt.sync();
            p.wait += t2.elapsed().as_secs_f64();
            p.write += (t1 - t0).as_secs_f64();
            p.launch += (t2 - t1).as_secs_f64();
            p.runs += 1;
        }
        for &(a, b) in &self.swaps {
            self.prog.swap(a, b);
        }
    }

    /// [`run`](Self::run) for one lane of a `t = 1` program: its logits.
    pub fn step(&mut self, rt: &Runtime, lane: usize, id: usize) -> Vec<f32> {
        let mut work: Vec<Option<&[usize]>> = vec![None; self.b];
        let ids = [id];
        work[lane] = Some(&ids);
        let all = self.run(rt, &work);
        all[lane * self.vocab..(lane + 1) * self.vocab].to_vec()
    }
}

/// The state and next logits after `ids` from an empty stream: whole chunks
/// through the prefill program (one of several tokens per run), the rest one
/// token at a time in lane 0 of `decode` (left holding the state).
pub fn prefill(rt: &Runtime, chunked: Option<&mut Lanes>, decode: &mut Lanes, ids: &[usize]) -> (LaneState, Vec<f32>) {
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
            decode.take(rt, 0, pre, 0);
        }
    }
    for &id in &ids[done..] {
        logits = decode.step(rt, 0, id);
    }
    logits.truncate(decode.vocab);
    (decode.save(rt, 0), logits)
}
