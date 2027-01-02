//! Part B: a loop that settles in an idempotent semiring.
//!
//! Task (`sssp`): a random directed graph with edge weights 1..3 given only
//! as a shuffled set of tokens (one per node, one per edge; node ids drawn
//! from a pool of 64 names, so the model has to learn name equality); one
//! node is flagged as the source. Output at every node token: the length
//! of the shortest path from the source, or "unreachable" (a value above
//! `CAPU`). Trained on graphs of 6..12 nodes whose shortest paths have at
//! most `SB_HOPS` edges, with a random number of rounds per sample.
//!
//! Models (`SB_MODEL`):
//! - `maxplus` / `log`: token embeddings `e` are fixed during the loop. Learned:
//!   the field tables, `Wq`, `Wk` (gate `z_ij = <Wq e_i, Wk e_j>/sqrt(dk) + zb`),
//!   a per-token cost `softplus(wc·e_j + bc)`, the injection `b_i = BS·(Wb e_i + bb)`
//!   and a linear read-out. Fixed: the step `x <- b (+) A (x) x` with
//!   `A_ij = BETA·log sigmoid(z_ij) - cost_j <= 0`, run as ONE
//!   `TensorGraph::semiring_scan` over a loop axis (`A_r = A`, `U_r = b`), so
//!   row `r` of the scan is the state after `r` rounds.
//! - `loop`: a weight-shared pre-norm transformer block (softmax attention,
//!   SwiGLU), `x_r = block(x_{r-1} + e)`, same random number of rounds.
//! - `plain`: `SB_LAYERS` untied transformer blocks.
//! - `spin`: SpinBlock stack (2 passes), attention over all tokens.
use std::time::Instant;

use super::ir::{add_bias, ein, linear_nt, lit, rmsnorm, select, spin_block, Ix, C, D};
use super::*;
use tang::Scalar;
use tang_bench::ir_model::ParamState;
use tang_compile::tensor::{Monoid, Semiring};
use tang_expr::ExprId;

/// number of node names (`SB_POOL`, default 64): the largest graph that can be written
fn pool() -> usize {
    env_or("SB_POOL", 64)
}
const OUT: &str = "/tmp/opencode/threads3/ring";

fn pick(rng: &mut Rng, n: u64) -> usize {
    ((rng.next_u64() >> 33) % n) as usize
}

fn shuffle<T>(rng: &mut Rng, v: &mut [T]) {
    for i in (1..v.len()).rev() {
        v.swap(i, pick(rng, i as u64 + 1));
    }
}

/// One instance as token fields `[type, node id, src id, dst id, weight, flag]`.
pub struct Inst {
    f: [Vec<f32>; 6],
    tgt: Vec<f32>,
    /// 0 not a node token, 1 reachable, 2 unreachable
    kind: Vec<u8>,
    hops: Vec<usize>,
    maxd: f32,
    pad: Vec<f32>,
}

/// `kind`: 0 random graph, 1 chain over 60% of the nodes plus n/2 random edges, 2 one bare path
fn gen(rng: &mut Rng, n: usize, t: usize, kind: u8, max_hops: usize) -> Inst {
    let chain = kind == 1;
    loop {
        let mut ids: Vec<usize> = (1..=pool()).collect();
        shuffle(rng, &mut ids);
        let mut edges: Vec<(usize, usize, usize)> = Vec::new();
        let add = |edges: &mut Vec<(usize, usize, usize)>, u: usize, v: usize, w: usize| {
            if u != v && !edges.iter().any(|e| e.0 == u && e.1 == v) {
                edges.push((u, v, w));
            }
        };
        let mut order: Vec<usize> = (0..n).collect();
        shuffle(rng, &mut order);
        let src = order[0];
        if kind == 2 {
            for i in 0..n - 1 {
                let w = 1 + pick(rng, 3);
                add(&mut edges, order[i], order[i + 1], w);
            }
        } else if chain {
            let lc = (n * 6) / 10;
            for i in 0..lc {
                let w = 1 + pick(rng, 3);
                add(&mut edges, order[i], order[i + 1], w);
            }
            for _ in 0..n / 2 {
                let (u, v, w) = (pick(rng, n as u64), pick(rng, n as u64), 1 + pick(rng, 3));
                add(&mut edges, u, v, w);
            }
        } else {
            for _ in 0..(3 * n) / 2 {
                let (u, v, w) = (pick(rng, n as u64), pick(rng, n as u64), 1 + pick(rng, 3));
                add(&mut edges, u, v, w);
            }
        }
        if n + edges.len() > t {
            continue;
        }
        // Bellman–Ford with hop counts (fewest hops among the shortest paths)
        let inf = usize::MAX / 4;
        let (mut dist, mut hops) = (vec![inf; n], vec![inf; n]);
        dist[src] = 0;
        hops[src] = 0;
        for _ in 0..n {
            for &(u, v, w) in &edges {
                if dist[u] < inf
                    && (dist[u] + w < dist[v] || (dist[u] + w == dist[v] && hops[u] + 1 < hops[v]))
                {
                    dist[v] = dist[u] + w;
                    hops[v] = hops[u] + 1;
                }
            }
        }
        let reach = dist.iter().filter(|d| **d < inf).count();
        let mh = hops.iter().filter(|h| **h < inf).max().copied().unwrap();
        if mh > max_hops || reach < 3 {
            continue;
        }
        // tokens: Some(node) or edge index
        let mut toks: Vec<(bool, usize)> = (0..n).map(|a| (true, a)).collect();
        toks.extend((0..edges.len()).map(|e| (false, e)));
        shuffle(rng, &mut toks);
        let mut f: [Vec<f32>; 6] = std::array::from_fn(|_| vec![0.0f32; t]);
        let (mut tgt, mut kind, mut hp, mut pad) =
            (vec![0.0f32; t], vec![0u8; t], vec![0usize; t], vec![-1e4f32; t]);
        for (i, &(is_node, k)) in toks.iter().enumerate() {
            pad[i] = 0.0;
            if is_node {
                f[0][i] = 1.0;
                f[1][i] = ids[k] as f32;
                f[5][i] = (k == src) as u8 as f32;
                if dist[k] < inf {
                    kind[i] = 1;
                    tgt[i] = dist[k] as f32;
                    hp[i] = hops[k];
                } else {
                    kind[i] = 2;
                }
            } else {
                let (u, v, w) = edges[k];
                f[0][i] = 2.0;
                f[2][i] = ids[u] as f32;
                f[3][i] = ids[v] as f32;
                f[4][i] = w as f32;
            }
        }
        let maxd = dist.iter().filter(|d| **d < inf).max().copied().unwrap() as f32;
        return Inst { f, tgt, kind, hops: hp, maxd, pad };
    }
}

#[derive(Clone)]
struct MCfg {
    model: String,
    d: usize,
    heads: usize,
    dk: usize,
    layers: usize,
    beta: f64,
    tau: f64,
    tau_end: f64,
    bscale: f64,
    oscale: f64,
    capu: f64,
    unroll: bool,
    /// gate form: false = full bilinear `<Wq e_i, Wk e_j>`; true = role pairs:
    /// `z_ij = zb + Σ_{a,b} W[a,b]·<slot_a(i), slot_b(j)> + misc_iᵀ·Mm·misc_j`
    role: bool,
    /// 0 = free injection; else subtracted from the injection of every token without the source flag
    inj_floor: f64,
    seed: u64,
    spin: Cfg,
}

impl MCfg {
    fn from_env() -> Self {
        let model = std::env::var("SB_MODEL").unwrap_or_else(|_| "maxplus".into());
        let d = env_or("SB_DIM", 96);
        let layers = env_or("SB_LAYERS", 2);
        let seed = env_or("LM_SEED", 1);
        Self {
            spin: Cfg {
                model: if model == "spin" { "spin".into() } else { "rope".into() },
                dim: d,
                layers: if model == "loop" { 1 } else { layers },
                fibers: env_or("LM_FIBERS", 4),
                passes: env_or("LM_PASSES", 2),
                seed,
                ns: 6,
                rand_passes: 0,
            },
            model,
            d,
            heads: env_or("SB_HEADS", 2),
            dk: env_or("SB_DK", 96),
            layers,
            beta: env_or("SB_BETA", 8.0),
            tau: env_or("SB_TAU", 0.5),
            tau_end: env_or("SB_TAU_END", env_or("SB_TAU", 0.5)),
            bscale: env_or("SB_BSCALE", 10.0),
            oscale: env_or("SB_OSCALE", 10.0),
            capu: env_or("SB_CAPU", 30.0),
            unroll: env_or("SB_UNROLL", 0) == 1,
            role: std::env::var("SB_GATE").is_ok_and(|v| v == "role"),
            inj_floor: if std::env::var("SB_INJ").is_ok_and(|v| v == "flag") { env_or("SB_FLOOR", 1e4) } else { 0.0 },
            seed,
        }
    }

    fn ring(&self) -> bool {
        self.model == "maxplus" || self.model == "log"
    }

    fn unreach_head(&self) -> bool {
        !self.ring()
    }

    /// `(total_params, active_params, dead_params)` with honest dead-weight accounting:
    /// - `type[0]` (`ds` weights): pad token type embedding, masked out of attention/semiring and loss.
    /// - `W_role` in `maxplus` `SB_GATE=role`: `[h, 4, 4]` has `7*h` unused entries (only 3x3 ID slots read).
    fn param_counts(&self) -> (usize, usize, usize) {
        let total: usize = self.init().iter().map(|p| p.len()).sum();
        let ds = self.d / 4;
        let dead_type0 = ds;
        let dead_role = if self.ring() && self.role { 7 * self.heads } else { 0 };
        let dead = dead_type0 + dead_role;
        (total, total - dead, dead)
    }

    /// Initial weights in graph order.
    fn init(&self) -> Vec<Vec<f64>> {
        let d = self.d;
        let randn = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
            let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
            p.data.data().iter().map(|v| v * scale).collect()
        };
        let s = 7000 + self.seed * 17;
        let ds = d / 4;
        // one name table shared by the three id roles; row 0 ("no id") starts at zero
        let mut ids = randn(&[pool() + 1, ds], s + 1, 1.5);
        ids[..ds].iter_mut().for_each(|v| *v = 0.0);
        let mut out = vec![
            ids,
            randn(&[3, ds], s, 1.0),
            randn(&[4, ds], s + 4, 1.0),
            randn(&[2, ds], s + 5, 1.0),
        ];
        if self.ring() {
            let (h, dk) = (self.heads, self.dk);
            // gates start open (z ≈ SB_ZB > 0): in max-plus only the arg-max path gets a
            // gradient, so a gate that starts closed never opens
            let qk: f64 = env_or("SB_QK", 0.2);
            if self.role {
                out.push(vec![0.0; h * 16]); // W[h, 4, 4] (7/16 per head unused)
                out.push(randn(&[h, ds, ds], s + 11, qk)); // Mm
            } else {
                out.push(randn(&[h * dk, d], s + 10, qk));
                out.push(randn(&[h * dk, d], s + 11, qk));
            }
            out.push(vec![env_or("SB_ZB", 3.0); h]); // zb
            out.push(vec![0.0; h * d]); // wc
            out.push(vec![-2.0; h]); // bc
            out.push(randn(&[h, d], s + 12, env_or("SB_WB", 0.3))); // wb (SB_WB: start scale)
            // SB_BB = -3: every token starts at the "unreachable" value (BS·bb = -30), so the
            // hinge is silent at the start and only paths that help reachable nodes get opened
            out.push(vec![env_or("SB_BB", -1.0); h]); // bb
            out.push(vec![-1.0 / h as f64; h]); // a_out
            out.push(randn(&[1, d], s + 20, 0.3)); // wo
            out.push(vec![0.0]); // co
        } else {
            let all = self.spin.init();
            out.extend(all[1..all.len() - 2].iter().cloned());
            if self.model == "loop" && self.role {
                // Fair role-gating signal matching maxplus SB_GATE=role (all 9*h active)
                let qk: f64 = env_or("SB_QK", 0.2);
                out.push(vec![0.0; self.heads * 9]); // W_role[h, 3, 3]
                out.push(randn(&[self.heads, ds, ds], s + 11, qk)); // Mm[h, ds, ds]
            }
            if self.model != "spin" {
                out.push(vec![1.0; d]); // final norm gain (for unreachable logit head)
            }
            out.push(randn(&[1, d], s + 20, 0.1)); // wo: uncapped linear distance readout on raw residual
            out.push(vec![0.0]); // co
            out.push(randn(&[1, d], s + 21, 0.3)); // wu: unreachable logit readout on rmsnorm(out)
            out.push(vec![0.0]); // cu
        }
        out
    }
}

pub struct SG {
    g: TensorGraph,
    fields: Vec<TensorId>,
    tgt: TensorId,
    mr: TensorId,
    mu: TensorId,
    pad: TensorId,
    rsel: Option<TensorId>,
    /// `[1]`: the log semiring's temperature (annealed by the host)
    tau: Option<TensorId>,
    params: Vec<TensorId>,
    /// `[b, t]` distance prediction per entry of `rs`
    preds: Vec<TensorId>,
    /// `[b, t]` unreachable logit per entry of `rs` (non-empty for non-ring models)
    upreds: Vec<TensorId>,
    loss: TensorId,
    boundaries: Vec<TensorId>,
}

/// `-softplus(-z) = log sigmoid(z)`, finite for every z with finite derivatives.
fn log_sigmoid(z: ExprId) -> ExprId {
    let neg = select(-z, -z, ExprId::ZERO);
    let abs = (z * z + lit(1e-12)).sqrt();
    -(neg + (lit(1.0) + (-abs).exp()).ln())
}

fn softplus(z: ExprId) -> ExprId {
    -log_sigmoid(-z)
}

/// Numerically stable `log(1 + exp(z))` with exact derivative `0.5` at `z = 0`.
fn softplus_bce(z: ExprId) -> ExprId {
    let m = select(z, z, ExprId::ZERO);
    m + ((-m).exp() + (z - m).exp()).ln()
}

/// Pairwise role-gating attention bias `[b, h, t, t]` from the 9 ID-slot dot products
/// plus `misc_i^T · Mm[h] · misc_j`, scaled by `1/sqrt(ds)`.
fn build_role_bias(
    g: &mut TensorGraph,
    e4: TensorId,
    w_role: TensorId,
    m_misc: TensorId,
    b: usize,
    t: usize,
    h: usize,
    ds: usize,
) -> TensorId {
    let sp = [b, h, t, t];
    let mut dots: Vec<TensorId> = Vec::new();
    for sa in 0..3i64 {
        for sb in 0..3i64 {
            dots.push(ein(
                g,
                &[b, t, t],
                &[ds],
                &[(e4, &[D(0), D(1), C(sa), D(3)]), (e4, &[D(0), D(2), C(sb), D(3)])],
                |a| a[0] * a[1],
            ));
        }
    }
    let wix: Vec<[Ix; 3]> = (0..9).map(|k| [D(1), C(k / 3), C(k % 3)]).collect();
    let mut args: Vec<(TensorId, &[Ix])> = Vec::new();
    for k in 0..9 {
        args.push((dots[k], &[D(0), D(2), D(3)]));
        args.push((w_role, &wix[k]));
    }
    let zr = ein(g, &sp, &[], &args, |a| {
        let mut acc = ExprId::ZERO;
        for k in 0..9 {
            acc = acc + a[2 * k] * a[2 * k + 1];
        }
        acc
    });
    let misc = ein(g, &[b, t, ds], &[], &[(e4, &[D(0), D(1), C(3), D(2)])], |a| a[0]);
    let mm = g.reshape(m_misc, &[h * ds, ds]).unwrap();
    let pm = linear_nt(g, misc, mm);
    let pm = g.reshape(pm, &[b, t, h, ds]).unwrap();
    let zm = ein(
        g,
        &sp,
        &[ds],
        &[(misc, &[D(0), D(2), D(4)]), (pm, &[D(0), D(3), D(1), D(4)])],
        |a| a[0] * a[1],
    );
    let rscale = 1.0 / (ds as f64).sqrt();
    g.map(&[zr, zm], |a| (a[0] + a[1]) * lit(rscale)).unwrap()
}

fn tf_block(
    g: &mut TensorGraph,
    x: TensorId,
    w: &[TensorId],
    heads: usize,
    pad: TensorId,
    role_bias: Option<TensorId>,
) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (rms1, wq, wk, wv, wo, rms2) = (w[0], w[1], w[2], w[3], w[4], w[5]);
    let (w_gate, b_gate, w_up, b_up, w_down, b_down) = (w[6], w[7], w[8], w[9], w[10], w[11]);
    let h1 = rmsnorm(g, x, rms1);
    let q = linear_nt(g, h1, wq);
    let k = linear_nt(g, h1, wk);
    let v = linear_nt(g, h1, wv);
    let dh = d / heads;
    let hs = [b, t, heads, dh];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let q4 = g.reshape(q, &hs).unwrap();
    let k4 = g.reshape(k, &hs).unwrap();
    let v4 = g.reshape(v, &hs).unwrap();
    let sp = [b, heads, t, t];
    let scores = ein(
        g,
        &sp,
        &[dh],
        &[(q4, &[D(0), D(2), D(1), D(4)]), (k4, &[D(0), D(3), D(1), D(4)])],
        |a| a[0] * a[1],
    );
    let scale = 1.0 / (dh as f64).sqrt();
    let masked = match role_bias {
        Some(rb) => ein(
            g,
            &sp,
            &[],
            &[(scores, id4), (rb, id4), (pad, &[D(0), D(3)])],
            |a| a[0] * lit(scale) + a[1] + a[2],
        ),
        None => ein(g, &sp, &[], &[(scores, id4), (pad, &[D(0), D(3)])], |a| {
            a[0] * lit(scale) + a[1]
        }),
    };
    let m = g.reduce(masked, 3, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &sp).unwrap();
    let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 3, Monoid::sum()).unwrap();
    let o = ein(
        g,
        &hs,
        &[t],
        &[(p, &[D(0), D(2), D(1), D(4)]), (v4, &[D(0), D(4), D(2), D(3)])],
        |a| a[0] * a[1],
    );
    let ctx = ein(g, &hs, &[], &[(o, id4), (l, &[D(0), D(2), D(1), C(0)])], |a| a[0] / a[1]);
    let ctx = g.reshape(ctx, &[b, t, d]).unwrap();
    let attn = linear_nt(g, ctx, wo);
    let r1 = g.map(&[x, attn], |a| a[0] + a[1]).unwrap();
    let h2 = rmsnorm(g, r1, rms2);
    let gate = linear_nt(g, h2, w_gate);
    let gate = add_bias(g, gate, b_gate);
    let up = linear_nt(g, h2, w_up);
    let up = add_bias(g, up, b_up);
    let act = g
        .map(&[gate, up], |a| a[0] * (lit(1.0) / (lit(1.0) + (-a[0]).exp())) * a[1])
        .unwrap();
    let down = linear_nt(g, act, w_down);
    let down = add_bias(g, down, b_down);
    g.map(&[r1, down], |a| a[0] + a[1]).unwrap()
}

/// The graph for batch `b`, `t` tokens and predictions after each of `rs`
/// rounds (ignored by `plain` and `spin`: one prediction).
fn build(m: &MCfg, b: usize, t: usize, rs: &[usize], train: bool) -> SG {
    let mut g = TensorGraph::new();
    let d = m.d;
    let fields: Vec<TensorId> = (0..6).map(|_| g.input(&[b, t])).collect();
    let tgt = g.input(&[b, t]);
    let mr = g.input(&[b, t]);
    let mu = g.input(&[b, t]);
    let pad = g.input(&[b, t]);
    let looped = m.ring() || m.model == "loop";
    let n_pred = if looped { rs.len() } else { 1 };
    let rsel = (train && n_pred > 1).then(|| g.input(&[b, n_pred]));
    let tau_in = (m.model == "log").then(|| g.input(&[1]));
    // token state: four slots of d/4 — [node id | edge source | edge target | type + weight + flag];
    // the three id slots read ONE shared name table
    let ds = d / 4;
    let rows = [pool() + 1, 3, 4, 2];
    let tables: Vec<TensorId> = rows.iter().map(|r| g.input(&[*r, ds])).collect();
    let mut params = tables.clone();
    let look = |g: &mut TensorGraph, tb: usize, f: usize| g.gather(tables[tb], 0, fields[f], false).unwrap();
    let (s_n, s_s, s_d) = (look(&mut g, 0, 1), look(&mut g, 0, 2), look(&mut g, 0, 3));
    let (s_t, s_w, s_f) = (look(&mut g, 1, 0), look(&mut g, 2, 4), look(&mut g, 3, 5));
    let slot = g.iota(&[4], 0);
    let sl: &[Ix] = &[D(0), D(1), D(3)];
    let e4 = ein(
        &mut g,
        &[b, t, 4, ds],
        &[],
        &[(slot, &[D(2)]), (s_n, sl), (s_s, sl), (s_d, sl), (s_t, sl), (s_w, sl), (s_f, sl)],
        |a| {
            let pick = |k: f64, x: ExprId| {
                let dd = a[0] - lit(k);
                select(lit(0.25) - dd * dd, x, ExprId::ZERO)
            };
            pick(0.0, a[1]) + pick(1.0, a[2]) + pick(2.0, a[3]) + pick(3.0, a[4] + a[5] + a[6])
        },
    );
    let e = g.reshape(e4, &[b, t, d]).unwrap();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id2: &[Ix] = &[D(0), D(1)];
    let mut boundaries = Vec::new();
    // per prediction: pre-read-out value [b, t] (ring) or raw/norm states [b, t, d]
    let mut raw_states: Vec<TensorId> = Vec::new();
    let mut norm_states: Vec<TensorId> = Vec::new();
    let mut ring_vals: Vec<TensorId> = Vec::new();
    if m.ring() {
        let (h, dk) = (m.heads, m.dk);
        let (wq, wk) = if m.role {
            (g.input(&[h, 4, 4]), g.input(&[h, ds, ds]))
        } else {
            (g.input(&[h * dk, d]), g.input(&[h * dk, d]))
        };
        let zb = g.input(&[h]);
        let wc = g.input(&[h, d]);
        let bc = g.input(&[h]);
        let wb = g.input(&[h, d]);
        let bb = g.input(&[h]);
        let aout = g.input(&[h]);
        params.extend([wq, wk, zb, wc, bc, wb, bb, aout]);
        let sp = [b, h, t, t];
        let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
        let z = if m.role {
            // similarity of every (id slot of i, id slot of j) pair, one [b, i, j] tensor each
            // (a single [b, i, j, 4, 4] comprehension failed CUDA codegen: "b2 is undefined")
            let mut dots: Vec<TensorId> = Vec::new();
            for sa in 0..3i64 {
                for sb in 0..3i64 {
                    dots.push(ein(
                        &mut g,
                        &[b, t, t],
                        &[ds],
                        &[(e4, &[D(0), D(1), C(sa), D(3)]), (e4, &[D(0), D(2), C(sb), D(3)])],
                        |a| a[0] * a[1],
                    ));
                }
            }
            let wix: Vec<[Ix; 3]> = (0..9).map(|k| [D(1), C(k / 3), C(k % 3)]).collect();
            let mut args: Vec<(TensorId, &[Ix])> = Vec::new();
            for k in 0..9 {
                args.push((dots[k], &[D(0), D(2), D(3)]));
                args.push((wq, &wix[k]));
            }
            let zr = ein(&mut g, &sp, &[], &args, |a| {
                let mut acc = ExprId::ZERO;
                for k in 0..9 {
                    acc = acc + a[2 * k] * a[2 * k + 1];
                }
                acc
            });
            let misc = ein(&mut g, &[b, t, ds], &[], &[(e4, &[D(0), D(1), C(3), D(2)])], |a| a[0]);
            let mm = g.reshape(wk, &[h * ds, ds]).unwrap();
            let pm = linear_nt(&mut g, misc, mm);
            let pm = g.reshape(pm, &[b, t, h, ds]).unwrap();
            let zm = ein(
                &mut g,
                &sp,
                &[ds],
                &[(misc, &[D(0), D(2), D(4)]), (pm, &[D(0), D(3), D(1), D(4)])],
                |a| a[0] * a[1],
            );
            // the common 1/sqrt(dk) below is undone here
            let up = (dk as f64).sqrt();
            g.map(&[zr, zm], |a| (a[0] + a[1]) * lit(up)).unwrap()
        } else {
            let q = linear_nt(&mut g, e, wq);
            let k = linear_nt(&mut g, e, wk);
            let q4 = g.reshape(q, &[b, t, h, dk]).unwrap();
            let k4 = g.reshape(k, &[b, t, h, dk]).unwrap();
            ein(
                &mut g,
                &sp,
                &[dk],
                &[(q4, &[D(0), D(2), D(1), D(4)]), (k4, &[D(0), D(3), D(1), D(4)])],
                |a| a[0] * a[1],
            )
        };
        let cost = linear_nt(&mut g, e, wc);
        let cost = ein(&mut g, &[b, t, h], &[], &[(cost, id3), (bc, &[D(2)])], |a| {
            softplus(a[0] + a[1])
        });
        let (beta, scale) = (m.beta, 1.0 / (dk as f64).sqrt());
        // A_ij = BETA·log σ(z_ij) − cost_j ≤ 0 (pads send nothing)
        let mut s = ein(
            &mut g,
            &sp,
            &[],
            &[(z, id4), (zb, &[D(1)]), (cost, &[D(0), D(3), D(1)]), (pad, &[D(0), D(3)])],
            |a| lit(beta) * log_sigmoid(a[0] * lit(scale) + a[1]) - a[2] + a[3],
        );
        let log = m.model == "log";
        // τ as a tensor (the constant 1 in max-plus)
        let tau_t = match tau_in {
            Some(t) => t,
            None => {
                let z = g.iota(&[1], 0);
                g.map(&[z], |a| a[0] * lit(0.0) + lit(1.0)).unwrap()
            }
        };
        let tc: &[Ix] = &[C(0)];
        if log && env_or("SB_LOGNORM", 1) == 1 {
            // rows scaled so that Σ_j exp(A_ij/τ) ≤ 1 (sub-stochastic in the exp domain)
            let mx = g.reduce(s, 3, Monoid::max()).unwrap();
            let top: &[Ix] = &[D(0), D(1), D(2), C(0)];
            let p = ein(&mut g, &sp, &[], &[(s, id4), (mx, top), (tau_t, tc)], |a| {
                ((a[0] - a[1]) / a[2]).exp()
            });
            let l = g.reduce(p, 3, Monoid::sum()).unwrap();
            s = ein(&mut g, &sp, &[], &[(s, id4), (mx, top), (l, top), (tau_t, tc)], |a| {
                let lse = a[1] + a[3] * a[2].ln();
                a[0] - select(lse, lse, ExprId::ZERO)
            });
        }
        let b0 = linear_nt(&mut g, e, wb);
        let bs = m.bscale;
        // SB_INJ=flag: a token without the source flag starts at the semiring zero (−SB_FLOOR)
        let fl = m.inj_floor;
        let b0 = ein(&mut g, &[b, t, h], &[], &[(b0, id3), (bb, &[D(2)]), (fields[5], id2)], |a| {
            lit(bs) * (a[0] + a[1]) - lit(fl) * (lit(1.0) - a[2])
        });
        let rmax = *rs.iter().max().unwrap();
        if m.unroll {
            assert!(!log, "unrolled: max-plus only");
            // the same iteration as explicit max reductions (cross-check of the scan)
            let mut x = b0;
            for r in 0..=rmax {
                if r > 0 {
                    let args = vec![
                        super::ir::arg(s, 4, &[D(0), D(2), D(1), D(3)]),
                        super::ir::arg(x, 4, &[D(0), D(3), D(2)]),
                    ];
                    let y = g
                        .comp(&[b, t, h], &[t], args, Some(Monoid::max()), |v| vec![v[0] + v[1]])
                        .unwrap();
                    x = g.map(&[y, b0], |a| select(a[0] - a[1], a[0], a[1])).unwrap();
                }
                if rs.contains(&r) {
                    let v = ein(&mut g, &[b, t], &[h], &[(x, id3), (aout, &[D(2)])], |a| a[0] * a[1]);
                    ring_vals.push(v);
                }
            }
            // rs must be increasing for this order
        } else {
            let rr = rmax + 1;
            let a5 = ein(&mut g, &[b, h, rr, t, t], &[], &[(s, &[D(0), D(1), D(3), D(4)]), (tau_t, tc)], |a| {
                a[0] / a[1]
            });
            let u5 = ein(&mut g, &[b, h, rr, t, 1], &[], &[(b0, &[D(0), D(3), D(1)]), (tau_t, tc)], |a| {
                a[0] / a[1]
            });
            let ring = if log { Semiring::Log } else { Semiring::MaxPlus };
            let sc = g.semiring_scan(a5, u5, 2, false, false, ring).unwrap();
            for &r in rs {
                let v = ein(
                    &mut g,
                    &[b, t],
                    &[h],
                    &[(sc, &[D(0), D(2), C(r as i64), D(1), C(0)]), (aout, &[D(2)]), (tau_t, tc)],
                    |a| a[0] * a[1] * a[2],
                );
                ring_vals.push(v);
            }
        }
    } else if m.model == "spin" {
        let c = &m.spin;
        let mut hcur = e;
        for _ in 0..c.layers {
            let (out, w) = spin_block(
                &mut g,
                hcur,
                c.fibers,
                c.passes,
                c.reflections(),
                c.ns,
                None,
                false,
                c.opts(),
            );
            params.extend(w);
            hcur = out;
            boundaries.push(out);
        }
        raw_states.push(hcur);
        norm_states.push(hcur);
    } else {
        let shapes: Vec<Vec<usize>> = vec![
            vec![d], vec![d, d], vec![d, d], vec![d, d], vec![d, d], vec![d],
            vec![2 * d, d], vec![2 * d], vec![2 * d, d], vec![2 * d], vec![d, 2 * d], vec![d],
        ];
        let blocks = if m.model == "loop" { 1 } else { m.layers };
        let ws: Vec<Vec<TensorId>> = (0..blocks)
            .map(|_| shapes.iter().map(|s| g.input(s)).collect())
            .collect();
        for w in &ws {
            params.extend(w.iter().copied());
        }
        let role_bias = if m.model == "loop" && m.role {
            let w_role = g.input(&[m.heads, 3, 3]);
            let m_misc = g.input(&[m.heads, ds, ds]);
            params.extend([w_role, m_misc]);
            Some(build_role_bias(&mut g, e4, w_role, m_misc, b, t, m.heads, ds))
        } else {
            None
        };
        let gain = g.input(&[d]);
        params.push(gain);
        if m.model == "loop" {
            let rmax = *rs.iter().max().unwrap();
            let mut x: Option<TensorId> = None;
            for r in 1..=rmax {
                let inp = match x {
                    None => e,
                    Some(x) => g.map(&[x, e], |a| a[0] + a[1]).unwrap(),
                };
                let out = tf_block(&mut g, inp, &ws[0], m.heads, pad, role_bias);
                boundaries.push(out);
                x = Some(out);
                if rs.contains(&r) {
                    // Bypass RMSNorm for distance readout (uncapped residual stream);
                    // use RMSNorm for the scale-invariant unreachable classifier logit.
                    raw_states.push(out);
                    norm_states.push(rmsnorm(&mut g, out, gain));
                }
            }
        } else {
            let mut x = e;
            for w in &ws {
                x = tf_block(&mut g, x, w, m.heads, pad, None);
                boundaries.push(x);
            }
            raw_states.push(x);
            norm_states.push(rmsnorm(&mut g, x, gain));
        }
    }
    let wo = g.input(&[1, d]);
    let co = g.input(&[1]);
    params.extend([wo, co]);
    let mut preds = Vec::new();
    let mut upreds = Vec::new();
    if m.ring() {
        let base = linear_nt(&mut g, e, wo);
        for v in &ring_vals {
            preds.push(ein(
                &mut g,
                &[b, t],
                &[],
                &[(*v, id2), (base, &[D(0), D(1), C(0)]), (co, &[C(0)])],
                |a| a[0] + a[1] + a[2],
            ));
        }
    } else {
        let wu = g.input(&[1, d]);
        let cu = g.input(&[1]);
        params.extend([wu, cu]);
        for (raw_st, norm_st) in raw_states.iter().zip(&norm_states) {
            let o = linear_nt(&mut g, *raw_st, wo);
            preds.push(ein(&mut g, &[b, t], &[], &[(o, &[D(0), D(1), C(0)]), (co, &[C(0)])], |a| {
                a[0] + a[1]
            }));
            let u = linear_nt(&mut g, *norm_st, wu);
            upreds.push(ein(&mut g, &[b, t], &[], &[(u, &[D(0), D(1), C(0)]), (cu, &[C(0)])], |a| {
                a[0] + a[1]
            }));
        }
    }
    assert_eq!(preds.len(), n_pred);
    // loss:
    // - ring: squared error on reachable nodes, squared hinge below CAPU on unreachable ones
    // - non-ring (fair loop/plain/spin): uncapped distance MSE on reachable nodes + BCE on explicit
    //   unreachable logit (0 = reachable, 1 = unreachable), 100% aligned with score()
    let capu = m.capu;
    let bt: &[Ix] = &[D(1), D(2)];
    let mut loss: Option<TensorId> = None;
    for (i, p) in preds.iter().enumerate() {
        let sel: [Ix; 2] = [D(1), C(i as i64)];
        let weighted = rsel.is_some();
        let l = if m.ring() {
            let mut args: Vec<(TensorId, &[Ix])> = vec![(*p, bt), (tgt, bt), (mr, bt), (mu, bt)];
            if let Some(rsel) = rsel {
                args.push((rsel, &sel));
            }
            ein(&mut g, &[1], &[b, t], &args, |a| {
                let e1 = a[0] - a[1];
                let gap = lit(capu) - a[0];
                let hinge = select(gap, gap, ExprId::ZERO);
                let v = lit(0.01) * (a[2] * e1 * e1 + a[3] * hinge * hinge);
                if weighted { v * a[4] } else { v }
            })
        } else {
            let mut args: Vec<(TensorId, &[Ix])> =
                vec![(*p, bt), (tgt, bt), (mr, bt), (mu, bt), (upreds[i], bt)];
            if let Some(rsel) = rsel {
                args.push((rsel, &sel));
            }
            ein(&mut g, &[1], &[b, t], &args, |a| {
                let e1 = a[0] - a[1];
                let u = a[4];
                let bce_r = softplus_bce(u);
                let bce_u = softplus_bce(-u);
                let v = lit(0.01) * (a[2] * (e1 * e1 + bce_r) + a[3] * bce_u);
                if weighted { v * a[5] } else { v }
            })
        };
        loss = Some(match loss {
            None => l,
            Some(acc) => g.map(&[acc, l], |a| a[0] + a[1]).unwrap(),
        });
    }
    SG {
        g,
        fields,
        tgt,
        mr,
        mu,
        pad,
        rsel,
        tau: tau_in,
        params,
        preds,
        upreds,
        loss: loss.unwrap(),
        boundaries,
    }
}

struct Train {
    sg: SG,
    grads: Vec<TensorId>,
    states: Vec<ParamState>,
    hyper: TensorId,
}

fn with_adam(mut sg: SG) -> Train {
    let (beta1, beta2, eps) = (0.9, 0.999, 1e-8);
    let wrt: Vec<TensorId> = sg.params.iter().chain(&sg.boundaries).copied().collect();
    let mut grads = sg.g.backward(sg.loss, &wrt).unwrap();
    let db = grads.split_off(sg.params.len());
    sg.boundaries.extend(db);
    let g = &mut sg.g;
    let hyper = g.input(&[3]);
    let mut states = Vec::new();
    for (&p, &gr) in sg.params.iter().zip(&grads) {
        let shape: Vec<usize> = g.shape(p).iter().map(|d| d.n()).collect();
        let (mm, vv) = (g.input(&shape), g.input(&shape));
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let m2 = g.map(&[mm, gr], |x| x[0] * lit(beta1) + x[1] * lit(1.0 - beta1)).unwrap();
        let v2 = g
            .map(&[vv, gr], |x| x[0] * lit(beta2) + x[1] * x[1] * lit(1.0 - beta2))
            .unwrap();
        let p2 = ein(
            g,
            &shape,
            &[],
            &[(p, &id), (m2, &id), (v2, &id), (hyper, &[C(0)]), (hyper, &[C(1)]), (hyper, &[C(2)])],
            |x| x[0] - x[5] * (x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(eps)),
        );
        states.push(ParamState { p, m: mm, v: vv, p2, m2, v2 });
    }
    Train { sg, grads, states, hyper }
}

/// Host-side batch buffers of one program.
struct Batch {
    f: Vec<Vec<f32>>,
    tgt: Vec<f32>,
    mr: Vec<f32>,
    mu: Vec<f32>,
    pad: Vec<f32>,
}

fn pack(insts: &[&Inst], b: usize, t: usize) -> Batch {
    let mut bt = Batch {
        f: vec![vec![0.0; b * t]; 6],
        tgt: vec![0.0; b * t],
        mr: vec![0.0; b * t],
        mu: vec![0.0; b * t],
        pad: vec![-1e4; b * t],
    };
    let nodes: f32 = insts
        .iter()
        .map(|i| i.kind.iter().filter(|k| **k > 0).count() as f32)
        .sum();
    for (i, inst) in insts.iter().enumerate() {
        let r = i * t..(i + 1) * t;
        for k in 0..6 {
            bt.f[k][r.clone()].copy_from_slice(&inst.f[k]);
        }
        bt.tgt[r.clone()].copy_from_slice(&inst.tgt);
        bt.pad[r.clone()].copy_from_slice(&inst.pad);
        for (j, k) in inst.kind.iter().enumerate() {
            bt.mr[i * t + j] = (*k == 1) as u8 as f32 / nodes.max(1.0);
            bt.mu[i * t + j] = (*k == 2) as u8 as f32 / nodes.max(1.0);
        }
    }
    bt
}

fn write_batch(rt: &Runtime, prog: &Program, sg: &SG, bt: &Batch, train: bool) {
    let input = |t: TensorId| prog.input(input_index(&sg.g, t));
    for (k, f) in sg.fields.iter().enumerate() {
        prog.write(rt, input(*f), &bt.f[k]);
    }
    if train {
        prog.write(rt, input(sg.tgt), &bt.tgt);
        prog.write(rt, input(sg.mr), &bt.mr);
        prog.write(rt, input(sg.mu), &bt.mu);
    }
    prog.write(rt, input(sg.pad), &bt.pad);
}

const BUCKETS: [(usize, usize, &str); 5] =
    [(0, 2, "h0-2"), (3, 4, "h3-4"), (5, 8, "h5-8"), (9, 16, "h9-16"), (17, 9999, "h17+")];

/// Per round: node accuracy, instance accuracy, accuracy by hop bucket and on unreachable nodes.
fn score(
    insts: &[Inst],
    preds: &[Vec<Vec<f32>>],
    upreds: Option<&[Vec<Vec<f32>>]>,
    t: usize,
) -> Vec<String> {
    // preds[r][instance] = [t]
    preds
        .iter()
        .enumerate()
        .map(|(ri, pr)| {
            let (mut ok, mut tot, mut inst_ok) = (0usize, 0usize, 0usize);
            let mut bk = [(0usize, 0usize); 6];
            for (ii, (inst, p)) in insts.iter().zip(pr).enumerate() {
                let u = upreds.map(|ups| &ups[ri][ii]);
                let mut all = true;
                for j in 0..t {
                    let right = match (inst.kind[j], u) {
                        (1, Some(u)) => u[j] <= 0.0 && (p[j] - inst.tgt[j]).abs() < 0.5,
                        (2, Some(u)) => u[j] > 0.0,
                        (1, None) => (p[j] - inst.tgt[j]).abs() < 0.5,
                        (2, None) => p[j] > inst.maxd + 0.5,
                        _ => continue,
                    };
                    let slot = if inst.kind[j] == 2 {
                        5
                    } else {
                        BUCKETS.iter().position(|b| inst.hops[j] >= b.0 && inst.hops[j] <= b.1).unwrap()
                    };
                    bk[slot].0 += right as usize;
                    bk[slot].1 += 1;
                    ok += right as usize;
                    tot += 1;
                    all &= right;
                }
                inst_ok += all as usize;
            }
            let b: Vec<String> = bk
                .iter()
                .enumerate()
                .filter(|(_, c)| c.1 > 0)
                .map(|(i, c)| {
                    let name = if i == 5 { "unreach" } else { BUCKETS[i].2 };
                    format!("\"{name}\": {:.4}", c.0 as f64 / c.1 as f64)
                })
                .collect();
            format!(
                "{{\"node\": {:.4}, \"inst\": {:.4}, {}}}",
                ok as f64 / tot.max(1) as f64,
                inst_ok as f64 / insts.len() as f64,
                b.join(", ")
            )
        })
        .collect()
}

/// Predictions of `insts` per entry of `rs`: `(dist[r][instance], optional unreach_logit[r][instance])`.
fn eval_set(
    rt: &Runtime,
    m: &MCfg,
    params: &[Vec<f64>],
    insts: &[Inst],
    t: usize,
    bsz: usize,
    rs: &[usize],
) -> (Vec<Vec<Vec<f32>>>, Option<Vec<Vec<Vec<f32>>>>) {
    let sg = build(m, bsz, t, rs, false);
    let set: Vec<(TensorId, Vec<f64>)> = sg.params.iter().copied().zip(params.iter().cloned()).collect();
    let inputs = inputs_of(&sg.g, &set);
    let mut eval_outs = sg.preds.clone();
    eval_outs.extend(&sg.upreds);
    let (prog, couts) = compile(rt, &sg.g, &eval_outs, &sg.boundaries, &inputs);
    if let Some(tau) = sg.tau {
        prog.write(rt, prog.input(input_index(&sg.g, tau)), &[m.tau_end as f32]);
    }
    let np = sg.preds.len();
    let nu = sg.upreds.len();
    let mut out = vec![Vec::new(); np];
    let mut uout = (nu > 0).then(|| vec![Vec::new(); nu]);
    for chunk in insts.chunks(bsz) {
        let refs: Vec<&Inst> = chunk.iter().collect();
        let bt = pack(&refs, bsz, t);
        write_batch(rt, &prog, &sg, &bt, false);
        prog.run(rt);
        for (r, o) in couts.iter().take(np).enumerate() {
            let v = prog.read(rt, *o);
            for i in 0..chunk.len() {
                out[r].push(v[i * t..(i + 1) * t].to_vec());
            }
        }
        if let Some(ref mut uo) = uout {
            for (r, o) in couts.iter().skip(np).take(nu).enumerate() {
                let v = prog.read(rt, *o);
                for i in 0..chunk.len() {
                    uo[r].push(v[i * t..(i + 1) * t].to_vec());
                }
            }
        }
    }
    (out, uout)
}

/// The learned max-plus step read back as rules, from the weights alone.
fn rules(m: &MCfg, params: &[Vec<f64>], insts: &[Inst], t: usize) -> String {
    let (d, h, dk) = (m.d, m.heads, m.dk);
    let (wq, wk, zb, wc, bc, wb, bb, aout) = (
        &params[4], &params[5], &params[6], &params[7], &params[8], &params[9], &params[10], &params[11],
    );
    let ds = d / 4;
    let emb = |inst: &Inst, j: usize| -> Vec<f64> {
        let mut e = vec![0.0; d];
        // (slot, table, field)
        for (slot, tb, f) in [(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 1, 0), (3, 2, 4), (3, 3, 5)] {
            let row = inst.f[f][j] as usize;
            for c in 0..ds {
                e[slot * ds + c] += params[tb][row * ds + c];
            }
        }
        e
    };
    let lin = |w: &[f64], rows: usize, e: &[f64]| -> Vec<f64> {
        (0..rows).map(|r| (0..d).map(|c| w[r * d + c] * e[c]).sum()).collect()
    };
    let sp = |x: f64| if x > 30.0 { x } else { (1.0 + x.exp()).ln() };
    // relation of (receiver i, sender j)
    let names = ["node<-edge(dst=id)", "edge<-node(id=src)", "edge<-edge(dst=src)", "self", "other"];
    // per head, per relation: (Σ A, count, count of A > −0.5·BETA... i.e. gate open)
    let mut acc = vec![[(0.0f64, 0usize, 0usize); 5]; h];
    let mut cost = vec![[(0.0f64, 0usize); 4]; h]; // by weight 0 (node), 1, 2, 3
    let mut inj = vec![[(0.0f64, 0usize); 3]; h]; // source node, other node, edge
    // total A_ij = gate − cost_j of the two true relations, by the weight of the edge token involved
    let mut byw = vec![[[(0.0f64, 0usize); 4]; 2]; h];
    for inst in insts {
        let toks: Vec<usize> = (0..t).filter(|j| inst.f[0][*j] > 0.0).collect();
        let es: Vec<Vec<f64>> = toks.iter().map(|j| emb(inst, *j)).collect();
        let (qs, ks): (Vec<Vec<f64>>, Vec<Vec<f64>>) = if m.role {
            (Vec::new(), Vec::new())
        } else {
            (
                es.iter().map(|e| lin(wq, h * dk, e)).collect(),
                es.iter().map(|e| lin(wk, h * dk, e)).collect(),
            )
        };
        let costs: Vec<Vec<f64>> = es.iter().map(|e| lin(wc, h, e)).collect();
        for (a, &i) in toks.iter().enumerate() {
            let node_i = inst.f[0][i] == 1.0;
            let cj = lin(wc, h, &es[a]);
            let bj = lin(wb, h, &es[a]);
            for hh in 0..h {
                let w = inst.f[4][i] as usize;
                cost[hh][w].0 += sp(cj[hh] + bc[hh]);
                cost[hh][w].1 += 1;
                let slot = if !node_i { 2 } else if inst.f[5][i] == 1.0 { 0 } else { 1 };
                inj[hh][slot].0 += m.bscale * (bj[hh] + bb[hh]);
                inj[hh][slot].1 += 1;
            }
            for (c, &j) in toks.iter().enumerate() {
                let node_j = inst.f[0][j] == 1.0;
                let rel = if i == j {
                    3
                } else if node_i && !node_j && inst.f[3][j] == inst.f[1][i] {
                    0
                } else if !node_i && node_j && inst.f[2][i] == inst.f[1][j] {
                    1
                } else if !node_i && !node_j && inst.f[3][j] == inst.f[2][i] {
                    2
                } else {
                    4
                };
                for hh in 0..h {
                    let z: f64 = if m.role {
                        let mut z = zb[hh];
                        for sa in 0..3 {
                            for sb in 0..3 {
                                let dot: f64 =
                                    (0..ds).map(|x| es[a][sa * ds + x] * es[c][sb * ds + x]).sum();
                                z += wq[hh * 16 + sa * 4 + sb] * dot;
                            }
                        }
                        for x in 0..ds {
                            for y in 0..ds {
                                z += es[a][3 * ds + x] * wk[(hh * ds + x) * ds + y] * es[c][3 * ds + y];
                            }
                        }
                        z
                    } else {
                        (0..dk).map(|x| qs[a][hh * dk + x] * ks[c][hh * dk + x]).sum::<f64>()
                            / (dk as f64).sqrt()
                            + zb[hh]
                    };
                    let gate = -m.beta * sp(-z);
                    if rel < 2 {
                        let w = if rel == 0 { inst.f[4][j] } else { inst.f[4][i] } as usize;
                        let e = &mut byw[hh][rel][w];
                        e.0 += gate - sp(costs[c][hh] + bc[hh]);
                        e.1 += 1;
                    }
                    let s = &mut acc[hh][rel];
                    s.0 += gate;
                    s.1 += 1;
                    s.2 += (gate > -0.5) as usize;
                }
            }
        }
    }
    let mut heads = Vec::new();
    for hh in 0..h {
        let rel: Vec<String> = (0..5)
            .map(|r| {
                let s = acc[hh][r];
                format!(
                    "\"{}\": {{\"mean_gate\": {:.3}, \"open_frac\": {:.4}, \"pairs\": {}}}",
                    names[r],
                    s.0 / s.1.max(1) as f64,
                    s.2 as f64 / s.1.max(1) as f64,
                    s.1
                )
            })
            .collect();
        let cs: Vec<String> = (0..4)
            .map(|w| format!("{:.3}", cost[hh][w].0 / cost[hh][w].1.max(1) as f64))
            .collect();
        let is: Vec<String> = (0..3)
            .map(|w| format!("{:.2}", inj[hh][w].0 / inj[hh][w].1.max(1) as f64))
            .collect();
        let bw: Vec<String> = (0..2)
            .map(|r| {
                let v: Vec<String> = (1..4)
                    .map(|w| format!("{:.3}", byw[hh][r][w].0 / byw[hh][r][w].1.max(1) as f64))
                    .collect();
                format!("[{}]", v.join(", "))
            })
            .collect();
        let wtab0 = format!(
            ", \"A_node_from_edge_by_w123\": {}, \"A_edge_from_node_by_w123\": {}",
            bw[0], bw[1]
        );
        let wtab = if m.role {
            let w: Vec<String> = (0..16).map(|i| format!("{:.2}", wq[hh * 16 + i])).collect();
            format!(", \"role_pair_weights_rows_recv_nid_sid_did_misc\": [{}]", w.join(", "))
        } else {
            String::new()
        };
        heads.push(format!(
            "{{\"a_out\": {:.4}, \"zb\": {:.3}{wtab}{wtab0}, \"gate\": {{{}}}, \"cost_node_w1_w2_w3\": [{}], \"inject_source_node_edge\": [{}]}}",
            aout[hh],
            zb[hh],
            rel.join(", "),
            cs.join(", "),
            is.join(", ")
        ));
    }
    format!("[{}]", heads.join(", "))
}

/// The max-plus step of one instance on the host, from the weights alone:
/// `(tokens, A[h][i·n + j], b[h][i], base[i])` with `pred_i = Σ_h a_out_h·x_hi + base_i`.
fn cpu_ab(m: &MCfg, params: &[Vec<f64>], inst: &Inst, t: usize) -> (Vec<usize>, Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>) {
    let (d, h, dk) = (m.d, m.heads, m.dk);
    let (wq, wk, zb, wc, bc, wb, bb) =
        (&params[4], &params[5], &params[6], &params[7], &params[8], &params[9], &params[10]);
    let (wo, co) = (&params[12], params[13][0]);
    let ds = d / 4;
    let toks: Vec<usize> = (0..t).filter(|j| inst.f[0][*j] > 0.0).collect();
    let n = toks.len();
    let es: Vec<Vec<f64>> = toks
        .iter()
        .map(|&j| {
            let mut e = vec![0.0; d];
            for (slot, tb, f) in [(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 1, 0), (3, 2, 4), (3, 3, 5)] {
                let row = inst.f[f][j] as usize;
                for c in 0..ds {
                    e[slot * ds + c] += params[tb][row * ds + c];
                }
            }
            e
        })
        .collect();
    let sp = |x: f64| if x > 30.0 { x } else { (1.0 + x.exp()).ln() };
    let dot = |w: &[f64], e: &[f64]| -> f64 { w.iter().zip(e).map(|(a, b)| a * b).sum() };
    let mut a_all = Vec::new();
    let mut b_all = Vec::new();
    for hh in 0..h {
        let cost: Vec<f64> = es.iter().map(|e| sp(dot(&wc[hh * d..(hh + 1) * d], e) + bc[hh])).collect();
        b_all.push(
            es.iter()
                .zip(&toks)
                .map(|(e, &j)| {
                    m.bscale * (dot(&wb[hh * d..(hh + 1) * d], e) + bb[hh]) - m.inj_floor * (1.0 - inst.f[5][j] as f64)
                })
                .collect::<Vec<f64>>(),
        );
        let mut a = vec![0.0; n * n];
        if m.role {
            // pm_j[x] = Σ_y Mm[h, x, y]·misc_j[y]
            let pm: Vec<Vec<f64>> = es
                .iter()
                .map(|e| (0..ds).map(|x| dot(&wk[(hh * ds + x) * ds..(hh * ds + x + 1) * ds], &e[3 * ds..])).collect())
                .collect();
            for i in 0..n {
                for j in 0..n {
                    let mut z = zb[hh] + dot(&es[i][3 * ds..], &pm[j]);
                    for sa in 0..3 {
                        for sb in 0..3 {
                            let w = wq[hh * 16 + sa * 4 + sb];
                            if w != 0.0 {
                                z += w * dot(&es[i][sa * ds..(sa + 1) * ds], &es[j][sb * ds..(sb + 1) * ds]);
                            }
                        }
                    }
                    a[i * n + j] = -m.beta * sp(-z) - cost[j];
                }
            }
        } else {
            let lin = |w: &[f64], e: &[f64]| -> Vec<f64> {
                (0..dk).map(|r| dot(&w[(hh * dk + r) * d..(hh * dk + r + 1) * d], e)).collect()
            };
            let qs: Vec<Vec<f64>> = es.iter().map(|e| lin(wq, e)).collect();
            let ks: Vec<Vec<f64>> = es.iter().map(|e| lin(wk, e)).collect();
            for i in 0..n {
                for j in 0..n {
                    let z = dot(&qs[i], &ks[j]) / (dk as f64).sqrt() + zb[hh];
                    a[i * n + j] = -m.beta * sp(-z) - cost[j];
                }
            }
        }
        a_all.push(a);
    }
    let base: Vec<f64> = es.iter().map(|e| dot(wo, e) + co).collect();
    (toks, a_all, b_all, base)
}

/// One instance run to its fixed point on the host.
struct CpuRun {
    /// rounds until the state stops changing (0 = the injection is already the fixed point)
    rfix: usize,
    /// first round from which every node is right for good (None: wrong at the fixed point)
    rok: Option<usize>,
    /// predictions at the fixed point, by token position
    pred: Vec<f64>,
    /// instance fully right after exactly these rounds (`AT`)
    at: Vec<bool>,
    /// predictions after `AT[..]` rounds (for the GPU cross-check)
    pred_at: Vec<Vec<f64>>,
    /// state entries that went down between two rounds (must be 0)
    drops: usize,
    /// share of node tokens whose winning path starts at the flagged source token (head 0..h)
    from_src: Vec<f64>,
}

const AT: [usize; 4] = [8, 16, 32, 64];

fn right(inst: &Inst, j: usize, p: f64) -> Option<bool> {
    match inst.kind[j] {
        1 => Some((p - inst.tgt[j] as f64).abs() < 0.5),
        2 => Some(p > inst.maxd as f64 + 0.5),
        _ => None,
    }
}

/// `floor` (diagnostic interventions; 0 = the model as trained): > 0 is subtracted from the
/// injection of every token that is not the flagged source; < 0 is a threshold below which every
/// step cost `A_ij` and injection `b_i` is replaced by the semiring zero ("snap").
fn cpu_run(m: &MCfg, params: &[Vec<f64>], inst: &Inst, t: usize, floor: f64) -> CpuRun {
    let (toks, a, mut b, base) = cpu_ab(m, params, inst, t);
    let (n, h) = (toks.len(), m.heads);
    let aout = &params[11];
    let mut a = a;
    if floor < 0.0 {
        // snap: every step cost and injection below the threshold `floor` becomes the semiring zero
        for hh in 0..h {
            a[hh].iter_mut().for_each(|v| if *v < floor { *v = -1e9 });
            b[hh].iter_mut().for_each(|v| if *v < floor { *v = -1e9 });
        }
    } else if floor != 0.0 {
        for bh in b.iter_mut() {
            for (i, &j) in toks.iter().enumerate() {
                if inst.f[5][j] != 1.0 {
                    bh[i] -= floor;
                }
            }
        }
    }
    let mut x = b.clone();
    let mut org: Vec<Vec<usize>> = (0..h).map(|_| (0..n).collect()).collect();
    let pred_of = |x: &[Vec<f64>]| -> Vec<f64> {
        let mut p = vec![0.0; t];
        for (i, &j) in toks.iter().enumerate() {
            p[j] = base[i] + (0..h).map(|hh| aout[hh] * x[hh][i]).sum::<f64>();
        }
        p
    };
    let all_right = |p: &[f64]| (0..t).all(|j| right(inst, j, p[j]).unwrap_or(true));
    let (mut rfix, mut drops) = (0usize, 0usize);
    let mut ok_hist = vec![all_right(&pred_of(&x))];
    let mut pred_at = Vec::new();
    let cap = 4 * n + 8;
    for r in 1..=cap.max(64) {
        let mut changed = false;
        let mut nx = x.clone();
        let mut norg = org.clone();
        for hh in 0..h {
            for i in 0..n {
                let (mut best, mut bo) = (b[hh][i], i);
                for j in 0..n {
                    let v = a[hh][i * n + j] + x[hh][j];
                    if v > best {
                        best = v;
                        bo = org[hh][j];
                    }
                }
                if best != x[hh][i] {
                    changed = true;
                    drops += (best < x[hh][i]) as usize;
                }
                nx[hh][i] = best;
                norg[hh][i] = bo;
            }
        }
        x = nx;
        org = norg;
        if changed {
            rfix = r;
        }
        let p = pred_of(&x);
        ok_hist.push(all_right(&p));
        if AT.contains(&r) {
            pred_at.push(p);
        }
        if !changed && r >= 64 {
            break;
        }
    }
    let pred = pred_of(&x);
    let rok = if *ok_hist.last().unwrap() {
        Some(ok_hist.iter().rposition(|o| !*o).map_or(0, |k| k + 1))
    } else {
        None
    };
    let at = AT.iter().map(|r| ok_hist[*r]).collect();
    let src = toks.iter().position(|&j| inst.f[5][j] == 1.0).unwrap();
    let nodes: Vec<usize> = (0..n).filter(|i| inst.f[0][toks[*i]] == 1.0).collect();
    let from_src = (0..h)
        .map(|hh| nodes.iter().filter(|i| org[hh][**i] == src).count() as f64 / nodes.len() as f64)
        .collect();
    CpuRun { rfix, rok, pred, at, pred_at, drops, from_src }
}

/// Host evaluation of one test set, as a JSON object.
fn cpu_score(m: &MCfg, params: &[Vec<f64>], insts: &[Inst], t: usize, floor: f64) -> String {
    const DB: [(f32, f32, &str); 6] = [
        (0.0, 10.0, "d0-10"), (11.0, 20.0, "d11-20"), (21.0, 30.0, "d21-30"),
        (31.0, 45.0, "d31-45"), (46.0, 90.0, "d46-90"), (91.0, 1e9, "d91+"),
    ];
    let (mut ok, mut tot, mut inst_ok, mut drops) = (0usize, 0usize, 0usize, 0usize);
    let mut db = [(0usize, 0usize); 7];
    let mut hb = [(0usize, 0usize); 5];
    let mut at = [0usize; 4];
    let mut per = Vec::new();
    let (mut upred, mut ucnt) = (0.0f64, 0usize);
    let mut fs = vec![0.0; m.heads];
    // per head: counts of step costs A_ij and injections b_i by value (as trained)
    const HB: [f64; 8] = [-2.0, -6.0, -10.0, -15.0, -20.0, -30.0, -45.0, -1e30];
    let mut ha = vec![[0usize; 8]; m.heads];
    let mut hbn = vec![[0usize; 8]; m.heads];
    for inst in insts {
        let (_, a, b, _) = cpu_ab(m, params, inst, t);
        for hh in 0..m.heads {
            for v in &a[hh] {
                ha[hh][HB.iter().position(|e| *v >= *e).unwrap()] += 1;
            }
            for v in &b[hh] {
                hbn[hh][HB.iter().position(|e| *v >= *e).unwrap()] += 1;
            }
        }
        let r = cpu_run(m, params, inst, t, floor);
        drops += r.drops;
        let mut all = true;
        for j in 0..t {
            let Some(right) = right(inst, j, r.pred[j]) else { continue };
            let slot = if inst.kind[j] == 2 {
                upred += r.pred[j];
                ucnt += 1;
                6
            } else {
                hb[BUCKETS.iter().position(|b| inst.hops[j] >= b.0 && inst.hops[j] <= b.1).unwrap()].0 += right as usize;
                hb[BUCKETS.iter().position(|b| inst.hops[j] >= b.0 && inst.hops[j] <= b.1).unwrap()].1 += 1;
                DB.iter().position(|b| inst.tgt[j] >= b.0 && inst.tgt[j] <= b.1).unwrap()
            };
            db[slot].0 += right as usize;
            db[slot].1 += 1;
            ok += right as usize;
            tot += 1;
            all &= right;
        }
        inst_ok += all as usize;
        for k in 0..4 {
            at[k] += r.at[k] as usize;
        }
        for hh in 0..m.heads {
            fs[hh] += r.from_src[hh] / insts.len() as f64;
        }
        let mh = (0..t).filter(|j| inst.kind[*j] == 1).map(|j| inst.hops[j]).max().unwrap();
        per.push(format!("[{mh}, {}, {}, {}]", inst.maxd, r.rfix, r.rok.map_or(-1, |v| v as i64)));
    }
    let nn = insts.len() as f64;
    let dbs: Vec<String> = db
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1 > 0)
        .map(|(i, c)| format!("\"{}\": {:.4}", if i == 6 { "unreach" } else { DB[i].2 }, c.0 as f64 / c.1 as f64))
        .collect();
    let hbs: Vec<String> = hb
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1 > 0)
        .map(|(i, c)| format!("\"{}\": {:.4}", BUCKETS[i].2, c.0 as f64 / c.1 as f64))
        .collect();
    let ats: Vec<String> = (0..4).map(|k| format!("\"{}\": {:.4}", AT[k], at[k] as f64 / nn)).collect();
    let fss: Vec<String> = fs.iter().map(|v| format!("{v:.3}")).collect();
    let hist = |h: &Vec<[usize; 8]>| h.iter().map(|r| format!("{r:?}")).collect::<Vec<_>>().join(", ");
    format!(
        "{{\"node\": {:.4}, \"inst\": {:.4}, \"inst_at_rounds\": {{{}}}, \"by_dist\": {{{}}}, \"by_hops\": {{{}}}, \"mean_pred_unreachable\": {:.2}, \"state_drops\": {drops}, \"from_source_by_head\": [{}], \"hist_edges_ge\": [-2, -6, -10, -15, -20, -30, -45, \"-inf\"], \"A_hist_by_head\": [{}], \"b_hist_by_head\": [{}], \"per_inst_maxhops_maxdist_rfix_rok\": [{}]}}",
        ok as f64 / tot.max(1) as f64,
        inst_ok as f64 / nn,
        ats.join(", "),
        dbs.join(", "),
        hbs.join(", "),
        upred / ucnt.max(1) as f64,
        fss.join(", "),
        hist(&ha),
        hist(&hbn),
        per.join(", ")
    )
}

/// Host test sets: (name, nodes, kind, tokens, instances); the first five are the GPU sets.
const CPU_SETS: [(&str, usize, u8, usize, usize); 12] = [
    ("n12", 12, 0, 32, 256),
    ("n24", 24, 0, 64, 128),
    ("n48", 48, 0, 128, 64),
    ("chain24", 24, 1, 64, 128),
    ("chain48", 48, 1, 128, 64),
    ("path24", 24, 2, 64, 64),
    ("path48", 48, 2, 128, 64),
    ("n96", 96, 0, 256, 32),
    ("chain96", 96, 1, 256, 32),
    ("path96", 96, 2, 256, 32),
    ("n192", 192, 0, 512, 16),
    ("chain192", 192, 1, 512, 16),
];

fn cpu_sets() -> Vec<(&'static str, usize, Vec<Inst>)> {
    CPU_SETS
        .iter()
        .enumerate()
        .filter(|(_, s)| s.1 <= pool())
        .map(|(i, &(name, nn, kind, t, k))| {
            let mut rng = Rng::new(6000 + i as u64);
            (name, t, (0..k).map(|_| gen(&mut rng, nn, t, kind, 9999)).collect())
        })
        .collect()
}

/// All host sets: as trained (`cpu`), with the non-source injection pushed down by 1e4
/// (`cpu_floor`), and snapped at `-SB_SNAP` (`cpu_snap`).
fn cpu_eval_all(m: &MCfg, params: &[Vec<f64>]) -> Vec<String> {
    let mut cols = Vec::new();
    for (name, t, insts) in cpu_sets() {
        let t0 = Instant::now();
        let a = cpu_score(m, params, &insts, t, 0.0);
        let ms_per_graph = t0.elapsed().as_secs_f64() * 1000.0 / insts.len().max(1) as f64;
        let b = cpu_score(m, params, &insts, t, 1e4);
        let c = cpu_score(m, params, &insts, t, -env_or("SB_SNAP", 12.0));
        let short = |s: &str| s.split(", \"per_inst").next().unwrap().to_string();
        println!("cpu {name} ({ms_per_graph:.2} ms/graph): {}", short(&a));
        println!("cpu_floor {name}: {}", short(&b));
        println!("cpu_snap {name}: {}", short(&c));
        cols.push(format!("\"cpu_{name}\": {a}"));
        cols.push(format!("\"cpufloor_{name}\": {b}"));
        cols.push(format!("\"cpusnap_{name}\": {c}"));
        if name == "n96" {
            cols.push(format!("\"cpu_n96_ms_per_graph\": {ms_per_graph:.3}"));
        }
    }
    cols
}

/// Exact host f64 evaluation of one instance for `loop` / `loop+role` up to `rmax` rounds.
/// Returns `(dist_at[r], u_at[r])` for every `r in record` (1-indexed rounds).
fn cpu_loop_run(
    m: &MCfg,
    params: &[Vec<f64>],
    inst: &Inst,
    t: usize,
    rmax: usize,
    record: &[usize],
) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    let (d, h) = (m.d, m.heads);
    let (ds, dh) = (d / 4, d / h);
    let toks: Vec<usize> = (0..t).filter(|j| inst.f[0][*j] > 0.0).collect();
    let n = toks.len();
    let es: Vec<Vec<f64>> = toks
        .iter()
        .map(|&j| {
            let mut e = vec![0.0; d];
            for (slot, tb, f) in [(0, 0, 1), (1, 0, 2), (2, 0, 3), (3, 1, 0), (3, 2, 4), (3, 3, 5)] {
                let row = inst.f[f][j] as usize;
                for c in 0..ds {
                    e[slot * ds + c] += params[tb][row * ds + c];
                }
            }
            e
        })
        .collect();
    let (rms1, wq, wk, wv, wo_a, rms2) =
        (&params[4], &params[5], &params[6], &params[7], &params[8], &params[9]);
    let (w_gate, b_gate, w_up, b_up, w_down, b_down) =
        (&params[10], &params[11], &params[12], &params[13], &params[14], &params[15]);
    let off = if m.role { 18 } else { 16 };
    let (gain, wo, co, wu, cu) =
        (&params[off], &params[off + 1], params[off + 2][0], &params[off + 3], params[off + 4][0]);

    let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(x, y)| x * y).sum() };
    let rms = |x: &[f64], w: &[f64], out: &mut [f64]| {
        let ms: f64 = x.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let inv = 1.0 / (ms + 1e-6).sqrt();
        for c in 0..d {
            out[c] = x[c] * inv * w[c];
        }
    };
    let lin = |w: &[f64], rows: usize, cols: usize, x: &[f64], out: &mut [f64]| {
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            let mut s = 0.0;
            for c in 0..cols {
                s += row[c] * x[c];
            }
            out[r] = s;
        }
    };

    // Precompute role bias [h * n * n] if m.role
    let rb: Option<Vec<f64>> = m.role.then(|| {
        let (w_role, m_misc) = (&params[16], &params[17]);
        let rscale = 1.0 / (ds as f64).sqrt();
        let pm: Vec<Vec<f64>> = es
            .iter()
            .map(|e| {
                let misc = &e[3 * ds..];
                let mut v = vec![0.0; h * ds];
                lin(m_misc, h * ds, ds, misc, &mut v);
                v
            })
            .collect();
        let mut out = vec![0.0; h * n * n];
        for hh in 0..h {
            for i in 0..n {
                for j in 0..n {
                    let mut z = dot(&es[i][3 * ds..], &pm[j][hh * ds..(hh + 1) * ds]);
                    for sa in 0..3 {
                        for sb in 0..3 {
                            let w = w_role[hh * 9 + sa * 3 + sb];
                            if w != 0.0 {
                                z += w * dot(&es[i][sa * ds..(sa + 1) * ds], &es[j][sb * ds..(sb + 1) * ds]);
                            }
                        }
                    }
                    out[(hh * n + i) * n + j] = z * rscale;
                }
            }
        }
        out
    });

    let scale = 1.0 / (dh as f64).sqrt();
    let mut x = vec![vec![0.0; d]; n];
    let mut inp = vec![vec![0.0; d]; n];
    let mut h1 = vec![0.0; d];
    let mut qs = vec![vec![0.0; d]; n];
    let mut ks = vec![vec![0.0; d]; n];
    let mut vs = vec![vec![0.0; d]; n];
    let mut ctx = vec![0.0; d];
    let mut attn = vec![0.0; d];
    let mut h2 = vec![0.0; d];
    let mut gate = vec![0.0; 2 * d];
    let mut up = vec![0.0; 2 * d];
    let mut act = vec![0.0; 2 * d];
    let mut down = vec![0.0; d];
    let mut scores = vec![0.0; n];
    let mut norm_out = vec![0.0; d];

    let mut d_rec = vec![vec![0.0; t]; record.len()];
    let mut u_rec = vec![vec![0.0; t]; record.len()];

    for r in 1..=rmax {
        for i in 0..n {
            for c in 0..d {
                inp[i][c] = if r == 1 { es[i][c] } else { x[i][c] + es[i][c] };
            }
            rms(&inp[i], rms1, &mut h1);
            lin(wq, d, d, &h1, &mut qs[i]);
            lin(wk, d, d, &h1, &mut ks[i]);
            lin(wv, d, d, &h1, &mut vs[i]);
        }
        for i in 0..n {
            ctx.fill(0.0);
            for hh in 0..h {
                let qo = &qs[i][hh * dh..(hh + 1) * dh];
                let mut mx = f64::NEG_INFINITY;
                for j in 0..n {
                    let ko = &ks[j][hh * dh..(hh + 1) * dh];
                    let mut sc = dot(qo, ko) * scale;
                    if let Some(ref rb) = rb {
                        sc += rb[(hh * n + i) * n + j];
                    }
                    scores[j] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut l = 0.0;
                for j in 0..n {
                    let p = (scores[j] - mx).exp();
                    scores[j] = p;
                    l += p;
                }
                let inv_l = 1.0 / l;
                let dst = &mut ctx[hh * dh..(hh + 1) * dh];
                for j in 0..n {
                    let w = scores[j] * inv_l;
                    let vo = &vs[j][hh * dh..(hh + 1) * dh];
                    for c in 0..dh {
                        dst[c] += w * vo[c];
                    }
                }
            }
            lin(wo_a, d, d, &ctx, &mut attn);
            for c in 0..d {
                x[i][c] = inp[i][c] + attn[c];
            }
            rms(&x[i], rms2, &mut h2);
            lin(w_gate, 2 * d, d, &h2, &mut gate);
            lin(w_up, 2 * d, d, &h2, &mut up);
            for c in 0..2 * d {
                let gv = gate[c] + b_gate[c];
                let uv = up[c] + b_up[c];
                act[c] = gv / (1.0 + (-gv).exp()) * uv;
            }
            lin(w_down, d, 2 * d, &act, &mut down);
            for c in 0..d {
                x[i][c] += down[c] + b_down[c];
            }
        }
        if let Some(pos) = record.iter().position(|&rr| rr == r) {
            for (i, &j) in toks.iter().enumerate() {
                d_rec[pos][j] = dot(wo, &x[i]) + co;
                rms(&x[i], gain, &mut norm_out);
                u_rec[pos][j] = dot(wu, &norm_out) + cu;
            }
        }
    }
    (d_rec, u_rec)
}

/// 1-round compiled GPU step for `loop` / `loop+role` inference at arbitrary horizon `rmax`.
struct LoopStep {
    g: TensorGraph,
    fields: Vec<TensorId>,
    pad: TensorId,
    x_in: TensorId,
    params: Vec<TensorId>,
    x_out: TensorId,
    dist: TensorId,
    ulogit: TensorId,
    boundaries: Vec<TensorId>,
}

fn build_loop_step(m: &MCfg, b: usize, t: usize) -> LoopStep {
    let mut g = TensorGraph::new();
    let d = m.d;
    let ds = d / 4;
    let fields: Vec<TensorId> = (0..6).map(|_| g.input(&[b, t])).collect();
    let pad = g.input(&[b, t]);
    let x_in = g.input(&[b, t, d]);
    let rows = [pool() + 1, 3, 4, 2];
    let tables: Vec<TensorId> = rows.iter().map(|r| g.input(&[*r, ds])).collect();
    let mut params = tables.clone();
    let look = |g: &mut TensorGraph, tb: usize, f: usize| g.gather(tables[tb], 0, fields[f], false).unwrap();
    let (s_n, s_s, s_d) = (look(&mut g, 0, 1), look(&mut g, 0, 2), look(&mut g, 0, 3));
    let (s_t, s_w, s_f) = (look(&mut g, 1, 0), look(&mut g, 2, 4), look(&mut g, 3, 5));
    let slot = g.iota(&[4], 0);
    let sl: &[Ix] = &[D(0), D(1), D(3)];
    let e4 = ein(
        &mut g,
        &[b, t, 4, ds],
        &[],
        &[(slot, &[D(2)]), (s_n, sl), (s_s, sl), (s_d, sl), (s_t, sl), (s_w, sl), (s_f, sl)],
        |a| {
            let pick = |k: f64, x: ExprId| {
                let dd = a[0] - lit(k);
                select(lit(0.25) - dd * dd, x, ExprId::ZERO)
            };
            pick(0.0, a[1]) + pick(1.0, a[2]) + pick(2.0, a[3]) + pick(3.0, a[4] + a[5] + a[6])
        },
    );
    let e = g.reshape(e4, &[b, t, d]).unwrap();
    let shapes: Vec<Vec<usize>> = vec![
        vec![d], vec![d, d], vec![d, d], vec![d, d], vec![d, d], vec![d],
        vec![2 * d, d], vec![2 * d], vec![2 * d, d], vec![2 * d], vec![d, 2 * d], vec![d],
    ];
    let w: Vec<TensorId> = shapes.iter().map(|s| g.input(s)).collect();
    params.extend(w.iter().copied());
    let role_bias = if m.role {
        let w_role = g.input(&[m.heads, 3, 3]);
        let m_misc = g.input(&[m.heads, ds, ds]);
        params.extend([w_role, m_misc]);
        Some(build_role_bias(&mut g, e4, w_role, m_misc, b, t, m.heads, ds))
    } else {
        None
    };
    let gain = g.input(&[d]);
    let wo = g.input(&[1, d]);
    let co = g.input(&[1]);
    let wu = g.input(&[1, d]);
    let cu = g.input(&[1]);
    params.extend([gain, wo, co, wu, cu]);
    let inp = g.map(&[x_in, e], |a| a[0] + a[1]).unwrap();
    let x_out = tf_block(&mut g, inp, &w, m.heads, pad, role_bias);
    let norm_out = rmsnorm(&mut g, x_out, gain);
    let o = linear_nt(&mut g, x_out, wo);
    let dist = ein(&mut g, &[b, t], &[], &[(o, &[D(0), D(1), C(0)]), (co, &[C(0)])], |a| a[0] + a[1]);
    let u = linear_nt(&mut g, norm_out, wu);
    let ulogit = ein(&mut g, &[b, t], &[], &[(u, &[D(0), D(1), C(0)]), (cu, &[C(0)])], |a| a[0] + a[1]);
    let boundaries = vec![x_out];
    LoopStep { g, fields, pad, x_in, params, x_out, dist, ulogit, boundaries }
}

/// Evaluate `loop` / `loop+role` on `insts` for `rmax` rounds via 1-step GPU iteration.
/// Returns `(dist_at[r][inst], ulogit_at[r][inst])` for each `r` in `record`.
fn eval_loop_set_step(
    rt: &Runtime,
    m: &MCfg,
    params: &[Vec<f64>],
    insts: &[Inst],
    t: usize,
    bsz: usize,
    rmax: usize,
    record: &[usize],
) -> (Vec<Vec<Vec<f32>>>, Vec<Vec<Vec<f32>>>) {
    let ls = build_loop_step(m, bsz, t);
    let set: Vec<(TensorId, Vec<f64>)> = ls.params.iter().copied().zip(params.iter().cloned()).collect();
    let inputs = inputs_of(&ls.g, &set);
    let outs = vec![ls.x_out, ls.dist, ls.ulogit];
    let (mut prog, couts) = compile(rt, &ls.g, &outs, &ls.boundaries, &inputs);
    let x_in_port = prog.input(input_index(&ls.g, ls.x_in));
    let x_out_port = couts[0];
    let dist_port = couts[1];
    let u_port = couts[2];
    let zeros = vec![0.0f32; bsz * t * m.d];
    let mut d_out = vec![Vec::new(); record.len()];
    let mut u_out = vec![Vec::new(); record.len()];
    for chunk in insts.chunks(bsz) {
        let refs: Vec<&Inst> = chunk.iter().collect();
        let bt = pack(&refs, bsz, t);
        for (k, f) in ls.fields.iter().enumerate() {
            prog.write(rt, prog.input(input_index(&ls.g, *f)), &bt.f[k]);
        }
        prog.write(rt, prog.input(input_index(&ls.g, ls.pad)), &bt.pad);
        prog.write(rt, x_in_port, &zeros);
        for r in 1..=rmax {
            prog.run(rt);
            if let Some(pos) = record.iter().position(|&rr| rr == r) {
                let dv = prog.read(rt, dist_port);
                let uv = prog.read(rt, u_port);
                for i in 0..chunk.len() {
                    d_out[pos].push(dv[i * t..(i + 1) * t].to_vec());
                    u_out[pos].push(uv[i * t..(i + 1) * t].to_vec());
                }
            }
            prog.swap(x_in_port, x_out_port);
        }
    }
    (d_out, u_out)
}

/// Detailed JSON summary of `loop` / `loop+role` predictions on one test set across `record` rounds.
fn loop_score_detail(
    insts: &[Inst],
    d_at: &[Vec<Vec<f32>>],
    u_at: &[Vec<Vec<f32>>],
    record: &[usize],
    t: usize,
) -> String {
    const DB: [(f32, f32, &str); 6] = [
        (0.0, 10.0, "d0-10"), (11.0, 20.0, "d11-20"), (21.0, 30.0, "d21-30"),
        (31.0, 45.0, "d31-45"), (46.0, 90.0, "d46-90"), (91.0, 1e9, "d91+"),
    ];
    let nn = insts.len() as f64;
    let mut inst_by_r = Vec::new();
    let (mut best_r, mut best_inst, mut best_node) = (record[0], -1.0f64, -1.0f64);
    for (ri, &r) in record.iter().enumerate() {
        let (mut ok, mut tot, mut inst_ok) = (0usize, 0usize, 0usize);
        for (ii, inst) in insts.iter().enumerate() {
            let (p, u) = (&d_at[ri][ii], &u_at[ri][ii]);
            let mut all = true;
            for j in 0..t {
                let right = match inst.kind[j] {
                    1 => u[j] <= 0.0 && (p[j] - inst.tgt[j]).abs() < 0.5,
                    2 => u[j] > 0.0,
                    _ => continue,
                };
                ok += right as usize;
                tot += 1;
                all &= right;
            }
            inst_ok += all as usize;
        }
        let iv = inst_ok as f64 / nn;
        let nv = ok as f64 / tot.max(1) as f64;
        inst_by_r.push(format!("\"{r}\": {iv:.4}"));
        if iv > best_inst || (iv == best_inst && nv > best_node) {
            best_r = r;
            best_inst = iv;
            best_node = nv;
        }
    }
    // Detailed breakdown at final round (record.last())
    let li = record.len() - 1;
    let (mut ok, mut tot, mut inst_ok) = (0usize, 0usize, 0usize);
    let mut db = [(0usize, 0usize); 7];
    let mut hb = [(0usize, 0usize); 5];
    let (mut max_pred_r, mut ulogit_sum, mut ulogit_cnt) = (f64::NEG_INFINITY, 0.0f64, 0usize);
    for (ii, inst) in insts.iter().enumerate() {
        let (p, u) = (&d_at[li][ii], &u_at[li][ii]);
        let mut all = true;
        for j in 0..t {
            let right = match inst.kind[j] {
                1 => {
                    if (p[j] as f64) > max_pred_r {
                        max_pred_r = p[j] as f64;
                    }
                    u[j] <= 0.0 && (p[j] - inst.tgt[j]).abs() < 0.5
                }
                2 => {
                    ulogit_sum += u[j] as f64;
                    ulogit_cnt += 1;
                    u[j] > 0.0
                }
                _ => continue,
            };
            let slot = if inst.kind[j] == 2 {
                6
            } else {
                let hslot = BUCKETS.iter().position(|b| inst.hops[j] >= b.0 && inst.hops[j] <= b.1).unwrap();
                hb[hslot].0 += right as usize;
                hb[hslot].1 += 1;
                DB.iter().position(|b| inst.tgt[j] >= b.0 && inst.tgt[j] <= b.1).unwrap()
            };
            db[slot].0 += right as usize;
            db[slot].1 += 1;
            ok += right as usize;
            tot += 1;
            all &= right;
        }
        inst_ok += all as usize;
    }
    let dbs: Vec<String> = db
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1 > 0)
        .map(|(i, c)| format!("\"{}\": {:.4}", if i == 6 { "unreach" } else { DB[i].2 }, c.0 as f64 / c.1 as f64))
        .collect();
    let hbs: Vec<String> = hb
        .iter()
        .enumerate()
        .filter(|(_, c)| c.1 > 0)
        .map(|(i, c)| format!("\"{}\": {:.4}", BUCKETS[i].2, c.0 as f64 / c.1 as f64))
        .collect();
    format!(
        "{{\"node\": {:.4}, \"inst\": {:.4}, \"rmax\": {}, \"best_round\": {best_r}, \"best_inst\": {best_inst:.4}, \"best_node\": {best_node:.4}, \"inst_at_rounds\": {{{}}}, \"by_dist\": {{{}}}, \"by_hops\": {{{}}}, \"max_pred_reach\": {:.2}, \"mean_unreach_logit\": {:.2}}}",
        ok as f64 / tot.max(1) as f64,
        inst_ok as f64 / nn,
        record[li],
        inst_by_r.join(", "),
        dbs.join(", "),
        hbs.join(", "),
        if max_pred_r.is_finite() { max_pred_r } else { 0.0 },
        ulogit_sum / ulogit_cnt.max(1) as f64
    )
}

/// Evaluate `loop` / `loop+role` on all `cpu_sets()` (including `path48`, `n96`, `chain96`, `path96`)
/// via 1-step GPU loop AND verify exact f64 CPU parity + latency on `n12` and `n96`.
fn eval_loop_all(rt: &Runtime, m: &MCfg, params: &[Vec<f64>]) -> Vec<String> {
    let mut cols = Vec::new();
    for (name, t, insts) in cpu_sets() {
        let nn = CPU_SETS.iter().find(|s| s.0 == name).unwrap().1;
        let bsz = if t <= 32 { 64 } else if t <= 64 { 32 } else if t <= 128 { 16 } else { 8 };
        let rmax = (2 * nn + 4).max(64);
        let mut record: Vec<usize> = vec![8, 12, 16, 32, 64];
        if rmax > 64 {
            record.push(rmax);
        }
        let (d_at, u_at) = eval_loop_set_step(rt, m, params, &insts, t, bsz, rmax, &record);
        let summary = loop_score_detail(&insts, &d_at, &u_at, &record, t);
        println!("loop_eval {name} (R={rmax}): {summary}");
        cols.push(format!("\"cpu_{name}\": {summary}"));

        // Host f64 CPU cross-check on n12 (R=16, 64) and exactness + latency on n96 (R=64)
        if name == "n12" {
            let mut worst_d = 0.0f64;
            let mut worst_u = 0.0f64;
            for (ii, inst) in insts.iter().take(16).enumerate() {
                let (cd, cu) = cpu_loop_run(m, params, inst, t, 64, &[16, 64]);
                for (ci, gi) in [(0usize, 2usize), (1, 4)] {
                    for j in 0..t {
                        if inst.kind[j] > 0 {
                            worst_d = worst_d.max((d_at[gi][ii][j] as f64 - cd[ci][j]).abs());
                            worst_u = worst_u.max((u_at[gi][ii][j] as f64 - cu[ci][j]).abs());
                        }
                    }
                }
            }
            let worst = worst_d.max(worst_u);
            println!("loop gpu vs host f64 max abs diff (n12, R=16/64): dist {worst_d:.3e}, ulogit {worst_u:.3e}");
            cols.push(format!("\"gpu_vs_host_max_abs_diff\": {worst:.3e}"));
        }
        if name == "n96" {
            let t0 = Instant::now();
            let mut worst_d = 0.0f64;
            let mut worst_u = 0.0f64;
            let mut cpu_d_64 = Vec::with_capacity(insts.len());
            let mut cpu_u_64 = Vec::with_capacity(insts.len());
            for (ii, inst) in insts.iter().enumerate() {
                let (cd, cu) = cpu_loop_run(m, params, inst, t, 64, &[64]);
                for j in 0..t {
                    if inst.kind[j] > 0 {
                        worst_d = worst_d.max((d_at[4][ii][j] as f64 - cd[0][j]).abs());
                        worst_u = worst_u.max((u_at[4][ii][j] as f64 - cu[0][j]).abs());
                    }
                }
                cpu_d_64.push(cd[0].iter().map(|&v| v as f32).collect());
                cpu_u_64.push(cu[0].iter().map(|&v| v as f32).collect());
            }
            let ms_per_graph = t0.elapsed().as_secs_f64() * 1000.0 / insts.len().max(1) as f64;
            let cpu_n96_s = loop_score_detail(&insts, &[cpu_d_64], &[cpu_u_64], &[64], t);
            let worst = worst_d.max(worst_u);
            println!("cpu_n96 host f64 (R=64, {ms_per_graph:.2} ms/graph, diff dist={worst_d:.3e} u={worst_u:.3e}): {cpu_n96_s}");
            cols.push(format!("\"cpu_n96_host64\": {cpu_n96_s}"));
            cols.push(format!("\"cpu_n96_gpu_vs_host_max_abs_diff\": {worst:.3e}"));
            cols.push(format!("\"cpu_n96_ms_per_graph\": {ms_per_graph:.3}"));
        }
    }
    cols
}

fn params_json(params: &[Vec<f64>]) -> String {
    let rows: Vec<String> = params
        .iter()
        .map(|p| format!("[{}]", p.iter().map(|v| format!("{v:e}")).collect::<Vec<_>>().join(",")))
        .collect();
    format!("[{}]\n", rows.join(",\n"))
}

fn params_load(path: &str) -> Vec<Vec<f64>> {
    let s = std::fs::read_to_string(path).unwrap();
    s.lines()
        .filter(|l| l.len() > 1)
        .map(|l| {
            l.trim_matches(|c| c == '[' || c == ']' || c == ',')
                .split(',')
                .map(|v| v.trim_matches(|c| c == '[' || c == ']').parse::<f64>().unwrap())
                .collect()
        })
        .collect()
}

const RING_NAMES: [&str; 14] =
    ["ids", "type", "weight", "flag", "W_role|Wq", "Mm|Wk", "zb", "wc", "bc", "wb", "bb", "a_out", "wo", "co"];

/// `SETTLE=cpueval SB_LOAD=<params file> LM_TAG=<tag>`: host evaluation of saved max-plus weights.
fn cpueval(m: &MCfg) {
    let path = std::env::var("SB_LOAD").unwrap();
    let params = params_load(&path);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let cols = cpu_eval_all(m, &params);
    let row = format!("{{\"task\": \"sssp\", \"mode\": \"cpueval\", \"tag\": \"{tag}\", \"load\": \"{path}\", {}}}", cols.join(", "));
    std::fs::write(format!("{OUT}/cpueval_{tag}.json"), row + "\n").unwrap();
}

/// CUDA vs the f64 interpreter (loss, predictions, gradients) and gradients
/// vs finite differences, on a tiny config with perturbed weights.
fn check(m: &MCfg) {
    // SB_CHECK_B / SB_CHECK_T / SB_CHECK_N: a larger instance; SB_CHECK_NOFD=1 skips finite differences
    let (b, t): (usize, usize) = (env_or("SB_CHECK_B", 2), env_or("SB_CHECK_T", 12));
    let rs: Vec<usize> = if t > 12 { vec![1, 2, 3, 5, 9, 17] } else { vec![1, 2, 3, 5] };
    let tr = with_adam(build(m, b, t, &rs, true));
    let sg = &tr.sg;
    let mut noise = Rng::new(4242);
    let mut params = m.init();
    for v in params.iter_mut().flatten() {
        *v += 0.2 * noise.normal();
    }
    let mut rng = Rng::new(9);
    let insts: Vec<Inst> = (0..b).map(|_| gen(&mut rng, env_or("SB_CHECK_N", 5), t, 0, 99)).collect();
    let refs: Vec<&Inst> = insts.iter().collect();
    let bt = pack(&refs, b, t);
    let f64s = |v: &[f32]| v.iter().map(|x| *x as f64).collect::<Vec<f64>>();
    let inputs_for = |params: &[Vec<f64>]| {
        let mut set: Vec<(TensorId, Vec<f64>)> =
            sg.params.iter().copied().zip(params.iter().cloned()).collect();
        for (k, f) in sg.fields.iter().enumerate() {
            set.push((*f, f64s(&bt.f[k])));
        }
        set.push((sg.tgt, f64s(&bt.tgt)));
        set.push((sg.mr, f64s(&bt.mr)));
        set.push((sg.mu, f64s(&bt.mu)));
        set.push((sg.pad, f64s(&bt.pad)));
        if let Some(rsel) = sg.rsel {
            // sample 0 stops after rs[1], sample 1 after rs[3]
            let mut v = vec![0.0; b * rs.len()];
            for i in 0..b {
                v[i * rs.len() + (1 + 2 * i) % rs.len()] = 1.0;
            }
            set.push((rsel, v));
        }
        if let Some(tau) = sg.tau {
            set.push((tau, vec![m.tau]));
        }
        set.push((tr.hyper, vec![1.0, 1.0, 0.0]));
        inputs_of(&sg.g, &set)
    };
    let inputs = inputs_for(&params);
    let mut outs = vec![sg.loss];
    outs.extend(&sg.preds);
    outs.extend(&sg.upreds);
    let np = sg.preds.len() + sg.upreds.len();
    outs.extend(&tr.grads);
    let (tot_p, act_p, dead_p) = m.param_counts();
    println!("model {} role={} inj_floor={} params total={tot_p} active={act_p} dead={dead_p}", m.model, m.role, m.inj_floor);
    let got = sg.g.eval(&inputs, &outs);
    println!("interpreter loss {:.9}", got[0][0]);
    let h = 1e-5;
    let mut worst = 0.0f64;
    let nofd = env_or("SB_CHECK_NOFD", 0) == 1;
    for (pi, p) in params.iter().enumerate() {
        let nz = got[1 + np + pi].iter().filter(|v| **v != 0.0).count();
        if nofd {
            println!("  weight {pi:>2} (len {:>5}) nonzero_grad {nz}/{}", p.len(), p.len());
            continue;
        }
        let (mut num, mut den) = (0.0f64, 0.0f64);
        for k in 0..p.len().min(5) {
            let idx = (k * 7919) % p.len();
            let mut pp = params.clone();
            pp[pi][idx] += h;
            let up = sg.g.eval(&inputs_for(&pp), &[sg.loss])[0][0];
            pp[pi][idx] -= 2.0 * h;
            let dn = sg.g.eval(&inputs_for(&pp), &[sg.loss])[0][0];
            let fd = (up - dn) / (2.0 * h);
            let an = got[1 + np + pi][idx];
            num += (fd - an) * (fd - an);
            den += fd * fd;
        }
        let e = num.sqrt() / den.sqrt().max(1e-9);
        worst = worst.max(e);
        println!(
            "  weight {pi:>2} (len {:>5}, nz {nz:>5}) grad vs finite diff rel err {e:.2e} (|fd| {:.2e})",
            p.len(),
            den.sqrt()
        );
    }
    println!("worst gradient rel err vs finite differences {worst:.2e}");
    if std::env::var("LM_NO_CUDA").is_ok() {
        return;
    }
    let rt = cuda();
    let (prog, couts) = compile(&rt, &sg.g, &outs, &sg.boundaries, &inputs);
    prog.run(&rt);
    let c: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(&rt, *o))).collect();
    let wp = (1..1 + np).map(|i| max_abs_diff(&c[i], &got[i])).fold(0.0, f64::max);
    println!(
        "CUDA loss {:.9} (diff {:.2e}); predictions max abs diff {wp:.2e}",
        c[0][0],
        (c[0][0] - got[0][0]).abs()
    );
    let wg = (1 + np..outs.len()).map(|i| rel_err(&c[i], &got[i])).fold(0.0, f64::max);
    println!("CUDA vs interpreter worst gradient rel err {wg:.2e}");
}

pub fn run() {
    let m0 = MCfg::from_env();
    if std::env::var("SETTLE").unwrap() == "check" {
        return check(&m0);
    }
    if std::env::var("SETTLE").unwrap() == "cpueval" {
        return cpueval(&m0);
    }
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 32);
    let lr: f64 = env_or("LM_LR", 0.003);
    let max_hops: usize = env_or("SB_HOPS", 4);
    let (r_lo, r_hi): (usize, usize) = (env_or("SB_RMIN", 4), env_or("SB_RMAX", 10));
    let t_train = 32usize;
    let seeds: Vec<u64> = std::env::var("LM_SEEDS")
        .unwrap_or_else(|_| "1,2,3".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let rs_train: Vec<usize> = (r_lo..=r_hi).collect();
    let rs_eval: Vec<usize> = vec![1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64];
    let looped = m0.ring() || m0.model == "loop";

    let (n_params, active_params, dead_params) = m0.param_counts();
    println!(
        "settle model {} role={} inj_floor={} pool={} params total={n_params} active={active_params} dead={dead_params}",
        m0.model, m0.role, m0.inj_floor, pool()
    );
    let rt = cuda();
    let tr = with_adam(build(&m0, batch, t_train, &rs_train, true));
    let sg = &tr.sg;
    let mut outs = vec![sg.loss];
    outs.extend(tr.states.iter().map(|s| s.p2));
    outs.extend(tr.states.iter().map(|s| s.m2));
    outs.extend(tr.states.iter().map(|s| s.v2));
    outs.extend(&tr.grads);
    let diag = env_or("SB_DIAG", 0) == 1 && m0.ring();
    let diag_steps: [usize; 8] = [0, 20, 50, 100, 200, 400, 800, 1400];
    let set: Vec<(TensorId, Vec<f64>)> = sg.params.iter().copied().zip(m0.init()).collect();
    let inputs = inputs_of(&sg.g, &set);
    let (mut prog, couts) = compile(&rt, &sg.g, &outs, &sg.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&sg.g, t));
    let hyper = input(&prog, tr.hyper);
    let rsel = sg.rsel.map(|t| input(&prog, t));
    let tau_in = sg.tau.map(|t| input(&prog, t));
    let n = tr.states.len();
    let swaps: Vec<(TensorId, TensorId)> = tr
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, s)| [(s.p, couts[1 + i]), (s.m, couts[1 + n + i]), (s.v, couts[1 + 2 * n + i])])
        .map(|(src, new)| (input(&prog, src), new))
        .collect();
    // SB_GFREEZE = N: the gate weights (role/bilinear tables and zb, weights 4..=6) keep their start
    // values for the first N steps (their Adam statistics still accumulate)
    let gfreeze: usize = if m0.ring() { env_or("SB_GFREEZE", 0) } else { 0 };
    let held: Vec<bool> = (0..swaps.len()).map(|k| k % 3 == 0 && (4..=6).contains(&(k / 3))).collect();

    // test sets: (name, nodes, chain, tokens, instances, batch)
    let sets: [(&str, usize, bool, usize, usize, usize); 5] = [
        ("n12", 12, false, 32, 256, 64),
        ("n24", 24, false, 64, 128, 32),
        ("n48", 48, false, 128, 64, 16),
        ("chain24", 24, true, 64, 128, 32),
        ("chain48", 48, true, 128, 64, 16),
    ];
    let tests: Vec<Vec<Inst>> = sets
        .iter()
        .enumerate()
        .map(|(i, &(_, nn, chain, t, k, _))| {
            let mut rng = Rng::new(6000 + i as u64);
            (0..k).map(|_| gen(&mut rng, nn, t, chain as u8, 9999)).collect()
        })
        .collect();

    for &seed in &seeds {
        let mut m = m0.clone();
        m.seed = seed;
        m.spin.seed = seed;
        let init = m.init();
        for (s, p0) in tr.states.iter().zip(&init) {
            let p0: Vec<f32> = p0.iter().map(|&v| v as f32).collect();
            let zero = vec![0.0f32; p0.len()];
            prog.write(&rt, input(&prog, s.p), &p0);
            prog.write(&rt, input(&prog, s.m), &zero);
            prog.write(&rt, input(&prog, s.v), &zero);
        }
        let mut rng = Rng::new(900 + seed);
        let t0 = Instant::now();
        let mut running = 0.0f64;
        let mut last = f64::NAN;
        let log = (steps / 10).max(20);
        let mut sel = vec![0.0f32; batch * rs_train.len()];
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (0.05 + 0.95 * cos) * ((s + 1) as f64 / 100.0).min(1.0);
            let insts: Vec<Inst> = (0..batch)
                .map(|_| {
                    let nn = 6 + pick(&mut rng, 7);
                    gen(&mut rng, nn, t_train, 0, max_hops)
                })
                .collect();
            let refs: Vec<&Inst> = insts.iter().collect();
            let mut bt = pack(&refs, batch, t_train);
            // SB_HWARM = fraction of the run over which the weight of the unreachable hinge ramps 0 -> 1
            let hw: f64 = env_or("SB_HWARM", 0.0);
            if hw > 0.0 {
                let k = ((s as f64 / steps as f64) / hw).min(1.0) as f32;
                bt.mu.iter_mut().for_each(|v| *v *= k);
            }
            write_batch(&rt, &prog, sg, &bt, true);
            if let Some(rsel) = rsel {
                sel.iter_mut().for_each(|v| *v = 0.0);
                for b in 0..batch {
                    sel[b * rs_train.len() + pick(&mut rng, rs_train.len() as u64)] = 1.0;
                }
                prog.write(&rt, rsel, &sel);
            }
            if let Some(tau_in) = tau_in {
                // geometric anneal from SB_TAU to SB_TAU_END
                let tau = m.tau * (m.tau_end / m.tau).powf(s as f64 / steps as f64);
                prog.write(&rt, tau_in, &[tau as f32]);
            }
            let tt = s as i32 + 1;
            prog.write(
                &rt,
                hyper,
                &[(1.0 - beta1.powi(tt)) as f32, (1.0 - beta2.powi(tt)) as f32, lr_t as f32],
            );
            prog.run(&rt);
            if diag && diag_steps.contains(&s) {
                // the weights this step was computed with (not yet swapped), their gradients,
                // the rules they amount to, and where each node's winning path starts
                let params: Vec<Vec<f64>> =
                    tr.states.iter().map(|st| to_f64(&prog.read(&rt, input(&prog, st.p)))).collect();
                let gn: Vec<String> = (0..n)
                    .map(|i| {
                        let g = prog.read(&rt, couts[1 + 3 * n + i]);
                        let l2 = g.iter().map(|v| (*v as f64).powi(2)).sum::<f64>().sqrt();
                        let nz = g.iter().filter(|v| **v != 0.0).count() as f64 / g.len() as f64;
                        format!("\"{}\": [{l2:.3e}, {nz:.3}]", RING_NAMES[i])
                    })
                    .collect();
                let fs = {
                    let mut f = vec![0.0; m.heads];
                    for inst in &insts {
                        let r = cpu_run(&m, &params, inst, t_train, 0.0);
                        for hh in 0..m.heads {
                            f[hh] += r.from_src[hh] / insts.len() as f64;
                        }
                    }
                    f.iter().map(|v| format!("{v:.3}")).collect::<Vec<_>>().join(", ")
                };
                let line = format!(
                    "{{\"seed\": {seed}, \"step\": {s}, \"loss\": {:.5}, \"grad_l2_and_nonzero_share\": {{{}}}, \"from_source_by_head\": [{fs}], \"rules\": {}}}",
                    prog.read(&rt, couts[0])[0],
                    gn.join(", "),
                    rules(&m, &params, &tests[0], 32)
                );
                println!("DIAG {line}");
                use std::io::Write;
                let mut f = std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(format!("{OUT}/diag_{tag}_{seed}.jsonl"))
                    .unwrap();
                writeln!(f, "{line}").unwrap();
            }
            if (s + 1) % 20 == 0 {
                running += prog.read(&rt, couts[0])[0] as f64;
            }
            for (k, &(old, new)) in swaps.iter().enumerate() {
                if s < gfreeze && held[k] {
                    continue;
                }
                prog.swap(old, new);
            }
            if (s + 1) % log == 0 {
                last = running / (log / 20) as f64;
                println!("seed {seed} step {} train_loss {:.5} elapsed {:.0}s", s + 1, last, t0.elapsed().as_secs_f64());
                running = 0.0;
            }
        }
        rt.sync();
        let secs = t0.elapsed().as_secs_f64();
        let params: Vec<Vec<f64>> =
            tr.states.iter().map(|s| to_f64(&prog.read(&rt, input(&prog, s.p)))).collect();
        let mut cols = Vec::new();
        for (i, &(name, _, _, t, _, bsz)) in sets.iter().enumerate() {
            let (preds, upreds) = eval_set(&rt, &m, &params, &tests[i], t, bsz, &rs_eval);
            let sc = score(&tests[i], &preds, upreds.as_deref(), t);
            let per_r: Vec<String> = if looped {
                rs_eval.iter().zip(&sc).map(|(r, s)| format!("\"{r}\": {s}")).collect()
            } else {
                vec![format!("\"fixed\": {}", sc[0])]
            };
            println!("{name}: {}", per_r.join("  "));
            cols.push(format!("\"{name}\": {{{}}}", per_r.join(", ")));
        }
        if m.ring() {
            cols.push(format!("\"rules\": {}", rules(&m, &params, &tests[0], 32)));
        }
        std::fs::write(format!("{OUT}/params_{tag}_{seed}.json"), params_json(&params)).unwrap();
        if m.ring() {
            // (a log-semiring model is read as max-plus here: its τ → 0 limit)
            let mut m = m.clone();
            m.model = "maxplus".into();
            // GPU scan vs host iteration on the first set, after 16 and 64 rounds
            let (gp, _) = eval_set(&rt, &m, &params, &tests[0], 32, 64, &[16, 64]);
            let mut worst = 0.0f64;
            for (i, inst) in tests[0].iter().enumerate() {
                let r = cpu_run(&m, &params, inst, 32, 0.0);
                for (k, pa) in [(0usize, 1usize), (1, 3)] {
                    for j in 0..32 {
                        if inst.kind[j] > 0 {
                            worst = worst.max((gp[k][i][j] as f64 - r.pred_at[pa][j]).abs());
                        }
                    }
                }
            }
            println!("gpu vs host max abs prediction diff (n12, 16 and 64 rounds): {worst:.3e}");
            cols.push(format!("\"gpu_vs_host_max_abs_diff\": {worst:.3e}"));
            cols.extend(cpu_eval_all(&m, &params));
        } else if m.model == "loop" {
            cols.extend(eval_loop_all(&rt, &m, &params));
        }
        if m.model == "log" {
            // the same weights run in the max-plus semiring (the τ → 0 limit, no row scaling)
            let mut mm = m.clone();
            mm.model = "maxplus".into();
            for (i, &(name, _, _, t, _, bsz)) in sets.iter().enumerate() {
                let (preds, upreds) = eval_set(&rt, &mm, &params, &tests[i], t, bsz, &rs_eval);
                let sc = score(&tests[i], &preds, upreds.as_deref(), t);
                let per_r: Vec<String> =
                    rs_eval.iter().zip(&sc).map(|(r, s)| format!("\"{r}\": {s}")).collect();
                println!("as maxplus {name}: {}", per_r.join("  "));
                cols.push(format!("\"mp_{name}\": {{{}}}", per_r.join(", ")));
            }
        }
        let row = format!(
            "{{\"task\": \"sssp\", \"model\": \"{}\", \"role\": {}, \"inj_floor\": {}, \"pool\": {}, \"tag\": \"{tag}\", \"params\": {n_params}, \"active_params\": {active_params}, \"dead_params\": {dead_params}, \"seed\": {seed}, \"steps\": {steps}, \"lr\": {lr}, \"train_rounds\": [{r_lo}, {r_hi}], \"train_loss\": {last:.5}, {}, \"steps_per_second\": {:.1}}}",
            m.model,
            m.role,
            m.inj_floor,
            pool(),
            cols.join(", "),
            steps as f64 / secs
        );
        println!("{row}");
        std::fs::write(format!("{OUT}/settle_{tag}_{seed}.json"), row + "\n").unwrap();
    }
}
