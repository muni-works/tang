//! Multi-Head Relational `CascadePtr` in `tang-compile` TensorGraph IR.
//!
//! Architecture:
//! - 4-layer pre-norm RoPE transformer (`VOCAB=256`, `ROPE_BASE=10000.0`, final `RMSNorm`).
//! - Layers 0, 1, 3: standard RoPE transformer blocks (`H=4` heads, SwiGLU FFN).
//! - Layer 2: **Chunkwise-64 (`B_c=64`) Multi-Head Relational `CascadePtr`**:
//!   1. **3-Bank Cascaded Bierman Associative Memory** (`W_1` Fast + `W_2` Med + `W_3` Slow,
//!      `d_k=32` as `2 × (16×16)` SPD Block-Cholesky/precision blocks, `d_v=64`):
//!      - Pre-chunk effective state `(W_eff)_{c-1} = W_1 + W_2 + W_3` projected via learned
//!        basis probes into `R=32` virtual past-memory KV slots prepended before chunk `c`.
//!      - Strict causality: chunk `c` reads ONLY state from chunks `< c`.
//!      - Post-chunk update: Mahalanobis `z^2` soft residual weight `1 / (1 + z^2 / tau)`,
//!        Kulhavý directional forgetting on SPD precision `Q = P^{-1}` (bounded eigenvalues
//!        in `[0.25, 4.25]` => `P` eigenvalues in `[0.235, 4.0]`, zero windup), exact
//!        Block-Bierman update `ΔW_1 = (1/r) E_c P_new` via SPD Newton-Schulz, and
//!        Benna-Fusi precision-weighted bleed (`Fast -> Med -> Slow`).
//!   2. **Multi-Head Relational `2^K` Pointer Doubling** (`H=4` heads, `K=4` rounds):
//!      - Evolving value `val = W_V_rel s^{(r-1)}` over previous round state `s^{(r-1)}`.
//!      - Joint causal softmax over `R` past-memory slots + `B_c` local causal tokens (`j <= i`).
//!      - Learned `H × H` relational head-composition mixer (`rel_a ∘ rel_b`).
//!      - Rényi-2 entropy + delta-RMS lock-in gate `alpha_r = sigmoid(...)`.
//!      - Annealed tied-embedding Hopfield cleanup `softmax(beta_r · C^T s)`.
//!      - Multi-round shared-head supervision `[0.05, 0.10, 0.25, 0.60]` for `K=4`.
//!
//! Also provides `lm_forward_stream`: an exact chunkwise-64 streaming evaluator with a
//! 128-token rolling KV cache for RoPE layers 0, 1, 3 and persistent 3-bank Bierman state
//! `(W_1, W_2, W_3, Q)` carried across arbitrary lengths (`128`, `512`, `2048`, ...).

use tang::Scalar;
use tang_bench::ir_model::ParamState;
use tang_compile::tensor::{Arg, Form, Monoid, Op, TensorGraph, TensorId, View};
use tang_expr::ExprId;

pub const Q_MIN: f64 = 0.25;
pub const Q_CAP: f64 = 4.0;
pub const N_BLK: usize = 2;

#[derive(Clone, Copy, Debug)]
pub struct ModelCfg {
    pub vocab: usize,
    pub d_model: usize,
    pub layers: usize,
    pub cp_layer: usize,
    pub heads: usize,
    pub ff_rope: usize,
    pub ff_cp: usize,
    pub chunk_size: usize,
    pub d_k: usize,
    pub d_v: usize,
    pub r_slots: usize,
    pub k_rounds: usize,
    pub ns_steps: usize,
    pub rope_base: f64,
    pub pure_rope: bool,
    pub multi_sup: bool,
    pub use_loss_mask: bool,
}

impl ModelCfg {
    /// Full 2.76M parameter parity configuration for enwik8 (`2,757,578` params, -0.16% of 2,761,984).
    pub fn full_enwik8(k_rounds: usize) -> Self {
        Self {
            vocab: 256,
            d_model: 256,
            layers: 4,
            cp_layer: 2,
            heads: 4,
            ff_rope: 512,
            ff_cp: 444, // was 432 with R slots; Fix 3 removed 33,860 slot params and added 24,833 (w_q_mem, w_mem_out, w_write, b_write)
            chunk_size: 64,
            d_k: 32,
            d_v: 64,
            r_slots: 32,
            k_rounds,
            ns_steps: 10,
            rope_base: 10000.0,
            pure_rope: false,
            multi_sup: true,
            use_loss_mask: false,
        }
    }

    /// Compact configuration for fast f64 interpreter parity + finite-diff gradient checks.
    pub fn tiny_selftest() -> Self {
        Self {
            vocab: 32,
            d_model: 32,
            layers: 4,
            cp_layer: 2,
            heads: 4,
            ff_rope: 64,
            ff_cp: 48,
            chunk_size: 16,
            d_k: 8,
            d_v: 16,
            r_slots: 8,
            k_rounds: 4,
            ns_steps: 10,
            rope_base: 10000.0,
            pure_rope: false,
            multi_sup: true,
            use_loss_mask: false,
        }
    }

    /// Embedded Byte-Chain Depth Probe configuration (<= 400 MB VRAM, ~200k matched params).
    pub fn probe(pure_rope: bool, k_rounds: usize) -> Self {
        Self {
            vocab: 256,
            d_model: 64,
            layers: 4,
            cp_layer: 2,
            heads: 4,
            ff_rope: 128,
            ff_cp: 80, // matches pure_rope (~200k params)
            chunk_size: 64,
            d_k: 16,
            d_v: 32,
            r_slots: 16,
            k_rounds,
            ns_steps: 10,
            rope_base: 10000.0,
            pure_rope,
            multi_sup: false, // Fix B: intermediate rounds are not supervised against the final f^d target
            use_loss_mask: true,
        }
    }

    pub fn blk(&self) -> usize {
        assert!(self.d_k % N_BLK == 0, "d_k must be divisible by N_BLK");
        self.d_k / N_BLK
    }

    /// Exact state byte breakdown for the 3-bank Bierman memory (per sequence, f32).
    pub fn state_bytes_breakdown(&self) -> StateBytes {
        let bank_floats = self.d_v * self.d_k;
        let banks_total_floats = 3 * bank_floats;
        let blk = self.blk();
        let prec_floats = N_BLK * blk * blk;
        let total_floats = banks_total_floats + prec_floats;
        StateBytes {
            d_k: self.d_k,
            d_v: self.d_v,
            n_blk: N_BLK,
            blk,
            r_slots: self.r_slots,
            bank_floats,
            banks_total_floats,
            prec_floats,
            total_floats,
            total_bytes_f32: total_floats * 4,
        }
    }

    /// Multi-round supervision weights (sum to 1.0).
    pub fn round_weights(&self) -> Vec<f64> {
        if !self.multi_sup || self.pure_rope || self.k_rounds <= 1 {
            return vec![1.0];
        }
        match self.k_rounds {
            2 => vec![0.20, 0.80],
            3 => vec![0.10, 0.25, 0.65],
            4 => vec![0.05, 0.10, 0.25, 0.60],
            k => {
                let mut w = vec![0.0; k];
                let mut s = 0.0;
                for r in 0..k {
                    w[r] = 2.0f64.powi(r as i32);
                    s += w[r];
                }
                for x in &mut w {
                    *x /= s;
                }
                w
            }
        }
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub struct StateBytes {
    pub d_k: usize,
    pub d_v: usize,
    pub n_blk: usize,
    pub blk: usize,
    pub r_slots: usize,
    pub bank_floats: usize,
    pub banks_total_floats: usize,
    pub prec_floats: usize,
    pub total_floats: usize,
    pub total_bytes_f32: usize,
}

pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
}

pub struct LmGraph {
    pub graph: TensorGraph,
    pub tokens: TensorId,
    pub targets: TensorId,
    pub loss_mask: Option<TensorId>,
    pub params: Vec<TensorId>,
    pub param_specs: Vec<ParamSpec>,
    pub consts: Vec<(TensorId, Vec<f64>)>,
    /// Final logits `[B, T, V]`.
    pub logits: TensorId,
    /// Logits for EVERY round `r = 1..=K` (`round_logits[K-1] == logits`), for causality audit.
    pub round_logits: Vec<TensorId>,
    /// Final NLL `[B, T]` (nats).
    pub nll: TensorId,
    /// Training loss `[1]` (multi-round weighted when enabled).
    pub loss: TensorId,
    /// Final-round loss `[1]` (for clean reporting).
    pub final_loss: TensorId,
    /// Barriers for compiled execution.
    pub boundaries: Vec<TensorId>,
}

pub struct LmTrain {
    pub lm: LmGraph,
    pub grads: Vec<TensorId>,
    pub states: Vec<ParamState>,
    /// `[1 - beta1^t, 1 - beta2^t, lr]`.
    pub hyper: TensorId,
}

impl LmTrain {
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.lm.loss, self.lm.final_loss];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
}

/// Chunkwise-64 streaming evaluation graph with 128-token rolling KV cache for RoPE layers
/// and persistent 3-bank Cascaded Bierman state for Layer 2 (`CascadePtr`).
#[allow(dead_code)]
pub struct StreamGraph {
    pub graph: TensorGraph,
    pub tokens: TensorId,
    pub targets: TensorId,
    /// `[1]`: number of valid past tokens in the 128-slot KV cache (`0, 64, 128`).
    pub valid_len: TensorId,
    /// `[1]`: `0.0` on chunk 0, `1.0` on chunk >= 1.
    pub mem_active: TensorId,
    pub params: Vec<TensorId>,
    pub consts: Vec<(TensorId, Vec<f64>)>,
    /// Per RoPE layer `(k_in, v_in, k_out, v_out)`, each `[B, 128, D]`.
    pub kv_caches: Vec<(TensorId, TensorId, TensorId, TensorId)>,
    /// Persistent 3-bank Bierman state `(w1, w2, w3, q)` in -> out (Some if !pure_rope).
    pub mem_in: Option<[TensorId; 4]>,
    pub mem_out: Option<[TensorId; 4]>,
    pub nll: TensorId,
    pub logits: TensorId,
    pub boundaries: Vec<TensorId>,
}

pub fn input_index(g: &TensorGraph, t: TensorId) -> usize {
    match g.nodes()[t.index()].op {
        Op::Input(k) => k,
        _ => panic!("not an input"),
    }
}

#[derive(Clone, Copy)]
enum Ix {
    D(usize),
    C(i64),
    Flip(usize, i64),
    Shift(usize, i64),
}
use Ix::{Flip, Shift, C, D};

fn arg(src: TensorId, rank: usize, ix: &[Ix]) -> Arg {
    let mut guard = false;
    let forms = ix
        .iter()
        .map(|i| match *i {
            D(d) => Form::unit(rank, d),
            C(c) => Form::constant(rank, c),
            Flip(d, c) => {
                guard = true;
                let mut f = Form::constant(rank, c);
                f.coefs[d] = -1;
                f
            }
            Shift(d, c) => {
                guard = true;
                let mut f = Form::constant(rank, c);
                f.coefs[d] = 1;
                f
            }
        })
        .collect();
    Arg {
        src,
        view: View {
            forms,
            guard,
            gather: None,
        },
    }
}

fn ein(
    g: &mut TensorGraph,
    out: &[usize],
    red: &[usize],
    args: &[(TensorId, &[Ix])],
    f: impl FnOnce(&[ExprId]) -> ExprId,
) -> TensorId {
    let rank = out.len() + red.len();
    let args = args.iter().map(|(t, ix)| arg(*t, rank, ix)).collect();
    let monoid = (!red.is_empty()).then(Monoid::sum);
    g.comp(out, red, args, monoid, |v| vec![f(v)]).unwrap()
}

fn lit(x: f64) -> ExprId {
    ExprId::from_f64(x)
}

fn select(cond: ExprId, a: ExprId, b: ExprId) -> ExprId {
    <ExprId as Scalar>::select(cond, a, b)
}

fn sigmoid_e(x: ExprId) -> ExprId {
    lit(1.0) / (lit(1.0) + (-x).exp())
}

fn softplus_e(x: ExprId) -> ExprId {
    // Exact value & exact derivative sigmoid(x) everywhere (including x = 0) without exp overflow.
    let big = x - lit(15.0);
    let xs_lo = select(big, lit(15.0), x);
    let xs_hi = select(big, x, lit(15.0));
    select(
        big,
        xs_hi + (lit(1.0) + (-xs_hi).exp()).ln(),
        (lit(1.0) + xs_lo.exp()).ln(),
    )
}

fn eye(g: &mut TensorGraph, n: usize) -> TensorId {
    let r = g.iota(&[n, n], 0);
    let c = g.iota(&[n, n], 1);
    g.map(&[r, c], |v| {
        let d = v[0] - v[1];
        select(lit(0.5) - d * d, ExprId::ONE, ExprId::ZERO)
    })
    .unwrap()
}

fn zeros(g: &mut TensorGraph, shape: &[usize]) -> TensorId {
    let z = g.iota(shape, 0);
    g.map(&[z], |_| ExprId::ZERO).unwrap()
}

fn linear_nt(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
    let (xs, ws) = (g.shape(x).to_vec(), g.shape(w).to_vec());
    let out = [xs[0].n(), xs[1].n(), ws[0].n()];
    ein(
        g,
        &out,
        &[ws[1].n()],
        &[(x, &[D(0), D(1), D(3)]), (w, &[D(2), D(3)])],
        |v| v[0] * v[1],
    )
}

fn add_bias(g: &mut TensorGraph, x: TensorId, b: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    ein(g, &s, &[], &[(x, &[D(0), D(1), D(2)]), (b, &[D(2)])], |v| {
        v[0] + v[1]
    })
}

fn rmsnorm(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let ms = ein(g, &s[..2], &s[2..], &[(x, id3)], |v| v[0] * v[0]);
    let dim = s[2] as f64;
    ein(
        g,
        &s,
        &[],
        &[(x, id3), (ms, &[D(0), D(1)]), (w, &[D(2)])],
        |v| v[0] / (v[1] / lit(dim) + lit(1e-6)).sqrt() * v[2],
    )
}

fn givens(
    g: &mut TensorGraph,
    x4: TensorId,
    angle: &[(TensorId, &[Ix])],
    cs: impl FnOnce(&[ExprId]) -> (ExprId, ExprId),
) -> TensorId {
    let s: Vec<usize> = g.shape(x4).iter().map(|d| d.n()).collect();
    let parity = g.iota(&[2], 0);
    let mut args: Vec<(TensorId, &[Ix])> = vec![
        (x4, &[D(0), D(1), D(2), D(3)]),
        (x4, &[D(0), D(1), D(2), Flip(3, 1)]),
        (parity, &[D(3)]),
    ];
    args.extend_from_slice(angle);
    ein(g, &s, &[], &args, |v| {
        let (c, s) = cs(&v[3..]);
        v[0] * c + (lit(2.0) * v[2] - lit(1.0)) * s * v[1]
    })
}

fn apply_rope(
    g: &mut TensorGraph,
    y: TensorId,
    cos: TensorId,
    sin: TensorId,
    pos_offset: i64,
) -> TensorId {
    let s: Vec<usize> = g.shape(y).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let y4 = g.reshape(y, &[b, t, d / 2, 2]).unwrap();
    let tab: &[Ix] = if pos_offset == 0 {
        &[D(1), D(2)]
    } else {
        &[Shift(1, pos_offset), D(2)]
    };
    let rot = givens(g, y4, &[(cos, tab), (sin, tab)], |a| (a[0], a[1]));
    g.reshape(rot, &[b, t, d]).unwrap()
}

fn causal_mask(g: &mut TensorGraph, t: usize) -> TensorId {
    tang_bench::ir_gpu::causal_mask_graph(g, t, t)
}

fn banded_mask(g: &mut TensorGraph, t: usize, w: usize) -> TensorId {
    let i = g.iota(&[t, t], 0);
    let j = g.iota(&[t, t], 1);
    g.map(&[i, j], |v| {
        let above = v[1] - v[0];
        let old = v[0] - v[1] - lit(w as f64 - 0.5);
        select(above, lit(-1e30), select(old, lit(-1e30), ExprId::ZERO))
    })
    .unwrap()
}

fn make_rope_tables(
    t: usize,
    d: usize,
    heads: usize,
    base: f64,
) -> (Vec<f64>, Vec<f64>) {
    let half = d / 2;
    let dh = d / heads;
    let half_h = half / heads;
    let build = |f: fn(f64) -> f64| -> Vec<f64> {
        (0..t * half)
            .map(|j| {
                let (pos, i) = (j / half, (j % half) % half_h);
                f(pos as f64 / base.powf(2.0 * i as f64 / dh as f64))
            })
            .collect()
    };
    (build(f64::cos), build(f64::sin))
}

/// SPD matrix inverse via Gershgorin-scaled Newton-Schulz with implicit differentiation.
/// Input `q`: `[B, N_BLK, blk, blk]` symmetric SPD with eigenvalues in `[Q_MIN, Q_MIN + Q_CAP]`.
fn spd_inv_ns(
    g: &mut TensorGraph,
    q: TensorId,
    ns_steps: usize,
    barriers: &mut Vec<TensorId>,
) -> TensorId {
    let s: Vec<usize> = g.shape(q).iter().map(|d| d.n()).collect();
    let (b, nb, blk) = (s[0], s[1], s[2]);
    let eye_blk = eye(g, blk);
    let qd = g.detach(q).unwrap();
    // Gershgorin upper bound: max_i sum_j |q_{ij}| >= lambda_max(q)
    let row_abs = ein(
        g,
        &[b, nb, blk],
        &[blk],
        &[(qd, &[D(0), D(1), D(2), D(3)])],
        |a| (a[0] * a[0] + lit(1e-12)).sqrt(),
    );
    let gbound = g.reduce(row_abs, 2, Monoid::max()).unwrap(); // [b, nb, 1]
    let mut xinv = ein(
        g,
        &[b, nb, blk, blk],
        &[],
        &[(eye_blk, &[D(2), D(3)]), (gbound, &[D(0), D(1), C(0)])],
        |a| a[0] * lit(1.8) / (a[1] + lit(1e-6)),
    );
    barriers.push(xinv);
    let l: &[Ix] = &[D(0), D(1), D(2), D(4)];
    let r: &[Ix] = &[D(0), D(1), D(4), D(3)];
    for step in 0..=ns_steps {
        let qm = if step == ns_steps { q } else { qd };
        let qx = ein(g, &[b, nb, blk, blk], &[blk], &[(qm, l), (xinv, r)], |a| {
            a[0] * a[1]
        });
        let xqx = ein(g, &[b, nb, blk, blk], &[blk], &[(xinv, l), (qx, r)], |a| {
            a[0] * a[1]
        });
        xinv = g.map(&[xinv, xqx], |a| lit(2.0) * a[0] - a[1]).unwrap();
        barriers.push(xinv);
    }
    xinv
}

fn add_param(
    g: &mut TensorGraph,
    params: &mut Vec<TensorId>,
    specs: &mut Vec<ParamSpec>,
    name: String,
    shape: &[usize],
) -> TensorId {
    let id = g.input(shape);
    params.push(id);
    specs.push(ParamSpec {
        name,
        shape: shape.to_vec(),
    });
    id
}

struct RopeWeights {
    rms1: TensorId,
    wq: TensorId,
    wk: TensorId,
    wv: TensorId,
    wo: TensorId,
    rms2: TensorId,
    w_gate: TensorId,
    b_gate: TensorId,
    w_up: TensorId,
    b_up: TensorId,
    w_down: TensorId,
    b_down: TensorId,
}

fn declare_rope_weights(
    g: &mut TensorGraph,
    params: &mut Vec<TensorId>,
    specs: &mut Vec<ParamSpec>,
    l: usize,
    d: usize,
    ff: usize,
) -> RopeWeights {
    let mut p = |n: &str, s: &[usize]| add_param(g, params, specs, format!("L{l}.{n}"), s);
    RopeWeights {
        rms1: p("rms1", &[d]),
        wq: p("wq", &[d, d]),
        wk: p("wk", &[d, d]),
        wv: p("wv", &[d, d]),
        wo: p("wo", &[d, d]),
        rms2: p("rms2", &[d]),
        w_gate: p("w_gate", &[ff, d]),
        b_gate: p("b_gate", &[ff]),
        w_up: p("w_up", &[ff, d]),
        b_up: p("b_up", &[ff]),
        w_down: p("w_down", &[d, ff]),
        b_down: p("b_down", &[d]),
    }
}

fn swiglu_ffn(
    g: &mut TensorGraph,
    x: TensorId,
    rms2: TensorId,
    w_gate: TensorId,
    b_gate: TensorId,
    w_up: TensorId,
    b_up: TensorId,
    w_down: TensorId,
    b_down: TensorId,
) -> TensorId {
    let h2 = rmsnorm(g, x, rms2);
    let gate0 = linear_nt(g, h2, w_gate);
    let gate = add_bias(g, gate0, b_gate);
    let up0 = linear_nt(g, h2, w_up);
    let up = add_bias(g, up0, b_up);
    let act = g.map(&[gate, up], |a| a[0] * sigmoid_e(a[0]) * a[1]).unwrap();
    let down0 = linear_nt(g, act, w_down);
    let down = add_bias(g, down0, b_down);
    g.map(&[x, down], |a| a[0] + a[1]).unwrap()
}

fn rope_block_full(
    g: &mut TensorGraph,
    x: TensorId,
    w: &RopeWeights,
    cos: TensorId,
    sin: TensorId,
    heads: usize,
    band: usize,
) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let dh = d / heads;
    let h1 = rmsnorm(g, x, w.rms1);
    let q0 = linear_nt(g, h1, w.wq);
    let q = apply_rope(g, q0, cos, sin, 0);
    let k0 = linear_nt(g, h1, w.wk);
    let k = apply_rope(g, k0, cos, sin, 0);
    let v = linear_nt(g, h1, w.wv);
    let hs = [b, t, heads, dh];
    let q4 = g.reshape(q, &hs).unwrap();
    let k4 = g.reshape(k, &hs).unwrap();
    let v4 = g.reshape(v, &hs).unwrap();
    let sp = [b, heads, t, t];
    let scores = ein(
        g,
        &sp,
        &[dh],
        &[
            (q4, &[D(0), D(2), D(1), D(4)]),
            (k4, &[D(0), D(3), D(1), D(4)]),
        ],
        |a| a[0] * a[1],
    );
    let mask = if band > 0 && band < t {
        banded_mask(g, t, band)
    } else {
        causal_mask(g, t)
    };
    let scale = 1.0 / (dh as f64).sqrt();
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let masked = ein(
        g,
        &sp,
        &[],
        &[(scores, id4), (mask, &[D(2), D(3)])],
        |a| a[0] * lit(scale) + a[1],
    );
    let m = g.reduce(masked, 3, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &sp).unwrap();
    let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 3, Monoid::sum()).unwrap();
    let o = ein(
        g,
        &hs,
        &[t],
        &[
            (p, &[D(0), D(2), D(1), D(4)]),
            (v4, &[D(0), D(4), D(2), D(3)]),
        ],
        |a| a[0] * a[1],
    );
    let ctx = ein(
        g,
        &hs,
        &[],
        &[(o, id4), (l, &[D(0), D(2), D(1), C(0)])],
        |a| a[0] / a[1],
    );
    let ctx = g.reshape(ctx, &[b, t, d]).unwrap();
    let attn = linear_nt(g, ctx, w.wo);
    let r1 = g.map(&[x, attn], |a| a[0] + a[1]).unwrap();
    swiglu_ffn(g, r1, w.rms2, w.w_gate, w.b_gate, w.w_up, w.b_up, w.w_down, w.b_down)
}

/// Exact streaming RoPE block for one chunk of `B_c` tokens with a rolling `W = 128` KV cache.
/// `k_cache, v_cache`: `[B, W, D]` holding the last `W` UN-ROTATED keys and values.
/// Returns `(out [B, Bc, D], k_cache_next [B, W, D], v_cache_next [B, W, D])`.
fn rope_block_stream(
    g: &mut TensorGraph,
    x: TensorId,
    w: &RopeWeights,
    cos_192: TensorId,
    sin_192: TensorId,
    heads: usize,
    k_cache: TensorId,
    v_cache: TensorId,
    valid_len: TensorId,
    win_len: usize,
) -> (TensorId, TensorId, TensorId) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, bc, d) = (s[0], s[1], s[2]);
    let dh = d / heads;
    let h1 = rmsnorm(g, x, w.rms1);
    let q_raw = linear_nt(g, h1, w.wq);
    let k_raw = linear_nt(g, h1, w.wk);
    let v_cur = linear_nt(g, h1, w.wv);

    // Positions: cache is 0..win_len, current chunk is win_len..win_len+bc.
    let q_rot = apply_rope(g, q_raw, cos_192, sin_192, win_len as i64);
    let k_cur_rot = apply_rope(g, k_raw, cos_192, sin_192, win_len as i64);
    let k_cache_rot = apply_rope(g, k_cache, cos_192, sin_192, 0);

    let q4 = g.reshape(q_rot, &[b, bc, heads, dh]).unwrap();
    let kc4 = g.reshape(k_cache_rot, &[b, win_len, heads, dh]).unwrap();
    let vc4 = g.reshape(v_cache, &[b, win_len, heads, dh]).unwrap();
    let kl4 = g.reshape(k_cur_rot, &[b, bc, heads, dh]).unwrap();
    let vl4 = g.reshape(v_cur, &[b, bc, heads, dh]).unwrap();

    let scale = 1.0 / (dh as f64).sqrt();
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];

    // Cache scores [B, H, Bc, W]: valid iff c >= (W - valid_len) AND (W + i) - c < W (i.e. c > i)
    let sc_cache = ein(
        g,
        &[b, heads, bc, win_len],
        &[dh],
        &[
            (q4, &[D(0), D(2), D(1), D(4)]),
            (kc4, &[D(0), D(3), D(1), D(4)]),
        ],
        |a| a[0] * a[1],
    );
    let i_idx = g.iota(&[bc, win_len], 0);
    let c_idx = g.iota(&[bc, win_len], 1);
    let sc_cache_m = ein(
        g,
        &[b, heads, bc, win_len],
        &[],
        &[
            (sc_cache, id4),
            (i_idx, &[D(2), D(3)]),
            (c_idx, &[D(2), D(3)]),
            (valid_len, &[C(0)]),
        ],
        |a| {
            // valid iff c >= win_len - valid_len - 0.5 AND c >= i + 0.5
            let in_valid = a[2] - (lit(win_len as f64) - a[3] - lit(0.5));
            let in_band = a[2] - (a[1] + lit(0.5));
            let ok = select(in_valid, in_band, lit(-1.0));
            select(ok, a[0] * lit(scale), lit(-1e30))
        },
    );

    // Local causal scores [B, H, Bc, Bc]
    let sc_loc = ein(
        g,
        &[b, heads, bc, bc],
        &[dh],
        &[
            (q4, &[D(0), D(2), D(1), D(4)]),
            (kl4, &[D(0), D(3), D(1), D(4)]),
        ],
        |a| a[0] * a[1],
    );
    let cmask = causal_mask(g, bc);
    let sc_loc_m = ein(
        g,
        &[b, heads, bc, bc],
        &[],
        &[(sc_loc, id4), (cmask, &[D(2), D(3)])],
        |a| a[0] * lit(scale) + a[1],
    );

    // Joint softmax over [cache (W), local (Bc)]
    let m_c = g.reduce(sc_cache_m, 3, Monoid::max()).unwrap(); // [B, H, Bc, 1]
    let m_l = g.reduce(sc_loc_m, 3, Monoid::max()).unwrap(); // [B, H, Bc, 1]
    let m = g.map(&[m_c, m_l], |a| select(a[0] - a[1], a[0], a[1])).unwrap();
    let p_c = ein(
        g,
        &[b, heads, bc, win_len],
        &[],
        &[(sc_cache_m, id4), (m, &[D(0), D(1), D(2), C(0)])],
        |a| (a[0] - a[1]).exp(),
    );
    let p_l = ein(
        g,
        &[b, heads, bc, bc],
        &[],
        &[(sc_loc_m, id4), (m, &[D(0), D(1), D(2), C(0)])],
        |a| (a[0] - a[1]).exp(),
    );
    let l_c = g.reduce(p_c, 3, Monoid::sum()).unwrap();
    let l_l = g.reduce(p_l, 3, Monoid::sum()).unwrap();
    let z = g.map(&[l_c, l_l], |a| a[0] + a[1]).unwrap();
    let o_c = ein(
        g,
        &[b, bc, heads, dh],
        &[win_len],
        &[
            (p_c, &[D(0), D(2), D(1), D(4)]),
            (vc4, &[D(0), D(4), D(2), D(3)]),
        ],
        |a| a[0] * a[1],
    );
    let o_l = ein(
        g,
        &[b, bc, heads, dh],
        &[bc],
        &[
            (p_l, &[D(0), D(2), D(1), D(4)]),
            (vl4, &[D(0), D(4), D(2), D(3)]),
        ],
        |a| a[0] * a[1],
    );
    let ctx = ein(
        g,
        &[b, bc, heads, dh],
        &[],
        &[(o_c, id4), (o_l, id4), (z, &[D(0), D(2), D(1), C(0)])],
        |a| (a[0] + a[1]) / a[2],
    );
    let ctx = g.reshape(ctx, &[b, bc, d]).unwrap();
    let attn = linear_nt(g, ctx, w.wo);
    let r1 = g.map(&[x, attn], |a| a[0] + a[1]).unwrap();
    let out = swiglu_ffn(g, r1, w.rms2, w.w_gate, w.b_gate, w.w_up, w.b_up, w.w_down, w.b_down);

    // Shift rolling KV cache left by `bc`: new[0..W-bc] = old[bc..W], new[W-bc..W] = cur[0..bc]
    let keep = win_len - bc;
    let t_iota = g.iota(&[win_len], 0);
    let shift_cache = |g: &mut TensorGraph, old: TensorId, cur: TensorId| -> TensorId {
        // Guarded shifted views: old[t + bc] for t < keep, cur[t - keep] for t >= keep
        ein(
            g,
            &[b, win_len, d],
            &[],
            &[
                (old, &[D(0), Shift(1, bc as i64), D(2)]),
                (cur, &[D(0), Shift(1, -(keep as i64)), D(2)]),
                (t_iota, &[D(1)]),
            ],
            |a| select(lit(keep as f64 - 0.5) - a[2], a[0], a[1]),
        )
    };
    let k_next = shift_cache(g, k_cache, k_raw);
    let v_next = shift_cache(g, v_cache, v_cur);
    (out, k_next, v_next)
}

struct CascadePtrWeights {
    // 3-bank Cascaded Bierman memory
    rms_mem: TensorId,
    w_mk: TensorId,
    w_mv: TensorId,
    w_q_mem: TensorId,   // [dk, D] per-round memory query
    w_mem_out: TensorId, // [D, dv] memory read-out
    w_write: TensorId,   // [D] learned write gate
    b_write: TensorId,   // [1]
    // [tau_raw, r_raw, lambda_raw, g12_raw, g23_raw, r1_raw, r2_raw, r3_raw]; after Fixes 1-2 tau_raw, r2_raw, r3_raw are unused
    mem_scalars: TensorId,
    // Multi-Head Relational 2^K Pointer Doubling
    rms_rel: TensorId,
    w_q_rel: TensorId,
    w_k_rel: TensorId,
    w_v_rel: TensorId,
    w_o_rel: TensorId,
    m_rel: TensorId, // [H, H]
    w_gate_u: TensorId,
    w_gate_ev: TensorId, // [2]: (w_ent, w_var)
    b_round: TensorId,   // [K]
    log_beta: TensorId,  // [K]
    clean_raw: TensorId, // [K]
    // SwiGLU FFN
    rms2: TensorId,
    w_gate: TensorId,
    b_gate: TensorId,
    w_up: TensorId,
    b_up: TensorId,
    w_down: TensorId,
    b_down: TensorId,
}

fn declare_cp_weights(
    g: &mut TensorGraph,
    params: &mut Vec<TensorId>,
    specs: &mut Vec<ParamSpec>,
    l: usize,
    cfg: &ModelCfg,
) -> CascadePtrWeights {
    let (d, h, dk, dv, k, ff) = (
        cfg.d_model,
        cfg.heads,
        cfg.d_k,
        cfg.d_v,
        cfg.k_rounds,
        cfg.ff_cp,
    );
    let mut p = |n: &str, s: &[usize]| add_param(g, params, specs, format!("L{l}.{n}"), s);
    CascadePtrWeights {
        rms_mem: p("rms_mem", &[d]),
        w_mk: p("w_mk", &[dk, d]),
        w_mv: p("w_mv", &[dv, d]),
        w_q_mem: p("w_q_mem", &[dk, d]),
        w_mem_out: p("w_mem_out", &[d, dv]),
        w_write: p("w_write", &[d]),
        b_write: p("b_write", &[1]),
        mem_scalars: p("mem_scalars", &[8]),
        rms_rel: p("rms_rel", &[d]),
        w_q_rel: p("w_q_rel", &[d, d]),
        w_k_rel: p("w_k_rel", &[d, d]),
        w_v_rel: p("w_v_rel", &[d, d]),
        w_o_rel: p("w_o_rel", &[d, d]),
        m_rel: p("m_rel", &[h, h]),
        w_gate_u: p("w_gate_u", &[d]),
        w_gate_ev: p("w_gate_ev", &[2]),
        b_round: p("b_round", &[k]),
        log_beta: p("log_beta", &[k]),
        clean_raw: p("clean_raw", &[k]),
        rms2: p("rms2", &[d]),
        w_gate: p("w_gate", &[ff, d]),
        b_gate: p("b_gate", &[ff]),
        w_up: p("w_up", &[ff, d]),
        b_up: p("b_up", &[ff]),
        w_down: p("w_down", &[d, ff]),
        b_down: p("b_down", &[d]),
    }
}

/// Process ONE chunk `x_chunk [B, Bc, D]` through `CascadePtr`:
/// - Reads pre-chunk state `(w1, w2, w3, q_prec)` into `R` virtual past-memory KV slots.
/// - Runs `K` strictly causal pointer-doubling rounds (`s^{(1)}..s^{(K)}`).
/// - Updates `(w1, w2, w3, q_prec)` using post-doubling `s^{(K)}` (strictly causal: for chunks `> c`).
/// - Applies SwiGLU FFN to `s^{(K)}` to produce chunk output `[B, Bc, D]`.
///
/// Returns `(out_chunk, round_states[0..K], [w1_next, w2_next, w3_next, q_next])`.
fn cascade_ptr_chunk(
    g: &mut TensorGraph,
    x_chunk: TensorId,
    w: &CascadePtrWeights,
    cfg: &ModelCfg,
    cos_chunk: TensorId,
    sin_chunk: TensorId,
    c_hat: TensorId, // normalized tied embedding codebook [V, D]
    mem_state: [TensorId; 4], // [w1, w2, w3, q_prec]
    mem_active_static: Option<bool>,
    mem_active_tensor: Option<TensorId>, // [1] scalar (>0.5 active) for streaming graph
    update_mem: bool,
    barriers: &mut Vec<TensorId>,
) -> (TensorId, Vec<TensorId>, [TensorId; 4]) {
    let s: Vec<usize> = g.shape(x_chunk).iter().map(|d| d.n()).collect();
    let (b, bc, d) = (s[0], s[1], s[2]);
    let (h, dk, dv, k_rounds) = (cfg.heads, cfg.d_k, cfg.d_v, cfg.k_rounds);
    let dh = d / h;
    let blk = cfg.blk();
    let [w1, w2, w3, q_prec] = mem_state;

    // 1. Pre-chunk effective state W_eff = W_1 + W_2 + W_3 [B, dv, dk]
    let w_eff = g.map(&[w1, w2, w3], |a| a[0] + a[1] + a[2]).unwrap();
    // Fix 3 (2026-12-27): no R-slot bottleneck. Every round reads W_eff directly with a bounded query from its evolved state.
    let mem_on = mem_active_static.unwrap_or(true);

    let cmask = causal_mask(g, bc);
    let scale = 1.0 / (dh as f64).sqrt();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];

    // 2. Multi-Head Relational 2^K Pointer Doubling (K strictly causal rounds)
    // Fix A (2026-12-27, coordinator audit vs settle's ptr_DO): keys stay FIXED to the round-0 input h_0 = x_chunk, so a token
    // keeps its address while its state moves toward f(token); only Q and V evolve with s^{(r-1)} (f -> f o f doubling).
    let u0 = rmsnorm(g, x_chunk, w.rms_rel);
    let k_loc0 = linear_nt(g, u0, w.w_k_rel);
    let k_loc = apply_rope(g, k_loc0, cos_chunk, sin_chunk, 0);
    let kl4 = g.reshape(k_loc, &[b, bc, h, dh]).unwrap();
    let mut state = x_chunk;
    let mut round_states = Vec::with_capacity(k_rounds);
    for r in 0..k_rounds {
        let u = rmsnorm(g, state, w.rms_rel);
        // Evolving Q, V from s^{(r-1)}; K fixed (above)
        let q_loc0 = linear_nt(g, u, w.w_q_rel);
        let q_loc = apply_rope(g, q_loc0, cos_chunk, sin_chunk, 0);
        let v_loc = linear_nt(g, u, w.w_v_rel);
        let q4 = g.reshape(q_loc, &[b, bc, h, dh]).unwrap();
        let vl4 = g.reshape(v_loc, &[b, bc, h, dh]).unwrap();

        // Local causal attention scores [B, H, Bc, Bc]
        let sc_loc = ein(
            g,
            &[b, h, bc, bc],
            &[dh],
            &[
                (q4, &[D(0), D(2), D(1), D(4)]),
                (kl4, &[D(0), D(3), D(1), D(4)]),
            ],
            |a| a[0] * a[1],
        );
        let sc_loc_m = ein(
            g,
            &[b, h, bc, bc],
            &[],
            &[(sc_loc, id4), (cmask, &[D(2), D(3)])],
            |a| a[0] * lit(scale) + a[1],
        );

        // Local causal softmax over the current chunk (memory enters through the W_eff read below)
        let (attn_h, renyi_ent) = {
            let m = g.reduce(sc_loc_m, 3, Monoid::max()).unwrap();
            let p_loc = ein(
                g,
                &[b, h, bc, bc],
                &[],
                &[(sc_loc_m, id4), (m, &[D(0), D(1), D(2), C(0)])],
                |a| (a[0] - a[1]).exp(),
            );
            let z = g.reduce(p_loc, 3, Monoid::sum()).unwrap();
            let o_loc = ein(
                g,
                &[b, bc, h, dh],
                &[bc],
                &[
                    (p_loc, &[D(0), D(2), D(1), D(4)]),
                    (vl4, &[D(0), D(4), D(2), D(3)]),
                ],
                |a| a[0] * a[1],
            );
            let attn_h = ein(
                g,
                &[b, bc, h, dh],
                &[],
                &[(o_loc, id4), (z, &[D(0), D(2), D(1), C(0)])],
                |a| a[0] / a[1],
            );
            let p2_loc = ein(g, &[b, h, bc], &[bc], &[(p_loc, id4)], |a| a[0] * a[0]);
            let h2_per_head = ein(
                g,
                &[b, h, bc],
                &[],
                &[(p2_loc, id3), (z, &[D(0), D(1), D(2), C(0)])],
                |a| -(a[0] / (a[1] * a[1] + lit(1e-12)) + lit(1e-6)).ln(),
            );
            let ent = ein(
                g,
                &[b, bc],
                &[h],
                &[(h2_per_head, &[D(0), D(2), D(1)])],
                |a| a[0] * lit(1.0 / h as f64),
            );
            (attn_h, ent)
        };

        // Learned H × H relational head-composition mixer (rel_a ∘ rel_b)
        let mixed_h = ein(
            g,
            &[b, bc, h, dh],
            &[h],
            &[
                (w.m_rel, &[D(2), D(4)]),
                (attn_h, &[D(0), D(1), D(4), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let mixed_flat = g.reshape(mixed_h, &[b, bc, d]).unwrap();
        let delta_attn = linear_nt(g, mixed_flat, w.w_o_rel);
        // Direct W_eff read: q_mem = bounded(W_q_mem u), y_mem = W_eff q_mem [B, Bc, dv], projected by W_mem_out to [B, Bc, D].
        // Chunk 0 (static) skips it; the streaming graph masks it with mem_active (exact 0.0 contribution when inactive).
        let delta_r = if mem_on {
            let q_raw = linear_nt(g, u, w.w_q_mem); // [B, Bc, dk]
            let q_sq = ein(g, &[b, bc], &[dk], &[(q_raw, id3)], |a| a[0] * a[0]);
            let q_mem = ein(
                g,
                &[b, bc, dk],
                &[],
                &[(q_raw, id3), (q_sq, &[D(0), D(1)])],
                |a| a[0] / (a[1] + lit(1.0)).sqrt(),
            );
            let y_mem = ein(
                g,
                &[b, bc, dv],
                &[dk],
                &[(w_eff, &[D(0), D(2), D(3)]), (q_mem, &[D(0), D(1), D(3)])],
                |a| a[0] * a[1],
            );
            let mem_o = linear_nt(g, y_mem, w.w_mem_out); // [B, Bc, D]
            if let Some(active_t) = mem_active_tensor {
                ein(
                    g,
                    &[b, bc, d],
                    &[],
                    &[(delta_attn, id3), (mem_o, id3), (active_t, &[C(0)])],
                    |a| select(a[2] - lit(0.5), a[0] + a[1], a[0]),
                )
            } else {
                g.map(&[delta_attn, mem_o], |a| a[0] + a[1]).unwrap()
            }
        } else {
            delta_attn
        };

        // Variance / entropy lock-in gate alpha_r = sigmoid(w_ent*ent + w_var*rms(delta) + w_u·u + b_round[r])
        let delta_sq = ein(g, &[b, bc], &[d], &[(delta_r, id3)], |a| a[0] * a[0]);
        let gate_u = ein(
            g,
            &[b, bc],
            &[d],
            &[(u, id3), (w.w_gate_u, &[D(2)])],
            |a| a[0] * a[1],
        );
        let alpha_r = ein(
            g,
            &[b, bc],
            &[],
            &[
                (renyi_ent, &[D(0), D(1)]),
                (delta_sq, &[D(0), D(1)]),
                (gate_u, &[D(0), D(1)]),
                (w.w_gate_ev, &[C(0)]),
                (w.w_gate_ev, &[C(1)]),
                (w.b_round, &[C(r as i64)]),
            ],
            |a| {
                let var_d = (a[1] / lit(d as f64) + lit(1e-6)).sqrt();
                sigmoid_e(a[3] * a[0] + a[4] * var_d + a[2] + a[5])
            },
        );
        let s_cand = ein(
            g,
            &[b, bc, d],
            &[],
            &[(state, id3), (delta_r, id3), (alpha_r, &[D(0), D(1)])],
            |a| a[0] + a[2] * a[1],
        );

        // Annealed tied-embedding Hopfield cleanup: softmax(beta_r * C_hat^T s_hat)
        let s_norm_sq = ein(g, &[b, bc], &[d], &[(s_cand, id3)], |a| a[0] * a[0]);
        let s_hat = ein(
            g,
            &[b, bc, d],
            &[],
            &[(s_cand, id3), (s_norm_sq, &[D(0), D(1)])],
            |a| a[0] / (a[1] + lit(1e-6)).sqrt(),
        );
        let sim = linear_nt(g, s_hat, c_hat); // [B, Bc, V]
        let sim_scaled = ein(
            g,
            &[b, bc, cfg.vocab],
            &[],
            &[(sim, id3), (w.log_beta, &[C(r as i64)])],
            |a| a[0] * softplus_e(a[1]),
        );
        let m_sim = g.reduce(sim_scaled, 2, Monoid::max()).unwrap();
        let p_sim = ein(
            g,
            &[b, bc, cfg.vocab],
            &[],
            &[(sim_scaled, id3), (m_sim, &[D(0), D(1), C(0)])],
            |a| (a[0] - a[1]).exp(),
        );
        let z_sim = g.reduce(p_sim, 2, Monoid::sum()).unwrap();
        let p_norm = ein(
            g,
            &[b, bc, cfg.vocab],
            &[],
            &[(p_sim, id3), (z_sim, &[D(0), D(1), C(0)])],
            |a| a[0] / a[1],
        );
        // c_snap [B, Bc, D] = p_norm @ c_hat
        let c_snap = ein(
            g,
            &[b, bc, d],
            &[cfg.vocab],
            &[(p_norm, &[D(0), D(1), D(3)]), (c_hat, &[D(3), D(2)])],
            |a| a[0] * a[1],
        );
        // Norm-preserving Hopfield cleanup blend
        state = ein(
            g,
            &[b, bc, d],
            &[],
            &[
                (s_cand, id3),
                (c_snap, id3),
                (s_norm_sq, &[D(0), D(1)]),
                (w.clean_raw, &[C(r as i64)]),
            ],
            |a| {
                let eta = sigmoid_e(a[3]);
                let norm = (a[2] + lit(1e-6)).sqrt();
                (lit(1.0) - eta) * a[0] + eta * norm * a[1]
            },
        );
        barriers.push(state);
        round_states.push(state);
    }

    // 3. Post-chunk 3-Bank Cascaded Bierman Update (for chunk c+1; strictly causal)
    let next_state = if update_mem {
        let hm = rmsnorm(g, state, w.rms_mem);
        let k_raw = linear_nt(g, hm, w.w_mk); // [B, Bc, dk]
        let k_sq = ein(g, &[b, bc], &[dk], &[(k_raw, id3)], |a| a[0] * a[0]);
        // Smooth bounded key: ||k_t||^2 < 1 always
        let k_t = ein(
            g,
            &[b, bc, dk],
            &[],
            &[(k_raw, id3), (k_sq, &[D(0), D(1)])],
            |a| a[0] / (a[1] + lit(1.0)).sqrt(),
        );
        let v_t = linear_nt(g, hm, w.w_mv); // [B, Bc, dv]

        // Pre-chunk prediction & residual e_t = v_t - W_eff k_t [B, Bc, dv]
        let pred = ein(
            g,
            &[b, bc, dv],
            &[dk],
            &[(w_eff, &[D(0), D(2), D(3)]), (k_t, &[D(0), D(1), D(3)])],
            |a| a[0] * a[1],
        );
        let e_t = g.map(&[v_t, pred], |a| a[0] - a[1]).unwrap();
        let k_blk = g.reshape(k_t, &[b, bc, N_BLK, blk]).unwrap();
        // (Fix 2 removed the z^2 weight, so the innovation variance k^T P_prev k and P_prev = Q^-1 are no longer computed.)

        // Fix 2 (2026-12-27): learned content write gate w_t = sigmoid(w_write . hm + b_write) (replaces 1/(1+z^2/tau),
        // which shrank writes of novel facts). Init w_write = 0, b_write = 0 -> w_t = 0.5.
        let w_lin = ein(g, &[b, bc], &[d], &[(hm, id3), (w.w_write, &[D(2)])], |a| a[0] * a[1]);
        let w_t = ein(
            g,
            &[b, bc],
            &[],
            &[(w_lin, &[D(0), D(1)]), (w.b_write, &[C(0)])],
            |a| sigmoid_e(a[0] + a[1]),
        );
        barriers.push(w_t);

        // Block Gram G_c [B, N_BLK, blk, blk] = sum_t w_t k_t k_t^T
        let g_c = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[bc],
            &[
                (w_t, &[D(0), D(4)]),
                (k_blk, &[D(0), D(4), D(1), D(2)]),
                (k_blk, &[D(0), D(4), D(1), D(3)]),
            ],
            |a| a[0] * a[1] * a[2],
        );
        // Weighted residual outer product E_c [B, dv, dk] = sum_t w_t e_t k_t^T
        let e_c = ein(
            g,
            &[b, dv, dk],
            &[bc],
            &[
                (w_t, &[D(0), D(3)]),
                (e_t, &[D(0), D(3), D(1)]),
                (k_t, &[D(0), D(3), D(2)]),
            ],
            |a| a[0] * a[1] * a[2],
        );

        // Kulhavý directional forgetting on SPD precision Q:
        // F_c = I - (1 - lambda) * (G_c / sqrt(||G_c||_F^2 + 1)), Q_forget = F_c Q F_c
        let g_fro = ein(g, &[b, N_BLK], &[blk, blk], &[(g_c, id4)], |a| a[0] * a[0]);
        let eye_blk = eye(g, blk);
        let f_c = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[],
            &[
                (eye_blk, &[D(2), D(3)]),
                (g_c, id4),
                (g_fro, &[D(0), D(1)]),
                (w.mem_scalars, &[C(2)]), // lambda_raw
            ],
            |a| {
                let lam = lit(0.5) + lit(0.499) * sigmoid_e(a[3]);
                a[0] - (lit(1.0) - lam) * a[1] / (a[2] + lit(1.0)).sqrt()
            },
        );
        let fq = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[blk],
            &[
                (f_c, &[D(0), D(1), D(2), D(4)]),
                (q_prec, &[D(0), D(1), D(4), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let q_forget = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[blk],
            &[
                (fq, &[D(0), D(1), D(2), D(4)]),
                (f_c, &[D(0), D(1), D(4), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let q_raw = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[],
            &[
                (q_forget, id4),
                (g_c, id4),
                (w.mem_scalars, &[C(1)]), // r_raw
            ],
            |a| {
                let r_noise = softplus_e(a[2]) + lit(1.0);
                a[0] + a[1] / r_noise
            },
        );
        // Symmetrize and bound eigenvalues strictly in [Q_MIN, Q_MIN + Q_CAP] => D(P) in [0.235, 4.0]
        let q_sym = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[],
            &[(q_raw, id4), (q_raw, &[D(0), D(1), D(3), D(2)])],
            |a| lit(0.5) * (a[0] + a[1]),
        );
        let q_fro = ein(g, &[b, N_BLK], &[blk, blk], &[(q_sym, id4)], |a| a[0] * a[0]);
        let q_next = ein(
            g,
            &[b, N_BLK, blk, blk],
            &[],
            &[
                (q_sym, id4),
                (q_fro, &[D(0), D(1)]),
                (eye_blk, &[D(2), D(3)]),
            ],
            |a| {
                let f = (a[1] + lit(1e-12)).sqrt();
                let sc = select(f - lit(Q_CAP), lit(Q_CAP) / f, ExprId::ONE);
                lit(Q_MIN) * a[2] + sc * a[0]
            },
        );
        barriers.push(q_next);

        // Exact Block-Bierman posterior update: W_1' = W_1 + (1 / r_noise) E_c P_next
        let p_next = spd_inv_ns(g, q_next, cfg.ns_steps, barriers);
        let e_c_blk = g.reshape(e_c, &[b, dv, N_BLK, blk]).unwrap();
        let ep_blk = ein(
            g,
            &[b, dv, N_BLK, blk],
            &[blk],
            &[
                (e_c_blk, &[D(0), D(1), D(2), D(4)]),
                (p_next, &[D(0), D(2), D(4), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let ep = g.reshape(ep_blk, &[b, dv, dk]).unwrap();
        let w1_upd = ein(
            g,
            &[b, dv, dk],
            &[],
            &[(w1, id3), (ep, id3), (w.mem_scalars, &[C(1)])],
            |a| {
                let r_noise = softplus_e(a[2]) + lit(1.0);
                a[0] + a[1] / r_noise
            },
        );

        // Benna-Fusi precision-weighted 3-bank bleed: Fast (W_1) -> Med (W_2) -> Slow (W_3)
        // Extract precision diagonal diag(Q_next) [B, N_BLK, blk] -> [B, dk]
        // (uses distinct coordinates + eye_blk multiply so reverse-mode AD is exact)
        let diag_q_blk = ein(
            g,
            &[b, N_BLK, blk],
            &[blk],
            &[
                (q_next, &[D(0), D(1), D(2), D(3)]),
                (eye_blk, &[D(2), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let diag_q = g.reshape(diag_q_blk, &[b, dk]).unwrap();

        let w1_next = ein(
            g,
            &[b, dv, dk],
            &[],
            &[
                (w1_upd, id3),
                (diag_q, &[D(0), D(2)]),
                (w.mem_scalars, &[C(3)]), // g12_raw
                (w.mem_scalars, &[C(5)]), // r1_raw
            ],
            |a| {
                let cert = a[1] / (a[1] + lit(1.0));
                let g12 = lit(0.5) * sigmoid_e(a[2]) * cert;
                let rho1 = sigmoid_e(a[3]);
                rho1 * a[0] * (lit(1.0) - g12)
            },
        );
        let w2_next = ein(
            g,
            &[b, dv, dk],
            &[],
            &[
                (w2, id3),
                (w1_upd, id3),
                (diag_q, &[D(0), D(2)]),
                (w.mem_scalars, &[C(3)]), // g12_raw
                (w.mem_scalars, &[C(4)]), // g23_raw
                (w.mem_scalars, &[C(6)]), // r2_raw
            ],
            |a| {
                let cert = a[2] / (a[2] + lit(1.0));
                let g12 = lit(0.5) * sigmoid_e(a[3]) * cert;
                let g23 = lit(0.2) * sigmoid_e(a[4]) * cert;
                // Fix 1: lossless Med bank (no rho2 scalar decay; what leaves W_2 goes to W_3)
                let _ = a[5];
                a[0] * (lit(1.0) - g23) + g12 * a[1]
            },
        );
        let w3_next = ein(
            g,
            &[b, dv, dk],
            &[],
            &[
                (w3, id3),
                (w2, id3),
                (diag_q, &[D(0), D(2)]),
                (w.mem_scalars, &[C(4)]), // g23_raw
                (w.mem_scalars, &[C(7)]), // r3_raw
            ],
            |a| {
                let cert = a[2] / (a[2] + lit(1.0));
                let g23 = lit(0.2) * sigmoid_e(a[3]) * cert;
                // Fix 1: lossless Slow bank (no rho3 isotropic decay; forgetting is only Kulhavy-directional via Q)
                let _ = a[4];
                a[0] + g23 * a[1]
            },
        );
        barriers.push(w1_next);
        barriers.push(w2_next);
        barriers.push(w3_next);
        [w1_next, w2_next, w3_next, q_next]
    } else {
        [w1, w2, w3, q_prec]
    };

    // 4. Layer 2 SwiGLU FFN on final round state s^{(K)}
    let out_chunk = swiglu_ffn(
        g, state, w.rms2, w.w_gate, w.b_gate, w.w_up, w.b_up, w.w_down, w.b_down,
    );
    barriers.push(out_chunk);
    (out_chunk, round_states, next_state)
}

fn cross_entropy_nll(
    g: &mut TensorGraph,
    logits: TensorId,
    targets: TensorId,
    b: usize,
    t: usize,
    vocab: usize,
) -> TensorId {
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id2: &[Ix] = &[D(0), D(1)];
    let top: &[Ix] = &[D(0), D(1), C(0)];
    let m = g.reduce(logits, 2, Monoid::max()).unwrap();
    let e = ein(
        g,
        &[b, t, vocab],
        &[],
        &[(logits, id3), (m, top)],
        |a| (a[0] - a[1]).exp(),
    );
    let sum = ein(g, &[b, t], &[vocab], &[(e, id3)], |a| a[0]);
    let class = g.iota(&[vocab], 0);
    let picked = ein(
        g,
        &[b, t],
        &[vocab],
        &[(logits, id3), (targets, id2), (class, &[D(2)])],
        |a| {
            let off = a[2] - a[1];
            select(lit(0.5) - off * off, a[0], ExprId::ZERO)
        },
    );
    ein(
        g,
        &[b, t],
        &[],
        &[(m, top), (sum, id2), (picked, id2)],
        |a| a[0] + a[1].ln() - a[2],
    )
}

fn reduce_nll_loss(
    g: &mut TensorGraph,
    nll: TensorId,
    loss_mask: Option<TensorId>,
    b: usize,
    t: usize,
) -> TensorId {
    match loss_mask {
        None => ein(g, &[1], &[b, t], &[(nll, &[D(1), D(2)])], |a| {
            a[0] / lit(t as f64)
        }),
        Some(mask) => {
            let num = ein(
                g,
                &[1],
                &[b, t],
                &[(nll, &[D(1), D(2)]), (mask, &[D(1), D(2)])],
                |a| a[0] * a[1],
            );
            let den = ein(g, &[1], &[b, t], &[(mask, &[D(1), D(2)])], |a| a[0]);
            g.map(&[num, den], |a| a[0] * lit(b as f64) / (a[1] + lit(1e-6)))
                .unwrap()
        }
    }
}

/// Reassemble `chunks: Vec<TensorId>` (each `[B, Bc, D]`) into `[B, C*Bc, D]`.
fn reassemble_chunks(
    g: &mut TensorGraph,
    chunks: &[TensorId],
    b: usize,
    bc: usize,
    d: usize,
) -> TensorId {
    let n_c = chunks.len();
    if n_c == 1 {
        return chunks[0];
    }
    if n_c == 2 {
        let ci = g.iota(&[2], 0);
        let cat = ein(
            g,
            &[b, 2, bc, d],
            &[],
            &[
                (chunks[0], &[D(0), D(2), D(3)]),
                (chunks[1], &[D(0), D(2), D(3)]),
                (ci, &[D(1)]),
            ],
            |a| select(lit(0.5) - a[2], a[0], a[1]),
        );
        return g.reshape(cat, &[b, 2 * bc, d]).unwrap();
    }
    let ci = g.iota(&[n_c], 0);
    let mut acc: Option<TensorId> = None;
    for (c, &ch) in chunks.iter().enumerate() {
        let cf = c as f64;
        let sel = ein(
            g,
            &[b, n_c, bc, d],
            &[],
            &[(ch, &[D(0), D(2), D(3)]), (ci, &[D(1)])],
            |a| {
                let off = a[1] - lit(cf);
                select(lit(0.25) - off * off, a[0], ExprId::ZERO)
            },
        );
        acc = Some(match acc {
            None => sel,
            Some(prev) => g.map(&[prev, sel], |a| a[0] + a[1]).unwrap(),
        });
    }
    g.reshape(acc.unwrap(), &[b, n_c * bc, d]).unwrap()
}

/// Build the full-window forward graph (`seq` must be a multiple of `cfg.chunk_size`).
pub fn lm_forward(cfg: &ModelCfg, batch: usize, seq: usize, band: usize) -> LmGraph {
    assert!(
        seq % cfg.chunk_size == 0,
        "seq ({seq}) must be divisible by chunk_size ({})",
        cfg.chunk_size
    );
    let (b, t, d, v) = (batch, seq, cfg.d_model, cfg.vocab);
    let bc = cfg.chunk_size;
    let n_chunks = t / bc;

    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let loss_mask = cfg.use_loss_mask.then(|| g.input(&[b, t]));

    let mut params = Vec::new();
    let mut specs = Vec::new();
    let mut consts = Vec::new();
    let mut boundaries = Vec::new();

    let emb = add_param(&mut g, &mut params, &mut specs, "embedding".into(), &[v, d]);
    let mut h = g.gather(emb, 0, tokens, false).unwrap();

    // Normalized tied embedding codebook for Hopfield cleanup [V, D]
    let emb_sq = ein(&mut g, &[v], &[d], &[(emb, &[D(0), D(1)])], |a| a[0] * a[0]);
    let c_hat = ein(
        &mut g,
        &[v, d],
        &[],
        &[(emb, &[D(0), D(1)]), (emb_sq, &[D(0)])],
        |a| a[0] / (a[1] + lit(1e-6)).sqrt(),
    );
    boundaries.push(c_hat);

    // RoPE tables for full sequence [t, d/2] (and chunk [bc, d/2] shares first bc rows via prefix!)
    let half = d / 2;
    let (cos_v, sin_v) = make_rope_tables(t, d, cfg.heads, cfg.rope_base);
    let cos = g.input(&[t, half]);
    let sin = g.input(&[t, half]);
    consts.push((cos, cos_v));
    consts.push((sin, sin_v));

    let (cos_c, sin_c) = if t == bc {
        (cos, sin)
    } else {
        let (cv, sv) = make_rope_tables(bc, d, cfg.heads, cfg.rope_base);
        let cc = g.input(&[bc, half]);
        let sc = g.input(&[bc, half]);
        consts.push((cc, cv));
        consts.push((sc, sv));
        (cc, sc)
    };

    let mut cp_round_states: Option<Vec<TensorId>> = None;

    for l in 0..cfg.layers {
        if !cfg.pure_rope && l == cfg.cp_layer {
            let cw = declare_cp_weights(&mut g, &mut params, &mut specs, l, cfg);
            let h4 = g.reshape(h, &[b, n_chunks, bc, d]).unwrap();

            // Initial 3-bank state: W_1 = W_2 = W_3 = 0, Q_0 = I (precision = 1.0 * I)
            let w_zero = zeros(&mut g, &[b, cfg.d_v, cfg.d_k]);
            let blk = cfg.blk();
            let eye_blk = eye(&mut g, blk);
            let q_init = ein(
                &mut g,
                &[b, N_BLK, blk, blk],
                &[],
                &[(eye_blk, &[D(2), D(3)])],
                |a| a[0],
            );
            let mut mem_state = [w_zero, w_zero, w_zero, q_init];

            let mut out_chunks = Vec::with_capacity(n_chunks);
            let mut per_round_chunks: Vec<Vec<TensorId>> =
                (0..cfg.k_rounds).map(|_| Vec::with_capacity(n_chunks)).collect();

            for c in 0..n_chunks {
                let x_c = ein(
                    &mut g,
                    &[b, bc, d],
                    &[],
                    &[(h4, &[D(0), C(c as i64), D(1), D(2)])],
                    |a| a[0],
                );
                let update_mem = c + 1 < n_chunks;
                let (out_c, r_states, next_mem) = cascade_ptr_chunk(
                    &mut g,
                    x_c,
                    &cw,
                    cfg,
                    cos_c,
                    sin_c,
                    c_hat,
                    mem_state,
                    Some(c > 0),
                    None,
                    update_mem,
                    &mut boundaries,
                );
                out_chunks.push(out_c);
                for (r, rs) in r_states.into_iter().enumerate() {
                    per_round_chunks[r].push(rs);
                }
                mem_state = next_mem;
            }

            h = reassemble_chunks(&mut g, &out_chunks, b, bc, d);
            boundaries.push(h);

            let assembled_rounds: Vec<TensorId> = per_round_chunks
                .iter()
                .map(|rc| reassemble_chunks(&mut g, rc, b, bc, d))
                .collect();
            cp_round_states = Some(assembled_rounds);
        } else {
            let rw = declare_rope_weights(&mut g, &mut params, &mut specs, l, d, cfg.ff_rope);
            h = rope_block_full(&mut g, h, &rw, cos, sin, cfg.heads, band);
            boundaries.push(h);
        }
    }

    let final_norm_w = add_param(&mut g, &mut params, &mut specs, "final_norm".into(), &[d]);
    let w_head = add_param(&mut g, &mut params, &mut specs, "head_w".into(), &[v, d]);
    let b_head = add_param(&mut g, &mut params, &mut specs, "head_b".into(), &[v]);

    let head_logits = |g: &mut TensorGraph, x: TensorId| -> TensorId {
        let xn = rmsnorm(g, x, final_norm_w);
        let lg = linear_nt(g, xn, w_head);
        add_bias(g, lg, b_head)
    };

    let logits = head_logits(&mut g, h);
    let nll = cross_entropy_nll(&mut g, logits, targets, b, t, v);
    let final_loss = reduce_nll_loss(&mut g, nll, loss_mask, b, t);

    let mut round_logits = Vec::new();
    let loss = if let Some(r_states) = cp_round_states {
        let rweights = cfg.round_weights();
        let k = r_states.len();
        let w_final = if rweights.len() == k { rweights[k - 1] } else { 1.0 }; // multi_sup off -> [1.0]
        let mut total_loss = g.map(&[final_loss], |a| a[0] * lit(w_final)).unwrap();
        for r in 0..k - 1 {
            let lr = head_logits(&mut g, r_states[r]);
            round_logits.push(lr);
            if cfg.multi_sup && rweights[r] > 0.0 {
                let nll_r = cross_entropy_nll(&mut g, lr, targets, b, t, v);
                let loss_r = reduce_nll_loss(&mut g, nll_r, loss_mask, b, t);
                let wr = rweights[r];
                total_loss = g
                    .map(&[total_loss, loss_r], |a| a[0] + lit(wr) * a[1])
                    .unwrap();
            }
        }
        round_logits.push(logits);
        total_loss
    } else {
        round_logits.push(logits);
        final_loss
    };

    LmGraph {
        graph: g,
        tokens,
        targets,
        loss_mask,
        params,
        param_specs: specs,
        consts,
        logits,
        round_logits,
        nll,
        loss,
        final_loss,
        boundaries,
    }
}

/// Forward + exact reverse-mode AD + Adam step as one TensorGraph.
pub fn lm_train(
    cfg: &ModelCfg,
    batch: usize,
    seq: usize,
    beta1: f64,
    beta2: f64,
    eps: f64,
) -> LmTrain {
    let mut lm = lm_forward(cfg, batch, seq, 0);
    let g = &mut lm.graph;
    let wrt: Vec<TensorId> = lm.params.iter().chain(&lm.boundaries).copied().collect();
    let mut grads = g.backward(lm.loss, &wrt).unwrap();
    let dboundaries = grads.split_off(lm.params.len());
    lm.boundaries.extend(dboundaries);

    let g = &mut lm.graph;
    let moments: Vec<(TensorId, TensorId)> = lm
        .params
        .iter()
        .map(|&w| {
            let s = g.shape(w).to_vec();
            (g.input(&s), g.input(&s))
        })
        .collect();
    let hyper = g.input(&[3]);
    let mut states = Vec::new();
    for ((&p, &gr), &(m, v)) in lm.params.iter().zip(&grads).zip(&moments) {
        let shape: Vec<usize> = g.shape(p).iter().map(|d| d.n()).collect();
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let m2 = g
            .map(&[m, gr], |x| x[0] * lit(beta1) + x[1] * lit(1.0 - beta1))
            .unwrap();
        let v2 = g
            .map(&[v, gr], |x| {
                x[0] * lit(beta2) + x[1] * x[1] * lit(1.0 - beta2)
            })
            .unwrap();
        let p2 = ein(
            g,
            &shape,
            &[],
            &[
                (p, &id),
                (m2, &id),
                (v2, &id),
                (hyper, &[C(0)]),
                (hyper, &[C(1)]),
                (hyper, &[C(2)]),
            ],
            |x| x[0] - x[5] * (x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(eps)),
        );
        states.push(ParamState {
            p,
            m,
            v,
            p2,
            m2,
            v2,
        });
    }
    LmTrain {
        lm,
        grads,
        states,
        hyper,
    }
}

/// Chunkwise-64 streaming evaluation graph (`win_len = 128` sliding RoPE KV cache for layers 0,1,3,
/// persistent 3-bank Bierman state `(W_1, W_2, W_3, Q)` carried across arbitrary lengths).
pub fn lm_forward_stream(cfg: &ModelCfg, batch: usize, win_len: usize) -> StreamGraph {
    let (b, bc, d, v) = (batch, cfg.chunk_size, cfg.d_model, cfg.vocab);
    assert!(win_len >= bc && win_len % bc == 0);
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, bc]);
    let targets = g.input(&[b, bc]);
    let valid_len = g.input(&[1]);
    let mem_active = g.input(&[1]);

    let mut params = Vec::new();
    let mut specs = Vec::new();
    let mut consts = Vec::new();
    let mut boundaries = Vec::new();
    let mut kv_caches = Vec::new();
    let mut mem_in = None;
    let mut mem_out = None;

    let emb = add_param(&mut g, &mut params, &mut specs, "embedding".into(), &[v, d]);
    let mut h = g.gather(emb, 0, tokens, false).unwrap();

    let emb_sq = ein(&mut g, &[v], &[d], &[(emb, &[D(0), D(1)])], |a| a[0] * a[0]);
    let c_hat = ein(
        &mut g,
        &[v, d],
        &[],
        &[(emb, &[D(0), D(1)]), (emb_sq, &[D(0)])],
        |a| a[0] / (a[1] + lit(1e-6)).sqrt(),
    );
    boundaries.push(c_hat);

    let half = d / 2;
    let (cos_w_v, sin_w_v) = make_rope_tables(win_len + bc, d, cfg.heads, cfg.rope_base);
    let cos_w = g.input(&[win_len + bc, half]);
    let sin_w = g.input(&[win_len + bc, half]);
    consts.push((cos_w, cos_w_v));
    consts.push((sin_w, sin_w_v));

    let (cos_c_v, sin_c_v) = make_rope_tables(bc, d, cfg.heads, cfg.rope_base);
    let cos_c = g.input(&[bc, half]);
    let sin_c = g.input(&[bc, half]);
    consts.push((cos_c, cos_c_v));
    consts.push((sin_c, sin_c_v));

    for l in 0..cfg.layers {
        if !cfg.pure_rope && l == cfg.cp_layer {
            let cw = declare_cp_weights(&mut g, &mut params, &mut specs, l, cfg);
            let blk = cfg.blk();
            let w1_i = g.input(&[b, cfg.d_v, cfg.d_k]);
            let w2_i = g.input(&[b, cfg.d_v, cfg.d_k]);
            let w3_i = g.input(&[b, cfg.d_v, cfg.d_k]);
            let q_i = g.input(&[b, N_BLK, blk, blk]);
            let state_in = [w1_i, w2_i, w3_i, q_i];
            let (out_c, _r_states, state_out) = cascade_ptr_chunk(
                &mut g,
                h,
                &cw,
                cfg,
                cos_c,
                sin_c,
                c_hat,
                state_in,
                None,
                Some(mem_active),
                true,
                &mut boundaries,
            );
            h = out_c;
            mem_in = Some(state_in);
            mem_out = Some(state_out);
        } else {
            let rw = declare_rope_weights(&mut g, &mut params, &mut specs, l, d, cfg.ff_rope);
            let k_in = g.input(&[b, win_len, d]);
            let v_in = g.input(&[b, win_len, d]);
            let (out, k_out, v_out) = rope_block_stream(
                &mut g,
                h,
                &rw,
                cos_w,
                sin_w,
                cfg.heads,
                k_in,
                v_in,
                valid_len,
                win_len,
            );
            h = out;
            boundaries.push(h);
            boundaries.push(k_out);
            boundaries.push(v_out);
            kv_caches.push((k_in, v_in, k_out, v_out));
        }
    }

    let final_norm_w = add_param(&mut g, &mut params, &mut specs, "final_norm".into(), &[d]);
    let w_head = add_param(&mut g, &mut params, &mut specs, "head_w".into(), &[v, d]);
    let b_head = add_param(&mut g, &mut params, &mut specs, "head_b".into(), &[v]);

    let hn = rmsnorm(&mut g, h, final_norm_w);
    let lg = linear_nt(&mut g, hn, w_head);
    let logits = add_bias(&mut g, lg, b_head);
    let nll = cross_entropy_nll(&mut g, logits, targets, b, bc, v);

    StreamGraph {
        graph: g,
        tokens,
        targets,
        valid_len,
        mem_active,
        params,
        consts,
        kv_caches,
        mem_in,
        mem_out,
        nll,
        logits,
        boundaries,
    }
}
