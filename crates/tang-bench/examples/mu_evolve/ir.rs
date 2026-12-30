//! Backbone benchmark tensor-IR graphs:
//! - Tied embeddings `[vocab, d]` + final `RMSNorm(d)` (no linear biases)
//! - Deep-and-thin `n_q_heads : n_kv_heads` GQA (`head_dim = d / n_q_heads`)
//! - Optional `QK-Norm` (`RMSNorm(head_dim)` on Q and K before RoPE)
//! - Optional `Value Residual` (`v0` skip from Layer 0 with learned scalar `λ_l`)
//! - Optional head-specific sigmoid `Gated Attention` (`y_h *= sigmoid(W_G h1)_h`)
//! - Optional `BlockAttnRes` (Moonshot / Kimi depth-wise block attention residuals)
//! - Intra-document cross-EOT (`31984`) attention & target loss masking
//! - In-graph `NorMuon` (Nesterov 0.95 -> 5-step Polar Switch `PS2-55` or Polar Express `PE5`
//!   -> neuron-wise `β2=0.95` norm-preserving rescale -> `0.2 * sqrt(max(r,c))`
//!   -> Cautious Weight Decay) + decoupled `AdamW` for tied `emb` and 1D params
//! - Both single-graph (`lm_train_step`) and gradient-accumulation (`lm_micro_grad` + `lm_opt_step`)

use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, Op, TensorGraph, TensorId, View};
use tang_expr::ExprId;

pub const EOT: usize = 31984;
pub const ROPE_BASE_DEFAULT: f64 = 10000.0;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OptKind {
    AdamW,
    NorMuon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrthKind {
    /// Polar Switch PS2-55 (2 outer x 5 inner polynomial circuit, 14 matmuls).
    Ps255,
    /// Polar Express 5-step minimax quintic Newton-Schulz (safety factor 1.01, 15 matmuls).
    Pe5,
}

#[derive(Clone, Debug)]
pub struct BackboneCfg {
    pub vocab: usize,
    pub d_model: usize,
    pub layers: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub ffh: usize,
    pub seq: usize,
    pub batch: usize,
    pub rope_base: f64,
    pub eot: Option<usize>,
    pub qk_norm: bool,
    pub val_res: bool,
    pub gated_attn: bool,
    /// Number of BlockAttnRes depth blocks (`0` disables BlockAttnRes; must divide `layers`).
    pub attn_res_blocks: usize,
    /// Boundary-only BlockAttnRes (B4s): depth softmax only at block starts and before the head;
    /// plain residuals inside a block. Same `ar_blocks` (block deltas) as full BlockAttnRes.
    pub ar_sparse: bool,
    /// Also register BlockAttnRes mix outputs (and B4s's residual h) as materialization barriers (speed only).
    pub ar_barriers: bool,
    /// mu_evolve: eval graph (delta input, correct + ebar outputs) instead of the weighted train loss.
    pub eval_mode: bool,
}

impl BackboneCfg {
    pub fn head_dim(&self) -> usize {
        assert_eq!(self.d_model % self.n_q_heads, 0, "d_model must divide n_q_heads");
        assert_eq!(self.n_q_heads % self.n_kv_heads, 0, "n_q_heads must divide n_kv_heads");
        self.d_model / self.n_q_heads
    }
}

#[derive(Clone, Debug)]
pub struct ParamMeta {
    pub name: String,
    pub shape: Vec<usize>,
    /// True for 2D internal matrices (`wq, wk, wv, wo, wg, w_gate, w_up, w_down`).
    /// These receive weight decay in AdamW and use NorMuon when `OptKind::NorMuon`.
    pub is_matrix_2d: bool,
    /// True for residual output projections (`wo`, `w_down`) scaled by `1 / sqrt(2*L)`.
    pub is_resid_out: bool,
}

pub struct LmGraph {
    pub graph: TensorGraph,
    pub tokens: TensorId,
    pub targets: TensorId,
    pub params: Vec<TensorId>,
    pub metas: Vec<ParamMeta>,
    pub consts: Vec<(TensorId, Vec<f64>)>,
    pub h0_detached: TensorId,
    #[allow(dead_code)]
    pub hidden: TensorId,
    pub logits: TensorId,
    pub nll: TensorId,
    /// `[1]`: mean next-token NLL (nats/token) over non-EOT positions across the batch.
    pub loss: TensorId,
    pub boundaries: Vec<TensorId>,
    /// eval mode: `[b, t, d]` delta added to the head input; `[b, t]` 0/1 argmax-correct; `[b, t, d]` E^T p.
    pub delta: Option<TensorId>,
    pub correct: Option<TensorId>,
    pub ebar: Option<TensorId>,
    /// train mode: `[b, t]` CE weights, `[b, t, d]` hidden target, `[b, t]` hidden-MSE weights.
    pub ce_w: Option<TensorId>,
    pub hid_tgt: Option<TensorId>,
    pub hid_w: Option<TensorId>,
    pub hid_wb: Option<TensorId>,
}

/// One trained parameter and its optimizer state before/after an update step.
/// Note: for `NorMuon`, `m` has shape `[r, c]` (Nesterov momentum) and `v` has shape `[r]`
/// (neuron-wise second moment); for `AdamW`, both `m` and `v` have the same shape as `p`.
#[derive(Clone, Copy, Debug)]
pub struct OptParamState {
    pub p: TensorId,
    pub m: TensorId,
    pub v: TensorId,
    pub p2: TensorId,
    pub m2: TensorId,
    pub v2: TensorId,
}

/// Single-graph forward + backward + clip + optimizer step.
pub struct LmTrainStep {
    pub lm: LmGraph,
    pub grads: Vec<TensorId>,
    pub states: Vec<OptParamState>,
    /// `[1 - b1^t, 1 - b2^t, lr, clip, wd, adam_lr]`.
    pub hyper: TensorId,
    pub mean_loss: TensorId,
    pub grad_sq: TensorId,
    pub clip_scale: TensorId,
    pub update_sq: TensorId,
    pub param_sq: TensorId,
}

impl LmTrainStep {
    pub const N_DIAG: usize = 5;
    /// `[mean_loss, grad_sq, clip_scale, update_sq, param_sq, p2..., m2..., v2...]`.
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![
            self.mean_loss,
            self.grad_sq,
            self.clip_scale,
            self.update_sq,
            self.param_sq,
        ];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
}

/// Micro-batch forward + backward + gradient accumulation:
/// `acc_out[i] = keep * acc_in[i] + inv_k * grad[i]`, with `hyper = [keep, inv_k]`.
pub struct LmMicroGrad {
    pub lm: LmGraph,
    pub acc_in: Vec<TensorId>,
    pub acc_out: Vec<TensorId>,
    pub hyper: TensorId,
    pub mean_loss: TensorId,
}

impl LmMicroGrad {
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.mean_loss];
        o.extend_from_slice(&self.acc_out);
        o
    }
}

/// Optimizer-only step (global-norm clip + AdamW or NorMuon+AdamW).
pub struct LmOptStep {
    pub graph: TensorGraph,
    pub grads: Vec<TensorId>,
    pub states: Vec<OptParamState>,
    pub m_shapes: Vec<Vec<usize>>,
    pub v_shapes: Vec<Vec<usize>>,
    /// `[1 - b1^t, 1 - b2^t, lr, clip, wd, adam_lr]`.
    pub hyper: TensorId,
    pub grad_sq: TensorId,
    pub clip_scale: TensorId,
    pub update_sq: TensorId,
    pub param_sq: TensorId,
    pub barriers: Vec<TensorId>,
}

impl LmOptStep {
    pub const N_DIAG: usize = 4;
    /// `[grad_sq, clip_scale, update_sq, param_sq, p2..., m2..., v2...]`.
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.grad_sq, self.clip_scale, self.update_sq, self.param_sq];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
}

pub fn input_index(g: &TensorGraph, t: TensorId) -> usize {
    match g.nodes()[t.index()].op {
        Op::Input(k) => k,
        _ => panic!("not an input"),
    }
}

// ─── Primitives ─────────────────────────────────────────────────────────────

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
                let mut f = Form::unit(rank, d);
                f.offset = c;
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

fn sigmoid_expr(x: ExprId) -> ExprId {
    lit(1.0) / (lit(1.0) + (-x).exp())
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

/// `x @ w^T`: `x [b, t, in]`, `w [out, in]` -> `[b, t, out]`.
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

/// 3D RMSNorm with learned gain `w [d]`, eps `1e-6`.
fn rmsnorm3(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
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

/// 3D unit RMSNorm (no learned gain), used inside BlockAttnRes key scoring.
fn rmsnorm3_unit(g: &mut TensorGraph, x: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let ms = ein(g, &s[..2], &s[2..], &[(x, id3)], |v| v[0] * v[0]);
    let dim = s[2] as f64;
    ein(
        g,
        &s,
        &[],
        &[(x, id3), (ms, &[D(0), D(1)])],
        |v| v[0] / (v[1] / lit(dim) + lit(1e-6)).sqrt(),
    )
}

/// 4D RMSNorm over last dim `hd` with learned gain `w [hd]`, eps `1e-6` (for QK-Norm).
fn rmsnorm4(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let ms = ein(g, &s[..3], &s[3..], &[(x, id4)], |v| v[0] * v[0]);
    let dim = s[3] as f64;
    ein(
        g,
        &s,
        &[],
        &[(x, id4), (ms, &[D(0), D(1), D(2)]), (w, &[D(3)])],
        |v| v[0] / (v[1] / lit(dim) + lit(1e-6)).sqrt() * v[2],
    )
}

/// Apply RoPE to `y4 [b, t, h, hd]` using `cos, sin [t, hd/2]`.
fn apply_rope4(
    g: &mut TensorGraph,
    y4: TensorId,
    cos: TensorId,
    sin: TensorId,
) -> TensorId {
    let s: Vec<usize> = g.shape(y4).iter().map(|d| d.n()).collect();
    let (b, t, h, hd) = (s[0], s[1], s[2], s[3]);
    let half = hd / 2;
    let y5 = g.reshape(y4, &[b, t, h, half, 2]).unwrap();
    let parity = g.iota(&[2], 0);
    let r5 = ein(
        g,
        &[b, t, h, half, 2],
        &[],
        &[
            (y5, &[D(0), D(1), D(2), D(3), D(4)]),
            (y5, &[D(0), D(1), D(2), D(3), Flip(4, 1)]),
            (parity, &[D(4)]),
            (cos, &[D(1), D(3)]),
            (sin, &[D(1), D(3)]),
        ],
        |v| v[0] * v[3] + (lit(2.0) * v[2] - lit(1.0)) * v[4] * v[1],
    );
    g.reshape(r5, &[b, t, h, hd]).unwrap()
}

/// Depth-wise BlockAttnRes over `sources` (`M >= 2` tensors of shape `[b, t, d]`):
/// `score_m[b, t] = <w_ar, RMSNorm(v_m[b, t])>`,
/// `alpha = softmax(score)`, `out = sum_m alpha_m * v_m`.
fn block_attn_res(g: &mut TensorGraph, sources: &[TensorId], w_ar: TensorId) -> TensorId {
    let m = sources.len();
    assert!(m >= 2, "block_attn_res requires >= 2 sources");
    let s: Vec<usize> = g.shape(sources[0]).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let mut scores = Vec::with_capacity(m);
    for &src in sources {
        let kn = rmsnorm3_unit(g, src);
        let sc = ein(
            g,
            &[b, t],
            &[d],
            &[(kn, &[D(0), D(1), D(2)]), (w_ar, &[D(2)])],
            |v| v[0] * v[1],
        );
        scores.push(sc);
    }
    let mut mx = scores[0];
    for &sc in &scores[1..] {
        mx = g
            .map(&[mx, sc], |v| select(v[0] - v[1], v[0], v[1]))
            .unwrap();
    }
    let mut exps = Vec::with_capacity(m);
    for &sc in &scores {
        exps.push(g.map(&[sc, mx], |v| (v[0] - v[1]).exp()).unwrap());
    }
    let mut denom = exps[0];
    for &e in &exps[1..] {
        denom = g.map(&[denom, e], |v| v[0] + v[1]).unwrap();
    }
    let mut out: Option<TensorId> = None;
    for i in 0..m {
        let term = ein(
            g,
            &[b, t, d],
            &[],
            &[
                (sources[i], &[D(0), D(1), D(2)]),
                (exps[i], &[D(0), D(1)]),
                (denom, &[D(0), D(1)]),
            ],
            |v| v[0] * (v[1] / v[2]),
        );
        out = Some(match out {
            None => term,
            Some(acc) => g.map(&[acc, term], |v| v[0] + v[1]).unwrap(),
        });
    }
    out.unwrap()
}

fn doc_term(seg_i: ExprId, seg_j: ExprId) -> ExprId {
    select(seg_j - seg_i + lit(0.5), ExprId::ZERO, lit(-1e30))
}

fn sum_sq(g: &mut TensorGraph, x: TensorId) -> TensorId {
    let shape: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let id: Vec<Ix> = (1..=shape.len()).map(D).collect();
    ein(g, &[1], &shape, &[(x, &id)], |a| a[0] * a[0])
}

fn add_all(g: &mut TensorGraph, xs: &[TensorId]) -> TensorId {
    let mut acc = xs[0];
    for &x in &xs[1..] {
        acc = g.map(&[acc, x], |a| a[0] + a[1]).unwrap();
    }
    acc
}

// ─── Forward Graph ──────────────────────────────────────────────────────────

pub fn lm_forward(cfg: &BackboneCfg) -> LmGraph {
    let (b, t, d, vocab) = (cfg.batch, cfg.seq, cfg.d_model, cfg.vocab);
    let hq = cfg.n_q_heads;
    let hkv = cfg.n_kv_heads;
    let hd = cfg.head_dim();
    let group = hq / hkv;
    let kv_dim = hkv * hd;
    let ff = cfg.ffh;
    if cfg.attn_res_blocks > 0 {
        assert_eq!(
            cfg.layers % cfg.attn_res_blocks,
            0,
            "attn_res_blocks ({}) must divide layers ({})",
            cfg.attn_res_blocks,
            cfg.layers
        );
    }

    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);

    let mut params = Vec::new();
    let mut metas = Vec::new();
    let mut add_param = |g: &mut TensorGraph,
                         name: String,
                         shape: &[usize],
                         is_matrix_2d: bool,
                         is_resid_out: bool|
     -> TensorId {
        let id = g.input(shape);
        params.push(id);
        metas.push(ParamMeta {
            name,
            shape: shape.to_vec(),
            is_matrix_2d,
            is_resid_out,
        });
        id
    };

    // Tied embedding [vocab, d] (AdamW, wd = 0.0)
    let emb = add_param(&mut g, "emb".into(), &[vocab, d], false, false);
    let h0_raw = g.gather(emb, 0, tokens, false).unwrap();
    // Detach gather boundary so backward uses fast Tensor-Core onehot^T @ dh0
    // while tied logits still accumulate demb_head directly into grads[emb].
    let h0_detached = g.detach(h0_raw).unwrap();

    // Intra-document EOT mask (same exact semantics as examples/lm/ir.rs)
    let (seg_opt, loss_mask) = if let Some(eot) = cfg.eot {
        let is_eot = g
            .map(&[tokens], move |a| {
                let off = a[0] - lit(eot as f64);
                select(lit(0.25) - off * off, ExprId::ONE, ExprId::ZERO)
            })
            .unwrap();
        let pos = g.iota(&[t], 0);
        let start = ein(
            &mut g,
            &[b, t],
            &[],
            &[(is_eot, &[D(0), Shift(1, -1)]), (pos, &[D(1)])],
            |a| select(lit(0.5) - a[1], ExprId::ONE, a[0]),
        );
        let seg = ein(
            &mut g,
            &[b, t],
            &[t],
            &[(start, &[D(0), D(2)]), (pos, &[D(1)]), (pos, &[D(2)])],
            |a| select(a[1] - a[2] + lit(0.5), a[0], ExprId::ZERO),
        );
        let lm_mask = g.map(&[is_eot], |a| ExprId::ONE - a[0]).unwrap();
        (Some(seg), Some(lm_mask))
    } else {
        (None, None)
    };

    // RoPE cos/sin tables [t, hd/2]
    let half = hd / 2;
    let cos = g.input(&[t, half]);
    let sin = g.input(&[t, half]);
    let make_table = |f: fn(f64) -> f64| -> Vec<f64> {
        (0..t * half)
            .map(|j| {
                let (pos, i) = (j / half, j % half);
                f(pos as f64 / cfg.rope_base.powf(2.0 * i as f64 / hd as f64))
            })
            .collect()
    };
    let consts = vec![(cos, make_table(f64::cos)), (sin, make_table(f64::sin))];
    let mask = tang_bench::ir_gpu::causal_mask_graph(&mut g, t, t);
    let scale = 1.0 / (hd as f64).sqrt();

    let mut boundaries = Vec::new();
    let mut h = h0_detached;
    let mut v0: Option<TensorId> = None;

    // BlockAttnRes state
    let use_ar = cfg.attn_res_blocks > 0;
    let layers_per_blk = if use_ar {
        cfg.layers / cfg.attn_res_blocks
    } else {
        0
    };
    let mut ar_blocks: Vec<TensorId> = if use_ar { vec![h0_detached] } else { Vec::new() };
    let mut ar_partial: Option<TensorId> = None;

    for l in 0..cfg.layers {
        // Attention sublayer input
        let x_attn = if use_ar && cfg.ar_sparse {
            // B4s: mix the completed blocks only at a block start; plain residual stream inside
            if l % layers_per_blk == 0 {
                if ar_blocks.len() >= 2 {
                    let w_ar = add_param(&mut g, format!("l{l}.ar_attn"), &[d], false, false);
                    h = block_attn_res(&mut g, &ar_blocks, w_ar);
                    if cfg.ar_barriers { boundaries.push(h); }
                } else {
                    h = ar_blocks[0];
                }
            }
            h
        } else if use_ar {
            let mut srcs = ar_blocks.clone();
            if let Some(p) = ar_partial {
                srcs.push(p);
            }
            if srcs.len() == 1 {
                srcs[0]
            } else {
                let w_ar = add_param(&mut g, format!("l{l}.ar_attn"), &[d], false, false);
                let mix = block_attn_res(&mut g, &srcs, w_ar);
                if cfg.ar_barriers { boundaries.push(mix); }
                mix
            }
        } else {
            h
        };

        let rms1 = add_param(&mut g, format!("l{l}.rms1"), &[d], false, false);
        let wq = add_param(&mut g, format!("l{l}.wq"), &[d, d], true, false);
        let wk = add_param(&mut g, format!("l{l}.wk"), &[kv_dim, d], true, false);
        let wv = add_param(&mut g, format!("l{l}.wv"), &[kv_dim, d], true, false);
        let wo = add_param(&mut g, format!("l{l}.wo"), &[d, d], true, true);

        let h1 = rmsnorm3(&mut g, x_attn, rms1);
        let q = linear_nt(&mut g, h1, wq);
        let k = linear_nt(&mut g, h1, wk);
        let v = linear_nt(&mut g, h1, wv);

        let mut q4 = g.reshape(q, &[b, t, hq, hd]).unwrap();
        let mut k4 = g.reshape(k, &[b, t, hkv, hd]).unwrap();
        let mut v4 = g.reshape(v, &[b, t, hkv, hd]).unwrap();

        if cfg.qk_norm {
            let q_norm = add_param(&mut g, format!("l{l}.q_norm"), &[hd], false, false);
            let k_norm = add_param(&mut g, format!("l{l}.k_norm"), &[hd], false, false);
            q4 = rmsnorm4(&mut g, q4, q_norm);
            k4 = rmsnorm4(&mut g, k4, k_norm);
        }

        q4 = apply_rope4(&mut g, q4, cos, sin);
        k4 = apply_rope4(&mut g, k4, cos, sin);

        if cfg.val_res {
            if l == 0 {
                v0 = Some(v4);
            } else {
                let v_init = v0.unwrap();
                let lam_raw = add_param(&mut g, format!("l{l}.val_res_logit"), &[1], false, false);
                let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
                v4 = ein(
                    &mut g,
                    &[b, t, hkv, hd],
                    &[],
                    &[(v4, id4), (v_init, id4), (lam_raw, &[C(0)])],
                    |a| {
                        let lam = sigmoid_expr(a[2]);
                        (lit(1.0) - lam) * a[0] + lam * a[1]
                    },
                );
            }
        }

        // Expand KV heads for GQA (`group > 1`) into standard `[b, t, hq, hd]` layout
        let (k_att, v_att) = if group == 1 {
            (k4, v4)
        } else {
            let k5 = ein(
                &mut g,
                &[b, t, hkv, group, hd],
                &[],
                &[(k4, &[D(0), D(1), D(2), D(4)])],
                |a| a[0],
            );
            let v5 = ein(
                &mut g,
                &[b, t, hkv, group, hd],
                &[],
                &[(v4, &[D(0), D(1), D(2), D(4)])],
                |a| a[0],
            );
            (
                g.reshape(k5, &[b, t, hq, hd]).unwrap(),
                g.reshape(v5, &[b, t, hq, hd]).unwrap(),
            )
        };

        let hs = [b, t, hq, hd];
        let sp = [b, hq, t, t];
        let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
        let scores = ein(
            &mut g,
            &sp,
            &[hd],
            &[
                (q4, &[D(0), D(2), D(1), D(4)]),
                (k_att, &[D(0), D(3), D(1), D(4)]),
            ],
            |a| a[0] * a[1],
        );

        let masked = if let Some(seg) = seg_opt {
            ein(
                &mut g,
                &sp,
                &[],
                &[
                    (scores, id4),
                    (mask, &[D(2), D(3)]),
                    (seg, &[D(0), D(2)]),
                    (seg, &[D(0), D(3)]),
                ],
                |a| a[0] * lit(scale) + a[1] + doc_term(a[2], a[3]),
            )
        } else {
            ein(
                &mut g,
                &sp,
                &[],
                &[(scores, id4), (mask, &[D(2), D(3)])],
                |a| a[0] * lit(scale) + a[1],
            )
        };

        let m = g.reduce(masked, 3, Monoid::max()).unwrap();
        let mb = g.broadcast(m, &sp).unwrap();
        let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
        let lsum = g.reduce(p, 3, Monoid::sum()).unwrap();
        let o = ein(
            &mut g,
            &hs,
            &[t],
            &[
                (p, &[D(0), D(2), D(1), D(4)]),
                (v_att, &[D(0), D(4), D(2), D(3)]),
            ],
            |a| a[0] * a[1],
        );
        let mut ctx4 = ein(
            &mut g,
            &hs,
            &[],
            &[(o, id4), (lsum, &[D(0), D(2), D(1), C(0)])],
            |a| a[0] / a[1],
        );

        if cfg.gated_attn {
            let wg = add_param(&mut g, format!("l{l}.wg"), &[hq, d], true, false);
            let gate_logits = linear_nt(&mut g, h1, wg); // [b, t, hq]
            ctx4 = ein(
                &mut g,
                &hs,
                &[],
                &[(ctx4, id4), (gate_logits, &[D(0), D(1), D(2)])],
                |a| a[0] * sigmoid_expr(a[1]),
            );
        }

        let ctx = g.reshape(ctx4, &[b, t, d]).unwrap();
        let attn_delta = linear_nt(&mut g, ctx, wo);

        let x_mlp = if use_ar && cfg.ar_sparse {
            ar_partial = Some(match ar_partial {
                None => attn_delta,
                Some(p) => g.map(&[p, attn_delta], |a| a[0] + a[1]).unwrap(),
            });
            g.map(&[h, attn_delta], |a| a[0] + a[1]).unwrap()
        } else if use_ar {
            ar_partial = Some(match ar_partial {
                None => attn_delta,
                Some(p) => g.map(&[p, attn_delta], |a| a[0] + a[1]).unwrap(),
            });
            let mut srcs = ar_blocks.clone();
            srcs.push(ar_partial.unwrap());
            let w_ar = add_param(&mut g, format!("l{l}.ar_mlp"), &[d], false, false);
            let mix = block_attn_res(&mut g, &srcs, w_ar);
            if cfg.ar_barriers { boundaries.push(mix); }
            mix
        } else {
            g.map(&[h, attn_delta], |a| a[0] + a[1]).unwrap()
        };

        // SwiGLU FFN (no biases)
        let rms2 = add_param(&mut g, format!("l{l}.rms2"), &[d], false, false);
        let w_gate = add_param(&mut g, format!("l{l}.w_gate"), &[ff, d], true, false);
        let w_up = add_param(&mut g, format!("l{l}.w_up"), &[ff, d], true, false);
        let w_down = add_param(&mut g, format!("l{l}.w_down"), &[d, ff], true, true);

        let h2 = rmsnorm3(&mut g, x_mlp, rms2);
        let gate = linear_nt(&mut g, h2, w_gate);
        let up = linear_nt(&mut g, h2, w_up);
        let act = g
            .map(&[gate, up], |a| a[0] * sigmoid_expr(a[0]) * a[1])
            .unwrap();
        let mlp_delta = linear_nt(&mut g, act, w_down);

        if use_ar {
            let p_next = g
                .map(&[ar_partial.unwrap(), mlp_delta], |a| a[0] + a[1])
                .unwrap();
            if cfg.ar_sparse {
                h = g.map(&[x_mlp, mlp_delta], |a| a[0] + a[1]).unwrap();
                if cfg.ar_barriers { boundaries.push(h); }
            }
            boundaries.push(p_next);
            if (l + 1) % layers_per_blk == 0 {
                ar_blocks.push(p_next);
                ar_partial = None;
            } else {
                ar_partial = Some(p_next);
            }
        } else {
            h = g.map(&[x_mlp, mlp_delta], |a| a[0] + a[1]).unwrap();
            boundaries.push(h);
        }
    }

    let pre_final = if use_ar {
        let mut srcs = ar_blocks;
        if let Some(p) = ar_partial {
            srcs.push(p);
        }
        let w_ar = add_param(&mut g, "ar_final".into(), &[d], false, false);
        let out = block_attn_res(&mut g, &srcs, w_ar);
        boundaries.push(out);
        out
    } else {
        h
    };

    let final_norm = add_param(&mut g, "final_norm".into(), &[d], false, false);
    let hidden = rmsnorm3(&mut g, pre_final, final_norm);
    // mu_evolve: in eval mode a fast-state delta [b, t, d] is added to the head input.
    let delta = if cfg.eval_mode { Some(g.input(&[b, t, d])) } else { None };
    // eval mode: unit-norm embedding rows U (cosine readout of the fast-state delta)
    let emb_u = if cfg.eval_mode {
        let nrm = ein(&mut g, &[vocab], &[d], &[(emb, &[D(0), D(1)])], |a| a[0] * a[0]);
        let u = ein(&mut g, &[vocab, d], &[], &[(emb, &[D(0), D(1)]), (nrm, &[D(0)])], |a| a[0] / (a[1] + lit(1e-12)).sqrt());
        boundaries.push(u);
        Some(u)
    } else {
        None
    };
    // Tied output head: logits = hidden @ emb^T (+ delta @ U^T in eval mode; delta pre-scaled by beta)
    let logits = match delta {
        Some(dl) => {
            let dm = g.map(&[dl], |a| a[0]).unwrap();
            boundaries.push(dm);
            let base = linear_nt(&mut g, hidden, emb);
            let fastl = linear_nt(&mut g, dm, emb_u.unwrap());
            g.map(&[base, fastl], |a| a[0] + a[1]).unwrap()
        }
        None => linear_nt(&mut g, hidden, emb),
    };

    // Cross-entropy NLL [b, t]
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id2: &[Ix] = &[D(0), D(1)];
    let top: &[Ix] = &[D(0), D(1), C(0)];
    let m = g.reduce(logits, 2, Monoid::max()).unwrap();
    let e = ein(
        &mut g,
        &[b, t, vocab],
        &[],
        &[(logits, id3), (m, top)],
        |a| (a[0] - a[1]).exp(),
    );
    let sum = ein(&mut g, &[b, t], &[vocab], &[(e, id3)], |a| a[0]);
    let class = g.iota(&[vocab], 0);
    let picked = ein(
        &mut g,
        &[b, t],
        &[vocab],
        &[(logits, id3), (targets, id2), (class, &[D(2)])],
        |a| {
            let off = a[2] - a[1];
            select(lit(0.5) - off * off, a[0], ExprId::ZERO)
        },
    );
    let nll = ein(
        &mut g,
        &[b, t],
        &[],
        &[(m, top), (sum, id2), (picked, id2)],
        |a| a[0] + a[1].ln() - a[2],
    );

    let mut correct = None;
    let mut ebar = None;
    let mut ce_w = None;
    let mut hid_tgt = None;
    let mut hid_w = None;
    let mut hid_wb = None;
    let loss = if cfg.eval_mode {
        // correct[b,t] = 1 if the target's logit is the max logit
        correct = Some(ein(
            &mut g,
            &[b, t],
            &[],
            &[(picked, id2), (m, top)],
            |a| select(a[0] - a[1] + lit(1e-7), ExprId::ONE, ExprId::ZERO),
        ));
        // ebar[b,t,:] = E^T softmax(logits[b,t,:])
        ebar = { Some(ein(
            &mut g,
            &[b, t, d],
            &[vocab],
            &[(e, &[D(0), D(1), D(3)]), (sum, &[D(0), D(1)]), (emb_u.unwrap(), &[D(3), D(2)])],
            |a| a[0] / a[1] * a[2],
        )) };
        let lm_mask = loss_mask.unwrap();
        let sum_nll = ein(&mut g, &[1], &[b, t], &[(nll, &[D(1), D(2)]), (lm_mask, &[D(1), D(2)])], |a| a[0] * a[1]);
        let cnt = ein(&mut g, &[1], &[b, t], &[(lm_mask, &[D(1), D(2)])], |a| a[0]);
        g.map(&[sum_nll, cnt], |a| select(a[1] - lit(0.5), a[0] / a[1], ExprId::ZERO)).unwrap()
    } else {
        // loss = mean CE over non-EOT input positions (backbone_bench mask, in-graph)
        //      + hs[0] * sum_{b<4, t, d} (hidden - hid_tgt)^2 / (4 * t)
        // (A [b, t] CE-weight *input* made the fused micro kernel fault with
        // CUDA_ERROR_ILLEGAL_ADDRESS, see NOTES.md; so weights are a [1] scalar + row index.)
        // targets < 0 (tau1-confidence CE gate, amendment v2 M2b) are masked out of the CE
        let lm_mask = g.map(&[loss_mask.unwrap(), targets], |a| select(a[1] + lit(0.5), a[0], ExprId::ZERO)).unwrap();
        let ht = g.input(&[b, t, d]);
        let hs = g.input(&[1]);
        let hb = g.input(&[1]);
        hid_tgt = Some(ht);
        hid_w = Some(hs);
        hid_wb = Some(hb);
        let sum_nll = ein(&mut g, &[1], &[b, t], &[(nll, &[D(1), D(2)]), (lm_mask, &[D(1), D(2)])], |a| a[0] * a[1]);
        let cnt = ein(&mut g, &[1], &[b, t], &[(lm_mask, &[D(1), D(2)])], |a| a[0]);
        let l_ce = g.map(&[sum_nll, cnt], |a| select(a[1] - lit(0.5), a[0] / a[1], ExprId::ZERO)).unwrap();
        let rowi = g.iota(&[b], 0);
        // materialize the target before it meets the backward (input-in-backward fault workaround)
        let ht_m = g.map(&[ht], |a| a[0]).unwrap();
        boundaries.push(ht_m);
        let ntd = (4 * t) as f64;
        let l_h = ein(
            &mut g,
            &[1],
            &[b, t, d],
            &[(hidden, &[D(1), D(2), D(3)]), (ht_m, &[D(1), D(2), D(3)]), (rowi, &[D(1)])],
            move |a| select(lit(3.5) - a[2], (a[0] - a[1]) * (a[0] - a[1]) / lit(ntd), ExprId::ZERO),
        );
        // seed-hidden anchor on the 2 base-text rows 6, 7 (amendment v2 M1c)
        let ntb = (2 * t) as f64;
        let l_b = ein(
            &mut g,
            &[1],
            &[b, t, d],
            &[(hidden, &[D(1), D(2), D(3)]), (ht_m, &[D(1), D(2), D(3)]), (rowi, &[D(1)])],
            move |a| select(a[2] - lit(5.5), (a[0] - a[1]) * (a[0] - a[1]) / lit(ntb), ExprId::ZERO),
        );
        g.map(&[l_ce, l_h, hs, l_b, hb], |a| a[0] + a[2] * a[1] + a[4] * a[3]).unwrap()
    };

    LmGraph {
        graph: g,
        tokens,
        targets,
        params,
        metas,
        consts,
        h0_detached,
        hidden,
        logits,
        nll,
        loss,
        boundaries,
        delta,
        correct,
        ebar,
        ce_w,
        hid_tgt,
        hid_w,
        hid_wb,
    }
}

/// Exact parameter gradients for tied-embedding model:
/// `grads[0] = demb_head (from backward) + onehot^T @ dh0 (Tensor-Core contraction)`.
pub fn param_grads(lm: &mut LmGraph) -> Vec<TensorId> {
    let g = &mut lm.graph;
    let wrt: Vec<TensorId> = lm
        .params
        .iter()
        .chain(&lm.boundaries)
        .chain([&lm.h0_detached])
        .copied()
        .collect();
    let mut grads = g.backward(lm.loss, &wrt).unwrap();
    let dh0 = grads.pop().unwrap();
    let dboundaries = grads.split_off(lm.params.len());
    lm.boundaries.extend(dboundaries);

    let es: Vec<usize> = g.shape(lm.params[0]).iter().map(|d| d.n()).collect();
    let hs: Vec<usize> = g.shape(lm.h0_detached).iter().map(|d| d.n()).collect();
    let class = g.iota(&[es[0]], 0);
    let onehot = ein(
        g,
        &[hs[0], hs[1], es[0]],
        &[],
        &[(lm.tokens, &[D(0), D(1)]), (class, &[D(2)])],
        |a| {
            let off = a[1] - a[0];
            select(lit(0.25) - off * off, lit(1.0), ExprId::ZERO)
        },
    );
    let demb_gather = ein(
        g,
        &es,
        &[hs[0], hs[1]],
        &[(onehot, &[D(2), D(3), D(0)]), (dh0, &[D(2), D(3), D(1)])],
        |a| a[0] * a[1],
    );
    let demb_total = g.map(&[grads[0], demb_gather], |a| a[0] + a[1]).unwrap();
    grads[0] = demb_total;
    grads
}

// ─── In-Graph NorMuon Orthogonalization ─────────────────────────────────────

/// `A @ B` for 2D matrices `[m, k] @ [k, n] -> [m, n]`.
fn mm(g: &mut TensorGraph, a: TensorId, b: TensorId) -> TensorId {
    let (sa, sb) = (g.shape(a).to_vec(), g.shape(b).to_vec());
    let (m, k, n) = (sa[0].n(), sa[1].n(), sb[1].n());
    ein(
        g,
        &[m, n],
        &[k],
        &[(a, &[D(0), D(2)]), (b, &[D(2), D(1)])],
        |v| v[0] * v[1],
    )
}

/// `X @ X^T` for `X [m, n]` -> `[m, m]`.
fn gram_xxt(g: &mut TensorGraph, x: TensorId) -> TensorId {
    let sx = g.shape(x).to_vec();
    let (m, n) = (sx[0].n(), sx[1].n());
    ein(
        g,
        &[m, m],
        &[n],
        &[(x, &[D(0), D(2)]), (x, &[D(1), D(2)])],
        |v| v[0] * v[1],
    )
}

/// In-graph matrix orthogonalization for 2D tensor `u [rows, cols]`.
/// Transposes tall matrices (`rows > cols`) so the Gram matrix is `min(r, c) x min(r, c)`.
/// Normalizes `X_0 = X / (||X||_F * 1.01 + 1e-7)`, then runs 5-step `PS2-55` or `PE5`.
pub fn orthogonalize_2d(
    g: &mut TensorGraph,
    u: TensorId,
    orth: OrthKind,
    barriers: &mut Vec<TensorId>,
) -> TensorId {
    let su: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    assert_eq!(su.len(), 2, "orthogonalize_2d expects a 2D matrix");
    let (rows, cols) = (su[0], su[1]);
    let trans = rows > cols;
    let (m, n) = if trans { (cols, rows) } else { (rows, cols) };

    let x_raw = if trans {
        ein(g, &[m, n], &[], &[(u, &[D(1), D(0)])], |v| v[0])
    } else {
        u
    };

    let fro_sq = sum_sq(g, x_raw);
    let mut x = ein(
        g,
        &[m, n],
        &[],
        &[(x_raw, &[D(0), D(1)]), (fro_sq, &[C(0)])],
        |v| v[0] / ((v[1] + lit(1e-30)).sqrt() * lit(1.01) + lit(1e-7)),
    );
    barriers.push(x);

    match orth {
        OrthKind::Ps255 => {
            let id_m = eye(g, m);
            let poly = |g: &mut TensorGraph,
                        barriers: &mut Vec<TensorId>,
                        sq_in: TensorId,
                        lin_in: TensorId,
                        c2: f64,
                        c1: f64,
                        c0: f64|
             -> TensorId {
                let sq = mm(g, sq_in, sq_in);
                let out = g
                    .map(&[sq, lin_in, id_m], move |v| {
                        lit(c2) * v[0] + lit(c1) * v[1] + lit(c0) * v[2]
                    })
                    .unwrap();
                barriers.push(out);
                out
            };
            // Outer iteration 1 (inner depth 5)
            let a0 = gram_xxt(g, x);
            barriers.push(a0);
            let b1 = poly(g, barriers, a0, a0, 1.0, -1.039372688617118, 0.0011376825939118764);
            let a2 = poly(g, barriers, b1, b1, 164.07644513428048, 49.58061223879703, 0.000500089059050944);
            let b3 = poly(g, barriers, a2, a2, 1.0, 4.238519015111072, 2.9096036081096996);
            let a4 = poly(g, barriers, b3, a2, 1.0, -0.7099643179341211, -3.188845137257469);
            let b5 = poly(g, barriers, a4, b3, 1.0, 0.10116427259090495, 0.36987195573416237);
            x = mm(g, b5, x);
            barriers.push(x);

            // Outer iteration 2 (inner depth 5)
            let a0 = gram_xxt(g, x);
            barriers.push(a0);
            let b1 = poly(g, barriers, a0, a0, 3.6023274985419302, -6.053717133712312, 0.03621204508077079);
            let a2 = poly(g, barriers, b1, b1, 1.0, 2.8221769622596162, 1.4534435713646865);
            let b3 = poly(g, barriers, a2, b1, 1.0, 0.5287633553256361, -0.15855532053714858);
            let a4 = poly(g, barriers, b3, a2, 1.0, -0.3880284725332113, -0.745819141374713);
            let b5 = poly(g, barriers, a4, b3, 1.0, 2.072314176413394, 3.287628403409071);
            x = mm(g, b5, x);
            barriers.push(x);
        }
        OrthKind::Pe5 => {
            // Polar Express 5-step minimax coefficients (Amsel et al., safety factor 1.01)
            const PE5: [(f64, f64, f64); 5] = [
                (8.156554524902461, -22.48329292557795, 15.878769915207462),
                (4.042929935166739, -2.808917465908714, 0.5000178451051316),
                (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
                (3.285753657755655, -2.368129193322539, 0.46449024233003106),
                (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
            ];
            for &(ca, cb, cc) in &PE5 {
                let a = gram_xxt(g, x);
                barriers.push(a);
                let a2 = mm(g, a, a);
                let bmat = g
                    .map(&[a, a2], move |v| lit(cb) * v[0] + lit(cc) * v[1])
                    .unwrap();
                barriers.push(bmat);
                let bx = mm(g, bmat, x);
                x = g.map(&[x, bx], move |v| lit(ca) * v[0] + v[1]).unwrap();
                barriers.push(x);
            }
        }
    }

    if trans {
        ein(g, &[rows, cols], &[], &[(x, &[D(1), D(0)])], |v| v[0])
    } else {
        x
    }
}

/// Standalone orthogonalization graph for Phase 1 selftest (a).
pub fn orth_selftest_graph(rows: usize, cols: usize, orth: OrthKind) -> (TensorGraph, TensorId, TensorId, Vec<TensorId>) {
    let mut g = TensorGraph::new();
    let u = g.input(&[rows, cols]);
    let mut barriers = Vec::new();
    let out = orthogonalize_2d(&mut g, u, orth, &mut barriers);
    (g, u, out, barriers)
}

/// Build the optimizer update nodes (shared by `lm_train_step` and `lm_opt_step`).
/// `hyper` has shape `[6]`: `[1 - b1^t, 1 - b2^t, lr, clip, wd, adam_lr]`.
#[allow(clippy::too_many_arguments)]
fn build_opt_updates(
    g: &mut TensorGraph,
    params: &[TensorId],
    grads: &[TensorId],
    metas: &[ParamMeta],
    hyper: TensorId,
    opt_kind: OptKind,
    orth: OrthKind,
    beta1: f64,
    beta2: f64,
    muon_mu: f64,
    eps: f64,
    barriers: &mut Vec<TensorId>,
) -> (
    Vec<OptParamState>,
    Vec<Vec<usize>>,
    Vec<Vec<usize>>,
    TensorId,
    TensorId,
    TensorId,
    TensorId,
) {
    let sqs: Vec<TensorId> = grads.iter().map(|&gr| sum_sq(g, gr)).collect();
    let grad_sq = add_all(g, &sqs);
    let clip_scale = ein(
        g,
        &[1],
        &[],
        &[(grad_sq, &[C(0)]), (hyper, &[C(3)])],
        |a| {
            let n = (a[0] + lit(1e-30)).sqrt();
            select(a[1] * (n - a[1]), a[1] / n, lit(1.0))
        },
    );
    let pre_sqs: Vec<TensorId> = params.iter().map(|&p| sum_sq(g, p)).collect();
    let param_sq = add_all(g, &pre_sqs);

    let mut states = Vec::with_capacity(params.len());
    let mut m_shapes = Vec::with_capacity(params.len());
    let mut v_shapes = Vec::with_capacity(params.len());
    let mut upd_sqs = Vec::with_capacity(params.len());

    for ((&p, &gr), meta) in params.iter().zip(grads).zip(metas) {
        let shape = &meta.shape;
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let use_muon = opt_kind == OptKind::NorMuon && meta.is_matrix_2d;

        if use_muon {
            assert_eq!(shape.len(), 2, "NorMuon parameter {} must be 2D", meta.name);
            let (rows, cols) = (shape[0], shape[1]);
            let m = g.input(&[rows, cols]);
            let v = g.input(&[rows]); // neuron-wise second moment along last dim
            m_shapes.push(vec![rows, cols]);
            v_shapes.push(vec![rows]);

            // 1. Nesterov momentum: m2 = mu * m + g_c; u = g_c + mu * m2
            let m2 = ein(
                g,
                shape,
                &[],
                &[(m, &id), (gr, &id), (clip_scale, &[C(0)])],
                move |x| x[0] * lit(muon_mu) + x[1] * x[2],
            );
            let u = ein(
                g,
                shape,
                &[],
                &[(gr, &id), (clip_scale, &[C(0)]), (m2, &id)],
                move |x| x[0] * x[1] + lit(muon_mu) * x[2],
            );

            // 2. Orthogonalize u -> o [rows, cols]
            barriers.push(u);
            let o = orthogonalize_2d(g, u, orth, barriers);
            barriers.push(o);

            // 3. Neuron-wise second-moment normalization (beta2 along last dim, norm-preserving)
            let inv_cols = 1.0 / cols as f64;
            let v_mean = ein(
                g,
                &[rows],
                &[cols],
                &[(o, &[D(0), D(1)])],
                move |x| x[0] * x[0] * lit(inv_cols),
            );
            let v2 = g
                .map(&[v, v_mean], move |x| {
                    x[0] * lit(beta2) + x[1] * lit(1.0 - beta2)
                })
                .unwrap();

            let o_scaled = ein(
                g,
                shape,
                &[],
                &[(o, &[D(0), D(1)]), (v2, &[D(0)])],
                |x| x[0] / (x[1] + lit(1e-10)).sqrt(),
            );
            barriers.push(o_scaled);
            let norm_before_sq = sum_sq(g, o);
            let norm_after_sq = sum_sq(g, o_scaled);

            // 4. Norm-preserving rescale + RMS scale `0.2 * sqrt(max(rows, cols))`
            // 5. Cautious Weight Decay: mask = select(upd * w, 1.0, 0.0)
            //    w -= lr * (upd + wd * mask * w)
            let rms_scale = 0.2 * (rows.max(cols) as f64).sqrt();
            let p2 = ein(
                g,
                shape,
                &[],
                &[
                    (p, &id),
                    (o_scaled, &id),
                    (norm_before_sq, &[C(0)]),
                    (norm_after_sq, &[C(0)]),
                    (hyper, &[C(2)]), // lr
                    (hyper, &[C(4)]), // wd
                ],
                move |x| {
                    let rescale = ((x[2] + lit(1e-12)) / (x[3] + lit(1e-12))).sqrt();
                    let upd = x[1] * rescale * lit(rms_scale);
                    let mask = select(upd * x[0], lit(1.0), lit(0.0));
                    x[0] - x[4] * (upd + x[5] * mask * x[0])
                },
            );
            let diff = g.map(&[p2, p], |a| a[0] - a[1]).unwrap();
            upd_sqs.push(sum_sq(g, diff));
            states.push(OptParamState {
                p,
                m,
                v,
                p2,
                m2,
                v2,
            });
        } else {
            // Decoupled AdamW: wd applies ONLY to 2D internal matrices (when opt_kind == AdamW).
            // Tied emb and all 1D norms/scalars ALWAYS have wd = 0.0.
            let m = g.input(shape);
            let v = g.input(shape);
            m_shapes.push(shape.clone());
            v_shapes.push(shape.clone());
            let decay = if meta.is_matrix_2d { 1.0 } else { 0.0 };
            let lr_slot = if opt_kind == OptKind::NorMuon { 5 } else { 2 };

            let m2 = ein(
                g,
                shape,
                &[],
                &[(m, &id), (gr, &id), (clip_scale, &[C(0)])],
                move |x| x[0] * lit(beta1) + x[1] * x[2] * lit(1.0 - beta1),
            );
            let v2 = ein(
                g,
                shape,
                &[],
                &[(v, &id), (gr, &id), (clip_scale, &[C(0)])],
                move |x| {
                    let gc = x[1] * x[2];
                    x[0] * lit(beta2) + gc * gc * lit(1.0 - beta2)
                },
            );
            let p2 = ein(
                g,
                shape,
                &[],
                &[
                    (p, &id),
                    (m2, &id),
                    (v2, &id),
                    (hyper, &[C(0)]),       // 1 - b1^t
                    (hyper, &[C(1)]),       // 1 - b2^t
                    (hyper, &[C(lr_slot)]), // lr (or adam_lr)
                    (hyper, &[C(4)]),       // wd
                ],
                move |x| {
                    let step = (x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(eps))
                        + x[0] * x[6] * lit(decay);
                    x[0] - x[5] * step
                },
            );
            let diff = g.map(&[p2, p], |a| a[0] - a[1]).unwrap();
            upd_sqs.push(sum_sq(g, diff));
            states.push(OptParamState {
                p,
                m,
                v,
                p2,
                m2,
                v2,
            });
        }
    }

    let update_sq = add_all(g, &upd_sqs);
    (
        states,
        m_shapes,
        v_shapes,
        grad_sq,
        clip_scale,
        update_sq,
        param_sq,
    )
}

pub fn lm_train_step(
    cfg: &BackboneCfg,
    opt_kind: OptKind,
    orth: OrthKind,
    beta1: f64,
    beta2: f64,
    muon_mu: f64,
    eps: f64,
) -> LmTrainStep {
    let mut lm = lm_forward(cfg);
    let grads = param_grads(&mut lm);
    let mean_loss = lm.loss;
    let params = lm.params.clone();
    let metas = lm.metas.clone();
    let g = &mut lm.graph;
    let hyper = g.input(&[6]);
    let mut opt_barriers = Vec::new();
    let (states, _, _, grad_sq, clip_scale, update_sq, param_sq) = build_opt_updates(
        g,
        &params,
        &grads,
        &metas,
        hyper,
        opt_kind,
        orth,
        beta1,
        beta2,
        muon_mu,
        eps,
        &mut opt_barriers,
    );
    lm.boundaries.extend(opt_barriers);
    LmTrainStep {
        lm,
        grads,
        states,
        hyper,
        mean_loss,
        grad_sq,
        clip_scale,
        update_sq,
        param_sq,
    }
}

pub fn lm_micro_grad(cfg: &BackboneCfg) -> LmMicroGrad {
    let mut lm = lm_forward(cfg);
    let grads = param_grads(&mut lm);
    let mean_loss = lm.loss;
    let g = &mut lm.graph;
    let hyper = g.input(&[2]);
    let mut acc_in = Vec::with_capacity(grads.len());
    let mut acc_out = Vec::with_capacity(grads.len());
    for &gr in &grads {
        let shape: Vec<usize> = g.shape(gr).iter().map(|d| d.n()).collect();
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let acc = g.input(&shape);
        let out = ein(
            g,
            &shape,
            &[],
            &[(acc, &id), (gr, &id), (hyper, &[C(0)]), (hyper, &[C(1)])],
            |x| select(x[2] - lit(0.5), x[0] + x[1] * x[3], x[1] * x[3]),
        );
        acc_in.push(acc);
        acc_out.push(out);
    }
    LmMicroGrad {
        lm,
        acc_in,
        acc_out,
        hyper,
        mean_loss,
    }
}

pub fn lm_opt_step(
    metas: &[ParamMeta],
    opt_kind: OptKind,
    orth: OrthKind,
    beta1: f64,
    beta2: f64,
    muon_mu: f64,
    eps: f64,
) -> LmOptStep {
    let mut g = TensorGraph::new();
    let hyper = g.input(&[6]);
    let mut params = Vec::with_capacity(metas.len());
    let mut grads = Vec::with_capacity(metas.len());
    for m in metas {
        params.push(g.input(&m.shape));
    }
    for m in metas {
        grads.push(g.input(&m.shape));
    }
    let mut barriers = Vec::new();
    let (states, m_shapes, v_shapes, grad_sq, clip_scale, update_sq, param_sq) = build_opt_updates(
        &mut g,
        &params,
        &grads,
        metas,
        hyper,
        opt_kind,
        orth,
        beta1,
        beta2,
        muon_mu,
        eps,
        &mut barriers,
    );
    LmOptStep {
        graph: g,
        grads,
        states,
        m_shapes,
        v_shapes,
        hyper,
        grad_sq,
        clip_scale,
        update_sq,
        param_sq,
        barriers,
    }
}
