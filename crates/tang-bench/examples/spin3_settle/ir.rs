//! Character-level language models as tensor IR, with a batch dim: a
//! `SpinBlock` stack (`tang_train::SpinBlock`, smooth mixer) or the
//! pre-norm RoPE transformer of `tang-train`'s `spin_falsifier` example,
//! between an embedding and a linear head, next-token cross-entropy, the
//! backward of every weight and an Adam step as ONE graph
//! ([`lm_train`]). Weights are graph inputs in the CPU models'
//! `all_params_mut` order, so a CPU model's parameters load as they are.
//!
//! The `SpinBlock` forward is `SpinBlock::forward_impl` with unit steps,
//! exact transport and no frame sync. Differences in how the same
//! function is computed (all exact in real arithmetic unless noted):
//! - frames `F_t = U_t·F_{t−1}`: the IR's matrix affine scan;
//! - `B²` of the token rotor in closed form (`B = u vᵀ − v uᵀ`), and
//!   `1 − cos φ` as `2 sin²(φ/2)`;
//! - the Cayley solve `(I + A/2)⁻¹ψ`, `A = −dt·(J + α(μψᵀ − ψμᵀ))`, by
//!   Woodbury around `N = I − (dt/2)·J` (a rank-2 update, closed-form
//!   2×2 inverse);
//! - **`N⁻¹` is iterative**: Newton–Schulz from `Nᵀ/(1 + ‖N − I‖_F²)`
//!   (convergent for every skew `J`, residual `r₀^(2^k)` with
//!   `r₀ = ‖N − I‖_F²/(1 + ‖N − I‖_F²)`), `ns_steps` detached steps and
//!   one differentiated step (the implicit-function gradient
//!   `−X·dN·X`). Exact to rounding only once the residual is below it;
//!   [`ns_residual`] is that residual for given weights;
//! - the mixer's reflections composed into one `d×d` matrix per block.
use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, Op, TensorGraph, TensorId, View};
use tang_expr::ExprId;

use tang_bench::ir_model::ParamState;

/// `SpinBlock::dt`.
pub const DT: f64 = 0.35;
/// `SpinBlock::transport_cap`.
pub const CAP: f64 = 4.0;
/// RoPE base of the baseline (`rope_stack`).
pub const ROPE_BASE: f64 = 32.0;

/// Variants of the `SpinBlock` tried by the `inlen` thread (all off = the CPU model).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SpinOpts {
    /// Feed-forward: 0 none; 1 rotation-valued (an MLP of the state gives one
    /// angle per coordinate pair, applied as exact Givens rotations before the
    /// mixer); 2 additive (`x + W2·silu(W1·x + b)` after the gate, before the
    /// renormalisation).
    pub ff: usize,
    pub ff_hidden: usize,
    /// Per-fiber value map on the attended states (identity at init).
    pub vmap: bool,
    /// Attention heads inside each fiber (1 = the base model): each head has
    /// a diagonal metric and its own salience; head means are averaged.
    pub heads: usize,
    /// Per-pass copies of weights: bit 0 = precession, log_beta, log_alpha,
    /// salience, anchor, mixer normals; bit 1 = catalyst_gate.
    pub untie: usize,
    /// Read-out: 0 linear; 1 `ln Σ_f ⟨w_vf, ψ_f⟩² + b_v`; 2 `Σ_f ln⟨w_vf, ψ_f⟩² + b_v`.
    pub born: usize,
    /// Drop the state-gated Givens rotations (and `catalyst_gate`).
    pub nogate: bool,
    /// `conn_u`, `conn_v` per fiber (`[f, n, n]`) instead of `[d, d]`.
    pub connf: bool,
    /// The longctx thread's recency term: key j's score for query i loses
    /// `Σ_{j<k≤i} softplus(w_f·ψ_k + b_f)` (single-head attention only).
    pub decay: bool,
    /// Damped passes (Mann iteration): pass k ends with
    /// `ψ ← normalize(ψ_old + γ_k·(ψ_new − ψ_old))`, `γ_k = min(1, (damp_from/k)^damp_pow)`.
    pub damp: bool,
    /// Pass-dependent Cayley step `dt_k = dt·γ_k` (same schedule).
    pub dtk: bool,
    pub damp_from: f64,
    pub damp_pow: f64,
    /// Landau–Lifshitz blend: the Cayley output `y` becomes
    /// `(1 − ll)·y + ll·(ψ + dt·α·(μ − ⟨μ,ψ⟩ψ))`.
    pub ll: f64,
    /// Settling core: the non-settling parts (precession, mixer, gate,
    /// feed-forward) run once per block; only `attention -> mu (+ input term)
    /// -> Cayley rotor of dtau_k*alpha*(mu ^ psi) -> renormalise` repeats
    /// `passes` times with shared weights. `dtau_k = settle_dt*dt*min(1,(damp_from/k)^damp_pow)`.
    pub settle: bool,
    /// Precession `J` inside the settle rotor (else once, in the once-only part).
    pub settle_prec: bool,
    /// Input term added to `mu`: 0 none; 1 `w_f * (state entering the loop)`;
    /// 2 `w_f * (block input, normalised)`. `w_f` learned, starts at `settle_in_init`.
    pub settle_in: usize,
    pub settle_in_init: f64,
    /// Once-only parts after the loop (else before it).
    pub settle_post: bool,
    pub settle_dt: f64,
    /// Forward-only diagnostics and in-graph halting (needs `per_window`).
    pub diag: bool,
    /// Deep supervision (settling core, training graph): the loss is the mean
    /// over the last block's settle steps of the read-out loss of the state
    /// after each step; 2 = the state is also detached between steps.
    pub deep: usize,
    /// Settle step by replacement: `psi <- normalize(mu)` (a full step toward
    /// the attended mean plus input term) instead of the Cayley rotor.
    pub settle_jump: bool,
    /// Re-read the table: keys and values of the settle attention come from the
    /// fixed state entering the loop; only the query is the current state.
    pub settle_kref: bool,
    /// With `settle_kref`: one table read for the whole state (full `d x d` query, key
    /// and value maps across the fibers, one softmax per token) instead of each fiber alone.
    pub settle_full: bool,
    /// Only the last block repeats its settle step; earlier blocks take one step.
    pub settle_last: bool,
    /// Halting on the actual step: `dtau_k * torque < eps` (else `torque < eps`).
    pub halt_step: bool,
    /// Earned halting (training graph, with `deep`): weight of the stillness loss
    /// `sum_r w_rb * mean_{t,f} alpha^2 ||mu - <mu,psi>psi||^2` on the state after r settle steps,
    /// `w_rb` an input (1 once window b's answer is due). 0 = off.
    pub still: f64,
    /// Bounded step: mu is scaled per fiber so that dtau_k * alpha_f * ||mu|| <= 0.9 (Cayley stability).
    pub settle_bound: bool,
    /// `[batch, seq]` query mask (1 on scored tokens) for the settle measures, halting and the
    /// stillness loss; set by `lm_forward` (an input, `LmGraph::qmask`).
    pub qmask: Option<TensorId>,
}

/// Per-block diagnostics of the settle loop (`SpinOpts::diag`): entry `k` is
/// measured on the state after `k` settle steps (`0..=passes`), each `[batch]`.
#[derive(Clone, Debug, Default)]
pub struct SettleDiag {
    /// `max_{t,f} alpha_f*||mu - <mu,psi>psi||`
    pub torque: Vec<TensorId>,
    /// `-mean_{t,f} <mu, psi>`
    pub energy: Vec<TensorId>,
    /// exact full energy, alpha-weighted, mean over query tokens and fibers:
    /// `-lse_j(score_ij)/beta_f - <anchor_f, F^T psi> - w_in_f <psi_ref, psi>`
    pub lse: Vec<TensorId>,
    /// settle steps applied to each token before it stopped, `[b, t]`
    pub used: Option<TensorId>,
    /// `max_{t,f} | ||psi|| - 1 |` of the block's settled state
    pub norm_dev: Option<TensorId>,
    /// `SpinOpts::deep`: the block output after each settle step, `[b, t, d]`
    pub rounds: Vec<TensorId>,
    /// `SpinOpts::still`: `[b]` mean squared torque of the state after each settle step
    pub still: Vec<TensorId>,
}

/// How an extra weight starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Init {
    Zero,
    /// identity per leading index (last two dims square)
    Eye,
    /// Xavier normal times the factor, seed offset
    Randn(f64, u64),
    /// copy of the block's base weight with this index
    Copy(usize),
    /// head metric `[f, H, n]`: 1.5 on the head's own coordinate group, 0.5 elsewhere
    Groups,
    Const(f64),
}

/// Shapes and starts of the weights `SpinOpts` adds to a block, in graph order
/// (after the base nine and the `qk` pair).
pub fn spin_extras(
    o: &SpinOpts,
    d: usize,
    f: usize,
    passes: usize,
    reflections: usize,
) -> Vec<(Vec<usize>, Init)> {
    let n = d / f;
    let mut e = Vec::new();
    if o.ff > 0 {
        let m = o.ff_hidden;
        let out = if o.ff == 1 { d / 2 } else { d };
        e.push((vec![m, d], Init::Randn(1.0, 31)));
        e.push((vec![m], Init::Zero));
        e.push((vec![out, m], Init::Zero));
    }
    if o.vmap {
        e.push((vec![f, n, n], Init::Eye));
    }
    if o.heads > 1 {
        e.push((vec![f, o.heads, n], Init::Groups));
        e.push((vec![f, o.heads, n], Init::Randn(0.3, 32)));
    }
    for _ in 1..passes {
        if o.untie & 1 != 0 {
            e.push((vec![f, n * n], Init::Copy(2)));
            e.push((vec![f], Init::Copy(3)));
            e.push((vec![f], Init::Copy(4)));
            e.push((vec![f, n], Init::Copy(6)));
            e.push((vec![f, n], Init::Copy(7)));
            e.push((vec![reflections, d], Init::Copy(8)));
        }
        if o.untie & 2 != 0 {
            e.push((vec![d / 2, d], Init::Copy(5)));
        }
    }
    if o.decay {
        e.push((vec![f, n], Init::Zero));
        e.push((vec![f], Init::Const(-4.0)));
    }
    if o.settle && o.settle_in > 0 {
        e.push((vec![f], Init::Const(o.settle_in_init)));
    }
    if o.settle && o.settle_full {
        for _ in 0..3 {
            e.push((vec![d, d], Init::Eye));
        }
    }
    e
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Arch {
    Spin {
        fibers: usize,
        passes: usize,
        /// Householder reflections of the mixer.
        reflections: usize,
        /// Detached Newton–Schulz steps for `N⁻¹`.
        ns_steps: usize,
        /// Each window stops after its own number of passes (`1..=passes`,
        /// the input [`LmGraph::pass_count`]): `spin_falsifier`'s
        /// `LM_RAND_PASSES`.
        per_window: bool,
        /// Learned per-fiber query and key maps on the attention score
        /// (two extra weights `[fibers, n, n]` per block, identity at init).
        qk: bool,
        opts: SpinOpts,
    },
    /// Single-head RoPE attention, RMSNorm with gains, SwiGLU of width `2·d`.
    /// `loops > 0`: the whole stack applied `loops` times with shared weights
    /// (`per_window`: each window stops after its own number, the input
    /// `pass_count`; `inject`: the embedding is added back before every
    /// application after the first).
    Rope {
        loops: usize,
        per_window: bool,
        inject: bool,
        /// deep supervision: loss after every application (2: detached between)
        deep: usize,
        /// Attractor arm (`LM_ATTR`, 0 = off): the first `attr` blocks run once (backbone);
        /// the rest loop on `detach(state) + backbone output`, so the gradient passes through
        /// one application only (one-step implicit gradient) and the anchor is re-injected
        /// every round. The state starts at zero: round 1 is the plain transformer.
        attr: usize,
    },
    /// Pointer core (`LM_MODEL=ptr`): unit-norm state per token, keys from the token's own
    /// embedding, `passes` rounds of one attention read. `double`: the value is the state of the
    /// round before (f -> f∘f, pointer jumping); else a fixed value map (one hop per round).
    /// `cleanup`: after every round, one softmax step onto a learned unit-norm codebook.
    Ptr {
        passes: usize,
        per_window: bool,
        double: bool,
        cleanup: bool,
        deep: usize,
    },
    /// Rotational binding core (`LM_MODEL=bind`, Item B): key->value pairs bound via exact
    /// invertible `SO(2)^{d/2}` rotations into one fixed-size superposition vector per window;
    /// each hop unbinds via the inverse rotation `R(q)^T` + optional modern-Hopfield cleanup.
    Bind {
        fibers: usize,
        passes: usize,
        per_window: bool,
        cleanup: bool,
        deep: usize,
    },
    /// The `Rope` block with its positions replaced by `SpinBlock` frames:
    /// queries and keys are compared in the gauge `F_tᵀ·`, with `F_t` the
    /// running product of per-token plane rotors (three extra weights per
    /// block: `conn_u`, `conn_v` `[fibers, n, n]` and `anchor` `[fibers, n]`).
    Frame {
        fibers: usize,
        /// Add `F_t·anchor` to the attention output.
        anchor: bool,
        /// Keep the RoPE rotation as well.
        rope: bool,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct LmDims {
    pub arch: Arch,
    pub vocab: usize,
    pub d_model: usize,
    pub layers: usize,
    pub batch: usize,
    pub seq: usize,
    /// Attention heads of the `Rope` and `Frame` blocks (RoPE frequencies
    /// are then per head). `1` is the CPU `rope_stack`.
    pub heads: usize,
    /// Loop loss on the first `loop_fibers` fibers' frames (0 = off) of the
    /// blocks in the bit mask `loop_layers`.
    pub loop_fibers: usize,
    pub loop_layers: usize,
    /// Deep supervision with its own targets per round (`LmGraph::round_targets`).
    pub deep_step: bool,
    /// Per-window weight of each supervised round (`LmGraph::round_w`), for a
    /// random number of rounds per window inside the deep-supervision graph.
    pub deep_rw: bool,
    /// Factored pair tokens: token `a + vocab*b` (`a, b < vocab`) is embedded as
    /// `E[a] + E2[b]` (E2 is the last trained weight); the head stays over `vocab`.
    pub pair: bool,
}

pub struct LmGraph {
    pub graph: TensorGraph,
    /// `[batch, seq]`, token ids as floats.
    pub tokens: TensorId,
    pub targets: TensorId,
    /// `[batch, seq]`: weight of each position in the loss.
    pub mask: TensorId,
    /// `[batch, seq, seq]`: weight of each (close i, open j) pair in the loop term.
    pub pairs: Option<TensorId>,
    /// `[1]`: `Σ_{b,i,j} P_bij · mean_{scope fibers} (1 − tr(F_iᵀF_j)/n)`, mean over the chosen blocks.
    pub loop_term: Option<TensorId>,
    /// `[batch]`: passes of each window (only with `Arch::Spin::per_window`).
    pub pass_count: Option<TensorId>,
    /// `[batch, seq]` each: the targets of round `r` (only with `LmDims::deep_step`).
    pub round_targets: Vec<TensorId>,
    /// `[batch]` each: weight of the stillness loss on the state after `r + 1` settle steps.
    pub still_w: Vec<TensorId>,
    /// `[batch]` each: weight of round `r`'s loss per window (only with `LmDims::deep_rw`).
    pub round_w: Vec<TensorId>,
    /// `[1]`: halting threshold on the max torque (only with `SpinOpts::diag`).
    pub halt_eps: Option<TensorId>,
    /// `[batch, seq]`: 1 on the query (scored) tokens (settling core with diag or stillness).
    pub qmask: Option<TensorId>,
    /// Per block (only with `SpinOpts::diag`).
    pub diag: Vec<SettleDiag>,
    /// Trained weights in the CPU model's `all_params_mut` order.
    pub params: Vec<TensorId>,
    /// Constant inputs (the RoPE tables) and their values.
    pub consts: Vec<(TensorId, Vec<f64>)>,
    /// `[batch, seq, vocab]`.
    pub logits: TensorId,
    /// `[batch, seq]`, nats.
    pub nll: TensorId,
    /// `[1]`: `Σ nll / seq`, the sum over windows of each window's mean.
    pub loss: TensorId,
    /// Every block's output.
    pub boundaries: Vec<TensorId>,
}

pub struct LmTrain {
    pub lm: LmGraph,
    /// `∂loss/∂params`.
    pub grads: Vec<TensorId>,
    pub states: Vec<ParamState>,
    /// `[1 − β1ᵗ, 1 − β2ᵗ, lr]`.
    pub hyper: TensorId,
}

impl LmTrain {
    /// `[loss, p2…, m2…, v2…]`.
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.lm.loss];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
}

/// Graph input index of `t`.
pub fn input_index(g: &TensorGraph, t: TensorId) -> usize {
    match g.nodes()[t.index()].op {
        Op::Input(k) => k,
        _ => panic!("not an input"),
    }
}

/// One source coordinate of an [`ein`] arg.
#[derive(Clone, Copy)]
enum Ix {
    /// iteration coordinate `d`
    D(usize),
    /// a constant
    C(i64),
    /// `c − coordinate d` (a guarded read, so the backward inverts it)
    Flip(usize, i64),
}
use Ix::{Flip, C, D};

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

/// `out[i…] = Σ_{k…} f(args…)` over the space `out ++ red`.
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

/// `[n, n]` identity.
fn eye(g: &mut TensorGraph, n: usize) -> TensorId {
    let r = g.iota(&[n, n], 0);
    let c = g.iota(&[n, n], 1);
    g.map(&[r, c], |v| {
        let d = v[0] - v[1];
        select(lit(0.5) - d * d, ExprId::ONE, ExprId::ZERO)
    })
    .unwrap()
}

/// `x · wᵀ` over the last dim: `x [b, t, in]`, `w [out, in]`.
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

/// Rotate the pairs of `x4 [b, t, p, 2]` by the angle whose cosine and
/// sine `cs(v)` computes from the args after the two reads of `x4`:
/// `(x₀, x₁) → (c·x₀ − s·x₁, s·x₀ + c·x₁)`.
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

/// Additive causal mask `[t, t]` (0 on and below the diagonal).
/// `LM_BIDIR=1`: all zeros (bidirectional attention, spin and rope paths alike).
fn causal(g: &mut TensorGraph, t: usize) -> TensorId {
    if std::env::var("LM_BIDIR").as_deref() == Ok("1") {
        let z = g.iota(&[t, t], 0);
        return g.map(&[z], |_| ExprId::ZERO).unwrap();
    }
    tang_bench::ir_gpu::causal_mask_graph(g, t, t)
}

/// `x4 [b, t, f, n]` with every fiber scaled to unit length
/// (`SpinBlock::normalize_fibers`).
fn normalize_fibers(g: &mut TensorGraph, x4: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x4).iter().map(|d| d.n()).collect();
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let sq = ein(g, &s[..3], &s[3..], &[(x4, id4)], |v| v[0] * v[0]);
    ein(g, &s, &[], &[(x4, id4), (sq, &[D(0), D(1), D(2)])], |v| {
        v[0] / (v[1] + lit(1e-12)).sqrt()
    })
}

/// `(s1, s2)` of `plane_rotor_coeffs` at `ds = 1`: the rotor is
/// `I − s1·B + s2·B²`, turning by `cap·atan(ω/cap)`.
fn rotor_coefs(uu: ExprId, vv: ExprId, uv: ExprId) -> (ExprId, ExprId) {
    let w2 = uu * vv - uv * uv;
    let inv_c2 = 1.0 / (CAP * CAP);
    let big = w2 - lit(1e-8);
    // the large-ω branch on a safe argument, so neither it nor its
    // derivative is ever NaN where the series is selected
    let w2s = select(big, w2, lit(1e-8));
    let w = w2s.sqrt();
    let phi = lit(CAP) * (w / lit(CAP)).atan2(ExprId::ONE);
    let half = (phi * lit(0.5)).sin();
    let s1 = select(
        big,
        phi.sin() / w,
        lit(1.0) - lit(1.0 / 6.0 + inv_c2 / 3.0) * w2,
    );
    let s2 = select(
        big,
        lit(2.0) * half * half / w2s,
        lit(0.5) - lit(1.0 / 24.0 + inv_c2 / 3.0) * w2,
    );
    (s1, s2)
}

/// Moving frames `F_t = U_t·F_{t−1}` (`[b, t, f, n, n]`) of the plane
/// rotors of `u`, `v` (`[b, t, f, n]`).
fn frames_of(g: &mut TensorGraph, u: TensorId, v: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    let (b, t, f, n) = (s[0], s[1], s[2], s[3]);
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p3 = [b, t, f];
    let uu = ein(g, &p3, &[n], &[(u, id4), (u, id4)], |a| a[0] * a[1]);
    let vv = ein(g, &p3, &[n], &[(v, id4), (v, id4)], |a| a[0] * a[1]);
    let uv = ein(g, &p3, &[n], &[(u, id4), (v, id4)], |a| a[0] * a[1]);
    let eye_n = eye(g, n);
    let row: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let col: &[Ix] = &[D(0), D(1), D(2), D(4)];
    let p5 = [b, t, f, n, n];
    let rot = ein(
        g,
        &p5,
        &[],
        &[
            (u, row),
            (u, col),
            (v, row),
            (v, col),
            (uu, id3),
            (vv, id3),
            (uv, id3),
            (eye_n, &[D(3), D(4)]),
        ],
        |a| {
            let (s1, s2) = rotor_coefs(a[4], a[5], a[6]);
            a[7] + (s2 * a[6] - s1) * a[0] * a[3] + (s2 * a[6] + s1) * a[2] * a[1]
                - s2 * a[5] * a[0] * a[1]
                - s2 * a[4] * a[2] * a[3]
        },
    );
    // frames F_t = U_t·F_{t−1}, F_{−1} = I: the affine scan S_t = U_t·S_{t−1} + [t = 0]·U_t
    let pos = g.iota(&[t], 0);
    let first = ein(
        g,
        &p5,
        &[],
        &[(rot, &[D(0), D(1), D(2), D(3), D(4)]), (pos, &[D(1)])],
        |a| select(lit(0.5) - a[1], a[0], ExprId::ZERO),
    );
    let frames = g.linear_scan(rot, first, 1, false, false).unwrap();
    frames
}

/// Per-fiber linear map: `x4 [b, t, f, n]`, `w [f, n, n]`.
fn fiber_linear(g: &mut TensorGraph, x4: TensorId, w: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x4).iter().map(|d| d.n()).collect();
    ein(
        g,
        &s,
        &[s[3]],
        &[(x4, &[D(0), D(1), D(2), D(4)]), (w, &[D(2), D(3), D(4)])],
        |a| a[0] * a[1],
    )
}

/// One `SpinBlock` over `x [b, t, d]`. Returns its output and weights
/// `[conn_u, conn_v, precession, log_beta, log_alpha, catalyst_gate,
/// salience, anchor, master_normals]`.
fn spin_block(
    g: &mut TensorGraph,
    x: TensorId,
    fibers: usize,
    passes: usize,
    reflections: usize,
    ns_steps: usize,
    pass_count: Option<TensorId>,
    halt_eps: Option<TensorId>,
    qk: bool,
    opts: SpinOpts,
) -> (TensorId, Vec<TensorId>, TensorId, SettleDiag) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (f, n) = (fibers, d / fibers);
    let half = d / 2;
    assert!(
        d == f * n && n % 2 == 0,
        "d_model = fibers · even fiber_dim"
    );

    let conn_shape: &[usize] = if opts.connf { &[f, n, n] } else { &[d, d] };
    let conn_u = g.input(conn_shape);
    let conn_v = g.input(conn_shape);
    let precession = g.input(&[f, n * n]);
    let log_beta = g.input(&[f]);
    let log_alpha = g.input(&[f]);
    let catalyst_gate = g.input(&[half, d]);
    let salience = g.input(&[f, n]);
    let anchor = g.input(&[f, n]);
    let normals = g.input(&[reflections, d]);
    let mut weights = vec![
        conn_u,
        conn_v,
        precession,
        log_beta,
        log_alpha,
        catalyst_gate,
        salience,
        anchor,
        normals,
    ];
    let maps = qk.then(|| (g.input(&[f, n, n]), g.input(&[f, n, n])));
    if opts.nogate {
        weights.remove(5);
    }
    if let Some((wq, wk)) = maps {
        weights.extend([wq, wk]);
    }
    let extras: Vec<TensorId> = spin_extras(&opts, d, f, passes, reflections)
        .iter()
        .map(|(s, _)| g.input(s))
        .collect();
    weights.extend(&extras);
    let mut extra = extras.into_iter();
    let ff_w = (opts.ff > 0).then(|| {
        (
            extra.next().unwrap(),
            extra.next().unwrap(),
            extra.next().unwrap(),
        )
    });
    let wv = opts.vmap.then(|| extra.next().unwrap());
    let head_w = (opts.heads > 1).then(|| (extra.next().unwrap(), extra.next().unwrap()));
    // weights of each pass: (precession, log_beta, log_alpha, salience, anchor, normals, gate)
    let mut per_pass = vec![(
        precession,
        log_beta,
        log_alpha,
        salience,
        anchor,
        normals,
        catalyst_gate,
    )];
    for _ in 1..passes {
        let mut w = per_pass[0];
        if opts.untie & 1 != 0 {
            w.0 = extra.next().unwrap();
            w.1 = extra.next().unwrap();
            w.2 = extra.next().unwrap();
            w.3 = extra.next().unwrap();
            w.4 = extra.next().unwrap();
            w.5 = extra.next().unwrap();
        }
        if opts.untie & 2 != 0 {
            w.6 = extra.next().unwrap();
        }
        per_pass.push(w);
    }
    let decay_w = opts.decay.then(|| (extra.next().unwrap(), extra.next().unwrap()));
    let settle_w = (opts.settle && opts.settle_in > 0).then(|| extra.next().unwrap());
    let full_w = (opts.settle && opts.settle_full)
        .then(|| (extra.next().unwrap(), extra.next().unwrap(), extra.next().unwrap()));

    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p4 = [b, t, f, n];
    let p3 = [b, t, f];

    let x4 = g.reshape(x, &p4).unwrap();
    let mut psi = normalize_fibers(g, x4);

    // token rotors U_t = I − s1·B + s2·B², B = u vᵀ − v uᵀ
    let psi3 = g.reshape(psi, &[b, t, d]).unwrap();
    let (u, v) = if opts.connf {
        (fiber_linear(g, psi, conn_u), fiber_linear(g, psi, conn_v))
    } else {
        let u = linear_nt(g, psi3, conn_u);
        let v = linear_nt(g, psi3, conn_v);
        (g.reshape(u, &p4).unwrap(), g.reshape(v, &p4).unwrap())
    };
    let eye_n = eye(g, n);
    let frames = frames_of(g, u, v);

    // per-pass derived constants (N⁻¹, β, c, mixer matrix); shared when tied
    let derive = |g: &mut TensorGraph,
                  precession: TensorId,
                  log_beta: TensorId,
                  log_alpha: TensorId,
                  normals: TensorId,
                  scale: f64,
                  ascale: f64| {
        // N = I − (dt/2)·J, J = (P − Pᵀ)/2, and its inverse
        let prec = g.reshape(precession, &[f, n, n]).unwrap();
        let nmat = ein(
            g,
            &[f, n, n],
            &[],
            &[
                (prec, &[D(0), D(1), D(2)]),
                (prec, &[D(0), D(2), D(1)]),
                (eye_n, &[D(1), D(2)]),
            ],
            |a| a[2] - lit(scale * DT / 4.0) * (a[0] - a[1]),
        );
        let nd = g.detach(nmat).unwrap();
        let fro = ein(
            g,
            &[f],
            &[n, n],
            &[(nd, &[D(0), D(1), D(2)]), (eye_n, &[D(1), D(2)])],
            |a| (a[0] - a[1]) * (a[0] - a[1]),
        );
        let mut xinv = ein(
            g,
            &[f, n, n],
            &[],
            &[(nd, &[D(0), D(2), D(1)]), (fro, &[D(0)])],
            |a| a[0] / (lit(1.0) + a[1]),
        );
        // X ← X·(2I − N·X); the last step reads the live N: value N⁻¹, gradient −X·dN·X
        for step in 0..=ns_steps {
            let nm = if step == ns_steps { nmat } else { nd };
            let l: &[Ix] = &[D(0), D(1), D(3)];
            let r: &[Ix] = &[D(0), D(3), D(2)];
            let nx = ein(g, &[f, n, n], &[n], &[(nm, l), (xinv, r)], |a| a[0] * a[1]);
            let xnx = ein(g, &[f, n, n], &[n], &[(xinv, l), (nx, r)], |a| a[0] * a[1]);
            xinv = g.map(&[xinv, xnx], |a| lit(2.0) * a[0] - a[1]).unwrap();
        }
        let ninv = xinv;

        let beta = g.map(&[log_beta], |a| a[0].exp()).unwrap();
        let cfac = g.map(&[log_alpha], |a| lit(ascale * DT / 2.0) * a[0].exp()).unwrap();

        // mixer: the reflections composed, M = H_{R−1}…H_0, H_r = I − 2·v̂_r·v̂_rᵀ
        let wn = ein(g, &[reflections], &[d], &[(normals, &[D(0), D(1)])], |a| {
            a[0] * a[0]
        });
        let vhat = ein(
            g,
            &[reflections, d],
            &[],
            &[(normals, &[D(0), D(1)]), (wn, &[D(0)])],
            |a| a[0] / (a[1] + lit(1e-12)).sqrt(),
        );
        let mut mix = eye(g, d);
        for r in 0..reflections as i64 {
            let vm = ein(
                g,
                &[d],
                &[d],
                &[(vhat, &[C(r), D(1)]), (mix, &[D(1), D(0)])],
                |a| a[0] * a[1],
            );
            mix = ein(
                g,
                &[d, d],
                &[],
                &[(mix, &[D(0), D(1)]), (vhat, &[C(r), D(0)]), (vm, &[D(1)])],
                |a| a[0] - lit(2.0) * a[1] * a[2],
            );
        }
        (ninv, beta, cfac, mix)
    };
    let sched = |k: usize| (opts.damp_from / k as f64).powf(opts.damp_pow).min(1.0);
    let mut derived: Vec<(TensorId, TensorId, TensorId, TensorId)> = Vec::new();
    for (i, w) in per_pass.iter().enumerate() {
        let scale = if opts.dtk { sched(i + 1) } else { 1.0 };
        let d_i = if i > 0 && opts.untie & 1 == 0 && scale == 1.0 {
            derived[0]
        } else {
            derive(g, w.0, w.1, w.2, w.5, scale, scale)
        };
        derived.push(d_i);
    }
    let mask = causal(g, t);
    // running log-contraction C_t = Σ_{k≤t} softplus(w·ψ_k + b)
    let cum = decay_w.map(|(w, bias)| {
        assert!(opts.heads == 1, "decay: single-head attention only");
        let step = ein(
            g,
            &[b, t, f],
            &[n],
            &[(w, &[D(2), D(3)]), (psi, &[D(0), D(1), D(2), D(3)])],
            |a| a[0] * a[1],
        );
        let step = ein(
            g,
            &[b, t, f],
            &[],
            &[(step, &[D(0), D(1), D(2)]), (bias, &[D(2)])],
            |a| (lit(1.0) + (a[0] + a[1]).exp()).ln(),
        );
        ein(
            g,
            &[b, t, f],
            &[t],
            &[(step, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])],
            |a| a[0] * a[1].exp(),
        )
    });
    // one attention read: μ_i = F_i·(attention mean in the gauge + anchor), and the scores' logsumexp
    let attend = |g: &mut TensorGraph,
                  psi: TensorId,
                  salience: TensorId,
                  anchor: TensorId,
                  beta: TensorId,
                  mem: Option<TensorId>|
     -> (TensorId, Option<TensorId>) {
        // canonical gauge: ψ̄_t = F_tᵀ·ψ_t
        let bar = ein(
            g,
            &p4,
            &[n],
            &[
                (frames, &[D(0), D(1), D(2), D(4), D(3)]),
                (psi, &[D(0), D(1), D(2), D(4)]),
            ],
            |a| a[0] * a[1],
        );
        // keys and values: the current states, or (`settle_kref`) the fixed memory
        let (kbar, kpsi) = match mem {
            Some(m) => {
                let mb = ein(
                    g,
                    &p4,
                    &[n],
                    &[
                        (frames, &[D(0), D(1), D(2), D(4), D(3)]),
                        (m, &[D(0), D(1), D(2), D(4)]),
                    ],
                    |a| a[0] * a[1],
                );
                (mb, m)
            }
            None => (bar, psi),
        };
        let bar_v = match wv {
            Some(wv) => fiber_linear(g, kbar, wv),
            None => kbar,
        };
        let mut lse_out = None;
        let mu_bar = if let (Some((wq, wk, wvf)), Some(_)) = (full_w, mem) {
            // one read of the fixed table for the whole state
            let q3 = g.reshape(bar, &[b, t, d]).unwrap();
            let k3 = g.reshape(kbar, &[b, t, d]).unwrap();
            let q = linear_nt(g, q3, wq);
            let k = linear_nt(g, k3, wk);
            let v = linear_nt(g, k3, wvf);
            let v4 = g.reshape(v, &p4).unwrap();
            let sp = [b, t, t];
            let dot = ein(
                g,
                &sp,
                &[d],
                &[(q, &[D(0), D(1), D(3)]), (k, &[D(0), D(2), D(3)])],
                |a| a[0] * a[1],
            );
            // key salience, summed over the fibers
            let salj = ein(
                g,
                &[b, t],
                &[f, n],
                &[(salience, &[D(2), D(3)]), (kpsi, id4)],
                |a| a[0] * a[1],
            );
            let masked = ein(
                g,
                &sp,
                &[],
                &[(dot, id3), (beta, &[C(0)]), (mask, &[D(1), D(2)]), (salj, &[D(0), D(2)])],
                |a| a[0] * a[1] + a[2] + a[3],
            );
            let m = g.reduce(masked, 2, Monoid::max()).unwrap();
            let mb = g.broadcast(m, &sp).unwrap();
            let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
            let l = g.reduce(p, 2, Monoid::sum()).unwrap();
            if opts.diag {
                lse_out = Some(ein(
                    g,
                    &p3,
                    &[],
                    &[(m, &[D(0), D(1), C(0)]), (l, &[D(0), D(1), C(0)]), (beta, &[D(2)])],
                    |a| a[0] + a[1].ln() + lit(0.0) * a[2],
                ));
            }
            let o = ein(
                g,
                &p4,
                &[t],
                &[(p, &[D(0), D(1), D(4)]), (v4, &[D(0), D(4), D(2), D(3)])],
                |a| a[0] * a[1],
            );
            ein(
                g,
                &p4,
                &[],
                &[(o, id4), (l, &[D(0), D(1), C(0)]), (anchor, &[D(2), D(3)])],
                |a| a[0] / a[1] + a[2],
            )
        } else if let Some((metric, sal_h)) = head_w {
            let hh = opts.heads;
            // scores over (b, f, h, i, j): β_f·Σ_k m_fhk·ψ̄_ik·ψ̄_jk + (sal_f + sal_fh)·ψ_j
            let sp = [b, f, hh, t, t];
            let sal = ein(
                g,
                &[b, t, f, hh],
                &[n],
                &[
                    (salience, &[D(2), D(4)]),
                    (sal_h, &[D(2), D(3), D(4)]),
                    (psi, &[D(0), D(1), D(2), D(4)]),
                ],
                |a| (a[0] + a[1]) * a[2],
            );
            let dot = ein(
                g,
                &sp,
                &[n],
                &[
                    (bar, &[D(0), D(3), D(1), D(5)]),
                    (bar, &[D(0), D(4), D(1), D(5)]),
                    (metric, &[D(1), D(2), D(5)]),
                ],
                |a| a[0] * a[1] * a[2],
            );
            let id5: &[Ix] = &[D(0), D(1), D(2), D(3), D(4)];
            let masked = ein(
                g,
                &sp,
                &[],
                &[
                    (dot, id5),
                    (beta, &[D(1)]),
                    (sal, &[D(0), D(4), D(1), D(2)]),
                    (mask, &[D(3), D(4)]),
                ],
                |a| a[0] * a[1] + a[2] + a[3],
            );
            let m = g.reduce(masked, 4, Monoid::max()).unwrap();
            let mb = g.broadcast(m, &sp).unwrap();
            let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
            let l = g.reduce(p, 4, Monoid::sum()).unwrap();
            let pn = ein(
                g,
                &sp,
                &[],
                &[(p, id5), (l, &[D(0), D(1), D(2), D(3), C(0)])],
                |a| a[0] / a[1],
            );
            let o = ein(
                g,
                &p4,
                &[hh, t],
                &[
                    (pn, &[D(0), D(2), D(4), D(1), D(5)]),
                    (bar_v, &[D(0), D(5), D(2), D(3)]),
                ],
                |a| a[0] * a[1],
            );
            ein(
                g,
                &p4,
                &[],
                &[(o, id4), (anchor, &[D(2), D(3)])],
                |a| a[0] * lit(1.0 / hh as f64) + a[1],
            )
        } else {
                    let sal = ein(
                g,
                &p3,
                &[n],
                &[(salience, &[D(2), D(3)]), (kpsi, id4)],
                |a| a[0] * a[1],
            );
            // scores over (b, f, i, j): β·⟨ψ̄_i, ψ̄_j⟩ + salience·ψ_j, causal
            let sp = [b, f, t, t];
            let (bar_q, bar_k) = match maps {
                Some((wq, wk)) => (fiber_linear(g, bar, wq), fiber_linear(g, kbar, wk)),
                None => (bar, kbar),
            };
            let dot = ein(
                g,
                &sp,
                &[n],
                &[
                    (bar_q, &[D(0), D(2), D(1), D(4)]),
                    (bar_k, &[D(0), D(3), D(1), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            let mut margs: Vec<(TensorId, &[Ix])> = vec![
                (dot, id4),
                (beta, &[D(1)]),
                (sal, &[D(0), D(3), D(1)]),
                (mask, &[D(2), D(3)]),
            ];
            if let Some(c) = cum {
                margs.push((c, &[D(0), D(2), D(1)]));
                margs.push((c, &[D(0), D(3), D(1)]));
            }
            let dec_on = cum.is_some();
            let masked = ein(g, &sp, &[], &margs, |a| {
                let sc = a[0] * a[1] + a[2] + a[3];
                if dec_on { sc - (a[4] - a[5]) } else { sc }
            });
            let m = g.reduce(masked, 3, Monoid::max()).unwrap();
            let mb = g.broadcast(m, &sp).unwrap();
            let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
            let l = g.reduce(p, 3, Monoid::sum()).unwrap();
            if opts.diag {
                // logsumexp of the scores, [b, t, f]
                lse_out = Some(ein(
                    g,
                    &p3,
                    &[],
                    &[(m, &[D(0), D(2), D(1), C(0)]), (l, &[D(0), D(2), D(1), C(0)])],
                    |a| a[0] + a[1].ln(),
                ));
            }
            let o = ein(
                g,
                &p4,
                &[t],
                &[
                    (p, &[D(0), D(2), D(1), D(4)]),
                    (bar_v, &[D(0), D(4), D(2), D(3)]),
                ],
                |a| a[0] * a[1],
            );
            let mu_bar = ein(
                g,
                &p4,
                &[],
                &[
                    (o, id4),
                    (l, &[D(0), D(2), D(1), C(0)]),
                    (anchor, &[D(2), D(3)]),
                ],
                |a| a[0] / a[1] + a[2],
            );
            mu_bar
        };
        // back to fiber i: μ_i = F_i·(μ̄_i + anchor)
        let mu = ein(
            g,
            &p4,
            &[n],
            &[
                (frames, &[D(0), D(1), D(2), D(3), D(4)]),
                (mu_bar, &[D(0), D(1), D(2), D(4)]),
            ],
            |a| a[0] * a[1],
        );
        (mu, lse_out)
    };
    // y = Cayley(−dt·(J + α·μ∧ψ))·ψ
    let cayley = |g: &mut TensorGraph, psi: TensorId, mu: TensorId, ninv: TensorId, cfac: TensorId| -> TensorId {
        // z = (N − c·μψᵀ + c·ψμᵀ)⁻¹ψ by Woodbury, c = dt·α/2; y = 2z − ψ
        let nv: &[Ix] = &[D(2), D(3), D(4)];
        let vk: &[Ix] = &[D(0), D(1), D(2), D(4)];
        let av = ein(g, &p4, &[n], &[(ninv, nv), (mu, vk)], |a| a[0] * a[1]);
        let bv = ein(g, &p4, &[n], &[(ninv, nv), (psi, vk)], |a| a[0] * a[1]);
        let ma = ein(g, &p3, &[n], &[(mu, id4), (av, id4)], |a| a[0] * a[1]);
        let mbv = ein(g, &p3, &[n], &[(mu, id4), (bv, id4)], |a| a[0] * a[1]);
        let pa = ein(g, &p3, &[n], &[(psi, id4), (av, id4)], |a| a[0] * a[1]);
        let pb = ein(g, &p3, &[n], &[(psi, id4), (bv, id4)], |a| a[0] * a[1]);
        // c·S⁻¹·(μ·b, ψ·b), S = [[c·μa, c·μb + 1], [c·ψa − 1, c·ψb]]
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
                    let x = if second {
                        s11 * a[3] - s21 * a[1]
                    } else {
                        s22 * a[1] - s12 * a[3]
                    };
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
        let y = if opts.ll > 0.0 {
            let mp = ein(g, &p3, &[n], &[(mu, id4), (psi, id4)], |a| a[0] * a[1]);
            let ll = opts.ll;
            ein(
                g,
                &p4,
                &[],
                &[(y, id4), (psi, id4), (mu, id4), (mp, id3), (cfac, &[D(2)])],
                |a| {
                    let yl = a[1] + lit(2.0) * a[4] * (a[2] - a[3] * a[1]);
                    lit(1.0 - ll) * a[0] + lit(ll) * yl
                },
            )
        } else {
            y
        };
        y
    };
    // mixer, gate, feed-forward, renormalise
    let post_parts = |g: &mut TensorGraph, y: TensorId, mix: TensorId, catalyst_gate: TensorId| -> TensorId {
        // mixer, then the state-gated rotation of each pair, then back onto the spheres
        let mut post = g.reshape(y, &[b, t, d]).unwrap();
        let ff_hidden = |g: &mut TensorGraph, x3: TensorId, w1: TensorId, b1: TensorId| {
            let h = linear_nt(g, x3, w1);
            let h = add_bias(g, h, b1);
            g.map(&[h], |a| a[0] * (lit(1.0) / (lit(1.0) + (-a[0]).exp())))
                .unwrap()
        };
        if let (1, Some((w1, b1, w2))) = (opts.ff, ff_w) {
            // rotation-valued feed-forward: angles of the pairs (2k, 2k+1) of y
            let h = ff_hidden(g, post, w1, b1);
            let ang = linear_nt(g, h, w2);
            let y2 = g.reshape(post, &[b, t, half, 2]).unwrap();
            let r = givens(g, y2, &[(ang, id3)], |a| (a[0].cos(), a[0].sin()));
            post = g.reshape(r, &[b, t, d]).unwrap();
        }
        let mixed = linear_nt(g, post, mix);
        let rotated = if opts.nogate {
            mixed
        } else {
            let gate = linear_nt(g, post, catalyst_gate);
            let mixed = g.reshape(mixed, &[b, t, half, 2]).unwrap();
            givens(g, mixed, &[(gate, id3)], |a| {
                let th = a[0].tanh();
                (th.cos(), th.sin())
            })
        };
        let rotated = if let (2, Some((w1, b1, w2))) = (opts.ff, ff_w) {
            // additive feed-forward; the renormalisation below makes it a
            // rotation of each fiber in the plane (state, update)
            let r3 = g.reshape(rotated, &[b, t, d]).unwrap();
            let h = ff_hidden(g, r3, w1, b1);
            let down = linear_nt(g, h, w2);
            let sum = g.map(&[r3, down], |a| a[0] + a[1]).unwrap();
            g.reshape(sum, &p4).unwrap()
        } else {
            g.reshape(rotated, &p4).unwrap()
        };
        normalize_fibers(g, rotated)
    };
    if opts.settle {
        return settle_loop(
            g, psi, frames, per_pass[0], settle_w, passes, pass_count, halt_eps, opts, weights,
            &derive, &attend, &cayley, &post_parts,
        );
    }
    // the state after each window's own number of passes
    let mut stopped = psi;
    let mut rounds = Vec::new();
    for pass in 1..=passes {
        let (_, _, _, salience, anchor, _, catalyst_gate) = per_pass[pass - 1];
        let (ninv, beta, cfac, mix) = derived[pass - 1];
        let psi_old = psi;
        let (mu, _) = attend(g, psi, salience, anchor, beta, None);
        let y = cayley(g, psi, mu, ninv, cfac);
        psi = post_parts(g, y, mix, catalyst_gate);
        if opts.damp && sched(pass) < 1.0 {
            let gam = sched(pass);
            let blend = g
                .map(&[psi_old, psi], |a| a[0] + lit(gam) * (a[1] - a[0]))
                .unwrap();
            psi = normalize_fibers(g, blend);
        }
        stopped = match pass_count {
            Some(count) if pass > 1 => ein(
                g,
                &p4,
                &[],
                &[(psi, id4), (stopped, id4), (count, &[D(0)])],
                |a| select(a[2] - lit(pass as f64 - 0.5), a[0], a[1]),
            ),
            _ => psi,
        };
        if opts.deep > 0 {
            // deep supervision of the full-block passes
            rounds.push(g.reshape(psi, &[b, t, d]).unwrap());
            if opts.deep == 2 && pass < passes {
                psi = g.detach(psi).unwrap();
            }
        }
    }
    let dg = SettleDiag { rounds, ..Default::default() };
    (g.reshape(stopped, &[b, t, d]).unwrap(), weights, frames, dg)
}

type PassW = (TensorId, TensorId, TensorId, TensorId, TensorId, TensorId, TensorId);
type Derive<'a> =
    &'a dyn Fn(&mut TensorGraph, TensorId, TensorId, TensorId, TensorId, f64, f64) -> (TensorId, TensorId, TensorId, TensorId);
type Attend<'a> =
    &'a dyn Fn(&mut TensorGraph, TensorId, TensorId, TensorId, TensorId, Option<TensorId>) -> (TensorId, Option<TensorId>);
type Step<'a> = &'a dyn Fn(&mut TensorGraph, TensorId, TensorId, TensorId, TensorId) -> TensorId;
type Post<'a> = &'a dyn Fn(&mut TensorGraph, TensorId, TensorId, TensorId) -> TensorId;

/// The settling core (`SpinOpts::settle`). With `ψ⁰` the normalised block
/// input and frames from `ψ⁰`:
/// - once: `ψ ← normalize(FF(gate(mixer(R_J·ψ))))`, `R_J = Cayley(−dt·J)`
///   (`R_J = I` if the precession runs inside the loop), before the loop or
///   after it (`settle_post`);
/// - `passes` times, `k = 1..`: `μ_i = F_i·(attention mean in the gauge + anchor) + w_f·ψ_ref`,
///   `ψ ← normalize(Cayley(−dτ_k·(J·[inside] + α·μ∧ψ))·ψ)`, `dτ_k = settle_dt·dt·min(1, (damp_from/k)^damp_pow)`.
#[allow(clippy::too_many_arguments)]
fn settle_loop(
    g: &mut TensorGraph,
    psi0: TensorId,
    frames: TensorId,
    w: PassW,
    w_in: Option<TensorId>,
    passes: usize,
    pass_count: Option<TensorId>,
    halt_eps: Option<TensorId>,
    opts: SpinOpts,
    weights: Vec<TensorId>,
    derive: Derive,
    attend: Attend,
    cayley: Step,
    post_parts: Post,
) -> (TensorId, Vec<TensorId>, TensorId, SettleDiag) {
    let s: Vec<usize> = g.shape(psi0).iter().map(|d| d.n()).collect();
    let (b, t, f, n) = (s[0], s[1], s[2], s[3]);
    let p4 = [b, t, f, n];
    let p3 = [b, t, f];
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let (prec, lb, la, salience, anchor, normals, gate) = w;
    let (ninv1, beta, c0, mix) = derive(
        g,
        prec,
        lb,
        la,
        normals,
        if opts.settle_prec { 0.0 } else { 1.0 },
        0.0,
    );
    let once = |g: &mut TensorGraph, psi: TensorId| {
        let y = if opts.settle_prec {
            psi
        } else {
            cayley(g, psi, psi, ninv1, c0)
        };
        post_parts(g, y, mix, gate)
    };
    let psi_start = if opts.settle_post { psi0 } else { once(g, psi0) };
    let psi_ref = match (opts.settle_in, w_in) {
        (2, Some(wi)) => Some((psi0, wi)),
        (_, Some(wi)) => Some((psi_start, wi)),
        _ => None,
    };
    let alpha = g.map(&[la], |a| a[0].exp()).unwrap();
    let kref = opts.settle_kref.then_some(psi_start);
    let sched = |k: usize| opts.settle_dt * (opts.damp_from / k as f64).powf(opts.damp_pow).min(1.0);
    let mut consts: Vec<(f64, TensorId, TensorId)> = Vec::new();
    let mut diag = SettleDiag::default();
    let still_on = opts.still > 0.0 && !opts.diag;
    // query weights qw[b, t] = qmask / (number of query tokens), or 1/t without a mask
    let qw = opts.qmask.map(|qm| {
        let nq = ein(g, &[b], &[t], &[(qm, &[D(0), D(1)])], |a| a[0]);
        ein(g, &[b, t], &[], &[(qm, &[D(0), D(1)]), (nq, &[D(0)])], |a| a[0] / (a[1] + lit(1e-9)))
    });
    let qw = qw.unwrap_or_else(|| {
        let z = g.iota(&[b, t], 0);
        g.map(&[z], |_| lit(1.0 / t as f64)).unwrap()
    });
    let qw2: &[Ix] = &[D(0), D(1)];
    // mean over query tokens and fibers of alpha_f^2 * ||mu - <mu,psi>psi||^2, [b]
    let tq2 = |g: &mut TensorGraph, psi: TensorId, mu: TensorId| -> TensorId {
        let mp = ein(g, &p3, &[n], &[(mu, id4), (psi, id4)], |a| a[0] * a[1]);
        let res = ein(g, &p4, &[], &[(mu, id4), (psi, id4), (mp, id3)], |a| a[0] - a[2] * a[1]);
        let scale = 1.0 / f as f64;
        ein(g, &[b], &[t, f, n], &[(res, &[D(0), D(1), D(2), D(3)]), (alpha, &[D(2)]), (qw, qw2)], |a| {
            lit(scale) * a[2] * a[1] * a[1] * a[0] * a[0]
        })
    };
    // μ_raw with the input term (unclipped, used for all diagnostics and stillness loss),
    // μ_step bounded so dtau_k * alpha_f * ||mu_step|| = sc * DT * alpha_f * ||mu_step|| <= 0.9 < 1,
    // and (diag) per-token torque [b, t] (strictly on query tokens for window max), energy -<mu_raw,psi>,
    // and exact alpha-weighted full energy E = -lse/beta - <anchor, F^T psi> - w_in <psi_ref, psi>.
    let read = |g: &mut TensorGraph, psi: TensorId, sc: f64, diag: &mut SettleDiag| -> (TensorId, TensorId, Option<TensorId>) {
        let (mu0, lse) = attend(g, psi, salience, anchor, beta, kref);
        let mu_raw = match psi_ref {
            Some((r, wi)) => ein(g, &p4, &[], &[(mu0, id4), (r, id4), (wi, &[D(2)])], |a| {
                a[0] + a[2] * a[1]
            }),
            None => mu0,
        };
        let mu_step = if opts.settle_bound {
            let nm = ein(g, &p3, &[n], &[(mu_raw, id4)], |a| a[0] * a[0]);
            ein(g, &p4, &[], &[(mu_raw, id4), (nm, id3), (alpha, &[D(2)])], |a| {
                let step = lit(sc * DT) * a[2] * (a[1] + lit(1e-12)).sqrt();
                a[0] * select(step - lit(0.9), lit(0.9) / step, ExprId::ONE)
            })
        } else {
            mu_raw
        };
        if !opts.diag {
            return (mu_raw, mu_step, None);
        }
        let mp = ein(g, &p3, &[n], &[(mu_raw, id4), (psi, id4)], |a| a[0] * a[1]);
        let res = ein(g, &p4, &[], &[(mu_raw, id4), (psi, id4), (mp, id3)], |a| a[0] - a[2] * a[1]);
        let tq = ein(g, &p3, &[n], &[(res, id4)], |a| a[0] * a[0]);
        let tq = ein(g, &p3, &[], &[(tq, id3), (alpha, &[D(2)])], |a| a[1] * a[0].sqrt());
        let tq_tok = g.reduce(tq, 2, Monoid::max()).unwrap();
        let tq_tok = g.reshape(tq_tok, &[b, t]).unwrap();
        let tqm = match opts.qmask {
            Some(qm) => ein(g, &[b, t], &[], &[(tq_tok, qw2), (qm, qw2)], |a| a[0] * a[1]),
            None => tq_tok,
        };
        let tqw = g.reduce(tqm, 1, Monoid::max()).unwrap();
        let tqw = g.reshape(tqw, &[b]).unwrap();
        let scale = 1.0 / f as f64;
        let en = ein(g, &[b], &[t, f], &[(mp, id3), (qw, qw2)], |a| lit(-scale) * a[0] * a[1]);
        diag.torque.push(tqw);
        diag.energy.push(en);
        if let Some(l) = lse {
            let bar = ein(g, &p4, &[n], &[(frames, &[D(0), D(1), D(2), D(4), D(3)]), (psi, &[D(0), D(1), D(2), D(4)])], |a| {
                a[0] * a[1]
            });
            let anc = ein(g, &p3, &[n], &[(bar, id4), (anchor, &[D(2), D(3)])], |a| a[0] * a[1]);
            let inp = match psi_ref {
                Some((r, wi)) => ein(g, &p3, &[n], &[(r, id4), (psi, id4), (wi, &[D(2)])], |a| a[2] * a[0] * a[1]),
                None => {
                    let z = g.iota(&p3, 0);
                    g.map(&[z], |_| ExprId::ZERO).unwrap()
                }
            };
            let le = ein(
                g,
                &[b],
                &[t, f],
                &[(l, id3), (beta, &[D(2)]), (anc, id3), (inp, id3), (alpha, &[D(2)]), (qw, qw2)],
                |a| lit(scale) * a[5] * a[4] * (lit(0.0) - a[0] / a[1] - a[2] - a[3]),
            );
            diag.lse.push(le);
        }
        (mu_raw, mu_step, Some(tq_tok))
    };
    let mut psi = psi_start;
    let mut stopped = psi;
    let mut alive = None;
    let mut used = None;
    if opts.diag {
        // per query token: alive [b, t]
        let count = pass_count.expect("diag needs per_window");
        alive = Some(ein(g, &[b, t], &[], &[(count, &[D(0)])], |_| ExprId::ONE));
    }
    for k in 1..=passes {
        let sc = sched(k);
        let (ninv, cfac) = match consts.iter().find(|c| c.0 == sc) {
            Some(c) => (c.1, c.2),
            None => {
                let (ninv, _, cfac, _) = derive(
                    g,
                    prec,
                    lb,
                    la,
                    normals,
                    if opts.settle_prec { sc } else { 0.0 },
                    sc,
                );
                consts.push((sc, ninv, cfac));
                (ninv, cfac)
            }
        };
        let (mu_raw, mu_step, tq) = read(g, psi, sc, &mut diag);
        if still_on && k > 1 {
            let term = tq2(g, psi, mu_raw);
            diag.still.push(term);
        }
        let y = if opts.settle_jump { mu_step } else { cayley(g, psi, mu_step, ninv, cfac) };
        let y = normalize_fibers(g, y);
        if opts.deep > 0 {
            diag.rounds.push(y);
        }
        if let (Some(a), Some(tq)) = (alive, tq) {
            // step k is taken by a token if it is alive, k <= count, and (k >= 2) its torque after
            // k - 1 steps is still >= eps: every token takes the first step
            let (count, eps) = (pass_count.unwrap(), halt_eps.unwrap());
            let first = k == 1;
            let a2 = ein(
                g,
                &[b, t],
                &[],
                &[(a, qw2), (tq, qw2), (eps, &[C(0)]), (count, &[D(0)])],
                |v| {
                    let tq = if opts.halt_step { lit(sc) * v[1] } else { v[1] };
                    let go = if first { ExprId::ONE } else { select(tq - v[2], ExprId::ONE, ExprId::ZERO) };
                    v[0] * go * select(v[3] - lit(k as f64 - 0.5), ExprId::ONE, ExprId::ZERO)
                },
            );
            alive = Some(a2);
            used = Some(match used {
                Some(u) => g.map(&[u, a2], |v| v[0] + v[1]).unwrap(),
                None => a2,
            });
            stopped = ein(g, &p4, &[], &[(y, id4), (stopped, id4), (a2, qw2)], |v| {
                select(v[2] - lit(0.5), v[0], v[1])
            });
        } else {
            stopped = match pass_count {
                Some(count) if k > 1 => ein(
                    g,
                    &p4,
                    &[],
                    &[(y, id4), (stopped, id4), (count, &[D(0)])],
                    |v| select(v[2] - lit(k as f64 - 0.5), v[0], v[1]),
                ),
                _ => y,
            };
        }
        psi = if opts.deep == 2 { g.detach(y).unwrap() } else { y };
    }
    if still_on {
        let (mu_raw, _, _) = read(g, psi, sched(passes + 1), &mut diag);
        let term = tq2(g, psi, mu_raw);
        diag.still.push(term);
    }
    let rounds = std::mem::take(&mut diag.rounds);
    for y in rounds {
        let o = if opts.settle_post { once(g, y) } else { y };
        diag.rounds.push(g.reshape(o, &[b, t, f * n]).unwrap());
    }
    if opts.diag {
        read(g, psi, sched(passes + 1), &mut diag);
        diag.used = used;
        let sq = ein(g, &p3, &[n], &[(stopped, id4)], |a| a[0] * a[0]);
        let dev = g
            .map(&[sq], |a| {
                let e = a[0].sqrt() - lit(1.0);
                (e * e).sqrt()
            })
            .unwrap();
        let dev = g.reshape(dev, &[b, t * f]).unwrap();
        let dev = g.reduce(dev, 1, Monoid::max()).unwrap();
        diag.norm_dev = Some(g.reshape(dev, &[b]).unwrap());
    }
    let out = if opts.settle_post { once(g, stopped) } else { stopped };
    (g.reshape(out, &[b, t, f * n]).unwrap(), weights, frames, diag)
}

/// `rms(x)·w` over the last dim (`tang_train::RMSNorm`, eps `1e-6`).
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

/// `x [.., d]` with every row scaled to unit length (rank 2 or 3).
fn normalize_rows(g: &mut TensorGraph, x: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let r = s.len();
    let id: Vec<Ix> = (0..r).map(D).collect();
    let sq = ein(g, &s[..r - 1], &s[r - 1..], &[(x, &id)], |v| v[0] * v[0]);
    ein(g, &s, &[], &[(x, &id), (sq, &id[..r - 1])], |v| v[0] / (v[1] + lit(1e-12)).sqrt())
}

/// Softmax-weighted read: `out[b,i,e] = Σ_j softmax_j(exp(beta[c]) · Σ_d q[b,i,d] k[b?,j,d]) · v[b?,j,e]`.
/// `k_batched`: `k` and `v` are `[b, n, d]` (else `[n, d]`, shared over the batch).
fn soft_read(g: &mut TensorGraph, q: TensorId, k: TensorId, v: TensorId, beta: TensorId, c: i64, k_batched: bool) -> TensorId {
    let qs: Vec<usize> = g.shape(q).iter().map(|d| d.n()).collect();
    let ks: Vec<usize> = g.shape(k).iter().map(|d| d.n()).collect();
    let (b, t, d) = (qs[0], qs[1], qs[2]);
    let n = ks[ks.len() - 2];
    let e = *g.shape(v).last().unwrap();
    let e = e.n();
    let kix: &[Ix] = if k_batched { &[D(0), D(2), D(3)] } else { &[D(2), D(3)] };
    let sc = ein(g, &[b, t, n], &[d], &[(q, &[D(0), D(1), D(3)]), (k, kix), (beta, &[C(c)])], |a| a[0] * a[1] * a[2].exp());
    let m = g.reduce(sc, 2, Monoid::max()).unwrap();
    let mb = g.broadcast(m, &[b, t, n]).unwrap();
    let p = g.map(&[sc, mb], |a| (a[0] - a[1]).exp()).unwrap();
    let l = g.reduce(p, 2, Monoid::sum()).unwrap();
    let vix: &[Ix] = if k_batched { &[D(0), D(3), D(2)] } else { &[D(3), D(2)] };
    let o = ein(g, &[b, t, e], &[n], &[(p, &[D(0), D(1), D(3)]), (v, vix)], |a| a[0] * a[1]);
    // `reduce` keeps the reduced axis (size 1)
    ein(g, &[b, t, e], &[], &[(o, &[D(0), D(1), D(2)]), (l, &[D(0), D(1), C(0)])], |a| a[0] / a[1])
}

/// [`Arch::Ptr`]. Weights `[w1 [2d, d], w2 [d, 2d], wk, wq [d, d], (wv [d, d] without double),
/// (code [vocab, d] with cleanup), beta [2]]`. Returns the final state, the weights, the state after every round.
fn ptr_core(
    g: &mut TensorGraph,
    h0: TensorId,
    vocab: usize,
    passes: usize,
    double: bool,
    cleanup: bool,
    pass_count: Option<TensorId>,
) -> (TensorId, Vec<TensorId>, Vec<TensorId>) {
    let hs: Vec<usize> = g.shape(h0).iter().map(|d| d.n()).collect();
    let (b, t, d) = (hs[0], hs[1], hs[2]);
    let (w1, w2, wk, wq) = (g.input(&[2 * d, d]), g.input(&[d, 2 * d]), g.input(&[d, d]), g.input(&[d, d]));
    let mut w = vec![w1, w2, wk, wq];
    let wv = (!double).then(|| g.input(&[d, d]));
    w.extend(wv);
    let code = cleanup.then(|| g.input(&[vocab, d]));
    w.extend(code);
    let beta = g.input(&[2]);
    w.push(beta);
    // initial state: the embedding plus a SiLU MLP, unit norm
    let a = linear_nt(g, h0, w1);
    let a = g.map(&[a], |v| v[0] / (lit(1.0) + (-v[0]).exp())).unwrap();
    let a = linear_nt(g, a, w2);
    let s0 = g.map(&[h0, a], |v| v[0] + v[1]).unwrap();
    let mut s = normalize_rows(g, s0);
    let kn = {
        let k = linear_nt(g, h0, wk);
        normalize_rows(g, k)
    };
    let vfix = wv.map(|wv| {
        let v = linear_nt(g, h0, wv);
        normalize_rows(g, v)
    });
    let cn = code.map(|c| normalize_rows(g, c));
    let mut stopped = s;
    let mut rounds = Vec::new();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    for r in 1..=passes {
        let q = {
            let q = linear_nt(g, s, wq);
            normalize_rows(g, q)
        };
        let val = vfix.unwrap_or(s);
        let mut new = soft_read(g, q, kn, val, beta, 0, true);
        if let Some(cn) = cn {
            let z = normalize_rows(g, new);
            new = soft_read(g, z, cn, cn, beta, 1, false);
        }
        s = normalize_rows(g, new);
        stopped = match pass_count {
            Some(count) if r > 1 => ein(g, &[b, t, d], &[], &[(s, id3), (stopped, id3), (count, &[D(0)])], |a| {
                select(a[2] - lit(r as f64 - 0.5), a[0], a[1])
            }),
            _ => s,
        };
        rounds.push(s);
    }
    (stopped, w, rounds)
}

/// [`Arch::Bind`] (Item B: Spin rotational binding + unbind + cleanup).
/// Each token `j` produces unit 2D spinor pairs `k_j in (S^1)^{d/2}` (an invertible `SO(2)^{d/2}`
/// rotation), unit value `v_j in S^{d-1}`, and a learned write gate `g_j in (0, 1)`. All pairs are
/// superposed into ONE fixed-size memory vector `M_b = sum_j g_j R(k_j) v_j` per window (no table
/// attention during hops). Each hop unbinds with the exact inverse rotation `u = R(q(s))^T M_b` and
/// optionally snaps onto a learned unit-norm codebook `C` via one modern-Hopfield softmax step.
/// Weights: `[wk, wv, wq, ws ([f, n, n]), bk, bv, bq, bs ([d]), wg ([d]), bg ([1]), (code [vocab, d], beta [1])]`.
fn bind_core(
    g: &mut TensorGraph,
    h0: TensorId,
    vocab: usize,
    fibers: usize,
    passes: usize,
    cleanup: bool,
    pass_count: Option<TensorId>,
) -> (TensorId, Vec<TensorId>, Vec<TensorId>) {
    let hs: Vec<usize> = g.shape(h0).iter().map(|d| d.n()).collect();
    let (b, t, d) = (hs[0], hs[1], hs[2]);
    let f = fibers.max(1);
    let n = d / f;
    let p = d / 2;
    assert!(d == f * n && d % 2 == 0, "bind: d_model = fibers * n and even");
    let wk = g.input(&[f, n, n]);
    let wv = g.input(&[f, n, n]);
    let wq = g.input(&[f, n, n]);
    let ws = g.input(&[f, n, n]);
    let bk = g.input(&[d]);
    let bv = g.input(&[d]);
    let bq = g.input(&[d]);
    let bs = g.input(&[d]);
    let wg = g.input(&[d]);
    let bg = g.input(&[1]);
    let mut w = vec![wk, wv, wq, ws, bk, bv, bq, bs, wg, bg];
    let code = cleanup.then(|| g.input(&[vocab, d]));
    let beta = cleanup.then(|| g.input(&[1]));
    w.extend(code);
    w.extend(beta);

    let blk = |g: &mut TensorGraph, x: TensorId, wm: TensorId, bi: TensorId| -> TensorId {
        let x4 = g.reshape(x, &[b, t, f, n]).unwrap();
        let y4 = fiber_linear(g, x4, wm);
        let y3 = g.reshape(y4, &[b, t, d]).unwrap();
        add_bias(g, y3, bi)
    };
    let to_spinors = |g: &mut TensorGraph, x: TensorId| -> TensorId {
        let x4 = g.reshape(x, &[b, t, p, 2]).unwrap();
        let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
        let sq = ein(g, &[b, t, p], &[2], &[(x4, id4)], |a| a[0] * a[0]);
        ein(g, &[b, t, p, 2], &[], &[(x4, id4), (sq, &[D(0), D(1), D(2)])], |a| {
            a[0] / (a[1] + lit(1e-12)).sqrt()
        })
    };
    let parity = g.iota(&[2], 0);
    // Exact SO(2)^{d/2} forward bind: (c*v0 - s*v1, s*v0 + c*v1)
    let k_raw = blk(g, h0, wk, bk);
    let k_cs = to_spinors(g, k_raw);
    let v_raw = blk(g, h0, wv, bv);
    let v = normalize_rows(g, v_raw);
    let v4 = g.reshape(v, &[b, t, p, 2]).unwrap();
    let bound = ein(
        g,
        &[b, t, p, 2],
        &[],
        &[
            (v4, &[D(0), D(1), D(2), D(3)]),
            (v4, &[D(0), D(1), D(2), Flip(3, 1)]),
            (k_cs, &[D(0), D(1), D(2), C(0)]),
            (k_cs, &[D(0), D(1), D(2), C(1)]),
            (parity, &[D(3)]),
        ],
        |a| a[0] * a[2] + (lit(2.0) * a[4] - lit(1.0)) * a[3] * a[1],
    );
    // Write gate per token: sigmoid(wg · h0 + bg)
    let g_dot = ein(g, &[b, t], &[d], &[(h0, &[D(0), D(1), D(2)]), (wg, &[D(2)])], |a| a[0] * a[1]);
    let gate = ein(g, &[b, t], &[], &[(g_dot, &[D(0), D(1)]), (bg, &[C(0)])], |a| {
        lit(1.0) / (lit(1.0) + (-(a[0] + a[1])).exp())
    });
    // Single fixed-size superposition memory per window: mem[b, p, 2] = sum_t gate[b, t] * bound[b, t, p, 2]
    let mem = ein(
        g,
        &[b, p, 2],
        &[t],
        &[(gate, &[D(0), D(3)]), (bound, &[D(0), D(3), D(1), D(2)])],
        |a| a[0] * a[1],
    );
    let s0 = blk(g, h0, ws, bs);
    let mut s = normalize_rows(g, s0);
    let cn = code.map(|c| normalize_rows(g, c));
    let mut stopped = s;
    let mut rounds = Vec::new();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    for r in 1..=passes {
        let q_raw = blk(g, s, wq, bq);
        let q_cs = to_spinors(g, q_raw);
        // Exact inverse rotation R(q)^T * mem: (c*m0 + s*m1, -s*m0 + c*m1)
        let u4 = ein(
            g,
            &[b, t, p, 2],
            &[],
            &[
                (mem, &[D(0), D(2), D(3)]),
                (mem, &[D(0), D(2), Flip(3, 1)]),
                (q_cs, &[D(0), D(1), D(2), C(0)]),
                (q_cs, &[D(0), D(1), D(2), C(1)]),
                (parity, &[D(3)]),
            ],
            |a| a[0] * a[2] + (lit(1.0) - lit(2.0) * a[4]) * a[3] * a[1],
        );
        let u = g.reshape(u4, &[b, t, d]).unwrap();
        let u_hat = normalize_rows(g, u);
        s = if let (Some(cn), Some(bt)) = (cn, beta) {
            let clean = soft_read(g, u_hat, cn, cn, bt, 0, false);
            normalize_rows(g, clean)
        } else {
            u_hat
        };
        stopped = match pass_count {
            Some(count) if r > 1 => ein(g, &[b, t, d], &[], &[(s, id3), (stopped, id3), (count, &[D(0)])], |a| {
                select(a[2] - lit(r as f64 - 0.5), a[0], a[1])
            }),
            _ => s,
        };
        rounds.push(s);
    }
    (stopped, w, rounds)
}

/// One `RopeRmsSwigluBlock` over `x [b, t, d]`. Returns its output and
/// weights `[rms1, wq, wk, wv, wo, rms2, w_gate, b_gate, w_up, b_up,
/// w_down, b_down]`.
fn rope_block(
    g: &mut TensorGraph,
    x: TensorId,
    tables: Option<(TensorId, TensorId)>,
    frame: Option<(usize, bool)>,
    heads: usize,
    shared: Option<&[TensorId]>,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let ff = 2 * d;
    // weights: new inputs, or (a looped block) those of the first application
    let mut slot = 0;
    let mut inp = |g: &mut TensorGraph, shape: &[usize]| {
        slot += 1;
        match shared {
            Some(w) => w[slot - 1],
            None => g.input(shape),
        }
    };
    let rms1 = inp(g, &[d]);
    let wq = inp(g, &[d, d]);
    let wk = inp(g, &[d, d]);
    let wv = inp(g, &[d, d]);
    let wo = inp(g, &[d, d]);
    let rms2 = inp(g, &[d]);
    let w_gate = inp(g, &[ff, d]);
    let b_gate = inp(g, &[ff]);
    let w_up = inp(g, &[ff, d]);
    let b_up = inp(g, &[ff]);
    let w_down = inp(g, &[d, ff]);
    let b_down = inp(g, &[d]);
    let mut weights = vec![
        rms1, wq, wk, wv, wo, rms2, w_gate, b_gate, w_up, b_up, w_down, b_down,
    ];
    let id3: &[Ix] = &[D(0), D(1), D(2)];

    let h1 = rmsnorm(g, x, rms1);
    let mut q = linear_nt(g, h1, wq);
    let mut k = linear_nt(g, h1, wk);
    let v = linear_nt(g, h1, wv);
    if let Some((cos, sin)) = tables {
        let table: &[Ix] = &[D(1), D(2)];
        let rope = |g: &mut TensorGraph, y: TensorId| {
            let y = g.reshape(y, &[b, t, d / 2, 2]).unwrap();
            let y = givens(g, y, &[(cos, table), (sin, table)], |a| (a[0], a[1]));
            g.reshape(y, &[b, t, d]).unwrap()
        };
        (q, k) = (rope(g, q), rope(g, k));
    }
    // frames from the normed input; queries and keys in the gauge F_tᵀ·
    let mut frame_read = None;
    if let Some((f, use_anchor)) = frame {
        let n = d / f;
        assert!(d == f * n && n % 2 == 0, "d_model = fibers · even fiber_dim");
        let p4 = [b, t, f, n];
        let conn_u = g.input(&[f, n, n]);
        let conn_v = g.input(&[f, n, n]);
        let anchor = g.input(&[f, n]);
        weights.extend([conn_u, conn_v, anchor]);
        let h4 = g.reshape(h1, &p4).unwrap();
        let unit = normalize_fibers(g, h4);
        let u = fiber_linear(g, unit, conn_u);
        let vv = fiber_linear(g, unit, conn_v);
        let frames = frames_of(g, u, vv);
        let to_gauge = |g: &mut TensorGraph, y: TensorId| {
            let y4 = g.reshape(y, &p4).unwrap();
            let bar = ein(
                g,
                &p4,
                &[n],
                &[
                    (frames, &[D(0), D(1), D(2), D(4), D(3)]),
                    (y4, &[D(0), D(1), D(2), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            g.reshape(bar, &[b, t, d]).unwrap()
        };
        (q, k) = (to_gauge(g, q), to_gauge(g, k));
        if use_anchor {
            let fa = ein(
                g,
                &p4,
                &[n],
                &[
                    (frames, &[D(0), D(1), D(2), D(3), D(4)]),
                    (anchor, &[D(2), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            frame_read = Some(g.reshape(fa, &[b, t, d]).unwrap());
        }
    }
    let dh = d / heads;
    assert!(d == heads * dh, "d_model = heads · head_dim");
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
        &[
            (q4, &[D(0), D(2), D(1), D(4)]),
            (k4, &[D(0), D(3), D(1), D(4)]),
        ],
        |a| a[0] * a[1],
    );
    let mask = causal(g, t);
    let scale = 1.0 / (dh as f64).sqrt();
    let masked = ein(g, &sp, &[], &[(scores, id4), (mask, &[D(2), D(3)])], |a| {
        a[0] * lit(scale) + a[1]
    });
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
    let attn = linear_nt(g, ctx, wo);
    // the frame read-out goes through the same output map (added after it:
    // wo·(ctx + F·anchor) = wo·ctx + wo·F·anchor)
    let attn = match frame_read {
        Some(fa) => {
            let read = linear_nt(g, fa, wo);
            g.map(&[attn, read], |a| a[0] + a[1]).unwrap()
        }
        None => attn,
    };
    let r1 = g.map(&[x, attn], |a| a[0] + a[1]).unwrap();
    let h2 = rmsnorm(g, r1, rms2);
    let gate = linear_nt(g, h2, w_gate);
    let gate = add_bias(g, gate, b_gate);
    let up = linear_nt(g, h2, w_up);
    let up = add_bias(g, up, b_up);
    let act = g
        .map(&[gate, up], |a| {
            a[0] * (lit(1.0) / (lit(1.0) + (-a[0]).exp())) * a[1]
        })
        .unwrap();
    let down = linear_nt(g, act, w_down);
    let down = add_bias(g, down, b_down);
    let out = g.map(&[r1, down], |a| a[0] + a[1]).unwrap();
    (out, weights)
}

/// Embedding, `layers` blocks, linear head, next-token cross-entropy.
pub fn lm_forward(dims: &LmDims) -> LmGraph {
    let LmDims {
        arch,
        vocab,
        d_model: d,
        layers,
        batch: b,
        seq: t,
        heads,
        loop_fibers,
        loop_layers,
        deep_step,
        deep_rw,
        pair,
    } = *dims;
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let mask = g.input(&[b, t]);
    let pairs = (loop_fibers > 0).then(|| g.input(&[b, t, t]));
    let mut loop_frames: Vec<TensorId> = Vec::new();
    let pass_count = matches!(
        arch,
        Arch::Spin {
            per_window: true,
            ..
        } | Arch::Ptr {
            per_window: true,
            ..
        } | Arch::Bind {
            per_window: true,
            ..
        } | Arch::Rope {
            per_window: true,
            ..
        }
    )
    .then(|| g.input(&[b]));
    let halt_eps = matches!(arch, Arch::Spin { opts, .. } if opts.diag).then(|| g.input(&[1]));
    let qmask = matches!(arch, Arch::Spin { opts, .. } if opts.settle && (opts.diag || opts.still > 0.0))
        .then(|| g.input(&[b, t]));
    let mut diag = Vec::new();
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut consts = Vec::new();
    let mut emb2 = None;
    let mut h = if pair {
        // E_full[c] = E[c mod V] + E2[c div V], from constant one-hot maps
        let vv = vocab * vocab;
        let (oa, ob) = (g.input(&[vv, vocab]), g.input(&[vv, vocab]));
        let hot = |f: &dyn Fn(usize) -> usize| -> Vec<f64> {
            (0..vv * vocab).map(|j| (f(j / vocab) == j % vocab) as u8 as f64).collect()
        };
        consts.push((oa, hot(&|c| c % vocab)));
        consts.push((ob, hot(&|c| c / vocab)));
        let e2 = g.input(&[vocab, d]);
        emb2 = Some(e2);
        let ia: &[Ix] = &[D(0), D(2)];
        let full = ein(&mut g, &[vv, d], &[vocab], &[(oa, ia), (emb, &[D(2), D(1)]), (ob, ia), (e2, &[D(2), D(1)])], |a| {
            a[0] * a[1] + a[2] * a[3]
        });
        g.gather(full, 0, tokens, false).unwrap()
    } else {
        g.gather(emb, 0, tokens, false).unwrap()
    };
    let mut boundaries = Vec::new();
    // `LM_NOPE=1`: no RoPE rotation on the transformer path (positions carry nothing)
    let nope = std::env::var("LM_NOPE").as_deref() == Ok("1");
    let with_rope = !nope && matches!(arch, Arch::Rope { .. } | Arch::Frame { rope: true, .. });
    let tables = with_rope.then(|| {
        let half = d / 2;
        let (cos, sin) = (g.input(&[t, half]), g.input(&[t, half]));
        let table = |f: fn(f64) -> f64| -> Vec<f64> {
            (0..t * half)
                .map(|j| {
                    let (pos, i) = (j / half, (j % half) % (half / heads));
                    f(pos as f64 / ROPE_BASE.powf(2.0 * i as f64 / (d / heads) as f64))
                })
                .collect()
        };
        consts.push((cos, table(f64::cos)));
        consts.push((sin, table(f64::sin)));
        (cos, sin)
    });
    let looped = match arch {
        Arch::Rope { loops, inject, deep, attr, .. } if loops > 0 => Some((loops, inject, deep, attr)),
        _ => None,
    };
    let mut deep_states: Vec<TensorId> = Vec::new();
    let mut still_terms: Vec<TensorId> = Vec::new();
    let mut still_lambda = 0.0f64;
    if let Some((loops, inject, deep, attr)) = looped {
        assert!(attr < layers, "LM_ATTR < LM_LAYERS");
        for _ in 0..attr {
            let (out, w) = rope_block(&mut g, h, tables, None, heads, None);
            params.extend(&w);
            h = out;
            boundaries.push(h);
        }
        let e0 = h;
        let mut shared: Vec<Vec<TensorId>> = Vec::new();
        let mut stopped = h;
        for r in 1..=loops {
            if attr > 0 {
                if r > 1 {
                    let s = g.detach(h).unwrap();
                    h = g.map(&[s, e0], |a| a[0] + a[1]).unwrap();
                }
            } else if inject && r > 1 {
                h = g.map(&[h, e0], |a| a[0] + a[1]).unwrap();
            }
            for layer in attr..layers {
                let sh = shared.get(layer - attr).cloned();
                let (out, w) = rope_block(&mut g, h, tables, None, heads, sh.as_deref());
                if r == 1 {
                    params.extend(&w);
                    shared.push(w);
                }
                h = out;
                boundaries.push(h);
            }
            if deep > 0 {
                deep_states.push(h);
            }
            if deep == 2 && r < loops {
                h = g.detach(h).unwrap();
            }
            stopped = match pass_count {
                Some(count) if r > 1 => ein(
                    &mut g,
                    &[b, t, d],
                    &[],
                    &[
                        (h, &[D(0), D(1), D(2)]),
                        (stopped, &[D(0), D(1), D(2)]),
                        (count, &[D(0)]),
                    ],
                    |a| select(a[2] - lit(r as f64 - 0.5), a[0], a[1]),
                ),
                _ => h,
            };
        }
        h = stopped;
    }
    let is_ptr = matches!(arch, Arch::Ptr { .. } | Arch::Bind { .. });
    if let Arch::Ptr { passes, double, cleanup, deep, .. } = arch {
        let (out, w, rounds) = ptr_core(&mut g, h, vocab, passes, double, cleanup, pass_count);
        params.extend(w);
        h = out;
        boundaries.push(h);
        if deep > 0 {
            deep_states = rounds;
        }
    }
    if let Arch::Bind { fibers, passes, cleanup, deep, .. } = arch {
        let (out, w, rounds) = bind_core(&mut g, h, vocab, fibers, passes, cleanup, pass_count);
        params.extend(w);
        h = out;
        boundaries.push(h);
        if deep > 0 {
            deep_states = rounds;
        }
    }
    for layer in 0..if looped.is_some() || is_ptr { 0 } else { layers } {
        let (out, w) = match arch {
            Arch::Spin {
                fibers,
                passes,
                reflections,
                ns_steps,
                qk,
                mut opts,
                ..
            } => {
                opts.qmask = qmask;
                if layer + 1 < layers {
                    opts.deep = 0;
                }
                let (passes, pass_count) = if opts.settle_last && layer + 1 < layers {
                    match pass_count {
                        Some(c) => (
                            passes,
                            Some(g.map(&[c], |a| select(a[0] - lit(1.0), ExprId::ONE, a[0])).unwrap()),
                        ),
                        None => (1, None),
                    }
                } else {
                    (passes, pass_count)
                };
                let (out, w, fr, dg) = spin_block(
                    &mut g,
                    h,
                    fibers,
                    passes,
                    reflections,
                    ns_steps,
                    pass_count,
                    halt_eps,
                    qk,
                    opts,
                );
                if opts.deep > 0 {
                    deep_states = dg.rounds.clone();
                    still_terms = dg.still.clone();
                    still_lambda = opts.still;
                }
                diag.push(dg);
                if (loop_layers >> layer) & 1 == 1 {
                    loop_frames.push(fr);
                }
                (out, w)
            }
            Arch::Rope { .. } => rope_block(&mut g, h, tables, None, heads, None),
            Arch::Ptr { .. } | Arch::Bind { .. } => unreachable!(),
            Arch::Frame { fibers, anchor, .. } => rope_block(&mut g, h, tables, Some((fibers, anchor)), heads, None),
        };
        params.extend(w);
        h = out;
        boundaries.push(h);
    }
    let w_head = g.input(&[vocab, d]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    params.extend(emb2);
    let born = match arch {
        Arch::Spin { opts, fibers, .. } if opts.born > 0 => Some((opts.born, fibers)),
        _ => None,
    };
    let readout = |g: &mut TensorGraph, h: TensorId, targets: TensorId| -> (TensorId, TensorId, TensorId) {
    let logits = match born {
        None => {
            let logits = linear_nt(g, h, w_head);
            add_bias(g, logits, b_head)
        }
        Some((kind, f)) => {
            // squared overlaps per fiber: o[b,t,v,f] = ⟨w_vf, ψ_f⟩
            let n = d / f;
            let h4 = g.reshape(h, &[b, t, f, n]).unwrap();
            let w3 = g.reshape(w_head, &[vocab, f, n]).unwrap();
            let o = ein(
                g,
                &[b, t, vocab, f],
                &[n],
                &[
                    (h4, &[D(0), D(1), D(3), D(4)]),
                    (w3, &[D(2), D(3), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
            if kind == 1 {
                let sq = ein(g, &[b, t, vocab], &[f], &[(o, id4)], |a| a[0] * a[0]);
                ein(
                    g,
                    &[b, t, vocab],
                    &[],
                    &[(sq, &[D(0), D(1), D(2)]), (b_head, &[D(2)])],
                    |a| (a[0] + lit(1e-6)).ln() + a[1],
                )
            } else {
                let lg = ein(g, &[b, t, vocab], &[f], &[(o, id4)], |a| {
                    (a[0] * a[0] + lit(1e-6)).ln()
                });
                add_bias(g, lg, b_head)
            }
        }
    };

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
    let nll = ein(
        g,
        &[b, t],
        &[],
        &[(m, top), (sum, id2), (picked, id2)],
        |a| a[0] + a[1].ln() - a[2],
    );
    let loss = ein(
        g,
        &[1],
        &[b, t],
        &[(nll, &[D(1), D(2)]), (mask, &[D(1), D(2)])],
        |a| a[0] * a[1] / lit(t as f64),
    );
    (logits, nll, loss)
    };
    let (logits, nll, loss) = readout(&mut g, h, targets);
    let mut round_targets: Vec<TensorId> = Vec::new();
    let mut round_w: Vec<TensorId> = Vec::new();
    let loss = if deep_states.is_empty() {
        loss
    } else {
        // deep supervision: mean of the read-out loss over the rounds
        let w = 1.0 / deep_states.len() as f64;
        let mut total: Option<TensorId> = None;
        for (i, &st) in deep_states.iter().enumerate() {
            // the last round keeps the final targets (the plain `targets` input stays live)
            let tg = if deep_step && i + 1 < deep_states.len() {
                let tg = g.input(&[b, t]);
                round_targets.push(tg);
                tg
            } else {
                targets
            };
            let l = if deep_rw {
                // sum_b rw_b * mean_t(nll * mask): the weights carry the round normalisation
                let nll = readout(&mut g, st, tg).1;
                let rw = g.input(&[b]);
                round_w.push(rw);
                let l = ein(
                    &mut g,
                    &[1],
                    &[b, t],
                    &[(nll, &[D(1), D(2)]), (mask, &[D(1), D(2)]), (rw, &[D(1)])],
                    |a| a[0] * a[1] * a[2] / lit(t as f64),
                );
                g.map(&[l], |a| lit(1.0 / w) * a[0]).unwrap()
            } else {
                readout(&mut g, st, tg).2
            };
            total = Some(match total {
                Some(tt) => g.map(&[tt, l], |a| a[0] + lit(w) * a[1]).unwrap(),
                None => g.map(&[l], |a| lit(w) * a[0]).unwrap(),
            });
        }
        total.unwrap()
    };
    // loop term: Σ_{b,i,j} P_bij·(1 − tr(F_iᵀF_j)/n), mean over scope fibers and blocks
    let mut loop_term = None;
    let mut loss = loss;
    let mut still_w: Vec<TensorId> = Vec::new();
    for &term in &still_terms {
        let w = g.input(&[b]);
        still_w.push(w);
        let tot = ein(&mut g, &[1], &[b], &[(term, &[D(1)]), (w, &[D(1)])], |a| a[0] * a[1]);
        let lam = still_lambda / still_terms.len() as f64;
        loss = g.map(&[loss, tot], |a| a[0] + lit(lam) * a[1]).unwrap();
    }
    if let (Some(p), false) = (pairs, loop_frames.is_empty()) {
        let k = loop_fibers;
        let fs: Vec<usize> = g.shape(loop_frames[0]).iter().map(|d| d.n()).collect();
        let (nf, n) = (fs[2], fs[3]);
        let row = ein(&mut g, &[b, t], &[t], &[(p, &[D(0), D(1), D(2)])], |a| a[0]);
        let rows = ein(&mut g, &[1], &[b, t], &[(row, &[D(1), D(2)])], |a| a[0]);
        let mut total = rows;
        let w = 1.0 / (n * k * loop_frames.len()) as f64;
        for &fr in &loop_frames {
            // G_bi = Σ_j P_bij·F_bj on the scope fibers
            let gth = ein(
                &mut g,
                &[b, t, nf, n, n],
                &[t],
                &[
                    (p, &[D(0), D(1), D(5)]),
                    (fr, &[D(0), D(5), D(2), D(3), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            let id5: &[Ix] = &[D(0), D(1), D(2), D(3), D(4)];
            let inner = ein(&mut g, &[b, t, nf, n], &[n], &[(fr, id5), (gth, id5)], |a| {
                a[0] * a[1]
            });
            let fib = g.iota(&[nf], 0);
            let tr = ein(
                &mut g,
                &[b, t],
                &[nf, n],
                &[(inner, &[D(0), D(1), D(2), D(3)]), (fib, &[D(2)])],
                |a| select(lit(k as f64 - 0.5) - a[1], a[0], ExprId::ZERO),
            );
            let tot = ein(&mut g, &[1], &[b, t], &[(tr, &[D(1), D(2)])], |a| a[0]);
            total = g
                .map(&[total, tot], |a| a[0] - lit(w) * a[1])
                .unwrap();
        }
        loop_term = Some(total);
        loss = g.map(&[loss, total], |a| a[0] + a[1]).unwrap();
    }
    LmGraph {
        graph: g,
        tokens,
        targets,
        mask,
        pairs,
        loop_term,
        pass_count,
        round_targets,
        still_w,
        round_w,
        halt_eps,
        qmask,
        diag,
        params,
        consts,
        logits,
        nll,
        loss,
        boundaries,
    }
}

/// [`lm_forward`], the backward of every weight, and Adam
/// (`tang_train::ModuleAdam`, no weight decay) with the step's learning
/// rate and bias corrections as an input.
pub fn lm_train(dims: &LmDims, beta1: f64, beta2: f64, eps: f64) -> LmTrain {
    let mut lm = lm_forward(dims);
    let g = &mut lm.graph;
    // the residual stream's gradients come along, so they can be barriers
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

/// `‖I − N·X‖_max` of the in-graph inverse of `N = I − (dt/2)·J` for one
/// block's `precession` (`[fibers, n·n]`): how far the graph's Cayley
/// step is from the exact solve the CPU `SpinBlock` does.
pub fn ns_residual(precession: &[f64], fibers: usize, ns_steps: usize) -> f64 {
    let n = ((precession.len() / fibers) as f64).sqrt().round() as usize;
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
    let mut worst = 0.0f64;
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
        let mut x: Vec<f64> = (0..n * n)
            .map(|i| nm[(i % n) * n + i / n] / (1.0 + fro))
            .collect();
        for _ in 0..=ns_steps {
            let xnx = mul(&x, &mul(&nm, &x));
            x = x.iter().zip(&xnx).map(|(a, b)| 2.0 * a - b).collect();
        }
        let nx = mul(&nm, &x);
        for r in 0..n {
            for c in 0..n {
                let e = nx[r * n + c] - if r == c { 1.0 } else { 0.0 };
                worst = worst.max(e.abs());
            }
        }
    }
    worst
}
