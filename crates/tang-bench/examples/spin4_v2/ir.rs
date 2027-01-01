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

/// `spin4_v2 gen`: sampling from a checkpoint (a child module: it builds
/// its step graph from this file's helpers).
#[path = "gen.rs"]
pub mod generate;

/// `SpinBlock::dt`.
pub const DT: f64 = 0.35;
/// `SpinBlock::transport_cap`.
pub const CAP: f64 = 4.0;
/// RoPE base of the baseline (`rope_stack`): `LM_ROPE_BASE`, default 10000
/// (was a fixed 32 until 2026-12-26, which wraps by byte ~180).
pub fn rope_base() -> f64 {
    std::env::var("LM_ROPE_BASE").ok().and_then(|v| v.parse().ok()).unwrap_or(10000.0)
}

/// `LM_FINAL_NORM` (default 1): an RMSNorm with its own gain before the read-out.
pub fn final_norm() -> bool {
    std::env::var("LM_FINAL_NORM").as_deref() != Ok("0")
}

/// `LM_LOOP_E0` (default 1): looped stacks add the token embedding back to the
/// stream at the start of every round after the first.
pub fn loop_e0() -> bool {
    std::env::var("LM_LOOP_E0").as_deref() != Ok("0")
}

/// `LM_CORE=1`: the v2 prelude / tied core / coda stack (see `lm_forward`).
pub fn core_mode() -> bool {
    std::env::var("LM_CORE").as_deref() == Ok("1")
}

/// Variants of the `SpinBlock` tried by the `inlen` thread (all off = the CPU model).
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct SpinOpts {
    /// Feed-forward: 3 (v2) bilinear, no activation: `x + Wlin·x + W2·((Wg·x) ⊙ (W1·x))`
    /// before the renormalisation (`W2`, `Wlin` zero at init); 0 none; 1 rotation-valued (an MLP of the state gives one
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
    /// v2: cross-fiber output map `[d, d]` on the attended mean in the gauge
    /// frame (identity at init).
    pub omap: bool,
    /// v2: per-token input anchor. Before every renormalisation the state gets
    /// `lam_f·a_t` added, `a_t` the unit-fiber anchor state handed to the block
    /// (its own input when none is given), `lam` `[f]` learned from `anc_init`.
    pub anc: bool,
    pub anc_init: f64,
    /// v3: attention groups (0 = every fiber attends for itself). The first
    /// fiber of each of the `route` groups decides where the group looks.
    pub route: usize,
    /// `LM_RFRAME=1` (router groups): only the router fiber of a group has
    /// token rotors and a moving frame; the other fibers of the group are
    /// compared and moved as they are. Frames are the costly part of a
    /// step (scan and its backward), and the scores only read the routers'.
    pub rframe: bool,
    /// v3: attention sees only the last `window` positions (0 = all).
    pub window: usize,
    /// compute the windowed attention over `[t, window]` instead of masking `[t, t]`
    pub banded: bool,
    /// Frames from the low-rank scan (rotor factors, no dense matrix).
    pub low: bool,
    /// One kernel per Newton-Schulz step of `N⁻¹`: `X ← 2X − X·N·X` as a
    /// single sum over two indices instead of two chained products.
    pub ns_one: bool,
    /// v3: far memory. Per fiber a fixed-size state in the gauge frame,
    /// `S_t = α_t·(I − β·k̂_t·k̂_tᵀ)·S_{t−1} + β·k̂_t·v_tᵀ` (delta rule; `α_t` the
    /// recency contraction of `decay`, `β = σ(gate_f)`, unit keys), read as
    /// `S_tᵀ·q̂_t` and added to the attended mean times `γ_f` (0 at init).
    pub fmem: bool,
    /// `LM_FLAT=1` (router groups): the scores also get `w_g·ψ_i·ψ_j` of
    /// the router fibers as they are, not carried into the canonical gauge.
    /// The gauge product compares through every token rotor between `i`
    /// and `j`; this term compares content directly. `w` starts at 0.
    pub flat: bool,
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
    /// recency bias per fiber: −4 (half-life 38 tokens), or `LM_DECAY_HL`
    DecayBias,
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
        if o.ff == 3 {
            e.push((vec![m, d], Init::Randn(1.0, 33)));
        } else {
            e.push((vec![m], Init::Zero));
        }
        e.push((vec![out, m], Init::Zero));
        if o.ff == 3 {
            e.push((vec![d, d], Init::Zero));
        }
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
        e.push((vec![f], Init::DecayBias));
    }
    if o.omap {
        e.push((vec![d, d], Init::Eye));
    }
    if o.anc {
        e.push((vec![f], Init::Const(o.anc_init)));
    }
    if o.fmem {
        e.push((vec![f], Init::Const(0.0)));
        e.push((vec![f], Init::Zero));
    }
    if o.flat {
        e.push((vec![f], Init::Zero));
    }
    e
}

/// The far memory alone: `t` writes of `(k, v)` (`[1, t, n]` each) with
/// write strength `beta [1, t]` and optional keep factor `alpha [1, t]`
/// into the delta-rule state, and the read of the final state with every
/// key. Returns the graph, its inputs `[k, v, beta, (alpha)]`, the state
/// `[1, t, n, n]` and the recall `[t, n]`.
pub fn mem_probe(t: usize, n: usize, with_alpha: bool) -> (TensorGraph, Vec<TensorId>, TensorId, TensorId) {
    let mut g = TensorGraph::new();
    let k = g.input(&[1, t, n]);
    let v = g.input(&[1, t, n]);
    let beta = g.input(&[1, t]);
    let alpha = with_alpha.then(|| g.input(&[1, t]));
    let state = g.delta_scan(k, v, alpha, Some(beta), 1, true).unwrap();
    let recall = ein(
        &mut g,
        &[t, n],
        &[n],
        &[(state, &[C(0), C(t as i64 - 1), D(2), D(1)]), (k, &[C(0), D(0), D(2)])],
        |a| a[0] * a[1],
    );
    let mut ins = vec![k, v, beta];
    ins.extend(alpha);
    (g, ins, state, recall)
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
    Rope,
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
}

pub struct LmGraph {
    pub graph: TensorGraph,
    /// `[batch, seq]`, token ids as floats.
    pub tokens: TensorId,
    pub targets: TensorId,
    /// `[batch]`: passes of each window (only with `Arch::Spin::per_window`).
    pub pass_count: Option<TensorId>,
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
    /// `[batch]`: settle rounds of each window (training graph with `LM_SETTLE_AT`).
    pub settle_count: Option<TensorId>,
    /// `[batch, seq]` loss weights (`LM_MASK=1`, the automaton tasks).
    pub mask: Option<TensorId>,
    /// `[batch, seq]` per core round: squared change of each token's state
    /// (forward graph with `LM_HALT_EPS`).
    pub round_deltas: Vec<TensorId>,
    /// `[batch, seq]`: core rounds each token ran (`LM_HALT_EPS > 0`).
    pub halt_rounds: Option<TensorId>,
    /// Recency step of every block application (`[b, t, f]`, `LM_DECAY=1`).
    pub decay_steps: Vec<TensorId>,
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
    /// `coordinate i − coordinate k + c`, always in range (the source is padded)
    Back(usize, usize, i64),
    /// `coordinate d − c` (guarded: reads before the start give 0)
    Shift(usize, i64),
}
use Ix::{Back, Flip, Shift, C, D};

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
            Back(i, k, c) => {
                let mut f = Form::constant(rank, c);
                f.coefs[i] = 1;
                f.coefs[k] = -1;
                f
            }
            Shift(d, c) => {
                guard = true;
                let mut f = Form::constant(rank, -c);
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
fn causal(g: &mut TensorGraph, t: usize) -> TensorId {
    tang_bench::ir_gpu::causal_mask_graph(g, t, t)
}

/// Causal mask that also hides keys `w` or more positions back.
fn banded(g: &mut TensorGraph, t: usize, w: usize) -> TensorId {
    let i = g.iota(&[t, t], 0);
    let j = g.iota(&[t, t], 1);
    g.map(&[i, j], |v| {
        let above = v[1] - v[0]; // > 0: future key
        let old = v[0] - v[1] - lit(w as f64 - 0.5); // > 0: i - j >= w
        select(above, lit(-1e30), select(old, lit(-1e30), ExprId::ZERO))
    })
    .unwrap()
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
fn frames_of(g: &mut TensorGraph, u: TensorId, v: TensorId, low: bool) -> TensorId {
    let s: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    let (b, t, f, n) = (s[0], s[1], s[2], s[3]);
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p3 = [b, t, f];
    let uu = ein(g, &p3, &[n], &[(u, id4), (u, id4)], |a| a[0] * a[1]);
    let vv = ein(g, &p3, &[n], &[(v, id4), (v, id4)], |a| a[0] * a[1]);
    let uv = ein(g, &p3, &[n], &[(u, id4), (v, id4)], |a| a[0] * a[1]);
    if low {
        // the rotor is I + P·Qᵀ with Q = [u v] and P = [u v]·M (rank 2):
        // the scan takes the factors and never builds the n x n matrix
        let k = g.iota(&[2], 0);
        let p5 = [b, t, f, n, 2];
        let q = ein(g, &p5, &[], &[(u, id4), (v, id4), (k, &[D(4)])], |a| {
            select(lit(0.5) - a[2], a[0], a[1])
        });
        // the four coefficients once per fiber (not once per component):
        // P[i, 0] = m00·u_i + m10·v_i, P[i, 1] = m01·u_i + m11·v_i
        let coef = |g: &mut TensorGraph, which: usize| {
            ein(g, &p3, &[], &[(uu, id3), (vv, id3), (uv, id3)], move |a| {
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
        let p = ein(
            g,
            &p5,
            &[],
            &[(u, id4), (v, id4), (m00, id3), (m10, id3), (m01, id3), (m11, id3), (k, &[D(4)])],
            |a| select(lit(0.5) - a[6], a[2] * a[0] + a[3] * a[1], a[4] * a[0] + a[5] * a[1]),
        );
        return g.low_rank_scan(p, q, None, 1, false).unwrap();
    }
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

thread_local! {
    /// Intermediates of the blocks to keep materialized (`LM_BARS`, bit set:
    /// 1 attended mean, 2 transported mean, 4 rotor output, 8 pre-normalisation
    /// state). Forward-only block applications (evaluation, the detached
    /// pre-loops) are otherwise spliced into kernels that recompute them.
    static BARS: std::cell::RefCell<Vec<TensorId>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// The recency step `softplus(w·ψ + b)` (`[b, t, f]`) of every block application, in order.
    static DEC_STEPS: std::cell::RefCell<Vec<TensorId>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn keep(bit: usize, t: TensorId) {
    let on: usize = std::env::var("LM_BARS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    if on & bit != 0 {
        BARS.with(|b| b.borrow_mut().push(t));
    }
}

thread_local! {
    /// `LM_LOOP`: weights declared by a block (`record`), or the weights of an
    /// earlier application to hand out again in the same order (`replay`).
    static PINS: std::cell::RefCell<(Vec<TensorId>, Option<(Vec<TensorId>, usize)>)> =
        const { std::cell::RefCell::new((Vec::new(), None)) };
}

/// A block weight: a new graph input, or the one a looped block declared first.
fn pin(g: &mut TensorGraph, shape: &[usize]) -> TensorId {
    PINS.with(|p| {
        let mut p = p.borrow_mut();
        if let Some((ids, at)) = p.1.as_mut() {
            let id = ids[*at];
            *at += 1;
            return id;
        }
        let id = g.input(shape);
        p.0.push(id);
        id
    })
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
    qk: bool,
    opts: SpinOpts,
    anchor_in: Option<TensorId>,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (f, n) = (fibers, d / fibers);
    let half = d / 2;
    assert!(
        d == f * n && n % 2 == 0,
        "d_model = fibers · even fiber_dim"
    );

    let conn_shape: &[usize] = if opts.connf { &[f, n, n] } else { &[d, d] };
    let conn_u = pin(g, conn_shape);
    let conn_v = pin(g, conn_shape);
    let precession = pin(g, &[f, n * n]);
    let log_beta = pin(g, &[f]);
    let log_alpha = pin(g, &[f]);
    let catalyst_gate = pin(g, &[half, d]);
    let salience = pin(g, &[f, n]);
    let anchor = pin(g, &[f, n]);
    let normals = pin(g, &[reflections, d]);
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
    let maps = qk.then(|| (pin(g, &[f, n, n]), pin(g, &[f, n, n])));
    if opts.nogate {
        weights.remove(5);
    }
    if let Some((wq, wk)) = maps {
        weights.extend([wq, wk]);
    }
    let extras: Vec<TensorId> = spin_extras(&opts, d, f, passes, reflections)
        .iter()
        .map(|(s, _)| pin(g, s))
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
    let ff_lin = (opts.ff == 3).then(|| extra.next().unwrap());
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
    let w_omap = opts.omap.then(|| extra.next().unwrap());
    let w_lam = opts.anc.then(|| extra.next().unwrap());
    let fm_w = opts.fmem.then(|| (extra.next().unwrap(), extra.next().unwrap()));
    let flat_w = opts.flat.then(|| extra.next().unwrap());

    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p4 = [b, t, f, n];
    let p3 = [b, t, f];

    let x4 = g.reshape(x, &p4).unwrap();
    let mut psi = normalize_fibers(g, x4);
    // v2: the state every pass is pulled back to
    let anchor_state = anchor_in.unwrap_or(psi);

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
    let rframe = opts.rframe && opts.route > 0;
    let (rr, rgs) = (opts.route.max(1), f / opts.route.max(1));
    let frames = if rframe {
        let pick = |g: &mut TensorGraph, x: TensorId| {
            let x5 = g.reshape(x, &[b, t, rr, rgs, n]).unwrap();
            ein(g, &[b, t, rr, n], &[], &[(x5, &[D(0), D(1), D(2), C(0), D(3)])], |a| a[0])
        };
        let (ur, vr) = (pick(g, u), pick(g, v));
        frames_of(g, ur, vr, opts.low)
    } else {
        frames_of(g, u, v, opts.low)
    };
    // `F·x` (or `Fᵀ·x`) on the router fibers, `x` itself on the others
    let on_routers = |g: &mut TensorGraph, x: TensorId, transpose: bool| {
        let x5 = g.reshape(x, &[b, t, rr, rgs, n]).unwrap();
        let fr: &[Ix] = if transpose { &[D(0), D(1), D(2), D(4), D(3)] } else { &[D(0), D(1), D(2), D(3), D(4)] };
        let moved = ein(
            g,
            &[b, t, rr, n],
            &[n],
            &[(frames, fr), (x5, &[D(0), D(1), D(2), C(0), D(4)])],
            |a| a[0] * a[1],
        );
        let slot = g.iota(&[rgs], 0);
        let all = ein(
            g,
            &[b, t, rr, rgs, n],
            &[],
            &[(moved, &[D(0), D(1), D(2), D(4)]), (x5, &[D(0), D(1), D(2), D(3), D(4)]), (slot, &[D(3)])],
            |a| select(lit(0.5) - a[2], a[0], a[1]),
        );
        g.reshape(all, &[b, t, f, n]).unwrap()
    };

    // per-pass derived constants (N⁻¹, β, c, mixer matrix); shared when tied
    let derive = |g: &mut TensorGraph,
                  precession: TensorId,
                  log_beta: TensorId,
                  log_alpha: TensorId,
                  normals: TensorId| {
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
            |a| a[2] - lit(DT / 4.0) * (a[0] - a[1]),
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
            let xnx = if opts.ns_one {
                let (a0, a1, a2): (&[Ix], &[Ix], &[Ix]) =
                    (&[D(0), D(1), D(3)], &[D(0), D(3), D(4)], &[D(0), D(4), D(2)]);
                ein(g, &[f, n, n], &[n, n], &[(xinv, a0), (nm, a1), (xinv, a2)], |a| {
                    a[0] * a[1] * a[2]
                })
            } else {
                let nx = ein(g, &[f, n, n], &[n], &[(nm, l), (xinv, r)], |a| a[0] * a[1]);
                ein(g, &[f, n, n], &[n], &[(xinv, l), (nx, r)], |a| a[0] * a[1])
            };
            xinv = g.map(&[xinv, xnx], |a| lit(2.0) * a[0] - a[1]).unwrap();
        }
        let ninv = xinv;

        let beta = g.map(&[log_beta], |a| a[0].exp()).unwrap();
        let cfac = g.map(&[log_alpha], |a| lit(DT / 2.0) * a[0].exp()).unwrap();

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
    let mut derived: Vec<(TensorId, TensorId, TensorId, TensorId)> = Vec::new();
    for (i, w) in per_pass.iter().enumerate() {
        let d_i = if i > 0 && opts.untie & 1 == 0 {
            derived[0]
        } else {
            derive(g, w.0, w.1, w.2, w.5)
        };
        derived.push(d_i);
    }
    let mask = causal(g, t);
    // what attention sees: everything earlier, or the last `window` positions
    let amask = if opts.window > 0 && opts.window < t { banded(g, t, opts.window) } else { mask };
    // per-token log-contraction softplus(w·ψ_k + b)
    let dec_step = decay_w.map(|(w, bias)| {
        assert!(opts.heads == 1, "decay: single-head attention only");
        let step = ein(
            g,
            &[b, t, f],
            &[n],
            &[(w, &[D(2), D(3)]), (psi, &[D(0), D(1), D(2), D(3)])],
            |a| a[0] * a[1],
        );
        ein(
            g,
            &[b, t, f],
            &[],
            &[(step, &[D(0), D(1), D(2)]), (bias, &[D(2)])],
            |a| (lit(1.0) + (a[0] + a[1]).exp()).ln(),
        )
    });
    if let Some(st) = dec_step {
        DEC_STEPS.with(|d| d.borrow_mut().push(st));
    }
    // running log-contraction C_t = Σ_{k≤t} softplus(w·ψ_k + b)
    let cum = dec_step.map(|step| {
        ein(
            g,
            &[b, t, f],
            &[t],
            &[(step, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])],
            |a| a[0] * a[1].exp(),
        )
    });
    // always materialized: a forward-only block otherwise recomputes the sum in every score
    if let Some(c) = cum {
        BARS.with(|b| b.borrow_mut().push(c));
    }
    // the state after each window's own number of passes
    let mut stopped = psi;
    for pass in 1..=passes {
        let (_, _, _, salience, anchor, _, catalyst_gate) = per_pass[pass - 1];
        let (ninv, beta, cfac, mix) = derived[pass - 1];
        // canonical gauge: ψ̄_t = F_tᵀ·ψ_t
        let bar = if rframe {
            on_routers(g, psi, true)
        } else {
            ein(
                g,
                &p4,
                &[n],
                &[
                    (frames, &[D(0), D(1), D(2), D(4), D(3)]),
                    (psi, &[D(0), D(1), D(2), D(4)]),
                ],
                |a| a[0] * a[1],
            )
        };
        let bar_v = match wv {
            Some(wv) => fiber_linear(g, bar, wv),
            None => bar,
        };
        let mu_bar = if let Some((metric, sal_h)) = head_w {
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
                    (amask, &[D(3), D(4)]),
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
        } else if opts.route > 0 {
            // v3 routing: the fibers form `route` groups; the first fiber of a
            // group (its router) scores the keys with its own β, salience,
            // decay and q/k maps, and that one pattern moves every fiber of
            // the group. `route = f` is the base attention.
            let r = opts.route;
            assert!(f % r == 0, "LM_ROUTE must divide LM_FIBERS");
            let gs = f / r;
            let p5 = [b, t, r, gs, n];
            let id5: &[Ix] = &[D(0), D(1), D(2), D(3), D(4)];
            let (bar_q, bar_k) = match maps {
                Some((wq, wk)) => (fiber_linear(g, bar, wq), fiber_linear(g, bar, wk)),
                None => (bar, bar),
            };
            let q5 = g.reshape(bar_q, &p5).unwrap();
            let k5 = g.reshape(bar_k, &p5).unwrap();
            let v5 = g.reshape(bar_v, &p5).unwrap();
            let psi5 = g.reshape(psi, &p5).unwrap();
            let sal3 = g.reshape(salience, &[r, gs, n]).unwrap();
            let beta2 = g.reshape(beta, &[r, gs]).unwrap();
            let anchor3 = g.reshape(anchor, &[r, gs, n]).unwrap();
            let sal = ein(
                g,
                &[b, t, r],
                &[n],
                &[(sal3, &[D(2), C(0), D(3)]), (psi5, &[D(0), D(1), D(2), C(0), D(3)])],
                |a| a[0] * a[1],
            );
            // scores over (b, h, i, j)
            let sp = [b, r, t, t];
            // LM_ATTN_W=1 (full window): the routers' queries and keys are
            // tensors of their own, so the scores and their two gradients
            // are plain batched products
            let stored = std::env::var("LM_ATTN_W").is_ok_and(|v| v == "1")
                && !(opts.banded && opts.window > 0 && opts.window < t);
            let dot = if stored {
                let pick: &[Ix] = &[D(0), D(1), D(2), C(0), D(3)];
                let qr = ein(g, &[b, t, r, n], &[], &[(q5, pick)], |a| a[0]);
                let kr = ein(g, &[b, t, r, n], &[], &[(k5, pick)], |a| a[0]);
                ein(
                    g,
                    &sp,
                    &[n],
                    &[(qr, &[D(0), D(2), D(1), D(4)]), (kr, &[D(0), D(3), D(1), D(4)])],
                    |a| a[0] * a[1],
                )
            } else {
                ein(
                    g,
                    &sp,
                    &[n],
                    &[
                        (q5, &[D(0), D(2), D(1), C(0), D(4)]),
                        (k5, &[D(0), D(3), D(1), C(0), D(4)]),
                    ],
                    |a| a[0] * a[1],
                )
            };
            if maps.is_some() && std::env::var("LM_NO_DOT_BAR").is_err() {
                BARS.with(|b| b.borrow_mut().push(dot));
            }
            let cum4 = cum.map(|c| g.reshape(c, &[b, t, r, gs]).unwrap());
            if opts.banded && opts.window > 0 && opts.window < t {
                // the same attention over the last `window` keys only: scores
                // over (b, h, i, k) with key j = i − k, so the cost is t·window
                assert!(flat_w.is_none(), "LM_BANDED: not with LM_FLAT");
                let w = opts.window;
                let sp = [b, r, t, w];
                // keys, values, salience and decay with `w − 1` zero positions in front
                let pad = w as i64 - 1;
                let tp = t + w - 1;
                let kr = ein(g, &[b, tp, r, n], &[], &[(k5, &[D(0), Shift(1, pad), D(2), C(0), D(3)])], |a| a[0]);
                let vp = ein(g, &[b, tp, r, gs, n], &[], &[(v5, &[D(0), Shift(1, pad), D(2), D(3), D(4)])], |a| a[0]);
                let salp = ein(g, &[b, tp, r], &[], &[(sal, &[D(0), Shift(1, pad), D(2)])], |a| a[0]);
                let dot = ein(
                    g,
                    &sp,
                    &[n],
                    &[
                        (q5, &[D(0), D(2), D(1), C(0), D(4)]),
                        (kr, &[D(0), Back(2, 3, pad), D(1), D(4)]),
                    ],
                    |a| a[0] * a[1],
                );
                // -1e30 on keys before the start
                let (ii, kk) = (g.iota(&[t, w], 0), g.iota(&[t, w], 1));
                let bmask = g
                    .map(&[ii, kk], |v| select(v[1] - v[0] - lit(0.5), lit(-1e30), ExprId::ZERO))
                    .unwrap();
                let back: &[Ix] = &[D(0), Back(2, 3, pad), D(1)];
                let mut margs: Vec<(TensorId, &[Ix])> = vec![
                    (dot, id4),
                    (beta2, &[D(1), C(0)]),
                    (salp, back),
                    (bmask, &[D(2), D(3)]),
                ];
                let cump = cum4.map(|c| ein(g, &[b, tp, r], &[], &[(c, &[D(0), Shift(1, pad), D(2), C(0)])], |a| a[0]));
                if let (Some(c), Some(cp)) = (cum4, cump) {
                    margs.push((c, &[D(0), D(2), D(1), C(0)]));
                    margs.push((cp, back));
                }
                let dec_on = cum4.is_some();
                let masked = ein(g, &sp, &[], &margs, |a| {
                    let sc = a[0] * a[1] + a[2] + a[3];
                    if dec_on { sc - (a[4] - a[5]) } else { sc }
                });
                let m = g.reduce(masked, 3, Monoid::max()).unwrap();
                let mb = g.broadcast(m, &sp).unwrap();
                let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
                let l = g.reduce(p, 3, Monoid::sum()).unwrap();
                let o = ein(
                    g,
                    &p5,
                    &[w],
                    &[
                        (p, &[D(0), D(2), D(1), D(5)]),
                        (vp, &[D(0), Back(1, 5, pad), D(2), D(3), D(4)]),
                    ],
                    |a| a[0] * a[1],
                );
                let mu5 = ein(
                    g,
                    &p5,
                    &[],
                    &[
                        (o, id5),
                        (l, &[D(0), D(2), D(1), C(0)]),
                        (anchor3, &[D(2), D(3), D(4)]),
                    ],
                    |a| a[0] / a[1] + a[2],
                );
                g.reshape(mu5, &p4).unwrap()
            } else {
            let mut margs: Vec<(TensorId, &[Ix])> = vec![
                (dot, id4),
                (beta2, &[D(1), C(0)]),
                (sal, &[D(0), D(3), D(1)]),
                (amask, &[D(2), D(3)]),
            ];
            if let Some(c) = cum4 {
                margs.push((c, &[D(0), D(2), D(1), C(0)]));
                margs.push((c, &[D(0), D(3), D(1), C(0)]));
            }
            let dec_on = cum4.is_some();
            let masked = ein(g, &sp, &[], &margs, |a| {
                let sc = a[0] * a[1] + a[2] + a[3];
                if dec_on { sc - (a[4] - a[5]) } else { sc }
            });
            let masked = match flat_w {
                Some(w) => {
                    let w2 = g.reshape(w, &[r, gs]).unwrap();
                    let raw = ein(
                        g,
                        &sp,
                        &[n],
                        &[
                            (psi5, &[D(0), D(2), D(1), C(0), D(4)]),
                            (psi5, &[D(0), D(3), D(1), C(0), D(4)]),
                        ],
                        |a| a[0] * a[1],
                    );
                    ein(g, &sp, &[], &[(masked, id4), (raw, id4), (w2, &[D(1), C(0)])], |a| a[0] + a[1] * a[2])
                }
                None => masked,
            };
            let m = g.reduce(masked, 3, Monoid::max()).unwrap();
            let mb = g.broadcast(m, &sp).unwrap();
            let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
            let l = g.reduce(p, 3, Monoid::sum()).unwrap();
            // LM_ATTN_W=1: the normalised weights are one stored [b, r, t, t]
            // buffer and the read is a plain product with them, so the
            // softmax is not redone for every value coordinate
            let (p, l) = if stored {
                let w = ein(g, &sp, &[], &[(p, id4), (l, &[D(0), D(1), D(2), C(0)])], |a| a[0] / a[1]);
                BARS.with(|b| b.borrow_mut().push(w));
                let one = g.map(&[l], |_| lit(1.0)).unwrap();
                (w, one)
            } else {
                (p, l)
            };
            let o = ein(
                g,
                &p5,
                &[t],
                &[
                    (p, &[D(0), D(2), D(1), D(5)]),
                    (v5, &[D(0), D(5), D(2), D(3), D(4)]),
                ],
                |a| a[0] * a[1],
            );
            let mu5 = ein(
                g,
                &p5,
                &[],
                &[
                    (o, id5),
                    (l, &[D(0), D(2), D(1), C(0)]),
                    (anchor3, &[D(2), D(3), D(4)]),
                ],
                |a| a[0] / a[1] + a[2],
            );
            g.reshape(mu5, &p4).unwrap()
            }
        } else {
                    let sal = ein(
                g,
                &p3,
                &[n],
                &[(salience, &[D(2), D(3)]), (psi, id4)],
                |a| a[0] * a[1],
            );
            // scores over (b, f, i, j): β·⟨ψ̄_i, ψ̄_j⟩ + salience·ψ_j, causal
            let sp = [b, f, t, t];
            let (bar_q, bar_k) = match maps {
                Some((wq, wk)) => (fiber_linear(g, bar, wq), fiber_linear(g, bar, wk)),
                None => (bar, bar),
            };
            keep(16, bar_q);
            keep(16, bar_k);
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
            // with learned q/k maps the scores stay materialized: spliced into
            // a forward-only block they are recomputed with both maps inside
            // (3x slower at d 288; `LM_NO_DOT_BAR=1`: off)
            if maps.is_some() && std::env::var("LM_NO_DOT_BAR").is_err() {
                BARS.with(|b| b.borrow_mut().push(dot));
            }
            let mut margs: Vec<(TensorId, &[Ix])> = vec![
                (dot, id4),
                (beta, &[D(1)]),
                (sal, &[D(0), D(3), D(1)]),
                (amask, &[D(2), D(3)]),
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
            keep(128, p);
            let l = g.reduce(p, 3, Monoid::sum()).unwrap();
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
        // far memory read, in the gauge frame
        let mu_bar = match fm_w {
            Some((gate, gamma)) => {
                let (bq, bk) = match maps {
                    Some((wq, wk)) => (fiber_linear(g, bar, wq), fiber_linear(g, bar, wk)),
                    None => (bar, bar),
                };
                let (qh, kh) = (normalize_fibers(g, bq), normalize_fibers(g, bk));
                let beta_t = ein(g, &p3, &[], &[(gate, &[D(2)])], |a| lit(1.0) / (lit(1.0) + (-a[0]).exp()));
                let alpha = dec_step.map(|st| ein(g, &p3, &[], &[(st, id3)], |a| (-a[0]).exp()));
                let state = g.delta_scan(kh, bar_v, alpha, Some(beta_t), 1, true).unwrap();
                // `LM_FM_BAR=1` keeps the state [b, t, f, n, n] as a buffer;
                // without it the read-out can take the chunked scan plan
                if std::env::var("LM_FM_BAR").is_ok() {
                    BARS.with(|b| b.borrow_mut().push(state));
                }
                let read = g.scan_readout(state, qh, 1.0).unwrap();
                ein(g, &p4, &[], &[(mu_bar, id4), (read, id4), (gamma, &[D(2)])], |a| a[0] + a[2] * a[1])
            }
            None => mu_bar,
        };
        keep(1, mu_bar);
        let mu_bar = match w_omap {
            Some(w) => {
                let m3 = g.reshape(mu_bar, &[b, t, d]).unwrap();
                let o = linear_nt(g, m3, w);
                g.reshape(o, &p4).unwrap()
            }
            None => mu_bar,
        };
        keep(64, mu_bar);
        // back to fiber i: μ_i = F_i·(μ̄_i + anchor)
        let mu = if rframe {
            on_routers(g, mu_bar, false)
        } else {
            ein(
                g,
                &p4,
                &[n],
                &[
                    (frames, &[D(0), D(1), D(2), D(3), D(4)]),
                    (mu_bar, &[D(0), D(1), D(2), D(4)]),
                ],
                |a| a[0] * a[1],
            )
        };
        keep(2, mu);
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
        keep(4, y);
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
        } else if let (3, Some((w1, wg, w2))) = (opts.ff, ff_w) {
            // bilinear feed-forward, no activation: the sphere bounds it
            let r3 = g.reshape(rotated, &[b, t, d]).unwrap();
            let h1 = linear_nt(g, r3, w1);
            let hg = linear_nt(g, r3, wg);
            let prod = g.map(&[h1, hg], |a| a[0] * a[1]).unwrap();
            let down = linear_nt(g, prod, w2);
            let lin = linear_nt(g, r3, ff_lin.unwrap());
            let sum = g.map(&[r3, down, lin], |a| a[0] + a[1] + a[2]).unwrap();
            g.reshape(sum, &p4).unwrap()
        } else {
            g.reshape(rotated, &p4).unwrap()
        };
        let rotated = match w_lam {
            Some(lam) => ein(
                g,
                &p4,
                &[],
                &[(rotated, id4), (anchor_state, id4), (lam, &[D(2)])],
                |a| a[0] + a[2] * a[1],
            ),
            None => rotated,
        };
        keep(8, rotated);
        psi = normalize_fibers(g, rotated);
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
    }
    (g.reshape(stopped, &[b, t, d]).unwrap(), weights)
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

/// One `RopeRmsSwigluBlock` over `x [b, t, d]`. Returns its output and
/// weights `[rms1, wq, wk, wv, wo, rms2, w_gate, b_gate, w_up, b_up,
/// w_down, b_down]`.
/// Settings of the max-plus settle layer (`LM_SETTLE_*`, see `settle_block`).
pub struct SettleCfg {
    pub at: usize,
    pub heads: usize,
    pub dk: usize,
    pub rmin: usize,
    pub rmax: usize,
    pub beta: f64,
    pub bscale: f64,
    pub log_tau: f64,
}

/// `LM_SETTLE_AT = l` turns the layer on (after layer l); `None` without it.
pub fn settle_cfg() -> Option<SettleCfg> {
    let get = |k: &str| std::env::var(k).ok();
    let num = |k: &str, d: f64| get(k).and_then(|v| v.parse().ok()).unwrap_or(d);
    let at: usize = get("LM_SETTLE_AT")?.parse().ok()?;
    Some(SettleCfg {
        at,
        heads: num("LM_SETTLE_HEADS", 8.0) as usize,
        dk: num("LM_SETTLE_DK", 16.0) as usize,
        rmin: num("LM_SETTLE_RMIN", 1.0) as usize,
        rmax: num("LM_SETTLE_RMAX", 16.0) as usize,
        beta: num("LM_SETTLE_BETA", 8.0),
        bscale: num("LM_SETTLE_BS", 1.0),
        log_tau: num("LM_SETTLE_TAU", 0.0),
    })
}

/// Learned max-plus relaxation over the causal window (port of spin3_ring
/// `SB_MODEL=maxplus`, unrolled form): from the normed input `e` (fixed during
/// the loop), per head h: gate `z_ij = <Wq e_i, Wk e_j>/sqrt(dk) + zb`, edge
/// `A_ij = BETA·log σ(z_ij) − softplus(wc·e_j + bc) ≤ 0` for j < i (strictly
/// causal, so the state is a longest-path value on a DAG and reaches its exact
/// fixed point after at most t−1 rounds), injection `b_i = BS·(wb·e_i + bb)`,
/// round `x ← max(b, max_j A_ij + x_j)`. With `LM_SETTLE_TAU = τ > 0` the
/// log semiring at temperature τ instead (`τ·logsumexp(·/τ)`).
/// Training: rounds `rmax`, each window read after its own round
/// `count[b]`; evaluation (`count` None): `fixed` rounds. Output
/// `x + Wout·state`. Weights `[rms, wq, wk, zb, wc, bc, wb, bb, wout]`.
fn settle_block(
    g: &mut TensorGraph,
    x: TensorId,
    c: &SettleCfg,
    count: Option<TensorId>,
    fixed: usize,
    barriers: &mut Vec<TensorId>,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (h, dk) = (c.heads, c.dk);
    let rms = pin(g, &[d]);
    let wq = pin(g, &[h * dk, d]);
    let wk = pin(g, &[h * dk, d]);
    let zb = pin(g, &[h]);
    let wc = pin(g, &[h, d]);
    let bc = pin(g, &[h]);
    let wb = pin(g, &[h, d]);
    let bb = pin(g, &[h]);
    let wout = pin(g, &[d, h]);
    let weights = vec![rms, wq, wk, zb, wc, bc, wb, bb, wout];
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let e = rmsnorm(g, x, rms);
    let q = linear_nt(g, e, wq);
    let k = linear_nt(g, e, wk);
    let q4 = g.reshape(q, &[b, t, h, dk]).unwrap();
    let k4 = g.reshape(k, &[b, t, h, dk]).unwrap();
    let sp = [b, h, t, t];
    let z = ein(
        g,
        &sp,
        &[dk],
        &[(q4, &[D(0), D(2), D(1), D(4)]), (k4, &[D(0), D(3), D(1), D(4)])],
        |a| a[0] * a[1],
    );
    let cost = linear_nt(g, e, wc);
    let cost = ein(g, &[b, t, h], &[], &[(cost, id3), (bc, &[D(2)])], |a| {
        -log_sigmoid(-(a[0] + a[1]))
    });
    let (beta, scale) = (c.beta, 1.0 / (dk as f64).sqrt());
    let i = g.iota(&[t, t], 0);
    let j = g.iota(&[t, t], 1);
    // 0 where j < i, −1e30 elsewhere
    let mask = g
        .map(&[i, j], |v| select(v[0] - v[1] - lit(0.5), ExprId::ZERO, lit(-1e30)))
        .unwrap();
    let a = ein(
        g,
        &sp,
        &[],
        &[(z, id4), (zb, &[D(1)]), (cost, &[D(0), D(3), D(1)]), (mask, &[D(2), D(3)])],
        |a| lit(beta) * log_sigmoid(a[0] * lit(scale) + a[1]) - a[2] + a[3],
    );
    // materialised: otherwise each round's reduction re-derives A (and, in the
    // evaluation graph, every earlier round) inline
    barriers.push(a);
    let b0 = linear_nt(g, e, wb);
    let bs = c.bscale;
    let b0 = ein(g, &[b, t, h], &[], &[(b0, id3), (bb, &[D(2)])], |a| lit(bs) * (a[0] + a[1]));
    let tau = c.log_tau;
    let rounds = if count.is_some() { c.rmax } else { fixed };
    let mut xs = b0;
    let mut picked: Option<TensorId> = None;
    for r in 1..=rounds {
        let args = vec![arg(a, 4, &[D(0), D(2), D(1), D(3)]), arg(xs, 4, &[D(0), D(3), D(2)])];
        let y = if tau > 0.0 {
            // τ·log Σ_j exp((A_ij + x_j)/τ), stabilised by the row max
            let m = g.comp(&[b, t, h], &[t], args.clone(), Some(Monoid::max()), |v| vec![v[0] + v[1]]).unwrap();
            let margs = vec![
                arg(a, 4, &[D(0), D(2), D(1), D(3)]),
                arg(xs, 4, &[D(0), D(3), D(2)]),
                arg(m, 4, &[D(0), D(1), D(2)]),
            ];
            let sum = g
                .comp(&[b, t, h], &[t], margs, Some(Monoid::sum()), |v| vec![((v[0] + v[1] - v[2]) / lit(tau)).exp()])
                .unwrap();
            ein(g, &[b, t, h], &[], &[(m, id3), (sum, id3), (b0, id3)], |a| {
                // logsumexp of (row, b): the first row has no edges (sum = 0)
                let top = select(a[0] - a[2], a[0], a[2]);
                let tot = a[1] * ((a[0] - top) / lit(tau)).exp() + ((a[2] - top) / lit(tau)).exp();
                top + lit(tau) * tot.ln()
            })
        } else {
            let y = g.comp(&[b, t, h], &[t], args, Some(Monoid::max()), |v| vec![v[0] + v[1]]).unwrap();
            g.map(&[y, b0], |a| select(a[0] - a[1], a[0], a[1])).unwrap()
        };
        xs = y;
        barriers.push(xs);
        if let Some(cnt) = count {
            let rr = r as f64;
            let sel = ein(g, &[b, t, h], &[], &[(xs, id3), (cnt, &[D(0)])], |a| {
                let off = a[1] - lit(rr);
                select(lit(0.25) - off * off, a[0], ExprId::ZERO)
            });
            picked = Some(match picked {
                None => sel,
                Some(p) => g.map(&[p, sel], |a| a[0] + a[1]).unwrap(),
            });
        }
    }
    let state = picked.unwrap_or(xs);
    let read = linear_nt(g, state, wout);
    let out = g.map(&[x, read], |a| a[0] + a[1]).unwrap();
    (out, weights)
}

fn log_sigmoid(z: ExprId) -> ExprId {
    let neg = select(-z, -z, ExprId::ZERO);
    let abs = (z * z + lit(1e-12)).sqrt();
    -(neg + (lit(1.0) + (-abs).exp()).ln())
}

fn rope_block(
    g: &mut TensorGraph,
    x: TensorId,
    tables: Option<(TensorId, TensorId)>,
    frame: Option<(usize, bool)>,
    heads: usize,
    decay: bool,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let ff = 2 * d;
    let rms1 = pin(g, &[d]);
    let wq = pin(g, &[d, d]);
    let wk = pin(g, &[d, d]);
    let wv = pin(g, &[d, d]);
    let wo = pin(g, &[d, d]);
    let rms2 = pin(g, &[d]);
    let w_gate = pin(g, &[ff, d]);
    let b_gate = pin(g, &[ff]);
    let w_up = pin(g, &[ff, d]);
    let b_up = pin(g, &[ff]);
    let w_down = pin(g, &[d, ff]);
    let b_down = pin(g, &[d]);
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
        let conn_u = pin(g, &[f, n, n]);
        let conn_v = pin(g, &[f, n, n]);
        let anchor = pin(g, &[f, n]);
        weights.extend([conn_u, conn_v, anchor]);
        let h4 = g.reshape(h1, &p4).unwrap();
        let unit = normalize_fibers(g, h4);
        let u = fiber_linear(g, unit, conn_u);
        let vv = fiber_linear(g, unit, conn_v);
        let frames = frames_of(g, u, vv, false);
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
        } else {
            // keep the unused anchor bound in every graph
            let a1 = g.reshape(anchor, &[d]).unwrap();
            q = ein(g, &[b, t, d], &[], &[(q, &[D(0), D(1), D(2)]), (a1, &[D(2)])], |a| a[0] + lit(0.0) * a[1]);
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
    // `LM_BAND = w > 0` (evaluation): sliding window, each position sees
    // its last w positions only
    let band: usize = std::env::var("LM_BAND").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let mask = if band > 0 && band < t { banded(g, t, band) } else { causal(g, t) };
    let scale = 1.0 / (dh as f64).sqrt();
    // the SpinBlock's recency term, per head (ported from spin_longctx,
    // `LM_ROPE_DECAY=1`): C_t = Σ_{k≤t} softplus(w_h·h1_k + b_h)
    let cum = decay.then(|| {
        let (w, bias) = (pin(g, &[heads, d]), pin(g, &[heads]));
        weights.extend([w, bias]);
        let step = ein(
            g,
            &[b, t, heads],
            &[d],
            &[(w, &[D(2), D(3)]), (h1, &[D(0), D(1), D(3)])],
            |a| a[0] * a[1],
        );
        let step = ein(
            g,
            &[b, t, heads],
            &[],
            &[(step, &[D(0), D(1), D(2)]), (bias, &[D(2)])],
            |a| (lit(1.0) + (a[0] + a[1]).exp()).ln(),
        );
        ein(
            g,
            &[b, t, heads],
            &[t],
            &[(step, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])],
            |a| a[0] * a[1].exp(),
        )
    });
    let mut margs: Vec<(TensorId, &[Ix])> = vec![(scores, id4), (mask, &[D(2), D(3)])];
    if let Some(c) = cum {
        margs.push((c, &[D(0), D(2), D(1)]));
        margs.push((c, &[D(0), D(3), D(1)]));
    }
    let masked = ein(g, &sp, &[], &margs, |a| {
        let sc = a[0] * lit(scale) + a[1];
        if decay { sc - (a[2] - a[3]) } else { sc }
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
    let (mut lm, bars) = lm_forward_raw(dims);
    lm.boundaries.extend(bars);
    lm
}

/// The graph and the block intermediates to keep materialized (not
/// differentiated: `lm_train` adds them to the barriers after the backward).
fn lm_forward_raw(dims: &LmDims) -> (LmGraph, Vec<TensorId>) {
    BARS.with(|b| b.borrow_mut().clear());
    DEC_STEPS.with(|d| d.borrow_mut().clear());
    let LmDims {
        arch,
        vocab,
        d_model: d,
        layers,
        batch: b,
        seq: t,
        heads,
    } = *dims;
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    // `LM_LOOP_RAND = R` (transformer): R rounds, each window's output read
    // after its own round `pass_count[b]` in 1..=R
    let loop_rand: usize = std::env::var("LM_LOOP_RAND").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let loop_rand = if matches!(arch, Arch::Spin { .. }) { 0 } else { loop_rand };
    let pass_count = (matches!(
        arch,
        Arch::Spin {
            per_window: true,
            ..
        }
    ) || loop_rand > 0)
    .then(|| g.input(&[b]));
    let mask_in = (std::env::var("LM_MASK").as_deref() == Ok("1")).then(|| g.input(&[b, t]));
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut consts = Vec::new();
    let mut h = g.gather(emb, 0, tokens, false).unwrap();
    let e0 = h;
    let mut boundaries = Vec::new();
    // `LM_HYBRID = mask` (with `Arch::Spin`): only layers whose bit is set
    // are SpinBlocks, the others are `Rope` blocks
    let hybrid: u64 = std::env::var("LM_HYBRID").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let hybrid = if matches!(arch, Arch::Spin { .. }) { hybrid } else { 0 };
    let with_rope = matches!(arch, Arch::Rope | Arch::Frame { rope: true, .. }) || hybrid != 0;
    let tables = with_rope.then(|| {
        let half = d / 2;
        let (cos, sin) = (g.input(&[t, half]), g.input(&[t, half]));
        let base = rope_base();
        let table = |f: fn(f64) -> f64| -> Vec<f64> {
            (0..t * half)
                .map(|j| {
                    let (pos, i) = (j / half, (j % half) % (half / heads));
                    f(pos as f64 / base.powf(2.0 * i as f64 / (d / heads) as f64))
                })
                .collect()
        };
        consts.push((cos, table(f64::cos)));
        consts.push((sin, table(f64::sin)));
        (cos, sin)
    });
    // `LM_LOOP = r`: the whole stack is applied r times with the same weights.
    let loops: usize = std::env::var("LM_LOOP").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let loops = if loop_rand > 0 { loop_rand } else { loops };
    let mut picked_h: Option<TensorId> = None;
    let mut round_deltas: Vec<TensorId> = Vec::new();
    let mut halt_rounds: Option<TensorId> = None;
    // `LM_SETTLE_AT = l`: a max-plus settle layer after layer l. Training graph:
    // random rounds per window (input `settle_count`); `LM_SETTLE_FIX = R`:
    // evaluation graph with R rounds.
    let settle = settle_cfg();
    let settle_fix: usize = std::env::var("LM_SETTLE_FIX").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
    let settle_count = settle.as_ref().filter(|_| settle_fix == 0).map(|_| g.input(&[b]));
    let mut declared: Vec<Vec<TensorId>> = Vec::new();
    // v2 (`LM_CORE=1`, all-spin): layer 0 is an untied prelude, layers
    // 1..L−1 a weight-tied core, layer L−1 an untied coda. The core is pulled
    // to the unit-fiber post-prelude state every pass (`SpinOpts::anc`).
    // Forward graph: `LM_LOOP` core rounds. Training graph with `per_window`:
    // each window runs its own `pass_count[b]` in 0..=`LM_PRE` core rounds
    // without gradient, then `LM_BPTT` (default 2) rounds with it.
    let core_mode = core_mode() && matches!(arch, Arch::Spin { .. }) && hybrid == 0;
    if core_mode {
        let Arch::Spin { fibers, passes, reflections, ns_steps, per_window, qk, opts } = arch else {
            unreachable!()
        };
        assert!(layers >= 3, "LM_CORE: prelude + core + coda needs LM_LAYERS >= 3");
        let pre: usize = std::env::var("LM_PRE").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let bptt: usize = std::env::var("LM_BPTT").ok().and_then(|v| v.parse().ok()).unwrap_or(2);
        let mut slots: Vec<Option<Vec<TensorId>>> = vec![None; layers];
        let mut apply = |g: &mut TensorGraph,
                         params: &mut Vec<TensorId>,
                         h: TensorId,
                         l: usize,
                         anchor: Option<TensorId>| {
            PINS.with(|p| *p.borrow_mut() = (Vec::new(), slots[l].clone().map(|d| (d, 0))));
            let (out, w) =
                spin_block(g, h, fibers, passes, reflections, ns_steps, None, qk, opts, anchor);
            let (made, used) = PINS.with(|p| std::mem::take(&mut *p.borrow_mut()));
            match &slots[l] {
                None => {
                    slots[l] = Some(made);
                    params.extend(w);
                }
                Some(d) => assert_eq!(used.map(|u| u.1), Some(d.len()), "looped block declared other weights"),
            }
            out
        };
        h = apply(&mut g, &mut params, h, 0, None);
        boundaries.push(h);
        let n = d / fibers;
        let h4 = g.reshape(h, &[b, t, fibers, n]).unwrap();
        let anchor = opts.anc.then(|| normalize_fibers(&mut g, h4));
        let id3: &[Ix] = &[D(0), D(1), D(2)];
        if per_window {
            let c = pass_count.unwrap();
            let pick = |g: &mut TensorGraph, s: TensorId, k: usize| {
                ein(g, &[b, t, d], &[], &[(s, id3), (c, &[D(0)])], |a| {
                    let off = a[1] - lit(k as f64);
                    select(lit(0.25) - off * off, a[0], ExprId::ZERO)
                })
            };
            let mut s = h;
            let mut picked = pick(&mut g, s, 0);
            for k in 1..=pre {
                for l in 1..layers - 1 {
                    s = apply(&mut g, &mut params, s, l, anchor);
                    boundaries.push(s);
                }
                let sel = pick(&mut g, s, k);
                picked = g.map(&[picked, sel], |a| a[0] + a[1]).unwrap();
            }
            h = g.detach(picked).unwrap();
            for _ in 0..bptt {
                for l in 1..layers - 1 {
                    h = apply(&mut g, &mut params, h, l, anchor);
                    boundaries.push(h);
                }
            }
        } else {
            // `LM_HALT_EPS = ε` (forward graph): each round's squared state
            // change per token is kept (`round_deltas`); with ε > 0 a token
            // whose change falls under ε² keeps that state for the remaining
            // rounds, and `halt_rounds` counts the rounds it ran.
            let halt: Option<f64> = std::env::var("LM_HALT_EPS").ok().and_then(|v| v.parse().ok());
            let id2: &[Ix] = &[D(0), D(1)];
            let mut active: Option<TensorId> = None;
            for _ in 0..loops {
                let prev = h;
                for l in 1..layers - 1 {
                    h = apply(&mut g, &mut params, h, l, anchor);
                    boundaries.push(h);
                }
                let Some(eps) = halt else { continue };
                let delta = ein(&mut g, &[b, t], &[d], &[(h, id3), (prev, id3)], |a| {
                    (a[0] - a[1]) * (a[0] - a[1])
                });
                boundaries.push(delta);
                round_deltas.push(delta);
                if eps <= 0.0 {
                    continue;
                }
                if let Some(act) = active {
                    h = ein(&mut g, &[b, t, d], &[], &[(h, id3), (prev, id3), (act, id2)], |a| {
                        select(a[2] - lit(0.5), a[0], a[1])
                    });
                    boundaries.push(h);
                }
                let ran = match active {
                    Some(act) => act,
                    None => ein(&mut g, &[b, t], &[], &[(delta, id2)], |a| a[0] * lit(0.0) + lit(1.0)),
                };
                halt_rounds = Some(match halt_rounds {
                    Some(u) => g.map(&[u, ran], |a| a[0] + a[1]).unwrap(),
                    None => ran,
                });
                let still = ein(&mut g, &[b, t], &[], &[(delta, id2), (ran, id2)], |a| {
                    select(a[0] - lit(eps * eps), a[1], ExprId::ZERO)
                });
                boundaries.push(still);
                active = Some(still);
            }
        }
        h = apply(&mut g, &mut params, h, layers - 1, None);
        boundaries.push(h);
    }
    for step in 0..if core_mode { 0 } else { layers * loops } {
        let (round, l) = (step / layers, step % layers);
        if round > 0 && l == 0 && loop_e0() {
            h = g.map(&[h, e0], |a| a[0] + a[1]).unwrap();
        }
        PINS.with(|p| *p.borrow_mut() = (Vec::new(), (round > 0).then(|| (declared[l].clone(), 0))));
        let (out, w) = match arch {
            Arch::Spin { .. } if hybrid != 0 && hybrid >> l & 1 == 0 => {
                rope_block(&mut g, h, tables, None, heads, false)
            }
            Arch::Spin {
                fibers,
                passes,
                reflections,
                ns_steps,
                qk,
                opts,
                ..
            } => spin_block(
                &mut g,
                h,
                fibers,
                passes,
                reflections,
                ns_steps,
                pass_count,
                qk,
                opts,
                None,
            ),
            Arch::Rope => {
                let dec = std::env::var("LM_ROPE_DECAY").as_deref() == Ok("1");
                rope_block(&mut g, h, tables, None, heads, dec)
            }
            Arch::Frame { fibers, anchor, .. } => rope_block(&mut g, h, tables, Some((fibers, anchor)), heads, false),
        };
        let (made, used) = PINS.with(|p| std::mem::take(&mut *p.borrow_mut()));
        if round == 0 {
            declared.push(made);
            params.extend(w);
        } else {
            assert_eq!(used.map(|u| u.1), Some(declared[l].len()), "looped block declared other weights");
        }
        h = out;
        boundaries.push(h);
        if let Some(c) = settle.as_ref().filter(|c| c.at == l && round == 0) {
            let (out, w) = settle_block(&mut g, h, c, settle_count, settle_fix, &mut boundaries);
            params.extend(w);
            h = out;
            boundaries.push(h);
        }
        if loop_rand > 0 && l + 1 == layers {
            // keep h of this round for the windows that stop here
            let c = pass_count.unwrap();
            let r = (round + 1) as f64;
            let id3: &[Ix] = &[D(0), D(1), D(2)];
            let sel = ein(&mut g, &[b, t, d], &[], &[(h, id3), (c, &[D(0)])], |a| {
                let off = a[1] - lit(r);
                select(lit(0.25) - off * off, a[0], ExprId::ZERO)
            });
            picked_h = Some(match picked_h {
                None => sel,
                Some(p) => g.map(&[p, sel], |a| a[0] + a[1]).unwrap(),
            });
        }
    }
    if let Some(p) = picked_h {
        h = p;
    }
    if final_norm() {
        let wn = g.input(&[d]);
        params.push(wn);
        h = rmsnorm(&mut g, h, wn);
    }
    let w_head = g.input(&[vocab, d]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    let born = match arch {
        Arch::Spin { opts, fibers, .. } if opts.born > 0 => Some((opts.born, fibers)),
        _ => None,
    };
    let logits = match born {
        None => {
            let logits = linear_nt(&mut g, h, w_head);
            add_bias(&mut g, logits, b_head)
        }
        Some((kind, f)) => {
            // squared overlaps per fiber: o[b,t,v,f] = ⟨w_vf, ψ_f⟩
            let n = d / f;
            let h4 = g.reshape(h, &[b, t, f, n]).unwrap();
            let w3 = g.reshape(w_head, &[vocab, f, n]).unwrap();
            let o = ein(
                &mut g,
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
                let sq = ein(&mut g, &[b, t, vocab], &[f], &[(o, id4)], |a| a[0] * a[0]);
                ein(
                    &mut g,
                    &[b, t, vocab],
                    &[],
                    &[(sq, &[D(0), D(1), D(2)]), (b_head, &[D(2)])],
                    |a| (a[0] + lit(1e-6)).ln() + a[1],
                )
            } else {
                let lg = ein(&mut g, &[b, t, vocab], &[f], &[(o, id4)], |a| {
                    (a[0] * a[0] + lit(1e-6)).ln()
                });
                add_bias(&mut g, lg, b_head)
            }
        }
    };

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
    let loss = match mask_in {
        Some(m) => ein(
            &mut g,
            &[1],
            &[b, t],
            &[(nll, &[D(1), D(2)]), (m, &[D(1), D(2)])],
            |a| a[0] * a[1] / lit(t as f64),
        ),
        None => ein(&mut g, &[1], &[b, t], &[(nll, &[D(1), D(2)])], |a| {
            a[0] / lit(t as f64)
        }),
    };
    let bars = BARS.with(|b| std::mem::take(&mut *b.borrow_mut()));
    let lm = LmGraph {
        graph: g,
        tokens,
        targets,
        pass_count,
        params,
        consts,
        logits,
        nll,
        loss,
        boundaries,
        settle_count,
        mask: mask_in,
        round_deltas,
        halt_rounds,
        decay_steps: DEC_STEPS.with(|d| d.borrow().clone()),
    };
    (lm, bars)
}

/// [`lm_forward`], the backward of every weight, and Adam
/// (`tang_train::ModuleAdam`, no weight decay) with the step's learning
/// rate and bias corrections as an input.
pub fn lm_train(dims: &LmDims, beta1: f64, beta2: f64, eps: f64) -> LmTrain {
    let (mut lm, bars) = lm_forward_raw(dims);
    let g = &mut lm.graph;
    // the residual stream's gradients come along, so they can be barriers
    let wrt: Vec<TensorId> = lm.params.iter().chain(&lm.boundaries).copied().collect();
    let mut grads = g.backward(lm.loss, &wrt).unwrap();
    let dboundaries = grads.split_off(lm.params.len());
    lm.boundaries.extend(dboundaries);
    lm.boundaries.extend(bars);
    let g = &mut lm.graph;
    // `LM_CLIP = c > 0`: the gradient of the mean loss per window is scaled
    // down to norm c when it is longer (one norm over all weights)
    let clip: f64 = std::env::var("LM_CLIP").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    if clip > 0.0 {
        let batch = g.shape(lm.tokens)[0].n() as f64;
        let mut total: Option<TensorId> = None;
        for &gr in &grads {
            let shape: Vec<usize> = g.shape(gr).iter().map(|d| d.n()).collect();
            let ix: Vec<Ix> = (0..shape.len()).map(|k| D(k + 1)).collect();
            let sq = ein(g, &[1], &shape, &[(gr, &ix)], |a| a[0] * a[0]);
            total = Some(match total {
                Some(t) => g.map(&[t, sq], |a| a[0] + a[1]).unwrap(),
                None => sq,
            });
        }
        let scale = g
            .map(&[total.unwrap()], move |a| {
                let norm = (a[0] + lit(1e-30)).sqrt() / lit(batch);
                select(norm - lit(clip), lit(clip) / norm, ExprId::ONE)
            })
            .unwrap();
        BARS.with(|b| b.borrow_mut().push(scale));
        let extra = BARS.with(|b| std::mem::take(&mut *b.borrow_mut()));
        lm.boundaries.extend(extra);
        for gr in grads.iter_mut() {
            let shape: Vec<usize> = g.shape(*gr).iter().map(|d| d.n()).collect();
            let id: Vec<Ix> = (0..shape.len()).map(D).collect();
            *gr = ein(g, &shape, &[], &[(*gr, &id), (scale, &[C(0)])], |a| a[0] * a[1]);
        }
    }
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
