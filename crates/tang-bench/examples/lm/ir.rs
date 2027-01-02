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
/// RoPE base (audit 2026-12-26: 10000 for the subword LM; the old 32 was
/// the char-level `rope_stack` value and is never right here).
pub const ROPE_BASE: f64 = 10000.0;

/// Everything that used to come from `LM_*` environment variables inside
/// the graph builders (audit: no `env::set_var` side channels). Callers
/// build it from their own config or checkpoint header; only `lm_tput`
/// still reads the old variable names, through [`LmOpts::from_env`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LmOpts {
    /// SwiGLU hidden width of the `Rope` blocks (0 = `2·d`).
    pub ffh: usize,
    pub rope_base: f64,
    /// With `Arch::Spin`: mask of the layers that are SpinBlocks (0 = all).
    pub hybrid: u64,
    /// Sliding-window attention width of the `Rope` blocks (0 = full causal).
    pub band: usize,
    /// The whole stack applied this many times with the same weights.
    pub loops: usize,
    /// Transformer: R rounds, each window read after its own round.
    pub loop_rand: usize,
    /// The `Rope` blocks' recency term.
    pub rope_decay: bool,
    /// tang's own dense gather backward for the embedding.
    pub emb_dense: bool,
    /// Document separator token: with `Some(eot)` a position attends only
    /// to keys of its own document, SpinBlock frames and recency sums
    /// restart at each document, and the separator opens the next document
    /// (so no loss term is conditioned on another document).
    pub eot: Option<usize>,
}

impl Default for LmOpts {
    fn default() -> Self {
        LmOpts { ffh: 0, rope_base: ROPE_BASE, hybrid: 0, band: 0, loops: 1, loop_rand: 0, rope_decay: false, emb_dense: false, eot: None }
    }
}

impl LmOpts {
    /// The old `LM_*` variables (`lm_tput` only).
    #[allow(dead_code)]
    pub fn from_env() -> Self {
        fn get<T: std::str::FromStr>(k: &str) -> Option<T> {
            std::env::var(k).ok().and_then(|v| v.parse().ok())
        }
        let d = LmOpts::default();
        LmOpts {
            ffh: get("LM_FFH").unwrap_or(d.ffh),
            rope_base: get("LM_ROPE_BASE").unwrap_or(d.rope_base),
            hybrid: get("LM_HYBRID").unwrap_or(d.hybrid),
            band: get("LM_BAND").unwrap_or(d.band),
            loops: get("LM_LOOP").unwrap_or(d.loops),
            loop_rand: get("LM_LOOP_RAND").unwrap_or(d.loop_rand),
            rope_decay: std::env::var("LM_ROPE_DECAY").as_deref() == Ok("1"),
            emb_dense: std::env::var("LM_EMB_GRAD").as_deref() == Ok("dense"),
            eot: get::<usize>("LM_EOT_MASK"),
        }
    }
}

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
    pub opt: LmOpts,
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
    /// `[batch, seq, d_model]` final hidden state immediately before `lm_head`.
    pub hidden: TensorId,
    /// `[batch, seq, vocab]`.
    pub logits: TensorId,
    /// `[batch, seq]`, nats.
    pub nll: TensorId,
    /// `[1]`: `Σ nll / seq`, the sum over windows of each window's mean.
    pub loss: TensorId,
    /// Every block's output.
    pub boundaries: Vec<TensorId>,
    /// The gathered embedding `[b, t, d]`.
    pub h0: TensorId,
    /// Weights AdamW must not decay: the embedding and every SpinBlock's
    /// mixer normals (unit directions; decay only fights their renormalisation).
    pub no_decay: Vec<TensorId>,
    pub opt: LmOpts,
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
    /// `coordinate d + c` (a guarded read: out-of-bounds reads 0)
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
    let id5: &[Ix] = &[D(0), D(1), D(2), D(3), D(4)];
    if let Some((_, start)) = DOC.with(|d| d.get()) {
        // documents: the frame restarts at each document's first position,
        // S_t = [not start]·U_t·S_{t−1} + [start]·U_t
        let st: &[Ix] = &[D(0), D(1)];
        let a = ein(g, &p5, &[], &[(rot, id5), (start, st)], |a| select(lit(0.5) - a[1], a[0], ExprId::ZERO));
        let first = ein(g, &p5, &[], &[(rot, id5), (start, st)], |a| select(a[1] - lit(0.5), a[0], ExprId::ZERO));
        return g.linear_scan(a, first, 1, false, false).unwrap();
    }
    let pos = g.iota(&[t], 0);
    let first = ein(
        g,
        &p5,
        &[],
        &[(rot, id5), (pos, &[D(1)])],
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
    /// `LM_LOOP`: weights declared by a block (`record`), or the weights of an
    /// earlier application to hand out again in the same order (`replay`).
    static PINS: std::cell::RefCell<(Vec<TensorId>, Option<(Vec<TensorId>, usize)>)> =
        const { std::cell::RefCell::new((Vec::new(), None)) };
}

thread_local! {
    /// While `lm_forward` builds a graph with `LmOpts::eot`: per position its
    /// document index `seg [b, t]` (1, 2, … counted from the window start) and
    /// `start [b, t]` (1 where a document starts: position 0 and every
    /// separator).
    static DOC: std::cell::Cell<Option<(TensorId, TensorId)>> = const { std::cell::Cell::new(None) };
    /// SpinBlock mixer normals declared while building (no weight decay).
    static NO_DECAY: std::cell::RefCell<Vec<TensorId>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// The document mask args for query coord `i`, key coord `j` and batch coord
/// `bc` of an ein, to be appended to its args: `(seg_i, seg_j)`.
fn doc_args(bc: usize, i: usize, j: usize) -> Option<(TensorId, [Ix; 2], [Ix; 2])> {
    DOC.with(|d| d.get()).map(|(seg, _)| (seg, [D(bc), D(i)], [D(bc), D(j)]))
}

/// Additive mask term from `(seg_i, seg_j)`: 0 inside one document, −1e30
/// across (`seg_j ≤ seg_i` wherever the causal mask is open).
fn doc_term(seg_i: ExprId, seg_j: ExprId) -> ExprId {
    select(seg_j - seg_i + lit(0.5), ExprId::ZERO, lit(-1e30))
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
    NO_DECAY.with(|nd| nd.borrow_mut().extend(per_pass.iter().map(|w| w.5)));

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
            let nx = ein(g, &[f, n, n], &[n], &[(nm, l), (xinv, r)], |a| a[0] * a[1]);
            let xnx = ein(g, &[f, n, n], &[n], &[(xinv, l), (nx, r)], |a| a[0] * a[1]);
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
        let mut args: Vec<(TensorId, &[Ix])> = vec![(step, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])];
        let da = doc_args(0, 1, 3);
        if let Some((seg, si, sj)) = &da {
            args.push((*seg, si));
            args.push((*seg, sj));
        }
        let doc = da.is_some();
        ein(g, &[b, t, f], &[t], &args, move |a| {
            let m = if doc { a[1] + doc_term(a[2], a[3]) } else { a[1] };
            a[0] * m.exp()
        })
    });
    // the state after each window's own number of passes
    let mut stopped = psi;
    for pass in 1..=passes {
        let (_, _, _, salience, anchor, _, catalyst_gate) = per_pass[pass - 1];
        let (ninv, beta, cfac, mix) = derived[pass - 1];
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
            let mut hargs: Vec<(TensorId, &[Ix])> = vec![
                (dot, id5),
                (beta, &[D(1)]),
                (sal, &[D(0), D(4), D(1), D(2)]),
                (mask, &[D(3), D(4)]),
            ];
            let da = doc_args(0, 3, 4);
            if let Some((seg, si, sj)) = &da {
                hargs.push((*seg, si));
                hargs.push((*seg, sj));
            }
            let doc = da.is_some();
            let masked = ein(g, &sp, &[], &hargs, move |a| {
                let sc = a[0] * a[1] + a[2] + a[3];
                if doc { sc + doc_term(a[4], a[5]) } else { sc }
            });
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
                &[(salience, &[D(2), D(3)]), (psi, id4)],
                |a| a[0] * a[1],
            );
            // scores over (b, f, i, j): β·⟨ψ̄_i, ψ̄_j⟩ + salience·ψ_j, causal
            let sp = [b, f, t, t];
            let (bar_q, bar_k) = match maps {
                Some((wq, wk)) => (fiber_linear(g, bar, wq), fiber_linear(g, bar, wk)),
                None => (bar, bar),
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
            let da = doc_args(0, 2, 3);
            let at = margs.len();
            if let Some((seg, si, sj)) = &da {
                margs.push((*seg, si));
                margs.push((*seg, sj));
            }
            let doc = da.is_some();
            let masked = ein(g, &sp, &[], &margs, move |a| {
                let sc = a[0] * a[1] + a[2] + a[3];
                let sc = if dec_on { sc - (a[4] - a[5]) } else { sc };
                if doc { sc + doc_term(a[at], a[at + 1]) } else { sc }
            });
            let m = g.reduce(masked, 3, Monoid::max()).unwrap();
            let mb = g.broadcast(m, &sp).unwrap();
            let p = g.map(&[masked, mb], |a| (a[0] - a[1]).exp()).unwrap();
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
fn rope_block(
    g: &mut TensorGraph,
    x: TensorId,
    tables: Option<(TensorId, TensorId)>,
    frame: Option<(usize, bool)>,
    heads: usize,
    decay: bool,
    ffh: usize,
    band: usize,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let ff = if ffh > 0 { ffh } else { 2 * d };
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
    // sliding window when `band > 0`: each position sees its last `band` positions only
    let mask = if band > 0 && band < t { banded(g, t, band) } else { causal(g, t) };
    let scale = 1.0 / (dh as f64).sqrt();
    // the SpinBlock's recency term, per head (ported from spin_longctx):
    // C_t = Σ_{k≤t, same doc} softplus(w_h·h1_k + b_h)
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
        let mut cargs: Vec<(TensorId, &[Ix])> = vec![(step, &[D(0), D(3), D(2)]), (mask, &[D(1), D(3)])];
        let da = doc_args(0, 1, 3);
        if let Some((seg, si, sj)) = &da {
            cargs.push((*seg, si));
            cargs.push((*seg, sj));
        }
        let doc = da.is_some();
        ein(g, &[b, t, heads], &[t], &cargs, move |a| {
            let m = if doc { a[1] + doc_term(a[2], a[3]) } else { a[1] };
            a[0] * m.exp()
        })
    });
    let mut margs: Vec<(TensorId, &[Ix])> = vec![(scores, id4), (mask, &[D(2), D(3)])];
    if let Some(c) = cum {
        margs.push((c, &[D(0), D(2), D(1)]));
        margs.push((c, &[D(0), D(3), D(1)]));
    }
    let da = doc_args(0, 2, 3);
    let at = margs.len();
    if let Some((seg, si, sj)) = &da {
        margs.push((*seg, si));
        margs.push((*seg, sj));
    }
    let doc = da.is_some();
    let masked = ein(g, &sp, &[], &margs, move |a| {
        let sc = a[0] * lit(scale) + a[1];
        let sc = if decay { sc - (a[2] - a[3]) } else { sc };
        if doc { sc + doc_term(a[at], a[at + 1]) } else { sc }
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
        opt,
    } = *dims;
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let loop_rand = if matches!(arch, Arch::Spin { .. }) { 0 } else { opt.loop_rand };
    let pass_count = (matches!(
        arch,
        Arch::Spin {
            per_window: true,
            ..
        }
    ) || loop_rand > 0)
    .then(|| g.input(&[b]));
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut consts = Vec::new();
    let mut h = g.gather(emb, 0, tokens, false).unwrap();
    let h0 = h;
    let mut boundaries = Vec::new();
    NO_DECAY.with(|nd| nd.borrow_mut().clear());
    let loss_mask = if let Some(eot) = opt.eot {
        let is_eot = g
            .map(&[tokens], move |a| {
                let off = a[0] - lit(eot as f64);
                select(lit(0.25) - off * off, ExprId::ONE, ExprId::ZERO)
            })
            .unwrap();
        let pos = g.iota(&[t], 0);
        // A new document starts at position 0 and immediately after every EOT separator.
        let start = ein(
            &mut g,
            &[b, t],
            &[],
            &[(is_eot, &[D(0), Shift(1, -1)]), (pos, &[D(1)])],
            |a| select(lit(0.5) - a[1], ExprId::ONE, a[0]),
        );
        // seg[b, i] = Σ_{j ≤ i} start[b, j] (1, 2, ... per document).
        let seg = ein(
            &mut g,
            &[b, t],
            &[t],
            &[(start, &[D(0), D(2)]), (pos, &[D(1)]), (pos, &[D(2)])],
            |a| select(a[1] - a[2] + lit(0.5), a[0], ExprId::ZERO),
        );
        DOC.with(|dc| dc.set(Some((seg, start))));
        // Mask loss at EOT input positions (their target is the next document's first token).
        Some(g.map(&[is_eot], |a| ExprId::ONE - a[0]).unwrap())
    } else {
        DOC.with(|dc| dc.set(None));
        None
    };
    let hybrid = if matches!(arch, Arch::Spin { .. }) { opt.hybrid } else { 0 };
    let with_rope = matches!(arch, Arch::Rope | Arch::Frame { rope: true, .. }) || hybrid != 0;
    let rope_base = opt.rope_base;
    let tables = with_rope.then(|| {
        let half = d / 2;
        let (cos, sin) = (g.input(&[t, half]), g.input(&[t, half]));
        let table = |f: fn(f64) -> f64| -> Vec<f64> {
            (0..t * half)
                .map(|j| {
                    let (pos, i) = (j / half, (j % half) % (half / heads));
                    f(pos as f64 / rope_base.powf(2.0 * i as f64 / (d / heads) as f64))
                })
                .collect()
        };
        consts.push((cos, table(f64::cos)));
        consts.push((sin, table(f64::sin)));
        (cos, sin)
    });
    let loops = if loop_rand > 0 { loop_rand } else { opt.loops.max(1) };
    let mut picked_h: Option<TensorId> = None;
    let mut declared: Vec<Vec<TensorId>> = Vec::new();
    for step in 0..layers * loops {
        let (round, l) = (step / layers, step % layers);
        PINS.with(|p| *p.borrow_mut() = (Vec::new(), (round > 0).then(|| (declared[l].clone(), 0))));
        let (out, w) = match arch {
            Arch::Spin { .. } if hybrid != 0 && hybrid >> l & 1 == 0 => {
                rope_block(&mut g, h, tables, None, heads, false, opt.ffh, opt.band)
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
            ),
            Arch::Rope => rope_block(&mut g, h, tables, None, heads, opt.rope_decay, opt.ffh, opt.band),
            Arch::Frame { fibers, anchor, .. } => {
                rope_block(&mut g, h, tables, Some((fibers, anchor)), heads, false, opt.ffh, opt.band)
            }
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
    DOC.with(|dc| dc.set(None));
    let mut no_decay = vec![emb];
    for id in NO_DECAY.with(|nd| std::mem::take(&mut *nd.borrow_mut())) {
        if !no_decay.contains(&id) {
            no_decay.push(id);
        }
    }
    if let Some(p) = picked_h {
        h = p;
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
    let loss = if let Some(lm_mask) = loss_mask {
        let sum_nll = ein(
            &mut g,
            &[1],
            &[b, t],
            &[(nll, &[D(1), D(2)]), (lm_mask, &[D(1), D(2)])],
            |a| a[0] * a[1],
        );
        let cnt = ein(&mut g, &[1], &[b, t], &[(lm_mask, &[D(1), D(2)])], |a| a[0]);
        g.map(&[sum_nll, cnt], move |a| {
            select(a[1] - lit(0.5), a[0] * lit(b as f64) / a[1], ExprId::ZERO)
        })
        .unwrap()
    } else {
        ein(&mut g, &[1], &[b, t], &[(nll, &[D(1), D(2)])], |a| {
            a[0] / lit(t as f64)
        })
    };
    LmGraph {
        graph: g,
        tokens,
        targets,
        pass_count,
        params,
        consts,
        hidden: h,
        logits,
        nll,
        loss,
        boundaries,
        h0,
        no_decay,
        opt,
    }
}

/// [`lm_forward`], the backward of every weight, and Adam
/// (`tang_train::ModuleAdam`, no weight decay) with the step's learning
/// rate and bias corrections as an input.

/// `∂loss/∂params` (in `lm.params` order); the residual stream's gradients are
/// appended to `lm.boundaries` so they can be barriers.
fn param_grads(lm: &mut LmGraph) -> Vec<TensorId> {
    let g = &mut lm.graph;
    // the residual stream's gradients come along, so they can be barriers
    // `opt.emb_dense` keeps tang's own gather backward (a dense gated
    // sum over the vocab, no tensor cores); default: ∂emb = onehotᵀ·∂h0, a
    // contraction the matmul tiles take.
    let dense = lm.opt.emb_dense;
    if dense {
        let wrt: Vec<TensorId> = lm.params.iter().chain(&lm.boundaries).copied().collect();
        let mut grads = g.backward(lm.loss, &wrt).unwrap();
        let dboundaries = grads.split_off(lm.params.len());
        lm.boundaries.extend(dboundaries);
        grads
    } else {
        // params[0] is the embedding; differentiate w.r.t. h0 instead
        let wrt: Vec<TensorId> = lm.params[1..].iter().chain(&lm.boundaries).chain([&lm.h0]).copied().collect();
        let mut grads = g.backward(lm.loss, &wrt).unwrap();
        let dh0 = grads.pop().unwrap();
        let dboundaries = grads.split_off(lm.params.len() - 1);
        lm.boundaries.extend(dboundaries);
        let es: Vec<usize> = g.shape(lm.params[0]).iter().map(|d| d.n()).collect();
        let hs: Vec<usize> = g.shape(lm.h0).iter().map(|d| d.n()).collect();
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
        let demb = ein(
            g,
            &es,
            &[hs[0], hs[1]],
            &[(onehot, &[D(2), D(3), D(0)]), (dh0, &[D(2), D(3), D(1)])],
            |a| a[0] * a[1],
        );
        grads.insert(0, demb);
        grads
    }
}

pub fn lm_train(dims: &LmDims, beta1: f64, beta2: f64, eps: f64) -> LmTrain {
    let mut lm = lm_forward(dims);
    #[allow(unused_mut)]
    let mut grads = param_grads(&mut lm);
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

/// The trainer's step (lm thread, step 5): `lm_forward`, the gradient of the
/// MEAN next-token loss (nats per token), global-norm clipping applied to every
/// gradient, AdamW (decoupled weight decay on matrices only), and three
/// diagnostics as outputs.
pub struct LmTrainClip {
    pub lm: LmGraph,
    pub states: Vec<ParamState>,
    /// `[1 − β1ᵗ, 1 − β2ᵗ, lr, clip, weight_decay]`.
    pub hyper: TensorId,
    /// `[1]` mean loss, nats/token.
    pub mean_loss: TensorId,
    /// `[1]` ‖g‖² before clipping.
    pub grad_sq: TensorId,
    /// `[1]` the factor the gradients were multiplied by (`min(1, clip/‖g‖)`).
    pub clip_scale: TensorId,
    /// `[1]` ‖p₂ − p‖² over all weights (the applied update).
    pub update_sq: TensorId,
    /// `[1]` ‖p‖² before the step.
    pub param_sq: TensorId,
}

impl LmTrainClip {
    /// `[mean_loss, grad_sq, clip_scale, update_sq, param_sq, p2…, m2…, v2…]`.
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.mean_loss, self.grad_sq, self.clip_scale, self.update_sq, self.param_sq];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
    pub const N_DIAG: usize = 5;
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

pub fn lm_train_clip(dims: &LmDims, beta1: f64, beta2: f64, eps: f64) -> LmTrainClip {
    let mut lm = lm_forward(dims);
    let b = dims.batch as f64;
    let g = &mut lm.graph;
    // lm.loss is Σ over windows of each window's mean: divide by the batch
    let mean = g.map(&[lm.loss], |a| a[0] / lit(b)).unwrap();
    lm.loss = mean;
    let grads = param_grads(&mut lm);
    let g = &mut lm.graph;
    let hyper = g.input(&[5]);
    let sqs: Vec<TensorId> = grads.iter().map(|&gr| sum_sq(g, gr)).collect();
    let grad_sq = add_all(g, &sqs);
    // scale = clip / max(‖g‖, clip)  (= 1 when ‖g‖ ≤ clip; clip ≤ 0 disables)
    let clip_scale = ein(g, &[1], &[], &[(grad_sq, &[C(0)]), (hyper, &[C(3)])], |a| {
        let n = (a[0] + lit(1e-30)).sqrt();
        select(a[1] * (n - a[1]), a[1] / n, lit(1.0))
    });
    let pre_sqs: Vec<TensorId> = lm.params.iter().map(|&p| sum_sq(g, p)).collect();
    let param_sq = add_all(g, &pre_sqs);
    let mut states = Vec::new();
    let mut upd = Vec::new();
    for (&p, &gr) in lm.params.iter().zip(&grads) {
        let shape: Vec<usize> = g.shape(p).iter().map(|d| d.n()).collect();
        let id: Vec<Ix> = (0..shape.len()).map(D).collect();
        let (m, v) = (g.input(&shape), g.input(&shape));
        let decay = if shape.len() >= 2 && !lm.no_decay.contains(&p) { 1.0 } else { 0.0 };
        let m2 = ein(g, &shape, &[], &[(m, &id), (gr, &id), (clip_scale, &[C(0)])], |x| {
            x[0] * lit(beta1) + x[1] * x[2] * lit(1.0 - beta1)
        });
        let v2 = ein(g, &shape, &[], &[(v, &id), (gr, &id), (clip_scale, &[C(0)])], |x| {
            let gc = x[1] * x[2];
            x[0] * lit(beta2) + gc * gc * lit(1.0 - beta2)
        });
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
                (hyper, &[C(4)]),
            ],
            move |x| {
                let step = (x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(eps)) + x[0] * x[6] * lit(decay);
                x[0] - x[5] * step
            },
        );
        let d = g.map(&[p2, p], |a| a[0] - a[1]).unwrap();
        upd.push(sum_sq(g, d));
        states.push(ParamState { p, m, v, p2, m2, v2 });
    }
    let update_sq = add_all(g, &upd);
    LmTrainClip { lm, states, hyper, mean_loss: mean, grad_sq, clip_scale, update_sq, param_sq }
}

/// One micro-batch forward + backward + gradient accumulation:
/// `acc_out[i] = keep * acc_in[i] + inv_k * grad[i]`, with `hyper = [keep, inv_k]`.
#[allow(dead_code)]
pub struct LmMicroGrad {
    pub lm: LmGraph,
    pub acc_in: Vec<TensorId>,
    pub acc_out: Vec<TensorId>,
    /// `[keep (0.0 on first micro-step, 1.0 afterwards), inv_k (1.0 / grad_accum)]`.
    pub hyper: TensorId,
    /// `[1]` mean loss of this micro-batch.
    pub mean_loss: TensorId,
}

#[allow(dead_code)]
impl LmMicroGrad {
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.mean_loss];
        o.extend_from_slice(&self.acc_out);
        o
    }
}

#[allow(dead_code)]
pub fn lm_micro_grad(dims: &LmDims) -> LmMicroGrad {
    let mut lm = lm_forward(dims);
    let b = dims.batch as f64;
    let g = &mut lm.graph;
    let mean = g.map(&[lm.loss], |a| a[0] / lit(b)).unwrap();
    lm.loss = mean;
    let grads = param_grads(&mut lm);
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
    LmMicroGrad { lm, acc_in, acc_out, hyper, mean_loss: mean }
}

/// Optimizer-only step for gradient accumulation: global-norm clipping + AdamW
/// on externally accumulated gradients `grads`.
#[allow(dead_code)]
pub struct LmOptStep {
    pub graph: TensorGraph,
    pub grads: Vec<TensorId>,
    pub states: Vec<ParamState>,
    /// `[1 − β1ᵗ, 1 − β2ᵗ, lr, clip, weight_decay]`.
    pub hyper: TensorId,
    pub grad_sq: TensorId,
    pub clip_scale: TensorId,
    pub update_sq: TensorId,
    pub param_sq: TensorId,
}

#[allow(dead_code)]
impl LmOptStep {
    /// `[grad_sq, clip_scale, update_sq, param_sq, p2…, m2…, v2…]`.
    pub fn outputs(&self) -> Vec<TensorId> {
        let mut o = vec![self.grad_sq, self.clip_scale, self.update_sq, self.param_sq];
        o.extend(self.states.iter().map(|s| s.p2));
        o.extend(self.states.iter().map(|s| s.m2));
        o.extend(self.states.iter().map(|s| s.v2));
        o
    }
    pub const N_DIAG: usize = 4;
}

#[allow(dead_code)]
pub fn lm_opt_step(shapes: &[Vec<usize>], decay_mask: &[bool], beta1: f64, beta2: f64, eps: f64) -> LmOptStep {
    let mut g = TensorGraph::new();
    let hyper = g.input(&[5]);
    let mut params = Vec::with_capacity(shapes.len());
    let mut grads = Vec::with_capacity(shapes.len());
    for s in shapes {
        params.push(g.input(s));
    }
    for s in shapes {
        grads.push(g.input(s));
    }
    let sqs: Vec<TensorId> = grads.iter().map(|&gr| sum_sq(&mut g, gr)).collect();
    let grad_sq = add_all(&mut g, &sqs);
    let clip_scale = ein(&mut g, &[1], &[], &[(grad_sq, &[C(0)]), (hyper, &[C(3)])], |a| {
        let n = (a[0] + lit(1e-30)).sqrt();
        select(a[1] * (n - a[1]), a[1] / n, lit(1.0))
    });
    let pre_sqs: Vec<TensorId> = params.iter().map(|&p| sum_sq(&mut g, p)).collect();
    let param_sq = add_all(&mut g, &pre_sqs);
    let mut states = Vec::with_capacity(shapes.len());
    let mut upd = Vec::with_capacity(shapes.len());
    for (i, ((&p, &gr), s)) in params.iter().zip(&grads).zip(shapes).enumerate() {
        let id: Vec<Ix> = (0..s.len()).map(D).collect();
        let (m, v) = (g.input(s), g.input(s));
        let decay = if decay_mask[i] { 1.0 } else { 0.0 };
        let m2 = ein(&mut g, s, &[], &[(m, &id), (gr, &id), (clip_scale, &[C(0)])], |x| {
            x[0] * lit(beta1) + x[1] * x[2] * lit(1.0 - beta1)
        });
        let v2 = ein(&mut g, s, &[], &[(v, &id), (gr, &id), (clip_scale, &[C(0)])], |x| {
            let gc = x[1] * x[2];
            x[0] * lit(beta2) + gc * gc * lit(1.0 - beta2)
        });
        let p2 = ein(
            &mut g,
            s,
            &[],
            &[
                (p, &id),
                (m2, &id),
                (v2, &id),
                (hyper, &[C(0)]),
                (hyper, &[C(1)]),
                (hyper, &[C(2)]),
                (hyper, &[C(4)]),
            ],
            move |x| {
                let step = (x[1] / x[3]) / ((x[2] / x[4]).sqrt() + lit(eps)) + x[0] * x[6] * lit(decay);
                x[0] - x[5] * step
            },
        );
        let d = g.map(&[p2, p], |a| a[0] - a[1]).unwrap();
        upd.push(sum_sq(&mut g, d));
        states.push(ParamState { p, m, v, p2, m2, v2 });
    }
    let update_sq = add_all(&mut g, &upd);
    LmOptStep { graph: g, grads, states, hyper, grad_sq, clip_scale, update_sq, param_sq }
}
