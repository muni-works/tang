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
        /// 2-D gauge: frames along the canonical route (row 0, then down
        /// the column) from two link rotors per site.
        grid2: bool,
        /// Plaquette features (needs `grid2`): 0 none, 1 the plaquette
        /// holonomy, 2 the control (same four links multiplied along an
        /// open path, so neither gauge-covariant nor trivial on flat links).
        holo: u8,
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
    /// Output classes of the head.
    pub classes: usize,
    /// Grid `(h, w)`, `seq = h·w` row-major.
    pub grid: (usize, usize),
}

pub struct LmGraph {
    pub graph: TensorGraph,
    /// `[batch, seq]`, token ids as floats.
    pub tokens: TensorId,
    pub targets: TensorId,
    /// `[batch, seq]` loss weight of each site.
    pub wts: TensorId,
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
    /// `coordinate d + c`, zero outside the source (guarded)
    Sh(usize, i64),
}
use Ix::{Flip, Sh, C, D};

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
            Sh(d, c) => {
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
#[allow(dead_code)]
fn causal(g: &mut TensorGraph, t: usize) -> TensorId {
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
    let p5 = [b, t, f, n, n];
    let rot = rotors_of(g, u, v);
    // frames F_t = U_t·F_{t−1}, F_{−1} = I: the affine scan S_t = U_t·S_{t−1} + [t = 0]·U_t
    let pos = g.iota(&[t], 0);
    let first = ein(
        g,
        &p5,
        &[],
        &[(rot, &[D(0), D(1), D(2), D(3), D(4)]), (pos, &[D(1)])],
        |a| select(lit(0.5) - a[1], a[0], ExprId::ZERO),
    );
    g.linear_scan(rot, first, 1, false, false).unwrap()
}

/// Plane rotors `[b, t, f, n, n]` of `u`, `v` (`[b, t, f, n]`).
fn rotors_of(g: &mut TensorGraph, u: TensorId, v: TensorId) -> TensorId {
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
    ein(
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
    )
}

/// 2-D frames `[b, h·w, f, n, n]` from link rotors `r6`, `d6`
/// (`[b, h, w, f, n, n]`; `r6[y, x]` is the link `(y, x−1) → (y, x)`,
/// `d6[y, x]` the link `(y−1, x) → (y, x)`): transport from the origin
/// along row 0, then down the column,
/// `F(0, x) = R(0, x)·F(0, x−1)`, `F(y, x) = D(y, x)·F(y−1, x)`.
pub fn grid_frames(g: &mut TensorGraph, r6: TensorId, d6: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(r6).iter().map(|d| d.n()).collect();
    let (b, h, w, f, n) = (s[0], s[1], s[2], s[3], s[4]);
    let p5 = [b, w, f, n, n];
    let r0 = ein(
        g,
        &p5,
        &[],
        &[(r6, &[D(0), C(0), D(1), D(2), D(3), D(4)])],
        |a| a[0],
    );
    let xpos = g.iota(&[w], 0);
    let first = ein(
        g,
        &p5,
        &[],
        &[(r0, &[D(0), D(1), D(2), D(3), D(4)]), (xpos, &[D(1)])],
        |a| select(lit(0.5) - a[1], a[0], ExprId::ZERO),
    );
    let frow = g.linear_scan(r0, first, 1, false, false).unwrap();
    let ypos = g.iota(&[h], 0);
    let init = ein(
        g,
        &s,
        &[],
        &[(frow, &[D(0), D(2), D(3), D(4), D(5)]), (ypos, &[D(1)])],
        |a| select(lit(0.5) - a[1], a[0], ExprId::ZERO),
    );
    let fr = g.linear_scan(d6, init, 1, false, false).unwrap();
    g.reshape(fr, &[b, h * w, f, n, n]).unwrap()
}

/// Plaquette holonomy minus identity, `Q = m·(P − I)` (`[b, h, w, f, n, n]`),
/// based at the lower-right corner `(y, x)` of each unit square:
/// `P = D(y, x)·R(y−1, x)·[R(y, x)·D(y, x−1)]ᵀ` (the two routes from
/// `(y−1, x−1)` to `(y, x)`); `m = [y ≥ 1 ∧ x ≥ 1]`. Under site rotations
/// `g`, `P(y, x) → g(y, x)·P·g(y, x)ᵀ`.
///
/// `closed = false` is the control: `D(y, x)·R(y−1, x)·R(y, x)·D(y, x−1)`,
/// the same links without the return leg inverted.
pub fn plaquette(g: &mut TensorGraph, r6: TensorId, d6: TensorId, closed: bool) -> TensorId {
    let s: Vec<usize> = g.shape(r6).iter().map(|d| d.n()).collect();
    let (h, w, n) = (s[1], s[2], s[4]);
    let l: &[Ix] = &[D(0), D(1), D(2), D(3), D(4), D(6)];
    let a = ein(
        g,
        &s,
        &[n],
        &[(d6, l), (r6, &[D(0), Sh(1, -1), D(2), D(3), D(6), D(5)])],
        |a| a[0] * a[1],
    );
    let bm = ein(
        g,
        &s,
        &[n],
        &[(r6, l), (d6, &[D(0), D(1), Sh(2, -1), D(3), D(6), D(5)])],
        |a| a[0] * a[1],
    );
    let p = ein(
        g,
        &s,
        &[n],
        &[
            (a, l),
            (
                bm,
                if closed {
                    &[D(0), D(1), D(2), D(3), D(5), D(6)]
                } else {
                    &[D(0), D(1), D(2), D(3), D(6), D(5)]
                },
            ),
        ],
        |a| a[0] * a[1],
    );
    let eye_n = eye(g, n);
    let ypos = g.iota(&[h], 0);
    let xpos = g.iota(&[w], 0);
    ein(
        g,
        &s,
        &[],
        &[
            (p, &[D(0), D(1), D(2), D(3), D(4), D(5)]),
            (eye_n, &[D(4), D(5)]),
            (ypos, &[D(1)]),
            (xpos, &[D(2)]),
        ],
        |a| {
            select(
                a[2] - lit(0.5),
                select(a[3] - lit(0.5), a[0] - a[1], ExprId::ZERO),
                ExprId::ZERO,
            )
        },
    )
}

/// The gauge-invariant and covariant plaquette features of `q6`
/// ([`plaquette`]) and states `psi [b, t, f, n]`: `τ = −tr(Q)/n`
/// (`[b, t, f]`, `1 − tr(P)/n`), `Q·ψ` and `Qᵀ·ψ` (`[b, t, f, n]`).
pub fn plaquette_features(
    g: &mut TensorGraph,
    q6: TensorId,
    psi: TensorId,
) -> (TensorId, TensorId, TensorId) {
    let s: Vec<usize> = g.shape(psi).iter().map(|d| d.n()).collect();
    let (b, t, f, n) = (s[0], s[1], s[2], s[3]);
    let q5 = g.reshape(q6, &[b, t, f, n, n]).unwrap();
    let eye_n = eye(g, n);
    // trace in two short reductions (one n·n reduction hits a CUDA codegen bug)
    let diag = ein(
        g,
        &s,
        &[n],
        &[(q5, &[D(0), D(1), D(2), D(3), D(4)]), (eye_n, &[D(3), D(4)])],
        |a| a[0] * a[1],
    );
    let tau = ein(
        g,
        &[b, t, f],
        &[n],
        &[(diag, &[D(0), D(1), D(2), D(3)])],
        |a| lit(-1.0 / n as f64) * a[0],
    );
    let vk: &[Ix] = &[D(0), D(1), D(2), D(4)];
    let qpsi = ein(
        g,
        &s,
        &[n],
        &[(q5, &[D(0), D(1), D(2), D(3), D(4)]), (psi, vk)],
        |a| a[0] * a[1],
    );
    let qtpsi = ein(
        g,
        &s,
        &[n],
        &[(q5, &[D(0), D(1), D(2), D(4), D(3)]), (psi, vk)],
        |a| a[0] * a[1],
    );
    (tau, qpsi, qtpsi)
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
    qk: bool,
    grid: Option<(usize, usize, u8)>,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (f, n) = (fibers, d / fibers);
    let half = d / 2;
    assert!(
        d == f * n && n % 2 == 0,
        "d_model = fibers · even fiber_dim"
    );

    let conn_u = g.input(&[d, d]);
    let conn_v = g.input(&[d, d]);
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
    if let Some((wq, wk)) = maps {
        weights.extend([wq, wk]);
    }

    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p4 = [b, t, f, n];
    let p3 = [b, t, f];

    let x4 = g.reshape(x, &p4).unwrap();
    let mut psi = normalize_fibers(g, x4);

    // token rotors U_t = I − s1·B + s2·B², B = u vᵀ − v uᵀ
    let psi3 = g.reshape(psi, &[b, t, d]).unwrap();
    let u = linear_nt(g, psi3, conn_u);
    let v = linear_nt(g, psi3, conn_v);
    let u = g.reshape(u, &p4).unwrap();
    let v = g.reshape(v, &p4).unwrap();
    let eye_n = eye(g, n);
    // 2-D: a second pair of maps for the link from above; frames along the
    // canonical route; optional plaquette holonomies
    let mut holo = None;
    let frames = match grid {
        None => frames_of(g, u, v),
        Some((gh, gw, with_holo)) => {
            assert_eq!(gh * gw, t, "grid");
            let conn_du = g.input(&[d, d]);
            let conn_dv = g.input(&[d, d]);
            weights.extend([conn_du, conn_dv]);
            let du = linear_nt(g, psi3, conn_du);
            let dv = linear_nt(g, psi3, conn_dv);
            let du = g.reshape(du, &p4).unwrap();
            let dv = g.reshape(dv, &p4).unwrap();
            let rr = rotors_of(g, u, v);
            let rd = rotors_of(g, du, dv);
            let p6 = [b, gh, gw, f, n, n];
            let r6 = g.reshape(rr, &p6).unwrap();
            let d6 = g.reshape(rd, &p6).unwrap();
            if with_holo > 0 {
                let hol_sal = g.input(&[f]);
                let hol_kappa = g.input(&[f, 2]);
                let hol_gate = g.input(&[half, f]);
                weights.extend([hol_sal, hol_kappa, hol_gate]);
                let q6 = plaquette(g, r6, d6, with_holo == 1);
                holo = Some((q6, hol_sal, hol_kappa, hol_gate));
            }
            grid_frames(g, r6, d6)
        }
    };
    // τ is fixed over the passes (links come from the block's input)
    let tau = holo.map(|(q6, ..)| plaquette_features(g, q6, psi).0);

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

    // attention is bidirectional in this thread (no causal mask)
    // the state after each window's own number of passes
    let mut stopped = psi;
    for pass in 1..=passes {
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
        let masked = match (holo, tau) {
            (Some((_, hol_sal, ..)), Some(tau)) => ein(
                g,
                &sp,
                &[],
                &[
                    (dot, id4),
                    (beta, &[D(1)]),
                    (sal, &[D(0), D(3), D(1)]),
                    (tau, &[D(0), D(3), D(1)]),
                    (hol_sal, &[D(1)]),
                ],
                |a| a[0] * a[1] + a[2] + a[3] * a[4],
            ),
            _ => ein(
                g,
                &sp,
                &[],
                &[(dot, id4), (beta, &[D(1)]), (sal, &[D(0), D(3), D(1)])],
                |a| a[0] * a[1] + a[2],
            ),
        };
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
                (bar, &[D(0), D(4), D(2), D(3)]),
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
        // curvature acts on the state: μ += κ₀·Qψ + κ₁·Qᵀψ (covariant)
        let mu = match holo {
            Some((q6, _, kappa, _)) => {
                let (_, qpsi, qtpsi) = plaquette_features(g, q6, psi);
                ein(
                    g,
                    &p4,
                    &[],
                    &[
                        (mu, id4),
                        (qpsi, id4),
                        (qtpsi, id4),
                        (kappa, &[D(2), C(0)]),
                        (kappa, &[D(2), C(1)]),
                    ],
                    |a| a[0] + a[3] * a[1] + a[4] * a[2],
                )
            }
            None => mu,
        };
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
        let post = g.reshape(y, &[b, t, d]).unwrap();
        let gate = linear_nt(g, post, catalyst_gate);
        let mixed = linear_nt(g, post, mix);
        let mixed = g.reshape(mixed, &[b, t, half, 2]).unwrap();
        let rotated = match (holo, tau) {
            (Some((.., hol_gate)), Some(tau)) => {
                let tg = ein(
                    g,
                    &[b, t, half],
                    &[f],
                    &[(tau, &[D(0), D(1), D(3)]), (hol_gate, &[D(2), D(3)])],
                    |a| a[0] * a[1],
                );
                givens(g, mixed, &[(gate, id3), (tg, id3)], |a| {
                    let th = (a[0] + a[1]).tanh();
                    (th.cos(), th.sin())
                })
            }
            _ => givens(g, mixed, &[(gate, id3)], |a| {
                let th = a[0].tanh();
                (th.cos(), th.sin())
            }),
        };
        let rotated = g.reshape(rotated, &p4).unwrap();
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
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let ff = 2 * d;
    let rms1 = g.input(&[d]);
    let wq = g.input(&[d, d]);
    let wk = g.input(&[d, d]);
    let wv = g.input(&[d, d]);
    let wo = g.input(&[d, d]);
    let rms2 = g.input(&[d]);
    let w_gate = g.input(&[ff, d]);
    let b_gate = g.input(&[ff]);
    let w_up = g.input(&[ff, d]);
    let b_up = g.input(&[ff]);
    let w_down = g.input(&[d, ff]);
    let b_down = g.input(&[d]);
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
    let scale = 1.0 / (dh as f64).sqrt();
    let masked = g.map(&[scores], |a| a[0] * lit(scale)).unwrap();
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
        classes,
        grid: (gh, gw),
    } = *dims;
    assert_eq!(gh * gw, t, "seq = h·w");
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let wts = g.input(&[b, t]);
    let pass_count = matches!(
        arch,
        Arch::Spin {
            per_window: true,
            ..
        }
    )
    .then(|| g.input(&[b]));
    let emb = g.input(&[vocab, d]);
    let mut params = vec![emb];
    let mut consts = Vec::new();
    let mut h = g.gather(emb, 0, tokens, false).unwrap();
    let mut boundaries = Vec::new();
    let with_rope = matches!(arch, Arch::Rope | Arch::Frame { rope: true, .. });
    let tables = with_rope.then(|| {
        let half = d / 2;
        let (cos, sin) = (g.input(&[t, half]), g.input(&[t, half]));
        let table = |f: fn(f64) -> f64| -> Vec<f64> {
            (0..t * half)
                .map(|j| {
                    // 2-D rotary: each head's first pairs turn with x, the rest with y
                    let hp = half / heads;
                    let (pos, i) = (j / half, (j % half) % hp);
                    let per = (hp / 2).max(1);
                    let (coord, k) = if i < per { (pos % gw, i) } else { (pos / gw, i - per) };
                    f(coord as f64 / ROPE_BASE.powf(k as f64 / per as f64))
                })
                .collect()
        };
        consts.push((cos, table(f64::cos)));
        consts.push((sin, table(f64::sin)));
        (cos, sin)
    });
    for _ in 0..layers {
        let (out, w) = match arch {
            Arch::Spin {
                fibers,
                passes,
                reflections,
                ns_steps,
                qk,
                grid2,
                holo,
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
                grid2.then_some((gh, gw, holo)),
            ),
            Arch::Rope => rope_block(&mut g, h, tables, None, heads),
            Arch::Frame { fibers, anchor, .. } => rope_block(&mut g, h, tables, Some((fibers, anchor)), heads),
        };
        params.extend(w);
        h = out;
        boundaries.push(h);
    }
    let embed_vocab = vocab;
    let vocab = classes;
    let _ = embed_vocab;
    let w_head = g.input(&[vocab, d]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    let logits = linear_nt(&mut g, h, w_head);
    let logits = add_bias(&mut g, logits, b_head);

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
    let loss = ein(
        &mut g,
        &[1],
        &[b, t],
        &[(nll, &[D(1), D(2)]), (wts, &[D(1), D(2)])],
        |a| a[0] * a[1],
    );
    LmGraph {
        graph: g,
        tokens,
        targets,
        wts,
        pass_count,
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
