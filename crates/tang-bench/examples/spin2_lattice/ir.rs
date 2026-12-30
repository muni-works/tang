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
/// The rate limiter in use: `GRP_CAP` or [`CAP`].
pub fn cap() -> f64 {
    std::env::var("GRP_CAP").ok().and_then(|v| v.parse().ok()).unwrap_or(CAP)
}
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
        /// `0`: frames are plane rotations of the state space (the CPU
        /// block). `k > 0`: TRUE SPINOR frames: `u`, `v` live in `R^k`, the
        /// frame is the rotor `cos(φ/2) + sin(φ/2)·B̂` of `Spin(k)` acting on
        /// the fiber (spinor space, dim `2·2^⌈(k−1)/2⌉`) by left
        /// multiplication, so a full turn of the plane is `−1`.
        spinor: usize,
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
    /// Outputs of the head (classes).
    pub classes: usize,
    /// Head reads the products `h_i·h_j` instead of `h`.
    pub quad_head: bool,
}

pub struct LmGraph {
    pub graph: TensorGraph,
    /// `[batch, seq]`, token ids as floats.
    pub tokens: TensorId,
    pub targets: TensorId,
    /// `[batch, seq]`: weight of each position's loss (1 at the query).
    pub mask: TensorId,
    /// Frames `[b, t, f, n, n]` of the first spin block.
    pub frames: Option<TensorId>,
    /// `[1]`: the snapping switch of the first spin block (1 = on; a const input).
    pub gate: Option<TensorId>,
    /// `[1]`: weight of the relation penalty (a const input, `GRP_REL`).
    pub rel_w: Option<TensorId>,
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

/// `GRP_LIMIT=tanh`: the rotor angle is `π·tanh(ω/2)` (saturates at a half
/// turn) instead of `cap·atan(ω/cap)`.
pub fn tanh_limit() -> bool {
    std::env::var("GRP_LIMIT").is_ok_and(|v| v == "tanh")
}

/// `GRP_LIMIT=lock`: the rotor angle is `π·sin(π·min(ω, ω0)/(2·ω0))`, `ω0 = cap`:
/// it rises like the default and is EXACTLY a half turn (with zero slope) for every
/// `ω ≥ ω0`, so a half turn is a whole region of weights and not one point.
pub fn lock_limit() -> bool {
    std::env::var("GRP_LIMIT").is_ok_and(|v| v == "lock")
}

/// `GRP_LIMIT=clamp`: the default angle `cap·atan(ω/cap)` cut off at a half turn,
/// `min(·, π)`: it crosses `π` with a finite slope and is exactly `π` beyond.
pub fn clamp_limit() -> bool {
    std::env::var("GRP_LIMIT").is_ok_and(|v| v == "clamp")
}

/// The rotor angle of area `w` on the host.
pub fn phi_of(w: f64) -> f64 {
    if clamp_limit() {
        return (cap() * (w / cap()).atan()).min(std::f64::consts::PI);
    }
    if lock_limit() {
        return std::f64::consts::PI * (std::f64::consts::PI * w.min(cap()) / (2.0 * cap())).sin();
    }
    if tanh_limit() {
        std::f64::consts::PI * (w / 2.0).tanh()
    } else {
        cap() * (w / cap()).atan()
    }
}

/// The rotor angle in the graph and the coefficients `(a, b)` of its series
/// `φ ≈ a·ω·(1 − b·ω²)` at small `ω`.
fn phi_expr(w: ExprId) -> (ExprId, f64, f64) {
    if clamp_limit() {
        let pi = std::f64::consts::PI;
        let phi = lit(cap()) * (w / lit(cap())).atan2(ExprId::ONE);
        return (select(lit(pi) - phi, phi, lit(pi)), 1.0, 1.0 / (3.0 * cap() * cap()));
    }
    if lock_limit() {
        let pi = std::f64::consts::PI;
        let k = pi / (2.0 * cap());
        let wc = select(lit(cap()) - w, w, lit(cap()));
        return (lit(pi) * (wc * lit(k)).sin(), pi * k, k * k / 6.0);
    }
    if tanh_limit() {
        (lit(std::f64::consts::PI) * (w * lit(0.5)).tanh(), std::f64::consts::PI / 2.0, 1.0 / 12.0)
    } else {
        (lit(cap()) * (w / lit(cap())).atan2(ExprId::ONE), 1.0, 1.0 / (3.0 * cap() * cap()))
    }
}

/// `(s1, s2)` of `plane_rotor_coeffs` at `ds = 1`: the rotor is
/// `I − s1·B + s2·B²`, turning by `cap·atan(ω/cap)`.
fn rotor_coefs(uu: ExprId, vv: ExprId, uv: ExprId) -> (ExprId, ExprId) {
    let w2 = uu * vv - uv * uv;
    let big = w2 - lit(1e-8);
    // the large-ω branch on a safe argument, so neither it nor its
    // derivative is ever NaN where the series is selected
    let w2s = select(big, w2, lit(1e-8));
    let w = w2s.sqrt();
    let (phi, pa, pb) = phi_expr(w);
    let half = (phi * lit(0.5)).sin();
    // sin φ/ω ≈ a − (a·b + a³/6)·ω², (1 − cos φ)/ω² ≈ a²/2 − (a²·b + a⁴/24)·ω²
    let s1 = select(big, phi.sin() / w, lit(pa) - lit(pa * pb + pa.powi(3) / 6.0) * w2);
    let s2 = select(
        big,
        lit(2.0) * half * half / w2s,
        lit(pa * pa / 2.0) - lit(pa * pa * pb + pa.powi(4) / 24.0) * w2,
    );
    (s1, s2)
}

/// `GRP_SNAP_ANGLE=q` (q ≥ 1): the forward rotor angle is the nearest multiple of `π/q`
/// (straight-through: the backward sees the smooth angle). `0`: off.
pub fn snap_angle() -> usize {
    std::env::var("GRP_SNAP_ANGLE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// `GRP_SNAP_PLANE=dn`: `u`, `v` are replaced in the forward by their nearest `D_n` roots
/// (`±e_i ± e_j`: the two largest coordinates' signs), straight-through. `ctl`: the same
/// with the roots turned by a fixed generic rotation (not a lattice; the control).
pub fn snap_plane() -> String {
    std::env::var("GRP_SNAP_PLANE").unwrap_or_default()
}

/// `x + gate·detach(snapped − x)`.
fn ste(g: &mut TensorGraph, x: TensorId, snapped: TensorId, gate: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let id: Vec<Ix> = (0..s.len()).map(D).collect();
    let diff = g.map(&[snapped, x], |a| a[0] - a[1]).unwrap();
    let diff = g.detach(diff).unwrap();
    ein(g, &s, &[], &[(x, &id), (diff, &id), (gate, &[C(0)])], |a| a[0] + a[2] * a[1])
}

/// Nearest `D_n` root of every vector of `u [b, t, f, n]` (not differentiated).
fn nearest_root(g: &mut TensorGraph, u: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    let n = s[3];
    let ud = g.detach(u).unwrap();
    // how many coordinates are larger in size than coordinate i
    let count = ein(
        g,
        &s,
        &[n],
        &[(ud, &[D(0), D(1), D(2), D(3)]), (ud, &[D(0), D(1), D(2), D(4)])],
        |a| select(a[1] * a[1] - a[0] * a[0], ExprId::ONE, ExprId::ZERO),
    );
    g.map(&[ud, count], |a| {
        select(lit(1.5) - a[1], select(a[0], ExprId::ONE, lit(-1.0)), ExprId::ZERO)
    })
    .unwrap()
}

/// Moving frames `F_t = U_t·F_{t−1}` (`[b, t, f, n, n]`) of the plane
/// rotors of `u`, `v` (`[b, t, f, n]`). `gate [1]`: 1 = snapping on.
fn frames_of(g: &mut TensorGraph, u: TensorId, v: TensorId, gate: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    let (b, t, f, n) = (s[0], s[1], s[2], s[3]);
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p3 = [b, t, f];
    let (u, v) = if snap_plane() == "dn" {
        let (ru, rv) = (nearest_root(g, u), nearest_root(g, v));
        (ste(g, u, ru, gate), ste(g, v, rv, gate))
    } else {
        (u, v)
    };
    let uu = ein(g, &p3, &[n], &[(u, id4), (u, id4)], |a| a[0] * a[1]);
    let vv = ein(g, &p3, &[n], &[(v, id4), (v, id4)], |a| a[0] * a[1]);
    let uv = ein(g, &p3, &[n], &[(u, id4), (v, id4)], |a| a[0] * a[1]);
    let eye_n = eye(g, n);
    let row: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let col: &[Ix] = &[D(0), D(1), D(2), D(4)];
    let p5 = [b, t, f, n, n];
    let q = snap_angle();
    let (s1, s2) = if q > 0 {
        let pi = std::f64::consts::PI;
        let coef = |g: &mut TensorGraph, second: bool, snapped: bool| {
            ein(g, &p3, &[], &[(uu, id3), (vv, id3), (uv, id3)], |a| {
                if !snapped {
                    let (s1, s2) = rotor_coefs(a[0], a[1], a[2]);
                    return if second { s2 } else { s1 };
                }
                let w2 = a[0] * a[1] - a[2] * a[2];
                let big = w2 - lit(1e-8);
                let w2s = select(big, w2, lit(1e-8));
                let w = w2s.sqrt();
                let (phi, _, _) = phi_expr(w);
                let phi = select(big, phi, ExprId::ZERO);
                // nearest multiple of π/q, 0..=2q steps
                let mut k = ExprId::ZERO;
                for j in 1..=2 * q {
                    k = k + select(phi - lit((j as f64 - 0.5) * pi / q as f64), ExprId::ONE, ExprId::ZERO);
                }
                let ps = k * lit(pi / q as f64);
                // exact zeros and ones where the snapped angle has them
                let clean = |x: ExprId| {
                    let x = select(lit(1e-12) - x * x, ExprId::ZERO, x);
                    let x = select(lit(1e-12) - (x - lit(1.0)) * (x - lit(1.0)), ExprId::ONE, x);
                    select(lit(1e-12) - (x + lit(1.0)) * (x + lit(1.0)), lit(-1.0), x)
                };
                if second {
                    (lit(1.0) - clean(ps.cos())) / w2s
                } else {
                    clean(ps.sin()) / w
                }
            })
        };
        let (a1, a2) = (coef(g, false, false), coef(g, true, false));
        let (b1, b2) = (coef(g, false, true), coef(g, true, true));
        (ste(g, a1, b1, gate), ste(g, a2, b2, gate))
    } else {
        let s1 = ein(g, &p3, &[], &[(uu, id3), (vv, id3), (uv, id3)], |a| rotor_coefs(a[0], a[1], a[2]).0);
        let s2 = ein(g, &p3, &[], &[(uu, id3), (vv, id3), (uv, id3)], |a| rotor_coefs(a[0], a[1], a[2]).1);
        (s1, s2)
    };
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
            (s1, id3),
            (s2, id3),
        ],
        |a| {
            let (s1, s2) = (a[8], a[9]);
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

/// Real dimension of the spinor space used for `Spin(k)`.
pub fn spinor_dim(k: usize) -> usize {
    let q = k.saturating_sub(1).div_ceil(2).max(1);
    2 << q
}

/// `k` real skew anticommuting matrices with square `−1` (`i·`Pauli tensor
/// products, written as real matrices of twice the size), row-major `m×m` each.
pub fn spinor_gammas(k: usize) -> Vec<Vec<f64>> {
    let q = k.saturating_sub(1).div_ceil(2).max(1);
    let nc = 1usize << q;
    // complex Hermitian gammas: (re, im) entries
    type C = (f64, f64);
    let kron = |a: &[C], na: usize, b: &[C], nb: usize| -> Vec<C> {
        let n = na * nb;
        let mut o = vec![(0.0, 0.0); n * n];
        for i in 0..na {
            for j in 0..na {
                for k in 0..nb {
                    for l in 0..nb {
                        let (x, y) = (a[i * na + j], b[k * nb + l]);
                        o[(i * nb + k) * n + j * nb + l] = (x.0 * y.0 - x.1 * y.1, x.0 * y.1 + x.1 * y.0);
                    }
                }
            }
        }
        o
    };
    let id: Vec<C> = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (1.0, 0.0)];
    let sx: Vec<C> = vec![(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (0.0, 0.0)];
    let sy: Vec<C> = vec![(0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (0.0, 0.0)];
    let sz: Vec<C> = vec![(1.0, 0.0), (0.0, 0.0), (0.0, 0.0), (-1.0, 0.0)];
    let mut gam: Vec<Vec<C>> = Vec::new();
    // γ_{2j} = z⊗…⊗z⊗x⊗1…, γ_{2j+1} = z⊗…⊗z⊗y⊗1…, last = z⊗…⊗z
    for j in 0..q {
        for p in [&sx, &sy] {
            let mut m: Vec<C> = vec![(1.0, 0.0)];
            let mut size = 1;
            for s in 0..q {
                let f = if s < j { &sz } else if s == j { p } else { &id };
                m = kron(&m, size, f, 2);
                size *= 2;
            }
            gam.push(m);
        }
    }
    let mut m: Vec<C> = vec![(1.0, 0.0)];
    let mut size = 1;
    for _ in 0..q {
        m = kron(&m, size, &sz, 2);
        size *= 2;
    }
    gam.push(m);
    // i·γ as a real matrix: a + ib → [[a, −b], [b, a]]; i·(a + ib) = −b + ia
    let m2 = 2 * nc;
    gam.iter()
        .take(k)
        .map(|c| {
            let mut r = vec![0.0; m2 * m2];
            for i in 0..nc {
                for j in 0..nc {
                    let (a, bb) = c[i * nc + j];
                    let (re, im) = (-bb, a);
                    r[i * m2 + j] = re;
                    r[(i + nc) * m2 + j + nc] = re;
                    r[i * m2 + j + nc] = -im;
                    r[(i + nc) * m2 + j] = im;
                }
            }
            r
        })
        .collect()
}

/// `G[a, b] = γ_a·γ_b` (`a ≠ b`, zero on the diagonal), `[k, k, m, m]`.
pub fn spinor_bivectors(k: usize) -> Vec<f64> {
    let m = spinor_dim(k);
    let gam = spinor_gammas(k);
    let mut out = vec![0.0; k * k * m * m];
    for a in 0..k {
        for b in 0..k {
            if a == b {
                continue;
            }
            for i in 0..m {
                for j in 0..m {
                    let mut s = 0.0;
                    for l in 0..m {
                        s += gam[a][i * m + l] * gam[b][l * m + j];
                    }
                    out[((a * k + b) * m + i) * m + j] = s;
                }
            }
        }
    }
    out
}

/// Spinor frames `F_t = U_t·F_{t−1}`, `U_t = cos(φ/2)·I + (sin(φ/2)/ω)·Σ u_a v_b γ_aγ_b`,
/// `φ = cap·atan(ω/cap)`, `ω = |u ∧ v|`: `u`, `v` `[b, t, f, k]`, `gam [k, k, m, m]`.
fn frames_of_spinor(g: &mut TensorGraph, u: TensorId, v: TensorId, gam: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(u).iter().map(|d| d.n()).collect();
    let (b, t, f, k) = (s[0], s[1], s[2], s[3]);
    let m = g.shape(gam)[2].n();
    let id3: &[Ix] = &[D(0), D(1), D(2)];
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let p3 = [b, t, f];
    let uu = ein(g, &p3, &[k], &[(u, id4), (u, id4)], |a| a[0] * a[1]);
    let vv = ein(g, &p3, &[k], &[(v, id4), (v, id4)], |a| a[0] * a[1]);
    let uv = ein(g, &p3, &[k], &[(u, id4), (v, id4)], |a| a[0] * a[1]);
    let p5 = [b, t, f, m, m];
    let ua = ein(
        g,
        &[b, t, f, m, m, k],
        &[k],
        &[(v, &[D(0), D(1), D(2), D(6)]), (gam, &[D(5), D(6), D(3), D(4)])],
        |a| a[0] * a[1],
    );
    let bmat = ein(
        g,
        &p5,
        &[k],
        &[(u, &[D(0), D(1), D(2), D(5)]), (ua, &[D(0), D(1), D(2), D(3), D(4), D(5)])],
        |a| a[0] * a[1],
    );
    let eye_m = eye(g, m);
    let rot = ein(
        g,
        &p5,
        &[],
        &[
            (bmat, &[D(0), D(1), D(2), D(3), D(4)]),
            (uu, id3),
            (vv, id3),
            (uv, id3),
            (eye_m, &[D(3), D(4)]),
        ],
        |a| {
            let w2 = a[1] * a[2] - a[3] * a[3];
            let big = w2 - lit(1e-8);
            let w2s = select(big, w2, lit(1e-8));
            let w = w2s.sqrt();
            let (phi, pa, pb) = phi_expr(w);
            let hphi = phi * lit(0.5);
            let ha = pa / 2.0;
            let sc = select(big, hphi.sin() / w, lit(ha) - lit(ha * pb + ha.powi(3) / 6.0) * w2);
            hphi.cos() * a[4] + sc * a[0]
        },
    );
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
    spinor: usize,
    consts: &mut Vec<(TensorId, Vec<f64>)>,
    frames_out: &mut Option<TensorId>,
    gate_out: &mut Option<TensorId>,
) -> (TensorId, Vec<TensorId>) {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    let (b, t, d) = (s[0], s[1], s[2]);
    let (f, n) = (fibers, d / fibers);
    let half = d / 2;
    assert!(
        d == f * n && n % 2 == 0,
        "d_model = fibers · even fiber_dim"
    );
    let cdim = if spinor > 0 { f * spinor } else { d };
    if spinor > 0 {
        assert_eq!(n, spinor_dim(spinor), "fiber_dim = spinor dim");
    }

    let conn_u = g.input(&[cdim, d]);
    let conn_v = g.input(&[cdim, d]);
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
    let eye_n = eye(g, n);
    let frames = if spinor > 0 {
        let u = g.reshape(u, &[b, t, f, spinor]).unwrap();
        let v = g.reshape(v, &[b, t, f, spinor]).unwrap();
        let gam = g.input(&[spinor, spinor, n, n]);
        consts.push((gam, spinor_bivectors(spinor)));
        frames_of_spinor(g, u, v, gam)
    } else {
        let u = g.reshape(u, &p4).unwrap();
        let v = g.reshape(v, &p4).unwrap();
        let gate = match *gate_out {
            Some(gate) => gate,
            None if snap_angle() > 0 || snap_plane() == "dn" => {
                let gate = g.input(&[1]);
                consts.push((gate, vec![1.0]));
                *gate_out = Some(gate);
                gate
            }
            None => eye_n,
        };
        frames_of(g, u, v, gate)
    };
    if frames_out.is_none() {
        *frames_out = Some(frames);
    }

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

    // GRP_NOATT=1: every position attends to itself only (μ̄_i = ψ̄_i + anchor), so the state
    // depends on the past through the frame alone
    let mask = if std::env::var("GRP_NOATT").is_ok_and(|v| v == "1") {
        let (r, c) = (g.iota(&[t, t], 0), g.iota(&[t, t], 1));
        g.map(&[r, c], |v| {
            let d = v[0] - v[1];
            select(lit(0.5) - d * d, ExprId::ZERO, lit(-1e9))
        })
        .unwrap()
    } else {
        causal(g, t)
    };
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
        let masked = ein(
            g,
            &sp,
            &[],
            &[
                (dot, id4),
                (beta, &[D(1)]),
                (sal, &[D(0), D(3), D(1)]),
                (mask, &[D(2), D(3)]),
            ],
            |a| a[0] * a[1] + a[2] + a[3],
        );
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
        let rotated = givens(g, mixed, &[(gate, id3)], |a| {
            let th = a[0].tanh();
            (th.cos(), th.sin())
        });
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
        let frames = frames_of(g, u, vv, u);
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
        classes,
        quad_head,
    } = *dims;
    let mut g = TensorGraph::new();
    let tokens = g.input(&[b, t]);
    let targets = g.input(&[b, t]);
    let mask = g.input(&[b, t]);
    let mut frames_out = None;
    let mut gate_out = None;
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
                    let (pos, i) = (j / half, (j % half) % (half / heads));
                    f(pos as f64 / ROPE_BASE.powf(2.0 * i as f64 / (d / heads) as f64))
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
                spinor,
                ..
            } => spin_block(
                &mut g, h, fibers, passes, reflections, ns_steps, pass_count, qk, spinor, &mut consts,
                &mut frames_out,
                &mut gate_out,
            ),
            Arch::Rope => rope_block(&mut g, h, tables, None, heads),
            Arch::Frame { fibers, anchor, .. } => rope_block(&mut g, h, tables, Some((fibers, anchor)), heads),
        };
        params.extend(w);
        h = out;
        boundaries.push(h);
    }
    let vocab = classes;
    let w_head = g.input(&[vocab, if quad_head { d * d } else { d }]);
    let b_head = g.input(&[vocab]);
    params.extend([w_head, b_head]);
    let logits = if quad_head {
        let w3 = g.reshape(w_head, &[vocab, d, d]).unwrap();
        let hw = ein(
            &mut g,
            &[b, t, vocab, d],
            &[d],
            &[(h, &[D(0), D(1), D(4)]), (w3, &[D(2), D(3), D(4)])],
            |a| a[0] * a[1],
        );
        ein(
            &mut g,
            &[b, t, vocab],
            &[d],
            &[(h, &[D(0), D(1), D(3)]), (hw, &[D(0), D(1), D(2), D(3)])],
            |a| a[0] * a[1],
        )
    } else {
        linear_nt(&mut g, h, w_head)
    };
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
        &[(nll, &[D(1), D(2)]), (mask, &[D(1), D(2)])],
        |a| a[0] * a[1],
    );
    // GRP_REL=λ: rows k and k + b/2 hold two words with the same label; penalise the squared
    // difference of their frames at the query position (the mask picks it)
    let rel: f64 = std::env::var("GRP_REL").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0);
    let mut rel_w = None;
    let loss = match frames_out {
        Some(fr) if rel > 0.0 && b % 2 == 0 => {
            let s: Vec<usize> = g.shape(fr).iter().map(|d| d.n()).collect();
            let (f, n) = (s[2], s[3]);
            let at = ein(
                &mut g,
                &[b, f, n, n],
                &[t],
                &[(fr, &[D(0), D(4), D(1), D(2), D(3)]), (mask, &[D(0), D(4)])],
                |a| a[0] * a[1],
            );
            let at = g.reshape(at, &[2, b / 2, f * n, n]).unwrap();
            let per = ein(
                &mut g,
                &[b / 2, f * n],
                &[n],
                &[(at, &[C(0), D(0), D(1), D(2)]), (at, &[C(1), D(0), D(1), D(2)])],
                |a| (a[0] - a[1]) * (a[0] - a[1]),
            );
            let pen = ein(&mut g, &[1], &[b / 2, f * n], &[(per, &[D(1), D(2)])], |a| a[0]);
            let w = g.input(&[1]);
            consts.push((w, vec![rel]));
            rel_w = Some(w);
            ein(&mut g, &[1], &[], &[(loss, &[D(0)]), (pen, &[D(0)]), (w, &[C(0)])], |a| a[0] + a[2] * a[1])
        }
        _ => loss,
    };
    LmGraph {
        graph: g,
        tokens,
        targets,
        mask,
        frames: frames_out,
        gate: gate_out,
        rel_w,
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
