//! The graph pieces of the spin model that its training graph (`tang-bench`'s
//! `spin4_v2` example) and its step graph ([`crate::step`]) are both built
//! from: the `ein` comprehension, the fiber and frame helpers, the weights a
//! block variant adds, and the pass pipeline the programs are compiled with.
use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, Op, TensorGraph, TensorId, View};
use tang_expr::ExprId;

/// `SpinBlock::dt`.
pub const DT: f64 = 0.35;
/// `SpinBlock::transport_cap`.
pub const CAP: f64 = 4.0;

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

/// Graph input index of `t`.
pub fn input_index(g: &TensorGraph, t: TensorId) -> usize {
    match g.nodes()[t.index()].op {
        Op::Input(k) => k,
        _ => panic!("not an input"),
    }
}

/// One source coordinate of an [`ein`] arg.
#[derive(Clone, Copy)]
pub enum Ix {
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

/// One [`ein`] arg: `src` read at `ix` in a space of `rank` coordinates.
pub fn arg(src: TensorId, rank: usize, ix: &[Ix]) -> Arg {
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
pub fn ein(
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

pub fn lit(x: f64) -> ExprId {
    ExprId::from_f64(x)
}

pub fn select(cond: ExprId, a: ExprId, b: ExprId) -> ExprId {
    <ExprId as Scalar>::select(cond, a, b)
}

/// `[n, n]` identity.
pub fn eye(g: &mut TensorGraph, n: usize) -> TensorId {
    let r = g.iota(&[n, n], 0);
    let c = g.iota(&[n, n], 1);
    g.map(&[r, c], |v| {
        let d = v[0] - v[1];
        select(lit(0.5) - d * d, ExprId::ONE, ExprId::ZERO)
    })
    .unwrap()
}

/// `x · wᵀ` over the last dim: `x [b, t, in]`, `w [out, in]`.
pub fn linear_nt(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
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

pub fn add_bias(g: &mut TensorGraph, x: TensorId, b: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x).iter().map(|d| d.n()).collect();
    ein(g, &s, &[], &[(x, &[D(0), D(1), D(2)]), (b, &[D(2)])], |v| {
        v[0] + v[1]
    })
}

/// Rotate the pairs of `x4 [b, t, p, 2]` by the angle whose cosine and
/// sine `cs(v)` computes from the args after the two reads of `x4`:
/// `(x₀, x₁) → (c·x₀ − s·x₁, s·x₀ + c·x₁)`.
pub fn givens(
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
pub fn causal(g: &mut TensorGraph, t: usize) -> TensorId {
    causal_mask_graph(g, t, t)
}

/// `x4 [b, t, f, n]` with every fiber scaled to unit length
/// (`SpinBlock::normalize_fibers`).
pub fn normalize_fibers(g: &mut TensorGraph, x4: TensorId) -> TensorId {
    let s: Vec<usize> = g.shape(x4).iter().map(|d| d.n()).collect();
    let id4: &[Ix] = &[D(0), D(1), D(2), D(3)];
    let sq = ein(g, &s[..3], &s[3..], &[(x4, id4)], |v| v[0] * v[0]);
    ein(g, &s, &[], &[(x4, id4), (sq, &[D(0), D(1), D(2)])], |v| {
        v[0] / (v[1] + lit(1e-12)).sqrt()
    })
}

/// `(s1, s2)` of `plane_rotor_coeffs` at `ds = 1`: the rotor is
/// `I − s1·B + s2·B²`, turning by `cap·atan(ω/cap)`.
pub fn rotor_coefs(uu: ExprId, vv: ExprId, uv: ExprId) -> (ExprId, ExprId) {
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
pub fn frames_of(g: &mut TensorGraph, u: TensorId, v: TensorId, low: bool) -> TensorId {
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

/// `rms(x)·w` over the last dim (`tang_train::RMSNorm`, eps `1e-6`).
pub fn rmsnorm(g: &mut TensorGraph, x: TensorId, w: TensorId) -> TensorId {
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

/// `[q_len, kv_len]` additive causal mask from coordinates: query `i`
/// (at position `kv_len - q_len + i`) sees keys `j` up to that position.
pub fn causal_mask_graph(g: &mut TensorGraph, q_len: usize, kv_len: usize) -> TensorId {
    let i = g.iota(&[q_len, kv_len], 0);
    let j = g.iota(&[q_len, kv_len], 1);
    let start = (kv_len - q_len) as f64;
    g.map(&[i, j], |v| {
        let above = v[1] - v[0] - ExprId::from_f64(start); // > 0 when j > start + i
        tang_expr::with_graph(|eg| {
            let neg = eg.lit(-1e30);
            eg.select(above, neg, ExprId::ZERO)
        })
    })
    .unwrap()
}

/// The pass pipeline of the model programs, keeping `barriers`
/// materialized: the passes never splice
/// an output, so the barriers are passed as extra outputs and dropped
/// from the returned list.
///
/// Why: across blocks the residual stream is a chain of maps
/// (`h₁ = h₀ + attn₀ + ffn₀`, …) each read point-for-point, which
/// `substitute_maps` happily splices, so every reader of `h_N` recomputes
/// `x + Σ` over all earlier blocks: O(N) buffer reads per kernel, O(N²)
/// overall, and more storage bindings than wgpu allows (16) from N = 2.
/// Materializing each block's output bounds the chain to one block.
pub fn compile_with_barriers(
    g: &TensorGraph,
    outputs: &[TensorId],
    barriers: &[TensorId],
) -> (TensorGraph, Vec<TensorId>) {
    let all: Vec<TensorId> = outputs.iter().chain(barriers).copied().collect();
    let (g, outs) = g.stabilize_softmax(&all);
    let (g, outs) = g.substitute_maps(&outs);
    let (g, outs) = g.eliminate_common(&outs);
    let (g, outs) = g.merge_siblings(&outs);
    let (g, outs) = g.relayout(&outs);
    let (g, outs) = g.merge_reduce_dims(&outs);
    let (g, outs) = g.split_reduce_dims(&outs);
    // the split-K rule, opt-in (`TANG_SPLIT_K=1`): no gain measured at 125M,
    // the weight gradients already run as mma tiles
    let (mut g, mut outs) = if std::env::var("TANG_SPLIT_K").ok().as_deref() != Some("1") {
        (g, outs)
    } else {
        let min = std::env::var("TANG_SPLIT_MIN").ok().and_then(|v| v.parse().ok()).unwrap_or(1024);
        g.split_long_sums(&outs, min)
    };
    g.schedule_auto(&outs);
    outs.truncate(outputs.len());
    (g, outs)
}
