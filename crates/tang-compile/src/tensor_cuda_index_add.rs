//! The index-add rule: a sum gated by an index equality,
//! `out[…, v, …] = Σ_r [v = K(r, …)] · X(r, …)`, lowers to a zero fill and
//! one kernel over every point but `v` that adds `X` at `v = round(K)` with
//! `atomicAdd`. That is the shape of every embedding / gather backward:
//! tang's own (`backward` of a gathered read: a gate of two selects) and a
//! one-hot contraction (`[(v − tok)² < ½] · ∂h`). The dense form does
//! `|v|` times the work and runs on scalar kernels (1.3 s for a 32000-row
//! table at 2048 tokens); the add does one read and one atomic per term.
//!
//! Recognized: a materialized `Sum` comp of width 1 whose body is `gate ·
//! X` (either order), the gate `select(h − D², 1, 0)` with `0 < h ≤ ¼` or
//! `select(D, 0, select(−D, 0, 1))`, `D` linear in the reads with
//! coefficient ±1 on one var `p` that is an iota of the out coord `v`, and
//! nothing else in `D` or `X` depending on `v`. Every read is a buffer (or
//! an iota) in f32. Not taken when the index is a constant and `v` is short
//! (the backward of a fixed pick along a small dim): the dense sum is faster.
use std::collections::HashMap;
use std::fmt::Write;

use super::super::tile::emit_scalar;
use super::super::wgsl::WgslProgram;
use super::super::{fixed, Format, Monoid, MonoidKind, Op, TensorGraph, TensorId};
use super::float_literals;
use tang_expr::{ExprGraph, ExprId, Node};

/// `Σ coef·var + konst` of an expression built from vars, literals, `+`,
/// negation and products with literals.
#[derive(Clone, Debug, Default, PartialEq)]
struct Linear {
    vars: HashMap<u16, f64>,
    konst: f64,
}

impl Linear {
    fn add(mut self, o: &Linear, k: f64) -> Linear {
        for (v, c) in &o.vars {
            *self.vars.entry(*v).or_default() += k * c;
        }
        self.vars.retain(|_, c| *c != 0.0);
        self.konst += k * o.konst;
        self
    }
}

fn linear(g: &ExprGraph, e: ExprId) -> Option<Linear> {
    let nodes = g.nodes_slice();
    match nodes[e.index() as usize] {
        Node::Lit(b) => Some(Linear {
            vars: HashMap::new(),
            konst: f64::from_bits(b),
        }),
        Node::Var(v) => Some(Linear {
            vars: HashMap::from([(v, 1.0)]),
            konst: 0.0,
        }),
        Node::Add(a, b) => Some(linear(g, a)?.add(&linear(g, b)?, 1.0)),
        Node::Neg(a) => Some(Linear::default().add(&linear(g, a)?, -1.0)),
        Node::Mul(a, b) => {
            let (la, lb) = (linear(g, a)?, linear(g, b)?);
            if la.vars.is_empty() {
                Some(Linear::default().add(&lb, la.konst))
            } else if lb.vars.is_empty() {
                Some(Linear::default().add(&la, lb.konst))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn lit_of(g: &ExprGraph, e: ExprId) -> Option<f64> {
    match g.nodes_slice()[e.index() as usize] {
        Node::Lit(b) => Some(f64::from_bits(b)),
        _ => None,
    }
}

/// How the recognized equality gate accepts a candidate index difference `D`.
#[derive(Clone, Copy, Debug, PartialEq)]
enum GateKind {
    /// `select(D, 0, select(-D, 0, 1))`: matches iff `D == 0` exactly.
    Exact,
    /// `select(h - D^2, 1, 0)` with `0 < h <= 0.25`: matches iff `D^2 < h`.
    SqLt(f64),
}

/// `Some((D, kind))` when `e` is 1 where `D` satisfies `kind`, else 0.
fn eq_gate(g: &ExprGraph, e: ExprId) -> Option<(Linear, GateKind)> {
    let nodes = g.nodes_slice();
    let Node::Select(c, a, b) = nodes[e.index() as usize] else {
        return None;
    };
    // select(h − D², 1, 0)
    if lit_of(g, a) == Some(1.0) && lit_of(g, b) == Some(0.0) {
        let (h, sq) = match nodes[c.index() as usize] {
            Node::Add(x, y) => match (lit_of(g, x), lit_of(g, y)) {
                (Some(h), None) => (h, y),
                (None, Some(h)) => (h, x),
                _ => return None,
            },
            _ => return None,
        };
        if !(h > 0.0 && h <= 0.25) {
            return None;
        }
        let Node::Neg(m) = nodes[sq.index() as usize] else {
            return None;
        };
        let Node::Mul(p, q) = nodes[m.index() as usize] else {
            return None;
        };
        let (lp, lq) = (linear(g, p)?, linear(g, q)?);
        return (lp == lq).then_some((lp, GateKind::SqLt(h)));
    }
    // select(D, 0, select(D', 0, 1)) with D' = −D
    if lit_of(g, a) == Some(0.0) {
        let Node::Select(c2, a2, b2) = nodes[b.index() as usize] else {
            return None;
        };
        if lit_of(g, a2) != Some(0.0) || lit_of(g, b2) != Some(1.0) {
            return None;
        }
        let (d1, d2) = (linear(g, c)?, linear(g, c2)?);
        let sum = d1.clone().add(&d2, 1.0);
        return (sum.vars.is_empty() && sum.konst == 0.0).then_some((d1, GateKind::Exact));
    }
    None
}

pub(crate) struct IndexAdd {
    root: usize,
    /// the gated out coord and its extent
    v: usize,
    n_v: usize,
    /// `K = Σ coef·var + konst`: the index
    key: Linear,
    /// exact equality vs `D^2 < h` tolerance
    gate: GateKind,
    /// the gated value
    val: ExprId,
}

impl TensorGraph {
    /// `Some(d)` when `t` holds its own coord `d`: an iota, or a reshape of
    /// one that keeps the iota's dim whole (the same extent after the same
    /// number of elements before it), as flattening `[b, t]` beside it does.
    fn iota_dim(&self, t: TensorId) -> Option<usize> {
        match self.nodes[t.n()].op {
            Op::Iota(d) => Some(d),
            Op::Reshape(src) => {
                let d = self.iota_dim(src)?;
                let dims = |x: TensorId| -> Vec<usize> { self.shape(x).iter().map(|k| k.n()).collect() };
                let (from, to) = (dims(src), dims(t));
                let before: usize = from[..d].iter().product();
                (0..to.len()).find(|&k| to[k] == from[d] && to[..k].iter().product::<usize>() == before)
            }
            _ => None,
        }
    }

    pub(crate) fn index_add_plan(&self, root: usize, reads: &[TensorId]) -> Option<IndexAdd> {
        if self.nodes[root].inline || self.nodes[root].precision.storage != Format::F32 {
            return None;
        }
        let c = self.comp_at(root)?;
        if c.monoid.as_ref().map(Monoid::kind) != Some(MonoidKind::Sum)
            || c.red.is_empty()
            || c.tuple != 0
            || c.body_outs.len() != 1
        {
            return None;
        }
        let g = &c.body;
        let Node::Mul(x, y) = g.nodes_slice()[c.body_outs[0].index() as usize] else {
            return None;
        };
        let (d, gate, val) = match (eq_gate(g, x), eq_gate(g, y)) {
            (Some((d, gate)), _) => (d, gate, y),
            (None, Some((d, gate))) => (d, gate, x),
            _ => return None,
        };
        let pts = fixed(c.points());
        let n_pts = pts.len();
        let rank = c.rank();
        // every var D or X reads: a buffer in f32 or an iota, plain view
        let mut used: Vec<u16> = d.vars.keys().copied().collect();
        used.extend(super::super::vars_reachable(g, val));
        let storage = |t: TensorId| self.storage(t);
        for &u in &used {
            let a = &c.args[u as usize];
            if a.view.gather.is_some() || a.view.guard {
                return None;
            }
            match self.iota_dim(a.src) {
                Some(_) => {}
                None => {
                    let s = storage(a.src);
                    if !reads.contains(&s) || self.nodes[s.n()].precision.storage != Format::F32 {
                        return None;
                    }
                }
            }
        }
        // coord v reached by a var `v`: how each var depends on the out coords
        let deps = |u: u16| -> Vec<i64> {
            let a = &c.args[u as usize];
            match self.iota_dim(a.src) {
                Some(dd) => a.view.forms[dd].coefs.clone(),
                None => self.flat_addr(a, rank).coefs,
            }
        };
        for (&p, &cp) in &d.vars {
            if cp.abs() != 1.0 {
                continue;
            }
            let a = &c.args[p as usize];
            let Some(dd) = self.iota_dim(a.src) else {
                continue;
            };
            let f = &a.view.forms[dd];
            let Some(v) = (0..n_pts).find(|&k| f.coefs[k] == 1) else {
                continue;
            };
            if f.offset != 0 || f.coefs.iter().enumerate().any(|(k, &x)| k != v && x != 0) {
                continue;
            }
            // nothing else depends on v
            let others = used.iter().filter(|&&u| u != p);
            if others.clone().any(|&u| deps(u)[v] != 0) {
                continue;
            }
            if super::super::vars_reachable(g, val).contains(&p) {
                continue;
            }
            // D = cp·v + rest = 0  ⇔  v = −rest / cp
            let mut rest = d.clone();
            rest.vars.remove(&p);
            let key = Linear::default().add(&rest, -1.0 / cp);
            // a constant index: every term of a reduced group lands on the
            // same address, so the atomics serialize (9.7 ms for 2M terms
            // into 256 slots on a 3090, against 0.3 ms for the staged sum).
            // The dense form costs |v| times the work; cheap for a short v.
            if key.vars.is_empty() && pts[v] <= 16 {
                return None;
            }
            return Some(IndexAdd {
                root,
                v,
                n_v: pts[v],
                key,
                gate,
                val,
            });
        }
        None
    }

    /// The add kernel: one thread per point of the comp's space without `v`.
    fn cuda_index_add_kernel(&self, p: &IndexAdd, reads: &[TensorId]) -> String {
        let c = self.comp_at(p.root).unwrap();
        let pts = fixed(c.points());
        let space: Vec<usize> = pts.iter().copied().chain(fixed(&c.red)).collect();
        let rank = space.len();
        let threads: usize = space.iter().enumerate().filter(|&(k, _)| k != p.v).map(|(_, &n)| n).product();
        let mut s = String::new();
        writeln!(s, "// Auto-generated by tang-compile: index add (gated sum as atomics)").unwrap();
        writeln!(s, "#define TANG_THREADS 256").unwrap();
        writeln!(s, "#define select(f, t, c) ((c) ? (t) : (f))").unwrap();
        let params: Vec<String> = (0..reads.len()).map(|i| format!("const float* __restrict__ b{i}")).collect();
        writeln!(
            s,
            "extern \"C\" __global__ void __launch_bounds__(256) main0({}{}float* __restrict__ out, unsigned count) {{",
            params.join(", "),
            if params.is_empty() { "" } else { ", " }
        )
        .unwrap();
        writeln!(s, "    unsigned long long i = (unsigned long long)blockIdx.x * 256ull + threadIdx.x;").unwrap();
        writeln!(s, "    if (i >= {threads}ull) return;").unwrap();
        writeln!(s, "    (void)count;").unwrap();
        // coords, the last fastest, v fixed at 0
        for k in (0..rank).rev() {
            if k == p.v {
                writeln!(s, "    const int e{k} = 0;").unwrap();
                continue;
            }
            writeln!(s, "    const int e{k} = (int)(i % {}ull); i /= {}ull;", space[k], space[k]).unwrap();
        }
        let coord = |coefs: &[i64], offset: i64| -> String {
            let mut t = format!("{offset}");
            for (k, &x) in coefs.iter().enumerate() {
                if x != 0 {
                    t = format!("{t} + {x} * e{k}");
                }
            }
            t
        };
        let var = |u: u16| -> String {
            let a = &c.args[u as usize];
            match self.iota_dim(a.src) {
                Some(dd) => {
                    let f = &a.view.forms[dd];
                    format!("(float)({})", coord(&f.coefs, f.offset))
                }
                None => {
                    let addr = self.flat_addr(a, rank);
                    let j = reads.iter().position(|&t| t == self.storage(a.src)).unwrap();
                    format!("b{j}[(long long)({})]", coord(&addr.coefs, addr.offset))
                }
            }
        };
        // the index
        let mut key = format!("{:?}", p.key.konst);
        let mut ks: Vec<(&u16, &f64)> = p.key.vars.iter().collect();
        ks.sort_by_key(|x| *x.0);
        for (u, k) in ks {
            key = format!("{key} + {k:?} * {}", var(*u));
        }
        writeln!(s, "    const float kf = {};", float_literals(&key)).unwrap();
        // Guard range and NaN/Inf BEFORE converting to integer (casting
        // NaN/Inf or out-of-range float to long long is C++ UB).
        match p.gate {
            GateKind::Exact => {
                writeln!(
                    s,
                    "    if (!(kf >= 0.0f && kf < (float){}ull)) return;",
                    p.n_v
                )
                .unwrap();
                writeln!(s, "    const long long kv = (long long)rintf(kf);").unwrap();
                writeln!(
                    s,
                    "    if (kv < 0 || kv >= {}ll || kf != (float)kv) return;",
                    p.n_v
                )
                .unwrap();
            }
            GateKind::SqLt(h) => {
                writeln!(
                    s,
                    "    if (!(kf > -0.5f && kf < (float){}ull - 0.5f)) return;",
                    p.n_v
                )
                .unwrap();
                writeln!(s, "    const long long kv = (long long)rintf(kf);").unwrap();
                writeln!(s, "    const float kd = (float)kv - kf;").unwrap();
                writeln!(
                    s,
                    "    if (kv < 0 || kv >= {}ll || !({} - kd * kd > 0.0f)) return;",
                    p.n_v,
                    float_literals(&format!("{h:?}"))
                )
                .unwrap();
            }
        }
        let mut body = String::new();
        let outs = emit_scalar(&mut body, &c.body, &[p.val], "x_", &|u| var(u));
        for line in body.lines() {
            writeln!(s, "    {}", float_literals(&line.replacen("let ", "const float ", 1))).unwrap();
        }
        // the out address with v = kv
        let mut stride = 1i64;
        let mut addr = String::from("0");
        for k in (0..pts.len()).rev() {
            let e = if k == p.v { "kv".to_string() } else { format!("e{k}") };
            addr = format!("{addr} + {stride}ll * {e}");
            stride *= pts[k] as i64;
        }
        writeln!(s, "    atomicAdd(out + ({addr}), {});", outs[0]).unwrap();
        writeln!(s, "}}").unwrap();
        s
    }

    /// Replace every recognized gated sum's kernel in `program` by a zero
    /// fill and the add kernel (`TANG_NO_INDEX_ADD=1`: leave them).
    pub(crate) fn index_add_patch(&self, program: &mut WgslProgram) {
        if std::env::var("TANG_NO_INDEX_ADD").ok().as_deref() == Some("1") {
            return;
        }
        let mut k = 0;
        while k < program.kernels.len() {
            let root = program.kernels[k].node.index();
            let reads = program.kernels[k].reads.clone();
            let plan = program.kernels[k].writes.is_empty().then(|| self.index_add_plan(root, &reads)).flatten();
            let Some(plan) = plan else {
                k += 1;
                continue;
            };
            let c = self.comp_at(root).unwrap();
            let points: usize = fixed(c.points()).iter().product();
            let space: usize = fixed(c.points()).iter().chain(fixed(&c.red).iter()).product();
            let threads = space / plan.n_v;
            let mut zk = program.kernels[k].clone();
            zk.source = format!(
                "// Auto-generated by tang-compile: zero fill (index add accumulator)\n#define TANG_THREADS 256\nextern \"C\" __global__ void __launch_bounds__(256) main0(float* __restrict__ out, unsigned count) {{\n    unsigned long long i = (unsigned long long)blockIdx.x * 256ull + threadIdx.x;\n    if (i < {points}ull) out[i] = 0.0f;\n    (void)count;\n}}\n"
            );
            zk.reads.clear();
            zk.workgroup_size = 256;
            zk.count = (points.div_ceil(256) * 256) as u32;
            let ak = &mut program.kernels[k];
            ak.source = self.cuda_index_add_kernel(&plan, &reads);
            // the accumulator is read-modify-written: bound as `out` (read-write) already
            ak.workgroup_size = 256;
            ak.count = (threads.div_ceil(256) * 256) as u32;
            program.kernels.insert(k, zk);
            k += 2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gates_are_recognized() {
        let mut g = ExprGraph::new();
        let (a, b) = (g.var(0), g.var(1));
        let nb = g.neg(b);
        let d = g.add(a, nb);
        let sq = g.mul(d, d);
        let nsq = g.neg(sq);
        let h = g.lit(0.25);
        let c = g.add(h, nsq);
        let (one, zero) = (g.lit(1.0), g.lit(0.0));
        let gate = g.select(c, one, zero);
        let (got, kind) = eq_gate(&g, gate).unwrap();
        assert_eq!(got.vars, HashMap::from([(0, 1.0), (1, -1.0)]));
        assert_eq!(kind, GateKind::SqLt(0.25));
        // the two-select form
        let na = g.neg(a);
        let d2 = g.add(b, na);
        let inner = g.select(d2, zero, one);
        let gate2 = g.select(d, zero, inner);
        assert_eq!(eq_gate(&g, gate2).unwrap().1, GateKind::Exact);
        // a one-sided select is not an equality
        let gate3 = g.select(d, zero, one);
        assert!(eq_gate(&g, gate3).is_none());
    }
}
