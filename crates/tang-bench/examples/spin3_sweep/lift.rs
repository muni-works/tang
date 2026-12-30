//! The run axis: `R` independent copies of a tensor graph as one graph.
//!
//! [`lift_runs`] rebuilds a graph with a leading dim of size `R` on every
//! node that depends on a per-run input. A node that reads only shared
//! inputs (position tables, masks, iotas) is copied unchanged and read by
//! every run. Run `r` of the result computes exactly what the source graph
//! computes from run `r`'s inputs: every lifted comp reads its lifted args
//! at its own run coordinate and nothing reduces over the run dim, so runs
//! cannot exchange values (a NaN in one stays in that one).
//!
//! It works on any graph made of inputs, iotas, reshapes, comprehensions
//! and monoid / real affine scans, which covers forward, `backward` and the
//! optimizer step of the models here: lift the finished training graph and
//! the weights, moments, data and `hyper` (learning rate) are all per run.
use tang_compile::tensor::{Arg, Dim, Op, ScanKind, Semiring, TensorGraph, TensorId};

pub struct Lifted {
    pub g: TensorGraph,
    /// source node index → node of the lifted graph
    map: Vec<TensorId>,
    /// source node index → carries the run dim
    per_run: Vec<bool>,
}

impl Lifted {
    /// The lifted graph's node for source node `t`.
    pub fn at(&self, t: TensorId) -> TensorId {
        self.map[t.index()]
    }

    /// Whether `t` got the run dim (`[R, …]`) or stayed shared.
    pub fn per_run(&self, t: TensorId) -> bool {
        self.per_run[t.index()]
    }
}

/// `g` with a leading run dim of size `runs` on everything that depends on
/// an input not listed in `shared`. Graph input indices are unchanged.
pub fn lift_runs(g: &TensorGraph, runs: usize, shared: &[TensorId]) -> Lifted {
    let mut out = TensorGraph::new();
    let mut map: Vec<TensorId> = Vec::with_capacity(g.nodes().len());
    let mut per: Vec<bool> = Vec::with_capacity(g.nodes().len());
    let with_run = |shape: &[Dim]| -> Vec<Dim> {
        std::iter::once(Dim::Fixed(runs)).chain(shape.iter().copied()).collect()
    };
    for (i, node) in g.nodes().iter().enumerate() {
        assert!(node.segment.is_none(), "lift_runs: segmented reductions are not handled");
        let (id, lifted) = match &node.op {
            Op::Input(_) => {
                let l = !shared.iter().any(|s| s.index() == i);
                let id = if l { out.input(&with_run(&node.shape)) } else { out.input(&node.shape) };
                (id, l)
            }
            Op::Iota(dim) => (out.iota(&node.shape, *dim), false),
            Op::Reshape(src) => {
                let l = per[src.index()];
                let shape = if l { with_run(&node.shape) } else { node.shape.clone() };
                (out.reshape(map[src.index()], &shape).unwrap(), l)
            }
            Op::Comp(c) => {
                let l = c.args.iter().any(|a| per[a.src.index()]);
                let rank = c.out.len() - c.tuple + c.red.len();
                let args: Vec<Arg> = c
                    .args
                    .iter()
                    .map(|a| {
                        let mut view = a.view.clone();
                        if l {
                            // the run coordinate is iteration coordinate 0
                            for f in &mut view.forms {
                                f.coefs.insert(0, 0);
                            }
                            if per[a.src.index()] {
                                let mut run = tang_compile::tensor::Form::zero(rank + 1);
                                run.coefs[0] = 1;
                                view.forms.insert(0, run);
                                if let Some(ga) = &mut view.gather {
                                    ga.coefs.insert(0, 0);
                                }
                            }
                        }
                        Arg { src: map[a.src.index()], view }
                    })
                    .collect();
                let shape = if l { with_run(&c.out) } else { c.out.clone() };
                let body = |v: &[tang_expr::ExprId]| c.body.eval_many(&c.body_outs, v);
                let id = match c.tuple {
                    0 => out.comp(&shape, &c.red, args, c.monoid.clone(), body),
                    1 => out.comp_tuple(&shape, &c.red, args, c.monoid.clone(), body),
                    t => panic!("lift_runs: {t} tuple dims"),
                }
                .unwrap_or_else(|e| panic!("lift_runs: node {i}: {e}"));
                (id, l)
            }
            Op::Scan(sc) => {
                let l = sc.inputs.iter().any(|t| per[t.index()]);
                // every input of a lifted scan must carry the run dim
                let ins: Vec<TensorId> = sc
                    .inputs
                    .iter()
                    .map(|t| {
                        let m = map[t.index()];
                        if l && !per[t.index()] {
                            let s = with_run(g.shape(*t));
                            let one: Vec<Dim> =
                                std::iter::once(Dim::Fixed(1)).chain(g.shape(*t).iter().copied()).collect();
                            let r = out.reshape(m, &one).unwrap();
                            out.broadcast(r, &s).unwrap()
                        } else {
                            m
                        }
                    })
                    .collect();
                let dim = sc.dim + l as usize;
                let id = match &sc.kind {
                    ScanKind::Monoid(m) => out.scan(&ins, dim, m.clone(), sc.exclusive, sc.reverse),
                    ScanKind::Affine { form: None, ring, bands: None } => match ring {
                        Semiring::Real => out.linear_scan(ins[0], ins[1], dim, sc.exclusive, sc.reverse),
                        _ => out.semiring_scan(ins[0], ins[1], dim, sc.exclusive, sc.reverse, *ring),
                    },
                    _ => panic!("lift_runs: node {i}: this scan kind is not handled"),
                }
                .unwrap_or_else(|e| panic!("lift_runs: node {i}: {e}"));
                (id, l)
            }
            Op::Operator(_) => panic!("lift_runs: node {i}: operator nodes are not handled"),
        };
        let id = if node.detach {
            // `detach` is an identity map with the mark on it: rebuild it that way
            let src = match &node.op {
                Op::Comp(c) => map[c.args[0].src.index()],
                _ => panic!("lift_runs: detach on a non-comp"),
            };
            out.detach(src).unwrap()
        } else {
            id
        };
        if node.sorted {
            out.set_sorted(id, true);
        }
        map.push(id);
        per.push(lifted);
    }
    Lifted { g: out, map, per_run: per }
}

/// Run `r`'s slice of a lifted tensor read back whole.
pub fn run_slice(all: &[f32], runs: usize, r: usize) -> &[f32] {
    let n = all.len() / runs;
    &all[r * n..(r + 1) * n]
}
