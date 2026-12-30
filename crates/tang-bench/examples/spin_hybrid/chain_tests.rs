//! Reductions of the `substitute_maps` reshape-chain panic, on the public
//! API (`spin_hybrid chaintest`). The same graphs are unit tests in
//! `tang-compile/src/tensor.rs`.
use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang::Scalar;
use tang_expr::ExprId;

fn ramp(n: usize, scale: f64, off: f64) -> Vec<f64> {
    (0..n)
        .map(|i| ((i * 7919) % 97) as f64 * scale + off)
        .collect()
}

fn pick(rank: usize, dims: &[usize]) -> View {
    View {
        forms: dims.iter().map(|&d| Form::unit(rank, d)).collect(),
        guard: false,
        gather: None,
    }
}

/// `(graph, output, input values, expected output, comps after fusing)`.
type Case = (TensorGraph, TensorId, Vec<f64>, Vec<f64>, usize);

/// `y[i, j] = Σ_{k, l} r2[i, j, k, l]·r2[i, j, l, k]`, `r2` an affine
/// reshape of an affine reshape of the map `m = x + 1`.
fn affine_chain() -> Case {
    let mut g = TensorGraph::new();
    let x = g.input(&[2, 3, 1, 4]);
    let m = g.map(&[x], |v| v[0] + ExprId::from_f64(1.0)).unwrap();
    let r1 = g.reshape(m, &[2, 3, 4]).unwrap();
    let r2 = g.reshape(r1, &[2, 3, 2, 2]).unwrap();
    let args = vec![
        Arg { src: r2, view: pick(4, &[0, 1, 2, 3]) },
        Arg { src: r2, view: pick(4, &[0, 1, 3, 2]) },
    ];
    let y = g
        .comp(&[2, 3], &[2, 2], args, Some(Monoid::sum()), |v| vec![v[0] * v[1]])
        .unwrap();
    let xv = ramp(24, 0.25, -3.0);
    let want = (0..6)
        .map(|p| {
            let a = |c: usize| xv[4 * p + c] + 1.0;
            (0..2)
                .flat_map(|k| (0..2).map(move |l| (k, l)))
                .map(|(k, l)| a(2 * k + l) * a(2 * l + k))
                .sum()
        })
        .collect();
    (g, y, xv, want, 1)
}

/// `y[p] = Σ_c r2[p, c]`, `r2` a non-affine reshape (`[2, 3] → [6]`) of an
/// affine reshape of the map: the map must stay materialized.
fn split_over_affine() -> Case {
    let mut g = TensorGraph::new();
    let x = g.input(&[2, 3, 1, 4]);
    let m = g.map(&[x], |v| v[0] + ExprId::from_f64(1.0)).unwrap();
    let r1 = g.reshape(m, &[2, 3, 4]).unwrap();
    let r2 = g.reshape(r1, &[6, 4]).unwrap();
    let args = vec![Arg { src: r2, view: pick(2, &[0, 1]) }];
    let y = g
        .comp(&[6], &[4], args, Some(Monoid::sum()), |v| vec![v[0]])
        .unwrap();
    let xv = ramp(24, 0.25, -3.0);
    let want = (0..6)
        .map(|p| (0..4).map(|c| xv[4 * p + c] + 1.0).sum())
        .collect();
    (g, y, xv, want, 2)
}

/// The output is itself the top of the chain.
fn chain_as_output() -> Case {
    let mut g = TensorGraph::new();
    let x = g.input(&[2, 3, 1, 4]);
    let m = g.map(&[x], |v| v[0] + ExprId::from_f64(1.0)).unwrap();
    let r1 = g.reshape(m, &[2, 3, 4]).unwrap();
    let r2 = g.reshape(r1, &[2, 3, 2, 2]).unwrap();
    let xv = ramp(24, 0.25, -3.0);
    let want = xv.iter().map(|x| x + 1.0).collect();
    (g, r2, xv, want, 1)
}

pub fn run() {
    let cases: [(&str, fn() -> Case); 3] = [
        ("affine_chain", affine_chain),
        ("split_over_affine", split_over_affine),
        ("chain_as_output", chain_as_output),
    ];
    for (name, case) in cases {
        for cost_aware in [false, true] {
            let r = std::panic::catch_unwind(|| {
                let (g, y, xv, want, comps) = case();
                let (fg, outs) = g.substitute_maps_with(&[y], cost_aware);
                let got = fg.eval(&[xv.clone()], &outs).remove(0);
                let reference = g.eval(&[xv], &[y]).remove(0);
                let err = |a: &[f64], b: &[f64]| {
                    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
                };
                (err(&got, &want), err(&reference, &want), fg.count_comps(&outs), comps)
            });
            match r {
                Ok((e, e0, n, n_want)) => println!(
                    "{name} cost_aware={cost_aware}: err {e:.1e} (eval of the source graph {e0:.1e}), comps {n} (expected {n_want})"
                ),
                Err(_) => println!("{name} cost_aware={cost_aware}: PANIC"),
            }
        }
    }
}
