//! A contraction that reads an index tensor through a reshape (what
//! `merge_reduce_dims` leaves of a constant-index guard): the CUDA lowering
//! against the f64 interpreter. Skipped without a CUDA device.
//!
//! Regression: the tiled kernel emitter resolved the reshape to its storage
//! node and read it as a buffer (`b<node>`, never bound) although an index
//! tensor has none; the kernel did not compile.

use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang_gpu::program::{BackendKind, Program, Runtime};

fn arg(src: TensorId, rank: usize, dims: &[usize]) -> Arg {
    Arg {
        src,
        view: View {
            forms: dims.iter().map(|&d| Form::unit(rank, d)).collect(),
            guard: false,
            gather: None,
        },
    }
}

#[test]
fn a_reshaped_index_tensor_in_a_tiled_reduction() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let mut worst = 0.0f64;
    for (rows, a, b, c) in [(32usize, 16usize, 128usize, 18usize), (64, 8, 32, 16), (4, 4, 8, 3)] {
        let mut g = TensorGraph::new();
        let x = g.input(&[rows, a * b]);
        let w = g.input(&[a * b, c]);
        // which of the `a` blocks a flat position lies in
        let idx = g.iota(&[a, b], 0);
        let flat = g.reshape(idx, &[a * b]).unwrap();
        // out[i, k] = Σ_r x[i, r]·w[r, k]·[block(r) is even]
        let out = g
            .comp(
                &[rows, c],
                &[a * b],
                vec![arg(x, 3, &[0, 2]), arg(w, 3, &[2, 1]), arg(flat, 3, &[2])],
                Some(Monoid::sum()),
                |v| {
                    use tang::Scalar;
                    let half = v[2] * tang_expr::ExprId::from_f64(0.5);
                    let odd = half - half.floor();
                    vec![<tang_expr::ExprId as Scalar>::select(odd - tang_expr::ExprId::from_f64(0.25), tang_expr::ExprId::from_f64(0.0), v[0] * v[1])]
                },
            )
            .unwrap();
        let mut s = 99u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let xv: Vec<f64> = (0..rows * a * b).map(|_| rnd()).collect();
        let wv: Vec<f64> = (0..a * b * c).map(|_| rnd()).collect();
        let want = g.eval(&[xv.clone(), wv.clone()], &[out]).remove(0);
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let (x32, w32) = (f32s(&xv), f32s(&wv));
        let (cg, couts) = {
            let (g, o) = g.stabilize_softmax(&[out]);
            let (g, o) = g.substitute_maps(&o);
            let (g, o) = g.eliminate_common(&o);
            let (g, o) = g.merge_siblings(&o);
            let (g, o) = g.relayout(&o);
            let (g, o) = g.merge_reduce_dims(&o);
            let (mut g, o) = g.split_reduce_dims(&o);
            g.schedule_auto(&o);
            (g, o)
        };
        let prog = Program::new(&rt, cg.to_cuda_with(&couts, false), &[&x32, &w32]);
        prog.run(&rt);
        let got = prog.read(&rt, couts[0]);
        let e = tang_verify::stat(&got, &f32s(&want), 1e-3).rel_l2 as f64;
        eprintln!("rows {rows} blocks {a}x{b} out {c}: rel_l2 {e:.2e}");
        worst = worst.max(e);
    }
    assert!(worst < 1e-4, "worst rel_l2 {worst}");
}
