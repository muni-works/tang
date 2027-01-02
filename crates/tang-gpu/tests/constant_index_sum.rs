//! A sum gated on a constant index, `out[b, r, v] = [v = 0]·Σ_ij x·y` (the
//! backward of a fixed pick along a short dim): the CUDA lowering against
//! the f64 interpreter. Skipped without a CUDA device.
//!
//! Regression: the index-add rule took it and ran one `atomicAdd` per term,
//! all terms of a reduced group on one address (9.7 ms for 2M terms into
//! 256 slots on a 3090; the staged sum takes 0.3 ms).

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
fn a_constant_index_gate_is_a_plain_sum() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let mut worst = 0.0f64;
    for (b, r, nv, t) in [(16usize, 8usize, 2usize, 128usize), (4, 3, 5, 16), (2, 2, 16, 8)] {
        let mut g = TensorGraph::new();
        let x = g.input(&[r, b, t, t]);
        let y = g.input(&[r, b, t, t]);
        let v = g.iota(&[nv], 0);
        let out = g
            .comp(
                &[b, r, nv],
                &[t, t],
                vec![arg(x, 5, &[1, 0, 3, 4]), arg(y, 5, &[1, 0, 3, 4]), arg(v, 5, &[2])],
                Some(Monoid::sum()),
                |a| {
                    use tang::Scalar;
                    use tang_expr::ExprId;
                    // [v = 0] as the backward of a picked read writes it
                    let (zero, one) = (ExprId::from_f64(0.0), ExprId::from_f64(1.0));
                    let inner = <ExprId as Scalar>::select(-a[2], zero, one);
                    let gate = <ExprId as Scalar>::select(a[2], zero, inner);
                    vec![gate * (a[0] * a[1])]
                },
            )
            .unwrap();
        let mut s = 7u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        };
        let xv: Vec<f64> = (0..r * b * t * t).map(|_| rnd()).collect();
        let yv: Vec<f64> = (0..r * b * t * t).map(|_| rnd()).collect();
        let want = g.eval(&[xv.clone(), yv.clone()], &[out]).remove(0);
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let (x32, y32) = (f32s(&xv), f32s(&yv));
        // the comp as built: the passes hoist an out-only gate from a
        // hand-written body, the model's backward reaches the lowering with
        // the gate still inside
        let (cg, couts) = {
            let mut g = g.clone();
            g.schedule_auto(&[out]);
            (g, vec![out])
        };
        let lowered = cg.to_cuda_with(&couts, false);
        if std::env::var_os("SHOW").is_some() {
            for k in &lowered.kernels {
                eprintln!("{}", k.source);
            }
        }
        let atomics = lowered.kernels.iter().filter(|k| k.source.contains("atomicAdd")).count();
        assert_eq!(atomics, 0, "b {b} r {r} v {nv}: the constant-index sum runs on atomics");
        let prog = Program::new(&rt, lowered, &[&x32, &y32]);
        prog.run(&rt);
        let got = prog.read(&rt, couts[0]);
        let e = tang_verify::stat(&got, &f32s(&want), 1e-3).rel_l2 as f64;
        eprintln!("b {b} r {r} v {nv} t {t}: rel_l2 {e:.2e}");
        worst = worst.max(e);
    }
    assert!(worst < 1e-4, "worst rel_l2 {worst}");
}
