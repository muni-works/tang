//! A chain of small batched matmuls with a map between them (the
//! Newton–Schulz inverse `X ← X·(2I − N·X)` of the SpinBlock): the lowered
//! program against the f64 interpreter. Skipped without a device.

use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang::Scalar;
use tang_expr::ExprId;
use tang_gpu::program::{Program, Runtime};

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

/// `out[f, i, j] = Σ_k a[f, i, k]·b[f, k, j]`.
fn matmul(g: &mut TensorGraph, a: TensorId, b: TensorId, f: usize, n: usize) -> TensorId {
    let args = vec![arg(a, 4, &[0, 1, 3]), arg(b, 4, &[0, 3, 2])];
    g.comp(&[f, n, n], &[n], args, Some(Monoid::sum()), |v| vec![v[0] * v[1]])
        .unwrap()
}

#[test]
fn newton_schulz_chain_matches_the_interpreter() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    eprintln!("device: {}", rt.name());
    let (f, n) = (2usize, 8usize);
    for steps in [1usize, 2, 6] {
        let mut g = TensorGraph::new();
        let nm = g.input(&[f, n, n]);
        // X0 = Nᵀ / (1 + ‖N‖²)
        let fro = g
            .comp(&[f], &[n, n], vec![arg(nm, 3, &[0, 1, 2])], Some(Monoid::sum()), |v| vec![v[0] * v[0]])
            .unwrap();
        let mut x = g
            .comp(&[f, n, n], &[], vec![arg(nm, 3, &[0, 2, 1]), arg(fro, 3, &[0])], None, |v| {
                vec![v[0] / (ExprId::from_f64(1.0) + v[1])]
            })
            .unwrap();
        for _ in 0..steps {
            let nx = matmul(&mut g, nm, x, f, n);
            let xnx = matmul(&mut g, x, nx, f, n);
            x = g.map(&[x, xnx], |a| ExprId::from_f64(2.0) * a[0] - a[1]).unwrap();
        }
        // N = I + small: the iteration converges, values stay O(1)
        let mut s = 12345u64;
        let vals: Vec<f64> = (0..f * n * n)
            .map(|i| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 0.4;
                if (i / n) % n == i % n { 1.0 + r } else { r }
            })
            .collect();
        let want = g.eval(&[vals.clone()], &[x]).remove(0);
        let v32: Vec<f32> = vals.iter().map(|&v| v as f32).collect();
        let p = Program::compile(&rt, &g, &[x], &[&v32]);
        p.run(&rt);
        let got = p.read(&rt, x);
        let w32: Vec<f32> = want.iter().map(|&v| v as f32).collect();
        let st = tang_verify::stat(&got, &w32, 1e-3);
        eprintln!("steps {steps}: rel_l2 {:.2e} max_abs {:.2e}", st.rel_l2, st.max_abs);
        assert!(st.rel_l2 < 1e-4, "steps {steps}: rel_l2 {}", st.rel_l2);
    }
}

/// The SpinBlock's form: detached steps, one live step (the implicit
/// gradient), the inverse applied to a vector, and the backward; lowered the
/// way `tang_bench::ir_model::compile_with_barriers` + `to_cuda_with` do.
/// Regression: after `relayout` the map `2X − X·N·X` reads its reduction
/// transposed, and the native CUDA reduction kernel fused it as if it read
/// the accumulator at its own point (wrong values from one step on).
#[test]
fn detached_newton_schulz_with_backward_matches_the_interpreter() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    // the fused native reduction is the CUDA lowering's
    if !matches!(rt.kind(), tang_gpu::program::BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let (f, n, b) = (2usize, 8usize, 3usize);
    let mut worst = 0.0f64;
    for steps in [0usize, 1, 6] {
        let mut g = TensorGraph::new();
        let nm = g.input(&[f, n, n]);
        let v = g.input(&[b, f, n]);
        let nd = g.detach(nm).unwrap();
        let fro = g
            .comp(&[f], &[n, n], vec![arg(nd, 3, &[0, 1, 2])], Some(Monoid::sum()), |a| vec![a[0] * a[0]])
            .unwrap();
        let mut x = g
            .comp(&[f, n, n], &[], vec![arg(nd, 3, &[0, 2, 1]), arg(fro, 3, &[0])], None, |a| {
                vec![a[0] / (ExprId::from_f64(1.0) + a[1])]
            })
            .unwrap();
        for step in 0..=steps {
            let m = if step == steps { nm } else { nd };
            let nx = matmul(&mut g, m, x, f, n);
            let xnx = matmul(&mut g, x, nx, f, n);
            x = g.map(&[x, xnx], |a| ExprId::from_f64(2.0) * a[0] - a[1]).unwrap();
        }
        // y[b, f, i] = Σ_j X[f, i, j]·v[b, f, j]; loss = Σ y²
        let y = g
            .comp(&[b, f, n], &[n], vec![arg(x, 4, &[1, 2, 3]), arg(v, 4, &[0, 1, 3])], Some(Monoid::sum()), |a| {
                vec![a[0] * a[1]]
            })
            .unwrap();
        let loss = g
            .comp(&[1], &[b, f, n], vec![arg(y, 4, &[1, 2, 3])], Some(Monoid::sum()), |a| vec![a[0] * a[0]])
            .unwrap();
        let grads = g.backward(loss, &[nm, v]).unwrap();
        let outs = vec![loss, y, grads[0], grads[1]];
        let mut s = 777u64;
        let mut rnd = |scale: f64| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * scale
        };
        let nv: Vec<f64> = (0..f * n * n).map(|i| if (i / n) % n == i % n { 1.0 + rnd(0.2) } else { rnd(0.2) }).collect();
        let vv: Vec<f64> = (0..b * f * n).map(|_| rnd(1.0)).collect();
        let want = g.eval(&[nv.clone(), vv.clone()], &outs);
        let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
        let (n32, v32) = (f32s(&nv), f32s(&vv));
        // the example trainers' pipeline
        let (cg, couts) = {
            let (g, o) = g.stabilize_softmax(&outs);
            let (g, o) = g.substitute_maps(&o);
            let (g, o) = g.eliminate_common(&o);
            let (g, o) = g.merge_siblings(&o);
            let (g, o) = g.relayout(&o);
            let (g, o) = g.merge_reduce_dims(&o);
            let (mut g, o) = g.split_reduce_dims(&o);
            g.schedule_auto(&o);
            (g, o)
        };
        let prog = Program::new(&rt, cg.to_cuda_with(&couts, false), &[&n32, &v32]);
        prog.run(&rt);
        for (name, (t, w)) in ["loss", "y", "dN", "dv"].iter().zip(couts.iter().zip(&want)) {
            let got = prog.read(&rt, *t);
            let st = tang_verify::stat(&got, &f32s(w), 1e-3);
            eprintln!("steps {steps} {name}: rel_l2 {:.2e} max_abs {:.2e}", st.rel_l2, st.max_abs);
            worst = worst.max(st.rel_l2 as f64);
        }
    }
    assert!(worst < 1e-4, "worst rel_l2 {worst}");
}
