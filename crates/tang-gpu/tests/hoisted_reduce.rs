//! A reduction whose body holds math no reduce coord reaches
//! (`out[b, c] = Σ_ij sin(w[b, c]) / (1 + w[b, c]²) · x[b, i, j] · y[c, j]`
//! and a three-wide variant): the lowering computes that part once per
//! point (`pre_j`), and matches the f64 interpreter and the unhoisted
//! kernel. Skipped without a GPU runtime.

use tang::Scalar;
use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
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

#[test]
fn invariant_math_is_computed_once_per_point() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    // the transpiled reductions (the spin trainer's setting); the native
    // CUDA reduction has its own emitter
    // SAFETY: this test is the only one in its binary
    unsafe { std::env::set_var("TANG_NATIVE_RED", "0") };
    let (b, c, n, m) = (40usize, 70usize, 18usize, 18usize);
    let mut g = TensorGraph::new();
    let w = g.input(&[b, c]);
    let x = g.input(&[b, n, m]);
    let y = g.input(&[c, m]);
    // coords: b, c | i, j; three sums over the same reads (the passes
    // merge them into one three-wide reduction, the rotor backward's form)
    let outs: Vec<TensorId> = (0..3)
        .map(|which| {
            g.comp(
                &[b, c],
                &[n, m],
                vec![arg(w, 4, &[0, 1]), arg(x, 4, &[0, 2, 3]), arg(y, 4, &[1, 3])],
                Some(Monoid::sum()),
                move |a| {
                    let one = ExprId::from_f64(1.0);
                    let k = a[0].sin() * (one + a[0] * a[0]).recip() + a[0].sqrt();
                    vec![match which {
                        0 => k * a[1] * a[2] + a[0].atan2(one) * a[1],
                        1 => k * k * a[2] + a[1],
                        _ => a[0].atan2(k) * a[1] * a[2],
                    }]
                },
            )
            .unwrap()
        })
        .collect();
    let mut s = 3u64;
    let mut rnd = |lo: f64| {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 + lo
    };
    let wv: Vec<f64> = (0..b * c).map(|_| rnd(0.1)).collect();
    let xv: Vec<f64> = (0..b * n * m).map(|_| rnd(-0.5)).collect();
    let yv: Vec<f64> = (0..c * m).map(|_| rnd(-0.5)).collect();
    let want = g.eval(&[wv.clone(), xv.clone(), yv.clone()], &outs);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let (w32, x32, y32) = (f32s(&wv), f32s(&xv), f32s(&yv));
    let run = |plain: bool| {
        // SAFETY: this test is the only one in its binary
        unsafe {
            if plain {
                std::env::set_var("TANG_NO_HOIST", "1");
            } else {
                std::env::remove_var("TANG_NO_HOIST");
            }
        }
        let p = Program::compile(&rt, &g, &outs, &[&w32, &x32, &y32]);
        let hoisted = p.program.kernels.iter().filter(|k| k.source.contains("pre_")).count();
        if std::env::var_os("SHOW").is_some() {
            for k in &p.program.kernels {
                eprintln!("{}", k.source);
            }
        }
        p.run(&rt);
        (outs.iter().map(|t| p.read(&rt, *t)).collect::<Vec<_>>(), hoisted)
    };
    let (got, hoisted) = run(false);
    let (plain, none) = run(true);
    assert_eq!(none, 0, "TANG_NO_HOIST keeps the body whole");
    assert!(hoisted > 0, "the invariant part is not hoisted");
    for ((gv, pv), wv) in got.iter().zip(&plain).zip(&want) {
        let st = tang_verify::stat(gv, &f32s(wv), 1e-3);
        assert_eq!(st.nonfinite_gpu, 0);
        assert!(st.rel_l2 < 1e-5, "rel_l2 {}", st.rel_l2);
        let st = tang_verify::stat(gv, pv, 1e-3);
        assert!(st.rel_l2 < 1e-6, "hoisted against whole: rel_l2 {}", st.rel_l2);
    }
}
