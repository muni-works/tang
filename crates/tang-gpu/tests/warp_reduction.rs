//! A long sum at many points (`out[b, c] = Σ_ij w[b, c]·x[b, i, j]·y[c, j]`,
//! 20480 points of 324 terms): the CUDA lowering gives each point one warp
//! instead of one thread, and matches the f64 interpreter and the
//! one-thread-per-point kernel. Skipped without CUDA.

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
fn a_long_sum_at_many_points_gets_a_warp_per_point() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    let (b, c, n, m) = (128usize, 160usize, 18usize, 18usize);
    let mut g = TensorGraph::new();
    let w = g.input(&[b, c]);
    let x = g.input(&[b, n, m]);
    let y = g.input(&[c, m]);
    let out = g
        .comp(
            &[b, c],
            &[n, m],
            vec![arg(w, 4, &[0, 1]), arg(x, 4, &[0, 2, 3]), arg(y, 4, &[1, 3])],
            Some(Monoid::sum()),
            |a| vec![a[0] * a[1] * a[2] + a[1]],
        )
        .unwrap();
    let mut s = 11u64;
    let mut rnd = || {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    let wv: Vec<f64> = (0..b * c).map(|_| rnd()).collect();
    let xv: Vec<f64> = (0..b * n * m).map(|_| rnd()).collect();
    let yv: Vec<f64> = (0..c * m).map(|_| rnd()).collect();
    let want = g.eval(&[wv.clone(), xv.clone(), yv.clone()], &[out]).remove(0);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let (w32, x32, y32) = (f32s(&wv), f32s(&xv), f32s(&yv));
    let run = |plain: bool| {
        // SAFETY: this test is the only one in its binary
        unsafe {
            if plain {
                std::env::set_var("TANG_RED_WARP", "0");
            } else {
                std::env::remove_var("TANG_RED_WARP");
            }
        }
        let p = Program::compile(&rt, &g, &[out], &[&w32, &x32, &y32]);
        let warps = p
            .program
            .kernels
            .iter()
            .filter(|k| k.source.contains("tang native reduction") && k.source.contains("#define TANG_THREADS 32\n"))
            .count();
        p.run(&rt);
        (p.read(&rt, out), warps)
    };
    let (got, warps) = run(false);
    let (plain, none) = run(true);
    assert_eq!(none, 0, "TANG_RED_WARP=0 keeps one thread per point");
    assert_eq!(warps, 1, "the sum did not get a warp per point");
    let st = tang_verify::stat(&got, &f32s(&want), 1e-3);
    assert_eq!(st.nonfinite_gpu, 0);
    assert!(st.rel_l2 < 1e-5, "rel_l2 {}", st.rel_l2);
    let st = tang_verify::stat(&got, &plain, 1e-3);
    assert!(st.rel_l2 < 1e-5, "against one thread per point: rel_l2 {}", st.rel_l2);
}
