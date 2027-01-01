//! `TANG_CUBLAS=1`: a plain f32 matrix product is a cuBLAS `sgemm` call
//! instead of a tiled kernel. Every operand layout (reduce dims leading or
//! trailing, either operand holding the leading out dims, several point
//! and reduce dims, an operand read through a reshape) against the f64
//! interpreter; small products and products with anything else in the
//! body stay kernels. Skipped without CUDA.

use tang_compile::tensor::{Arg, Form, Monoid, TensorGraph, TensorId, View};
use tang_gpu::program::{BackendKind, Program, Runtime};

fn rand_like(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
        })
        .collect()
}

fn arg(src: TensorId, rank: usize, dims: &[usize]) -> Arg {
    let forms = dims.iter().map(|&d| Form::unit(rank, d)).collect();
    Arg { src, view: View { forms, guard: false, gather: None } }
}

#[test]
fn plain_products_are_sgemm_calls() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    // SAFETY: this test is the only one in its binary
    unsafe { std::env::set_var("TANG_CUBLAS", "1") };
    let (a, b, c, k1, k2) = (192usize, 6usize, 40usize, 48usize, 8usize);
    let k = k1 * k2;
    // space [a, b, c | k1, k2]; x over (a, K), y over (b, c, K)
    // (x shape, x dims, y shape, y dims, x through a reshape, sgemm expected)
    type Case = (Vec<usize>, Vec<usize>, Vec<usize>, Vec<usize>, bool, bool);
    let cases: Vec<Case> = vec![
        (vec![a, k1, k2], vec![0, 3, 4], vec![b, c, k1, k2], vec![1, 2, 3, 4], false, true),
        (vec![k1, k2, a], vec![3, 4, 0], vec![b, c, k1, k2], vec![1, 2, 3, 4], false, true),
        (vec![a, k1, k2], vec![0, 3, 4], vec![k1, k2, b, c], vec![3, 4, 1, 2], false, true),
        (vec![k1, k2, a], vec![3, 4, 0], vec![k1, k2, b, c], vec![3, 4, 1, 2], false, true),
        (vec![a, k1, k2], vec![0, 3, 4], vec![b, c, k1, k2], vec![1, 2, 3, 4], true, true),
        // reduce dims in another order in one operand: not one matrix
        (vec![a, k2, k1], vec![0, 4, 3], vec![b, c, k1, k2], vec![1, 2, 3, 4], false, false),
    ];
    for (which, (xs, xd, ys, yd, reshaped, want)) in cases.into_iter().enumerate() {
        for swap in [false, true] {
            let mut g = TensorGraph::new();
            let xi = if reshaped {
                let flat = g.input(&[xs.iter().product::<usize>()]);
                g.reshape(flat, &xs).unwrap()
            } else {
                g.input(&xs)
            };
            let yi = g.input(&ys);
            let (first, second) = (arg(xi, 5, &xd), arg(yi, 5, &yd));
            let args = if swap { vec![second, first] } else { vec![first, second] };
            let o = g
                .comp(&[a, b, c], &[k1, k2], args, Some(Monoid::sum()), |v| vec![v[0] * v[1]])
                .unwrap();
            let ins = [rand_like(a * k, 1 + which as u64), rand_like(b * c * k, 100 + which as u64)];
            let want_o = g.eval(&ins, &[o]);
            let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
            let (x32, y32) = (f32s(&ins[0]), f32s(&ins[1]));
            let p = Program::compile(&rt, &g, &[o], &[&x32, &y32]);
            let calls = p.program.kernels.iter().filter(|k| k.source.starts_with("// cublas-gemm: ")).count();
            assert_eq!(calls > 0, want, "case {which} swap {swap}: {calls} sgemm calls");
            p.run(&rt);
            let got = p.read(&rt, o);
            let st = tang_verify::stat(&got, &f32s(&want_o[0]), 1e-3);
            assert_eq!(st.nonfinite_gpu, 0);
            assert!(st.norm_cpu > 0.0);
            assert!(st.rel_l2 < 1e-5, "case {which} swap {swap}: rel_l2 {}", st.rel_l2);
        }
    }
    // a product with a factor in the body, and a small one, stay kernels
    let mut g = TensorGraph::new();
    let (xi, yi) = (g.input(&[a, k]), g.input(&[b * c, k]));
    let scaled = g
        .comp(&[a, b * c], &[k], vec![arg(xi, 3, &[0, 2]), arg(yi, 3, &[1, 2])], Some(Monoid::sum()), |v| {
            vec![v[0] * v[1] * v[1]]
        })
        .unwrap();
    let (xs, ys) = (g.input(&[16usize, 32]), g.input(&[24usize, 32]));
    let small = g
        .comp(&[16usize, 24], &[32usize], vec![arg(xs, 3, &[0, 2]), arg(ys, 3, &[1, 2])], Some(Monoid::sum()), |v| {
            vec![v[0] * v[1]]
        })
        .unwrap();
    let ins = [rand_like(a * k, 7), rand_like(b * c * k, 8), rand_like(16 * 32, 9), rand_like(24 * 32, 10)];
    let want_o = g.eval(&ins, &[scaled, small]);
    let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
    let ins32: Vec<Vec<f32>> = ins.iter().map(|v| f32s(v)).collect();
    let refs: Vec<&[f32]> = ins32.iter().map(|v| &v[..]).collect();
    let p = Program::compile(&rt, &g, &[scaled, small], &refs);
    assert!(p.program.kernels.iter().all(|k| !k.source.starts_with("// cublas-gemm: ")));
    p.run(&rt);
    for (t, w) in [scaled, small].iter().zip(&want_o) {
        let st = tang_verify::stat(&p.read(&rt, *t), &f32s(w), 1e-3);
        assert!(st.rel_l2 < 1e-5, "rel_l2 {}", st.rel_l2);
    }
}
