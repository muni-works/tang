//! The dense real affine scan `S_t = A_t·S_{t−1} + U_t` on CUDA, lowered
//! as one block per line (`block_scan_patch`), against the f64 interpreter
//! and against the transpiled kernel it replaces. Skipped without CUDA.

use tang_compile::tensor::{TensorGraph, TensorId};
use tang_gpu::program::{BackendKind, Program, Runtime};

fn rand_like(n: usize, seed: u64, scale: f64) -> Vec<f64> {
    let mut s = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * 2.0 * scale
        })
        .collect()
}

#[test]
fn block_scans_match_the_interpreter_and_the_transpiled_kernel() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    // (lines before, steps, lines after, n, m, block form expected)
    for (b, tn, f, n, m, block) in [
        (3usize, 40usize, 5usize, 18usize, 18usize, true),
        (2, 33, 3, 6, 6, true),
        (2, 17, 1, 32, 32, true),
        (2, 20, 2, 12, 5, true),
        (4, 16, 2, 4, 1, false),
    ] {
        let a = rand_like(b * tn * f * n * n, 1, 0.25);
        let u = rand_like(b * tn * f * n * m, 2, 1.0);
        for (excl, rev) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut g = TensorGraph::new();
            let ai = g.input(&[b, tn, f, n, n]);
            let ui = g.input(&[b, tn, f, n, m]);
            let s = g.linear_scan(ai, ui, 1, excl, rev).unwrap();
            let gr = g.backward(s, &[ai, ui]).unwrap();
            let outs: Vec<TensorId> = vec![s, gr[0], gr[1]];
            let want = g.eval(&[a.clone(), u.clone()], &outs);
            let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
            let (a32, u32_) = (f32s(&a), f32s(&u));
            let run = |plain: bool| {
                // SAFETY: this test is the only one in its binary
                unsafe {
                    if plain {
                        std::env::set_var("TANG_NO_BLOCK_SCAN", "1");
                    } else {
                        std::env::remove_var("TANG_NO_BLOCK_SCAN");
                    }
                }
                let p = Program::compile(&rt, &g, &outs, &[&a32, &u32_]);
                let blocks = p
                    .program
                    .kernels
                    .iter()
                    .filter(|k| k.source.contains("one block per line"))
                    .count();
                p.run(&rt);
                (outs.iter().map(|t| p.read(&rt, *t)).collect::<Vec<_>>(), blocks)
            };
            let (got, blocks) = run(false);
            let (plain, none) = run(true);
            assert_eq!(none, 0, "TANG_NO_BLOCK_SCAN keeps the transpiled kernel");
            assert_eq!(blocks > 0, block, "n {n} m {m} excl {excl} rev {rev}: {blocks} block scans");
            for (name, ((gv, pv), w)) in ["S", "dA", "dU"].iter().zip(got.iter().zip(&plain).zip(&want)) {
                let st = tang_verify::stat(gv, &f32s(w), 1e-3);
                assert_eq!(st.nonfinite_gpu, 0);
                assert!(st.norm_cpu > 0.0, "{name} is all zeros");
                assert!(st.rel_l2 < 1e-5, "n {n} m {m} excl {excl} rev {rev} {name}: rel_l2 {}", st.rel_l2);
                // same terms in the same order: the same floats
                let worst = gv.iter().zip(pv).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                assert_eq!(worst, 0.0, "n {n} m {m} excl {excl} rev {rev} {name}: differs from the transpiled kernel");
            }
        }
    }
}
