//! The low-rank scan `S_t = (I + P_t·Q_tᵀ)·S_{t−1} + U_t` on CUDA (one
//! block per line, two phases a step), against the f64 interpreter and
//! the transpiled kernel, forward and backward, with `U` and from the
//! identity. Skipped without CUDA.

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
fn low_rank_scans_match_the_interpreter_and_the_transpiled_kernel() {
    let Ok(rt) = Runtime::select() else {
        eprintln!("skipped: no GPU runtime");
        return;
    };
    if !matches!(rt.kind(), BackendKind::Cuda) {
        eprintln!("skipped: {:?} is not the CUDA backend", rt.kind());
        return;
    }
    // (lines before, steps, lines after, n, r, m, block form expected)
    for (b, tn, f, n, r, m, block) in [
        (3usize, 40usize, 5usize, 18usize, 2usize, 18usize, true),
        (2, 33, 3, 6, 2, 6, true),
        (2, 17, 1, 32, 4, 32, true),
        (2, 20, 2, 12, 3, 5, true),
        (4, 16, 2, 4, 2, 4, false),
    ] {
        let pv = rand_like(b * tn * f * n * r, 1, 0.3);
        let qv = rand_like(b * tn * f * n * r, 2, 0.3);
        let uv = rand_like(b * tn * f * n * m, 3, 1.0);
        let wv = rand_like(b * tn * f * n * m.max(n), 4, 1.0);
        for (unit, rev) in [(false, false), (false, true), (true, false), (true, true)] {
            let mo = if unit { n } else { m };
            let mut g = TensorGraph::new();
            let pi = g.input(&[b, tn, f, n, r]);
            let qi = g.input(&[b, tn, f, n, r]);
            let wi = g.input(&[b, tn, f, n, mo]);
            let ui = (!unit).then(|| g.input(&[b, tn, f, n, m]));
            let s = g.low_rank_scan(pi, qi, ui, 1, rev).unwrap();
            let y = g.map(&[s, wi], |x| x[0] * x[1]).unwrap();
            let mut wrt = vec![pi, qi];
            wrt.extend(ui);
            let gr = g.backward(y, &wrt).unwrap();
            let mut outs: Vec<TensorId> = vec![s];
            outs.extend(gr);
            let mut ins = vec![pv.clone(), qv.clone(), wv[..b * tn * f * n * mo].to_vec()];
            if !unit {
                ins.push(uv.clone());
            }
            let want = g.eval(&ins, &outs);
            let f32s = |v: &[f64]| v.iter().map(|&x| x as f32).collect::<Vec<_>>();
            let ins32: Vec<Vec<f32>> = ins.iter().map(|v| f32s(v)).collect();
            let refs: Vec<&[f32]> = ins32.iter().map(|v| &v[..]).collect();
            let run = |plain: bool| {
                // SAFETY: this test is the only one in its binary
                unsafe {
                    if plain {
                        std::env::set_var("TANG_NO_BLOCK_SCAN", "1");
                    } else {
                        std::env::remove_var("TANG_NO_BLOCK_SCAN");
                    }
                }
                let p = Program::compile(&rt, &g, &outs, &refs);
                let blocks = p
                    .program
                    .kernels
                    .iter()
                    .filter(|k| k.source.contains("low-rank scan, one block per line"))
                    .count();
                // from the identity the backward is one fused kernel
                let fused = p
                    .program
                    .kernels
                    .iter()
                    .filter(|k| k.source.contains("low-rank scan backward, one block per line"))
                    .count();
                assert_eq!(fused > 0, unit && block && !plain, "n {n} unit {unit} rev {rev}: {fused} fused backward kernels");
                p.run(&rt);
                (outs.iter().map(|t| p.read(&rt, *t)).collect::<Vec<_>>(), blocks)
            };
            let (got, blocks) = run(false);
            let (plain, none) = run(true);
            assert_eq!(none, 0, "TANG_NO_BLOCK_SCAN keeps the transpiled kernel");
            assert_eq!(blocks > 0, block, "n {n} m {mo} unit {unit} rev {rev}: {blocks} block scans");
            for (name, ((gv, pv), w)) in ["S", "dP", "dQ", "dU"].iter().zip(got.iter().zip(&plain).zip(&want)) {
                let st = tang_verify::stat(gv, &f32s(w), 1e-3);
                assert_eq!(st.nonfinite_gpu, 0);
                assert!(st.norm_cpu > 0.0, "{name} is all zeros");
                assert!(st.rel_l2 < 1e-5, "n {n} m {mo} unit {unit} rev {rev} {name}: rel_l2 {}", st.rel_l2);
                let st = tang_verify::stat(gv, pv, 1e-3);
                assert!(st.rel_l2 < 1e-6, "n {n} m {mo} unit {unit} rev {rev} {name}: differs from the transpiled kernel, rel_l2 {}", st.rel_l2);
            }
        }
    }
}
