//! Spectral (closed-form) learning of weighted automata: exact state tracking, noise,
//! incremental updates, and a next-byte language model. CPU only.
//!
//!   spectral_wfa verify            hand-made automata: exact recovery + similarity
//!   spectral_wfa exact [tasks..]   state-tracking tasks, query + random-sample models
//!   spectral_wfa noise [tasks..]   label noise / finite samples, rank selection, cures
//!   spectral_wfa stream            one observation at a time, regime shift
//!   spectral_wfa lm ...            next-byte model on the corpus + n-gram baseline
mod exact;
mod la;
mod lm;
mod noise;
mod stream;
mod tasks;
mod wfa;

use la::{svd, Mat, Rng};
use wfa::*;

fn verify() {
    println!("== verify: random real-valued WFA, exact Hankel entries ==");
    println!("seed k nsym | rank | max|f^-f| (len<=40) rel | similarity resid | tang_la::Svd vs own (max sv diff)");
    for seed in 0..8u64 {
        let mut rng = Rng::new(seed + 1);
        let k = 3 + (seed as usize % 4);
        let nsym = 2 + (seed as usize % 3);
        let ops: Vec<Mat> = (0..nsym)
            .map(|_| {
                let mut m = Mat::zeros(k, k);
                m.d.iter_mut().for_each(|x| *x = rng.normal() / (k as f64).sqrt() * 0.9);
                m
            })
            .collect();
        let alpha: Vec<f64> = (0..k).map(|_| rng.normal()).collect();
        let mut beta = Mat::zeros(k, 1);
        beta.d.iter_mut().for_each(|x| *x = rng.normal());
        let truth = Wfa { k, ncls: 1, alpha, ops, beta };
        let basis = all_strings(nsym, 3);
        let hk = build_hankel(&basis, &basis, nsym, 1, &mut |w| truth.eval(w));
        let (w, s, _) = spectral(&hk, &Rank::Tol(1e-9));
        // function error
        let (mut worst, mut scale) = (0.0f64, 0.0f64);
        for _ in 0..2000 {
            let len = rng.below(41);
            let x: Vec<u8> = (0..len).map(|_| rng.below(nsym) as u8).collect();
            let (a, b) = (truth.eval(&x)[0], w.eval(&x)[0]);
            worst = worst.max((a - b).abs());
            scale = scale.max(a.abs());
        }
        // similarity: A'_x = T^-1 A_x T with T = S V, S[:, s] = A_s beta
        let (_, _, v) = svd(&hk.h);
        let mut smat = Mat::zeros(k, basis.len());
        for (j, sfx) in basis.iter().enumerate() {
            // A_s beta: evaluate with unit start vectors
            for i in 0..k {
                let mut e = truth.clone();
                e.alpha = vec![0.0; k];
                e.alpha[i] = 1.0;
                smat.d[i * basis.len() + j] = e.eval(sfx)[0];
            }
        }
        let mut vk = Mat::zeros(basis.len(), w.k);
        for i in 0..basis.len() {
            for j in 0..w.k {
                vk.d[i * w.k + j] = v.at(i, j);
            }
        }
        let t = smat.mul(&vk);
        let mut resid = f64::NAN;
        if w.k == k {
            if let Some(ti) = t.inverse() {
                resid = 0.0;
                for x in 0..nsym {
                    let want = ti.mul(&truth.ops[x]).mul(&t);
                    resid = f64::max(resid, want.sub(&w.ops[x]).fro() / want.fro());
                }
            }
        }
        let ts = tang_la::Svd::new(&hk.h.to_dmat());
        let svdiff = (0..s.len()).map(|i| (ts.s[i] - s[i]).abs()).fold(0.0, f64::max);
        println!(
            "{seed} {k} {nsym} | {} | {:.2e} ({:.2e}) | {:.2e} | {:.2e}",
            w.k,
            worst,
            worst / scale,
            resid,
            svdiff
        );
    }
    // tang_la::Svd hazard: two exactly-zero columns
    let z = Mat { r: 3, c: 3, d: vec![1.0, 0.0, 0.0, 2.0, 0.0, 0.0, 3.0, 0.0, 0.0] };
    let ts = tang_la::Svd::new(&z.to_dmat());
    let (_, s, _) = svd(&z);
    println!(
        "rank-1 matrix with two zero columns: tang_la::Svd s = {:?}, guarded Jacobi s = {:?}",
        ts.s.as_slice(),
        s
    );
}

/// Limits: a turn that depends on the state. phi' = phi + theta_x + gamma * sin(phi),
/// f(w) = cos(phi_n). gamma = 0 is a per-token rotation (rank 2). For gamma != 0 the
/// Hankel rank keeps growing with the basis: there is no finite weighted automaton.
fn limits() {
    println!("gamma | basis (all strings <= L, 3 symbols) | Hankel rank at 1e-8 (5 seeds) | s_3/s_1 | max|f^-f| len 8 | len 64 | rank-2 model len 64");
    for &gamma in &[0.0, 0.01, 0.1, 0.5] {
        for l in [2usize, 3, 4] {
            let mut ranks = vec![];
            let (mut s3, mut e8, mut e64, mut e2) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for seed in 0..5u64 {
                let mut rng = Rng::new(seed + 40);
                let theta: Vec<f64> = (0..3).map(|_| rng.unit() * 2.0 - 1.0).collect();
                let f = |w: &[u8]| -> f64 {
                    let mut phi = 0.3f64;
                    for &x in w {
                        phi += theta[x as usize] + gamma * phi.sin();
                    }
                    phi.cos()
                };
                let basis = all_strings(3, l);
                let hk = build_hankel(&basis, &basis, 3, 1, &mut |w| vec![f(w)]);
                let (w, s, _) = spectral(&hk, &Rank::Tol(1e-8));
                let (w2, _, _) = spectral(&hk, &Rank::Fixed(2));
                ranks.push(w.k);
                s3 = s3.max(s[2] / s[0]);
                for _ in 0..300 {
                    for (len, which) in [(8usize, 0), (64, 1)] {
                        let x: Vec<u8> = (0..len).map(|_| rng.below(3) as u8).collect();
                        let e = (w.eval(&x)[0] - f(&x)).abs();
                        let e = if e.is_finite() { e } else { f64::INFINITY };
                        if which == 0 {
                            e8 = e8.max(e)
                        } else {
                            e64 = e64.max(e);
                            e2 = e2.max((w2.eval(&x)[0] - f(&x)).abs());
                        }
                    }
                }
            }
            println!("{gamma} | L={l} ({}) | {ranks:?} | {s3:.1e} | {e8:.1e} | {e64:.1e} | {e2:.1e}", all_strings(3, l).len());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    std::fs::create_dir_all("/tmp/opencode/threads3/spectral").ok();
    match args.first().map(|s| s.as_str()) {
        Some("verify") => verify(),
        Some("limits") => limits(),
        Some("exact") => exact::run(&args[1..]),
        Some("noise") => noise::run(&args[1..]),
        Some("stream") => stream::run(&args[1..]),
        Some("lm") => lm::run(&args[1..]),
        _ => eprintln!("usage: spectral_wfa verify|exact|noise|stream|lm"),
    }
}
