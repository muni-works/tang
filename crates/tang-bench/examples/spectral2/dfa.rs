//! Sanity checks where the turn must depend on the state: automata tracked by the closed-form
//! bilinear filter at state dimension d below the number of states.
//! Stage 1 is the ORACLE here: q_t = PCA_d of the true predictive state psi(s_t) = labels after
//! every test string up to length L. Stage 2 (the thing under test) is the ridge fit of W_x.
use crate::filter::*;
use crate::la::*;
use std::io::Write;

pub struct Dfa {
    pub name: String,
    pub n: usize,
    pub k: usize,
    pub delta: Vec<usize>, // n*k
    pub label: Vec<usize>,
    pub start: usize,
}

fn random_dfa(n: usize, k: usize, seed: u64) -> Dfa {
    let mut rng = Rng::new(seed);
    let delta = (0..n * k).map(|_| rng.below(n)).collect();
    let label = (0..n).map(|_| rng.below(2)).collect();
    Dfa { name: format!("random_n{n}_k{k}"), n, k, delta, label, start: 0 }
}
fn mod_counter(m: usize, reset: bool) -> Dfa {
    let k = if reset { 3 } else { 2 };
    let mut delta = vec![0; m * k];
    for s in 0..m {
        delta[s * k] = s;
        delta[s * k + 1] = (s + 1) % m;
        if reset {
            delta[s * k + 2] = 0;
        }
    }
    let label = (0..m).map(|s| (s == 0) as usize).collect();
    Dfa { name: format!("mod{m}{}", if reset { "_reset" } else { "" }), n: m, k, delta, label, start: 0 }
}
fn s5() -> Dfa {
    // states = permutations of 5; generators: swap(0,1), 5-cycle; label = perm(0)==0
    let mut perms: Vec<[u8; 5]> = Vec::new();
    fn gen(p: &mut Vec<u8>, used: &mut [bool; 5], out: &mut Vec<[u8; 5]>) {
        if p.len() == 5 {
            out.push([p[0], p[1], p[2], p[3], p[4]]);
            return;
        }
        for i in 0..5 {
            if !used[i] {
                used[i] = true;
                p.push(i as u8);
                gen(p, used, out);
                p.pop();
                used[i] = false;
            }
        }
    }
    gen(&mut Vec::new(), &mut [false; 5], &mut perms);
    let idx = |p: &[u8; 5]| perms.iter().position(|q| q == p).unwrap();
    let n = perms.len();
    let mut delta = vec![0; n * 2];
    for (s, p) in perms.iter().enumerate() {
        let mut a = *p;
        a.swap(0, 1);
        delta[s * 2] = idx(&a);
        let b = [p[1], p[2], p[3], p[4], p[0]];
        delta[s * 2 + 1] = idx(&b);
    }
    let label = perms.iter().map(|p| (p[0] == 0) as usize).collect();
    Dfa { name: "s5".into(), n, k: 2, delta, label, start: 0 }
}

impl Dfa {
    fn psi(&self, s: usize, l: usize) -> Vec<f64> {
        let mut out = Vec::new();
        let mut frontier = vec![s];
        for _ in 0..=l {
            for &t in &frontier {
                out.push(self.label[t] as f64);
            }
            frontier = frontier.iter().flat_map(|&t| (0..self.k).map(move |x| (t, x))).map(|(t, x)| self.delta[t * self.k + x]).collect();
        }
        out
    }
}

fn run_task(dfa: &Dfa, l: usize, d: usize, r: usize, sigma_mult: f64, refine: usize, seed: u64, log: &mut std::fs::File) {
    let mut rng = Rng::new(seed * 7919 + 17);
    let psi: Vec<Vec<f64>> = (0..dfa.n).map(|s| dfa.psi(s, l)).collect();
    let m = psi[0].len();
    let mut distinct = psi.clone();
    distinct.sort_by(|a, b| a.partial_cmp(b).unwrap());
    distinct.dedup();
    // training sequences
    let (ntr, ltr) = (500usize, 32usize);
    let seqs: Vec<(Vec<usize>, Vec<usize>)> = (0..ntr)
        .map(|_| {
            let xs: Vec<usize> = (0..ltr).map(|_| rng.below(dfa.k)).collect();
            let mut st = vec![dfa.start];
            for &x in &xs {
                let s = *st.last().unwrap();
                st.push(dfa.delta[s * dfa.k + x]);
            }
            (xs, st)
        })
        .collect();
    // PCA of psi over visited states
    let mut mu = vec![0.0; m];
    let mut cnt = 0.0;
    for (_, st) in &seqs {
        for &s in st {
            mu.iter_mut().zip(&psi[s]).for_each(|(a, b)| *a += b);
            cnt += 1.0;
        }
    }
    mu.iter_mut().for_each(|a| *a /= cnt);
    let mut cov = vec![0.0; m * m];
    for (_, st) in &seqs {
        for &s in st {
            let c: Vec<f64> = psi[s].iter().zip(&mu).map(|(a, b)| a - b).collect();
            syr(&mut cov, &c, 1.0 / cnt);
        }
    }
    let (ev, u) = sym_eig_desc(&cov, m);
    let d = d.min(m);
    let proj = |s: usize| -> Vec<f64> { (0..d).map(|j| (0..m).map(|i| (psi[s][i] - mu[i]) * u[i * m + j]).sum()).collect() };
    let qs: Vec<Vec<f64>> = (0..dfa.n).map(proj).collect();
    // do the d-dim states still separate the states? (min distance between distinct-psi states)
    let mut min_sep = f64::INFINITY;
    for a in 0..dfa.n {
        for b in a + 1..dfa.n {
            if psi[a] != psi[b] {
                let dd: f64 = qs[a].iter().zip(&qs[b]).map(|(x, y)| (x - y) * (x - y)).sum::<f64>().sqrt();
                min_sep = min_sep.min(dd);
            }
        }
    }
    let spread: f64 = (qs.iter().map(|q| q.iter().map(|x| x * x).sum::<f64>()).sum::<f64>() / dfa.n as f64).sqrt();
    let sigma = sigma_mult * spread.max(1e-6);
    let mut f = Filter::new(d, r, dfa.k, sigma, seed);
    let dphi = f.dphi();
    let mut ph = vec![0.0; dphi];
    let mut qn = vec![0.0; d];
    // stage 2 on teacher states, then optional closed-form refits on rolled-out states (DAgger)
    let noise = std::env::var("S2_NOISE").ok().and_then(|v| v.parse().ok()).unwrap_or(0.0f64) * min_sep;
    let naug: usize = if noise > 0.0 { 4 } else { 0 };
    let mut nrng = Rng::new(seed ^ 0xabcdef);
    let mut fit = |f: &mut Filter, rolled: bool| {
        let mut st2 = FStats::new(dfa.k, f.dphi(), d);
        let mut ph = vec![0.0; f.dphi()];
        // denoising pairs: noisy copies of each teacher state map to the clean next state
        if f.r > 0 {
            for (xs, st) in &seqs {
                for (t, &x) in xs.iter().enumerate() {
                    for _ in 0..naug {
                        let qn: Vec<f64> = qs[st[t]].iter().map(|v| v + noise * nrng.normal()).collect();
                        f.phi(&qn, &mut ph);
                        st2.add(&ph, x, &qs[st[t + 1]]);
                    }
                }
            }
        }
        for (xs, st) in &seqs {
            let mut q = qs[st[0]].clone();
            for (t, &x) in xs.iter().enumerate() {
                let src = if rolled { q.clone() } else { qs[st[t]].clone() };
                f.phi(&src, &mut ph);
                st2.add(&ph, x, &qs[st[t + 1]]);
                if rolled {
                    let mut nq = vec![0.0; d];
                    f.step(&ph, x, &mut nq);
                    q = nq;
                }
            }
        }
        if rolled {
            // pool teacher pairs too, so the fit stays anchored on the true states
            for (xs, st) in &seqs {
                for (t, &x) in xs.iter().enumerate() {
                    f.phi(&qs[st[t]], &mut ph);
                    st2.add(&ph, x, &qs[st[t + 1]]);
                }
            }
        }
        st2.solve(f, 1e-8, 1e-3);
    };
    let t0 = std::time::Instant::now();
    fit(&mut f, false);
    if std::env::var("S2_DEBUG").is_ok() {
        // one-step error on teacher states
        let mut worst: f64 = 0.0;
        for s in 0..dfa.n {
            for x in 0..dfa.k {
                f.phi(&qs[s], &mut ph);
                f.step(&ph, x, &mut qn);
                let t = &qs[dfa.delta[s * dfa.k + x]];
                let e: f64 = qn.iter().zip(t).map(|(a, b)| (a - b) * (a - b)).sum::<f64>().sqrt();
                worst = worst.max(e);
            }
        }
        eprintln!("fit {:.2}s one-step worst err {worst:.4} min_sep {min_sep:.4} sigma {sigma:.4}", t0.elapsed().as_secs_f64());
    }
    for _ in 0..refine {
        fit(&mut f, true);
    }
    // readout of the label from phi(q) on teacher states
    let mut rs = RStats::new(dphi, 2);
    for (_, st) in &seqs {
        for &s in st {
            f.phi(&qs[s], &mut ph);
            rs.add(&ph, dfa.label[s]);
        }
    }
    let ro = rs.solve(1e-8);
    let mut sc = vec![0.0; 2];
    let mut res = Vec::new();
    let t1 = std::time::Instant::now();
    for &len in &[32usize, 512, 4096] {
        let ntest = if len >= 4096 { 100 } else { 500 };
        let (mut ok, mut tot, mut state_ok, mut last_ok) = (0usize, 0usize, 0usize, 0usize);
        for _ in 0..ntest {
            let mut s = dfa.start;
            let mut q = qs[s].clone();
            for t in 0..len {
                let x = rng.below(dfa.k);
                s = dfa.delta[s * dfa.k + x];
                f.phi(&q, &mut ph);
                f.step(&ph, x, &mut qn);
                q.copy_from_slice(&qn);
                if !q.iter().all(|v| v.is_finite()) {
                    q.iter_mut().for_each(|v| *v = 0.0);
                }
                f.phi(&q, &mut ph);
                ro.scores(&ph, &mut sc);
                let pred = (sc[1] > sc[0]) as usize;
                ok += (pred == dfa.label[s]) as usize;
                if t == len - 1 {
                    last_ok += (pred == dfa.label[s]) as usize;
                }
                // nearest state decode
                let near = (0..dfa.n)
                    .min_by(|&a, &b| {
                        let da: f64 = qs[a].iter().zip(&q).map(|(x, y)| (x - y) * (x - y)).sum();
                        let db: f64 = qs[b].iter().zip(&q).map(|(x, y)| (x - y) * (x - y)).sum();
                        da.partial_cmp(&db).unwrap()
                    })
                    .unwrap();
                state_ok += (psi[near] == psi[s]) as usize;
                tot += 1;
            }
        }
        res.push(format!(
            "\"len{len}\": {{\"label_acc\": {:.4}, \"state_acc\": {:.4}, \"last_label_acc\": {:.4}}}",
            ok as f64 / tot as f64,
            state_ok as f64 / tot as f64,
            last_ok as f64 / ntest as f64
        ));
    }
    if std::env::var("S2_DEBUG").is_ok() {
        eprintln!("eval {:.2}s", t1.elapsed().as_secs_f64());
    }
    let majority = {
        let ones: usize = dfa.label.iter().sum();
        (ones.max(dfa.n - ones)) as f64 / dfa.n as f64
    };
    let kept: f64 = ev[..d].iter().sum::<f64>() / ev.iter().sum::<f64>().max(1e-12);
    let row = format!(
        "{{\"task\": \"{}\", \"states\": {}, \"distinct_psi\": {}, \"tests\": {m}, \"d\": {d}, \"rff\": {r}, \"turn\": \"{}\", \"sigma_mult\": {sigma_mult}, \"refine\": {refine}, \"noise\": {:.4}, \"seed\": {seed}, \"params\": {}, \"pca_var_kept\": {kept:.4}, \"min_sep\": {min_sep:.4}, \"label_majority_rate\": {majority:.3}, {}}}",
        dfa.name,
        dfa.n,
        distinct.len(),
        if r == 0 { "affine (token only)" } else { "state-dependent (RFF)" },
        if r > 0 { noise } else { 0.0 },
        f.params(),
        res.join(", ")
    );
    println!("{row}");
    writeln!(log, "{row}").unwrap();
}

pub fn run(args: &[String]) {
    let out = std::env::var("S2_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/spectral2".into());
    let mut log = std::fs::OpenOptions::new().create(true).append(true).open(format!("{out}/dfa.jsonl")).unwrap();
    let seeds: Vec<u64> = std::env::var("S2_SEEDS").unwrap_or_else(|_| "1,2,3".into()).split(',').filter_map(|v| v.parse().ok()).collect();
    let only = args.get(0).cloned().unwrap_or_default();
    for seed in seeds {
        let tasks: Vec<(Dfa, usize)> = vec![
            (random_dfa(16, 3, 100 + seed), 3),
            (mod_counter(5, false), 5),
            (mod_counter(5, true), 4),
            (s5(), 6),
        ];
        for (dfa, l) in &tasks {
            if !only.is_empty() && !dfa.name.starts_with(&only) {
                continue;
            }
            let ds: Vec<usize> = std::env::var("S2_DS").unwrap_or_else(|_| "2,4,8,16".into()).split(',').filter_map(|v| v.parse().ok()).collect();
            let sigmas: Vec<f64> = std::env::var("S2_SIGMAS").unwrap_or_else(|_| "0.5".into()).split(',').filter_map(|v| v.parse().ok()).collect();
            let rff: usize = std::env::var("S2_RFF").ok().and_then(|v| v.parse().ok()).unwrap_or(256);
            for &d in &ds {
                run_task(dfa, *l, d, 0, 1.0, 0, seed, &mut log);
                for &sg in &sigmas {
                    for &ref_ in &[0usize, 3] {
                        run_task(dfa, *l, d, rff, sg, ref_, seed, &mut log);
                    }
                }
            }
        }
    }
}
