//! Exact state tracking: query-model and random-sample recovery, tested to length 16,384.
use crate::la::{Mat, Rng};
use crate::tasks::{by_name, Dfa};
use crate::wfa::*;
use std::collections::HashMap;
use std::io::Write;
use std::time::Instant;

pub fn test_set(dfa: &Dfa, n: usize, len: usize, seed: u64) -> Vec<(Vec<u8>, Vec<u16>)> {
    let mut rng = Rng::new(seed ^ 0xABCDEF);
    (0..n).map(|_| dfa.test_string(len, &mut rng)).collect()
}

pub fn fmt_score(s: &Score) -> String {
    format!(
        "{:.4}/{:.4}/{:.4} dev {:.1e}/{:.1e}/{:.1e}",
        s.acc(0),
        s.acc(1),
        s.acc(2),
        s.dev[0],
        s.dev[1],
        s.dev[2]
    )
}

pub struct QueryResult {
    pub wfa: Wfa,
    pub svals: Vec<f64>,
    pub np: usize,
    pub ns: usize,
    pub n_hankel: usize,
    pub n_queries: usize,
    pub maxlen: usize,
    pub secs: f64,
    pub basis: Basis,
}

/// Query model: closure basis, then sampling-based equivalence checks on strings of
/// length <= 16 (counterexample suffixes are added to the column basis).
pub fn learn_query(dfa: &Dfa, seed: u64) -> QueryResult {
    let t0 = Instant::now();
    let mut or = Oracle::new(dfa.ncls, |w: &[u8]| dfa.label(w));
    let mut extras: Vec<Vec<u8>> = vec![];
    let mut rng = Rng::new(seed ^ 0x51);
    let mut last = None;
    let mut hmax = 0;
    for _round in 0..12 {
        let basis = closure_basis(dfa.nsym, dfa.ncls, &mut |w| or.onehot(w), &extras, 700);
        let hk = build_hankel(&basis.prefixes, &basis.suffixes, dfa.nsym, dfa.ncls, &mut |w| {
            or.onehot(w)
        });
        let (wfa, svals, _) = spectral(&hk, &Rank::Tol(1e-7));
        let mut hset: std::collections::HashSet<Vec<u8>> = Default::default();
        for p in &basis.prefixes {
            for s in &basis.suffixes {
                let mut w = p.clone();
                w.extend_from_slice(s);
                hset.insert(w);
                for x in 0..dfa.nsym {
                    let mut w = p.clone();
                    w.push(x as u8);
                    w.extend_from_slice(s);
                    hset.insert(w);
                }
            }
        }
        let mut cex = None;
        let n_eq: usize = std::env::var("EQ").ok().and_then(|s| s.parse().ok()).unwrap_or(1000);
        for _ in 0..n_eq {
            // per-string skewed symbol weights (no knowledge of the automaton)
            let len = 1 + rng.below(20);
            let wt: Vec<f64> = (0..dfa.nsym).map(|_| rng.unit().powi(3) + 0.02).collect();
            let tot: f64 = wt.iter().sum();
            let w: Vec<u8> = (0..len)
                .map(|_| {
                    let mut u = rng.unit() * tot;
                    let mut x = 0;
                    while x + 1 < dfa.nsym && u > wt[x] {
                        u -= wt[x];
                        x += 1;
                    }
                    x as u8
                })
                .collect();
            let truth = or.onehot(&w);
            if argmax(&wfa.eval(&w)) != argmax(&truth) {
                cex = Some(w);
                break;
            }
        }
        hmax = hset.iter().map(|w| w.len()).max().unwrap_or(0);
        last = Some((wfa, svals, basis, hset.len()));
        match cex {
            None => break,
            Some(w) => {
                for i in 0..w.len() {
                    let s = w[i..].to_vec();
                    if !extras.contains(&s) {
                        extras.push(s);
                    }
                }
            }
        }
    }
    let (wfa, svals, basis, n_hankel) = last.unwrap();
    QueryResult {
        wfa,
        svals,
        np: basis.prefixes.len(),
        ns: basis.suffixes.len(),
        n_hankel,
        n_queries: or.memo.len(),
        maxlen: hmax,
        secs: t0.elapsed().as_secs_f64(),
        basis,
    }
}

fn key(w: &[u8], nsym: usize) -> u64 {
    let b = nsym as u64 + 1;
    w.iter().fold(0u64, |k, &x| k * b + x as u64 + 1)
}

/// N random strings (length uniform 1..=maxlen, symbols uniform) with the label of every prefix.
pub fn random_dataset(dfa: &Dfa, n: usize, maxlen: usize, rng: &mut Rng) -> HashMap<u64, u16> {
    let mut m = HashMap::new();
    m.insert(0, dfa.out[0]);
    let b = dfa.nsym as u64 + 1;
    for _ in 0..n {
        let len = 1 + rng.below(maxlen);
        let (mut s, mut k) = (0usize, 0u64);
        for _ in 0..len {
            let x = rng.below(dfa.nsym);
            s = dfa.step(s, x as u8);
            k = k * b + x as u64 + 1;
            m.insert(k, dfa.out[s]);
        }
    }
    m
}

/// Complete-block estimator: all strings up to lp as prefixes and up to ls as suffixes,
/// requires every string of length <= lp + ls + 1 to be in the sample.
pub fn learn_block(dfa: &Dfa, data: &HashMap<u64, u16>, maxlen: usize) -> Option<(Wfa, usize, usize, usize)> {
    let mut cnt = vec![0u64; maxlen + 2];
    let b = dfa.nsym as u64 + 1;
    for &k in data.keys() {
        let mut l = 0;
        let mut kk = k;
        while kk > 0 {
            kk /= b;
            l += 1;
        }
        cnt[l] += 1;
    }
    let mut t = 0;
    while t + 1 <= maxlen && cnt[t + 1] == (dfa.nsym as u64).pow(t as u32 + 1) {
        t += 1;
    }
    if t < 1 {
        return None;
    }
    let size = |l: usize| (0..=l).map(|i| dfa.nsym.pow(i as u32)).sum::<usize>();
    let ncls = dfa.ncls;
    // every split lp + ls + 1 <= t; keep the one with the largest Hankel rank
    // (chosen on the training sample only; ties go to the shorter prefix set)
    let mut best: Option<(Wfa, usize, usize)> = None;
    for lp in 0..t {
        let mut ls = t - 1 - lp;
        if size(lp) > 400 {
            break;
        }
        while size(ls) * ncls > 400 && ls > 0 {
            ls -= 1;
        }
        let p = all_strings(dfa.nsym, lp);
        let s = all_strings(dfa.nsym, ls);
        let hk = build_hankel(&p, &s, dfa.nsym, ncls, &mut |w| {
            let mut v = vec![0.0; ncls];
            v[data[&key(w, dfa.nsym)] as usize] = 1.0;
            v
        });
        let (wfa, _s, _) = spectral(&hk, &Rank::Tol(1e-7));
        if best.as_ref().map(|b| wfa.k > b.0.k).unwrap_or(true) {
            best = Some((wfa, lp, ls));
        }
    }
    let (wfa, lp, ls) = best?;
    Some((wfa, lp, ls, t))
}

/// Regression form with the empty suffix only: state feature = one-hot label, one least-squares
/// problem per symbol over every observed (prefix, prefix + symbol) pair.
pub fn learn_regress(dfa: &Dfa, n: usize, maxlen: usize, rng: &mut Rng) -> Wfa {
    let c = dfa.ncls;
    let mut cnt = vec![Mat::zeros(c, c); dfa.nsym];
    for _ in 0..n {
        let len = 1 + rng.below(maxlen);
        let mut s = 0usize;
        for _ in 0..len {
            let x = rng.below(dfa.nsym);
            let t = dfa.step(s, x as u8);
            cnt[x].d[dfa.out[s] as usize * c + dfa.out[t] as usize] += 1.0;
            s = t;
        }
    }
    for m in cnt.iter_mut() {
        for i in 0..c {
            let tot: f64 = m.row(i).iter().sum();
            if tot > 0.0 {
                m.row_mut(i).iter_mut().for_each(|x| *x /= tot);
            }
        }
    }
    let mut alpha = vec![0.0; c];
    alpha[dfa.out[0] as usize] = 1.0;
    Wfa { k: c, ncls: c, alpha, ops: cnt, beta: Mat::eye(c) }
}

pub fn run(args: &[String]) {
    let out_dir = "/tmp/opencode/threads3/spectral";
    let tasks: Vec<String> = if args.is_empty() {
        "z5 z5z z12 z12z s3 s3e s5 s5e s5s a5 a5s ff m5r m5rz casc cascz dyck4 dyck8 rand4 rand8 rand16 rand32"
            .split(' ')
            .map(String::from)
            .collect()
    } else {
        args.to_vec()
    };
    let n_seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let n_test: usize = std::env::var("NTEST").ok().and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(format!("{out_dir}/spectral_exact.jsonl"))
        .unwrap();
    println!("== query model (closure basis) ==");
    println!("task | states | rank | |P| x |S| | Hankel strings (max len) | acc 64/1024/16384 + dev (plain) | extracted DFA | seeds exact | learn s");
    for t in &tasks {
        let mut agg = Score::default();
        let mut agg_dfa = Score::default();
        let mut agg_or = Score::default();
        let (mut exact, mut exact_dfa) = (0, 0);
        let mut info = String::new();
        let mut secs = 0.0;
        let mut ranks = vec![];
        let mut nstr = vec![];
        for seed in 0..n_seeds {
            let dfa = by_name(t, seed);
            let q = learn_query(&dfa, seed);
            let tests = test_set(&dfa, n_test, 16384, seed);
            let mut sc = Score::default();
            let mut scd = Score::default();
            let mut sco = Score::default();
            let ex = extract_dfa(&q.wfa, 0.4, 4000);
            let orth = if dfa.is_group { orthogonalize(&q.wfa, 300) } else { None };
            for (xs, ys) in &tests {
                score_wfa(&q.wfa, xs, ys, Cure::None, &mut sc);
                if let Some(e) = &ex {
                    score_dfa(e, xs, ys, &mut scd);
                }
                if let Some(o) = &orth {
                    score_wfa(o, xs, ys, Cure::None, &mut sco);
                }
            }
            exact += sc.exact() as u32;
            exact_dfa += (ex.is_some() && scd.exact()) as u32;
            agg.add(&sc);
            agg_dfa.add(&scd);
            agg_or.add(&sco);
            secs += q.secs;
            ranks.push(q.wfa.k);
            nstr.push(q.n_hankel);
            info = format!(
                "{} | {} | {} | {}x{} | {} ({}) ",
                dfa.name,
                dfa.minimal_states(),
                q.wfa.k,
                q.np,
                q.ns,
                q.n_hankel,
                q.maxlen
            );
            writeln!(
                log,
                "{{\"mode\":\"query\",\"task\":\"{}\",\"seed\":{},\"states\":{},\"rank\":{},\"np\":{},\"ns\":{},\"n_hankel\":{},\"n_queries\":{},\"maxlen\":{},\"acc\":[{},{},{}],\"dev\":[{:e},{:e},{:e}],\"dfa_states\":{},\"dfa_exact\":{},\"ortho_acc\":[{},{},{}],\"secs\":{}}}",
                dfa.name, seed, dfa.minimal_states(), q.wfa.k, q.np, q.ns, q.n_hankel, q.n_queries, q.maxlen,
                sc.acc(0), sc.acc(1), sc.acc(2), sc.dev[0], sc.dev[1], sc.dev[2],
                ex.as_ref().map(|e| e.n as i64).unwrap_or(-1), ex.is_some() && scd.exact(),
                sco.acc(0), sco.acc(1), sco.acc(2), q.secs
            )
            .unwrap();
        }
        println!(
            "{info}| rank {:?} strings {:?} | {} | dfa {:.4}/{:.4}/{:.4} | ortho {:.4}/{:.4}/{:.4} | plain {}/{} dfa {}/{} | {:.3}",
            ranks, nstr,
            fmt_score(&agg),
            agg_dfa.acc(0), agg_dfa.acc(1), agg_dfa.acc(2),
            agg_or.acc(0), agg_or.acc(1), agg_or.acc(2),
            exact, n_seeds, exact_dfa, n_seeds,
            secs / n_seeds as f64
        );
    }
    println!("== random-sample model (strings of length 1..16, uniform symbols, labels at every prefix) ==");
    println!("task | estimator | N strings | seeds exact | basis | acc 64/1024/16384 | learn s");
    let grid = [30usize, 100, 300, 1000, 3000, 10000, 30000, 100000, 300000];
    for t in &tasks {
        for est in ["block", "regress"] {
            let d0 = by_name(t, 0);
            if est == "regress" && d0.ncls != d0.minimal_states() {
                continue;
            }
            for &n in &grid {
                let mut agg = Score::default();
                let mut exact = 0;
                let mut info = String::new();
                let mut secs = 0.0;
                for seed in 0..n_seeds {
                    let dfa = by_name(t, seed);
                    let mut rng = Rng::new(seed * 1000 + 17);
                    let t0 = Instant::now();
                    let wfa = if est == "block" {
                        let data = random_dataset(&dfa, n, 16, &mut rng);
                        match learn_block(&dfa, &data, 16) {
                            Some((w, lp, ls, tt)) => {
                                info = format!("covered<={tt} P<={lp} S<={ls} rank {}", w.k);
                                w
                            }
                            None => continue,
                        }
                    } else {
                        info = "S={empty}, one-hot label".into();
                        learn_regress(&dfa, n, 16, &mut rng)
                    };
                    secs += t0.elapsed().as_secs_f64();
                    let tests = test_set(&dfa, 5, 16384, seed);
                    let mut sc = Score::default();
                    for (xs, ys) in &tests {
                        score_wfa(&wfa, xs, ys, Cure::None, &mut sc);
                    }
                    exact += sc.exact() as u32;
                    agg.add(&sc);
                    writeln!(
                        log,
                        "{{\"mode\":\"random-{est}\",\"task\":\"{}\",\"seed\":{},\"n\":{},\"rank\":{},\"acc\":[{},{},{}],\"info\":\"{}\"}}",
                        dfa.name, seed, n, wfa.k, sc.acc(0), sc.acc(1), sc.acc(2), info
                    )
                    .unwrap();
                }
                println!(
                    "{} | {est} | {n} | {exact}/{n_seeds} | {info} | {:.4}/{:.4}/{:.4} | {:.3}",
                    d0.name,
                    agg.acc(0),
                    agg.acc(1),
                    agg.acc(2),
                    secs / n_seeds as f64
                );
                if exact as u64 == n_seeds {
                    break;
                }
            }
        }
    }
}
