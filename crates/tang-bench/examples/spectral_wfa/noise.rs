//! Label noise / finite samples: Hankel entries are means of n noisy labels per string.
use crate::exact::{learn_query, test_set};
use crate::la::Rng;
use crate::tasks::by_name;
use crate::wfa::*;
use std::collections::HashMap;
use std::io::Write;

pub fn run(args: &[String]) {
    let tasks: Vec<String> = if args.is_empty() {
        "ff m5r m5rz casc z5 s3 s5e s5s dyck4 rand8".split(' ').map(String::from).collect()
    } else {
        args.to_vec()
    };
    let n_seeds: u64 = std::env::var("SEEDS").ok().and_then(|s| s.parse().ok()).unwrap_or(5);
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/opencode/threads3/spectral/spectral_noise.jsonl")
        .unwrap();
    println!("accuracy = mean over {n_seeds} seeds of per-position accuracy in (0,64] / (64,1024] / (1024,16384]; 5 test strings of 16,384 per seed");
    println!("task | eps | n per string | basis | true k | gap-picked k (seeds) | s_k/s_1, s_k+1/s_1 | plain | renorm | extracted DFA (ok seeds) | orthogonal projection");
    for t in &tasks {
        for &eps in &[0.0, 0.01, 0.05] {
            for &reps in &[1usize, 10, 100, 1000] {
                if eps == 0.0 && reps > 1 {
                    continue;
                }
                let mut acc = [[0.0f64; 3]; 4];
                let mut cnt = [0usize; 4];
                let mut picked = vec![];
                let (mut r1, mut r2) = (0.0, 0.0);
                let mut info = String::new();
                for seed in 0..n_seeds {
                    let dfa = by_name(t, seed);
                    let q = learn_query(&dfa, seed);
                    let k = q.wfa.k;
                    // redundant basis: all strings up to lp / ls, smallest reaching rank k
                    let (mut lp, mut ls) = (0usize, 0usize);
                    let (p, s) = loop {
                        let p = all_strings(dfa.nsym, lp);
                        let s = all_strings(dfa.nsym, ls);
                        let hk = build_hankel(&p, &s, dfa.nsym, dfa.ncls, &mut |w| {
                            let mut v = vec![0.0; dfa.ncls];
                            v[dfa.label(w) as usize] = 1.0;
                            v
                        });
                        let (w, _, _) = spectral(&hk, &Rank::Tol(1e-7));
                        if w.k >= k || p.len() > 500 {
                            break (p, s);
                        }
                        if lp <= ls + 1 {
                            lp += 1
                        } else {
                            ls += 1
                        }
                    };
                    info = format!("P<={lp} ({}) S<={ls} ({})", p.len(), s.len());
                    let mut rng = Rng::new(seed * 31 + 5);
                    let mut memo: HashMap<Vec<u8>, Vec<f64>> = HashMap::new();
                    let c = dfa.ncls;
                    let hk = build_hankel(&p, &s, dfa.nsym, c, &mut |w| {
                        if let Some(v) = memo.get(w) {
                            return v.clone();
                        }
                        let y = dfa.label(w) as usize;
                        let mut v = vec![0.0; c];
                        for _ in 0..reps {
                            let mut l = y;
                            if rng.unit() < eps {
                                l = (y + 1 + rng.below(c - 1)) % c;
                            }
                            v[l] += 1.0 / reps as f64;
                        }
                        memo.insert(w.to_vec(), v.clone());
                        v
                    });
                    let (_, sv, _) = spectral(&hk, &Rank::Fixed(1));
                    picked.push(pick_rank(&sv, &Rank::Gap(sv.len().min(3 * k + 3))));
                    r1 += sv[k - 1] / sv[0];
                    r2 += if sv.len() > k { sv[k] / sv[0] } else { 0.0 };
                    let (wfa, _, _) = spectral(&hk, &Rank::Fixed(k));
                    let tests = test_set(&dfa, 5, 16384, seed);
                    let ex = extract_dfa(&wfa, 0.4, 2000);
                    let orth = if dfa.is_group { orthogonalize(&wfa, 300) } else { None };
                    let mut sc = vec![Score::default(); 4];
                    for (xs, ys) in &tests {
                        score_wfa(&wfa, xs, ys, Cure::None, &mut sc[0]);
                        score_wfa(&wfa, xs, ys, Cure::Renorm, &mut sc[1]);
                        if let Some(e) = &ex {
                            score_dfa(e, xs, ys, &mut sc[2]);
                        }
                        if let Some(o) = &orth {
                            score_wfa(o, xs, ys, Cure::Renorm, &mut sc[3]);
                        }
                    }
                    for m in 0..4 {
                        if sc[m].tot[0] > 0 {
                            cnt[m] += 1;
                            for i in 0..3 {
                                acc[m][i] += sc[m].acc(i);
                            }
                        }
                    }
                    writeln!(
                        log,
                        "{{\"task\":\"{}\",\"seed\":{},\"eps\":{},\"reps\":{},\"k\":{},\"gap_k\":{},\"sv\":{:?},\"plain\":[{},{},{}],\"renorm\":[{},{},{}],\"dfa_states\":{},\"dfa\":[{},{},{}],\"ortho\":[{},{},{}]}}",
                        dfa.name, seed, eps, reps, k, picked.last().unwrap(),
                        &sv[..sv.len().min(k + 4)],
                        sc[0].acc(0), sc[0].acc(1), sc[0].acc(2),
                        sc[1].acc(0), sc[1].acc(1), sc[1].acc(2),
                        ex.as_ref().map(|e| e.n as i64).unwrap_or(-1),
                        sc[2].acc(0), sc[2].acc(1), sc[2].acc(2),
                        sc[3].acc(0), sc[3].acc(1), sc[3].acc(2)
                    )
                    .unwrap();
                    if seed + 1 == n_seeds {
                        let f = |m: usize| {
                            if cnt[m] == 0 {
                                return "-".to_string();
                            }
                            let n = cnt[m] as f64;
                            format!("{:.3}/{:.3}/{:.3}", acc[m][0] / n, acc[m][1] / n, acc[m][2] / n)
                        };
                        println!(
                            "{} | {eps} | {reps} | {info} | {k} | {:?} | {:.3}, {:.3} | {} | {} | {} ({}/{n_seeds}) | {}",
                            dfa.name,
                            picked,
                            r1 / n_seeds as f64,
                            r2 / n_seeds as f64,
                            f(0),
                            f(1),
                            f(2),
                            cnt[2],
                            f(3)
                        );
                    }
                }
            }
        }
    }
}
