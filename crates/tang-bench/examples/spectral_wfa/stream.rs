//! One observation at a time.
//!  A. Hankel entries updated per labelled string, thin SVD tracked by Brand's rank-one
//!     update, operators refreshed from the tracked factors; regime shift mid-stream.
//!  B. No SVD: recursive least squares (Sherman-Morrison) per symbol in Hankel-row feature
//!     space, with innovation-based shift detection (CUSUM, constants as in Loon's Plastic
//!     cells) and archive / recall of regimes.
use crate::exact::test_set;
use crate::la::{svd, Mat, Rng};
use crate::tasks::{Dfa};
use crate::wfa::*;
use std::collections::HashMap;
use std::time::Instant;

fn brand(u: &mut Mat, d: &mut [f64], v: &mut Mat, row: usize, b: &[(usize, f64)]) {
    let r = d.len();
    let (m_rows, n_rows) = (u.r, v.r);
    let m: Vec<f64> = u.row(row).to_vec();
    let mut p = vec![0.0; m_rows];
    for i in 0..m_rows {
        let ui = u.row(i);
        let mut acc = 0.0;
        for j in 0..r {
            acc += ui[j] * m[j];
        }
        p[i] = -acc;
    }
    p[row] += 1.0;
    let ra = p.iter().map(|x| x * x).sum::<f64>().sqrt();
    let mut n = vec![0.0; r];
    for &(c, val) in b {
        let vc = v.row(c);
        for j in 0..r {
            n[j] += val * vc[j];
        }
    }
    let mut q = vec![0.0; n_rows];
    for i in 0..n_rows {
        let vi = v.row(i);
        let mut acc = 0.0;
        for j in 0..r {
            acc += vi[j] * n[j];
        }
        q[i] = -acc;
    }
    for &(c, val) in b {
        q[c] += val;
    }
    let rb = q.iter().map(|x| x * x).sum::<f64>().sqrt();
    let (ia, ib) = (if ra > 1e-12 { 1.0 / ra } else { 0.0 }, if rb > 1e-12 { 1.0 / rb } else { 0.0 });
    let mut k = Mat::zeros(r + 1, r + 1);
    for i in 0..r {
        k.d[i * (r + 1) + i] = d[i];
    }
    for i in 0..=r {
        let mi = if i < r { m[i] } else { ra };
        for j in 0..=r {
            let nj = if j < r { n[j] } else { rb };
            k.d[i * (r + 1) + j] += mi * nj;
        }
    }
    let (uk, sk, vk) = svd(&k);
    let mut tmp = vec![0.0; r];
    for i in 0..m_rows {
        let ui = u.row(i);
        let pe = p[i] * ia;
        for j in 0..r {
            let mut acc = pe * uk.at(r, j);
            for l in 0..r {
                acc += ui[l] * uk.at(l, j);
            }
            tmp[j] = acc;
        }
        u.row_mut(i).copy_from_slice(&tmp);
    }
    for i in 0..n_rows {
        let vi = v.row(i);
        let qe = q[i] * ib;
        for j in 0..r {
            let mut acc = qe * vk.at(r, j);
            for l in 0..r {
                acc += vi[l] * vk.at(l, j);
            }
            tmp[j] = acc;
        }
        v.row_mut(i).copy_from_slice(&tmp);
    }
    d.copy_from_slice(&sk[..r]);
}

fn truncated(h: &Mat, r: usize) -> (Mat, Vec<f64>, Mat) {
    let (u, s, v) = svd(h);
    let mut uo = Mat::zeros(h.r, r);
    let mut vo = Mat::zeros(h.c, r);
    for i in 0..h.r {
        for j in 0..r.min(s.len()) {
            uo.d[i * r + j] = u.at(i, j);
        }
    }
    for i in 0..h.c {
        for j in 0..r.min(s.len()) {
            vo.d[i * r + j] = v.at(i, j);
        }
    }
    let mut d = vec![0.0; r];
    for j in 0..r.min(s.len()) {
        d[j] = s[j];
    }
    (uo, d, vo)
}

fn ops_from(u: &Mat, d: &[f64], v: &Mat, hk: &Hankel, k: usize) -> Wfa {
    let (np, nc) = (hk.h.r, hk.h.c);
    let mut vk = Mat::zeros(nc, k);
    for i in 0..nc {
        vk.row_mut(i).copy_from_slice(&v.row(i)[..k]);
    }
    let mut left = Mat::zeros(k, np);
    for j in 0..k {
        for i in 0..np {
            left.d[j * np + i] = u.at(i, j) / d[j];
        }
    }
    let ops = hk.hs.iter().map(|hx| left.mul(&hx.mul(&vk))).collect();
    let hv = hk.h.mul(&vk);
    let mut hl = Mat::zeros(np, hk.ncls);
    for i in 0..np {
        hl.row_mut(i).copy_from_slice(&hk.h.row(i)[..hk.ncls]);
    }
    Wfa { k, ncls: hk.ncls, alpha: hv.row(0).to_vec(), ops, beta: left.mul(&hl) }
}

fn acc_on(w: &Wfa, tests: &[(Vec<u8>, Vec<u16>)]) -> (f64, f64) {
    let mut sc = Score::default();
    let mut sd = Score::default();
    let ex = extract_dfa(w, 0.4, 500);
    for (xs, ys) in tests {
        score_wfa(w, xs, ys, Cure::Renorm, &mut sc);
        if let Some(e) = &ex {
            score_dfa(e, xs, ys, &mut sd);
        }
    }
    let tot = |s: &Score| {
        let t: u64 = s.tot.iter().sum();
        if t == 0 {
            f64::NAN
        } else {
            s.ok.iter().sum::<u64>() as f64 / t as f64
        }
    };
    (tot(&sc), tot(&sd))
}

/// rank = position of the largest singular-value gap, skipping the first one (the first
/// singular vector is the mean of the one-hot rows and always stands apart)
fn gap_rank(d: &[f64]) -> usize {
    let mut best = (0.0, 2);
    for i in 1..d.len() - 2 {
        let g = d[i] / d[i + 1].max(1e-300);
        if g > best.0 {
            best = (g, i + 1);
        }
    }
    best.1
}

fn regimes() -> Vec<Dfa> {
    vec![crate::tasks::counter_reset(3, true), crate::tasks::cascade(3, true)]
}

fn part_a(seed: u64, eps: f64, resync: bool, verbose: bool) -> (f64, f64, f64, f64, usize, f64) {
    let regimes: Vec<Dfa> = regimes();
    let (nsym, c) = (3usize, 3usize);
    let (lp, ls) = (4usize, 2usize);
    let p = all_strings(nsym, lp);
    let s = all_strings(nsym, ls);
    // string -> affected blocks (block 0 = H, 1 + x = H_x; row; suffix index)
    let mut idx: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut strings: Vec<Vec<u8>> = vec![];
    let mut touch: Vec<Vec<(usize, usize, usize)>> = vec![];
    for (i, px) in p.iter().enumerate() {
        for (j, sx) in s.iter().enumerate() {
            for blk in 0..=nsym {
                let mut w = px.clone();
                if blk > 0 {
                    w.push(blk as u8 - 1);
                }
                w.extend_from_slice(sx);
                let id = *idx.entry(w.clone()).or_insert_with(|| {
                    strings.push(w);
                    touch.push(vec![]);
                    strings.len() - 1
                });
                touch[id].push((blk, i, j));
            }
        }
    }
    let mut rng = Rng::new(seed * 77 + 3);
    let r = 16usize;
    // warm start: one noisy label per string from regime 0
    let noisy = |d: &Dfa, w: &[u8], rng: &mut Rng| -> usize {
        let y = d.label(w) as usize;
        if rng.unit() < eps {
            (y + 1 + rng.below(c - 1)) % c
        } else {
            y
        }
    };
    let mut est: Vec<Vec<f64>> = strings
        .iter()
        .map(|w| {
            let mut v = vec![0.0; c];
            v[noisy(&regimes[0], w, &mut rng)] = 1.0;
            v
        })
        .collect();
    let mut hk = build_hankel(&p, &s, nsym, c, &mut |w| est[idx[w]].clone());
    let (mut u, mut d, mut v) = truncated(&hk.h, r);
    let tests: Vec<_> = regimes.iter().map(|d| test_set(d, 10, 1024, seed)).collect();
    let (t1, t2) = (20_000usize, 80_000usize);
    let eta = 0.5;
    let mut k_now = gap_rank(&d);
    let mut wfa = ops_from(&u, &d, &v, &hk, k_now);
    let mut upd_ns = 0u128;
    let mut n_upd = 0u64;
    let mut refresh_ns = 0u128;
    let mut n_refresh = 0u64;
    let mut resyncs = 0usize;
    let mut resyncs_pre = 0usize;
    let mut cusum = 0.0f64;
    let mut alarm_at: Option<usize> = None;
    let mut err_ema = eps;
    let (mut acc_before, mut acc_after, mut worst_track) = (0.0, 0.0, 0.0f64);
    let mut recovered_at = f64::NAN;
    let mut base_rel = f64::NAN;
    if verbose {
        for (ri, dfa) in regimes.iter().enumerate() {
            let hx = build_hankel(&p, &s, nsym, c, &mut |w| {
                let mut v = vec![0.0; c];
                v[dfa.label(w) as usize] = 1.0;
                v
            });
            let (w, _, _) = spectral(&hx, &Rank::Tol(1e-7));
            println!("  regime {ri}: {} ({} states), noise-free Hankel rank on this basis = {}", dfa.name, dfa.minimal_states(), w.k);
        }
        println!("  obs | regime | k | s_k+1/s_1 (tracked) | |UDV^T-H|/|H| | model err ema | cusum | acc@1024 plain / extracted DFA");
    }
    for t in 0..t2 {
        let reg = (t >= t1) as usize;
        let id = rng.below(strings.len());
        let y = noisy(&regimes[reg], &strings[id], &mut rng);
        // innovation against the current model (before learning from it)
        let pred = argmax(&wfa.eval(&strings[id]));
        let miss = (pred != y) as u8 as f64;
        err_ema = 0.995 * err_ema + 0.005 * miss;
        cusum = (cusum + miss - (eps + 0.05)).max(0.0);
        if t < 1000 {
            cusum = 0.0; // warm-up
        }
        if cusum > 12.0 && alarm_at.is_none() && t >= t1 {
            alarm_at = Some(t - t1);
        }
        if cusum > 12.0 && t < t1 {
            alarm_at = Some(usize::MAX); // false alarm before the shift
        }
        let t0 = Instant::now();
        let mut delta = vec![0.0; c];
        for cc in 0..c {
            let target = (cc == y) as u8 as f64;
            delta[cc] = eta * (target - est[id][cc]);
            est[id][cc] += delta[cc];
        }
        for &(blk, i, j) in &touch[id] {
            if blk == 0 {
                let b: Vec<(usize, f64)> = (0..c).map(|cc| (j * c + cc, delta[cc])).collect();
                for &(col, dv) in &b {
                    hk.h.d[i * hk.h.c + col] += dv;
                }
                brand(&mut u, &mut d, &mut v, i, &b);
            } else {
                let m = &mut hk.hs[blk - 1];
                for cc in 0..c {
                    m.d[i * m.c + j * c + cc] += delta[cc];
                }
            }
        }
        upd_ns += t0.elapsed().as_nanos();
        n_upd += 1;
        if (t + 1) % 500 == 0 {
            let t0 = Instant::now();
            // tracked factorisation vs the true matrix
            let mut ud = u.clone();
            for i in 0..ud.r {
                for j in 0..r {
                    ud.d[i * r + j] *= d[j];
                }
            }
            let rel = ud.mul(&v.t()).sub(&hk.h).fro() / hk.h.fro();
            // error of the best rank-r approximation is the floor; resync when far above it
            if base_rel.is_nan() {
                base_rel = rel;
            }
            if resync && rel > (1.5 * base_rel).max(0.02) {
                if t < t1 {
                    resyncs_pre += 1;
                }
                let (a, b2, c2) = truncated(&hk.h, r);
                u = a;
                d = b2;
                v = c2;
                resyncs += 1;
            }
            worst_track = worst_track.max(rel);
            k_now = gap_rank(&d);
            wfa = ops_from(&u, &d, &v, &hk, k_now);
            refresh_ns += t0.elapsed().as_nanos();
            n_refresh += 1;
            if (t + 1) % 2500 == 0 {
                let (ap, ad) = acc_on(&wfa, &tests[reg]);
                if t + 1 == t1 {
                    acc_before = ad;
                }
                if t + 1 == t2 {
                    acc_after = ad;
                }
                if reg == 1 && recovered_at.is_nan() && ad == 1.0 {
                    recovered_at = (t + 1 - t1) as f64;
                }
                if verbose {
                    println!(
                        "  {:6} | {reg} | {k_now} | {:.4} | {:.3} | {:.3} | {:.1} | {:.4} / {:.4}",
                        t + 1,
                        d[k_now.min(r - 1)] / d[0],
                        rel,
                        err_ema,
                        cusum,
                        ap,
                        ad
                    );
                }
            }
        }
    }
    if verbose {
        println!(
            "  Hankel {}x{} ({} distinct strings), rank cap {r}; {:.1} us per observation (entry update + Brand), {:.2} ms per operator refresh; resyncs {resyncs}",
            hk.h.r, hk.h.c, strings.len(),
            upd_ns as f64 / n_upd as f64 / 1e3,
            refresh_ns as f64 / n_refresh as f64 / 1e6
        );
    }
    let delay = match alarm_at {
        Some(usize::MAX) => -1.0,
        Some(x) => x as f64,
        None => f64::NAN,
    };
    (acc_before, acc_after, delay, recovered_at, resyncs * 1000 + resyncs_pre, upd_ns as f64 / n_upd as f64 / 1e3)
}

// ------------------------------- part B ------------------------------------------------

#[derive(Clone)]
struct Cell {
    w: Vec<Mat>, // per symbol d x d, row convention: phi(p) W = phi(p x)
    p: Vec<Mat>,
    alpha: Vec<f64>,
    alpha_n: f64,
    n: u64,
    ss: f64,
    cusum: f64,
}
impl Cell {
    fn new(nsym: usize, d: usize, reg: f64) -> Self {
        let mut p0 = Mat::zeros(d, d);
        for i in 0..d {
            p0.d[i * d + i] = 1.0 / reg;
        }
        Cell {
            w: vec![Mat::zeros(d, d); nsym],
            p: vec![p0; nsym],
            alpha: vec![0.0; d],
            alpha_n: 0.0,
            n: 0,
            ss: 0.0,
            cusum: 0.0,
        }
    }
    fn settled(&self) -> bool {
        self.n > 8 * self.alpha.len() as u64
    }
    fn sigma2(&self) -> f64 {
        let d = self.alpha.len() as u64;
        (self.ss / (self.n.saturating_sub(4 * d).max(1)) as f64).max(1e-4)
    }
    /// (squared innovation per output, normalised by 1 + leverage; leverage u^T P u)
    fn innovation(&self, x: usize, u: &[f64], y: &[f64]) -> (f64, f64) {
        let d = u.len();
        let mut pu = vec![0.0; d];
        self.p[x].vecmul(u, &mut pu);
        let nu: f64 = pu.iter().zip(u).map(|(a, b)| a * b).sum::<f64>().max(0.0);
        let mut pred = vec![0.0; d];
        self.w[x].vecmul(u, &mut pred);
        let e2: f64 = pred.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum();
        (e2 / (1.0 + nu) / d as f64, nu)
    }
    /// Recursive least squares; with z != u it is the recursive instrumental-variable form
    /// (z = a second, independently noisy copy of the regressor u).
    fn learn(&mut self, x: usize, u: &[f64], z: &[f64], y: &[f64]) {
        let d = u.len();
        let pm = &mut self.p[x];
        let mut pz = vec![0.0; d]; // P z
        for i in 0..d {
            let pr = pm.row(i);
            let mut acc = 0.0;
            for j in 0..d {
                acc += pr[j] * z[j];
            }
            pz[i] = acc;
        }
        let mut up = vec![0.0; d]; // u^T P
        pm.vecmul(u, &mut up);
        let den = 1.0 + u.iter().zip(&pz).map(|(a, b)| a * b).sum::<f64>();
        if den < 0.2 {
            return;
        }
        let mut pred = vec![0.0; d];
        self.w[x].vecmul(u, &mut pred);
        let w = &mut self.w[x];
        for i in 0..d {
            let g = pz[i] / den;
            if g == 0.0 {
                continue;
            }
            let wr = w.row_mut(i);
            for j in 0..d {
                wr[j] += g * (y[j] - pred[j]);
            }
            let pr = pm.row_mut(i);
            for j in 0..d {
                pr[j] -= g * up[j];
            }
        }
    }
    fn wfa(&self, c: usize) -> Wfa {
        let d = self.alpha.len();
        let mut beta = Mat::zeros(d, c);
        for i in 0..c {
            beta.d[i * c + i] = 1.0;
        }
        Wfa { k: d, ncls: c, alpha: self.alpha.clone(), ops: self.w.clone(), beta }
    }
}

struct BOut {
    delays: Vec<f64>,
    accs: Vec<f64>,
    cells: usize,
    recalled: bool,
    us: f64,
}

fn part_b(seed: u64, eps: f64, iv: bool, verbose: bool) -> BOut {
    let regimes: Vec<Dfa> = regimes();
    let schedule = [(0usize, 20_000usize), (1, 20_000), (0, 10_000)];
    let (nsym, c) = (3usize, 3usize);
    let s = all_strings(nsym, 2);
    let d = s.len() * c;
    let mut rng = Rng::new(seed * 91 + 7);
    let feat = |dfa: &Dfa, p: &[u8], rng: &mut Rng| -> Vec<f64> {
        let mut f = vec![0.0; d];
        let st = dfa.run(p);
        for (j, sx) in s.iter().enumerate() {
            let mut q = st;
            for &x in sx {
                q = dfa.step(q, x);
            }
            let mut y = dfa.out[q] as usize;
            if rng.unit() < eps {
                y = (y + 1 + rng.below(c - 1)) % c;
            }
            f[j * c + y] = 1.0;
        }
        f
    };
    let tests: Vec<_> = regimes.iter().map(|d| test_set(d, 10, 1024, seed)).collect();
    let mut cells = vec![Cell::new(nsym, d, 1e-3)];
    let mut active = 0usize;
    // samples collected after an alarm, before deciding recall vs fork
    let mut probation: Option<Vec<(usize, Vec<f64>, Vec<f64>, Vec<f64>, bool)>> = None;
    let (slack, alarm) = (3.0, 25.0); // as in loon plastic.rs
    let mut upd_ns = 0u128;
    let mut n_upd = 0u64;
    let mut t = 0usize;
    let mut delays = vec![];
    let mut accs = vec![];
    let mut recalled = false;
    if verbose {
        println!("  obs | regime | active cell / cells | sigma^2 | cusum | acc@1024 plain / extracted DFA");
    }
    for (seg, &(reg, len)) in schedule.iter().enumerate() {
        let start = t;
        let mut detected = seg == 0;
        for _ in 0..len {
            let dfa = &regimes[reg];
            let plen = rng.below(8);
            let p: Vec<u8> = (0..plen).map(|_| rng.below(nsym) as u8).collect();
            let x = rng.below(nsym);
            let u = feat(dfa, &p, &mut rng);
            let z = if iv { feat(dfa, &p, &mut rng) } else { u.clone() };
            let mut px = p.clone();
            px.push(x as u8);
            let y = feat(dfa, &px, &mut rng);
            let t0 = Instant::now();
            if let Some(buf) = probation.as_mut() {
                buf.push((x, u, z, y, plen == 0));
                if buf.len() >= 12 {
                    let buf = probation.take().unwrap();
                    let mut best = (f64::INFINITY, usize::MAX);
                    for (ci, cc) in cells.iter().enumerate() {
                        if ci == active || !cc.settled() {
                            continue;
                        }
                        let s2 = cc.sigma2();
                        let zm: f64 = buf
                            .iter()
                            .map(|(x, u, _, y, _)| {
                                let (zz, nu) = cc.innovation(*x, u, y);
                                zz / s2 + nu.min(10.0)
                            })
                            .sum::<f64>()
                            / buf.len() as f64;
                        if zm < best.0 {
                            best = (zm, ci);
                        }
                    }
                    if best.0 < slack {
                        active = best.1;
                        cells[active].cusum = 0.0;
                        recalled = true;
                    } else {
                        cells.push(Cell::new(nsym, d, 1e-3));
                        active = cells.len() - 1;
                    }
                    for (x, u, z, y, is_empty) in &buf {
                        let cell = &mut cells[active];
                        cell.learn(*x, u, z, y);
                        cell.n += 1;
                        if *is_empty {
                            cell.alpha_n += 1.0;
                            let a = 1.0 / cell.alpha_n;
                            for i in 0..d {
                                cell.alpha[i] += a * (u[i] - cell.alpha[i]);
                            }
                        }
                    }
                }
            } else {
                let cell = &mut cells[active];
                let (zz, nu) = cell.innovation(x, &u, &y);
                // contradiction (innovation where the cell has data) or, once settled, a row
                // outside everything seen so far (leverage = the Hankel residual of this row)
                let zn = if cell.settled() { zz / cell.sigma2() + nu.min(10.0) } else { 0.0 };
                cell.cusum = (cell.cusum + zn - slack).max(0.0);
                if cell.cusum > alarm {
                    cell.cusum = 0.0;
                    if !detected {
                        delays.push((t - start) as f64);
                        detected = true;
                    } else {
                        delays.push(-1.0); // false alarm
                    }
                    probation = Some(vec![(x, u, z, y, plen == 0)]);
                } else {
                    if cell.n > 4 * d as u64 {
                        cell.ss += zz;
                    }
                    cell.learn(x, &u, &z, &y);
                    cell.n += 1;
                    if plen == 0 {
                        cell.alpha_n += 1.0;
                        let a = 1.0 / cell.alpha_n;
                        for i in 0..d {
                            cell.alpha[i] += a * (u[i] - cell.alpha[i]);
                        }
                    }
                }
            }
            upd_ns += t0.elapsed().as_nanos();
            n_upd += 1;
            t += 1;
            let since = t - start;
            if [200usize, 500, 1000, 2000, 5000, 10000, 20000].contains(&since) && since <= len {
                let w = cells[active].wfa(c);
                let (ap, ad) = acc_on(&w, &tests[reg]);
                if since == 500 || since == len {
                    accs.push(ap);
                    accs.push(ad);
                }
                if verbose {
                    let cc = &cells[active];
                    println!(
                        "  {:6} (+{since}) | {reg} | {active} / {} | {:.4} | {:.1} | {:.4} / {:.4}",
                        t,
                        cells.len(),
                        cc.sigma2(),
                        cc.cusum,
                        ap,
                        ad
                    );
                }
            }
        }
    }
    let us = upd_ns as f64 / n_upd as f64 / 1e3;
    if verbose {
        println!("  feature dim {d} (suffixes <= 2 x {c} classes); {us:.1} us per observation; alarms at {delays:?} observations after each shift (-1 = false alarm)");
    }
    BOut { delays, accs, cells: cells.len(), recalled, us }
}

pub fn run(_args: &[String]) {
    let eps = 0.02;
    println!("== A. Brand rank-one SVD on the Hankel; shift at 20,000; label noise {eps} ==");
    part_a(0, eps, true, true);
    for (name, e, rs) in [("noise 0.02, resync", eps, true), ("noise 0.02, pure Brand (no resync)", eps, false), ("no noise, resync", 0.0, true)] {
        println!("[{name}] seed | DFA acc before shift | DFA acc at end | alarm delay (obs; -1 = false alarm before shift) | exact again after (obs) | batch re-SVDs out of 160 refreshes | us/obs");
        for seed in 0..5 {
            let (a, b, dl, rec, rs, us) = part_a(seed, e, rs, false);
            println!("{seed} | {a:.4} | {b:.4} | {dl} | {rec} | {} ({} before the shift) | {us:.1}", rs / 1000, rs % 1000);
        }
    }
    println!("== B. RLS (Sherman-Morrison) per symbol on Hankel-row features, CUSUM shift detection, archive/recall; regimes 0 -> 1 -> 0 at 20,000 and 40,000 ==");
    part_b(0, eps, false, true);
    for (name, e, iv) in [("noise 0.02, plain RLS", eps, false), ("noise 0.02, instrumental-variable RLS", eps, true), ("no noise, plain RLS", 0.0, false)] {
        println!("[{name}] seed | alarm delay after each shift (obs) + false alarms | acc plain/DFA: 500 after start; end seg 0; 500 after shift 1; end seg 1; 500 after shift 2; end | cells | recalled | us/obs");
        for seed in 0..5 {
            let o = part_b(seed, e, iv, false);
            let a: Vec<String> = o.accs.chunks(2).map(|p| format!("{:.3}/{:.3}", p[0], p[1])).collect();
            let hits: Vec<f64> = o.delays.iter().cloned().filter(|&x| x >= 0.0).collect();
            let fa = o.delays.len() - hits.len();
            println!("{seed} | {hits:?} + {fa} false | {} | {} | {} | {:.1}", a.join("; "), o.cells, o.recalled, o.us);
        }
    }
}
