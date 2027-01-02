//! enwik8: two-stage regression for the state-dependent-turn filter.
//!
//! Split 90M/5M/5M (train/val/test) like the text thread. Train is halved: train-A (first 45M) holds the
//! stage-1 n-gram counts only; regression samples are tiles from train-B (last 45M) so the stage-1
//! predictions are not fitted to their own counts.
//! Tiles of 128 predictions (history restarts at each tile, like the text thread's in-window score).
//!
//! Stage 1 (instrument -> predictive state): ridge from history features
//!   H_t = [1, p_ng(.|last <=ORDER-1 bytes) (256), decayed byte histograms for 3 rates (768)]
//! to future features psi_t = [e(x_{t+1}), 0.5 e(x_{t+2}), 0.25 e(x_{t+3})] (768). PCA of psî to d dims:
//! teacher states qhat_t. (n-gram counts are only used to make the teacher; the deployed model has none.)
//! Stage 2: q_{t+1} = W_{x_{t+1}}^T phi(q_t), phi = [1, q, RFF(q)] (q kept in a ball), per-byte ridge
//! shrunk to a shared W_0; plus noisy copies of the teacher input (denoising, closed form).
//! Readout: ridge phi(q_t) -> e(x_{t+1}) on the filter's OWN rolled-out states; p ∝ max(score, eps).
//! Refine (optional, reported apart): refit W on rolled states (DAgger-style), refit readout.
use crate::filter::*;
use crate::la::*;
use rayon::prelude::*;
use std::time::Instant;

const TILE: usize = 128;
const RATES: [f64; 3] = [0.6, 0.9, 0.98];
const NH: usize = 1 + 256 + 256 * 3;

struct Level {
    pairs: Vec<u64>,
    counts: Vec<u32>,
    ctxs: Vec<u64>,
    stats: Vec<(u32, u32)>,
}
fn pack(s: &[u8]) -> u64 {
    s.iter().fold(0u64, |k, &b| (k << 8) | b as u64)
}
fn level(data: &[u8], l: usize) -> Level {
    let mut keys: Vec<u64> = (l..data.len()).map(|i| pack(&data[i - l..=i])).collect();
    keys.par_sort_unstable();
    let (mut pairs, mut counts) = (Vec::new(), Vec::new());
    for k in keys {
        if pairs.last() == Some(&k) {
            *counts.last_mut().unwrap() += 1;
        } else {
            pairs.push(k);
            counts.push(1u32);
        }
    }
    let (mut ctxs, mut stats): (Vec<u64>, Vec<(u32, u32)>) = (Vec::new(), Vec::new());
    for (k, c) in pairs.iter().zip(&counts) {
        let h = k >> 8;
        if ctxs.last() == Some(&h) {
            let s = stats.last_mut().unwrap();
            s.0 += c;
            s.1 += 1;
        } else {
            ctxs.push(h);
            stats.push((*c, 1));
        }
    }
    Level { pairs, counts, ctxs, stats }
}
pub struct Ngram {
    levels: Vec<Level>,
}
impl Ngram {
    /// dense interpolated Witten-Bell distribution after history h
    pub fn dist(&self, h: &[u8], p: &mut [f64]) {
        p.iter_mut().for_each(|v| *v = 1.0 / 256.0);
        for l in 0..=h.len().min(self.levels.len() - 1) {
            let lv = &self.levels[l];
            let c = pack(&h[h.len() - l..]);
            let Ok(i) = lv.ctxs.binary_search(&c) else { break };
            let (tot, distinct) = lv.stats[i];
            let den = tot as f64 + distinct as f64;
            let a = distinct as f64 / den;
            p.iter_mut().for_each(|v| *v *= a);
            let lo = lv.pairs.partition_point(|&k| k < (c << 8));
            for j in lo..lo + distinct as usize {
                p[(lv.pairs[j] & 255) as usize] += lv.counts[j] as f64 / den;
            }
        }
    }
}

fn env<T: std::str::FromStr>(k: &str, d: T) -> T {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

/// history features for every position of a tile: rows t = 0..TILE (history data[s..=s+t])
fn tile_features(ng: &Ngram, data: &[u8], s: usize, order: usize, out: &mut [f64]) {
    let mut hist = [[0.0f64; 256]; 3];
    for t in 0..TILE {
        let row = &mut out[t * NH..(t + 1) * NH];
        row[0] = 1.0;
        let lo = (s + t + 1).saturating_sub(order - 1).max(s);
        ng.dist(&data[lo..=s + t], &mut row[1..257]);
        let x = data[s + t] as usize;
        for (r, &lam) in RATES.iter().enumerate() {
            hist[r].iter_mut().for_each(|v| *v *= lam);
            hist[r][x] += 1.0 - lam;
            row[257 + 256 * r..257 + 256 * (r + 1)].copy_from_slice(&hist[r]);
        }
    }
}

struct Teacher {
    b: Vec<f64>,  // NH x NPSI stage-1 ridge
    mu: Vec<f64>, // NPSI
    u: Vec<f64>,  // NPSI x d (top-d eigenvectors)
    d: usize,
    npsi: usize,
}
impl Teacher {
    /// rows of H (n x NH) -> psî (n x NPSI) and q (n x d)
    fn states(&self, h: &[f64], n: usize, psi: &mut Vec<f64>, q: &mut Vec<f64>) {
        #[allow(non_snake_case)]
        let NPSI = self.npsi;
        psi.resize(n * NPSI, 0.0);
        psi.iter_mut().for_each(|v| *v = 0.0);
        tang_la::gemm_nn(n, NPSI, NH, h, NH, &self.b, NPSI, psi, NPSI);
        let mut c = psi.clone();
        for i in 0..n {
            for j in 0..NPSI {
                c[i * NPSI + j] -= self.mu[j];
            }
        }
        q.resize(n * self.d, 0.0);
        q.iter_mut().for_each(|v| *v = 0.0);
        tang_la::gemm_nn(n, self.d, NPSI, &c, NPSI, &self.u, self.d, q, self.d);
    }
}

#[derive(Clone)]
struct Model {
    f: Filter,
    lin: bool,
    rmax: f64,
    start: Vec<f64>, // 256 x d
}
impl Model {
    fn phi(&self, q: &[f64], out: &mut [f64]) {
        // [1, q?, RFF(q)]
        let d = self.f.d;
        if self.lin {
            out[0] = 1.0;
            out[1..1 + d].copy_from_slice(q);
            self.f.phi(q, &mut out[d..]); // writes [1, rff] at offset d: overwrite the 1 below
            out[d] = q[d - 1];
        } else {
            self.f.phi(q, out);
        }
    }
    fn dphi(&self) -> usize {
        if self.lin { 1 + self.f.d + self.f.r } else { self.f.dphi() }
    }
    fn clamp(&self, q: &mut [f64]) {
        let n: f64 = q.iter().map(|v| v * v).sum::<f64>().sqrt();
        if n > self.rmax {
            let a = self.rmax / n;
            q.iter_mut().for_each(|v| *v *= a);
        }
    }
    fn params(&self) -> usize {
        // filter W_x + RFF (omega, phase) + start table + readout
        256 * self.dphi() * self.f.d + self.f.r * (self.f.d + 1) + 256 * self.f.d + self.dphi() * 256
    }
}

const EPS: [f64; 6] = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2];
const BETA: [f64; 4] = [8.0, 16.0, 32.0, 64.0];
const NMODE: usize = 10; // 6 clip modes then 4 softmax(beta * score) modes
fn mode_name(k: usize) -> String {
    if k < EPS.len() { format!("clip eps {}", EPS[k]) } else { format!("softmax beta {}", BETA[k - EPS.len()]) }
}
#[inline]
fn all_bits(sc: &[f64], y: usize, bits: &mut [f64]) {
    for (k, &e) in EPS.iter().enumerate() {
        bits[k] -= clip_prob(sc, y, e).log2();
    }
    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
    for (k, &b) in BETA.iter().enumerate() {
        let z: f64 = sc.iter().map(|&v| (b * (v - mx)).exp()).sum();
        bits[EPS.len() + k] -= (b * (sc[y] - mx) - z.ln()) / std::f64::consts::LN_2;
    }
}

/// roll the model over tiles of `data` starting at `starts`; optional readout scoring and stat collection.
/// Returns bits per eps (sum) and count.
fn rollout(
    m: &Model,
    ro: Option<&Readout>,
    data: &[u8],
    starts: &[usize],
    mut collect: Option<&mut dyn FnMut(&[f64], usize, usize, usize)>, // (phi, tile idx, t, next byte)
) -> (Vec<f64>, usize) {
    let d = m.f.d;
    let dp = m.dphi();
    let mut ph = vec![0.0; dp];
    let mut q = vec![0.0; d];
    let mut qn = vec![0.0; d];
    let mut sc = vec![0.0; 256];
    let mut bits = vec![0.0; NMODE];
    let mut n = 0usize;
    for (ti, &s) in starts.iter().enumerate() {
        q.copy_from_slice(&m.start[data[s] as usize * d..(data[s] as usize + 1) * d]);
        for t in 0..TILE {
            m.phi(&q, &mut ph);
            let y = data[s + t + 1] as usize;
            if let Some(ro) = ro {
                ro.scores(&ph, &mut sc);
                all_bits(&sc, y, &mut bits);
                n += 1;
            }
            if let Some(c) = collect.as_mut() {
                c(&ph, ti, t, y);
            }
            m.f.step(&ph, y, &mut qn);
            q.copy_from_slice(&qn);
            m.clamp(&mut q);
        }
    }
    (bits, n)
}

fn par_score(m: &Model, ro: &Readout, data: &[u8], starts: &[usize]) -> Vec<f64> {
    let parts: Vec<(Vec<f64>, usize)> = starts.par_chunks(256).map(|c| rollout(m, Some(ro), data, c, None)).collect();
    let n: usize = parts.iter().map(|p| p.1).sum();
    (0..NMODE).map(|k| parts.iter().map(|p| p.0[k]).sum::<f64>() / n as f64).collect()
}

pub fn run(_args: &[String]) {
    let t0 = Instant::now();
    let out = env("S2_OUT", "/tmp/opencode/threads3/spectral2".to_string());
    let tag = env("S2_TAG", "t".to_string());
    let path = env("LM_CORPUS", "/mnt/data/scratch/text/enwik8/enwik8".to_string());
    let corpus = std::fs::read(&path).unwrap();
    let (a, b) = (90_000_000usize.min(corpus.len() * 9 / 10), 95_000_000usize.min(corpus.len() * 95 / 100));
    let (train, val, test) = (&corpus[..a], &corpus[a..b], &corpus[b..]);
    let (train_a, train_b) = (&train[..a / 2], &train[a / 2..]);
    let order: usize = env("S2_ORDER", 6);
    let ntiles: usize = env("S2_TILES", 8192);
    let ntiles2: usize = env("S2_TILES2", ntiles);
    let d: usize = env("S2_D", 64);
    let r: usize = env("S2_R", 160);
    let lin: bool = env("S2_LIN", 1usize) == 1;
    assert!(!lin || r > 0, "S2_LIN=1 needs S2_R > 0");
    let sigma_mult: f64 = env("S2_SIGMA", 0.5);
    let noise_mult: f64 = env("S2_NOISE", 0.1);
    let naug: usize = env("S2_NAUG", 1);
    let lam1: f64 = env("S2_LAM1", 1e-3);
    let lam0: f64 = env("S2_LAM0", 1e-4);
    let lamx: f64 = env("S2_LAMX", 50.0);
    let lamr: f64 = env("S2_LAMR", 1e-4);
    let refine: usize = env("S2_REFINE", 2);
    let seed: u64 = env("S2_SEED", 1);
    let vb: usize = env("S2_VAL", 1_000_000);
    let tb: usize = env("S2_TEST", 5_000_000);
    let hor: usize = env("S2_HOR", 3);
    let gamma: f64 = env("S2_GAMMA", 0.5);
    let w1: Vec<f64> = (0..hor).map(|j| gamma.powi(j as i32)).collect();
    #[allow(non_snake_case)]
    let NPSI: usize = 256 * hor;
    let log = |s: &str| {
        println!("[{:.0}s] {s}", t0.elapsed().as_secs_f64());
    };

    // ---- stage-1 counts on train-A
    let levels: Vec<Level> = (0..order).map(|l| level(train_a, l)).collect();
    let ng = Ngram { levels };
    log(&format!("n-gram order {order} on train-A: {} contexts at the top level", ng.levels[order - 1].ctxs.len()));
    let mut rng = Rng::new(seed);
    let starts: Vec<usize> = (0..ntiles.max(ntiles2)).map(|_| rng.below(train_b.len() - TILE - hor - 2)).collect();
    let st1 = &starts[..ntiles];

    // ---- stage 1: ridge H -> psi
    let (g, c) = st1
        .par_chunks(64)
        .map(|ch| {
            let mut g = vec![0.0; NH * NH];
            let mut c = vec![0.0; NH * NPSI];
            let mut h = vec![0.0; TILE * NH];
            let mut ht = vec![0.0; TILE * NH];
            for &s in ch {
                tile_features(&ng, train_b, s, order, &mut h);
                for t in 0..TILE {
                    for i in 0..NH {
                        ht[i * TILE + t] = h[t * NH + i];
                    }
                }
                gram_t_upper(&mut g, &ht, NH, TILE);
                for t in 0..TILE {
                    let row = &h[t * NH..(t + 1) * NH];
                    for (j, &w) in w1.iter().enumerate() {
                        let y = train_b[s + t + 1 + j] as usize + 256 * j;
                        for i in 0..NH {
                            c[i * NPSI + y] += w * row[i];
                        }
                    }
                }
            }
            (g, c)
        })
        .reduce(|| (vec![0.0; NH * NH], vec![0.0; NH * NPSI]), |mut a, b| {
            a.0.iter_mut().zip(&b.0).for_each(|(x, y)| *x += y);
            a.1.iter_mut().zip(&b.1).for_each(|(x, y)| *x += y);
            a
        });
    let mut g = g;
    symmetrize_upper(&mut g, NH);
    let trg = (0..NH).map(|i| g[i * NH + i]).sum::<f64>() / NH as f64;
    let mut pen = vec![1.0; NH];
    pen[0] = 0.0;
    let bmat = ridge(&g, &c, NH, NPSI, lam1 * trg, &pen);
    log("stage-1 ridge solved");
    // cov(psî) exactly from the stage-1 Gram: E[psî psî^T] = B^T (G/n) B, mean = B^T hbar (hbar = G row 0 / n, H_0 = 1)
    let cnt = g[0] as usize;
    let sum: Vec<f64> = (0..NPSI).map(|j| (0..NH).map(|i| g[i] * bmat[i * NPSI + j]).sum()).collect();
    let mut gb = vec![0.0; NH * NPSI];
    tang_la::gemm_nn(NH, NPSI, NH, &g, NH, &bmat, NPSI, &mut gb, NPSI);
    let mut cov = vec![0.0; NPSI * NPSI];
    tang_la::gemm_tn(NPSI, NPSI, NH, &bmat, NPSI, &gb, NPSI, &mut cov, NPSI);
    drop((g, c, gb));
    let mu: Vec<f64> = sum.iter().map(|v| v / cnt as f64).collect();
    let mut cv = cov;
    for i in 0..NPSI {
        for j in 0..NPSI {
            cv[i * NPSI + j] = cv[i * NPSI + j] / cnt as f64 - mu[i] * mu[j];
        }
    }
    let (ev, vecs) = sym_eig_desc(&cv, NPSI);
    let tot_var: f64 = ev.iter().map(|v| v.max(0.0)).sum();
    let kept: f64 = ev[..d].iter().sum::<f64>() / tot_var;
    let mut u = vec![0.0; NPSI * d];
    for i in 0..NPSI {
        for j in 0..d {
            u[i * d + j] = vecs[i * NPSI + j];
        }
    }
    // M = B U (NH x d) and offset U^T mu: teacher q = M^T h - U^T mu
    let mut mm = vec![0.0; NH * d];
    tang_la::gemm_nn(NH, d, NPSI, &bmat, NPSI, &u, d, &mut mm, d);
    let qoff: Vec<f64> = (0..d).map(|j| (0..NPSI).map(|i| mu[i] * u[i * d + j]).sum()).collect();
    let teacher = Teacher { b: bmat, mu, u, d, npsi: NPSI };
    let fastq = |h: &[f64], n: usize, q: &mut Vec<f64>| {
        q.resize(n * d, 0.0);
        q.iter_mut().for_each(|v| *v = 0.0);
        tang_la::gemm_nn(n, d, NH, h, NH, &mm, d, q, d);
        for i in 0..n {
            for j in 0..d {
                q[i * d + j] -= qoff[j];
            }
        }
    };
    log(&format!("PCA: d {d} keeps {kept:.4} of psî variance"));

    // ---- teacher states per tile (recomputed on demand)
    let tstates = |data: &[u8], s: usize, h: &mut Vec<f64>, psi: &mut Vec<f64>, q: &mut Vec<f64>| {
        h.resize(TILE * NH, 0.0);
        tile_features(&ng, data, s, order, h);
        teacher.states(h, TILE, psi, q);
    };
    // cache of teacher states for all stage-2 tiles (ntiles2 x TILE x d)
    let st2_all = &starts[..ntiles2];
    let qcache: Vec<f64> = st2_all
        .par_chunks(64)
        .flat_map_iter(|ch| {
            let mut h = vec![0.0; TILE * NH];
            let mut out = Vec::with_capacity(ch.len() * TILE * d);
            let mut q = Vec::new();
            for &s in ch {
                tile_features(&ng, train_b, s, order, &mut h);
                fastq(&h, TILE, &mut q);
                out.extend_from_slice(&q);
            }
            out.into_iter()
        })
        .collect();
    log("teacher states cached");
    let tq = |i: usize| &qcache[i * TILE * d..(i + 1) * TILE * d];
    // RMS norm of teacher states -> sigma, noise, ball radius
    let (ss, mx, nn) = (0..ntiles2.min(2048))
        .into_par_iter()
        .map(|i| {
            let q = tq(i);
            let mut ss = 0.0;
            let mut mx: f64 = 0.0;
            for t in 0..TILE {
                let n2: f64 = q[t * d..(t + 1) * d].iter().map(|v| v * v).sum();
                ss += n2;
                mx = mx.max(n2.sqrt());
            }
            (ss, mx, TILE)
        })
        .reduce(|| (0.0, 0.0, 0), |a, b| (a.0 + b.0, a.1.max(b.1), a.2 + b.2));
    let rms = (ss / nn as f64).sqrt();
    let sigma = sigma_mult * rms;
    let noise = noise_mult * rms / (d as f64).sqrt(); // per coordinate
    let f = Filter::new(d, r, 256, sigma, seed * 31 + 7);
    // start states: teacher state for a 1-byte history
    let mut start = vec![0.0; 256 * d];
    {
        let mut h = vec![0.0; NH];
        let mut p = vec![0.0; 256];
        for x in 0..256usize {
            h.iter_mut().for_each(|v| *v = 0.0);
            h[0] = 1.0;
            ng.dist(&[x as u8], &mut p);
            h[1..257].copy_from_slice(&p);
            for (k, &lam) in RATES.iter().enumerate() {
                h[257 + 256 * k + x] = 1.0 - lam;
            }
            let (mut psi, mut q) = (Vec::new(), Vec::new());
            teacher.states(&h, 1, &mut psi, &mut q);
            start[x * d..(x + 1) * d].copy_from_slice(&q);
        }
    }
    if env("S2_PROBE", 0usize) == 1 {
        // held-out one-step R^2 of the per-byte transition vs feature count, top-8 bytes
        let mut freq = vec![0usize; 256];
        for &b in &train_b[..10_000_000] {
            freq[b as usize] += 1;
        }
        let mut order_b: Vec<usize> = (0..256).collect();
        order_b.sort_by(|&a, &b| freq[b].cmp(&freq[a]));
        let ntr = ntiles2 * 4 / 5;
        let mut rows = Vec::new();
        for &rr in &[0usize, 96, 512, 2048] {
            for &lin_p in &[true, false] {
                if rr == 0 && !lin_p {
                    continue;
                }
                let fp = Filter::new(d, rr, 256, sigma, seed * 31 + 7);
                let mp = Model { f: fp, lin: lin_p && rr > 0, rmax: 1.5 * mx, start: vec![0.0; 256 * d] };
                let dpp = mp.dphi();
                let res: Vec<(usize, f64, f64)> = order_b[..8]
                    .par_iter()
                    .map(|&xb| {
                        let mut fs = FStats::new(1, dpp, d);
                        let mut ph = vec![0.0; dpp];
                        let mut collect = |lo: usize, hi: usize, fs: &mut FStats, test: Option<&Filter>, se: &mut f64, ss: &mut f64| {
                            let mut qn = vec![0.0; d];
                            for i in lo..hi {
                                let s = starts[i];
                                let q = tq(i);
                                for t in 0..TILE - 1 {
                                    if train_b[s + t + 1] as usize != xb {
                                        continue;
                                    }
                                    mp.phi(&q[t * d..(t + 1) * d], &mut ph);
                                    let tgt = &q[(t + 1) * d..(t + 2) * d];
                                    match test {
                                        None => fs.add(&ph, 0, tgt),
                                        Some(f1) => {
                                            f1.step(&ph, 0, &mut qn);
                                            *se += qn.iter().zip(tgt).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
                                            *ss += tgt.iter().map(|a| a * a).sum::<f64>();
                                        }
                                    }
                                }
                            }
                        };
                        let (mut se, mut ss) = (0.0, 0.0);
                        collect(0, ntr, &mut fs, None, &mut se, &mut ss);
                        let mut best = (f64::INFINITY, 0.0);
                        for &lp in &[1e-6, 1e-4, 1e-2] {
                            let mut f1 = Filter::new(d, 0, 1, 1.0, 0);
                            f1.w = vec![vec![0.0; dpp * d]];
                            // solve directly (single symbol, no shrinkage target)
                            let n = dpp;
                            let tr: f64 = (0..n).map(|i| fs.g[0][i * n + i]).sum::<f64>() / n as f64;
                            f1.w[0] = ridge(&fs.g[0], &fs.c[0], n, d, lp * tr, &vec![1.0; n]);
                            let f1 = Filter { d, r: 0, nsym: 1, omega: vec![], phase: vec![], w: f1.w };
                            let (mut se, mut ss) = (0.0, 0.0);
                            let mut dummy = FStats::new(1, 1, 1);
                            collect(ntr, ntiles2, &mut dummy, Some(&f1), &mut se, &mut ss);
                            if se < best.0 {
                                best = (se, ss);
                            }
                        }
                        (xb, 1.0 - best.0 / best.1, fs.n[0] as f64)
                    })
                    .collect();
                for (xb, r2, n) in res {
                    let row = format!("{{\"probe\": \"onestep_r2\", \"byte\": {xb}, \"rff\": {rr}, \"lin\": {}, \"dphi\": {dpp}, \"train_pairs\": {n}, \"heldout_r2_vs_zero\": {r2:.4}}}", lin_p && rr > 0 || rr == 0);
                    log(&row);
                    rows.push(row);
                }
                std::fs::write(format!("{out}/probe_{tag}.jsonl"), rows.join("\n") + "\n").unwrap();
            }
        }
        return;
    }
    let mut model = Model { f, lin, rmax: 1.5 * mx, start };
    let dp = model.dphi();
    log(&format!("teacher rms {rms:.4} max {mx:.4}; sigma {sigma:.4}; noise/coord {noise:.4}; dphi {dp}; params {}", model.params()));
    let st2 = &starts[..ntiles2];

    // stage-2 stats: teacher pairs (+ noisy copies), optionally rolled pairs
    let stage2 = |model: &Model, rolled: bool| -> FStats {
        st2.par_chunks(64)
            .enumerate()
            .map(|(ci, ch)| {
                let mut fs = FStats::new(256, dp, d);
                let mut ph = vec![0.0; dp];
                let mut rng = Rng::new(seed * 1000 + ci as u64 + if rolled { 777 } else { 0 });
                let mut qz = vec![0.0; d];
                for (k, &s) in ch.iter().enumerate() {
                    let q = tq(ci * 64 + k);
                    for t in 0..TILE - 1 {
                        let x = train_b[s + t + 1] as usize;
                        let tgt = &q[(t + 1) * d..(t + 2) * d];
                        model.phi(&q[t * d..(t + 1) * d], &mut ph);
                        fs.add(&ph, x, tgt);
                        for _ in 0..naug {
                            for j in 0..d {
                                qz[j] = q[t * d + j] + noise * rng.normal();
                            }
                            model.phi(&qz, &mut ph);
                            fs.add(&ph, x, tgt);
                        }
                    }
                    if rolled {
                        let qq = q;
                        let mut cb = |ph: &[f64], _ti: usize, t: usize, y: usize| {
                            if t + 1 < TILE {
                                fs.add(ph, y, &qq[(t + 1) * d..(t + 2) * d]);
                            }
                        };
                        rollout(model, None, train_b, &[s], Some(&mut cb));
                    }
                }
                fs
            })
            .reduce(|| FStats::new(256, dp, d), |mut a, b| {
                a.merge(&b);
                a
            })
    };
    let readout_fit = |model: &Model| -> (Readout, RStats) {
        let rs = st2
            .par_chunks(64)
            .map(|ch| {
                let mut rs = RStats::new(dp, 256);
                let mut cb = |ph: &[f64], _ti: usize, _t: usize, y: usize| rs.add(ph, y);
                rollout(model, None, train_b, ch, Some(&mut cb));
                rs
            })
            .reduce(|| RStats::new(dp, 256), |mut a, b| {
                a.merge(&b);
                a
            });
        (rs.solve(lamr), rs)
    };
    let vstarts: Vec<usize> = (0..vb / TILE).map(|i| i * TILE).filter(|&s| s + TILE + 1 < val.len()).collect();
    let tstarts: Vec<usize> = (0..tb / TILE).map(|i| i * TILE).filter(|&s| s + TILE + 1 < test.len()).collect();

    // diagnostics on val: stage-1 bpc (psî first block) and teacher-state readout bpc
    let diag = |model: &Model, ro_t: &Readout| -> (Vec<f64>, Vec<f64>, Vec<f64>, f64) {
        let parts: Vec<(Vec<f64>, Vec<f64>, usize, Vec<f64>, usize, f64)> = vstarts[..vstarts.len().min(500)]
            .par_chunks(64)
            .map(|ch| {
                let (mut h, mut psi, mut q) = (Vec::new(), Vec::new(), Vec::new());
                let mut ph = vec![0.0; dp];
                let mut sc = vec![0.0; 256];
                let (mut b1, mut b2, mut b3) = (vec![0.0; NMODE], vec![0.0; NMODE], vec![0.0; NMODE]);
                let (mut n3, mut se) = (0usize, 0.0f64);
                let mut qn = vec![0.0; d];
                for &s in ch {
                    tstates(val, s, &mut h, &mut psi, &mut q);
                    // one filter step from the teacher state, then the teacher readout
                    for t in 0..TILE - 1 {
                        let x = val[s + t + 1] as usize;
                        model.phi(&q[t * d..(t + 1) * d], &mut ph);
                        model.f.step(&ph, x, &mut qn);
                        model.clamp(&mut qn);
                        se += qn.iter().zip(&q[(t + 1) * d..(t + 2) * d]).map(|(a, b)| (a - b) * (a - b)).sum::<f64>();
                        model.phi(&qn, &mut ph);
                        ro_t.scores(&ph, &mut sc);
                        all_bits(&sc, val[s + t + 2] as usize, &mut b3);
                        n3 += 1;
                    }
                    for t in 0..TILE {
                        let y = val[s + t + 1] as usize;
                        let row = &psi[t * NPSI..t * NPSI + 256];
                        model.phi(&q[t * d..(t + 1) * d], &mut ph);
                        ro_t.scores(&ph, &mut sc);
                        all_bits(row, y, &mut b1);
                        all_bits(&sc, y, &mut b2);
                    }
                }
                (b1, b2, ch.len() * TILE, b3, n3, se)
            })
            .collect();
        let n: usize = parts.iter().map(|p| p.2).sum();
        let n3: usize = parts.iter().map(|p| p.4).sum();
        let se: f64 = parts.iter().map(|p| p.5).sum::<f64>() / n3 as f64;
        (
            (0..NMODE).map(|k| parts.iter().map(|p| p.0[k]).sum::<f64>() / n as f64).collect(),
            (0..NMODE).map(|k| parts.iter().map(|p| p.1[k]).sum::<f64>() / n as f64).collect(),
            (0..NMODE).map(|k| parts.iter().map(|p| p.3[k]).sum::<f64>() / n3 as f64).collect(),
            se,
        )
    };

    let fmt = |v: &[f64]| format!("[{}]", v.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", "));
    let best = |v: &[f64]| (0..v.len()).min_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap();
    let mut rows = Vec::new();
    for it in 0..=refine {
        let ts = Instant::now();
        let fs = stage2(&model, it > 0);
        fs.solve(&mut model.f, lam0, lamx);
        let fs_keep = fs;
        let fit_s = ts.elapsed().as_secs_f64();
        let (ro, rs_keep) = readout_fit(&model);
        let fit_total = t0.elapsed().as_secs_f64();
        let vb_ = par_score(&model, &ro, val, &vstarts);
        let k = best(&vb_);
        let tb_ = par_score(&model, &ro, test, &tstarts);
        let mut extra = String::new();
        {
            // teacher-state readout (diagnostic upper bound for this teacher)
            let rs = st2[..st2.len().min(4096)]
                .par_chunks(64)
                .enumerate()
                .map(|(ci, ch)| {
                    let mut rs = RStats::new(dp, 256);
                    let mut ph = vec![0.0; dp];
                    for (k, &s) in ch.iter().enumerate() {
                        let q = tq(ci * 64 + k);
                        for t in 0..TILE {
                            model.phi(&q[t * d..(t + 1) * d], &mut ph);
                            rs.add(&ph, train_b[s + t + 1] as usize);
                        }
                    }
                    rs
                })
                .reduce(|| RStats::new(dp, 256), |mut a, b| {
                    a.merge(&b);
                    a
                });
            let (s1, tf, os, se) = diag(&model, &rs.solve(lamr));
            extra = format!(
                ", \"val_stage1_bpc\": {:.4}, \"val_teacher_readout_bpc\": {:.4}, \"val_onestep_bpc\": {:.4}, \"onestep_mse\": {se:.5}, \"teacher_ms\": {:.5}",
                s1[best(&s1)],
                tf[best(&tf)],
                os[best(&os)],
                rms * rms
            );
        }
        let row = format!(
            "{{\"model\": \"spectral2\", \"tag\": \"{tag}\", \"refine_iter\": {it}, \"pure_one_shot\": {}, \"d\": {d}, \"rff\": {r}, \"lin\": {lin}, \"order\": {order}, \"hor\": {hor}, \"gamma\": {gamma}, \"tiles\": {ntiles}, \"tiles2\": {ntiles2}, \"sigma_mult\": {sigma_mult}, \"noise_mult\": {noise_mult}, \"naug\": {naug}, \"lam1\": {lam1}, \"lam0\": {lam0}, \"lamx\": {lamx}, \"lamr\": {lamr}, \"seed\": {seed}, \"params\": {}, \"pca_kept\": {kept:.4}, \"prob_mode\": \"{}\", \"val_bpc\": {:.4}, \"test_bpc\": {:.4}, \"val_bpc_by_mode\": {}, \"test_bpc_by_mode\": {}, \"stage2_fit_seconds\": {fit_s:.1}, \"fit_seconds_total\": {fit_total:.1}{extra}}}",
            it == 0,
            model.params(),
            mode_name(k),
            vb_[k],
            tb_[k],
            fmt(&vb_),
            fmt(&tb_),
        );
        log(&row);
        rows.push(row);
        std::fs::write(format!("{out}/text_{tag}.jsonl"), rows.join("\n") + "\n").unwrap();
        if it == refine && env("S2_ONLINE", 0usize) == 1 {
            online(&model, &ro, &fs_keep, &rs_keep, lamx, lamr, &tstates, test, &out, &tag, it);
        }
    }
}


fn load_wikibooks(max_bytes: usize) -> Vec<u8> {
    use std::io::BufRead;
    let path = env("S2_SHIFT", "/mnt/data/scratch/text/lm/enwikibooks/enwikibooks-00000.jsonl".to_string());
    let f = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let mut out = Vec::new();
    for line in f.lines() {
        let line = line.unwrap();
        let v: serde_json::Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(_) => continue,
        };
        if let Some(t) = v.get("text").and_then(|t| t.as_str()) {
            out.extend_from_slice(t.as_bytes());
            out.extend_from_slice(b"\n\n");
        }
        if out.len() >= max_bytes {
            break;
        }
    }
    out.truncate(max_bytes);
    out
}

/// Online test: stream a different text prequentially (score a byte, then update by RLS).
#[allow(clippy::too_many_arguments)]
fn online(
    model0: &Model,
    ro0: &Readout,
    fs: &FStats,
    rs: &RStats,
    lamx: f64,
    lamr: f64,
    tstates: &(dyn Fn(&[u8], usize, &mut Vec<f64>, &mut Vec<f64>, &mut Vec<f64>) + Sync),
    enw_test: &[u8],
    out: &str,
    tag: &str,
    it: usize,
) {
    let t0 = Instant::now();
    let nbytes: usize = env("S2_ONLINE_BYTES", 2_000_000);
    let chunk: usize = env("S2_ONLINE_CHUNK", 200_000);
    let wb = load_wikibooks(nbytes + TILE + 2);
    let d = model0.f.d;
    let dp = model0.dphi();
    let pen = vec![1.0; dp];
    let trr = (0..dp).map(|i| rs.g[i * dp + i]).sum::<f64>() / dp as f64;
    let pr0 = ridge_inverse(&rs.g, dp, lamr * trr, &pen);
    let px0: Vec<Vec<f64>> = (0..256)
        .into_par_iter()
        .map(|x| {
            let n = fs.n[x].max(1) as f64;
            let trx = (0..dp).map(|i| fs.g[x][i * dp + i]).sum::<f64>() / (dp as f64 * n);
            ridge_inverse(&fs.g[x], dp, lamx * trx.max(1e-12), &pen)
        })
        .collect();
    let enw_starts: Vec<usize> = (0..1_000_000 / TILE).map(|i| i * TILE).collect();
    let wb_starts: Vec<usize> = (0..nbytes / TILE).map(|i| i * TILE).collect();
    let conds: Vec<(&str, bool, bool, f64)> = vec![
        ("frozen", false, false, 1.0),
        ("readout_rls", true, false, 1.0),
        ("readout_rls_forget", true, false, 0.9999),
        ("readout_filter_rls", true, true, 1.0),
        ("readout_filter_rls_forget", true, true, 0.9999),
    ];
    let res: Vec<String> = conds
        .par_iter()
        .map(|&(name, upr, upw, beta)| {
            let mut m = model0.clone();
            let mut ro = ro0.clone();
            let mut pr = pr0.clone();
            let mut px = px0.clone();
            let before = par_score_single(&m, &ro, enw_test, &enw_starts);
            let (mut h, mut psi, mut tq) = (Vec::new(), Vec::new(), Vec::new());
            let mut ph = vec![0.0; dp];
            let mut q = vec![0.0; d];
            let mut qn = vec![0.0; d];
            let mut sc = vec![0.0; 256];
            let mut yv = vec![0.0; 256];
            let (mut v1, mut v2) = (Vec::new(), Vec::new());
            let mut chunks = Vec::new();
            let (mut cb, mut cn) = (0.0, 0usize);
            let mut bits = vec![0.0; NMODE];
            for &s in &wb_starts {
                if upw {
                    tstates(&wb, s, &mut h, &mut psi, &mut tq);
                }
                q.copy_from_slice(&m.start[wb[s] as usize * d..(wb[s] as usize + 1) * d]);
                for t in 0..TILE {
                    m.phi(&q, &mut ph);
                    let y = wb[s + t + 1] as usize;
                    ro.scores(&ph, &mut sc);
                    bits.iter_mut().for_each(|b| *b = 0.0);
                    all_bits(&sc, y, &mut bits);
                    cb += bits[0]; // clip eps 1e-4 (the mode chosen on enwik8 val)
                    cn += 1;
                    if upr {
                        yv.iter_mut().for_each(|v| *v = 0.0);
                        yv[y] = 1.0;
                        rls_step(&mut pr, &mut ro.r, &ph, &yv, beta, &mut v1, &mut v2);
                    }
                    if upw && t + 1 < TILE {
                        rls_step(&mut px[y], &mut m.f.w[y], &ph, &tq[(t + 1) * d..(t + 2) * d], beta, &mut v1, &mut v2);
                    }
                    m.f.step(&ph, y, &mut qn);
                    q.copy_from_slice(&qn);
                    m.clamp(&mut q);
                    if cn == chunk {
                        chunks.push(cb / cn as f64);
                        cb = 0.0;
                        cn = 0;
                    }
                }
            }
            let after = par_score_single(&m, &ro, enw_test, &enw_starts);
            format!(
                "{{\"online\": \"{name}\", \"tag\": \"{tag}\", \"refine_iter\": {it}, \"update_readout\": {upr}, \"update_filter\": {upw}, \"beta\": {beta}, \"stream\": \"enwikibooks first {nbytes} bytes, tiles of 128, prequential\", \"chunk_bytes\": {chunk}, \"stream_bpc_by_chunk\": [{}], \"enwik8_test1M_before\": {before:.4}, \"enwik8_test1M_after\": {after:.4}}}",
                chunks.iter().map(|x| format!("{x:.4}")).collect::<Vec<_>>().join(", ")
            )
        })
        .collect();
    for r in &res {
        println!("[online {:.0}s] {r}", t0.elapsed().as_secs_f64());
    }
    std::fs::write(format!("{out}/online_{tag}.jsonl"), res.join("\n") + "\n").unwrap();
}

/// clip-eps-1e-4 bpc on tiles, single thread (callers are already parallel)
fn par_score_single(m: &Model, ro: &Readout, data: &[u8], starts: &[usize]) -> f64 {
    let (b, n) = rollout(m, Some(ro), data, starts, None);
    b[0] / n as f64
}
