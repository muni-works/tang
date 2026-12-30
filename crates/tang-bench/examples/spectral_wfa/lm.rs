//! Next-byte language model: spectral weighted automaton from substring Hankel statistics,
//! and an interpolated (Witten-Bell) n-gram baseline. Scored in bits per character on the
//! last 10% of the corpus, windows of 64 bytes (context restarts at each window, as the
//! transformer references) and as one continuous stream.
use crate::la::{sym_eig_desc, Mat, Rng};
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write;
use std::time::Instant;

#[derive(Default)]
pub struct Fx(u64);
impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, b: &[u8]) {
        for &x in b {
            self.0 = (self.0.rotate_left(5) ^ x as u64).wrapping_mul(0x517cc1b727220a95);
        }
    }
    fn write_u64(&mut self, x: u64) {
        self.0 = (self.0.rotate_left(5) ^ x).wrapping_mul(0x517cc1b727220a95);
        self.0 ^= self.0 >> 29;
    }
    fn write_u32(&mut self, x: u32) {
        self.write_u64(x as u64)
    }
}
type FMap<K, V> = HashMap<K, V, BuildHasherDefault<Fx>>;

const V: usize = 128;

fn load() -> (Vec<u8>, Vec<u8>) {
    let path = std::env::var("LM_CORPUS").unwrap_or_else(|_| "/tmp/opencode/lm_corpus.txt".into());
    let c: Vec<u8> = std::fs::read(path).unwrap().iter().map(|&b| b.min(127)).collect();
    let split = c.len() * 9 / 10;
    (c[..split].to_vec(), c[split..].to_vec())
}

fn windows(data: &[u8], n: usize, len: usize, seed: u64) -> Vec<usize> {
    let mut rng = Rng::new(seed);
    (0..n).map(|_| rng.below(data.len() - len - 1)).collect()
}

/// key of a byte string of length <= 8 (7 bits per byte + length)
#[inline]
fn key(s: &[u8]) -> u64 {
    let mut k = s.len() as u64;
    for &b in s {
        k = (k << 7) | b as u64;
    }
    k
}

// ------------------------------- n-gram --------------------------------------------------

pub struct Ngram {
    max_ctx: usize,
    ctx: FMap<u64, (u32, u32)>, // context -> (total, distinct followers)
    pair: FMap<u64, u32>,       // (context, byte) -> count
}

impl Ngram {
    pub fn train(data: &[u8], max_ctx: usize) -> Self {
        let mut ctx: FMap<u64, (u32, u32)> = Default::default();
        let mut pair: FMap<u64, u32> = Default::default();
        for i in 0..data.len() {
            for l in 0..=max_ctx.min(i) {
                let k = key(&data[i - l..i]);
                let pk = (k << 7) | data[i] as u64;
                let e = pair.entry(pk).or_insert(0);
                *e += 1;
                let c = ctx.entry(k).or_insert((0, 0));
                c.0 += 1;
                if *e == 1 {
                    c.1 += 1;
                }
            }
        }
        Ngram { max_ctx, ctx, pair }
    }
    /// interpolated Witten-Bell probability of byte y after history h, using at most n bytes
    pub fn prob(&self, h: &[u8], y: u8, n: usize) -> f64 {
        let mut p = 1.0 / V as f64;
        for l in 0..=n.min(h.len()).min(self.max_ctx) {
            let k = key(&h[h.len() - l..]);
            if let Some(&(tot, distinct)) = self.ctx.get(&k) {
                let c = self.pair.get(&((k << 7) | y as u64)).copied().unwrap_or(0);
                p = (c as f64 + distinct as f64 * p) / (tot as f64 + distinct as f64);
            } else {
                break;
            }
        }
        p
    }
}

fn run_ngram(train: &[u8], val: &[u8], log: &mut std::fs::File) {
    let t0 = Instant::now();
    let max_ctx = 7;
    let ng = Ngram::train(train, max_ctx);
    println!(
        "n-gram counts: {} contexts, {} (context, byte) pairs, {:.1}s",
        ng.ctx.len(),
        ng.pair.len(),
        t0.elapsed().as_secs_f64()
    );
    let wins = windows(val, 5000, 64, 77);
    println!("order n (context n-1 bytes) | distinct contexts of that length | bpc windows of 64 | bpc continuous (first 500k val bytes)");
    for n in 0..=max_ctx {
        let (mut nll, mut cnt) = (0.0, 0usize);
        for &o in &wins {
            for i in 0..64 {
                let p = ng.prob(&val[o..o + i + 1], val[o + i + 1], n);
                nll -= p.log2();
                cnt += 1;
            }
        }
        let (mut nll2, mut cnt2) = (0.0, 0usize);
        for i in 1..500_000.min(val.len()) {
            let p = ng.prob(&val[i.saturating_sub(8)..i], val[i], n);
            nll2 -= p.log2();
            cnt2 += 1;
        }
        let nctx = ng.ctx.keys().filter(|&&k| (k >> (7 * n)) as usize == n).count();
        println!("{} | {} | {:.4} | {:.4}", n + 1, nctx, nll / cnt as f64, nll2 / cnt2 as f64);
        writeln!(
            log,
            "{{\"model\":\"ngram\",\"order\":{},\"contexts\":{},\"bpc_win64\":{},\"bpc_stream\":{}}}",
            n + 1,
            nctx,
            nll / cnt as f64,
            nll2 / cnt2 as f64
        )
        .unwrap();
    }
}

// ------------------------------- spectral -------------------------------------------------

pub struct SpecLm {
    pub kmax: usize,
    pub alpha: Vec<f64>,
    pub beta: Vec<f64>,
    pub ops: Vec<Mat>, // 128 x (kmax x kmax)
    pub svals: Vec<f64>,
    pub unigram: Vec<f64>,
}

fn top_substrings(data: &[u8], maxlen: usize, n: usize) -> Vec<Vec<u8>> {
    let mut cnt: FMap<u64, u32> = Default::default();
    for i in 0..data.len() {
        for l in 1..=maxlen.min(data.len() - i) {
            *cnt.entry(key(&data[i..i + l])).or_insert(0) += 1;
        }
    }
    let mut v: Vec<(u32, u64)> = cnt.into_iter().map(|(k, c)| (c, k)).collect();
    v.sort_by(|a, b| b.cmp(a));
    let mut out = vec![vec![]];
    for &(_, k) in v.iter().take(n.saturating_sub(1)) {
        let mut l = 0;
        while (k >> (7 * l)) > l as u64 {
            l += 1;
        }
        // decode: length is the top part
        let len = (k >> (7 * l)) as usize;
        debug_assert_eq!(len, l);
        let s: Vec<u8> = (0..len).map(|j| ((k >> (7 * (len - 1 - j))) & 127) as u8).collect();
        out.push(s);
    }
    out
}

pub fn train_spectral(
    data: &[u8],
    np: usize,
    ns: usize,
    lp: usize,
    ls: usize,
    kmax: usize,
    scale: bool,
) -> SpecLm {
    let t0 = Instant::now();
    let prefixes = top_substrings(data, lp, np);
    let suffixes = top_substrings(data, ls, ns);
    let (np, ns) = (prefixes.len(), suffixes.len());
    let pid: FMap<u64, u32> = prefixes.iter().enumerate().map(|(i, s)| (key(s), i as u32)).collect();
    let sid: FMap<u64, u32> = suffixes.iter().enumerate().map(|(i, s)| (key(s), i as u32)).collect();
    let n = data.len();
    // suffix ids starting at each position are needed at i and i + 1: compute on the fly
    let suf_at = |i: usize, out: &mut Vec<u32>| {
        out.clear();
        out.push(0);
        for l in 1..=ls.min(n - i) {
            if let Some(&id) = sid.get(&key(&data[i..i + l])) {
                out.push(id);
            }
        }
    };
    let mut h = vec![0.0f64; np * ns];
    let mut hs: FMap<u64, u32> = Default::default();
    let (mut us, mut vs, mut vs1) = (vec![], vec![], vec![]);
    let total = (n - ls - 2) as f64;
    for i in 0..n - ls - 2 {
        us.clear();
        us.push(0u32);
        for l in 1..=lp.min(i) {
            if let Some(&id) = pid.get(&key(&data[i - l..i])) {
                us.push(id);
            }
        }
        suf_at(i, &mut vs);
        suf_at(i + 1, &mut vs1);
        let x = data[i] as u64;
        for &u in &us {
            let row = u as usize * ns;
            for &v in &vs {
                h[row + v as usize] += 1.0;
            }
            for &v in &vs1 {
                *hs.entry(((u as u64) << 32) | (x << 24) | v as u64).or_insert(0) += 1;
            }
        }
    }
    println!(
        "  basis {np} prefixes (len<={lp}) x {ns} suffixes (len<={ls}); H_sigma nonzeros {}; counting {:.1}s",
        hs.len(),
        t0.elapsed().as_secs_f64()
    );
    let t1 = Instant::now();
    // scaling: rows by 1/sqrt(count(u)), columns by 1/sqrt(count(v))
    let rp: Vec<f64> = (0..np).map(|u| if scale { 1.0 / (h[u * ns] / total).sqrt().max(1e-12) } else { 1.0 }).collect();
    let cs: Vec<f64> = (0..ns).map(|v| if scale { 1.0 / (h[v] / total).sqrt().max(1e-12) } else { 1.0 }).collect();
    let mut ht = Mat::zeros(np, ns);
    for u in 0..np {
        for v in 0..ns {
            ht.d[u * ns + v] = h[u * ns + v] / total * rp[u] * cs[v];
        }
    }
    // SVD through the Gram matrix (tang-la symmetric eigen): H~^T H~ = V D^2 V^T
    let g = ht.t().mul(&ht);
    let (ev, vfull) = sym_eig_desc(&g);
    let kmax = kmax.min(ns).min(np);
    let d: Vec<f64> = ev.iter().take(kmax).map(|&x| x.max(0.0).sqrt()).collect();
    let mut vk = Mat::zeros(ns, kmax);
    for i in 0..ns {
        for j in 0..kmax {
            vk.d[i * kmax + j] = vfull.at(i, j);
        }
    }
    // left = D^-1 U^T Rp = D^-2 V^T H~^T Rp   (k x np)
    let hv = ht.mul(&vk); // np x k = U D
    let mut left = Mat::zeros(kmax, np);
    for j in 0..kmax {
        let dj2 = (d[j] * d[j]).max(1e-300);
        for u in 0..np {
            left.d[j * np + u] = hv.at(u, j) / dj2 * rp[u];
        }
    }
    // right = Cs V (ns x k)
    let mut right = vk.clone();
    for v in 0..ns {
        for j in 0..kmax {
            right.d[v * kmax + j] *= cs[v];
        }
    }
    println!("  eigen {:.1}s; top singular values {:?}", t1.elapsed().as_secs_f64(), &d[..d.len().min(8)]);
    let t2 = Instant::now();
    // per symbol: M = H_sigma right (np x k), A = left M
    let mut per: Vec<Vec<(u32, u32, f64)>> = vec![vec![]; V];
    for (&k, &c) in &hs {
        per[((k >> 24) & 127) as usize].push(((k >> 32) as u32, (k & 0xFFFFFF) as u32, c as f64 / total));
    }
    drop(hs);
    let mut ops = Vec::with_capacity(V);
    for x in 0..V {
        let mut m = Mat::zeros(np, kmax);
        for &(u, v, c) in &per[x] {
            let rr = right.row(v as usize);
            let mr = m.row_mut(u as usize);
            for j in 0..kmax {
                mr[j] += c * rr[j];
            }
        }
        ops.push(left.mul(&m));
    }
    // alpha^T = h_S^T right ; beta = left h_P
    let mut alpha = vec![0.0; kmax];
    for v in 0..ns {
        let c = h[v] / total;
        for j in 0..kmax {
            alpha[j] += c * right.at(v, j);
        }
    }
    let mut beta = vec![0.0; kmax];
    for j in 0..kmax {
        for u in 0..np {
            beta[j] += left.at(j, u) * h[u * ns] / total;
        }
    }
    let mut unigram = vec![1.0; V];
    for &b in data {
        unigram[b as usize] += 1.0;
    }
    let tot: f64 = unigram.iter().sum();
    unigram.iter_mut().for_each(|x| *x /= tot);
    println!("  operators {:.1}s", t2.elapsed().as_secs_f64());
    SpecLm { kmax, alpha, beta, ops, svals: d, unigram }
}

/// Rank-k predictor: operators are the leading k x k blocks.
pub struct Pred {
    k: usize,
    alpha: Vec<f64>,
    beta: Vec<f64>,
    ops: Vec<Vec<f64>>, // row-major k x k
    g: Vec<f64>,        // k x 128: column x = A_x beta
    unigram: Vec<f64>,
}

impl Pred {
    pub fn new(m: &SpecLm, k: usize) -> Self {
        let ops: Vec<Vec<f64>> = m
            .ops
            .iter()
            .map(|a| {
                let mut o = vec![0.0; k * k];
                for i in 0..k {
                    o[i * k..(i + 1) * k].copy_from_slice(&a.row(i)[..k]);
                }
                o
            })
            .collect();
        let beta = m.beta[..k].to_vec();
        let mut g = vec![0.0; k * V];
        for x in 0..V {
            for i in 0..k {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += ops[x][i * k + j] * beta[j];
                }
                g[i * V + x] = acc;
            }
        }
        Pred { k, alpha: m.alpha[..k].to_vec(), beta, ops, g, unigram: m.unigram.clone() }
    }
    fn start(&self) -> Vec<f64> {
        let z: f64 = self.alpha.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        self.alpha.iter().map(|a| a / z).collect()
    }
    /// raw scores q_x = s A_x beta (should sum to ~1 when s beta = 1)
    fn scores(&self, s: &[f64], q: &mut [f64]) {
        q.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..self.k {
            let si = s[i];
            let gr = &self.g[i * V..(i + 1) * V];
            for x in 0..V {
                q[x] += si * gr[x];
            }
        }
    }
    /// returns false when the state had to be reset
    fn advance(&self, s: &mut Vec<f64>, t: &mut Vec<f64>, x: u8) -> bool {
        let a = &self.ops[x as usize];
        t.iter_mut().for_each(|v| *v = 0.0);
        let k = self.k;
        for i in 0..k {
            let si = s[i];
            if si == 0.0 {
                continue;
            }
            let ar = &a[i * k..(i + 1) * k];
            for j in 0..k {
                t[j] += si * ar[j];
            }
        }
        let z: f64 = t.iter().zip(&self.beta).map(|(a, b)| a * b).sum();
        if !(z > 1e-12) || !z.is_finite() {
            *s = self.start();
            return false;
        }
        for j in 0..k {
            s[j] = t[j] / z;
        }
        true
    }
    /// -log2 p(y) with p = (1 - lam) * clip(q) / sum clip(q) + lam * unigram
    fn nll(&self, q: &[f64], y: u8, lam: f64) -> (f64, f64) {
        let mut pos = 0.0;
        let mut neg = 0.0;
        for &v in q {
            if v > 0.0 {
                pos += v
            } else {
                neg -= v
            }
        }
        let qy = q[y as usize].max(0.0);
        let p = if pos > 0.0 { qy / pos } else { 0.0 };
        (-((1.0 - lam) * p + lam * self.unigram[y as usize]).log2(), neg / (pos + neg).max(1e-300))
    }
    /// (bpc for each lambda, mean negative mass fraction, resets per 1000 bytes)
    pub fn eval_windows(&self, data: &[u8], wins: &[usize], len: usize, lams: &[f64]) -> (Vec<f64>, f64, f64) {
        let mut nll = vec![0.0; lams.len()];
        let (mut cnt, mut negm, mut resets) = (0usize, 0.0, 0usize);
        let mut q = vec![0.0; V];
        let mut t = vec![0.0; self.k];
        for &o in wins {
            let mut s = self.start();
            for i in 0..len {
                if !self.advance(&mut s, &mut t, data[o + i]) {
                    resets += 1;
                }
                self.scores(&s, &mut q);
                for (li, &lam) in lams.iter().enumerate() {
                    let (v, ng) = self.nll(&q, data[o + i + 1], lam);
                    nll[li] += v;
                    if li == 0 {
                        negm += ng;
                    }
                }
                cnt += 1;
            }
        }
        (
            nll.iter().map(|x| x / cnt as f64).collect(),
            negm / cnt as f64,
            resets as f64 * 1000.0 / cnt as f64,
        )
    }
}


/// Refinement tried once: keep the spectral state filter (closed form), replace the linear
/// read-out q_x = s A_x beta by a softmax read-out trained with Adam on [standardised s, 1].
fn refine(m: &SpecLm, k: usize, fit: &[u8], held: &[u8], val: &[u8], epochs: usize, n_train_win: usize) -> (f64, f64, usize) {
    let p = Pred::new(m, k);
    let d = k + 1;
    // feature statistics
    let sw = windows(fit, 300, 64, 11);
    let (mut mean, mut var) = (vec![0.0; k], vec![0.0; k]);
    let mut t = vec![0.0; k];
    let mut cnt = 0.0;
    let mut feats: Vec<Vec<f64>> = vec![];
    for &o in &sw {
        let mut s = p.start();
        for i in 0..64 {
            p.advance(&mut s, &mut t, fit[o + i]);
            feats.push(s.clone());
            cnt += 1.0;
        }
    }
    for f in &feats {
        for j in 0..k {
            mean[j] += f[j] / cnt;
        }
    }
    for f in &feats {
        for j in 0..k {
            var[j] += (f[j] - mean[j]).powi(2) / cnt;
        }
    }
    let istd: Vec<f64> = var.iter().map(|v| 1.0 / v.sqrt().max(1e-9)).collect();
    drop(feats);
    let feat = |s: &[f64], f: &mut [f64]| {
        for j in 0..k {
            f[j] = ((s[j] - mean[j]) * istd[j]).clamp(-6.0, 6.0);
        }
        f[k] = 1.0;
    };
    let mut w = vec![0.0f64; d * V];
    let (mut m1, mut m2) = (vec![0.0f64; d * V], vec![0.0f64; d * V]);
    let mut grad = vec![0.0f64; d * V];
    let logits = |w: &[f64], f: &[f64], z: &mut [f64]| {
        z.iter_mut().for_each(|x| *x = 0.0);
        for j in 0..d {
            let fj = f[j];
            if fj == 0.0 {
                continue;
            }
            let wr = &w[j * V..(j + 1) * V];
            for x in 0..V {
                z[x] += fj * wr[x];
            }
        }
        let mx = z.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let mut tot = 0.0;
        for x in z.iter_mut() {
            *x = (*x - mx).exp();
            tot += *x;
        }
        z.iter_mut().for_each(|x| *x /= tot);
    };
    let eval = |w: &[f64], data: &[u8], wins: &[usize]| -> f64 {
        let (mut nll, mut c) = (0.0, 0usize);
        let mut f = vec![0.0; d];
        let mut z = vec![0.0; V];
        let mut t = vec![0.0; k];
        for &o in wins {
            let mut s = p.start();
            for i in 0..64 {
                p.advance(&mut s, &mut t, data[o + i]);
                feat(&s, &mut f);
                logits(w, &f, &mut z);
                nll -= z[data[o + i + 1] as usize].max(1e-300).log2();
                c += 1;
            }
        }
        nll / c as f64
    };
    let tw = windows(fit, n_train_win, 64, 123);
    let bw = 4usize; // windows per step
    let steps_total = epochs * tw.len() / bw;
    let mut step = 0usize;
    let mut f = vec![0.0; d];
    let mut z = vec![0.0; V];
    for _ep in 0..epochs {
        for chunk in tw.chunks(bw) {
            grad.iter_mut().for_each(|x| *x = 0.0);
            let n = (chunk.len() * 64) as f64;
            for &o in chunk {
                let mut s = p.start();
                for i in 0..64 {
                    p.advance(&mut s, &mut t, fit[o + i]);
                    feat(&s, &mut f);
                    logits(&w, &f, &mut z);
                    z[fit[o + i + 1] as usize] -= 1.0;
                    for j in 0..d {
                        let fj = f[j] / n;
                        if fj == 0.0 {
                            continue;
                        }
                        let gr = &mut grad[j * V..(j + 1) * V];
                        for x in 0..V {
                            gr[x] += fj * z[x];
                        }
                    }
                }
            }
            step += 1;
            let frac = step as f64 / steps_total as f64;
            let lr = 0.003 * (0.05 + 0.95 * 0.5 * (1.0 + (std::f64::consts::PI * frac).cos()));
            let (b1, b2) = (0.9f64, 0.999f64);
            let c1 = 1.0 - b1.powi(step as i32);
            let c2 = 1.0 - b2.powi(step as i32);
            for i in 0..d * V {
                m1[i] = b1 * m1[i] + (1.0 - b1) * grad[i];
                m2[i] = b2 * m2[i] + (1.0 - b2) * grad[i] * grad[i];
                w[i] -= lr * (m1[i] / c1) / ((m2[i] / c2).sqrt() + 1e-8);
            }
        }
    }
    let hb = eval(&w, held, &windows(held, 1000, 64, 5));
    let vb = eval(&w, val, &windows(val, 5000, 64, 77));
    (hb, vb, steps_total)
}

/// Ground-truth check of the language-model pipeline: text sampled from a random HMM;
/// the spectral model at the true rank must reach the HMM's own bits per symbol.
fn hmm_check() {
    println!("seed | states | symbols | train symbols | true HMM bpc | spectral bpc at rank k-1, k, k+2 | unigram bpc");
    for seed in 0..5u64 {
        let mut rng = Rng::new(seed + 100);
        let (k, nsym) = (3 + seed as usize % 3, 6usize);
        let row = |n: usize, rng: &mut Rng, sharp: f64| -> Vec<f64> {
            let v: Vec<f64> = (0..n).map(|_| rng.unit().powf(sharp) + 0.01).collect();
            let t: f64 = v.iter().sum();
            v.iter().map(|x| x / t).collect()
        };
        let trans: Vec<Vec<f64>> = (0..k).map(|_| row(k, &mut rng, 3.0)).collect();
        let emit: Vec<Vec<f64>> = (0..k).map(|_| row(nsym, &mut rng, 4.0)).collect();
        let draw = |p: &[f64], rng: &mut Rng| -> usize {
            let mut u = rng.unit();
            for (i, &x) in p.iter().enumerate() {
                if u < x {
                    return i;
                }
                u -= x;
            }
            p.len() - 1
        };
        let n = 2_000_000;
        let mut st = 0usize;
        let mut data = Vec::with_capacity(n);
        for _ in 0..n {
            data.push(draw(&emit[st], &mut rng) as u8);
            st = draw(&trans[st], &mut rng);
        }
        let (fit, val) = data.split_at(n * 9 / 10);
        // stationary distribution
        let mut pi = vec![1.0 / k as f64; k];
        for _ in 0..2000 {
            let mut q = vec![0.0; k];
            for i in 0..k {
                for j in 0..k {
                    q[j] += pi[i] * trans[i][j];
                }
            }
            pi = q;
        }
        let wins = windows(val, 2000, 64, 77);
        // true model: predict val[o+i+1] after seeing val[o..=o+i], belief starts stationary
        let (mut nll, mut cnt) = (0.0, 0usize);
        for &o in &wins {
            let mut b = pi.clone();
            for i in 0..64 {
                let x = val[o + i] as usize;
                let mut nb = vec![0.0; k];
                let mut z = 0.0;
                for s in 0..k {
                    let w = b[s] * emit[s][x];
                    z += w;
                    for j in 0..k {
                        nb[j] += w * trans[s][j];
                    }
                }
                nb.iter_mut().for_each(|v| *v /= z);
                b = nb;
                let y = val[o + i + 1] as usize;
                let p: f64 = (0..k).map(|s| b[s] * emit[s][y]).sum();
                nll -= p.log2();
                cnt += 1;
            }
        }
        let truth = nll / cnt as f64;
        let m = train_spectral(fit, 43, 43, 2, 2, k + 2, false);
        let mut res = vec![];
        for kk in [k - 1, k, k + 2] {
            let p = Pred::new(&m, kk);
            let (b, _, _) = p.eval_windows(val, &wins, 64, &[1e-6]);
            res.push(b[0]);
        }
        let mut uni = vec![0.0; nsym];
        for &b in fit {
            uni[b as usize] += 1.0 / fit.len() as f64;
        }
        let ub: f64 = -val.iter().map(|&b| uni[b as usize].log2()).sum::<f64>() / val.len() as f64;
        println!("{seed} | {k} | {nsym} | {} | {truth:.4} | {:.4} {:.4} {:.4} | {ub:.4}", fit.len(), res[0], res[1], res[2]);
    }
}

pub fn run(args: &[String]) {
    if args.first().map(|s| s.as_str()) == Some("hmmcheck") {
        return hmm_check();
    }
    let (train, val) = load();
    let mut log = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open("/tmp/opencode/threads3/spectral/spectral_lm.jsonl")
        .unwrap();
    println!("corpus: train {} bytes, val {} bytes", train.len(), val.len());
    match args.first().map(|s| s.as_str()) {
        Some("ngram") => run_ngram(&train, &val, &mut log),
        Some("spectral") => {
            let g = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
            let (np, ns, lp, ls) = (g(1, 1024), g(2, 1024), g(3, 4), g(4, 4));
            let scale = g(5, 1) == 1;
            let ranks: Vec<usize> = args.get(6).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![16, 32, 64, 128, 256]);
            let kmax = *ranks.iter().max().unwrap();
            // hold out the last 200k training bytes to choose the smoothing weight
            let fit = &train[..train.len() - 200_000];
            let held = &train[train.len() - 200_000..];
            let t0 = Instant::now();
            let m = train_spectral(fit, np, ns, lp, ls, kmax, scale);
            let secs = t0.elapsed().as_secs_f64();
            let lams = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3];
            let hw = windows(held, 1000, 64, 5);
            let vw = windows(&val, 5000, 64, 77);
            println!("rank | params (128 k^2 + 2k) | lambda (chosen on held-out train) | held bpc | VAL bpc win64 | negative mass | resets /1000 bytes | VAL bpc with lambda=0.001..0.3");
            for &k in &ranks {
                let p = Pred::new(&m, k.min(m.kmax));
                let (hb, _, _) = p.eval_windows(held, &hw, 64, &lams);
                let best = (0..lams.len()).min_by(|&a, &b| hb[a].partial_cmp(&hb[b]).unwrap()).unwrap();
                let (vb, negm, resets) = p.eval_windows(&val, &vw, 64, &lams);
                println!(
                    "{k} | {} | {} | {:.4} | {:.4} | {:.4} | {:.2} | {:.3?}",
                    V * k * k + 2 * k,
                    lams[best],
                    hb[best],
                    vb[best],
                    negm,
                    resets,
                    vb
                );
                writeln!(
                    log,
                    "{{\"model\":\"spectral\",\"np\":{np},\"ns\":{ns},\"lp\":{lp},\"ls\":{ls},\"scale\":{scale},\"rank\":{k},\"params\":{},\"lambda\":{},\"held_bpc\":{},\"val_bpc_win64\":{},\"neg_mass\":{},\"resets_per_1000\":{},\"train_seconds\":{}}}",
                    V * k * k + 2 * k, lams[best], hb[best], vb[best], negm, resets, secs
                )
                .unwrap();
            }
        }
        Some("refine") => {
            let g = |i: usize, d: usize| args.get(i).and_then(|s| s.parse().ok()).unwrap_or(d);
            let (np, ns, lp, ls) = (g(1, 1024), g(2, 1024), g(3, 4), g(4, 4));
            let ranks: Vec<usize> = args.get(5).map(|s| s.split(',').map(|x| x.parse().unwrap()).collect()).unwrap_or(vec![64, 128]);
            let (epochs, nwin) = (g(6, 2), g(7, 20000));
            let fit = &train[..train.len() - 200_000];
            let held = &train[train.len() - 200_000..];
            let m = train_spectral(fit, np, ns, lp, ls, *ranks.iter().max().unwrap(), true);
            println!("rank | read-out params | Adam steps (4 windows of 64 each) | held bpc | VAL bpc win64 | seconds");
            for &k in &ranks {
                let t0 = Instant::now();
                let (hb, vb, steps) = refine(&m, k, fit, held, &val, epochs, nwin);
                println!("{k} | {} | {steps} | {hb:.4} | {vb:.4} | {:.0}", (k + 1) * V, t0.elapsed().as_secs_f64());
                writeln!(
                    log,
                    "{{\"model\":\"spectral+softmax\",\"np\":{np},\"ns\":{ns},\"lp\":{lp},\"ls\":{ls},\"rank\":{k},\"steps\":{steps},\"held_bpc\":{hb},\"val_bpc_win64\":{vb}}}"
                )
                .unwrap();
            }
        }
        _ => eprintln!("usage: lm ngram | lm spectral [np ns lp ls scale(0/1) ranks,comma]"),
    }
}
