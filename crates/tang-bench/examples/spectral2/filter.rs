//! The state-dependent-turn filter: q' = W_x^T phi(q), phi(q) = [1, q, RFF(q)].
//! W_x per input symbol, learned by ridge regression (closed form) on predictive-state targets,
//! shrunk toward a shared W_0; online by RLS. r = 0 gives the plain affine (token-only) turn.
#![allow(dead_code)]
use crate::la::*;

#[derive(Clone)]
pub struct Filter {
    pub d: usize,
    pub r: usize,
    pub nsym: usize,
    pub omega: Vec<f64>, // r x d (already divided by sigma)
    pub phase: Vec<f64>,
    pub w: Vec<Vec<f64>>, // nsym x (dphi x d)
}

impl Filter {
    pub fn new(d: usize, r: usize, nsym: usize, sigma: f64, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let omega = (0..r * d).map(|_| rng.normal() / sigma).collect();
        let phase = (0..r).map(|_| rng.unit() * 2.0 * std::f64::consts::PI).collect();
        let dphi = if r == 0 { 1 + d } else { 1 + r };
        Filter { d, r, nsym, omega, phase, w: vec![vec![0.0; dphi * d]; nsym] }
    }
    pub fn dphi(&self) -> usize {
        if self.r == 0 { 1 + self.d } else { 1 + self.r }
    }
    pub fn params(&self) -> usize {
        self.nsym * self.dphi() * self.d + self.r * (self.d + 1)
    }
    #[inline]
    pub fn phi(&self, q: &[f64], out: &mut [f64]) {
        let d = self.d;
        out[0] = 1.0;
        // phi = [1, q] (affine, r = 0) or [1, RFF(q)] (bounded, so the state stays bounded)
        if self.r == 0 {
            out[1..1 + d].copy_from_slice(q);
            return;
        }
        let s = (2.0 / self.r.max(1) as f64).sqrt();
        for k in 0..self.r {
            let w = &self.omega[k * d..(k + 1) * d];
            let z: f64 = w.iter().zip(q).map(|(a, b)| a * b).sum::<f64>() + self.phase[k];
            out[1 + k] = s * z.cos();
        }
    }
    #[inline]
    pub fn step(&self, phi: &[f64], x: usize, q: &mut [f64]) {
        vecmat(phi, &self.w[x], self.d, q);
    }
}

/// Sufficient statistics for the per-symbol ridge.
pub struct FStats {
    pub dphi: usize,
    pub d: usize,
    pub g: Vec<Vec<f64>>,
    pub c: Vec<Vec<f64>>,
    pub n: Vec<u64>,
}
impl FStats {
    pub fn new(nsym: usize, dphi: usize, d: usize) -> Self {
        FStats { dphi, d, g: vec![vec![0.0; dphi * dphi]; nsym], c: vec![vec![0.0; dphi * d]; nsym], n: vec![0; nsym] }
    }
    #[inline]
    pub fn add(&mut self, phi: &[f64], x: usize, target: &[f64]) {
        syr(&mut self.g[x], phi, 1.0);
        ger(&mut self.c[x], phi, target);
        self.n[x] += 1;
    }
    pub fn merge(&mut self, o: &FStats) {
        for x in 0..self.g.len() {
            self.g[x].iter_mut().zip(&o.g[x]).for_each(|(a, b)| *a += b);
            self.c[x].iter_mut().zip(&o.c[x]).for_each(|(a, b)| *a += b);
            self.n[x] += o.n[x];
        }
    }
    /// W_0 from pooled stats (ridge lam0), then W_x = W_0 + ridge(G_x, C_x - G_x W_0, lam).
    pub fn solve(&self, f: &mut Filter, lam0: f64, lam: f64) {
        let (n, d) = (self.dphi, self.d);
        let pen = vec![1.0; n];
        let mut g = vec![0.0; n * n];
        let mut c = vec![0.0; n * d];
        let tot: u64 = self.n.iter().sum();
        for x in 0..self.g.len() {
            g.iter_mut().zip(&self.g[x]).for_each(|(a, b)| *a += b);
            c.iter_mut().zip(&self.c[x]).for_each(|(a, b)| *a += b);
        }
        // lam0: relative to the mean diagonal of G; lam: pseudo-samples of shrinkage toward W0
        let trg: f64 = (0..n).map(|i| g[i * n + i]).sum::<f64>() / n as f64;
        let w0 = ridge(&g, &c, n, d, lam0 * trg, &pen);
        let _ = tot;
        for x in 0..self.g.len() {
            if self.n[x] == 0 {
                f.w[x] = w0.clone();
                continue;
            }
            // residual target: C_x - G_x W0
            let mut cr = self.c[x].clone();
            for i in 0..n {
                let gi = &self.g[x][i * n..(i + 1) * n];
                for j in 0..d {
                    let mut s = 0.0;
                    for k in 0..n {
                        s += gi[k] * w0[k * d + j];
                    }
                    cr[i * d + j] -= s;
                }
            }
            let trx: f64 = (0..n).map(|i| self.g[x][i * n + i]).sum::<f64>() / (n as f64 * self.n[x] as f64);
            let dw = ridge(&self.g[x], &cr, n, d, lam * trx, &pen);
            f.w[x] = w0.iter().zip(&dw).map(|(a, b)| a + b).collect();
        }
    }
}

/// Linear readout from phi (dphi) to V classes (one-hot targets).
#[derive(Clone)]
pub struct Readout {
    pub dphi: usize,
    pub v: usize,
    pub r: Vec<f64>, // dphi x v
}
pub struct RStats {
    pub dphi: usize,
    pub v: usize,
    pub g: Vec<f64>,
    pub c: Vec<f64>,
    pub n: u64,
}
impl RStats {
    pub fn new(dphi: usize, v: usize) -> Self {
        RStats { dphi, v, g: vec![0.0; dphi * dphi], c: vec![0.0; dphi * v], n: 0 }
    }
    #[inline]
    pub fn add(&mut self, phi: &[f64], y: usize) {
        syr(&mut self.g, phi, 1.0);
        for i in 0..self.dphi {
            self.c[i * self.v + y] += phi[i];
        }
        self.n += 1;
    }
    pub fn merge(&mut self, o: &RStats) {
        self.g.iter_mut().zip(&o.g).for_each(|(a, b)| *a += b);
        self.c.iter_mut().zip(&o.c).for_each(|(a, b)| *a += b);
        self.n += o.n;
    }
    pub fn solve(&self, lam: f64) -> Readout {
        let pen = vec![1.0; self.dphi];
        let n = self.dphi;
        let tr: f64 = (0..n).map(|i| self.g[i * n + i]).sum::<f64>() / n as f64;
        Readout { dphi: self.dphi, v: self.v, r: ridge(&self.g, &self.c, self.dphi, self.v, lam * tr, &pen) }
    }
}
impl Readout {
    #[inline]
    pub fn scores(&self, phi: &[f64], out: &mut [f64]) {
        vecmat(phi, &self.r, self.v, out);
    }
}
/// clipped linear scores -> probabilities: p ∝ max(s, eps)
#[inline]
pub fn clip_prob(s: &[f64], y: usize, eps: f64) -> f64 {
    let z: f64 = s.iter().map(|&a| a.max(eps)).sum();
    s[y].max(eps) / z
}
