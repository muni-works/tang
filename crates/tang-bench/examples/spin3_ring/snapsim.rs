//! Host-side (f64) run of the pure cascade automaton (`LM_LAYERS=1 LM_CASC=1|2
//! LM_SREAD=2`) with the frames SNAPPED to a finite set between tokens
//! (`LM_SNAPSIM=1`).
//!
//! The model in that configuration is a finite-state machine candidate: per
//! token, level j reads `h_j = silu(W1a_j·ψ_t + Σ_{i<j} W1b_{j,i}·S^i_{t−1} + b_j)`,
//! turns its frame by the rotor of `(u_j, v_j)` and resets it when the hard
//! gate fires; the output is `normalize(F^j_t·a_j)` through a linear head.
//! The codebook of level j is the set of frames seen on training-length
//! strings (leader clustering, Frobenius radius `LM_SNAP_EPS`); with the snap
//! on, every `F^j_t` is replaced by its nearest codebook entry before it is
//! used again.
use super::tasks::Sample;
use super::*;

const CAP: f64 = super::ir::CAP;

pub struct Sim {
    d: usize,
    f: usize,
    n: usize,
    m: usize,
    vocab: usize,
    cut: bool,
    hard: bool,
    snap: usize,
    emb: Vec<f64>,
    cu0: Vec<f64>,
    cv0: Vec<f64>,
    w1a: Vec<f64>,
    w1b: Vec<f64>,
    b1: Vec<f64>,
    cu: Vec<f64>,
    cv: Vec<f64>,
    wr: Vec<f64>,
    br: Vec<f64>,
    ca: Vec<f64>,
    wh: Vec<f64>,
    bh: Vec<f64>,
    /// per level: codebook of frames (`n·n` each)
    pub books: Vec<Vec<Vec<f64>>>,
}

impl Sim {
    pub fn new(cfg: &Cfg, params: &[Vec<f64>], vocab: usize) -> Self {
        let o = cfg.opts();
        assert!(cfg.layers == 1 && o.casc > 0 && o.sread == 2 && !o.connf, "snap sim: 1 layer, casc, sread 2");
        let (d, f) = (cfg.dim, cfg.fibers);
        let l = params.len();
        let c = &params[l - 10..l - 2];
        Self {
            d,
            f,
            n: d / f,
            m: o.casc_hidden,
            vocab,
            cut: o.casc == 2,
            hard: o.hard,
            snap: o.snap,
            emb: params[0].clone(),
            cu0: params[1].clone(),
            cv0: params[2].clone(),
            w1a: c[0].clone(),
            w1b: c[1].clone(),
            b1: c[2].clone(),
            cu: c[3].clone(),
            cv: c[4].clone(),
            wr: c[5].clone(),
            br: c[6].clone(),
            ca: c[7].clone(),
            wh: params[l - 2].clone(),
            bh: params[l - 1].clone(),
            books: vec![Vec::new(); f],
        }
    }

    fn psi(&self, tok: usize) -> Vec<f64> {
        let (d, n) = (self.d, self.n);
        let mut p = self.emb[tok * d..(tok + 1) * d].to_vec();
        for c in p.chunks_mut(n) {
            let s: f64 = c.iter().map(|v| v * v).sum();
            let k = 1.0 / (s + 1e-12).sqrt();
            c.iter_mut().for_each(|v| *v *= k);
        }
        p
    }

    fn nearest(&self, j: usize, fr: &[f64]) -> (usize, f64) {
        let mut best = (0usize, f64::INFINITY);
        for (k, c) in self.books[j].iter().enumerate() {
            let dist: f64 = c.iter().zip(fr).map(|(a, b)| (a - b) * (a - b)).sum();
            if dist < best.1 {
                best = (k, dist);
            }
        }
        (best.0, best.1.sqrt())
    }

    /// Runs one string. `mode`: 0 plain, 1 collect frames into the codebooks
    /// (radius `eps`, at most `cap` entries per level), 2 snap to the codebooks.
    /// Returns (per-token correct flags by the trainer's rule `nll < ln 2`,
    /// largest snap distance).
    pub fn run(&mut self, x: &[f32], y: &[f32], mode: u8, eps: f64, cap: usize) -> (Vec<bool>, f64) {
        let (d, f, n, m) = (self.d, self.f, self.n, self.m);
        let mut frames: Vec<Vec<f64>> = vec![Vec::new(); f];
        let mut s_prev: Vec<Vec<f64>> = vec![vec![0.0; n]; f];
        let mut psi_prev = vec![0.0; d];
        let mut ok = Vec::with_capacity(x.len());
        let mut worst = 0.0f64;
        let step = if self.snap > 0 { 2.0 * std::f64::consts::PI / self.snap as f64 } else { 0.0 };
        for (t, (&tok, &tgt)) in x.iter().zip(y).enumerate() {
            let psi = self.psi(tok as usize);
            let lin = |w: &[f64]| -> Vec<f64> {
                (0..d).map(|r| (0..d).map(|c| w[r * d + c] * psi[c]).sum()).collect()
            };
            let (u0, v0) = (lin(&self.cu0), lin(&self.cv0));
            let mut s_now: Vec<Vec<f64>> = Vec::with_capacity(f);
            let mut out = vec![0.0; d];
            for j in 0..f {
                let mut h = vec![0.0; m];
                for (k, hk) in h.iter_mut().enumerate() {
                    let mut pre = self.b1[j * m + k];
                    for c in 0..d {
                        pre += self.w1a[(j * m + k) * d + c] * psi[c];
                    }
                    for i in 0..j {
                        for c in 0..n {
                            let lower = if self.cut { psi_prev[i * n + c] } else { s_prev[i][c] };
                            pre += self.w1b[(j * m + k) * d + i * n + c] * lower;
                        }
                    }
                    *hk = pre / (1.0 + (-pre).exp());
                }
                let mut u = u0[j * n..(j + 1) * n].to_vec();
                let mut v = v0[j * n..(j + 1) * n].to_vec();
                for r in 0..n {
                    for k in 0..m {
                        u[r] += self.cu[(j * n + r) * m + k] * h[k];
                        v[r] += self.cv[(j * n + r) * m + k] * h[k];
                    }
                }
                let z: f64 = (0..m).map(|k| self.wr[j * m + k] * h[k]).sum::<f64>() + self.br[j];
                let mut r = 1.0 / (1.0 + (-z).exp());
                if self.hard {
                    r = if r > 0.5 { 1.0 } else { 0.0 };
                }
                let dot = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(p, q)| p * q).sum::<f64>();
                let (uu, vv, uv) = (dot(&u, &u), dot(&v, &v), dot(&u, &v));
                let w2 = uu * vv - uv * uv;
                let big = w2 > 1e-8;
                let w2s = if big { w2 } else { 1e-8 };
                let w = w2s.sqrt();
                let mut phi = CAP * (w / CAP).atan();
                let (s1, s2) = if self.snap > 0 {
                    phi = (phi / step + 0.5).floor() * step;
                    let hs = (phi * 0.5).sin();
                    (phi.sin() / w, 2.0 * hs * hs / w2s)
                } else if big {
                    let hs = (phi * 0.5).sin();
                    (phi.sin() / w, 2.0 * hs * hs / w2s)
                } else {
                    let ic = 1.0 / (CAP * CAP);
                    (1.0 - (1.0 / 6.0 + ic / 3.0) * w2, 0.5 - (1.0 / 24.0 + ic / 3.0) * w2)
                };
                let mut rot = vec![0.0; n * n];
                for a in 0..n {
                    for b in 0..n {
                        rot[a * n + b] = (a == b) as u8 as f64
                            + (s2 * uv - s1) * u[a] * v[b]
                            + (s2 * uv + s1) * v[a] * u[b]
                            - s2 * vv * u[a] * u[b]
                            - s2 * uu * v[a] * v[b];
                    }
                }
                let mut fr = if t == 0 {
                    rot
                } else {
                    let prev = &frames[j];
                    let mut nf = vec![0.0; n * n];
                    for a in 0..n {
                        for b in 0..n {
                            let mut acc = 0.0;
                            for k in 0..n {
                                acc += rot[a * n + k] * prev[k * n + b];
                            }
                            nf[a * n + b] = (1.0 - r) * acc + r * rot[a * n + b];
                        }
                    }
                    nf
                };
                match mode {
                    1 => {
                        let (_, dist) = self.nearest(j, &fr);
                        if dist > eps && self.books[j].len() < cap {
                            self.books[j].push(fr.clone());
                        }
                    }
                    2 => {
                        let (k, dist) = self.nearest(j, &fr);
                        worst = worst.max(dist);
                        fr = self.books[j][k].clone();
                    }
                    _ => {}
                }
                let mut s: Vec<f64> = (0..n)
                    .map(|a| (0..n).map(|k| fr[a * n + k] * self.ca[j * n + k]).sum())
                    .collect();
                s_now.push(s.clone());
                let sq: f64 = s.iter().map(|v| v * v).sum();
                let k = 1.0 / (sq + 1e-12).sqrt();
                s.iter_mut().for_each(|v| *v *= k);
                out[j * n..(j + 1) * n].copy_from_slice(&s);
                frames[j] = fr;
            }
            s_prev = s_now;
            psi_prev = psi;
            let logits: Vec<f64> = (0..self.vocab)
                .map(|c| (0..d).map(|k| self.wh[c * d + k] * out[k]).sum::<f64>() + self.bh[c])
                .collect();
            let mx = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let lse = mx + logits.iter().map(|l| (l - mx).exp()).sum::<f64>().ln();
            ok.push(lse - logits[tgt as usize] < std::f64::consts::LN_2);
        }
        (ok, worst)
    }

    /// (token accuracy, string accuracy, largest snap distance) of a set.
    pub fn score(&mut self, set: &[Sample], snap: bool) -> (f64, f64, f64) {
        let (mut right, mut total, mut strings, mut worst) = (0usize, 0usize, 0usize, 0.0f64);
        for s in set {
            let (ok, w) = self.run(&s.x, &s.y, if snap { 2 } else { 0 }, 0.0, 0);
            right += ok.iter().filter(|v| **v).count();
            total += ok.len();
            strings += ok.iter().all(|v| *v) as usize;
            worst = worst.max(w);
        }
        (right as f64 / total.max(1) as f64, strings as f64 / set.len().max(1) as f64, worst)
    }
}
