//! Spectral learning of (vector-valued) weighted automata from Hankel blocks.
//!
//! f(x) in R^C,  f(x) = alpha^T A_{x1} ... A_{xn} B,   B: k x C.
//! Hankel H[p, (s, c)] = f_c(p s);  H_sigma[p, (s, c)] = f_c(p sigma s).
//! With H = U D V^T (rank k):  A_sigma = (H V)^+ H_sigma V = D^-1 U^T H_sigma V,
//! alpha^T = H[lambda, :] V,  B = (H V)^+ H[:, (lambda, .)].
#![allow(dead_code)]
use crate::la::{svd, Mat};
use std::collections::HashMap;

#[derive(Clone)]
pub struct Wfa {
    pub k: usize,
    pub ncls: usize,
    pub alpha: Vec<f64>,
    pub ops: Vec<Mat>,
    pub beta: Mat,
}

impl Wfa {
    pub fn eval(&self, x: &[u8]) -> Vec<f64> {
        let mut s = self.alpha.clone();
        let mut t = vec![0.0; self.k];
        for &c in x {
            self.ops[c as usize].vecmul(&s, &mut t);
            std::mem::swap(&mut s, &mut t);
        }
        let mut o = vec![0.0; self.ncls];
        self.beta.vecmul(&s, &mut o);
        o
    }
}

pub struct Hankel {
    pub ncls: usize,
    pub prefixes: Vec<Vec<u8>>,
    pub suffixes: Vec<Vec<u8>>,
    pub h: Mat,
    pub hs: Vec<Mat>,
}

/// Fill Hankel blocks from an oracle returning f(w) in R^C. prefixes[0] and suffixes[0]
/// must be the empty string.
pub fn build_hankel(
    prefixes: &[Vec<u8>],
    suffixes: &[Vec<u8>],
    nsym: usize,
    ncls: usize,
    f: &mut dyn FnMut(&[u8]) -> Vec<f64>,
) -> Hankel {
    assert!(prefixes[0].is_empty() && suffixes[0].is_empty());
    let (np, ns) = (prefixes.len(), suffixes.len());
    let mut h = Mat::zeros(np, ns * ncls);
    let mut hs = vec![Mat::zeros(np, ns * ncls); nsym];
    let mut w = Vec::new();
    for (i, p) in prefixes.iter().enumerate() {
        for (j, s) in suffixes.iter().enumerate() {
            w.clear();
            w.extend_from_slice(p);
            w.extend_from_slice(s);
            let v = f(&w);
            h.row_mut(i)[j * ncls..(j + 1) * ncls].copy_from_slice(&v);
            for x in 0..nsym {
                w.clear();
                w.extend_from_slice(p);
                w.push(x as u8);
                w.extend_from_slice(s);
                let v = f(&w);
                hs[x].row_mut(i)[j * ncls..(j + 1) * ncls].copy_from_slice(&v);
            }
        }
    }
    Hankel { ncls, prefixes: prefixes.to_vec(), suffixes: suffixes.to_vec(), h, hs }
}

pub enum Rank {
    Tol(f64),
    Fixed(usize),
    /// largest ratio s_i / s_{i+1} among i < max
    Gap(usize),
}

pub fn pick_rank(s: &[f64], r: &Rank) -> usize {
    match r {
        Rank::Tol(t) => s.iter().filter(|&&x| x > t * s[0]).count().max(1),
        Rank::Fixed(k) => (*k).min(s.len()),
        Rank::Gap(max) => {
            let mut best = (0.0, 1);
            for i in 0..(*max).min(s.len() - 1) {
                let g = s[i] / s[i + 1].max(1e-300);
                if g > best.0 {
                    best = (g, i + 1);
                }
            }
            best.1
        }
    }
}

/// Returns the automaton, the singular values of H, and the state rows (H V) of the prefixes.
pub fn spectral(hk: &Hankel, rank: &Rank) -> (Wfa, Vec<f64>, Mat) {
    let (u, s, v) = svd(&hk.h);
    let k = pick_rank(&s, rank);
    let (np, nc) = (hk.h.r, hk.h.c);
    // Vk: nc x k ; left = D^-1 U^T : k x np
    let mut vk = Mat::zeros(nc, k);
    for i in 0..nc {
        for j in 0..k {
            vk.d[i * k + j] = v.at(i, j);
        }
    }
    let mut left = Mat::zeros(k, np);
    for j in 0..k {
        for i in 0..np {
            left.d[j * np + i] = u.at(i, j) / s[j];
        }
    }
    let ops: Vec<Mat> = hk.hs.iter().map(|hx| left.mul(&hx.mul(&vk))).collect();
    let hv = hk.h.mul(&vk);
    let alpha = hv.row(0).to_vec();
    let mut hl = Mat::zeros(np, hk.ncls);
    for i in 0..np {
        hl.row_mut(i).copy_from_slice(&hk.h.row(i)[..hk.ncls]);
    }
    let beta = left.mul(&hl);
    (Wfa { k, ncls: hk.ncls, alpha, ops, beta }, s, hv)
}

// ---------------------------------------------------------------------------------------
// Basis selection by closure (query model, in the style of L* for multiplicity automata).
// ---------------------------------------------------------------------------------------

struct Ortho {
    q: Vec<Vec<f64>>,
}
impl Ortho {
    /// Residual norm of v against the span; adds it when above tol.
    fn try_add(&mut self, v: &[f64], tol: f64) -> bool {
        let mut r = v.to_vec();
        for _ in 0..2 {
            for b in &self.q {
                let d: f64 = b.iter().zip(&r).map(|(x, y)| x * y).sum();
                for (ri, bi) in r.iter_mut().zip(b) {
                    *ri -= d * bi;
                }
            }
        }
        let n = r.iter().map(|x| x * x).sum::<f64>().sqrt();
        if n <= tol {
            return false;
        }
        r.iter_mut().for_each(|x| *x /= n);
        self.q.push(r);
        true
    }
}

pub struct Basis {
    pub prefixes: Vec<Vec<u8>>,
    pub suffixes: Vec<Vec<u8>>,
}

/// Grow prefixes (rows) and suffixes (columns) while the Hankel rank grows.
pub fn closure_basis(
    nsym: usize,
    ncls: usize,
    f: &mut dyn FnMut(&[u8]) -> Vec<f64>,
    extra_suffixes: &[Vec<u8>],
    cap: usize,
) -> Basis {
    let tol = 1e-7;
    let mut p: Vec<Vec<u8>> = vec![vec![]];
    let mut s: Vec<Vec<u8>> = vec![vec![]];
    for e in extra_suffixes {
        if !s.contains(e) {
            s.push(e.clone());
        }
    }
    let row = |p: &[u8], s: &[Vec<u8>], f: &mut dyn FnMut(&[u8]) -> Vec<f64>| -> Vec<f64> {
        let mut r = Vec::with_capacity(s.len() * ncls);
        let mut w = Vec::new();
        for sx in s {
            w.clear();
            w.extend_from_slice(p);
            w.extend_from_slice(sx);
            r.extend(f(&w));
        }
        r
    };
    let cols = |sx: &[u8], p: &[Vec<u8>], f: &mut dyn FnMut(&[u8]) -> Vec<f64>| -> Vec<Vec<f64>> {
        let mut c = vec![Vec::with_capacity(p.len()); ncls];
        let mut w = Vec::new();
        for px in p {
            w.clear();
            w.extend_from_slice(px);
            w.extend_from_slice(sx);
            let v = f(&w);
            for (ci, vi) in c.iter_mut().zip(v) {
                ci.push(vi);
            }
        }
        c
    };
    loop {
        let mut changed = false;
        // rows
        let mut qr = Ortho { q: vec![] };
        let mut keep = vec![];
        for px in &p {
            if qr.try_add(&row(px, &s, f), tol) || px.is_empty() {
                keep.push(px.clone());
            }
        }
        p = keep;
        let mut i = 0;
        while i < p.len() && p.len() < cap {
            for x in 0..nsym {
                let mut cand = p[i].clone();
                cand.push(x as u8);
                if p.contains(&cand) {
                    continue;
                }
                if qr.try_add(&row(&cand, &s, f), tol) {
                    p.push(cand);
                    changed = true;
                }
            }
            i += 1;
        }
        // columns
        let mut qc = Ortho { q: vec![] };
        for sx in &s {
            for c in cols(sx, &p, f) {
                qc.try_add(&c, tol);
            }
        }
        let mut j = 0;
        while j < s.len() && s.len() < cap {
            for x in 0..nsym {
                let mut cand = vec![x as u8];
                cand.extend_from_slice(&s[j]);
                if s.contains(&cand) {
                    continue;
                }
                let mut added = false;
                for c in cols(&cand, &p, f) {
                    added |= qc.try_add(&c, tol);
                }
                if added {
                    s.push(cand);
                    changed = true;
                }
            }
            j += 1;
        }
        if !changed {
            // joint look-ahead: rows and columns extended by one symbol at the same time
            // (needed when a new state only shows with a new suffix, e.g. nested brackets)
            let mut p2 = p.clone();
            for px in &p {
                for x in 0..nsym {
                    let mut c = px.clone();
                    c.push(x as u8);
                    if !p2.contains(&c) {
                        p2.push(c);
                    }
                }
            }
            let mut s2 = s.clone();
            for sx in &s {
                for x in 0..nsym {
                    let mut c = vec![x as u8];
                    c.extend_from_slice(sx);
                    if !s2.contains(&c) {
                        s2.push(c);
                    }
                }
            }
            let mut q = Ortho { q: vec![] };
            let mut keep = vec![];
            for px in &p2 {
                if q.try_add(&row(px, &s2, f), tol) {
                    keep.push(px.clone());
                }
            }
            if keep.len() > p.len() && p.len() < cap {
                p = keep;
                // keep only suffixes that add column rank
                let mut qc = Ortho { q: vec![] };
                let mut ks = vec![];
                for sx in &s2 {
                    let mut added = false;
                    for c in cols(sx, &p, f) {
                        added |= qc.try_add(&c, tol);
                    }
                    if added || sx.is_empty() {
                        ks.push(sx.clone());
                    }
                }
                s = ks;
                continue;
            }
            break;
        }
    }
    Basis { prefixes: p, suffixes: s }
}

pub fn all_strings(nsym: usize, maxlen: usize) -> Vec<Vec<u8>> {
    let mut out: Vec<Vec<u8>> = vec![vec![]];
    let mut lo = 0;
    for _ in 0..maxlen {
        let hi = out.len();
        for i in lo..hi {
            for x in 0..nsym {
                let mut w = out[i].clone();
                w.push(x as u8);
                out.push(w);
            }
        }
        lo = hi;
    }
    out
}

// ---------------------------------------------------------------------------------------
// Cures for drift
// ---------------------------------------------------------------------------------------

/// Deterministic automaton read off a WFA: breadth-first over states, merging states whose
/// vectors are closer than `tau` (rows of a 0/1-valued Hankel that differ, differ by >= 1).
pub struct Extracted {
    pub n: usize,
    pub nsym: usize,
    pub delta: Vec<u32>,
    pub out: Vec<u16>,
}

pub fn extract_dfa(w: &Wfa, tau: f64, cap: usize) -> Option<Extracted> {
    let nsym = w.ops.len();
    let mut states: Vec<Vec<f64>> = vec![w.alpha.clone()];
    let mut delta: Vec<u32> = vec![];
    let mut t = vec![0.0; w.k];
    let mut i = 0;
    while i < states.len() {
        for x in 0..nsym {
            w.ops[x].vecmul(&states[i], &mut t);
            let mut best = (f64::INFINITY, 0usize);
            for (j, s) in states.iter().enumerate() {
                let d: f64 = s.iter().zip(&t).map(|(a, b)| (a - b) * (a - b)).sum();
                if d < best.0 {
                    best = (d, j);
                }
            }
            if best.0.sqrt() < tau {
                delta.push(best.1 as u32);
            } else {
                if states.len() >= cap {
                    return None;
                }
                delta.push(states.len() as u32);
                states.push(t.clone());
            }
        }
        i += 1;
    }
    let mut o = vec![0.0; w.ncls];
    let out = states
        .iter()
        .map(|s| {
            w.beta.vecmul(s, &mut o);
            argmax(&o) as u16
        })
        .collect();
    Some(Extracted { n: states.len(), nsym, delta, out })
}

pub fn argmax(v: &[f64]) -> usize {
    let mut b = 0;
    for i in 1..v.len() {
        if v[i] > v[b] {
            b = i;
        }
    }
    b
}

/// For operators that should generate a group: find an invariant inner product G
/// (A^T G A = G for all generators) by averaging, change basis so the operators are
/// orthogonal, and replace each by its nearest orthogonal matrix (polar factor).
pub fn orthogonalize(w: &Wfa, iters: usize) -> Option<Wfa> {
    let k = w.k;
    let mut g = Mat::eye(k);
    for _ in 0..iters {
        let mut acc = g.clone();
        for a in &w.ops {
            let t = a.t().mul(&g).mul(a);
            for (x, y) in acc.d.iter_mut().zip(&t.d) {
                *x += y;
            }
        }
        let tr: f64 = (0..k).map(|i| acc.at(i, i)).sum::<f64>() / k as f64;
        if !(tr.is_finite()) || tr <= 0.0 {
            return None;
        }
        acc.d.iter_mut().for_each(|x| *x /= tr);
        // symmetrize
        for i in 0..k {
            for j in 0..i {
                let m = 0.5 * (acc.at(i, j) + acc.at(j, i));
                acc.set(i, j, m);
                acc.set(j, i, m);
            }
        }
        g = acc;
    }
    let ch = tang_la::Cholesky::new(&g.to_dmat())?;
    let l = Mat::from_dmat(ch.l());
    let lt = l.t();
    let lti = lt.inverse()?; // L^-T
    let ops = w
        .ops
        .iter()
        .map(|a| {
            let at = lt.mul(a).mul(&lti);
            let (u, _s, v) = svd(&at);
            u.mul(&v.t())
        })
        .collect();
    let mut alpha = vec![0.0; k];
    lti.vecmul(&w.alpha, &mut alpha);
    Some(Wfa { k, ncls: w.ncls, alpha, ops, beta: lt.mul(&w.beta) })
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Cure {
    None,
    Renorm,
}

/// Per-position accuracy in the windows (0,64], (64,1024], (1024,16384] and the largest
/// deviation of the predicted score vector from the one-hot truth in each window.
#[derive(Default, Clone, Debug)]
pub struct Score {
    pub ok: [u64; 3],
    pub tot: [u64; 3],
    pub dev: [f64; 3],
}
impl Score {
    pub fn acc(&self, i: usize) -> f64 {
        if self.tot[i] == 0 {
            return f64::NAN;
        }
        self.ok[i] as f64 / self.tot[i] as f64
    }
    pub fn exact(&self) -> bool {
        (0..3).all(|i| self.ok[i] == self.tot[i])
    }
    pub fn add(&mut self, o: &Score) {
        for i in 0..3 {
            self.ok[i] += o.ok[i];
            self.tot[i] += o.tot[i];
            self.dev[i] = self.dev[i].max(o.dev[i]);
        }
    }
}
#[inline]
pub fn window(t: usize) -> usize {
    if t < 64 {
        0
    } else if t < 1024 {
        1
    } else {
        2
    }
}

pub fn score_wfa(w: &Wfa, xs: &[u8], ys: &[u16], cure: Cure, sc: &mut Score) {
    let mut s = w.alpha.clone();
    let mut t = vec![0.0; w.k];
    let mut o = vec![0.0; w.ncls];
    let n0 = s.iter().map(|x| x * x).sum::<f64>().sqrt();
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        w.ops[x as usize].vecmul(&s, &mut t);
        std::mem::swap(&mut s, &mut t);
        if cure == Cure::Renorm {
            let n = s.iter().map(|x| x * x).sum::<f64>().sqrt();
            if n > 0.0 && n.is_finite() {
                let f = n0 / n;
                s.iter_mut().for_each(|x| *x *= f);
            }
        }
        w.beta.vecmul(&s, &mut o);
        let wi = window(i);
        sc.tot[wi] += 1;
        if argmax(&o) == y as usize && o[0].is_finite() {
            sc.ok[wi] += 1;
        }
        let mut d = 0.0f64;
        for (c, &v) in o.iter().enumerate() {
            let e = (v - (c == y as usize) as u8 as f64).abs();
            d = d.max(if e.is_finite() { e } else { f64::INFINITY });
        }
        sc.dev[wi] = sc.dev[wi].max(d);
    }
}

pub fn score_dfa(e: &Extracted, xs: &[u8], ys: &[u16], sc: &mut Score) {
    let mut s = 0usize;
    for (i, (&x, &y)) in xs.iter().zip(ys).enumerate() {
        s = e.delta[s * e.nsym + x as usize] as usize;
        let wi = window(i);
        sc.tot[wi] += 1;
        sc.ok[wi] += (e.out[s] == y) as u64;
    }
}

/// Memoising label oracle that counts the distinct strings asked for.
pub struct Oracle<'a> {
    pub f: Box<dyn FnMut(&[u8]) -> u16 + 'a>,
    pub ncls: usize,
    pub memo: HashMap<Vec<u8>, u16>,
    pub maxlen: usize,
}
impl<'a> Oracle<'a> {
    pub fn new(ncls: usize, f: impl FnMut(&[u8]) -> u16 + 'a) -> Self {
        Oracle { f: Box::new(f), ncls, memo: HashMap::new(), maxlen: 0 }
    }
    pub fn onehot(&mut self, w: &[u8]) -> Vec<f64> {
        let l = match self.memo.get(w) {
            Some(&l) => l,
            None => {
                let l = (self.f)(w);
                self.memo.insert(w.to_vec(), l);
                self.maxlen = self.maxlen.max(w.len());
                l
            }
        };
        let mut v = vec![0.0; self.ncls];
        v[l as usize] = 1.0;
        v
    }
}
