//! Small row-major matrix helper on top of tang-la (decompositions come from tang-la,
//! plus a guarded one-sided Jacobi SVD for rank-deficient Hankel blocks).
#![allow(dead_code)]
use tang_la::{DMat, SymmetricEigen};

#[derive(Clone, Debug)]
pub struct Mat {
    pub r: usize,
    pub c: usize,
    pub d: Vec<f64>,
}

impl Mat {
    pub fn zeros(r: usize, c: usize) -> Self {
        Mat { r, c, d: vec![0.0; r * c] }
    }
    pub fn eye(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.d[i * n + i] = 1.0;
        }
        m
    }
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> f64 {
        self.d[i * self.c + j]
    }
    #[inline]
    pub fn set(&mut self, i: usize, j: usize, v: f64) {
        self.d[i * self.c + j] = v;
    }
    #[inline]
    pub fn row(&self, i: usize) -> &[f64] {
        &self.d[i * self.c..(i + 1) * self.c]
    }
    #[inline]
    pub fn row_mut(&mut self, i: usize) -> &mut [f64] {
        &mut self.d[i * self.c..(i + 1) * self.c]
    }
    pub fn t(&self) -> Mat {
        let mut m = Mat::zeros(self.c, self.r);
        for i in 0..self.r {
            for j in 0..self.c {
                m.d[j * self.r + i] = self.d[i * self.c + j];
            }
        }
        m
    }
    pub fn mul(&self, b: &Mat) -> Mat {
        assert_eq!(self.c, b.r);
        let mut m = Mat::zeros(self.r, b.c);
        for i in 0..self.r {
            let out = &mut m.d[i * b.c..(i + 1) * b.c];
            for k in 0..self.c {
                let a = self.d[i * self.c + k];
                if a == 0.0 {
                    continue;
                }
                let br = &b.d[k * b.c..(k + 1) * b.c];
                for j in 0..b.c {
                    out[j] += a * br[j];
                }
            }
        }
        m
    }
    /// out = s^T M (row vector times matrix)
    #[inline]
    pub fn vecmul(&self, s: &[f64], out: &mut [f64]) {
        debug_assert_eq!(s.len(), self.r);
        out.iter_mut().for_each(|x| *x = 0.0);
        for k in 0..self.r {
            let a = s[k];
            if a == 0.0 {
                continue;
            }
            let br = &self.d[k * self.c..(k + 1) * self.c];
            for j in 0..self.c {
                out[j] += a * br[j];
            }
        }
    }
    pub fn fro(&self) -> f64 {
        self.d.iter().map(|x| x * x).sum::<f64>().sqrt()
    }
    pub fn sub(&self, b: &Mat) -> Mat {
        Mat { r: self.r, c: self.c, d: self.d.iter().zip(&b.d).map(|(x, y)| x - y).collect() }
    }
    pub fn to_dmat(&self) -> DMat<f64> {
        DMat::from_fn(self.r, self.c, |i, j| self.at(i, j))
    }
    pub fn from_dmat(m: &DMat<f64>) -> Mat {
        let mut o = Mat::zeros(m.nrows(), m.ncols());
        for i in 0..o.r {
            for j in 0..o.c {
                o.d[i * o.c + j] = m.get(i, j);
            }
        }
        o
    }
    pub fn inverse(&self) -> Option<Mat> {
        self.to_dmat().try_inverse().map(|m| Mat::from_dmat(&m))
    }
}

/// Thin SVD A = U diag(s) V^T, s descending. One-sided Jacobi with guards for zero /
/// duplicate columns (tang_la::Svd divides 0/0 when two columns are exactly zero).
/// U: r x q, V: c x q, q = min(r, c).
pub fn svd(a: &Mat) -> (Mat, Vec<f64>, Mat) {
    if a.r < a.c {
        let (u, s, v) = svd(&a.t());
        return (v, s, u);
    }
    let (m, n) = (a.r, a.c);
    // columns stored as rows for cache-friendliness
    let mut u = a.t(); // n x m: row j = column j of A
    let mut v = Mat::eye(n); // row j = column j of V
    let scale = a.fro().max(1e-300);
    let tiny = (1e-15 * scale) * (1e-15 * scale);
    for _sweep in 0..60 {
        let mut rotated = false;
        for p in 0..n {
            for q in (p + 1)..n {
                let (up, uq) = {
                    let (lo, hi) = u.d.split_at_mut(q * m);
                    (&mut lo[p * m..(p + 1) * m], &mut hi[..m])
                };
                let (mut app, mut aqq, mut apq) = (0.0, 0.0, 0.0);
                for i in 0..m {
                    app += up[i] * up[i];
                    aqq += uq[i] * uq[i];
                    apq += up[i] * uq[i];
                }
                if app <= tiny || aqq <= tiny || apq.abs() <= 1e-15 * (app * aqq).sqrt() {
                    continue;
                }
                rotated = true;
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for i in 0..m {
                    let (x, y) = (up[i], uq[i]);
                    up[i] = c * x - s * y;
                    uq[i] = s * x + c * y;
                }
                let (vp, vq) = {
                    let (lo, hi) = v.d.split_at_mut(q * n);
                    (&mut lo[p * n..(p + 1) * n], &mut hi[..n])
                };
                for i in 0..n {
                    let (x, y) = (vp[i], vq[i]);
                    vp[i] = c * x - s * y;
                    vq[i] = s * x + c * y;
                }
            }
        }
        if !rotated {
            break;
        }
    }
    let mut sig: Vec<(f64, usize)> = (0..n)
        .map(|j| (u.row(j).iter().map(|x| x * x).sum::<f64>().sqrt(), j))
        .collect();
    sig.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    let mut uo = Mat::zeros(m, n);
    let mut vo = Mat::zeros(n, n);
    let mut s = Vec::with_capacity(n);
    for (jn, &(sv, j)) in sig.iter().enumerate() {
        s.push(sv);
        let inv = if sv > 1e-300 { 1.0 / sv } else { 0.0 };
        for i in 0..m {
            uo.d[i * n + jn] = u.d[j * m + i] * inv;
        }
        for i in 0..n {
            vo.d[i * n + jn] = v.d[j * n + i];
        }
    }
    (uo, s, vo)
}

/// Symmetric eigen (tang-la), returned descending: (values, vectors as columns).
pub fn sym_eig_desc(a: &Mat) -> (Vec<f64>, Mat) {
    let e = SymmetricEigen::new(&a.to_dmat());
    let n = a.r;
    let vals: Vec<f64> = (0..n).map(|i| e.eigenvalues[n - 1 - i]).collect();
    let mut v = Mat::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            v.d[i * n + j] = e.eigenvectors.get(i, n - 1 - j);
        }
    }
    (vals, v)
}

/// xorshift-style generator (splitmix64).
#[derive(Clone)]
pub struct Rng(pub u64);
impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E3779B97F4A7C15) ^ 0xD1B54A32D192ED03)
    }
    #[inline]
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E3779B97F4A7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
        z ^ (z >> 31)
    }
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 11) % n as u64) as usize
    }
    #[inline]
    pub fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u = self.unit().max(1e-300);
        let v = self.unit();
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
    }
}
