//! Small dense helpers on tang-la: Gram accumulation, ridge solves (Cholesky), symmetric eigen, RNG.
#![allow(dead_code)]
use tang_la::{Cholesky, DMat, DVec, SymmetricEigen};

/// splitmix64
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

/// G (n x n, row-major, upper+lower) += x x^T * w
#[inline]
pub fn syr(g: &mut [f64], x: &[f64], w: f64) {
    let n = x.len();
    for i in 0..n {
        let a = x[i] * w;
        if a == 0.0 {
            continue;
        }
        let row = &mut g[i * n..(i + 1) * n];
        for j in 0..n {
            row[j] += a * x[j];
        }
    }
}

/// C (n x m) += x y^T
#[inline]
pub fn ger(c: &mut [f64], x: &[f64], y: &[f64]) {
    let m = y.len();
    for (i, &a) in x.iter().enumerate() {
        if a == 0.0 {
            continue;
        }
        let row = &mut c[i * m..(i + 1) * m];
        for j in 0..m {
            row[j] += a * y[j];
        }
    }
}

/// G += X^T X for a row-major block X (rows x n), via tang-la gemm.
pub fn gram_block(g: &mut [f64], x: &[f64], rows: usize, n: usize) {
    tang_la::gemm_tn(n, n, rows, x, n, x, n, g, n);
}
/// C += X^T Y, X rows x n, Y rows x m
pub fn cross_block(c: &mut [f64], x: &[f64], y: &[f64], rows: usize, n: usize, m: usize) {
    tang_la::gemm_tn(n, m, rows, x, n, y, m, c, m);
}

/// Solve (G + lam*diag) W = C for W (n x m). `pen[i]` scales lam per row (0 = no penalty on a bias).
pub fn ridge(g: &[f64], c: &[f64], n: usize, m: usize, lam: f64, pen: &[f64]) -> Vec<f64> {
    let a = DMat::from_fn(n, n, |i, j| g[i * n + j] + if i == j { lam * pen[i] + 1e-9 } else { 0.0 });
    let ch = match Cholesky::new(&a) {
        Some(c) => c,
        None => {
            // fall back: more jitter
            let tr: f64 = (0..n).map(|i| g[i * n + i]).sum::<f64>() / n as f64;
            let a2 = DMat::from_fn(n, n, |i, j| a.get(i, j) + if i == j { 1e-6 * tr.max(1e-12) } else { 0.0 });
            Cholesky::new(&a2).expect("ridge: not SPD even with jitter")
        }
    };
    let mut w = vec![0.0; n * m];
    for j in 0..m {
        let b = DVec::from_fn(n, |i| c[i * m + j]);
        let x = ch.solve(&b);
        for i in 0..n {
            w[i * m + j] = x[i];
        }
    }
    w
}

/// inverse of (G + lam*diag(pen)), for RLS state
pub fn ridge_inverse(g: &[f64], n: usize, lam: f64, pen: &[f64]) -> Vec<f64> {
    let mut eye = vec![0.0; n * n];
    for i in 0..n {
        eye[i * n + i] = 1.0;
    }
    ridge(g, &eye, n, n, lam, pen)
}

/// Symmetric eigen (tang-la), descending: (values, vectors as columns n x n row-major)
pub fn sym_eig_desc(a: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let e = SymmetricEigen::new(&DMat::from_fn(n, n, |i, j| 0.5 * (a[i * n + j] + a[j * n + i])));
    let vals: Vec<f64> = (0..n).map(|i| e.eigenvalues[n - 1 - i]).collect();
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        for j in 0..n {
            v[i * n + j] = e.eigenvectors.get(i, n - 1 - j);
        }
    }
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&a, &b| vals[b].partial_cmp(&vals[a]).unwrap());
    let vals2: Vec<f64> = idx.iter().map(|&k| vals[k]).collect();
    let mut v2 = vec![0.0; n * n];
    for i in 0..n {
        for (jj, &k) in idx.iter().enumerate() {
            v2[i * n + jj] = v[i * n + k];
        }
    }
    (vals2, v2)
}

/// y = x^T W, W n x m row-major
#[inline]
pub fn vecmat(x: &[f64], w: &[f64], m: usize, y: &mut [f64]) {
    y.iter_mut().for_each(|v| *v = 0.0);
    for (i, &a) in x.iter().enumerate() {
        if a == 0.0 {
            continue;
        }
        let row = &w[i * m..(i + 1) * m];
        for j in 0..m {
            y[j] += a * row[j];
        }
    }
}

/// One RLS step (Sherman-Morrison / rank-1 Woodbury) with forgetting `beta` (1 = none):
/// P <- (P - k x^T P)/beta, W += k (y - x^T W)^T  where k = P x / (beta + x^T P x).
pub fn rls_step(p: &mut [f64], w: &mut [f64], x: &[f64], y: &[f64], beta: f64, px: &mut Vec<f64>, err: &mut Vec<f64>) {
    let n = x.len();
    let m = y.len();
    px.resize(n, 0.0);
    for i in 0..n {
        let row = &p[i * n..(i + 1) * n];
        px[i] = row.iter().zip(x).map(|(a, b)| a * b).sum();
    }
    let den = beta + x.iter().zip(px.iter()).map(|(a, b)| a * b).sum::<f64>();
    err.resize(m, 0.0);
    vecmat(x, w, m, err);
    for j in 0..m {
        err[j] = y[j] - err[j];
    }
    for i in 0..n {
        let k = px[i] / den;
        if k == 0.0 {
            continue;
        }
        let row = &mut w[i * m..(i + 1) * m];
        for j in 0..m {
            row[j] += k * err[j];
        }
    }
    // P symmetric: P -= px px^T / den, then / beta
    let ib = 1.0 / beta;
    for i in 0..n {
        let a = px[i] / den;
        let row = &mut p[i * n..(i + 1) * n];
        for j in 0..n {
            row[j] = (row[j] - a * px[j]) * ib;
        }
    }
}

/// G (upper triangle, n x n row-major) += XT XT^T where XT is n x k feature-major (each row contiguous).
pub fn gram_t_upper(g: &mut [f64], xt: &[f64], n: usize, k: usize) {
    for i in 0..n {
        let a = &xt[i * k..(i + 1) * k];
        if a.iter().all(|&v| v == 0.0) {
            continue;
        }
        let gi = &mut g[i * n..(i + 1) * n];
        for j in i..n {
            let b = &xt[j * k..(j + 1) * k];
            let mut s = [0.0f64; 4];
            let mut c = 0;
            while c + 4 <= k {
                s[0] += a[c] * b[c];
                s[1] += a[c + 1] * b[c + 1];
                s[2] += a[c + 2] * b[c + 2];
                s[3] += a[c + 3] * b[c + 3];
                c += 4;
            }
            let mut t = s[0] + s[1] + s[2] + s[3];
            while c < k {
                t += a[c] * b[c];
                c += 1;
            }
            gi[j] += t;
        }
    }
}
pub fn symmetrize_upper(g: &mut [f64], n: usize) {
    for i in 0..n {
        for j in 0..i {
            g[i * n + j] = g[j * n + i];
        }
    }
}
