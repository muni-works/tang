//! Dense 3-bank cascaded Bierman fast state (amendment v2, M3).
//! Token-wise port of `mu/crates/mu0/src/dense_mem.rs` (`PackedBiermanUD`, `DenseBierman3Bank`:
//! `eval_fv`, `update_directional_kulhavy`, `predict`, `observe_token`, `kulhavy_release`), with the
//! surprise shift removed (off in this study) and per-call scratch buffers kept in the struct.

/// `P = U D U^T`, `U` unit upper-triangular packed column-major (column j at `j(j-1)/2 .. j(j+1)/2`).
#[derive(Clone, Debug)]
pub struct PackedBiermanUD {
    pub r: usize,
    pub u: Vec<f64>,
    pub d: Vec<f64>,
}

impl PackedBiermanUD {
    pub fn new(r: usize, d_init: f64) -> Self {
        PackedBiermanUD { r, u: vec![0.0; r * r.saturating_sub(1) / 2], d: vec![d_init; r] }
    }

    /// `f = U^T k`, `v = D f`, returns leverage `nu = k^T P k`.
    pub fn eval_fv(&self, k: &[f64], f: &mut [f64], v: &mut [f64]) -> f64 {
        let r = self.r;
        let mut nu = 0.0;
        f[0] = k[0];
        v[0] = self.d[0] * k[0];
        nu += v[0] * f[0];
        let mut off = 0usize;
        for j in 1..r {
            let col = &self.u[off..off + j];
            let mut sum = k[j];
            for i in 0..j {
                sum += col[i] * k[i];
            }
            f[j] = sum;
            let vj = self.d[j] * sum;
            v[j] = vj;
            nu += vj * sum;
            off += j;
        }
        nu
    }

    /// Kulhavy directional forgetting along k (Bierman square-root form); gain = P k / (mu + nu).
    #[allow(clippy::too_many_arguments)]
    pub fn update_directional_kulhavy(&mut self, f: &[f64], v: &[f64], nu: f64, mu: f64, d_min: f64, d_max: f64, gain: &mut [f64]) -> f64 {
        let r = self.r;
        if nu <= 1e-15 || !nu.is_finite() {
            gain.iter_mut().for_each(|g| *g = 0.0);
            return mu;
        }
        let beta = 1.0 - (1.0 - mu) / nu;
        let mut alpha = 1.0 + beta * v[0] * f[0];
        self.d[0] = (self.d[0] / alpha).clamp(d_min, d_max);
        gain[0] = v[0];
        let mut off = 0usize;
        for j in 1..r {
            let prev_alpha = alpha;
            let vj = v[j];
            let fj = f[j];
            let next_alpha = alpha + beta * vj * fj;
            let lambda = -(beta * fj) / prev_alpha;
            self.d[j] = (self.d[j] * (prev_alpha / next_alpha)).clamp(d_min, d_max);
            let col = &mut self.u[off..off + j];
            for i in 0..j {
                let u_old = col[i];
                col[i] = u_old + gain[i] * lambda;
                gain[i] += u_old * vj;
            }
            gain[j] = vj;
            alpha = next_alpha;
            off += j;
        }
        let denom = (mu + nu).max(1e-15);
        let inv = 1.0 / denom;
        gain.iter_mut().for_each(|g| *g *= inv);
        denom
    }

    pub fn nonfinite(&self) -> usize {
        self.u.iter().chain(&self.d).filter(|x| !x.is_finite()).count()
    }
}

#[derive(Clone, Debug)]
pub struct DenseCfg {
    pub r: usize,
    pub d_out: usize,
    pub d_init: f64,
    pub d_min: f64,
    pub d_max: f64,
    pub mu_base: f64,
    pub alpha_12: f64,
    pub alpha_23: f64,
}

impl DenseCfg {
    pub fn new(r: usize, d_out: usize) -> Self {
        DenseCfg { r, d_out, d_init: 100.0, d_min: 1e-6, d_max: 1000.0, mu_base: 0.75, alpha_12: 0.3, alpha_23: 0.12 }
    }
}

/// `W_eff = W1 + W2 + W3`, each `[r * d_out]` row-major (key-major).
pub struct DenseBank {
    pub cfg: DenseCfg,
    pub w1: Vec<f64>,
    pub w2: Vec<f64>,
    pub w3: Vec<f64>,
    pub ud: PackedBiermanUD,
    f: Vec<f64>,
    v: Vec<f64>,
    g: Vec<f64>,
}

impl DenseBank {
    pub fn new(cfg: DenseCfg) -> Self {
        let sz = cfg.r * cfg.d_out;
        DenseBank {
            ud: PackedBiermanUD::new(cfg.r, cfg.d_init),
            w1: vec![0.0; sz],
            w2: vec![0.0; sz],
            w3: vec![0.0; sz],
            f: vec![0.0; cfg.r],
            v: vec![0.0; cfg.r],
            g: vec![0.0; cfg.r],
            cfg,
        }
    }

    /// `out = W_eff^T k`.
    pub fn predict(&self, k: &[f64], out: &mut [f64]) {
        let dout = self.cfg.d_out;
        out.iter_mut().for_each(|x| *x = 0.0);
        for idx in 0..self.cfg.r {
            let kv = k[idx];
            let base = idx * dout;
            let (r1, r2, r3) = (&self.w1[base..base + dout], &self.w2[base..base + dout], &self.w3[base..base + dout]);
            for o in 0..dout {
                out[o] += kv * (r1[o] + r2[o] + r3[o]);
            }
        }
    }

    /// Ungated RLS observation; returns the squared prediction error before the write.
    pub fn observe(&mut self, k: &[f64], v_obs: &[f64]) -> f64 {
        let (r, dout) = (self.cfg.r, self.cfg.d_out);
        let mut y1 = vec![0.0f64; dout];
        let mut y2 = vec![0.0f64; dout];
        let mut y3 = vec![0.0f64; dout];
        for idx in 0..r {
            let kv = k[idx];
            let base = idx * dout;
            let (r1, r2, r3) = (&self.w1[base..base + dout], &self.w2[base..base + dout], &self.w3[base..base + dout]);
            for o in 0..dout {
                y1[o] += kv * r1[o];
                y2[o] += kv * r2[o];
                y3[o] += kv * r3[o];
            }
        }
        let mut err = vec![0.0f64; dout];
        let mut err_sq = 0.0;
        for o in 0..dout {
            let e = v_obs[o] - (y1[o] + y2[o] + y3[o]);
            err[o] = e;
            err_sq += e * e;
        }
        let nu = self.ud.eval_fv(k, &mut self.f, &mut self.v);
        let denom = self.ud.update_directional_kulhavy(&self.f, &self.v, nu, self.cfg.mu_base, self.cfg.d_min, self.cfg.d_max, &mut self.g);
        let kg_dot = nu / denom.max(1e-12);
        let prec_w = 1.0 / (1.0 + nu);
        let b12 = self.cfg.alpha_12 * prec_w;
        let b23 = self.cfg.alpha_23 * prec_w;
        let t12: Vec<f64> = (0..dout).map(|o| b12 * (y1[o] + err[o] * kg_dot)).collect();
        let t23: Vec<f64> = (0..dout).map(|o| b23 * y2[o]).collect();
        for idx in 0..r {
            let kg = self.g[idx];
            let kv = k[idx];
            let base = idx * dout;
            for o in 0..dout {
                self.w1[base + o] += kg * err[o] - t12[o] * kv;
                self.w2[base + o] += (t12[o] - t23[o]) * kv;
                self.w3[base + o] += t23[o] * kv;
            }
        }
        err_sq
    }

    /// Deflate the selected banks (1 = W1, 2 = W2, 4 = W3) along k, then Kulhavy precision reset along k.
    pub fn kulhavy_release(&mut self, k: &[f64], mu_reset: f64, banks: u8) {
        let (r, dout) = (self.cfg.r, self.cfg.d_out);
        let n2: f64 = k.iter().map(|x| x * x).sum();
        if n2 <= 1e-12 {
            return;
        }
        let inv = 1.0 / n2;
        for (bit, w) in [(1u8, &mut self.w1), (2u8, &mut self.w2), (4u8, &mut self.w3)] {
            if banks & bit == 0 {
                continue;
            }
            let mut y = vec![0.0f64; dout];
            for idx in 0..r {
                let base = idx * dout;
                for o in 0..dout {
                    y[o] += k[idx] * w[base + o];
                }
            }
            for idx in 0..r {
                let kv = k[idx] * inv;
                let base = idx * dout;
                for o in 0..dout {
                    w[base + o] -= y[o] * kv;
                }
            }
        }
        let nu = self.ud.eval_fv(k, &mut self.f, &mut self.v);
        self.ud.update_directional_kulhavy(&self.f, &self.v, nu, mu_reset, self.cfg.d_min, self.cfg.d_max, &mut self.g);
    }

    pub fn w_norm(&self) -> f64 {
        (0..self.w1.len()).map(|i| (self.w1[i] + self.w2[i] + self.w3[i]).powi(2)).sum::<f64>().sqrt()
    }

    pub fn nonfinite(&self) -> usize {
        self.w1.iter().chain(&self.w2).chain(&self.w3).filter(|x| !x.is_finite()).count() + self.ud.nonfinite()
    }
}

/// Causal multi-lag key over taps [t, t-1, t-2, t-4] (lags saturate at the sequence start), unit-normalized.
/// - `Concat`: k = unit(A [rms(h_t); rms(h_{t-1}); rms(h_{t-2}); rms(h_{t-4})]), A in R^{r x 4d} (additive in the lags).
/// - `Bind`: k = unit(sum_{l in 1,2,4} (B_l rms(h_t)) * (C_l rms(h_{t-l}))) (Hadamard of random projections =
///   random features of the Kronecker product h_t (x) h_{t-l}, i.e. the 2-lag Kron binding extended to lags 2 and 4).
pub const LAGS: [usize; 4] = [0, 1, 2, 4];

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum KeyMode {
    Concat,
    Bind,
}

pub struct LagKey {
    pub r: usize,
    pub d: usize,
    pub mode: KeyMode,
    pub a: Vec<f64>, // Concat: [r * 4d]; Bind: 6 blocks [r * d] (B_1, C_1, B_2, C_2, B_4, C_4)
}

fn rms_unit(hv: &[f32]) -> Vec<f64> {
    let d = hv.len();
    let rms = (hv.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / d as f64).sqrt().max(1e-12);
    hv.iter().map(|&v| v as f64 / rms).collect()
}

fn matvec(a: &[f64], x: &[f64], r: usize) -> Vec<f64> {
    let d = x.len();
    (0..r).map(|j| a[j * d..(j + 1) * d].iter().zip(x).map(|(p, q)| p * q).sum()).collect()
}

impl LagKey {
    pub fn new(r: usize, d: usize, mode: KeyMode, mut normal: impl FnMut() -> f64) -> Self {
        let n = if mode == KeyMode::Bind { 6 * r * d } else { 4 * r * d };
        LagKey { r, d, mode, a: (0..n).map(|_| normal()).collect() }
    }

    /// Key at position t of one sequence hidden `[T * d]`.
    pub fn key(&self, h: &[f32], t: usize) -> Vec<f64> {
        let (r, d) = (self.r, self.d);
        let tap = |lag: usize| {
            let tp = t.saturating_sub(lag);
            rms_unit(&h[tp * d..(tp + 1) * d])
        };
        let mut k = match self.mode {
            KeyMode::Concat => {
                let x: Vec<f64> = LAGS.iter().flat_map(|&l| tap(l)).collect();
                matvec(&self.a, &x, r)
            }
            KeyMode::Bind => {
                let x0 = tap(0);
                let mut k = vec![0.0f64; r];
                for (li, &l) in LAGS[1..].iter().enumerate() {
                    let xl = tap(l);
                    let b = matvec(&self.a[(2 * li) * r * d..(2 * li + 1) * r * d], &x0, r);
                    let c = matvec(&self.a[(2 * li + 1) * r * d..(2 * li + 2) * r * d], &xl, r);
                    for j in 0..r {
                        k[j] += b[j] * c[j];
                    }
                }
                k
            }
        };
        let n = k.iter().map(|v| v * v).sum::<f64>().sqrt().max(1e-12);
        k.iter_mut().for_each(|v| *v /= n);
        k
    }
}
