//! Kronecker `32 (x) 32` 3-bank cascaded Bierman fast state, ported from
//! `mu/crates/mu1/src/kron.rs` + `mu/crates/cascade/src/bierman.rs` (update math unchanged).
//! Only change: `D_OUT` is a runtime size (256 = the head's input width) instead of 32.
//! Observations are always "verified" (ungated RLS noise averaging; no z^2 outlier rejection).

pub const R: usize = 32;
pub const KRON_DIM: usize = R * R;

pub type Key = [f64; R];

/// `P = U D U^T`, `U` unit upper-triangular row-major, `D` positive diagonal.
#[derive(Clone, Debug)]
pub struct BiermanUD {
    pub r: usize,
    pub u: Vec<f64>,
    pub d: Vec<f64>,
}

impl BiermanUD {
    pub fn new(r: usize, d_init: f64) -> Self {
        let mut u = vec![0.0; r * r];
        for i in 0..r {
            u[i * r + i] = 1.0;
        }
        Self { r, u, d: vec![d_init; r] }
    }

    /// `f = U^T k`, `v = D f`, returns `nu = k^T P k`.
    #[inline]
    pub fn eval_fv(&self, k: &[f64], f: &mut [f64], v: &mut [f64]) -> f64 {
        let r = self.r;
        let mut nu = 0.0;
        for j in 0..r {
            let mut sum = k[j];
            for i in 0..j {
                sum += self.u[i * r + j] * k[i];
            }
            f[j] = sum;
            let vj = self.d[j] * sum;
            v[j] = vj;
            nu += vj * sum;
        }
        nu
    }

    /// Kulhavy (1987) rank-1 directional forgetting along `k` (see cascade/src/bierman.rs).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn update_directional_kulhavy(
        &mut self,
        f: &[f64],
        v: &[f64],
        nu: f64,
        mu: f64,
        d_min: f64,
        d_max: f64,
        gain_out: &mut [f64],
    ) -> f64 {
        let r = self.r;
        if nu <= 1e-15 || !nu.is_finite() {
            for g in gain_out.iter_mut() {
                *g = 0.0;
            }
            return mu;
        }
        let beta = 1.0 - (1.0 - mu) / nu;
        let mut alpha = 1.0 + beta * v[0] * f[0];
        let d0 = (self.d[0] / alpha).clamp(d_min, d_max);
        self.d[0] = d0;
        gain_out[0] = v[0];
        for j in 1..r {
            let prev_alpha = alpha;
            let next_alpha = alpha + beta * v[j] * f[j];
            let lambda = -(beta * f[j]) / prev_alpha;
            let dj = (self.d[j] * (prev_alpha / next_alpha)).clamp(d_min, d_max);
            self.d[j] = dj;
            for i in 0..j {
                let u_old = self.u[i * r + j];
                self.u[i * r + j] = u_old + gain_out[i] * lambda;
                gain_out[i] += u_old * v[j];
            }
            gain_out[j] = v[j];
            alpha = next_alpha;
        }
        let denom = (mu + nu).max(1e-15);
        let inv = 1.0 / denom;
        for g in gain_out.iter_mut() {
            *g *= inv;
        }
        denom
    }

    pub fn nonfinite(&self) -> usize {
        self.u.iter().chain(&self.d).filter(|x| !x.is_finite()).count()
    }
}

#[derive(Clone, Debug)]
pub struct KronCfg {
    pub d_init: f64,
    pub d_min: f64,
    pub d_max: f64,
    pub mu_base: f64,
    pub mu_shift: f64,
    pub mu_joint: f64,
    pub surprise_zprod: f64,
    pub alpha_12: f64,
    pub alpha_23: f64,
}

impl Default for KronCfg {
    /// mu1 / cascade `bin5` locked values.
    fn default() -> Self {
        Self {
            d_init: 100.0,
            d_min: 1e-6,
            d_max: 1000.0,
            mu_base: 0.75,
            mu_shift: 0.005,
            mu_joint: 0.005,
            surprise_zprod: 1.5,
            alpha_12: 0.3,
            alpha_23: 0.12,
        }
    }
}

#[derive(Clone)]
pub struct Kron3Bank {
    pub cfg: KronCfg,
    pub dout: usize,
    /// `[KRON_DIM * dout]`, row `idx` = `dout` contiguous values.
    pub w1: Vec<f64>,
    pub w2: Vec<f64>,
    pub w3: Vec<f64>,
    pub ud_l: BiermanUD,
    pub ud_r: BiermanUD,
    fl: Key,
    vl: Key,
    gl: Key,
    fr: Key,
    vr: Key,
    gr: Key,
    kp: Vec<f64>,
    pub n_obs: u64,
    pub n_shift: u64,
}

pub fn kron_vec(kl: &Key, kr: &Key, out: &mut [f64]) {
    for i in 0..R {
        let a = kl[i];
        for j in 0..R {
            out[i * R + j] = a * kr[j];
        }
    }
}

impl Kron3Bank {
    pub fn new(cfg: KronCfg, dout: usize) -> Self {
        Self {
            ud_l: BiermanUD::new(R, cfg.d_init),
            ud_r: BiermanUD::new(R, cfg.d_init),
            cfg,
            dout,
            w1: vec![0.0; KRON_DIM * dout],
            w2: vec![0.0; KRON_DIM * dout],
            w3: vec![0.0; KRON_DIM * dout],
            fl: [0.0; R],
            vl: [0.0; R],
            gl: [0.0; R],
            fr: [0.0; R],
            vr: [0.0; R],
            gr: [0.0; R],
            kp: vec![0.0; KRON_DIM],
            n_obs: 0,
            n_shift: 0,
        }
    }

    /// `W_eff^T (k_L (x) k_R)` with `W_eff = W1 + W2 + W3`.
    pub fn predict(&self, kl: &Key, kr: &Key, out: &mut [f64]) {
        let dout = self.dout;
        out.iter_mut().for_each(|x| *x = 0.0);
        for i in 0..R {
            let a = kl[i];
            if a == 0.0 {
                continue;
            }
            for j in 0..R {
                let kv = a * kr[j];
                let base = (i * R + j) * dout;
                let r1 = &self.w1[base..base + dout];
                let r2 = &self.w2[base..base + dout];
                let r3 = &self.w3[base..base + dout];
                for o in 0..dout {
                    out[o] += kv * (r1[o] + r2[o] + r3[o]);
                }
            }
        }
    }

    /// Ungated observe (mu1 `observe`, verified = true), returns the prior squared error.
    pub fn observe(&mut self, kl: &Key, kr: &Key, v_obs: &[f64]) -> f64 {
        let dout = self.dout;
        kron_vec(kl, kr, &mut self.kp);
        let mut y1 = vec![0.0f64; dout];
        let mut y2 = vec![0.0f64; dout];
        let mut y3 = vec![0.0f64; dout];
        for idx in 0..KRON_DIM {
            let kv = self.kp[idx];
            if kv == 0.0 {
                continue;
            }
            let base = idx * dout;
            let r1 = &self.w1[base..base + dout];
            let r2 = &self.w2[base..base + dout];
            let r3 = &self.w3[base..base + dout];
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
        let nu_l = self.ud_l.eval_fv(kl, &mut self.fl, &mut self.vl);
        let nu_r = self.ud_r.eval_fv(kr, &mut self.fr, &mut self.vr);
        let nu_prod = nu_l * nu_r;
        let z_prod = (err_sq / (1.0 + nu_l)) * (err_sq / (1.0 + nu_r));
        let shifted = z_prod > self.cfg.surprise_zprod && nu_prod < 0.25;
        if shifted {
            self.n_shift += 1;
        }
        let (mu_fac, mu_eff) = if shifted {
            (self.cfg.mu_shift, self.cfg.mu_shift)
        } else {
            (self.cfg.mu_base, self.cfg.mu_joint)
        };
        let den_l = self.ud_l.update_directional_kulhavy(
            &self.fl, &self.vl, nu_l, mu_fac, self.cfg.d_min, self.cfg.d_max, &mut self.gl,
        );
        let den_r = self.ud_r.update_directional_kulhavy(
            &self.fr, &self.vr, nu_r, mu_fac, self.cfg.d_min, self.cfg.d_max, &mut self.gr,
        );
        let joint_scale = (den_l * den_r) / (mu_eff + nu_prod).max(1e-12);
        let kg_dot = nu_prod / (mu_eff + nu_prod).max(1e-12);
        let prec_w = 1.0 / (1.0 + nu_prod);
        let b12 = self.cfg.alpha_12 * prec_w;
        let b23 = self.cfg.alpha_23 * prec_w;
        let mut t12 = vec![0.0f64; dout];
        let mut t23 = vec![0.0f64; dout];
        for o in 0..dout {
            t12[o] = b12 * (y1[o] + err[o] * kg_dot);
            t23[o] = b23 * y2[o];
        }
        for i in 0..R {
            let gli = joint_scale * self.gl[i];
            for j in 0..R {
                let idx = i * R + j;
                let k_gain = gli * self.gr[j];
                let kv = self.kp[idx];
                let base = idx * dout;
                let w1 = &mut self.w1[base..base + dout];
                for o in 0..dout {
                    w1[o] += k_gain * err[o] - t12[o] * kv;
                }
                let w2 = &mut self.w2[base..base + dout];
                for o in 0..dout {
                    w2[o] += (t12[o] - t23[o]) * kv;
                }
                let w3 = &mut self.w3[base..base + dout];
                for o in 0..dout {
                    w3[o] += t23[o] * kv;
                }
            }
        }
        self.n_obs += 1;
        err_sq
    }

    /// mu1 `kulhavy_release`: deflate the selected banks along `k = k_L (x) k_R`, then Kulhavy
    /// directional forgetting with `mu_reset` along `k_L` and `k_R` (inflates P along them).
    pub fn kulhavy_release(&mut self, kl: &Key, kr: &Key, mu_reset: f64, banks: u8) {
        let dout = self.dout;
        kron_vec(kl, kr, &mut self.kp);
        let n2: f64 = self.kp.iter().map(|x| x * x).sum();
        if n2 <= 1e-12 {
            return;
        }
        let inv = 1.0 / n2;
        let kp = &self.kp;
        for (bit, w) in [(1u8, &mut self.w1), (2u8, &mut self.w2), (4u8, &mut self.w3)] {
            if banks & bit == 0 {
                continue;
            }
            let mut y = vec![0.0f64; dout];
            for idx in 0..KRON_DIM {
                let kv = kp[idx];
                let base = idx * dout;
                for o in 0..dout {
                    y[o] += kv * w[base + o];
                }
            }
            for idx in 0..KRON_DIM {
                let kv = kp[idx] * inv;
                let base = idx * dout;
                for o in 0..dout {
                    w[base + o] -= y[o] * kv;
                }
            }
        }
        let nl = self.ud_l.eval_fv(kl, &mut self.fl, &mut self.vl);
        self.ud_l.update_directional_kulhavy(
            &self.fl, &self.vl, nl, mu_reset, self.cfg.d_min, self.cfg.d_max, &mut self.gl,
        );
        let nr = self.ud_r.eval_fv(kr, &mut self.fr, &mut self.vr);
        self.ud_r.update_directional_kulhavy(
            &self.fr, &self.vr, nr, mu_reset, self.cfg.d_min, self.cfg.d_max, &mut self.gr,
        );
    }

    pub fn nonfinite(&self) -> usize {
        let c = |s: &[f64]| s.iter().filter(|x| !x.is_finite()).count();
        c(&self.w1) + c(&self.w2) + c(&self.w3) + self.ud_l.nonfinite() + self.ud_r.nonfinite()
    }

    pub fn w_norm(&self) -> f64 {
        let mut s = 0.0;
        for i in 0..self.w1.len() {
            let x = self.w1[i] + self.w2[i] + self.w3[i];
            s += x * x;
        }
        s.sqrt()
    }
}

/// Fixed random key projections `A_L, A_R in R^{32 x d}`; keys = normalize(A h).
pub struct KeyProj {
    pub d: usize,
    pub al: Vec<f64>,
    pub ar: Vec<f64>,
}

impl KeyProj {
    pub fn new(d: usize, mut normal: impl FnMut() -> f64) -> Self {
        let al = (0..R * d).map(|_| normal()).collect();
        let ar = (0..R * d).map(|_| normal()).collect();
        Self { d, al, ar }
    }
    pub fn keys(&self, h: &[f32]) -> (Key, Key) {
        let mut kl = [0.0; R];
        let mut kr = [0.0; R];
        for i in 0..R {
            let (mut a, mut b) = (0.0, 0.0);
            let rl = &self.al[i * self.d..(i + 1) * self.d];
            let rr = &self.ar[i * self.d..(i + 1) * self.d];
            for j in 0..self.d {
                let x = h[j] as f64;
                a += rl[j] * x;
                b += rr[j] * x;
            }
            kl[i] = a;
            kr[i] = b;
        }
        let nl = kl.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        let nr = kr.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        kl.iter_mut().for_each(|x| *x /= nl);
        kr.iter_mut().for_each(|x| *x /= nr);
        (kl, kr)
    }
}
