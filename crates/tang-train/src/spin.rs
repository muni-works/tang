//! Isometric Spinor-Bundle & Reversible Ternary `Pin(D)` layers (`Spin-Loon` core).
//!
//! Eliminates positional encoding tables, fixed RoPE schedules, additive residuals,
//! and `LayerNorm`/`RMSNorm` by evolving unit spinor fibers `psi_{t,b} in S^{d_b - 1}`
//! under:
//! 1. **Moving-Frame Non-Abelian Connection (`Spin(d_b)`):** state-dependent bivector
//!    increments `A_{t,b} = u_{t,b} ^ v_{t,b} in so(d_b)` integrated via the Cayley
//!    map `U_t = (I - A_t/2)(I + A_t/2)^{-1}` into `F_t = U_t F_{t-1}`, factoring
//!    relative parallel transport as `U_{j->i} = F_i F_j^T`.
//! 2. **Variational Clifford Double-Bracket Rotor Step:** Boltzmann overlap in the
//!    canonical gauge produces transported barycenter `mu_{i,b}` and bivector torque
//!    `Omega_{i,b} = Omega_prec + alpha * (mu_{i,b} ^ psi_{i,b})`, integrated on the
//!    manifold with natural torque halting `||Omega_{i,b} psi_{i,b}|| < eps`.
//! 3. **Multiplication-Free Ternary `Pin(D)` Reflections (`TernaryPinChain`):**
//!    power-of-two sparse ternary Householder reflections `H_u(x) = x - 2^{1-m}(u^T x)u`
//!    (`||u||_0 = 2^m`), providing exact norm preservation across arbitrary loop depth
//!    and `O(1)`-activation-memory analytic inversion `H_u^{-1} = H_u` on backward.

use crate::{Module, Parameter};
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use tang::Scalar;
use tang_tensor::{Shape, Tensor};

// ─── Small Dense Linear Algebra Helpers on Fiber Blocks (d_b <= 32) ─────────

/// Solve `(I + 0.5 * A) * x = rhs` (when `sign > 0`) or `(I - 0.5 * A) * x = rhs`
/// (when `sign < 0`) for skew-symmetric `A` (`d x d`) via Gaussian elimination with
/// partial pivoting. Because `A^T = -A`, `I +/- 0.5 * A` has eigenvalues `1 +/- i lambda/2`,
/// so it is strictly nonsingular with condition number bounded for all finite `A`.
fn solve_shifted_skew<S: Scalar>(a: &[S], d: usize, sign_half: S, rhs: &[S]) -> Vec<S> {
    let mut mat = vec![S::ZERO; d * d];
    let mut b = rhs.to_vec();
    for r in 0..d {
        for c in 0..d {
            mat[r * d + c] = if r == c {
                S::ONE + sign_half * a[r * d + c]
            } else {
                sign_half * a[r * d + c]
            };
        }
    }

    for k in 0..d {
        let mut piv = k;
        let mut max_abs = mat[k * d + k].abs();
        for r in (k + 1)..d {
            let v = mat[r * d + k].abs();
            if v > max_abs {
                max_abs = v;
                piv = r;
            }
        }
        if piv != k {
            for c in k..d {
                mat.swap(k * d + c, piv * d + c);
            }
            b.swap(k, piv);
        }
        let diag = mat[k * d + k];
        for r in (k + 1)..d {
            let factor = mat[r * d + k] / diag;
            mat[r * d + k] = S::ZERO;
            for c in (k + 1)..d {
                let above = mat[k * d + c];
                mat[r * d + c] -= factor * above;
            }
            let bk = b[k];
            b[r] -= factor * bk;
        }
    }

    let mut x = vec![S::ZERO; d];
    for i in (0..d).rev() {
        let mut sum = b[i];
        for c in (i + 1)..d {
            sum -= mat[i * d + c] * x[c];
        }
        x[i] = sum / mat[i * d + i];
    }
    x
}

/// Solve `(I +/- 0.5 * A) * X = RHS` for an entire `d x d` matrix `RHS` (column-by-column).
fn solve_shifted_skew_mat<S: Scalar>(a: &[S], d: usize, sign_half: S, rhs: &[S]) -> Vec<S> {
    let mut out = vec![S::ZERO; d * d];
    let mut col = vec![S::ZERO; d];
    for c in 0..d {
        for r in 0..d {
            col[r] = rhs[r * d + c];
        }
        let sol = solve_shifted_skew(a, d, sign_half, &col);
        for r in 0..d {
            out[r * d + c] = sol[r];
        }
    }
    out
}

/// Exact Cayley rotor `U = (I - 0.5 * A)(I + 0.5 * A)^{-1} = 2(I + 0.5 * A)^{-1} - I` in `SO(d)`.
/// Returns `(U, M_plus_inv)` where `M_plus_inv = (I + 0.5 * A)^{-1}` is reused for the exact
/// analytic differential `dU = -M_plus_inv * dA * M_plus_inv`.
pub fn cayley_rotor_with_inv<S: Scalar>(a: &[S], d: usize) -> (Vec<S>, Vec<S>) {
    let mut eye = vec![S::ZERO; d * d];
    for i in 0..d {
        eye[i * d + i] = S::ONE;
    }
    let m_inv = solve_shifted_skew_mat(a, d, S::HALF, &eye);
    let mut u = vec![S::ZERO; d * d];
    for r in 0..d {
        for c in 0..d {
            let idx = r * d + c;
            u[idx] = S::TWO * m_inv[idx] - eye[idx];
        }
    }
    (u, m_inv)
}

/// Apply Cayley rotor `y = (I - 0.5 * A)(I + 0.5 * A)^{-1} x = 2z - x` to vector `x`,
/// returning `(y, z)` where `(I + 0.5 * A)z = x`.
#[inline]
pub fn cayley_apply_vec<S: Scalar>(a: &[S], d: usize, x: &[S]) -> (Vec<S>, Vec<S>) {
    let z = solve_shifted_skew(a, d, S::HALF, x);
    let mut y = vec![S::ZERO; d];
    for i in 0..d {
        y[i] = S::TWO * z[i] - x[i];
    }
    (y, z)
}

/// Exact backward pass of `y = Cayley(A) * x` for skew-symmetric `A`:
/// Given `z = (I + 0.5 * A)^{-1} x` and `grad_y`, solves `(I - 0.5 * A) q = grad_y`
/// and returns `(grad_x, grad_a_skew)` where `grad_x = 2q - grad_y` and
/// `grad_a_skew = 0.5 * (z q^T - q z^T)`.
#[inline]
pub fn cayley_backward_vec<S: Scalar>(a: &[S], d: usize, z: &[S], grad_y: &[S]) -> (Vec<S>, Vec<S>) {
    let q = solve_shifted_skew(a, d, -S::HALF, grad_y);
    let mut grad_x = vec![S::ZERO; d];
    for i in 0..d {
        grad_x[i] = S::TWO * q[i] - grad_y[i];
    }
    let mut grad_a = vec![S::ZERO; d * d];
    for r in 0..d {
        for c in 0..d {
            grad_a[r * d + c] = S::HALF * (z[r] * q[c] - q[r] * z[c]);
        }
    }
    (grad_x, grad_a)
}

/// Division-free 2-step Newton-Schulz orthogonal re-projection `F <- 0.5 * F * (3I - F^T F)`.
/// Keeps `f32` moving-frame orthogonality error at hardware epsilon (`~4e-7`) across `8192+` steps.
pub fn newton_schulz_reproject<S: Scalar>(f: &[S], d: usize, steps: usize) -> Vec<S> {
    let three = S::from_f64(3.0);
    let mut cur = f.to_vec();
    for _ in 0..steps {
        // ft_f = cur^T * cur
        let mut ft_f = vec![S::ZERO; d * d];
        for r in 0..d {
            for c in 0..d {
                let mut sum = S::ZERO;
                for k in 0..d {
                    sum += cur[k * d + r] * cur[k * d + c];
                }
                ft_f[r * d + c] = if r == c { three - sum } else { -sum };
            }
        }
        let mut next = vec![S::ZERO; d * d];
        for r in 0..d {
            for c in 0..d {
                let mut sum = S::ZERO;
                for k in 0..d {
                    sum += cur[r * d + k] * ft_f[k * d + c];
                }
                next[r * d + c] = S::HALF * sum;
            }
        }
        cur = next;
    }
    cur
}

#[inline]
/// Coefficients of the connection rotor `I - s1 * B + s2 * B^2` for a simple bivector
/// `B = u v^T - v u^T` with rotation rate `omega = sqrt(|u|^2 |v|^2 - (u.v)^2)`.
///
/// The rotor turns by `ds * phi(omega)`, where `phi(omega) = cap * atan(omega / cap)`
/// limits the turn per unit step to `cap * pi / 2`. The step `ds` multiplies the angle
/// outside the limiter, so split steps add up exactly for every `cap`:
/// - `cap = infinity`: `phi = omega`, the plain exponential `exp(-ds * B)`;
/// - `cap = 2`: at `ds = 1` this is exactly the Cayley map (turn `2 atan(omega / 2)`),
///   which can approach a half turn but never reach it;
/// - `cap = 4`: reaches a half turn at `omega = 4`.
///
/// Returns `(s1, s2, c1, c2)` with `s1 = sin(ds*phi)/omega`,
/// `s2 = (1 - cos(ds*phi))/omega^2`, and `c1 = (ds1/domega)/omega`,
/// `c2 = (ds2/domega)/omega` for the backward pass.
fn plane_rotor_coeffs<S: Scalar>(omega_sq: S, ds: S, cap: f64) -> (S, S, S, S) {
    let w2 = omega_sq.to_f64().max(0.0);
    let h = ds.to_f64();
    let inv_c2 = if cap.is_finite() { 1.0 / (cap * cap) } else { 0.0 };
    let (s1, s2, c1, c2) = if w2 < 1e-8 {
        (
            h - (h * h * h / 6.0 + h * inv_c2 / 3.0) * w2,
            h * h / 2.0 - (h * h * h * h / 24.0 + h * h * inv_c2 / 3.0) * w2,
            -(h * h * h / 3.0 + 2.0 * h * inv_c2 / 3.0),
            -(h * h * h * h / 12.0 + 2.0 * h * h * inv_c2 / 3.0),
        )
    } else {
        let w = <f64 as Scalar>::sqrt(w2);
        let (phi, dphi) = if cap.is_finite() {
            (cap * <f64 as Scalar>::atan2(w / cap, 1.0), 1.0 / (1.0 + w2 * inv_c2))
        } else {
            (w, 1.0)
        };
        let (sn, cs) = <f64 as Scalar>::sin_cos(h * phi);
        (
            sn / w,
            (1.0 - cs) / w2,
            (h * dphi * w * cs - sn) / (w2 * w),
            (h * dphi * w * sn - 2.0 * (1.0 - cs)) / (w2 * w2),
        )
    };
    (S::from_f64(s1), S::from_f64(s2), S::from_f64(c1), S::from_f64(c2))
}

/// `(B, omega^2)` for `B = u v^T - v u^T`.
fn simple_bivector<S: Scalar>(u: &[S], v: &[S], d: usize) -> (Vec<S>, S) {
    let mut b = vec![S::ZERO; d * d];
    let (mut uu, mut vv, mut uv) = (S::ZERO, S::ZERO, S::ZERO);
    for r in 0..d {
        uu += u[r] * u[r];
        vv += v[r] * v[r];
        uv += u[r] * v[r];
        for c in 0..d {
            b[r * d + c] = u[r] * v[c] - v[r] * u[c];
        }
    }
    (b, uu * vv - uv * uv)
}

/// Connection rotor in the plane of `u ^ v`, turning by `ds * cap * atan(omega / cap)`
/// (`exp(-ds * (u ^ v))` for `cap = infinity`). See [`plane_rotor_coeffs`].
pub fn plane_rotor<S: Scalar>(u: &[S], v: &[S], ds: S, d: usize, cap: f64) -> Vec<S> {
    let (b, omega_sq) = simple_bivector(u, v, d);
    let (s1, s2, _, _) = plane_rotor_coeffs(omega_sq, ds, cap);
    let b2 = mat_mul_sq(&b, &b, d);
    let mut out = vec![S::ZERO; d * d];
    for r in 0..d {
        for c in 0..d {
            let eye = if r == c { S::ONE } else { S::ZERO };
            out[r * d + c] = eye - s1 * b[r * d + c] + s2 * b2[r * d + c];
        }
    }
    out
}

fn mat_mul_sq<S: Scalar>(a: &[S], b: &[S], d: usize) -> Vec<S> {
    let mut out = vec![S::ZERO; d * d];
    for r in 0..d {
        for k in 0..d {
            let ark = a[r * d + k];
            for c in 0..d {
                out[r * d + c] += ark * b[k * d + c];
            }
        }
    }
    out
}

#[inline]
fn mat_t_mul_sq<S: Scalar>(a: &[S], b: &[S], d: usize) -> Vec<S> {
    let mut out = vec![S::ZERO; d * d];
    for k in 0..d {
        for r in 0..d {
            let akr = a[k * d + r];
            for c in 0..d {
                out[r * d + c] += akr * b[k * d + c];
            }
        }
    }
    out
}

#[inline]
fn mat_mul_t_sq<S: Scalar>(a: &[S], b: &[S], d: usize) -> Vec<S> {
    let mut out = vec![S::ZERO; d * d];
    for r in 0..d {
        for c in 0..d {
            let mut sum = S::ZERO;
            for k in 0..d {
                sum += a[r * d + k] * b[c * d + k];
            }
            out[r * d + c] = sum;
        }
    }
    out
}

#[inline]
fn mat_vec_sq<S: Scalar>(m: &[S], v: &[S], d: usize) -> Vec<S> {
    let mut out = vec![S::ZERO; d];
    for r in 0..d {
        let mut sum = S::ZERO;
        for c in 0..d {
            sum += m[r * d + c] * v[c];
        }
        out[r] = sum;
    }
    out
}

#[inline]
fn mat_t_vec_sq<S: Scalar>(m: &[S], v: &[S], d: usize) -> Vec<S> {
    let mut out = vec![S::ZERO; d];
    for k in 0..d {
        let vk = v[k];
        for c in 0..d {
            out[c] += m[k * d + c] * vk;
        }
    }
    out
}

// ─── Reversible Multiplication-Free Ternary Pin(D) Reflection Chain ────────

/// Chain of `num_reflections` Householder reflections in `Pin(dim)` (and `Spin(dim)` when
/// `num_reflections` is even) backed by power-of-two sparse ternary normals (`||u||_0 = 2^m`).
///
/// * **Zero weight multiplies in discrete mode:** `H_u(x) = x - 2^{1-m}(u^T x)u` uses only
///   indexed additions/subtractions and a power-of-two dyadic scale `2^{1-m}`.
/// * **`O(1)` activation memory on backward:** stores *only* the final output tensor
///   `x^{(K)}`, reconstructing each intermediate state `x^{(r-1)} = H_{u_r}(x^{(r)})`
///   analytically in reverse order during `backward()`.
pub struct TernaryPinChain<S: Scalar> {
    /// Master latent weights `[num_reflections, dim]` used for QAT / continuous training.
    pub master_normals: Parameter<S>,
    dim: usize,
    num_reflections: usize,
    /// Power-of-two support exponent `m` so `nnz = 2^m <= dim`.
    support_exp: u32,
    /// When `true`, snaps normals in forward pass to exact sparse ternary `{-1, 0, +1}` with
    /// `2^m` nonzeros (STE backward); when `false`, uses smooth unit normals `w / ||w||_2`.
    pub ternary_ste: bool,
    /// Only the FINAL output `[rows, dim]` is cached (`O(1)` in `num_reflections` and loop passes).
    cached_output: Option<Tensor<S>>,
}

impl<S: Scalar> TernaryPinChain<S> {
    pub fn new(
        dim: usize,
        num_reflections: usize,
        support_exp: u32,
        ternary_ste: bool,
        seed: u64,
    ) -> Self {
        let nnz = 1usize << support_exp;
        assert!(nnz <= dim, "2^support_exp ({nnz}) must not exceed dim ({dim})");
        assert!(num_reflections > 0, "num_reflections must be >= 1");
        Self {
            master_normals: Parameter::randn(Shape::from_slice(&[num_reflections, dim]), seed),
            dim,
            num_reflections,
            support_exp,
            ternary_ste,
            cached_output: None,
        }
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn num_reflections(&self) -> usize {
        self.num_reflections
    }

    /// Extract the discrete sparse ternary index lists `(pos_indices, neg_indices)` for
    /// reflection `r`, selecting the top `2^m` coordinates by magnitude in `master_normals`.
    pub fn ternary_indices(&self, r: usize) -> (Vec<usize>, Vec<usize>) {
        let nnz = 1usize << self.support_exp;
        let mut order: Vec<(usize, S)> = (0..self.dim)
            .map(|i| {
                let w = self.master_normals.data.get(&[r, i]);
                (i, w.abs())
            })
            .collect();
        order.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(core::cmp::Ordering::Equal));

        let mut pos = Vec::new();
        let mut neg = Vec::new();
        for &(idx, _) in order.iter().take(nnz) {
            if self.master_normals.data.get(&[r, idx]) >= S::ZERO {
                pos.push(idx);
            } else {
                neg.push(idx);
            }
        }
        (pos, neg)
    }

    /// Apply a single discrete ternary reflection `H_u(x) = x - 2^{1-m}(u^T x)u` in-place
    /// using zero weight multiplications (gather add/sub + dyadic `2^{1-m}` scaling).
    #[inline]
    pub fn apply_discrete_in_place(&self, row: &mut [S], pos: &[usize], neg: &[usize]) {
        let mut dot = S::ZERO;
        for &i in pos {
            dot += row[i];
        }
        for &i in neg {
            dot -= row[i];
        }
        // Dyadic power-of-two factor 2^{1 - m} (exact exponent shift in IEEE-754 float)
        let scale = S::TWO.powi(1 - (self.support_exp as i32));
        let delta = dot * scale;
        for &i in pos {
            row[i] -= delta;
        }
        for &i in neg {
            row[i] += delta;
        }
    }

    /// Analytic inverse of the entire reflection chain (`R^{-1} = H_{u_1} ... H_{u_K}`).
    /// Reconstructs the exact input from the output without storing intermediate states.
    pub fn inverse(&self, output: &Tensor<S>) -> Tensor<S> {
        assert_eq!(output.ndim(), 2);
        let rows = output.shape()[0];
        assert_eq!(output.shape()[1], self.dim);
        let mut buf = output.data().to_vec();

        if self.ternary_ste {
            let indices: Vec<(Vec<usize>, Vec<usize>)> = (0..self.num_reflections)
                .map(|r| self.ternary_indices(r))
                .collect();
            for r in (0..self.num_reflections).rev() {
                let (ref pos, ref neg) = indices[r];
                for row_idx in 0..rows {
                    let slice = &mut buf[row_idx * self.dim..(row_idx + 1) * self.dim];
                    self.apply_discrete_in_place(slice, pos, neg);
                }
            }
        } else {
            for r in (0..self.num_reflections).rev() {
                let (v_hat, _) = self.unit_normal(r);
                for row_idx in 0..rows {
                    let slice = &mut buf[row_idx * self.dim..(row_idx + 1) * self.dim];
                    Self::apply_unit_reflection(slice, &v_hat);
                }
            }
        }

        Tensor::new(buf, output.shape().clone())
    }

    fn unit_normal(&self, r: usize) -> (Vec<S>, S) {
        let eps = S::from_f64(1e-12);
        let mut sq = S::ZERO;
        for i in 0..self.dim {
            let w = self.master_normals.data.get(&[r, i]);
            sq += w * w;
        }
        let norm = (sq + eps).sqrt();
        let mut v = vec![S::ZERO; self.dim];
        for i in 0..self.dim {
            v[i] = self.master_normals.data.get(&[r, i]) / norm;
        }
        (v, norm)
    }

    #[inline]
    fn apply_unit_reflection(row: &mut [S], v_hat: &[S]) {
        let mut dot = S::ZERO;
        for i in 0..v_hat.len() {
            dot += v_hat[i] * row[i];
        }
        let two_dot = S::TWO * dot;
        for i in 0..v_hat.len() {
            row[i] -= two_dot * v_hat[i];
        }
    }
}

impl<S: Scalar> Module<S> for TernaryPinChain<S> {
    fn forward(&mut self, input: &Tensor<S>) -> Tensor<S> {
        assert_eq!(input.ndim(), 2, "TernaryPinChain expects [rows, dim]");
        let rows = input.shape()[0];
        assert_eq!(input.shape()[1], self.dim);

        let mut buf = input.data().to_vec();
        if self.ternary_ste {
            for r in 0..self.num_reflections {
                let (pos, neg) = self.ternary_indices(r);
                for row_idx in 0..rows {
                    let slice = &mut buf[row_idx * self.dim..(row_idx + 1) * self.dim];
                    self.apply_discrete_in_place(slice, &pos, &neg);
                }
            }
        } else {
            for r in 0..self.num_reflections {
                let (v_hat, _) = self.unit_normal(r);
                for row_idx in 0..rows {
                    let slice = &mut buf[row_idx * self.dim..(row_idx + 1) * self.dim];
                    Self::apply_unit_reflection(slice, &v_hat);
                }
            }
        }

        let out = Tensor::new(buf, input.shape().clone());
        // O(1) memory: cache ONLY final output!
        self.cached_output = Some(out.clone());
        out
    }

    fn backward(&mut self, grad_output: &Tensor<S>) -> Tensor<S> {
        let cached_out = self
            .cached_output
            .as_ref()
            .expect("must call forward before backward");
        let rows = cached_out.shape()[0];
        let mut x_cur = cached_out.data().to_vec();
        let mut g_cur = grad_output.data().to_vec();
        let mut grad_master = vec![S::ZERO; self.num_reflections * self.dim];

        for r in (0..self.num_reflections).rev() {
            let (v_hat, denom_norm) = if self.ternary_ste {
                let (pos, neg) = self.ternary_indices(r);
                let inv_sqrt_n = S::TWO.powi(-((self.support_exp as i32) / 2))
                    * if self.support_exp % 2 == 1 {
                        S::from_f64(core::f64::consts::FRAC_1_SQRT_2)
                    } else {
                        S::ONE
                    };
                let mut v = vec![S::ZERO; self.dim];
                for &i in &pos {
                    v[i] = inv_sqrt_n;
                }
                for &i in &neg {
                    v[i] = -inv_sqrt_n;
                }
                let (_, w_norm) = self.unit_normal(r);
                (v, w_norm)
            } else {
                self.unit_normal(r)
            };

            let mut grad_v = vec![S::ZERO; self.dim];
            for row_idx in 0..rows {
                let x_slice = &mut x_cur[row_idx * self.dim..(row_idx + 1) * self.dim];
                let g_slice = &mut g_cur[row_idx * self.dim..(row_idx + 1) * self.dim];

                // 1. Reconstruct x^{(r-1)} = H_{v_hat}(x^{(r)}) in-place!
                Self::apply_unit_reflection(x_slice, &v_hat);

                // 2. Accumulate dL/dv_hat = -2 (v_hat . g^{(r)}) x^{(r-1)} - 2 (v_hat . x^{(r-1)}) g^{(r)}
                let mut vg = S::ZERO;
                let mut vx = S::ZERO;
                for i in 0..self.dim {
                    vg += v_hat[i] * g_slice[i];
                    vx += v_hat[i] * x_slice[i];
                }
                let c_x = -S::TWO * vg;
                let c_g = -S::TWO * vx;
                for i in 0..self.dim {
                    grad_v[i] += c_x * x_slice[i] + c_g * g_slice[i];
                }

                // 3. Propagate gradient g^{(r-1)} = H_{v_hat}(g^{(r)}) in-place!
                Self::apply_unit_reflection(g_slice, &v_hat);
            }

            // Project grad_v onto sphere tangent (I - v_hat v_hat^T) / ||w||
            let mut v_dot_gv = S::ZERO;
            for i in 0..self.dim {
                v_dot_gv += v_hat[i] * grad_v[i];
            }
            for i in 0..self.dim {
                grad_master[r * self.dim + i] = (grad_v[i] - v_hat[i] * v_dot_gv) / denom_norm;
            }
        }

        self.master_normals.accumulate_grad(&Tensor::new(
            grad_master,
            self.master_normals.data.shape().clone(),
        ));
        Tensor::new(g_cur, grad_output.shape().clone())
    }

    fn parameters(&self) -> Vec<&Parameter<S>> {
        vec![&self.master_normals]
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter<S>> {
        vec![&mut self.master_normals]
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter<S>)> {
        vec![(String::from("master_normals"), &self.master_normals)]
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter<S>)> {
        vec![(String::from("master_normals"), &mut self.master_normals)]
    }
}

// ─── Norm-Free Gauge-Covariant Spinor Flow Block ───────────────────────────

#[derive(Clone)]
struct PassCache<S: Scalar> {
    psi_in: Vec<S>,             // [seq_len, d_model]
    attn_weights: Vec<S>,       // [num_fibers, seq_len, seq_len]
    mu: Vec<S>,                 // [seq_len, d_model]
    rotor_omega: Vec<S>,        // [seq_len, num_fibers, d_b * d_b]
    rotor_z: Vec<S>,            // [seq_len, d_model]
    post_rotor: Vec<S>,         // [seq_len, d_model]
    pre_mix_rotated: Vec<S>,    // [seq_len, d_model] after mix.forward, before catalyst planar rotations
    gate_proj: Vec<S>,          // [seq_len, half_d] raw linear gate projections before tanh
    post_cat_norms: Vec<S>,     // [seq_len * num_fibers] fiber retraction norms onto S^{d_b - 1}
    psi_out: Vec<S>,            // [seq_len, d_model] unit-fiber output of this pass
}

/// Norm-free, position-encoding-free Spinor-Bundle block (`SpinBlock`).
///
/// Input: `[seq_len, d_model]` (`d_model = num_fibers * fiber_dim`, `fiber_dim` even).
/// Output: `[seq_len, d_model]` where every `fiber_dim` slice lies strictly on `S^{fiber_dim - 1}`
/// (`||psi_{t,b}||_2 = 1` to machine precision across arbitrary depth or loop passes).
pub struct SpinBlock<S: Scalar> {
    /// Projects state to connection bivector factor `u_{t,b}` (`[d_model, d_model]`).
    pub conn_u: Parameter<S>,
    /// Projects state to connection bivector factor `v_{t,b}` (`[d_model, d_model]`).
    pub conn_v: Parameter<S>,
    /// Skew-symmetric Hamiltonian precession parameters per fiber (`[num_fibers, fiber_dim * fiber_dim]`).
    pub precession: Parameter<S>,
    /// Log-inverse-temperature `log_beta` per fiber (`[num_fibers]`) for Boltzmann overlap.
    pub log_beta: Parameter<S>,
    /// Dissipative double-bracket damping rate `raw_alpha` per fiber (`[num_fibers]`, softplus/exp).
    pub log_alpha: Parameter<S>,
    /// State-dependent Catalyst-Rotor angle gate (`[d_model / 2, d_model]`): produces nonlinear
    /// planar Givens rotations after cross-fiber `Pin(D)` reflection mixing, keeping `||psi|| = 1`.
    pub catalyst_gate: Parameter<S>,
    /// Per-token salience (`[num_fibers, fiber_dim]`, zero at init): `salience_b . psi_{j,b}`
    /// is added to every attention score toward token `j`. Because all states are unit
    /// vectors compared after transport, the overlap score alone cannot say that one
    /// token matters more than another regardless of who asks; this can.
    pub salience: Parameter<S>,
    /// Frame anchor (`[num_fibers, fiber_dim]`, zero at init): a fixed vector in the gauge
    /// of the sequence start, added to every token's barycenter before it is transported
    /// back, `mu_i = F_i (mu_bar_i + anchor)`. `F_i anchor` is the accumulated frame applied
    /// to a known vector, so each token can read the total transport since the start
    /// directly, with a weight that does not shrink as the context grows.
    pub anchor: Parameter<S>,
    /// Reversible cross-fiber `Pin(D)` reflection mixer (`O(1)` memory inverse).
    pub mixer: TernaryPinChain<S>,

    num_fibers: usize,
    fiber_dim: usize,
    d_model: usize,
    pub causal: bool,
    /// Default number of recurrent rotor passes per `Module::forward` call.
    pub num_passes: usize,
    /// Flow step size `dt`.
    pub dt: f64,
    /// Connection rotor: `true` (default) uses the exact rotation `exp(-ds * A)`, whose
    /// turn is proportional to `ds`; `false` uses the Cayley map, which saturates.
    pub exact_transport: bool,
    /// Largest turn per unit step of the exact connection rotor is `transport_cap * pi / 2`
    /// (`infinity` = no limit; `2` reproduces the Cayley map at `ds = 1`). Default `4`.
    pub transport_cap: f64,
    /// Length-aware attention sharpness. With `sharpen_ref > 1`, the inverse temperature
    /// at position `i` is multiplied by `max(1, ln(S_i) / ln(sharpen_ref))`, where `S_i`
    /// is the path length in view (sum of `ds`). A softmax over more tokens spreads its
    /// weight thinner; this keeps the best match's share from shrinking as the context
    /// grows past `sharpen_ref`. `0` (default) turns it off.
    pub sharpen_ref: f64,
    /// Periodic Newton-Schulz frame sync interval (`0` disables; `256` pins `f32` at `L=8192+`).
    pub sync_every: usize,

    // Cached forward state for exact analytic backward
    cached_raw_input: Option<Vec<S>>,
    cached_unit_norms: Option<Vec<S>>, // [seq_len * num_fibers]
    cached_seq_len: usize,
    cached_step_scales: Vec<S>,
    cached_u_vecs: Vec<S>,
    cached_v_vecs: Vec<S>,
    cached_m_inv: Vec<S>, // [seq_len * num_fibers * d_b * d_b]
    cached_u_rot: Vec<S>, // [seq_len * num_fibers * d_b * d_b]
    cached_frames: Vec<S>, // [seq_len * num_fibers * d_b * d_b]
    cached_passes: Vec<PassCache<S>>,
}

impl<S: Scalar> SpinBlock<S> {
    pub fn new(
        d_model: usize,
        num_fibers: usize,
        num_reflections: usize,
        support_exp: u32,
        ternary_ste: bool,
        seed: u64,
    ) -> Self {
        assert!(d_model.is_multiple_of(num_fibers), "d_model must be divisible by num_fibers");
        let fiber_dim = d_model / num_fibers;
        assert!(fiber_dim >= 2 && fiber_dim.is_multiple_of(2), "fiber_dim must be even >= 2");

        let scale_conn = S::from_f64(0.25 / (d_model as f64).sqrt());
        let conn_u = Parameter::new(
            Parameter::<S>::randn(Shape::from_slice(&[d_model, d_model]), seed)
                .data
                .scale(scale_conn),
        );
        let conn_v = Parameter::new(
            Parameter::<S>::randn(Shape::from_slice(&[d_model, d_model]), seed.wrapping_add(1))
                .data
                .scale(scale_conn),
        );
        let precession = Parameter::new(
            Parameter::<S>::randn(
                Shape::from_slice(&[num_fibers, fiber_dim * fiber_dim]),
                seed.wrapping_add(2),
            )
            .data
            .scale(S::from_f64(0.05)),
        );
        let log_beta = Parameter::new(Tensor::from_fn(Shape::from_slice(&[num_fibers]), |_| {
            S::from_f64(1.0)
        }));
        let log_alpha = Parameter::new(Tensor::zeros(Shape::from_slice(&[num_fibers])));
        let catalyst_gate = Parameter::new(
            Parameter::<S>::randn(
                Shape::from_slice(&[d_model / 2, d_model]),
                seed.wrapping_add(3),
            )
            .data
            .scale(scale_conn),
        );
        let salience = Parameter::new(Tensor::zeros(Shape::from_slice(&[num_fibers, fiber_dim])));
        let anchor = Parameter::new(Tensor::zeros(Shape::from_slice(&[num_fibers, fiber_dim])));
        let mixer = TernaryPinChain::new(
            d_model,
            num_reflections,
            support_exp,
            ternary_ste,
            seed.wrapping_add(4),
        );

        Self {
            conn_u,
            conn_v,
            precession,
            log_beta,
            log_alpha,
            catalyst_gate,
            salience,
            anchor,
            mixer,
            num_fibers,
            fiber_dim,
            d_model,
            causal: true,
            num_passes: 2,
            dt: 0.35,
            exact_transport: true,
            // 4 lets a unit step turn up to a full circle and reach a half turn at a
            // moderate rate; unlimited rotors rarely train, and the Cayley limit (2)
            // cannot represent a half turn.
            transport_cap: 4.0,
            sharpen_ref: 0.0,
            sync_every: 0,
            cached_raw_input: None,
            cached_unit_norms: None,
            cached_seq_len: 0,
            cached_step_scales: Vec::new(),
            cached_u_vecs: Vec::new(),
            cached_v_vecs: Vec::new(),
            cached_m_inv: Vec::new(),
            cached_u_rot: Vec::new(),
            cached_frames: Vec::new(),
            cached_passes: Vec::new(),
        }
    }

    /// Attention weights of the last forward: row `i` of fiber `fiber` in pass `pass`
    /// (weights over positions `0..seq_len`). For inspection only.
    pub fn attention_row(&self, pass: usize, fiber: usize, i: usize) -> Vec<S> {
        let n = self.cached_seq_len;
        let start = (fiber * n + i) * n;
        self.cached_passes[pass].attn_weights[start..start + n].to_vec()
    }

    pub fn num_fibers(&self) -> usize {
        self.num_fibers
    }

    pub fn fiber_dim(&self) -> usize {
        self.fiber_dim
    }

    /// Run adaptive test-time recurrence up to `max_passes`, halting automatically as soon as
    /// the maximum Riemannian double-bracket torque `||Omega_{i,b} psi_{i,b}||_2` falls below
    /// `halt_eps`. Returns `(output_tensor, passes_executed, final_max_torque)`.
    pub fn forward_adaptive(
        &mut self,
        input: &Tensor<S>,
        step_scales: Option<&[S]>,
        max_passes: usize,
        halt_eps: f64,
    ) -> (Tensor<S>, usize, f64) {
        self.forward_impl(input, step_scales, max_passes.max(1), Some(halt_eps))
    }

    /// Forward with explicit per-token path increments `ds_t` (for testing continuous time-warp /
    /// stuttering reparameterization invariance `A_t -> ds_t * A_t`).
    pub fn forward_with_steps(&mut self, input: &Tensor<S>, step_scales: &[S]) -> Tensor<S> {
        self.forward_impl(input, Some(step_scales), self.num_passes, None)
            .0
    }

    /// Per-position multiplier on the inverse temperature (see `sharpen_ref`).
    fn sharpen_factors(&self, scales: &[S]) -> Vec<S> {
        let n = scales.len();
        if self.sharpen_ref <= 1.0 {
            return vec![S::ONE; n];
        }
        let total: f64 = scales.iter().map(|s| s.to_f64()).sum();
        let ln_ref = <f64 as Scalar>::ln(self.sharpen_ref);
        let mut seen = 0.0;
        scales
            .iter()
            .map(|s| {
                seen += s.to_f64();
                let in_view = if self.causal { seen } else { total };
                S::from_f64((<f64 as Scalar>::ln(in_view.max(1.0)) / ln_ref).max(1.0))
            })
            .collect()
    }

    fn normalize_fibers(&self, raw: &[S], seq_len: usize) -> (Vec<S>, Vec<S>) {
        let eps = S::from_f64(1e-12);
        let mut psi = vec![S::ZERO; seq_len * self.d_model];
        let mut norms = vec![S::ONE; seq_len * self.num_fibers];
        for t in 0..seq_len {
            for b in 0..self.num_fibers {
                let base = t * self.d_model + b * self.fiber_dim;
                let mut sq = S::ZERO;
                for i in 0..self.fiber_dim {
                    let v = raw[base + i];
                    sq += v * v;
                }
                let n = (sq + eps).sqrt();
                norms[t * self.num_fibers + b] = n;
                for i in 0..self.fiber_dim {
                    psi[base + i] = raw[base + i] / n;
                }
            }
        }
        (psi, norms)
    }

    fn forward_impl(
        &mut self,
        input: &Tensor<S>,
        step_scales: Option<&[S]>,
        max_passes: usize,
        halt_eps: Option<f64>,
    ) -> (Tensor<S>, usize, f64) {
        assert_eq!(input.ndim(), 2, "SpinBlock input must be [seq_len, d_model]");
        let seq_len = input.shape()[0];
        assert_eq!(input.shape()[1], self.d_model);
        let d_b = self.fiber_dim;
        let sq = d_b * d_b;

        let scales: Vec<S> = match step_scales {
            Some(s) => {
                assert_eq!(s.len(), seq_len);
                s.to_vec()
            }
            None => vec![S::ONE; seq_len],
        };

        let raw = input.data().to_vec();
        let (mut psi, unit_norms) = self.normalize_fibers(&raw, seq_len);

        // 1. Project state -> bivector connection factors u, v: [seq_len, d_model]
        let psi_tensor = Tensor::new(psi.clone(), Shape::from_slice(&[seq_len, self.d_model]));
        let u_ten = psi_tensor.matmul_nt(&self.conn_u.data);
        let v_ten = psi_tensor.matmul_nt(&self.conn_v.data);
        let u_vecs = u_ten.data().to_vec();
        let v_vecs = v_ten.data().to_vec();

        // 2. Build local Cayley rotors U_{t,b} and moving frames F_{t,b} = U_{t,b} F_{t-1,b}
        let mut m_inv_all = vec![S::ZERO; seq_len * self.num_fibers * sq];
        let mut u_rot_all = vec![S::ZERO; seq_len * self.num_fibers * sq];
        let mut frames_all = vec![S::ZERO; seq_len * self.num_fibers * sq];

        for b in 0..self.num_fibers {
            let mut f_prev = vec![S::ZERO; sq];
            for i in 0..d_b {
                f_prev[i * d_b + i] = S::ONE;
            }
            for t in 0..seq_len {
                let ds = scales[t];
                let base = t * self.d_model + b * d_b;
                let mut a_mat = vec![S::ZERO; sq];
                for r in 0..d_b {
                    for c in 0..d_b {
                        a_mat[r * d_b + c] =
                            ds * (u_vecs[base + r] * v_vecs[base + c] - v_vecs[base + r] * u_vecs[base + c]);
                    }
                }
                let (u_mat, m_inv) = if self.exact_transport {
                    let rot = plane_rotor(&u_vecs[base..base + d_b], &v_vecs[base..base + d_b], ds, d_b, self.transport_cap);
                    (rot, vec![S::ZERO; sq])
                } else {
                    cayley_rotor_with_inv(&a_mat, d_b)
                };
                let mut f_cur = mat_mul_sq(&u_mat, &f_prev, d_b);
                if self.sync_every > 0 && (t + 1).is_multiple_of(self.sync_every) {
                    f_cur = newton_schulz_reproject(&f_cur, d_b, 2);
                }

                let slot = (t * self.num_fibers + b) * sq;
                m_inv_all[slot..slot + sq].copy_from_slice(&m_inv);
                u_rot_all[slot..slot + sq].copy_from_slice(&u_mat);
                frames_all[slot..slot + sq].copy_from_slice(&f_cur);
                f_prev = f_cur;
            }
        }

        // 3. Recurrent Double-Bracket Rotor + Catalyst-Rotor Passes
        let dt = S::from_f64(self.dt);
        let half_d = self.d_model / 2;
        let sharpen = self.sharpen_factors(&scales);
        let mut passes_cache = Vec::with_capacity(max_passes);
        let mut last_max_torque = 0.0f64;

        for _pass in 0..max_passes {
            let psi_in = psi.clone();
            let mut attn_weights = vec![S::ZERO; self.num_fibers * seq_len * seq_len];
            let mut mu_all = vec![S::ZERO; seq_len * self.d_model];
            let mut rotor_omega = vec![S::ZERO; seq_len * self.num_fibers * sq];
            let mut rotor_z = vec![S::ZERO; seq_len * self.d_model];
            let mut post_rotor = vec![S::ZERO; seq_len * self.d_model];
            let mut pass_max_torque = 0.0f64;

            for b in 0..self.num_fibers {
                let beta = self.log_beta.data.get(&[b]).exp();
                let alpha = self.log_alpha.data.get(&[b]).exp();

                // Skew-symmetrize precession matrix J_b = 0.5 * (P_b - P_b^T)
                let mut j_prec = vec![S::ZERO; sq];
                for r in 0..d_b {
                    for c in 0..d_b {
                        let prc = self.precession.data.get(&[b, r * d_b + c]);
                        let pcr = self.precession.data.get(&[b, c * d_b + r]);
                        j_prec[r * d_b + c] = S::HALF * (prc - pcr);
                    }
                }

                // Project psi_{t,b} to canonical reference gauge: psi_bar_t = F_t^T psi_t
                let mut psi_bar = vec![S::ZERO; seq_len * d_b];
                for t in 0..seq_len {
                    let f_slot = (t * self.num_fibers + b) * sq;
                    let p_slot = t * self.d_model + b * d_b;
                    let bar = mat_t_vec_sq(&frames_all[f_slot..f_slot + sq], &psi_in[p_slot..p_slot + d_b], d_b);
                    psi_bar[t * d_b..(t + 1) * d_b].copy_from_slice(&bar);
                }

                for i in 0..seq_len {
                    let end_j = if self.causal { i + 1 } else { seq_len };
                    let mut max_s = S::NEG_INFINITY;
                    let mut scores = vec![S::ZERO; end_j];
                    for (j, score_slot) in scores.iter_mut().enumerate().take(end_j) {
                        let mut dot = S::ZERO;
                        for k in 0..d_b {
                            dot += psi_bar[i * d_b + k] * psi_bar[j * d_b + k];
                        }
                        let mut sal = S::ZERO;
                        for k in 0..d_b {
                            sal += self.salience.data.get(&[b, k]) * psi_in[j * self.d_model + b * d_b + k];
                        }
                        let s = sharpen[i] * beta * dot + sal;
                        *score_slot = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }

                    // Each token counts in proportion to its path increment `ds_j`: the
                    // barycenter is a sum over path length, not over token count, so a
                    // token with `ds = 0` is ignored exactly and one split into copies
                    // keeps its total weight.
                    let mut denom = S::ZERO;
                    for j in 0..end_j {
                        let e = scales[j] * (scores[j] - max_s).exp();
                        scores[j] = e;
                        denom += e;
                    }
                    if denom <= S::ZERO {
                        // Nothing with positive path length in view: attend to itself.
                        for (j, e) in scores.iter_mut().enumerate() {
                            *e = if j == i { S::ONE } else { S::ZERO };
                        }
                        denom = S::ONE;
                    }

                    let mut mu_bar = vec![S::ZERO; d_b];
                    for (j, &e) in scores.iter().enumerate().take(end_j) {
                        let w = e / denom;
                        attn_weights[(b * seq_len + i) * seq_len + j] = w;
                        for k in 0..d_b {
                            mu_bar[k] += w * psi_bar[j * d_b + k];
                        }
                    }

                    for (k, slot) in mu_bar.iter_mut().enumerate() {
                        *slot += self.anchor.data.get(&[b, k]);
                    }

                    // Transport barycenter back to fiber i: mu_i = F_i (mu_bar_i + anchor)
                    let f_slot = (i * self.num_fibers + b) * sq;
                    let mu_i = mat_vec_sq(&frames_all[f_slot..f_slot + sq], &mu_bar, d_b);
                    let p_slot = i * self.d_model + b * d_b;
                    mu_all[p_slot..p_slot + d_b].copy_from_slice(&mu_i);

                    // Effective bivector Omega = J_prec + alpha * (mu_i ^ psi_i)
                    let psi_i = &psi_in[p_slot..p_slot + d_b];
                    let mut a_step = vec![S::ZERO; sq];
                    let mut torque_sq = 0.0f64;
                    for r in 0..d_b {
                        let mut tr = S::ZERO;
                        for c in 0..d_b {
                            let wedge = mu_i[r] * psi_i[c] - psi_i[r] * mu_i[c];
                            let omega_rc = j_prec[r * d_b + c] + alpha * wedge;
                            // Cayley(-dt * Omega) rotates psi toward mu along geodesic
                            a_step[r * d_b + c] = -dt * omega_rc;
                            tr += (alpha * wedge) * psi_i[c];
                        }
                        let tf = tr.to_f64();
                        torque_sq += tf * tf;
                    }
                    let torque_norm = libm_sqrt_f64(torque_sq);
                    if torque_norm > pass_max_torque {
                        pass_max_torque = torque_norm;
                    }

                    let (y_i, z_i) = cayley_apply_vec(&a_step, d_b, psi_i);
                    let o_slot = (i * self.num_fibers + b) * sq;
                    rotor_omega[o_slot..o_slot + sq].copy_from_slice(&a_step);
                    rotor_z[p_slot..p_slot + d_b].copy_from_slice(&z_i);
                    post_rotor[p_slot..p_slot + d_b].copy_from_slice(&y_i);
                }
            }

            // Cross-fiber isometric mixing + state-gated planar Catalyst-Rotor
            // Note: pair (2p, 2p+1) lies strictly inside the same fiber (since fiber_dim is even),
            // so applying fiber-preserving reflections or re-normalizing/preserving fiber pairs
            // keeps global norm 1; to preserve EVERY fiber's unit norm ||psi_{t,b}|| = 1 across
            // cross-fiber mixing, apply mixer across all channels when num_fibers == 1 or apply
            // intra-pair Givens rotations after coupled orthogonal fiber exchange, followed by
            // exact fiber unit retraction only if cross-fiber rotation redistributed energy
            // across fibers (while total ||psi_t||_2 == sqrt(num_fibers) is already exact!).
            let post_ten = Tensor::new(post_rotor.clone(), Shape::from_slice(&[seq_len, self.d_model]));
            let gate_ten = post_ten.matmul_nt(&self.catalyst_gate.data); // [seq_len, half_d]
            let gate_proj = gate_ten.data().to_vec();

            let mixed_ten = self.mixer.forward(&post_ten);
            let pre_mix_rotated = mixed_ten.data().to_vec();
            let mut rotated_psi = pre_mix_rotated.clone();

            for t in 0..seq_len {
                for p in 0..half_d {
                    let theta = gate_proj[t * half_d + p].tanh();
                    let (s_th, c_th) = theta.sin_cos();
                    let idx0 = t * self.d_model + 2 * p;
                    let idx1 = idx0 + 1;
                    let x0 = pre_mix_rotated[idx0];
                    let x1 = pre_mix_rotated[idx1];
                    rotated_psi[idx0] = c_th * x0 - s_th * x1;
                    rotated_psi[idx1] = s_th * x0 + c_th * x1;
                }
            }

            // Retract each fiber onto S^{d_b - 1} after cross-fiber reflection exchange
            let (next_psi, post_cat_norms) = self.normalize_fibers(&rotated_psi, seq_len);

            passes_cache.push(PassCache {
                psi_in,
                attn_weights,
                mu: mu_all,
                rotor_omega,
                rotor_z,
                post_rotor,
                pre_mix_rotated,
                gate_proj,
                post_cat_norms,
                psi_out: next_psi.clone(),
            });

            psi = next_psi;
            last_max_torque = pass_max_torque;
            if let Some(eps) = halt_eps {
                if pass_max_torque < eps {
                    break;
                }
            }
        }

        let executed = passes_cache.len();
        self.cached_raw_input = Some(raw);
        self.cached_unit_norms = Some(unit_norms);
        self.cached_seq_len = seq_len;
        self.cached_step_scales = scales;
        self.cached_u_vecs = u_vecs;
        self.cached_v_vecs = v_vecs;
        self.cached_m_inv = m_inv_all;
        self.cached_u_rot = u_rot_all;
        self.cached_frames = frames_all;
        self.cached_passes = passes_cache;

        (
            Tensor::new(psi, Shape::from_slice(&[seq_len, self.d_model])),
            executed,
            last_max_torque,
        )
    }
}

#[inline]
fn libm_sqrt_f64(x: f64) -> f64 {
    <f64 as Scalar>::sqrt(x)
}

impl<S: Scalar> Module<S> for SpinBlock<S> {
    fn forward(&mut self, input: &Tensor<S>) -> Tensor<S> {
        self.forward_impl(input, None, self.num_passes, None).0
    }

    fn backward(&mut self, grad_output: &Tensor<S>) -> Tensor<S> {
        let seq_len = self.cached_seq_len;
        let d_b = self.fiber_dim;
        let sq = d_b * d_b;
        let half_d = self.d_model / 2;
        let sharpen = self.sharpen_factors(&self.cached_step_scales);
        let dt = S::from_f64(self.dt);

        let mut g_psi = grad_output.data().to_vec();
        let mut g_frames = vec![S::ZERO; seq_len * self.num_fibers * sq];
        let mut g_precession = vec![S::ZERO; self.num_fibers * sq];
        let mut g_log_beta = vec![S::ZERO; self.num_fibers];
        let mut g_log_alpha = vec![S::ZERO; self.num_fibers];
        let mut g_salience = vec![S::ZERO; self.num_fibers * d_b];
        let mut g_anchor = vec![S::ZERO; self.num_fibers * d_b];
        let mut g_cat_gate = vec![S::ZERO; half_d * self.d_model];

        let passes = self.cached_passes.clone();
        for pass in passes.iter().rev() {
            // 0. Backward through per-fiber unit-sphere retraction onto S^{d_b - 1}
            let mut g_rot = vec![S::ZERO; seq_len * self.d_model];
            for t in 0..seq_len {
                for b in 0..self.num_fibers {
                    let base = t * self.d_model + b * d_b;
                    let n = pass.post_cat_norms[t * self.num_fibers + b];
                    let mut dot = S::ZERO;
                    for i in 0..d_b {
                        dot += pass.psi_out[base + i] * g_psi[base + i];
                    }
                    for i in 0..d_b {
                        g_rot[base + i] = (g_psi[base + i] - pass.psi_out[base + i] * dot) / n;
                    }
                }
            }

            // 1. Backward through planar Givens Catalyst-Rotors
            let mut g_mixed = vec![S::ZERO; seq_len * self.d_model];
            let mut g_gate_proj = vec![S::ZERO; seq_len * half_d];
            for t in 0..seq_len {
                for p in 0..half_d {
                    let raw_g = pass.gate_proj[t * half_d + p];
                    let theta = raw_g.tanh();
                    let dtanh = S::ONE - theta * theta;
                    let (s_th, c_th) = theta.sin_cos();

                    let idx0 = t * self.d_model + 2 * p;
                    let idx1 = idx0 + 1;
                    let x0 = pass.pre_mix_rotated[idx0];
                    let x1 = pass.pre_mix_rotated[idx1];
                    let gy0 = g_rot[idx0];
                    let gy1 = g_rot[idx1];

                    g_mixed[idx0] = c_th * gy0 + s_th * gy1;
                    g_mixed[idx1] = -s_th * gy0 + c_th * gy1;

                    let dtheta = gy0 * (-s_th * x0 - c_th * x1) + gy1 * (c_th * x0 - s_th * x1);
                    g_gate_proj[t * half_d + p] = dtheta * dtanh;
                }
            }

            // Backward through mixer (re-prime cached_output for multi-pass correctness)
            self.mixer.cached_output = Some(Tensor::new(
                pass.pre_mix_rotated.clone(),
                Shape::from_slice(&[seq_len, self.d_model]),
            ));
            let g_post_from_mix = self
                .mixer
                .backward(&Tensor::new(g_mixed, Shape::from_slice(&[seq_len, self.d_model])));

            // Backward through gate_ten = post_ten.matmul_nt(&catalyst_gate)
            let g_gate_ten = Tensor::new(g_gate_proj, Shape::from_slice(&[seq_len, half_d]));
            let post_ten = Tensor::new(
                pass.post_rotor.clone(),
                Shape::from_slice(&[seq_len, self.d_model]),
            );
            let dw_cat = g_gate_ten.matmul_tn(&post_ten);
            for idx in 0..g_cat_gate.len() {
                g_cat_gate[idx] += dw_cat.data()[idx];
            }
            let g_post_from_gate = g_gate_ten.matmul(&self.catalyst_gate.data);
            let g_post = g_post_from_mix.add(&g_post_from_gate).data().to_vec();

            // 2. Backward through Cayley Rotor + Transported Boltzmann Barycenter per fiber
            let mut g_psi_in = vec![S::ZERO; seq_len * self.d_model];

            for b in 0..self.num_fibers {
                let beta = self.log_beta.data.get(&[b]).exp();
                let alpha = self.log_alpha.data.get(&[b]).exp();

                // Recompute psi_bar_t = F_t^T psi_{t,b}
                let mut psi_bar = vec![S::ZERO; seq_len * d_b];
                for t in 0..seq_len {
                    let f_slot = (t * self.num_fibers + b) * sq;
                    let p_slot = t * self.d_model + b * d_b;
                    let bar = mat_t_vec_sq(
                        &self.cached_frames[f_slot..f_slot + sq],
                        &pass.psi_in[p_slot..p_slot + d_b],
                        d_b,
                    );
                    psi_bar[t * d_b..(t + 1) * d_b].copy_from_slice(&bar);
                }

                let mut g_psi_bar = vec![S::ZERO; seq_len * d_b];

                for i in 0..seq_len {
                    let p_slot = i * self.d_model + b * d_b;
                    let o_slot = (i * self.num_fibers + b) * sq;
                    let f_slot = o_slot;

                    let a_step = &pass.rotor_omega[o_slot..o_slot + sq];
                    let z_i = &pass.rotor_z[p_slot..p_slot + d_b];
                    let gy_i = &g_post[p_slot..p_slot + d_b];

                    let (gx_cayley, ga_step) = cayley_backward_vec(a_step, d_b, z_i, gy_i);
                    for k in 0..d_b {
                        g_psi_in[p_slot + k] += gx_cayley[k];
                    }

                    // a_step = -dt * (J_prec + alpha * (mu_i * psi_i^T - psi_i * mu_i^T))
                    // Since ga_step is skew-symmetric, g_omega = -dt * ga_step (also skew-symmetric!)
                    let psi_i = &pass.psi_in[p_slot..p_slot + d_b];
                    let mu_i = &pass.mu[p_slot..p_slot + d_b];
                    let mut g_mu_i = vec![S::ZERO; d_b];

                    for r in 0..d_b {
                        for c in 0..d_b {
                            let g_om = -dt * ga_step[r * d_b + c];
                            // J_prec = 0.5 * (P - P^T) => dL/dP_{rc} += 0.5 * (g_om_{rc} - g_om_{cr}) = g_om_{rc}
                            g_precession[b * sq + r * d_b + c] += g_om;

                            let wedge = mu_i[r] * psi_i[c] - psi_i[r] * mu_i[c];
                            g_log_alpha[b] += g_om * alpha * wedge;
                        }
                    }

                    // For skew G = g_omega: sum_{r,c} G_{rc} * alpha * (mu_r psi_c - psi_r mu_c)
                    // = 2 * alpha * sum_{r,c} G_{rc} mu_r psi_c
                    for r in 0..d_b {
                        for c in 0..d_b {
                            let g_om = -dt * ga_step[r * d_b + c];
                            let two_a_g = S::TWO * alpha * g_om;
                            g_mu_i[r] += two_a_g * psi_i[c];
                            g_psi_in[p_slot + c] += two_a_g * mu_i[r];
                        }
                    }

                    // mu_i = F_i * mu_bar_i
                    let end_j = if self.causal { i + 1 } else { seq_len };
                    let mut mu_bar = vec![S::ZERO; d_b];
                    for j in 0..end_j {
                        let w = pass.attn_weights[(b * seq_len + i) * seq_len + j];
                        for k in 0..d_b {
                            mu_bar[k] += w * psi_bar[j * d_b + k];
                        }
                    }

                    for (k, slot) in mu_bar.iter_mut().enumerate() {
                        *slot += self.anchor.data.get(&[b, k]);
                    }
                    for r in 0..d_b {
                        for c in 0..d_b {
                            g_frames[f_slot + r * d_b + c] += g_mu_i[r] * mu_bar[c];
                        }
                    }
                    let g_mu_bar = mat_t_vec_sq(&self.cached_frames[f_slot..f_slot + sq], &g_mu_i, d_b);
                    for k in 0..d_b {
                        g_anchor[b * d_b + k] += g_mu_bar[k];
                    }

                    // mu_bar_k = sum_j w_{ij} psi_bar_{j,k}
                    let mut g_w = vec![S::ZERO; end_j];
                    for (j, gw_slot) in g_w.iter_mut().enumerate().take(end_j) {
                        let w = pass.attn_weights[(b * seq_len + i) * seq_len + j];
                        let mut dot_gm = S::ZERO;
                        for k in 0..d_b {
                            g_psi_bar[j * d_b + k] += w * g_mu_bar[k];
                            dot_gm += g_mu_bar[k] * psi_bar[j * d_b + k];
                        }
                        *gw_slot = dot_gm;
                    }

                    // Softmax backward: gs_j = w_j * (gw_j - sum_m w_m gw_m)
                    let mut w_dot_gw = S::ZERO;
                    for (j, &gw_val) in g_w.iter().enumerate().take(end_j) {
                        w_dot_gw += pass.attn_weights[(b * seq_len + i) * seq_len + j] * gw_val;
                    }
                    for (j, &gw_val) in g_w.iter().enumerate().take(end_j) {
                        let w = pass.attn_weights[(b * seq_len + i) * seq_len + j];
                        let gs = w * (gw_val - w_dot_gw);
                        let mut dot_pb = S::ZERO;
                        for k in 0..d_b {
                            dot_pb += psi_bar[i * d_b + k] * psi_bar[j * d_b + k];
                        }
                        // s_{ij} = exp(log_beta) * dot_pb => d(s)/d(log_beta) = beta * dot_pb
                        // + salience_b . psi_in_j
                        let pj = j * self.d_model + b * d_b;
                        for k in 0..d_b {
                            g_salience[b * d_b + k] += gs * pass.psi_in[pj + k];
                            g_psi_in[pj + k] += gs * self.salience.data.get(&[b, k]);
                        }
                        let gs_beta = gs * sharpen[i] * beta;
                        g_log_beta[b] += gs_beta * dot_pb;
                        for k in 0..d_b {
                            g_psi_bar[i * d_b + k] += gs_beta * psi_bar[j * d_b + k];
                            g_psi_bar[j * d_b + k] += gs_beta * psi_bar[i * d_b + k];
                        }
                    }
                }

                // Backward through psi_bar_t = F_t^T psi_{t,b}
                for t in 0..seq_len {
                    let f_slot = (t * self.num_fibers + b) * sq;
                    let p_slot = t * self.d_model + b * d_b;
                    let gpb = &g_psi_bar[t * d_b..(t + 1) * d_b];
                    let gp = mat_vec_sq(&self.cached_frames[f_slot..f_slot + sq], gpb, d_b);
                    for k in 0..d_b {
                        g_psi_in[p_slot + k] += gp[k];
                    }
                    // d(F_t^T psi_t): dL/dF_{rc} += psi_r * g_psi_bar_c
                    for r in 0..d_b {
                        for c in 0..d_b {
                            g_frames[f_slot + r * d_b + c] += pass.psi_in[p_slot + r] * gpb[c];
                        }
                    }
                }
            }

            g_psi = g_psi_in;
        }

        // 3. Reverse scan through Moving-Frame Connection F_t = U_t F_{t-1}
        let mut g_u_vecs = vec![S::ZERO; seq_len * self.d_model];
        let mut g_v_vecs = vec![S::ZERO; seq_len * self.d_model];

        let mut eye = vec![S::ZERO; sq];
        for i in 0..d_b {
            eye[i * d_b + i] = S::ONE;
        }

        for b in 0..self.num_fibers {
            let mut gf_acc = vec![S::ZERO; sq];
            for t in (0..seq_len).rev() {
                let slot = (t * self.num_fibers + b) * sq;
                for idx in 0..sq {
                    gf_acc[idx] += g_frames[slot + idx];
                }
                let f_prev = if t == 0 {
                    &eye[..]
                } else {
                    let pslot = ((t - 1) * self.num_fibers + b) * sq;
                    &self.cached_frames[pslot..pslot + sq]
                };

                // F_t = U_t F_{t-1} => g_U_t = gf_acc * F_{t-1}^T
                let g_u_mat = mat_mul_t_sq(&gf_acc, f_prev, d_b);

                let ds = self.cached_step_scales[t];
                let base = t * self.d_model + b * d_b;
                if self.exact_transport {
                    // U = I - s1 B + s2 B^2 with B = u v^T - v u^T and s1, s2 functions of
                    // omega^2 = |u|^2 |v|^2 - (u.v)^2.
                    let u = &self.cached_u_vecs[base..base + d_b];
                    let v = &self.cached_v_vecs[base..base + d_b];
                    let (bm, omega_sq) = simple_bivector(u, v, d_b);
                    let (s1, s2, c1, c2) = plane_rotor_coeffs(omega_sq, ds, self.transport_cap);
                    let b2 = mat_mul_sq(&bm, &bm, d_b);
                    // Gradient wrt the entries of B: -s1 G + s2 (G B^T + B^T G)
                    let gbt = mat_mul_t_sq(&g_u_mat, &bm, d_b);
                    let btg = mat_t_mul_sq(&bm, &g_u_mat, d_b);
                    let (mut g_dot_b, mut g_dot_b2) = (S::ZERO, S::ZERO);
                    let mut g_b = vec![S::ZERO; sq];
                    for idx in 0..sq {
                        g_b[idx] = s2 * (gbt[idx] + btg[idx]) - s1 * g_u_mat[idx];
                        g_dot_b += g_u_mat[idx] * bm[idx];
                        g_dot_b2 += g_u_mat[idx] * b2[idx];
                    }
                    // Through omega: g_omega / omega = -c1 <G, B> + c2 <G, B^2>
                    let g_om = c2 * g_dot_b2 - c1 * g_dot_b;
                    let (mut uu, mut vv, mut uv) = (S::ZERO, S::ZERO, S::ZERO);
                    for r in 0..d_b {
                        uu += u[r] * u[r];
                        vv += v[r] * v[r];
                        uv += u[r] * v[r];
                    }
                    for r in 0..d_b {
                        let (mut gu, mut gv) = (S::ZERO, S::ZERO);
                        for c in 0..d_b {
                            let anti = g_b[r * d_b + c] - g_b[c * d_b + r];
                            gu += anti * v[c];
                            gv -= anti * u[c];
                        }
                        g_u_vecs[base + r] += gu + g_om * (vv * u[r] - uv * v[r]);
                        g_v_vecs[base + r] += gv + g_om * (uu * v[r] - uv * u[r]);
                    }
                } else {
                    // Exact Cayley matrix differential: dU = -M_+^{-1} dA M_+^{-1}
                    // Let H = M_+^{-T} g_U_mat M_+^{-T}; then g_A_skew = 0.5 * (H^T - H)
                    let m_inv = &self.cached_m_inv[slot..slot + sq];
                    let tmp = mat_t_mul_sq(m_inv, &g_u_mat, d_b); // M_+^{-T} * g_U
                    let h_mat = mat_mul_t_sq(&tmp, m_inv, d_b); // (M_+^{-T} * g_U) * M_+^{-T}

                    for r in 0..d_b {
                        for c in 0..d_b {
                            let ga_rc = S::HALF * (h_mat[c * d_b + r] - h_mat[r * d_b + c]);
                            // A_{rc} = ds * (u_r v_c - v_r u_c) => sum_{r,c} ga_{rc} ds (u_r v_c - v_r u_c)
                            // = 2 * ds * sum_{r,c} ga_{rc} u_r v_c
                            let two_ds_ga = S::TWO * ds * ga_rc;
                            g_u_vecs[base + r] += two_ds_ga * self.cached_v_vecs[base + c];
                            g_v_vecs[base + c] += two_ds_ga * self.cached_u_vecs[base + r];
                        }
                    }
                }

                // Propagate gf_acc <- U_t^T * gf_acc
                let u_mat = &self.cached_u_rot[slot..slot + sq];
                gf_acc = mat_t_mul_sq(u_mat, &gf_acc, d_b);
            }
        }

        // 4. Backward through conn_u, conn_v projections onto normalized psi_0
        let psi0_data = &self.cached_passes[0].psi_in;
        let psi0_ten = Tensor::new(psi0_data.clone(), Shape::from_slice(&[seq_len, self.d_model]));
        let gu_ten = Tensor::new(g_u_vecs, Shape::from_slice(&[seq_len, self.d_model]));
        let gv_ten = Tensor::new(g_v_vecs, Shape::from_slice(&[seq_len, self.d_model]));

        self.conn_u.accumulate_grad(&gu_ten.matmul_tn(&psi0_ten));
        self.conn_v.accumulate_grad(&gv_ten.matmul_tn(&psi0_ten));
        self.precession.accumulate_grad(&Tensor::new(
            g_precession,
            self.precession.data.shape().clone(),
        ));
        self.log_beta
            .accumulate_grad(&Tensor::new(g_log_beta, self.log_beta.data.shape().clone()));
        self.log_alpha.accumulate_grad(&Tensor::new(
            g_log_alpha,
            self.log_alpha.data.shape().clone(),
        ));
        self.anchor
            .accumulate_grad(&Tensor::new(g_anchor, self.anchor.data.shape().clone()));
        self.salience
            .accumulate_grad(&Tensor::new(g_salience, self.salience.data.shape().clone()));
        self.catalyst_gate.accumulate_grad(&Tensor::new(
            g_cat_gate,
            self.catalyst_gate.data.shape().clone(),
        ));

        let g_from_u = gu_ten.matmul(&self.conn_u.data);
        let g_from_v = gv_ten.matmul(&self.conn_v.data);
        for idx in 0..(seq_len * self.d_model) {
            g_psi[idx] += g_from_u.data()[idx] + g_from_v.data()[idx];
        }

        // 5. Backward through entry fiber sphere projection psi_0 = raw / ||raw||
        let norms = self.cached_unit_norms.as_ref().expect("cached norms");
        let mut g_raw = vec![S::ZERO; seq_len * self.d_model];
        for t in 0..seq_len {
            for b in 0..self.num_fibers {
                let base = t * self.d_model + b * d_b;
                let n = norms[t * self.num_fibers + b];
                let mut dot = S::ZERO;
                for i in 0..d_b {
                    dot += psi0_data[base + i] * g_psi[base + i];
                }
                for i in 0..d_b {
                    g_raw[base + i] = (g_psi[base + i] - psi0_data[base + i] * dot) / n;
                }
            }
        }

        Tensor::new(g_raw, Shape::from_slice(&[seq_len, self.d_model]))
    }

    fn parameters(&self) -> Vec<&Parameter<S>> {
        let mut p = vec![
            &self.conn_u,
            &self.conn_v,
            &self.precession,
            &self.log_beta,
            &self.log_alpha,
            &self.catalyst_gate,
            &self.salience,
            &self.anchor,
        ];
        p.extend(self.mixer.parameters());
        p
    }

    fn parameters_mut(&mut self) -> Vec<&mut Parameter<S>> {
        let mut p = vec![
            &mut self.conn_u,
            &mut self.conn_v,
            &mut self.precession,
            &mut self.log_beta,
            &mut self.log_alpha,
            &mut self.catalyst_gate,
            &mut self.salience,
            &mut self.anchor,
        ];
        p.extend(self.mixer.parameters_mut());
        p
    }

    fn named_parameters(&self) -> Vec<(String, &Parameter<S>)> {
        let mut p = vec![
            (String::from("conn_u"), &self.conn_u),
            (String::from("conn_v"), &self.conn_v),
            (String::from("precession"), &self.precession),
            (String::from("log_beta"), &self.log_beta),
            (String::from("log_alpha"), &self.log_alpha),
            (String::from("catalyst_gate"), &self.catalyst_gate),
            (String::from("salience"), &self.salience),
            (String::from("anchor"), &self.anchor),
        ];
        for (k, param) in self.mixer.named_parameters() {
            p.push((format!("mixer.{k}"), param));
        }
        p
    }

    fn named_parameters_mut(&mut self) -> Vec<(String, &mut Parameter<S>)> {
        let mut p = vec![
            (String::from("conn_u"), &mut self.conn_u),
            (String::from("conn_v"), &mut self.conn_v),
            (String::from("precession"), &mut self.precession),
            (String::from("log_beta"), &mut self.log_beta),
            (String::from("log_alpha"), &mut self.log_alpha),
            (String::from("catalyst_gate"), &mut self.catalyst_gate),
            (String::from("salience"), &mut self.salience),
            (String::from("anchor"), &mut self.anchor),
        ];
        for (k, param) in self.mixer.named_parameters_mut() {
            p.push((format!("mixer.{k}"), param));
        }
        p
    }
}

#[cfg(test)]
mod tests {
    extern crate std;
    use super::*;

    // ─── Invariance tests on random, untrained weights ─────────────────────
    //
    // These assert what the block's construction guarantees, with no training involved:
    // - a token with path increment `ds = 0` is exactly neutral (frame and attention);
    // - splitting a token into copies whose `ds` sum to 1 is NOT an exact invariance of
    //   the discrete block. It holds only in the limit of fine splitting, and the tests
    //   pin down by how much it fails and that the limit exists.

    const D: usize = 16;

    /// A block with connection weights scaled up so rotation angles are not tiny, and a
    /// deterministic input of `n` rows.
    fn block_and_input(n: usize, conn_gain: f64, seed: u64) -> (SpinBlock<f64>, Vec<Vec<f64>>) {
        let mut blk = SpinBlock::<f64>::new(D, 1, 4, 4, false, seed);
        blk.conn_u.data = blk.conn_u.data.scale(conn_gain);
        blk.conn_v.data = blk.conn_v.data.scale(conn_gain);
        blk.salience.data = Parameter::<f64>::randn(Shape::from_slice(&[1, D]), seed + 7).data;
        blk.anchor.data = Parameter::<f64>::randn(Shape::from_slice(&[1, D]), seed + 8).data;
        let x = Parameter::<f64>::randn(Shape::from_slice(&[n, D]), seed + 99).data;
        let rows = (0..n).map(|t| (0..D).map(|d| x.get(&[t, d])).collect()).collect();
        (blk, rows)
    }

    fn run(blk: &mut SpinBlock<f64>, rows: &[Vec<f64>], scales: &[f64]) -> Vec<Vec<f64>> {
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        let out = blk.forward_with_steps(&Tensor::new(flat, Shape::from_slice(&[rows.len(), D])), scales);
        (0..rows.len()).map(|t| (0..D).map(|d| out.get(&[t, d])).collect()).collect()
    }

    fn max_diff(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max)
    }

    #[test]
    fn unit_steps_match_the_plain_forward() {
        let (mut blk, rows) = block_and_input(7, 8.0, 11);
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        let plain = blk.forward(&Tensor::new(flat, Shape::from_slice(&[7, D])));
        let stepped = run(&mut blk, &rows, &[1.0; 7]);
        for t in 0..7 {
            let p: Vec<f64> = (0..D).map(|d| plain.get(&[t, d])).collect();
            assert_eq!(max_diff(&p, &stepped[t]), 0.0);
        }
    }

    #[test]
    fn zero_step_tokens_are_exactly_neutral() {
        // 6 real tokens; then the same 6 with zero-step filler tokens inserted at the
        // start, between every pair, and in a long run before the last token.
        let (mut blk, rows) = block_and_input(6, 8.0, 21);
        let base = run(&mut blk, &rows, &[1.0; 6]);

        let filler = Parameter::<f64>::randn(Shape::from_slice(&[40, D]), 5).data;
        let filler_row = |k: usize| -> Vec<f64> { (0..D).map(|d| filler.get(&[k % 40, d])).collect() };
        for run_len in [1usize, 3, 90] {
            let (mut seq, mut scales, mut where_real) = (Vec::new(), Vec::new(), Vec::new());
            let mut k = 0;
            for (t, row) in rows.iter().enumerate() {
                let n_fill = if t == 5 { run_len } else { 1 };
                for _ in 0..n_fill {
                    seq.push(filler_row(k));
                    scales.push(0.0);
                    k += 1;
                }
                where_real.push(seq.len());
                seq.push(row.clone());
                scales.push(1.0);
            }
            let out = run(&mut blk, &seq, &scales);
            for (t, &pos) in where_real.iter().enumerate() {
                let diff = max_diff(&base[t], &out[pos]);
                assert!(diff < 1e-12, "run_len={run_len} token {t}: differs by {diff:e}");
            }
        }
    }

    /// Output at the last token when every earlier token is split into `m` copies with
    /// `ds = 1/m` each (the last token stays whole).
    fn split_output(blk: &mut SpinBlock<f64>, rows: &[Vec<f64>], m: usize) -> Vec<f64> {
        let (mut seq, mut scales) = (Vec::new(), Vec::new());
        for row in &rows[..rows.len() - 1] {
            for _ in 0..m {
                seq.push(row.clone());
                scales.push(1.0 / m as f64);
            }
        }
        seq.push(rows[rows.len() - 1].clone());
        scales.push(1.0);
        run(blk, &seq, &scales).pop().unwrap()
    }

    #[test]
    fn splitting_tokens_converges_but_is_not_exact() {
        let (mut blk, rows) = block_and_input(6, 8.0, 31);
        let outs: Vec<Vec<f64>> = [1usize, 2, 4, 8, 16, 32, 64]
            .iter()
            .map(|&m| split_output(&mut blk, &rows, m))
            .collect();
        let gaps: Vec<f64> = outs.windows(2).map(|w| max_diff(&w[0], &w[1])).collect();
        std::eprintln!("split gaps m=1|2, 2|4, ... 32|64: {:?}", gaps.iter().map(|g| std::format!("{g:.2e}")).collect::<Vec<_>>());

        // The limit of fine splitting exists: successive gaps shrink, about halving.
        for w in gaps[1..].windows(2) {
            assert!(w[1] < 0.7 * w[0], "gaps do not shrink: {gaps:?}");
        }
        assert!(gaps[5] < 0.1 * gaps[1], "no convergence: {gaps:?}");

        // But the unsplit sequence is not on that limit: one token per symbol differs
        // from the finely split sequence by far more than rounding.
        let unsplit_vs_fine = max_diff(&outs[0], &outs[6]);
        std::eprintln!("unsplit vs 64-way split: {unsplit_vs_fine:.2e}");
        assert!(unsplit_vs_fine > 1e-3, "splitting looks exact: {unsplit_vs_fine:e}");
    }

    fn split_error(gain: f64, passes: usize) -> f64 {
        let (mut blk, rows) = block_and_input(6, gain, 31);
        blk.num_passes = passes;
        let a = split_output(&mut blk, &rows, 1);
        let b = split_output(&mut blk, &rows, 64);
        max_diff(&a, &b)
    }

    #[test]
    fn single_pass_split_error_comes_from_the_rotation_angle() {
        // With one pass, the only difference between a whole token and its copies is
        // that each copy sits at a different point of the token's own rotation. So the
        // error falls with the connection strength and is zero without a connection.
        let errs: Vec<f64> = [8.0, 4.0, 2.0, 1.0].iter().map(|&g| split_error(g, 1)).collect();
        std::eprintln!("1 pass, unsplit vs 64-way split at gain 8, 4, 2, 1: {:?}", errs.iter().map(|g| std::format!("{g:.2e}")).collect::<Vec<_>>());
        for w in errs.windows(2) {
            assert!(w[1] < 0.6 * w[0], "error does not fall with the angle: {errs:?}");
        }
        let flat = split_error(0.0, 1);
        assert!(flat < 1e-12, "one pass, no connection: splitting must be exact, got {flat:e}");
    }

    #[test]
    fn second_pass_split_error_does_not_vanish_with_the_connection() {
        // From the second pass on there is another source that no connection removes:
        // under causal attention an early copy sees only part of its own token, so the
        // copies leave pass one in different states.
        let errs: Vec<f64> = [8.0, 1.0, 0.0].iter().map(|&g| split_error(g, 2)).collect();
        std::eprintln!("2 passes, unsplit vs 64-way split at gain 8, 1, 0: {:?}", errs.iter().map(|g| std::format!("{g:.2e}")).collect::<Vec<_>>());
        assert!(errs[2] > 1e-4, "expected a floor without connection, got {:e}", errs[2]);
    }

    #[test]
    fn cayley_rotor_saturates_so_split_steps_do_not_add_up() {
        // The connection rotor is the Cayley map, which turns by 2*atan(theta/2) for a
        // bivector of size theta, not by theta. Small angles add up almost exactly when
        // a step is split; large ones do not, so `ds` is not a faithful path length once
        // a trained connection is strong.
        let d = 4usize;
        let mut worst_small = 0.0f64;
        for (theta, m) in [(0.1f64, 4usize), (1.0, 4), (3.0, 4)] {
            // A = theta * (e0 ^ e1)
            let mut a = vec![0.0f64; d * d];
            a[1] = theta;
            a[d] = -theta;
            let whole = cayley_rotor_with_inv(&a, d).0;
            let part_a: Vec<f64> = a.iter().map(|v| v / m as f64).collect();
            let part = cayley_rotor_with_inv(&part_a, d).0;
            let mut split = part.clone();
            for _ in 1..m {
                split = mat_mul_sq(&part, &split, d);
            }
            let angle = |r: &[f64]| r[d].atan2(r[0]).abs();
            let (whole_angle, split_angle) = (angle(&whole), angle(&split));
            let expect_whole = 2.0 * (theta / 2.0).atan();
            let expect_split = 2.0 * m as f64 * (theta / (2.0 * m as f64)).atan();
            assert!((whole_angle - expect_whole).abs() < 1e-12);
            assert!((split_angle - expect_split).abs() < 1e-12);
            std::eprintln!("theta={theta}: whole step turns {whole_angle:.4} rad, {m} quarter steps turn {split_angle:.4} rad");
            if theta <= 0.1 {
                worst_small = worst_small.max((whole_angle - split_angle).abs());
            } else if theta >= 3.0 {
                assert!((whole_angle - split_angle).abs() > 0.5, "expected a large mismatch at theta=3");
            }
        }
        assert!(worst_small < 1e-4);
    }

    #[test]
    fn exact_rotor_split_steps_add_up() {
        let u: Vec<f64> = (0..6).map(|i| (i as f64 * 0.7).sin() * 1.3).collect();
        let v: Vec<f64> = (0..6).map(|i| (i as f64 * 1.1).cos() * 1.7).collect();
        for cap in [f64::INFINITY, 2.0, 4.0] {
            let whole = plane_rotor(&u, &v, 1.0, 6, cap);
            let part = plane_rotor(&u, &v, 0.25, 6, cap);
            let mut split = part.clone();
            for _ in 1..4 {
                split = mat_mul_sq(&part, &split, 6);
            }
            assert!(max_diff(&whole, &split) < 1e-12, "cap {cap}: split differs by {:e}", max_diff(&whole, &split));
            // It is a rotation, and a zero step is the identity.
            let wtw = mat_t_mul_sq(&whole, &whole, 6);
            let zero = plane_rotor(&u, &v, 0.0, 6, cap);
            for r in 0..6 {
                for c in 0..6 {
                    let eye = if r == c { 1.0 } else { 0.0 };
                    assert!((wtw[r * 6 + c] - eye).abs() < 1e-12);
                    assert_eq!(zero[r * 6 + c], eye);
                }
            }
        }
    }

    #[test]
    fn capped_rotor_at_cap_two_is_the_cayley_map_on_unit_steps() {
        let (mut blk, rows) = block_and_input(6, 20.0, 51);
        blk.transport_cap = 2.0;
        let capped = run(&mut blk, &rows, &[1.0; 6]);
        blk.exact_transport = false;
        let cayley = run(&mut blk, &rows, &[1.0; 6]);
        for t in 0..6 {
            assert!(max_diff(&capped[t], &cayley[t]) < 1e-12, "token {t}: {:e}", max_diff(&capped[t], &cayley[t]));
        }
    }

    #[test]
    fn backward_matches_finite_differences_with_length_aware_sharpness() {
        let (mut blk, rows) = block_and_input(5, 8.0, 41);
        blk.sharpen_ref = 2.0;
        assert!(blk.sharpen_factors(&[1.0; 5]).iter().any(|&k| k > 1.5));
        check_input_gradient(&mut blk, &rows, [1.0, 1.0, 0.5, 1.0, 1.0]);
    }

    #[test]
    fn backward_matches_finite_differences_with_cayley_transport() {
        let (mut blk, rows) = block_and_input(5, 8.0, 41);
        blk.exact_transport = false;
        check_input_gradient(&mut blk, &rows, [0.0, 1.0, 0.25, 0.0, 1.0]);
    }

    #[test]
    fn backward_matches_finite_differences_with_uneven_steps() {
        for (gain, cap) in [(8.0, f64::INFINITY), (30.0, f64::INFINITY), (1e-3, f64::INFINITY), (30.0, 2.0), (8.0, 4.0), (1e-3, 4.0)] {
            let (mut blk, rows) = block_and_input(5, gain, 41);
            blk.transport_cap = cap;
            check_input_gradient(&mut blk, &rows, [0.0, 1.0, 0.25, 0.0, 1.0]);
        }
    }

    fn check_input_gradient(blk: &mut SpinBlock<f64>, rows: &[Vec<f64>], scales: [f64; 5]) {
        let flat: Vec<f64> = rows.iter().flatten().copied().collect();
        let probe = Parameter::<f64>::randn(Shape::from_slice(&[5, D]), 77).data;
        let loss = |blk: &mut SpinBlock<f64>, x: &[f64]| -> f64 {
            let out = blk.forward_with_steps(&Tensor::new(x.to_vec(), Shape::from_slice(&[5, D])), &scales);
            out.data().iter().zip(probe.data()).map(|(a, b)| a * b).sum()
        };
        loss(blk, &flat);
        let grad = blk.backward(&probe);
        let h = 1e-6;
        for i in (0..flat.len()).step_by(7) {
            let (mut xp, mut xm) = (flat.clone(), flat.clone());
            xp[i] += h;
            xm[i] -= h;
            let fd = (loss(blk, &xp) - loss(blk, &xm)) / (2.0 * h);
            let an = grad.data()[i];
            assert!((fd - an).abs() < 1e-6 * (1.0 + fd.abs()), "input {i}: backprop {an:e} vs {fd:e}");
        }
    }

    #[test]
    fn ternary_pin_chain_48_pass_isometry_and_o1_inverse() {
        let mut chain = TernaryPinChain::<f32>::new(64, 8, 5, true, 42);
        let x0 = Parameter::<f32>::randn(Shape::from_slice(&[4, 64]), 7).data;

        // Normalize rows to unit norm
        let mut x = x0.clone();
        let mut init_data = vec![0.0f32; 4 * 64];
        for r in 0..4 {
            let mut sq = 0.0f32;
            for c in 0..64 {
                let v = x.get(&[r, c]);
                sq += v * v;
            }
            let n = sq.sqrt();
            for c in 0..64 {
                init_data[r * 64 + c] = x.get(&[r, c]) / n;
            }
        }
        x = Tensor::new(init_data.clone(), Shape::from_slice(&[4, 64]));

        // 48 looped passes forward (384 multiplication-free ternary reflections)
        let mut cur = x.clone();
        for _ in 0..48 {
            cur = chain.forward(&cur);
        }

        for r in 0..4 {
            let mut sq = 0.0f32;
            for c in 0..64 {
                let v = cur.get(&[r, c]);
                sq += v * v;
            }
            assert!((sq.sqrt() - 1.0).abs() < 1e-5, "norm drifted: {}", sq.sqrt());
        }

        // Reconstruct original input across all 48 passes using O(1) analytic inverse
        let mut rec = cur;
        for _ in 0..48 {
            rec = chain.inverse(&rec);
        }
        for i in 0..init_data.len() {
            let err = (rec.data()[i] - init_data[i]).abs();
            assert!(err < 1e-5, "48-pass inverse mismatch at {i}: {err}");
        }
    }

    #[test]
    fn spin_block_exact_analytic_gradients_match_finite_diff() {
        // Smooth mode (ternary_ste = false) has C^infinity differentiable manifold flow;
        // verify EVERY parameter tensor and input gradient against central finite differences!
        let d_model = 8;
        let num_fibers = 2; // 2 fibers of Spin(4)
        let seq_len = 4;
        let mut block = SpinBlock::<f64>::new(d_model, num_fibers, 4, 2, false, 123);
        block.num_passes = 2;

        let x = Parameter::<f64>::randn(Shape::from_slice(&[seq_len, d_model]), 999).data;
        let target = Parameter::<f64>::randn(Shape::from_slice(&[seq_len, d_model]), 555).data;

        let loss_fn = |out: &Tensor<f64>| -> f64 {
            let mut s = 0.0;
            for i in 0..out.numel() {
                let d = out.data()[i] - target.data()[i];
                s += 0.5 * d * d;
            }
            s
        };

        block.zero_grad();
        let out = block.forward(&x);
        let grad_out = out.sub(&target);
        let grad_x = block.backward(&grad_out);

        let eps = 1e-6;
        // 1. Check input gradient
        for i in 0..x.numel() {
            let mut xp = x.data().to_vec();
            let mut xm = x.data().to_vec();
            xp[i] += eps;
            xm[i] -= eps;
            let lp = loss_fn(&block.forward(&Tensor::new(xp, x.shape().clone())));
            let lm = loss_fn(&block.forward(&Tensor::new(xm, x.shape().clone())));
            let num = (lp - lm) / (2.0 * eps);
            let ana = grad_x.data()[i];
            assert!(
                (ana - num).abs() < 1e-5,
                "input grad mismatch at {i}: analytic={ana}, numeric={num}"
            );
        }

        // 2. Check EVERY named parameter tensor gradient!
        let analytic_grads: Vec<(String, Vec<f64>)> = block
            .named_parameters()
            .into_iter()
            .map(|(name, p)| (name, p.grad.as_ref().expect("grad").data().to_vec()))
            .collect();

        for (p_idx, (name, ana_vec)) in analytic_grads.iter().enumerate() {
            let numel = ana_vec.len();
            for elem in 0..numel {
                let orig = {
                    let params = block.parameters_mut();
                    params[p_idx].data.data()[elem]
                };
                {
                    let mut params = block.parameters_mut();
                    let shape = params[p_idx].data.shape().clone();
                    let mut d = params[p_idx].data.data().to_vec();
                    d[elem] = orig + eps;
                    params[p_idx].data = Tensor::new(d, shape);
                }
                let lp = loss_fn(&block.forward(&x));
                {
                    let mut params = block.parameters_mut();
                    let shape = params[p_idx].data.shape().clone();
                    let mut d = params[p_idx].data.data().to_vec();
                    d[elem] = orig - eps;
                    params[p_idx].data = Tensor::new(d, shape);
                }
                let lm = loss_fn(&block.forward(&x));
                {
                    let mut params = block.parameters_mut();
                    let shape = params[p_idx].data.shape().clone();
                    let mut d = params[p_idx].data.data().to_vec();
                    d[elem] = orig;
                    params[p_idx].data = Tensor::new(d, shape);
                }
                let num = (lp - lm) / (2.0 * eps);
                let ana = ana_vec[elem];
                assert!(
                    (ana - num).abs() < 1e-5,
                    "param `{name}`[{elem}] grad mismatch: analytic={ana}, numeric={num}"
                );
            }
        }
    }

    #[test]
    fn spin_block_norm_preservation_and_adaptive_torque_halting() {
        // Single Spin(16) fiber so cross-reflection + planar Givens rotors preserve ||psi_t||_2 == 1
        let mut block = SpinBlock::<f64>::new(16, 1, 4, 4, true, 77);
        let x = Parameter::<f64>::randn(Shape::from_slice(&[8, 16]), 314).data;
        let (out, passes, _torque) = block.forward_adaptive(&x, None, 64, 1e-6);
        assert!(passes >= 1 && passes <= 64);
        for t in 0..8 {
            let mut sq = 0.0;
            for c in 0..16 {
                let v = out.get(&[t, c]);
                sq += v * v;
            }
            assert!(
                (sq.sqrt() - 1.0).abs() < 1e-12,
                "unit spinor norm violated at token {t}: {}",
                sq.sqrt()
            );
        }
    }
}
