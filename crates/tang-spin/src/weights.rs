//! A checkpoint's weights, and the constants a step program takes in place
//! of recomputing them every token.
use crate::config::SpinConfig;
use crate::graph::DT;

/// The weights of a spin model in checkpoint order ([`SpinConfig::shapes`]),
/// with each block's derived constants.
pub struct SpinWeights {
    /// One tensor per weight, row-major.
    pub tensors: Vec<Vec<f32>>,
    /// Per block `N⁻¹ [f, n, n]`, `β [f]`, `c [f]` and the mixer `[d, d]`.
    pub(crate) derived: Vec<Vec<f32>>,
}

impl SpinWeights {
    /// The checkpoint file at `path`: the tensors as little-endian f32, one
    /// after the other. Its length must be that of `cfg`.
    pub fn load(path: &str, cfg: &SpinConfig) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path}: {e}"))?;
        if bytes.len() != 4 * cfg.params() {
            return Err(format!(
                "{path}: {} bytes, this configuration has {} weights ({} bytes)",
                bytes.len(),
                cfg.params(),
                4 * cfg.params()
            ));
        }
        let mut vals = bytes.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap()));
        let tensors = cfg.shapes().iter().map(|s| vals.by_ref().take(s.iter().product()).collect()).collect();
        Self::from_f32(cfg, tensors)
    }

    /// From tensors in checkpoint order.
    pub fn from_f32(cfg: &SpinConfig, tensors: Vec<Vec<f32>>) -> Result<Self, String> {
        let wide: Vec<Vec<f64>> = tensors.iter().map(|t| t.iter().map(|&v| v as f64).collect()).collect();
        let derived = derive(cfg, &wide)?;
        Ok(Self { tensors, derived })
    }

    /// From double-precision tensors in checkpoint order: the constants are
    /// derived from them as given, the tensors rounded.
    pub fn from_f64(cfg: &SpinConfig, tensors: &[Vec<f64>]) -> Result<Self, String> {
        let derived = derive(cfg, tensors)?;
        let tensors = tensors.iter().map(|t| t.iter().map(|&v| v as f32).collect()).collect();
        Ok(Self { tensors, derived })
    }
}

/// Every block's derived constants, after checking the tensors against
/// `cfg`'s shapes.
fn derive(cfg: &SpinConfig, tensors: &[Vec<f64>]) -> Result<Vec<Vec<f32>>, String> {
    cfg.check()?;
    let shapes = cfg.shapes();
    if tensors.len() != shapes.len() {
        return Err(format!("{} tensors, this configuration has {}", tensors.len(), shapes.len()));
    }
    for (i, (t, s)) in tensors.iter().zip(&shapes).enumerate() {
        if t.len() != s.iter().product::<usize>() {
            return Err(format!("tensor {i}: {} values, shape {s:?}", t.len()));
        }
    }
    let per_block = cfg.block_shapes().len();
    let n = cfg.dim / cfg.fibers;
    let narrow = |v: Vec<f64>| -> Vec<f32> { v.into_iter().map(|x| x as f32).collect() };
    let mut derived = Vec::new();
    for l in 0..cfg.layers {
        let w = &tensors[1 + l * per_block..1 + (l + 1) * per_block];
        let (ninv, beta, cfac, mix) = derive_host(&w[2], &w[3], &w[4], &w[8], n, cfg.dim, cfg.ns_steps);
        derived.extend([narrow(ninv), narrow(beta), narrow(cfac), narrow(mix)]);
    }
    Ok(derived)
}

/// `(N⁻¹ [f, n, n], β [f], c [f], mixer [d, d])` of one block, as the
/// training graph's block computes them (same Newton–Schulz iteration and
/// step count), in f64 on the host: they depend on the weights only.
fn derive_host(
    precession: &[f64],
    log_beta: &[f64],
    log_alpha: &[f64],
    normals: &[f64],
    n: usize,
    d: usize,
    ns_steps: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
    let mul = |a: &[f64], b: &[f64]| -> Vec<f64> {
        let mut c = vec![0.0; n * n];
        for i in 0..n {
            for k in 0..n {
                for j in 0..n {
                    c[i * n + j] += a[i * n + k] * b[k * n + j];
                }
            }
        }
        c
    };
    let mut ninv = Vec::with_capacity(precession.len());
    for p in precession.chunks(n * n) {
        let mut nm = vec![0.0; n * n];
        let mut fro = 0.0;
        for r in 0..n {
            for c in 0..n {
                let s = DT / 4.0 * (p[r * n + c] - p[c * n + r]);
                fro += s * s;
                nm[r * n + c] = if r == c { 1.0 } else { 0.0 } - s;
            }
        }
        let mut x: Vec<f64> = (0..n * n).map(|i| nm[(i % n) * n + i / n] / (1.0 + fro)).collect();
        for _ in 0..=ns_steps {
            let xnx = mul(&x, &mul(&nm, &x));
            x = x.iter().zip(&xnx).map(|(a, b)| 2.0 * a - b).collect();
        }
        ninv.extend(x);
    }
    let beta = log_beta.iter().map(|v| v.exp()).collect();
    let cfac = log_alpha.iter().map(|v| DT / 2.0 * v.exp()).collect();
    let mut mix: Vec<f64> = (0..d * d).map(|i| if i / d == i % d { 1.0 } else { 0.0 }).collect();
    for row in normals.chunks(d) {
        let norm = (row.iter().map(|v| v * v).sum::<f64>() + 1e-12).sqrt();
        let vhat: Vec<f64> = row.iter().map(|v| v / norm).collect();
        let mut vm = vec![0.0; d];
        for (k, vk) in vhat.iter().enumerate() {
            for j in 0..d {
                vm[j] += vk * mix[k * d + j];
            }
        }
        for i in 0..d {
            for j in 0..d {
                mix[i * d + j] -= 2.0 * vhat[i] * vm[j];
            }
        }
    }
    (ninv, beta, cfac, mix)
}
