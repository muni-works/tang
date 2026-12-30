//! Pose regression on the fly: serial-chain forward kinematics (`fk`) and
//! dead reckoning (`dr`). Each token carries a body-frame increment
//! (rotation vector φ, translation l); the target after token t is the
//! pose `T_t = T_{t−1}·Rot(φ_t)·Trans(l_t)`: position (3) and rotation
//! matrix (9). Features (10): φ, l, axis·sin θ, cos θ.
//!
//! `spin_se3 pose` trains (`POSE_TASK POSE_MODEL=spin|rope|se3|gru POSE_DIM
//! POSE_LAYERS POSE_FIBERS POSE_HEADS POSE_PASSES POSE_GROUPS POSE_LR
//! POSE_STEPS POSE_BATCH POSE_SEED POSE_TAG POSE_TRAIN_T POSE_EVAL_T`),
//! `spin_se3 posecheck` verifies graphs against native f64 code and
//! finite differences.
use std::time::Instant;

use super::ir::{input_index, pose_forward, pose_train, PoseArch, PoseDims, PoseGraph, POSE_OUT};
use super::{compile, cuda, env_or, inputs_of, to_f64};
use tang_compile::tensor::TensorId;
use tang_gpu::program::Program;
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

pub const FEAT: usize = 10;
type M3 = [[f64; 3]; 3];

fn matmul(a: &M3, b: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            for k in 0..3 {
                c[i][j] += a[i][k] * b[k][j];
            }
        }
    }
    c
}

fn transpose(a: &M3) -> M3 {
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            c[i][j] = a[j][i];
        }
    }
    c
}

fn matvec(a: &M3, v: &[f64; 3]) -> [f64; 3] {
    let mut c = [0.0; 3];
    for i in 0..3 {
        for k in 0..3 {
            c[i] += a[i][k] * v[k];
        }
    }
    c
}

const EYE: M3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// `exp([w]×)`.
fn rot_exp(w: &[f64; 3]) -> M3 {
    let th2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    let th = th2.sqrt();
    let (s1, s2) = if th2 > 1e-8 {
        (th.sin() / th, (1.0 - th.cos()) / th2)
    } else {
        (1.0 - th2 / 6.0, 0.5 - th2 / 24.0)
    };
    let k = [[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]];
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = if i == j { 1.0 - s2 * th2 } else { 0.0 } + s2 * w[i] * w[j] + s1 * k[i][j];
        }
    }
    r
}

fn det(a: &M3) -> f64 {
    a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1])
        - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0])
        + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0])
}

fn inv_t(a: &M3) -> Option<M3> {
    let d = det(a);
    if d.abs() < 1e-12 {
        return None;
    }
    let mut c = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
            c[i][j] = (a[i1][j1] * a[i2][j2] - a[i1][j2] * a[i2][j1]) / d;
        }
    }
    Some(c)
}

/// Orthogonal polar factor (Newton iteration).
fn polar(a: &M3) -> Option<M3> {
    let mut x = *a;
    for _ in 0..40 {
        let it = inv_t(&x)?;
        for i in 0..3 {
            for j in 0..3 {
                x[i][j] = 0.5 * (x[i][j] + it[i][j]);
            }
        }
    }
    Some(x)
}

/// Angle (degrees) between the rotation nearest `pred` and `truth`.
fn rot_err_deg(pred: &M3, truth: &M3) -> f64 {
    let Some(q) = polar(pred) else { return 180.0 };
    if det(&q) < 0.0 {
        return 180.0;
    }
    let m = matmul(&transpose(&q), truth);
    let c = ((m[0][0] + m[1][1] + m[2][2] - 1.0) / 2.0).clamp(-1.0, 1.0);
    c.acos().to_degrees()
}

#[derive(Clone, Copy, Debug)]
pub enum Dt {
    Fixed(f64),
    /// uniform in [0.03, 0.2] per step
    Irregular,
}

/// One sequence: features `[t, FEAT]`, targets `[t, 12]` (position, rotation row-major).
fn gen(rng: &mut Rng, t: usize, dr: bool, dt: Dt, theta: f64, x: &mut [f32], y: &mut [f32]) {
    let mut r = EYE;
    let mut p = [0.0f64; 3];
    let mut om = [rng.normal(), rng.normal(), rng.normal()];
    let mut vel = [
        1.0 + 0.3 * rng.normal(),
        0.3 * rng.normal(),
        0.3 * rng.normal(),
    ];
    for s in 0..t {
        let (phi, l) = if dr {
            let h = match dt {
                Dt::Fixed(h) => h,
                Dt::Irregular => 0.03 + 0.17 * rng.next_f64(),
            };
            let k = (1.0f64 - 0.81).sqrt();
            for i in 0..3 {
                om[i] = 0.9 * om[i] + k * rng.normal();
                let mean = if i == 0 { 1.0 } else { 0.0 };
                vel[i] = mean + 0.9 * (vel[i] - mean) + k * 0.3 * rng.normal();
            }
            (
                [om[0] * h, om[1] * h, om[2] * h],
                [vel[0] * h, vel[1] * h, vel[2] * h],
            )
        } else {
            let a = [rng.normal(), rng.normal(), rng.normal()];
            let n = (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt().max(1e-9);
            let th = theta * (2.0 * rng.next_f64() - 1.0);
            (
                [a[0] / n * th, a[1] / n * th, a[2] / n * th],
                [
                    rng.next_f64() - 0.5,
                    rng.next_f64() - 0.5,
                    rng.next_f64() - 0.5,
                ],
            )
        };
        r = matmul(&r, &rot_exp(&phi));
        let step = matvec(&r, &l);
        for i in 0..3 {
            p[i] += step[i];
        }
        let th = (phi[0] * phi[0] + phi[1] * phi[1] + phi[2] * phi[2]).sqrt();
        let sinc = if th > 1e-6 { th.sin() / th } else { 1.0 };
        let f = &mut x[s * FEAT..(s + 1) * FEAT];
        for i in 0..3 {
            f[i] = phi[i] as f32;
            f[3 + i] = l[i] as f32;
            f[6 + i] = (phi[i] * sinc) as f32;
        }
        f[9] = th.cos() as f32;
        // POSE_PLAIN=1: only φ and l (the sin/cos features zeroed)
        if std::env::var("POSE_PLAIN").is_ok_and(|v| v == "1") {
            for i in 6..10 {
                f[i] = 0.0;
            }
        }
        let o = &mut y[s * POSE_OUT..(s + 1) * POSE_OUT];
        for i in 0..3 {
            o[i] = p[i] as f32;
            for j in 0..3 {
                o[3 + 3 * i + j] = r[i][j] as f32;
            }
        }
    }
}

struct Cfg {
    model: String,
    dr: bool,
    dim: usize,
    layers: usize,
    fibers: usize,
    heads: usize,
    passes: usize,
    groups: usize,
    seed: u64,
    theta: f64,
}

impl Cfg {
    fn from_env() -> Self {
        let model = std::env::var("POSE_MODEL").unwrap_or_else(|_| "se3".into());
        let default_layers = if model == "se3" { 0 } else { 2 };
        Self {
            dr: std::env::var("POSE_TASK").is_ok_and(|v| v == "dr"),
            dim: env_or("POSE_DIM", 48),
            layers: env_or("POSE_LAYERS", default_layers),
            fibers: env_or("POSE_FIBERS", 4),
            heads: env_or("POSE_HEADS", 4),
            passes: env_or("POSE_PASSES", 2),
            groups: env_or("POSE_GROUPS", 1),
            seed: env_or("POSE_SEED", 1),
            theta: env_or("POSE_THETA", 1.5),
            model,
        }
    }

    fn arch(&self) -> PoseArch {
        match self.model.as_str() {
            "spin" => PoseArch::Spin {
                fibers: self.fibers,
                passes: self.passes,
                ns_steps: 6,
            },
            "rope" => PoseArch::Rope,
            "gru" => PoseArch::Gru,
            "se3" => PoseArch::Se3 {
                groups: self.groups,
                fibers: self.fibers,
                passes: self.passes,
                ns_steps: 6,
            },
            m => panic!("POSE_MODEL {m}"),
        }
    }

    fn dims(&self, batch: usize, seq: usize) -> PoseDims {
        PoseDims {
            arch: self.arch(),
            feat: FEAT,
            d_model: self.dim,
            layers: self.layers,
            batch,
            seq,
            heads: self.heads,
        }
    }

    fn init(&self) -> Vec<Vec<f64>> {
        let d = self.dim;
        let o = POSE_OUT;
        let randn = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
            let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
            p.data.data().iter().map(|v| v * scale).collect()
        };
        let sd = self.seed;
        let mut out = Vec::new();
        if self.model == "gru" {
            for k in 0..3u64 {
                out.push(randn(&[d, FEAT], 500 + sd + 10 * k, 1.0));
                out.push(randn(&[d, d], 501 + sd + 10 * k, 1.0));
                out.push(vec![0.0; d]);
            }
            out.push(randn(&[o, d], 300 + sd, 1.0));
            out.push(vec![0.0; o]);
            return out;
        }
        let se3 = self.model == "se3";
        if se3 {
            let g = self.groups;
            out.push(randn(&[g, 3, FEAT], 600 + sd, 0.5));
            out.push(randn(&[g, 3, FEAT], 601 + sd, 0.5));
            out.push(randn(&[o, g, 3, 3], 602 + sd, 0.3));
            out.push(randn(&[o, g, 3], 603 + sd, 0.3));
            out.push(vec![0.0; o]);
            if self.layers == 0 {
                return out;
            }
        }
        out.push(randn(&[d, FEAT], 200 + sd, 1.0));
        out.push(vec![0.0; d]);
        for l in 0..self.layers {
            let seed = 100 + sd + 50 * l as u64;
            if self.model == "rope" {
                out.push(vec![1.0; d]);
                for k in 0..4 {
                    out.push(randn(&[d, d], seed + k, 1.0));
                }
                out.push(vec![1.0; d]);
                out.push(randn(&[2 * d, d], seed + 10, 1.0));
                out.push(vec![0.0; 2 * d]);
                out.push(randn(&[2 * d, d], seed + 11, 1.0));
                out.push(vec![0.0; 2 * d]);
                out.push(randn(&[d, 2 * d], seed + 12, 1.0));
                out.push(vec![0.0; d]);
            } else {
                let block = SpinBlock::<f64>::new(d, self.fibers, 4, 4, false, seed);
                out.extend(block.parameters().iter().map(|p| p.data.data().to_vec()));
            }
        }
        out.push(randn(&[o, d], 300 + sd, 1.0));
        if !se3 {
            out.push(vec![0.0; o]);
        }
        out
    }
}

/// Native f64 forward of the pure SE(3) model (layers = 0): predictions
/// `[t, 12]` and the frames of each group (`R'_t`, `p'_t`).
fn se3_native(
    params: &[Vec<f64>],
    groups: usize,
    x: &[f32],
    t: usize,
) -> (Vec<f64>, Vec<Vec<(M3, [f64; 3])>>) {
    let (w_om, w_v, w_r, w_p, bh) = (&params[0], &params[1], &params[2], &params[3], &params[4]);
    let o = POSE_OUT;
    let mut pred = vec![0.0; t * o];
    let mut frames = vec![Vec::new(); groups];
    let mut state: Vec<(M3, [f64; 3])> = vec![(EYE, [0.0; 3]); groups];
    for s in 0..t {
        let f = &x[s * FEAT..(s + 1) * FEAT];
        for k in 0..o {
            pred[s * o + k] = bh[k];
        }
        for g in 0..groups {
            let read = |w: &[f64]| -> [f64; 3] {
                let mut r = [0.0; 3];
                for i in 0..3 {
                    for c in 0..FEAT {
                        r[i] += w[(g * 3 + i) * FEAT + c] * f[c] as f64;
                    }
                }
                r
            };
            let (om, v) = (read(w_om), read(w_v));
            let (r0, p0) = state[g];
            let r = matmul(&r0, &rot_exp(&om));
            let dp = matvec(&r, &v);
            let p = [p0[0] + dp[0], p0[1] + dp[1], p0[2] + dp[2]];
            state[g] = (r, p);
            frames[g].push((r, p));
            for k in 0..o {
                for i in 0..3 {
                    for j in 0..3 {
                        pred[s * o + k] += w_r[((k * groups + g) * 3 + i) * 3 + j] * r[i][j];
                    }
                    pred[s * o + k] += w_p[(k * groups + g) * 3 + i] * p[i];
                }
            }
        }
    }
    (pred, frames)
}

/// Native f64 forward of the GRU: predictions `[t, 12]`.
fn gru_native(params: &[Vec<f64>], h: usize, x: &[f32], t: usize) -> Vec<f64> {
    let o = POSE_OUT;
    let mut state = vec![0.0; h];
    let mut pred = vec![0.0; t * o];
    let pre = |k: usize, f: &[f32], st: &[f64], gate_r: Option<&[f64]>| -> Vec<f64> {
        let (w, u, b) = (&params[3 * k], &params[3 * k + 1], &params[3 * k + 2]);
        (0..h)
            .map(|i| {
                let ax: f64 = (0..FEAT).map(|c| w[i * FEAT + c] * f[c] as f64).sum();
                let uh: f64 = (0..h).map(|c| u[i * h + c] * st[c]).sum();
                ax + b[i] + gate_r.map_or(uh, |r| r[i] * uh)
            })
            .collect()
    };
    let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
    for s in 0..t {
        let f = &x[s * FEAT..(s + 1) * FEAT];
        let z: Vec<f64> = pre(0, f, &state, None).into_iter().map(sig).collect();
        let r: Vec<f64> = pre(1, f, &state, None).into_iter().map(sig).collect();
        let n: Vec<f64> = pre(2, f, &state, Some(&r)).into_iter().map(f64::tanh).collect();
        state = (0..h).map(|i| (1.0 - z[i]) * n[i] + z[i] * state[i]).collect();
        for k in 0..o {
            pred[s * o + k] =
                params[10][k] + (0..h).map(|c| params[9][k * h + c] * state[c]).sum::<f64>();
        }
    }
    pred
}

fn weights_of(pg: &PoseGraph, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(pg.params.len(), params.len(), "parameter count");
    let mut set: Vec<(TensorId, Vec<f64>)> = pg
        .params
        .iter()
        .copied()
        .zip(params.iter().cloned())
        .collect();
    set.extend(pg.consts.iter().cloned());
    set
}

/// Graph (f64 interpreter) vs native code and finite differences, tiny sizes.
pub fn check() {
    let mut cfg = Cfg::from_env();
    cfg.dim = env_or("POSE_DIM", 8);
    let (b, t) = (2usize, 5usize);
    let mut rng = Rng::new(7);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.1 * rng.normal();
    }
    let mut x = vec![0.0f32; b * t * FEAT];
    let mut y = vec![0.0f32; b * t * POSE_OUT];
    for i in 0..b {
        gen(
            &mut rng,
            t,
            cfg.dr,
            Dt::Fixed(0.1),
            cfg.theta,
            &mut x[i * t * FEAT..(i + 1) * t * FEAT],
            &mut y[i * t * POSE_OUT..(i + 1) * t * POSE_OUT],
        );
    }
    let step = pose_train(&cfg.dims(b, t), 0.9, 0.999, 1e-8);
    let pg = &step.pg;
    let eval_loss = |params: &[Vec<f64>]| -> (f64, Vec<Vec<f64>>) {
        let mut set = weights_of(pg, params);
        set.push((pg.x, to_f64(&x)));
        set.push((pg.y, to_f64(&y)));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        let inputs = inputs_of(&pg.graph, &set);
        let mut outs = vec![pg.loss];
        outs.extend(&step.grads);
        let got = pg.graph.eval(&inputs, &outs);
        (got[0][0], got[1..].to_vec())
    };
    let (loss, grads) = eval_loss(&params);
    println!("model {} interpreter loss {loss:.10}", cfg.model);
    let native = |pred: &dyn Fn(&[f32]) -> Vec<f64>| -> f64 {
        let mut l = 0.0;
        for i in 0..b {
            let p = pred(&x[i * t * FEAT..(i + 1) * t * FEAT]);
            for (k, v) in p.iter().enumerate() {
                let e = v - y[i * t * POSE_OUT + k] as f64;
                l += e * e / t as f64;
            }
        }
        l
    };
    if cfg.model == "se3" && cfg.layers == 0 {
        let l = native(&|xs| se3_native(&params, cfg.groups, xs, t).0);
        println!("native se3 loss {l:.10} (diff {:.2e})", (l - loss).abs());
    }
    if cfg.model == "gru" {
        let l = native(&|xs| gru_native(&params, cfg.dim, xs, t));
        println!("native gru loss {l:.10} (diff {:.2e})", (l - loss).abs());
    }
    // directional finite difference over all weights
    for trial in 0..3 {
        let dir: Vec<Vec<f64>> = params
            .iter()
            .map(|p| p.iter().map(|_| rng.normal()).collect())
            .collect();
        let analytic: f64 = grads
            .iter()
            .zip(&dir)
            .map(|(g, d)| g.iter().zip(d).map(|(a, b)| a * b).sum::<f64>())
            .sum();
        let h = 1e-5;
        let shift = |sgn: f64| -> Vec<Vec<f64>> {
            params
                .iter()
                .zip(&dir)
                .map(|(p, d)| p.iter().zip(d).map(|(a, b)| a + sgn * h * b).collect())
                .collect()
        };
        let fd = (eval_loss(&shift(1.0)).0 - eval_loss(&shift(-1.0)).0) / (2.0 * h);
        println!(
            "direction {trial}: analytic {analytic:.8} finite-diff {fd:.8} rel err {:.2e}",
            (analytic - fd).abs() / fd.abs().max(1e-12)
        );
    }
}

pub fn train() {
    let cfg = Cfg::from_env();
    let tag = std::env::var("POSE_TAG").unwrap_or_default();
    let steps: usize = env_or("POSE_STEPS", 3000);
    let batch: usize = env_or("POSE_BATCH", 32);
    let train_t: usize = env_or("POSE_TRAIN_T", if cfg.dr { 32 } else { 6 });
    let eval_t: usize = env_or("POSE_EVAL_T", 8 * train_t);
    let lr: f64 = env_or("POSE_LR", 0.003);
    let log: usize = env_or("POSE_LOG", 500);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = cuda();
    let step = pose_train(&cfg.dims(batch, train_t), beta1, beta2, 1e-8);
    let pg = &step.pg;
    let outs = step.outputs();
    let inputs = inputs_of(&pg.graph, &weights_of(pg, &init));
    let (mut prog, couts) = compile(&rt, &pg.graph, &outs, &pg.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&pg.graph, t));
    let (xin, yin, hyper) = (input(&prog, pg.x), input(&prog, pg.y), input(&prog, step.hyper));
    let n = step.states.len();
    let swaps: Vec<(TensorId, TensorId)> = step
        .states
        .iter()
        .enumerate()
        .flat_map(|(i, s)| {
            [
                (s.p, couts[1 + i]),
                (s.m, couts[1 + n + i]),
                (s.v, couts[1 + 2 * n + i]),
            ]
        })
        .map(|(src, new)| (input(&prog, src), new))
        .collect();

    let mut rng = Rng::new(900 + cfg.seed);
    let t0 = Instant::now();
    let mut running = 0.0f64;
    let mut x = vec![0.0f32; batch * train_t * FEAT];
    let mut y = vec![0.0f32; batch * train_t * POSE_OUT];
    let mut last_loss = f64::NAN;
    for s in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let lr_t = lr * (0.05 + 0.95 * cos);
        for b in 0..batch {
            gen(
                &mut rng,
                train_t,
                cfg.dr,
                Dt::Fixed(0.1),
                cfg.theta,
                &mut x[b * train_t * FEAT..(b + 1) * train_t * FEAT],
                &mut y[b * train_t * POSE_OUT..(b + 1) * train_t * POSE_OUT],
            );
        }
        prog.write(&rt, xin, &x);
        prog.write(&rt, yin, &y);
        let t = s as i32 + 1;
        prog.write(
            &rt,
            hyper,
            &[
                (1.0 - beta1.powi(t)) as f32,
                (1.0 - beta2.powi(t)) as f32,
                lr_t as f32,
            ],
        );
        prog.run(&rt);
        running += prog.read(&rt, couts[0])[0] as f64 / batch as f64;
        for &(old, new) in &swaps {
            prog.swap(old, new);
        }
        if (s + 1) % log == 0 {
            last_loss = running / log as f64;
            println!(
                "step {} train_sqerr {:.5} elapsed {:.0}s",
                s + 1,
                last_loss,
                t0.elapsed().as_secs_f64()
            );
            running = 0.0;
        }
    }
    rt.sync();
    let train_seconds = t0.elapsed().as_secs_f64();
    let rate = steps as f64 / train_seconds;
    println!("trained {steps} steps in {train_seconds:.1}s: {rate:.1} steps/s");
    let params: Vec<Vec<f64>> = step
        .states
        .iter()
        .map(|s| to_f64(&prog.read(&rt, input(&prog, s.p))))
        .collect();
    drop(prog);

    // evaluation: per-position errors on sequences of eval_t tokens
    let n_eval: usize = env_or("POSE_EVAL", 200);
    let eb = 50.min(n_eval);
    let gru = cfg.model == "gru";
    let fwd = (!gru).then(|| {
        let pg = pose_forward(&cfg.dims(eb, eval_t));
        let inputs = inputs_of(&pg.graph, &weights_of(&pg, &params));
        let pred = pg.pred.unwrap();
        let (prog, couts) = compile(&rt, &pg.graph, &[pred], &pg.boundaries, &inputs);
        let xin = prog.input(input_index(&pg.graph, pg.x));
        (prog, couts[0], xin)
    });
    let sets: Vec<(&str, Dt)> = if cfg.dr {
        vec![
            ("dt0.1", Dt::Fixed(0.1)),
            ("dt0.05", Dt::Fixed(0.05)),
            ("dt0.2", Dt::Fixed(0.2)),
            ("irregular", Dt::Irregular),
        ]
    } else {
        vec![("fk", Dt::Fixed(1.0))]
    };
    let mut marks = vec![train_t];
    while marks.last().unwrap() * 2 <= eval_t {
        marks.push(marks.last().unwrap() * 2);
    }
    let mut cols: Vec<(String, f64)> = vec![("final_train_sqerr".into(), last_loss)];
    let se3_pure = cfg.model == "se3" && cfg.layers == 0;
    for (name, dt) in &sets {
        let mut rng = Rng::new(77);
        let (mut pos, mut rot, mut scale) =
            (vec![0.0f64; eval_t], vec![0.0f64; eval_t], vec![0.0f64; eval_t]);
        // decoded frames of group 0 (pure SE(3) model): orientation error and relative position residual
        let (mut dec_rot, mut dec_num, mut dec_den) =
            (vec![0.0f64; eval_t], vec![0.0f64; eval_t], vec![0.0f64; eval_t]);
        let gauge = se3_pure.then(|| {
            // small-angle read of φ: columns 0..3 (φ) plus 6..9 (φ·sinc)
            let w = &params[0];
            let mut a = [[0.0; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    a[i][j] = w[i * FEAT + j] + w[i * FEAT + 6 + j];
                }
            }
            a
        });
        let mut x = vec![0.0f32; eb * eval_t * FEAT];
        let mut y = vec![0.0f32; eb * eval_t * POSE_OUT];
        for _ in 0..n_eval / eb {
            for b in 0..eb {
                gen(
                    &mut rng,
                    eval_t,
                    cfg.dr,
                    *dt,
                    cfg.theta,
                    &mut x[b * eval_t * FEAT..(b + 1) * eval_t * FEAT],
                    &mut y[b * eval_t * POSE_OUT..(b + 1) * eval_t * POSE_OUT],
                );
            }
            let pred: Vec<f64> = match &fwd {
                Some((prog, out, xin)) => {
                    prog.write(&rt, *xin, &x);
                    prog.run(&rt);
                    to_f64(&prog.read(&rt, *out))
                }
                None => (0..eb)
                    .flat_map(|b| {
                        gru_native(
                            &params,
                            cfg.dim,
                            &x[b * eval_t * FEAT..(b + 1) * eval_t * FEAT],
                            eval_t,
                        )
                    })
                    .collect(),
            };
            for b in 0..eb {
                let frames = gauge.as_ref().and_then(|a| {
                    let q = polar(a)?;
                    let fr = se3_native(
                        &params,
                        cfg.groups,
                        &x[b * eval_t * FEAT..(b + 1) * eval_t * FEAT],
                        eval_t,
                    )
                    .1;
                    Some((q, fr))
                });
                for s in 0..eval_t {
                    let at = (b * eval_t + s) * POSE_OUT;
                    let (p, tr) = (&pred[at..at + POSE_OUT], &y[at..at + POSE_OUT]);
                    let e: f64 = (0..3).map(|i| (p[i] - tr[i] as f64).powi(2)).sum();
                    pos[s] += e.sqrt();
                    scale[s] += (0..3).map(|i| (tr[i] as f64).powi(2)).sum::<f64>().sqrt();
                    let mut rp = [[0.0; 3]; 3];
                    let mut rt_ = [[0.0; 3]; 3];
                    for i in 0..3 {
                        for j in 0..3 {
                            rp[i][j] = p[3 + 3 * i + j];
                            rt_[i][j] = tr[3 + 3 * i + j] as f64;
                        }
                    }
                    rot[s] += rot_err_deg(&rp, &rt_);
                    if let Some((q, fr)) = &frames {
                        // frame in the task's basis: Qᵀ·R'·Q, Qᵀ·p'
                        let (rf, pf) = fr[0][s];
                        let dec = matmul(&transpose(q), &matmul(&rf, q));
                        dec_rot[s] += rot_err_deg(&dec, &rt_);
                        let pd = matvec(&transpose(q), &pf);
                        // residual after the best scalar: |p|²|p'|² − (p·p')² over |p|²|p'|²
                        let pp: f64 = (0..3).map(|i| (tr[i] as f64).powi(2)).sum();
                        let dd: f64 = (0..3).map(|i| pd[i] * pd[i]).sum();
                        let pdot: f64 = (0..3).map(|i| pd[i] * tr[i] as f64).sum();
                        dec_num[s] += pdot;
                        dec_den[s] += (pp * dd).sqrt();
                    }
                }
            }
        }
        let nn = (n_eval / eb * eb) as f64;
        let avg = |v: &[f64], lo: usize, hi: usize| v[lo..hi].iter().sum::<f64>() / nn / (hi - lo) as f64;
        cols.push((format!("{name}_pos_in"), avg(&pos, 0, train_t)));
        cols.push((format!("{name}_rot_in"), avg(&rot, 0, train_t)));
        for &m in &marks {
            cols.push((format!("{name}_pos_at{m}"), avg(&pos, m - 1, m)));
            cols.push((format!("{name}_rot_at{m}"), avg(&rot, m - 1, m)));
            cols.push((format!("{name}_scale_at{m}"), avg(&scale, m - 1, m)));
            if se3_pure {
                cols.push((format!("{name}_frame_rot_at{m}"), avg(&dec_rot, m - 1, m)));
                cols.push((
                    format!("{name}_frame_pos_cos_at{m}"),
                    dec_num[m - 1] / dec_den[m - 1].max(1e-12),
                ));
            }
        }
    }
    if se3_pure {
        // the learned read of the rotation vector, group 0
        let w = &params[0];
        println!("w_om group 0 (rows: ω components; columns: φ, l, φ·sinc, cos θ):");
        for i in 0..3 {
            let row: Vec<String> = (0..FEAT).map(|c| format!("{:+.3}", w[i * FEAT + c])).collect();
            println!("  {}", row.join(" "));
        }
        let w = &params[1];
        println!("w_v group 0:");
        for i in 0..3 {
            let row: Vec<String> = (0..FEAT).map(|c| format!("{:+.3}", w[i * FEAT + c])).collect();
            println!("  {}", row.join(" "));
        }
    }
    cols.push(("steps_per_second".into(), rate));
    let cols_s: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.5}")).collect();
    let row = format!(
        "{{\"task\": \"{}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"lr\": {lr}, \"steps\": {steps}, \"train_t\": {train_t}, \"params\": {n_params}, \"seed\": {}, {}}}",
        if cfg.dr { "dr" } else { "fk" },
        cfg.model,
        cfg.dim,
        cfg.layers,
        cfg.seed,
        cols_s.join(", ")
    );
    println!("{row}");
    std::fs::write(
        format!("/tmp/opencode/threads/se3/pose_{tag}_{}.json", cfg.seed),
        row + "\n",
    )
    .unwrap();
}
