//! Nesting tasks (Dyck streams generated on the fly) and the numerical
//! checks of the Lorentz frames (`spin_hyper task`, `spin_hyper group`).
//!
//! `spin_hyper task`: `TASK=close|anc2`, the `LM_*` model settings,
//! `LM_SEEDS=1,2,3`, `LM_STEPS`, `LM_BATCH`, `LM_LR`, `LM_TAG`. Appends one
//! JSON line per seed to `/tmp/opencode/threads/hyper/task_<task>_<tag>.jsonl`.
//!
//! Stream: `K` bracket types, tokens `0..K` open, `K..2K` close; a prefix of
//! a Dyck word of `len + 1` tokens with depth in `0..=maxdepth` (forced open
//! at depth 0, forced close at `maxdepth`, else open with probability `p`).
//! - `close`: at every position whose next token is a closing bracket,
//!   predict it (= the type on top of the stack).
//! - `anc2`: at every position of depth >= 2, name the type of the bracket
//!   enclosing the innermost open one (the ancestor at distance 2).
use super::*;

const K: usize = 4;
/// Training depth and length.
const TRAIN_DEPTH: usize = 6;
const TRAIN_LEN: usize = 64;

struct Sample {
    x: Vec<f32>,
    y: Vec<f32>,
    m: Vec<f32>,
    /// masked positions deeper than the training depth
    deep: Vec<bool>,
}

fn unif(rng: &mut Rng) -> f64 {
    (rng.next_u64() >> 33) as f64 / (1u64 << 31) as f64
}

fn sample(rng: &mut Rng, len: usize, maxdepth: usize, p_open: f64, anc: bool) -> Sample {
    let mut stack: Vec<usize> = Vec::new();
    let mut toks = Vec::with_capacity(len + 1);
    // (depth, second from the top) after each token
    let mut state = Vec::with_capacity(len + 1);
    for _ in 0..=len {
        let r = unif(rng);
        let ty = ((rng.next_u64() >> 33) % K as u64) as usize;
        let open = stack.is_empty() || (stack.len() < maxdepth && r < p_open);
        if open {
            stack.push(ty);
            toks.push(ty);
        } else {
            toks.push(K + stack.pop().unwrap());
        }
        let second = if stack.len() >= 2 { stack[stack.len() - 2] } else { 0 };
        state.push((stack.len(), second));
    }
    let mut s = Sample {
        x: toks[..len].iter().map(|&t| t as f32).collect(),
        y: vec![0.0; len],
        m: vec![0.0; len],
        deep: vec![false; len],
    };
    for i in 0..len {
        let (depth, second) = state[i];
        if anc {
            if depth >= 2 {
                s.y[i] = second as f32;
                s.m[i] = 1.0;
                s.deep[i] = depth > TRAIN_DEPTH;
            }
        } else if toks[i + 1] >= K {
            s.y[i] = toks[i + 1] as f32;
            s.m[i] = 1.0;
            s.deep[i] = depth > TRAIN_DEPTH;
        }
    }
    s
}

struct Evaler {
    lm: LmGraph,
    prog: Program,
    couts: Vec<TensorId>,
    batch: usize,
    seq: usize,
}

/// `[accuracy, accuracy beyond the training depth, their counts,
/// log10 max|F|, max |FᵀηF − η|, non-finite losses, mean nll]`.
type Score = [f64; 8];

impl Evaler {
    /// Outputs `[correct, nll, frames…]`. (Reading `logits` back from a
    /// CUDA forward program gave wrong values for the transformer, so the
    /// arg-max test is a graph node next to the loss.)
    fn new(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], batch: usize, seq: usize) -> Self {
        let dims = cfg.dims(batch, seq, cfg.passes, false);
        if !cfg.spin() && std::env::var("LM_EVAL_FORWARD").is_err() {
            // The transformer's forward-only CUDA program disagrees with the
            // f64 interpreter on these tasks (accuracy 0.84 vs 0.97 on the
            // same windows); its training program agrees. So the transformer
            // is scored by the training program at learning rate 0.
            let step = lm_train(&dims, 0.9, 0.999, 1e-8);
            let mut set = weights_of(&step.lm, params);
            set.push((step.hyper, vec![1.0, 1.0, 0.0]));
            let inputs = inputs_of(&step.lm.graph, &set);
            let mut outs = vec![step.lm.correct, step.lm.nll];
            outs.extend(step.outputs());
            let (prog, couts) = compile(rt, &step.lm.graph, &outs, &step.lm.boundaries, &inputs);
            let mask = prog.input(input_index(&step.lm.graph, step.lm.mask));
            prog.write(rt, mask, &vec![1.0f32; batch * seq]);
            let couts = couts[..2].to_vec();
            return Self { lm: step.lm, prog, couts, batch, seq };
        }
        let lm = lm_forward(&dims);
        let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
        let mut outs = vec![lm.correct, lm.nll];
        outs.extend(&lm.frames);
        let (prog, couts) = compile(rt, &lm.graph, &outs, &[], &inputs);
        Self { lm, prog, couts, batch, seq }
    }

    fn load(&self, rt: &Runtime, params: &[Vec<f64>]) {
        for (&p, v) in self.lm.params.iter().zip(params) {
            let v: Vec<f32> = v.iter().map(|&x| x as f32).collect();
            self.prog.write(rt, self.prog.input(input_index(&self.lm.graph, p)), &v);
        }
    }

    fn score(&self, rt: &Runtime, cfg: &Cfg, samples: &[Sample]) -> Score {
        let (b, t) = (self.batch, self.seq);
        let tok = self.prog.input(input_index(&self.lm.graph, self.lm.tokens));
        let tgt = self.prog.input(input_index(&self.lm.graph, self.lm.targets));
        let mut acc = Tally::default();
        let (mut fmax, mut fres) = (0.0f64, 0.0f64);
        for (ci, chunk) in samples.chunks(b).enumerate() {
            let mut x = vec![0.0f32; b * t];
            let mut y = vec![0.0f32; b * t];
            for (i, s) in chunk.iter().enumerate() {
                x[i * t..(i + 1) * t].copy_from_slice(&s.x);
                y[i * t..(i + 1) * t].copy_from_slice(&s.y);
            }
            self.prog.write(rt, tok, &x);
            self.prog.write(rt, tgt, &y);
            self.prog.run(rt);
            let correct = to_f64(&self.prog.read(rt, self.couts[0]));
            let nll = to_f64(&self.prog.read(rt, self.couts[1]));
            for (i, s) in chunk.iter().enumerate() {
                acc.add(s, &correct[i * t..(i + 1) * t], &nll[i * t..(i + 1) * t]);
            }
            if ci == 0 {
                let (f, nn) = (cfg.fibers, cfg.dim / cfg.fibers);
                for &fr in &self.couts[2..] {
                    let fr = self.prog.read(rt, fr);
                    let (m, r) = frame_stats(&fr, f, nn, cfg.hyp.lorentz);
                    fmax = fmax.max(m);
                    fres = fres.max(r);
                }
            }
        }
        acc.score(fmax, fres)
    }
}

#[derive(Default)]
struct Tally {
    hit: f64,
    n: f64,
    hit_d: f64,
    n_d: f64,
    bad: f64,
    nll: f64,
}

impl Tally {
    fn add(&mut self, s: &Sample, correct: &[f64], nll: &[f64]) {
        for j in 0..s.m.len() {
            if s.m[j] == 0.0 {
                continue;
            }
            let fin = nll[j].is_finite();
            let ok = if fin && correct[j] > 0.5 { 1.0 } else { 0.0 };
            self.bad += (!fin) as u8 as f64;
            self.nll += if fin { nll[j] } else { 0.0 };
            self.hit += ok;
            self.n += 1.0;
            if s.deep[j] {
                self.hit_d += ok;
                self.n_d += 1.0;
            }
        }
    }

    fn score(&self, fmax: f64, fres: f64) -> Score {
        [
            self.hit / self.n.max(1.0),
            self.hit_d / self.n_d.max(1.0),
            self.n,
            self.n_d,
            fmax.max(1e-30).log10(),
            fres,
            self.bad,
            self.nll / self.n.max(1.0),
        ]
    }
}

/// `(max |F|, max |FᵀηF − η|)` over frames `[.., f, n, n]` (f32 data, f64 sums).
fn frame_stats(fr: &[f32], f: usize, n: usize, lorentz: usize) -> (f64, f64) {
    let (mut m, mut res) = (0.0f64, 0.0f64);
    for (idx, mat) in fr.chunks(n * n).enumerate() {
        let fiber = idx % f;
        let eta = |c: usize| if fiber < lorentz && c == n - 1 { -1.0 } else { 1.0 };
        for v in mat {
            let a = (*v as f64).abs();
            m = if a.is_finite() { m.max(a) } else { f64::INFINITY };
        }
        for i in 0..n {
            for j in i..n {
                let mut acc = 0.0f64;
                for k in 0..n {
                    acc += eta(k) * mat[k * n + i] as f64 * mat[k * n + j] as f64;
                }
                let want = if i == j { eta(i) } else { 0.0 };
                let e = (acc - want).abs();
                res = if e.is_finite() { res.max(e) } else { f64::INFINITY };
            }
        }
    }
    (m, res)
}

pub fn run_task(mut cfg: Cfg) {
    let task = std::env::var("TASK").unwrap_or_else(|_| "close".into());
    let anc = task == "anc2";
    cfg.vocab = 2 * K;
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 32);
    let lr: f64 = env_or("LM_LR", 0.003);
    let seeds: Vec<u64> = std::env::var("LM_SEEDS")
        .unwrap_or_else(|_| "1".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let ctx = TRAIN_LEN;

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("task {task} params {n_params}");
    let rt = cuda();
    let step = lm_train(&cfg.dims(batch, ctx, cfg.passes, false), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, msk, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, lm.mask),
        input(&prog, step.hyper),
    );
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

    // test sets: (name, len, maxdepth, p_open)
    let sets: [(&str, usize, usize, f64); 4] = [
        ("in", TRAIN_LEN, TRAIN_DEPTH, 0.5),
        ("deep", TRAIN_LEN, 20, 0.7),
        ("long", 4 * TRAIN_LEN, TRAIN_DEPTH, 0.5),
        ("longdeep", 4 * TRAIN_LEN, 20, 0.6),
    ];
    let n_test: usize = env_or("LM_EVAL", 512);
    let tests: Vec<Vec<Sample>> = sets
        .iter()
        .enumerate()
        .map(|(i, &(_, len, md, p))| {
            let mut rng = Rng::new(5000 + i as u64);
            (0..n_test).map(|_| sample(&mut rng, len, md, p, anc)).collect()
        })
        .collect();
    let ev_short = Evaler::new(&rt, &cfg, &init, 64, TRAIN_LEN);
    let ev_long = Evaler::new(&rt, &cfg, &init, 16, 4 * TRAIN_LEN);

    for &seed in &seeds {
        cfg.seed = seed;
        let init = cfg.init();
        for (s, p0) in step.states.iter().zip(&init) {
            let p0: Vec<f32> = p0.iter().map(|&v| v as f32).collect();
            let zero = vec![0.0f32; p0.len()];
            prog.write(&rt, input(&prog, s.p), &p0);
            prog.write(&rt, input(&prog, s.m), &zero);
            prog.write(&rt, input(&prog, s.v), &zero);
        }
        let mut rng = Rng::new(900 + seed);
        let t0 = Instant::now();
        let (mut x, mut y, mut m) = (
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
            vec![0.0f32; batch * ctx],
        );
        let mut running = 0.0f64;
        let mut last = f64::NAN;
        let log = steps / 5;
        for s in 0..steps {
            let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
            let lr_t = lr * (0.05 + 0.95 * cos);
            let mut count = 0.0f32;
            for b in 0..batch {
                let smp = sample(&mut rng, ctx, TRAIN_DEPTH, 0.5, anc);
                x[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.x);
                y[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.y);
                m[b * ctx..(b + 1) * ctx].copy_from_slice(&smp.m);
                count += smp.m.iter().sum::<f32>();
            }
            // loss = mean over the masked positions (the graph divides by ctx)
            let w = ctx as f32 / count.max(1.0);
            m.iter_mut().for_each(|v| *v *= w);
            prog.write(&rt, tok, &x);
            prog.write(&rt, tgt, &y);
            prog.write(&rt, msk, &m);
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
            if (s + 1) % 20 == 0 || s + 1 == steps {
                running += prog.read(&rt, couts[0])[0] as f64;
            }
            for &(old, new) in &swaps {
                prog.swap(old, new);
            }
            if (s + 1) % log == 0 {
                last = running / (log / 20) as f64;
                println!(
                    "seed {seed} step {} train_nll {:.4} elapsed {:.0}s",
                    s + 1,
                    last,
                    t0.elapsed().as_secs_f64()
                );
                running = 0.0;
            }
        }
        rt.sync();
        let secs = t0.elapsed().as_secs_f64();
        let params: Vec<Vec<f64>> = step
            .states
            .iter()
            .map(|s| to_f64(&prog.read(&rt, input(&prog, s.p))))
            .collect();
        if std::env::var("LM_FRESH_EVAL").is_ok() {
            // the f64 interpreter of the forward graph against the CUDA
            // evaluator, on 8 windows of every short test set
            let nb = 8;
            let lmf = lm_forward(&cfg.dims(nb, ctx, cfg.passes, false));
            let ev8 = Evaler::new(&rt, &cfg, &params, nb, TRAIN_LEN);
            for ti in 0..2 {
                let w = &tests[ti][..nb];
                let mut set = weights_of(&lmf, &params);
                let flat = |f: fn(&Sample) -> &Vec<f32>| -> Vec<f64> {
                    w.iter().flat_map(|s| f(s).iter().map(|&v| v as f64)).collect()
                };
                set.push((lmf.tokens, flat(|s| &s.x)));
                set.push((lmf.targets, flat(|s| &s.y)));
                let ins = inputs_of(&lmf.graph, &set);
                let got = lmf.graph.eval(&ins, &[lmf.correct, lmf.nll]);
                let mut tally = Tally::default();
                for (i, s) in w.iter().enumerate() {
                    tally.add(s, &got[0][i * ctx..(i + 1) * ctx], &got[1][i * ctx..(i + 1) * ctx]);
                }
                let a = tally.score(0.0, 0.0);
                let c = ev8.score(&rt, &cfg, w);
                println!(
                    "check {}: interpreter acc {:.4} deep {:.4} nll {:.4} | CUDA acc {:.4} deep {:.4} nll {:.4}",
                    sets[ti].0, a[0], a[1], a[7], c[0], c[1], c[7]
                );
            }
        }
        ev_short.load(&rt, &params);
        ev_long.load(&rt, &params);
        let mut cols = Vec::new();
        for (i, &(name, len, _, _)) in sets.iter().enumerate() {
            let ev = if len == TRAIN_LEN { &ev_short } else { &ev_long };
            let r = ev.score(&rt, &cfg, &tests[i]);
            cols.push(format!(
                "\"{name}_acc\": {:.4}, \"{name}_acc_deep\": {:.4}, \"{name}_n\": {}, \"{name}_n_deep\": {}, \"{name}_log10_fmax\": {:.2}, \"{name}_form_res\": {:.2e}, \"{name}_nonfinite\": {}, \"{name}_nll\": {:.4}",
                r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7]
            ));
        }
        let row = format!(
            "{{\"task\": \"{task}\", \"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"heads\": {}, \"hyp\": {}, \"hyp_cap\": {}, \"lr\": {lr}, \"steps\": {steps}, \"batch\": {batch}, \"params\": {n_params}, \"seed\": {seed}, \"train_nll\": {last:.4}, \"steps_per_second\": {:.1}, {}}}",
            cfg.model,
            cfg.dim,
            cfg.layers,
            env_or("LM_HEADS", 1usize),
            cfg.hyp.lorentz,
            cfg.hyp.cap,
            steps as f64 / secs,
            cols.join(", ")
        );
        println!("{row}");
        use std::io::Write;
        let mut file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(format!("/tmp/opencode/threads/hyper/task_{task}_{tag}.jsonl"))
            .unwrap();
        writeln!(file, "{row}").unwrap();
    }
}

// ─── numerical checks of the Lorentz frames ─────────────────────────────────

macro_rules! rotor_impl {
    ($name:ident, $ty:ty) => {
        /// The token rotor of `ir::frames_of` (row-major `n×n`), in `$ty`.
        fn $name(u: &[$ty], v: &[$ty], eta: &[$ty], hcap: $ty) -> Vec<$ty> {
            let n = u.len();
            let lorentz = eta[n - 1] < 0.0;
            let norm = |a: &[$ty]| -> $ty { a.iter().map(|x| x * x).sum::<$ty>() };
            let m = (norm(u) * norm(v) + 1e-12).sqrt();
            let scale = if lorentz { hcap * (m / hcap).tanh() / m } else { 1.0 };
            let u: Vec<$ty> = u.iter().map(|x| x * scale).collect();
            let u = &u[..];
            let dot = |a: &[$ty], b: &[$ty]| -> $ty { (0..n).map(|i| eta[i] * a[i] * b[i]).sum() };
            let (uu, vv, uv) = (dot(u, u), dot(v, v), dot(u, v));
            let w2 = uu * vv - uv * uv;
            let cap = ir::CAP as $ty;
            let (s1, s2) = if w2 > 1e-8 {
                let w = w2.sqrt();
                let phi = cap * (w / cap).atan();
                let h = (phi * 0.5).sin();
                (phi.sin() / w, 2.0 * h * h / w2)
            } else if w2 < -1e-8 {
                let k = (-w2).sqrt();
                let rho = k;
                let h = (rho * 0.5).sinh();
                (rho.sinh() / k, 2.0 * h * h / (-w2))
            } else {
                (1.0 - w2 / 6.0, 0.5 - w2 / 24.0)
            };
            let mut out = vec![0.0; n * n];
            for r in 0..n {
                for c in 0..n {
                    let id = if r == c { 1.0 } else { 0.0 };
                    out[r * n + c] = id
                        + eta[c]
                            * ((s2 * uv - s1) * u[r] * v[c] + (s2 * uv + s1) * v[r] * u[c]
                                - s2 * vv * u[r] * u[c]
                                - s2 * uu * v[r] * v[c]);
                }
            }
            out
        }
    };
}
rotor_impl!(rotor64, f64);
rotor_impl!(rotor32, f32);

macro_rules! mat_impl {
    ($mul:ident, $res:ident, $ty:ty) => {
        fn $mul(a: &[$ty], b: &[$ty], n: usize) -> Vec<$ty> {
            let mut c = vec![0.0; n * n];
            for i in 0..n {
                for k in 0..n {
                    for j in 0..n {
                        c[i * n + j] += a[i * n + k] * b[k * n + j];
                    }
                }
            }
            c
        }
        /// `(max |F|, max |FᵀηF − η|)`
        fn $res(f: &[$ty], eta: &[$ty], n: usize) -> (f64, f64) {
            let mut res = 0.0f64;
            for i in 0..n {
                for j in 0..n {
                    let mut acc: $ty = 0.0;
                    for k in 0..n {
                        acc += eta[k] * f[k * n + i] * f[k * n + j];
                    }
                    let want = if i == j { eta[i] } else { 0.0 };
                    res = res.max((acc - want).abs() as f64);
                }
            }
            (f.iter().fold(0.0f64, |m, v| m.max(v.abs() as f64)), res)
        }
    };
}
mat_impl!(mul64, res64, f64);
mat_impl!(mul32, res32, f32);

fn eye_vec(n: usize) -> Vec<f64> {
    (0..n * n).map(|i| if i / n == i % n { 1.0 } else { 0.0 }).collect()
}

pub fn group_check(cfg: &Cfg) {
    let n = 12usize;
    let eta: Vec<f64> = (0..n).map(|i| if i == n - 1 { -1.0 } else { 1.0 }).collect();
    let eta32: Vec<f32> = eta.iter().map(|&v| v as f32).collect();
    let to32 = |v: &[f64]| -> Vec<f32> { v.iter().map(|&x| x as f32).collect() };
    let mut rng = Rng::new(7);
    let mut vecn = |scale: f64, time: f64| -> Vec<f64> {
        (0..n)
            .map(|i| scale * rng.normal() * if i == n - 1 { time } else { 1.0 })
            .collect()
    };

    // 1. single rotors
    println!("== 1. single token rotors, n = {n}: max |UᵀηU − η|");
    for &(scale, time, hcap) in &[(0.3, 1.0, 1.0), (1.0, 3.0, 1.0), (3.0, 3.0, 2.0), (1e-3, 1.0, 1.0)] {
        let (mut boosts, mut r64, mut r32) = (0, 0.0f64, 0.0f64);
        for _ in 0..2000 {
            let (u, v) = (vecn(scale, time), vecn(scale, time));
            let dot = |a: &[f64], b: &[f64]| -> f64 { (0..n).map(|i| eta[i] * a[i] * b[i]).sum() };
            if dot(&u, &u) * dot(&v, &v) - dot(&u, &v).powi(2) < 0.0 {
                boosts += 1;
            }
            r64 = r64.max(res64(&rotor64(&u, &v, &eta, hcap), &eta, n).1);
            r32 = r32.max(res32(&rotor32(&to32(&u), &to32(&v), &eta32, hcap as f32), &eta32, n).1);
        }
        println!("  |u|~{scale} time-scale {time} cap {hcap}: boosts {boosts}/2000, residual f64 {r64:.2e}, f32 {r32:.2e}");
    }

    // 2. chains of random rotors
    println!("== 2. running products of random rotors, |u||v| far above the cap (worst case): bound log10|F| <= 2*cap*T/ln10");
    for &hcap in &[0.05, 0.1, 0.25, 0.5, 1.0] {
        for &len in &[64usize, 256, 512] {
            let (mut f64m, mut f32m) = (eye_vec(n), to32(&eye_vec(n)));
            for _ in 0..len {
                let (u, v) = (vecn(1.5, 3.0), vecn(1.5, 3.0));
                f64m = mul64(&rotor64(&u, &v, &eta, hcap), &f64m, n);
                f32m = mul32(&rotor32(&to32(&u), &to32(&v), &eta32, hcap as f32), &f32m, n);
            }
            let (m64, r64) = res64(&f64m, &eta, n);
            let (m32, r32) = res32(&f32m, &eta32, n);
            println!(
                "  cap {hcap} T {len}: log10 max|F| {:.1}; form residual / |F|^2: f64 {:.1e}, f32 {:.1e}; f32 vs f64 rel {:.1e}",
                m64.log10(),
                r64 / (m64 * m64),
                r32 / (m32 * m32),
                f64m.iter().zip(&f32m).fold(0.0f64, |a, (x, y)| a.max((x - *y as f64).abs())) / m64
            );
        }
    }

    // 3. stack: push D boosts (4 fixed directions), pop them with the inverses
    println!("== 3. stack test in f32: D boosts of rapidity rho pushed, then popped by their inverses: max |F − I|");
    let dirs: Vec<Vec<f64>> = (0..4).map(|_| vecn(1.0, 0.0)).collect();
    for &rho in &[0.25f64, 0.5, 1.0, 2.0] {
        let mut line = format!("  rho {rho}:");
        for &depth in &[4usize, 8, 16, 32, 64] {
            // u spacelike unit, v = time axis scaled: Δ = −|u|²·s², k = s; cap far above
            let gens: Vec<(Vec<f32>, Vec<f32>)> = dirs
                .iter()
                .map(|d| {
                    let nrm = d.iter().map(|x| x * x).sum::<f64>().sqrt();
                    let u: Vec<f64> = d.iter().map(|x| x / nrm).collect();
                    let mut v = vec![0.0; n];
                    v[n - 1] = rho;
                    (to32(&u), to32(&v))
                })
                .collect();
            let mut f = to32(&eye_vec(n));
            let mut stack = Vec::new();
            for _ in 0..depth {
                let ty = ((rng.next_u64() >> 33) % 4) as usize;
                stack.push(ty);
                f = mul32(&rotor32(&gens[ty].0, &gens[ty].1, &eta32, 100.0), &f, n);
            }
            let top = res32(&f, &eta32, n).0;
            while let Some(ty) = stack.pop() {
                let neg: Vec<f32> = gens[ty].1.iter().map(|x| -x).collect();
                f = mul32(&rotor32(&gens[ty].0, &neg, &eta32, 100.0), &f, n);
            }
            let err = f
                .iter()
                .zip(eye_vec(n))
                .fold(0.0f64, |a, (x, y)| a.max((*x as f64 - y).abs()));
            line += &format!(" D{depth} (|F| 1e{:.0}) {err:.1e};", top.log10());
        }
        println!("{line}");
    }

    // 4. the graph's frames against the reference
    println!("== 4. ir::frames_of (fiber 0 Lorentz, fiber 1 Euclidean) vs the f64 reference");
    let (b, t, f, nn) = (2usize, 24usize, 2usize, 4usize);
    let hcap = 0.7;
    let mut g = TensorGraph::new();
    let (ui, vi, ei) = (g.input(&[b, t, f, nn]), g.input(&[b, t, f, nn]), g.input(&[f, nn]));
    let frames = ir::frames_of(&mut g, ui, vi, Some((ei, hcap)));
    let mut rng = Rng::new(11);
    let uv: Vec<f64> = (0..b * t * f * nn).map(|_| 0.9 * rng.normal()).collect();
    let vv: Vec<f64> = (0..b * t * f * nn).map(|_| 0.9 * rng.normal()).collect();
    let ev: Vec<f64> = (0..f * nn).map(|i| if i == nn - 1 { -1.0 } else { 1.0 }).collect();
    let mut want = vec![0.0; b * t * f * nn * nn];
    let (mut boosts, mut wres, mut wmax) = (0, 0.0f64, 0.0f64);
    for bi in 0..b {
        for fi in 0..f {
            let e = &ev[fi * nn..(fi + 1) * nn];
            let mut acc = eye_vec(nn);
            for ti in 0..t {
                let o = ((bi * t + ti) * f + fi) * nn;
                let (u, v) = (&uv[o..o + nn], &vv[o..o + nn]);
                let dot = |a: &[f64], c: &[f64]| -> f64 { (0..nn).map(|i| e[i] * a[i] * c[i]).sum() };
                if dot(u, u) * dot(v, v) - dot(u, v).powi(2) < 0.0 {
                    boosts += 1;
                }
                acc = mul64(&rotor64(u, v, e, hcap), &acc, nn);
                want[o * nn..(o + nn) * nn].copy_from_slice(&acc);
                let (m, r) = res64(&acc, e, nn);
                wres = wres.max(r);
                wmax = wmax.max(m);
            }
        }
    }
    let inputs = inputs_of(&g, &[(ui, uv), (vi, vv), (ei, ev)]);
    let got = g.eval(&inputs, &[frames]);
    println!(
        "  {boosts} boosts of {} rotors; reference max|F| {wmax:.2e}, form residual {wres:.2e}; interpreter (f64) max abs diff {:.2e}",
        b * t * f,
        max_abs_diff(&got[0], &want)
    );
    if std::env::var("LM_NO_CUDA").is_err() {
        let rt = cuda();
        let (prog, couts) = compile(&rt, &g, &[frames], &[], &inputs);
        prog.run(&rt);
        let got = prog.read(&rt, couts[0]);
        let (m, r) = frame_stats(&got, f, nn, 1);
        println!(
            "  CUDA (f32): max abs diff {:.2e} (max|F| {m:.2e}), form residual {r:.2e}",
            max_abs_diff(&to_f64(&got), &want)
        );
    }

    // 5. gradient of a tiny Lorentz model against central differences (f64 interpreter)
    println!("== 5. autodiff vs central differences, tiny model");
    let mut tiny = Cfg::from_env();
    tiny.model = "spin".into();
    tiny.dim = 16;
    tiny.fibers = 2;
    tiny.layers = 1;
    tiny.vocab = 8;
    tiny.hyp = Hyp { lorentz: env_or("LM_HYP", 1), cap: cfg.hyp.cap };
    let (bb, tt) = (2usize, 6usize);
    let step = lm_train(&tiny.dims(bb, tt, tiny.passes, false), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let mut rng = Rng::new(3);
    let mut params = tiny.init();
    // larger generators, so that boosts and rotations both occur
    for v in params.iter_mut().flatten() {
        *v += 0.4 * rng.normal();
    }
    let toks: Vec<f64> = (0..bb * tt).map(|_| ((rng.next_u64() >> 33) % 8) as f64).collect();
    let tgts: Vec<f64> = (0..bb * tt).map(|_| ((rng.next_u64() >> 33) % 8) as f64).collect();
    let run = |p: &[Vec<f64>], outs: &[TensorId]| {
        let mut set = weights_of(lm, p);
        set.push((lm.tokens, toks.clone()));
        set.push((lm.targets, tgts.clone()));
        set.push((lm.mask, vec![1.0; bb * tt]));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        lm.graph.eval(&inputs_of(&lm.graph, &set), outs)
    };
    let mut outs = vec![lm.loss];
    outs.extend(&step.grads);
    let base = run(&params, &outs);
    let names = param_names(&tiny);
    for (i, name) in names.iter().enumerate() {
        let dir: Vec<f64> = (0..params[i].len()).map(|_| rng.normal()).collect();
        let eps = 1e-6;
        let shifted = |sign: f64| {
            let mut p = params.clone();
            p[i].iter_mut().zip(&dir).for_each(|(v, d)| *v += sign * eps * d);
            run(&p, &[lm.loss])[0][0]
        };
        let fd = (shifted(1.0) - shifted(-1.0)) / (2.0 * eps);
        let an: f64 = base[1 + i].iter().zip(&dir).map(|(g, d)| g * d).sum();
        println!("  {name:<18} autodiff {an:+.6e}  central diff {fd:+.6e}  rel {:.1e}", (an - fd).abs() / fd.abs().max(1e-12));
    }
}
