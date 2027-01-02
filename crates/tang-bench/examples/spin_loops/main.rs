//! Thread `loops`: grid tasks (generated on the fly) for a 2-D SpinBlock
//! with link rotors, canonical-route frames and plaquette holonomies,
//! against the 2-D rotary transformer and the row-major 1-D SpinBlock.
//! `LM_MODEL=rope|spin|spin2` (`LM_HOLO=1` adds the plaquette features to
//! `spin2`), `LM_TASK=curl|loop|conn|texture`, `LM_GRID` (train side),
//! `LM_BIG` (test side). `spin_loops gauge` / `spin_loops gradcheck` verify
//! the plaquette features and the gradient. Attention is bidirectional.
//!
//! (Header of the trainer this was copied from:) The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `/tmp/opencode/threads/loops/lmgpu_<tag>_<seed>.json`.
//!
//! `cargo run --release -p tang-bench --features cuda --example spin_lm_gpu`
//!
//! `spin_lm_gpu parity <dump>` checks the graph against the CPU models:
//! `<dump>` is written by `spin_falsifier lmdump` (same `LM_*` settings)
//! and holds weights, one batch, the CPU logits and gradients. Compared:
//! the graph's f64 interpreter and the CUDA program.
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod ir;
use ir::{input_index, lm_forward, lm_train, ns_residual, Arch, LmDims, LmGraph};
use ir::{grid_frames, plaquette, plaquette_features};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

const VOCAB: usize = 32;
const CLASSES: usize = 4;
const OUT: &str = "/tmp/opencode/threads/loops";

fn env_or<T: std::str::FromStr>(key: &str, default: T) -> T {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

struct Cfg {
    model: String,
    dim: usize,
    layers: usize,
    fibers: usize,
    passes: usize,
    seed: u64,
    ns: usize,
    /// `LM_RAND_PASSES = k`: each training window uses 1..=k passes.
    rand_passes: usize,
}

impl Cfg {
    fn from_env() -> Self {
        Self {
            model: std::env::var("LM_MODEL").unwrap_or_else(|_| "spin".into()),
            dim: env_or("LM_DIM", 32),
            layers: env_or("LM_LAYERS", 2),
            fibers: env_or("LM_FIBERS", 1),
            passes: env_or("LM_PASSES", 2),
            seed: env_or("LM_SEED", 1),
            ns: env_or("LM_NS", 6),
            rand_passes: env_or("LM_RAND_PASSES", 0),
        }
    }

    fn spin(&self) -> bool {
        self.model == "spin" || self.model == "spin2"
    }

    fn grid2(&self) -> bool {
        self.model == "spin2"
    }

    fn holo(&self) -> bool {
        self.holo_mode() > 0
    }

    /// `LM_HOLO`: 1 plaquette holonomy, 2 the open-path control.
    fn holo_mode(&self) -> u8 {
        if self.grid2() {
            env_or("LM_HOLO", 0)
        } else {
            0
        }
    }

    /// `LM_MODEL=frame`: the transformer with frames for positions.
    fn frame(&self) -> bool {
        self.model == "frame"
    }

    /// `LM_QK=1`: learned query/key maps in the SpinBlock.
    fn qk(&self) -> bool {
        self.spin() && env_or("LM_QK", 0) == 1
    }

    /// Weights per block.
    fn per_block(&self) -> usize {
        if self.spin() {
            9 + 2 * self.qk() as usize + 2 * self.grid2() as usize + 3 * self.holo() as usize
        } else {
            12 + 3 * self.frame() as usize
        }
    }

    /// Passes of the training graph, and whether each window stops on its own.
    fn train_passes(&self) -> (usize, bool) {
        if self.spin() && self.rand_passes > 0 {
            (self.rand_passes, true)
        } else {
            (self.passes, false)
        }
    }

    fn dims(&self, batch: usize, grid: (usize, usize), passes: usize, per_window: bool) -> LmDims {
        let seq = grid.0 * grid.1;
        let arch = if self.spin() {
            Arch::Spin {
                fibers: self.fibers,
                passes,
                reflections: 4,
                ns_steps: self.ns,
                per_window,
                qk: self.qk(),
                grid2: self.grid2(),
                holo: self.holo_mode(),
            }
        } else if self.frame() {
            Arch::Frame {
                fibers: self.fibers,
                anchor: env_or("LM_ANCHOR", 1) == 1,
                rope: env_or("LM_FRAME_ROPE", 0) == 1,
            }
        } else {
            Arch::Rope
        };
        LmDims {
            arch,
            vocab: VOCAB,
            d_model: self.dim,
            layers: self.layers,
            batch,
            seq,
            heads: env_or("LM_HEADS", 1),
            classes: CLASSES,
            grid,
        }
    }

    /// The CPU run's initial weights (`run_lm`: same constructors and
    /// seeds), in `all_params_mut` order.
    fn init(&self) -> Vec<Vec<f64>> {
        let d = self.dim;
        let randn = |shape: &[usize], seed: u64, scale: f64| -> Vec<f64> {
            let p = Parameter::<f64>::randn(Shape::from_slice(shape), seed);
            p.data.data().iter().map(|v| v * scale).collect()
        };
        let mut out = vec![randn(&[VOCAB, d], 200 + self.seed, 0.35)];
        for l in 0..self.layers {
            let seed = 100 + self.seed + 50 * l as u64;
            if self.spin() {
                let block = SpinBlock::<f64>::new(d, self.fibers, 4, 4, false, seed);
                out.extend(block.parameters().iter().map(|p| p.data.data().to_vec()));
                if self.qk() {
                    let n = d / self.fibers;
                    let eye: Vec<f64> = (0..self.fibers * n * n)
                        .map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 })
                        .collect();
                    out.extend([eye.clone(), eye]);
                }
                if self.grid2() {
                    // the link from above: the connection maps of another draw
                    let other = SpinBlock::<f64>::new(d, self.fibers, 4, 4, false, seed + 7);
                    let ps = other.parameters();
                    out.push(ps[0].data.data().to_vec());
                    out.push(ps[1].data.data().to_vec());
                }
                if self.holo() {
                    let f = self.fibers;
                    out.extend([vec![0.0; f], vec![0.0; 2 * f], vec![0.0; d / 2 * f]]);
                }
            } else {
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
                if self.frame() {
                    let (f, n) = (self.fibers, d / self.fibers);
                    let scale = 0.25; // on top of the Xavier factor: |u| ≈ 0.25 per fiber
                    out.push(randn(&[f, n, n], seed + 20, scale));
                    out.push(randn(&[f, n, n], seed + 21, scale));
                    out.push(vec![0.0; f * n]);
                }
            }
        }
        out.push(randn(&[CLASSES, d], 300 + self.seed, 0.35));
        out.push(vec![0.0; CLASSES]);
        out
    }

    /// Worst `‖I − N·X‖_max` of the in-graph `N⁻¹` over the blocks
    /// (0 for the transformer).
    fn ns_residual(&self, params: &[Vec<f64>]) -> f64 {
        if !self.spin() {
            return 0.0;
        }
        (0..self.layers)
            .map(|l| ns_residual(&params[1 + self.per_block() * l + 2], self.fibers, self.ns))
            .fold(0.0, f64::max)
    }
}

/// Values for every graph input, by input index: `set` where given,
/// zeros elsewhere.
fn inputs_of(g: &TensorGraph, set: &[(TensorId, Vec<f64>)]) -> Vec<Vec<f64>> {
    let mut out = Vec::new();
    for node in g.nodes() {
        if let Op::Input(k) = node.op {
            if out.len() <= k {
                out.resize(k + 1, Vec::new());
            }
            out[k] = vec![0.0; numel(&node.shape)];
        }
    }
    for (t, v) in set {
        let k = input_index(g, *t);
        assert_eq!(out[k].len(), v.len(), "input {k} length");
        out[k] = v.clone();
    }
    out
}

fn to_f32(v: &[Vec<f64>]) -> Vec<Vec<f32>> {
    v.iter()
        .map(|x| x.iter().map(|&y| y as f32).collect())
        .collect()
}

fn to_f64(v: &[f32]) -> Vec<f64> {
    v.iter().map(|&y| y as f64).collect()
}

/// Weights and constants of `lm` as input assignments.
fn weights_of(lm: &LmGraph, params: &[Vec<f64>]) -> Vec<(TensorId, Vec<f64>)> {
    assert_eq!(lm.params.len(), params.len(), "parameter count");
    let mut set: Vec<(TensorId, Vec<f64>)> = lm
        .params
        .iter()
        .copied()
        .zip(params.iter().cloned())
        .collect();
    set.extend(lm.consts.iter().cloned());
    set
}

fn cuda() -> Runtime {
    let rt = Runtime::cuda().expect("needs the CUDA backend (an NVIDIA GPU, --features cuda)");
    println!("backend: {:?} — {}", rt.kind(), rt.name());
    rt
}

fn compile(
    rt: &Runtime,
    g: &TensorGraph,
    outs: &[TensorId],
    barriers: &[TensorId],
    inputs: &[Vec<f64>],
) -> (Program, Vec<TensorId>) {
    let t0 = Instant::now();
    let (cg, couts) = compile_with_barriers(g, outs, barriers);
    let inputs = to_f32(inputs);
    let refs: Vec<&[f32]> = inputs.iter().map(|v| v.as_slice()).collect();
    // plain f32 kernels unless LM_NATIVE=1: the tensor-core tiles of `to_cuda`
    // multiply in half precision (errors near 1e-3 on the logits)
    let program = if std::env::var("LM_NATIVE").is_ok_and(|v| v == "1") {
        rt.lower(&cg, &couts)
    } else {
        cg.to_cuda_with(&couts, false)
    };
    let kernels = program.kernels.len();
    let prog = Program::new(rt, program, &refs);
    println!(
        "compiled: {kernels} kernels in {:.1}s",
        t0.elapsed().as_secs_f64()
    );
    (prog, couts)
}


// ─── tasks ──────────────────────────────────────────────────────────────────

struct Sample {
    tok: Vec<f32>,
    tgt: Vec<f32>,
    /// Loss weights, summing to 1.
    wt: Vec<f32>,
}

fn rnd(rng: &mut Rng, n: usize) -> usize {
    ((rng.next_u64() >> 33) % n as u64) as usize
}

/// One grid of `task`:
/// - `curl`: every site holds two Z4 link values (`a`: from the left, `b`:
///   from above); half of them 0; label of an interior site = the oriented sum
///   around the unit square whose lower-right corner it is, mod 4.
/// - `loop`: links are pure gauge (Z4 site gauges, half of them trivial) plus a few flux
///   defects; a rectangle of sites is marked; label of every marked site =
///   the net flux through the rectangle mod 4 (the holonomy of its boundary).
/// - `wloop`: the links of `curl`, the marked rectangle and label of `loop`.
/// - `conn`: walls, open cells and one source; label of an open cell =
///   connected to the source through open cells (4-neighbours).
/// - `texture`: noisy stripes of period 3 in one of four directions;
///   every site predicts the direction.
fn sample(task: &str, h: usize, w: usize, rng: &mut Rng) -> Sample {
    let t = h * w;
    let (mut tok, mut tgt, mut wt) = (vec![0.0f32; t], vec![0.0f32; t], vec![0.0f32; t]);
    let at = |y: usize, x: usize| y * w + x;
    match task {
        "curl" | "curld" | "loop" | "wloop" => {
            let mut a = vec![0i64; t];
            let mut b = vec![0i64; t];
            if task != "loop" {
                // half the links are trivial, so single links carry signal
                // (`curld`: uniform links, no single link carries any signal)
                let zero = if task == "curld" { 4 } else { 2 };
                for i in 0..t {
                    a[i] = if rnd(rng, zero) == 0 { 0 } else { 1 + rnd(rng, 3) as i64 };
                    b[i] = if rnd(rng, zero) == 0 { 0 } else { 1 + rnd(rng, 3) as i64 };
                }
            } else {
                // sparse gauge noise: half the sites keep the trivial gauge
                let hg: Vec<i64> = (0..t)
                    .map(|_| if rnd(rng, 2) == 0 { 0 } else { 1 + rnd(rng, 3) as i64 })
                    .collect();
                for y in 0..h {
                    for x in 0..w {
                        a[at(y, x)] = hg[at(y, x)] - if x > 0 { hg[at(y, x - 1)] } else { 0 };
                        b[at(y, x)] = hg[at(y, x)] - if y > 0 { hg[at(y - 1, x)] } else { 0 };
                    }
                }
                let n_def = ((h - 1) * (w - 1) / 4).max(1);
                for _ in 0..n_def {
                    let (py, px) = (1 + rnd(rng, h - 1), 1 + rnd(rng, w - 1));
                    let phi = 1 + rnd(rng, 3) as i64;
                    for y in py..h {
                        a[at(y, px)] += phi;
                    }
                }
            }
            let flux = |y: usize, x: usize| {
                (b[at(y, x)] + a[at(y - 1, x)] - b[at(y, x - 1)] - a[at(y, x)]).rem_euclid(4)
            };
            let mut mark = vec![0i64; t];
            if task == "curl" || task == "curld" {
                for y in 1..h {
                    for x in 1..w {
                        tgt[at(y, x)] = flux(y, x) as f32;
                        wt[at(y, x)] = 1.0;
                    }
                }
            } else {
                let (sy, sx) = (1 + rnd(rng, 3.min(h - 1)), 1 + rnd(rng, 3.min(w - 1)));
                let (y0, x0) = (1 + rnd(rng, h - sy), 1 + rnd(rng, w - sx));
                let mut total = 0;
                for y in y0..y0 + sy {
                    for x in x0..x0 + sx {
                        total += flux(y, x);
                        mark[at(y, x)] = 1;
                    }
                }
                for i in 0..t {
                    if mark[i] == 1 {
                        tgt[i] = total.rem_euclid(4) as f32;
                        wt[i] = 1.0;
                    }
                }
            }
            for i in 0..t {
                tok[i] = (16 * mark[i] + 4 * a[i].rem_euclid(4) + b[i].rem_euclid(4)) as f32;
            }
        }
        "conn" => {
            let mut wall: Vec<bool> = (0..t).map(|_| rnd(rng, 100) < 35).collect();
            let src = rnd(rng, t);
            wall[src] = false;
            let mut seen = vec![false; t];
            let mut stack = vec![src];
            seen[src] = true;
            while let Some(i) = stack.pop() {
                let (y, x) = (i / w, i % w);
                let mut go = |j: usize| {
                    if !wall[j] && !seen[j] {
                        seen[j] = true;
                        stack.push(j);
                    }
                };
                if y > 0 {
                    go(i - w);
                }
                if y + 1 < h {
                    go(i + w);
                }
                if x > 0 {
                    go(i - 1);
                }
                if x + 1 < w {
                    go(i + 1);
                }
            }
            for i in 0..t {
                tok[i] = if i == src { 2.0 } else { wall[i] as u8 as f32 };
                tgt[i] = seen[i] as u8 as f32;
                wt[i] = (!wall[i] && i != src) as u8 as f32;
            }
            if wt.iter().all(|v| *v == 0.0) {
                wt[src] = 1.0;
            }
        }
        "texture" => {
            let (c, phi) = (rnd(rng, 4), rnd(rng, 3));
            for y in 0..h {
                for x in 0..w {
                    let k = match c {
                        0 => y,
                        1 => x,
                        2 => x + y,
                        _ => x + 2 * y,
                    };
                    let on = k % 3 == phi;
                    let flip = rnd(rng, 100) < 30;
                    tok[at(y, x)] = (on != flip) as u8 as f32;
                    tgt[at(y, x)] = c as f32;
                    wt[at(y, x)] = 1.0;
                }
            }
        }
        _ => panic!("LM_TASK=curl|loop|wloop|conn|texture"),
    }
    let sum: f32 = wt.iter().sum();
    wt.iter_mut().for_each(|v| *v /= sum);
    Sample { tok, tgt, wt }
}

// ─── training ───────────────────────────────────────────────────────────────

/// Weighted accuracy of `n` fresh grids of side `side`, and the share of
/// the most common label (the constant predictor).
fn eval_acc(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    task: &str,
    side: usize,
    n: usize,
    seed: u64,
) -> (f64, f64) {
    let batch = 50.min(n);
    let t = side * side;
    let lm = lm_forward(&cfg.dims(batch, (side, side), cfg.passes, false));
    let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
    let (prog, couts) = compile(rt, &lm.graph, &[lm.logits], &lm.boundaries, &inputs);
    let tok = prog.input(input_index(&lm.graph, lm.tokens));
    let mut rng = Rng::new(seed);
    let (mut hit, mut total) = (0.0f64, 0.0f64);
    let mut freq = [0.0f64; CLASSES];
    for _ in 0..n / batch {
        let samples: Vec<Sample> = (0..batch).map(|_| sample(task, side, side, &mut rng)).collect();
        let x: Vec<f32> = samples.iter().flat_map(|s| s.tok.iter().copied()).collect();
        prog.write(rt, tok, &x);
        prog.run(rt);
        let logits = prog.read(rt, couts[0]);
        for (i, s) in samples.iter().enumerate() {
            for j in 0..t {
                let row = &logits[(i * t + j) * CLASSES..(i * t + j + 1) * CLASSES];
                let best = (0..CLASSES).fold(0, |m, c| if row[c] > row[m] { c } else { m });
                let wgt = s.wt[j] as f64;
                hit += wgt * (best == s.tgt[j] as usize) as u8 as f64;
                freq[s.tgt[j] as usize] += wgt;
                total += wgt;
            }
        }
    }
    (hit / total, freq.iter().cloned().fold(0.0, f64::max) / total)
}

fn train(cfg: &Cfg) {
    let task = std::env::var("LM_TASK").unwrap_or_else(|_| "curl".into());
    let side: usize = env_or("LM_GRID", 6);
    let big: usize = env_or("LM_BIG", 10);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 16);
    let lr: f64 = env_or("LM_LR", 0.003);
    let log: usize = env_or("LM_LOG", 500);
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let ctx = side * side;

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = cuda();
    let step = lm_train(&cfg.dims(batch, (side, side), cfg.passes, false), beta1, beta2, 1e-8);
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, wts, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, lm.wts),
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

    let mut rng = Rng::new(900 + cfg.seed);
    let t0 = Instant::now();
    let mut running = 0.0f64;
    let (mut x, mut y, mut wv) = (
        vec![0.0f32; batch * ctx],
        vec![0.0f32; batch * ctx],
        vec![0.0f32; batch * ctx],
    );
    let mut last_loss = f64::NAN;
    for s in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let lr_t = lr * (0.05 + 0.95 * cos);
        for b in 0..batch {
            let sm = sample(&task, side, side, &mut rng);
            x[b * ctx..(b + 1) * ctx].copy_from_slice(&sm.tok);
            y[b * ctx..(b + 1) * ctx].copy_from_slice(&sm.tgt);
            wv[b * ctx..(b + 1) * ctx].copy_from_slice(&sm.wt);
        }
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        prog.write(&rt, wts, &wv);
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
                "step {} train_loss {:.4} elapsed {:.0}s",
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
    let n_eval: usize = env_or("LM_EVAL", 500);
    let (acc, maj) = eval_acc(&rt, cfg, &params, &task, side, n_eval, 77);
    let (acc_big, maj_big) = eval_acc(&rt, cfg, &params, &task, big, n_eval, 78);
    // the learned curvature weights, if any
    let hol: f64 = if cfg.holo() {
        let per = cfg.per_block();
        (0..cfg.layers)
            .flat_map(|l| params[1 + per * l + per - 3..1 + per * l + per].iter())
            .flat_map(|p| p.iter())
            .map(|v| v * v)
            .sum::<f64>()
            .sqrt()
    } else {
        0.0
    };
    let row = format!(
        "{{\"model\": \"{}\", \"holo\": {}, \"task\": \"{task}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"params\": {n_params}, \"seed\": {}, \"lr\": {lr}, \"steps\": {steps}, \"train_loss\": {last_loss:.4}, \"acc\": {acc:.4}, \"majority\": {maj:.4}, \"acc_big\": {acc_big:.4}, \"majority_big\": {maj_big:.4}, \"hol_weight_norm\": {hol:.4}, \"steps_per_second\": {rate:.1}}}",
        cfg.model,
        cfg.holo_mode(),
        cfg.dim,
        cfg.layers,
        cfg.seed,
    );
    println!("{row}");
    std::fs::write(format!("{OUT}/run_{tag}_{}.json", cfg.seed), row + "\n").unwrap();
}

// ─── checks ─────────────────────────────────────────────────────────────────

/// A random orthogonal `n×n` matrix (Gram–Schmidt of a normal draw), row-major.
fn random_rotation(rng: &mut Rng, n: usize) -> Vec<f64> {
    let mut m: Vec<Vec<f64>> = (0..n).map(|_| (0..n).map(|_| rng.normal()).collect()).collect();
    for i in 0..n {
        for j in 0..i {
            let dot: f64 = (0..n).map(|k| m[i][k] * m[j][k]).sum();
            for k in 0..n {
                m[i][k] -= dot * m[j][k];
            }
        }
        let norm: f64 = m[i].iter().map(|v| v * v).sum::<f64>().sqrt();
        m[i].iter_mut().for_each(|v| *v /= norm);
    }
    m.concat()
}

fn matmul(a: &[f64], b: &[f64], n: usize) -> Vec<f64> {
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

fn transpose(a: &[f64], n: usize) -> Vec<f64> {
    (0..n * n).map(|i| a[(i % n) * n + i / n]).collect()
}

fn matvec(a: &[f64], v: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|i| (0..n).map(|j| a[i * n + j] * v[j]).sum()).collect()
}

/// Plaquette features under gauge transformations, and with flat links
/// (f64 interpreter).
fn gauge_check() {
    let (h, w, f, n) = (4usize, 5usize, 2usize, 6usize);
    let t = h * w;
    let mut g = TensorGraph::new();
    let r6 = g.input(&[1, h, w, f, n, n]);
    let d6 = g.input(&[1, h, w, f, n, n]);
    let psi = g.input(&[1, t, f, n]);
    let q6 = plaquette(&mut g, r6, d6, std::env::var("LM_OPEN").is_err());
    let (tau, qpsi, _) = plaquette_features(&mut g, q6, psi);
    let frames = grid_frames(&mut g, r6, d6);
    let outs = [q6, tau, qpsi, frames];
    let mut rng = Rng::new(5);
    let nn = n * n;
    let rots = |rng: &mut Rng| -> Vec<Vec<f64>> { (0..t * f).map(|_| random_rotation(rng, n)).collect() };
    let eye: Vec<f64> = (0..nn).map(|i| (i / n == i % n) as u8 as f64).collect();
    // links from site rotations: R = g(y,x)·R·g(y,x−1)ᵀ, D = g(y,x)·D·g(y−1,x)ᵀ
    let conj = |links: &[Vec<f64>], gs: &[Vec<f64>], down: bool| -> Vec<Vec<f64>> {
        (0..t * f)
            .map(|i| {
                let (site, fi) = (i / f, i % f);
                let (y, x) = (site / w, site % w);
                let prev = if down {
                    (y > 0).then(|| ((y - 1) * w + x) * f + fi)
                } else {
                    (x > 0).then(|| (y * w + x - 1) * f + fi)
                };
                let gp = prev.map_or(eye.clone(), |p| gs[p].clone());
                matmul(&matmul(&gs[i], &links[i], n), &transpose(&gp, n), n)
            })
            .collect()
    };
    let run = |r: &[Vec<f64>], d: &[Vec<f64>], p: &[f64]| g.eval(&[r.concat(), d.concat(), p.to_vec()], &outs);
    let maxdiff = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f64::max);
    let maxabs = |a: &[f64]| a.iter().map(|x| x.abs()).fold(0.0, f64::max);

    // 1. random (curved) links, random unit states
    let (r, d) = (rots(&mut rng), rots(&mut rng));
    let mut p: Vec<f64> = (0..t * f * n).map(|_| rng.normal()).collect();
    for c in p.chunks_mut(n) {
        let norm = c.iter().map(|v| v * v).sum::<f64>().sqrt();
        c.iter_mut().for_each(|v| *v /= norm);
    }
    let base = run(&r, &d, &p);
    println!("curved links: max |tau| {:.4}, max |Q psi| {:.4} (features are not trivially zero)", maxabs(&base[1]), maxabs(&base[2]));
    // 2. a random gauge transformation of states and links
    let gs = rots(&mut rng);
    let (r2, d2) = (conj(&r, &gs, false), conj(&d, &gs, true));
    let p2: Vec<f64> = (0..t * f).flat_map(|i| matvec(&gs[i], &p[i * n..(i + 1) * n], n)).collect();
    let moved = run(&r2, &d2, &p2);
    let gq: Vec<f64> = (0..t * f).flat_map(|i| matvec(&gs[i], &base[2][i * n..(i + 1) * n], n)).collect();
    let inv = |o: &[Vec<f64>], p: &[f64]| -> Vec<f64> {
        (0..t * f).map(|i| (0..n).map(|k| p[i * n + k] * o[2][i * n + k]).sum()).collect()
    };
    println!("gauge transformation: max |tau' - tau| = {:.3e}", maxdiff(&moved[1], &base[1]));
    println!("gauge transformation: max |psi'.Q'psi' - psi.Q psi| = {:.3e}", maxdiff(&inv(&moved, &p2), &inv(&base, &p)));
    println!("gauge transformation: max |Q'psi' - g Q psi| = {:.3e} (covariance)", maxdiff(&moved[2], &gq));
    println!("gauge transformation: max |Q' - Q| = {:.3e} (Q itself is NOT invariant, as expected)", maxdiff(&moved[0], &base[0]));
    // 3. flat (pure-gauge) links: holonomy = identity, frames = the gauge itself
    let hs = rots(&mut rng);
    let ident: Vec<Vec<f64>> = (0..t * f).map(|_| eye.clone()).collect();
    let (rf, df) = (conj(&ident, &hs, false), conj(&ident, &hs, true));
    let flat = run(&rf, &df, &p);
    println!("flat links: max |P - I| = {:.3e}, max |tau| = {:.3e}", maxabs(&flat[0]), maxabs(&flat[1]));
    println!("flat links: max |F(y,x) - h(y,x)| = {:.3e} (transport is a change of coordinates)", maxdiff(&flat[3], &hs.concat()));
}

/// Gradient of a tiny `spin2` + holonomy model: backward graph against
/// central differences of the f64 interpreter.
fn grad_check(cfg: &Cfg) {
    let side = 3usize;
    let batch = 2usize;
    let step = lm_train(&cfg.dims(batch, (side, side), cfg.passes, false), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let mut rng = Rng::new(11);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.1 * rng.normal();
    }
    let task = std::env::var("LM_TASK").unwrap_or_else(|_| "curl".into());
    let samples: Vec<Sample> = (0..batch).map(|_| sample(&task, side, side, &mut rng)).collect();
    let cat = |f: fn(&Sample) -> &Vec<f32>| -> Vec<f64> {
        samples.iter().flat_map(|s| f(s).iter().map(|v| *v as f64)).collect()
    };
    let build = |params: &[Vec<f64>]| {
        let mut set = weights_of(lm, params);
        set.push((lm.tokens, cat(|s| &s.tok)));
        set.push((lm.targets, cat(|s| &s.tgt)));
        set.push((lm.wts, cat(|s| &s.wt)));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        inputs_of(&lm.graph, &set)
    };
    let mut outs = vec![lm.loss];
    outs.extend(&step.grads);
    let got = lm.graph.eval(&build(&params), &outs);
    println!("loss {:.6}", got[0][0]);
    let eps = 1e-5;
    let mut worst = 0.0f64;
    for (k, p) in params.clone().iter().enumerate() {
        let mut num = 0.0;
        let mut den = 0.0;
        for _ in 0..3 {
            let i = rnd(&mut rng, p.len());
            let mut up = params.clone();
            up[k][i] += eps;
            let mut dn = params.clone();
            dn[k][i] -= eps;
            let fd = (lm.graph.eval(&build(&up), &[lm.loss])[0][0]
                - lm.graph.eval(&build(&dn), &[lm.loss])[0][0])
                / (2.0 * eps);
            num += (fd - got[1 + k][i]).powi(2);
            den += fd * fd;
        }
        let rel = (num / den.max(1e-30)).sqrt();
        worst = worst.max(rel);
        println!("  param {k:>2} (len {:>4}): finite-difference rel err {rel:.3e} (|fd| {:.3e})", p.len(), den.sqrt());
    }
    println!("worst rel err {worst:.3e}");
    if std::env::var("LM_NO_CUDA").is_ok() {
        return;
    }
    let rt = cuda();
    let inputs = build(&params);
    let (prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    prog.run(&rt);
    let cu: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(&rt, *o))).collect();
    let mut worst = 0.0f64;
    for k in 0..params.len() {
        let num: f64 = cu[1 + k].iter().zip(&got[1 + k]).map(|(a, b)| (a - b).powi(2)).sum::<f64>().sqrt();
        let den: f64 = got[1 + k].iter().map(|b| b * b).sum::<f64>().sqrt();
        worst = worst.max(num / den.max(1e-30));
    }
    println!("CUDA (f32) vs interpreter: loss {:.6} vs {:.6}; worst gradient rel err {worst:.3e}", cu[0][0], got[0][0]);
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("gauge") => gauge_check(),
        Some("gradcheck") => grad_check(&cfg),
        _ => train(&cfg),
    }
}
