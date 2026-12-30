//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `/tmp/opencode/threads/longctx/lmgpu_<tag>_<seed>.json`.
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
use ir::{input_index, lm_forward, lm_train, ns_residual, Arch, LmDims, LmGraph, SpinOpts};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

const VOCAB: usize = 128;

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
        self.model == "spin"
    }

    /// `LM_MODEL=frame`: the transformer with frames for positions.
    fn frame(&self) -> bool {
        self.model == "frame"
    }

    /// `LM_QK=1`: learned query/key maps in the SpinBlock.
    fn qk(&self) -> bool {
        self.spin() && env_or("LM_QK", 0) == 1
    }

    /// `LM_LENTEMP=1`, `LM_DECAY=1`, `LM_MUNORM=1`: see `ir::SpinOpts`.
    fn opts(&self, diag: bool) -> SpinOpts {
        SpinOpts {
            lentemp: env_or("LM_LENTEMP", 0) == 1,
            decay: env_or("LM_DECAY", 0) == 1,
            munorm: env_or("LM_MUNORM", 0) == 1,
            diag,
        }
    }

    /// `LM_ROPE_DECAY=1`: the recency term on the transformer, per head.
    fn rope_decay(&self) -> bool {
        !self.spin() && !self.frame() && env_or("LM_ROPE_DECAY", 0) == 1
    }

    /// Weights per block.
    fn per_block(&self) -> usize {
        if self.spin() {
            let o = self.opts(false);
            9 + 2 * self.qk() as usize + o.lentemp as usize + 2 * o.decay as usize
        } else {
            12 + 3 * self.frame() as usize + 2 * self.rope_decay() as usize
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

    fn dims(&self, batch: usize, seq: usize, passes: usize, per_window: bool) -> LmDims {
        self.dims_with(batch, seq, passes, per_window, false)
    }

    fn dims_with(
        &self,
        batch: usize,
        seq: usize,
        passes: usize,
        per_window: bool,
        diag: bool,
    ) -> LmDims {
        let arch = if self.spin() {
            Arch::Spin {
                fibers: self.fibers,
                passes,
                reflections: 4,
                ns_steps: self.ns,
                per_window,
                qk: self.qk(),
                opts: self.opts(diag),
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
                let o = self.opts(false);
                if o.lentemp {
                    out.push(vec![env_or("LM_LENTEMP_INIT", 0.0); self.fibers]);
                }
                if o.decay {
                    out.push(vec![0.0; d]);
                    // fiber k starts at LM_DECAY_INIT − LM_DECAY_SPREAD·k/(fibers − 1)
                    let (b0, spread) = (env_or("LM_DECAY_INIT", -4.0), env_or("LM_DECAY_SPREAD", 0.0));
                    let den = (self.fibers.max(2) - 1) as f64;
                    out.push((0..self.fibers).map(|k| b0 - spread * k as f64 / den).collect());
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
                if self.rope_decay() {
                    let heads: usize = env_or("LM_HEADS", 1);
                    out.push(vec![0.0; heads * d]);
                    out.push(vec![env_or("LM_DECAY_INIT", -4.0); heads]);
                }
            }
        }
        out.push(randn(&[VOCAB, d], 300 + self.seed, 0.35));
        out.push(vec![0.0; VOCAB]);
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

/// `spin_falsifier`'s `lm_window`.
fn lm_window(data: &[u8], rng: &mut Rng, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    let start = ((rng.next_u64() >> 20) as usize) % (data.len() - ctx - 1);
    let tok = |b: &u8| (*b).min(127) as f32;
    (
        data[start..start + ctx].iter().map(tok).collect(),
        data[start + 1..start + ctx + 1].iter().map(tok).collect(),
    )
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

// ─── parity against the CPU models ──────────────────────────────────────────

struct Dump {
    params: Vec<Vec<f64>>,
    batch: usize,
    ctx: usize,
    tokens: Vec<f64>,
    targets: Vec<f64>,
    logits: Vec<f64>,
    loss: f64,
    grads: Vec<Vec<f64>>,
}

fn read_dump(path: &str) -> Dump {
    let bytes = std::fs::read(path).expect("dump file");
    let v: Vec<f64> = bytes
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut at = 0;
    let mut take = |n: usize| {
        at += n;
        v[at - n..at].to_vec()
    };
    let n_params = take(1)[0] as usize;
    let params: Vec<Vec<f64>> = (0..n_params)
        .map(|_| {
            let n = take(1)[0] as usize;
            take(n)
        })
        .collect();
    let batch = take(1)[0] as usize;
    let ctx = take(1)[0] as usize;
    let tokens = take(batch * ctx);
    let targets = take(batch * ctx);
    let logits = take(batch * ctx * VOCAB);
    let loss = take(1)[0];
    let grads = (0..n_params)
        .map(|_| {
            let n = take(1)[0] as usize;
            take(n)
        })
        .collect();
    Dump {
        params,
        batch,
        ctx,
        tokens,
        targets,
        logits,
        loss,
        grads,
    }
}

fn max_abs_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f64::max)
}

/// `‖a − b‖₂ / ‖b‖₂` (absolute when `b` is zero).
fn rel_err(a: &[f64], b: &[f64]) -> f64 {
    let num: f64 = a
        .iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt();
    let den: f64 = b.iter().map(|y| y * y).sum::<f64>().sqrt();
    if den > 0.0 {
        num / den
    } else {
        num
    }
}

fn param_names(cfg: &Cfg) -> Vec<String> {
    let per: &[&str] = if cfg.spin() {
        &[
            "conn_u",
            "conn_v",
            "precession",
            "log_beta",
            "log_alpha",
            "catalyst_gate",
            "salience",
            "anchor",
            "mixer_normals",
        ]
    } else {
        &[
            "rms1", "wq", "wk", "wv", "wo", "rms2", "w_gate", "b_gate", "w_up", "b_up", "w_down",
            "b_down",
        ]
    };
    let mut names = vec!["embedding".to_string()];
    for l in 0..cfg.layers {
        names.extend(per.iter().map(|n| format!("L{l}.{n}")));
    }
    names.extend(["head_w".to_string(), "head_b".to_string()]);
    names
}

fn parity(cfg: &Cfg, path: &str) {
    let dump = read_dump(path);
    println!(
        "parity: model {} dim {} layers {} fibers {} passes {} batch {} ctx {}",
        cfg.model, cfg.dim, cfg.layers, cfg.fibers, cfg.passes, dump.batch, dump.ctx
    );
    // the initial weights built here are the CPU run's
    let perturb: f64 = env_or("LM_PERTURB", 0.05);
    let mut noise = Rng::new(4242);
    let mut init = cfg.init();
    for v in init.iter_mut().flatten() {
        *v += perturb * noise.normal();
    }
    assert_eq!(init.len(), dump.params.len(), "parameter count");
    let init_diff = init
        .iter()
        .zip(&dump.params)
        .map(|(a, b)| max_abs_diff(a, b))
        .fold(0.0, f64::max);
    println!("initial weights vs CPU constructors: max abs diff {init_diff:.2e}");
    println!(
        "N^-1 residual (Newton-Schulz, {} steps): {:.2e}",
        cfg.ns,
        cfg.ns_residual(&dump.params)
    );

    let (passes, per_window) = cfg.train_passes();
    let step = lm_train(
        &cfg.dims(dump.batch, dump.ctx, passes, per_window),
        0.9,
        0.999,
        1e-8,
    );
    let lm = &step.lm;
    let mut set = weights_of(lm, &dump.params);
    set.push((lm.tokens, dump.tokens.clone()));
    set.push((lm.targets, dump.targets.clone()));
    set.push((step.hyper, vec![1.0, 1.0, 0.0]));
    if let Some(count) = lm.pass_count {
        // every window stops after LM_PASSES of the graph's LM_RAND_PASSES passes
        println!("per-window stop: {} of {passes} passes", cfg.passes);
        set.push((count, vec![cfg.passes as f64; dump.batch]));
    }
    let inputs = inputs_of(&lm.graph, &set);
    let mut outs = vec![lm.loss, lm.logits];
    outs.extend(&step.grads);
    let names = param_names(cfg);
    let report = |which: &str, got: &[Vec<f64>]| {
        println!(
            "{which}: loss {:.12} vs CPU {:.12} (diff {:.2e}); logits max abs diff {:.3e}",
            got[0][0],
            dump.loss,
            (got[0][0] - dump.loss).abs(),
            max_abs_diff(&got[1], &dump.logits)
        );
        let mut worst = 0.0f64;
        for ((name, g), want) in names.iter().zip(&got[2..]).zip(&dump.grads) {
            let e = rel_err(g, want);
            worst = worst.max(e);
            let norm: f64 = want.iter().map(|y| y * y).sum::<f64>().sqrt();
            println!("  grad {name:<18} rel err {e:.3e}  (|g| {norm:.3e})");
        }
        println!("{which}: worst gradient rel err {worst:.3e}");
    };

    let t0 = Instant::now();
    let got = lm.graph.eval(&inputs, &outs);
    println!("interpreter: {:.1}s", t0.elapsed().as_secs_f64());
    report("interpreter (f64)", &got);

    if std::env::var("LM_NO_CUDA").is_ok() {
        return;
    }
    if std::env::var("LM_CHECK_COMPILED").is_ok() {
        let (cg, couts) = compile_with_barriers(&lm.graph, &outs, &lm.boundaries);
        report(
            "interpreter (f64), compiled graph",
            &cg.eval(&inputs, &couts),
        );
    }
    let rt = cuda();
    let (prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    prog.run(&rt);
    let got: Vec<Vec<f64>> = couts.iter().map(|o| to_f64(&prog.read(&rt, *o))).collect();
    report("CUDA (f32)", &got);
}

/// Finite-difference check of the training graph's gradients in the f64
/// interpreter, on a tiny configuration with perturbed weights.
fn fd_check(cfg: &Cfg) {
    let (batch, ctx) = (2usize, 6usize);
    let mut noise = Rng::new(4242);
    let mut params = cfg.init();
    for v in params.iter_mut().flatten() {
        *v += 0.05 * noise.normal();
    }
    let step = lm_train(&cfg.dims(batch, ctx, cfg.passes, false), 0.9, 0.999, 1e-8);
    let lm = &step.lm;
    let tokens: Vec<f64> = (0..batch * ctx).map(|_| ((noise.next_u64() >> 33) % 128) as f64).collect();
    let targets: Vec<f64> = (0..batch * ctx).map(|_| ((noise.next_u64() >> 33) % 128) as f64).collect();
    let loss_at = |params: &[Vec<f64>], outs: &[TensorId]| {
        let mut set = weights_of(lm, params);
        set.push((lm.tokens, tokens.clone()));
        set.push((lm.targets, targets.clone()));
        set.push((step.hyper, vec![1.0, 1.0, 0.0]));
        lm.graph.eval(&inputs_of(&lm.graph, &set), outs)
    };
    let mut outs = vec![lm.loss];
    outs.extend(&step.grads);
    let got = loss_at(&params, &outs);
    println!("fd: {} weights, loss {:.6}", params.len(), got[0][0]);
    let mut worst = 0.0f64;
    for k in 0..params.len() {
        let mut err = 0.0f64;
        let mut scale = 0.0f64;
        for _ in 0..3 {
            let i = ((noise.next_u64() >> 33) as usize) % params[k].len();
            let h = 1e-5;
            let mut p = params.clone();
            p[k][i] += h;
            let up = loss_at(&p, &[lm.loss])[0][0];
            p[k][i] -= 2.0 * h;
            let dn = loss_at(&p, &[lm.loss])[0][0];
            let fd = (up - dn) / (2.0 * h);
            err = err.max((fd - got[1 + k][i]).abs());
            scale = scale.max(fd.abs());
        }
        println!("  weight {k:>2} (len {:>5}): max |fd − grad| {err:.2e}  (|fd| up to {scale:.2e})", params[k].len());
        worst = worst.max(err / scale.max(1e-3));
    }
    println!("fd: worst relative error {worst:.2e}");
}

// ─── training ───────────────────────────────────────────────────────────────

/// Mean negative log-likelihood (nats) per position of each window, from
/// a forward program of batch `batch`.
fn eval_windows(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    windows: &[(Vec<f32>, Vec<f32>)],
    passes: usize,
    batch: usize,
) -> Vec<Vec<f32>> {
    eval_windows_ov(rt, cfg, params, windows, passes, batch, &Ov::default(), &mut None)
}

/// Test-time interventions on the constant tables.
#[derive(Default, Clone)]
struct Ov {
    /// Attention restricted to the last `band` keys (0 = all).
    band: usize,
    /// Score scale of query `i` times `1 + ts_c·max(0, ln((i+1)/ts_from))`.
    ts_c: f64,
    ts_from: usize,
}

/// Bucket means over positions of the diagnostics, filled when asked for.
type Diag = Option<Vec<(String, Vec<f64>)>>;

const EDGES: [usize; 9] = [0, 16, 32, 64, 128, 256, 512, 1024, 2048];

/// Mean of `per_pos` over each bucket `[EDGES[k], EDGES[k+1])` below `len`.
fn buckets(per_pos: &[f64]) -> Vec<(usize, usize, f64)> {
    EDGES
        .windows(2)
        .filter(|e| e[0] < per_pos.len())
        .map(|e| {
            let hi = e[1].min(per_pos.len());
            (e[0], hi, per_pos[e[0]..hi].iter().sum::<f64>() / (hi - e[0]) as f64)
        })
        .collect()
}

fn eval_windows_ov(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    windows: &[(Vec<f32>, Vec<f32>)],
    passes: usize,
    batch: usize,
    ov: &Ov,
    diag: &mut Diag,
) -> Vec<Vec<f32>> {
    let seq = windows[0].0.len();
    // LM_SCORE=train: score with the training program (forward + backward + Adam
    // at learning rate 0) instead of the forward-only program.
    let dims = cfg.dims_with(batch, seq, passes, false, diag.is_some());
    let step = std::env::var("LM_SCORE")
        .is_ok_and(|v| v == "train")
        .then(|| lm_train(&dims, 0.9, 0.999, 1e-8));
    let lm_owned;
    let lm: &LmGraph = match &step {
        Some(s) => &s.lm,
        None => {
            lm_owned = lm_forward(&dims);
            &lm_owned
        }
    };
    let mut set = weights_of(lm, params);
    if let Some(s) = &step {
        set.push((s.hyper, vec![1.0, 1.0, 0.0]));
    }
    for (id, v) in set.iter_mut() {
        if *id == lm.mask && ov.band > 0 {
            for (k, x) in v.iter_mut().enumerate() {
                let (i, j) = (k / seq, k % seq);
                *x = if j <= i && i - j < ov.band { 0.0 } else { -1e9 };
            }
        }
        if *id == lm.tscale && ov.ts_c != 0.0 {
            for (i, x) in v.iter_mut().enumerate() {
                *x = 1.0 + ov.ts_c * ((i as f64 + 1.0) / ov.ts_from as f64).ln().max(0.0);
            }
        }
    }
    let inputs = inputs_of(&lm.graph, &set);
    let mut outs = vec![lm.nll];
    if diag.is_some() {
        outs.extend(lm.diag.iter().map(|(_, t)| *t));
    }
    if let Some(s) = &step {
        outs.extend(s.outputs());
    }
    let (prog, couts) = compile(rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    // per diagnostic: sum over windows of the per-position value
    let mut acc: Vec<Vec<f64>> = vec![vec![0.0; seq]; lm.diag.len()];
    let mut seen = 0usize;
    let (tok, tgt) = (
        prog.input(input_index(&lm.graph, lm.tokens)),
        prog.input(input_index(&lm.graph, lm.targets)),
    );
    let mut out = Vec::new();
    for chunk in windows.chunks(batch) {
        let mut x = vec![0.0f32; batch * seq];
        let mut y = vec![0.0f32; batch * seq];
        for (i, (wx, wy)) in chunk.iter().enumerate() {
            x[i * seq..(i + 1) * seq].copy_from_slice(wx);
            y[i * seq..(i + 1) * seq].copy_from_slice(wy);
        }
        prog.write(rt, tok, &x);
        prog.write(rt, tgt, &y);
        prog.run(rt);
        let nll = prog.read(rt, couts[0]);
        // LM_CHECK_EVAL=1: the first batch again through the f64 interpreter of the
        // uncompiled graph
        if out.is_empty() && std::env::var("LM_CHECK_EVAL").is_ok_and(|v| v == "1") {
            let mut ins = inputs.clone();
            ins[input_index(&lm.graph, lm.tokens)] = to_f64(&x);
            ins[input_index(&lm.graph, lm.targets)] = to_f64(&y);
            let want = lm.graph.eval(&ins, &[lm.nll]).remove(0);
            let n = chunk.len() * seq;
            let got: f64 = nll[..n].iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let exact: f64 = want[..n].iter().sum::<f64>() / n as f64;
            let worst = nll[..n]
                .iter()
                .zip(&want[..n])
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(0.0, f64::max);
            println!(
                "eval check seq {seq} band {}: cuda {:.4} bpc, interpreter {:.4} bpc, worst per-position diff {:.3e} nats",
                ov.band,
                got / std::f64::consts::LN_2,
                exact / std::f64::consts::LN_2,
                worst
            );
        }
        out.extend(nll.chunks(seq).take(chunk.len()).map(|r| r.to_vec()));
        if diag.is_some() && chunk.len() == batch {
            seen += 1;
            let f = cfg.fibers;
            for (k, (name, _)) in lm.diag.iter().enumerate() {
                let v = prog.read(rt, couts[1 + k]);
                if name.ends_with("frames") {
                    // worst |FᵀF − I| entry at each position: [b, t, f, n, n]
                    let n = cfg.dim / f;
                    for (i, m) in v.chunks(n * n).enumerate() {
                        let t = (i / f) % seq;
                        let mut worst = 0.0f64;
                        for a in 0..n {
                            for c in 0..n {
                                let dot: f64 =
                                    (0..n).map(|r| m[r * n + a] as f64 * m[r * n + c] as f64).sum();
                                worst = worst.max((dot - (a == c) as u8 as f64).abs());
                            }
                        }
                        acc[k][t] = acc[k][t].max(worst);
                    }
                } else {
                    // [b, f, t]: mean over windows and fibers
                    for (i, x) in v.iter().enumerate() {
                        acc[k][i % seq] += *x as f64 / (batch * f) as f64;
                    }
                }
            }
        }
    }
    if let Some(d) = diag {
        for (k, (name, _)) in lm.diag.iter().enumerate() {
            let per_pos: Vec<f64> = if name.ends_with("frames") {
                acc[k].clone()
            } else {
                acc[k].iter().map(|x| x / seen.max(1) as f64).collect()
            };
            d.push((name.clone(), per_pos));
        }
    }
    out
}

fn write_params(path: &str, params: &[Vec<f64>]) {
    let mut bytes = (params.len() as f64).to_le_bytes().to_vec();
    for p in params {
        bytes.extend((p.len() as f64).to_le_bytes());
        bytes.extend(p.iter().flat_map(|v| v.to_le_bytes()));
    }
    std::fs::write(path, bytes).unwrap();
}

fn read_params(path: &str) -> Vec<Vec<f64>> {
    let bytes = std::fs::read(path).expect("params file");
    let v: Vec<f64> = bytes
        .chunks(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let mut at = 1;
    (0..v[0] as usize)
        .map(|_| {
            let n = v[at] as usize;
            at += 1 + n;
            v[at - n..at].to_vec()
        })
        .collect()
}

/// Long-window metrics (bits per character), appended to `cols`:
/// per-position-bucket loss on windows of each `LM_LONG` length with all the
/// context (`full`), with attention banded to the last `ctx` keys (`band`),
/// with a sliding window of exactly `ctx` bytes (`slide`, every 4th
/// position), and the SpinBlock's attention diagnostics.
fn long_eval(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    val: &[u8],
    ctx: usize,
    cols: &mut Vec<(String, f64)>,
) {
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let per_pos = |nll: &[Vec<f32>]| -> Vec<f64> {
        let len = nll[0].len();
        (0..len)
            .map(|t| bits(nll.iter().map(|r| r[t] as f64).sum::<f64>() / nll.len() as f64))
            .collect()
    };
    let lens: Vec<usize> = std::env::var("LM_LONG")
        .unwrap_or_else(|_| "512,2048".into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    let ts: Vec<f64> = std::env::var("LM_TS_C")
        .unwrap_or_default()
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    for &len in &lens {
        let (n, batch) = if len <= 512 { (64, 8) } else { (env_or("LM_LONG_N", 12), 1) };
        let mut rng = Rng::new(78);
        let wins: Vec<_> = (0..n).map(|_| lm_window(val, &mut rng, len)).collect();
        let mut push = |name: &str, pp: &[f64]| {
            let tail = &pp[ctx.min(len - 1)..];
            let beyond = tail.iter().sum::<f64>() / tail.len() as f64;
            cols.push((format!("{name}{len}_beyond"), beyond));
            let b = buckets(pp);
            let row: Vec<String> = b.iter().map(|(lo, hi, v)| format!("{lo}-{hi}: {v:.3}")).collect();
            println!("{name}{len}: beyond {beyond:.3} | {}", row.join("  "));
            for (lo, hi, v) in b {
                cols.push((format!("{name}{len}_{lo}_{hi}"), v));
            }
        };
        let run = |ov: &Ov, diag: &mut Diag| {
            eval_windows_ov(rt, cfg, params, &wins, cfg.passes, batch, ov, diag)
        };
        let full = run(&Ov::default(), &mut None);
        let full_pp = per_pos(&full);
        push("full", &full_pp);
        if std::env::var("LM_NO_BAND").is_err() {
            let band = run(&Ov { band: ctx, ..Ov::default() }, &mut None);
            push("band", &per_pos(&band));
        }
        if cfg.spin() {
            for &c in &ts {
                let o = Ov { ts_c: c, ts_from: ctx, ..Ov::default() };
                push(&format!("ts{c}_"), &per_pos(&run(&o, &mut None)));
            }
        }
        if len <= 512 {
            // sliding window: every 4th position from ctx−1 on, with exactly ctx bytes in view
            let mut sw = Vec::new();
            let mut full_sum = 0.0;
            let mut pos = Vec::new();
            for (w, (x, y)) in wins.iter().enumerate() {
                for p in (ctx - 1..len).step_by(4) {
                    sw.push((x[p + 1 - ctx..=p].to_vec(), y[p + 1 - ctx..=p].to_vec()));
                    full_sum += full[w][p] as f64;
                    pos.push(p);
                }
            }
            let nll = eval_windows(rt, cfg, params, &sw, cfg.passes, (16384 / ctx).max(8));
            let slide = bits(nll.iter().map(|r| r[ctx - 1] as f64).sum::<f64>() / sw.len() as f64);
            let same = bits(full_sum / sw.len() as f64);
            println!("slide{len}: sliding {ctx}-byte window {slide:.3} | full context at the same positions {same:.3}");
            cols.push((format!("slide{len}"), slide));
            cols.push((format!("full{len}_at_slide"), same));
            // sliding loss by bucket of position
            let mut pp = vec![(0.0, 0usize); len];
            for (r, &p) in nll.iter().zip(&pos) {
                pp[p].0 += r[ctx - 1] as f64;
                pp[p].1 += 1;
            }
            for e in EDGES.windows(2).filter(|e| e[1] > ctx && e[0] < len) {
                let (s, c) = pp[e[0]..e[1].min(len)]
                    .iter()
                    .fold((0.0, 0), |a, x| (a.0 + x.0, a.1 + x.1));
                if c > 0 {
                    cols.push((format!("slide{len}_{}_{}", e[0], e[1].min(len)), bits(s / c as f64)));
                }
            }
            if cfg.spin() && env_or("LM_DIAG", 0) == 1 {
                let mut d: Diag = Some(Vec::new());
                let short: Vec<_> = wins[..16].to_vec();
                eval_windows_ov(rt, cfg, params, &short, cfg.passes, 4, &Ov::default(), &mut d);
                for (name, pp) in d.unwrap() {
                    let b = buckets(&pp);
                    let row: Vec<String> =
                        b.iter().map(|(lo, hi, v)| format!("{lo}-{hi}: {v:.3e}")).collect();
                    println!("diag {name}: {}", row.join("  "));
                    for (lo, hi, v) in b {
                        let (nm, v) = if name.ends_with("frames") {
                            (format!("{name}_orth_x1e6"), v * 1e6)
                        } else {
                            (name.clone(), v)
                        };
                        cols.push((format!("diag_{nm}_{lo}_{hi}"), v));
                    }
                }
            }
        }
    }
}

fn eval_only(cfg: &Cfg, path: &str) {
    let corpus = std::fs::read(
        std::env::var("LM_CORPUS").unwrap_or_else(|_| "/tmp/opencode/lm_corpus.txt".into()),
    )
    .unwrap();
    let val = &corpus[corpus.len() * 9 / 10..];
    let params = read_params(path);
    let rt = cuda();
    let mut cols = Vec::new();
    let ctx: usize = env_or("LM_CTX", 64);
    let mut rng = Rng::new(77);
    let short: Vec<_> = (0..300).map(|_| lm_window(val, &mut rng, ctx)).collect();
    let nll = eval_windows(&rt, cfg, &params, &short, cfg.passes, 50);
    let v = nll.iter().flatten().map(|&x| x as f64).sum::<f64>() / (300 * ctx) as f64;
    println!("val_bpc {:.4}", v / std::f64::consts::LN_2);
    cols.push(("val_bpc".to_string(), v / std::f64::consts::LN_2));
    long_eval(&rt, cfg, &params, val, ctx, &mut cols);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let body: Vec<String> = cols.iter().map(|(k, v)| format!("\"{k}\": {v:.4}")).collect();
    std::fs::write(
        format!("/tmp/opencode/threads/longctx/eval_{tag}_{}.json", cfg.seed),
        format!("{{{}}}\n", body.join(", ")),
    )
    .unwrap();
}

fn train(cfg: &Cfg) {
    let corpus = std::fs::read(
        std::env::var("LM_CORPUS").unwrap_or_else(|_| "/tmp/opencode/lm_corpus.txt".into()),
    )
    .unwrap();
    let split = corpus.len() * 9 / 10;
    let (train, val) = corpus.split_at(split);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let lr: f64 = env_or("LM_LR", 0.003);
    let log: usize = env_or("LM_LOG", 200);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = cuda();
    let (passes, per_window) = cfg.train_passes();
    let step = lm_train(
        &cfg.dims(batch, ctx, passes, per_window),
        beta1,
        beta2,
        1e-8,
    );
    let lm = &step.lm;
    let outs = step.outputs();
    let inputs = inputs_of(&lm.graph, &weights_of(lm, &init));
    let (mut prog, couts) = compile(&rt, &lm.graph, &outs, &lm.boundaries, &inputs);
    let input = |p: &Program, t: TensorId| p.input(input_index(&lm.graph, t));
    let (tok, tgt, hyper) = (
        input(&prog, lm.tokens),
        input(&prog, lm.targets),
        input(&prog, step.hyper),
    );
    let count = lm.pass_count.map(|t| input(&prog, t));
    // each updated tensor and the input it replaces: [p, m, v] per weight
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
    let (mut x, mut y) = (vec![0.0f32; batch * ctx], vec![0.0f32; batch * ctx]);
    let mut stop = vec![0.0f32; batch];
    for s in 0..steps {
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let lr_t = lr * (0.05 + 0.95 * cos);
        for b in 0..batch {
            let (wx, wy) = lm_window(train, &mut rng, ctx);
            // the CPU run draws one number per sample (its pass count, if random)
            let r = rng.next_u64() >> 33;
            stop[b] = (1 + r % passes.max(1) as u64) as f32;
            x[b * ctx..(b + 1) * ctx].copy_from_slice(&wx);
            y[b * ctx..(b + 1) * ctx].copy_from_slice(&wy);
        }
        prog.write(&rt, tok, &x);
        prog.write(&rt, tgt, &y);
        if let Some(count) = count {
            prog.write(&rt, count, &stop);
        }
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
            println!(
                "step {} train_bpc {:.3} elapsed {:.0}s",
                s + 1,
                running / log as f64 / std::f64::consts::LN_2,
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
    write_params(
        &format!("/tmp/opencode/threads/longctx/params_{tag}_{}.bin", cfg.seed),
        &params,
    );
    let residual = cfg.ns_residual(&params);
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let mean = |r: &[f32]| r.iter().map(|&v| v as f64).sum::<f64>() / r.len() as f64;
    let windows = |seed: u64, n: usize, len: usize| -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut rng = Rng::new(seed);
        (0..n).map(|_| lm_window(val, &mut rng, len)).collect()
    };
    let mut cols = vec![("train_seconds".to_string(), train_seconds)];
    // Held-out loss at the trained length.
    let n_eval: usize = env_or("LM_EVAL", 300);
    let short = windows(77, n_eval, ctx);
    let nll = eval_windows(&rt, cfg, &params, &short, cfg.passes, 50.min(n_eval));
    cols.push((
        "val_bpc".into(),
        bits(nll.iter().map(|r| mean(r)).sum::<f64>() / n_eval as f64),
    ));
    // Held-out loss on windows 8x the trained length, split by position.
    let n_long = n_eval / 10;
    if n_long > 0 {
        let nll = eval_windows(
            &rt,
            cfg,
            &params,
            &windows(78, n_long, 8 * ctx),
            cfg.passes,
            6.min(n_long),
        );
        let head = nll.iter().map(|r| mean(&r[..ctx])).sum::<f64>() / n_long as f64;
        let tail = nll.iter().map(|r| mean(&r[ctx..])).sum::<f64>() / n_long as f64;
        cols.push(("long_first_ctx_bpc".into(), bits(head)));
        cols.push(("long_beyond_ctx_bpc".into(), bits(tail)));
    }
    if cfg.spin() {
        // Gate (c): more passes at test time than in training.
        for mult in [2usize, 4] {
            let nll = eval_windows(
                &rt,
                cfg,
                &params,
                &windows(77, 100, ctx),
                cfg.passes * mult,
                50,
            );
            cols.push((
                format!("val_bpc_passes_x{mult}"),
                bits(nll.iter().map(|r| mean(r)).sum::<f64>() / 100.0),
            ));
        }
    }
    if std::env::var("LM_NO_LONG").is_err() {
        long_eval(&rt, cfg, &params, val, ctx, &mut cols);
    }
    cols.push(("steps_per_second".into(), rate));
    cols.push(("ns_residual".into(), residual));
    let cols_s: Vec<String> = cols
        .iter()
        .map(|(k, v)| {
            if k == "ns_residual" {
                format!("\"{k}\": {v:.3e}")
            } else {
                format!("\"{k}\": {v:.4}")
            }
        })
        .collect();
    let row = format!(
        "{{\"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"params\": {n_params}, \"seed\": {}, {}}}",
        cfg.model,
        cfg.dim,
        cfg.layers,
        cfg.seed,
        cols_s.join(", ")
    );
    println!("{row}");
    std::fs::write(
        format!("/tmp/opencode/threads/longctx/lmgpu_{tag}_{}.json", cfg.seed),
        row + "\n",
    )
    .unwrap();
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "fd") {
        return fd_check(&cfg);
    }
    if let Some(i) = args.iter().position(|a| a == "eval") {
        return eval_only(&cfg, args.get(i + 1).expect("eval <params file>"));
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
