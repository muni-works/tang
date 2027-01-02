//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `/tmp/opencode/threads2/rates/lmgpu_<tag>_<seed>.json`.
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
use ir::{input_index, lm_forward, lm_train, ns_residual, spin_extras, Arch, Init, LmDims, LmGraph, LmTrain, SpinOpts};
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

    /// `LM_FF` (0|1 rotation|2 additive) `LM_FF_HIDDEN` `LM_VMAP` `LM_AHEADS`
    /// `LM_UNTIE` (bits) `LM_BORN` (0|1|2): see `SpinOpts`.
    fn opts(&self) -> SpinOpts {
        // LM_RATES=lo,hi: per-fiber gain of the frame turn, geometric from lo to hi
        let rates: Option<(f64, f64)> = std::env::var("LM_RATES").ok().and_then(|v| {
            let mut it = v.split(',').filter_map(|x| x.parse::<f64>().ok());
            Some((it.next()?, it.next()?))
        });
        SpinOpts {
            ff: env_or("LM_FF", 0),
            ff_hidden: env_or("LM_FF_HIDDEN", 24),
            vmap: env_or("LM_VMAP", 0) == 1,
            heads: env_or("LM_AHEADS", 1),
            untie: env_or("LM_UNTIE", 0),
            born: env_or("LM_BORN", 0),
            nogate: env_or("LM_NOGATE", 0) == 1,
            connf: env_or("LM_CONNF", 0) == 1,
            decay: env_or("LM_DECAY", 0) == 1,
            decay_init: env_or("LM_DECAY_INIT", -4.0),
            decay_spread: env_or("LM_DECAY_SPREAD", 0.0),
            rates: rates.is_some(),
            rate_lo: rates.map_or(0.0, |r| r.0.ln()),
            rate_hi: rates.map_or(0.0, |r| r.1.ln()),
            rates_fixed: env_or("LM_RATES_FIXED", 0) == 1,
            lentemp: env_or("LM_LENTEMP", 0) == 1,
            lentemp_init: env_or("LM_LENTEMP_INIT", 0.0),
        }
    }

    /// `LM_ROPE_DECAY=1`: the recency term on the transformer, per head.
    fn rope_decay(&self) -> bool {
        !self.spin() && !self.frame() && env_or("LM_ROPE_DECAY", 0) == 1
    }

    /// `LM_REFL`: Householder reflections of the mixer.
    fn reflections(&self) -> usize {
        env_or("LM_REFL", 4)
    }

    fn extras(&self) -> Vec<(Vec<usize>, Init)> {
        let (passes, _) = self.train_passes();
        spin_extras(&self.opts(), self.dim, self.fibers, passes, self.reflections())
    }

    /// Weights per block.
    fn per_block(&self) -> usize {
        if self.spin() {
            9 + 2 * self.qk() as usize + self.extras().len() - self.opts().nogate as usize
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
        let arch = if self.spin() {
            Arch::Spin {
                fibers: self.fibers,
                passes,
                reflections: self.reflections(),
                ns_steps: self.ns,
                per_window,
                qk: self.qk(),
                opts: self.opts(),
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
            rope_decay: self.rope_decay(),
            weighted: false,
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
                let block = SpinBlock::<f64>::new(d, self.fibers, self.reflections(), 4, false, seed);
                let base: Vec<Vec<f64>> =
                    block.parameters().iter().map(|p| p.data.data().to_vec()).collect();
                let o = self.opts();
                let (f, n) = (self.fibers, d / self.fibers);
                for (i, w) in base.iter().enumerate() {
                    if i == 5 && o.nogate {
                        continue;
                    }
                    if i < 2 && o.connf {
                        // same per-coordinate size of u, v as the full maps
                        out.push(randn(&[f, n, n], seed + i as u64, 0.25 / (d as f64).sqrt()));
                        continue;
                    }
                    out.push(w.clone());
                }
                if self.qk() {
                    let n = d / self.fibers;
                    let eye: Vec<f64> = (0..self.fibers * n * n)
                        .map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 })
                        .collect();
                    out.extend([eye.clone(), eye]);
                }
                for (shape, init) in self.extras() {
                    let len: usize = shape.iter().product();
                    out.push(match init {
                        Init::Zero => vec![0.0; len],
                        Init::Const(c) => vec![c; len],
                        Init::Lin(a, b) => {
                            let f = shape[0];
                            let den = (f.max(2) - 1) as f64;
                            (0..len).map(|i| a + (b - a) * (i / (len / f)) as f64 / den).collect()
                        }
                        Init::Eye => {
                            let n = shape[shape.len() - 1];
                            (0..len)
                                .map(|i| if (i / n) % n == i % n { 1.0 } else { 0.0 })
                                .collect()
                        }
                        Init::Randn(scale, off) => randn(&shape, seed + off, scale),
                        Init::Copy(i) => base[i].clone(),
                        Init::Groups => {
                            let (h, n) = (shape[1], shape[2]);
                            (0..len)
                                .map(|i| {
                                    let (head, k) = ((i / n) % h, i % n);
                                    if k * h / n == head {
                                        1.5
                                    } else {
                                        0.5
                                    }
                                })
                                .collect()
                        }
                    });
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
                    let (b0, spread) = (env_or("LM_DECAY_INIT", -4.0), env_or("LM_DECAY_SPREAD", 0.0));
                    let den = (heads.max(2) - 1) as f64;
                    out.push((0..heads).map(|k| b0 - spread * k as f64 / den).collect());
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
    exact: usize,
) -> (Vec<Vec<f32>>, Option<(f64, f64)>) {
    let seq = windows[0].0.len();
    let lm = lm_forward(&cfg.dims(batch, seq, passes, false));
    let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
    let (prog, couts) = compile(rt, &lm.graph, &[lm.nll], &lm.boundaries, &inputs);
    let (tok, tgt) = (
        prog.input(input_index(&lm.graph, lm.tokens)),
        prog.input(input_index(&lm.graph, lm.targets)),
    );
    let mut out = Vec::new();
    // the first `exact` windows again through the f64 interpreter of the
    // uncompiled graph: (mean nll in nats, worst per-position |cuda − exact|)
    let (mut ex_sum, mut ex_n, mut ex_worst) = (0.0f64, 0usize, 0.0f64);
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
        if out.len() < exact {
            let mut ins = inputs.clone();
            ins[input_index(&lm.graph, lm.tokens)] = to_f64(&x);
            ins[input_index(&lm.graph, lm.targets)] = to_f64(&y);
            let want = lm.graph.eval(&ins, &[lm.nll]).remove(0);
            let n = chunk.len() * seq;
            ex_sum += want[..n].iter().sum::<f64>();
            ex_n += n;
            ex_worst = nll[..n]
                .iter()
                .zip(&want[..n])
                .map(|(a, b)| (*a as f64 - b).abs())
                .fold(ex_worst, f64::max);
        }
        out.extend(nll.chunks(seq).take(chunk.len()).map(|r| r.to_vec()));
    }
    (out, (ex_n > 0).then(|| (ex_sum / ex_n as f64, ex_worst)))
}

const OUT: &str = "/tmp/opencode/threads2/rates";

/// `LM_TASK=recall`: a window starts with one binding token per key
/// (`key·16 + value`, ids 0..64, keys in random order), then uniform noise
/// letters; a query token (`64 + key`) must be answered with `68 + value`.
/// Only query positions carry loss. Chance is 4 bits; a model that sees only
/// the bytes after the bindings cannot do better.
const RK: usize = 4;
const RV: usize = 16;

fn recall_window(rng: &mut Rng, len: usize, train: bool) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let r = |rng: &mut Rng, n: usize| ((rng.next_u64() >> 33) as usize) % n;
    let mut x: Vec<f32> = (0..len).map(|_| (97 + r(rng, 26)) as f32).collect();
    let mut keys: Vec<usize> = (0..RK).collect();
    for i in (1..RK).rev() {
        let j = r(rng, i + 1);
        keys.swap(i, j);
    }
    let mut val = [0usize; RK];
    for (p, &k) in keys.iter().enumerate() {
        val[k] = r(rng, RV);
        x[p] = (k * RV + val[k]) as f32;
    }
    let mut y: Vec<f32> = x[1..].to_vec();
    y.push(97.0);
    let mut w = vec![0.0f32; len];
    let nq = if train { 1 + r(rng, 4) } else { 1 };
    for _ in 0..nq {
        let p = if train { RK + 4 + r(rng, len - RK - 4) } else { len - 1 };
        let k = r(rng, RK);
        x[p] = (64 + k) as f32;
        y[p] = (68 + val[k]) as f32;
        w[p] = 1.0;
        y[p - 1] = x[p];
    }
    (x, y, w)
}

fn recall_task() -> bool {
    std::env::var("LM_TASK").is_ok_and(|v| v == "recall")
}

/// One compiled training program (a window length and batch).
struct Tr {
    step: LmTrain,
    prog: Program,
    couts: Vec<TensorId>,
    batch: usize,
    ctx: usize,
}

impl Tr {
    fn inp(&self, t: TensorId) -> TensorId {
        self.prog.input(input_index(&self.step.lm.graph, t))
    }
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

const EDGES: [usize; 9] = [0, 16, 32, 64, 128, 256, 512, 1024, 2048];

fn bits(v: f64) -> f64 {
    v / std::f64::consts::LN_2
}

/// Long-window metrics in bits per character: loss by position bucket with all
/// the context (`full<len>_lo_hi`), and for each `LM_SLIDES` window length W the
/// same model restricted to the last W bytes at sampled positions
/// (`slide<W>_<len>_lo_hi`), the full-context loss at exactly those positions
/// (`fullat<W>_<len>_lo_hi`), and `gain<W>_<len>` = full − sliding over the
/// positions from 256 on (negative = long context helps), with the standard
/// error over windows.
fn long_eval(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], val: &[u8], cols: &mut Vec<(String, f64)>) {
    let lens: Vec<usize> = std::env::var("LM_LONG")
        .unwrap_or_else(|_| "512,2048".into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    let slides: Vec<usize> = std::env::var("LM_SLIDES")
        .unwrap_or_else(|_| "64".into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    for &len in &lens {
        let (n, batch, stride) = if len <= 512 {
            (64, 8, 4)
        } else {
            (env_or("LM_LONG_N", 16), 2, 16)
        };
        let mut rng = Rng::new(78);
        let wins: Vec<_> = (0..n).map(|_| lm_window(val, &mut rng, len)).collect();
        let full = eval_windows(rt, cfg, params, &wins, cfg.passes, batch, 0).0;
        let pp: Vec<f64> = (0..len)
            .map(|t| bits(full.iter().map(|r| r[t] as f64).sum::<f64>() / n as f64))
            .collect();
        let mut row = Vec::new();
        for e in EDGES.windows(2).filter(|e| e[0] < len) {
            let hi = e[1].min(len);
            let v = pp[e[0]..hi].iter().sum::<f64>() / (hi - e[0]) as f64;
            cols.push((format!("full{len}_{}_{hi}", e[0]), v));
            row.push(format!("{}-{hi}: {v:.3}", e[0]));
        }
        let beyond = pp[64..].iter().sum::<f64>() / (len - 64) as f64;
        cols.push((format!("full{len}_beyond64"), beyond));
        println!("full{len}: beyond64 {beyond:.3} | {}", row.join("  "));
        for &sl in &slides {
            let mut sw = Vec::new();
            let mut at = Vec::new();
            for (w, (x, y)) in wins.iter().enumerate() {
                for p in (sl - 1..len).step_by(stride) {
                    sw.push((x[p + 1 - sl..=p].to_vec(), y[p + 1 - sl..=p].to_vec()));
                    at.push((w, p));
                }
            }
            let nll = eval_windows(rt, cfg, params, &sw, cfg.passes, (8192 / sl).clamp(8, 128), 0).0;
            let mut row = Vec::new();
            for e in EDGES.windows(2).filter(|e| e[1] > sl && e[0] < len) {
                let (mut a, mut b, mut c) = (0.0, 0.0, 0usize);
                for (r, &(w, p)) in nll.iter().zip(&at) {
                    if p >= e[0] && p < e[1] {
                        a += r[sl - 1] as f64;
                        b += full[w][p] as f64;
                        c += 1;
                    }
                }
                if c > 0 {
                    let hi = e[1].min(len);
                    cols.push((format!("slide{sl}_{len}_{}_{hi}", e[0]), bits(a / c as f64)));
                    cols.push((format!("fullat{sl}_{len}_{}_{hi}", e[0]), bits(b / c as f64)));
                    row.push(format!("{}-{hi}: {:.3}/{:.3}", e[0], bits(b / c as f64), bits(a / c as f64)));
                }
            }
            // full − sliding from position 256 on, per window
            let mut d = vec![(0.0f64, 0usize); n];
            for (r, &(w, p)) in nll.iter().zip(&at) {
                if p >= 256 {
                    d[w].0 += full[w][p] as f64 - r[sl - 1] as f64;
                    d[w].1 += 1;
                }
            }
            let per: Vec<f64> = d.iter().filter(|x| x.1 > 0).map(|x| bits(x.0 / x.1 as f64)).collect();
            let m = per.iter().sum::<f64>() / per.len() as f64;
            let var = per.iter().map(|x| (x - m) * (x - m)).sum::<f64>() / (per.len() as f64 - 1.0);
            let se = (var / per.len() as f64).sqrt();
            cols.push((format!("gain{sl}_{len}"), m));
            cols.push((format!("gain{sl}_{len}_se"), se));
            println!(
                "slide{sl} on {len} (full/slide): {} | full − slide from 256 on: {m:+.4} ± {se:.4}",
                row.join("  ")
            );
        }
    }
}

/// Recall task: one query at the end of a window of each length, bindings at
/// its start. Bits at the query, and the share of queries answered with p > ½.
fn recall_eval(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], cols: &mut Vec<(String, f64)>) {
    let lens: Vec<usize> = std::env::var("LM_LONG")
        .unwrap_or_else(|_| "64,256,512,1024,2048".into())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    for &len in &lens {
        let (n, batch) = if len <= 512 { (128, 8) } else { (48, 2) };
        let mut rng = Rng::new(78);
        let wins: Vec<(Vec<f32>, Vec<f32>)> = (0..n)
            .map(|_| {
                let (x, y, _) = recall_window(&mut rng, len, false);
                (x, y)
            })
            .collect();
        let nll = eval_windows(rt, cfg, params, &wins, cfg.passes, batch, 0).0;
        let b = bits(nll.iter().map(|r| r[len - 1] as f64).sum::<f64>() / n as f64);
        let acc = nll.iter().filter(|r| (r[len - 1] as f64) < std::f64::consts::LN_2).count() as f64 / n as f64;
        println!("recall{len}: {b:.3} bits, acc {acc:.3}");
        cols.push((format!("recall{len}_bits"), b));
        cols.push((format!("recall{len}_acc"), acc));
        if len == 256 {
            // control: the same queries seen through the last 64 bytes only
            let sw: Vec<_> = wins.iter().map(|(x, y)| (x[len - 64..].to_vec(), y[len - 64..].to_vec())).collect();
            let nll = eval_windows(rt, cfg, params, &sw, cfg.passes, 8, 0).0;
            let b = bits(nll.iter().map(|r| r[63] as f64).sum::<f64>() / n as f64);
            println!("recall{len} through the last 64 bytes: {b:.3} bits");
            cols.push((format!("recall{len}_last64_bits"), b));
        }
    }
}

fn evaluate(rt: &Runtime, cfg: &Cfg, params: &[Vec<f64>], val: &[u8], ctx: usize, cols: &mut Vec<(String, f64)>) {
    if recall_task() {
        return recall_eval(rt, cfg, params, cols);
    }
    let mean = |r: &[f32]| r.iter().map(|&v| v as f64).sum::<f64>() / r.len() as f64;
    let windows = |seed: u64, n: usize, len: usize| -> Vec<(Vec<f32>, Vec<f32>)> {
        let mut rng = Rng::new(seed);
        (0..n).map(|_| lm_window(val, &mut rng, len)).collect()
    };
    // Held-out loss at the (first) trained length.
    let n_eval: usize = env_or("LM_EVAL", 300);
    let short = windows(77, n_eval, ctx);
    // LM_EXACT: windows also scored by the f64 interpreter (default all)
    let n_exact: usize = env_or("LM_EXACT", n_eval);
    let (nll, exact) = eval_windows(rt, cfg, params, &short, cfg.passes, 50.min(n_eval), n_exact);
    let v = bits(nll.iter().map(|r| mean(r)).sum::<f64>() / n_eval as f64);
    println!("val_bpc {v:.4}");
    cols.push(("val_bpc".into(), v));
    if let Some((m, worst)) = exact {
        let k = n_exact.min(n_eval).div_ceil(50) * 50;
        let cuda_same = nll[..k.min(n_eval)].iter().map(|r| mean(r)).sum::<f64>() / k.min(n_eval) as f64;
        cols.push(("val_bpc_exact".into(), bits(m)));
        cols.push(("val_bpc_cuda_same_windows".into(), bits(cuda_same)));
        cols.push(("eval_worst_diff_nats".into(), worst));
    }
    if cfg.spin() && cfg.opts().untie == 0 && env_or("LM_PASSX", 0) == 1 {
        for mult in [2usize, 4] {
            let nll = eval_windows(rt, cfg, params, &windows(77, 100, ctx), cfg.passes * mult, 50, 0).0;
            cols.push((
                format!("val_bpc_passes_x{mult}"),
                bits(nll.iter().map(|r| mean(r)).sum::<f64>() / 100.0),
            ));
        }
    }
    long_eval(rt, cfg, params, val, cols);
}

fn write_row(cfg: &Cfg, n_params: usize, cols: &[(String, f64)], prefix: &str) {
    let tag = std::env::var("LM_TAG").unwrap_or_default();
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
    std::fs::write(format!("{OUT}/{prefix}_{tag}_{}.json", cfg.seed), row + "\n").unwrap();
}

fn load_corpus() -> Vec<u8> {
    std::fs::read(std::env::var("LM_CORPUS").unwrap_or_else(|_| "/tmp/opencode/lm_corpus.txt".into())).unwrap()
}

fn eval_only(cfg: &Cfg, path: &str) {
    let corpus = load_corpus();
    let val = &corpus[corpus.len() * 9 / 10..];
    let params = read_params(path);
    let rt = cuda();
    let mut cols = Vec::new();
    evaluate(&rt, cfg, &params, val, env_or("LM_CTX", 64), &mut cols);
    write_row(cfg, params.iter().map(|p| p.len()).sum(), &cols, "eval");
}

fn train(cfg: &Cfg) {
    let corpus = load_corpus();
    let split = corpus.len() * 9 / 10;
    let (train, val) = corpus.split_at(split);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let lr: f64 = env_or("LM_LR", 0.003);
    let log: usize = env_or("LM_LOG", 200);
    let warmup: usize = env_or("LM_WARMUP", 0);
    let (beta1, beta2) = (0.9f64, 0.999f64);
    let recall = recall_task();
    // LM_CTXS=64,256: one program per window length, each with batch·ctx/len
    // windows (equal bytes per step), used in turn for LM_CYCLE steps each
    let ctxs: Vec<usize> = std::env::var("LM_CTXS")
        .unwrap_or_else(|_| ctx.to_string())
        .split(',')
        .filter_map(|x| x.parse().ok())
        .collect();
    let cycle: usize = env_or("LM_CYCLE", 4);

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    let rt = cuda();
    let (passes, per_window) = cfg.train_passes();
    let mut trs: Vec<Tr> = ctxs
        .iter()
        .map(|&len| {
            let b = (batch * ctx / len).max(2);
            let mut dims = cfg.dims(b, len, passes, per_window);
            dims.weighted = recall;
            let step = lm_train(&dims, beta1, beta2, 1e-8);
            let outs = step.outputs();
            let inputs = inputs_of(&step.lm.graph, &weights_of(&step.lm, &init));
            let (prog, couts) = compile(&rt, &step.lm.graph, &outs, &step.lm.boundaries, &inputs);
            println!("program: {b} windows of {len}");
            Tr { step, prog, couts, batch: b, ctx: len }
        })
        .collect();

    let mut rng = Rng::new(900 + cfg.seed);
    let t0 = Instant::now();
    let (mut running, mut seen) = (0.0f64, 0.0f64);
    let mut cur = 0usize;
    for s in 0..steps {
        let want = (s / cycle) % trs.len();
        if want != cur {
            // carry weights and Adam moments over to the other program
            for i in 0..trs[cur].step.states.len() {
                let (a, b) = (&trs[cur], &trs[want]);
                let (sa, sb) = (&a.step.states[i], &b.step.states[i]);
                for (from, to) in [(sa.p, sb.p), (sa.m, sb.m), (sa.v, sb.v)] {
                    let data = a.prog.read(&rt, a.inp(from));
                    b.prog.write(&rt, b.inp(to), &data);
                }
            }
            cur = want;
        }
        let tr = &mut trs[cur];
        let (b, len) = (tr.batch, tr.ctx);
        let cos = 0.5 * (1.0 + (std::f64::consts::PI * s as f64 / steps as f64).cos());
        let warm = if warmup > 0 {
            ((s + 1) as f64 / warmup as f64).min(1.0)
        } else {
            1.0
        };
        let lr_t = lr * (0.05 + 0.95 * cos) * warm;
        let (mut x, mut y, mut w) = (vec![0.0f32; b * len], vec![0.0f32; b * len], vec![0.0f32; b * len]);
        let mut stop = vec![0.0f32; b];
        for k in 0..b {
            let (wx, wy, ww) = if recall {
                recall_window(&mut rng, len, true)
            } else {
                let (wx, wy) = lm_window(train, &mut rng, len);
                (wx, wy, vec![1.0; len])
            };
            // the CPU run draws one number per sample (its pass count, if random)
            let r = rng.next_u64() >> 33;
            stop[k] = (1 + r % passes.max(1) as u64) as f32;
            x[k * len..(k + 1) * len].copy_from_slice(&wx);
            y[k * len..(k + 1) * len].copy_from_slice(&wy);
            w[k * len..(k + 1) * len].copy_from_slice(&ww);
        }
        let lm = &tr.step.lm;
        tr.prog.write(&rt, tr.inp(lm.tokens), &x);
        tr.prog.write(&rt, tr.inp(lm.targets), &y);
        if let Some(lw) = lm.lossw {
            tr.prog.write(&rt, tr.inp(lw), &w);
        }
        if let Some(count) = lm.pass_count {
            tr.prog.write(&rt, tr.inp(count), &stop);
        }
        let t = s as i32 + 1;
        tr.prog.write(
            &rt,
            tr.inp(tr.step.hyper),
            &[
                (1.0 - beta1.powi(t)) as f32,
                (1.0 - beta2.powi(t)) as f32,
                lr_t as f32,
            ],
        );
        tr.prog.run(&rt);
        // loss = Σ w·nll / len
        running += tr.prog.read(&rt, tr.couts[0])[0] as f64 * len as f64;
        seen += w.iter().map(|&v| v as f64).sum::<f64>();
        let n = tr.step.states.len();
        for i in 0..n {
            let st = &tr.step.states[i];
            let pairs = [
                (tr.inp(st.p), tr.couts[1 + i]),
                (tr.inp(st.m), tr.couts[1 + n + i]),
                (tr.inp(st.v), tr.couts[1 + 2 * n + i]),
            ];
            for (old, new) in pairs {
                tr.prog.swap(old, new);
            }
        }
        if (s + 1) % log == 0 {
            println!(
                "step {} train_bpc {:.3} elapsed {:.0}s",
                s + 1,
                bits(running / seen),
                t0.elapsed().as_secs_f64()
            );
            (running, seen) = (0.0, 0.0);
        }
    }
    rt.sync();
    let train_seconds = t0.elapsed().as_secs_f64();
    let rate = steps as f64 / train_seconds;
    println!("trained {steps} steps in {train_seconds:.1}s: {rate:.1} steps/s");

    let tr = &trs[cur];
    let params: Vec<Vec<f64>> = tr
        .step
        .states
        .iter()
        .map(|s| to_f64(&tr.prog.read(&rt, tr.inp(s.p))))
        .collect();
    drop(trs);
    write_params(&format!("{OUT}/params_{tag}_{}.bin", cfg.seed), &params);
    if cfg.spin() {
        // learned recency biases and frame gains, per block
        let per = cfg.per_block();
        let o = cfg.opts();
        for l in 0..cfg.layers {
            let last = 1 + per * (l + 1);
            let mut at = last;
            if o.lentemp {
                at -= 1;
                let g: Vec<String> = params[at].iter().map(|v| format!("{:.3}", v)).collect();
                println!("L{l} length sharpness exponents: {}", g.join(" "));
            }
            if o.rates {
                at -= 1;
                let g: Vec<String> = params[at].iter().map(|v| format!("{:.3}", v.exp())).collect();
                println!("L{l} frame gains: {}", g.join(" "));
            }
            if o.decay {
                at -= 1;
                let g: Vec<String> = params[at].iter().map(|v| format!("{:.2}", v)).collect();
                println!("L{l} recency bias: {}", g.join(" "));
            }
        }
    }
    let residual = cfg.ns_residual(&params);
    let mut cols = vec![("train_seconds".to_string(), train_seconds)];
    evaluate(&rt, cfg, &params, val, ctx, &mut cols);
    cols.push(("steps_per_second".into(), rate));
    cols.push(("ns_residual".into(), residual));
    write_row(cfg, n_params, &cols, "lmgpu");
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if let Some(i) = args.iter().position(|a| a == "eval") {
        return eval_only(&cfg, args.get(i + 1).expect("eval <params file>"));
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
