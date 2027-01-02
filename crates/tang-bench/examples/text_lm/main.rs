//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `$LM_OUT/text_<tag>_<seed>.json` (default /tmp/opencode/threads3/text).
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
mod ngram;
use ir::{input_index, lm_forward, lm_train, ns_residual, spin_extras, Arch, Init, LmDims, LmGraph, SpinOpts};
use tang_compile::tensor::{numel, Op, TensorGraph, TensorId};
use tang_gpu::program::{Program, Runtime};
use tang_tensor::Shape;
use tang_train::{Module, Parameter, Rng, SpinBlock};

const VOCAB: usize = 256;

/// `LM_LOOP_RAND = R` (transformer): the training graph applies the stack
/// R times with shared weights and each window's loss is read after its own
/// random round `1..=R` (input `pass_count`).
fn loop_rand() -> usize {
    env_or("LM_LOOP_RAND", 0)
}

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

    /// `LM_HYBRID = mask` (with `LM_MODEL=spin`): bit l set = layer l is a
    /// SpinBlock, the other layers are RoPE transformer blocks. 0: all spin.
    fn hybrid(&self) -> u64 {
        if self.spin() {
            env_or("LM_HYBRID", 0)
        } else {
            0
        }
    }

    /// Layer l is a SpinBlock.
    fn layer_spin(&self, l: usize) -> bool {
        self.spin() && (self.hybrid() == 0 || self.hybrid() >> l & 1 == 1)
    }

    /// Weights of layer l.
    fn layer_weights(&self, l: usize) -> usize {
        if self.layer_spin(l) {
            self.per_block()
        } else {
            12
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

    /// `LM_FF` (0|1 rotation|2 additive) `LM_FF_HIDDEN` `LM_VMAP` `LM_AHEADS`
    /// `LM_UNTIE` (bits) `LM_BORN` (0|1|2): see `SpinOpts`.
    fn opts(&self) -> SpinOpts {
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
        } else if !self.spin() && loop_rand() > 0 {
            (loop_rand(), true)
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
            if self.layer_spin(l) {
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
                    out.push(vec![env_or("LM_DECAY_INIT", -4.0); heads]);
                }
            }
            if let Some(c) = ir::settle_cfg().filter(|c| c.at == l) {
                // the ring recipe's starting point: gates open (zb 3), cheap edges
                // (bc −2), small q/k; read-out small but non-zero
                let (h, dk, s) = (c.heads, c.dk, 7000 + self.seed * 17);
                out.push(vec![1.0; d]);
                out.push(randn(&[h * dk, d], s + 10, env_or("LM_SETTLE_QK", 0.2)));
                out.push(randn(&[h * dk, d], s + 11, env_or("LM_SETTLE_QK", 0.2)));
                out.push(vec![env_or("LM_SETTLE_ZB", 3.0); h]);
                out.push(vec![0.0; h * d]);
                out.push(vec![-2.0; h]);
                out.push(randn(&[h, d], s + 12, 0.3));
                out.push(vec![0.0; h]);
                out.push(randn(&[d, h], s + 13, env_or("LM_SETTLE_OUT", 0.3)));
            }
        }
        if ir::final_norm() {
            out.push(vec![1.0; d]);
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
        let start = |l: usize| 1 + (0..l).map(|k| self.layer_weights(k)).sum::<usize>();
        (0..self.layers)
            .filter(|&l| self.layer_spin(l))
            .map(|l| ns_residual(&params[start(l) + 2], self.fibers, self.ns))
            .fold(0.0, f64::max)
    }
}

/// `spin_falsifier`'s `lm_window`.
fn lm_window(data: &[u8], rng: &mut Rng, ctx: usize) -> (Vec<f32>, Vec<f32>) {
    let start = ((rng.next_u64() >> 20) as usize) % (data.len() - ctx - 1);
    let tok = |b: &u8| *b as f32;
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

fn train(cfg: &Cfg) {
    let path = std::env::var("LM_CORPUS")
        .unwrap_or_else(|_| "/mnt/data/scratch/text/enwik8/enwik8".into());
    let corpus = std::fs::read(&path).unwrap();
    // enwik8 standard split: 90M train, 5M validation, 5M test (bytes)
    let (a, b) = if corpus.len() == 100_000_000 {
        (90_000_000, 95_000_000)
    } else {
        (corpus.len() * 90 / 100, corpus.len() * 95 / 100)
    };
    let (train, val, test) = (&corpus[..a], &corpus[a..b], &corpus[b..]);
    let tag = std::env::var("LM_TAG").unwrap_or_default();
    let steps: usize = env_or("LM_STEPS", 3000);
    let batch: usize = env_or("LM_BATCH", 8);
    let ctx: usize = env_or("LM_CTX", 64);
    let lr: f64 = env_or("LM_LR", 0.003);
    let log: usize = env_or("LM_LOG", 200);
    let warmup: usize = env_or("LM_WARMUP", 0);
    let (beta1, beta2) = (0.9f64, 0.999f64);

    let init = cfg.init();
    let n_params: usize = init.iter().map(|p| p.len()).sum();
    println!("params {n_params}");
    if std::env::var("LM_COUNT").is_ok() {
        return;
    }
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
    let settle_in = lm.settle_count.map(|t| input(&prog, t));
    // settle rounds come from their own generator: data order stays the same as every other model's
    let settle_c = ir::settle_cfg();
    let mut settle_rng = Rng::new(5000 + cfg.seed);
    let mut settle_r = vec![0.0f32; batch];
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
        let warm = if warmup > 0 {
            ((s + 1) as f64 / warmup as f64).min(1.0)
        } else {
            1.0
        };
        let lr_t = lr * (0.05 + 0.95 * cos) * warm;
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
        if let (Some(inp), Some(c)) = (settle_in, settle_c.as_ref()) {
            let span = (c.rmax - c.rmin + 1) as u64;
            for v in settle_r.iter_mut() {
                *v = (c.rmin as u64 + (settle_rng.next_u64() >> 33) % span) as f32;
            }
            prog.write(&rt, inp, &settle_r);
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
    let residual = cfg.ns_residual(&params);
    if let Ok(p) = std::env::var("LM_SAVE") {
        // weights as little-endian f32, in `cfg.init()` order
        let bytes: Vec<u8> = params.iter().flatten().flat_map(|v| (*v as f32).to_le_bytes()).collect();
        std::fs::write(p, bytes).unwrap();
    }
    let mut cols = vec![("train_seconds".to_string(), train_seconds)];
    cols.push(("steps_per_second".into(), rate));
    cols.push(("ns_residual".into(), residual));
    let t_eval = Instant::now();
    let mut evals = Vec::new();
    let val_bytes: usize = env_or("LM_VAL_BYTES", 1_000_000);
    evals.extend(score_split(&rt, cfg, &params, "val", val, val_bytes, ctx));
    let test_bytes: usize = env_or("LM_TEST_BYTES", 0);
    if test_bytes > 0 {
        evals.extend(score_split(&rt, cfg, &params, "test", test, test_bytes, ctx));
    }
    cols.push(("eval_seconds".into(), t_eval.elapsed().as_secs_f64()));
    let fmt = |k: &str, v: f64| {
        if k == "ns_residual" {
            format!("\"{k}\": {v:.3e}")
        } else {
            format!("\"{k}\": {v:.4}")
        }
    };
    let cols_s: Vec<String> = cols.iter().chain(&evals).map(|(k, v)| fmt(k, *v)).collect();
    let row = format!(
        "{{\"model\": \"{}\", \"tag\": \"{tag}\", \"dim\": {}, \"layers\": {}, \"heads\": {}, \"loop\": {}, \"loop_rand\": {}, \"hybrid\": {}, \"settle\": \"{}\", \"rope_base\": {}, \"final_norm\": {}, \"loop_e0\": {}, \"params\": {n_params}, \"seed\": {}, \"lr\": {lr}, \"steps\": {steps}, \"batch\": {batch}, \"ctx\": {ctx}, \"val_bytes\": {val_bytes}, \"test_bytes\": {test_bytes}, {}}}",
        cfg.model,
        cfg.dim,
        cfg.layers,
        env_or("LM_HEADS", 1usize),
        env_or("LM_LOOP", 1usize),
        loop_rand(),
        cfg.hybrid(),
        ir::settle_cfg().map(|c| format!("at{} h{} dk{} r{}-{} beta{} bs{} tau{}", c.at, c.heads, c.dk, c.rmin, c.rmax, c.beta, c.bscale, c.log_tau)).unwrap_or_default(),
        ir::rope_base(),
        ir::final_norm() as u8,
        ir::loop_e0() as u8,
        cfg.seed,
        cols_s.join(", ")
    );
    println!("{row}");
    let dir = std::env::var("LM_OUT").unwrap_or_else(|_| "/tmp/opencode/threads3/text".into());
    std::fs::write(format!("{dir}/text_{tag}_{}.json", cfg.seed), row + "\n").unwrap();
}

/// Contiguous, non-overlapping windows of `len` bytes from the start of
/// `data`, covering at most `bytes` predicted bytes.
fn tiles(data: &[u8], bytes: usize, len: usize) -> Vec<(Vec<f32>, Vec<f32>)> {
    let n = bytes.min(data.len() - 1) / len;
    let tok = |b: &u8| *b as f32;
    (0..n)
        .map(|i| {
            let s = i * len;
            (
                data[s..s + len].iter().map(tok).collect(),
                data[s + 1..s + len + 1].iter().map(tok).collect(),
            )
        })
        .collect()
}

/// Bits per byte of one split: in-window (windows of `ctx`) and at
/// `LM_LONG_MULT`·ctx (default 4; all positions, and positions ≥ ctx only).
/// The transformer at the long length is scored twice: full causal
/// attention over the whole long window (RoPE beyond its trained range),
/// and sliding (`_band`: every layer attends to its last `ctx` positions).
/// Looped transformers: `LM_LOOP_EVAL` (comma list) round counts.
fn score_split(
    rt: &Runtime,
    cfg: &Cfg,
    params: &[Vec<f64>],
    name: &str,
    data: &[u8],
    bytes: usize,
    ctx: usize,
) -> Vec<(String, f64)> {
    let bits = |v: f64| v / std::f64::consts::LN_2;
    let mut out = Vec::new();
    let eval_batch: usize = env_or("LM_EVAL_BATCH", 50);
    let long_mult: usize = env_or("LM_LONG_MULT", 4);
    let long_batch: usize = env_or("LM_LONG_BATCH", 8);
    let short = tiles(data, bytes, ctx);
    let long = tiles(data, bytes, long_mult * ctx);
    let rounds: Vec<usize> = std::env::var("LM_LOOP_EVAL")
        .ok()
        .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
        .unwrap_or_default();
    let train_loop = env_or("LM_LOOP", 1usize);
    let saved_rand = std::env::var("LM_LOOP_RAND").ok();
    // a model trained with random rounds 1..=R is scored at R by default
    let default_r = if loop_rand() > 0 { loop_rand() } else { train_loop };
    std::env::remove_var("LM_LOOP_RAND");
    // settle layer: scored at its training maximum by default, `LM_SETTLE_EVAL`
    // (comma list) adds `_s<R>` columns on val only
    let settle = ir::settle_cfg();
    if let Some(c) = settle.as_ref() {
        let set: Vec<usize> = std::env::var("LM_SETTLE_EVAL")
            .ok()
            .map(|v| v.split(',').filter_map(|x| x.parse().ok()).collect())
            .unwrap_or_default();
        let todo: Vec<usize> = std::iter::once(c.rmax)
            .chain(if name == "val" { set } else { vec![] }.into_iter().filter(|r| *r != c.rmax))
            .collect();
        for r in todo {
            std::env::set_var("LM_SETTLE_FIX", r.to_string());
            let sfx = if r == c.rmax { String::new() } else { format!("_s{r}") };
            let nll = eval_windows(rt, cfg, params, &short, cfg.passes, eval_batch.min(short.len()), 0).0;
            let all: f64 = nll.iter().flatten().map(|&v| v as f64).sum::<f64>() / (nll.len() * ctx) as f64;
            out.push((format!("{name}_bpc{sfx}"), bits(all)));
            for band in [0usize, ctx] {
                std::env::set_var("LM_BAND", band.to_string());
                let nll = eval_windows(rt, cfg, params, &long, cfg.passes, long_batch.min(long.len()), 0).0;
                std::env::remove_var("LM_BAND");
                let n = nll.len() as f64;
                let all = nll.iter().map(|w| w.iter().map(|&v| v as f64).sum::<f64>() / w.len() as f64).sum::<f64>() / n;
                let tail = nll.iter().map(|w| w[ctx..].iter().map(|&v| v as f64).sum::<f64>() / (w.len() - ctx) as f64).sum::<f64>() / n;
                let b = if band > 0 { "_band" } else { "" };
                out.push((format!("{name}_x{long_mult}{b}_bpc{sfx}"), bits(all)));
                out.push((format!("{name}_x{long_mult}{b}_beyond_bpc{sfx}"), bits(tail)));
            }
        }
        std::env::remove_var("LM_SETTLE_FIX");
        if let Some(v) = saved_rand {
            std::env::set_var("LM_LOOP_RAND", v);
        }
        return out;
    }
    let mut list: Vec<usize> = vec![default_r];
    list.extend(rounds.iter().filter(|r| **r != default_r));
    for r in list {
        std::env::set_var("LM_LOOP", r.to_string());
        let sfx = if r == default_r { String::new() } else { format!("_r{r}") };
        let nll = eval_windows(rt, cfg, params, &short, cfg.passes, eval_batch.min(short.len()), 0).0;
        let all: f64 = nll.iter().flatten().map(|&v| v as f64).sum::<f64>() / (nll.len() * ctx) as f64;
        out.push((format!("{name}_bpc{sfx}"), bits(all)));
        let bands: &[usize] = if cfg.spin() && cfg.hybrid() == 0 { &[0] } else { &[0, ctx] };
        for &band in bands {
            std::env::set_var("LM_BAND", band.to_string());
            let nll = eval_windows(rt, cfg, params, &long, cfg.passes, long_batch.min(long.len()), 0).0;
            std::env::remove_var("LM_BAND");
            let n = nll.len() as f64;
            let all = nll.iter().map(|w| w.iter().map(|&v| v as f64).sum::<f64>() / w.len() as f64).sum::<f64>() / n;
            let tail = nll.iter().map(|w| w[ctx..].iter().map(|&v| v as f64).sum::<f64>() / (w.len() - ctx) as f64).sum::<f64>() / n;
            let b = if band > 0 { "_band" } else { "" };
            out.push((format!("{name}_x{long_mult}{b}_bpc{sfx}"), bits(all)));
            out.push((format!("{name}_x{long_mult}{b}_beyond_bpc{sfx}"), bits(tail)));
        }
    }
    std::env::set_var("LM_LOOP", train_loop.to_string());
    if let Some(v) = saved_rand {
        std::env::set_var("LM_LOOP_RAND", v);
    }
    out
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "ngram") {
        return ngram::run();
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
