//! The character-level language-model contest of `tang-train`'s
//! `spin_falsifier lm` (SpinBlock stack vs RoPE transformer) on CUDA:
//! forward, backward and Adam of a whole batch as one tensor-IR program
//! (`tang_bench::ir_spin`). Same task, data split, initial weights,
//! batches, optimizer schedule and environment variables as the CPU
//! run: `LM_MODEL=spin|rope LM_DIM LM_LAYERS LM_FIBERS LM_PASSES LM_LR
//! LM_STEPS LM_BATCH LM_CTX LM_SEED LM_TAG LM_EVAL LM_LOG LM_CORPUS`,
//! plus `LM_NS` (Newton–Schulz steps of the SpinBlock's `N⁻¹`, default 6).
//! Writes `/tmp/opencode/threads/hybrid/lmgpu_<tag>_<seed>.json`.
//!
//! `cargo run --release -p tang-bench --features cuda --example spin_lm_gpu`
//!
//! `spin_lm_gpu parity <dump>` checks the graph against the CPU models:
//! `<dump>` is written by `spin_falsifier lmdump` (same `LM_*` settings)
//! and holds weights, one batch, the CPU logits and gradients. Compared:
//! the graph's f64 interpreter and the CUDA program.
use std::time::Instant;

use tang_bench::ir_model::compile_with_barriers;
mod chain_tests;
mod ir;
use ir::{input_index, lm_forward, lm_train, ns_residual, Arch, LmDims, LmGraph};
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

    /// Weights per block.
    fn per_block(&self) -> usize {
        if self.spin() {
            9 + 2 * self.qk() as usize
        } else {
            12 + 3 * self.frame() as usize + ir::flag("COS") as usize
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
                reflections: 4,
                ns_steps: self.ns,
                per_window,
                qk: self.qk(),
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
                    // on top of the Xavier factor: |u| ≈ scale per fiber
                    // (LM_FRAME_SCALE, default 0.25: a small turn per token)
                    let scale: f64 = env_or("LM_FRAME_SCALE", 0.25);
                    out.push(randn(&[f, n, n], seed + 20, scale));
                    out.push(randn(&[f, n, n], seed + 21, scale));
                    out.push(vec![0.0; f * n]);
                }
                if ir::flag("COS") {
                    // exp(log_beta) = LM_BETA0 (default 4)
                    let b0: f64 = env_or("LM_BETA0", 4.0);
                    out.push(vec![b0.ln(); env_or("LM_HEADS", 1)]);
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
    if std::env::var("LM_DIAG").is_ok() {
        diag(g, outs, barriers);
    }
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

/// Reshape chains (a reshape of a reshape) in the graph just before
/// `split_reduce_dims`, with what sits at their base.
fn diag(g: &TensorGraph, outputs: &[TensorId], barriers: &[TensorId]) {
    let all: Vec<TensorId> = outputs.iter().chain(barriers).copied().collect();
    let (g, outs) = g.stabilize_softmax(&all);
    let (g, outs) = g.substitute_maps(&outs);
    let (g, outs) = g.eliminate_common(&outs);
    let (g, outs) = g.merge_siblings(&outs);
    let (g, outs) = g.relayout(&outs);
    let (g, outs) = g.merge_reduce_dims(&outs);
    let (g, outs) = g.eliminate_dead(&outs);
    let nodes = g.nodes();
    let readers = |i: usize| -> Vec<usize> {
        (0..nodes.len())
            .filter(|&j| match &nodes[j].op {
                Op::Comp(c) => c.args.iter().any(|a| a.src.index() == i),
                Op::Reshape(s) => s.index() == i,
                _ => false,
            })
            .collect()
    };
    for (i, nd) in nodes.iter().enumerate() {
        let Op::Reshape(src) = nd.op else { continue };
        let Op::Reshape(base) = nodes[src.index()].op else { continue };
        let what = match &nodes[base.index()].op {
            Op::Comp(c) => format!(
                "comp out {:?} red {:?} args {} monoid {}",
                c.out, c.red, c.args.len(), c.monoid.is_some()
            ),
            Op::Input(_) => "input".into(),
            Op::Reshape(_) => "reshape".into(),
            _ => "other".into(),
        };
        println!(
            "chain: {i} {:?} <- {} {:?} <- {} {:?} [{what}] is_out {} readers(base) {:?} readers(mid) {:?} readers(top) {:?}",
            nd.shape, src.index(), nodes[src.index()].shape, base.index(), nodes[base.index()].shape,
            outs.iter().any(|o| o.index() == i || o.index()==src.index()),
            readers(base.index()), readers(src.index()), readers(i)
        );
    }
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
) -> Vec<Vec<f32>> {
    let seq = windows[0].0.len();
    let lm = lm_forward(&cfg.dims(batch, seq, passes, false));
    let inputs = inputs_of(&lm.graph, &weights_of(&lm, params));
    let (prog, couts) = compile(rt, &lm.graph, &[lm.nll], &lm.boundaries, &inputs);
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
        // uncompiled graph, to catch a wrong forward program.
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
            if std::env::var("LM_CHECK_STAGES").is_ok() {
                // which graph pass (if any) changes the f64 value of the nll
                let all: Vec<TensorId> =
                    [lm.nll].iter().chain(&lm.boundaries).copied().collect();
                let diff = |name: &str, g: &TensorGraph, outs: &[TensorId]| {
                    let got = g.eval(&ins, &outs[..1]).remove(0);
                    let w = got[..n]
                        .iter()
                        .zip(&want[..n])
                        .map(|(a, b)| (a - b).abs())
                        .fold(0.0, f64::max);
                    println!("  stage {name}: worst diff {w:.3e} (f64 interpreter)");
                };
                let (g1, o) = lm.graph.stabilize_softmax(&all);
                diff("stabilize_softmax", &g1, &o);
                let (g1, o) = g1.substitute_maps(&o);
                diff("substitute_maps", &g1, &o);
                let (g1, o) = g1.eliminate_common(&o);
                diff("eliminate_common", &g1, &o);
                let (g1, o) = g1.merge_siblings(&o);
                diff("merge_siblings", &g1, &o);
                let (g1, o) = g1.relayout(&o);
                diff("relayout", &g1, &o);
                let (g1, o) = g1.merge_reduce_dims(&o);
                diff("merge_reduce_dims", &g1, &o);
                let (mut g1, o) = g1.split_reduce_dims(&o);
                diff("split_reduce_dims", &g1, &o);
                g1.schedule_auto(&o);
                diff("schedule_auto", &g1, &o);
            }
            println!(
                "eval check seq {seq} passes {passes}: cuda {:.4} bpc, interpreter {:.4} bpc, worst per-position diff {:.3e} nats",
                got / std::f64::consts::LN_2,
                exact / std::f64::consts::LN_2,
                worst
            );
        }
        out.extend(nll.chunks(seq).take(chunk.len()).map(|r| r.to_vec()));
    }
    out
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
        format!("/tmp/opencode/threads/hybrid/lmgpu_{tag}_{}.json", cfg.seed),
        row + "\n",
    )
    .unwrap();
}

fn main() {
    let cfg = Cfg::from_env();
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "chaintest") {
        return chain_tests::run();
    }
    match args.iter().position(|a| a == "parity") {
        Some(i) => parity(&cfg, args.get(i + 1).expect("parity <dump file>")),
        None => train(&cfg),
    }
}
